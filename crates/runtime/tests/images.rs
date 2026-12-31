//! Images through the conductor, without a GPU: a model that reads images
//! and an executor that plays its tower and checks every step's rows.
//!
//! The executor's tower gives row `j` of an image the values `(seed, j, nx,
//! ny)`, so every row a step stages says which row of which image it is. The
//! executor checks that the rows of every image cell are staged, in order, and
//! that every row has the rotary position llama.cpp's `mtmd` gives it: text one
//! after the other, an image's rows `(p, p + j / nx, p + j % nx)`, the text
//! after an image `max(nx, ny)` on. It can also play a model that pauses a long step of one
//! prompt between its pieces (a prompt read layer by layer): every record that goes on with
//! the step must stage the same rows again.

mod common;

use std::collections::HashMap;
use std::sync::{Arc, Mutex, mpsc};
use std::time::Duration;

use ares_api::{
    ChatFormat, ChoiceOption, DecisionOutcome, DecisionRequest, DecisionResult, DecisionSink,
    Engine, EngineError, GenerateRequest, Image, Json, Labels, ModelCard, Prompt, Question,
    QuestionKind, Sampling, question_prompt, question_prompt_with_images,
};
use ares_runtime::testing::Pauses;
use ares_runtime::{
    Clock, ContextSpec, DeviceContext, DeviceModel, EncodedPrompt, ExecError, Executor, ImageInput,
    ImageSpan, LinkSpec, Model, ModelError, Pick, PrefixCache, RecordView, Runtime, RuntimeConfig,
    Split, StateCopyKind, StepMeta, StepOutput, TowerJob, Vision, WakeCounts, Woke,
};
use ares_state::PageLayout;
use common::*;

const WIDTH: u32 = 4;
const UNITS: u32 = 5;
const START: u32 = 900;
const PAD: u32 = 901;
const END: u32 = 902;
/// The bytes of one checkpoint of the model's recurrent state, for the
/// prefix cache.
const CHECKPOINT: u64 = 4096;

/// A model of words and images: `w` is a token, `[s nx ny]` an image of seed
/// `s` with `nx x ny` rows between its two markers. A chat message's pictures
/// stand ahead of its text, as decisions put them: their first pixel's byte is
/// the seed of their rows.
struct Pictures {
    /// Whether the model takes part in the prefix cache, with checkpoints of
    /// its recurrent state.
    cache: bool,
    /// The rows a smaller piece of prompt is a whole number of; pieces have 64 rows then, else 8.
    tiles: u32,
}

impl Model for Pictures {
    fn card(&self) -> ModelCard {
        ModelCard { id: "pictures".into(), context_length: 4096, created: 0 }
    }

    fn vocab(&self) -> u32 {
        1000
    }

    fn ends(&self, _token: u32) -> bool {
        false
    }

    fn encode(&self, prompt: &Prompt) -> Result<Vec<u32>, EngineError> {
        Ok(self.encode_with_boundaries(prompt, u32::MAX)?.tokens)
    }

    fn encode_with_boundaries(
        &self,
        prompt: &Prompt,
        _limit: u32,
    ) -> Result<EncodedPrompt, EngineError> {
        let mut out = EncodedPrompt::default();
        let Prompt::Text(text) = prompt else {
            let Prompt::Chat { messages, .. } = prompt else { unreachable!() };
            for message in messages {
                for image in &message.images {
                    let (nx, ny) = (image.width.max(1), image.height.max(1));
                    let seed = image.pixels.first().copied().unwrap_or(0);
                    out.tokens.push(START);
                    out.images.push(ImageSpan {
                        first: out.tokens.len() as u32,
                        image: Arc::new(ImageInput {
                            name: [seed; 32],
                            width: nx,
                            height: ny,
                            pixels: ares_runtime::Pixels::Bytes((*image.pixels).clone()),
                            nx,
                            ny,
                            breaks: false,
                            positions: ares_runtime::ImagePositions::Grid,
                        }),
                    });
                    out.tokens.extend(std::iter::repeat_n(PAD, (nx * ny) as usize));
                    out.tokens.push(END);
                }
                out.tokens.extend(message.content.bytes().map(u32::from));
            }
            return Ok(out);
        };
        for word in text.split(' ') {
            if let Some(image) = word.strip_prefix('[') {
                let n: Vec<u32> =
                    image.trim_end_matches(']').split(',').map(|n| n.parse().unwrap()).collect();
                let (seed, nx, ny) = (n[0], n[1], n[2]);
                out.tokens.push(START);
                out.images.push(ImageSpan {
                    first: out.tokens.len() as u32,
                    image: Arc::new(ImageInput {
                        name: [seed as u8; 32],
                        width: nx * 32,
                        height: ny * 32,
                        pixels: ares_runtime::Pixels::Bytes(Vec::new()),
                        nx,
                        ny,
                        breaks: false,
                        positions: ares_runtime::ImagePositions::Grid,
                    }),
                });
                out.tokens.extend(std::iter::repeat_n(PAD, (nx * ny) as usize));
                out.tokens.push(END);
            } else {
                out.tokens.push(5);
            }
        }
        Ok(out)
    }

    fn prefix_cache(&self) -> Option<PrefixCache> {
        self.cache.then(|| PrefixCache {
            checkpoint_bytes: vec![CHECKPOINT],
            tails_per_slot: None,
            chunk_bytes: CHECKPOINT * 4,
        })
    }

    fn chat_format(&self) -> Option<ChatFormat> {
        None
    }

    fn piece(&self, _token: u32, text: &mut Vec<u8>) {
        text.push(b'x');
    }

    fn context(&self) -> ContextSpec {
        ContextSpec::NONE
    }

    fn split(&self) -> Split {
        Split::Single
    }

    fn devices(&self) -> usize {
        1
    }

    fn links(&self) -> LinkSpec {
        LinkSpec::default()
    }

    fn max_rows(&self) -> u32 {
        64
    }

    fn prompt_rows(&self) -> u32 {
        if self.tiles > 0 { 64 } else { 8 }
    }

    fn piece_multiple(&self) -> u32 {
        self.tiles
    }

    fn logit_rows(&self) -> u32 {
        8
    }

    fn draft_rows(&self) -> u32 {
        0
    }

    fn vision(&self) -> Option<Vision> {
        Some(Vision { width: WIDTH, max_rows: 64, device: 0, units: UNITS })
    }

    fn page_entry(&self, page: u32) -> u32 {
        page
    }

    fn page_layout(&self, cells_per_page: u32) -> PageLayout {
        PageLayout::new(1, cells_per_page)
    }

    fn open(&self, _cx: DeviceContext<'_>) -> Result<Box<dyn DeviceModel>, ModelError> {
        Err(ModelError::Invalid("a model for the host executor of this test".into()))
    }
}

/// What the executor saw.
#[derive(Default, Debug)]
struct Seen {
    complaints: Vec<String>,
    /// Image rows staged and checked.
    image_rows: u64,
    /// Passes of the tower that ended, and the jobs it took.
    passes: u32,
    jobs: u32,
    /// Steps paused between their pieces.
    paused: u32,
    /// The rows of each segment of every step.
    steps: Vec<Vec<u32>>,
}

/// Per slot: the rotary position the next cell must have, and where.
#[derive(Clone, Copy, Debug)]
struct Next {
    cell: u32,
    rotary: u32,
}

struct Checker {
    record: Vec<u8>,
    stage: Vec<f32>,
    used: usize,
    clock: Clock,
    next: HashMap<u32, Next>,
    /// The pass under way: the image's seed and the next unit.
    pass: Option<(u8, u32)>,
    /// The image seed of each slot's state, and of each checkpoint place.
    slot_seed: HashMap<u32, u8>,
    places: HashMap<u32, u8>,
    /// The steps of one prompt that run in pieces, each paused but the last, and the time a
    /// piece takes.
    pauses: Option<Pauses>,
    piece: Duration,
    seen: Arc<Mutex<Seen>>,
}

impl Checker {
    fn new(stage_rows: usize, seen: Arc<Mutex<Seen>>) -> Self {
        Self {
            record: vec![0; 1 << 20],
            stage: vec![0.0; stage_rows * WIDTH as usize],
            used: 0,
            clock: Clock::new(),
            next: HashMap::new(),
            pass: None,
            slot_seed: HashMap::new(),
            places: HashMap::new(),
            pauses: None,
            piece: Duration::ZERO,
            seen,
        }
    }
}

impl Executor for Checker {
    fn devices(&self) -> usize {
        1
    }

    fn clock(&self) -> Clock {
        self.clock
    }

    fn record(&mut self) -> &mut [u8] {
        &mut self.record
    }

    fn image_stage(&mut self) -> &mut [f32] {
        &mut self.stage
    }

    fn tower(&mut self, job: &mut TowerJob) -> Result<(), ExecError> {
        let mut seen = self.seen.lock().unwrap();
        seen.jobs += 1;
        let seed = job.image.name[0];
        let expected = match self.pass {
            Some((s, next)) if s == seed => next,
            Some((s, _)) => {
                seen.complaints.push(format!("image {seed} began while image {s} was in its pass"));
                0
            }
            None => 0,
        };
        if job.units.start != expected || job.units.end <= job.units.start {
            seen.complaints.push(format!("units {:?} after unit {expected}", job.units));
        }
        if job.units.end < UNITS {
            self.pass = Some((seed, job.units.end));
            return Ok(());
        }
        self.pass = None;
        seen.passes += 1;
        let (nx, ny) = (job.image.nx, job.image.ny);
        job.rows =
            (0..nx * ny).flat_map(|j| [f32::from(seed), j as f32, nx as f32, ny as f32]).collect();
        job.ms = 1.0;
        Ok(())
    }

    fn dispatch(&mut self, meta: &StepMeta) -> Result<(), ExecError> {
        self.used = meta.record_bytes;
        Ok(())
    }

    fn collect(&mut self, _spin: Duration, out: &mut StepOutput) -> Result<Woke, ExecError> {
        let view = RecordView::new(&self.record[..self.used]).unwrap();
        std::thread::sleep(self.piece);
        // A step of one prompt wider than the pauses' rows runs in pieces.
        out.paused = match &mut self.pauses {
            Some(pauses) => pauses.step(&view).is_some_and(|done| done < pauses.pieces()),
            None => false,
        };
        // Checkpoint copies run before the rows: the saves read the slots' state,
        // then the restores write it.
        for kind in [StateCopyKind::Save, StateCopyKind::Restore] {
            for i in 0..view.state_copies() {
                let copy = view.state_copy(i);
                if copy.kind != kind {
                    continue;
                }
                match kind {
                    StateCopyKind::Save => {
                        let seed = self.slot_seed.get(&copy.slot).copied().unwrap_or(0);
                        self.places.insert(copy.place, seed);
                    }
                    StateCopyKind::Restore => {
                        let seed = self.places.get(&copy.place).copied().unwrap_or(0);
                        self.slot_seed.insert(copy.slot, seed);
                    }
                }
            }
        }
        // The rows are checked in every piece; only the last one moves the positions on.
        let kept = self.next.clone();
        let mut seen = self.seen.lock().unwrap();
        seen.steps.push((0..view.segments()).map(|s| view.segment(s).n_rows).collect());
        // Which rows take staged rows.
        let mut staged: HashMap<u32, [f32; 4]> = HashMap::new();
        for i in 0..view.image_runs() {
            let run = view.image_run(i);
            for k in 0..run.rows {
                let at = ((run.stage + k) * WIDTH) as usize;
                let row = &self.stage[at..at + 4];
                staged.insert(run.row + k, [row[0], row[1], row[2], row[3]]);
            }
        }
        for s in 0..view.segments() {
            let segment = view.segment(s);
            for k in 0..segment.n_rows {
                let i = segment.row0 + k;
                let (row, rotary) = (view.row(i), view.rotary(i));
                let next = self.next.get(&row.slot).copied();
                let expect = match next {
                    Some(next) if next.cell == row.position => Some(next.rotary),
                    _ if row.position == 0 => Some(0),
                    _ => None,
                };
                match (row.token, staged.get(&i)) {
                    (PAD, Some(&[seed, j, nx, ny])) => {
                        let (j, nx, ny) = (j as u32, nx as u32, ny as u32);
                        self.slot_seed.insert(row.slot, seed as u8);
                        // The image's rotary position, from its first row on.
                        let base = if j == 0 { expect } else { Some(rotary[0]) };
                        if let Some(p) = base
                            && rotary != [p, p + j / nx, p + j % nx, 0]
                        {
                            seen.complaints.push(format!(
                                "row {j} of an image of {nx} x {ny} at cell {} is at {rotary:?} \
                                 with the image at {p}",
                                row.position
                            ));
                        }
                        seen.image_rows += 1;
                        let after =
                            if j + 1 == nx * ny { rotary[0] + nx.max(ny) } else { rotary[0] };
                        self.next.insert(row.slot, Next { cell: row.position + 1, rotary: after });
                    }
                    (PAD, None) => seen
                        .complaints
                        .push(format!("the image cell {} has no staged row", row.position)),
                    (_, Some(_)) => seen
                        .complaints
                        .push(format!("the text cell {} has a staged row", row.position)),
                    (_, None) => {
                        let p = rotary[0];
                        if rotary != [p, p, p, 0] || expect.is_some_and(|e| e != p) {
                            seen.complaints.push(format!(
                                "the text cell {} is at {rotary:?}, after {next:?}",
                                row.position
                            ));
                        }
                        self.next.insert(row.slot, Next { cell: row.position + 1, rotary: p + 1 });
                    }
                }
            }
        }
        out.picks.clear();
        out.scores.clear();
        if out.paused {
            self.next = kept;
            seen.paused += 1;
        } else {
            out.picks.extend((0..view.picked_rows()).map(|_| Pick {
                token: 7,
                logit: 0.0,
                aux: 0.0,
            }));
            // The labels of a decision's question score by the parity of the
            // seed of the picture their sequence read: an image picks a label.
            let mut wanted: Vec<u32> = Vec::new();
            for r in 0..view.runs() {
                let (first, count) = view.run(r);
                wanted.extend((first..first + count).map(|row| view.row(row).slot));
            }
            for i in 0..view.scores() {
                let (row, token) = view.score(i);
                let seed = wanted
                    .get(row as usize)
                    .and_then(|slot| self.slot_seed.get(slot))
                    .copied()
                    .unwrap_or(0);
                let score = if token % 2 == u32::from(seed) % 2 { 4.0 } else { 0.0 };
                out.scores.push(score);
            }
        }
        out.logprobs.clear();
        out.drafts.clear();
        out.draft_probs.clear();
        out.inexact.clear();
        out.devices.clear();
        out.step_ms = Some(1.0);
        Ok(Woke::Spinning)
    }

    fn device_wakes(&self) -> WakeCounts {
        WakeCounts::default()
    }

    fn shutdown(&mut self) {}
}

fn runtime(stage_rows: usize) -> (Runtime, Arc<Mutex<Seen>>) {
    runtime_with(stage_rows, |config| config, |checker| checker)
}

/// [`runtime`] with the config and the executor changed.
fn runtime_with(
    stage_rows: usize,
    config: impl FnOnce(RuntimeConfig) -> RuntimeConfig,
    checker: impl FnOnce(Checker) -> Checker,
) -> (Runtime, Arc<Mutex<Seen>>) {
    runtime_of(Pictures { cache: false, tiles: 0 }, stage_rows, config, checker)
}

fn runtime_of(
    model: Pictures,
    stage_rows: usize,
    config: impl FnOnce(RuntimeConfig) -> RuntimeConfig,
    checker: impl FnOnce(Checker) -> Checker,
) -> (Runtime, Arc<Mutex<Seen>>) {
    let seen = Arc::new(Mutex::new(Seen::default()));
    let config = config(RuntimeConfig {
        pages: 256,
        cells_per_page: 16,
        max_slots: 4,
        window_rows: 1,
        warm_up: false,
        ..RuntimeConfig::default()
    });
    let executor = checker(Checker::new(stage_rows, seen.clone()));
    (Runtime::start(Arc::new(model), Box::new(executor), config).unwrap(), seen)
}

fn ask(runtime: &Runtime, prompt: &str, tokens: u32) -> Run {
    let request = GenerateRequest {
        lora: None,
        model: "pictures".into(),
        prompt: Prompt::Text(prompt.into()),
        sampling: Sampling::default(),
        max_tokens: Some(tokens),
        ..common::request("", None)
    };
    run_one(runtime, request)
}

#[test]
fn image_rows_are_staged_at_their_cells_and_every_row_has_its_rotary_position() {
    // A stage of 5 rows: a piece reads at most that many image rows, so the
    // images of 12 and 6 rows are read in parts.
    let (runtime, seen) = runtime(5);
    // The engine says the model reads images (`/props` of the server).
    assert!(runtime.reads_images("pictures") && !runtime.reads_images("another"));
    let a = "w w [1,4,3] w w w";
    let done = ask(&runtime, a, 6);
    assert_eq!(done.usage.completion_tokens, 6);
    // The same image again, after text of another length, and a second one,
    // tall: its rows come from the store, the new one's from the tower.
    let b = "w [1,4,3] w w [2,2,3] w";
    let done = ask(&runtime, b, 4);
    assert_eq!(done.usage.prompt_tokens, 1 + 14 + 2 + 8 + 1);
    let seen = seen.lock().unwrap();
    assert!(seen.complaints.is_empty(), "{:#?}", seen.complaints);
    assert_eq!(seen.image_rows, 12 + 12 + 6);
    assert_eq!(seen.passes, 2, "the first image's rows were kept");
    drop(seen);
    runtime.shutdown();
}

#[test]
fn prompts_with_images_next_to_each_other_each_get_their_own_rows() {
    let (runtime, seen) = runtime(64);
    let handles: Vec<_> = (0..3u32)
        .map(|i| {
            let prompt = format!("w [{},{},{}] w w", 10 + i, 2 + i, 3);
            let request = GenerateRequest {
                lora: None,
                model: "pictures".into(),
                prompt: Prompt::Text(prompt),
                sampling: Sampling::default(),
                max_tokens: Some(5),
                ..common::request("", None)
            };
            start(&runtime, request).unwrap()
        })
        .collect();
    for handle in handles {
        assert_eq!(handle.finish().usage.completion_tokens, 5);
    }
    let seen = seen.lock().unwrap();
    assert!(seen.complaints.is_empty(), "{:#?}", seen.complaints);
    assert_eq!(seen.image_rows, 6 + 9 + 12);
    assert_eq!(seen.passes, 3);
    drop(seen);
    runtime.shutdown();
}

/// A step of a prompt with an image that the model pauses between its pieces stages the
/// image's rows again in every record that goes on with it, also when the image store let
/// them go meanwhile for another request's image (the store holds one image here).
#[test]
fn a_paused_step_stages_its_image_rows_again_after_the_store_let_them_go() {
    let (runtime, seen) = runtime_with(
        64,
        // One image of 12 rows of 4 values.
        |config| RuntimeConfig { image_rows: 12 * 16, ..config },
        |mut checker| {
            checker.pauses = Some(Pauses::new(20, 40));
            checker.piece = Duration::from_millis(2);
            checker
        },
    );
    // The first image's rows come into the store with a short prompt; the long one then
    // reads them in its first step, which pauses.
    assert_eq!(ask(&runtime, "w [1,4,3] w", 2).usage.completion_tokens, 2);
    let words = |n: usize| vec!["w"; n].join(" ");
    let long = format!("{} [1,4,3] {}", words(10), words(30));
    let request = |prompt: String, tokens: u32| GenerateRequest {
        lora: None,
        model: "pictures".into(),
        prompt: Prompt::Text(prompt),
        sampling: Sampling::default(),
        max_tokens: Some(tokens),
        ..common::request("", None)
    };
    let long_run = start(&runtime, request(long, 4)).unwrap();
    let deadline = std::time::Instant::now() + Duration::from_secs(20);
    while seen.lock().unwrap().paused < 1 {
        assert!(std::time::Instant::now() < deadline, "the step never paused");
        std::thread::sleep(Duration::from_micros(200));
    }
    // Another image while the long prompt's step is paused: the store keeps it in place of
    // the first.
    let short = start(&runtime, request("w [2,2,3] w".into(), 3)).unwrap();
    assert_eq!(short.finish().usage.completion_tokens, 3);
    assert_eq!(long_run.finish().usage.completion_tokens, 4);
    let seen = seen.lock().unwrap();
    assert!(seen.complaints.is_empty(), "{:#?}", seen.complaints);
    assert!(seen.paused >= 2, "{} pauses", seen.paused);
    assert_eq!(seen.passes, 2, "the paused step's rows were held for it, not computed again");
    drop(seen);
    runtime.shutdown();
}

/// A short prompt beside a long one makes their step small only when it can end in it: not while
/// an image of it is not computed, and at once in the step whose tower pass computed the last.
#[test]
fn a_prompt_that_waits_for_an_image_does_not_make_the_shared_step_small() {
    let (runtime, seen) = runtime_of(
        Pictures { cache: false, tiles: 8 },
        64,
        |config| config,
        |mut checker| {
            checker.piece = Duration::from_millis(3);
            checker
        },
    );
    let request = |prompt: String| GenerateRequest {
        lora: None,
        model: "pictures".into(),
        prompt: Prompt::Text(prompt),
        sampling: Sampling::default(),
        max_tokens: Some(1),
        ..common::request("", None)
    };
    let long = start(&runtime, request(vec!["w"; 3000].join(" "))).unwrap();
    let deadline = std::time::Instant::now() + Duration::from_secs(20);
    while seen.lock().unwrap().steps.len() < 2 {
        assert!(std::time::Instant::now() < deadline, "the long prompt never ran");
        std::thread::sleep(Duration::from_micros(200));
    }
    // The tower computes one image a step: 8 of the 12 rows come before the second.
    start(&runtime, request("w w [1,1,2] w [2,1,2] w".into())).unwrap().finish();
    long.finish();
    let seen = seen.lock().unwrap();
    assert!(seen.complaints.is_empty(), "{:#?}", seen.complaints);
    let shared: Vec<u32> =
        seen.steps.iter().filter(|rows| rows.len() == 2).map(|rows| rows.iter().sum()).collect();
    assert_eq!(shared, [64, 8], "{:?}", seen.steps);
    drop(seen);
    runtime.shutdown();
}

/// An image of more rows than the tower takes is refused when its request comes in, by name:
/// its pass would fail on the device, and a failed pass ends every request of the engine. The
/// tower never sees it, and the requests beside and after it run.
#[test]
fn an_image_of_more_rows_than_the_tower_takes_ends_only_its_request() {
    let (runtime, seen) = runtime(64);
    let request = |prompt: &str| GenerateRequest {
        lora: None,
        model: "pictures".into(),
        prompt: Prompt::Text(prompt.into()),
        sampling: Sampling::default(),
        max_tokens: Some(4),
        ..common::request("", None)
    };
    let beside = start(&runtime, request("w [1,4,3] w w")).unwrap();
    // 9 x 8 = 72 rows; the tower takes 64.
    let error = start(&runtime, request("w [2,9,8] w")).unwrap().failure();
    let EngineError::InvalidRequest(message) = &error else { panic!("{error}") };
    assert!(message.contains("72 rows") && message.contains("at most 64"), "{message}");
    assert_eq!(beside.finish().usage.completion_tokens, 4);
    // The largest image the tower takes runs.
    assert_eq!(ask(&runtime, "w [3,8,8] w", 3).usage.completion_tokens, 3);
    let seen = seen.lock().unwrap();
    assert!(seen.complaints.is_empty(), "{:#?}", seen.complaints);
    assert_eq!(seen.passes, 2, "the image of 72 rows never reached the tower");
    drop(seen);
    runtime.shutdown();
}

// --- decisions with pictures ------------------------------------------------

/// The runtime of a model that decides with pictures: with a prefix cache of
/// checkpoints, or without a cache when `cache` is false.
fn decision_runtime(cache: bool) -> (Runtime, Arc<Mutex<Seen>>) {
    let seen = Arc::new(Mutex::new(Seen::default()));
    let config = RuntimeConfig {
        pages: 256,
        cells_per_page: 16,
        max_slots: 4,
        window_rows: 1,
        warm_up: false,
        cache_ram: 64 * CHECKPOINT,
        checkpoint_prompt_interval: 16,
        checkpoint_generation_interval: 32,
        ..RuntimeConfig::default()
    };
    let executor = Checker::new(64, seen.clone());
    let model = Arc::new(Pictures { cache, tiles: 0 });
    (Runtime::start(model, Box::new(executor), config).unwrap(), seen)
}

/// Labels of tokens the model has: the letters, `y` and `n`, and the digits.
fn labels() -> Labels {
    let byte = |c: u8| u32::from(c);
    let mut singles: Vec<u32> = (b'A'..=b'Z').map(byte).collect();
    singles.extend([byte(b'y'), byte(b'n')]);
    singles.extend((b'0'..=b'9').map(byte));
    Labels { singles, pairs: Vec::new() }
}

fn string(text: &str) -> Json {
    Json::String(text.into())
}

/// A picture of 2 x 2 pixels whose first byte is `seed`: the tower's rows
/// repeat the seed, and two pictures of this size differ in it.
fn picture(seed: u8) -> Image {
    Image {
        at: 0,
        width: 2,
        height: 2,
        pixels: Arc::new(vec![seed, 1, 2, seed, 1, 2, seed, 1, 2, seed, 1, 2]),
    }
}

fn questions(n: usize) -> Vec<Question> {
    (0..n)
        .map(|i| Question {
            id: format!("q{i}"),
            instructions: string(&format!("What is in the picture {i}?")),
            kind: QuestionKind::Choice {
                options: vec![
                    ChoiceOption { key: "first".into(), description: Json::Null },
                    ChoiceOption { key: "second".into(), description: Json::Null },
                ],
            },
        })
        .collect()
}

/// A decision about `picture(seed)` with `n` questions.
fn decision(seed: u8, n: usize) -> DecisionRequest {
    DecisionRequest {
        model: "pictures".into(),
        state: string("Look at the picture above."),
        images: vec![picture(seed)],
        questions: questions(n),
        priority: 0,
        id: fresh_id(),
    }
}

/// The choice the checker's scores give `picture(seed)`: the label whose
/// token has the seed's parity, `A` (odd) for the first option or `B` (even)
/// for the second.
fn expected(seed: u8) -> &'static str {
    if seed % 2 == 1 { "first" } else { "second" }
}

fn decide(runtime: &Runtime, request: DecisionRequest) -> DecisionResult {
    let (tx, rx) = mpsc::channel();
    runtime
        .decide_with(request, DecisionSink::new(move |o| tx.send(o).unwrap()), &labels())
        .unwrap();
    match rx.recv_timeout(Duration::from_secs(60)).expect("the decision ended") {
        DecisionOutcome::Decided(result) => result,
        other => panic!("not decided: {other:?}"),
    }
}

fn chosen(answer: &ares_api::Answer) -> &str {
    match &answer.verdict {
        ares_api::Verdict::Choice { choice, .. } => choice,
        other => panic!("not a choice: {other:?}"),
    }
}

/// Eight questions share one picture: the tower runs once and the picture's
/// rows are read once, in the parent's step; every fork answers from the
/// checkpoint.
#[test]
fn eight_questions_and_one_picture_run_the_tower_once_and_read_its_rows_once() {
    let (runtime, seen) = decision_runtime(true);
    let result = decide(&runtime, decision(11, 8));
    assert_eq!(result.answers.len(), 8);
    for answer in &result.answers {
        assert_eq!(chosen(answer), expected(11), "{}", answer.question);
    }
    let seen = seen.lock().unwrap();
    assert!(seen.complaints.is_empty(), "{:#?}", seen.complaints);
    assert_eq!(seen.passes, 1, "the tower ran once for the decision");
    assert_eq!(seen.image_rows, 4, "the picture's four rows were read once");
    drop(seen);
    runtime.shutdown();
}

/// Two pictures of one size have the same tokens (pad tokens); their cached
/// cells must still be told apart, so the second decision computes its
/// picture and answers for it rather than from the first's checkpoint.
#[test]
fn two_decisions_with_different_pictures_of_one_size_each_get_its_answer() {
    let (runtime, seen) = decision_runtime(true);
    let first = decide(&runtime, decision(10, 2));
    let second = decide(&runtime, decision(11, 2));
    for answer in &first.answers {
        assert_eq!(chosen(answer), expected(10), "{}", answer.question);
    }
    for answer in &second.answers {
        assert_eq!(chosen(answer), expected(11), "{}", answer.question);
    }
    assert_ne!(chosen(&first.answers[0]), chosen(&second.answers[0]));
    assert_eq!(first.usage.cached_prompt_tokens, 0, "a cold engine");
    assert_eq!(second.usage.cached_prompt_tokens, 0, "the cell names tell the pictures apart");
    let seen = seen.lock().unwrap();
    assert!(seen.complaints.is_empty(), "{:#?}", seen.complaints);
    assert_eq!(seen.passes, 2, "the second picture's rows were computed too");
    assert_eq!(seen.image_rows, 8, "each picture's four rows were read once");
    drop(seen);
    runtime.shutdown();
}

/// Without a cache the forks compute the picture's cells again, carrying its
/// spans themselves: the rows are staged at every fork's cells and the
/// answers are those of the cached decision.
#[test]
fn a_fork_that_finds_nothing_in_the_cache_answers_the_same() {
    let (cached, _) = decision_runtime(true);
    let (uncached, seen) = decision_runtime(false);
    let warm = decide(&cached, decision(11, 3));
    let cold = decide(&uncached, decision(11, 3));
    assert_eq!(cold.answers, warm.answers);
    for answer in &cold.answers {
        assert_eq!(chosen(answer), expected(11), "{}", answer.question);
    }
    let seen = seen.lock().unwrap();
    assert!(seen.complaints.is_empty(), "{:#?}", seen.complaints);
    assert_eq!(seen.passes, 1, "the image store kept the rows after the parent's pass");
    assert_eq!(seen.image_rows, 4 + 3 * 4, "the parent and each fork read the picture's rows");
    drop(seen);
    cached.shutdown();
    uncached.shutdown();
}

/// A decision of one question has no parent: its one fork carries the picture
/// itself.
#[test]
fn a_decision_of_one_question_carries_its_picture_itself() {
    let (runtime, seen) = decision_runtime(true);
    let result = decide(&runtime, decision(11, 1));
    assert_eq!(result.answers.len(), 1);
    assert_eq!(chosen(&result.answers[0]), expected(11));
    let seen = seen.lock().unwrap();
    assert!(seen.complaints.is_empty(), "{:#?}", seen.complaints);
    assert_eq!(seen.passes, 1);
    assert_eq!(seen.image_rows, 4);
    drop(seen);
    runtime.shutdown();
}

/// Flide's limits count the picture's rows: a state that fits without them
/// crosses `MAX_BRANCH_TOKENS` with them.
#[test]
fn the_token_limits_count_a_pictures_rows() {
    let (runtime, _seen) = decision_runtime(false);
    let labels = labels();
    let qs = questions(1);
    let rendered = qs[0].render(&labels).unwrap();
    let model = Pictures { cache: false, tiles: 0 };
    let empty = model.encode(&question_prompt(&string(""), &rendered.text)).unwrap().len();
    // A state of one token a byte, two tokens short of the branch limit.
    let len = ares_api::MAX_BRANCH_TOKENS - 2 - empty;
    let state = string(&"s".repeat(len));
    let text = model.encode(&question_prompt(&state, &rendered.text)).unwrap();
    assert_eq!(text.len(), ares_api::MAX_BRANCH_TOKENS - 2);
    let with_picture = question_prompt_with_images(&state, &rendered.text, &[picture(11)]);
    let longest = model.encode(&with_picture).unwrap().len();
    assert_eq!(longest, ares_api::MAX_BRANCH_TOKENS + 4, "two markers and four rows");
    let request = DecisionRequest { state, ..decision(11, 1) };
    let (tx, _rx) = mpsc::channel();
    let error = runtime
        .decide_with(
            request,
            DecisionSink::new(move |o| {
                let _ = tx.send(o);
            }),
            &labels,
        )
        .unwrap_err();
    let EngineError::InvalidRequest(message) = &error else { panic!("{error}") };
    assert!(message.contains("limit is 32768"), "{message}");
    assert!(message.contains(&longest.to_string()), "{message}");
    runtime.shutdown();
}
