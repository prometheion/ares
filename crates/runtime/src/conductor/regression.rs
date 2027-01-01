//! Tests of the conductor run on the host: its slot cleanup and queued restores, and what a
//! request counts of the experts of its steps.

use std::sync::Mutex;
use std::sync::mpsc;
use std::time::Instant;

use ares_api::{DecisionOutcome, DecisionSink, EventSink, Json, Question, QuestionKind};

use crate::model::Split;
use crate::ram::PinnedRam;
use crate::record::StateCopyKind;
use crate::synthetic::{SyntheticConfig, SyntheticModel};
use crate::testing::{HostExecutor, TestMachine};

use super::*;

const CHECKPOINT: u64 = 4096;

/// The host executor, recording whether the books were retired when its devices are shut down.
struct RetireProbe {
    inner: HostExecutor,
    ram: PinnedRam,
    retired_at_shutdown: Arc<Mutex<Option<bool>>>,
}

impl Executor for RetireProbe {
    fn devices(&self) -> usize {
        self.inner.devices()
    }

    fn clock(&self) -> Clock {
        self.inner.clock()
    }

    fn record(&mut self) -> &mut [u8] {
        self.inner.record()
    }

    fn dispatch(&mut self, meta: &StepMeta) -> Result<(), ExecError> {
        self.inner.dispatch(meta)
    }

    fn wait_for_step(&mut self, spin: Duration, limit: Duration) -> bool {
        self.inner.wait_for_step(spin, limit)
    }

    fn step_share(&self) -> Option<f64> {
        self.inner.step_share()
    }

    fn collect(&mut self, spin: Duration, out: &mut StepOutput) -> Result<crate::Woke, ExecError> {
        self.inner.collect(spin, out)
    }

    fn transfer(&mut self, batch: &mut [crate::Transfer]) -> Result<(), ExecError> {
        self.inner.transfer(batch)
    }

    fn checkpoint_ram(&self) -> u64 {
        self.inner.checkpoint_ram()
    }

    fn ram(&self) -> Option<PinnedRam> {
        Some(self.ram.clone())
    }

    fn device_wakes(&self) -> crate::WakeCounts {
        self.inner.device_wakes()
    }

    fn shutdown(&mut self) {
        *self.retired_at_shutdown.lock().unwrap() = Some(self.ram.is_retired());
        self.inner.shutdown();
    }
}

/// The books are retired only after the devices have been shut down.
#[test]
fn the_books_are_retired_only_after_the_devices_are_shut_down() {
    let dir = std::env::temp_dir().join(format!("ares-retire-probe-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let mut spec = SyntheticConfig::small(Split::Single, 1);
    spec.context_length = 1024;
    spec.prefix_cache = Some(CHECKPOINT);
    spec.durable = Some(1);
    let model = Arc::new(SyntheticModel::new(spec).unwrap());
    let machine = TestMachine::new(64 << 30);
    let ram = PinnedRam::following(1 << 20, machine.machine());
    let retired_at_shutdown = Arc::new(Mutex::new(None));
    let host = HostExecutor::new(model.clone(), model.config().max_rows, 4)
        .with_pool(64, 4)
        .with_ram(ram.clone());
    let exec = RetireProbe {
        inner: host,
        ram: ram.clone(),
        retired_at_shutdown: retired_at_shutdown.clone(),
    };
    let config = RuntimeConfig {
        pages: 64,
        cells_per_page: 4,
        max_slots: 4,
        window_rows: 1,
        warm_up: false,
        cache_ram: 8 * CHECKPOINT,
        checkpoint_prompt_interval: 4,
        checkpoint_generation_interval: 8,
        ssd: Some(crate::SsdConfig { min_cells: 48, ..crate::SsdConfig::new(&dir, 1 << 30) }),
        ..RuntimeConfig::default()
    };
    let (tx, rx) = mpsc::channel();
    let mut conductor = Conductor::new(model, config, Box::new(exec), rx, None);
    let _events = submit(&mut conductor, RequestId(1), &"a".repeat(200), Some(4), true);
    drive(&mut conductor);
    tx.send(Command::Shutdown).unwrap();
    drop(tx);
    conductor.run();
    let seen = *retired_at_shutdown.lock().unwrap();
    assert_eq!(seen, Some(false), "the books were retired before the devices were shut down");
    assert!(ram.is_retired(), "the books stay retired after the engine ended");
    let _ = std::fs::remove_dir_all(&dir);
}

type Records = Arc<Mutex<Vec<Vec<(StateCopyKind, u32, u32)>>>>;

fn conductor(
    configure: impl FnOnce(&mut SyntheticConfig),
    adjust: impl FnOnce(&mut RuntimeConfig),
    records: Option<Records>,
) -> Conductor {
    let mut spec = SyntheticConfig::small(Split::Single, 1);
    spec.context_length = 1024;
    spec.prefix_cache = Some(CHECKPOINT);
    configure(&mut spec);
    let model = Arc::new(SyntheticModel::new(spec).unwrap());
    let mut config = RuntimeConfig {
        pages: 64,
        cells_per_page: 4,
        max_slots: 4,
        window_rows: 1,
        warm_up: false,
        cache_ram: 8 * CHECKPOINT,
        checkpoint_prompt_interval: 4,
        checkpoint_generation_interval: 8,
        ..RuntimeConfig::default()
    };
    adjust(&mut config);
    let mut host = HostExecutor::new(model.clone(), model.config().max_rows, config.max_slots)
        .with_pool(config.pages, config.cells_per_page);
    if let Some(records) = records {
        host = host.with_observer(move |record| {
            let copies = (0..record.state_copies())
                .map(|i| {
                    let copy = record.state_copy(i);
                    (copy.kind, copy.slot, copy.place)
                })
                .collect();
            records.lock().unwrap().push(copies);
        });
    }
    let (_tx, rx) = mpsc::channel();
    Conductor::new(model, config, Box::new(host), rx, None)
}

fn pump(c: &mut Conductor) {
    let Some(cache) = &mut c.cache else { return };
    cache.hold_writes(false);
    cache.pump(&mut c.pool, &mut *c.exec);
    let dropped = cache.trim(&mut c.pool, &mut *c.exec);
    c.stats.counters.checkpoints_dropped += u64::from(dropped);
}

fn drive(c: &mut Conductor) {
    for _ in 0..500 {
        if c.active == 0 && c.waiting.is_empty() {
            return;
        }
        pump(c);
        c.step(Instant::now());
    }
    panic!("the conductor did not settle: active={} waiting={}", c.active, c.waiting.len());
}

fn submit(
    c: &mut Conductor,
    id: RequestId,
    text: &str,
    max_tokens: Option<u32>,
    cache: bool,
) -> mpsc::Receiver<Event> {
    let (tx, rx) = mpsc::channel();
    let submission = Submission {
        id,
        prompt: text.bytes().map(u32::from).collect(),
        boundaries: Vec::new(),
        images: Vec::new(),
        max_tokens,
        stop: Watch::new(&[], None),
        sampling: Sampling::default(),
        draft: false,
        cache,
        filter: None,
        priority: 0,
        displace: false,
        sink: EventSink::new(move |event| tx.send(event).is_ok()),
        role: Role::Request,
        lora: Vec::new(),
        lora_key: Vec::new(),
    };
    c.handle(Command::Submit(Box::new(submission)));
    rx
}

/// Runs a two-question decision until its two forks wait in line for the step
/// that would start them, with the parent's state checkpointed.
fn decision_forks(c: &mut Conductor, id: RequestId) -> mpsc::Receiver<DecisionOutcome> {
    let state = b"12345678";
    let prompt = |suffix: &str| {
        let mut tokens: Vec<u32> = state.iter().map(|b| u32::from(*b)).collect();
        tokens.extend(suffix.bytes().map(u32::from));
        tokens
    };
    let question = |id: String| Question {
        id,
        instructions: Json::String("?".into()),
        kind: QuestionKind::Noul { when_true: Json::String("yes".into()), when_false: Json::Null },
    };
    let (tx, rx) = mpsc::channel();
    c.take_decision(DecisionSubmission {
        id,
        questions: vec![question("q0".into()), question("q1".into())],
        prompts: vec![prompt("y"), prompt("n")],
        images: vec![Vec::new(), Vec::new()],
        labels: vec![vec![u32::from(b'y')], vec![u32::from(b'n')]],
        shared: state.len(),
        priority: 0,
        sink: DecisionSink::new(move |outcome| {
            let _ = tx.send(outcome);
        }),
        lora: Vec::new(),
        lora_key: Vec::new(),
    });
    for _ in 0..20 {
        if c.waiting.len() == 2 && c.active == 0 {
            return rx;
        }
        pump(c);
        c.step(Instant::now());
    }
    panic!("the decision's parent did not end: waiting={} active={}", c.waiting.len(), c.active);
}

fn fork_slots(c: &Conductor) -> Vec<u32> {
    (0..c.slots.len()).filter(|slot| c.slots[*slot].is_some()).map(|slot| slot as u32).collect()
}

fn part_for(c: &Conductor, slot: u32) -> StepPart {
    let a = c.slots[slot as usize].as_ref().expect("a running fork");
    StepPart {
        slot,
        seq: a.seq,
        rows: 1,
        kind: PartKind::Prefill { completes: false },
        from: a.state_pos(),
        replay: false,
    }
}

#[test]
fn a_decision_cascade_during_a_fault_prunes_the_siblings_before_verification() {
    let mut c = conductor(|_| {}, |_| {}, None);
    let outcome = decision_forks(&mut c, RequestId(10));
    c.let_waiting_in();
    let slots = fork_slots(&c);
    assert_eq!(slots.len(), 2);
    assert_eq!(
        c.cache.as_ref().unwrap().restore_count(),
        2,
        "both forks restore the parent's state"
    );

    c.parts.clear();
    c.inner_due.clear();
    for &slot in &slots {
        let part = part_for(&c, slot);
        c.parts.push(part);
        c.inner_due.push((slot, 4));
    }
    c.reserve_inner();
    assert_eq!(c.inner.len(), 2);
    assert_eq!(c.cache.as_ref().unwrap().reserved_count(), 2);

    c.drop_faulted_parts(&[SequenceFault::new(slots[0], "injected fault")]);
    // Before pruning the cascade's sibling here, this panics on the retired slot.
    c.verify_lengths();
    assert!(c.parts.is_empty());
    assert!(c.inner.is_empty());
    assert!(c.inner_due.is_empty());
    assert_eq!(c.cache.as_ref().unwrap().restore_count(), 0);
    assert_eq!(c.cache.as_ref().unwrap().reserved_count(), 0);
    assert!(c.slots.iter().all(Option::is_none));
    assert_eq!(c.active, 0);
    assert!(c.decisions.is_empty());
    assert!(outcome.try_recv().is_ok(), "the decision ended");
}

#[test]
fn a_decision_cascade_during_grow_parts_prunes_before_reserving_places() {
    let mut c = conductor(|_| {}, |_| {}, None);
    let outcome = decision_forks(&mut c, RequestId(11));
    c.let_waiting_in();
    let slots = fork_slots(&c);
    assert_eq!(slots.len(), 2);
    assert_eq!(c.cache.as_ref().unwrap().restore_count(), 2);

    c.parts.clear();
    c.inner_due.clear();
    for (i, &slot) in slots.iter().enumerate() {
        let mut part = part_for(&c, slot);
        // The first fork fits in one page, the second needs two it cannot get.
        part.rows = if i == 0 { 1 } else { 5 };
        c.parts.push(part);
        c.inner_due.push((slot, 4));
    }
    // Leave one free page: the first fork grows into it, the second runs out
    // and retires the decision, cascading to the first fork already kept.
    let free = c.pool.free_pages();
    let per_page = c.pool.cells_per_page();
    assert!(free > 1, "need spare pages to fill");
    let mut held = Sequence::new();
    held.append(&mut c.pool, u64::from((free - 1) * per_page)).unwrap();
    assert_eq!(c.pool.free_pages(), 1);

    c.grow_parts(&Outcome::default());
    assert!(c.parts.is_empty(), "the kept sibling of the retired fork is stale");
    assert!(c.inner_due.is_empty());
    assert_eq!(c.cache.as_ref().unwrap().restore_count(), 0);
    c.reserve_inner();
    assert!(c.inner.is_empty(), "a retired sibling took a checkpoint place");
    assert_eq!(c.cache.as_ref().unwrap().reserved_count(), 0);
    assert!(c.slots.iter().all(Option::is_none));
    assert!(c.decisions.is_empty());
    assert!(outcome.try_recv().is_ok(), "the decision ended");
    held.release(&mut c.pool);
}

#[test]
fn a_slot_retired_without_keeping_does_not_restore_into_its_next_request() {
    let records = Arc::new(Mutex::new(Vec::new()));
    let mut c = conductor(|_| {}, |config| config.max_slots = 1, Some(records.clone()));
    let prompt = "the state of this prompt is kept across turns";
    let _first = submit(&mut c, RequestId(1), prompt, Some(1), true);
    drive(&mut c);
    // Carry the first request's end state to the devices before the next turn.
    let _flush = submit(&mut c, RequestId(2), "flush the saved checkpoint", Some(1), false);
    drive(&mut c);
    records.lock().unwrap().clear();

    let _second = submit(&mut c, RequestId(3), prompt, Some(1), true);
    c.let_waiting_in();
    assert!(c.slots[0].is_some());
    assert_eq!(c.cache.as_ref().unwrap().restore_count(), 1, "the follow-up queues a restore");
    c.retire_with(0, FinishReason::Cancelled, false);
    assert_eq!(c.cache.as_ref().unwrap().restore_count(), 0, "the restore went with the slot");

    records.lock().unwrap().clear();
    let _reused = submit(&mut c, RequestId(4), "another prompt reuses the slot", Some(1), true);
    drive(&mut c);
    let seen = records.lock().unwrap();
    let restores: Vec<_> =
        seen.iter().flatten().filter(|(kind, ..)| *kind == StateCopyKind::Restore).collect();
    assert!(restores.is_empty(), "a stale restore reached the reused slot: {restores:?}");
}

/// A conductor over a model that plays one that streams its experts (`counting`) or not, with
/// neither the prompt cache nor drafts, and with the steps of a warm-up before the requests.
fn counting_conductor(counting: bool) -> (Conductor, Arc<SyntheticModel>) {
    let mut spec = SyntheticConfig::small(Split::Single, 1);
    spec.context_length = 1024;
    let model = SyntheticModel::new(spec).unwrap();
    let model = Arc::new(if counting { model.counting_experts() } else { model });
    let config = RuntimeConfig {
        pages: 64,
        cells_per_page: 4,
        max_slots: 4,
        window_rows: 1,
        warm_up: true,
        ..RuntimeConfig::default()
    };
    let host = HostExecutor::new(model.clone(), model.config().max_rows, config.max_slots)
        .with_pool(config.pages, config.cells_per_page);
    let (_tx, rx) = mpsc::channel();
    let mut conductor = Conductor::new(model.clone(), config, Box::new(host), rx, None);
    // The runtime warms its conductor up before the first request.
    conductor.warm_up().unwrap();
    (conductor, model)
}

fn usage_of(events: &mpsc::Receiver<Event>) -> Usage {
    events
        .try_iter()
        .find_map(|event| match event {
            Event::Done { usage, .. } => Some(usage),
            _ => None,
        })
        .expect("the request ended")
}

/// A request's report has the experts of the steps it ran in, so that a slow request can be
/// explained when several run at once (#310). The synthetic model counts a pick and a hit for
/// every row of a step, a miss from RAM and 10 µs of waiting for every step.
#[test]
fn a_request_counts_the_experts_of_the_steps_it_ran_in() {
    // Alone, every step is its own: a pick for each row of its prompt and of every token after
    // the first, which comes out of the prompt's last step. The warm-up's steps before it are
    // no request's.
    let (mut c, model) = counting_conductor(true);
    assert!(model.expert_counts().unwrap().picks > 0, "the warm-up ran steps");
    let alone = submit(&mut c, RequestId(1), "the experts of one", Some(8), false);
    drive(&mut c);
    let usage = usage_of(&alone);
    let experts = usage.experts.expect("a model that streams its experts counts them");
    let rows = u64::from(usage.prompt_tokens + usage.completion_tokens - 1);
    assert_eq!((experts.picks, experts.hits), (rows, rows), "{experts:?}");
    assert!(experts.from_ram >= u64::from(usage.completion_tokens), "{experts:?}");
    assert_eq!(experts.wait_us, 10 * experts.from_ram);
    assert_eq!((experts.from_disk, experts.on_their_way), (0, 0));

    // What runs between steps may drop what the model counted (a real model's fill of its
    // tiers does): the next request counts its own steps all the same.
    model.drop_expert_counts();
    let after = submit(&mut c, RequestId(5), "the experts of one", Some(8), false);
    drive(&mut c);
    let usage = usage_of(&after);
    let rows = u64::from(usage.prompt_tokens + usage.completion_tokens - 1);
    assert_eq!(usage.experts.unwrap().picks, rows);

    // Two at once share their steps: each counts all the rows of the steps it ran in, its own
    // and the other's.
    let (mut c, _) = counting_conductor(true);
    let first = submit(&mut c, RequestId(2), "the experts of one", Some(8), false);
    let second = submit(&mut c, RequestId(3), "and of another one", Some(8), false);
    drive(&mut c);
    for usage in [usage_of(&first), usage_of(&second)] {
        let experts = usage.experts.unwrap();
        let own = u64::from(usage.prompt_tokens + usage.completion_tokens - 1);
        assert!(experts.picks > own, "{} picks, {own} rows of its own", experts.picks);
    }

    // A model that does not stream its experts says nothing of them.
    let (mut c, _) = counting_conductor(false);
    let plain = submit(&mut c, RequestId(4), "no experts", Some(4), false);
    drive(&mut c);
    assert_eq!(usage_of(&plain).experts, None);
}
