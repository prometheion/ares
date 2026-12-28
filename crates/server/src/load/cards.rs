//! How a mixture is spread over several cards at its first load: the ways it could be spread,
//! the price of a step each measured, and the way taken.
//!
//! The prices only count where every expert has a place in VRAM or RAM: where a way reads the
//! drive the hot experts of the price steps do not show what their reads cost.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use ares_api::Engine;
use ares_gguf::Gguf;
use ares_model::files::fingerprint;

use super::{LoadError, Loaded, devices, drafters, join, mixture};
use crate::models::Site;
use crate::plan::{DEFAULT_PARALLEL, DraftDevice, LoadOptions, SplitKind};

/// How much cheaper another way's cost must be than the standing way's: a cost ratio below
/// `1 / 1.06`, since the cost is a product of two step times and 3 % on each is within what two
/// loads differ by.
const WORTH: f64 = 1.0 / 1.06;

/// The ways a trial may load: all the cards as a load chooses, a range of layers on each card,
/// and the main card alone.
const TRIAL_WAYS: u32 = 3;

/// The most minutes one way may take at its first measurement, for the notice of a first start.
const WAY_MINUTES: u64 = 2;

/// The decision of a first start that the trial of the ways settles.
const DECISION: &str = "the split over the cards";

/// How a mixture is spread over the devices of a load that names no split.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Way {
    All,
    Layers,
    Main,
}

impl Way {
    /// `all`, `layers`, `main`: the first line of the file it is kept in.
    fn name(self) -> &'static str {
        match self {
            Way::All => "all",
            Way::Layers => "layers",
            Way::Main => "main",
        }
    }

    fn read(name: &str) -> Option<Self> {
        match name {
            "all" => Some(Way::All),
            "layers" => Some(Way::Layers),
            "main" => Some(Way::Main),
            _ => None,
        }
    }

    /// `options` with the split of this way.
    fn options(self, options: &LoadOptions) -> LoadOptions {
        let split = match self {
            Way::All => None,
            Way::Layers => Some(SplitKind::Layer),
            Way::Main => Some(SplitKind::Single),
        };
        LoadOptions { split, ..options.clone() }
    }

    /// For the log: `over all cards as a load chooses`, `a range of layers on each card`,
    /// `on the main card alone`.
    fn words(self) -> &'static str {
        match self {
            Way::All => "over all cards as a load chooses",
            Way::Layers => "a range of layers on each card",
            Way::Main => "on the main card alone",
        }
    }

    /// For the step line of a first start: what the load of this way does.
    fn doing(self) -> &'static str {
        match self {
            Way::All => "loads it over all cards",
            Way::Layers => "loads a range of layers on each card",
            Way::Main => "loads it on the main card alone",
        }
    }
}

/// What a loaded way measured.
#[derive(Clone, Debug, PartialEq)]
struct Side {
    /// The price of a step in ms, by its rows (`Calibration::step_ms`).
    step_ms: Vec<(u32, f64)>,
    /// The tokens of context it serves.
    context: u32,
    /// Whether some experts have no place in VRAM or RAM (`Model::passes_read_the_drive`): the
    /// prices do not show what their reads cost.
    reads_drive: bool,
}

impl Side {
    /// The price of a step of `rows` rows, where it measured that size exactly.
    fn price(&self, rows: u32) -> Option<f64> {
        self.step_ms.iter().find(|(of, _)| *of == rows).map(|(_, ms)| *ms)
    }

    /// The product of the price of a step of `rows` and one of `wide`, in ms squared; `None`
    /// where it measured not both.
    fn cost(&self, rows: u32, wide: u32) -> Option<f64> {
        Some(self.price(rows)? * self.price(wide)?)
    }
}

/// What loads and measures, so that a test decides over made-up prices.
trait Bench {
    type Loaded;
    fn load(&mut self, way: Way) -> Result<Self::Loaded, LoadError>;
    fn unload(&mut self, loaded: Self::Loaded);
    /// `None` where the prices were not measured.
    fn side(&self, loaded: &Self::Loaded) -> Option<Side>;
    /// The devices the model is on, and whether every one works on every layer.
    fn devices(&self, loaded: &Self::Loaded) -> (usize, bool);
    fn stopped(&self) -> bool;
}

/// What a trial decided: the way, and the numbers in words.
struct Verdict {
    way: Way,
    why: String,
}

/// The largest number of rows up to `parallel.min(8)` that every side measured, and the largest
/// that every side measured; `None` where they measured no size in common.
fn common(sides: &[(Way, Side)], parallel: u32) -> Option<(u32, u32)> {
    let mut rows: Option<BTreeSet<u32>> = None;
    for (_, side) in sides {
        let of: BTreeSet<u32> = side.step_ms.iter().map(|(rows, _)| *rows).collect();
        rows = Some(match rows {
            Some(so_far) => so_far.intersection(&of).copied().collect(),
            None => of,
        });
    }
    let rows = rows?;
    let narrow = *rows.iter().rev().find(|rows| **rows <= parallel.min(8))?;
    let wide = *rows.iter().next_back()?;
    Some((narrow, wide))
}

/// The way that is taken of those measured, `Way::All` first.
fn fastest(sides: &[(Way, Side)], parallel: u32) -> Way {
    let Some((rows, wide)) = common(sides, parallel) else { return Way::All };
    let Some(all) = sides.iter().find(|(way, _)| *way == Way::All).map(|(_, side)| side) else {
        return Way::All;
    };
    let Some(base) = all.cost(rows, wide) else { return Way::All };
    let mut fastest = Way::All;
    let mut cheapest = base;
    for (way, side) in sides {
        if *way == Way::All || side.reads_drive || side.context < all.context {
            continue;
        }
        let Some(cost) = side.cost(rows, wide) else { continue };
        if cost / cheapest < WORTH {
            fastest = *way;
            cheapest = cost;
        }
    }
    fastest
}

/// The numbers of every way in words, for the verdict.
fn why(sides: &[(Way, Side)], parallel: u32) -> String {
    let Some((rows, wide)) = common(sides, parallel) else {
        return "the ways measured no step size in common".to_owned();
    };
    let at = |side: &Side, rows: u32| side.price(rows).expect("a size every way measured");
    let said = join(
        sides.iter().map(|(way, side)| match rows == wide {
            true => format!("{:.1} ms {}", at(side, rows), way.words()),
            false => format!("{:.1} and {:.0} ms {}", at(side, rows), at(side, wide), way.words()),
        }),
        ", ",
    );
    match rows == wide {
        true => format!("a step of {rows} rows took {said}"),
        false => format!("a step of {rows} rows and one of {wide} took {said}"),
    }
}

/// What a kept way holds for: the setup [`drafters::setup`] names, and what else of a load
/// changes which way is fastest.
fn key(options: &LoadOptions, site: &Site, gguf: &Gguf) -> String {
    format!(
        "{} mmproj {:?} {:?} loras {:?} prune {:?} batch {:?} ubatch {:?} ways {WAYS}",
        drafters::setup(&LoadOptions { ram: site.named_ram, ..options.clone() }, gguf),
        options.mmproj,
        options.mmproj_weights,
        options.loras,
        options.expert_prune,
        options.batch,
        options.ubatch,
    )
}

/// How a trial ended.
struct Tried<L> {
    /// `None`: nothing was decided (the first load failed, or a stop came).
    verdict: Option<Verdict>,
    /// The model a stop found loaded: it is served as it is, for the stop to unload.
    left: Option<L>,
}

/// Loads the ways one after the other, each unloaded again, and says which is fastest.
fn trial<B: Bench>(bench: &mut B, parallel: u32) -> Tried<B::Loaded> {
    if bench.stopped() {
        return Tried { verdict: None, left: None };
    }
    let all = match bench.load(Way::All) {
        Ok(loaded) => loaded,
        Err(error) => {
            tracing::warn!("plan: the model does not load {}: {error}", Way::All.words());
            return Tried { verdict: None, left: None };
        }
    };
    if bench.stopped() {
        return Tried { verdict: None, left: Some(all) };
    }
    let (devices, every_layer) = bench.devices(&all);
    // Where the first load answers the question already, that is a verdict too: without one, every
    // start would load the model once for nothing.
    let settled = |why: &str| Tried {
        verdict: Some(Verdict { way: Way::All, why: why.to_owned() }),
        left: None,
    };
    let all_side = match bench.side(&all) {
        _ if devices < 2 => {
            bench.unload(all);
            return settled("a load takes one of the cards alone");
        }
        None => {
            bench.unload(all);
            return settled("the price of a step was not measured");
        }
        Some(side) if side.reads_drive => {
            bench.unload(all);
            return settled(
                "some experts have no place in VRAM or RAM, where the prices of a step do not count",
            );
        }
        Some(side) => side,
    };
    let mut sides = vec![(Way::All, all_side)];
    bench.unload(all);
    for way in [Way::Layers, Way::Main] {
        if way == Way::Layers && !every_layer {
            continue;
        }
        if bench.stopped() {
            return Tried { verdict: None, left: None };
        }
        let loaded = match bench.load(way) {
            Ok(loaded) => loaded,
            Err(error) => {
                tracing::warn!("plan: the model does not load {}: {error}", way.words());
                if bench.stopped() {
                    return Tried { verdict: None, left: None };
                }
                continue;
            }
        };
        if bench.stopped() {
            return Tried { verdict: None, left: Some(loaded) };
        }
        if let Some(side) = bench.side(&loaded) {
            sides.push((way, side));
        }
        bench.unload(loaded);
    }
    if bench.stopped() {
        return Tried { verdict: None, left: None };
    }
    let verdict = Verdict { way: fastest(&sides, parallel), why: why(&sides, parallel) };
    Tried { verdict: Some(verdict), left: None }
}

/// Keeps `way` as the way of `path` with `why`, and settles the decision where it was written.
fn keep(path: &Path, key: &str, way: Way, why: String) {
    let kept = Kept { way, setup: key.to_owned(), why };
    match drafters::write_kept(path, kept.text()) {
        Ok(()) => crate::progress::settled(DECISION),
        Err(error) => tracing::warn!(
            "{}: {error}: the way is measured again at the next load",
            path.display()
        ),
    }
}

/// The version of the comparison: the end of the key a kept way is kept under. It goes up when
/// the comparison changes, so that older verdicts are measured again.
const WAYS: u32 = 2;

/// The kept files this process has tried the ways for, so that a trial runs once per setup in a
/// process even where no verdict was kept.
static TRIED: Mutex<BTreeSet<PathBuf>> = Mutex::new(BTreeSet::new());

/// Whether this process has tried the ways for `path`.
fn tried(path: &Path) -> bool {
    TRIED.lock().unwrap_or_else(|e| e.into_inner()).contains(path)
}

/// Notes that this process has tried the ways for `path`.
fn mark_tried(path: &Path) {
    TRIED.lock().unwrap_or_else(|e| e.into_inner()).insert(path.to_owned());
}

/// What is kept of the way a load takes: the way, the setup it holds for, and the numbers in
/// words.
#[derive(Clone, Debug, PartialEq)]
struct Kept {
    way: Way,
    setup: String,
    why: String,
}

impl Kept {
    /// The file as it is kept.
    fn text(&self) -> String {
        format!(
            "{}\nsetup {}\n{}\nmeasured by ares {}. Without this file Ares measures again.\n",
            self.way.name(),
            self.setup,
            self.why,
            env!("CARGO_PKG_VERSION")
        )
    }

    /// What [`Kept::text`] wrote, or `None` where it is not whole.
    fn read(text: &str) -> Option<Self> {
        let mut lines = text.lines();
        let way = Way::read(lines.next()?)?;
        let setup = lines.next()?.strip_prefix("setup ")?.to_owned();
        let why = lines.next()?.to_owned();
        Some(Self { way, setup, why })
    }
}

/// What is kept as `path` for the setup `key`: only a file whose setup line is `key`.
fn read_kept_for(path: &Path, key: &str) -> Option<Kept> {
    let kept = Kept::read(&drafters::read_kept(path)?)?;
    (kept.setup == key).then_some(kept)
}

/// Whether the load leaves the choice of its split over the devices to Ares: it names no split,
/// shares or devices, and no drafter on a device of its own.
fn left_to_choose(options: &LoadOptions) -> bool {
    options.split.is_none()
        && options.shares.is_none()
        && options.devices.is_none()
        && !matches!(options.draft_device, Some(DraftDevice::Own(..)))
}

/// The bench of a real load: the model of `options` loaded over the cards the way says, without
/// drafters, with the prices its snapshot measured.
struct Real<'a> {
    options: &'a LoadOptions,
    stop: &'a AtomicBool,
    plain: &'a mut dyn FnMut(&LoadOptions) -> Result<Loaded, LoadError>,
    parallel: u32,
    /// The trial has begun: every load after the first clears what the one before it said.
    begun: bool,
    /// The way the last load tried.
    way: Option<Way>,
}

impl Bench for Real<'_> {
    type Loaded = Loaded;

    fn load(&mut self, way: Way) -> Result<Loaded, LoadError> {
        if self.begun {
            crate::progress::another_load();
        }
        self.begun = true;
        self.way = Some(way);
        crate::progress::step(way.doing());
        (self.plain)(&way.options(self.options))
    }

    fn unload(&mut self, loaded: Loaded) {
        loaded.unload();
    }

    fn side(&self, loaded: &Loaded) -> Option<Side> {
        let snapshot = loaded.runtime.snapshot()?;
        let calibration = snapshot.calibration?;
        let side = Side {
            step_ms: calibration.step_ms,
            context: loaded.runtime.models().first().map_or(0, |card| card.context_length),
            reads_drive: loaded.reads_drive,
        };
        if self.way.is_some() {
            let cap = self.parallel.min(8);
            let rows = side.step_ms.iter().map(|(rows, _)| *rows).filter(|rows| *rows <= cap).max();
            let wide = side.step_ms.iter().map(|(rows, _)| *rows).max();
            if let (Some(rows), Some(wide)) = (rows, wide)
                && let (Some(narrow), Some(broad)) = (side.price(rows), side.price(wide))
            {
                crate::progress::came_out(&match rows == wide {
                    true => format!("a step of {rows} rows took {narrow:.1} ms"),
                    false => format!(
                        "a step of {rows} rows and one of {wide} took {narrow:.1} and {broad:.0} ms"
                    ),
                });
            }
        }
        Some(side)
    }

    fn devices(&self, loaded: &Loaded) -> (usize, bool) {
        (loaded.held.len(), loaded.every_layer)
    }

    fn stopped(&self) -> bool {
        self.stop.load(Ordering::Acquire)
    }
}

/// Loads the model of `options` over the cards the way kept for it, or found now: `plain` loads
/// it once without drafters, `rest` with all that follows the choice of the split
/// ([`drafters::load`]).
pub(super) fn load(
    options: &LoadOptions,
    site: &Site,
    mode: drafters::Mode,
    stop: &AtomicBool,
    plain: &mut dyn FnMut(&LoadOptions) -> Result<Loaded, LoadError>,
    rest: &mut dyn FnMut(&LoadOptions) -> Result<Loaded, LoadError>,
) -> Result<Loaded, LoadError> {
    let devices = || devices::count(options).unwrap_or(1);
    load_on(&devices, options, site, mode, stop, plain, rest)
}

/// [`load`], with what says how many devices a load would use: asked only for a mixture that is left
/// to choose, since a dense model has no use for the answer.
fn load_on(
    devices: &dyn Fn() -> usize,
    options: &LoadOptions,
    site: &Site,
    mode: drafters::Mode,
    stop: &AtomicBool,
    plain: &mut dyn FnMut(&LoadOptions) -> Result<Loaded, LoadError>,
    rest: &mut dyn FnMut(&LoadOptions) -> Result<Loaded, LoadError>,
) -> Result<Loaded, LoadError> {
    if !left_to_choose(options) {
        return rest(options);
    }
    let Some(dir) = mixture::profile_dir(options) else {
        return rest(options);
    };
    let Ok(gguf) = super::open(options) else {
        return rest(options);
    };
    if !drafters::mixture(&gguf) || devices() < 2 {
        return rest(options);
    }
    let key = key(options, site, &gguf);
    let path = dir.join(format!("{}.{}.cards", fingerprint(&gguf), drafters::hash_of(&key)));
    let mut way = Way::All;
    if let Some(kept) = read_kept_for(&path, &key) {
        way = kept.way;
    } else if mode == drafters::Mode::Decide && !site.beside && !tried(&path) {
        mark_tried(&path);
        crate::progress::first_start(
            Duration::from_secs(WAY_MINUTES * 60 * u64::from(TRIAL_WAYS)),
            false,
            "--split layer, --split single or --devices names the spread and skips the comparison.",
        );
        crate::progress::begin_tries(TRIAL_WAYS, vec![DECISION]);
        let parallel = options.parallel.unwrap_or(DEFAULT_PARALLEL);
        let mut bench = Real { options, stop, plain, parallel, begun: false, way: None };
        let tried = trial(&mut bench, parallel);
        if let Some(left) = tried.left {
            return Ok(left);
        }
        if stop.load(Ordering::Acquire) {
            // Nothing is loaded, and a load now would only hold the stop up.
            return Err(LoadError::Start("the server stops".to_owned()));
        }
        if let Some(verdict) = tried.verdict.filter(|_| ares_cuda::devices_lost().is_none()) {
            way = verdict.way;
            tracing::info!("plan: the model runs {}: {}", verdict.way.words(), verdict.why);
            keep(&path, &key, verdict.way, verdict.why);
        }
    }
    crate::progress::another_load();
    if way == Way::All {
        return rest(options);
    }
    // What a load beside another model finds, or one that decides nothing, is not kept: it says
    // nothing of the model alone. A lost device says nothing at all.
    let keeps = mode == drafters::Mode::Decide && !site.beside;
    let give_way = |why: String| {
        let lost = ares_cuda::devices_lost().is_some();
        tracing::warn!(
            "plan: {why}; it runs over all cards as a load chooses{}",
            if keeps && !lost { ", and that is kept" } else { "" }
        );
        if keeps && !lost {
            keep(&path, &key, Way::All, why);
        }
    };
    match rest(&way.options(options)) {
        Ok(loaded) if loaded.reads_drive => {
            let why = format!(
                "{}: it reads the drive, some experts having no place in VRAM or RAM",
                way.words()
            );
            loaded.unload();
            give_way(why);
            crate::progress::another_load();
            rest(options)
        }
        Ok(loaded) => Ok(loaded),
        Err(error @ LoadError::NoRoom(_)) => Err(error),
        Err(error) if stop.load(Ordering::Acquire) => Err(error),
        Err(error) => {
            give_way(format!("the model does not load {}: {error}", way.words()));
            crate::progress::another_load();
            rest(options)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::load::Loaded;
    use crate::models::Site;
    use crate::plan::{DraftDevice, LoadOptions, SplitKind};

    /// A made-up load: what each way measured, which ways fail, and how many loads and unloads
    /// it took. `load` asserts that nothing is loaded when it begins.
    struct Made {
        sides: Vec<(Way, Side)>,
        devices: (usize, bool),
        fail: Vec<Way>,
        stop_from: Option<usize>,
        /// The unload sets the stop, once a way is unloaded while this is true.
        stop_in_unload: bool,
        stopped_now: bool,
        loads: usize,
        unloads: usize,
        loaded: Option<Way>,
        /// Every way a load was tried for, in order.
        ways: Vec<Way>,
    }

    impl Made {
        fn new(sides: Vec<(Way, Side)>) -> Self {
            Self {
                sides,
                devices: (2, true),
                fail: Vec::new(),
                stop_from: None,
                stop_in_unload: false,
                stopped_now: false,
                loads: 0,
                unloads: 0,
                loaded: None,
                ways: Vec::new(),
            }
        }
    }

    impl Bench for Made {
        type Loaded = Way;

        fn load(&mut self, way: Way) -> Result<Way, LoadError> {
            assert!(self.loaded.is_none(), "a load of {} while one is loaded", way.name());
            self.loads += 1;
            self.ways.push(way);
            if self.fail.contains(&way) {
                return Err(LoadError::Options(format!("{} does not load", way.name())));
            }
            self.loaded = Some(way);
            Ok(way)
        }

        fn unload(&mut self, loaded: Way) {
            assert_eq!(self.loaded, Some(loaded), "unloading a way that is not loaded");
            self.loaded = None;
            self.unloads += 1;
            if self.stop_in_unload {
                self.stopped_now = true;
            }
        }

        fn side(&self, loaded: &Way) -> Option<Side> {
            self.sides.iter().find(|(way, _)| way == loaded).map(|(_, side)| side.clone())
        }

        fn devices(&self, _loaded: &Way) -> (usize, bool) {
            self.devices
        }

        fn stopped(&self) -> bool {
            self.stopped_now || self.stop_from.is_some_and(|from| self.loads >= from)
        }
    }

    /// A side measured at 8 and 512 rows, serving `context` tokens, that does not read the drive.
    fn measured(rows: f64, wide: f64, context: u32) -> Side {
        Side { step_ms: vec![(8, rows), (512, wide)], context, reads_drive: false }
    }

    /// Each way names itself, reads back, and sets its split.
    #[test]
    fn each_way_names_its_split_and_reads_back() {
        let options = LoadOptions::new("no-such-model.gguf");
        for (way, split) in [
            (Way::All, None),
            (Way::Layers, Some(SplitKind::Layer)),
            (Way::Main, Some(SplitKind::Single)),
        ] {
            assert_eq!(Way::read(way.name()), Some(way));
            assert_eq!(way.options(&options).split, split);
        }
        assert_eq!(Way::read("everything"), None);
    }

    #[test]
    fn the_main_card_alone_is_taken_where_its_steps_are_faster() {
        let mut bench = Made::new(vec![
            (Way::All, measured(17.6, 241.1, 4096)),
            (Way::Layers, measured(16.9, 236.0, 4096)),
            (Way::Main, measured(13.4, 169.6, 4096)),
        ]);
        let tried = trial(&mut bench, 8);
        let verdict = tried.verdict.expect("a verdict");
        assert_eq!(verdict.way, Way::Main);
        assert!(
            verdict.why.contains("17.6 and 241 ms over all cards as a load chooses"),
            "{}",
            verdict.why
        );
        assert!(verdict.why.contains("13.4 and 170 ms on the main card alone"), "{}", verdict.why);
        assert_eq!(bench.ways, [Way::All, Way::Layers, Way::Main]);
        assert_eq!((bench.loads, bench.unloads), (3, 3));
        assert_eq!(bench.loaded, None);
    }

    #[test]
    fn all_cards_stay_where_nothing_beats_them() {
        let mut bench = Made::new(vec![
            (Way::All, measured(17.6, 241.1, 4096)),
            (Way::Layers, measured(18.4, 250.0, 4096)),
            (Way::Main, measured(17.4, 239.0, 4096)),
        ]);
        let tried = trial(&mut bench, 8);
        assert_eq!(tried.verdict.expect("a verdict").way, Way::All);
        assert_eq!(bench.ways, [Way::All, Way::Layers, Way::Main]);
        assert_eq!((bench.loads, bench.unloads), (3, 3));
        assert_eq!(bench.loaded, None);
    }

    #[test]
    fn a_card_that_must_read_the_drive_is_not_taken_for_its_prices() {
        let mut main = measured(16.0, 423.3, 4096);
        main.reads_drive = true;
        let mut bench = Made::new(vec![
            (Way::All, measured(28.6, 423.3, 4096)),
            (Way::Layers, measured(28.0, 430.0, 4096)),
            (Way::Main, main),
        ]);
        let tried = trial(&mut bench, 8);
        assert_eq!(tried.verdict.expect("a verdict").way, Way::All);
        assert_eq!(bench.loaded, None);
    }

    #[test]
    fn a_way_with_less_context_is_not_taken() {
        let mut bench = Made::new(vec![
            (Way::All, measured(17.6, 241.1, 4096)),
            (Way::Main, measured(8.8, 120.55, 2048)),
        ]);
        bench.devices = (2, false);
        let tried = trial(&mut bench, 8);
        assert_eq!(tried.verdict.expect("a verdict").way, Way::All);
        assert_eq!(bench.loaded, None);
    }

    #[test]
    fn a_faster_decode_does_not_hide_a_slower_prompt() {
        let mut bench = Made::new(vec![
            (Way::All, measured(17.6, 241.1, 4096)),
            (Way::Main, measured(9.0, 900.0, 4096)),
        ]);
        bench.devices = (2, false);
        let tried = trial(&mut bench, 8);
        assert_eq!(tried.verdict.expect("a verdict").way, Way::All);
        assert_eq!(bench.loaded, None);
    }

    #[test]
    fn the_layers_are_no_way_of_their_own_where_all_already_splits_by_layers() {
        let mut bench = Made::new(vec![
            (Way::All, measured(17.6, 241.1, 4096)),
            (Way::Layers, measured(9.0, 100.0, 4096)),
            (Way::Main, measured(13.4, 169.6, 4096)),
        ]);
        bench.devices = (2, false);
        let tried = trial(&mut bench, 8);
        assert_eq!(tried.verdict.expect("a verdict").way, Way::Main);
        assert_eq!(bench.ways, [Way::All, Way::Main]);
        assert_eq!(bench.loaded, None);
    }

    #[test]
    fn a_way_that_does_not_load_is_left_out() {
        // Main fails: All or Layers by their prices.
        let mut bench = Made::new(vec![
            (Way::All, measured(17.6, 241.1, 4096)),
            (Way::Layers, measured(10.0, 100.0, 4096)),
            (Way::Main, measured(5.0, 50.0, 4096)),
        ]);
        bench.fail = vec![Way::Main];
        let tried = trial(&mut bench, 8);
        assert_eq!(tried.verdict.expect("a verdict").way, Way::Layers);
        assert_eq!(bench.ways, [Way::All, Way::Layers, Way::Main]);
        assert_eq!((bench.loads, bench.unloads), (3, 2));
        assert_eq!(bench.loaded, None);

        // Main fails and Layers is no faster than All: All.
        let mut bench = Made::new(vec![
            (Way::All, measured(17.6, 241.1, 4096)),
            (Way::Layers, measured(17.4, 239.0, 4096)),
            (Way::Main, measured(5.0, 50.0, 4096)),
        ]);
        bench.fail = vec![Way::Main];
        let tried = trial(&mut bench, 8);
        assert_eq!(tried.verdict.expect("a verdict").way, Way::All);
        assert_eq!(bench.loaded, None);

        // Both fail: All.
        let mut bench = Made::new(vec![
            (Way::All, measured(17.6, 241.1, 4096)),
            (Way::Layers, measured(10.0, 100.0, 4096)),
            (Way::Main, measured(5.0, 50.0, 4096)),
        ]);
        bench.fail = vec![Way::Layers, Way::Main];
        let tried = trial(&mut bench, 8);
        assert_eq!(tried.verdict.expect("a verdict").way, Way::All);
        assert_eq!(bench.ways, [Way::All, Way::Layers, Way::Main]);
        assert_eq!(bench.loaded, None);
    }

    #[test]
    fn every_way_is_unloaded_before_the_next_and_at_the_end() {
        let mut bench = Made::new(vec![
            (Way::All, measured(17.6, 241.1, 4096)),
            (Way::Layers, measured(18.4, 250.0, 4096)),
            (Way::Main, measured(17.4, 239.0, 4096)),
        ]);
        let tried = trial(&mut bench, 8);
        assert_eq!(tried.verdict.expect("a verdict").way, Way::All);
        assert_eq!(bench.ways, [Way::All, Way::Layers, Way::Main]);
        assert_eq!((bench.loads, bench.unloads), (3, 3));
        assert_eq!(bench.loaded, None);
    }

    #[test]
    fn where_all_reads_the_drive_the_verdict_is_all_after_one_load() {
        let mut all = measured(28.6, 423.3, 4096);
        all.reads_drive = true;
        let mut bench = Made::new(vec![
            (Way::All, all),
            (Way::Layers, measured(28.0, 430.0, 4096)),
            (Way::Main, measured(16.0, 423.3, 4096)),
        ]);
        let tried = trial(&mut bench, 8);
        let verdict = tried.verdict.expect("a verdict");
        assert_eq!(verdict.way, Way::All);
        assert_eq!(
            verdict.why,
            "some experts have no place in VRAM or RAM, where the prices of a step do not count"
        );
        assert_eq!(bench.ways, [Way::All]);
        assert_eq!((bench.loads, bench.unloads), (1, 1));
        assert_eq!(bench.loaded, None);
    }

    #[test]
    fn a_stop_leaves_what_is_loaded_and_loads_nothing_more() {
        // A stop that comes in a load: the model loaded is left for the stop to unload.
        let mut bench = Made::new(vec![
            (Way::All, measured(17.6, 241.1, 4096)),
            (Way::Layers, measured(10.0, 100.0, 4096)),
            (Way::Main, measured(5.0, 50.0, 4096)),
        ]);
        bench.stop_from = Some(2);
        let tried = trial(&mut bench, 8);
        assert!(tried.verdict.is_none());
        assert_eq!(tried.left, Some(Way::Layers));
        assert_eq!(bench.ways, [Way::All, Way::Layers]);
        assert_eq!((bench.loads, bench.unloads), (2, 1));
        assert_eq!(bench.loaded, Some(Way::Layers));

        // The first load finds the stop set: it is left, and nothing follows.
        let mut bench = Made::new(vec![
            (Way::All, measured(17.6, 241.1, 4096)),
            (Way::Main, measured(13.4, 169.6, 4096)),
        ]);
        bench.stop_from = Some(1);
        let tried = trial(&mut bench, 8);
        assert!(tried.verdict.is_none());
        assert_eq!(tried.left, Some(Way::All));
        assert_eq!(bench.ways, [Way::All]);
        assert_eq!((bench.loads, bench.unloads), (1, 0));
        assert_eq!(bench.loaded, Some(Way::All));

        // A stop that comes in an unload: the next way is not loaded, and nothing is left.
        let mut bench = Made::new(vec![
            (Way::All, measured(17.6, 241.1, 4096)),
            (Way::Layers, measured(10.0, 100.0, 4096)),
            (Way::Main, measured(5.0, 50.0, 4096)),
        ]);
        bench.stop_in_unload = true;
        let tried = trial(&mut bench, 8);
        assert!(tried.verdict.is_none());
        assert!(tried.left.is_none());
        assert_eq!(bench.ways, [Way::All]);
        assert_eq!((bench.loads, bench.unloads), (1, 1));
        assert_eq!(bench.loaded, None);
    }

    /// What is kept reads back by its way and setup; a file with another setup or an unknown
    /// first line gives nothing.
    #[test]
    fn what_is_kept_is_read_back_and_only_for_its_setup() {
        let root = crate::load::fetch::hub_server::scratch("cards-kept");
        let path = root.join("kept.cards");
        let kept = |way: Way| Kept {
            way,
            setup: "ares 0 devices".to_owned(),
            why: "a step of 8 rows and one of 512 took 17.6 and 241 ms".to_owned(),
        };
        for way in [Way::All, Way::Layers, Way::Main] {
            let kept = kept(way);
            assert_eq!(Kept::read(&kept.text()), Some(kept.clone()));
            drafters::write_kept(&path, kept.text()).unwrap();
            assert_eq!(read_kept_for(&path, "ares 0 devices"), Some(kept.clone()));
            assert_eq!(read_kept_for(&path, "ares 0 devices with another setup"), None);
        }
        let unknown = "everything\nsetup ares 0 devices\nwhy\n";
        drafters::write_kept(&path, unknown.to_owned()).unwrap();
        assert_eq!(Kept::read(unknown), None);
        assert_eq!(read_kept_for(&path, "ares 0 devices"), None);
    }

    /// A load that names its split, its shares or its devices, or a drafter on a device of its
    /// own, goes to `rest` once and with its options unchanged.
    #[test]
    fn a_load_that_names_its_split_or_devices_is_not_tried() {
        let base = LoadOptions::new("no-such-model.gguf");
        assert!(left_to_choose(&base));
        let site =
            Site { beside: false, ram: None, named_ram: None, ram_is_rest: false, shared: None };
        let stop = AtomicBool::new(false);
        for options in [
            LoadOptions { split: Some(SplitKind::Layer), ..base.clone() },
            LoadOptions { shares: Some(vec![0.5, 0.5]), ..base.clone() },
            LoadOptions { devices: Some(vec![0, 1]), ..base.clone() },
            LoadOptions { draft_device: Some(DraftDevice::Own(0, None)), ..base.clone() },
        ] {
            assert!(!left_to_choose(&options), "{options:?}");
            let mut asked_rest = Vec::new();
            let mut rest = |options: &LoadOptions| {
                asked_rest.push(options.clone());
                Err::<Loaded, LoadError>(LoadError::Options("only the rest".into()))
            };
            let mut asked_plain = Vec::new();
            let mut plain = |options: &LoadOptions| {
                asked_plain.push(options.clone());
                Err::<Loaded, LoadError>(LoadError::Options("only the plain".into()))
            };
            let error = load_on(
                &|| 2,
                &options,
                &site,
                drafters::Mode::Decide,
                &stop,
                &mut plain,
                &mut rest,
            )
            .unwrap_err();
            assert!(error.to_string().contains("only the rest"), "{error}");
            assert_eq!(asked_plain.len(), 0, "plain is not called");
            assert_eq!(asked_rest.len(), 1, "one call");
            assert_eq!(asked_rest[0], options);
        }
    }

    #[test]
    fn one_card_loads_once_and_reads_no_file() {
        let root = crate::load::fetch::hub_server::scratch("cards-one-card");
        let options = options_at(&root);
        let site = site();
        keep_way(&options, &site, Way::Main, "kept");
        let stop = AtomicBool::new(false);
        let mut plain_calls = 0;
        let mut plain = |_: &LoadOptions| {
            plain_calls += 1;
            Err::<Loaded, LoadError>(LoadError::Options("plain".into()))
        };
        let mut asked = Vec::new();
        let mut rest = |options: &LoadOptions| {
            asked.push(options.clone());
            crate::load::host::load(options, std::time::Instant::now())
        };
        let loaded =
            load_on(&|| 1, &options, &site, drafters::Mode::Decide, &stop, &mut plain, &mut rest)
                .unwrap();
        loaded.unload();
        assert_eq!(plain_calls, 0);
        assert_eq!(asked.len(), 1, "one load");
        assert_eq!(asked[0].split, None, "the kept way was not read");
        assert_eq!(asked[0], options);
    }

    /// A machine whose load takes one of its two cards alone (a card that takes no host pages) is
    /// told by the first load, and the verdict keeps the next start from loading twice.
    #[test]
    fn where_the_first_load_decides_the_verdict_is_all() {
        let ways = || {
            vec![(Way::All, measured(17.6, 241.1, 4096)), (Way::Main, measured(5.0, 50.0, 4096))]
        };
        let mut one = Made::new(ways());
        one.devices = (1, false);
        let mut unmeasured = Made::new(vec![(Way::Main, measured(5.0, 50.0, 4096))]);
        unmeasured.devices = (2, false);
        for (mut bench, why) in [
            (one, "a load takes one of the cards alone"),
            (unmeasured, "the price of a step was not measured"),
        ] {
            let tried = trial(&mut bench, 8);
            let verdict = tried.verdict.expect(why);
            assert_eq!((verdict.way, verdict.why.as_str()), (Way::All, why));
            assert_eq!((bench.loads, bench.unloads, bench.loaded), (1, 1, None));
        }
    }

    /// The first start tries, by loads without drafters, and keeps what it found; the next one
    /// loads once. A loader that decides nothing tries nothing.
    #[test]
    fn a_first_start_tries_once_and_a_loader_that_decides_nothing_never() {
        use std::cell::Cell;
        let root = crate::load::fetch::hub_server::scratch("cards-first-start");
        let options = options_at(&root);
        let site = site();
        let stop = AtomicBool::new(false);
        let (plains, rests) = (Cell::new(0), Cell::new(0));
        let mut plain = |options: &LoadOptions| {
            plains.set(plains.get() + 1);
            crate::load::host::load(options, std::time::Instant::now())
        };
        let mut rest = |options: &LoadOptions| {
            rests.set(rests.get() + 1);
            crate::load::host::load(options, std::time::Instant::now())
        };
        for (mode, loads) in [
            (drafters::Mode::default(), (0, 1)),
            (drafters::Mode::Decide, (1, 2)),
            (drafters::Mode::Decide, (1, 3)),
        ] {
            let loaded =
                load_on(&|| 2, &options, &site, mode, &stop, &mut plain, &mut rest).unwrap();
            loaded.unload();
            assert_eq!((plains.get(), rests.get()), loads, "{mode:?}");
        }
    }

    /// Beside another model a way may fail for the room that one takes: the verdict stays for the
    /// load of the model alone.
    #[test]
    fn a_way_that_fails_beside_another_model_stays_kept() {
        let root = crate::load::fetch::hub_server::scratch("cards-beside-fails");
        let options = options_at(&root);
        let site = Site { beside: true, ..site() };
        keep_way(&options, &site, Way::Main, "fast");
        let stop = AtomicBool::new(false);
        let mut plain =
            |_: &LoadOptions| Err::<Loaded, LoadError>(LoadError::Options("no trial".into()));
        let mut rest = |options: &LoadOptions| -> Result<Loaded, LoadError> {
            if options.split == Some(SplitKind::Single) {
                return Err(LoadError::Options("main does not fit".into()));
            }
            crate::load::host::load(options, std::time::Instant::now())
        };
        let mode = drafters::Mode::Decide;
        load_on(&|| 2, &options, &site, mode, &stop, &mut plain, &mut rest).unwrap().unload();
        let kept = read_kept_for(&kept_file(&options, &site), &setup_key(&options, &site));
        assert_eq!(kept.expect("kept").way, Way::Main);
    }

    #[test]
    fn a_kept_way_that_fails_gives_way_to_all_for_good() {
        use std::cell::{Cell, RefCell};
        let root = crate::load::fetch::hub_server::scratch("cards-kept-fails");
        let options = options_at(&root);
        let site = site();
        keep_way(&options, &site, Way::Main, "fast");
        let stop = AtomicBool::new(false);
        let plain_calls = Cell::new(0usize);
        let mut plain = |_: &LoadOptions| {
            plain_calls.set(plain_calls.get() + 1);
            Err::<Loaded, LoadError>(LoadError::Options("plain".into()))
        };
        let splits = RefCell::new(Vec::new());
        let mut rest = |options: &LoadOptions| -> Result<Loaded, LoadError> {
            splits.borrow_mut().push(options.split);
            if options.split == Some(SplitKind::Single) {
                return Err(LoadError::Options("main does not fit".into()));
            }
            crate::load::host::load(options, std::time::Instant::now())
        };
        let loaded =
            load_on(&|| 2, &options, &site, drafters::Mode::Decide, &stop, &mut plain, &mut rest)
                .unwrap();
        loaded.unload();
        assert_eq!(splits.borrow().as_slice(), [Some(SplitKind::Single), None]);
        assert_eq!(plain_calls.get(), 0);
        let kept =
            read_kept_for(&kept_file(&options, &site), &setup_key(&options, &site)).expect("kept");
        assert_eq!(kept.way, Way::All);
        assert!(kept.why.contains("main does not fit"), "{}", kept.why);

        splits.borrow_mut().clear();
        let loaded =
            load_on(&|| 2, &options, &site, drafters::Mode::Decide, &stop, &mut plain, &mut rest)
                .unwrap();
        loaded.unload();
        assert_eq!(splits.borrow().as_slice(), [None], "the next load takes what was kept");
        assert_eq!(plain_calls.get(), 0);
    }

    #[test]
    fn a_kept_way_that_reads_the_drive_gives_way_to_all_for_good() {
        use std::cell::{Cell, RefCell};
        let root = crate::load::fetch::hub_server::scratch("cards-kept-drive");
        let options = options_at(&root);
        let site = site();
        keep_way(&options, &site, Way::Main, "fast");
        let stop = AtomicBool::new(false);
        let plain_calls = Cell::new(0usize);
        let mut plain = |_: &LoadOptions| {
            plain_calls.set(plain_calls.get() + 1);
            Err::<Loaded, LoadError>(LoadError::Options("plain".into()))
        };
        let splits = RefCell::new(Vec::new());
        let mut rest = |options: &LoadOptions| -> Result<Loaded, LoadError> {
            splits.borrow_mut().push(options.split);
            let loaded = crate::load::host::load(options, std::time::Instant::now())?;
            Ok(if options.split == Some(SplitKind::Single) {
                loaded.reading_the_drive(true)
            } else {
                loaded
            })
        };
        let loaded =
            load_on(&|| 2, &options, &site, drafters::Mode::Decide, &stop, &mut plain, &mut rest)
                .unwrap();
        loaded.unload();
        assert_eq!(splits.borrow().as_slice(), [Some(SplitKind::Single), None]);
        assert_eq!(plain_calls.get(), 0);
        let kept =
            read_kept_for(&kept_file(&options, &site), &setup_key(&options, &site)).expect("kept");
        assert_eq!(kept.way, Way::All);
        assert!(kept.why.contains("reads the drive"), "{}", kept.why);

        splits.borrow_mut().clear();
        let loaded =
            load_on(&|| 2, &options, &site, drafters::Mode::Decide, &stop, &mut plain, &mut rest)
                .unwrap();
        loaded.unload();
        assert_eq!(splits.borrow().as_slice(), [None], "the next load takes what was kept");
        assert_eq!(plain_calls.get(), 0);
    }

    #[test]
    fn a_kept_way_without_room_beside_another_model_says_so() {
        let root = crate::load::fetch::hub_server::scratch("cards-kept-noroom");
        let options = options_at(&root);
        let site = Site { beside: true, ..site() };
        keep_way(&options, &site, Way::Main, "fast");
        let stop = AtomicBool::new(false);
        let mut plain_calls = 0;
        let mut plain = |_: &LoadOptions| {
            plain_calls += 1;
            Err::<Loaded, LoadError>(LoadError::Options("plain".into()))
        };
        let mut splits = Vec::new();
        let mut rest = |options: &LoadOptions| -> Result<Loaded, LoadError> {
            splits.push(options.split);
            Err(LoadError::NoRoom("the other model holds the card".into()))
        };
        let error =
            load_on(&|| 2, &options, &site, drafters::Mode::Decide, &stop, &mut plain, &mut rest)
                .unwrap_err();
        assert!(
            matches!(&error, LoadError::NoRoom(why) if why.contains("the other model")),
            "{error}"
        );
        assert_eq!(splits, [Some(SplitKind::Single)]);
        assert_eq!(plain_calls, 0);
        let kept = read_kept_for(&kept_file(&options, &site), &setup_key(&options, &site))
            .expect("the file stays");
        assert_eq!((kept.way, kept.why.as_str()), (Way::Main, "fast"));
    }

    #[test]
    fn each_option_that_changes_the_answer_changes_the_key() {
        let root = crate::load::fetch::hub_server::scratch("cards-key");
        let options = options_at(&root);
        let gguf = ares_gguf::Gguf::open(&options.model).unwrap();
        let site = site();
        let base = key(&options, &site, &gguf);
        assert_eq!(base, key(&options, &site, &gguf));
        let changed = [
            LoadOptions { mmproj: Some(root.join("vision.gguf")), ..options.clone() },
            LoadOptions {
                loras: vec![crate::plan::LoraOption {
                    path: root.join("adapter.gguf"),
                    scale: 1.0,
                }],
                ..options.clone()
            },
            LoadOptions { ubatch: Some(256), ..options.clone() },
            LoadOptions { context: Some(4096), ..options.clone() },
        ];
        for changed in changed {
            assert_ne!(key(&changed, &site, &gguf), base);
        }
        let named = Site { named_ram: Some(8 << 30), ..site };
        assert_ne!(key(&options, &named, &gguf), base);
    }

    /// A start without `--context` on a model with a default (Qwen4 35B-A3B:
    /// 262144) and one with `--context 262144` must not mix up a stored way:
    /// their keys name the default and the named context separately, and a
    /// way kept for one is not read for the other.
    #[test]
    fn a_default_context_does_not_share_a_way_with_a_named_context() {
        use ares_model::qwen4exp::synthetic::{Shape as Made, Synthetic};
        let root = crate::load::fetch::hub_server::scratch("cards-default-context");
        let made =
            Synthetic { shape: Made { n_ctx: 1_048_576, ..Made::small() }, ..Synthetic::small(1) };
        let path = root.join("model.gguf");
        std::fs::write(&path, made.bytes()).unwrap();
        let mut options = LoadOptions::new(&path);
        options.cache = Some(root.clone());
        let site = site();
        let gguf = ares_gguf::Gguf::open(&path).unwrap();
        let default_key = key(&options, &site, &gguf);
        assert!(default_key.contains("default 262144"), "{default_key}");
        let named = LoadOptions { context: Some(262_144), ..options.clone() };
        let named_key = key(&named, &site, &gguf);
        assert_ne!(default_key, named_key);
        keep_way(&options, &site, Way::Main, "found for the default");
        assert_eq!(
            read_kept_for(&kept_file(&named, &site), &setup_key(&named, &site)),
            None,
            "a way found without --context is not read for a named context"
        );
        keep_way(&named, &site, Way::Layers, "found for the named context");
        assert_eq!(
            read_kept_for(&kept_file(&options, &site), &setup_key(&options, &site))
                .map(|kept| kept.way),
            Some(Way::Main),
            "a way found for a named context is not read without --context"
        );
    }

    /// A mixture's file with no tensors, enough for a load to see a mixture and its key.
    fn options_at(root: &Path) -> LoadOptions {
        let path = root.join("model.gguf");
        let bytes = ares_gguf::GgufBuilder::new()
            .str("general.architecture", "qwen4exp")
            .u64("qwen4exp.expert_count", 48)
            .u64("qwen4exp.expert_used_count", 5)
            .build();
        std::fs::write(&path, bytes).unwrap();
        let mut options = LoadOptions::new(path);
        options.cache = Some(root.to_owned());
        options
    }

    fn site() -> Site {
        Site { beside: false, ram: None, named_ram: None, ram_is_rest: false, shared: None }
    }

    fn setup_key(options: &LoadOptions, site: &Site) -> String {
        let gguf = ares_gguf::Gguf::open(&options.model).unwrap();
        key(options, site, &gguf)
    }

    fn kept_file(options: &LoadOptions, site: &Site) -> PathBuf {
        let gguf = ares_gguf::Gguf::open(&options.model).unwrap();
        let key = key(options, site, &gguf);
        let dir = mixture::profile_dir(options).unwrap();
        dir.join(format!("{}.{}.cards", fingerprint(&gguf), drafters::hash_of(&key)))
    }

    fn keep_way(options: &LoadOptions, site: &Site, way: Way, why: &str) {
        let kept = Kept { way, setup: setup_key(options, site), why: why.to_owned() };
        drafters::write_kept(&kept_file(options, site), kept.text()).unwrap();
    }
}
