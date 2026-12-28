//! How a mixture is spread over several cards at its first load: the ways it could be spread,
//! the price of a step each measured, and the way taken.
//!
//! The prices only count where every expert has a place in VRAM or RAM: where a way reads the
//! drive the hot experts of the price steps do not show what their reads cost.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};

use ares_api::Engine;
use ares_model::files::fingerprint;

use super::{LoadError, Loaded, drafters, join, mixture};
use crate::models::Site;
use crate::plan::{DEFAULT_PARALLEL, DraftDevice, LoadOptions, SplitKind};

/// How much cheaper another way's cost must be than the standing way's: a cost ratio below
/// `1 / 1.06`, since the cost is a product of two step times and 3 % on each is within what two
/// loads differ by.
const WORTH: f64 = 1.0 / 1.06;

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

/// Loads `Way::All`, and where it is on two devices or more the other ways after it; returns the
/// fastest, loaded. `None` for the verdict: nothing was compared.
fn trial<B: Bench>(
    bench: &mut B,
    parallel: u32,
) -> Result<(B::Loaded, Option<Verdict>), LoadError> {
    let all_loaded = bench.load(Way::All)?;
    let (devices, every_layer) = bench.devices(&all_loaded);
    let all = bench.side(&all_loaded);
    if devices < 2 || bench.stopped() {
        return Ok((all_loaded, None));
    }
    let Some(all) = all.filter(|side| !side.reads_drive) else {
        return Ok((all_loaded, None));
    };
    let mut sides = vec![(Way::All, all)];
    let mut loaded = Some(all_loaded);
    let mut loaded_way = Way::All;
    for way in [Way::Layers, Way::Main] {
        if way == Way::Layers && !every_layer {
            continue;
        }
        if let Some(now) = loaded.take() {
            bench.unload(now);
        }
        match bench.load(way) {
            Ok(next) => {
                loaded = Some(next);
                loaded_way = way;
                if bench.stopped() {
                    return Ok((loaded.take().expect("just loaded"), None));
                }
                if let Some(side) = bench.side(loaded.as_ref().expect("just loaded")) {
                    sides.push((way, side));
                }
            }
            Err(error) => {
                tracing::warn!("plan: the model does not load {}: {error}", way.words());
                if bench.stopped() {
                    return Err(error);
                }
            }
        }
    }
    let chosen = fastest(&sides, parallel);
    let verdict = Verdict { way: chosen, why: why(&sides, parallel) };
    if loaded.is_some() && loaded_way == chosen {
        return Ok((loaded.take().expect("loaded"), Some(verdict)));
    }
    if let Some(now) = loaded.take() {
        bench.unload(now);
    }
    match bench.load(chosen) {
        Ok(next) => {
            let verdict = (!bench.stopped()).then_some(verdict);
            Ok((next, verdict))
        }
        Err(error) if chosen != Way::All => {
            if bench.stopped() {
                return Err(error);
            }
            tracing::warn!(
                "plan: the model does not load {} again: {error}; it is loaded as the options are",
                chosen.words()
            );
            Ok((bench.load(Way::All)?, None))
        }
        Err(error) => Err(error),
    }
}

/// The version of the comparison: the end of the key a kept way is kept under. It goes up when
/// the comparison changes, so that older verdicts are measured again.
const WAYS: u32 = 1;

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

/// The bench of a real load: the model of `options` loaded as each way says, with the prices its
/// snapshot measured.
struct Real<'a> {
    options: &'a LoadOptions,
    stop: &'a AtomicBool,
    one: &'a mut dyn FnMut(&LoadOptions) -> Result<Loaded, LoadError>,
    /// The trial has begun: every load after the first clears what the one before it said.
    begun: bool,
}

impl Bench for Real<'_> {
    type Loaded = Loaded;

    fn load(&mut self, way: Way) -> Result<Loaded, LoadError> {
        if self.begun {
            crate::progress::another_load();
        }
        self.begun = true;
        (self.one)(&way.options(self.options))
    }

    fn unload(&mut self, loaded: Loaded) {
        loaded.unload();
    }

    fn side(&self, loaded: &Loaded) -> Option<Side> {
        let snapshot = loaded.runtime.snapshot()?;
        let calibration = snapshot.calibration?;
        Some(Side {
            step_ms: calibration.step_ms,
            context: loaded.runtime.models().first().map_or(0, |card| card.context_length),
            reads_drive: loaded.reads_drive,
        })
    }

    fn devices(&self, loaded: &Loaded) -> (usize, bool) {
        (loaded.held.len(), loaded.every_layer)
    }

    fn stopped(&self) -> bool {
        self.stop.load(Ordering::Acquire)
    }
}

/// Loads the model of `options` the way kept for it, or tries the ways where none is kept.
pub(super) fn load(
    options: &LoadOptions,
    site: &Site,
    mode: drafters::Mode,
    stop: &AtomicBool,
    one: &mut dyn FnMut(&LoadOptions) -> Result<Loaded, LoadError>,
) -> Result<Loaded, LoadError> {
    if !left_to_choose(options) {
        return one(options);
    }
    let Some(dir) = mixture::profile_dir(options) else {
        return one(options);
    };
    let gguf = super::open(options)?;
    if !drafters::mixture(&gguf) {
        return one(options);
    }
    let key = format!(
        "{} ways {WAYS}",
        drafters::setup(&LoadOptions { ram: site.named_ram, ..options.clone() }, &gguf)
    );
    let path = dir.join(format!("{}.{}.cards", fingerprint(&gguf), drafters::hash_of(&key)));
    if let Some(kept) = read_kept_for(&path, &key) {
        match one(&kept.way.options(options)) {
            Ok(loaded) => return Ok(loaded),
            Err(LoadError::NoRoom(why)) => return Err(LoadError::NoRoom(why)),
            Err(error) if kept.way == Way::All => return Err(error),
            Err(error) => {
                tracing::warn!(
                    "plan: the model does not load {} as kept: {error}; it is loaded as the \
                     options are",
                    kept.way.words()
                );
                return one(options);
            }
        }
    }
    if mode != drafters::Mode::Decide || site.beside || tried(&path) {
        return one(options);
    }
    mark_tried(&path);
    let mut bench = Real { options, stop, one, begun: false };
    let parallel = options.parallel.unwrap_or(DEFAULT_PARALLEL);
    let (loaded, verdict) = trial(&mut bench, parallel)?;
    if let Some(verdict) = &verdict {
        let kept = Kept { way: verdict.way, setup: key, why: verdict.why.clone() };
        if let Err(error) = drafters::write_kept(&path, kept.text()) {
            tracing::warn!(
                "{}: {error}: the way is measured again at the next load",
                path.display()
            );
        }
        tracing::info!("plan: the model runs {}: {}", verdict.way.words(), verdict.why);
    }
    Ok(loaded)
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
        }

        fn side(&self, loaded: &Way) -> Option<Side> {
            self.sides.iter().find(|(way, _)| way == loaded).map(|(_, side)| side.clone())
        }

        fn devices(&self, _loaded: &Way) -> (usize, bool) {
            self.devices
        }

        fn stopped(&self) -> bool {
            self.stop_from.is_some_and(|from| self.loads >= from)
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
        let (loaded, verdict) = trial(&mut bench, 8).unwrap();
        assert_eq!(loaded, Way::Main);
        let verdict = verdict.expect("a verdict");
        assert_eq!(verdict.way, Way::Main);
        assert!(
            verdict.why.contains("17.6 and 241 ms over all cards as a load chooses"),
            "{}",
            verdict.why
        );
        assert!(verdict.why.contains("13.4 and 170 ms on the main card alone"), "{}", verdict.why);
        assert_eq!(bench.ways, [Way::All, Way::Layers, Way::Main]);
        assert_eq!((bench.loads, bench.unloads), (3, 2));
        assert_eq!(bench.loaded, Some(Way::Main));
    }

    #[test]
    fn all_cards_stay_where_nothing_beats_them() {
        let mut bench = Made::new(vec![
            (Way::All, measured(17.6, 241.1, 4096)),
            (Way::Layers, measured(18.4, 250.0, 4096)),
            (Way::Main, measured(17.4, 239.0, 4096)),
        ]);
        let (loaded, verdict) = trial(&mut bench, 8).unwrap();
        assert_eq!(loaded, Way::All);
        assert_eq!(verdict.expect("a verdict").way, Way::All);
        assert_eq!(bench.ways, [Way::All, Way::Layers, Way::Main, Way::All]);
        assert_eq!((bench.loads, bench.unloads), (4, 3));
        assert_eq!(bench.loaded, Some(Way::All));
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
        let (loaded, verdict) = trial(&mut bench, 8).unwrap();
        assert_eq!(loaded, Way::All);
        assert_eq!(verdict.expect("a verdict").way, Way::All);
        assert_eq!(bench.loaded, Some(Way::All));

        // Where `All` itself reads the drive, nothing is compared: one load, no verdict.
        let mut all = measured(28.6, 423.3, 4096);
        all.reads_drive = true;
        let mut bench = Made::new(vec![(Way::All, all), (Way::Main, measured(16.0, 423.3, 4096))]);
        let (loaded, verdict) = trial(&mut bench, 8).unwrap();
        assert_eq!(loaded, Way::All);
        assert!(verdict.is_none());
        assert_eq!(bench.ways, [Way::All]);
        assert_eq!((bench.loads, bench.unloads), (1, 0));
    }

    #[test]
    fn a_way_with_less_context_is_not_taken() {
        let mut bench = Made::new(vec![
            (Way::All, measured(17.6, 241.1, 4096)),
            (Way::Main, measured(8.8, 120.55, 2048)),
        ]);
        bench.devices = (2, false);
        let (loaded, verdict) = trial(&mut bench, 8).unwrap();
        assert_eq!(loaded, Way::All);
        assert_eq!(verdict.expect("a verdict").way, Way::All);
    }

    #[test]
    fn a_faster_decode_does_not_hide_a_slower_prompt() {
        let mut bench = Made::new(vec![
            (Way::All, measured(17.6, 241.1, 4096)),
            (Way::Main, measured(9.0, 900.0, 4096)),
        ]);
        bench.devices = (2, false);
        let (loaded, verdict) = trial(&mut bench, 8).unwrap();
        assert_eq!(loaded, Way::All);
        assert_eq!(verdict.expect("a verdict").way, Way::All);
    }

    #[test]
    fn the_layers_are_no_way_of_their_own_where_all_already_splits_by_layers() {
        let mut bench = Made::new(vec![
            (Way::All, measured(17.6, 241.1, 4096)),
            (Way::Layers, measured(9.0, 100.0, 4096)),
            (Way::Main, measured(13.4, 169.6, 4096)),
        ]);
        bench.devices = (2, false);
        let (loaded, verdict) = trial(&mut bench, 8).unwrap();
        assert_eq!(loaded, Way::Main);
        assert_eq!(verdict.expect("a verdict").way, Way::Main);
        assert_eq!(bench.ways, [Way::All, Way::Main]);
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
        let (loaded, verdict) = trial(&mut bench, 8).unwrap();
        assert_eq!(loaded, Way::Layers);
        assert_eq!(verdict.expect("a verdict").way, Way::Layers);
        assert_eq!(bench.loaded, Some(Way::Layers));

        // Main fails and Layers is no faster than All: All.
        let mut bench = Made::new(vec![
            (Way::All, measured(17.6, 241.1, 4096)),
            (Way::Layers, measured(17.4, 239.0, 4096)),
            (Way::Main, measured(5.0, 50.0, 4096)),
        ]);
        bench.fail = vec![Way::Main];
        let (loaded, verdict) = trial(&mut bench, 8).unwrap();
        assert_eq!(loaded, Way::All);
        assert_eq!(verdict.expect("a verdict").way, Way::All);
        assert_eq!(bench.loaded, Some(Way::All));

        // Both fail: All.
        let mut bench = Made::new(vec![
            (Way::All, measured(17.6, 241.1, 4096)),
            (Way::Layers, measured(10.0, 100.0, 4096)),
            (Way::Main, measured(5.0, 50.0, 4096)),
        ]);
        bench.fail = vec![Way::Layers, Way::Main];
        let (loaded, verdict) = trial(&mut bench, 8).unwrap();
        assert_eq!(loaded, Way::All);
        assert_eq!(verdict.expect("a verdict").way, Way::All);
        assert_eq!(bench.ways, [Way::All, Way::Layers, Way::Main, Way::All]);
        assert_eq!(bench.loaded, Some(Way::All));
    }

    #[test]
    fn a_stop_ends_the_trial_with_what_is_loaded() {
        let mut bench = Made::new(vec![
            (Way::All, measured(17.6, 241.1, 4096)),
            (Way::Layers, measured(10.0, 100.0, 4096)),
            (Way::Main, measured(5.0, 50.0, 4096)),
        ]);
        bench.stop_from = Some(2);
        let (loaded, verdict) = trial(&mut bench, 8).unwrap();
        assert_eq!(loaded, Way::Layers);
        assert!(verdict.is_none());
        assert_eq!(bench.ways, [Way::All, Way::Layers]);
        assert_eq!((bench.loads, bench.unloads), (2, 1));
        assert_eq!(bench.loaded, Some(Way::Layers));

        // Stopped during the last load, which is the way chosen: it is returned without a
        // verdict, and no load follows.
        let mut bench = Made::new(vec![
            (Way::All, measured(17.6, 241.1, 4096)),
            (Way::Layers, measured(18.4, 250.0, 4096)),
            (Way::Main, measured(17.4, 239.0, 4096)),
        ]);
        bench.stop_from = Some(4);
        let (loaded, verdict) = trial(&mut bench, 8).unwrap();
        assert_eq!(loaded, Way::All);
        assert!(verdict.is_none());
        assert_eq!(bench.ways, [Way::All, Way::Layers, Way::Main, Way::All]);
        assert_eq!((bench.loads, bench.unloads), (4, 3));
        assert_eq!(bench.loaded, Some(Way::All));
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
    /// own, goes to `one` once and with its options unchanged.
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
            let mut asked = Vec::new();
            let mut one = |options: &LoadOptions| {
                asked.push(options.clone());
                Err::<Loaded, LoadError>(LoadError::Options("only the closure".into()))
            };
            let error = load(&options, &site, drafters::Mode::Decide, &stop, &mut one).unwrap_err();
            assert!(error.to_string().contains("only the closure"), "{error}");
            assert_eq!(asked.len(), 1, "one call");
            assert_eq!(asked[0], options);
        }
    }
}
