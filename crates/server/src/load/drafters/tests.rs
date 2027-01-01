//! The drafters of a load on made-up models and a server of the test, and the choice on loads a test
//! scripts. No device is opened and nothing leaves the machine.

use std::path::Path;

use ares_core::GgmlType;
use ares_hub::client::Pace;
use ares_hub::table::Licence;
use ares_hub::{File, Quant};
use ares_model::qwen4exp::synthetic::Synthetic;

use super::super::fetch::hub_server::{Act, SOURCE, Server, file_of, pace, scratch};
use super::*;
use crate::load::DeviceLoader;
use crate::models::Loader;
use crate::plan::{Backend, SplitKind};

static STOP: AtomicBool = AtomicBool::new(false);

thread_local! {
    /// The devices of the loads of a test, which asks no driver for them.
    static HARDWARE: std::cell::RefCell<String> = const { std::cell::RefCell::new(String::new()) };
}

/// The devices a load of this thread has.
pub(super) fn hardware() -> Option<String> {
    Some(HARDWARE.with_borrow(Clone::clone))
}

/// A mixture whose experts' rows are whole blocks of the small types.
fn synthetic() -> Synthetic {
    let mut model = Synthetic::small(31);
    (model.shape.n_embd, model.shape.expert_ff, model.shape.n_expert) = (64, 64, 48);
    model
}

/// The model's own file, which carries no block.
fn trunk(model: &Synthetic) -> Vec<u8> {
    model.bytes_with_experts(GgmlType::Q8_0, GgmlType::Q8_0)
}

const EXPERTS: Option<(GgmlType, GgmlType)> = Some((GgmlType::Q8_0, GgmlType::Q8_0));

struct World {
    server: Server,
    hub: Hub,
    root: PathBuf,
    /// The options of the model by name, whose file is there.
    options: LoadOptions,
    block: &'static Single,
}

/// A model by name that is there without its drafters, and a server that has them.
fn world(name: &str) -> World {
    world_drafting(name, true)
}

/// [`world`], of a model by name that drafts with its MTP block by default or not.
fn world_drafting(name: &str, mtp_by_default: bool) -> World {
    world_with(name, mtp_by_default, None)
}

/// A DFlash drafter as far as its files are chosen: two matrices in half precision, named by none
/// that steers drafts.
fn dflash_file() -> Vec<u8> {
    let values: Vec<f32> = (0..256 * 8).map(|i| ((i * 37 % 101) as f32 - 50.0) / 50.0).collect();
    ares_gguf::GgufBuilder::new()
        .str("general.architecture", ares_model::dflash::ARCHITECTURE)
        .tensor_f32("blk.0.ffn_up.weight", &[256, 8], &values)
        .tensor_f32("blk.0.ffn_down.weight", &[256, 8], &values)
        .build()
}

/// [`world`], of a model that has the DFlash drafter `dflash` too.
fn world_with(name: &str, mtp_by_default: bool, dflash: Option<&[u8]>) -> World {
    let server = Server::start();
    let pace = Pace { first: 1 << 20, least: 1 << 20, most: 1 << 20, ..pace() };
    let hub = Hub::at(&server.origin, pace);
    let model = synthetic();
    let (trunk, block) = (trunk(&model), model.draft_bytes_named(EXPERTS, true));
    let single = |path: &str, data: &[u8]| Single {
        source: SOURCE,
        file: file_of(path, data),
        target_layers: &[],
    };
    let files: &'static [File] = Box::leak(Box::new([file_of("model.gguf", &trunk)]));
    let named: &'static Named = Box::leak(Box::new(Named {
        name: "tiny",
        title: "Tiny",
        architecture: "qwen4exp",
        licence: Licence { name: "none", link: "nowhere" },
        source: SOURCE,
        quants: Box::leak(Box::new([Quant { name: "Q", files, table: false }])),
        mtp: Some(single("MTP/mtp.gguf", &block)),
        mtp_by_default,
        older_mtp: &[],
        dflash: dflash.map(|data| single("dflash.gguf", data)),
        mmproj: None,
        tables: &[],
        family: &[],
        shape: "",
        types: "",
    }));
    server.add(&SOURCE, &files[0], &trunk);
    server.add(&SOURCE, &named.mtp.as_ref().unwrap().file, &block);
    if let (Some(single), Some(data)) = (&named.dflash, dflash) {
        server.add(&SOURCE, &single.file, data);
    }
    let root = scratch(&format!("drafters-{name}"));
    let mut options = LoadOptions::new("tiny");
    (options.named, options.models_dir) = (Some(named), Some(root.clone()));
    options.quant = Some("Q".to_owned());
    let dir = Dir::new(&root);
    ares_hub::fetch(&hub, &dir, &SOURCE, files, &STOP, &mut |_| {}).unwrap();
    let options = names::resolve(&options).unwrap();
    server.requests();
    World { server, hub, root, options, block: named.mtp.as_ref().unwrap() }
}

impl World {
    fn fetch(&self) -> Result<(), String> {
        fetch(&self.hub, &self.options, false, &STOP).map_err(|e| e.to_string())
    }

    fn plan(&self) -> Plan {
        plan(&self.options, Mode::Decide, &STOP).unwrap().expect("drafters")
    }

    /// What lies in the directory of the drafters, by the end of its name.
    fn kept(&self) -> Vec<String> {
        let names = fs::read_dir(self.root.join(DRAFTERS)).into_iter().flatten().flatten();
        let mut names: Vec<String> =
            names.map(|entry| entry.file_name().to_string_lossy().into_owned()).collect();
        names.sort();
        names.iter().map(|name| name.rsplit('-').next().unwrap().to_owned()).collect()
    }

    fn downloads(&self) -> Dir {
        Dir::new(&self.root).below(DOWNLOADS)
    }
}

impl Plan {
    /// The drafters that are loaded in a form chosen before.
    fn settled(&self) -> Vec<Drafter> {
        let settled = self.parts.iter().filter(|part| part.open.is_empty());
        settled.map(|part| part.drafter(part.form)).chain(self.others.clone()).collect()
    }

    /// The drafters whose form is measured.
    fn open(&self) -> Vec<&Part> {
        self.parts.iter().filter(|part| !part.open.is_empty()).collect()
    }

    /// Whether the load drafts with nothing.
    fn drafts_with_none(&self) -> bool {
        self.parts.is_empty() && self.others.is_empty()
    }

    fn compares(&self) -> bool {
        self.asks.lineups.len() > 1
    }

    /// Keeps `lineup` for the setup of the plan, as its first load does.
    fn keeps(&self, lineup: Lineup, open: &[Lineup], why: &str) {
        let (path, setup, tries) = self.keep.clone().expect("the first load measures");
        let (open, why) = (open.to_vec(), why.to_owned());
        let kept = KeptLineup { lineup, open, tries, setup, why, again: false };
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(&path, kept.text()).unwrap();
        mark_tried(&path);
    }

    /// The files of the drafter at `index`.
    fn files(&self, index: usize) -> &Files {
        self.parts[index].files.as_ref().expect("a directory")
    }
}

const NONE: Lineup = Lineup::NONE;
const MTP: Lineup = Lineup { mtp: true, dflash: None };
const DFLASH: Lineup = Lineup { mtp: false, dflash: Some(Place::Head) };
const BOTH: Lineup = Lineup { mtp: true, dflash: Some(Place::Head) };

const FILE: Choice = Choice::AsItIs;
const Q4: Choice = Choice::Level(Level::Q4);
const Q2: Choice = Choice::Level(Level::Q2);

#[test]
fn a_drafter_by_kind_is_fetched_written_in_both_levels_and_not_fetched_again() {
    let w = world("fetched");
    // A model by name drafts with its MTP block, which its file does not carry.
    let said = missing(&w.options).unwrap();
    assert!(said.contains("MTP/mtp.gguf of someone/Model-GGUF"), "{said}");
    w.fetch().unwrap();
    assert!(!w.server.requests().is_empty());
    assert_eq!(w.kept(), ["q2.gguf", "q4.gguf"], "and the download is gone");
    assert_eq!(missing(&w.options), None);

    let plan = w.plan();
    assert_eq!(plan.open()[0].open, [Q4, Q2], "Q4 is what Q2 is held against");
    let (wanted, files) = (&plan.parts[0].wanted, plan.files(0));
    assert!(files.size(Q2).unwrap() < files.size(Q4).unwrap());
    assert_eq!(wanted.kind, Kind::Mtp);
    // The model's own loader takes both.
    let trunk = Gguf::open(&w.options.model).unwrap();
    let config = ares_model::qwen4exp::Config::from_gguf(&trunk).unwrap();
    for (level, ty) in [(Level::Q4, GgmlType::Q4_0), (Level::Q2, GgmlType::Q2_0)] {
        let file = Gguf::open(files.level(level)).unwrap();
        let block = ares_model::qwen4exp::MtpWeights::load(&file, &config).unwrap();
        assert_eq!((block.layer.moe().gate.ty(), block.layer.moe().down.ty()), (ty, ty));
    }

    // While nothing is chosen, a loader that chooses nothing takes the one Q2 is held against.
    let unchosen = plan_of(&w.options, Mode::UseKept);
    assert!(unchosen.open().is_empty());
    assert_eq!(unchosen.settled(), [Drafter::File(files.level(Level::Q4))]);

    // A second fetch and a second plan ask for nothing.
    w.fetch().unwrap();
    w.plan();
    assert_eq!(w.server.requests(), Vec::<String>::new());

    // Once one of them is kept it is the drafter, and the other is gone.
    files.keep(Q2, "measured").unwrap();
    for mode in [Mode::Decide, Mode::UseKept] {
        let plan = plan_of(&w.options, mode);
        assert!(plan.open().is_empty());
        assert_eq!(plan.settled(), [Drafter::File(files.level(Level::Q2))]);
    }
    assert!(!files.level(Level::Q4).exists() && files.level(Level::Q2).exists());
    assert_eq!(missing(&w.options), None);
    w.fetch().unwrap();
    assert_eq!(w.server.requests(), Vec::<String>::new());
}

/// A model by name whose block is slower than none where it was measured (`mtp_by_default`
/// false, Qwen4 35B-A3B) drafts with nothing unless `--drafters` asks.
#[test]
fn a_model_by_name_that_drafts_with_none_by_default_fetches_its_block_only_when_asked() {
    let mut w = world_drafting("not-by-default", false);
    assert_eq!(missing(&w.options), None);
    let none = plan(&w.options, Mode::Decide, &STOP).unwrap();
    assert!(none.is_none(), "{none:?}");
    w.options.drafters = Some(vec![Drafter::Mtp]);
    let said = missing(&w.options).unwrap();
    assert!(said.contains("MTP/mtp.gguf of someone/Model-GGUF"), "{said}");
}

/// The table decides for the models it knows: one whose entry drafts with none by default drafts
/// with none even when its file carries an MTP block. Named with `--drafters mtp`, it takes the
/// block in its file.
#[test]
fn a_known_model_that_drafts_with_none_by_default_ignores_a_block_in_its_file() {
    let mut w = world_drafting("not-by-default-carried", false);
    let carried = synthetic().bytes_with_mtp(EXPERTS.unwrap());
    fs::write(&w.options.model, &carried).unwrap();
    let gguf = Gguf::open(&w.options.model).unwrap();
    assert!(Full::mtp(&gguf).is_some());
    let (found, others) = wanted(&w.options, &gguf).unwrap();
    assert!(found.is_empty() && others.is_empty(), "{found:?}, {others:?}");
    assert!(plan(&w.options, Mode::Decide, &STOP).unwrap().is_none());
    w.options.drafters = Some(vec![Drafter::Mtp]);
    assert_eq!(missing(&w.options), None, "the block is in the file");
    let plan = plan_of(&w.options, Mode::Decide);
    assert!(!plan.compares(), "{plan:?}");
    assert_eq!(plan.parts[0].wanted.origin, Origin::InModel, "{plan:?}");
}

/// A mixture's block by default is measured against the model without it at the first load with
/// a setup, and kept or left out as that said; a block named by `--drafters` is used.
#[test]
fn a_mixtures_block_by_default_is_weighed_once_for_each_setup() {
    let w = world("weighed");
    w.fetch().unwrap();
    let first = w.plan();
    assert_eq!((&first.asks.lineups[..], first.asks.default), (&[MTP, NONE][..], MTP));
    // Measured slower: the block is left out, which `/props` says.
    first.keeps(NONE, &[], "answers -3 %");
    let none = w.plan();
    assert!(none.drafts_with_none() && !none.compares(), "{none:?}");
    let [out] = none.left_out.as_slice() else { panic!("{none:?}") };
    assert!(out.name == "mtp" && !out.named && out.why.contains(LINEUP), "{out:?}");
    let path = &first.keep.as_ref().unwrap().0;
    let text = fs::read_to_string(path).unwrap();
    assert!(text.starts_with("none\nsetup ") && text.contains("answers -3 %"), "{text}");
    // Another setup is measured for itself, and leaves this one's verdict as it was.
    let other = LoadOptions { parallel: Some(2), ..w.options.clone() };
    let first_other = plan_of(&other, Mode::Decide);
    assert!(first_other.compares(), "measured for itself");
    first_other.keeps(MTP, &[], "answers +5 %");
    assert!(!plan_of(&other, Mode::Decide).compares());
    assert!(!w.plan().compares());
    assert_ne!(path, &first_other.keep.as_ref().unwrap().0);
    // Measured faster: the block drafts and nothing is measured.
    first.keeps(MTP, &[], "answers +12 %");
    let drafts = w.plan();
    assert!(!drafts.compares() && drafts.asks.default == MTP && drafts.parts.len() == 1);
    // Named, the block is used whatever was measured.
    first.keeps(NONE, &[], "answers -3 %");
    let named = LoadOptions { drafters: Some(vec![Drafter::Mtp]), ..w.options.clone() };
    let used = plan_of(&named, Mode::Decide);
    assert!(!used.compares() && used.asks.default == MTP && used.parts.len() == 1);
}

/// A model that has both drafters fetches both, compares them, both together and none, and says so
/// in one line with the limit and how to skip it. The verdict decides what later loads take part
/// with, fetch and write; what it left open is measured again at the first load of a server's start.
#[test]
fn a_model_with_both_drafters_compares_them_once() {
    let w = world_with("both", true, Some(&dflash_file()));
    w.fetch().unwrap();
    assert_eq!(missing(&w.options), None);
    let first = w.plan();
    assert_eq!(first.asks.lineups, [BOTH, MTP, DFLASH, NONE]);
    assert_eq!((first.asks.default, first.asks.open.len()), (MTP, 2));
    // Two forms of each, counted together, and four lineups of up to three looks.
    assert_eq!((first.asks.steps(), first.asks.most()), (2 + 4 * 3, LIMIT));
    let said = announced(&first);
    for words in [
        "the form that is kept of the mtp drafter (MTP/mtp.gguf of someone/Model-GGUF: Q4 (",
        " and of the dflash drafter (dflash.gguf of someone/Model-GGUF: Q4 (",
        "(mtp,dflash; mtp; dflash; none)",
        "at most 8 minutes beside the load itself",
        "--drafters with one of these names what drafts and skips the comparison",
    ] {
        assert!(said.contains(words), "{words}: {said}");
    }
    // Who only uses what is kept measures nothing, and drafts with the block.
    let uses = plan_of(&w.options, Mode::UseKept);
    assert_eq!((uses.asks.lineups.as_slice(), uses.keep.is_none()), (&[MTP][..], true));

    // The DFlash drafter alone: the block takes no part, and neither is fetched again for it.
    first.keeps(DFLASH, &[], "dflash 90 tok/s");
    let kept = w.plan();
    assert_eq!((kept.asks.lineups.as_slice(), kept.parts.len()), (&[DFLASH][..], 1));
    assert_eq!(kept.parts[0].wanted.kind, Kind::Dflash);
    for level in Level::ALL {
        fs::remove_file(first.files(0).level(level)).unwrap();
    }
    assert_eq!(missing(&w.options), None, "the block is not needed with this setup");
    let other = LoadOptions { parallel: Some(2), ..w.options.clone() };
    assert!(missing(&other).unwrap().contains("MTP/mtp.gguf"), "with another it is");
    w.fetch().unwrap();
    // What the user names wins over what was measured.
    let named = LoadOptions { drafters: Some(vec![Drafter::Dflash]), ..w.options.clone() };
    assert!(!plan_of(&named, Mode::Decide).compares());

    // Left open against none: once per start of the server, twice in all.
    first.keeps(DFLASH, &[NONE], "dflash 41 tok/s; none 40 tok/s");
    assert!(!w.plan().compares(), "measured in this process");
    let path = &first.keep.as_ref().unwrap().0;
    let start = || RETRIED.lock().unwrap().remove(path);
    for tries in 2..=TRIES {
        start();
        assert!(!plan_of(&w.options, Mode::UseKept).compares());
        let again = w.plan();
        assert_eq!((&again.asks.lineups[..], again.asks.default), (&[NONE, DFLASH][..], DFLASH));
        assert_eq!(again.keep.as_ref().unwrap().2, tries);
        again.keeps(DFLASH, &[NONE], "the same");
    }
    start();
    assert!(!w.plan().compares(), "after two tries it stands");
}

/// The first load of a model with both drafters goes through all of it on a model that is served:
/// the lineups are loaded and answer, the verdict is written, and what drafts and what does not is
/// said. The second load is one load.
#[test]
fn a_first_load_measures_and_a_second_one_does_not() {
    let mut w = world_with("both-loaded", true, Some(&dflash_file()));
    w.options.context = Some(4096);
    w.fetch().unwrap();
    let asked = std::cell::RefCell::new(Vec::new());
    let mut one = |options: &LoadOptions| {
        asked.borrow_mut().push(options.drafters.as_ref().map_or(0, Vec::len));
        super::super::host::load(options, Instant::now())
    };
    let loaded = load(&w.options, Mode::Decide, false, &STOP, &|_| None, &mut one).unwrap();
    let drafting = loaded.drafting().clone();
    loaded.unload();
    let loads = asked.borrow_mut().drain(..).collect::<Vec<_>>();
    assert_eq!(loads[0], 2, "both together first");
    assert!(
        loads.contains(&1) && loads.contains(&0),
        "each lineup is loaded: {loads:?} {drafting:?}"
    );
    assert_eq!(drafting.active.len() + drafting.left_out.len(), 2, "{drafting:?}");
    let left = &drafting.left_out;
    assert!(left.iter().all(|out| !out.named && out.why.contains(" tok/s")), "{left:?}");
    let written: Vec<_> = fs::read_dir(w.root.join(DRAFTERS))
        .unwrap()
        .filter_map(|entry| fs::read_to_string(entry.unwrap().path()).ok())
        .filter_map(|text| KeptLineup::read(&text))
        .collect();
    let [kept] = written.as_slice() else { panic!("{written:?}") };
    let names: Vec<_> = kept.lineup.kinds().iter().map(|kind| kind.name().to_owned()).collect();
    assert_eq!(names, drafting.active);
    let since = std::time::SystemTime::UNIX_EPOCH;
    let said = chosen_since(&Dir::new(&w.root), since);
    assert!(said.iter().any(|line| line.contains("what drafts on this machine")), "{said:?}");

    let again = load(&w.options, Mode::Decide, false, &STOP, &|_| None, &mut one).unwrap();
    assert_eq!(again.drafting().active, drafting.active);
    again.unload();
    assert_eq!(*asked.borrow(), [names.len()], "one load");
}

/// What the log says of a start with the options of `w`, its fetch and its load by `one`, to people
/// and in full.
fn started(
    w: &World,
    stop: &AtomicBool,
    one: &mut dyn FnMut(&LoadOptions) -> Result<Loaded, LoadError>,
) -> (String, String) {
    // The accounts of loads are the process's, so each test has a model of its own.
    let model = &*w.root.file_name().unwrap().to_string_lossy();
    // Another start is another process.
    RETRIED.lock().unwrap().retain(|path| !path.starts_with(&w.root));
    UNFETCHED.lock().unwrap().retain(|path, _| !path.starts_with(&w.root));
    crate::say::tests::logged(|| {
        crate::progress::begin(model);
        w.fetch().unwrap();
        crate::progress::finish();
        crate::progress::begin(model);
        let loaded = load(&w.options, Mode::Decide, false, stop, &|_| None, one).unwrap();
        super::super::log_end(&loaded, stop);
        let load = crate::progress::finish();
        crate::progress::ready_at(model, &load, "http://here", true);
        loaded.unload();
    })
}

fn on_the_host(options: &LoadOptions) -> Result<Loaded, LoadError> {
    super::super::host::load(options, Instant::now())
}

/// What the log says to people of a first load that measures: the block before the first of its
/// loads, a line for each step, and the block at the end with what was chosen, with the warnings of
/// the load that serves. A second load has none of it.
#[test]
fn a_first_load_says_that_it_is_one_and_how_far_it_is() {
    let mut w = world_with("both-said", true, Some(&dflash_file()));
    w.options.context = Some(4096);
    let mut loads = 0;
    let mut one = |options: &LoadOptions| {
        loads += 1;
        tracing::warn!(target: "ares_server::load::ram", "load {loads} shrinks a tier");
        on_the_host(options)
    };
    let (short, full) = started(&w, &STOP, &mut one);
    let at = |what: &str| short.find(what).unwrap_or_else(|| panic!("no '{what}' in {short}"));
    let begins = at("FIRST START of ");
    assert!(short.contains("up to about 10 minutes") || short.contains("up to about 9 minutes"));
    assert!(short.contains("It is done once") && short.contains("add\n    --drafters none"));
    assert!(at("Download  mtp.gguf") < begins && begins < at("Step 1 of up to "), "{short}");
    assert!(short.contains("--drafters none starts without one"), "{short}");
    assert_eq!(short.matches("FIRST START").count(), 1, "{short}");
    assert!(at("Step 1 of up to ") < at("Step 2 of up to "), "{short}");
    assert!(short.contains(": times answers without a drafter"), "{short}");
    assert!(short.contains(" tok/s written"), "{short}");
    assert!(full.contains("\"event\":\"first_start\"") && !full.contains("====="), "{full}");
    assert!(full.contains("\"event\":\"load_step\"") && !full.contains("It is done once"));
    let last = format!("load {loads} shrinks a tier");
    assert!(at(&last) < at("  READY after "), "{short}");
    assert_eq!(short.matches("shrinks a tier").count(), 1, "{short}");
    assert!(short.contains("  Chosen: answering with"), "{short}");
    assert!(short.contains("The server answers on http://here"), "{short}");

    // Where that ended in doubt a later start measures again, which is not the first.
    let again = short.contains("the next start measures once more");
    let (short, _) = started(&w, &STOP, &mut on_the_host);
    assert!(!short.contains("FIRST START"), "{short}");
    assert_eq!(short.contains("Step "), again, "{short}");
    assert_eq!(short.contains("Ready     after ") && short.contains(", listening on http"), !again);
}

/// A first start that a stop ends keeps nothing and is ready for nobody, also where the forms were
/// chosen before; the next one is a first start again.
#[test]
fn a_first_load_that_is_stopped_is_not_ready() {
    let mut w = world_with("stopped-said", true, Some(&dflash_file()));
    w.options.context = Some(4096);
    w.fetch().unwrap();
    for files in w.plan().parts.iter().filter_map(|part| part.files.as_ref()) {
        files.keep(Q4, "chosen").unwrap();
    }
    let stop = AtomicBool::new(false);
    let mut loads = 0;
    let mut one = |options: &LoadOptions| {
        loads += 1;
        let loaded = on_the_host(options);
        stop.store(loads == 2, Ordering::Release);
        loaded
    };
    let (short, _) = started(&w, &stop, &mut one);
    assert!(short.contains("FIRST START") && short.contains("Step 2 of up to "), "{short}");
    assert!(!short.contains("READY after") && !short.contains("usual time.\n  The"), "{short}");
    assert!(!short.contains("http://here"), "{short}");
    let (short, _) = started(&w, &STOP, &mut on_the_host);
    assert!(short.contains("FIRST START") && short.contains("READY after"), "{short}");
}

/// Without the network nothing is measured, and nothing says so.
#[test]
fn a_first_load_without_its_drafter_is_an_ordinary_one() {
    let mut w = world_with("offline-said", true, None);
    w.options.context = Some(4096);
    w.server.leave();
    let (short, _) = started(&w, &STOP, &mut on_the_host);
    assert!(!short.contains("FIRST START") && !short.contains("READY after"), "{short}");
    assert!(
        short.contains("Ready     after ") && short.contains("WARNING: drafter mtp"),
        "{short}"
    );
}

/// With a drafter by name only its form is measured. Where that stays open the next start says that
/// it measures again, not that it is the first, and the option that was given is not to be added.
#[test]
fn a_later_load_that_measures_again_is_no_first_one() {
    let mut w = world_with("named-said", true, None);
    w.options.context = Some(4096);
    w.options.drafters = Some(vec![Drafter::Mtp]);
    let (first, _) = started(&w, &STOP, &mut on_the_host);
    assert!(first.contains("FIRST START"), "{first}");
    assert!(first.contains("names now by\n    --drafters none"), "{first}");
    assert!(first.contains("the next start measures once more"), "{first}");
    let (second, _) = started(&w, &STOP, &mut on_the_host);
    assert!(second.contains("MEASURING ONCE MORE") && !second.contains("FIRST START"), "{second}");
}

/// A decision that was late as often as it is tried is kept, and one before that is left open.
#[test]
fn a_late_decision_is_settled_after_its_last_try() {
    let w = world("late-said");
    w.fetch().unwrap();
    let plan = w.plan();
    for again in [true, false] {
        let chosen = Chosen { form: Q4, measured: Vec::new(), how: How::Late("late".to_owned()) };
        let (said, _) = crate::say::tests::logged(|| {
            crate::progress::begin("a-model-that-is-late");
            crate::progress::first_start(LIMIT, false, "");
            crate::progress::begin_tries(1, vec!["mtp"]);
            keep_chosen(plan.files(0), &chosen);
            let load = crate::progress::finish();
            crate::progress::ready_at("a-model-that-is-late", &load, "http://here", true);
        });
        assert_eq!(said.contains("the next start measures once more"), again, "{said}");
        assert_eq!(said.contains("next start with these settings takes the usual"), !again);
    }
}

/// Without a drafter that could not be had the others are compared, and that is kept apart: once it
/// is there all are.
#[test]
fn a_drafter_that_cannot_be_had_takes_no_part_until_it_is_there() {
    let w = world_with("both-offline", true, Some(b"no drafter at all"));
    w.fetch().expect("a drafter that cannot be had is no failure");
    let plan = w.plan();
    assert_eq!(plan.asks.lineups, [MTP, NONE]);
    let [out] = plan.left_out.as_slice() else { panic!("{plan:?}") };
    assert!(out.name == "dflash" && !out.named, "{out:?}");
    plan.keeps(MTP, &[], "answers +12 %");
    assert_eq!(w.plan().asks.lineups, [MTP]);
    let gguf = Gguf::open(&w.options.model).unwrap();
    let dflash = wanted(&w.options, &gguf).unwrap().0.remove(1);
    let files = Files::of(&Dir::new(&w.root), &gguf, &dflash, &w.options).unwrap();
    let source = w.root.join("dflash.gguf");
    fs::write(&source, dflash_file()).unwrap();
    let (file, stop) = (Gguf::open(&source).unwrap(), AtomicBool::new(false));
    make(&Full::of(&file).unwrap(), &files, &Level::ALL, "it", work(&stop, false)).unwrap();
    assert_eq!(w.plan().asks.lineups, [BOTH, MTP, DFLASH, NONE], "it is there now");
}

/// What is compared, by what a model has, what was named and whether a device is free.
#[test]
fn the_lineups_follow_the_drafters_and_the_free_device() {
    let (mtp, dflash, both) = ([Kind::Mtp], [Kind::Dflash], [Kind::Mtp, Kind::Dflash]);
    let free = Some((Backend::Cuda, 1));
    let own = Lineup { mtp: false, dflash: Some(Place::Own((Backend::Cuda, 1))) };
    let of = |kinds: &[Kind], named, mixture, free| lineups(kinds, named, mixture, free);
    // A dense model.
    assert_eq!(of(&mtp, false, false, None), (vec![MTP], MTP), "as before: not weighed");
    assert_eq!(of(&dflash, false, false, None), (vec![DFLASH, NONE], DFLASH));
    assert_eq!(of(&both, false, false, None), (vec![BOTH, MTP, NONE, DFLASH], MTP));
    // A mixture.
    assert_eq!(of(&mtp, false, true, None), (vec![MTP, NONE], MTP));
    assert_eq!(of(&both, false, true, None), (vec![BOTH, MTP, DFLASH, NONE], MTP));
    assert_eq!(of(&both, false, true, free), (vec![BOTH, MTP, own, NONE, DFLASH], MTP));
    assert_eq!(of(&dflash, false, true, free), (vec![own, NONE, DFLASH], DFLASH));
    // Named, only the place of the DFlash drafter alone is open.
    for (kinds, lineup) in [(&mtp[..], MTP), (&dflash, DFLASH), (&both, BOTH)] {
        assert_eq!(of(kinds, true, true, None), (vec![lineup], lineup));
    }
    assert_eq!(of(&dflash, true, true, free), (vec![own, DFLASH], DFLASH));
    assert_eq!(of(&both, true, true, free), (vec![BOTH], BOTH));
    assert_eq!(of(&[], false, true, None), (vec![NONE], NONE));
}

/// A verdict reads back as it was written, and one that is cut is none.
#[test]
fn a_kept_lineup_reads_back() {
    let own = Lineup { mtp: false, dflash: Some(Place::Own((Backend::Vulkan, 1))) };
    for open in [vec![], vec![MTP], vec![DFLASH, NONE]] {
        let (setup, why) = ("ares 0 devices Some([0])".to_owned(), "dflash 90 tok/s".to_owned());
        let kept = KeptLineup { lineup: own, open, tries: 2, setup, why, again: false };
        assert_eq!(KeptLineup::read(&kept.text()), Some(kept.clone()));
        let cut: Vec<_> = kept.text().lines().take(3).map(str::to_owned).collect();
        assert_eq!(KeptLineup::read(&cut.join("\n")), None);
    }
}

/// A mixture's file that carries its block, loaded by path, drafts with it by default and is
/// weighed at its first load like the same model by name. Named, it drafts without weighing;
/// `--drafters none` turns it off.
#[test]
fn a_mixtures_file_with_its_block_drafts_by_default_and_is_weighed() {
    let root = scratch("drafters-carried");
    let model = synthetic();
    let carried = model.bytes_with_mtp(EXPERTS.unwrap());
    let by_default = by_path(&root, &carried, None);
    let gguf = Gguf::open(&by_default.model).unwrap();
    assert!(Full::mtp(&gguf).is_some() && mixture(&gguf));
    let default = plan_of(&by_default, Mode::Decide);
    assert!(default.compares(), "a mixture's default block is weighed: {default:?}");
    assert_eq!(default.parts.len(), 1, "{default:?}");
    // The explicit way off.
    let off = LoadOptions { drafters: Some(Vec::new()), ..by_default.clone() };
    assert!(plan(&off, Mode::Decide, &STOP).unwrap().is_none());
    // Named, it drafts without weighing.
    let named = by_path(&root, &carried, Some(vec![Drafter::Mtp]));
    let used = plan_of(&named, Mode::Decide);
    assert!(!used.compares() && used.parts.len() == 1);
    // A mixture by its metadata, whatever its architecture's name.
    let dense = root.join("no-experts.gguf");
    ares_gguf::GgufBuilder::new().str("general.architecture", "qwen4exp").write(&dense).unwrap();
    assert!(!mixture(&Gguf::open(&dense).unwrap()));
}

/// A file of a model the table knows, by the family of its norms, drafts with the model's
/// official MTP block by default, like the same model by name. Needs the small 27B file, which
/// carries no block.
#[test]
fn a_known_family_file_drafts_with_the_tables_official_mtp_block_by_default() {
    let Some(path) = std::env::var_os("ARES_TEST_QWEN38_27B_IQ2") else {
        eprintln!("skipped: set ARES_TEST_QWEN38_27B_IQ2 to run this test on that file");
        return;
    };
    let mut options = LoadOptions::new(path);
    options.models_dir = Some(scratch("drafters-family"));
    let gguf = Gguf::open(&options.model).unwrap();
    let named = family(&gguf).expect("the file is of the model");
    assert_eq!(named.name, "qwen3.8-27b");
    assert!(Full::mtp(&gguf).is_none());
    let (found, others) = wanted(&options, &gguf).unwrap();
    assert!(others.is_empty(), "{others:?}");
    let kinds: Vec<_> = found.iter().map(|wanted| wanted.kind).collect();
    assert_eq!(kinds, [Kind::Mtp, Kind::Dflash], "{found:?}");
    assert_eq!(found[0].origin, Origin::Official(named.mtp.as_ref().unwrap()));
    assert_eq!(found[1].origin, Origin::Official(named.dflash.as_ref().unwrap()));
    assert!(missing(&options).unwrap().contains("MTP/mtp-Qwen3.8-27B-Q4_0.gguf"));
}

/// What a verdict holds for: the build, and the format of the keys a load serves (#333).
#[test]
fn a_setup_names_the_build_and_the_formats() {
    let w = world("setup");
    let mixture = Gguf::open(&w.options.model).unwrap();
    let said = setup(&w.options, &mixture);
    assert!(said.starts_with(&format!("ares {} devices ", env!("CARGO_PKG_VERSION"))), "{said}");
    assert!(said.contains(" keys F16 "), "{said}");
    // The RAM a mixture was given counts, and none of a dense model with K and V in VRAM.
    let path = w.root.join("dense.gguf");
    fs::write(&path, dense(true)).unwrap();
    let dense = Gguf::open(&path).unwrap();
    let with = |gguf: &Gguf, ram| setup(&LoadOptions { ram, ..w.options.clone() }, gguf);
    assert_ne!(with(&mixture, Some(8 << 30)), with(&mixture, Some(6 << 30)));
    assert_eq!(with(&dense, Some(8 << 30)), with(&dense, None));
}

/// A card that is swapped or added: what was measured on the ones before says nothing of it.
#[test]
fn a_verdict_is_for_the_cards_it_was_measured_on() {
    let w = world("cards");
    w.fetch().unwrap();
    w.plan().keeps(NONE, &[], "answers -3 %");
    assert!(!w.plan().compares());
    HARDWARE.set("[CUDA0 another card 8]".to_owned());
    assert!(w.plan().compares());
    HARDWARE.set(String::new());
    assert!(!w.plan().compares());
}

/// Loads by the host's engine that fail where `fails` says so, and the drafters of each.
fn loads_unless(
    w: &World,
    beside: bool,
    fails: &dyn Fn(&[Kind]) -> Option<LoadError>,
) -> (Drafting, Vec<Vec<Kind>>) {
    let mut asked = Vec::new();
    let mut one = |options: &LoadOptions| {
        let kind = |drafter: &Drafter| match name_of(drafter).as_str() {
            "mtp" => Kind::Mtp,
            _ => Kind::Dflash,
        };
        let kinds: Vec<Kind> = options.drafters.iter().flatten().map(kind).collect();
        asked.push(kinds.clone());
        match fails(&kinds) {
            Some(error) => Err(error),
            None => super::super::host::load(options, Instant::now()),
        }
    };
    let loaded = load(&w.options, Mode::Decide, beside, &STOP, &|_| None, &mut one).unwrap();
    let drafting = loaded.drafting().clone();
    loaded.unload();
    (drafting, asked)
}

/// A dense model's two drafters as this machine keeps them: both fetched, their forms chosen.
fn with_both_chosen(name: &str) -> World {
    let mut w = world_with(name, true, Some(&dflash_file()));
    w.options.context = Some(4096);
    w.fetch().unwrap();
    let plan = w.plan();
    for part in &plan.parts {
        part.files.as_ref().unwrap().keep(Q4, "measured").unwrap();
    }
    w
}

/// What was measured the best and is not there any more, nor to be had: the model drafts with its
/// MTP block, the default, and not with nothing.
#[test]
fn a_kept_drafter_that_is_gone_leaves_the_default() {
    let w = with_both_chosen("gone");
    let first = w.plan();
    first.keeps(DFLASH, &[], "dflash 90 tok/s");
    assert_eq!(w.plan().asks.lineups, [DFLASH]);
    fs::remove_file(first.files(1).level(Level::Q4)).unwrap();
    w.server.leave();
    w.fetch().unwrap();
    let plan = w.plan();
    assert_eq!((plan.asks.lineups[0], plan.asks.default, plan.parts.len()), (MTP, MTP, 1));
    let [out] = plan.left_out.as_slice() else { panic!("{:?}", plan.left_out) };
    assert!(out.name == "dflash" && out.why.contains("is not there"), "{out:?}");
}

/// What was measured the best and does not load any more: the default drafts, that is kept, and the
/// first load of the next start tries what was chosen again.
#[test]
fn a_kept_lineup_that_does_not_load_gives_way_to_the_default() {
    for (name, kept) in [("alone", DFLASH), ("together", BOTH)] {
        let w = with_both_chosen(&format!("gives-way-{name}"));
        let first = w.plan();
        first.keeps(kept, &[], "the fastest");
        let large = |kinds: &[Kind]| {
            kinds.contains(&Kind::Dflash).then(|| LoadError::Start("out of memory".into()))
        };
        let (drafting, asked) = loads_unless(&w, false, &large);
        assert_eq!(drafting.active, ["mtp"], "{drafting:?}");
        let [out] = drafting.left_out.as_slice() else { panic!("{drafting:?}") };
        assert!(out.name == "dflash" && out.why.contains("out of memory"), "{out:?}");
        assert_eq!(asked.last().unwrap(), &[Kind::Mtp]);
        // The next load is one load.
        let (drafting, asked) = loads_unless(&w, false, &large);
        assert_eq!((drafting.active, asked), (vec!["mtp".to_owned()], vec![vec![Kind::Mtp]]));
        // The next start tries it again, before anything is measured.
        RETRIED.lock().unwrap().remove(&first.keep.as_ref().unwrap().0);
        let again = w.plan();
        assert_eq!((&again.asks.lineups[..], again.asks.default), (&[kept, MTP][..], MTP));
        let (drafting, asked) = loads_unless(&w, false, &large);
        assert_eq!((&drafting.active[..], asked.last().unwrap().len()), (&["mtp".into()][..], 1));
        // However often it failed: what takes no measurement is tried at every start.
        RETRIED.lock().unwrap().remove(&first.keep.as_ref().unwrap().0);
        assert!(w.plan().compares());
    }
}

/// Beside another model the drafters nobody named take the room there is, down to none, and only the
/// model itself asks for more. Nothing is kept of it: alone it drafts with what was chosen.
#[test]
fn a_drafter_nobody_named_unloads_no_other_model() {
    let w = with_both_chosen("beside");
    let first = w.plan();
    first.keeps(DFLASH, &[], "dflash 90 tok/s");
    let room = |most: usize, not: Kind| {
        move |kinds: &[Kind]| {
            let full = kinds.len() > most || kinds.contains(&not);
            full.then(|| LoadError::NoRoom("next to what is loaded".into()))
        }
    };
    let (drafting, _) = loads_unless(&w, true, &room(1, Kind::Dflash));
    assert_eq!(drafting.active, ["mtp"], "{drafting:?}");
    assert!(drafting.left_out[0].why.contains("beside the other models"), "{drafting:?}");
    let (drafting, _) = loads_unless(&w, true, &room(0, Kind::Dflash));
    assert!(drafting.active.is_empty(), "{drafting:?}");
    let mut full = |_: &LoadOptions| -> Result<Loaded, LoadError> {
        Err(LoadError::NoRoom("next to what is loaded".into()))
    };
    let error = load(&w.options, Mode::Decide, true, &STOP, &|_| None, &mut full).unwrap_err();
    assert!(matches!(error, LoadError::NoRoom(_)), "{error}");
    let (drafting, asked) = loads_unless(&w, false, &|_| None);
    assert_eq!((drafting.active, asked.len()), (vec!["dflash".to_owned()], 1));
    // Named, it has its room made.
    let named = LoadOptions { drafters: Some(vec![Drafter::Dflash]), ..w.options.clone() };
    let mut one = |options: &LoadOptions| match room(1, Kind::Dflash)(&[Kind::Dflash]) {
        Some(error) => Err(error),
        None => super::super::host::load(options, Instant::now()),
    };
    let error = load(&named, Mode::Decide, true, &STOP, &|_| None, &mut one).unwrap_err();
    assert!(matches!(error, LoadError::NoRoom(_)), "{error}");
}

/// A first load beside another model compares what has room there; the first load alone tries the
/// rest, in the same process.
#[test]
fn what_had_no_room_beside_a_model_is_tried_when_it_is_alone() {
    let w = with_both_chosen("neighbour");
    let full = |kinds: &[Kind]| {
        let full = !kinds.is_empty();
        full.then(|| LoadError::NoRoom("next to what is loaded".into()))
    };
    let (drafting, _) = loads_unless(&w, true, &full);
    assert!(drafting.active.is_empty(), "{drafting:?}");
    let (_, asked) = loads_unless(&w, true, &full);
    assert_eq!(asked, [Vec::new()], "beside it, one load");
    let (_, asked) = loads_unless(&w, false, &|_| None);
    assert!(asked.contains(&vec![Kind::Mtp]) && asked.contains(&vec![Kind::Dflash]), "{asked:?}");
}

/// Of two named drafters that do not fit together the one that fits drafts.
#[test]
fn two_named_drafters_that_do_not_fit_together_leave_one() {
    let mut w = with_both_chosen("named-both");
    w.options.drafters = Some(vec![Drafter::Mtp, Drafter::Dflash]);
    let together =
        |kinds: &[Kind]| (kinds.len() == 2).then(|| LoadError::Start("out of memory".into()));
    let (drafting, _) = loads_unless(&w, false, &together);
    assert_eq!(drafting.active, ["mtp"], "{drafting:?}");
    let [out] = drafting.left_out.as_slice() else { panic!("{drafting:?}") };
    assert!(out.name == "dflash" && out.named && out.why.contains("out of memory"), "{out:?}");
}

/// Where nothing was measured and nothing is, `/props` says so.
#[test]
fn a_load_that_measures_nothing_says_why_a_drafter_is_left_out() {
    let w = with_both_chosen("nothing-measured");
    let mut one = |options: &LoadOptions| super::super::host::load(options, Instant::now());
    let loaded = load(&w.options, Mode::UseKept, false, &STOP, &|_| None, &mut one).unwrap();
    let drafting = loaded.drafting().clone();
    loaded.unload();
    assert_eq!(drafting.active, ["mtp"]);
    assert!(drafting.left_out[0].why.contains("nothing was measured"), "{drafting:?}");
}

/// Without a models directory there is no official drafter: one nobody named is left out, and the
/// block of the model file drafts as it is.
#[test]
fn without_a_models_directory_only_a_named_drafter_is_refused() {
    let mut w = world_with("no-directory", true, Some(&dflash_file()));
    let none = || Err("there is neither XDG_DATA_HOME nor HOME".to_owned());
    let plan = |w: &World| plan_in(&w.options, none(), Mode::Decide, &STOP).map(Option::unwrap);
    let without = plan(&w).unwrap();
    assert!(without.drafts_with_none(), "{without:?}");
    assert_eq!(without.left_out.len(), 2);
    fs::write(&w.options.model, synthetic().bytes_with_mtp(EXPERTS.unwrap())).unwrap();
    let block = plan(&w).unwrap();
    assert_eq!((block.asks.default, block.settled()), (MTP, vec![Drafter::Mtp]));
    assert!(block.left_out[0].why.contains("neither XDG_DATA_HOME nor HOME"), "{block:?}");
    w.options.drafters = Some(vec![Drafter::Dflash]);
    let error = plan(&w).unwrap_err().to_string();
    assert!(error.contains("neither XDG_DATA_HOME nor HOME"), "{error}");
}

/// Without the network a drafter nobody named is asked for once by a process, and one that is named
/// at every load.
#[test]
fn a_drafter_nobody_named_is_tried_once_without_the_network() {
    let mut w = world("once");
    w.server.always(Act::Status(503, Vec::new()));
    assert!(missing(&w.options).is_some());
    w.fetch().unwrap();
    assert_eq!(w.server.requests().len(), 1);
    assert_eq!(missing(&w.options), None, "no load waits for it again");
    w.fetch().unwrap();
    assert_eq!(w.server.requests(), Vec::<String>::new());
    let why = &w.plan().left_out[0].why;
    assert!(why.contains("at its next start") && why.contains("--drafters mtp"), "{why}");
    // Whoever watches the download waits for it.
    fetch(&w.hub, &w.options, true, &STOP).unwrap();
    assert!(w.server.requests().len() > 1);
    w.options.drafters = Some(vec![Drafter::Mtp]);
    assert!(missing(&w.options).is_some());
    w.server.always(Act::Serve);
    w.fetch().unwrap();
    assert_eq!(w.plan().open().len(), 1);
}

/// In a directory nothing can be written to a verdict holds for the process, and no load measures
/// it again.
#[test]
fn a_verdict_that_cannot_be_written_holds_until_the_server_stops() {
    use std::os::unix::fs::PermissionsExt;
    let w = with_both_chosen("read-only");
    let dir = w.root.join(DRAFTERS);
    let mode = |mode| fs::set_permissions(&dir, fs::Permissions::from_mode(mode)).unwrap();
    mode(0o555);
    // Root writes there all the same (CI's container runs the tests as root).
    if fs::write(dir.join("probe"), "").is_ok() {
        mode(0o755);
        return;
    }
    let path = w.plan().keep.unwrap().0;
    let (first, _) = loads_unless(&w, false, &|_| None);
    let (second, asked) = loads_unless(&w, false, &|_| None);
    let files = w.plan().parts.first().and_then(|part| part.files.clone());
    if let Some(files) = files {
        files.keep_held(Q2, None, "it does not fit").unwrap_err();
        assert!(read_kept(&files.held_file()).unwrap().starts_with("q2\n"));
    }
    mode(0o755);
    assert!(!path.exists());
    assert_eq!((second.active, asked.len()), (first.active, 1));
}

fn plan_of(options: &LoadOptions, mode: Mode) -> Plan {
    plan(options, mode, &STOP).unwrap().expect("drafters")
}

#[test]
fn a_kept_file_that_is_not_the_one_is_made_again_and_chosen_again_only_for_other_encoders() {
    let w = world("kept");
    w.fetch().unwrap();
    let plan = w.plan();
    let files = plan.files(0);
    files.keep(Q4, "measured").unwrap();
    assert_eq!(files.kept(), Some(Q4));
    // Encoders of another build.
    let text = fs::read_to_string(files.choice()).unwrap();
    fs::write(files.choice(), text.replace("encoder", "encoder 9")).unwrap();
    assert_eq!(files.kept(), None);
    fs::write(files.choice(), &text).unwrap();
    assert_eq!(files.kept(), Some(Q4));
    // A file of another model, or of nothing: the same is made again, and what was chosen holds.
    fs::write(files.level(Level::Q4), b"GGUF").unwrap();
    assert_eq!(files.kept(), None);
    w.server.requests();
    assert!(missing(&w.options).is_some());
    w.fetch().unwrap();
    assert!(!w.server.requests().is_empty());
    assert_eq!(files.kept(), Some(Q4));
    assert!(!files.level(Level::Q2).exists());
    let plan = w.plan();
    assert_eq!(
        (plan.settled(), plan.open().len()),
        (vec![Drafter::File(files.level(Level::Q4))], 0)
    );
    // Chosen among the files of other encoders: they are made and measured again.
    fs::write(files.choice(), text.replace("encoder", "encoder 9")).unwrap();
    w.fetch().unwrap();
    assert_eq!(w.plan().open()[0].open, [Q4, Q2]);
}

#[test]
fn without_the_network_the_model_is_loaded_without_the_drafter() {
    let mut w = world("offline");
    w.server.leave();
    w.options.window = Some(4);
    w.options.draft_vocabulary = Some(PathBuf::from("/vocabulary"));
    w.options.drafters = Some(vec![Drafter::Mtp]);
    // The vocabulary is read before a byte is asked for, and this one is not there.
    let error = w.fetch().unwrap_err();
    assert!(error.contains("--draft-vocab /vocabulary"), "{error}");
    w.options.draft_vocabulary = None;
    w.fetch().expect("a drafter that cannot be had is no failure");
    let plan = w.plan();
    assert!(plan.drafts_with_none());
    assert_eq!(plan.options.window, None, "it would be refused without a drafter");
    let gguf = Gguf::open(&w.options.model).unwrap();
    let wanted = wanted(&w.options, &gguf).unwrap().0.remove(0);
    let dir = Dir::new(&w.root);
    let files = Files::of(&dir, &gguf, &wanted, &w.options).unwrap();
    let found = state(&gguf, &wanted, Ok(&files), Some(&dir), Mode::Decide, true, &STOP).unwrap();
    let (State::Missing(why), false) = found else { panic!("it is not there: {found:?}") };
    let place = w.downloads().path(&SOURCE, &w.block.file);
    assert!(why.contains(&place.display().to_string()), "{why}");
    assert_eq!(w.kept().len(), 1, "the directory of the downloads, with what came of them");

    // Placed by hand it is taken as if it had been fetched.
    let data = synthetic().draft_bytes_named(EXPERTS, true);
    fs::create_dir_all(place.parent().unwrap()).unwrap();
    fs::write(&place, data).unwrap();
    w.fetch().unwrap();
    assert_eq!(w.plan().open()[0].open, [Q4, Q2]);
    assert_eq!(w.plan().options.window, Some(4));
    assert!(!place.exists());
}

#[test]
fn a_wrong_checksum_is_no_drafter() {
    let w = world("checksum");
    w.server.always(Act::Flip(500));
    w.fetch().expect("a drafter that cannot be had is no failure");
    assert!(w.plan().drafts_with_none());
    assert!(!w.downloads().path(&SOURCE, &w.block.file).exists());
    assert!(!w.downloads().part(&SOURCE, &w.block.file).exists());
    // Another start tries again, and it may be right then.
    UNFETCHED.lock().unwrap().remove(&w.downloads().path(&SOURCE, &w.block.file));
    assert!(missing(&w.options).is_some());
    w.server.always(Act::Serve);
    w.fetch().unwrap();
    assert_eq!(w.plan().open().len(), 1);
}

#[test]
fn a_download_that_is_no_drafter_is_none() {
    let mut w = world_with("no-drafter", true, Some(b"no drafter at all"));
    w.options.drafters = Some(vec![Drafter::Dflash]);
    // Named, so that the driver of the machine is not asked.
    w.options.backend = Some(Backend::Cuda);
    w.fetch().unwrap();
    assert!(w.plan().drafts_with_none());
}

#[test]
fn too_little_disk_is_refused_before_a_byte() {
    let mut w = world("space");
    let gguf = Gguf::open(&w.options.model).unwrap();
    // Room for the download and what is spared, and not for what is written of it.
    let free = ares_hub::dir::SPARE + w.block.file.bytes + 1000;
    let dir = Dir::with_free(&w.root, free);
    // A drafter nobody named is no reason to refuse the model.
    fetch_into(&w.hub, &dir, &w.options, &gguf, false, &STOP).unwrap();
    assert_eq!(w.server.requests(), Vec::<String>::new());
    w.options.drafters = Some(vec![Drafter::Mtp]);
    let error = fetch_into(&w.hub, &dir, &w.options, &gguf, false, &STOP).unwrap_err().to_string();
    assert!(error.contains("--drafters mtp: too little disk space"), "{error}");
    assert!(error.contains("--drafters none"), "{error}");
    assert_eq!(w.server.requests(), Vec::<String>::new());
    let dir = Dir::with_free(&w.root, free + w.block.file.bytes);
    fetch_into(&w.hub, &dir, &w.options, &gguf, false, &STOP).unwrap();
}

#[test]
fn a_fetch_goes_on_from_where_a_stop_or_a_crash_left_it() {
    let w = world("crash");
    let stop = AtomicBool::new(true);
    let error = fetch(&w.hub, &w.options, false, &stop).unwrap_err().to_string();
    assert!(error.starts_with("drafter mtp: "), "the server stops, nothing is loaded: {error}");
    assert!(missing(&w.options).is_some());
    // Cut in the download: the part is gone on from.
    let dir = w.downloads();
    let single = std::slice::from_ref(&w.block.file);
    let at_once = Pace { tries: 1, patience: std::time::Duration::ZERO, ..pace() };
    let cut = Hub::at(&w.server.origin, at_once);
    w.server.then([Act::Serve, Act::Status(503, Vec::new())]);
    ares_hub::fetch(&cut, &dir, &SOURCE, single, &STOP, &mut |_| {}).unwrap_err();
    let part = dir.part(&SOURCE, &w.block.file);
    let have = fs::metadata(&part).unwrap().len();
    w.server.requests();
    // Killed while it was written smaller: the download is whole, and half a file is there.
    ares_hub::fetch(&w.hub, &dir, &SOURCE, single, &STOP, &mut |_| {}).unwrap();
    assert!(w.server.ranges()[0].starts_with(&format!("bytes={have}-")));
    let drafters = w.root.join(DRAFTERS);
    fs::write(drafters.join("x-q4.gguf.77-abc.new"), b"half").unwrap();
    assert!(missing(&w.options).is_some());
    w.fetch().unwrap();
    assert_eq!(w.server.requests(), Vec::<String>::new(), "the download was whole");
    assert_eq!(w.kept(), ["q2.gguf", "q4.gguf"]);
}

#[test]
fn only_a_loader_with_a_hub_fetches_and_only_a_drafter_that_is_missing() {
    let w = world("loader");
    let preset = crate::preset::Preset {
        id: "tiny".to_owned(),
        aliases: Vec::new(),
        options: crate::options::ModelOptions { load: w.options.clone(), ..Default::default() },
        load_on_startup: false,
        idle_unload: None,
    };
    let loader = DeviceLoader::fetching(w.hub.clone());
    assert!(loader.fetches(&preset, None).unwrap().contains("the drafter MTP/mtp.gguf"));
    assert_eq!(DeviceLoader::default().fetches(&preset, None), None);
    loader.fetch(&preset, None).unwrap();
    assert_eq!(loader.fetches(&preset, None), None);
    assert!(!w.server.requests().is_empty());
    let none = LoadOptions { drafters: Some(Vec::new()), ..w.options.clone() };
    assert_eq!(missing(&none), None);
    assert!(plan(&none, Mode::Decide, &STOP).unwrap().is_none());
}

#[test]
fn mistakes_of_the_options_are_refused_before_a_request() {
    let w = world_with("refused", true, Some(&dflash_file()));
    let refused = |change: &dyn Fn(&mut LoadOptions)| {
        let mut options = w.options.clone();
        change(&mut options);
        fetch(&w.hub, &options, false, &STOP).unwrap_err().to_string()
    };
    let dflash = || Some(vec![Drafter::Dflash]);
    // A DFlash drafter passes the check under a layer split and on Vulkan; where a driver fails is the load's to
    // report.
    let mut vulkan = w.options.clone();
    vulkan.drafters = dflash();
    vulkan.split = Some(SplitKind::Layer);
    vulkan.backend = Some(Backend::Vulkan);
    let gguf = Gguf::open(&vulkan.model).unwrap();
    check(&gguf, &vulkan).unwrap_or_else(|e| panic!("DFlash on Vulkan: {e}"));
    let error = refused(&|o| o.window = Some(99));
    assert!(error.contains("--window 99"), "{error}");
    let block = w.root.join("block.gguf");
    fs::write(&block, synthetic().draft_bytes(EXPERTS)).unwrap();
    let error = refused(&|o| o.drafters = Some(vec![Drafter::Mtp, Drafter::File(block.clone())]));
    assert!(error.contains("the model drafts with one"), "{error}");
    let error = refused(&|o| {
        o.drafters = Some(vec![Drafter::File(block.clone()), Drafter::File(block.clone())]);
    });
    assert!(error.contains("one MTP block and one DFlash drafter at most"), "{error}");
    let absent = || Some(vec![Drafter::File(PathBuf::from("/nowhere.gguf"))]);
    let error = refused(&|o| o.drafters = absent());
    assert!(error.contains("--drafters /nowhere.gguf"), "{error}");
    assert_eq!(w.server.requests(), Vec::<String>::new());
}

/// A model by name with no MTP block (Muse Glimmer) refuses `--drafters mtp`, and points at its
/// DFlash drafter where it has one; an older-block line for a model with no newer block names only
/// the block.
#[test]
fn a_named_model_without_an_mtp_block_refuses_mtp_and_points_at_its_dflash() {
    let root = scratch("drafters-no-mtp");
    let model = synthetic();
    let named = |dflash: bool| -> &'static Named {
        Box::leak(Box::new(Named {
            name: "no-mtp",
            title: "No MTP",
            architecture: "qwen4exp",
            licence: Licence { name: "none", link: "nowhere" },
            source: SOURCE,
            quants: &[],
            mtp: None,
            mtp_by_default: false,
            older_mtp: &[],
            dflash: dflash.then(|| Single {
                source: SOURCE,
                file: file_of("dflash.gguf", b"not a drafter"),
                target_layers: &[],
            }),
            mmproj: None,
            tables: &[],
            family: &[],
            shape: "",
            types: "",
        }))
    };
    for (dflash, words) in [
        (true, "has no MTP block; --drafters dflash drafts with its DFlash drafter"),
        (false, "has no MTP block; a file of one is named by its path"),
    ] {
        let mut options = by_path(&root, &trunk(&model), Some(vec![Drafter::Mtp]));
        options.named = Some(named(dflash));
        let error = plan(&options, Mode::Decide, &STOP).unwrap_err().to_string();
        assert!(error.contains(&format!("--drafters mtp: No MTP {words}")), "{error}");
    }
    let without = named(false);
    assert_eq!(
        older_said(without, "the model file's MTP block", true, true),
        "drafter mtp: the model file's MTP block is an older MTP block of No MTP."
    );
}

/// The options of a model file that is no model by name, with the drafters `list`.
fn by_path(root: &Path, model: &[u8], list: Option<Vec<Drafter>>) -> LoadOptions {
    let path = root.join("model-by-path.gguf");
    fs::write(&path, model).unwrap();
    let mut options = LoadOptions::new(path);
    (options.drafters, options.models_dir) = (list, Some(root.to_owned()));
    options
}

#[test]
fn a_model_the_table_does_not_know_has_no_official_drafter() {
    let root = scratch("drafters-unknown");
    let model = synthetic();
    for (drafter, says) in [
        (Drafter::Mtp, "this model file carries no MTP block, and Ares knows no official one"),
        (Drafter::Dflash, "Ares knows no official DFlash drafter of this model"),
    ] {
        let options = by_path(&root, &trunk(&model), Some(vec![drafter]));
        let error = plan(&options, Mode::Decide, &STOP).unwrap_err().to_string();
        assert!(error.contains(says), "{error}");
        assert_eq!(missing(&options), None, "there is nothing to fetch");
    }
    // Named by nobody, nothing drafts.
    let options = by_path(&root, &trunk(&model), None);
    assert!(plan(&options, Mode::Decide, &STOP).unwrap().is_none());
    // What is no drafter is the load's to refuse: it is loaded once, as the options name it.
    let itself = Drafter::File(root.join("model-by-path.gguf"));
    let options = by_path(&root, &trunk(&model), Some(vec![itself.clone()]));
    let left = plan_of(&options, Mode::Decide);
    assert!(left.as_is && left.settled() == [itself] && left.open().is_empty(), "{left:?}");
    let loads = std::cell::Cell::new(0);
    let mut refusing = |_: &LoadOptions| -> Result<Loaded, LoadError> {
        loads.set(loads.get() + 1);
        Err(refuse("this file is no drafter"))
    };
    let error = load(&options, Mode::Decide, false, &STOP, &|_| None, &mut refusing)
        .map(|_| ())
        .unwrap_err();
    assert!(error.to_string().contains("no drafter"), "{error}");
    assert_eq!(loads.get(), 1, "refused, not loaded without it");
}

#[test]
fn a_block_that_is_there_is_held_against_itself() {
    let root = scratch("drafters-there");
    let model = synthetic();
    let source = root.join("block.gguf");
    fs::write(&source, model.draft_bytes(EXPERTS)).unwrap();
    let named = Drafter::File(source.clone());
    for (bytes, drafter) in [
        (trunk(&model), named.clone()),
        (model.bytes_with_mtp((GgmlType::Q8_0, GgmlType::Q8_0)), Drafter::Mtp),
    ] {
        let options = by_path(&root, &bytes, Some(vec![drafter.clone()]));
        // Who only uses what is kept writes nothing.
        let plan = plan_of(&options, Mode::UseKept);
        assert_eq!((plan.settled(), plan.open().len()), (vec![drafter.clone()], 0));
        assert!(!root.join(DRAFTERS).exists());
        let plan = plan_of(&options, Mode::Decide);
        let [part] = plan.open()[..] else { panic!("{plan:?}") };
        let files = part.files.as_ref().unwrap();
        assert_eq!(part.open, [FILE, Q2, Q4], "the smallest is tried first");
        assert_eq!(part.drafter(FILE), drafter);
        // A chosen file that is gone is made again, and nothing is measured for it.
        files.keep(Q2, "it is as good").unwrap();
        fs::remove_file(files.level(Level::Q2)).unwrap();
        let again = plan_of(&options, Mode::Decide);
        assert_eq!(again.settled(), [Drafter::File(files.level(Level::Q2))]);
        assert!(files.has(Level::Q2) && !files.has(Level::Q4));
        // What is kept is what it was: the file of the operator stays in every case.
        files.keep(FILE, "it is better").unwrap();
        for mode in [Mode::Decide, Mode::UseKept] {
            assert_eq!(plan_of(&options, mode).settled(), std::slice::from_ref(&drafter));
        }
        assert!(source.exists() && !files.has(Level::Q4) && !files.has(Level::Q2));
        fs::remove_dir_all(root.join(DRAFTERS)).unwrap();
    }

    // A block in two bits is as small as it gets: nothing is written and nothing measured.
    fs::write(&source, model.draft_bytes(Some((GgmlType::Q2_0, GgmlType::Q2_0)))).unwrap();
    let options = by_path(&root, &trunk(&model), Some(vec![named.clone()]));
    let plan = plan_of(&options, Mode::Decide);
    assert_eq!((plan.settled(), plan.open().len()), (vec![named.clone()], 0));
    assert!(!root.join(DRAFTERS).exists());
    // One in four bits has the smaller one to try.
    fs::write(&source, model.draft_bytes(Some((GgmlType::Q4_0, GgmlType::Q4_0)))).unwrap();
    let plan = plan_of(&options, Mode::Decide);
    assert_eq!(plan.open()[0].open, [FILE, Q2]);
}

#[test]
fn a_directory_nothing_can_be_written_to_leaves_a_block_as_it_is() {
    let root = scratch("drafters-read-only");
    let model = synthetic().bytes_with_mtp((GgmlType::Q8_0, GgmlType::Q8_0));
    let mut options = by_path(&root, &model, Some(vec![Drafter::Mtp]));
    let file = root.join("a-file");
    fs::write(&file, b"").unwrap();
    options.models_dir = Some(file);
    let plan = plan_of(&options, Mode::Decide);
    assert_eq!((plan.settled(), plan.open().len()), (vec![Drafter::Mtp], 0));
}

/// A dense model of two layers, as far as the choice of its drafters reads it: the third is its block.
fn dense(block: bool) -> Vec<u8> {
    let layers = 2 + u32::from(block);
    let mut file = ares_gguf::GgufBuilder::new()
        .str("general.architecture", "qwen35")
        .u32("qwen35.block_count", layers)
        .u32("qwen35.embedding_length", 256)
        .u32("qwen35.nextn_predict_layers", u32::from(block))
        .tensor_f32("output_norm.weight", &[4], &[1.0; 4]);
    if block {
        let values: Vec<f32> =
            (0..256 * 8).map(|i| ((i * 37 % 101) as f32 - 50.0) / 50.0).collect();
        file = file.tensor_f32("blk.2.nextn.eh_proj.weight", &[256, 8], &values);
    }
    file.build()
}

/// A mixture under a layer split keeps the 0.1.1 default lineup: its MTP block or none. Its
/// DFlash drafter takes part there only when `--drafters` names its kind or a file.
#[test]
fn a_mixture_under_a_layer_split_drafts_with_its_dflash_drafter_only_when_named() {
    let w = world_with("layer-split-dflash", true, Some(&dflash_file()));
    let gguf = Gguf::open(&w.options.model).unwrap();
    let layer = LoadOptions { split: Some(SplitKind::Layer), ..w.options.clone() };
    let kinds = |options: &LoadOptions| -> Vec<Kind> {
        wanted(options, &gguf).unwrap().0.iter().map(|wanted| wanted.kind).collect()
    };
    assert_eq!(kinds(&layer), [Kind::Mtp], "nothing named");
    for list in [vec![Drafter::Dflash], vec![Drafter::Mtp, Drafter::Dflash]] {
        let named = LoadOptions { drafters: Some(list.clone()), ..layer.clone() };
        assert!(kinds(&named).contains(&Kind::Dflash), "{list:?}");
    }
    let path = w.root.join("named-dflash.gguf");
    fs::write(&path, dflash_file()).unwrap();
    let file = LoadOptions { drafters: Some(vec![Drafter::File(path)]), ..layer };
    assert_eq!(kinds(&file), [Kind::Dflash]);
}

#[test]
fn a_layer_split_drafts_with_what_every_placement_drafts_with() {
    let root = scratch("drafters-layer");
    let of = |block: bool, list: Option<Vec<Drafter>>, split: Option<SplitKind>| {
        let options = LoadOptions { split, ..by_path(&root, &dense(block), list) };
        let gguf = Gguf::open(&options.model).unwrap();
        let (found, others) = wanted(&options, &gguf).map_err(|e| e.to_string())?;
        Ok::<_, String>((found.len(), others))
    };
    let mtp = || Some(vec![Drafter::Mtp]);
    for block in [true, false] {
        for list in [None, mtp()] {
            let anywhere = of(block, list.clone(), None);
            for split in [SplitKind::Tensor, SplitKind::Layer] {
                assert_eq!(of(block, list.clone(), Some(split)), anywhere, "{block} {split:?}");
            }
        }
    }
    assert_eq!(of(true, None, Some(SplitKind::Layer)), Ok((1, vec![])), "the block of the file");
}

/// What a form got right: so many of `chains` chains of one draft.
fn measured(right: f64) -> Measured {
    let chains = 6000;
    Measured { tested: [chains, 0, 0], accepted: [(chains as f64 * right) as u64, 0, 0], texts: 8 }
}

#[test]
fn a_choice_is_kept_with_its_numbers_and_what_it_was_chosen_from_is_removed() {
    let root = scratch("drafters-choice");
    let files = Files {
        dir: root.clone(),
        stem: "0123-mtp-abcd".to_owned(),
        kind: Kind::Mtp,
        about: About { model: "0123".to_owned(), source: "abcd".to_owned() },
        setup: "a setup".to_owned(),
    };
    for level in Level::ALL {
        fs::write(files.level(level), b"").unwrap();
    }
    let chosen = |form: Choice, how: How| {
        let measured = vec![(FILE, measured(0.80)), (Q2, measured(0.79))];
        keep_chosen(&files, &Chosen { form, measured, how });
    };
    chosen(Q2, How::Decided);
    let text = fs::read_to_string(files.choice()).unwrap();
    assert!(text.starts_with(&format!("q2\nencoder {}\n", Kind::Mtp.encoder())), "{text}");
    assert!(text.contains("the drafter as it is: 0.80 drafts of three are right"), "{text}");
    assert!(text.contains("Q2: 0.79 drafts of three are right (± 0.01), of 6000 chains"), "{text}");
    assert!(files.level(Level::Q2).exists() && !files.level(Level::Q4).exists());

    // A stop, and a failure that says nothing of the drafter: nothing is written, nothing removed.
    fs::remove_file(files.choice()).unwrap();
    chosen(FILE, How::Stopped);
    let other = Blame::Other("its measurement failed, not its load".to_owned());
    chosen(FILE, How::Undecided("chat template".to_owned(), other));
    assert!(!files.choice().exists() && files.level(Level::Q2).exists());
    assert!(!files.held_file().exists());
}

/// What could not be decided is written down with the reason, for the setup of the load alone,
/// so that the next load with it takes what loaded without measuring again (#231: measured again at
/// every load, two minutes each); another setup (a shorter context) decides for itself, and nothing
/// is removed. Deleting the file measures again.
#[test]
fn what_could_not_be_decided_is_kept_with_its_reason_for_its_setup_alone() {
    let root = scratch("drafters-undecided");
    let model = synthetic();
    let source = root.join("block.gguf");
    fs::write(&source, model.draft_bytes(EXPERTS)).unwrap();
    let mut options = by_path(&root, &trunk(&model), Some(vec![Drafter::File(source.clone())]));
    options.context = Some(262_144);
    let mut shorter = options.clone();
    shorter.context = Some(131_072);
    let plan = plan_of(&options, Mode::Decide);
    assert_eq!(plan.open()[0].open, [FILE, Q2, Q4]);
    let files = plan.files(0);

    // The drafter as it is does not load: Q4 is loaded and kept for this setup, with the reason.
    let why = "the drafter as it is does not load: file is too large".to_owned();
    let how = How::Undecided(why, Blame::Drafter);
    keep_chosen(files, &Chosen { form: Q4, measured: Vec::new(), how });
    let text = fs::read_to_string(files.held_file()).unwrap();
    assert!(text.starts_with("q4\nsetup ares "), "{text}");
    assert!(text.contains("context Some(262144)"), "{text}");
    let encoder = format!("\nencoder {}\nnothing was decided: ", files.kind.encoder());
    assert!(text.contains(&encoder), "{text}");
    assert!(text.contains("the drafter as it is does not load: file is too large"), "{text}");
    assert!(!files.choice().exists() && files.level(Level::Q2).exists(), "nothing is decided");
    let again = plan_of(&options, Mode::Decide);
    let q4 = Drafter::File(files.level(Level::Q4));
    assert_eq!((again.settled(), again.open().len()), (vec![q4], 0), "nothing is measured");
    let other = plan_of(&shorter, Mode::Decide);
    assert_eq!((other.settled().len(), other.open().len()), (0, 1), "another context measures");
    // Deleted, it is measured again.
    fs::remove_file(files.held_file()).unwrap();
    assert_eq!(plan_of(&options, Mode::Decide).open().len(), 1);
    assert!(source.exists(), "the operator's file stays");
}

/// A choice there was no time for is tried again at the first load of a server's start, twice
/// in all; then the form it has stays.
#[test]
fn a_choice_that_was_late_is_tried_twice() {
    let root = scratch("drafters-late");
    let model = synthetic();
    let source = root.join("block.gguf");
    fs::write(&source, model.draft_bytes(EXPERTS)).unwrap();
    let options = by_path(&root, &trunk(&model), Some(vec![Drafter::File(source)]));
    for tries in 1..=TRIES {
        let plan = plan_of(&options, Mode::Decide);
        assert_eq!(plan.open().len(), 1, "try {tries}");
        let files = plan.files(0);
        let how = How::Late("no time was left".to_owned());
        keep_chosen(files, &Chosen { form: FILE, measured: vec![(FILE, measured(0.8))], how });
        assert_eq!(files.held(), Some(Held { choice: FILE, late: Some(tries) }));
        assert_eq!(plan_of(&options, Mode::Decide).open().len(), 0, "in this process");
        RETRIED.lock().unwrap().remove(&files.held_file());
    }
    assert_eq!(plan_of(&options, Mode::Decide).open().len(), 0, "after two starts");
}

/// A form chosen on other devices that does not fit these (#492: Muse Glimmer's drafter in Q4, on
/// one card of 12 GiB): the next smaller one is written, from the file that is there where the
/// download is gone, loaded, and held for this setup; the choice stays for the others.
#[test]
fn a_chosen_form_that_does_not_fit_gives_way_to_a_smaller_one_that_is_written_for_it() {
    let w = world_with("smaller", false, Some(&dflash_file()));
    let mut options = w.options.clone();
    options.drafters = Some(vec![Drafter::Dflash]);
    options.backend = Some(Backend::Cuda);
    fetch(&w.hub, &options, false, &STOP).unwrap();
    let files = plan_of(&options, Mode::Decide).files(0).clone();
    files.keep(Q4, "on two cards").unwrap();
    assert!(!files.has(Level::Q2), "it was removed when Q4 was chosen");
    let asked = std::cell::RefCell::new(Vec::new());
    let mut one = |options: &LoadOptions| {
        let [Drafter::File(path)] = &options.drafters.as_ref().unwrap()[..] else {
            panic!("{options:?}")
        };
        let name = path.file_name().unwrap().to_string_lossy().into_owned();
        asked.borrow_mut().push(name.rsplit('-').next().unwrap().to_owned());
        if name.ends_with("q4.gguf") {
            return Err(LoadError::Start("it is 130 MiB too large".into()));
        }
        super::super::host::load(options, Instant::now())
    };
    let loaded = load(&options, Mode::Decide, false, &STOP, &|_| None, &mut one).unwrap();
    assert_eq!(loaded.drafting().active, ["dflash"]);
    assert!(loaded.drafting().left_out.is_empty());
    loaded.unload();
    assert_eq!(*asked.borrow(), ["q4.gguf", "q2.gguf"]);
    assert!(files.has(Level::Q2) && files.chosen() == Some(Q4));
    assert_eq!(files.held(), Some(Held { choice: Q2, late: None }));
    // The next load with this setup takes it at once, and another setup what was chosen.
    let loaded = load(&options, Mode::Decide, false, &STOP, &|_| None, &mut one).unwrap();
    loaded.unload();
    assert_eq!(*asked.borrow(), ["q4.gguf", "q2.gguf", "q2.gguf"]);
    let other = LoadOptions { parallel: Some(1), ..options.clone() };
    assert_eq!(plan_of(&other, Mode::Decide).parts[0].form, Q4);
    // Who writes nothing takes only what is there.
    fs::remove_file(files.held_file()).unwrap();
    fs::remove_file(files.level(Level::Q2)).unwrap();
    let mut never = |options: &LoadOptions| match options.drafters.as_ref().map_or(0, Vec::len) {
        0 => super::super::host::load(options, Instant::now()),
        _ => Err(LoadError::Start("too large".into())),
    };
    let loaded = load(&options, Mode::UseKept, false, &STOP, &|_| None, &mut never).unwrap();
    assert!(loaded.drafting().active.is_empty() && !files.has(Level::Q2));
    loaded.unload();
}

/// Where no form of a drafter loads and the model loads without it, that is kept for the setup of
/// the load: later loads with it leave the drafter out, and another context tries it. Where the
/// model does not load without it either, the drafter is not at fault and nothing is kept.
#[test]
fn a_drafter_none_of_whose_forms_load_is_left_out_where_the_model_loads_without_it() {
    let root = scratch("drafters-none");
    let model = synthetic();
    let source = root.join("block.gguf");
    fs::write(&source, model.draft_bytes(EXPERTS)).unwrap();
    let mut options = by_path(&root, &trunk(&model), Some(vec![Drafter::File(source)]));
    options.context = Some(262_144);
    let mut shorter = options.clone();
    shorter.context = Some(131_072);
    let held = plan_of(&options, Mode::Decide).files(0).held_file();
    // The devices hold the same room before and after every load.
    let steady = |_: &LoadOptions| Some(vec![(0, 10 << 30)]);

    // Nothing loads, the model without it neither: the trunk does not fit, and nothing is kept.
    let mut trunk_too_large = |_: &LoadOptions| -> Result<Loaded, LoadError> {
        Err(LoadError::Start("out of memory".into()))
    };
    let error = load(&options, Mode::Decide, false, &STOP, &steady, &mut trunk_too_large)
        .map(|_| ())
        .unwrap_err();
    assert!(error.to_string().contains("out of memory"), "{error}");
    assert!(!held.exists());
    assert_eq!(plan_of(&options, Mode::Decide).open().len(), 1, "measured again");

    // No form loads, the model without it does: left out with this setup alone.
    let asked = std::cell::RefCell::new(Vec::new());
    let mut no_drafter_fits = |options: &LoadOptions| {
        let drafters = options.drafters.as_ref().map_or(0, Vec::len);
        asked.borrow_mut().push(drafters);
        if drafters > 0 {
            return Err(LoadError::Start("out of memory".into()));
        }
        super::super::host::load(options, Instant::now())
    };
    let loaded = load(&options, Mode::Decide, false, &STOP, &steady, &mut no_drafter_fits).unwrap();
    let drafting = loaded.drafting().clone();
    loaded.unload();
    assert_eq!(*asked.borrow(), [1, 1, 1, 0], "every form, then the model without them");
    // Named, it is said: nothing drafts, and why.
    assert!(drafting.active.is_empty(), "{drafting:?}");
    let [out] = drafting.left_out.as_slice() else { panic!("{drafting:?}") };
    assert_eq!((out.name.as_str(), out.named), ("mtp", true));
    assert!(out.why.contains("out of memory"), "{}", out.why);
    let text = fs::read_to_string(&held).unwrap();
    assert!(text.starts_with("none\nsetup ares "), "{text}");
    assert!(text.contains("no form of it loads: "), "{text}");
    let without = plan_of(&options, Mode::Decide);
    assert!(without.drafts_with_none(), "{without:?}");
    let other = plan_of(&shorter, Mode::Decide);
    assert_eq!(other.open().len(), 1, "another context tries it: {other:?}");
    fs::remove_file(&held).unwrap();
    assert_eq!(plan_of(&options, Mode::Decide).open().len(), 1, "deleted, it is tried again");

    // The same while other programs take memory: that says nothing of the drafter, and nothing is
    // kept (#302). Each read of the devices finds a GiB less than the one before.
    let room = std::cell::Cell::new(10u64 << 30);
    let shrinking = |_: &LoadOptions| {
        room.set(room.get() - (1 << 30));
        Some(vec![(0, room.get())])
    };
    let loaded =
        load(&options, Mode::Decide, false, &STOP, &shrinking, &mut no_drafter_fits).unwrap();
    assert_eq!(loaded.drafting().left_out.len(), 1, "still said");
    loaded.unload();
    assert!(!held.exists(), "nothing is kept");
    assert_eq!(plan_of(&options, Mode::Decide).open().len(), 1, "the next load tries it");
    // Where the devices' room cannot be read (no NVML, Vulkan) it is kept: the next start tries it
    // again, and the loads before it do not try every form each time.
    let loaded =
        load(&options, Mode::Decide, false, &STOP, &|_| None, &mut no_drafter_fits).unwrap();
    loaded.unload();
    assert!(fs::read_to_string(&held).unwrap().starts_with("none\n"), "kept");
    let without = plan_of(&options, Mode::Decide);
    assert!(without.drafts_with_none(), "{without:?}");
    fs::remove_file(&held).unwrap();
}

/// Whose a failed load with a drafter is (#302): its own, unless a device had less room when it had
/// failed than when it began; where the room cannot be read, its own too.
#[test]
fn a_failure_is_the_drafters_unless_its_devices_lost_room() {
    let held: Rooms = vec![(0, 12 << 30), (1, 11 << 30)];
    let less: Rooms = vec![(0, 12 << 30), (1, 10 << 30)];
    let noise: Rooms = vec![(0, (12 << 30) - (8 << 20)), (1, 11 << 30)];
    assert_eq!(blame_of(Some(&held), Some(&held)), Blame::Drafter);
    assert_eq!(blame_of(Some(&held), Some(&noise)), Blame::Drafter, "NVML's noise");
    let Blame::Other(why) = blame_of(Some(&held), Some(&less)) else { panic!("less room") };
    assert!(why.starts_with("device 1 had "), "{why}");
    // One sentence, no run of spaces from a wrapped literal.
    assert!(why.contains(" when it had failed: other programs took "), "{why}");
    assert!(!why.contains("  "), "{why}");
    assert_eq!(blame_of(None, None), Blame::Drafter, "no NVML, Vulkan");
    assert_eq!(blame_of(Some(&held), None), Blame::Drafter);
}

/// A measurement that fails says nothing of the drafter (the chat template's error of 2026-12-09, which
/// an earlier build kept as `file` for good): nothing is kept, and a verdict held from before goes,
/// since the drafter loaded.
#[test]
fn a_measurement_that_fails_keeps_nothing() {
    let root = scratch("drafters-measuring");
    let model = synthetic();
    let source = root.join("block.gguf");
    fs::write(&source, model.draft_bytes(EXPERTS)).unwrap();
    let options = by_path(&root, &trunk(&model), Some(vec![Drafter::File(source)]));
    let plan = plan_of(&options, Mode::Decide);
    let files = plan.files(0);
    let why = "measuring a drafter: chat template: Conflicting thinking settings";
    files.keep_held(FILE, None, why).unwrap();
    let blame = Blame::Other("its measurement failed, not its load".to_owned());
    let how = How::Undecided(why.to_owned(), blame);
    keep_chosen(files, &Chosen { form: FILE, measured: Vec::new(), how });
    assert!(!files.held_file().exists() && !files.choice().exists(), "nothing is kept");
}

/// A verdict held for a setup is tried again at the first load after the server starts, once, and
/// goes once the drafter loads (#302). One kept in this process holds until the next start; the
/// default loader, which chooses nothing, takes it as it is.
#[test]
fn a_held_verdict_is_tried_again_once_per_server_start() {
    let root = scratch("drafters-retried");
    let model = synthetic();
    let source = root.join("block.gguf");
    fs::write(&source, model.draft_bytes(EXPERTS)).unwrap();
    let options = by_path(&root, &trunk(&model), Some(vec![Drafter::File(source)]));
    let files = plan_of(&options, Mode::Decide).files(0).clone();
    files.keep_held(Choice::Without, None, "no form of it loads: out of memory").unwrap();
    let left_out = |plan: &Plan| plan.drafts_with_none();
    let kept = plan_of(&options, Mode::Decide);
    assert!(left_out(&kept), "kept in this process: {kept:?}");

    // The server starts again: the first load tries it, until a load with it has ended.
    RETRIED.lock().unwrap().remove(&files.held_file());
    assert!(left_out(&plan_of(&options, Mode::UseKept)), "the default loader takes it as it is");
    let again = plan_of(&options, Mode::Decide);
    assert!(again.open().len() == 1 && again.parts[0].again, "chosen again: {again:?}");
    files.mark_retried();
    assert!(left_out(&plan_of(&options, Mode::Decide)), "once per server start");

    // It loads now: what is chosen is kept, and the held verdict goes.
    let chosen = Chosen { form: Q2, measured: vec![(FILE, measured(0.8))], how: How::Decided };
    keep_chosen(&files, &chosen);
    assert!(!files.held_file().exists() && files.choice().exists());
}

/// A load that fails with its drafters is loaded without them, and says why: a drafter is never
/// the reason a model is not served (#231). A load that fails without them fails, and another
/// model's room is made, not worked around.
#[test]
fn a_model_that_does_not_load_with_its_drafters_is_loaded_without_them() {
    let root = scratch("drafters-fallback");
    let model = synthetic();
    let source = root.join("block.gguf");
    fs::write(&source, model.draft_bytes(EXPERTS)).unwrap();
    let mut options = by_path(&root, &trunk(&model), Some(vec![Drafter::File(source)]));
    options.window = Some(4);
    let mut asked: Vec<(usize, Option<u32>)> = Vec::new();
    let mut one = |options: &LoadOptions| {
        let drafters = options.drafters.as_ref().map_or(0, Vec::len);
        asked.push((drafters, options.window));
        if drafters > 0 {
            return Err(LoadError::Start("no outcome for the window of slot 0".into()));
        }
        super::super::host::load(options, Instant::now())
    };
    let loaded = load(&options, Mode::UseKept, false, &STOP, &|_| None, &mut one).unwrap();
    loaded.unload();
    assert_eq!(asked, [(1, Some(4)), (0, None)]);

    let mut full = |_: &LoadOptions| -> Result<Loaded, LoadError> {
        Err(LoadError::NoRoom("beside the other".into()))
    };
    let error = load(&options, Mode::UseKept, false, &STOP, &|_| None, &mut full).unwrap_err();
    assert!(matches!(error, LoadError::NoRoom(_)), "{error}");
    let mut broken = |_: &LoadOptions| -> Result<Loaded, LoadError> {
        Err(LoadError::Model("a broken file".into()))
    };
    let error = load(&options, Mode::UseKept, false, &STOP, &|_| None, &mut broken).unwrap_err();
    assert!(error.to_string().contains("a broken file"), "{error}");
}

/// A model by path with its block, named as unsloth's table names Qwen4 35B-A3B: `older_mtp` holds
/// the norm of the block in the file when `older`, of another block else.
fn by_path_with_a_block(name: &str, older: bool) -> (PathBuf, LoadOptions) {
    use sha2::{Digest, Sha256};
    let root = scratch(name);
    let carried = synthetic().bytes_with_mtp(EXPERTS.unwrap());
    let mut options = by_path(&root, &carried, Some(vec![Drafter::Mtp]));
    let gguf = Gguf::open(&options.model).unwrap();
    // A norm of the block, under the names unsloth's files or the model's makers give it.
    let of_block =
        |name: &str| name.ends_with("nextn.enorm.weight") || name.contains("pre_fc_norm");
    let norm = gguf.tensors().iter().find(|t| of_block(&t.name)).unwrap();
    let data = if older { gguf.data(norm) } else { b"the norm of another block".as_slice() };
    let sha: String = Sha256::digest(data).iter().map(|b| format!("{b:02x}")).collect();
    let older_mtp =
        vec![ares_hub::table::Norm { tensor: norm.name.clone().leak(), sha256: sha.leak() }];
    let file = File { path: "MTP/mtp-new.gguf", bytes: 1 << 21, sha256: "0", older: &[] };
    options.named = Some(Box::leak(Box::new(Named {
        name: "tiny",
        title: "Tiny",
        architecture: "qwen4exp",
        licence: Licence { name: "none", link: "nowhere" },
        source: SOURCE,
        quants: &[],
        mtp: Some(Single { source: SOURCE, file, target_layers: &[] }),
        mtp_by_default: true,
        older_mtp: older_mtp.leak(),
        dflash: None,
        mmproj: None,
        tables: &[],
        family: &[],
        shape: "",
        types: "",
    })));
    (root, options)
}

/// A block the model's makers have since replaced (`Named::older_mtp`) is said in the log with the
/// remedies, and drafts as it is: nothing is swapped for the table's newer block. Another block,
/// and the table's own, are said nothing of.
#[test]
fn an_older_block_is_said_and_drafts_as_it_is() {
    let (_root, options) = by_path_with_a_block("drafters-older", true);
    let gguf = Gguf::open(&options.model).unwrap();
    let in_model = Wanted { kind: Kind::Mtp, origin: Origin::InModel };
    let said = older_block(&options, &gguf, &in_model).expect("the older block is said");
    let title = "the model file's MTP block";
    assert_eq!(said, older_said(options.named.unwrap(), title, true, false));
    // By name, a load fetches the quant of the table's revision once the file is moved away, or the
    // new block's file is named.
    for words in [
        "the model file's MTP block is an older MTP block of Tiny",
        "it drafts as it is",
        "move the model file away, and a load by name fetches the quant at that revision",
        "fetch the block's file (MTP/mtp-new.gguf of someone/Model-GGUF at 0123abcd) and name it \
         with --drafters FILE",
    ] {
        assert!(said.contains(words), "{words}: {said}");
    }
    // By path, the model file itself may be updated or fetched again.
    let by_path = older_said(options.named.unwrap(), title, false, false);
    for words in [
        "it drafts as it is",
        "update the model file with someone/Model-GGUF's MTP/graft_mtp.py",
        "fetch it again at that revision or later",
        "(MTP/mtp-new.gguf) with --drafters",
    ] {
        assert!(by_path.contains(words), "{words}: {by_path}");
    }
    assert!(!by_path.contains("  "), "one line of single spaces: {by_path}");
    assert!(!by_path.contains("refuses"), "{by_path}");
    for line in [&said, &by_path] {
        assert!(!line.contains("  "), "one line of single spaces: {line}");
    }
    // Named as a file, it is said too; the table's own block is newer.
    let named = Wanted { kind: Kind::Mtp, origin: Origin::File(options.model.clone()) };
    assert!(older_block(&options, &gguf, &named).is_some());
    let official = Wanted {
        kind: Kind::Mtp,
        origin: Origin::Official(options.named.unwrap().mtp.as_ref().unwrap()),
    };
    assert_eq!(older_block(&options, &gguf, &official), None);
    // The model drafts with the block in its file, as without the line.
    let plan = plan_of(&options, Mode::Decide);
    let [part] = plan.parts.as_slice() else { panic!("{plan:?}") };
    assert_eq!(part.wanted.origin, Origin::InModel);

    let (_root, other) = by_path_with_a_block("drafters-newer", false);
    let gguf = Gguf::open(&other.model).unwrap();
    assert_eq!(older_block(&other, &gguf, &in_model), None);
}

/// A model by name whose block drafts by default (`mtp_by_default`) and whose file carries an
/// older block (the table takes the quants of an older revision too) drafts with none unless
/// `--drafters` asks, and the log says why; a file with the table's block drafts with it.
#[test]
fn an_older_block_drafts_only_when_asked_where_the_new_one_drafts_by_default() {
    let (_root, mut options) = by_path_with_a_block("drafters-older-default", true);
    options.drafters = None;
    let gguf = Gguf::open(&options.model).unwrap();
    assert_eq!(older_by_default(&options, &gguf), options.named);
    let none = plan(&options, Mode::Decide, &STOP).unwrap();
    assert!(none.as_ref().is_none_or(Plan::drafts_with_none), "{none:?}");
    let said = older_said(options.named.unwrap(), "the model file's MTP block", true, true);
    let words = "so the model drafts with none by default (--drafters mtp drafts with it). To draft \
                 with the new block, move";
    assert!(said.contains(words), "{said}");
    assert!(!said.contains("  "), "one line of single spaces: {said}");
    // Asked for, it drafts as it is.
    options.drafters = Some(vec![Drafter::Mtp]);
    assert_eq!(older_by_default(&options, &gguf), None);
    let plan = plan_of(&options, Mode::Decide);
    assert!(plan.parts.iter().any(|part| part.wanted.origin == Origin::InModel), "{plan:?}");

    // The table's block drafts by default, and is weighed.
    let (_root, mut newer) = by_path_with_a_block("drafters-newer-default", false);
    newer.drafters = None;
    let gguf = Gguf::open(&newer.model).unwrap();
    assert_eq!(older_by_default(&newer, &gguf), None);
    let plan = plan_of(&newer, Mode::Decide);
    assert!(plan.parts.iter().any(|part| part.wanted.origin == Origin::InModel), "{plan:?}");
    assert!(plan.compares(), "{plan:?}");
}

/// A mixture by name whose file carries its block is checked from its header before the file is
/// there (`super::fetch`): drafting with the block in the file, by default or asked for, is not
/// refused for want of the file, which is fetched after the check.
#[test]
fn a_header_alone_that_carries_its_block_is_checked_for_drafting() {
    let (_root, mut options) = by_path_with_a_block("drafters-hollow", false);
    let bytes = std::fs::read(&options.model).unwrap();
    let hollow = Gguf::hollow(&bytes, bytes.len() as u64).unwrap();
    for drafters in [None, Some(vec![Drafter::Mtp])] {
        options.drafters = drafters;
        check(&hollow, &options).unwrap_or_else(|e| panic!("{:?}: {e}", options.drafters));
    }
}

/// A mixture split by layers cannot run its DFlash drafter on a card of its own: the server
/// refuses an explicit `--draft-device` before a device or a file is opened.
#[test]
fn a_draft_device_is_refused_for_a_mixture_under_a_layer_split() {
    let w = world_with("layer-device", true, Some(&dflash_file()));
    let gguf = Gguf::open(&w.options.model).unwrap();
    let options = LoadOptions {
        drafters: Some(vec![Drafter::Dflash]),
        draft_device: Some(DraftDevice::Own(1, None)),
        split: Some(SplitKind::Layer),
        ..w.options.clone()
    };
    let error = check(&gguf, &options).unwrap_err().to_string();
    assert!(error.contains("split by layers") && error.contains("card of its own"), "{error}");
}

/// A drafter on a device of its own is the DFlash drafter: the MTP block there is not built, and
/// the option without a model drafter does nothing. Both are refused from the options alone.
#[test]
fn a_drafter_device_is_refused_for_the_mtp_block_and_without_a_drafter() {
    let (_root, mut options) = by_path_with_a_block("drafters-device", false);
    let gguf = Gguf::open(&options.model).unwrap();
    options.draft_device = Some(crate::plan::DraftDevice::Own(1, None));
    for (drafters, says) in [
        (Some(vec![Drafter::Mtp]), "the MTP block on a device of its own is not built yet"),
        (Some(Vec::new()), "--draft-device without a DFlash drafter does nothing"),
    ] {
        options.drafters = drafters;
        let error = super::super::outlook::check(&gguf, &options, false).unwrap_err().to_string();
        assert!(error.contains(says), "{:?}: {error}", options.drafters);
    }
}

/// A DFlash drafter whose file names no tap, or names the attention input, is named with
/// `-attn-input` only where the model gives it the attention input: Qwen4-35B-A3B. Flash-Next
/// and the 27B keep their names, and their forms and verdicts are not measured again.
#[test]
fn the_attention_input_tap_names_the_files_and_verdicts_of_the_35b_drafter_alone() {
    let key = |what: &str| format!("dflash.{what}");
    let drafter = |tap: Option<&str>| -> Vec<u8> {
        let values = vec![0.0f32; 64 * 8];
        let mut builder = ares_gguf::GgufBuilder::new()
            .str("general.architecture", ares_model::dflash::ARCHITECTURE)
            .u32(&key("block_count"), 1)
            .u32(&key("context_length"), 4096)
            .u32(&key("embedding_length"), 64)
            .u32(&key("feed_forward_length"), 64)
            .u32(&key("attention.head_count"), 2)
            .u32(&key("attention.head_count_kv"), 1)
            .bool(&key("attention.causal"), false)
            .f32(&key("rope.freq_base"), 10000.0)
            .f32(&key("attention.layer_norm_rms_epsilon"), 1e-6)
            .u32(&key("attention.key_length"), 32)
            .u32(&key("attention.value_length"), 32)
            .u32(&key("block_size"), 4)
            .u32(&key("conv_kernel_size"), 2)
            .u32(&key("conv_group_size"), 16)
            .u32(&key("selector_rank"), 8)
            .u32(&key("selector_top_k"), 4)
            .u32_array(&key("target_layers"), &[1])
            .u32(&key("attention.sliding_window"), 64)
            .bool_array(&key("attention.sliding_window_pattern"), &[true])
            .str_array("tokenizer.ggml.tokens", &["a", "b"])
            .u32("tokenizer.ggml.mask_token_id", 0)
            .tensor_f32("selector_hidden.weight", &[64, 8], &values)
            .tensor_f32("blk.0.attn_conv_proj.weight", &[64, 8], &values);
        if let Some(tap) = tap {
            builder = builder.str(&key("target_feature_tap"), tap);
        }
        builder.build()
    };
    let root = scratch("drafters-tap");
    let dir = Dir::new(&root);
    let make = |name: &str, tap: Option<&str>| {
        let path = root.join(name);
        fs::write(&path, drafter(tap)).unwrap();
        path
    };
    for (name, n_ctx, tap, wants_suffix) in [
        ("35b-none", 1_048_576, None, true),
        ("35b-layer", 1_048_576, Some("layer_input"), false),
        ("35b-attn", 1_048_576, Some("attn_input"), true),
        ("flash-none", 262_144, None, false),
        ("flash-attn", 262_144, Some("attn_input"), true),
    ] {
        let mut model = synthetic();
        model.shape.n_ctx = n_ctx;
        let model_path = root.join(format!("{name}.gguf"));
        fs::write(&model_path, trunk(&model)).unwrap();
        let gguf = Gguf::open(&model_path).unwrap();
        let path = make(&format!("{name}-dflash.gguf"), tap);
        let options = LoadOptions::new(&model_path);
        let wanted = Wanted { kind: Kind::Dflash, origin: Origin::File(path) };
        let files = Files::of(&dir, &gguf, &wanted, &options).unwrap();
        assert_eq!(
            files.about.source.ends_with("-attn-input"),
            wants_suffix,
            "{name}: {}",
            files.about.source
        );
        assert_eq!(files.stem.contains("-attn-input"), wants_suffix, "{name}");
    }
}

/// A model by name whose file carries the older block, loaded by default with `--window` or
/// `--draft-vocab`, is loaded without a drafter and without those options, which the log says:
/// they are no mistake of the operator's where the default drafter is left out, as where a block
/// that does not pay is.
#[test]
fn options_of_drafting_are_dropped_where_an_older_block_is_left_out_by_default() {
    let (root, mut options) = by_path_with_a_block("drafters-older-window", true);
    options.drafters = None;
    let vocabulary = root.join("vocabulary.txt");
    fs::write(&vocabulary, "# Ares draft vocabulary\n0\n").unwrap();
    let gguf = Gguf::open(&options.model).unwrap();
    for (window, draft_vocabulary) in [(Some(3), None), (None, Some(vocabulary))] {
        (options.window, options.draft_vocabulary) = (window, draft_vocabulary);
        // As it was asked, the load would refuse the option.
        let asked = super::super::outlook::check(&gguf, &options, false);
        assert!(asked.is_err_and(|e| e.to_string().contains("does nothing")));
        let plan = plan_of(&options, Mode::Decide);
        assert!(plan.drafts_with_none() && !plan.compares());
        assert_eq!((plan.options.window, &plan.options.draft_vocabulary), (None, &None));
        super::super::outlook::check(&gguf, &with(&plan.options, plan.settled()), false)
            .unwrap_or_else(|e| panic!("{window:?}: {e}"));
    }
}

/// The MTP block in a model file is named by its own bytes (`Full::digest`), not by the file's
/// fingerprint, which samples the whole file: a file whose block was replaced (unsloth's quants
/// of Qwen4 35B-A3B before and after 2026-12-07, the same size and header) neither takes the
/// files written of the other block nor its choice or verdicts. A file that differs outside the
/// block names the same block.
#[test]
fn the_block_of_a_model_file_is_named_by_its_own_bytes() {
    let (root, options) = by_path_with_a_block("drafters-block-bytes", false);
    let gguf = Gguf::open(&options.model).unwrap();
    let dir = Dir::new(&root);
    let in_model = Wanted { kind: Kind::Mtp, origin: Origin::InModel };
    let bytes = fs::read(&options.model).unwrap();
    let changed = |name: &str, tensor: &str| {
        let info = gguf.tensors().iter().find(|t| t.name == tensor).unwrap();
        let mut bytes = bytes.clone();
        bytes[info.offset as usize] ^= 1;
        let path = root.join(name);
        fs::write(&path, bytes).unwrap();
        let file = Gguf::open(&path).unwrap();
        Files::of(&dir, &file, &in_model, &options).unwrap().about.source
    };
    let of_block =
        |name: &str| name.ends_with("nextn.enorm.weight") || name.contains("pre_fc_norm");
    let norm = gguf.tensors().iter().find(|t| of_block(&t.name)).unwrap();
    let source = Files::of(&dir, &gguf, &in_model, &options).unwrap().about.source;
    assert_ne!(changed("block-changed.gguf", &norm.name), source);
    assert_eq!(changed("trunk-changed.gguf", "token_embd.weight"), source);
}

/// `--draft-device` with an official DFlash drafter, which is fetched after the check: the
/// drafter it names is promised, and the option is taken, on a device or `head`. What the
/// option cannot do with the official MTP block (the default of a mixture by name) is refused
/// before a byte is fetched, as the load would refuse it once the block is there.
#[test]
fn a_drafter_device_is_taken_for_an_official_dflash_drafter_before_it_is_fetched() {
    let w = world_with("device-official", true, Some(&dflash_file()));
    let gguf = super::super::open(&w.options).unwrap();
    let (own, head) = (Some(DraftDevice::Own(1, None)), Some(DraftDevice::Head));
    let dflash = Some(vec![Drafter::Dflash]);
    let both = Some(vec![Drafter::Mtp, Drafter::Dflash]);
    // No device is opened here; pin CUDA so a host without a CUDA driver does not default to Vulkan,
    // where an official DFlash drafter is refused.
    // By default a device named for the DFlash drafter is for it alone, without the MTP block.
    for (drafters, device) in
        [(&dflash, own), (&dflash, head), (&both, head), (&None, own), (&None, head)]
    {
        let options = LoadOptions {
            drafters: drafters.clone(),
            draft_device: device,
            backend: Some(Backend::Cuda),
            ..w.options.clone()
        };
        check(&gguf, &options).unwrap_or_else(|e| panic!("{drafters:?} {device:?}: {e}"));
    }
    let without = world("device-official-block");
    for (w, drafters, device, says) in [
        (&w, &both, own, "the MTP block on a device of its own is not built yet"),
        (&without, &None, own, "the MTP block on a device of its own is not built yet"),
        (&without, &None, head, "--draft-device without a DFlash drafter does nothing"),
    ] {
        let options = LoadOptions {
            drafters: drafters.clone(),
            draft_device: device,
            backend: Some(Backend::Cuda),
            ..w.options.clone()
        };
        let error = check(&gguf, &options).unwrap_err().to_string();
        assert!(error.contains(says), "{drafters:?} {device:?}: {error}");
    }
    // With no backend named, the default backend takes CUDA where the driver reports a device
    // this build runs and accepts the official DFlash drafter, and the check passes where the
    // default is Vulkan (a host without a CUDA driver) too. A driver that fails is the load's
    // to report.
    let default = LoadOptions {
        drafters: dflash.clone(),
        draft_device: head,
        backend: None,
        ..w.options.clone()
    };
    match super::super::devices::backend_of(&default) {
        Ok((Backend::Cuda | Backend::Hip, _)) => {
            check(&gguf, &default).unwrap_or_else(|e| panic!("default backend: {e}"));
        }
        Ok((Backend::Vulkan, _)) => {
            check(&gguf, &default).unwrap_or_else(|e| panic!("default backend: {e}"));
        }
        Err(_) => {}
    }
    assert_eq!(w.server.requests(), Vec::<String>::new());
}

/// A mixture by path with a DFlash drafter of a file of its own (a header alone, which no load
/// here reads) on `--devices 0`; the drafter as the plan wants it, and its files.
fn with_a_dflash_file(name: &str) -> (PathBuf, LoadOptions, Files) {
    let root = scratch(name);
    let drafter = root.join("dflash.gguf");
    ares_gguf::GgufBuilder::new()
        .str("general.architecture", ares_model::dflash::ARCHITECTURE)
        .write(&drafter)
        .unwrap();
    let mut options = by_path(&root, &trunk(&synthetic()), Some(vec![Drafter::File(drafter)]));
    options.devices = Some(vec![0]);
    let gguf = Gguf::open(&options.model).unwrap();
    let (mut found, _) = wanted(&options, &gguf).unwrap();
    let wanted = found.pop().expect("the DFlash drafter");
    assert_eq!(wanted.kind, Kind::Dflash);
    let files = Files::of(&names::dir(&options).unwrap(), &gguf, &wanted, &options).unwrap();
    (root, options, files)
}

/// A load with the DFlash drafter on a device of its own that fails is loaded with the drafter
/// beside the head; one that fails there too is loaded without a drafter and without the
/// option. A drafter left out for its setup takes the option with it: the model is served.
#[test]
fn a_drafter_that_fails_on_its_own_device_is_loaded_beside_the_head_then_left_out() {
    let (_root, mut options, files) = with_a_dflash_file("drafters-away-fallback");
    let own = Some(DraftDevice::Own(1, None));
    options.draft_device = own;
    let run = |fails: &dyn Fn(&LoadOptions) -> bool| {
        let mut asked: Vec<(usize, Option<DraftDevice>)> = Vec::new();
        let mut one = |o: &LoadOptions| {
            asked.push((o.drafters.as_ref().map_or(0, Vec::len), o.draft_device));
            if fails(o) {
                return Err(LoadError::Model("the drafter's device: out of memory".into()));
            }
            super::super::host::load(o, Instant::now())
        };
        let loaded = load(&options, Mode::UseKept, false, &STOP, &|_| None, &mut one).unwrap();
        loaded.unload();
        asked
    };
    let away = |o: &LoadOptions| matches!(o.draft_device, Some(DraftDevice::Own(..)));
    let head = Some(DraftDevice::Head);
    assert_eq!(run(&away), [(1, own), (1, head)]);
    let drafting = |o: &LoadOptions| o.drafters.as_ref().is_some_and(|l| !l.is_empty());
    assert_eq!(run(&drafting), [(1, own), (1, head), (0, None)]);
    // Left out for this setup (no form of it loaded before): the option goes too.
    fs::create_dir_all(&files.dir).unwrap();
    files.keep_held(Choice::Without, None, "no form of it loads: out of memory").unwrap();
    let plan = plan_of(&options, Mode::UseKept);
    assert!(plan.drafts_with_none(), "{plan:?}");
    assert_eq!(plan.options.draft_device, None);
    assert_eq!(run(&|_| false), [(0, None)]);
}
