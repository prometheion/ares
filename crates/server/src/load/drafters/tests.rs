//! The drafters of a load on made-up models and a server of the test, and the choice on loads a test
//! scripts. No device is opened and nothing leaves the machine.

use std::path::Path;

use ares_core::GgmlType;
use ares_hub::client::Pace;
use ares_hub::table::Licence;
use ares_hub::{File, Quant};
use ares_model::qwen4exp::synthetic::Synthetic;

use super::super::acceptance::{Asked, Within};
use super::super::fetch::hub_server::{Act, SOURCE, Server, file_of, pace, scratch};
use super::*;
use crate::load::DeviceLoader;
use crate::models::Loader;
use crate::plan::Backend;

static STOP: AtomicBool = AtomicBool::new(false);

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
    let server = Server::start();
    let pace = Pace { first: 1 << 20, least: 1 << 20, most: 1 << 20, ..pace() };
    let hub = Hub::at(&server.origin, pace);
    let model = synthetic();
    let (trunk, block) = (trunk(&model), model.draft_bytes_named(EXPERTS, true));
    let single = |path: &str, data: &[u8]| Single { source: SOURCE, file: file_of(path, data) };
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
        dflash: Some(single("dflash.gguf", b"no drafter at all")),
        tables: &[],
        family: &[],
        shape: "",
        types: "",
    }));
    server.add(&SOURCE, &files[0], &trunk);
    server.add(&SOURCE, &named.mtp.as_ref().unwrap().file, &block);
    let dflash = named.dflash.as_ref().expect("the tiny model has one");
    server.add(&SOURCE, &dflash.file, b"no drafter at all");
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
        fetch(&self.hub, &self.options, &STOP).map_err(|e| e.to_string())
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

fn choices(candidates: &[Candidate]) -> Vec<Choice> {
    candidates.iter().map(|candidate| candidate.choice).collect()
}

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
    let [(wanted, files, candidates)] = plan.open.as_slice() else { panic!("{plan:?}") };
    assert_eq!(choices(candidates), [Q4, Q2], "Q4 is what Q2 is held against");
    assert!(candidates[1].bytes < candidates[0].bytes);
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
    assert!(unchosen.open.is_empty());
    assert_eq!(unchosen.settled, [Drafter::File(files.level(Level::Q4))]);

    // A second fetch and a second plan ask for nothing.
    w.fetch().unwrap();
    w.plan();
    assert_eq!(w.server.requests(), Vec::<String>::new());

    // Once one of them is kept it is the drafter, and the other is gone.
    files.keep(Q2, "measured").unwrap();
    for mode in [Mode::Decide, Mode::UseKept] {
        let plan = plan_of(&w.options, mode);
        assert!(plan.open.is_empty());
        assert_eq!(plan.settled, [Drafter::File(files.level(Level::Q2))]);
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
    assert!(none.as_ref().is_none_or(|p| p.settled.is_empty() && p.open.is_empty()), "{none:?}");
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
    assert!(plan.weigh.is_none(), "{plan:?}");
    assert!(
        plan.open.iter().any(|(wanted, _, _)| wanted.origin == Origin::InModel)
            || plan.settled == [Drafter::Mtp],
        "{plan:?}"
    );
}

/// A mixture's block by default is measured against the model without it at the first load with
/// a setup, and kept or left out as that said; a block named by `--drafters` is used.
#[test]
fn a_mixtures_block_by_default_is_weighed_once_for_each_setup() {
    let w = world("weighed");
    w.fetch().unwrap();
    let first = plan_of(&w.options, Mode::Decide);
    let (files, setup) = first.weigh.as_ref().expect("the first load measures");
    assert!(!first.open.is_empty() || !first.settled.is_empty());
    // Measured slower: the block is left out.
    files.keep_paid(false, setup, "answers -3 %").unwrap();
    let none = plan(&w.options, Mode::Decide, &STOP).unwrap();
    assert!(
        none.as_ref()
            .is_none_or(|p| p.settled.is_empty() && p.open.is_empty() && p.weigh.is_none()),
        "{none:?}"
    );
    let text = fs::read_to_string(files.pays_file(setup)).unwrap();
    assert!(text.starts_with("none\nsetup ") && text.contains("answers -3 %"), "{text}");
    // Another setup is measured for itself, and leaves this one's verdict as it was.
    let other = LoadOptions { parallel: Some(2), ..w.options.clone() };
    let (_, other_setup) = plan_of(&other, Mode::Decide).weigh.expect("measured for itself");
    files.keep_paid(true, &other_setup, "answers +5 %").unwrap();
    assert!(plan_of(&other, Mode::Decide).weigh.is_none());
    assert!(plan(&w.options, Mode::Decide, &STOP).unwrap().is_none_or(|p| p.weigh.is_none()));
    assert_ne!(files.pays_file(setup), files.pays_file(&other_setup));
    // Measured faster: the block drafts and nothing is measured.
    files.keep_paid(true, setup, "answers +12 %").unwrap();
    let drafts = plan_of(&w.options, Mode::Decide);
    assert!(drafts.weigh.is_none() && !(drafts.open.is_empty() && drafts.settled.is_empty()));
    // Named, the block is used whatever was measured.
    files.keep_paid(false, setup, "answers -3 %").unwrap();
    let named = LoadOptions { drafters: Some(vec![Drafter::Mtp]), ..w.options.clone() };
    let used = plan_of(&named, Mode::Decide);
    assert!(used.weigh.is_none() && !(used.open.is_empty() && used.settled.is_empty()));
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
    assert!(default.weigh.is_some(), "a mixture's default block is weighed: {default:?}");
    assert!(!default.open.is_empty() || !default.settled.is_empty(), "{default:?}");
    // The explicit way off.
    let off = LoadOptions { drafters: Some(Vec::new()), ..by_default.clone() };
    assert!(plan(&off, Mode::Decide, &STOP).unwrap().is_none());
    // Named, it drafts without weighing.
    let named = by_path(&root, &carried, Some(vec![Drafter::Mtp]));
    let used = plan_of(&named, Mode::Decide);
    assert!(used.weigh.is_none() && !(used.open.is_empty() && used.settled.is_empty()));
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
    assert_eq!(found.len(), 1, "{found:?}");
    assert_eq!(found[0].kind, Kind::Mtp);
    assert_eq!(found[0].origin, Origin::Official(named.mtp.as_ref().unwrap()));
    assert!(missing(&options).unwrap().contains("MTP/mtp-Qwen3.8-27B-Q4_0.gguf"));
}

/// The block is measured before and after the model without it: where the two disagree the
/// default stands, and the verdict is kept per build and way of measuring.
#[test]
fn a_weigh_drops_the_block_only_where_both_measurements_say_so() {
    let of = |decode: f64, prompt: f64| acceptance::Speed {
        decode: (0..6).map(|at| (at, decode * (1.0 + 0.01 * at as f64))).collect(),
        prompt: vec![prompt, prompt * 1.01, prompt * 0.99],
        short: Vec::new(),
    };
    let without = of(30.0, 1000.0);
    let (fast, slow) = (of(36.0, 1000.0), of(27.0, 1000.0));
    let verdict = |first, second| weigh_verdict(first, &without, second);
    assert!(verdict(&fast, &fast).0);
    let (pays, said) = verdict(&slow, &slow);
    assert!(!pays && said.starts_with("it does not surely pay in either"), "{said}");
    for (first, second) in [(&fast, &slow), (&slow, &fast)] {
        let (pays, said) = verdict(first, second);
        assert!(pays && said.contains("the default stands"), "{said}");
    }
    let said = setup(&LoadOptions::new(""));
    assert!(said.starts_with(&format!("ares {} weigh {WEIGH} ", env!("CARGO_PKG_VERSION"))));
    // The keys' format is part of it: f16 is what a load serves (#333).
    assert!(said.contains(" keys F16 "), "{said}");
}

fn plan_of(options: &LoadOptions, mode: Mode) -> Plan {
    plan(options, mode, &STOP).unwrap().expect("drafters")
}

#[test]
fn a_kept_file_that_is_not_the_one_is_made_again_and_chosen_again_only_for_other_encoders() {
    let w = world("kept");
    w.fetch().unwrap();
    let plan = w.plan();
    let files = &plan.open[0].1;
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
    assert_eq!((plan.settled, plan.open.len()), (vec![Drafter::File(files.level(Level::Q4))], 0));
    // Chosen among the files of other encoders: they are made and measured again.
    fs::write(files.choice(), text.replace("encoder", "encoder 9")).unwrap();
    w.fetch().unwrap();
    assert_eq!(choices(&w.plan().open[0].2), [Q4, Q2]);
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
    assert!(plan.settled.is_empty() && plan.open.is_empty());
    assert_eq!(plan.options.window, None, "it would be refused without a drafter");
    let gguf = Gguf::open(&w.options.model).unwrap();
    let wanted = wanted(&w.options, &gguf).unwrap().0.remove(0);
    let State::Missing(why) =
        state(&w.options, &gguf, &wanted, Mode::Decide, &STOP, &mut Vec::new()).unwrap()
    else {
        panic!("it is not there");
    };
    let place = w.downloads().path(&SOURCE, &w.block.file);
    assert!(why.contains(&place.display().to_string()), "{why}");
    assert_eq!(w.kept().len(), 1, "the directory of the downloads, with what came of them");

    // Placed by hand it is taken as if it had been fetched.
    let data = synthetic().draft_bytes_named(EXPERTS, true);
    fs::create_dir_all(place.parent().unwrap()).unwrap();
    fs::write(&place, data).unwrap();
    w.fetch().unwrap();
    assert_eq!(choices(&w.plan().open[0].2), [Q4, Q2]);
    assert_eq!(w.plan().options.window, Some(4));
    assert!(!place.exists());
}

#[test]
fn a_wrong_checksum_is_no_drafter() {
    let w = world("checksum");
    w.server.always(Act::Flip(500));
    w.fetch().expect("a drafter that cannot be had is no failure");
    assert!(w.plan().settled.is_empty() && w.plan().open.is_empty());
    assert!(!w.downloads().path(&SOURCE, &w.block.file).exists());
    assert!(!w.downloads().part(&SOURCE, &w.block.file).exists());
    // Another start tries again, and it may be right then.
    assert!(missing(&w.options).is_some());
    w.server.always(Act::Serve);
    w.fetch().unwrap();
    assert_eq!(w.plan().open.len(), 1);
}

#[test]
fn a_download_that_is_no_drafter_is_none() {
    let mut w = world("no-drafter");
    w.options.drafters = Some(vec![Drafter::Dflash]);
    // Named, so that the driver of the machine is not asked.
    w.options.backend = Some(Backend::Cuda);
    w.fetch().unwrap();
    assert!(w.plan().settled.is_empty() && w.plan().open.is_empty());
}

#[test]
fn too_little_disk_is_refused_before_a_byte() {
    let w = world("space");
    let gguf = Gguf::open(&w.options.model).unwrap();
    // Room for the download and what is spared, and not for what is written of it.
    let free = ares_hub::dir::SPARE + w.block.file.bytes + 1000;
    let dir = Dir::with_free(&w.root, free);
    let error = fetch_into(&w.hub, &dir, &w.options, &gguf, &STOP).unwrap_err().to_string();
    assert!(error.contains("--drafters mtp: too little disk space"), "{error}");
    assert!(error.contains("--drafters none"), "{error}");
    assert_eq!(w.server.requests(), Vec::<String>::new());
    let dir = Dir::with_free(&w.root, free + w.block.file.bytes);
    fetch_into(&w.hub, &dir, &w.options, &gguf, &STOP).unwrap();
}

#[test]
fn a_fetch_goes_on_from_where_a_stop_or_a_crash_left_it() {
    let w = world("crash");
    let stop = AtomicBool::new(true);
    let error = fetch(&w.hub, &w.options, &stop).unwrap_err().to_string();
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
    assert!(loader.fetches(&preset).unwrap().contains("the drafter MTP/mtp.gguf"));
    assert_eq!(DeviceLoader::default().fetches(&preset), None);
    loader.fetch(&preset, None).unwrap();
    assert_eq!(loader.fetches(&preset), None);
    assert!(!w.server.requests().is_empty());
    let none = LoadOptions { drafters: Some(Vec::new()), ..w.options.clone() };
    assert_eq!(missing(&none), None);
    assert!(plan(&none, Mode::Decide, &STOP).unwrap().is_none());
}

#[test]
fn mistakes_of_the_options_are_refused_before_a_request() {
    let w = world("refused");
    let refused = |change: &dyn Fn(&mut LoadOptions)| {
        let mut options = w.options.clone();
        change(&mut options);
        fetch(&w.hub, &options, &STOP).unwrap_err().to_string()
    };
    let dflash = || Some(vec![Drafter::Dflash]);
    let error = refused(&|o| (o.drafters, o.split) = (dflash(), Some(SplitKind::Layer)));
    assert!(error.contains("not built for a layer split"), "{error}");
    // A DFlash drafter passes the check on Vulkan; where a driver fails is the load's to
    // report.
    let mut vulkan = w.options.clone();
    vulkan.drafters = dflash();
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
            dflash: dflash
                .then(|| Single { source: SOURCE, file: file_of("dflash.gguf", b"not a drafter") }),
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
    assert!(left.as_is && left.settled == [itself] && left.open.is_empty(), "{left:?}");
    let loads = std::cell::Cell::new(0);
    let mut refusing = |_: &LoadOptions| -> Result<Loaded, LoadError> {
        loads.set(loads.get() + 1);
        Err(refuse("this file is no drafter"))
    };
    let error =
        load(&options, Mode::Decide, &STOP, &|_| None, &mut refusing).map(|_| ()).unwrap_err();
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
        assert_eq!((plan.settled, plan.open.len()), (vec![drafter.clone()], 0));
        assert!(!root.join(DRAFTERS).exists());
        let plan = plan_of(&options, Mode::Decide);
        let [(_, files, candidates)] = plan.open.as_slice() else { panic!("{plan:?}") };
        assert_eq!(choices(candidates), [FILE, Q2, Q4], "the smallest is tried first");
        assert_eq!(candidates[0].drafter, drafter);
        // A chosen file that is gone is made again, and nothing is measured for it.
        files.keep(Q2, "it is as good").unwrap();
        fs::remove_file(files.level(Level::Q2)).unwrap();
        let again = plan_of(&options, Mode::Decide);
        assert_eq!(again.settled, [Drafter::File(files.level(Level::Q2))]);
        assert!(files.has(Level::Q2) && !files.has(Level::Q4));
        // What is kept is what it was: the file of the operator stays in every case.
        files.keep(FILE, "it is better").unwrap();
        for mode in [Mode::Decide, Mode::UseKept] {
            assert_eq!(plan_of(&options, mode).settled, std::slice::from_ref(&drafter));
        }
        assert!(source.exists() && !files.has(Level::Q4) && !files.has(Level::Q2));
        fs::remove_dir_all(root.join(DRAFTERS)).unwrap();
    }

    // A block in two bits is as small as it gets: nothing is written and nothing measured.
    fs::write(&source, model.draft_bytes(Some((GgmlType::Q2_0, GgmlType::Q2_0)))).unwrap();
    let options = by_path(&root, &trunk(&model), Some(vec![named.clone()]));
    let plan = plan_of(&options, Mode::Decide);
    assert_eq!((plan.settled, plan.open.len()), (vec![named.clone()], 0));
    assert!(!root.join(DRAFTERS).exists());
    // One in four bits has the smaller one to try.
    fs::write(&source, model.draft_bytes(Some((GgmlType::Q4_0, GgmlType::Q4_0)))).unwrap();
    let plan = plan_of(&options, Mode::Decide);
    assert_eq!(choices(&plan.open[0].2), [FILE, Q2]);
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
    assert_eq!((plan.settled, plan.open.len()), (vec![Drafter::Mtp], 0));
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

#[test]
fn nothing_is_fetched_or_chosen_for_a_layer_split_which_has_no_place_for_the_block() {
    let root = scratch("drafters-layer");
    let of = |block: bool, list: Option<Vec<Drafter>>, split: Option<SplitKind>| {
        let options = LoadOptions { split, ..by_path(&root, &dense(block), list) };
        let gguf = Gguf::open(&options.model).unwrap();
        let (found, others) = wanted(&options, &gguf).map_err(|e| e.to_string())?;
        Ok::<_, String>((found.len(), others))
    };
    let (layer, mtp) = (Some(SplitKind::Layer), || Some(vec![Drafter::Mtp]));
    assert_eq!(of(true, None, None), Ok((1, vec![])), "the block of the file, by default");
    assert_eq!(of(true, None, Some(SplitKind::Tensor)), Ok((1, vec![])));
    assert_eq!(of(true, None, layer), Ok((0, vec![Drafter::Mtp])), "it is left to the load");
    assert_eq!(of(true, mtp(), layer), Ok((0, vec![Drafter::Mtp])));
    assert_eq!(of(false, None, layer), Ok((0, vec![])));
    let error = of(false, mtp(), layer).unwrap_err();
    assert!(error.contains("none is fetched for a layer split"), "{error}");
    // The load takes the block as it is, and says that the model drafts with it (`/props`).
    let options = LoadOptions { split: layer, ..by_path(&root, &dense(true), None) };
    let left = plan_of(&options, Mode::Decide);
    assert_eq!((left.settled.as_slice(), left.open.len()), ([Drafter::Mtp].as_slice(), 0));
    assert!(left.as_is && left.weigh.is_none() && left.left_out.is_empty(), "{left:?}");
    let asked = std::cell::RefCell::new(Vec::new());
    let mut one = |options: &LoadOptions| {
        asked.borrow_mut().push(options.drafters.clone());
        super::super::host::load(options, Instant::now())
    };
    let loaded = load(&options, Mode::Decide, &STOP, &|_| None, &mut one).unwrap();
    let drafting = loaded.drafting().clone();
    loaded.unload();
    assert_eq!(*asked.borrow(), [None], "loaded once, as it was asked");
    assert_eq!(drafting.active, ["mtp"], "{drafting:?}");
    assert!(drafting.left_out.is_empty(), "{drafting:?}");
    let without = LoadOptions { split: layer, ..by_path(&root, &dense(false), None) };
    assert!(plan(&without, Mode::Decide, &STOP).unwrap().is_none(), "nothing drafts");
}

/// Loads a test scripts: what each candidate does, and what was done in which order.
struct Scripted {
    /// The drafts of three that are right, by candidate; `None` does not load.
    right: Vec<Option<f64>>,
    chains: u64,
    /// The loads after which a stop ends the measurement.
    stop_at: usize,
    /// The first load that fails, whatever is loaded (the memory went to another program).
    fails_from: usize,
    /// Every measurement fails, as one on the chat template's error did.
    measure_fails: bool,
    loads: usize,
    done: Vec<String>,
}

impl Scripted {
    fn new(right: &[Option<f64>]) -> Self {
        let right = right.to_vec();
        Self {
            right,
            chains: 6000,
            stop_at: usize::MAX,
            fails_from: usize::MAX,
            measure_fails: false,
            loads: 0,
            done: Vec::new(),
        }
    }
}

impl Trial for Scripted {
    type Loaded = Choice;

    fn load(&mut self, candidate: &Candidate) -> Result<Choice, LoadError> {
        self.loads += 1;
        let at = [FILE, Q4, Q2].iter().position(|choice| *choice == candidate.choice).unwrap();
        if self.loads >= self.fails_from {
            return Err(refuse("the memory is taken"));
        }
        match self.right[at] {
            Some(_) => {
                self.done.push(format!("load {}", candidate.choice.name()));
                Ok(candidate.choice)
            }
            None => Err(refuse(format!("{} is too large", candidate.choice.name()))),
        }
    }

    fn measure(&mut self, loaded: &Choice) -> Result<Option<Measured>, LoadError> {
        if self.loads >= self.stop_at {
            return Ok(None);
        }
        if self.measure_fails {
            return Err(LoadError::Start("measuring a drafter: chat template: it failed".into()));
        }
        let at = [FILE, Q4, Q2].iter().position(|choice| choice == loaded).unwrap();
        let right = self.right[at].expect("it was loaded");
        // One draft of three, right so often.
        let accepted = (self.chains as f64 * right) as u64;
        Ok(Some(Measured { tested: [self.chains, 0, 0], accepted: [accepted, 0, 0], texts: 8 }))
    }

    fn unload(&mut self, loaded: Choice) {
        self.done.push(format!("unload {}", loaded.name()));
    }
}

fn candidates(list: &[Choice]) -> Vec<Candidate> {
    let of = |choice: &Choice| Candidate {
        choice: *choice,
        drafter: Drafter::File(PathBuf::from(choice.name())),
        bytes: 1 << 20,
    };
    list.iter().map(of).collect()
}

/// What is kept of `list` with what each gets right (as it is, Q4, Q2), and what was done.
fn decided(list: &[Choice], mut trial: Scripted) -> (Choice, bool, String) {
    let candidates = candidates(list);
    let Ok(Decided::Outcome(outcome)) = decide(&candidates, &mut trial) else {
        panic!("nothing loaded");
    };
    let chosen = candidates[outcome.loaded_with].choice;
    assert_eq!(outcome.loaded, chosen);
    (chosen, outcome.undecided.is_none(), trial.done.join(", "))
}

#[test]
fn the_smallest_that_drafts_as_well_is_kept() {
    let there = [FILE, Q2, Q4];
    let run = |right: &[Option<f64>]| decided(&there, Scripted::new(right));
    let (kept, sure, done) = run(&[Some(0.80), Some(0.80), Some(0.79)]);
    assert_eq!((kept, sure), (Q2, true));
    assert_eq!(done, "load file, unload file, load q2", "what is kept is loaded");
    let (kept, sure, done) = run(&[Some(0.80), Some(0.79), Some(0.70)]);
    assert_eq!((kept, sure), (Q4, true));
    assert_eq!(done, "load file, unload file, load q2, unload q2, load q4");
    let (kept, sure, done) = run(&[Some(0.80), Some(0.75), Some(0.70)]);
    assert_eq!((kept, sure), (FILE, true));
    assert_eq!(done, "load file, unload file, load q2, unload q2, load q4, unload q4, load file");
    // A download has no baseline but Q4.
    let run = |right: &[Option<f64>]| decided(&[Q4, Q2], Scripted::new(right));
    assert_eq!(run(&[None, Some(0.8), Some(0.8)]).0, Q2);
    let (kept, sure, done) = run(&[None, Some(0.8), Some(0.7)]);
    assert_eq!((kept, sure), (Q4, true));
    assert_eq!(done, "load q4, unload q4, load q2, unload q2, load q4");
}

#[test]
fn what_cannot_be_compared_is_not_decided() {
    let there = [FILE, Q2, Q4];
    // Too large for the cards: the largest that loads, and the next load tries again.
    let (kept, sure, _) = decided(&there, Scripted::new(&[None, Some(0.8), Some(0.8)]));
    assert_eq!((kept, sure), (Q4, false));
    let (kept, sure, _) = decided(&there, Scripted::new(&[None, None, Some(0.8)]));
    assert_eq!((kept, sure), (Q2, false));
    let mut trial = Scripted::new(&[None, None, None]);
    let Ok(Decided::NoForm(error, _)) = decide(&candidates(&there), &mut trial) else {
        panic!("no form loads");
    };
    assert!(error.to_string().contains("file is too large"), "the baseline's: {error}");
    // The baseline, measured, does not load again: an error, which says nothing of the forms.
    let mut trial = Scripted::new(&[Some(0.8), Some(0.7), Some(0.6)]);
    trial.fails_from = 4;
    let error = decide(&candidates(&there), &mut trial).map(|_| ()).unwrap_err();
    assert!(error.to_string().contains("the memory is taken"), "{error}");
    // A candidate that does not load, which is not expected of a smaller one.
    let (kept, sure, done) = decided(&there, Scripted::new(&[Some(0.8), Some(0.8), None]));
    assert_eq!((kept, sure), (FILE, false));
    assert_eq!(done, "load file, unload file, load file");
    // A stop ends it with what is loaded.
    for (stop_at, loaded) in [(1, FILE), (2, Q2), (3, Q4)] {
        let mut trial = Scripted::new(&[Some(0.8), Some(0.7), Some(0.6)]);
        trial.stop_at = stop_at;
        let (kept, sure, _) = decided(&there, trial);
        assert_eq!((kept, sure), (loaded, false), "{stop_at}");
    }
    // A placement in which nothing drafts.
    let mut trial = Scripted::new(&[Some(0.8), Some(0.8), Some(0.8)]);
    trial.chains = 0;
    let (kept, sure, done) = decided(&there, trial);
    assert_eq!((kept, sure, done.as_str()), (FILE, false, "load file"));
    // A text too short to say anything: what there was before, so that it is not tried again.
    let mut trial = Scripted::new(&[Some(0.8), Some(0.8), Some(0.8)]);
    trial.chains = 20;
    let (kept, sure, done) = decided(&there, trial);
    assert_eq!((kept, sure), (FILE, true));
    assert_eq!(done, "load file");
}

#[test]
fn another_model_makes_room_before_a_smaller_drafter_is_tried() {
    struct Full;
    impl Trial for Full {
        type Loaded = ();

        fn load(&mut self, _: &Candidate) -> Result<(), LoadError> {
            Err(LoadError::NoRoom("beside the other".to_owned()))
        }

        fn measure(&mut self, (): &()) -> Result<Option<Measured>, LoadError> {
            unreachable!("nothing was loaded")
        }

        fn unload(&mut self, (): ()) {}
    }
    let error = decide(&candidates(&[FILE, Q2]), &mut Full).map(|_| ()).unwrap_err();
    assert!(matches!(error, LoadError::NoRoom(_)), "{error}");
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
    let wanted = Wanted { kind: Kind::Mtp, origin: Origin::InModel };
    let mut trial = Scripted::new(&[Some(0.80), Some(0.8), Some(0.79)]);
    let (_, drafter) =
        choose(&wanted, &files, &candidates(&[FILE, Q2, Q4]), &mut trial, &mut Vec::new()).unwrap();
    assert_eq!(drafter, Drafter::File(PathBuf::from("q2")));
    let text = fs::read_to_string(files.choice()).unwrap();
    assert!(text.starts_with(&format!("q2\nencoder {}\n", Kind::Mtp.encoder())), "{text}");
    assert!(text.contains("the drafter as it is: 0.80 drafts of three are right"), "{text}");
    assert!(text.contains("Q2: 0.79 drafts of three are right (± 0.01), of 6000 chains"), "{text}");
    assert!(files.level(Level::Q2).exists() && !files.level(Level::Q4).exists());

    // Nothing decided: nothing is written and nothing removed.
    fs::remove_file(files.choice()).unwrap();
    let mut trial = Scripted::new(&[Some(0.8), Some(0.8), Some(0.8)]);
    trial.stop_at = 2;
    choose(&wanted, &files, &candidates(&[FILE, Q2, Q4]), &mut trial, &mut Vec::new()).unwrap();
    assert!(!files.choice().exists() && files.level(Level::Q2).exists());
    assert!(!files.held_file().exists());
}

/// What could not be decided is written down with the reason, for the setup of the load alone,
/// so that the next load with it takes what loaded without measuring again (#231: measured again at
/// every load, two minutes each); another setup (a shorter context) decides for itself, and nothing
/// is removed. Deleting the file measures again. A stop is no result and writes nothing, and where
/// no form loads the choice writes nothing either ([`load`] does, once the model loads without it).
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
    let [(wanted, files, candidates)] = plan.open.as_slice() else { panic!("{plan:?}") };
    assert_eq!(choices(candidates), [FILE, Q2, Q4]);

    // The drafter as it is does not load: Q4 is loaded and kept for this setup, with the reason.
    let mut trial = Scripted::new(&[None, Some(0.8), Some(0.8)]);
    let (_, drafter) = choose(wanted, files, candidates, &mut trial, &mut Vec::new()).unwrap();
    assert_eq!(drafter, Drafter::File(files.level(Level::Q4)));
    let text = fs::read_to_string(files.held_file()).unwrap();
    assert!(text.starts_with("q4\nsetup ares "), "{text}");
    assert!(text.contains("context Some(262144)"), "{text}");
    let encoder = format!("\nencoder {}\nnothing was decided: ", files.kind.encoder());
    assert!(text.contains(&encoder), "{text}");
    assert!(text.contains("the drafter as it is does not load: file is too large"), "{text}");
    assert!(!files.choice().exists() && files.level(Level::Q2).exists(), "nothing is decided");
    let again = plan_of(&options, Mode::Decide);
    assert_eq!((again.settled, again.open.len()), (vec![drafter], 0), "nothing is measured");
    let other = plan_of(&shorter, Mode::Decide);
    assert_eq!((other.settled.len(), other.open.len()), (0, 1), "another context measures");

    // Deleted, it is measured again; a stop writes nothing.
    fs::remove_file(files.held_file()).unwrap();
    let plan = plan_of(&options, Mode::Decide);
    let [(wanted, files, candidates)] = plan.open.as_slice() else { panic!("{plan:?}") };
    let mut trial = Scripted::new(&[Some(0.8), Some(0.8), Some(0.8)]);
    trial.stop_at = 1;
    choose(wanted, files, candidates, &mut trial, &mut Vec::new()).unwrap();
    assert!(!files.choice().exists() && !files.held_file().exists());

    // No form of it loads: the choice fails and says which, and writes nothing.
    let mut unloadable = Vec::new();
    let mut trial = Scripted::new(&[None, None, None]);
    let error = choose(wanted, files, candidates, &mut trial, &mut unloadable).map(|_| ());
    assert!(error.unwrap_err().to_string().contains("file is too large"));
    let [left] = unloadable.as_slice() else { panic!("{unloadable:?}") };
    assert_eq!(left.files.held_file(), files.held_file());
    assert!(left.why.starts_with("no form of it loads: "), "{}", left.why);
    assert_eq!(left.blame, Blame::Drafter, "the plan refused it");
    assert!(!files.held_file().exists() && !files.choice().exists());
    // The baseline measured and not loaded again: nothing of the forms is known.
    let mut unloadable = Vec::new();
    let mut trial = Scripted::new(&[Some(0.8), Some(0.7), Some(0.6)]);
    trial.fails_from = 4;
    choose(wanted, files, candidates, &mut trial, &mut unloadable).map(|_| ()).unwrap_err();
    assert!(unloadable.is_empty() && !files.held_file().exists());
    assert!(source.exists(), "the operator's file stays");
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
    let held = plan_of(&options, Mode::Decide).open[0].1.held_file();
    // The devices hold the same room before and after every load.
    let steady = |_: &LoadOptions| Some(vec![(0, 10 << 30)]);

    // Nothing loads, the model without it neither: the trunk does not fit, and nothing is kept.
    let mut trunk_too_large = |_: &LoadOptions| -> Result<Loaded, LoadError> {
        Err(LoadError::Start("out of memory".into()))
    };
    let error =
        load(&options, Mode::Decide, &STOP, &steady, &mut trunk_too_large).map(|_| ()).unwrap_err();
    assert!(error.to_string().contains("out of memory"), "{error}");
    assert!(!held.exists());
    assert_eq!(plan_of(&options, Mode::Decide).open.len(), 1, "measured again");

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
    let loaded = load(&options, Mode::Decide, &STOP, &steady, &mut no_drafter_fits).unwrap();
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
    assert!(without.settled.is_empty() && without.open.is_empty(), "{without:?}");
    let other = plan_of(&shorter, Mode::Decide);
    assert_eq!(other.open.len(), 1, "another context tries it: {other:?}");
    fs::remove_file(&held).unwrap();
    assert_eq!(plan_of(&options, Mode::Decide).open.len(), 1, "deleted, it is tried again");

    // The same while other programs take memory: that says nothing of the drafter, and nothing is
    // kept (#302). Each read of the devices finds a GiB less than the one before.
    let room = std::cell::Cell::new(10u64 << 30);
    let shrinking = |_: &LoadOptions| {
        room.set(room.get() - (1 << 30));
        Some(vec![(0, room.get())])
    };
    let loaded = load(&options, Mode::Decide, &STOP, &shrinking, &mut no_drafter_fits).unwrap();
    assert_eq!(loaded.drafting().left_out.len(), 1, "still said");
    loaded.unload();
    assert!(!held.exists(), "nothing is kept");
    assert_eq!(plan_of(&options, Mode::Decide).open.len(), 1, "the next load tries it");
    // Where the devices' room cannot be read (no NVML, Vulkan) it is kept: the next start tries it
    // again, and the loads before it do not try every form each time.
    let loaded = load(&options, Mode::Decide, &STOP, &|_| None, &mut no_drafter_fits).unwrap();
    loaded.unload();
    assert!(fs::read_to_string(&held).unwrap().starts_with("none\n"), "kept");
    let without = plan_of(&options, Mode::Decide);
    assert!(without.settled.is_empty() && without.open.is_empty(), "{without:?}");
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
    let options = by_path(&root, &trunk(&model), Some(vec![Drafter::File(source.clone())]));
    let plan = plan_of(&options, Mode::Decide);
    let [(wanted, files, candidates)] = plan.open.as_slice() else { panic!("{plan:?}") };
    let why =
        "nothing was decided: measuring a drafter: chat template: Conflicting thinking settings";
    files.keep_held(FILE, why).unwrap();
    let mut trial = Scripted::new(&[Some(0.8), Some(0.8), Some(0.8)]);
    trial.measure_fails = true;
    let (loaded, drafter) = choose(wanted, files, candidates, &mut trial, &mut Vec::new()).unwrap();
    assert_eq!((loaded, drafter), (FILE, Drafter::File(source)));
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
    let files = plan_of(&options, Mode::Decide).open[0].1.clone();
    files.keep_held(Choice::Without, "no form of it loads: out of memory").unwrap();
    let left_out = |plan: &Plan| plan.open.is_empty() && plan.settled.is_empty();
    let kept = plan_of(&options, Mode::Decide);
    assert!(left_out(&kept) && kept.retried.is_empty(), "kept in this process: {kept:?}");

    // The server starts again: the first load tries it, until a load with it has ended.
    RETRIED.lock().unwrap().remove(&files.held_file());
    assert!(left_out(&plan_of(&options, Mode::UseKept)), "the default loader takes it as it is");
    let again = plan_of(&options, Mode::Decide);
    assert_eq!((again.open.len(), again.retried.len()), (1, 1), "{again:?}");
    assert!(!again.retried[0].1, "chosen again, not settled");
    files.mark_retried();
    assert!(left_out(&plan_of(&options, Mode::Decide)), "once per server start");

    // It loads now: what is chosen is kept, and the held verdict goes.
    let [(wanted, files, candidates)] = again.open.as_slice() else { panic!("{again:?}") };
    let mut trial = Scripted::new(&[Some(0.8), Some(0.8), Some(0.8)]);
    choose(wanted, files, candidates, &mut trial, &mut Vec::new()).unwrap();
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
    let loaded = load(&options, Mode::UseKept, &STOP, &|_| None, &mut one).unwrap();
    loaded.unload();
    assert_eq!(asked, [(1, Some(4)), (0, None)]);

    let mut full = |_: &LoadOptions| -> Result<Loaded, LoadError> {
        Err(LoadError::NoRoom("beside the other".into()))
    };
    let error = load(&options, Mode::UseKept, &STOP, &|_| None, &mut full).unwrap_err();
    assert!(matches!(error, LoadError::NoRoom(_)), "{error}");
    let mut broken = |_: &LoadOptions| -> Result<Loaded, LoadError> {
        Err(LoadError::Model("a broken file".into()))
    };
    let error = load(&options, Mode::UseKept, &STOP, &|_| None, &mut broken).unwrap_err();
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
        mtp: Some(Single { source: SOURCE, file }),
        mtp_by_default: true,
        older_mtp: older_mtp.leak(),
        dflash: None,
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
    let in_file = plan.open.iter().any(|(wanted, _, _)| wanted.origin == Origin::InModel);
    assert!(in_file || plan.settled == [Drafter::Mtp], "{plan:?}");
    assert!(
        !plan.settled.iter().any(|d| matches!(d, Drafter::File(p) if p.ends_with("mtp-new.gguf")))
    );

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
    assert!(none.as_ref().is_none_or(|p| p.settled.is_empty() && p.open.is_empty()), "{none:?}");
    let said = older_said(options.named.unwrap(), "the model file's MTP block", true, true);
    let words = "so the model drafts with none by default (--drafters mtp drafts with it). To draft \
                 with the new block, move";
    assert!(said.contains(words), "{said}");
    assert!(!said.contains("  "), "one line of single spaces: {said}");
    // Asked for, it drafts as it is.
    options.drafters = Some(vec![Drafter::Mtp]);
    assert_eq!(older_by_default(&options, &gguf), None);
    let plan = plan_of(&options, Mode::Decide);
    assert!(plan.open.iter().any(|(wanted, _, _)| wanted.origin == Origin::InModel), "{plan:?}");

    // The table's block drafts by default, and is weighed.
    let (_root, mut newer) = by_path_with_a_block("drafters-newer-default", false);
    newer.drafters = None;
    let gguf = Gguf::open(&newer.model).unwrap();
    assert_eq!(older_by_default(&newer, &gguf), None);
    let plan = plan_of(&newer, Mode::Decide);
    assert!(plan.open.iter().any(|(wanted, _, _)| wanted.origin == Origin::InModel), "{plan:?}");
    assert!(plan.weigh.is_some(), "{plan:?}");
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
        assert!(plan.settled.is_empty() && plan.open.is_empty() && plan.weigh.is_none());
        assert_eq!((plan.options.window, &plan.options.draft_vocabulary), (None, &None));
        super::super::outlook::check(&gguf, &with(&plan.options, plan.settled), false)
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
    let w = world("device-official");
    let gguf = super::super::open(&w.options).unwrap();
    let (own, head) = (Some(DraftDevice::Own(1, None)), Some(DraftDevice::Head));
    let dflash = Some(vec![Drafter::Dflash]);
    let both = Some(vec![Drafter::Mtp, Drafter::Dflash]);
    // No device is opened here; pin CUDA so a host without a CUDA driver does not default to Vulkan,
    // where an official DFlash drafter is refused.
    for (drafters, device) in [(&dflash, own), (&dflash, head), (&both, head)] {
        let options = LoadOptions {
            drafters: drafters.clone(),
            draft_device: device,
            backend: Some(Backend::Cuda),
            ..w.options.clone()
        };
        check(&gguf, &options).unwrap_or_else(|e| panic!("{drafters:?} {device:?}: {e}"));
    }
    for (drafters, device, says) in [
        (&None, own, "the MTP block on a device of its own is not built yet"),
        (&both, own, "the MTP block on a device of its own is not built yet"),
        (&None, head, "--draft-device without a DFlash drafter does nothing"),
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
        Ok((Backend::Cuda, _)) => {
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
fn with_a_dflash_file(name: &str) -> (PathBuf, LoadOptions, Wanted, Files) {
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
    (root, options, wanted, files)
}

/// Decode speeds of six answers around `decode` tokens a second.
fn speed(decode: f64) -> acceptance::Speed {
    acceptance::Speed {
        decode: (0..6).map(|at| (at, decode * (1.0 + 0.01 * at as f64))).collect(),
        prompt: vec![1000.0, 1010.0, 990.0],
        short: Vec::new(),
    }
}

/// The first load measures the drafter beside the head, on the free device and beside again,
/// keeps the verdict for its setup, and returns the model as it was faster; a load there that
/// fails keeps `beside` and loads the model beside; one that finds no room beside another
/// model keeps nothing; a device that lost room after the measurement loads it beside.
#[test]
fn the_first_load_measures_the_drafter_on_a_free_device_and_keeps_the_verdict() {
    let (_root, options, _, files) = with_a_dflash_file("drafters-away-weigh");
    let setup = setup(&options);
    let own = Some(DraftDevice::Own(1, None));
    let host = |options: &LoadOptions| super::super::host::load(options, Instant::now());
    // Each load of the measurement: the drafter's device it was asked, and whether it failed.
    let run = |speeds: &[f64], fails: &dyn Fn(usize, &LoadOptions) -> Option<LoadError>| {
        let mut asked = Vec::new();
        let mut one = |o: &LoadOptions| {
            asked.push(o.draft_device);
            fails(asked.len(), o).map_or_else(|| host(o), Err)
        };
        let mut speeds = speeds.iter();
        let mut measure = |loaded: Loaded, _: &mut Option<Asked>, time: Duration| {
            assert!(time <= away::LATER);
            let found = match speeds.next() {
                Some(0.0) => Within::TooSlow("it did not end in its time".to_owned()),
                Some(rate) => Within::Speed(speed(*rate)),
                None => Within::Stopped,
            };
            Ok::<_, LoadError>((loaded, found))
        };
        let first = host(&options).unwrap();
        let place = away::Place {
            device: (Backend::Cuda, 1),
            files: &files,
            setup: &setup,
            load: Duration::ZERO,
        };
        let loaded = away::weigh_by(first, &options, &place, &Instant::now, &mut measure, &mut one);
        (loaded.map(|loaded| drop(loaded.unload())), asked)
    };
    let never = |_: usize, _: &LoadOptions| None;
    let verdict = || away::kept(&files, &setup, Backend::Cuda);

    // Faster there than both measurements beside: kept, and the model loaded there.
    let (loaded, asked) = run(&[27.0, 36.0, 27.0], &never);
    assert!(loaded.is_ok());
    assert_eq!(asked, [own, None, own]);
    assert_eq!(verdict(), Some(Some(1)));
    // Not faster than the first: beside, kept, without another measurement.
    let (loaded, asked) = run(&[36.0, 27.0], &never);
    assert!(loaded.is_ok());
    assert_eq!(asked, [own, None]);
    assert_eq!(verdict(), Some(None));
    let text = || fs::read_to_string(files.by_setup(&setup, "device")).unwrap();
    assert!(text().contains("not surely faster there than beside the head"), "{}", text());
    // Not faster than the second: beside, kept, and the third load is the model's.
    let (loaded, asked) = run(&[27.0, 36.0, 36.0], &never);
    assert!(loaded.is_ok());
    assert_eq!(asked, [own, None]);
    assert_eq!(verdict(), Some(None));
    // Too slow for the time it has (0.0): given up where that shows, beside, kept, and the model
    // comes back loaded beside.
    let loads = [
        (vec![0.0], vec![], "beside the head it did not end"),
        (vec![27.0, 0.0], vec![own, None], "with the drafter on CUDA1 it did not end"),
        (vec![27.0, 36.0, 0.0], vec![own, None], "beside the head again it did not end"),
    ];
    for (speeds, loads, says) in loads {
        fs::remove_file(files.by_setup(&setup, "device")).unwrap();
        let (loaded, asked) = run(&speeds, &never);
        assert!(loaded.is_ok());
        assert_eq!(asked, loads, "{speeds:?}");
        assert_eq!(verdict(), Some(None), "{speeds:?}");
        assert!(text().contains("given up after") && text().contains(says), "{}", text());
    }
    // A stop keeps nothing.
    fs::remove_file(files.by_setup(&setup, "device")).unwrap();
    let (loaded, asked) = run(&[27.0], &never);
    assert!(loaded.is_ok());
    assert_eq!((asked, verdict()), (vec![own], None));
    // The load there fails: beside, kept, the model loaded beside.
    let broken = |_: usize, o: &LoadOptions| {
        o.draft_device.map(|_| LoadError::Model("the drafter's device: out of memory".into()))
    };
    let (loaded, asked) = run(&[27.0, 36.0, 27.0], &broken);
    assert!(loaded.is_ok());
    assert_eq!(asked, [own, None]);
    let text = text();
    assert!(text.starts_with("beside\n") && text.contains("out of memory"), "{text}");
    // No room beside another model: passed on, nothing kept, the server makes room.
    fs::remove_file(files.by_setup(&setup, "device")).unwrap();
    let full = |_: usize, o: &LoadOptions| {
        o.draft_device.map(|_| LoadError::NoRoom("beside the other".into()))
    };
    let (loaded, asked) = run(&[27.0, 36.0, 27.0], &full);
    assert!(matches!(loaded, Err(LoadError::NoRoom(_))), "{loaded:?}");
    assert_eq!((asked, verdict()), (vec![own], None));
    // The device lost room after it was measured: the last load has the drafter beside.
    let later = |at: usize, _: &LoadOptions| {
        (at == 3).then(|| LoadError::Model("the drafter's device: out of memory".into()))
    };
    let (loaded, asked) = run(&[27.0, 36.0, 27.0], &later);
    assert!(loaded.is_ok());
    assert_eq!(asked, [own, None, own, None]);
    assert_eq!(verdict(), Some(Some(1)), "the next load tries the verdict again");
}

/// The measurement sets the time of its two loads aside: a model that loads slowly gets shorter
/// measurements and still a verdict. Where a load leaves a measurement no time, it is not begun,
/// and the verdict names the load.
#[test]
fn the_measurement_of_the_drafters_device_counts_its_loads() {
    let (_root, options, _, files) = with_a_dflash_file("drafters-away-time");
    let setup = setup(&options);
    let secs = Duration::from_secs;
    let begun = Instant::now();
    // The load before took `before` and each later one the next of `loads`. The drafter is faster
    // on its device; each measurement needs `needs`, or as much as it has where that is less.
    let run = |before: u64, loads: &[u64], needs: u64| {
        let clock = Cell::new(Duration::ZERO);
        let (mut loads, mut times) = (loads.iter(), Vec::new());
        let mut one = |o: &LoadOptions| {
            clock.set(clock.get() + secs(*loads.next().expect("no more loads than these")));
            super::super::host::load(o, Instant::now())
        };
        let mut rates = [27.0, 36.0, 27.0].into_iter();
        let mut measure = |loaded: Loaded, set: &mut Option<Asked>, time: Duration| {
            times.push(time.as_secs());
            let took = time.min(secs(needs));
            clock.set(clock.get() + took);
            set.get_or_insert(Asked::whole(took));
            Ok::<_, LoadError>((loaded, Within::Speed(speed(rates.next().unwrap()))))
        };
        let first = super::super::host::load(&options, Instant::now()).unwrap();
        let place = away::Place {
            device: (Backend::Cuda, 1),
            files: &files,
            setup: &setup,
            load: secs(before),
        };
        let now = || begun + clock.get();
        let loaded = away::weigh_by(first, &options, &place, &now, &mut measure, &mut one).unwrap();
        loaded.unload();
        let text = fs::read_to_string(files.by_setup(&setup, "device")).unwrap();
        (times, away::kept(&files, &setup, Backend::Cuda).unwrap(), text)
    };

    // Fast loads: a minute, and more for the others.
    let (times, verdict, text) = run(20, &[20, 20, 20], 60);
    assert_eq!((times, verdict), (vec![60, 90, 90], Some(1)), "{text}");
    // Loads of 70 s: shorter measurements, and the same verdict (a minute for the first left the
    // third 30 s for as much).
    let (times, verdict, text) = run(70, &[70, 70, 70], 60);
    assert_eq!((times, verdict), (vec![40, 60, 60], Some(1)), "{text}");
    // The load before read the files from the drive, those after it found them in RAM.
    let (times, verdict, text) = run(200, &[30, 30, 30], 60);
    assert_eq!((times, verdict), (vec![15, 90, 90], Some(1)), "{text}");
    // The load there takes far longer than the one before: not measured there.
    let (times, verdict, text) = run(20, &[200, 20], 60);
    assert_eq!((times, verdict), (vec![60], None), "{text}");
    assert!(text.contains("with the drafter on CUDA1 it was not measured: its load took 200 s"));
    // The load beside again does.
    let (times, verdict, text) = run(20, &[20, 150], 60);
    assert_eq!((times, verdict), (vec![60, 90], None), "{text}");
    assert!(text.contains("beside the head again it was not measured: its load took 150 s"));
    // No load ends within the limit: nothing is measured, nothing loaded again.
    let (times, verdict, text) = run(290, &[], 60);
    assert_eq!((times, verdict), (vec![], None), "{text}");
    assert!(text.contains("it loads in 290 s, and all of it may take 300 s"), "{text}");
}

/// A verdict kept for a setup decides the load's drafter device: the device it names, where it
/// is the free one, goes into the plan's options; `beside` leaves them as they are; a verdict
/// for another device, or none, is measured at a load that decides, and not at one that takes
/// what is kept. The verdicts of the two backends are kept apart.
#[test]
fn a_kept_verdict_is_the_drafters_device_and_another_free_device_is_measured() {
    let (_root, options, wanted, files) = with_a_dflash_file("drafters-away-kept");
    let gguf = Gguf::open(&options.model).unwrap();
    let setup = setup(&options);
    let decided_on = |backend: Backend, ordinal: u32, mode: Mode| {
        let mut plan = Plan {
            options: options.clone(),
            settled: Vec::new(),
            open: Vec::new(),
            weigh: None,
            weigh_device: None,
            retried: Vec::new(),
            left_out: Vec::new(),
            as_is: false,
        };
        device_of_dflash(&options, &gguf, &wanted, (backend, ordinal), mode, &mut plan);
        let weighed = plan.weigh_device.map(|(_, setup, (on, device))| {
            assert_eq!(on, backend, "the device is measured on the load's backend");
            (setup, device)
        });
        (plan.options.draft_device, weighed)
    };
    let decided = |ordinal: u32, mode: Mode| decided_on(Backend::Cuda, ordinal, mode);
    assert_eq!(decided(1, Mode::Decide), (None, Some((setup.clone(), 1))), "nothing kept");
    assert_eq!(decided(1, Mode::UseKept), (None, None));
    away::keep(&files, &setup, Backend::Cuda, Some(1), "faster there");
    assert_eq!(decided(1, Mode::Decide), (Some(DraftDevice::Own(1, None)), None));
    assert_eq!(decided(1, Mode::UseKept), (Some(DraftDevice::Own(1, None)), None));
    assert_eq!(decided(2, Mode::Decide), (None, Some((setup.clone(), 2))), "another device");
    // A verdict on CUDA says nothing of the Vulkan device of the same number, which is measured
    // and kept for itself.
    let vulkan = (None, Some((setup.clone(), 1)));
    assert_eq!(decided_on(Backend::Vulkan, 1, Mode::Decide), vulkan, "nothing kept on Vulkan");
    away::keep(&files, &setup, Backend::Vulkan, Some(1), "faster there");
    let there = (Some(DraftDevice::Own(1, None)), None);
    assert_eq!(decided_on(Backend::Vulkan, 1, Mode::UseKept), there);
    away::keep(&files, &setup, Backend::Cuda, None, "not faster there");
    assert_eq!(decided(1, Mode::Decide), (None, None));
    assert_eq!(decided_on(Backend::Vulkan, 1, Mode::Decide), there, "kept apart");
    // Another setup is measured for itself.
    let other = LoadOptions { parallel: Some(2), ..options.clone() };
    assert_ne!(setup, super::setup(&other));
}

/// A load with the DFlash drafter on a device of its own that fails is loaded with the drafter
/// beside the head; one that fails there too is loaded without a drafter and without the
/// option. A drafter left out for its setup takes the option with it: the model is served.
#[test]
fn a_drafter_that_fails_on_its_own_device_is_loaded_beside_the_head_then_left_out() {
    let (_root, mut options, _, files) = with_a_dflash_file("drafters-away-fallback");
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
        let loaded = load(&options, Mode::UseKept, &STOP, &|_| None, &mut one).unwrap();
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
    files.keep_held(Choice::Without, "no form of it loads: out of memory").unwrap();
    let plan = plan_of(&options, Mode::UseKept);
    assert!(plan.settled.is_empty() && plan.open.is_empty(), "{plan:?}");
    assert_eq!(plan.options.draft_device, None);
    assert_eq!(run(&|_| false), [(0, None)]);
}

#[test]
fn a_dspark_file_of_deepseek41_goes_to_the_load_as_it_is_and_is_not_a_dflash2_drafter() {
    let root = scratch("deepseek41-dspark");
    let model_path = root.join("deepseek41.gguf");
    ares_gguf::GgufBuilder::new()
        .str("general.architecture", ares_model::deepseek41::config::ARCHITECTURE)
        .write(&model_path)
        .unwrap();
    let drafter_path = root.join("dspark.gguf");
    ares_gguf::GgufBuilder::new()
        .str("general.architecture", ares_model::dflash::ARCHITECTURE)
        .u32("dflash.hyper_connection.count", 4)
        .write(&drafter_path)
        .unwrap();
    let options = LoadOptions {
        drafters: Some(vec![Drafter::File(drafter_path.clone())]),
        ..LoadOptions::new(model_path.clone())
    };
    let model = Gguf::open(&model_path).unwrap();
    let (found, others) = wanted(&options, &model).unwrap();
    assert!(found.is_empty(), "a DSpark file must not be requantized or measured");
    assert_eq!(others, vec![Drafter::File(drafter_path.clone())]);
    let drafter = Gguf::open(&drafter_path).unwrap();
    assert!(ares_model::drafters::Full::of(&drafter).is_none());
    assert!(ares_model::dspark::is_dspark(&drafter));

    let wrong = root.join("other.gguf");
    ares_gguf::GgufBuilder::new().str("general.architecture", "other").write(&wrong).unwrap();
    let bad =
        LoadOptions { drafters: Some(vec![Drafter::File(wrong)]), ..LoadOptions::new(model_path) };
    let error = wanted(&bad, &model).unwrap_err().to_string();
    assert!(error.contains("not a DSpark drafter"), "{error}");
}
