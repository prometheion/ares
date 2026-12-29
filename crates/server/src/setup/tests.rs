//! The dialogue scripted: lines typed, a machine of facts, and steps that record what they were asked.

use std::path::{Path, PathBuf};

use ares_hub::table;

use super::*;
use crate::load::DeviceFacts;
use crate::plan::Backend;
use crate::recommend::DriveFacts;

/// A scripted terminal: the lines to type, and all that was written.
struct Script {
    lines: std::collections::VecDeque<String>,
    out: String,
}

impl Script {
    fn new(lines: &[&str]) -> Self {
        Self { lines: lines.iter().map(|line| line.to_string()).collect(), out: String::new() }
    }
}

impl Terminal for Script {
    fn line(&mut self) -> Option<String> {
        let line = self.lines.pop_front()?;
        self.out += &format!("{line}\n");
        Some(line)
    }

    fn write(&mut self, text: &str) {
        self.out += text;
    }
}

/// Two 12 GiB cards that reach each other, 31 GiB of RAM.
fn machine() -> Machine {
    let card = |ordinal| DeviceFacts {
        ordinal,
        room: 23 << 29,
        multiprocessors: 40,
        bandwidth: 1.5e12,
        rate_measured: false,
        total: 12 << 30,
        others: None,
        largest_buffer: u64::MAX,
    };
    Machine {
        backend: Backend::Cuda,
        devices: vec![card(0), card(1)],
        peers: true,
        refused: None,
        ram: Some(31 << 30),
        drive: DriveFacts::default(),
    }
}

/// Steps over a machine of facts, in a directory of the test.
struct Fake {
    here: PathBuf,
    machine: Machine,
    here_quants: Vec<&'static str>,
    begun: Vec<(&'static str, u64)>,
    /// A model none of whose quants runs here, whatever the machine.
    runs_not: Option<&'static str>,
    fetch: Result<(), String>,
    load: Result<Vec<String>, String>,
    fetched: Vec<ModelOptions>,
    loaded: Vec<ModelOptions>,
}

impl Fake {
    fn new(name: &str) -> Self {
        let here = std::env::temp_dir().join(format!("ares-setup-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&here);
        std::fs::create_dir_all(&here).unwrap();
        Self {
            here,
            machine: machine(),
            here_quants: Vec::new(),
            begun: Vec::new(),
            runs_not: None,
            fetch: Ok(()),
            load: Ok(vec!["mtp: q4 kept (Q4: 1.13 drafts of three are right)".to_owned()]),
            fetched: Vec::new(),
            loaded: Vec::new(),
        }
    }

    fn dir(&self) -> PathBuf {
        self.here.join("models")
    }
}

impl Drop for Fake {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.here);
    }
}

impl Steps for Fake {
    fn survey(&mut self, options: &LoadOptions) -> Survey {
        let models = table::models()
            .iter()
            .map(|named| {
                let mut options = options.clone();
                options.named = Some(named);
                let first = named.name == "qwen3.8-27b";
                let mut recommendation = recommend(named, &self.machine, &options);
                if self.runs_not == Some(named.name) {
                    recommendation.quant = None;
                    recommendation.why = "the test runs none of it".into();
                    for view in &mut recommendation.quants {
                        view.refused = Some("the test runs none of it".into());
                    }
                }
                Offer {
                    named,
                    recommendation,
                    here: if first { self.here_quants.clone() } else { Vec::new() },
                    begun: if first { self.begun.clone() } else { Vec::new() },
                }
            })
            .collect();
        Survey {
            machine: vec!["  0  a card".into(), "  1  another".into()],
            refused: self.machine.refused.clone(),
            dir: self.dir(),
            free: Some(200 << 30),
            models,
        }
    }

    fn fetch(&mut self, model: &ModelOptions, say: &mut dyn FnMut(&str)) -> Result<(), String> {
        self.fetched.push(model.clone());
        say("  fetched\n");
        self.fetch.clone()
    }

    fn load(&mut self, model: &ModelOptions) -> Result<Vec<String>, String> {
        self.loaded.push(model.clone());
        self.load.clone()
    }

    fn here(&self) -> PathBuf {
        self.here.clone()
    }

    fn today(&self) -> String {
        "2026-12-02".into()
    }
}

fn options() -> Options {
    Options { log: Some(PathBuf::from("ares-setup.log")), ..Options::default() }
}

/// The preset as a server reads it.
fn read(path: &Path) -> Presets {
    let text = std::fs::read_to_string(path).unwrap();
    Presets::parse(&text, path, &[], &|_: &Path| false).unwrap()
}

#[test]
fn enter_alone_fetches_the_recommended_quant_loads_it_once_and_writes_a_preset() {
    let mut steps = Fake::new("enter");
    let mut terminal = Script::new(&["", "", "", ""]);
    let path = run(&options(), &mut terminal, &mut steps).unwrap();
    let out = terminal.out;
    assert_eq!(path, steps.here.join("ares.ini"));
    assert!(out.contains("Which model?\n  1  Qwen3.8 27B "), "{out}");
    assert!(out.contains("recommended here: UD-"), "{out}");
    assert!(out.contains("<- recommended"), "{out}");
    assert!(out.contains("Nothing else is sent or fetched"), "{out}");
    assert!(out.contains("  drafter mtp: q4 kept"), "{out}");
    assert!(out.contains(&format!("ares --models-preset {}\n", path.display())), "{out}");

    // What was fetched and loaded is what the preset serves.
    let presets = read(&path);
    let [preset] = presets.models.as_slice() else { panic!("{presets:?}") };
    assert_eq!(preset.id, "qwen3.8-27b");
    assert!(preset.load_on_startup);
    let load = &preset.options.load;
    let recommended = load.quant.clone().unwrap();
    assert!(recommended.starts_with("UD-"), "{recommended}");
    assert_eq!(load.models_dir.as_deref(), Some(steps.dir().as_path()));
    // The 27B drafts with its block by default: the preset leaves the drafters to the load.
    assert_eq!(load.drafters, None);
    assert_eq!(steps.fetched.len(), 1);
    assert_eq!(steps.fetched[0].load.quant.as_deref(), Some(recommended.as_str()));
    assert_eq!(steps.loaded[0].load, steps.fetched[0].load);
    let text = std::fs::read_to_string(&path).unwrap();
    assert!(text.starts_with("# written by ares setup, ares "), "{text}");
    assert!(text.contains(", 2026-12-02\n[*]\n"), "{text}");
    assert!(!text.contains("drafters"), "{text}");
}

#[test]
fn numbers_choose_and_a_wrong_answer_is_asked_again() {
    let mut steps = Fake::new("numbers");
    let flash = table::named("qwen3.8-flash-next").unwrap();
    // The second model, after two answers that are none; its first quant that runs here.
    let views = {
        let mut options = LoadOptions::new("");
        options.named = Some(flash);
        recommend(flash, &steps.machine, &options).quants
    };
    let first = views.iter().position(|view| view.fits && view.refused.is_none()).unwrap();
    let refused = views.iter().position(|view| view.refused.is_some());
    let mut lines = vec!["9".to_owned(), "two".to_owned(), "2".to_owned()];
    lines.extend(refused.map(|at| (at + 1).to_string()));
    lines.extend([(first + 1).to_string(), "x".into(), "y".into(), "mine.ini".into()]);
    let lines: Vec<&str> = lines.iter().map(String::as_str).collect();
    let mut terminal = Script::new(&lines);
    let path = run(&options(), &mut terminal, &mut steps).unwrap();
    let out = terminal.out;
    assert_eq!(out.matches("Answer with a number from 1 to 5.").count(), 2, "{out}");
    if let Some(at) = refused {
        assert!(out.contains(&format!("Ares does not load {}", views[at].quant)), "{out}");
    }
    assert!(out.contains("Answer y or n."), "{out}");
    assert!(out.contains("a mixture of experts in VRAM, RAM and on the drive"), "{out}");
    assert_eq!(path, steps.here.join("mine.ini"));
    let presets = read(&path);
    assert_eq!(presets.models[0].options.load.quant.as_deref(), Some(views[first].quant));
    assert_eq!(presets.models[0].id, "qwen3.8-flash-next");
    // Flash-Next drafts with its block by default: no `drafters` key, so that its first load
    // weighs the block for the setup as a load by name does.
    assert_eq!(presets.models[0].options.load.drafters, None);
    assert_eq!(steps.loaded[0].load.drafters, None);
    assert!(!std::fs::read_to_string(&path).unwrap().contains("drafters"));
}

/// Qwen4 35B-A3B drafts with its block by default since its quants are unsloth's of 2026-12-07
/// (`Named::mtp_by_default`): its preset has no `drafters` key, so that its first load measures the
/// block for the setup as a load by name does, and the load chooses the drafter.
#[test]
fn the_35b_gets_a_preset_that_drafts_by_default() {
    let mut steps = Fake::new("qwen4-drafts");
    let qwen4 = table::named("qwen4-35b-a3b").unwrap();
    assert!(qwen4.mtp_by_default);
    let views = {
        let mut options = LoadOptions::new("");
        options.named = Some(qwen4);
        recommend(qwen4, &steps.machine, &options).quants
    };
    let first = views.iter().position(|view| view.fits && view.refused.is_none()).unwrap();
    let quant = (first + 1).to_string();
    let mut terminal = Script::new(&["3", &quant, "y", "q4.ini"]);
    let path = run(&options(), &mut terminal, &mut steps).unwrap();
    let out = terminal.out;
    assert!(out.contains("Loading it once to choose what drafts"), "{out}");
    assert!(out.contains("measures its drafters, for at most 8 minutes"), "{out}");
    assert!(!out.contains("no drafter"), "{out}");
    let presets = read(&path);
    assert_eq!(presets.models[0].id, "qwen4-35b-a3b");
    assert_eq!(presets.models[0].options.load.drafters, None);
    assert_eq!(steps.loaded[0].load.drafters, None);
    assert!(!std::fs::read_to_string(&path).unwrap().contains("drafters"));
}

/// Muse Glimmer has no MTP block and drafts with its DFlash drafter by default: its preset leaves
/// that to the load too, which says what it chose.
#[test]
fn muse_glimmer_gets_a_preset_that_drafts_by_default() {
    let mut steps = Fake::new("muse-drafts");
    let kept = "dflash: what drafts on this machine (dflash 80.0 tok/s; none 40.0 tok/s)";
    steps.load = Ok(vec![kept.to_owned()]);
    let mut terminal = Script::new(&["4", "", "y", "muse.ini"]);
    let path = run(&options(), &mut terminal, &mut steps).unwrap();
    let out = terminal.out;
    assert!(out.contains("Loading it once to choose what drafts"), "{out}");
    assert!(out.contains(&format!("  drafter {kept}")), "{out}");
    let presets = read(&path);
    assert_eq!(presets.models[0].id, "muse-glimmer");
    assert_eq!(presets.models[0].options.load.drafters, None);
    assert!(!std::fs::read_to_string(&path).unwrap().contains("drafters"));
}

/// Mistral 5 Nano has an MTP block that no pipeline runs yet: the plan and the line after the
/// load say the same thing, and not that Ares knows none of the model's drafters.
#[test]
fn mistral_5_nano_says_the_same_thing_about_its_drafter_before_and_after_the_load() {
    let mut steps = Fake::new("nano-no-drafter");
    let named = table::named("mistral-5-nano").unwrap();
    assert!(!named.drafts_by_default() && named.mtp.is_none());
    let views = {
        let mut options = LoadOptions::new("");
        options.named = Some(named);
        recommend(named, &steps.machine, &options).quants
    };
    let first = views.iter().position(|view| view.fits && view.refused.is_none()).unwrap();
    let quant = (first + 1).to_string();
    let mut terminal = Script::new(&["5", &quant, "y", "nano.ini"]);
    let path = run(&options(), &mut terminal, &mut steps).unwrap();
    let out = terminal.out;
    let why = "Ares does not run the MTP block of a nemochonk model yet";
    assert!(out.contains(&format!("  no drafter: {why}\n")), "{out}");
    assert!(out.contains(&format!("  no drafter ({why})\n")), "{out}");
    assert!(!out.contains("Ares knows none of this model"), "{out}");
    assert_eq!(read(&path).models[0].id, "mistral-5-nano");
    assert_eq!(steps.loaded[0].load.quant.as_deref(), Some(views[first].quant));
}

#[test]
fn the_end_of_the_input_or_a_no_writes_nothing() {
    for (lines, ended, fetched) in [
        (&[][..], Ended::Input, 0),
        (&["", ""][..], Ended::Input, 0),
        (&["", "", "n"][..], Ended::Declined, 0),
        (&["", "", ""][..], Ended::Input, 1),
    ] {
        let mut steps = Fake::new("ended");
        let mut terminal = Script::new(lines);
        assert_eq!(run(&options(), &mut terminal, &mut steps), Err(ended.clone()), "{lines:?}");
        assert_eq!(steps.fetched.len(), fetched);
        assert!(!steps.here.join("ares.ini").exists());
        let said = if ended == Ended::Input { "no preset was written" } else { "Nothing was" };
        assert!(terminal.out.contains(said), "{}", terminal.out);
    }
}

#[test]
fn a_download_or_a_load_that_fails_writes_no_preset_and_says_where_things_are() {
    let mut steps = Fake::new("fetch-fails");
    steps.fetch = Err("no network".into());
    let mut terminal = Script::new(&["", "", "", ""]);
    assert_eq!(run(&options(), &mut terminal, &mut steps), Err(Ended::Failed));
    assert!(terminal.out.contains("The download did not end: no network\nWhat came of it is kept"));
    assert!(steps.loaded.is_empty());

    let mut steps = Fake::new("load-fails");
    steps.load = Err("too large".into());
    let mut terminal = Script::new(&["", "", "", ""]);
    assert_eq!(run(&options(), &mut terminal, &mut steps), Err(Ended::Failed));
    let out = terminal.out;
    assert!(out.contains("The load failed: too large\nThe files stay in"), "{out}");
    assert!(out.contains("the log (ares-setup.log) says more"), "{out}");
    assert_eq!(std::fs::read_dir(&steps.here).unwrap().count(), 0, "nothing is written");
}

#[test]
fn a_file_that_is_there_is_never_changed() {
    let mut steps = Fake::new("there");
    std::fs::write(steps.here.join("ares.ini"), "mine\n").unwrap();
    std::fs::write(steps.here.join("other.ini"), "mine too\n").unwrap();
    std::fs::create_dir(steps.here.join("my presets")).unwrap();
    let mut terminal = Script::new(&["", "", "", "other.ini", "my presets/a b.ini"]);
    let path = run(&options(), &mut terminal, &mut steps).unwrap();
    let out = terminal.out;
    assert!(out.contains("Write the preset to [ares-2.ini]: "), "{out}");
    assert!(out.contains("other.ini is there, and ares setup never changes a file"), "{out}");
    assert_eq!(std::fs::read_to_string(steps.here.join("ares.ini")).unwrap(), "mine\n");
    assert_eq!(std::fs::read_to_string(steps.here.join("other.ini")).unwrap(), "mine too\n");
    assert_eq!(path, steps.here.join("my presets/a b.ini"));
    read(&path);
    // A path with spaces is quoted in the command, which a shell takes as it is.
    assert!(out.contains(&format!("--models-preset '{}'", path.display())), "{out}");
    let names: Vec<String> = std::fs::read_dir(steps.here.join("my presets"))
        .unwrap()
        .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    assert_eq!(names, ["a b.ini"], "no temporary file is left");
}

#[test]
fn a_download_that_was_begun_is_offered_first_and_goes_on() {
    let mut steps = Fake::new("begun");
    steps.begun = vec![("UD-IQ2_XS", 3 << 30)];
    steps.here_quants = vec!["UD-Q4_K_XL"];
    let mut terminal = Script::new(&["", "", ""]);
    let path = run(&options(), &mut terminal, &mut steps).unwrap();
    let out = terminal.out;
    assert!(out.contains("  1  go on with Qwen3.8 27B UD-IQ2_XS: 3.00 GiB of "), "{out}");
    assert!(out.contains("  2  Qwen3.8 27B "), "{out}");
    assert!(out.contains("(3.00 GiB of it are there; the download goes on from them)"), "{out}");
    assert!(!out.contains("Which quant"), "{out}");
    assert_eq!(read(&path).models[0].options.load.quant.as_deref(), Some("UD-IQ2_XS"));

    // A quant that is there says so in place of its size, and nothing of it is fetched.
    let mut steps = Fake::new("here");
    steps.here_quants = vec!["UD-Q4_K_XL"];
    let at =
        table::named("qwen3.8-27b").unwrap().quants.iter().position(|q| q.name == "UD-Q4_K_XL");
    let answer = (at.unwrap() + 1).to_string();
    let mut terminal = Script::new(&["", &answer, "", ""]);
    run(&options(), &mut terminal, &mut steps).unwrap();
    let out = terminal.out;
    assert!(out.contains("UD-Q4_K_XL        here   "), "{out}");
    assert!(out.contains("Qwen3.8 27B UD-Q4_K_XL is there: nothing of it is fetched."), "{out}");
}

#[test]
fn the_facts_given_go_into_the_preset_and_the_vram_into_the_command() {
    let mut steps = Fake::new("given");
    let given = vec![
        ("--ram", "8G".to_owned()),
        ("--devices", "1".to_owned()),
        ("--models-dir", "/elsewhere".to_owned()),
    ];
    let options = Options { given, vram: Some("10G".into()), log: None };
    let mut terminal = Script::new(&["", "", "", ""]);
    let path = run(&options, &mut terminal, &mut steps).unwrap();
    assert!(terminal.out.contains(" --vram 10G\n"), "{}", terminal.out);
    let presets = read(&path);
    let load = &presets.models[0].options.load;
    assert_eq!(load.devices, Some(vec![1]));
    // The most RAM of the server, as setup was told it.
    assert_eq!(presets.ram, Some(8 << 30));
    // The survey's directory is the one of the options.
    let text = std::fs::read_to_string(&path).unwrap();
    assert!(text.contains("[*]\nmodels-dir = ") && text.contains("ram = 8G\n"), "{text}");
    assert_eq!(steps.fetched[0].load.devices, Some(vec![1]));
}

#[test]
fn a_machine_that_runs_no_model_is_told_so() {
    let mut steps = Fake::new("none");
    steps.machine.devices.clear();
    steps.machine.refused = Some("no device of CUDA or Vulkan".into());
    let mut terminal = Script::new(&[""]);
    assert_eq!(run(&options(), &mut terminal, &mut steps), Err(Ended::Machine));
    assert!(terminal.out.contains("Ares runs no model here: no device of CUDA or Vulkan"));
}

/// Whether a quant of `name` runs on `machine`, by the plan.
fn runs_on(machine: &Machine, name: &str) -> bool {
    let named = table::named(name).unwrap();
    let mut options = LoadOptions::new("");
    options.named = Some(named);
    recommend(named, machine, &options)
        .quants
        .iter()
        .any(|view| view.fits && view.refused.is_none())
}

#[test]
fn enter_takes_the_first_model_that_runs_here() {
    // A machine where the first model runs in no quant, and the second does. With the table and
    // the plan of today no machine is so (the 27B fits wherever Flash-Next does), so the survey
    // says it.
    let mut steps = Fake::new("first-that-runs");
    steps.runs_not = Some("qwen3.8-27b");
    assert!(runs_on(&steps.machine, "qwen3.8-flash-next"));
    let mut terminal = Script::new(&["", "", "", ""]);
    let path = run(&options(), &mut terminal, &mut steps).unwrap();
    let out = terminal.out;
    assert!(out.contains("does not run here: the test runs none of it"), "{out}");
    assert!(out.contains("Model [2]: "), "{out}");
    assert!(!out.contains("Choose another"), "{out}");
    assert_eq!(read(&path).models[0].id, "qwen3.8-flash-next");
}

#[test]
fn a_begun_download_that_does_not_run_here_is_not_taken() {
    let mut steps = Fake::new("begun-too-large");
    steps.begun = vec![("UD-Q8_K_XL", 3 << 30)];
    let views = {
        let named = table::named("qwen3.8-27b").unwrap();
        let mut options = LoadOptions::new("");
        options.named = Some(named);
        recommend(named, &steps.machine, &options).quants
    };
    let q8 = views.iter().find(|view| view.quant == "UD-Q8_K_XL").unwrap();
    assert!(!q8.fits || q8.refused.is_some(), "the test needs a quant that does not fit");
    // "1" is refused and asked again; Enter then takes the model, and its recommended quant.
    let mut terminal = Script::new(&["1", "", "", "", ""]);
    let path = run(&options(), &mut terminal, &mut steps).unwrap();
    let out = terminal.out;
    assert!(out.contains("  1  go on with Qwen3.8 27B UD-Q8_K_XL: "), "{out}");
    assert!(out.contains("     but it does not run here: "), "{out}");
    assert!(out.contains("Model [2]: 1\n"), "{out}");
    assert_eq!(out.matches("Choose another.").count(), 1, "{out}");
    let quant = read(&path).models[0].options.load.quant.clone().unwrap();
    assert_ne!(quant, "UD-Q8_K_XL");
    assert_eq!(steps.fetched[0].load.quant.as_deref(), Some(quant.as_str()));
}
