//! Fetching what a load needs: the one place of the server that uses the network, reached only
//! through a [`DeviceLoader`](super::DeviceLoader) that was handed a [`Hub`]. For a model by name it
//! decides the quant where none is named; it says what it fetches, from where, how large and to what
//! place, and returns when the files are there and checked. The drafters a load asks for by their
//! kind follow (`super::drafters`). No device is opened for it.

use std::path::Path;
use std::sync::atomic::AtomicBool;
use std::time::{Duration, Instant};

use ares_core::units::Bytes;
use ares_gguf::Gguf;
use ares_hub::{Dir, FetchError, File, Hub, Kept, Named, Progress, Quant, Source, TableChoice};

use super::{LoadError, drafters, refuse};
use crate::names;
use crate::plan::LoadOptions;
use crate::progress::doing;
use crate::recommend::{self, Machine};
use crate::say;

/// How often the log says how far a download is.
const EVERY: Duration = Duration::from_secs(10);

/// Fetches what the load of `options` needs and the disk does not have: the files of a model by name,
/// and the drafters it may draft with (`patient` as for `drafters::fetch`). `survey` says what the
/// machine is.
pub(super) fn fetch(
    hub: &Hub,
    options: &LoadOptions,
    survey: &dyn Fn(&LoadOptions, &Path) -> Machine,
    patient: bool,
    stop: &AtomicBool,
) -> Result<(), LoadError> {
    // What the options say of the projector is checked before the model's first byte.
    names::named_mmproj(options)?;
    if names::model_missing(options).is_some() {
        model(hub, options, survey, stop)?;
    }
    projector(hub, options, stop)?;
    drafters::fetch(hub, &names::resolve(options)?, patient, stop)
}

/// Fetches the image projector `--mmproj` names by model name, where it is not ready.
fn projector(hub: &Hub, options: &LoadOptions, stop: &AtomicBool) -> Result<(), LoadError> {
    let Some((named, single)) = names::named_mmproj(options)? else { return Ok(()) };
    // A model by path says by its architecture whose projector it takes.
    if options.named.is_none() {
        let gguf = super::open(options)?;
        names::projector_fits(options, gguf.architecture().ok_or(LoadError::NoArchitecture)?)?;
    }
    let dir = names::dir(options)?;
    if dir.kept(&single.source, &single.file) == Kept::Ready {
        return Ok(());
    }
    tracing::info!(
        "{}: fetching its projector {} ({} of {} at {}, sha256 checked) into {}",
        named.title,
        single.file.path,
        Bytes(single.file.bytes),
        single.source.repository,
        single.source.revision,
        dir.repository(&single.source).display()
    );
    get(hub, &dir, &single.source, &[&single.file], stop)
        .map_err(|e| refuse(format!("--mmproj {}: {e}", single.file.path)))
}

/// Fetches the files of the model by name of `options` that are not there. Whatever of the options no
/// load would do is refused before the first byte.
fn model(
    hub: &Hub,
    options: &LoadOptions,
    survey: &dyn Fn(&LoadOptions, &Path) -> Machine,
    stop: &AtomicBool,
) -> Result<(), LoadError> {
    let Some(named) = options.named else { return Ok(()) };
    let dir = names::dir(options)?;
    let machine = survey(options, dir.root());
    let (quant, why) = match names::quant(options, named, &dir)? {
        Some(quant) => (quant, None),
        None => {
            let found = recommend::quant(named, options, &machine)?;
            (found.quant, Some(found.why))
        }
    };
    let choice = names::table_choice(options, named);
    let (header, bytes) = named.header_with(quant, false, names::table_type(options));
    let hollow = Gguf::hollow(&header, bytes)?;
    drafters::check(&hollow, options)?;
    let view = recommend::view(named, quant, options, &machine)
        .map_err(|why| refuse(format!("{} does not run on this machine: {why}", named.name)))?;
    if let Some(why) = &view.refused {
        return Err(refuse(format!(
            "{} {} is not one this build loads: {why}; nothing was fetched. Name another quant",
            named.name, quant.name
        )));
    }
    match &why {
        Some(why) => {
            tracing::info!("{}: {} is recommended for this machine: {why}", named.title, quant.name)
        }
        None if view.fits => tracing::info!("{} {}: {}", named.title, quant.name, view.text),
        // By estimate, and what else is loaded now may not be later: it is said, not refused.
        None => tracing::warn!("{} {}: {}", named.title, quant.name, view.text),
    }
    if let Some(why) = &why {
        // Kept before the download: one that is cut goes on with the same quant.
        let path = dir.recommendation(named);
        dir.keep_recommended(named, quant, why)
            .map_err(|e| refuse(format!("{}: {e}", path.display())))?;
    }
    let fetched = files(hub, &dir, named, quant, choice, stop);
    if let (Err(FetchError::Space { .. }), Some(_)) = (&fetched, &why) {
        // Nothing was begun: another directory or more room may make another quant the one.
        let _ = std::fs::remove_file(dir.recommendation(named));
    }
    fetched.map_err(|e| refuse(e.to_string()))
}

/// Fetches the files of one quant, with what the log says of it.
fn files(
    hub: &Hub,
    dir: &Dir,
    named: &'static Named,
    quant: &'static Quant,
    choice: TableChoice,
    stop: &AtomicBool,
) -> Result<(), FetchError> {
    let wanted = quant.files_with(choice);
    let bytes = quant.bytes_with(choice);
    tracing::info!(
        "{} {}: {} in {} file{} of {} at {}, sha256 checked, into {}; the model's licence is {} \
         ({}); the model is served when they are there",
        named.title,
        quant.name,
        Bytes(bytes),
        wanted.len(),
        if wanted.len() == 1 { "" } else { "s" },
        named.source.repository,
        named.source.revision,
        dir.repository(&named.source).display(),
        named.licence.name,
        named.licence.link,
    );
    match choice {
        TableChoice::Own => {}
        TableChoice::Listed(table) => tracing::info!(
            "{} {}: the n-gram table is the {} one ({}), not the quant's own",
            named.title,
            quant.name,
            table.ty,
            Bytes(table.file.bytes)
        ),
        TableChoice::Elsewhere => tracing::info!(
            "{} {}: the n-gram table is the file --ngram-table names, not the quant's own, which \
             is not fetched",
            named.title,
            quant.name
        ),
    }
    if let Some(have) = dir.begun_of(&named.source, &wanted) {
        tracing::info!(
            "{} {}: continuing at {} of {}",
            named.title,
            quant.name,
            Bytes(have),
            Bytes(bytes)
        );
    }
    get(hub, dir, &named.source, &wanted, stop)?;
    tracing::info!("{} {}: every file is there and checked", named.title, quant.name);
    Ok(())
}

/// Fetches files of one repository, with its progress in the log.
pub(crate) fn get<F: std::borrow::Borrow<File>>(
    hub: &Hub,
    dir: &Dir,
    source: &Source,
    files: &[F],
    stop: &AtomicBool,
) -> Result<(), FetchError> {
    let mut said = Instant::now();
    ares_hub::fetch(hub, dir, source, files, stop, &mut |progress| {
        if matches!(progress, Progress::Goes { .. }) {
            if said.elapsed() < EVERY {
                return;
            }
            said = Instant::now();
        }
        log(progress);
    })
    .map(drop)
}

/// A step of a download in the log.
fn log(progress: Progress<'_>) {
    let name = |path: &Path| path.file_name().unwrap_or_default().to_string_lossy().into_owned();
    match &progress {
        Progress::Checking { path, .. } => doing(format!("checking the file {}", name(path))),
        Progress::Begins { path, bytes, .. } => {
            doing(format!("downloading {}", name(path)));
            say!("Download  {}, {}", name(path), Bytes(*bytes));
        }
        Progress::Goes { path, bytes, have, fetched, time } => {
            let rate = *fetched as f64 / time.as_secs_f64().max(1e-3);
            say!(
                "Download  {}: {:.0} % of {}, {}/s, {} left",
                name(path),
                100.0 * *have as f64 / *bytes as f64,
                Bytes(*bytes),
                Bytes(rate as u64),
                minutes(((bytes - have) as f64 / rate.max(1.0)) as u64)
            );
        }
        Progress::Done { path, time, .. } => {
            say!("Download  {} is there after {}", name(path), minutes(time.as_secs()));
        }
        _ => {}
    }
    match progress {
        Progress::Checking { path, bytes } => tracing::info!(
            "{} is there without a mark that it was checked: its {} are read once for their sha256",
            path.display(),
            Bytes(bytes)
        ),
        Progress::Linked { path, from } => tracing::info!(
            "{} is the same file as {}, which is there: linked, not fetched",
            path.display(),
            from.display()
        ),
        Progress::Begins { url, path, bytes, have: 0 } => {
            tracing::info!("fetching {url} ({}) to {}", Bytes(bytes), path.display());
        }
        Progress::Begins { url, path, bytes, have } => tracing::info!(
            "fetching {url} to {}: continuing at {} of {}",
            path.display(),
            Bytes(have),
            Bytes(bytes)
        ),
        Progress::Again { url, found } => tracing::warn!(
            "{url} arrived with the sha256 {found}, which is not the table's: it is fetched once more \
             from the start"
        ),
        Progress::Goes { path, bytes, have, fetched, time } => {
            let rate = fetched as f64 / time.as_secs_f64().max(1e-3);
            let left = (bytes - have) as f64 / rate.max(1.0);
            tracing::info!(
                "{}: {:.0} %, {} of {}, {}/s, {} left",
                name(path),
                100.0 * have as f64 / bytes as f64,
                Bytes(have),
                Bytes(bytes),
                Bytes(rate as u64),
                minutes(left as u64)
            );
        }
        Progress::Waits { url, why, wait, left: None } => {
            tracing::warn!("{url}: {why}; trying again in {:.0} s", wait.as_secs_f64().ceil())
        }
        Progress::Waits { url, why, wait, left: Some(left) } => tracing::warn!(
            "{url}: {why}; trying again in {:.0} s from where it stopped, and for {} without a new \
             byte before it gives up",
            wait.as_secs_f64().ceil(),
            minutes(left.as_secs())
        ),
        Progress::Done { path, fetched, time } => tracing::info!(
            "{}: fetched {} in {}, its sha256 is the table's",
            name(path),
            Bytes(fetched),
            minutes(time.as_secs())
        ),
        Progress::Kept { path, have, bytes } => tracing::warn!(
            "the download ended before all of it was there: {} of {} are kept ({}), and the same \
             command, or the next request for the model, goes on from there",
            Bytes(have),
            Bytes(bytes),
            path.display()
        ),
    }
}

/// `95` as `1 min 35 s`.
fn minutes(seconds: u64) -> String {
    match (seconds / 3600, seconds / 60 % 60, seconds % 60) {
        (0, 0, s) => format!("{s} s"),
        (0, m, s) => format!("{m} min {s} s"),
        (h, m, _) => format!("{h} h {m} min"),
    }
}

#[cfg(test)]
#[path = "../../../hub/tests/common/mod.rs"]
pub(crate) mod hub_server;

#[cfg(test)]
mod tests {
    use std::sync::atomic::Ordering;

    use ares_hub::table::{Licence, Single};
    use ares_hub::{File, Kept, table};

    use super::hub_server::{Act, SOURCE, Server, file, pace, scratch};
    use super::*;
    use crate::plan::Backend;
    use crate::recommend::DriveFacts;

    /// A model of the table's own shape whose files are a few bytes, and their bytes.
    fn tiny() -> (&'static Named, Vec<(&'static File, Vec<u8>)>) {
        let real = table::named("qwen3.8-27b").unwrap();
        let mut files = Vec::new();
        let quants: Vec<Quant> = ["UD-IQ1_S", "UD-Q4_K_XL"]
            .into_iter()
            .zip(1u8..)
            .map(|(name, seed)| {
                let (file, data) = file(&format!("{name}.gguf"), 3000 + usize::from(seed), seed);
                let kept: &'static [File] = Box::leak(Box::new([file]));
                files.push((&kept[0], data));
                Quant { name, files: kept, table: false }
            })
            .collect();
        let drafter =
            || Single { source: SOURCE, file: file("mtp.gguf", 10, 9).0, target_layers: &[] };
        let named = Named {
            name: "tiny",
            title: "Tiny",
            architecture: real.architecture,
            licence: Licence { name: "none", link: "nowhere" },
            source: SOURCE,
            quants: quants.leak(),
            mtp: Some(drafter()),
            mtp_by_default: true,
            older_mtp: &[],
            dflash: Some(drafter()),
            mmproj: Some(Single {
                source: SOURCE,
                file: file("mmproj.gguf", 40, 10).0,
                target_layers: &[],
            }),
            tables: &[],
            family: real.family,
            shape: real.shape,
            types: real.types,
        };
        let named: &'static Named = Box::leak(Box::new(named));
        files.push((&named.mmproj.as_ref().unwrap().file, file("mmproj.gguf", 40, 10).1));
        (named, files)
    }

    /// Two 12 GiB cards and 31 GiB of RAM.
    fn machine(_: &LoadOptions, _: &Path) -> Machine {
        let card = |ordinal| super::super::DeviceFacts {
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

    struct World {
        server: Server,
        hub: Hub,
        named: &'static Named,
        options: LoadOptions,
        dir: Dir,
    }

    fn world(name: &str) -> World {
        let server = Server::start();
        let (named, files) = tiny();
        for (file, data) in &files {
            server.add(&SOURCE, file, data);
        }
        let root = scratch(&format!("server-{name}"));
        let mut options = LoadOptions::new("tiny");
        (options.named, options.models_dir) = (Some(named), Some(root.clone()));
        // Its files are no models to look for a drafter in (`super::drafters` has tests of that).
        options.drafters = Some(Vec::new());
        let hub = Hub::at(&server.origin, pace());
        World { server, hub, named, options, dir: Dir::new(root) }
    }

    impl World {
        fn fetch(&self) -> Result<(), String> {
            self.fetch_on(&machine)
        }

        fn fetch_on(&self, survey: &dyn Fn(&LoadOptions, &Path) -> Machine) -> Result<(), String> {
            fetch(&self.hub, &self.options, survey, false, &AtomicBool::new(false))
                .map_err(|e| e.to_string())
        }

        fn has(&self, quant: &str) -> bool {
            self.dir.has(self.named, self.named.quant(quant).unwrap())
        }
    }

    #[test]
    fn the_recommended_quant_is_fetched_kept_and_never_asked_for_again() {
        let w = world("recommended");
        assert!(names::missing(&w.options).unwrap().contains("recommended"));
        w.fetch().unwrap();
        assert!(w.has("UD-Q4_K_XL") && !w.has("UD-IQ1_S"));
        assert_eq!(
            w.server.ranges(),
            ["bytes=0-999", "bytes=1000-1999", "bytes=2000-2999", "bytes=3000-3001"]
        );
        let kept = std::fs::read_to_string(w.dir.recommendation(w.named)).unwrap();
        assert!(kept.starts_with("UD-Q4_K_XL\ntensor split over devices 0 and 1"), "{kept}");
        // A second start: what it loads is found on the disk, whatever the machine is now.
        assert_eq!(names::missing(&w.options), None);
        let resolved = names::resolve(&w.options).unwrap();
        assert!(resolved.model.ends_with("someone/Model-GGUF/UD-Q4_K_XL.gguf"));
        assert_eq!(resolved.name.as_deref(), Some("tiny"));
        assert_eq!(w.server.requests(), Vec::<String>::new());
    }

    #[test]
    fn a_projector_by_name_is_fetched_when_the_model_is_there_and_resolved_to_its_file() {
        let mut w = world("projector");
        w.fetch().unwrap();
        w.server.requests();
        w.options.mmproj = Some(std::path::PathBuf::from("tiny"));
        let said = names::missing(&w.options).expect("the projector is missing");
        assert!(said.contains("projector mmproj.gguf"), "{said}");
        w.fetch().unwrap();
        let projector = w.named.mmproj.as_ref().unwrap();
        assert_eq!(w.dir.kept(&projector.source, &projector.file), Kept::Ready);
        assert_eq!(names::missing(&w.options), None);
        let resolved = names::resolve(&w.options).unwrap();
        assert_eq!(resolved.mmproj, Some(w.dir.path(&projector.source, &projector.file)));
        let requests = w.server.requests();
        assert!(requests.iter().any(|head| head.contains("mmproj.gguf")), "{requests:?}");
        w.fetch().unwrap();
        assert_eq!(w.server.requests(), Vec::<String>::new(), "a second start asks for nothing");
    }

    #[test]
    fn a_projector_of_another_model_is_refused_before_a_request() {
        let mut w = world("other-projector");
        w.options.mmproj = Some(std::path::PathBuf::from("mistral-5-nano"));
        let error = w.fetch().unwrap_err();
        assert!(error.contains("it is the projector of Mistral 5 Nano"), "{error}");
        // The same for a model by path, by its architecture.
        let path = w.dir.path(&SOURCE, &file("mine.gguf", 1, 1).0);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        let bytes = ares_gguf::GgufBuilder::new().str("general.architecture", "qwen35").build();
        std::fs::write(&path, bytes).unwrap();
        w.options.named = None;
        w.options.model = path;
        let error = w.fetch().unwrap_err();
        assert!(error.contains("the model file is of qwen35"), "{error}");
        // And one that cannot be opened is an error of its own.
        w.options.model = w.options.model.with_file_name("none.gguf");
        let error = w.fetch().unwrap_err();
        assert!(error.contains("cannot open the model"), "{error}");
        assert_eq!(w.server.requests(), Vec::<String>::new());
    }

    #[test]
    fn a_named_quant_is_the_one() {
        let mut w = world("named");
        w.options.quant = Some("ud-iq1_s".to_owned());
        w.fetch().unwrap();
        assert!(w.has("UD-IQ1_S") && !w.has("UD-Q4_K_XL"));
        assert!(!w.dir.recommendation(w.named).exists(), "nothing was recommended");
    }

    #[test]
    fn a_download_that_is_cut_goes_on_with_the_same_quant() {
        let w = world("cut");
        w.server.always(Act::Cut(0));
        w.server.then([Act::Serve]);
        let error = w.fetch().unwrap_err();
        assert!(error.contains("place the file by hand as"), "{error}");
        // The machine has shrunk since: a fresh look would recommend the small one.
        let small = |options: &LoadOptions, dir: &Path| {
            let mut machine = machine(options, dir);
            machine.devices.truncate(1);
            machine
        };
        w.server.always(Act::Serve);
        w.server.requests();
        w.fetch_on(&small).unwrap();
        assert!(w.has("UD-Q4_K_XL"));
        assert_eq!(w.server.ranges()[0], "bytes=1000-1999", "from where it was cut");
    }

    #[test]
    fn a_mistake_of_the_options_is_refused_before_a_request() {
        let mut w = world("options");
        w.options.window = Some(4);
        w.options.drafters = Some(Vec::new());
        let error = w.fetch().unwrap_err();
        assert!(error.contains("--window without a model drafter"), "{error}");
        // A drafter on a device of its own is built for the mixtures, not for the 27B.
        (w.options.window, w.options.drafters) = (None, None);
        w.options.draft_device = Some(crate::plan::DraftDevice::Own(1, None));
        let error = w.fetch().unwrap_err();
        assert!(error.contains("--draft-device: a drafter on a device of its own"), "{error}");
        w.options.draft_device = None;
        w.options.window = None;
        w.options.parallel = Some(200);
        w.options.drafters = None;
        assert!(w.fetch().is_err());
        assert!(!w.dir.recommendation(w.named).exists());
        assert_eq!(w.server.requests(), Vec::<String>::new());
    }

    #[test]
    fn a_machine_that_runs_no_model_fetches_none() {
        let mut w = world("no-machine");
        w.options.quant = Some("UD-IQ1_S".to_owned());
        let none = |_: &LoadOptions, _: &Path| Machine {
            devices: Vec::new(),
            refused: Some("the CUDA driver reports no device".to_owned()),
            ..machine(&LoadOptions::new(""), Path::new(""))
        };
        let error = w.fetch_on(&none).unwrap_err();
        assert!(error.contains("does not run on this machine: the CUDA driver"), "{error}");
        assert_eq!(w.server.requests(), Vec::<String>::new());
    }

    #[test]
    fn a_wrong_checksum_is_the_reason_and_nothing_can_be_loaded() {
        let w = world("checksum");
        w.server.always(Act::Flip(500));
        let error = w.fetch().unwrap_err();
        assert!(error.contains("nothing of it is used"), "{error}");
        assert!(names::resolve(&w.options).is_err());
        let quant = w.named.quant("UD-Q4_K_XL").unwrap();
        assert_eq!(w.dir.kept(&SOURCE, &quant.files[0]), Kept::Missing);
    }

    #[test]
    fn a_stop_ends_it() {
        let w = world("stop");
        let stop = AtomicBool::new(false);
        stop.store(true, Ordering::Release);
        let error = fetch(&w.hub, &w.options, &machine, false, &stop).unwrap_err().to_string();
        assert!(error.contains("the same command goes on from what came of it"), "{error}");
    }

    #[test]
    fn only_a_loader_with_a_hub_fetches() {
        use crate::load::DeviceLoader;
        use crate::models::Loader;
        use crate::preset::Preset;
        let w = world("loader");
        let preset = Preset {
            id: "tiny".to_owned(),
            aliases: Vec::new(),
            options: crate::options::ModelOptions { load: w.options.clone(), ..Default::default() },
            load_on_startup: false,
            idle_unload: None,
        };
        assert!(DeviceLoader::fetching(w.hub.clone()).fetches(&preset, None).is_some());
        let without = DeviceLoader::default();
        assert_eq!(without.fetches(&preset, None), None);
        without.fetch(&preset, None).unwrap();
        let site = crate::models::Site {
            beside: false,
            ram: None,
            named_ram: None,
            ram_is_rest: false,
            shared: None,
        };
        match without.load(&preset, &site) {
            Err(crate::models::LoadFailure::Failed(why)) => {
                assert!(why.contains("tiny is not downloaded yet"), "{why}");
            }
            _ => panic!("a model that is not there was loaded"),
        }
        assert_eq!(w.server.requests(), Vec::<String>::new());
        // A model by path is none of the hub's business.
        let path = Preset {
            options: crate::options::ModelOptions {
                load: LoadOptions::new("/m.gguf"),
                ..Default::default()
            },
            ..preset
        };
        assert_eq!(DeviceLoader::fetching(w.hub).fetches(&path, None), None);
    }

    #[test]
    fn times_are_said_as_people_say_them() {
        assert_eq!(minutes(5), "5 s");
        assert_eq!(minutes(95), "1 min 35 s");
        assert_eq!(minutes(7325), "2 h 2 min");
    }
}
