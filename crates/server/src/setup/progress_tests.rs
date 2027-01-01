//! The lines of a download in `ares setup` (#159): the quant and the part being fetched, and a line of
//! its own for the drafter, on a table model and on a made-up one against the server of the test.

use std::time::Duration;

use ares_core::GgmlType;
use ares_hub::client::Pace;
use ares_hub::table::Licence;
use ares_hub::{File, Hub, Quant};
use ares_model::qwen4exp::synthetic::Synthetic;

use super::*;
use crate::load::hub_server::{Act, SOURCE, Server, file_of, pace, scratch};

/// A file of `bytes` that is there as far as it goes: all of it where `len == bytes` (the file), less
/// where it is the part of a download. Sparse, so that a quant of tens of GiB costs nothing.
fn leave(dir: &Dir, named: &Named, file: &File, len: u64) {
    let whole = len == file.bytes;
    let path = if whole { dir.path(&named.source, file) } else { dir.part(&named.source, file) };
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::File::create(path).unwrap().set_len(len).unwrap();
}

#[test]
fn the_line_names_the_quant_and_the_part_being_fetched() {
    let named = ares_hub::table::named("qwen3.8-flash-next").unwrap();
    let quant = named.quant("UD-IQ3_XXS").unwrap();
    assert_eq!(quant.files.len(), 4);
    let dir = Dir::new(scratch("setup-progress"));
    let time = Duration::from_secs(10);

    // Nothing there yet: the first of four.
    let line = progress(&dir, named, quant, TableChoice::Own, 0, time);
    assert!(line.starts_with("Qwen3.8 Flash-Next UD-IQ3_XXS, file 1 of 4   0 %   "), "{line}");
    assert!(line.ends_with("   0 B/s   waiting"), "{line}");

    // The first part is whole and the second goes on: the third of four is not named yet.
    leave(&dir, named, &quant.files[0], quant.files[0].bytes);
    leave(&dir, named, &quant.files[1], quant.files[1].bytes / 2);
    let line = progress(&dir, named, quant, TableChoice::Own, 1 << 30, time);
    assert!(line.starts_with("Qwen3.8 Flash-Next UD-IQ3_XXS, file 2 of 4   "), "{line}");
    assert!(line.contains("   102.4 MiB/s   "), "{line}");
    assert!(line.contains(" left"), "{line}");
    // The name of a part is no longer the line's name: the quant is.
    assert!(!line.contains("00001-of-00004"), "{line}");

    // All of them whole: the last one, not a fifth.
    for file in quant.files {
        leave(&dir, named, file, file.bytes);
    }
    let line = progress(&dir, named, quant, TableChoice::Own, 0, time);
    assert!(line.starts_with("Qwen3.8 Flash-Next UD-IQ3_XXS, file 4 of 4   100 %   "), "{line}");
    let _ = std::fs::remove_dir_all(dir.root());

    // A quant of one file says so.
    let named = ares_hub::table::named("qwen3.8-27b").unwrap();
    let single = named.quants.iter().find(|quant| quant.files.len() == 1).unwrap();
    let dir = Dir::new(scratch("setup-progress-single"));
    let line = progress(&dir, named, single, TableChoice::Own, 0, time);
    assert!(line.starts_with(&format!("Qwen3.8 27B {}, 1 file   0 %", single.name)), "{line}");
    let _ = std::fs::remove_dir_all(dir.root());
}

#[test]
fn the_drafter_has_a_line_of_its_own() {
    let single: &'static ares_hub::Single = Box::leak(Box::new(ares_hub::Single {
        source: SOURCE,
        file: File {
            path: "MTP/mtp-Qwen3.8.gguf",
            bytes: 2 << 30,
            sha256: "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
            older: &[],
        },
        target_layers: &[],
    }));
    let root = scratch("setup-progress-drafter");
    let downloads = Dir::new(&root);
    let mut drafter = DrafterDownload::new(single, downloads.clone());
    // Half of it came while the line went.
    let part = downloads.part(&single.source, &single.file);
    std::fs::create_dir_all(part.parent().unwrap()).unwrap();
    std::fs::File::create(&part).unwrap().set_len(1 << 30).unwrap();
    std::fs::write(format!("{}.synced", part.display()), format!("{}\n", 1u64 << 30)).unwrap();
    let line = drafter.line();
    assert!(
        line.starts_with("the drafter mtp-Qwen3.8.gguf   50 %   1.00 GiB of 2.00 GiB   "),
        "{line}"
    );
    assert!(!drafter.done);
    // Whole: no line, and it says it is written next.
    std::fs::remove_file(&part).unwrap();
    std::fs::remove_file(format!("{}.synced", part.display())).unwrap();
    let path = downloads.path(&single.source, &single.file);
    std::fs::File::create(path).unwrap().set_len(single.file.bytes).unwrap();
    assert_eq!(drafter.line(), "");
    assert!(drafter.done);
    assert_eq!(
        drafter.written(),
        "the drafter mtp-Qwen3.8.gguf: downloaded, now written in four and two bits"
    );
    let _ = std::fs::remove_dir_all(&root);
}

/// A model by name that is there, its drafters that are not, and a server that has them and gives
/// them as `acts` says for the size of one: the MTP block, and where there are two acts a file in
/// the place of the DFlash drafter, which is fetched after it. `beside` runs while the fetch does,
/// with the directory, the model and the server. Returns what the fetch said, its
/// result, the server and the options of the model.
fn fetch_the_drafter(
    scratch_name: &str,
    acts: impl FnOnce(usize) -> Vec<Act>,
    beside: impl FnOnce(Dir, &'static Named, Server) + Send,
) -> (String, Result<(), String>, Server, ModelOptions, PathBuf) {
    let server = Server::start();
    // Each file in one request, and what came of it on the drive, and so in the line, soon.
    let (whole, sync_bytes) = (1 << 20, 1 << 16);
    let pace = Pace { first: whole, least: whole, most: whole, sync_bytes, ..pace() };
    let hub = Hub::at(&server.origin, pace);
    let mut model = Synthetic::small(31);
    (model.shape.n_embd, model.shape.expert_ff, model.shape.n_expert) = (64, 64, 48);
    let experts = Some((GgmlType::Q8_0, GgmlType::Q8_0));
    let trunk = model.bytes_with_experts(GgmlType::Q8_0, GgmlType::Q8_0);
    let block = model.draft_bytes_named(experts, true);
    let single = |path: &str, data: &[u8]| ares_hub::Single {
        source: SOURCE,
        file: file_of(path, data),
        target_layers: &[],
    };
    let mut acts = acts(block.len());
    let files: &'static [File] = Box::leak(Box::new([file_of("model.gguf", &trunk)]));
    let named: &'static Named = Box::leak(Box::new(Named {
        name: "tiny",
        title: "Tiny",
        architecture: "qwen4exp",
        licence: Licence { name: "none", link: "nowhere" },
        source: SOURCE,
        quants: Box::leak(Box::new([Quant { name: "Q", files, table: false }])),
        mtp: Some(single("MTP/mtp.gguf", &block)),
        mtp_by_default: true,
        older_mtp: &[],
        dflash: (acts.len() == 2).then(|| single("dflash.gguf", &block)),
        mmproj: None,
        tables: &[],
        family: &[],
        shape: "",
        types: "",
    }));
    server.add(&SOURCE, &files[0], &trunk);
    for drafter in named.mtp.iter().chain(&named.dflash) {
        server.add(&SOURCE, &drafter.file, &block);
    }
    let root = scratch(scratch_name);
    let dir = Dir::new(&root);
    let stop = AtomicBool::new(false);
    ares_hub::fetch(&hub, &dir, &SOURCE, files, &stop, &mut |_| {}).unwrap();

    // The model is whole; what the drafters' files get from the server is `acts`.
    server.requests(); // those of the model's file
    server.always(acts.pop().unwrap());
    server.then(acts);
    let mut options = LoadOptions::new("tiny");
    (options.named, options.models_dir) = (Some(named), Some(root.clone()));
    options.quant = Some("Q".to_owned());
    let runtime = tokio::runtime::Runtime::new().unwrap();
    let loader = Arc::new(DeviceLoader::fetching(hub));
    let mut steps =
        DeviceSteps::new(loader, runtime.handle().clone()).every(Duration::from_millis(50));
    let model = ModelOptions { load: options, ..Default::default() };
    let mut said = String::new();
    let ended = std::thread::scope(|scope| {
        let server = server.clone();
        scope.spawn(move || beside(dir, named, server));
        steps.fetch(&model, &mut |text| said.push_str(text))
    });
    (said, ended, server, model, root)
}

/// The drafter comes at about a tenth of its size in 100 ms.
#[test]
fn a_fetch_of_the_drafter_shows_its_progress_and_says_it_is_written() {
    let slow = |size| vec![Act::Slow(size / 10, Duration::from_millis(100))];
    let (said, ended, server, model, root) =
        fetch_the_drafter("setup-progress-fetch", slow, |_, _, _| {});
    ended.unwrap();
    assert!(said.contains("the drafter mtp.gguf   "), "{said:?}");
    assert!(said.contains(" % "), "{said:?}");
    // Whether a line saw its file whole or the download ended in between, it says it is written.
    assert!(
        said.contains("the drafter mtp.gguf: downloaded, now written in four and two bits\n")
            || said.contains("the drafter mtp.gguf: fetched and written in four and two bits\n"),
        "{said:?}"
    );
    // No line is of the model, whose files were there.
    assert!(!said.contains("Tiny Q"), "{said:?}");
    // It was fetched, written and its download removed.
    assert!(!server.requests().is_empty());
    assert_eq!(crate::load::drafters_downloading(&model.load).len(), 0);
    let _ = std::fs::remove_dir_all(&root);
}

/// A model file placed by hand has its full size before it is checked, and until then nobody can say
/// which drafters it needs. The first look finds none, and a later one must still find them. Here
/// the mark of the check is away for the first looks.
#[test]
fn a_drafter_is_shown_where_the_model_file_was_still_being_checked_at_first() {
    let slow = |size| vec![Act::Slow(size / 20, Duration::from_millis(100))];
    let unchecked = |dir: Dir, named: &'static Named, server: Server| {
        let begun = Instant::now();
        while server.requests().is_empty() {
            assert!(begun.elapsed() < Duration::from_secs(10), "the drafter was never asked for");
            std::thread::sleep(Duration::from_millis(1));
        }
        let mut mark = dir.path(&named.source, &named.quants[0].files[0]).into_os_string();
        mark.push(".sha256");
        let away = dir.root().join("mark");
        std::fs::rename(&mark, &away).unwrap();
        std::thread::sleep(Duration::from_millis(400));
        std::fs::rename(&away, &mark).unwrap();
    };
    let (said, ended, _server, model, root) =
        fetch_the_drafter("setup-progress-unchecked", slow, unchecked);
    ended.unwrap();
    assert!(said.contains("the drafter mtp.gguf   "), "{said:?}");
    assert_eq!(crate::load::drafters_downloading(&model.load).len(), 0);
    let _ = std::fs::remove_dir_all(&root);
}

/// A drafter that cannot be had is no failure of the fetch, and the line must not say it was fetched.
#[test]
fn a_drafter_that_could_not_be_fetched_is_not_said_to_be_written() {
    let gone = |_| vec![Act::Status(404, Vec::new())];
    let (said, ended, _server, model, root) =
        fetch_the_drafter("setup-progress-gone", gone, |_, _, _| {});
    ended.unwrap();
    assert!(
        said.contains(
            "the drafter mtp.gguf: not fetched, see the log; the model loads without it\n"
        ),
        "{said:?}"
    );
    assert!(!said.contains("written in four and two bits"), "{said:?}");
    assert_eq!(crate::load::drafters_downloading(&model.load).len(), 1);
    let _ = std::fs::remove_dir_all(&root);
}

/// Where the first drafter cannot be had, the line goes over to the second once that one comes.
#[test]
fn the_second_drafter_is_shown_where_the_first_could_not_be_fetched() {
    let second =
        |size| vec![Act::Status(404, Vec::new()), Act::Slow(size / 10, Duration::from_millis(100))];
    let (said, ended, _server, _model, root) =
        fetch_the_drafter("setup-progress-second", second, |_, _, _| {});
    ended.unwrap();
    let (_, after) = said.split_once("the drafter dflash.gguf   ").unwrap_or_else(|| {
        panic!("no line of the second drafter: {said:?}");
    });
    assert!(!after.contains("the drafter mtp.gguf   "), "{said:?}");
    assert!(said.contains("the drafter mtp.gguf: not fetched, see the log"), "{said:?}");
    let _ = std::fs::remove_dir_all(&root);
}
