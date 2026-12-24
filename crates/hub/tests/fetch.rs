//! Downloads against a server of the test: no network.

mod common;

use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use ares_hub::client::Pace;
use ares_hub::{Dir, FetchError, File, Hub, Kept, Progress, fetch};
use common::{Act, SOURCE, Server, file, leave_part, pace, path_of, scratch};

/// Fetches `files` from `server` into `dir`.
fn get(server: &Server, dir: &Dir, files: &[File]) -> Result<Vec<String>, FetchError> {
    get_with(server, dir, files, pace())
}

/// What a fetch said, a word for each step.
fn get_with(
    server: &Server,
    dir: &Dir,
    files: &[File],
    pace: Pace,
) -> Result<Vec<String>, FetchError> {
    let mut said = Vec::new();
    let hub = Hub::at(&server.origin, pace);
    fetch(&hub, dir, &SOURCE, files, &AtomicBool::new(false), &mut |progress| {
        said.push(match progress {
            Progress::Checking { .. } => "checking".to_owned(),
            Progress::Linked { .. } => "linked".to_owned(),
            Progress::Begins { have, .. } => format!("begins at {have}"),
            Progress::Goes { .. } => return,
            Progress::Waits { .. } => "waits".to_owned(),
            Progress::Done { fetched, .. } => format!("done with {fetched}"),
            Progress::Again { .. } => "again".to_owned(),
            Progress::Kept { .. } => "kept".to_owned(),
        });
    })?;
    Ok(said)
}

fn copy(file: &File) -> File {
    File { path: file.path, bytes: file.bytes, sha256: file.sha256, older: file.older }
}

/// The names in the directory of the made-up repository.
fn names_in(dir: &Dir) -> Vec<String> {
    let entries = std::fs::read_dir(dir.repository(&SOURCE)).unwrap().flatten();
    let mut names: Vec<_> = entries.map(|e| e.file_name().into_string().unwrap()).collect();
    names.sort();
    names
}

/// What a fetch said it kept: how much, of how many bytes, and where.
type Said = (u64, u64, std::path::PathBuf);

/// What a fetch said as it ended with an error: of how much of the files' bytes it kept, and where.
fn kept(server: &Server, dir: &Dir, files: &[File], pace: Pace) -> (FetchError, Option<Said>) {
    let mut said = None;
    let hub = Hub::at(&server.origin, pace);
    let never = AtomicBool::new(false);
    let error = fetch(&hub, dir, &SOURCE, files, &never, &mut |progress| {
        if let Progress::Kept { path, have, bytes } = progress {
            said = Some((have, bytes, path.to_owned()));
        }
    });
    (error.unwrap_err(), said)
}

/// [`kept`], and what each wait of the fetch said it had left of its patience: `Some` where the
/// download counts as begun and waits out its patience, `None` where it gives up after its tries.
fn kept_waiting(
    server: &Server,
    dir: &Dir,
    files: &[File],
    pace: Pace,
) -> (FetchError, Option<Said>, Vec<Option<Duration>>) {
    let (mut said, mut waits) = (None, Vec::new());
    let hub = Hub::at(&server.origin, pace);
    let never = AtomicBool::new(false);
    let error = fetch(&hub, dir, &SOURCE, files, &never, &mut |progress| match progress {
        Progress::Kept { path, have, bytes } => said = Some((have, bytes, path.to_owned())),
        Progress::Waits { left, .. } => waits.push(left),
        _ => {}
    });
    (error.unwrap_err(), said, waits)
}

fn header(name: &str, value: &str) -> (String, String) {
    (name.to_owned(), value.to_owned())
}

#[test]
fn a_file_is_fetched_in_ranges_and_has_its_name_when_it_was_checked() {
    let server = Server::start();
    let dir = Dir::new(scratch("ranges"));
    let (file, data) = file("folder/model.gguf", 2500, 1);
    server.add(&SOURCE, &file, &data);
    assert_eq!(dir.kept(&SOURCE, &file), Kept::Missing);

    let said = get(&server, &dir, &[copy(&file)]).unwrap();
    assert_eq!(said, ["begins at 0", "done with 2500"]);
    assert_eq!(server.ranges(), ["bytes=0-999", "bytes=1000-1999", "bytes=2000-2499"]);
    let path = dir.path(&SOURCE, &file);
    assert!(path.ends_with("someone/Model-GGUF/folder/model.gguf"), "{}", path.display());
    assert_eq!(std::fs::read(&path).unwrap(), data);
    assert_eq!(dir.kept(&SOURCE, &file), Kept::Ready);
    assert!(!dir.part(&SOURCE, &file).exists());

    // The second time there is nothing to do, and the file is not even read.
    assert_eq!(get(&server, &dir, &[copy(&file)]).unwrap(), Vec::<String>::new());
    assert_eq!(server.requests(), Vec::<String>::new());
}

#[test]
fn a_request_says_nothing_but_what_it_asks_for() {
    let server = Server::start();
    let dir = Dir::new(scratch("plain"));
    let (file, data) = file("model.gguf", 100, 2);
    server.add(&SOURCE, &file, &data);
    server.put("/elsewhere", &data);
    server.then([Act::Redirect(format!("{}/elsewhere?signed=1", server.origin), vec![])]);
    get(&server, &dir, &[copy(&file)]).unwrap();
    let requests = server.requests();
    assert_eq!(requests.len(), 2, "{requests:?}");
    assert!(requests[0].starts_with(&format!("GET {} HTTP/1.1", path_of(&SOURCE, &file))));
    assert!(requests[1].starts_with("GET /elsewhere?signed=1 HTTP/1.1"));
    for head in &requests {
        let mut names: Vec<String> = Vec::new();
        for line in head.lines().skip(1) {
            let (name, value) = line.split_once(':').unwrap();
            let name = name.to_ascii_lowercase();
            if name == "user-agent" {
                assert_eq!(value.trim(), "ares");
            }
            if name == "accept-encoding" {
                assert_eq!(value.trim(), "identity");
            }
            names.push(name);
        }
        names.sort();
        assert_eq!(names, ["accept", "accept-encoding", "host", "range", "user-agent"], "{head}");
    }
}

#[test]
fn a_download_goes_on_where_a_connection_was_cut() {
    let server = Server::start();
    let dir = Dir::new(scratch("cut"));
    let (file, data) = file("model.gguf", 2500, 3);
    server.add(&SOURCE, &file, &data);
    server.then([Act::Cut(300), Act::Serve, Act::Cut(0)]);
    let said = get(&server, &dir, &[copy(&file)]).unwrap();
    assert_eq!(said, ["begins at 0", "waits", "waits", "done with 2500"]);
    let ranges = server.ranges();
    assert_eq!(
        ranges,
        ["bytes=0-999", "bytes=300-1299", "bytes=1300-2299", "bytes=1300-2299", "bytes=2300-2499"]
    );
    assert_eq!(std::fs::read(dir.path(&SOURCE, &file)).unwrap(), data);
}

#[test]
fn a_later_start_goes_on_from_the_part_of_an_earlier_one() {
    let server = Server::start();
    let dir = Dir::new(scratch("resume"));
    let (file, data) = file("model.gguf", 1500, 4);
    server.add(&SOURCE, &file, &data);
    leave_part(&dir, &file, &data[..700], 700);
    let said = get(&server, &dir, &[copy(&file)]).unwrap();
    assert_eq!(said, ["begins at 700", "done with 800"]);
    assert_eq!(server.ranges(), ["bytes=700-1499"], "what was there is not asked for again");
    assert_eq!(std::fs::read(dir.path(&SOURCE, &file)).unwrap(), data);
}

#[test]
fn a_part_that_is_whole_needs_its_check_alone_and_one_too_long_begins_again() {
    let server = Server::start();
    let dir = Dir::new(scratch("whole"));
    let (file, data) = file("model.gguf", 500, 5);
    server.add(&SOURCE, &file, &data);
    leave_part(&dir, &file, &data, 500);
    assert_eq!(get(&server, &dir, &[copy(&file)]).unwrap(), ["begins at 500", "done with 0"]);
    assert_eq!(server.requests(), Vec::<String>::new());

    std::fs::remove_file(dir.path(&SOURCE, &file)).unwrap();
    leave_part(&dir, &file, &[0; 900], 900);
    assert_eq!(get(&server, &dir, &[copy(&file)]).unwrap(), ["begins at 0", "done with 500"]);
}

#[test]
fn a_part_of_another_sha256_is_not_continued() {
    let server = Server::start();
    let dir = Dir::new(scratch("other-part"));
    let (old, old_data) = file("model.gguf", 800, 6);
    let (new, data) = file("model.gguf", 800, 7);
    server.add(&SOURCE, &new, &data);
    let part = leave_part(&dir, &old, &old_data[..400], 400);
    assert_eq!(get(&server, &dir, &[copy(&new)]).unwrap(), ["begins at 0", "done with 800"]);
    assert!(!part.exists(), "nobody would ever go on with it");
    assert_eq!(names_in(&dir), ["model.gguf", "model.gguf.sha256"]);
    assert_eq!(std::fs::read(dir.path(&SOURCE, &new)).unwrap(), data);
}

#[test]
fn a_wrong_byte_is_fetched_again_once() {
    let server = Server::start();
    let dir = Dir::new(scratch("again"));
    let (file, data) = file("model.gguf", 2500, 25);
    server.add(&SOURCE, &file, &data);
    server.then([Act::Serve, Act::Flip(1500)]);
    let said = get(&server, &dir, &[copy(&file)]).unwrap();
    assert_eq!(said, ["begins at 0", "again", "done with 5000"]);
    assert_eq!(std::fs::read(dir.path(&SOURCE, &file)).unwrap(), data);
    assert_eq!(names_in(&dir), ["model.gguf", "model.gguf.sha256"]);
}

#[test]
fn a_part_whose_bytes_are_wrong_is_fetched_again_once() {
    let server = Server::start();
    let dir = Dir::new(scratch("wrong-part"));
    let (file, data) = file("model.gguf", 2500, 26);
    server.add(&SOURCE, &file, &data);
    let mut wrong = data[..1800].to_vec();
    wrong[40] ^= 1;
    leave_part(&dir, &file, &wrong, 1800);
    let said = get(&server, &dir, &[copy(&file)]).unwrap();
    assert_eq!(said, ["begins at 1800", "again", "done with 3200"]);
    assert_eq!(std::fs::read(dir.path(&SOURCE, &file)).unwrap(), data);
}

#[test]
fn bytes_wrong_twice_leave_nothing_a_load_would_use() {
    let server = Server::start();
    let dir = Dir::new(scratch("checksum"));
    let (file, data) = file("model.gguf", 2500, 8);
    server.add(&SOURCE, &file, &data);
    server.then([Act::Flip(500), Act::Serve, Act::Serve, Act::Flip(10), Act::Serve]);
    let (error, kept) = kept(&server, &dir, &[copy(&file)], pace());
    assert!(matches!(error, FetchError::Checksum { .. }), "{error}");
    let said = error.to_string();
    assert!(said.contains(file.sha256) && said.contains("deleted"), "{said}");
    assert_eq!(kept, None);
    assert_eq!(server.requests().len(), 6, "once more, and not again");
    assert_eq!(dir.kept(&SOURCE, &file), Kept::Missing);
    assert_eq!(names_in(&dir), Vec::<String>::new());
    // The next start fetches it from nothing.
    assert_eq!(get(&server, &dir, &[copy(&file)]).unwrap(), ["begins at 0", "done with 2500"]);
}

#[test]
fn a_tail_that_may_not_have_reached_the_drive_is_fetched_again() {
    let server = Server::start();
    let dir = Dir::new(scratch("tail"));
    let (file, data) = file("model.gguf", 2500, 27);
    server.add(&SOURCE, &file, &data);
    // After a loss of power: the length is there, the last bytes are zeros.
    let lost: Vec<u8> = data[..900].iter().copied().chain([0; 800]).collect();
    leave_part(&dir, &file, &lost, 900);
    assert_eq!(dir.there(&SOURCE, &file), 900);
    let said = get(&server, &dir, &[copy(&file)]).unwrap();
    assert_eq!(said, ["begins at 900", "done with 1600"]);
    assert_eq!(std::fs::read(dir.path(&SOURCE, &file)).unwrap(), data);

    // Nothing says what of the part is on the drive, or nothing that makes sense; or more than it has.
    for (side, at) in [(None, 0), (Some("half\n"), 0), (Some("2000\n"), 1200)] {
        std::fs::remove_file(dir.path(&SOURCE, &file)).unwrap();
        let part = leave_part(&dir, &file, &data[..1200], 0);
        let name = part.with_file_name(format!("{}.synced", part.file_name().unwrap().display()));
        match side {
            None => std::fs::remove_file(&name).unwrap(),
            Some(text) => std::fs::write(&name, text).unwrap(),
        }
        let said = get(&server, &dir, &[copy(&file)]).unwrap();
        assert_eq!(said, [format!("begins at {at}"), format!("done with {}", 2500 - at)]);
    }
}

#[test]
fn what_a_part_was_synced_to_stands_beside_it_while_it_grows() {
    let server = Server::start();
    let dir = Dir::new(scratch("synced"));
    let (file, data) = file("model.gguf", 4000, 28);
    server.add(&SOURCE, &file, &data);
    server.always(Act::Slow(100, Duration::from_millis(1)));
    let part = dir.part(&SOURCE, &file);
    let side = part.with_file_name(format!("{}.synced", part.file_name().unwrap().display()));
    for (sync_bytes, sync_time, apart) in
        [(500, Duration::from_secs(60), 600), (u64::MAX, Duration::from_millis(2), 1500)]
    {
        let hub = Hub::at(&server.origin, Pace { sync_bytes, sync_time, ..pace() });
        let mut seen = Vec::new();
        fetch(&hub, &dir, &SOURCE, &[copy(&file)], &AtomicBool::new(false), &mut |progress| {
            if let Progress::Goes { have, .. } = progress {
                let synced = std::fs::read_to_string(&side).unwrap().trim().parse::<u64>().unwrap();
                // It never says more than there is.
                assert!(synced <= have && std::fs::metadata(&part).unwrap().len() >= have);
                // A block may bring more than one piece of the body, and the time is the machine's.
                assert!(sync_bytes == u64::MAX || have - synced < apart, "{synced} of {have}");
                seen.push(synced);
            }
        })
        .unwrap();
        seen.dedup();
        assert!(seen.len() > 3, "{seen:?}");
        assert_eq!(names_in(&dir), ["model.gguf", "model.gguf.sha256"]);
        std::fs::remove_file(dir.path(&SOURCE, &file)).unwrap();
    }
}

/// The process that [`a_download_goes_on_after_its_process_was_killed`] kills.
#[test]
fn the_process_another_test_kills() {
    let Ok(named) = std::env::var("ARES_HUB_TEST_CHILD") else { return };
    let (origin, root) = named.split_once(' ').unwrap();
    let (file, _) = file("model.gguf", 400_000, 29);
    // Patient: the test kills this process, and a machine under load must not end it first by
    // an answer that came late or a try that found no byte new (#301).
    let patient = Pace {
        answer: Duration::from_secs(30),
        patience: Duration::from_secs(60),
        tries: 50,
        sync_bytes: 5000,
        ..pace()
    };
    let hub = Hub::at(origin, patient);
    let never = AtomicBool::new(false);
    fetch(&hub, &Dir::new(root), &SOURCE, &[file], &never, &mut |_| {}).unwrap();
}

#[test]
fn a_download_goes_on_after_its_process_was_killed() {
    use std::os::unix::process::ExitStatusExt;
    let server = Server::start();
    let dir = Dir::new(scratch("killed"));
    let (file, data) = file("model.gguf", 400_000, 29);
    server.add(&SOURCE, &file, &data);
    server.always(Act::Slow(100, Duration::from_millis(1)));
    let mut have = 0;
    for _ in 0..2 {
        let mut child = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "the_process_another_test_kills"])
            .env("ARES_HUB_TEST_CHILD", format!("{} {}", server.origin, dir.root().display()))
            .stdout(std::process::Stdio::null())
            .spawn()
            .unwrap();
        // The deadline only ends a child that never comes on; how fast it comes on is the machine's.
        let until = Instant::now() + Duration::from_secs(300);
        while dir.there(&SOURCE, &file) < have + 20_000 {
            assert!(
                Instant::now() < until,
                "no 20 000 bytes in 300 s, at {}",
                dir.there(&SOURCE, &file)
            );
            let ended = child.try_wait().unwrap();
            assert!(
                ended.is_none(),
                "the process ended ({ended:?}) at {}",
                dir.there(&SOURCE, &file)
            );
            std::thread::sleep(Duration::from_millis(2));
        }
        child.kill().unwrap();
        assert_eq!(child.wait().unwrap().signal(), Some(9));
        let now = dir.there(&SOURCE, &file);
        assert!(now > have && now < 400_000, "{have} {now}");
        have = now;
    }
    server.requests();
    server.always(Act::Serve);
    let said = get(&server, &dir, &[copy(&file)]).unwrap();
    assert_eq!(said, [format!("begins at {have}"), format!("done with {}", 400_000 - have)]);
    assert!(server.ranges()[0].starts_with(&format!("bytes={have}-")));
    assert_eq!(std::fs::read(dir.path(&SOURCE, &file)).unwrap(), data);
    assert_eq!(names_in(&dir), ["model.gguf", "model.gguf.sha256"]);
}

#[test]
fn an_outage_in_the_middle_is_waited_out() {
    let server = Server::start();
    let dir = Dir::new(scratch("outage"));
    let (file, data) = file("model.gguf", 2500, 30);
    server.add(&SOURCE, &file, &data);
    server.then([Act::Serve, Act::Cut(300)]);
    let hub = Hub::at(&server.origin, Pace { patience: Duration::from_secs(60), ..pace() });
    let mut tries = 0;
    fetch(&hub, &dir, &SOURCE, &[copy(&file)], &AtomicBool::new(false), &mut |progress| {
        if let Progress::Waits { wait, left, .. } = progress {
            // Nobody listens for twenty tries.
            match tries {
                0 => server.leave(),
                20 => server.back(),
                _ => {}
            }
            tries += 1;
            assert!(wait <= Duration::from_millis(20), "{wait:?}");
            let left = left.unwrap();
            assert!(left > Duration::from_secs(30) && left <= Duration::from_secs(60), "{left:?}");
        }
    })
    .unwrap();
    assert_eq!(tries, 21);
    assert_eq!(server.ranges()[..2], ["bytes=0-999", "bytes=1000-1999"]);
    assert_eq!(std::fs::read(dir.path(&SOURCE, &file)).unwrap(), data);
}

#[test]
fn an_outage_too_long_ends_it_and_says_what_is_kept() {
    let server = Server::start();
    let dir = Dir::new(scratch("long-outage"));
    let (one, one_data) = file("one.gguf", 900, 31);
    let (two, two_data) = file("two.gguf", 2500, 32);
    server.add(&SOURCE, &one, &one_data);
    server.add(&SOURCE, &two, &two_data);
    let files = [copy(&one), copy(&two)];
    server.then([Act::Serve, Act::Serve, Act::Cut(300)]);
    server.always(Act::Cut(0));
    let begun = Instant::now();
    let (error, said, waits) = kept_waiting(&server, &dir, &files, pace());
    assert!(matches!(error, FetchError::NoNetwork { .. }), "{error}");
    // It waited for its patience at least. How many tries that made depends on the machine's
    // load, so it is not counted: a download that never began gives up after its tries and its
    // waits say nothing of patience left, while every wait of this one counts it down.
    let took = begun.elapsed();
    assert!(took >= Duration::from_millis(400), "{took:?}");
    assert!(!waits.is_empty(), "the outage made it wait");
    assert!(waits.iter().all(Option::is_some), "a wait that gives up after tries: {waits:?}");
    assert_eq!(said, Some((900 + 1300, 900 + 2500, dir.part(&SOURCE, &two))));
    // A part of an earlier start is waited for as well.
    let begun = Instant::now();
    let (error, said) = kept(&server, &dir, &files, pace());
    assert!(matches!(error, FetchError::NoNetwork { .. }), "{error}");
    assert!(begun.elapsed() >= Duration::from_millis(400));
    assert_eq!(said.unwrap().0, 2200);
    // An optional file is given up on after its tries, as one that never began, and the part stays.
    server.requests();
    let (error, said) = kept(&server, &dir, &files, Pace { patient_with_a_part: false, ..pace() });
    assert!(matches!(error, FetchError::NoNetwork { .. }), "{error}");
    assert_eq!(server.requests().len(), pace().tries as usize);
    assert_eq!(said.unwrap().0, 2200);
    server.requests();
    // The file that was whole is never asked for again.
    server.always(Act::Serve);
    assert_eq!(get(&server, &dir, &files).unwrap(), ["begins at 1300", "done with 1200"]);
    assert!(server.requests().iter().all(|head| head.contains("two.gguf")));
}

#[test]
fn the_next_file_of_a_download_is_waited_for_too() {
    let server = Server::start();
    let dir = Dir::new(scratch("between"));
    let (one, one_data) = file("one.gguf", 900, 33);
    let (two, two_data) = file("two.gguf", 900, 34);
    server.add(&SOURCE, &one, &one_data);
    server.add(&SOURCE, &two, &two_data);
    server.then([Act::Serve]);
    server.then(vec![Act::Cut(0); 12]);
    let pace = Pace { patience: Duration::from_secs(60), ..pace() };
    let said = get_with(&server, &dir, &[copy(&one), copy(&two)], pace).unwrap();
    assert_eq!(said.iter().filter(|word| *word == "waits").count(), 12);
}

#[test]
fn a_server_without_ranges_that_is_cut_again_and_again_is_given_up_on() {
    let server = Server::start();
    let dir = Dir::new(scratch("no-ranges-cut"));
    let (file, data) = file("model.gguf", 2500, 35);
    server.add(&SOURCE, &file, &data);
    server.always(Act::WholeCut(800));
    let (error, _) = kept(&server, &dir, &[copy(&file)], pace());
    assert!(matches!(error, FetchError::NoNetwork { .. }), "{error}");
}

#[test]
fn a_stop_ends_a_wait_and_a_request_that_hangs_at_once() {
    let server = Server::start();
    let dir = Dir::new(scratch("stop-waits"));
    let (file, data) = file("model.gguf", 2500, 36);
    server.add(&SOURCE, &file, &data);
    let long = Duration::from_secs(60);
    let slow = Pace { wait: long, longest_wait: long, patience: 10 * long, answer: long, ..pace() };
    for hangs in [false, true] {
        server.then([Act::Cut(300)]);
        if hangs {
            server.then([Act::Hang(long)]);
        }
        let pace = Pace { wait: if hangs { Duration::ZERO } else { long }, ..slow };
        let hub = Hub::at(&server.origin, pace);
        let stop = std::sync::Arc::new(AtomicBool::new(false));
        let (mut came, mut stopped) = (None, None);
        let ended =
            fetch(&hub, &dir, &SOURCE, &[copy(&file)], &stop, &mut |progress| match progress {
                Progress::Waits { .. } => {
                    let stop = stop.clone();
                    std::thread::spawn(move || {
                        std::thread::sleep(Duration::from_millis(100));
                        stop.store(true, Ordering::Release);
                    });
                    came = Some(Instant::now());
                }
                Progress::Kept { have, .. } => stopped = Some(have),
                _ => {}
            });
        assert!(matches!(ended, Err(FetchError::Stopped)), "{ended:?}");
        // A stop that did not end the wait would be waited out: a minute. The half of it is no
        // matter of the machine's load.
        assert!(came.unwrap().elapsed() < long / 2, "{:?}", came.unwrap().elapsed());
        assert_eq!(stopped, Some(if hangs { 600 } else { 300 }), "what came is kept, and said");
    }
}

#[test]
fn a_redirect_goes_to_allowed_hosts_alone() {
    let server = Server::start();
    let other = Server::start();
    let dir = Dir::new(scratch("redirect"));
    let (file, data) = file("model.gguf", 100, 9);
    other.add(&SOURCE, &file, &data);
    let path = path_of(&SOURCE, &file);
    for to in [
        format!("{}{path}", other.origin),
        "https://example.org/model.gguf".to_owned(),
        "//example.org/model.gguf".to_owned(),
        "ftp://example.org/model.gguf".to_owned(),
        String::new(),
    ] {
        server.then([Act::Redirect(to.clone(), vec![])]);
        let error = get(&server, &dir, &[copy(&file)]).unwrap_err();
        assert!(matches!(error, FetchError::Redirect { .. }), "{to}: {error}");
    }
    assert_eq!(other.requests(), Vec::<String>::new(), "it was never asked");
    assert_eq!(server.requests().len(), 5, "a refused redirect is not tried again");

    // A path is one of the same host; five redirects are followed, the sixth is not.
    server.add(&SOURCE, &file, &data);
    server.then(vec![Act::Redirect(path.clone(), vec![]); 5]);
    get(&server, &dir, &[copy(&file)]).unwrap();
    std::fs::remove_file(dir.path(&SOURCE, &file)).unwrap();
    server.then(vec![Act::Redirect(path, vec![]); 6]);
    let error = get(&server, &dir, &[copy(&file)]).unwrap_err();
    assert!(error.to_string().contains("more than 5 redirects"), "{error}");
}

#[test]
fn another_file_under_the_name_ends_it_before_a_byte_is_read() {
    let server = Server::start();
    let dir = Dir::new(scratch("another"));
    let (file, data) = file("model.gguf", 100, 10);
    server.add(&SOURCE, &file, &data);
    let to = path_of(&SOURCE, &file);
    let zeros = format!("\"{}\"", "0".repeat(64));
    for (headers, says) in [
        (vec![header("x-linked-size", "101")], "the size 101, not 100"),
        (vec![header("x-linked-etag", &zeros)], "the sha256 000"),
        (vec![header("x-repo-commit", "ffff")], "the revision ffff, not 0123abcd"),
    ] {
        server.then([Act::Redirect(to.clone(), headers)]);
        let error = get(&server, &dir, &[copy(&file)]).unwrap_err();
        assert!(matches!(error, FetchError::AnotherFile { .. }), "{error}");
        assert!(error.to_string().contains(says), "{error}");
        assert_eq!(server.requests().len(), 1);
    }
    // The same of a size that the bytes themselves say.
    server.put(&to, &data[..60]);
    let error = get(&server, &dir, &[copy(&file)]).unwrap_err();
    assert!(error.to_string().contains("60 bytes, not 100"), "{error}");
    server.then([Act::Whole]);
    let error = get(&server, &dir, &[copy(&file)]).unwrap_err();
    assert!(error.to_string().contains("60 bytes, not 100"), "{error}");
    // What the table names goes through.
    server.put(&to, &data);
    let etag = format!("\"{}\"", file.sha256);
    let headers = vec![
        header("x-linked-size", "100"),
        header("x-linked-etag", &etag),
        header("x-repo-commit", SOURCE.revision),
    ];
    server.then([Act::Redirect(to, headers)]);
    get(&server, &dir, &[copy(&file)]).unwrap();
}

#[test]
fn a_status_ends_it_or_is_waited_out() {
    let server = Server::start();
    let dir = Dir::new(scratch("status"));
    let (file, data) = file("model.gguf", 100, 11);
    server.add(&SOURCE, &file, &data);
    for status in [401, 403, 404, 410] {
        server.then([Act::Status(status, vec![])]);
        let error = get(&server, &dir, &[copy(&file)]).unwrap_err();
        assert!(matches!(error, FetchError::Status { status: s, .. } if s == status), "{error}");
        assert!(error.to_string().contains("model.gguf"), "{error}");
        assert_eq!(server.requests().len(), 1, "{status} is not tried again");
    }
    // The server names the wait; a wait longer than the longest is cut. A wait that was not would take
    // two minutes, far more than the half of them that the test is given on any machine.
    let after = |s: &str| vec![header("retry-after", s)];
    server.then([Act::Status(429, after("120")), Act::Status(503, after("0"))]);
    server.then([Act::Status(500, vec![]), Act::Serve]);
    let begun = Instant::now();
    let said = get(&server, &dir, &[copy(&file)]).unwrap();
    assert_eq!(said, ["begins at 0", "waits", "waits", "waits", "done with 100"]);
    assert!(begun.elapsed() < Duration::from_secs(60), "{:?}", begun.elapsed());
}

#[test]
fn a_server_without_ranges_is_read_from_the_start() {
    let server = Server::start();
    let dir = Dir::new(scratch("no-ranges"));
    let (file, data) = file("model.gguf", 2500, 12);
    server.add(&SOURCE, &file, &data);
    server.always(Act::Whole);
    assert_eq!(get(&server, &dir, &[copy(&file)]).unwrap(), ["begins at 0", "done with 2500"]);
    assert_eq!(server.requests().len(), 1);
    std::fs::remove_file(dir.path(&SOURCE, &file)).unwrap();
    leave_part(&dir, &file, &data[..700], 700);
    get(&server, &dir, &[copy(&file)]).unwrap();
    assert_eq!(std::fs::read(dir.path(&SOURCE, &file)).unwrap(), data);
}

#[test]
fn a_range_that_is_refused_begins_the_download_again_once() {
    let server = Server::start();
    let dir = Dir::new(scratch("416"));
    let (file, data) = file("model.gguf", 1500, 13);
    server.add(&SOURCE, &file, &data);
    leave_part(&dir, &file, &data[..700], 700);
    server.then([Act::Status(416, vec![])]);
    get(&server, &dir, &[copy(&file)]).unwrap();
    assert_eq!(server.ranges(), ["bytes=700-1499", "bytes=0-999", "bytes=1000-1499"]);
    std::fs::remove_file(dir.path(&SOURCE, &file)).unwrap();
    server.then([Act::Status(416, vec![]), Act::Status(416, vec![])]);
    let error = get(&server, &dir, &[copy(&file)]).unwrap_err();
    assert!(matches!(error, FetchError::Status { status: 416, .. }), "{error}");
}

#[test]
fn five_failures_without_a_byte_end_it_and_a_byte_sets_the_count_back() {
    let server = Server::start();
    let dir = Dir::new(scratch("failures"));
    let (file, data) = file("model.gguf", 900, 14);
    server.add(&SOURCE, &file, &data);
    server.then(vec![Act::Cut(0); 5]);
    let error = get(&server, &dir, &[copy(&file)]).unwrap_err();
    assert!(matches!(error, FetchError::NoNetwork { .. }), "{error}");
    assert_eq!(server.requests().len(), 5);
    // Four without a byte, one with, three without: it goes on. (From a byte on a download is given
    // up on after its patience, a time; the patience here is no limit.)
    server.then(vec![Act::Cut(0); 4]);
    server.then([Act::Cut(10)]);
    server.then(vec![Act::Cut(0); 3]);
    let patient = Pace { patience: Duration::from_secs(60), ..pace() };
    get_with(&server, &dir, &[copy(&file)], patient).unwrap();
    assert_eq!(server.requests().len(), 9);
}

/// The client gives up on a request after its `answer` time (half a second in the tests' pace), and
/// tries again. The server hangs for far longer than that, so a fetch that ends is one that did not
/// wait for the hang's end; no time against the hang is measured, for a loaded machine only makes
/// the fetch slower. The fetch runs in a thread, so that a client without the timeout fails the test
/// after the generous wait below and does not wait for the hang for as long as it lasts.
#[test]
fn a_server_that_hangs_is_given_up_on() {
    const HANGS: Duration = Duration::from_secs(600);
    let server = Server::start();
    let dir = Dir::new(scratch("hang"));
    let (file, data) = file("model.gguf", 900, 15);
    server.add(&SOURCE, &file, &data);
    server.then([Act::Hang(HANGS), Act::Serve]);
    assert!(pace().answer < Duration::from_secs(1), "the hang is meant to be far longer");
    let (sender, receiver) = std::sync::mpsc::channel();
    let (at, files) = (server.clone(), [copy(&file)]);
    std::thread::spawn(move || {
        let _ = sender.send(get(&at, &dir, &files));
    });
    let said = receiver
        .recv_timeout(HANGS / 2)
        .expect("the client waited for the server that hangs instead of giving up on its request")
        .unwrap();
    assert_eq!(said, ["begins at 0", "waits", "done with 900"]);
    // The request that hung, and the second try for the same range.
    assert_eq!(server.ranges(), ["bytes=0-899", "bytes=0-899"]);
}

#[test]
fn without_the_network_it_names_the_file_and_where_to_place_it() {
    // A port nobody listens on.
    let port = std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port();
    let dir = Dir::new(scratch("no-network"));
    let (file, data) = file("model.gguf", 900, 16);
    let hub = Hub::at(&format!("http://127.0.0.1:{port}"), pace());
    let go = || fetch(&hub, &dir, &SOURCE, &[copy(&file)], &AtomicBool::new(false), &mut |_| {});
    let error = go().unwrap_err();
    assert!(matches!(error, FetchError::NoNetwork { .. }), "{error}");
    let said = error.to_string();
    assert!(said.contains(&hub.url(&SOURCE, &file)), "{said}");
    let path = dir.path(&SOURCE, &file);
    assert!(said.contains(&format!("place the file by hand as {}", path.display())), "{said}");
    // The file by hand: checked once, then it is as if it was fetched.
    std::fs::write(&path, &data).unwrap();
    assert_eq!(dir.kept(&SOURCE, &file), Kept::Unchecked);
    assert_eq!(go().unwrap(), [path]);
    assert_eq!(dir.kept(&SOURCE, &file), Kept::Ready);
}

/// A file nobody asked for: one try, and no longer than its limit, which the rate says long before
/// it is over. What came is kept, and whoever asks for the file goes on from it.
#[test]
fn a_file_nobody_asked_for_holds_nothing_up() {
    let server = Server::start();
    let dir = Dir::new(scratch("unasked"));
    let (file, data) = file("model.gguf", 5000, 18);
    server.add(&SOURCE, &file, &data);
    let limit = Duration::from_secs(20);
    let unasked = Hub::at(&server.origin, pace()).unasked(limit);
    let go = |hub: &Hub| {
        let begun = std::time::Instant::now();
        let none = AtomicBool::new(false);
        let found = fetch(hub, &dir, &SOURCE, &[copy(&file)], &none, &mut |_| {});
        (found, begun.elapsed())
    };
    // The host is not there for a moment: it is not asked again.
    server.then([Act::Status(503, Vec::new()), Act::Serve]);
    let (found, _) = go(&unasked);
    assert!(matches!(found, Err(FetchError::NoNetwork { .. })), "{found:?}");
    assert_eq!(server.requests().len(), 1);
    // 100 bytes a second: 50 s, which a second of it says.
    server.always(Act::Slow(10, Duration::from_millis(100)));
    let (found, took) = go(&unasked);
    let Err(error @ FetchError::TooSlow { .. }) = found else { panic!("{found:?}") };
    assert!(took < limit, "{took:?}");
    assert!(error.to_string().contains("take longer than the 20 s"), "{error}");
    let have = std::fs::metadata(dir.part(&SOURCE, &file)).unwrap().len();
    assert!(have > 0 && have < 5000, "{have}");
    server.requests();
    server.always(Act::Serve);
    assert!(go(&unasked).0.is_ok());
    assert!(server.ranges()[0].starts_with(&format!("bytes={have}-")));
}

#[test]
fn a_stop_ends_it_and_keeps_what_came() {
    let server = Server::start();
    let dir = Dir::new(scratch("stop"));
    let (file, data) = file("model.gguf", 5000, 17);
    server.add(&SOURCE, &file, &data);
    server.always(Act::Slow(100, Duration::from_millis(5)));
    let stop = AtomicBool::new(false);
    let hub = Hub::at(&server.origin, pace());
    let error = fetch(&hub, &dir, &SOURCE, &[copy(&file)], &stop, &mut |progress| {
        if let Progress::Goes { have, .. } = progress
            && have > 1500
        {
            stop.store(true, Ordering::Release);
        }
    });
    assert!(matches!(error, Err(FetchError::Stopped)), "{error:?}");
    let have = std::fs::read(dir.part(&SOURCE, &file)).unwrap();
    assert!(have.len() > 1500 && have.len() < 5000 && data.starts_with(&have));
    assert_eq!(dir.kept(&SOURCE, &file), Kept::Missing);
    server.always(Act::Serve);
    let said = get(&server, &dir, &[copy(&file)]).unwrap();
    assert_eq!(
        said,
        [format!("begins at {}", have.len()), format!("done with {}", 5000 - have.len())]
    );
}

#[test]
fn two_at_once_are_not_one_file() {
    let server = Server::start();
    let dir = Dir::new(scratch("busy"));
    let (file, data) = file("model.gguf", 900, 18);
    server.add(&SOURCE, &file, &data);
    let part = dir.part(&SOURCE, &file);
    std::fs::create_dir_all(part.parent().unwrap()).unwrap();
    let held = std::fs::File::create(&part).unwrap();
    held.lock().unwrap();
    let error = get(&server, &dir, &[copy(&file)]).unwrap_err();
    assert!(matches!(error, FetchError::Busy { .. }), "{error}");
    assert_eq!(server.requests(), Vec::<String>::new());
    drop(held);
    get(&server, &dir, &[copy(&file)]).unwrap();
}

#[test]
fn too_little_disk_is_refused_before_a_request() {
    const GIB: u64 = 1 << 30;
    let server = Server::start();
    let (one, one_data) = file("one.gguf", 3000, 19);
    let (two, two_data) = file("two.gguf", 2000, 20);
    server.add(&SOURCE, &one, &one_data);
    server.add(&SOURCE, &two, &two_data);
    let root = scratch("space");
    let files = [copy(&one), copy(&two)];
    let tight = Dir::with_free(&root, GIB + 4999);
    let error = get(&server, &tight, &files).unwrap_err();
    assert!(matches!(error, FetchError::Space { .. }), "{error}");
    let said = error.to_string();
    assert!(said.contains(&root.display().to_string()), "{said}");
    assert!(said.contains("4.9 KiB are needed with 1.00 GiB to spare"), "{said}");
    assert_eq!(server.requests(), Vec::<String>::new());
    // What a part holds is not needed again.
    leave_part(&tight, &one, &one_data[..1], 1);
    get(&server, &tight, &files).unwrap();
    // And what is there needs nothing.
    get(&server, &Dir::with_free(&root, 0), &files).unwrap();
}

#[test]
fn a_file_by_hand_is_checked_once_and_a_wrong_one_is_left() {
    let server = Server::start();
    let dir = Dir::new(scratch("hand"));
    let (file, data) = file("model.gguf", 900, 21);
    let path = dir.path(&SOURCE, &file);
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(&path, &data).unwrap();
    assert_eq!(get(&server, &dir, &[copy(&file)]).unwrap(), ["checking"]);
    assert_eq!(get(&server, &dir, &[copy(&file)]).unwrap(), Vec::<String>::new());

    // Changed since: it is checked again, and what is not the table's is left alone.
    let mut wrong = data.clone();
    wrong[5] ^= 1;
    std::thread::sleep(Duration::from_millis(20));
    std::fs::write(&path, &wrong).unwrap();
    assert_eq!(dir.kept(&SOURCE, &file), Kept::Unchecked);
    for bytes in [&wrong[..], &wrong[..899]] {
        std::fs::write(&path, bytes).unwrap();
        let error = get(&server, &dir, &[copy(&file)]).unwrap_err();
        assert!(matches!(error, FetchError::NotTheFile { .. }), "{error}");
        assert!(error.to_string().contains("move it away"), "{error}");
        assert_eq!(std::fs::read(&path).unwrap(), bytes, "it is not Ares's to delete");
    }
    assert_eq!(server.requests(), Vec::<String>::new());
}

/// Someone places a file under the name while its download runs: the error of an outage says where.
#[test]
fn a_file_placed_by_hand_while_its_download_runs_is_checked_and_not_replaced() {
    for wrong in [false, true] {
        let server = Server::start();
        let dir = Dir::new(scratch(if wrong { "placed-wrong" } else { "placed" }));
        let (file, data) = file("model.gguf", 5000, 24);
        server.add(&SOURCE, &file, &data);
        let path = dir.path(&SOURCE, &file);
        let mut placed = data.clone();
        placed[7] ^= u8::from(wrong);
        let hub = Hub::at(&server.origin, pace());
        let never = AtomicBool::new(false);
        let ended = fetch(&hub, &dir, &SOURCE, &[copy(&file)], &never, &mut |progress| {
            if matches!(progress, Progress::Goes { .. }) {
                std::fs::write(&path, &placed).unwrap();
            }
        });
        assert!(std::fs::read(&path).unwrap() == placed, "it is not Ares's to replace");
        if wrong {
            let error = ended.unwrap_err();
            assert!(matches!(error, FetchError::NotTheFile { .. }), "{error}");
            assert_ne!(dir.kept(&SOURCE, &file), Kept::Ready);
            // What came stays: once the other file is moved away, nothing is fetched again.
            assert!(!server.requests().is_empty());
            std::fs::remove_file(&path).unwrap();
            get(&server, &dir, &[copy(&file)]).unwrap();
            assert_eq!(server.requests(), Vec::<String>::new());
            assert!(std::fs::read(&path).unwrap() == data);
        } else {
            ended.unwrap();
        }
        assert_eq!(dir.kept(&SOURCE, &file), Kept::Ready);
        assert_eq!(names_in(&dir), ["model.gguf", "model.gguf.sha256"]);
    }
}

#[test]
fn a_crash_between_the_name_and_the_marker_heals() {
    let server = Server::start();
    let dir = Dir::new(scratch("crash"));
    let (file, data) = file("model.gguf", 900, 22);
    server.add(&SOURCE, &file, &data);
    get(&server, &dir, &[copy(&file)]).unwrap();
    let marker = dir.path(&SOURCE, &file).with_file_name("model.gguf.sha256");
    let text = std::fs::read_to_string(&marker).unwrap();
    assert!(text.starts_with(file.sha256), "{text}");
    for broken in [None, Some(""), Some("nonsense"), Some(file.sha256)] {
        match broken {
            None => std::fs::remove_file(&marker).unwrap(),
            Some(text) => std::fs::write(&marker, text).unwrap(),
        }
        assert_eq!(dir.kept(&SOURCE, &file), Kept::Unchecked);
        assert_eq!(get(&server, &dir, &[copy(&file)]).unwrap(), ["checking"]);
        assert_eq!(dir.kept(&SOURCE, &file), Kept::Ready);
    }
    assert_eq!(server.requests().len(), 1);
}

#[test]
fn bytes_that_are_there_under_another_name_are_linked() {
    let server = Server::start();
    let dir = Dir::new(scratch("link"));
    let (first, data) = file("A/model-00003-of-00003.gguf", 900, 23);
    let (second, _) = file("B/model-00003-of-00003.gguf", 900, 23);
    server.add(&SOURCE, &first, &data);
    get(&server, &dir, &[copy(&first)]).unwrap();
    server.requests();
    // Nothing free: a link takes none.
    let full = Dir::with_free(dir.root(), 0);
    assert_eq!(get(&server, &full, &[copy(&second)]).unwrap(), ["linked"]);
    assert_eq!(server.requests(), Vec::<String>::new());
    assert_eq!(std::fs::read(dir.path(&SOURCE, &second)).unwrap(), data);
    assert_eq!(dir.kept(&SOURCE, &second), Kept::Ready);
    assert_eq!(dir.kept(&SOURCE, &first), Kept::Ready);
    // One that changed since its marker is nobody's source.
    let (third, third_data) = file("C/model-00003-of-00003.gguf", 900, 23);
    server.add(&SOURCE, &third, &third_data);
    std::thread::sleep(Duration::from_millis(20));
    std::fs::write(dir.path(&SOURCE, &first), &data[..10]).unwrap();
    assert_eq!(get(&server, &dir, &[copy(&third)]).unwrap(), ["begins at 0", "done with 900"]);
}

#[test]
fn a_directory_that_cannot_be_written_is_an_error_with_its_path() {
    let server = Server::start();
    let root = scratch("not-a-directory");
    std::fs::write(root.join("someone"), b"a file in the way").unwrap();
    let (file, _) = file("model.gguf", 100, 24);
    let error = get(&server, &Dir::new(&root), &[file]).unwrap_err();
    assert!(matches!(error, FetchError::Io { .. }), "{error}");
    assert!(error.to_string().contains("someone"), "{error}");
}

/// A file of an older revision that the table takes too (`File::older`): one fetched when the table
/// named it is ready as it is, one placed by hand is checked once, and other bytes are still not
/// the file. Nothing is fetched for either.
#[test]
fn a_file_of_an_older_revision_the_table_takes_is_kept() {
    let server = Server::start();
    let dir = Dir::new(scratch("older"));
    let (before, data) = file("model.gguf", 900, 31);
    let (now, _) = file("model.gguf", 900, 32);
    server.add(&SOURCE, &before, &data);
    // The table of the time fetched it.
    get(&server, &dir, &[copy(&before)]).unwrap();
    server.requests();
    let older: &'static [&'static str] = Box::leak(Box::new([before.sha256]));
    let table = File { older, ..copy(&now) };
    assert_eq!(dir.kept(&SOURCE, &table), Kept::Ready);
    assert_eq!(get(&server, &dir, &[copy(&table)]).unwrap(), Vec::<String>::new());
    // Without its marker it is checked once, and keeps the sha256 it has.
    let path = dir.path(&SOURCE, &table);
    std::fs::remove_file(path.with_extension("gguf.sha256")).unwrap();
    assert_eq!(dir.kept(&SOURCE, &table), Kept::Unchecked);
    assert_eq!(get(&server, &dir, &[copy(&table)]).unwrap(), ["checking"]);
    assert_eq!(get(&server, &dir, &[copy(&table)]).unwrap(), Vec::<String>::new());
    let marker = std::fs::read_to_string(path.with_extension("gguf.sha256")).unwrap();
    assert!(marker.starts_with(before.sha256), "{marker}");
    // A table that takes no older file has it checked again, and refuses it.
    assert_eq!(dir.kept(&SOURCE, &now), Kept::Unchecked);
    let error = get(&server, &dir, &[copy(&now)]).unwrap_err();
    assert!(matches!(error, FetchError::NotTheFile { .. }), "{error}");
    assert_eq!(server.requests(), Vec::<String>::new());
}
