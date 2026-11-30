//! Downloads against a server of the test: no network.

mod common;

use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use ares_hub::client::Pace;
use ares_hub::{Dir, FetchError, File, Hub, Kept, Progress, fetch};
use common::{Act, SOURCE, Server, file, pace, path_of, scratch};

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
        });
    })?;
    Ok(said)
}

fn copy(file: &File) -> File {
    File { path: file.path, bytes: file.bytes, sha256: file.sha256 }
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
    let part = dir.part(&SOURCE, &file);
    std::fs::create_dir_all(part.parent().unwrap()).unwrap();
    std::fs::write(&part, &data[..700]).unwrap();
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
    let part = dir.part(&SOURCE, &file);
    std::fs::create_dir_all(part.parent().unwrap()).unwrap();
    std::fs::write(&part, &data).unwrap();
    assert_eq!(get(&server, &dir, &[copy(&file)]).unwrap(), ["begins at 500", "done with 0"]);
    assert_eq!(server.requests(), Vec::<String>::new());

    std::fs::remove_file(dir.path(&SOURCE, &file)).unwrap();
    std::fs::write(&part, vec![0; 900]).unwrap();
    assert_eq!(get(&server, &dir, &[copy(&file)]).unwrap(), ["begins at 0", "done with 500"]);
}

#[test]
fn a_part_of_another_sha256_is_not_continued() {
    let server = Server::start();
    let dir = Dir::new(scratch("other-part"));
    let (old, old_data) = file("model.gguf", 800, 6);
    let (new, data) = file("model.gguf", 800, 7);
    server.add(&SOURCE, &new, &data);
    let part = dir.part(&SOURCE, &old);
    std::fs::create_dir_all(part.parent().unwrap()).unwrap();
    std::fs::write(&part, &old_data[..400]).unwrap();
    assert_eq!(get(&server, &dir, &[copy(&new)]).unwrap(), ["begins at 0", "done with 800"]);
    assert!(!part.exists(), "nobody would ever go on with it");
    assert_eq!(std::fs::read(dir.path(&SOURCE, &new)).unwrap(), data);
}

#[test]
fn a_wrong_byte_leaves_nothing_a_load_would_use() {
    let server = Server::start();
    let dir = Dir::new(scratch("checksum"));
    let (file, data) = file("model.gguf", 2500, 8);
    server.add(&SOURCE, &file, &data);
    server.then([Act::Serve, Act::Flip(1500)]);
    let error = get(&server, &dir, &[copy(&file)]).unwrap_err();
    assert!(matches!(error, FetchError::Checksum { .. }), "{error}");
    let said = error.to_string();
    assert!(said.contains(file.sha256) && said.contains("deleted"), "{said}");
    assert_eq!(dir.kept(&SOURCE, &file), Kept::Missing);
    let repository = dir.repository(&SOURCE);
    let left: Vec<_> = std::fs::read_dir(repository).unwrap().flatten().collect();
    assert!(left.is_empty(), "{left:?}");
    // The next start fetches it from nothing.
    server.requests();
    assert_eq!(get(&server, &dir, &[copy(&file)]).unwrap(), ["begins at 0", "done with 2500"]);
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
    // The server names the wait; a wait longer than the longest is cut.
    let after = |s: &str| vec![header("retry-after", s)];
    server.then([Act::Status(429, after("3600")), Act::Status(503, after("0"))]);
    server.then([Act::Status(500, vec![]), Act::Serve]);
    let begun = Instant::now();
    let said = get(&server, &dir, &[copy(&file)]).unwrap();
    assert_eq!(said, ["begins at 0", "waits", "waits", "waits", "done with 100"]);
    assert!(begun.elapsed() < Duration::from_secs(5));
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
    std::fs::write(dir.part(&SOURCE, &file), &data[..700]).unwrap();
    get(&server, &dir, &[copy(&file)]).unwrap();
    assert_eq!(std::fs::read(dir.path(&SOURCE, &file)).unwrap(), data);
}

#[test]
fn a_range_that_is_refused_begins_the_download_again_once() {
    let server = Server::start();
    let dir = Dir::new(scratch("416"));
    let (file, data) = file("model.gguf", 1500, 13);
    server.add(&SOURCE, &file, &data);
    let part = dir.part(&SOURCE, &file);
    std::fs::create_dir_all(part.parent().unwrap()).unwrap();
    std::fs::write(&part, &data[..700]).unwrap();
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
    // Four without a byte, one with, four without: it goes on.
    server.then(vec![Act::Cut(0); 4]);
    server.then([Act::Cut(10)]);
    server.then(vec![Act::Cut(0); 3]);
    get(&server, &dir, &[copy(&file)]).unwrap();
    assert_eq!(server.requests().len(), 9);
}

#[test]
fn a_server_that_hangs_is_given_up_on() {
    let server = Server::start();
    let dir = Dir::new(scratch("hang"));
    let (file, data) = file("model.gguf", 900, 15);
    server.add(&SOURCE, &file, &data);
    server.then([Act::Hang(Duration::from_secs(3)), Act::Serve]);
    let begun = Instant::now();
    assert_eq!(
        get(&server, &dir, &[copy(&file)]).unwrap(),
        ["begins at 0", "waits", "done with 900"]
    );
    assert!(begun.elapsed() < Duration::from_secs(3), "{:?}", begun.elapsed());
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
    let part = tight.part(&SOURCE, &one);
    std::fs::create_dir_all(part.parent().unwrap()).unwrap();
    std::fs::write(&part, &one_data[..1]).unwrap();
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
