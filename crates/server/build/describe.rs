//! What names a build of the server: the release tag where the source is the commit of a
//! release, else the commit, and the line `ares --version` prints from them. A checkout says
//! them through git ([`checkout`]), an archive git wrote through `archive.txt` beside this file
//! ([`archive`]).
//!
//! `build.rs` takes this file as a module, and so do the library's tests (both by `#[path]`), so
//! the calls of git the build makes are tested on real repositories.

use std::path::{Path, PathBuf};
use std::process::Command;

/// What a git checkout says about the build.
#[derive(Debug)]
pub struct Checkout {
    /// The short commit of HEAD.
    pub commit: String,
    /// `v<version>`, where HEAD carries the tag of the version Cargo builds. A tag of another
    /// version, or of another name, does not name the build.
    pub tag: Option<String>,
    /// The files whose change means another commit or another tag: HEAD, the branch's file,
    /// the log of HEAD, the packed refs and the directory of tags, as far as they exist (a path
    /// that does not exist would make Cargo run the build script every time).
    pub watched: Vec<PathBuf>,
}

/// The checkout `root` is the top of, or `None` where it is no checkout of its own (a tree
/// without `.git`, or one that lies inside some other repository).
pub fn checkout(root: &Path, version: &str) -> Option<Checkout> {
    let top = git(root, &["rev-parse", "--show-toplevel"])?;
    let same = |a: &Path, b: &Path| match (a.canonicalize(), b.canonicalize()) {
        (Ok(a), Ok(b)) => a == b,
        _ => false,
    };
    if !same(Path::new(&top), root) {
        return None;
    }
    let commit = git(root, &["rev-parse", "--short", "HEAD"])?;
    let wanted = format!("v{version}");
    // `--points-at` takes an annotated tag by the commit it points to, as a light one.
    let tag = git(root, &["tag", "--points-at", "HEAD", "--list", &wanted])
        .filter(|tags| tags.lines().any(|tag| tag == wanted))
        .map(|_| wanted);
    let mut names = vec![
        "HEAD".to_owned(),
        "logs/HEAD".to_owned(),
        "packed-refs".to_owned(),
        "refs/tags".into(),
    ];
    if let Some(branch) = git(root, &["symbolic-ref", "-q", "HEAD"]) {
        names.push(branch);
    }
    let watched = names
        .iter()
        .filter_map(|name| git(root, &["rev-parse", "--git-path", name]))
        .map(|path| root.join(path))
        .filter(|path| path.exists())
        .collect();
    Some(Checkout { commit, tag, watched })
}

/// The digits of the commit an archive names: git's shortest abbreviation, as GitHub shows a
/// commit. An archive holds the whole commit, since an abbreviation git made would grow with
/// the repository and change the archive of a release.
pub const ARCHIVE_COMMIT_DIGITS: usize = 7;

/// What `archive.txt` says in a tree `git archive` wrote.
#[derive(Debug, PartialEq, Eq)]
pub struct Archived {
    /// The commit, [`ARCHIVE_COMMIT_DIGITS`] long.
    pub commit: String,
    /// `v<version>`, where the commit carries the tag of the version Cargo builds.
    pub tag: Option<String>,
}

/// What `text`, the content of `archive.txt`, says about the commit of an archive: git fills in
/// the commit and the nearest release tag when it writes an archive of a commit (`export-subst`
/// in `.gitattributes` beside it), as GitHub does for the source archive of a release. `None`
/// for the file as it is in a checkout, or in a copy of one, which keeps its placeholders.
pub fn archive(text: &str, version: &str) -> Option<Archived> {
    let field = |name: &str| {
        text.lines().find_map(|line| line.strip_prefix(name)?.strip_prefix(':')).map(str::trim)
    };
    let commit = field("commit")?;
    if commit.len() < ARCHIVE_COMMIT_DIGITS || !commit.chars().all(|c| c.is_ascii_hexdigit()) {
        return None;
    }
    // git describes the commit by a tag of its own as the tag alone, and a later one as
    // `v0.1.0-3-g1a2b3c4`; a commit no tag precedes is empty.
    let wanted = format!("v{version}");
    let tag = field("describe").filter(|describe| *describe == wanted).map(|_| wanted);
    Some(Archived { commit: commit[..ARCHIVE_COMMIT_DIGITS].to_owned(), tag })
}

/// The line that names the build: `ares v0.1.0 (3f2a1bc, 2026-12-21)` for a release, `ares
/// 3f2a1bc (2026-12-21)` for any other commit.
pub fn build_info(tag: Option<&str>, commit: &str, date: &str) -> String {
    match tag {
        Some(tag) => format!("ares {tag} ({commit}, {date})"),
        None => format!("ares {commit} ({date})"),
    }
}

/// What `git` prints to `args` in `dir`, trimmed; `None` when it is not there, fails or prints
/// nothing.
fn git(dir: &Path, args: &[&str]) -> Option<String> {
    let output = Command::new("git").arg("-C").arg(dir).args(args).output().ok()?;
    if !output.status.success() {
        return None;
    }
    let text = String::from_utf8(output.stdout).ok()?.trim().to_owned();
    (!text.is_empty()).then_some(text)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ares_testing::temp::TempDir;

    /// git in `dir` without the machine's or the user's configuration (no signing, no hooks),
    /// as a fixed author.
    fn command(dir: &Path, args: &[&str]) -> Command {
        let mut command = Command::new("git");
        command
            .arg("-C")
            .arg(dir)
            .args(["-c", "user.name=Ares", "-c", "user.email=ares@example.invalid"])
            .args(["-c", "init.defaultBranch=main"])
            .args(args)
            .env("GIT_CONFIG_GLOBAL", "/dev/null")
            .env("GIT_CONFIG_NOSYSTEM", "1");
        command
    }

    fn run(dir: &Path, args: &[&str]) {
        let status = command(dir, args).status().unwrap();
        assert!(status.success(), "git {args:?}");
    }

    /// The text of `build/archive.txt` in the archive git writes of HEAD in `dir`.
    fn archived_text(dir: &Path) -> String {
        use std::io::Write;
        use std::process::Stdio;
        let tar = command(dir, &["archive", "--format=tar", "HEAD", "build/archive.txt"])
            .output()
            .unwrap();
        assert!(tar.status.success(), "{}", String::from_utf8_lossy(&tar.stderr));
        let mut child = Command::new("tar")
            .args(["-xOf", "-", "build/archive.txt"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        child.stdin.take().unwrap().write_all(&tar.stdout).unwrap();
        let out = child.wait_with_output().unwrap();
        assert!(out.status.success(), "tar");
        String::from_utf8(out.stdout).unwrap()
    }

    fn repository(tag: &str) -> TempDir {
        let dir = TempDir::new(tag);
        run(dir.path(), &["init", "-q"]);
        run(dir.path(), &["commit", "-q", "--allow-empty", "-m", "first"]);
        dir
    }

    #[test]
    fn a_commit_is_named_by_itself_and_a_release_by_its_tag() {
        let dir = repository("describe-tag");
        let plain = checkout(dir.path(), "0.1.0").unwrap();
        assert_eq!(plain.tag, None);
        assert!(plain.commit.len() >= 7, "{plain:?}");
        assert!(plain.commit.chars().all(|c| c.is_ascii_hexdigit()), "{plain:?}");
        assert!(plain.watched.iter().any(|path| path.ends_with("HEAD")), "{plain:?}");
        assert!(plain.watched.iter().any(|path| path.ends_with("refs/tags")), "{plain:?}");

        run(dir.path(), &["tag", "v0.1.0"]);
        let tagged = checkout(dir.path(), "0.1.0").unwrap();
        assert_eq!(tagged.tag.as_deref(), Some("v0.1.0"));
        assert_eq!(tagged.commit, plain.commit);

        // The tag of a release that is not this one, and a commit after the release.
        run(dir.path(), &["commit", "-q", "--allow-empty", "-m", "after"]);
        let after = checkout(dir.path(), "0.1.0").unwrap();
        assert_eq!(after.tag, None);
        assert_ne!(after.commit, plain.commit);
    }

    #[test]
    fn an_annotated_tag_names_its_commit() {
        let dir = repository("describe-annotated");
        run(dir.path(), &["tag", "-a", "-m", "Ares 0.2.0", "v0.2.0"]);
        assert_eq!(checkout(dir.path(), "0.2.0").unwrap().tag.as_deref(), Some("v0.2.0"));
    }

    #[test]
    fn only_the_tag_of_the_version_cargo_builds_names_the_build() {
        let dir = repository("describe-other");
        for other in ["v9.9.9", "0.1.0", "v0.1.0-test", "v0.1"] {
            run(dir.path(), &["tag", other]);
        }
        assert_eq!(checkout(dir.path(), "0.1.0").unwrap().tag, None);
    }

    #[test]
    fn a_tree_without_its_own_checkout_is_none() {
        let dir = repository("describe-inside");
        let inner = dir.path().join("crates");
        std::fs::create_dir_all(&inner).unwrap();
        assert!(checkout(&inner, "0.1.0").is_none());
        let bare = TempDir::new("describe-bare");
        assert!(checkout(bare.path(), "0.1.0").is_none());
    }

    /// GitHub's source archive of a release is `git archive` of its tag: a build of it names
    /// the release by the `archive.txt` git filled in, with this directory's attributes.
    #[test]
    fn an_archive_of_a_release_names_it() {
        let dir = repository("describe-archive");
        let build = dir.path().join("build");
        std::fs::create_dir_all(&build).unwrap();
        std::fs::write(build.join("archive.txt"), include_str!("archive.txt")).unwrap();
        std::fs::write(build.join(".gitattributes"), include_str!(".gitattributes")).unwrap();
        run(dir.path(), &["add", "build"]);
        run(dir.path(), &["commit", "-q", "-m", "the archive's names"]);
        let short = || git(dir.path(), &["rev-parse", "HEAD"]).unwrap()[..7].to_owned();

        // Before the release, and the file as a checkout has it.
        let before = archive(&archived_text(dir.path()), "0.1.0").unwrap();
        assert_eq!(before, Archived { commit: short(), tag: None });
        assert_eq!(archive(include_str!("archive.txt"), "0.1.0"), None);

        run(dir.path(), &["tag", "-a", "-m", "Ares 0.1.0", "v0.1.0"]);
        let release = archive(&archived_text(dir.path()), "0.1.0").unwrap();
        assert_eq!(release, Archived { commit: short(), tag: Some("v0.1.0".into()) });
        // The archive of the release is the same each time it is made.
        assert_eq!(archived_text(dir.path()), archived_text(dir.path()));
        // The tag of another version than Cargo's does not name it.
        assert_eq!(archive(&archived_text(dir.path()), "0.2.0").unwrap().tag, None);

        run(dir.path(), &["commit", "-q", "--allow-empty", "-m", "after"]);
        let after = archive(&archived_text(dir.path()), "0.1.0").unwrap();
        assert_eq!(after, Archived { commit: short(), tag: None });
        assert_ne!(after.commit, release.commit);
    }

    #[test]
    fn the_archive_file_is_read_by_its_fields() {
        let full = "0123456789abcdef0123456789abcdef01234567";
        let text = |describe: &str| format!("# a comment\ncommit: {full}\ndescribe: {describe}\n");
        let named =
            |tag: Option<&str>| Archived { commit: "0123456".into(), tag: tag.map(Into::into) };
        assert_eq!(archive(&text("v0.1.0"), "0.1.0"), Some(named(Some("v0.1.0"))));
        assert_eq!(archive(&text("v0.1.0-3-g0123456"), "0.1.0"), Some(named(None)));
        assert_eq!(archive(&text(""), "0.1.0"), Some(named(None)));
        assert_eq!(archive("commit: $Format:%H$\n", "0.1.0"), None);
        assert_eq!(archive("describe: v0.1.0\n", "0.1.0"), None);
    }

    #[test]
    fn the_line_names_the_tag_or_the_commit() {
        assert_eq!(
            build_info(Some("v0.1.0"), "3f2a1bc", "2026-12-21"),
            "ares v0.1.0 (3f2a1bc, 2026-12-21)"
        );
        assert_eq!(build_info(None, "3f2a1bc", "2026-12-21"), "ares 3f2a1bc (2026-12-21)");
    }
}
