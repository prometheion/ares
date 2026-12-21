//! What names a build of the server: the release tag where the source is the commit of a
//! release, else the commit, and the line `ares --version` prints from them.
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

    /// Runs git in `dir` without the machine's or the user's configuration (no signing, no
    /// hooks), as a fixed author.
    fn run(dir: &Path, args: &[&str]) {
        let status = Command::new("git")
            .arg("-C")
            .arg(dir)
            .args(["-c", "user.name=Ares", "-c", "user.email=ares@example.invalid"])
            .args(["-c", "init.defaultBranch=main"])
            .args(args)
            .env("GIT_CONFIG_GLOBAL", "/dev/null")
            .env("GIT_CONFIG_NOSYSTEM", "1")
            .status()
            .unwrap();
        assert!(status.success(), "git {args:?}");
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

    #[test]
    fn the_line_names_the_tag_or_the_commit() {
        assert_eq!(
            build_info(Some("v0.1.0"), "3f2a1bc", "2026-12-21"),
            "ares v0.1.0 (3f2a1bc, 2026-12-21)"
        );
        assert_eq!(build_info(None, "3f2a1bc", "2026-12-21"), "ares 3f2a1bc (2026-12-21)");
    }
}
