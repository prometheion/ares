//! The preset file `ares setup` writes: one model by name with its quant, the models directory, and
//! the facts of the machine that were given. A file that is there is never changed.

use std::fs;
use std::io::{self, Write};
use std::path::{Path, PathBuf};

use ares_hub::{Named, Quant};

/// The options setup takes that go into the section of the model; `--ram`, the most RAM of the
/// server, goes into `[*]`.
const IN_SECTION: &[&str] = &["--devices"];

/// The text of the preset.
pub(super) fn text(
    header: &str,
    dir: &Path,
    named: &Named,
    quant: &Quant,
    given: &[(&'static str, String)],
) -> String {
    // The last of each holds, as on the command line.
    let last =
        |flag: &str| given.iter().rfind(|(given, _)| *given == flag).map(|(_, v)| v.as_str());
    let key = |flag: &str| flag.trim_start_matches('-').to_owned();
    let mut text = format!("# {header}\n[*]\nmodels-dir = {}\n", dir.display());
    if let Some(ram) = last("--ram") {
        text += &format!("ram = {ram}\n");
    }
    text += &format!("\n[{name}]\nmodel = {name}\nquant = {}\n", quant.name, name = named.name);
    if let Some(drafters) = drafters(named) {
        text += &format!("drafters = {drafters}\n");
    }
    text += "load-on-startup = true\n";
    for flag in IN_SECTION {
        if let Some(value) = last(flag) {
            text += &format!("{} = {value}\n", key(flag));
        }
    }
    text
}

/// The drafters of the preset: none where a load by name drafts with no drafter by default
/// (`Named::mtp_by_default`); else no key, so that the preset loads as the model by name does,
/// with the default and what it decides (a mixture's first load with a setup weighs its block).
pub(super) fn drafters(named: &Named) -> Option<&'static str> {
    (!named.mtp_by_default).then_some("none")
}

/// `ares.ini` in `dir`, or the first of `ares-2.ini`, `ares-3.ini`, ... that is not there.
pub(super) fn free_name(dir: &Path) -> PathBuf {
    (1..)
        .map(|n| match n {
            1 => dir.join("ares.ini"),
            n => dir.join(format!("ares-{n}.ini")),
        })
        .find(|path| fs::symlink_metadata(path).is_err())
        .unwrap_or_else(|| dir.join("ares.ini"))
}

/// Writes `text` as `path` whole or not at all: to a name of its own first, which then becomes
/// `path` by a link that fails where `path` is there (`AlreadyExists`).
pub(super) fn write_new(path: &Path, text: &str) -> io::Result<()> {
    let name = path.file_name().ok_or_else(|| io::Error::other("a file name is needed"))?;
    let temporary =
        path.with_file_name(format!(".{}.{}.new", name.to_string_lossy(), std::process::id()));
    let written = (|| {
        let mut file = fs::File::create_new(&temporary)?;
        file.write_all(text.as_bytes())?;
        file.sync_all()
    })();
    let linked = written.and_then(|()| fs::hard_link(&temporary, path));
    let _ = fs::remove_file(&temporary);
    linked?;
    if let Some(parent) = path.parent().filter(|parent| !parent.as_os_str().is_empty()) {
        fs::File::open(parent)?.sync_all()?;
    }
    Ok(())
}

/// `path` as a shell takes it: as it is, or in single quotes.
pub(super) fn quoted(path: &Path) -> String {
    let text = path.display().to_string();
    let plain = |c: char| c.is_ascii_alphanumeric() || "/._-+,:=@%".contains(c);
    match text.chars().all(plain) {
        true => text,
        false => format!("'{}'", text.replace('\'', r"'\''")),
    }
}
