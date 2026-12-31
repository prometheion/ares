//! Splits of the devices a load measured, kept next to the prompt cache's stores: a mixture's
//! placement over the devices in `<model>.split`, and a dense model's shares in
//! `<model>-<hash>.split`, one file per key (#626). The split is part of the prompt cache's
//! fingerprint, so a load takes the one of the load before and finds its store on the SSD.

use std::path::{Path, PathBuf};

use ares_model::mixture::MixtureGpu;

use super::join;

/// The stem of the split files of `model`.
fn stem(model: &Path) -> String {
    model.file_stem().map_or_else(|| "model".into(), |s| s.to_string_lossy().into_owned())
}

/// The file of the kept split of `model` in the prompt cache's directory `dir` (a mixture's).
pub(super) fn file(dir: &Path, model: &Path) -> PathBuf {
    dir.join(format!("{}.split", stem(model)))
}

/// The file of the kept dense split of `model` in `dir` for the key `key`: the stem and the
/// first 12 hexadecimal digits of the key's hash, so set-ups of one model file keep their own.
pub(super) fn keyed_file(dir: &Path, model: &Path, key: &str) -> PathBuf {
    let hash = super::drafters::hash_of(key);
    dir.join(format!("{}-{}.split", stem(model), &hash[..12]))
}

/// One device's identity for a key: its name and UUID, not its place alone, which another
/// card of the same name would share.
pub(super) fn identity<B: MixtureGpu>(device: &B::Device) -> String {
    let (name, uuid) = B::identity(device);
    let uuid: String = uuid.iter().map(|byte| format!("{byte:02x}")).collect();
    format!("{name} {uuid}")
}

/// The name of each of `devices` in the load's order: what a mixture's split file of 0.1.0
/// holds.
pub(super) fn names<B: MixtureGpu>(devices: &[B::Device]) -> String {
    join(devices.iter().map(|device| B::identity(device).0), ", ")
}

/// A kept split file's `key value` lines.
pub(super) struct Kept {
    file: PathBuf,
    lines: Vec<(String, String)>,
}

impl Kept {
    /// Reads the split file at `file`; `None` when there is none. An unreadable or damaged file
    /// is logged and ignored, never an error.
    pub(super) fn read(file: &Path) -> Option<Self> {
        let text = match std::fs::read_to_string(file) {
            Ok(text) => text,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return None,
            Err(error) => {
                tracing::warn!(
                    "the split kept in {} cannot be read ({error}): the load measures it anew",
                    file.display()
                );
                return None;
            }
        };
        let mut lines = Vec::new();
        for (number, line) in text.lines().enumerate() {
            let Some((key, value)) = line.split_once(' ') else {
                tracing::warn!(
                    "the split kept in {} is damaged at line {}: the load measures it anew",
                    file.display(),
                    number + 1
                );
                return None;
            };
            lines.push((key.to_owned(), value.trim().to_owned()));
        }
        Some(Self { file: file.to_path_buf(), lines })
    }

    pub(super) fn file(&self) -> &Path {
        &self.file
    }

    /// The value of the `key value` line named `key`.
    pub(super) fn value(&self, key: &str) -> Option<&str> {
        self.lines.iter().find(|(name, _)| name == key).map(|(_, value)| value.as_str())
    }
}

/// Writes `text` as the split file `file`. A file that cannot be written costs the next load
/// the measurement, which the log says.
pub(super) fn write(file: &Path, text: &str) {
    // Whole or not at all: another load may read the file meanwhile, and a cut list of shares
    // would still parse.
    let part = file.with_extension(format!("split-{}", std::process::id()));
    let written = file
        .parent()
        .map_or(Ok(()), std::fs::create_dir_all)
        .and_then(|()| std::fs::write(&part, text))
        .and_then(|()| std::fs::rename(&part, file));
    if let Err(error) = written {
        let _ = std::fs::remove_file(&part);
        tracing::warn!(
            "the split of the devices could not be kept in {} ({error}): the next load measures \
             its own, and the prompt cache's state on SSD of this one is not read there unless \
             the measurement is the same",
            file.display()
        );
    }
}
