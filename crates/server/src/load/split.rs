//! Splits of the devices a load measured, kept next to the prompt cache's stores in
//! `<model>.split`: a mixture's placement over the devices, and a dense model's shares (#626).
//! The split is part of the prompt cache's fingerprint, so a load takes the one of the load
//! before and finds its store on the SSD.

use std::path::{Path, PathBuf};

use ares_model::mixture::MixtureGpu;

use super::join;

/// The file of the kept split of `model` in the prompt cache's directory `dir`.
pub(super) fn file(dir: &Path, model: &Path) -> PathBuf {
    let stem = model.file_stem().map_or_else(|| "model".into(), |s| s.to_string_lossy());
    dir.join(format!("{stem}.split"))
}

/// One device's identity for a key: its name and UUID, not its place alone, which another
/// card of the same name would share.
pub(super) fn identity<B: MixtureGpu>(device: &B::Device) -> String {
    let (name, uuid) = B::identity(device);
    let uuid: String = uuid.iter().map(|byte| format!("{byte:02x}")).collect();
    format!("{name} {uuid}")
}

/// The identity of each of `devices` in the load's order.
pub(super) fn identities<B: MixtureGpu>(devices: &[B::Device]) -> String {
    join(devices.iter().map(identity::<B>), ", ")
}

/// A kept split file's `key value` lines.
pub(super) struct Kept {
    file: PathBuf,
    lines: Vec<(String, String)>,
}

impl Kept {
    /// Reads the split of `model` in `dir`; `None` when there is no file. An unreadable or
    /// damaged file is logged and ignored, never an error.
    pub(super) fn read(dir: &Path, model: &Path) -> Option<Self> {
        let file = file(dir, model);
        let text = match std::fs::read_to_string(&file) {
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
        Some(Self { file, lines })
    }

    pub(super) fn file(&self) -> &Path {
        &self.file
    }

    /// The value of the `key value` line named `key`.
    pub(super) fn value(&self, key: &str) -> Option<&str> {
        self.lines.iter().find(|(name, _)| name == key).map(|(_, value)| value.as_str())
    }
}

/// Writes `text` as the split of `model` in `dir`. A file that cannot be written costs the next
/// load the measurement, which the log says.
pub(super) fn write(dir: &Path, model: &Path, text: &str) {
    let file = file(dir, model);
    if let Err(error) = std::fs::create_dir_all(dir).and_then(|()| std::fs::write(&file, text)) {
        tracing::warn!(
            "the split of the devices could not be kept in {} ({error}): the next load measures \
             its own, and the prompt cache's state on SSD of this one is not read there unless \
             the measurement is the same",
            file.display()
        );
    }
}
