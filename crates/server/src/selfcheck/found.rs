//! The models of the self-check: found in the directories and files the user
//! names, told apart by what their GGUF metadata says, not by their names.
//!
//! The check knows three models (the small Qwen3.5 0.8B, Qwen3.8 27B and
//! Qwen3.8 Flash-Next) and Flash-Next's MTP block in a file of its own. Of
//! several files of one model, the files the documentation names come first
//! in its order, then the others, the largest first: the first that loads is
//! the one measured.

use std::path::{Path, PathBuf};

use serde::Serialize;

/// The models the self-check runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum Role {
    /// Qwen3.5 0.8B: `qwen35`, 24 blocks of width 1024 (an MTP block not
    /// counted).
    Small,
    /// Qwen3.8 27B: `qwen35`, 64 blocks of width 5120.
    Dense,
    /// Qwen3.8 Flash-Next: `qwen4exp`.
    FlashNext,
    /// Flash-Next's MTP block in a file of its own: `qwen4exp-mtp`.
    FlashNextDrafter,
}

impl Role {
    pub const ALL: [Role; 4] = [Role::Small, Role::Dense, Role::FlashNext, Role::FlashNextDrafter];

    /// The model's name in a report.
    pub fn name(self) -> &'static str {
        match self {
            Role::Small => "Qwen3.5 0.8B",
            Role::Dense => "Qwen3.8 27B",
            Role::FlashNext => "Qwen3.8 Flash-Next",
            Role::FlashNextDrafter => "Qwen3.8 Flash-Next MTP block",
        }
    }

    /// The files the documentation names for it, first the one to download.
    pub fn known(self) -> &'static [&'static str] {
        match self {
            Role::Small => &["Qwen3.5-0.8B-Q4_K_M.gguf"],
            Role::Dense => &["Qwen3.8-27B-UD-Q4_K_S.gguf", "Qwen3.8-27B-UD-IQ2_XXS.gguf"],
            Role::FlashNext => &[
                "Qwen3.8-Flash-Next-UD-IQ2_XS-00001-of-00003.gguf",
                "Qwen3.8-Flash-Next-UD-Q3_K_XL-00001-of-00004.gguf",
            ],
            Role::FlashNextDrafter => &["mtp-Qwen3.8-Flash-Next-Q4_K_M.gguf"],
        }
    }

    /// Where to get it.
    pub fn source(self) -> &'static str {
        match self {
            Role::Small => "https://huggingface.co/unsloth/Qwen3.5-0.8B-GGUF",
            Role::Dense => "https://huggingface.co/unsloth/Qwen3.8-27B-GGUF",
            Role::FlashNext | Role::FlashNextDrafter => {
                "https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF"
            }
        }
    }

    /// The role of a model file, from its metadata.
    fn of(architecture: &str, blocks: Option<u64>, width: Option<u64>) -> Option<Role> {
        match (architecture, blocks, width) {
            ("qwen35", Some(24), Some(1024)) => Some(Role::Small),
            ("qwen35", Some(64), Some(5120)) => Some(Role::Dense),
            ("qwen4exp", ..) => Some(Role::FlashNext),
            ("qwen4exp-mtp", ..) => Some(Role::FlashNextDrafter),
            _ => None,
        }
    }
}

/// A model file of a role.
#[derive(Debug, Clone, Serialize)]
pub struct Candidate {
    pub role: Role,
    /// The file, or the first part of a split model.
    pub path: PathBuf,
    /// All its parts together.
    pub bytes: u64,
    /// `general.file_type` (llama.cpp's numbering of the weight types).
    pub file_type: Option<u64>,
    /// Whether the documentation names this file.
    pub known: bool,
}

/// What the search found of each role.
#[derive(Debug, Clone, Default, Serialize)]
pub struct Found {
    pub candidates: Vec<Candidate>,
    /// Files that are GGUF but none of the roles, and files that could not
    /// be read, with why.
    pub passed_over: Vec<String>,
}

impl Found {
    /// The files of `role`, in the order they are tried.
    pub fn of(&self, role: Role) -> Vec<&Candidate> {
        let mut files: Vec<&Candidate> =
            self.candidates.iter().filter(|c| c.role == role).collect();
        let rank = |c: &Candidate| {
            let name = c.path.file_name().map(|n| n.to_string_lossy().into_owned());
            role.known().iter().position(|k| Some(*k) == name.as_deref()).unwrap_or(usize::MAX)
        };
        files.sort_by(|a, b| rank(a).cmp(&rank(b)).then(b.bytes.cmp(&a.bytes)));
        files
    }
}

/// Whether `name` is a part of a split model other than the first.
fn later_part(name: &str) -> bool {
    let Some(stem) = name.strip_suffix(".gguf") else { return false };
    let mut pieces = stem.rsplitn(3, '-');
    let (Some(_count), Some(of), Some(rest)) = (pieces.next(), pieces.next(), pieces.next()) else {
        return false;
    };
    of == "of"
        && rest
            .rsplit('-')
            .next()
            .and_then(|part| part.parse::<u32>().ok())
            .is_some_and(|part| part > 1)
}

/// Looks at every `.gguf` in `places` (directories, not searched below
/// their first level, and files).
pub fn search(places: &[PathBuf]) -> Found {
    let mut found = Found::default();
    let mut files = Vec::new();
    for place in places {
        if place.is_dir() {
            match std::fs::read_dir(place) {
                Ok(entries) => {
                    let mut entries: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
                    entries.sort();
                    files.extend(
                        entries
                            .into_iter()
                            .filter(|p| p.is_file() && p.extension().is_some_and(|e| e == "gguf")),
                    );
                }
                Err(error) => found.passed_over.push(format!("{}: {error}", place.display())),
            }
        } else if place.is_file() {
            files.push(place.clone());
        } else {
            found.passed_over.push(format!("{}: no such file or directory", place.display()));
        }
    }
    for file in files {
        let name = file.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        if later_part(&name) || found.candidates.iter().any(|c| c.path == file) {
            continue;
        }
        match look(&file) {
            Ok(Some(candidate)) => found.candidates.push(candidate),
            Ok(None) => {
                found.passed_over.push(format!("{}: not a model of the check", file.display()))
            }
            Err(why) => found.passed_over.push(format!("{}: {why}", file.display())),
        }
    }
    found
}

fn look(file: &Path) -> Result<Option<Candidate>, String> {
    let gguf = ares_gguf::Gguf::open(file).map_err(|e| e.to_string())?;
    let Some(architecture) = gguf.architecture() else { return Ok(None) };
    let architecture = architecture.to_owned();
    // The count of blocks holds the MTP block of a file that carries one.
    let nextn = gguf.u64(&format!("{architecture}.nextn_predict_layers")).unwrap_or(0);
    let blocks = gguf.u64(&format!("{architecture}.block_count")).map(|n| n.saturating_sub(nextn));
    let width = gguf.u64(&format!("{architecture}.embedding_length"));
    let Some(role) = Role::of(&architecture, blocks, width) else { return Ok(None) };
    let bytes = (0..gguf.n_parts())
        .map(|part| std::fs::metadata(gguf.path(part as u16)).map_or(0, |m| m.len()))
        .sum();
    let name = file.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    Ok(Some(Candidate {
        role,
        path: file.to_owned(),
        bytes,
        file_type: gguf.u64("general.file_type"),
        known: role.known().contains(&name.as_str()),
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use ares_gguf::GgufBuilder as Builder;

    #[test]
    fn later_parts_of_a_split_model_are_passed_over() {
        assert!(later_part("Qwen3.8-Flash-Next-UD-IQ2_XS-00002-of-00003.gguf"));
        assert!(!later_part("Qwen3.8-Flash-Next-UD-IQ2_XS-00001-of-00003.gguf"));
        assert!(!later_part("Qwen3.8-27B-UD-Q4_K_S.gguf"));
        assert!(!later_part("of-2.gguf"));
    }

    #[test]
    fn models_are_told_apart_by_their_metadata_and_ranked() {
        let dir = std::env::temp_dir().join(format!("ares-found-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let model = |arch: &str, blocks: u32, width: u32| {
            Builder::new()
                .str("general.architecture", arch)
                .u32(&format!("{arch}.block_count"), blocks)
                .u32(&format!("{arch}.embedding_length"), width)
                .tensor_f32("x", &[4], &[0.0; 4])
        };
        model("qwen35", 24, 1024).write(dir.join("small.gguf")).unwrap();
        let mut big = model("qwen35", 64, 5120);
        big = big.tensor_f32("y", &[4096], &[0.0; 4096]);
        big.write(dir.join("other-27b.gguf")).unwrap();
        model("qwen35", 64, 5120).write(dir.join("Qwen3.8-27B-UD-IQ2_XXS.gguf")).unwrap();
        // A file with its MTP block counts it among its blocks.
        model("qwen35", 65, 5120)
            .u32("qwen35.nextn_predict_layers", 1)
            .write(dir.join("Qwen3.8-27B-UD-Q4_K_S.gguf"))
            .unwrap();
        model("llama", 32, 4096).write(dir.join("llama.gguf")).unwrap();
        std::fs::write(dir.join("broken.gguf"), b"not a gguf").unwrap();
        std::fs::write(dir.join("notes.txt"), b"").unwrap();

        let found = search(&[dir.clone(), dir.join("missing")]);
        std::fs::remove_dir_all(&dir).unwrap();
        let names = |role| -> Vec<String> {
            found
                .of(role)
                .iter()
                .map(|c| c.path.file_name().unwrap().to_string_lossy().into())
                .collect()
        };
        assert_eq!(names(Role::Small), ["small.gguf"]);
        assert_eq!(
            names(Role::Dense),
            ["Qwen3.8-27B-UD-Q4_K_S.gguf", "Qwen3.8-27B-UD-IQ2_XXS.gguf", "other-27b.gguf"]
        );
        assert!(names(Role::FlashNext).is_empty());
        assert_eq!(found.passed_over.len(), 3, "{:?}", found.passed_over);
        assert!(found.of(Role::Dense)[0].known && !found.of(Role::Dense)[2].known);
    }
}
