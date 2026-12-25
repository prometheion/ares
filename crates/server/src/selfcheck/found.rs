//! The models of the self-check: found in the directories and files the user
//! names and in the models directory, below them too, told apart by what their
//! GGUF metadata says, not by their names. Nothing is fetched: the correctness
//! run uses the synthetic `qwen35` model.
//!
//! The check knows three models (Qwen3.8 27B, Qwen3.8 Flash-Next and Qwen4
//! 35B-A3B) and Flash-Next's MTP block in a file of its own (Qwen4 35B-A3B
//! carries its block in every quant). Of
//! several files of one model, the files the documentation names come first
//! in its order, then the others, the largest first: the first that loads is
//! the one measured.

use std::collections::HashSet;
use std::path::{Path, PathBuf};

use ares_model::architectures;
use serde::Serialize;

use crate::recommend::Recommendation;

/// How far below a directory that is named the search looks: as deep as the models directory keeps
/// the parts of a split model (`unsloth/<repository>/<quant>/`), and one more.
const DEPTH: usize = 4;

/// The most directories one place is searched in, so that a place such as a home directory ends.
const MOST_DIRECTORIES: usize = 10_000;

/// The models the self-check runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum Role {
    /// Qwen3.8 27B: `qwen35`, 64 blocks of width 5120.
    Dense,
    /// Qwen3.8 Flash-Next: `qwen4exp`, 48 layers of width 2560.
    FlashNext,
    /// Flash-Next's MTP block in a file of its own: `qwen4exp-mtp` as Strata packs it, or
    /// `qwen4exp` with the block alone as its last layer (unsloth's MTP file, and the drafters Ares
    /// writes of it).
    FlashNextDrafter,
    /// Qwen4 35B-A3B: `qwen4exp`, 40 layers of width 2048 (its MTP block, which every quant
    /// carries, not counted).
    Qwen4,
}

impl Role {
    pub const ALL: [Role; 4] = [Role::Dense, Role::FlashNext, Role::FlashNextDrafter, Role::Qwen4];

    /// The model's name in a report.
    pub fn name(self) -> &'static str {
        match self {
            Role::Dense => "Qwen3.8 27B",
            Role::FlashNext => "Qwen3.8 Flash-Next",
            Role::FlashNextDrafter => "Qwen3.8 Flash-Next MTP block",
            Role::Qwen4 => "Qwen4 35B-A3B",
        }
    }

    /// The files the documentation names for it, first the one to download.
    pub fn known(self) -> &'static [&'static str] {
        match self {
            Role::Dense => &["Qwen3.8-27B-UD-Q4_K_S.gguf", "Qwen3.8-27B-UD-IQ2_XXS.gguf"],
            Role::FlashNext => &[
                "Qwen3.8-Flash-Next-UD-IQ2_XS-00001-of-00003.gguf",
                "Qwen3.8-Flash-Next-UD-Q3_K_XL-00001-of-00004.gguf",
            ],
            Role::FlashNextDrafter => &["mtp-Qwen3.8-Flash-Next-Q4_K_M.gguf"],
            Role::Qwen4 => &[
                "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf",
                "Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf",
            ],
        }
    }

    /// The model by name that the role is, in the source table (what `--model` takes); the MTP
    /// block is none.
    pub fn by_name(self) -> Option<&'static ares_hub::table::Named> {
        ares_hub::table::models().iter().find(|named| named.title == self.name())
    }

    /// Where to get it.
    pub fn source(self) -> &'static str {
        match self {
            Role::Dense => "https://huggingface.co/unsloth/Qwen3.8-27B-GGUF",
            Role::FlashNext | Role::FlashNextDrafter => {
                "https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF"
            }
            Role::Qwen4 => "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF",
        }
    }

    /// The layers and the width of the model, by which its files are told from those of the other
    /// models of its architecture (the source table names it, [`Role::by_name`]).
    fn sizes(self) -> Option<(u64, u64)> {
        match self {
            Role::Dense => Some((64, 5120)),
            Role::FlashNext => Some((48, 2560)),
            Role::Qwen4 => Some((40, 2048)),
            Role::FlashNextDrafter => None,
        }
    }

    /// Whether a model of the role is dense.
    fn is_dense(self) -> bool {
        self == Role::Dense
    }

    /// The role of a file of the model's `architecture`, from its metadata: its layers, and its
    /// width where the file gives one (the MTP drafters Ares writes, `ares_model::drafters`, give
    /// none). A `dense` file (a dense feed-forward width and no experts) is no mixture, whatever
    /// its layers and width: a dense Qwen4 of the 35B's widths has 40 layers of 2048 too.
    fn of(architecture: &str, blocks: u64, width: Option<u64>, dense: bool) -> Option<Role> {
        Role::ALL.into_iter().find(|role| {
            role.by_name().is_some_and(|named| named.architecture == architecture)
                && (role.is_dense() || !dense)
                && role.sizes().is_some_and(|(layers, wide)| {
                    layers == blocks && width.is_none_or(|width| width == wide)
                })
        })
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

/// The first file of `role` to download: of a model by name that of the quant recommended for the
/// machine (`recommendations`), none where no quant is; else the file the documentation names.
pub fn download(role: Role, recommendations: &[Recommendation]) -> Option<&'static str> {
    let Some(named) = role.by_name() else { return Some(role.known()[0]) };
    let quant = recommendations.iter().find(|found| found.model == named.name)?.quant?;
    named.quant(quant).map(|quant| quant.files[0].path)
}

/// What to do about a model that is missing, in a clause: the quant recommended for this machine and
/// the ways to get it by name (`ares setup`, `--model` with `--quant`), not a fixed file.
pub fn how_to_get(role: Role, recommendations: &[Recommendation]) -> String {
    let Some(named) = role.by_name() else {
        return format!("download {} from {}", role.known()[0], role.source());
    };
    match recommendations.iter().find(|found| found.model == named.name) {
        Some(Recommendation { quant: Some(quant), .. }) => format!(
            "run `ares setup`, or serve it with `--model {} --quant {quant}`, the quant recommended here; the files come from {}",
            named.name,
            role.source()
        ),
        Some(Recommendation { why, .. }) => {
            format!("no quant of {} is recommended here: {why}", named.name)
        }
        None => format!(
            "run `ares setup`, or serve it with `--model {}`; the files are at {}",
            named.name,
            role.source()
        ),
    }
}

/// Looks at every `.gguf` in `places`: files, and directories with what is
/// below them (four levels; hidden directories are passed over, and each
/// directory is searched once, however it is reached).
pub fn search(places: &[PathBuf]) -> Found {
    let mut found = Found::default();
    let mut files = Vec::new();
    let mut seen = HashSet::new();
    for place in places {
        if place.is_dir() {
            let mut walk = Walk {
                files: &mut files,
                found: &mut found,
                seen: &mut seen,
                left: MOST_DIRECTORIES,
            };
            walk.dir(place, DEPTH);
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

/// A search below one place.
struct Walk<'a> {
    files: &'a mut Vec<PathBuf>,
    found: &'a mut Found,
    /// The directories searched, as their real paths.
    seen: &'a mut HashSet<PathBuf>,
    /// How many more directories may be searched.
    left: usize,
}

impl Walk<'_> {
    fn dir(&mut self, dir: &Path, depth: usize) {
        let real = std::fs::canonicalize(dir).unwrap_or_else(|_| dir.to_owned());
        if !self.seen.insert(real) {
            return;
        }
        if self.left == 0 {
            let said =
                format!("{}: not searched, {MOST_DIRECTORIES} directories were", dir.display());
            self.found.passed_over.push(said);
            return;
        }
        self.left -= 1;
        let entries = match std::fs::read_dir(dir) {
            Ok(entries) => entries,
            Err(error) => {
                self.found.passed_over.push(format!("{}: {error}", dir.display()));
                return;
            }
        };
        let mut entries: Vec<PathBuf> = entries.flatten().map(|entry| entry.path()).collect();
        entries.sort();
        for path in entries {
            let hidden =
                path.file_name().is_some_and(|name| name.to_string_lossy().starts_with('.'));
            if path.is_dir() {
                if depth > 0 && !hidden {
                    self.dir(&path, depth - 1);
                }
            } else if path.is_file() && path.extension().is_some_and(|e| e == "gguf") {
                self.files.push(path);
            }
        }
    }
}

fn look(file: &Path) -> Result<Option<Candidate>, String> {
    let gguf = ares_gguf::Gguf::open(file).map_err(|e| e.to_string())?;
    let Some(architecture) = gguf.architecture() else { return Ok(None) };
    let architecture = architecture.to_owned();
    // The count of blocks holds the MTP block of a file that carries one.
    let nextn = gguf.u64(&format!("{architecture}.nextn_predict_layers")).unwrap_or(0);
    let blocks = gguf.u64(&format!("{architecture}.block_count")).map(|n| n.saturating_sub(nextn));
    let width = gguf.u64(&format!("{architecture}.embedding_length"));
    // A dense file of the architecture: a feed-forward width and no experts.
    let key = |what: &str| format!("{architecture}.{what}");
    let has = |what: &str| gguf.raw_metadata().any(|(k, _, _)| k == key(what));
    let dense = has("feed_forward_length") && !has("expert_count");
    // A model's MTP block alone, under an architecture of its own (as Strata packs Flash-Next's)
    // or under the model's (unsloth's MTP file, and the drafters Ares writes into
    // `<models-dir>/drafters/`), is the drafter, not the model.
    let block = architectures::of_block(&gguf).filter(|(_, block)| (block.is_file)(&gguf));
    let packed = |role: &Role| {
        block.is_some_and(|(model, block)| {
            block.name == architecture
                && role.by_name().is_some_and(|named| named.architecture == model.name)
        })
    };
    let role = match blocks.and_then(|n| Role::of(&architecture, n, width, dense)) {
        Some(role) if block.is_none() => role,
        Some(Role::FlashNext) => Role::FlashNextDrafter,
        // Qwen4 35B-A3B's block alone: every quant carries the block it drafts with.
        Some(_) => return Ok(None),
        None if packed(&Role::FlashNext) => Role::FlashNextDrafter,
        None => return Ok(None),
    };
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
        let mut big = model("qwen35", 64, 5120);
        big = big.tensor_f32("y", &[4096], &[0.0; 4096]);
        big.write(dir.join("other-27b.gguf")).unwrap();
        model("qwen35", 64, 5120).write(dir.join("Qwen3.8-27B-UD-IQ2_XXS.gguf")).unwrap();
        // A file with its MTP block counts it among its blocks.
        model("qwen35", 65, 5120)
            .u32("qwen35.nextn_predict_layers", 1)
            .write(dir.join("Qwen3.8-27B-UD-Q4_K_S.gguf"))
            .unwrap();
        // Its block alone under the model's architecture, as Hugging Face has it: no model.
        model("qwen35", 65, 5120)
            .u32("qwen35.nextn_predict_layers", 1)
            .tensor_f32("blk.64.nextn.eh_proj.weight", &[4], &[0.0; 4])
            .write(dir.join("mtp-Qwen3.8-27B.gguf"))
            .unwrap();
        model("llama", 32, 4096).write(dir.join("llama.gguf")).unwrap();
        // Flash-Next, and its MTP block alone under the model's architecture: as unsloth ships it
        // (with the model's width), as Ares writes its drafters (the metadata `Full::mtp` writes:
        // no width), and as Strata packs it.
        Builder::new()
            .str("general.architecture", "qwen4exp")
            .u32("qwen4exp.block_count", 48)
            .u32("qwen4exp.embedding_length", 2560)
            .tensor_f32("blk.0.hc_attn_norm.weight", &[4], &[0.0; 4])
            .write(dir.join("flash.gguf"))
            .unwrap();
        std::fs::create_dir_all(dir.join("drafters")).unwrap();
        Builder::new()
            .str("general.architecture", "qwen4exp")
            .u32("qwen4exp.block_count", 49)
            .u32("qwen4exp.embedding_length", 2560)
            .u32("qwen4exp.nextn_predict_layers", 1)
            .tensor_f32("blk.48.nextn.eh_proj.weight", &[4], &[0.0; 4])
            .write(dir.join("mtp-Qwen3.8-Flash-Next-Q4_K_M.gguf"))
            .unwrap();
        Builder::new()
            .str("general.architecture", "qwen4exp")
            .u32("qwen4exp.block_count", 49)
            .u32("qwen4exp.nextn_predict_layers", 1)
            .tensor_f32("blk.48.nextn.eh_proj.weight", &[4], &[0.0; 4])
            .write(dir.join("drafters/0123-mtp-unsloth-q4.gguf"))
            .unwrap();
        // Qwen4 35B-A3B with the block it carries, and its block alone, which is no role.
        let qwen4 = |file: &str, model: bool| {
            let builder = Builder::new()
                .str("general.architecture", "qwen4exp")
                .u32("qwen4exp.block_count", 41)
                .u32("qwen4exp.embedding_length", 2048)
                .u32("qwen4exp.nextn_predict_layers", 1)
                .tensor_f32("blk.40.nextn.eh_proj.weight", &[4], &[0.0; 4]);
            let builder = match model {
                true => builder.tensor_f32("blk.0.hc_attn_norm.weight", &[4], &[0.0; 4]),
                false => builder,
            };
            builder.write(dir.join(file)).unwrap();
        };
        qwen4("Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf", true);
        qwen4("mtp-Qwen4-35B-A3B-Q8_0.gguf", false);
        // A dense Qwen4 of the 35B's widths (`ares_model::qwen4exp::synthetic::Shape::dense_35b`):
        // 40 layers of 2048, a feed-forward width and no experts. No role.
        Builder::new()
            .str("general.architecture", "qwen4exp")
            .u32("qwen4exp.block_count", 40)
            .u32("qwen4exp.embedding_length", 2048)
            .u32("qwen4exp.feed_forward_length", 6144)
            .tensor_f32("blk.0.hc_attn_norm.weight", &[4], &[0.0; 4])
            .write(dir.join("dense-qwen4.gguf"))
            .unwrap();
        // A drafter Ares wrote of it: no width either.
        Builder::new()
            .str("general.architecture", "qwen4exp")
            .u32("qwen4exp.block_count", 41)
            .u32("qwen4exp.nextn_predict_layers", 1)
            .tensor_f32("blk.40.nextn.eh_proj.weight", &[4], &[0.0; 4])
            .write(dir.join("drafters/4567-mtp-4567-q4.gguf"))
            .unwrap();
        Builder::new()
            .str("general.architecture", "qwen4exp-mtp")
            .tensor_f32("mtp.fc_embedding.weight", &[4], &[0.0; 4])
            .write(dir.join("packed.gguf"))
            .unwrap();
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
        assert_eq!(
            names(Role::Dense),
            ["Qwen3.8-27B-UD-Q4_K_S.gguf", "Qwen3.8-27B-UD-IQ2_XXS.gguf", "other-27b.gguf"]
        );
        assert_eq!(names(Role::FlashNext), ["flash.gguf"]);
        assert_eq!(names(Role::Qwen4), ["Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf"]);
        let mut drafters = names(Role::FlashNextDrafter);
        drafters.sort();
        assert_eq!(
            drafters,
            ["0123-mtp-unsloth-q4.gguf", "mtp-Qwen3.8-Flash-Next-Q4_K_M.gguf", "packed.gguf"]
        );
        // The blocks of the 27B and of Qwen4 35B-A3B alone (its own file and the one Ares wrote)
        // and the dense Qwen4 are passed over with the broken files.
        assert_eq!(found.passed_over.len(), 7, "{:?}", found.passed_over);
        assert!(found.of(Role::Dense)[0].known && !found.of(Role::Dense)[2].known);
    }

    #[test]
    fn directories_are_searched_below_and_each_once() {
        let dir = std::env::temp_dir().join(format!("ares-found-below-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let dense = || {
            Builder::new()
                .str("general.architecture", "qwen35")
                .u32("qwen35.block_count", 64)
                .u32("qwen35.embedding_length", 5120)
                .tensor_f32("x", &[4], &[0.0; 4])
        };
        for (below, name) in [
            ("unsloth/Qwen3.8-27B-GGUF", "a.gguf"),
            ("a/b/c/d", "four.gguf"),
            ("a/b/c/d/e", "five.gguf"),
            (".hidden", "h.gguf"),
        ] {
            std::fs::create_dir_all(dir.join(below)).unwrap();
            dense().write(dir.join(below).join(name)).unwrap();
        }
        // A link back up is no loop, and a place named twice is searched once.
        std::os::unix::fs::symlink(&dir, dir.join("a/b/up")).unwrap();
        let found = search(&[dir.clone(), dir.join("a")]);
        std::fs::remove_dir_all(&dir).unwrap();
        let names: Vec<String> = found
            .of(Role::Dense)
            .iter()
            .map(|c| c.path.file_name().unwrap().to_string_lossy().into())
            .collect();
        assert_eq!(names.len(), 2, "{names:?} {:?}", found.passed_over);
        assert!(names.contains(&"a.gguf".to_owned()) && names.contains(&"four.gguf".to_owned()));
    }
}
