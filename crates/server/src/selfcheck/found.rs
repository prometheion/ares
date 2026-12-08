//! The models of the self-check: found in the directories and files the user
//! names and in the models directory, below them too, told apart by what their
//! GGUF metadata says, not by their names. The 0.8B the correctness run needs is
//! fetched into the models directory when none is found (`small`).
//!
//! The check knows four models (the small Qwen3.5 0.8B, Qwen3.8 27B, Qwen3.8
//! Flash-Next and Qwen4 35B-A3B) and Flash-Next's MTP block in a file of its own
//! (Qwen4 35B-A3B carries its block in every quant). Of
//! several files of one model, the files the documentation names come first
//! in its order, then the others, the largest first: the first that loads is
//! the one measured.

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;

use ares_core::units::Bytes;
use ares_hub::{Dir, FetchError, Hub, Single};
use ares_model::qwen4exp::MtpWeights;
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
    /// Qwen3.5 0.8B: `qwen35`, 24 blocks of width 1024 (an MTP block not
    /// counted).
    Small,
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
    pub const ALL: [Role; 5] =
        [Role::Small, Role::Dense, Role::FlashNext, Role::FlashNextDrafter, Role::Qwen4];

    /// The model's name in a report.
    pub fn name(self) -> &'static str {
        match self {
            Role::Small => "Qwen3.5 0.8B",
            Role::Dense => "Qwen3.8 27B",
            Role::FlashNext => "Qwen3.8 Flash-Next",
            Role::FlashNextDrafter => "Qwen3.8 Flash-Next MTP block",
            Role::Qwen4 => "Qwen4 35B-A3B",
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
            Role::Qwen4 => &[
                "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf",
                "Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf",
            ],
        }
    }

    /// The model by name that the role is, in the source table (what `--model` takes); the small
    /// model and the MTP block are none.
    pub fn by_name(self) -> Option<&'static ares_hub::table::Named> {
        ares_hub::table::models().iter().find(|named| named.title == self.name())
    }

    /// Where to get it.
    pub fn source(self) -> &'static str {
        match self {
            Role::Small => "https://huggingface.co/unsloth/Qwen3.5-0.8B-GGUF",
            Role::Dense => "https://huggingface.co/unsloth/Qwen3.8-27B-GGUF",
            Role::FlashNext | Role::FlashNextDrafter => {
                "https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF"
            }
            Role::Qwen4 => "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF",
        }
    }

    /// The role of a model file, from its metadata. The two `qwen4exp` models are told apart by
    /// their layers, and by their width where the file gives one: the MTP drafters Ares writes
    /// (`ares_model::drafters`) give none. A dense `qwen4exp` file (a dense feed-forward width
    /// and no experts, `dense`) is neither of them, whatever its layers and width: a dense
    /// Qwen4 of the 35B's widths has 40 layers of 2048 too.
    fn of(
        architecture: &str,
        blocks: Option<u64>,
        width: Option<u64>,
        dense: bool,
    ) -> Option<Role> {
        match (architecture, blocks, width) {
            ("qwen35", Some(24), Some(1024)) => Some(Role::Small),
            ("qwen35", Some(64), Some(5120)) => Some(Role::Dense),
            ("qwen4exp", ..) if dense => None,
            ("qwen4exp", Some(48), None | Some(2560)) => Some(Role::FlashNext),
            ("qwen4exp", Some(40), None | Some(2048)) => Some(Role::Qwen4),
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

/// The 0.8B the correctness run holds the devices to: the first one `found`, else `reference`
/// fetched from `hub` into the models directory `dir`, where it is kept for the next check. Without a
/// hub (the tests of the binary), without the network, without room or with a wrong checksum, the
/// error says why and where to place the file by hand.
pub(crate) fn small(
    found: &Found,
    reference: &Single,
    dir: Option<&Dir>,
    hub: Option<&Hub>,
) -> Result<PathBuf, String> {
    if let Some(file) = found.of(Role::Small).first() {
        return Ok(file.path.clone());
    }
    let url = format!("https://huggingface.co/{}", reference.source.repository);
    let by_hand = match dir {
        Some(dir) => format!(
            "place {} of {url} as {}, or in a directory of --self-check-models",
            reference.file.path,
            dir.path(&reference.source, &reference.file).display()
        ),
        None => format!(
            "download {} from {url} into a directory of --self-check-models",
            reference.file.path
        ),
    };
    let (Some(dir), Some(hub)) = (dir, hub) else {
        return Err(format!("the 0.8B is missing: {by_hand}"));
    };
    let path = dir.path(&reference.source, &reference.file);
    tracing::info!(
        "the 0.8B is missing: fetching {} ({}) of {} at {}, sha256 checked, to {}; it is kept there \
         for the next check",
        reference.file.path,
        Bytes(reference.file.bytes),
        reference.source.repository,
        reference.source.revision,
        path.display()
    );
    let files = std::slice::from_ref(&reference.file);
    // Optional: without the network the check goes on, also where an earlier check left a part.
    let hub = hub.optional();
    match crate::load::fetch_files(&hub, dir, &reference.source, files, &AtomicBool::new(false)) {
        Ok(()) => Ok(path),
        Err(error @ (FetchError::NoNetwork { .. } | FetchError::Status { .. })) => {
            Err(format!("the 0.8B is missing and was not fetched: {error}"))
        }
        Err(error) => {
            Err(format!("the 0.8B is missing and was not fetched: {error}; or {by_hand}"))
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
    // Flash-Next's MTP block alone under the model's own architecture (unsloth's MTP file, and the
    // drafters Ares writes of it into `<models-dir>/drafters/`) is the drafter, not the model.
    let role = match Role::of(&architecture, blocks, width, dense) {
        Some(Role::FlashNext) if MtpWeights::is_block_file(&gguf) => Role::FlashNextDrafter,
        // Qwen4 35B-A3B's block alone: every quant carries the block it drafts with.
        Some(Role::Qwen4) if MtpWeights::is_block_file(&gguf) => return Ok(None),
        Some(role) => role,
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
        assert_eq!(names(Role::Small), ["small.gguf"]);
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
        // The block of Qwen4 35B-A3B alone (its own file and the one Ares wrote) and the dense
        // Qwen4 are passed over with the broken files.
        assert_eq!(found.passed_over.len(), 6, "{:?}", found.passed_over);
        assert!(found.of(Role::Dense)[0].known && !found.of(Role::Dense)[2].known);
    }

    #[test]
    fn directories_are_searched_below_and_each_once() {
        let dir = std::env::temp_dir().join(format!("ares-found-below-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let small = || {
            Builder::new()
                .str("general.architecture", "qwen35")
                .u32("qwen35.block_count", 24)
                .u32("qwen35.embedding_length", 1024)
                .tensor_f32("x", &[4], &[0.0; 4])
        };
        for (below, name) in [
            ("unsloth/Qwen3.5-0.8B-GGUF", "a.gguf"),
            ("a/b/c/d", "four.gguf"),
            ("a/b/c/d/e", "five.gguf"),
            (".hidden", "h.gguf"),
        ] {
            std::fs::create_dir_all(dir.join(below)).unwrap();
            small().write(dir.join(below).join(name)).unwrap();
        }
        // A link back up is no loop, and a place named twice is searched once.
        std::os::unix::fs::symlink(&dir, dir.join("a/b/up")).unwrap();
        let found = search(&[dir.clone(), dir.join("a")]);
        std::fs::remove_dir_all(&dir).unwrap();
        let names: Vec<String> = found
            .of(Role::Small)
            .iter()
            .map(|c| c.path.file_name().unwrap().to_string_lossy().into())
            .collect();
        assert_eq!(names.len(), 2, "{names:?} {:?}", found.passed_over);
        assert!(names.contains(&"a.gguf".to_owned()) && names.contains(&"four.gguf".to_owned()));
    }

    mod small {
        use ares_hub::{Dir, Hub, Single};

        use super::super::*;
        use crate::load::hub_server::{Act, SOURCE, Server, file, leave_part, pace, scratch};

        fn world(name: &str) -> (Server, &'static Single, Dir, Hub, Vec<u8>) {
            let server = Server::start();
            let (file, data) = file("Small-Q4_K_M.gguf", 3000, 7);
            server.add(&SOURCE, &file, &data);
            let reference: &'static Single = Box::leak(Box::new(Single { source: SOURCE, file }));
            let hub = Hub::at(&server.origin, pace());
            (server, reference, Dir::new(scratch(name)), hub, data)
        }

        #[test]
        fn the_one_found_is_taken_else_it_is_fetched_once_and_kept() {
            let (server, reference, dir, hub, data) = world("small-fetched");
            let found = Found {
                candidates: vec![Candidate {
                    role: Role::Small,
                    path: PathBuf::from("/m/small.gguf"),
                    bytes: 1,
                    file_type: None,
                    known: false,
                }],
                passed_over: Vec::new(),
            };
            let taken = small(&found, reference, Some(&dir), Some(&hub)).unwrap();
            assert_eq!(taken, PathBuf::from("/m/small.gguf"));
            assert!(server.requests().is_empty(), "found: nothing is asked");

            let path = small(&Found::default(), reference, Some(&dir), Some(&hub)).unwrap();
            assert_eq!(path, dir.path(&SOURCE, &reference.file));
            assert_eq!(std::fs::read(&path).unwrap(), data);
            assert!(!server.requests().is_empty());
            // It is kept, and the next check finds it where it searches.
            assert!(dir.kept(&SOURCE, &reference.file) == ares_hub::Kept::Ready);
            let again = search(&[dir.root().to_owned()]);
            assert!(again.passed_over.iter().any(|said| said.contains("Small-Q4_K_M.gguf")));
        }

        #[test]
        fn without_the_network_or_a_client_it_says_where_to_place_the_file() {
            let (server, reference, dir, hub, _) = world("small-offline");
            server.leave();
            let error = small(&Found::default(), reference, Some(&dir), Some(&hub)).unwrap_err();
            assert!(error.starts_with("the 0.8B is missing and was not fetched: "), "{error}");
            let place = dir.path(&SOURCE, &reference.file);
            assert!(error.contains(&format!("place the file by hand as {}", place.display())));
            assert!(!place.exists());

            // The tests of the binary have no client: nothing is asked.
            let error = small(&Found::default(), reference, Some(&dir), None).unwrap_err();
            assert!(
                error.starts_with(
                    "the 0.8B is missing: place Small-Q4_K_M.gguf of \
                     https://huggingface.co/someone/Model-GGUF as "
                ),
                "{error}"
            );
            let error = small(&Found::default(), reference, None, Some(&hub)).unwrap_err();
            assert!(error.contains("into a directory of --self-check-models"), "{error}");
        }

        #[test]
        fn a_part_an_earlier_check_left_is_no_reason_to_wait_out_an_outage() {
            let (server, reference, dir, hub, data) = world("small-part");
            leave_part(&dir, &reference.file, &data[..1000], 1000);
            server.always(Act::Cut(0));
            let error = small(&Found::default(), reference, Some(&dir), Some(&hub)).unwrap_err();
            assert!(error.starts_with("the 0.8B is missing and was not fetched: "), "{error}");
            // As many tries as a download that never began, not the patience of a model.
            assert_eq!(server.requests().len(), pace().tries as usize);
            assert!(dir.part(&SOURCE, &reference.file).exists(), "the part stays");
        }
    }
}
