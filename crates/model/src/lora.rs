//! LoRA adapters in llama.cpp's GGUF format.
//!
//! An adapter file has `general.type = "adapter"`, the base model's architecture,
//! `adapter.type = "lora"` and an optional `adapter.lora.alpha`. Its tensors are named after the
//! model's tensors with the suffix `.lora_a` or `.lora_b`; a tensor ending in `_norm.weight` is
//! ignored, as llama.cpp ignores it.
//!
//! The low-rank products are stored as plain `f32` rows. A matrix `W` of `n_out` rows and `n_in`
//! columns has `A` of `rank` rows of `n_in` values and `B` of `n_out` rows of `rank` values, so
//! `W x + scale * B (A x)` is the adapter's delta. `token_embd.weight` is stored with the two
//! sides flipped, as llama.cpp expects: `A` has one row of `rank` values per token and `B` maps
//! those values to `n_embd`.
//!
//! `scale` is the adapter's own scale (from `--lora-scaled` or a request), multiplied by
//! `alpha / rank` when the file names an alpha; a missing alpha (or zero) leaves the scale as it
//! is, as llama.cpp does.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use ares_gguf::Gguf;

use crate::architectures;
use crate::files::fingerprint;

/// Which side of the low-rank pair is which: a matrix's two sides, or the embedding table's
/// gathered rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PairKind {
    /// `A` is `rank` rows of `n_in` values; `B` is `n_out` rows of `rank` values.
    Matrix,
    /// `A` is one row of `rank` values per token; `B` is `n_embd` rows of `rank` values.
    Embedding,
}

/// One pair of low-rank matrices for one model tensor.
#[derive(Clone, Debug)]
pub struct Pair {
    pub kind: PairKind,
    pub rank: u32,
    /// Input width of the base matrix (the embedding's width for `Embedding`).
    pub n_in: u32,
    /// Output rows of the base matrix (the token count for `Embedding`).
    pub n_out: u32,
    /// `Matrix`: `rank` rows of `n_in` values (`a.len() == rank * n_in`).
    /// `Embedding`: one row of `rank` values per token (`a.len() == n_out * rank`).
    pub a: Vec<f32>,
    /// `Matrix`: `n_out` rows of `rank` values.
    /// `Embedding`: `n_embd` rows of `rank` values.
    pub b: Vec<f32>,
}

/// One loaded adapter.
#[derive(Clone, Debug)]
pub struct Adapter {
    /// The file it was read from, for the logs and `/lora-adapters`.
    pub path: PathBuf,
    /// The scale it starts with (`1` for `--lora`).
    pub initial_scale: f32,
    /// What of the file identifies it in the state fingerprint (its size, header and samples).
    pub fingerprint: String,
    /// Its pairs, by the base model tensor's name.
    pub pairs: HashMap<String, Pair>,
}

/// The adapters loaded for one model.
#[derive(Clone, Debug, Default)]
pub struct LoraSet {
    pub adapters: Vec<Adapter>,
    /// The most rank any pair of any adapter has.
    pub max_rank: u32,
}

impl LoraSet {
    /// What a frame's sizing needs of the set, without the adapters' values: no adapter, the
    /// same `max_rank`. Kept in the options of a part (and of the runtime) after the host's
    /// copies are dropped, so that every frame planned later has the LoRA temporary the part's
    /// own one has.
    pub fn rank_only(&self) -> Self {
        Self { adapters: Vec::new(), max_rank: self.max_rank }
    }

    /// Every pair of every adapter as `(base tensor name, bytes of its two matrices as f32)`:
    /// what the pair takes of a device that holds the whole tensor.
    pub fn pair_bytes(&self) -> impl Iterator<Item = (&str, u64)> {
        self.adapters.iter().flat_map(|adapter| {
            adapter.pairs.iter().map(|(name, pair)| {
                (
                    name.as_str(),
                    u64::from(pair.rank) * (u64::from(pair.n_in) + u64::from(pair.n_out)) * 4,
                )
            })
        })
    }

    /// Number of loaded adapters.
    pub fn len(&self) -> u32 {
        self.adapters.len() as u32
    }

    pub fn is_empty(&self) -> bool {
        self.adapters.is_empty()
    }

    /// The adapters' scales as they start, in their order.
    pub fn initial_scales(&self) -> Vec<f32> {
        self.adapters.iter().map(|a| a.initial_scale).collect()
    }

    /// Identities of the adapters, for the prefix cache's chain name.
    pub fn fingerprints(&self) -> Vec<Vec<u8>> {
        self.adapters.iter().map(|adapter| adapter.fingerprint.as_bytes().to_vec()).collect()
    }

    /// Loads the adapters of `files` (`path`, starting scale) for the model `base`. Everything
    /// that does not fit the model is refused by name before a device is touched.
    pub fn load(base: &Gguf, files: &[(PathBuf, f32)]) -> Result<Self, LoraError> {
        let arch = base
            .architecture()
            .ok_or_else(|| LoraError::Message("the model file names no architecture".into()))?;
        let mut adapters = Vec::with_capacity(files.len());
        let mut max_rank = 0;
        for (path, initial_scale) in files {
            let adapter = load_one(base, arch, path, *initial_scale, true)?;
            for pair in adapter.pairs.values() {
                max_rank = max_rank.max(pair.rank);
            }
            adapters.push(adapter);
        }
        Ok(Self { adapters, max_rank })
    }

    /// Checks the adapters of `files` as [`LoraSet::load`] does, reading only their metadata
    /// and tensor entries: no adapter tensor is dequantized or kept. This is what
    /// `--check-preset` asks, so it does not read the weights of an adapter.
    pub fn check(base: &Gguf, files: &[(PathBuf, f32)]) -> Result<(), LoraError> {
        let arch = base
            .architecture()
            .ok_or_else(|| LoraError::Message("the model file names no architecture".into()))?;
        for (path, initial_scale) in files {
            load_one(base, arch, path, *initial_scale, false)?;
        }
        Ok(())
    }

    /// Checks that every pair of every adapter was bound to at least one device matrix.
    pub fn check_bound(
        &self,
        bound: &std::collections::HashSet<(u32, String)>,
    ) -> Result<(), LoraError> {
        for (adapter, definition) in self.adapters.iter().enumerate() {
            let mut missing = definition
                .pairs
                .keys()
                .filter(|name| !bound.contains(&(adapter as u32, (*name).clone())));
            if let Some(name) = missing.next() {
                let count = 1 + missing.count();
                return Err(LoraError::Message(format!(
                    "{}: {count} LoRA pair(s) were not bound to any matrix (starting with '{name}')",
                    definition.path.display()
                )));
            }
        }
        Ok(())
    }
}

fn load_one(
    base: &Gguf,
    arch: &str,
    path: &Path,
    initial_scale: f32,
    dequantize: bool,
) -> Result<Adapter, LoraError> {
    if !initial_scale.is_finite() {
        return Err(LoraError::Message(format!(
            "{}: the scale {initial_scale} is not a finite number",
            path.display()
        )));
    }
    let file =
        Gguf::open(path).map_err(|e| LoraError::Message(format!("{}: {e}", path.display())))?;
    let general_type = file.str("general.type").ok_or_else(|| {
        LoraError::Message(format!(
            "{}: general.type is missing (an adapter has 'adapter')",
            path.display()
        ))
    })?;
    if general_type != "adapter" {
        return Err(LoraError::Message(format!(
            "{}: general.type is '{general_type}', an adapter's is 'adapter'",
            path.display()
        )));
    }
    let arch_name = file.str("general.architecture").ok_or_else(|| {
        LoraError::Message(format!("{}: general.architecture is missing", path.display()))
    })?;
    if arch_name != arch {
        return Err(LoraError::Message(format!(
            "{}: the adapter is for architecture '{arch_name}' and the model is '{arch}'",
            path.display()
        )));
    }
    let adapter_type = file.str("adapter.type").unwrap_or("");
    if adapter_type != "lora" {
        return Err(LoraError::Message(format!(
            "{}: adapter.type is '{adapter_type}', expected 'lora'",
            path.display()
        )));
    }
    if let Some((key, _)) = file.metadata().find(|(key, _)| key.starts_with("adapter.alora.")) {
        return Err(LoraError::Message(format!(
            "{}: the adapter is an aLoRA ('{key}'), which applies to its invocation tokens only \
             and is not supported",
            path.display()
        )));
    }
    let alpha = file.f64("adapter.lora.alpha").unwrap_or(0.0) as f32;

    // Bundle `.lora_a` and `.lora_b` by the base tensor's name.
    let mut pairs: HashMap<
        String,
        (Option<&ares_gguf::TensorInfo>, Option<&ares_gguf::TensorInfo>),
    > = HashMap::new();
    for tensor in file.tensors() {
        let name = tensor.name.as_str();
        let (base_name, side) = if let Some(name) = name.strip_suffix(".lora_a") {
            (name, 0)
        } else if let Some(name) = name.strip_suffix(".lora_a.weight") {
            (name, 0)
        } else if let Some(name) = name.strip_suffix(".lora_b") {
            (name, 1)
        } else if let Some(name) = name.strip_suffix(".lora_b.weight") {
            (name, 1)
        } else if name.ends_with("_norm.weight") {
            // llama.cpp ignores norm deltas too.
            continue;
        } else {
            return Err(LoraError::Message(format!(
                "{}: LoRA tensor '{name}' has an unexpected suffix",
                path.display()
            )));
        };
        let entry = pairs.entry(base_name.to_owned()).or_default();
        let slot = if side == 0 { &mut entry.0 } else { &mut entry.1 };
        if slot.is_some() {
            return Err(LoraError::Message(format!(
                "{}: tensor '{name}' is stored twice",
                path.display()
            )));
        }
        *slot = Some(tensor);
    }
    if pairs.is_empty() {
        return Err(LoraError::Message(format!(
            "{}: the adapter holds no LoRA tensors",
            path.display()
        )));
    }

    let mut out = HashMap::with_capacity(pairs.len());
    for (base_name, (a_info, b_info)) in pairs {
        let (Some(a_info), Some(b_info)) = (a_info, b_info) else {
            return Err(LoraError::Message(format!(
                "{}: LoRA tensor pair for '{base_name}' is missing one component",
                path.display()
            )));
        };
        let base_info = base.tensor(&base_name).ok_or_else(|| {
            LoraError::Message(format!(
                "{}: LoRA tensor '{base_name}' does not exist in the base model",
                path.display()
            ))
        })?;
        if base_name.ends_with("_exps.weight") || base_name.ends_with("ffn_gate_inp.weight") {
            return Err(LoraError::Message(format!(
                "{}: LoRA tensor '{base_name}' targets a routed expert or router matrix, which \
                 is not supported yet",
                path.display()
            )));
        }
        if base_name == "per_layer_token_embd.weight" {
            return Err(LoraError::Message(format!(
                "{}: LoRA tensor '{base_name}' targets the n-gram table, which is not adapted",
                path.display()
            )));
        }
        if base_name.ends_with(".ssm_conv1d.weight") {
            return Err(LoraError::Message(format!(
                "{}: LoRA tensor '{base_name}' targets the convolution taps, which no matrix \
                 product reads",
                path.display()
            )));
        }
        if is_mtp_target(base, &base_name) {
            return Err(LoraError::Message(format!(
                "{}: LoRA tensor '{base_name}' targets the MTP block, which is not adapted",
                path.display()
            )));
        }
        let base_dims = base_info.dims.as_slice();
        if base_dims.len() != 2 {
            return Err(LoraError::Message(format!(
                "{}: LoRA tensor '{base_name}' targets a tensor of {} dimensions; adapters on \
                 routed experts or other non-matrix tensors are not supported yet",
                path.display(),
                base_dims.len()
            )));
        }
        let a_dims = a_info.dims.as_slice();
        let b_dims = b_info.dims.as_slice();
        if a_dims.len() != 2 || b_dims.len() != 2 {
            return Err(LoraError::Message(format!(
                "{}: LoRA pair '{base_name}' has dimensions {a_dims:?} and {b_dims:?}; both are \
                 two-dimensional",
                path.display()
            )));
        }
        let (kind, n_in, n_out, rank) = if base_name == "token_embd.weight" {
            // llama.cpp's flipped layout for the embedding table.
            if a_dims[1] != base_dims[1] || b_dims[1] != base_dims[0] || a_dims[0] != b_dims[0] {
                return Err(LoraError::Message(format!(
                    "{}: embedding LoRA '{base_name}' has shapes a={a_dims:?}, b={b_dims:?}; the \
                     model's table is {base_dims:?}",
                    path.display()
                )));
            }
            (PairKind::Embedding, base_dims[0], base_dims[1], a_dims[0])
        } else {
            if base_dims[0] != a_dims[0] || base_dims[1] != b_dims[1] || a_dims[1] != b_dims[0] {
                return Err(LoraError::Message(format!(
                    "{}: LoRA tensor '{base_name}' has shapes a={a_dims:?}, b={b_dims:?}; the \
                     model's tensor is {base_dims:?}",
                    path.display()
                )));
            }
            (PairKind::Matrix, base_dims[0], base_dims[1], a_dims[1])
        };
        if rank == 0 {
            return Err(LoraError::Message(format!(
                "{}: LoRA pair '{base_name}' has rank 0",
                path.display()
            )));
        }
        let mut a = Vec::new();
        let mut b = Vec::new();
        if dequantize {
            a.resize(a_info.dims.n_values().unwrap_or(0) as usize, 0.0);
            ares_quant::dequantize(a_info.ty, file.data(a_info), &mut a).map_err(|e| {
                LoraError::Message(format!("{}: {base_name} lora_a: {e}", path.display()))
            })?;
            b.resize(b_info.dims.n_values().unwrap_or(0) as usize, 0.0);
            ares_quant::dequantize(b_info.ty, file.data(b_info), &mut b).map_err(|e| {
                LoraError::Message(format!("{}: {base_name} lora_b: {e}", path.display()))
            })?;
            // Bake alpha / rank (when alpha is named and nonzero) into B, so the kernel only has
            // to multiply by the adapter's scale.
            let factor = if alpha != 0.0 { alpha / rank as f32 } else { 1.0 };
            if factor != 1.0 {
                for value in &mut b {
                    *value *= factor;
                }
            }
        }
        let pair = Pair { kind, rank: rank as u32, n_in: n_in as u32, n_out: n_out as u32, a, b };
        out.insert(base_name, pair);
    }

    Ok(Adapter {
        path: path.to_owned(),
        initial_scale,
        fingerprint: if dequantize { fingerprint(&file) } else { String::new() },
        pairs: out,
    })
}

/// Whether the base model's tensor `name` belongs to its MTP block, which runs without the
/// step's per-row scales.
fn is_mtp_target(base: &Gguf, name: &str) -> bool {
    let has_block = |a: &&architectures::Architecture| a.block.is_some() || a.unbuilt_block;
    let Some(architecture) = architectures::of(base).filter(has_block) else {
        return false;
    };
    let arch = architecture.name;
    if name.starts_with("mtp.") || name.contains(".nextn.") {
        return true;
    }
    let key = |what: &str| base.u64(&format!("{arch}.{what}"));
    let (Some(nextn), Some(blocks)) = (key("nextn_predict_layers"), key("block_count")) else {
        return false;
    };
    if nextn == 0 || blocks <= nextn {
        return false;
    }
    let first_mtp = blocks - nextn;
    let layer = name.strip_prefix("blk.").and_then(|rest| rest.split('.').next());
    let Some(layer) = layer.and_then(|layer| layer.parse::<u64>().ok()) else {
        return false;
    };
    layer >= first_mtp
}

/// Why an adapter could not be loaded.
#[derive(Debug, thiserror::Error)]
pub enum LoraError {
    #[error("{0}")]
    Message(String),
}

#[cfg(test)]
mod tests {
    use super::*;
    use ares_gguf::{Gguf, GgufBuilder};
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct Temp(PathBuf);

    impl Temp {
        fn new(tag: &str) -> Self {
            static NEXT: AtomicUsize = AtomicUsize::new(0);
            let n = NEXT.fetch_add(1, Ordering::SeqCst);
            let dir =
                std::env::temp_dir().join(format!("ares-lora-{tag}-{}-{n}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }

        fn file(&self, name: &str, builder: &GgufBuilder) -> PathBuf {
            let path = self.0.join(name);
            builder.write(&path).unwrap();
            path
        }
    }

    impl Drop for Temp {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn base() -> GgufBuilder {
        GgufBuilder::new()
            .str("general.architecture", "qwen35")
            .tensor_f32("blk.0.ffn_down.weight", &[4, 3], &[0.0; 12])
            .tensor_f32("token_embd.weight", &[4, 3], &[0.0; 12])
            .tensor_f32("blk.0.ffn_gate_inp.weight", &[4, 3], &[0.0; 12])
            .tensor_f32("blk.0.attn_norm.weight", &[4], &[1.0; 4])
            .tensor_f32("blk.0.ffn_gate_exps.weight", &[4, 3, 2], &[0.0; 24])
            .tensor_f32("per_layer_token_embd.weight", &[4, 3], &[0.0; 12])
            .tensor_f32("blk.0.ssm_conv1d.weight", &[4, 3], &[0.0; 12])
    }

    fn header_arch(arch: &str) -> GgufBuilder {
        GgufBuilder::new()
            .str("general.type", "adapter")
            .str("general.architecture", arch)
            .str("adapter.type", "lora")
    }

    fn header() -> GgufBuilder {
        header_arch("qwen35")
    }

    fn open_base(dir: &Temp) -> Gguf {
        Gguf::open(dir.file("base.gguf", &base())).unwrap()
    }

    #[test]
    fn a_matrix_pair_bakes_alpha_over_rank_into_b_and_reads_plain_rows() {
        let dir = Temp::new("matrix");
        let base_gguf = open_base(&dir);
        let adapter = header()
            .f32("adapter.lora.alpha", 4.0)
            .tensor_f32(
                "blk.0.ffn_down.weight.lora_a",
                &[4, 2],
                &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
            )
            .tensor_f32("blk.0.ffn_down.weight.lora_b", &[2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
            .tensor_f32("blk.0.attn_norm.weight", &[4], &[9.0; 4]);
        let path = dir.file("adapter.gguf", &adapter);
        let set = LoraSet::load(&base_gguf, &[(path.clone(), 0.25)]).unwrap();
        assert_eq!(set.len(), 1);
        assert_eq!(set.initial_scales(), vec![0.25]);
        assert_eq!(set.max_rank, 2);
        assert_eq!(set.adapters[0].path, path);

        let pair = &set.adapters[0].pairs["blk.0.ffn_down.weight"];
        assert_eq!(pair.kind, PairKind::Matrix);
        assert_eq!((pair.rank, pair.n_in, pair.n_out), (2, 4, 3));
        assert_eq!(pair.a, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);
        // alpha / rank = 4 / 2 = 2, applied to every element of B.
        let want: Vec<f32> = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0].iter().map(|v| v * 2.0).collect();
        assert_eq!(pair.b, want);
        assert_eq!(set.adapters[0].pairs.len(), 1, "the norm tensor is ignored");

        // A missing alpha, and a zero alpha, leave the pair as stored.
        for alpha in [None, Some(0.0f32)] {
            let mut b = header()
                .tensor_f32("blk.0.ffn_down.weight.lora_a", &[4, 2], &[1.0; 8])
                .tensor_f32("blk.0.ffn_down.weight.lora_b", &[2, 3], &[1.0; 6]);
            if let Some(alpha) = alpha {
                b = b.f32("adapter.lora.alpha", alpha);
            }
            let path = dir.file("no-alpha.gguf", &b);
            let set = LoraSet::load(&base_gguf, &[(path, 1.0)]).unwrap();
            let pair = &set.adapters[0].pairs["blk.0.ffn_down.weight"];
            assert_eq!(pair.b, vec![1.0; 6], "alpha {alpha:?}");
        }
    }

    #[test]
    fn the_embedding_pair_is_stored_with_its_sides_flipped() {
        let dir = Temp::new("embed");
        let base_gguf = open_base(&dir);
        // token_embd.weight is [n_embd=4, vocab=3]; A is [rank=2, vocab=3], B is [rank=2, n_embd=4].
        let adapter = header()
            .tensor_f32("token_embd.weight.lora_a", &[2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
            .tensor_f32(
                "token_embd.weight.lora_b",
                &[2, 4],
                &[10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0],
            );
        let path = dir.file("embed.gguf", &adapter);
        let set = LoraSet::load(&base_gguf, &[(path, 1.0)]).unwrap();
        let pair = &set.adapters[0].pairs["token_embd.weight"];
        assert_eq!(pair.kind, PairKind::Embedding);
        assert_eq!((pair.rank, pair.n_in, pair.n_out), (2, 4, 3));
        assert_eq!(pair.a, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        assert_eq!(pair.b, vec![10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0]);
    }

    #[test]
    fn several_adapters_keep_their_order_rank_and_fingerprints() {
        let dir = Temp::new("several");
        let base_gguf = open_base(&dir);
        let small = header()
            .tensor_f32("blk.0.ffn_down.weight.lora_a", &[4, 1], &[1.0; 4])
            .tensor_f32("blk.0.ffn_down.weight.lora_b", &[1, 3], &[1.0; 3]);
        let big = header()
            .tensor_f32("blk.0.ffn_down.weight.lora_a", &[4, 3], &[2.0; 12])
            .tensor_f32("blk.0.ffn_down.weight.lora_b", &[3, 3], &[2.0; 9]);
        let a = dir.file("small.gguf", &small);
        let b = dir.file("big.gguf", &big);
        let set = LoraSet::load(&base_gguf, &[(a.clone(), 0.5), (b.clone(), 1.0)]).unwrap();
        assert_eq!(set.len(), 2);
        assert_eq!(set.max_rank, 3);
        assert_eq!(set.initial_scales(), vec![0.5, 1.0]);
        assert_eq!(set.adapters[0].pairs["blk.0.ffn_down.weight"].rank, 1);
        assert_eq!(set.adapters[1].pairs["blk.0.ffn_down.weight"].rank, 3);
        let fps = set.fingerprints();
        assert_eq!(fps.len(), 2);
        assert_ne!(fps[0], fps[1]);
        // The starting scale is not part of the file's identity: the applied scale is part of
        // the cache key.
        let other = LoraSet::load(&base_gguf, &[(a, 0.75)]).unwrap();
        assert_eq!(fps[0], other.fingerprints()[0]);
        assert!(LoraSet::load(&base_gguf, &[]).unwrap().is_empty());
    }

    #[test]
    fn files_that_are_not_lora_adapters_of_this_model_are_refused() {
        let dir = Temp::new("refuse");
        let base_gguf = open_base(&dir);
        let refuse = |name: &str, b: GgufBuilder, text: &str| {
            let path = dir.file(name, &b);
            let error = LoraSet::load(&base_gguf, &[(path, 1.0)]).unwrap_err().to_string();
            assert!(error.contains(text), "{name}: {error}");
        };
        let pair = |base_name: &str| {
            header().tensor_f32(&format!("{base_name}.lora_a"), &[4, 2], &[0.0; 8]).tensor_f32(
                &format!("{base_name}.lora_b"),
                &[2, 3],
                &[0.0; 6],
            )
        };

        // Not an adapter: wrong or missing `general.type`, architecture, or adapter type.
        refuse(
            "base-like.gguf",
            GgufBuilder::new().str("general.type", "model").str("general.architecture", "qwen35"),
            "general.type is 'model'",
        );
        refuse(
            "no-type.gguf",
            GgufBuilder::new().str("general.architecture", "qwen35"),
            "general.type is missing",
        );
        refuse(
            "wrong-arch.gguf",
            header_arch("llama")
                .tensor_f32("blk.0.ffn_down.weight.lora_a", &[4, 2], &[0.0; 8])
                .tensor_f32("blk.0.ffn_down.weight.lora_b", &[2, 3], &[0.0; 6]),
            "architecture 'llama'",
        );
        refuse(
            "not-lora.gguf",
            GgufBuilder::new()
                .str("general.type", "adapter")
                .str("general.architecture", "qwen35")
                .str("adapter.type", "other")
                .tensor_f32("blk.0.ffn_down.weight.lora_a", &[4, 2], &[0.0; 8])
                .tensor_f32("blk.0.ffn_down.weight.lora_b", &[2, 3], &[0.0; 6]),
            adapter_type_text(),
        );
        // An aLoRA applies only to its invocation tokens, not to every token.
        refuse(
            "alora.gguf",
            header()
                .u32_array("adapter.alora.invocation_tokens", &[1, 2])
                .tensor_f32("blk.0.ffn_down.weight.lora_a", &[4, 2], &[0.0; 8])
                .tensor_f32("blk.0.ffn_down.weight.lora_b", &[2, 3], &[0.0; 6]),
            "aLoRA",
        );
        // An empty adapter.
        refuse("empty.gguf", header(), "holds no LoRA tensors");
        // A tensor with an unexpected suffix.
        refuse(
            "suffix.gguf",
            header().tensor_f32("blk.0.ffn_down.lora_c", &[4, 2], &[0.0; 8]),
            "unexpected suffix",
        );
        // One half alone.
        refuse(
            "half.gguf",
            header().tensor_f32("blk.0.ffn_down.weight.lora_a", &[4, 2], &[0.0; 8]),
            "missing one component",
        );
        // A base tensor the model does not have.
        refuse("missing.gguf", pair("blk.0.ffn_up.weight"), "does not exist in the base model");
        // Shapes that do not match the base matrix.
        refuse(
            "a-shape.gguf",
            header().tensor_f32("blk.0.ffn_down.weight.lora_a", &[3, 2], &[0.0; 6]).tensor_f32(
                "blk.0.ffn_down.weight.lora_b",
                &[2, 3],
                &[0.0; 6],
            ),
            "has shapes",
        );
        refuse(
            "b-shape.gguf",
            header().tensor_f32("blk.0.ffn_down.weight.lora_a", &[4, 2], &[0.0; 8]).tensor_f32(
                "blk.0.ffn_down.weight.lora_b",
                &[2, 4],
                &[0.0; 8],
            ),
            "has shapes",
        );
        // A bad rank.
        refuse(
            "a-rank.gguf",
            header().tensor_f32("blk.0.ffn_down.weight.lora_a", &[4, 2], &[0.0; 8]).tensor_f32(
                "blk.0.ffn_down.weight.lora_b",
                &[3, 3],
                &[0.0; 9],
            ),
            "has shapes",
        );
        // Embeddings flipped the wrong way.
        refuse(
            "embed-shape.gguf",
            header().tensor_f32("token_embd.weight.lora_a", &[3, 2], &[0.0; 6]).tensor_f32(
                "token_embd.weight.lora_b",
                &[2, 4],
                &[0.0; 8],
            ),
            "embedding LoRA",
        );
        // A tensor that is not a matrix.
        refuse(
            "norm-shape.gguf",
            header().tensor_f32("blk.0.attn_norm.weight.lora_a", &[4, 1], &[0.0; 4]).tensor_f32(
                "blk.0.attn_norm.weight.lora_b",
                &[1, 4],
                &[0.0; 4],
            ),
            "not supported yet",
        );
        // Routed experts and the router are refused by name.
        refuse(
            "router.gguf",
            header().tensor_f32("blk.0.ffn_gate_inp.weight.lora_a", &[4, 2], &[0.0; 8]).tensor_f32(
                "blk.0.ffn_gate_inp.weight.lora_b",
                &[2, 3],
                &[0.0; 6],
            ),
            "ffn_gate_inp.weight",
        );
        refuse(
            "experts.gguf",
            header()
                .tensor_f32("blk.0.ffn_gate_exps.weight.lora_a", &[4, 2], &[0.0; 8])
                .tensor_f32("blk.0.ffn_gate_exps.weight.lora_b", &[2, 3], &[0.0; 6]),
            "routed expert",
        );
        // A 2-D tensor that is not a matrix product is refused too.
        refuse("ngram.gguf", pair("per_layer_token_embd.weight"), "n-gram table");
        refuse("conv.gguf", pair("blk.0.ssm_conv1d.weight"), "convolution taps");
        // The MTP block of a mixture is not adapted, under its own names or as the layer after
        // the model's layers.
        let mixture_builder = GgufBuilder::new()
            .str("general.architecture", "qwen4exp")
            .u64("qwen4exp.block_count", 2)
            .u64("qwen4exp.nextn_predict_layers", 1)
            .tensor_f32("blk.1.nextn.eh_proj.weight", &[4, 3], &[0.0; 12])
            .tensor_f32("mtp.fc_embedding.weight", &[4, 3], &[0.0; 12]);
        let mixture = Gguf::open(dir.file("mixture-base.gguf", &mixture_builder)).unwrap();
        for name in ["mtp.fc_embedding.weight", "blk.1.nextn.eh_proj.weight"] {
            let path = dir.file(
                "mixture-adapter.gguf",
                &header_arch("qwen4exp")
                    .tensor_f32(&format!("{name}.lora_a"), &[4, 2], &[0.0; 8])
                    .tensor_f32(&format!("{name}.lora_b"), &[2, 3], &[0.0; 6]),
            );
            let error = LoraSet::load(&mixture, &[(path, 1.0)]).unwrap_err().to_string();
            assert!(error.contains("MTP block"), "{name}: {error}");
        }
        // The MTP block of a dense model is not adapted either.
        let dense_mtp = GgufBuilder::new()
            .str("general.architecture", "qwen35")
            .u64("qwen35.block_count", 2)
            .u64("qwen35.nextn_predict_layers", 1)
            .tensor_f32("blk.1.nextn.eh_proj.weight", &[4, 3], &[0.0; 12])
            .tensor_f32("blk.0.ffn_down.weight", &[4, 3], &[0.0; 12]);
        let dense_mtp = Gguf::open(dir.file("dense-mtp-base.gguf", &dense_mtp)).unwrap();
        let path = dir.file(
            "dense-mtp-adapter.gguf",
            &header()
                .tensor_f32("blk.1.nextn.eh_proj.weight.lora_a", &[4, 2], &[0.0; 8])
                .tensor_f32("blk.1.nextn.eh_proj.weight.lora_b", &[2, 3], &[0.0; 6])
                .tensor_f32("blk.0.ffn_down.weight.lora_a", &[4, 2], &[0.0; 8])
                .tensor_f32("blk.0.ffn_down.weight.lora_b", &[2, 3], &[0.0; 6]),
        );
        let error = LoraSet::load(&dense_mtp, &[(path, 1.0)]).unwrap_err().to_string();
        assert!(error.contains("MTP block"), "{error}");
        // A scale that cannot be used.
        let path =
            dir.file(
                "good.gguf",
                &header()
                    .tensor_f32("blk.0.ffn_down.weight.lora_a", &[4, 2], &[0.0; 8])
                    .tensor_f32("blk.0.ffn_down.weight.lora_b", &[2, 3], &[0.0; 6]),
            );
        let error = LoraSet::load(&base_gguf, &[(path.clone(), f32::NAN)]).unwrap_err().to_string();
        assert!(error.contains("not a finite number"), "{error}");
        // The metadata-only check accepts what the load does, and computes nothing.
        LoraSet::check(&base_gguf, &[(path, 1.0)]).unwrap();
        // More than one next-token layer is all MTP, not only the last one.
        let two_mtp = GgufBuilder::new()
            .str("general.architecture", "qwen4exp")
            .u64("qwen4exp.block_count", 3)
            .u64("qwen4exp.nextn_predict_layers", 2)
            .tensor_f32("blk.2.ffn_down.weight", &[4, 3], &[0.0; 12]);
        let two_mtp = Gguf::open(dir.file("two-mtp-base.gguf", &two_mtp)).unwrap();
        let path = dir.file(
            "two-mtp-adapter.gguf",
            &header_arch("qwen4exp")
                .tensor_f32("blk.2.ffn_down.weight.lora_a", &[4, 2], &[0.0; 8])
                .tensor_f32("blk.2.ffn_down.weight.lora_b", &[2, 3], &[0.0; 6]),
        );
        let error = LoraSet::check(&two_mtp, &[(path, 1.0)]).unwrap_err().to_string();
        assert!(error.contains("MTP block"), "{error}");
        // A model file with no architecture.
        let bare = Gguf::open(dir.file("bare.gguf", &GgufBuilder::new())).unwrap();
        let error = LoraSet::load(&bare, &[]).unwrap_err().to_string();
        assert!(error.contains("names no architecture"), "{error}");
    }

    fn adapter_type_text() -> &'static str {
        "adapter.type is 'other', expected 'lora'"
    }
}
