//! DSpark, a DFlash-family block drafter for DeepSeek-V4.1: its file, its
//! weights and the CPU reference of its forward pass.
//!
//! DSpark keeps three full DeepSeek-V4 blocks with hyper-connections, a
//! sliding-window attention over a shared 512-value K/V row, a 128-expert MoE
//! and, after the block pass, a Markov head and a confidence head. It reads
//! the target model's token embedding, output head and the mean of the four
//! hyper-connection streams entering layers 37, 38 and 39.

pub mod config;
pub mod reference;
pub mod weights;

pub use config::{ARCHITECTURE, Config, Experts, HyperConnection};
pub use reference::{Draft, Reference, State};
pub use weights::{ExpertStack, LayerWeights, Weights};

/// Whether `gguf` is a DSpark drafter file: the `dflash` architecture with the
/// hyper-connection metadata or table that only DSpark carries.
pub fn is_dspark(gguf: &ares_gguf::Gguf) -> bool {
    gguf.architecture() == Some(ARCHITECTURE)
        && (gguf.get("dflash.hyper_connection.count").is_some()
            || gguf.tensor("markov_w1.weight").is_some())
}

/// A DSpark drafter file, opened and its shape read: what a model is given to
/// draft with. The weights are read from the mapped file when a device part opens.
pub struct File {
    pub gguf: ares_gguf::Gguf,
    pub config: Config,
    pub bytes: u64,
    pub host_bytes: u64,
}

impl File {
    /// Opens `path`, reads its shape and checks its tensors. A variant the
    /// DSpark path does not run is refused by its name.
    pub fn open(path: &std::path::Path) -> Result<Self, String> {
        let gguf = ares_gguf::Gguf::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let config = Config::from_gguf(&gguf).map_err(|e| format!("{}: {e}", path.display()))?;
        let weights =
            Weights::load(&gguf, &config).map_err(|e| format!("{}: {e}", path.display()))?;
        let bytes = weights.bytes_aligned(256);
        let host_bytes = weights.markov_w1_raw().len() as u64;
        Ok(Self { gguf, config, bytes, host_bytes })
    }

    /// The tensors, borrowed from the mapped file.
    pub fn weights(&self) -> Result<Weights<'_>, crate::dflash::Error> {
        Weights::load(&self.gguf, &self.config)
    }
}

impl std::fmt::Debug for File {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("dspark::File")
            .field("path", &self.gguf.path(0))
            .field("config", &self.config)
            .field("bytes", &self.bytes)
            .field("host_bytes", &self.host_bytes)
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ares_core::GgmlType;

    #[test]
    fn a_dspark_file_of_q8_0_weight_types_loads() {
        let path = test_support::write_q8("q8");
        let file = File::open(&path).unwrap();
        let w = file.weights().unwrap();
        assert_eq!(w.markov_w1.ty(), GgmlType::Q8_0);
        assert_eq!(w.markov_w2.ty(), GgmlType::Q8_0);
        assert_eq!(w.fc.ty(), GgmlType::Q8_0);
        assert_eq!(w.layers[0].q_b.ty(), GgmlType::Q8_0);
        assert_eq!(w.layers[0].router.ty(), GgmlType::Q8_0);
        assert_eq!(w.layers[0].gate_exps.ty(), GgmlType::Q8_0);
        assert_eq!(w.layers[0].hc_attn_fn.ty(), GgmlType::Q8_0);
        assert_eq!(w.layers[0].hc_ffn_fn.ty(), GgmlType::Q8_0);
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn the_real_file_when_named_parses_and_loads_its_tensors() {
        let Ok(path) = std::env::var("ARES_TEST_DSPARK_FILE") else { return };
        let gguf = ares_gguf::Gguf::open(std::path::Path::new(&path)).unwrap();
        let c = Config::from_gguf(&gguf).unwrap();
        assert_eq!(c.n_layer, 3);
        assert_eq!(c.block, 5);
        assert_eq!(c.target_layers, vec![37, 38, 39]);
        assert_eq!(c.noise_token, 128799);
        let w = Weights::load(&gguf, &c).unwrap();
        assert_eq!(w.layers.len(), 3);
        assert_eq!(w.markov_w1.rows(), 129280);
        assert_eq!(w.markov_w2.rows(), 129280);
        assert_eq!(w.conf_proj.len(), 5120 + 256);
        assert!(w.bytes() + w.markov_w1.bytes().len() as u64 > 4_000_000_000);
        let file = File::open(std::path::Path::new(&path)).unwrap();
        assert_eq!(file.config, c);
        assert_eq!(file.bytes, w.bytes_aligned(256));
        assert_eq!(file.host_bytes, w.markov_w1.bytes().len() as u64);
        assert!(is_dspark(&gguf));
    }
}

#[cfg(test)]
pub(crate) mod test_support {
    use super::ARCHITECTURE;

    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    use ares_core::GgmlType;
    use ares_gguf::GgufBuilder;

    static NEXT: AtomicU64 = AtomicU64::new(0);

    fn tensor(mut b: GgufBuilder, name: &str, dims: &[u64], ty: GgmlType) -> GgufBuilder {
        let values: u64 = dims.iter().product();
        let bytes = ty.bytes_for(values).unwrap() as usize;
        b = b.tensor(name, dims, ty, vec![0u8; bytes]);
        b
    }

    pub(crate) fn bytes() -> Vec<u8> {
        bytes_typed(None)
    }

    pub(crate) fn bytes_q8() -> Vec<u8> {
        bytes_typed(Some(GgmlType::Q8_0))
    }

    fn bytes_typed(matrix: Option<GgmlType>) -> Vec<u8> {
        let ma = |fallback: GgmlType| matrix.unwrap_or(fallback);
        let n_layer = 3usize;
        let n_embd = 256usize;
        let n_ff = 256usize;
        let n_head = 1usize;
        let head_dim = 512usize;
        let rope_dim = 32usize;
        let q_lora = 256usize;
        let output_groups = 1usize;
        let output_lora = 256usize;
        let window = 8usize;
        let block = 5usize;
        let n_expert = 128usize;
        let used = 3usize;
        let expert_ff = 256usize;
        let hc = 4usize;
        let n_vocab = 32usize;
        let n_mix = hc * (2 + hc);
        let wide = hc * n_embd;
        let q_dim = n_head * head_dim;
        let group_cols = q_dim / output_groups;
        let o_lora = output_groups * output_lora;
        let tokens: Vec<String> = (0..n_vocab).map(|i| format!("t{i}")).collect();
        let mut b = GgufBuilder::new()
            .str("general.architecture", ARCHITECTURE)
            .u32("dflash.block_count", n_layer as u32)
            .u32("dflash.context_length", 128)
            .u32("dflash.embedding_length", n_embd as u32)
            .u32("dflash.feed_forward_length", n_ff as u32)
            .u32("dflash.attention.head_count", n_head as u32)
            .u32("dflash.attention.head_count_kv", 1)
            .u32("dflash.attention.key_length", head_dim as u32)
            .u32("dflash.attention.value_length", head_dim as u32)
            .u32("dflash.rope.dimension_count", rope_dim as u32)
            .f32("dflash.rope.freq_base", 10_000.0)
            .f32("dflash.attention.layer_norm_rms_epsilon", 1e-5)
            .u32("dflash.attention.q_lora_rank", q_lora as u32)
            .u32("dflash.attention.output_group_count", output_groups as u32)
            .u32("dflash.attention.output_lora_rank", output_lora as u32)
            .u32("dflash.attention.sliding_window", window as u32)
            .u32("dflash.block_size", block as u32)
            .u32("dflash.expert_count", n_expert as u32)
            .u32("dflash.expert_used_count", used as u32)
            .u32("dflash.expert_feed_forward_length", expert_ff as u32)
            .u32("dflash.expert_shared_count", 1)
            .f32("dflash.expert_weights_scale", 1.5)
            .bool("dflash.expert_weights_norm", true)
            .u32("dflash.expert_gating_func", 4)
            .f32_array("dflash.swiglu_clamp_exp", &[10.0; 3])
            .f32_array("dflash.swiglu_clamp_shexp", &[10.0; 3])
            .u32_array("dflash.attention.compress_ratios", &[0, 0, 0])
            .u32("dflash.hyper_connection.count", hc as u32)
            .u32("dflash.hyper_connection.sinkhorn_iterations", 2)
            .f32("dflash.hyper_connection.epsilon", 1e-6)
            .bool("dflash.hyper_connection.single_pass", true)
            .u32_array("dflash.target_layers", &[0, 1, 2])
            .bool("dflash.sample_from_anchor", true)
            .bool("dflash.has_confidence_head", true)
            .u32("tokenizer.ggml.mask_token_id", 5)
            .str_array("tokenizer.ggml.tokens", &tokens);
        b = tensor(b, "fc.weight", &[3 * n_embd as u64, n_embd as u64], ma(GgmlType::Q6_K));
        b = tensor(b, "enc.output_norm.weight", &[n_embd as u64], GgmlType::F32);
        b = tensor(b, "output_norm.weight", &[n_embd as u64], GgmlType::F32);
        b = tensor(b, "markov_w1.weight", &[256, n_vocab as u64], ma(GgmlType::BF16));
        b = tensor(b, "markov_w2.weight", &[256, n_vocab as u64], ma(GgmlType::BF16));
        b = tensor(b, "conf_proj.weight", &[(n_embd + 256) as u64], GgmlType::F32);
        for l in 0..n_layer {
            let p = format!("blk.{l}");
            let name = |w: &str| format!("{p}.{w}");
            b = tensor(
                b,
                &name("attn_q_a.weight"),
                &[n_embd as u64, q_lora as u64],
                ma(GgmlType::Q8_0),
            );
            b = tensor(
                b,
                &name("attn_q_b.weight"),
                &[q_lora as u64, q_dim as u64],
                ma(GgmlType::Q6_K),
            );
            b = tensor(
                b,
                &name("attn_kv.weight"),
                &[n_embd as u64, head_dim as u64],
                ma(GgmlType::Q8_0),
            );
            b = tensor(
                b,
                &name("attn_output_a.weight"),
                &[group_cols as u64, o_lora as u64],
                ma(GgmlType::Q6_K),
            );
            b = tensor(
                b,
                &name("attn_output_b.weight"),
                &[o_lora as u64, n_embd as u64],
                ma(GgmlType::Q6_K),
            );
            b = tensor(
                b,
                &name("ffn_gate_shexp.weight"),
                &[n_embd as u64, expert_ff as u64],
                ma(GgmlType::Q6_K),
            );
            b = tensor(
                b,
                &name("ffn_up_shexp.weight"),
                &[n_embd as u64, expert_ff as u64],
                ma(GgmlType::Q6_K),
            );
            b = tensor(
                b,
                &name("ffn_down_shexp.weight"),
                &[expert_ff as u64, n_embd as u64],
                ma(GgmlType::Q8_0),
            );
            for e in ["ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"] {
                let dims = if e == "ffn_down_exps.weight" {
                    [expert_ff as u64, n_embd as u64, n_expert as u64]
                } else {
                    [n_embd as u64, expert_ff as u64, n_expert as u64]
                };
                b = tensor(b, &name(e), &dims, ma(GgmlType::IQ2_XXS));
            }
            for (w, dims, ty) in [
                ("attn_norm.weight", vec![n_embd as u64], GgmlType::F32),
                ("attn_sinks.weight", vec![n_head as u64], GgmlType::F32),
                ("attn_q_a_norm.weight", vec![q_lora as u64], GgmlType::F32),
                ("attn_kv_a_norm.weight", vec![head_dim as u64], GgmlType::F32),
                ("hc_attn_fn.weight", vec![wide as u64, n_mix as u64], ma(GgmlType::F32)),
                ("hc_attn_base.weight", vec![n_mix as u64], GgmlType::F32),
                ("hc_attn_scale.weight", vec![3], GgmlType::F32),
                ("hc_ffn_fn.weight", vec![wide as u64, n_mix as u64], ma(GgmlType::F32)),
                ("hc_ffn_base.weight", vec![n_mix as u64], GgmlType::F32),
                ("hc_ffn_scale.weight", vec![3], GgmlType::F32),
                ("ffn_norm.weight", vec![n_embd as u64], GgmlType::F32),
                ("ffn_gate_inp.weight", vec![n_embd as u64, n_expert as u64], ma(GgmlType::F32)),
                ("exp_probs_b.bias", vec![n_expert as u64], GgmlType::F32),
            ] {
                b = tensor(b, &name(w), &dims, ty);
            }
        }
        b.build()
    }

    pub(crate) fn write(tag: &str) -> PathBuf {
        let n = NEXT.fetch_add(1, Ordering::Relaxed);
        let path =
            std::env::temp_dir().join(format!("ares-dspark-{tag}-{}-{n}.gguf", std::process::id()));
        std::fs::write(&path, bytes()).unwrap();
        path
    }

    pub(crate) fn write_q8(tag: &str) -> PathBuf {
        let n = NEXT.fetch_add(1, Ordering::Relaxed);
        let path =
            std::env::temp_dir().join(format!("ares-dspark-{tag}-{}-{n}.gguf", std::process::id()));
        std::fs::write(&path, bytes_q8()).unwrap();
        path
    }
}

#[cfg(test)]
mod arena_tests {
    use super::test_support;
    use super::*;
    use ares_core::units::align_up;

    fn aligned(bytes: &[u64], align: u64) -> u64 {
        let mut cursor = 0u64;
        for &bytes in bytes {
            let at = align_up(cursor, align).unwrap();
            cursor = at + bytes.max(1);
        }
        cursor
    }

    #[test]
    fn the_device_arena_excludes_markov_w1_and_keeps_it_on_the_host() {
        let path = test_support::write("arena");
        let file = File::open(&path).unwrap();
        let w = file.weights().unwrap();
        let host = w.markov_w1_raw().len() as u64;
        let row = (file.config.markov_rank * 2) as u64;
        assert_eq!(host, row * file.config.n_vocab as u64);
        assert_eq!(file.host_bytes, host);
        assert_eq!(w.markov_w1.bytes().len() as u64, host);

        let mut bytes = vec![
            w.fc.bytes().len() as u64,
            (w.fc_out_norm.len() * 4) as u64,
            (w.output_norm.len() * 4) as u64,
            w.markov_w2.bytes().len() as u64,
            (w.conf_proj.len() * 4) as u64,
        ];
        let mut raw = bytes.iter().sum::<u64>();
        for l in &w.layers {
            for m in [
                &l.q_a,
                &l.q_b,
                &l.kv,
                &l.output_a,
                &l.output_b,
                &l.hc_attn_fn,
                &l.hc_ffn_fn,
                &l.router,
                &l.shared_gate,
                &l.shared_up,
                &l.shared_down,
            ] {
                bytes.push(m.bytes().len() as u64);
                raw += m.bytes().len() as u64;
            }
            for v in [
                &l.attn_norm,
                &l.attn_sinks,
                &l.q_a_norm,
                &l.kv_a_norm,
                &l.hc_attn_base,
                &l.hc_attn_scale,
                &l.hc_ffn_base,
                &l.hc_ffn_scale,
                &l.ffn_norm,
                &l.router_bias,
            ] {
                bytes.push((v.len() * 4) as u64);
                raw += (v.len() * 4) as u64;
            }
            for stack in [&l.gate_exps, &l.up_exps, &l.down_exps] {
                let len = (stack.expert_bytes() * stack.n_expert()) as u64;
                bytes.push(len);
                raw += len;
            }
        }
        assert_eq!(w.bytes_aligned(256), aligned(&bytes, 256));
        assert_eq!(file.bytes, aligned(&bytes, 256));
        assert_eq!(w.bytes(), raw);
        assert!(w.bytes_aligned(256) >= w.bytes());
        assert_eq!(file.config.pinned_staging_bytes(6), {
            let block = file.config.block as u64;
            let n = file.config.n_embd as u64;
            let hc = file.config.hc.count as u64;
            let experts = file.config.experts.count as u64;
            let vocab = file.config.n_vocab as u64;
            block * n * 4
                + block * n * 4
                + block * hc * n * 4
                + block * 8 * 4
                + block * experts * 4
                + block * vocab * 4
                + vocab * 4
                + 6 * 4
        });
        let _ = std::fs::remove_file(path);
    }
}
