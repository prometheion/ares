//! The tensors of a DSpark drafter by role.

use ares_gguf::Gguf;

use crate::deepseek41::dspark::config::Config;
use crate::deepseek41::error::Result;
use crate::deepseek41::weights::{MoeWeights, StreamMixer};
use crate::files::{Matrix, Table};

const OF: &str = "the DSpark drafter";

/// One drafting block of the DSpark drafter.
#[derive(Clone, Debug)]
pub struct Layer<'g> {
    /// RMS norm in front of attention (`blk.N.attn_norm.weight`).
    pub attn_norm: Vec<f32>,
    /// Learned attention sink per head (`blk.N.attn_sinks.weight`).
    pub attn_sinks: Vec<f32>,
    /// Low-rank query projection (`blk.N.attn_q_a.weight`).
    pub q_a: Matrix<'g>,
    /// Norm of the low-rank query (`blk.N.attn_q_a_norm.weight`).
    pub q_a_norm: Vec<f32>,
    /// High-rank query projection (`blk.N.attn_q_b.weight`).
    pub q_b: Matrix<'g>,
    /// Shared key/value projection (`blk.N.attn_kv.weight`).
    pub kv: Matrix<'g>,
    /// Norm of the key/value row (`blk.N.attn_kv_a_norm.weight`).
    pub kv_a_norm: Vec<f32>,
    /// Grouped output projection (`blk.N.attn_output_a.weight`).
    pub output_a: Matrix<'g>,
    /// Output mixing projection (`blk.N.attn_output_b.weight`).
    pub output_b: Matrix<'g>,
    /// Attention hyper-connection mixer (`blk.N.hc_attn_*`).
    pub hc_attn: StreamMixer<'g>,
    /// Feed-forward hyper-connection mixer (`blk.N.hc_ffn_*`).
    pub hc_ffn: StreamMixer<'g>,
    /// RMS norm in front of the feed-forward part (`blk.N.ffn_norm.weight`).
    pub ffn_norm: Vec<f32>,
    /// The mixture of experts (`blk.N.ffn_*`, `exp_probs_b.bias`).
    pub moe: MoeWeights<'g>,
}

/// Every tensor of a DSpark drafter, borrowed from its mapped file.
#[derive(Clone, Debug)]
pub struct Weights<'g> {
    /// Tap fusion (`fc.weight`), `targets * n_embd` to `n_embd`.
    pub fc: Matrix<'g>,
    /// Norm after the tap fusion (`enc.output_norm.weight`).
    pub enc_output_norm: Vec<f32>,
    /// Final norm before the target output head (`output_norm.weight`).
    pub output_norm: Vec<f32>,
    /// Markov embedding, one row per vocabulary token (`markov_w1.weight`).
    pub markov_w1: Matrix<'g>,
    /// Markov head, one row per vocabulary token (`markov_w2.weight`).
    pub markov_w2: Matrix<'g>,
    /// Confidence projection over `[hidden, markov embedding]`
    /// (`conf_proj.weight`).
    pub conf_proj: Vec<f32>,
    /// The drafting layers.
    pub layers: Vec<Layer<'g>>,
}

impl<'g> Weights<'g> {
    /// Builds the table for `config` from the drafter file `gguf`.
    pub fn load(gguf: &'g Gguf, config: &Config) -> Result<Self> {
        let mut table = Table::new(gguf);
        let c = config;
        let n = c.n_embd;
        let taps = c.target_layers.len() * n;
        let wide = c.hc.count * n;
        let n_mix = c.hc.count * (2 + c.hc.count);
        let q_dim = c.n_head * c.head_dim;
        let group_cols = q_dim / c.output_groups;
        let o_lora = c.output_groups * c.output_lora_rank;

        let fc = table.matrix("fc.weight", taps, n)?;
        let enc_output_norm = table.vector("enc.output_norm.weight", n)?;
        let output_norm = table.vector("output_norm.weight", n)?;
        let markov_w1 = table.matrix("markov_w1.weight", c.markov_rank, c.n_vocab)?;
        let markov_w2 = table.matrix("markov_w2.weight", c.markov_rank, c.n_vocab)?;
        let conf_proj = table.vector("conf_proj.weight", n + c.markov_rank)?;

        let mut layers = Vec::with_capacity(c.n_layer);
        for layer in 0..c.n_layer {
            let name = |what: &str| format!("blk.{layer}.{what}");
            let mixer = |table: &mut Table<'g>, which: &str| -> Result<StreamMixer<'g>> {
                Ok(StreamMixer {
                    function: table.matrix(
                        &format!("blk.{layer}.hc_{which}_fn.weight"),
                        wide,
                        n_mix,
                    )?,
                    base: table.vector(&format!("blk.{layer}.hc_{which}_base.weight"), n_mix)?,
                    scale: table.vector(&format!("blk.{layer}.hc_{which}_scale.weight"), 3)?,
                })
            };
            let router_bias = table.vector(&name("exp_probs_b.bias"), c.experts.count)?;
            layers.push(Layer {
                attn_norm: table.vector(&name("attn_norm.weight"), n)?,
                attn_sinks: table.vector(&name("attn_sinks.weight"), c.n_head)?,
                q_a: table.matrix(&name("attn_q_a.weight"), n, c.q_lora_rank)?,
                q_a_norm: table.vector(&name("attn_q_a_norm.weight"), c.q_lora_rank)?,
                q_b: table.matrix(&name("attn_q_b.weight"), c.q_lora_rank, q_dim)?,
                kv: table.matrix(&name("attn_kv.weight"), n, c.head_dim)?,
                kv_a_norm: table.vector(&name("attn_kv_a_norm.weight"), c.head_dim)?,
                output_a: table.matrix(&name("attn_output_a.weight"), group_cols, o_lora)?,
                output_b: table.matrix(&name("attn_output_b.weight"), o_lora, n)?,
                hc_attn: mixer(&mut table, "attn")?,
                hc_ffn: mixer(&mut table, "ffn")?,
                ffn_norm: table.vector(&name("ffn_norm.weight"), n)?,
                moe: MoeWeights {
                    router: table.matrix(&name("ffn_gate_inp.weight"), n, c.experts.count)?,
                    router_bias_vl: router_bias.clone(),
                    router_bias,
                    shared_gate: table.matrix(&name("ffn_gate_shexp.weight"), n, c.experts.ff)?,
                    shared_up: table.matrix(&name("ffn_up_shexp.weight"), n, c.experts.ff)?,
                    shared_down: table.matrix(&name("ffn_down_shexp.weight"), c.experts.ff, n)?,
                    gate_exps: table.experts(
                        &name("ffn_gate_exps.weight"),
                        n,
                        c.experts.ff,
                        c.experts.count,
                    )?,
                    up_exps: table.experts(
                        &name("ffn_up_exps.weight"),
                        n,
                        c.experts.ff,
                        c.experts.count,
                    )?,
                    down_exps: table.experts(
                        &name("ffn_down_exps.weight"),
                        c.experts.ff,
                        n,
                        c.experts.count,
                    )?,
                },
            });
        }
        table.finish(OF, |_| true)?;
        Ok(Self { fc, enc_output_norm, output_norm, markov_w1, markov_w2, conf_proj, layers })
    }
}
