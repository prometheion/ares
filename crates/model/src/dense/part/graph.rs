//! The layer graph of `qwen35`: what a block computes in its two halves (the
//! mixer, recurrent or attention, and the feed-forward part) and which
//! matrices read each half's normalised input. It is the architecture's
//! builder in the dense pipeline (`docs/dev/architecture/pipelines.md`); the
//! rest of the part runs it the same way for every block, on one device or
//! under a split.

use ares_gpu::{AttentionShape, DevicePtr, Gpu};
use ares_gpu::{LayerKernels as _, PlanBuffers as _, Stream as _};
use ares_runtime::{ModelError, Split};

use super::super::load::{AttentionW, BlockW, FfnW, Mat, MixerW, RecurrentW};
use super::products::Prepared;
use super::profile::Phase;
use super::{AttentionAt, Part, RecurrentAt, StepEnv};
use crate::blocks::invalid;
use crate::blocks::recurrent::Inputs;

/// A half of a block: what a device computes between two merges.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Half {
    Mixer,
    Ffn,
}

/// The norm weight of a half and the matrices that read the normalised rows
/// (a half with fewer than four names one twice).
pub(super) type Readers<'b> = (DevicePtr, [&'b Mat; 4]);

impl<B: Gpu> Part<B> {
    /// Enqueues block `i` of this part for the rows of the step.
    pub fn enqueue_block(&mut self, env: &StepEnv<'_, B>, i: usize) -> Result<(), ModelError> {
        if self.split == Split::Tensor {
            return Err(invalid("a block of a tensor split cannot be enqueued without its merges"));
        }
        self.dflash_tap(env, i)?;
        let block: BlockW = self.w.blocks[i].clone();
        match &block.mixer {
            MixerW::Recurrent(r) => {
                let at = self.recurrent_at[i].ok_or_else(|| invalid("recurrent state"))?;
                self.recurrent(env, &block, r, at)?;
            }
            MixerW::Attention(a) => {
                let at = self.attention_at[i].ok_or_else(|| invalid("attention pool"))?;
                self.attend(env, &block, a, at)?;
            }
            MixerW::Empty => self.zero_partial(env)?,
        }
        self.merge(env)?;
        match &block.ffn {
            Some(ffn) => self.ffn(env, &block, ffn)?,
            None => self.zero_partial(env)?,
        }
        self.merge(env)
    }

    pub(super) fn recurrent(
        &mut self,
        env: &StepEnv<'_, B>,
        block: &BlockW,
        r: &RecurrentW,
        at: RecurrentAt,
    ) -> Result<(), ModelError> {
        let (stream, dims, n) = (env.stream, env.dims, env.dims.n_rows);
        let s = self.s;
        let shape = r.shape;
        let deferred = env.segments.iter().any(|s| !s.direct);
        // A step that verifies drafts keeps the inputs of this block until its
        // commit; any other step uses the scratch every block shares.
        let scratch = Inputs {
            qkv: self.rows(s.w1, shape.conv_dim()),
            kv: self.rows(s.kv, shape.key_dim() + shape.value_dim()),
            alpha: self.rows(s.alpha, shape.n_v_heads),
            beta: self.rows(s.beta, shape.n_v_heads),
        };
        let io = self.rec.inputs(&at, deferred, scratch)?;
        let (z, o) = (self.rows(s.w2, shape.value_dim()), self.rows(s.o, shape.value_dim()));
        let q = self.rows(s.q, shape.key_dim());
        // SAFETY: every buffer is scratch of this part sized for the most
        // rows and the widest block, weights in the arena, or the state
        // arena with a slot per sequence (segments checked in `check`); the
        // kept buffers hold `window_rows` rows, which bounds a deferred step.
        unsafe {
            self.normed_input(env, self.w.at(block.attn_norm), &[&r.qkv, &r.z, &r.beta, &r.alpha])?;
            // The products of one input into separate outputs run side by side where the
            // backend can (Vulkan: no barrier between them, `Stream::next_independent`).
            self.product(stream, &r.qkv, n, io.qkv)?;
            stream.next_independent();
            self.product(stream, &r.z, n, z)?;
            stream.next_independent();
            self.product(stream, &r.beta, n, io.beta)?;
            stream.next_independent();
            self.product(stream, &r.alpha, n, io.alpha)?;
            self.mark(stream, Phase::Weights)?;
            self.rec.window(
                &self.layers,
                stream,
                env.step,
                dims,
                &at,
                self.eps,
                &io,
                q,
                o,
                self.w.at(r.taps),
                self.w.at(r.dt_bias),
                self.w.at(r.ssm_a),
                self.state.ptr(),
                self.state.slot_bytes(),
            )?;
            self.gated_norm(stream, r, o, z, n)?;
            self.mark(stream, Phase::Layers)?;
            self.product(stream, &r.out, n, self.rows(s.p, self.d))?;
        }
        self.mark(stream, Phase::Weights)
    }

    pub(super) fn attend(
        &mut self,
        env: &StepEnv<'_, B>,
        block: &BlockW,
        a: &AttentionW,
        at: AttentionAt,
    ) -> Result<(), ModelError> {
        let (stream, dims, n) = (env.stream, env.dims, env.dims.n_rows);
        let s = self.s;
        let kernels = self.attention.clone().ok_or_else(|| invalid("attention kernels"))?;
        let hd = at.geo.head_dim;
        let (hq, hkv) = (a.n_head * hd, a.n_kv * hd);
        let (qg, k_raw, v) = (self.rows(s.w1, 2 * hq), self.rows(s.w2, hkv), self.rows(s.v, hkv));
        let (q, gate) = (self.rows(s.q, hq), self.rows(s.kv, hq));
        let (k, o) = (self.rows(s.k, hkv), self.rows(s.o, hq));
        let rope = self.rows(s.rope, self.rope.dim);
        let shape = AttentionShape { n_head: a.n_head, n_kv_head: a.n_kv, head_dim: hd };
        // SAFETY: scratch and weights as in `recurrent`; the tables hold the
        // entries the plan names (the plan was built from their host copy)
        // and the pool the pages those entries name.
        unsafe {
            self.normed_input(env, self.w.at(block.attn_norm), &[&a.q, &a.k, &a.v])?;
            self.product(stream, &a.q, n, qg)?;
            stream.next_independent();
            self.product(stream, &a.k, n, k_raw)?;
            stream.next_independent();
            self.product(stream, &a.v, n, v)?;
            self.mark(stream, Phase::Weights)?;
            self.layers.attn_prep(
                stream,
                env.step,
                dims,
                shape,
                self.rope.dim,
                self.eps,
                qg,
                k_raw,
                self.w.at(a.q_norm),
                self.w.at(a.k_norm),
                rope,
                q,
                Some(gate),
                k,
            )?;
            let plan = self
                .plans
                .iter()
                .find(|(group, heads, _)| *group == self.group && *heads == a.n_kv)
                .map(|(_, _, plan)| plan)
                .ok_or_else(|| invalid("the step has no attention plan"))?;
            // The rows of a replay read cells that are cached already and
            // append none.
            self.kv.append(
                &kernels,
                stream,
                &at,
                plan.rows(),
                k,
                v,
                env.tables,
                env.pages,
                self.at(s.status),
                env.replay,
                self.row_base,
                n,
            )?;
            self.kv.attend(
                &kernels,
                stream,
                &at,
                plan,
                env.tables,
                env.pages,
                q,
                Some(gate),
                o,
                self.at(s.attn_state),
                1.0 / (self.attn_head_dim as f32).sqrt(),
                None,
            )?;
            self.mark(stream, Phase::Attention)?;
            self.prepare(stream, o, a.out.n_in, n, &[&a.out], Prepared::default())?;
            self.product(stream, &a.out, n, self.rows(s.p, self.d))?;
        }
        self.mark(stream, Phase::Weights)
    }

    pub(super) fn ffn(
        &mut self,
        env: &StepEnv<'_, B>,
        block: &BlockW,
        f: &FfnW,
    ) -> Result<(), ModelError> {
        let (stream, n) = (env.stream, env.dims.n_rows);
        let s = self.s;
        let inner = f.gate.n_out;
        let (gate, up) = (self.rows(s.gate, inner), self.rows(s.up, inner));
        // SAFETY: scratch and weights as in `recurrent`.
        unsafe {
            self.normed_input(env, self.w.at(block.post_norm), &[&f.gate, &f.up])?;
            self.product(stream, &f.gate, n, gate)?;
            stream.next_independent();
            self.product(stream, &f.up, n, up)?;
            self.mark(stream, Phase::Weights)?;
            self.swiglu(stream, gate, up, inner, n, &f.down)?;
            self.mark(stream, Phase::Layers)?;
            self.product(stream, &f.down, n, self.rows(s.p, self.d))?;
        }
        self.mark(stream, Phase::Weights)
    }

    /// Who reads the normalised residual stream in `half` of `block`, or
    /// `None` when this device holds nothing of that half.
    pub(super) fn readers<'b>(&self, block: &'b BlockW, half: Half) -> Option<Readers<'b>> {
        match half {
            Half::Mixer => match &block.mixer {
                MixerW::Recurrent(r) => {
                    Some((self.w.at(block.attn_norm), [&r.qkv, &r.z, &r.beta, &r.alpha]))
                }
                MixerW::Attention(a) => {
                    Some((self.w.at(block.attn_norm), [&a.q, &a.k, &a.v, &a.v]))
                }
                MixerW::Empty => None,
            },
            Half::Ffn => block
                .ffn
                .as_ref()
                .map(|f| (self.w.at(block.post_norm), [&f.gate, &f.up, &f.up, &f.up])),
        }
    }

    /// This device's partial result of `half` of block `i` for the rows of
    /// the group, into `p`.
    pub(super) fn half(
        &mut self,
        env: &StepEnv<'_, B>,
        i: usize,
        block: &BlockW,
        half: Half,
    ) -> Result<(), ModelError> {
        match half {
            Half::Mixer => match &block.mixer {
                MixerW::Recurrent(r) => {
                    let at = self.recurrent_at[i].ok_or_else(|| invalid("recurrent state"))?;
                    self.recurrent(env, block, r, at)
                }
                MixerW::Attention(a) => {
                    let at = self.attention_at[i].ok_or_else(|| invalid("attention pool"))?;
                    self.attend(env, block, a, at)
                }
                MixerW::Empty => self.zero_partial(env),
            },
            Half::Ffn => match &block.ffn {
                Some(ffn) => self.ffn(env, block, ffn),
                None => self.zero_partial(env),
            },
        }
    }
}
