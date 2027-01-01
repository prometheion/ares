//! The operations the halves of a layer are built from,
//! besides the products, the gated norm and SwiGLU of `products.rs`: where a half's input
//! and result are, the half's normed input and the head's, the recurrent block's inputs and
//! window, and the attention's preparation, append and attend. Each wraps the pipeline's state
//! (the step's scratch, the recurrent state's arena, the K/V group and the step's plans) so
//! that the graph names only what it computes.

use ares_gpu::{AttentionShape, DeviceBuffer as _, DevicePtr, Gpu};
use ares_gpu::{Kernels as _, LayerKernels as _, PlanBuffers as _};
use ares_runtime::ModelError;

use super::super::load::{AttentionW, BlockW, Mat, RecurrentW};
use super::graph::Half;
use super::profile::Phase;
use super::scratch::Scratch;
use super::{AttentionAt, Part, Prepared, RecurrentAt, StepEnv};
use crate::blocks::invalid;
use crate::blocks::recurrent::Inputs;

impl<B: Gpu> Part<B> {
    /// The offsets of the step's scratch, whose working buffers a layer graph writes its
    /// intermediate rows to ([`Part::rows`]).
    pub(crate) fn buffers(&self) -> Scratch {
        self.s
    }

    /// Where a half's result goes: the partial rows of the rows being enqueued.
    pub(crate) fn partial(&self) -> DevicePtr {
        self.rows(self.s.p, self.d)
    }

    /// The RMS norm of the residual stream with the weight of `half` of `block`, prepared for the
    /// half's products.
    pub(super) fn normed_half(
        &mut self,
        env: &StepEnv<'_, B>,
        block: &BlockW,
        half: Half,
    ) -> Result<(), ModelError> {
        let readers = self.readers(block, half).ok_or_else(|| invalid("a half with no readers"))?;
        // SAFETY: the weight is a norm of `d` values in this device's arena.
        unsafe { self.normed_input(env, readers.weight, readers.mats()) }
    }

    /// The rows whose logits are wanted, gathered from the residual stream with the output
    /// norm into the head's input.
    pub(crate) fn normed_head(&mut self, env: &StepEnv<'_, B>) -> Result<(), ModelError> {
        let (stream, dims) = (env.stream, env.dims);
        // SAFETY: `picked` holds `logit_rows` rows of `d` values and `n_out` is at most
        // `logit_rows` (checked in `check`); `x` holds the step's rows; the norm is `d` values
        // of the arena.
        unsafe {
            self.layers.gather_rows(
                stream,
                env.step,
                dims,
                self.at(self.s.x),
                Some(self.w.at(self.w.output_norm)),
                self.at(self.s.picked),
                self.d,
                self.eps,
            )?;
        }
        self.mark(stream, Phase::Layers)
    }

    /// Where the recurrent block of `state` reads its inputs from and writes them to, for a
    /// layer of weights `r`: a step that verifies drafts keeps them until its commit, any other
    /// step uses the scratch every layer shares.
    pub(crate) fn recurrent_inputs(
        &self,
        env: &StepEnv<'_, B>,
        state: &RecurrentAt,
        r: &RecurrentW,
    ) -> Result<Inputs, ModelError> {
        let (s, shape) = (self.s, r.shape);
        let deferred = env.segments.iter().any(|s| !s.direct);
        let scratch = Inputs {
            qkv: self.rows(s.w1, shape.conv_dim()),
            apart: None,
            kv: self.rows(s.kv, shape.kv_dim()),
            alpha: self.rows(s.alpha, shape.n_v_heads),
            beta: self.rows(s.beta, shape.beta_dim()),
        };
        self.rec.inputs(state, deferred, scratch)
    }

    /// The recurrent block's window over the rows of the step: the convolution (into `q` and
    /// `io.kv`) and the delta rule (into `out`), with the layer's weights `r`, on the state of
    /// every sequence.
    ///
    /// # Safety
    ///
    /// `io` must hold what the products wrote for the rows of the step ([`Part::recurrent_inputs`]),
    /// and `q` and `out` must address the rows of the step of the layer's keys and values.
    pub(crate) unsafe fn recurrent_window(
        &self,
        env: &StepEnv<'_, B>,
        state: &RecurrentAt,
        io: &Inputs,
        q: DevicePtr,
        out: DevicePtr,
        r: &RecurrentW,
    ) -> Result<(), ModelError> {
        // SAFETY: the caller's contract; the state arena has a slot per sequence (the segments
        // were checked in `check`), the weights are in the arena.
        unsafe {
            self.rec.window(
                &self.layers,
                env.stream,
                env.step,
                env.dims,
                state,
                io,
                q,
                out,
                self.w.at(r.taps),
                self.w.at(r.dt_bias),
                self.w.at(r.ssm_a),
                self.state.ptr(),
                self.state.slot_bytes(),
                env.trees.iter().any(|&tree| tree),
            )
        }
    }

    /// The attention's preparation of the rows of the step: the queries and their gate out of
    /// `qg` and the keys out of `k_raw`, normed with the layer's weights `a` and rotated at the
    /// rows' positions, into `q`, `gate` and `k`.
    ///
    /// # Safety
    ///
    /// The buffers must address the rows of the step of the widths `shape` gives them.
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn attention_prep(
        &self,
        env: &StepEnv<'_, B>,
        shape: AttentionShape,
        qg: DevicePtr,
        k_raw: DevicePtr,
        a: &AttentionW,
        q: DevicePtr,
        gate: Option<DevicePtr>,
        k: DevicePtr,
    ) -> Result<(), ModelError> {
        let rope_dim = if a.rope { self.rope.dim } else { 0 };
        let rope = self.rows(self.s.rope, self.rope.dim);
        // SAFETY: the caller's contract; the rotary rows are the step's (`enqueue_rope`).
        unsafe {
            self.layers.attn_prep(
                env.stream,
                env.step,
                env.dims,
                shape,
                rope_dim,
                self.eps,
                qg,
                k_raw,
                a.q_norm.map(|norm| self.w.at(norm)),
                a.k_norm.map(|norm| self.w.at(norm)),
                rope,
                q,
                gate,
                k,
            )?;
        }
        Ok(())
    }

    /// The attention plan of the step for this device's `n_kv` KV heads and sliding
    /// `window` of a layer.
    pub(crate) fn attention_plan(
        &self,
        ring: bool,
        n_kv: u32,
        window: Option<u32>,
    ) -> Result<&B::PlanBuffers, ModelError> {
        self.plans
            .iter()
            .find(|(group, r, heads, w, _)| {
                *group == self.group && *r == ring && *heads == n_kv && *w == window
            })
            .map(|(_, _, _, _, plan)| plan)
            .ok_or_else(|| invalid("the step has no attention plan"))
    }

    /// The keys `k` and values `v` of the rows of the step appended to the pool of `state` (a
    /// replay's rows append none to the shared pages; ring layers still write them to rebuild
    /// their rings). `n_kv` is this device's KV heads of the layer.
    ///
    /// # Safety
    ///
    /// The buffers must address the rows of the step of the layer's widths; the tables of the
    /// step hold the entries its plan names.
    pub(crate) unsafe fn append(
        &self,
        env: &StepEnv<'_, B>,
        state: &AttentionAt,
        n_kv: u32,
        k: DevicePtr,
        v: DevicePtr,
    ) -> Result<(), ModelError> {
        let kernels = self.attention.clone().ok_or_else(|| invalid("attention kernels"))?;
        let plan = self.attention_plan(state.kv.ring, n_kv, state.kv.window)?;
        let (group, pool, replay) = if state.kv.ring {
            let group = self.ring_kv.as_ref().ok_or_else(|| invalid("no sliding-window ring"))?;
            let pool =
                self.ring_pool.as_ref().ok_or_else(|| invalid("no sliding-window ring"))?.ptr();
            (group, pool, &[][..])
        } else {
            (&self.kv, env.pages, env.replay)
        };
        // SAFETY: the caller's; the ring group's table is its own and mapped
        // to the per-sequence ring pages.
        unsafe {
            if env.trees.iter().any(|t| *t) {
                group.save_tree_kv(env.stream, &state.kv, k, v, env.dims.n_rows)?;
            }
            group.append(
                &kernels,
                env.stream,
                &state.kv,
                plan.rows(),
                k,
                v,
                self.step_tables(env),
                pool,
                self.at(self.s.status),
                replay,
                self.row_base,
                env.dims.n_rows,
            )
        }
    }

    /// The attention of the queries `q` of the rows of the step over every sequence's cells of
    /// `state` into `out`, gated by `gate`, with the scores scaled by `scale` (K and V beyond
    /// VRAM read from `stage`, where they are staged).
    ///
    /// # Safety
    ///
    /// As [`Part::append`], behind it.
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn attend(
        &self,
        env: &StepEnv<'_, B>,
        state: &AttentionAt,
        n_kv: u32,
        q: DevicePtr,
        gate: Option<DevicePtr>,
        out: DevicePtr,
        scale: f32,
        stage: Option<DevicePtr>,
    ) -> Result<(), ModelError> {
        let kernels = self.attention.clone().ok_or_else(|| invalid("attention kernels"))?;
        let plan = self.attention_plan(state.kv.ring, n_kv, state.kv.window)?;
        let (group, pool) = if state.kv.ring {
            let group = self.ring_kv.as_ref().ok_or_else(|| invalid("no sliding-window ring"))?;
            let pool =
                self.ring_pool.as_ref().ok_or_else(|| invalid("no sliding-window ring"))?.ptr();
            (group, pool)
        } else {
            (&self.kv, env.pages)
        };
        // SAFETY: the caller's; for a ring layer the pool is the ring buffer
        // and the group's own table maps tiles to the sequence's ring.
        unsafe {
            group.attend(
                &kernels,
                env.stream,
                &state.kv,
                plan,
                self.step_tables(env),
                pool,
                q,
                gate,
                out,
                self.at(self.s.attn_state),
                self.room_together(),
                scale,
                stage,
            )
        }
    }

    /// The scratch in which the rows of a prompt that read their picked cells together keep
    /// their tiles: the block scores, which the selection in front was the last to read.
    fn room_together(&self) -> (DevicePtr, u64) {
        match &self.indexer {
            Some(index) if index.listed.iter().any(|l| l.group == self.group) => {
                (self.at(self.s.scores), self.s.scores_bytes)
            }
            _ => (DevicePtr::NULL, 0),
        }
    }

    pub(crate) fn attention_scale(&self) -> f32 {
        1.0 / (self.attn_head_dim as f32).sqrt()
    }

    /// The address of a f32 vector of the weights at `offset`.
    pub(crate) fn weight_at(&self, offset: u64) -> DevicePtr {
        self.w.at(offset)
    }

    /// RMS-normalises `rows` rows of `n` f32 values from `x` to `y` with an optional weight.
    ///
    /// # Safety
    ///
    /// `x`, `y` and `weight` (when not null) must address their values on the stream's
    /// device.
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn normalise_rows(
        &self,
        stream: &B::Stream,
        x: DevicePtr,
        weight: DevicePtr,
        y: DevicePtr,
        n: u32,
        rows: u32,
        eps: f32,
    ) -> Result<(), ModelError> {
        // SAFETY: the caller's contract.
        Ok(unsafe { self.kernels.rms_norm_f32(stream, x, weight, y, n, rows, eps) }?)
    }

    /// Norms the embedding rows of the step at `x` in place, without a weight, for a model whose
    /// embeddings pass through a norm before the first layer ([`crate::pipeline::Shape::embedding_norm`]).
    pub(crate) fn norm_embedding(
        &self,
        env: &StepEnv<'_, B>,
        x: DevicePtr,
    ) -> Result<(), ModelError> {
        if !self.embedding_norm {
            return Ok(());
        }
        // SAFETY: `x` holds the step's rows of `d` values on the stream's device.
        unsafe {
            self.normalise_rows(
                env.stream,
                x,
                DevicePtr::NULL,
                x,
                self.d,
                env.dims.n_rows,
                self.eps,
            )
        }
    }

    /// Applies the post-norm with `weight` in place to the partial rows of the step.
    pub(crate) fn post_norm_partial(
        &mut self,
        env: &StepEnv<'_, B>,
        weight: DevicePtr,
    ) -> Result<(), ModelError> {
        let n = env.dims.n_rows;
        let p = self.rows(self.s.p, self.d);
        // SAFETY: `p` holds the step's rows of `d` values; the weight is in the arena.
        unsafe {
            self.normalise_rows(env.stream, p, weight, p, self.d, n, self.post_norm_eps)?;
        }
        self.mark(env.stream, Phase::Layers)
    }

    /// Scales and soft-caps the logits of `rows` rows of `stride` values in place with
    /// the model's scale and cap.
    pub(crate) fn transform_logits(
        &self,
        stream: &B::Stream,
        logits: DevicePtr,
        rows: u32,
        stride: u32,
    ) -> Result<(), ModelError> {
        if self.logit_scale == 1.0 && self.logit_softcap.is_none() {
            return Ok(());
        }
        // SAFETY: the caller's contract; `logits` holds `rows * stride` f32 values.
        Ok(unsafe {
            self.kernels.scale_softcap_f32(
                stream,
                logits,
                rows.saturating_mul(stride),
                self.logit_scale,
                self.logit_softcap.unwrap_or(0.0),
            )
        }?)
    }

    /// Prepares `n` rows of `n_in` values at `x` for the products with `mats`, by a launch of
    /// its own.
    ///
    /// # Safety
    ///
    /// `x` must address `n * n_in` f32 values on the stream's device.
    pub(crate) unsafe fn prepare_for(
        &self,
        stream: &B::Stream,
        x: DevicePtr,
        n_in: u32,
        n: u32,
        mats: &[&Mat],
    ) -> Result<(), ModelError> {
        // SAFETY: the caller's contract.
        unsafe { self.prepare(stream, x, n_in, n, mats, Prepared::default()) }
    }
}
