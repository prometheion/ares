//! The mixture's side of the halves of a layer both pipelines share (`pipeline/halves.rs`): what
//! a part does for each operation, with the mixture's kernels. The products of a decode step
//! read int8 rows (the mixed input the read left at `m`, the core's output quantized into
//! `act`); a wide step's read the forms its types ask for (`part/wide.rs`). An
//! attention layer reads its indexer's window, commit and selection (`blocks/indexer.rs`) and, on lent VRAM or in a pass, the K and
//! V beyond VRAM from a stage.

use ares_gpu::{ActivationForm, AttentionShape, CommitSet, DevicePtr};
use ares_runtime::ModelError;

use super::{AttentionAt, Part, Phase, RecurrentAt, StepEnv, kv_layer};
use crate::blocks::indexer::{Carry, Keys, Selection};
use crate::blocks::invalid;
use crate::blocks::recurrent::Inputs;
use crate::mixture::backend::prelude::*;
use crate::pipeline::halves::{Buffer, Input, Mark, Ops};
use crate::pipeline::shape::QueryNorm;
use crate::pipeline::weights::{AttentionW, IndexerW, Mat, RecurrentW};

impl<B: MixtureGpu> Part<B> {
    /// Where the indexer of layer `at` keeps its pooled keys.
    fn index_key_table(&self, env: &StepEnv<'_, B>, at: &AttentionAt) -> Keys {
        Keys {
            table: self.tables.ptr().offset(4 * u64::from(self.opts.table_entries())),
            pool: env.pools.offset(at.key_pool),
        }
    }

    /// Where the rows of the step's plan are in the inbox.
    fn plan_rows(&self) -> Result<DevicePtr, ModelError> {
        let step_plan = self.plan.as_ref().ok_or_else(|| invalid("the step has no plan"))?;
        // SAFETY: the plan's bytes are in the inbox for the whole step.
        Ok(unsafe { step_plan.plan.on_device(self.inbox_at(self.f.inbox.plan)) }.rows())
    }
}

impl<B: MixtureGpu> Ops for Part<B> {
    type Env<'e> = StepEnv<'e, B>;
    type RecurrentAt = RecurrentAt;
    /// The layer's index in the part, and where its pools and state are.
    type AttentionAt = (usize, AttentionAt);

    fn buffer(&self, b: Buffer, _width: u32) -> Result<DevicePtr, ModelError> {
        let s = self.f.s;
        Ok(self.at(match b {
            Buffer::Z | Buffer::KeyRaw => s.w2,
            Buffer::Query => s.q,
            Buffer::Out => s.o,
            Buffer::QueryGate => s.w1,
            Buffer::Value => s.v,
            Buffer::Key => s.k,
            Buffer::Gate => s.agate,
            Buffer::IndexQuery => s.iq,
            Buffer::IndexWeight => s.iw,
        }))
    }

    fn partial(&self) -> DevicePtr {
        self.at(self.f.s.p)
    }

    fn independent(&self, _env: &StepEnv<'_, B>) {
        // A CUDA stream runs its launches in order.
    }

    fn mark(&mut self, env: &StepEnv<'_, B>, mark: Mark) -> Result<(), ModelError> {
        let phase = match mark {
            Mark::Products => Phase::Dense,
            Mark::Recurrent => Phase::Recurrent,
            Mark::Attention => Phase::Attention,
        };
        Part::mark(self, env.stream, phase)
    }

    unsafe fn prepare_input(&self, env: &StepEnv<'_, B>) -> Result<(), ModelError> {
        // SAFETY: the rows were written by the read of the half.
        unsafe { self.prepare_mixed(env.stream, env.record.dims().n_rows) }
    }

    unsafe fn product(
        &self,
        env: &StepEnv<'_, B>,
        m: &Mat,
        x: Input,
        y: DevicePtr,
    ) -> Result<(), ModelError> {
        let s = self.f.s;
        let rows = env.record.dims().n_rows;
        let (act, src) = match x {
            Input::Half => (self.at(s.m), self.act_values(s.m, self.n, rows)),
            Input::Core => (self.at(s.act), self.at(s.o)),
        };
        // SAFETY: the caller's.
        unsafe { Part::product(self, env.stream, m, act, src, y, rows) }
    }

    unsafe fn product_two(
        &self,
        env: &StepEnv<'_, B>,
        a: &Mat,
        ya: DevicePtr,
        b: &Mat,
        yb: DevicePtr,
        x: Input,
    ) -> Result<(), ModelError> {
        let s = self.f.s;
        let rows = env.record.dims().n_rows;
        let (act, src) = match x {
            Input::Half => (self.at(s.m), self.act_values(s.m, self.n, rows)),
            Input::Core => (self.at(s.act), self.at(s.o)),
        };
        // SAFETY: the caller's.
        unsafe { Part::product_two(self, env.stream, a, ya, b, yb, None, act, src, rows) }
    }

    unsafe fn prepare_for(
        &self,
        env: &StepEnv<'_, B>,
        x: DevicePtr,
        n_in: u32,
        mats: &[&Mat],
    ) -> Result<(), ModelError> {
        let (stream, rows, s) = (env.stream, env.record.dims().n_rows, self.f.s);
        // SAFETY: `x` holds the step's rows of `n_in` values (the caller's); the forms go to
        // scratch of this part sized for the widest.
        unsafe {
            if !Self::is_wide(rows) {
                return Ok(self.kernels.quantize_activations(
                    stream,
                    x,
                    self.at(s.act),
                    n_in,
                    rows,
                )?);
            }
            // The forms the products read: both where the types differ.
            if self.wide_f16(rows) {
                let to = self.at(s.out_f16);
                self.kernels.prepare_activations(stream, ActivationForm::F16, x, to, n_in, rows)?;
            }
            if mats.iter().any(|m| self.reads_int8(rows, m)) {
                let to = self.at(s.act);
                self.kernels.prepare_activations(
                    stream,
                    ActivationForm::Int8,
                    x,
                    to,
                    n_in,
                    rows,
                )?;
            }
        }
        Ok(())
    }

    fn recurrent_inputs(
        &self,
        env: &StepEnv<'_, B>,
        at: &RecurrentAt,
        r: &RecurrentW,
    ) -> Result<Inputs, ModelError> {
        let s = self.f.s;
        let deferred = env.segments.iter().any(|s| !s.direct);
        // A step that verifies drafts keeps the inputs of this layer until its commit; any
        // other step uses the scratch every layer shares.
        let scratch = Inputs {
            qkv: self.at(s.w1),
            apart: r.qkv.is_apart().then(|| env.record.dims().n_rows),
            kv: self.at(s.kv),
            alpha: self.at(s.alpha),
            beta: self.at(s.beta),
        };
        self.rec.inputs(at, deferred, scratch)
    }

    unsafe fn recurrent_window(
        &self,
        env: &StepEnv<'_, B>,
        at: &RecurrentAt,
        io: &Inputs,
        q: DevicePtr,
        out: DevicePtr,
        r: &RecurrentW,
    ) -> Result<(), ModelError> {
        let step = self.inbox_at(self.f.inbox.record);
        // SAFETY: the caller's; the state arena has a slot per sequence (segments checked in
        // `check`), the kept buffers hold `window_rows` rows, which bounds a deferred step.
        unsafe {
            self.rec.window(
                &self.layers,
                env.stream,
                step,
                env.record.dims(),
                at,
                io,
                q,
                out,
                self.w.at(r.taps),
                self.w.at(r.dt_bias),
                self.w.at(r.ssm_a),
                self.state.ptr(),
                self.f.slot_bytes,
                env.trees.iter().any(|&tree| tree),
            )
        }
    }

    unsafe fn gated_norm(
        &self,
        env: &StepEnv<'_, B>,
        r: &RecurrentW,
        o: DevicePtr,
        z: DevicePtr,
    ) -> Result<(), ModelError> {
        let (stream, rows, s, shape) = (env.stream, env.record.dims().n_rows, self.f.s, r.shape);
        let weight = (self.w.at(r.ssm_norm), r.norm_heads);
        // An adapted output projection reads the gated norm's f32 values as its low-rank
        // delta's input; the fused kernels write them too when this matrix is adapted.
        let f32_out = (r.out.lora != crate::pipeline::weights::NO_LORA
            && self.lora_group_active(r.out.lora))
        .then_some(o);
        // SAFETY: the caller's; the forms go to scratch of this part sized for the widest.
        unsafe {
            // The forms the products of a wide step read: both where the types differ.
            if self.wide_f16(rows) {
                self.layers.gated_norm_f16(
                    stream,
                    self.recurrent_norm,
                    o,
                    z,
                    weight,
                    self.at(s.out_f16),
                    rows,
                    shape.n_v_heads,
                    shape.head_v_dim,
                    self.eps,
                    f32_out,
                )?;
            }
            if self.reads_int8(rows, &r.out) {
                self.layers.gated_norm_quant(
                    stream,
                    self.recurrent_norm,
                    o,
                    z,
                    weight,
                    self.at(s.act),
                    rows * shape.n_v_heads,
                    shape.head_v_dim,
                    self.eps,
                    f32_out,
                )?;
            }
        }
        Ok(())
    }

    fn head_dim(&self, _at: &(usize, AttentionAt)) -> u32 {
        self.attn_head_dim
    }

    fn index_keys(
        &self,
        env: &StepEnv<'_, B>,
        (_, at): &(usize, AttentionAt),
    ) -> Result<DevicePtr, ModelError> {
        let deferred = env.segments.iter().any(|s| !s.direct);
        match (&self.kept_raw, deferred) {
            (Some(kept), true) => Ok(kept.ptr().offset(at.kept_raw)),
            (None, true) => Err(invalid("no draft windows were reserved")),
            _ => Ok(self.at(self.f.s.raw)),
        }
    }

    unsafe fn attention_prep(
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
        let step = self.inbox_at(self.f.inbox.record);
        // SAFETY: the caller's.
        unsafe {
            Ok(self.layers.attn_prep(
                env.stream,
                step,
                env.record.dims(),
                shape,
                if a.rope { self.rope.dim } else { 0 },
                self.eps,
                qg,
                k_raw,
                a.q_norm.map(|norm| self.w.at(norm)),
                a.k_norm.map(|norm| self.w.at(norm)),
                self.at(self.f.s.rope),
                q,
                gate,
                k,
            )?)
        }
    }

    unsafe fn append(
        &self,
        env: &StepEnv<'_, B>,
        (_, at): &(usize, AttentionAt),
        _n_kv: u32,
        k: DevicePtr,
        v: DevicePtr,
    ) -> Result<(), ModelError> {
        let kernels = self.attention.clone().ok_or_else(|| invalid("no attention kernels"))?;
        let layer = kv_layer(&self.f, at);
        let rows = env.record.dims().n_rows;
        // SAFETY: the caller's; the plan's bytes are in the inbox for the whole step.
        unsafe {
            if env.trees.iter().any(|t| *t) {
                self.group()?.save_tree_kv(env.stream, &layer, k, v, rows)?;
            }
            self.group()?.append(
                &kernels,
                env.stream,
                &layer,
                self.plan_rows()?,
                k,
                v,
                self.tables.ptr(),
                env.pools,
                self.at(self.f.s.status),
                env.replay,
                0,
                rows,
            )
        }
    }

    unsafe fn index_input(
        &self,
        env: &StepEnv<'_, B>,
        ix: &IndexerW,
        to: DevicePtr,
    ) -> Result<(), ModelError> {
        let (n, rows) = (self.n, env.record.dims().n_rows);
        let (x, weight) = (self.act_values(self.f.s.m, n, rows), self.w.at(ix.q_norm));
        let (bias, eps) = (weight.offset(u64::from(n) * 4), self.f.indexer.norm.eps());
        // SAFETY: the caller's; the biases lie behind the weights (`IndexerTensors::checked`), and
        // the read of the half left its plain f32 rows behind the quantized ones.
        Ok(unsafe { self.kernels.layer_norm_f32(env.stream, x, weight, bias, to, n, rows, eps) }?)
    }

    unsafe fn index(
        &self,
        env: &StepEnv<'_, B>,
        (_, at): &(usize, AttentionAt),
        ix: &IndexerW,
        iq: DevicePtr,
        raw: DevicePtr,
    ) -> Result<(), ModelError> {
        let (stream, dims) = (env.stream, env.record.dims());
        let step = self.inbox_at(self.f.inbox.record);
        let rope = self.at(self.f.s.rope);
        let keys = self.index_key_table(env, at);
        let carry = Carry { at: self.state.ptr().offset(at.carry), stride: self.f.slot_bytes / 4 };
        let plan_rows = self.plan_rows()?;
        let norms = (self.w.at(ix.q_norm), self.w.at(ix.k_norm));
        let indexer = self.f.indexer;
        // SAFETY: the caller's; the key table and pool hold the entries the plan names.
        unsafe {
            indexer.window::<B>(
                &self.q4.indexer,
                stream,
                step,
                dims,
                plan_rows,
                (ix.query_norm == QueryNorm::Heads).then_some(iq),
                raw,
                norms,
                rope,
                iq,
                carry,
                keys,
            )?;
            indexer.commit::<B>(
                &self.q4.indexer,
                stream,
                step,
                dims,
                CommitSet::Direct,
                plan_rows,
                raw,
                rope,
                carry,
            )
        }
    }

    fn far_stage(
        &mut self,
        env: &StepEnv<'_, B>,
        (i, at): &(usize, AttentionAt),
    ) -> Result<Option<DevicePtr>, ModelError> {
        let (s, geo) = (self.f.s, self.f.geo);
        let layer = kv_layer(&self.f, at);
        // A step on lent VRAM reads the layer's K and V beyond VRAM from a copy, made behind
        // the append that wrote this step's cells there; a micro-batch of a pass reads the copy
        // in the pass's loan, which it brings up to date behind its own append (`part/pass.rs`).
        if self.on_loan && s.far_stage_len > 0 && !self.far_runs.is_empty() {
            let to = self.at(s.far_stage);
            let slots = (s.far_stage_len / geo.converted_entry_bytes()) as u32;
            for run in &self.far_runs {
                let run = run.start.min(slots)..run.end.min(slots);
                self.group()?.copy_far(env.stream, &layer, run, to)?;
            }
            return Ok(Some(to));
        }
        self.pass_stage(env, *i, &layer)
    }

    unsafe fn select(
        &self,
        env: &StepEnv<'_, B>,
        (_, at): &(usize, AttentionAt),
        iq: DevicePtr,
        weights: Option<DevicePtr>,
    ) -> Result<(), ModelError> {
        let step_plan = self.plan.as_ref().ok_or_else(|| invalid("the step has no plan"))?;
        if step_plan.hands.is_none() {
            return Ok(());
        }
        let (s, ib) = (self.f.s, self.f.inbox);
        let base = self.inbox_at(ib.plan);
        let (items, ranges) = step_plan.plan.list_arrays();
        // SAFETY: the plan's bytes are in the inbox at `base` for the whole step.
        let plan_rows = unsafe { step_plan.plan.on_device(base) }.rows();
        let tables = self.tables.ptr();
        let selection = Selection {
            plan_rows,
            u: iq,
            weights,
            keys: self.index_key_table(env, at),
            scores: self.at(s.scores),
            // Without exact entries every entry is in the pool of stored formats: one list.
            kinds: self.group()?.has_exact().then_some(tables),
            ranges: base.offset(ranges),
            counts: self.at(s.counts),
            rows: env.record.dims().n_rows,
            max_blocks: step_plan.max_blocks,
            cells: self.opts.cells,
            hands: self.inbox_at(ib.hands_at(u64::from(env.record.dims().n_rows))),
            items: base.offset(items),
        };
        // SAFETY: the caller's; the plan's bytes are in the inbox for the whole step.
        unsafe { self.f.indexer.select::<B>(&self.q4.indexer, env.stream, &selection) }
    }

    unsafe fn attend(
        &self,
        env: &StepEnv<'_, B>,
        (_, at): &(usize, AttentionAt),
        _n_kv: u32,
        q: DevicePtr,
        gate: Option<DevicePtr>,
        o: DevicePtr,
        stage: Option<DevicePtr>,
    ) -> Result<(), ModelError> {
        let kernels = self.attention.clone().ok_or_else(|| invalid("no attention kernels"))?;
        let step_plan = self.plan.as_ref().ok_or_else(|| invalid("the step has no plan"))?;
        let layer = kv_layer(&self.f, at);
        let geo = self.f.geo;
        // SAFETY: the caller's; the plan's bytes are in the inbox for the whole step.
        unsafe {
            let buffers = step_plan.plan.on_device(self.inbox_at(self.f.inbox.plan));
            // Rows that read in place bring the far blocks they read into the copies
            // (`blocks/far/copies.rs`): the blocks of their lists, or every block they see within
            // the dense limit. A step that reads a copy of the far slots does not, nor one whose
            // sequences have no far page.
            if stage.is_none() && step_plan.far {
                let lists = match step_plan.hands {
                    Some(_) => {
                        let (s, base) = (self.f.s, self.inbox_at(self.f.inbox.plan));
                        let (_, ranges) = step_plan.plan.list_arrays();
                        (base.offset(ranges), self.at(s.counts), self.f.indexer.list_cap())
                    }
                    None => (DevicePtr::NULL, DevicePtr::NULL, 0),
                };
                self.group()?.resolve_far(
                    &kernels,
                    env.stream,
                    &layer,
                    (buffers.rows(), env.record.dims().n_rows),
                    lists,
                    self.tables.ptr(),
                )?;
            }
            self.group()?.attend(
                &kernels,
                env.stream,
                &layer,
                &buffers,
                self.tables.ptr(),
                env.pools,
                q,
                gate,
                o,
                self.at(self.f.s.attn_state),
                // The selection in front of this was the last to read the block scores.
                match step_plan.hands {
                    Some(_) => (self.at(self.f.s.scores), self.f.s.scores_bytes),
                    None => (DevicePtr::NULL, 0),
                },
                1.0 / (geo.head_dim as f32).sqrt(),
                stage,
            )
        }
    }
}
