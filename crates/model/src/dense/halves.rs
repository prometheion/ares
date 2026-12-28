//! The dense pipeline's side of the halves of a layer: what its part does for each operation of
//! the halves both pipelines share (`pipeline/halves.rs`, [`Ops`]), from the operations of the
//! part (`part/ops.rs`, `part/products.rs`), and its feed-forward half, SwiGLU. The layer loop
//! (`part/graph.rs`) calls them between its read and write of the half.

use ares_gpu::{AttentionShape, DevicePtr, Gpu, RecurrentShape, Stream as _};
use ares_runtime::ModelError;

use crate::blocks::recurrent::Inputs;
use crate::dense::load::{AttentionW, FfnW, RecurrentW};
use crate::dense::part::{AttentionAt, RecurrentAt};
use crate::dense::{Part, Phase, StepEnv};
use crate::pipeline::halves::{Buffer, Input, Mark, Ops};
use crate::pipeline::weights::{IndexerW, Mat};

pub(crate) use crate::pipeline::halves::{attend, recurrent};

impl<B: Gpu> Ops for Part<B> {
    type Env<'e> = StepEnv<'e, B>;
    type RecurrentAt = RecurrentAt;
    type AttentionAt = AttentionAt;

    fn buffer(&self, b: Buffer, width: u32) -> Result<DevicePtr, ModelError> {
        let s = self.buffers();
        let at = match b {
            Buffer::Z | Buffer::KeyRaw => s.w2,
            Buffer::Query => s.q,
            Buffer::Out => s.o,
            Buffer::QueryGate => s.w1,
            Buffer::Value => s.v,
            Buffer::Key => s.k,
            Buffer::Gate => s.kv,
            Buffer::IndexQuery => s.iq,
            Buffer::IndexWeight => s.iw,
        };
        Ok(self.rows(at, width))
    }

    fn partial(&self) -> DevicePtr {
        Part::partial(self)
    }

    fn independent(&self, env: &StepEnv<'_, B>) {
        env.stream.next_independent();
    }

    fn mark(&mut self, env: &StepEnv<'_, B>, mark: Mark) -> Result<(), ModelError> {
        let phase = match mark {
            Mark::Products => Phase::Weights,
            Mark::Recurrent => Phase::Layers,
            Mark::Attention => Phase::Attention,
        };
        Part::mark(self, env.stream, phase)
    }

    unsafe fn prepare_input(&self, _env: &StepEnv<'_, B>) -> Result<(), ModelError> {
        // The read of the half prepared it (`read_half`).
        Ok(())
    }

    unsafe fn product(
        &self,
        env: &StepEnv<'_, B>,
        m: &Mat,
        _x: Input,
        y: DevicePtr,
    ) -> Result<(), ModelError> {
        let x = match _x {
            Input::Half => self.half_input(),
            Input::Core => self.core_input(m.n_in),
        };
        // SAFETY: the caller's; `x` holds the plain f32 rows of the input.
        unsafe { Part::product(self, env.stream, m, x, env.dims.n_rows, y) }
    }

    unsafe fn prepare_for(
        &self,
        env: &StepEnv<'_, B>,
        x: DevicePtr,
        n_in: u32,
        mats: &[&Mat],
    ) -> Result<(), ModelError> {
        // SAFETY: the caller's.
        unsafe { Part::prepare_for(self, env.stream, x, n_in, env.dims.n_rows, mats) }
    }

    fn recurrent_inputs(
        &self,
        env: &StepEnv<'_, B>,
        at: &RecurrentAt,
        shape: RecurrentShape,
    ) -> Result<Inputs, ModelError> {
        Part::recurrent_inputs(self, env, at, shape)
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
        // SAFETY: the caller's.
        unsafe { Part::recurrent_window(self, env, at, io, q, out, r) }
    }

    unsafe fn gated_norm(
        &self,
        env: &StepEnv<'_, B>,
        r: &RecurrentW,
        o: DevicePtr,
        z: DevicePtr,
    ) -> Result<(), ModelError> {
        // SAFETY: the caller's.
        unsafe { Part::gated_norm(self, env.stream, r, o, z, env.dims.n_rows) }
    }

    fn head_dim(&self, at: &AttentionAt) -> u32 {
        at.geo.head_dim
    }

    fn index_keys(&self, env: &StepEnv<'_, B>, at: &AttentionAt) -> Result<DevicePtr, ModelError> {
        Part::index_keys(self, env, at)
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
        // SAFETY: the caller's.
        unsafe { Part::attention_prep(self, env, shape, qg, k_raw, a, q, gate, k) }
    }

    unsafe fn append(
        &self,
        env: &StepEnv<'_, B>,
        at: &AttentionAt,
        n_kv: u32,
        k: DevicePtr,
        v: DevicePtr,
    ) -> Result<(), ModelError> {
        // SAFETY: the caller's.
        unsafe { Part::append(self, env, at, n_kv, k, v) }
    }

    unsafe fn index_input(
        &self,
        env: &StepEnv<'_, B>,
        w: &IndexerW,
        to: DevicePtr,
    ) -> Result<(), ModelError> {
        // SAFETY: the caller's.
        unsafe { Part::index_input(self, env, w, to) }
    }

    unsafe fn index(
        &self,
        env: &StepEnv<'_, B>,
        at: &AttentionAt,
        w: &IndexerW,
        iq: DevicePtr,
        raw: DevicePtr,
    ) -> Result<(), ModelError> {
        // SAFETY: the caller's.
        unsafe { Part::index(self, env, at, w, iq, raw) }
    }

    fn far_stage(
        &mut self,
        _env: &StepEnv<'_, B>,
        _at: &AttentionAt,
    ) -> Result<Option<DevicePtr>, ModelError> {
        Ok(None)
    }

    unsafe fn select(
        &self,
        env: &StepEnv<'_, B>,
        at: &AttentionAt,
        iq: DevicePtr,
        weights: Option<DevicePtr>,
    ) -> Result<(), ModelError> {
        // SAFETY: the caller's.
        unsafe { Part::select(self, env, at, iq, weights) }
    }

    unsafe fn attend(
        &self,
        env: &StepEnv<'_, B>,
        at: &AttentionAt,
        n_kv: u32,
        q: DevicePtr,
        gate: Option<DevicePtr>,
        o: DevicePtr,
        stage: Option<DevicePtr>,
    ) -> Result<(), ModelError> {
        let scale = self.attention_scale();
        // SAFETY: the caller's.
        unsafe { Part::attend(self, env, at, n_kv, q, gate, o, scale, stage) }
    }
}

pub(crate) fn ffn<B: Gpu>(
    part: &mut Part<B>,
    env: &StepEnv<'_, B>,
    f: &FfnW,
) -> Result<(), ModelError> {
    let (stream, n) = (env.stream, env.dims.n_rows);
    let s = part.buffers();
    let inner = f.gate.n_out;
    let (gate, up) = (part.rows(s.gate, inner), part.rows(s.up, inner));
    let x = part.half_input();
    // The f32 activation for an adapted down projection is needed only when one of its adapters
    // is active on this step; a loaded but unused adapter keeps the model's own SwiGLU path.
    let down_lora =
        f.down.lora != crate::pipeline::weights::NO_LORA && part.lora_group_active(f.down.lora);
    // SAFETY: scratch and weights as in `recurrent`.
    unsafe {
        part.product(stream, &f.gate, x, n, gate)?;
        stream.next_independent();
        part.product(stream, &f.up, x, n, up)?;
        part.mark(stream, Phase::Weights)?;
        part.swiglu(stream, gate, up, inner, n, &f.down)?;
        if down_lora {
            part.silu_mul_f32(stream, gate, up, n * inner)?;
        }
        part.mark(stream, Phase::Layers)?;
        // `gate` now holds the f32 activation the down projection's LoRA delta reads.
        part.product(stream, &f.down, gate, n, part.partial())?;
    }
    part.mark(stream, Phase::Weights)
}
