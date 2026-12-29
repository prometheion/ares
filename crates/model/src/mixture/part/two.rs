//! Two products of one input in one launch, in a decode step (#265).
//!
//! The products of a decode step of 64 rows or fewer are bound by the latency of a launch,
//! not by their bytes: the shared expert's gate and up and its scalar gate, the recurrent
//! block's beta and alpha, attention's K and V. [`Part::product_two`] runs two matrices of
//! one type on the same activations in one launch ([`Kernels::matvec_two`]), with the bits
//! of the separate launches; [`Part::shared_gated`] computes the shared expert of a part that
//! routes in three launches where it took six: gate, up and scalar gate in one, the gated
//! activation, and the down product written already scaled by the scalar gate. A backend
//! without the kernel (Vulkan: [`Kernels::has_matvec_two`] is false) makes the separate
//! launches.
//!
//! [`Kernels::matvec_two`]: ares_gpu::Kernels::matvec_two
//! [`Kernels::has_matvec_two`]: ares_gpu::Kernels::has_matvec_two

use ares_gpu::{MatvecPart, MatvecTwo};

use super::{DevicePtr, GgmlType, Mat, ModelError, Part, SharedW};
use crate::mixture::backend::prelude::*;

impl<B: MixtureGpu> Part<B> {
    /// `ya = a x` and `yb = b x` for the `rows` rows of activations at `act`, and with `side`
    /// (an F32 matrix and its output) that product too. In a decode step whose `a` and `b`
    /// are of one type and read the same columns, one launch where the backend has it; otherwise [`Part::product`]
    /// for each.
    ///
    /// # Safety
    ///
    /// As [`Part::product`] for each matrix; no output overlaps another or `act`.
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn product_two(
        &self,
        stream: &B::Stream,
        a: &Mat,
        ya: DevicePtr,
        b: &Mat,
        yb: DevicePtr,
        side: Option<(&Mat, DevicePtr)>,
        act: DevicePtr,
        src: DevicePtr,
        rows: u32,
    ) -> Result<(), ModelError> {
        let one_launch = !Self::is_wide(rows)
            && self.kernels.has_matvec_two()
            && a.ty == b.ty
            && a.n_in == b.n_in
            && side.is_none_or(|(m, _)| m.ty == GgmlType::F32 && m.n_in == a.n_in);
        // SAFETY: the matrices are in the arena as the file stores them; the rest is the
        // caller's guarantee.
        unsafe {
            if !one_launch {
                if let Some((m, y)) = side {
                    self.product(stream, m, act, src, y, rows)?;
                }
                self.product(stream, a, act, src, ya, rows)?;
                return self.product(stream, b, act, src, yb, rows);
            }
            let part = |m: &Mat, y: DevicePtr| MatvecPart { w: self.w.mat(m), y, n_out: m.n_out };
            let two = MatvecTwo {
                ty: a.ty,
                first: part(a, ya),
                second: Some(part(b, yb)),
                side: side.map(|(m, y)| part(m, y)),
                scale: None,
            };
            self.kernels.matvec_two(stream, &two, act, a.n_in, rows)?;
            self.lora_add(stream, a, src, ya, rows)?;
            if b.lora != crate::pipeline::weights::NO_LORA {
                self.lora_add(stream, b, src, yb, rows)?;
            }
            if let Some((m, y)) = side
                && m.lora != crate::pipeline::weights::NO_LORA
            {
                self.lora_add(stream, m, src, y, rows)?;
            }
        }
        Ok(())
    }

    /// The shared expert's gate and up for the rows at `m` (with `side`, its scalar gate
    /// too, see [`Part::product_two`]), and the gated activation in the forms its down
    /// product reads.
    ///
    /// # Safety
    ///
    /// `m` must hold the activations of `rows` rows.
    pub(super) unsafe fn shared_up(
        &self,
        stream: &B::Stream,
        shared: &SharedW,
        m: DevicePtr,
        rows: u32,
        side: Option<(&Mat, DevicePtr)>,
    ) -> Result<(), ModelError> {
        let s = self.f.s;
        let (sg, su) = (self.at(s.sg), self.at(s.su));
        // SAFETY: scratch and weights of this part; `m` is the caller's.
        unsafe {
            let src = self.act_f32(m, self.n, rows);
            match &shared.gate {
                Some(gate) => {
                    self.product_two(stream, gate, sg, &shared.up, su, side, m, src, rows)?;
                }
                None => {
                    if let Some((scale, y)) = side {
                        self.product(stream, scale, m, src, y, rows)?;
                    }
                    self.product(stream, &shared.up, m, src, su, rows)?;
                }
            }
            let (activation, sg) = (shared.activation, shared.gate.map(|_| sg));
            // The forms the product reads: both where the types differ.
            if self.wide_f16(rows) {
                let out = self.at(s.out_f16);
                self.layers.hidden_f16(stream, activation, sg, su, out, rows, shared.up.n_out)?;
            }
            if self.reads_int8(rows, &shared.down) {
                let n = rows * shared.up.n_out;
                self.layers.hidden_quant(stream, activation, sg, su, self.at(s.act), n)?;
            }
        }
        Ok(())
    }

    /// The shared expert of a layer for the rows at `m`, scaled by its scalar gate where it has
    /// one, into the layer's output `out`: what the routed experts add their weighted outputs to.
    /// In a decode step on a backend with [`Kernels::matvec_two`] the scalar gate is computed
    /// beside the gate and up, and the down product writes its outputs scaled.
    ///
    /// # Safety
    ///
    /// `m` must hold the activations of `rows` rows.
    pub(super) unsafe fn shared_gated(
        &self,
        stream: &B::Stream,
        shared: &SharedW,
        m: DevicePtr,
        rows: u32,
    ) -> Result<(), ModelError> {
        let s = self.f.s;
        let (gate, out, ysh) = (self.at(s.s), self.at(s.out), self.at(s.ysh));
        let src = self.act_f32(m, self.n, rows);
        let down_lora = shared.down.lora != crate::pipeline::weights::NO_LORA
            && self.lora_group_active(shared.down.lora);
        // SAFETY: scratch and weights of this part; `m` is the caller's.
        unsafe {
            let Some(inp) = &shared.inp else {
                return self.shared(stream, shared, m, out, rows);
            };
            if Self::is_wide(rows) || !self.kernels.has_matvec_two() || down_lora {
                self.product(stream, inp, m, src, gate, rows)?;
                self.shared(stream, shared, m, ysh, rows)?;
                return Ok(self.q4.mixer.gate_scale(stream, ysh, gate, out, rows, self.n)?);
            }
            self.shared_up(stream, shared, m, rows, Some((inp, gate)))?;
            let down = &shared.down;
            let two = MatvecTwo {
                ty: down.ty,
                first: MatvecPart { w: self.w.mat(down), y: out, n_out: down.n_out },
                second: None,
                side: None,
                scale: Some(gate),
            };
            self.kernels.matvec_two(stream, &two, self.at(s.act), down.n_in, rows)?;
        }
        Ok(())
    }
}
