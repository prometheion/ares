//! Experts narrower than the model (`docs/dev/architecture/expert-kinds.md`, "A narrower width"):
//! what stands around them in a layer.
//!
//! ```text
//! z    = down @ m                       what the picked experts, the CPU and the rounds read
//! sum  = sum over the picks of weight * expert(z)
//! out += up @ (rms(sum) * norm)         behind every pick: a norm takes no term that comes late
//! ```
//!
//! The router and the shared expert read `m` as everywhere. The store, the kernels of the routed
//! experts and the CPU's jobs take the experts' width from their shape and know nothing of this. So
//! the sum lies in a buffer of its own, which a decode step adds the experts and the host's share
//! to in one launch, and a wide step the fixed-point sums of all rounds at the layer's end
//! ([`Part::fold_experts`]).

use ares_gpu::PrefillPath;

use super::{ActivationForm, DevicePtr, ModelError, Part};
use crate::mixture::backend::prelude::*;
use crate::mixture::load::LatentW;

impl<B: MixtureGpu> Part<B> {
    /// `z = down @ m` for `rows` rows, as f32 rows of the experts' width in the scratch `z`, and
    /// at `act` in the form the decode kernels and the CPU read.
    ///
    /// # Safety
    ///
    /// `m` must hold the activations of `rows` rows in the forms a product reads, `act` the
    /// activations of `rows` rows of the experts' width.
    pub(super) unsafe fn enter_experts(
        &self,
        stream: &B::Stream,
        w: &LatentW,
        m: DevicePtr,
        act: DevicePtr,
        rows: u32,
    ) -> Result<(), ModelError> {
        let z = self.at(self.f.s.z);
        // SAFETY: scratch and weights of this part; the rest is the caller's guarantee.
        unsafe {
            self.product(stream, &w.down, m, self.act_f32(m, self.n, rows), z, rows)?;
            self.quantize_rows(stream, z, act, rows)
        }
    }

    /// Adds `up @ (rms(sum) * norm)` of `rows` rows to `out`, where `sum` (the experts' width a
    /// row, f32) is overwritten.
    ///
    /// # Safety
    ///
    /// `sum` and `out` must hold `rows` rows, at most those of the scratch; the shared expert of
    /// the layer has run, whose scratch this uses.
    pub(super) unsafe fn leave_experts(
        &self,
        stream: &B::Stream,
        w: &LatentW,
        sum: DevicePtr,
        out: DevicePtr,
        rows: u32,
    ) -> Result<(), ModelError> {
        let s = self.f.s;
        let (act, y) = (self.at(s.act), self.at(s.ysh));
        // SAFETY: scratch and weights of this part; the rest is the caller's guarantee.
        unsafe {
            let norm = self.w.at(w.norm);
            self.kernels.rms_norm_f32(stream, sum, norm, sum, self.width, rows, self.eps)?;
            if self.wide_f16(rows) {
                let (form, to) = (ActivationForm::F16, self.at(s.out_f16));
                self.kernels.prepare_activations(stream, form, sum, to, self.width, rows)?;
            }
            if self.reads_int8(rows, &w.up) {
                self.quantize_rows(stream, sum, act, rows)?;
            }
            // The norm wrote the plain f32 rows in place in `sum`; the adapter's delta
            // reads them there whatever form the weight product reads.
            self.product(stream, &w.up, act, sum, y, rows)?;
            Ok(self.kernels.add_f32(stream, out, y, rows * self.n)?)
        }
    }

    /// The 8-bit form of `rows` rows of the experts' width at `x`, with their f32 values behind
    /// it, at `act`: by the decode kernels' launch, or that of many rows.
    ///
    /// # Safety
    ///
    /// `x` must hold the rows, `act` their activations.
    unsafe fn quantize_rows(
        &self,
        stream: &B::Stream,
        x: DevicePtr,
        act: DevicePtr,
        rows: u32,
    ) -> Result<(), ModelError> {
        let (kernels, width) = (&self.kernels, self.width);
        // SAFETY: the caller's guarantee.
        unsafe {
            match Self::is_wide(rows) {
                true => {
                    let form = PrefillPath::Int8;
                    kernels.prepare_prefill_activations(stream, form, x, act, width, rows)?;
                }
                false => kernels.quantize_activations(stream, x, act, width, rows)?,
            }
        }
        Ok(())
    }

    /// The most rows of whole layers the scratch holds as it is laid out now.
    pub(super) fn scratch_rows(&self) -> u32 {
        let rows = if self.on_loan { self.lent_rows } else { self.opts.own_rows() };
        rows.min(self.opts.whole_rows())
    }

    /// The f32 values of the rows the experts of the wide step's layer read: the mixed input, or
    /// what [`Part::enter_experts`] made of it.
    pub(super) fn experts_input(&self, rows: u32) -> DevicePtr {
        match self.width == self.n {
            true => self.act_values(self.f.s.m, self.n, rows),
            false => self.at(self.f.s.z),
        }
    }
}
