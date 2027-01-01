//! The one product a model calls on a weight matrix, and the prepared form of the
//! activations it reads.
//!
//! A matrix on Vulkan lies as in the model file. (The rearranged "device layouts" of weight
//! matrices and the kernels over them were removed on 2027-01-01, #42: they built the operand
//! of a cooperative matrix in registers in the order of NVIDIA's `mma` fragment, and CUDA runs
//! the GPUs that made them fast.)
//!
//! Which prepared form of the activations a product reads, and which kernel computes it, is
//! this module's business ([`Kernels::activation_form`], [`Kernels::product`]): the decode
//! kernels up to [`MAX_BATCH`] rows and the tile kernels above.

use ares_core::GgmlType;

use super::{Kernels, MAX_BATCH};
use crate::error::{Error, Result};
use crate::memory::{DevicePtr, WeightPtr};
use crate::prefill::{Precision, PrefillPath};
use crate::stream::Stream;

/// The prepared form of the activations a product reads
/// ([`Kernels::prepare_activations`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ActivationForm {
    /// int8 with a scale per 32 values ([`Kernels::quantize_activations`]'s format).
    Int8,
    /// f16, each row divided by a power of two that is stored behind the values.
    F16,
}

impl Kernels {
    /// The bytes of a matrix of `n_out` rows of `n_in` values of `ty`, as the model file
    /// holds it; `None` when the rows are not whole blocks.
    pub fn matrix_bytes(ty: GgmlType, n_out: u32, n_in: u32) -> Option<u64> {
        let (values, bytes) = ty.block();
        if !n_in.is_multiple_of(values) {
            return None;
        }
        Some(u64::from(n_out) * u64::from(n_in / values) * u64::from(bytes))
    }

    /// The prepared form of the activations that [`Kernels::product`] reads for a
    /// matrix of `ty` and `n_rows` rows.
    pub fn activation_form(
        &self,
        ty: GgmlType,
        precision: Precision,
        n_rows: u32,
    ) -> Result<ActivationForm> {
        Ok(match self.file_path(ty, precision, n_rows)? {
            None | Some(PrefillPath::Int8) => ActivationForm::Int8,
            Some(PrefillPath::F16 | PrefillPath::F16Flush) => ActivationForm::F16,
        })
    }

    /// The bytes of `n_rows` rows of `n_in` values in the prepared `form`.
    pub fn activation_bytes(form: ActivationForm, n_in: u32, n_rows: u32) -> u64 {
        match form {
            ActivationForm::Int8 => Self::quantized_activation_bytes(n_in, n_rows),
            ActivationForm::F16 => Self::prefill_activation_bytes(PrefillPath::F16, n_in, n_rows),
        }
    }

    /// Prepares `n_rows` rows of `n_in` f32 values at `x` in `form` at `out`.
    ///
    /// # Safety
    ///
    /// `x` must address the rows and `out`
    /// [`Kernels::activation_bytes`]`(form, n_in, n_rows)` bytes, 16-byte aligned, on
    /// the stream's device, valid until the launch has run and not overlapping.
    pub unsafe fn prepare_activations(
        &self,
        stream: &Stream,
        form: ActivationForm,
        x: DevicePtr,
        out: DevicePtr,
        n_in: u32,
        n_rows: u32,
    ) -> Result<()> {
        // SAFETY: the caller's guarantee is the one of the functions it forwards to.
        unsafe {
            match form {
                ActivationForm::Int8 => self.quantize_activation_rows(stream, x, out, n_in, n_rows),
                ActivationForm::F16 => {
                    self.prepare_prefill_activations(stream, PrefillPath::F16, x, out, n_in, n_rows)
                }
            }
        }
    }

    /// Which kernel family multiplies a matrix of `ty` in the file's layout with
    /// `n_rows` rows: `None` for the decode kernels.
    fn file_path(
        &self,
        ty: GgmlType,
        precision: Precision,
        n_rows: u32,
    ) -> Result<Option<PrefillPath>> {
        let tile = self.has_matmul(ty, PrefillPath::F16);
        let decode = Self::has_fast_matvec(ty) && n_rows <= MAX_BATCH;
        match precision {
            Precision::Exact if tile => Ok(Some(PrefillPath::F16)),
            Precision::Fast if decode => Ok(None),
            Precision::Fast if tile => {
                // The device's path, where `ty` has a kernel of it (the int8 one is Q4_K's
                // only), else the f16 one.
                Ok(Some(self.prefill_choice(ty)?.path))
            }
            // No tile kernel: the decode kernels are all there is.
            _ if decode => Ok(None),
            _ => Err(Error::invalid(
                "weight kernel",
                format!(
                    "{ty} in the file's layout has no kernel for {n_rows} rows in one launch on \
                     {} (Kernels::matmul_decode runs them in batches of {MAX_BATCH})",
                    self.0.device.info().name
                ),
            )),
        }
    }

    /// `y[b][r] = sum over c of w[r][c] * x[b][c]` for a matrix of `ty`, with any number
    /// of activation rows: the one product a model calls, whatever the type. `act` is the
    /// rows in the form [`Kernels::activation_form`] names for the same arguments.
    ///
    /// It is a decode kernel up to [`MAX_BATCH`] rows (integer products with 8-bit
    /// activations, about 1 %; with [`Precision::Exact`] the tile kernel instead) and a tile
    /// kernel above.
    ///
    /// # Safety
    ///
    /// `w` must address the matrix ([`Kernels::matrix_bytes`]), `act` the prepared rows and
    /// `y` `n_rows * n_out` f32 values on the stream's device, aligned as the prepared form
    /// asks, and all valid until the launch has run.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn product(
        &self,
        stream: &Stream,
        ty: GgmlType,
        precision: Precision,
        w: impl Into<WeightPtr>,
        act: DevicePtr,
        y: DevicePtr,
        n_in: u32,
        n_out: u32,
        n_rows: u32,
    ) -> Result<()> {
        let w = w.into();
        match self.file_path(ty, precision, n_rows)? {
            // SAFETY: the caller's guarantee is the one of the function it forwards to.
            None => unsafe { self.matvec(stream, ty, w, act, y, n_in, n_out, n_rows) },
            // SAFETY: as above.
            Some(path) => unsafe { self.matmul(stream, ty, path, w, act, y, n_in, n_out, n_rows) },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_matrix_takes_the_bytes_of_the_files_rows() {
        assert_eq!(Kernels::matrix_bytes(GgmlType::Q4_K, 2, 256), Some(288));
        assert_eq!(Kernels::matrix_bytes(GgmlType::Q4_K, 2, 96), None);
        assert_eq!(Kernels::matrix_bytes(GgmlType::F32, 3, 5), Some(60));
    }
}
