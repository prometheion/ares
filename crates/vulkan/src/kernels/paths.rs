//! Which path the products of many rows take for a weight type on a device whose decode kernels
//! run in narrow warps (`shaders/warp.glsl`: Intel's integrated GPUs), measured per type when a
//! model is loaded ([`Kernels::measure_prefill_path`]), as `ares_cuda::Kernels` does on its cards.
//!
//! There the prompt kernels are tiles in shared memory, which multiply f16 values, while the
//! decode kernels multiply four 8-bit codes with one instruction: eight rows at a time they were
//! up to three times as fast on an Arrow Lake iGPU. So the int8 path of such a device is its
//! decode kernels over the rows of a prompt in batches (`Quantized::matmul`), whose error is that
//! of a decode step, and the faster of it and the tiles serves. Every other device takes the path
//! of its rates ([`Kernels::prefill_path`]) and measures nothing here.

use std::sync::Mutex;

use ares_core::GgmlType;

use super::{Kernels, Precision, PrefillPath};
use crate::error::{Error, Result};
use crate::memory::DeviceBuffer;
use crate::prefill::PrefillKernels;
use crate::stream::{Event, Stream};

/// A path within this factor of the fastest is as fast, and of those the most exact is taken.
const AS_FAST_WITHIN: f32 = 1.05;

/// Which path [`Precision::Fast`] takes for one weight type on one device
/// (`ares_cuda::PrefillChoice`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PrefillChoice {
    pub ty: GgmlType,
    /// Whether the path was measured on this device; otherwise it is the device's path.
    pub measured: bool,
    pub path: PrefillPath,
    /// The time of the probe product with each path, `[int8, f16, f16 flushed]`, in
    /// milliseconds: infinite for a path the type has no kernel of, 0 where nothing was measured.
    pub probe_ms: [f32; 3],
}

/// Every choice measured in this process, with the ordinal of its device: a model loaded again
/// takes the first measurement, and so the same path.
static MEASURED: Mutex<Vec<(u32, PrefillChoice)>> = Mutex::new(Vec::new());

impl Kernels {
    /// The path [`Precision::Fast`] takes for matrices of `ty` in the file's layout: the one
    /// [`Kernels::measure_prefill_path`] measured, or the device's, and the f16 one where the
    /// type has no kernel of that (the int8 kernel on cooperative matrices is Q4_K's only).
    pub fn prefill_choice(&self, ty: GgmlType) -> Result<PrefillChoice> {
        if let Some(choice) = self.measured(ty) {
            return Ok(choice);
        }
        let path = self.prefill_path(Precision::Fast)?;
        let path = if self.has_matmul(ty, path) { path } else { PrefillPath::F16 };
        Ok(PrefillChoice { ty, measured: false, path, probe_ms: [0.0; 3] })
    }

    fn measured(&self, ty: GgmlType) -> Option<PrefillChoice> {
        let ordinal = self.device().ordinal();
        let measured = MEASURED.lock().unwrap_or_else(|e| e.into_inner());
        measured.iter().find(|(d, choice)| *d == ordinal && choice.ty == ty).map(|(_, c)| *c)
    }

    /// Measures which path is fastest for many rows of weights of `ty`, where the device has the
    /// int8 path of this module, and keeps it for [`Kernels::prefill_choice`]; elsewhere it
    /// returns that. It takes up to 60 MiB of the device's memory, freed on return, and some
    /// tenths of a second on an integrated GPU. The device should be idle.
    pub fn measure_prefill_path(&self, ty: GgmlType) -> Result<PrefillChoice> {
        let known = self.prefill_choice(ty)?;
        if known.measured || !self.decodes_runs(ty)? {
            return Ok(known);
        }
        let probe_ms = self.probe_paths(ty)?;
        let fastest = probe_ms.iter().copied().fold(f32::INFINITY, f32::min);
        // In the order of their precision.
        let path = [(PrefillPath::F16, 1), (PrefillPath::F16Flush, 2), (PrefillPath::Int8, 0)]
            .into_iter()
            .find(|(_, at)| probe_ms[*at] <= fastest * AS_FAST_WITHIN)
            .map_or(known.path, |(path, _)| path);
        let choice = PrefillChoice { ty, measured: true, path, probe_ms };
        let mut measured = MEASURED.lock().unwrap_or_else(|e| e.into_inner());
        measured.push((self.device().ordinal(), choice));
        Ok(choice)
    }

    /// Whether the int8 path of `ty` is the decode kernels in batches: on a device whose prompt
    /// kernels are the tiles and whose decode kernels of `ty` run in narrow warps.
    pub(crate) fn decodes_runs(&self, ty: GgmlType) -> Result<bool> {
        let (Some(prefill), Some(quantized)) = (&self.0.prefill, &self.0.quantized) else {
            return Ok(false);
        };
        Ok(!self.device().physical().narrow_widths.is_empty()
            && prefill.family().kernels == PrefillKernels::Tiles
            && quantized.takes_runs(ty)?)
    }

    /// The time of a product of a probe matrix of `ty` with each path, `[int8, f16, f16
    /// flushed]`: infinite where the type has no kernel. The matrix is larger than the caches of
    /// an integrated GPU, so that the kernels read their weights from memory as they do from a
    /// model's.
    fn probe_paths(&self, ty: GgmlType) -> Result<[f32; 3]> {
        const COLUMNS: u32 = 4096;
        const BYTES: u64 = 24 << 20;
        const MOST_ROWS_OUT: u64 = 8192;
        const ROWS: u32 = 64;
        const ROUNDS: usize = 3;

        let device = self.device();
        let row_bytes = ty.bytes_for(u64::from(COLUMNS)).ok_or_else(|| {
            Error::invalid("prefill kernel type", format!("{ty} has no rows of {COLUMNS} values"))
        })?;
        let n_out = (BYTES / row_bytes).clamp(64, MOST_ROWS_OUT) as u32 & !63;
        // Bytes that are not all alike, so that the codebook types look up different entries.
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let weights: Vec<u8> = (0..row_bytes * u64::from(n_out))
            .map(|_| {
                state =
                    state.wrapping_mul(0x5851_f42d_4c95_7f2d).wrapping_add(0x1405_7b7e_f767_814f);
                (state >> 56) as u8
            })
            .collect();
        let w = DeviceBuffer::new(device, weights.len() as u64)?;
        w.write(0, &weights)?;
        let y = DeviceBuffer::new(device, u64::from(ROWS) * u64::from(n_out) * 4)?;
        let stream = Stream::new(device)?;
        let (start, end) = (Event::timed(device)?, Event::timed(device)?);
        let mut best = [f32::INFINITY; 3];
        for (at, path) in
            [PrefillPath::Int8, PrefillPath::F16, PrefillPath::F16Flush].into_iter().enumerate()
        {
            if !self.has_matmul(ty, path) {
                continue;
            }
            let bytes = Self::prefill_activation_bytes(path, COLUMNS, ROWS);
            let act = DeviceBuffer::new(device, bytes)?;
            // Numbers in either form: f16 values of 1.06, int8 codes of 60, factors of 0.0115.
            act.write(0, &vec![0x3c; bytes as usize])?;
            // The first run makes the pipelines and does not count.
            for round in 0..=ROUNDS {
                start.record(&stream)?;
                // SAFETY: `w` holds a matrix of n_out rows of COLUMNS values of `ty`, `act` ROWS
                // rows in the form of `path`, `y` has room for the products, and all live until
                // the stream is synchronized below.
                unsafe {
                    self.matmul(
                        &stream,
                        ty,
                        path,
                        w.ptr(),
                        act.ptr(),
                        y.ptr(),
                        COLUMNS,
                        n_out,
                        ROWS,
                    )?;
                }
                end.record(&stream)?;
                stream.synchronize()?;
                if round > 0 {
                    best[at] = best[at].min(end.elapsed_ms_since(&start)?);
                }
            }
        }
        Ok(best)
    }
}
