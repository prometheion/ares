//! Which path of the tile kernels ([`Kernels::matmul`])
//! [`Precision::Fast`](super::Precision::Fast) takes for each weight type, measured per type
//! and device when a model is loaded ([`Kernels::measure_prefill_path`]).
//!
//! The paths read the same weights in the file's layout and differ in what the tensor
//! cores multiply: int8 codes with 8-bit activations, or the dequantised weights as f16
//! with f16 activations, summed in f32 (the exact product of the f16 operands) or in f16
//! flushed to f32 every 64 values. On a GeForce card with the cap on f32 accumulation the
//! exact f16 path runs at half the rate of the other two, and of those int8 is the fast one
//! for most types; where the cap is lifted (or on a professional card) the f16 path costs
//! the tensor cores no more than int8, but it moves twice the bytes through the load unit
//! (its tiles and activations hold two bytes a value), which the loads of the file's layout
//! keep busy (its blocks lie a row apart, so a load of a warp touches 16 lines): the types
//! with many load instructions per item fall behind on it (an RTX 4060 Ti at 1024 rows:
//! IQ3_S 23 %, IQ3_XXS 15 %, Q8_0 12 %, IQ4_NL 10 %, IQ4_XS 9 %), the others are as fast or
//! faster (`kernels/mm.cuh`). Which is which depends on the type and the card, capped or
//! not, so it is measured on every card, and the faster path runs: there is no option for
//! the more exact one (the owner, 2026-11-26). A type that was not measured takes the rule
//! kept from the cards the kernels were written on ([`Kernels::prefill_path_for`]).

use std::sync::{Arc, Mutex};

use ares_core::GgmlType;

use super::timing::time_best;
use super::{Fp4, Kernels, PrefillPath};
use crate::error::{Error, Result};
use crate::memory::DeviceBuffer;
use crate::stream::{Event, Stream};

/// The paths in the order of their precision: the exact product of the f16 operands, the
/// f16 sums flushed to f32 (0.05 % rms from the exact product), the 8-bit activations
/// (1.1 %). Of the paths that are as fast as the fastest the first is taken.
const BY_PRECISION: [PrefillPath; 3] = [PrefillPath::F16, PrefillPath::F16Flush, PrefillPath::Int8];

/// A path within this factor of the fastest is as fast: the probe's noise is a few
/// percent, and a difference of that size is not worth the precision.
const AS_FAST_WITHIN: f32 = 1.05;

/// Which path [`Precision::Fast`](super::Precision::Fast) takes for one weight type on one
/// device.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PrefillChoice {
    pub ty: GgmlType,
    /// Whether the path was measured on this device ([`Kernels::measure_prefill_path`]);
    /// otherwise it is the kept rule of [`Kernels::prefill_path_for`], for a type that was
    /// not measured.
    pub measured: bool,
    pub path: PrefillPath,
    /// The time of the probe product with each path, `[int8, f16, f16 flushed]`, in
    /// milliseconds: infinite for a path the type has no kernel of, 0 where nothing was
    /// measured.
    pub probe_ms: [f32; 3],
    /// The FP4 product beside that path ([`Kernels::measure_fp4`]); `None` where the device or the
    /// type has none, or nothing asked for it.
    pub fp4: Option<Fp4Times>,
}

impl PrefillChoice {
    /// The fewest rows of a step from which on the FP4 product was measured faster than `path`.
    pub fn fp4_from(&self) -> Option<u32> {
        self.fp4.as_ref().and_then(Fp4Times::fewest)
    }
}

/// What a product of a model's width costs on the FP4 instruction ([`super::Fp4`]) and on the path
/// of the tile kernels, for the few rows of an agent's turn up to those of a prompt's step.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Fp4Times {
    /// Milliseconds at each of [`Fp4Times::ROWS`]: the tile kernels' product alone, whose rows the
    /// fused kernels of a model prepare on the way, and the FP4 product with the rounding of its
    /// rows, which is a launch of its own.
    pub ms: [[f32; 2]; 4],
}

impl Fp4Times {
    /// From one tile of the product's rows, half full, on.
    pub const ROWS: [u32; 4] = [64, 128, 256, 512];

    /// The fewest of [`Fp4Times::ROWS`] from which on FP4 is faster at every one.
    fn fewest(&self) -> Option<u32> {
        let faster = |[tiles, fp4]: &[f32; 2]| fp4 * AS_FAST_WITHIN < *tiles;
        let many = self.ms.iter().rev().take_while(|ms| faster(ms)).count();
        many.checked_sub(1).map(|last| Self::ROWS[Self::ROWS.len() - 1 - last])
    }
}

/// The values of a row of the probe matrices: the width of a model's matrices (2560 to 6144 for
/// most of them). It sets the bytes of an activation tile and so how many tiles a group of the grid
/// holds; with rows of 14080 values the groups of the f16 path were half those of the int8 path,
/// and its Q5_K 17 % behind int8 on an RTX 4060 Ti, where with 5120 it is as fast.
const COLUMNS: u32 = 4096;

/// The choices measured so far on one device.
pub(super) type Choices = Arc<Mutex<Vec<PrefillChoice>>>;

/// Every choice measured in this process, with the ordinal of its device: the kernels of a
/// device loaded again (a part opened for a trial of its placement, then for good, or a
/// model loaded again) take the first measurement instead of probing once more, and so the
/// same path.
static MEASURED: Mutex<Vec<(u32, PrefillChoice)>> = Mutex::new(Vec::new());

/// Fills the weights of a probe with random bytes, a pattern of 1 MiB repeated: the codebook
/// types look their values up in shared memory, where equal indices would meet no bank
/// conflicts, and data that is all alike draws less power than weights do (the clocks of a card
/// at its power limit follow). Scales may be infinite or not numbers; no kernel takes longer for
/// that.
pub(super) fn fill_random(stream: &Stream, w: &DeviceBuffer) -> Result<()> {
    const PATTERN: u64 = 1 << 20;
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    let pattern: Vec<u8> = (0..PATTERN.min(w.len()))
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 32) as u8
        })
        .collect();
    w.write(0, &pattern)?;
    let mut filled = pattern.len() as u64;
    while filled < w.len() {
        let len = filled.min(w.len() - filled);
        // SAFETY: both ranges are inside `w` and do not overlap.
        unsafe { stream.copy(w.ptr().offset(filled), w.ptr(), len as usize)? };
        filled += len;
    }
    Ok(())
}

impl Kernels {
    /// The path [`Precision::Fast`](super::Precision::Fast) takes for matrices of `ty` in the
    /// file's layout: the one [`Kernels::measure_prefill_path`] measured, or the kept rule of
    /// [`Kernels::prefill_path_for`].
    pub fn prefill_choice(&self, ty: GgmlType) -> Result<PrefillChoice> {
        let prefill = &self.prefill;
        let choices = prefill.choices.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(choice) = choices.iter().find(|c| c.ty == ty) {
            return Ok(*choice);
        }
        drop(choices);
        Ok(PrefillChoice {
            ty,
            measured: false,
            path: self.kept_path(ty)?,
            probe_ms: [0.0; 3],
            fp4: None,
        })
    }

    /// Measures which path of the tile kernels is fastest for weights of `ty` on this
    /// device and keeps it for [`Kernels::prefill_path_for`]: of the paths within 5 % of
    /// the fastest the most exact. A loader calls it once per type its model multiplies
    /// in the file's layout, before the weights are placed; it returns the choice, and
    /// the same without measuring again if it has been measured. It takes a probe matrix
    /// with rows of 4096 values larger than the L2 cache (up to 96 MiB of the device's
    /// memory) and up to 60 MiB for activations and products, freed on return, and 50 to
    /// 150 ms.
    ///
    /// Every card is measured, capped ([`Kernels::tensor_cores_full_rate`]) or not: on a
    /// capped card the exact f16 path runs at half the rate, and which of the other two is
    /// as fast depends on the type and the card as the f16 path does on a card without the
    /// cap.
    ///
    /// A type measured on the same device before in this process, by other kernels of it,
    /// is not measured again: this takes that choice.
    ///
    /// The device should be idle: a product of another context that runs at the same
    /// time is measured into the choice.
    pub fn measure_prefill_path(&self, ty: GgmlType) -> Result<PrefillChoice> {
        let known = self.prefill_choice(ty)?;
        if known.measured {
            return Ok(known);
        }
        let ordinal = self.device.ordinal();
        let earlier = MEASURED
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .find(|(device, choice)| *device == ordinal && choice.ty == ty)
            .map(|(_, choice)| *choice);
        if let Some(choice) = earlier {
            self.keep(choice)?;
            return Ok(choice);
        }
        let probe_ms = self.probe_paths(ty)?;
        let fastest = probe_ms.iter().copied().fold(f32::INFINITY, f32::min);
        let index = |path: PrefillPath| match path {
            PrefillPath::Int8 => 0,
            PrefillPath::F16 => 1,
            PrefillPath::F16Flush => 2,
        };
        let path = BY_PRECISION
            .into_iter()
            .find(|p| probe_ms[index(*p)] <= fastest * AS_FAST_WITHIN)
            .unwrap_or(known.path);
        let choice = PrefillChoice { ty, measured: true, path, probe_ms, fp4: None };
        self.keep_for_the_device(choice)?;
        Ok(choice)
    }

    /// Measures from how many rows on the FP4 product ([`super::Fp4`]) is faster for matrices of
    /// `ty` than the path [`Kernels::measure_prefill_path`] chose, which it asks for first, and
    /// keeps it for [`Kernels::takes_fp4`]. For the loader of a model whose prompts can take that
    /// product; without one on the device or for the type it is `measure_prefill_path` alone.
    /// It holds the probe matrix of that, 8 MiB of rows and 8 MiB of products, for some 30 ms.
    pub fn measure_fp4(&self, ty: GgmlType) -> Result<PrefillChoice> {
        let mut choice = self.measure_prefill_path(ty)?;
        let Some(fp4) = &self.prefill.fp4 else { return Ok(choice) };
        if choice.fp4.is_some() || !Fp4::reads(ty, COLUMNS) {
            return Ok(choice);
        }
        choice.fp4 = Some(self.probe_fp4(fp4, choice)?);
        self.keep_for_the_device(choice)?;
        Ok(choice)
    }

    /// Takes the FP4 product for matrices of `ty` from `rows` rows on (`None`: never) in place of
    /// what a measurement says, in the kernels of this device loaded from now on too: for the tests
    /// and benches that hold it to the path of the tile kernels.
    pub fn set_fp4(&self, ty: GgmlType, rows: Option<u32>) -> Result<()> {
        let mut choice = self.measure_prefill_path(ty)?;
        let ms = |at| if rows.is_some_and(|rows| at >= rows) { [1.0, 0.0] } else { [1.0, 1.0] };
        choice.fp4 = Some(Fp4Times { ms: Fp4Times::ROWS.map(ms) });
        self.keep_for_the_device(choice)
    }

    /// Keeps `choice` for these kernels and those loaded on the device later.
    fn keep_for_the_device(&self, choice: PrefillChoice) -> Result<()> {
        let ordinal = self.device.ordinal();
        let mut measured = MEASURED.lock().unwrap_or_else(|e| e.into_inner());
        measured.retain(|(device, known)| (*device, known.ty) != (ordinal, choice.ty));
        measured.push((ordinal, choice));
        drop(measured);
        self.keep(choice)
    }

    fn probe_fp4(&self, fp4: &Fp4, choice: PrefillChoice) -> Result<Fp4Times> {
        /// The rows of the matrix of one launch: those of a model's projections, so that the
        /// rounding weighs what it does there. The launches walk over the probe matrix.
        const OUTPUTS: u32 = 4096;
        const ROUNDS: usize = 4;
        const BURST: u32 = 4;
        let (device, n_in, path) = (&self.device, COLUMNS, choice.path);
        let most = Fp4Times::ROWS[Fp4Times::ROWS.len() - 1];
        let (stream, w, held) = self.probe_matrix(choice.ty, &[path])?;
        let n_out = held.min(OUTPUTS);
        let slice = w.len() / u64::from(held) * u64::from(n_out);
        let x = DeviceBuffer::new(device, u64::from(most) * u64::from(n_in) * 4)?;
        let y = DeviceBuffer::new(device, u64::from(most) * u64::from(n_out) * 4)?;
        let bytes = Self::prefill_activation_bytes(path, n_in, most);
        let act = DeviceBuffer::new(device, bytes.max(Fp4::activation_bytes(n_in, most)))?;
        // Numbers in every form (`probe_paths`).
        // SAFETY: the whole buffers of this device.
        unsafe {
            stream.fill(x.ptr(), 0x3c, x.len() as usize)?;
            stream.fill(act.ptr(), 0x3c, act.len() as usize)?;
        }
        stream.synchronize()?;
        let (start, end) = (Event::timed(device)?, Event::timed(device)?);
        let mut ms = [[0.0f32; 2]; 4];
        for (rows, ms) in Fp4Times::ROWS.into_iter().zip(&mut ms) {
            let times = time_best(&stream, (&start, &end), 2, 1, ROUNDS, |k| {
                for i in 0..BURST {
                    let w = w.ptr().offset(u64::from(i % (held / n_out)) * slice);
                    let (x, act, y) = (x.ptr(), act.ptr(), y.ptr());
                    // SAFETY: `w` holds a slice of n_out rows of n_in values, `x` and `y` the
                    // most rows, `act` them in either form.
                    unsafe {
                        if k == 0 {
                            self.matmul(&stream, choice.ty, path, w, act, y, n_in, n_out, rows)?;
                        } else {
                            fp4.quantize(&stream, x, act, n_in, rows)?;
                            fp4.product(&stream, w.into(), act, y, n_in, n_out, rows)?;
                        }
                    }
                }
                Ok(())
            })?;
            *ms = [times[0] / BURST as f32, times[1] / BURST as f32];
        }
        Ok(Fp4Times { ms })
    }

    /// Keeps `choice` for its type on this device's kernels.
    fn keep(&self, choice: PrefillChoice) -> Result<()> {
        let prefill = &self.prefill;
        let mut choices = prefill.choices.lock().unwrap_or_else(|e| e.into_inner());
        choices.retain(|c| c.ty != choice.ty);
        choices.push(choice);
        Ok(())
    }

    /// The time of a product of the probe matrix of `ty` with each path,
    /// `[int8, f16, f16 flushed]`: infinite where the type has no kernel.
    fn probe_paths(&self, ty: GgmlType) -> Result<[f32; 3]> {
        /// The rows of activations: a prompt step of the engine's default, four tiles of
        /// the large shape that run in a group. (With two tiles the f16 path of Q5_K and
        /// Q6_K was 4 to 9 % behind int8 on an RTX 4060 Ti, from four on as fast.)
        const ROWS: u32 = 512;
        /// Every path is timed this many times, in turn with the others, as a run of
        /// `BURST` launches; its fastest run counts. The first round warms the clocks
        /// and the caches up and is not counted.
        const ROUNDS: usize = 4;
        const BURST: u32 = 4;

        let device = &self.device;
        let paths: Vec<PrefillPath> =
            BY_PRECISION.into_iter().filter(|p| self.has_prefill_path(ty, *p)).collect();
        if paths.is_empty() {
            return Err(Error::Invalid {
                what: "prefill kernel type",
                detail: format!("{ty} has no prefill kernel"),
            });
        }
        let n_in = COLUMNS;
        let (stream, w, n_out) = self.probe_matrix(ty, &paths)?;
        let y = DeviceBuffer::new(device, u64::from(ROWS) * u64::from(n_out) * 4)?;
        let mut acts = Vec::with_capacity(paths.len());
        for path in &paths {
            let bytes = Self::prefill_activation_bytes(*path, n_in, ROWS);
            let act = DeviceBuffer::new(device, bytes)?;
            // Numbers in either form, all of the byte 0x3c: f16 values of 1.06, int8 codes
            // of 60, f32 factors and scales of 0.0115. No kernel's time depends on them.
            // SAFETY: the whole buffer of this device.
            unsafe { stream.fill(act.ptr(), 0x3c, bytes as usize)? };
            acts.push(act);
        }
        stream.synchronize()?;
        let (start, end) = (Event::timed(device)?, Event::timed(device)?);
        let times = time_best(&stream, (&start, &end), paths.len(), 1, ROUNDS, |k| {
            for _ in 0..BURST {
                // SAFETY: `w` holds a matrix of n_out rows of n_in values of `ty`,
                // `act` ROWS rows in the form of `path` and `y` room for the products.
                unsafe {
                    self.matmul(
                        &stream,
                        ty,
                        paths[k],
                        w.ptr(),
                        acts[k].ptr(),
                        y.ptr(),
                        n_in,
                        n_out,
                        ROWS,
                    )?
                };
            }
            Ok(())
        })?;
        let mut best = [f32::INFINITY; 3];
        for (path, ms) in paths.iter().zip(times) {
            best[path.index()] = ms / BURST as f32;
        }
        Ok(best)
    }

    /// The matrix the probes multiply with, of rows of [`COLUMNS`] values of `ty`, with a stream of
    /// its own and its number of rows: whole waves of blocks of every path of `paths`.
    fn probe_matrix(
        &self,
        ty: GgmlType,
        paths: &[PrefillPath],
    ) -> Result<(Stream, DeviceBuffer, u32)> {
        /// The probe matrix is larger than L2, so that the kernels read their weights
        /// from memory as they do from a model's matrices.
        const MIN_BYTES: u64 = 16 << 20;
        const MAX_BYTES: u64 = 96 << 20;
        /// The most units of weight rows (below) the probe matrix has, which bounds its
        /// products: for the types of the fewest bits it stays below L2 then (4 x 34 x 128
        /// rows on an RTX 4060 Ti, as many as Qwen3.8-27B's largest matrix).
        const MAX_UNITS: u64 = 4;

        let device = &self.device;
        let info = device.info();
        // The weight rows: enough that the matrix is larger than L2, in whole waves of
        // blocks of the large shape, so that the probe times the kernel and not a last wave
        // of a few blocks.
        let mut held = 1;
        for path in paths {
            let large = self.prefill_shapes(ty, *path)?[0];
            held = held.max(large.blocks_per_sm);
        }
        let n_in = COLUMNS;
        let row_bytes = |n_in: u32| ty.bytes_for(u64::from(n_in)).unwrap_or(u64::MAX);
        let want = (u64::from(info.l2_cache_bytes) * 5 / 4).clamp(MIN_BYTES, MAX_BYTES);
        // A unit is a tile of 128 weight rows per block the device holds at once: with any
        // number of activation tiles, the blocks are whole waves.
        let unit = info.multiprocessors * held * 128;
        let units = want.div_ceil(u64::from(unit) * row_bytes(n_in)).clamp(1, MAX_UNITS);
        let n_out = unit * units as u32;
        let w_bytes = u64::from(n_out) * row_bytes(n_in);
        let w = DeviceBuffer::new(device, w_bytes)?;
        let stream = Stream::new(device, 0)?;
        fill_random(&stream, &w)?;
        Ok((stream, w, n_out))
    }

    /// The path of a type that was not measured, by the rule kept from the cards the kernels
    /// were written on, on every card, capped or not: f16 for the types where f16 with f16
    /// accumulation was as fast as int8 there or that have no int8 kernel, int8 for the
    /// others. The f16 path sums in f32 where the tensor cores run that at full rate (it
    /// costs nothing more there) and in f16 where they do not. (On a card without the cap
    /// the rule's int8 is within 5 % of f16 at the probe's 512 rows for every type measured
    /// there, and up to 27 % faster: IQ3_S on an RTX 4060 Ti,
    /// `docs/dev/experiments/kernel-measurements.md`.) A model's loader measures every
    /// type it multiplies in the file's layout, so this serves tests and benches, and a type
    /// whose probe found no memory.
    fn kept_path(&self, ty: GgmlType) -> Result<PrefillPath> {
        let info = super::types::info(ty);
        let has_int8 = info.is_none_or(|t| t.tile.int8);
        Ok(match info.is_some_and(|t| t.flush_as_fast) || !has_int8 {
            false => PrefillPath::Int8,
            true if self.prefill.full_rate => PrefillPath::F16,
            true => PrefillPath::F16Flush,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// FP4 is taken from the row count on above which it was never slower, or within the noise.
    #[test]
    fn fp4_is_taken_from_where_it_stays_faster() {
        let from = |ms| Fp4Times { ms }.fewest();
        assert_eq!(from([[1.0, 0.5]; 4]), Some(64));
        assert_eq!(from([[1.0, 1.2], [2.0, 1.5], [4.0, 2.0], [8.0, 4.0]]), Some(128));
        assert_eq!(from([[1.0, 0.5], [2.0, 1.95], [4.0, 2.0], [8.0, 4.0]]), Some(256));
        assert_eq!(from([[1.0, 0.5], [2.0, 1.0], [4.0, 2.0], [8.0, 7.9]]), None);
    }
}
