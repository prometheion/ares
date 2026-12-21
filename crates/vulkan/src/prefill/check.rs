//! The check of a device's cooperative matrices against the host, at load.
//!
//! On a device whose driver and architecture are not known to compute them right
//! ([`crate::MatrixGate::Checked`]), the load multiplies one known problem on each matrix path
//! it would use and compares the result with the host's. A path that fails is not used. The
//! reference is the host's, not the tile kernels': a driver whose compiler is wrong may be wrong
//! in both families.
//!
//! The problem is the same on every device and every run: a Q4_K matrix of 160 rows of 1024
//! values times 80 activation rows. That is two whole tiles and a partial one of weight rows and
//! one whole and one partial tile of activation rows, because partial tiles are where drivers
//! have failed (llama.cpp #35067); and four blocks of Q4_K on a row, a multiple of the steps of
//! 64 values.

use ares_core::GgmlType;

use std::fmt;
use std::sync::Arc;

use super::{Prefill, PrefillPath, TILE, group_of};
use crate::device::Device;
use crate::error::Result;
use crate::memory::{DeviceBuffer, DevicePtr};
use crate::module::{Args, Function, Lazy};
use crate::stream::Stream;

/// The rows of weights, the values of a row and the rows of activations of the check.
pub(crate) const N_OUT: usize = 160;
pub(crate) const N_IN: usize = 1024;
pub(crate) const N_ROWS: usize = 80;

/// How far a path's result may be from the host's: the error of an element in units of the
/// magnitude of its sum (the sum of the absolute values of its products), and the rms error in
/// units of the rms of the results.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Limits {
    pub(crate) element: f64,
    pub(crate) rms: f64,
}

/// The f16 products with f32 sums (`mm_f`): the weights and the activations are rounded to f16
/// (two roundings of 2^-11, and the decoding of a Q4_K weight in f16 can lose a few more units
/// to cancellation); the error the tests document is about 0.05 % of a sum's size.
pub(crate) const EXACT: Limits = Limits { element: 1.0 / 64.0, rms: 1.0 / 512.0 };

/// The f16 products with f16 sums of 64 products, flushed to f32 (`mm_h`): the roundings above
/// and those of the partial sums. `Precision::Fast` promises no worse than the decode kernels'
/// 1 % rms.
pub(crate) const FLUSH: Limits = Limits { element: 1.0 / 16.0, rms: 1.0 / 128.0 };

/// The int8 products (`mm_q4_K`): the arithmetic of the decode kernels, which differs from the
/// host's only in the f32 rounding of the scaled sums.
pub(crate) const INT8: Limits = Limits { element: 1.0 / 1024.0, rms: 1.0 / 4096.0 };

/// What one path did on the check's problem.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Outcome {
    pub passed: bool,
    /// The error as a fraction of the limits (1.0 is the limit): the larger of the worst
    /// element's error over its limit and the rms error over its limit. Infinite where a value
    /// was not finite or the result was not read.
    pub worst: f32,
}

impl Outcome {
    /// A path that could not be run or read counts as failed.
    pub(crate) const FAILED: Outcome = Outcome { passed: false, worst: f32::INFINITY };

    /// Both outcomes in one: passed where both did, the larger error.
    pub(crate) fn and(self, other: Outcome) -> Outcome {
        Outcome { passed: self.passed && other.passed, worst: self.worst.max(other.worst) }
    }
}

impl fmt::Display for Outcome {
    /// The error as the log tells it after the name of a path: `at 3 % of the limit`.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.worst.is_finite() {
            write!(f, "at {} % of the limit", (self.worst * 100.0).round())
        } else {
            f.write_str("past any limit (a value was not finite, or the run failed)")
        }
    }
}

/// What failed, for a refusal: each failed path with its error, and the error of a check that
/// could not run. `None` where nothing failed.
pub(crate) fn failure_text(
    f16: Option<Outcome>,
    int8: Option<Outcome>,
    error: Option<&str>,
) -> Option<String> {
    let failed: Vec<String> = [("f16", f16), ("int8", int8)]
        .into_iter()
        .filter_map(|(name, outcome)| outcome.filter(|o| !o.passed).map(|o| format!("{name} {o}")))
        .collect();
    if failed.is_empty() {
        return None;
    }
    let error = error.map(|e| format!("; {e}")).unwrap_or_default();
    Some(format!("{}{error}", failed.join(", ")))
}

/// How far `got` is from `want` in units of `limits`. `magnitude` is the sum of the absolute
/// values of the products of each element. A value that is not finite fails, and so does a
/// result of the wrong length.
pub(crate) fn compare(got: &[f32], want: &[f64], magnitude: &[f64], limits: Limits) -> Outcome {
    if got.len() != want.len() || want.len() != magnitude.len() || got.is_empty() {
        return Outcome::FAILED;
    }
    let (mut worst_element, mut error, mut reference) = (0f64, 0f64, 0f64);
    for ((got, want), magnitude) in got.iter().zip(want).zip(magnitude) {
        if !got.is_finite() {
            return Outcome::FAILED;
        }
        let difference = (f64::from(*got) - want).abs();
        worst_element = worst_element.max(difference / (limits.element * magnitude + 1e-6));
        error += difference * difference;
        reference += want * want;
    }
    let n = got.len() as f64;
    let rms = (error / n).sqrt() / (reference / n).sqrt().max(1e-30);
    let worst = worst_element.max(rms / limits.rms);
    Outcome { passed: worst <= 1.0, worst: worst as f32 }
}

/// A small generator of fixed output, so that every device and every run multiplies the same
/// numbers (xorshift64).
struct Rng(u64);

impl Rng {
    /// A value in [-1, 1).
    fn next(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 40) as f32 / 8_388_608.0 - 1.0
    }
}

/// The check's problem: the weights as Q4_K blocks (and as the host decodes them) and the
/// activations.
pub(crate) struct Problem {
    pub(crate) weights: Vec<u8>,
    pub(crate) decoded: Vec<f32>,
    /// The activation rows, one after another.
    pub(crate) x: Vec<f32>,
}

/// The problem of the check. Row `o` of the weights is scaled by 2^((o % 7) - 3) and row `r` of
/// the activations by 2^((r % 5) - 2): the first changes the scales of the blocks, the second
/// the per-row power of two of `convert_act_f16.comp`.
pub(crate) fn problem() -> Problem {
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    let values: Vec<f32> =
        (0..N_OUT * N_IN).map(|i| rng.next() * 2f32.powi((i / N_IN % 7) as i32 - 3)).collect();
    let bytes = GgmlType::Q4_K.bytes_for(values.len() as u64).expect("whole blocks") as usize;
    let mut weights = vec![0u8; bytes];
    ares_quant::quantize(GgmlType::Q4_K, &values, &mut weights).expect("Q4_K can be quantized");
    let mut decoded = vec![0f32; values.len()];
    ares_quant::dequantize(GgmlType::Q4_K, &weights, &mut decoded).expect("Q4_K can be decoded");
    let x = (0..N_ROWS * N_IN).map(|i| rng.next() * 2f32.powi((i / N_IN % 5) as i32 - 2)).collect();
    Problem { weights, decoded, x }
}

/// The exact products in f64 (`[row * N_OUT + output]`, as the kernels write them) and the
/// magnitude of each, for the weights `decoded` and the activations `x`.
pub(crate) fn reference(decoded: &[f32], x: &[f32]) -> (Vec<f64>, Vec<f64>) {
    let n_rows = x.len() / N_IN;
    let n_out = decoded.len() / N_IN;
    let mut want = vec![0f64; n_rows * n_out];
    let mut magnitude = vec![0f64; n_rows * n_out];
    for r in 0..n_rows {
        let row = &x[r * N_IN..][..N_IN];
        for o in 0..n_out {
            let (mut sum, mut size) = (0f64, 0f64);
            for (w, x) in decoded[o * N_IN..][..N_IN].iter().zip(row) {
                let product = f64::from(*w) * f64::from(*x);
                sum += product;
                size += product.abs();
            }
            want[r * n_out + o] = sum;
            magnitude[r * n_out + o] = size;
        }
    }
    (want, magnitude)
}

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn read_f32(buffer: &DeviceBuffer, count: usize) -> Result<Vec<f32>> {
    let mut bytes = vec![0u8; count * 4];
    buffer.read(0, &mut bytes)?;
    Ok(bytes.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect())
}

/// Fills the result buffer with a pattern that reads as NaN, so that an element the kernel does
/// not write fails the check as not finite. Without it an unwritten element would keep what the
/// buffer held before: for the second f16 kernel, the first one's correct value (a kernel that
/// skipped the store of its partial tiles would pass), and for the first, whatever the fresh
/// allocation held.
///
/// # Safety
///
/// `buffer` must hold `count` f32 values on `stream`'s device.
unsafe fn fill_with_nan(stream: &Stream, buffer: &DeviceBuffer, count: usize) -> Result<()> {
    // SAFETY: the caller sized the buffer; 0xffffffff is a NaN in f32, and the length is a
    // multiple of 4 at the start of the allocation, as `fill` needs.
    unsafe { stream.fill(buffer.ptr(), 0xff, count * 4) }
}

/// What a check ran with.
pub(crate) struct Run<'a> {
    pub(crate) device: &'a Device,
    pub(crate) tables: DevicePtr,
}

/// The f16 paths: `exact` (f32 sums) and `flush` (f16 sums flushed to f32) on cooperative
/// matrices, after the activations went through `convert`. One outcome for both: they share the
/// kernels' loads and stores, so one failing turns both off. The result buffer is filled with
/// NaNs before each kernel, so that an element a kernel leaves unwritten fails.
pub(crate) fn check_f16(
    run: &Run<'_>,
    convert: &Function,
    exact: &Arc<Lazy>,
    flush: &Arc<Lazy>,
) -> Result<Outcome> {
    let device = run.device;
    let problem = problem();
    let (want, magnitude) = reference(&problem.decoded, &problem.x);
    let stream = Stream::new(device)?;
    let w = DeviceBuffer::new(device, problem.weights.len() as u64)?;
    w.write(0, &problem.weights)?;
    let x = DeviceBuffer::new(device, (problem.x.len() * 4) as u64)?;
    x.write(0, &f32_bytes(&problem.x))?;
    let act = DeviceBuffer::new(
        device,
        Prefill::activation_bytes(PrefillPath::F16, N_IN as u32, N_ROWS as u32),
    )?;
    let y = DeviceBuffer::new(device, (N_ROWS * N_OUT * 4) as u64)?;
    let limit = device.physical().max_work_group_count[0];
    // SAFETY: the buffers are sized for the problem just above and stay alive until the stream
    // is synchronised below; the argument list is the one of `convert_act_f16.comp`.
    unsafe {
        convert.launch(
            &stream,
            crate::kernels::grid_1d(N_ROWS as u32, limit),
            Args::new().ptr(x.ptr()).ptr(act.ptr()).u32(N_IN as u32).u32(N_ROWS as u32),
        )?;
    }
    let mut outcome: Option<Outcome> = None;
    for (kernel, limits) in [(exact, EXACT), (flush, FLUSH)] {
        let function = kernel.get()?;
        let n_bt = (N_ROWS as u32).div_ceil(TILE);
        let groups = (N_OUT as u32).div_ceil(TILE) * n_bt;
        let args = Args::new()
            .ptr(w.ptr())
            .ptr(act.ptr())
            .ptr(y.ptr())
            .ptr(run.tables)
            .u32(N_IN as u32)
            .u32(N_OUT as u32)
            .u32(N_ROWS as u32)
            .u32(group_of(N_IN as u32, n_bt));
        // SAFETY: `y` holds N_ROWS * N_OUT values; the argument list matches mm_{f,h}_q4_K.comp,
        // and the buffers hold the matrix, the converted activations and the result of the
        // problem's shape.
        unsafe {
            fill_with_nan(&stream, &y, N_ROWS * N_OUT)?;
            function.launch(&stream, crate::kernels::grid_1d(groups, limit), args)?
        };
        stream.synchronize()?;
        let got = read_f32(&y, N_ROWS * N_OUT)?;
        let this = compare(&got, &want, &magnitude, limits);
        outcome = Some(outcome.map_or(this, |before| before.and(this)));
    }
    Ok(outcome.unwrap_or(Outcome::FAILED))
}

/// The int8 path (`mm_q4_K`) against the host's product with the activations as the integer
/// kernels see them (`ares_quant::act::dequantized`).
pub(crate) fn check_int8(run: &Run<'_>, kernel: &Function) -> Result<Outcome> {
    let device = run.device;
    let problem = problem();
    let seen = ares_quant::act::dequantized(&problem.x);
    let (want, magnitude) = reference(&problem.decoded, &seen);
    let stream = Stream::new(device)?;
    let w = DeviceBuffer::new(device, problem.weights.len() as u64)?;
    w.write(0, &problem.weights)?;
    let codes = ares_quant::act::quantize(&problem.x);
    let q = DeviceBuffer::new(device, codes.len() as u64)?;
    q.write(0, &codes)?;
    let y = DeviceBuffer::new(device, (N_ROWS * N_OUT * 4) as u64)?;
    let args = Args::new()
        .ptr(w.ptr())
        .ptr(q.ptr())
        .ptr(y.ptr())
        .u32(N_IN as u32)
        .u32(N_OUT as u32)
        .u32(N_ROWS as u32);
    let groups = (N_OUT as u32).div_ceil(TILE) * (N_ROWS as u32).div_ceil(TILE);
    let limit = device.physical().max_work_group_count[0];
    // SAFETY: `y` holds N_ROWS * N_OUT values; the argument list matches mm_q4_K.comp; the
    // buffers hold the matrix, the quantized activations and the result of the problem's shape.
    unsafe {
        fill_with_nan(&stream, &y, N_ROWS * N_OUT)?;
        kernel.launch(&stream, crate::kernels::grid_1d(groups, limit), args)?
    };
    stream.synchronize()?;
    let got = read_f32(&y, N_ROWS * N_OUT)?;
    Ok(compare(&got, &want, &magnitude, INT8))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn data() -> (Vec<f32>, Vec<f64>, Vec<f64>) {
        let want: Vec<f64> = (0..10_000).map(|i| ((i % 17) as f64 - 8.0) * 0.25).collect();
        let magnitude: Vec<f64> = want.iter().map(|w| w.abs() * 3.0 + 4.0).collect();
        let got = want.iter().map(|w| *w as f32).collect();
        (got, want, magnitude)
    }

    #[test]
    fn equal_data_passes_with_no_error() {
        let (got, want, magnitude) = data();
        for limits in [EXACT, FLUSH, INT8] {
            assert_eq!(
                compare(&got, &want, &magnitude, limits),
                Outcome { passed: true, worst: 0.0 }
            );
        }
    }

    #[test]
    fn one_element_over_its_limit_fails_just_above_one() {
        let (mut got, want, magnitude) = data();
        let at = 1234;
        let limit = EXACT.element * magnitude[at] + 1e-6;
        got[at] = (want[at] + limit * 1.01) as f32;
        let outcome = compare(&got, &want, &magnitude, EXACT);
        assert!(!outcome.passed);
        assert!(outcome.worst > 1.0 && outcome.worst < 1.05, "{outcome:?}");
        // Just under the limit passes.
        got[at] = (want[at] + limit * 0.99) as f32;
        assert!(compare(&got, &want, &magnitude, EXACT).passed);
    }

    #[test]
    fn a_value_that_is_not_finite_or_a_wrong_length_fails_at_infinity() {
        let (mut got, want, magnitude) = data();
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            got[7] = bad;
            assert_eq!(compare(&got, &want, &magnitude, FLUSH), Outcome::FAILED);
        }
        assert_eq!(compare(&got[..9], &want, &magnitude, FLUSH), Outcome::FAILED);
        assert_eq!(compare(&[], &[], &[], FLUSH), Outcome::FAILED);
        assert!(Outcome::FAILED.worst.is_infinite() && !Outcome::FAILED.passed);
    }

    /// Every element inside its limit, and the rms error over its own: a bias that is small for
    /// each element and large over all of them.
    #[test]
    fn an_rms_over_its_limit_fails_with_every_element_inside() {
        let want: Vec<f64> = (0..1000).map(|i| 1.0 + (i % 7) as f64 * 0.1).collect();
        // The magnitude of a sum is that of its value here: no cancellation.
        let magnitude = want.clone();
        // A relative error of 90 % of the element limit, and 11 times the rms limit.
        let bias = 0.9 * EXACT.element;
        assert!(bias / EXACT.rms > 1.0);
        let got: Vec<f32> = want.iter().map(|w| (w * (1.0 + bias)) as f32).collect();
        let outcome = compare(&got, &want, &magnitude, EXACT);
        assert!(!outcome.passed && outcome.worst > 1.0, "{outcome:?}");
        // Each element alone is inside its limit.
        for ((got, want), magnitude) in got.iter().zip(&want).zip(&magnitude) {
            assert!((f64::from(*got) - want).abs() <= EXACT.element * magnitude + 1e-6);
        }
    }

    #[test]
    fn the_outcome_and_the_failure_read_as_the_log_tells_them() {
        let ok = Outcome { passed: true, worst: 0.034 };
        let bad = Outcome { passed: false, worst: 8.4 };
        assert_eq!(ok.to_string(), "at 3 % of the limit");
        assert_eq!(bad.to_string(), "at 840 % of the limit");
        assert_eq!(
            Outcome::FAILED.to_string(),
            "past any limit (a value was not finite, or the run failed)"
        );
        assert_eq!(failure_text(Some(ok), None, None), None);
        assert_eq!(
            failure_text(Some(bad), Some(ok), None).as_deref(),
            Some("f16 at 840 % of the limit")
        );
        assert_eq!(
            failure_text(Some(ok), Some(Outcome::FAILED), Some("the int8 check: boom")).as_deref(),
            Some(
                "int8 past any limit (a value was not finite, or the run failed); the int8 check: \
                 boom"
            )
        );
    }

    #[test]
    fn the_limits_grow_from_exact_through_flushed_sums() {
        const {
            assert!(INT8.element < EXACT.element && EXACT.element < FLUSH.element);
            assert!(INT8.rms < EXACT.rms && EXACT.rms < FLUSH.rms);
        }
    }

    #[test]
    fn the_problem_is_the_same_every_time_and_has_the_shape_the_check_says() {
        let (a, b) = (problem(), problem());
        assert_eq!(a.weights, b.weights);
        assert_eq!(a.x, b.x);
        assert_eq!(a.weights.len(), N_OUT * N_IN / 256 * 144);
        assert_eq!(a.decoded.len(), N_OUT * N_IN);
        assert_eq!(a.x.len(), N_ROWS * N_IN);
        // Two whole tiles and a partial one of weight rows, one whole and a partial of
        // activation rows, and whole blocks and steps of 64 on a row.
        assert_eq!(N_OUT.div_ceil(TILE as usize), 3);
        assert!(!N_OUT.is_multiple_of(TILE as usize) && !N_ROWS.is_multiple_of(TILE as usize));
        assert_eq!(N_IN % 256, 0);
        // The rows are scaled by their powers of two: row 4 of the activations is 2^2 times
        // the unscaled values, row 2 is 2^0.
        let largest =
            |row: usize| a.x[row * N_IN..][..N_IN].iter().fold(0f32, |m, v| m.max(v.abs()));
        assert!(largest(4) > 2.0 && largest(1) < 1.0);
    }

    /// The reference against a loop written out by hand on one block of weights and two rows.
    #[test]
    fn the_reference_is_the_sum_of_products_and_of_their_sizes() {
        let decoded: Vec<f32> = (0..N_IN).map(|i| (i % 5) as f32 - 2.0).collect();
        let mut x = vec![0f32; 2 * N_IN];
        for (i, v) in x.iter_mut().enumerate() {
            *v = if i < N_IN { 0.5 } else { -0.25 * ((i % 3) as f32 - 1.0) };
        }
        let (want, magnitude) = reference(&decoded, &x);
        assert_eq!((want.len(), magnitude.len()), (2, 2));
        let (mut sum0, mut size0, mut sum1, mut size1) = (0f64, 0f64, 0f64, 0f64);
        for k in 0..N_IN {
            let w = f64::from(decoded[k]);
            sum0 += w * 0.5;
            size0 += (w * 0.5).abs();
            let x1 = f64::from(x[N_IN + k]);
            sum1 += w * x1;
            size1 += (w * x1).abs();
        }
        assert_eq!(want, [sum0, sum1]);
        assert_eq!(magnitude, [size0, size1]);
    }
}
