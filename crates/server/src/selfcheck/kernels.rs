//! The kernel check: the decode kernels of every weight type on every device of both
//! backends, held to the CPU, through `ares-gpu`'s one surface over CUDA and Vulkan.
//!
//! It is the server's own run of the twin tests of the weight kernels
//! (`crates/vulkan/tests/mmvq.rs` and `crates/cuda/tests/mmvq.rs`, whose data and bounds it
//! takes): it needs no model file and no model path on the backend, so it runs on a device
//! that serves no model yet (a Vulkan device today) as well as on one that does.
//!
//! - The activations are quantized on the device and must equal the CPU's
//!   (`ares_quant::act`) bit for bit: codes and scales.
//! - For each weight type the device has a decode kernel for, random blocks times
//!   activations with outliers, one row and eight: the result must be the exact weights
//!   (`ares_quant::dequantize`) times the dequantized activations up to the rounding of f32
//!   sums (5e-5 of the sum of magnitudes), and within 3 % of a sum's size of the product
//!   with the unquantized activations. An output that is not a finite number (NaN or
//!   infinity, what a broken f16 or integer-dot path of a driver tends to write) fails the
//!   type whatever the bounds say.

use ares_core::GgmlType;
use ares_gpu::{DeviceBuffer as _, Gpu, Kernels as _, Stream as _};
use ares_quant::act;
use serde::Serialize;

/// The bound on the difference from the emulation, relative to the sum of magnitudes.
pub const TIGHT: f64 = 5e-5;
/// The bound on the difference from the unquantized product, relative to a sum's size.
pub const LOOSE: f64 = 0.03;

/// The types with a decode kernel to check, and the byte offsets of the f16 fields of a
/// block that must be finite (`crates/vulkan/tests/mmvq.rs`, `TYPES`; every other byte of
/// these blocks may be any value). The first eleven are the types of the models.
const TYPES: [(GgmlType, &[usize]); 21] = [
    (GgmlType::Q4_K, &[0, 2]),
    (GgmlType::Q5_K, &[0, 2]),
    (GgmlType::Q6_K, &[208]),
    (GgmlType::Q3_K, &[108]),
    (GgmlType::IQ4_XS, &[0]),
    (GgmlType::IQ4_NL, &[0]),
    (GgmlType::IQ3_S, &[0]),
    (GgmlType::IQ3_XXS, &[0]),
    (GgmlType::IQ2_S, &[0]),
    (GgmlType::IQ2_XS, &[0]),
    (GgmlType::Q8_0, &[0]),
    (GgmlType::Q4_0, &[0]),
    (GgmlType::Q4_1, &[0, 2]),
    (GgmlType::Q5_0, &[0]),
    (GgmlType::Q5_1, &[0, 2]),
    (GgmlType::Q2_K, &[80, 82]),
    (GgmlType::IQ2_XXS, &[0]),
    (GgmlType::IQ1_S, &[0]),
    (GgmlType::TQ1_0, &[52]),
    (GgmlType::TQ2_0, &[64]),
    (GgmlType::Q1_0, &[0]),
];

/// What the check of one device gave.
#[derive(Debug, Clone, Serialize)]
pub struct KernelCheck {
    /// `cuda`, `hip` or `vulkan`.
    pub backend: &'static str,
    pub device: u32,
    pub name: String,
    /// `passed`, `failed`, `error` (it did not run to a result) or `skipped`.
    pub status: &'static str,
    pub reason: Option<String>,
    /// Why the server would not use the device (an integrated GPU beside a discrete one): its
    /// result is kept apart and is no part of the check's verdict.
    pub not_used: Option<String>,
    /// Whether the quantized activations equal the CPU's bit for bit.
    pub activations_exact: Option<bool>,
    pub types: Vec<TypeCheck>,
}

/// The decode kernel of one weight type.
#[derive(Debug, Clone, Serialize)]
pub struct TypeCheck {
    #[serde(rename = "type")]
    pub ty: String,
    /// The worst difference from the emulation, relative to the sum of magnitudes.
    pub tight: f64,
    /// The worst difference from the unquantized product, relative to a sum's size.
    pub loose: f64,
    /// Outputs that were NaN or infinite; `tight` and `loose` are of the others.
    pub non_finite: usize,
    pub passed: bool,
}

impl TypeCheck {
    /// Whether outputs that lie `tight` and `loose` from the CPU's, `non_finite` of them
    /// not numbers, pass. A bound that is itself not a number fails.
    fn passes(tight: f64, loose: f64, non_finite: usize) -> bool {
        non_finite == 0 && tight < TIGHT && loose < LOOSE
    }
}

/// The larger of two deviations, where NaN is the largest (`f64::max` would drop it).
pub(super) fn worse(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() { f64::NAN } else { a.max(b) }
}

/// A small deterministic generator, so that every machine checks the same data.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    /// A value in [-1, 1).
    fn unit(&mut self) -> f32 {
        ((self.next() >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }

    /// A value of a normal distribution, sometimes an outlier as real activations have.
    fn activation(&mut self) -> f32 {
        let u1 = (self.unit() + 1.0) * 0.5 + 1e-7;
        let u2 = self.unit();
        let normal = (-2.0 * u1.ln()).sqrt() * (std::f32::consts::PI * u2).cos();
        if self.next().is_multiple_of(400) { normal * 30.0 } else { normal }
    }
}

/// `n_blocks` blocks of `ty` of random bytes with finite f16 scales of both signs.
fn random_blocks(rng: &mut Rng, ty: GgmlType, scales: &[usize], n_blocks: usize) -> Vec<u8> {
    let block = ty.block_bytes() as usize;
    let mut bytes: Vec<u8> = (0..n_blocks * block).map(|_| (rng.next() >> 32) as u8).collect();
    for blk in bytes.chunks_exact_mut(block) {
        for &offset in scales {
            let scale = (0.002 + 0.02 * (rng.unit() * 0.5 + 0.5))
                * if rng.next().is_multiple_of(4) { -1.0 } else { 1.0 };
            blk[offset..offset + 2].copy_from_slice(&ares_quant::f32_to_f16(scale).to_le_bytes());
        }
    }
    bytes
}

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn gpu<T>(result: ares_gpu::Result<T>) -> Result<T, String> {
    result.map_err(|e| e.to_string())
}

/// How far `have` (n_batch rows of n_out outputs) lies from the emulation and from the
/// unquantized product: `(tight, loose, non_finite)`, the first two over the outputs that
/// are finite numbers, the third the count of those that are not.
fn deviation(
    ty: GgmlType,
    w: &[u8],
    x: &[f32],
    n_in: usize,
    n_out: usize,
    have: &[f32],
) -> Result<(f64, f64, usize), String> {
    let mut weights = vec![0f32; n_in * n_out];
    ares_quant::dequantize(ty, w, &mut weights).map_err(|e| e.to_string())?;
    let n_batch = x.len() / n_in;
    let (mut tight, mut err2, mut scale2, mut non_finite) = (0f64, 0f64, 0f64, 0usize);
    for b in 0..n_batch {
        let xb = &x[b * n_in..][..n_in];
        let groups: Vec<act::Group> = act::groups(xb).collect();
        for r in 0..n_out {
            let row = &weights[r * n_in..][..n_in];
            let (mut emulated, mut magnitude, mut exact, mut squares) = (0f64, 0f64, 0f64, 0f64);
            for (k, weight) in row.iter().enumerate() {
                let w = f64::from(*weight);
                let group = &groups[k / act::GROUP];
                let xq = f64::from(group.d) * f64::from(group.codes[k % act::GROUP]);
                emulated += w * xq;
                magnitude += (w * xq).abs();
                exact += w * f64::from(xb[k]);
                squares += (w * f64::from(xb[k])).powi(2);
            }
            let h = f64::from(have[b * n_out + r]);
            if !h.is_finite() {
                non_finite += 1;
                continue;
            }
            tight = worse(tight, (h - emulated).abs() / magnitude.max(1e-30));
            err2 += (h - exact).powi(2);
            scale2 += squares;
        }
    }
    Ok((tight, (err2 / scale2.max(1e-30)).sqrt(), non_finite))
}

/// Runs the check on `device`.
pub fn check<B: Gpu>(device: &B::Device, check: &mut KernelCheck) {
    match run::<B>(device, check) {
        Ok(()) => {
            let failed: Vec<String> = check
                .types
                .iter()
                .filter(|t| !t.passed)
                .map(|t| match t.non_finite {
                    0 => t.ty.clone(),
                    n => format!("{} ({n} outputs not a number)", t.ty),
                })
                .collect();
            if check.activations_exact == Some(false) {
                check.status = "failed";
                check.reason = Some("the quantized activations differ from the CPU's".into());
            } else if !failed.is_empty() {
                check.status = "failed";
                check.reason = Some(format!("the decode kernels of {}", failed.join(", ")));
            } else {
                check.status = "passed";
            }
        }
        Err(error) => {
            check.status = "error";
            check.reason = Some(error);
        }
    }
}

fn run<B: Gpu>(device: &B::Device, check: &mut KernelCheck) -> Result<(), String> {
    let kernels = gpu(B::Kernels::load(device))?;
    let stream = gpu(B::Stream::new(device))?;
    let mut rng = Rng(0x2545_f491_4f6c_dd1d);

    // The activations, quantized on the device and on the CPU.
    let (n_in, n_batch) = (5120usize, 3usize);
    let mut x: Vec<f32> = (0..n_in * n_batch).map(|_| rng.activation()).collect();
    x[..32].fill(0.0);
    x[64..96].fill(0.25);
    let dx = gpu(B::DeviceBuffer::new(device, x.len() as u64 * 4))?;
    gpu(dx.write(0, &f32_bytes(&x)))?;
    let bytes = B::Kernels::quantized_activation_bytes(n_in as u32, n_batch as u32);
    let dq = gpu(B::DeviceBuffer::new(device, bytes))?;
    // SAFETY: the buffers were sized for these shapes just above, and the stream is
    // synchronized before they are read or dropped.
    unsafe {
        gpu(kernels.quantize_activations(
            &stream,
            dx.ptr(),
            dq.ptr(),
            n_in as u32,
            n_batch as u32,
        ))?;
    }
    gpu(stream.synchronize())?;
    let mut got = vec![0u8; bytes as usize];
    gpu(dq.read(0, &mut got))?;
    let groups: Vec<act::Group> = act::groups(&x).collect();
    let pairs_at = act::Layout::of(x.len() as u64).pairs_at as usize;
    let exact = groups.iter().enumerate().all(|(g, group)| {
        let codes = got[act::GROUP * g..][..act::GROUP].iter().map(|b| *b as i8);
        let at = pairs_at + 8 * g;
        let d = f32::from_le_bytes(got[at..at + 4].try_into().expect("four bytes"));
        let s = f32::from_le_bytes(got[at + 4..at + 8].try_into().expect("four bytes"));
        codes.eq(group.codes)
            && d.to_bits() == group.d.to_bits()
            && s.to_bits() == group.s.to_bits()
    });
    check.activations_exact = Some(exact);

    for (ty, scales) in TYPES {
        if !B::Kernels::has_fast_matvec(ty) {
            continue;
        }
        let block = ty.block_values() as usize;
        let (mut worst, mut non_finite) = ((0f64, 0f64), 0usize);
        // One row and eight, over rows that do not fill a thread block.
        for (n_in, n_out, n_batch) in [(block * 16, 67usize, 1usize), (block * 8, 37, 8)] {
            let w = random_blocks(&mut rng, ty, scales, n_in / block * n_out);
            let x: Vec<f32> = (0..n_in * n_batch).map(|_| rng.activation()).collect();
            let dw = gpu(B::DeviceBuffer::new(device, w.len() as u64))?;
            gpu(dw.write(0, &w))?;
            let dx = gpu(B::DeviceBuffer::new(device, x.len() as u64 * 4))?;
            gpu(dx.write(0, &f32_bytes(&x)))?;
            let bytes = B::Kernels::quantized_activation_bytes(n_in as u32, n_batch as u32);
            let dq = gpu(B::DeviceBuffer::new(device, bytes))?;
            let dy = gpu(B::DeviceBuffer::new(device, (n_batch * n_out * 4) as u64))?;
            // SAFETY: the buffers were sized for these shapes just above, and the stream is
            // synchronized before they are read or dropped.
            unsafe {
                gpu(kernels.quantize_activations(
                    &stream,
                    dx.ptr(),
                    dq.ptr(),
                    n_in as u32,
                    n_batch as u32,
                ))?;
                gpu(kernels.matvec(
                    &stream,
                    ty,
                    dw.ptr().into(),
                    dq.ptr(),
                    dy.ptr(),
                    n_in as u32,
                    n_out as u32,
                    n_batch as u32,
                ))?;
            }
            gpu(stream.synchronize())?;
            let mut out = vec![0u8; n_batch * n_out * 4];
            gpu(dy.read(0, &mut out))?;
            let have: Vec<f32> =
                out.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect();
            let (tight, loose, bad) = deviation(ty, &w, &x, n_in, n_out, &have)?;
            worst = (worse(worst.0, tight), worse(worst.1, loose));
            non_finite += bad;
        }
        check.types.push(TypeCheck {
            ty: ty.name().to_owned(),
            tight: worst.0,
            loose: worst.1,
            non_finite,
            passed: TypeCheck::passes(worst.0, worst.1, non_finite),
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_emulation_of_a_right_result_is_within_the_bounds_and_a_wrong_one_is_not() {
        let mut rng = Rng(7);
        let ty = GgmlType::Q4_K;
        let (n_in, n_out) = (512, 9);
        let w = random_blocks(&mut rng, ty, &[0, 2], n_in / 256 * n_out);
        let x: Vec<f32> = (0..n_in * 2).map(|_| rng.activation()).collect();
        // The emulation itself, in f32: what a right kernel computes.
        let mut weights = vec![0f32; n_in * n_out];
        ares_quant::dequantize(ty, &w, &mut weights).unwrap();
        let xq: Vec<f32> = x.chunks(n_in).flat_map(act::dequantized).collect();
        let have: Vec<f32> = (0..2)
            .flat_map(|b| {
                let (xq, weights) = (&xq, &weights);
                (0..n_out).map(move |r| {
                    let row = &weights[r * n_in..][..n_in];
                    let xb = &xq[b * n_in..][..n_in];
                    row.iter().zip(xb).map(|(w, x)| f64::from(*w) * f64::from(*x)).sum::<f64>()
                        as f32
                })
            })
            .collect();
        let (tight, loose, bad) = deviation(ty, &w, &x, n_in, n_out, &have).unwrap();
        assert!(TypeCheck::passes(tight, loose, bad), "{tight} {loose} {bad}");
        // One output off by a tenth of its size.
        let mut wrong = have.clone();
        wrong[3] *= 1.1;
        let (tight, loose, bad) = deviation(ty, &w, &x, n_in, n_out, &wrong).unwrap();
        assert!(tight > TIGHT && !TypeCheck::passes(tight, loose, bad), "{tight}");
        // Outputs that are no numbers fail: one, or all of them, NaN or infinite.
        for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut one = have.clone();
            one[5] = value;
            let (tight, loose, bad) = deviation(ty, &w, &x, n_in, n_out, &one).unwrap();
            assert_eq!(bad, 1);
            assert!(!TypeCheck::passes(tight, loose, bad), "{value}");
            let all = vec![value; have.len()];
            let (tight, loose, bad) = deviation(ty, &w, &x, n_in, n_out, &all).unwrap();
            assert_eq!(bad, all.len());
            assert!(!TypeCheck::passes(tight, loose, bad), "{value}");
        }
        // A bound that is not a number fails, and the worst of two keeps it.
        assert!(!TypeCheck::passes(f64::NAN, 0.0, 0));
        assert!(!TypeCheck::passes(0.0, f64::NAN, 0));
        assert!(worse(0.0, f64::NAN).is_nan() && worse(f64::NAN, 1.0).is_nan());
        assert_eq!(worse(1e-6, 2e-6), 2e-6);
    }

    #[test]
    fn the_scales_of_random_blocks_are_finite() {
        let mut rng = Rng(1);
        for (ty, scales) in TYPES {
            let blocks = random_blocks(&mut rng, ty, scales, 4);
            let mut values = vec![0f32; 4 * ty.block_values() as usize];
            ares_quant::dequantize(ty, &blocks, &mut values).unwrap();
            assert!(values.iter().all(|v| v.is_finite()), "{ty}");
        }
    }
}
