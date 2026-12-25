//! The FP4 products of class 12.0 (`kernels/fp4.cuh`) against the products of the values their
//! operands hold. They open the GPUs, so they run only with `ARES_TEST_CUDA=1`, and only on a card
//! of the class.

// The tests launch kernels on buffers they allocated a few lines earlier, with sizes taken from
// the same shapes; a comment on each of the launches would repeat that.
#![allow(clippy::undocumented_unsafe_blocks)]

use ares_core::GgmlType;
use ares_cuda::{Device, DeviceBuffer, Fp4, Stream, Wait, WeightPtr, devices};
use ares_testing::{Rng, blocks};

/// The levels of E2M1.
const LEVELS: [f64; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];

fn fp4s() -> Vec<(Device, Fp4)> {
    if std::env::var_os("ARES_TEST_CUDA").is_none() {
        eprintln!("skipped: set ARES_TEST_CUDA=1 to run the tests that open GPUs");
        return Vec::new();
    }
    let open = (0..devices().unwrap().len() as u32).map(|i| Device::open(i, Wait::Block).unwrap());
    open.filter_map(|d| Fp4::load(&d).unwrap().map(|fp4| (d, fp4))).collect()
}

fn holding(device: &Device, data: &[u8]) -> DeviceBuffer {
    let buffer = DeviceBuffer::new(device, data.len() as u64).unwrap();
    buffer.write(0, data).unwrap();
    buffer
}

fn read(stream: &Stream, buffer: &DeviceBuffer, n: usize) -> Vec<f32> {
    stream.synchronize().unwrap();
    let mut out = vec![0u8; 4 * n];
    buffer.read(0, &mut out).unwrap();
    out.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect()
}

/// Rows rounded to one term of FP4 as the kernel does: the nearest level (ties to the even code) of
/// the nearest scale.
fn rounded(row: &[f32]) -> Vec<f64> {
    let g = row.iter().fold(0.0f32, |m, v| m.max(v.abs())) * (1.0 / 2688.0);
    let scales: Vec<f32> = (0..0x7f)
        .map(|c: i32| match c >> 3 {
            0 => (c & 7) as f32 / 512.0,
            exp => (1.0 + (c & 7) as f32 / 8.0) * 2f32.powi(exp - 7),
        })
        .collect();
    let mut out = Vec::new();
    for sub in row.as_chunks::<16>().0 {
        let largest = sub.iter().fold(0.0f32, |m, v| m.max(v.abs())) / g / 6.0;
        let near = |c: &usize| (scales[*c] - largest).abs();
        let code = (0..0x7f)
            .min_by(|a, b| near(a).total_cmp(&near(b)).then((a & 1).cmp(&(b & 1))))
            .unwrap();
        let s = f64::from(scales[code]) * f64::from(g);
        out.extend(sub.iter().map(|v| {
            let x = f64::from(v.abs()) / s;
            let near = |i: &usize| (LEVELS[*i] - x).abs();
            let level =
                (0..8).min_by(|a, b| near(a).total_cmp(&near(b)).then((a & 1).cmp(&(b & 1))));
            LEVELS[level.unwrap()] * s * f64::from(v.signum())
        }));
    }
    out
}

/// The blocks of `rows` rows (a multiple of 128) as Basalt's planes: the codes, value `2 j` of 16
/// in the low half of byte `j`, then for every 128 rows and 64 values of K the four scales of row
/// `r` at `(r % 32) * 16 + r / 32 * 4`.
fn planes(w: &[u8], rows: usize, n_in: usize) -> Vec<u8> {
    let per_row = n_in / 64;
    let mut codes = vec![0u8; rows * n_in / 2];
    let mut scales = vec![0u8; rows * n_in / 16];
    for r in 0..rows {
        for k in 0..per_row {
            let block = &w[(r * per_row + k) * 36..][..36];
            let at = ((r / 128 * per_row + k) * 32 + r % 32) * 16 + r % 128 / 32 * 4;
            scales[at..at + 4].copy_from_slice(&block[..4]);
            for s in 0..4 {
                let sub = &block[4 + 8 * s..][..8];
                let value = |j: usize| (sub[j % 8] >> (4 * (j / 8))) & 15;
                for j in 0..8 {
                    codes[r * n_in / 2 + k * 32 + 8 * s + j] = value(2 * j) | value(2 * j + 1) << 4;
                }
            }
        }
    }
    [codes, scales].concat()
}

#[test]
fn the_product_is_that_of_the_rounded_operands() {
    for (device, fp4) in fp4s() {
        let stream = Stream::new(&device, 0).unwrap();
        let mut rng = Rng(0x5eed_0f94);
        for (n_in, n_out, n_batch) in
            [(256usize, 128usize, 1usize), (1024, 384, 300), (5120, 256, 512)]
        {
            let w = blocks::random_blocks(&mut rng, GgmlType::NVFP4, n_out * n_in / 64);
            let x: Vec<f32> = (0..n_batch * n_in).map(|_| rng.activation()).collect();
            let bytes: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
            let (dw, dx) = (holding(&device, &planes(&w, n_out, n_in)), holding(&device, &bytes));
            let act = Fp4::activation_bytes(n_in as u32, n_batch as u32);
            let act = DeviceBuffer::new(&device, act).unwrap();
            let y = holding(&device, &vec![0xff; 4 * n_batch * n_out]);
            let (k, r, b) = (n_in as u32, n_out as u32, n_batch as u32);
            let factor = 2f32.powi(-5);
            unsafe {
                fp4.quantize(&stream, dx.ptr(), act.ptr(), k, b).unwrap();
                let w = WeightPtr { at: dw.ptr(), factor };
                fp4.product(&stream, w, act.ptr(), y.ptr(), k, r, b).unwrap();
            }
            let got = read(&stream, &y, n_batch * n_out);
            let mut weights = vec![0.0f32; n_out * n_in];
            ares_quant::dequantize(GgmlType::NVFP4, &w, &mut weights).unwrap();
            let mut worst = 0.0f64;
            for c in [0, n_batch / 2, n_batch - 1] {
                let row = rounded(&x[c * n_in..][..n_in]);
                for r in 0..n_out {
                    let pairs = weights[r * n_in..][..n_in].iter().zip(&row);
                    let (sum, size) = pairs.fold((0.0, 0.0), |(sum, size), (w, x)| {
                        let p = f64::from(*w) * x;
                        (sum + p, size + p.abs())
                    });
                    let got = f64::from(got[c * n_out + r]);
                    worst =
                        worst.max((got - sum * f64::from(factor)).abs() / size / f64::from(factor));
                }
            }
            eprintln!("RES {n_out} x {n_in}, {n_batch} rows: within {worst:.1e} of the sum's size");
            assert!(worst < 2e-6, "{n_out} x {n_in}, {n_batch} rows: {worst:.1e}");
        }
    }
}
