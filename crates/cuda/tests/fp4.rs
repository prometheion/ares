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

/// A row as two terms of FP4, as the kernel rounds it: of each term the nearest scale and the nearest
/// levels, both to the even code from the middle, and the second term of what the first leaves.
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
        let (mut left, mut sum) = (*sub, [0.0f64; 16]);
        for _ in 0..2 {
            let largest = left.iter().fold(0.0f32, |m, v| m.max(v.abs())) * (1.0 / g) * (1.0 / 6.0);
            let near = |c: &usize| (scales[*c] - largest).abs();
            let code = (0..0x7f)
                .min_by(|a, b| near(a).total_cmp(&near(b)).then((a & 1).cmp(&(b & 1))))
                .unwrap();
            let unit = scales[code] * g;
            for (left, sum) in left.iter_mut().zip(&mut sum) {
                let x = if unit > 0.0 { left.abs() * (1.0 / unit) } else { 0.0 };
                let near = |i: &usize| (LEVELS[*i] as f32 - x).abs();
                let level = (0..8)
                    .min_by(|a, b| near(a).total_cmp(&near(b)).then((a & 1).cmp(&(b & 1))))
                    .unwrap();
                let value = (LEVELS[level] as f32).copysign(*left);
                *left = (-value).mul_add(unit, *left);
                *sum += f64::from(value) * f64::from(unit);
            }
        }
        out.extend(sum);
    }
    out
}

#[test]
fn the_product_is_that_of_the_rounded_operands() {
    for (device, fp4) in fp4s() {
        let stream = Stream::new(&device, 0).unwrap();
        let mut rng = Rng(0x5eed_0f94);
        for (n_in, n_out, n_batch) in
            [(256usize, 128usize, 1usize), (1024, 397, 300), (2304, 8, 64), (5120, 256, 512)]
        {
            let w = blocks::random_blocks(&mut rng, GgmlType::NVFP4, n_out * n_in / 64);
            let x: Vec<f32> = (0..n_batch * n_in).map(|_| rng.activation()).collect();
            let bytes: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
            let (dw, dx) = (holding(&device, &w), holding(&device, &bytes));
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
            let (mut worst, mut off, mut all) = (0.0f64, 0.0f64, 0.0f64);
            for c in [0, n_batch / 2, n_batch - 1] {
                let plain = &x[c * n_in..][..n_in];
                let row = rounded(plain);
                for (x, rounded) in plain.iter().zip(&row) {
                    off += (f64::from(*x) - rounded).powi(2);
                    all += f64::from(*x).powi(2);
                }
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
            let off = (off / all).sqrt();
            eprintln!(
                "RES {n_out} x {n_in}, {n_batch} rows: within {worst:.1e} of the sum's size, the rows \
                 {off:.4} from theirs"
            );
            assert!(off < 0.015, "two terms are within 1.5 % of a row: {off:.4}");
            assert!(worst < 2e-6, "{n_out} x {n_in}, {n_batch} rows: {worst:.1e}");
        }
    }
}

#[test]
fn a_row_of_zeros_gives_zeros_and_a_row_does_not_ask_what_is_beside_it() {
    for (device, fp4) in fp4s() {
        let stream = Stream::new(&device, 0).unwrap();
        let mut rng = Rng(0x2e40);
        let (n_in, n_out, n_batch) = (512usize, 130usize, 140usize);
        let w =
            holding(&device, &blocks::random_blocks(&mut rng, GgmlType::NVFP4, n_out * n_in / 64));
        let mut x: Vec<f32> = (0..n_batch * n_in).map(|_| rng.activation()).collect();
        x[3 * n_in..][..n_in].fill(0.0);
        let row = x[7 * n_in..][..n_in].to_vec();
        x[133 * n_in..][..n_in].copy_from_slice(&row);
        let bytes: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
        let x = holding(&device, &bytes);
        let (k, r, b) = (n_in as u32, n_out as u32, n_batch as u32);
        let act = DeviceBuffer::new(&device, Fp4::activation_bytes(k, b)).unwrap();
        // One output more than there are, which stays as it is.
        let y = holding(&device, &vec![0x3f; 4 * (n_batch * n_out + 1)]);
        unsafe {
            fp4.quantize(&stream, x.ptr(), act.ptr(), k, b).unwrap();
            fp4.product(&stream, w.ptr().into(), act.ptr(), y.ptr(), k, r, b).unwrap();
        }
        let got = read(&stream, &y, n_batch * n_out + 1);
        let of = |row: usize| &got[row * n_out..][..n_out];
        assert!(of(3).iter().all(|v| *v == 0.0));
        assert_eq!(of(7), of(133));
        assert!(got.iter().all(|v| v.is_finite()));
        assert_eq!(got[n_batch * n_out].to_bits(), 0x3f3f_3f3f);
    }
}

/// FP4 has no NaN and no infinity: a row that holds one must not come out as numbers, so that a
/// broken request ends with an error as on every other path.
#[test]
fn a_row_with_a_value_that_is_no_number_gives_none() {
    for (device, fp4) in fp4s() {
        let stream = Stream::new(&device, 0).unwrap();
        let mut rng = Rng(0x0bad);
        let (n_in, n_out, n_batch) = (512usize, 130usize, 80usize);
        let w =
            holding(&device, &blocks::random_blocks(&mut rng, GgmlType::NVFP4, n_out * n_in / 64));
        let mut x: Vec<f32> = (0..n_batch * n_in).map(|_| rng.activation()).collect();
        let broken = [(0, 0, f32::NAN), (17, 511, -f32::NAN), (40, 100, f32::INFINITY)];
        for (row, at, value) in broken {
            x[row * n_in + at] = value;
        }
        let bytes: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
        let x = holding(&device, &bytes);
        let (k, r, b) = (n_in as u32, n_out as u32, n_batch as u32);
        let act = DeviceBuffer::new(&device, Fp4::activation_bytes(k, b)).unwrap();
        let y = holding(&device, &vec![0; 4 * n_batch * n_out]);
        unsafe {
            fp4.quantize(&stream, x.ptr(), act.ptr(), k, b).unwrap();
            fp4.product(&stream, w.ptr().into(), act.ptr(), y.ptr(), k, r, b).unwrap();
        }
        for (row, got) in read(&stream, &y, n_batch * n_out).chunks_exact(n_out).enumerate() {
            let none = broken.iter().any(|(broken, ..)| *broken == row);
            assert!(got.iter().all(|v| v.is_finite() != none), "row {row}");
        }
    }
}
