//! The factor of a matrix ([`WeightPtr`]) through every product of `ares_gpu::Kernels`, written
//! once for any backend: an NVFP4 file stores a matrix without a factor of its values, which the
//! kernels multiply the outputs by (#471). The experts' factors are held to the CPU reference in
//! the made-up models (`crates/model/tests/mixture_pipeline.rs`).
//!
//! They open the GPUs, so each runs only when its backend is asked for:
//!
//! ```sh
//! ARES_TEST_VULKAN=1 ARES_TEST_CUDA=1 cargo test -p ares-gpu --test factors -- --test-threads=1
//! ```

// The tests launch kernels on buffers they allocated a few lines earlier, with sizes taken from
// the same shapes; a comment on each of the launches would repeat that.
#![allow(clippy::undocumented_unsafe_blocks)]

use ares_core::GgmlType;
use ares_gpu::{
    Cuda, DeviceBuffer as _, Gpu, Kernels as _, MatvecPart, MatvecTwo, PrefillPath, Stream as _,
    Vulkan, WeightPtr,
};
use ares_testing::{Rng, blocks};

const TY: GgmlType = GgmlType::NVFP4;

fn bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

struct Bench<B: Gpu> {
    device: B::Device,
    kernels: B::Kernels,
    stream: B::Stream,
}

impl<B: Gpu> Bench<B> {
    fn new(device: B::Device) -> Self {
        let (kernels, stream) =
            (B::Kernels::load(&device).unwrap(), B::Stream::new(&device).unwrap());
        Self { device, kernels, stream }
    }

    fn holding(&self, data: &[u8]) -> B::DeviceBuffer {
        let buffer = B::DeviceBuffer::new(&self.device, data.len() as u64).unwrap();
        buffer.write(0, data).unwrap();
        buffer
    }

    fn floats(&self, buffer: &B::DeviceBuffer, n: usize) -> Vec<f32> {
        self.stream.synchronize().unwrap();
        let mut out = vec![0u8; 4 * n];
        buffer.read(0, &mut out).unwrap();
        out.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect()
    }

    /// The products of the matrix `w` with the rows `x`, by every kernel that has one: its name
    /// and the outputs.
    fn products(&self, w: &[u8], x: &[f32], n_in: u32, factor: f32) -> Vec<(String, Vec<f32>)> {
        let (kernels, stream) = (&self.kernels, &self.stream);
        let n_out = (w.len() as u64 / TY.bytes_for(u64::from(n_in)).unwrap()) as u32;
        let rows = x.len() as u32 / n_in;
        let (w, x) = (self.holding(w), self.holding(&bytes(x)));
        let w = WeightPtr { at: w.ptr(), factor };
        let n = (n_out * rows) as usize;
        let y = self.holding(&vec![0u8; 4 * n]);
        let mut all = Vec::new();
        let few = rows.min(8);
        let m = (n_out * few) as usize;
        let act = vec![0u8; B::Kernels::quantized_activation_bytes(n_in, rows) as usize];
        let q = self.holding(&act);
        unsafe {
            kernels.quantize_activations(stream, x.ptr(), q.ptr(), n_in, few).unwrap();
            kernels.matvec(stream, TY, w, q.ptr(), y.ptr(), n_in, n_out, few).unwrap();
            all.push(("matvec".to_owned(), self.floats(&y, m)));
            kernels.matvec_exact(stream, TY, w, q.ptr(), y.ptr(), n_in, n_out, few).unwrap();
            all.push(("matvec_exact".to_owned(), self.floats(&y, m)));
        }
        if kernels.has_matvec_two() {
            // The second matrix without a factor, so that the two are told apart.
            let y1 = self.holding(&vec![0u8; 4 * m]);
            let part = |w, y: &B::DeviceBuffer| MatvecPart { w, y: y.ptr(), n_out };
            let second = Some(part(w.at.into(), &y1));
            let two = MatvecTwo { ty: TY, first: part(w, &y), second, side: None, scale: None };
            unsafe { kernels.matvec_two(stream, &two, q.ptr(), n_in, few).unwrap() };
            all.push(("matvec_two, first".to_owned(), self.floats(&y, m)));
            let plain = self.floats(&y1, m).iter().map(|v| v * factor).collect();
            all.push(("matvec_two, second".to_owned(), plain));
        }
        for path in [PrefillPath::F16, PrefillPath::F16Flush, PrefillPath::Int8] {
            if !kernels.has_prefill_path(TY, path) {
                continue;
            }
            // Every shape of the tile kernels.
            for rows in [rows, 40, 9] {
                let act = B::Kernels::prefill_activation_bytes(path, n_in, rows);
                let act = self.holding(&vec![0u8; act as usize]);
                let (xs, a) = (x.ptr(), act.ptr());
                unsafe {
                    kernels.prepare_prefill_activations(stream, path, xs, a, n_in, rows).unwrap();
                    kernels.matmul(stream, TY, path, w, a, y.ptr(), n_in, n_out, rows).unwrap();
                }
                all.push((
                    format!("{path:?}, {rows} rows"),
                    self.floats(&y, (n_out * rows) as usize),
                ));
            }
        }
        all
    }
}

/// The outputs of a matrix with a factor are those without it times the factor; of a power of
/// two, to the bit.
fn a_factor_multiplies_the_outputs<B: Gpu>(device: B::Device) {
    let bench = Bench::<B>::new(device);
    let mut rng = Rng(0x1f2e_3d4c);
    let (n_in, n_out, rows) = (1024u32, 200usize, 130usize);
    let w = blocks::random_blocks(&mut rng, TY, n_out * n_in as usize / 64);
    let x: Vec<f32> = (0..rows * n_in as usize).map(|_| rng.activation()).collect();
    let plain = bench.products(&w, &x, n_in, 1.0);
    for factor in [2f32.powi(-12), 3.1e-4] {
        let with = bench.products(&w, &x, n_in, factor);
        assert_eq!(plain.len(), with.len());
        for ((what, plain), (_, with)) in plain.iter().zip(&with) {
            for (plain, with) in plain.iter().zip(with) {
                let want = plain * factor;
                let room = if factor.log2().fract() == 0.0 { 0.0 } else { 3e-7 * want.abs() };
                assert!((with - want).abs() <= room, "{what} times {factor}: {with} for {want}");
            }
        }
    }
}

/// A product in pieces of K (`Kernels::matmul_parts`) has the factor in every piece: with a power
/// of two its sum is that without the factor times it, to the bit.
fn a_product_in_pieces_has_the_factor_in_each<B: Gpu>(device: B::Device) {
    let bench = Bench::<B>::new(device);
    let (kernels, stream) = (&bench.kernels, &bench.stream);
    let mut rng = Rng(0x2b7e_1516);
    let (n_in, n_out, rows) = (2 * 1024 + 192u32, 133u32, 70u32);
    let blocks = (n_out * n_in / 64) as usize;
    let at = bench.holding(&blocks::random_blocks(&mut rng, TY, blocks));
    let x: Vec<f32> = (0..rows * n_in).map(|_| rng.activation()).collect();
    let x = bench.holding(&bytes(&x));
    let pieces = B::Kernels::product_pieces(n_in, n_out);
    let values = rows * n_out;
    let parts = bench.holding(&vec![0u8; 4 * (pieces * values) as usize]);
    let y = bench.holding(&vec![0u8; 4 * values as usize]);
    for path in [PrefillPath::F16, PrefillPath::F16Flush] {
        if !kernels.has_prefill_path(TY, path) {
            continue;
        }
        let act = B::Kernels::prefill_activation_bytes(path, n_in, rows);
        let act = bench.holding(&vec![0u8; act as usize]);
        let (xs, a, p) = (x.ptr(), act.ptr(), parts.ptr());
        unsafe { kernels.prepare_prefill_activations(stream, path, xs, a, n_in, rows).unwrap() };
        let product = |factor: f32| {
            let w = WeightPtr { at: at.ptr(), factor };
            let made = unsafe {
                kernels.matmul_parts(stream, TY, path, w, a, p, n_in, n_out, rows).unwrap()
            };
            assert_eq!(made, pieces, "{path:?}");
            if made == 1 {
                return bench.floats(&parts, values as usize);
            }
            unsafe { kernels.sum_pieces(stream, p, y.ptr(), values, made).unwrap() };
            bench.floats(&y, values as usize)
        };
        let (plain, factor) = (product(1.0), 2f32.powi(-12));
        assert!(plain.iter().any(|v| *v != 0.0), "{path:?}");
        let want: Vec<u32> = plain.iter().map(|v| (v * factor).to_bits()).collect();
        let with: Vec<u32> = product(factor).iter().map(|v| v.to_bits()).collect();
        assert!(with == want, "{path:?}: a piece without the factor");
    }
}

/// The largest weights an NVFP4 matrix can hold without its factor, times activations of one
/// size and sign: 64 products of them are beyond an f16 sum.
fn the_largest_weights_overflow_no_sum<B: Gpu>(device: B::Device) {
    let bench = Bench::<B>::new(device);
    let (n_in, n_out, rows) = (1024usize, 130usize, 70usize);
    // The largest scale and the level 6 everywhere: 2688.
    let block: Vec<u8> = [[0x7e; 4].as_slice(), &[0x77; 32]].concat();
    let w = block.repeat(n_out * n_in / 64);
    let factor = 1.0 / 2688.0;
    for (what, y) in bench.products(&w, &vec![0.75; rows * n_in], n_in as u32, factor) {
        for v in y {
            assert!((v - 768.0).abs() < 768.0 * 0.01, "{what}: {v} for 768");
        }
    }
}

/// A factor for a type whose kernels apply none is refused, not dropped.
fn a_factor_of_another_type_is_refused<B: Gpu>(device: B::Device) {
    let bench = Bench::<B>::new(device);
    let zeros = bench.holding(&vec![0u8; 1 << 16]);
    let w = WeightPtr { at: zeros.ptr(), factor: 0.5 };
    let (stream, at) = (&bench.stream, zeros.ptr());
    for ty in [GgmlType::Q8_0, GgmlType::MXFP4] {
        let decode =
            unsafe { bench.kernels.matvec(stream, ty, w, at.offset(1 << 14), at, 256, 16, 1) };
        assert!(decode.is_err(), "{ty}");
        let path = PrefillPath::F16;
        if bench.kernels.has_prefill_path(ty, path) {
            let act = at.offset(1 << 14);
            let tiles = unsafe { bench.kernels.matmul(stream, ty, path, w, act, at, 256, 16, 9) };
            assert!(tiles.is_err(), "{ty}");
        }
    }
}

fn all<B: Gpu>(device: impl Fn() -> B::Device) {
    a_factor_multiplies_the_outputs::<B>(device());
    a_product_in_pieces_has_the_factor_in_each::<B>(device());
    the_largest_weights_overflow_no_sum::<B>(device());
    a_factor_of_another_type_is_refused::<B>(device());
}

#[test]
fn every_product_applies_the_factor_of_its_matrix_on_cuda() {
    if std::env::var_os("ARES_TEST_CUDA").is_none() {
        eprintln!("skipped: set ARES_TEST_CUDA=1 to run the tests that open GPUs");
        return;
    }
    all::<Cuda>(|| ares_cuda::Device::open(0, ares_cuda::Wait::Block).unwrap());
}

#[test]
fn every_product_applies_the_factor_of_its_matrix_on_vulkan() {
    if std::env::var_os("ARES_TEST_VULKAN").is_none() {
        eprintln!("skipped: set ARES_TEST_VULKAN=1 to run the tests that open GPUs");
        return;
    }
    let ordinals = ares_vulkan::test_devices().expect("the Vulkan loader");
    let Some(&ordinal) = ordinals.first() else {
        eprintln!("skipped on Vulkan: the switches leave no device (the reasons are above)");
        return;
    };
    all::<Vulkan>(|| ares_vulkan::Device::open(ordinal).unwrap());
}
