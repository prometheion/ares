//! Mistral 5 Nano's `pixtral` tower (`ares_model::nemochonk::vision::DeviceTower`) against the
//! exact CPU reference, on CUDA and on Vulkan, in both homes of the weights.
//!
//! - `ARES_TEST_CUDA=1` runs the CUDA tower on every card, `ARES_TEST_VULKAN=1` the Vulkan tower
//!   on the devices `ARES_TEST_DEVICES` names (`0` unless set);
//! - `ARES_TEST_MISTRAL5_MMPROJ`: the real projector (`mmproj-BF16.gguf`), whose test runs an
//!   image of 280 x 224 pixels (20 x 16 patches, 80 cells and 7 break rows); without it only the
//!   made-up projector runs.
//!
//! The tolerance is measured per image as for the other towers (`tests/qwen3vl_device.rs`): the
//! distance between the reference with the device's roundings (`Arithmetic::HalfOperands`) and
//! without says how far f16 operands carry this image; the device may be [`ROUNDING_NOISE`]
//! times that far from the exact rows, plus [`FLOOR`].
//!
//! With `--nocapture` it prints the time of each image's passes: the first on a tower, which
//! also prepares what the kernels need on their first use, and a second in each home.

use std::time::Instant;

use ares_gguf::Gguf;
use ares_gpu::{Cuda, DeviceBuffer as _, Gpu, Stream as _, Vulkan};
use ares_model::nemochonk::vision::synthetic::{Shape, Synthetic};
use ares_model::nemochonk::vision::{Arithmetic, Config, DeviceTower, Reference, Stage, Weights};
use ares_model::qwen3vl::{Home, Layout};
use common::gpu::{gpus, vulkan_list};
use common::helpers::env_path;

mod common;

/// How many times the f16 operands' own distance the device may be from the exact rows.
const ROUNDING_NOISE: f64 = 3.0;
/// And this much besides.
const FLOOR: f64 = 1e-3;

/// The relative root of the summed squared differences, and the largest difference.
fn distance(a: &[f32], b: &[f32]) -> (f64, f64) {
    assert_eq!(a.len(), b.len());
    let (mut d, mut n, mut worst) = (0.0f64, 0.0f64, 0.0f64);
    for (x, y) in a.iter().zip(b) {
        let diff = f64::from(*x) - f64::from(*y);
        d += diff * diff;
        n += f64::from(*y).powi(2);
        worst = worst.max(diff.abs());
    }
    ((d / n).sqrt(), worst)
}

/// Normalised pixels with gradients, edges and noise, every patch different.
fn scene(config: &Config, width: usize, height: usize, seed: u32) -> Vec<f32> {
    let mut out = Vec::with_capacity(width * height * 3);
    let mut state = seed.wrapping_mul(2_654_435_761) | 1;
    for y in 0..height {
        for x in 0..width {
            let (u, v) = (x as f32 / width as f32, y as f32 / height as f32);
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            let noise = (state >> 8) as f32 / (1 << 24) as f32 - 0.5;
            let disc = ((u - 0.35).powi(2) + (v - 0.6).powi(2)).sqrt() < 0.18;
            let rgb = [
                if disc { 0.9 } else { (6.0 * u + seed as f32).sin() * 0.6 } + 0.1 * noise,
                (5.0 * v + 2.0 * u).cos() * 0.6 + 0.1 * noise,
                ((7.0 * u * v).sin() - 0.2).clamp(-1.0, 1.0) + 0.1 * noise,
            ];
            for channel in 0..3 {
                out.push((rgb[channel] - config.mean[channel]) / config.std[channel]);
            }
        }
    }
    out
}

/// An image of the tests.
struct Case {
    name: String,
    width: usize,
    height: usize,
    pixels: Vec<f32>,
    exact: Vec<f32>,
    /// How far the f16 operands carry it from the exact rows.
    between: f64,
    /// The residual after the stem and after the first two blocks, exact.
    residuals: Vec<Vec<f32>>,
}

impl Case {
    fn new(config: &Config, weights: &Weights<'_>, width: usize, height: usize, seed: u32) -> Self {
        let pixels = scene(config, width, height, seed);
        let started = Instant::now();
        let mut residuals = Vec::new();
        let exact = Reference::new(config, weights)
            .encode_traced(&pixels, width, height, &mut |stage, values| {
                if matches!(stage, Stage::PreNorm | Stage::Block(0) | Stage::Block(1)) {
                    residuals.push(values.to_vec());
                }
            })
            .unwrap();
        let half = Reference::new(config, weights)
            .with_arithmetic(Arithmetic::HalfOperands)
            .encode(&pixels, width, height)
            .unwrap();
        let between = distance(&half.data, &exact.data).0;
        let name = format!("scene-{width}x{height}");
        eprintln!(
            "{name}: the reference in {:.1} s, f16 operands carry it {between:.2e}",
            started.elapsed().as_secs_f64()
        );
        Self { name, width, height, pixels, exact: exact.data, between, residuals }
    }

    fn cells(&self, config: &Config) -> (usize, usize) {
        (self.width / config.align(), self.height / config.align())
    }

    fn n_rows(&self, config: &Config) -> usize {
        let (nx, ny) = self.cells(config);
        nx * ny + ny - 1
    }
}

/// Runs every case on the tower of backend `B` on a device in both homes: the homes give the
/// same rows bit for bit, the rows are within the case's tolerance of the exact reference, the
/// residual after the stem and the first blocks is close to the reference's, and the pass run
/// in ranges of units gives the rows of the whole pass. Returns the rows of every case.
fn check<B: Gpu>(
    what: &str,
    device: &B::Device,
    kernels: &B::Kernels,
    config: &Config,
    weights: &Weights<'_>,
    cases: &[Case],
) -> Vec<Vec<f32>> {
    let stream = B::Stream::new(device).unwrap();
    let load = |home| {
        let layout = Layout::of::<B>();
        DeviceTower::<B>::load(device, kernels, config, weights, home, layout)
            .unwrap_or_else(|error| panic!("{what}: the image tower does not load: {error}"))
    };
    let (mut vram, mut ram) = (load(Home::Vram), load(Home::Ram));
    let (max_cells, max_rows) = cases
        .iter()
        .map(|case| {
            let (nx, ny) = case.cells(config);
            (nx * ny, case.n_rows(config))
        })
        .fold((0usize, 0usize), |(cells, rows), (c, r)| (cells.max(c), rows.max(r)));
    let scratch = vram.scratch(max_cells as u32, max_rows as u32).unwrap();
    let mut out = Vec::new();
    for case in cases {
        // The first pass of a tower also prepares what its kernels need on first use; the
        // second of the same image is what a served image takes, in either home.
        let timed = |tower: &mut DeviceTower<B>| {
            let started = Instant::now();
            let rows =
                tower.encode(&stream, &scratch, &case.pixels, case.width, case.height).unwrap();
            (rows, started.elapsed().as_secs_f64() * 1000.0)
        };
        let (resident, first_ms) = timed(&mut vram);
        let (again, vram_ms) = timed(&mut vram);
        let (streamed, ram_ms) = timed(&mut ram);
        eprintln!(
            "{what} {}: {} rows, the first pass {first_ms:.0} ms, again {vram_ms:.0} ms with the \
             weights in VRAM, {ram_ms:.0} ms with them in RAM",
            case.name,
            case.n_rows(config)
        );
        assert!(
            again.data.iter().zip(&resident.data).all(|(a, b)| a.to_bits() == b.to_bits()),
            "{what} {}: a second pass differs",
            case.name
        );
        let (nx, ny) = case.cells(config);
        assert_eq!(
            (resident.nx, resident.ny, resident.width, resident.n_rows()),
            (nx, ny, config.n_out, case.n_rows(config))
        );
        assert!(resident.data.iter().all(|v| v.is_finite()), "{what} {}: not finite", case.name);
        let differing =
            resident.data.iter().zip(&streamed.data).filter(|(a, b)| a.to_bits() != b.to_bits());
        assert_eq!(differing.count(), 0, "{what} {}: the homes differ", case.name);
        let (rel, max) = distance(&resident.data, &case.exact);
        let allowed = ROUNDING_NOISE * case.between + FLOOR;
        eprintln!(
            "{what} {}: rel {rel:.2e} max {max:.2e} from the exact reference (allowed \
             {allowed:.2e})",
            case.name
        );
        assert!(rel < allowed, "{what} {}: rel {rel:.2e} of {allowed:.2e}", case.name);
        for (blocks, reference) in case.residuals.iter().enumerate() {
            let ours = vram
                .residual_after(&stream, &scratch, &case.pixels, case.width, case.height, blocks)
                .unwrap();
            let (rel, max) = distance(&ours, reference);
            eprintln!("{what} {}: after {blocks} blocks rel {rel:.2e} max {max:.2e}", case.name);
            assert!(rel < FLOOR, "{what} {}: after {blocks} blocks rel {rel:.2e}", case.name);
        }
        // The pass in ranges of units, one after the other on the stream, in the RAM home.
        let (inputs, order) = ram.inputs(&case.pixels, case.width, case.height).unwrap();
        scratch.write_inputs(&inputs).unwrap();
        let bytes = (resident.data.len() * 4) as u64;
        let rows = B::DeviceBuffer::new(device, bytes).unwrap();
        let units = ram.plan().units().len();
        let grid = (order.pw as u32, order.ph as u32);
        for range in [0..1, 1..3, 3..units - 2, units - 2..units] {
            // SAFETY: `rows` holds the rows and outlives the pass, waited for below.
            unsafe { ram.enqueue_range(&stream, &scratch, grid, rows.ptr(), range).unwrap() };
        }
        stream.synchronize().unwrap();
        let mut read = vec![0u8; bytes as usize];
        rows.read(0, &mut read).unwrap();
        let ranged: Vec<f32> =
            read.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect();
        assert!(
            ranged.iter().zip(&resident.data).all(|(a, b)| a.to_bits() == b.to_bits()),
            "{what} {}: the pass in ranges differs",
            case.name
        );
        out.push(resident.data);
    }
    out
}

/// Every case on every CUDA card and every Vulkan device that runs; where both run on the same
/// card their rows are within twice the tolerance of each other.
fn on_every_device(config: &Config, weights: &Weights<'_>, cases: &[Case]) {
    let mut cuda_rows = Vec::new();
    if let Some(devices) = gpus() {
        for device in devices {
            let kernels = ares_cuda::Kernels::load(device).unwrap();
            let what = format!("{} (CUDA)", device.info().name);
            let rows = check::<Cuda>(&what, device, &kernels, config, weights, cases);
            cuda_rows.push((device.info().uuid, rows));
        }
    }
    if let Some(devices) = vulkan_list() {
        for device in &devices {
            let kernels = ares_vulkan::Kernels::load(device).unwrap();
            let what = format!("{} (Vulkan)", device.info().name);
            let rows = check::<Vulkan>(&what, device, &kernels, config, weights, cases);
            let twin = cuda_rows.iter().find(|(uuid, _)| *uuid == device.info().uuid);
            for (i, case) in cases.iter().enumerate() {
                let Some((_, cuda)) = twin else { break };
                let (rel, _) = distance(&rows[i], &cuda[i]);
                let allowed = 2.0 * ROUNDING_NOISE * case.between + FLOOR;
                eprintln!(
                    "{what} {}: rel {rel:.2e} from CUDA's rows (allowed {allowed:.2e})",
                    case.name
                );
                assert!(rel < allowed, "{} against CUDA: rel {rel:.2e}", case.name);
            }
        }
    }
}

/// Made-up projectors of the devices' kernel sizes: heads of 128 values, width 256, feed-forward
/// 448, adapter 320, rows of 64 and patches of 14 pixels; every input width is a multiple of 64
/// and the output a multiple of 4. One has the real file's norms, the other `v.post_ln` in the
/// place of `v.pre_ln`. The largest image has 2400 patches, which a block takes in two groups.
#[test]
fn the_synthetic_tower_matches_the_reference_on_every_device() {
    if std::env::var_os("ARES_TEST_CUDA").is_none()
        && std::env::var_os("ARES_TEST_VULKAN").is_none()
    {
        eprintln!("skipped: set ARES_TEST_CUDA=1 and/or ARES_TEST_VULKAN=1");
        return;
    }
    let shape = Shape {
        patch: 14,
        merge: 2,
        n_embd: 256,
        n_ff: 448,
        n_head: 2,
        n_adapter: 320,
        n_out: 64,
        n_layer: 2,
        image_size: 840,
        longest_edge: 840,
        // Large enough beside the mean of the squares that a wrong one is seen in the rows.
        eps: 0.1,
        rope_base: 10000.0,
        mean: [0.48, 0.46, 0.41],
        std: [0.27, 0.26, 0.28],
        pre_ln: true,
        post_ln: false,
        seed: 9,
    };
    let sizes = [(28, 28, 1), (56, 28, 2), (252, 140, 3), (672, 700, 4)];
    let after = Shape { pre_ln: false, post_ln: true, seed: 10, ..shape.clone() };
    for (shape, sizes) in [(shape, &sizes[..]), (after, &sizes[1..2])] {
        let dir = common::TempDir::new("nano-device");
        let gguf = Gguf::open(dir.file("mmproj.gguf", &Synthetic::new(shape).bytes())).unwrap();
        let config = Config::from_gguf(&gguf).unwrap();
        let weights = Weights::load(&gguf, &config).unwrap();
        let cases: Vec<Case> =
            sizes.iter().map(|&(w, h, seed)| Case::new(&config, &weights, w, h, seed)).collect();
        on_every_device(&config, &weights, &cases);
    }
}

/// The real projector on an image of 280 x 224 pixels (20 x 16 patches).
#[test]
fn the_real_tower_matches_the_reference_on_every_device() {
    let Some(path) = env_path("ARES_TEST_MISTRAL5_MMPROJ") else {
        eprintln!("skipped: set ARES_TEST_MISTRAL5_MMPROJ");
        return;
    };
    if std::env::var_os("ARES_TEST_CUDA").is_none()
        && std::env::var_os("ARES_TEST_VULKAN").is_none()
    {
        eprintln!("skipped: set ARES_TEST_CUDA=1 and/or ARES_TEST_VULKAN=1");
        return;
    }
    let gguf = Gguf::open(&path).unwrap();
    let config = Config::from_gguf(&gguf).unwrap();
    let weights = Weights::load(&gguf, &config).unwrap();
    let cases = [Case::new(&config, &weights, 280, 224, 7)];
    on_every_device(&config, &weights, &cases);
}
