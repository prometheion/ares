//! The image tower on a device (`ares_model::qwen3vl::DeviceTower`) against the
//! exact CPU reference, for both projector files, in both homes of the weights.
//! These tests need files that are not in the repository and say so when they
//! skip:
//!
//! - `ARES_TEST_QWEN3VL_27B`, `ARES_TEST_QWEN3VL_FLASH`: the two projectors;
//! - `ARES_TEST_QWEN3VL_REF`: the reference dumps of llama.cpp, of which the
//!   eleven square patterns are read (`pixels/<pattern>-<side>.f32`);
//! - `ARES_TEST_QWEN3VL_PILLOW`: own images as bytes (`manifest.txt`,
//!   `<name>.src.rgb`), wide, tall and up to 4060 rows, which are resized and
//!   normalised with `qwen3vl::image` here;
//! - `ARES_TEST_QWEN3VL_ROWS`: a directory where the reference's rows of every
//!   case are kept (`<27b|flash>/<case>.<exact|half>.f32`), computed when
//!   missing (the reference took 21 to 36 minutes on 12 threads, under other
//!   load, for an image of 4060 rows); delete it when the reference changes.
//!   The Vulkan tests keep the CUDA tower's rows of their own images there as well
//!   (`<case>.cuda.f32`), written by a run that has the CUDA tower of the card
//!   (`ARES_TEST_CUDA=1`) and read by a run that has not: a machine without CUDA (an AMD or
//!   an Intel card) holds its Vulkan rows to them too, if the directory is copied there.
//!   Delete them when the CUDA tower changes;
//! - `ARES_TEST_QWEN3VL_MAX_ROWS`: the largest image to run, in rows, 1024
//!   unless set (4096 for all, which adds the Vulkan tests' image of 2048 x 2048 pixels:
//!   16384 patches, eight launches of the attention);
//! - `ARES_TEST_QWEN3VL_THREADS`: threads of the reference, all unless set;
//! - `ARES_TEST_CUDA=1` for the tests that open a device, and
//!   `ARES_TEST_QWEN3VL_DEVICES` (`0,1`) for the devices they run on, all unless
//!   set.
//!
//! The tolerance is measured per image, as the reference's own tests measure
//! theirs: how far the roundings of the device's products carry this image is
//! the distance between the reference with them (`Arithmetic::HalfOperands`)
//! and without (`Arithmetic::Exact`); the device may be a few times that far
//! from the exact rows.

use std::time::Instant;

use ares_cuda::{Device, Kernels, Stream};
use ares_gguf::Gguf;
use ares_gpu::{Cuda, Gpu, Vulkan};
use ares_model::qwen3vl::{
    Arithmetic, Config, DeviceTower, Home, Layout, Limits, Reference, Stage, Weights, normalize,
    resize_bicubic, target_size,
};
use common::gpu::{gpus, vulkan_list};
use common::helpers::{env_path, read_f32};

mod common;

/// The tower on a CUDA device.
fn cuda_tower(
    device: &Device,
    kernels: &Kernels,
    config: &Config,
    weights: &Weights<'_>,
    home: Home,
) -> DeviceTower<Cuda> {
    DeviceTower::load(device, kernels, config, weights, home, Layout::of::<Cuda>()).unwrap()
}

/// One image of the tests: normalised pixels whose sides are multiples of 32.
struct Case {
    name: String,
    width: usize,
    height: usize,
    pixels: Vec<f32>,
}

impl Case {
    fn rows(&self) -> usize {
        (self.width / 32) * (self.height / 32)
    }
}

/// The largest image to run, in rows.
fn max_rows() -> usize {
    std::env::var("ARES_TEST_QWEN3VL_MAX_ROWS").map_or(1024, |s| s.parse().unwrap())
}

/// The eleven square patterns of llama.cpp's debug program and the own images
/// of the Pillow directory, smallest first, up to [`max_rows`].
fn cases(config: &Config) -> Option<Vec<Case>> {
    let (Some(reference), Some(pillow)) =
        (env_path("ARES_TEST_QWEN3VL_REF"), env_path("ARES_TEST_QWEN3VL_PILLOW"))
    else {
        return None;
    };
    let mut cases = Vec::new();
    for entry in std::fs::read_dir(reference.join("pixels")).unwrap() {
        let name = entry.unwrap().file_name().into_string().unwrap();
        let Some(stem) = name.strip_suffix(".f32") else { continue };
        let side: usize = stem.rsplit_once('-').unwrap().1.parse().unwrap();
        let pixels = read_f32(&reference.join("pixels").join(&name));
        assert_eq!(pixels.len(), side * side * 3, "{name}");
        cases.push(Case { name: stem.to_owned(), width: side, height: side, pixels });
    }
    let manifest = std::fs::read_to_string(pillow.join("manifest.txt")).unwrap();
    for line in manifest.lines().filter(|l| !l.trim().is_empty()) {
        let fields: Vec<&str> = line.split_whitespace().collect();
        let (width, height): (usize, usize) =
            (fields[1].parse().unwrap(), fields[2].parse().unwrap());
        let source = std::fs::read(pillow.join(format!("{}.src.rgb", fields[0]))).unwrap();
        let (w, h) = target_size(config, Limits::default(), width, height).unwrap();
        let pixels = normalize(config, &resize_bicubic(&source, width, height, w, h));
        cases.push(Case { name: fields[0].to_owned(), width: w, height: h, pixels });
    }
    cases.retain(|case| case.rows() <= max_rows());
    cases.sort_by_key(|case| (case.rows(), case.name.clone()));
    assert!(!cases.is_empty());
    Some(cases)
}

/// A projector file, its tag in the directory of rows, and the width of its rows.
struct Projector {
    tag: &'static str,
    gguf: Gguf,
}

impl Projector {
    fn open(variable: &str, tag: &'static str) -> Option<Self> {
        Some(Self { tag, gguf: Gguf::open(env_path(variable)?).unwrap() })
    }
}

/// The reference's rows of a case in `arithmetic`, from the directory of rows or
/// computed and stored there.
fn reference_rows(
    projector: &Projector,
    config: &Config,
    weights: &Weights<'_>,
    case: &Case,
    arithmetic: Arithmetic,
) -> Vec<f32> {
    let dir =
        env_path("ARES_TEST_QWEN3VL_ROWS").expect("ARES_TEST_QWEN3VL_ROWS").join(projector.tag);
    let kind = match arithmetic {
        Arithmetic::Exact => "exact",
        Arithmetic::HalfOperands => "half",
        Arithmetic::ForkCpu => "fork",
    };
    let path = dir.join(format!("{}.{kind}.f32", case.name));
    let values = case.rows() * config.n_out;
    if path.exists() {
        let rows = read_f32(&path);
        assert_eq!(rows.len(), values, "{}: a file of rows of another size", path.display());
        return rows;
    }
    let threads = std::env::var("ARES_TEST_QWEN3VL_THREADS")
        .map_or(std::thread::available_parallelism().map_or(1, usize::from), |s| {
            s.parse().unwrap()
        });
    let started = Instant::now();
    let rows = Reference::new(config, weights)
        .with_threads(threads)
        .with_arithmetic(arithmetic)
        .encode(&case.pixels, case.width, case.height)
        .unwrap();
    eprintln!(
        "{} {}: {} rows of the reference ({kind}) in {:.1} s",
        projector.tag,
        case.name,
        case.rows(),
        started.elapsed().as_secs_f64()
    );
    assert!(rows.data.iter().all(|v| v.is_finite()), "{}: not finite", case.name);
    std::fs::create_dir_all(&dir).unwrap();
    let bytes: Vec<u8> = rows.data.iter().flat_map(|v| v.to_le_bytes()).collect();
    let partial = path.with_extension("partial");
    std::fs::write(&partial, bytes).unwrap();
    std::fs::rename(&partial, &path).unwrap();
    rows.data
}

/// The root of the summed squared difference over that of `b`'s squares, and
/// the largest difference.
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

/// The reference's rows of every case in both arithmetics, computed into
/// `ARES_TEST_QWEN3VL_ROWS` where they are missing: the exact ones of both
/// projectors first. Needs no device; the device tests compute what they miss
/// themselves.
#[test]
fn the_reference_rows_of_the_device_tests() {
    let projectors: Vec<Projector> = [
        Projector::open("ARES_TEST_QWEN3VL_27B", "27b"),
        Projector::open("ARES_TEST_QWEN3VL_FLASH", "flash"),
    ]
    .into_iter()
    .flatten()
    .collect();
    if projectors.is_empty() || env_path("ARES_TEST_QWEN3VL_ROWS").is_none() {
        return;
    }
    for arithmetic in [Arithmetic::Exact, Arithmetic::HalfOperands] {
        for projector in &projectors {
            let config = Config::from_gguf(&projector.gguf).unwrap();
            let weights = Weights::load(&projector.gguf, &config).unwrap();
            let Some(cases) = cases(&config) else { return };
            for case in &cases {
                reference_rows(projector, &config, &weights, case, arithmetic);
            }
        }
    }
    for projector in &projectors {
        let config = Config::from_gguf(&projector.gguf).unwrap();
        let weights = Weights::load(&projector.gguf, &config).unwrap();
        for case in &cases(&config).unwrap() {
            let exact = reference_rows(projector, &config, &weights, case, Arithmetic::Exact);
            let half = reference_rows(projector, &config, &weights, case, Arithmetic::HalfOperands);
            let (rel, max) = distance(&half, &exact);
            eprintln!(
                "{} {}: {} rows, the reference with f16 operands against the exact one: rel \
                 {rel:.2e} max {max:.2e}",
                projector.tag,
                case.name,
                case.rows()
            );
        }
    }
}

/// The residual after the first and the second block on the device against the
/// exact reference's, on a few small images of the 27B's projector: up to there
/// the roundings of f16 operands have not been carried far, so the device must be
/// close to the reference value by value, not only as a whole. Then every
/// device, both homes.
#[test]
fn the_first_blocks_on_the_device_match_the_reference() {
    let (Some(devices), Some(projector)) =
        (gpus(), Projector::open("ARES_TEST_QWEN3VL_27B", "27b"))
    else {
        return;
    };
    let config = Config::from_gguf(&projector.gguf).unwrap();
    let weights = Weights::load(&projector.gguf, &config).unwrap();
    let Some(cases) = cases(&config) else { return };
    let chosen: Vec<&Case> = cases
        .iter()
        .filter(|c| {
            ["gray-64", "gradient-32x256", "rainbow-224", "text-large-768x256"]
                .contains(&c.name.as_str())
        })
        .collect();
    assert!(!chosen.is_empty());
    for case in chosen {
        let mut taps: Vec<Vec<f32>> = Vec::new();
        Reference::new(&config, &weights)
            .encode_traced(&case.pixels, case.width, case.height, &mut |stage, values| {
                if matches!(stage, Stage::Positions | Stage::Block(0) | Stage::Block(1)) {
                    taps.push(values.to_vec());
                }
            })
            .unwrap();
        for device in picked(devices) {
            let kernels = Kernels::load(device).unwrap();
            let stream = Stream::new(device, 0).unwrap();
            for home in [Home::Vram, Home::Ram] {
                let mut tower = cuda_tower(device, &kernels, &config, &weights, home);
                let scratch = tower.scratch(case.rows() as u32).unwrap();
                for (blocks, reference) in taps.iter().enumerate() {
                    let ours = tower
                        .residual_after(
                            &stream,
                            &scratch,
                            &case.pixels,
                            case.width,
                            case.height,
                            blocks,
                        )
                        .unwrap();
                    let (rel, max) = distance(&ours, reference);
                    eprintln!(
                        "{} on {} ({home:?}): after {blocks} blocks rel {rel:.2e} max {max:.2e}",
                        case.name,
                        device.info().name
                    );
                    assert!(ours.iter().all(|v| v.is_finite()));
                    assert!(rel < 2e-3, "{}: after {blocks} blocks rel {rel:.2e}", case.name);
                }
            }
        }
    }
}

/// How many times the distance that the f16 operands of the products carry an
/// image (the reference with them against the exact one) the device may be from
/// the exact rows: it makes those roundings, in another order.
const ROUNDING_NOISE: f64 = 3.0;
/// And this much besides, for images on which the roundings change little.
const FLOOR: f64 = 1e-3;

/// The devices to run on: `ARES_TEST_QWEN3VL_DEVICES` (`0,1`), all unless set.
fn picked(devices: &[Device]) -> Vec<&Device> {
    match std::env::var("ARES_TEST_QWEN3VL_DEVICES") {
        Ok(list) => list.split(',').map(|i| &devices[i.trim().parse::<usize>().unwrap()]).collect(),
        Err(_) => devices.iter().collect(),
    }
}

/// Every case on every device in both homes: the two homes give the same rows
/// bit for bit, and those are within the image's own tolerance of the exact
/// reference.
fn against_the_reference(variable: &str, tag: &'static str, n_out: usize) {
    let (Some(devices), Some(projector)) = (gpus(), Projector::open(variable, tag)) else {
        return;
    };
    let config = Config::from_gguf(&projector.gguf).unwrap();
    assert_eq!(config.n_out, n_out);
    let weights = Weights::load(&projector.gguf, &config).unwrap();
    let Some(cases) = cases(&config) else { return };
    if env_path("ARES_TEST_QWEN3VL_ROWS").is_none() {
        return;
    }
    let references: Vec<(Vec<f32>, f64)> = cases
        .iter()
        .map(|case| {
            let exact = reference_rows(&projector, &config, &weights, case, Arithmetic::Exact);
            let half =
                reference_rows(&projector, &config, &weights, case, Arithmetic::HalfOperands);
            let between = distance(&half, &exact).0;
            (exact, between)
        })
        .collect();
    let largest = cases.iter().map(Case::rows).max().unwrap() as u32;
    for device in picked(devices) {
        let kernels = Kernels::load(device).unwrap();
        let stream = Stream::new(device, 0).unwrap();
        let mut vram = cuda_tower(device, &kernels, &config, &weights, Home::Vram);
        let mut ram = cuda_tower(device, &kernels, &config, &weights, Home::Ram);
        let scratch = vram.scratch(largest).unwrap();
        let mut worst = (0.0f64, String::new());
        for (case, (exact, between)) in cases.iter().zip(&references) {
            let started = Instant::now();
            let resident =
                vram.encode(&stream, &scratch, &case.pixels, case.width, case.height).unwrap();
            let seconds = started.elapsed().as_secs_f64();
            let streamed =
                ram.encode(&stream, &scratch, &case.pixels, case.width, case.height).unwrap();
            assert_eq!(
                (resident.nx * resident.ny, resident.width),
                (case.rows(), n_out),
                "{}",
                case.name
            );
            assert!(resident.data.iter().all(|v| v.is_finite()), "{}: not finite", case.name);
            let differing = resident
                .data
                .iter()
                .zip(&streamed.data)
                .filter(|(a, b)| a.to_bits() != b.to_bits());
            assert_eq!(differing.count(), 0, "{}: the homes differ", case.name);
            let (rel, max) = distance(&resident.data, exact);
            let allowed = ROUNDING_NOISE * between + FLOOR;
            eprintln!(
                "{tag} {} on {}: {} rows, rel {rel:.2e} max {max:.2e} from the exact reference \
                 (f16 operands carry it {between:.2e}, allowed {allowed:.2e}), {:.0} ms",
                case.name,
                device.info().name,
                case.rows(),
                seconds * 1000.0
            );
            if rel / allowed > worst.0 {
                worst = (rel / allowed, case.name.clone());
            }
            assert!(rel < allowed, "{tag} {}: rel {rel:.2e} of {allowed:.2e}", case.name);
        }
        eprintln!(
            "{tag} on {}: the closest to its tolerance is {} at {:.0} % of it",
            device.info().name,
            worst.1,
            100.0 * worst.0
        );
    }
}

#[test]
fn the_27b_tower_on_the_device_gives_the_reference_rows() {
    against_the_reference("ARES_TEST_QWEN3VL_27B", "27b", 5120);
}

#[test]
fn the_flash_next_tower_on_the_device_gives_the_reference_rows() {
    against_the_reference("ARES_TEST_QWEN3VL_FLASH", "flash", 2560);
}

/// The tower as the runtime drives it ([`ares_model::qwen3vl::TowerAt`]): an
/// image's pass in ranges of units, one job after the other as the conductor
/// plans them, gives the rows of a whole pass ([`DeviceTower::encode`]) bit
/// for bit, in both homes; a second image after a pass that was left half done
/// starts afresh.
fn pass_in_ranges<B: Gpu>(device: &B::Device, kernels: &B::Kernels, stream: &B::Stream) {
    use std::sync::Arc;

    use ares_model::qwen3vl::Projector;
    use ares_runtime::TowerJob;

    let Some(path) = env_path("ARES_TEST_QWEN3VL_27B") else { return };
    let limits = Limits { min_rows: 8, max_rows: 300 };
    // An image of 640 x 480 pixels with no symmetry: 20 x 15 rows.
    let rgb: Vec<u8> =
        (0..640 * 480 * 3).map(|i: u32| (i.wrapping_mul(2_654_435_761) >> 13) as u8).collect();
    for home in [Home::Ram, Home::Vram] {
        let layout = Layout::of::<B>();
        let projector = Projector::open(Gguf::open(&path).unwrap(), limits, home, layout).unwrap();
        let image = Arc::new(projector.prepare(&rgb, 640, 480).unwrap());
        assert_eq!((image.nx, image.ny), (20, 15));
        // The whole pass.
        let config = projector.config().clone();
        let weights_file = Gguf::open(&path).unwrap();
        let weights = Weights::load(&weights_file, &config).unwrap();
        let mut whole =
            DeviceTower::<B>::load(device, kernels, &config, &weights, home, layout).unwrap();
        let scratch = whole.scratch(300).unwrap();
        let ares_runtime::Pixels::Bytes(bytes) = &image.pixels else { panic!("resized bytes") };
        let pixels = normalize(&config, bytes);
        let expected = whole.encode(stream, &scratch, &pixels, 640, 480).unwrap().data;
        drop((whole, scratch));
        // In ranges, after half of another image's pass.
        let mut tower = projector.load::<B>(device, kernels).unwrap();
        let units = projector.units();
        let other = Arc::new(projector.prepare(&rgb[..320 * 240 * 3], 320, 240).unwrap());
        let mut half = TowerJob { image: other, units: 0..units / 2, rows: Vec::new(), ms: 0.0 };
        tower.run(stream, &mut half).unwrap();
        let mut rows = Vec::new();
        let mut from = 0;
        for size in [1, 3, 7, units] {
            let to = (from + size).min(units);
            let mut job = TowerJob { image: image.clone(), units: from..to, rows, ms: 0.0 };
            tower.run(stream, &mut job).unwrap();
            rows = job.rows;
            from = to;
            if from == units {
                break;
            }
        }
        assert_eq!(rows.len(), expected.len());
        let same = rows.iter().zip(&expected).all(|(a, b)| a.to_bits() == b.to_bits());
        assert!(
            same,
            "{}, {home:?}: the rows of a pass in ranges differ from a whole pass",
            B::NAME
        );
    }
}

#[test]
fn a_pass_in_ranges_of_units_gives_the_rows_of_a_whole_pass() {
    let Some(gpus) = gpus() else { return };
    let device = &gpus[0];
    let kernels = Kernels::load(device).unwrap();
    let stream = Stream::new(device, 0).unwrap();
    pass_in_ranges::<Cuda>(device, &kernels, &stream);
}

#[test]
fn a_pass_in_ranges_of_units_gives_the_rows_of_a_whole_pass_on_vulkan() {
    let Some(devices) = vulkan_list() else { return };
    for device in &devices {
        let kernels = ares_vulkan::Kernels::load(device).unwrap();
        let stream = ares_vulkan::Stream::new(device).unwrap();
        pass_in_ranges::<Vulkan>(device, &kernels, &stream);
    }
}

// ===== the tower on Vulkan
//
// The same tower on `ares-vulkan`'s kernels (`ARES_TEST_VULKAN=1`, the devices of
// `ARES_TEST_DEVICES`), against the exact reference where the image is small enough for it,
// and against the CUDA tower on the same card (`ARES_TEST_CUDA=1`), on images of the tests'
// own making: `ARES_TEST_QWEN3VL_27B` (the 27B's projector), `ARES_TEST_QWEN4_35B_MMPROJ` (the
// 35B's) and `ARES_TEST_QWEN3VL_FLASH` name the projectors that are there.

/// The projectors the Vulkan tests run: those whose variable names a file.
fn projectors() -> Vec<Projector> {
    [
        ("ARES_TEST_QWEN3VL_27B", "27b"),
        ("ARES_TEST_QWEN4_35B_MMPROJ", "35b"),
        ("ARES_TEST_QWEN3VL_FLASH", "flash"),
    ]
    .into_iter()
    .filter_map(|(variable, tag)| Projector::open(variable, tag))
    .collect()
}

/// Normalised pixels of a scene with smooth gradients, hard edges and a little noise, which no
/// symmetry of the tower can hide a mistake in (every patch differs).
fn scene(width: usize, height: usize, seed: u32) -> Vec<f32> {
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
            let bar = (0.55..0.7).contains(&u) && v < 0.5;
            out.extend([
                if disc { 0.9 } else { (6.0 * u + seed as f32).sin() * 0.6 } + 0.1 * noise,
                if bar { -0.9 } else { (5.0 * v + 2.0 * u).cos() * 0.6 } + 0.1 * noise,
                (((7.0 * u * v).sin() - 0.2).clamp(-1.0, 1.0)) * if disc { -1.0 } else { 1.0 }
                    + 0.1 * noise,
            ]);
        }
    }
    out
}

/// The images of the Vulkan tests: two the exact reference can follow (12 and 48 rows), then the
/// sizes of the agent's screenshots (300 rows: two groups of patches are not reached; 1024
/// rows: two are) and, when [`max_rows`] allows (`ARES_TEST_QWEN3VL_MAX_ROWS=4096`), the largest
/// image the tower takes: 4096 rows, 16384 patches, eight launches of the attention.
fn synthetic_cases() -> Vec<(Case, bool)> {
    let case = |name: &str, width: usize, height: usize, seed: u32| Case {
        name: name.to_owned(),
        width,
        height,
        pixels: scene(width, height, seed),
    };
    let mut cases = vec![
        (case("scene-128x96", 128, 96, 1), true),
        (case("scene-256x192", 256, 192, 2), true),
        (case("scene-640x480", 640, 480, 3), false),
        (case("scene-1024x1024", 1024, 1024, 4), false),
    ];
    if max_rows() >= 4096 {
        cases.push((case("scene-2048x2048", 2048, 2048, 5), false));
    }
    cases
}

/// The reference's rows of a synthetic case: from the directory of rows when
/// `ARES_TEST_QWEN3VL_ROWS` names one, else computed.
fn reference_of(
    projector: &Projector,
    config: &Config,
    weights: &Weights<'_>,
    case: &Case,
    arithmetic: Arithmetic,
) -> Vec<f32> {
    if env_path("ARES_TEST_QWEN3VL_ROWS").is_some() {
        return reference_rows(projector, config, weights, case, arithmetic);
    }
    Reference::new(config, weights)
        .with_arithmetic(arithmetic)
        .encode(&case.pixels, case.width, case.height)
        .unwrap()
        .data
}

/// Where the CUDA tower's rows of a synthetic case are kept: beside the reference's, in
/// `ARES_TEST_QWEN3VL_ROWS`, where one is named.
fn cuda_rows_path(projector: &Projector, case: &Case) -> Option<std::path::PathBuf> {
    let dir = std::env::var_os("ARES_TEST_QWEN3VL_ROWS")?;
    Some(std::path::Path::new(&dir).join(projector.tag).join(format!("{}.cuda.f32", case.name)))
}

/// The CUDA device that is the same card as a Vulkan device, where CUDA tests run.
fn cuda_twin(device: &ares_vulkan::Device) -> Option<&'static Device> {
    gpus()?.iter().find(|c| c.info().uuid == device.info().uuid)
}

/// What the Vulkan tower is held to: against the exact reference as the CUDA tower is (the
/// distance the f16 operands carry the image, [`ROUNDING_NOISE`] times, and [`FLOOR`]), and
/// against the CUDA tower's rows (two implementations of the same roundings, in another
/// order: twice as far).
const AGAINST_CUDA: f64 = 2.0 * ROUNDING_NOISE;

/// Every image on every Vulkan device in both homes: the homes give the same rows bit for bit;
/// the rows are within the image's own tolerance of the exact reference where there is one, and
/// of the CUDA tower's on the same card.
#[test]
fn the_tower_on_vulkan_gives_the_reference_rows_and_cuda_s() {
    let Some(devices) = vulkan_list() else { return };
    for projector in projectors() {
        let tag = projector.tag;
        let config = Config::from_gguf(&projector.gguf).unwrap();
        let weights = Weights::load(&projector.gguf, &config).unwrap();
        let cases = synthetic_cases();
        let largest = cases.iter().map(|(c, _)| c.rows()).max().unwrap() as u32;
        // The reference where it is cheap, and the noise of the f16 operands in it.
        let references: Vec<Option<(Vec<f32>, f64)>> = cases
            .iter()
            .map(|(case, small)| {
                small.then(|| {
                    let exact =
                        reference_of(&projector, &config, &weights, case, Arithmetic::Exact);
                    let half =
                        reference_of(&projector, &config, &weights, case, Arithmetic::HalfOperands);
                    let between = distance(&half, &exact).0;
                    (exact, between)
                })
            })
            .collect();
        // The noise of the smaller images, which the larger ones are held to.
        let noise = references.iter().flatten().map(|(_, b)| *b).fold(0.0, f64::max);
        for device in &devices {
            let kernels = ares_vulkan::Kernels::load(device).unwrap();
            let stream = ares_vulkan::Stream::new(device).unwrap();
            let load = |home| {
                DeviceTower::<Vulkan>::load(
                    device,
                    &kernels,
                    &config,
                    &weights,
                    home,
                    Layout::of::<Vulkan>(),
                )
                .unwrap()
            };
            let (mut vram, mut ram) = (load(Home::Vram), load(Home::Ram));
            let scratch = vram.scratch(largest).unwrap();
            // The CUDA tower of the same card, where CUDA tests run.
            let cuda = cuda_twin(device).map(|d| {
                let kernels = Kernels::load(d).unwrap();
                let stream = Stream::new(d, 0).unwrap();
                let tower = cuda_tower(d, &kernels, &config, &weights, Home::Vram);
                let scratch = tower.scratch(largest).unwrap();
                (tower, scratch, stream, kernels)
            });
            let mut cuda = cuda;
            for ((case, _), reference) in cases.iter().zip(&references) {
                let started = Instant::now();
                let resident =
                    vram.encode(&stream, &scratch, &case.pixels, case.width, case.height).unwrap();
                let vram_ms = started.elapsed().as_secs_f64() * 1000.0;
                let started = Instant::now();
                let streamed =
                    ram.encode(&stream, &scratch, &case.pixels, case.width, case.height).unwrap();
                let ram_ms = started.elapsed().as_secs_f64() * 1000.0;
                assert_eq!(
                    (resident.nx * resident.ny, resident.width),
                    (case.rows(), config.n_out)
                );
                assert!(resident.data.iter().all(|v| v.is_finite()), "{}: not finite", case.name);
                let differing = resident
                    .data
                    .iter()
                    .zip(&streamed.data)
                    .filter(|(a, b)| a.to_bits() != b.to_bits())
                    .count();
                assert_eq!(differing, 0, "{tag} {}: the homes differ", case.name);
                let mut line = format!(
                    "{tag} {} on {} (Vulkan): {} rows, {vram_ms:.0} ms in VRAM, {ram_ms:.0} ms in RAM",
                    case.name,
                    device.info().name,
                    case.rows()
                );
                if let Some((exact, between)) = reference {
                    let (rel, max) = distance(&resident.data, exact);
                    let allowed = ROUNDING_NOISE * between + FLOOR;
                    line += &format!(
                        "; rel {rel:.2e} max {max:.2e} from the exact reference (f16 operands carry \
                         it {between:.2e}, allowed {allowed:.2e})"
                    );
                    assert!(rel < allowed, "{tag} {}: rel {rel:.2e} of {allowed:.2e}", case.name);
                }
                // The CUDA tower's rows: from the tower of the same card where CUDA tests run
                // (kept in the directory of rows, when one is named and the file is not
                // there), else the kept ones, which a run on a machine with CUDA left. A card
                // with neither (an AMD or an Intel one, off the machine the rows were made
                // on) is held to the reference of the small images and to nothing at the
                // large ones but finite rows and the two homes' agreement.
                let kept = cuda_rows_path(&projector, case);
                let (cuda_rows, cuda_ms) = if let Some((tower, scratch, stream, _)) = &mut cuda {
                    let started = Instant::now();
                    let rows = tower
                        .encode(stream, scratch, &case.pixels, case.width, case.height)
                        .unwrap();
                    let cuda_ms = started.elapsed().as_secs_f64() * 1000.0;
                    if let Some(path) = kept.as_ref().filter(|p| !p.exists()) {
                        let bytes: Vec<u8> =
                            rows.data.iter().flat_map(|v| v.to_le_bytes()).collect();
                        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
                        let partial = path.with_extension("partial");
                        std::fs::write(&partial, bytes).unwrap();
                        std::fs::rename(&partial, path).unwrap();
                    }
                    (Some(rows.data), Some(cuda_ms))
                } else if let Some(path) = kept.as_ref().filter(|p| p.exists()) {
                    let rows = read_f32(path);
                    assert_eq!(
                        rows.len(),
                        case.rows() * config.n_out,
                        "{}: a file of rows of another size",
                        path.display()
                    );
                    (Some(rows), None)
                } else {
                    (None, None)
                };
                if let Some(rows) = &cuda_rows {
                    let (rel, max) = distance(&resident.data, rows);
                    let allowed = AGAINST_CUDA
                        * reference.as_ref().map_or(noise, |(_, between)| *between)
                        + FLOOR;
                    line += &format!(
                        "; rel {rel:.2e} max {max:.2e} from CUDA's rows (allowed {allowed:.2e})"
                    );
                    if let Some(cuda_ms) = cuda_ms {
                        line += &format!(", CUDA {cuda_ms:.0} ms in VRAM");
                    }
                    assert!(
                        rel < allowed,
                        "{tag} {}: CUDA rel {rel:.2e} of {allowed:.2e}",
                        case.name
                    );
                } else if reference.is_none() {
                    line += "; no CUDA rows to hold it to";
                }
                eprintln!("{line}");
            }
        }
    }
}

/// The residual after the stem and the first two blocks on Vulkan against the exact reference's,
/// value by value, as the CUDA tower is held to (`the_first_blocks_on_the_device_match_the_reference`).
#[test]
fn the_first_blocks_on_vulkan_match_the_reference() {
    let Some(devices) = vulkan_list() else { return };
    for projector in projectors() {
        let config = Config::from_gguf(&projector.gguf).unwrap();
        let weights = Weights::load(&projector.gguf, &config).unwrap();
        let (case, _) = synthetic_cases().swap_remove(0);
        let mut taps: Vec<Vec<f32>> = Vec::new();
        Reference::new(&config, &weights)
            .encode_traced(&case.pixels, case.width, case.height, &mut |stage, values| {
                if matches!(stage, Stage::Positions | Stage::Block(0) | Stage::Block(1)) {
                    taps.push(values.to_vec());
                }
            })
            .unwrap();
        for device in &devices {
            let kernels = ares_vulkan::Kernels::load(device).unwrap();
            let stream = ares_vulkan::Stream::new(device).unwrap();
            for home in [Home::Vram, Home::Ram] {
                let mut tower = DeviceTower::<Vulkan>::load(
                    device,
                    &kernels,
                    &config,
                    &weights,
                    home,
                    Layout::of::<Vulkan>(),
                )
                .unwrap();
                let scratch = tower.scratch(case.rows() as u32).unwrap();
                for (blocks, reference) in taps.iter().enumerate() {
                    let ours = tower
                        .residual_after(
                            &stream,
                            &scratch,
                            &case.pixels,
                            case.width,
                            case.height,
                            blocks,
                        )
                        .unwrap();
                    let (rel, max) = distance(&ours, reference);
                    eprintln!(
                        "{} {} on {} (Vulkan, {home:?}): after {blocks} blocks rel {rel:.2e} max \
                         {max:.2e}",
                        projector.tag,
                        case.name,
                        device.info().name
                    );
                    assert!(ours.iter().all(|v| v.is_finite()));
                    assert!(rel < 2e-3, "{}: after {blocks} blocks rel {rel:.2e}", case.name);
                }
            }
        }
    }
}

/// The tower on a device against the CPU reference on the synthetic projector
/// (`ares_model::qwen3vl::synthetic`), with no real file: both homes, exact and
/// f16 operands, at widths the device kernels take.
#[test]
fn the_synthetic_tower_matches_the_reference_in_both_homes() {
    use ares_model::synthetic::qwen3vl::{
        Shape as SyntheticShape, Synthetic as SyntheticProjector,
    };

    let Some(devices) = gpus() else { return };
    let dir = common::TempDir::new("qwen3vl-synthetic");
    let shape = SyntheticShape {
        n_embd: 288,
        n_ff: 576,
        n_out: 256,
        n_layer: 2,
        n_head: 4,
        patch: 8,
        table_side: 8,
        ..SyntheticShape::small()
    };
    let path = dir.file("mmproj.gguf", &SyntheticProjector::new(shape).bytes());
    let gguf = Gguf::open(path).unwrap();
    let config = Config::from_gguf(&gguf).unwrap();
    let weights = Weights::load(&gguf, &config).unwrap();
    // 64 x 64 pixels: 8 x 8 patches, 4 x 4 = 16 rows of 256 values.
    let (width, height) = (64usize, 64usize);
    let pixels: Vec<f32> = (0..width * height * 3)
        .map(|i| ((i as f32 * 0.37).sin() * 0.5 + 0.1).clamp(-1.0, 1.0))
        .collect();
    let exact = Reference::new(&config, &weights)
        .with_arithmetic(Arithmetic::Exact)
        .encode(&pixels, width, height)
        .unwrap();
    let half = Reference::new(&config, &weights)
        .with_arithmetic(Arithmetic::HalfOperands)
        .encode(&pixels, width, height)
        .unwrap();
    let between = distance(&half.data, &exact.data).0;
    let allowed = ROUNDING_NOISE * between + FLOOR;
    for device in picked(devices) {
        let kernels = Kernels::load(device).unwrap();
        let stream = Stream::new(device, 0).unwrap();
        for home in [Home::Vram, Home::Ram] {
            let mut tower = cuda_tower(device, &kernels, &config, &weights, home);
            let scratch = tower.scratch(16).unwrap();
            let rows = tower.encode(&stream, &scratch, &pixels, width, height).unwrap();
            assert_eq!((rows.nx, rows.ny, rows.width), (4, 4, 256));
            assert!(rows.data.iter().all(|v| v.is_finite()));
            let (rel, max) = distance(&rows.data, &exact.data);
            eprintln!(
                "synthetic tower on {} ({home:?}): rel {rel:.2e} max {max:.2e} (f16 carries it \
                 {between:.2e}, allowed {allowed:.2e})",
                device.info().name
            );
            assert!(rel < allowed, "{home:?}: rel {rel:.2e} of {allowed:.2e}");
        }
    }
}
