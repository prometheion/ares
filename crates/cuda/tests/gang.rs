//! Tests of the gang kernels (`Kernels::matmul_gang`, `kernels/mmg.cuh`): the products of the
//! tile kernels, bit for bit, by thread blocks that decode the weights together.
//!
//! They open the GPUs, so they run only with `ARES_TEST_CUDA=1`, like `tests/gpu.rs`:
//!
//! ```sh
//! ARES_TEST_CUDA=1 cargo test --release -p ares-cuda --test gang -- --test-threads=1
//! ```
//!
//! What the tile kernels compute is held to the CPU reference by `tests/prefill.rs`; the tests
//! here hold the gangs to the tile kernels, every output, NaNs and infinities of random scales
//! included. A device without gang kernels (Turing's paths, AMD) has nothing to test.

use ares_core::GgmlType;
use ares_cuda::{
    Device, DeviceBuffer, GANG_MIN_ROWS, GangAsk, Gangs, Kernels, Lent, PrefillPath, Stream,
    WeightPtr,
};
use common::{Rng, f32_bytes, gpus};

mod common;

/// The types with gang kernels: the quantized ones without a device layout.
const TYPES: [GgmlType; 13] = [
    GgmlType::IQ3_S,
    GgmlType::IQ3_XXS,
    GgmlType::IQ2_S,
    GgmlType::IQ2_XS,
    GgmlType::IQ2_XXS,
    GgmlType::IQ1_S,
    GgmlType::IQ1_M,
    GgmlType::Q2_0,
    GgmlType::TQ1_0,
    GgmlType::TQ2_0,
    GgmlType::MXFP4,
    GgmlType::NVFP4,
    GgmlType::Q1_0,
];

const PATHS: [PrefillPath; 3] = [PrefillPath::Int8, PrefillPath::F16, PrefillPath::F16Flush];

/// The buffers of the products of one type on one device, for shapes up to a bound.
struct Rig<'a> {
    device: &'a Device,
    kernels: Kernels,
    stream: Stream,
    x: DeviceBuffer,
    w: DeviceBuffer,
    act_q: DeviceBuffer,
    act_h: DeviceBuffer,
    y: DeviceBuffer,
    status: DeviceBuffer,
    /// What an NVFP4 file keeps beside the matrix ([`WeightPtr`]).
    factor: f32,
}

impl<'a> Rig<'a> {
    fn new(device: &'a Device, rng: &mut Rng, n_in: u32, n_out: u32, rows: u32) -> Self {
        let stream = Stream::new(device, 0).unwrap();
        let buffer = |bytes: u64| DeviceBuffer::new(device, bytes).unwrap();
        let x = buffer(u64::from(n_in) * u64::from(rows) * 4);
        let values: Vec<f32> = (0..n_in * rows).map(|_| rng.activation()).collect();
        x.write(0, &f32_bytes(&values)).unwrap();
        // No type takes more than five bits a weight and what a block adds.
        let w = buffer(u64::from(n_in) * u64::from(n_out) * 3 / 4);
        let bytes: Vec<u8> = (0..w.len()).map(|_| (rng.next() >> 32) as u8).collect();
        w.write(0, &bytes).unwrap();
        let status = buffer(16);
        status.write(0, &[0; 16]).unwrap();
        Self {
            device,
            kernels: Kernels::load(device).unwrap(),
            stream,
            x,
            w,
            act_q: buffer(Kernels::quantized_activation_bytes(n_in, rows)),
            act_h: buffer(Kernels::prefill_activation_bytes(PrefillPath::F16, n_in, rows)),
            y: buffer(u64::from(n_out) * u64::from(rows) * 4),
            status,
            factor: 1.0,
        }
    }

    /// The bits of a product by the tile kernel, or by the gang in what the 8-bit form lends (at
    /// most `lent` bytes of it); `None` where no gang ran.
    #[allow(clippy::too_many_arguments)]
    fn product(
        &self,
        ty: GgmlType,
        path: PrefillPath,
        (n_in, n_out, rows): (u32, u32, u32),
        gang: Option<u64>,
        times: usize,
    ) -> Option<Vec<u32>> {
        let act = match path {
            PrefillPath::Int8 => &self.act_q,
            PrefillPath::F16 | PrefillPath::F16Flush => &self.act_h,
        };
        let w = WeightPtr { at: self.w.ptr(), factor: self.factor };
        let (a, y, k) = (act.ptr(), self.y.ptr(), &self.kernels);
        let mut lent =
            Lent::behind(self.act_q.ptr(), self.act_q.len(), n_in, rows, self.status.ptr());
        let mut ran = true;
        // SAFETY: the buffers hold the shapes the rig was made for, which bound these.
        unsafe {
            self.stream.fill(y, 0x55, self.y.len() as usize).unwrap();
            k.prepare_prefill_activations(&self.stream, path, self.x.ptr(), a, n_in, rows).unwrap();
            for _ in 0..times {
                match gang {
                    None => k.matmul(&self.stream, ty, path, w, a, y, n_in, n_out, rows).unwrap(),
                    Some(bytes) => {
                        lent.bytes = lent.bytes.min(bytes);
                        ran &= k
                            .matmul_gang(&self.stream, ty, path, w, a, y, n_in, n_out, rows, lent)
                            .unwrap();
                    }
                }
            }
        }
        self.stream.synchronize().unwrap();
        let mut bytes = vec![0u8; self.y.len() as usize];
        self.y.read(0, &mut bytes).unwrap();
        let mut status = [0u8; 4];
        self.status.read(0, &mut status).unwrap();
        assert_eq!(status, [0; 4], "{ty} {path:?}: a gang gave up");
        // All of the buffer: nothing is written beyond the product either.
        ran.then(|| {
            bytes.as_chunks::<4>().0.iter().map(|b| canonical(u32::from_le_bytes(*b))).collect()
        })
    }

    fn compare(&self, ty: GgmlType, shape: (u32, u32, u32), lent: u64) -> usize {
        let mut compared = 0;
        for path in PATHS.into_iter().filter(|p| self.kernels.has_prefill_path(ty, *p)) {
            let Some(gang) = self.product(ty, path, shape, Some(lent), 1) else {
                assert!(self.device.info().turing_paths(), "{ty} {path:?} {shape:?}: no gang");
                continue;
            };
            let tile = self.product(ty, path, shape, None, 1).unwrap();
            let differ = gang.iter().zip(&tile).filter(|(a, b)| a != b).count();
            assert_eq!(differ, 0, "{ty} {path:?} {shape:?} on {}", self.device.info().name);
            compared += 1;
        }
        compared
    }
}

/// One pattern for every NaN: which of its bits survive an operation says nothing.
fn canonical(bits: u32) -> u32 {
    if f32::from_bits(bits).is_nan() { 0x7fc0_0000 } else { bits }
}

/// Every type and path at the edges of its tiles: one weight row and one step of values, rows
/// that fill no tile of 16 or 128, activation rows from one to the 2048 of the widest step, and
/// widths of an odd number of groups.
#[test]
fn a_gang_computes_the_bits_of_the_tile_kernels() {
    let Some(gpus) = gpus() else { return };
    let mut rng = Rng(0x2545f4914f6cdd1d);
    let shapes = [
        (256, 1, 1),
        (256, 1, 128),
        (256, 17, 129),
        (512, 128, 384),
        (768, 129, 700),
        (1280, 1000, 512),
        (2304, 2048, 640),
        (2560, 1111, 1024),
        (1024, 640, 2048),
    ];
    for device in gpus {
        let rig = Rig::new(device, &mut rng, 2560, 2048, 2048);
        let mut compared = 0;
        for ty in TYPES {
            assert_eq!(Kernels::has_gang(device, ty), !device.info().turing_paths(), "{ty}");
            for shape in shapes {
                compared += rig.compare(ty, shape, u64::MAX);
            }
        }
        eprintln!("{}: {compared} products alike", device.info().name);
    }
}

/// The widest matrices of a model (Muse Glimmer's 19968 x 6656 and 6656 x 19968) with the steps
/// a prompt is read in, in the memory such a step has.
#[test]
fn a_gang_computes_the_bits_of_the_tile_kernels_for_a_models_matrices() {
    let Some(gpus) = gpus() else { return };
    let mut rng = Rng(0x5851f42d4c957f2d);
    for device in gpus {
        for (n_in, n_out) in [(6656, 19968), (19968, 6656)] {
            let rig = Rig::new(device, &mut rng, n_in, n_out, 1024);
            for ty in [GgmlType::IQ3_S, GgmlType::IQ3_XXS, GgmlType::IQ2_S, GgmlType::IQ2_XXS] {
                for rows in [512, 768, 1000, 1024] {
                    rig.compare(ty, (n_in, n_out, rows), u64::MAX);
                }
            }
        }
    }
}

/// The factor of an NVFP4 matrix multiplies a gang's outputs as it does the tile kernels', and a
/// type whose kernels apply none refuses it.
#[test]
fn a_gang_applies_the_factor_of_its_matrix() {
    let Some(gpus) = gpus() else { return };
    let mut rng = Rng(0x3c6ef372fe94f82b);
    for device in gpus {
        let shape = (2560, 1111, 512);
        let mut rig = Rig::new(device, &mut rng, shape.0, shape.1, shape.2);
        let plain = rig.product(GgmlType::NVFP4, PrefillPath::F16, shape, None, 1);
        rig.factor = 3.1e-4;
        assert_ne!(rig.product(GgmlType::NVFP4, PrefillPath::F16, shape, None, 1), plain);
        rig.compare(GgmlType::NVFP4, shape, u64::MAX);
        let lent = Lent::behind(rig.act_q.ptr(), rig.act_q.len(), 2560, 512, rig.status.ptr());
        let (ty, path) = (GgmlType::IQ2_XXS, PrefillPath::F16);
        let w = WeightPtr { at: rig.w.ptr(), factor: rig.factor };
        let (act, y) = (rig.act_h.ptr(), rig.y.ptr());
        // SAFETY: the rig's buffers hold the shape; nothing is to be launched.
        let ran = unsafe {
            rig.kernels.matmul_gang(&rig.stream, ty, path, w, act, y, 2560, 1111, 512, lent)
        };
        assert!(ran.is_err() || device.info().turing_paths(), "{ran:?}");
    }
}

/// Fewer slots than the blocks in flight need, down to one, make a gang wait and change no bit;
/// memory for none makes it refuse. And one launch after the other works in the same memory.
#[test]
fn a_gang_works_in_whatever_room_it_gets() {
    let Some(gpus) = gpus() else { return };
    let mut rng = Rng(0x9e3779b97f4a7c15);
    for device in gpus {
        let shape = (2560, 2048, 512);
        let rig = Rig::new(device, &mut rng, 2560, 2048, 512);
        if device.info().turing_paths() {
            continue;
        }
        // The state of 16 weight tiles, and where the ring starts at the latest.
        let state = 4 * (32 + 3 * 16) + 128;
        for (ty, path, slot) in [
            (GgmlType::IQ3_S, PrefillPath::Int8, 2560 * 160),
            (GgmlType::IQ2_XXS, PrefillPath::F16Flush, 2560 * 256),
        ] {
            let tile = rig.product(ty, path, shape, None, 1).unwrap();
            for slots in [1, 2, 3, 7] {
                let gang = rig.product(ty, path, shape, Some(state + slots * slot), 3);
                assert!(gang.expect("it ran") == tile, "{ty} in {slots} slots");
            }
            assert!(rig.product(ty, path, shape, Some(slot), 1).is_none(), "{ty} without a slot");
        }
    }
}

/// What the measurement keeps is what the products take: from the measured number of rows on the
/// gang, below it the tile kernel, and the same bits either way. A shape is measured once.
#[test]
fn the_faster_kernel_is_measured_per_shape() {
    let Some(gpus) = gpus() else { return };
    let mut rng = Rng(0x2545f4914f6cdd1d);
    for device in gpus {
        let (n_in, n_out, rows) = (2560, 2048, 1024);
        let rig = Rig::new(device, &mut rng, n_in, n_out, rows);
        let shapes = [
            (GgmlType::IQ3_S, n_out, n_in),
            (GgmlType::IQ3_S, n_out, n_in),
            (GgmlType::IQ2_XXS, n_out, n_in),
            // A device layout, and rows that are no whole steps: no gang.
            (GgmlType::Q4_K, n_out, n_in),
            (GgmlType::MXFP4, n_out, n_in + 32),
        ];
        let ask = GangAsk {
            shapes: &shapes,
            max_rows: rows,
            buffer: rig.act_q.len(),
            take: Gangs::Measured,
        };
        for ty in [GgmlType::IQ3_S, GgmlType::IQ2_XXS] {
            rig.kernels.measure_prefill_path(ty).unwrap();
        }
        let begun = std::time::Instant::now();
        let found = rig.kernels.measure_gangs(ask).unwrap();
        let first = begun.elapsed();
        eprintln!("{} in {first:?}: {found:?}", device.info().name);
        if device.info().turing_paths() {
            assert!(found.is_empty());
            continue;
        }
        assert_eq!(found.iter().map(|c| c.ty).collect::<Vec<_>>(), [shapes[0].0, shapes[2].0]);
        // Other kernels of the device take the same without measuring.
        let again = Kernels::load(device).unwrap();
        assert_eq!(again.measure_gangs(ask).unwrap(), found);
        // A test's word goes over the clock's.
        let always = again.measure_gangs(GangAsk { take: Gangs::Always, ..ask }).unwrap();
        assert!(always.iter().all(|c| c.from_rows == Some(GANG_MIN_ROWS)) && always.len() == 2);
        assert!(again.measure_gangs(GangAsk { take: Gangs::Never, ..ask }).unwrap().is_empty());
        // No step is wide enough for a gang: nothing is measured.
        let narrow = GangAsk { max_rows: GANG_MIN_ROWS - 1, ..ask };
        assert!(rig.kernels.measure_gangs(narrow).unwrap().is_empty());
        for choice in found {
            let (ty, path) = (choice.ty, choice.path);
            for n in [256, 512, rows] {
                let tile = rig.product(ty, path, (n_in, n_out, n), None, 1).unwrap();
                let act = if path == PrefillPath::Int8 { &rig.act_q } else { &rig.act_h };
                let lent =
                    Lent::behind(rig.act_q.ptr(), rig.act_q.len(), n_in, n, rig.status.ptr());
                // SAFETY: the rig's buffers, prepared by the product above.
                unsafe {
                    let (w, y) = (rig.w.ptr(), rig.y.ptr());
                    rig.stream.fill(y, 0x55, rig.y.len() as usize).unwrap();
                    rig.kernels
                        .matmul_lent(&rig.stream, ty, path, w, act.ptr(), y, n_in, n_out, n, lent)
                        .unwrap();
                }
                rig.stream.synchronize().unwrap();
                let mut bytes = vec![0u8; rig.y.len() as usize];
                rig.y.read(0, &mut bytes).unwrap();
                let lent: Vec<u32> = bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|b| canonical(u32::from_le_bytes(*b)))
                    .collect();
                assert!(lent == tile, "{ty} at {n} rows");
            }
        }
    }
}
