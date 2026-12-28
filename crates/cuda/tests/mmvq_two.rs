//! Tests of `Kernels::matvec_two`: two products of the same activations in one launch, with
//! an F32 matrix beside them and the first one's outputs scaled by a gate.
//!
//! They open the GPUs, so they run only with `ARES_TEST_CUDA=1`:
//!
//! ```sh
//! ARES_TEST_CUDA=1 cargo test -p ares-cuda --test mmvq_two -- --test-threads=1
//! ```
//!
//! The claim is that the launch computes what the separate launches compute, bit for bit:
//! `Kernels::matvec` for each matrix and `Q4Kernels::gate_scale` for the scale. What
//! `matvec` computes is `tests/mmvq.rs`'s claim.

use ares_core::GgmlType;
use ares_cuda::{
    Device, DeviceBuffer, DevicePtr, Kernels, MAX_BATCH, MatvecPart, MatvecTwo, Q4Kernels, Stream,
};
use common::blocks::{TYPES, random_blocks};
use common::{Rng, f32_bytes, gpus, read_f32};

mod common;

/// A buffer of `n` f32 values, all NaN: an output the kernel leaves unwritten fails the
/// comparison.
fn nan_buffer(device: &Device, n: usize) -> DeviceBuffer {
    let b = DeviceBuffer::new(device, (n.max(1) * 4) as u64).unwrap();
    b.write(0, &vec![0xFF; n.max(1) * 4]).unwrap();
    b
}

fn upload(device: &Device, bytes: &[u8]) -> DeviceBuffer {
    let b = DeviceBuffer::new(device, bytes.len().max(1) as u64).unwrap();
    if !bytes.is_empty() {
        b.write(0, bytes).unwrap();
    }
    b
}

/// One case: matrices of `n0` and `n1` rows of `ty`, an F32 matrix of `n_side` rows, `n_in`
/// columns, `n_batch` activation rows, and whether the first is scaled.
struct Case {
    ty: GgmlType,
    n_in: usize,
    n0: usize,
    n1: usize,
    n_side: usize,
    n_batch: usize,
    scaled: bool,
}

fn check(device: &Device, kernels: &Kernels, q4: &Q4Kernels, rng: &mut Rng, c: &Case) {
    let stream = Stream::new(device, 0).unwrap();
    let bv = c.ty.block_values() as usize;
    let blocks = |rng: &mut Rng, rows: usize| random_blocks(rng, c.ty, c.n_in / bv * rows);
    let (w0, w1) = (blocks(rng, c.n0), blocks(rng, c.n1));
    let side: Vec<f32> = (0..c.n_side * c.n_in).map(|_| rng.activation() * 0.1).collect();
    let x: Vec<f32> = (0..c.n_in * c.n_batch).map(|_| rng.activation()).collect();
    let gate: Vec<f32> = (0..c.n_batch).map(|_| rng.activation()).collect();
    let (dw0, dw1, dside) =
        (upload(device, &w0), upload(device, &w1), upload(device, &f32_bytes(&side)));
    let (dx, dgate) = (upload(device, &f32_bytes(&x)), upload(device, &f32_bytes(&gate)));
    let dq = DeviceBuffer::new(
        device,
        Kernels::quantized_activation_bytes(c.n_in as u32, c.n_batch as u32),
    )
    .unwrap();
    let (n_in, n_batch) = (c.n_in as u32, c.n_batch as u32);
    let outputs = |n: usize| nan_buffer(device, n * c.n_batch);
    let (y0, y1, ys) = (outputs(c.n0), outputs(c.n1), outputs(c.n_side));
    let (r0, r1, rs, scaled) = (outputs(c.n0), outputs(c.n1), outputs(c.n_side), outputs(c.n0));
    let part = |w: &DeviceBuffer, y: &DeviceBuffer, n: usize| MatvecPart {
        w: w.ptr().into(),
        y: y.ptr(),
        n_out: n as u32,
    };
    let two = MatvecTwo {
        ty: c.ty,
        first: part(&dw0, &y0, c.n0),
        second: (c.n1 > 0).then(|| part(&dw1, &y1, c.n1)),
        side: (c.n_side > 0).then(|| part(&dside, &ys, c.n_side)),
        scale: c.scaled.then(|| dgate.ptr()),
    };
    let one = |ty: GgmlType, w: DevicePtr, y: DevicePtr, n: usize| {
        // SAFETY: the buffers were sized for these shapes above.
        unsafe { kernels.matvec(&stream, ty, w, dq.ptr(), y, n_in, n as u32, n_batch) }.unwrap();
    };
    // SAFETY: the buffers were sized for these shapes above.
    unsafe {
        kernels.quantize_activations(&stream, dx.ptr(), dq.ptr(), n_in, n_batch).unwrap();
        kernels.matvec_two(&stream, &two, dq.ptr(), n_in, n_batch).unwrap();
        one(c.ty, dw0.ptr(), r0.ptr(), c.n0);
        one(c.ty, dw1.ptr(), r1.ptr(), c.n1);
        one(GgmlType::F32, dside.ptr(), rs.ptr(), c.n_side);
        q4.gate_scale(&stream, r0.ptr(), dgate.ptr(), scaled.ptr(), n_batch, c.n0 as u32).unwrap();
    }
    stream.synchronize().unwrap();
    let what = format!(
        "{} n_in {} rows {}/{}/{} batch {} scaled {}",
        c.ty, c.n_in, c.n0, c.n1, c.n_side, c.n_batch, c.scaled
    );
    let bits = |v: Vec<f32>| v.into_iter().map(f32::to_bits).collect::<Vec<_>>();
    let first = if c.scaled { &scaled } else { &r0 };
    let n = c.n_batch;
    assert_eq!(bits(read_f32(&y0, c.n0 * n)), bits(read_f32(first, c.n0 * n)), "first: {what}");
    assert_eq!(bits(read_f32(&y1, c.n1 * n)), bits(read_f32(&r1, c.n1 * n)), "second: {what}");
    assert_eq!(
        bits(read_f32(&ys, c.n_side * n)),
        bits(read_f32(&rs, c.n_side * n)),
        "side: {what}"
    );
}

/// Every type, with both matrices, the F32 matrix and the scale in every combination of
/// shapes that matter: one row, rows that do not fill a thread block, many thread blocks,
/// every batch size, and more tiles than a walking launch has blocks.
#[test]
fn two_products_in_one_launch_are_the_separate_launches_bit_for_bit() {
    let Some(gpus) = gpus() else { return };
    let mut rng = Rng(0x6a09e667f3bcc908);
    for device in gpus {
        let kernels = Kernels::load(device).unwrap();
        let q4 = Q4Kernels::load(device).unwrap();
        // A type whose codebook makes its kernel walk (IQ1_S, IQ1_M) launches 12 blocks per
        // multiprocessor (`DECODE_WALK_BLOCKS_PER_SM`), each taking tiles of 8 rows in
        // steps of the grid. With one tile more than the grid in each matrix, every block
        // takes at least two tiles, and the blocks' walks cross from the first matrix into
        // the second and from the second into the F32 matrix.
        let grid_rows = 8 * 12 * device.info().multiprocessors as usize;
        for ty in TYPES {
            let bv = ty.block_values() as usize;
            // The float types' row length must be a whole number of 32-value groups of
            // the activations.
            let n_in = (bv * 8).max(256);
            let shapes = [
                (n_in, 19, 1500, 1, 1, true),
                (n_in, 512, 512, 1, MAX_BATCH as usize, true),
                (n_in, 3, 5, 0, 3, false),
                (n_in, 64, 64, 0, 2, false),
                (n_in, 1, 0, 0, 7, true),
                (n_in * 4, 40, 9, 3, 5, false),
                (n_in, grid_rows + 3, grid_rows + 5, 3, 2, true),
            ];
            for (n_in, n0, n1, n_side, n_batch, scaled) in shapes {
                let case = Case { ty, n_in, n0, n1, n_side, n_batch, scaled };
                check(device, &kernels, &q4, &mut rng, &case);
            }
        }
    }
}

/// Sizes and alignments are checked before anything is launched.
#[test]
fn bad_arguments_are_refused() {
    let Some(gpus) = gpus() else { return };
    let device = &gpus[0];
    let kernels = Kernels::load(device).unwrap();
    let stream = Stream::new(device, 0).unwrap();
    let buffer = DeviceBuffer::new(device, 1 << 20).unwrap();
    let part = MatvecPart { w: buffer.ptr().into(), y: buffer.ptr().offset(1 << 19), n_out: 4 };
    let two = MatvecTwo { ty: GgmlType::Q8_0, first: part, second: None, side: None, scale: None };
    // SAFETY: every call is refused before a launch.
    unsafe {
        // Not a whole number of Q8_0 blocks.
        assert!(kernels.matvec_two(&stream, &two, buffer.ptr(), 48, 1).is_err());
        // More rows than a launch handles.
        assert!(kernels.matvec_two(&stream, &two, buffer.ptr(), 64, MAX_BATCH + 1).is_err());
        // Activations off their 16-byte alignment.
        assert!(kernels.matvec_two(&stream, &two, buffer.ptr().offset(4), 64, 1).is_err());
        // A second matrix off the type's alignment.
        let odd = MatvecPart { w: buffer.ptr().offset(1).into(), ..part };
        let two = MatvecTwo { second: Some(odd), ..two };
        assert!(kernels.matvec_two(&stream, &two, buffer.ptr(), 64, 1).is_err());
    }
}
