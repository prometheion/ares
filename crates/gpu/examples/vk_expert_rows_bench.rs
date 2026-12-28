//! Times the many-row expert kernels (`ares_gpu::ExpertRowKernels`) on Vulkan and on CUDA on the
//! same GPU, with the same experts, routes and activations: the plan, gate and up, and down of
//! one layer of Qwen4-35B-A3B's shape (width 2048, 256 experts of 512 with eight picks).
//!
//! The weights are generated blocks, every expert in memory; the routes are drawn from a skewed
//! distribution (expert `e` with a weight of `1 / (e + 20)`, shuffled), about as uneven as a
//! layer's. A stage is enqueued a number of times after a first run; the time is the mean of
//! one, from the wall clock to the end of the stream.
//!
//! ```sh
//! gpu.sh exclusive cargo run --release -p ares-gpu --example vk_expert_rows_bench -- [--device N] [--rows 128,512,4096] [--types Q4_K/Q5_K,Q5_K/Q6_K] [--present 100] [--tile 64] [--no-cuda]
//! ```
//!
//! `--tile <pairs>` cuts the plan's items at 8, 16, 32 or 64 pairs instead of by the rows: which one
//! is fastest at a number of rows may differ on a card whose compute units hold one workgroup of
//! the largest (37 KiB of shared memory) and two of the next.
//! `--present <percent>` gives that share of the experts an address, as a round of a layer with
//! misses has. `ARES_TEST_VULKAN_PLAIN=1` times Vulkan's kernels on tiles in shared memory.

// The buffers are allocated a few lines above their launches, sized from the same shape.
#![allow(clippy::undocumented_unsafe_blocks)]

use std::time::Instant;

use ares_core::GgmlType;
use ares_gpu::{
    Cuda, DeviceBuffer as _, ExpertForm, ExpertRowKernels as _, ExpertShape, Gpu, Kernels as _,
    PrefillPath, Stream as _, Vulkan,
};
use ares_testing::Rng;
use ares_testing::blocks::random_blocks_of_one_size;

const ROW_COUNTS: [u32; 6] = [16, 64, 256, 512, 2048, 8192];

struct Layer {
    shape: ExpertShape,
    /// The pool: every expert's slot, one after the other.
    pool: Vec<u8>,
}

fn layer(gate_ty: GgmlType, down_ty: GgmlType) -> Layer {
    let shape = ExpertShape {
        n_embd: 2048,
        n_ff: 512,
        n_experts: 256,
        top_k: 8,
        gate_ty,
        down_ty,
        form: ExpertForm::PLAIN,
    };
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    let slot = shape.slot_bytes().unwrap() as usize;
    let mut pool = vec![0u8; slot * shape.n_experts as usize];
    // A few different experts, repeated: generating all of them takes longer than the bench.
    let made: Vec<Vec<u8>> = (0..4)
        .map(|_| {
            let mut bytes = vec![0u8; slot];
            let gate = (shape.n_ff * shape.n_embd / gate_ty.block_values()) as usize;
            let down = (shape.n_ff * shape.n_embd / down_ty.block_values()) as usize;
            for (at, ty, n) in [
                (0, gate_ty, gate),
                (shape.up_offset().unwrap(), gate_ty, gate),
                (shape.down_offset().unwrap(), down_ty, down),
            ] {
                let blocks = random_blocks_of_one_size(&mut rng, ty, n);
                bytes[at as usize..at as usize + blocks.len()].copy_from_slice(&blocks);
            }
            bytes
        })
        .collect();
    for (e, slot) in pool.chunks_exact_mut(slot).enumerate() {
        slot.copy_from_slice(&made[e % made.len()]);
    }
    Layer { shape, pool }
}

/// The record of the picks of `rows` rows.
fn record(shape: &ExpertShape, rows: u32) -> Vec<u8> {
    let mut rng = Rng(0x2545_f491_4f6c_dd1d);
    let n = shape.n_experts;
    let weights: Vec<f64> = (0..n).map(|e| 1.0 / f64::from((e * 97) % n + 20)).collect();
    let total: f64 = weights.iter().sum();
    let mut ids = Vec::new();
    for _ in 0..rows {
        let mut row: Vec<u32> = Vec::new();
        while row.len() < shape.top_k as usize {
            let mut at = (rng.next() >> 11) as f64 / (1u64 << 53) as f64 * total;
            let e = weights.iter().position(|w| {
                at -= w;
                at < 0.0
            });
            let e = e.unwrap_or(0) as u32;
            if !row.contains(&e) {
                row.push(e);
            }
        }
        ids.extend(row);
    }
    let mut bytes = vec![0u8; 16];
    bytes.extend(ids.iter().flat_map(|e| e.to_le_bytes()));
    bytes.extend(ids.iter().flat_map(|_| (1.0 / shape.top_k as f32).to_le_bytes()));
    bytes
}

/// The microseconds of the plan, of gate and up and of down for each count of rows.
fn times<B: Gpu>(
    device: &B::Device,
    layer: &Layer,
    rows: &[u32],
    present: u32,
    tile: Option<u32>,
) -> ares_gpu::Result<Vec<[f64; 3]>> {
    let shape = &layer.shape;
    let kernels = B::Kernels::load(device)?;
    let experts = B::ExpertRowKernels::load(device, &kernels)?;
    experts.prepare(&[*shape])?;
    let stream = B::Stream::new(device)?;
    let buffer = |bytes: &[u8]| -> ares_gpu::Result<B::DeviceBuffer> {
        let buffer = B::DeviceBuffer::new(device, bytes.len() as u64)?;
        buffer.write(0, bytes)?;
        Ok(buffer)
    };
    let pool = buffer(&layer.pool)?;
    let slot = shape.slot_bytes().unwrap();
    let table: Vec<u8> = (0..shape.n_experts)
        .map(|e| match (e * 37) % 100 < present {
            true => pool.ptr().as_raw() + u64::from(e) * slot,
            false => 0,
        })
        .flat_map(u64::to_le_bytes)
        .collect();
    let table = buffer(&table)?;
    let mut out = Vec::new();
    for &n in rows {
        let mut rng = Rng(77);
        let x: Vec<u8> =
            (0..n * shape.n_embd).flat_map(|_| rng.activation().to_le_bytes()).collect();
        let x = buffer(&x)?;
        let act_bytes = B::Kernels::prefill_activation_bytes(PrefillPath::F16, shape.n_embd, n);
        let act = B::DeviceBuffer::new(device, act_bytes)?;
        let record = buffer(&record(shape, n))?;
        let tile = tile.unwrap_or_else(|| B::ExpertRowKernels::tile_for(shape, n));
        let plan = B::DeviceBuffer::new(device, shape.rows_plan_bytes(n, tile))?;
        let hidden = B::DeviceBuffer::new(device, shape.rows_hidden_bytes(n))?;
        let sums = buffer(&vec![0u8; shape.rows_sum_bytes(n) as usize])?;
        unsafe {
            kernels.prepare_prefill_activations(
                &stream,
                PrefillPath::F16,
                x.ptr(),
                act.ptr(),
                shape.n_embd,
                n,
            )?;
        }
        let stage = |what: usize| unsafe {
            match what {
                0 => experts.plan_rows(&stream, shape, n, tile, record.ptr(), plan.ptr(), 1),
                1 => experts.rows_gate_up(
                    &stream,
                    shape,
                    n,
                    tile,
                    table.ptr().into(),
                    plan.ptr(),
                    act.ptr(),
                    hidden.ptr(),
                ),
                _ => experts.rows_down(
                    &stream,
                    shape,
                    n,
                    tile,
                    table.ptr().into(),
                    plan.ptr(),
                    act.ptr(),
                    hidden.ptr(),
                    sums.ptr(),
                ),
            }
        };
        let mut took = [0.0; 3];
        for (what, took) in took.iter_mut().enumerate() {
            stage(what)?;
            stream.synchronize()?;
            let begun = Instant::now();
            stage(what)?;
            stream.synchronize()?;
            let once = begun.elapsed().as_secs_f64();
            let reps = ((0.1 / once) as u32).clamp(5, 300);
            let begun = Instant::now();
            for _ in 0..reps {
                stage(what)?;
            }
            stream.synchronize()?;
            *took = begun.elapsed().as_secs_f64() * 1e6 / f64::from(reps);
        }
        out.push(took);
    }
    Ok(out)
}

/// Ends the process at once when it exits: the NVIDIA driver crashes in its exit handlers after
/// many pipelines (see `ares-vulkan`'s `tests/mmvq.rs`).
fn leave() -> ! {
    use std::io::Write as _;
    std::io::stdout().flush().ok();
    unsafe extern "C" {
        fn _exit(status: i32) -> !;
    }
    unsafe { _exit(0) }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let arg =
        |flag: &str| args.iter().position(|a| a == flag).and_then(|i| args.get(i + 1)).cloned();
    let only = arg("--device").map(|d| d.parse::<u32>().unwrap());
    let present = arg("--present").map_or(100, |p| p.parse().unwrap());
    let tile = arg("--tile").map(|t| t.parse().unwrap());
    let rows: Vec<u32> = arg("--rows")
        .map_or(ROW_COUNTS.to_vec(), |r| r.split(',').map(|n| n.parse().unwrap()).collect());
    let types: Vec<(GgmlType, GgmlType)> = arg("--types")
        .unwrap_or("Q4_K/Q5_K,Q6_K/Q6_K,IQ3_S/IQ3_S,IQ2_S/IQ2_S".into())
        .split(',')
        .map(|pair| {
            let ty = |name: &str| {
                ExpertShape::types()
                    .find(|t| t.name().eq_ignore_ascii_case(name))
                    .unwrap_or_else(|| panic!("no weight type {name}"))
            };
            let (gate, down) = pair.split_once('/').expect("<gate and up>/<down>");
            (ty(gate), ty(down))
        })
        .collect();
    let cuda = match args.iter().any(|a| a == "--no-cuda") {
        true => None,
        false => ares_cuda::devices().ok(),
    };
    for ordinal in ares_vulkan::test_devices().expect("the Vulkan loader") {
        if only.is_some_and(|d| d != ordinal) {
            continue;
        }
        let device = ares_vulkan::Device::open(ordinal).expect("open the device");
        let info = device.info().clone();
        println!("\n## {}, {present} % of the experts present\n", info.name);
        println!("| types | rows | Vulkan us: plan, gate and up, down | CUDA us | Vulkan / CUDA |");
        println!("| --- | ---: | --- | --- | ---: |");
        let twin = cuda.as_ref().and_then(|d| d.iter().find(|c| c.uuid == info.uuid)).map(|c| {
            ares_cuda::Device::open(c.ordinal, ares_cuda::Wait::Block).expect("open for CUDA")
        });
        for (gate_ty, down_ty) in &types {
            let layer = layer(*gate_ty, *down_ty);
            let v = times::<Vulkan>(&device, &layer, &rows, present, tile).expect("Vulkan");
            let c = twin
                .as_ref()
                .map(|d| times::<Cuda>(d, &layer, &rows, present, tile).expect("CUDA"));
            for (i, n) in rows.iter().enumerate() {
                let line = |t: &[f64; 3]| format!("{:.0} + {:.0} + {:.0}", t[0], t[1], t[2]);
                let sum = |t: &[f64; 3]| t.iter().sum::<f64>();
                let (cu, ratio) = c.as_ref().map_or(("-".into(), "-".into()), |c| {
                    (line(&c[i]), format!("{:.2}", sum(&v[i]) / sum(&c[i])))
                });
                println!("| {gate_ty}/{down_ty} | {n} | {} | {cu} | {ratio} |", line(&v[i]));
            }
        }
    }
    leave()
}
