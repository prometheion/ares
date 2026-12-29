//! Times one attention layer of a short sliding-window prompt step, planned with
//! `Planner::sliding` (prompt tiles with the sliding mask) against the per-row sparse plan it
//! replaces and the per-row plan of rows that must have the bits of the row alone
//! (`Planner::sparse_alone`: decode rows and the rows of a draft window), at Muse Glimmer's
//! geometry: head size 128, 2 KV heads, 16 query heads a KV head, window 2048, Q8 K and V, as
//! many layer pools (8 at least) as make the reads of a run pass twice the card's L2, so that
//! they come from memory and not the cache. Events time `AttentionKernels::attend` after a
//! 350 ms warm-up.
//!
//! ```sh
//! cargo run --release -p ares-cuda --example sliding_bench -- \
//!     [--rows 52] [--pos 2048] [--window 2048] [--iters 200] [--device N]
//! ```
//!
//! Run it under `flock` when other work shares the GPUs.
#![allow(clippy::undocumented_unsafe_blocks)]

use std::time::Instant;

use ares_cuda::{
    AttendBuffers, AttentionKernels, CacheFormat, CacheGeometry, Device, DeviceBuffer, DevicePtr,
    Event, Planner, Result, Stream, Wait, devices,
};

const D: usize = 128;
const CONVERTED_BIT: u32 = 0x8000_0000;
const TILE: usize = 128;

fn upload(device: &Device, bytes: &[u8]) -> Result<DeviceBuffer> {
    let buffer = DeviceBuffer::new(device, bytes.len().max(16) as u64)?;
    buffer.write(0, bytes)?;
    Ok(buffer)
}

fn zeroed(device: &Device, len: u64) -> Result<DeviceBuffer> {
    let buffer = DeviceBuffer::new(device, len.max(16))?;
    buffer.write(0, &vec![0u8; len.max(16) as usize])?;
    Ok(buffer)
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let arg =
        |flag: &str| args.iter().position(|a| a == flag).and_then(|i| args.get(i + 1)).cloned();
    let rows: u32 = arg("--rows").map_or(52, |x| x.parse().unwrap());
    let pos0: u32 = arg("--pos").map_or(2048, |x| x.parse().unwrap());
    let window: u32 = arg("--window").map_or(2048, |x| x.parse().unwrap());
    let iters: usize = arg("--iters").map_or(200, |x| x.parse().unwrap());
    let only = arg("--device").map(|x| x.parse::<u32>().unwrap());
    let geo = CacheGeometry {
        k: CacheFormat::Q8,
        v: CacheFormat::Q8,
        head_dim: D as u32,
        kv_heads: 2,
        kv_total: 2,
        first_kv_head: 0,
        q_per_kv: 16,
    };
    let need = (pos0 + rows).div_ceil(TILE as u32) as usize;
    let entries: Vec<u32> = (0..need as u32).map(|e| e | CONVERTED_BIT).collect();
    let entries_bytes: Vec<u8> = entries.iter().flat_map(|e| e.to_le_bytes()).collect();
    for info in devices()? {
        if only.is_some_and(|d| d != info.ordinal) {
            continue;
        }
        let device = Device::open(info.ordinal, Wait::Block)?;
        let kernels = AttentionKernels::load(&device)?;
        let stream = Stream::new(&device, 0)?;
        let table = upload(&device, &entries_bytes)?;
        let total = (geo.kv_total * geo.q_per_kv) as usize;
        let values = rows as usize * total * D;
        let q: Vec<u8> =
            (0..values).flat_map(|i| (0.01 + (i % 7) as f32 * 0.001).to_le_bytes()).collect();
        let q_dev = upload(&device, &q)?;
        let out_dev = zeroed(&device, values as u64 * 4)?;
        let exact = zeroed(&device, 16)?;
        let entry_bytes = geo.converted_entry_bytes();
        let layer_bytes = u64::from(need as u32 + 2) * entry_bytes;
        let pools = (2 * u64::from(info.l2_cache_bytes)).div_ceil(layer_bytes).max(8) as usize;
        let layers: Vec<DeviceBuffer> =
            (0..pools).map(|_| zeroed(&device, layer_bytes)).collect::<Result<_>>()?;
        println!(
            "device {} {} ({} SMs, L2 {} MiB, {pools} layer pools of {} KiB)",
            info.ordinal,
            info.name,
            info.multiprocessors,
            info.l2_cache_bytes >> 20,
            layer_bytes >> 10
        );
        for mode in ["sliding", "sparse", "sparse alone"] {
            let mut planner = Planner::new(geo, kernels.plan_config(), rows);
            if mode == "sliding" {
                planner.sliding(0, &entries, 0, rows, pos0, window);
            } else {
                for i in 0..rows {
                    let pos = pos0 + i;
                    let range = (pos + 1).saturating_sub(window)..pos + 1;
                    let ranges = std::slice::from_ref(&range);
                    if mode == "sparse" {
                        planner.sparse(0, &entries, i, pos, ranges);
                    } else {
                        // The rows of a draft window and a decode row: the pieces and the kernel
                        // of the row alone, whatever else the step holds.
                        planner.sparse_alone(0, &entries, i, pos, ranges, None);
                    }
                }
            }
            let plan = planner.finish();
            let scratch = zeroed(&device, plan.state_bytes(&geo))?;
            let buffers = plan.upload(&device)?;
            let launch = |layer: &DeviceBuffer| -> Result<()> {
                let args = AttendBuffers {
                    tables: table.ptr(),
                    exact_pool: exact.ptr(),
                    converted_pool: layer.ptr(),
                    far_pool: DevicePtr::NULL,
                    far_in_host: false,
                    far_map: DevicePtr::NULL,
                    far_blocks: DevicePtr::NULL,
                    q: q_dev.ptr(),
                    gate: None,
                    out: out_dev.ptr(),
                    scratch: scratch.ptr(),
                };
                // SAFETY: buffers sized from the plan and geometry.
                unsafe { kernels.attend(&stream, &geo, &buffers, &args, 1.0 / (D as f32).sqrt()) }
            };
            let warm = Instant::now();
            let mut i = 0;
            while warm.elapsed().as_millis() < 350 {
                for _ in 0..4 {
                    launch(&layers[i % layers.len()])?;
                    i += 1;
                }
                stream.synchronize()?;
            }
            let (start, stop) = (Event::timed(&device)?, Event::timed(&device)?);
            start.record(&stream)?;
            for i in 0..iters {
                launch(&layers[i % layers.len()])?;
            }
            stop.record(&stream)?;
            stop.synchronize()?;
            let us = f64::from(stop.elapsed_ms_since(&start)?) * 1000.0 / iters as f64;
            let groups = plan.groups.len();
            println!(
                "  {mode}: items {} groups {} state {} B: {:.1} us a layer, {:.2} ms for 39 sliding layers",
                plan.items.len(),
                groups,
                plan.state_bytes(&geo),
                us,
                us * 39.0 / 1000.0
            );
        }
    }
    Ok(())
}
