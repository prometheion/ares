//! Times the attention of a prompt's rows past the dense limit of a model with an indexer: each row
//! reads the 2048 cells it picked, a row a block (`AttentionKernels::attend`) against tiles of rows
//! over the union of their picks (`Plan::read_together`, `AttentionKernels::attend_together`).
//!
//! The shape is Qwen4-35B-A3B's (`--heads 2 --g 8`; Flash-Next: `--g 12`), K and V in `q8`, 512 rows
//! of one sequence. How much rows share decides the result, so the picks follow what was measured
//! on real text (docs/dev/experiments/prompt-attention.md): rows side by side differ in a third of
//! their blocks at 16K cells. K and V cycle over `--layers` pools, as a model's layers do. `--keep N`
//! cuts each row to its first `N` ranges, which shows what a row costs beside its cells.
//!
//! ```sh
//! cargo run --release -p ares-cuda --example picked_attention_bench -- \
//!     [--cells 4096,8192,16384,65536] [--rows 512] [--heads 2] [--g 8] [--format q8|f16] \
//!     [--device N] [--iters N] [--layers 4] [--most 65535] [--slots 1024] \
//!     [--keep N] [--check]
//! ```
use std::ops::Range;
use std::time::Instant;

use ares_cuda::{
    AttendBuffers, AttentionKernels, AttnItem, AttnRow, AttnShape, CacheFormat, CacheGeometry,
    Device, DeviceBuffer, DevicePtr, Event, Plan, Result, Stream, Wait, devices,
};

#[path = "../tests/common/mod.rs"]
mod common;
use common::Rng;

const TILE: usize = 128;
const CONVERTED: u32 = 0x8000_0000;
const D: usize = 256;

fn bytes_of<T: Copy>(values: &[T], f: impl Fn(T) -> [u8; 4]) -> Vec<u8> {
    values.iter().flat_map(|v| f(*v)).collect()
}

fn upload(device: &Device, bytes: &[u8]) -> Result<DeviceBuffer> {
    let buffer = DeviceBuffer::new(device, bytes.len().max(16) as u64)?;
    buffer.write(0, bytes)?;
    Ok(buffer)
}

/// The cells each row of a step reads, and its position.
type Picks = Vec<(u32, Vec<Range<u32>>)>;

/// Rows `cells - rows ..` that share picks as real rows do: each keeps its neighbour's blocks but for
/// some it draws anew, half of them among blocks all rows like.
fn synthetic(cells: usize, rows: usize) -> Picks {
    let mut rng = Rng(5);
    let blocks = (cells - rows) / 4;
    let want = 512.min(blocks);
    let liked: Vec<u32> = (0..want).map(|_| (rng.next() % blocks as u64) as u32).collect();
    let mut set = std::collections::BTreeSet::new();
    let draw = |set: &mut std::collections::BTreeSet<u32>, rng: &mut Rng| {
        let any = (rng.next() % blocks as u64) as u32;
        let b = if rng.next() % 5 < 3 { liked[any as usize % want] } else { any };
        set.insert(b);
    };
    while set.len() < want {
        draw(&mut set, &mut rng);
    }
    (0..rows)
        .map(|r| {
            let all: Vec<u32> = set.iter().copied().collect();
            for _ in 0..all.len() / 3 {
                set.remove(&all[(rng.next() % all.len() as u64) as usize]);
            }
            while set.len() < want {
                draw(&mut set, &mut rng);
            }
            let mut ranges: Vec<Range<u32>> = Vec::new();
            for &b in &set {
                match ranges.last_mut() {
                    Some(last) if last.end == 4 * b => last.end += 4,
                    _ => ranges.push(4 * b..4 * b + 4),
                }
            }
            ((cells - rows + r) as u32, ranges)
        })
        .collect()
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let arg =
        |flag: &str| args.iter().position(|a| a == flag).and_then(|i| args.get(i + 1)).cloned();
    let number = |flag: &str, default: usize| arg(flag).map_or(default, |x| x.parse().unwrap());
    let cells: Vec<usize> = arg("--cells")
        .unwrap_or_else(|| "4096,8192,16384,65536".into())
        .split(',')
        .map(|x| x.parse().unwrap())
        .collect();
    let (rows, heads, g) = (number("--rows", 512), number("--heads", 2), number("--g", 8));
    let (iters, layers) = (number("--iters", 20), number("--layers", 4));
    let most = number("--most", 65535) as u32;
    let only = arg("--device").map(|d| d.parse::<u32>().unwrap());
    let format = match arg("--format").as_deref() {
        None | Some("q8") => CacheFormat::Q8,
        Some("f16") => CacheFormat::F16,
        Some(other) => panic!("--format takes q8 or f16, not {other}"),
    };
    let check = args.iter().any(|a| a == "--check");
    let steps: Vec<(usize, Picks)> = cells.iter().map(|&c| (c, synthetic(c, rows))).collect();
    let geo = CacheGeometry {
        k: format,
        v: format,
        head_dim: D as u32,
        kv_heads: heads as u32,
        kv_total: heads as u32,
        first_kv_head: 0,
        q_per_kv: g as u32,
    };
    for info in devices()? {
        if only.is_some_and(|d| d != info.ordinal) {
            continue;
        }
        let device = Device::open(info.ordinal, Wait::Block)?;
        let kernels = AttentionKernels::load(&device)?.with_union_share(most);
        let stream = Stream::new(&device, 0)?;
        let mut measured = kernels.clone();
        measured.measure_together(&geo)?;
        let share = measured.union_share().map_or(0.0, |share| f64::from(share) / 2.56);
        println!("\n## {}: together up to {share:.0} % of the rows' cells\n", info.name);
        println!(
            "| cells | rows | union of 16 / a row's | alone, us | together, us | pieces of a tile | \
             alone / together | largest difference |"
        );
        println!("| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |");
        for (len, picks) in &steps {
            let (len, n) = (*len, picks.len().min(rows));
            let keep = number("--keep", usize::MAX);
            let picks = &picks[..n];
            let tiles = len.div_ceil(TILE);
            let table: Vec<u32> = (0..tiles as u32).map(|t| t | CONVERTED).collect();
            let table_dev = upload(&device, &bytes_of(&table, u32::to_le_bytes))?;
            let mut rng = Rng(99);
            let step = 4096usize.min(len);
            let values: Vec<f32> = (0..step * heads * D).map(|_| rng.normal()).collect();
            let k = upload(&device, &bytes_of(&values, f32::to_le_bytes))?;
            let values: Vec<f32> = (0..step * heads * D).map(|_| rng.normal()).collect();
            let v = upload(&device, &bytes_of(&values, f32::to_le_bytes))?;
            let status = upload(&device, &[0u8; 16])?;
            let mut pools = Vec::new();
            for _ in 0..layers {
                let pool = DeviceBuffer::new(&device, tiles as u64 * geo.converted_entry_bytes())?;
                for at in (0..len).step_by(step) {
                    let n = step.min(len - at);
                    let rows: Vec<AttnRow> = (at..at + n)
                        .map(|p| AttnRow { table: 0, pos: p as u32, slot_base: 0, n_slots: 0 })
                        .collect();
                    let rows = upload(&device, &AttnRow::to_bytes(&rows))?;
                    // SAFETY: the pool has an entry for every tile the rows name.
                    unsafe {
                        kernels.append(
                            &stream,
                            &geo,
                            rows.ptr(),
                            n as u32,
                            k.ptr(),
                            v.ptr(),
                            table_dev.ptr(),
                            DevicePtr::NULL,
                            pool.ptr(),
                            DevicePtr::NULL,
                            DevicePtr::NULL,
                            status.ptr(),
                        )?;
                    }
                    stream.synchronize()?;
                }
                pools.push(pool);
            }
            // The plan as the selection and its hand-over leave it: a piece a row.
            let mut plan = Plan {
                rows: picks
                    .iter()
                    .enumerate()
                    .map(|(r, (pos, _))| AttnRow {
                        table: 0,
                        pos: *pos,
                        slot_base: r as u32,
                        n_slots: 1,
                    })
                    .collect(),
                row_ids: (0..n as u32).collect(),
                state_slots: n as u32,
                needs_merge: true,
                ..Plan::default()
            };
            for (r, (_, ranges)) in picks.iter().enumerate() {
                let (off, mut total) = (plan.ranges.len() as u32, 0);
                for range in ranges.iter().take(keep) {
                    plan.ranges.extend([range.start, range.end, total]);
                    total += range.end - range.start;
                }
                for kv_head in 0..heads as u32 {
                    plan.items.push(AttnItem {
                        row0: r as u32,
                        n_rows: 1,
                        kv_head,
                        ranges_off: off,
                        n_ranges: ranges.len().min(keep) as u32,
                        total,
                        flags: 1,
                        ..AttnItem::default()
                    });
                }
            }
            plan.groups.push((AttnShape::for_vecs(g as u32), 0..plan.items.len()));
            let share = {
                let units = |rows: &[(u32, Vec<Range<u32>>)]| {
                    let all = rows
                        .iter()
                        .flat_map(|(_, l)| l.iter().flat_map(|r| r.start / 4..r.end.div_ceil(4)));
                    all.collect::<std::collections::HashSet<u32>>().len() as f64
                };
                let (tiled, own): (f64, f64) = picks
                    .chunks(16)
                    .map(|t| (units(t), units(&t[..1])))
                    .fold((0., 0.), |a, b| (a.0 + b.0, a.1 + b.1));
                tiled / own
            };
            let mut tiled = plan.clone();
            let blocks = kernels.plan_config().prompt_blocks;
            tiled.read_together(
                &geo,
                std::slice::from_ref(&(0..n as u32)),
                blocks,
                number("--slots", 1024) as u64,
            );
            let q_len = n * heads * g * D;
            // Queries large enough for a softmax with some weight on few cells.
            let q: Vec<f32> = (0..q_len).map(|_| rng.normal() * 2.0).collect();
            let q = upload(&device, &bytes_of(&q, f32::to_le_bytes))?;
            let room = DeviceBuffer::new(&device, 256 * len as u64)?;
            let mut outs = Vec::new();
            let mut times = Vec::new();
            for (plan, together) in [(&plan, false), (&tiled, true)] {
                let buffers = plan.upload(&device)?;
                let out = DeviceBuffer::new(&device, (q_len * 4) as u64)?;
                let scratch = DeviceBuffer::new(&device, plan.state_bytes(&geo).max(16))?;
                let launch = |i: usize| -> Result<()> {
                    let args = AttendBuffers {
                        tables: table_dev.ptr(),
                        exact_pool: DevicePtr::NULL,
                        converted_pool: pools[i % layers].ptr(),
                        far_pool: DevicePtr::NULL,
                        far_in_host: false,
                        far_map: DevicePtr::NULL,
                        far_blocks: DevicePtr::NULL,
                        q: q.ptr(),
                        gate: None,
                        out: out.ptr(),
                        scratch: scratch.ptr(),
                    };
                    let scale = 1.0 / (D as f32).sqrt();
                    // SAFETY: the plan names the sequence's cells; the buffers have its sizes.
                    unsafe {
                        if together {
                            kernels.attend_together(
                                &stream,
                                &geo,
                                &buffers,
                                &args,
                                scale,
                                (room.ptr(), room.len()),
                            )?;
                        }
                        kernels.attend(&stream, &geo, &buffers, &args, scale)
                    }
                };
                let warm = Instant::now();
                while warm.elapsed().as_millis() < 300 {
                    (0..4).try_for_each(launch)?;
                    stream.synchronize()?;
                }
                let (start, stop) = (Event::timed(&device)?, Event::timed(&device)?);
                start.record(&stream)?;
                (0..iters).try_for_each(launch)?;
                stop.record(&stream)?;
                stop.synchronize()?;
                times.push(f64::from(stop.elapsed_ms_since(&start)?) * 1000.0 / iters as f64);
                launch(0)?;
                stream.synchronize()?;
                if check {
                    let mut bytes = vec![0u8; q_len * 4];
                    out.read(0, &mut bytes)?;
                    outs.push(
                        bytes
                            .as_chunks::<4>()
                            .0
                            .iter()
                            .map(|b| f32::from_le_bytes(*b))
                            .collect::<Vec<f32>>(),
                    );
                }
            }
            // Relative to the largest element of each query head's output.
            let worst = if check {
                let d = outs[0].chunks(D).zip(outs[1].chunks(D)).map(|(a, b)| {
                    let most = a.iter().fold(0f32, |m, x| m.max(x.abs()));
                    a.iter().zip(b).fold(0f32, |m, (x, y)| {
                        if (x - y).is_nan() { f32::INFINITY } else { m.max((x - y).abs()) }
                    }) / most
                });
                format!("{:.1e}", d.fold(0f32, f32::max))
            } else {
                "-".into()
            };
            println!(
                "| {len} | {n} | {share:.2} | {:.0} | {:.0} | {} | {:.2} | {worst} |",
                times[0],
                times[1],
                tiled.union.as_ref().map_or(0, |u| u.pieces),
                times[0] / times[1],
            );
        }
    }
    Ok(())
}
