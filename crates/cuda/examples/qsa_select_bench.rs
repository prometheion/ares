//! Times the indexer's block scores and selection (`Q4Kernels::block_scores`,
//! `Q4Kernels::select`) for the rows of one sequence at a few lengths, as a decode step runs them
//! in each attention layer: the scores of the rows' window, then their selection. In
//! microseconds per layer: the scores alone, the selection alone, and the pair.
//!
//! A step reads the pooled keys of each attention layer once, and a layer's keys are larger
//! than an L2 cache at long contexts, so the launches walk `--layers` key pools of their own.
//! The selection reads the scores the launch before wrote, as in a step (and uses them up: the
//! selection alone is timed after an untimed burst of scores). The launches are timed
//! in bursts back to back on one stream, and the fastest burst counts.
//!
//! ```sh
//! cargo run --release -p ares-cuda --example qsa_select_bench -- \
//!     [--device N] [--cells 131072,393216,786432] [--rows 1,4] [--shape 4x128] \
//!     [--top-k 2048] [--layers 10] [--keys f32|f16]
//! ```
//!
//! `--shape` is the indexer's query heads and key values (the 35B's 4 x 128 by default;
//! transformers' default for a dense Qwen4 is 16 x 256). The rows are the last cells of the
//! sequence. `--keys` is the format of the pooled keys (f16, as the server serves them, unless
//! given).

use ares_cuda::{
    AttnRow, Device, DeviceBuffer, Event, IndexerShape, KeyFormat, Q4Kernels, Result,
    SelectionRule, Stream, Wait, devices,
};
use ares_testing::Rng;

const ROUNDS: usize = 8;

fn main() -> Result<()> {
    let mut cells = vec![131_072u32, 393_216, 786_432];
    let mut rows = vec![1u32, 4];
    let mut only_device: Option<u32> = None;
    let mut shape = (4u32, 128u32);
    let mut top_k = 2048u32;
    let mut layers = 10usize;
    let mut keys = KeyFormat::F16;
    let mut args = std::env::args().skip(1);
    let list = |value: String| -> Vec<u32> {
        value.split(',').map(|v| v.parse().expect("a list of numbers")).collect()
    };
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--cells" => cells = list(args.next().expect("--cells needs a value")),
            "--rows" => rows = list(args.next().expect("--rows needs a value")),
            "--device" => {
                only_device = Some(args.next().expect("--device").parse().expect("--device"))
            }
            "--top-k" => top_k = args.next().expect("--top-k").parse().expect("--top-k"),
            "--layers" => layers = args.next().expect("--layers").parse().expect("--layers"),
            "--keys" => {
                keys = match args.next().expect("--keys needs a value").as_str() {
                    "f32" => KeyFormat::F32,
                    "f16" => KeyFormat::F16,
                    other => panic!("--keys {other}: f32 or f16"),
                }
            }
            "--shape" => {
                let value = args.next().expect("--shape needs a value");
                let v: Vec<u32> = value.split('x').map(|v| v.parse().expect("--shape")).collect();
                shape = (v[0], v[1]);
            }
            other => panic!("unknown argument {other}"),
        }
    }
    let shape = IndexerShape { n_head: shape.0, key_dim: shape.1, block: 4, top_k, rope_dim: 64 };
    for info in devices()?.into_iter().filter(|i| only_device.is_none_or(|d| d == i.ordinal)) {
        let device = Device::open(info.ordinal, Wait::Spin)?;
        let kernels = Q4Kernels::load(&device)?;
        println!(
            "CUDA{} {} ({} multiprocessors), {} heads of {}, top_k {top_k}, {layers} layers, keys \
             {keys:?}",
            info.ordinal, info.name, info.multiprocessors, shape.n_head, shape.key_dim
        );
        for &n in &cells {
            bench(&device, &kernels, shape, keys, n, &rows, layers)?;
        }
    }
    Ok(())
}

/// The values as f16, in a buffer of the device: a pool of f16 keys, whose slots are half those
/// of f32 keys.
fn halves(device: &Device, values: &[f32]) -> Result<DeviceBuffer> {
    let bytes: Vec<u8> =
        values.iter().flat_map(|v| ares_quant::f32_to_f16(*v).to_le_bytes()).collect();
    let buffer = DeviceBuffer::new(device, bytes.len() as u64)?;
    buffer.write(0, &bytes)?;
    Ok(buffer)
}

fn floats(device: &Device, values: &[f32]) -> Result<DeviceBuffer> {
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    let buffer = DeviceBuffer::new(device, bytes.len() as u64)?;
    buffer.write(0, &bytes)?;
    Ok(buffer)
}

fn bench(
    device: &Device,
    kernels: &Q4Kernels,
    shape: IndexerShape,
    keys: KeyFormat,
    cells: u32,
    rows: &[u32],
    layers: usize,
) -> Result<()> {
    let stream = Stream::new(device, 0)?;
    let mut rng = Rng(0x5e1e_c7ed_0000_0001 ^ u64::from(cells));
    let (id, block) = (shape.key_dim as usize, shape.block as usize);
    let n_blocks = cells as usize / block;
    let entries = (cells as usize).div_ceil(128);
    let slot_bytes = shape.key_slot_bytes(KeyFormat::F32) as usize;
    let half = matches!(keys, KeyFormat::F16);
    // One key pool per layer, its slots in order; keys of a spread of norms, so that the scores
    // spread as a model's do.
    let mut pools = Vec::new();
    for _ in 0..layers {
        let mut pool = vec![0f32; entries * slot_bytes / 4];
        for j in 0..n_blocks {
            let scale = 0.2 + rng.unit().abs() * 2.0;
            for v in &mut pool[j * id..(j + 1) * id] {
                *v = rng.unit() * scale;
            }
        }
        pools.push(if half { halves(device, &pool)? } else { floats(device, &pool)? });
    }
    let slots: Vec<u32> = (0..entries as u32).collect();
    let table_bytes: Vec<u8> = slots.iter().flat_map(|v| v.to_le_bytes()).collect();
    let table = DeviceBuffer::new(device, table_bytes.len() as u64)?;
    table.write(0, &table_bytes)?;
    let max_rows = rows.iter().copied().max().unwrap_or(1);
    let u: Vec<f32> = (0..max_rows as usize * (shape.n_head * shape.key_dim) as usize)
        .map(|_| rng.unit())
        .collect();
    let u = floats(device, &u)?;
    let stride = n_blocks as u32 + 1;
    let scores: Vec<DeviceBuffer> = (0..layers)
        .map(|_| DeviceBuffer::new(device, u64::from(max_rows) * u64::from(stride) * 4))
        .collect::<Result<_>>()?;
    let cap = shape.max_ranges(0);
    let lists = DeviceBuffer::new(device, u64::from(max_rows) * u64::from(cap) * 12)?;
    let counts = DeviceBuffer::new(device, u64::from(max_rows) * 16)?;
    let (start, end) = (Event::timed(device)?, Event::timed(device)?);
    for &n_rows in rows {
        let attn_rows: Vec<AttnRow> = (0..n_rows)
            .map(|i| AttnRow { table: 0, pos: cells - n_rows + i, slot_base: 0, n_slots: 0 })
            .collect();
        let attn = DeviceBuffer::new(device, (attn_rows.len() * 16) as u64)?;
        attn.write(0, &AttnRow::to_bytes(&attn_rows))?;
        let launch = |which: u32, layer: usize| -> Result<()> {
            // SAFETY: every buffer is of this device and sized for `max_rows` rows of this
            // sequence; the key table names a slot of the pool for every block.
            unsafe {
                if which & 1 != 0 {
                    kernels.block_scores(
                        &stream,
                        shape,
                        keys,
                        attn.ptr(),
                        u.ptr(),
                        table.ptr(),
                        pools[layer].ptr(),
                        scores[layer].ptr(),
                        0,
                        n_rows,
                        stride,
                    )?;
                }
                if which & 2 != 0 {
                    kernels.select(
                        &stream,
                        shape,
                        SelectionRule::CellBudget,
                        attn.ptr(),
                        scores[layer].ptr(),
                        None,
                        lists.ptr(),
                        counts.ptr(),
                        0,
                        n_rows,
                        stride,
                        cap,
                    )?;
                }
            }
            Ok(())
        };
        let mut best = [f32::INFINITY; 3];
        for round in 0..=ROUNDS {
            for (k, best) in best.iter_mut().enumerate() {
                // The selection uses its scores up (the chunks of long rows): the layers are
                // scored again before a burst of selections alone.
                if k == 1 {
                    for layer in 0..layers {
                        launch(1, layer)?;
                    }
                }
                start.record(&stream)?;
                for layer in 0..layers {
                    launch(k as u32 + 1, layer)?;
                }
                end.record(&stream)?;
                end.synchronize()?;
                if round > 0 {
                    *best = best.min(end.elapsed_ms_since(&start)? / layers as f32);
                }
            }
        }
        println!(
            "  {cells} cells, {n_rows} rows: scores {:>8.1} us | select {:>8.1} us | both {:>8.1} us",
            best[0] * 1e3,
            best[1] * 1e3,
            best[2] * 1e3
        );
    }
    Ok(())
}
