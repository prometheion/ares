// What the two backends run, written once (`include!` in a module per backend, which names the
// backend's types).

use ares_core::{ExpertForm, GgmlType};
use std::time::Instant;

const WARM: usize = 20;
const RUNS: usize = 200;

fn buffer(device: &Device, bytes: &[u8]) -> Result<DeviceBuffer> {
    let b = DeviceBuffer::new(device, (bytes.len() as u64).max(16))?;
    b.write(0, bytes)?;
    Ok(b)
}

fn floats(seed: &mut u64, n: usize, scale: f32) -> Vec<u8> {
    (0..n)
        .flat_map(|_| {
            *seed ^= *seed << 13;
            *seed ^= *seed >> 7;
            *seed ^= *seed << 17;
            (((*seed >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 2.0 * scale).to_le_bytes()
        })
        .collect()
}

/// Bytes of `n` blocks of `ty` with small finite f16 scales at the start of every block.
fn blocks(seed: &mut u64, ty: GgmlType, n: usize) -> Vec<u8> {
    let size = ty.block_bytes() as usize;
    let mut out: Vec<u8> = floats(seed, (n * size).div_ceil(4), 1.0).into_iter().take(n * size).collect();
    for block in out.chunks_mut(size) {
        block[0..2].copy_from_slice(&0x2000u16.to_le_bytes());
    }
    out
}

/// The mean time of `f` in microseconds.
fn time(stream: &Stream, mut f: impl FnMut() -> Result<()>) -> Result<f64> {
    for _ in 0..WARM {
        f()?;
    }
    stream.synchronize()?;
    let start = Instant::now();
    for _ in 0..RUNS {
        f()?;
    }
    stream.synchronize()?;
    Ok(start.elapsed().as_secs_f64() * 1e6 / RUNS as f64)
}

pub fn times(ordinal: u32) -> Result<Vec<(String, f64)>> {
    let device = open(ordinal)?;
    let stream = new_stream(&device)?;
    let kernels = Kernels::load(&device)?;
    let experts = ExpertKernels::load(&device)?;
    let q4 = Q4Kernels::load(&device)?;
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut out = Vec::new();

    // The router and the experts.
    let shape = ExpertShape {
        n_embd: 2560,
        n_ff: 640,
        n_experts: 512,
        top_k: 10,
        gate_ty: GgmlType::IQ2_XXS,
        down_ty: GgmlType::Q2_0,
        form: ExpertForm::PLAIN,
    };
    let router = buffer(&device, &floats(&mut seed, 512 * 2560, 0.05))?;
    let slots = 80u32;
    let slot_bytes = shape.slot_bytes().unwrap();
    let pool = DeviceBuffer::new(&device, u64::from(slots) * slot_bytes)?;
    let gate = blocks(&mut seed, GgmlType::IQ2_XXS, 640 * 2560 / 256);
    let down = blocks(&mut seed, GgmlType::Q2_0, (2560 * 640 / GgmlType::Q2_0.block_values()) as usize);
    for s in 0..u64::from(slots) {
        pool.write(s * slot_bytes, &gate)?;
        pool.write(s * slot_bytes + shape.up_offset().unwrap(), &gate)?;
        pool.write(s * slot_bytes + shape.down_offset().unwrap(), &down)?;
    }
    let table: Vec<u8> = (0..512u32).flat_map(|e| ((e % slots) as i32).to_le_bytes()).collect();
    let table = buffer(&device, &table)?;
    for rows in [1u32, 8] {
        let x = buffer(&device, &floats(&mut seed, (2560 * rows) as usize, 2.0))?;
        let act = DeviceBuffer::new(&device, Kernels::quantized_activation_bytes(2560, rows))?;
        let logits = DeviceBuffer::new(&device, shape.logits_bytes(rows))?;
        let record = DeviceBuffer::new(&device, shape.record_bytes(rows))?;
        let hidden = DeviceBuffer::new(&device, shape.hidden_bytes(rows))?;
        let y = DeviceBuffer::new(&device, 4 * 2560 * u64::from(rows))?;
        // SAFETY: the buffers were sized for this shape and number of rows, and every expert has
        // a slot of the pool.
        unsafe {
            kernels.quantize_activations(&stream, x.ptr(), act.ptr(), 2560, rows)?;
            let route = || {
                experts.route(&stream, &shape, router.ptr(), None, act.ptr(), logits.ptr(), table.ptr(), record.ptr(), rows, 1)
            };
            out.push((format!("router and top-10 of 512, {rows} rows"), time(&stream, route)?));
            route()?;
            let compute = || {
                experts.experts(&stream, &shape, pool.ptr(), table.ptr(), None, record.ptr(), act.ptr(), hidden.ptr(), y.ptr(), None, rows, None)
            };
            out.push((format!("experts IQ2_XXS / Q2_0 2560 x 640, {rows} rows"), time(&stream, compute)?));
        }
    }

    // The stream mixer: the norm of a read, the gated mean, a product of a mixer in Q8_0.
    for rows in [1u32, 8] {
        let (hc, n) = (4u32, 2560u32);
        let r = buffer(&device, &floats(&mut seed, (rows * hc * n) as usize, 1.0))?;
        let norm = buffer(&device, &floats(&mut seed, (hc * n) as usize, 1.0))?;
        let xn = DeviceBuffer::new(&device, 4 * u64::from(rows * hc * n))?;
        let gate = buffer(&device, &floats(&mut seed, (rows * hc * n) as usize, 1.0))?;
        let act = DeviceBuffer::new(&device, Kernels::quantized_activation_bytes(n, rows))?;
        let wide_act = DeviceBuffer::new(&device, Kernels::quantized_activation_bytes(hc * n, rows))?;
        let mixer = buffer(&device, &blocks(&mut seed, GgmlType::Q8_0, (320 * hc * n / 32) as usize))?;
        let low = DeviceBuffer::new(&device, 4 * 320 * u64::from(rows))?;
        // SAFETY: as above.
        unsafe {
            let norm_f = || q4.stream_norm(&stream, r.ptr(), norm.ptr(), xn.ptr(), rows, hc, n, 1e-6);
            out.push((format!("stream norm 4 x 2560, {rows} rows"), time(&stream, norm_f)?));
            let mix = || q4.mix_quant(&stream, xn.ptr(), gate.ptr(), act.ptr(), rows, hc, n);
            out.push((format!("gated mean 4 x 2560, {rows} rows"), time(&stream, mix)?));
            kernels.quantize_activations(&stream, r.ptr(), wide_act.ptr(), hc * n, rows)?;
            let product = || {
                kernels.matvec_exact(&stream, GgmlType::Q8_0, mixer.ptr(), wide_act.ptr(), low.ptr(), hc * n, 320, rows)
            };
            out.push((format!("exact product Q8_0 10240 -> 320, {rows} rows"), time(&stream, product)?));
        }
    }

    // The indexer's scores and selection for rows that see `cells` cells: a decode step's and a
    // prompt's, of Qwen4's blocks of four and of single cells.
    for (block, cells, n) in [
        (4, 8192u32, 1u32), (4, 262_144, 1), (4, 262_144, 4), (4, 262_144, 64), (4, 1 << 20, 1),
        (4, 1 << 20, 4), (1, 131_072, 1), (1, 131_072, 4), (1, 1 << 20, 1),
    ] {
        let ishape = IndexerShape { n_head: 4, key_dim: 128, block, top_k: 2048, rope_dim: 64 };
        let rows: Vec<AttnRow> = (0..n)
            .map(|i| AttnRow { table: 0, pos: cells - n + i, slot_base: 0, n_slots: 0 })
            .collect();
        let rows = buffer(&device, &AttnRow::to_bytes(&rows))?;
        let entries = cells.div_ceil(128);
        let key_table: Vec<u8> = (0..entries).flat_map(|e| e.to_le_bytes()).collect();
        let key_table = buffer(&device, &key_table)?;
        let max_blocks = cells / block;
        let key_pool = buffer(&device, &floats(&mut seed, (max_blocks * 128) as usize, 1.0))?;
        let u = buffer(&device, &floats(&mut seed, (n * 4 * 128) as usize, 1.0))?;
        let scores = DeviceBuffer::new(&device, 4 * u64::from(n) * u64::from(max_blocks))?;
        let cap = ishape.max_ranges(0) + 8;
        let lists = DeviceBuffer::new(&device, 12 * u64::from(n) * u64::from(cap))?;
        let counts = DeviceBuffer::new(&device, 16 * u64::from(n))?;
        let what = format!("{n} rows of {cells} cells in blocks of {block}");
        // SAFETY: as above.
        unsafe {
            let score = || {
                q4.block_scores(&stream, ishape, KeyFormat::F32, rows.ptr(), u.ptr(), None, key_table.ptr(), key_pool.ptr(), scores.ptr(), 0, n, max_blocks)
            };
            out.push((format!("block scores, {what}"), time(&stream, score)?));
            score()?;
            // It uses the scores of long rows up; what it reads then takes as long to pick from.
            let select = || {
                q4.select(&stream, ishape, SelectionRule::CellBudget, rows.ptr(), scores.ptr(), None, lists.ptr(), counts.ptr(), 0, n, max_blocks, cap)
            };
            out.push((format!("selection, {what}"), time(&stream, select)?));
        }
    }
    Ok(out)
}
