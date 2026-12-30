//! Times an expert computed on the CPU for every weight type: a job of one expert on the
//! engine's worker pool (`LayerJob`, `CpuPool` as the engine places it), with every type once
//! as the type of gate and up (down as Q2_0) and once as the type of down (gate and up as
//! IQ2_S), next to the types that have kernels written for them; then the pairs of types of
//! the Flash-Next files, of Mistral 5 Nano and of the six other types of 32 values a block as
//! gate, on the pool and on one thread alone.
//!
//! The layer has the widths of Qwen3.8-Flash-Next (2560 and 640; 768 for a type of down whose
//! block does not divide 640) and of Mistral 5 Nano (768 and 4096, without a gate). A job is
//! timed from its creation to its last task, which is
//! what the cost model of the store times (`CostModel::record_job`); the experts are 48 that
//! take turns (about 100 MB, more than the caches of a desktop CPU hold), so that a job reads
//! its bytes from memory as the engine's jobs do from the RAM tier.
//!
//! ```sh
//! cargo run --release -p ares-runtime --example expert_cpu_types -- [workers] [pairs|layers|alone|rows]
//! ```
//!
//! Without a number the workers are placed as the engine places them; with one, that many
//! unpinned workers. With `pairs` only the second part runs: the pairs of types of the
//! Flash-Next files, as the pool computes them and as one thread does (the main thread, which
//! runs the job's tasks itself; its time over the job's bytes is the kernels' rate). With
//! `layers` only the third part runs: jobs of several experts of UD-Q3_K_XL's most common
//! pair, as a layer of a decode step has them. With `alone` no pool is made: the pairs of the
//! files on the calling thread only. With `rows` jobs of a wide step: a hundred experts of
//! Mistral 5 Nano with 1 to 256 rows each, in one job of many rows (`RowsJob`) and in the pieces of
//! eight a job of a decode step's kernels takes.

use std::sync::Arc;
use std::time::{Duration, Instant};

use ares_core::{Activation, GgmlType};
use ares_cuda::{ExpertForm, ExpertShape};
use ares_runtime::expert_store::cpu::{
    CpuExpert, CpuPool, Features, LayerJob, MAX_ROWS, Placement, RowsExpert, RowsJob, Topology,
    WideExpert, quantize_activations,
};

/// Bytes of a matrix of `ty` that vary and decode to finite values of moderate size, as the
/// store's own calibration makes them: every byte is below 0x40, which keeps an f16 scale
/// small wherever it lies, and the bytes that hold the exponent of a float or of a block of
/// MXFP4 are set so that no value is subnormal or near it (the products of such weights are
/// subnormal, which a CPU computes many times slower, and no real weight is).
fn fill(ty: GgmlType, len: usize, seed: usize) -> Vec<u8> {
    let mut bytes: Vec<u8> =
        (0..len).map(|i| ((i * 31 + seed * 17) ^ (i >> 7)) as u8 & 0x3f).collect();
    let (width, at, exponent, mask) = match ty {
        GgmlType::F32 => (4, 3, 0x38, 0x07),
        GgmlType::F16 | GgmlType::BF16 => (2, 1, 0x38, 0x07),
        GgmlType::MXFP4 => (ty.block_bytes() as usize, 0, 0x78, 0x03),
        _ => return bytes,
    };
    for value in bytes.chunks_exact_mut(width) {
        value[at] = exponent | (value[at] & mask);
    }
    bytes
}

/// Who runs a job's tasks.
#[derive(Clone, Copy)]
enum Runner<'a> {
    Pool(&'a CpuPool),
    /// The calling thread alone.
    Alone,
}

/// The median time of a job of one expert of `shape` that `rows` rows use, in microseconds.
fn time(runner: Runner<'_>, shape: &ExpertShape, rows: usize) -> Result<f64, String> {
    Ok(time_layer(runner, shape, 1, rows)?.0)
}

/// The median time of a job of `n_experts` experts of `shape` that all `rows` rows use, and
/// the median time to the end of its gate and up products, in microseconds.
fn time_layer(
    runner: Runner<'_>,
    shape: &ExpertShape,
    n_experts: usize,
    rows: usize,
) -> Result<(f64, f64), String> {
    let gate_bytes = shape.pair_bytes().ok_or("gate size")? as usize;
    let down_bytes = shape.down_bytes().ok_or("down size")? as usize;
    let experts: Vec<[Vec<u8>; 3]> = (0..(2 * n_experts).max(48))
        .map(|e| {
            [
                fill(shape.gate_ty, gate_bytes, e),
                fill(shape.gate_ty, gate_bytes, e + 8),
                fill(shape.down_ty, down_bytes, e + 16),
            ]
        })
        .collect();
    let n_in = shape.n_embd as usize;
    let x: Vec<f32> = (0..rows * n_in).map(|i| ((i * 37 % 255) as f32 - 127.0) / 64.0).collect();
    let act = quantize_activations(&x, n_in);
    let features = match runner {
        Runner::Pool(pool) => pool.features(),
        Runner::Alone => Features::detect(),
    };
    let (mut times, mut gate_up) = (Vec::new(), Vec::new());
    for round in 0..40 {
        let picked: Vec<CpuExpert> = (0..n_experts)
            .map(|e| {
                let m = &experts[(round * n_experts + e) % experts.len()];
                CpuExpert {
                    gate: m[0].as_ptr(),
                    up: m[1].as_ptr(),
                    down: m[2].as_ptr(),
                    rows: (1u32 << rows) - 1,
                    weight: [0.1; MAX_ROWS],
                    factors: [1.0; 3],
                }
            })
            .collect();
        // SAFETY: the matrices have the sizes of the shape and outlive the job, which is
        // waited for below.
        let job = unsafe { LayerJob::new(features, shape, rows, &act, &picked) }
            .map_err(|e| e.to_string())?;
        let job = Arc::new(job);
        match runner {
            Runner::Pool(pool) => pool.submit(Arc::clone(&job)),
            Runner::Alone => job.work(),
        }
        let start = Instant::now();
        while !job.is_done() {
            if start.elapsed() > Duration::from_secs(60) {
                return Err("the workers do not finish a job".into());
            }
            std::hint::spin_loop();
        }
        let sums = job.sums().ok_or("a job without sums")?;
        if !sums.iter().all(|v| v.is_finite()) {
            return Err(format!("{} and {}: a sum is not a number", shape.gate_ty, shape.down_ty));
        }
        // The first rounds wake the workers and warm the tables.
        if let (true, Some(time)) = (round >= 8, job.elapsed()) {
            times.push(time.as_secs_f64() * 1e6);
            gate_up.push(job.gate_up_elapsed().as_secs_f64() * 1e6);
        }
    }
    times.sort_by(f64::total_cmp);
    gate_up.sort_by(f64::total_cmp);
    Ok((times[times.len() / 2], gate_up[gate_up.len() / 2]))
}

/// Jobs of several experts of UD-Q3_K_XL's most common pair of types, as a layer of a decode
/// step has them: the job's time and when its gate and up products ended.
fn layers(pool: &CpuPool) -> Result<(), String> {
    let shape = shape(2560, 640, GgmlType::IQ3_XXS, GgmlType::Q5_0);
    println!("| experts x rows (IQ3_XXS / Q5_0) | job, us | gate and up done, us | per pair, us |");
    println!("| --- | ---: | ---: | ---: |");
    for (n_experts, rows) in [(1, 1), (2, 1), (3, 1), (6, 1), (10, 1), (3, 4), (6, 4), (10, 8)] {
        let (total, gate_up) = time_layer(Runner::Pool(pool), &shape, n_experts, rows)?;
        let pairs = (n_experts * rows) as f64;
        println!("| {n_experts} x {rows} | {total:.0} | {gate_up:.0} | {:.1} |", total / pairs);
    }
    Ok(())
}

fn shape(n_embd: u32, n_ff: u32, gate_ty: GgmlType, down_ty: GgmlType) -> ExpertShape {
    shape_with(n_embd, n_ff, gate_ty, down_ty, ExpertForm::PLAIN)
}

fn shape_with(
    n_embd: u32,
    n_ff: u32,
    gate_ty: GgmlType,
    down_ty: GgmlType,
    form: ExpertForm,
) -> ExpertShape {
    ExpertShape { n_embd, n_ff, n_experts: 64, top_k: 8, gate_ty, down_ty, form }
}

/// The pairs of types the example times: the Flash-Next files' pairs, Mistral 5 Nano's
/// experts and the types of 32 values a block as gate, with Q2_0 down so that the time is the
/// gate kernel's alone.
fn timed_pairs() -> Vec<(&'static str, ExpertShape)> {
    use GgmlType::*;
    let mistral = shape_with(
        768,
        4096,
        MXFP4,
        MXFP4,
        ExpertForm { activation: Activation::SquaredRelu { bound: 16.0 }, ..ExpertForm::PLAIN },
    );
    let gate = |ty| shape(2560, 640, ty, Q2_0);
    vec![
        ("iq3_xxs / q5_0 (UD-Q3_K_XL)", shape(2560, 640, IQ3_XXS, Q5_0)),
        ("iq3_xxs / iq4_nl (UD-Q3_K_XL)", shape(2560, 640, IQ3_XXS, IQ4_NL)),
        ("iq4_xs / iq4_nl (UD-Q3_K_XL)", shape(2560, 640, IQ4_XS, IQ4_NL)),
        ("iq4_xs / q5_0 (UD-Q3_K_XL)", shape(2560, 640, IQ4_XS, Q5_0)),
        ("iq2_s / q5_0 (IQ2_XS)", shape(2560, 640, IQ2_S, Q5_0)),
        ("iq2_s / iq4_nl (IQ2_XS)", shape(2560, 640, IQ2_S, IQ4_NL)),
        ("iq2_s / q2_0 (IQ2_XS)", shape(2560, 640, IQ2_S, Q2_0)),
        ("iq2_xxs / q2_0 (IQ2_XS)", shape(2560, 640, IQ2_XXS, Q2_0)),
        ("iq1_m / q2_0 (IQ2_XS)", shape(2560, 640, IQ1_M, Q2_0)),
        ("q4_K / q5_1 (UD-Q4_K_XL)", shape(2560, 640, Q4_K, Q5_1)),
        ("q4_K / q8_0 (UD-Q4_K_XL)", shape(2560, 640, Q4_K, Q8_0)),
        ("q5_K / q5_1 (UD-Q4_K_XL)", shape(2560, 640, Q5_K, Q5_1)),
        ("q6_K / q8_0 (UD-Q4_K_XL)", shape(2560, 640, Q6_K, Q8_0)),
        ("mxfp4 / mxfp4 (Mistral 5 Nano)", mistral),
        ("q4_0 / q2_0 (gate of 32 values)", gate(Q4_0)),
        ("q4_1 / q2_0 (gate of 32 values)", gate(Q4_1)),
        ("q5_0 / q2_0 (gate of 32 values)", gate(Q5_0)),
        ("q5_1 / q2_0 (gate of 32 values)", gate(Q5_1)),
        ("q8_0 / q2_0 (gate of 32 values)", gate(Q8_0)),
        ("iq4_nl / q2_0 (gate of 32 values)", gate(IQ4_NL)),
        ("mxfp4 / q2_0 (gate of 32 values)", gate(MXFP4)),
    ]
}

/// Every weight type as gate and up and as down, on the pool.
fn every_type(pool: &CpuPool) -> Result<(), String> {
    println!("| type | as | bits a weight | 1 row, us | 2 rows | 4 rows | 8 rows |");
    println!("| --- | --- | ---: | ---: | ---: | ---: | ---: |");
    for ty in ExpertShape::types() {
        let n_ff = if 640 % ty.block_values() == 0 { 640 } else { 768 };
        for (role, shape) in [
            ("gate and up", shape(2560, 640, ty, GgmlType::Q2_0)),
            ("down", shape(2560, n_ff, GgmlType::IQ2_S, ty)),
        ] {
            let bits = 8.0 * f64::from(ty.block_bytes()) / f64::from(ty.block_values());
            let mut line = format!("| {ty} | {role} ({} x {}) | {bits:.2} |", 2560, shape.n_ff);
            for rows in [1, 2, 4, 8] {
                line.push_str(&format!(" {:.0} |", time(Runner::Pool(pool), &shape, rows)?));
            }
            println!("{line}");
        }
    }
    Ok(())
}

/// The pairs of types of the Flash-Next files (UD-Q3_K_XL, IQ2_XS, UD-Q4_K_XL), of Mistral 5
/// Nano and of the types of 32 values a block as gate, on the pool and on one thread; for
/// one thread also the rate over the expert's bytes.
fn file_pairs(pool: &CpuPool) -> Result<(), String> {
    println!(
        "| gate and up / down | pool, 1 row, us | 2 rows | 4 rows | 8 rows | one thread, 1 row, us | GB/s | 8 rows, us |"
    );
    println!("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |");
    for (label, shape) in timed_pairs() {
        let gate = shape.pair_bytes().ok_or("gate size")?;
        let bytes = (2 * gate + shape.down_bytes().ok_or("down size")?) as f64;
        let mut line = format!("| {label} |");
        for rows in [1, 2, 4, 8] {
            line.push_str(&format!(" {:.0} |", time(Runner::Pool(pool), &shape, rows)?));
        }
        let alone = time(Runner::Alone, &shape, 1)?;
        line.push_str(&format!(" {alone:.0} | {:.1} |", bytes / alone / 1e3));
        line.push_str(&format!(" {:.0} |", time(Runner::Alone, &shape, 8)?));
        println!("{line}");
    }
    Ok(())
}

/// The same pairs on the calling thread alone, without a pool: the kernels' rate on one
/// core, and when the gate and up products end.
fn alone() -> Result<(), String> {
    println!(
        "| gate and up / down | one thread, 1 row, us | GB/s | gate and up done, us | 4 rows, us |"
    );
    println!("| --- | ---: | ---: | ---: | ---: |");
    for (label, shape) in timed_pairs() {
        let gate = shape.pair_bytes().ok_or("gate size")?;
        let bytes = (2 * gate + shape.down_bytes().ok_or("down size")?) as f64;
        let (one, gate_up) = time_layer(Runner::Alone, &shape, 1, 1)?;
        let (four, _) = time_layer(Runner::Alone, &shape, 1, 4)?;
        println!("| {label} | {one:.0} | {:.1} | {gate_up:.0} | {four:.0} |", bytes / one / 1e3);
    }
    Ok(())
}

/// A layer of a wide step on the pool: `experts` experts of Mistral 5 Nano that `rows` rows use each.
fn wide_rows(pool: &CpuPool) -> Result<(), String> {
    let shape = timed_pairs().iter().find(|(name, _)| name.contains("Mistral")).ok_or("shape")?.1;
    let n_in = shape.n_embd as usize;
    let (gate, down) = (shape.pair_bytes().ok_or("size")?, shape.down_bytes().ok_or("size")?);
    let experts: Vec<[Vec<u8>; 3]> = (0..100)
        .map(|e| {
            [
                fill(shape.gate_ty, gate as usize, e),
                fill(shape.gate_ty, gate as usize, e + 8),
                fill(shape.down_ty, down as usize, e + 16),
            ]
        })
        .collect();
    println!(
        "| rows an expert | many rows, us an expert | us a pair | in eights, us an expert | us a pair |"
    );
    println!("| ---: | ---: | ---: | ---: | ---: |");
    let n_rows = 1024usize;
    // Small values with a few large ones, so that most hidden values are not above zero.
    let x: Vec<f32> =
        (0..n_rows * n_in).map(|i| (((i * 7919) ^ (i >> 5)) % 255) as f32 / 64.0 - 2.4).collect();
    let act = quantize_activations(&x, n_in);
    for rows in [1usize, 2, 4, 8, 16, 32, 64, 128, 256] {
        let picks: Vec<Vec<(u32, f32)>> = (0..experts.len())
            .map(|e| (0..rows).map(|r| (((r * 3 + e * 11) % n_rows) as u32, 0.1)).collect())
            .collect();
        let (mut wide, mut narrow) = (Vec::new(), Vec::new());
        for round in 0..12 {
            let list: Vec<WideExpert<'_>> = experts
                .iter()
                .zip(&picks)
                .map(|(m, rows)| WideExpert {
                    gate: m[0].as_ptr(),
                    up: m[1].as_ptr(),
                    down: m[2].as_ptr(),
                    rows,
                    factors: [1.0; 3],
                })
                .collect();
            let began = Instant::now();
            // SAFETY: the matrices and the activations are whole and outlive the job.
            let job = unsafe {
                RowsJob::new(pool.features(), &shape, n_rows, &act, &list, pool.workers())
            };
            let job = Arc::new(job.map_err(|e| e.to_string())?);
            pool.submit_rows(Arc::clone(&job));
            while !job.is_done() {
                std::hint::spin_loop();
            }
            if round >= 4 {
                wide.push(began.elapsed().as_secs_f64() * 1e6);
            }
            if round >= 6 || rows > 32 {
                continue;
            }
            let pieces: Vec<RowsExpert> = list
                .iter()
                .flat_map(|e| {
                    e.rows.chunks(MAX_ROWS).map(|rows| RowsExpert {
                        gate: e.gate,
                        up: e.up,
                        down: e.down,
                        rows: rows.to_vec(),
                        factors: [1.0; 3],
                    })
                })
                .collect();
            let began = Instant::now();
            // SAFETY: as above.
            let job =
                unsafe { LayerJob::with_rows(pool.features(), &shape, n_rows, &act, &pieces) };
            let job = Arc::new(job.map_err(|e| e.to_string())?);
            pool.submit(Arc::clone(&job));
            while !job.is_done() {
                std::hint::spin_loop();
            }
            narrow.push(began.elapsed().as_secs_f64() * 1e6);
        }
        let of = |times: &mut Vec<f64>| {
            times.sort_by(f64::total_cmp);
            let expert = times.get(times.len() / 2).copied().unwrap_or(f64::NAN) / 100.0;
            (expert, expert / rows as f64)
        };
        let ((a, b), (c, d)) = (of(&mut wide), of(&mut narrow));
        println!("| {rows} | {a:.1} | {b:.2} | {c:.1} | {d:.2} |");
    }
    Ok(())
}

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.iter().any(|a| a == "alone") {
        return alone();
    }
    let placement = match args.iter().find_map(|a| a.parse().ok()) {
        Some(workers) => Placement::unpinned(workers),
        None => Placement::for_machine(&Topology::read(), 1),
    };
    let pool = CpuPool::new(&placement, Duration::from_millis(50)).map_err(|e| e.to_string())?;
    let load = std::fs::read_to_string("/proc/loadavg").unwrap_or_default();
    println!("{} workers, {:?}; load average {}", pool.workers(), pool.features(), load.trim());
    if args.iter().any(|a| a == "layers") {
        return layers(&pool);
    }
    if args.iter().any(|a| a == "rows") {
        return wide_rows(&pool);
    }
    if !args.iter().any(|a| a == "pairs") {
        every_type(&pool)?;
        println!();
    }
    file_pairs(&pool)?;
    println!();
    layers(&pool)
}
