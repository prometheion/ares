//! Times the fused read of a stream mixer (`Q4Kernels::read_down`, `Q4Kernels::read_up`)
//! for the weight types its matrices come in, at a few activation rows: each launch alone,
//! the pair, and the read in one launch (`Q4Kernels::read`), in microseconds and in GB/s of
//! the bytes of its matrices. Where the read cannot run in one launch on the device, the line
//! says so; after the rows, what `Q4Kernels::measure_read` (a loader's probe) chooses.
//!
//! The mixers of a model are read one after another and never twice in a step, so the
//! matrices are walked from a pool larger than any L2 cache and every launch reads its
//! weights from memory. The launches are timed in bursts, back to back on one stream as a
//! model runs them, and the fastest burst counts.
//!
//! ```sh
//! cargo run --release -p ares-cuda --example mixer_read_bench -- \
//!     [--device N] [--rows 1,2,4,8] [--shape 4x2560x320] [--inject f32] [--pool-mib 1024] \
//!     [q8_0 bf16 ...]
//! ```
//!
//! `--shape` is the streams, the values of a stream and the rank (Flash-Next's mixers by
//! default; the 35B's are `4x2048x256`). `inject` is of the type of `down`, as the files have
//! it, unless `--inject f32`. Without types it times F32, F16, BF16, Q8_0 and the other quantized
//! types the read inlines, and Q3_K for the read that decodes by the type at run time.

use ares_core::GgmlType;
use ares_core::ggml_type::ALL_TYPES;
use ares_cuda::{
    Device, DeviceBuffer, Event, MixerMatrix, MixerReadShape, Q4Kernels, ReadChoice, Result,
    Stream, Wait, devices,
};

const BURST: u32 = 16;
const ROUNDS: usize = 10;
const DEFAULT_TYPES: &[&str] = &[
    "f32", "f16", "bf16", "q8_0", "q4_0", "q4_1", "q5_0", "q5_1", "iq4_nl", "q4_K", "q5_K", "q6_K",
    "q3_K",
];

fn main() -> Result<()> {
    let mut rows = vec![1u32, 2, 4, 8];
    let mut only_device: Option<u32> = None;
    let mut pool_mib = 1024u64;
    let mut shape = (4u32, 2560u32, 320u32);
    let mut types = Vec::new();
    let mut f32_inject = false;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--rows" => {
                let value = args.next().expect("--rows needs a value");
                rows = value.split(',').map(|v| v.parse().expect("--rows")).collect();
            }
            "--device" => {
                only_device = Some(args.next().expect("--device").parse().expect("--device"))
            }
            "--pool-mib" => {
                pool_mib = args.next().expect("--pool-mib").parse().expect("--pool-mib")
            }
            "--inject" => f32_inject = args.next().expect("--inject needs a value") == "f32",
            "--shape" => {
                let value = args.next().expect("--shape needs a value");
                let v: Vec<u32> = value.split('x').map(|v| v.parse().expect("--shape")).collect();
                shape = (v[0], v[1], v[2]);
            }
            name => types.push(type_named(name)),
        }
    }
    if types.is_empty() {
        types = DEFAULT_TYPES.iter().map(|n| type_named(n)).collect();
    }
    for info in devices()?.into_iter().filter(|i| only_device.is_none_or(|d| d == i.ordinal)) {
        let device = Device::open(info.ordinal, Wait::Spin)?;
        let kernels = Q4Kernels::load(&device)?;
        println!(
            "CUDA{} {} ({} multiprocessors), {} streams of {}, rank {}",
            info.ordinal, info.name, info.multiprocessors, shape.0, shape.1, shape.2
        );
        for &ty in &types {
            bench(&device, &kernels, ty, f32_inject, shape, &rows, pool_mib << 20)?;
        }
    }
    Ok(())
}

fn type_named(name: &str) -> GgmlType {
    ALL_TYPES
        .into_iter()
        .find(|t| t.name().eq_ignore_ascii_case(name))
        .unwrap_or_else(|| panic!("no type {name}"))
}

/// Random bytes with the high bits of every byte cleared: finite f16 fields, and finite
/// f32 and bf16 values.
fn random_bytes(bytes: u64, seed: u64) -> Vec<u8> {
    let mut state = 0x9e37_79b9_7f4a_7c15u64 ^ seed;
    (0..bytes)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            ((state >> 32) as u8) & 0x2f
        })
        .collect()
}

fn buffer(device: &Device, host: &[u8]) -> Result<DeviceBuffer> {
    let b = DeviceBuffer::new(device, host.len().max(64) as u64)?;
    b.write(0, host)?;
    Ok(b)
}

fn bench(
    device: &Device,
    kernels: &Q4Kernels,
    ty: GgmlType,
    f32_inject: bool,
    (hc, n, rank): (u32, u32, u32),
    rows: &[u32],
    pool_bytes: u64,
) -> Result<()> {
    let stream = Stream::new(device, 0)?;
    let wide = u64::from(hc) * u64::from(n);
    let Some(matrix_bytes) = ty.bytes_for(wide * u64::from(rank)) else {
        println!("{}: no size", ty.name());
        return Ok(());
    };
    if !Q4Kernels::reads_fused(hc, n, rank, &[ty])
        || !wide.is_multiple_of(ty.block_values().into())
        || !rank.is_multiple_of(ty.block_values())
    {
        println!("{}: rows are not whole blocks", ty.name());
        return Ok(());
    }
    let copies = (pool_bytes / (2 * matrix_bytes)).clamp(2, 1024) as usize;
    let downs = (0..copies)
        .map(|i| buffer(device, &random_bytes(matrix_bytes, 2 * i as u64)))
        .collect::<Result<Vec<_>>>()?;
    let ups = (0..copies)
        .map(|i| buffer(device, &random_bytes(matrix_bytes, 2 * i as u64 + 1)))
        .collect::<Result<Vec<_>>>()?;
    let max_rows = u64::from(*rows.iter().max().expect("rows"));
    let floats = |values: u64, seed: u64| -> Result<DeviceBuffer> {
        let host: Vec<u8> = random_bytes(values, seed)
            .iter()
            .flat_map(|b| (f32::from(*b) / 32.0 - 0.7).to_le_bytes())
            .collect();
        buffer(device, &host)
    };
    let r = floats(max_rows * wide, 7)?;
    let norm = floats(wide, 8)?;
    let inject_ty = if f32_inject { GgmlType::F32 } else { ty };
    let inject = match inject_ty {
        GgmlType::F32 => floats(u64::from(hc) * wide, 9)?,
        _ => buffer(device, &random_bytes(ty.bytes_for(u64::from(hc) * wide).unwrap_or(0), 9))?,
    };
    let xn = DeviceBuffer::new(device, max_rows * wide * 4)?;
    let partials =
        DeviceBuffer::new(device, Q4Kernels::read_partials(max_rows as u32, hc, rank) * 4)?;
    let act = DeviceBuffer::new(device, 2 * max_rows * u64::from(n) * 4 + 4096)?;
    let inj = DeviceBuffer::new(device, max_rows * u64::from(hc) * 4)?;
    println!(
        "{} ({:.2} MB a matrix, {copies} copies of each)",
        ty.name(),
        matrix_bytes as f64 / 1e6
    );
    let (start, end) = (Event::timed(device)?, Event::timed(device)?);
    // The "one launch" column takes it wherever it can run; what a loader would choose is
    // printed after the rows.
    let shape = MixerReadShape { hc, n, rank, down: ty, inject: Some(inject_ty), up: ty };
    kernels.keep_read_choice(&shape, ReadChoice::ONE_LAUNCH);
    for &rows in rows {
        let launch = |which: u32, at: usize| -> Result<()> {
            // SAFETY: every buffer is of this device and sized for `max_rows` rows of these
            // shapes; the matrices are whole.
            unsafe {
                if which & 1 != 0 {
                    kernels.read_down(
                        &stream,
                        r.ptr(),
                        r.ptr(),
                        None,
                        Some((
                            norm.ptr(),
                            xn.ptr(),
                            MixerMatrix { ptr: downs[at].ptr(), ty },
                            Some(MixerMatrix { ptr: inject.ptr(), ty: inject_ty }),
                        )),
                        partials.ptr(),
                        rows,
                        hc,
                        n,
                        rank,
                        1e-6,
                    )?;
                }
                if which == 4 {
                    kernels.read(
                        &stream,
                        (r.ptr(), r.ptr()),
                        None,
                        (
                            norm.ptr(),
                            xn.ptr(),
                            MixerMatrix { ptr: downs[at].ptr(), ty },
                            Some(MixerMatrix { ptr: inject.ptr(), ty: inject_ty }),
                        ),
                        partials.ptr(),
                        (MixerMatrix { ptr: ups[at].ptr(), ty }, act.ptr(), Some(inj.ptr())),
                        None,
                        rows,
                        (hc, n, rank),
                        1e-6,
                    )?;
                }
                if which & 2 != 0 {
                    kernels.read_up(
                        &stream,
                        xn.ptr(),
                        partials.ptr(),
                        MixerMatrix { ptr: ups[at].ptr(), ty },
                        act.ptr(),
                        Some(inj.ptr()),
                        None,
                        rows,
                        hc,
                        n,
                        rank,
                    )?;
                }
            }
            Ok(())
        };
        let mut best = [f32::INFINITY; 4];
        for round in 0..=ROUNDS {
            for (k, best) in best.iter_mut().enumerate() {
                start.record(&stream)?;
                for i in 0..BURST as usize {
                    let which = if k == 3 { 4 } else { k as u32 + 1 };
                    // Each burst on copies no burst before it read lately: the pair and the
                    // one launch on the copies the launches alone just read would find them
                    // in L2.
                    launch(which, ((round * 4 + k) * BURST as usize + i) % copies)?;
                }
                end.record(&stream)?;
                end.synchronize()?;
                if round > 0 {
                    *best = best.min(end.elapsed_ms_since(&start)? / BURST as f32);
                }
            }
        }
        let gb = |bytes: u64, ms: f32| bytes as f64 / (f64::from(ms) * 1e-3) / 1e9;
        let one = kernels.can_read_in_one_launch(rows, (hc, n, rank), (ty, Some(inject_ty), ty))?;
        println!(
            "  {rows} rows: down {:>7.2} us {:>5.0} GB/s | up {:>7.2} us {:>5.0} GB/s | both {:>7.2} us {:>5.0} GB/s | one launch {:>7.2} us {:>5.0} GB/s{}",
            best[0] * 1e3,
            gb(matrix_bytes, best[0]),
            best[1] * 1e3,
            gb(matrix_bytes, best[1]),
            best[2] * 1e3,
            gb(2 * matrix_bytes, best[2]),
            best[3] * 1e3,
            gb(2 * matrix_bytes, best[3]),
            if one { "" } else { " (the two launches)" },
        );
    }
    let choice = kernels.measure_read(&shape)?;
    if choice.us.iter().any(|us| us[1] > 0.0) {
        let each = choice.us.iter().zip(choice.one_launch).zip(ares_cuda::READ_ROWS);
        let each: Vec<String> = each
            .filter(|((us, _), _)| us[1] > 0.0)
            .map(|((us, one), rows)| {
                let way = if one { "one" } else { "two" };
                format!("{rows} rows {way} ({:.2} / {:.2} us)", us[0], us[1])
            })
            .collect();
        println!("  measure_read chooses (two / one): {}", each.join(", "));
    }
    Ok(())
}
