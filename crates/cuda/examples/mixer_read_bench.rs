//! Times the fused read of a stream mixer (`Q4Kernels::read_down`, `Q4Kernels::read_up`)
//! for the weight types its matrices come in, at a few activation rows: each launch alone,
//! the pair, the read in one launch and the read on the tensor cores (`Q4Kernels::read`), in
//! microseconds and in GB/s of the bytes of its matrices. Where the device cannot read a mixer in
//! one launch or on the tensor cores, the line says so or leaves it out; after the rows, what
//! `Q4Kernels::time_read` (a loader's probe) says.
//!
//! The mixers of a model are read one after another and never twice in a step, so the
//! matrices are walked from a pool larger than any L2 cache and every launch reads its
//! weights from memory. The launches are timed in bursts, back to back on one stream as a
//! model runs them, and the fastest burst counts.
//!
//! ```sh
//! cargo run --release -p ares-cuda --example mixer_read_bench -- \
//!     [--device N] [--rows 1,2,4,8] [--shape 4x2560x320] [--inject f32] [--pool-mib 1024] \
//!     [--prompt 64,512] [q8_0 bf16 ...]
//! ```
//!
//! `--prompt` times the read of a prompt's rows instead, launch by launch: the kernels made for
//! it (`Q4Kernels::wide_read`, `Kernels::matmul_parts`, `Q4Kernels::wide_squash`, the product of
//! `up` with the gated mean, `Q4Kernels::wide_up_mix`), the same with that product and the mean
//! by kernels of their own (`Q4Kernels::wide_mix`), and the chain of the pointwise kernels with a
//! product and a conversion of its own per matrix. Every launch and the whole read are timed in
//! bursts, back to back; "behind a sweep" is a read whose residual has left the L2 cache, as in a
//! model, where a layer's other kernels run between two reads: the median of reads timed one by
//! one, each behind a launch that fills 64 MiB.
//!
//! `--shape` is the streams, the values of a stream and the rank (Flash-Next's mixers by
//! default; the 35B's are `4x2048x256`). `inject` is of the type of `down`, as the files have
//! it, unless `--inject f32`. Without types it times F32, F16, BF16, Q8_0 and the other quantized
//! types the read inlines, and Q3_K for the read that decodes by the type at run time.

use ares_core::GgmlType;
use ares_core::ggml_type::ALL_TYPES;
use ares_cuda::{
    Device, DeviceBuffer, Event, Kernels, MixerMatrix, MixerReadShape, PrefillPath, Q4Kernels,
    ReadChoice, Result, Stream, Wait, devices,
};

const BURST: u32 = 16;
const ROUNDS: usize = 10;
/// The reads of a prompt timed one by one behind a sweep of the L2 cache.
const SWEPT: usize = 64;
const DEFAULT_TYPES: &[&str] = &[
    "f32", "f16", "bf16", "q8_0", "q4_0", "q4_1", "q5_0", "q5_1", "iq4_nl", "q4_K", "q5_K", "q6_K",
    "q3_K",
];

fn main() -> Result<()> {
    let mut rows = vec![1u32, 2, 4, 8];
    let mut prompt: Vec<u32> = Vec::new();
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
            "--prompt" => {
                let value = args.next().expect("--prompt needs a value");
                prompt = value.split(',').map(|v| v.parse().expect("--prompt")).collect();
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
        for &ty in types.iter().filter(|_| !prompt.is_empty()) {
            bench_prompt(&device, &kernels, ty, shape, &prompt, pool_mib << 20)?;
        }
        for &ty in types.iter().filter(|_| prompt.is_empty()) {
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
    // The "one launch" and "tensor cores" columns take them wherever they can run; what the
    // loader's probe says is printed after the rows.
    let shape = MixerReadShape { hc, n, rank, down: ty, inject: Some(inject_ty), up: ty };
    let on_tiles = kernels.can_read_in_tiles((hc, n, rank), (ty, Some(inject_ty), ty))?;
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
        let mut best = [f32::INFINITY; 5];
        let ways = if on_tiles { 5 } else { 4 };
        for round in 0..=ROUNDS {
            for (k, best) in best.iter_mut().enumerate().take(ways) {
                let choice = if k == 4 { ReadChoice::TILES } else { ReadChoice::ONE_LAUNCH };
                kernels.keep_read_choice(&shape, choice);
                start.record(&stream)?;
                for i in 0..BURST as usize {
                    let which = if k >= 3 { 4 } else { k as u32 + 1 };
                    // Each burst on copies no burst before it read lately: the pair and the
                    // one launch on the copies the launches alone just read would find them
                    // in L2.
                    launch(which, ((round * ways + k) * BURST as usize + i) % copies)?;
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
        let tensor = match on_tiles {
            true => format!(
                " | tensor cores {:>7.2} us {:>5.0} GB/s",
                best[4] * 1e3,
                gb(2 * matrix_bytes, best[4])
            ),
            false => String::new(),
        };
        println!(
            "  {rows} rows: down {:>7.2} us {:>5.0} GB/s | up {:>7.2} us {:>5.0} GB/s | both {:>7.2} us {:>5.0} GB/s | one launch {:>7.2} us {:>5.0} GB/s{}{}",
            best[0] * 1e3,
            gb(matrix_bytes, best[0]),
            best[1] * 1e3,
            gb(matrix_bytes, best[1]),
            best[2] * 1e3,
            gb(2 * matrix_bytes, best[2]),
            best[3] * 1e3,
            gb(2 * matrix_bytes, best[3]),
            if one { "" } else { " (the two launches)" },
            tensor,
        );
    }
    let us = kernels.time_read(&shape)?;
    let each = us.iter().zip(ares_cuda::READ_ROWS).filter(|(us, _)| us[0] > 0.0);
    let each: Vec<String> =
        each.map(|(us, rows)| format!("{rows} rows {:.2} / {:.2} us", us[0], us[1])).collect();
    if !each.is_empty() {
        println!("  time_read (two launches / one): {}", each.join(", "));
    }
    Ok(())
}

/// The read of `rows` rows of a prompt: microseconds of every launch, by themselves in bursts,
/// and of a whole read, on the kernels made for it and on the chain of pointwise ones.
fn bench_prompt(
    device: &Device,
    kernels: &Q4Kernels,
    ty: GgmlType,
    (hc, n, rank): (u32, u32, u32),
    rows: &[u32],
    pool_bytes: u64,
) -> Result<()> {
    let stream = Stream::new(device, 0)?;
    let tiles = Kernels::load(device)?;
    let wide = hc * n;
    let matrix_bytes = ty.bytes_for(u64::from(wide) * u64::from(rank)).unwrap_or(0);
    if !Q4Kernels::reads_wide(hc, n, rank)
        || !wide.is_multiple_of(ty.block_values())
        || !rank.is_multiple_of(ty.block_values())
    {
        println!("{}: rows are not whole blocks", ty.name());
        return Ok(());
    }
    let copies = (pool_bytes / (2 * matrix_bytes)).clamp(2, 256) as usize;
    let matrices = |seed: u64| -> Result<Vec<DeviceBuffer>> {
        (0..copies)
            .map(|i| buffer(device, &random_bytes(matrix_bytes, 2 * i as u64 + seed)))
            .collect()
    };
    let (downs, ups) = (matrices(0)?, matrices(1)?);
    let inject_bytes = ty.bytes_for(u64::from(hc) * u64::from(wide)).unwrap_or(0);
    let inject = buffer(device, &random_bytes(inject_bytes, 9))?;
    let most = *rows.iter().max().expect("rows");
    let zeros = |values: u64| -> Result<DeviceBuffer> {
        let b = DeviceBuffer::new(device, values * 4)?;
        b.write(0, &vec![0; (values * 4) as usize])?;
        Ok(b)
    };
    let values = |per_row: u32| zeros(u64::from(most) * u64::from(per_row));
    let f16 = |per_row: u32| {
        zeros(Kernels::prefill_activation_bytes(PrefillPath::F16, per_row, most).div_ceil(4))
    };
    let (r, norm, out, inj) = (values(wide)?, zeros(u64::from(wide))?, values(n)?, values(hc)?);
    let (xn, x16, lo, lo16) = (values(wide)?, f16(wide)?, values(rank)?, f16(rank)?);
    let pieces = Kernels::product_pieces(wide, rank);
    let (parts, gate, act) = (values(rank * pieces)?, values(wide)?, values(3 * n)?);
    let (start, end) = (Event::timed(device)?, Event::timed(device)?);
    let other = zeros(16 << 20)?;
    let stamps = (0..SWEPT)
        .map(|_| Ok([Event::timed(device)?, Event::timed(device)?]))
        .collect::<Result<Vec<_>>>()?;
    let fused = kernels.mixes_in_up(ty, (hc, n, rank));
    println!("{} (a prompt, {pieces} pieces of down, {copies} copies)", ty.name());
    for &rows in rows {
        let product = |w: &DeviceBuffer, x: &DeviceBuffer, y: &DeviceBuffer, (i, o): (u32, u32)| {
            let path = PrefillPath::F16;
            // SAFETY: as below.
            unsafe { tiles.matmul(&stream, ty, path, w.ptr(), x.ptr(), y.ptr(), i, o, rows) }
        };
        let convert = |x: &DeviceBuffer, to: &DeviceBuffer, width: u32| {
            let path = PrefillPath::F16;
            // SAFETY: as below.
            unsafe {
                tiles.prepare_prefill_activations(&stream, path, x.ptr(), to.ptr(), width, rows)
            }
        };
        let launch = |which: usize, at: usize| -> Result<()> {
            let path = PrefillPath::F16;
            let s = &stream;
            // SAFETY: every buffer is of this device and sized for the most rows of these shapes;
            // the matrices are whole.
            unsafe {
                match which {
                    0 => kernels.wide_read(
                        s,
                        r.ptr(),
                        Some((out.ptr(), inj.ptr())),
                        (norm.ptr(), None, x16.ptr()),
                        Some((MixerMatrix { ptr: inject.ptr(), ty }, inj.ptr())),
                        rows,
                        (hc, n),
                        1e-6,
                    ),
                    1 => {
                        let (w, x, y) = (downs[at].ptr(), x16.ptr(), parts.ptr());
                        tiles.matmul_parts(s, ty, path, w, x, y, wide, rank, rows).map(|_| ())
                    }
                    2 => {
                        let from = (parts.ptr(), pieces);
                        kernels.wide_squash(s, from, lo.ptr(), lo16.ptr(), rows, rank, hc)
                    }
                    3 => product(&ups[at], &lo16, &gate, (rank, wide)),
                    4 => kernels.wide_mix(s, x16.ptr(), gate.ptr(), act.ptr(), rows, hc, n),
                    5 => kernels.stream_write_norm(
                        s,
                        r.ptr(),
                        out.ptr(),
                        inj.ptr(),
                        norm.ptr(),
                        xn.ptr(),
                        rows,
                        hc,
                        n,
                        1e-6,
                    ),
                    6 => convert(&xn, &x16, wide),
                    7 => product(&downs[at], &x16, &parts, (wide, rank)),
                    8 => kernels.squash(s, parts.ptr(), lo.ptr(), rows * rank, hc),
                    9 => convert(&lo, &lo16, rank),
                    10 => product(&inject, &x16, &inj, (wide, hc)),
                    11 => kernels.mix_quant(s, xn.ptr(), gate.ptr(), act.ptr(), rows, hc, n),
                    _ => {
                        let (up, sizes) = (MixerMatrix { ptr: ups[at].ptr(), ty }, (hc, n, rank));
                        let inputs = (lo16.ptr(), x16.ptr());
                        kernels.wide_up_mix(s, inputs, up, act.ptr(), rows, sizes)
                    }
                }
            }
        };
        let time = |list: &[usize]| -> Result<f32> {
            let mut best = f32::INFINITY;
            for round in 0..=ROUNDS {
                start.record(&stream)?;
                for i in 0..BURST as usize {
                    for &which in list {
                        launch(which, (round * BURST as usize + i) % copies)?;
                    }
                }
                end.record(&stream)?;
                end.synchronize()?;
                if round > 0 {
                    best = best.min(end.elapsed_ms_since(&start)? * 1e3 / BURST as f32);
                }
            }
            Ok(best)
        };
        let swept = |list: &[usize]| -> Result<f32> {
            for (at, pair) in stamps.iter().enumerate() {
                // SAFETY: the buffer has 64 MiB.
                unsafe { stream.fill(other.ptr(), 0, 64 << 20)? };
                pair[0].record(&stream)?;
                for &which in list {
                    launch(which, at % copies)?;
                }
                pair[1].record(&stream)?;
            }
            stream.synchronize()?;
            let mut us = stamps
                .iter()
                .map(|pair| Ok(pair[1].elapsed_ms_since(&pair[0])? * 1e3))
                .collect::<Result<Vec<f32>>>()?;
            us.sort_by(f32::total_cmp);
            Ok(us[us.len() / 2])
        };
        let ways: [&[(usize, &str)]; 2] = [
            &[(0, "read"), (1, "down"), (2, "squash"), (12, "up and mean")],
            &[(0, "read"), (1, "down"), (2, "squash"), (3, "up"), (4, "mean")],
        ];
        for way in ways.into_iter().filter(|way| fused || way.len() == 5) {
            let each: Vec<String> = way
                .iter()
                .map(|(k, name)| Ok(format!("{name} {:.1}", time(&[*k])?)))
                .collect::<Result<_>>()?;
            let list: Vec<usize> = way.iter().map(|(k, _)| *k).collect();
            println!(
                "  {rows} rows: {} | {:.1} us a read, {:.1} behind a sweep",
                each.join(", "),
                time(&list)?,
                swept(&list)?
            );
        }
        let names = ["norm", "copy", "down", "squash", "copy", "inject", "mix"];
        let each = names.iter().enumerate();
        let each: Vec<String> = each
            .map(|(k, name)| Ok(format!("{name} {:.1}", time(&[k + 5])?)))
            .collect::<Result<_>>()?;
        let whole = time(&[5, 6, 7, 8, 9, 3, 6, 10, 11])?;
        println!("    pointwise: {} | {whole:.1} us a read", each.join(", "));
    }
    Ok(())
}
