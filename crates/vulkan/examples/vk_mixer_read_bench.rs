//! Times a read of a stream mixer on Vulkan, fused (`Q4Kernels::read_down`, `read_up`: each
//! matrix read once for the rows of a step) against the chain of separate kernels a read runs
//! otherwise (`stream_write_norm`, `Kernels::matvec_exact` for `down`, `squash`,
//! `matvec_exact` for `up` and `inject`, `mix_quant`), at the shapes of `ares-cuda`'s
//! `mixer_read_bench`: Flash-Next's mixers (4 streams of 2560 values, rank 320) and the 35B's
//! (4 x 2048, rank 256), in Q8_0 and BF16, for 1, 2, 4 and 8 rows.
//!
//! The mixers of a model are read one after another and never twice in a step, so the matrices
//! are walked from a pool larger than a last-level cache; the reads are timed in bursts on one
//! stream, and the fastest burst of `ROUNDS` counts.
//!
//! ```sh
//! cargo run --release -p ares-vulkan --example vk_mixer_read_bench [device]
//! ```
//!
//! `ARES_BENCH_PART=down` or `up` times that launch of the fused read alone in its column.

use ares_core::GgmlType;
use ares_vulkan::{
    Device, DeviceBuffer, DevicePtr, Event, Kernels, MixerMatrix, Q4Kernels, ReadWrite, Result,
    Stream, devices,
};

const BURST: usize = 16;
const ROUNDS: usize = 10;
const POOL_BYTES: u64 = 512 << 20;

struct Mixer {
    down: DevicePtr,
    inject: DevicePtr,
    up: DevicePtr,
}

fn fill(device: &Device, ty: GgmlType, bytes: u64) -> Result<DeviceBuffer> {
    let buffer = DeviceBuffer::new(device, bytes)?;
    let stream = Stream::new(device)?;
    // Weights that decode to small ordinary values in both types: Q8_0 blocks of a scale of
    // 1/64 and codes 0x11, BF16 values of 0x3C11 (about 0.009).
    let pattern: u32 = match ty {
        GgmlType::Q8_0 => 0x1111_2400,
        _ => 0x3C11_3C11,
    };
    let chunk: Vec<u8> = (0..(1 << 20) / 4).flat_map(|_| pattern.to_le_bytes()).collect();
    let mut at = 0;
    while at < bytes {
        let n = (bytes - at).min(chunk.len() as u64);
        buffer.write(at, &chunk[..n as usize])?;
        at += n;
    }
    drop(stream);
    Ok(buffer)
}

#[allow(clippy::too_many_arguments)]
fn time(
    stream: &Stream,
    device: &Device,
    mixers: &[Mixer],
    mut read: impl FnMut(&Mixer) -> Result<()>,
) -> Result<f64> {
    let (start, end) = (Event::timed(device)?, Event::timed(device)?);
    let mut best = f64::MAX;
    let mut next = 0;
    for _ in 0..ROUNDS {
        start.record(stream)?;
        for _ in 0..BURST {
            read(&mixers[next % mixers.len()])?;
            next += 1;
        }
        end.record(stream)?;
        stream.synchronize()?;
        best = best.min(f64::from(end.elapsed_ms_since(&start)?) * 1e3 / BURST as f64);
    }
    Ok(best)
}

fn main() -> Result<()> {
    let only: Option<u32> = std::env::args().nth(1).and_then(|a| a.parse().ok());
    for info in devices()? {
        if only.is_some_and(|d| d != info.ordinal) {
            continue;
        }
        let device = Device::open(info.ordinal)?;
        let kernels = Kernels::load(&device)?;
        let q4 = Q4Kernels::load(&device)?;
        let stream = Stream::new(&device)?;
        println!("Vulkan{} {}", info.ordinal, info.name);
        for (hc, n, rank) in [(4u32, 2560u32, 320u32), (4, 2048, 256)] {
            for ty in [GgmlType::Q8_0, GgmlType::BF16] {
                if !q4.fused_read_fits(hc, n, rank, &[ty]) {
                    println!("  {hc}x{n}x{rank} {ty}: no fused read here");
                    continue;
                }
                let wide = u64::from(hc * n);
                let row = ty.bytes_for(wide).expect("whole blocks");
                let up_row = ty.bytes_for(u64::from(rank)).expect("whole blocks");
                let bytes = (u64::from(rank) + u64::from(hc)) * row + wide * up_row;
                let one = bytes.next_multiple_of(256);
                let count = (POOL_BYTES / one).max(2);
                let pool = fill(&device, ty, one * count)?;
                let mixers: Vec<Mixer> = (0..count)
                    .map(|i| {
                        let at = pool.ptr().offset(i * one);
                        Mixer {
                            down: at,
                            inject: at.offset(u64::from(rank) * row),
                            up: at.offset((u64::from(rank) + u64::from(hc)) * row),
                        }
                    })
                    .collect();
                for rows in [1u32, 2, 4, 8] {
                    let values = u64::from(rows) * wide;
                    let zeros = |len: u64| -> Result<DeviceBuffer> {
                        let b = DeviceBuffer::new(&device, len.max(16))?;
                        // SAFETY: the whole buffer.
                        unsafe { stream.fill(b.ptr(), 0, len.max(16) as usize)? };
                        Ok(b)
                    };
                    let r = zeros(4 * values)?;
                    let r2 = zeros(4 * values)?;
                    let own = zeros(4 * u64::from(rows * n))?;
                    let inj = zeros(4 * u64::from(rows * hc))?;
                    let norm = zeros(4 * wide)?;
                    let xn = zeros(4 * values)?;
                    let partials = zeros(4 * u64::from(rows * hc * (rank + hc)))?;
                    let act = zeros(ares_quant::act::Layout::of(u64::from(rows * n)).bytes)?;
                    let xq = zeros(ares_quant::act::Layout::of(values).bytes)?;
                    let down = zeros(4 * u64::from(rows * rank))?;
                    let lo = zeros(4 * u64::from(rows * rank))?;
                    let loq = zeros(ares_quant::act::Layout::of(u64::from(rows * rank)).bytes)?;
                    let gate = zeros(4 * values)?;
                    let part = std::env::var("ARES_BENCH_PART").unwrap_or_default();
                    let fused = time(&stream, &device, &mixers, |m| {
                        // SAFETY: buffers of the sizes the calls take.
                        unsafe {
                            if part != "up" {
                                q4.read_down(
                                    &stream,
                                    r.ptr(),
                                    r2.ptr(),
                                    Some(ReadWrite { own: Some(own.ptr()), inj: inj.ptr() }),
                                    Some((
                                        norm.ptr(),
                                        xn.ptr(),
                                        MixerMatrix { ptr: m.down, ty },
                                        Some(MixerMatrix { ptr: m.inject, ty }),
                                    )),
                                    partials.ptr(),
                                    rows,
                                    hc,
                                    n,
                                    rank,
                                    1e-6,
                                )?;
                            }
                            if part == "down" {
                                return Ok(());
                            }
                            q4.read_up(
                                &stream,
                                xn.ptr(),
                                partials.ptr(),
                                MixerMatrix { ptr: m.up, ty },
                                act.ptr(),
                                Some(inj.ptr()),
                                rows,
                                hc,
                                n,
                                rank,
                            )
                        }
                    })?;
                    let separate = time(&stream, &device, &mixers, |m| {
                        // SAFETY: as above; the products read the f32 sections of `xq` and
                        // `loq`, whose values do not matter to the time.
                        unsafe {
                            q4.stream_write_norm(
                                &stream,
                                r.ptr(),
                                own.ptr(),
                                inj.ptr(),
                                norm.ptr(),
                                xn.ptr(),
                                rows,
                                hc,
                                n,
                                1e-6,
                            )?;
                            let wide = hc * n;
                            kernels.matvec_exact(
                                &stream,
                                ty,
                                m.down,
                                xq.ptr(),
                                down.ptr(),
                                wide,
                                rank,
                                rows,
                            )?;
                            q4.squash(&stream, down.ptr(), lo.ptr(), rows * rank, hc)?;
                            kernels.matvec_exact(
                                &stream,
                                ty,
                                m.up,
                                loq.ptr(),
                                gate.ptr(),
                                rank,
                                wide,
                                rows,
                            )?;
                            kernels.matvec_exact(
                                &stream,
                                ty,
                                m.inject,
                                xq.ptr(),
                                inj.ptr(),
                                wide,
                                hc,
                                rows,
                            )?;
                            q4.mix_quant(&stream, xn.ptr(), gate.ptr(), act.ptr(), rows, hc, n)
                        }
                    })?;
                    let mb = bytes as f64 / 1e6;
                    println!(
                        "  {hc}x{n}x{rank} {ty} {rows} rows: fused {fused:.1} us ({:.0} GB/s), \
                         separate {separate:.1} us ({:.0} GB/s): {:.2}x",
                        mb * 1e3 / fused,
                        mb * 1e3 / separate,
                        separate / fused
                    );
                }
            }
        }
    }
    Ok(())
}
