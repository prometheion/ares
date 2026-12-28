//! Times `Kernels::matvec_two` against the separate launches it replaces, on the shapes of
//! a decode step whose products are bound by the latency of a launch (#265).
//!
//! ```sh
//! cargo run --release -p ares-cuda --example two_bench -- [--device N] [--rows 1,2,4,8] \
//!     q8_0:512,512,1x2048 q8_0:2048x512+scale q8_0:512,512x2048 q8_0:32,32x2048
//! ```
//!
//! A shape is `<type>:<first>[,<second>[,<side>]]x<columns>[+scale]`: the rows of the two
//! matrices of the type and of the F32 matrix beside them, and with `+scale` the first
//! one's outputs scaled by a gate (separately: `Q4Kernels::gate_scale` after the product).
//! Without a shape it is the shared expert of Qwen4-35B-A3B (gate and up with the scalar
//! gate, then down scaled), its attention's K and V, and its recurrent block's beta and
//! alpha.
//!
//! The matrices of a pool larger than any L2 cache are walked in turn, as the matrices of a
//! model are. The separate launches and the one launch are timed in turn, in bursts of
//! `BURST` sets, and the fastest burst counts. The output is microseconds per set.

use ares_core::GgmlType;
use ares_core::ggml_type::ALL_TYPES;
use ares_cuda::{
    Device, DeviceBuffer, Event, Kernels, MatvecPart, MatvecTwo, Q4Kernels, Result, Stream, Wait,
    devices,
};

const BURST: u32 = 16;
const ROUNDS: usize = 12;
const POOL_BYTES: u64 = 256 << 20;
const DEFAULT: [&str; 4] =
    ["q8_0:512,512,1x2048", "q8_0:2048x512+scale", "q8_0:512,512x2048", "q8_0:32,32x2048"];

struct Shape {
    ty: GgmlType,
    rows: [u32; 3],
    n_in: u32,
    scaled: bool,
}

fn parse(text: &str) -> Shape {
    let (ty, rest) = text.split_once(':').expect("<type>:<rows>x<columns>");
    let ty = *ALL_TYPES.iter().find(|t| t.name() == ty).expect("a weight type");
    let (rest, scaled) = match rest.strip_suffix("+scale") {
        Some(r) => (r, true),
        None => (rest, false),
    };
    let (rows, n_in) = rest.split_once('x').expect("<rows>x<columns>");
    let mut r = [0u32; 3];
    for (i, v) in rows.split(',').enumerate() {
        r[i] = v.parse().expect("rows");
    }
    Shape { ty, rows: r, n_in: n_in.parse().expect("columns"), scaled }
}

fn main() -> Result<()> {
    let mut rows = vec![1u32, 2, 4, 8];
    let mut only: Option<usize> = None;
    let mut shapes = Vec::new();
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--rows" => {
                let v = args.next().expect("--rows");
                rows = v.split(',').map(|v| v.parse().expect("--rows")).collect();
            }
            "--device" => only = Some(args.next().expect("--device").parse().expect("--device")),
            s => shapes.push(parse(s)),
        }
    }
    if shapes.is_empty() {
        shapes = DEFAULT.iter().map(|s| parse(s)).collect();
    }
    for info in devices()?.into_iter().filter(|i| only.is_none_or(|d| d == i.ordinal as usize)) {
        let device = &Device::open(info.ordinal, Wait::Spin)?;
        let kernels = Kernels::load(device)?;
        let q4 = Q4Kernels::load(device)?;
        let stream = Stream::new(device, 0)?;
        println!("device {}: {}", info.ordinal, info.name);
        for shape in &shapes {
            let bytes = |n: u32, ty: GgmlType| {
                u64::from(n) * u64::from(shape.n_in / ty.block_values()) * ty.block_bytes() as u64
            };
            let set = [shape.ty, shape.ty, GgmlType::F32]
                .iter()
                .zip(shape.rows)
                .map(|(&ty, n)| bytes(n, ty).next_multiple_of(256))
                .sum::<u64>();
            let copies = (POOL_BYTES / set).max(2) as usize;
            let pool = DeviceBuffer::new(device, set * copies as u64)?;
            // Weights of small random bytes: finite for every type, and the timing does not
            // depend on the values.
            let fill: Vec<u8> =
                (0..set * copies as u64).map(|i| (i * 37 % 61) as u8 & 0x3b).collect();
            pool.write(0, &fill)?;
            let n_max = *rows.iter().max().unwrap();
            let q =
                DeviceBuffer::new(device, Kernels::quantized_activation_bytes(shape.n_in, n_max))?;
            let x = DeviceBuffer::new(device, u64::from(shape.n_in * n_max) * 4)?;
            x.write(0, &vec![0x3c; (shape.n_in * n_max * 4) as usize])?;
            let ys: Vec<DeviceBuffer> = shape
                .rows
                .iter()
                .map(|&n| DeviceBuffer::new(device, u64::from(n.max(1) * n_max) * 4))
                .collect::<Result<_>>()?;
            let scaled_y = DeviceBuffer::new(device, u64::from(shape.rows[0].max(1) * n_max) * 4)?;
            let gate = DeviceBuffer::new(device, u64::from(n_max) * 4)?;
            gate.write(0, &vec![0; (n_max * 4) as usize])?;
            let (start, end) = (Event::timed(device)?, Event::timed(device)?);
            for &n in &rows {
                // SAFETY: the buffers are sized for the shape at `n_max` rows.
                unsafe { kernels.quantize_activations(&stream, x.ptr(), q.ptr(), shape.n_in, n)? };
                let mut best = [f32::INFINITY; 2];
                for round in 0..ROUNDS {
                    for (k, b) in best.iter_mut().enumerate() {
                        start.record(&stream)?;
                        for i in 0..BURST as usize {
                            let base = ((round * BURST as usize + i) % copies) as u64 * set;
                            let mut at = base;
                            let mut parts = [None; 3];
                            for (j, (&ty, &rows_j)) in [shape.ty, shape.ty, GgmlType::F32]
                                .iter()
                                .zip(&shape.rows)
                                .enumerate()
                            {
                                if rows_j > 0 {
                                    parts[j] = Some(MatvecPart {
                                        w: pool.ptr().offset(at).into(),
                                        y: ys[j].ptr(),
                                        n_out: rows_j,
                                    });
                                }
                                at += bytes(rows_j, ty).next_multiple_of(256);
                            }
                            let first = parts[0].expect("a first matrix");
                            // SAFETY: as above.
                            unsafe {
                                if k == 0 {
                                    for (j, p) in parts.iter().enumerate() {
                                        if let Some(p) = p {
                                            let ty = if j == 2 { GgmlType::F32 } else { shape.ty };
                                            kernels.matvec(
                                                &stream,
                                                ty,
                                                p.w,
                                                q.ptr(),
                                                p.y,
                                                shape.n_in,
                                                p.n_out,
                                                n,
                                            )?;
                                        }
                                    }
                                    if shape.scaled {
                                        q4.gate_scale(
                                            &stream,
                                            first.y,
                                            gate.ptr(),
                                            scaled_y.ptr(),
                                            n,
                                            first.n_out,
                                        )?;
                                    }
                                } else {
                                    let two = MatvecTwo {
                                        ty: shape.ty,
                                        first: MatvecPart {
                                            y: if shape.scaled { scaled_y.ptr() } else { first.y },
                                            ..first
                                        },
                                        second: parts[1],
                                        side: parts[2],
                                        scale: shape.scaled.then(|| gate.ptr()),
                                    };
                                    kernels.matvec_two(&stream, &two, q.ptr(), shape.n_in, n)?;
                                }
                            }
                        }
                        end.record(&stream)?;
                        end.synchronize()?;
                        if round > 0 {
                            *b = b.min(end.elapsed_ms_since(&start)? * 1000.0 / BURST as f32);
                        }
                    }
                }
                println!(
                    "  {}:{:?}x{}{} {n} rows: separate {:7.2} us, one launch {:7.2} us ({:+.2})",
                    shape.ty,
                    shape.rows,
                    shape.n_in,
                    if shape.scaled { "+scale" } else { "" },
                    best[0],
                    best[1],
                    best[1] - best[0]
                );
            }
        }
    }
    Ok(())
}
