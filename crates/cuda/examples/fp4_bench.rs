//! Times the FP4 products of class 12.0 (`Fp4`) on one matrix, 17408 x 5120 unless `--shape` says
//! another: ten launches in a row between two events, over copies of the matrix that together are
//! larger than L2, for each number of rows, and the rounding of the rows.
//!
//! ```sh
//! cargo run --release -p ares-cuda --example fp4_bench -- [--rows 128,512,1024] [--shape 17408x5120]
//! ```

use ares_core::GgmlType;
use ares_cuda::{Device, DeviceBuffer, Event, Fp4, Result, Stream, Wait, WeightPtr};

const LAUNCHES: u32 = 10;

fn main() -> Result<()> {
    let (mut rows, mut shape) = (vec![128u32, 256, 512, 1024, 2048], (17408u32, 5120u32));
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        let value = args.next().unwrap_or_else(|| panic!("{arg} needs a value"));
        match arg.as_str() {
            "--rows" => rows = value.split(',').map(|v| v.parse().expect("--rows")).collect(),
            "--shape" => {
                let (o, i) = value.split_once('x').expect("--shape <rows>x<columns>");
                shape = (o.parse().expect("--shape"), i.parse().expect("--shape"));
            }
            other => panic!("unknown option {other}"),
        }
    }
    let device = Device::open(0, Wait::Block)?;
    let Some(fp4) = Fp4::load(&device)? else {
        println!("{}: no FP4 instruction", device.info().name);
        return Ok(());
    };
    let (n_out, n_in) = shape;
    let bytes =
        GgmlType::NVFP4.bytes_for(u64::from(n_out) * u64::from(n_in)).expect("whole blocks");
    let copies = (u64::from(device.info().l2_cache_bytes) * 2).div_ceil(bytes).max(2);
    let w = DeviceBuffer::new(&device, bytes * copies)?;
    let stream = Stream::new(&device, 0)?;
    // Codes and scales that are numbers: 0x33 is level 1.5 and the scale 2^-1 * 1.375.
    // SAFETY: the whole buffer.
    unsafe { stream.fill(w.ptr(), 0x33, (bytes * copies) as usize)? };
    let (start, end) = (Event::timed(&device)?, Event::timed(&device)?);
    let load = std::fs::read_to_string("/proc/loadavg").unwrap_or_default();
    println!("{}: {n_out} x {n_in}, load {}", device.info().name, load.trim());
    for rows in rows {
        let values = u64::from(rows) * u64::from(n_in);
        let x = DeviceBuffer::new(&device, 4 * values)?;
        let act = DeviceBuffer::new(&device, Fp4::activation_bytes(n_in, rows))?;
        let y = DeviceBuffer::new(&device, 4 * u64::from(rows) * u64::from(n_out))?;
        let mut best = [f32::INFINITY; 2];
        // SAFETY: every buffer has the size the shapes ask for.
        unsafe {
            stream.fill(x.ptr(), 0x3c, 4 * values as usize)?;
            for _ in 0..6 {
                start.record(&stream)?;
                for _ in 0..LAUNCHES {
                    fp4.quantize(&stream, x.ptr(), act.ptr(), n_in, rows)?;
                }
                end.record(&stream)?;
                end.synchronize()?;
                best[0] = best[0].min(end.elapsed_ms_since(&start)? / LAUNCHES as f32);
                start.record(&stream)?;
                for i in 0..LAUNCHES {
                    let at = w.ptr().offset(u64::from(i) % copies * bytes);
                    let w = WeightPtr { at, factor: 1.0 };
                    fp4.product(&stream, w, act.ptr(), y.ptr(), n_in, n_out, rows)?;
                }
                end.record(&stream)?;
                end.synchronize()?;
                best[1] = best[1].min(end.elapsed_ms_since(&start)? / LAUNCHES as f32);
            }
        }
        let tops = 2.0 * values as f64 * f64::from(n_out) / f64::from(best[1]) / 1e9;
        println!(
            "{rows:5} rows: rounding {:.4} ms, product {:.4} ms, {tops:.0} TOPS",
            best[0], best[1]
        );
    }
    Ok(())
}
