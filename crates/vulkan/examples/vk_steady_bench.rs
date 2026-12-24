//! Runs a tile kernel without a break and says whether each launch takes the time of the
//! others: a kernel must not become slower while it runs. NVIDIA's driver looks at running
//! pipelines from threads of its own and may run a kernel in another form for a while (#533).
//!
//! ```sh
//! cargo run --release -p ares-vulkan --example vk_steady_bench -- \
//!     [--device N] [--seconds S] [--types iq2_xxs,iq1_s] [--rows 512]
//! ```
//!
//! For each second it prints the median and the longest time of a run of launches by type, and
//! at the end how much the slowest stretch took over the median, with the processor time of
//! the process's threads by name.

use std::collections::BTreeMap;
use std::time::{Duration, Instant};

use ares_core::GgmlType;
use ares_vulkan::{Device, DeviceBuffer, Event, Kernels, PrefillPath, Result, Stream};

const N_IN: u32 = 5120;
const N_OUT: u32 = 17408;
/// Launches of one timed run, and the runs the host is ahead of the device.
const RUN: usize = 4;
const AHEAD: usize = 6;

/// The processor time in ticks (10 ms) of each thread of this process, summed by name.
fn threads() -> BTreeMap<String, u64> {
    let mut sum = BTreeMap::new();
    for task in std::fs::read_dir("/proc/self/task").into_iter().flatten().flatten() {
        let Ok(stat) = std::fs::read_to_string(task.path().join("stat")) else { continue };
        let (Some(open), Some(close)) = (stat.find('('), stat.rfind(')')) else { continue };
        let fields: Vec<&str> = stat[close + 2..].split(' ').collect();
        let ticks = |i: usize| fields[i].parse::<u64>().unwrap_or(0);
        *sum.entry(stat[open + 1..close].to_owned()).or_insert(0) += ticks(11) + ticks(12);
    }
    sum
}

fn main() -> Result<()> {
    let (mut ordinal, mut seconds, mut rows) = (0u32, 10u64, 512u32);
    let mut types = "iq2_xxs,iq1_s,iq2_s".to_owned();
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        let value = args.next().unwrap_or_else(|| panic!("{arg} needs a value"));
        match arg.as_str() {
            "--device" => ordinal = value.parse().expect("a device"),
            "--seconds" => seconds = value.parse().expect("seconds"),
            "--rows" => rows = value.parse().expect("rows"),
            "--types" => types = value,
            other => panic!("unknown option {other}"),
        }
    }
    let types: Vec<GgmlType> = types
        .split(',')
        .map(|name| {
            let all = ares_core::ggml_type::ALL_TYPES;
            *all.iter().find(|t| t.name() == name).unwrap_or_else(|| panic!("no type {name}"))
        })
        .collect();
    let device = Device::open(ordinal)?;
    let kernels = Kernels::load(&device)?;
    let stream = Stream::new(&device)?;
    let path = PrefillPath::F16Flush;
    let mut weights = Vec::new();
    for &ty in &types {
        let bytes = ty.bytes_for(u64::from(N_OUT) * u64::from(N_IN)).expect("whole blocks");
        let buffer = DeviceBuffer::new(&device, bytes.next_multiple_of(4))?;
        // SAFETY: the whole buffer; small codes are a valid matrix of every type.
        unsafe { stream.fill(buffer.ptr(), 0x11, buffer.len() as usize)? };
        weights.push(buffer);
    }
    let act_bytes = Kernels::prefill_activation_bytes(path, N_IN, rows).next_multiple_of(4);
    let act = DeviceBuffer::new(&device, act_bytes)?;
    let y = DeviceBuffer::new(&device, u64::from(rows) * u64::from(N_OUT) * 4)?;
    // SAFETY: the whole buffer.
    unsafe { stream.fill(act.ptr(), 0x3c, act_bytes as usize)? };
    let events = (0..AHEAD)
        .map(|_| Ok((Event::timed(&device)?, Event::timed(&device)?)))
        .collect::<Result<Vec<_>>>()?;
    // The time since the start and the milliseconds a launch, by type.
    let mut times: Vec<Vec<(f64, f32)>> = vec![Vec::new(); types.len()];
    let begun = Instant::now();
    let mut run = 0;
    while begun.elapsed() < Duration::from_secs(seconds) {
        let (start, end) = &events[run % AHEAD];
        if run >= AHEAD {
            end.synchronize()?;
            let ms = end.elapsed_ms_since(start)? / RUN as f32;
            times[(run - AHEAD) % types.len()].push((begun.elapsed().as_secs_f64(), ms));
        }
        let t = run % types.len();
        start.record(&stream)?;
        for _ in 0..RUN {
            // SAFETY: the buffers hold the matrix, the rows and their products.
            unsafe {
                let (w, act, y) = (weights[t].ptr(), act.ptr(), y.ptr());
                kernels.matmul(&stream, types[t], path, w, act, y, N_IN, N_OUT, rows)?;
            }
        }
        end.record(&stream)?;
        run += 1;
    }
    stream.synchronize()?;
    println!("{}, {rows} rows, {N_OUT} x {N_IN}", device.info().name);
    for (ty, times) in types.iter().zip(&times) {
        let mut sorted: Vec<f32> = times.iter().map(|t| t.1).collect();
        sorted.sort_by(f32::total_cmp);
        let median = sorted[sorted.len() / 2];
        let slow: Vec<_> = times.iter().filter(|t| t.1 > median * 1.3).collect();
        println!(
            "{ty}: median {median:.3} ms, longest {:.3} ms, {} of {} runs over 1.3 times",
            sorted[sorted.len() - 1],
            slow.len(),
            times.len()
        );
        let mut line = String::new();
        for second in 0..seconds {
            let within = |t: &&(f64, f32)| t.0 >= second as f64 && t.0 < (second + 1) as f64;
            let most = times.iter().filter(within).map(|t| t.1).fold(0.0f32, f32::max);
            line += &format!(" {most:.2}");
        }
        println!("  longest by second:{line}");
    }
    println!("threads (10 ms of processor time): {:?}", threads());
    Ok(())
}
