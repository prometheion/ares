//! What CUDA graphs save on a step of a dense model: the device time of one step of `qwen35`
//! on one device launched kernel by kernel, as the part runs it (its blocks in pieces recorded
//! as graphs) and recorded whole into one graph (`Harness::graph_probe`), in turn.
//!
//! ```sh
//! cargo run --release -p ares-model --example graph_probe -- MODEL.gguf \
//!     [--device N] [--at CELLS] [--rows 1,8,16] [--repeats N]
//! ```
//!
//! The step is run again on the same cells for every launch, so the text it would write is
//! nobody's: this measures time, not output.

use ares_cuda::{Device, Segment, Wait};
use ares_gguf::Gguf;
use ares_model::qwen35::device::{Harness, Options};
use ares_model::qwen35::{Config, Weights};

fn median(values: &[f64]) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    sorted.get(sorted.len() / 2).copied().unwrap_or(f64::NAN)
}

fn main() {
    let mut args = std::env::args().skip(1);
    let model = args.next().expect("the model file");
    let (mut device, mut at, mut rows, mut repeats) = (0u32, 1000u32, vec![1u32, 8, 16], 8usize);
    while let Some(flag) = args.next() {
        let value = args.next().unwrap_or_else(|| panic!("{flag} needs a value"));
        match flag.as_str() {
            "--device" => device = value.parse().expect("a device"),
            "--at" => at = value.parse().expect("cells"),
            "--rows" => rows = value.split(',').map(|r| r.parse().expect("rows")).collect(),
            "--repeats" => repeats = value.parse().expect("repeats"),
            _ => panic!("unknown option {flag}"),
        }
    }
    let device = Device::open(device, Wait::Block).expect("the device");
    let gguf = Gguf::open(&model).expect("the model file");
    let c = Config::from_gguf(&gguf).expect("the model's configuration");
    let w = Weights::load(&gguf, &c).expect("the weights");
    let widest = rows.iter().copied().max().unwrap_or(1);
    let opts = Options {
        max_rows: 256,
        logit_rows: widest,
        window_rows: widest,
        mtp: false,
        ..Options::default()
    };
    let cells = (at + 256 + widest).next_multiple_of(128);
    let began = std::time::Instant::now();
    let mut harness = Harness::open(&device, &c.shape(), &w.tensors(), &opts, 1, cells)
        .expect("the model on the device");
    println!("RES {}: opened in {:.1} s", device.info().name, began.elapsed().as_secs_f64());

    // The context: steps of 256 rows of made-up tokens up to `at`.
    let token = |i: u32| 1000 + (i * 7919) % 50_000;
    let mut position = 0u32;
    while position < at {
        let n = (at - position).min(256);
        let tokens: Vec<u32> = (position..position + n).map(token).collect();
        let segment =
            [Segment { row0: 0, n_rows: n, slot: 0, pos0: position as i32, direct: true }];
        harness.step(&segment, &tokens, &[n - 1]).expect("a step of the context");
        position += n;
    }

    for &n in &rows {
        let tokens: Vec<u32> = (at..at + n).map(token).collect();
        let segment = [Segment { row0: 0, n_rows: n, slot: 0, pos0: at as i32, direct: true }];
        let wanted: Vec<u32> = (0..n).collect();
        let probe = harness.graph_probe(&segment, &tokens, &wanted, repeats).expect("the probe");
        let as_f64 = |v: &[f32]| v.iter().map(|&ms| f64::from(ms)).collect::<Vec<f64>>();
        let (s, p, g) = (
            median(&as_f64(&probe.stream_ms)),
            median(&as_f64(&probe.pieces_ms)),
            median(&as_f64(&probe.graph_ms)),
        );
        println!(
            "RES {} {n} rows at {at}: launches {s:.3} ms, the part's pieces of graphs {p:.3} ms \
             ({:.3} less), one graph {g:.3} ms ({:.3} less, {:.2} us a node of {}); medians of \
             {repeats}; host: enqueue {:.3} ms, in pieces {:.3} ms, record whole {:.3} ms, \
             instantiate {:.3} ms (once), update {:.3} ms",
            device.info().name,
            s - p,
            s - g,
            (s - g) * 1e3 / probe.nodes.max(1) as f64,
            probe.nodes,
            median(&probe.enqueue_ms),
            median(&probe.pieces_enqueue_ms),
            median(&probe.capture_ms),
            probe.instantiate_ms,
            median(&probe.update_ms),
        );
        let round = |v: &[f32]| v.iter().map(|v| (v * 1e3).round() / 1e3).collect::<Vec<_>>();
        println!(
            "RES   launches {:?}\nRES   pieces   {:?}\nRES   one      {:?}",
            round(&probe.stream_ms),
            round(&probe.pieces_ms),
            round(&probe.graph_ms)
        );
    }
}
