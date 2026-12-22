//! Checks one `deepseek41` layer of a real model against an oracle's `.npy`
//! input and output (Phase 0.5 / 1.5 of the plan).
//!
//! ```sh
//! cargo run --release -p ares-model --example ds4_layer_check -- \
//!   --model model-00001-of-00005.gguf --layer 0 --ids 1,2,3,4,5,6,7,8 \
//!   --input layer0.in.npy --expected layer0.out.npy
//! ```

use std::path::PathBuf;

use ares_gguf::Gguf;
use ares_model::deepseek41::{Config, Reference, SequenceState, Weights};

struct Args {
    model: PathBuf,
    layer: usize,
    ids: Vec<u32>,
    input: PathBuf,
    expected: PathBuf,
    pre_in: Option<PathBuf>,
    pre_out: Option<PathBuf>,
    tolerance: f64,
    threads: usize,
}

struct Npy {
    shape: Vec<usize>,
    data: Vec<f32>,
}

fn read_npy(path: &PathBuf) -> Result<Npy, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    if bytes.len() < 10 || &bytes[..6] != b"\x93NUMPY" {
        return Err(format!("{}: not a .npy file", path.display()));
    }
    let major = bytes[6];
    let (header_len, header_at) = match major {
        1 => (u16::from_le_bytes([bytes[8], bytes[9]]) as usize, 10usize),
        2 | 3 => {
            if bytes.len() < 12 {
                return Err(format!("{}: truncated .npy header", path.display()));
            }
            (u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize, 12usize)
        }
        other => return Err(format!("{}: unsupported .npy version {other}", path.display())),
    };
    let header_end = header_at
        .checked_add(header_len)
        .filter(|&e| e <= bytes.len())
        .ok_or_else(|| format!("{}: truncated .npy header", path.display()))?;
    let header = std::str::from_utf8(&bytes[header_at..header_end])
        .map_err(|e| format!("{}: .npy header is not UTF-8: {e}", path.display()))?;
    if !header.contains("'descr': '<f4'") && !header.contains("\"descr\": \"<f4\"") {
        return Err(format!(
            "{}: expected little-endian float32, header: {header}",
            path.display()
        ));
    }
    if header.contains("'fortran_order': True") || header.contains("\"fortran_order\": True") {
        return Err(format!("{}: Fortran order is not supported", path.display()));
    }
    let shape_at = header
        .find("'shape':")
        .or_else(|| header.find("\"shape\":"))
        .ok_or_else(|| format!("{}: .npy header has no shape: {header}", path.display()))?;
    let open = header[shape_at..]
        .find('(')
        .ok_or_else(|| format!("{}: .npy shape has no '('", path.display()))?
        + shape_at;
    let close = header[open..]
        .find(')')
        .ok_or_else(|| format!("{}: .npy shape has no ')'", path.display()))?
        + open;
    let inner = header[open + 1..close].trim();
    let shape: Vec<usize> = if inner.is_empty() {
        Vec::new()
    } else {
        inner
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|s| {
                s.parse::<usize>().map_err(|e| format!("{}: shape {inner}: {e}", path.display()))
            })
            .collect::<Result<_, _>>()?
    };
    let count: usize = shape.iter().product();
    let data_bytes = &bytes[header_end..];
    if data_bytes.len() != count * 4 {
        return Err(format!(
            "{}: {} data bytes for {count} f32 values (shape {shape:?})",
            path.display(),
            data_bytes.len()
        ));
    }
    let data = data_bytes.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect();
    Ok(Npy { shape, data })
}

fn parse_args() -> Args {
    let mut args = std::env::args().skip(1);
    let mut model = None;
    let mut layer = 0usize;
    let mut ids = None;
    let mut input = None;
    let mut expected = None;
    let mut pre_in = None;
    let mut pre_out = None;
    let mut tolerance = 1e-3f64;
    let mut threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    while let Some(arg) = args.next() {
        let mut value = |name: &str| args.next().unwrap_or_else(|| panic!("{name} needs a value"));
        match arg.as_str() {
            "--model" => model = Some(PathBuf::from(value("--model"))),
            "--layer" => layer = value("--layer").parse().expect("layer number"),
            "--ids" => {
                ids = Some(
                    value("--ids")
                        .split(',')
                        .map(|s| s.trim().parse::<u32>().expect("token id"))
                        .collect::<Vec<_>>(),
                )
            }
            "--input" => input = Some(PathBuf::from(value("--input"))),
            "--expected" => expected = Some(PathBuf::from(value("--expected"))),
            "--pre-in" => pre_in = Some(PathBuf::from(value("--pre-in"))),
            "--pre-out" => pre_out = Some(PathBuf::from(value("--pre-out"))),
            "--tolerance" => tolerance = value("--tolerance").parse().expect("tolerance"),
            "--threads" => threads = value("--threads").parse().expect("threads"),
            other => panic!("unknown option {other}"),
        }
    }
    Args {
        model: model.expect("--model is required"),
        layer,
        ids: ids.expect("--ids is required"),
        input: input.expect("--input is required"),
        expected: expected.expect("--expected is required"),
        pre_in,
        pre_out,
        tolerance,
        threads: threads.max(1),
    }
}

fn compare(name: &str, got: &[f32], expected: &[f32], tolerance: f64) -> Result<(), String> {
    if got.len() != expected.len() {
        return Err(format!("{name}: {} values, expected {}", got.len(), expected.len()));
    }
    let mut max_abs = 0.0f64;
    let mut err2 = 0.0f64;
    let mut exp2 = 0.0f64;
    for (i, (&g, &e)) in got.iter().zip(expected).enumerate() {
        if !g.is_finite() {
            return Err(format!("{name}[{i}] is {g}"));
        }
        let d = f64::from(g) - f64::from(e);
        max_abs = max_abs.max(d.abs());
        err2 += d * d;
        exp2 += f64::from(e) * f64::from(e);
    }
    let rel_l2 = (err2 / exp2.max(1e-30)).sqrt();
    eprintln!(
        "{name}: max_abs={max_abs:.3e} rms_err={:.3e} rel_l2={rel_l2:.3e} (tol {tolerance:.1e})",
        (err2 / got.len().max(1) as f64).sqrt()
    );
    if rel_l2 > tolerance {
        return Err(format!("{name}: rel_l2 {rel_l2:.3e} is above {tolerance:.1e}"));
    }
    Ok(())
}

fn main() {
    let a = parse_args();
    let gguf = Gguf::open(&a.model).unwrap_or_else(|e| panic!("{}: {e}", a.model.display()));
    let config = Config::from_gguf(&gguf).expect("configuration");
    let weights = Weights::load(&gguf, &config).expect("weights");
    let reference = Reference::new(&config, &weights).threads(a.threads);

    let input = read_npy(&a.input).unwrap_or_else(|e| panic!("{e}"));
    let expected = read_npy(&a.expected).unwrap_or_else(|e| panic!("{e}"));
    let rows = a.ids.len();
    let wide = config.wide();
    let hc = config.hyper_connection.count;
    assert_eq!(input.shape.iter().product::<usize>(), rows * wide, "input shape {:?}", input.shape);
    assert_eq!(
        expected.shape.iter().product::<usize>(),
        rows * wide,
        "expected shape {:?}",
        expected.shape
    );
    let pre = match &a.pre_in {
        Some(path) => {
            let npy = read_npy(path).unwrap_or_else(|e| panic!("{e}"));
            assert_eq!(npy.data.len(), rows * hc, "pre-in has {} values", npy.data.len());
            npy.data
        }
        None => {
            let mut pre = vec![0.0f32; rows * hc];
            for row in 0..rows {
                pre[row * hc] = 1.0;
            }
            pre
        }
    };
    let state = SequenceState::new(&config);
    let (out, pre_out) = reference
        .block(a.layer, &state, &a.ids, &input.data, &pre)
        .unwrap_or_else(|e| panic!("{e}"));
    eprintln!("layer {} over {} tokens: ok", a.layer, rows);
    compare("residual", &out, &expected.data, a.tolerance).unwrap();
    if let Some(path) = &a.pre_out {
        let expected_pre = read_npy(path).unwrap_or_else(|e| panic!("{e}"));
        compare("pre", &pre_out, &expected_pre.data, a.tolerance).unwrap();
    }
    println!("layer {}: PASS", a.layer);
}
