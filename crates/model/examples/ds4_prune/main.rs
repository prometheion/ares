//! Makes the table of similar experts for `deepseek41` (DeepSeek-V4.1-Flash)
//! on the CPU, without opening a device: it calibrates activations and router
//! picks from texts through the CPU reference, then measures how alike two
//! experts' outputs are on the rows the router sends to each.
//!
//! ```text
//! ds4_prune calibrate --model MODEL.gguf --texts english.txt,german.txt,code.txt \
//!     --tokens 1024 --out cal.bin [--threads 12]
//! ds4_prune near --model MODEL.gguf --calibration cal.bin [--out TABLE_DIR | --dir DIR] \
//!     [--count 16] [--candidates 48] [--rows 16] [--threads 12] \
//!     [--layers 0..40]
//! ```
//!
//! `--model` may be a full model's first GGUF part or a `ds4_slice` of it;
//! the table is keyed by the model's profile key, so put it in the server's
//! profile directory (`--cache` or `~/.cache/ares`) beside the usage profile:
//! `--expert-prune similar:RANK` reads `<profile-key>.near` there. Without
//! `--out` or `--dir`, `near` writes into the default profile directory. The real
//! model's 40 x 384 experts take a long time on the CPU; calibrate on a slice
//! or fewer rows/texts first. Nothing here opens VRAM or loads expert weights
//! beyond decoding one matrix row at a time, and the calibration file is
//! `32 + rows * layers * 4 * (n_embd + 2 * top_k)` bytes.

use std::io::Write as _;
use std::path::PathBuf;
use std::time::Instant;

use ares_gguf::Gguf;
use ares_model::deepseek41::prune::{
    Calibration, CalibrationWriter, DEFAULT_CANDIDATES, DEFAULT_COUNT, DEFAULT_ROWS, NearOptions,
    compute_near,
};
use ares_model::deepseek41::runtime::{placement::profile_key, plan_layout};
use ares_model::deepseek41::{Config, Reference, SequenceState, Weights};
use ares_runtime::expert_store::ExpertNeighbours;
use ares_tokenizer::{EncodeOptions, Tokenizer};

type AnyError = Box<dyn std::error::Error>;

#[derive(Debug, Clone, PartialEq)]
struct Args {
    command: String,
    model: Option<PathBuf>,
    texts: Vec<String>,
    tokens: usize,
    out: Option<PathBuf>,
    dir: Option<PathBuf>,
    calibration: Option<PathBuf>,
    count: usize,
    candidates: usize,
    rows: usize,
    threads: usize,
    layers: Option<(usize, usize)>,
}

fn parse_layers(text: &str) -> Result<(usize, usize), String> {
    let (first, end) = text
        .split_once("..")
        .ok_or_else(|| format!("--layers {text}: expected FIRST..END (exclusive)"))?;
    let first: usize =
        first.trim().parse().map_err(|_| format!("--layers {text}: FIRST is not a number"))?;
    let end: usize =
        end.trim().parse().map_err(|_| format!("--layers {text}: END is not a number"))?;
    if first >= end {
        return Err(format!("--layers {text}: FIRST must be below END"));
    }
    Ok((first, end))
}

fn parse_args<I>(args: I) -> Result<Args, String>
where
    I: IntoIterator<Item = String>,
{
    let mut it = args.into_iter();
    let command = it.next().ok_or("a command: calibrate or near")?;
    if command != "calibrate" && command != "near" {
        return Err(format!("unknown command {command}: calibrate or near"));
    }
    let mut parsed = Args {
        command,
        model: None,
        texts: Vec::new(),
        tokens: 1024,
        out: None,
        dir: None,
        calibration: None,
        count: DEFAULT_COUNT,
        candidates: DEFAULT_CANDIDATES,
        rows: DEFAULT_ROWS,
        threads: std::thread::available_parallelism().map_or(1, |n| n.get()),
        layers: None,
    };
    while let Some(flag) = it.next() {
        let mut value = || it.next().ok_or_else(|| format!("{flag} needs a value"));
        match flag.as_str() {
            "--model" => parsed.model = Some(PathBuf::from(value()?)),
            "--texts" => {
                parsed.texts = value()?
                    .split(',')
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(str::to_owned)
                    .collect();
                if parsed.texts.is_empty() {
                    return Err("--texts names no file".into());
                }
            }
            "--tokens" => {
                parsed.tokens = value()?.parse().map_err(|_| "--tokens is not a number")?
            }
            "--out" => parsed.out = Some(PathBuf::from(value()?)),
            "--dir" => parsed.dir = Some(PathBuf::from(value()?)),
            "--calibration" => parsed.calibration = Some(PathBuf::from(value()?)),
            "--count" => parsed.count = value()?.parse().map_err(|_| "--count is not a number")?,
            "--candidates" => {
                parsed.candidates = value()?.parse().map_err(|_| "--candidates is not a number")?
            }
            "--rows" => parsed.rows = value()?.parse().map_err(|_| "--rows is not a number")?,
            "--threads" => {
                parsed.threads = value()?.parse().map_err(|_| "--threads is not a number")?
            }
            "--layers" => parsed.layers = Some(parse_layers(&value()?)?),
            other => return Err(format!("unknown argument {other}")),
        }
    }
    if parsed.model.is_none() {
        return Err("--model FILE is needed".into());
    }
    if parsed.threads == 0 {
        return Err("--threads must be at least 1".into());
    }
    match parsed.command.as_str() {
        "calibrate" => {
            if parsed.texts.is_empty() {
                return Err("calibrate needs --texts a.txt,b.txt".into());
            }
            if parsed.out.is_none() {
                return Err("calibrate needs --out FILE".into());
            }
            if parsed.dir.is_some() {
                return Err("calibrate takes --out FILE, not --dir".into());
            }
        }
        "near" => {
            if parsed.calibration.is_none() {
                return Err("near needs --calibration FILE".into());
            }
            if parsed.out.is_some() && parsed.dir.is_some() {
                return Err("name one of --out and --dir, not both".into());
            }
        }
        _ => {}
    }
    Ok(parsed)
}

fn calibrate(
    args: &Args,
    gguf: &Gguf,
    config: &Config,
    weights: &Weights<'_>,
) -> Result<(), AnyError> {
    let tokenizer = Tokenizer::from_gguf(gguf)?;
    let out = args.out.clone().ok_or("--out FILE is needed")?;
    let mut writer = CalibrationWriter::create(&out, config)?;
    let reference = Reference::new(config, weights).threads(args.threads);
    for path in &args.texts {
        let text = std::fs::read_to_string(path)?;
        let options = EncodeOptions { add_special: false, parse_special: false };
        let tokens = tokenizer.encode(&text, options);
        let take = tokens.len().min(args.tokens).min(config.n_ctx);
        if take == 0 {
            return Err(format!("{path} has no tokens to calibrate").into());
        }
        let mut state = SequenceState::new(config);
        let begun = Instant::now();
        let captures = reference.capture(&mut state, &tokens[..take])?;
        for row in &captures {
            writer.write_row(row)?;
        }
        eprintln!(
            "calibrated {take} tokens from {path} in {:.1} s ({} rows total)",
            begun.elapsed().as_secs_f64(),
            writer.rows()
        );
    }
    let rows = writer.rows();
    let path = writer.finish()?;
    println!("calibration: {rows} rows into {}", path.display());
    Ok(())
}

/// The cache directory the server keeps its profiles in.
fn default_profile_dir() -> Option<PathBuf> {
    if let Some(xdg) =
        std::env::var_os("XDG_CACHE_HOME").map(PathBuf::from).filter(|p| p.is_absolute())
    {
        return Some(xdg.join("ares"));
    }
    std::env::var_os("HOME")
        .filter(|home| !home.is_empty())
        .map(|home| PathBuf::from(home).join(".cache").join("ares"))
}

fn near(args: &Args, gguf: &Gguf, config: &Config, weights: &Weights<'_>) -> Result<(), AnyError> {
    let calibration_path = args.calibration.clone().ok_or("--calibration FILE is needed")?;
    let out = match (&args.out, &args.dir) {
        (Some(out), None) | (None, Some(out)) => out.clone(),
        (Some(_), Some(_)) => return Err("name one of --out and --dir, not both".into()),
        (None, None) => {
            default_profile_dir().ok_or("--out DIR is needed: no $XDG_CACHE_HOME or $HOME")?
        }
    };
    let layers = args.layers.map(|(a, b)| a..b).unwrap_or(0..config.n_layer);
    let calibration = Calibration::read(&calibration_path, config, layers.clone())?;
    let layout = plan_layout(config, weights)?;
    let shapes: Vec<_> = layout.layers.iter().map(|layer| layer.expert_shape).collect();
    let key = profile_key(gguf, config, &shapes);
    let options = NearOptions {
        count: args.count,
        candidates: args.candidates,
        rows: args.rows,
        threads: args.threads,
        layers,
    };
    let begun = Instant::now();
    let mut log = |line: &str| {
        println!("{line}");
        let _ = std::io::stdout().flush();
    };
    let table = compute_near(config, weights, &calibration, key, &out, &options, &mut log)?;
    println!(
        "table of {} entries per expert into {} in {:.1} s",
        table.count(),
        ExpertNeighbours::path(&key, &out).display(),
        begun.elapsed().as_secs_f64()
    );
    Ok(())
}

fn run() -> Result<(), AnyError> {
    let args = parse_args(std::env::args().skip(1))?;
    let path = args.model.clone().ok_or("--model FILE is needed")?;
    let gguf = Gguf::open(&path)?;
    let config = Config::from_gguf(&gguf)?;
    let weights = Weights::load(&gguf, &config)?;
    match args.command.as_str() {
        "calibrate" => calibrate(&args, &gguf, &config, &weights),
        "near" => near(&args, &gguf, &config, &weights),
        _ => unreachable!("parsed command"),
    }
}

fn main() {
    if let Err(error) = run() {
        eprintln!("ds4_prune: {error}");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn arguments_parse_and_unknown_ones_are_refused() {
        let args = parse_args(
            [
                "near",
                "--model",
                "m.gguf",
                "--calibration",
                "cal.bin",
                "--out",
                "tables",
                "--count",
                "4",
                "--layers",
                "1..3",
            ]
            .into_iter()
            .map(str::to_owned),
        )
        .unwrap();
        assert_eq!(args.command, "near");
        assert_eq!(args.count, 4);
        assert_eq!(args.layers, Some((1, 3)));
        let error =
            parse_args(["near", "--model", "m.gguf"].into_iter().map(str::to_owned)).unwrap_err();
        assert!(error.contains("--calibration"), "{error}");
        let with_dir = parse_args(
            ["near", "--model", "m.gguf", "--calibration", "c", "--dir", "tables"]
                .into_iter()
                .map(str::to_owned),
        )
        .unwrap();
        assert_eq!(with_dir.dir, Some(PathBuf::from("tables")));
        assert_eq!(with_dir.out, None);
        let both = parse_args(
            ["near", "--model", "m.gguf", "--calibration", "c", "--out", "a", "--dir", "b"]
                .into_iter()
                .map(str::to_owned),
        )
        .unwrap_err();
        assert!(both.contains("not both"), "{both}");
        let error = parse_args(
            ["near", "--model", "m.gguf", "--calibration", "c", "--out", "o", "--layers", "3..1"]
                .into_iter()
                .map(str::to_owned),
        )
        .unwrap_err();
        assert!(error.contains("FIRST must be below END"), "{error}");
        let error = parse_args(["other"].into_iter().map(str::to_owned)).unwrap_err();
        assert!(error.contains("unknown command"), "{error}");
    }
}
