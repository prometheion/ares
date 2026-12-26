//! Finds what makes two runs of the same text on Flash-Next give other bits (#73): a tool for
//! development, not a part of the server.
//!
//! ```text
//! qwen4exp_bits --model FIRST_PART.gguf --texts a.txt,b.txt --order 0,1,0 [--devices 0,1]
//!     [--ram-gib 8] [--usage DIR] [--prompt 128] [--tokens 128] [--serve stream|model]
//!     [--spread auto|layers|pinned] [--probe] [--reopen] [--row-cache BYTES]
//! ```
//!
//! Opens the model through `Session` (the tiers filled from the usage profile in `--usage`, or
//! empty), and runs the texts in the order `--order` names, each in slot 0 after
//! `Session::restart`: its first `--prompt` tokens in steps of eight rows, then `--tokens` one a
//! step with the text's tokens as the tokens generated. Every step's logits are hashed; with
//! `--probe` every layer's outputs too (the core's, the experts' and the picks). Runs of the
//! same text are compared with the first run of it: the first step (and layer) that differs.
//! `--reopen` runs the first text once more in a session opened again.

use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::path::PathBuf;

use ares_cuda::{Device, Wait};
use ares_gguf::Gguf;
use ares_model::mixture::{
    LayerOut, ModelOptions, Options, Probe, Rows, Session, SessionOptions, Spread, Wanted,
    describe, profile_key,
};
use ares_model::pipeline::{Shape, Tensors};
use ares_runtime::expert_store::{ExpertProfile, Serve};
use ares_tokenizer::{EncodeOptions, Tokenizer};

type AnyError = Box<dyn std::error::Error>;

#[derive(Clone, Debug)]
struct Args {
    model: String,
    devices: Vec<u32>,
    ram_gib: f64,
    usage: Option<PathBuf>,
    texts: Vec<String>,
    order: Vec<usize>,
    prompt: usize,
    tokens: usize,
    serve: Serve,
    spread: String,
    probe: bool,
    reopen: bool,
    row_cache: Option<usize>,
    /// A directory of the logits' hashes of each text's first run in an earlier process.
    hashes: Option<PathBuf>,
}

fn parse() -> Result<Args, AnyError> {
    let mut it = std::env::args().skip(1);
    let mut args = Args {
        model: String::new(),
        devices: vec![0, 1],
        ram_gib: 8.0,
        usage: None,
        texts: Vec::new(),
        order: Vec::new(),
        prompt: 128,
        tokens: 128,
        serve: Serve::Stream,
        spread: "pinned".into(),
        probe: false,
        reopen: false,
        row_cache: None,
        hashes: None,
    };
    let list = |s: String| -> Vec<String> { s.split(',').map(str::to_owned).collect() };
    while let Some(flag) = it.next() {
        let mut value = || it.next().ok_or_else(|| format!("{flag} needs a value"));
        match flag.as_str() {
            "--model" => args.model = value()?,
            "--devices" => {
                args.devices = list(value()?).iter().map(|d| d.parse()).collect::<Result<_, _>>()?
            }
            "--ram-gib" => args.ram_gib = value()?.parse()?,
            "--usage" => args.usage = Some(value()?.into()),
            "--texts" => args.texts = list(value()?),
            "--order" => {
                args.order = list(value()?).iter().map(|d| d.parse()).collect::<Result<_, _>>()?
            }
            "--prompt" => args.prompt = value()?.parse()?,
            "--tokens" => args.tokens = value()?.parse()?,
            "--serve" => {
                args.serve = match value()?.as_str() {
                    "model" => Serve::Measured,
                    "stream" => Serve::Stream,
                    other => return Err(format!("--serve {other}: model or stream").into()),
                }
            }
            "--spread" => args.spread = value()?,
            "--probe" => args.probe = true,
            "--reopen" => args.reopen = true,
            "--row-cache" => args.row_cache = Some(value()?.parse()?),
            "--hashes" => args.hashes = Some(value()?.into()),
            other => return Err(format!("unknown argument {other}").into()),
        }
    }
    if args.model.is_empty() || args.texts.is_empty() {
        return Err("--model and --texts are needed".into());
    }
    if args.order.is_empty() {
        args.order = (0..args.texts.len()).collect();
    }
    Ok(args)
}

fn hash_f32(values: &[f32]) -> u64 {
    let mut h = DefaultHasher::new();
    for v in values {
        v.to_bits().hash(&mut h);
    }
    h.finish()
}

/// Per layer of a step: the hashes of the core's output, the experts' output and the picks.
#[derive(Default)]
struct Layers {
    hashes: Vec<(u64, u64, u64)>,
}

impl Probe for Layers {
    fn before(&mut self, _layer: usize) -> Option<Vec<f32>> {
        None
    }

    fn after(&mut self, _layer: usize, out: LayerOut<'_>) {
        let mut picks = DefaultHasher::new();
        out.picks.hash(&mut picks);
        self.hashes.push((hash_f32(out.core), hash_f32(out.ffn), picks.finish()));
    }
}

/// What one run of a text gave: per step the hash of the logits and the most likely token,
/// and with the probe per step and layer the hashes.
struct Run {
    text: usize,
    logits: Vec<u64>,
    top: Vec<u32>,
    layers: Vec<Vec<(u64, u64, u64)>>,
}

fn open<'g>(
    args: &Args,
    gguf: &'g Gguf,
    c: &Shape,
    w: &'g Tensors<'g>,
) -> Result<Session<'g>, AnyError> {
    let devices: Vec<Device> =
        args.devices.iter().map(|d| Device::open(*d, Wait::Spin)).collect::<Result<_, _>>()?;
    let spread = match args.spread.as_str() {
        "auto" => Spread::Auto,
        "layers" => Spread::Layers,
        "pinned" => Spread::Tensor {
            mixer: Some(0),
            core_share: Some(0.76),
            shared_on_mixer: Some(false),
            worker_shares: None,
        },
        other => return Err(format!("--spread {other}: auto, layers or pinned").into()),
    };
    let mut model = ModelOptions {
        part: Options { max_rows: 8, cells: 8192, logit_rows: 8, ..Options::default() },
        spread,
        serve: args.serve,
        ..ModelOptions::default()
    };
    if let Some(bytes) = args.row_cache {
        model.row_cache = bytes;
    }
    let opts = SessionOptions {
        model,
        ram_tier: Some((args.ram_gib * (1u64 << 30) as f64) as u64),
        ..SessionOptions::default()
    };
    let mut session = Session::open(gguf, c, w, devices, opts)?;
    if let Some(dir) = &args.usage {
        let key = profile_key(gguf, c);
        let profile = ExpertProfile::read(dir, &key)?
            .ok_or_else(|| format!("no usage profile {} in {}", key.file_name(), dir.display()))?;
        let (filled, took) = session.fill_from_profile(&profile)?;
        println!(
            "filled from the profile in {:.1} s: {} into VRAM, {} into RAM",
            took.as_secs_f64(),
            filled.vram,
            filled.ram
        );
    }
    let placement = session.placement();
    if let Some(tensor) = &placement.tensor {
        println!("expert shares {:?}, mixer {}", tensor.expert_share, tensor.mixer);
    }
    Ok(session)
}

fn run(
    args: &Args,
    session: &mut Session<'_>,
    text: usize,
    tokens: &[u32],
) -> Result<Run, AnyError> {
    session.restart(0)?;
    session.take_store_stats();
    let mut out = Run { text, logits: Vec::new(), top: Vec::new(), layers: Vec::new() };
    let started = std::time::Instant::now();
    let mut steps: Vec<&[u32]> = tokens[..args.prompt].chunks(8).collect();
    steps.extend(tokens[args.prompt..args.prompt + args.tokens].chunks(1));
    for chunk in steps {
        let rows = [Rows { slot: 0, tokens: chunk, direct: true, wanted: Wanted::Last }];
        if args.probe {
            let mut layers = Layers::default();
            session.step_probed(&rows, &mut layers)?;
            out.layers.push(layers.hashes);
        } else {
            session.step(&rows)?;
        }
        let logits = session.logits(0).ok_or("no logits")?;
        out.logits.push(hash_f32(logits));
        let top = logits.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map_or(0, |b| b.0);
        out.top.push(top as u32);
    }
    let stats = session.take_store_stats();
    println!(
        "text {text}: {} steps in {:.1} s; picks {}, hits {}, uploads {}, from disk {}, cpu {}",
        out.logits.len(),
        started.elapsed().as_secs_f64(),
        stats.picks,
        stats.hits,
        stats.uploads,
        stats.miss_from_disk,
        stats.cpu_experts,
    );
    Ok(out)
}

fn compare(first: &Run, again: &Run, label: &str) {
    let differ: Vec<usize> =
        (0..first.logits.len()).filter(|&i| first.logits[i] != again.logits[i]).collect();
    let tops = (0..first.top.len()).filter(|&i| first.top[i] != again.top[i]).count();
    let Some(&at) = differ.first() else {
        println!("{label}: text {}: every step the same bits", first.text);
        return;
    };
    let mut line = format!(
        "{label}: text {}: {} of {} steps differ, the first is step {at}; {tops} most likely \
         tokens differ",
        first.text,
        differ.len(),
        first.logits.len(),
    );
    if !first.layers.is_empty() {
        let (a, b) = (&first.layers[at], &again.layers[at]);
        if let Some(layer) = (0..a.len()).find(|&l| a[l] != b[l]) {
            let what = if a[layer].2 != b[layer].2 {
                "picks"
            } else if a[layer].0 != b[layer].0 {
                "core"
            } else {
                "experts"
            };
            line.push_str(&format!("; its first layer that differs is {layer} ({what})"));
        }
    }
    println!("{line}");
}

fn main() -> Result<(), AnyError> {
    let args = parse()?;
    let gguf = Gguf::open(&args.model)?;
    let (architecture, c) = describe(&gguf)?;
    let w = (architecture.tensors)(&gguf)?;
    let tokenizer = Tokenizer::from_gguf(&gguf)?;
    let texts: Vec<Vec<u32>> = args
        .texts
        .iter()
        .map(|path| -> Result<Vec<u32>, AnyError> {
            let plain = std::fs::read_to_string(path)?;
            let options = EncodeOptions { add_special: false, parse_special: false };
            let tokens = tokenizer.encode(&plain, options);
            if tokens.len() < args.prompt + args.tokens {
                return Err(format!("{path}: {} tokens", tokens.len()).into());
            }
            Ok(tokens)
        })
        .collect::<Result<_, _>>()?;
    let mut session = open(&args, &gguf, &c, &w)?;
    let mut firsts: Vec<Option<Run>> = (0..texts.len()).map(|_| None).collect();
    for (n, &text) in args.order.iter().enumerate() {
        let got = run(&args, &mut session, text, &texts[text])?;
        if let Some(dir) = &args.hashes {
            let path = dir.join(format!("text{text}-{}-{}.hash", args.prompt, args.tokens));
            match std::fs::read(&path) {
                Ok(bytes) => {
                    let logits =
                        bytes.as_chunks::<8>().0.iter().map(|b| u64::from_le_bytes(*b)).collect();
                    let earlier = Run { text, logits, top: got.top.clone(), layers: Vec::new() };
                    compare(&earlier, &got, &format!("run {n} against an earlier process"));
                }
                Err(_) => {
                    let bytes: Vec<u8> = got.logits.iter().flat_map(|h| h.to_le_bytes()).collect();
                    std::fs::write(&path, bytes)?;
                    println!("run {n}: text {text}: hashes written to {}", path.display());
                }
            }
        }
        match &firsts[text] {
            None => firsts[text] = Some(got),
            Some(first) => compare(first, &got, &format!("run {n}")),
        }
    }
    if args.reopen {
        drop(session);
        let mut session = open(&args, &gguf, &c, &w)?;
        let text = args.order[0];
        let got = run(&args, &mut session, text, &texts[text])?;
        if let Some(first) = &firsts[text] {
            compare(first, &got, "reopened");
        }
    }
    Ok(())
}
