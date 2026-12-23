//! Makes and converts the starting expert profile of a `deepseek41` model
//! (`docs/`, Project Maya's `data/expert-profile-ds4.bin` is MIT).
//!
//! ```text
//! ds4_profile key --model MODEL.gguf
//! ds4_profile convert --model MODEL.gguf --maya RAW_COUNTS.bin --out FILE
//! ds4_profile convert --model MODEL.gguf --maya RAW_COUNTS.bin --dir DIR
//! ds4_profile count --model MODEL.gguf --out FILE --text-file en.md --text-file de.md \
//!     --text-file code.rs --text-file run.sh
//! ds4_profile count --model MODEL.gguf --out FILE --ids corpus.ids
//! ds4_profile install --model MODEL.gguf --profile data/expert-profile-ds4.bin [--dir DIR]
//! ```
//!
//! `convert` reads Maya's raw little-endian `u32` counts (layer by layer,
//! expert by expert), such as `data/expert-profile-ds4.bin` in Project Maya,
//! and writes an Ares [`ExpertProfile`] under the model's key. `count` runs
//! the CPU reference over the token files (`--ids`, one sequence a line of
//! token ids, or `--text-file`, tokenized by the model's tokenizer), counts
//! the routed experts of every layer, weighs every input the same and scales
//! each layer to `--tokens` tokens' worth of picks (2048 by default), as
//! Maya's `tools/ds4/profile.py make` does. `install` checks a profile and
//! writes it under its key's name in the usage profile directory. `--dir`
//! defaults to the user's cache directory (`$XDG_CACHE_HOME/ares`,
//! `~/.cache/ares`).
//!
//! Ported in part from Project Maya (https://github.com/mw00/project-maya,
//! tools/ds4/profile.py at commit
//! 58ad9406b09306780e809c23f8ec70463f398b73, MIT); see THIRD-PARTY-NOTICES.

use std::error::Error;
use std::fs;
use std::path::{Path, PathBuf};

use ares_gguf::Gguf;
use ares_gpu::ExpertShape;
use ares_model::deepseek41::runtime::placement::profile_key;
use ares_model::deepseek41::runtime::plan_layout;
use ares_model::deepseek41::{Config, LogitRows, Reference, SequenceState, Weights};
use ares_model::deepseek41::{TOKENS, from_counts, from_maya};
use ares_runtime::expert_store::{ExpertProfile, ProfileKey};
use ares_tokenizer::{EncodeOptions, Tokenizer};

type AnyError = Box<dyn Error>;

const USAGE: &str = "usage: ds4_profile <key|convert|count|install> --model MODEL.gguf ...";

struct Args {
    model: Option<PathBuf>,
    maya: Option<PathBuf>,
    profile: Option<PathBuf>,
    out: Option<PathBuf>,
    dir: Option<PathBuf>,
    ids: Vec<PathBuf>,
    text: Vec<PathBuf>,
    tokens: u32,
    threads: usize,
}

impl Default for Args {
    fn default() -> Self {
        Self {
            model: None,
            maya: None,
            profile: None,
            out: None,
            dir: None,
            ids: Vec::new(),
            text: Vec::new(),
            tokens: TOKENS,
            threads: std::thread::available_parallelism().map_or(1, |n| n.get()),
        }
    }
}

fn parse(args: &[String]) -> Result<Args, AnyError> {
    let mut out = Args::default();
    let mut it = args.iter();
    while let Some(arg) = it.next() {
        let mut value = |name: &str| -> Result<String, AnyError> {
            it.next().cloned().ok_or_else(|| format!("{name} needs a value").into())
        };
        match arg.as_str() {
            "--model" => out.model = Some(PathBuf::from(value("--model")?)),
            "--maya" => out.maya = Some(PathBuf::from(value("--maya")?)),
            "--profile" => out.profile = Some(PathBuf::from(value("--profile")?)),
            "--out" => out.out = Some(PathBuf::from(value("--out")?)),
            "--dir" => out.dir = Some(PathBuf::from(value("--dir")?)),
            "--ids" => out.ids.push(PathBuf::from(value("--ids")?)),
            "--text-file" => out.text.push(PathBuf::from(value("--text-file")?)),
            "--tokens" => {
                let text = value("--tokens")?;
                out.tokens = text.parse().map_err(|_| format!("--tokens {text}: not a count"))?;
            }
            "--threads" => {
                let text = value("--threads")?;
                out.threads = text.parse().map_err(|_| format!("--threads {text}: not a count"))?;
            }
            other => return Err(format!("unknown option {other}").into()),
        }
    }
    Ok(out)
}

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

fn model_key(gguf: &Gguf) -> Result<(Config, ProfileKey), AnyError> {
    let config = Config::from_gguf(gguf)?;
    let weights = Weights::load(gguf, &config)?;
    let layout = plan_layout(&config, &weights)?;
    drop(weights);
    let shapes: Vec<ExpertShape> = layout.layers.iter().map(|layer| layer.expert_shape).collect();
    let key = profile_key(gguf, &config, &shapes);
    Ok((config, key))
}

fn write_profile(
    profile: &ExpertProfile,
    out: Option<&Path>,
    dir: Option<&Path>,
) -> Result<PathBuf, AnyError> {
    match (out, dir) {
        (Some(path), None) => {
            if let Some(parent) = path.parent().filter(|parent| !parent.as_os_str().is_empty()) {
                fs::create_dir_all(parent)?;
            }
            fs::write(path, profile.to_bytes())?;
            Ok(path.to_owned())
        }
        (None, Some(dir)) => Ok(profile.write(dir)?),
        (Some(_), Some(_)) => Err("name one of --out and --dir, not both".into()),
        (None, None) => Err("count and convert need --out FILE or --dir DIR".into()),
    }
}

fn parse_ids(bytes: &[u8], n_vocab: usize) -> Result<Vec<Vec<u32>>, AnyError> {
    let text = std::str::from_utf8(bytes).map_err(|_| "an --ids file must be UTF-8 text")?;
    let mut sequences = Vec::new();
    for (number, line) in text.lines().enumerate() {
        let line = line.split('#').next().unwrap_or("");
        let ids: Result<Vec<u32>, _> = line
            .split(|c: char| c.is_whitespace() || c == ',')
            .filter(|part| !part.is_empty())
            .map(|part| part.parse::<u32>())
            .collect();
        let ids = ids.map_err(|_| format!("line {}: not a token id list", number + 1))?;
        if let Some(&token) = ids.iter().find(|&&token| token as usize >= n_vocab) {
            return Err(
                format!("line {}: token {token} is outside the vocabulary", number + 1).into()
            );
        }
        if !ids.is_empty() {
            sequences.push(ids);
        }
    }
    if sequences.is_empty() {
        return Err("an --ids file holds no token ids".into());
    }
    Ok(sequences)
}

fn count_input(
    reference: &Reference<'_, '_>,
    config: &Config,
    sequences: &[Vec<u32>],
    path: &Path,
) -> Result<Vec<Vec<u64>>, AnyError> {
    let chunks = sequences.iter().flat_map(|ids| ids.chunks(config.n_ctx.max(1)));
    for chunk in chunks {
        let mut state = SequenceState::new(config);
        reference.forward(&mut state, chunk, LogitRows::None)?;
    }
    let counts = reference.take_route_counts().ok_or("route recording is off")?;
    let picked: u64 = counts.first().map_or(0, |row| row.iter().sum());
    if picked == 0 {
        return Err(format!("{}: no tokens were routed", path.display()).into());
    }
    Ok(counts)
}

fn run() -> Result<(), AnyError> {
    let args_vec: Vec<String> = std::env::args().skip(1).collect();
    let Some((command, rest)) = args_vec.split_first() else {
        return Err(USAGE.into());
    };
    let args = parse(rest)?;
    let model = args.model.as_ref().ok_or("--model is required")?;
    let gguf = Gguf::open(model)?;
    let (config, key) = model_key(&gguf)?;
    match command.as_str() {
        "key" => {
            let hex: String = key.fingerprint.iter().map(|b| format!("{b:02x}")).collect();
            println!("model: {} layers of {} experts", config.n_layer, config.experts.count);
            println!("profile key: {hex}");
            println!("file name: {}", key.file_name());
            Ok(())
        }
        "convert" => {
            let maya = args.maya.as_ref().ok_or("convert needs --maya FILE")?;
            let bytes = fs::read(maya).map_err(|e| format!("{}: {e}", maya.display()))?;
            let profile = from_maya(key, &bytes)?;
            let path = write_profile(&profile, args.out.as_deref(), args.dir.as_deref())?;
            println!(
                "{}: {} layers of {} experts, {} experts with heat, from Maya counts {}",
                path.display(),
                config.n_layer,
                config.experts.count,
                profile.known(),
                maya.display(),
            );
            Ok(())
        }
        "count" => {
            if args.ids.is_empty() && args.text.is_empty() {
                return Err("count needs at least one --ids FILE or --text-file FILE".into());
            }
            let weights = Weights::load(&gguf, &config)?;
            let reference =
                Reference::new(&config, &weights).threads(args.threads.max(1)).record_routes(true);
            let tokenizer =
                if args.text.is_empty() { None } else { Some(Tokenizer::from_gguf(&gguf)?) };
            let mut inputs = Vec::new();
            for path in &args.ids {
                let bytes = fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
                let sequences = parse_ids(&bytes, config.n_vocab)?;
                inputs.push(count_input(&reference, &config, &sequences, path)?);
            }
            for path in &args.text {
                let bytes = fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
                let ids = tokenizer
                    .as_ref()
                    .expect("a tokenizer for text files")
                    .encode(&bytes, EncodeOptions { add_special: false, parse_special: true });
                if ids.is_empty() {
                    return Err(format!("{}: the text has no tokens", path.display()).into());
                }
                let sequences = vec![ids];
                inputs.push(count_input(&reference, &config, &sequences, path)?);
            }
            let profile = from_counts(key, &inputs, config.experts.used as u32, args.tokens)?;
            let path = write_profile(&profile, args.out.as_deref(), args.dir.as_deref())?;
            println!(
                "{}: {} layers of {} experts, {} experts with heat, from {} input(s), {} tokens' \
                 worth a layer",
                path.display(),
                config.n_layer,
                config.experts.count,
                profile.known(),
                inputs.len(),
                args.tokens,
            );
            Ok(())
        }
        "install" => {
            let source = args.profile.as_ref().ok_or("install needs --profile FILE")?;
            let bytes = fs::read(source).map_err(|e| format!("{}: {e}", source.display()))?;
            let profile = ExpertProfile::from_bytes(&bytes, &key)?;
            let dir = match (&args.dir, default_profile_dir()) {
                (Some(dir), _) => dir.clone(),
                (None, Some(dir)) => dir,
                (None, None) => {
                    return Err("install: no --dir, $XDG_CACHE_HOME or $HOME".into());
                }
            };
            let path = profile.write(&dir)?;
            println!(
                "{}: installed ({} experts with heat, from {})",
                path.display(),
                profile.known(),
                source.display(),
            );
            Ok(())
        }
        other => Err(format!("unknown command {other}; {USAGE}").into()),
    }
}

fn main() {
    if let Err(error) = run() {
        eprintln!("ds4_profile: {error}");
        std::process::exit(1);
    }
}
