//! Writes a smaller GGUF of a real `deepseek41` model, keeping the
//! embeddings, the output head and a chosen set of layers with all their real
//! tensors, renumbered from zero.
//!
//! ```sh
//! cargo run --release -p ares-model --example ds4_slice -- \
//!   --model DeepSeek-V4.1-Flash-1214-UD-IQ1_S-00001-of-00005.gguf \
//!   --out slice.gguf --layers 0,1,20,21
//! ```
//!
//! The Engram table (`per_layer_token_embd.weight`) and the `blk.N.engram_*`
//! tensors do not fit in a slice; they are left out together with the
//! `deepseek41.ple.*` and `deepseek41.engram.*` keys. The DSpark keys are left
//! out too because the drafter's tensors are not part of the slice. Every
//! other tensor is copied byte for byte, in its stored type.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::time::Instant;

use ares_gguf::{Gguf, GgufBuilder, Planned, TensorInfo, Writer};

const GLOBAL_TENSORS: &[&str] = &["token_embd.weight", "output_norm.weight", "output.weight"];

const COMMON_SUFFIXES: &[&str] = &[
    "attn_norm.weight",
    "attn_sinks.weight",
    "attn_q_a.weight",
    "attn_q_a_norm.weight",
    "attn_q_b.weight",
    "attn_kv.weight",
    "attn_kv_a_norm.weight",
    "attn_output_a.weight",
    "attn_output_b.weight",
    "hc_attn_fn.weight",
    "hc_attn_base.weight",
    "hc_attn_scale.weight",
    "hc_ffn_fn.weight",
    "hc_ffn_base.weight",
    "hc_ffn_scale.weight",
    "ffn_norm.weight",
    "ffn_gate_inp.weight",
    "exp_probs_b.bias",
    "exp_probs_b_vl.bias",
    "ffn_gate_shexp.weight",
    "ffn_up_shexp.weight",
    "ffn_down_shexp.weight",
    "ffn_gate_exps.weight",
    "ffn_up_exps.weight",
    "ffn_down_exps.weight",
];

const ENGRAM_SUFFIXES: &[&str] = &["engram_gate.weight", "engram_kv.weight"];

const REWRITTEN_KEYS: &[&str] = &[
    "deepseek41.block_count",
    "deepseek41.attention.compress_ratios",
    "deepseek41.attention.kv_source_layers",
    "deepseek41.attention.indexer.source_layers",
    "deepseek41.attention.indexer.candidate_source_layer",
    "deepseek41.swiglu_clamp_exp",
    "deepseek41.swiglu_clamp_shexp",
];

const CHUNK_BYTES: usize = 16 << 20;

struct Args {
    model: PathBuf,
    out: PathBuf,
    layers: Vec<usize>,
}

fn usage() -> &'static str {
    "usage: ds4_slice --model <shard1.gguf> --out <slice.gguf> [--layers 0,1,20,21]"
}

fn parse_layers(text: &str) -> Result<Vec<usize>, String> {
    let layers: Vec<usize> = text
        .split(',')
        .map(str::trim)
        .filter(|part| !part.is_empty())
        .map(|part| part.parse::<usize>().map_err(|_| format!("invalid layer number '{part}'")))
        .collect::<Result<_, _>>()?;
    if layers.is_empty() {
        return Err("--layers names no layer".into());
    }
    if layers.windows(2).any(|pair| pair[0] >= pair[1]) {
        return Err(format!("--layers {text:?} must be strictly increasing"));
    }
    Ok(layers)
}

fn parse_args() -> Result<Args, String> {
    let mut model = None;
    let mut out = None;
    let mut layers = vec![0, 1, 20, 21];
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        let mut value = |name: &str| args.next().ok_or_else(|| format!("{name} needs a value"));
        match arg.as_str() {
            "--model" => model = Some(PathBuf::from(value("--model")?)),
            "--out" => out = Some(PathBuf::from(value("--out")?)),
            "--layers" => layers = parse_layers(&value("--layers")?)?,
            "--help" | "-h" => {
                println!("{}", usage());
                std::process::exit(0);
            }
            other => return Err(format!("unknown option {other}")),
        }
    }
    let model = model.ok_or("--model is required")?;
    let out = out.ok_or("--out is required")?;
    if model == out {
        return Err("--out must not be the model file".into());
    }
    Ok(Args { model, out, layers })
}

fn uint_value(gguf: &Gguf, key: &str) -> Result<u64, String> {
    gguf.u64(key).ok_or_else(|| format!("metadata key '{key}' is missing or not an integer"))
}

fn uint_array(gguf: &Gguf, key: &str) -> Result<Vec<u64>, String> {
    let array = gguf
        .array(key)
        .ok_or_else(|| format!("metadata key '{key}' is missing or not an array"))?;
    array
        .iter()
        .map(|value| {
            value.as_u64().ok_or_else(|| format!("metadata key '{key}' holds a non-integer"))
        })
        .collect()
}

fn float_array(gguf: &Gguf, key: &str) -> Result<Vec<f32>, String> {
    let array = gguf
        .array(key)
        .ok_or_else(|| format!("metadata key '{key}' is missing or not an array"))?;
    array.to_f32_vec().ok_or_else(|| format!("metadata key '{key}' holds a non-float"))
}

fn drop_metadata_key(key: &str) -> bool {
    key == "split.no"
        || key == "split.count"
        || key == "split.tensors.count"
        || key.starts_with("deepseek41.ple.")
        || key.starts_with("deepseek41.engram.")
        || key == "deepseek41.embedding_length_per_layer_input"
        || key.starts_with("deepseek41.dspark.")
}

struct Entry<'g> {
    planned: Planned,
    info: &'g TensorInfo,
}

fn push_entry<'g>(entries: &mut Vec<Entry<'g>>, name: String, info: &'g TensorInfo) {
    entries.push(Entry { planned: Planned { name, dims: info.dims, ty: info.ty }, info });
}

fn run() -> Result<(), String> {
    let args = parse_args()?;
    let started = Instant::now();
    let gguf =
        Gguf::open(&args.model).map_err(|error| format!("{}: {error}", args.model.display()))?;
    let metadata_keys = gguf.raw_metadata().count();
    println!(
        "opened {}: {} part(s), {} tensors, {} metadata keys, {:.2} GiB",
        args.model.display(),
        gguf.n_parts(),
        gguf.tensors().len(),
        metadata_keys,
        gguf.file_size() as f64 / (1u64 << 30) as f64,
    );

    let block_count = uint_value(&gguf, "deepseek41.block_count")? as usize;
    let compress_ratios = uint_array(&gguf, "deepseek41.attention.compress_ratios")?;
    let kv_sources = uint_array(&gguf, "deepseek41.attention.kv_source_layers")?;
    let indexer_sources = uint_array(&gguf, "deepseek41.attention.indexer.source_layers")?;
    let candidate_source =
        uint_value(&gguf, "deepseek41.attention.indexer.candidate_source_layer")? as usize;
    let clamp_exp = float_array(&gguf, "deepseek41.swiglu_clamp_exp")?;
    let clamp_shexp = float_array(&gguf, "deepseek41.swiglu_clamp_shexp")?;
    let engram_layers: Vec<usize> = match gguf.array("deepseek41.ple.layers") {
        Some(array) => array
            .iter()
            .map(|value| {
                value.as_u64().and_then(|n| usize::try_from(n).ok()).ok_or_else(|| {
                    "metadata key 'deepseek41.ple.layers' holds a non-integer".to_owned()
                })
            })
            .collect::<Result<_, _>>()?,
        None => Vec::new(),
    };

    if block_count == 0 {
        return Err("deepseek41.block_count is 0".into());
    }
    if compress_ratios.len() < block_count {
        return Err(format!(
            "deepseek41.attention.compress_ratios has {} entries for {block_count} blocks",
            compress_ratios.len()
        ));
    }
    if clamp_exp.len() < block_count || clamp_shexp.len() < block_count {
        return Err(format!(
            "swiglu clamps have {} and {} entries for {block_count} blocks",
            clamp_exp.len(),
            clamp_shexp.len()
        ));
    }
    if candidate_source >= block_count {
        return Err(format!("candidate source layer {candidate_source} is beyond {block_count}"));
    }
    for &layer in kv_sources.iter().chain(indexer_sources.iter()) {
        if layer as usize >= block_count {
            return Err(format!("source layer {layer} is beyond {block_count}"));
        }
    }

    let mut old_to_new = HashMap::new();
    for (new, &old) in args.layers.iter().enumerate() {
        if old >= block_count {
            return Err(format!("layer {old} is beyond block_count {block_count}"));
        }
        if old_to_new.insert(old, new).is_some() {
            return Err(format!("layer {old} is listed twice"));
        }
    }

    let new_ratios: Vec<i32> = args.layers.iter().map(|&old| compress_ratios[old] as i32).collect();
    let new_kv_sources: Vec<u32> = args
        .layers
        .iter()
        .enumerate()
        .filter_map(|(new, &old)| kv_sources.contains(&(old as u64)).then_some(new as u32))
        .collect();
    let new_indexer_sources: Vec<u32> = args
        .layers
        .iter()
        .enumerate()
        .filter_map(|(new, &old)| indexer_sources.contains(&(old as u64)).then_some(new as u32))
        .collect();
    let new_candidate = *old_to_new.get(&candidate_source).ok_or_else(|| {
        format!(
            "candidate source layer {candidate_source} is not in --layers {:?}; the slice cannot keep its indexer",
            args.layers
        )
    })?;

    for (new, &old) in args.layers.iter().enumerate() {
        let ratio = compress_ratios[old];
        if ratio == 0 {
            continue;
        }
        let source =
            kv_sources.iter().copied().filter(|&layer| layer <= old as u64).max().ok_or_else(
                || format!("layer {old} has compression ratio {ratio} before any K/V source"),
            )?;
        if compress_ratios[source as usize] != ratio {
            return Err(format!(
                "layer {old} has compression ratio {ratio}, but its source layer {source} has {}",
                compress_ratios[source as usize]
            ));
        }
        if !old_to_new.contains_key(&(source as usize)) {
            return Err(format!(
                "selected layer {old} has compression ratio {ratio}, but its K/V source layer {source} is not selected"
            ));
        }
        let source_new = old_to_new[&(source as usize)];
        if !new_kv_sources.contains(&(source_new as u32)) {
            return Err(format!("new layer {new} lost its K/V source layer"));
        }
    }
    for (new, &ratio) in new_ratios.iter().enumerate() {
        if ratio == 0 {
            continue;
        }
        let source = new_kv_sources
            .iter()
            .copied()
            .filter(|&source| source as usize <= new)
            .max()
            .ok_or_else(|| {
                format!("new layer {new} has compression ratio {ratio} before any K/V source")
            })?;
        if new_ratios[source as usize] != ratio {
            return Err(format!(
                "new layer {new} has compression ratio {ratio}, but its source layer {source} has {}",
                new_ratios[source as usize]
            ));
        }
    }
    if new_ratios[new_candidate] == 0 {
        return Err(format!("candidate source layer {candidate_source} has compression ratio 0"));
    }
    let candidate_ratio = new_ratios[new_candidate];
    for (new, &ratio) in new_ratios.iter().enumerate().skip(new_candidate) {
        if ratio != candidate_ratio {
            return Err(format!(
                "new layer {new} has compression ratio {ratio}, but candidate source layer {new_candidate} has {candidate_ratio}"
            ));
        }
    }
    if !new_indexer_sources.contains(&(new_candidate as u32)) {
        return Err(format!(
            "candidate source layer {candidate_source} is not an indexer source layer"
        ));
    }
    for &source in &new_kv_sources {
        if !new_indexer_sources.contains(&source) {
            return Err(format!("new K/V source layer {source} is not an indexer source layer"));
        }
    }
    for (new, &source) in new_indexer_sources.iter().enumerate() {
        if new_ratios[source as usize] == 0 {
            return Err(format!("new indexer source layer {source} has compression ratio 0"));
        }
        if source as usize > new_candidate && new_ratios[source as usize] != candidate_ratio {
            return Err(format!(
                "new indexer source layer {source} has compression ratio {}, but candidate source layer {new_candidate} has {candidate_ratio}",
                new_ratios[source as usize]
            ));
        }
        if new > 0 && new_indexer_sources[new - 1] >= source {
            return Err("new indexer source layers are not strictly increasing".into());
        }
    }

    let new_clamp_exp: Vec<f32> = args.layers.iter().map(|&old| clamp_exp[old]).collect();
    let new_clamp_shexp: Vec<f32> = args.layers.iter().map(|&old| clamp_shexp[old]).collect();

    let mut globals: HashMap<&str, &TensorInfo> = HashMap::new();
    let mut layer_tensors: HashMap<usize, HashMap<String, &TensorInfo>> = HashMap::new();
    let mut omitted: Vec<String> = Vec::new();
    for info in gguf.tensors() {
        let name = info.name.as_str();
        if name == "per_layer_token_embd.weight" {
            omitted.push(name.to_owned());
            continue;
        }
        if let Some(global) = GLOBAL_TENSORS.iter().find(|&&global| global == name) {
            globals.insert(global, info);
            continue;
        }
        let Some(rest) = name.strip_prefix("blk.") else {
            return Err(format!("tensor '{name}' is not part of the slice"));
        };
        let (layer_text, suffix) =
            rest.split_once('.').ok_or_else(|| format!("tensor '{name}' has no layer suffix"))?;
        let old: usize =
            layer_text.parse().map_err(|_| format!("tensor '{name}' has no layer number"))?;
        if !old_to_new.contains_key(&old) {
            continue;
        }
        if suffix.starts_with("engram_") {
            omitted.push(name.to_owned());
            continue;
        }
        let entry = layer_tensors.entry(old).or_default();
        if entry.insert(suffix.to_owned(), info).is_some() {
            return Err(format!("tensor '{name}' appears twice"));
        }
    }

    for &global in GLOBAL_TENSORS {
        if !globals.contains_key(global) {
            return Err(format!("missing tensor '{global}'"));
        }
    }

    let mut entries: Vec<Entry> = Vec::new();
    for &global in GLOBAL_TENSORS {
        push_entry(&mut entries, global.to_owned(), globals[global]);
    }
    for (new, &old) in args.layers.iter().enumerate() {
        let found = layer_tensors.remove(&old).unwrap_or_default();
        let ratio = compress_ratios[old];
        let is_kv_source = kv_sources.contains(&(old as u64));
        let is_indexer_source = indexer_sources.contains(&(old as u64));
        let mut expected: Vec<&str> = COMMON_SUFFIXES.to_vec();
        if is_kv_source {
            expected.push("attn_compressor_kv.weight");
            expected.push("attn_compressor_norm.weight");
            if ratio > 1 {
                expected.push("attn_compressor_gate.weight");
            }
        }
        if is_indexer_source {
            expected.push("indexer.attn_q_b.weight");
            expected.push("indexer.proj.weight");
        }
        if is_kv_source {
            expected.push("indexer.attn_k.weight");
            expected.push("indexer.k_norm.weight");
        }
        let allowed: HashSet<&str> = expected.iter().copied().collect();
        for suffix in found.keys() {
            if !allowed.contains(suffix.as_str()) {
                return Err(format!("unexpected tensor 'blk.{old}.{suffix}'"));
            }
        }
        for &suffix in &expected {
            let info = found
                .get(suffix)
                .copied()
                .ok_or_else(|| format!("missing tensor 'blk.{old}.{suffix}'"))?;
            push_entry(&mut entries, format!("blk.{new}.{suffix}"), info);
        }
        if engram_layers.contains(&old) {
            for suffix in ENGRAM_SUFFIXES {
                let name = format!("blk.{old}.{suffix}");
                if gguf.tensor(&name).is_none() {
                    return Err(format!("missing tensor '{name}'"));
                }
            }
        }
    }

    let mut names = HashSet::new();
    let mut total_bytes = 0u64;
    for entry in &entries {
        if !names.insert(entry.planned.name.as_str()) {
            return Err(format!("output tensor '{}' appears twice", entry.planned.name));
        }
        let size = entry
            .planned
            .size()
            .ok_or_else(|| format!("tensor '{}' has no valid size", entry.planned.name))?;
        if size != entry.info.size {
            return Err(format!(
                "tensor '{}' has {} bytes in the file, but its shape and type give {size}",
                entry.planned.name, entry.info.size
            ));
        }
        total_bytes = total_bytes
            .checked_add(size)
            .ok_or_else(|| "the slice's tensor data overflows 64 bits".to_owned())?;
    }

    let mut meta = GgufBuilder::new();
    let mut dropped_keys = Vec::new();
    let mut rewritten_keys: Vec<&str> = Vec::new();
    for (key, ty, bytes) in gguf.raw_metadata() {
        if drop_metadata_key(key) {
            dropped_keys.push(key.to_owned());
            continue;
        }
        match key {
            "deepseek41.block_count" => {
                meta = meta.u32(key, args.layers.len() as u32);
                rewritten_keys.push(key);
            }
            "deepseek41.attention.compress_ratios" => {
                meta = meta.i32_array(key, &new_ratios);
                rewritten_keys.push(key);
            }
            "deepseek41.attention.kv_source_layers" => {
                meta = meta.u32_array(key, &new_kv_sources);
                rewritten_keys.push(key);
            }
            "deepseek41.attention.indexer.source_layers" => {
                meta = meta.u32_array(key, &new_indexer_sources);
                rewritten_keys.push(key);
            }
            "deepseek41.attention.indexer.candidate_source_layer" => {
                meta = meta.i32(key, new_candidate as i32);
                rewritten_keys.push(key);
            }
            "deepseek41.swiglu_clamp_exp" => {
                meta = meta.f32_array(key, &new_clamp_exp);
                rewritten_keys.push(key);
            }
            "deepseek41.swiglu_clamp_shexp" => {
                meta = meta.f32_array(key, &new_clamp_shexp);
                rewritten_keys.push(key);
            }
            _ => meta = meta.raw(key, ty, bytes),
        }
    }
    for &key in REWRITTEN_KEYS {
        if !rewritten_keys.contains(&key) {
            return Err(format!("metadata key '{key}' is missing from the model"));
        }
    }

    println!(
        "slice: {} tensors, {} bytes ({:.2} GiB) of tensor data",
        entries.len(),
        total_bytes,
        total_bytes as f64 / (1u64 << 30) as f64,
    );
    println!("layers {:?} -> 0..{}", args.layers, args.layers.len());
    println!(
        "compress_ratios {:?}, kv_source_layers {:?}, indexer.source_layers {:?}, candidate_source_layer {}",
        new_ratios, new_kv_sources, new_indexer_sources, new_candidate
    );
    println!("swiglu_clamp_exp {:?}, swiglu_clamp_shexp {:?}", new_clamp_exp, new_clamp_shexp);
    println!("rewritten metadata keys: {}", rewritten_keys.join(", "));
    if !omitted.is_empty() {
        println!("omitted tensors ({}): {}", omitted.len(), omitted.join(", "));
    }
    if !dropped_keys.is_empty() {
        println!("dropped metadata keys ({}): {}", dropped_keys.len(), dropped_keys.join(", "));
    }

    let planned: Vec<Planned> = entries.iter().map(|entry| entry.planned.clone()).collect();
    let mut writer = Writer::create(Path::new(&args.out), &meta, &planned)
        .map_err(|error| format!("{}: {error}", args.out.display()))?;
    for (index, entry) in entries.iter().enumerate() {
        let data = gguf.data(entry.info);
        let size = data.len();
        println!(
            "[{}/{}] {} ({}, {:?}, {:.1} MiB)",
            index + 1,
            entries.len(),
            entry.planned.name,
            entry.planned.ty,
            entry.planned.dims,
            size as f64 / (1u64 << 20) as f64,
        );
        for chunk in data.chunks(CHUNK_BYTES) {
            writer
                .write(chunk)
                .map_err(|error| format!("writing '{}': {error}", entry.planned.name))?;
        }
    }
    writer
        .finish(|_| Ok::<(), io::Error>(()))
        .map_err(|error| format!("{}: {error}", args.out.display()))?;

    let written =
        fs::metadata(&args.out).map_err(|error| format!("{}: {error}", args.out.display()))?;
    let check =
        Gguf::open_alone(&args.out).map_err(|error| format!("{}: {error}", args.out.display()))?;
    if check.tensors().len() != entries.len() {
        return Err(format!(
            "{}: wrote {} tensors, but {} are in its directory",
            args.out.display(),
            entries.len(),
            check.tensors().len()
        ));
    }
    println!(
        "wrote {}: {} bytes ({:.2} GiB), {} tensors, {:.1} s",
        args.out.display(),
        written.len(),
        written.len() as f64 / (1u64 << 30) as f64,
        check.tensors().len(),
        started.elapsed().as_secs_f64(),
    );
    Ok(())
}

fn main() {
    if let Err(error) = run() {
        eprintln!("ds4_slice: {error}");
        std::process::exit(1);
    }
}
