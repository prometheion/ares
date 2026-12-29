//! Measures what a read-ahead of experts could know before a router has run:
//! a tool for development, not a part of the server.
//!
//! ```text
//! qwen4exp_predict record --model FIRST_PART.gguf --out DIR [--devices 0]
//!     [--text-file german.txt,code.txt] [--prompt 256] [--generate 128] [--ram-gib 9]
//! qwen4exp_predict analyze --model FIRST_PART.gguf --in DIR/german.q4hid,DIR/code.q4hid
//!     [--threads 12] [--rows 400]
//! qwen4exp_predict export --model FIRST_PART.gguf --in DIR/a.q4hid,DIR/b.q4hid
//!     --out DIR [--layer T] [--threads N]
//!     (--in lists the fitting recordings first, then the judging ones)
//! qwen4exp_predict drive --model FIRST_PART.gguf [--experts 160] [--class demand|prefetch]
//! ```
//!
//! - `record` runs the model on the GPUs: every text file is put into a chat
//!   prompt (the first `--prompt` tokens of it), read in probed steps, and
//!   answered greedily for `--generate` tokens. For every row and layer it
//!   writes the residual behind the layer, the output of the layer's first
//!   half, the router's picks, and which tier held every expert of the layer
//!   when the row's step began.
//! - `drive` reads experts of the file with 1 to 32 of them in flight and
//!   says how long one takes and what the drive delivers: what a read-ahead
//!   can hide a read behind, and how many reads it may keep in flight.
//! - `analyze` needs no GPU. For every row and every layer `T` it asks each
//!   candidate what it would have named for `T` before the router of `T` ran,
//!   and compares that with the picks: the router of `T` on the residual of
//!   an earlier point (through the mixer of `T`), the router of `T` on the
//!   input an earlier layer's own router read, the picks of the row before,
//!   the picks the same token had the last time, and the most used experts.
//! - `export` needs no GPU. For one target layer `T` and every distance
//!   `d = 1..=4`, it writes in plain little-endian files with `meta.json` the
//!   inputs of the three guesses, the real router logits of `T`, the recorded
//!   picks and the tiers, for the Python fit (`tools/prefetch/router_fit.py`).
//!   It uses every thread by default, but the reference's scalar f64 arithmetic
//!   makes it slow: about 15 s (35B) and 48 s (Flash-Next) per text and layer
//!   on the development host, so a full run takes hours.

use std::collections::HashMap;
use std::io::{BufReader, BufWriter, Read as _, Write as _};
use std::os::unix::fs::FileExt;
use std::path::Path;
use std::sync::Mutex;
use std::time::Instant;

use ares_cuda::{Device, Wait};
use ares_gguf::Gguf;
use ares_model::mixture::{
    LayerOut, ModelOptions, Options, Probe, Rows, Session, SessionOptions, Wanted, describe,
};
use ares_model::qwen4exp::{Config, Reference, Weights};
use ares_tokenizer::{ChatOptions, EncodeOptions, Message, Tokenizer};

type AnyError = Box<dyn std::error::Error>;

const MAGIC: &[u8; 4] = b"Q4HD";

/// The dimensions a recording was made with.
#[derive(Clone, Copy, Debug)]
struct Dims {
    n_layer: usize,
    wide: usize,
    n_embd: usize,
    used: usize,
    n_experts: usize,
}

/// One row of a recording.
struct Row {
    /// Whether the row was generated (otherwise it is a row of the prompt).
    generated: bool,
    token: u32,
    /// Per layer and expert: 0 in no tier, 1 in RAM, 2 in VRAM, when the step began.
    tier: Vec<u8>,
    /// Per layer the picks, in rank order.
    picks: Vec<u32>,
    /// Per layer the residual behind it.
    residual: Vec<f32>,
    /// Per layer the output of its first half.
    core: Vec<f32>,
}

fn write_f32(out: &mut impl std::io::Write, values: &[f32]) -> std::io::Result<()> {
    for v in values {
        out.write_all(&v.to_le_bytes())?;
    }
    Ok(())
}

fn read_f32(input: &mut impl std::io::Read, n: usize) -> std::io::Result<Vec<f32>> {
    let mut bytes = vec![0u8; n * 4];
    input.read_exact(&mut bytes)?;
    Ok(bytes.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect())
}

fn read_u32(input: &mut impl std::io::Read, n: usize) -> std::io::Result<Vec<u32>> {
    let mut bytes = vec![0u8; n * 4];
    input.read_exact(&mut bytes)?;
    Ok(bytes.as_chunks::<4>().0.iter().map(|b| u32::from_le_bytes(*b)).collect())
}

/// Keeps what every layer of a probed step left.
struct Keep {
    dims: Dims,
    rows: usize,
    residual: Vec<Vec<f32>>,
    core: Vec<Vec<f32>>,
    picks: Vec<Vec<Vec<u32>>>,
}

impl Probe for Keep {
    fn before(&mut self, _layer: usize) -> Option<Vec<f32>> {
        None
    }

    fn after(&mut self, layer: usize, out: LayerOut<'_>) {
        debug_assert_eq!(out.residual.len(), self.rows * self.dims.wide);
        self.residual[layer] = out.residual.to_vec();
        self.core[layer] = out.core.to_vec();
        self.picks[layer] = out.picks;
    }
}

fn arg_map() -> Result<(String, HashMap<String, String>), AnyError> {
    let mut args = std::env::args().skip(1);
    let mode = args.next().ok_or("record or analyze")?;
    let mut map = HashMap::new();
    while let Some(flag) = args.next() {
        let value = args.next().ok_or_else(|| format!("{flag} needs a value"))?;
        map.insert(flag, value);
    }
    Ok((mode, map))
}

fn record(args: &HashMap<String, String>) -> Result<(), AnyError> {
    let model = args.get("--model").ok_or("--model FILE is needed")?;
    let out_dir = args.get("--out").ok_or("--out DIR is needed")?;
    let n_prompt: usize = args.get("--prompt").map_or(Ok(256), |v| v.parse())?;
    let n_generate: usize = args.get("--generate").map_or(Ok(128), |v| v.parse())?;
    let devices: Vec<u32> = args
        .get("--devices")
        .map_or("0", String::as_str)
        .split(',')
        .map(str::parse)
        .collect::<Result<_, _>>()?;
    if devices.len() != 1 {
        return Err("the recording runs on one device: the store's layers are the model's".into());
    }
    let gguf = Gguf::open(model)?;
    let (architecture, c) = describe(&gguf)?;
    let w = (architecture.tensors)(&gguf)?;
    let opts = SessionOptions {
        model: ModelOptions {
            part: Options { cells: 2048, ..Options::default() },
            ..ModelOptions::default()
        },
        ram_tier: args
            .get("--ram-gib")
            .map(|g| g.parse::<f64>().map(|g| (g * (1u64 << 30) as f64) as u64))
            .transpose()?,
        ..SessionOptions::default()
    };
    let devices: Vec<Device> =
        devices.iter().map(|d| Device::open(*d, Wait::Spin)).collect::<Result<_, _>>()?;
    let mut session = Session::open(&gguf, &c, &w, devices, opts)?;
    let tokenizer = Tokenizer::from_gguf(&gguf)?;
    let dims = Dims {
        n_layer: c.n_layer(),
        wide: c.wide(),
        n_embd: c.n_embd,
        used: c.experts().used,
        n_experts: c.experts().count,
    };
    let texts = args.get("--text-file").ok_or("--text-file A.txt,B.txt is needed")?;
    for path in texts.split(',') {
        let name =
            std::path::Path::new(path).file_stem().and_then(|s| s.to_str()).unwrap_or("text");
        let text = std::fs::read_to_string(path)?;
        // The text is cut to the prompt length by tokens, then asked about.
        let plain = EncodeOptions { add_special: false, parse_special: false };
        let ids = tokenizer.encode(&text, plain);
        let cut = tokenizer.decode(&ids[..ids.len().min(n_prompt)], false)?;
        let cut = String::from_utf8_lossy(&cut);
        let question = "Continue this in your own words, in the language and the form of the text.";
        let chat = ChatOptions { enable_thinking: false, ..ChatOptions::default() };
        let prompt = tokenizer.render_chat(
            &[Message::new("user", format!("{cut}\n\n{question}"))],
            &[],
            &chat,
        )?;
        let tokens =
            tokenizer.encode(&prompt, EncodeOptions { add_special: true, parse_special: true });
        let file = std::fs::File::create(format!("{out_dir}/{name}.q4hid"))?;
        let mut out = BufWriter::with_capacity(8 << 20, file);
        out.write_all(MAGIC)?;
        for v in [dims.n_layer, dims.wide, dims.n_embd, dims.used, dims.n_experts] {
            out.write_all(&(v as u32).to_le_bytes())?;
        }
        session.restart(0)?;
        let started = Instant::now();
        let mut rows_written = 0usize;
        let mut step =
            |session: &mut Session<'_>, tokens: &[u32], generated: bool| -> Result<u32, AnyError> {
                // Where every expert is before the step.
                let store = session.store();
                let mut tier = vec![0u8; dims.n_layer * dims.n_experts];
                for layer in 0..dims.n_layer {
                    for expert in 0..dims.n_experts {
                        tier[layer * dims.n_experts + expert] =
                            if store.in_vram(layer, expert as u32) {
                                2
                            } else {
                                u8::from(store.in_ram(layer, expert as u32))
                            };
                    }
                }
                drop(store);
                let mut keep = Keep {
                    dims,
                    rows: tokens.len(),
                    residual: vec![Vec::new(); dims.n_layer],
                    core: vec![Vec::new(); dims.n_layer],
                    picks: vec![Vec::new(); dims.n_layer],
                };
                let picks = session.step_probed(
                    &[Rows { slot: 0, tokens, direct: true, wanted: Wanted::Last }],
                    &mut keep,
                )?;
                let pick = picks[0];
                for (row, token) in tokens.iter().enumerate() {
                    out.write_all(&[u8::from(generated)])?;
                    out.write_all(&token.to_le_bytes())?;
                    out.write_all(&tier)?;
                    for picks in keep.picks.iter().take(dims.n_layer) {
                        for id in &picks[row] {
                            out.write_all(&id.to_le_bytes())?;
                        }
                    }
                    for residual in keep.residual.iter().take(dims.n_layer) {
                        write_f32(&mut out, &residual[row * dims.wide..][..dims.wide])?;
                    }
                    for core in keep.core.iter().take(dims.n_layer) {
                        write_f32(&mut out, &core[row * dims.n_embd..][..dims.n_embd])?;
                    }
                    rows_written += 1;
                }
                Ok(pick)
            };
        let mut pick = 0;
        for chunk in tokens.chunks(8) {
            pick = step(&mut session, chunk, false)?;
        }
        let mut reply = Vec::new();
        for _ in 0..n_generate {
            if tokenizer.is_end_of_generation(pick) {
                break;
            }
            reply.push(pick);
            pick = step(&mut session, &[pick], true)?;
        }
        out.flush()?;
        println!(
            "{name}: {} prompt rows, {} generated, {rows_written} rows written in {:.1} s\n  -> {:?}",
            tokens.len(),
            reply.len(),
            started.elapsed().as_secs_f64(),
            String::from_utf8_lossy(&tokenizer.decode(&reply, false)?)
        );
    }
    Ok(())
}

fn load(path: &str, limit: usize) -> Result<(Dims, Vec<Row>), AnyError> {
    let mut input = BufReader::with_capacity(8 << 20, std::fs::File::open(path)?);
    let mut magic = [0u8; 4];
    input.read_exact(&mut magic)?;
    if &magic != MAGIC {
        return Err(format!("{path} is not a recording").into());
    }
    let head = read_u32(&mut input, 5)?;
    let dims = Dims {
        n_layer: head[0] as usize,
        wide: head[1] as usize,
        n_embd: head[2] as usize,
        used: head[3] as usize,
        n_experts: head[4] as usize,
    };
    let mut rows = Vec::new();
    loop {
        let mut kind = [0u8; 1];
        if input.read_exact(&mut kind).is_err() {
            break;
        }
        let token = read_u32(&mut input, 1)?[0];
        let mut tier = vec![0u8; dims.n_layer * dims.n_experts];
        input.read_exact(&mut tier)?;
        let picks = read_u32(&mut input, dims.n_layer * dims.used)?;
        let residual = read_f32(&mut input, dims.n_layer * dims.wide)?;
        let core = read_f32(&mut input, dims.n_layer * dims.n_embd)?;
        rows.push(Row { generated: kind[0] != 0, token, tier, picks, residual, core });
        if rows.len() >= limit {
            break;
        }
    }
    Ok((dims, rows))
}

/// The experts of the `k` largest logits, largest first.
fn top(logits: &[f32], k: usize) -> Vec<u32> {
    let mut order: Vec<u32> = (0..logits.len() as u32).collect();
    order.sort_by(|&a, &b| logits[b as usize].total_cmp(&logits[a as usize]));
    order.truncate(k);
    order
}

/// The most experts a candidate names per row and layer.
const DEPTH: usize = 48;
/// The numbers of named experts the tables show.
const WIDTHS: [usize; 5] = [10, 16, 24, 32, 48];
/// The farthest distance, in layers.
const FAR: usize = 4;

/// What a candidate named for one row and layer, most likely first.
type Named = Vec<u32>;

/// The lists of the router candidates of one row: per target layer and distance.
#[derive(Default, Clone)]
struct Routed {
    /// Router of `T` through the mixer of `T` on the residual in the middle of layer
    /// `T - d` (where that layer's own router reads), `d` in `0..=FAR`; `d = 0` is the
    /// router itself and checks the recording.
    mid: Vec<Vec<Named>>,
    /// The same on the residual behind layer `T - d`, `d` in `1..=FAR`.
    end: Vec<Vec<Named>>,
    /// Router of `T` on the input the router of layer `T - d` read, `d` in `1..=FAR`.
    input: Vec<Vec<Named>>,
}

fn routed(reference: &Reference<'_, '_>, dims: Dims, row: &Row) -> Routed {
    let (n_layer, wide, n) = (dims.n_layer, dims.wide, dims.n_embd);
    let residual = |layer: usize| &row.residual[layer * wide..(layer + 1) * wide];
    // The residual in the middle of every layer but the first, and what its router read.
    let mut mid: Vec<Vec<f32>> = vec![Vec::new(); n_layer];
    let mut input: Vec<Vec<f32>> = vec![Vec::new(); n_layer];
    for layer in 1..n_layer {
        mid[layer] = reference.after_core(
            layer,
            residual(layer - 1),
            &row.core[layer * n..(layer + 1) * n],
            1,
        );
        input[layer] = reference.expert_input(layer, &mid[layer], 1);
    }
    let mut out = Routed {
        mid: vec![vec![Vec::new(); FAR + 1]; n_layer],
        end: vec![vec![Vec::new(); FAR + 1]; n_layer],
        input: vec![vec![Vec::new(); FAR + 1]; n_layer],
    };
    for target in 1..n_layer {
        for d in 0..=FAR {
            if target > d {
                let m = if d == 0 {
                    input[target].clone()
                } else {
                    reference.expert_input(target, &mid[target - d], 1)
                };
                out.mid[target][d] = top(&reference.router_logits(target, &m, 1), DEPTH);
            }
            if d >= 1 && target >= d {
                let m = reference.expert_input(target, residual(target - d), 1);
                out.end[target][d] = top(&reference.router_logits(target, &m, 1), DEPTH);
            }
            if d >= 1 && target > d {
                out.input[target][d] =
                    top(&reference.router_logits(target, &input[target - d], 1), DEPTH);
            }
        }
    }
    out
}

/// Hits and sizes of one candidate at one width.
#[derive(Clone, Copy, Default)]
struct Tally {
    /// Picks, and those of them the candidate named.
    picks: u64,
    found: u64,
    /// Experts the candidate named.
    named: u64,
    /// The same over what no tier held when the step began: picks only on the file, those
    /// named, and named experts that were only on the file (what a read-ahead would read)
    /// with those of them that were picked.
    cold_picks: u64,
    cold_found: u64,
    cold_named: u64,
    cold_used: u64,
}

impl Tally {
    fn add(&mut self, named: &[u32], picks: &[u32], tier: &[u8]) {
        self.picks += picks.len() as u64;
        self.named += named.len() as u64;
        for pick in picks {
            let hit = named.contains(pick);
            self.found += u64::from(hit);
            if tier[*pick as usize] == 0 {
                self.cold_picks += 1;
                self.cold_found += u64::from(hit);
            }
        }
        for expert in named {
            if tier[*expert as usize] == 0 {
                self.cold_named += 1;
                self.cold_used += u64::from(picks.contains(expert));
            }
        }
    }

    fn line(&self) -> String {
        let pct = |a: u64, b: u64| if b == 0 { f64::NAN } else { 100.0 * a as f64 / b as f64 };
        format!(
            "recall {:5.1} % precision {:5.1} % | on the file only: recall {:5.1} % of {:6} picks, \
             {:5.1} % of {:6} named were picked",
            pct(self.found, self.picks),
            pct(self.found, self.named),
            pct(self.cold_found, self.cold_picks),
            self.cold_picks,
            pct(self.cold_used, self.cold_named),
            self.cold_named,
        )
    }
}

/// The tallies of every candidate: by name, then by width.
#[derive(Default)]
struct Board {
    names: Vec<String>,
    tallies: Vec<[Tally; WIDTHS.len()]>,
    /// For the candidates that are shown per layer: per layer the tally at 16 named.
    by_layer: HashMap<String, Vec<Tally>>,
}

impl Board {
    fn add(
        &mut self,
        name: &str,
        layer: usize,
        n_layer: usize,
        list: &[u32],
        picks: &[u32],
        tier: &[u8],
    ) {
        let at = self.names.iter().position(|n| n == name).unwrap_or_else(|| {
            self.names.push(name.to_owned());
            self.tallies.push([Tally::default(); WIDTHS.len()]);
            self.names.len() - 1
        });
        for (w, width) in WIDTHS.iter().enumerate() {
            self.tallies[at][w].add(&list[..list.len().min(*width)], picks, tier);
        }
        let per =
            self.by_layer.entry(name.to_owned()).or_insert_with(|| vec![Tally::default(); n_layer]);
        per[layer].add(&list[..list.len().min(16)], picks, tier);
    }
}

fn analyze(args: &HashMap<String, String>) -> Result<(), AnyError> {
    let model = args.get("--model").ok_or("--model FILE is needed")?;
    let inputs = args.get("--in").ok_or("--in A.q4hid,B.q4hid is needed")?;
    let threads: usize = args.get("--threads").map_or(Ok(12), |v| v.parse())?;
    let limit: usize = args.get("--rows").map_or(Ok(usize::MAX), |v| v.parse())?;
    let only_generated = args.get("--only").is_some_and(|v| v == "generated");
    let gguf = Gguf::open(model)?;
    let c = Config::from_gguf(&gguf)?;
    c.shape().check_mixture()?;
    let w = Weights::load(&gguf, &c)?;
    println!(
        "{} layers, {} experts of which {} are picked, mixer rank {}, {} streams of {}",
        c.n_layer,
        c.experts().count,
        c.experts().used,
        c.mixer_rank,
        c.n_stream,
        c.n_embd
    );
    for path in inputs.split(',') {
        let (dims, rows) = load(path, limit)?;
        let started = Instant::now();
        // The router candidates of every row, in parallel over the rows.
        let lists: Vec<Mutex<Option<Routed>>> = rows.iter().map(|_| Mutex::new(None)).collect();
        let next = std::sync::atomic::AtomicUsize::new(0);
        std::thread::scope(|scope| {
            for _ in 0..threads {
                scope.spawn(|| {
                    let reference = Reference::new(&c, &w).threads(1);
                    loop {
                        let at = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if at >= rows.len() {
                            break;
                        }
                        if only_generated && !rows[at].generated {
                            continue;
                        }
                        let made = routed(&reference, dims, &rows[at]);
                        *lists[at].lock().unwrap_or_else(|e| e.into_inner()) = Some(made);
                    }
                });
            }
        });
        let lists: Vec<Routed> = lists
            .into_iter()
            .map(|m| m.into_inner().unwrap_or_else(|e| e.into_inner()).unwrap_or_default())
            .collect();
        println!(
            "\n== {path}: {} rows ({} generated), candidates computed in {:.0} s",
            rows.len(),
            rows.iter().filter(|r| r.generated).count(),
            started.elapsed().as_secs_f64()
        );

        for generated in [false, true] {
            if only_generated && !generated {
                continue;
            }
            let mut board = Board::default();
            // Per candidate and rank of its list: named experts that were only on the
            // file, and those of them that were picked.
            let mut by_rank: HashMap<String, Vec<(u64, u64)>> = HashMap::new();
            // What the same token picked the last time, and how often every expert was
            // picked so far, per layer.
            let mut by_token: HashMap<u32, Vec<u32>> = HashMap::new();
            let mut counts = vec![0u32; dims.n_layer * dims.n_experts];
            let mut before: Option<&Row> = None;
            let mut before_routed: Option<&Routed> = None;
            for (row, routed) in rows.iter().zip(&lists) {
                let counted = row.generated == generated;
                for layer in 0..dims.n_layer {
                    let picks = &row.picks[layer * dims.used..(layer + 1) * dims.used];
                    let tier = &row.tier[layer * dims.n_experts..(layer + 1) * dims.n_experts];
                    if counted {
                        let mut add = |name: &str, list: &[u32]| {
                            board.add(name, layer, dims.n_layer, list, picks, tier);
                        };
                        for (name, lists) in [("middle", &routed.mid), ("input", &routed.input)] {
                            for (d, list) in lists[layer].iter().enumerate().skip(1) {
                                let ranks = by_rank
                                    .entry(format!("router on the {name} of T-{d}"))
                                    .or_insert_with(|| vec![(0, 0); 16]);
                                for (rank, expert) in list.iter().take(16).enumerate() {
                                    if tier[*expert as usize] == 0 {
                                        ranks[rank].0 += 1;
                                        ranks[rank].1 += u64::from(picks.contains(expert));
                                    }
                                }
                            }
                        }
                        for d in 0..=FAR {
                            if !routed.mid[layer][d].is_empty() {
                                add(
                                    &format!("router on the middle of T-{d}"),
                                    &routed.mid[layer][d],
                                );
                            }
                            if d >= 1 && !routed.end[layer][d].is_empty() {
                                add(&format!("router on the end of T-{d}"), &routed.end[layer][d]);
                            }
                            if d >= 1 && !routed.input[layer][d].is_empty() {
                                add(
                                    &format!("router on the input of T-{d}"),
                                    &routed.input[layer][d],
                                );
                            }
                        }
                        let last: Vec<u32> = before.map_or_else(Vec::new, |b| {
                            b.picks[layer * dims.used..(layer + 1) * dims.used].to_vec()
                        });
                        if before.is_some() {
                            add("the picks of the row before", &last);
                        }
                        if let Some(ranked) = before_routed
                            && ranked.mid.get(layer).is_some_and(|lists| !lists[0].is_empty())
                        {
                            add("the router's ranking at the row before", &ranked.mid[layer][0]);
                        }
                        if let Some(seen) = by_token.get(&row.token) {
                            add(
                                "the picks of the same token the last time",
                                &seen[layer * dims.used..(layer + 1) * dims.used],
                            );
                        }
                        let heat = &counts[layer * dims.n_experts..(layer + 1) * dims.n_experts];
                        let mut hot: Vec<u32> = (0..dims.n_experts as u32).collect();
                        hot.sort_by_key(|e| std::cmp::Reverse(heat[*e as usize]));
                        hot.truncate(DEPTH);
                        add("the most used so far", &hot);
                        // Together: the early router's ten and the row before.
                        for (d, mid) in routed.mid[layer].iter().enumerate().take(3).skip(1) {
                            if mid.is_empty() {
                                continue;
                            }
                            let mut both: Vec<u32> = mid[..16].to_vec();
                            for e in &last {
                                if !both.contains(e) {
                                    both.push(*e);
                                }
                            }
                            // One width only: the sixteen and what the row before adds.
                            let name =
                                format!("router on the middle of T-{d} (16) and the row before");
                            let at =
                                board.names.iter().position(|n| *n == name).unwrap_or_else(|| {
                                    board.names.push(name.clone());
                                    board.tallies.push([Tally::default(); WIDTHS.len()]);
                                    board.names.len() - 1
                                });
                            board.tallies[at][1].add(&both, picks, tier);
                        }
                    }
                    for pick in picks {
                        counts[layer * dims.n_experts + *pick as usize] += 1;
                    }
                }
                by_token.insert(row.token, row.picks.clone());
                before = Some(row);
                before_routed = Some(routed);
            }
            println!("\n-- {}", if generated { "generated rows" } else { "prompt rows" });
            for (name, tallies) in board.names.iter().zip(&board.tallies) {
                println!("{name}:");
                for (w, width) in WIDTHS.iter().enumerate() {
                    if tallies[w].named > 0 {
                        println!("  {width:2} named: {}", tallies[w].line());
                    }
                }
            }
            let mut names: Vec<&String> = by_rank.keys().collect();
            names.sort();
            for name in names {
                let line: Vec<String> =
                    by_rank[name].iter().map(|(named, used)| format!("{used}/{named}")).collect();
                println!(
                    "picked of the named on the file only, by rank, {name}:\n  {}",
                    line.join(" ")
                );
            }
            for name in [
                "router on the middle of T-1",
                "router on the middle of T-2",
                "router on the input of T-1",
                "the picks of the same token the last time",
                "the picks of the row before",
                "the router's ranking at the row before",
            ] {
                if let Some(per) = board.by_layer.get(name) {
                    let recall: Vec<String> = per
                        .iter()
                        .map(|t| {
                            if t.picks == 0 {
                                "--".into()
                            } else {
                                format!("{:.0}", 100.0 * t.found as f64 / t.picks as f64)
                            }
                        })
                        .collect();
                    println!("recall per layer, 16 named, {name}:\n  {}", recall.join(" "));
                }
            }
        }
    }
    Ok(())
}

fn parse_u32s(bytes: &[u8]) -> Vec<u32> {
    bytes.as_chunks::<4>().0.iter().map(|b| u32::from_le_bytes(*b)).collect()
}

fn parse_f32s(bytes: &[u8]) -> Vec<f32> {
    bytes.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect()
}

fn write_le<T: Copy, const N: usize>(
    out: &mut impl std::io::Write,
    values: &[T],
    bytes_of: impl Fn(T) -> [u8; N],
) -> std::io::Result<()> {
    let mut bytes = Vec::with_capacity(values.len().min(1 << 16) * N);
    for chunk in values.chunks(1 << 16) {
        bytes.clear();
        for &v in chunk {
            bytes.extend_from_slice(&bytes_of(v));
        }
        out.write_all(&bytes)?;
    }
    Ok(())
}

fn write_f32s(out: &mut impl std::io::Write, values: &[f32]) -> std::io::Result<()> {
    write_le(out, values, f32::to_le_bytes)
}

fn write_u32s(out: &mut impl std::io::Write, values: &[u32]) -> std::io::Result<()> {
    write_le(out, values, u32::to_le_bytes)
}

fn json_escape(text: &str) -> String {
    text.replace('\\', "\\\\").replace('"', "\\\"")
}

/// A recording `record` wrote, read row by row without loading it whole.
struct Recording {
    name: String,
    file: std::fs::File,
    rows: usize,
    /// The first generated row; `record` writes the prompt rows first.
    prompt_rows: usize,
    tier_at: usize,
    picks_at: usize,
    residual_at: usize,
    core_at: usize,
    row_bytes: usize,
}

impl Recording {
    fn open(path: &str, model: Dims) -> Result<Self, AnyError> {
        let mut file = std::fs::File::open(path)?;
        let name =
            Path::new(path).file_stem().and_then(|s| s.to_str()).unwrap_or("text").to_owned();
        let mut head = [0u8; 24];
        file.read_exact(&mut head)?;
        if &head[..4] != MAGIC {
            return Err(format!("{path} is not a recording").into());
        }
        let head = parse_u32s(&head[4..]);
        let dims = Dims {
            n_layer: head[0] as usize,
            wide: head[1] as usize,
            n_embd: head[2] as usize,
            used: head[3] as usize,
            n_experts: head[4] as usize,
        };
        if dims.n_layer != model.n_layer
            || dims.wide != model.wide
            || dims.n_embd != model.n_embd
            || dims.used != model.used
            || dims.n_experts != model.n_experts
        {
            return Err(format!("{path} has other dimensions than the model").into());
        }
        let tier_at = 5;
        let picks_at = tier_at + dims.n_layer * dims.n_experts;
        let residual_at = picks_at + dims.n_layer * dims.used * 4;
        let core_at = residual_at + dims.n_layer * dims.wide * 4;
        let row_bytes = core_at + dims.n_layer * dims.n_embd * 4;
        let len = file.metadata()?.len();
        if len < 24 || !((len - 24) as usize).is_multiple_of(row_bytes) {
            return Err(format!("{path} has a broken length").into());
        }
        let rows = ((len - 24) as usize) / row_bytes;
        let mut generated = vec![0u8; rows];
        for (row, kind) in generated.iter_mut().enumerate() {
            file.read_exact_at(std::slice::from_mut(kind), 24 + (row * row_bytes) as u64)?;
        }
        let prompt_rows = generated.iter().position(|&kind| kind != 0).unwrap_or(rows);
        if generated[..prompt_rows].iter().any(|&kind| kind != 0)
            || generated[prompt_rows..].contains(&0)
        {
            return Err(format!("{path} has generated rows among prompt rows").into());
        }
        Ok(Self {
            name,
            file,
            rows,
            prompt_rows,
            tier_at,
            picks_at,
            residual_at,
            core_at,
            row_bytes,
        })
    }

    fn bytes(&self, row: usize, at: usize, len: usize) -> Result<Vec<u8>, AnyError> {
        let mut out = vec![0u8; len];
        self.file.read_exact_at(&mut out, 24 + (row * self.row_bytes + at) as u64)?;
        Ok(out)
    }
}

/// One writer for each guess input of a distance: (a), (b) and (c).
struct DistanceWriters {
    a: BufWriter<std::fs::File>,
    b: BufWriter<std::fs::File>,
    c: BufWriter<std::fs::File>,
}

fn create_writer(dir: &Path, name: &str) -> Result<BufWriter<std::fs::File>, AnyError> {
    Ok(BufWriter::with_capacity(8 << 20, std::fs::File::create(dir.join(name))?))
}

/// Rows of one recording read for one target layer.
const EXPORT_ROWS: usize = 64;

fn export_layer(
    reference: &Reference<'_, '_>,
    c: &Config,
    w: &Weights<'_>,
    recordings: &[Recording],
    out: &Path,
    layer: usize,
    model: &str,
) -> Result<(), AnyError> {
    let (wide, n_embd) = (c.wide(), c.n_embd);
    let e = c.experts().count;
    let used = c.experts().used;
    let max_d = FAR.min(layer - 1);
    let distances: Vec<usize> = (1..=max_d).collect();
    let dir = out.join(format!("layer-{layer:02}"));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir)?;
    let router = w.layers[layer].moe().router.decode();
    let mut router_out = create_writer(&dir, "router.f32")?;
    write_f32s(&mut router_out, &router)?;
    router_out.flush()?;
    let moe = w.layers[layer].moe();
    let expert_bytes = moe.gate.expert_bytes() + moe.up.expert_bytes() + moe.down.expert_bytes();
    let mut distance_writers: Vec<DistanceWriters> = distances
        .iter()
        .map(|d| -> Result<DistanceWriters, AnyError> {
            Ok(DistanceWriters {
                a: create_writer(&dir, &format!("d{d}_a.f32"))?,
                b: create_writer(&dir, &format!("d{d}_b.f32"))?,
                c: create_writer(&dir, &format!("d{d}_c.f32"))?,
            })
        })
        .collect::<Result<_, _>>()?;
    let mut real_out = create_writer(&dir, "real.f32")?;
    let mut picks_out = create_writer(&dir, "picks.u32")?;
    let mut tier_out = create_writer(&dir, "tier.u8")?;

    let lo = layer.saturating_sub(FAR).max(1);
    let source_n = layer - lo + 1;
    let mut total_rows = 0usize;
    let mut mismatch = 0usize;
    let mut starts = Vec::with_capacity(recordings.len());
    for recording in recordings {
        starts.push(total_rows);
        let mut at = 0usize;
        while at < recording.rows {
            let count = EXPORT_ROWS.min(recording.rows - at);
            let mut residuals = vec![vec![0.0f32; count * wide]; source_n];
            let mut cores = vec![vec![0.0f32; count * n_embd]; source_n];
            let mut tiers = vec![0u8; count * e];
            let mut picks = vec![0u32; count * used];
            for row in 0..count {
                let r = at + row;
                let bytes = recording.bytes(
                    r,
                    recording.residual_at + (lo - 1) * wide * 4,
                    source_n * wide * 4,
                )?;
                let values = parse_f32s(&bytes);
                for (li, residual) in residuals.iter_mut().enumerate() {
                    residual[row * wide..(row + 1) * wide]
                        .copy_from_slice(&values[li * wide..(li + 1) * wide]);
                }
                let bytes = recording.bytes(
                    r,
                    recording.core_at + lo * n_embd * 4,
                    source_n * n_embd * 4,
                )?;
                let values = parse_f32s(&bytes);
                for (li, core) in cores.iter_mut().enumerate() {
                    core[row * n_embd..(row + 1) * n_embd]
                        .copy_from_slice(&values[li * n_embd..(li + 1) * n_embd]);
                }
                let bytes = recording.bytes(r, recording.tier_at + layer * e, e)?;
                tiers[row * e..(row + 1) * e].copy_from_slice(&bytes);
                let bytes = recording.bytes(r, recording.picks_at + layer * used * 4, used * 4)?;
                picks[row * used..(row + 1) * used].copy_from_slice(&parse_u32s(&bytes));
            }
            let mut mids = Vec::with_capacity(source_n);
            let mut inputs = Vec::with_capacity(source_n);
            let mut shareds = Vec::with_capacity(source_n);
            for (li, source) in (lo..=layer).enumerate() {
                let mid = reference.after_core(source, &residuals[li], &cores[li], count);
                let input = reference.expert_input(source, &mid, count);
                let shared = if source < layer {
                    Some(reference.after_shared(source, &mid, count))
                } else {
                    None
                };
                mids.push(mid);
                inputs.push(input);
                shareds.push(shared);
            }
            let stacked_rows = count * distances.len();
            let mut mid_stack = Vec::with_capacity(stacked_rows * wide);
            let mut shared_stack = Vec::with_capacity(stacked_rows * wide);
            for d in &distances {
                let li = layer - d - lo;
                mid_stack.extend_from_slice(&mids[li]);
                shared_stack.extend_from_slice(shareds[li].as_ref().expect("a source layer"));
            }
            let m_b = reference.expert_input(layer, &mid_stack, stacked_rows);
            let m_c = reference.expert_input(layer, &shared_stack, stacked_rows);
            for (di, d) in distances.iter().enumerate() {
                let li = layer - d - lo;
                let writers = &mut distance_writers[di];
                write_f32s(&mut writers.a, &inputs[li])?;
                write_f32s(&mut writers.b, &m_b[di * count * n_embd..(di + 1) * count * n_embd])?;
                write_f32s(&mut writers.c, &m_c[di * count * n_embd..(di + 1) * count * n_embd])?;
            }
            let real = reference.router_logits(layer, &inputs[source_n - 1], count);
            write_f32s(&mut real_out, &real)?;
            write_u32s(&mut picks_out, &picks)?;
            tier_out.write_all(&tiers)?;
            for row in 0..count {
                let mut got = top(&real[row * e..(row + 1) * e], used);
                got.sort_unstable();
                let mut want = picks[row * used..(row + 1) * used].to_vec();
                want.sort_unstable();
                if got != want {
                    mismatch += 1;
                }
            }
            at += count;
        }
        total_rows += recording.rows;
    }
    for writers in &mut distance_writers {
        writers.a.flush()?;
        writers.b.flush()?;
        writers.c.flush()?;
    }
    real_out.flush()?;
    picks_out.flush()?;
    tier_out.flush()?;
    let percent = 100.0 * mismatch as f64 / total_rows.max(1) as f64;
    println!(
        "layer {layer}: real logits' first {used} differ from the recorded picks in {mismatch} of \
         {total_rows} rows ({percent:.3} %)"
    );
    let mut files: Vec<(String, &'static str, Vec<usize>)> = vec![
        ("router.f32".into(), "f32", vec![e, n_embd]),
        ("real.f32".into(), "f32", vec![total_rows, e]),
        ("picks.u32".into(), "u32", vec![total_rows, used]),
        ("tier.u8".into(), "u8", vec![total_rows, e]),
    ];
    for d in &distances {
        for suffix in ["a", "b", "c"] {
            files.push((format!("d{d}_{suffix}.f32"), "f32", vec![total_rows, n_embd]));
        }
    }
    let mut json = String::new();
    json.push_str("{\n");
    json.push_str(&format!("  \"model\": \"{}\",\n", json_escape(model)));
    json.push_str(&format!("  \"layer\": {layer},\n"));
    json.push_str(&format!("  \"n_layer\": {},\n", c.n_layer));
    json.push_str(&format!("  \"n_embd\": {n_embd},\n"));
    json.push_str(&format!("  \"wide\": {wide},\n"));
    json.push_str(&format!("  \"experts\": {e},\n"));
    json.push_str(&format!("  \"used\": {used},\n"));
    json.push_str(&format!("  \"expert_bytes\": {expert_bytes},\n"));
    json.push_str(&format!("  \"rows\": {total_rows},\n"));
    json.push_str(&format!("  \"real_logits_pick_mismatch_rows\": {mismatch},\n"));
    json.push_str("  \"distances\": [");
    for (i, d) in distances.iter().enumerate() {
        if i > 0 {
            json.push_str(", ");
        }
        json.push_str(&d.to_string());
    }
    json.push_str("],\n  \"recordings\": [\n");
    for (i, recording) in recordings.iter().enumerate() {
        json.push_str(&format!(
            "    {{\"name\": \"{}\", \"start\": {}, \"rows\": {}, \"prompt_rows\": {}}}{}\n",
            json_escape(&recording.name),
            starts[i],
            recording.rows,
            recording.prompt_rows,
            if i + 1 < recordings.len() { "," } else { "" }
        ));
    }
    json.push_str("  ],\n  \"files\": {\n");
    for (i, (name, dtype, shape)) in files.iter().enumerate() {
        let shape: Vec<String> = shape.iter().map(usize::to_string).collect();
        json.push_str(&format!(
            "    \"{name}\": {{\"dtype\": \"{dtype}\", \"shape\": [{}]}}{}\n",
            shape.join(", "),
            if i + 1 < files.len() { "," } else { "" }
        ));
    }
    json.push_str("  }\n}\n");
    std::fs::write(dir.join("meta.json"), json)?;
    if total_rows > 0 && mismatch * 100 > total_rows {
        return Err(format!(
            "layer {layer}: the real logits' picks differ from the recorded picks in {mismatch} \
             of {total_rows} rows, more than 1 %"
        )
        .into());
    }
    Ok(())
}

fn export(args: &HashMap<String, String>) -> Result<(), AnyError> {
    let model = args.get("--model").ok_or("--model FILE is needed")?;
    let inputs = args.get("--in").ok_or("--in A.q4hid,B.q4hid is needed")?;
    let out = args.get("--out").ok_or("--out DIR is needed")?;
    let threads: usize = match args.get("--threads") {
        Some(v) => v.parse()?,
        None => std::thread::available_parallelism().map_or(12, |n| n.get()),
    };
    let gguf = Gguf::open(model)?;
    let c = Config::from_gguf(&gguf)?;
    c.shape().check_mixture()?;
    let w = Weights::load(&gguf, &c)?;
    let dims = Dims {
        n_layer: c.n_layer,
        wide: c.wide(),
        n_embd: c.n_embd,
        used: c.experts().used,
        n_experts: c.experts().count,
    };
    println!(
        "{} layers, {} experts of which {} are picked, mixer rank {}, {} streams of {}",
        c.n_layer,
        c.experts().count,
        c.experts().used,
        c.mixer_rank,
        c.n_stream,
        c.n_embd
    );
    let recordings: Vec<Recording> =
        inputs.split(',').map(|path| Recording::open(path, dims)).collect::<Result<_, _>>()?;
    if recordings.is_empty() {
        return Err("--in names no recording".into());
    }
    let out = Path::new(out);
    std::fs::create_dir_all(out)?;
    let layers: Vec<usize> = match args.get("--layer") {
        Some(value) => {
            let layer: usize = value.parse()?;
            if layer < 2 || layer >= c.n_layer {
                return Err(format!("--layer must be between 2 and {}", c.n_layer - 1).into());
            }
            vec![layer]
        }
        None => (2..c.n_layer).collect(),
    };
    let reference = Reference::new(&c, &w).threads(threads);
    for layer in layers {
        export_layer(&reference, &c, &w, &recordings, out, layer, model)?;
    }
    Ok(())
}

/// Reads experts of the file with `k` of them in flight, for several `k`: how long one
/// takes from its three reads being queued to the last coming back, and what the drive
/// delivers. The experts are spread over the file by a fixed sequence, read directly.
fn drive(args: &HashMap<String, String>) -> Result<(), AnyError> {
    let model = args.get("--model").ok_or("--model FILE is needed")?;
    let per_depth: usize = args.get("--experts").map_or(Ok(160), |v| v.parse())?;
    let class = match args.get("--class").map(String::as_str) {
        Some("prefetch") => ares_io::Class::Prefetch,
        _ => ares_io::Class::Demand,
    };
    let gguf = Gguf::open(model)?;
    let map =
        ares_io::ExpertMap::discover(&gguf, &["ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"])?;
    let mut config = ares_io::Config::default();
    let kib = |name: &str, to: &mut usize| -> Result<(), AnyError> {
        if let Some(v) = args.get(name) {
            *to = v.parse::<usize>()? << 10;
        }
        Ok(())
    };
    kib("--demand-chunk-kib", &mut config.demand_chunk)?;
    kib("--prefetch-chunk-kib", &mut config.prefetch_chunk)?;
    if let Some(v) = args.get("--prefetch-depth") {
        config.prefetch_depth = v.parse()?;
    }
    if let Some(v) = args.get("--queue-depth") {
        config.queue_depth = v.parse()?;
    }
    println!(
        "queue depth {}, prefetch depth {}, chunks: demand {} KiB, prefetch {} KiB",
        config.queue_depth,
        config.prefetch_depth,
        config.demand_chunk >> 10,
        config.prefetch_chunk >> 10
    );
    let reader = ares_io::Reader::open_gguf(&gguf, config)?;
    let layers: Vec<usize> = map.moe_layers().collect();
    let n_experts = map.n_experts(layers[0]).ok_or("no experts")?;
    let sizes: Vec<usize> =
        map.ranges(layers[0], 0).ok_or("no ranges")?.map(|range| range.len >> 10).collect();
    println!("the matrices of an expert: {sizes:?} KiB");
    println!(
        "drives {:?}, every file read directly: {}, {} layers of {n_experts} experts",
        reader.drives().iter().map(|d| d.name.clone()).collect::<Vec<_>>(),
        reader.all_direct(),
        layers.len()
    );
    let mut seed = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = move || {
        seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        (seed >> 33) as usize
    };
    let mut key = 0u64;
    for depth in [1usize, 2, 4, 8, 16, 32] {
        let started = Instant::now();
        let mut in_flight: HashMap<u64, (Instant, u8)> = HashMap::new();
        let mut ms: Vec<f64> = Vec::new();
        let mut bytes = 0u64;
        let mut queued = 0usize;
        let mut done = Vec::new();
        while ms.len() < per_depth {
            while in_flight.len() < depth && queued < per_depth {
                let (layer, expert) = (layers[next() % layers.len()], next() % n_experts);
                let id = key;
                key += 1;
                queued += 1;
                let mut parts = 0;
                for (part, range) in map.ranges(layer, expert).ok_or("no ranges")?.enumerate() {
                    let span = reader.span(range.file, range.offset, range.len)?;
                    let buffer = ares_io::Buffer::aligned(span.len, reader.buffer_alignment());
                    bytes += span.len as u64;
                    reader
                        .submit(ares_io::Read {
                            key: id * 4 + part as u64,
                            file: range.file,
                            offset: range.offset,
                            len: range.len,
                            class,
                            buffer,
                        })
                        .map_err(|rejected| rejected.error.to_string())?;
                    parts += 1;
                }
                in_flight.insert(id, (Instant::now(), parts));
            }
            if reader.poll(&mut done) == 0 {
                std::hint::spin_loop();
                continue;
            }
            for completion in done.drain(..) {
                completion.result.as_ref().map_err(|e| e.to_string())?;
                let id = completion.key / 4;
                if let Some((since, left)) = in_flight.get_mut(&id) {
                    *left -= 1;
                    if *left == 0 {
                        ms.push(since.elapsed().as_secs_f64() * 1e3);
                        in_flight.remove(&id);
                    }
                }
            }
        }
        let seconds = started.elapsed().as_secs_f64();
        ms.sort_by(f64::total_cmp);
        println!(
            "{depth:2} experts in flight: {:.2} ms an expert at the median, {:.2} at the 90th \
             percentile, {:.2} the slowest; {:.2} GiB/s, {:.0} experts/s (load {})",
            ms[ms.len() / 2],
            ms[ms.len() * 9 / 10],
            ms[ms.len() - 1],
            bytes as f64 / (1u64 << 30) as f64 / seconds,
            ms.len() as f64 / seconds,
            std::fs::read_to_string("/proc/loadavg")
                .unwrap_or_default()
                .split(' ')
                .next()
                .unwrap_or("?"),
        );
    }
    Ok(())
}

fn main() {
    let result = arg_map().and_then(|(mode, args)| match mode.as_str() {
        "record" => record(&args),
        "analyze" => analyze(&args),
        "export" => export(&args),
        "drive" => drive(&args),
        other => Err(format!("{other}: record, analyze, export or drive").into()),
    });
    if let Err(error) = result {
        eprintln!("qwen4exp_predict: {error}");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ares_model::qwen4exp::synthetic::Synthetic;
    use ares_model::qwen4exp::{LogitRows, Recorder, SequenceState};

    #[test]
    fn export_writes_a_layer_for_a_made_up_model() {
        let model = Synthetic::small(7);
        let dir = std::env::temp_dir().join(format!("ares-q4export-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("test dir");
        let model_path = dir.join("model.gguf");
        std::fs::write(&model_path, model.bytes()).expect("model");
        let gguf = Gguf::open(model_path.to_str().expect("utf8")).expect("open");
        let c = Config::from_gguf(&gguf).expect("config");
        let w = Weights::load(&gguf, &c).expect("weights");
        let reference = Reference::new(&c, &w);
        let toks = model.shape.tokens(9, 7);
        let mut rec = Recorder::default();
        let window = reference
            .window_observed(&SequenceState::new(&c), &toks, LogitRows::None, &mut rec)
            .expect("window");
        let dims = Dims {
            n_layer: c.n_layer,
            wide: c.wide(),
            n_embd: c.n_embd,
            used: c.experts().used,
            n_experts: c.experts().count,
        };
        let mut bytes = Vec::new();
        bytes.extend_from_slice(MAGIC);
        for v in [dims.n_layer, dims.wide, dims.n_embd, dims.used, dims.n_experts] {
            bytes.extend_from_slice(&(v as u32).to_le_bytes());
        }
        let n = toks.len();
        let k = dims.used;
        for row in 0..n {
            bytes.push(if row >= 6 { 1 } else { 0 });
            bytes.extend_from_slice(&toks[row].to_le_bytes());
            bytes.extend(vec![0u8; dims.n_layer * dims.n_experts]);
            for routing in &window.routing {
                for j in 0..k {
                    bytes.extend_from_slice(&routing.ids[row * k + j].to_le_bytes());
                }
            }
            for residual in &window.residual {
                let r = &residual[row * dims.wide..(row + 1) * dims.wide];
                for v in r {
                    bytes.extend_from_slice(&v.to_le_bytes());
                }
            }
            for layer in 0..dims.n_layer {
                let core = &rec.tensor_of(Some(layer), "attn_out").expect("core")
                    [row * dims.n_embd..(row + 1) * dims.n_embd];
                for v in core {
                    bytes.extend_from_slice(&v.to_le_bytes());
                }
            }
        }
        let rec_path = dir.join("fit-prose-a.q4hid");
        std::fs::write(&rec_path, &bytes).expect("recording");
        let out = dir.join("export");
        let mut args = HashMap::new();
        args.insert("--model".into(), model_path.to_string_lossy().into_owned());
        args.insert("--in".into(), rec_path.to_string_lossy().into_owned());
        args.insert("--out".into(), out.to_string_lossy().into_owned());
        args.insert("--layer".into(), "4".into());
        args.insert("--threads".into(), "2".into());
        export(&args).expect("export");
        let layer = out.join("layer-04");
        let meta = std::fs::read_to_string(layer.join("meta.json")).expect("meta");
        assert!(meta.contains("\"layer\": 4"), "{meta}");
        assert!(meta.contains(&format!("\"rows\": {n}")), "{meta}");
        assert!(meta.contains("\"real_logits_pick_mismatch_rows\": 0"), "{meta}");
        assert_eq!(
            std::fs::metadata(layer.join("real.f32")).expect("real").len(),
            (n * dims.n_experts * 4) as u64
        );
        assert_eq!(
            std::fs::metadata(layer.join("d1_a.f32")).expect("d1_a").len(),
            (n * dims.n_embd * 4) as u64
        );
        assert!(layer.join("d3_c.f32").exists());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
