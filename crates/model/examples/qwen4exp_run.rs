//! Runs a `qwen4exp` model file on the GPUs and measures it: a tool for
//! development, not a part of the server.
//!
//! ```text
//! qwen4exp_run --model FIRST_PART.gguf [--devices 0,1] [--cells 4096]
//!     [--ram-gib 8] [--headroom-mib 256] [--bounds 0,24,48] [--keys f32|f16]
//!     [--spread auto|trial|layers|tensor] [--mixer 0] [--core-share 0.6]
//!     [--shared mixer|worker]
//!     [--owners rule|routing] [--worker-picks 0.35]
//!     [--placement] [--read-time] [--profile A.q4route,B.q4route]
//!     [--check DIR/NAME,...] [--chat] [--generate 64]
//!     [--text TOKENS.txt] [--text-file A.md,B.md] [--decode-at 1000,8000]
//!     [--decode-steps 64] [--every 64]
//!     [--prefill 2048] [--breakdown] [--serve model|stream|cpu] [--transit 32]
//!     [--read-ahead on|off] [--predict 2] [--fingerprint FILE] [--kv q8,q8]
//!     [--near-pages N] [--far-copies N] [--far-ab] [--cpu-workers N] [--windows 1,8]
//!     [--in-ram on|off|measured]
//!     [--divergence DIR] [--div-rows 8] [--div-steps 16] [--div-picks 4] [--compare A,B]
//! ```
//!
//! - `--spread`: how two devices share the model: a range of layers each
//!   (`layers`), or both on every layer (`tensor`; `--mixer` is the index of
//!   the device that holds the streams, `--core-share` its share of the
//!   recurrent heads, `--shared` who computes the shared expert; what is not
//!   given is measured at load). `auto`, the default, takes `tensor` when
//!   two devices can write each other's memory; `trial` times every layer
//!   against the split by layers at load and keeps the faster. `--owners routing` divides
//!   the experts between the two by the routing `--profile` gives instead of
//!   the fixed rule; `--worker-picks` is the share of the picks the worker's
//!   experts are to get then.
//! - `--read-time`: times a read of a stream mixer on every device, as the
//!   session does at load, and ends.
//! - `--placement`: prints where the layers would go and what every device
//!   would hold, and ends without loading.
//! - `--profile`: recorded routing (`q4trace` files); the tiers are filled
//!   with the experts it used, most used first, before anything runs.
//! - `--check DIR/NAME`: the tokens of `DIR/NAME.tokens.txt`, of which
//!   `DIR/NAME.q4route` says how many were given: the logits of the last
//!   given token against `DIR/NAME.prompt-logits.f32` (the CPU reference's),
//!   then greedy tokens against the rest of the file.
//! - `--chat`: a German and an English question through the chat template,
//!   greedy, decoded with the tokenizer.
//! - `--text`, `--text-file`: the text that contexts and prompts are taken
//!   from: a file of token ids, then plain text files, which are tokenized.
//! - `--decode-at N`: milliseconds per decode step with `N` tokens of the
//!   text as the context; `--breakdown` adds device time by kind (the
//!   timed events cost a part of a step themselves, so steps are measured
//!   both ways). `--every K` prints a line per `K` steps of the untimed ones: the
//!   share of picks in VRAM, the misses, the reads of the file and the median step, to
//!   see how the tiers follow the text the model writes.
//! - `--windows R,...`: with `--decode-at`, after the decode steps at each
//!   context, `--decode-steps` steps of a window of drafts of each `R` rows
//!   (one row: a decode step; up to `--rows`), whose first row is accepted, so
//!   every step verifies a window at the next position: the price of a step by
//!   its rows, with each count's time against one row. The device idles for
//!   300 ms between two counts, which marks them apart in a trace of the
//!   kernels. The logits of every row of a window are copied to the host, as
//!   they are for the one row of a decode step. With `--breakdown` the measured
//!   steps are timed by kind.
//! - `--prefill N`: reads `N` tokens of `--text` from an empty sequence and
//!   reports tokens per second, in steps of `--rows` rows (default 8, the decode
//!   kernels' limit; more runs the many-row kernels and reports what the wide steps
//!   found missing and waited for); `--repeat K` reads it `K` times, the later ones
//!   with the experts the first one fetched.
//! - `--transit N`: transit slots per device for the experts a wide step misses, to
//!   measure what they are worth; 0 brings them into the tier's slots, and without the
//!   option the plan of the store decides. `--read-ahead on` starts the reads of the
//!   layers ahead on a guess (what the wide step before missed there), to measure what the
//!   guesses are worth. `--predict N` (0 to 2) is how many layers after a layer the router's
//!   part predicts the picks of in steps of eight rows, which the store reads ahead of the
//!   router when no tier holds them (2 unless told, as the engine runs).
//! - `--kv K,V`: the formats of K and of V (`f16`, `q8` to `q4`; the default
//!   is `q8,q8`). With `q7` to `q4` a second, small pool of exact entries
//!   holds the first tile of a sequence and its newest cells. The draft
//!   block's are `q4` whatever this says.
//! - `--near-pages N`: the K and V of the pages from `N` on lie in page-locked
//!   host memory, read over the link (the K and V of a context beyond VRAM,
//!   `blocks/far.rs`); every page of a sequence slot is its own here, so with
//!   two slots the second's pages are all far.
//! - `--far-copies N`: with `--near-pages`, each attention layer keeps copies of `N` blocks
//!   of 4 cells of the far pages in VRAM, the blocks the indexer picks (#318); the decode
//!   lines then say how many of the far blocks the rows read were there. `--far-ab` measures
//!   each `--decode-at` four times over, the copies paused, used, paused and used (A B A B on
//!   the same context: `ares_model::pause_far_copies`; paused, every far block is read where
//!   it lies), each time the decode steps and then the windows.
//! - `--graphs off`: decode steps launch their layers kernel by kernel instead of as CUDA
//!   graphs (#219). `--graphs-ab` measures each `--decode-at` four times over, launched,
//!   recorded, launched and recorded (A B A B on the same context), each time the decode steps
//!   and then the windows; the decode lines say how many pieces ran as graphs. `--graphs
//!   alternate` launches and records the decode steps in turn, step by step, and the decode
//!   lines add each half's steps by what they missed: the steps' misses move more than the
//!   graphs do, and neighbouring steps miss alike.
//! - `--fingerprint FILE`: the logits of fixed steps over the first 600
//!   tokens of the text (a prompt, generated tokens, windows of drafts), a line
//!   per row with the pick, its logit's bits and a hash of the row, to compare
//!   two builds bit for bit (with `--serve stream`: the CPU's sums of missed
//!   experts differ from run to run).
//! - `--serve`: how an expert that is in no slot is served: `model` lets the
//!   store's measured costs decide between an upload and the CPU (what the
//!   engine does), `stream` uploads every one, `cpu` computes every one.
//! - `--in-ram on|off|measured`: whether the decode kernels read the misses the RAM tier
//!   holds where they lie (#219); `measured` (the default) lets each device's measurement at
//!   load decide, as the engine does.
//! - `--divergence DIR`: each `--text-file` read on its own to each `--decode-at` depth, where
//!   `--div-steps` probed steps of `--div-rows` rows of the text write their logits and the
//!   picks of `--div-picks` of their rows with the pooled keys as kept and rounded to f16, with
//!   the coarse index's counts, into `DIR`; then `--generate` greedy tokens
//!   (`qwen4exp_divergence/mod.rs`, #333). `--compare A,B` compares two such directories (the
//!   logits row by row, the greedy tokens) and sums the picks of each, without a device; with
//!   the runs' `--text-file`s, each run's likelihood of the text's next tokens too.
//! - `--last-logits N`: with `--divergence DIR`, each `--text-file` read once in steps of `N`
//!   rows (9 or more run the many-row kernels), the logits of each step's last row written to
//!   `DIR/NAME-0.logits` for `--compare`: what a change to the prompt's products does to the rows
//!   of a prompt themselves (#444).
//! - `--cpu-workers N`: `N` CPU workers that the scheduler places, instead of one
//!   on every core but the host thread's: to measure what the workers' cores cost the
//!   threads that drive the step and read the file.

use std::sync::Arc;
use std::time::{Duration, Instant};

use ares_cuda::{CacheFormat, Device, KeyFormat, Wait};
use ares_gguf::Gguf;
use ares_model::mixture::{
    DeviceMemory, InRam, ModelOptions, Options, PHASES, Placement, Profile, Rows, Session,
    SessionOptions, Spread, TensorChoice, Wanted, describe, read_time,
};
use ares_runtime::expert_store::{Serve, StoreStats, WAITED_FOR};
use ares_tokenizer::{ChatOptions, EncodeOptions, Message, Tokenizer};

#[path = "qwen4exp_divergence/mod.rs"]
mod divergence;

type AnyError = Box<dyn std::error::Error>;

#[derive(Debug)]
struct Args {
    model: String,
    devices: Vec<u32>,
    cells: u32,
    ram_gib: Option<f64>,
    headroom_mib: u64,
    bounds: Option<Vec<usize>>,
    spread: String,
    mixer: Option<usize>,
    core_share: Option<f64>,
    shared: Option<String>,
    owners: String,
    worker_picks: Option<f64>,
    keys: KeyFormat,
    placement: bool,
    read_time: bool,
    profile: Vec<String>,
    check: Vec<String>,
    chat: bool,
    generate: usize,
    text: Option<String>,
    text_file: Vec<String>,
    decode_at: Vec<usize>,
    decode_steps: usize,
    every: usize,
    prefill: usize,
    repeat: usize,
    rows: u32,
    breakdown: bool,
    far_ab: bool,
    graphs: bool,
    graphs_ab: bool,
    graphs_alternate: bool,
    serve: Serve,
    in_ram: InRam,
    stall_s: u64,
    transit: Option<u32>,
    read_ahead: bool,
    predict: u32,
    fingerprint: Option<String>,
    kv: (CacheFormat, CacheFormat),
    near_pages: Option<u32>,
    far_copies: u32,
    cpu_workers: Option<usize>,
    windows: Vec<u32>,
    divergence: Option<String>,
    div_rows: usize,
    div_steps: usize,
    div_picks: usize,
    last_logits: usize,
    compare: Option<(String, String)>,
}

fn parse() -> Result<Args, AnyError> {
    let mut args = Args {
        model: String::new(),
        devices: vec![0],
        cells: 4096,
        ram_gib: None,
        headroom_mib: 256,
        bounds: None,
        spread: "auto".into(),
        mixer: None,
        core_share: None,
        shared: None,
        owners: "rule".into(),
        worker_picks: None,
        keys: KeyFormat::F16,
        placement: false,
        read_time: false,
        profile: Vec::new(),
        check: Vec::new(),
        chat: false,
        generate: 64,
        text: None,
        text_file: Vec::new(),
        decode_at: Vec::new(),
        decode_steps: 64,
        every: 0,
        prefill: 0,
        repeat: 1,
        rows: 8,
        breakdown: false,
        far_ab: false,
        serve: Serve::Measured,
        in_ram: InRam::Measured,
        stall_s: 20,
        transit: None,
        read_ahead: false,
        predict: Options::default().predict,
        fingerprint: None,
        kv: (CacheFormat::Q8, CacheFormat::Q8),
        near_pages: None,
        far_copies: 0,
        graphs: true,
        graphs_ab: false,
        graphs_alternate: false,
        cpu_workers: None,
        windows: Vec::new(),
        divergence: None,
        div_rows: 8,
        div_steps: 16,
        div_picks: 4,
        last_logits: 0,
        compare: None,
    };
    let mut it = std::env::args().skip(1);
    let list = |s: String| -> Vec<String> { s.split(',').map(str::to_owned).collect() };
    while let Some(flag) = it.next() {
        let mut value = || it.next().ok_or_else(|| format!("{flag} needs a value"));
        match flag.as_str() {
            "--model" => args.model = value()?,
            "--devices" => {
                args.devices = list(value()?).iter().map(|d| d.parse()).collect::<Result<_, _>>()?
            }
            "--cells" => args.cells = value()?.parse()?,
            "--ram-gib" => args.ram_gib = Some(value()?.parse()?),
            "--headroom-mib" => args.headroom_mib = value()?.parse()?,
            "--bounds" => {
                args.bounds =
                    Some(list(value()?).iter().map(|d| d.parse()).collect::<Result<_, _>>()?)
            }
            "--keys" => {
                args.keys = match value()?.as_str() {
                    "f32" => KeyFormat::F32,
                    "f16" => KeyFormat::F16,
                    other => return Err(format!("--keys {other}: f32 or f16").into()),
                }
            }
            "--spread" => args.spread = value()?,
            "--mixer" => args.mixer = Some(value()?.parse()?),
            "--core-share" => args.core_share = Some(value()?.parse()?),
            "--shared" => args.shared = Some(value()?),
            "--owners" => args.owners = value()?,
            "--worker-picks" => args.worker_picks = Some(value()?.parse()?),
            "--placement" => args.placement = true,
            "--read-time" => args.read_time = true,
            "--profile" => args.profile = list(value()?),
            "--check" => args.check = list(value()?),
            "--chat" => args.chat = true,
            "--generate" => args.generate = value()?.parse()?,
            "--text" => args.text = Some(value()?),
            "--text-file" => args.text_file = list(value()?),
            "--decode-at" => {
                args.decode_at =
                    list(value()?).iter().map(|d| d.parse()).collect::<Result<_, _>>()?
            }
            "--decode-steps" => args.decode_steps = value()?.parse()?,
            "--every" => args.every = value()?.parse()?,
            "--prefill" => args.prefill = value()?.parse()?,
            "--rows" => args.rows = value()?.parse()?,
            "--repeat" => args.repeat = value()?.parse()?,
            "--fingerprint" => args.fingerprint = Some(value()?),
            "--kv" => {
                let text = value()?;
                let name = |name: &str| {
                    CacheFormat::ALL
                        .into_iter()
                        .find(|f| format!("{f:?}").eq_ignore_ascii_case(name))
                        .ok_or_else(|| format!("--kv {text}: f16, q8 to q4"))
                };
                args.kv = match text.split_once(',') {
                    Some((k, v)) => (name(k)?, name(v)?),
                    None => (name(&text)?, name(&text)?),
                };
            }
            "--breakdown" => args.breakdown = true,
            "--far-ab" => args.far_ab = true,
            "--graphs" => {
                (args.graphs, args.graphs_alternate) = match value()?.as_str() {
                    "on" => (true, false),
                    "off" => (false, false),
                    "alternate" => (true, true),
                    other => {
                        return Err(format!("--graphs {other}: on, off or alternate").into());
                    }
                }
            }
            "--graphs-ab" => args.graphs_ab = true,
            "--near-pages" => args.near_pages = Some(value()?.parse()?),
            "--far-copies" => args.far_copies = value()?.parse()?,
            "--stall-s" => args.stall_s = value()?.parse()?,
            "--transit" => args.transit = Some(value()?.parse()?),
            "--read-ahead" => {
                args.read_ahead = match value()?.as_str() {
                    "on" => true,
                    "off" => false,
                    other => return Err(format!("--read-ahead {other}: on or off").into()),
                }
            }
            "--predict" => args.predict = value()?.parse()?,
            "--cpu-workers" => args.cpu_workers = Some(value()?.parse()?),
            "--divergence" => args.divergence = Some(value()?),
            "--div-rows" => args.div_rows = value()?.parse()?,
            "--div-steps" => args.div_steps = value()?.parse()?,
            "--last-logits" => args.last_logits = value()?.parse()?,
            "--div-picks" => args.div_picks = value()?.parse()?,
            "--compare" => {
                let text = value()?;
                let (a, b) = text.split_once(',').ok_or("--compare A,B")?;
                args.compare = Some((a.to_owned(), b.to_owned()));
            }
            "--windows" => {
                args.windows = list(value()?).iter().map(|d| d.parse()).collect::<Result<_, _>>()?
            }
            "--serve" => {
                args.serve = match value()?.as_str() {
                    "stream" => Serve::Stream,
                    "cpu" => Serve::Cpu,
                    "model" => Serve::Measured,
                    other => return Err(format!("--serve {other}: stream, cpu or model").into()),
                }
            }
            "--in-ram" => {
                args.in_ram = match value()?.as_str() {
                    "on" => InRam::Always,
                    "off" => InRam::Never,
                    "measured" => InRam::Measured,
                    other => return Err(format!("--in-ram {other}: on, off or measured").into()),
                }
            }
            other => return Err(format!("unknown argument {other}").into()),
        }
    }
    if args.model.is_empty() {
        return Err("--model FILE is needed".into());
    }
    Ok(args)
}

fn mib(bytes: u64) -> f64 {
    bytes as f64 / (1u64 << 20) as f64
}

fn load_average() -> String {
    std::fs::read_to_string("/proc/loadavg")
        .ok()
        .and_then(|s| s.split_whitespace().next().map(str::to_owned))
        .unwrap_or_else(|| "?".into())
}

fn tokens_of(path: &str) -> Result<Vec<u32>, AnyError> {
    Ok(std::fs::read_to_string(path)?
        .split_whitespace()
        .map(str::parse)
        .collect::<Result<_, _>>()?)
}

/// A recorded routing: how many tokens were given, and per layer how often
/// every expert was picked.
fn routing(path: &str, counts: &mut [Vec<u32>]) -> Result<usize, AnyError> {
    let bytes = std::fs::read(path)?;
    let word = |at: usize| u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap()) as usize;
    if bytes.len() < 64 || &bytes[..8] != b"Q4ROUTE1" {
        return Err(format!("{path} is not a routing trace").into());
    }
    let (layers, k, tokens, given, size) = (word(12), word(20), word(24), word(28), word(32));
    if layers != counts.len() || bytes.len() < 64 + 4 * tokens + tokens * layers * size {
        return Err(
            format!("{path}: {layers} layers, {tokens} tokens, {} bytes", bytes.len()).into()
        );
    }
    for token in 0..tokens {
        for (layer, counts) in counts.iter_mut().enumerate() {
            let at = 64 + 4 * tokens + (token * layers + layer) * size;
            for pick in 0..k {
                let id = u16::from_le_bytes([bytes[at + 2 * pick], bytes[at + 2 * pick + 1]]);
                if let Some(count) = counts.get_mut(id as usize) {
                    *count += 1;
                }
            }
        }
    }
    Ok(given)
}

/// What the parts' copies of far blocks counted so far (#318); `None` where they keep none.
fn far_counters(session: &Session<'_>) -> Result<Option<ares_cuda::FarCounters>, AnyError> {
    let mut sum = None;
    for part in session.parts() {
        if let Some(counters) = part.far_counters()? {
            *sum.get_or_insert_with(ares_cuda::FarCounters::default) += counters;
        }
    }
    Ok(sum)
}

/// A line of what the copies of far blocks did since `before` (#318), where the parts keep
/// some, and `before` set to now.
fn far_line(session: &Session<'_>, before: &mut ares_cuda::FarCounters) -> Result<(), AnyError> {
    let Some(now) = far_counters(session)? else {
        return Ok(());
    };
    let lookups = now.lookups - before.lookups;
    let copied = now.copied - before.copied;
    let in_place = now.in_place - before.in_place;
    println!(
        "  far blocks: {lookups} read in {} resolves, {:.1} % from their copies, {copied} \
         copied over the link, {in_place} read in place, {} resolves short of slots",
        now.calls - before.calls,
        100.0 * (now.hits() - before.hits()) as f64 / lookups.max(1) as f64,
        now.short - before.short,
    );
    *before = now;
    Ok(())
}

fn median(values: &mut [f64]) -> f64 {
    values.sort_by(f64::total_cmp);
    values.get(values.len() / 2).copied().unwrap_or(f64::NAN)
}

fn percentile(values: &[f32], p: f64) -> f32 {
    let mut sorted = values.to_vec();
    sorted.sort_by(f32::total_cmp);
    sorted.get(((sorted.len() as f64 - 1.0) * p).round() as usize).copied().unwrap_or(f32::NAN)
}

/// What the store counted over `steps` steps: how the picks were served.
fn store_line(stats: &StoreStats, steps: usize) -> String {
    let per = |n: u64| n as f64 / steps.max(1) as f64;
    let misses = stats.picks.saturating_sub(stats.hits);
    format!(
        "{:.2} % of picks in a slot; per step {:.1} experts outside ({:.1} of them computed on \
         the CPU, {:.1} read where they lie in RAM, {:.1} uploaded for the step); where their bytes were: {:.1} in RAM, {:.1} in the \
         file ({:.1} MB read), {:.1} on their way; waiting per step {:.2} ms summed over layers; \
         a miss served from RAM {:.2} ms (median) / {:.2} (99 %), from the file {:.2} / {:.2} ms, a \
         layer's CPU share {:.2} / {:.2} ms (its first job made at {:.3} / {:.2} ms, its last task \
         ended at {:.3} / {:.2} ms); between steps {:.1} experts promoted to VRAM per step; \
         predicted per step {:.1} experts ({:.1} % of them picked; {:.2} in no tier, {:.1} % of \
         those picked), read ahead {:.2} ({:.1} MB, {:.2} used, {:.2} wasted, {:.2} not read), a \
         pick read ahead waited \
         {:.2} ms (median) when its read was still on its way ({} times); misses waited for the \
         file {:.2} ms per step, summed over them",
        100.0 * stats.hits as f64 / stats.picks.max(1) as f64,
        per(misses),
        per(stats.cpu_experts),
        per(stats.far_reads),
        per(misses.saturating_sub(stats.cpu_experts + stats.far_reads)),
        per(stats.miss_from_ram),
        per(stats.miss_from_disk),
        per(stats.demand_read_bytes) / 1e6,
        per(stats.miss_on_its_way),
        stats.wait_ms / steps.max(1) as f64,
        percentile(&stats.ram_miss_ms, 0.5),
        percentile(&stats.ram_miss_ms, 0.99),
        percentile(&stats.disk_miss_ms, 0.5),
        percentile(&stats.disk_miss_ms, 0.99),
        percentile(&stats.cpu_ms, 0.5),
        percentile(&stats.cpu_ms, 0.99),
        percentile(&stats.cpu_start_ms, 0.5),
        percentile(&stats.cpu_start_ms, 0.99),
        percentile(&stats.cpu_done_ms, 0.5),
        percentile(&stats.cpu_done_ms, 0.99),
        per(stats.promotions),
        per(stats.predicted),
        100.0 * stats.predicted_picked as f64 / stats.predicted.max(1) as f64,
        per(stats.predicted_in_file),
        100.0 * stats.predicted_in_file_picked as f64 / stats.predicted_in_file.max(1) as f64,
        per(stats.ahead_reads),
        per(stats.ahead_read_bytes) / 1e6,
        per(stats.ahead_used),
        per(stats.ahead_wasted),
        per(stats.ahead_left),
        percentile(&stats.ahead_miss_ms, 0.5),
        stats.ahead_miss_ms.len(),
        stats.disk_miss_ms.iter().chain(&stats.ahead_miss_ms).map(|ms| f64::from(*ms)).sum::<f64>()
            / steps.max(1) as f64,
    )
}

/// What the layers that waited for misses waited for last, per step: the CPU's sums, an
/// upload from RAM, a read of the file, an expert on its way.
fn wait_line(stats: &StoreStats, steps: usize) -> String {
    let per = |x: f64| x / steps.max(1) as f64;
    let kinds: Vec<String> = WAITED_FOR
        .iter()
        .zip(stats.wait_last_ms.iter().zip(&stats.waits_last))
        .map(|(name, (ms, n))| {
            format!(
                "{name} {:.2} ms in {:.1} layers ({:.3} ms a layer)",
                per(*ms),
                per(*n as f64),
                ms / (*n).max(1) as f64
            )
        })
        .collect();
    format!("waits per step by what a layer waited for last: {}", kinds.join(", "))
}

/// Where the time of a miss from the file goes: the reader's latency of a demand read
/// (a matrix of an expert, from its submission to its completion, the last 4096), the
/// store's time from the start of an expert's reads to its bytes in RAM, and the time from
/// the record to the expert in its slot.
fn drive_line(stats: &StoreStats, session: &Session<'_>) -> String {
    let reader = session.store().reader().stats();
    let ms = |d: Duration| d.as_secs_f64() * 1e3;
    format!(
        "a demand read of a matrix {:.2} ms (median) / {:.2} (99 %) at the reader, a prefetch \
         {:.2} / {:.2}; an expert's reads {:.2} ms (mean, start to bytes in RAM); a miss from the \
         file {:.2} ms (mean, record to slot), from RAM {:.2}",
        ms(reader.demand_latency.p50),
        ms(reader.demand_latency.p99),
        ms(reader.prefetch_latency.p50),
        ms(reader.prefetch_latency.p99),
        stats.demand_read_ms / stats.demand_reads.max(1) as f64,
        stats.disk_miss_ms.iter().map(|m| f64::from(*m)).sum::<f64>()
            / stats.disk_miss_ms.len().max(1) as f64,
        stats.ram_miss_ms.iter().map(|m| f64::from(*m)).sum::<f64>()
            / stats.ram_miss_ms.len().max(1) as f64,
    )
}

/// What the tiers moved: experts uploaded into slots, evicted, copied down to RAM and read
/// from the file, and what one upload takes on each device by the store's cost model.
fn churn_line(stats: &StoreStats, session: &Session<'_>) -> String {
    let gib = |bytes: u64| bytes as f64 / (1u64 << 30) as f64;
    let link: Vec<String> = (0..session.devices().len())
        .map(|device| match session.store().upload_time(device) {
            Some(seconds) => format!("{:.2}", seconds * 1e3),
            None => "?".to_owned(),
        })
        .collect();
    format!(
        "churn: {} uploads into slots ({:.2} GiB), {} evictions, {} copied down to RAM ({:.2} \
         GiB), {} reads from the file for a step ({:.2} GiB), {} guessed reads ({:.2} GiB), {} \
         promotions; an upload takes {} ms per device by the cost model",
        stats.uploads,
        gib(stats.upload_bytes),
        stats.evictions,
        stats.demotions,
        gib(stats.demote_bytes),
        stats.demand_reads,
        gib(stats.demand_read_bytes),
        stats.guess_reads,
        gib(stats.guess_read_bytes),
        stats.promotions,
        link.join(" | "),
    )
}

/// What one decode step cost and missed.
#[derive(Clone)]
struct StepKind {
    /// The step's milliseconds.
    ms: f64,
    /// The experts it picked outside a slot, and of them those read from the
    /// file.
    misses: u64,
    from_file: u64,
    /// The milliseconds the n-gram rows kept it waiting.
    rows_ms: f64,
    /// Whether its layers ran as CUDA graphs (`--graphs alternate`).
    recorded: bool,
}

/// What the decode steps cost by what they missed: steps that picked no
/// expert outside a slot, steps whose misses all came from RAM (or were
/// computed by the CPU), and steps with at least one expert read from the file.
fn step_classes(steps: &[StepKind]) -> String {
    let class = |keep: &dyn Fn(&StepKind) -> bool| {
        let picked: Vec<_> = steps.iter().filter(|s| keep(s)).collect();
        if picked.is_empty() {
            return "none".to_owned();
        }
        let n = picked.len() as f64;
        let mut ms: Vec<f64> = picked.iter().map(|s| s.ms).collect();
        format!(
            "{} steps ({:.0} %), median {:.2} ms, {:.1} misses and {:.2} ms of n-gram rows each",
            picked.len(),
            100.0 * n / steps.len() as f64,
            median(&mut ms),
            picked.iter().map(|s| s.misses as f64).sum::<f64>() / n,
            picked.iter().map(|s| s.rows_ms).sum::<f64>() / n,
        )
    };
    format!(
        "  steps by what they missed: no expert outside a slot: {}; misses served from RAM or the \
         CPU only: {}; at least one read from the file: {}",
        class(&|s| s.misses == 0),
        class(&|s| s.misses > 0 && s.from_file == 0),
        class(&|s| s.from_file > 0),
    )
}

/// Reads `tokens` as certain rows, eight to a step, and returns the pick
/// after the last one when `want_last`.
fn read(
    session: &mut Session<'_>,
    tokens: &[u32],
    want_last: bool,
) -> Result<Option<u32>, AnyError> {
    let mut pick = None;
    let rows = session.options().model.part.max_rows as usize;
    let chunks = tokens.chunks(rows).count();
    for (i, chunk) in tokens.chunks(rows).enumerate() {
        let wanted = if want_last && i + 1 == chunks { Wanted::Last } else { Wanted::None };
        let picks = session.step(&[Rows { slot: 0, tokens: chunk, direct: true, wanted }])?;
        pick = picks.first().copied();
    }
    Ok(pick)
}

/// Generates up to `n` tokens greedily from `first`, the pick after the
/// context, and returns them with the time of every step.
fn generate(
    session: &mut Session<'_>,
    first: u32,
    n: usize,
    ends: &dyn Fn(u32) -> bool,
) -> Result<(Vec<u32>, Vec<f64>), AnyError> {
    let mut tokens = vec![first];
    let mut ms = Vec::new();
    while tokens.len() < n && !ends(tokens[tokens.len() - 1]) {
        let token = [tokens[tokens.len() - 1]];
        let picks = session.step(&[Rows {
            slot: 0,
            tokens: &token,
            direct: true,
            wanted: Wanted::Last,
        }])?;
        let pick = picks[0];
        ms.push(session.last_time().wall.as_secs_f64() * 1e3);
        tokens.push(pick);
    }
    Ok((tokens, ms))
}

/// `--last-logits N`: every text in steps of `N` rows, the logits of each step's last row.
fn last_logits(
    session: &mut Session<'_>,
    tokenizer: &Tokenizer,
    args: &Args,
    dir: &str,
) -> Result<(), AnyError> {
    use std::io::Write;

    for path in &args.text_file {
        let plain = std::fs::read_to_string(path)?;
        let text =
            tokenizer.encode(&plain, EncodeOptions { add_special: false, parse_special: false });
        session.restart(0)?;
        let out = divergence::out_path(dir, path, Some(0), "logits");
        let mut out = std::io::BufWriter::new(std::fs::File::create(out)?);
        let started = Instant::now();
        let steps = text.chunks_exact(args.last_logits);
        let n = steps.len();
        for tokens in steps {
            session.step(&[Rows { slot: 0, tokens, direct: true, wanted: Wanted::Last }])?;
            for v in session.logits(0).ok_or("no logits")? {
                out.write_all(&v.to_le_bytes())?;
            }
        }
        println!("{path}: {n} steps in {:.1} s", started.elapsed().as_secs_f64());
    }
    Ok(())
}

/// `--divergence DIR`: every text on its own to every depth, the probed steps there and the
/// greedy tokens after the last (`qwen4exp_divergence/mod.rs`).
fn diverge(
    session: &mut Session<'_>,
    tokenizer: &Tokenizer,
    args: &Args,
    dir: &str,
    ends: &dyn Fn(u32) -> bool,
) -> Result<(), AnyError> {
    use std::io::Write;

    if args.last_logits > 0 {
        return last_logits(session, tokenizer, args, dir);
    }
    let rule = session.options().model.part.rule;
    let mut depths = args.decode_at.clone();
    depths.sort_unstable();
    if !(1..=ares_gpu::MAX_BATCH as usize).contains(&args.div_rows) {
        // The output head's product takes a decode step's rows.
        return Err(format!("--div-rows {}: 1 to {}", args.div_rows, ares_gpu::MAX_BATCH).into());
    }
    let ahead = args.div_rows * args.div_steps;
    if depths.windows(2).any(|d| d[1] <= d[0] + ahead) {
        return Err(format!(
            "--decode-at {depths:?}: each depth past the one before and its {ahead} rows"
        )
        .into());
    }
    for path in &args.text_file {
        let plain = std::fs::read_to_string(path)?;
        let text =
            tokenizer.encode(&plain, EncodeOptions { add_special: false, parse_special: false });
        println!("{path}: {} tokens", text.len());
        let last = depths.last().copied().unwrap_or(0);
        if text.len() < last + ahead {
            return Err(format!("{path}: {} tokens, {} needed", text.len(), last + ahead).into());
        }
        session.restart(0)?;
        session.take_store_stats();
        let (mut pos, mut next) = (0usize, None);
        for &depth in &depths {
            let started = Instant::now();
            read(session, &text[pos..depth], false)?;
            let seconds = started.elapsed().as_secs_f64();
            println!(
                "{path}: read to {depth} in {seconds:.1} s ({:.0} tokens/s, load average {})",
                (depth - pos) as f64 / seconds,
                load_average()
            );
            pos = depth;
            let logits_path = divergence::out_path(dir, path, Some(depth), "logits");
            let mut logits = std::io::BufWriter::new(std::fs::File::create(logits_path)?);
            let picks_path = divergence::out_path(dir, path, Some(depth), "picks");
            let mut picks = std::io::BufWriter::new(std::fs::File::create(picks_path)?);
            let (mut rows, mut changed, mut runs, mut reach, mut reach_first) = (0, 0, 0, 0, 0);
            let started = Instant::now();
            for _ in 0..args.div_steps {
                let tokens = &text[pos..pos + args.div_rows];
                let mut probe = divergence::Picks {
                    pos0: pos,
                    stride: args.div_rows / args.div_picks.max(1),
                    rule,
                    out: &mut picks,
                    rows: 0,
                    changed: 0,
                    runs: 0,
                    reach: 0,
                    reach_first: 0,
                    error: None,
                };
                let row = Rows { slot: 0, tokens, direct: true, wanted: Wanted::All };
                next = session.step_probed(&[row], &mut probe)?.last().copied();
                if let Some(e) = probe.error.take() {
                    return Err(e.into());
                }
                (rows, changed) = (rows + probe.rows, changed + probe.changed);
                (runs, reach, reach_first) =
                    (runs + probe.runs, reach + probe.reach, reach_first + probe.reach_first);
                for i in 0..tokens.len() {
                    for v in session.logits(i).ok_or("no logits")? {
                        logits.write_all(&v.to_le_bytes())?;
                    }
                }
                pos += tokens.len();
            }
            println!(
                "  {ahead} rows probed in {:.1} s: {rows} rows of layers compared, the cells of \
                 {changed} changed with f16 keys; runs of {} blocks whose bound reaches T: {:.2} \
                 % ({:.2} % with T from the best {} runs)",
                started.elapsed().as_secs_f64(),
                divergence::RUN,
                100.0 * reach as f64 / runs.max(1) as f64,
                100.0 * reach_first as f64 / runs.max(1) as f64,
                divergence::FIRST_RUNS,
            );
        }
        if args.generate > 0 {
            let first = next.ok_or("no pick to generate from")?;
            let (generated, ms) = generate(session, first, args.generate, ends)?;
            let out = divergence::out_path(dir, path, None, "greedy");
            let ids: Vec<String> = generated.iter().map(u32::to_string).collect();
            std::fs::write(out, ids.join("\n") + "\n")?;
            println!(
                "  {} tokens generated at {pos}, {:.1} ms a step (median)",
                generated.len(),
                median(&mut ms.clone())
            );
        }
    }
    Ok(())
}

/// The logits of fixed steps, written to `out` as the pick, the bits of its
/// logit and a hash of all the row's logits per wanted row, for comparing two
/// builds bit for bit: `prompt` read and 24 tokens generated from it; the
/// same again verified in windows of four rows whose drafts are the generated
/// tokens, every third window with a wrong second draft.
fn fingerprint(session: &mut Session<'_>, prompt: &[u32], out: &str) -> Result<(), AnyError> {
    let mut lines = Vec::new();
    let note = |session: &Session<'_>, lines: &mut Vec<String>, i: usize| -> Result<(), AnyError> {
        let logits = session.logits(i).ok_or("no logits")?;
        let (mut best, mut hash) = (0usize, 0xcbf2_9ce4_8422_2325u64);
        for (j, value) in logits.iter().enumerate() {
            if *value > logits[best] {
                best = j;
            }
            hash = (hash ^ u64::from(value.to_bits())).wrapping_mul(0x0000_0100_0000_01b3);
        }
        lines.push(format!("{best} {:08x} {hash:016x}", logits[best].to_bits()));
        Ok(())
    };
    session.restart(0)?;
    let first = read(session, prompt, true)?.ok_or("no pick")?;
    note(session, &mut lines, 0)?;
    let mut generated = vec![first];
    while generated.len() < 24 {
        let token = [generated[generated.len() - 1]];
        let rows = Rows { slot: 0, tokens: &token, direct: true, wanted: Wanted::Last };
        let pick = session.step(&[rows])?[0];
        note(session, &mut lines, 0)?;
        generated.push(pick);
    }
    session.restart(0)?;
    let mut last = read(session, prompt, true)?.ok_or("no pick")?;
    note(session, &mut lines, 0)?;
    let (mut done, mut window) = (1usize, 0usize);
    while done + 4 < generated.len() {
        let mut tokens = vec![last];
        tokens.extend_from_slice(&generated[done..done + 3]);
        if window % 3 == 2 {
            tokens[2] = 13;
        }
        session.expect(&[(0, &tokens)])?;
        let rows = Rows { slot: 0, tokens: &tokens, direct: false, wanted: Wanted::All };
        let picks = session.step(&[rows])?.to_vec();
        for i in 0..picks.len() {
            note(session, &mut lines, i)?;
        }
        let mut accepted = 1;
        while accepted < 4 && picks[accepted - 1] == tokens[accepted] {
            accepted += 1;
        }
        session.accept(&[accepted as u32])?;
        last = picks[accepted - 1];
        done += accepted;
        window += 1;
    }
    let text = lines.join("\n") + "\n";
    std::fs::write(out, &text)?;
    let hash = text.bytes().fold(0xcbf2_9ce4_8422_2325u64, |h, b| {
        (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3)
    });
    println!("RES fingerprint: {} rows, hash {hash:016x}, in {out}", lines.len());
    Ok(())
}

fn main() {
    if let Err(error) = run() {
        eprintln!("qwen4exp_run: {error}");
        // Without unwinding: after a step that stood still a device may
        // still wait for the host, and freeing its memory would wait too.
        std::process::exit(1);
    }
}

fn run() -> Result<(), AnyError> {
    let args = parse()?;
    let gguf = Gguf::open(&args.model)?;
    let (architecture, c) = describe(&gguf)?;
    if let Some((a, b)) = &args.compare {
        // The texts' tokens, by the files' stems: the rows of a file at depth D predict the
        // tokens from D + 1 on.
        let tokenizer = Tokenizer::from_gguf(&gguf)?;
        let mut texts = std::collections::HashMap::new();
        for path in &args.text_file {
            let plain = std::fs::read_to_string(path)?;
            let options = EncodeOptions { add_special: false, parse_special: false };
            let stem = std::path::Path::new(path).file_stem().map(|s| s.to_string_lossy());
            texts.insert(stem.unwrap_or_default().into_owned(), tokenizer.encode(&plain, options));
        }
        let targets = |stem: &str, depth: usize, rows: usize| {
            texts.get(stem).and_then(|t| t.get(depth + 1..depth + 1 + rows)).map(<[u32]>::to_vec)
        };
        print!("{}", divergence::compare(a, b, c.n_vocab, &targets)?);
        return Ok(());
    }
    let w = (architecture.tensors)(&gguf)?;
    let profile = args.breakdown.then(|| Arc::new(Profile::new()));
    if let Some(profile) = &profile {
        // Only the decode steps that are measured for it are timed.
        profile.pause(true);
    }
    // The recorded routing: the tiers are filled from it, and two devices
    // that share the layers divide the experts by it.
    let mut counts = vec![vec![0u32; c.experts().count]; c.n_layer()];
    for path in &args.profile {
        routing(path, &mut counts)?;
    }
    let widest = args.windows.iter().copied().max().unwrap_or(0);
    let model = ModelOptions {
        part: Options {
            cells: args.cells,
            keys: args.keys,
            max_rows: args.rows,
            kv: args.kv,
            near_pages: args.near_pages,
            far_copies: args.far_copies,
            profile: profile.clone(),
            // The fingerprint verifies windows of four rows of drafts, `--windows`
            // windows of its rows.
            logit_rows: widest
                .max(if args.fingerprint.is_some() { 4 } else { 1 })
                .max(if args.divergence.is_some() { args.div_rows as u32 } else { 1 }),
            window_rows: widest.max(if args.fingerprint.is_some() { 8 } else { 0 }),
            predict: args.predict,
            ..Options::default()
        },
        headroom: args.headroom_mib << 20,
        spread: match args.spread.as_str() {
            "auto" => Spread::Auto,
            "trial" => Spread::Trial,
            "layers" => Spread::Layers,
            "tensor" => Spread::Tensor {
                mixer: args.mixer,
                core_share: args.core_share,
                shared_on_mixer: args.shared.as_deref().map(|s| s == "mixer"),
                worker_shares: None,
            },
            other => return Err(format!("--spread {other}: auto, trial, layers or tensor").into()),
        },
        bounds: args.bounds.clone(),
        serve: args.serve,
        in_ram: args.in_ram,
        stall: Duration::from_secs(args.stall_s),
        transit: args.transit,
        read_ahead: args.read_ahead,
        cpu_workers: args.cpu_workers,
        ..ModelOptions::default()
    };
    let opts = SessionOptions {
        model,
        ram_tier: args.ram_gib.map(|g| (g * (1u64 << 30) as f64) as u64),
        routing: (!args.profile.is_empty() && args.owners == "routing").then(|| counts.clone()),
        worker_picks: args.worker_picks,
        ..SessionOptions::default()
    };
    let devices: Vec<Device> =
        args.devices.iter().map(|d| Device::open(*d, Wait::Spin)).collect::<Result<_, _>>()?;

    if args.read_time {
        // What the session measures at load to choose the mixer, five times.
        for device in &devices {
            let mut us: Vec<f64> = (0..5)
                .map(|_| read_time::<ares_gpu::Cuda>(device, &c, &w).map(|t| t.as_secs_f64() * 1e6))
                .collect::<Result<_, _>>()?;
            us.sort_by(f64::total_cmp);
            println!(
                "a read of a stream mixer on {}: {:.1} us (fastest of 5 measurements as the load \
                 takes them, slowest {:.1})",
                device.info().name,
                us[0],
                us[4]
            );
        }
        return Ok(());
    }
    if args.placement {
        let memory: Vec<DeviceMemory> = devices
            .iter()
            .map(|d| {
                let budget = d.mem_info()?.free.saturating_sub(opts.model.headroom);
                // The experts' share follows the whole card, as a load's (#167).
                let basis = d.room_of_whole()?.saturating_sub(opts.model.headroom);
                Ok(DeviceMemory::cuda(budget, d.info().multiprocessors).with_share_basis(basis))
            })
            .collect::<Result<_, ares_cuda::Error>>()?;
        let placement = match (&opts.model.spread, &opts.model.bounds) {
            // Without a session nothing is measured: what is not given is
            // the first device and an even share.
            (Spread::Tensor { mixer, core_share, shared_on_mixer, worker_shares }, _) => {
                Placement::tensor(
                    &c,
                    &w,
                    &opts.model.part,
                    &memory,
                    &TensorChoice {
                        mixer: mixer.unwrap_or(0),
                        core_share: core_share.unwrap_or(0.5),
                        shared_on_mixer: shared_on_mixer.unwrap_or(false),
                        worker_shares: worker_shares.clone().unwrap_or_default(),
                    },
                    ares_cuda::Route::between(&devices)?,
                    &[],
                )?
            }
            (_, Some(bounds)) => Placement::at(&c, &w, &opts.model.part, &memory, bounds)?,
            _ => Placement::plan(&c, &w, &opts.model.part, &memory)?,
        };
        println!("placement for {} cells:", args.cells);
        for (device, plan) in devices.iter().zip(&placement.devices) {
            println!(
                "  {} ({:.0} MiB to give): layers {:?}, dense weights {:.0} MiB, recurrent state \
                 {:.1} MiB, K/V and keys {:.0} MiB, scratch {:.1} MiB, expert slots {:.0} MiB = \
                 {:.1} % of its layers' experts",
                device.info().name,
                mib(memory[placement.devices.iter().position(|p| p == plan).unwrap_or(0)].budget),
                plan.layers,
                mib(plan.weights),
                mib(plan.state),
                mib(plan.pools),
                mib(plan.step),
                mib(plan.slots),
                100.0 * plan.slot_share(),
            );
        }
        return Ok(());
    }

    let opening = Instant::now();
    let mut session = Session::open(&gguf, &c, &w, devices, opts)?;
    session.set_graphs(args.graphs);
    println!(
        "opened in {:.1} s (load average {}):",
        opening.elapsed().as_secs_f64(),
        load_average(),
    );
    for line in session.in_ram() {
        println!("  {line}");
    }
    let ram_slots = session.ram_slots();
    if let Some(tensor) = &session.placement().tensor {
        let heads = |device: usize| -> u32 {
            tensor.shares[device].iter().map(|share| share.heads.len() as u32).sum()
        };
        let shared = tensor.shares[tensor.mixer].first().is_some_and(|share| share.shared);
        let devices: Vec<usize> = (0..tensor.shares.len()).collect();
        println!(
            "  every device on every layer: device {} holds the streams and the mixers; heads \
             over all layers {}, shares of the slots {}, the shared expert on the {}, experts \
             divided by {}, routes with the mixer {:?}",
            tensor.mixer,
            devices.iter().map(|d| heads(*d).to_string()).collect::<Vec<_>>().join(" | "),
            tensor.expert_share.iter().map(|s| format!("{s:.3}")).collect::<Vec<_>>().join(" | "),
            if shared { "mixer" } else { "first worker" },
            if tensor.owners.is_some() { "the recorded routing" } else { "the rule" },
            tensor.routes,
        );
    }
    if let Some(trial) = &session.placement().trial {
        let role = |c: Option<&TensorChoice>| match c {
            None => "by layers".to_owned(),
            Some(c) => format!(
                "core share {:.3} (workers {:?}) with the shared expert on the {}",
                c.core_share,
                c.worker_shares,
                if c.shared_on_mixer { "mixer" } else { "first worker" }
            ),
        };
        let times: Vec<String> = trial
            .times
            .iter()
            .map(|t| {
                format!(
                    "{}: decode {:.2} ms, wide step of {} rows {} (parts opened in {:.2} s, \
                     all {:.2} s)",
                    role(t.choice.as_ref()),
                    t.decode.as_secs_f64() * 1e3,
                    trial.wide_rows,
                    t.wide
                        .map_or("none".to_owned(), |w| format!("{:.1} ms", w.as_secs_f64() * 1e3)),
                    t.opened.as_secs_f64(),
                    t.took.as_secs_f64(),
                )
            })
            .collect();
        println!(
            "  role trial in {:.2} s: {}; kept {}{}",
            trial.took.as_secs_f64(),
            times.join("; "),
            role(trial.kept.as_ref()),
            trial
                .refused
                .iter()
                .map(|(c, why)| format!("; refused {}: {why}", role(c.as_ref())))
                .collect::<String>(),
        );
    }
    for part in session.report() {
        println!(
            "  {} ({:?}): layers {:?}; dense weights {:.0} MiB (uploaded in {:.1} s), {} expert slots in \
             {:.0} MiB, recurrent state {:.1} MiB per sequence, K/V and keys {:.2} MiB per 1000 \
             cells (keys {:.2}), scratch {:.1} MiB; reserved {:.0} MiB",
            part.device,
            part.role,
            part.layers,
            mib(part.weights),
            part.upload.as_secs_f64(),
            part.n_slots,
            mib(part.slots),
            mib(part.state_per_slot),
            mib(part.kv_per_1000),
            mib(part.keys_per_1000),
            mib(part.scratch),
            mib(part.reserved),
        );
        for (shape, choice) in &part.experts {
            println!(
                "    experts {} / {}: measured {}, gate and up in the second shape at 1/2/4/8 \
                 rows {:?} ({:?} us), down in rows {:?} ({:?} us)",
                shape.gate_ty,
                shape.down_ty,
                choice.measured,
                choice.gate_up_w4,
                choice.gate_up_us,
                choice.down_rows,
                choice.down_us
            );
        }
    }
    println!("  RAM tier: {ram_slots} slots");
    {
        let store = session.store();
        let transit: Vec<String> = (0..session.devices().len())
            .map(|device| {
                let layer = (0..store.n_layers()).find(|layer| store.place(*layer).0 == device);
                let pool = layer.and_then(|layer| store.transit_pool(layer));
                pool.map_or(0, |pool| pool.2).to_string()
            })
            .collect();
        println!(
            "  transit: {} slots per device, staging {} slots",
            transit.join(" | "),
            store.staging_slots()
        );
    }

    if !args.profile.is_empty() {
        let mut counts = vec![vec![0u32; c.experts().count]; c.n_layer()];
        for path in &args.profile {
            routing(path, &mut counts)?;
        }
        let fill = session.fill(&mut |layer| {
            let mut order: Vec<u32> =
                (0..c.experts().count as u32).filter(|e| counts[layer][*e as usize] > 0).collect();
            order.sort_by_key(|e| std::cmp::Reverse(counts[layer][*e as usize]));
            order
        })?;
        println!(
            "tiers filled from the profile in {:.1} s: {:.2} GiB read ({:.2} GiB/s), {} experts \
             uploaded",
            fill.time.as_secs_f64(),
            fill.read_bytes as f64 / (1u64 << 30) as f64,
            fill.read_bytes as f64 / (1u64 << 30) as f64 / fill.time.as_secs_f64(),
            fill.uploads,
        );
    }

    let tokenizer = Tokenizer::from_gguf(&gguf)?;
    let ends = |token: u32| tokenizer.is_end_of_generation(token);

    for name in &args.check {
        let tokens = tokens_of(&format!("{name}.tokens.txt"))?;
        let mut counts = vec![vec![0u32; c.experts().count]; c.n_layer()];
        let given = routing(&format!("{name}.q4route"), &mut counts)?;
        let want: Vec<f32> = std::fs::read(format!("{name}.prompt-logits.f32"))?
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect();
        session.restart(0)?;
        session.take_store_stats();
        let started = Instant::now();
        let pick = read(&mut session, &tokens[..given], true)?.ok_or("no pick")?;
        let prompt_s = started.elapsed().as_secs_f64();
        let got = session.logits(0).ok_or("no logits")?.to_vec();
        // The logits of the last given token against the reference's.
        let (mut diff, mut size) = (0.0f64, 0.0f64);
        for (g, w) in got.iter().zip(&want) {
            diff += (f64::from(*g) - f64::from(*w)).powi(2);
            size += f64::from(*w).powi(2);
        }
        let top = |logits: &[f32], n: usize| -> Vec<usize> {
            let mut order: Vec<usize> = (0..logits.len()).collect();
            order.sort_by(|a, b| logits[*b].total_cmp(&logits[*a]));
            order.truncate(n);
            order
        };
        let (ours, theirs) = (top(&got, 10), top(&want, 10));
        let log_softmax = |logits: &[f32]| -> Vec<f64> {
            let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let sum: f64 = logits.iter().map(|l| f64::from(l - max).exp()).sum();
            logits.iter().map(|l| f64::from(l - max) - sum.ln()).collect()
        };
        let (lp, lq) = (log_softmax(&want), log_softmax(&got));
        let kl: f64 = lp.iter().zip(&lq).map(|(p, q)| p.exp() * (p - q)).sum();
        // The reference's own tokens are fed one at a time: the pick after
        // each is compared with the reference's next token, so one near tie
        // does not hide what comes after it.
        let mut picks = vec![pick];
        let mut ms = Vec::new();
        // At a difference: how far our logit of the reference's token is
        // below the one we picked.
        let mut margins = Vec::new();
        for at in given..tokens.len() {
            let last = picks[picks.len() - 1];
            if last != tokens[at] {
                // The logits of the step before are still the session's.
                let logits = session.logits(0).ok_or("no logits")?;
                margins.push((at, logits[last as usize] - logits[tokens[at] as usize]));
            }
            if at + 1 == tokens.len() {
                break;
            }
            let token = [tokens[at]];
            let step = session.step(&[Rows {
                slot: 0,
                tokens: &token,
                direct: true,
                wanted: Wanted::Last,
            }])?;
            picks.push(step[0]);
            ms.push(session.last_time().wall.as_secs_f64() * 1e3);
        }
        let n_new = tokens.len() - given;
        let equal = picks.iter().zip(&tokens[given..]).take_while(|(a, b)| a == b).count();
        let same = picks.iter().zip(&tokens[given..]).filter(|(a, b)| a == b).count();
        let stats = session.take_store_stats();
        println!(
            "check {name}: {given} given tokens in {prompt_s:.2} s; logits of the last one: relative \
             RMS {:.3} from the reference's, KL {:.2e} nats, largest logit {} (reference {}), {} of \
             the 10 largest in common; fed with the reference's tokens, the pick is the \
             reference's next token in {same} of {n_new} rows, the first {equal} in a row (what \
             greedy generation would share); {:.1} ms per step (median)",
            (diff / size).sqrt(),
            kl,
            ours[0],
            theirs[0],
            ours.iter().filter(|t| theirs.contains(t)).count(),
            median(&mut ms.clone()),
        );
        println!("  store: {}", store_line(&stats, given.div_ceil(8) + ms.len()));
        for (at, margin) in margins.iter().take(6) {
            let piece = |t: u32| {
                String::from_utf8_lossy(&tokenizer.decode(&[t], true).unwrap_or_default())
                    .into_owned()
            };
            println!(
                "  token {at}: ours {:?}, reference {:?}; our logit of the reference's token is \
                 {margin:.3} below our pick's",
                piece(picks[at - given]),
                piece(tokens[*at]),
            );
        }
    }

    if args.chat {
        let questions = [
            "Erkläre in drei Sätzen, warum der Himmel blau ist.",
            "Explain in three sentences how a hash table works.",
        ];
        for question in questions {
            let chat = ChatOptions { enable_thinking: false, ..ChatOptions::default() };
            let prompt = tokenizer.render_chat(&[Message::new("user", question)], &[], &chat)?;
            let tokens =
                tokenizer.encode(&prompt, EncodeOptions { add_special: true, parse_special: true });
            session.restart(0)?;
            session.take_store_stats();
            let started = Instant::now();
            let pick = read(&mut session, &tokens, true)?.ok_or("no pick")?;
            let prompt_s = started.elapsed().as_secs_f64();
            let (generated, mut ms) = generate(&mut session, pick, args.generate, &ends)?;
            let end = generated.iter().position(|t| ends(*t)).unwrap_or(generated.len());
            let text = tokenizer.decode(&generated[..end], false)?;
            let stats = session.take_store_stats();
            println!(
                "chat: {question:?} ({} prompt tokens in {prompt_s:.2} s, {} generated, {:.1} ms \
                 per token median, {:.1} tokens/s over all)\n  -> {:?}",
                tokens.len(),
                generated.len(),
                median(&mut ms.clone()),
                ms.len() as f64 * 1e3 / ms.iter().sum::<f64>().max(1e-9),
                String::from_utf8_lossy(&text),
            );
            ms.clear();
            println!("  store: {}", store_line(&stats, tokens.len().div_ceil(8) + generated.len()));
        }
    }

    if let Some(dir) = &args.divergence {
        std::fs::create_dir_all(dir)?;
        return diverge(&mut session, &tokenizer, &args, dir, &ends);
    }

    let mut text = match &args.text {
        Some(path) => tokens_of(path)?,
        None => Vec::new(),
    };
    for path in &args.text_file {
        let plain = std::fs::read_to_string(path)?;
        let options = EncodeOptions { add_special: false, parse_special: false };
        text.extend(tokenizer.encode(&plain, options));
    }
    if let Some(out) = &args.fingerprint {
        if text.len() < 600 {
            return Err(
                format!("--text has {} tokens, the fingerprint reads 600", text.len()).into()
            );
        }
        session.take_store_stats();
        fingerprint(&mut session, &text[..600], out)?;
        let stats = session.take_store_stats();
        println!("  store: {}", store_line(&stats, stats.steps as usize));
    }
    // The pick after the last token that was read, for a decode run that
    // starts right there.
    let mut after_prefill = None;
    if args.prefill > 0 {
        if text.len() < args.prefill {
            return Err(format!("--text has {} tokens", text.len()).into());
        }
        for round in 0..args.repeat {
            session.restart(0)?;
            session.take_store_stats();
            if let Some(profile) = &profile {
                // `--breakdown` times the last reading.
                profile.reset();
                profile.pause(round + 1 < args.repeat);
            }
            let started = Instant::now();
            after_prefill = read(&mut session, &text[..args.prefill], true)?;
            let seconds = started.elapsed().as_secs_f64();
            let stats = session.take_store_stats();
            println!(
                "prefill: {} tokens in {seconds:.2} s = {:.1} tokens/s in steps of {} rows (load \
             average {})",
                args.prefill,
                args.prefill as f64 / seconds,
                session.options().model.part.max_rows,
                load_average(),
            );
            println!("  store: {}", store_line(&stats, args.prefill.div_ceil(args.rows as usize)));
            println!("  {}", churn_line(&stats, &session));
            if stats.transit_uploads > 0 {
                println!(
                    "  transit: {} experts ({} from RAM, {:.2} GiB up), {:.2} ms each from asked \
                     to usable; read from the file: {} asked, {} ahead of which {} used and {} \
                     dropped ({:.2} GiB); afterwards {} took a VRAM slot and {} a RAM slot",
                    stats.transit_uploads,
                    stats.transit_from_ram,
                    stats.transit_upload_bytes as f64 / (1u64 << 30) as f64,
                    stats.transit_ms / stats.transit_uploads as f64,
                    stats.transit_reads,
                    stats.transit_ahead_reads,
                    stats.transit_ahead_used,
                    stats.transit_ahead_unused,
                    stats.transit_read_bytes as f64 / (1u64 << 30) as f64,
                    stats.transit_adopted,
                    stats.transit_admitted,
                );
            }
            if round + 1 == args.repeat {
                breakdown(profile.as_deref(), &session);
            }
            let wide = session.take_wide_stats();
            if wide.layers > 0 {
                let layers = wide.layers as f64;
                println!(
                    "  wide steps: {:.1} experts picked per layer, {:.1} of them without a slot, {:.2} \
                 more rounds; per layer the host waited {:.2} ms for the picks, {:.2} ms for \
                 the first round to end, {:.2} ms for the misses to arrive, {:.2} ms for later \
                 rounds",
                    wide.picked as f64 / layers,
                    wide.missing as f64 / layers,
                    wide.extra_rounds as f64 / layers,
                    wide.record_wait.as_secs_f64() * 1e3 / layers,
                    wide.compute_wait.as_secs_f64() * 1e3 / layers,
                    wide.bring_wait.as_secs_f64() * 1e3 / layers,
                    wide.round_wait.as_secs_f64() * 1e3 / layers,
                );
            }
        }
    }
    let mut at = if args.prefill > 0 { args.prefill } else { 0 };
    let mut far_before = ares_cuda::FarCounters::default();
    for &context in &args.decode_at {
        if text.len() < context {
            return Err(format!("--text has {} tokens, --decode-at {context}", text.len()).into());
        }
        if context < at || at == 0 {
            session.restart(0)?;
            at = 0;
        }
        // The context, with the pick after its last token.
        let started = Instant::now();
        let pick = match after_prefill.take().filter(|_| context == at) {
            Some(pick) => pick,
            None => {
                let split = context.saturating_sub(1).max(at);
                read(&mut session, &text[at..split], false)?;
                read(&mut session, &text[split..context], true)?.ok_or("no pick")?
            }
        };
        let reading = started.elapsed();
        // With `--far-ab` four times: the copies paused, used, paused, used; with `--graphs-ab`
        // launched, recorded, launched, recorded.
        let arms: &[Option<bool>] = if args.far_ab || args.graphs_ab {
            &[Some(true), Some(false), Some(true), Some(false)]
        } else {
            &[None]
        };
        let mut written = vec![pick];
        for &arm in arms {
            if let Some(a) = arm.filter(|_| args.far_ab) {
                ares_model::pause_far_copies(a);
                println!("copies of far blocks {}:", if a { "paused" } else { "used" });
            }
            if let Some(a) = arm.filter(|_| args.graphs_ab) {
                session.set_graphs(!a);
                println!("layers {}:", if a { "launched" } else { "recorded as graphs" });
            }
            // Twice with `--breakdown`: untimed steps for the speed, then
            // steps with timed events for where the time goes.
            let mut tokens = vec![written[written.len() - 1]];
            for timed in [false, true] {
                if timed && profile.is_none() {
                    break;
                }
                if let Some(profile) = &profile {
                    profile.reset();
                    profile.pause(!timed);
                }
                session.take_store_stats();
                far_before = far_counters(&session)?.unwrap_or_default();
                let mut host = [Duration::ZERO; 10];
                let mut ms = Vec::new();
                let mut kinds: Vec<StepKind> = Vec::new();
                // Picks and hits since the last `--every` line.
                let mut window = (0u64, 0u64);
                let first = session.position(0) as usize;
                for _ in 0..args.decode_steps {
                    let before = session.store().stats().clone();
                    let token = [tokens[tokens.len() - 1]];
                    let recorded = !args.graphs_alternate || kinds.len() % 2 == 1;
                    if args.graphs_alternate {
                        session.set_graphs(recorded);
                    }
                    let picks = session.step(&[Rows {
                        slot: 0,
                        tokens: &token,
                        direct: true,
                        wanted: Wanted::Last,
                    }])?;
                    tokens.push(picks[0]);
                    let time = session.last_time();
                    ms.push(time.wall.as_secs_f64() * 1e3);
                    let after = session.store().stats().clone();
                    kinds.push(StepKind {
                        ms: time.wall.as_secs_f64() * 1e3,
                        misses: (after.picks - after.hits) - (before.picks - before.hits),
                        from_file: after.miss_from_disk - before.miss_from_disk,
                        rows_ms: time.rows.as_secs_f64() * 1e3,
                        recorded,
                    });
                    window.0 += after.picks - before.picks;
                    window.1 += after.hits - before.hits;
                    if !timed && args.every > 0 && kinds.len().is_multiple_of(args.every) {
                        let last = &kinds[kinds.len() - args.every..];
                        let mut ms: Vec<f64> = last.iter().map(|k| k.ms).collect();
                        let n = args.every as f64;
                        println!(
                            "  steps {}-{}: {:.1} % of picks in VRAM, {:.1} misses and {:.1} reads of \
                         the file a step, median {:.2} ms",
                            kinds.len() - args.every + 1,
                            kinds.len(),
                            100.0 * window.1 as f64 / window.0.max(1) as f64,
                            last.iter().map(|k| k.misses as f64).sum::<f64>() / n,
                            last.iter().map(|k| k.from_file as f64).sum::<f64>() / n,
                            median(&mut ms),
                        );
                        window = (0, 0);
                    }
                    let parts = [
                        time.prepare,
                        time.rows,
                        time.enqueue,
                        time.begin,
                        time.launch,
                        time.lead,
                        time.wait,
                        time.end,
                        time.store,
                        time.end_store,
                    ];
                    for (total, part) in host.iter_mut().zip(parts) {
                        *total += part;
                    }
                }
                let stats = session.take_store_stats();
                let mean = ms.iter().sum::<f64>() / ms.len().max(1) as f64;
                let fastest = ms.iter().copied().fold(f64::INFINITY, f64::min);
                let steps = ms.len().max(1) as f64;
                let host_ms = host.map(|d| d.as_secs_f64() * 1e3 / steps);
                let mut sorted = ms.clone();
                sorted.sort_by(f64::total_cmp);
                println!(
                    "decode at {} tokens of context ({:.1} s to read the context): {:.2} ms per step \
                 (median of {}), mean {mean:.2} ms = {:.1} tokens/s, fastest {fastest:.2} ms, 90 % \
                 below {:.2} ms; host per step: prepare {:.3} ms, n-gram rows {:.3} ms, enqueue \
                 {:.3} ms (begin {:.3}, launches {:.3}, held back by the lead {:.3}), wait {:.3} \
                 ms, end {:.3} ms (the store's end of the step {:.3}); the store's work {:.3} ms \
                 (load average {}){}",
                    first,
                    reading.as_secs_f64(),
                    median(&mut ms.clone()),
                    ms.len(),
                    1e3 / mean,
                    sorted[(sorted.len() * 9 / 10).min(sorted.len() - 1)],
                    host_ms[0],
                    host_ms[1],
                    host_ms[2],
                    host_ms[3],
                    host_ms[4],
                    host_ms[5],
                    host_ms[6],
                    host_ms[7],
                    host_ms[9],
                    host_ms[8],
                    load_average(),
                    if timed { ", with timed events" } else { "" },
                );
                println!("  store: {}", store_line(&stats, ms.len()));
                let graphs = session.graph_counts();
                println!(
                    "  graphs: {} pieces, {} instances made, {} failed (since the start)",
                    graphs.iter().map(|g| g.pieces).sum::<u64>(),
                    graphs.iter().map(|g| g.instantiated).sum::<u64>(),
                    graphs.iter().map(|g| g.failed).sum::<u64>(),
                );
                far_line(&session, &mut far_before)?;
                println!("  {}", wait_line(&stats, ms.len()));
                println!("  drive: {}", drive_line(&stats, &session));
                println!("{}", step_classes(&kinds));
                if args.graphs_alternate {
                    for (name, recorded) in [("launched", false), ("recorded", true)] {
                        let half: Vec<StepKind> =
                            kinds.iter().filter(|k| k.recorded == recorded).cloned().collect();
                        let mut ms: Vec<f64> = half.iter().map(|k| k.ms).collect();
                        let fastest = ms.iter().copied().fold(f64::INFINITY, f64::min);
                        println!(
                            "  {name}: median {:.2} ms, fastest {fastest:.2} ms;{}",
                            median(&mut ms),
                            step_classes(&half)
                                .trim_start_matches(' ')
                                .trim_start_matches("steps by what they missed:")
                        );
                    }
                    session.set_graphs(true);
                }
                if timed {
                    breakdown(profile.as_deref(), &session);
                }
            }
            written.extend_from_slice(&tokens[1..]);
            let text_out = tokenizer.decode(&tokens, true).unwrap_or_default();
            let text_out = String::from_utf8_lossy(&text_out);
            println!("  text: {:?}", text_out.chars().take(200).collect::<String>());
            if !args.windows.is_empty() {
                let last = tokens[tokens.len() - 1];
                let next =
                    windows(&mut session, &args, profile.as_deref(), &text, last, &mut far_before)?;
                written.push(next);
            }
        }
        ares_model::pause_far_copies(false);
        at = session.position(0) as usize;
    }
    // What an unload of the model costs: the session gives back its devices' memory, its
    // pinned and RAM tiers and its threads.
    let closing = Instant::now();
    drop(session);
    println!(
        "closed in {:.2} s (load average {})",
        closing.elapsed().as_secs_f64(),
        load_average()
    );
    Ok(())
}

/// `--windows`: steps of draft windows of each count of rows from the sequence's
/// position on, whose first row is `first`; the drafts are the tokens of `text` that
/// follow. Returns the pick after the last step.
fn windows(
    session: &mut Session<'_>,
    args: &Args,
    profile: Option<&Profile>,
    text: &[u32],
    first: u32,
    far_before: &mut ares_cuda::FarCounters,
) -> Result<u32, AnyError> {
    let mut token = first;
    let mut one_row = None;
    for &rows in &args.windows {
        // The device idles between two counts: the gap marks them in a trace.
        std::thread::sleep(Duration::from_millis(300));
        let mut ms = Vec::new();
        let mut host = [Duration::ZERO; 7];
        *far_before = far_counters(session)?.unwrap_or_default();
        for step in 0..args.decode_steps + 4 {
            let position = session.position(0) as usize;
            let mut window = vec![token];
            window.extend(text.iter().cycle().skip(position).take(rows as usize - 1));
            let single = rows == 1;
            session.expect(&[(0, &window)])?;
            let part = Rows {
                slot: 0,
                tokens: &window,
                direct: single,
                wanted: if single { Wanted::Last } else { Wanted::All },
            };
            token = session.step(&[part])?[0];
            if !single {
                session.accept(&[1])?;
            }
            if step >= 4 {
                let time = session.last_time();
                ms.push(time.wall.as_secs_f64() * 1e3);
                let parts = [
                    time.begin,
                    time.launch,
                    time.lead,
                    time.wait,
                    time.end,
                    time.end_store,
                    time.store,
                ];
                for (total, part) in host.iter_mut().zip(parts) {
                    *total += part;
                }
            }
            // With `--breakdown` the measured steps are timed by kind.
            if let (Some(profile), 3) = (profile, step) {
                profile.reset();
                profile.pause(false);
            }
        }
        if let Some(profile) = profile {
            profile.pause(true);
        }
        // One step more commits the last window.
        let part = Rows { slot: 0, tokens: &[token], direct: true, wanted: Wanted::Last };
        token = session.step(&[part])?[0];
        let wall = median(&mut ms.clone());
        let base = *one_row.get_or_insert(wall);
        println!(
            "window of {rows} rows at position {}: {wall:.2} ms per step (median of {}), {:.3} \
             times one row (load average {})",
            session.position(0),
            ms.len(),
            wall / base,
            load_average()
        );
        let host = host.map(|d| d.as_secs_f64() * 1e3 / ms.len().max(1) as f64);
        println!(
            "  host per step: begin {:.3} ms, launches {:.3} ms, held back by the lead {:.3} ms, \
             wait {:.3} ms, end {:.3} ms (the store's end of the step {:.3}); the store's work \
             {:.3} ms",
            host[0], host[1], host[2], host[3], host[4], host[5], host[6]
        );
        far_line(session, far_before)?;
        breakdown(profile, session);
    }
    Ok(token)
}

/// Prints the device time by kind since the profile was reset.
fn breakdown(profile: Option<&Profile>, session: &Session<'_>) {
    let Some(profile) = profile else { return };
    for (device, (steps, ms)) in profile.totals().iter().enumerate() {
        let steps = (*steps).max(1) as f64;
        let name = session.devices().get(device).map_or("?", |d| d.info().name.as_str());
        let parts: Vec<String> =
            PHASES.iter().map(|p| format!("{p:?} {:.2}", ms[*p as usize] / steps)).collect();
        println!(
            "  device time per step on {name}: {} (sum {:.2} ms)",
            parts.join(", "),
            ms.iter().sum::<f64>() / steps
        );
    }
}
