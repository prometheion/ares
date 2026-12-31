//! What a larger cache of n-gram table rows would save, from recorded texts and without a device.
//!
//! ```text
//! cargo run --release -p ares-io --example ngram_rows -- MODEL.gguf RUN.jsonl... [--heat PATH]...
//! ```
//!
//! `RUN.jsonl` is a recorded run: a line for each request, in the order they were sent, with
//! `sequence` (the conversation it belongs to), `prompt` (the text the request adds to that
//! conversation, with the marks of the chat template), `reply` (what the model wrote) and, if the
//! prompt cache held the start of the request, `cached` (that text: its rows are not asked for).
//! The example turns the texts into tokens with the model's own tokenizer, hashes them to rows as
//! `Lookup::rows_of` does, and plays the rows against [`RowCache`] and [`RowTable::plan`], the
//! engine's own cache and plan of reads:
//!
//! - a prompt asks for the rows of its new tokens at once, in passes of at most [`PASS`] tokens;
//! - a reply asks token by token, and a token waits for the drive if one of its rows is missing.
//!
//! Three ways to spend the memory, each at every size of [`SIZES`]:
//!
//! - **rows**: the cache of today, larger. It keeps single rows and starts empty;
//! - **pages**: it keeps the whole 4 KiB blocks that were read. It starts empty too;
//! - **heat** (with `--heat`): the rows that the texts of `--heat` ask for most, read at the load
//!   and never given up, beside a cache of rows of [`RECENT`] bytes that the size includes. A path
//!   is a file or a directory of source files and documents. Name texts that the run does not hold.
//!
//! Every run is played from its start with an empty cache. The rows a drafter asks for, and rows
//! that are computed again after a resume from a checkpoint, are not played.
//! Missing rows go into the cache in sorted order here, in the engine in the order their reads end,
//! so a full cache may give up other rows than the engine's.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use ares_gguf::Gguf;
use ares_io::{RowCache, RowPlan, RowTable};
use ares_tokenizer::{EncodeOptions, Tokenizer};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;

const MIB: usize = 1 << 20;
/// The cache of today comes first.
const SIZES: [usize; 9] = [
    16 * MIB,
    64 * MIB,
    128 * MIB,
    256 * MIB,
    512 * MIB,
    1024 * MIB,
    2048 * MIB,
    4096 * MIB,
    8192 * MIB,
];
/// What `heat` leaves for the rows read last.
const RECENT: usize = 64 * MIB;
/// The most tokens a pass of a prompt takes.
const PASS: usize = 32_768;
const BLOCK: u64 = 4096;

/// The hash of the table's rows, with the values of the model file.
struct Hash {
    multipliers: Vec<u64>,
    heads_per_ngram: usize,
    head_vocab: Vec<u64>,
    head_offset: Vec<u64>,
    cut: u32,
}

impl Hash {
    fn from_gguf(gguf: &Gguf) -> Result<Self> {
        let prefix = gguf.architecture().ok_or("the file names no architecture")?;
        let one = |key: &str| {
            gguf.u64(&format!("{prefix}.ple.{key}")).ok_or(format!("the file has no ple.{key}"))
        };
        let list = |key: &str| -> Result<Vec<u64>> {
            let array = gguf
                .array(&format!("{prefix}.ple.{key}"))
                .ok_or(format!("the file has no ple.{key}"))?;
            Ok(array.iter().filter_map(|v| v.as_u64()).collect())
        };
        let mut multipliers = list("layer_multipliers")?;
        multipliers.truncate(one("ngram_size")? as usize);
        Ok(Self {
            multipliers,
            heads_per_ngram: one("heads_per_ngram")? as usize,
            head_vocab: list("head_vocab_sizes")?,
            head_offset: list("head_offsets")?,
            cut: one("eos_token_id")? as u32,
        })
    }

    /// Appends the rows of `token` behind the tokens `before`, as `Lookup::rows_of` gives them.
    fn rows_of(&self, token: u32, before: &[u32], out: &mut Vec<u64>) {
        let mut mixed = u64::from(token).wrapping_mul(self.multipliers[0]);
        let mut cut_seen = false;
        for slot in 1..self.multipliers.len() {
            let found = before.len().checked_sub(slot).map(|i| before[i]);
            cut_seen = cut_seen || found.is_none_or(|t| t == self.cut);
            let token = if cut_seen { self.cut } else { found.unwrap_or(self.cut) };
            mixed ^= u64::from(token).wrapping_mul(self.multipliers[slot]);
            for h in (slot - 1) * self.heads_per_ngram..slot * self.heads_per_ngram {
                out.push(mixed % self.head_vocab[h] + self.head_offset[h]);
            }
        }
    }

    fn rows_per_token(&self) -> usize {
        (self.multipliers.len() - 1) * self.heads_per_ngram
    }
}

/// The rows one request asks for: those of its prompt's new tokens, then those of its reply.
struct Request {
    prompt: Vec<u64>,
    reply: Vec<u64>,
}

fn read_run(path: &Path, tokenizer: &Tokenizer, hash: &Hash) -> Result<Vec<Request>> {
    let text = std::fs::read_to_string(path)?;
    let mut sequences: HashMap<String, Vec<u32>> = HashMap::new();
    let mut requests = Vec::new();
    for line in text.lines().filter(|line| !line.trim().is_empty()) {
        let line: serde_json::Value = serde_json::from_str(line)?;
        let part = |key: &str| line[key].as_str().ok_or(format!("a line has no text `{key}`"));
        let before = sequences.entry(line["sequence"].to_string()).or_default();
        let options = EncodeOptions { add_special: false, parse_special: true };
        before.extend(tokenizer.encode(line["cached"].as_str().unwrap_or_default(), options));
        let mut rows = |text: &str| {
            let mut rows = Vec::new();
            for token in tokenizer.encode(text, options) {
                hash.rows_of(token, before, &mut rows);
                before.push(token);
            }
            rows
        };
        requests.push(Request { prompt: rows(part("prompt")?), reply: rows(part("reply")?) });
    }
    Ok(requests)
}

/// What the drive had to do for one kind of token.
#[derive(Clone, Copy, Default)]
struct Sum {
    tokens: u64,
    rows: u64,
    hits: u64,
    reads: u64,
    /// Tokens whose rows were all in memory.
    whole: u64,
}

impl Sum {
    fn per_cent(part: u64, of: u64) -> f64 {
        100.0 * part as f64 / of.max(1) as f64
    }
}

/// Where rows are looked for before they are read.
struct Memory<'a> {
    fixed: Option<&'a HashSet<u64>>,
    cache: RowCache,
    /// The cache keeps blocks and not rows.
    pages: bool,
    filler: Vec<u8>,
}

impl Memory<'_> {
    fn gather(
        &mut self,
        table: &RowTable,
        first: u64,
        rows: &[u64],
        plan: &mut RowPlan,
        sum: &mut Sum,
    ) -> Result<()> {
        let row_bytes = table.row_bytes() as u64;
        // A row may lie across two blocks: it is there if both are.
        let blocks = |row: u64| {
            let start = first + row * row_bytes;
            start / BLOCK..=(start + row_bytes - 1) / BLOCK
        };
        let mut missing = Vec::new();
        for &row in rows {
            let there = self.fixed.is_some_and(|fixed| fixed.contains(&row))
                || if self.pages {
                    blocks(row).all(|block| self.cache.get(block).is_some())
                } else {
                    self.cache.get(row).is_some()
                };
            if there {
                sum.hits += 1;
            } else {
                missing.push(row);
            }
        }
        sum.rows += rows.len() as u64;
        table.plan(&missing, plan)?;
        sum.reads += plan.reads().len() as u64;
        missing.sort_unstable();
        for row in missing {
            if self.pages {
                blocks(row).for_each(|block| self.cache.insert(block, &self.filler));
            } else {
                self.cache.insert(row, &self.filler);
            }
        }
        Ok(())
    }
}

/// Plays `requests`: the sums of the prompts and of the replies.
fn play(
    requests: &[Request],
    table: &RowTable,
    first: u64,
    per_token: usize,
    mut memory: Memory<'_>,
) -> Result<[Sum; 2]> {
    let mut plan = RowPlan::default();
    let [mut prompts, mut replies] = [Sum::default(); 2];
    for request in requests {
        for pass in request.prompt.chunks(PASS * per_token) {
            prompts.tokens += (pass.len() / per_token) as u64;
            memory.gather(table, first, pass, &mut plan, &mut prompts)?;
        }
        for token in request.reply.chunks(per_token) {
            let hits = replies.hits;
            replies.tokens += 1;
            memory.gather(table, first, token, &mut plan, &mut replies)?;
            replies.whole += u64::from(replies.hits - hits == per_token as u64);
        }
    }
    Ok([prompts, replies])
}

/// The texts under `path`, in the order of their names.
fn texts(path: &Path, out: &mut Vec<PathBuf>) -> Result<()> {
    const KINDS: [&str; 12] =
        ["rs", "py", "c", "h", "cpp", "js", "ts", "go", "md", "txt", "toml", "sh"];
    if !path.is_dir() {
        out.push(path.to_path_buf());
        return Ok(());
    }
    let mut entries: Vec<_> =
        std::fs::read_dir(path)?.map(|e| e.map(|e| e.path())).collect::<std::io::Result<_>>()?;
    entries.sort();
    for entry in entries.into_iter().filter(|e| !e.is_symlink()) {
        let kind = entry.extension().and_then(|e| e.to_str()).unwrap_or_default();
        if entry.is_dir() || KINDS.contains(&kind) {
            texts(&entry, out)?;
        }
    }
    Ok(())
}

/// The rows the texts ask for, the most frequent first, and how many tokens they have.
fn heat(paths: &[PathBuf], tokenizer: &Tokenizer, hash: &Hash) -> Result<(Vec<u64>, usize)> {
    let mut files = Vec::new();
    for path in paths {
        texts(path, &mut files)?;
    }
    let next = AtomicUsize::new(0);
    let count = || {
        let mut rows: Vec<u64> = Vec::new();
        let mut tokens = 0;
        while let Some(file) = files.get(next.fetch_add(1, Ordering::Relaxed)) {
            let Ok(text) = std::fs::read_to_string(file) else { continue };
            let ids = tokenizer.encode(&text, EncodeOptions::default());
            for i in 0..ids.len() {
                hash.rows_of(ids[i], &ids[i.saturating_sub(8)..i], &mut rows);
            }
            tokens += ids.len();
        }
        (rows, tokens)
    };
    let (mut rows, tokens) = std::thread::scope(|scope| {
        let workers: Vec<_> = (0..6).map(|_| scope.spawn(count)).collect();
        workers.into_iter().fold((Vec::new(), 0), |mut all, worker| {
            let (rows, tokens) = worker.join().expect("a worker counts");
            all.0.extend(rows);
            (all.0, all.1 + tokens)
        })
    });
    rows.sort_unstable();
    let mut counted: Vec<(u32, u64)> =
        rows.chunk_by(|a, b| a == b).map(|same| (same.len() as u32, same[0])).collect();
    counted.sort_unstable_by_key(|&(count, row)| (std::cmp::Reverse(count), row));
    Ok((counted.into_iter().map(|(_, row)| row).collect(), tokens))
}

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let model = args.next().ok_or("usage: ngram_rows MODEL.gguf RUN.jsonl... [--heat PATH]...")?;
    let (mut runs, mut warm) = (Vec::new(), Vec::new());
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--heat" => warm.push(PathBuf::from(args.next().ok_or("--heat needs a path")?)),
            _ => runs.push(PathBuf::from(arg)),
        }
    }
    let gguf = Gguf::open(&model)?;
    let tokenizer = Tokenizer::from_gguf(&gguf)?;
    let hash = Hash::from_gguf(&gguf)?;
    let info = gguf.tensor("per_layer_token_embd.weight").ok_or("the file has no n-gram table")?;
    let table = &RowTable::new(info, BLOCK)?;
    let (first, per_token) = (info.offset, hash.rows_per_token());
    println!(
        "table: {} rows of {} bytes, {:.1} GB; {per_token} rows a token",
        table.n_rows(),
        table.row_bytes(),
        (table.n_rows() * table.row_bytes() as u64) as f64 / 1e9
    );
    let (hot, tokens) = heat(&warm, &tokenizer, &hash)?;
    if !warm.is_empty() {
        println!("heat: {tokens} tokens ask for {} different rows", hot.len());
    }
    for run in &runs {
        let requests = &read_run(run, &tokenizer, &hash)?;
        let mut asked = HashSet::new();
        let mut rows = 0;
        for row in requests.iter().flat_map(|r| r.prompt.iter().chain(&r.reply)) {
            asked.insert(*row);
            rows += 1;
        }
        let blocks: HashSet<u64> =
            asked.iter().map(|r| (first + r * table.row_bytes() as u64) / BLOCK).collect();
        println!(
            "\n{}: {} requests, {} tokens, {rows} rows asked for, {} different ones in {} blocks",
            run.display(),
            requests.len(),
            rows / per_token,
            asked.len(),
            blocks.len()
        );
        println!(
            "| Memory | Kept | Prompt rows found | Reads a prompt token | Reply rows found | Reads a reply token | Reply tokens without a read |"
        );
        println!("| ---: | --- | ---: | ---: | ---: | ---: | ---: |");
        // More room than everything asked for changes nothing, so it is not reserved.
        let (all_rows, all_blocks) = (asked.len() + 1, 2 * blocks.len() + 1);
        let hot = &hot;
        let lines: Vec<Result<String>> = std::thread::scope(|scope| {
            let mut players = Vec::new();
            for kept in ["rows", "pages", "heat"] {
                for size in SIZES
                    .into_iter()
                    .filter(|size| kept != "heat" || (!hot.is_empty() && *size > RECENT))
                {
                    players.push(scope.spawn(move || {
                        let pages = kept == "pages";
                        let bytes = if pages { BLOCK as usize } else { table.row_bytes() };
                        // As `RowCache` counts: 25 bytes beside each row.
                        let each = bytes + 25;
                        let most = if pages { all_blocks } else { all_rows };
                        let budget = if kept == "heat" { RECENT } else { size };
                        let fixed: Option<HashSet<u64>> = (kept == "heat")
                            .then(|| hot.iter().take((size - RECENT) / each).copied().collect());
                        let memory = Memory {
                            fixed: fixed.as_ref(),
                            cache: RowCache::new(bytes, (budget / each).min(most) * each),
                            pages,
                            filler: vec![0; bytes],
                        };
                        let [p, r] = play(requests, table, first, per_token, memory)?;
                        Ok(format!(
                            "| {} MiB | {kept} | {:.1} % | {:.2} | {:.1} % | {:.2} | {:.1} % |",
                            size / MIB,
                            Sum::per_cent(p.hits, p.rows),
                            p.reads as f64 / p.tokens.max(1) as f64,
                            Sum::per_cent(r.hits, r.rows),
                            r.reads as f64 / r.tokens.max(1) as f64,
                            Sum::per_cent(r.whole, r.tokens),
                        ))
                    }));
                }
            }
            players.into_iter().map(|p| p.join().expect("a player ends")).collect()
        });
        for line in lines {
            println!("{}", line?);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The rows `the_hash_gives_stratas_oracle_rows` of `ares-model` holds `Lookup::rows_of` to.
    #[test]
    fn the_hash_is_the_engines() {
        let head_vocab: Vec<u64> =
            [3, 23, 33, 47, 59, 63, 69, 77, 81, 93, 107, 147, 153, 159, 161, 171]
                .map(|n| 20_000_000 + n)
                .to_vec();
        let head_offset = head_vocab.iter().scan(0, |at, n| Some(std::mem::replace(at, *at + n)));
        let hash = Hash {
            multipliers: vec![23703573157769, 20109073645365, 8052911324071],
            heads_per_ngram: 8,
            head_offset: head_offset.collect(),
            head_vocab,
            cut: 248044,
        };
        let rows = |token, before: &[u32]| {
            let mut rows = Vec::new();
            hash.rows_of(token, before, &mut rows);
            rows
        };
        assert_eq!(
            rows(11, &[]),
            [
                13555483, 24877159, 54278900, 63631058, 98394898, 117447587, 136774765, 157274238,
                173487882, 192109366, 213364329, 236577563, 258758149, 262164274, 283572184,
                312653920
            ]
        );
        assert_eq!(
            rows(44, &[9, 33, 22]),
            [
                12721672, 27113445, 44309803, 60385209, 97021817, 115900810, 134219364, 151977589,
                161183764, 181257609, 201344488, 221596875, 241635416, 261674107, 281687144,
                301751935
            ]
        );
    }
}
