//! The made-up `nemochonk` model of `ares_model::nemochonk::synthetic` against
//! llama.cpp (`tools/q4capture/README.md`, section 7).
//!
//! ```sh
//! cargo run -p ares-model --example nemochonk -- write OUT_DIR [f32|shipped] [SEED] [TOKENS]
//! cargo run -p ares-model --example nemochonk -- compare MODEL.gguf CAPTURE_DIR [rounded] [BLOCK.gguf]
//! cargo run -p ares-model --example nemochonk -- fixture CAPTURE_DIR [ROWS]
//! ```
//!
//! `write` writes `OUT_DIR/nemochonk-<types>.gguf`, the tiny model with its MTP
//! block, and `OUT_DIR/prompt.tokens`. The defaults are `f32`, seed 1 and 48
//! tokens.
//!
//! `compare` runs the reference on the tokens of a dump `q4capture` made of the
//! file and prints how far the two are apart. Per layer: the residual behind it,
//! the same where the layer is given llama.cpp's own input, the rows whose
//! experts or cells differ, the matrices of a recurrent layer at the end. Then
//! the logits, and those of the MTP block where the dump has it (`CAP_DRAFT`).
//! For a row whose experts differ it prints the lead of the reference's pick over
//! llama.cpp's: a near tie, or a difference that matters. With `rounded` the
//! reference rounds the input of every quantized matrix as llama.cpp does.
//! `BLOCK.gguf` is the file of the MTP block alone, for a model file without it.
//!
//! `fixture` prints the numbers of a dump that `tests/nemochonk.rs` holds the
//! reference to (`tests/golden/nemochonk-tiny.txt`). With `ROWS` it prints only the
//! logits and the experts of the first rows, for a file in the published types
//! (`tests/golden/nemochonk-tiny-shipped.txt`).

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use ares_gguf::Gguf;
use ares_model::nemochonk::synthetic::{Holds, Shape, Synthetic, Types};
use ares_model::nemochonk::weights::{FeedForwardWeights, Moe};
use ares_model::nemochonk::{
    Config, LogitRows, MtpState, MtpWeights, Recorder, Reference, SequenceState, Weights,
};
use ares_model::reference::{matmul, sigmoid};

type AnyError = Box<dyn std::error::Error>;

/// Every which logit the fixture keeps.
const LOGIT_STEP: usize = 32;

/// Every which cell's score the fixture keeps.
const SCORE_STEP: usize = 4;

fn main() -> Result<(), AnyError> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    match args[..] {
        ["write", out, ref rest @ ..] => write(Path::new(out), rest),
        ["compare", model, dump, ref rest @ ..] => {
            let rounded = rest.first() == Some(&"rounded");
            let block = rest.get(usize::from(rounded)).map(Path::new);
            compare(Path::new(model), &Dump::open(dump)?, rounded, block)
        }
        ["fixture", dump] => fixture(&Dump::open(dump)?),
        ["fixture", dump, rows] => first_rows(&Dump::open(dump)?, rows.parse()?),
        _ => Err("usage: nemochonk write OUT_DIR [f32|shipped] [SEED] [TOKENS] | \
                  compare MODEL.gguf CAPTURE_DIR [rounded] [BLOCK.gguf] | \
                  fixture CAPTURE_DIR [ROWS]"
            .into()),
    }
}

fn write(out: &Path, rest: &[&str]) -> Result<(), AnyError> {
    let name = rest.first().copied().unwrap_or("f32");
    let types = match name {
        "f32" => Types::F32,
        "shipped" => Types::Shipped,
        other => return Err(format!("unknown tensor types '{other}'").into()),
    };
    let seed: u64 = rest.get(1).map_or(Ok(1), |s| s.parse())?;
    let n: usize = rest.get(2).map_or(Ok(48), |s| s.parse())?;
    std::fs::create_dir_all(out)?;
    let model = Synthetic::tiny(seed).types(types);
    let path = out.join(format!("nemochonk-{name}.gguf"));
    model.write(&path, Holds::ModelAndBlock)?;
    let tokens: Vec<String> = model.shape.tokens(n, seed).iter().map(u32::to_string).collect();
    std::fs::write(out.join("prompt.tokens"), tokens.join(" ") + "\n")?;
    println!("{} and {n} tokens (seed {seed})", path.display());
    Ok(())
}

/// What `q4capture` wrote into a directory.
struct Dump {
    dir: PathBuf,
    index: String,
    tokens: Vec<u32>,
}

impl Dump {
    fn open(dir: &str) -> Result<Self, AnyError> {
        let dir = PathBuf::from(dir);
        let index = std::fs::read_to_string(dir.join("index.txt"))?;
        let tokens = numbers(&std::fs::read_to_string(dir.join("tokens.txt"))?)?;
        Ok(Self { dir, index, tokens })
    }

    /// The 32-bit values of a file, `None` when the dump has none of the name.
    fn words(&self, file: &str) -> Option<Vec<[u8; 4]>> {
        let bytes = std::fs::read(self.dir.join(file)).ok()?;
        Some(bytes.as_chunks::<4>().0.to_vec())
    }

    fn f32s(&self, file: &str) -> Option<Vec<f32>> {
        Some(self.words(file)?.into_iter().map(f32::from_le_bytes).collect())
    }

    /// The width of a row of a dumped node: its first dimension.
    fn width(&self, file: &str) -> Option<usize> {
        let line = self.index.lines().find(|line| line.split(' ').next() == Some(file))?;
        line.split(' ').nth(4)?.parse().ok()
    }

    /// The numbers a node of `i32` lists for each row, each row in order.
    fn lists(&self, node: &str, layer: usize) -> Option<Vec<Vec<u32>>> {
        let file = format!("{node}-{layer}.0.i32");
        let values: Vec<u32> = self.words(&file)?.into_iter().map(u32::from_le_bytes).collect();
        let rows = values.chunks_exact(self.width(&file)?);
        Some(rows.map(|row| BTreeSet::from_iter(row).into_iter().copied().collect()).collect())
    }

    /// The cells the indexer of `layer` keeps for each row. While a row sees no
    /// more than the budget llama.cpp fills its list with cells behind the row,
    /// which its mask hides.
    fn cells(&self, layer: usize) -> Option<Vec<Vec<u32>>> {
        let mut lists = self.lists("indexer_top_k", layer)?;
        for (row, cells) in lists.iter_mut().enumerate() {
            cells.retain(|&cell| cell as usize <= row);
        }
        Some(lists)
    }

    /// The scores the indexer of `layer` gives the cells each row sees.
    fn scores(&self, layer: usize) -> Option<Vec<Vec<f32>>> {
        let file = format!("indexer_score-{layer}.0.f32");
        let values = self.f32s(&file)?;
        let rows = values.chunks_exact(self.width(&file)?).enumerate();
        Some(rows.map(|(row, scores)| scores[..=row].to_vec()).collect())
    }

    /// The residual behind `layer`, stream after stream in each row: a value of every stream
    /// lies beside the others in the dump.
    fn residual(&self, layer: usize, config: &Config) -> Option<Vec<f32>> {
        let theirs = self.f32s(&format!("l_out-{layer}.0.f32"))?;
        let mut rows = vec![0.0f32; theirs.len()];
        let wide = config.wide();
        for (row, theirs) in rows.chunks_exact_mut(wide).zip(theirs.chunks_exact(wide)) {
            for (i, &value) in theirs.iter().enumerate() {
                row[i % config.n_stream * config.n_embd + i / config.n_stream] = value;
            }
        }
        Some(rows)
    }

    /// The matrices of a recurrent layer behind the last call, `[head][value][key]`:
    /// llama.cpp keeps a square one for each head, whose further rows are 0.
    fn state(&self, layer: usize, [heads, values, keys]: [usize; 3]) -> Option<Vec<f32>> {
        let all = self.f32s(&format!("new_state-{layer}.0.f32"))?;
        let last = &all[all.len() - heads * keys * keys..];
        let heads = last.chunks_exact(keys * keys);
        Some(heads.flat_map(|matrix| &matrix[..values * keys]).copied().collect())
    }
}

fn numbers(text: &str) -> Result<Vec<u32>, std::num::ParseIntError> {
    text.split_whitespace().map(str::parse).collect()
}

/// The largest absolute difference, and the largest and the median RMS
/// difference of a row over the RMS of the row.
fn distance(ours: &[f32], theirs: &[f32], rows: usize) -> String {
    assert_eq!(ours.len(), theirs.len(), "the two results have different sizes");
    let width = ours.len() / rows;
    let mut largest = 0.0f64;
    let mut relative: Vec<f64> = ours
        .chunks_exact(width)
        .zip(theirs.chunks_exact(width))
        .map(|(a, b)| {
            let (mut diff, mut norm) = (0.0f64, 0.0f64);
            for (&x, &y) in a.iter().zip(b) {
                let d = f64::from(x) - f64::from(y);
                largest = largest.max(d.abs());
                diff += d * d;
                norm += f64::from(x) * f64::from(x);
            }
            (diff / norm.max(1e-300)).sqrt()
        })
        .collect();
    relative.sort_by(f64::total_cmp);
    let (worst, median) = (relative[rows - 1], relative[rows / 2]);
    format!("worst row {worst:.1e}, median {median:.1e}, largest difference {largest:.1e}")
}

/// How many rows of the two have other sets.
fn differing(ours: impl Iterator<Item = Vec<u32>>, theirs: &[Vec<u32>]) -> usize {
    ours.zip(theirs)
        .filter(|(ours, theirs)| {
            let mut ours = ours.clone();
            ours.sort_unstable();
            ours != **theirs
        })
        .count()
}

/// Prints the rows whose experts differ, with the lead the reference's own pick has over the one
/// llama.cpp took: the score is `sigmoid(router @ input) + bias`.
fn experts(what: &str, moe: &Moe<'_>, seen: &Recorder, layer: usize, theirs: &[Vec<u32>]) {
    let Some(input) = seen.tensor_of(Some(layer), "moe_in") else { return };
    let width = moe.router.cols();
    let mut rows = 0;
    for (row, input) in input.chunks_exact(width).enumerate() {
        let (ids, _) = &seen.routing[&(layer, row)];
        let own: Vec<u32> = ids.iter().filter(|id| !theirs[row].contains(id)).copied().collect();
        if own.is_empty() {
            continue;
        }
        rows += 1;
        let other = theirs[row].iter().filter(|id| !ids.contains(id));
        let logits = matmul(1, &moe.router, input, 1);
        let score =
            |id: u32| sigmoid(f64::from(logits[id as usize])) + f64::from(moe.bias[id as usize]);
        let least = own.iter().map(|&id| score(id)).fold(f64::INFINITY, f64::min);
        let most = other.map(|&id| score(id)).fold(f64::NEG_INFINITY, f64::max);
        println!(
            "{what}: row {row} has {} other experts, a lead of {:.1e}",
            own.len(),
            least - most
        );
    }
    println!("{what}: other experts in {rows} rows");
}

fn largest(row: &[f32]) -> usize {
    (0..row.len()).fold(0, |best, i| if row[i] > row[best] { i } else { best })
}

fn compare(model: &Path, dump: &Dump, rounded: bool, block: Option<&Path>) -> Result<(), AnyError> {
    let gguf = Gguf::open(model)?;
    let config = Config::from_gguf(&gguf)?;
    let weights = Weights::load(&gguf, &config)?;
    let reference = Reference::new(&config, &weights).round_as_llama_cpp(rounded);
    let n = dump.tokens.len();
    let empty = SequenceState::new(&config);
    let mut state = empty.clone();
    let mut seen = Recorder::default();
    let window = reference.window_observed(&state, &dump.tokens, LogitRows::All, &mut seen)?;
    reference.commit(&mut state, &window, n)?;

    let sizes = |layer: usize| match &config.layers[layer].mixer {
        ares_model::nemochonk::Mixer::Delta(d) => Some([d.n_head, d.value_dim, d.key_dim]),
        ares_model::nemochonk::Mixer::Attention(_) => None,
    };
    for layer in 0..config.n_layer() {
        if let Some(theirs) = dump.residual(layer, &config) {
            println!("layer {layer}: residual {}", distance(&window.residual[layer], &theirs, n));
            // The layer on llama.cpp's own input: what it adds by itself.
            let input = match layer {
                0 => seen.tensor_of(None, "embedding").map(|x| {
                    x.chunks_exact(config.n_embd).flat_map(|x| x.repeat(config.n_stream)).collect()
                }),
                _ => dump.residual(layer - 1, &config),
            };
            if let Some(input) = input {
                let out = reference.block(layer, &empty, &input, &mut ());
                println!("layer {layer}: on their input {}", distance(&out, &theirs, n));
            }
        }
        if let Some(theirs) = dump.lists("ffn_moe_topk", layer)
            && let Some(second) = &weights.layers[layer].second
            && let FeedForwardWeights::Experts { moe, .. } = &second.ffn
        {
            experts(&format!("layer {layer}"), moe, &seen, layer, &theirs);
        }
        if let Some(theirs) = dump.cells(layer) {
            let ours = (0..n).map(|row| seen.selection[&(layer, row)].0.clone());
            println!("layer {layer}: other cells in {} rows", differing(ours, &theirs));
        }
        if let Some(theirs) = dump.scores(layer) {
            // A row that sees no more than the budget has no scores in the reference.
            let apart = theirs.iter().enumerate().flat_map(|(row, theirs)| {
                let ours = &seen.selection[&(layer, row)].1;
                ours.iter().zip(theirs).map(|(a, b)| (a - b).abs())
            });
            let apart = apart.fold(0.0f32, f32::max);
            println!("layer {layer}: scores, largest difference {apart:.1e}");
        }
        if let Some(sizes) = sizes(layer)
            && let Some(theirs) = dump.state(layer, sizes)
            && let Some(ours) = state.delta(layer)
        {
            println!("layer {layer}: matrices {}", distance(ours, &theirs, sizes[0]));
        }
    }
    if let Some(theirs) = dump.f32s("logits.f32") {
        let same = window
            .logits
            .chunks_exact(config.n_vocab)
            .zip(theirs.chunks_exact(config.n_vocab))
            .filter(|(a, b)| largest(a) == largest(b))
            .count();
        println!("logits: {}, {same} of {n} picks", distance(&window.logits, &theirs, n));
    }

    let Some(theirs) = dump.f32s("draft-logits.f32") else { return Ok(()) };
    let paired = numbers(&std::fs::read_to_string(dump.dir.join("draft-tokens.txt"))?)?;
    let alone = block.map(Gguf::open).transpose()?;
    let head = MtpWeights::load(alone.as_ref().unwrap_or(&gguf), &config)?;
    let (cells, wide) = (n - 1, config.n_embd);
    let (before, last) = window.final_mix.split_at(cells * wide);
    let mut state = MtpState::new();
    let mut seen = Recorder::default();
    let follow = reference.draft_window_observed(
        &head,
        &state,
        before,
        &paired[..cells],
        LogitRows::All,
        &mut seen,
    )?;
    if let Some(theirs) = dump.lists("ffn_moe_topk", config.n_layer()) {
        experts("MTP block", &head.moe, &seen, config.n_layer(), &theirs);
    }
    reference.mtp_commit(&mut state, &follow, cells)?;
    let (their_cells, their_links) = theirs.split_at(cells * config.n_vocab);
    println!("MTP block, its cells: {}", distance(&follow.logits, their_cells, cells));
    // The block on llama.cpp's own state of the model.
    if let Some(y) = dump.f32s("result_norm.0.f32") {
        let y = &y[..cells * wide];
        let alone =
            reference.draft_window(&head, &MtpState::new(), y, &paired[..cells], LogitRows::All)?;
        println!("MTP block on their input: {}", distance(&alone.logits, their_cells, cells));
    }
    if cells < 64 {
        let rows = follow.logits.chunks_exact(config.n_vocab);
        for (row, (own, theirs)) in rows.zip(their_cells.chunks_exact(config.n_vocab)).enumerate() {
            println!("MTP block, cell {row}: {}", distance(own, theirs, 1));
        }
    }
    let mut y = last.to_vec();
    for (link, theirs) in their_links.chunks_exact(config.n_vocab).enumerate() {
        let token = paired[cells + link];
        let row = reference.draft_window(&head, &state, &y, &[token], LogitRows::All)?;
        reference.mtp_commit(&mut state, &row, 1)?;
        let (own, other) = (row.draft(0), largest(theirs));
        let logits = distance(&row.logits, theirs, 1);
        println!("MTP block, link {link}: {logits}, drafts {own:?} and {other}");
        y = row.state;
    }
    Ok(())
}

fn missing(what: &str) -> String {
    format!("the dump has no {what}")
}

fn list(values: &[u32]) -> String {
    values.iter().map(u32::to_string).collect::<Vec<_>>().join(" ")
}

/// Prints the logits the fixture keeps of the first `rows` rows of `file`.
fn print_logits(dump: &Dump, file: &str, name: &str, rows: usize) -> Result<(), AnyError> {
    let all = dump.f32s(file).ok_or_else(|| missing(file))?;
    for (row, values) in all.chunks_exact(Shape::tiny().n_vocab).enumerate().take(rows) {
        let kept: Vec<String> =
            values.iter().step_by(LOGIT_STEP).map(|v| format!("{v:.5}")).collect();
        println!("{name} {row} {}", kept.join(" "));
    }
    Ok(())
}

fn first_rows(dump: &Dump, rows: usize) -> Result<(), AnyError> {
    println!("tokens {}", list(&dump.tokens[..=rows]));
    print_logits(dump, "logits.f32", "logits", rows)?;
    print_logits(dump, "draft-logits.f32", "draft-logits", rows)?;
    for layer in 0..Shape::tiny().layers.len() {
        if let Some(experts) = dump.lists("ffn_moe_topk", layer) {
            for (row, experts) in experts.iter().enumerate().take(rows) {
                println!("experts {layer} {row} {}", list(experts));
            }
        }
    }
    Ok(())
}

fn fixture(dump: &Dump) -> Result<(), AnyError> {
    let shape = Shape::tiny();
    println!("tokens {}", list(&dump.tokens));
    print_logits(dump, "logits.f32", "logits", usize::MAX)?;
    println!(
        "draft-tokens {}",
        list(&numbers(&std::fs::read_to_string(dump.dir.join("draft-tokens.txt"))?)?)
    );
    print_logits(dump, "draft-logits.f32", "draft-logits", usize::MAX)?;
    // The links of the chain stand behind the cells whose next token the sequence has.
    let all = dump.f32s("draft-logits.f32").ok_or_else(|| missing("draft-logits.f32"))?;
    let links = all.chunks_exact(shape.n_vocab).skip(dump.tokens.len() - 1);
    println!("drafts {}", list(&links.map(|row| largest(row) as u32).collect::<Vec<_>>()));
    for (layer, kind) in shape.layers.iter().enumerate() {
        for row in (0..dump.tokens.len()).rev().step_by(5) {
            if let Some(experts) = dump.lists("ffn_moe_topk", layer) {
                println!("experts {layer} {row} {}", list(&experts[row]));
            }
            if kind.attention && row >= shape.top_k {
                let cells = dump.cells(layer).ok_or_else(|| missing("indexer_top_k"))?;
                println!("cells {layer} {row} {}", list(&cells[row]));
                let scores = dump.scores(layer).ok_or_else(|| missing("indexer_score"))?;
                let kept = scores[row].iter().step_by(SCORE_STEP);
                let kept: Vec<String> = kept.map(|v| format!("{v:.6}")).collect();
                println!("scores {layer} {row} {}", kept.join(" "));
            }
        }
        if !kind.attention {
            let sizes = [shape.delta_heads, shape.value_dim, shape.state_size];
            let state = dump.state(layer, sizes).ok_or_else(|| missing("new_state"))?;
            for (head, matrix) in state.chunks_exact(sizes[1] * sizes[2]).enumerate() {
                // A diagonal through values and keys.
                let kept: Vec<String> = (0..16)
                    .map(|i| format!("{:.6}", matrix[(4 * i + 1) * sizes[2] + 7 * i + 3]))
                    .collect();
                println!("state {layer} {head} {}", kept.join(" "));
            }
        }
    }
    Ok(())
}
