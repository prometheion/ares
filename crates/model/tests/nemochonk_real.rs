//! The `nemochonk` reference on Mistral 5 Nano (NemoChonk-Nano-95B-A7B). The test
//! needs the model file (50 GB in two parts, never in the repository) and skips
//! with a message unless it is told where it is:
//!
//! ```sh
//! ARES_TEST_MISTRAL5_NANO=<...>/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf \
//! ARES_TEST_MISTRAL5_NANO_MTP=<...>/mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf \
//!   cargo test -p ares-model --test nemochonk_real -- --nocapture
//! ```
//!
//! The file is mapped, and only the experts the tokens pick are read. It is held
//! to what llama.cpp's CPU backend computed for the same file and tokens
//! (`tests/golden/nemochonk-real.txt`; how it was made is in
//! `tools/q4capture/README.md`, section 7).

use ares_gguf::Gguf;
use ares_model::nemochonk::{
    Config, FeedForward, LogitRows, MtpState, MtpWeights, Reference, SequenceState, Weights,
};
use common::helpers::argmax;

mod common;

/// One text of the fixture.
#[derive(Default)]
struct Text {
    name: String,
    tokens: Vec<u32>,
    /// Per row the three largest logits.
    logits: Vec<Vec<(u32, f32)>>,
    /// The tokens the MTP block's cells are paired with: those of the text from the second
    /// on, then a chain's.
    paired: Vec<u32>,
    drafts: Vec<Vec<(u32, f32)>>,
}

fn texts() -> Vec<Text> {
    let mut texts: Vec<Text> = Vec::new();
    for line in include_str!("golden/nemochonk-real.txt").lines() {
        let Some((what, rest)) = line.split_once(' ') else { continue };
        let ids = || rest.split(' ').map(|id| id.parse().expect("a token")).collect();
        let row = || {
            let words: Vec<&str> = rest.split(' ').skip(1).collect();
            let pairs = words.as_chunks::<2>().0.iter();
            pairs
                .map(|p| (p[0].parse().expect("a token"), p[1].parse().expect("a logit")))
                .collect()
        };
        if what == "text" {
            texts.push(Text { name: rest.to_owned(), ..Text::default() });
            continue;
        }
        let Some(text) = texts.last_mut() else { continue };
        match what {
            "tokens" => text.tokens = ids(),
            "logits" => text.logits.push(row()),
            "draft-tokens" => text.paired = ids(),
            "draft-logits" => text.drafts.push(row()),
            other => panic!("the fixture has no '{other}'"),
        }
    }
    texts
}

/// How far the rows are from llama.cpp's, by its three largest logits of each.
struct Distance {
    bounds: Bounds,
    rows: usize,
    same: usize,
    sum: f64,
    largest: f32,
    /// The rows that are further away than the bounds below.
    wrong: Vec<String>,
}

impl Distance {
    fn within(bounds: Bounds) -> Self {
        Self { bounds, rows: 0, same: 0, sum: 0.0, largest: 0.0, wrong: Vec::new() }
    }

    /// Adds a row. Another pick is only right where llama.cpp's two largest logits are nearer to
    /// each other than the two implementations may be.
    fn add(&mut self, what: &str, logits: &[f32], theirs: &[(u32, f32)]) {
        let apart = theirs.iter().map(|&(token, value)| (logits[token as usize] - value).abs());
        let row = apart.clone().fold(0.0, f32::max);
        self.sum += apart.map(f64::from).sum::<f64>();
        self.rows += 1;
        self.largest = self.largest.max(row);
        let own = argmax(logits);
        self.same += usize::from(own == theirs[0].0);
        let clear = theirs[0].1 - theirs[1].1 > self.bounds.logit;
        if row > self.bounds.logit || (own != theirs[0].0 && clear) {
            self.wrong.push(format!("{what}: {own}, {row} from {theirs:?}"));
        }
        if row > self.bounds.logit / 2.0 {
            eprintln!("  {what}: {row:.3} from {theirs:?}");
        }
    }

    /// Prints the distance of the rows of `what` and adds what is wrong with them.
    fn finish(mut self, what: &str, wrong: &mut Vec<String>) {
        let mean = self.sum / (3 * self.rows) as f64;
        eprintln!(
            "{what}: {} of {} picks, logits {mean:.3} apart on average, {:.3} at most",
            self.same, self.rows, self.largest
        );
        wrong.append(&mut self.wrong);
        if mean > self.bounds.mean {
            wrong.push(format!("{what}: {mean} on average"));
        }
        if self.same + OTHER_PICKS < self.rows {
            wrong.push(format!("{what}: {} of {} picks", self.same, self.rows));
        }
    }
}

/// How far a logit may be from llama.cpp's, and how far the logits of a text may be on average.
/// llama.cpp rounds the input of every quantized matrix to 8 bits, and the reference does not:
/// that alone moves the logits (measured 2026-12-24). Layer by layer, on the same input and with
/// the same rounding, the two are 1e-7 apart (`tools/q4capture/README.md`, section 7), which is
/// the check to repeat when this fails.
#[derive(Clone, Copy)]
struct Bounds {
    logit: f32,
    mean: f64,
}

/// The model's own rows: 0.060 to 0.070 on average, 0.37 at most. The reference gives the same
/// bits in every run, so the bounds can be near: with an epsilon of 1e-6 instead of 1e-5 in the
/// reads of the streams two of the three texts are 0.094 and 0.106 away on average.
const MODEL: Bounds = Bounds { logit: 0.6, mean: 0.09 };

/// The rows of the MTP block: 0.13 to 0.21 on average, and one logit of 198 is 1.8 away.
const BLOCK: Bounds = Bounds { logit: 2.5, mean: 0.3 };

/// How many rows of a text may have another largest logit than llama.cpp's (measured: one row
/// of the German text and one of its MTP block, none of the others).
const OTHER_PICKS: usize = 1;

#[test]
fn the_first_tokens_of_mistral_5_nano_are_llama_cpp_s() {
    let Some(path) = std::env::var_os("ARES_TEST_MISTRAL5_NANO") else {
        eprintln!("skipped: set ARES_TEST_MISTRAL5_NANO to the first part of the model file");
        return;
    };
    let started = std::time::Instant::now();
    let gguf = Gguf::open(&path).expect("the model file opens");
    let config = Config::from_gguf(&gguf).expect("config");
    let weights = Weights::load(&gguf, &config).expect("weights");
    // The table is built without reading an expert.
    eprintln!("configuration and weight table in {:.1} s", started.elapsed().as_secs_f64());
    assert_eq!((config.n_layer(), config.n_embd, config.n_stream), (40, 3072, 3));
    let attention: Vec<usize> = (0..40).filter(|&layer| config.is_attention(layer)).collect();
    assert_eq!(attention, [3, 7, 12, 17, 22, 27, 32, 36]);
    let layers = |kind: fn(&FeedForward) -> bool| -> Vec<usize> {
        (0..40).filter(|&layer| kind(&config.layers[layer].ffn)).collect()
    };
    assert_eq!(layers(|ffn| matches!(ffn, FeedForward::Dense { ff: 12_288 })), [0, 1, 38, 39]);
    assert_eq!(layers(|ffn| *ffn == FeedForward::None), [2, 6, 11, 16, 21, 26, 31, 35]);

    let file = std::env::var_os("ARES_TEST_MISTRAL5_NANO_MTP")
        .map(|path| Gguf::open(path).expect("the file of the MTP block opens"));
    if file.is_none() {
        eprintln!("without its MTP block: ARES_TEST_MISTRAL5_NANO_MTP is not set");
    }
    let head = file.as_ref().map(|file| {
        assert!(MtpWeights::is_block_file(file));
        MtpWeights::load(file, &config).expect("the MTP block")
    });

    let texts = texts();
    assert!(!texts.is_empty(), "the fixture has texts");
    let reference = Reference::new(&config, &weights).keep_residual(false);
    let mut wrong = Vec::new();
    for text in &texts {
        let (n, wide) = (text.tokens.len(), config.n_embd);
        // The first half in one window, the rest token by token.
        let mut state = SequenceState::new(&config);
        let mut near = Distance::within(MODEL);
        let mut mix = Vec::new();
        let steps = std::iter::once(0..n / 2).chain((n / 2..n).map(|row| row..row + 1));
        for rows in steps {
            let tokens = &text.tokens[rows.clone()];
            let window = reference.forward(&mut state, tokens, LogitRows::All).expect("rows");
            for (at, row) in rows.enumerate() {
                let logits = window.logits_of(at).expect("logits");
                near.add(&format!("{}, row {row}", text.name), logits, &text.logits[row]);
            }
            mix.extend_from_slice(&window.final_mix);
        }
        near.finish(&text.name, &mut wrong);

        let Some(head) = &head else { continue };
        let mut near = Distance::within(BLOCK);
        let mut state = MtpState::new();
        let (before, last) = mix.split_at((n - 1) * wide);
        let follow = reference
            .draft_window(head, &state, before, &text.paired[..n - 1], LogitRows::All)
            .expect("the block");
        reference.mtp_commit(&mut state, &follow, n - 1).expect("commit");
        let mut y = last.to_vec();
        for (cell, theirs) in text.drafts.iter().enumerate() {
            let what = format!("{}, cell {cell} of the MTP block", text.name);
            if cell < n - 1 {
                near.add(&what, follow.logits_of(cell).expect("logits"), theirs);
                continue;
            }
            let token = [text.paired[cell]];
            let link =
                reference.draft_window(head, &state, &y, &token, LogitRows::All).expect("link");
            reference.mtp_commit(&mut state, &link, 1).expect("commit");
            near.add(&what, &link.logits, theirs);
            y = link.state;
        }
        near.finish(&format!("{}, the MTP block", text.name), &mut wrong);
    }
    eprintln!("{:.0} s", started.elapsed().as_secs_f64());
    assert!(wrong.is_empty(), "{wrong:#?}");
}
