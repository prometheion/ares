//! The whole `deepseek41` reference against llama.cpp's CPU path on the
//! made-up model, with and without Engram: golden logits of texts below and
//! above every limit (`tests/golden/deepseek41-tiny-logits.txt`).

use std::path::PathBuf;

use ares_gguf::Gguf;
use ares_model::deepseek41::reference::{LogitRows, Reference, SequenceState};
use ares_model::deepseek41::synthetic::{Kind, Shape, Synthetic};
use ares_model::deepseek41::{Config, Weights};

fn model_path(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("deepseek41-llama-{name}.gguf"))
}

fn shape_with_engram(with_engram: bool) -> Shape {
    let mut shape = Shape::tiny();
    if !with_engram {
        for layer in &mut shape.layers {
            let mut kind: Kind = *layer;
            kind.engram = false;
            *layer = kind;
        }
    }
    shape
}

fn open(name: &str, with_engram: bool) -> Gguf {
    let path = model_path(name);
    Synthetic { shape: shape_with_engram(with_engram), seed: 1 }
        .write(&path)
        .expect("the test directory is writable");
    Gguf::open(&path).expect("the writer makes a valid file")
}

struct Case {
    with_engram: bool,
    name: String,
    tokens: Vec<u32>,
    rows: Vec<Vec<f32>>,
}

fn parse_golden(text: &str) -> Vec<Case> {
    let mut cases: Vec<Case> = Vec::new();
    for line in text.lines() {
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let words: Vec<&str> = line.split_whitespace().collect();
        match words[0] {
            "case" => {
                assert_eq!(words.len(), 3, "{line}");
                cases.push(Case {
                    with_engram: words[1] == "with",
                    name: words[2].to_owned(),
                    tokens: Vec::new(),
                    rows: Vec::new(),
                });
            }
            "tokens" => {
                let case = cases.last_mut().expect("a case line comes first");
                case.tokens = words[1..].iter().map(|w| w.parse().unwrap()).collect();
            }
            "row" => {
                let case = cases.last_mut().expect("a case line comes first");
                let row: usize = words[1].parse().unwrap();
                assert_eq!(row, case.rows.len());
                case.rows.push(words[2..].iter().map(|w| w.parse().unwrap()).collect());
            }
            other => panic!("unknown golden line word {other:?}: {line}"),
        }
    }
    cases
}

fn relative_rms(got: &[f32], want: &[f32]) -> f64 {
    let mut err = 0.0f64;
    let mut norm = 0.0f64;
    for (&g, &w) in got.iter().zip(want) {
        let d = f64::from(g) - f64::from(w);
        err += d * d;
        norm += f64::from(w) * f64::from(w);
    }
    (err / norm.max(1e-30)).sqrt()
}

/// The worst logit difference allowed, relative to the row's norm, for the
/// golden texts of at most 108 tokens, and for the 948-token text.
const BOUND_108: f64 = 2e-5;
const BOUND_948: f64 = 1.5e-5;

#[test]
fn the_whole_model_logits_match_llama_cpp() {
    // The model files are written here so they can be given to the llama.cpp
    // program that made the golden file (the command is in its head).
    let with_engram = open("with-engram", true);
    let without_engram = open("without-engram", false);
    let cases = parse_golden(include_str!("golden/deepseek41-tiny-logits.txt"));
    assert!(cases.len() >= 7, "the golden file has the cases of the brief");
    let mut worst = 0.0f64;
    let mut total = 0.0f64;
    let mut rows = 0usize;
    for case in &cases {
        let gguf = if case.with_engram { &with_engram } else { &without_engram };
        let config = Config::from_gguf(gguf).expect("config");
        let weights = Weights::load(gguf, &config).expect("weights");
        assert_eq!(config.engram.is_some(), case.with_engram);
        let reference = Reference::new(&config, &weights);
        let mut state = SequenceState::new(&config);
        let window = reference.forward(&mut state, &case.tokens, LogitRows::All);
        assert_eq!(window.rows(), case.rows.len(), "{}", case.name);
        assert!(
            window.ties.indexer.is_empty()
                && window.ties.candidate.is_empty()
                && window.ties.router.is_empty(),
            "{} has a tie at a choice border: {:?}",
            case.name,
            window.ties
        );
        let bound = if case.tokens.len() <= 108 { BOUND_108 } else { BOUND_948 };
        let (mut case_worst, mut case_sum) = (0.0f64, 0.0f64);
        for (row, want) in case.rows.iter().enumerate() {
            let got = window.logits_of(row).expect("every row has logits");
            assert_eq!(got.len(), want.len());
            let diff = relative_rms(got, want);
            assert!(
                diff <= bound,
                "{} row {row}: relative difference {diff:.3e} is above {bound:.1e}",
                case.name
            );
            case_worst = case_worst.max(diff);
            case_sum += diff;
            worst = worst.max(diff);
            total += diff;
            rows += 1;
        }
        eprintln!(
            "{} with_engram={} tokens={} rows={} worst={case_worst:.3e} mean={:.3e}",
            case.name,
            case.with_engram,
            case.tokens.len(),
            case.rows.len(),
            case_sum / case.rows.len() as f64
        );
    }
    eprintln!("all rows={rows} worst={worst:.3e} mean={:.3e}", total / rows as f64);
}
