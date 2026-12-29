//! The CPU reference of `deepseek41` on the made-up model: every part against
//! a second, plainly written calculation, and the Engram hash against vectors
//! made with llama.cpp's own code (`tests/golden/deepseek41-engram.txt`).

use std::path::PathBuf;

use ares_gguf::Gguf;
use ares_model::deepseek41::reference::{EngramToken, engram_hash, engram_layer, engram_token};
use ares_model::deepseek41::synthetic::Synthetic;
use ares_model::deepseek41::weights::EngramWeights;
use ares_model::deepseek41::{Config, Engram, Weights};

/// Opens the made-up model with `seed` and returns the file.
fn open(name: &str, seed: u64) -> Gguf {
    let path =
        PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("deepseek41-ref-{name}.gguf"));
    std::fs::write(&path, Synthetic::tiny(seed).bytes()).expect("the test directory is writable");
    Gguf::open(&path).expect("the writer makes a valid file")
}

fn load(gguf: &Gguf) -> (Config, Weights<'_>) {
    let config = Config::from_gguf(gguf).expect("config");
    let weights = Weights::load(gguf, &config).expect("weights");
    (config, weights)
}

fn close(got: &[f32], want: &[f32], what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: lengths");
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        let diff = (g - w).abs();
        let limit = 1e-4 * w.abs().max(1.0);
        assert!(diff <= limit, "{what}[{i}]: {g} against {w}");
    }
}

/// Parses a golden file of the Engram hash.
fn golden_cases(text: &str) -> Vec<(usize, usize, Vec<EngramToken>, Vec<u64>)> {
    let lines: Vec<&str> =
        text.lines().filter(|l| !l.starts_with('#') && !l.trim().is_empty()).collect();
    let mut cases = Vec::new();
    for chunk in lines.as_chunks::<3>().0 {
        let case: Vec<&str> = chunk[0].split_whitespace().collect();
        assert_eq!(case[0], "case");
        let layer: usize = case[1].parse().unwrap();
        let pos: usize = case[2].parse().unwrap();
        let tokens: Vec<&str> = chunk[1].split_whitespace().collect();
        assert_eq!(tokens[0], "tokens");
        let mut window = Vec::new();
        for pair in tokens[1..].as_chunks::<2>().0 {
            window.push(EngramToken { id: pair[0].parse().unwrap(), image: pair[1] != "0" });
        }
        let rows: Vec<&str> = chunk[2].split_whitespace().collect();
        assert_eq!(rows[0], "rows");
        let rows: Vec<u64> = rows[1..].iter().map(|w| w.parse().unwrap()).collect();
        cases.push((layer, pos, window, rows));
    }
    assert_eq!(lines.len(), cases.len() * 3, "the golden file has three lines a case");
    cases
}

#[test]
fn the_engram_hash_matches_llama_cpp_golden() {
    let gguf = open("hash-golden", 1);
    let config = Config::from_gguf(&gguf).expect("config");
    let e = config.engram.as_ref().expect("the Engram description");
    let cases = golden_cases(include_str!("golden/deepseek41-engram.txt"));
    assert!(cases.len() >= 10, "the golden file has the cases of the brief");
    for (i, (layer, pos, tokens, want)) in cases.iter().enumerate() {
        let got = engram_hash(e, *layer, *pos, tokens);
        assert_eq!(got.len(), e.cols(), "case {i}");
        assert_eq!(&got, want, "case {i}, layer {layer}, position {pos}");
    }
}

#[test]
fn the_hash_maps_tokens_treats_bad_ids_as_cuts_and_can_overflow() {
    let gguf = open("hash-cuts", 1);
    let config = Config::from_gguf(&gguf).expect("config");
    let e = config.engram.as_ref().expect("the Engram description");
    let tok = |id, image| EngramToken { id, image };

    assert_eq!(engram_token(e, 11, false), Some(e.token_map[11]));
    assert_eq!(engram_token(e, 97, false), None, "an id beyond the map cuts");
    assert_eq!(engram_token(e, 11, true), None, "an image token cuts");

    // An image token and a token beyond the map cut the same way: themselves and all older.
    let image = engram_hash(e, 1, 2, &[tok(11, false), tok(33, true), tok(44, false)]);
    let beyond = engram_hash(e, 1, 2, &[tok(11, false), tok(97, false), tok(44, false)]);
    assert_eq!(image, beyond);
    let plain = engram_hash(e, 1, 2, &[tok(11, false), tok(22, false), tok(44, false)]);
    assert_ne!(image, plain);

    // The image current token is the pad token and every older token is pad too.
    let image_now = engram_hash(e, 1, 5, &[tok(11, false), tok(22, false), tok(33, true)]);
    let pad_now = engram_hash(e, 1, 0, &[tok(e.pad_token_id as u32, false)]);
    assert_eq!(image_now, pad_now);

    // Repeated tokens hash alike from the same compressed ids.
    assert_eq!(
        engram_hash(e, 1, 4, &[tok(0, false), tok(50, false), tok(0, false), tok(50, false)]),
        engram_hash(e, 1, 4, &[tok(0, false), tok(0, false), tok(0, false), tok(0, false)])
    );

    // The arithmetic is 64-bit wrapping: a multiplier near the top wraps exactly.
    let mut big: Engram = e.clone();
    big.multipliers[0] = u64::MAX / 3;
    let rows = engram_hash(&big, 1, 0, &[tok(11, false)]);
    let t = e.token_map[11] as u64;
    let pad = e.pad_token as u64;
    let rolling = t.wrapping_mul(big.multipliers[0]) ^ pad.wrapping_mul(big.multipliers[1]);
    for h in 0..e.heads_per_ngram {
        let col = h;
        let want = e.head_offsets[col] + rolling % e.head_vocab_sizes[col];
        assert_eq!(rows[col], want);
    }
}

/// The stages of one plainly written Engram layer.
struct PlainEngram {
    rows: Vec<u64>,
    gathered: Vec<f32>,
    projection: Vec<f32>,
    gates: Vec<f32>,
    output: Vec<f32>,
}

/// The gathered rows, projection, gate and update of one Engram layer, written
/// plainly with plain loops over decoded data.
fn plain_engram(
    config: &Config,
    weights: &Weights<'_>,
    layer: usize,
    pos: usize,
    tokens: &[EngramToken],
    h: &[f32],
) -> PlainEngram {
    let e = config.engram.as_ref().unwrap();
    let w: &EngramWeights<'_> = weights.layers[layer].engram.as_ref().unwrap();
    let table = weights.engram_table.as_ref().unwrap();
    let n = config.n_embd;
    let hc = config.hyper_connection.count;
    let rows = engram_hash(e, layer, pos, tokens);

    // Gathered rows.
    let cols = e.cols();
    let mut gathered = vec![0.0f32; cols * e.row_dim];
    let mut one = vec![0.0f32; e.row_dim];
    for (j, &row) in rows.iter().enumerate() {
        table.decode_row(row as usize, &mut one);
        gathered[j * e.row_dim..(j + 1) * e.row_dim].copy_from_slice(&one);
    }

    // Projection through the decoded matrix.
    let kv_matrix = w.kv.decode();
    let kv_rows = w.kv.rows();
    let kv_cols = w.kv.cols();
    let mut projection = vec![0.0f32; kv_rows];
    for j in 0..kv_rows {
        let mut sum = 0.0f64;
        for i in 0..kv_cols {
            sum += f64::from(kv_matrix[j * kv_cols + i]) * f64::from(gathered[i]);
        }
        projection[j] = sum as f32;
    }

    // Gates and update.
    let mut gates = vec![0.0f32; hc];
    let mut output = h.to_vec();
    let value = &projection[hc * n..(hc + 1) * n];
    let image = tokens.last().is_some_and(|t| t.image);
    for s in 0..hc {
        if image {
            gates[s] = 0.0;
            continue;
        }
        let hh = &h[s * n..(s + 1) * n];
        let kk = &projection[s * n..(s + 1) * n];
        let ww = &w.gate[s * n..(s + 1) * n];
        let mut dot = 0.0f64;
        for d in 0..n {
            dot += f64::from(hh[d]) * f64::from(ww[d]) * f64::from(kk[d]);
        }
        let mean_h: f64 = hh.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>() / n as f64;
        let mean_k: f64 = kk.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>() / n as f64;
        dot *= 1.0 / (mean_h + f64::from(config.rms_eps)).sqrt();
        dot *= 1.0 / (mean_k + f64::from(config.rms_eps)).sqrt();
        dot /= (n as f64).sqrt();
        let mag = dot.abs().max(1e-6).sqrt();
        let signed = if dot == 0.0 { mag } else { mag.copysign(dot) };
        let gate = 1.0 / (1.0 + (-signed).exp());
        gates[s] = gate as f32;
        for (o, (&x, &v)) in output[s * n..(s + 1) * n].iter_mut().zip(hh.iter().zip(value)) {
            *o = (f64::from(x) + gate * f64::from(v)) as f32;
        }
    }
    PlainEngram { rows, gathered, projection, gates, output }
}

#[test]
fn the_engram_layer_matches_a_plain_calculation() {
    let gguf = open("engram-layer", 1);
    let (config, weights) = load(&gguf);
    let n = config.n_embd;
    let hc = config.hyper_connection.count;
    let h: Vec<f32> = (0..hc * n).map(|i| (i as f32 * 0.037) - 1.3).collect();
    for (layer, pos, tokens) in [
        (
            1usize,
            3usize,
            vec![
                EngramToken { id: 11, image: false },
                EngramToken { id: 22, image: false },
                EngramToken { id: 33, image: false },
                EngramToken { id: 44, image: false },
            ],
        ),
        (
            4usize,
            8usize,
            vec![
                EngramToken { id: 1, image: false },
                EngramToken { id: 2, image: false },
                EngramToken { id: 3, image: false },
                EngramToken { id: 4, image: false },
                EngramToken { id: 5, image: false },
                EngramToken { id: 6, image: false },
                EngramToken { id: 7, image: false },
                EngramToken { id: 8, image: false },
                EngramToken { id: 9, image: false },
            ],
        ),
    ] {
        let stages = engram_layer(&config, &weights, layer, pos, &tokens, &h);
        let plain = plain_engram(&config, &weights, layer, pos, &tokens, &h);
        assert_eq!(stages.rows, plain.rows);
        close(&stages.gathered, &plain.gathered, "gathered");
        close(&stages.projection, &plain.projection, "projection");
        close(&stages.gates, &plain.gates, "gates");
        close(&stages.output, &plain.output, "output");
        assert_eq!(stages.output.len(), h.len());
    }
}

#[test]
fn an_image_token_gets_a_zero_gate_and_no_contribution() {
    let gguf = open("engram-image", 1);
    let (config, weights) = load(&gguf);
    let n = config.n_embd;
    let hc = config.hyper_connection.count;
    let h: Vec<f32> = (0..hc * n).map(|i| (i as f32 * 0.011) - 0.7).collect();
    let tokens = vec![
        EngramToken { id: 11, image: false },
        EngramToken { id: 22, image: false },
        EngramToken { id: 33, image: true },
    ];
    let stages = engram_layer(&config, &weights, 1, 2, &tokens, &h);
    assert!(stages.gates.iter().all(|&g| g == 0.0), "{:?}", stages.gates);
    assert_eq!(stages.output, h);
    let e = config.engram.as_ref().unwrap();
    let pad = engram_hash(e, 1, 0, &[EngramToken { id: e.pad_token_id as u32, image: false }]);
    assert_eq!(stages.rows, pad);
}
