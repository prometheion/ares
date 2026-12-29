//! The whole `deepseek41` reference on the made-up model: a text run whole or
//! cut into windows of every size, a commit of a prefix of a window, two
//! sequences beside each other, and a text that ends inside a compression
//! group.

use std::path::PathBuf;

use ares_gguf::Gguf;
use ares_model::deepseek41::reference::pieces::{matmul, round4, round4p, round8};
use ares_model::deepseek41::reference::{
    EngramToken, LogitRows, Reference, Rounding, RowSelections, SequenceState, attention_block,
    engram_layer, feed_forward_half, final_mix, hc_mix, hc_write, norm,
};
use ares_model::deepseek41::synthetic::Synthetic;
use ares_model::deepseek41::{Config, Weights};

fn open(name: &str, seed: u64) -> Gguf {
    let path =
        PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("deepseek41-win-{name}.gguf"));
    std::fs::write(&path, Synthetic::tiny(seed).bytes()).expect("the test directory is writable");
    Gguf::open(&path).expect("the writer makes a valid file")
}

fn load(gguf: &Gguf) -> (Config, Weights<'_>) {
    let config = Config::from_gguf(gguf).expect("config");
    let weights = Weights::load(gguf, &config).expect("weights");
    (config, weights)
}

fn bits(x: &[f32]) -> Vec<u32> {
    x.iter().map(|v| v.to_bits()).collect()
}

fn tokens(n: usize, seed: usize) -> Vec<u32> {
    (0..n).map(|i| ((i * 29 + seed * 11 + 3) % 97) as u32).collect()
}

#[test]
fn a_text_cut_into_windows_has_the_same_logits_and_state() {
    let gguf = open("cuts", 3);
    let (config, weights) = load(&gguf);
    let reference = Reference::new(&config, &weights);
    for length in [7usize, 30, 110] {
        let tokens = tokens(length, length);
        let mut whole_state = SequenceState::new(&config);
        let whole = reference.forward(&mut whole_state, &tokens, LogitRows::All);
        assert_eq!(whole.logits.len(), length * config.n_vocab);
        assert!(whole.logits_of(0).is_some());
        let patterns: [&[usize]; 4] = [&[1], &[3], &[7], &[1, 2, 5, 3, 11, 1, 4]];
        for pattern in patterns {
            let mut state = SequenceState::new(&config);
            let mut all_logits = Vec::new();
            let mut row = 0;
            let mut at = 0;
            while at < tokens.len() {
                let take = pattern[at % pattern.len()].min(tokens.len() - at);
                let window = reference.forward(&mut state, &tokens[at..at + take], LogitRows::All);
                for i in 0..take {
                    let own = window.logits_of(i).expect("all rows have logits");
                    let want = whole.logits_of(row + i).expect("all rows have logits");
                    assert_eq!(
                        bits(own),
                        bits(want),
                        "length {length}, pattern {pattern:?}, row {}",
                        row + i
                    );
                    all_logits.extend_from_slice(own);
                }
                at += take;
                row += take;
            }
            assert_eq!(all_logits, whole.logits);
            assert_eq!(state, whole_state, "length {length}, pattern {pattern:?}");
            assert_eq!(state.position(), tokens.len());
        }
    }
}

#[test]
fn a_rejected_part_of_a_window_leaves_no_trace() {
    let gguf = open("reject", 4);
    let (config, weights) = load(&gguf);
    let reference = Reference::new(&config, &weights);
    let prompt = tokens(60, 5);
    let mut before = SequenceState::new(&config);
    reference.forward(&mut before, &prompt, LogitRows::None);
    let next = tokens(9, 6);
    let before_copy = before.clone();
    let window = reference.window(&before, &next, LogitRows::All);
    assert_eq!(before, before_copy, "the window changed its state");
    assert_eq!(before.position(), prompt.len());
    assert_eq!(window.start, before.position());

    let expected_window = {
        let mut s = before.clone();
        reference.forward(&mut s, &next, LogitRows::All)
    };
    for i in 0..next.len() {
        assert_eq!(bits(window.logits_of(i).unwrap()), bits(expected_window.logits_of(i).unwrap()));
    }
    for accepted in [0usize, 1, 2, 5, 9] {
        let mut state = before.clone();
        reference.commit(&mut state, &window, accepted);
        let mut expected = before.clone();
        if accepted > 0 {
            reference.forward(&mut expected, &next[..accepted], LogitRows::None);
        }
        assert_eq!(state, expected, "after committing {accepted} rows");
        assert_eq!(state.position(), prompt.len() + accepted);
        // The rejected tail can be run again without a trace.
        if accepted < next.len() {
            let mut again = state.clone();
            let rest = reference.forward(&mut again, &next[accepted..], LogitRows::None);
            let _ = rest;
            assert_eq!(again, expected_window_state(&reference, &before, &next));
        }
    }
}

fn expected_window_state(
    reference: &Reference<'_, '_>,
    before: &SequenceState,
    tokens: &[u32],
) -> SequenceState {
    let mut state = before.clone();
    reference.forward(&mut state, tokens, LogitRows::None);
    state
}

#[test]
fn two_sequences_beside_each_other_stay_independent() {
    let gguf = open("two", 7);
    let (config, weights) = load(&gguf);
    let reference = Reference::new(&config, &weights);
    let a = tokens(50, 1);
    let b = tokens(50, 2);
    let (mut alone_a, mut alone_b) = (SequenceState::new(&config), SequenceState::new(&config));
    let whole_a = reference.forward(&mut alone_a, &a, LogitRows::All);
    let whole_b = reference.forward(&mut alone_b, &b, LogitRows::All);
    let (mut state_a, mut state_b) = (SequenceState::new(&config), SequenceState::new(&config));
    let mut at = 0;
    while at < 50 {
        let take = (at % 5) + 1;
        let end = (at + take).min(50);
        let window_a = reference.forward(&mut state_a, &a[at..end], LogitRows::All);
        let window_b = reference.forward(&mut state_b, &b[at..end], LogitRows::All);
        for i in 0..end - at {
            assert_eq!(
                bits(window_a.logits_of(i).unwrap()),
                bits(whole_a.logits_of(at + i).unwrap())
            );
            assert_eq!(
                bits(window_b.logits_of(i).unwrap()),
                bits(whole_b.logits_of(at + i).unwrap())
            );
        }
        at = end;
    }
    assert_eq!(state_a, alone_a);
    assert_eq!(state_b, alone_b);
}

#[test]
fn the_layers_behind_the_last_source_only_need_the_last_rows() {
    let gguf = open("shortcut", 12);
    let (config, weights) = load(&gguf);
    let reference = Reference::new(&config, &weights);
    for length in [7usize, 30, 110] {
        let text = tokens(length, 13);
        let mut full_state = SequenceState::new(&config);
        let full = reference.forward(&mut full_state, &text, LogitRows::Last);
        let want = full.logits_of(length - 1).expect("the last row has logits");
        let mut state = SequenceState::new(&config);
        let got = reference.forward_shortcut(&mut state, &text);
        assert_eq!(bits(&got), bits(want), "length {length}");
        assert_eq!(state, full_state, "state of length {length}");
    }
}

#[test]
fn the_packed_cache_option_rounds_what_is_stored() {
    let gguf = open("packed", 10);
    let (config, weights) = load(&gguf);
    let plain = Reference::new(&config, &weights);
    let packed = Reference::new(&config, &weights).rounding(Rounding::Packed);
    let text = tokens(6, 11);
    let mut plain_state = SequenceState::new(&config);
    plain.forward(&mut plain_state, &text, LogitRows::None);
    let mut packed_state = SequenceState::new(&config);
    packed.forward(&mut packed_state, &text, LogitRows::None);

    let hd = config.attention.head_dim;
    let kd = config.attention.indexer.key_dim;

    // Layer 0 reads only the embedding, so its window latent is the same in
    // both runs and the packed one is its round8.
    let mut want = plain_state.window(0).to_vec();
    for row in want.chunks_mut(hd) {
        round8(row);
    }
    assert_eq!(packed_state.window(0), want, "layer 0 window latents");

    // The compressed cache of layer 2 with the same inputs: round4 for the
    // cells, round4p for the keys, round8 for the window.
    let n = config.n_embd;
    let mut plain_attn = SequenceState::new(&config);
    let mut packed_attn = SequenceState::new(&config);
    for pos in 0..text.len() {
        let m: Vec<f32> =
            (0..n).map(|i| (((pos * 13 + i * 7) % 31) as f32 - 15.0) * 0.04).collect();
        let mut sp = RowSelections::new(&config);
        let mut sk = RowSelections::new(&config).rounding(Rounding::Packed);
        attention_block(&config, &weights, 2, &mut plain_attn, pos, &m, &mut sp);
        attention_block(&config, &weights, 2, &mut packed_attn, pos, &m, &mut sk);
    }
    let mut want = plain_attn.compressed(2).to_vec();
    for cell in want.chunks_mut(hd) {
        round4(cell);
    }
    assert_eq!(packed_attn.compressed(2), want, "compressed cells");
    let mut want = plain_attn.index_keys(2).to_vec();
    for key in want.chunks_mut(kd) {
        round4p(key);
    }
    assert_eq!(packed_attn.index_keys(2), want, "index keys");
    let mut want = plain_attn.window(2).to_vec();
    for row in want.chunks_mut(hd) {
        round8(row);
    }
    assert_eq!(packed_attn.window(2), want, "layer 2 window latents");

    let more = tokens(12, 11);
    let plain_window = plain.forward(&mut SequenceState::new(&config), &more, LogitRows::All);
    let packed_window = packed.forward(&mut SequenceState::new(&config), &more, LogitRows::All);
    assert_ne!(plain_window.logits, packed_window.logits);
}

#[test]
fn the_as_trained_option_runs_with_windows_commit_and_shortcut() {
    let gguf = open("as-trained-whole", 14);
    let (config, weights) = load(&gguf);
    let trained = Reference::new(&config, &weights).rounding(Rounding::AsTrained);
    let text = tokens(30, 15);
    let mut whole_state = SequenceState::new(&config);
    let whole = trained.forward(&mut whole_state, &text, LogitRows::All);
    assert!(whole.logits.iter().all(|v| v.is_finite()));

    for pattern in [&[1usize][..], &[7, 3, 5][..]] {
        let mut state = SequenceState::new(&config);
        let mut row = 0;
        let mut at = 0;
        while at < text.len() {
            let take = pattern[at % pattern.len()].min(text.len() - at);
            let window = trained.forward(&mut state, &text[at..at + take], LogitRows::All);
            for i in 0..take {
                assert_eq!(
                    bits(window.logits_of(i).expect("all rows have logits")),
                    bits(whole.logits_of(row + i).expect("all rows have logits")),
                    "pattern {pattern:?} row {}",
                    row + i
                );
            }
            at += take;
            row += take;
        }
        assert_eq!(state, whole_state, "pattern {pattern:?}");
    }

    let last = whole.logits_of(text.len() - 1).expect("last row has logits");
    let mut short_state = SequenceState::new(&config);
    let got = trained.forward_shortcut(&mut short_state, &text);
    assert_eq!(bits(&got), bits(last));
    assert_eq!(short_state, whole_state);

    let plain = Reference::new(&config, &weights).forward(
        &mut SequenceState::new(&config),
        &text,
        LogitRows::All,
    );
    let packed = Reference::new(&config, &weights).rounding(Rounding::Packed).forward(
        &mut SequenceState::new(&config),
        &text,
        LogitRows::All,
    );
    assert_ne!(whole.logits, plain.logits, "as trained differs from plain");
    assert_ne!(whole.logits, packed.logits, "as trained rounds more than the packed cache");
}

/// The final norms and logits of `rows` written plainly from the reference's
/// public parts, with each row's image flag passed to Engram and the experts.
fn plain_rows(
    config: &Config,
    weights: &Weights<'_>,
    rows: &[EngramToken],
) -> (Vec<f32>, Vec<f32>) {
    let n = config.n_embd;
    let hc = config.hyper_connection.count;
    let mut state = SequenceState::new(config);
    let mut history: Vec<EngramToken> = Vec::new();
    let mut final_norm = Vec::new();
    let mut logits = Vec::new();
    for (pos, &row) in rows.iter().enumerate() {
        let mut emb = vec![0.0f32; n];
        weights.token_embd.decode_row(row.id as usize, &mut emb);
        let mut h = vec![0.0f32; hc * n];
        for stream in 0..hc {
            h[stream * n..(stream + 1) * n].copy_from_slice(&emb);
        }
        let mut pre = vec![0.0f32; hc];
        pre[0] = 1.0;
        let mut selections = RowSelections::new(config);
        let mut window = history.clone();
        window.push(row);
        for layer in 0..config.n_layer {
            let lw = &weights.layers[layer];
            if config.layers[layer].engram {
                h = engram_layer(config, weights, layer, pos, &window, &h, Rounding::Plain).output;
            }
            let residual = h.clone();
            let attn_mix = hc_mix(config, &lw.hc_attn, &h);
            let collapsed = final_mix(config, &h, &pre);
            let attn_in = norm(config, &collapsed, &lw.attn_norm);
            let attn =
                attention_block(config, weights, layer, &mut state, pos, &attn_in, &mut selections);
            let written = hc_write(config, &residual, &attn.output, &attn_mix.post, &attn_mix.comb);
            let ffn = feed_forward_half(
                config,
                weights,
                layer,
                &written,
                &attn_mix.pre,
                row.image,
                Rounding::Plain,
            );
            h = ffn.output;
            pre = ffn.mixes.pre;
        }
        let mixed = final_mix(config, &h, &pre);
        let normed = norm(config, &mixed, &weights.output_norm);
        final_norm.extend_from_slice(&normed);
        logits.extend(matmul(1, &weights.output, &normed, 1));
        if let Some(e) = &config.engram {
            history.push(row);
            let keep = e.ngram_size - 1;
            if history.len() > keep {
                let drop = history.len() - keep;
                history.drain(0..drop);
            }
        }
    }
    (final_norm, logits)
}

#[test]
fn an_image_row_cuts_the_hash_and_uses_the_vision_bias() {
    let gguf = open("image-rows", 16);
    let (config, weights) = load(&gguf);
    let reference = Reference::new(&config, &weights);
    let ids = tokens(7, 17);
    let image_at = 3usize;
    let rows: Vec<EngramToken> =
        ids.iter().enumerate().map(|(i, &id)| EngramToken { id, image: i == image_at }).collect();
    let mut state = SequenceState::new(&config);
    let window = reference.forward_rows(&mut state, &rows, LogitRows::All);
    assert_eq!(window.image_rows, (0..ids.len()).map(|i| i == image_at).collect::<Vec<_>>());
    let (want_final, want_logits) = plain_rows(&config, &weights, &rows);
    assert_eq!(bits(&window.final_norm), bits(&want_final));
    assert_eq!(bits(&window.logits), bits(&want_logits));

    let text_window = reference.forward(&mut SequenceState::new(&config), &ids, LogitRows::All);
    assert_ne!(bits(&window.logits), bits(&text_window.logits));
    assert_ne!(bits(&window.final_norm), bits(&text_window.final_norm));

    // A window marks its image rows and a commit replays them.
    let mut base = SequenceState::new(&config);
    reference.forward_rows(&mut base, &rows[..2], LogitRows::None);
    let before = base.clone();
    let preview = reference.window_rows(&base, &rows[2..], LogitRows::All);
    assert_eq!(base, before, "the window changed its state");
    let want_flags: Vec<bool> = (0..rows.len() - 2).map(|i| i + 2 == image_at).collect();
    assert_eq!(preview.image_rows, want_flags);
    let accepted = 2;
    let mut committed = base.clone();
    reference.commit(&mut committed, &preview, accepted);
    let mut expected = base.clone();
    reference.forward_rows(&mut expected, &rows[2..2 + accepted], LogitRows::None);
    assert_eq!(committed, expected);
    reference.forward_rows(&mut committed, &rows[2 + accepted..], LogitRows::None);
    assert_eq!(committed, state);
}

#[test]
fn a_text_that_ends_inside_a_group_keeps_its_open_group() {
    let gguf = open("group", 8);
    let (config, weights) = load(&gguf);
    let reference = Reference::new(&config, &weights);
    let text = tokens(8, 9);
    let hd = config.attention.head_dim;
    let n = config.n_embd;

    let mut state = SequenceState::new(&config);
    reference.forward(&mut state, &text[..7], LogitRows::All);
    // Layer 2 has ratio 2: the seventh token starts an open pair, with 3 groups done.
    assert_eq!(state.compressed(2).len() / hd, 3);
    assert_eq!(state.pending_inputs(2).len(), n);
    assert_eq!(state.compressed(5).len() / hd, 7);

    let mut whole = SequenceState::new(&config);
    let whole_window = reference.forward(&mut whole, &text, LogitRows::All);
    let last = reference.forward(&mut state, &text[7..], LogitRows::All);
    assert_eq!(state, whole);
    assert_eq!(state.pending_inputs(2).len(), 0);
    assert_eq!(state.compressed(2).len() / hd, 4);
    assert_eq!(bits(last.logits_of(0).unwrap()), bits(whole_window.logits_of(7).unwrap()));
}
