//! The whole `deepseek41` reference on the made-up model: a text run whole or
//! cut into windows of every size, a commit of a prefix of a window, two
//! sequences beside each other, and a text that ends inside a compression
//! group.

use std::path::PathBuf;

use ares_gguf::Gguf;
use ares_model::deepseek41::reference::{LogitRows, Reference, SequenceState};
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
        assert_eq!(whole.logits_of(0).map(bits), whole.logits_of(0).map(bits));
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
