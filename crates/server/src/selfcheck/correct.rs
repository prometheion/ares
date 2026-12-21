//! The correctness run: the small model on every device and placement this
//! machine has, held to the CPU reference.
//!
//! Each placement serves the synthetic qwen35 model and is asked for a greedy
//! continuation of a fixed
//! prompt with the probability of every token it picks (`n_probs`). The CPU
//! reference of `ares-model` then reads the prompt and that continuation
//! in one window, and every picked token is held to the reference's
//! distribution at its place:
//!
//! - it is the reference's most probable token, or one that lies at most
//!   [`NEAR_TIE`] nats below it (a near tie, which the device's arithmetic and
//!   the reference's may break either way);
//! - its log-probability differs from the reference's by at most
//!   [`LOGPROB_LIMIT`] nats.
//!
//! The device computes in lower precision than the reference (quantized
//! activations, K and V in 8 bits), so the two never agree to the last bit;
//! a broken kernel or driver gives tokens and probabilities that are far off,
//! and that is what the check is to catch, apart from a slow number.

use std::path::Path;

use serde::Serialize;
use serde_json::{Value, json};

use super::client::Client;

/// The prompt every placement continues.
pub const PROMPT: &str = "The first bridges were tree trunks laid across streams. Later, builders \
                          learned to set stones in arches, and the Romans built aqueducts that \
                          still stand. In the nineteenth century, iron and then steel";

/// The tokens each placement writes.
pub const TOKENS: usize = 24;

/// How far below the reference's most probable token a picked token may lie,
/// in nats, to count as a near tie.
pub const NEAR_TIE: f64 = 0.5;

/// How far the log-probability of a picked token may be from the
/// reference's, in nats.
pub const LOGPROB_LIMIT: f64 = 0.5;

/// What one placement replied.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Reply {
    pub prompt: Vec<u32>,
    pub tokens: Vec<u32>,
    pub logprobs: Vec<f64>,
}

/// How a reply compares with the reference.
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct Judged {
    /// Tokens compared.
    pub tokens: usize,
    /// Of them, the reference's most probable token.
    pub agree: usize,
    /// Of them, near ties.
    pub near_ties: usize,
    /// The farthest a picked token lay below the reference's best, in nats.
    pub worst_gap: f64,
    /// The largest difference of a picked token's log-probability from the
    /// reference's, in nats.
    pub worst_difference: f64,
    /// The first token that is beyond the limits, and why.
    pub failure: Option<String>,
}

/// Asks the model `id` behind `client` for the continuation of [`PROMPT`].
pub(crate) async fn ask(client: &Client, id: &str) -> Result<Reply, String> {
    let tokenized = client
        .post("/tokenize", &json!({ "model": id, "content": PROMPT }))
        .await
        .map_err(|e| e.to_string())?;
    let prompt: Vec<u32> = ids(tokenized.get("tokens"))
        .ok_or_else(|| format!("/tokenize gave no token ids: {tokenized}"))?;
    let body = json!({
        "model": id,
        "prompt": PROMPT,
        "max_tokens": TOKENS,
        "ignore_eos": true,
        "temperature": 0,
        "n_probs": 1,
        "cache_prompt": false,
    });
    let answer = client.post("/v1/completions", &body).await.map_err(|e| e.to_string())?;
    let read = answer.pointer("/usage/prompt_tokens").and_then(Value::as_u64);
    if read != Some(prompt.len() as u64) {
        return Err(format!(
            "the completion read {read:?} prompt tokens, /tokenize gave {}",
            prompt.len()
        ));
    }
    let content = answer
        .pointer("/choices/0/logprobs/content")
        .and_then(Value::as_array)
        .ok_or_else(|| format!("the completion has no probabilities: {answer}"))?;
    let mut tokens = Vec::new();
    let mut logprobs = Vec::new();
    for item in content {
        let id = item.get("id").and_then(Value::as_u64);
        let logprob = item.get("logprob").and_then(Value::as_f64);
        let (Some(id), Some(logprob)) = (id, logprob) else {
            return Err(format!("a token without its id or probability: {item}"));
        };
        tokens.push(id as u32);
        logprobs.push(logprob);
    }
    if tokens.len() != TOKENS {
        return Err(format!("the completion has {} tokens, {TOKENS} were asked for", tokens.len()));
    }
    Ok(Reply { prompt, tokens, logprobs })
}

fn ids(value: Option<&Value>) -> Option<Vec<u32>> {
    value?.as_array()?.iter().map(|v| v.as_u64().and_then(|v| u32::try_from(v).ok())).collect()
}

/// The reference's logits for every token of `reply`: the rows from the last
/// token of the prompt to the token before the reply's last, read in one
/// window from an empty sequence.
pub(crate) fn reference(model: &Path, reply: &Reply) -> Result<Vec<Vec<f32>>, String> {
    use ares_model::qwen35::{Config, LogitRows, Reference, SequenceState, Weights};
    let gguf = ares_gguf::Gguf::open(model).map_err(|e| e.to_string())?;
    let config = Config::from_gguf(&gguf).map_err(|e| e.to_string())?;
    let weights = Weights::load(&gguf, &config).map_err(|e| e.to_string())?;
    let reference = Reference::new(&config, &weights);
    let mut tokens = reply.prompt.clone();
    tokens.extend_from_slice(&reply.tokens[..reply.tokens.len() - 1]);
    let mut state = SequenceState::new(&config);
    let window =
        reference.forward(&mut state, &tokens, LogitRows::All).map_err(|e| e.to_string())?;
    (reply.prompt.len() - 1..tokens.len())
        .map(|row| {
            window
                .logits_of(row)
                .map(<[f32]>::to_vec)
                .ok_or_else(|| format!("no logits of row {row}"))
        })
        .collect()
}

/// The log-probability of every token of `logits`.
fn log_softmax(logits: &[f32]) -> Vec<f64> {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let sum: f64 = logits.iter().map(|&l| (f64::from(l) - max).exp()).sum();
    let log_sum = sum.ln() + max;
    logits.iter().map(|&l| f64::from(l) - log_sum).collect()
}

/// Holds `reply` to the reference's `rows` (one for each token of it).
pub(crate) fn judge(rows: &[Vec<f32>], reply: &Reply) -> Judged {
    let mut judged = Judged::default();
    for (at, ((row, &token), &logprob)) in
        rows.iter().zip(&reply.tokens).zip(&reply.logprobs).enumerate()
    {
        let want = log_softmax(row);
        let best = (0..want.len()).max_by(|&a, &b| want[a].total_cmp(&want[b])).unwrap_or(0);
        let gap = want[best] - want[token as usize];
        let difference = (logprob - want[token as usize]).abs();
        judged.tokens += 1;
        if best == token as usize {
            judged.agree += 1;
        } else if gap <= NEAR_TIE {
            judged.near_ties += 1;
        }
        judged.worst_gap = judged.worst_gap.max(gap);
        judged.worst_difference = judged.worst_difference.max(difference);
        if judged.failure.is_none() && (gap > NEAR_TIE || difference > LOGPROB_LIMIT) {
            judged.failure = Some(format!(
                "token {at} is {token}, at log-probability {logprob:.3}; the reference has it at \
                 {:.3}, and its most probable token {best} at {:.3}",
                want[token as usize], want[best],
            ));
        }
    }
    judged
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reply(tokens: Vec<u32>, logprobs: Vec<f64>) -> Reply {
        Reply { prompt: vec![1, 2], tokens, logprobs }
    }

    #[test]
    fn a_reply_that_matches_the_reference_passes() {
        let rows = vec![vec![0.0, 3.0, 1.0], vec![2.0, 0.0, 2.1]];
        let want: Vec<Vec<f64>> = rows.iter().map(|r| log_softmax(r)).collect();
        let judged = judge(&rows, &reply(vec![1, 2], vec![want[0][1] + 0.01, want[1][2] - 0.02]));
        assert_eq!((judged.tokens, judged.agree, judged.near_ties), (2, 2, 0));
        assert!(judged.failure.is_none());
        assert!((judged.worst_difference - 0.02).abs() < 1e-9);
    }

    #[test]
    fn a_near_tie_passes_and_a_wrong_token_fails() {
        let rows = vec![vec![2.0, 0.0, 2.1]];
        let want = log_softmax(&rows[0]);
        // Token 0 lies 0.1 below the best: a near tie.
        let tie = judge(&rows, &reply(vec![0], vec![want[0]]));
        assert_eq!((tie.agree, tie.near_ties), (0, 1));
        assert!(tie.failure.is_none());
        // Token 1 lies 2.1 below.
        let wrong = judge(&rows, &reply(vec![1], vec![want[1]]));
        assert!(wrong.failure.unwrap().starts_with("token 0 is 1"));
    }

    #[test]
    fn a_wrong_probability_fails() {
        let rows = vec![vec![0.0, 3.0, 1.0]];
        let want = log_softmax(&rows[0]);
        let judged = judge(&rows, &reply(vec![1], vec![want[1] - 1.0]));
        assert_eq!(judged.agree, 1);
        assert!(judged.failure.is_some());
    }

    fn greedy(path: &Path, prompt: &[u32], n: usize) -> Reply {
        use ares_model::qwen35::{Config, LogitRows, Reference, SequenceState, Weights};
        let gguf = ares_gguf::Gguf::open(path).unwrap();
        let config = Config::from_gguf(&gguf).unwrap();
        let weights = Weights::load(&gguf, &config).unwrap();
        let reference = Reference::new(&config, &weights);
        let mut state = SequenceState::new(&config);
        let mut window = reference.forward(&mut state, prompt, LogitRows::Last).unwrap();
        let mut row = prompt.len() - 1;
        let mut tokens = Vec::new();
        let mut logprobs = Vec::new();
        for _ in 0..n {
            let want = log_softmax(window.logits_of(row).unwrap());
            let best = (0..want.len()).max_by(|&a, &b| want[a].total_cmp(&want[b])).unwrap();
            tokens.push(best as u32);
            logprobs.push(want[best]);
            window = reference.forward(&mut state, &[best as u32], LogitRows::Last).unwrap();
            row = 0;
        }
        Reply { prompt: prompt.to_vec(), tokens, logprobs }
    }

    fn rows_for(path: &Path, prompt: &[u32], tokens: &[u32]) -> Vec<Vec<f32>> {
        use ares_model::qwen35::{Config, LogitRows, Reference, SequenceState, Weights};
        let gguf = ares_gguf::Gguf::open(path).unwrap();
        let config = Config::from_gguf(&gguf).unwrap();
        let weights = Weights::load(&gguf, &config).unwrap();
        let reference = Reference::new(&config, &weights);
        let mut all = prompt.to_vec();
        all.extend_from_slice(&tokens[..tokens.len() - 1]);
        let mut state = SequenceState::new(&config);
        let window = reference.forward(&mut state, &all, LogitRows::All).unwrap();
        (prompt.len() - 1..all.len()).map(|row| window.logits_of(row).unwrap().to_vec()).collect()
    }

    /// The self-check's judge catches a model whose blocks do nothing, and one
    /// that computes from another prompt. As `reference` does in the real
    /// check, each faulty reply is held to the good model's rows read along
    /// that reply's own tokens, so a faulty model is judged in the contexts it
    /// wrote and not in the good model's.
    #[test]
    fn a_faulty_model_fails_the_correctness_judge() {
        use ares_model::qwen35::synthetic::{Shape, Synthetic};
        use ares_testing::temp::TempDir;
        let dir = TempDir::new("selfcheck-faults");
        let good = Synthetic::new(Shape::served());
        let good_path = dir.file("good.gguf", &good.bytes());
        let gguf = ares_gguf::Gguf::open(&good_path).unwrap();
        let tokenizer = ares_tokenizer::Tokenizer::from_gguf(&gguf).unwrap();
        let prompt = tokenizer.encode(PROMPT, ares_tokenizer::EncodeOptions::default());
        let judged_in_own_context = |reply: &Reply| {
            let rows = rows_for(&good_path, &prompt, &reply.tokens);
            judge(&rows, reply)
        };
        let reply = greedy(&good_path, &prompt, TOKENS);
        let judged = judged_in_own_context(&reply);
        assert!(judged.failure.is_none(), "the good model passes: {judged:?}");

        type Fault = (&'static str, fn(&str) -> bool);
        let faults: [Fault; 6] = [
            ("attention output zeroed", |name| name.ends_with("attn_output.weight")),
            ("attention keys zeroed", |name| name.ends_with("attn_k.weight")),
            ("attention values zeroed", |name| name.ends_with("attn_v.weight")),
            ("recurrent output zeroed", |name| name.ends_with("ssm_out.weight")),
            ("feed-forward output zeroed", |name| name.ends_with("ffn_down.weight")),
            ("every block output zeroed", |name| {
                name.ends_with("attn_output.weight")
                    || name.ends_with("ssm_out.weight")
                    || name.ends_with("ffn_down.weight")
            }),
        ];
        for (what, pick) in faults {
            let mut faulty = good.clone();
            for tensor in &mut faulty.tensors {
                if pick(&tensor.name) {
                    tensor.set_values(vec![0.0; tensor.values.len()]);
                }
            }
            let path = dir.file(&format!("{}.gguf", what.replace(' ', "-")), &faulty.bytes());
            let reply = greedy(&path, &prompt, TOKENS);
            let judged = judged_in_own_context(&reply);
            eprintln!("{what}: {judged:?}");
            assert!(judged.failure.is_some(), "{what}: the judge passed {judged:?}");
        }
        let reversed: Vec<u32> = prompt.iter().rev().copied().collect();
        let reply = greedy(&good_path, &reversed, TOKENS);
        let judged = judged_in_own_context(&reply);
        assert!(judged.failure.is_some(), "a prompt reversed: the judge passed {judged:?}");
    }

    #[test]
    fn log_softmax_sums_to_one() {
        let lp = log_softmax(&[1.0, 2.0, 3.0, -50.0]);
        let total: f64 = lp.iter().map(|l| l.exp()).sum();
        assert!((total - 1.0).abs() < 1e-12);
    }
}
