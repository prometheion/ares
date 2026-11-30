//! The fixed scenarios of the self-check, run against a model that is served.
//!
//! - **decode**: a chat request whose prompt holds a document of about the
//!   given size and asks for an essay; tokens per second after the first, with
//!   the model's drafters and without them (`"draft": false`). Each run of each
//!   size asks for an essay on a subject of its own: the n-gram drafter keeps
//!   every token the engine has read or written, so a reply asked for twice
//!   would be drafted from the first and timed as a replay.
//! - **prefill**: a completion of a document of the given size, kept out of
//!   the prompt cache; prompt tokens per second.
//! - **agent turn**: the second round of a conversation (#90): a system prompt
//!   that holds a document, a question and its answer, then a second question.
//!   The time to the first token of the second round from the prompt cache,
//!   and the same of a conversation the server has never seen.
//!
//! Every number is read from the `timings` of the server's replies, as a
//! client sees them. The text is made up (the `text` module) and cut to its size
//! in tokens with the server's own `/tokenize` and `/detokenize`.

use std::collections::HashMap;
use std::time::Instant;

use serde::Serialize;
use serde_json::{Value, json};

use super::client::Client;
use super::text;

/// What the decode requests ask for after their document, one subject for each
/// run of each size: no reply is asked for twice in one engine, whose n-gram
/// drafter would otherwise find it in its text whole. The run with drafts and the
/// run without of one size and number ask the same, so their tokens compare.
const ESSAYS: [&str; 6] = [
    "Write a long and detailed essay on how suspension bridges are designed, built and \
     maintained.",
    "Write a long and detailed essay on how lighthouses were built and kept running before \
     electricity.",
    "Write a long and detailed essay on how canals and their locks are planned, dug and kept \
     in repair.",
    "Write a long and detailed essay on how a city gathers, cleans and delivers its drinking \
     water.",
    "Write a long and detailed essay on how railway tunnels are surveyed, bored and lined.",
    "Write a long and detailed essay on how windmills were used to grind grain and drain \
     land.",
];
/// The first and second question of an agent turn.
const FIRST_QUESTION: &str = "Summarize the first section of the notes in two sentences.";
const SECOND_QUESTION: &str = "List three materials the notes mention, one on each line.";
/// The system prompt of an agent turn, before its document.
const SYSTEM: &str = "You are a careful assistant. The project notes below are your only source.";
/// Tokens of a decode prompt besides its document: the question and the chat
/// template's marks.
const DECODE_OVERHEAD: u32 = 48;

/// The scenarios of a mode.
#[derive(Debug, Clone, PartialEq)]
pub struct Plan {
    /// Cells of context at which decode is timed.
    pub decode: Vec<u32>,
    /// Prompt sizes whose prefill is timed.
    pub prefill: Vec<u32>,
    /// Sizes of the history of an agent turn.
    pub agent: Vec<u32>,
    /// Tokens a decode request writes.
    pub generate: u32,
    /// How often each scenario runs; one that holds more than
    /// [`Plan::LONG`] tokens runs once.
    pub runs: u32,
    /// The context the model is loaded with: room for the largest scenario.
    pub context: u32,
}

impl Plan {
    pub const LONG: u32 = 16384;

    pub fn quick() -> Self {
        Self {
            decode: vec![1024],
            prefill: vec![2048, 8192],
            agent: vec![4096],
            generate: 128,
            runs: 1,
            context: 16384,
        }
    }

    pub fn full() -> Self {
        Self {
            decode: vec![1024, 32768],
            prefill: vec![2048, 8192, 32768],
            agent: vec![4096, 16384],
            generate: 256,
            runs: 3,
            context: 40960,
        }
    }

    fn runs_of(&self, size: u32) -> u32 {
        if size > Self::LONG { 1 } else { self.runs }
    }

    /// The essay subject of each decode size: the index in [`ESSAYS`] of its first run.
    fn essays(&self) -> Vec<usize> {
        self.decode
            .iter()
            .scan(0usize, |next, &size| {
                let first = *next;
                *next += self.runs_of(size) as usize;
                Some(first)
            })
            .collect()
    }

    /// The most tokens of text one scenario takes.
    #[cfg(test)]
    fn largest(&self) -> u32 {
        self.decode.iter().chain(&self.prefill).chain(&self.agent).copied().max().unwrap_or(0)
    }
}

/// The numbers of one request, from its `timings` and `usage`.
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct Measure {
    /// Prompt tokens the engine computed.
    pub prompt_tokens: u64,
    /// Prompt tokens the prompt cache gave.
    pub cached_tokens: u64,
    /// From the request's start in the engine to its first token.
    pub prompt_ms: f64,
    pub prompt_per_second: Option<f64>,
    pub generated_tokens: u64,
    /// From the first token to the last.
    pub generated_ms: f64,
    /// Tokens per second after the first.
    pub tokens_per_second: Option<f64>,
    pub drafts_proposed: Option<u64>,
    pub drafts_accepted: Option<u64>,
    /// A hash of the reply's tokens: equal hashes, equal tokens.
    pub token_hash: Option<String>,
    /// The request as the client timed it, from sending to the whole answer.
    pub wall_ms: f64,
}

impl Measure {
    fn of(answer: &Value, wall_ms: f64) -> Result<Self, String> {
        let timings = answer.get("timings").ok_or_else(|| format!("no timings in {answer}"))?;
        let u = |key: &str| timings.get(key).and_then(Value::as_u64);
        let f = |key: &str| timings.get(key).and_then(Value::as_f64);
        Ok(Self {
            prompt_tokens: u("prompt_n").unwrap_or(0),
            cached_tokens: u("cache_n").unwrap_or(0),
            prompt_ms: f("prompt_ms").unwrap_or(0.0),
            prompt_per_second: f("prompt_per_second"),
            generated_tokens: u("predicted_n").unwrap_or(0),
            generated_ms: f("predicted_ms").unwrap_or(0.0),
            tokens_per_second: f("predicted_per_second"),
            drafts_proposed: u("draft_n"),
            drafts_accepted: u("draft_n_accepted"),
            token_hash: timings.get("token_hash").and_then(Value::as_str).map(str::to_owned),
            wall_ms,
        })
    }

    /// The cells of context the request ran at.
    pub fn cells(&self) -> u64 {
        self.prompt_tokens + self.cached_tokens
    }
}

/// One scenario and what its runs gave.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Scenario {
    /// `decode`, `prefill` or `agent-turn`.
    pub kind: &'static str,
    /// The size in tokens: the context of a decode, the prompt of a prefill,
    /// the history of an agent turn.
    pub size: u32,
    /// Decode only: with the model's drafters or without.
    pub drafts: Option<bool>,
    pub runs: Vec<Measure>,
    /// Agent turn only: the second round of conversations the server has not
    /// seen, as often as `runs`.
    pub cold: Vec<Measure>,
    /// Why it does not apply to this model, when it does not.
    pub skipped: Option<String>,
    /// Why it failed.
    pub error: Option<String>,
}

impl Scenario {
    fn new(kind: &'static str, size: u32, drafts: Option<bool>) -> Self {
        Self { kind, size, drafts, runs: Vec::new(), cold: Vec::new(), skipped: None, error: None }
    }

    /// The median of a number over the runs.
    pub fn median(&self, number: impl Fn(&Measure) -> Option<f64>) -> Option<f64> {
        median(self.runs.iter().filter_map(number).collect())
    }

    pub fn median_cold(&self, number: impl Fn(&Measure) -> Option<f64>) -> Option<f64> {
        median(self.cold.iter().filter_map(number).collect())
    }
}

pub(crate) fn median(mut values: Vec<f64>) -> Option<f64> {
    if values.is_empty() {
        return None;
    }
    values.sort_by(f64::total_cmp);
    let mid = values.len() / 2;
    Some(if values.len() % 2 == 1 { values[mid] } else { (values[mid - 1] + values[mid]) / 2.0 })
}

/// The documents of the scenarios, as token ids of the served model's
/// tokenizer, and their texts by length.
struct Texts<'a> {
    client: &'a Client,
    id: &'a str,
    tokens: HashMap<u64, Vec<u64>>,
    texts: HashMap<(u64, u32), String>,
}

impl<'a> Texts<'a> {
    fn new(client: &'a Client, id: &'a str) -> Self {
        Self { client, id, tokens: HashMap::new(), texts: HashMap::new() }
    }

    /// The first `size` tokens of the document of `seed`, as text.
    async fn text(&mut self, seed: u64, size: u32) -> Result<String, String> {
        if let Some(text) = self.texts.get(&(seed, size)) {
            return Ok(text.clone());
        }
        let mut chars = size as usize * 6;
        loop {
            let have = self.tokens.get(&seed).map_or(0, Vec::len);
            if have >= size as usize {
                break;
            }
            let document = text::document(seed, chars);
            let answer = self
                .client
                .post("/tokenize", &json!({ "model": self.id, "content": document }))
                .await
                .map_err(|e| e.to_string())?;
            let ids: Vec<u64> = answer
                .get("tokens")
                .and_then(Value::as_array)
                .map(|ids| ids.iter().filter_map(Value::as_u64).collect())
                .ok_or_else(|| format!("/tokenize gave no tokens: {answer}"))?;
            if ids.len() <= have {
                return Err("the document does not grow in tokens".into());
            }
            self.tokens.insert(seed, ids);
            chars *= 2;
        }
        let ids = &self.tokens[&seed][..size as usize];
        let answer = self
            .client
            .post("/detokenize", &json!({ "model": self.id, "tokens": ids }))
            .await
            .map_err(|e| e.to_string())?;
        let text = answer
            .get("content")
            .and_then(Value::as_str)
            .ok_or_else(|| format!("/detokenize gave no text: {answer}"))?
            .to_owned();
        self.texts.insert((seed, size), text.clone());
        Ok(text)
    }
}

/// Posts `body` and reads its numbers.
async fn measure(client: &Client, path: &str, body: &Value) -> Result<(Measure, Value), String> {
    let begun = Instant::now();
    let answer = client.post(path, body).await.map_err(|e| e.to_string())?;
    let wall_ms = begun.elapsed().as_secs_f64() * 1e3;
    Ok((Measure::of(&answer, wall_ms)?, answer))
}

fn chat(id: &str, messages: Value, max_tokens: u32) -> Value {
    json!({
        "model": id,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0,
        "chat_template_kwargs": { "enable_thinking": false },
    })
}

/// Runs the scenarios of `plan` on the model `id` behind `client`. `drafter`
/// says whether the model has a drafter to time decode with; `progress`
/// hears of every scenario as it begins.
pub(crate) async fn run(
    client: &Client,
    id: &str,
    plan: &Plan,
    drafter: bool,
    progress: &dyn Fn(&str),
) -> Vec<Scenario> {
    let mut texts = Texts::new(client, id);
    let mut scenarios = Vec::new();
    // A first request, so that nothing that happens once is timed.
    let warm = chat(id, json!([{ "role": "user", "content": "Say hello." }]), 8);
    if let Err(error) = client.post("/v1/chat/completions", &warm).await {
        let mut failed = Scenario::new("warm-up", 0, None);
        failed.error = Some(error.to_string());
        return vec![failed];
    }

    for (&size, first_essay) in plan.decode.iter().zip(plan.essays()) {
        for drafts in [true, false] {
            let mut scenario = Scenario::new("decode", size, Some(drafts));
            if drafts && !drafter {
                scenario.skipped = Some("the model has no drafter here".into());
                scenarios.push(scenario);
                continue;
            }
            progress(&format!(
                "decode at {size} cells, {} drafts",
                if drafts { "with" } else { "without" }
            ));
            let result: Result<(), String> = async {
                let document = texts.text(1, size.saturating_sub(DECODE_OVERHEAD)).await?;
                for run in 0..plan.runs_of(size) as usize {
                    let essay = ESSAYS[first_essay + run];
                    let content = format!("{document}\n\n{essay}");
                    let mut body =
                        chat(id, json!([{ "role": "user", "content": content }]), plan.generate);
                    body["draft"] = json!(drafts);
                    let (measure, _) = measure(client, "/v1/chat/completions", &body).await?;
                    scenario.runs.push(measure);
                }
                Ok(())
            }
            .await;
            scenario.error = result.err();
            scenarios.push(scenario);
        }
    }

    for &size in &plan.prefill {
        progress(&format!("prefill of {size} tokens"));
        let mut scenario = Scenario::new("prefill", size, None);
        let result: Result<(), String> = async {
            let document = texts.text(1, size).await?;
            let body = json!({
                "model": id,
                "prompt": document,
                "max_tokens": 1,
                "temperature": 0,
                "cache_prompt": false,
            });
            for _ in 0..plan.runs_of(size) {
                let (measure, _) = measure(client, "/v1/completions", &body).await?;
                scenario.runs.push(measure);
            }
            Ok(())
        }
        .await;
        scenario.error = result.err();
        scenarios.push(scenario);
    }

    for (index, &size) in plan.agent.iter().enumerate() {
        progress(&format!("agent turn after {size} tokens of history"));
        let mut scenario = Scenario::new("agent-turn", size, None);
        let result: Result<(), String> = async {
            for run in 0..plan.runs_of(size) {
                // A conversation of its own for every run: the second round
                // of one that was asked before would be in the cache whole.
                let seed = 100 + 10 * index as u64 + u64::from(run);
                let system = format!("{SYSTEM}\n\n{}", texts.text(seed, size).await?);
                let mut messages = json!([
                    { "role": "system", "content": system },
                    { "role": "user", "content": FIRST_QUESTION },
                ]);
                let first = client
                    .post("/v1/chat/completions", &chat(id, messages.clone(), 48))
                    .await
                    .map_err(|e| e.to_string())?;
                let answer = first
                    .pointer("/choices/0/message/content")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_owned();
                let list = messages.as_array_mut().expect("an array");
                list.push(json!({ "role": "assistant", "content": answer }));
                list.push(json!({ "role": "user", "content": SECOND_QUESTION }));
                let (warm, _) =
                    measure(client, "/v1/chat/completions", &chat(id, messages, 16)).await?;
                scenario.runs.push(warm);

                // The same second round of notes the server has not seen.
                let system = format!("{SYSTEM}\n\n{}", texts.text(seed + 1000, size).await?);
                let mut cold = chat(
                    id,
                    json!([
                        { "role": "system", "content": system },
                        { "role": "user", "content": FIRST_QUESTION },
                        { "role": "assistant", "content": answer },
                        { "role": "user", "content": SECOND_QUESTION },
                    ]),
                    16,
                );
                cold["cache_prompt"] = json!(false);
                let (cold, _) = measure(client, "/v1/chat/completions", &cold).await?;
                scenario.cold.push(cold);
            }
            Ok(())
        }
        .await;
        scenario.error = result.err();
        scenarios.push(scenario);
    }
    scenarios
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn timings_are_read_as_the_server_writes_them() {
        let answer = json!({ "timings": {
            "cache_n": 1000, "prompt_n": 24, "prompt_ms": 50.5, "prompt_per_token_ms": 2.1,
            "prompt_per_second": 475.2, "predicted_n": 128, "predicted_ms": 2540.0,
            "predicted_per_token_ms": 20.0, "predicted_per_second": 50.0,
            "draft_n": 90, "draft_n_accepted": 60, "token_hash": "00ff00ff00ff00ff"
        }});
        let measure = Measure::of(&answer, 2700.0).unwrap();
        assert_eq!(measure.cells(), 1024);
        assert_eq!(measure.tokens_per_second, Some(50.0));
        assert_eq!((measure.drafts_proposed, measure.drafts_accepted), (Some(90), Some(60)));
        assert_eq!(measure.token_hash.as_deref(), Some("00ff00ff00ff00ff"));
        assert!(Measure::of(&json!({}), 1.0).is_err());
    }

    #[test]
    fn medians_and_plans() {
        assert_eq!(median(vec![]), None);
        assert_eq!(median(vec![3.0, 1.0, 2.0]), Some(2.0));
        assert_eq!(median(vec![4.0, 1.0, 2.0, 3.0]), Some(2.5));
        let full = Plan::full();
        assert_eq!(full.runs_of(32768), 1);
        assert_eq!(full.runs_of(8192), 3);
        // The context holds the largest scenario and what a decode writes.
        for plan in [Plan::quick(), Plan::full()] {
            assert!(plan.context >= plan.largest() + plan.generate + DECODE_OVERHEAD);
        }
    }

    #[test]
    fn no_decode_request_asks_for_an_essay_another_asked_for() {
        // Full mode: three runs at 1k, one at 32k, each with a subject of its own.
        assert_eq!(Plan::full().essays(), vec![0, 3]);
        assert_eq!(Plan::quick().essays(), vec![0]);
        for plan in [Plan::quick(), Plan::full()] {
            let asked: usize = plan.decode.iter().map(|&s| plan.runs_of(s) as usize).sum();
            assert!(asked <= ESSAYS.len(), "{asked} essays asked for");
        }
        let distinct: std::collections::HashSet<&str> = ESSAYS.iter().copied().collect();
        assert_eq!(distinct.len(), ESSAYS.len());
        // Each fits the room a decode prompt leaves besides its document, at about four
        // characters a token.
        assert!(ESSAYS.iter().all(|e| e.len() / 4 + 16 <= DECODE_OVERHEAD as usize));
    }
}
