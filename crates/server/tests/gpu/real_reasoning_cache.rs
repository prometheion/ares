//! A conversation whose client sends the reasoning of every reply back
//! continues from the prefix cache with nothing computed again, through the
//! server, with the synthetic small `qwen35` model on a GPU.
//!
//! The server runs in this process, over the real engine, so that the test can
//! read the engine's report of each request (`Snapshot::requests`) as well as
//! `/metrics`. Requests go through the router without a socket.
//!
//! The chat template of the synthetic model writes the thinking of a turn into the prompt
//! only after the last user message, so a conversation with it cannot continue
//! from its own replies; that of the real Qwen3.8 keeps it (the server starts with
//! `preserve_reasoning` on). The tests with a template of their own serve the model with one
//! that has the structure of the Qwen3.8 templates: the text of the template of
//! Qwen3.8-27B if `ARES_TEST_QWEN38_27B` names that model file (the template is
//! read from the file, not copied), a short one written for this test if not.
//! A test with the model's own template shows what that costs, or that it costs nothing.
//!
//! Needs `ARES_TEST_CUDA=1`; the model is the synthetic `qwen35` file with a
//! byte-level vocabulary. `ARES_TEST_DEVICE` names the device (default 0).
//! Lines that start with `RES` are measurements.
//!
//! ```sh
//! ARES_TEST_CUDA=1 cargo test --release -p ares-server --test gpu real_reasoning_cache -- --test-threads=1
//! ```

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use ares_api::{ChatFormat, EngineError, Json, ModelCard, Prompt, Role};
use ares_cuda::{Device, Wait};
use ares_gguf::Gguf;
use ares_model::chat;
use ares_model::dense::{Dense, Options, Spread};
use ares_runtime::{
    ContextSpec, DeviceContext, DeviceModel, GpuConfig, GpuExecutor, LinkSpec, Model, ModelError,
    PrefixCache, RecordView, RequestReport, Runtime, RuntimeConfig, Split,
};
use ares_sampler::SampleParams;
use ares_state::PageLayout;
use ares_tokenizer::{ChatOptions, ChatTemplate, EncodeOptions, Message, Tokenizer};
use axum::Router;
use serde_json::{Value, json};

const PAGE: u32 = 128;

/// What the cache holds of a prompt that repeats the first `parts` tokens of a stored sequence
/// of `sequence` tokens (the last of them generated and never computed), and the rows replayed:
/// the whole pages before the parting; and, where the parting lies in the sequence's last page
/// (a short reply), the cells of that tail page the prompt repeats too, whose state is replayed
/// from the checkpoint at the page's start. A reply of several pages leaves the parting in a
/// whole page, which is no match.
fn held(parts: u64, sequence: u64) -> (u64, u64) {
    let page = u64::from(PAGE);
    let tail = (sequence - 1) / page * page;
    let cached = if parts >= tail { parts.min(sequence - 1) } else { parts / page * page };
    (cached, cached - cached / page * page)
}

/// The structure of the templates of the Qwen3.8 models, shortened: the thinking
/// of an assistant turn between think tags, trimmed, kept for earlier turns
/// unless `preserve_thinking` is off, an end of the prompt that opens the block
/// or closes an empty one. Like theirs it begins every prompt with a system turn
/// of its own instructions, before what the client's system message says: more
/// than a page of the byte-level model, which every conversation shares.
const QWEN_LIKE: &str = r#"
{%- set instructions = 'Think the task through before the answer: check what you take for granted, look at other answers that are possible, and prefer a correct and clear answer to a quick one.' %}
{%- if messages[0].role == "system" %}
    {{- '<|im_start|>system\n' + instructions + '\n\n' + messages[0].content + '<|im_end|>\n' }}
{%- else %}
    {{- '<|im_start|>system\n' + instructions + '<|im_end|>\n' }}
{%- endif %}
{%- set ns = namespace(last_query_index=0) %}
{%- for message in messages %}
    {%- if message.role == "user" %}{%- set ns.last_query_index = loop.index0 %}{%- endif %}
{%- endfor %}
{%- for message in messages %}
    {%- set content = message.content|trim %}
    {%- if message.role == "user" %}
        {{- '<|im_start|>' + message.role + '\n' + content + '<|im_end|>\n' }}
    {%- elif message.role == "assistant" %}
        {%- set reasoning = (message.reasoning_content if message.reasoning_content is string else '')|trim %}
        {%- if preserve_thinking is undefined or preserve_thinking is true or loop.index0 > ns.last_query_index %}
            {{- '<|im_start|>assistant\n<think>\n' + reasoning + '\n</think>\n\n' + content }}
        {%- else %}
            {{- '<|im_start|>assistant\n' + content }}
        {%- endif %}
        {{- '<|im_end|>\n' }}
    {%- endif %}
{%- endfor %}
{%- if add_generation_prompt %}
    {{- '<|im_start|>assistant\n' }}
    {%- if enable_thinking is defined and enable_thinking is false %}
        {{- '<think>\n\n</think>\n\n' }}
    {%- else %}
        {{- '<think>\n' }}
    {%- endif %}
{%- endif %}
"#;

/// The template to serve the model with: read from the 27B's file if there is
/// one, the shortened one otherwise.
fn preserving_template() -> (String, &'static str) {
    if let Some(path) = std::env::var_os("ARES_TEST_QWEN38_27B") {
        let gguf = Gguf::open(path).unwrap();
        let source = gguf.str("tokenizer.chat_template").expect("a template").to_owned();
        return (source, "the template of Qwen3.8-27B");
    }
    (QWEN_LIKE.to_owned(), "a template with the structure of Qwen3.8's")
}

/// What the engine was given and what it generated, in order: every prompt of a
/// chat and every token after it, so that a test can say where a prompt parts
/// from the sequence that came before it.
#[derive(Default)]
struct Trace(Mutex<Vec<Traced>>);

enum Traced {
    Prompt(Vec<u32>),
    Token(u32),
}

impl Trace {
    /// The sequence of the request `turn` (its prompt and the tokens after it),
    /// the prompt of the request after it, and the length of that request's
    /// prompt.
    fn compared(&self, turn: usize) -> (Vec<u32>, Vec<u32>, usize) {
        let events = self.0.lock().unwrap();
        let (mut prompts, mut generated): (Vec<&Vec<u32>>, Vec<Vec<u32>>) =
            (Vec::new(), Vec::new());
        for event in events.iter() {
            match event {
                Traced::Prompt(prompt) => {
                    prompts.push(prompt);
                    generated.push(Vec::new());
                }
                // A token before the first prompt belongs to no request.
                Traced::Token(token) => {
                    if let Some(tokens) = generated.last_mut() {
                        tokens.push(*token);
                    }
                }
            }
        }
        let mut sequence = prompts[turn].clone();
        sequence.extend(&generated[turn]);
        (sequence, prompts[turn + 1].clone(), prompts[turn].len())
    }

    /// How many tokens of the sequence of request `turn` the prompt after it
    /// repeats, and how long that sequence is.
    fn kept(&self, turn: usize) -> (usize, usize) {
        let (sequence, next, _) = self.compared(turn);
        let kept = sequence.iter().zip(&next).take_while(|(a, b)| a == b).count();
        (kept, sequence.len())
    }

    /// Where the prompt that follows the request `turn` (counting from 0) parts
    /// from the prompt and the tokens of that request.
    fn parting(&self, turn: usize, tokenizer: &Tokenizer) -> String {
        let (sequence, next, prompt_len) = self.compared(turn);
        let kept = sequence.iter().zip(&next).take_while(|(a, b)| a == b).count();
        let words = |ids: &[u32]| {
            let ids = &ids[kept.saturating_sub(4)..ids.len().min(kept + 4)];
            ids.iter()
                .map(|id| {
                    format!(
                        "{id}={:?}",
                        String::from_utf8_lossy(tokenizer.piece(*id, true).unwrap())
                    )
                })
                .collect::<Vec<_>>()
        };
        format!(
            "the prompt after request {} repeats {kept} of the {} tokens before it ({} of them \
             the prompt); there the sequence goes on {:?} and the prompt {:?}",
            turn + 1,
            sequence.len(),
            prompt_len,
            words(&sequence),
            words(&next)
        )
    }
}

#[test]
fn the_parting_message_ignores_tokens_before_the_first_prompt_and_counts_requests() {
    let file = ares_testing::synthetic::qwen35_file(
        ares_model::qwen35::synthetic::Shape::served_printable(),
    );
    let tokenizer = Tokenizer::from_gguf(&Gguf::open(&file).unwrap()).unwrap();
    let trace = Trace::default();
    {
        let mut events = trace.0.lock().unwrap();
        // Tokens before any prompt.
        events.push(Traced::Token(250));
        events.push(Traced::Token(251));
        // A warm-up request asked before the conversation: prompt and reply.
        events.push(Traced::Prompt(vec![1, 2]));
        events.push(Traced::Token(3));
        events.push(Traced::Token(4));
        // Turn 1: its prompt repeats the warm-up's sequence, and its reply parts at 12.
        events.push(Traced::Prompt(vec![1, 2, 3, 4, 5]));
        for token in [10, 11, 12] {
            events.push(Traced::Token(token));
        }
        // Turn 2: repeats turn 1's prompt and two tokens of its reply, then parts.
        events.push(Traced::Prompt(vec![1, 2, 3, 4, 5, 10, 11, 99]));
        for token in [20, 21] {
            events.push(Traced::Token(token));
        }
        // Turn 3: repeats the whole sequence of turn 2.
        events.push(Traced::Prompt(vec![1, 2, 3, 4, 5, 10, 11, 99, 20, 21, 30]));
    }
    let warm = trace.parting(0, &tokenizer);
    assert!(
        warm.contains(
            "the prompt after request 1 repeats 4 of the 4 tokens before it \
                       (2 of them the prompt)"
        ),
        "{warm}"
    );
    let parts = trace.parting(1, &tokenizer);
    assert!(
        parts.contains(
            "the prompt after request 2 repeats 7 of the 8 tokens before it \
                        (5 of them the prompt)"
        ),
        "{parts}"
    );
    assert!(parts.contains("12=") && parts.contains("99="), "{parts}");
    let whole = trace.parting(2, &tokenizer);
    assert!(
        whole.contains(
            "the prompt after request 3 repeats 10 of the 10 tokens before it \
                        (8 of them the prompt)"
        ),
        "{whole}"
    );
}

/// The model with another chat template: everything is the model's own but the
/// prompt of a conversation and what the template declares.
struct Templated {
    trace: Arc<Trace>,
    inner: Arc<Dense>,
    tokenizer: Tokenizer,
    template: ChatTemplate,
    /// What the server was started with: the thinking of earlier turns stays.
    chat: ChatOptions,
    /// What the template declares.
    format: ChatFormat,
}

impl Model for Templated {
    fn card(&self) -> ModelCard {
        self.inner.card()
    }
    fn vocab(&self) -> u32 {
        self.inner.vocab()
    }
    fn ends(&self, token: u32) -> bool {
        self.inner.ends(token)
    }
    fn encode(&self, prompt: &Prompt) -> Result<Vec<u32>, EngineError> {
        let Prompt::Chat { messages, variables, .. } = prompt else {
            return self.inner.encode(prompt);
        };
        let messages: Vec<Message> = messages
            .iter()
            .map(|m| {
                let role = match m.role {
                    Role::System => "system",
                    Role::User => "user",
                    Role::Assistant => "assistant",
                    Role::Tool => "tool",
                };
                let mut message = Message::new(role, m.content.clone());
                message.reasoning_content = m.reasoning_content.clone().unwrap_or_default();
                message
            })
            .collect();
        let options = chat::with_variables(&self.chat, variables);
        let text = self
            .template
            .render(&messages, &[], &options)
            .map_err(|e| EngineError::InvalidRequest(format!("chat template: {e}")))?;
        let tokens =
            self.tokenizer.encode(&text, EncodeOptions { add_special: true, parse_special: true });
        self.trace.0.lock().unwrap().push(Traced::Prompt(tokens.clone()));
        Ok(tokens)
    }
    fn chat_format(&self) -> Option<ChatFormat> {
        Some(self.format.clone())
    }
    fn piece(&self, token: u32, text: &mut Vec<u8>) {
        self.inner.piece(token, text);
    }
    fn context(&self) -> ContextSpec {
        self.inner.context()
    }
    fn split(&self) -> Split {
        self.inner.split()
    }
    fn devices(&self) -> usize {
        self.inner.devices()
    }
    fn links(&self) -> LinkSpec {
        self.inner.links()
    }
    fn max_rows(&self) -> u32 {
        self.inner.max_rows()
    }
    fn logit_rows(&self) -> u32 {
        self.inner.logit_rows()
    }
    fn draft_rows(&self) -> u32 {
        self.inner.draft_rows()
    }
    fn sampling(&self) -> SampleParams {
        self.inner.sampling()
    }
    fn attention_span(&self) -> u32 {
        self.inner.attention_span()
    }
    fn attention_tree_rows(&self) -> Option<u32> {
        self.inner.attention_tree_rows()
    }

    fn drafters(&self) -> Vec<ares_runtime::Drafter> {
        self.inner.drafters()
    }
    fn drafters_paused(&self) -> bool {
        self.inner.drafters_paused()
    }
    fn prefix_cache(&self) -> Option<PrefixCache> {
        self.inner.prefix_cache()
    }
    fn page_entry(&self, page: u32) -> u32 {
        self.inner.page_entry(page)
    }
    fn page_layout(&self, cells_per_page: u32) -> PageLayout {
        self.inner.page_layout(cells_per_page)
    }
    fn make_room(&self, live: &[bool]) -> Result<u64, ModelError> {
        self.inner.make_room(live)
    }

    fn before_step(&self, record: &RecordView<'_>) -> Result<(), ModelError> {
        self.inner.before_step(record)
    }

    fn prompt_ahead(&self, slot: u32, position: u64, tokens: &[u32]) {
        self.inner.prompt_ahead(slot, position, tokens)
    }

    fn prompt_waits(&self, slot: u32, position: u64, before: &[u32], tokens: &[u32]) {
        self.inner.prompt_waits(slot, position, before, tokens)
    }

    fn prompt_left(&self, slot: u32) {
        self.inner.prompt_left(slot)
    }

    fn draft_ahead(&self, nodes: &[(u32, u32, f32)]) {
        self.inner.draft_ahead(nodes);
    }
    fn measuring(&self, on: bool) {
        self.inner.measuring(on);
    }
    fn idle(&self) {
        self.inner.idle();
    }
    fn follow_is_due(&self) -> bool {
        self.inner.follow_is_due()
    }
    fn open(&self, cx: DeviceContext<'_>) -> Result<Box<dyn DeviceModel>, ModelError> {
        self.inner.open(cx)
    }
}

/// The server over the engine on the synthetic small model.
struct Server {
    runtime: Arc<Runtime>,
    app: Router,
    /// What the engine saw, when the model was served with a template of its own.
    trace: Arc<Trace>,
    path: PathBuf,
    /// How many requests the engine has reported.
    reported: usize,
    /// The token the template writes at the end of a turn.
    end_token: u32,
}

/// What a request came to.
#[derive(Debug)]
struct Answer {
    content: String,
    reasoning: String,
    finish: String,
    usage: Value,
    report: RequestReport,
}

impl Answer {
    fn prompt(&self) -> u64 {
        self.usage["prompt_tokens"].as_u64().unwrap()
    }

    fn completion(&self) -> u64 {
        self.usage["completion_tokens"].as_u64().unwrap()
    }

    fn cached(&self) -> u64 {
        self.usage["prompt_tokens_details"]["cached_tokens"].as_u64().unwrap()
    }
}

impl Server {
    /// Starts the engine on the small model. `template` is the chat template
    /// to serve it with, or `None` for the model's own.
    async fn start(path: &Path, template: Option<&str>) -> Self {
        let options = Options {
            max_rows: 128,
            logit_rows: 16,
            window_rows: 4,
            pipeline_rows: 32,
            ..Options::default()
        };
        // What the server starts with: the thinking of earlier turns stays.
        let chat = ChatOptions {
            variables: vec![("preserve_reasoning".to_owned(), Json::Bool(true))],
            ..ChatOptions::default()
        };
        let gguf = Gguf::open(path).unwrap();
        let tokenizer = Tokenizer::from_gguf(&gguf).unwrap();
        let end_token =
            tokenizer.special_token_id("<|im_end|>").expect("the template's end of a turn");
        let qwen = Arc::new(
            Dense::new(gguf, tokenizer, "q", &Spread::Single, options, 8192)
                .unwrap()
                .with_chat_options(chat.clone()),
        );
        let checkpoint = qwen.prefix_cache().expect("qwen35 takes part").bytes();
        let config = RuntimeConfig {
            pages: 64,
            cells_per_page: PAGE,
            max_slots: 2,
            window_rows: 4,
            checkpoint_prompt_interval: PAGE,
            checkpoint_generation_interval: PAGE,
            // Room for the checkpoints of both conversations of a test: with 16 places the
            // second evicts the first page's, and a prompt that shares it replays it.
            cache_ram: 32 * checkpoint,
            ..RuntimeConfig::default()
        };
        let trace = Arc::new(Trace::default());
        let model: Arc<dyn Model> = match template {
            None => qwen,
            Some(source) => {
                let template = ChatTemplate::new(source, "", "").unwrap();
                let thinking =
                    template.thinking_format().map(|format| chat::thinking_format(format, &chat));
                let system_first = template.system_first();
                Arc::new(Templated {
                    trace: trace.clone(),
                    tokenizer: Tokenizer::from_gguf(&Gguf::open(path).unwrap()).unwrap(),
                    template,
                    inner: qwen,
                    chat,
                    format: ChatFormat { thinking, tools: None, system_first },
                })
            }
        };
        let gpu = GpuConfig::new(&config, &*model);
        let device = Device::open(crate::common::test_device(), Wait::Block).unwrap();
        let executor = GpuExecutor::start(model.clone(), vec![device], gpu).unwrap();
        let runtime = Arc::new(Runtime::start(model, Box::new(executor), config).unwrap());
        let app = crate::gpu::router(runtime.clone()).await;
        let reported = runtime.snapshot().expect("the engine runs").requests.len();
        Self { runtime, app, trace, path: path.to_path_buf(), reported, end_token }
    }

    async fn post(&self, body: &Value) -> (u16, String) {
        crate::gpu::ask(&self.app, "/v1/chat/completions", body).await
    }

    /// Where the prompt after the request `turn` parts from what came before it.
    fn parting(&self, turn: usize) -> String {
        let tokenizer = Tokenizer::from_gguf(&Gguf::open(&self.path).unwrap()).unwrap();
        self.trace.parting(turn, &tokenizer)
    }

    /// How many tokens of the sequence of request `turn` the prompt after it
    /// repeats, and how long that sequence is.
    fn kept(&self, turn: usize) -> (usize, usize) {
        self.trace.kept(turn)
    }

    /// One metric of `/metrics`.
    async fn metric(&self, name: &str) -> u64 {
        crate::common::body_text(crate::common::get(&self.app, "/metrics").await)
            .await
            .lines()
            .find_map(|line| line.strip_prefix(&format!("ares_{name} ")))
            .unwrap_or_else(|| panic!("no metric {name}"))
            .parse()
            .unwrap()
    }

    /// Asks `messages`, plain or streamed, and returns the answer with the
    /// engine's report of the request.
    async fn ask(&mut self, messages: &[Value], stream: bool, limit: u32) -> Answer {
        let mut body = json!({
            "model": "q", "messages": messages, "max_tokens": limit, "temperature": 0,
            "logprobs": true, "top_logprobs": 0,
        });
        if stream {
            body["stream"] = json!(true);
            body["stream_options"] = json!({"include_usage": true});
        }
        let (status, text) = self.post(&body).await;
        assert_eq!(status, 200, "{text}");
        let ids = |logprobs: &Value| -> Vec<u32> {
            logprobs["content"]
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(|token| token["id"].as_u64().map(|id| id as u32))
                .collect()
        };
        let (content, reasoning, finish, usage, tokens) = if stream {
            let chunks: Vec<Value> = text
                .lines()
                .filter_map(|line| line.strip_prefix("data: "))
                .filter(|data| *data != "[DONE]")
                .map(|data| serde_json::from_str(data).unwrap())
                .collect();
            let delta = |field: &str| -> String {
                chunks
                    .iter()
                    .filter_map(|chunk| chunk["choices"].get(0)?["delta"][field].as_str())
                    .collect()
            };
            let finish = chunks
                .iter()
                .find_map(|chunk| chunk["choices"].get(0)?["finish_reason"].as_str())
                .unwrap()
                .to_owned();
            let usage = chunks.last().unwrap()["usage"].clone();
            let tokens = chunks
                .iter()
                .filter_map(|chunk| chunk["choices"].get(0))
                .flat_map(|choice| ids(&choice["logprobs"]))
                .collect();
            (delta("content"), delta("reasoning_content"), finish, usage, tokens)
        } else {
            let body: Value = serde_json::from_str(&text).unwrap();
            let choice = &body["choices"][0];
            (
                choice["message"]["content"].as_str().unwrap().to_owned(),
                choice["message"]["reasoning_content"].as_str().unwrap_or_default().to_owned(),
                choice["finish_reason"].as_str().unwrap().to_owned(),
                body["usage"].clone(),
                ids(&choice["logprobs"]),
            )
        };
        // The engine reports a request when it has ended it.
        let begun = Instant::now();
        let report = loop {
            let reports = self.runtime.snapshot().expect("the engine runs").requests;
            if reports.len() > self.reported {
                self.reported = reports.len();
                break *reports.last().unwrap();
            }
            assert!(begun.elapsed() < Duration::from_secs(20), "the engine never reported");
            tokio::time::sleep(Duration::from_millis(10)).await;
        };
        {
            let mut events = self.trace.0.lock().unwrap();
            events.extend(tokens.iter().copied().map(Traced::Token));
            // The token that ends a generation is not among the logprobs.
            if finish == "stop" {
                events.push(Traced::Token(self.end_token));
            }
        }
        Answer { content, reasoning, finish, usage, report }
    }
}

fn user(text: &str) -> Value {
    json!({"role": "user", "content": text})
}

/// The reply as the client sends it back: the reasoning too, or the content only.
fn sent_back(answer: &Answer, with_reasoning: bool) -> Value {
    let mut message = json!({"role": "assistant", "content": answer.content});
    if with_reasoning {
        message["reasoning_content"] = json!(answer.reasoning);
    }
    message
}

/// A system message of about 300 tokens, so that the history is several pages
/// of the pool (128 cells each) before the first reply.
fn system() -> String {
    let rules: Vec<String> = (1..=14)
        .map(|n| {
            format!(
                "Rule {n}: when a sum has {} terms the answer is a whole number and is written in digits.",
                n + 1
            )
        })
        .collect();
    format!("You are a calculator. {}", rules.join(" "))
}

const QUESTIONS: [&str; 3] = [
    "What is 2 + 2? Answer with the number only.",
    "And what is 3 + 3? Answer with the number only.",
    "And what is 5 + 5? Answer with the number only.",
];

/// What a conversation is like.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    /// Short questions: the model thinks for a few hundred tokens and stops by
    /// itself, and the history grows by the replies.
    Short,
    /// A system message of three pages first: the model thinks for long, usually
    /// until the limit of tokens cuts it off, and the prompt parts from a reply that
    /// is not repeated beyond a page boundary.
    Long,
}

impl Kind {
    /// The tokens a reply may have. The model is asked greedily: a sampled reply
    /// has other tokens than the tokenizer would make of its text once in a while,
    /// and the next prompt parts there (see `reasoning/templates.rs` in the server).
    fn limit(self) -> u32 {
        match self {
            Kind::Short => 1500,
            Kind::Long => 600,
        }
    }
}

/// Plays three turns, the client keeping what it was given, and returns the
/// answers.
async fn conversation(server: &mut Server, kind: Kind, with_reasoning: bool) -> Vec<Answer> {
    let mut messages = match kind {
        Kind::Short => vec![user(QUESTIONS[0])],
        Kind::Long => vec![json!({"role": "system", "content": system()}), user(QUESTIONS[0])],
    };
    let mut answers = Vec::new();
    for (turn, question) in QUESTIONS.iter().enumerate() {
        if turn > 0 {
            messages.push(user(question));
        }
        // The first turn is streamed, the others are not: the same reply either way.
        let answer = server.ask(&messages, turn == 0, kind.limit()).await;
        eprintln!(
            "RES turn {}: {} prompt tokens, {} cached, {} computed, {} replayed, {} generated \
             ({} chars of reasoning, {} of content, {})",
            turn + 1,
            answer.prompt(),
            answer.cached(),
            answer.report.computed_rows,
            answer.report.replayed_rows,
            answer.completion(),
            answer.reasoning.chars().count(),
            answer.content.chars().count(),
            answer.finish,
        );
        messages.push(sent_back(&answer, with_reasoning));
        answers.push(answer);
    }
    answers
}

#[tokio::test]
async fn a_conversation_whose_client_sends_the_reasoning_back_computes_only_the_new_message() {
    let Some(model) = crate::common::content_model_file() else { return };
    let real = model.is_real();
    let (template, which) = preserving_template();
    eprintln!("RES served with {which}");
    let mut server = Server::start(&model, Some(&template)).await;
    let mut stopped = 0;
    let mut turns = 0;
    let mut expected_replayed = 0u64;
    for kind in [Kind::Short, Kind::Long] {
        let first = server.reported;
        let answers = conversation(&mut server, kind, true).await;
        // The template's instructions are the first page of every prompt: the second
        // conversation takes that page from the cache and goes on from the checkpoint at
        // its end.
        let begin = &answers[0];
        if !real && kind == Kind::Long {
            assert!(begin.cached() >= u64::from(PAGE), "no page is shared: {:?}", begin.report);
        }
        assert_eq!(begin.report.replayed_rows, 0, "turn 1: nothing is replayed");
        for answer in &answers {
            assert!(!answer.reasoning.is_empty(), "the model thought: {answer:?}");
            assert!(!answer.content.contains("</think>") && !answer.reasoning.contains("</think>"));
            // The engine reported what the answer's usage says.
            assert_eq!(u64::from(answer.report.prompt_tokens), answer.prompt());
            assert_eq!(u64::from(answer.report.cached_tokens), answer.cached());
            stopped += usize::from(answer.finish == "stop");
            turns += 1;
        }
        // Turns two and three start where the reply of the turn before ended,
        // whether the model ended it or the limit of tokens did: the whole sequence of
        // that turn is cached but the last token, which is generated and never
        // computed; nothing is replayed; and what is computed is the new message and
        // what the template writes around it. A reply whose white space the template
        // trims parts earlier: then the cache keeps the place where it parts, and
        // replays the rows since the page boundary at or before it, where every
        // page of these conversations has its checkpoint.
        for turn in 1..3 {
            let (before, now) = (&answers[turn - 1], &answers[turn]);
            let sequence = before.prompt() + before.completion();
            let at = turn + 1;
            let (kept, traced) = server.kept(first + turn - 1);
            assert_eq!(
                traced as u64, sequence,
                "turn {at}: the trace holds {traced} tokens, not the {sequence} of the turn before"
            );
            if !real {
                // The made-up model writes nothing the template trims.
                assert_eq!(
                    kept as u64,
                    sequence,
                    "turn {at}: the made-up model parts from the next prompt: {}",
                    server.parting(first + turn - 1)
                );
            }
            let expected = (kept as u64).min(sequence - 1);
            if now.cached() != expected {
                panic!(
                    "turn {at}: {} tokens are cached, not the {expected} that the prompt \
                     repeats (of {sequence}): {}",
                    now.cached(),
                    server.parting(first + turn - 1)
                );
            }
            if kept as u64 >= sequence - 1 {
                assert_eq!(now.report.replayed_rows, 0, "turn {at}: nothing is replayed");
            } else {
                let checkpoint = now.cached() / u64::from(PAGE) * u64::from(PAGE);
                assert_eq!(
                    u64::from(now.report.replayed_rows),
                    now.cached() - checkpoint,
                    "turn {at}: the replay is the rows since the checkpoint at {checkpoint}"
                );
                assert!(
                    u64::from(now.report.replayed_rows) < u64::from(PAGE),
                    "turn {at}: a replay is less than a page: {:?}",
                    now.report
                );
                expected_replayed += u64::from(now.report.replayed_rows);
                eprintln!(
                    "RES turn {at}: the prompt parts at {kept} of {sequence} tokens \
                     ({} cached, {} replayed from the checkpoint at {checkpoint}): {}",
                    now.cached(),
                    now.report.replayed_rows,
                    server.parting(first + turn - 1)
                );
            }
            assert_eq!(
                u64::from(now.report.computed_rows),
                now.prompt() - now.cached(),
                "turn {at}: only the rows that are not cached are computed"
            );
            // And those are few: the last token of the reply, the line break after it,
            // the new message and the start of the next reply. A byte-level
            // tokenizer spends a token on every byte of the new message.
            let most = if real { 40 } else { 80 };
            assert!(now.report.computed_rows < most, "turn {at}: {:?}", now.report);
        }
    }
    if real {
        // Both ends of a reply are wanted here, but a small model may think up to the limit
        // in all six; that says nothing about the cache.
        eprintln!("RES {stopped} of {turns} replies ended with the end token");
    }
    // The counters say the same: the cache was used four times, and rows were
    // replayed only where a prompt parted from the turn before.
    assert_eq!(server.metric("replayed_rows_total").await, expected_replayed);
    assert!(server.metric("prefix_hits_total").await >= 4);
    assert_eq!(server.metric("requests_finished_total").await, 6);
}

#[tokio::test]
async fn a_client_that_drops_the_reasoning_pays_for_it_in_every_turn() {
    let Some(model) = crate::common::content_model_file() else { return };
    let (template, which) = preserving_template();
    eprintln!("RES served with {which}");
    let mut server = Server::start(&model, Some(&template)).await;
    // The same conversation, the client sending back only what `content` said.
    let first = server.reported;
    let answers = conversation(&mut server, Kind::Long, false).await;

    for turn in 1..3 {
        let (before, now) = (&answers[turn - 1], &answers[turn]);
        let at = turn + 1;
        let (kept, traced) = server.kept(first + turn - 1);
        assert_eq!(
            traced as u64,
            before.prompt() + before.completion(),
            "turn {at}: the trace holds {traced} tokens, not the {} of the turn before",
            before.prompt() + before.completion()
        );
        // The template writes an empty block where the prompt of the turn before had
        // "<think>\n", so the new prompt parts from that sequence at the old prompt's end
        // (with the real tokenizer its last token, the newline, is one token with the
        // next, so it repeats all but one of the prompt's tokens). The cache matches the
        // whole pages before that and the cells of the last tail page that the prompt
        // repeats too where the parting lies in the sequence's last page (`held`), so it
        // holds every repeated token. The tail's state was saved at the end of the
        // generated reply, beyond where this prompt parts, so the rows after the last
        // page checkpoint are replayed from it. (The reply the model
        // generated is not in the new prompt, so it is not computed again; it is gone.)
        let sequence = before.prompt() + before.completion();
        let (cached, replayed) = held(kept as u64, sequence);
        assert_eq!(
            now.cached(),
            cached,
            "turn {at}: the prompt repeats {kept} of the {sequence} tokens of the turn before"
        );
        assert_eq!(
            u64::from(now.report.replayed_rows),
            replayed,
            "turn {at}: the replay is the rows from the last page checkpoint to the {cached} \
             cached cells"
        );
        assert_eq!(
            u64::from(now.report.computed_rows),
            now.prompt() - now.cached(),
            "turn {at}: only the rows that are not cached are computed"
        );
    }
}

#[tokio::test]
async fn with_its_own_template_the_model_continues_from_its_replies_only_where_the_template_keeps_them()
 {
    let Some(model) = crate::common::content_model_file() else { return };
    let real = model.is_real();
    let mut server = Server::start(&model, None).await;
    // The template writes the thinking of a turn into the prompt only after the
    // last user message: in the next request the reply is an earlier turn.
    let answers = conversation(&mut server, Kind::Long, true).await;
    for turn in 1..3 {
        let (before, now) = (&answers[turn - 1], &answers[turn]);
        let at = turn + 1;
        if real {
            // The model's own template keeps the thinking of earlier turns (the server
            // starts with preserve_reasoning on), so the prompt repeats the sequence of
            // the turn before whole but its last token, which is generated and never
            // computed. The tail of the last page holds those cells with its state at
            // their end, so every repeated token is cached and no row is replayed.
            let kept = before.prompt() + before.completion() - 1;
            assert_eq!(
                now.cached(),
                kept,
                "turn {at}: the template keeps the reply, so the prompt repeats the {kept} \
                 computed tokens of the turn before"
            );
            assert_eq!(
                now.report.replayed_rows, 0,
                "turn {at}: the tail's state is at the end the prompt repeats: {:?}",
                now.report
            );
        } else {
            // The synthetic qwen35 model's template drops the thinking of earlier turns:
            // the prompt of the turn before ended with "assistant\n<think>\n" and this one
            // has the reply without its thinking after "assistant\n", so it repeats the
            // prompt but its last two tokens (`held` says what the cache gives of that).
            let parts = before.prompt() - 2;
            let sequence = before.prompt() + before.completion();
            let (cached, replayed) = held(parts, sequence);
            assert_eq!(
                now.cached(),
                cached,
                "turn {at}: the prompt repeats {parts} of the {sequence} tokens of the turn before"
            );
            assert_eq!(
                u64::from(now.report.replayed_rows),
                replayed,
                "turn {at}: the replay is the rows from the last page checkpoint to the {cached} \
                 cached cells"
            );
        }
        assert_eq!(
            u64::from(now.report.computed_rows),
            now.prompt() - now.cached(),
            "turn {at}: only the rows that are not cached are computed"
        );
    }
}
