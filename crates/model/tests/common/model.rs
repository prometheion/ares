//! A model in front of the engine that is another model with some of its
//! answers changed. Every method of `ares_runtime::Model` goes to the inner
//! model unless the test replaced it: a method a wrapper did not forward would
//! take the trait's default without a word and make the engine behave
//! otherwise than in production (for example price the steps of Flash-Next
//! with another estimate).

use std::path::PathBuf;
use std::sync::{Arc, Mutex, mpsc};

use ares_api::{
    ChatFormat, Engine as _, EngineError, Event, EventSink, ExpertStats, GenerateRequest,
    ModelCard, Prompt, RequestId, Sampling, TokenProbs, Usage,
};
use ares_gguf::{Gguf, GgufBuilder};
use ares_gpu::Vulkan;
use ares_runtime::{
    ContextSpec, DeviceContext, DeviceModel, Drafter, Durable, EncodedPrompt, FarPages, FarPrice,
    LinkSpec, LoraModel, Model, ModelError, PrefixCache, RecordView, Runtime, Split, Vision,
};
use ares_sampler::SampleParams;
use ares_state::PageLayout;
use ares_tokenizer::Tokenizer;

/// How a test encodes a prompt in place of the model.
type Encode = Box<dyn Fn(&Prompt) -> Result<EncodedPrompt, EngineError> + Send + Sync>;

/// How a test opens a device part in place of the model.
type Open =
    Box<dyn Fn(DeviceContext<'_>) -> Result<Box<dyn DeviceModel>, ModelError> + Send + Sync>;

/// `inner` with what a test replaced.
pub struct Wrapped {
    inner: Arc<dyn Model>,
    /// The made-up words in place of the model's text ([`words`]).
    words: bool,
    /// Whether the model keeps its prefix cache, and what of it lasts.
    cache: bool,
    encode: Option<Encode>,
    vision: Option<Vision>,
    open: Option<Open>,
}

impl Wrapped {
    /// `inner` as it is.
    pub fn new(inner: Arc<dyn Model>) -> Self {
        Self { inner, words: false, cache: true, encode: None, vision: None, open: None }
    }

    /// With the made-up words in place of the model's text: a prompt is
    /// `t5 t9 ...`, a token prints as `t5 `, no token ends a reply and there is
    /// no chat template.
    pub fn words(self) -> Self {
        Self { words: true, ..self }
    }

    /// With its prefix cache (`true`, as the model has it) or without (the
    /// engine computes every prompt from its first token).
    pub fn cache(self, cache: bool) -> Self {
        Self { cache, ..self }
    }

    /// With prompts encoded by `encode`.
    pub fn encode(
        self,
        encode: impl Fn(&Prompt) -> Result<EncodedPrompt, EngineError> + Send + Sync + 'static,
    ) -> Self {
        Self { encode: Some(Box::new(encode)), ..self }
    }

    /// With images read through `vision`.
    pub fn vision(self, vision: Vision) -> Self {
        Self { vision: Some(vision), ..self }
    }

    /// With device parts opened by `open`.
    pub fn open(
        self,
        open: impl Fn(DeviceContext<'_>) -> Result<Box<dyn DeviceModel>, ModelError>
        + Send
        + Sync
        + 'static,
    ) -> Self {
        Self { open: Some(Box::new(open)), ..self }
    }
}

/// The made-up words of `prompt`: `t5 t9` is the tokens 5 and 9.
pub fn words(prompt: &Prompt) -> Result<Vec<u32>, EngineError> {
    let Prompt::Text(text) = prompt else {
        return Err(EngineError::Unsupported("the made-up model has no chat template".into()));
    };
    text.split_whitespace()
        .map(|word| {
            word.strip_prefix('t')
                .and_then(|n| n.parse().ok())
                .ok_or_else(|| EngineError::InvalidRequest(format!("{word:?} is no token")))
        })
        .collect()
}

/// What a request said in made-up words ([`Wrapped::words`]), and what it took from the cache.
#[derive(Clone, Debug)]
pub struct Answer {
    pub tokens: Vec<u32>,
    pub usage: Usage,
    /// What each token's probability was and those of its alternatives, where the request asked.
    pub probs: Vec<TokenProbs>,
}

/// Asks `runtime`, whose model reads made-up words, for the most likely `max_tokens` after
/// `prompt`.
pub fn submit_words(
    runtime: &Runtime,
    id: u64,
    prompt: &[u32],
    max_tokens: u32,
) -> mpsc::Receiver<Result<Answer, String>> {
    let greedy = Sampling { temperature: Some(0.0), ..Sampling::default() };
    submit_sampled(runtime, id, prompt, max_tokens, greedy)
}

/// [`submit_words`] with a sampling of its own.
pub fn submit_sampled(
    runtime: &Runtime,
    id: u64,
    prompt: &[u32],
    max_tokens: u32,
    sampling: Sampling,
) -> mpsc::Receiver<Result<Answer, String>> {
    let (tx, rx) = mpsc::channel();
    let text = Arc::new(Mutex::new(String::new()));
    let seen = Mutex::new(Vec::new());
    let sink = EventSink::new(move |event| {
        match event {
            Event::Text(piece) => text.lock().unwrap().push_str(&piece),
            Event::Logprobs(probs) => seen.lock().unwrap().extend(probs),
            Event::Done { usage, .. } => {
                let text = text.lock().unwrap();
                let tokens = text.split_whitespace().map(|w| w[1..].parse().unwrap()).collect();
                let probs = std::mem::take(&mut *seen.lock().unwrap());
                let _ = tx.send(Ok(Answer { tokens, usage, probs }));
            }
            Event::Error(error) => {
                let _ = tx.send(Err(error.to_string()));
            }
            Event::Progress(_) | Event::Generated(_) => {}
        }
        true
    });
    let words: Vec<String> = prompt.iter().map(|t| format!("t{t}")).collect();
    let request = GenerateRequest {
        lora: None,
        model: "made".into(),
        prompt: Prompt::Text(words.join(" ")),
        sampling,
        max_tokens: Some(max_tokens),
        stop: Vec::new(),
        draft: true,
        cache: true,
        structure: None,
        priority: 0,
        id: RequestId(id),
    };
    runtime.submit(request, sink).unwrap();
    rx
}

impl Model for Wrapped {
    fn card(&self) -> ModelCard {
        self.inner.card()
    }
    fn vocab(&self) -> u32 {
        self.inner.vocab()
    }
    fn ends(&self, token: u32) -> bool {
        !self.words && self.inner.ends(token)
    }
    fn encode(&self, prompt: &Prompt) -> Result<Vec<u32>, EngineError> {
        if self.encode.is_some() || self.words {
            Ok(self.encode_with_boundaries(prompt, u32::MAX)?.tokens)
        } else {
            self.inner.encode(prompt)
        }
    }
    fn encode_with_boundaries(
        &self,
        prompt: &Prompt,
        limit: u32,
    ) -> Result<EncodedPrompt, EngineError> {
        match &self.encode {
            Some(encode) => encode(prompt),
            None if self.words => {
                Ok(EncodedPrompt { tokens: words(prompt)?, ..EncodedPrompt::default() })
            }
            None => self.inner.encode_with_boundaries(prompt, limit),
        }
    }
    fn vision(&self) -> Option<Vision> {
        self.vision.or_else(|| self.inner.vision())
    }
    fn chat_format(&self) -> Option<ChatFormat> {
        if self.words { None } else { self.inner.chat_format() }
    }
    fn piece(&self, token: u32, text: &mut Vec<u8>) {
        if self.words {
            text.extend_from_slice(format!("t{token} ").as_bytes());
        } else {
            self.inner.piece(token, text);
        }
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
    fn lora(&self) -> Option<LoraModel> {
        self.inner.lora()
    }
    fn lora_count(&self) -> u32 {
        self.inner.lora_count()
    }
    fn links(&self) -> LinkSpec {
        self.inner.links()
    }
    fn expert_stats(&self) -> Option<ExpertStats> {
        self.inner.expert_stats()
    }
    fn expert_counts(&self) -> Option<ares_api::ExpertCounts> {
        self.inner.expert_counts()
    }
    fn vram_beside_booked(&self) -> Vec<(u32, i64)> {
        self.inner.vram_beside_booked()
    }
    fn drive_reads(&self) -> Vec<ares_api::DriveReads> {
        self.inner.drive_reads()
    }

    fn model_copies(&self) -> Vec<ares_api::ModelCopy> {
        self.inner.model_copies()
    }
    fn saves_inside_steps(&self) -> u32 {
        self.inner.saves_inside_steps()
    }

    fn saves_inside_every_step(&self) -> bool {
        self.inner.saves_inside_every_step()
    }
    fn steps_wait_for_fetches(&self) -> bool {
        self.inner.steps_wait_for_fetches()
    }
    fn pinned_ram(&self) -> u64 {
        self.inner.pinned_ram()
    }
    fn max_rows(&self) -> u32 {
        self.inner.max_rows()
    }
    fn own_rows(&self) -> u32 {
        self.inner.own_rows()
    }
    fn prompt_rows(&self) -> u32 {
        self.inner.prompt_rows()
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

    fn draft_trees(&self) -> bool {
        self.inner.draft_trees()
    }

    fn drafters(&self) -> Vec<Drafter> {
        self.inner.drafters()
    }
    fn drafters_paused(&self) -> bool {
        self.inner.drafters_paused()
    }
    fn prefix_cache(&self) -> Option<PrefixCache> {
        self.inner.prefix_cache().filter(|_| self.cache)
    }
    fn durable(&self, cells_per_page: u32) -> Option<Durable> {
        self.inner.durable(cells_per_page).filter(|_| self.cache)
    }
    fn page_entry(&self, page: u32) -> u32 {
        self.inner.page_entry(page)
    }
    fn page_layout(&self, cells_per_page: u32) -> PageLayout {
        self.inner.page_layout(cells_per_page)
    }
    fn abandon(&self, part: usize) {
        self.inner.abandon(part);
    }
    fn far_pages(&self) -> Option<FarPages> {
        self.inner.far_pages()
    }

    fn far_price(&self) -> Option<FarPrice> {
        self.inner.far_price()
    }
    fn far_page_beside(&self, free: &mut dyn Iterator<Item = u32>) -> Option<u32> {
        self.inner.far_page_beside(free)
    }

    fn make_room(&self, live: &[bool]) -> Result<u64, ModelError> {
        self.inner.make_room(live)
    }
    fn make_room_past_allowances(&self, live: &[bool]) -> Result<u64, ModelError> {
        self.inner.make_room_past_allowances(live)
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
        match &self.open {
            Some(open) => open(cx),
            None => self.inner.open(cx),
        }
    }
    fn open_vulkan(
        &self,
        cx: DeviceContext<'_, Vulkan>,
    ) -> Result<Box<dyn DeviceModel<Vulkan>>, ModelError> {
        match &self.open {
            Some(_) => Err(ModelError::Invalid("the test opens its device parts on CUDA".into())),
            None => self.inner.open_vulkan(cx),
        }
    }
}

/// A tokenizer of the 256 bytes alone, which a made-up model needs to exist
/// and its tests do not use: their prompts are token ids. It has the chat
/// template `template`, if any.
pub fn byte_tokenizer(template: Option<&str>) -> Tokenizer {
    // The characters of GPT-2's byte-level alphabet.
    let tokens: Vec<String> = (0..=255u8)
        .map(|byte| {
            let printable = matches!(byte, 0x21..=0x7E | 0xA1..=0xAC | 0xAE..=0xFF);
            let moved =
                (0..byte).filter(|b| !matches!(b, 0x21..=0x7E | 0xA1..=0xAC | 0xAE..=0xFF)).count();
            let at = if printable { u32::from(byte) } else { 0x100 + moved as u32 };
            char::from_u32(at).unwrap().to_string()
        })
        .collect();
    let mut file = GgufBuilder::new()
        .str("general.architecture", "qwen4exp")
        .str("tokenizer.ggml.model", "gpt2")
        .str("tokenizer.ggml.pre", "qwen35")
        .str_array("tokenizer.ggml.tokens", &tokens)
        .i32_array("tokenizer.ggml.token_type", &vec![1; 256])
        .str_array::<&str>("tokenizer.ggml.merges", &[]);
    if let Some(template) = template {
        file = file.str("tokenizer.chat_template", template);
    }
    // A file per test binary and template, so that binaries running at once
    // do not write each other's (in the system's temporary directory when this
    // module is built into an example, which has no target directory of its own).
    let name = match template {
        Some(_) => format!("{}-tokenizer-chat.gguf", env!("CARGO_CRATE_NAME")),
        None => format!("{}-tokenizer.gguf", env!("CARGO_CRATE_NAME")),
    };
    let dir = option_env!("CARGO_TARGET_TMPDIR").map_or_else(std::env::temp_dir, PathBuf::from);
    let path = dir.join(name);
    std::fs::write(&path, file.build()).unwrap();
    Tokenizer::from_gguf(&Gguf::open(&path).unwrap()).expect("a tokenizer of bytes")
}
