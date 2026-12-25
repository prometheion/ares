//! A small byte-level BPE vocabulary, built in the tests, and helpers to use it.
//!
//! The ids are fixed so that tests can say what they expect: 0 to 255 are the
//! bytes (in the order of their values), then the merged words below, then the
//! special tokens.

#![allow(dead_code)] // every test file uses some of it

use ares_api::{Json, Tool, ToolCall};
use ares_gguf::{Gguf, GgufBuilder};
use ares_tokenizer::{ChatOptions, Message, Tokenizer};

pub const HE: u32 = 256;
pub const LL: u32 = 257;
pub const HELL: u32 = 258;
pub const HELLO: u32 = 259;
pub const SPACE_W: u32 = 260;
pub const OR: u32 = 261;
pub const SPACE_WOR: u32 = 262;
pub const LD: u32 = 263;
pub const SPACE_WORLD: u32 = 264;
pub const U_UMLAUT: u32 = 265;
pub const IM_START: u32 = 266;
pub const IM_END: u32 = 267;
pub const THINK: u32 = 268;
pub const END_THINK: u32 = 269;
pub const UNUSED: u32 = 270;
/// Two line breaks and two spaces, which make the way text is cut into words visible.
pub const NEWLINES: u32 = 271;
pub const SPACES: u32 = 272;
pub const N_TOKENS: usize = 273;

/// The character GPT-2's byte-level alphabet writes `byte` as.
pub fn alphabet_char(byte: u8) -> char {
    let printable = matches!(byte, 0x21..=0x7E | 0xA1..=0xAC | 0xAE..=0xFF);
    if printable {
        return char::from(byte);
    }
    // The other 68 bytes are numbered in order from U+0100.
    let moved = (0..byte).filter(|b| !matches!(b, 0x21..=0x7E | 0xA1..=0xAC | 0xAE..=0xFF)).count();
    char::from_u32(0x100 + moved as u32).expect("a character")
}

/// `text` written in the byte-level alphabet, as token texts are.
pub fn alphabet(text: &str) -> String {
    text.bytes().map(alphabet_char).collect()
}

pub const MERGES: &[(&str, &str)] = &[
    ("h", "e"),
    ("l", "l"),
    ("he", "ll"),
    ("hell", "o"),
    (" ", "w"),
    ("o", "r"),
    (" w", "or"),
    ("l", "d"),
    (" wor", "ld"),
];

/// The tokens of the vocabulary, as the file stores them.
pub fn token_texts() -> Vec<String> {
    let mut tokens: Vec<String> = (0..=255u8).map(|b| alphabet_char(b).to_string()).collect();
    for text in ["he", "ll", "hell", "hello", " w", "or", " wor", "ld", " world"] {
        tokens.push(alphabet(text));
    }
    tokens.push("\u{c3}\u{bc}".to_owned()); // the two bytes of ü, each as its character
    for text in ["<|im_start|>", "<|im_end|>", "<think>", "</think>", "[PAD270]"] {
        tokens.push(text.to_owned());
    }
    tokens.push(alphabet("\n\n"));
    tokens.push(alphabet("  "));
    assert_eq!(tokens.len(), N_TOKENS);
    tokens
}

pub fn token_types() -> Vec<i32> {
    let mut types = vec![1; 266];
    types.extend([3, 3, 4, 4, 5, 1, 1]);
    types
}

pub fn merge_texts() -> Vec<String> {
    let mut merges: Vec<String> =
        MERGES.iter().map(|(a, b)| format!("{} {}", alphabet(a), alphabet(b))).collect();
    // The two bytes of ü (C3 BC), as their characters.
    merges.push("\u{c3} \u{bc}".to_owned());
    merges.push(format!("{} {}", alphabet("\n"), alphabet("\n")));
    merges.push(format!("{} {}", alphabet(" "), alphabet(" ")));
    merges
}

/// A complete model file with the vocabulary, in which tests change what they
/// are about. A key can be replaced or left out; extra keys are added at the end.
pub struct Tiny {
    architecture: &'static str,
    model: Option<ares_gguf_value::Str>,
    pre: Option<String>,
    tokens: Option<Vec<String>>,
    types: Option<Vec<i32>>,
    merges: Option<Vec<String>>,
    extra: Vec<Extra>,
}

enum Extra {
    Bool(&'static str, bool),
    U32(&'static str, u32),
    Str(&'static str, String),
    I32s(&'static str, Vec<i32>),
}

mod ares_gguf_value {
    /// `tokenizer.ggml.model` is a string, or for one test a number.
    pub enum Str {
        Text(String),
        Number(u32),
    }
}

pub fn tiny() -> Tiny {
    Tiny {
        architecture: "tiny",
        model: Some(ares_gguf_value::Str::Text("gpt2".into())),
        pre: Some("qwen35".into()),
        tokens: Some(token_texts()),
        types: Some(token_types()),
        merges: Some(merge_texts()),
        extra: Vec::new(),
    }
}

impl Tiny {
    pub fn architecture(mut self, name: &'static str) -> Self {
        self.architecture = name;
        self
    }

    pub fn model(mut self, model: &str) -> Self {
        self.model = Some(ares_gguf_value::Str::Text(model.into()));
        self
    }

    pub fn model_as_number(mut self, number: u32) -> Self {
        self.model = Some(ares_gguf_value::Str::Number(number));
        self
    }

    pub fn no_model(mut self) -> Self {
        self.model = None;
        self
    }

    pub fn pre(mut self, pre: &str) -> Self {
        self.pre = Some(pre.into());
        self
    }

    pub fn no_pre(mut self) -> Self {
        self.pre = None;
        self
    }

    pub fn tokens(mut self, tokens: Vec<String>) -> Self {
        self.tokens = Some(tokens);
        self
    }

    pub fn no_tokens(mut self) -> Self {
        self.tokens = None;
        self
    }

    pub fn types(mut self, types: Vec<i32>) -> Self {
        self.types = Some(types);
        self
    }

    pub fn merges(mut self, merges: Vec<String>) -> Self {
        self.merges = Some(merges);
        self
    }

    pub fn no_merges(mut self) -> Self {
        self.merges = None;
        self
    }

    pub fn bool(mut self, key: &'static str, value: bool) -> Self {
        self.extra.push(Extra::Bool(key, value));
        self
    }

    pub fn u32(mut self, key: &'static str, value: u32) -> Self {
        self.extra.push(Extra::U32(key, value));
        self
    }

    pub fn str(mut self, key: &'static str, value: &str) -> Self {
        self.extra.push(Extra::Str(key, value.into()));
        self
    }

    pub fn i32s(mut self, key: &'static str, value: Vec<i32>) -> Self {
        self.extra.push(Extra::I32s(key, value));
        self
    }

    pub fn builder(&self) -> GgufBuilder {
        let mut b = GgufBuilder::new().str("general.architecture", self.architecture);
        match &self.model {
            Some(ares_gguf_value::Str::Text(model)) => b = b.str("tokenizer.ggml.model", model),
            Some(ares_gguf_value::Str::Number(n)) => b = b.u32("tokenizer.ggml.model", *n),
            None => {}
        }
        if let Some(pre) = &self.pre {
            b = b.str("tokenizer.ggml.pre", pre);
        }
        if let Some(tokens) = &self.tokens {
            b = b.str_array("tokenizer.ggml.tokens", tokens);
        }
        if let Some(types) = &self.types {
            b = b.i32_array("tokenizer.ggml.token_type", types);
        }
        if let Some(merges) = &self.merges {
            b = b.str_array("tokenizer.ggml.merges", merges);
        }
        b = b
            .u32("tokenizer.ggml.eos_token_id", IM_END)
            .u32("tokenizer.ggml.padding_token_id", UNUSED);
        for extra in &self.extra {
            b = match extra {
                Extra::Bool(key, value) => b.bool(key, *value),
                Extra::U32(key, value) => b.u32(key, *value),
                Extra::Str(key, value) => b.str(key, value),
                Extra::I32s(key, value) => b.i32_array(key, value),
            };
        }
        b
    }

    /// Writes the file and opens it.
    pub fn open(&self, tag: &str) -> (TempDir, Gguf) {
        open(&self.builder(), tag)
    }

    /// The tokenizer of the file, or why there is none.
    pub fn load(&self, tag: &str) -> Result<Tokenizer, ares_tokenizer::Error> {
        let (_dir, gguf) = self.open(tag);
        Tokenizer::from_gguf(&gguf)
    }
}

pub use ares_testing::temp::TempDir;

/// Opens the model a builder describes.
pub fn open(builder: &GgufBuilder, tag: &str) -> (TempDir, Gguf) {
    let dir = TempDir::new(tag);
    let path = dir.path().join("model.gguf");
    builder.write(&path).unwrap();
    let gguf = Gguf::open(&path).unwrap();
    (dir, gguf)
}

/// The tokenizer of the tiny vocabulary.
pub fn tiny_tokenizer(tag: &str) -> Tokenizer {
    tiny().load(tag).unwrap()
}

/// A repeatable stream of numbers for tests that need variety.
pub struct Rng(pub u64);

impl Rng {
    pub fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    pub fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

// ---------------------------------------------------------------------------
// The synthetic qwen35 model file with a byte-level vocabulary and Qwen3.5's
// chat template, so the template tests do not need a real model file.
// ---------------------------------------------------------------------------

use ares_testing::synthetic::qwen35::Shape as SyntheticShape;
use ares_testing::synthetic::qwen35_file;
use ares_testing::temp::ModelFile;

/// The tokenizer of a fresh synthetic qwen35 file, which is removed at once
/// after the tokenizer has read its vocabulary and template.
pub fn synthetic_qwen35() -> Tokenizer {
    let file = qwen35_file(SyntheticShape::byte_vocab());
    let gguf = Gguf::open(&*file).unwrap();
    Tokenizer::from_gguf(&gguf).unwrap()
}

/// The file and its tokenizer; the file stays until the guard is dropped.
pub fn synthetic_qwen35_parts() -> (ModelFile, Gguf, Tokenizer) {
    let file = qwen35_file(SyntheticShape::byte_vocab());
    let gguf = Gguf::open(&*file).unwrap();
    let tokenizer = Tokenizer::from_gguf(&gguf).unwrap();
    (file, gguf, tokenizer)
}

/// The member `key` of a JSON object.
pub fn get<'a>(json: &'a Json, key: &str) -> Option<&'a Json> {
    match json {
        Json::Object(pairs) => pairs.iter().find(|(k, _)| k == key).map(|(_, v)| v),
        _ => None,
    }
}

fn json_string(json: Option<&Json>) -> Option<String> {
    match json {
        Some(Json::String(s)) => Some(s.clone()),
        _ => None,
    }
}

/// What a request asks a template to render.
pub type Asked = (Vec<Message>, Vec<Tool>, ChatOptions);

/// The messages, tools and options of a request in the shape of the OpenAI API. `None` for a
/// request that has no counterpart here (images), `Some(Err)` for one the server refuses before
/// the template (arguments of a call that are not JSON).
pub fn request(body: &Json) -> Option<Result<Asked, String>> {
    let Some(Json::Array(list)) = get(body, "messages") else { return None };
    let mut messages = Vec::new();
    for item in list {
        let mut message = Message { role: json_string(get(item, "role"))?, ..Message::default() };
        match get(item, "content") {
            Some(Json::String(text)) => message.content = text.clone(),
            // Text parts are joined as they are, as the server joins the parts of a message
            // without images (`openai/request.rs`, `content`) and as the template joins them in
            // llama.cpp; a part of another kind (an image) has no counterpart here.
            Some(Json::Array(parts)) => {
                for part in parts {
                    match (get(part, "type"), get(part, "text")) {
                        (Some(Json::String(kind)), Some(Json::String(text))) if kind == "text" => {
                            message.content.push_str(text)
                        }
                        _ => return None,
                    }
                }
            }
            _ => {}
        }
        if let Some(Json::Array(calls)) = get(item, "tool_calls") {
            for call in calls {
                let function = get(call, "function")?;
                let arguments = match get(function, "arguments")? {
                    Json::String(text) => match serde_json::from_str(text) {
                        Ok(arguments) => arguments,
                        Err(e) => return Some(Err(format!("arguments that are not JSON: {e}"))),
                    },
                    other => other.clone(),
                };
                message.tool_calls.push(ToolCall {
                    id: json_string(get(call, "id")),
                    name: json_string(get(function, "name"))?,
                    arguments,
                });
            }
        }
        message.reasoning_content = json_string(get(item, "reasoning_content")).unwrap_or_default();
        message.name = json_string(get(item, "name")).unwrap_or_default();
        message.tool_call_id = json_string(get(item, "tool_call_id")).unwrap_or_default();
        messages.push(message);
    }
    let mut tools = Vec::new();
    if let Some(Json::Array(list)) = get(body, "tools") {
        for tool in list {
            let function = get(tool, "function")?;
            tools.push(Tool {
                name: json_string(get(function, "name"))?,
                description: json_string(get(function, "description")).unwrap_or_default(),
                parameters: get(function, "parameters").cloned().unwrap_or(Json::Object(vec![])),
            });
        }
    }
    let mut options = ChatOptions::default();
    if let Some(Json::Bool(false)) = get(body, "add_generation_prompt") {
        options.add_generation_prompt = false;
    }
    if let Some(Json::Object(kwargs)) = get(body, "chat_template_kwargs") {
        for (key, value) in kwargs {
            if let (true, Json::Bool(on)) = (key == "enable_thinking", value) {
                options.enable_thinking = *on;
            }
            options.variables.push((key.clone(), value.clone()));
        }
    }
    Some(Ok((messages, tools, options)))
}

/// FNV-1a over the bytes, which names a fixture and stands for a prompt in one.
pub fn fnv1a(bytes: &[u8]) -> u64 {
    bytes
        .iter()
        .fold(0xCBF2_9CE4_8422_2325, |h, b| (h ^ u64::from(*b)).wrapping_mul(0x100_0000_01B3))
}
