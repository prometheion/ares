//! Thinking in requests and replies.
//!
//! A model that thinks writes its reasoning between two tags before it
//! answers. This module is where the server deals with that, driven by what the
//! model's chat template declares ([`ThinkingFormat`], which the engine reads
//! off the template) and not by the name of a model:
//!
//! - [`asked`] reads the fields of a request that are about thinking, and
//!   [`apply`] turns them into variables of the chat template and into the
//!   [`Splitter`] that sorts the generated text;
//! - the [`Splitter`] puts the reasoning of a reply in `reasoning_content` and
//!   the rest in `content`, streamed or whole.
//!
//! # The controls
//!
//! They are those of llama-server, under its names:
//!
//! | control | where | here |
//! |---|---|---|
//! | `--reasoning on\|off\|auto` | start | `enable_thinking` as a chat variable |
//! | `--reasoning-format` | start; `reasoning_format` per request | [`ReasoningFormat`] |
//! | `--reasoning-effort` | start; `reasoning_effort` per request | `reasoning_effort` as a chat variable |
//! | `--reasoning-preserve` | start (on); `chat_template_kwargs` | `preserve_reasoning` as a chat variable |
//! | `chat_template_kwargs` | per request | chat variables |
//! | `--reasoning-budget-tokens`, `--reasoning-budget-message` | start; `reasoning_budget_tokens`, `thinking_budget_tokens`, vLLM's `thinking_token_budget`, `reasoning_budget_message` per request | the sampler's budget of thinking: see below |
//! | `--reasoning-loop-tokens`, `--reasoning-loop-period`, `--reasoning-loop-passages` | start; the same names per request | what the guard takes for a loop in the thinking (Ares's own: `ares-runtime`'s guard) |
//!
//! llama-server enforces a budget of thinking tokens in its sampler: once the
//! thinking has taken that many tokens it forces the tokens of a message and of
//! the closing tag into the sequence. The engine does the same with a mask of
//! one token for each of those rows (`ares-runtime`'s guard), so a request with
//! a budget is answered with it: `-1` is no budget of its own (the model's
//! default holds, as in llama-server), and a request whose model does not
//! think cannot have one. `reasoning_control`, which arms llama-server's route
//! that ends the thinking while it runs (`/v1/chat/completions/control`), is
//! accepted: every reply here can be ended that way, armed or not.
//!
//! # The split
//!
//! The text the model generates is what follows the end of the prompt. When the
//! prompt ends inside the block (`<think>\n`), the generated text starts with
//! the reasoning; otherwise it starts with the content, or with the opening tag
//! if the model writes it itself. The reasoning ends at the closing tag. The
//! white space that the template writes around the reasoning is not part of
//! it: the template writes `<think>\n`, the reasoning, `\n</think>\n\n`, and
//! the content, so that is what is taken off again. llama-server leaves the
//! newline before the closing tag in `reasoning_content`; a template that does
//! not trim would then write it twice.
//!
//! A reply that may call tools can end its reasoning in a second way: with
//! the marker that opens a call, written before the closing tag
//! ([`Splitter::ends_at`]). The reasoning is the text before the marker
//! without the white space that stands between the two, and the marker is
//! the first text of the content, where the splitter of the calls reads it.

use ares_api::{Engine, GenerateRequest, Json, Prompt, Start, ThinkingFormat};

use crate::error::ApiError;
use crate::openai::request::{Fields, Parsed, wrong_type};
use crate::sorter::{is_space, partial_suffix};

mod channels;

/// The members of a request body that are about thinking.
pub(crate) const FIELDS: &[&str] = &[
    "reasoning_format",
    "reasoning_effort",
    "chat_template_kwargs",
    "reasoning_budget_tokens",
    "thinking_budget_tokens",
    "thinking_token_budget",
    "reasoning_budget_message",
    "reasoning_loop_tokens",
    "reasoning_loop_period",
    "reasoning_loop_passages",
    "reasoning_control",
];

/// Variables the server sets itself; a request may not.
const RESERVED: &[&str] = &["messages", "tools", "add_generation_prompt", "bos_token", "eos_token"];

/// How the reasoning of a reply is returned (`--reasoning-format`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ReasoningFormat {
    /// The raw text: the thinking stays in `content`, tags and all.
    None,
    /// The reasoning goes to `reasoning_content`, in streamed deltas too.
    #[default]
    Auto,
}

impl ReasoningFormat {
    /// The format with this name, as llama-server spells them.
    pub fn from_name(name: &str) -> Option<Self> {
        Some(match name {
            "none" => Self::None,
            "auto" => Self::Auto,
            _ => return None,
        })
    }

    /// Whether the reasoning is taken out of the text.
    fn extracts(self) -> bool {
        self != Self::None
    }
}

/// What a request says about thinking.
#[derive(Debug, Default, PartialEq)]
pub(crate) struct Asked {
    format: Option<ReasoningFormat>,
    /// `chat_template_kwargs`, in the order the client wrote them.
    variables: Vec<(String, Json)>,
    effort: Option<String>,
    /// The budget of thinking tokens the request names, and the message that
    /// ends the thinking when it is spent.
    pub budget: Option<u32>,
    pub budget_message: Option<String>,
    /// What the request says counts as a loop in the thinking (the guard's
    /// thresholds, [`Sampling::loop_limits`](ares_api::Sampling::loop_limits)).
    pub loop_tokens: Option<u32>,
    pub loop_period: Option<u32>,
    pub loop_passages: Option<f32>,
}

/// Reads the fields of a chat request that are about thinking, and refuses
/// the ones that ask for what the engine cannot do.
pub(crate) fn asked(fields: &Fields<'_>) -> Result<Asked, ApiError> {
    let format = match fields.string("reasoning_format")? {
        None => None,
        Some(name) => Some(ReasoningFormat::from_name(name).ok_or_else(|| {
            ApiError::invalid_param(
                "reasoning_format",
                format!("reasoning_format must be none or auto, got '{name}'"),
            )
        })?),
    };
    let effort = fields.string("reasoning_effort")?.filter(|e| !e.is_empty()).map(str::to_owned);
    let variables = match fields.get("chat_template_kwargs") {
        None => Vec::new(),
        Some(Json::Object(members)) => members.clone(),
        Some(other) => return Err(wrong_type("chat_template_kwargs", "an object", other)),
    };
    for (name, value) in &variables {
        let at = format!("chat_template_kwargs.{name}");
        if RESERVED.contains(&name.as_str()) {
            return Err(ApiError::invalid_param(
                "chat_template_kwargs",
                format!("{at} is set by the server and cannot be a chat template variable"),
            ));
        }
        if name == "enable_thinking" && !matches!(value, Json::Bool(_) | Json::Null) {
            return Err(ApiError::invalid_param(
                "chat_template_kwargs",
                format!("{at} must be a boolean, got {}", value.kind()),
            ));
        }
    }
    let budget = budget(fields)?;
    let budget_message = match fields.get("reasoning_budget_message") {
        None => None,
        Some(Json::String(text)) => Some(text.clone()),
        Some(other) => return Err(wrong_type("reasoning_budget_message", "a string", other)),
    };
    // llama.cpp arms its route that ends the thinking with it; here every reply
    // can be ended by that route, so it says nothing more, and is a boolean.
    fields.bool("reasoning_control")?;
    Ok(Asked {
        format,
        variables,
        effort,
        budget,
        budget_message,
        loop_tokens: fields.uint("reasoning_loop_tokens")?,
        loop_period: fields.uint("reasoning_loop_period")?,
        loop_passages: fields.f32("reasoning_loop_passages")?,
    })
}

/// The budget of thinking tokens a request names: llama.cpp's
/// `reasoning_budget_tokens` or `thinking_budget_tokens`, or vLLM's
/// `thinking_token_budget`, a number of tokens or -1 for none of its own. Two
/// of them that name different budgets are refused.
fn budget(fields: &Fields<'_>) -> Result<Option<u32>, ApiError> {
    let mut found: Option<(&str, Option<u32>)> = None;
    for name in ["reasoning_budget_tokens", "thinking_budget_tokens", "thinking_token_budget"] {
        let value = match fields.int(name)? {
            None => continue,
            Some(-1) => None,
            Some(n) => Some(u32::try_from(n).map_err(|_| {
                ApiError::invalid_param(
                    name,
                    format!("{name} must be a number of tokens from 0 on, or -1 for none, got {n}"),
                )
            })?),
        };
        match found {
            Some((first, before)) if before != value => {
                return Err(ApiError::invalid_param(
                    name,
                    format!("{first} and {name} name different budgets: give one"),
                ));
            }
            _ => found = Some((name, value)),
        }
    }
    Ok(found.and_then(|(_, value)| value))
}

/// What a request comes to for its reply.
#[derive(Debug)]
pub(crate) struct Applied {
    /// Sorts the text of the reply into reasoning and content.
    pub splitter: Splitter,
    /// Where the answer of the reply starts: where a rule for it binds.
    pub start: Start,
    /// Whether the chat template frames the reply in named channels (`ChannelFormat`), whatever
    /// the format the reasoning is returned in (`reasoning_format: none` sorts nothing).
    pub channels: bool,
}

/// Applies what `parsed` asks about thinking to its request and returns the
/// splitter for the reply and where its answer starts.
///
/// The variables go into the prompt of a chat request, on top of the ones the
/// engine was started with. `default` is the format the server was started
/// with (`--reasoning-format`).
pub(crate) fn apply(
    parsed: &mut Parsed,
    engine: &dyn Engine,
    default: ReasoningFormat,
) -> Result<Applied, ApiError> {
    let GenerateRequest { model, prompt, structure, .. } = &mut parsed.request;
    let Prompt::Chat { variables, messages, continue_final, .. } = prompt else {
        return Ok(Applied { splitter: Splitter::plain(), start: Start::Reply, channels: false });
    };
    let asked = std::mem::take(&mut parsed.reasoning);
    let format = engine.chat_format(model);
    let thinking = format.as_ref().and_then(|format| format.thinking.as_ref());
    let channels = thinking.is_some_and(|thinking| thinking.channels.is_some());
    if channels && structure.is_some() {
        return Err(ApiError::invalid_param(
            "json_schema",
            "structured output (grammar, json_schema or response_format) is not supported with \
             the channeled chat template of this model: its channel header and separator control \
             tokens cannot be bound by a grammar",
        ));
    }
    let mut plan = plan(&asked, thinking, default)?;
    // A reply that continues the last message goes on where it stands: in its
    // reasoning, when the message is reasoning and no content, else in its
    // content, after the thinking the template closed.
    if *continue_final && let Some(thinking) = thinking {
        let last = messages.last();
        let reasoning = last.and_then(|m| m.reasoning_content.as_deref()).unwrap_or_default();
        let inside = last.is_some_and(|m| m.content.is_empty()) && !reasoning.is_empty();
        let format = asked.format.unwrap_or(default);
        (plan.splitter, plan.start) = if inside {
            let close = thinking.end_tag().to_owned();
            let splitter =
                if format.extracts() { Splitter::continuing(thinking) } else { Splitter::plain() };
            (splitter, Start::AfterReasoning { open: None, close })
        } else {
            (
                if format.extracts() {
                    Splitter::continuing_content(thinking)
                } else {
                    Splitter::plain()
                },
                Start::Reply,
            )
        };
    }
    *variables = plan.variables;
    if let Some(structure) = structure {
        structure.start = plan.start.clone();
    }
    Ok(Applied { splitter: plan.splitter, start: plan.start, channels })
}

/// The level of effort that is the template's default when the template
/// does not know it: what Anthropic's API calls its default, and what OpenAI's
/// clients send to ask for more than the usual.
pub(crate) const DEFAULT_EFFORT: &str = "high";

/// The default level of OpenAI's API, which its clients send when nothing is
/// asked: the template's default when the template does not know it
/// (Qwen4's knows `xhigh`, `high`, `low` and `off`).
const OPENAI_DEFAULT_EFFORT: &str = "medium";

/// The values of `reasoning_effort` that ask the model not to think: OpenAI's
/// `none`, and `off`, the level of Qwen4's template for it. Both switch
/// `enable_thinking` off and do not reach the template as a level: Qwen4's
/// refuses `off` beside `enable_thinking`, which every prompt sets.
pub(crate) const OFF_EFFORTS: [&str; 2] = ["none", "off"];

/// The usual levels of `reasoning_effort`, from the lowest to the highest,
/// as [`ThinkingFormat::refused_efforts`] names them.
const LEVELS: [&str; 6] = ["minimal", "low", "medium", "high", "xhigh", "max"];

/// Whether the template refuses `effort` as a value of `reasoning_effort`.
fn refuses(format: &ThinkingFormat, effort: &str) -> bool {
    format.refused_efforts.iter().any(|refused| refused == effort)
}

/// What a value of `reasoning_effort` comes to for a template.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Effort<'a> {
    /// No thinking: `enable_thinking` off, no level.
    Off,
    /// The template's own default: no level is set.
    TemplateDefault,
    /// A level the template takes, set as the variable.
    Level(&'a str),
}

/// What `effort` comes to for a model whose template declares `thinking`
/// (`None`: the model does not think), or why it is refused:
///
/// - `none` and `off` switch thinking off ([`OFF_EFFORTS`]);
/// - a level the template refuses that is the default of OpenAI's API
///   (`medium`) or of Anthropic's (`high`) is the template's default, as a
///   client that sends its API's default asks for nothing in particular;
/// - any other level the template refuses is refused by name, with the levels
///   it takes.
pub(crate) fn effort<'a>(
    thinking: Option<&ThinkingFormat>,
    effort: &'a str,
) -> Result<Effort<'a>, String> {
    if OFF_EFFORTS.contains(&effort) {
        if let Some(format) = thinking
            && !format.switchable()
        {
            return Err(format!(
                "reasoning_effort '{effort}' asks the model not to think, which the chat \
                 template of this model cannot switch off (it ignores enable_thinking)"
            ));
        }
        return Ok(Effort::Off);
    }
    let Some(format) = thinking.filter(|format| format.effort) else {
        return Err("reasoning_effort is not supported: the chat template of this model does \
                    not use it"
            .to_owned());
    };
    if !refuses(format, effort) {
        return Ok(Effort::Level(effort));
    }
    if effort == DEFAULT_EFFORT || effort == OPENAI_DEFAULT_EFFORT {
        return Ok(Effort::TemplateDefault);
    }
    let taken: Vec<&str> =
        LEVELS.into_iter().filter(|level| !refuses(format, level)).chain(OFF_EFFORTS).collect();
    Err(format!(
        "reasoning_effort '{effort}' is refused by the chat template of this model, which takes {}",
        taken.join(", ")
    ))
}

/// The levels of `reasoning_effort` a template honors, from the lowest to the
/// highest (llama.cpp's `reasoning_effort_levels`): the usual values it does
/// not refuse, and `high`, which is the template's default when it refuses it
/// ([`effort`]). None for a template that does not read an effort.
pub(crate) fn effort_levels(thinking: &ThinkingFormat) -> Vec<&'static str> {
    if !thinking.effort {
        return Vec::new();
    }
    LEVELS
        .into_iter()
        .filter(|level| *level == DEFAULT_EFFORT || !refuses(thinking, level))
        .collect()
}

/// The chat variables of a prompt of the server's own that thinks or not as `on` says (the
/// drafter's measurement at load), by the rule of a client's request that asks only that
/// ([`apply`]): one that does not think takes the level of `--reasoning-effort` out of its
/// prompt, which Qwen4's template refuses beside `enable_thinking` false.
pub(crate) fn thinking_variables(
    on: bool,
    thinking: Option<&ThinkingFormat>,
) -> Vec<(String, Json)> {
    let asked = Asked {
        variables: vec![("enable_thinking".to_owned(), Json::Bool(on))],
        ..Asked::default()
    };
    match plan(&asked, thinking, ReasoningFormat::default()) {
        Ok(plan) => plan.variables,
        // A request of `enable_thinking` alone names nothing a template can refuse.
        Err(_) => asked.variables,
    }
}

/// What a request comes to once the template's thinking is known.
#[derive(Debug)]
struct Plan {
    variables: Vec<(String, Json)>,
    splitter: Splitter,
    /// Where a grammar of the request starts to bind.
    start: Start,
}

fn plan(
    asked: &Asked,
    thinking: Option<&ThinkingFormat>,
    default: ReasoningFormat,
) -> Result<Plan, ApiError> {
    if asked.budget.is_some() && thinking.is_none() {
        return Err(ApiError::invalid_param(
            "reasoning_budget_tokens",
            "a budget of thinking tokens is for a model that thinks: the chat template of this \
             model has no thinking",
        ));
    }
    for (name, set) in [
        ("reasoning_loop_tokens", asked.loop_tokens.is_some()),
        ("reasoning_loop_period", asked.loop_period.is_some()),
        ("reasoning_loop_passages", asked.loop_passages.is_some()),
    ] {
        if set && thinking.is_none() {
            return Err(ApiError::invalid_param(
                name,
                format!(
                    "{name} is for a model that thinks: the chat template of this model has no \
                     thinking"
                ),
            ));
        }
    }
    let mut variables = asked.variables.clone();
    fn set(variables: &mut Vec<(String, Json)>, name: &str, value: Option<Json>) {
        variables.retain(|(known, _)| known != name);
        variables.extend(value.map(|value| (name.to_owned(), value)));
    }
    let reads_effort = thinking.is_some_and(|format| format.effort);
    // The request says whether to think, in the variable or in the effort.
    let mut asks_thinking = asked
        .variables
        .iter()
        .rev()
        .find_map(|(name, value)| (name == "enable_thinking").then_some(value))
        .and_then(|value| match value {
            Json::Bool(on) => Some(*on),
            _ => None,
        });
    // The level the request names: the field, or else the variable of the
    // template, as Qwen4's model card sets it (`chat_template_kwargs`), for a
    // template that reads one. Both are settled by one rule ([`effort`]); the
    // field wins over the variable.
    let variable_effort = asked.variables.iter().rev().find_map(|(name, value)| match value {
        Json::String(level) if name == "reasoning_effort" && reads_effort => Some(level.as_str()),
        _ => None,
    });
    let named = match (asked.effort.as_deref(), variable_effort) {
        (Some(level), _) => Some(("reasoning_effort", level)),
        (None, Some(level)) => Some(("chat_template_kwargs", level)),
        (None, None) => None,
    };
    if let Some((param, level)) = named {
        let settled = effort(thinking, level).map_err(|why| ApiError::invalid_param(param, why))?;
        if reads_effort {
            // What reaches the template is the settled level, set below, or none.
            set(&mut variables, "reasoning_effort", None);
        }
        match settled {
            Effort::Off => asks_thinking = Some(false),
            Effort::TemplateDefault => {}
            // A level asks for thinking: it wins over a start without it
            // (`--reasoning off`, or `--reasoning-effort off`), which Qwen4's
            // template refuses beside a level. A request that turns thinking
            // off itself keeps it off, and the level is dropped below.
            Effort::Level(level) => {
                if asks_thinking.is_none() && thinking.is_some_and(|format| !format.on_by_default) {
                    asks_thinking = Some(true);
                }
                if asks_thinking != Some(false) {
                    set(&mut variables, "reasoning_effort", Some(Json::String(level.to_owned())));
                }
            }
        }
    }
    if let Some(on) = asks_thinking {
        set(&mut variables, "enable_thinking", Some(Json::Bool(on)));
        // A reply without thinking has no level of effort: the level the
        // server was started with (`--reasoning-effort`), or one the request
        // names beside turning thinking off, is for replies that think, and
        // Qwen4's template refuses any level but `off` beside
        // `enable_thinking` false. Null takes the level out of this prompt.
        if !on && reads_effort {
            set(&mut variables, "reasoning_effort", Some(Json::Null));
        }
    }

    let format = asked.format.unwrap_or(default);
    let (splitter, start) = match thinking {
        None => (Splitter::plain(), Start::Reply),
        Some(thinking) => {
            let on = asks_thinking.unwrap_or(thinking.on_by_default);
            let prompt = if on { &thinking.prompt_on } else { &thinking.prompt_off };
            let splitter = if format.extracts() {
                Splitter::extracting(thinking, prompt)
            } else {
                Splitter::raw(prompt)
            };
            (splitter, answer_starts(thinking, prompt))
        }
    };
    Ok(Plan { variables, splitter, start })
}

/// Where the answer of a reply starts, for a prompt that ends with `prompt`
/// (from the opening tag on): llama-server binds a grammar to the text after
/// the reasoning, and so does this server, whatever the format the reasoning
/// is returned in.
///
/// - The prompt has closed the block (thinking is off): the reply is the
///   answer from its first token.
/// - The prompt has opened it: the reply is reasoning until the closing tag.
/// - The prompt wrote no tag: the reply may open the block itself, or answer.
fn answer_starts(thinking: &ThinkingFormat, prompt: &str) -> Start {
    let (open, close) = (thinking.start_tag(), thinking.end_tag());
    if close.is_empty() || (prompt.is_empty() && open.is_empty()) || prompt.contains(close) {
        return Start::Reply;
    }
    Start::AfterReasoning {
        open: prompt.is_empty().then(|| open.to_owned()),
        close: close.to_owned(),
    }
}

/// Text a splitter has sorted: the reasoning and the content of a piece.
#[derive(Debug, Default, PartialEq, Eq)]
pub(crate) struct Split {
    pub reasoning: String,
    pub content: String,
}

impl Split {
    pub fn is_empty(&self) -> bool {
        self.reasoning.is_empty() && self.content.is_empty()
    }
}

/// Sorts the text of a reply into reasoning and content as it comes.
///
/// [`push`](Splitter::push) takes the pieces in order and returns what can be
/// told so far; text that may still turn out to be part of a tag, or white
/// space the template writes around the reasoning, is held back until the
/// next piece decides it. [`finish`](Splitter::finish) returns what is left.
#[derive(Debug, Clone)]
pub(crate) struct Splitter {
    state: State,
    /// Text that has come and has not been sorted.
    buffer: String,
    layout: Layout,
    /// A text that ends the reasoning where it stands and is the first of
    /// the content: the marker that opens a call of a tool.
    marker: Option<String>,
    /// Whether the reasoning so far has been more than white space.
    started: bool,
    finished: bool,
    /// A reply framed in named channels (`ChannelFormat`), which sorts itself.
    channels: Option<channels::ChannelSplitter>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum State {
    /// Everything is content.
    Plain,
    /// The raw text is returned as it is; the first piece is preceded by the
    /// end of the prompt.
    Raw,
    /// The prompt did not open the block: the reply may begin with the tag.
    Lead,
    Reasoning,
    /// The closing tag has come; the white space after it is to be skipped.
    AfterEnd,
    Content,
}

/// The tags and the white space the template writes around the reasoning.
#[derive(Debug, Default, Clone)]
struct Layout {
    start_tag: String,
    after_start: String,
    before_end: String,
    end_tag: String,
    after_end: String,
    /// What precedes the generated text in a raw reply.
    seed: String,
}

impl Splitter {
    /// Everything is content: a request without thinking.
    pub fn plain() -> Self {
        Self::new(State::Plain, Layout::default())
    }

    /// The raw text, preceded by the end of the prompt from the tag on, which
    /// is what llama-server returns when it is not asked to extract.
    pub(crate) fn raw(prompt: &str) -> Self {
        Self::new(State::Raw, Layout { seed: prompt.to_owned(), ..Layout::default() })
    }

    /// Sorts a reply to a prompt that ends with `prompt` (from the opening tag
    /// on) into reasoning and content.
    pub(crate) fn extracting(format: &ThinkingFormat, prompt: &str) -> Self {
        if let Some(channels) = &format.channels {
            return Self::with_channels(channels::ChannelSplitter::extracting(channels));
        }
        let start = format.start.trim_start_matches(is_space);
        let end = format.end.as_str();
        let layout = Layout {
            start_tag: format.start_tag().to_owned(),
            after_start: start[start.trim_end_matches(is_space).len()..].to_owned(),
            before_end: end[..end.len() - end.trim_start_matches(is_space).len()].to_owned(),
            end_tag: format.end_tag().to_owned(),
            after_end: end[end.trim_end_matches(is_space).len()..].to_owned(),
            seed: String::new(),
        };
        let open = !prompt.is_empty() && !prompt.contains(&layout.end_tag);
        Self::new(if open { State::Reasoning } else { State::Lead }, layout)
    }

    /// Sorts a reply that continues reasoning the prompt ends inside: what
    /// comes is reasoning, white space at its start included, until the
    /// closing tag.
    pub(crate) fn continuing(format: &ThinkingFormat) -> Self {
        if let Some(channels) = &format.channels {
            return Self::with_channels(channels::ChannelSplitter::continuing_reasoning(channels));
        }
        let mut splitter = Self::extracting(format, "");
        splitter.state = State::Reasoning;
        splitter.started = true;
        splitter
    }

    /// Sorts a reply that continues the answer of a channel template: the
    /// channel's end markers are layout, the body is content.
    pub(crate) fn continuing_content(format: &ThinkingFormat) -> Self {
        match &format.channels {
            Some(channels) => {
                Self::with_channels(channels::ChannelSplitter::continuing_content(channels))
            }
            None => Self::plain(),
        }
    }

    fn with_channels(channels: channels::ChannelSplitter) -> Self {
        let mut splitter = Self::new(State::Plain, Layout::default());
        splitter.channels = Some(channels);
        splitter
    }

    fn new(state: State, layout: Layout) -> Self {
        Self {
            state,
            buffer: String::new(),
            layout,
            marker: None,
            started: false,
            finished: false,
            channels: None,
        }
    }

    /// The same splitter for a reply whose reasoning ends at `marker` too,
    /// when the marker comes before the closing tag: the text before it is
    /// the reasoning, less the white space between the two, and the content
    /// starts with the marker. An empty marker ends nothing.
    pub fn ends_at(mut self, marker: &str) -> Self {
        match self.channels.take() {
            // A channel names the recipient of each message, so the marker does not end the
            // reasoning; only one that ends a message of content is dropped.
            Some(channels) => self.channels = Some(channels.dropping(marker)),
            None => self.marker = (!marker.is_empty()).then(|| marker.to_owned()),
        }
        self
    }

    /// Takes the next piece of the reply.
    pub fn push(&mut self, text: &str) -> Split {
        if let Some(channels) = &mut self.channels {
            return channels.push(text);
        }
        self.buffer.push_str(text);
        self.sort()
    }

    /// Takes the end of the reply: what was held back is sorted as it is.
    pub fn finish(&mut self) -> Split {
        if let Some(channels) = &mut self.channels {
            return channels.finish();
        }
        self.finished = true;
        self.sort()
    }

    fn sort(&mut self) -> Split {
        let mut split = Split::default();
        loop {
            match self.state {
                State::Plain | State::Content => {
                    split.content.push_str(&std::mem::take(&mut self.buffer));
                    return split;
                }
                State::Raw => {
                    split.content.push_str(&std::mem::take(&mut self.layout.seed));
                    split.content.push_str(&std::mem::take(&mut self.buffer));
                    return split;
                }
                State::Lead => {
                    if !self.lead() {
                        return split;
                    }
                }
                State::Reasoning => {
                    if !self.reasoning(&mut split) {
                        return split;
                    }
                }
                State::AfterEnd => {
                    let Some(skip) = skip(&self.buffer, &self.layout.after_end, self.finished)
                    else {
                        return split;
                    };
                    self.buffer.drain(..skip);
                    self.state = State::Content;
                }
            }
        }
    }

    /// The start of the reply: the tag, or the first text of the content.
    /// White space a model writes before the tag is layout, as the runtime
    /// takes it. False when more text is needed to tell.
    fn lead(&mut self) -> bool {
        let tag = &self.layout.start_tag;
        let text = self.buffer.trim_start_matches(is_space);
        if let Some(rest) = text.strip_prefix(tag.as_str()) {
            let Some(skip) = skip(rest, &self.layout.after_start, self.finished) else {
                return false;
            };
            self.buffer.drain(..self.buffer.len() - rest.len() + skip);
            self.state = State::Reasoning;
            true
        } else if !self.finished && tag.starts_with(text) {
            // Nothing but white space so far, or the start of the tag.
            false
        } else {
            self.state = State::Content;
            true
        }
    }

    /// The reasoning: up to the closing tag, or up to the marker if that
    /// comes first. False when more text is needed.
    fn reasoning(&mut self, split: &mut Split) -> bool {
        let (end_tag, before_end) = (&self.layout.end_tag, &self.layout.before_end);
        let closed = self.buffer.find(end_tag.as_str());
        let marked = self.marker.as_deref().and_then(|marker| self.buffer.find(marker));
        if let Some(at) = marked.filter(|at| closed.is_none_or(|closed| *at < closed)) {
            // The white space before the marker is layout, as it is between
            // the content and a call.
            let reasoning = self.buffer[..at].trim_end_matches(is_space).len();
            self.emit(split, reasoning, true);
            self.buffer.drain(..at - reasoning);
            self.state = State::Content;
            return true;
        }
        if let Some(at) = closed {
            // The white space the template writes before the tag is not the
            // reasoning's.
            let before = &self.buffer[..at];
            let reasoning = before.strip_suffix(before_end.as_str()).map_or(at, str::len);
            let tag_ends = at + end_tag.len() - reasoning;
            self.emit(split, reasoning, true);
            self.buffer.drain(..tag_ends);
            self.state = State::AfterEnd;
            return true;
        }
        // The end of the text may be the start of what ends the reasoning:
        // of the tag with the white space the template writes before it, or
        // of the marker with any white space before it.
        let held = if self.finished {
            0
        } else {
            let with_space = format!("{before_end}{end_tag}");
            let tag = partial_suffix(&self.buffer, end_tag)
                .max(partial_suffix(&self.buffer, &with_space));
            let marker = self.marker.as_deref().map_or(0, |marker| {
                let before = self.buffer.len() - partial_suffix(&self.buffer, marker);
                self.buffer.len() - self.buffer[..before].trim_end_matches(is_space).len()
            });
            tag.max(marker)
        };
        let ready = self.buffer.len() - held;
        self.emit(split, ready, self.finished);
        false
    }

    /// Moves the first `len` bytes of the buffer to the reasoning of `split`,
    /// except white space that comes before any other reasoning: it is kept
    /// until a character that is not white space follows, or dropped when
    /// `last` says no more is coming. A reply that thinks of nothing has no
    /// reasoning.
    fn emit(&mut self, split: &mut Split, len: usize, last: bool) {
        let piece = &self.buffer[..len];
        if !self.started && piece.chars().all(is_space) {
            if last {
                self.buffer.drain(..len);
            }
            return;
        }
        self.started = true;
        split.reasoning.push_str(piece);
        self.buffer.drain(..len);
    }
}

/// How much of the start of `text` is the white space of `layout`, which
/// the template writes after a tag. Each character of the layout is matched
/// if it comes next and passed over if it does not, as an optional character
/// is. `None` when `text` ends before the layout is decided and more may come.
fn skip(text: &str, layout: &str, finished: bool) -> Option<usize> {
    let mut at = 0;
    for expected in layout.chars() {
        match text[at..].chars().next() {
            Some(c) if c == expected => at += c.len_utf8(),
            Some(_) => {}
            None if finished => break,
            None => return None,
        }
    }
    Some(at)
}

#[cfg(test)]
pub(crate) mod templates;
#[cfg(test)]
mod tests;
