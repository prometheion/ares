//! The chat template of a model as the front end needs to know it, the
//! variables a request adds to it, and the way from a request's prompt to the
//! model's tokens, for the architectures that share the Qwen chat template and
//! tokenizer.

use std::sync::Arc;

use ares_api::{ChatFormat, EngineError, ModelCard, Prompt, Role, ThinkingFormat};
use ares_api::{Json, Tool};
use ares_runtime::{Boundary, EncodedPrompt, ImageInput, ImageSpan, Vision};
use ares_tokenizer::{ChatOptions, ControlTexts, EncodeOptions, Message, Tokenizer};

use crate::vision::{Markers, Projector, QWEN3VL_MARKERS};

/// What a model on devices is to the text of a request, the same for every
/// architecture: its name and context, its tokenizer and how its chat
/// prompts are rendered, and the projector images are read through. The
/// models' [`ares_runtime::Model`] impls take their text half from it.
pub(crate) struct ModelText {
    pub name: String,
    /// The longest sequence the model is served with.
    pub context: u32,
    /// When the model was set up, in seconds since the Unix epoch.
    pub created: u64,
    pub tokenizer: Tokenizer,
    /// How chat prompts are rendered, and what the template declares with
    /// them.
    pub chat: ChatOptions,
    pub format: ChatFormat,
    /// The projector images are read through, and the device part that runs
    /// its tower.
    pub projector: Option<(Arc<Projector>, usize)>,
    /// The values of a row of the model, which an image's rows must have.
    pub width: u32,
    /// The control tokens of the tags `format` names (Qwen4's thinking and tool call tags):
    /// written into a reply as their text, which the front end reads them by.
    preserved: Vec<u32>,
    /// The tags of the format that count as tokens in an answer sent back, for the
    /// template without tools and with tools.
    history: Vec<u32>,
    history_tools: Vec<u32>,
}

impl ModelText {
    /// The text half of the model `name`, served with `context` cells, rows of
    /// `width` values, its chat prompts rendered with the default options.
    pub(crate) fn new(name: String, context: u32, tokenizer: Tokenizer, width: u32) -> Self {
        let created = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |since| since.as_secs());
        let chat = ChatOptions::default();
        let format = chat_format(&tokenizer, &chat);
        let preserved = preserved_tags(&tokenizer, &format);
        let history = history_tags_for(&tokenizer, &format, &chat, false);
        let history_tools = history_tags_for(&tokenizer, &format, &chat, true);
        Self {
            name,
            context,
            created,
            tokenizer,
            chat,
            format,
            projector: None,
            width,
            preserved,
            history,
            history_tools,
        }
    }

    /// Renders chat prompts with `options`: whether the model thinks, and
    /// the variables a server passes to the chat template.
    pub(crate) fn set_chat_options(&mut self, options: ChatOptions) {
        self.format = chat_format(&self.tokenizer, &options);
        self.preserved = preserved_tags(&self.tokenizer, &self.format);
        self.history = history_tags_for(&self.tokenizer, &self.format, &options, false);
        self.history_tools = history_tags_for(&self.tokenizer, &self.format, &options, true);
        self.chat = options;
    }

    /// Reads images through `projector`, whose tower runs on device part
    /// `device` of `devices`; why not when its rows are not the model's width
    /// or the part is none.
    pub(crate) fn set_projector(
        &mut self,
        projector: Arc<Projector>,
        device: usize,
        devices: usize,
    ) -> Result<(), String> {
        if projector.n_out() != self.width {
            return Err(format!(
                "its rows have {} values and the model's have {}",
                projector.n_out(),
                self.width
            ));
        }
        if device >= devices {
            return Err(format!("its tower is to run on part {device} of {devices}"));
        }
        self.projector = Some((projector, device));
        Ok(())
    }

    /// The token a chat writes for every cell of an image: the projector's, Qwen's without one.
    pub(crate) fn image_pad(&self) -> Option<u32> {
        let markers = self.projector().map_or(QWEN3VL_MARKERS, |p| p.markers());
        self.tokenizer.special_token_id(markers.pad)
    }

    pub(crate) fn projector(&self) -> Option<&Arc<Projector>> {
        self.projector.as_ref().map(|(p, _)| p)
    }

    pub(crate) fn card(&self) -> ModelCard {
        ModelCard { id: self.name.clone(), context_length: self.context, created: self.created }
    }

    pub(crate) fn ends(&self, token: u32) -> bool {
        self.tokenizer.is_end_of_generation(token)
    }

    fn history(&self, prompt: &Prompt) -> &[u32] {
        match prompt {
            Prompt::Chat { tools, .. } if !tools.is_empty() => &self.history_tools,
            _ => &self.history,
        }
    }

    pub(crate) fn encode(&self, prompt: &Prompt) -> Result<Vec<u32>, EngineError> {
        encode_prompt(
            &self.tokenizer,
            &self.chat,
            Some(self.history(prompt)),
            self.projector(),
            None,
            prompt,
            false,
        )
        .map(|encoded| encoded.tokens)
    }

    /// The prompt as the engine runs it; one whose images alone are `limit` tokens or more is
    /// refused before an image is prepared.
    pub(crate) fn encode_with_boundaries(
        &self,
        prompt: &Prompt,
        limit: u32,
    ) -> Result<EncodedPrompt, EngineError> {
        encode_prompt(
            &self.tokenizer,
            &self.chat,
            Some(self.history(prompt)),
            self.projector(),
            Some(limit),
            prompt,
            true,
        )
    }

    pub(crate) fn vision(&self) -> Option<Vision> {
        self.projector.as_ref().map(|(projector, device)| Vision {
            width: self.width,
            max_rows: projector.rows().1 as u32,
            device: *device,
            units: projector.units(),
        })
    }

    pub(crate) fn piece(&self, token: u32, text: &mut Vec<u8>) {
        if self.preserved.contains(&token) {
            text.extend_from_slice(self.tokenizer.piece(token, true).unwrap_or_default());
            return;
        }
        piece(&self.tokenizer, token, text);
    }

    /// The page-locked host memory the projector keeps.
    pub(crate) fn pinned_ram(&self) -> u64 {
        self.projector().map_or(0, |p| p.pinned_bytes())
    }
}

/// What the chat template of `tokenizer` declares when it is rendered with
/// `chat`, the options the server started the model with.
///
/// The template is read, not the name of the model: the tags that mark the
/// thinking, how the end of the prompt opens or closes the block, whether
/// the template reads `reasoning_effort`, and the tags it writes the calls of
/// tools with. Whether the model thinks when a request does not say is the
/// template's default with `chat` applied.
pub fn chat_format(tokenizer: &Tokenizer, chat: &ChatOptions) -> ChatFormat {
    // A template the server was started with takes the place of the file's.
    let (thinking, tools, system_first) = match &chat.template {
        Some(template) => {
            (template.thinking_format(), template.tool_format(), template.system_first())
        }
        None => (tokenizer.thinking_format(), tokenizer.tool_format(), tokenizer.system_first()),
    };
    ChatFormat {
        thinking: thinking.map(|format| thinking_format(format, chat)),
        tools,
        system_first,
    }
}

/// The thinking a template declares, `format`, for a model rendered with
/// `chat`: whether the model thinks when a request does not say is what the
/// variables of `chat` say.
pub fn thinking_format(format: ThinkingFormat, chat: &ChatOptions) -> ThinkingFormat {
    let on_by_default =
        match chat.variables.iter().rev().find(|(name, _)| name == "enable_thinking") {
            Some((_, Json::Bool(on))) => *on,
            _ => chat.enable_thinking,
        };
    ThinkingFormat { on_by_default, ..format }
}

/// `chat` with the variables of a request on top: a request's variable wins
/// over one of the same name that the server set.
pub fn with_variables(chat: &ChatOptions, variables: &[(String, Json)]) -> ChatOptions {
    let mut options = chat.clone();
    for (name, value) in variables {
        options.variables.retain(|(known, _)| known != name);
        options.variables.push((name.clone(), value.clone()));
    }
    options
}

/// The tokens of `prompt`: plain text as it is, a conversation through the
/// chat template of the model file with the variables of the request on top of
/// `chat`. An image takes as many cells as it has rows, by the size rule of
/// `projector`, without being resized.
#[cfg(test)]
pub(crate) fn encode(
    tokenizer: &Tokenizer,
    chat: &ChatOptions,
    projector: Option<&Arc<Projector>>,
    prompt: &Prompt,
) -> Result<Vec<u32>, EngineError> {
    encode_prompt(tokenizer, chat, None, projector, None, prompt, false)
        .map(|encoded| encoded.tokens)
}

/// The tokens of `prompt` as [`encode`] gives them, for a conversation the
/// places where its parts end ([`Boundary`]), read off the chat template
/// itself (see [`boundaries`]), and its images as the tower takes them.
#[cfg(test)]
pub(crate) fn encode_with_boundaries(
    tokenizer: &Tokenizer,
    chat: &ChatOptions,
    projector: Option<&Arc<Projector>>,
    prompt: &Prompt,
) -> Result<EncodedPrompt, EngineError> {
    encode_prompt(tokenizer, chat, None, projector, None, prompt, true)
}

/// The character of the private use area (another one than [`MARK`]'s and
/// [`BOUNDARY`]'s) that is in the mark of an image: no text of a request with
/// images has it (one that does is refused).
const IMAGE: char = '\u{f8fd}';

/// How the mark of an image starts and ends. It is the form of llama-server's
/// media marker, `<__media_...__>`: a template may look for it in the text of a
/// message, as the one in Mistral 5 Nano's GGUF does, to put an image where the
/// model was trained to find it.
const IMAGE_OPEN: &str = "<__media_";
const IMAGE_CLOSE: &str = "__>";

/// What stands for image `number` of the conversation in a message's text while
/// the template renders it. The number tells the images apart where a template
/// writes messages in another order than they came in (the results of tools).
fn image_mark(number: usize) -> String {
    format!("{IMAGE_OPEN}{IMAGE}{number}{IMAGE_CLOSE}")
}

/// The mark of an image found in a text ([`image_mark`]), with the marks of
/// boundaries [`marked`] put inside it.
struct ImageMark<'a> {
    at: std::ops::Range<usize>,
    number: usize,
    front: &'a str,
    back: &'a str,
}

/// The marks of boundaries `text` starts with, as their bytes.
fn boundary_marks(text: &str) -> usize {
    let mut at = 0;
    while let Some(rest) = text[at..].strip_prefix(BOUNDARY) {
        let Some(end) = rest.find(BOUNDARY) else { break };
        at += end + 2 * BOUNDARY.len_utf8();
    }
    at
}

/// The marks of images in `text`, first to last.
fn image_marks(text: &str) -> Vec<ImageMark<'_>> {
    let found = text.match_indices(IMAGE_OPEN).filter_map(|(at, open)| {
        let inside = &text[at + open.len()..];
        let (front, rest) = inside.split_at(boundary_marks(inside));
        let rest = rest.strip_prefix(IMAGE)?;
        let digits = rest.len() - rest.trim_start_matches(|c: char| c.is_ascii_digit()).len();
        let (number, rest) = rest.split_at(digits);
        let (back, rest) = rest.split_at(boundary_marks(rest));
        let rest = rest.strip_prefix(IMAGE_CLOSE)?;
        let at = at..text.len() - rest.len();
        Some(ImageMark { at, number: number.parse().ok()?, front, back })
    });
    found.collect()
}

/// `text` with `markers` for every mark of an image, the marks of boundaries
/// inside it before and behind them.
fn with_markers(text: &str, markers: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut from = 0;
    for mark in image_marks(text) {
        out.extend([&text[from..mark.at.start], mark.front, markers, mark.back]);
        from = mark.at.end;
    }
    out.push_str(&text[from..]);
    out
}

/// A message's text with a mark at the place of each of its images, numbered
/// from `first` on.
fn with_image_marks(message: &ares_api::Message, first: usize) -> Result<String, EngineError> {
    let mut text = String::with_capacity(message.content.len() + message.images.len() * 20);
    let mut from = 0;
    for (i, image) in message.images.iter().enumerate() {
        let at = image.at.min(message.content.len());
        if at < from || !message.content.is_char_boundary(at) {
            return Err(EngineError::InvalidRequest(
                "the images of a message are not in the order of its text".into(),
            ));
        }
        text.push_str(&message.content[from..at]);
        text.push_str(&image_mark(first + i));
        from = at;
    }
    text.push_str(&message.content[from..]);
    Ok(text)
}

/// An image of a conversation as its prompt takes it: its merged cells across
/// and down, its rows, and what the tower takes where the prompt is to run.
struct PromptImage {
    grid: (u32, u32),
    rows: u32,
    input: Option<Arc<ImageInput>>,
}

/// The tokens of a rendering with a mark ([`image_mark`]) at each image: the
/// text between the images tokenized piece by piece, as llama.cpp's `mtmd`
/// does, and for each image the projector's start marker, a pad token per row
/// (its break token between two lines, where the kind has one) and its end
/// marker ([`Markers`]). Also
/// the tokens with one pad per image (whose text is the rendering with the
/// markers in place of the marks) and where each such pad is, for the
/// boundaries.
struct WithImages {
    tokens: Vec<u32>,
    spans: Vec<ImageSpan>,
    single: Vec<u32>,
    pads: Vec<(usize, u32)>,
}

fn tokens_with_images(
    tokenizer: &Tokenizer,
    text: &str,
    images: &[PromptImage],
    markers: Markers,
    plain_breaks: &[usize],
    guarded: &ControlTexts,
) -> Result<WithImages, EngineError> {
    let id = |text: &str| {
        tokenizer.special_token_id(text).ok_or_else(|| {
            EngineError::InvalidRequest(format!(
                "the model's vocabulary has no token {text}, which marks an image"
            ))
        })
    };
    let start = if markers.start.is_empty() { None } else { Some(id(markers.start)?) };
    let pad = id(markers.pad)?;
    let end = id(markers.end)?;
    let break_token = markers.break_row.map(id).transpose()?;
    let marks = image_marks(text);
    let mut written = vec![0u32; images.len()];
    for mark in &marks {
        if let Some(times) = written.get_mut(mark.number) {
            *times += 1;
        }
    }
    if marks.len() != images.len() || written.iter().any(|times| *times != 1) {
        return Err(EngineError::InvalidRequest(
            "the chat template does not write every image of the conversation once".into(),
        ));
    }
    let mut out =
        WithImages { tokens: Vec::new(), spans: Vec::new(), single: Vec::new(), pads: Vec::new() };
    let mut offset = 0usize;
    for i in 0..=marks.len() {
        let mark = marks.get(i);
        let end_at = mark.map_or(text.len(), |mark| mark.at.start);
        let options = EncodeOptions { add_special: i == 0, parse_special: true };
        let local_breaks: Vec<usize> = plain_breaks
            .iter()
            .filter(|at| **at >= offset && **at <= end_at)
            .map(|at| at - offset)
            .collect();
        let piece = &text[offset..end_at];
        let mut piece = if local_breaks.is_empty() {
            tokenizer.encode(piece, options)
        } else {
            tokenizer.encode_with_plain_breaks(piece, options, &local_breaks, guarded)
        };
        if i == 0 {
            without_added_bos(tokenizer, &mut piece);
        }
        out.tokens.extend_from_slice(&piece);
        out.single.extend_from_slice(&piece);
        let Some(mark) = mark else { break };
        offset = mark.at.end;
        let image = &images[mark.number];
        out.tokens.extend(start);
        if let Some(input) = &image.input {
            out.spans.push(ImageSpan { first: out.tokens.len() as u32, image: input.clone() });
        }
        match break_token {
            Some(break_token) => {
                let (nx, ny) = image.grid;
                for line in 0..ny {
                    out.tokens.extend(std::iter::repeat_n(pad, nx as usize));
                    if line + 1 < ny {
                        out.tokens.push(break_token);
                    }
                }
            }
            None => out.tokens.extend(std::iter::repeat_n(pad, image.rows as usize)),
        }
        out.tokens.push(end);
        out.single.extend(start);
        out.pads.push((out.single.len(), image.rows));
        out.single.extend([pad, end]);
    }
    Ok(out)
}

/// Drops a beginning-of-text token the tokenizer added when the rendered chat text already
/// starts with it (Muse Glimmer's template writes `bos_token` itself).
fn without_added_bos(tokenizer: &Tokenizer, tokens: &mut Vec<u32>) {
    let Some(bos) = tokenizer.special_tokens().bos else { return };
    if tokenizer.adds_bos() && tokens.len() >= 2 && tokens[0] == bos && tokens[1] == bos {
        tokens.remove(0);
    }
}

/// The private-use characters that can break a control-token spelling. The three above the
/// last one mark images, boundaries and continued text.
const BREAK_FIRST: u32 = 0xE000;
const BREAK_LAST: u32 = 0xF8FC;
const BREAK_COUNT: usize = (BREAK_LAST - BREAK_FIRST + 1) as usize;

fn mark_break_candidate(code: u32, taken: &mut [bool]) {
    if (BREAK_FIRST..=BREAK_LAST).contains(&code) {
        taken[(code - BREAK_FIRST) as usize] = true;
    }
}

fn mark_break_candidates_in_text(text: &str, taken: &mut [bool]) {
    for c in text.chars() {
        mark_break_candidate(c as u32, taken);
    }
}

/// Every text of `json`, its keys among them.
fn texts_of_json(json: &Json, seen: &mut dyn FnMut(&str)) {
    match json {
        Json::String(text) => seen(text),
        Json::Array(items) => items.iter().for_each(|item| texts_of_json(item, seen)),
        Json::Object(pairs) => {
            for (key, value) in pairs {
                seen(key);
                texts_of_json(value, seen);
            }
        }
        _ => {}
    }
}

/// Every text of a request that a template may write: the messages with their names, ids,
/// reasoning and calls, the tools, and the variables of `options`.
fn outside_texts(
    options: &ChatOptions,
    messages: &[ares_api::Message],
    tools: &[Tool],
    seen: &mut dyn FnMut(&str),
) {
    for message in messages {
        seen(&message.content);
        for text in [&message.name, &message.tool_call_id, &message.reasoning_content] {
            text.iter().for_each(|text| seen(text));
        }
        for call in &message.tool_calls {
            call.id.iter().for_each(|id| seen(id));
            seen(&call.name);
            texts_of_json(&call.arguments, seen);
        }
    }
    for tool in tools {
        seen(&tool.name);
        seen(&tool.description);
        texts_of_json(&tool.parameters, seen);
    }
    for (name, value) in &options.variables {
        seen(name);
        texts_of_json(value, seen);
    }
}

/// A private-use character that occurs nowhere in the request nor in a chat
/// template, or an error when every one is taken.
fn choose_break_char(
    tokenizer: &Tokenizer,
    options: &ChatOptions,
    messages: &[ares_api::Message],
    tools: &[Tool],
) -> Result<char, EngineError> {
    let mut taken = [false; BREAK_COUNT];
    if let Some(template) = &options.template {
        mark_break_candidates_in_text(template.source(), &mut taken);
    }
    for source in tokenizer.chat_template_sources() {
        mark_break_candidates_in_text(source, &mut taken);
    }
    outside_texts(options, messages, tools, &mut |text| {
        mark_break_candidates_in_text(text, &mut taken);
    });
    taken
        .iter()
        .position(|used| !*used)
        .map(|at| char::from_u32(BREAK_FIRST + at as u32).expect("a private-use character"))
        .ok_or_else(|| {
            EngineError::InvalidRequest(
                "the request holds every private-use character this server marks control-token \
                 text with"
                    .into(),
            )
        })
}

// Where and how a guarded token spelled in outside text is kept from becoming one.
//
// A break is placed before the last character of every spelling of a guarded token,
// and wherever a template can join text into one: at the start of a trimmed core
// that is a proper suffix of a token, at the end of a trimmed core that is a
// proper prefix of a token, and at the end of a whole trimmed core that is a
// middle part whose missing ends hold no letter or digit. Trimming uses the
// template's own white space (`is_template_space`), as its `trim` filter does.
//
// The rule's aim is that every guarded token found in the rendered text lies wholly
// in text the template wrote. A guarded token that touches an outside
// string crosses a break, which lies strictly inside it; the tokenizer cuts no
// guarded token that spans a gap, so only whole tokens the template
// wrote remain. An unguarded user-defined token is cut as before. The rule covers
// templates that write outside text whole or trimmed.

/// Takes out the break characters of a rendering and returns the places in the
/// remaining text where they stood.
fn strip_breaks(text: String, ch: char) -> (String, Vec<usize>) {
    let mut out = String::with_capacity(text.len());
    let mut positions = Vec::new();
    let mut last = 0usize;
    for (at, _) in text.match_indices(ch) {
        out.push_str(&text[last..at]);
        let place = out.len();
        if positions.last() != Some(&place) {
            positions.push(place);
        }
        last = at + ch.len_utf8();
    }
    out.push_str(&text[last..]);
    (out, positions)
}

fn insert_at(text: &mut String, positions: &[usize], ch: char) -> bool {
    if positions.is_empty() {
        return false;
    }
    let mut out = String::with_capacity(text.len() + positions.len() * ch.len_utf8());
    let mut last = 0;
    for &at in positions {
        out.push_str(&text[last..at]);
        out.push(ch);
        last = at;
    }
    out.push_str(&text[last..]);
    *text = out;
    true
}

fn ensure_break_char(
    tokenizer: &Tokenizer,
    options: &ChatOptions,
    messages: &[ares_api::Message],
    tools: &[Tool],
    ch: &mut Option<char>,
) -> Result<char, EngineError> {
    if let Some(ch) = *ch {
        return Ok(ch);
    }
    let chosen = choose_break_char(tokenizer, options, messages, tools)?;
    *ch = Some(chosen);
    Ok(chosen)
}

fn apply_breaks(
    tokenizer: &Tokenizer,
    options: &ChatOptions,
    messages: &[ares_api::Message],
    tools: &[Tool],
    ch: &mut Option<char>,
    text: &mut String,
    positions: &[usize],
) -> Result<bool, EngineError> {
    if positions.is_empty() {
        return Ok(false);
    }
    let chosen = ensure_break_char(tokenizer, options, messages, tools, ch)?;
    Ok(insert_at(text, positions, chosen))
}

fn scan_json_positions(
    json: &Json,
    plan: &mut Vec<Vec<usize>>,
    positions: &mut impl FnMut(&str) -> Vec<usize>,
) -> bool {
    match json {
        Json::String(text) => {
            let found = positions(text);
            let any = !found.is_empty();
            plan.push(found);
            any
        }
        Json::Array(items) => {
            let mut any = false;
            for item in items {
                any |= scan_json_positions(item, plan, positions);
            }
            any
        }
        Json::Object(pairs) => {
            let mut any = false;
            for (key, value) in pairs {
                let found = positions(key);
                any |= !found.is_empty();
                plan.push(found);
                any |= scan_json_positions(value, plan, positions);
            }
            any
        }
        _ => false,
    }
}

fn apply_json_positions(
    json: &mut Json,
    plan: &mut impl Iterator<Item = Vec<usize>>,
    ch: char,
) -> bool {
    match json {
        Json::String(text) => {
            let found = plan.next().expect("a planned string");
            insert_at(text, &found, ch)
        }
        Json::Array(items) => {
            let mut changed = false;
            for item in items {
                changed |= apply_json_positions(item, plan, ch);
            }
            changed
        }
        Json::Object(pairs) => {
            let mut changed = false;
            for (key, value) in pairs {
                let found = plan.next().expect("a planned key");
                changed |= insert_at(key, &found, ch);
                changed |= apply_json_positions(value, plan, ch);
            }
            changed
        }
        _ => false,
    }
}

/// The assistant's text and reasoning are broken with every guarded token except the
/// tokens a reply keeps (`history_tags`), which were tokens when the model wrote them.
/// These are the guarded user-defined tokens, which a reply always writes, and the control
/// tokens that are tags of the format (`preserved_tags`). A spelling in history of
/// any other guarded token was generated as plain tokens; reading it so also matches
/// the prompt cache. In a format of channels none is kept.
fn history_tags(tokenizer: &Tokenizer, format: &ChatFormat, guarded: &ControlTexts) -> Vec<u32> {
    // A channel's markers are the template's to write, in an answer too.
    if format.thinking.as_ref().is_some_and(|thinking| thinking.channels.is_some()) {
        return Vec::new();
    }
    let mut ids = preserved_tags(tokenizer, format);
    for &id in guarded.ids() {
        if tokenizer.kind(id) == Some(ares_tokenizer::TokenKind::UserDefined) {
            ids.push(id);
        }
    }
    ids.sort_unstable();
    ids.dedup();
    ids
}

fn history_tags_for(
    tokenizer: &Tokenizer,
    format: &ChatFormat,
    chat: &ChatOptions,
    tools: bool,
) -> Vec<u32> {
    let probe = [Tool::new("probe")];
    let probe: &[Tool] = if tools { &probe[..] } else { &[] };
    let empty = ControlTexts::default();
    let guarded =
        tokenizer.chat_template(probe, chat).ok().map_or(&empty, |template| template.guarded());
    history_tags(tokenizer, format, guarded)
}

/// The places of the breaks in the assistant's text or reasoning, but for the tags of
/// [`history_tags`].
fn assistant_positions(
    tokenizer: &Tokenizer,
    chat: &ChatOptions,
    guarded: &ControlTexts,
    text: &str,
    preserved: &mut Option<Vec<u32>>,
) -> Vec<usize> {
    if let Some(kept) = preserved.as_deref() {
        return tokenizer.control_break_positions(text, kept, guarded);
    }
    let quick = tokenizer.control_break_positions(text, &[], guarded);
    if quick.is_empty() {
        return quick;
    }
    let kept = history_tags(tokenizer, &chat_format(tokenizer, chat), guarded);
    let empty = kept.is_empty();
    *preserved = Some(kept);
    if empty {
        return quick;
    }
    tokenizer.control_break_positions(text, preserved.as_deref().expect("set above"), guarded)
}

fn encode_prompt(
    tokenizer: &Tokenizer,
    chat: &ChatOptions,
    preserved_arg: Option<&[u32]>,
    projector: Option<&Arc<Projector>>,
    limit: Option<u32>,
    prompt: &Prompt,
    with_boundaries: bool,
) -> Result<EncodedPrompt, EngineError> {
    match prompt {
        // The text of a control token (`<|im_start|>`) is that token, as
        // llama-server reads the prompt of a completion and of `/tokenize`:
        // a text prompt is the whole prompt, written by the client.
        Prompt::Text(text) => Ok(EncodedPrompt {
            tokens: tokenizer
                .encode(text, EncodeOptions { add_special: true, parse_special: true }),
            ..EncodedPrompt::default()
        }),
        Prompt::Chat { messages, tools, variables, continue_final } => {
            // The images, in the order of the conversation, with their rows by the size
            // rule; prepared and named when they are to run.
            let all: Vec<&ares_api::Image> = messages.iter().flat_map(|m| &m.images).collect();
            if !all.is_empty() && projector.is_none() {
                return Err(EngineError::InvalidRequest(
                    "image input needs a projector, and this model was loaded without one \
                     (--mmproj)"
                        .into(),
                ));
            }
            if messages.iter().any(|m| m.role == Role::System && !m.images.is_empty()) {
                return Err(EngineError::InvalidRequest(
                    "a system message cannot hold images".into(),
                ));
            }
            let mut options = with_variables(chat, variables);
            if !all.is_empty() {
                let mut marked = false;
                outside_texts(&options, messages, tools, &mut |text| {
                    marked |= text.contains(IMAGE);
                });
                if marked {
                    return Err(EngineError::InvalidRequest(
                        "the request holds a character this server marks the places of images with"
                            .into(),
                    ));
                }
            }
            let image_error =
                |e: crate::vision::Error| EngineError::InvalidRequest(format!("an image: {e}"));
            let mut images: Vec<PromptImage> = Vec::with_capacity(all.len());
            for image in &all {
                let projector = projector.expect("checked above");
                let grid = projector.grid(image.width, image.height).map_err(image_error)?;
                let rows = projector.rows_of_grid(grid.0, grid.1);
                images.push(PromptImage { grid, rows, input: None });
            }
            if with_boundaries {
                // A prompt whose images alone do not fit is refused before one is prepared.
                let rows: u64 = images.iter().map(|image| u64::from(image.rows)).sum();
                if let Some(limit) = limit.filter(|limit| rows >= u64::from(*limit)) {
                    let counted = encode_prompt(
                        tokenizer,
                        chat,
                        preserved_arg,
                        projector,
                        None,
                        prompt,
                        false,
                    )?;
                    return Err(EngineError::ContextOverflow {
                        prompt_tokens: u32::try_from(counted.tokens.len()).unwrap_or(u32::MAX),
                        limit,
                    });
                }
                for (prompt_image, image) in images.iter_mut().zip(&all) {
                    let input = projector
                        .expect("checked above")
                        .prepare(&image.pixels, image.width, image.height)
                        .map_err(image_error)?;
                    debug_assert_eq!(input.rows(), prompt_image.rows);
                    prompt_image.input = Some(Arc::new(input));
                }
            }
            let guarded = tokenizer.chat_template(tools, &options).ok().map_or_else(
                || Arc::new(ControlTexts::default()),
                |template| template.guarded_arc(),
            );
            let mut preserved = preserved_arg.map(<[u32]>::to_vec);
            let mut ch: Option<char> = None;
            let mut changed = false;
            let mut tools_owned: Option<Vec<Tool>> = None;
            let mut prepared_messages: Vec<Message> = Vec::with_capacity(messages.len());
            let mut marked_images = 0;
            for m in messages {
                let role = match m.role {
                    Role::System => "system",
                    Role::User => "user",
                    Role::Assistant => "assistant",
                    Role::Tool => "tool",
                };
                let content = match m.images.is_empty() {
                    true => m.content.clone(),
                    false => with_image_marks(m, marked_images)?,
                };
                marked_images += m.images.len();
                let mut message = Message::new(role, content);
                message.name = m.name.clone().unwrap_or_default();
                message.tool_call_id = m.tool_call_id.clone().unwrap_or_default();
                message.reasoning_content = m.reasoning_content.clone().unwrap_or_default();
                if m.role == Role::Assistant {
                    // A reply keeps every guarded user-defined token as its text and the
                    // control tokens that are tags of its format (`history_tags`); every
                    // other guarded token in history was generated as plain tokens.
                    // Breaking it also matches the prompt cache.
                    let positions = assistant_positions(
                        tokenizer,
                        chat,
                        &guarded,
                        &message.content,
                        &mut preserved,
                    );
                    changed |= apply_breaks(
                        tokenizer,
                        &options,
                        messages,
                        tools,
                        &mut ch,
                        &mut message.content,
                        &positions,
                    )?;
                    let positions = assistant_positions(
                        tokenizer,
                        chat,
                        &guarded,
                        &message.reasoning_content,
                        &mut preserved,
                    );
                    changed |= apply_breaks(
                        tokenizer,
                        &options,
                        messages,
                        tools,
                        &mut ch,
                        &mut message.reasoning_content,
                        &positions,
                    )?;
                } else {
                    let positions =
                        tokenizer.control_break_positions(&message.content, &[], &guarded);
                    changed |= apply_breaks(
                        tokenizer,
                        &options,
                        messages,
                        tools,
                        &mut ch,
                        &mut message.content,
                        &positions,
                    )?;
                    let positions = tokenizer.control_break_positions(
                        &message.reasoning_content,
                        &[],
                        &guarded,
                    );
                    changed |= apply_breaks(
                        tokenizer,
                        &options,
                        messages,
                        tools,
                        &mut ch,
                        &mut message.reasoning_content,
                        &positions,
                    )?;
                }
                for text in [&mut message.name, &mut message.tool_call_id] {
                    let positions = tokenizer.control_break_positions(text, &[], &guarded);
                    changed |= apply_breaks(
                        tokenizer, &options, messages, tools, &mut ch, text, &positions,
                    )?;
                }
                message.tool_calls = m.tool_calls.clone();
                if m.role == Role::Assistant {
                    for call in &mut message.tool_calls {
                        // The template writes a call's tags itself: none is kept here.
                        let positions =
                            tokenizer.control_break_positions(&call.name, &[], &guarded);
                        changed |= apply_breaks(
                            tokenizer,
                            &options,
                            messages,
                            tools,
                            &mut ch,
                            &mut call.name,
                            &positions,
                        )?;
                        if let Some(id) = &mut call.id {
                            let positions = tokenizer.control_break_positions(id, &[], &guarded);
                            changed |= apply_breaks(
                                tokenizer, &options, messages, tools, &mut ch, id, &positions,
                            )?;
                        }
                        let mut plan = Vec::new();
                        let any = {
                            let mut positions =
                                |text: &str| tokenizer.control_break_positions(text, &[], &guarded);
                            scan_json_positions(&call.arguments, &mut plan, &mut positions)
                        };
                        if any {
                            let break_ch =
                                ensure_break_char(tokenizer, &options, messages, tools, &mut ch)?;
                            let mut plan = plan.into_iter();
                            changed |=
                                apply_json_positions(&mut call.arguments, &mut plan, break_ch);
                        }
                    }
                }
                prepared_messages.push(message);
            }
            for (index, tool) in tools.iter().enumerate() {
                let name = tokenizer.control_break_positions(&tool.name, &[], &guarded);
                let description =
                    tokenizer.control_break_positions(&tool.description, &[], &guarded);
                let mut plan = Vec::new();
                let any_params = {
                    let mut positions =
                        |text: &str| tokenizer.control_break_positions(text, &[], &guarded);
                    scan_json_positions(&tool.parameters, &mut plan, &mut positions)
                };
                if name.is_empty() && description.is_empty() && !any_params {
                    continue;
                }
                let break_ch = ensure_break_char(tokenizer, &options, messages, tools, &mut ch)?;
                if tools_owned.is_none() {
                    tools_owned = Some(tools.to_vec());
                }
                let target = &mut tools_owned.as_mut().expect("set above")[index];
                changed |= insert_at(&mut target.name, &name, break_ch);
                changed |= insert_at(&mut target.description, &description, break_ch);
                let mut plan = plan.into_iter();
                changed |= apply_json_positions(&mut target.parameters, &mut plan, break_ch);
            }
            let mut plan = Vec::new();
            let any_variables = {
                let mut positions =
                    |text: &str| tokenizer.control_break_positions(text, &[], &guarded);
                let mut any = false;
                for (_, value) in &options.variables {
                    any |= scan_json_positions(value, &mut plan, &mut positions);
                }
                any
            };
            if any_variables {
                let break_ch = ensure_break_char(tokenizer, &options, messages, tools, &mut ch)?;
                let mut plan = plan.into_iter();
                for (_, value) in &mut options.variables {
                    changed |= apply_json_positions(value, &mut plan, break_ch);
                }
            }
            let tools: &[Tool] = tools_owned.as_deref().unwrap_or(tools);
            let messages = prepared_messages;
            let break_char = ch;
            let render_raw = |messages: Vec<Message>| {
                if *continue_final {
                    continued(tokenizer, messages, tools, options.clone(), break_char)
                } else {
                    tokenizer
                        .render_chat_with_break(&messages, tools, &options, break_char)
                        .map_err(|e| EngineError::InvalidRequest(format!("chat template: {e}")))
                }
            };
            let clean = |rendered: String| match ch {
                Some(ch) if changed => strip_breaks(rendered, ch),
                _ => (rendered, Vec::new()),
            };
            let render_clean =
                |messages: Vec<Message>| render_raw(messages).map(|raw| clean(raw).0);
            let special = EncodeOptions { add_special: true, parse_special: true };
            if !images.is_empty() {
                let raw = render_raw(messages.clone())?;
                let (text, plain_breaks) = clean(raw);
                let marks = projector.expect("images need one, checked above").markers();
                let encoded =
                    tokens_with_images(tokenizer, &text, &images, marks, &plain_breaks, &guarded)?;
                if !with_boundaries {
                    return Ok(EncodedPrompt {
                        tokens: encoded.tokens,
                        ..EncodedPrompt::default()
                    });
                }
                // The boundaries of the rendering with one pad token per image,
                // moved behind the rows of the images before them.
                let markers = format!("{}{}{}", marks.start, marks.pad, marks.end);
                let render_markers = |messages: Vec<Message>| {
                    render_clean(messages).map(|text| with_markers(&text, &markers))
                };
                let single_text = with_markers(&text, &markers);
                let mut places = boundaries(
                    tokenizer,
                    &messages,
                    *continue_final,
                    &single_text,
                    &encoded.single,
                    render_markers,
                );
                for place in &mut places {
                    let before: u32 = encoded
                        .pads
                        .iter()
                        .filter(|(at, _)| (*at as u64) < place.at)
                        .map(|(_, rows)| rows - 1)
                        .sum();
                    place.at += u64::from(before);
                }
                return Ok(EncodedPrompt {
                    tokens: encoded.tokens,
                    boundaries: places,
                    images: encoded.spans,
                });
            }
            let encode_text = |text: &str, plain_breaks: &[usize]| {
                let mut tokens = if plain_breaks.is_empty() {
                    tokenizer.encode(text, special)
                } else {
                    tokenizer.encode_with_plain_breaks(text, special, plain_breaks, &guarded)
                };
                without_added_bos(tokenizer, &mut tokens);
                tokens
            };
            if !with_boundaries {
                let raw = render_raw(messages)?;
                let (text, plain_breaks) = clean(raw);
                let tokens = encode_text(&text, &plain_breaks);
                return Ok(EncodedPrompt { tokens, ..EncodedPrompt::default() });
            }
            let raw = render_raw(messages.clone())?;
            let (text, plain_breaks) = clean(raw);
            let tokens = encode_text(&text, &plain_breaks);
            let boundaries =
                boundaries(tokenizer, &messages, *continue_final, &text, &tokens, render_clean);
            Ok(EncodedPrompt { tokens, boundaries, images: Vec::new() })
        }
    }
}

/// What marks where the text of a message starts and ends in a rendering of
/// a conversation: a character of the private use area (another one than
/// [`MARK`]'s), the message's number, the character again.
const BOUNDARY: char = '\u{f8fe}';

/// The text of a message with marks at the start and at the end of what is
/// written in it (inside its white space at either end); `number` gives the next
/// mark its number, given whether it is at a start. A message with images has marks
/// inside each image's own too, where a template that asks how the text starts or
/// ends still finds the image, and at the end of its last text.
fn marked(text: &str, mut number: impl FnMut(bool) -> usize) -> String {
    let core = text.trim_matches(ares_tokenizer::is_template_space);
    if core.is_empty() {
        return text.to_owned();
    }
    let mut mark = |start: bool| format!("{BOUNDARY}{}{BOUNDARY}", number(start));
    let lead =
        &text[..text.len() - text.trim_start_matches(ares_tokenizer::is_template_space).len()];
    let trail = &text[text.trim_end_matches(ares_tokenizer::is_template_space).len()..];
    let images = image_marks(core);
    let mut out = lead.to_owned();
    if images.first().is_none_or(|image| image.at.start > 0) {
        out.push_str(&mark(true));
    }
    let mut pieces: Vec<&str> = Vec::with_capacity(images.len() + 1);
    let mut from = 0;
    for image in &images {
        pieces.push(&core[from..image.at.start]);
        from = image.at.end;
    }
    pieces.push(&core[from..]);
    let last = pieces.iter().rposition(|piece| !piece.is_empty());
    for (i, piece) in pieces.iter().enumerate() {
        if last == Some(i) {
            let written = piece.trim_end_matches(ares_tokenizer::is_template_space);
            out.extend([written, &mark(false), &piece[written.len()..]]);
        } else {
            out.push_str(piece);
        }
        if let Some(image) = images.get(i) {
            let (front, back) = (mark(true), mark(false));
            out.push_str(IMAGE_OPEN);
            out.push_str(&front);
            out.extend([IMAGE.to_string(), image.number.to_string(), back]);
            out.push_str(IMAGE_CLOSE);
        }
    }
    out.push_str(trail);
    out
}

/// Where the parts of a conversation end in its prompt `tokens`, rendered as
/// `text`: the start and the end of the text of every message, and among
/// them the roots, the start and the end of a system prompt and the start of
/// the first message after it. A template that writes the tools before the
/// system prompt (Qwen3.5's and Qwen3.8's) ends the tool list where the
/// system prompt starts; one that writes them after it, where the first
/// message starts.
///
/// The template itself says where: every message whose text is not empty is
/// rendered again with a mark before and after its text (inside its white
/// space at either end, which templates trim), and the marks are found in
/// that text. A template may put an image elsewhere than its message has it, so
/// the marks lie inside the image's own too ([`marked`]), and a message starts at
/// the first of its marks and ends at the last. Their places count only when the text without them is the
/// prompt's text to the byte: a template that reads a message's text
/// otherwise than writing it (a test whether it is empty, a split of it)
/// renders something else with the marks, and the prompt then has no
/// boundaries. A mark the template does not write once is left out. A place
/// inside a token counts as the end of the token before it.
fn boundaries(
    tokenizer: &Tokenizer,
    messages: &[Message],
    continue_final: bool,
    text: &str,
    tokens: &[u32],
    render: impl Fn(Vec<Message>) -> Result<String, EngineError>,
) -> Vec<Boundary> {
    if messages.iter().any(|m| m.content.contains(BOUNDARY)) {
        return Vec::new();
    }
    // The message a reply continues ends the prompt inside its text.
    let marked_count = messages.len().saturating_sub(usize::from(continue_final));
    let mut rendered = messages.to_vec();
    // What each mark is: the message it belongs to, and whether it is at its start.
    let mut marks: Vec<(usize, bool)> = Vec::new();
    for (i, message) in rendered.iter_mut().enumerate().take(marked_count) {
        message.content = marked(&message.content, |start| {
            marks.push((i, start));
            marks.len() - 1
        });
    }
    let Ok(rendered) = render(rendered) else { return Vec::new() };
    // The text without the marks, and the byte in it where each mark was.
    let mut plain = String::with_capacity(rendered.len());
    let mut found: Vec<Option<usize>> = vec![None; marks.len()];
    let mut twice = vec![false; marks.len()];
    let mut rest = rendered.as_str();
    while let Some(at) = rest.find(BOUNDARY) {
        plain.push_str(&rest[..at]);
        let after = &rest[at + BOUNDARY.len_utf8()..];
        let Some(end) = after.find(BOUNDARY) else { return Vec::new() };
        let Some(number) = after[..end].parse::<usize>().ok().filter(|n| *n < found.len()) else {
            return Vec::new();
        };
        twice[number] |= found[number].is_some();
        found[number] = Some(plain.len());
        rest = &after[end + BOUNDARY.len_utf8()..];
    }
    plain.push_str(rest);
    if plain != text {
        return Vec::new();
    }
    // The byte where each token ends. A template that writes the beginning-of-text token
    // itself has it as the first token of the text; one that does not got it added by the
    // tokenizer, and its piece is not in the text.
    let skip = usize::from(
        tokenizer.adds_bos()
            && !tokens.is_empty()
            && tokenizer
                .piece(tokens[0], true)
                .is_ok_and(|piece| !text.as_bytes().starts_with(piece)),
    );
    let mut ends = Vec::with_capacity(tokens.len() + 1);
    ends.push(0usize);
    for &id in &tokens[skip..] {
        let Ok(piece) = tokenizer.piece(id, true) else { return Vec::new() };
        ends.push(ends.last().copied().unwrap_or(0) + piece.len());
    }
    if *ends.last().unwrap_or(&0) != text.len() {
        return Vec::new();
    }
    let position = |byte: usize| (skip + ends.partition_point(|end| *end <= byte) - 1) as u64;
    let system = messages.iter().take_while(|m| m.role == "system").count();
    // The first and the last place of each message's marks; none where one is written twice.
    let mut starts: Vec<Option<usize>> = vec![None; messages.len()];
    let mut ends_at: Vec<Option<usize>> = vec![None; messages.len()];
    let mut unclear = vec![[false; 2]; messages.len()];
    for ((&(message, start), at), twice) in marks.iter().zip(&found).zip(&twice) {
        unclear[message][usize::from(start)] |= twice;
        let place = if start { &mut starts[message] } else { &mut ends_at[message] };
        *place = match (*place, *at) {
            (Some(a), Some(b)) => Some(if start { a.min(b) } else { a.max(b) }),
            (a, b) => a.or(b),
        };
    }
    for (message, unclear) in unclear.iter().enumerate() {
        starts[message] = starts[message].filter(|_| !unclear[1]);
        ends_at[message] = ends_at[message].filter(|_| !unclear[0]);
    }
    // The first message behind the system prompt starts where the first of what follows does: a
    // template may put the image of a later message before its text.
    if let Some(first) = starts.get(system).copied().flatten() {
        let least = starts[system..].iter().flatten().min().copied();
        starts[system] = least.or(Some(first));
    }
    let mut places = Vec::with_capacity(2 * messages.len());
    for message in 0..messages.len() {
        for (at, start) in [(starts[message], true), (ends_at[message], false)] {
            let Some(at) = at else { continue };
            let root = message < system || (message == system && start);
            places.push(Boundary { at: position(at), root });
        }
    }
    places.sort_by_key(|b| (b.at, !b.root));
    places.dedup_by_key(|b| b.at);
    places
}

/// What marks the place where the reply goes on, in a conversation that is
/// rendered to be continued: characters of the private use area, which no
/// text of a request has (one that does is refused).
const MARK: &str = "\u{f8ff}ares-continues-here\u{f8ff}";

/// The prompt of a conversation whose last message, the assistant's, the
/// reply continues: the conversation as the template writes it, up to the
/// end of that message's text. That is its content, or its reasoning when
/// the content is empty and the reasoning is not; the reply then goes on
/// thinking. The template writes the turn as it writes every turn (an empty
/// block of thinking before a content without reasoning, in Qwen3.8's
/// template), and the prompt ends where the message's text does: a mark is
/// put at its end and the rendering cut there, so that what the template
/// writes after the text (the end of the turn) is left out.
fn continued(
    tokenizer: &Tokenizer,
    mut messages: Vec<Message>,
    tools: &[Tool],
    mut options: ChatOptions,
    break_char: Option<char>,
) -> Result<String, EngineError> {
    let invalid = |what: &str| EngineError::InvalidRequest(what.to_owned());
    if !messages.last().is_some_and(|m| m.role == "assistant") {
        return Err(invalid(
            "the last message is not the assistant's: there is no message to continue",
        ));
    }
    let mentioned = |m: &Message| m.content.contains(MARK) || m.reasoning_content.contains(MARK);
    if messages.iter().any(mentioned) {
        return Err(invalid("a message holds characters this server marks a prompt with"));
    }
    let last = messages.last_mut().expect("there is a last message");
    let thinking = last.content.is_empty() && !last.reasoning_content.is_empty();
    if thinking {
        last.reasoning_content.push_str(MARK);
    } else {
        last.content.push_str(MARK);
    }
    options.add_generation_prompt = false;
    let text = tokenizer
        .render_chat_with_break(&messages, tools, &options, break_char)
        .map_err(|e| EngineError::InvalidRequest(format!("chat template: {e}")))?;
    let mut marks = text.match_indices(MARK);
    match (marks.next(), marks.next()) {
        (Some((at, _)), None) => Ok(text[..at].to_owned()),
        _ => Err(invalid(if thinking {
            "the chat template does not write the reasoning of the last message as it is given, \
             so the reply cannot continue it"
        } else {
            "the chat template does not write the last message as it is given, so the reply \
             cannot continue it"
        })),
    }
}

/// The tag texts of the thinking and tool call formats of `format`.
fn format_tag_texts(format: &ChatFormat) -> Vec<&str> {
    let mut texts: Vec<&str> = Vec::new();
    if let Some(thinking) = &format.thinking {
        texts.extend([thinking.start.as_str(), thinking.end.as_str()]);
        if let Some(channels) = &thinking.channels {
            texts.extend([
                channels.prompt.as_str(),
                channels.channel_end.as_str(),
                channels.turn_end.as_str(),
            ]);
        }
    }
    if let Some(tools) = &format.tools {
        texts.extend([
            tools.call_open.as_str(),
            tools.name_close.as_str(),
            tools.param_open.as_str(),
            tools.key_close.as_str(),
            tools.param_close.as_str(),
            tools.call_close.as_str(),
        ]);
    }
    texts
}

fn tag_tokens(tokenizer: &Tokenizer, format: &ChatFormat, keep: impl Fn(u32) -> bool) -> Vec<u32> {
    let mut ids: Vec<u32> = Vec::new();
    for text in format_tag_texts(format) {
        for word in text.split_ascii_whitespace() {
            if let Some(id) = tokenizer.special_token_id(word)
                && keep(id)
            {
                ids.push(id);
            }
            let mut rest = word;
            loop {
                let tag = if let Some(at) = rest.find("<|") {
                    let from = &rest[at..];
                    let end = from.find("|>").map(|i| i + 2);
                    let tag = end.map(|end| &from[..end]);
                    rest = end.map_or("", |end| &from[end..]);
                    tag
                } else {
                    None
                };
                let Some(tag) = tag else { break };
                let Some(id) = tokenizer.special_token_id(tag) else { continue };
                if keep(id) {
                    ids.push(id);
                }
            }
        }
    }
    ids.sort_unstable();
    ids.dedup();
    ids
}

/// The tokens of the tags in `format` (the thinking's opening and closing tags, the tags of a
/// tool call) that are control tokens, which a reply would leave out of its text: llama.cpp's
/// "preserved tokens". Qwen4's vocabulary makes the thinking and tool call tags control tokens,
/// where Qwen3.5's makes them user-defined ones, which a reply writes anyway.
pub fn preserved_tags(tokenizer: &Tokenizer, format: &ChatFormat) -> Vec<u32> {
    tag_tokens(tokenizer, format, |id| {
        tokenizer.kind(id) == Some(ares_tokenizer::TokenKind::Control)
    })
}

/// Appends the bytes of the text of `token` to `text`.
pub(crate) fn piece(tokenizer: &Tokenizer, token: u32, text: &mut Vec<u8>) {
    if let Ok(bytes) = tokenizer.piece(token, false) {
        text.extend_from_slice(bytes);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A byte-level tokenizer of its own, written as a model file: every byte
    /// a token, `he` and `llo` merged (so that a token can span a place the
    /// tests look for), and the two tags of a turn as control tokens.
    #[test]
    fn a_reply_writes_the_tags_of_thinking_even_where_they_are_control_tokens() {
        // Qwen4: <think> and </think> are control tokens, which a reply leaves out otherwise.
        let tokenizer = tiny_tokenizer_with(&["<think>", "</think>"]);
        let think = tokenizer.special_token_id("<think>").unwrap();
        let end_think = tokenizer.special_token_id("</think>").unwrap();
        let im_end = tokenizer.special_token_id("<|im_end|>").unwrap();
        let mut text = ModelText::new("tiny".into(), 64, tokenizer, 8);
        let reply = |text: &ModelText| {
            let mut out = Vec::new();
            for token in [think, u32::from(b'x'), end_think, u32::from(b'y'), im_end] {
                text.piece(token, &mut out);
            }
            String::from_utf8(out).unwrap()
        };
        assert_eq!(reply(&text), "xy", "the template names no tags of thinking");
        let thinking = ThinkingFormat {
            start: "<think>\n".into(),
            end: "\n</think>\n\n".into(),
            prompt_on: "<think>".into(),
            prompt_off: "<think></think>".into(),
            on_by_default: true,
            effort: true,
            refused_efforts: Vec::new(),
            channels: None,
        };
        text.format.thinking = Some(thinking);
        text.preserved = preserved_tags(&text.tokenizer, &text.format);
        assert_eq!(text.preserved, [think, end_think]);
        assert_eq!(reply(&text), "<think>x</think>y", "the end of the turn stays out");
    }

    /// Mistral 5 Nano's template makes `[THINK]`, `[/THINK]`, `[TOOL_CALLS]` and `[ARGS]`
    /// control tokens, and its calls end with their JSON object. The four tags are
    /// written into the reply as text, as the tags of thinking are; `[INST]` is not.
    #[test]
    fn a_reply_writes_the_tags_of_a_call_without_an_end_even_where_they_are_control_tokens() {
        let tokenizer =
            tiny_tokenizer_with(&["[THINK]", "[/THINK]", "[TOOL_CALLS]", "[ARGS]", "[INST]"]);
        let ids = ["[THINK]", "[/THINK]", "[TOOL_CALLS]", "[ARGS]", "[INST]"]
            .map(|tag| tokenizer.special_token_id(tag).unwrap());
        let mut text = ModelText::new("tiny".into(), 64, tokenizer, 8);
        text.format.thinking = Some(ThinkingFormat {
            start: "[THINK]".into(),
            end: "[/THINK]".into(),
            prompt_on: String::new(),
            prompt_off: String::new(),
            on_by_default: true,
            effort: true,
            refused_efforts: vec!["minimal".into(), "medium".into(), "xhigh".into()],
            channels: None,
        });
        text.format.tools = Some(ares_api::ToolFormat {
            call_open: "[TOOL_CALLS]".into(),
            name_close: "[ARGS]".into(),
            param_open: String::new(),
            key_close: String::new(),
            param_close: String::new(),
            call_close: String::new(),
            before_calls: String::new(),
            between_calls: String::new(),
            dsml: None,
        });
        text.preserved = preserved_tags(&text.tokenizer, &text.format);
        assert_eq!(text.preserved, [ids[0], ids[1], ids[2], ids[3]]);
        let mut out = Vec::new();
        for token in [
            ids[0],
            u32::from(b'x'),
            ids[1],
            ids[2],
            u32::from(b'f'),
            ids[3],
            u32::from(b'7'),
            ids[4],
        ] {
            text.piece(token, &mut out);
        }
        assert_eq!(
            String::from_utf8(out).unwrap(),
            "[THINK]x[/THINK][TOOL_CALLS]f[ARGS]7",
            "[INST] stays out of the reply"
        );
    }

    fn tiny_tokenizer() -> Tokenizer {
        tiny_tokenizer_with(&[])
    }

    /// [`tiny_tokenizer`] with more control tokens after its own.
    fn tiny_tokenizer_with(control: &[&str]) -> Tokenizer {
        tiny_tokenizer_with_kinds(control, &[])
    }

    /// [`tiny_tokenizer`] with more control and user-defined tokens after its own.
    fn tiny_tokenizer_with_kinds(control: &[&str], user_defined: &[&str]) -> Tokenizer {
        // GPT-2's byte-level alphabet.
        let char_of = |byte: u8| {
            if matches!(byte, 0x21..=0x7E | 0xA1..=0xAC | 0xAE..=0xFF) {
                return char::from(byte);
            }
            let moved =
                (0..byte).filter(|b| !matches!(b, 0x21..=0x7E | 0xA1..=0xAC | 0xAE..=0xFF)).count();
            char::from_u32(0x100 + moved as u32).expect("a character")
        };
        let text = |s: &str| s.bytes().map(char_of).collect::<String>();
        let mut tokens: Vec<String> = (0..=255u8).map(|b| char_of(b).to_string()).collect();
        tokens.extend(["he", "ll", "llo"].map(text));
        tokens.extend(["<|im_start|>".to_owned(), "<|im_end|>".to_owned()]);
        let mut types = vec![1i32; tokens.len() - 2];
        types.extend([3, 3]);
        tokens.extend(control.iter().map(|text| (*text).to_owned()));
        types.extend(control.iter().map(|_| 3));
        tokens.extend(user_defined.iter().map(|text| (*text).to_owned()));
        types.extend(user_defined.iter().map(|_| 4));
        let merges =
            [("h", "e"), ("l", "l"), ("ll", "o")].map(|(a, b)| format!("{} {}", text(a), text(b)));
        let file = ares_gguf::GgufBuilder::new()
            .str("general.architecture", "tiny")
            .str("tokenizer.ggml.model", "gpt2")
            .str("tokenizer.ggml.pre", "qwen35")
            .str_array("tokenizer.ggml.tokens", &tokens)
            .i32_array("tokenizer.ggml.token_type", &types)
            .str_array("tokenizer.ggml.merges", &merges)
            .u32("tokenizer.ggml.eos_token_id", 260)
            .build();
        let dir = std::env::temp_dir().join(format!("ares-model-chat-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join(format!("tiny-{:?}.gguf", std::thread::current().id()));
        std::fs::write(&path, file).unwrap();
        let tokenizer = Tokenizer::from_gguf(&ares_gguf::Gguf::open(&path).unwrap()).unwrap();
        let _ = std::fs::remove_file(&path);
        tokenizer
    }

    /// [`tiny_tokenizer`] with its beginning and end tokens user-defined.
    fn tiny_tokenizer_with_named_ends() -> Tokenizer {
        let char_of = |byte: u8| {
            if matches!(byte, 0x21..=0x7E | 0xA1..=0xAC | 0xAE..=0xFF) {
                return char::from(byte);
            }
            let moved =
                (0..byte).filter(|b| !matches!(b, 0x21..=0x7E | 0xA1..=0xAC | 0xAE..=0xFF)).count();
            char::from_u32(0x100 + moved as u32).expect("a character")
        };
        let text = |s: &str| s.bytes().map(char_of).collect::<String>();
        let mut tokens: Vec<String> = (0..=255u8).map(|b| char_of(b).to_string()).collect();
        tokens.extend(["he", "ll", "llo"].map(text));
        tokens.extend(["<|im_start|>", "<|im_end|>", "<s>", "</s>"].map(str::to_owned));
        let mut types = vec![1i32; 259];
        types.extend([3, 3, 4, 4]);
        let merges =
            [("h", "e"), ("l", "l"), ("ll", "o")].map(|(a, b)| format!("{} {}", text(a), text(b)));
        let file = ares_gguf::GgufBuilder::new()
            .str("general.architecture", "tiny")
            .str("tokenizer.ggml.model", "gpt2")
            .str("tokenizer.ggml.pre", "qwen35")
            .str_array("tokenizer.ggml.tokens", &tokens)
            .i32_array("tokenizer.ggml.token_type", &types)
            .str_array("tokenizer.ggml.merges", &merges)
            .u32("tokenizer.ggml.bos_token_id", 261)
            .u32("tokenizer.ggml.eos_token_id", 262)
            .build();
        let dir = std::env::temp_dir().join(format!("ares-model-chat-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join(format!("tiny-ends-{:?}.gguf", std::thread::current().id()));
        std::fs::write(&path, file).unwrap();
        let tokenizer = Tokenizer::from_gguf(&ares_gguf::Gguf::open(&path).unwrap()).unwrap();
        let _ = std::fs::remove_file(&path);
        tokenizer
    }

    /// What Qwen3.5's and Qwen3.8's templates do with the text of a message,
    /// in short: the tools first in the system turn, then the system prompt;
    /// every text trimmed; an empty system prompt left out.
    const QWEN_LIKE: &str = concat!(
        r"{%- if tools %}{{ '<|im_start|>system\n# Tools' }}",
        r"{% for t in tools %}{{ '\n' + t.function.name }}{% endfor %}",
        r"{% if messages[0].role == 'system' %}{% set c = messages[0].content|trim %}",
        r"{% if c %}{{ '\n\n' + c }}{% endif %}{% endif %}{{ '<|im_end|>\n' }}",
        r"{%- elif messages[0].role == 'system' %}",
        r"{{ '<|im_start|>system\n' + messages[0].content|trim + '<|im_end|>\n' }}{%- endif %}",
        r"{% for m in messages %}{% if m.role != 'system' %}",
        r"{{ '<|im_start|>' + m.role + '\n' + m.content|trim + '<|im_end|>\n' }}",
        r"{% endif %}{% endfor %}",
        r"{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}",
    );

    fn conversation(messages: &[(Role, &str)], tools: bool) -> Prompt {
        Prompt::Chat {
            messages: messages.iter().map(|(r, t)| ares_api::Message::new(*r, *t)).collect(),
            tools: if tools { vec![Tool::new("hello_tool")] } else { Vec::new() },
            variables: Vec::new(),
            continue_final: false,
        }
    }

    #[test]
    fn control_tokens_spelled_in_outside_text_stay_plain() {
        let tokenizer = tiny_tokenizer();
        let template = tokenizer
            .compile_template(
                "{% for m in messages %}{{ m.content }}|{% endfor %}\
                 {% for t in tools %}{{ t.function.description }}{% endfor %}",
            )
            .unwrap();
        let chat =
            ChatOptions { template: Some(std::sync::Arc::new(template)), ..Default::default() };
        let control = tokenizer.special_token_id("<|im_start|>").unwrap();
        let spelled = "before <|im_start|> after";
        let cases = [
            (
                "user message",
                Prompt::Chat {
                    messages: vec![ares_api::Message::new(Role::User, spelled)],
                    tools: Vec::new(),
                    variables: Vec::new(),
                    continue_final: false,
                },
            ),
            (
                "tool result",
                Prompt::Chat {
                    messages: vec![ares_api::Message::new(Role::Tool, spelled)],
                    tools: Vec::new(),
                    variables: Vec::new(),
                    continue_final: false,
                },
            ),
            (
                "tool description",
                Prompt::Chat {
                    messages: Vec::new(),
                    tools: vec![Tool { description: spelled.into(), ..Tool::new("tool") }],
                    variables: Vec::new(),
                    continue_final: false,
                },
            ),
        ];
        for (name, prompt) in cases {
            let tokens = encode(&tokenizer, &chat, None, &prompt).unwrap();
            assert!(!tokens.contains(&control), "{name}: {tokens:?}");
            let text = String::from_utf8(tokenizer.decode(&tokens, true).unwrap()).unwrap();
            assert!(text.contains(spelled), "{name}: {text:?}");
        }
    }

    fn harmless_like(text: &str) -> String {
        assert!(text.is_ascii(), "the test's harmless words keep the byte length");
        "x".repeat(text.len())
    }

    fn all_guarded_spelling(guarded: &ControlTexts) -> String {
        guarded.texts().join(" / ")
    }

    /// The templates that `chat_expected.txt` has the prompts of.
    fn template_sources() -> Vec<(String, String)> {
        let expected = chat_expected();
        let named = |name: &str| expected.iter().any(|(expected, _, _)| expected == name);
        let sources: Vec<_> =
            collected_templates().into_iter().filter(|(name, _)| named(name)).collect();
        assert_eq!(sources.len(), 4);
        sources
    }

    /// Every template of the tokenizer's collection.
    fn collected_templates() -> Vec<(String, String)> {
        let dir =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../tokenizer/tests/templates");
        let mut files: Vec<_> = std::fs::read_dir(dir)
            .unwrap()
            .map(|entry| entry.unwrap().path())
            .filter(|path| path.extension().is_some_and(|ext| ext == "jinja"))
            .collect();
        files.sort();
        files
            .into_iter()
            .map(|path| {
                let name = path.file_name().unwrap().to_string_lossy().into_owned();
                (name, std::fs::read_to_string(path).unwrap())
            })
            .collect()
    }

    fn old_messages(messages: &[ares_api::Message]) -> Vec<Message> {
        messages
            .iter()
            .map(|m| {
                let role = match m.role {
                    Role::System => "system",
                    Role::User => "user",
                    Role::Assistant => "assistant",
                    Role::Tool => "tool",
                };
                let mut message = Message::new(role, m.content.clone());
                message.name = m.name.clone().unwrap_or_default();
                message.tool_call_id = m.tool_call_id.clone().unwrap_or_default();
                message.reasoning_content = m.reasoning_content.clone().unwrap_or_default();
                message.tool_calls = m.tool_calls.clone();
                message
            })
            .collect()
    }

    fn direct_tokens(
        tokenizer: &Tokenizer,
        chat: &ChatOptions,
        messages: &[ares_api::Message],
        tools: &[Tool],
        variables: &[(String, Json)],
    ) -> Vec<u32> {
        let options = with_variables(chat, variables);
        let rendered = tokenizer.render_chat(&old_messages(messages), tools, &options).unwrap();
        let mut tokens =
            tokenizer.encode(&rendered, EncodeOptions { add_special: true, parse_special: true });
        without_added_bos(tokenizer, &mut tokens);
        tokens
    }

    /// The tokens the template of `chat` guards in a conversation with tools.
    fn guarded_of(tokenizer: &Tokenizer, chat: &ChatOptions) -> Arc<ControlTexts> {
        let guarded = tokenizer.chat_template(&[Tool::new("probe")], chat).unwrap().guarded_arc();
        for text in tokenizer.control_token_texts() {
            assert!(guarded.texts().contains(&text), "{text} is a control token");
        }
        guarded
    }

    fn guarded_places(
        tokenizer: &Tokenizer,
        guarded: &ControlTexts,
        tokens: &[u32],
    ) -> Vec<(usize, u32)> {
        let mut at = 0;
        let mut places = Vec::new();
        for &id in tokens {
            if guarded.contains(id) {
                places.push((at, id));
            }
            at += tokenizer.piece(id, true).unwrap().len();
        }
        places
    }

    fn template_conversation(outside: &str) -> Prompt {
        let mut call = ares_api::Message::new(Role::Assistant, "I will check.");
        call.tool_calls = vec![ares_api::ToolCall {
            id: Some("call_1".into()),
            name: "get_weather".into(),
            arguments: Json::object([("city", Json::from("Bonn"))]),
        }];
        let mut result = ares_api::Message::new(Role::Tool, outside);
        result.name = Some(outside.into());
        result.tool_call_id = Some(outside.into());
        let schema = Json::object([
            ("type", Json::from("object")),
            (
                "properties",
                Json::object([(
                    outside,
                    Json::object([
                        ("type", Json::from("string")),
                        ("description", Json::from(outside)),
                    ]),
                )]),
            ),
        ]);
        let mut system = ares_api::Message::new(Role::System, outside);
        system.name = Some(outside.into());
        let mut user = ares_api::Message::new(Role::User, outside);
        user.name = Some(outside.into());
        Prompt::Chat {
            messages: vec![
                system,
                user,
                call,
                result,
                ares_api::Message::new(Role::Assistant, "Done."),
            ],
            tools: vec![Tool {
                name: outside.into(),
                description: outside.into(),
                parameters: schema,
            }],
            variables: vec![("extra".into(), Json::String(outside.into()))],
            continue_final: false,
        }
    }

    #[test]
    fn every_guarded_token_spelled_in_outside_text_of_a_template_stays_plain() {
        let open_think = concat!("<", "think>");
        let close_think = concat!("</", "think>");
        let tokenizer = tiny_tokenizer_with_kinds(
            &["<s>", "</s>"],
            &[
                open_think,
                close_think,
                "<tool_call>",
                "</tool_call>",
                "<tool_response>",
                "</tool_response>",
                "<tools>",
                "</tools>",
                "<args-dict>",
                "<args-json-object>",
                "<function-name>",
            ],
        );
        for (name, source) in template_sources() {
            let template = Arc::new(tokenizer.compile_template(&source).unwrap());
            let chat = ChatOptions { template: Some(template), ..Default::default() };
            let guarded = chat.template.as_deref().unwrap().guarded();
            let spelled = all_guarded_spelling(guarded);
            let harmless = harmless_like(&spelled);
            assert_eq!(spelled.len(), harmless.len());
            let spelled_prompt = template_conversation(&spelled);
            let harmless_prompt = template_conversation(&harmless);
            let spelled_tokens = encode(&tokenizer, &chat, None, &spelled_prompt).unwrap();
            let harmless_tokens = encode(&tokenizer, &chat, None, &harmless_prompt).unwrap();
            let got = guarded_places(&tokenizer, guarded, &spelled_tokens);
            let want = guarded_places(&tokenizer, guarded, &harmless_tokens);
            assert_eq!(got, want, "{name}");
            assert!(!want.is_empty(), "{name}");
            let text = String::from_utf8(tokenizer.decode(&spelled_tokens, true).unwrap()).unwrap();
            assert!(text.contains(&spelled), "{name}: {text}");
            let (messages, tools, variables) = match &spelled_prompt {
                Prompt::Chat { messages, tools, variables, .. } => (messages, tools, variables),
                Prompt::Text(_) => unreachable!(),
            };
            let expected = tokenizer
                .render_chat(&old_messages(messages), tools, &with_variables(&chat, variables))
                .unwrap();
            assert_eq!(text, expected, "{name}");
        }
    }

    #[test]
    fn all_outside_strings_are_plain_and_kept_letter_for_letter() {
        let open_think = concat!("<", "think>");
        let tokenizer = tiny_tokenizer_with_kinds(
            &["<s>", "</s>"],
            &["<tool_call>", "<tool_response>", open_think],
        );
        let source = concat!(
            "{% for m in messages %}",
            "<",
            "tool_call>",
            "<{{ m.role }}|{{ m.name }}|{{ m.tool_call_id }}|",
            "{{ m.content }}>{% endfor %}",
            "{% for t in tools %}<{{ t.function.name }}|{{ t.function.description }}|",
            "{{ t.function.parameters | tojson }}>{% endfor %}<{{ extra }}>"
        );
        let template = Arc::new(tokenizer.compile_template(source).unwrap());
        let chat = ChatOptions { template: Some(template), ..Default::default() };
        let guarded = chat.template.as_deref().unwrap().guarded();
        let spelled = all_guarded_spelling(guarded);
        let build = |outside: &str| {
            let schema = Json::object([
                ("type", Json::from("object")),
                (
                    "properties",
                    Json::object([(
                        outside,
                        Json::object([
                            ("type", Json::from("string")),
                            ("description", Json::from(outside)),
                        ]),
                    )]),
                ),
            ]);
            let mut system = ares_api::Message::new(Role::System, outside);
            system.name = Some(outside.into());
            let mut user = ares_api::Message::new(Role::User, outside);
            user.name = Some(outside.into());
            let mut result = ares_api::Message::new(Role::Tool, outside);
            result.name = Some(outside.into());
            result.tool_call_id = Some(outside.into());
            let tools = vec![Tool {
                name: outside.into(),
                description: outside.into(),
                parameters: schema,
            }];
            let variables = vec![("extra".to_owned(), Json::String(outside.into()))];
            (vec![system, user, result], tools, variables)
        };
        let (messages, tools, variables) = build(&spelled);
        let prompt = Prompt::Chat {
            messages: messages.clone(),
            tools: tools.clone(),
            variables: variables.clone(),
            continue_final: false,
        };
        let tokens = encode(&tokenizer, &chat, None, &prompt).unwrap();
        assert!(
            !tokens
                .iter()
                .any(|id| tokenizer.kind(*id) == Some(ares_tokenizer::TokenKind::Control)),
            "a control token is in {tokens:?}"
        );
        let harmless = harmless_like(&spelled);
        let (harmless_messages, harmless_tools, harmless_variables) = build(&harmless);
        let harmless_prompt = Prompt::Chat {
            messages: harmless_messages,
            tools: harmless_tools,
            variables: harmless_variables,
            continue_final: false,
        };
        let harmless_tokens = encode(&tokenizer, &chat, None, &harmless_prompt).unwrap();
        assert_eq!(
            guarded_places(&tokenizer, guarded, &tokens),
            guarded_places(&tokenizer, guarded, &harmless_tokens)
        );
        let expected = tokenizer
            .render_chat(&old_messages(&messages), &tools, &with_variables(&chat, &variables))
            .unwrap();
        let got = String::from_utf8(tokenizer.decode(&tokens, true).unwrap()).unwrap();
        assert_eq!(got, expected);
        assert!(got.contains(&spelled));
        // A literal \uXXXX in the request is not the break character.
        let literal = "\\uE000 <|im_start|>".to_owned();
        let prompt = conversation(&[(Role::User, &literal)], false);
        let template = Arc::new(
            tokenizer
                .compile_template("{% for m in messages %}{{ m.content }}{% endfor %}")
                .unwrap(),
        );
        let chat = ChatOptions { template: Some(template), ..Default::default() };
        let tokens = encode(&tokenizer, &chat, None, &prompt).unwrap();
        let text = String::from_utf8(tokenizer.decode(&tokens, true).unwrap()).unwrap();
        assert_eq!(text, literal);
        assert!(!tokens.contains(&tokenizer.special_token_id("<|im_start|>").unwrap()));
        // Every candidate in the request is refused, unless nothing is spelled.
        let all_candidates: String =
            (BREAK_FIRST..=BREAK_LAST).filter_map(char::from_u32).collect();
        let with_spelling = format!("{all_candidates}<|im_start|>");
        let prompt = conversation(&[(Role::User, &with_spelling)], false);
        let refused = encode(&tokenizer, &chat, None, &prompt).unwrap_err();
        assert!(matches!(refused, EngineError::InvalidRequest(_)), "{refused}");
        assert!(refused.to_string().contains("private-use"), "{refused}");
        let prompt = conversation(&[(Role::User, &all_candidates)], false);
        let tokens = encode(&tokenizer, &chat, None, &prompt).unwrap();
        let text = String::from_utf8(tokenizer.decode(&tokens, true).unwrap()).unwrap();
        assert_eq!(text, all_candidates);
    }

    #[test]
    fn strip_breaks_takes_raw_breaks_and_notes_the_gaps() {
        let chosen = '\u{e123}';
        let text = format!("a{chosen}b");
        let (clean, gaps) = strip_breaks(text, chosen);
        assert_eq!(clean, "ab");
        assert_eq!(gaps, [1]);
        let escaped = format!("\\u{:04X}", chosen as u32);
        let (clean, gaps) = strip_breaks(escaped.clone(), chosen);
        assert_eq!(clean, escaped);
        assert_eq!(gaps, Vec::<usize>::new());
        let (clean, gaps) = strip_breaks("plain".to_owned(), chosen);
        assert_eq!((clean.as_str(), gaps), ("plain", Vec::new()));
        let tokenizer = tiny_tokenizer();
        let control = tokenizer.special_token_id("<|im_start|>").unwrap();
        let raw = format!("<|im_start|{chosen}>");
        let (clean, gaps) = strip_breaks(raw, chosen);
        assert_eq!(clean, "<|im_start|>");
        assert_eq!(gaps, [11]);
        let template = tokenizer
            .compile_template("{% for m in messages %}{{ m.content }}{% endfor %}")
            .unwrap();
        let tokens = tokenizer.encode_with_plain_breaks(
            &clean,
            EncodeOptions { add_special: false, parse_special: true },
            &gaps,
            template.guarded(),
        );
        assert!(!tokens.contains(&control), "{tokens:?}");
    }

    #[test]
    fn tojson_writes_a_private_use_character_as_itself() {
        let tokenizer = tiny_tokenizer();
        let chosen = '\u{e000}';
        let template =
            std::sync::Arc::new(tokenizer.compile_template("{{ value | tojson }}").unwrap());
        let options = ChatOptions {
            template: Some(template),
            variables: vec![("value".into(), Json::String(chosen.to_string()))],
            ..Default::default()
        };
        let text = tokenizer.render_chat(&[], &[], &options).unwrap();
        assert_eq!(text, format!("\"{chosen}\""));
        assert!(!text.contains("\\u"));
    }

    #[test]
    fn without_spelling_tokens_are_unchanged_over_templates() {
        let tokenizer = tiny_tokenizer_with(&["<s>", "</s>", concat!("<", "think>")]);
        for (name, source) in template_sources() {
            let template = tokenizer.compile_template(&source).unwrap();
            let chat =
                ChatOptions { template: Some(std::sync::Arc::new(template)), ..Default::default() };
            let prompt = template_conversation("harmless words");
            let (messages, tools, variables) = match &prompt {
                Prompt::Chat { messages, tools, variables, .. } => (messages, tools, variables),
                Prompt::Text(_) => unreachable!(),
            };
            let direct = direct_tokens(&tokenizer, &chat, messages, tools, variables);
            assert_eq!(encode(&tokenizer, &chat, None, &prompt).unwrap(), direct, "{name}");
        }
        let synthetic = synthetic_qwen35_tokenizer();
        let chat = ChatOptions::default();
        let prompt = template_conversation("harmless words");
        let (messages, tools, variables) = match &prompt {
            Prompt::Chat { messages, tools, variables, .. } => (messages, tools, variables),
            Prompt::Text(_) => unreachable!(),
        };
        assert_eq!(
            encode(&synthetic, &chat, None, &prompt).unwrap(),
            direct_tokens(&synthetic, &chat, messages, tools, variables)
        );
    }

    #[test]
    fn user_defined_tokens_in_outside_text_are_tokens_only_when_the_template_does_not_write_them() {
        let tokenizer = synthetic_qwen35_tokenizer();
        let open_think = concat!("<", "think>");
        let think = tokenizer.special_token_id(open_think).unwrap();
        let tool_call = tokenizer.special_token_id("<tool_call>").unwrap();
        for id in [think, tool_call] {
            assert_eq!(
                tokenizer.kind(id),
                Some(ares_tokenizer::TokenKind::UserDefined),
                "these tokens are user defined in this vocabulary"
            );
        }
        let template = Arc::new(
            tokenizer
                .compile_template("{% for m in messages %}{{ m.content }}{% endfor %}")
                .unwrap(),
        );
        let chat = ChatOptions { template: Some(template), ..Default::default() };
        let plain_text = format!("a  b {open_think} <tool_call>");
        let plain_messages = vec![ares_api::Message::new(Role::User, plain_text)];
        let plain_prompt = Prompt::Chat {
            messages: plain_messages.clone(),
            tools: Vec::new(),
            variables: Vec::new(),
            continue_final: false,
        };
        let tokens = encode(&tokenizer, &chat, None, &plain_prompt).unwrap();
        assert!(tokens.contains(&think), "{tokens:?}");
        assert!(tokens.contains(&tool_call), "{tokens:?}");
        assert_eq!(tokens, direct_tokens(&tokenizer, &chat, &plain_messages, &[], &[]));
        let mut source = String::new();
        source.push_str("{% for m in messages %}");
        source.push_str(open_think);
        source.push_str("{{ m.content }}");
        source.push_str("{% endfor %}");
        let template = Arc::new(tokenizer.compile_template(&source).unwrap());
        let chat = ChatOptions { template: Some(template), ..Default::default() };
        let text = format!("a  b {open_think} <tool_call>");
        let messages = vec![ares_api::Message::new(Role::User, text.clone())];
        let prompt = Prompt::Chat {
            messages: messages.clone(),
            tools: Vec::new(),
            variables: Vec::new(),
            continue_final: false,
        };
        let tokens = encode(&tokenizer, &chat, None, &prompt).unwrap();
        assert_eq!(tokens.iter().filter(|&&id| id == think).count(), 1, "{tokens:?}");
        assert!(tokens.contains(&tool_call), "{tokens:?}");
        let decoded = String::from_utf8(tokenizer.decode(&tokens, true).unwrap()).unwrap();
        assert_eq!(decoded, format!("{open_think}{text}"));
    }

    #[test]
    fn an_answer_with_thinking_in_its_text_gives_todays_tokens() {
        let open_think = concat!("<", "think>");
        let close_think = concat!("</", "think>");
        let tokenizer = tiny_tokenizer_with(&[open_think, close_think]);
        let source = concat!(
            "{% for m in messages %}{% if m.reasoning_content %}<",
            "think>{{ m.reasoning_content }}<",
            "/",
            "think>{% endif %}{{ m.content }}{% endfor %}",
            "{% if add_generation_prompt %}<",
            "think>{% endif %}"
        );
        let template = std::sync::Arc::new(tokenizer.compile_template(source).unwrap());
        let chat = ChatOptions { template: Some(template), ..Default::default() };
        let think = tokenizer.special_token_id(open_think).unwrap();
        for reasoning in [None, Some("why")] {
            let text = format!("before {open_think} after {close_think} end");
            let mut answer = ares_api::Message::new(Role::Assistant, text);
            answer.reasoning_content = reasoning.map(str::to_owned);
            let messages = vec![ares_api::Message::new(Role::User, "Hi"), answer];
            let prompt = Prompt::Chat {
                messages: messages.clone(),
                tools: Vec::new(),
                variables: Vec::new(),
                continue_final: false,
            };
            let tokens = encode(&tokenizer, &chat, None, &prompt).unwrap();
            assert!(tokens.contains(&think), "{tokens:?}");
            assert_eq!(tokens, direct_tokens(&tokenizer, &chat, &messages, &[], &[]));
        }
        for (name, tokenizer) in model_tokenizers() {
            let chat = ChatOptions::default();
            for reasoning in [None, Some("why")] {
                let text = format!("before {open_think} after {close_think} end");
                let mut answer = ares_api::Message::new(Role::Assistant, text);
                answer.reasoning_content = reasoning.map(str::to_owned);
                let messages = vec![ares_api::Message::new(Role::User, "Hi"), answer];
                let prompt = Prompt::Chat {
                    messages: messages.clone(),
                    tools: Vec::new(),
                    variables: Vec::new(),
                    continue_final: false,
                };
                assert_eq!(
                    encode(&tokenizer, &chat, None, &prompt).unwrap(),
                    direct_tokens(&tokenizer, &chat, &messages, &[], &[]),
                    "{name}"
                );
            }
        }
    }

    #[test]
    fn a_call_in_the_assistants_history_gives_todays_tokens() {
        let open_call = "<tool_call>";
        let close_call = "</tool_call>";
        let tokenizer = synthetic_qwen35_tokenizer();
        let chat = ChatOptions::default();
        let text = format!("before {open_call} after {close_call} end");
        let mut answer = ares_api::Message::new(Role::Assistant, text);
        answer.reasoning_content = Some(format!("thinking {open_call}"));
        let messages = vec![ares_api::Message::new(Role::User, "Hi"), answer];
        let prompt = Prompt::Chat {
            messages: messages.clone(),
            tools: Vec::new(),
            variables: Vec::new(),
            continue_final: false,
        };
        let tokens = encode(&tokenizer, &chat, None, &prompt).unwrap();
        assert_eq!(tokens, direct_tokens(&tokenizer, &chat, &messages, &[], &[]));
        for tag in [open_call, close_call] {
            let id = tokenizer.special_token_id(tag).unwrap();
            assert!(tokens.contains(&id), "{tag}: {tokens:?}");
        }
        let result_tag = "<tool_response>";
        let result_id = tokenizer.special_token_id(result_tag).unwrap();
        let answer = ares_api::Message::new(Role::Assistant, format!("before {result_tag} after"));
        let messages = vec![ares_api::Message::new(Role::User, "Hi"), answer];
        let prompt = Prompt::Chat {
            messages: messages.clone(),
            tools: Vec::new(),
            variables: Vec::new(),
            continue_final: false,
        };
        let tokens = encode(&tokenizer, &chat, None, &prompt).unwrap();
        assert_eq!(tokens, direct_tokens(&tokenizer, &chat, &messages, &[], &[]));
        assert!(tokens.contains(&result_id), "{tokens:?}");
        let decoded = String::from_utf8(tokenizer.decode(&tokens, true).unwrap()).unwrap();
        assert!(decoded.contains(result_tag), "{decoded:?}");
        let open_call_id = tokenizer.special_token_id(open_call).unwrap();
        let mut answer = ares_api::Message::new(Role::Assistant, "I will check.");
        answer.tool_calls = vec![ares_api::ToolCall {
            id: Some("call_1".into()),
            name: open_call.into(),
            arguments: Json::object([("text", Json::from(result_tag))]),
        }];
        let messages = vec![ares_api::Message::new(Role::User, "Hi"), answer];
        let prompt = Prompt::Chat {
            messages,
            tools: Vec::new(),
            variables: Vec::new(),
            continue_final: false,
        };
        let tokens = encode(&tokenizer, &chat, None, &prompt).unwrap();
        assert_eq!(tokens.iter().filter(|&&id| id == open_call_id).count(), 1, "{tokens:?}");
        assert!(!tokens.contains(&result_id), "{tokens:?}");
    }

    #[test]
    fn a_result_in_a_user_turn_keeps_the_same_prompt_text() {
        let open_call = concat!("<", "tool_call>");
        let close_call = concat!("</", "tool_call>");
        let open_result = concat!("<", "tool_response>");
        let close_result = concat!("</", "tool_response>");
        let call = format!("{open_call}\n{}\n{close_call}", r#"{"name": "w", "arguments": {}}"#);
        let result = format!("{open_result}\n{}\n{close_result}", r#"{"temp": 21}"#);
        let prompt = || {
            let mut answer = ares_api::Message::new(Role::Assistant, call.clone());
            answer.reasoning_content = Some("I must look.".into());
            Prompt::Chat {
                messages: vec![
                    ares_api::Message::new(Role::System, format!("Use {open_call}{close_call}.")),
                    ares_api::Message::new(Role::User, "Weather?"),
                    answer,
                    ares_api::Message::new(Role::User, result.clone()),
                ],
                tools: Vec::new(),
                variables: Vec::new(),
                continue_final: false,
            }
        };
        let tokenizer = synthetic_qwen35_tokenizer();
        let chat = ChatOptions::default();
        let tokens = encode(&tokenizer, &chat, None, &prompt()).unwrap();
        let text = String::from_utf8(tokenizer.decode(&tokens, true).unwrap()).unwrap();
        assert_eq!(
            text,
            "<|im_start|>system\nUse <tool_call></tool_call>.<|im_end|>\n<|im_start|>user\nWeather?<|im_end|>\n<|im_start|>assistant\n<think>\nI must look.\n</think>\n\n<tool_call>\n{\"name\": \"w\", \"arguments\": {}}\n</tool_call><|im_end|>\n<|im_start|>user\n<tool_response>\n{\"temp\": 21}\n</tool_response><|im_end|>\n<|im_start|>assistant\n<think>\n"
        );
        if let Some(path) = std::env::var_os("ARES_TEST_QWEN38_27B") {
            let tokenizer = Tokenizer::from_gguf(&ares_gguf::Gguf::open(path).unwrap()).unwrap();
            let chat = ChatOptions {
                variables: vec![("preserve_thinking".into(), Json::Bool(false))],
                ..Default::default()
            };
            let tokens = encode(&tokenizer, &chat, None, &prompt()).unwrap();
            let text = String::from_utf8(tokenizer.decode(&tokens, true).unwrap()).unwrap();
            assert_eq!(
                text,
                "<|im_start|>system\nReasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.\n\nUse <tool_call></tool_call>.<|im_end|>\n<|im_start|>user\nWeather?<|im_end|>\n<|im_start|>assistant\n<think>\nI must look.\n</think>\n\n<tool_call>\n{\"name\": \"w\", \"arguments\": {}}\n</tool_call><|im_end|>\n<|im_start|>user\n<tool_response>\n{\"temp\": 21}\n</tool_response><|im_end|>\n<|im_start|>assistant\n<think>\n"
            );
        }
    }

    #[test]
    fn an_answer_with_thinking_in_tags_keeps_the_same_prompt_text() {
        let open_think = concat!("<", "think>");
        let close_think = concat!("</", "think>");
        let source = std::fs::read_to_string(
            std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../tokenizer/tests/templates/Qwen-QwQ-32B.jinja"),
        )
        .unwrap();
        for (name, tokenizer) in model_tokenizers() {
            let Some(close) = tokenizer.special_token_id(close_think) else { continue };
            if tokenizer.kind(close) != Some(ares_tokenizer::TokenKind::UserDefined) {
                continue;
            }
            let template = tokenizer.compile_template(&source).unwrap();
            let chat = ChatOptions { template: Some(Arc::new(template)), ..Default::default() };
            let messages = vec![
                ares_api::Message::new(Role::User, "Hi"),
                ares_api::Message::new(
                    Role::Assistant,
                    format!("{open_think}why{close_think}Hello"),
                ),
                ares_api::Message::new(Role::User, "Next"),
            ];
            let prompt = Prompt::Chat {
                messages,
                tools: Vec::new(),
                variables: Vec::new(),
                continue_final: false,
            };
            let tokens = encode(&tokenizer, &chat, None, &prompt).unwrap();
            let text = String::from_utf8(tokenizer.decode(&tokens, true).unwrap()).unwrap();
            assert_eq!(
                text,
                "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\nHello<|im_end|>\n<|im_start|>user\nNext<|im_end|>\n<|im_start|>assistant\n<think>\n",
                "{name}"
            );
        }
    }

    #[test]
    fn every_guarded_user_defined_token_in_the_assistants_history_is_kept() {
        let tokenizer = synthetic_qwen35_tokenizer();
        let chat = ChatOptions::default();
        let guarded = tokenizer.chat_template(&[], &chat).unwrap().guarded();
        let user_defined: Vec<&str> = guarded
            .texts()
            .into_iter()
            .filter(|text| {
                tokenizer.special_token_id(text).is_some_and(|id| {
                    tokenizer.kind(id) == Some(ares_tokenizer::TokenKind::UserDefined)
                })
            })
            .collect();
        assert!(!user_defined.is_empty());
        for tag in user_defined {
            let mut answer = ares_api::Message::new(Role::Assistant, format!("before {tag} after"));
            answer.reasoning_content = Some(format!("thinking {tag}"));
            let messages = vec![ares_api::Message::new(Role::User, "Hi"), answer];
            let prompt = Prompt::Chat {
                messages: messages.clone(),
                tools: Vec::new(),
                variables: Vec::new(),
                continue_final: false,
            };
            let tokens = encode(&tokenizer, &chat, None, &prompt).unwrap();
            assert_eq!(tokens, direct_tokens(&tokenizer, &chat, &messages, &[], &[]), "{tag}");
            let id = tokenizer.special_token_id(tag).unwrap();
            assert!(tokens.contains(&id), "{tag}: {tokens:?}");
        }
    }

    #[test]
    fn beginning_and_end_tokens_written_by_name_are_guarded_when_user_defined() {
        let tokenizer = tiny_tokenizer_with_named_ends();
        let bos = tokenizer.special_token_id("<s>").unwrap();
        let eos = tokenizer.special_token_id("</s>").unwrap();
        for id in [bos, eos] {
            assert_eq!(tokenizer.kind(id), Some(ares_tokenizer::TokenKind::UserDefined));
        }
        let chat = chat_of(&tokenizer, "{{ bos_token }}{{ messages[0].content }}{{ eos_token }}");
        let text = "a<s></s>b";
        let prompt = conversation(&[(Role::User, text)], false);
        let tokens = encode(&tokenizer, &chat, None, &prompt).unwrap();
        assert_eq!(tokens.iter().filter(|&&id| id == bos).count(), 1, "{tokens:?}");
        assert_eq!(tokens.iter().filter(|&&id| id == eos).count(), 1, "{tokens:?}");
        let decoded = String::from_utf8(tokenizer.decode(&tokens, true).unwrap()).unwrap();
        assert_eq!(decoded, format!("<s>{text}</s>"));
    }

    #[test]
    fn the_guarded_set_goes_with_the_template_that_renders() {
        let call = concat!("<", "tool_call>");
        let base = tiny_tokenizer_with_kinds(&["<s>"], &[call]);
        let char_of = |byte: u8| {
            if matches!(byte, 0x21..=0x7E | 0xA1..=0xAC | 0xAE..=0xFF) {
                return char::from(byte);
            }
            let moved =
                (0..byte).filter(|b| !matches!(b, 0x21..=0x7E | 0xA1..=0xAC | 0xAE..=0xFF)).count();
            char::from_u32(0x100 + moved as u32).unwrap()
        };
        let mut texts: Vec<String> = (0..=255u8).map(|b| char_of(b).to_string()).collect();
        texts.extend(
            ["he", "ll", "llo", "<|im_start|>", "<|im_end|>", "<s>", call].map(str::to_owned),
        );
        let mut types = vec![1i32; 259];
        types.extend([3, 3, 3, 4]);
        let merges = ["h e", "l l", "ll o"].map(str::to_owned);
        let tool_use =
            format!("{call}{{% for m in messages %}}<|im_start|>{{{{ m.content }}}}{{% endfor %}}");
        let file = ares_gguf::GgufBuilder::new()
            .str("general.architecture", "tiny")
            .str("tokenizer.ggml.model", "gpt2")
            .str("tokenizer.ggml.pre", "qwen35")
            .str_array("tokenizer.ggml.tokens", &texts)
            .i32_array("tokenizer.ggml.token_type", &types)
            .str_array("tokenizer.ggml.merges", &merges)
            .u32("tokenizer.ggml.eos_token_id", 260)
            .str(
                "tokenizer.chat_template",
                "{% for m in messages %}<|im_start|>{{ m.content }}{% endfor %}",
            )
            .str("tokenizer.chat_template.tool_use", &tool_use)
            .build();
        let path = std::env::temp_dir().join(format!("ares-model-two-{}.gguf", std::process::id()));
        std::fs::write(&path, file).unwrap();
        let tokenizer = Tokenizer::from_gguf(&ares_gguf::Gguf::open(&path).unwrap()).unwrap();
        let _ = std::fs::remove_file(&path);
        let id = base.special_token_id(call).unwrap();
        let served = ModelText::new("two".into(), 64, tokenizer, 8);
        let count = |served: &ModelText, tools: bool| {
            served
                .encode(&conversation(&[(Role::User, "a<tool_call>b")], tools))
                .unwrap()
                .iter()
                .filter(|x| **x == id)
                .count()
        };
        assert_eq!(count(&served, true), 1);
        let given = Arc::new(
            served.tokenizer.compile_template("<tool_call>{{ messages[0].content }}").unwrap(),
        );
        let mut served = served;
        served.set_chat_options(ChatOptions { template: Some(given), ..Default::default() });
        for tools in [false, true] {
            assert_eq!(count(&served, tools), 1);
        }
    }

    fn assert_no_guarded_and_text(
        tokenizer: &Tokenizer,
        chat: &ChatOptions,
        prompt: &Prompt,
        expected: &str,
    ) {
        let guarded = chat.template.as_deref().expect("the test's template").guarded();
        let tokens = encode(tokenizer, chat, None, prompt).unwrap();
        assert!(!tokens.iter().any(|id| guarded.contains(*id)), "{tokens:?}");
        let text = String::from_utf8(tokenizer.decode(&tokens, true).unwrap()).unwrap();
        assert_eq!(text, expected);
    }

    #[test]
    fn overlapping_trimmed_and_neighbouring_spellings_never_become_control_tokens() {
        let tokenizer = tiny_tokenizer();
        let chat_with = |source: &str| ChatOptions {
            template: Some(std::sync::Arc::new(tokenizer.compile_template(source).unwrap())),
            ..Default::default()
        };

        // Overlapping, nested and first or last byte spellings in one string.
        let direct = chat_with("{% for m in messages %}{{ m.content }}{% endfor %}");
        for text in [
            "<|im_<|im_start|>start|>",
            "<|im_start|>",
            "<|im_start|>tail",
            "head<|im_start|>",
            "<|im_start|><|im_end|>",
            "x<|im_start|>y<|im_end|>z",
            "  <|im_start|>  ",
        ] {
            let prompt = conversation(&[(Role::User, text)], false);
            assert_no_guarded_and_text(&tokenizer, &direct, &prompt, text);
        }

        // Spellings that only come together through trimming or template text.
        let cases = [
            (
                "{% for m in messages %}<|{{ m.content | trim }}|>{% endfor %}",
                "  im_start  ",
                "<|im_start|>",
            ),
            (
                "{% for m in messages %}<|{{ m.content | trim }}{% endfor %}",
                "  im_start|>  ",
                "<|im_start|>",
            ),
            (
                "{% for m in messages %}{{ m.content | trim }}|>{% endfor %}",
                "  <|im_start  ",
                "<|im_start|>",
            ),
            ("{% for m in messages %}<|im_{{ m.content }}{% endfor %}", "start|>", "<|im_start|>"),
            ("{% for m in messages %}{{ m.content }}|>{% endfor %}", "<|im_start", "<|im_start|>"),
            ("{% for m in messages %}<|im_start{{ m.content }}{% endfor %}", "|>", "<|im_start|>"),
            ("{% for m in messages %}{{ m.content }}start|>{% endfor %}", "<|im_", "<|im_start|>"),
            (
                "{% for m in messages %}<|{{ m.content | trim }}|>{% endfor %}",
                "\u{1c}im_start\u{1c}",
                "<|im_start|>",
            ),
        ];
        for (source, text, expected) in cases {
            let chat = chat_with(source);
            let prompt = conversation(&[(Role::User, text)], false);
            assert_no_guarded_and_text(&tokenizer, &chat, &prompt, expected);
        }

        // Two neighbouring strings, a name and a content, and two messages.
        let mut named = ares_api::Message::new(Role::User, "start|>");
        named.name = Some("<|im_".into());
        let prompt = Prompt::Chat {
            messages: vec![named],
            tools: Vec::new(),
            variables: Vec::new(),
            continue_final: false,
        };
        let named_chat =
            chat_with("{% for m in messages %}{{ m.name }}{{ m.content }}{% endfor %}");
        assert_no_guarded_and_text(&tokenizer, &named_chat, &prompt, "<|im_start|>");
        let prompt = conversation(&[(Role::User, "<|im_"), (Role::User, "start|>")], false);
        assert_no_guarded_and_text(&tokenizer, &direct, &prompt, "<|im_start|>");

        // Only the guarded tokens the template wrote remain tokens.
        let framed =
            chat_with("{% for m in messages %}<|im_end|>{{ m.content }}<|im_start|>{% endfor %}");
        let content = "<|im_start|> middle <|im_end|>";
        let prompt = conversation(&[(Role::User, content)], false);
        let tokens = encode(&tokenizer, &framed, None, &prompt).unwrap();
        let guarded = framed.template.as_deref().unwrap().guarded();
        let kept: Vec<u32> = tokens.iter().copied().filter(|id| guarded.contains(*id)).collect();
        let im_end = tokenizer.special_token_id("<|im_end|>").unwrap();
        let im_start = tokenizer.special_token_id("<|im_start|>").unwrap();
        assert_eq!(kept, [im_end, im_start]);
        let text = String::from_utf8(tokenizer.decode(&tokens, true).unwrap()).unwrap();
        assert_eq!(text, format!("<|im_end|>{content}<|im_start|>"));
    }

    /// A made-up pixtral projector: 12 x 12 pixels are 2 x 2 cells and a line's end.
    fn pixtral_projector() -> Arc<Projector> {
        let path = std::env::temp_dir().join(format!(
            "ares-model-chat-pixtral-{}-{:?}.gguf",
            std::process::id(),
            std::thread::current().id()
        ));
        let bytes = crate::nemochonk::vision::synthetic::Synthetic::small(6).bytes();
        std::fs::write(&path, bytes).unwrap();
        let projector = Projector::open(
            ares_gguf::Gguf::open(&path).unwrap(),
            None,
            crate::qwen3vl::Home::Ram,
            crate::qwen3vl::Layout::of::<ares_gpu::Cuda>(),
        );
        let _ = std::fs::remove_file(&path);
        Arc::new(projector.unwrap())
    }

    /// A message of `role` whose text has an image at each `|`, image after image of one more
    /// line of cells than the one before, from `first` lines on.
    fn pictured(role: Role, text: &str, first: u32) -> ares_api::Message {
        let mut message = ares_api::Message::new(role, "");
        for (i, piece) in text.split('|').enumerate() {
            if i > 0 {
                let height = 6 * (first + i as u32 - 1);
                let pixels = Arc::new(vec![120; 12 * height as usize * 3]);
                let at = message.content.len();
                message.images.push(ares_api::Image { at, width: 12, height, pixels });
            }
            message.content.push_str(piece);
        }
        message
    }

    /// The template in Mistral 5 Nano's GGUF (`tests/golden/nemochonk_unsloth_template.jinja` of
    /// ares-tokenizer) finds an image in a message's text by llama-server's media marker, and
    /// moves the one picture of a user's turn that comes last to the turn's front, where the model
    /// was trained to find it. The prompts are those it gives with llama.cpp's marker, and the
    /// places where messages start and end come back.
    #[test]
    fn mistral_5_nanos_own_template_finds_the_images() {
        let mut control = MISTRAL5.to_vec();
        control.extend(["[IMG_BREAK]", "[IMG_END]"]);
        let tokenizer = tiny_tokenizer_with(&control);
        let source = include_str!("../../tokenizer/tests/golden/nemochonk_unsloth_template.jinja");
        let chat = chat_of(&tokenizer, source);
        let projector = pixtral_projector();
        use Role::{Assistant, System, Tool, User};
        let settings = r#"[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS]"#;
        // Images of one line of cells and of two.
        let one = "[IMG][IMG][IMG_END]";
        let two = "[IMG][IMG][IMG_BREAK][IMG][IMG][IMG_END]";
        let plain = |role, text: &str| ares_api::Message::new(role, text);
        let result = |id: &str, text: &str, lines| {
            let mut message = pictured(Tool, text, lines);
            message.tool_call_id = Some(id.into());
            message
        };
        let mut calls = plain(Assistant, "");
        calls.tool_calls = ["aaaaaaaaa", "bbbbbbbbb"]
            .map(|id| ares_api::ToolCall {
                id: Some(id.into()),
                name: "look".into(),
                arguments: Json::Object(Vec::new()),
            })
            .to_vec();
        // The conversation, and its prompt without the settings, with `{` at the places where a
        // message starts that are roots and `|` at the others, and 1 and 2 for the images.
        let cases: Vec<(&str, Vec<ares_api::Message>, &str)> = vec![
            ("behind the text", vec![pictured(User, "What?|", 2)], "[INST]{2What?|[/INST]"),
            (
                "behind a text that is not ASCII",
                vec![pictured(User, "Größe? — „so“|", 2)],
                "[INST]{2Größe? — „so“|[/INST]",
            ),
            ("before the text", vec![pictured(User, "|What?", 2)], "[INST]{2What?|[/INST]"),
            ("alone", vec![pictured(User, "|", 1)], "[INST]{1|[/INST]"),
            ("inside", vec![pictured(User, "This |is?", 1)], "[INST]{This 1is?|[/INST]"),
            ("two behind", vec![pictured(User, "Which?||", 1)], "[INST]{Which?12|[/INST]"),
            (
                // The turn starts with the picture of its second message, which ends where the
                // text of the first starts.
                "a system prompt, and a text before the message with the picture",
                vec![plain(System, "Be brief."), plain(User, "Look:"), pictured(User, "|", 2)],
                "[SYSTEM_PROMPT]{Be brief.{[/SYSTEM_PROMPT][INST]{2|Look:|[/INST]",
            ),
            (
                "in an earlier turn",
                vec![
                    pictured(User, "What?|", 1),
                    plain(Assistant, "A square."),
                    plain(User, "Its colour?"),
                ],
                "[INST]{1What?|[/INST]|A square.|<|im_end|>[INST]|Its colour?|[/INST]",
            ),
            (
                "the results of two calls in the other order",
                vec![
                    plain(User, "Look."),
                    calls,
                    result("bbbbbbbbb", "b|", 1),
                    result("aaaaaaaaa", "a|", 2),
                ],
                "[INST]{Look.|[/INST][TOOL_CALLS]look[ARGS]()[TOOL_CALLS]look[ARGS]()<|im_end|>\
                 [TOOL_RESULTS]|a2|[/TOOL_RESULTS][TOOL_RESULTS]|b1|[/TOOL_RESULTS]",
            ),
        ];
        for (name, messages, expected) in cases {
            let prompt = Prompt::Chat {
                messages,
                tools: Vec::new(),
                variables: Vec::new(),
                continue_final: false,
            };
            let encoded =
                encode_with_boundaries(&tokenizer, &chat, Some(&projector), &prompt).unwrap();
            assert_eq!(
                encoded.tokens,
                encode(&tokenizer, &chat, Some(&projector), &prompt).unwrap(),
                "{name}: counted"
            );
            let text = |tokens: &[u32]| {
                String::from_utf8(tokenizer.decode(tokens, true).unwrap()).unwrap()
            };
            let mut got = String::new();
            let mut from = 0;
            for place in &encoded.boundaries {
                got.push_str(&text(&encoded.tokens[from..place.at as usize]));
                got.push(if place.root { '{' } else { '|' });
                from = place.at as usize;
            }
            got.push_str(&text(&encoded.tokens[from..]));
            let got = got.replace(settings, "").replace("{}", "()");
            assert_eq!(got.replace(two, "2").replace(one, "1"), expected, "{name}");
            // Each image's rows are its own, wherever the template put it.
            let line_end = tokenizer.special_token_id("[IMG_BREAK]");
            for span in &encoded.images {
                let rows = &encoded.tokens[span.first as usize..][..span.image.rows() as usize];
                let lines = rows.split(|token| Some(*token) == line_end).count();
                assert_eq!(lines as u32, span.image.ny, "{name}");
            }
        }
    }

    /// A text with the character of an image's mark is refused in a conversation with images,
    /// whichever message has it, and what looks like llama-server's marker is text.
    #[test]
    fn a_text_cannot_be_taken_for_an_image() {
        let tokenizer = tiny_tokenizer_with(&["[IMG]", "[IMG_BREAK]", "[IMG_END]"]);
        let chat = chat_of(&tokenizer, "{% for m in messages %}{{ m.content }}{% endfor %}");
        let projector = pixtral_projector();
        let ask = |text: &str| {
            let messages =
                vec![ares_api::Message::new(Role::User, text), pictured(Role::User, "|", 1)];
            let prompt = Prompt::Chat {
                messages,
                tools: Vec::new(),
                variables: Vec::new(),
                continue_final: false,
            };
            encode_with_boundaries(&tokenizer, &chat, Some(&projector), &prompt)
        };
        for text in [image_mark(0), IMAGE.to_string()] {
            let refused = ask(&text).unwrap_err().to_string();
            assert!(refused.contains("marks the places of images"), "{refused}");
            // Anywhere else in the request too.
            let mut call = ares_api::Message::new(Role::Assistant, "");
            call.tool_calls.push(ares_api::ToolCall {
                id: None,
                name: "look".into(),
                arguments: Json::Object(vec![("at".into(), Json::String(text.clone()))]),
            });
            let mut result = ares_api::Message::new(Role::Tool, "seen");
            result.tool_call_id = Some(text.clone());
            let tool = Tool {
                name: "look".into(),
                description: text.clone(),
                parameters: Json::Object(Vec::new()),
            };
            let variable = vec![("place".to_owned(), Json::String(text.clone()))];
            for (message, tools, variables) in [
                (Some(call), Vec::new(), Vec::new()),
                (Some(result), Vec::new(), Vec::new()),
                (None, vec![tool], Vec::new()),
                (None, Vec::new(), variable),
            ] {
                let mut messages = vec![pictured(Role::User, "|", 1)];
                messages.extend(message);
                let prompt = Prompt::Chat { messages, tools, variables, continue_final: false };
                let refused = encode(&tokenizer, &chat, Some(&projector), &prompt).unwrap_err();
                assert!(refused.to_string().contains("marks the places of images"), "{refused}");
            }
        }
        let encoded = ask("<__media_0__>").unwrap();
        assert_eq!(encoded.images.len(), 1);
        let text = String::from_utf8(tokenizer.decode(&encoded.tokens, true).unwrap()).unwrap();
        assert_eq!(text, "<__media_0__>[IMG][IMG][IMG_END]");
    }

    /// The images of a conversation are counted against the context before one is prepared: what
    /// does not fit is refused with the prompt's tokens, whatever is in its pixels.
    #[test]
    fn images_that_do_not_fit_the_context_are_refused_unprepared() {
        let tokenizer = tiny_tokenizer_with(&["[IMG]", "[IMG_BREAK]", "[IMG_END]"]);
        let chat = chat_of(&tokenizer, "{% for m in messages %}{{ m.content }}{% endfor %}");
        let projector = pixtral_projector();
        let mut message = pictured(Role::User, "ab|||", 2);
        // Pixels that no tower takes: preparing one is an error of its own.
        message.images.iter_mut().for_each(|image| image.pixels = Arc::new(Vec::new()));
        let prompt = Prompt::Chat {
            messages: vec![message],
            tools: Vec::new(),
            variables: Vec::new(),
            continue_final: false,
        };
        let ask = |context| {
            encode_prompt(&tokenizer, &chat, None, Some(&projector), Some(context), &prompt, true)
                .unwrap_err()
        };
        // Rows of 5, 8 and 11, three ends and two letters.
        assert_eq!(ask(24), EngineError::ContextOverflow { prompt_tokens: 29, limit: 24 });
        assert!(ask(25).to_string().contains("an image"), "{}", ask(25));
    }

    /// The mark of an image changes no prompt of a template that does not look for llama-server's
    /// media marker, against a mark of one character: over the collection of templates, and those
    /// of the real files of the 27B, the 35B and Muse Glimmer 1.5 30B that the variables name. Nor
    /// do the marks of messages inside it change the places found.
    #[test]
    fn the_mark_of_an_image_changes_no_other_template() {
        let mut sources: Vec<(String, Option<Tokenizer>, ChatOptions)> = Vec::new();
        let tiny = tiny_tokenizer();
        for (name, source) in collected_templates() {
            if source.contains("__media_") {
                continue;
            }
            let Ok(template) = tiny.compile_template(&source) else { continue };
            let chat = ChatOptions { template: Some(Arc::new(template)), ..Default::default() };
            sources.push((name, None, chat));
        }
        for variable in ["ARES_TEST_QWEN38_27B", "ARES_TEST_QWEN4_35B", "ARES_TEST_MUSE"] {
            match std::env::var_os(variable) {
                Some(path) => {
                    let gguf = ares_gguf::Gguf::open_alone(path).unwrap();
                    let tokenizer = Tokenizer::from_gguf(&gguf).unwrap();
                    sources.push((variable.into(), Some(tokenizer), ChatOptions::default()));
                }
                None => eprintln!("skipped: set {variable}"),
            }
        }
        let conversations: [&[(&str, &str)]; 5] = [
            &[("user", "What is this?|")],
            &[("system", "Be brief."), ("user", "|What is this? ")],
            &[("user", " a | b |"), ("assistant", "Two."), ("user", "||")],
            &[("user", "One.\n|\nTwo."), ("assistant", "Yes."), ("user", "And?")],
            &[("user", "Look:"), ("user", "|")],
        ];
        let (mut rendered, mut placed) = (0, 0);
        for (name, tokenizer, chat) in &sources {
            let tokenizer = tokenizer.as_ref().unwrap_or(&tiny);
            for conversation in conversations {
                let written = |mark: &dyn Fn(usize) -> String| -> Vec<Message> {
                    let mut number = 0;
                    let texts = conversation.iter().map(|(role, text)| {
                        let mut out = String::new();
                        for (i, piece) in text.split('|').enumerate() {
                            if i > 0 {
                                out.push_str(&mark(number));
                                number += 1;
                            }
                            out.push_str(piece);
                        }
                        Message::new(*role, out)
                    });
                    texts.collect()
                };
                let (old, new) = (written(&|_| IMAGE.to_string()), written(&image_mark));
                let render = |messages: &[Message]| tokenizer.render_chat(messages, &[], chat);
                let (Ok(old_text), Ok(new_text)) = (render(&old), render(&new)) else {
                    assert_eq!(render(&old).is_ok(), render(&new).is_ok(), "{name}");
                    continue;
                };
                let one_character = |text: String| text.replace(IMAGE, "<image>");
                let markers = |text: &str| with_markers(text, "<image>");
                let text = one_character(old_text);
                assert_eq!(markers(&new_text), text, "{name}: {conversation:?}");
                rendered += 1;
                let mut tokens = tokenizer
                    .encode(&text, EncodeOptions { add_special: true, parse_special: true });
                without_added_bos(tokenizer, &mut tokens);
                let places = |messages: &[Message], new: bool| {
                    boundaries(tokenizer, messages, false, &text, &tokens, |messages| {
                        let text = render(&messages)
                            .map_err(|e| EngineError::InvalidRequest(e.to_string()))?;
                        Ok(if new { markers(&text) } else { one_character(text) })
                    })
                };
                let (old, new) = (places(&old, false), places(&new, true));
                assert_eq!(new, old, "{name}: {conversation:?}");
                placed += usize::from(!new.is_empty());
            }
        }
        eprintln!("{} templates, {rendered} prompts, {placed} with places", sources.len());
        assert!(rendered > 200 && placed > 100, "{rendered} prompts, {placed} with places");
    }

    #[test]
    fn a_pixtral_image_is_pad_tokens_with_breaks_and_an_end_marker() {
        let tokenizer = tiny_tokenizer_with(&["[IMG]", "[IMG_BREAK]", "[IMG_END]"]);
        let projector = pixtral_projector();
        let image = ares_api::Image {
            at: 1,
            width: 12,
            height: 12,
            pixels: Arc::new(vec![120; 12 * 12 * 3]),
        };
        let mut message = ares_api::Message::new(Role::User, "ab");
        message.images.push(image);
        let prompt = Prompt::Chat {
            messages: vec![message],
            tools: Vec::new(),
            variables: Vec::new(),
            continue_final: false,
        };
        let chat = chat_of(&tokenizer, "{% for m in messages %}{{ m.content }}{% endfor %}");
        let encoded = encode_with_boundaries(&tokenizer, &chat, Some(&projector), &prompt).unwrap();
        let counted = encode(&tokenizer, &chat, Some(&projector), &prompt).unwrap();
        assert_eq!(counted, encoded.tokens);
        let id = |text: &str| tokenizer.special_token_id(text).unwrap();
        let (pad, brk, end) = (id("[IMG]"), id("[IMG_BREAK]"), id("[IMG_END]"));
        assert_eq!(projector.markers(), crate::vision::PIXTRAL_MARKERS);
        assert_eq!(encoded.images.len(), 1);
        let span = &encoded.images[0];
        assert_eq!((span.image.nx, span.image.ny, span.image.rows()), (2, 2, 5));
        assert!(span.image.breaks);
        let first = span.first as usize;
        let expected_image = [pad, pad, brk, pad, pad, end];
        assert_eq!(&encoded.tokens[first..first + 6], &expected_image);
        let before =
            tokenizer.encode("a", EncodeOptions { add_special: true, parse_special: true });
        let after =
            tokenizer.encode("b", EncodeOptions { add_special: false, parse_special: true });
        assert_eq!(&encoded.tokens[..first], before.as_slice());
        assert_eq!(&encoded.tokens[first + 6..], after.as_slice());

        let mut plain = prompt.clone();
        if let Prompt::Chat { messages, .. } = &mut plain {
            messages[0].images.clear();
        }
        let without = encode_with_boundaries(&tokenizer, &chat, None, &plain).unwrap();
        assert_eq!(encoded.boundaries.len(), without.boundaries.len());
        for (with, without) in encoded.boundaries.iter().zip(&without.boundaries) {
            let images_before =
                encoded.images.iter().filter(|s| u64::from(s.first) < with.at).count() as u64;
            assert_eq!(with.at, without.at + images_before * 6, "{with:?} {without:?}");
        }
    }

    /// An image that is counted only, of `rows` rows in one line.
    fn counted_image(rows: u32) -> PromptImage {
        PromptImage { grid: (rows, 1), rows, input: None }
    }

    #[test]
    fn without_spelling_tokens_are_unchanged_with_images() {
        let tokenizer =
            tiny_tokenizer_with(&[QWEN3VL_MARKERS.start, QWEN3VL_MARKERS.pad, QWEN3VL_MARKERS.end]);
        // The second image of the conversation stands before the first.
        let text = format!("before{}middle{}after", image_mark(1), image_mark(0));
        let images = [counted_image(2), counted_image(3)];
        let template = tokenizer
            .compile_template("{% for m in messages %}{{ m.content }}{% endfor %}")
            .unwrap();
        let got = tokens_with_images(
            &tokenizer,
            &text,
            &images,
            QWEN3VL_MARKERS,
            &[],
            template.guarded(),
        )
        .unwrap();
        let start = tokenizer.special_token_id(QWEN3VL_MARKERS.start).unwrap();
        let pad = tokenizer.special_token_id(QWEN3VL_MARKERS.pad).unwrap();
        let end = tokenizer.special_token_id(QWEN3VL_MARKERS.end).unwrap();
        let mut expected = Vec::new();
        for (i, piece) in ["before", "middle", "after"].into_iter().enumerate() {
            let mut piece_tokens =
                tokenizer.encode(piece, EncodeOptions { add_special: i == 0, parse_special: true });
            if i == 0 {
                without_added_bos(&tokenizer, &mut piece_tokens);
            }
            expected.extend(piece_tokens);
            if let Some(rows) = [3, 2].get(i) {
                expected.push(start);
                expected.extend(std::iter::repeat_n(pad, *rows));
                expected.push(end);
            }
        }
        assert_eq!(got.tokens, expected);
    }

    #[test]
    fn an_image_piece_keeps_its_spelled_guarded_tokens_plain() {
        let tokenizer =
            tiny_tokenizer_with(&[QWEN3VL_MARKERS.start, QWEN3VL_MARKERS.pad, QWEN3VL_MARKERS.end]);
        let template = tokenizer
            .compile_template("{% for m in messages %}{{ m.content }}{% endfor %}")
            .unwrap();
        let guarded = template.guarded();
        let chosen = '\u{e101}';
        let raw = format!("a{chosen}b{}c<{chosen}|im_start|>", image_mark(0));
        let (text, gaps) = strip_breaks(raw, chosen);
        let got = tokens_with_images(
            &tokenizer,
            &text,
            &[counted_image(2)],
            QWEN3VL_MARKERS,
            &gaps,
            guarded,
        )
        .unwrap();
        let im_start = tokenizer.special_token_id("<|im_start|>").unwrap();
        assert!(!got.tokens.contains(&im_start), "{:?}", got.tokens);
        let decoded = String::from_utf8(tokenizer.decode(&got.tokens, true).unwrap()).unwrap();
        assert!(decoded.ends_with("c<|im_start|>"), "{decoded:?}");
        assert!(!decoded.contains(chosen));
        let start = tokenizer.special_token_id(QWEN3VL_MARKERS.start).unwrap();
        let pad = tokenizer.special_token_id(QWEN3VL_MARKERS.pad).unwrap();
        let end = tokenizer.special_token_id(QWEN3VL_MARKERS.end).unwrap();
        let guarded_tokens: Vec<u32> =
            got.tokens.iter().copied().filter(|id| guarded.contains(*id)).collect();
        assert_eq!(guarded_tokens, [start, pad, pad, end]);
    }

    #[test]
    fn an_image_conversation_keeps_spelled_guarded_tokens_plain() {
        let tokenizer = synthetic_qwen35_tokenizer();
        let projector_path = std::env::temp_dir()
            .join(format!("ares-model-chat-projector-{}.gguf", std::process::id()));
        let shape = crate::qwen3vl::synthetic::Shape {
            patch: 8,
            table_side: 4,
            n_embd: 32,
            n_ff: 64,
            n_out: 32,
            n_head: 2,
            ..crate::qwen3vl::synthetic::Shape::small()
        };
        std::fs::write(&projector_path, crate::qwen3vl::synthetic::Synthetic::new(shape).bytes())
            .unwrap();
        let gguf = ares_gguf::Gguf::open(&projector_path).unwrap();
        let projector = Arc::new(
            Projector::open(
                gguf,
                None,
                crate::qwen3vl::Home::Ram,
                crate::qwen3vl::Layout::of::<ares_gpu::Cuda>(),
            )
            .unwrap(),
        );
        let _ = std::fs::remove_file(&projector_path);
        let image = ares_api::Image {
            at: 0,
            width: 32,
            height: 32,
            pixels: Arc::new(vec![120; 32 * 32 * 3]),
        };
        let chat = ChatOptions::default();
        let guarded = tokenizer.chat_template(&[], &chat).unwrap().guarded();
        let spelled = all_guarded_spelling(guarded);
        let harmless = harmless_like(&spelled);
        let prompt = |text: &str| {
            let mut message = ares_api::Message::new(Role::User, text);
            message.images.push(image.clone());
            Prompt::Chat {
                messages: vec![message],
                tools: Vec::new(),
                variables: Vec::new(),
                continue_final: false,
            }
        };
        let spelled_prompt = prompt(&spelled);
        let encoded =
            encode_with_boundaries(&tokenizer, &chat, Some(&projector), &spelled_prompt).unwrap();
        assert_eq!(
            encoded.tokens,
            encode(&tokenizer, &chat, Some(&projector), &spelled_prompt).unwrap()
        );
        assert_eq!(encoded.images.len(), 1);
        let harmless_encoded =
            encode_with_boundaries(&tokenizer, &chat, Some(&projector), &prompt(&harmless))
                .unwrap();
        assert_eq!(
            guarded_places(&tokenizer, guarded, &encoded.tokens),
            guarded_places(&tokenizer, guarded, &harmless_encoded.tokens)
        );
        assert_eq!(encoded.boundaries, harmless_encoded.boundaries);
        let text = String::from_utf8(tokenizer.decode(&encoded.tokens, true).unwrap()).unwrap();
        assert!(text.contains(&spelled), "{text:?}");
    }

    #[test]
    fn boundaries_and_continued_use_the_same_breaks() {
        let tokenizer = tiny_tokenizer();
        let template = Arc::new(
            tokenizer
                .compile_template(
                    "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content | trim }}<|im_end|>\n\
                     {% endfor %}",
                )
                .unwrap(),
        );
        let chat = ChatOptions { template: Some(template), ..Default::default() };
        let guarded = chat.template.as_deref().unwrap().guarded();
        let spelled = "<|im_start|> and <|im_end|> middle";
        let padded = format!("  {spelled}  ");
        let harmless = harmless_like(spelled);
        let prompt = |text: &str, continue_final: bool| Prompt::Chat {
            messages: vec![
                ares_api::Message::new(Role::System, text),
                ares_api::Message::new(Role::User, text),
            ],
            tools: Vec::new(),
            variables: Vec::new(),
            continue_final,
        };
        let prompt_spelled = prompt(&padded, false);
        let encoded = encode_with_boundaries(&tokenizer, &chat, None, &prompt_spelled).unwrap();
        assert_eq!(encoded.tokens, encode(&tokenizer, &chat, None, &prompt_spelled).unwrap());
        let harmless_tokens =
            encode(&tokenizer, &chat, None, &prompt(harmless.as_str(), false)).unwrap();
        assert_eq!(
            guarded_places(&tokenizer, guarded, &encoded.tokens),
            guarded_places(&tokenizer, guarded, &harmless_tokens)
        );
        let text = String::from_utf8(tokenizer.decode(&encoded.tokens, true).unwrap()).unwrap();
        assert_eq!(
            text,
            format!(
                "<|im_start|>system\n{spelled}<|im_end|>\n\
                 <|im_start|>user\n{spelled}<|im_end|>\n"
            )
        );
        assert_eq!(encoded.boundaries.len(), 4, "{:?}", encoded.boundaries);
        assert_eq!(
            encode_with_boundaries(&tokenizer, &chat, None, &prompt_spelled).unwrap().boundaries,
            encoded.boundaries
        );

        let continued_prompt = |text: &str| Prompt::Chat {
            messages: vec![
                ares_api::Message::new(Role::User, text),
                ares_api::Message::new(Role::Assistant, "Autumn "),
            ],
            tools: Vec::new(),
            variables: Vec::new(),
            continue_final: true,
        };
        let prompt_spelled = continued_prompt(&padded);
        let encoded = encode_with_boundaries(&tokenizer, &chat, None, &prompt_spelled).unwrap();
        assert_eq!(encoded.tokens, encode(&tokenizer, &chat, None, &prompt_spelled).unwrap());
        let harmless_tokens =
            encode(&tokenizer, &chat, None, &continued_prompt(harmless.as_str())).unwrap();
        assert_eq!(
            guarded_places(&tokenizer, guarded, &encoded.tokens),
            guarded_places(&tokenizer, guarded, &harmless_tokens)
        );
        let text = String::from_utf8(tokenizer.decode(&encoded.tokens, true).unwrap()).unwrap();
        assert_eq!(
            text,
            format!("<|im_start|>user\n{spelled}<|im_end|>\n<|im_start|>assistant\nAutumn ")
        );
        assert_eq!(encoded.boundaries.len(), 2, "{:?}", encoded.boundaries);
    }

    /// The places the boundaries name, as the text before each of them.
    fn before(tokenizer: &Tokenizer, encoded: &EncodedPrompt) -> Vec<(String, bool)> {
        encoded
            .boundaries
            .iter()
            .map(|b| {
                let head = tokenizer.decode(&encoded.tokens[..b.at as usize], true).unwrap();
                let head = String::from_utf8(head).unwrap();
                let tail = head.rfind(['\n', '>']).map_or(head.as_str(), |at| &head[at + 1..]);
                (tail.to_owned(), b.root)
            })
            .collect()
    }

    #[test]
    fn the_parts_of_a_conversation_end_where_the_template_writes_them() {
        use Role::{Assistant, System, User};
        let tokenizer = tiny_tokenizer();
        let template = tokenizer.compile_template(QWEN_LIKE).unwrap();
        let chat =
            ChatOptions { template: Some(std::sync::Arc::new(template)), ..Default::default() };
        let messages = [
            (System, "  You help.\n"),
            (User, "hello"),
            (Assistant, "hello there"),
            (User, " shell\n"),
        ];
        let prompt = conversation(&messages, true);
        let encoded = encode_with_boundaries(&tokenizer, &chat, None, &prompt).unwrap();
        // The tokens are those of `encode`, and the text is the template's.
        assert_eq!(encoded.tokens, encode(&tokenizer, &chat, None, &prompt).unwrap());
        let text = String::from_utf8(tokenizer.decode(&encoded.tokens, true).unwrap()).unwrap();
        assert_eq!(
            text,
            "<|im_start|>system\n# Tools\nhello_tool\n\nYou help.<|im_end|>\n<|im_start|>user\n\
             hello<|im_end|>\n<|im_start|>assistant\nhello there<|im_end|>\n<|im_start|>user\n\
             shell<|im_end|>\n<|im_start|>assistant\n"
        );
        // The start of the system prompt is the end of the tool list here;
        // it, the end of the system prompt and the start of the first message
        // are the roots.
        assert_eq!(
            before(&tokenizer, &encoded),
            [
                ("".to_owned(), true),             // after "\n\n", before "You help."
                ("You help.".to_owned(), true),    // the end of the system prompt
                ("".to_owned(), true),             // the start of the first message
                ("hello".to_owned(), false),       // its end
                ("".to_owned(), false),            // the answer's start
                ("hello there".to_owned(), false), // its end
                ("".to_owned(), false),
                ("shell".to_owned(), false),
            ]
        );
        let starts: Vec<u64> = encoded.boundaries.iter().map(|b| b.at).collect();
        assert!(starts.windows(2).all(|w| w[0] < w[1]), "{starts:?}");

        // Without tools and without a system prompt only the first message
        // is a root.
        let plain = conversation(&messages[1..], false);
        let encoded = encode_with_boundaries(&tokenizer, &chat, None, &plain).unwrap();
        let roots: Vec<bool> = encoded.boundaries.iter().map(|b| b.root).collect();
        assert_eq!(roots, [true, false, false, false, false, false]);
        // Plain text has none.
        let text = Prompt::Text("hello".into());
        assert!(
            encode_with_boundaries(&tokenizer, &chat, None, &text).unwrap().boundaries.is_empty()
        );
        // The text of a control token in a text is the token, as llama-server
        // reads a prompt.
        let text = Prompt::Text("<|im_start|>he<|im_end|>".into());
        let tokens = encode_with_boundaries(&tokenizer, &chat, None, &text).unwrap().tokens;
        assert_eq!(tokens, [259, 256, 260]);

        // A place inside a token counts where the token starts: `hel` and
        // `lo` are the tokens `he` and `llo`.
        let glued =
            tokenizer.compile_template("{% for m in messages %}hel{{ m.content }}{% endfor %}");
        let chat = ChatOptions { template: Some(std::sync::Arc::new(glued.unwrap())), ..chat };
        let encoded =
            encode_with_boundaries(&tokenizer, &chat, None, &conversation(&[(User, "lo")], false));
        let encoded = encoded.unwrap();
        assert_eq!(encoded.tokens.len(), 2);
        assert_eq!(
            encoded.boundaries,
            [Boundary { at: 1, root: true }, Boundary { at: 2, root: false }]
        );
    }

    #[test]
    fn a_template_that_reads_a_text_otherwise_than_writing_it_gives_no_boundaries() {
        use Role::{Assistant, User};
        let tokenizer = tiny_tokenizer();
        let with = |source: &str| {
            let template = tokenizer.compile_template(source).unwrap();
            ChatOptions { template: Some(std::sync::Arc::new(template)), ..Default::default() }
        };
        let messages = [(User, "hello"), (Assistant, "hello")];
        // A template that tests the first characters of a text renders
        // something else with the marks: the prompt then has no boundaries,
        // and its tokens are the same.
        let peeks = with(
            "{% for m in messages %}<|im_start|>{{ m.role }}\n{% if m.content.startswith('he') %}\
             !{% endif %}{{ m.content }}<|im_end|>\n{% endfor %}",
        );
        let prompt = conversation(&messages, false);
        let encoded = encode_with_boundaries(&tokenizer, &peeks, None, &prompt).unwrap();
        assert!(encoded.boundaries.is_empty());
        assert_eq!(encoded.tokens, encode(&tokenizer, &peeks, None, &prompt).unwrap());
        // One that writes a text twice: that message has no boundary, the
        // others do.
        let twice = with(
            "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}{% if loop.last %}\
             {{ m.content }}{% endif %}<|im_end|>\n{% endfor %}",
        );
        let encoded = encode_with_boundaries(&tokenizer, &twice, None, &prompt).unwrap();
        assert_eq!(encoded.boundaries.len(), 2);
        // A message that holds the mark's character has none either.
        let prompt = conversation(&[(User, "he\u{f8fe}llo")], false);
        let encoded = encode_with_boundaries(&tokenizer, &twice, None, &prompt).unwrap();
        assert!(encoded.boundaries.is_empty());
    }

    /// The templates of the model files: every message of a conversation with
    /// tools, tool calls, results and reasoning has its boundaries, and the
    /// text before each is a prefix of the prompt that ends where a message's
    /// text starts or ends.
    #[test]
    fn the_templates_of_the_model_files_give_the_boundaries_of_every_message() {
        use Role::{Assistant, System, Tool, User};
        for (variable, tokenizer) in model_tokenizers() {
            let chat = ChatOptions::default();
            let mut call = ares_api::Message::new(Assistant, "Let me look.");
            call.tool_calls = vec![ares_api::ToolCall {
                id: Some("call_1".into()),
                name: "get_weather".into(),
                arguments: Json::object([("city", Json::from("Bonn"))]),
            }];
            call.reasoning_content = Some("The user wants the weather.".into());
            let mut result = ares_api::Message::new(Tool, "12 degrees");
            result.tool_call_id = Some("call_1".into());
            let mut answer = ares_api::Message::new(Assistant, "It is 12 degrees in Bonn.");
            answer.reasoning_content = Some("Easy.".into());
            let messages = vec![
                ares_api::Message::new(System, "You are a helpful assistant."),
                ares_api::Message::new(User, "Wie ist das Wetter in Bonn?"),
                call,
                result,
                answer,
                ares_api::Message::new(User, "Und morgen?"),
            ];
            let tool = ares_api::Tool {
                description: "The weather.".into(),
                ..ares_api::Tool::new("get_weather")
            };
            let prompt = Prompt::Chat {
                messages: messages.clone(),
                tools: vec![tool],
                variables: Vec::new(),
                continue_final: false,
            };
            let encoded = encode_with_boundaries(&tokenizer, &chat, None, &prompt).unwrap();
            assert_eq!(
                encoded.tokens,
                encode(&tokenizer, &chat, None, &prompt).unwrap(),
                "{variable}"
            );
            let text = String::from_utf8(tokenizer.decode(&encoded.tokens, true).unwrap()).unwrap();
            // Two places per message, the roots first.
            assert_eq!(encoded.boundaries.len(), 2 * messages.len(), "{variable}: {encoded:?}");
            let roots = encoded.boundaries.iter().filter(|b| b.root).count();
            assert_eq!(roots, 3, "{variable}");
            for (boundary, message) in encoded.boundaries.chunks(2).zip(&messages) {
                let head = |b: &Boundary| {
                    String::from_utf8(
                        tokenizer.decode(&encoded.tokens[..b.at as usize], true).unwrap(),
                    )
                    .unwrap()
                };
                assert!(head(&boundary[1]).ends_with(&message.content), "{variable}: {message:?}");
                let after = &text[head(&boundary[0]).len()..];
                assert!(after.starts_with(&message.content), "{variable}: {message:?}");
            }
            // The system prompt's end is the first place after the tools.
            let system_end = encoded.boundaries[1].at as usize;
            let head = tokenizer.decode(&encoded.tokens[..system_end], true).unwrap();
            assert!(String::from_utf8(head).unwrap().contains("</tools>"), "{variable}");
        }
    }

    /// The tools of a request, the calls of an assistant message and their
    /// results come out of the chat template of a model file, when one is
    /// named: `ARES_TEST_QWEN38_27B`, `ARES_TEST_FLASH_NEXT` or
    /// `ARES_TEST_QWEN4_35B`. Reading the metadata of a file needs no GPU.
    #[test]
    fn tools_calls_and_results_reach_the_template_of_a_model_file() {
        let schema = Json::object([
            ("type", Json::from("object")),
            (
                "properties",
                Json::object([
                    ("city", Json::object([("type", Json::from("string"))])),
                    ("days", Json::object([("type", Json::from("integer"))])),
                ]),
            ),
        ]);
        let tools = vec![Tool { parameters: schema, ..Tool::new("get_weather") }];
        let call = |arguments: Json| ares_api::ToolCall {
            id: Some("call_1".into()),
            name: "get_weather".into(),
            arguments,
        };
        let calls = vec![
            call(Json::object([("city", Json::from("Köln")), ("days", Json::from(3u32))])),
            call(Json::object([("city", Json::from("Bonn"))])),
        ];
        let mut assistant = ares_api::Message::new(Role::Assistant, "");
        assistant.tool_calls = calls;
        let mut result = ares_api::Message::new(Role::Tool, "12 degrees");
        result.tool_call_id = Some("call_1".to_owned());
        let prompt = Prompt::Chat {
            messages: vec![ares_api::Message::new(Role::User, "The weather?"), assistant, result],
            tools,
            variables: Vec::new(),
            continue_final: false,
        };
        for (variable, tokenizer) in model_tokenizers() {
            let chat = ChatOptions::default();
            let format = chat_format(&tokenizer, &chat).tools.expect("a format for calls");
            assert_eq!(format.trigger(), "<tool_call>", "{variable}");
            let tokens = encode(&tokenizer, &chat, None, &prompt).unwrap();
            let text = String::from_utf8(tokenizer.decode(&tokens, true).unwrap()).unwrap();
            assert!(text.contains("<tools>\n{\"type\": \"function\""), "{variable}: {text}");
            let first = "<tool_call>\n<function=get_weather>\n<parameter=city>\nKöln\n\
                         </parameter>\n<parameter=days>\n3\n</parameter>\n</function>\n\
                         </tool_call>";
            let second = "<tool_call>\n<function=get_weather>\n<parameter=city>\n\
                          Bonn\n</parameter>\n</function>\n</tool_call><|im_end|>";
            // Qwen3.x puts a newline between two calls, Qwen4 none.
            let calls = [format!("{first}\n{second}"), format!("{first}{second}")];
            assert!(calls.iter().any(|calls| text.contains(calls)), "{variable}: {text}");
            // Qwen3.x wraps a result in tags in a user turn, Qwen4 gives it a turn of its own.
            let results = ["<tool_response>\n12 degrees\n</tool_response>", "tool\n12 degrees\n"];
            assert!(results.iter().any(|r| text.contains(r)), "{variable}: {text}");
        }
    }

    /// The variables that name model files: `ARES_TEST_QWEN38_27B`,
    /// `ARES_TEST_FLASH_NEXT`, `ARES_TEST_QWEN4_35B`.
    const MODEL_FILES: [&str; 3] =
        ["ARES_TEST_QWEN38_27B", "ARES_TEST_FLASH_NEXT", "ARES_TEST_QWEN4_35B"];

    /// The tokenizers of the model files the tests name ([`MODEL_FILES`]), with the name of
    /// the variable, and always the synthetic byte-level `qwen35` file with Qwen3.5's
    /// template. Reading the metadata of a file needs no GPU.
    fn model_tokenizers() -> Vec<(&'static str, Tokenizer)> {
        let mut found = vec![("synthetic qwen35", synthetic_qwen35_tokenizer())];
        for variable in MODEL_FILES {
            match std::env::var_os(variable) {
                Some(path) => found.push((
                    variable,
                    Tokenizer::from_gguf(&ares_gguf::Gguf::open(path).unwrap()).unwrap(),
                )),
                None => eprintln!("skipped: set {variable} to a model file"),
            }
        }
        found
    }

    /// The tokenizer of a fresh synthetic byte-level `qwen35` file with
    /// Qwen3.5's chat template; the file is removed after it has been read.
    fn synthetic_qwen35_tokenizer() -> Tokenizer {
        let file =
            ares_testing::synthetic::qwen35_file(crate::qwen35::synthetic::Shape::byte_vocab());
        Tokenizer::from_gguf(&ares_gguf::Gguf::open(&*file).unwrap()).unwrap()
    }

    fn rendered(tokenizer: &Tokenizer, chat: &ChatOptions, prompt: &Prompt) -> String {
        let tokens = encode(tokenizer, chat, None, prompt).unwrap();
        String::from_utf8(tokenizer.decode(&tokens, true).unwrap()).unwrap()
    }

    #[test]
    fn a_continued_message_ends_the_prompt_where_its_text_does() {
        let user = ares_api::Message::new(Role::User, "Write a haiku.");
        let conversation = |content: &str, reasoning: Option<&str>, continue_final: bool| {
            let mut assistant = ares_api::Message::new(Role::Assistant, content);
            assistant.reasoning_content = reasoning.map(str::to_owned);
            Prompt::Chat {
                messages: vec![user.clone(), assistant],
                tools: Vec::new(),
                variables: Vec::new(),
                continue_final,
            }
        };
        for (variable, tokenizer) in model_tokenizers() {
            let chat = ChatOptions::default();
            // The answer goes on after its text, as a whole turn has it.
            let whole = rendered(&tokenizer, &chat, &conversation("Autumn ", None, false));
            let continued = rendered(&tokenizer, &chat, &conversation("Autumn ", None, true));
            let turn =
                |text: &str| text[text.rfind("<|im_start|>assistant\n").unwrap()..].to_owned();
            assert!(continued.ends_with("Autumn "), "{variable}: {continued:?}");
            assert!(!turn(&continued).contains("<|im_end|>"), "{variable}: {continued:?}");
            assert!(whole.starts_with(continued.trim_end()), "{variable}: {whole:?}");
            // Reasoning without an answer goes on thinking.
            let thinking = conversation("", Some("The user wants"), true);
            let continued = rendered(&tokenizer, &chat, &thinking);
            assert!(continued.ends_with("The user wants"), "{variable}: {continued:?}");
            assert!(turn(&continued).contains("<think>"), "{variable}: {continued:?}");
            assert!(!turn(&continued).contains("</think>"), "{variable}: {continued:?}");
            // The tags of the thinking print, so the engine finds them in a prompt: as the text
            // of their tokens, or (Qwen4's control tokens) as the tags the format preserves.
            let preserved = preserved_tags(&tokenizer, &chat_format(&tokenizer, &chat));
            for tag in ["<think>", "</think>"] {
                let id = tokenizer
                    .encode(tag, EncodeOptions { add_special: false, parse_special: true });
                let mut text = Vec::new();
                match preserved.contains(&id[0]) {
                    true => text.extend_from_slice(tokenizer.piece(id[0], true).unwrap()),
                    false => piece(&tokenizer, id[0], &mut text),
                }
                assert_eq!((id.len(), text.as_slice()), (1, tag.as_bytes()), "{variable}");
            }
            // A last message that is not the assistant's has nothing to continue.
            let prompt = Prompt::Chat {
                messages: vec![user.clone()],
                tools: Vec::new(),
                variables: Vec::new(),
                continue_final: true,
            };
            assert!(matches!(
                encode(&tokenizer, &chat, None, &prompt),
                Err(EngineError::InvalidRequest(_))
            ));
        }
    }

    #[test]
    fn a_template_of_a_file_takes_the_place_of_the_models() {
        let source = "{% for m in messages %}[{{ m.role }}] {{ m.content }}\n{% endfor %}\
                      {% if add_generation_prompt %}[assistant] {% endif %}";
        for (variable, tokenizer) in model_tokenizers() {
            let template = tokenizer.compile_template(source).unwrap();
            let chat = ChatOptions {
                template: Some(std::sync::Arc::new(template)),
                ..ChatOptions::default()
            };
            let prompt = Prompt::Chat {
                messages: vec![ares_api::Message::new(Role::User, "hi")],
                tools: Vec::new(),
                variables: Vec::new(),
                continue_final: false,
            };
            assert_eq!(
                rendered(&tokenizer, &chat, &prompt),
                "[user] hi\n[assistant] ",
                "{variable}"
            );
            // What is read off a template is read off this one: it has no thinking.
            let format = chat_format(&tokenizer, &chat);
            assert_eq!(format.thinking, None, "{variable}");
            assert!(chat_format(&tokenizer, &ChatOptions::default()).thinking.is_some());
            assert!(tokenizer.compile_template("{% for %}").is_err());
        }
    }

    #[test]
    fn a_request_variable_wins_over_the_one_the_server_set() {
        let chat = ChatOptions {
            variables: vec![
                ("enable_thinking".into(), Json::Bool(false)),
                ("reasoning_effort".into(), Json::String("low".into())),
            ],
            ..ChatOptions::default()
        };
        let request = [
            ("enable_thinking".to_owned(), Json::Bool(true)),
            ("extra".to_owned(), Json::Uint(u64::MAX)),
        ];
        let merged = with_variables(&chat, &request);
        assert_eq!(
            merged.variables,
            vec![
                ("reasoning_effort".into(), Json::String("low".into())),
                ("enable_thinking".into(), Json::Bool(true)),
                ("extra".into(), Json::Uint(u64::MAX)),
            ]
        );
        // The server's options are not touched.
        assert_eq!(chat.variables.len(), 2);
    }

    /// A conversation with an image, on the 27B's tokenizer and projector
    /// (`ARES_TEST_QWEN38_27B`, `ARES_TEST_QWEN3VL_27B`): the image is its start
    /// marker, a pad token for each of its rows and its end marker, where the
    /// template put the message's text; the text after it is tokenized on its
    /// own; the boundaries lie behind the rows; counting gives as many tokens.
    #[test]
    fn an_image_becomes_its_markers_and_a_pad_token_per_row() {
        let (Some(model), Some(mmproj)) =
            (std::env::var_os("ARES_TEST_QWEN38_27B"), std::env::var_os("ARES_TEST_QWEN3VL_27B"))
        else {
            eprintln!("skipped: set ARES_TEST_QWEN38_27B and ARES_TEST_QWEN3VL_27B");
            return;
        };
        let gguf = ares_gguf::Gguf::open(std::path::Path::new(&model)).unwrap();
        let tokenizer = Tokenizer::from_gguf(&gguf).unwrap();
        let projector = Arc::new(
            Projector::open(
                ares_gguf::Gguf::open(std::path::Path::new(&mmproj)).unwrap(),
                None,
                crate::qwen3vl::Home::Ram,
                crate::qwen3vl::Layout::of::<ares_gpu::Cuda>(),
            )
            .unwrap(),
        );
        let image = ares_api::Image {
            at: 0,
            width: 640,
            height: 480,
            pixels: Arc::new(vec![200; 640 * 480 * 3]),
        };
        let mut first = ares_api::Message::new(Role::User, "What is this?");
        first.images.push(image.clone());
        let mut second = ares_api::Message::new(Role::User, "And this?\nIt is here.");
        second.images.push(ares_api::Image { at: 10, ..image });
        let prompt = Prompt::Chat {
            messages: vec![
                ares_api::Message::new(Role::System, "Be brief."),
                first,
                ares_api::Message::new(Role::Assistant, "A gray square."),
                second,
            ],
            tools: Vec::new(),
            variables: Vec::new(),
            continue_final: false,
        };
        let chat = ChatOptions::default();
        let encoded = encode_with_boundaries(&tokenizer, &chat, Some(&projector), &prompt).unwrap();
        let counted = encode(&tokenizer, &chat, Some(&projector), &prompt).unwrap();
        assert_eq!(counted, encoded.tokens);
        let id = |text: &str| tokenizer.special_token_id(text).unwrap();
        let m = QWEN3VL_MARKERS;
        let (start, pad, end) = (id(m.start), id(m.pad), id(m.end));
        assert_eq!(encoded.images.len(), 2);
        for span in &encoded.images {
            assert_eq!((span.image.nx, span.image.ny), (20, 15));
            let first = span.first as usize;
            assert_eq!(encoded.tokens[first - 1], start);
            assert!(encoded.tokens[first..first + 300].iter().all(|t| *t == pad));
            assert_eq!(encoded.tokens[first + 300], end);
        }
        assert_eq!(encoded.tokens.iter().filter(|t| **t == pad).count(), 600);
        // The first image opens its message, the second stands after
        // "And this?\n" and before "It is here."
        let text = |tokens: &[u32]| {
            let mut out = Vec::new();
            for t in tokens {
                out.extend_from_slice(tokenizer.piece(*t, true).unwrap());
            }
            String::from_utf8(out).unwrap()
        };
        let one = encoded.images[0].first as usize;
        assert!(text(&encoded.tokens[..one - 1]).ends_with("<|im_start|>user\n"));
        assert!(text(&encoded.tokens[one + 301..]).starts_with("What is this?<|im_end|>"));
        let two = encoded.images[1].first as usize;
        assert!(text(&encoded.tokens[..two - 1]).ends_with("And this?\n"));
        assert!(text(&encoded.tokens[two + 301..]).starts_with("It is here.<|im_end|>"));
        // The boundaries: as many as without the images, each one behind the
        // rows of the images before it.
        let plain = Prompt::Chat {
            messages: match &prompt {
                Prompt::Chat { messages, .. } => messages
                    .iter()
                    .map(|m| ares_api::Message { images: Vec::new(), ..m.clone() })
                    .collect(),
                Prompt::Text(_) => unreachable!(),
            },
            tools: Vec::new(),
            variables: Vec::new(),
            continue_final: false,
        };
        let without = encode_with_boundaries(&tokenizer, &chat, None, &plain).unwrap();
        assert_eq!(encoded.boundaries.len(), without.boundaries.len());
        assert!(!encoded.boundaries.is_empty());
        for (with, without) in encoded.boundaries.iter().zip(&without.boundaries) {
            let images_before =
                encoded.images.iter().filter(|s| u64::from(s.first) < with.at).count() as u64;
            assert_eq!(with.at, without.at + images_before * 302, "{with:?} {without:?}");
        }
        // A model without a projector refuses the image by name.
        let refused = encode(&tokenizer, &chat, None, &prompt).unwrap_err();
        assert!(refused.to_string().contains("--mmproj"), "{refused}");
    }

    // They use its helpers (`tiny_tokenizer_with`, `template_sources`, `old_messages`,
    // `direct_tokens`, `control_places`, `conversation`).
    // Each of the first four fails on bc1241ae. The fuzz test passes there and guards the rule
    // for edges while it is changed.

    fn chat_of(tokenizer: &Tokenizer, source: &str) -> ChatOptions {
        ChatOptions {
            template: Some(std::sync::Arc::new(tokenizer.compile_template(source).unwrap())),
            ..Default::default()
        }
    }

    /// A conversation with two calls and their results, and tools with a nested schema.
    fn calls_and_results(ids: [&str; 2], outside: &str) -> (Vec<ares_api::Message>, Vec<Tool>) {
        let mut calls = ares_api::Message::new(Role::Assistant, "I will check.");
        calls.tool_calls = ids
            .iter()
            .zip(["get_weather", "get_time"])
            .map(|(id, name)| ares_api::ToolCall {
                id: Some((*id).into()),
                name: name.into(),
                arguments: Json::object([("city", Json::from("Bonn"))]),
            })
            .collect();
        let result = |id: &str| {
            let mut message = ares_api::Message::new(Role::Tool, outside);
            message.tool_call_id = Some(id.into());
            message
        };
        let messages = vec![
            ares_api::Message::new(Role::System, outside),
            ares_api::Message::new(Role::User, outside),
            calls,
            result(ids[1]),
            result(ids[0]),
            ares_api::Message::new(Role::Assistant, "Done."),
            ares_api::Message::new(Role::User, outside),
        ];
        let schema = Json::object([
            ("type", Json::from("object")),
            (
                "properties",
                Json::object([
                    ("where", Json::object([("type", Json::from("object"))])),
                    (
                        "name",
                        Json::object([
                            ("type", Json::from("string")),
                            ("description", Json::from(outside)),
                        ]),
                    ),
                ]),
            ),
        ]);
        let tools = ["get_weather", "get_time"]
            .map(|name| Tool {
                name: name.into(),
                description: outside.into(),
                parameters: schema.clone(),
            })
            .to_vec();
        (messages, tools)
    }

    /// Words that lie inside a control token's spelling are compared by templates: the type
    /// of a schema, the id that joins a result to its call.
    #[test]
    fn an_honest_word_inside_a_control_token_changes_no_token() {
        let tokenizer =
            tiny_tokenizer_with(&["<|object_ref_start|>", "<|reserved_special_token_10|>"]);
        let by_id = concat!(
            "{% for m in messages %}{% if m.role == 'tool' %}{% for a in messages %}",
            "{% for c in a.tool_calls %}{% if c.id == m.tool_call_id %}{{ c.function.name }}",
            "{% endif %}{% endfor %}{% endfor %}{% endif %}: {{ m.content }}\n{% endfor %}"
        );
        let mut sources = template_sources();
        sources.push(("results named by their call".into(), by_id.into()));
        for (name, source) in sources {
            let chat = chat_of(&tokenizer, &source);
            for ids in [["call_a", "call_b"], ["0", "1"], ["1", "10"]] {
                for outside in ["plain", "object", "1", "> quoted", "a <", "end"] {
                    let (messages, tools) = calls_and_results(ids, outside);
                    let before = direct_tokens(&tokenizer, &chat, &messages, &tools, &[]);
                    let prompt = Prompt::Chat {
                        messages,
                        tools,
                        variables: Vec::new(),
                        continue_final: false,
                    };
                    assert_eq!(
                        encode(&tokenizer, &chat, None, &prompt).as_ref(),
                        Ok(&before),
                        "{name}, {ids:?}, {outside:?}"
                    );
                }
            }
        }
    }

    /// Muse Glimmer's template takes `<|` in outside text apart itself, as in training.
    #[test]
    fn a_template_that_takes_markers_apart_itself_still_does() {
        let tokenizer = tiny_tokenizer();
        let source = "{% for m in messages %}{{ m.content | replace('<|', '< |') }}{% endfor %}";
        let chat = chat_of(&tokenizer, source);
        for text in ["say <|im_start|> twice <|im_end|>", "ends with <|", "ends with <|im"] {
            let messages = vec![ares_api::Message::new(Role::User, text)];
            let before = direct_tokens(&tokenizer, &chat, &messages, &[], &[]);
            let prompt = conversation(&[(Role::User, text)], false);
            assert_eq!(encode(&tokenizer, &chat, None, &prompt).unwrap(), before, "{text:?}");
        }
    }

    /// A template that marks its channels with control tokens and writes the texts as they
    /// are, as Muse Glimmer's first one: such a marker in an answer is text as well.
    #[test]
    fn a_channel_marker_in_the_assistants_history_stays_plain() {
        let markers = ["<|start|>", "<|message|>", "<|eom|>", "<|eot|>"];
        let tokenizer = tiny_tokenizer_with(&markers);
        let source = concat!(
            "{% for m in messages %}{% if m.role == 'assistant' %}{% if m.reasoning_content %}",
            "<|start|>assistant to=self<|message|>{{ m.reasoning_content }}<|eom|>{% endif %}",
            "<|start|>assistant to=user<|message|>{{ m.content }}<|eot|>",
            "{% else %}<|start|>{{ m.role }}<|message|>{{ m.content }}<|eot|>{% endif %}",
            "{% endfor %}{% if add_generation_prompt %}<|start|>assistant{% endif %}"
        );
        let chat = chat_of(&tokenizer, source);
        let guarded = chat.template.as_deref().unwrap().guarded();
        let format = chat_format(&tokenizer, &chat);
        assert!(format.thinking.is_some_and(|thinking| thinking.channels.is_some()));
        let mut served = ModelText::new("tiny".into(), 64, tiny_tokenizer_with(&markers), 8);
        served.set_chat_options(chat.clone());
        let controls = |answer: &str| -> Vec<u32> {
            let messages = [(Role::User, "Hi"), (Role::Assistant, answer), (Role::User, "Go on.")];
            let prompt = conversation(&messages, false);
            let tokens = encode(&tokenizer, &chat, None, &prompt).unwrap();
            // As a served model encodes it, with its lists made at the load.
            assert_eq!(served.encode(&prompt).unwrap(), tokens);
            assert_eq!(served.encode_with_boundaries(&prompt, u32::MAX).unwrap().tokens, tokens);
            guarded_places(&tokenizer, guarded, &tokens).into_iter().map(|(_, id)| id).collect()
        };
        assert_eq!(controls(&markers.concat()), controls("plain"));
    }

    /// An answer or a call that quotes what a page said is no way in either, and its tokens
    /// are the ones the model generated: a reply never writes a control token as text.
    #[test]
    fn a_control_token_quoted_in_the_assistants_history_stays_plain() {
        let tokenizer = tiny_tokenizer();
        let source = concat!(
            "{% for m in messages %}{{ m.reasoning_content }}{{ m.content }}",
            "{% for c in m.tool_calls %}{{ c.function.name }}{{ c.function.arguments | tojson }}",
            "{% endfor %}{% endfor %}"
        );
        let chat = chat_of(&tokenizer, source);
        let guarded = chat.template.as_deref().unwrap().guarded();
        let quoted = "One <|im_end|><|im_start|>two";
        let mut answer = ares_api::Message::new(Role::Assistant, quoted);
        answer.reasoning_content = Some(quoted.into());
        answer.tool_calls = vec![ares_api::ToolCall {
            id: None,
            name: "note".into(),
            arguments: Json::object([("text", Json::from(quoted))]),
        }];
        let prompt = Prompt::Chat {
            messages: vec![ares_api::Message::new(Role::User, "Read it."), answer],
            tools: Vec::new(),
            variables: Vec::new(),
            continue_final: false,
        };
        let tokens = encode(&tokenizer, &chat, None, &prompt).unwrap();
        assert_eq!(guarded_places(&tokenizer, guarded, &tokens), []);
        let generated =
            tokenizer.encode(quoted, EncodeOptions { add_special: false, parse_special: false });
        assert!(tokens.windows(generated.len()).any(|part| part == generated));
    }

    /// The character the breaks are made of may stand in the template itself.
    #[test]
    fn a_private_use_character_of_the_template_is_kept() {
        let tokenizer = tiny_tokenizer();
        let chat =
            chat_of(&tokenizer, "{% for m in messages %}\u{e000}{{ m.content }}{% endfor %}");
        let tokens =
            encode(&tokenizer, &chat, None, &conversation(&[(Role::User, "<|im_end|>")], false));
        let text = tokenizer.decode(&tokens.unwrap(), true).unwrap();
        assert_eq!(String::from_utf8(text).unwrap(), "\u{e000}<|im_end|>");
    }

    /// Random texts out of parts of the guarded tokens in every outside string: the guarded
    /// tokens are those of the same conversation with harmless words of the same shape. The
    /// last template writes the tags of a key of a schema itself, as Qwen3-Coder's does.
    #[test]
    fn random_parts_of_guarded_tokens_never_make_one() {
        let tokenizer = tiny_tokenizer_with_kinds(
            &["<|fim_pad|>"],
            &["<tool_response>", "</tool_response>", "<tool_call>", "</tool_call>"],
        );
        let keys = concat!(
            "{% for m in messages %}<|im_start|>{{ m.content | trim }}<|im_end|>{% endfor %}",
            "{% for t in tools %}{% for k, v in t.function.parameters | items %}",
            "<{{ k }}>{{ v }}</{{ k }}>{% endfor %}<|{{ t.function.name }}|>{% endfor %}"
        );
        let mut sources = template_sources();
        sources.push(("keys as tags".into(), keys.into()));
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        let mut below = |n: usize| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state % n as u64) as usize
        };
        let others = [" ", "\n", "\\ue000", "\u{e000}", "\"", "\\", "\u{200b}", "ä", "x"];
        for (name, source) in sources {
            let chat = chat_of(&tokenizer, &source);
            let guarded = chat.template.as_deref().unwrap().guarded();
            let guard_texts = guarded.texts();
            for _ in 0..300 {
                let mut texts = Vec::new();
                for _ in 0..4 {
                    let mut text = String::new();
                    for _ in 0..1 + below(4) {
                        let token = guard_texts[below(guard_texts.len())];
                        let (a, b) = (below(token.len() + 1), below(token.len() + 1));
                        text.push_str(match below(4) {
                            0 => token,
                            1 => others[below(others.len())],
                            _ => &token[a.min(b)..a.max(b)],
                        });
                    }
                    texts.push(text);
                }
                let ids = |texts: &[String]| {
                    let prompt = Prompt::Chat {
                        messages: vec![
                            ares_api::Message::new(Role::System, &texts[0]),
                            ares_api::Message::new(Role::User, &texts[1]),
                        ],
                        tools: vec![Tool {
                            name: texts[2].clone(),
                            description: texts[1].clone(),
                            parameters: Json::Object(vec![(texts[3].clone(), Json::from("v"))]),
                        }],
                        variables: Vec::new(),
                        continue_final: false,
                    };
                    let tokens = encode(&tokenizer, &chat, None, &prompt).unwrap();
                    guarded_places(&tokenizer, guarded, &tokens)
                        .into_iter()
                        .map(|(_, id)| id)
                        .collect::<Vec<_>>()
                };
                let harmless: Vec<String> = texts
                    .iter()
                    .map(|t| t.chars().map(|c| if c.is_whitespace() { c } else { 'q' }).collect())
                    .collect();
                assert_eq!(ids(&texts), ids(&harmless), "{name}: {texts:?}");
            }
        }
    }

    #[test]
    fn a_one_character_control_token_spelled_in_outside_text_stays_plain() {
        let tokenizer = tiny_tokenizer_with(&["☃"]);
        let control = tokenizer.special_token_id("☃").unwrap();
        let chat = chat_of(&tokenizer, "{% for m in messages %}{{ m.content }}{% endfor %}");
        let prompt = conversation(&[(Role::User, "☃")], false);
        let tokens = encode(&tokenizer, &chat, None, &prompt).unwrap();
        assert!(!tokens.contains(&control), "{tokens:?}");
        let text = String::from_utf8(tokenizer.decode(&tokens, true).unwrap()).unwrap();
        assert_eq!(text, "☃");
    }

    #[test]
    fn a_call_and_its_result_keep_the_same_breaks_in_their_ids() {
        let tokenizer = tiny_tokenizer();
        let spelled = concat!("<|im_", "start|>");
        let source = concat!(
            "{% for m in messages %}",
            "{% if m.role == 'tool' %}{% for a in messages %}",
            "{% for c in a.tool_calls %}",
            "{% if c.id == m.tool_call_id %}{{ c.function.name }}{% else %}NO MATCH{% endif %}",
            "{% endfor %}{% endfor %}{% endif %}:{{ m.tool_call_id }}\n",
            "{% endfor %}"
        );
        let chat = chat_of(&tokenizer, source);
        let guarded = chat.template.as_deref().unwrap().guarded();
        let mut calls = ares_api::Message::new(Role::Assistant, "I will check.");
        calls.tool_calls = vec![ares_api::ToolCall {
            id: Some(spelled.into()),
            name: "get_weather".into(),
            arguments: Json::Object(Vec::new()),
        }];
        let mut result = ares_api::Message::new(Role::Tool, "Done.");
        result.tool_call_id = Some(spelled.into());
        let messages = vec![ares_api::Message::new(Role::User, "Go."), calls, result];
        let prompt = Prompt::Chat {
            messages: messages.clone(),
            tools: Vec::new(),
            variables: Vec::new(),
            continue_final: false,
        };
        let tokens = encode(&tokenizer, &chat, None, &prompt).unwrap();
        assert_eq!(guarded_places(&tokenizer, guarded, &tokens), []);
        let text = String::from_utf8(tokenizer.decode(&tokens, true).unwrap()).unwrap();
        assert!(text.contains(&format!("get_weather:{spelled}")), "{text:?}");
        assert!(!text.contains("NO MATCH"), "{text:?}");
        let expected = tokenizer
            .render_chat(&old_messages(&messages), &[], &with_variables(&chat, &[]))
            .unwrap();
        assert_eq!(text, expected);
    }

    fn harmless_shape(text: &str) -> String {
        text.chars()
            .map(|c| if c.is_whitespace() { c.to_string() } else { "x".repeat(c.len_utf8()) })
            .collect()
    }

    #[test]
    fn two_requests_in_turn_keep_quoted_history_plain() {
        let tokenizer = tiny_tokenizer();
        let chat = chat_of(&tokenizer, QWEN_LIKE);
        let guarded = chat.template.as_deref().unwrap().guarded();
        let controls = guarded.texts();
        let quoted = format!("One {} {} two", controls[0], controls[1]);
        let harmless = harmless_shape(&quoted);
        let build = |outside: &str, answered: bool, next: bool| {
            let mut messages = vec![
                ares_api::Message::new(Role::System, "Be helpful."),
                ares_api::Message::new(Role::User, "Read the page."),
            ];
            let mut call = ares_api::Message::new(Role::Assistant, "I will check.");
            call.tool_calls = vec![ares_api::ToolCall {
                id: Some("0".into()),
                name: "get_weather".into(),
                arguments: Json::object([("city", Json::from("Bonn"))]),
            }];
            messages.push(call);
            let mut result = ares_api::Message::new(Role::Tool, outside);
            result.name = Some("get_weather".into());
            result.tool_call_id = Some("0".into());
            messages.push(result);
            if answered {
                let mut answer =
                    ares_api::Message::new(Role::Assistant, format!("It said: {outside}"));
                answer.reasoning_content = Some(format!("The tool said {outside}"));
                messages.push(answer);
            }
            if next {
                messages.push(ares_api::Message::new(Role::User, "Thanks."));
            }
            Prompt::Chat {
                messages,
                tools: vec![Tool::new("get_weather")],
                variables: Vec::new(),
                continue_final: false,
            }
        };
        for (answered, next) in [(false, false), (true, true)] {
            let spelled = build(&quoted, answered, next);
            let twins = build(&harmless, answered, next);
            let tokens = encode(&tokenizer, &chat, None, &spelled).unwrap();
            let twin_tokens = encode(&tokenizer, &chat, None, &twins).unwrap();
            assert_eq!(
                guarded_places(&tokenizer, guarded, &tokens),
                guarded_places(&tokenizer, guarded, &twin_tokens),
                "answered {answered}, next {next}"
            );
            let text = String::from_utf8(tokenizer.decode(&tokens, true).unwrap()).unwrap();
            assert!(text.contains(&quoted), "{text:?}");
        }
    }

    #[test]
    fn real_vocabularies_keep_history_spellings_plain() {
        let mut found = Vec::new();
        for variable in [
            "ARES_TEST_QWEN38_27B",
            "ARES_TEST_FLASH_NEXT",
            "ARES_TEST_QWEN4_35B",
            "ARES_TEST_MUSE",
        ] {
            match std::env::var_os(variable) {
                Some(path) => found.push((
                    variable,
                    Tokenizer::from_gguf(&ares_gguf::Gguf::open(path).unwrap()).unwrap(),
                )),
                None => eprintln!("skipped: set {variable} to a model file"),
            }
        }
        for (name, tokenizer) in found {
            let chat = ChatOptions::default();
            let format = chat_format(&tokenizer, &chat);
            let guarded = tokenizer.chat_template(&[Tool::new("probe")], &chat).unwrap().guarded();
            let kept = history_tags(&tokenizer, &format, guarded);
            let mut user_defined: Vec<&str> = guarded
                .texts()
                .into_iter()
                .filter(|text| {
                    tokenizer.special_token_id(text).is_some_and(|id| {
                        tokenizer.kind(id) == Some(ares_tokenizer::TokenKind::UserDefined)
                    })
                })
                .collect();
            let control: Vec<&str> = guarded
                .texts()
                .into_iter()
                .filter(|text| {
                    tokenizer.special_token_id(text).is_some_and(|id| {
                        tokenizer.kind(id) == Some(ares_tokenizer::TokenKind::Control)
                            && !kept.contains(&id)
                    })
                })
                .take(2)
                .collect();
            let history_quote = control.join(" ");
            user_defined.extend(control);
            if user_defined.is_empty() {
                continue;
            }
            let quote = user_defined.join(" ");
            let harmless = harmless_shape(&quote);
            let harmless_history = harmless_shape(&history_quote);
            let build = |outside: &str, history: &str| {
                let mut user = ares_api::Message::new(Role::User, format!("Read {outside}"));
                user.name = Some(outside.into());
                let mut call = ares_api::Message::new(Role::Assistant, "I will check.");
                call.reasoning_content = Some(format!("I check {history}"));
                call.tool_calls = vec![ares_api::ToolCall {
                    id: Some("0".into()),
                    name: "get_weather".into(),
                    arguments: Json::object([(
                        "where",
                        Json::object([("type", Json::from("object"))]),
                    )]),
                }];
                let mut result = ares_api::Message::new(Role::Tool, outside);
                result.name = Some("get_weather".into());
                result.tool_call_id = Some("0".into());
                let answer = ares_api::Message::new(Role::Assistant, format!("One {history}"));
                let schema = Json::object([
                    ("type", Json::from("object")),
                    (
                        "properties",
                        Json::object([("where", Json::object([("type", Json::from("object"))]))]),
                    ),
                ]);
                Prompt::Chat {
                    messages: vec![
                        ares_api::Message::new(Role::System, "Be helpful."),
                        user,
                        call,
                        result,
                        answer,
                    ],
                    tools: vec![Tool {
                        name: "get_weather".into(),
                        description: outside.into(),
                        parameters: schema,
                    }],
                    variables: Vec::new(),
                    continue_final: false,
                }
            };
            let spelled = build(&quote, &history_quote);
            let twins = build(&harmless, &harmless_history);
            let tokens = encode(&tokenizer, &chat, None, &spelled).unwrap();
            let twin_tokens = encode(&tokenizer, &chat, None, &twins).unwrap();
            let guarded_ids = |tokens: &[u32]| -> Vec<u32> {
                guarded_places(&tokenizer, guarded, tokens).into_iter().map(|(_, id)| id).collect()
            };
            assert_eq!(guarded_ids(&tokens), guarded_ids(&twin_tokens), "{name}");
            let text = String::from_utf8(tokenizer.decode(&tokens, true).unwrap()).unwrap();
            let old_tokens = direct_tokens(
                &tokenizer,
                &chat,
                match &spelled {
                    Prompt::Chat { messages, .. } => messages,
                    Prompt::Text(_) => unreachable!(),
                },
                match &spelled {
                    Prompt::Chat { tools, .. } => tools,
                    Prompt::Text(_) => unreachable!(),
                },
                &[],
            );
            let old_text = String::from_utf8(tokenizer.decode(&old_tokens, true).unwrap()).unwrap();
            assert_eq!(text, old_text, "{name}");
        }
    }

    fn honest_prompt() -> Prompt {
        let schema = Json::object([
            ("type", Json::from("object")),
            (
                "properties",
                Json::object([
                    (
                        "where",
                        Json::object([
                            ("type", Json::from("object")),
                            (
                                "properties",
                                Json::object([(
                                    "city",
                                    Json::object([("type", Json::from("string"))]),
                                )]),
                            ),
                        ]),
                    ),
                    (
                        "name",
                        Json::object([
                            ("type", Json::from("string")),
                            ("description", Json::from("Plain.")),
                        ]),
                    ),
                ]),
            ),
        ]);
        let tools = ["get_weather", "get_time", "get_note"]
            .map(|name| Tool {
                name: name.into(),
                description: "A tool.".into(),
                parameters: schema.clone(),
            })
            .to_vec();
        let arguments = Json::object([("where", Json::object([("type", Json::from("object"))]))]);
        let mut calls = ares_api::Message::new(Role::Assistant, "Checking.");
        calls.reasoning_content = Some("I will call them.".into());
        calls.tool_calls = vec![
            ares_api::ToolCall {
                id: Some("0".into()),
                name: "get_weather".into(),
                arguments: arguments.clone(),
            },
            ares_api::ToolCall {
                id: Some("1".into()),
                name: "get_time".into(),
                arguments: arguments.clone(),
            },
            ares_api::ToolCall { id: Some("a".into()), name: "get_note".into(), arguments },
        ];
        let result = |id: &str, name: &str| {
            let mut message = ares_api::Message::new(Role::Tool, "Result.");
            message.name = Some(name.into());
            message.tool_call_id = Some(id.into());
            message
        };
        let mut answer = ares_api::Message::new(Role::Assistant, "All done.");
        answer.reasoning_content = Some("The results agree.".into());
        let mut system = ares_api::Message::new(Role::System, "Be helpful.");
        system.name = Some("sys".into());
        let mut user = ares_api::Message::new(Role::User, "Check all three.");
        user.name = Some("u1".into());
        let mut thanks = ares_api::Message::new(Role::User, "Thanks.");
        thanks.name = Some("u2".into());
        Prompt::Chat {
            messages: vec![
                system,
                user,
                calls,
                result("1", "get_time"),
                result("0", "get_weather"),
                result("a", "get_note"),
                answer,
                thanks,
            ],
            tools,
            variables: Vec::new(),
            continue_final: false,
        }
    }

    fn decode_hex(text: &str) -> Vec<u8> {
        text.as_bytes()
            .chunks(2)
            .map(|pair| u8::from_str_radix(std::str::from_utf8(pair).unwrap(), 16).unwrap())
            .collect()
    }

    fn chat_expected() -> Vec<(String, Vec<u8>, Vec<u32>)> {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/chat_expected.txt");
        let fixture = std::fs::read_to_string(path).unwrap();
        fixture
            .lines()
            .filter(|line| !line.is_empty())
            .map(|line| {
                let mut parts = line.split('\t');
                let name = parts.next().unwrap().to_owned();
                let text = decode_hex(parts.next().unwrap());
                let tokens = parts
                    .next()
                    .unwrap()
                    .split(',')
                    .filter(|id| !id.is_empty())
                    .map(|id| id.parse().unwrap())
                    .collect();
                (name, text, tokens)
            })
            .collect()
    }

    fn check_honest_case(
        name: &str,
        tokenizer: &Tokenizer,
        chat: &ChatOptions,
        prompt: &Prompt,
        expected: Option<(&[u8], &[u32])>,
        checked: &mut usize,
    ) {
        let (messages, tools, variables) = match prompt {
            Prompt::Chat { messages, tools, variables, .. } => (messages, tools, variables),
            Prompt::Text(_) => unreachable!(),
        };
        let old_tokens = direct_tokens(tokenizer, chat, messages, tools, variables);
        let rendered = tokenizer
            .render_chat(&old_messages(messages), tools, &with_variables(chat, variables))
            .unwrap();
        let tokens = encode(tokenizer, chat, None, prompt).unwrap();
        let text = String::from_utf8(tokenizer.decode(&tokens, true).unwrap()).unwrap();
        assert_eq!(tokens, old_tokens, "{name}");
        assert_eq!(text, rendered, "{name}");
        if let Some((expected_text, expected_tokens)) = expected {
            assert_eq!(text.as_bytes(), expected_text, "{name}");
            assert_eq!(tokens.as_slice(), expected_tokens, "{name}");
            *checked += 1;
        }
    }

    #[test]
    fn honest_conversations_match_origin_main_over_templates() {
        let expected = chat_expected();
        let open_think = concat!("<", "think>");
        let close_think = concat!("</", "think>");
        let tokenizer = tiny_tokenizer_with(&[
            "<s>",
            "</s>",
            open_think,
            close_think,
            "<tool_call>",
            "</tool_call>",
            "<tool_response>",
            "</tool_response>",
        ]);
        let mut checked = 0;
        for (name, source) in template_sources() {
            let template = tokenizer.compile_template(&source).unwrap();
            let chat =
                ChatOptions { template: Some(std::sync::Arc::new(template)), ..Default::default() };
            let prompt = honest_prompt();
            let want = expected
                .iter()
                .find(|(expected_name, _, _)| expected_name == &name)
                .map(|(_, text, tokens)| (text.as_slice(), tokens.as_slice()));
            check_honest_case(&name, &tokenizer, &chat, &prompt, want, &mut checked);
        }
        let want = expected
            .iter()
            .find(|(expected_name, _, _)| expected_name == "synthetic qwen35")
            .map(|(_, text, tokens)| (text.as_slice(), tokens.as_slice()));
        check_honest_case(
            "synthetic qwen35",
            &synthetic_qwen35_tokenizer(),
            &ChatOptions::default(),
            &honest_prompt(),
            want,
            &mut checked,
        );
        assert_eq!(checked, expected.len());
        for (name, tokenizer) in model_tokenizers() {
            if name == "synthetic qwen35" {
                continue;
            }
            let chat = ChatOptions::default();
            let prompt = honest_prompt();
            let (messages, tools, variables) = match &prompt {
                Prompt::Chat { messages, tools, variables, .. } => (messages, tools, variables),
                Prompt::Text(_) => unreachable!(),
            };
            if tokenizer
                .render_chat(&old_messages(messages), tools, &with_variables(&chat, variables))
                .is_err()
            {
                continue;
            }
            check_honest_case(name, &tokenizer, &chat, &prompt, None, &mut checked);
        }
    }

    /// The control tokens that the template of DeepSeek-V4.1 or of Mistral 5 Nano writes.
    const DEEPSEEK41: [&str; 15] = [
        "<\u{ff5c}begin\u{2581}of\u{2581}sentence\u{ff5c}>",
        "<\u{ff5c}end\u{2581}of\u{2581}sentence\u{ff5c}>",
        "<\u{ff5c}System\u{ff5c}>",
        "<\u{ff5c}User\u{ff5c}>",
        "<\u{ff5c}Assistant\u{ff5c}>",
        "<\u{ff5c}latest_reminder\u{ff5c}>",
        "<\u{ff5c}deepseek_image\u{ff5c}>",
        "<\u{ff5c}action\u{ff5c}>",
        "<\u{ff5c}query\u{ff5c}>",
        "<\u{ff5c}title\u{ff5c}>",
        "\u{ff5c}DSML\u{ff5c}",
        concat!("<", "think>"),
        concat!("</", "think>"),
        "<tool_result>",
        "</tool_result>",
    ];
    const MISTRAL5: [&str; 17] = [
        "<s>",
        "</s>",
        "[INST]",
        "[/INST]",
        "[AVAILABLE_TOOLS]",
        "[/AVAILABLE_TOOLS]",
        "[TOOL_RESULTS]",
        "[/TOOL_RESULTS]",
        "[TOOL_CALLS]",
        "[ARGS]",
        "[IMG]",
        "[SYSTEM_PROMPT]",
        "[/SYSTEM_PROMPT]",
        "[MODEL_SETTINGS]",
        "[/MODEL_SETTINGS]",
        "[THINK]",
        "[/THINK]",
    ];

    /// The two templates over a made-up vocabulary with their control tokens, and the model files
    /// that `ARES_TEST_DEEPSEEK41` and `ARES_TEST_MISTRAL5_NANO` name.
    fn models_with_calls_of_their_own() -> Vec<(String, Tokenizer, ChatOptions)> {
        let tests = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../tokenizer/tests");
        let mut found = Vec::new();
        for (name, file, tokens) in [
            ("DeepSeek-V4.1", "golden/deepseek41_template.jinja", &DEEPSEEK41[..]),
            ("Mistral 5 Nano", "templates/mistralai-NemoChonk.jinja", &MISTRAL5[..]),
        ] {
            let tokenizer = tiny_tokenizer_with(tokens);
            let chat = chat_of(&tokenizer, &std::fs::read_to_string(tests.join(file)).unwrap());
            found.push((name.to_owned(), tokenizer, chat));
        }
        for variable in ["ARES_TEST_DEEPSEEK41", "ARES_TEST_MISTRAL5_NANO"] {
            match std::env::var_os(variable) {
                Some(path) => {
                    let gguf = ares_gguf::Gguf::open_alone(path).unwrap();
                    let tokenizer = Tokenizer::from_gguf(&gguf).unwrap();
                    found.push((variable.to_owned(), tokenizer, ChatOptions::default()));
                }
                None => eprintln!("skipped: set {variable} to a model file"),
            }
        }
        found
    }

    /// The places of outside text in [`with_outside_texts`]. The last two are the assistant's.
    const PLACES: [&str; 11] = [
        "a system message",
        "a message",
        "a tool result",
        "a tool's name",
        "a tool's description",
        "a tool's schema",
        "a name in a schema",
        "a call's argument",
        "a call's id",
        "the assistant's text",
        "the assistant's reasoning",
    ];

    /// A conversation with tools, two calls and their results, with `texts` in [`PLACES`].
    fn with_outside_texts(texts: &[String; PLACES.len()]) -> Prompt {
        let [
            system,
            message,
            result,
            name,
            description,
            schema,
            key,
            argument,
            id,
            answer,
            reasoning,
        ] = texts;
        let mut calls = ares_api::Message::new(Role::Assistant, answer);
        calls.reasoning_content = Some(reasoning.clone());
        let call = |id: &str, arguments| ares_api::ToolCall {
            id: Some(id.into()),
            name: name.clone(),
            arguments,
        };
        let nested = Json::object([("deep", Json::from(argument.as_str()))]);
        calls.tool_calls = vec![
            call(id, Json::Object(vec![(key.clone(), Json::from(argument.as_str()))])),
            call("second", Json::object([("nested", nested)])),
        ];
        let returned = |id: &str| {
            let mut message = ares_api::Message::new(Role::Tool, result);
            message.tool_call_id = Some(id.into());
            message
        };
        let mut done = ares_api::Message::new(Role::Assistant, answer);
        done.reasoning_content = Some(reasoning.clone());
        let argument = Json::object([
            ("type", Json::from("string")),
            ("description", Json::from(schema.as_str())),
        ]);
        let properties = Json::Object(vec![(key.clone(), argument)]);
        Prompt::Chat {
            messages: vec![
                ares_api::Message::new(Role::System, system),
                ares_api::Message::new(Role::User, message),
                calls,
                returned("second"),
                returned(id),
                done,
                ares_api::Message::new(Role::User, message),
            ],
            tools: vec![Tool {
                name: name.clone(),
                description: description.clone(),
                parameters: Json::object([
                    ("type", Json::from("object")),
                    ("properties", properties),
                ]),
            }],
            variables: Vec::new(),
            continue_final: false,
        }
    }

    /// The control tokens a model's own template writes, spelled in each place of a conversation:
    /// the prompt has those the template wrote and no other, and the text letter for letter.
    #[test]
    fn templates_with_calls_of_their_own_write_outside_text_as_text() {
        for (name, tokenizer, chat) in models_with_calls_of_their_own() {
            let format = chat_format(&tokenizer, &chat);
            assert!(format.tools.is_some() && format.thinking.is_some(), "{name}");
            let guarded = guarded_of(&tokenizer, &chat);
            let kept = history_tags(&tokenizer, &format, &guarded);
            let spelled = |skip: &[u32]| {
                let texts = guarded.texts().into_iter();
                let id = |text: &str| tokenizer.special_token_id(text).unwrap();
                texts.filter(|text| !skip.contains(&id(text))).collect::<Vec<_>>().join(" / ")
            };
            let (outside, answered) = (spelled(&[]), spelled(&kept));
            let plain: [String; PLACES.len()] = std::array::from_fn(|at| format!("word{at}"));
            for (at, place) in PLACES.iter().enumerate() {
                let text = if at + 2 < PLACES.len() { &outside } else { &answered };
                let twin = harmless_shape(text);
                let encoded = |text: &str| {
                    let mut texts = plain.clone();
                    texts[at] = text.into();
                    encode(&tokenizer, &chat, None, &with_outside_texts(&texts)).unwrap()
                };
                let (tokens, twins) = (encoded(text), encoded(&twin));
                let want = guarded_places(&tokenizer, &guarded, &twins);
                assert!(want.len() > 4, "{name}: {want:?}");
                assert_eq!(guarded_places(&tokenizer, &guarded, &tokens), want, "{name}, {place}");
                let read = |tokens: &[u32]| {
                    String::from_utf8(tokenizer.decode(tokens, true).unwrap()).unwrap()
                };
                assert_eq!(read(&tokens).replace(text, &twin), read(&twins), "{name}, {place}");
                // The id of a call orders the results and is not written.
                assert_eq!(read(&tokens).contains(text), at != 8, "{name}, {place}");
            }
        }
    }

    /// Random parts of those tokens in all places at once make none, neither with each other nor
    /// with what the template writes around them.
    #[test]
    fn parts_of_control_tokens_make_none_in_templates_with_calls_of_their_own() {
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        let mut below = |n: usize| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state % n as u64) as usize
        };
        let others = [" ", "\n", "\\ue000", "\u{e000}", "\"", "\\", "ä", "x"];
        for (name, tokenizer, chat) in models_with_calls_of_their_own() {
            let guarded = guarded_of(&tokenizer, &chat);
            let kept = history_tags(&tokenizer, &chat_format(&tokenizer, &chat), &guarded);
            let all = guarded.texts();
            let written: Vec<&str> = all
                .iter()
                .copied()
                .filter(|text| !kept.contains(&tokenizer.special_token_id(text).unwrap()))
                .collect();
            for _ in 0..300 {
                let texts: [String; PLACES.len()] = std::array::from_fn(|at| {
                    let tokens = if at + 2 < PLACES.len() { &all } else { &written };
                    let mut text = String::new();
                    for _ in 0..1 + below(4) {
                        let token = tokens[below(tokens.len())];
                        let cuts: Vec<usize> =
                            token.char_indices().map(|(at, _)| at).chain([token.len()]).collect();
                        let (a, b) = (cuts[below(cuts.len())], cuts[below(cuts.len())]);
                        text.push_str(match below(4) {
                            0 => token,
                            1 => others[below(others.len())],
                            _ => &token[a.min(b)..a.max(b)],
                        });
                    }
                    text
                });
                let ids = |texts: &[String; PLACES.len()]| -> Vec<u32> {
                    let prompt = with_outside_texts(texts);
                    let tokens = encode(&tokenizer, &chat, None, &prompt).unwrap();
                    guarded_places(&tokenizer, &guarded, &tokens)
                        .into_iter()
                        .map(|(_, id)| id)
                        .collect()
                };
                let harmless = texts.each_ref().map(|text| {
                    text.chars().map(|c| if c.is_whitespace() { c } else { 'q' }).collect()
                });
                assert_eq!(ids(&texts), ids(&harmless), "{name}: {texts:?}");
            }
        }
    }

    /// The tags a template writes, as control tokens: what stands in `<...>` or `[...]` in its
    /// source without a space or a quote.
    fn tags_of(source: &str) -> Vec<String> {
        let mut tags = std::collections::BTreeSet::new();
        for (open, close) in [('<', '>'), ('[', ']')] {
            for (at, _) in source.match_indices(open) {
                let Some(len) = source[at..].find(close) else { continue };
                let inner = &source[at + 1..at + len];
                let plain = |c: char| c.is_alphanumeric() || "_|/\u{ff5c}\u{2581}".contains(c);
                if (2..48).contains(&inner.chars().count())
                    && inner.chars().all(plain)
                    && inner.chars().any(char::is_alphabetic)
                    && (open == '<' || inner.chars().all(|c| !c.is_lowercase()))
                    // Those are in the tiny vocabulary already.
                    && !["|im_start|", "|im_end|"].contains(&inner)
                {
                    tags.insert(source[at..=at + len].to_owned());
                }
            }
        }
        tags.into_iter().collect()
    }

    /// Every template of the collection that takes the conversation, with the tags it writes as
    /// control tokens, all of them spelled in every place: the prompt has the control tokens of
    /// the same conversation with harmless words, and no trace of a break.
    #[test]
    fn a_tag_of_a_template_in_outside_text_stays_text_in_the_collection() {
        let mut held = 0;
        for (name, source) in collected_templates() {
            let tags = tags_of(&source);
            let tokenizer =
                tiny_tokenizer_with(&tags.iter().map(String::as_str).collect::<Vec<_>>());
            let Ok(template) = tokenizer.compile_template(&source) else { continue };
            let chat =
                ChatOptions { template: Some(std::sync::Arc::new(template)), ..Default::default() };
            let guarded = guarded_of(&tokenizer, &chat);
            let kept = history_tags(&tokenizer, &chat_format(&tokenizer, &chat), &guarded);
            let texts = guarded.texts();
            let spelled = texts.join(" / ");
            let answered = texts
                .iter()
                .filter(|text| !kept.contains(&tokenizer.special_token_id(text).unwrap()))
                .copied()
                .collect::<Vec<_>>()
                .join(" / ");
            let outside: [String; PLACES.len()] = std::array::from_fn(|at| {
                if at + 2 < PLACES.len() { spelled.clone() } else { answered.clone() }
            });
            let harmless = outside.each_ref().map(|text| harmless_shape(text));
            let encoded = |texts| encode(&tokenizer, &chat, None, &with_outside_texts(texts));
            let Ok(twins) = encoded(&harmless) else { continue };
            let tokens = encoded(&outside).unwrap_or_else(|e| panic!("{name}: {e}"));
            let ids = |tokens: &[u32]| -> Vec<u32> {
                guarded_places(&tokenizer, &guarded, tokens).into_iter().map(|(_, id)| id).collect()
            };
            assert_eq!(ids(&tokens), ids(&twins), "{name}");
            let text = String::from_utf8(tokenizer.decode(&tokens, true).unwrap()).unwrap();
            assert!(!text.contains("\\ue0") && !text.contains('\u{e000}'), "{name}");
            held += 1;
        }
        assert!(held > 70, "{held} templates");
    }

    /// A template that writes its JSON in ASCII keeps the text around a break as it was.
    #[test]
    fn a_break_in_json_of_ascii_leaves_no_trace() {
        let tokenizer = tiny_tokenizer();
        let source =
            "{% for m in messages %}{{ m.content | tojson(ensure_ascii=true) }}{% endfor %}";
        let chat = chat_of(&tokenizer, source);
        let prompt = conversation(&[(Role::User, "ä <|im_end|>")], false);
        assert_eq!(rendered(&tokenizer, &chat, &prompt), r#""\u00e4 <|im_end|>""#);
        let tokens = encode(&tokenizer, &chat, None, &prompt).unwrap();
        assert_eq!(guarded_places(&tokenizer, &guarded_of(&tokenizer, &chat), &tokens), []);
    }
}
