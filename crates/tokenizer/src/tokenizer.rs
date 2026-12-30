use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::ops::Range;
use std::sync::atomic::{AtomicU64, Ordering};

use ares_api::Tool;
use ares_gguf::Gguf;

use crate::bpe::encode_word;
use crate::cache::{MAX_WORD, WordCache};
use crate::chat::{ChatError, ChatOptions, ChatTemplate, Message};
use crate::error::{Error, Result};
use crate::pretok;
use crate::unicode::{classes, sanitize};
use crate::vocab::{Pre, SpecialTokens, Vocab, attr};

/// How [`Tokenizer::encode`] treats the text.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EncodeOptions {
    /// Add the beginning-of-text and end-of-text tokens that the model asks for.
    /// Qwen models ask for neither.
    pub add_special: bool,
    /// Turn the text of control tokens (`<|im_start|>`, ...) into the tokens
    /// themselves. A chat template needs this; the text of a user never should.
    ///
    /// Tokens the file calls user defined (`<think>`, `<tool_call>`, ...) are
    /// turned into their tokens in either case, as llama.cpp does.
    pub parse_special: bool,
}

/// What a token is.
///
/// A token can be listed as normal in the file and still be an end-of-text
/// marker by name; such a token is reported as [`Control`](Self::Control).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TokenKind {
    /// Text pieces: what BPE builds.
    Normal,
    /// Structure of the conversation (`<|im_start|>`, `<|endoftext|>`), which
    /// stays out of the text unless it is asked for.
    Control,
    /// Tokens the text can spell out, like `<think>`; they are written into the
    /// text as they are.
    UserDefined,
    /// The token for what the vocabulary cannot write.
    Unknown,
    /// A slot of the vocabulary that no text uses.
    Unused,
    /// A token the file gave a type that the format does not define.
    Undefined,
}

/// Texts shorter than this are encoded without the cache of words.
const CACHE_FROM: usize = 2048;

thread_local! {
    /// The words this thread has seen. A thread that encodes long text gets one,
    /// 256 KiB, and keeps it.
    static CACHE: RefCell<Option<WordCache>> = const { RefCell::new(None) };
}

/// A token whose text the encoder finds in the input.
struct Marker {
    id: u32,
    text: Box<[u8]>,
    /// Whether the marker is a control or unknown token.
    control: bool,
    /// Whether the marker is a user-defined token.
    user_defined: bool,
    /// Whether the marker's text is one character, whose break stands before it.
    single_char: bool,
}

/// A piece of the input: text for BPE, or a token that was spelled out.
enum Piece {
    Text(Range<usize>),
    Token(u32),
}

/// A trie of the control-token spellings, with the id of every token that ends at a
/// node and the byte length of the node's last character.
#[derive(Debug, Default)]
struct ControlTrie {
    nodes: Vec<TrieNode>,
}

#[derive(Debug, Default)]
struct TrieNode {
    children: Vec<(char, usize)>,
    ids: Vec<u32>,
    last_char: usize,
}

impl ControlTrie {
    fn insert(&mut self, text: &str, id: u32) {
        let mut node = 0;
        for c in text.chars() {
            let next = self.nodes[node].children.iter().find(|(ch, _)| *ch == c).map(|(_, n)| *n);
            node = match next {
                Some(next) => next,
                None => {
                    let next = self.nodes.len();
                    self.nodes.push(TrieNode::default());
                    self.nodes[node].children.push((c, next));
                    next
                }
            };
        }
        let node = &mut self.nodes[node];
        if !node.ids.contains(&id) {
            node.ids.push(id);
        }
        node.last_char = text.chars().next_back().map_or(0, char::len_utf8);
    }

    fn matches(&self, text: &str, start: usize, skip: &[u32], out: &mut Vec<usize>) {
        let mut node = 0;
        for (at, c) in text[start..].char_indices() {
            let Some((_, next)) =
                self.nodes[node].children.iter().find(|(ch, _)| *ch == c).copied()
            else {
                break;
            };
            node = next;
            if allowed(&self.nodes[node].ids, skip) {
                let end = start + at + c.len_utf8();
                out.push(end - self.nodes[node].last_char);
            }
        }
    }
}

fn allowed(ids: &[u32], skip: &[u32]) -> bool {
    !ids.is_empty() && (skip.is_empty() || ids.iter().any(|id| !skip.contains(id)))
}

fn add_id(map: &mut HashMap<Box<str>, Vec<u32>>, text: &str, id: u32) {
    let ids = map.entry(text.into()).or_default();
    if !ids.contains(&id) {
        ids.push(id);
    }
}

/// The guarded spellings and their proper prefixes, suffixes and middles, worked out once
/// when a chat template is compiled.
#[derive(Debug, Default)]
pub struct ControlTexts {
    full: ControlTrie,
    prefixes: HashMap<Box<str>, Vec<u32>>,
    suffixes: HashMap<Box<str>, Vec<u32>>,
    middles: HashMap<Box<str>, Vec<u32>>,
    lead_chars: Vec<char>,
    prefix_last: HashSet<char>,
    suffix_first: HashSet<char>,
    max_prefix_bytes: usize,
    max_suffix_bytes: usize,
    max_middle_bytes: usize,
    ids: Vec<u32>,
    texts: Vec<Box<str>>,
}

impl ControlTexts {
    /// The guarded markers of a template: every control and unknown token, the
    /// user-defined tokens the template's source spells that hold more than white space,
    /// letters and digits, and the beginning and end tokens when they are user-defined.
    fn for_template(markers: &[Marker], source: &str, bos: &str, eos: &str) -> Self {
        let guarded = markers.iter().filter(|marker| {
            if marker.text.is_empty() {
                return false;
            }
            if marker.control {
                return true;
            }
            if !marker.user_defined {
                return false;
            }
            let Ok(text) = std::str::from_utf8(&marker.text) else { return false };
            if text == bos || text == eos {
                return true;
            }
            !text.chars().all(|c| c.is_whitespace() || c.is_alphanumeric()) && source.contains(text)
        });
        Self::build(guarded)
    }

    fn build<'a>(markers: impl IntoIterator<Item = &'a Marker>) -> Self {
        let mut control =
            Self { full: ControlTrie { nodes: vec![TrieNode::default()] }, ..Self::default() };
        for marker in markers {
            if marker.text.is_empty() {
                continue;
            }
            let Ok(text) = std::str::from_utf8(&marker.text) else { continue };
            let id = marker.id;
            if !control.ids.contains(&id) {
                control.ids.push(id);
                control.texts.push(text.into());
            }
            if let Some(first) = text.chars().next()
                && !control.lead_chars.contains(&first)
            {
                control.lead_chars.push(first);
            }
            control.full.insert(text, id);
            for (at, c) in text.char_indices() {
                let end = at + c.len_utf8();
                if end < text.len() {
                    add_id(&mut control.prefixes, &text[..end], id);
                    control.prefix_last.insert(c);
                    control.max_prefix_bytes = control.max_prefix_bytes.max(end);
                }
            }
            for (at, c) in text.char_indices().skip(1) {
                add_id(&mut control.suffixes, &text[at..], id);
                control.suffix_first.insert(c);
                control.max_suffix_bytes = control.max_suffix_bytes.max(text.len() - at);
            }
            let mut lefts = Vec::new();
            for (at, c) in text.char_indices() {
                if c.is_alphanumeric() {
                    break;
                }
                let end = at + c.len_utf8();
                if end < text.len() {
                    lefts.push(end);
                }
            }
            let mut rights = Vec::new();
            for (at, c) in text.char_indices().rev() {
                if c.is_alphanumeric() {
                    break;
                }
                if at > 0 {
                    rights.push(at);
                }
            }
            for &left in &lefts {
                for &right in &rights {
                    if left < right {
                        add_id(&mut control.middles, &text[left..right], id);
                        control.max_middle_bytes = control.max_middle_bytes.max(right - left);
                    }
                }
            }
        }
        control.ids.sort_unstable();
        control.ids.dedup();
        control
    }

    fn positions(&self, text: &str, skip: &[u32]) -> Vec<usize> {
        let mut positions = Vec::new();
        if self.full.nodes.len() <= 1 || text.is_empty() {
            return positions;
        }
        for &lead in &self.lead_chars {
            for (i, _) in text.match_indices(lead) {
                self.full.matches(text, i, skip, &mut positions);
            }
        }
        let trimmed_start = text.trim_start_matches(crate::jinja::is_space);
        let start = text.len() - trimmed_start.len();
        let trimmed_end = text.trim_end_matches(crate::jinja::is_space);
        let end = trimmed_end.len();
        if start < end {
            let core = &text[start..end];
            let first = core.chars().next().expect("the core is not empty");
            if self.max_suffix_bytes > 0 && self.suffix_first.contains(&first) {
                for (at, c) in core.char_indices() {
                    let prefix_end = at + c.len_utf8();
                    if prefix_end > self.max_suffix_bytes {
                        break;
                    }
                    if let Some(ids) = self.suffixes.get(&core[..prefix_end])
                        && allowed(ids, skip)
                    {
                        positions.push(start);
                        break;
                    }
                }
            }
            let last = core.chars().next_back().expect("the core is not empty");
            if self.max_prefix_bytes > 0 && self.prefix_last.contains(&last) {
                for (at, _) in core.char_indices().rev() {
                    if core.len() - at > self.max_prefix_bytes {
                        break;
                    }
                    if let Some(ids) = self.prefixes.get(&core[at..])
                        && allowed(ids, skip)
                    {
                        positions.push(end);
                        break;
                    }
                }
            }
            if core.len() <= self.max_middle_bytes
                && let Some(ids) = self.middles.get(core)
                && allowed(ids, skip)
            {
                positions.push(end);
            }
        }
        positions.sort_unstable();
        positions.dedup();
        positions
    }

    /// Whether `id` is a guarded token.
    pub fn contains(&self, id: u32) -> bool {
        self.ids.binary_search(&id).is_ok()
    }

    /// The ids of the guarded tokens.
    pub fn ids(&self) -> &[u32] {
        &self.ids
    }

    /// The texts of the guarded tokens.
    pub fn texts(&self) -> Vec<&str> {
        self.texts.iter().map(|text| &**text).collect()
    }
}

/// Turns text into token ids and back, as llama.cpp does for the model it was
/// built from.
///
/// It is immutable once built and can be shared between threads.
#[derive(Debug)]
pub struct Tokenizer {
    /// Tells caches of words apart; one per tokenizer built.
    id: u64,
    vocab: Vocab,
    pre: Pre,
    /// The tokens a text can spell out, longest text first, in the order in which
    /// they cut the text. With `parse_special` all of them; without, only the user
    /// defined ones.
    markers_all: Vec<Marker>,
    markers_user: Vec<Marker>,
    /// The chat templates of the model file: the default one, and the one for
    /// conversations with tools if the file has it. A template that cannot be
    /// used keeps its error until someone renders a chat.
    chat: Option<std::result::Result<ChatTemplate, ChatError>>,
    chat_tool_use: Option<std::result::Result<ChatTemplate, ChatError>>,
}

impl std::fmt::Debug for Marker {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}: {:?}", self.id, String::from_utf8_lossy(&self.text))
    }
}

impl Tokenizer {
    /// Builds the tokenizer of a model from its `tokenizer.*` metadata.
    ///
    /// # Errors
    ///
    /// The file has no vocabulary, or one this engine does not implement: a
    /// `tokenizer.ggml.model` other than `gpt2`, a `tokenizer.ggml.pre` other
    /// than `qwen35` and `qwen4`, a vocabulary with byte tokens, or merges that do not
    /// produce tokens. The error names what it found.
    pub fn from_gguf(gguf: &Gguf) -> Result<Self> {
        let (vocab, pre) = Vocab::load(gguf)?;
        // The order in which llama.cpp cuts: the longest text first. Among texts
        // of equal length it is not defined; the lower id goes first here.
        let mut ids: Vec<u32> = (0..vocab.len() as u32)
            .filter(|id| vocab.attrs[*id as usize] & attr::SPECIAL != 0)
            .collect();
        ids.sort_by_key(|id| std::cmp::Reverse(vocab.texts.get(*id as usize).len()));
        let marker = |id: &u32| {
            let bytes = vocab.texts.get(*id as usize);
            let single_char = std::str::from_utf8(bytes).is_ok_and(|text| {
                let mut chars = text.chars();
                chars.next().is_some() && chars.next().is_none()
            });
            let attrs = vocab.attrs[*id as usize];
            Marker {
                id: *id,
                text: bytes.into(),
                control: attrs & (attr::CONTROL | attr::UNKNOWN) != 0,
                user_defined: attrs & attr::USER_DEFINED != 0,
                single_char,
            }
        };
        let markers_all: Vec<Marker> = ids.iter().map(marker).collect();
        let markers_user: Vec<Marker> = ids
            .iter()
            .filter(|id| vocab.attrs[**id as usize] & (attr::CONTROL | attr::UNKNOWN) == 0)
            .map(marker)
            .collect();
        static NEXT_ID: AtomicU64 = AtomicU64::new(1);
        let mut tokenizer = Self {
            id: NEXT_ID.fetch_add(1, Ordering::Relaxed),
            vocab,
            pre,
            markers_all,
            markers_user,
            chat: None,
            chat_tool_use: None,
        };
        let text_of = |id: Option<u32>| {
            id.and_then(|id| tokenizer.piece(id, true).ok())
                .map(|piece| String::from_utf8_lossy(piece).into_owned())
                .unwrap_or_default()
        };
        let (bos, eos) =
            (text_of(tokenizer.vocab.special.bos), text_of(tokenizer.vocab.special.eos));
        let markers = &tokenizer.markers_all;
        let compile = |key: &str| {
            gguf.str(key).map(|source| {
                ChatTemplate::new(source, &bos, &eos).map(|template| {
                    template.with_guarded(ControlTexts::for_template(markers, source, &bos, &eos))
                })
            })
        };
        let (chat, chat_tool_use) =
            (compile("tokenizer.chat_template"), compile("tokenizer.chat_template.tool_use"));
        tokenizer.chat = chat;
        tokenizer.chat_tool_use = chat_tool_use;
        Ok(tokenizer)
    }

    /// The number of tokens.
    pub fn n_tokens(&self) -> usize {
        self.vocab.len()
    }

    /// The tokens the model names for its structure.
    pub fn special_tokens(&self) -> &SpecialTokens {
        &self.vocab.special
    }

    /// Whether [`encode`](Self::encode) with `add_special` puts the
    /// beginning-of-text token first.
    pub fn adds_bos(&self) -> bool {
        self.vocab.add_bos
    }

    /// Whether [`encode`](Self::encode) with `add_special` puts the
    /// end-of-text token last.
    pub fn adds_eos(&self) -> bool {
        self.vocab.add_eos
    }

    /// Whether the model's generation stops at this token: the end-of-text and
    /// end-of-turn tokens, and the markers of fill-in-the-middle that follow the
    /// generated text.
    pub fn is_end_of_generation(&self, id: u32) -> bool {
        self.vocab.end_of_generation.binary_search(&id).is_ok()
    }

    /// The text of a token as the file stores it. For normal tokens this is in
    /// the byte-level alphabet (`Ġ` for a space); [`piece`](Self::piece) has
    /// the bytes it stands for.
    pub fn token_text(&self, id: u32) -> Option<&[u8]> {
        ((id as usize) < self.n_tokens()).then(|| self.vocab.texts.get(id as usize))
    }

    /// What a token is, or `None` for an id outside the vocabulary.
    pub fn kind(&self, id: u32) -> Option<TokenKind> {
        let attrs = *self.vocab.attrs.get(id as usize)?;
        Some(if attrs & attr::CONTROL != 0 {
            TokenKind::Control
        } else if attrs & attr::USER_DEFINED != 0 {
            TokenKind::UserDefined
        } else if attrs & attr::UNKNOWN != 0 {
            TokenKind::Unknown
        } else if attrs & attr::NORMAL != 0 {
            TokenKind::Normal
        } else if attrs & attr::UNUSED != 0 {
            TokenKind::Unused
        } else {
            TokenKind::Undefined
        })
    }

    /// The id of the control, user defined or unknown token with exactly this
    /// text, for example `"<|im_end|>"`.
    pub fn special_token_id(&self, text: &str) -> Option<u32> {
        self.markers_all.iter().find(|m| *m.text == *text.as_bytes()).map(|m| m.id)
    }

    /// The texts of the control and unknown tokens: the ones that [`encode`](Self::encode)
    /// cuts only with `parse_special`, not the user-defined tokens that any text spells.
    pub fn control_token_texts(&self) -> Vec<&str> {
        self.markers_all
            .iter()
            .filter(|m| m.control && !m.text.is_empty())
            .filter_map(|m| std::str::from_utf8(&m.text).ok())
            .collect()
    }

    /// The byte positions in `text` where a break keeps a guarded-token spelling
    /// plain, without the guarded tokens of `skip`.
    pub fn control_break_positions(
        &self,
        text: &str,
        skip: &[u32],
        guarded: &ControlTexts,
    ) -> Vec<usize> {
        guarded.positions(text, skip)
    }

    /// The tokens of `text`.
    ///
    /// The text is bytes, not `&str`: llama.cpp accepts anything, and so does
    /// this. Every byte that does not start a valid UTF-8 sequence is read as
    /// U+FFFD, one replacement per byte, so a truncated sequence gives as many
    /// replacements as it has bytes. (The surrogates U+D800 to U+DFFF, which
    /// strict UTF-8 refuses, are accepted.)
    pub fn encode(&self, text: impl AsRef<[u8]>, options: EncodeOptions) -> Vec<u32> {
        let text = text.as_ref();
        let mut out = Vec::with_capacity(text.len() / 3 + 4);
        self.encode_into(text, options, &mut out);
        out
    }

    /// Like [`encode`](Self::encode), with `plain_breaks` byte offsets in `text`, in
    /// ascending order, where a guarded-token spelling is plain. A guarded token whose
    /// text spans a position strictly inside it is not cut; a user-defined token that is
    /// not guarded is cut as before, across a break too.
    pub fn encode_with_plain_breaks(
        &self,
        text: impl AsRef<[u8]>,
        options: EncodeOptions,
        plain_breaks: &[usize],
        guarded: &ControlTexts,
    ) -> Vec<u32> {
        let text = text.as_ref();
        let mut out = Vec::with_capacity(text.len() / 3 + 4);
        self.encode_into_with_plain_breaks(text, options, plain_breaks, Some(guarded), &mut out);
        out
    }

    /// Like [`encode`](Self::encode), appending to `out`.
    pub fn encode_into(&self, text: &[u8], options: EncodeOptions, out: &mut Vec<u32>) {
        self.encode_into_with_plain_breaks(text, options, &[], None, out);
    }

    fn encode_into_with_plain_breaks(
        &self,
        text: &[u8],
        options: EncodeOptions,
        plain_breaks: &[usize],
        guarded: Option<&ControlTexts>,
        out: &mut Vec<u32>,
    ) {
        if options.add_special && self.vocab.add_bos {
            out.extend(self.vocab.special.bos);
        }
        match self.pieces(text, options.parse_special, plain_breaks, guarded) {
            None => self.encode_text(text, out),
            Some(pieces) => {
                for piece in pieces {
                    match piece {
                        Piece::Text(range) => self.encode_text(&text[range], out),
                        Piece::Token(id) => out.push(id),
                    }
                }
            }
        }
        if options.add_special && self.vocab.add_eos {
            out.extend(self.vocab.special.eos);
        }
    }

    /// The words the pre-tokenizer cuts `text` into, as BPE sees them (after
    /// invalid bytes have become U+FFFD). Special tokens are not looked for.
    pub fn pre_tokenize(&self, text: impl AsRef<[u8]>) -> Vec<Vec<u8>> {
        let text = sanitize(text.as_ref());
        let mut words = Vec::new();
        match self.pre {
            Pre::Qwen35 | Pre::Qwen4 => {
                pretok::split(&text, classes(), |w| words.push(w.to_vec()));
            }
            Pre::Inkling2 => {
                pretok::split_inkling2(&text, classes(), |w| words.push(w.to_vec()));
            }
        }
        words
    }

    /// BPE of text without special tokens.
    fn encode_text(&self, text: &[u8], out: &mut Vec<u32>) {
        let text = sanitize(text);
        let (merges, byte_token) = (&self.vocab.merges, &self.vocab.byte_token);
        let whole = &self.vocab.whole_words;
        // A word of the pre-tokenizer: with `Pre::Qwen4` a word that is a token is that
        // token, else BPE builds it.
        let word_tokens = |word: &[u8], out: &mut Vec<u32>| match whole.get(word) {
            Some(&id) => out.push(id),
            None => encode_word(merges, byte_token, word, out),
        };
        // Short texts do not repeat enough to pay for filling a cache.
        if text.len() < CACHE_FROM {
            match self.pre {
                Pre::Qwen35 | Pre::Qwen4 => {
                    pretok::split(&text, classes(), |word| word_tokens(word, out));
                }
                Pre::Inkling2 => {
                    pretok::split_inkling2(&text, classes(), |word| word_tokens(word, out));
                }
            }
            return;
        }
        CACHE.with_borrow_mut(|cache| {
            let cache = cache.get_or_insert_with(|| WordCache::new(self.id));
            cache.belong_to(self.id);
            match self.pre {
                Pre::Qwen35 | Pre::Qwen4 => pretok::split(&text, classes(), |word| {
                    if word.len() > MAX_WORD {
                        return word_tokens(word, out);
                    }
                    if let Some(tokens) = cache.get(word) {
                        return out.extend_from_slice(tokens);
                    }
                    let from = out.len();
                    word_tokens(word, out);
                    cache.put(word, &out[from..]);
                }),
                Pre::Inkling2 => pretok::split_inkling2(&text, classes(), |word| {
                    if word.len() > MAX_WORD {
                        return word_tokens(word, out);
                    }
                    if let Some(tokens) = cache.get(word) {
                        return out.extend_from_slice(tokens);
                    }
                    let from = out.len();
                    word_tokens(word, out);
                    cache.put(word, &out[from..]);
                }),
            }
        });
    }

    /// Cuts the special tokens out of `text`, or `None` when it has none.
    ///
    /// This follows llama.cpp token by token: each marker, the longest first,
    /// is looked for in the pieces of text that the markers before it left,
    /// and every occurrence is cut out. A marker never reaches into the text
    /// of one cut before it, even when that makes the markers overlap.
    fn pieces(
        &self,
        text: &[u8],
        parse_special: bool,
        plain_breaks: &[usize],
        guarded: Option<&ControlTexts>,
    ) -> Option<Vec<Piece>> {
        let markers = if parse_special { &self.markers_all } else { &self.markers_user };
        // The places where some marker could start, by first byte.
        let mut leads = [false; 256];
        for marker in markers {
            leads[usize::from(marker.text[0])] = true;
        }
        let mut starts: Vec<Vec<usize>> = vec![Vec::new(); 256];
        let mut any = false;
        for (i, byte) in text.iter().enumerate() {
            if leads[usize::from(*byte)] {
                starts[usize::from(*byte)].push(i);
                any = true;
            }
        }
        if !any {
            return None;
        }

        let mut pieces = vec![Piece::Text(0..text.len())];
        let mut cut_any = false;
        for marker in markers {
            let candidates = &starts[usize::from(marker.text[0])];
            if candidates.is_empty() {
                continue;
            }
            let mut next = Vec::with_capacity(pieces.len() + 2);
            for piece in pieces.drain(..) {
                let Piece::Text(range) = piece else {
                    next.push(piece);
                    continue;
                };
                let mut from = range.start;
                let mut at = candidates.partition_point(|c| *c < range.start);
                while let Some(&candidate) = candidates.get(at) {
                    if candidate + marker.text.len() > range.end {
                        break;
                    }
                    at += 1;
                    if candidate < from
                        || text[candidate..candidate + marker.text.len()] != *marker.text
                    {
                        continue;
                    }
                    if !plain_breaks.is_empty()
                        && guarded.is_some_and(|guarded| guarded.contains(marker.id))
                    {
                        let gap = plain_breaks.partition_point(|offset| *offset <= candidate);
                        let inside = plain_breaks
                            .get(gap)
                            .is_some_and(|offset| *offset < candidate + marker.text.len());
                        let before =
                            marker.single_char && gap > 0 && plain_breaks[gap - 1] == candidate;
                        if inside || before {
                            continue;
                        }
                    }
                    if candidate > from {
                        next.push(Piece::Text(from..candidate));
                    }
                    next.push(Piece::Token(marker.id));
                    cut_any = true;
                    from = candidate + marker.text.len();
                }
                if from < range.end {
                    next.push(Piece::Text(from..range.end));
                }
            }
            pieces = next;
        }
        cut_any.then_some(pieces)
    }
}

impl Tokenizer {
    /// The bytes that token `id` stands for in text.
    ///
    /// Control and unknown tokens stand for nothing unless `special` is set; then
    /// they are their own text. User defined tokens are always their text.
    /// Unused tokens never stand for anything.
    ///
    /// # Errors
    ///
    /// [`Error::TokenOutOfRange`] when `id` is not in the vocabulary.
    pub fn piece(&self, id: u32, special: bool) -> Result<&[u8]> {
        let attrs = *self
            .vocab
            .attrs
            .get(id as usize)
            .ok_or(Error::TokenOutOfRange { id, n_tokens: self.n_tokens() })?;
        if !special && attrs & (attr::CONTROL | attr::UNKNOWN) != 0 {
            return Ok(b"");
        }
        Ok(self.vocab.pieces.get(id as usize))
    }

    /// The bytes of a sequence of tokens. With `special`, control tokens are
    /// written as their text; without, they are left out.
    ///
    /// Decoding with `special` the tokens of a text gives the text back byte for
    /// byte, when the text is valid UTF-8 (see [`encode`](Self::encode) for what
    /// becomes of the rest).
    ///
    /// # Errors
    ///
    /// [`Error::TokenOutOfRange`] for an id that is not in the vocabulary.
    pub fn decode(&self, ids: &[u32], special: bool) -> Result<Vec<u8>> {
        let mut out = Vec::with_capacity(ids.len() * 4);
        for &id in ids {
            out.extend_from_slice(self.piece(id, special)?);
        }
        Ok(out)
    }
}

impl Tokenizer {
    /// Whether the model file has a chat template.
    pub fn has_chat_template(&self) -> bool {
        self.chat.is_some() || self.chat_tool_use.is_some()
    }

    /// The text of the model file's chat template: the default one, else the
    /// one for conversations with tools.
    pub fn chat_template_source(&self) -> Option<&str> {
        let template = self.chat.as_ref().or(self.chat_tool_use.as_ref())?.as_ref().ok()?;
        Some(template.source())
    }

    /// The texts of every chat template of the model file that compiled: the
    /// default one and the one for conversations with tools.
    pub fn chat_template_sources(&self) -> Vec<&str> {
        [self.chat.as_ref(), self.chat_tool_use.as_ref()]
            .into_iter()
            .filter_map(|template| template?.as_ref().ok().map(ChatTemplate::source))
            .collect()
    }

    /// Compiles `source` as a chat template of this model, with the texts of
    /// its beginning and end tokens: a template that takes the place of the
    /// file's ([`ChatOptions::template`]).
    ///
    /// # Errors
    ///
    /// Those of [`ChatTemplate::new`].
    pub fn compile_template(&self, source: &str) -> std::result::Result<ChatTemplate, ChatError> {
        let text_of = |id: Option<u32>| {
            id.and_then(|id| self.piece(id, true).ok())
                .map(|piece| String::from_utf8_lossy(piece).into_owned())
                .unwrap_or_default()
        };
        let special = &self.vocab.special;
        let (bos, eos) = (text_of(special.bos), text_of(special.eos));
        ChatTemplate::new(source, &bos, &eos).map(|template| {
            template.with_guarded(ControlTexts::for_template(&self.markers_all, source, &bos, &eos))
        })
    }

    /// Whether the model's chat template takes a system message only before
    /// every other message ([`ChatTemplate::system_first`]); false without a
    /// template.
    pub fn system_first(&self) -> bool {
        let template = self.chat.as_ref().or(self.chat_tool_use.as_ref());
        template.and_then(|t| t.as_ref().ok()).is_some_and(|t| t.system_first())
    }

    /// How the model's chat template handles thinking, or `None` if it has
    /// none (or no chat template, or one that cannot be used).
    pub fn thinking_format(&self) -> Option<ares_api::ThinkingFormat> {
        let template = self.chat.as_ref().or(self.chat_tool_use.as_ref())?.as_ref().ok()?;
        template.thinking_format()
    }

    /// How the model's chat template writes the calls of tools, or `None` if
    /// it writes them in a form that is not understood (or has no template for
    /// them). The template asked is the one a conversation with tools is
    /// rendered by.
    pub fn tool_format(&self) -> Option<ares_api::ToolFormat> {
        let template = self.chat_tool_use.as_ref().or(self.chat.as_ref())?.as_ref().ok()?;
        template.tool_format()
    }

    /// The template that renders a conversation with `tools` under `options`:
    /// the one `options` names, else the model's template for tools when there
    /// are tools and the file has one, else its default template.
    ///
    /// # Errors
    ///
    /// [`ChatError::NoTemplate`] if the file has none, or the error of the
    /// selected template if it cannot be used.
    pub fn chat_template<'a>(
        &'a self,
        tools: &[Tool],
        options: &'a ChatOptions,
    ) -> std::result::Result<&'a ChatTemplate, ChatError> {
        match (&options.template, &self.chat_tool_use, &self.chat) {
            (Some(given), _, _) => Ok(given.as_ref()),
            (None, Some(tool_use), _) if !tools.is_empty() => {
                tool_use.as_ref().map_err(Clone::clone)
            }
            (None, _, Some(default)) => default.as_ref().map_err(Clone::clone),
            (None, Some(tool_use), None) => tool_use.as_ref().map_err(Clone::clone),
            (None, None, None) => Err(ChatError::NoTemplate),
        }
    }

    /// The prompt for a conversation, made by the model's chat template.
    ///
    /// A conversation with tools is rendered by the model's template for tools
    /// if it has one, and by its default template otherwise. The text still has
    /// to be encoded, with [`EncodeOptions::parse_special`] set: the template
    /// writes the control tokens (`<|im_start|>`) as text.
    ///
    /// If the model adds a beginning-of-text token when it encodes, a prompt
    /// that begins with that token's text loses it here, so that it is not there
    /// twice; the same for the end-of-text token at the end.
    ///
    /// # Errors
    ///
    /// [`ChatError::NoTemplate`] if the file has none, the error of the template
    /// if it uses something that is not supported, and the errors of
    /// [`ChatTemplate::render`].
    pub fn render_chat(
        &self,
        messages: &[Message],
        tools: &[Tool],
        options: &ChatOptions,
    ) -> std::result::Result<String, ChatError> {
        self.render_chat_with_break(messages, tools, options, None)
    }

    /// Like [`render_chat`](Self::render_chat), with `break_char` as the
    /// character the prompt's text carries at the places where a spelling is
    /// kept plain. Comparisons that ask about text ignore it.
    pub fn render_chat_with_break(
        &self,
        messages: &[Message],
        tools: &[Tool],
        options: &ChatOptions,
        break_char: Option<char>,
    ) -> std::result::Result<String, ChatError> {
        let template = self.chat_template(tools, options)?;
        let mut prompt = template.render_with_break(messages, tools, options, break_char)?;
        let special = &self.vocab.special;
        let text_of = |id: Option<u32>| {
            id.and_then(|id| self.piece(id, true).ok())
                .filter(|p| !p.is_empty())
                .map(<[u8]>::to_vec)
        };
        if let (true, Some(bos)) = (self.vocab.add_bos, text_of(special.bos))
            && prompt.as_bytes().starts_with(&bos)
        {
            prompt.drain(..bos.len());
        }
        if let (true, Some(eos)) = (self.vocab.add_eos, text_of(special.eos))
            && prompt.as_bytes().ends_with(&eos)
        {
            prompt.truncate(prompt.len() - eos.len());
        }
        Ok(prompt)
    }
}
