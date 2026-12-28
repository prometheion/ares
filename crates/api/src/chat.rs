//! What a model's chat template declares, as far as the front end needs it.

use serde::{Deserialize, Serialize};

/// What a model's chat template declares.
///
/// The engine reads it off the template (nothing here is known by the name of
/// a model) and the front end uses it to understand the text the model
/// generates and to refuse what the template cannot do.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChatFormat {
    /// How the model thinks, or `None` if its template has no thinking.
    pub thinking: Option<ThinkingFormat>,
    /// How the model writes a call of a tool, or `None` if its template
    /// writes calls in no way the engine knows (or has no tools at all).
    pub tools: Option<ToolFormat>,
    /// Whether the template takes a system message only before every other
    /// message, as Qwen's do: the front end then joins the system messages
    /// before the conversation into one and gives one inside it to the
    /// template as a message of the user.
    #[serde(default)]
    pub system_first: bool,
}

/// How a model writes the calls of tools into its reply: every call between
/// tags, the name of the tool in a tag of its own, and each argument between
/// a tag that names it and a tag that closes it. The template of Qwen3.8
/// writes
///
/// ```text
/// <tool_call>
/// <function=NAME>
/// <parameter=KEY>
/// VALUE
/// </parameter>
/// </function>
/// </tool_call>
/// ```
///
/// A value that is a string stands as it is, without quotes; every other
/// value is JSON. The pieces are what the template writes around the name,
/// the keys and the values, white space included.
///
/// The other form that templates write is one JSON object between tags
/// (Hermes' and Qwen2.5's), the arguments as an object in it:
///
/// ```text
/// <tool_call>
/// {"name": "NAME", "arguments": {"KEY": VALUE}}
/// </tool_call>
/// ```
///
/// It has the same pieces without the three of an argument: `call_open` is
/// `"<tool_call>\n{\"name\": \""`, `name_close` is `"\", \"arguments\": "`, the
/// arguments follow as a JSON object, and `call_close` is `"}\n</tool_call>"`.
/// `param_open`, `key_close` and `param_close` are empty
/// ([`ToolFormat::json_arguments`]).
///
/// A third form writes the same JSON object with no tag after it (Mistral's):
/// the arguments follow a marker and the name, and the call ends where the
/// object ends.
///
/// ```text
/// [TOOL_CALLS]NAME[ARGS]{"KEY": VALUE}
/// ```
///
/// `call_open` is `"[TOOL_CALLS]"`, `name_close` is `"[ARGS]"`, and
/// `call_close` is empty, as are the three pieces of an argument. Only a form
/// with JSON arguments may have an empty `call_close`: the bracket that closes
/// the object ends the call.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolFormat {
    /// From the start of a call to the name of the tool
    /// (`"<tool_call>\n<function="`).
    pub call_open: String,
    /// After the name (`">\n"`).
    pub name_close: String,
    /// Before the key of an argument (`"<parameter="`).
    pub param_open: String,
    /// Between the key and the value (`">\n"`).
    pub key_close: String,
    /// After the value (`"\n</parameter>\n"`).
    pub param_close: String,
    /// After the last argument, to the end of the call
    /// (`"</function>\n</tool_call>"`). Empty when the call ends with its JSON
    /// object (Mistral's form).
    pub call_close: String,
    /// What the template writes between the text of a message and its first
    /// call (`"\n\n"`).
    pub before_calls: String,
    /// What it writes between two calls (`"\n"`).
    pub between_calls: String,
}

impl ToolFormat {
    /// Whether the arguments of a call are one JSON object between
    /// `name_close` and `call_close`, not tagged one by one: the form has no
    /// tags for an argument.
    pub fn json_arguments(&self) -> bool {
        self.param_open.is_empty()
    }

    /// The text that tells a call has begun: the start of `call_open` up to
    /// its first white space (`"<tool_call>"`).
    pub fn trigger(&self) -> &str {
        let end = self.call_open.find(|c: char| c.is_ascii_whitespace());
        &self.call_open[..end.unwrap_or(self.call_open.len())]
    }

    /// What follows the trigger in `call_open` (`"\n<function="`).
    pub fn after_trigger(&self) -> &str {
        &self.call_open[self.trigger().len()..]
    }
}

/// How a model thinks before it answers: reasoning between two tags, whose
/// opening the template may already have written into the prompt.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ThinkingFormat {
    /// What the template writes before the reasoning of an assistant message:
    /// the opening tag and the white space after it (`"<think>\n"`).
    pub start: String,
    /// What it writes after the reasoning: the white space before the closing
    /// tag, the tag and the white space after it (`"\n</think>\n\n"`).
    pub end: String,
    /// The end of the prompt from the opening tag on when the model thinks
    /// (`"<think>\n"`; empty if the prompt has no tag and the model writes the
    /// opening itself).
    pub prompt_on: String,
    /// The same when thinking is off (`"<think>\n\n</think>\n\n"`).
    pub prompt_off: String,
    /// Whether the model thinks when a request does not say: the template's
    /// own answer, changed by the variables the engine was started with.
    pub on_by_default: bool,
    /// Whether the template reads `reasoning_effort`.
    pub effort: bool,
    /// The usual values of `reasoning_effort` (`minimal`, `low`, `medium`,
    /// `high`, `xhigh`, `max`) that the template refuses, when it reads it.
    #[serde(default)]
    pub refused_efforts: Vec<String>,
    /// When the template writes a reply as named channels between control
    /// tokens (Muse Glimmer's ATEM): the pieces of a channel header and its
    /// ends, and which recipient carries reasoning.
    #[serde(default)]
    pub channels: Option<ChannelFormat>,
}

/// The channel framing of a chat template whose replies are messages with a
/// recipient (`<|start|>assistant to=self<|message|>...<|eom|>`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChannelFormat {
    /// The start of an assistant channel before its recipient (`<|start|>assistant`).
    pub prompt: String,
    /// What stands between `prompt` and the recipient (`" to="`).
    pub recipient: String,
    /// What closes the recipient and opens the body (`"<|message|>"`).
    pub message: String,
    /// What ends a channel that another channel of the turn follows (`"<|eom|>"`).
    pub channel_end: String,
    /// What ends the turn (`"<|eot|>"`).
    pub turn_end: String,
    /// The recipient whose body is reasoning (`"self"`).
    pub reasoning: String,
}

impl ThinkingFormat {
    /// The opening tag without the white space around it.
    pub fn start_tag(&self) -> &str {
        self.start.trim_matches(|c: char| c.is_ascii_whitespace())
    }

    /// The closing tag without the white space around it.
    pub fn end_tag(&self) -> &str {
        self.end.trim_matches(|c: char| c.is_ascii_whitespace())
    }

    /// Whether `enable_thinking` changes the end of the prompt.
    pub fn switchable(&self) -> bool {
        self.prompt_on != self.prompt_off
    }
}
