//! The grammar of a reply that calls tools.
//!
//! A model writes a call as its chat template writes the calls of earlier
//! turns ([`ToolFormat`]): the name of the tool in a tag, and each argument
//! between a tag that names it and a tag that closes it, or the name and the
//! arguments as one JSON object between tags. [`CallRule::lark`]
//! writes the grammar of such calls for the tools of a request, after the
//! grammar llama-server builds for the same format:
//!
//! - the name is one of the tools';
//! - the arguments are the properties of the tool's schema: the required ones
//!   first, each once, in any order (in the order of the schema when there are
//!   more than [`MAX_PERMUTED`]), then the others in any order;
//! - a value whose schema allows no string is JSON that the schema accepts; a
//!   value that can only be a string is text up to the closing tag, or one of
//!   the strings of its `enum` or `const`, and follows the `pattern`,
//!   `format`, `minLength` and `maxLength` of its schema (`crate::strings`);
//!   a value that may be a string or something else is text up to the closing
//!   tag;
//! - in the form with one JSON object, the arguments are that object, held to
//!   the tool's schema as a whole (its properties in the order of the schema;
//!   no property it does not name, unless it says `additionalProperties`);
//! - a call may be followed by white space and, when several calls are
//!   allowed, by another call; then the reply ends.

use ares_api::{DsmlFormat, Json, ToolFormat};

use crate::references::{Document, Place, Room};
use crate::schema::with_options;
use crate::{Error, strings};

/// Up to this many required arguments are accepted in any order; more are
/// accepted in the order of the schema (llama.cpp's limit).
pub const MAX_PERMUTED: usize = 6;

/// llama.cpp's `space`: nothing, one space, or line breaks and an indent.
const SPACE: &str = r"/ |\n{1,2}[ \t]{0,20}/";

/// A tool a reply may call.
#[derive(Debug, Clone, Copy)]
pub struct Callable<'a> {
    pub name: &'a str,
    /// The JSON schema of the arguments (`parameters`), if the tool has one.
    pub parameters: Option<&'a Json>,
}

/// What a reply that calls tools may be.
#[derive(Debug, Clone, Copy)]
pub struct CallRule<'a> {
    pub format: &'a ToolFormat,
    pub tools: &'a [Callable<'a>],
    /// Whether a reply may hold several calls.
    pub parallel: bool,
    /// Whether the grammar starts after the format's trigger (the reply was
    /// free up to it); otherwise the reply is calls from its first token, after
    /// the white space a template writes before them.
    pub triggered: bool,
}

/// The kinds of JSON value a schema allows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ValueTypes(u8);

impl ValueTypes {
    const STRING: u8 = 1;
    const NUMBER: u8 = 2;
    const BOOLEAN: u8 = 4;
    const NULL: u8 = 8;
    const OBJECT: u8 = 16;
    const ARRAY: u8 = 32;
    const ALL: u8 = 63;

    /// The kinds the property `key` of the schema `parameters` allows; every
    /// kind for a property the schema does not describe.
    pub fn of(parameters: Option<&Json>, key: &str) -> Self {
        let Some(root) = parameters else { return Self(Self::ALL) };
        let document = Document::new(root);
        property(&document, key)
            .map_or(Self(Self::ALL), |schema| Self::of_schema(schema, &document))
    }

    /// The kinds `schema` allows, inside the tool's schema `document`. A schema
    /// that contradicts itself allows no kind and no value; it is read as
    /// one that says nothing, so that the grammar and the reader of the reply
    /// agree on how its value is written.
    fn of_schema<'a>(schema: Place<'a>, document: &Document<'a>) -> Self {
        match types(schema, document, 0) {
            0 => Self(Self::ALL),
            kinds => Self(kinds),
        }
    }

    /// Whether a value can only be a string.
    pub fn only_string(self) -> bool {
        self.0 == Self::STRING
    }

    /// Whether a value can be a string.
    pub fn has_string(self) -> bool {
        self.0 & Self::STRING != 0
    }

    /// Whether `value` is of one of the kinds.
    pub fn allows(self, value: &Json) -> bool {
        self.0 & kind(value) != 0
    }
}

/// Whether `value` is one the property `key` of the schema `parameters` allows:
/// of a kind it allows, one of its `enum`, its `const`, within its `minimum`
/// and `maximum` (and the exclusive ones) and, for a string, its `minLength`
/// and `maxLength` in characters. Other keywords (`pattern`, `format`, the
/// items of an array, the properties of an object) are not looked at: the
/// grammar holds a call to them, the reader of a call written without one
/// does not.
pub fn admits(parameters: Option<&Json>, key: &str, value: &Json) -> bool {
    let Some(root) = parameters else { return true };
    let document = Document::new(root);
    let Some(argument) = property(&document, key) else { return true };
    if !ValueTypes::of_schema(argument, &document).allows(value) {
        return false;
    }
    let Some(Place { schema, .. }) = resolve(argument, &document, 0) else { return true };
    if let Some(options) = schema.get("enum").and_then(Json::as_array)
        && !options.iter().any(|option| option == value)
    {
        return false;
    }
    if schema.get("const").is_some_and(|only| only != value) {
        return false;
    }
    let number = match value {
        Json::Int(n) => Some(*n as f64),
        Json::Uint(n) => Some(*n as f64),
        Json::Float(n) => Some(*n),
        _ => None,
    };
    let bound = |name: &str| match schema.get(name)? {
        Json::Int(n) => Some(*n as f64),
        Json::Uint(n) => Some(*n as f64),
        Json::Float(n) => Some(*n),
        _ => None,
    };
    if let Some(number) = number {
        let ok = bound("minimum").is_none_or(|low| number >= low)
            && bound("maximum").is_none_or(|high| number <= high)
            && bound("exclusiveMinimum").is_none_or(|low| number > low)
            && bound("exclusiveMaximum").is_none_or(|high| number < high);
        if !ok {
            return false;
        }
    }
    if let Json::String(text) = value {
        let length = text.chars().count() as f64;
        if bound("minLength").is_some_and(|low| length < low)
            || bound("maxLength").is_some_and(|high| length > high)
        {
            return false;
        }
    }
    true
}

fn kind(value: &Json) -> u8 {
    match value {
        Json::String(_) => ValueTypes::STRING,
        Json::Int(_) | Json::Uint(_) | Json::Float(_) => ValueTypes::NUMBER,
        Json::Bool(_) => ValueTypes::BOOLEAN,
        Json::Null => ValueTypes::NULL,
        Json::Object(_) => ValueTypes::OBJECT,
        Json::Array(_) => ValueTypes::ARRAY,
    }
}

/// The schema of the property `key`.
fn property<'a>(document: &Document<'a>, key: &str) -> Option<Place<'a>> {
    let object = resolve(document.root(), document, 0)?;
    Some(object.argument(object.schema.get("properties")?.get(key)?))
}

/// `schema` with a chain of `$ref` into the document followed.
fn resolve<'a>(schema: Place<'a>, document: &Document<'a>, depth: u8) -> Option<Place<'a>> {
    match schema.schema.get("$ref").and_then(Json::as_str) {
        Some(_) if depth > 16 => None,
        Some(reference) => resolve(document.target(reference, schema)?, document, depth + 1),
        None => Some(schema),
    }
}

/// The kinds of value `schema` allows, as llama.cpp works them out: from
/// `const`, `enum`, `type`, a `$ref`, the union of `anyOf` and `oneOf` and the
/// intersection of `allOf`. A schema that says none of it allows every kind; a
/// reference that cannot be followed allows none.
///
/// Each schema is worked out once for a depth: a union that names itself many
/// times would otherwise be followed along every way through it.
fn types<'a>(schema: Place<'a>, document: &Document<'a>, depth: u8) -> u8 {
    if !matches!(schema.schema, Json::Object(_)) {
        return ValueTypes::ALL;
    }
    if depth > 16 {
        return 0;
    }
    let known = (schema.key(), depth);
    if let Some(kinds) = document.kinds.borrow().get(&known) {
        return *kinds;
    }
    let kinds = types_of_members(schema, document, depth);
    document.kinds.borrow_mut().insert(known, kinds);
    kinds
}

fn types_of_members<'a>(schema: Place<'a>, document: &Document<'a>, depth: u8) -> u8 {
    let members = schema.schema;
    let inside = |child: &'a Json| types(schema.inside(child), document, depth + 1);
    let mut allowed = ValueTypes::ALL;
    if let Some(value) = members.get("const") {
        allowed &= kind(value);
    }
    if let Some(Json::Array(values)) = members.get("enum") {
        allowed &= values.iter().fold(0, |all, value| all | kind(value));
    }
    let named = |name: &Json| match name.as_str() {
        Some("string") => ValueTypes::STRING,
        Some("number" | "integer") => ValueTypes::NUMBER,
        Some("boolean") => ValueTypes::BOOLEAN,
        Some("null") => ValueTypes::NULL,
        Some("object") => ValueTypes::OBJECT,
        Some("array") => ValueTypes::ARRAY,
        _ => 0,
    };
    match members.get("type") {
        Some(Json::Array(names)) => allowed &= names.iter().fold(0, |all, n| all | named(n)),
        Some(name) => allowed &= named(name),
        None => {}
    }
    if let Some(reference) = members.get("$ref").and_then(Json::as_str) {
        let target = document.target(reference, schema);
        allowed &= target.map_or(0, |target| types(target, document, depth + 1));
    }
    for union in ["anyOf", "oneOf"] {
        if let Some(Json::Array(children)) = members.get(union) {
            allowed &= children.iter().fold(0, |all, child| all | inside(child));
        }
    }
    if let Some(Json::Array(children)) = members.get("allOf") {
        allowed &= children.iter().fold(ValueTypes::ALL, |all, child| all & inside(child));
    }
    allowed
}

/// The strings a string-only schema is limited to by `enum` or `const`.
fn choices<'a>(schema: Place<'a>, document: &Document<'a>) -> Option<Vec<String>> {
    let Place { schema, .. } = resolve(schema, document, 0)?;
    let strings = |values: &[Json]| -> Option<Vec<String>> {
        values.iter().map(|v| v.as_str().map(str::to_owned)).collect()
    };
    match (schema.get("const"), schema.get("enum")) {
        (Some(value), _) => strings(std::slice::from_ref(value)),
        (None, Some(Json::Array(values))) => strings(values),
        _ => None,
    }
}

/// A string literal of the grammar.
fn literal(text: &str) -> String {
    serde_json::to_string(text).expect("a string is JSON")
}

impl CallRule<'_> {
    /// The grammar in the Lark syntax of the engine, starting at `start`.
    ///
    /// # Errors
    ///
    /// [`Error::Schema`] when a tool cannot be written in the format: a name or
    /// a key that holds what the format ends it with, a string of an `enum`
    /// that holds the tag that closes a value.
    pub fn lark(&self) -> Result<String, Error> {
        if self.tools.is_empty() {
            return Err(Error::Schema("there is no tool to call".into()));
        }
        if let Some(dsml) = &self.format.dsml {
            return self.lark_dsml(dsml);
        }
        let format = self.format;
        let mut rules = Vec::new();
        let mut uses_text = false;
        let mut room = Room::new(self.tools.len());
        let (mut first, mut next) = (Vec::new(), Vec::new());
        for (index, tool) in self.tools.iter().enumerate() {
            let name = tool.name;
            let escaped = format.json_arguments()
                && name.chars().any(|c| matches!(c, '"' | '\\') || c.is_control());
            if name.is_empty() || name.contains(&format.name_close) || escaped {
                return Err(Error::Schema(format!(
                    "the tool name {name:?} cannot be written in the model's format for calls"
                )));
            }
            let body = if format.json_arguments() {
                rules.push(format!("a{index}: %json {}", arguments_schema(tool, &mut room)?));
                format!("a{index} ")
            } else {
                self.body(index, tool, &mut rules, &mut uses_text, &mut room)?
            };
            // A call whose end is empty ends with its JSON object: nothing
            // stands after the body.
            if format.call_close.is_empty() {
                rules.push(format!("b{index}: {body}"));
            } else {
                rules.push(format!("b{index}: {body}{}", literal(&format.call_close)));
            }
            let header = |open: &str| literal(&format!("{open}{name}{}", format.name_close));
            first.push(format!("{} b{index}", header(format.after_trigger())));
            next.push(format!("{} b{index}", header(&format.call_open)));
        }
        let mut lark = String::new();
        let more = if self.parallel { "(WS? next)* WS?" } else { "WS?" };
        if self.triggered {
            lark.push_str(&format!("start: first more\nfirst: {}\n", first.join(" | ")));
        } else {
            lark.push_str("start: WS? next more\n");
        }
        lark.push_str(&format!("more: {more}\nWS: {SPACE}\n"));
        if self.parallel || !self.triggered {
            lark.push_str(&format!("next: {}\n", next.join(" | ")));
        }
        if uses_text {
            lark.push_str(&format!("text[suffix={}]: /(?s:.*)/\n", literal(&format.param_close)));
        }
        for rule in rules {
            lark.push_str(&rule);
            lark.push('\n');
        }
        Ok(lark)
    }

    /// The grammar of the DSML form of calls: a block of invokes, each call
    /// with the type of every argument in its `string` attribute.
    fn lark_dsml(&self, format: &DsmlFormat) -> Result<String, Error> {
        let mut rules = Vec::new();
        let mut uses_text = false;
        let mut room = Room::new(self.tools.len());
        let mut calls = Vec::new();
        for (index, tool) in self.tools.iter().enumerate() {
            let name = tool.name;
            if name.is_empty()
                || name.contains(&format.name_close)
                || name.contains(['"', '\\'])
                || name.chars().any(char::is_control)
            {
                return Err(Error::Schema(format!(
                    "the tool name {name:?} cannot be written in the model's format for calls"
                )));
            }
            let body =
                self.body_dsml(index, tool, format, &mut rules, &mut uses_text, &mut room)?;
            let header = literal(&format!("{}{}{}", format.invoke_open, name, format.name_close));
            rules.push(format!("c{index}: {header} WS? {body}{}", literal(&format.invoke_close)));
            calls.push(format!("c{index}"));
        }
        let mut lark = String::new();
        if self.triggered {
            lark.push_str("start: WS? first");
        } else {
            lark.push_str(&format!("start: WS? {} WS? first", literal(&format.calls_open)));
        }
        if self.parallel {
            lark.push_str(" (WS? first)*");
        }
        lark.push_str(&format!(" WS? {} WS?\n", literal(&format.calls_close)));
        lark.push_str(&format!("first: {}\n", calls.join(" | ")));
        lark.push_str(&format!("WS: {SPACE}\n"));
        if uses_text {
            lark.push_str(&format!("text[suffix={}]: /(?s:.*)/\n", literal(&format.param_close)));
        }
        for rule in rules {
            lark.push_str(&rule);
            lark.push('\n');
        }
        Ok(lark)
    }

    /// The arguments of a DSML call of tool `index` as an expression (empty
    /// for none, or ending in a blank), with the rules it uses added to
    /// `rules`. Every argument's rule carries the whitespace after it.
    fn body_dsml(
        &self,
        index: usize,
        tool: &Callable<'_>,
        format: &DsmlFormat,
        rules: &mut Vec<String>,
        uses_text: &mut bool,
        room: &mut Room,
    ) -> Result<String, Error> {
        let document = Document::new(tool.parameters.unwrap_or(&Json::Null));
        let object = resolve(document.root(), &document, 0)
            .unwrap_or_else(|| Document::new(&Json::Null).root());
        let properties = object.schema.get("properties").and_then(Json::as_object).unwrap_or(&[]);
        let is_required = |key: &str| {
            (object.schema.get("required"))
                .and_then(Json::as_array)
                .is_some_and(|names| names.iter().any(|name| name.as_str() == Some(key)))
        };
        let (mut required, mut optional) = (Vec::new(), Vec::new());
        for (at, (key, schema)) in properties.iter().enumerate() {
            if key.is_empty()
                || key.contains(&format.key_close)
                || key.contains('"')
                || key.chars().any(char::is_control)
            {
                return Err(Error::Schema(format!(
                    "the argument {key:?} of the tool {:?} cannot be written in the model's \
                     format for calls",
                    tool.name
                )));
            }
            let open = literal(&format!("{}{key}{}", format.param_open, format.key_close));
            let schema = object.argument(schema);
            let kinds = ValueTypes::of_schema(schema, &document);
            let mut alternatives = Vec::new();
            if kinds.has_string() {
                let string_open = literal(&format!("{}{}", format.string_value, format.value_open));
                let value = if let Some(strings) =
                    choices(schema, &document).filter(|_| kinds.only_string())
                {
                    if let Some(bad) = strings.iter().find(|s| s.contains(&format.param_close)) {
                        return Err(Error::Schema(format!(
                            "the value {bad:?} of the argument {key:?} of the tool {:?} holds \
                             the tag that closes a value",
                            tool.name
                        )));
                    }
                    let closed = |s: &String| literal(&format!("{s}{}", format.param_close));
                    format!("({})", strings.iter().map(closed).collect::<Vec<_>>().join(" | "))
                } else if let Some(held) = kinds
                    .only_string()
                    .then(|| resolve(schema, &document, 0))
                    .flatten()
                    .map(|string| strings::rules(string.schema))
                    .transpose()?
                    .flatten()
                {
                    let close = &format.param_close;
                    rules.push(format!(
                        "s{index}_{at}[suffix={}]: {held} & {}",
                        literal(close),
                        strings::before(close)
                    ));
                    format!("s{index}_{at}")
                } else {
                    *uses_text = true;
                    "text".to_owned()
                };
                alternatives.push(format!("{open} {string_open} {value}"));
            }
            if !kinds.only_string() {
                rules.push(format!("j{index}_{at}: %json {}", embedded(schema, &document, room)?));
                let json_open = literal(&format!("{}{}", format.json_value, format.value_open));
                alternatives.push(format!(
                    "{open} {json_open} j{index}_{at} {}",
                    literal(&format.param_close)
                ));
            }
            let content = match alternatives.as_slice() {
                [one] => one.clone(),
                many => format!("({})", many.join(" | ")),
            };
            let rule = format!("p{index}_{at}");
            rules.push(format!("{rule}: {content} WS?"));
            if is_required(key) { required.push(rule) } else { optional.push(rule) }
        }

        let mut body = String::new();
        match required.len() {
            0 => {}
            n if n == 1 || n > MAX_PERMUTED => {
                body.push_str(&required.join(" "));
                body.push(' ');
            }
            n => {
                for left in 1u32..(1 << n) {
                    let alternatives: Vec<String> = (0..n)
                        .filter(|bit| left >> bit & 1 != 0)
                        .map(|bit| match left & !(1 << bit) {
                            0 => required[bit].clone(),
                            rest => format!("{} r{index}_{rest}", required[bit]),
                        })
                        .collect();
                    rules.push(format!("r{index}_{left}: {}", alternatives.join(" | ")));
                }
                body.push_str(&format!("r{index}_{} ", (1u32 << n) - 1));
            }
        }
        if !optional.is_empty() {
            body.push_str(&format!("({})* ", optional.join(" | ")));
        }
        Ok(body)
    }

    /// The arguments of tool `index` as an expression (empty for none, or
    /// ending in a blank), with the rules it uses added to `rules`.
    fn body(
        &self,
        index: usize,
        tool: &Callable<'_>,
        rules: &mut Vec<String>,
        uses_text: &mut bool,
        room: &mut Room,
    ) -> Result<String, Error> {
        let format = self.format;
        let document = Document::new(tool.parameters.unwrap_or(&Json::Null));
        let object = resolve(document.root(), &document, 0)
            .unwrap_or_else(|| Document::new(&Json::Null).root());
        let properties = object.schema.get("properties").and_then(Json::as_object).unwrap_or(&[]);
        let is_required = |key: &str| {
            (object.schema.get("required"))
                .and_then(Json::as_array)
                .is_some_and(|names| names.iter().any(|name| name.as_str() == Some(key)))
        };
        let (mut required, mut optional) = (Vec::new(), Vec::new());
        for (at, (key, schema)) in properties.iter().enumerate() {
            if key.is_empty() || key.contains(&format.key_close) {
                return Err(Error::Schema(format!(
                    "the argument {key:?} of the tool {:?} cannot be written in the model's \
                     format for calls",
                    tool.name
                )));
            }
            let open = literal(&format!("{}{key}{}", format.param_open, format.key_close));
            let schema = object.argument(schema);
            let kinds = ValueTypes::of_schema(schema, &document);
            let value = if !kinds.has_string() {
                rules.push(format!("j{index}_{at}: %json {}", embedded(schema, &document, room)?));
                format!("j{index}_{at} {}", literal(&format.param_close))
            } else if let Some(strings) = choices(schema, &document).filter(|_| kinds.only_string())
            {
                if let Some(bad) = strings.iter().find(|s| s.contains(&format.param_close)) {
                    return Err(Error::Schema(format!(
                        "the value {bad:?} of the argument {key:?} of the tool {:?} holds the \
                         tag that closes a value",
                        tool.name
                    )));
                }
                let closed = |s: &String| literal(&format!("{s}{}", format.param_close));
                format!("({})", strings.iter().map(closed).collect::<Vec<_>>().join(" | "))
            } else if let Some(held) = kinds
                .only_string()
                .then(|| resolve(schema, &document, 0))
                .flatten()
                .map(|string| strings::rules(string.schema))
                .transpose()?
                .flatten()
            {
                // A string with rules: their lexeme, which ends at the first
                // closing tag as the text of any string does.
                let close = &format.param_close;
                rules.push(format!(
                    "s{index}_{at}[suffix={}]: {held} & {}",
                    literal(close),
                    strings::before(close)
                ));
                format!("s{index}_{at}")
            } else {
                *uses_text = true;
                "text".to_owned()
            };
            rules.push(format!("p{index}_{at}: {open} {value}"));
            let rule = format!("p{index}_{at}");
            if is_required(key) { required.push(rule) } else { optional.push(rule) }
        }

        let mut body = String::new();
        match required.len() {
            0 => {}
            n if n == 1 || n > MAX_PERMUTED => {
                body.push_str(&required.join(" "));
                body.push(' ');
            }
            n => {
                // One rule for every set of arguments still to come.
                for left in 1u32..(1 << n) {
                    let alternatives: Vec<String> = (0..n)
                        .filter(|bit| left >> bit & 1 != 0)
                        .map(|bit| match left & !(1 << bit) {
                            0 => required[bit].clone(),
                            rest => format!("{} r{index}_{rest}", required[bit]),
                        })
                        .collect();
                    rules.push(format!("r{index}_{left}: {}", alternatives.join(" | ")));
                }
                body.push_str(&format!("r{index}_{} ", (1u32 << n) - 1));
            }
        }
        if !optional.is_empty() {
            body.push_str(&format!("({})* ", optional.join(" | ")));
        }
        Ok(body)
    }
}

/// The schema of the arguments of a tool as one JSON object, as the engine
/// reads it inside a grammar: an object whose properties are the tool's, with
/// no other unless the schema allows them.
fn arguments_schema(tool: &Callable<'_>, room: &mut Room) -> Result<String, Error> {
    let mut schema = match tool.parameters {
        Some(parameters @ Json::Object(_)) => parameters.clone(),
        _ => Json::Object(Vec::new()),
    };
    if schema.get("type").is_none() {
        schema.insert("type", Json::from("object"));
    }
    // A schema that is put together from others, or that has a pattern for
    // names, says for itself which properties there may be.
    let composed = ["$ref", "allOf", "anyOf", "oneOf", "patternProperties", "additionalProperties"];
    if !composed.iter().any(|member| schema.get(member).is_some()) {
        schema.insert("additionalProperties", Json::Bool(false));
    }
    room.note_options(&schema)?;
    Ok(serde_json::to_string(&with_options(schema, &mut room.remainders)?)
        .expect("a JSON value is JSON"))
}

/// The schema of one argument as the engine reads it inside a grammar: with
/// what its references name in the tool's schema, and with the options every
/// schema of a request is read with.
fn embedded<'a>(
    schema: Place<'a>,
    document: &Document<'a>,
    room: &mut Room,
) -> Result<String, Error> {
    let schema = match schema.schema {
        Json::Bool(true) => Json::Object(Vec::new()),
        _ => document.taken_out(schema, room)?,
    };
    room.note_options(&schema)?;
    Ok(serde_json::to_string(&with_options(schema, &mut room.remainders)?)
        .expect("a JSON value is JSON"))
}

#[cfg(test)]
mod tests {
    use super::*;

    use serde_json::json;

    fn value(json: serde_json::Value) -> Json {
        serde_json::from_value(json).unwrap()
    }

    #[test]
    fn the_kinds_of_a_value_follow_the_schema() {
        let schema = value(json!({
            "type": "object",
            "properties": {
                "s": {"type": "string"},
                "n": {"type": "integer"},
                "either": {"type": ["string", "null"]},
                "choice": {"enum": ["a", "b"]},
                "mixed": {"enum": ["a", 1]},
                "ref": {"$ref": "#/$defs/count"},
                "any": {"description": "anything"},
                "union": {"anyOf": [{"type": "boolean"}, {"type": "array"}]},
                "both": {"allOf": [{"type": ["string", "number"]}, {"type": "number"}]},
            },
            "$defs": {"count": {"type": "number"}},
        }));
        let of = |key| ValueTypes::of(Some(&schema), key);
        assert!(of("s").only_string());
        assert!(!of("n").has_string());
        assert!(of("either").has_string() && !of("either").only_string());
        assert!(of("either").allows(&Json::Null) && !of("either").allows(&Json::Int(1)));
        assert!(of("choice").only_string());
        assert!(of("mixed").has_string() && of("mixed").allows(&Json::Int(1)));
        assert!(!of("ref").has_string() && of("ref").allows(&Json::Float(1.5)));
        assert_eq!(of("any"), ValueTypes(ValueTypes::ALL));
        assert_eq!(of("not there"), ValueTypes(ValueTypes::ALL));
        assert!(of("union").allows(&Json::Bool(true)) && of("union").allows(&Json::Array(vec![])));
        assert!(!of("both").has_string() && of("both").allows(&Json::Uint(u64::MAX)));
        // A schema that allows nothing is read as one that says nothing.
        let never = value(json!({"properties": {"x": {"type": "string", "enum": [1]}}}));
        assert_eq!(ValueTypes::of(Some(&never), "x"), ValueTypes(ValueTypes::ALL));
        assert_eq!(ValueTypes::of(None, "s"), ValueTypes(ValueTypes::ALL));
    }
}
