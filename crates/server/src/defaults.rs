//! The server's own defaults for the requests of a model: what a field of the
//! sampler means when a request leaves it out, and how long a reply may be.
//!
//! Each is an option of a model ([`crate::options`]), on the command line and
//! as a key of a preset file. An option that gives a field of a request its
//! default has the name of the field, with dashes: `--top-p` for `top_p`,
//! `--repeat-last-n` for `repeat_last_n`, `--max-tokens` for `max_tokens`
//! (the rows of [`crate::options::OPTIONS`] with a `Setting`). One option is
//! not a default but a bound: `--max-tokens-limit`, the most tokens of any
//! reply.
//!
//! # What a request gets
//!
//! A request's own value always holds. A field it leaves out, or writes as
//! `null`, takes the model's default, and without a default the engine's
//! built-in value, as it did before there were defaults. The defaults are
//! filled in where every route that generates takes its model
//! (`generate::prepare`), so they hold on `/v1/chat/completions`,
//! `/v1/completions`, `/v1/messages` and `/v1/responses` alike, also for the
//! fields the API of a route has no member for (`min_p` on `/v1/messages`).
//! `seed: -1`, llama.cpp's word for a seed of the request's own draw, is a
//! value and not a field left out: such a request does not get the model's
//! seed.
//!
//! There is one set of defaults for a model, not one for replies that think
//! and one for those that do not, as Strata and TensorFold keep them: the
//! production setup this server replaces has one, and the one value Qwen's
//! card gives differently for the two (the presence penalty) is 0 there for
//! both. A second set would be more keys of the same kind, applied in the
//! same place, where the server also reads what a request says about
//! thinking.
//!
//! # The length of a reply
//!
//! `--max-tokens` is the limit of a reply whose request names none: no
//! `max_tokens`, `max_completion_tokens`, `max_output_tokens` or `n_predict`,
//! or llama.cpp's `-1`, which llama-server reads as "the server's" too. It is
//! what llama-server's `--n-predict` is. `--max-tokens-limit` is the most any
//! request gets: one that asks for more gets this many and is not refused,
//! and one that names no limit gets `--max-tokens` or, without it, this.
//!
//! A limit is an upper bound and not an order for that many tokens, so a
//! reply the server's limit cut is a reply the request allows, as one that the
//! end of the context cut is. A refusal would lock out the clients that send
//! the same large number with every request (the Messages API requires the
//! member). The request can see what happened: the reply ends with `length`
//! (`max_tokens` on `/v1/messages`, `incomplete` on `/v1/responses`) and its
//! usage has the count, the response has the header [`LIMIT_HEADER`] with the
//! limit that took the place of the request's, and a response object of
//! `/v1/responses` says the limit in effect in `max_output_tokens`.

use ares_api::{SamplerKind, Sampling};
use ares_gguf::{Gguf, Value};

use crate::openai::request::Parsed;
use crate::options::{Invalid, OPTIONS};

/// The header of a response whose request asked for more tokens than the
/// model's `--max-tokens-limit`: its value is the limit the reply got.
pub const LIMIT_HEADER: &str = "x-ares-max-tokens-limit";

/// What the options of a model say about its requests.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Defaults {
    /// The sampler: a field that is set is the default of the request's field
    /// of that name. Only the fields that an option of a model sets are read;
    /// a bias, `ignore_eos` and the probabilities to report have no default.
    pub sampling: Sampling,
    /// The limit of a reply whose request names none (`--max-tokens`).
    pub max_tokens: Option<u32>,
    /// The most tokens of any reply (`--max-tokens-limit`).
    pub max_tokens_limit: Option<u32>,
}

/// Two options that cannot hold together.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Conflict {
    /// The two, by the names [`crate::options::lookup`] gives.
    pub flags: [&'static str; 2],
    pub reason: String,
}

impl std::fmt::Display for Conflict {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.reason)
    }
}

/// A field of the sampler that an option of a model gives a default: the
/// option's row of [`OPTIONS`] holds it.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Setting {
    /// The field of a request it is the default of (`top_p`).
    pub field: &'static str,
    /// What the option takes, for the error of a value it does not take.
    pub expected: &'static str,
    /// The kind of its value (`number`, `count`, `version`, `seed`, `strings`, `text`,
    /// `order`): the module that reads it.
    pub kind: &'static str,
    /// Reads the value of the option into the field; `false` for a text that
    /// is not a value of its kind.
    pub read: fn(&mut Sampling, &str) -> bool,
    /// The field as a request writes it, if it is set.
    pub show: fn(&Sampling) -> Option<ares_api::Json>,
    /// Gives the first the field of the second where it has none.
    pub fill: fn(&mut Sampling, &Sampling),
}

/// `value` as the decimal number that was written for it: `0.95` as an `f32`
/// is 0.949999988 as an `f64`, and a listing should say 0.95.
pub(crate) fn decimal(value: f32) -> f64 {
    value.to_string().parse().unwrap_or(f64::from(value))
}

/// A number with a fraction.
pub(crate) mod number {
    pub fn read(text: &str) -> Option<f32> {
        text.trim().parse().ok()
    }

    pub fn show(value: f32) -> ares_api::Json {
        super::decimal(value).into()
    }
}

/// A number of tokens.
pub(crate) mod count {
    pub fn read(text: &str) -> Option<u32> {
        text.trim().parse().ok()
    }

    pub fn show(value: u32) -> ares_api::Json {
        value.into()
    }
}

/// One of a few numbered versions.
pub(crate) mod version {
    pub fn read(text: &str) -> Option<u8> {
        text.trim().parse().ok()
    }

    pub fn show(value: u8) -> ares_api::Json {
        value.into()
    }
}

/// A seed.
pub(crate) mod seed {
    pub fn read(text: &str) -> Option<u64> {
        text.trim().parse().ok()
    }

    pub fn show(value: u64) -> ares_api::Json {
        value.into()
    }
}

/// Strings, written as a JSON array: they may hold anything, a line break
/// and a comma included.
pub(crate) mod strings {
    pub fn read(text: &str) -> Option<Vec<String>> {
        serde_json::from_str(text).ok()
    }

    pub fn show(value: Vec<String>) -> ares_api::Json {
        value.into()
    }
}

/// A text, as it is written.
pub(crate) mod text {
    pub fn read(text: &str) -> Option<String> {
        Some(text.to_owned())
    }

    pub fn show(value: String) -> ares_api::Json {
        value.into()
    }
}

/// The samplers in the order they apply in, by their names.
pub(crate) mod order {
    use ares_api::SamplerKind;

    pub fn read(text: &str) -> Option<Vec<SamplerKind>> {
        let kinds = text
            .split(',')
            .map(|name| SamplerKind::from_name(name.trim()))
            .collect::<Option<Vec<_>>>()?;
        // The engine's rule, which requests are held to as well.
        let valid = SamplerKind::order_problem(&kinds).is_none();
        valid.then_some(kinds)
    }

    pub fn show(value: Vec<SamplerKind>) -> ares_api::Json {
        value.iter().map(|kind| kind.name()).collect::<Vec<_>>().into()
    }
}

/// The row of [`OPTIONS`] of an option that gives the field `$field` of a
/// request its default: its value is read and shown by the module `$kind` of
/// this one, `$value` and `$help` are its help, `$expected` the error of a
/// value it does not take. The ranges are those a request is held to
/// ([`Sampling::validate`]).
macro_rules! field {
    ($flag:literal, $field:ident, $kind:ident, $value:literal, $expected:literal, $help:expr) => {
        $crate::options::Opt::field(
            $flag,
            $value,
            $help,
            $crate::defaults::Setting {
                field: stringify!($field),
                expected: $expected,
                kind: stringify!($kind),
                read: |sampling, text| match $crate::defaults::$kind::read(text) {
                    Some(value) => {
                        sampling.$field = Some(value);
                        true
                    }
                    None => false,
                },
                show: |sampling| sampling.$field.clone().map($crate::defaults::$kind::show),
                fill: |request, default| {
                    if request.$field.is_none() {
                        request.$field.clone_from(&default.$field);
                    }
                },
            },
        )
    };
}
pub(crate) use field;

/// Every field of the sampler with a default, by its option, in the order
/// the help and a listing have them.
pub(crate) fn settings() -> impl Iterator<Item = (&'static str, &'static Setting)> {
    OPTIONS.iter().filter_map(|opt| opt.setting.as_ref().map(|setting| (opt.flag, setting)))
}

pub(crate) const LOOP_TOKENS: &str = "--reasoning-loop-tokens";
pub(crate) const LOOP_PERIOD: &str = "--reasoning-loop-period";
pub(crate) const MAX_TOKENS: &str = "--max-tokens";
pub(crate) const MAX_TOKENS_LIMIT: &str = "--max-tokens-limit";

/// The prefix of the sampling keys a model file carries (`general.sampling.*`).
const FILE_PREFIX: &str = "general.sampling.";

/// What a model file's sampling keys say, and the keys that were not taken.
#[derive(Debug, Clone, Default)]
pub(crate) struct FileSampling {
    /// The fields of a request the file names.
    pub sampling: Sampling,
    /// One warning for each key of the file that was not taken, written to
    /// the log once.
    pub notices: Vec<String>,
}

/// Reads the sampling keys a model file names under `general.sampling.*` into
/// the fields a request has. A value outside the range of its option is left
/// out with a warning that names the key and the value; a key that is not
/// taken is named once in the notices. Call it on the main model's file alone.
pub(crate) fn from_file(gguf: &Gguf) -> FileSampling {
    let mut sampling = Sampling::default();
    let mut notices = Vec::new();
    for (key, value) in gguf.metadata() {
        let Some(name) = key.strip_prefix(FILE_PREFIX) else { continue };
        match name {
            // llama.cpp's names and meanings (`llama-arch.cpp`, `common.cpp`).
            "temp" => {
                take_float(key, value, &mut sampling, &mut notices, |s, v| s.temperature = Some(v))
            }
            "top_k" => {
                take_count(key, value, &mut sampling, &mut notices, |s, v| s.top_k = Some(v))
            }
            "top_p" => {
                take_float(key, value, &mut sampling, &mut notices, |s, v| s.top_p = Some(v))
            }
            "min_p" => {
                take_float(key, value, &mut sampling, &mut notices, |s, v| s.min_p = Some(v))
            }
            "xtc_probability" => take_float(key, value, &mut sampling, &mut notices, |s, v| {
                s.xtc_probability = Some(v)
            }),
            "xtc_threshold" => take_float(key, value, &mut sampling, &mut notices, |s, v| {
                s.xtc_threshold = Some(v)
            }),
            "penalty_last_n" => take_count(key, value, &mut sampling, &mut notices, |s, v| {
                s.repeat_last_n = Some(v)
            }),
            "penalty_repeat" => take_float(key, value, &mut sampling, &mut notices, |s, v| {
                s.repeat_penalty = Some(v)
            }),
            "mirostat" => {
                take_version(key, value, &mut sampling, &mut notices, |s, v| s.mirostat = Some(v))
            }
            "mirostat_tau" => {
                take_float(key, value, &mut sampling, &mut notices, |s, v| s.mirostat_tau = Some(v))
            }
            "mirostat_eta" => {
                take_float(key, value, &mut sampling, &mut notices, |s, v| s.mirostat_eta = Some(v))
            }
            "sequence" => take_sequence(key, value, &mut notices, &mut sampling),
            _ => warn_not_taken(&mut notices, key, value, "Ares has no option for it"),
        }
    }
    FileSampling { sampling, notices }
}

/// A warning about a sampling key of a model file that is not taken, naming
/// the key and the value.
fn warn_not_taken(notices: &mut Vec<String>, key: &str, value: Value<'_>, why: impl AsRef<str>) {
    notices.push(format!(
        "the model file's sampling key '{key}' is not taken: {} (value {value})",
        why.as_ref()
    ));
}

/// Reads a floating-point key of a model file into the field `set` sets, when
/// it is within the range of the option of that field.
fn take_float(
    key: &str,
    value: Value<'_>,
    out: &mut Sampling,
    notices: &mut Vec<String>,
    set: fn(&mut Sampling, f32),
) {
    let Some(number) = value.as_f64() else {
        warn_not_taken(notices, key, value, "it is not a number");
        return;
    };
    let number = number as f32;
    let mut one = Sampling::default();
    set(&mut one, number);
    if let Err(error) = one.validate() {
        warn_not_taken(notices, key, value, error.to_string());
        return;
    }
    set(out, number);
}

/// Reads a whole-number key of a model file into the field `set` sets, when
/// it is within the range of the option of that field.
fn take_count(
    key: &str,
    value: Value<'_>,
    out: &mut Sampling,
    notices: &mut Vec<String>,
    set: fn(&mut Sampling, u32),
) {
    let Some(number) = value.as_u64().and_then(|n| u32::try_from(n).ok()) else {
        warn_not_taken(notices, key, value, "it is not a whole number");
        return;
    };
    let mut one = Sampling::default();
    set(&mut one, number);
    if let Err(error) = one.validate() {
        warn_not_taken(notices, key, value, error.to_string());
        return;
    }
    set(out, number);
}

/// Reads `mirostat`, a numbered version, into its field when within range.
fn take_version(
    key: &str,
    value: Value<'_>,
    out: &mut Sampling,
    notices: &mut Vec<String>,
    set: fn(&mut Sampling, u8),
) {
    let Some(number) = value.as_u64().and_then(|n| u8::try_from(n).ok()) else {
        warn_not_taken(notices, key, value, "it is not 0, 1 or 2");
        return;
    };
    let mut one = Sampling::default();
    set(&mut one, number);
    if let Err(error) = one.validate() {
        warn_not_taken(notices, key, value, error.to_string());
        return;
    }
    set(out, number);
}

/// Reads `sequence`, llama.cpp's samplers in order separated by `;`, into the
/// order Ares runs.
fn take_sequence(key: &str, value: Value<'_>, notices: &mut Vec<String>, out: &mut Sampling) {
    let Some(text) = value.as_str() else {
        warn_not_taken(notices, key, value, "it is not a string");
        return;
    };
    let kinds: Option<Vec<SamplerKind>> =
        text.split(';').map(|name| SamplerKind::from_name(name.trim())).collect();
    let Some(kinds) = kinds else {
        warn_not_taken(notices, key, value, "a sampler's name is not one Ares runs");
        return;
    };
    if let Some(problem) = SamplerKind::order_problem(&kinds) {
        warn_not_taken(notices, key, value, problem);
        return;
    }
    out.samplers = Some(kinds);
}

/// The fields of `sampling` that have a default, written as a request writes
/// them, each with a leading space.
fn shown(sampling: &Sampling) -> String {
    settings()
        .filter_map(|(_, setting)| {
            (setting.show)(sampling)
                .map(|value| format!(" {}={}", setting.field, crate::routes::json_text(&value)))
        })
        .collect()
}

/// What a model file's sampling defaults say, in one line for the log of a load.
pub(crate) fn file_line(file: &Sampling) -> String {
    let fields = shown(file);
    if fields.is_empty() {
        "the model file names no sampling defaults".to_owned()
    } else {
        format!("the model file's sampling defaults:{fields}")
    }
}

/// Sets the option `flag` (one of a row of [`OPTIONS`] with a [`Setting`],
/// or the two of the length of a reply) to `value`.
pub(crate) fn set(defaults: &mut Defaults, flag: &'static str, value: &str) -> Result<(), Invalid> {
    let invalid = |expected| Invalid { flag, value: value.to_owned(), expected };
    if flag == MAX_TOKENS || flag == MAX_TOKENS_LIMIT {
        let expected = "a number of tokens, at least 1";
        let tokens = value.trim().parse::<u32>().ok().filter(|tokens| *tokens >= 1);
        let tokens = Some(tokens.ok_or_else(|| invalid(expected))?);
        if flag == MAX_TOKENS {
            defaults.max_tokens = tokens;
        } else {
            defaults.max_tokens_limit = tokens;
        }
        return Ok(());
    }
    let (_, setting) = settings()
        .find(|(known, _)| *known == flag)
        .unwrap_or_else(|| unreachable!("'{flag}' is not an option of the defaults"));
    // Read alone first: the range of a value is the one a request is held to.
    let mut alone = Sampling::default();
    if !(setting.read)(&mut alone, value) || alone.validate().is_err() {
        return Err(invalid(setting.expected));
    }
    (setting.read)(&mut defaults.sampling, value);
    Ok(())
}

impl Defaults {
    /// Whether the options hold together.
    pub fn check(&self) -> Result<(), Conflict> {
        if let (Some(default), Some(limit)) = (self.max_tokens, self.max_tokens_limit)
            && default > limit
        {
            return Err(Conflict {
                flags: [MAX_TOKENS, MAX_TOKENS_LIMIT],
                reason: format!(
                    "max-tokens = {default} is more than max-tokens-limit = {limit}: the length \
                     of a reply whose request names none cannot be above the most a request gets"
                ),
            });
        }
        // The two thresholds of the guard against a loop are each judged on
        // their own when they are read; here, together, with the built-in
        // value for the one that is not given.
        self.sampling.loop_limits().map(|_| ()).map_err(|error| Conflict {
            flags: [LOOP_TOKENS, LOOP_PERIOD],
            reason: format!(
                "reasoning-loop-tokens and reasoning-loop-period do not hold together: {}",
                error.to_string().replace('_', "-")
            ),
        })
    }

    /// The limit of a reply whose request asked for `asked` tokens at most
    /// (`None`: it named no limit), and whether that is less than it asked for.
    pub fn length(&self, asked: Option<u32>) -> (Option<u32>, bool) {
        match (asked, self.max_tokens_limit) {
            (Some(asked), Some(limit)) if asked > limit => (Some(limit), true),
            (Some(asked), _) => (Some(asked), false),
            (None, limit) => (self.max_tokens.or(limit), false),
        }
    }

    /// Takes from `file` every sampling field the options left unset: a key of
    /// the model's file holds where no option or preset key names its field.
    pub(crate) fn under_file(&mut self, file: &Sampling) {
        for (_, setting) in settings() {
            (setting.fill)(&mut self.sampling, file);
        }
    }

    /// Gives a request what it leaves out: the sampler's fields, and the
    /// limit of its reply, which is also held to the most a request gets.
    pub(crate) fn apply(&self, parsed: &mut Parsed) {
        let request = &mut parsed.request;
        for (_, setting) in settings() {
            (setting.fill)(&mut request.sampling, &self.sampling);
        }
        // A request that asks for a seed of its own draw (`seed: -1`) said
        // something, and the model's seed is for those that say nothing.
        if parsed.fresh_seed {
            request.sampling.seed = None;
        }
        let (limit, lowered) = self.length(request.max_tokens);
        request.max_tokens = limit;
        parsed.lowered = if lowered { limit } else { None };
    }

    /// What a field means that a request leaves out, under the names of the
    /// fields and written as a request writes them: the sampler's fields that
    /// have a default, and `max_tokens`, the limit of a reply whose request
    /// names none. A field that is not there is the engine's own.
    pub fn fields(&self) -> ares_api::Json {
        let mut fields = ares_api::Json::Object(Vec::new());
        for (_, setting) in settings() {
            if let Some(value) = (setting.show)(&self.sampling) {
                fields.insert(setting.field, value);
            }
        }
        if let (Some(limit), _) = self.length(None) {
            fields.insert("max_tokens", limit.into());
        }
        fields
    }
}

impl std::fmt::Display for Defaults {
    /// One line for the log of a start.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut fields = shown(&self.sampling);
        if let Some(limit) = self.length(None).0 {
            fields.push_str(&format!(" max_tokens={limit}"));
        }
        if fields.is_empty() {
            f.write_str("a field a request leaves out is the engine's own")?;
        } else {
            write!(f, "a field a request leaves out:{fields}")?;
        }
        match self.max_tokens_limit {
            Some(limit) => write!(f, "; no reply is longer than {limit} tokens"),
            None => Ok(()),
        }
    }
}

#[cfg(test)]
mod tests;
