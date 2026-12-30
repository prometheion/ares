//! The numbers of a JSON schema, screened before the engine sees them.
//!
//! The engine (llguidance) holds every number of a schema as a double, negates
//! integer bounds without a check, and follows a `multipleOf` remainder by
//! remainder with no limit on the first step. A schema that asks for more than
//! that ends the server by a stack overflow, holds it for minutes, or makes the
//! model write another number than the schema names. Each is refused by name
//! here.

use ares_api::Json;

use crate::Error;

/// The most remainders the engine may have to follow for one schema: the sum of
/// its `multipleOf`, each without its decimal point. At the limit a compile
/// takes a few seconds and some hundred MB at worst, and both grow with it.
const MOST_REMAINDERS: u64 = 1 << 20;

/// The decimals of a `multipleOf` the engine still counts right, in 32 bits.
const MOST_DECIMALS: u32 = 8;

/// The integer next above the smallest of 64 bits that a double holds. The
/// engine negates a bound, which the smallest itself does not survive.
const LEAST_BOUND: i64 = i64::MIN + 1024;

/// Refuses the numbers of `schema` that the engine cannot hold, and moves a
/// lower bound past the 64-bit integers to the least one it can.
pub(crate) fn screen(schema: &mut Json, request: &mut Remainders) -> Result<(), Error> {
    let mut multiples = Multiples::default();
    visit(schema, &mut multiples)?;
    request.take(&multiples.all)?;
    multiples.check()
}

/// The `multipleOf` values of all schemas of one request: the engine compiles the schemas of its
/// tools into one grammar, and follows the remainders of each different value once.
#[derive(Default)]
pub(crate) struct Remainders {
    seen: std::collections::HashSet<(u64, u32)>,
    sum: u64,
    words: &'static str,
}

impl Remainders {
    pub(crate) fn new(words: &'static str) -> Self {
        Self { words, ..Default::default() }
    }

    fn take(&mut self, multiples: &[(u64, u32)]) -> Result<(), Error> {
        // One schema alone is told by `Multiples::check`.
        let others = !self.seen.is_empty();
        for multiple in multiples {
            if self.seen.insert(*multiple) {
                self.sum = self.sum.saturating_add(multiple.0);
            }
        }
        if others && self.sum > MOST_REMAINDERS {
            return Err(Error::Schema(format!(
                "the multipleOf of the {} add up to {} (without the decimal points): a grammar \
                 can follow at most {MOST_REMAINDERS}",
                self.words, self.sum
            )));
        }
        Ok(())
    }
}

/// Screens `schema` and every schema inside it. A member that is not known to
/// hold a schema is looked through as well, a constant or a default too: a
/// `$ref` may point anywhere.
fn visit(schema: &mut Json, multiples: &mut Multiples) -> Result<(), Error> {
    let members = match schema {
        Json::Object(members) => members,
        Json::Array(items) => return items.iter_mut().try_for_each(|item| visit(item, multiples)),
        _ => return Ok(()),
    };
    multiples.joined |= joins(members);
    for (key, value) in members {
        match key.as_str() {
            "const" | "enum" => {
                constant(value)?;
                visit(&mut value.clone(), multiples)?;
            }
            "minimum" | "exclusiveMinimum" => {
                if number(value).is_some_and(|bound| bound <= i64::MIN as f64) {
                    *value = Json::Int(LEAST_BOUND);
                }
            }
            "maximum" | "exclusiveMaximum" => {
                if number(value).is_some_and(|bound| bound <= i64::MIN as f64) {
                    return Err(Error::Schema(format!(
                        "the JSON schema has the {key} {}, below every 64-bit integer",
                        text(value)
                    )));
                }
            }
            "multipleOf" => multiples.add(value)?,
            // The keys of these are names, not keywords.
            "properties" | "patternProperties" | "$defs" | "definitions" | "dependentSchemas" => {
                match value {
                    Json::Object(schemas) => {
                        schemas.iter_mut().try_for_each(|(_, schema)| visit(schema, multiples))?;
                    }
                    other => visit(other, multiples)?,
                }
            }
            _ => visit(value, multiples)?,
        }
    }
    Ok(())
}

/// Refuses a number in a constant that the engine would round, if it is an
/// integer, or overflow on.
fn constant(value: &Json) -> Result<(), Error> {
    let exact = match value {
        Json::Int(n) => *n as f64 as i128 == i128::from(*n),
        Json::Uint(n) => *n as f64 as u128 == u128::from(*n),
        Json::Array(items) => return items.iter().try_for_each(constant),
        Json::Object(members) => return members.iter().try_for_each(|(_, value)| constant(value)),
        _ => true,
    };
    if exact && number(value).is_none_or(|n| n > i64::MIN as f64) {
        return Ok(());
    }
    Err(Error::Schema(format!(
        "the JSON schema has the constant {}, which a grammar cannot hold exactly (integers past \
         2^53 are rounded, and none goes below 64 bits); give it as a string",
        text(value)
    )))
}

/// Whether a value may have to fit several of the schemas in `members` at once,
/// so that the engine puts their numbers together.
fn joins(members: &[(String, Json)]) -> bool {
    let has = |names: &[&str]| members.iter().any(|(key, _)| names.contains(&key.as_str()));
    if has(&["allOf", "patternProperties"]) {
        return true;
    }
    let beside = |key: &str| {
        !matches!(
            key,
            "$ref" | "anyOf" | "oneOf" | "$defs" | "definitions" | "title" | "description"
        ) && !matches!(key, "default" | "examples" | "$schema" | "$id" | "$comment" | "x-guidance")
    };
    let alternatives = ["$ref", "anyOf", "oneOf"];
    let several = members.iter().filter(|(key, _)| alternatives.contains(&key.as_str())).count();
    several > 1 || (several == 1 && members.iter().any(|(key, _)| beside(key)))
}

/// The `multipleOf` of a schema.
#[derive(Default)]
struct Multiples {
    /// Each as a whole number and the decimals it is divided by.
    all: Vec<(u64, u32)>,
    /// Whether a value may have to be a multiple of several.
    joined: bool,
}

impl Multiples {
    /// Takes one, as the engine reads it. What is no number, or has more digits
    /// than the engine reads, is left for the engine to refuse.
    fn add(&mut self, value: &Json) -> Result<(), Error> {
        let Some(number) = number(value) else { return Ok(()) };
        let (mut whole, mut decimals) = (number.abs(), 0);
        while whole.fract() != 0.0 {
            whole *= 10.0;
            decimals += 1;
        }
        let mut whole = whole as u64;
        while decimals > 0 && whole.is_multiple_of(10) {
            whole /= 10;
            decimals -= 1;
        }
        if whole > MOST_REMAINDERS || (whole > 1 && decimals > MOST_DECIMALS) {
            return Err(Error::Schema(format!(
                "the JSON schema has the multipleOf {}: a grammar can follow at most \
                 {MOST_REMAINDERS} (without the decimal point) and {MOST_DECIMALS} decimals",
                text(value)
            )));
        }
        self.all.push((whole, decimals));
        Ok(())
    }

    /// Refuses them when they are too much together.
    fn check(mut self) -> Result<(), Error> {
        let sum: u64 = self.all.iter().map(|(whole, _)| whole).sum();
        if sum > MOST_REMAINDERS {
            return Err(Error::Schema(format!(
                "the multipleOf of the JSON schema add up to {sum} (without the decimal points): a \
                 grammar can follow at most {MOST_REMAINDERS}"
            )));
        }
        self.all.sort_unstable();
        self.all.dedup();
        if self.joined && self.all.len() > 1 && !self.meet() {
            return Err(Error::Schema(format!(
                "the JSON schema joins several multipleOf whose common multiple is more than a \
                 grammar can follow ({MOST_REMAINDERS}, without the decimal point)"
            )));
        }
        Ok(())
    }

    /// Whether the engine can work out the common multiple of all of them, in
    /// 32 bits and before it divides, and follow it.
    fn meet(&self) -> bool {
        let decimals = self.all.iter().map(|(_, decimals)| *decimals).max().unwrap_or(0);
        let mut common = 1_u64;
        for (whole, own) in &self.all {
            let Some(scaled) =
                10_u64.checked_pow(decimals - own).and_then(|s| s.checked_mul(*whole))
            else {
                return false;
            };
            if scaled == 0 {
                continue;
            }
            let Some(product) = common.checked_mul(scaled) else { return false };
            if product > u64::from(u32::MAX) {
                return false;
            }
            common = product / greatest_common_divisor(common, scaled);
            if common > MOST_REMAINDERS {
                return false;
            }
        }
        true
    }
}

fn greatest_common_divisor(a: u64, b: u64) -> u64 {
    if b == 0 { a } else { greatest_common_divisor(b, a % b) }
}

/// A number as the engine reads it.
fn number(value: &Json) -> Option<f64> {
    match value {
        Json::Int(n) => Some(*n as f64),
        Json::Uint(n) => Some(*n as f64),
        Json::Float(n) => Some(*n),
        _ => None,
    }
}

/// `value` as JSON.
fn text(value: &Json) -> String {
    serde_json::to_string(value).expect("a JSON value is JSON")
}
