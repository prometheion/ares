//! The operators, filters, tests, functions and methods of the dialect, each after llama.cpp's
//! (`common/jinja/value.cpp` and `common/jinja/runtime.cpp`), and after Python's where
//! llama.cpp only covers ASCII or a part of the arguments.
//!
//! Everything that makes or reads text and lists pays for it first ([`super::budget`]).

use std::borrow::Cow;
use std::cmp::Ordering;
use std::collections::HashSet;

use minijinja::value::{Kwargs, ValueKind};
use minijinja::{Environment, Error, ErrorKind, State, Value};

use super::list::{Nesting, joined, list, mapping};
use super::write::{JsonStyle, text_of, write_value};
use super::{budget, clock, text_without_breaks};

/// Adds everything to `env`. The names no template can write are the operators' and those that
/// [`super::translate`](mod@super::translate) puts in.
pub(super) fn register(env: &mut Environment<'static>) {
    env.set_formatter(|out, _, value| write_value(out, value));
    env.set_unknown_method_callback(|_, value, name, args| call_method(value, name, args));

    env.add_function("dict", dict);
    env.add_function("namespace", namespace);
    env.add_function("raise_exception", raise_exception);
    env.add_function("range", range);
    env.add_function("strftime now", strftime_now);

    env.add_filter("each", each);
    env.add_filter("pay", |_: &Value, steps: usize, bytes: usize| {
        budget::steps(steps).and_then(|()| budget::bytes(bytes))
    });
    env.add_filter("kept", kept);
    env.add_filter("~", concat);
    env.add_filter("+", add);
    env.add_filter("*", multiply);
    env.add_filter("/", |a: &Value, b: &Value| divide("/", a, b));
    env.add_filter("//", |a: &Value, b: &Value| divide("//", a, b));
    env.add_filter("%", |a: &Value, b: &Value| divide("%", a, b));
    env.add_filter("in", |needle: &Value, hay: &Value| contains(hay, needle));
    env.add_filter("==", equal);
    env.add_filter("<", |a: &Value, b: &Value| ordered(a, b).map(Ordering::is_lt));
    env.add_filter("<=", |a: &Value, b: &Value| ordered(a, b).map(Ordering::is_le));
    env.add_filter(">", |a: &Value, b: &Value| ordered(a, b).map(Ordering::is_gt));
    env.add_filter(">=", |a: &Value, b: &Value| ordered(a, b).map(Ordering::is_ge));
    env.add_filter("a<b<c", chained);
    env.add_filter("[,]", |items: &[Value]| written(items).and_then(list));
    env.add_filter("{:}", |parts: &[Value]| {
        mapping(
            parts.as_chunks().0.iter().map(|[key, value]| (key.clone(), value.clone())).collect(),
        )
    });
    env.add_filter("[.]", item);
    env.add_filter("[:]", slice);

    env.add_filter("abs", absolute);
    env.add_filter("capitalize", |value: &Value| capitalize(&text_of(value)?));
    env.add_filter("count", length);
    env.add_filter("d", default);
    env.add_filter("default", default);
    env.add_filter("dictsort", dictsort);
    env.add_filter("first", |value: &Value| end_of(value, true));
    env.add_filter("float", float);
    env.add_filter("from_json", from_json);
    env.add_filter("indent", indent);
    env.add_filter("int", int);
    env.add_filter("items", items);
    env.add_filter("join", join);
    env.add_filter("last", |value: &Value| end_of(value, false));
    env.add_filter("length", length);
    env.add_filter("list", to_list);
    env.add_filter("lower", |value: &Value| lower(&text_of(value)?));
    env.add_filter("map", map);
    env.add_filter("max", |value: &Value, kwargs: Kwargs| {
        extreme(value, kwargs, Ordering::Greater)
    });
    env.add_filter("min", |value: &Value, kwargs: Kwargs| extreme(value, kwargs, Ordering::Less));
    env.add_filter("reject", |state: &State, args: &[Value]| select(state, args, false, false));
    env.add_filter("rejectattr", |state: &State, args: &[Value]| select(state, args, true, false));
    env.add_filter("replace", replace);
    env.add_filter("reverse", reverse);
    env.add_filter("safe", string);
    env.add_filter("select", |state: &State, args: &[Value]| select(state, args, false, true));
    env.add_filter("selectattr", |state: &State, args: &[Value]| select(state, args, true, true));
    env.add_filter("sort", sort);
    env.add_filter("string", string);
    env.add_filter("sum", sum);
    env.add_filter("title", |value: &Value| title(&text_of(value)?));
    env.add_filter("tojson", tojson);
    env.add_filter("trim", |value: &Value, chars: Option<&str>| {
        strip(&text_of(value)?, true, true, chars)
    });
    env.add_filter("unique", unique);
    env.add_filter("upper", |value: &Value| upper(&text_of(value)?));

    let is_integer = |v: &Value| v.is_integer();
    let is_number = |v: &Value| v.kind() == ValueKind::Number;
    env.add_test("defined", |v: &Value| !v.is_undefined());
    env.add_test("undefined", |v: &Value| v.is_undefined());
    env.add_test("none", |v: &Value| v.is_none());
    env.add_test("string", |v: &Value| v.kind() == ValueKind::String);
    env.add_test("mapping", |v: &Value| v.kind() == ValueKind::Map);
    // llama.cpp calls undefined values and mappings iterable and sequences too.
    env.add_test("iterable", is_sequence_like);
    env.add_test("sequence", is_sequence_like);
    env.add_test("boolean", |v: &Value| v.kind() == ValueKind::Bool);
    env.add_test("true", |v: &Value| v.kind() == ValueKind::Bool && v.is_true());
    env.add_test("false", |v: &Value| v.kind() == ValueKind::Bool && !v.is_true());
    env.add_test("integer", is_integer);
    env.add_test("float", move |v: &Value| is_number(v) && !is_integer(v));
    env.add_test("number", is_number);
    env.add_test("odd", |v: &Value| Ok::<_, Error>(!divisible(v, 2)?));
    env.add_test("even", |v: &Value| divisible(v, 2));
    env.add_test("divisibleby", |v: &Value, by: i64| divisible(v, by));
    // Primitives are copied by value in MiniJinja; sameas compares them by kind and value.
    env.add_test("sameas", |a: &Value, b: &Value| {
        Ok::<_, Error>(a.kind() == b.kind() && equal(a, b)?)
    });
    env.add_test("eq", equal);
    env.add_test("equalto", equal);
    env.add_test("ne", |a: &Value, b: &Value| equal(a, b).map(|same| !same));
    env.add_test("in", |needle: &Value, hay: &Value| contains(hay, needle));
}

/// The error for something the dialect leaves out, found while the template runs.
pub(super) fn unsupported(what: impl std::fmt::Display) -> Error {
    invalid(format!("{what} is not supported"))
}

fn invalid(what: impl Into<Cow<'static, str>>) -> Error {
    Error::new(ErrorKind::InvalidOperation, what)
}

/// Checks a value that a namespace is to keep: none in which a namespace lies, which could be
/// this one. Such a value would hold itself and never be dropped.
fn kept(value: Value) -> Result<Value, Error> {
    if Nesting::of(&value)?.namespace {
        return Err(unsupported("a namespace inside a namespace"));
    }
    Ok(value)
}

// ---- Lists ----

/// The items of a list that the template writes out.
fn written(items: &[Value]) -> Result<Vec<Value>, Error> {
    budget::items(items.len())?;
    Ok(items.to_vec())
}

/// The items of a list, paid for; none for an undefined value or none. `what` names the
/// operation in the error for a value that is no list.
fn items_of(value: &Value, what: &str) -> Result<Vec<Value>, Error> {
    match value.kind() {
        ValueKind::Seq | ValueKind::Iterable => {
            budget::items(value.len().unwrap_or(0))?;
            Ok(value.try_iter()?.collect())
        }
        ValueKind::Undefined | ValueKind::None => Ok(Vec::new()),
        kind => Err(unsupported(format!("{what} on a {kind}"))),
    }
}

/// `for x in value`: the value, after paying for a pass of the loop with each of its items, which
/// takes `steps` and makes `bytes` that nothing in it pays for.
fn each(value: Value, steps: usize, bytes: usize) -> Result<Value, Error> {
    // A loop over a string goes by its characters, and knows how many there are.
    let value = match value.as_str() {
        Some(text) => list(characters(text)?)?,
        None => value,
    };
    let count = value.len().unwrap_or(0);
    budget::steps(count.saturating_mul(steps))?;
    budget::bytes(count.saturating_mul(bytes))?;
    Ok(value)
}

/// `|list`.
fn to_list(value: &Value) -> Result<Value, Error> {
    list(match value.kind() {
        ValueKind::String => characters(value.as_str().unwrap_or_default())?,
        ValueKind::Map => {
            budget::items(value.len().unwrap_or(0))?;
            value.try_iter()?.collect()
        }
        _ => items_of(value, "the filter list")?,
    })
}

fn characters(text: &str) -> Result<Vec<Value>, Error> {
    budget::items(text.len())?;
    Ok(text.chars().map(|c| Value::from(c.to_string())).collect())
}

/// `|first` and `|last`.
fn end_of(value: &Value, first: bool) -> Result<Value, Error> {
    match value.kind() {
        ValueKind::String => {
            let mut chars = value.as_str().unwrap_or_default().chars();
            let end = if first { chars.next() } else { chars.next_back() };
            Ok(end.map_or(Value::UNDEFINED, |c| Value::from(c.to_string())))
        }
        ValueKind::Seq | ValueKind::Iterable => match value.len() {
            None | Some(0) => Ok(Value::UNDEFINED),
            Some(count) => value.get_item_by_index(if first { 0 } else { count - 1 }),
        },
        ValueKind::Undefined => Ok(Value::UNDEFINED),
        kind => Err(unsupported(format!(
            "the filter {} on a {kind}",
            if first { "first" } else { "last" }
        ))),
    }
}

fn reverse(value: &Value) -> Result<Value, Error> {
    let mut items = items_of(value, "the filter reverse")?;
    items.reverse();
    list(items)
}

/// `value[start:stop:step]` as Python slices: a list of a list, and of a string its characters.
fn slice(value: &Value, start: &Value, stop: &Value, step: &Value) -> Result<Value, Error> {
    let bound = |bound: &Value| match bound.as_i64() {
        _ if bound.is_none() => Ok(None),
        Some(bound) => Ok(Some(bound)),
        None => Err(invalid("the bounds of a slice are whole numbers")),
    };
    let (start, stop) = (bound(start)?, bound(stop)?);
    let step = bound(step)?.unwrap_or(1);
    if step == 0 {
        return Err(invalid("cannot slice by step size of 0"));
    }
    match value.kind() {
        ValueKind::String => {
            let text = value.as_str().unwrap_or_default();
            budget::bytes(text.len())?;
            // The usual slices of a long text cut it at two places.
            if step == 1 {
                let count = if text.is_ascii() { text.len() } else { text.chars().count() };
                let (from, to) = (place(start, 0, count), place(stop, count, count));
                let at = |place: usize| {
                    if count == text.len() {
                        return place;
                    }
                    text.char_indices().nth(place).map_or(text.len(), |(at, _)| at)
                };
                return Ok(Value::from(if from < to { &text[at(from)..at(to)] } else { "" }));
            }
            let chars: Vec<char> = text.chars().collect();
            Ok(Value::from(sliced(&chars, start, stop, step).into_iter().collect::<String>()))
        }
        ValueKind::Seq | ValueKind::Iterable => {
            list(sliced(&items_of(value, "[:]")?, start, stop, step))
        }
        ValueKind::Undefined => list(Vec::new()),
        kind => Err(unsupported(format!("[:] on a {kind}"))),
    }
}

/// A bound of a slice as a place between the items of `count`: one below zero counts from the
/// end, one outside is the nearest end.
fn place(bound: Option<i64>, none: usize, count: usize) -> usize {
    match bound {
        None => none,
        Some(bound) if bound >= 0 => usize::try_from(bound).unwrap_or(usize::MAX).min(count),
        Some(bound) => {
            count.saturating_sub(usize::try_from(bound.unsigned_abs()).unwrap_or(usize::MAX))
        }
    }
}

fn sliced<T: Clone>(items: &[T], start: Option<i64>, stop: Option<i64>, step: i64) -> Vec<T> {
    let count = items.len();
    let stride = usize::try_from(step.unsigned_abs()).unwrap_or(usize::MAX);
    if step > 0 {
        let (from, to) = (place(start, 0, count), place(stop, count, count));
        return items.get(from..to).unwrap_or_default().iter().step_by(stride).cloned().collect();
    }
    // Backwards, a bound names the item right of the place: the items from `to` to `from`, both
    // places one behind the item they name.
    let behind = |bound: Option<i64>, none| match bound {
        Some(bound) if bound < 0 && bound.unsigned_abs() > count as u64 => 0,
        Some(bound) => (place(Some(bound), 0, count) + 1).min(count),
        None => none,
    };
    let (from, to) = (behind(start, count), behind(stop, 0));
    items.get(to..from).unwrap_or_default().iter().rev().step_by(stride).cloned().collect()
}

/// `range(stop)`, `range(start, stop)`, `range(start, stop, step)`: a list.
fn range(first: i64, second: Option<i64>, step: Option<i64>) -> Result<Value, Error> {
    let (start, stop) = second.map_or((0, first), |stop| (first, stop));
    let step = step.unwrap_or(1);
    let (low, high) = match step {
        0 => return Err(invalid("range() step argument must not be zero")),
        1.. => (start, stop),
        _ => (stop, start),
    };
    let span = if low < high { high.abs_diff(low) } else { 0 };
    let count = usize::try_from(span.div_ceil(step.unsigned_abs())).unwrap_or(usize::MAX);
    budget::items(count)?;
    // Each number lies between the bounds, though its distance from the start may not fit.
    let number = |i: usize| start.wrapping_add(step.wrapping_mul(i as i64));
    list((0..count).map(|i| Value::from(number(i))).collect())
}

/// `value[key]`: an item of a list, a character of a text or the value of a key. What is not
/// there is undefined, also in something undefined.
fn item(value: &Value, key: &Value) -> Result<Value, Error> {
    match value.kind() {
        ValueKind::Undefined => return Ok(Value::UNDEFINED),
        // The place of a character is found by counting those before it.
        ValueKind::String => budget::read(value.as_str().map_or(0, str::len))?,
        ValueKind::Map if !budget::key(key)? => return Ok(Value::UNDEFINED),
        _ => {}
    }
    value.get_item(key)
}

/// `item[name]`, where a text can lead through several (`function.name`) and digits count in a
/// list.
fn attribute(item: &Value, name: &Value) -> Result<Value, Error> {
    let Some(path) = name.as_str() else { return self::item(item, name) };
    budget::read(path.len())?;
    let mut found = item.clone();
    for part in path.split('.') {
        found = match (found.kind(), part.parse::<usize>()) {
            (ValueKind::Undefined, _) => return Ok(Value::UNDEFINED),
            (ValueKind::Seq | ValueKind::Iterable, Ok(index)) => found.get_item_by_index(index)?,
            _ => found.get_attr(part)?,
        };
    }
    Ok(found)
}

/// `|map('filter', ...)` and `|map(attribute='name', default=...)`.
fn map(state: &State, value: &Value, args: &[Value]) -> Result<Value, Error> {
    let items = items_of(value, "the filter map")?;
    let Some((first, rest)) = args.split_first() else {
        return Err(unsupported("the filter map without arguments"));
    };
    if let Some(filter) = first.as_str() {
        budget::steps(items.len() * 4)?;
        let mut args = vec![Value::UNDEFINED];
        args.extend_from_slice(rest);
        let made: Result<_, Error> = items
            .into_iter()
            .map(|item| {
                args[0] = item;
                state.apply_filter(filter, &args)
            })
            .collect();
        return list(made?);
    }
    let kwargs = Kwargs::try_from(first.clone())?;
    let name: Value = kwargs.get("attribute")?;
    let default = if kwargs.has("default") { kwargs.get("default")? } else { Value::UNDEFINED };
    kwargs.assert_all_used()?;
    let found: Result<_, Error> = items
        .iter()
        .map(|item| {
            let found = attribute(item, &name)?;
            Ok(if found.is_undefined() { default.clone() } else { found })
        })
        .collect();
    list(found?)
}

/// `|select` and `|reject` (`by_attribute` false: `args` is the list and a test with its
/// arguments), `|selectattr` and `|rejectattr` (the attribute comes before the test): the items
/// for which the test, or without one the truth of the value, is `keep`.
fn select(state: &State, args: &[Value], by_attribute: bool, keep: bool) -> Result<Value, Error> {
    let (value, mut rest) = args.split_first().ok_or(ErrorKind::MissingArgument)?;
    let mut name = None;
    if by_attribute {
        let (first, others) = rest.split_first().ok_or(ErrorKind::MissingArgument)?;
        (name, rest) = (Some(first), others);
    }
    let mut kept = items_of(value, "a filter that selects")?;
    budget::steps(kept.len() * 4)?;
    let mut test_args = vec![Value::UNDEFINED];
    test_args.extend(rest.iter().skip(1).cloned());
    let test = rest.first().map(|test| test.as_str().unwrap_or_default());
    let mut failed = None;
    kept.retain(|item| {
        let mut verdict = || {
            let value = match name {
                Some(name) => attribute(item, name)?,
                None => item.clone(),
            };
            match test {
                Some(test) => {
                    test_args[0] = value;
                    state.perform_test(test, &test_args)
                }
                None => Ok(value.is_true()),
            }
        };
        if failed.is_some() {
            return false;
        }
        match verdict() {
            Ok(verdict) => verdict == keep,
            Err(error) => {
                failed = Some(error);
                false
            }
        }
    });
    failed.map_or_else(|| list(kept), Err)
}

/// The order of two keys: numbers by their value and strings by their bytes, as llama.cpp
/// compares them. `None` for keys of other kinds, or of two.
fn order(a: &Value, b: &Value) -> Option<Ordering> {
    match (a.kind(), b.kind()) {
        (ValueKind::Number, ValueKind::Number) | (ValueKind::String, ValueKind::String) => {
            Some(a.partial_cmp(b).unwrap_or(Ordering::Equal))
        }
        _ => None,
    }
}

/// Sorts the items by their keys. Items with equal keys keep their order (llama.cpp's order of
/// such items is not defined).
fn sorted(keyed: Vec<(Value, Value)>, reverse: bool, what: &str) -> Result<Value, Error> {
    let mut keyed = keyed;
    let first = keyed.first().map_or(ValueKind::Undefined, |(key, _)| key.kind());
    for (key, _) in &keyed {
        if key.kind() != first || !matches!(first, ValueKind::Number | ValueKind::String) {
            return Err(unsupported(format!(
                "the filter {what} on items whose keys are not all numbers or all strings ({})",
                key.kind()
            )));
        }
    }
    budget::sort(keyed.iter().map(|(key, _)| key))?;
    keyed.sort_by(|(a, _), (b, _)| {
        let order = order(a, b).unwrap_or(Ordering::Equal);
        if reverse { order.reverse() } else { order }
    });
    list(keyed.into_iter().map(|(_, item)| item).collect())
}

/// `|sort`, `|sort(reverse=true)`, `|sort(attribute='name')`.
fn sort(value: &Value, reverse: Option<&Value>, kwargs: Kwargs) -> Result<Value, Error> {
    let reverse = match reverse {
        Some(reverse) => reverse.is_true(),
        None => kwargs.get::<Option<Value>>("reverse")?.is_some_and(|r| r.is_true()),
    };
    let name: Option<Value> = kwargs.get("attribute")?;
    let _case_sensitive: Option<Value> = kwargs.get("case_sensitive")?;
    kwargs.assert_all_used()?;
    let keyed: Result<Vec<_>, Error> = items_of(value, "the filter sort")?
        .into_iter()
        .map(|item| {
            let key = match &name {
                Some(name) => attribute(&item, name)?,
                None => item.clone(),
            };
            Ok((key, item))
        })
        .collect();
    sorted(keyed?, reverse, "sort")
}

/// `|dictsort`, `|dictsort(by='value')`, `|dictsort(reverse=true)`: pairs of key and value.
fn dictsort(value: &Value, kwargs: Kwargs) -> Result<Value, Error> {
    let by: Option<String> = kwargs.get("by")?;
    let reverse: Option<Value> = kwargs.get("reverse")?;
    let _case_sensitive: Option<Value> = kwargs.get("case_sensitive")?;
    kwargs.assert_all_used()?;
    let by_value = by.as_deref() == Some("value");
    let keyed: Result<Vec<_>, Error> = pairs(value)?
        .into_iter()
        .map(|pair| Ok((pair.get_item_by_index(usize::from(by_value))?, pair)))
        .collect();
    sorted(keyed?, reverse.is_some_and(|r| r.is_true()), "dictsort")
}

/// `|min` and `|max`, with `attribute`: the first of the items no other is smaller or greater
/// than, `wanted` says which.
fn extreme(value: &Value, kwargs: Kwargs, wanted: Ordering) -> Result<Value, Error> {
    let name: Option<Value> = kwargs.get("attribute")?;
    let _case_sensitive: Option<Value> = kwargs.get("case_sensitive")?;
    kwargs.assert_all_used()?;
    let mut best: Option<(Value, Value)> = None;
    for item in items_of(value, "the filter min or max")? {
        let key = match &name {
            Some(name) => attribute(&item, name)?,
            None => item.clone(),
        };
        if let Some((than, _)) = &best {
            comparison(&key, than)?;
        }
        let better = match &best {
            None => true,
            Some((than, _)) => {
                order(&key, than).ok_or_else(|| {
                    unsupported(
                        "the filter min or max on items that are not all numbers or strings",
                    )
                })? == wanted
            }
        };
        if better {
            best = Some((key, item));
        }
    }
    Ok(best.map_or(Value::UNDEFINED, |(_, item)| item))
}

/// `|sum`, with `attribute` and `start`.
fn sum(value: &Value, kwargs: Kwargs) -> Result<Value, Error> {
    let name: Option<Value> = kwargs.get("attribute")?;
    let start: Option<Value> = kwargs.get("start")?;
    kwargs.assert_all_used()?;
    let mut total = start.unwrap_or(Value::from(0));
    for item in items_of(value, "the filter sum")? {
        let item = match &name {
            Some(name) => attribute(&item, name)?,
            None => item,
        };
        if item.kind() != ValueKind::Number {
            return Err(unsupported(format!("the filter sum on items of {}", item.kind())));
        }
        total = add(&[total, item])?;
    }
    Ok(total)
}

/// `|unique(case_sensitive=false)`: the items of a list without repeats, keeping the first of
/// each, comparing strings by case when `case_sensitive` is false. Values of different types
/// stay apart, as Python keeps `1`, `'1'` and `true`.
fn unique(value: &Value, kwargs: Kwargs) -> Result<Value, Error> {
    #[derive(PartialEq, Eq, Hash)]
    enum Key {
        None,
        Bool(bool),
        Number(String),
        String(String),
    }
    let case_sensitive =
        kwargs.get::<Option<Value>>("case_sensitive")?.is_some_and(|v| v.is_true());
    let name: Option<Value> = kwargs.get("attribute")?;
    kwargs.assert_all_used()?;
    let key = |item: &Value| -> Result<Key, Error> {
        let item = match &name {
            Some(name) => attribute(item, name)?,
            None => item.clone(),
        };
        match item.kind() {
            ValueKind::String => {
                let s = item.as_str().unwrap_or_default();
                budget::bytes(s.len())?;
                Ok(Key::String(if case_sensitive { s.to_owned() } else { s.to_lowercase() }))
            }
            ValueKind::Number => Ok(Key::Number(item.to_string())),
            ValueKind::Bool => Ok(Key::Bool(item.is_true())),
            ValueKind::None => Ok(Key::None),
            kind => Err(unsupported(format!("the filter unique on items of {kind}"))),
        }
    };
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    for item in items_of(value, "the filter unique")? {
        if seen.insert(key(&item)?) {
            out.push(item);
        }
    }
    list(out)
}

/// `|join(separator='', attribute=...)`.
fn join(value: &Value, separator: Option<&Value>, kwargs: Kwargs) -> Result<String, Error> {
    let named: Option<Value> = kwargs.get("d")?;
    let name: Option<Value> = kwargs.get("attribute")?;
    kwargs.assert_all_used()?;
    let separator = match separator.or(named.as_ref()) {
        None => "",
        Some(separator) => separator
            .as_str()
            .ok_or_else(|| unsupported("join with a separator that is no string"))?,
    };
    let mut out = String::new();
    for (i, item) in items_of(value, "the filter join")?.iter().enumerate() {
        let item = match &name {
            Some(name) => attribute(item, name)?,
            None => item.clone(),
        };
        let text = text_of(&item)?;
        budget::bytes(separator.len() + text.len())?;
        if i > 0 {
            out.push_str(separator);
        }
        out.push_str(&text);
    }
    Ok(out)
}

// ---- Mappings ----

/// The pairs of key and value of a mapping, each a list; none for an undefined value or none.
fn pairs(value: &Value) -> Result<Vec<Value>, Error> {
    match value.kind() {
        ValueKind::Undefined | ValueKind::None => Ok(Vec::new()),
        ValueKind::Map => {
            let entries = entries(value)?;
            entries.into_iter().map(|(key, item)| list(vec![key, item])).collect()
        }
        kind => Err(unsupported(format!("the filter items on a {kind}"))),
    }
}

fn items(value: &Value) -> Result<Value, Error> {
    list(pairs(value)?)
}

/// The keys and values of a mapping, paid for.
fn entries(value: &Value) -> Result<Vec<(Value, Value)>, Error> {
    budget::items(value.len().unwrap_or(0).saturating_mul(2))?;
    let entries = value.as_object().and_then(|object| object.try_iter_pairs());
    Ok(entries.into_iter().flatten().collect())
}

/// `dict(a=1)`, `dict(pairs)`, `dict(mapping, a=1)`.
fn dict(first: Option<&Value>, kwargs: Kwargs) -> Result<Value, Error> {
    let mut all = Vec::new();
    match first {
        None => {}
        Some(first) if first.kind() == ValueKind::Map => all = entries(first)?,
        Some(first) => {
            for pair in items_of(first, "dict()")? {
                if pair.len() != Some(2) || pair.kind() != ValueKind::Seq {
                    return Err(unsupported("dict() of a list whose items are not pairs"));
                }
                all.push((pair.get_item_by_index(0)?, pair.get_item_by_index(1)?));
            }
        }
    }
    for name in kwargs.args() {
        all.push((Value::from(name), kwargs.peek(name)?));
    }
    mapping(all)
}

/// `namespace(...)`, whose values must be such that it can keep them.
fn namespace(values: Option<Value>) -> Result<Value, Error> {
    if let Some(values) = &values
        && values.kind() == ValueKind::Map
    {
        for (_, value) in entries(values)? {
            kept(value)?;
        }
        budget::mapping(values.len().unwrap_or(0))?;
    }
    minijinja::functions::namespace(values)
}

/// `strftime_now(format)`: the date and the time, in UTC.
fn strftime_now(format: &str) -> Result<String, Error> {
    if let Some(conversion) = clock::unknown(format) {
        return Err(unsupported(format!("'{conversion}' in the format of 'strftime_now'")));
    }
    // The longest text for a conversion of two bytes is that of `%F`.
    budget::bytes(format.len().saturating_mul(5))?;
    Ok(clock::write(format, clock::now()))
}

fn raise_exception(message: &Value) -> Result<Value, Error> {
    match message.as_str() {
        Some(message) => Err(invalid(format!("Jinja Exception: {message}"))),
        None => Err(unsupported("raise_exception with something other than a string")),
    }
}

// ---- Numbers and operators ----

/// Two numbers as the operators take them: whole if both are.
enum Pair {
    Int(i128, i128),
    Float(f64, f64),
}

/// `a` and `b` as numbers, booleans included; `None` if one of them is something else.
fn numbers(a: &Value, b: &Value) -> Option<Pair> {
    let whole = |v: &Value| v.kind() == ValueKind::Bool || v.is_integer();
    let is_number = |v: &Value| v.kind() == ValueKind::Number || whole(v);
    if !is_number(a) || !is_number(b) {
        return None;
    }
    if whole(a) && whole(b) {
        return Some(Pair::Int(i128::try_from(a.clone()).ok()?, i128::try_from(b.clone()).ok()?));
    }
    let float = |v: &Value| {
        if whole(v) {
            i128::try_from(v.clone()).ok().map(|v| v as f64)
        } else {
            f64::try_from(v.clone()).ok()
        }
    };
    Some(Pair::Float(float(a)?, float(b)?))
}

fn whole(value: Option<i128>) -> Result<Value, Error> {
    let value = value.ok_or_else(|| invalid("a number out of range"))?;
    Ok(i64::try_from(value).map_or_else(|_| Value::from(value), Value::from))
}

fn impossible(operator: &str, a: &Value, b: &Value) -> Error {
    invalid(format!(
        "tried to use {operator} operator on unsupported types {} and {}",
        a.kind(),
        b.kind()
    ))
}

/// Appends the texts of `parts` to `out`, paying for them before there is room for them.
fn append(
    mut out: String,
    parts: &[Value],
    text: impl for<'a> Fn(&'a Value) -> Result<Cow<'a, str>, Error>,
) -> Result<Value, Error> {
    let texts = parts.iter().map(|part| part.as_str().map_or(0, str::len)).sum();
    budget::bytes(texts)?;
    out.reserve(texts);
    for part in parts {
        if let Some(part) = part.as_str() {
            out.push_str(part);
        } else {
            let part = text(part)?;
            budget::bytes(part.len())?;
            out.push_str(&part);
        }
    }
    Ok(Value::from(out))
}

/// `a ~ b ~ c`: the texts of all.
fn concat(parts: &[Value]) -> Result<Value, Error> {
    append(String::new(), parts, text_of)
}

/// A value that is added to a text. As in llama.cpp, none is no text there.
fn added_text(value: &Value) -> Result<Cow<'_, str>, Error> {
    if value.is_none() { Ok(Cow::Borrowed("")) } else { text_of(value) }
}

/// `a + b + c`, from the left: the sum of numbers, one list after the other, and the texts of
/// both sides where one is a string.
fn add(parts: &[Value]) -> Result<Value, Error> {
    let is_list = |v: &Value| matches!(v.kind(), ValueKind::Seq | ValueKind::Iterable);
    let is_text = |v: &Value| v.kind() == ValueKind::String;
    // A text stays one, whatever is added to it.
    if parts.first().is_some_and(is_text) {
        return append(String::new(), parts, added_text);
    }
    let (first, others) = parts.split_first().ok_or(ErrorKind::MissingArgument)?;
    let mut sum = first.clone();
    for (i, other) in others.iter().enumerate() {
        if is_text(other) {
            return append(added_text(&sum)?.into_owned(), &others[i..], added_text);
        }
        sum = if is_list(&sum) && is_list(other) {
            joined(&sum, other)?
        } else {
            match numbers(&sum, other) {
                Some(Pair::Int(a, b)) => whole(a.checked_add(b))?,
                Some(Pair::Float(a, b)) => Value::from(a + b),
                None => return Err(impossible("+", &sum, other)),
            }
        };
    }
    Ok(sum)
}

/// `a * b`: the product of numbers, or a string or a list so many times.
fn multiply(a: &Value, b: &Value) -> Result<Value, Error> {
    let is_long =
        |v: &Value| matches!(v.kind(), ValueKind::String | ValueKind::Seq | ValueKind::Iterable);
    let (long, count) = if is_long(a) { (a, b) } else { (b, a) };
    if is_long(long) {
        if !count.is_integer() {
            return Err(impossible("*", a, b));
        }
        let count =
            usize::try_from(count.as_i64().unwrap_or(i64::MAX).max(0)).unwrap_or(usize::MAX);
        if let Some(text) = long.as_str() {
            budget::bytes(text.len().saturating_mul(count))?;
            return Ok(Value::from(text.repeat(count)));
        }
        budget::items(long.len().unwrap_or(0).saturating_mul(count))?;
        let items = items_of(long, "*")?;
        return list(vec![items; count].concat());
    }
    match numbers(a, b) {
        Some(Pair::Int(a, b)) => whole(a.checked_mul(b)),
        Some(Pair::Float(a, b)) => Ok(Value::from(a * b)),
        None => Err(impossible("*", a, b)),
    }
}

/// `a / b`, `a // b` and `a % b` as Python has them: the whole quotient is rounded down, and the
/// remainder has the sign of `b`.
fn divide(operator: &str, a: &Value, b: &Value) -> Result<Value, Error> {
    let pair = numbers(a, b).ok_or_else(|| impossible(operator, a, b))?;
    if matches!(pair, Pair::Int(_, 0)) || matches!(pair, Pair::Float(_, b) if b == 0.0) {
        return Err(invalid("division by zero"));
    }
    match (operator, pair) {
        ("/", Pair::Int(a, b)) => Ok(Value::from(a as f64 / b as f64)),
        ("/", Pair::Float(a, b)) => Ok(Value::from(a / b)),
        ("//", Pair::Int(a, b)) => {
            let down = i128::from(a % b != 0 && (a < 0) != (b < 0));
            whole(a.checked_div(b).map(|quotient| quotient - down))
        }
        ("//", Pair::Float(a, b)) => Ok(Value::from((a / b).floor())),
        (_, Pair::Int(a, b)) => {
            let rest = a.checked_rem(b).unwrap_or(0);
            whole(Some(if rest != 0 && (rest < 0) != (b < 0) { rest + b } else { rest }))
        }
        (_, Pair::Float(a, b)) => {
            let rest = a % b;
            Ok(Value::from(if rest == 0.0 {
                rest.copysign(b)
            } else if (rest < 0.0) != (b < 0.0) {
                rest + b
            } else {
                rest
            }))
        }
    }
}

/// Pays for the comparison of two values: for what the shorter of two texts, or a list or a
/// mapping, holds.
fn comparison(a: &Value, b: &Value) -> Result<(), Error> {
    if let (Some(a), Some(b)) = (a.as_str(), b.as_str()) {
        budget::read(a.len().min(b.len()))
    } else if a.kind() == b.kind() && a.as_object().is_some() {
        budget::steps(weight(a)?)
    } else {
        Ok(())
    }
}

/// `a == b`.
fn equal(a: &Value, b: &Value) -> Result<bool, Error> {
    comparison(a, b)?;
    Ok(a == b)
}

/// The order of any two values, as MiniJinja has it.
fn ordered(a: &Value, b: &Value) -> Result<Ordering, Error> {
    comparison(a, b)?;
    Ok(a.cmp(b))
}

/// `a < b == c`: the first value, and an operator and a value for each comparison.
fn chained(values: &[Value]) -> Result<bool, Error> {
    let (mut left, others) = values.split_first().ok_or(ErrorKind::MissingArgument)?;
    for [operator, right] in others.as_chunks().0 {
        let holds = match operator.as_str().unwrap_or_default() {
            "<" => ordered(left, right)?.is_lt(),
            "<=" => ordered(left, right)?.is_le(),
            ">" => ordered(left, right)?.is_gt(),
            ">=" => ordered(left, right)?.is_ge(),
            "==" => equal(left, right)?,
            _ => !equal(left, right)?,
        };
        if !holds {
            return Ok(false);
        }
        left = right;
    }
    Ok(true)
}

/// How much there is in a value: its items, and theirs.
fn weight(value: &Value) -> Result<usize, Error> {
    budget::visit()?;
    let mut sum = 1 + value.as_str().map_or(0, str::len) / 16;
    if value.kind() == ValueKind::Map {
        let pairs = value.as_object().and_then(|object| object.try_iter_pairs());
        for (key, item) in pairs.into_iter().flatten() {
            sum += weight(&key)? + weight(&item)?;
        }
    } else if value.as_object().is_some() {
        for item in value.try_iter()? {
            sum += weight(&item)?;
        }
    }
    Ok(sum)
}

/// `needle in hay`: a part of a string, an item of a list or a key of a mapping.
fn contains(hay: &Value, needle: &Value) -> Result<bool, Error> {
    match hay.kind() {
        ValueKind::Undefined => Ok(false),
        ValueKind::String => {
            let hay = hay.as_str().unwrap_or_default();
            budget::read(hay.len())?;
            Ok(hay.contains(&*text_of(needle)?))
        }
        ValueKind::Map => Ok(!needle.is_undefined() && !item(hay, needle)?.is_undefined()),
        ValueKind::Seq | ValueKind::Iterable => {
            for item in hay.try_iter()? {
                budget::visit()?;
                if equal(&item, needle)? {
                    return Ok(true);
                }
            }
            Ok(false)
        }
        _ => Err(invalid("cannot perform a containment check on this value")),
    }
}

fn is_sequence_like(v: &Value) -> bool {
    matches!(v.kind(), ValueKind::Map | ValueKind::Seq | ValueKind::String | ValueKind::Undefined)
}

fn divisible(value: &Value, by: i64) -> Result<bool, Error> {
    let value = value.as_i64().filter(|_| value.is_integer());
    match (value, by) {
        (_, 0) => Err(invalid("division by zero")),
        (Some(value), by) => Ok(value.checked_rem(by).unwrap_or(0) == 0),
        (None, _) => Err(unsupported("a test for divisors of something that is no whole number")),
    }
}

fn absolute(value: &Value) -> Result<Value, Error> {
    match numbers(value, &Value::from(0)) {
        Some(Pair::Int(a, _)) => whole(a.checked_abs()),
        Some(Pair::Float(a, _)) => Ok(Value::from(a.abs())),
        None => Err(unsupported(format!("the filter abs on a {}", value.kind()))),
    }
}

/// `|int(default=0, base=10)`: a text as a whole number, one with a fraction cut, and the
/// default for what is no number.
fn int(value: &Value, default: Option<i64>, kwargs: Kwargs) -> Result<i64, Error> {
    let default = default.or(kwargs.get("default")?).unwrap_or(0);
    let base: u32 = kwargs.get::<Option<u32>>("base")?.unwrap_or(10);
    kwargs.assert_all_used()?;
    if !(2..=36).contains(&base) {
        return Err(unsupported("the filter int with a base that is not from 2 to 36"));
    }
    let cut = |value: f64| {
        // The bounds of i64; the upper one is the first number outside.
        (value >= -(2f64.powi(63)) && value < 2f64.powi(63)).then_some(value as i64)
    };
    let found = match value.kind() {
        ValueKind::Bool => Some(i64::from(value.is_true())),
        ValueKind::Number if value.is_integer() => value.as_i64(),
        ValueKind::Number => f64::try_from(value.clone()).ok().and_then(cut),
        ValueKind::String => {
            let text = value.as_str().unwrap_or_default();
            budget::read(text.len().saturating_mul(4))?;
            let text = text.trim_matches(is_space);
            let whole = i64::from_str_radix(text, base).ok();
            whole.or_else(|| decimal(text).filter(|_| base == 10).and_then(cut))
        }
        _ => None,
    };
    Ok(found.unwrap_or(default))
}

/// `|float(default=0.0)`.
fn float(value: &Value, default: Option<f64>, kwargs: Kwargs) -> Result<f64, Error> {
    let default = default.or(kwargs.get("default")?).unwrap_or(0.0);
    kwargs.assert_all_used()?;
    budget::read(value.as_str().map_or(0, str::len).saturating_mul(4))?;
    let found = match numbers(value, &Value::from(0.0)) {
        Some(Pair::Float(a, _)) => Some(a),
        _ => value.as_str().and_then(|text| decimal(text.trim_matches(is_space))),
    };
    Ok(found.unwrap_or(default))
}

/// A number in decimal. Rust reads the words for infinity and no number as well, which are no
/// digits a template has a use for.
fn decimal(text: &str) -> Option<f64> {
    text.parse().ok().filter(|number: &f64| number.is_finite())
}

// ---- Texts ----

/// White space as Python's `str.isspace()` has it, which is what `strip` and `|trim` cut
/// (llama.cpp since 2026-11, ggml-org/llama.cpp `common/jinja/string.cpp`; before, it cut C's
/// `isspace` in the C locale, the ASCII white space only).
pub(crate) fn is_space(c: char) -> bool {
    matches!(
        u32::from(c),
        0x09..=0x0D
            | 0x1C..=0x20
            | 0x85
            | 0xA0
            | 0x1680
            | 0x2000..=0x200A
            | 0x2028
            | 0x2029
            | 0x202F
            | 0x205F
            | 0x3000
    )
}

/// The text without the white space, or without `chars`, at its ends.
fn strip(text: &str, left: bool, right: bool, chars: Option<&str>) -> Result<Value, Error> {
    let matches = |c: char| match chars {
        Some(chars) => chars.contains(c),
        None => is_space(c),
    };
    budget::bytes(text.len())?;
    // Each character at the ends is looked for in `chars`.
    budget::read(text.len().saturating_mul(chars.map_or(0, str::len)))?;
    let mut cut = text;
    if left {
        cut = cut.trim_start_matches(matches);
    }
    if right {
        cut = cut.trim_end_matches(matches);
    }
    Ok(Value::from(cut))
}

/// Pays for a text of the size of `text`, and `make`s it. Letters of another case take at most
/// three times the bytes.
fn recased(text: &str, make: impl FnOnce(&str) -> String) -> Result<String, Error> {
    budget::bytes(text.len())?;
    Ok(make(text))
}

fn lower(text: &str) -> Result<String, Error> {
    recased(text, str::to_lowercase)
}

fn upper(text: &str) -> Result<String, Error> {
    recased(text, str::to_uppercase)
}

/// The first letter in upper case and the others in lower case.
fn capitalize(text: &str) -> Result<String, Error> {
    recased(text, |text| with_capitals(text, |_| false))
}

/// Each word capitalized. As in Jinja, a word starts behind white space, `-` and an opening
/// bracket.
fn title(text: &str) -> Result<String, Error> {
    let starts = |c: char| is_space(c) || matches!(c, '-' | '(' | '{' | '[' | '<');
    recased(text, |text| with_capitals(text, starts))
}

fn with_capitals(text: &str, starts_word: impl Fn(char) -> bool) -> String {
    let mut out = String::with_capacity(text.len());
    let mut first = true;
    for c in text.chars() {
        if first {
            out.extend(c.to_uppercase());
        } else {
            out.extend(c.to_lowercase());
        }
        first = starts_word(c);
    }
    out
}

/// `|replace(old, new, count)`: Python's `str.replace`.
fn replace(value: &Value, args: &[Value]) -> Result<Value, Error> {
    let texts = || unsupported("replace takes string arguments");
    let ([old, new] | [old, new, _]) = args else {
        return Err(unsupported("replace takes an old and a new string"));
    };
    let count = match args.get(2) {
        None => usize::MAX,
        Some(count) => count
            .as_i64()
            .and_then(|count| usize::try_from(count).ok())
            .ok_or_else(|| unsupported("replace takes a count of zero or more"))?,
    };
    let (old, new) = (old.as_str().ok_or_else(texts)?, new.as_str().ok_or_else(texts)?);
    if old.is_empty() {
        return Err(unsupported("replace with an empty old string"));
    }
    let text = text_of(value)?;
    budget::bytes(text.len())?;
    if new.len() > old.len() {
        let found = text.matches(old).take(count).count();
        budget::bytes(found.saturating_mul(new.len()))?;
    }
    Ok(Value::from(text.replacen(old, new, count)))
}

/// `|indent(width=4, first=false, blank=false)`: every line but the first behind `width` spaces
/// or behind the text `width`.
fn indent(value: &Value, args: &[Value]) -> Result<String, Error> {
    let args = Args::new(args)?;
    let width = args.get(0, "width")?;
    let (first, blank) = (args.is_set(1, "first")?, args.is_set(2, "blank")?);
    args.done()?;
    let margin = match &width {
        None => "    ".to_owned(),
        Some(width) if width.as_str().is_some() => width.as_str().unwrap_or_default().to_owned(),
        Some(width) => {
            let width = width.as_usize().ok_or_else(|| unsupported("indent with such a width"))?;
            budget::bytes(width)?;
            " ".repeat(width)
        }
    };
    let text = text_of(value)?;
    let lines = 1 + text.matches('\n').count();
    budget::bytes(text.len().saturating_add(lines.saturating_mul(margin.len())))?;
    let mut out = String::new();
    for (i, line) in text.split('\n').enumerate() {
        if i > 0 {
            out.push('\n');
        }
        if if i == 0 { first } else { blank || !line.is_empty() } {
            out.push_str(&margin);
        }
        out.push_str(line);
    }
    Ok(out)
}

/// The arguments of a filter, each given by its place or by its name.
struct Args<'a> {
    by_place: &'a [Value],
    by_name: Option<Kwargs>,
}

impl<'a> Args<'a> {
    fn new(args: &'a [Value]) -> Result<Self, Error> {
        Ok(match args.split_last() {
            Some((last, others)) if last.is_kwargs() => {
                Self { by_place: others, by_name: Some(Kwargs::try_from(last.clone())?) }
            }
            _ => Self { by_place: args, by_name: None },
        })
    }

    /// The argument `name`, whose place is `at`.
    fn get(&self, at: usize, name: &str) -> Result<Option<Value>, Error> {
        match (self.by_place.get(at), &self.by_name) {
            (Some(value), _) => Ok(Some(value.clone())),
            (None, Some(kwargs)) if kwargs.has(name) => kwargs.get(name).map(Some),
            _ => Ok(None),
        }
    }

    /// Whether the argument `name` is there and true.
    fn is_set(&self, at: usize, name: &str) -> Result<bool, Error> {
        Ok(self.get(at, name)?.is_some_and(|flag| flag.is_true()))
    }

    /// Fails on names that were not asked for.
    fn done(self) -> Result<(), Error> {
        self.by_name.map_or(Ok(()), |kwargs| kwargs.assert_all_used())
    }
}

/// `|string` and `|safe`.
fn string(value: &Value) -> Result<Value, Error> {
    if value.kind() == ValueKind::String {
        return Ok(value.clone());
    }
    Ok(Value::from(&*text_of(value)?))
}

/// `|default(fallback, boolean=false)`: the fallback replaces an undefined or
/// none value, or with `boolean` any false one.
fn default(value: &Value, args: &[Value]) -> Result<Value, Error> {
    let args = Args::new(args)?;
    let missing = if args.is_set(1, "boolean")? {
        !value.is_true()
    } else {
        value.is_undefined() || value.is_none()
    };
    let fallback = args.get(0, "default_value")?;
    args.done()?;
    Ok(if missing { fallback.unwrap_or(Value::from("")) } else { value.clone() })
}

fn length(value: &Value) -> Result<usize, Error> {
    match value.kind() {
        ValueKind::Undefined => Ok(0),
        // The characters of a string, as Python counts them, and what a slice cuts at: a
        // template that slices a text by its length cuts it where it means to. llama.cpp counts
        // bytes in both.
        ValueKind::String => {
            let text = value.as_str().unwrap_or_default();
            budget::read(text.len())?;
            Ok(if text.is_ascii() { text.len() } else { text.chars().count() })
        }
        ValueKind::Seq | ValueKind::Map | ValueKind::Iterable => Ok(value.len().unwrap_or(0)),
        kind => Err(unsupported(format!("the filter length on a {kind}"))),
    }
}

// ---- JSON ----

/// `|tojson(ensure_ascii=false, indent=none, separators=none, sort_keys=false)`: the value as
/// `json.dumps` writes it with these, with non-ASCII text as it is unless asked otherwise, and
/// private-use characters as they are in any case.
fn tojson(value: &Value, args: &[Value]) -> Result<String, Error> {
    if value.is_undefined() {
        return Err(unsupported("the filter tojson on an undefined value"));
    }
    let args = Args::new(args)?;
    let (ensure_ascii, sort_keys) = (args.is_set(0, "ensure_ascii")?, args.is_set(3, "sort_keys")?);
    let (indent, separators) = (args.get(1, "indent")?, args.get(2, "separators")?);
    args.done()?;
    let indent = match indent.filter(|indent| !indent.is_none()) {
        None => None,
        Some(indent) => {
            Some(indent.as_usize().ok_or_else(|| unsupported("tojson with such an indent"))?)
        }
    };
    let mut between_items = Cow::Borrowed(if indent.is_some() { "," } else { ", " });
    let mut behind_key = Cow::Borrowed(": ");
    if let Some(separators) = separators.filter(|separators| !separators.is_none()) {
        let texts: Vec<String> = items_of(&separators, "tojson with separators")?
            .iter()
            .filter_map(|text| text.as_str().map(str::to_owned))
            .collect();
        let Ok([items, key]) = <[String; 2]>::try_from(texts) else {
            return Err(unsupported("tojson with separators that are not two strings"));
        };
        (between_items, behind_key) = (items.into(), key.into());
    }
    let style = JsonStyle { ensure_ascii, indent, between_items, behind_key, sort_keys };
    style.text(value)
}

/// `|from_json`: the value a text of JSON stands for.
fn from_json(value: &Value) -> Result<Value, Error> {
    let text = value.as_str().ok_or_else(|| unsupported("the filter from_json on no string"))?;
    // A value takes more room than the text `1,` or `{},` that can stand for it.
    budget::items(text.len().saturating_mul(4))?;
    let json = serde_json::from_str(text).map_err(|e| invalid(format!("from_json: {e}")))?;
    Ok(crate::chat::json_value(&json))
}

// ---- Methods ----

/// The methods of strings and mappings. A template calls none but those of [`super::METHODS`].
fn call_method(value: &Value, name: &str, args: &[Value]) -> Result<Value, Error> {
    if args.last().is_some_and(Value::is_kwargs) {
        return Err(unsupported(format!("keyword arguments to .{name}()")));
    }
    let found = match value.as_str() {
        Some(text) => text_method(value, text, name, args)?,
        None if value.kind() == ValueKind::Map => mapping_method(value, name, args)?,
        // As in llama.cpp: a tool's schema may have no properties to go through.
        None if (value.is_undefined() || value.is_none()) && name == "items" && args.is_empty() => {
            Some(list(Vec::new())?)
        }
        None => None,
    };
    found.ok_or_else(|| {
        let kind = value.kind();
        unsupported(format!("the method .{name}() on a {kind} or with these arguments"))
    })
}

/// The methods of a mapping; `None` for another or for arguments it does not take.
fn mapping_method(value: &Value, name: &str, args: &[Value]) -> Result<Option<Value>, Error> {
    Ok(Some(match (name, args) {
        ("get", [key] | [key, _]) => {
            if key.kind() != ValueKind::String {
                return Err(unsupported(".get() takes a string key"));
            }
            let found = item(value, key)?;
            if found.is_undefined() {
                args.get(1).cloned().unwrap_or(Value::from(()))
            } else {
                found
            }
        }
        ("items", []) => items(value)?,
        ("keys", []) => to_list(value)?,
        ("values", []) => list(entries(value)?.into_iter().map(|(_, value)| value).collect())?,
        _ => return Ok(None),
    }))
}

/// The methods of a string, which is `value` and `text`; `None` for another or for arguments it
/// does not take.
fn text_method(
    value: &Value,
    text: &str,
    name: &str,
    args: &[Value],
) -> Result<Option<Value>, Error> {
    let text_arg = |i: usize| match args.get(i) {
        None => Ok(None),
        Some(v) => {
            v.as_str().map(Some).ok_or_else(|| unsupported(format!(".{name}() takes strings")))
        }
    };
    Ok(Some(match (name, args.len()) {
        ("startswith" | "endswith", _) => {
            let (Some(affix), 1) = (text_arg(0)?, args.len()) else {
                return Err(unsupported(format!(".{name}() takes one string")));
            };
            budget::bytes(affix.len())?;
            let (text, affix) = (text_without_breaks(text), text_without_breaks(affix));
            let found = if name == "startswith" {
                text.starts_with(affix.as_ref())
            } else {
                text.ends_with(affix.as_ref())
            };
            Value::from(found)
        }
        ("strip" | "lstrip" | "rstrip", 0 | 1) => {
            strip(text, name != "rstrip", name != "lstrip", text_arg(0)?)?
        }
        ("strip" | "lstrip" | "rstrip", _) => {
            return Err(unsupported(format!(".{name}() takes at most one argument")));
        }
        ("split" | "rsplit", _) => split(text, name == "rsplit", args)?,
        ("replace", _) => replace(value, args)?,
        ("format", _) => format_text(text, args)?,
        ("upper", 0) => Value::from(upper(text)?),
        ("lower", 0) => Value::from(lower(text)?),
        ("title", 0) => Value::from(title(text)?),
        ("capitalize", 0) => Value::from(capitalize(text)?),
        _ => return Ok(None),
    }))
}

/// `str.split(delimiter, maxsplit)` as llama.cpp does it: the delimiter is a
/// string, a space by default, never a run of white space.
fn split(text: &str, from_right: bool, args: &[Value]) -> Result<Value, Error> {
    if args.len() > 2 {
        return Err(unsupported("split takes a delimiter and a limit"));
    }
    let delimiter = match args.first() {
        None => " ",
        Some(d) => d.as_str().ok_or_else(|| unsupported("split takes a string"))?,
    };
    if delimiter.is_empty() {
        return Err(unsupported("empty separator"));
    }
    // A limit below zero is none.
    let limit = match args.get(1) {
        None => usize::MAX,
        Some(n) => {
            let limit = n.as_i64().ok_or_else(|| unsupported("split takes a number as limit"))?;
            usize::try_from(limit).map_or(usize::MAX, |limit| limit.saturating_add(1))
        }
    };
    budget::bytes(text.len())?;
    let mut parts = Vec::new();
    let mut push = |part: &str| {
        budget::items(1)?;
        parts.push(Value::from(part));
        Ok::<_, Error>(())
    };
    if from_right {
        text.rsplitn(limit, delimiter).try_for_each(&mut push)?;
        parts.reverse();
    } else {
        text.splitn(limit, delimiter).try_for_each(&mut push)?;
    }
    list(parts)
}

/// `'{} and {}'.format(a, b)`. As in llama.cpp, the places have no names, numbers or formats.
fn format_text(text: &str, args: &[Value]) -> Result<Value, Error> {
    let mut out = String::new();
    let mut args = args.iter();
    let mut rest = text;
    while let Some(at) = rest.find(['{', '}']) {
        let Some(behind) = rest[at..].strip_prefix("{}") else {
            return Err(unsupported("a place other than '{}' in .format()"));
        };
        let arg = text_of(args.next().ok_or_else(|| invalid(".format() has too few arguments"))?)?;
        budget::bytes(at + arg.len())?;
        out.push_str(&rest[..at]);
        out.push_str(&arg);
        rest = behind;
    }
    budget::bytes(rest.len())?;
    out.push_str(rest);
    Ok(Value::from(out))
}
