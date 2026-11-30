//! The one JSON value of the engine and its server: [`Json`].

use std::collections::HashMap;
use std::fmt;

use serde::de::{MapAccess, SeqAccess, Visitor};
use serde::{Deserialize, Deserializer, Serialize, Serializer};

/// The one JSON value of the engine and its server.
///
/// Everything that is JSON on its way through Ares is a [`Json`]: the body of
/// a request as the server reads it, the schemas of tools and the arguments of
/// calls, the variables of a chat template and the template's view of them,
/// the bodies the server answers with. The crate depends on no JSON library;
/// text becomes a value through `serde` (the server reads it with
/// `serde_json`), and a value becomes text the same way.
///
/// # Numbers
///
/// An integer of the text is exact from `i64::MIN` to `u64::MAX`: a
/// [`Json::Int`] up to `i64::MAX` and a [`Json::Uint`] above it, so an integer
/// has one representation. Every other number is a [`Json::Float`], the
/// nearest one: a fraction or an exponent (`1e2` is the float `100.0`), an
/// integer outside that range, and `-0`, which only a float can hold. That is
/// how `serde_json` reads numbers, and it holds on every path: an integer
/// above `i64::MAX` in a tool's schema, in the arguments of a call or in a
/// template variable is the same integer when it is written back out, when the
/// grammar of calls reads it and when a chat template shows it (llama.cpp's
/// templates see such an integer wrapped to a negative number; Ares does not
/// copy that).
///
/// # Objects
///
/// An object keeps its members in the order they were written, which is the
/// order a chat template shows the properties of a tool in, and in which a
/// model was trained to see them. A key appears once: a repeated key keeps the
/// place of its first appearance and takes the value of its last, as Python's
/// `json` module, JavaScript's `JSON.parse` and `serde_json` read it.
#[derive(Debug, Clone, PartialEq)]
pub enum Json {
    Null,
    Bool(bool),
    Int(i64),
    /// An integer above `i64::MAX`.
    Uint(u64),
    Float(f64),
    String(String),
    Array(Vec<Json>),
    /// Members in the order of the text, each key once.
    Object(Vec<(String, Json)>),
}

impl Json {
    /// An object of `members`, in their order. A key that comes again
    /// replaces the value of the first, at its place.
    pub fn object<K: Into<String>>(members: impl IntoIterator<Item = (K, Json)>) -> Json {
        let mut object = Json::Object(Vec::new());
        for (key, value) in members {
            object.insert(key, value);
        }
        object
    }

    /// Sets the member `key` of an object to `value`: in the place of the
    /// member of that name, or at the end. Does nothing to a value that is
    /// not an object.
    pub fn insert(&mut self, key: impl Into<String>, value: Json) {
        let Json::Object(members) = self else { return };
        let key = key.into();
        match members.iter_mut().find(|(k, _)| *k == key) {
            Some(member) => member.1 = value,
            None => members.push((key, value)),
        }
    }

    pub fn is_null(&self) -> bool {
        matches!(self, Json::Null)
    }

    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Json::Bool(b) => Some(*b),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Json::String(s) => Some(s),
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&[Json]> {
        match self {
            Json::Array(items) => Some(items),
            _ => None,
        }
    }

    pub fn as_object(&self) -> Option<&[(String, Json)]> {
        match self {
            Json::Object(members) => Some(members),
            _ => None,
        }
    }

    /// Whether the value is a number.
    pub fn is_number(&self) -> bool {
        matches!(self, Json::Int(_) | Json::Uint(_) | Json::Float(_))
    }

    /// The member `key` of an object.
    pub fn get(&self, key: &str) -> Option<&Json> {
        self.as_object()?.iter().find(|(k, _)| k == key).map(|(_, v)| v)
    }

    /// The member `key` of an object, to change.
    pub fn get_mut(&mut self, key: &str) -> Option<&mut Json> {
        match self {
            Json::Object(members) => members.iter_mut().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }

    /// The value a JSON Pointer (RFC 6901) names inside this one: `""` is
    /// the value itself, `/a/0` the first item of its member `a`.
    pub fn pointer(&self, pointer: &str) -> Option<&Json> {
        if pointer.is_empty() {
            return Some(self);
        }
        let rest = pointer.strip_prefix('/')?;
        rest.split('/').try_fold(self, |value, token| {
            let token = token.replace("~1", "/").replace("~0", "~");
            match value {
                Json::Object(_) => value.get(&token),
                Json::Array(items) => {
                    // A leading zero is not an index, except for 0 itself.
                    if token.starts_with('0') && token.len() > 1 {
                        return None;
                    }
                    items.get(token.parse::<usize>().ok()?)
                }
                _ => None,
            }
        })
    }

    /// A short name of the kind of value, for error messages.
    pub fn kind(&self) -> &'static str {
        match self {
            Json::Null => "null",
            Json::Bool(_) => "a boolean",
            Json::Int(_) | Json::Uint(_) | Json::Float(_) => "a number",
            Json::String(_) => "a string",
            Json::Array(_) => "an array",
            Json::Object(_) => "an object",
        }
    }
}

impl From<bool> for Json {
    fn from(value: bool) -> Self {
        Json::Bool(value)
    }
}

impl From<i64> for Json {
    fn from(value: i64) -> Self {
        Json::Int(value)
    }
}

impl From<i32> for Json {
    fn from(value: i32) -> Self {
        Json::Int(value.into())
    }
}

impl From<u32> for Json {
    fn from(value: u32) -> Self {
        Json::Int(value.into())
    }
}

impl From<u8> for Json {
    fn from(value: u8) -> Self {
        Json::Int(value.into())
    }
}

/// The integer, as a [`Json::Uint`] only above `i64::MAX`.
impl From<u64> for Json {
    fn from(value: u64) -> Self {
        i64::try_from(value).map_or(Json::Uint(value), Json::Int)
    }
}

impl From<usize> for Json {
    fn from(value: usize) -> Self {
        Json::from(value as u64)
    }
}

impl From<f64> for Json {
    fn from(value: f64) -> Self {
        Json::Float(value)
    }
}

impl From<&str> for Json {
    fn from(value: &str) -> Self {
        Json::String(value.to_owned())
    }
}

impl From<String> for Json {
    fn from(value: String) -> Self {
        Json::String(value)
    }
}

impl<T: Into<Json>> From<Vec<T>> for Json {
    fn from(items: Vec<T>) -> Self {
        Json::Array(items.into_iter().map(Into::into).collect())
    }
}

/// `None` is `null`.
impl<T: Into<Json>> From<Option<T>> for Json {
    fn from(value: Option<T>) -> Self {
        value.map_or(Json::Null, Into::into)
    }
}

impl Serialize for Json {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self {
            Json::Null => serializer.serialize_unit(),
            Json::Bool(b) => serializer.serialize_bool(*b),
            Json::Int(i) => serializer.serialize_i64(*i),
            Json::Uint(u) => serializer.serialize_u64(*u),
            Json::Float(f) => serializer.serialize_f64(*f),
            Json::String(s) => serializer.serialize_str(s),
            Json::Array(items) => serializer.collect_seq(items),
            Json::Object(members) => serializer.collect_map(members.iter().map(|(k, v)| (k, v))),
        }
    }
}

impl<'de> Deserialize<'de> for Json {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        deserializer.deserialize_any(JsonVisitor)
    }
}

struct JsonVisitor;

/// Objects of up to this many members find a repeated key by looking at the
/// members before it; larger ones keep an index of their keys, so that a
/// hostile body of many keys costs time in proportion to its length.
const SCANNED: usize = 16;

impl<'de> Visitor<'de> for JsonVisitor {
    type Value = Json;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("any JSON value")
    }

    fn visit_bool<E>(self, v: bool) -> Result<Json, E> {
        Ok(Json::Bool(v))
    }

    fn visit_i64<E>(self, v: i64) -> Result<Json, E> {
        Ok(Json::Int(v))
    }

    fn visit_u64<E>(self, v: u64) -> Result<Json, E> {
        Ok(Json::from(v))
    }

    fn visit_f64<E>(self, v: f64) -> Result<Json, E> {
        Ok(Json::Float(v))
    }

    fn visit_str<E>(self, v: &str) -> Result<Json, E> {
        Ok(Json::String(v.to_owned()))
    }

    fn visit_string<E>(self, v: String) -> Result<Json, E> {
        Ok(Json::String(v))
    }

    fn visit_unit<E>(self) -> Result<Json, E> {
        Ok(Json::Null)
    }

    fn visit_none<E>(self) -> Result<Json, E> {
        Ok(Json::Null)
    }

    fn visit_some<D: Deserializer<'de>>(self, deserializer: D) -> Result<Json, D::Error> {
        Json::deserialize(deserializer)
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Json, A::Error> {
        // The size hint comes from the input, so it is capped: a hostile
        // document must not be able to reserve memory it never fills.
        let mut items = Vec::with_capacity(seq.size_hint().unwrap_or(0).min(1024));
        while let Some(item) = seq.next_element()? {
            items.push(item);
        }
        Ok(Json::Array(items))
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Json, A::Error> {
        let mut members: Vec<(String, Json)> =
            Vec::with_capacity(map.size_hint().unwrap_or(0).min(1024));
        let mut index: HashMap<String, usize> = HashMap::new();
        while let Some((key, value)) = map.next_entry::<String, Json>()? {
            let earlier = if members.len() <= SCANNED {
                members.iter().position(|(k, _)| *k == key)
            } else {
                if index.is_empty() {
                    index = members.iter().enumerate().map(|(i, (k, _))| (k.clone(), i)).collect();
                }
                index.get(&key).copied()
            };
            match earlier {
                Some(at) => members[at].1 = value,
                None => {
                    if !index.is_empty() {
                        index.insert(key.clone(), members.len());
                    }
                    members.push((key, value));
                }
            }
        }
        Ok(Json::Object(members))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(text: &str) -> Json {
        serde_json::from_str(text).unwrap()
    }

    #[test]
    fn a_document_survives_a_round_trip_byte_for_byte() {
        // Key order (b before a), both integer extremes, a float, an escaped
        // non-ASCII character and null: everything a tool schema or a tool
        // call can contain.
        let text = r#"{"b":1,"a":[-9223372036854775808,18446744073709551615,2.5,"ä\n",null,true],"c":{"x":[]}}"#;
        assert_eq!(serde_json::to_string(&parse(text)).unwrap(), text);
    }

    #[test]
    fn integers_are_exact_up_to_u64_max_and_every_other_number_is_a_float() {
        assert_eq!(parse("5"), Json::Int(5));
        assert_eq!(parse("-9223372036854775808"), Json::Int(i64::MIN));
        assert_eq!(parse("9223372036854775807"), Json::Int(i64::MAX));
        assert_eq!(parse("9223372036854775808"), Json::Uint(1 << 63));
        assert_eq!(parse("18446744073709551615"), Json::Uint(u64::MAX));
        assert_eq!(parse("18446744073709551616"), Json::Float(18446744073709551616.0));
        assert_eq!(parse("-9223372036854775809"), Json::Float(-9223372036854775808.0));
        assert_eq!(parse("5.0"), Json::Float(5.0));
        assert_eq!(parse("1e2"), Json::Float(100.0));
        let Json::Float(zero) = parse("-0") else { panic!("-0 is a float") };
        assert!(zero == 0.0 && zero.is_sign_negative());
        assert_eq!(serde_json::to_string(&parse("5.0")).unwrap(), "5.0");
        // An integer made in the code has the same one representation.
        assert_eq!(Json::from(u64::MAX), Json::Uint(u64::MAX));
        assert_eq!(Json::from(7u64), Json::Int(7));
    }

    #[test]
    fn a_repeated_key_keeps_its_first_place_and_takes_its_last_value() {
        let json = parse(r#"{"z":1,"a":2,"z":3}"#);
        assert_eq!(
            json,
            Json::Object(vec![("z".into(), Json::Int(3)), ("a".into(), Json::Int(2))])
        );
        assert_eq!(json.get("z"), Some(&Json::Int(3)));
        assert_eq!(json.get("missing"), None);
        assert_eq!(Json::Int(1).get("z"), None);
        // An object large enough to keep an index of its keys reads alike.
        let members: Vec<String> = (0..40).map(|i| format!("\"k{}\":{i}", i % 25)).collect();
        let json = parse(&format!("{{{}}}", members.join(",")));
        let Json::Object(kept) = &json else { panic!("an object") };
        assert_eq!(kept.len(), 25);
        assert_eq!(kept[0], ("k0".into(), Json::Int(25)));
        assert_eq!(kept[24], ("k24".into(), Json::Int(24)));
        assert_eq!(kept[14], ("k14".into(), Json::Int(39)));
    }

    #[test]
    fn values_are_made_and_changed_in_place() {
        let mut json = Json::object([("a", Json::from(1u32)), ("b", Json::from("x"))]);
        json.insert("a", Json::from(true));
        json.insert("c", Json::from(vec![Some(2.5), None]));
        assert_eq!(serde_json::to_string(&json).unwrap(), r#"{"a":true,"b":"x","c":[2.5,null]}"#);
        let mut not_an_object = Json::from(1i64);
        not_an_object.insert("a", Json::Null);
        assert_eq!(not_an_object, Json::Int(1));
    }

    #[test]
    fn a_pointer_names_a_value_inside() {
        let json = parse(r#"{"$defs":{"a/b":{"x~y":[10,20]}},"0":"zero"}"#);
        assert_eq!(json.pointer(""), Some(&json));
        assert_eq!(json.pointer("/$defs/a~1b/x~0y/1"), Some(&Json::Int(20)));
        assert_eq!(json.pointer("/0"), Some(&Json::from("zero")));
        for missing in ["/$defs/a~1b/x~0y/2", "/$defs/a~1b/x~0y/01", "/nope", "nope", "/0/0"] {
            assert_eq!(json.pointer(missing), None, "{missing}");
        }
    }

    #[test]
    fn accessors_only_match_their_own_kind() {
        assert_eq!(parse(r#""s""#).as_str(), Some("s"));
        assert_eq!(parse("1").as_str(), None);
        assert_eq!(parse("[1]").as_array().map(<[Json]>::len), Some(1));
        assert_eq!(parse("true").as_bool(), Some(true));
        assert!(parse("1.5").is_number() && !parse("\"1\"").is_number());
        assert!(parse("null").is_null());
        assert!(!parse("0").is_null());
        assert_eq!(parse("{}").kind(), "an object");
    }
}
