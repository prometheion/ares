//! The references (`$ref`) of a schema that is taken out of the document it was written in.
//!
//! In the form with a tag for each argument, the engine compiles the schema of each argument on
//! its own, while a reference in it names a place in the whole schema of the tool. So what the
//! references reach goes along ([`taken_out`]).

use std::borrow::Cow;
use std::collections::HashMap;

use ares_api::Json;

/// The place in the document `root` that `reference` names; `None` when it has none, and for a
/// reference that is not a pointer into the document (a remote one, an anchor).
pub(crate) fn target<'a>(reference: &str, root: &'a Json) -> Option<&'a Json> {
    root.pointer(&decoded(reference.strip_prefix('#')?))
}

/// The pointer of a reference without the escapes of a URI (`%20`). One that is no UTF-8 without
/// them stays as it is.
fn decoded(pointer: &str) -> Cow<'_, str> {
    if !pointer.contains('%') {
        return Cow::Borrowed(pointer);
    }
    let bytes = pointer.as_bytes();
    let digit = |at: usize| bytes.get(at).and_then(|byte| char::from(*byte).to_digit(16));
    let mut plain = Vec::with_capacity(bytes.len());
    let mut at = 0;
    while at < bytes.len() {
        match (bytes[at], digit(at + 1), digit(at + 2)) {
            (b'%', Some(high), Some(low)) => {
                plain.push((high * 16 + low) as u8);
                at += 3;
            }
            (byte, ..) => {
                plain.push(byte);
                at += 1;
            }
        }
    }
    String::from_utf8(plain).map_or(Cow::Borrowed(pointer), Cow::Owned)
}

/// The schema `schema` of the document `root` as a document of its own: every place its references
/// reach is a definition of it, once, and the references name those. A reference that names
/// nothing in `root` is looked for in `schema`, which may have been a document before it was put
/// into `root`; one that names nothing there either stays, for the engine to refuse.
pub(crate) fn taken_out(schema: &Json, root: &Json) -> Json {
    let mut reached = Reached { root, own: schema, places: Vec::new(), numbers: HashMap::new() };
    let mut whole = schema.clone();
    reached.rename(&mut whole);
    let mut definitions = Vec::new();
    // A place that is copied may reach further ones, which are copied after it.
    while let Some(place) = reached.places.get(definitions.len()) {
        let mut copy = (*place).clone();
        reached.rename(&mut copy);
        definitions.push((definitions.len().to_string(), copy));
    }
    if let Json::Object(members) = &mut whole {
        // No reference names these any more.
        members.retain(|(key, _)| !matches!(key.as_str(), "$defs" | "definitions"));
        if !definitions.is_empty() {
            members.push(("$defs".to_owned(), Json::Object(definitions)));
        }
    }
    whole
}

/// The places that the references seen so far name.
struct Reached<'a> {
    root: &'a Json,
    own: &'a Json,
    places: Vec<&'a Json>,
    /// The number of each place, by its address: two spellings of a reference name one place.
    numbers: HashMap<*const Json, usize>,
}

impl Reached<'_> {
    /// Makes the references of `schema`, and of every schema inside it, name the copies.
    fn rename(&mut self, schema: &mut Json) {
        let members = match schema {
            Json::Object(members) => members,
            Json::Array(items) => return items.iter_mut().for_each(|item| self.rename(item)),
            _ => return,
        };
        // The address and the dialect of a document, which a copy inside another is not: the
        // references in it would be read from there on.
        members.retain(|(key, value)| {
            !(matches!(key.as_str(), "$id" | "$schema") && matches!(value, Json::String(_)))
        });
        for (key, value) in members {
            match (key.as_str(), value) {
                ("$ref", Json::String(reference)) => {
                    if let Some(place) = self.place(reference) {
                        *reference = format!("#/$defs/{place}");
                    }
                }
                // Values, which hold no schemas.
                ("const" | "enum" | "default" | "examples" | "example", _) => {}
                // The keys of these are names, not keywords.
                (
                    "properties" | "patternProperties" | "$defs" | "definitions"
                    | "dependentSchemas",
                    Json::Object(schemas),
                ) => schemas.iter_mut().for_each(|(_, schema)| self.rename(schema)),
                (_, value) => self.rename(value),
            }
        }
    }

    /// The number of the place `reference` names.
    fn place(&mut self, reference: &str) -> Option<usize> {
        let place = target(reference, self.root).or_else(|| target(reference, self.own))?;
        let next = self.places.len();
        let number = *self.numbers.entry(std::ptr::from_ref(place)).or_insert(next);
        if number == next {
            self.places.push(place);
        }
        Some(number)
    }
}
