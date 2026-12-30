//! The references (`$ref`) of a tool's schema, and the schema of an argument taken out of it.
//!
//! In the form with a tag for each argument, the engine compiles the schema of each argument on
//! its own, while a reference in it names a place in the whole schema of the tool. So what the
//! references reach goes along ([`Document::taken_out`]).
//!
//! A reference is read as the engine reads one in a whole schema (JSON Schema 2020-12): against
//! the nearest schema around it that has an address (`$id`), as a pointer (`#/$defs/point`), an
//! anchor (`#point`) or the address of another schema in the document (`point.json`).

use std::borrow::Cow;
use std::cell::{OnceCell, RefCell};
use std::collections::{HashMap, HashSet};

use ares_api::Json;
use referencing::{Uri, UriRef, uri};

use crate::Error;

/// The most bytes that the arguments of all tools of a request may take with what their
/// references reach. Every argument takes its own copy, so arguments that refer to each other
/// take the square of their number. Schemas that people write stay far below it.
const MOST_BYTES: usize = 16 << 20;

/// The address the engine gives a document that has none.
const DOCUMENT: &str = "json-schema:///";

/// Objects of up to this many members are looked through for a name; larger ones get an index.
const SCANNED: usize = 16;

/// The most different `x-guidance` options, the engine's own keyword, in the tools of one
/// request. The engine sets the white space of a schema by them. It tells 256 kinds of white space
/// apart and panics at one more, and some are taken by the grammar around the schemas.
const MOST_OPTIONS: usize = 200;

/// What is left of [`MOST_BYTES`] for the tools of one request, and the options and `multipleOf`
/// values they have.
pub(crate) struct Room {
    bytes: usize,
    options: HashSet<String>,
    pub(crate) remainders: crate::numbers::Remainders,
}

impl Room {
    pub(crate) fn new(tool_count: usize) -> Self {
        let words = if tool_count == 1 { "arguments" } else { "tools" };
        Self {
            bytes: MOST_BYTES,
            options: HashSet::new(),
            remainders: crate::numbers::Remainders::new(words),
        }
    }

    /// Counts the `x-guidance` options of a schema that is compiled on its own.
    pub(crate) fn note_options(&mut self, schema: &Json) -> Result<(), Error> {
        if let Some(options) = schema.get("x-guidance") {
            self.options.insert(serde_json::to_string(options).expect("a JSON value is JSON"));
        }
        if self.options.len() > MOST_OPTIONS {
            return Err(Error::Schema(format!(
                "the schemas of the tools have more than {MOST_OPTIONS} different `x-guidance` \
                 options"
            )));
        }
        Ok(())
    }

    fn take(&mut self, bytes: usize) -> Result<(), Error> {
        self.bytes = self.bytes.checked_sub(bytes).ok_or_else(|| {
            Error::Schema(format!(
                "the arguments of the tools refer to so many schemas that they take more than \
                 {} MiB together",
                MOST_BYTES >> 20
            ))
        })?;
        Ok(())
    }
}

/// What tells two places of a document apart: the schema, and the argument it stands in.
type Key = (*const Json, *const Json);

/// A schema and where it stands in its document.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Place<'a> {
    pub(crate) schema: &'a Json,
    /// The nearest schema with an address, this one or one around it, or the whole document:
    /// what `#` names here.
    base: &'a Json,
    /// The argument it stands in. An argument may have been a document of its own before it was
    /// put into the tool's schema, so a pointer that names nothing else is looked for there.
    argument: Option<&'a Json>,
    /// Whether it is written in draft 4, which calls the address `id`.
    draft_4: bool,
}

impl<'a> Place<'a> {
    pub(crate) fn key(self) -> Key {
        let argument = self.argument.map_or(std::ptr::null(), std::ptr::from_ref);
        (std::ptr::from_ref(self.schema), argument)
    }

    /// `schema`, which stands inside this place.
    pub(crate) fn inside(self, schema: &'a Json) -> Self {
        let draft_4 = dialect(schema).map_or(self.draft_4, |dialect| dialect == Dialect::Draft4);
        let base = if address(schema, draft_4).is_some() { schema } else { self.base };
        Self { schema, base, draft_4, ..self }
    }

    /// `schema`, an argument, which stands inside this place.
    pub(crate) fn argument(self, schema: &'a Json) -> Self {
        Self { argument: Some(schema), ..self.inside(schema) }
    }
}

/// The schemas of a document that have a name.
struct Names<'a> {
    /// The address of each schema that has one, and of the document.
    of: HashMap<*const Json, Uri<String>>,
    addresses: HashMap<String, Place<'a>>,
    /// By the schema with an address that they stand in.
    anchors: HashMap<(*const Json, &'a str), Place<'a>>,
}

/// The whole schema of a tool.
pub(crate) struct Document<'a> {
    root: Place<'a>,
    /// Collected at the first reference that is no pointer, which few schemas have.
    names: OnceCell<Names<'a>>,
    /// The references looked up so far, by the schema that `#` names and the argument.
    targets: RefCell<HashMap<(Key, &'a str), Option<Place<'a>>>>,
    /// The members of the objects with many that a pointer went through.
    wide: RefCell<HashMap<*const Json, HashMap<&'a str, &'a Json>>>,
    /// The kinds worked out so far of a place, at a depth (`crate::calls`).
    pub(crate) kinds: RefCell<HashMap<(Key, u8), u8>>,
}

impl<'a> Document<'a> {
    pub(crate) fn new(root: &'a Json) -> Self {
        Self {
            root: Place {
                schema: root,
                base: root,
                argument: None,
                draft_4: dialect(root) == Some(Dialect::Draft4),
            },
            names: OnceCell::new(),
            targets: RefCell::default(),
            wide: RefCell::default(),
            kinds: RefCell::default(),
        }
    }

    pub(crate) fn root(&self) -> Place<'a> {
        self.root
    }

    /// The place that the `$ref` of `place` names. `None` when it names nothing in the document.
    pub(crate) fn target(&self, reference: &'a str, place: Place<'a>) -> Option<Place<'a>> {
        let from = (Place { schema: place.base, ..place }.key(), reference);
        if let Some(known) = self.targets.borrow().get(&from) {
            return *known;
        }
        let target = self.look_up(reference, place);
        self.targets.borrow_mut().insert(from, target);
        target
    }

    fn look_up(&self, reference: &str, place: Place<'a>) -> Option<Place<'a>> {
        let (address, fragment) = reference.split_once('#').unwrap_or((reference, ""));
        let fragment = decoded(fragment);
        let base = if !address.is_empty() {
            *self.names().addresses.get(self.whole(address, place)?.as_str())?
        } else if std::ptr::eq(place.base, self.root.schema) {
            self.root
        } else {
            Place { schema: place.base, ..place }
        };
        let found = self.within(base, &fragment);
        if !address.is_empty() && !std::ptr::eq(base.schema, self.root.schema) {
            return found;
        }
        found
            .or_else(|| self.within(self.root, &fragment))
            .or_else(|| self.within(place.argument(place.argument?), &fragment))
    }

    /// The whole address that `address` is when a schema in `place` writes it.
    fn whole(&self, address: &str, place: Place<'a>) -> Option<Uri<String>> {
        let base = self.names().of.get(&std::ptr::from_ref(place.base))?;
        uri::resolve_against(&base.borrow(), address).ok()
    }

    /// What stands in a copy for a `reference` that names nothing in the document. It must not
    /// name a copy by chance. The engine refuses it, unless it is the address of a schema that
    /// the engine knows itself, such as a dialect of JSON Schema.
    fn elsewhere(&self, reference: &str, place: Place<'a>) -> String {
        let (address, fragment) = match reference.split_once('#') {
            Some((address, _)) => (address, &reference[address.len()..]),
            None => (reference, ""),
        };
        if !address.is_empty()
            && let Some(whole) = self.whole(address, place)
            && !self.names().addresses.contains_key(whole.as_str())
        {
            return format!("{whole}{fragment}");
        }
        let name = reference.strip_prefix("#/$defs/").unwrap_or(reference);
        format!("#/$defs/unknown/{}", name.replace('#', "/"))
    }

    /// What `fragment` names in the schema `base`, which has an address: that schema, a pointer
    /// into it or an anchor.
    fn within(&self, base: Place<'a>, fragment: &str) -> Option<Place<'a>> {
        if fragment.is_empty() {
            return Some(base);
        }
        let Some(pointer) = fragment.strip_prefix('/') else {
            let schema = std::ptr::from_ref(base.schema);
            return self.names().anchors.get(&(schema, fragment)).copied();
        };
        let mut place = base;
        let mut in_arguments = false;
        for (depth, token) in pointer.split('/').enumerate() {
            let schema = self.step(place.schema, token)?;
            place = if in_arguments { place.argument(schema) } else { place.inside(schema) };
            in_arguments =
                depth == 0 && token == "properties" && std::ptr::eq(base.schema, self.root.schema);
        }
        Some(place)
    }

    /// One step of a pointer from `schema`.
    fn step(&self, schema: &'a Json, token: &str) -> Option<&'a Json> {
        match schema {
            Json::Object(members) if members.len() > SCANNED => {
                let name = token.replace("~1", "/").replace("~0", "~");
                let mut wide = self.wide.borrow_mut();
                let by_name = wide.entry(schema).or_insert_with(|| {
                    members.iter().map(|(name, value)| (name.as_str(), value)).collect()
                });
                by_name.get(name.as_str()).copied()
            }
            _ => schema.pointer(&format!("/{token}")),
        }
    }

    fn names(&self) -> &Names<'a> {
        self.names.get_or_init(|| {
            let mut names =
                Names { of: HashMap::new(), addresses: HashMap::new(), anchors: HashMap::new() };
            let document = uri::from_str(DOCUMENT).expect("an address");
            names.of.insert(self.root.schema, document);
            names.addresses.insert(DOCUMENT.to_owned(), self.root);
            names.collect(self.root, self.root.schema);
            names
        })
    }

    /// The schema of an argument as a document of its own: every place its references reach is a
    /// definition of it, once, and the references name those. A reference that names nothing
    /// stays one that names nothing, for the engine to refuse.
    pub(crate) fn taken_out(&self, argument: Place<'a>, room: &mut Room) -> Result<Json, Error> {
        let reached = Reached::from(argument, self, room)?;
        let mut whole = reached.named(argument);
        let copies = reached.places.iter().map(|place| reached.copy(*place));
        let definitions: Vec<_> =
            copies.enumerate().map(|(number, copy)| (number.to_string(), copy)).collect();
        if !definitions.is_empty() {
            whole.insert("$defs", Json::Object(definitions));
        }
        Ok(whole)
    }
}

impl<'a> Names<'a> {
    /// The names in `place` and in every schema inside it. `around` is the nearest schema around
    /// it that has an address.
    fn collect(&mut self, place: Place<'a>, around: &'a Json) {
        if let Some(address) = address(place.schema, place.draft_4)
            && let Some(around) = self.of.get(&std::ptr::from_ref(around))
            && let Ok(whole) = uri::resolve_against(&around.borrow(), address)
        {
            self.addresses.entry(whole.as_str().to_owned()).or_insert(place);
            self.of.insert(place.schema, whole);
        }
        let name = |key: &str| place.schema.get(key).and_then(Json::as_str);
        // An anchor was written as an address of its own up to draft 7.
        let old =
            name(if place.draft_4 { "id" } else { "$id" }).and_then(|id| id.strip_prefix('#'));
        for anchor in [name("$anchor"), name("$dynamicAnchor"), old].into_iter().flatten() {
            self.anchors.entry((std::ptr::from_ref(place.base), anchor)).or_insert(place);
        }
        match place.schema {
            Json::Array(items) => {
                items.iter().for_each(|item| self.collect(place.inside(item), place.base));
            }
            Json::Object(members) => {
                for (key, value) in members {
                    match holds(key, value) {
                        Holds::Values | Holds::Notes => {}
                        Holds::Named(schemas) | Holds::Definitions(schemas) => {
                            for (_, schema) in schemas {
                                self.collect(place.inside(schema), place.base);
                            }
                        }
                        Holds::Schemas => self.collect(place.inside(value), place.base),
                    }
                }
            }
            _ => {}
        }
    }
}

/// The places that an argument reaches.
struct Reached<'d, 'a> {
    document: &'d Document<'a>,
    places: Vec<Place<'a>>,
    /// The number of each place: two spellings of a reference name one place.
    numbers: HashMap<*const Json, usize>,
    /// The schemas looked through, so that a place inside another is looked through once.
    seen: HashSet<*const Json>,
}

impl<'d, 'a> Reached<'d, 'a> {
    /// The places that `start` reaches, over any number of references.
    fn from(start: Place<'a>, document: &'d Document<'a>, room: &mut Room) -> Result<Self, Error> {
        let (places, numbers, seen) = (Vec::new(), HashMap::new(), HashSet::new());
        let mut reached = Self { document, places, numbers, seen };
        reached.follow(start, room)?;
        // A place may reach further ones, which come after it.
        let mut next = 0;
        while let Some(place) = reached.places.get(next).copied() {
            reached.follow(place, room)?;
            next += 1;
        }
        Ok(reached)
    }

    /// Collects the places that the references in `place` name, and takes the room of its copy.
    fn follow(&mut self, place: Place<'a>, room: &mut Room) -> Result<(), Error> {
        let members = match place.schema {
            Json::Object(members) => members,
            Json::Array(items) => {
                room.take(2 + items.len())?;
                return items.iter().try_for_each(|item| self.follow(place.inside(item), room));
            }
            value => return room.take(bytes(value)),
        };
        if !self.seen.insert(place.schema) {
            return Ok(());
        }
        room.take(2)?;
        for (key, value) in members {
            if matches!(holds(key, value), Holds::Notes) {
                continue;
            }
            room.take(key.len() + 4)?;
            match (key.as_str(), value) {
                ("$ref", Json::String(reference)) => {
                    room.take(bytes(value))?;
                    let Some(target) = self.document.target(reference, place) else {
                        room.take(self.document.elsewhere(reference, place).len())?;
                        continue;
                    };
                    let next = self.places.len();
                    if *self.numbers.entry(target.schema).or_insert(next) == next {
                        self.places.push(target);
                    }
                }
                _ => match holds(key, value) {
                    Holds::Values => room.take(bytes(value))?,
                    Holds::Definitions(_) | Holds::Notes => {}
                    Holds::Named(schemas) => {
                        for (name, schema) in schemas {
                            room.take(name.len() + 4)?;
                            self.follow(place.inside(schema), room)?;
                        }
                    }
                    Holds::Schemas => self.follow(place.inside(value), room)?,
                },
            }
        }
        Ok(())
    }

    /// `place` where another schema holds it: its copy, or a reference to it when it is one of
    /// the places. So nothing is written twice.
    fn named(&self, place: Place<'a>) -> Json {
        match (place.schema, self.numbers.get(&std::ptr::from_ref(place.schema))) {
            (Json::Object(_), Some(number)) => {
                Json::object([("$ref", Json::from(format!("#/$defs/{number}")))])
            }
            _ => self.copy(place),
        }
    }

    /// `place` with its references naming the copies.
    fn copy(&self, place: Place<'a>) -> Json {
        let members = match place.schema {
            Json::Object(members) => members,
            Json::Array(items) => {
                return Json::Array(
                    items.iter().map(|item| self.named(place.inside(item))).collect(),
                );
            }
            value => return value.clone(),
        };
        let mut copy = Vec::with_capacity(members.len());
        for (key, value) in members {
            let value = match (key.as_str(), value) {
                // The references in a copy name the copies, from the whole document on. So it has
                // no address, and no other name, which a reference to nothing could find.
                ("$id" | "id" | "$anchor" | "$dynamicAnchor", Json::String(_)) => continue,
                ("$schema", _) if dialect(place.schema).is_none() => continue,
                ("$schema", _) => value.clone(),
                ("$ref", Json::String(reference)) => Json::from(self.renamed(reference, place)),
                _ => match holds(key, value) {
                    Holds::Values => value.clone(),
                    // No reference names these any more.
                    Holds::Definitions(_) | Holds::Notes => continue,
                    Holds::Named(schemas) => Json::Object(
                        (schemas.iter())
                            .map(|(name, schema)| (name.clone(), self.named(place.inside(schema))))
                            .collect(),
                    ),
                    Holds::Schemas => self.named(place.inside(value)),
                },
            };
            copy.push((key.clone(), value));
        }
        Json::Object(copy)
    }

    /// The reference to the copy of what `reference` names.
    fn renamed(&self, reference: &'a str, place: Place<'a>) -> String {
        let target = self.document.target(reference, place);
        match target.and_then(|to| self.numbers.get(&std::ptr::from_ref(to.schema))) {
            Some(number) => format!("#/$defs/{number}"),
            None => self.document.elsewhere(reference, place),
        }
    }
}

/// What the member of a schema holds.
enum Holds<'a> {
    /// Schemas, or something that is looked through as if it held some.
    Schemas,
    /// Schemas by name. The keys are no keywords.
    Named(&'a [(String, Json)]),
    /// As [`Holds::Named`], for references alone.
    Definitions(&'a [(String, Json)]),
    /// Values, which hold no schemas.
    Values,
    /// What is said to readers alone: the grammar is the same without it.
    Notes,
}

fn holds<'a>(key: &str, value: &'a Json) -> Holds<'a> {
    match (key, value) {
        ("const" | "enum", _) => Holds::Values,
        ("title" | "description" | "$comment" | "default" | "examples" | "example", _) => {
            Holds::Notes
        }
        ("properties" | "patternProperties" | "dependentSchemas", Json::Object(schemas)) => {
            Holds::Named(schemas)
        }
        ("$defs" | "definitions", Json::Object(schemas)) => Holds::Definitions(schemas),
        _ => Holds::Schemas,
    }
}

/// A dialect that the engine knows.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Dialect {
    Draft4,
    Newer,
}

/// The dialect that `schema` names, if the engine knows it. It reads a schema that names another
/// as one of the newest.
fn dialect(schema: &Json) -> Option<Dialect> {
    match schema.get("$schema")?.as_str()?.trim_end_matches('#') {
        "http://json-schema.org/draft-04/schema" => Some(Dialect::Draft4),
        "http://json-schema.org/draft-06/schema"
        | "http://json-schema.org/draft-07/schema"
        | "https://json-schema.org/draft/2019-09/schema"
        | "https://json-schema.org/draft/2020-12/schema" => Some(Dialect::Newer),
        _ => None,
    }
}

/// The address a schema gives itself. One that cannot be read is none.
fn address(schema: &Json, draft_4: bool) -> Option<&str> {
    let id = (draft_4.then(|| schema.get("id")).flatten()).or_else(|| schema.get("$id"))?;
    let address = id.as_str()?.trim_end_matches('#');
    let is = !address.is_empty() && !address.starts_with('#') && UriRef::parse(address).is_ok();
    is.then_some(address)
}

/// About the bytes `value` takes as text.
fn bytes(value: &Json) -> usize {
    match value {
        Json::Null | Json::Bool(_) => 5,
        Json::Int(_) | Json::Uint(_) | Json::Float(_) => 8,
        Json::String(text) => text.len() + 2,
        Json::Array(items) => 2 + items.iter().map(|item| bytes(item) + 1).sum::<usize>(),
        Json::Object(members) => {
            2 + members.iter().map(|(key, value)| key.len() + 4 + bytes(value)).sum::<usize>()
        }
    }
}

/// A fragment without the escapes of a URI (`%20`). One that is no UTF-8 without them stays as
/// it is.
fn decoded(fragment: &str) -> Cow<'_, str> {
    if !fragment.contains('%') {
        return Cow::Borrowed(fragment);
    }
    let bytes = fragment.as_bytes();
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
    String::from_utf8(plain).map_or(Cow::Borrowed(fragment), Cow::Owned)
}
