//! The lists and mappings of the dialect.
//!
//! Every list and mapping a template meets is a [`List`] or a [`Mapping`], whether it came with
//! the request, stands in the template or was made by a filter. Each knows how deep the values in
//! it nest, so making one costs the same however much its items hold, and none is made that is
//! too deep to drop.
//!
//! A list also shares its items with the longer ones made from it: templates collect the
//! messages of a conversation one by one (`ns.messages = ns.messages + [message]`), and copying
//! the list for each would take the square of their number in time.

use std::sync::Arc;

use minijinja::value::{DynObject, Enumerator, Object, ObjectRepr, ValueKind};
use minijinja::{Error, Value};

use super::budget;
use super::functions::unsupported;

/// The items of a shared part.
const PART: usize = 64;

#[derive(Debug)]
struct List {
    /// The items the list began with.
    front: Arc<Vec<Value>>,
    /// Those added since, [`PART`] in each part.
    parts: Vec<Arc<Vec<Value>>>,
    /// The items behind them, fewer than [`PART`].
    rest: Vec<Value>,
    nesting: Nesting,
}

impl Object for List {
    fn repr(self: &Arc<Self>) -> ObjectRepr {
        ObjectRepr::Seq
    }

    fn get_value(self: &Arc<Self>, key: &Value) -> Option<Value> {
        let at = key.as_usize()?;
        let Some(at) = at.checked_sub(self.front.len()) else { return self.front.get(at).cloned() };
        match self.parts.get(at / PART) {
            Some(part) => part.get(at % PART).cloned(),
            None => self.rest.get(at - self.parts.len() * PART).cloned(),
        }
    }

    fn enumerate(self: &Arc<Self>) -> Enumerator {
        Enumerator::Seq(self.front.len() + self.parts.len() * PART + self.rest.len())
    }
}

/// A mapping of MiniJinja, which keeps its keys in the order they came in.
#[derive(Debug)]
struct Mapping {
    entries: DynObject,
    nesting: Nesting,
}

impl Object for Mapping {
    fn get_value(self: &Arc<Self>, key: &Value) -> Option<Value> {
        self.entries.get_value(key)
    }

    fn get_value_by_str(self: &Arc<Self>, key: &str) -> Option<Value> {
        self.entries.get_value_by_str(key)
    }

    fn enumerate(self: &Arc<Self>) -> Enumerator {
        self.entries.enumerate()
    }

    fn enumerator_len(self: &Arc<Self>) -> Option<usize> {
        self.entries.enumerator_len()
    }
}

/// A list the caller of a template gives it, which nothing is paid for.
pub(crate) fn given_list(items: Vec<Value>) -> Value {
    let nesting = Nesting::around(&items);
    Value::from_object(List { front: Arc::new(items), parts: vec![], rest: vec![], nesting })
}

/// A mapping the caller of a template gives it, which nothing is paid for.
pub(crate) fn given_mapping(entries: impl Iterator<Item = (Value, Value)>) -> Value {
    let mut nesting = Nesting::EMPTY;
    let entries: Value = entries.inspect(|(_, value)| nesting.add(value)).collect();
    let entries = entries.as_object().expect("a mapping is an object").clone();
    Value::from_object(Mapping { entries, nesting })
}

/// The list of `items`.
pub(super) fn list(items: Vec<Value>) -> Result<Value, Error> {
    budget::list(items.len())?;
    checked(given_list(items))
}

/// The mapping of `entries`, in which a later value of a key takes the place of an earlier one.
pub(super) fn mapping(entries: Vec<(Value, Value)>) -> Result<Value, Error> {
    budget::mapping(entries.len())?;
    for (key, _) in &entries {
        if !budget::key(key)? {
            return Err(unsupported(format!("such a {} as the key of a mapping", key.kind())));
        }
    }
    checked(given_mapping(entries.into_iter()))
}

/// The items of `a` and behind them those of `b`, both lists.
pub(super) fn joined(a: &Value, b: &Value) -> Result<Value, Error> {
    let Some(a) = a.downcast_object_ref::<List>() else {
        budget::items(a.len().unwrap_or(0))?;
        return joined(&list(a.try_iter()?.collect())?, b);
    };
    // The parts are shared, and a pointer each.
    budget::items(a.parts.len() / 2)?;
    budget::list(a.rest.len() + b.len().unwrap_or(0))?;
    let mut list = List {
        front: a.front.clone(),
        parts: a.parts.clone(),
        rest: a.rest.clone(),
        nesting: a.nesting,
    };
    for item in b.try_iter()? {
        list.nesting.add(&item);
        list.rest.push(item);
        if list.rest.len() == PART {
            list.parts.push(Arc::new(std::mem::take(&mut list.rest)));
        }
    }
    checked(Value::from_object(list))
}

/// `value`, a new list or mapping, if it does not nest too deeply.
fn checked(value: Value) -> Result<Value, Error> {
    budget::depth(Nesting::of(&value)?.depth)?;
    Ok(value)
}

/// How lists and mappings lie inside each other in a value.
#[derive(Clone, Copy, Debug)]
pub(super) struct Nesting {
    /// How many there are around the innermost value.
    depth: usize,
    /// Whether a namespace is among them.
    pub(super) namespace: bool,
    /// Whether an object is among them whose nesting is not known: `loop`, which holds the
    /// items beside the one the loop is at.
    unknown: bool,
}

impl Nesting {
    /// That of a list or a mapping with nothing in it.
    const EMPTY: Self = Self { depth: 1, namespace: false, unknown: false };

    fn around(items: &[Value]) -> Self {
        let mut nesting = Self::EMPTY;
        items.iter().for_each(|item| nesting.add(item));
        nesting
    }

    /// Makes this the nesting of a list or mapping that has got `item`.
    fn add(&mut self, item: &Value) {
        if item.as_object().is_some() {
            let item = Self::found(item);
            self.depth = self.depth.max(item.depth + 1);
            self.namespace |= item.namespace;
            self.unknown |= item.unknown;
        }
    }

    /// The nesting of `value`, or an error for one that no list, mapping or namespace may keep.
    pub(super) fn of(value: &Value) -> Result<Self, Error> {
        let nesting = Self::found(value);
        if nesting.unknown {
            return Err(unsupported("'loop' inside a list, a mapping or a namespace"));
        }
        Ok(nesting)
    }

    fn found(value: &Value) -> Self {
        if let Some(list) = value.downcast_object_ref::<List>() {
            return list.nesting;
        }
        if let Some(mapping) = value.downcast_object_ref::<Mapping>() {
            return mapping.nesting;
        }
        let Some(object) = value.as_object() else { return Self { depth: 0, ..Self::EMPTY } };
        let name = object.type_name();
        // What a namespace has now is not what it will have, and none of that holds a namespace.
        // The variables a macro has taken along are kept by the rendering, not by the macro.
        let namespace = name.ends_with("::Namespace");
        let known = namespace || name.ends_with("::Macro") || value.kind() == ValueKind::Plain;
        Self { depth: 1, namespace, unknown: !known }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_list_made_by_parts_has_the_items_in_order() {
        budget::start(budget::CONVERSATION);
        for first in [0, 1, 100] {
            let mut list = given_list((0..first).map(Value::from).collect());
            let mut earlier = vec![list.clone()];
            for i in first..first + 200 {
                list = joined(&list, &given_list(vec![Value::from(i)])).unwrap();
                earlier.push(list.clone());
            }
            // A list stays as it was when a longer one is made from it.
            for (i, list) in earlier.iter().enumerate() {
                let count = first + i;
                assert_eq!(list.len(), Some(count));
                assert!(list.try_iter().unwrap().eq((0..count).map(Value::from)));
                assert!(list.get_item_by_index(count).unwrap().is_undefined());
            }
            let both = joined(&earlier[100], &earlier[70]).unwrap();
            let numbers = (0..first + 100).chain(0..first + 70).map(Value::from);
            assert!(both.try_iter().unwrap().eq(numbers));
            assert_eq!(both, given_list(both.try_iter().unwrap().collect()));
        }
    }

    #[test]
    fn a_list_knows_how_deep_its_values_nest() {
        budget::start(budget::CONVERSATION);
        let depth = |value: &Value| Nesting::of(value).unwrap().depth;
        let one = given_list(vec![Value::from(1)]);
        let deep = given_list(vec![given_list(vec![one.clone()])]);
        let list = joined(&one, &deep).unwrap();
        assert_eq!((depth(&Value::from(1)), depth(&one), depth(&deep), depth(&list)), (0, 1, 3, 3));
        let map = mapping(vec![(Value::from("x"), list)]).unwrap();
        assert_eq!(depth(&map), 4);
        assert!(!Nesting::of(&map).unwrap().namespace);
        let namespace = minijinja::functions::namespace(None).unwrap();
        let holder = joined(&one, &given_list(vec![namespace])).unwrap();
        assert!(Nesting::of(&holder).unwrap().namespace);
        // An object nobody here made is refused, not taken for a flat one.
        assert!(Nesting::of(&given_list(vec![Value::from(vec![1])])).is_err());
    }
}
