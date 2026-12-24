//! The lists that `+` makes.
//!
//! Templates collect the messages of a conversation one by one (`ns.messages = ns.messages +
//! [message]`). Copying the list for each would take the square of their number in time, and so
//! would looking at every item again to see how deep the values in it nest. A [`List`] shares
//! all but its last items with the list it was made from, and knows its depth.

use std::sync::Arc;

use minijinja::value::{Enumerator, Object, ObjectRepr, ValueKind};
use minijinja::{Error, Value};

use super::budget;

/// The items of a shared part.
const PART: usize = 64;

#[derive(Debug, Default)]
struct List {
    /// The items in front, [`PART`] in each part.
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
        match self.parts.get(at / PART) {
            Some(part) => part.get(at % PART).cloned(),
            None => self.rest.get(at - self.parts.len() * PART).cloned(),
        }
    }

    fn enumerate(self: &Arc<Self>) -> Enumerator {
        Enumerator::Seq(self.parts.len() * PART + self.rest.len())
    }
}

/// The items of `a` and behind them those of `b`, both lists.
pub(super) fn joined(a: &Value, b: &Value) -> Result<Value, Error> {
    let mut list = match a.downcast_object_ref::<List>() {
        Some(a) => {
            budget::items(a.parts.len() + a.rest.len())?;
            List { parts: a.parts.clone(), rest: a.rest.clone(), nesting: a.nesting }
        }
        None => {
            let mut list = List { nesting: Nesting::EMPTY_LIST, ..List::default() };
            list.append(a)?;
            list
        }
    };
    list.append(b)?;
    Ok(Value::from_object(list))
}

impl List {
    fn append(&mut self, items: &Value) -> Result<(), Error> {
        budget::items(items.len().unwrap_or(0))?;
        for item in items.try_iter()? {
            self.nesting = self.nesting.around(Nesting::of(&item)?);
            self.rest.push(item);
            if self.rest.len() == PART {
                self.parts.push(Arc::new(std::mem::take(&mut self.rest)));
            }
        }
        Ok(())
    }
}

/// How lists and mappings lie inside each other in a value.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Nesting {
    /// How many there are around the innermost value.
    pub(super) depth: usize,
    /// Whether a namespace is among them.
    pub(super) namespace: bool,
}

impl Nesting {
    const EMPTY_LIST: Self = Self { depth: 1, namespace: false };

    /// The nesting of a list or mapping that has this one, when it gets an item more.
    fn around(self, item: Self) -> Self {
        Self { depth: self.depth.max(item.depth + 1), namespace: self.namespace || item.namespace }
    }

    pub(super) fn of(value: &Value) -> Result<Self, Error> {
        Self::inside(value, 0)
    }

    /// The nesting of `value`, which `outer` lists and mappings lie around.
    fn inside(value: &Value, outer: usize) -> Result<Self, Error> {
        let Some(object) = value.as_object() else { return Ok(Self::default()) };
        if let Some(list) = value.downcast_object_ref::<List>() {
            return Ok(list.nesting);
        }
        let mut nesting =
            Self { namespace: object.type_name().ends_with("::Namespace"), ..Self::EMPTY_LIST };
        if nesting.namespace {
            // What it has now is not what it will have.
            return Ok(nesting);
        }
        budget::depth(outer)?;
        let is_map = value.kind() == ValueKind::Map;
        for item in value.try_iter()? {
            budget::visit()?;
            let item = if is_map { value.get_item(&item)? } else { item };
            nesting = nesting.around(Self::inside(&item, outer + 1)?);
        }
        Ok(nesting)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_list_made_by_parts_has_the_items_in_order() {
        budget::start(budget::CONVERSATION);
        let mut list = Value::from(Vec::<Value>::new());
        let mut earlier = Vec::new();
        for i in 0..200 {
            list = joined(&list, &Value::from(vec![i])).unwrap();
            earlier.push(list.clone());
        }
        // A list stays as it was when a longer one is made from it.
        for (i, list) in earlier.iter().enumerate() {
            assert_eq!(list.len(), Some(i + 1));
            assert!(list.try_iter().unwrap().eq((0..=i).map(Value::from)));
            assert_eq!(list.get_item_by_index(i).unwrap(), Value::from(i));
            assert!(list.get_item_by_index(i + 1).unwrap().is_undefined());
        }
        let both = joined(&earlier[99], &earlier[69]).unwrap();
        assert!(both.try_iter().unwrap().eq((0..100).chain(0..70).map(Value::from)));
        assert_eq!(both, both.try_iter().unwrap().collect::<Value>());
    }

    #[test]
    fn a_list_knows_how_deep_its_values_nest() {
        budget::start(budget::CONVERSATION);
        let one = Value::from(vec![1]);
        let deep = Value::from(vec![Value::from(vec![one.clone()])]);
        let list = joined(&one, &deep).unwrap();
        assert_eq!((Nesting::of(&deep).unwrap().depth, Nesting::of(&list).unwrap().depth), (3, 3));
        let map = Value::from_iter([("x", list)]);
        assert_eq!(Nesting::of(&map).unwrap().depth, 4);
        let namespace = minijinja::functions::namespace(None).unwrap();
        assert!(!Nesting::of(&map).unwrap().namespace);
        let holder = joined(&one, &Value::from(vec![namespace])).unwrap();
        assert!(Nesting::of(&holder).unwrap().namespace);
    }
}
