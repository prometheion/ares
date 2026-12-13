//! The start of every step, the same in both pipelines: what the record of the step says of
//! the step before and of the pages, before any row of the model runs.
//!
//! [`settle`] runs it in one order for every part of every model:
//!
//! 1. **the commit** of the step before's draft windows: their accepted cells are settled in
//!    the tables of that step, and the recurrent state (and whatever else a pipeline keeps for
//!    a window) advances over the rows that count;
//! 2. **the pages the pool freed** give back what the K/V groups keep for them;
//! 3. **the page tables** as the conductor made them for this step;
//! 4. **the MTP block follows** the rows of the step before that count, in those tables (the
//!    tables of this step, which the conductor's device copy holds when it runs);
//! 5. **the copies of the prefix cache** (saves, page copies, restores), behind the commit and
//!    the following, which they read.
//!
//! A record without rows carries this alone (the saves that wait for a record when the engine
//! ends, #81). Each pipeline says what each point is on its part ([`Settle`]); the order is
//! this module's.

use ares_runtime::{ModelError, RecordView};

use crate::blocks::step;

/// The points of [`settle`] on one pipeline's part; `C` is what the part enqueues with (the
/// runtime's `StepContext`).
pub(crate) trait Settle<C> {
    /// The draft windows of the step before: the cells they accepted are settled in the
    /// tables of that step, and their commit is enqueued.
    fn commit(&mut self, cx: &C) -> Result<(), ModelError>;

    /// The pool freed `pages`.
    fn release(&mut self, pages: &[u32]);

    /// Entries `first..` of the page table of `slot` are now `entries`, as the conductor's
    /// device copy holds them when the step runs.
    fn update_table(
        &mut self,
        cx: &C,
        slot: u32,
        first: u32,
        entries: &[u32],
    ) -> Result<(), ModelError>;

    /// The MTP block follows the rows of the step before that count.
    fn follow(&mut self, cx: &C) -> Result<(), ModelError>;

    /// The copies of the prefix cache the record asks for.
    fn copies(&mut self, cx: &C) -> Result<(), ModelError>;
}

/// The start of the step of `record` on `part`, in the order of the module's documentation.
pub(crate) fn settle<C>(
    part: &mut impl Settle<C>,
    record: &RecordView<'_>,
    cx: &C,
) -> Result<(), ModelError> {
    part.commit(cx)?;
    let freed: Vec<u32> = (0..record.freed()).map(|i| record.freed_page(i)).collect();
    part.release(&freed);
    let mut entries = Vec::new();
    for (slot, first, range) in step::table_updates(record) {
        entries.clear();
        entries.extend(range.map(|k| record.entry(k)));
        part.update_table(cx, slot, first, &entries)?;
    }
    part.follow(cx)?;
    part.copies(cx)
}

#[cfg(test)]
mod tests {
    use ares_runtime::{RecordWriter, TableUpdate};

    use super::*;

    /// Writes down the points in the order they come.
    #[derive(Default)]
    struct Order(Vec<String>);

    impl Settle<()> for Order {
        fn commit(&mut self, _: &()) -> Result<(), ModelError> {
            self.0.push("commit".into());
            Ok(())
        }
        fn release(&mut self, pages: &[u32]) {
            self.0.push(format!("release {pages:?}"));
        }
        fn update_table(
            &mut self,
            _: &(),
            slot: u32,
            first: u32,
            entries: &[u32],
        ) -> Result<(), ModelError> {
            self.0.push(format!("table {slot} {first} {entries:?}"));
            Ok(())
        }
        fn follow(&mut self, _: &()) -> Result<(), ModelError> {
            self.0.push("follow".into());
            Ok(())
        }
        fn copies(&mut self, _: &()) -> Result<(), ModelError> {
            self.0.push("copies".into());
            Ok(())
        }
    }

    #[test]
    fn a_step_starts_with_the_commit_and_follows_in_the_tables_of_the_step() {
        let mut buf = vec![0u8; 1024];
        let mut w = RecordWriter::new(&mut buf, 5, 0, 0).unwrap();
        w.freed(&[7, 9]).unwrap();
        let updates = [
            TableUpdate { slot: 3, first: 1, count: 2 },
            TableUpdate { slot: 0, first: 0, count: 1 },
        ];
        w.updates(updates.into_iter(), [40, 41, 12].into_iter()).unwrap();
        let used = w.finish().unwrap();
        let record = RecordView::new(&buf[..used]).unwrap();
        let mut order = Order::default();
        settle(&mut order, &record, &()).unwrap();
        assert_eq!(
            order.0,
            [
                "commit",
                "release [7, 9]",
                "table 3 1 [40, 41]",
                "table 0 0 [12]",
                "follow",
                "copies"
            ]
        );
    }
}
