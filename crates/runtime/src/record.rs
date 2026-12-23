//! The step record: everything that varies from step to step, in one buffer.
//!
//! Kernels do not take the rows of a step as arguments. The conductor writes
//! them into one page-locked buffer, each device gets that buffer with one
//! copy, and launches carry only pointers into it and sizes. So a step of any
//! shape costs the same number of copies and the same launches.
//!
//! The record starts with what the layer kernels of `ares-cuda` read
//! (`kernels/layer_step.cuh`, the layout of [`ares_cuda::StepRecord`]): a
//! header of counts and byte offsets, then the segments, the tokens, the
//! positions and the rows whose logits are wanted. A device pointer to the
//! record is therefore the `step` argument of those kernels. What only the
//! runtime and the models read follows, found through a second header.
//!
//! Layout, little-endian `u32` words, every array at a multiple of 16 bytes:
//!
//! | section | words | content |
//! | --- | --- | --- |
//! | kernel header | 8 | rows, segments, wanted rows, byte offset of the tree table (0 without one), byte offsets of segments, tokens, positions, wanted rows |
//! | runtime header | 40 | magic, step number, counts of runs, updates, entries, commits, copies, corrections, masks and freed pages, byte offsets of the sections below, the longest segment, the longest commit, the words of a mask, the record's flags (1: drafts only, 2: the paused step is given up), the rows of the row worth and its offset, the image runs and their offset, the milliseconds a step that pauses may run before it pauses (0: no bound), what the engine had been asked when the conductor last took its commands (the low 32 bits), the count and the offset of the saves inside the step, the count and the offset of the scores, two words unused |
//! | segments | 8 each | first row, rows, sequence slot, accepted rows, first position, flags (1: direct, 2: the model's own drafts, 4: replay, 8: draft tree), the drafter of a window whose drafts the model makes, the rows of a prompt segment after it up to its next exact-state anchor (a checkpoint or the prompt's end; 0: none or at its end; see [`RecordView::segment_rows_to_anchor`]) |
//! | tokens | 1 per row | |
//! | positions | 4 per row | the rotary position: time, height, width, extra; `(p, p, p, 0)` for text at rotary position `p` (see [Images](#images)) |
//! | row extras | 3 per row | sequence slot, context, cell (the row's place in its sequence) |
//! | tree table | 2 per row | for a tree segment's row (one segment of the newest token and every node, parents before children): its parent row (`-1` for the newest token) and its traversal step word (`node + (restore << 16) + (save << 24)`); header word 3 names the table |
//! | wanted rows | 1 each | the rows whose logits are wanted, in order |
//! | runs | 2 each | first row, number of rows: the wanted rows as ranges |
//! | sampler rows | 32 each | how each wanted row is picked ([`SampleRow`]), in the order of the wanted rows |
//! | corrections | 4 each | the logit corrections of the wanted rows ([`Entry`]); a sampler row names its own |
//! | masks | mask words each | the sets of tokens the wanted rows may pick, a bit per token; a sampler row names its own |
//! | commit record | 8 + 8 each | a kernel header and the segments of the last step whose rows were drafts, with the rows that were accepted; a tree segment's first reserved word names its accepted path rows (a byte offset from the commit record), root first |
//! | updates | 3 each | sequence slot, first page-table entry, number of entries |
//! | entries | 1 each | page-table entries, for the updates in order |
//! | state copies | 3 each | 0 save or 1 restore, sequence slot, checkpoint place |
//! | saves inside the step | 3 each | sequence slot, checkpoint place, position: the slot's state when its rows have reached the position, which lies inside the step's rows of the slot |
//! | page copies | 3 each | page to copy from, page to copy to, cells to copy |
//! | freed pages | 1 each | pages the pool freed since the last record |
//! | draft bars | 16 + 1 each | for the windows whose drafts the model makes: the chance of a draft by its probability (16 ranges, `f32`), then for every draft row of those windows, in the order of the segments, the reach its chain needs for that link to be made (`f32`) |
//! | row worth | 1 per row | what each row is worth in milliseconds (`f32`): for a row of a window past its first, the chance that the window's drafts up to the row's own are all accepted times the milliseconds a token costs; 0 for every other row |
//! | image runs | 3 each | first row, rows, first row of the image stage: the rows whose values the host staged, in order |
//! | scores | 2 each | a wanted row (its place among the wanted rows) and a token: the logits the step reads back besides the picks, in order ([`StepOutput::scores`](crate::StepOutput)) |
//! | lora scales | one f32 per adapter per row | the scale each row applies to each loaded adapter, in the adapters' order (none when the model has no adapters) |
//!
//! A segment is **direct** when all of its rows are certain to be accepted (a
//! slice of a prompt, a generation row without drafts): the recurrent kernels
//! then write the sequence's state themselves. The rows of any other segment
//! leave recurrent state untouched, and the next step carries, in its commit
//! record, how many of them were accepted. The commit record is itself in the
//! kernels' layout, so its device address is the `step` argument of the commit
//! kernels.
//!
//! A window whose drafts the model makes itself (flag 2 of its segment) has
//! no tokens for its draft rows when the record is written: one of the model's
//! drafters makes them (word 6 of the segment names which, as its place in
//! [`Model::drafters`](crate::Model::drafters) plus one), and the host reads
//! them back.
//!
//! A **tree** segment (flag 8) is one window verifying a selected tree: row 0
//! is the newest token and the following rows are the selected nodes best
//! first. Its rows' cells are temporary; the tree table names each row's parent
//! row and its depth-first traversal step word, and the commit record carries
//! the accepted path's source rows (`Commit::path`) for the canonical cells.
//!
//! # A step that only drafts
//!
//! A round in which some sequences take the model's own drafts is two
//! records. The first is **drafts only** (flag 1 of the record): its segments
//! are the windows whose drafts the model makes, as long as the conductor
//! asks the chains to be at most, with the sampler rows their links pick
//! with (link `j` with the sampler row of the window's row `j`) and the draft
//! bars. The model makes the chains and nothing else: no row of the model
//! runs, no logits are made, nothing is picked, and no window is left for the
//! next record to commit. What the record carries besides (the commit of the
//! step before, the copies, the page tables, the freed pages) is carried out
//! as in any record. The drafts come back with their probabilities
//! ([`StepOutput::drafts`](crate::StepOutput)). The second record is the
//! round itself, with every window's drafts as tokens: the conductor has
//! chosen how many rows of each chain to verify by what the drafter said of
//! them, and the rows of the drafts it did not take are not in the step.
//!
//! # The prefix cache
//!
//! A prompt that starts from cached pages carries three more things.
//!
//! - A **replay** segment (flag 4, always direct too): rows of a prompt whose
//!   cells are cached already. They rebuild the recurrent state: each row
//!   attends the cells of its own sequence, its own cell included, and appends
//!   nothing to the pages, which other sequences read. They have no logits
//!   wanted. A segment is replay or it is not; the conductor never puts
//!   replay rows and rows that append in one segment, nor two segments of one
//!   slot in one step.
//! - **State copies**: a *save* copies the recurrent state of a slot into a
//!   checkpoint place, a *restore* copies a place into the slot. A place is
//!   a number below the budget of checkpoints; the model's device part holds
//!   that many places.
//! - **Page copies**: the first `cells` cells of page `from` go into page
//!   `to`, for every part of the state that lives in pages. This is the copy
//!   on write of a shared, partly used page ([`ares_state::CopyOnWrite`]).
//!
//! **The order on a device** is: the commit of the step before (its record
//! is this one's commit record), the saves, the page copies, the restores, the
//! rows. The saves come after the commit because a save names the position the
//! committed rows reached; they come before everything that writes a slot, so
//! that a slot a finished request left may be taken by the next request in
//! the very record that saves the state it left; the restores come before
//! the rows that read the restored state. The conductor never restores a place
//! that a later save of the same record overwrites, and a restore may read
//! a place that an earlier save of the same record wrote.
//!
//! **Freed pages** tell a device that keeps state of its own for a page (a
//! second pool of exact K/V entries, for the formats with a tile mean) that the
//! page is gone: it gives that state back before the record's copies and rows,
//! which may use the page again. The list is complete: every page that is free
//! when a record is written and was not when the one before it was written is
//! named, at most [`FREED_PER_RECORD`] of them (the rest follow in the next
//! records), and a page that has an owner again is not named.
//!
//! **Draft bars** let a drafter that makes its links one after the other end a
//! chain where one more link is not expected to pay (`ares_sched::need`): the
//! reach of a chain is the product of the chances of the drafts it has made,
//! each read from the table by the probability the drafter gave it, and link
//! `j` is made while the reach is at least the bar of its row. Link 0 has no
//! bar. A link that is not made comes back as `u32::MAX`
//! ([`StepOutput::drafts`](crate::StepOutput)). A record without the section,
//! and a drafter that cannot stop, make every link.
//!
//! **Scores** name logits a step hands back as they are: the logit of a token
//! at a wanted row, before the sampler touches it. A decision reads the labels
//! of its options this way at the last row of each question's prompt (see
//! "Decisions" in `docs/dev/architecture/sequence-state.md`). A wanted row
//! names at most 256 tokens, the most options of a question.
//!
//! **Row worth** says what each draft row of a step is worth, for a model that
//! may leave such a row without something it would have to wait for (an expert
//! in no tier but the file): row `k` of a window counts only when the drafts
//! before it were right, so leaving it loses the tokens of row `k` and of the
//! rows after it, the sum of their worth. A record without the section leaves
//! no row.
//!
//! # Images
//!
//! The rows of an image's cells are not token embeddings: the image tower
//! computed them, and the conductor copies them into the executor's image
//! stage (page-locked memory beside the record, `f32` rows of the model's
//! width) for the step that runs them. An **image run** says that rows
//! `row..row + rows` of the step take stage rows `stage..stage + rows` in
//! place of the rows their tokens gather (the token of such a row is the
//! image's pad token). Only the device that embeds the step's rows reads the
//! stage.
//!
//! A row's **cell** is its place in its sequence (the page table's index);
//! its **rotary position** is what the rotary kernels read, four numbers.
//! For text they are one number, the cell less what the images before it
//! took (an image of `nx x ny` rows advances the rotary position by
//! `max(nx, ny)`); the rows of an image at rotary position `p` have
//! `(p, p + j / nx, p + j % nx, 0)` for its row `j`, as llama.cpp's `mtmd`
//! places Qwen3-VL's images. A sequence without images has the two equal.
//!
//! The *context* is a number the host derives from the sequence's tokens up to
//! and including the row's token. A real model has no use for it (attention
//! reads the sequence's pages); the synthetic model has no attention kernel,
//! so this is how a row's result comes to depend on its whole sequence.

use std::ops::Range;

use ares_cuda::{Segment, StepDims};
use ares_sampler::{ENTRIES_PER_ROW, Entry, SampleParams, SampleRow, TokenMask};

const MAGIC: u32 = 0x5354_4550;
/// Bytes of the kernels' header.
const KERNEL_HEADER: usize = 32;
/// Words of both headers, a multiple of four so the segments start at a multiple of 16 bytes.
const HEADER_WORDS: usize = 48;
/// Bytes of both headers.
const HEADERS: usize = HEADER_WORDS * 4;
const SEG_BYTES: usize = 32;
const FLAG_DIRECT: u32 = 1;
/// The rows after the first take the tokens the model drafts itself.
const FLAG_OWN_DRAFTS: u32 = 2;
/// The rows rebuild recurrent state from cached cells and append nothing.
const FLAG_REPLAY: u32 = 4;
/// One draft tree segment: the newest token's row and its selected nodes best
/// first, the accepted path committed at its canonical cells.
const FLAG_TREE: u32 = 8;
/// A segment of a commit record: its accepted rows are certain and the kernels
/// that pool blocks or settle keys run over them (the indexer does, on a tree).
const FLAG_COMMIT: u32 = 16;

// Word indices in the runtime header.
const H_MAGIC: usize = 8;
const H_STEP: usize = 9;
const H_RUNS: usize = 10;
const H_UPDATES: usize = 11;
const H_ENTRIES: usize = 12;
const H_COMMITS: usize = 13;
const H_OFF_EXTRA: usize = 14;
const H_OFF_RUNS: usize = 15;
const H_OFF_COMMIT: usize = 16;
const H_OFF_UPDATES: usize = 17;
const H_OFF_ENTRIES: usize = 18;
const H_MAX_SEG_ROWS: usize = 19;
const H_MAX_COMMIT_ROWS: usize = 20;
const H_OFF_SAMPLERS: usize = 21;
const H_STATE_COPIES: usize = 22;
const H_OFF_STATE_COPIES: usize = 23;
const H_PAGE_COPIES: usize = 24;
const H_OFF_PAGE_COPIES: usize = 25;
const H_CORRECTIONS: usize = 26;
const H_OFF_CORRECTIONS: usize = 27;
const H_MASKS: usize = 28;
const H_OFF_MASKS: usize = 29;
const H_MASK_WORDS: usize = 30;
const H_FREED: usize = 31;
const H_OFF_FREED: usize = 32;
const H_BARS: usize = 33;
const H_OFF_BARS: usize = 34;
const H_FLAGS: usize = 35;
const H_WORTH: usize = 36;
const H_OFF_WORTH: usize = 37;
const H_IMAGES: usize = 38;
const H_OFF_IMAGES: usize = 39;
const H_PAUSE_MS: usize = 40;
const H_ASKED: usize = 41;
const H_INNER: usize = 42;
const H_OFF_INNER: usize = 43;
const H_SCORES: usize = 44;
const H_OFF_SCORES: usize = 45;
const H_LORA_COUNT: usize = 46;
const H_OFF_LORA: usize = 47;
/// The record's step makes the chains of its own-draft windows and nothing
/// else.
const RECORD_DRAFTS_ONLY: u32 = 1;
/// The step a model paused before this record is given up.
const RECORD_GIVE_UP: u32 = 2;
/// The ranges of the table of chances at the head of the draft bars.
const BAR_CHANCES: usize = ares_sched::CONFIDENCE_BINS;

/// The most freed pages one record names.
pub const FREED_PER_RECORD: usize = 1024;

/// The most tokens whose logits one wanted row hands back
/// ([`RecordWriter::scores`]): the most options a question has.
pub const SCORES_PER_ROW: usize = ares_api::MAX_OPTIONS;

/// One row of a step: a token of a sequence at a position.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Row {
    /// The sequence's slot, which indexes its page table on the devices.
    pub slot: u32,
    /// The row's cell: its place in the sequence.
    pub position: u32,
    pub token: u32,
    /// See the module documentation.
    pub context: u32,
}

/// A change to a sequence's page table on the devices: entries
/// `first..first + count` of its table are the next `count` entries.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TableUpdate {
    pub slot: u32,
    pub first: u32,
    pub count: u32,
}

/// What a state copy does.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StateCopyKind {
    /// The slot's recurrent state goes into the place.
    Save,
    /// The place goes into the slot's recurrent state.
    Restore,
}

/// A copy of the recurrent state of the sequence in `slot` to or from a
/// checkpoint place; see the module documentation for where it runs in a step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StateCopy {
    pub kind: StateCopyKind,
    pub slot: u32,
    pub place: u32,
}

/// Rows `row..row + rows` of a step take the values of the image stage's
/// rows `stage..stage + rows` (see "Images" in the module `record`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImageRun {
    pub row: u32,
    pub rows: u32,
    pub stage: u32,
}

/// A save of a slot's state at a position its rows reach inside the step (a model that
/// reads a long prompt layer by layer saves each layer's state as it goes past it), not
/// before the step as a [`StateCopy`] does.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InnerSave {
    pub slot: u32,
    pub place: u32,
    pub position: u32,
}

/// The first `cells` cells of page `from` go into page `to`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PageCopy {
    pub from: u32,
    pub to: u32,
    pub cells: u32,
}

/// The outcome of a draft window of the step before: of the rows
/// `row0..row0 + rows` that step ran for the sequence in `slot`, the first
/// `accepted` are committed to its recurrent state.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Commit {
    pub row0: u32,
    pub rows: u32,
    pub slot: u32,
    pub accepted: u32,
    /// The cell of the window's first row (canonical, not the temporary cell of a
    /// tree row).
    pub position: u32,
    /// The segment is one draft tree.
    pub tree: bool,
    /// For a tree: the step rows of the accepted path, root first. Empty
    /// only when the tree accepted its root row alone.
    pub path: Vec<u32>,
}

fn align(n: usize) -> usize {
    n.next_multiple_of(16)
}

/// The bytes the record can take at most, for buffer sizes: a step of up to
/// `max_rows` rows of at most `max_slots` sequences, of which `wanted` rows
/// at most have their logits wanted, with a vocabulary of `vocab` tokens.
pub fn max_bytes(max_rows: u32, max_slots: u32, wanted: u32, vocab: u32, loras: u32) -> usize {
    let (rows, slots) = (max_rows as usize, max_slots as usize);
    let wanted = (wanted as usize).min(rows);
    // A segment and a commit per sequence at worst, a run per wanted row; a
    // step creates at most one page per row and re-dirties at most one entry
    // per sequence, and a sequence has at most one update. A slot has at most
    // a save at a position it reached, a save of the state it ends with and
    // the restore of the sequence that takes it next, between two records; a
    // sequence copies at most one page. Every wanted row may have the most
    // corrections and a mask. A save inside the step lies on a page boundary of
    // 16 cells or more.
    let segments = slots.min(rows.max(1));
    let bytes = HEADERS
        + SEG_BYTES * segments
        + rows * (4 + 16 + 12)
        + wanted * (4 + 8 + SampleRow::BYTES + ENTRIES_PER_ROW * Entry::BYTES)
        + wanted * TokenMask::words_for(vocab) * 4
        + KERNEL_HEADER
        + SEG_BYTES * slots
        + slots * 12
        + (rows + 2 * slots) * 4
        + slots * 3 * 12
        + segments * 12
        + 16 * 8
        + FREED_PER_RECORD * 4
        + (BAR_CHANCES + rows) * 4
        + rows * 4
        + rows * 12
        + rows * 8
        + rows * 4
        + slots * 16
        + (rows / 16 + slots) * 12
        + wanted * SCORES_PER_ROW * 8
        + align(rows * loras as usize * 4);
    bytes.next_multiple_of(256)
}

/// The chance that a draft is accepted, by the range of the probability its
/// drafter gave it (the ranges of [`ares_sched::Confidence`]).
pub type DraftChances = [f32; BAR_CHANCES];

/// The chance of a draft of probability `p` by `chances`.
pub fn draft_chance(chances: &DraftChances, p: f32) -> f32 {
    chances[ares_sched::Confidence::bin(p)]
}

/// The record does not fit its buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[error("the step record does not fit its {capacity}-byte buffer")]
pub struct RecordFull {
    pub capacity: usize,
}

/// Writes a record into a buffer: the segments with their rows, then the
/// runs, the commits, the updates and the entries, in that order.
#[derive(Debug)]
pub struct RecordWriter<'a> {
    buf: &'a mut [u8],
    n_segs: u32,
    n_rows: u32,
    segs_written: u32,
    rows_written: u32,
    off_tokens: usize,
    off_pos: usize,
    off_extra: usize,
    off_tree: usize,
    /// The end of what is written after the row arrays.
    end: usize,
    header: [u32; HEADER_WORDS],
}

impl<'a> RecordWriter<'a> {
    /// Starts a record of `n_segs` segments with `n_rows` rows in all,
    /// including the tree table.
    pub fn new(buf: &'a mut [u8], step: u64, n_segs: u32, n_rows: u32) -> Result<Self, RecordFull> {
        Self::new_with_trees(buf, step, n_segs, n_rows, true)
    }

    /// Starts a record; the tree table is laid out only when `trees` is set,
    /// and header word 3 names it (0 without one).
    pub fn new_with_trees(
        buf: &'a mut [u8],
        step: u64,
        n_segs: u32,
        n_rows: u32,
        trees: bool,
    ) -> Result<Self, RecordFull> {
        let off_segs = HEADERS;
        let off_tokens = align(off_segs + n_segs as usize * SEG_BYTES);
        let off_pos = align(off_tokens + n_rows as usize * 4);
        let off_extra = align(off_pos + n_rows as usize * 16);
        let row_end = align(off_extra + n_rows as usize * 12);
        let off_tree = if trees { row_end } else { 0 };
        let end = if trees { align(row_end + n_rows as usize * 8) } else { row_end };
        if end > buf.len() {
            return Err(RecordFull { capacity: buf.len() });
        }
        let mut header = [0u32; HEADER_WORDS];
        header[0] = n_rows;
        header[1] = n_segs;
        header[4] = off_segs as u32;
        header[5] = off_tokens as u32;
        header[6] = off_pos as u32;
        // The fourth header word (reserved by the layer kernels) names the tree
        // table, when one is written.
        header[3] = off_tree as u32;
        header[7] = end as u32;
        header[H_MAGIC] = MAGIC;
        header[H_STEP] = step as u32;
        header[H_OFF_EXTRA] = off_extra as u32;
        for h in [
            H_OFF_RUNS,
            H_OFF_SAMPLERS,
            H_OFF_COMMIT,
            H_OFF_UPDATES,
            H_OFF_ENTRIES,
            H_OFF_STATE_COPIES,
            H_OFF_PAGE_COPIES,
            H_OFF_CORRECTIONS,
            H_OFF_MASKS,
            H_OFF_FREED,
            H_OFF_BARS,
            H_OFF_WORTH,
            H_OFF_IMAGES,
            H_OFF_INNER,
        ] {
            header[h] = end as u32;
        }
        Ok(Self {
            buf,
            n_segs,
            n_rows,
            segs_written: 0,
            rows_written: 0,
            off_tokens,
            off_pos,
            off_extra,
            off_tree,
            end,
            header,
        })
    }

    fn put(&mut self, at: usize, words: &[u32]) -> Result<(), RecordFull> {
        let capacity = self.buf.len();
        let dst = self.buf.get_mut(at..at + words.len() * 4).ok_or(RecordFull { capacity })?;
        for (chunk, word) in dst.as_chunks_mut::<4>().0.iter_mut().zip(words) {
            chunk.copy_from_slice(&word.to_le_bytes());
        }
        Ok(())
    }

    /// The next segment: `rows` consecutive positions of the sequence in
    /// `slot` from `position`. Its rows follow with [`RecordWriter::row`].
    pub fn segment(
        &mut self,
        slot: u32,
        position: u32,
        rows: u32,
        direct: bool,
    ) -> Result<(), RecordFull> {
        assert!(self.segs_written < self.n_segs, "more segments than the record was started for");
        let at = HEADERS + self.segs_written as usize * SEG_BYTES;
        let row0 = self.rows_written;
        let flags = if direct { FLAG_DIRECT } else { 0 };
        self.put(at, &[row0, rows, slot, rows, position, flags, 0, 0])?;
        self.segs_written += 1;
        self.header[H_MAX_SEG_ROWS] = self.header[H_MAX_SEG_ROWS].max(rows);
        Ok(())
    }

    /// Sets how many rows of the segment's prompt come after this segment
    /// before the next position whose state must be exact (a prompt-cache
    /// checkpoint or the prompt's end). `0` puts the anchor at the segment's
    /// end; a model that does not read it ignores it.
    pub fn segment_rows_to_anchor(&mut self, rows: u32) -> Result<(), RecordFull> {
        assert!(self.segs_written > 0, "a segment was written");
        let at = HEADERS + (self.segs_written as usize - 1) * SEG_BYTES + 28;
        self.put(at, &[rows])
    }

    /// Marks the segment written last as one draft tree.
    pub fn tree(&mut self) -> Result<(), RecordFull> {
        assert!(self.segs_written > 0, "a segment was written");
        let at = HEADERS + (self.segs_written as usize - 1) * SEG_BYTES + 20;
        let capacity = self.buf.len();
        let word = self.buf.get_mut(at..at + 4).ok_or(RecordFull { capacity })?;
        let flags = u32::from_le_bytes([word[0], word[1], word[2], word[3]]) | FLAG_TREE;
        word.copy_from_slice(&flags.to_le_bytes());
        Ok(())
    }

    /// Writes the tree table rows of a tree segment starting at `first_row`:
    /// the parent row of every row of the segment and the traversal step word
    /// of every traversal position (see `tree_steps`).
    pub fn tree_rows(
        &mut self,
        first_row: u32,
        parents: &[i32],
        steps: &[u32],
    ) -> Result<(), RecordFull> {
        assert_eq!(parents.len(), steps.len(), "a parent and a step per tree row");
        assert!(self.off_tree != 0, "the record has no tree table");
        let capacity = self.buf.len();
        for (i, (&parent, &step)) in parents.iter().zip(steps).enumerate() {
            let at = self.off_tree + (first_row as usize + i) * 8;
            let words = [parent as u32, step];
            let dst = self.buf.get_mut(at..at + 8).ok_or(RecordFull { capacity })?;
            for (chunk, word) in dst.as_chunks_mut::<4>().0.iter_mut().zip(words) {
                chunk.copy_from_slice(&word.to_le_bytes());
            }
        }
        Ok(())
    }

    /// Marks the segment written last as a window whose draft rows take the
    /// tokens the model's drafter `drafter` makes (its id: its place in
    /// [`Model::drafters`](crate::Model::drafters) plus one): their tokens in
    /// this record are placeholders.
    pub fn model_drafts(&mut self, drafter: u32) -> Result<(), RecordFull> {
        assert!(self.segs_written > 0, "a segment was written");
        assert!(drafter > 0, "drafter 0 is the n-gram drafter, whose drafts are tokens");
        let at = HEADERS + (self.segs_written as usize - 1) * SEG_BYTES + 20;
        let capacity = self.buf.len();
        let words = self.buf.get_mut(at..at + 8).ok_or(RecordFull { capacity })?;
        let flags = u32::from_le_bytes([words[0], words[1], words[2], words[3]]) | FLAG_OWN_DRAFTS;
        words[..4].copy_from_slice(&flags.to_le_bytes());
        words[4..].copy_from_slice(&drafter.to_le_bytes());
        Ok(())
    }

    /// Makes the record a step that only drafts: the model makes the chains of
    /// its windows whose drafts it makes itself, and runs no row.
    pub fn drafts_only(&mut self) {
        self.header[H_FLAGS] |= RECORD_DRAFTS_ONLY;
    }

    /// The step may run for `ms` milliseconds before a model that runs it in pieces pauses
    /// it between two of them ([`StepOutput::paused`](crate::StepOutput)); 0: as long as it
    /// takes. A model pauses it in any case when the engine is asked something meanwhile.
    pub fn pause_after(&mut self, ms: u32) {
        self.header[H_PAUSE_MS] = ms;
    }

    /// Says that the step the model paused last is given up: it will not be run again (its
    /// sequence ended), and what the model keeps for it goes.
    pub fn give_up_paused(&mut self) {
        self.header[H_FLAGS] |= RECORD_GIVE_UP;
    }

    /// What the engine had been asked when the conductor last took its commands (the count
    /// of [`StepContext::asks`](crate::StepContext), its low 32 bits): a model that pauses
    /// a step does so when the count has moved past it.
    pub fn asked(&mut self, asked: u32) {
        self.header[H_ASKED] = asked;
    }

    /// Marks the segment written last as a replay: its rows rebuild recurrent
    /// state from cells that are cached already and append nothing. A replay
    /// is direct.
    pub fn replay(&mut self) -> Result<(), RecordFull> {
        assert!(self.segs_written > 0, "a segment was written");
        let at = HEADERS + (self.segs_written as usize - 1) * SEG_BYTES + 20;
        let capacity = self.buf.len();
        let word = self.buf.get_mut(at..at + 4).ok_or(RecordFull { capacity })?;
        let flags =
            u32::from_le_bytes([word[0], word[1], word[2], word[3]]) | FLAG_REPLAY | FLAG_DIRECT;
        word.copy_from_slice(&flags.to_le_bytes());
        Ok(())
    }

    /// The next row of the segment being written, at the rotary position of
    /// its cell: text in a sequence without images.
    pub fn row(&mut self, row: Row) -> Result<(), RecordFull> {
        let p = row.position;
        self.row_at(row, [p, p, p])
    }

    /// The next row of the segment being written, at the rotary position
    /// `(time, height, width)` (see "Images" in the module `record`).
    pub fn row_at(&mut self, row: Row, rotary: [u32; 3]) -> Result<(), RecordFull> {
        assert!(self.rows_written < self.n_rows, "more rows than the record was started for");
        let i = self.rows_written as usize;
        let [t, h, w] = rotary;
        self.put(self.off_tokens + i * 4, &[row.token])?;
        self.put(self.off_pos + i * 16, &[t, h, w, 0])?;
        self.put(self.off_extra + i * 12, &[row.slot, row.context, row.position])?;
        self.rows_written += 1;
        Ok(())
    }

    /// The rows that take staged rows of the image stage, in order.
    pub fn images(&mut self, runs: &[ImageRun]) -> Result<(), RecordFull> {
        let off = self.end;
        let words: Vec<u32> = runs.iter().flat_map(|r| [r.row, r.rows, r.stage]).collect();
        self.put(off, &words)?;
        self.header[H_IMAGES] = runs.len() as u32;
        self.header[H_OFF_IMAGES] = off as u32;
        self.end = align(off + words.len() * 4);
        Ok(())
    }

    /// The logits the step hands back besides the picks: `(wanted row,
    /// token)`, the wanted row by its place among the wanted rows, in the
    /// order they come back. At most 256 for one wanted row (the most options of a
    /// question).
    pub fn scores(&mut self, scores: &[(u32, u32)]) -> Result<(), RecordFull> {
        let off = self.end;
        let words: Vec<u32> = scores.iter().flat_map(|&(row, token)| [row, token]).collect();
        self.put(off, &words)?;
        self.header[H_SCORES] = scores.len() as u32;
        self.header[H_OFF_SCORES] = off as u32;
        self.end = align(off + words.len() * 4);
        Ok(())
    }

    /// The per-row LoRA scales: `adapters` values for each of the record's rows, row after
    /// row, in the order the rows were written.
    pub fn lora_scales(&mut self, adapters: u32, scales: &[f32]) -> Result<(), RecordFull> {
        if adapters == 0 {
            return Ok(());
        }
        assert_eq!(
            scales.len(),
            self.n_rows as usize * adapters as usize,
            "one scale per adapter and row"
        );
        let off = self.end;
        let words: Vec<u32> = scales.iter().map(|scale| scale.to_bits()).collect();
        self.put(off, &words)?;
        self.header[H_LORA_COUNT] = adapters;
        self.header[H_OFF_LORA] = off as u32;
        self.end = align(off + words.len() * 4);
        Ok(())
    }

    /// The rows whose logits are wanted, as ranges `(first row, rows)` in
    /// order.
    pub fn runs(&mut self, runs: &[(u32, u32)]) -> Result<(), RecordFull> {
        let off_out = self.end;
        let mut at = off_out;
        let mut picked = 0;
        for &(first, count) in runs {
            for row in first..first + count {
                self.put(at, &[row])?;
                at += 4;
            }
            picked += count;
        }
        let off_runs = align(at);
        at = off_runs;
        for &(first, count) in runs {
            self.put(at, &[first, count])?;
            at += 8;
        }
        self.header[2] = picked;
        self.header[7] = off_out as u32;
        self.header[H_RUNS] = runs.len() as u32;
        self.header[H_OFF_RUNS] = off_runs as u32;
        // Every wanted row takes the most probable token until
        // `RecordWriter::samplers` says otherwise.
        let off_samplers = align(at);
        let greedy = SampleParams::GREEDY.row(0).to_bytes();
        let capacity = self.buf.len();
        at = off_samplers;
        for _ in 0..picked {
            self.buf
                .get_mut(at..at + SampleRow::BYTES)
                .ok_or(RecordFull { capacity })?
                .copy_from_slice(&greedy);
            at += SampleRow::BYTES;
        }
        self.header[H_OFF_SAMPLERS] = off_samplers as u32;
        self.end = align(at);
        Ok(())
    }

    /// How each wanted row is picked, in the order of the wanted rows; after
    /// [`RecordWriter::runs`]. Rows this is not called for take the most
    /// probable token.
    pub fn samplers(
        &mut self,
        rows: impl IntoIterator<Item = SampleRow>,
    ) -> Result<(), RecordFull> {
        let picked = self.header[2] as usize;
        let mut at = self.header[H_OFF_SAMPLERS] as usize;
        let capacity = self.buf.len();
        for (i, row) in rows.into_iter().enumerate() {
            assert!(i < picked, "more sampler rows than wanted rows");
            self.buf
                .get_mut(at..at + SampleRow::BYTES)
                .ok_or(RecordFull { capacity })?
                .copy_from_slice(&row.to_bytes());
            at += SampleRow::BYTES;
        }
        Ok(())
    }

    /// The logit corrections of the wanted rows, one list after the other: a
    /// sampler row names its own as a range of these.
    pub fn corrections(&mut self, entries: &[Entry]) -> Result<(), RecordFull> {
        let off = self.end;
        let mut at = off;
        let capacity = self.buf.len();
        for entry in entries {
            self.buf
                .get_mut(at..at + Entry::BYTES)
                .ok_or(RecordFull { capacity })?
                .copy_from_slice(&entry.to_bytes());
            at += Entry::BYTES;
        }
        self.header[H_CORRECTIONS] = entries.len() as u32;
        self.header[H_OFF_CORRECTIONS] = off as u32;
        self.end = align(at);
        Ok(())
    }

    /// The masks of the wanted rows: `words` words each, a bit per token; a
    /// sampler row names its own by its number here.
    pub fn masks(&mut self, masks: &[u32], words: usize) -> Result<(), RecordFull> {
        let off = self.end;
        let capacity = self.buf.len();
        let dst = self.buf.get_mut(off..off + masks.len() * 4).ok_or(RecordFull { capacity })?;
        for (chunk, word) in dst.as_chunks_mut::<4>().0.iter_mut().zip(masks) {
            *chunk = word.to_le_bytes();
        }
        self.header[H_MASKS] = masks.len().checked_div(words).unwrap_or(0) as u32;
        self.header[H_MASK_WORDS] = words as u32;
        self.header[H_OFF_MASKS] = off as u32;
        self.end = align(off + masks.len() * 4);
        Ok(())
    }

    /// The outcomes of the draft windows of the step before.
    pub fn commits(&mut self, commits: &[Commit]) -> Result<(), RecordFull> {
        if commits.is_empty() {
            return Ok(());
        }
        let off = self.end;
        let mut longest = 0;
        self.put(off, &[0, commits.len() as u32, 0, 0, KERNEL_HEADER as u32, 0, 0, 0])?;
        let mut path_at = align(off + KERNEL_HEADER + commits.len() * SEG_BYTES);
        let mut paths = Vec::new();
        for c in commits {
            assert!(
                !c.tree
                    || (c.path.is_empty() && c.accepted <= 1)
                    || c.path.len() == c.accepted as usize,
                "a tree commit path has one row per accepted row"
            );
            let reserved0 = if c.tree && !c.path.is_empty() {
                let at = path_at;
                self.put(path_at, &c.path)?;
                path_at = align(path_at + c.path.len() * 4);
                (at - off) as u32
            } else {
                0
            };
            paths.push(reserved0);
            longest = longest.max(c.rows);
        }
        let mut at = off + KERNEL_HEADER;
        for (c, &reserved0) in commits.iter().zip(&paths) {
            self.put(
                at,
                &[
                    c.row0,
                    c.rows,
                    c.slot,
                    c.accepted.min(c.rows),
                    c.position,
                    FLAG_COMMIT | if c.tree { FLAG_TREE } else { 0 },
                    reserved0,
                    0,
                ],
            )?;
            at += SEG_BYTES;
        }
        self.header[H_COMMITS] = commits.len() as u32;
        self.header[H_OFF_COMMIT] = off as u32;
        self.header[H_MAX_COMMIT_ROWS] = longest;
        self.end = align(path_at.max(at));
        Ok(())
    }

    /// The changes to the page tables: every update, then the entries of all
    /// updates in order.
    pub fn updates(
        &mut self,
        updates: impl Iterator<Item = TableUpdate>,
        entries: impl Iterator<Item = u32>,
    ) -> Result<(), RecordFull> {
        let off_updates = self.end;
        let mut at = off_updates;
        let mut n_updates = 0;
        for u in updates {
            self.put(at, &[u.slot, u.first, u.count])?;
            at += 12;
            n_updates += 1;
        }
        let off_entries = align(at);
        at = off_entries;
        let mut n_entries = 0;
        for e in entries {
            self.put(at, &[e])?;
            at += 4;
            n_entries += 1;
        }
        self.header[H_UPDATES] = n_updates;
        self.header[H_ENTRIES] = n_entries;
        self.header[H_OFF_UPDATES] = off_updates as u32;
        self.header[H_OFF_ENTRIES] = off_entries as u32;
        self.end = align(at);
        Ok(())
    }

    /// The copies of recurrent state and of pages that run before the rows of
    /// this step, in the order the module documentation gives.
    pub fn copies(&mut self, states: &[StateCopy], pages: &[PageCopy]) -> Result<(), RecordFull> {
        let off_states = self.end;
        let mut at = off_states;
        for copy in states {
            let kind = match copy.kind {
                StateCopyKind::Save => 0,
                StateCopyKind::Restore => 1,
            };
            self.put(at, &[kind, copy.slot, copy.place])?;
            at += 12;
        }
        let off_pages = align(at);
        at = off_pages;
        for copy in pages {
            self.put(at, &[copy.from, copy.to, copy.cells])?;
            at += 12;
        }
        self.header[H_STATE_COPIES] = states.len() as u32;
        self.header[H_OFF_STATE_COPIES] = off_states as u32;
        self.header[H_PAGE_COPIES] = pages.len() as u32;
        self.header[H_OFF_PAGE_COPIES] = off_pages as u32;
        self.end = align(at);
        Ok(())
    }

    /// The saves of slots' state at positions inside the step's rows ([`InnerSave`]), for a
    /// model that takes them ([`Model::saves_inside_steps`](crate::Model::saves_inside_steps)).
    pub fn inner_saves(&mut self, saves: &[InnerSave]) -> Result<(), RecordFull> {
        let off = self.end;
        let mut at = off;
        for save in saves {
            self.put(at, &[save.slot, save.place, save.position])?;
            at += 12;
        }
        self.header[H_INNER] = saves.len() as u32;
        self.header[H_OFF_INNER] = off as u32;
        self.end = align(at);
        Ok(())
    }

    /// The pages the pool freed since the last record.
    ///
    /// # Panics
    ///
    /// Panics with more than [`FREED_PER_RECORD`] pages.
    pub fn freed(&mut self, pages: &[u32]) -> Result<(), RecordFull> {
        assert!(pages.len() <= FREED_PER_RECORD, "{} freed pages in one record", pages.len());
        let off = self.end;
        self.put(off, pages)?;
        self.header[H_FREED] = pages.len() as u32;
        self.header[H_OFF_FREED] = off as u32;
        self.end = align(off + pages.len() * 4);
        Ok(())
    }

    /// The draft bars: the chance of a draft by its probability, and for
    /// every draft row of the windows whose drafts the model makes, in the
    /// order of the segments, the reach its chain needs for that link.
    pub fn draft_bars(
        &mut self,
        chances: &[f32; BAR_CHANCES],
        needs: &[f32],
    ) -> Result<(), RecordFull> {
        let off = self.end;
        let words: Vec<u32> = chances.iter().chain(needs).map(|value| value.to_bits()).collect();
        self.put(off, &words)?;
        self.header[H_BARS] = needs.len() as u32;
        self.header[H_OFF_BARS] = off as u32;
        self.end = align(off + words.len() * 4);
        Ok(())
    }

    /// What every row of the step is worth in milliseconds, a value per row
    /// (see the module documentation).
    pub fn row_worth(&mut self, worth: &[f32]) -> Result<(), RecordFull> {
        let off = self.end;
        let words: Vec<u32> = worth.iter().map(|value| value.to_bits()).collect();
        self.put(off, &words)?;
        self.header[H_WORTH] = worth.len() as u32;
        self.header[H_OFF_WORTH] = off as u32;
        self.end = align(off + words.len() * 4);
        Ok(())
    }

    /// Writes the headers and returns the bytes used, a multiple of 16 so the
    /// copy is a whole number of the device's transfer units.
    pub fn finish(mut self) -> Result<usize, RecordFull> {
        assert_eq!(self.segs_written, self.n_segs, "every segment of the record is written");
        assert_eq!(self.rows_written, self.n_rows, "every row of the record is written");
        let header = self.header;
        self.put(0, &header)?;
        // Padding words keep whatever the last step left there; nothing reads
        // them, because every section is counted in the headers.
        Ok(self.end)
    }
}

/// Why bytes are not a record.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum RecordError {
    #[error("the buffer is too short for a record header")]
    Short,
    #[error("the buffer does not start with a step record")]
    BadMagic,
    #[error("the header counts more than the buffer holds")]
    Truncated,
}

/// Reads a record.
#[derive(Clone, Copy, Debug)]
pub struct RecordView<'a> {
    bytes: &'a [u8],
    header: [u32; HEADER_WORDS],
}

impl<'a> RecordView<'a> {
    pub fn new(bytes: &'a [u8]) -> Result<Self, RecordError> {
        if bytes.len() < HEADERS {
            return Err(RecordError::Short);
        }
        let mut header = [0u32; HEADER_WORDS];
        for (slot, chunk) in header.iter_mut().zip(bytes.as_chunks::<4>().0) {
            *slot = u32::from_le_bytes(*chunk);
        }
        if header[H_MAGIC] != MAGIC {
            return Err(RecordError::BadMagic);
        }
        let view = Self { bytes, header };
        let (rows, segs) = (header[0] as usize, header[1] as usize);
        let tree_end = if header[3] != 0 { header[3] as usize + rows * 8 } else { 0 };
        let ends = [
            tree_end,
            header[4] as usize + segs * SEG_BYTES,
            header[5] as usize + rows * 4,
            header[6] as usize + rows * 16,
            header[7] as usize + header[2] as usize * 4,
            header[H_OFF_EXTRA] as usize + rows * 12,
            header[H_OFF_RUNS] as usize + header[H_RUNS] as usize * 8,
            header[H_OFF_SAMPLERS] as usize + header[2] as usize * SampleRow::BYTES,
            header[H_OFF_COMMIT] as usize
                + if header[H_COMMITS] > 0 {
                    KERNEL_HEADER + header[H_COMMITS] as usize * SEG_BYTES
                } else {
                    0
                },
            header[H_OFF_UPDATES] as usize + header[H_UPDATES] as usize * 12,
            header[H_OFF_ENTRIES] as usize + header[H_ENTRIES] as usize * 4,
            header[H_OFF_STATE_COPIES] as usize + header[H_STATE_COPIES] as usize * 12,
            header[H_OFF_PAGE_COPIES] as usize + header[H_PAGE_COPIES] as usize * 12,
            header[H_OFF_CORRECTIONS] as usize + header[H_CORRECTIONS] as usize * Entry::BYTES,
            header[H_OFF_MASKS] as usize
                + header[H_MASKS] as usize * header[H_MASK_WORDS] as usize * 4,
            header[H_OFF_FREED] as usize + header[H_FREED] as usize * 4,
            header[H_OFF_BARS] as usize
                + if header[H_BARS] > 0 { (BAR_CHANCES + header[H_BARS] as usize) * 4 } else { 0 },
            header[H_OFF_WORTH] as usize + header[H_WORTH] as usize * 4,
            header[H_OFF_IMAGES] as usize + header[H_IMAGES] as usize * 12,
            header[H_OFF_INNER] as usize + header[H_INNER] as usize * 12,
            header[H_OFF_LORA] as usize + header[H_LORA_COUNT] as usize * rows * 4,
        ];
        if ends.iter().any(|end| *end > bytes.len()) {
            return Err(RecordError::Truncated);
        }
        Ok(view)
    }

    fn word(&self, byte: usize) -> u32 {
        u32::from_le_bytes(self.bytes[byte..byte + 4].try_into().expect("4 bytes"))
    }

    /// Overwrites the token and the context of row `row` in the bytes of a
    /// record, as the device's draft chain overwrites the tokens of the draft
    /// rows of a window before the model's blocks read them. For an executor
    /// that stands in for a device.
    pub fn set_row_inputs(bytes: &mut [u8], row: u32, token: u32, context: u32) {
        let word = |bytes: &[u8], at: usize| {
            u32::from_le_bytes(bytes[at..at + 4].try_into().expect("4 bytes")) as usize
        };
        let (tokens, extra) = (word(bytes, 5 * 4), word(bytes, H_OFF_EXTRA * 4));
        let (at_token, at_context) = (tokens + row as usize * 4, extra + row as usize * 12 + 4);
        bytes[at_token..at_token + 4].copy_from_slice(&token.to_le_bytes());
        bytes[at_context..at_context + 4].copy_from_slice(&context.to_le_bytes());
    }

    /// The bytes of the record.
    pub fn bytes(&self) -> &'a [u8] {
        self.bytes
    }

    /// Overwrites the first cell of segment `segment` in the bytes of a record. For a test
    /// that hands a model a record whose sequence is not where the model has it, as a
    /// conductor that lost track of the sequence would write it (#291).
    pub fn set_segment_start(bytes: &mut [u8], segment: u32, pos0: i32) {
        let segments = u32::from_le_bytes(bytes[16..20].try_into().expect("4 bytes")) as usize;
        let at = segments + segment as usize * SEG_BYTES + 16;
        bytes[at..at + 4].copy_from_slice(&pos0.to_le_bytes());
    }

    /// The low 32 bits of the step number.
    pub fn step(&self) -> u32 {
        self.header[H_STEP]
    }

    pub fn rows(&self) -> u32 {
        self.header[0]
    }

    pub fn segments(&self) -> u32 {
        self.header[1]
    }

    pub fn runs(&self) -> u32 {
        self.header[H_RUNS]
    }

    pub fn updates(&self) -> u32 {
        self.header[H_UPDATES]
    }

    pub fn entries(&self) -> u32 {
        self.header[H_ENTRIES]
    }

    /// The number of rows whose logits are wanted (the sum of the runs).
    pub fn picked_rows(&self) -> u32 {
        self.header[2]
    }

    /// The sizes the layer kernels' grids follow from.
    pub fn dims(&self) -> StepDims {
        StepDims {
            n_rows: self.header[0],
            n_segs: self.header[1],
            max_seg_rows: self.header[H_MAX_SEG_ROWS],
            n_out: self.header[2],
        }
    }

    fn segment_at(&self, at: usize) -> (Segment, u32) {
        let segment = Segment {
            row0: self.word(at),
            n_rows: self.word(at + 4),
            slot: self.word(at + 8),
            pos0: self.word(at + 16) as i32,
            direct: self.word(at + 20) & FLAG_DIRECT != 0,
        };
        (segment, self.word(at + 12))
    }

    /// Segment `i` of the step.
    pub fn segment(&self, i: u32) -> Segment {
        assert!(i < self.segments(), "segment {i} of {}", self.segments());
        self.segment_at(self.header[4] as usize + i as usize * SEG_BYTES).0
    }

    /// The prompt rows of segment `i` that come after it before the next
    /// position whose state must be exact (a checkpoint or the prompt's end):
    /// `0` when the segment ends there or carries no hint.
    pub fn segment_rows_to_anchor(&self, i: u32) -> u32 {
        assert!(i < self.segments(), "segment {i} of {}", self.segments());
        self.word(self.header[4] as usize + i as usize * SEG_BYTES + 28)
    }

    /// Whether segment `i` is a window whose draft rows take the tokens the
    /// model drafts itself.
    pub fn model_drafts(&self, i: u32) -> bool {
        self.drafter(i).is_some()
    }

    /// The model's drafter that makes the drafts of segment `i` (its id: its
    /// place in [`Model::drafters`](crate::Model::drafters) plus one), or
    /// `None` for a segment whose draft rows carry their tokens.
    pub fn drafter(&self, i: u32) -> Option<u32> {
        assert!(i < self.segments(), "segment {i} of {}", self.segments());
        let at = self.header[4] as usize + i as usize * SEG_BYTES;
        (self.word(at + 20) & FLAG_OWN_DRAFTS != 0).then(|| self.word(at + 24))
    }

    /// Whether the step only drafts: it makes the chains of its windows whose
    /// drafts the model makes itself, and no row runs (see the module).
    pub fn drafts_only(&self) -> bool {
        self.header[H_FLAGS] & RECORD_DRAFTS_ONLY != 0
    }

    /// The milliseconds the step may run before a model that runs it in pieces pauses it;
    /// 0 for no bound.
    pub fn pause_after(&self) -> u32 {
        self.header[H_PAUSE_MS]
    }

    /// Whether the step the model paused last is given up.
    pub fn gives_up_paused(&self) -> bool {
        self.header[H_FLAGS] & RECORD_GIVE_UP != 0
    }

    /// What the engine had been asked when the conductor took its commands for the step
    /// (the low 32 bits of [`StepContext::asks`](crate::StepContext)).
    pub fn asked(&self) -> u32 {
        self.header[H_ASKED]
    }

    /// Whether segment `i` is a replay: its rows rebuild recurrent state from
    /// cached cells and append nothing.
    pub fn replay(&self, i: u32) -> bool {
        assert!(i < self.segments(), "segment {i} of {}", self.segments());
        self.word(self.header[4] as usize + i as usize * SEG_BYTES + 20) & FLAG_REPLAY != 0
    }

    /// The byte offset of the token array (a u32 per row) in the record.
    pub fn tokens_offset(&self) -> u64 {
        u64::from(self.header[5])
    }

    /// The byte offset of the sampler rows ([`SampleRow::BYTES`] bytes per
    /// wanted row) in the record.
    pub fn samplers_offset(&self) -> u64 {
        u64::from(self.header[H_OFF_SAMPLERS])
    }

    /// How wanted row `i` (in the order of the runs) is picked.
    pub fn sampler(&self, i: u32) -> SampleRow {
        assert!(i < self.picked_rows(), "wanted row {i} of {}", self.picked_rows());
        let at = self.header[H_OFF_SAMPLERS] as usize + i as usize * SampleRow::BYTES;
        SampleRow::from_bytes(self.bytes[at..at + SampleRow::BYTES].try_into().expect("a row"))
    }

    /// The byte offset of the corrections ([`Entry::BYTES`] bytes each) in
    /// the record.
    pub fn corrections_offset(&self) -> u64 {
        u64::from(self.header[H_OFF_CORRECTIONS])
    }

    /// The number of corrections of all rows.
    pub fn corrections(&self) -> u32 {
        self.header[H_CORRECTIONS]
    }

    /// Correction `i` of the record.
    pub fn correction(&self, i: u32) -> Entry {
        assert!(i < self.corrections(), "correction {i} of {}", self.corrections());
        let at = self.header[H_OFF_CORRECTIONS] as usize + i as usize * Entry::BYTES;
        let f = |k: usize| f32::from_bits(self.word(at + 4 * k));
        Entry { token: self.word(at), bias: f(1), rep: f(2), sub: f(3) }
    }

    /// The byte offset of the masks in the record.
    pub fn masks_offset(&self) -> u64 {
        u64::from(self.header[H_OFF_MASKS])
    }

    /// The number of masks, and the words of each.
    pub fn masks(&self) -> (u32, u32) {
        (self.header[H_MASKS], self.header[H_MASK_WORDS])
    }

    /// Word `word` of mask `slot`.
    pub fn mask_word(&self, slot: u32, word: u32) -> u32 {
        let (count, words) = self.masks();
        assert!(slot < count && word < words, "word {word} of mask {slot} ({count} of {words})");
        self.word(
            self.header[H_OFF_MASKS] as usize
                + (slot as usize * words as usize + word as usize) * 4,
        )
    }

    pub fn row(&self, i: u32) -> Row {
        assert!(i < self.rows(), "row {i} of {}", self.rows());
        let i = i as usize;
        let extra = self.header[H_OFF_EXTRA] as usize + i * 12;
        Row {
            slot: self.word(extra),
            position: self.word(extra + 8),
            token: self.word(self.header[5] as usize + i * 4),
            context: self.word(extra + 4),
        }
    }

    /// The rotary position of row `i`: time, height, width and extra.
    pub fn rotary(&self, i: u32) -> [u32; 4] {
        assert!(i < self.rows(), "row {i} of {}", self.rows());
        let at = self.header[6] as usize + i as usize * 16;
        [self.word(at), self.word(at + 4), self.word(at + 8), self.word(at + 12)]
    }

    /// The number of image runs: rows that take staged rows of the image
    /// stage.
    pub fn image_runs(&self) -> u32 {
        self.header[H_IMAGES]
    }

    /// Image run `i`, in the order of the rows.
    pub fn image_run(&self, i: u32) -> ImageRun {
        assert!(i < self.image_runs(), "image run {i} of {}", self.image_runs());
        let at = self.header[H_OFF_IMAGES] as usize + i as usize * 12;
        ImageRun { row: self.word(at), rows: self.word(at + 4), stage: self.word(at + 8) }
    }

    /// The logits the step hands back besides the picks
    /// ([`RecordWriter::scores`]).
    pub fn scores(&self) -> u32 {
        self.header[H_SCORES]
    }

    /// Score `i`: the wanted row (its place among the wanted rows) and the
    /// token.
    pub fn score(&self, i: u32) -> (u32, u32) {
        assert!(i < self.scores(), "score {i} of {}", self.scores());
        let at = self.header[H_OFF_SCORES] as usize + i as usize * 8;
        (self.word(at), self.word(at + 4))
    }

    /// The byte offset of the scores in the record: pairs of words, the
    /// wanted row and the token, for a kernel that reads them from the
    /// device's copy.
    pub fn scores_offset(&self) -> usize {
        self.header[H_OFF_SCORES] as usize
    }

    /// The LoRA section of the record: the byte offset of the per-row scales and the number of
    /// adapters each row names, or `None` when the record carries none.
    pub fn lora_section(&self) -> Option<(usize, u32)> {
        let count = self.header[H_LORA_COUNT];
        (count > 0).then(|| (self.header[H_OFF_LORA] as usize, count))
    }

    /// The scale of row `row` for adapter `adapter`.
    pub fn lora_scale(&self, row: u32, adapter: u32) -> Option<f32> {
        let (at, count) = self.lora_section()?;
        if row >= self.rows() || adapter >= count {
            return None;
        }
        let i = at + (row as usize * count as usize + adapter as usize) * 4;
        Some(f32::from_bits(self.word(i)))
    }

    /// Which adapters have a non-zero scale on any row of this step. An adapter not named here
    /// is skipped by the device's low-rank kernels.
    pub fn lora_active(&self) -> Vec<bool> {
        let Some((_, count)) = self.lora_section() else { return Vec::new() };
        let mut active = vec![false; count as usize];
        for row in 0..self.rows() {
            for (adapter, slot) in active.iter_mut().enumerate() {
                if self.lora_scale(row, adapter as u32) != Some(0.0) {
                    *slot = true;
                }
            }
        }
        active
    }

    /// `(first row, rows)` of run `i`.
    pub fn run(&self, i: u32) -> (u32, u32) {
        assert!(i < self.runs(), "run {i} of {}", self.runs());
        let at = self.header[H_OFF_RUNS] as usize + i as usize * 8;
        (self.word(at), self.word(at + 4))
    }

    /// The number of draft windows of the step before whose outcome this
    /// record carries.
    pub fn commits(&self) -> u32 {
        self.header[H_COMMITS]
    }

    /// Outcome `i` of the step before.
    pub fn commit(&self, i: u32) -> Commit {
        assert!(i < self.commits(), "commit {i} of {}", self.commits());
        let at = self.header[H_OFF_COMMIT] as usize + KERNEL_HEADER + i as usize * SEG_BYTES;
        let (segment, accepted) = self.segment_at(at);
        let tree = self.word(at + 20) & FLAG_TREE != 0;
        let reserved0 = self.word(at + 24) as usize;
        let mut path = Vec::new();
        if tree && reserved0 != 0 {
            let base = self.header[H_OFF_COMMIT] as usize + reserved0;
            for t in 0..accepted as usize {
                path.push(self.word(base + t * 4));
            }
        }
        Commit {
            row0: segment.row0,
            rows: segment.n_rows,
            slot: segment.slot,
            accepted,
            position: self.word(at + 16),
            tree,
            path,
        }
    }

    /// The parent row of row `i` in a tree segment (`-1` for the root). Rows
    /// outside tree segments, and every row of a record without a tree table,
    /// have 0.
    pub fn tree_parent(&self, i: u32) -> i32 {
        if self.header[3] == 0 {
            return 0;
        }
        let at = self.header[3] as usize + i as usize * 8;
        self.word(at) as i32
    }

    /// The traversal step word of row `i` in a tree segment (0 without a
    /// tree table).
    pub fn tree_step(&self, i: u32) -> u32 {
        if self.header[3] == 0 {
            return 0;
        }
        let at = self.header[3] as usize + i as usize * 8 + 4;
        self.word(at)
    }

    /// Whether segment `i` is one draft tree.
    pub fn tree(&self, i: u32) -> bool {
        assert!(i < self.segments(), "segment {i} of {}", self.segments());
        self.word(self.header[4] as usize + i as usize * SEG_BYTES + 20) & FLAG_TREE != 0
    }

    /// The commit record, when the step before had draft windows: its byte
    /// offset in the record (its device address is the `step` argument of the
    /// commit kernels) and the sizes of its launch.
    pub fn commit_record(&self) -> Option<(u64, StepDims)> {
        (self.commits() > 0).then(|| {
            (
                u64::from(self.header[H_OFF_COMMIT]),
                StepDims {
                    n_rows: 0,
                    n_segs: self.commits(),
                    max_seg_rows: self.header[H_MAX_COMMIT_ROWS],
                    n_out: 0,
                },
            )
        })
    }

    /// The number of copies of recurrent state this step starts with.
    pub fn state_copies(&self) -> u32 {
        self.header[H_STATE_COPIES]
    }

    /// State copy `i`, in the order they run.
    pub fn state_copy(&self, i: u32) -> StateCopy {
        assert!(i < self.state_copies(), "state copy {i} of {}", self.state_copies());
        let at = self.header[H_OFF_STATE_COPIES] as usize + i as usize * 12;
        let kind = match self.word(at) {
            0 => StateCopyKind::Save,
            _ => StateCopyKind::Restore,
        };
        StateCopy { kind, slot: self.word(at + 4), place: self.word(at + 8) }
    }

    /// The number of saves inside the step.
    pub fn inner_saves(&self) -> u32 {
        self.header[H_INNER]
    }

    /// Save inside the step `i`, by position.
    pub fn inner_save(&self, i: u32) -> InnerSave {
        assert!(i < self.inner_saves(), "save inside the step {i} of {}", self.inner_saves());
        let at = self.header[H_OFF_INNER] as usize + i as usize * 12;
        InnerSave { slot: self.word(at), place: self.word(at + 4), position: self.word(at + 8) }
    }

    /// The number of page copies this step starts with.
    pub fn page_copies(&self) -> u32 {
        self.header[H_PAGE_COPIES]
    }

    /// Page copy `i`, in the order they run.
    pub fn page_copy(&self, i: u32) -> PageCopy {
        assert!(i < self.page_copies(), "page copy {i} of {}", self.page_copies());
        let at = self.header[H_OFF_PAGE_COPIES] as usize + i as usize * 12;
        PageCopy { from: self.word(at), to: self.word(at + 4), cells: self.word(at + 8) }
    }

    /// The number of draft bars: one per draft row of the windows whose
    /// drafts the model makes, or none.
    pub fn draft_bars(&self) -> u32 {
        self.header[H_BARS]
    }

    /// The reach the chain of draft row `i` (counted over the windows whose
    /// drafts the model makes, in the order of the segments) needs for that
    /// link to be made.
    pub fn draft_need(&self, i: u32) -> f32 {
        assert!(i < self.draft_bars(), "draft bar {i} of {}", self.draft_bars());
        let at = self.header[H_OFF_BARS] as usize + (BAR_CHANCES + i as usize) * 4;
        f32::from_bits(self.word(at))
    }

    /// The chance that a draft is accepted whose drafter gave it the
    /// probability `p`, from the table of the draft bars.
    pub fn draft_chance(&self, p: f32) -> f32 {
        assert!(self.draft_bars() > 0, "the record has no draft bars");
        let at = self.header[H_OFF_BARS] as usize + ares_sched::Confidence::bin(p) * 4;
        f32::from_bits(self.word(at))
    }

    /// The table of the draft bars: the chance of a draft by the range of its
    /// probability ([`draft_chance`] reads it). `None` for a record without
    /// draft bars.
    pub fn draft_chances(&self) -> Option<DraftChances> {
        (self.draft_bars() > 0).then(|| {
            let at = self.header[H_OFF_BARS] as usize;
            std::array::from_fn(|bin| f32::from_bits(self.word(at + bin * 4)))
        })
    }

    /// What row `row` of the step is worth in milliseconds; `None` for a
    /// record without the section (see the module documentation).
    pub fn row_worth(&self, row: u32) -> Option<f32> {
        (row < self.header[H_WORTH]).then(|| {
            f32::from_bits(self.word(self.header[H_OFF_WORTH] as usize + row as usize * 4))
        })
    }

    /// The number of pages the pool freed since the record before.
    pub fn freed(&self) -> u32 {
        self.header[H_FREED]
    }

    /// Freed page `i`.
    pub fn freed_page(&self, i: u32) -> u32 {
        assert!(i < self.freed(), "freed page {i} of {}", self.freed());
        self.word(self.header[H_OFF_FREED] as usize + i as usize * 4)
    }

    pub fn update(&self, i: u32) -> TableUpdate {
        assert!(i < self.updates(), "update {i} of {}", self.updates());
        let at = self.header[H_OFF_UPDATES] as usize + i as usize * 12;
        TableUpdate { slot: self.word(at), first: self.word(at + 4), count: self.word(at + 8) }
    }

    /// The page-table updates in order, each with the range of the entries
    /// section that holds its entries: the updates' entries lie there one
    /// after the other.
    pub fn table_updates(&self) -> impl Iterator<Item = (TableUpdate, Range<u32>)> + '_ {
        let mut taken = 0;
        (0..self.updates()).map(move |i| {
            let update = self.update(i);
            taken += update.count;
            (update, taken - update.count..taken)
        })
    }

    /// The word offset of the entries section, in 32-bit words from the start
    /// of the record: the device copy of an update's entries is there.
    pub fn entries_offset_words(&self) -> usize {
        self.header[H_OFF_ENTRIES] as usize / 4
    }

    pub fn entry(&self, i: u32) -> u32 {
        assert!(i < self.entries(), "entry {i} of {}", self.entries());
        self.word(self.header[H_OFF_ENTRIES] as usize + i as usize * 4)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> (Vec<u8>, usize) {
        let mut buf = vec![0xAAu8; 1024];
        let mut w = RecordWriter::new(&mut buf, 77, 2, 3).unwrap();
        w.segment(3, 10, 2, false).unwrap();
        w.row(Row { slot: 3, position: 10, token: 65, context: 900 }).unwrap();
        w.row(Row { slot: 3, position: 11, token: 66, context: 901 }).unwrap();
        w.segment(5, 0, 1, true).unwrap();
        w.row(Row { slot: 5, position: 0, token: 67, context: 902 }).unwrap();
        w.runs(&[(0, 2), (2, 1)]).unwrap();
        w.commits(&[Commit {
            row0: 4,
            rows: 3,
            slot: 3,
            accepted: 2,
            position: 0,
            tree: false,
            path: Vec::new(),
        }])
        .unwrap();
        w.updates([TableUpdate { slot: 3, first: 1, count: 2 }].into_iter(), [40, 41].into_iter())
            .unwrap();
        let used = w.finish().unwrap();
        (buf, used)
    }

    #[test]
    fn a_record_reads_back_exactly_what_was_written() {
        let (buf, used) = sample();
        assert_eq!(used % 16, 0);
        let record = RecordView::new(&buf[..used]).unwrap();
        assert_eq!((record.step(), record.rows(), record.runs()), (77, 3, 2));
        assert_eq!((record.updates(), record.entries(), record.picked_rows()), (1, 2, 3));
        assert_eq!(record.row(1), Row { slot: 3, position: 11, token: 66, context: 901 });
        assert_eq!(record.row(2).slot, 5);
        assert_eq!((record.run(0), record.run(1)), ((0, 2), (2, 1)));
        assert_eq!(record.update(0), TableUpdate { slot: 3, first: 1, count: 2 });
        assert_eq!((record.entry(0), record.entry(1)), (40, 41));
        assert_eq!(
            record.segment(0),
            Segment { row0: 0, n_rows: 2, slot: 3, pos0: 10, direct: false }
        );
        assert_eq!(
            record.segment(1),
            Segment { row0: 2, n_rows: 1, slot: 5, pos0: 0, direct: true }
        );
        assert_eq!(record.dims(), StepDims { n_rows: 3, n_segs: 2, max_seg_rows: 2, n_out: 3 });
        assert_eq!(
            record.commit(0),
            Commit {
                row0: 4,
                rows: 3,
                slot: 3,
                accepted: 2,
                position: 0,
                tree: false,
                path: Vec::new()
            }
        );
        let (_, dims) = record.commit_record().unwrap();
        assert_eq!((dims.n_segs, dims.max_seg_rows), (1, 3));
    }

    #[test]
    fn a_segment_records_the_rows_to_its_anchor() {
        let mut buf = vec![0u8; 512];
        let mut w = RecordWriter::new(&mut buf, 1, 1, 1).unwrap();
        w.segment(0, 0, 1, true).unwrap();
        w.segment_rows_to_anchor(5).unwrap();
        w.row(Row { slot: 0, position: 0, token: 0, context: 0 }).unwrap();
        let used = w.finish().unwrap();
        let record = RecordView::new(&buf[..used]).unwrap();
        assert_eq!(record.segment_rows_to_anchor(0), 5);
    }

    #[test]
    fn a_record_without_trees_leaves_the_tree_table_out() {
        let mut buf = vec![0u8; 512];
        let mut w = RecordWriter::new_with_trees(&mut buf, 1, 1, 1, false).unwrap();
        w.segment(2, 7, 1, true).unwrap();
        w.row(Row { slot: 2, position: 7, token: 5, context: 0 }).unwrap();
        let used = w.finish().unwrap();
        let record = RecordView::new(&buf[..used]).unwrap();
        assert_eq!(record.row(0), Row { slot: 2, position: 7, token: 5, context: 0 });
        assert_eq!(record.header[3], 0, "the record has no tree table");
        assert_eq!((record.tree_parent(0), record.tree_step(0)), (0, 0));
        // The table with it is larger by its rows.
        let mut with = vec![0u8; 512];
        let mut w = RecordWriter::new_with_trees(&mut with, 1, 1, 1, true).unwrap();
        w.segment(2, 7, 1, true).unwrap();
        w.row(Row { slot: 2, position: 7, token: 5, context: 0 }).unwrap();
        let larger = w.finish().unwrap();
        assert!(larger > used, "{larger} against {used}");
        assert!(RecordView::new(&with[..larger]).unwrap().header[3] != 0);
    }

    #[test]
    fn tree_rows_and_commit_paths_read_back_as_written() {
        let mut buf = vec![0u8; 2048];
        let mut w = RecordWriter::new(&mut buf, 9, 1, 3).unwrap();
        w.segment(7, 20, 3, false).unwrap();
        w.tree().unwrap();
        let parents = [-1, 0, 1];
        let steps = [(1u32 << 24), 0, 0];
        w.tree_rows(0, &parents, &steps).unwrap();
        for i in 0..3 {
            w.row(Row { slot: 7, position: 20 + i, token: 10 + i, context: 0 }).unwrap();
        }
        w.runs(&[(0, 3)]).unwrap();
        w.commits(&[Commit {
            row0: 0,
            rows: 3,
            slot: 7,
            accepted: 2,
            position: 20,
            tree: true,
            path: vec![0, 2],
        }])
        .unwrap();
        let used = w.finish().unwrap();
        assert_eq!(used % 16, 0);
        let record = RecordView::new(&buf[..used]).unwrap();
        assert!(record.tree(0));
        assert!(!record.segment(0).direct);
        assert_eq!(
            (record.tree_parent(0), record.tree_parent(1), record.tree_parent(2)),
            (-1, 0, 1)
        );
        assert_eq!(record.tree_step(0), 1 << 24);
        assert_eq!(record.tree_step(2), 0);
        let commit = record.commit(0);
        assert!(commit.tree);
        assert_eq!(commit.accepted, 2);
        assert_eq!(commit.path, vec![0, 2]);
        assert_eq!(commit.row0, 0);
        assert_eq!(commit.rows, 3);
    }

    #[test]
    fn a_segment_can_be_moved_to_another_first_cell_in_the_bytes() {
        let (mut buf, used) = sample();
        RecordView::set_segment_start(&mut buf[..used], 1, 9);
        let record = RecordView::new(&buf[..used]).unwrap();
        assert_eq!(
            record.segment(1),
            Segment { row0: 2, n_rows: 1, slot: 5, pos0: 9, direct: true }
        );
        assert_eq!(record.segment(0).pos0, 10, "the other segment stays");
        assert_eq!(record.bytes().len(), used);
    }

    #[test]
    fn the_wanted_rows_carry_how_they_are_picked() {
        // Without a word about it every wanted row takes the most probable token.
        let (buf, used) = sample();
        let record = RecordView::new(&buf[..used]).unwrap();
        let greedy = SampleParams::GREEDY.row(0);
        assert!((0..3).all(|i| record.sampler(i) == greedy && !record.sampler(i).sampled()));
        assert!(!record.model_drafts(0) && !record.model_drafts(1));

        // A window whose drafts the model makes itself, sampled.
        let params = SampleParams {
            temperature: 0.8,
            top_k: 20,
            top_p: 0.95,
            seed: 7,
            ..SampleParams::GREEDY
        };
        let mut buf = vec![0x55u8; 1024];
        let mut w = RecordWriter::new(&mut buf, 1, 2, 4).unwrap();
        w.segment(0, 40, 3, false).unwrap();
        w.model_drafts(2).unwrap();
        w.row(Row { slot: 0, position: 40, token: 9, context: 0 }).unwrap();
        w.row(Row { slot: 0, position: 41, token: 0, context: 0 }).unwrap();
        w.row(Row { slot: 0, position: 42, token: 0, context: 0 }).unwrap();
        w.segment(1, 7, 1, true).unwrap();
        w.row(Row { slot: 1, position: 7, token: 5, context: 0 }).unwrap();
        w.runs(&[(0, 4)]).unwrap();
        w.samplers((40..43).map(|p| params.row(p))).unwrap();
        let used = w.finish().unwrap();
        let record = RecordView::new(&buf[..used]).unwrap();
        assert!(record.model_drafts(0) && !record.model_drafts(1));
        assert_eq!((record.drafter(0), record.drafter(1)), (Some(2), None), "the drafter's id");
        // The flag is not the kernels' "direct" flag.
        assert!(!record.segment(0).direct && record.segment(1).direct);
        assert_eq!(record.sampler(1), params.row(41));
        assert!(record.sampler(2).sampled());
        assert_eq!(record.sampler(3), greedy, "a row nobody set stays the most probable token");
        // The token array is where the device writes the drafts.
        let at = record.tokens_offset() as usize;
        assert_eq!(u32::from_le_bytes(buf[at..at + 4].try_into().unwrap()), 9);
        let rows = record.samplers_offset() as usize;
        assert_eq!(
            buf[rows + SampleRow::BYTES..rows + 2 * SampleRow::BYTES],
            params.row(41).to_bytes()
        );
    }

    /// The first bytes are the record the layer kernels read: the same bytes
    /// `ares_cuda::StepRecord` builds for the same step, section by section.
    #[test]
    fn the_start_of_a_record_is_the_layer_kernels_record() {
        let (buf, used) = sample();
        let segments = [
            Segment { row0: 0, n_rows: 2, slot: 3, pos0: 10, direct: false },
            Segment { row0: 2, n_rows: 1, slot: 5, pos0: 0, direct: true },
        ];
        let theirs =
            ares_cuda::StepRecord::new(&segments, &[65, 66, 67], None, &[0, 1, 2]).unwrap();
        let theirs = theirs.as_bytes();
        let word = |b: &[u8], at: usize| u32::from_le_bytes(b[at..at + 4].try_into().unwrap());
        let ours = &buf[..used];
        // Counts.
        for at in [0, 4, 8] {
            assert_eq!(word(ours, at), word(theirs, at));
        }
        // Each array, found through its offset in either record.
        for (field, bytes) in [(16, 2 * 32), (20, 3 * 4), (24, 3 * 16), (28, 3 * 4)] {
            let (a, b) = (word(ours, field) as usize, word(theirs, field) as usize);
            assert_eq!(a % 16, 0, "arrays are aligned");
            assert_eq!(ours[a..a + bytes], theirs[b..b + bytes], "array at header byte {field}");
        }
        // The commit record is one too: a header and its segments.
        let record = RecordView::new(ours).unwrap();
        let (at, _) = record.commit_record().unwrap();
        let commit = &ours[at as usize..];
        assert_eq!((word(commit, 4), word(commit, 16)), (1, 32));
        assert_eq!(
            [word(commit, 32), word(commit, 36), word(commit, 40), word(commit, 44)],
            [4, 3, 3, 2]
        );
        assert_eq!(word(commit, 52), FLAG_COMMIT, "a commit segment is commit, not direct");
    }

    #[test]
    fn a_record_that_does_not_fit_is_an_error_and_not_a_panic() {
        let mut buf = vec![0u8; HEADERS + 32 + 16 + 16];
        assert!(RecordWriter::new(&mut buf, 1, 1, 1).is_err());
        let mut buf = vec![0u8; HEADERS + 32 + 16 + 16 + 16 + 16];
        let mut w = RecordWriter::new(&mut buf, 1, 1, 1).unwrap();
        w.segment(0, 0, 1, true).unwrap();
        w.row(Row { slot: 0, position: 0, token: 0, context: 0 }).unwrap();
        let full = w.runs(&[(0, 1)]).unwrap_err();
        assert_eq!(full.capacity, buf.len());
    }

    #[test]
    fn bytes_that_are_not_a_record_are_refused() {
        assert_eq!(RecordView::new(&[0; 8]).unwrap_err(), RecordError::Short);
        assert_eq!(RecordView::new(&[0; HEADERS]).unwrap_err(), RecordError::BadMagic);
        let (buf, used) = sample();
        assert_eq!(RecordView::new(&buf[..used - 16]).unwrap_err(), RecordError::Truncated);
    }

    #[test]
    fn the_buffer_size_covers_a_full_step() {
        // 64 rows of 64 sequences, every row wanted on its own, each sequence
        // with a new page, a commit and a table update: the worst case the
        // planner can build, with LoRA scales whose section adds alignment
        // padding after the sections before it.
        let loras = 2;
        let bytes = max_bytes(64, 256, 64, 248_320, loras);
        let mut buf = vec![0u8; bytes];
        let mut w = RecordWriter::new(&mut buf, 1, 64, 64).unwrap();
        for i in 0..64 {
            w.segment(i, 0, 1, false).unwrap();
            w.row(Row { slot: i, position: 0, token: 1, context: 0 }).unwrap();
        }
        let runs: Vec<(u32, u32)> = (0..64).map(|r| (r, 1)).collect();
        w.runs(&runs).unwrap();
        let commits: Vec<Commit> = (0..256)
            .map(|s| Commit {
                row0: 0,
                rows: 1,
                slot: s,
                accepted: 1,
                position: 0,
                tree: false,
                path: Vec::new(),
            })
            .collect();
        w.commits(&commits).unwrap();
        w.updates((0..256).map(|slot| TableUpdate { slot, first: 0, count: 1 }), 0..(64 + 2 * 256))
            .unwrap();
        // Every slot saves twice and restores once, and every sequence of the
        // step copies a page.
        let states: Vec<StateCopy> = (0..256)
            .flat_map(|slot| {
                [StateCopyKind::Save, StateCopyKind::Save, StateCopyKind::Restore]
                    .map(|kind| StateCopy { kind, slot, place: slot })
            })
            .collect();
        let pages: Vec<PageCopy> =
            (0..64).map(|i| PageCopy { from: i, to: 64 + i, cells: 3 }).collect();
        // Every row an image run of its own, then the LoRA scales before the copies as the
        // conductor writes them: the scales' alignment padding must be counted too.
        let images: Vec<ImageRun> =
            (0..64).map(|row| ImageRun { row, rows: 1, stage: row }).collect();
        w.images(&images).unwrap();
        let scales = vec![0.25f32; 64 * loras as usize];
        w.lora_scales(loras, &scales).unwrap();
        w.copies(&states, &pages).unwrap();
        assert!(w.finish().unwrap() <= bytes);
    }

    #[test]
    fn images_pauses_and_saves_inside_a_step_each_read_back_their_own_words() {
        // A record with all of them: image runs, the pause's time, what the engine was
        // asked, the give-up flag and saves inside the step.
        let mut buf = vec![0x33u8; 4096];
        let mut w = RecordWriter::new(&mut buf, 9, 1, 40).unwrap();
        w.pause_after(500);
        w.asked(0xdead_beef);
        w.give_up_paused();
        w.segment(2, 100, 40, true).unwrap();
        for k in 0..40 {
            w.row(Row { slot: 2, position: 100 + k, token: 5, context: 0 }).unwrap();
        }
        let images =
            [ImageRun { row: 3, rows: 6, stage: 0 }, ImageRun { row: 20, rows: 4, stage: 6 }];
        w.images(&images).unwrap();
        let saves = [InnerSave { slot: 2, place: 7, position: 116 }];
        w.inner_saves(&saves).unwrap();
        let used = w.finish().unwrap();
        let view = RecordView::new(&buf[..used]).unwrap();
        assert_eq!(view.pause_after(), 500);
        assert_eq!(view.asked(), 0xdead_beef);
        assert!(view.gives_up_paused() && !view.drafts_only());
        assert_eq!((0..view.image_runs()).map(|i| view.image_run(i)).collect::<Vec<_>>(), images);
        assert_eq!((0..view.inner_saves()).map(|i| view.inner_save(i)).collect::<Vec<_>>(), saves);
        // And one with none of them.
        let (buf, used) = sample();
        let view = RecordView::new(&buf[..used]).unwrap();
        assert_eq!(
            (view.pause_after(), view.asked(), view.image_runs(), view.inner_saves()),
            (0, 0, 0, 0)
        );
        assert!(!view.gives_up_paused());
    }

    #[test]
    fn the_rows_of_an_image_carry_their_rotary_positions_and_their_staged_rows() {
        // A prompt piece of five rows from cell 10: two text cells, then three
        // rows of an image of 2 x 2 rows at rotary position 7.
        let mut buf = vec![0x55u8; 2048];
        let mut w = RecordWriter::new(&mut buf, 9, 1, 5).unwrap();
        w.segment(4, 10, 5, true).unwrap();
        let rotary = [[8, 8, 8], [9, 9, 9], [10, 10, 10], [10, 10, 11], [10, 11, 10]];
        for (k, rotary) in rotary.iter().enumerate() {
            let row = Row { slot: 4, position: 10 + k as u32, token: 77, context: 0 };
            w.row_at(row, *rotary).unwrap();
        }
        w.images(&[ImageRun { row: 2, rows: 3, stage: 0 }]).unwrap();
        let used = w.finish().unwrap();
        let view = RecordView::new(&buf[..used]).unwrap();
        assert_eq!(view.row(3).position, 13, "the cell stays the row's place");
        assert_eq!(view.rotary(3), [10, 10, 11, 0]);
        assert_eq!(view.rotary(0), [8, 8, 8, 0]);
        assert_eq!(view.image_runs(), 1);
        assert_eq!(view.image_run(0), ImageRun { row: 2, rows: 3, stage: 0 });
        // A record without images has none, and text at its cells.
        let (buf, used) = sample();
        let view = RecordView::new(&buf[..used]).unwrap();
        assert_eq!(view.image_runs(), 0);
        let p = view.row(1).position;
        assert_eq!(view.rotary(1), [p, p, p, 0]);
    }

    #[test]
    fn replay_segments_and_the_copies_of_a_step_read_back_as_written() {
        let mut buf = vec![0x77u8; 2048];
        let mut w = RecordWriter::new(&mut buf, 5, 3, 4).unwrap();
        w.segment(2, 32, 2, true).unwrap();
        w.replay().unwrap();
        w.row(Row { slot: 2, position: 32, token: 1, context: 1 }).unwrap();
        w.row(Row { slot: 2, position: 33, token: 2, context: 2 }).unwrap();
        w.segment(3, 40, 1, false).unwrap();
        w.row(Row { slot: 3, position: 40, token: 3, context: 3 }).unwrap();
        w.segment(4, 0, 1, true).unwrap();
        w.row(Row { slot: 4, position: 0, token: 4, context: 4 }).unwrap();
        w.runs(&[(2, 2)]).unwrap();
        let states = [
            StateCopy { kind: StateCopyKind::Save, slot: 3, place: 9 },
            StateCopy { kind: StateCopyKind::Restore, slot: 2, place: 4 },
        ];
        let pages = [PageCopy { from: 12, to: 30, cells: 5 }];
        w.copies(&states, &pages).unwrap();
        let with_copies = w.finish().unwrap();
        let record = RecordView::new(&buf[..with_copies]).unwrap();
        assert_eq!(with_copies % 16, 0);
        assert!(record.replay(0) && !record.replay(1) && !record.replay(2));
        assert!(record.segment(0).direct, "a replay is direct");
        assert!(!record.model_drafts(0));
        assert_eq!((record.state_copies(), record.page_copies()), (2, 1));
        assert_eq!((record.state_copy(0), record.state_copy(1)), (states[0], states[1]));
        assert_eq!(record.page_copy(0), pages[0]);

        // A record without copies has none, and one cut short of them is refused.
        let (plain, used) = sample();
        let plain = RecordView::new(&plain[..used]).unwrap();
        assert_eq!((plain.state_copies(), plain.page_copies()), (0, 0));
        assert!(!plain.replay(0));
        assert_eq!(RecordView::new(&buf[..with_copies - 16]).unwrap_err(), RecordError::Truncated);
    }

    #[test]
    fn corrections_and_masks_read_back_as_written() {
        let mut buf = vec![0x66u8; 4096];
        let mut w = RecordWriter::new(&mut buf, 3, 1, 2).unwrap();
        w.segment(0, 10, 2, false).unwrap();
        w.row(Row { slot: 0, position: 10, token: 4, context: 0 }).unwrap();
        w.row(Row { slot: 0, position: 11, token: 5, context: 0 }).unwrap();
        w.runs(&[(0, 2)]).unwrap();
        let entries = [
            Entry { token: 7, bias: -1.5, rep: 1.25, sub: 0.5 },
            Entry { token: 9, bias: f32::NEG_INFINITY, rep: 1.0, sub: 0.0 },
        ];
        w.corrections(&entries).unwrap();
        let masks = [0b1010u32, 7, 1, 0xffff_ffff];
        w.masks(&masks, 2).unwrap();
        let params = SampleParams { temperature: 1.0, top_k: 3, ..SampleParams::GREEDY };
        w.samplers([params.row(10).with_entries(0, 2), params.row(11).with_mask(1)]).unwrap();
        w.commits(&[]).unwrap();
        let used = w.finish().unwrap();
        assert_eq!(used % 16, 0);
        let record = RecordView::new(&buf[..used]).unwrap();
        assert_eq!(record.corrections(), 2);
        assert_eq!((record.correction(0), record.correction(1)), (entries[0], entries[1]));
        assert_eq!(record.masks(), (2, 2));
        assert_eq!((record.mask_word(0, 1), record.mask_word(1, 0)), (7, 1));
        assert_eq!(record.sampler(0).entries(), (0, 2));
        assert_eq!(record.sampler(1).mask(), Some(1));
        // The sections are where the device finds them.
        let at = record.corrections_offset() as usize;
        assert_eq!(buf[at..at + Entry::BYTES], entries[0].to_bytes());
        let at = record.masks_offset() as usize;
        assert_eq!(u32::from_le_bytes(buf[at..at + 4].try_into().unwrap()), 0b1010);
        // A record cut short of them is refused.
        assert_eq!(RecordView::new(&buf[..used - 16]).unwrap_err(), RecordError::Truncated);
    }

    #[test]
    fn the_freed_pages_of_a_step_read_back_as_written() {
        let mut buf = vec![0x77u8; 4096];
        let mut w = RecordWriter::new(&mut buf, 5, 1, 1).unwrap();
        w.segment(2, 32, 1, true).unwrap();
        w.row(Row { slot: 2, position: 32, token: 1, context: 1 }).unwrap();
        w.runs(&[(0, 1)]).unwrap();
        w.freed(&[7, 3, 900]).unwrap();
        w.copies(&[], &[PageCopy { from: 1, to: 2, cells: 3 }]).unwrap();
        let used = w.finish().unwrap();
        let record = RecordView::new(&buf[..used]).unwrap();
        assert_eq!(record.freed(), 3);
        assert_eq!((record.freed_page(0), record.freed_page(1), record.freed_page(2)), (7, 3, 900));
        assert_eq!(record.page_copy(0), PageCopy { from: 1, to: 2, cells: 3 });
        assert_eq!(RecordView::new(&buf[..used - 16]).unwrap_err(), RecordError::Truncated);

        let (plain, used) = sample();
        assert_eq!(RecordView::new(&plain[..used]).unwrap().freed(), 0);
    }

    #[test]
    fn the_lora_scales_of_each_row_read_back_as_written() {
        let scales = [1.0f32, 0.0, 0.25, -0.5, 2.0, 0.75];
        let bytes = max_bytes(3, 1, 3, 16, 2);
        let mut buf = vec![0u8; bytes];
        let mut w = RecordWriter::new(&mut buf, 4, 1, 3).unwrap();
        w.segment(0, 0, 3, true).unwrap();
        for i in 0..3 {
            w.row(Row { slot: 0, position: i, token: i, context: 0 }).unwrap();
        }
        w.lora_scales(2, &scales).unwrap();
        w.runs(&[(0, 3)]).unwrap();
        let used = w.finish().unwrap();
        assert!(used <= bytes);
        let record = RecordView::new(&buf[..used]).unwrap();
        let (at, count) = record.lora_section().unwrap();
        assert_eq!(count, 2);
        assert_eq!(at % 16, 0, "the scales are aligned");
        for row in 0..3u32 {
            for adapter in 0..2u32 {
                let want = scales[(row * 2 + adapter) as usize];
                let got = record.lora_scale(row, adapter).unwrap();
                assert_eq!(got.to_bits(), want.to_bits(), "row {row} adapter {adapter}");
            }
        }
        assert_eq!(record.lora_scale(3, 0), None);
        assert_eq!(record.lora_scale(0, 2), None);
        // A record whose scales are cut off is refused.
        assert_eq!(RecordView::new(&buf[..used - 16]).unwrap_err(), RecordError::Truncated);

        // Without adapters there is no section.
        let (plain, used) = sample();
        let view = RecordView::new(&plain[..used]).unwrap();
        assert_eq!(view.lora_section(), None);
        assert_eq!(view.lora_scale(0, 0), None);
    }

    #[test]
    fn the_active_adapters_are_those_with_a_non_zero_scale_on_a_row() {
        let scales = [0.0f32, -0.0, 0.0, 0.5, 0.0, 0.0];
        let bytes = max_bytes(3, 1, 3, 16, 2);
        let mut buf = vec![0u8; bytes];
        let mut w = RecordWriter::new(&mut buf, 4, 1, 3).unwrap();
        w.segment(0, 0, 3, true).unwrap();
        for i in 0..3 {
            w.row(Row { slot: 0, position: i, token: i, context: 0 }).unwrap();
        }
        w.lora_scales(2, &scales).unwrap();
        let used = w.finish().unwrap();
        let record = RecordView::new(&buf[..used]).unwrap();
        assert_eq!(record.lora_active(), vec![false, true]);
    }

    #[test]
    fn a_record_has_room_for_the_freed_pages_it_may_name() {
        let mut buf = vec![0u8; max_bytes(8, 2, 8, 64, 0)];
        let mut w = RecordWriter::new(&mut buf, 1, 1, 1).unwrap();
        w.segment(0, 0, 1, true).unwrap();
        w.row(Row { slot: 0, position: 0, token: 0, context: 0 }).unwrap();
        w.runs(&[(0, 1)]).unwrap();
        w.freed(&vec![5; FREED_PER_RECORD]).unwrap();
        w.copies(&[], &[]).unwrap();
        w.finish().unwrap();
    }
}
