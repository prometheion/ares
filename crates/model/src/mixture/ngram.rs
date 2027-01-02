//! The rows of the n-gram table that a step needs, and the least that is
//! known of each sequence for them.
//!
//! The rows of the table that a token needs depend on the token and the ones
//! before it, so they are asked for the moment the token is known
//! ([`NgramFeed::expect`], for a driver that knows better than the next step
//! does), not when the step reaches the layer that reads them.

use ares_gguf::Gguf;
use ares_io::{Class, Completion, ModelCopies, Reader, RowGather, RowReader, RowTable};
use ares_runtime::SequenceFault;

use super::Error;
use crate::pipeline::Shape;
use crate::pipeline::shape::Lookup;

/// The bytes a checkpoint keeps of what the feed knows of a sequence, for a
/// model with the n-gram block `ngram` ([`NgramFeed::save`]).
pub(super) fn saved_bytes(ngram: Option<&Lookup>) -> u64 {
    ngram.map_or(0, |g| 8 + 4 * g.ngram_size.saturating_sub(1) as u64)
}

/// The most bytes the feed of a model with the n-gram block `ngram` holds with a cache of
/// `cache` bytes, for steps of at most `tokens` tokens: its reader's buffers and cache
/// ([`RowReader::most_bytes`]) and the rows of the gathers, each with the table rows it was
/// asked for: the step's (its gather and the rest of one, at most a step's rows together),
/// those read ahead, and those of prompts that wait ([`waiting_tokens`] together). A gather
/// given up reads nothing more and keeps no rows. Ordinary memory,
/// which the engine's limit counts as memory it needs to run (#343: the gathers of a prompt's
/// passes held up to 6 GiB beside `--ram`).
pub(super) fn most_bytes(ngram: Option<&Lookup>, cache: usize, tokens: u32) -> u64 {
    let Some(g) = ngram else { return 0 };
    let row_bytes = g.table_type.bytes_for(g.row_dim as u64).unwrap_or(0) as usize;
    let tokens = (1 + AHEAD_KEPT) * tokens as usize + waiting_tokens(tokens);
    let rows = tokens * g.rows_per_token();
    let gathers = 1 + AHEAD_KEPT + WAITING_KEPT;
    RowReader::most_bytes(row_bytes, cache, gathers, rows) + rows as u64 * 8
}

/// The depth at which the drive is asked for rows the steps wait for: 128 blocks of 4 KiB at
/// once. A drive that serves random 4 KiB reads at 32 deep gives 89K of them a second and at
/// 128 deep 212K (measured on the development machine's NVMe drives, direct reads, 2026-12-31;
/// not on other kinds of drive): a prompt step of 2000 tokens reads 32 000 rows, 0.36 s at 32
/// and 0.15 s at 128. Experts come through a reader of their own, so a read of an expert that
/// arrives while rows are at the drive waits for the blocks at the drive: half a MiB of
/// scattered rows. Rows that touch are read together, up to 256 KiB a read, and the reader's
/// window of buffers ([`ares_io::READ_WINDOW`], 16 MiB) is the bound then.
pub(super) const ROW_DEPTH: usize = 128;

/// How the table's reader is set up: the rows that a step waits for (demand reads) go
/// [`ROW_DEPTH`] deep, the rows of prompts that wait keep the default depth of demand reads.
/// Those are read as guesses, behind the reads a step waits for: nothing waits for them, so
/// they do not take the drive from the experts a running step needs. The default depth of
/// guesses is for chunks of 512 KiB; these are blocks of 4 KiB, of which the drive takes as
/// many at once as of any others (at 4 the 32 768 rows of a turn of 2K tokens came later than
/// without, #196).
pub(super) fn rows_config() -> ares_io::Config {
    let config = ares_io::Config::default();
    ares_io::Config { prefetch_depth: config.queue_depth, queue_depth: ROW_DEPTH, ..config }
}

/// The reader of the table's file and of its `copies` on other drives: [`rows_config`] where all
/// of them are read with direct I/O (what
/// the depth was measured with). A file that is read through the page cache (tmpfs, a
/// filesystem without direct reads) keeps the default depth: its reads do not go to a drive in
/// blocks, and a reader that falls back to buffers of its own for memory the kernel will not
/// read into holds one of 1 MiB for every slot of its depth.
pub(super) fn open_rows_reader(
    gguf: &Gguf,
    copies: &ModelCopies,
) -> Result<Reader, ares_io::Error> {
    let reader = Reader::open_gguf_copies(gguf, copies, &[], rows_config())?;
    if reader.files().iter().all(|file| file.mode == ares_io::IoMode::Direct) {
        return Ok(reader);
    }
    drop(reader);
    Reader::open_gguf_copies(gguf, copies, &[], ares_io::Config::default())
}

/// The most prompts whose rows are read while they wait for their turn.
const WAITING_KEPT: usize = 8;

/// The most tokens of the prompts that wait whose rows are read, together, for steps of at most
/// `step` tokens: the turns of eight agents of 2K tokens each, about 50 MiB of the 35B's rows.
fn waiting_tokens(step: u32) -> usize {
    step.min(16_384) as usize
}

struct Sequence {
    position: u32,
    /// The last tokens of the sequence, as many as the n-gram hash reads.
    recent: Vec<u32>,
}

struct Window {
    slot: u32,
    tokens: Vec<u32>,
    /// The step row of the window's first row, when the window is a tree.
    row0: Option<u32>,
}

/// One segment's rows for [`NgramFeed::ask_parts`]: its slot, its tokens and a
/// tree's parent rows when the segment is a tree.
type AskPart<'a> = (u32, &'a [u32], Option<&'a [i32]>);

/// Rows of the n-gram table that were asked for before the step that needs
/// them.
struct Ahead {
    rows: Vec<u64>,
    gather: RowGather,
    /// For the first step of a prompt that waits ([`NgramFeed::prompt_waits`]): its slot, and
    /// the cell its first token takes.
    waits: Option<(u32, u32)>,
}

/// The most reads ahead kept at once, beside those of prompts that wait: the next round's of
/// generating sequences, and the next step's of a prompt read in steps.
const AHEAD_KEPT: usize = 2;

/// The tokens a prompt's next step will most likely read
/// ([`NgramFeed::hint`]), from cell `position` of the sequence in `slot`.
struct Hint {
    slot: u32,
    position: u32,
    tokens: Vec<u32>,
}

/// Adds to `out` the rows of the table that `tokens` need, one after the other, behind the
/// tokens `before`.
fn rows_behind(ngram: &Lookup, before: &[u32], tokens: &[u32], out: &mut Vec<u64>) {
    let mut before = before.to_vec();
    for &token in tokens {
        for at in 0..ngram.layers.len() {
            ngram.rows_of_into(at, token, &before, out);
        }
        before.push(token);
    }
}

/// The reader of the table and the sequences it reads for.
pub(super) struct NgramFeed {
    ngram: Option<Lookup>,
    /// The table is read through a reader of its own: the expert store takes
    /// every completion of its reader for itself.
    rows: Option<(Reader, RowReader)>,
    gather: RowGather,
    /// The rows asked for ahead of the next steps, the oldest first, and
    /// gathers that were given up with reads still in flight.
    ahead: Vec<Ahead>,
    stale: Vec<RowGather>,
    /// The most tokens of prompts that wait whose rows are read ([`waiting_tokens`]).
    waiting: usize,
    /// The tokens a prompt's next step will read, until its step before asks
    /// for its own rows.
    hint: Option<Hint>,
    /// Rows of the step taken from `gather`: a gather it took from ahead may hold more.
    asked: usize,
    /// Rows of the step past a read ahead it took that is shorter than the step (a pass
    /// that came out wider than the one said), read when the step asked.
    rest: RowGather,
    reads: u64,
    /// Reads of table rows that have completed.
    completed: u64,
    completions: Vec<Completion>,
    sequences: Vec<Sequence>,
    /// The draft windows of the last step.
    windows: Vec<Window>,
}

impl NgramFeed {
    /// A feed for `slots` sequences with a cache of `cache` bytes of rows and
    /// steps of at most `tokens` tokens, whose I/O thread runs on `io_cpus`
    /// (none: where the scheduler puts it). The table is read from the model's file and from
    /// its copies on other drives.
    pub(super) fn open(
        (gguf, copies): (&Gguf, &ModelCopies),
        c: &Shape,
        cache: usize,
        tokens: u32,
        slots: u32,
        io_cpus: &[usize],
    ) -> Result<Self, Error> {
        let rows = match &c.lookup {
            Some(_) => {
                let info = gguf
                    .tensor(Lookup::TABLE)
                    .ok_or_else(|| Error::invalid("the model has no n-gram table"))?;
                let reader = open_rows_reader(gguf, copies)?;
                reader.run_on(io_cpus)?;
                let table = RowTable::for_reader(&reader, info)?;
                let row_reader = RowReader::new(&reader, table, cache);
                Some((reader, row_reader))
            }
            None => None,
        };
        Ok(Self {
            ngram: c.lookup.clone(),
            rows,
            gather: RowGather::new(),
            ahead: Vec::new(),
            hint: None,
            asked: 0,
            rest: RowGather::new(),
            stale: Vec::new(),
            waiting: waiting_tokens(tokens),
            reads: 0,
            completed: 0,
            completions: Vec::new(),
            sequences: (0..slots).map(|_| Sequence { position: 0, recent: Vec::new() }).collect(),
            windows: Vec::new(),
        })
    }

    /// The reader of the table, where the model has one.
    pub(super) fn reader(&self) -> Option<&Reader> {
        self.rows.as_ref().map(|(reader, _)| reader)
    }

    /// The number of n-gram layers, 0 without a table.
    pub(super) fn n_layers(&self) -> usize {
        self.ngram.as_ref().map_or(0, |g| g.layers.len())
    }

    /// The cell the next row of the sequence in `slot` takes.
    pub(super) fn position(&self, slot: u32) -> u32 {
        self.sequences.get(slot as usize).map_or(0, |s| s.position)
    }

    /// Starts the sequence in `slot` over: its next row is cell 0.
    pub(super) fn restart(&mut self, slot: u32) -> Result<(), Error> {
        let sequence = self
            .sequences
            .get_mut(slot as usize)
            .ok_or_else(|| Error::invalid(format!("slot {slot} of the session")))?;
        sequence.position = 0;
        sequence.recent.clear();
        Ok(())
    }

    /// The rows of `slot` start at cell `position`: a sequence that starts at
    /// cell 0 starts over, any other must be where the sequence is. One that is
    /// somewhere else is wrong, and only it (#291): the feed moves it to
    /// `position` without the tokens before, so that the step reads rows for it
    /// (which are wrong) and the right ones for every other sequence, and
    /// returns the fault, which ends its request alone.
    pub(super) fn begin_sequence(
        &mut self,
        slot: u32,
        position: u32,
    ) -> Result<Option<SequenceFault>, Error> {
        if position == 0 {
            return self.restart(slot).map(|()| None);
        }
        let sequence = self
            .sequences
            .get_mut(slot as usize)
            .ok_or_else(|| Error::invalid(format!("slot {slot} of the session")))?;
        if sequence.position == position {
            return Ok(None);
        }
        let fault = SequenceFault::new(
            slot,
            format!(
                "the rows of slot {slot} start at cell {position} and its sequence is at cell {}",
                sequence.position
            ),
        );
        sequence.position = position;
        sequence.recent.clear();
        Ok(Some(fault))
    }

    /// The bytes of what the feed knows of one sequence, as a checkpoint
    /// keeps it ([`NgramFeed::save`]): its position, the number of its last
    /// tokens, and room for as many of them as the hash reads. 0 for a model
    /// without the n-gram block.
    pub(super) fn saved_bytes(&self) -> u64 {
        saved_bytes(self.ngram.as_ref())
    }

    /// What the feed knows of the sequence in `slot`: [`NgramFeed::saved_bytes`]
    /// bytes, for a checkpoint of the sequence.
    pub(super) fn save(&self, slot: u32) -> Result<Vec<u8>, Error> {
        let sequence = self
            .sequences
            .get(slot as usize)
            .ok_or_else(|| Error::invalid(format!("slot {slot} of the session")))?;
        let mut out = vec![0u8; self.saved_bytes() as usize];
        if out.is_empty() {
            return Ok(out);
        }
        out[..4].copy_from_slice(&sequence.position.to_le_bytes());
        out[4..8].copy_from_slice(&(sequence.recent.len() as u32).to_le_bytes());
        for (word, token) in out[8..].as_chunks_mut::<4>().0.iter_mut().zip(&sequence.recent) {
            word.copy_from_slice(&token.to_le_bytes());
        }
        Ok(out)
    }

    /// What [`NgramFeed::save`] gives of a sequence at cell `position` whose last tokens
    /// before it are `before` (at least as many as the hash reads, or all of the sequence's).
    pub(super) fn saved_at(&self, position: u32, before: &[u32]) -> Vec<u8> {
        let keep = self.ngram.as_ref().map_or(0, |g| g.ngram_size.saturating_sub(1));
        let recent = &before[before.len().saturating_sub(keep)..];
        let mut out = vec![0u8; self.saved_bytes() as usize];
        if out.is_empty() {
            return out;
        }
        out[..4].copy_from_slice(&position.to_le_bytes());
        out[4..8].copy_from_slice(&(recent.len() as u32).to_le_bytes());
        for (word, token) in out[8..].as_chunks_mut::<4>().0.iter_mut().zip(recent) {
            word.copy_from_slice(&token.to_le_bytes());
        }
        out
    }

    /// The sequence in `slot` goes on from what [`NgramFeed::save`] gave of
    /// another (a checkpoint the slot was restored from): its rows start
    /// where that sequence was, after the same tokens.
    pub(super) fn restore(&mut self, slot: u32, saved: &[u8]) -> Result<(), Error> {
        if saved.len() as u64 != self.saved_bytes() {
            return Err(Error::invalid(format!(
                "{} bytes of an n-gram sequence; the feed keeps {}",
                saved.len(),
                self.saved_bytes()
            )));
        }
        if saved.is_empty() {
            return Ok(());
        }
        let word = |at: usize| {
            u32::from_le_bytes([saved[at], saved[at + 1], saved[at + 2], saved[at + 3]])
        };
        let count = word(4) as usize;
        if 8 + 4 * count > saved.len() {
            return Err(Error::invalid(format!("{count} tokens of an n-gram sequence")));
        }
        let sequence = self
            .sequences
            .get_mut(slot as usize)
            .ok_or_else(|| Error::invalid(format!("slot {slot} of the session")))?;
        sequence.position = word(0);
        sequence.recent = (0..count).map(|i| word(8 + 4 * i)).collect();
        Ok(())
    }

    /// Whether draft windows wait to be settled.
    pub(super) fn has_windows(&self) -> bool {
        !self.windows.is_empty()
    }

    /// The rows of the table that `tokens` need, one after the other, after
    /// the sequence in `slot` as it is now.
    fn table_rows(&self, slot: u32, tokens: &[u32], out: &mut Vec<u64>) -> Result<(), Error> {
        let Some(ngram) = &self.ngram else { return Ok(()) };
        let sequence = self
            .sequences
            .get(slot as usize)
            .ok_or_else(|| Error::invalid(format!("slot {slot} of the session")))?;
        rows_behind(ngram, &sequence.recent, tokens, out);
        Ok(())
    }

    /// The rows of the table for a tree window's tokens (best-first, root
    /// first): each row's context is its path from the root, not the rows
    /// before it in best-first order.
    fn table_rows_tree(
        &self,
        slot: u32,
        tokens: &[u32],
        parents: &[i32],
        out: &mut Vec<u64>,
    ) -> Result<(), Error> {
        let Some(ngram) = &self.ngram else { return Ok(()) };
        let sequence = self
            .sequences
            .get(slot as usize)
            .ok_or_else(|| Error::invalid(format!("slot {slot} of the sequence")))?;
        let keep = ngram.ngram_size.saturating_sub(1);
        let mut before: Vec<Vec<u32>> = Vec::with_capacity(tokens.len());
        for (i, &token) in tokens.iter().enumerate() {
            let parent = parents.get(i).copied().unwrap_or(-1);
            let context = if parent < 0 {
                sequence.recent.clone()
            } else if (parent as usize) < i {
                let mut context = before[parent as usize].clone();
                context.push(tokens[parent as usize]);
                let surplus = context.len().saturating_sub(keep);
                context.drain(..surplus);
                context
            } else {
                sequence.recent.clone()
            };
            for at in 0..ngram.layers.len() {
                ngram.rows_of_into(at, token, &context, out);
            }
            before.push(context);
        }
        Ok(())
    }

    /// Asks for the rows a step with `parts` (slot and tokens) needs, unless
    /// they were asked for already.
    pub(super) fn ask(&mut self, parts: &[(u32, &[u32])]) -> Result<(), Error> {
        let adapted: Vec<AskPart<'_>> =
            parts.iter().map(|&(slot, tokens)| (slot, tokens, None)).collect();
        self.ask_parts(&adapted)
    }

    /// Asks for the rows a step's segments need, some of them a tree's rows
    /// with their parents.
    pub(super) fn ask_parts(&mut self, parts: &[AskPart<'_>]) -> Result<(), Error> {
        let mut table_rows = Vec::new();
        for (slot, tokens, parents) in parts {
            match parents {
                Some(parents) => self.table_rows_tree(*slot, tokens, parents, &mut table_rows)?,
                None => self.table_rows(*slot, tokens, &mut table_rows)?,
            }
        }
        let last = std::mem::take(&mut self.rest);
        self.retire(last);
        self.asked = table_rows.len();
        // Rows read ahead for this step, or for a longer one that starts with it (a prompt's
        // step that came out shorter than the one said); else the longest read ahead this
        // step starts with (one that came out wider), and the rest is read now.
        let longer = match table_rows.is_empty() {
            true => None,
            false => self.ahead.iter().position(|ahead| ahead.rows.starts_with(&table_rows)),
        };
        let shorter = self
            .ahead
            .iter()
            .enumerate()
            .filter(|(_, ahead)| !ahead.rows.is_empty() && table_rows.starts_with(&ahead.rows))
            .max_by_key(|(_, ahead)| ahead.rows.len())
            .map(|(at, _)| at);
        let left = match longer.or(shorter) {
            Some(at) => {
                let mut ahead = self.ahead.remove(at);
                self.asked = self.asked.min(ahead.rows.len());
                if let Some((reader, row_reader)) = &mut self.rows {
                    row_reader.hurry(reader, &mut ahead.gather)?;
                }
                let last = std::mem::replace(&mut self.gather, ahead.gather);
                self.retire(last);
                &table_rows[self.asked..]
            }
            None => {
                let last = std::mem::take(&mut self.gather);
                self.retire(last);
                self.asked = 0;
                &table_rows[..]
            }
        };
        if left.is_empty() {
            self.pass_waiting(parts);
            return Ok(());
        }
        let Some((reader, row_reader)) = &mut self.rows else { return Ok(()) };
        self.reads += 1;
        let into = match self.asked {
            0 => {
                self.asked = left.len();
                &mut self.gather
            }
            _ => &mut self.rest,
        };
        row_reader.start(reader, left, self.reads << 20, Class::Demand, into)?;
        self.pass_waiting(parts);
        Ok(())
    }

    /// The rows read for prompts that waited, but which this step of `parts` reads past
    /// without taking them (it has other rows as well), are given up.
    fn pass_waiting(&mut self, parts: &[AskPart<'_>]) {
        for (slot, tokens, _) in parts {
            let end = self.position(*slot) + tokens.len() as u32;
            self.drop_waiting(|(of, cell)| of == *slot && cell < end);
        }
    }

    /// Gives up the rows read for the prompts that wait of which `which` says so.
    fn drop_waiting(&mut self, which: impl Fn((u32, u32)) -> bool) {
        while let Some(at) = self.ahead.iter().position(|ahead| ahead.waits.is_some_and(&which)) {
            let ahead = self.ahead.remove(at);
            self.retire(ahead.gather);
        }
    }

    /// The request in `slot` waits for its turn to read its prompt: its first step will most
    /// likely read `tokens` from cell `position`, behind the tokens `before`. Their rows are
    /// read now, behind every read a step waits for, as far as there is room among the prompts
    /// that wait ([`waiting_tokens`]); the step finds them there and reads the rest itself.
    pub(super) fn prompt_waits(
        &mut self,
        slot: u32,
        position: u32,
        before: &[u32],
        tokens: &[u32],
    ) -> Result<(), Error> {
        self.prompt_left(slot);
        let (Some(ngram), Some((reader, row_reader))) = (&self.ngram, &mut self.rows) else {
            return Ok(());
        };
        let waiting = self.ahead.iter().filter(|ahead| ahead.waits.is_some());
        let (kept, held) = waiting.fold((0, 0), |(n, rows), a| (n + 1, rows + a.rows.len()));
        let room = self.waiting.saturating_sub(held.div_ceil(ngram.rows_per_token().max(1)));
        let tokens = &tokens[..tokens.len().min(room)];
        if tokens.is_empty() || kept == WAITING_KEPT {
            return Ok(());
        }
        let recent = &before[before.len().saturating_sub(ngram.ngram_size.saturating_sub(1))..];
        let mut rows = Vec::with_capacity(tokens.len() * ngram.rows_per_token());
        rows_behind(ngram, recent, tokens, &mut rows);
        let mut gather = RowGather::new();
        self.reads += 1;
        row_reader.start(reader, &rows, self.reads << 20, Class::Prefetch, &mut gather)?;
        self.ahead.push(Ahead { rows, gather, waits: Some((slot, position)) });
        Ok(())
    }

    /// The request in `slot` no longer waits: the rows read for it are given up.
    pub(super) fn prompt_left(&mut self, slot: u32) {
        self.drop_waiting(|(of, _)| of == slot);
    }

    /// Says what the next step will most likely be: for each sequence its
    /// slot and its next tokens, in the order the step will have them. The
    /// rows those tokens need are read now, so the step finds them there; a
    /// step with other tokens reads its own.
    pub(super) fn expect(&mut self, next: &[(u32, &[u32])]) -> Result<(), Error> {
        if self.ngram.is_none() {
            return Ok(());
        }
        let mut table_rows = Vec::new();
        for (slot, tokens) in next {
            self.table_rows(*slot, tokens, &mut table_rows)?;
        }
        self.read_ahead(table_rows)
    }

    /// Says what a prompt's next step will most likely read: `tokens` from cell
    /// `position` of the sequence in `slot`. Their rows are read once the step
    /// before has asked for its own ([`NgramFeed::read_hint`]), behind them,
    /// and while it computes.
    pub(super) fn hint(&mut self, slot: u32, position: u32, tokens: Vec<u32>) {
        if self.ngram.is_some() && !tokens.is_empty() {
            self.hint = Some(Hint { slot, position, tokens });
        }
    }

    /// Starts the reads of the hint, if the sequence it is for has come to
    /// where its tokens start; a hint for anywhere else is dropped.
    pub(super) fn read_hint(&mut self) -> Result<(), Error> {
        let Some(hint) = self.hint.take() else { return Ok(()) };
        if self.position(hint.slot) != hint.position {
            return Ok(());
        }
        let mut table_rows = Vec::new();
        self.table_rows(hint.slot, &hint.tokens, &mut table_rows)?;
        self.read_ahead(table_rows)
    }

    /// Reads `table_rows` for a step to come, unless they are being read; the
    /// oldest read ahead beyond [`AHEAD_KEPT`] is given up.
    fn read_ahead(&mut self, table_rows: Vec<u64>) -> Result<(), Error> {
        if self.ahead.iter().any(|ahead| ahead.rows == table_rows) {
            return Ok(());
        }
        let Some((reader, row_reader)) = &mut self.rows else { return Ok(()) };
        let mut gather = RowGather::new();
        self.reads += 1;
        row_reader.start(reader, &table_rows, self.reads << 20, Class::Demand, &mut gather)?;
        self.ahead.push(Ahead { rows: table_rows, gather, waits: None });
        let mut next = self.ahead.iter().enumerate().filter(|(_, ahead)| ahead.waits.is_none());
        if let Some((oldest, _)) = next.next()
            && next.count() >= AHEAD_KEPT
        {
            let oldest = self.ahead.remove(oldest);
            self.retire(oldest.gather);
        }
        Ok(())
    }

    /// Keeps a gather that is given up until its reads at the reader have come back: their
    /// buffers return to the reader's pool. What it has not submitted yet is not read.
    fn retire(&mut self, mut gather: RowGather) {
        if gather.pending() > 0 {
            if let Some((_, row_reader)) = &mut self.rows {
                row_reader.abandon(&mut gather);
            }
            if gather.pending() > 0 {
                self.stale.push(gather);
            }
        }
    }

    /// Hands the reads of table rows that have completed to their gathers.
    /// Never waits.
    pub(super) fn poll(&mut self) {
        let Some((reader, row_reader)) = &mut self.rows else { return };
        reader.poll(&mut self.completions);
        self.completed += self.completions.len() as u64;
        for completion in self.completions.drain(..) {
            let mut left = row_reader.accept(reader, &mut self.gather, completion);
            if let Some(completion) = left.take() {
                left = row_reader.accept(reader, &mut self.rest, completion);
            }
            for ahead in &mut self.ahead {
                let Some(completion) = left.take() else { break };
                left = row_reader.accept(reader, &mut ahead.gather, completion);
            }
            for stale in &mut self.stale {
                let Some(completion) = left.take() else { break };
                left = row_reader.accept(reader, stale, completion);
            }
        }
        self.stale.retain(|gather| gather.pending() > 0);
    }

    /// The reads of table rows that have completed so far.
    pub(super) fn completed(&self) -> u64 {
        self.completed
    }

    /// Whether the rows of the step have arrived.
    pub(super) fn is_done(&self) -> bool {
        self.gather.is_done() && self.rest.is_done()
    }

    /// The rows of the layer at `at` for all tokens of the step, in token and head order, once
    /// they have arrived. The step's requested rows are in `[token][layer][head]` order; this
    /// copies one layer out of them by stride. With one layer the copy is the whole step.
    pub(super) fn rows(&self, at: usize) -> Result<Vec<u8>, Error> {
        let failed = |error| Error::invalid(format!("reading rows of the n-gram table: {error}"));
        self.gather.result().map_err(failed)?;
        self.rest.result().map_err(failed)?;
        let (rows, rest) = (self.gather.rows(), self.rest.rows());
        let each = rows.len().checked_div(self.gather.n_rows()).unwrap_or(0);
        let head = &rows[..self.asked * each];
        if self.ngram.as_ref().is_none_or(|g| g.layers.len() <= 1) {
            let mut out = Vec::with_capacity(head.len() + rest.len());
            out.extend_from_slice(head);
            out.extend_from_slice(rest);
            return Ok(out);
        }
        let ngram = self.ngram.as_ref().expect("a table with several layers");
        let step_rows = ngram.rows_per_token();
        let layer_rows = ngram.n_heads();
        let total = self.asked + self.rest.n_rows();
        let tokens = total / step_rows;
        let mut out = Vec::with_capacity(tokens * layer_rows * each);
        for token in 0..tokens {
            let first = token * step_rows + at * layer_rows;
            for row in first..first + layer_rows {
                let source = match row < self.asked {
                    true => &rows[row * each..(row + 1) * each],
                    false => {
                        let rest_row = row - self.asked;
                        &rest[rest_row * each..(rest_row + 1) * each]
                    }
                };
                out.extend_from_slice(source);
            }
        }
        Ok(out)
    }

    /// The rows of a sequence that are certain are now behind it.
    pub(super) fn advance(&mut self, slot: u32, tokens: &[u32]) {
        let keep = self.ngram.as_ref().map_or(0, |g| g.ngram_size.saturating_sub(1));
        let sequence = &mut self.sequences[slot as usize];
        sequence.position += tokens.len() as u32;
        sequence.recent.extend_from_slice(tokens);
        let surplus = sequence.recent.len().saturating_sub(keep);
        sequence.recent.drain(..surplus);
    }

    /// The rows of `slot` are a draft window: how many count is said by
    /// [`NgramFeed::settle`].
    pub(super) fn hold(&mut self, slot: u32, tokens: &[u32]) {
        self.windows.push(Window { slot, tokens: tokens.to_vec(), row0: None });
    }

    /// The rows of `slot` are a tree draft window: its tokens are best first,
    /// its first row is step row `row0`, and how many count is said by
    /// [`NgramFeed::settle_with_paths`].
    pub(super) fn hold_tree(&mut self, slot: u32, row0: u32, tokens: &[u32]) {
        self.windows.push(Window { slot, tokens: tokens.to_vec(), row0: Some(row0) });
    }

    /// Settles the draft windows held: `accepted[i]` rows of the `i`-th count.
    pub(super) fn settle(&mut self, accepted: &[u32]) -> Result<(), Error> {
        self.settle_impl(accepted, None)
    }

    /// Settles the draft windows held, with a tree's accepted path rows (step
    /// rows, root first) for each window whose commit carried one.
    pub(super) fn settle_with_paths(
        &mut self,
        accepted: &[u32],
        paths: &[Option<&[u32]>],
    ) -> Result<(), Error> {
        if paths.len() != self.windows.len() {
            return Err(Error::invalid(format!(
                "{} paths for {} draft windows",
                paths.len(),
                self.windows.len()
            )));
        }
        self.settle_impl(accepted, Some(paths))
    }

    fn settle_impl(
        &mut self,
        accepted: &[u32],
        paths: Option<&[Option<&[u32]>]>,
    ) -> Result<(), Error> {
        if accepted.len() != self.windows.len() {
            return Err(Error::invalid(format!(
                "{} outcomes for {} draft windows",
                accepted.len(),
                self.windows.len()
            )));
        }
        for (window, count) in self.windows.iter().zip(accepted) {
            if *count as usize > window.tokens.len() {
                return Err(Error::invalid(format!(
                    "{count} accepted rows of a window of {}",
                    window.tokens.len()
                )));
            }
        }
        let windows = std::mem::take(&mut self.windows);
        for (i, (window, count)) in windows.iter().zip(accepted).enumerate() {
            let path = paths.and_then(|paths| paths.get(i)).and_then(|path| *path);
            match path {
                Some(path) => {
                    let row0 = window.row0.ok_or_else(|| {
                        Error::invalid("a tree path for a window that is not a tree")
                    })?;
                    if path.len() != *count as usize {
                        return Err(Error::invalid(format!(
                            "{} path rows for {count} accepted rows",
                            path.len()
                        )));
                    }
                    let mut tokens = Vec::with_capacity(path.len());
                    for &row in path {
                        let local = row.checked_sub(row0).ok_or_else(|| {
                            Error::invalid(format!("tree path row {row} before window row {row0}"))
                        })? as usize;
                        let token = window.tokens.get(local).copied().ok_or_else(|| {
                            Error::invalid(format!(
                                "tree path row {row} of a window of {} rows",
                                window.tokens.len()
                            ))
                        })?;
                        tokens.push(token);
                    }
                    self.advance(window.slot, &tokens);
                }
                None => self.advance(window.slot, &window.tokens[..*count as usize]),
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::pipeline::shape::{HashedTokens, LookupLayer};

    /// A feed of `slots` sequences without a table: what it knows of the sequences alone.
    fn feed(slots: usize) -> NgramFeed {
        NgramFeed {
            ngram: None,
            rows: None,
            gather: RowGather::new(),
            ahead: Vec::new(),
            hint: None,
            asked: 0,
            rest: RowGather::new(),
            stale: Vec::new(),
            waiting: 0,
            reads: 0,
            completed: 0,
            completions: Vec::new(),
            sequences: (0..slots).map(|_| Sequence { position: 0, recent: Vec::new() }).collect(),
            windows: Vec::new(),
        }
    }

    /// Rows of a sequence that start somewhere else than the sequence is are a fault of that
    /// sequence alone (#291): the feed names its slot and moves it to the rows, and the other
    /// sequences go on where they are.
    #[test]
    fn rows_that_start_elsewhere_than_their_sequence_are_its_fault_alone() {
        let mut feed = feed(3);
        feed.advance(0, &[5, 6, 7]);
        feed.advance(1, &[8, 9]);
        assert_eq!(feed.begin_sequence(0, 3).unwrap(), None);
        let fault = feed.begin_sequence(1, 7).unwrap().expect("slot 1 is at cell 2");
        assert_eq!(fault.slot, 1);
        assert_eq!(
            fault.message,
            "the rows of slot 1 start at cell 7 and its sequence is at cell 2"
        );
        assert_eq!((feed.position(0), feed.position(1)), (3, 7));
        assert!(feed.sequences[1].recent.is_empty());
        // A sequence that starts at cell 0 starts over, wherever it was.
        assert_eq!(feed.begin_sequence(0, 0).unwrap(), None);
        assert_eq!(feed.position(0), 0);
        assert!(feed.begin_sequence(3, 1).is_err(), "no slot 3");
    }

    #[test]
    fn a_tree_window_reads_and_settles_its_accepted_path() {
        let tokens = [10u32, 20, 30, 40];
        let parents = [-1i32, 0, 0, 1];
        let (mut feed, _) = feed_with_table("tree");
        let expected = {
            let ngram = feed.ngram.as_ref().unwrap();
            let mut rows = Vec::new();
            rows.extend(ngram.rows_of(0, 10, &[]));
            rows.extend(ngram.rows_of(0, 20, &[10]));
            rows.extend(ngram.rows_of(0, 30, &[10]));
            rows.extend(ngram.rows_of(0, 40, &[10, 20]));
            rows
        };
        let mut got = Vec::new();
        feed.table_rows_tree(0, &tokens, &parents, &mut got).unwrap();
        assert_eq!(got, expected);
        // The accepted path is root row 10 -> node row 12 (token 30).
        feed.hold_tree(0, 10, &tokens);
        feed.settle_with_paths(&[2], &[Some(&[10, 12])]).unwrap();
        assert_eq!(feed.position(0), 2);
        assert_eq!(feed.sequences[0].recent, vec![10, 30]);
    }

    /// A feed of the synthetic model's table, and its shape. Each feed has a file of its own:
    /// tests that run at once and wrote one file cut it under the other's mapping.
    fn feed_with_table(name: &str) -> (NgramFeed, Shape) {
        static FEEDS: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        let number = FEEDS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let file = format!("ngram-{name}-{}-{number}.gguf", std::process::id());
        let path = std::env::temp_dir().join(file);
        std::fs::write(&path, crate::qwen4exp::synthetic::Synthetic::small(1).bytes()).unwrap();
        let gguf = Gguf::open(&path).unwrap();
        let (_, shape) = super::super::describe(&gguf).unwrap();
        // The reader opens the file again; it reads on from what it opened.
        let feed =
            NgramFeed::open((&gguf, &ModelCopies::default()), &shape, 0, 96, 2, &[]).unwrap();
        let _ = std::fs::remove_file(&path);
        (feed, shape)
    }

    /// The reader of the table asks the drive for the rows a step waits for ROW_DEPTH deep, and
    /// the rows of a prompt that waits keep the default depth of guesses. At 32 the drive gave
    /// 89K reads a second of 4 KiB, at 128 212K. (The synthetic table is a few KiB and its rows
    /// merge into one read, so this one has a table of scattered blocks of its own.)
    #[test]
    fn the_rows_of_a_step_are_read_deep_and_those_of_a_waiting_prompt_are_not() {
        use ares_gguf::GgufBuilder;
        use ares_io::RowTable;

        const ROWS: u64 = 3000;
        let default = ares_io::Config::default();
        let table: Vec<u8> = (0..ROWS * 4096).map(|i| (i % 251) as u8).collect();
        let path = std::env::temp_dir().join(format!("ngram-deep-{}.gguf", std::process::id()));
        let builder = GgufBuilder::new().str("general.architecture", "testrows").tensor(
            "table.weight",
            &[2048, ROWS],
            ares_core::GgmlType::F16,
            table,
        );
        std::fs::write(&path, builder.build()).unwrap();
        let gguf = Gguf::open(&path).unwrap();

        // Every third row: no two share a read. The I/O thread is held while the reads are
        // queued, so that what it starts when it is let go shows the depth it may go to.
        let ids: Vec<u64> = (0..ROWS / 3).map(|i| 3 * i).collect();
        for class in [Class::Demand, Class::Prefetch] {
            let reader = open_rows_reader(&gguf, &ModelCopies::default()).unwrap();
            // Direct reads go deep; a file read through the page cache (tmpfs) keeps the default.
            let direct = reader.files().iter().all(|f| f.mode == ares_io::IoMode::Direct);
            let most = match (class, direct) {
                (Class::Demand, true) => ROW_DEPTH,
                _ => default.queue_depth,
            };
            let rows = RowTable::for_reader(&reader, gguf.tensor("table.weight").unwrap()).unwrap();
            let mut rows = RowReader::new(&reader, rows, 0);
            let mut gather = RowGather::new();
            let hold = reader.hold();
            rows.start(&reader, &ids, 0, class, &mut gather).unwrap();
            drop(hold);
            while !gather.is_done() {
                let done = reader.wait_any(std::time::Duration::from_secs(20)).unwrap();
                assert!(rows.accept(&reader, &mut gather, done).is_none());
            }
            gather.result().unwrap();
            let peak = reader.stats().peak_in_flight;
            match class {
                Class::Demand if direct => assert!(peak > 3 * default.queue_depth, "{peak}"),
                _ => assert!(peak > 8, "{peak}"),
            }
            assert!(peak <= most, "{peak} at once, at most {most}");
        }
        let _ = std::fs::remove_file(&path);
    }

    fn wait_done(feed: &mut NgramFeed) {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(20);
        loop {
            feed.poll();
            if feed.is_done() {
                return;
            }
            assert!(std::time::Instant::now() < deadline, "the rows do not arrive");
            std::thread::sleep(std::time::Duration::from_micros(200));
        }
    }

    fn wait(feed: &mut NgramFeed) -> Vec<u8> {
        wait_done(feed);
        feed.rows(0).unwrap().to_vec()
    }

    fn two_layer_lookup(shape: &Shape) -> Lookup {
        let table = shape.lookup.as_ref().expect("the synthetic table");
        Lookup {
            ngram_size: 3,
            heads_per_ngram: 2,
            conv_kernel: 1,
            image_token: Lookup::NO_TOKEN,
            row_dim: table.row_dim,
            layers: vec![
                LookupLayer {
                    layer: 1,
                    multipliers: vec![3, 5, 7],
                    head_vocab: vec![17, 19, 23, 29],
                    head_offset: vec![0, 17, 36, 59],
                },
                LookupLayer {
                    layer: 4,
                    multipliers: vec![11, 13, 17],
                    head_vocab: vec![31, 37, 41, 43],
                    head_offset: vec![88, 119, 156, 197],
                },
            ],
            tokens: HashedTokens::Mapped { map: Arc::from((0..8u32).collect::<Vec<_>>()), pad: 2 },
            table_rows: table.table_rows,
            table_type: table.table_type,
            table_factor: table.table_factor,
        }
    }

    fn feed_with_two_layers(name: &str) -> (NgramFeed, Lookup, Vec<Vec<u8>>) {
        static FEEDS: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        let number = FEEDS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let file = format!("ngram-two-{name}-{}-{number}.gguf", std::process::id());
        let path = std::env::temp_dir().join(file);
        std::fs::write(&path, crate::qwen4exp::synthetic::Synthetic::small(1).bytes()).unwrap();
        let gguf = Gguf::open(&path).unwrap();
        let (_, mut shape) = super::super::describe(&gguf).unwrap();
        let lookup = two_layer_lookup(&shape);
        shape.lookup = Some(lookup.clone());
        let info = gguf.tensor(Lookup::TABLE).unwrap();
        let data = gguf.data(info);
        let row_bytes = lookup.table_type.bytes_for(lookup.row_dim as u64).unwrap() as usize;
        assert_eq!(data.len(), row_bytes * lookup.table_rows as usize);
        let table = data.chunks_exact(row_bytes).map(|row| row.to_vec()).collect::<Vec<Vec<u8>>>();
        let feed =
            NgramFeed::open((&gguf, &ModelCopies::default()), &shape, 0, 96, 2, &[]).unwrap();
        let _ = std::fs::remove_file(&path);
        (feed, lookup, table)
    }

    fn expected_layer_rows(
        lookup: &Lookup,
        table: &[Vec<u8>],
        at: usize,
        recent: &[u32],
        tokens: &[u32],
    ) -> Vec<u8> {
        let mut before = recent.to_vec();
        let mut out = Vec::new();
        for &token in tokens {
            for row in lookup.rows_of(at, token, &before) {
                out.extend_from_slice(&table[row as usize]);
            }
            before.push(token);
        }
        out
    }

    /// The rows of a step after `first`, read as it asks, without a hint.
    fn plain_rows(first: &[u32], step: &[u32]) -> Vec<u8> {
        let (mut plain, _) = feed_with_table("plain");
        assert!(plain.begin_sequence(0, 0).unwrap().is_none());
        plain.ask(&[(0, first)]).unwrap();
        plain.advance(0, first);
        wait(&mut plain);
        assert!(plain.begin_sequence(0, first.len() as u32).unwrap().is_none());
        plain.ask(&[(0, step)]).unwrap();
        wait(&mut plain)
    }

    /// The bytes of each layer of a two-layer mapped table come out token by token, layer by
    /// layer, for a step of two sequences.
    #[test]
    fn two_layers_give_each_layers_rows_for_a_step_of_two_sequences() {
        let (mut feed, lookup, table) = feed_with_two_layers("two-step");
        let recent0 = [1u32, 2];
        let recent1 = [3u32];
        feed.advance(0, &recent0);
        feed.advance(1, &recent1);
        let tokens0 = [4u32, 5, 6];
        let tokens1 = [7u32, 0];
        feed.ask(&[(0, &tokens0), (1, &tokens1)]).unwrap();
        wait_done(&mut feed);
        for at in 0..2 {
            let mut want = expected_layer_rows(&lookup, &table, at, &recent0, &tokens0);
            want.extend(expected_layer_rows(&lookup, &table, at, &recent1, &tokens1));
            assert_eq!(feed.rows(at).unwrap(), want, "layer {at}");
        }
        assert_ne!(feed.rows(0).unwrap(), feed.rows(1).unwrap());
    }

    /// A read ahead for fewer or more tokens is a prefix of the step's rows only in token-outer
    /// order; each layer's bytes are the same with and without it.
    #[test]
    fn two_layers_find_a_read_ahead_as_a_prefix_in_token_order() {
        let first = [1u32, 0, 2, 3];
        let next = [4u32, 5, 6, 7, 1, 2, 3, 0];
        for (hinted, asked) in [(next.len(), next.len()), (next.len(), 4), (4, next.len())] {
            let (mut feed, lookup, table) = feed_with_two_layers("two-ahead");
            assert!(feed.begin_sequence(0, 0).unwrap().is_none());
            feed.ask(&[(0, &first)]).unwrap();
            feed.advance(0, &first);
            wait_done(&mut feed);
            feed.hint(0, first.len() as u32, next[..hinted].to_vec());
            feed.read_hint().unwrap();
            assert_eq!(feed.ahead.len(), 1);
            let reads = feed.reads;
            feed.ask(&[(0, &next[..asked])]).unwrap();
            assert!(feed.ahead.is_empty());
            let own = u64::from(asked > hinted);
            assert_eq!(feed.reads, reads + own, "hinted {hinted}, asked {asked}");
            assert_eq!(
                feed.rest.n_rows(),
                (asked - hinted.min(asked)) * lookup.rows_per_token(),
                "hinted {hinted}, asked {asked}"
            );
            wait_done(&mut feed);
            for at in 0..2 {
                let want = expected_layer_rows(&lookup, &table, at, &first, &next[..asked]);
                assert_eq!(
                    feed.rows(at).unwrap(),
                    want,
                    "layer {at}, hinted {hinted}, asked {asked}"
                );
            }
        }
    }

    /// A two-layer mapped table reads the rows of a tree window by each node's path and settles
    /// the accepted path.
    #[test]
    fn two_layers_read_a_tree_windows_rows_and_settle_its_path() {
        let tokens = [1u32, 2, 3, 4];
        let parents = [-1i32, 0, 0, 1];
        let contexts: [&[u32]; 4] = [&[], &[1], &[1], &[1, 2]];
        let (mut feed, lookup, table) = feed_with_two_layers("two-tree");
        feed.ask_parts(&[(0, &tokens, Some(&parents))]).unwrap();
        wait_done(&mut feed);
        for at in 0..2 {
            let mut want = Vec::new();
            for (&token, context) in tokens.iter().zip(contexts) {
                for row in lookup.rows_of(at, token, context) {
                    want.extend_from_slice(&table[row as usize]);
                }
            }
            assert_eq!(feed.rows(at).unwrap(), want, "layer {at}");
        }
        feed.hold_tree(0, 10, &tokens);
        feed.settle_with_paths(&[2], &[Some(&[10, 12])]).unwrap();
        assert_eq!(feed.position(0), 2);
        assert_eq!(feed.sequences[0].recent, vec![1, 3]);
    }

    /// A rejected draft window leaves no trace in a two-layer mapped feed.
    #[test]
    fn a_rejected_window_leaves_no_trace_with_two_layers() {
        let (mut feed, lookup, table) = feed_with_two_layers("two-reject");
        let window = [1u32, 2, 3, 4];
        feed.ask(&[(0, &window)]).unwrap();
        wait_done(&mut feed);
        feed.hold(0, &window);
        feed.settle(&[1]).unwrap();
        assert_eq!(feed.position(0), 1);
        assert_eq!(feed.sequences[0].recent, vec![1]);
        let next = [5u32, 6];
        feed.ask(&[(0, &next)]).unwrap();
        wait_done(&mut feed);
        for at in 0..2 {
            let want = expected_layer_rows(&lookup, &table, at, &[1], &next);
            assert_eq!(feed.rows(at).unwrap(), want, "layer {at}");
        }
    }

    /// `most_bytes` counts the table rows of every layer; checkpoints still keep only the
    /// last tokens, so their bytes do not change with the layer count.
    #[test]
    fn most_bytes_counts_every_layer_and_checkpoints_do_not() {
        let base = Lookup {
            ngram_size: 3,
            heads_per_ngram: 8,
            conv_kernel: 4,
            image_token: 0,
            row_dim: 128,
            layers: vec![LookupLayer {
                layer: 1,
                multipliers: vec![1, 2, 3],
                head_vocab: vec![10_000_000; 16],
                head_offset: (0..16).map(|h| h * 10_000_000).collect(),
            }],
            tokens: HashedTokens::Plain { cut: 0 },
            table_rows: 160_000_000,
            table_type: ares_core::GgmlType::Q8_0,
            table_factor: 1.0,
        };
        let double = Lookup {
            layers: vec![
                base.layers[0].clone(),
                LookupLayer { layer: 2, ..base.layers[0].clone() },
            ],
            ..base.clone()
        };
        assert_eq!(double.rows_per_token(), 2 * base.rows_per_token());
        assert_eq!(saved_bytes(Some(&double)), saved_bytes(Some(&base)));
        let (cache, tokens) = (16 << 20, 32u32);
        let row_bytes = double.table_type.bytes_for(double.row_dim as u64).unwrap() as usize;
        let token_rows = (1 + AHEAD_KEPT) * tokens as usize + waiting_tokens(tokens);
        let gathers = 1 + AHEAD_KEPT + WAITING_KEPT;
        let rows = token_rows * double.rows_per_token();
        let want = RowReader::most_bytes(row_bytes, cache, gathers, rows) + rows as u64 * 8;
        assert_eq!(most_bytes(Some(&double), cache, tokens), want);
        assert!(most_bytes(Some(&double), cache, tokens) > most_bytes(Some(&base), cache, tokens));
    }

    /// The rows of a prompt's next step, said before the step before is handed over, are read
    /// behind that step's own: the next step finds the rows it would have read, and reads
    /// nothing more, also when it came out shorter than said; when it came out wider, it
    /// reads only the rows past the hint's.
    #[test]
    fn a_prompts_next_step_finds_its_rows_read_ahead() {
        let shape = crate::qwen4exp::synthetic::Shape::small();
        let tokens = shape.tokens(96, 7);
        let (first, next) = tokens.split_at(32);
        for (hinted, asked) in [(next.len(), next.len()), (next.len(), 16), (16, next.len())] {
            let (mut feed, _) = feed_with_table("hinted");
            // A hint for a place the sequence is not at is dropped.
            feed.hint(0, 31, next[..hinted].to_vec());
            assert!(feed.begin_sequence(0, 0).unwrap().is_none());
            feed.ask(&[(0, first)]).unwrap();
            feed.advance(0, first);
            feed.read_hint().unwrap();
            assert!(feed.ahead.is_empty());
            // The hint said as the step is handed over.
            feed.hint(0, 32, next[..hinted].to_vec());
            feed.read_hint().unwrap();
            assert_eq!(feed.ahead.len(), 1);
            wait(&mut feed);
            let reads = feed.reads;
            assert!(feed.begin_sequence(0, 32).unwrap().is_none());
            feed.ask(&[(0, &next[..asked])]).unwrap();
            assert!(feed.ahead.is_empty());
            let own = if asked > hinted { 1 } else { 0 };
            assert_eq!(feed.reads, reads + own, "the step read only what the hint did not");
            let heads = feed.ngram.as_ref().unwrap().n_heads();
            assert_eq!(feed.rest.n_rows(), (asked - hinted.min(asked)) * heads);
            assert_eq!(wait(&mut feed), plain_rows(first, &next[..asked]), "{hinted} {asked}");
        }
    }

    /// The rows of a prompt that waits are read when it takes its slot, whatever steps run until
    /// its turn, and its first pass finds them there: as many as were said, fewer, or more.
    #[test]
    fn a_prompt_that_waits_has_its_rows_read_before_its_turn() {
        let shape = crate::qwen4exp::synthetic::Shape::small();
        let tokens = shape.tokens(96, 7);
        let (first, next) = tokens.split_at(32);
        let other = shape.tokens(3, 11);
        for (said, asked) in [(next.len(), next.len()), (next.len(), 16), (16, next.len())] {
            let (mut feed, _) = feed_with_table("waits");
            feed.prompt_waits(1, 32, first, &next[..said]).unwrap();
            // Rounds of another sequence, each with the next one's rows read ahead.
            for (at, token) in other.iter().enumerate() {
                assert!(feed.begin_sequence(0, at as u32).unwrap().is_none());
                feed.ask(&[(0, &[*token])]).unwrap();
                feed.advance(0, &[*token]);
                for guess in 0..4 {
                    feed.expect(&[(0, &[guess])]).unwrap();
                }
                wait(&mut feed);
            }
            assert_eq!(feed.ahead.len(), 1 + AHEAD_KEPT);
            let reads = feed.reads;
            // The slot goes on from a checkpoint of the first 32 tokens.
            let saved = feed.saved_at(32, first);
            feed.restore(1, &saved).unwrap();
            feed.ask(&[(1, &next[..asked])]).unwrap();
            let own = if asked > said { 1 } else { 0 };
            assert_eq!(feed.reads, reads + own, "the pass read only what was not said");
            assert!(feed.ahead.iter().all(|ahead| ahead.waits.is_none()));
            assert_eq!(wait(&mut feed), plain_rows(first, &next[..asked]), "{said} {asked}");
        }
    }

    fn check_waiting_bound(mut make: impl FnMut(&str) -> NgramFeed, tokens: &[u32]) {
        let waiting = |feed: &NgramFeed| -> Vec<(u32, usize)> {
            let per_token = feed.ngram.as_ref().unwrap().rows_per_token();
            let kept =
                feed.ahead.iter().filter_map(|a| Some((a.waits?.0, a.rows.len() / per_token)));
            kept.collect()
        };
        // Room for 96 tokens together.
        let mut feed = make("bounded");
        feed.prompt_waits(0, 0, &[], &tokens[..60]).unwrap();
        feed.prompt_waits(1, 0, &[], &tokens[..60]).unwrap();
        assert_eq!(waiting(&feed), [(0, 60), (1, 36)]);
        feed.prompt_waits(2, 0, &[], &tokens[..60]).unwrap();
        assert_eq!(waiting(&feed), [(0, 60), (1, 36)]);
        feed.prompt_left(0);
        assert_eq!(waiting(&feed), [(1, 36)]);
        // Another request in the slot.
        feed.prompt_waits(1, 0, &[], &tokens[..8]).unwrap();
        assert_eq!(waiting(&feed), [(1, 8)]);
        // A step with a row of another sequence before the prompt's takes nothing of it.
        feed.ask(&[(0, &tokens[..1]), (1, &tokens[..8])]).unwrap();
        assert!(waiting(&feed).is_empty());
        let mut plain = make("plain-beside");
        plain.ask(&[(0, &tokens[..1]), (1, &tokens[..8])]).unwrap();
        assert_eq!(wait(&mut feed), wait(&mut plain));
        // A replay in front of it leaves it.
        let mut feed = make("replay");
        feed.prompt_waits(1, 32, &tokens[..32], &tokens[32..64]).unwrap();
        feed.advance(1, &tokens[..16]);
        feed.ask(&[(1, &tokens[16..32])]).unwrap();
        assert_eq!(waiting(&feed), [(1, 32)]);
        wait(&mut feed);
        // Eight prompts at most.
        let mut many = make("many");
        for slot in 0..12 {
            many.prompt_waits(slot, 0, &[], &tokens[..2]).unwrap();
        }
        assert_eq!(waiting(&many).len(), WAITING_KEPT);
    }

    /// What is read for prompts that wait stays within its bound, and goes when the request
    /// leaves, when its slot has another, and when a step reads past it with other rows beside.
    #[test]
    fn rows_of_prompts_that_wait_are_bounded_and_given_up() {
        let shape = crate::qwen4exp::synthetic::Shape::small();
        let tokens = shape.tokens(96, 7);
        check_waiting_bound(|name| feed_with_table(name).0, &tokens);
        check_waiting_bound(|name| feed_with_two_layers(name).0, &tokens);
    }

    /// #343: the engine's limit counts what the feed holds for the widest step: for a pass of
    /// 32 768 tokens of the 35B's table (16 rows a token, 136 bytes a row), the rows of the
    /// step's gathers and those read ahead, and a window of read buffers, not one buffer of
    /// 4 KiB for each of its 524 288 rows (2 GiB a gather before).
    #[test]
    fn the_limit_counts_the_rows_of_the_widest_steps_gathers_and_a_window_of_reads() {
        let ngram = Lookup {
            ngram_size: 3,
            heads_per_ngram: 8,
            conv_kernel: 4,
            image_token: 0,
            row_dim: 128,
            layers: vec![crate::pipeline::shape::LookupLayer {
                layer: 1,
                multipliers: vec![1, 2, 3],
                head_vocab: vec![10_000_000; 16],
                head_offset: (0..16).map(|h| h * 10_000_000).collect(),
            }],
            tokens: crate::pipeline::shape::HashedTokens::Plain { cut: 0 },
            table_rows: 160_000_000,
            table_type: ares_core::GgmlType::Q8_0,
            table_factor: 1.0,
        };
        assert_eq!(most_bytes(None, 16 << 20, 32768), 0);
        let rows = 32768 * 16u64;
        let bytes = most_bytes(Some(&ngram), 16 << 20, 32768);
        let gathers = 1 + AHEAD_KEPT as u64;
        let waiting = 16_384 * 16 * 136;
        assert!(bytes > (16 << 20) + ares_io::READ_WINDOW as u64 + gathers * rows * 136 + waiting);
        assert!(bytes < 450 << 20, "{bytes}");
        // A step of one token holds little beside the cache and the window.
        let one = most_bytes(Some(&ngram), 16 << 20, 1);
        assert!(one < (16 << 20) + ares_io::READ_WINDOW as u64 + (4 << 20), "{one}");
    }
}
