//! The Engram row hashes, the SSD reader and cache, and the staging layout of
//! `deepseek41`.
//!
//! DeepSeek-V4.1 has an Engram table, `per_layer_token_embd.weight`: one
//! IQ4_NL table of hundreds of millions of rows, sliced between the Engram
//! layers (`ple.layers`, layers 1 and 14 in the model). A token needs
//! `cols = (ngram_size - 1) * heads_per_ngram` rows of each Engram layer
//! (24 rows of each of the two layers in the model), chosen by
//! [`engram_hash_rows`](crate::deepseek41::reference::engram_hash_rows).
//!
//! This module does three things:
//!
//! - [`hash_rows`] and [`hash_rows_into`] compute the absolute table rows of
//!   one token for one Engram layer with the exact formula of the reference:
//!   raw tokens are mapped through `engram.token_map`, the previous
//!   `ngram_size - 1` mapped tokens (the sequence window) are mixed with the
//!   layer's `multipliers` in wrapping `u64`, and each hash column reads
//!   `offset + rolling % prime`. The layer's `rows_per_layer` offset turns
//!   the layer-relative row into the absolute row of the single global table.
//! - [`EngramFeed`] keeps the per-slot sequence position and recent mapped
//!   tokens, hashes the rows of a step (or a read-ahead hint), reads them
//!   through [`RowReader`] with a [`RowCache`], and packs them into
//!   [`StagedRows`].
//! - [`StagedRows`] holds the staged bytes in the layout the CUDA kernel
//!   expects, one contiguous `[token][column][row_bytes]` block per Engram
//!   layer, layers one after the other. For one layer, pass
//!   `staged = staged.layer(layer_index)` with `rows = tokens * cols`,
//!   `row_bytes`, `row_dim` and `GgmlType::IQ4_NL` to
//!   [`ares_cuda::DeepSeek41Kernels::engram_dequant`]. Its output is
//!   `[token][column][row_dim]` f32 (rounded to bf16), which is the
//!   `cols * row_dim` input of `engram_kv`, giving
//!   `kv [token][(hc + 1) * dim]`; [`ares_cuda::DeepSeek41Kernels::engram_gate`]
//!   then updates each token's `h [token][hc][dim]` in place, with `w` the
//!   `[hc][dim]` `engram_gate.weight` and `eps` the model's RMS epsilon.
//!
//! The kernel never hashes and never finds rows: the host maps the tokens,
//! hashes, reads and stages the rows in this order. The staged rows are
//! `rows = tokens * cols`; `engram_dequant` accepts at most 65535 rows per
//! launch (`MAX_DEQUANT_ROWS`), so a wider step must pass chunks of at most
//! [`StagedRows::dequant_chunk_tokens`] tokens to that kernel. `engram_gate`
//! uses one grid row per token and accepts at most 65535 tokens.
//!
//! **Memory.** Reads are grouped by file block and deduplicated by
//! [`RowTable`] inside [`RowReader`]; [`RowCache`] keeps recently used rows in
//! a fixed budget. [`EngramFeed::ask_rows`] and
//! [`EngramFeed::prefetch_rows`] deduplicate the requested rows across all
//! tokens of a batch and sort them by table row (which is file offset order
//! for the fixed-width table), so a repeated row is read once and the drive
//! sees one offset-ordered list. The temporary dedup plan holds
//! `BATCH_PLAN_OVERHEAD` bytes per requested row until the read starts; the
//! request-to-unique map stays for [`EngramFeed::rows`]. [`RowReader`] also
//! bounds the read buffers held at the reader and reuses aligned buffers from
//! a pool. The feed holds the rows of the current step and up to `AHEAD_KEPT`
//! read-ahead steps, plus a staged copy for [`EngramFeed::rows`];
//! [`most_bytes`] counts all of that for a step of a given size. `RowReader`
//! does not page-lock host memory; the staging copy is ordinary memory for
//! the caller to upload to the device. Allocation of the staging and state
//! vectors goes through `try_reserve_exact`, and every failure names what
//! could not be allocated. I/O and table layout failures are reported with
//! the [`RowReader`] / [`RowTable`] error that caused them.

use std::collections::TryReserveError;
use std::sync::{Arc, Mutex};

use ares_core::GgmlType;
use ares_gguf::Gguf;
use ares_io::Config as IoConfig;
use ares_io::{
    CacheStats, Class, Completion, Key, LayoutError, Reader, RowCache, RowGather, RowReader,
    RowTable,
};
use ares_runtime::SequenceFault;

use crate::deepseek41::config::{Config, Engram};

/// The table tensor of the Engram rows in the GGUF file.
pub const TABLE_TENSOR: &str = "per_layer_token_embd.weight";

/// The most rows one `engram_dequant` launch accepts (`gridDim.x` limit
/// checked by `DeepSeek41Kernels::engram_dequant`).
pub const MAX_DEQUANT_ROWS: usize = 65_535;

/// The most read-ahead steps the feed keeps at once.
const AHEAD_KEPT: usize = 2;

/// Host bytes the deduplicated batch plan holds per requested row while it
/// sorts the requested ids, deduplicates them and builds the map back to the
/// request order: 8 bytes per requested id, 4 per sort entry, 8 per unique id
/// and 4 per map entry.
const BATCH_PLAN_OVERHEAD: usize = 8 + 4 + 8 + 4;

/// One token's Engram request in a batch: its sequence slot, its cell
/// position and its raw vocabulary token.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RowRequest {
    /// The sequence slot the token belongs to.
    pub slot: u32,
    /// The cell position of the token in that sequence.
    pub position: u32,
    /// The raw vocabulary token.
    pub token: u32,
}

/// Why an Engram row, read, hash or feed operation failed.
#[derive(Debug, thiserror::Error)]
pub enum EngramError {
    /// The configuration has Engram weights but the file has no table.
    #[error("the Engram table tensor '{TABLE_TENSOR}' is missing from the model file")]
    MissingTable,
    /// The table tensor is not in the type the Engram kernel decodes.
    #[error("the Engram table is stored as {ty}; the Engram kernel reads IQ4_NL")]
    TableType {
        /// The tensor type found in the file.
        ty: GgmlType,
    },
    /// The table tensor has other dimensions than the configuration.
    #[error(
        "the Engram table has {rows} rows of {row_bytes} bytes; the configuration needs {expected_rows} rows of {expected_row_bytes} bytes"
    )]
    TableShape {
        /// Rows found in the tensor.
        rows: u64,
        /// Bytes per row found in the tensor.
        row_bytes: usize,
        /// Rows the configuration names.
        expected_rows: u64,
        /// Bytes per row the configuration names.
        expected_row_bytes: usize,
    },
    /// The in-memory table has another length than the configuration.
    #[error("the Engram table holds {bytes} bytes; the configuration needs {expected}")]
    TableSize {
        /// Bytes given.
        bytes: usize,
        /// Bytes needed.
        expected: usize,
    },
    /// The table cannot be addressed by rows.
    #[error("the Engram table layout: {0}")]
    Layout(#[from] LayoutError),
    /// The reader could not be opened or a read could not be submitted.
    #[error("reading the Engram table: {0}")]
    Io(#[from] ares_io::Error),
    /// A read that was submitted failed while the feed waited for its rows.
    #[error("reading rows of the Engram table failed: {0}")]
    Read(String),
    /// An operation needs an Engram table but the model has none.
    #[error("the model has no Engram table; cannot {what}")]
    NoTable {
        /// The operation that needs a table.
        what: &'static str,
    },
    /// A slot outside the session.
    #[error("slot {slot} is outside the session of {slots} slots")]
    Slot {
        /// The slot asked for.
        slot: u32,
        /// The slots the feed has.
        slots: usize,
    },
    /// A token outside the vocabulary.
    #[error("token {token} is outside the vocabulary of {vocab}")]
    Token {
        /// The token id.
        token: u32,
        /// The vocabulary size.
        vocab: usize,
    },
    /// An Engram layer index outside the configured layers.
    #[error("Engram layer index {index} is outside the {layers} Engram layers")]
    Layer {
        /// The index asked for.
        index: usize,
        /// The number of Engram layers.
        layers: usize,
    },
    /// An index outside a staged sequence or row.
    #[error("{what} index {index} is outside {len}")]
    Index {
        /// What was indexed.
        what: &'static str,
        /// The index asked for.
        index: usize,
        /// The number of entries.
        len: usize,
    },
    /// A hash column whose row is beyond the layer's table.
    #[error(
        "Engram hash column {column} of layer index {layer_index} gives row {row}, outside the layer's {rows} rows"
    )]
    HashRow {
        /// The Engram layer index.
        layer_index: usize,
        /// The column inside the layer.
        column: usize,
        /// The row the column gave.
        row: u64,
        /// The rows the layer has.
        rows: u64,
    },
    /// The sequence has fewer mapped tokens than the position needs.
    #[error("position {pos} needs {need} recent mapped tokens, but the sequence holds {have}")]
    Recent {
        /// The position being hashed.
        pos: usize,
        /// The number of recent tokens the hash needs.
        need: usize,
        /// The number of recent tokens the sequence has.
        have: usize,
    },
    /// The configuration or a state byte does not describe a usable Engram.
    #[error("invalid Engram configuration: {0}")]
    Invalid(String),
    /// A count, row or byte size does not fit.
    #[error("Engram {what} overflows")]
    Overflow {
        /// What overflowed.
        what: &'static str,
    },
    /// An allocation failed.
    #[error("cannot allocate {bytes} bytes for {what}: {reason}")]
    Memory {
        /// What was being allocated.
        what: &'static str,
        /// The bytes asked for.
        bytes: usize,
        /// Why the allocation failed.
        reason: String,
    },
    /// The feed state or the bytes being restored do not agree.
    #[error("the Engram sequence state is invalid: {0}")]
    State(String),
    /// The rows of the current step have not arrived yet.
    #[error("the Engram rows of the step are not ready")]
    NotReady,
}

/// The result type of this module.
pub type Result<T> = std::result::Result<T, EngramError>;

/// What the Engram row cache was planned for and what it actually holds,
/// with the memory pressure and allocation failures it met.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RowCacheSnapshot {
    /// Bytes the plan chose for the row cache after `--ram` and its cap.
    pub planned: usize,
    /// The explicit cap the cache may never exceed.
    pub limit: usize,
    /// Bytes of row cache in use / allowed now.
    pub budget: usize,
    /// Rows the cache can hold at `budget`.
    pub capacity: usize,
    /// Bytes of one table row and its bookkeeping slot.
    pub row_bytes: usize,
    /// Times the cache was shrunk under memory pressure.
    pub shrinks: u64,
    /// Times the cache was grown within its cap.
    pub grows: u64,
    /// Allocation failures reported by the cache.
    pub failures: u64,
    /// Why the last allocation failed, if any.
    pub last_failure: Option<String>,
}

/// Shared report written by the Engram feed of a device part and read by the
/// loader's log.
#[derive(Debug, Default)]
pub struct RowCacheReport {
    state: Mutex<RowCacheSnapshot>,
}

impl RowCacheReport {
    /// A report before a cache is opened.
    pub fn new() -> Self {
        Self::default()
    }

    /// The report as it stands now.
    pub fn snapshot(&self) -> RowCacheSnapshot {
        self.state.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    pub(crate) fn prepare(&self, planned: usize, limit: usize) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.planned = planned;
        state.limit = limit;
        state.budget = planned;
    }

    pub(crate) fn note_failure(&self, reason: String) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.failures = state.failures.saturating_add(1);
        state.last_failure = Some(reason);
    }

    pub(crate) fn note_budget(
        &self,
        budget: usize,
        capacity: usize,
        row_bytes: usize,
        shrink: bool,
        grow: bool,
    ) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.budget = budget;
        state.capacity = capacity;
        state.row_bytes = row_bytes;
        if shrink {
            state.shrinks = state.shrinks.saturating_add(1);
        }
        if grow {
            state.grows = state.grows.saturating_add(1);
        }
    }
}

/// How a device part opens the Engram row cache: the planned budget within
/// the explicit cap, and the report the loader reads after the part opens.
#[derive(Clone, Debug, Default)]
pub struct EngramCache {
    /// Bytes planned for the cache within the `--ram` hole.
    pub budget: usize,
    /// The explicit cap the cache may never exceed.
    pub limit: usize,
    /// Where the open's pressure and failures are written.
    pub report: Option<Arc<RowCacheReport>>,
}

/// The bytes of one IQ4_NL Engram row for `e.row_dim` values, and the check
/// that the kernel can decode it (`row_dim` a multiple of 32 up to 256, so
/// `row_bytes` is at most 144).
pub fn row_bytes(e: &Engram) -> Result<usize> {
    let row_dim = e.row_dim;
    if row_dim == 0 || !row_dim.is_multiple_of(32) {
        return Err(EngramError::Invalid(format!(
            "row_dim {row_dim} is not a positive multiple of 32"
        )));
    }
    if row_dim > 256 {
        return Err(EngramError::Invalid(format!(
            "row_dim {row_dim} is more than 256, the most the Engram dequant kernel decodes"
        )));
    }
    Ok(row_dim / 32 * 18)
}

fn validate_engram(e: &Engram, vocab: usize) -> Result<usize> {
    if e.layers.is_empty() {
        return Err(EngramError::Invalid("ple.layers is empty".into()));
    }
    if e.ngram_size < 2 {
        return Err(EngramError::Invalid(format!("ngram_size {} is less than 2", e.ngram_size)));
    }
    if e.heads_per_ngram == 0 {
        return Err(EngramError::Invalid("heads_per_ngram is zero".into()));
    }
    if e.rows_per_layer.len() != e.layers.len() {
        return Err(EngramError::Invalid(format!(
            "rows_per_layer has {} entries for {} layers",
            e.rows_per_layer.len(),
            e.layers.len()
        )));
    }
    if e.rows_per_layer.contains(&0) {
        return Err(EngramError::Invalid("an Engram layer has an empty table".into()));
    }
    let cols = (e.ngram_size - 1)
        .checked_mul(e.heads_per_ngram)
        .ok_or(EngramError::Overflow { what: "Engram column count" })?;
    let multipliers = e
        .layers
        .len()
        .checked_mul(e.ngram_size)
        .ok_or(EngramError::Overflow { what: "Engram multiplier count" })?;
    let columns = e
        .layers
        .len()
        .checked_mul(cols)
        .ok_or(EngramError::Overflow { what: "Engram hash column count" })?;
    if e.multipliers.len() != multipliers {
        return Err(EngramError::Invalid(format!(
            "multipliers has {} entries for {} layers of {}-grams",
            e.multipliers.len(),
            e.layers.len(),
            e.ngram_size
        )));
    }
    if e.offsets.len() != columns || e.primes.len() != columns {
        return Err(EngramError::Invalid(format!(
            "offsets has {} and primes has {} entries for {} layers of {cols} columns",
            e.offsets.len(),
            e.primes.len(),
            e.layers.len()
        )));
    }
    if e.primes.contains(&0) {
        return Err(EngramError::Invalid("a hash column has a zero prime".into()));
    }
    if e.token_map.len() != vocab {
        return Err(EngramError::Invalid(format!(
            "token_map has {} entries for a vocabulary of {vocab}",
            e.token_map.len()
        )));
    }
    if e.compressed_vocab == 0 {
        return Err(EngramError::Invalid("compressed_vocab is zero".into()));
    }
    total_table_rows(e)?;
    row_bytes(e)
}

fn total_table_rows(e: &Engram) -> Result<u64> {
    e.rows_per_layer
        .iter()
        .try_fold(0u64, |sum, &rows| sum.checked_add(rows))
        .ok_or(EngramError::Overflow { what: "Engram table row count" })
}

fn reserve<T>(vec: &mut Vec<T>, additional: usize, what: &'static str) -> Result<()> {
    let bytes = additional.saturating_mul(std::mem::size_of::<T>());
    vec.try_reserve_exact(additional).map_err(|error| EngramError::Memory {
        what,
        bytes,
        reason: error.to_string(),
    })
}

fn check_cache_bytes(row_bytes: usize, cache_bytes: usize) -> Result<()> {
    if cache_bytes == 0 {
        return Ok(());
    }
    let capacity = cache_bytes / (row_bytes + 25);
    let bytes =
        capacity.checked_mul(row_bytes).ok_or(EngramError::Overflow { what: "row cache size" })?;
    if bytes > isize::MAX as usize {
        return Err(EngramError::Memory {
            what: "the Engram row cache",
            bytes,
            reason: "the cache is larger than the address space".into(),
        });
    }
    Ok(())
}

/// The absolute row in `per_layer_token_embd.weight` where Engram layer
/// `layer_index` starts: the sum of `rows_per_layer` of the layers before it.
pub fn layer_row_base(e: &Engram, layer_index: usize) -> Result<u64> {
    if layer_index >= e.layers.len() {
        return Err(EngramError::Layer { index: layer_index, layers: e.layers.len() });
    }
    if e.rows_per_layer.len() != e.layers.len() {
        return Err(EngramError::Invalid(format!(
            "rows_per_layer has {} entries for {} layers",
            e.rows_per_layer.len(),
            e.layers.len()
        )));
    }
    e.rows_per_layer[..layer_index].iter().try_fold(0u64, |sum, &rows| {
        sum.checked_add(rows).ok_or(EngramError::Overflow { what: "Engram layer row base" })
    })
}

/// The absolute table rows of one token for Engram layer `layer_index`.
///
/// `current` and `recent` are compressed token ids (mapped through
/// [`Engram::token_map`]), `recent` oldest first; at most the last
/// `ngram_size - 1` are read. `pos` is the cell of the token: when
/// `pos < order`, the order-th previous token is [`Engram::pad_token`].
/// `out` gets `cols = (ngram_size - 1) * heads_per_ngram` rows in the order of
/// [`engram_hash_rows`](crate::deepseek41::reference::engram_hash_rows):
/// for every n-gram order from 1 to `ngram_size - 1`, every head.
pub fn hash_rows_into(
    e: &Engram,
    layer_index: usize,
    pos: usize,
    current: u32,
    recent: &[u32],
    out: &mut Vec<u64>,
) -> Result<()> {
    if layer_index >= e.layers.len() {
        return Err(EngramError::Layer { index: layer_index, layers: e.layers.len() });
    }
    if e.ngram_size < 2 {
        return Err(EngramError::Invalid(format!("ngram_size {} is less than 2", e.ngram_size)));
    }
    if e.heads_per_ngram == 0 {
        return Err(EngramError::Invalid("heads_per_ngram is zero".into()));
    }
    let ngram = e.ngram_size;
    let heads = e.heads_per_ngram;
    let cols = (ngram - 1)
        .checked_mul(heads)
        .ok_or(EngramError::Overflow { what: "Engram column count" })?;
    let multipliers = layer_index
        .checked_mul(ngram)
        .ok_or(EngramError::Overflow { what: "Engram multiplier index" })?;
    let multipliers_end = multipliers
        .checked_add(ngram)
        .ok_or(EngramError::Overflow { what: "Engram multiplier index" })?;
    if e.multipliers.len() < multipliers_end {
        return Err(EngramError::Invalid(format!(
            "multipliers has {} entries for layer index {layer_index} of {ngram}-grams",
            e.multipliers.len()
        )));
    }
    let column_base = layer_index
        .checked_mul(cols)
        .ok_or(EngramError::Overflow { what: "Engram column index" })?;
    let column_end = column_base
        .checked_add(cols)
        .ok_or(EngramError::Overflow { what: "Engram column index" })?;
    if e.offsets.len() < column_end || e.primes.len() < column_end {
        return Err(EngramError::Invalid(format!(
            "offsets has {} and primes has {} entries for layer index {layer_index} with {cols} columns",
            e.offsets.len(),
            e.primes.len()
        )));
    }
    let rows_in_layer = *e.rows_per_layer.get(layer_index).ok_or_else(|| {
        EngramError::Invalid(format!("rows_per_layer has no entry for layer index {layer_index}"))
    })?;
    let need = pos.min(ngram - 1);
    if recent.len() < need {
        return Err(EngramError::Recent { pos, need, have: recent.len() });
    }
    let layer_base = layer_row_base(e, layer_index)?;
    let pad = u64::from(e.pad_token);
    reserve(out, cols, "Engram hash rows")?;
    let mut rolling = u64::from(current).wrapping_mul(e.multipliers[multipliers]);
    for order in 1..ngram {
        let token = if pos < order { pad } else { u64::from(recent[recent.len() - order]) };
        rolling ^= token.wrapping_mul(e.multipliers[multipliers + order]);
        let first = (order - 1) * heads;
        for head in 0..heads {
            let column = first + head;
            let at = column_base + column;
            let prime = e.primes[at];
            if prime == 0 {
                return Err(EngramError::Invalid(format!(
                    "Engram hash column {column} of layer index {layer_index} has a zero prime"
                )));
            }
            let relative = e.offsets[at].checked_add(rolling % prime).ok_or_else(|| {
                EngramError::Invalid(format!(
                    "Engram hash column {column} of layer index {layer_index} overflows its row"
                ))
            })?;
            if relative >= rows_in_layer {
                return Err(EngramError::HashRow {
                    layer_index,
                    column,
                    row: relative,
                    rows: rows_in_layer,
                });
            }
            let absolute = layer_base
                .checked_add(relative)
                .ok_or(EngramError::Overflow { what: "Engram absolute table row" })?;
            out.push(absolute);
        }
    }
    Ok(())
}

/// The absolute table rows of one token for Engram layer `layer_index`; see
/// [`hash_rows_into`].
pub fn hash_rows(
    e: &Engram,
    layer_index: usize,
    pos: usize,
    current: u32,
    recent: &[u32],
) -> Result<Vec<u64>> {
    let mut out = Vec::new();
    hash_rows_into(e, layer_index, pos, current, recent, &mut out)?;
    Ok(out)
}

fn map_token(e: &Engram, token: u32) -> Result<u32> {
    e.token_map
        .get(token as usize)
        .copied()
        .ok_or(EngramError::Token { token, vocab: e.token_map.len() })
}

fn map_tokens(e: &Engram, tokens: &[u32]) -> Result<Vec<u32>> {
    let mut out = Vec::new();
    reserve(&mut out, tokens.len(), "Engram mapped tokens")?;
    for &token in tokens {
        out.push(map_token(e, token)?);
    }
    Ok(out)
}

/// Deduplicates `rows` and sorts them by table row (file offset order for
/// the fixed-width table), returning the unique rows and the map from every
/// requested row index to its unique row index.
fn unique_sorted_rows(rows: &[u64]) -> Result<(Vec<u64>, Vec<u32>)> {
    let n = rows.len();
    if n == 0 {
        return Ok((Vec::new(), Vec::new()));
    }
    let n32 = u32::try_from(n)
        .map_err(|_| EngramError::Overflow { what: "Engram requested row count" })?;
    let mut order = Vec::new();
    reserve(&mut order, n, "Engram row order")?;
    order.extend(0..n32);
    order.sort_unstable_by_key(|&i| rows[i as usize]);
    let mut unique = Vec::new();
    reserve(&mut unique, n, "Engram unique rows")?;
    let mut map = Vec::new();
    reserve(&mut map, n, "Engram row map")?;
    map.resize(n, 0);
    let mut last: Option<u64> = None;
    for &i in &order {
        let row = rows[i as usize];
        if last != Some(row) {
            unique.push(row);
            last = Some(row);
        }
        map[i as usize] = (unique.len() - 1) as u32;
    }
    Ok((unique, map))
}

/// The bytes a checkpoint keeps of what the feed knows of a sequence, for a
/// model with the Engram block `engram`: 8 bytes of position and count plus
/// the last `ngram_size - 1` mapped tokens.
pub fn saved_bytes(engram: Option<&Engram>) -> u64 {
    engram.map_or(0, |e| 8 + 4 * e.ngram_size.saturating_sub(1) as u64)
}

/// The most bytes the feed of a model with the Engram block `engram` holds
/// with a cache of `cache_bytes` bytes, for a step of at most `tokens`
/// tokens: the row reader's buffers, cache and gathers ([`RowReader::most_bytes`]),
/// the row ids kept for read-ahead, the deduplicated batch plan and the
/// staged output copy of that step.
pub fn most_bytes(engram: Option<&Engram>, cache_bytes: usize, tokens: u32) -> u64 {
    let Some(e) = engram else { return 0 };
    let row_bytes = row_bytes(e).unwrap_or(0);
    let cols = e.ngram_size.saturating_sub(1).saturating_mul(e.heads_per_ngram);
    let rows_per_token = e.layers.len().saturating_mul(cols);
    let rows = (tokens as u64).saturating_mul(rows_per_token as u64);
    let rows_usize = usize::try_from(rows).unwrap_or(usize::MAX);
    let gathers = 1 + AHEAD_KEPT;
    let reader = RowReader::most_bytes(row_bytes, cache_bytes, gathers, rows_usize);
    let ids = (gathers as u64).saturating_mul(rows).saturating_mul(8);
    let staged = rows.saturating_mul(row_bytes as u64);
    let plan = rows.saturating_mul(BATCH_PLAN_OVERHEAD as u64);
    reader.saturating_add(ids).saturating_add(staged).saturating_add(plan)
}

/// The staged rows of one step, in the layout the Engram kernels read.
///
/// For each Engram layer `layer_index` (in `Engram::layers` order), the
/// region `layer(layer_index)` holds `tokens * cols * row_bytes` bytes:
/// token after token, inside a token the `cols` hash rows in
/// `engram_hash_rows` order, each row `row_bytes` bytes. That region is the
/// `staged` input of
/// [`ares_cuda::DeepSeek41Kernels::engram_dequant`] with
/// `rows = tokens * cols`, and its dequantized output is
/// `[token][cols * row_dim]`, the input of `engram_kv`.
#[derive(Debug)]
pub struct StagedRows {
    data: Vec<u8>,
    tokens: usize,
    layers: usize,
    cols: usize,
    row_bytes: usize,
}

impl StagedRows {
    /// All layers' staged bytes, layer after layer.
    pub fn bytes(&self) -> &[u8] {
        &self.data
    }

    /// The staged bytes, taking ownership.
    pub fn into_bytes(self) -> Vec<u8> {
        self.data
    }

    /// The number of tokens staged.
    pub fn tokens(&self) -> usize {
        self.tokens
    }

    /// The number of Engram layers staged.
    pub fn layers(&self) -> usize {
        self.layers
    }

    /// The hash columns of each token in each layer.
    pub fn cols(&self) -> usize {
        self.cols
    }

    /// The bytes of one staged table row.
    pub fn row_bytes(&self) -> usize {
        self.row_bytes
    }

    /// The table rows staged for each token across all Engram layers.
    pub fn rows_per_token(&self) -> usize {
        self.layers * self.cols
    }

    /// The most tokens one `engram_dequant` launch can decode for one layer
    /// (`rows = tokens * cols` must not exceed [`MAX_DEQUANT_ROWS`]).
    pub fn dequant_chunk_tokens(&self) -> usize {
        MAX_DEQUANT_ROWS.checked_div(self.cols).unwrap_or(0)
    }

    /// The staged bytes of one Engram layer, `[token][column][row_bytes]`.
    pub fn layer(&self, layer_index: usize) -> Result<&[u8]> {
        if layer_index >= self.layers {
            return Err(EngramError::Layer { index: layer_index, layers: self.layers });
        }
        let each = self
            .tokens
            .checked_mul(self.cols)
            .and_then(|n| n.checked_mul(self.row_bytes))
            .ok_or(EngramError::Overflow { what: "Engram layered staged bytes" })?;
        let start = layer_index
            .checked_mul(each)
            .ok_or(EngramError::Overflow { what: "Engram layer offset" })?;
        let end =
            start.checked_add(each).ok_or(EngramError::Overflow { what: "Engram layer offset" })?;
        self.data.get(start..end).ok_or_else(|| {
            EngramError::State(format!(
                "Engram staged layer {layer_index} is outside {} bytes",
                self.data.len()
            ))
        })
    }

    /// The staged bytes of one token of one layer, `[column][row_bytes]`.
    pub fn token(&self, layer_index: usize, token_index: usize) -> Result<&[u8]> {
        let layer = self.layer(layer_index)?;
        if token_index >= self.tokens {
            return Err(EngramError::Index { what: "token", index: token_index, len: self.tokens });
        }
        let each = self
            .cols
            .checked_mul(self.row_bytes)
            .ok_or(EngramError::Overflow { what: "Engram staged token bytes" })?;
        let start = token_index
            .checked_mul(each)
            .ok_or(EngramError::Overflow { what: "Engram staged token offset" })?;
        let end = start
            .checked_add(each)
            .ok_or(EngramError::Overflow { what: "Engram staged token offset" })?;
        layer.get(start..end).ok_or_else(|| {
            EngramError::State(format!(
                "Engram staged token {token_index} of layer {layer_index} is outside the layer"
            ))
        })
    }

    /// The bytes of one table row staged for one token, column and layer.
    pub fn row(&self, layer_index: usize, token_index: usize, column: usize) -> Result<&[u8]> {
        if column >= self.cols {
            return Err(EngramError::Index { what: "column", index: column, len: self.cols });
        }
        let token = self.token(layer_index, token_index)?;
        let start = column
            .checked_mul(self.row_bytes)
            .ok_or(EngramError::Overflow { what: "Engram staged row offset" })?;
        let end = start
            .checked_add(self.row_bytes)
            .ok_or(EngramError::Overflow { what: "Engram staged row offset" })?;
        token.get(start..end).ok_or_else(|| {
            EngramError::State(format!(
                "Engram staged row {column} of token {token_index} is outside the token"
            ))
        })
    }
}

/// A disk-backed source of Engram rows through a [`Reader`] and a
/// [`RowReader`].
#[derive(Debug)]
struct DiskRows {
    reader: Reader,
    rows: RowReader,
}

/// An in-memory source of Engram rows, used by tests and for small tables.
#[derive(Debug)]
struct MemoryRows {
    data: Vec<u8>,
    row_bytes: usize,
    n_rows: u64,
    cache: Option<RowCache>,
    reads: u64,
    fail: Option<String>,
}

#[derive(Debug)]
enum Store {
    Disk(DiskRows),
    Memory(MemoryRows),
}

#[derive(Debug)]
struct Batch {
    gather: RowGather,
    data: Vec<u8>,
    n_rows: usize,
    done: bool,
}

impl Batch {
    fn new() -> Self {
        Self { gather: RowGather::new(), data: Vec::new(), n_rows: 0, done: true }
    }
}

#[derive(Debug)]
struct Ahead {
    rows: Vec<u64>,
    gather: Batch,
}

/// The layout of a batch asked with [`EngramFeed::ask_rows`]: the requested
/// table rows of every token are mapped to the unique rows read by the
/// gather(s) in sorted table order.
#[derive(Debug)]
struct UniqueBatch {
    /// For each requested table row in `[request][layer][column]` order, the
    /// index of its row in the unique sorted gather.
    map: Vec<u32>,
}

#[derive(Debug)]
struct RequestCursor {
    /// The next cell position the sequence must request.
    position: u64,
    /// Recent mapped tokens up to that position.
    recent: Vec<u32>,
}

#[derive(Debug)]
struct Hint {
    slot: u32,
    position: u32,
    tokens: Vec<u32>,
}

#[derive(Debug)]
struct Sequence {
    position: u32,
    recent: Vec<u32>,
}

impl Store {
    fn row_bytes(&self) -> usize {
        match self {
            Store::Disk(disk) => disk.rows.table().row_bytes(),
            Store::Memory(memory) => memory.row_bytes,
        }
    }

    fn start(
        &mut self,
        batch: &mut Batch,
        requested: &[u64],
        key_base: Key,
        class: Class,
    ) -> Result<()> {
        match self {
            Store::Disk(disk) => {
                let DiskRows { reader, rows } = disk;
                batch.data.clear();
                batch.n_rows = requested.len();
                let result = rows.start(reader, requested, key_base, class, &mut batch.gather);
                batch.done = result.is_ok() && batch.gather.is_done();
                result.map_err(EngramError::from)
            }
            Store::Memory(memory) => memory.start(batch, requested),
        }
    }

    fn pending(&self, batch: &Batch) -> usize {
        match self {
            Store::Disk(_) => batch.gather.pending(),
            Store::Memory(_) => 0,
        }
    }

    fn done(&self, batch: &Batch) -> bool {
        match self {
            Store::Disk(_) => batch.gather.is_done(),
            Store::Memory(_) => batch.done,
        }
    }

    fn rows<'a>(&self, batch: &'a Batch) -> &'a [u8] {
        match self {
            Store::Disk(_) => batch.gather.rows(),
            Store::Memory(_) => &batch.data,
        }
    }

    fn result(&self, batch: &Batch) -> Result<()> {
        match self {
            Store::Disk(_) => {
                batch.gather.result().map_err(|error| EngramError::Read(error.to_string()))
            }
            Store::Memory(_) => Ok(()),
        }
    }

    fn abandon(&mut self, batch: &mut Batch) {
        match self {
            Store::Disk(disk) => {
                disk.rows.abandon(&mut batch.gather);
                batch.done = batch.gather.is_done();
            }
            Store::Memory(_) => {
                batch.data.clear();
                batch.n_rows = 0;
                batch.done = true;
            }
        }
    }

    fn cache_stats(&self) -> CacheStats {
        match self {
            Store::Disk(disk) => {
                disk.rows.cache().map_or_else(CacheStats::default, |cache| cache.stats())
            }
            Store::Memory(memory) => {
                memory.cache.as_ref().map_or_else(CacheStats::default, |cache| cache.stats())
            }
        }
    }

    fn cache_capacity(&self) -> usize {
        match self {
            Store::Disk(disk) => disk.rows.cache().map_or(0, RowCache::capacity),
            Store::Memory(memory) => memory.cache.as_ref().map_or(0, RowCache::capacity),
        }
    }

    /// Replaces the row cache with one for `budget` bytes; the old cache is
    /// given back first and a failed allocation leaves no cache.
    fn set_cache(&mut self, budget: usize) -> std::result::Result<(), TryReserveError> {
        match self {
            Store::Disk(disk) => disk.rows.set_cache_budget(budget),
            Store::Memory(memory) => {
                memory.cache = None;
                if budget > 0 {
                    memory.cache = Some(RowCache::try_new(memory.row_bytes, budget)?);
                }
                Ok(())
            }
        }
    }
}

impl MemoryRows {
    fn new(data: Vec<u8>, row_bytes: usize, n_rows: u64, cache: Option<RowCache>) -> Self {
        Self { data, row_bytes, n_rows, cache, reads: 0, fail: None }
    }

    fn start(&mut self, batch: &mut Batch, requested: &[u64]) -> Result<()> {
        batch.gather = RowGather::new();
        batch.data.clear();
        batch.n_rows = 0;
        batch.done = false;
        if let Some(reason) = &self.fail {
            return Err(EngramError::Read(reason.clone()));
        }
        let row_bytes = self.row_bytes;
        let bytes = requested
            .len()
            .checked_mul(row_bytes)
            .ok_or(EngramError::Overflow { what: "Engram gathered row bytes" })?;
        let mut data = Vec::new();
        reserve(&mut data, bytes, "Engram gathered rows")?;
        let Self { data: table, row_bytes, n_rows, cache, reads, .. } = self;
        let row_bytes = *row_bytes;
        for &row in requested {
            if row >= *n_rows {
                return Err(EngramError::Layout(LayoutError::RowOutOfRange { row, rows: *n_rows }));
            }
            if let Some(cache) = cache.as_mut()
                && let Some(bytes) = cache.get(row)
            {
                data.extend_from_slice(bytes);
                continue;
            }
            let at = usize::try_from(row)
                .map_err(|_| EngramError::Overflow { what: "Engram table row index" })?
                .checked_mul(row_bytes)
                .ok_or(EngramError::Overflow { what: "Engram table row offset" })?;
            let end = at
                .checked_add(row_bytes)
                .ok_or(EngramError::Overflow { what: "Engram table row offset" })?;
            let bytes = table.get(at..end).ok_or_else(|| {
                EngramError::State(format!(
                    "Engram table row {row} is outside {} bytes",
                    table.len()
                ))
            })?;
            data.extend_from_slice(bytes);
            *reads += 1;
            if let Some(cache) = cache.as_mut() {
                cache.insert(row, bytes);
            }
        }
        batch.data = data;
        batch.n_rows = requested.len();
        batch.done = true;
        Ok(())
    }
}

/// The Engram row feed: the sequences' recent mapped tokens, the reader and
/// cache of the table rows, read-ahead and the staging of the current step.
#[derive(Debug)]
pub struct EngramFeed {
    engram: Option<Engram>,
    vocab: usize,
    store: Option<Store>,
    gather: Batch,
    rest: Batch,
    batch: Option<UniqueBatch>,
    ahead: Vec<Ahead>,
    stale: Vec<Batch>,
    hint: Option<Hint>,
    asked_rows: usize,
    asked_tokens: usize,
    reads: u64,
    next_key: Key,
    completed: u64,
    completions: Vec<Completion>,
    sequences: Vec<Sequence>,
    cache_limit: usize,
    cache_budget: usize,
    cache_shrinks: u64,
    cache_grows: u64,
    cache_failures: u64,
    cache_report: Option<Arc<RowCacheReport>>,
}

impl EngramFeed {
    /// A feed for `slots` sequences with a cache of `cache_bytes` bytes of
    /// rows, reading the table through its own [`Reader`] on `io_cpus` (none:
    /// where the scheduler puts it).
    pub fn open(
        gguf: &Gguf,
        config: &Config,
        cache_bytes: usize,
        slots: u32,
        io_cpus: &[usize],
    ) -> Result<Self> {
        let cache = EngramCache { budget: cache_bytes, limit: cache_bytes, report: None };
        Self::open_with_cache(gguf, config, cache, slots, io_cpus)
    }

    /// [`EngramFeed::open`] with the cache budget, explicit cap and shared
    /// report. The cache is allocated with fallible allocation; if memory is
    /// short its budget is halved until it fits, with the failures and the
    /// shrink recorded in the report (and the feed's counters).
    pub fn open_with_cache(
        gguf: &Gguf,
        config: &Config,
        cache: EngramCache,
        slots: u32,
        io_cpus: &[usize],
    ) -> Result<Self> {
        let Some(e) = config.engram.clone() else {
            if let Some(report) = &cache.report {
                report.prepare(0, cache.limit);
                report.note_budget(0, 0, 0, false, false);
            }
            return Ok(Self::from_parts(None, config.n_vocab, None, slots, 0, 0, None));
        };
        let row_bytes = validate_engram(&e, config.n_vocab)?;
        let limit = cache.limit;
        let planned = cache.budget.min(limit);
        if let Some(report) = &cache.report {
            report.prepare(planned, limit);
        }
        if let Err(error) = check_cache_bytes(row_bytes, planned) {
            if let Some(report) = &cache.report {
                report.note_failure(error.to_string());
            }
            return Err(error);
        }
        let total_rows = total_table_rows(&e)?;
        let info = gguf.tensor(TABLE_TENSOR).ok_or(EngramError::MissingTable)?;
        if info.ty != GgmlType::IQ4_NL {
            return Err(EngramError::TableType { ty: info.ty });
        }
        let reader = Reader::open_gguf(gguf, IoConfig::default())?;
        reader.run_on(io_cpus)?;
        let table = RowTable::for_reader(&reader, info)?;
        if table.n_rows() != total_rows || table.row_bytes() != row_bytes {
            return Err(EngramError::TableShape {
                rows: table.n_rows(),
                row_bytes: table.row_bytes(),
                expected_rows: total_rows,
                expected_row_bytes: row_bytes,
            });
        }
        let mut budget = planned;
        let mut failures = 0u64;
        let rows = loop {
            match RowReader::try_new(&reader, table.clone(), budget) {
                Ok(rows) => break rows,
                Err(error) => {
                    let reason = error.to_string();
                    failures = failures.saturating_add(1);
                    if let Some(report) = &cache.report {
                        report.note_failure(reason.clone());
                    }
                    if budget == 0 {
                        return Err(EngramError::Memory {
                            what: "the Engram row cache",
                            bytes: 0,
                            reason,
                        });
                    }
                    budget /= 2;
                }
            }
        };
        let capacity = rows.cache().map_or(0, RowCache::capacity);
        let actual = if capacity == 0 { 0 } else { budget };
        let shrunk = failures > 0 && actual < planned;
        if let Some(report) = &cache.report {
            report.note_budget(actual, capacity, row_bytes, shrunk, false);
        }
        let mut feed = Self::from_parts(
            Some(e),
            config.n_vocab,
            Some(Store::Disk(DiskRows { reader, rows })),
            slots,
            limit,
            actual,
            cache.report,
        );
        feed.cache_failures = failures;
        feed.cache_shrinks = u64::from(shrunk);
        Ok(feed)
    }

    /// A feed over an in-memory copy of the table, for tests and small
    /// tables. `table` holds the rows of `per_layer_token_embd.weight` one
    /// after another, exactly as the file would.
    pub fn in_memory(
        config: &Config,
        table: Vec<u8>,
        cache_bytes: usize,
        slots: u32,
    ) -> Result<Self> {
        let cache = EngramCache { budget: cache_bytes, limit: cache_bytes, report: None };
        Self::in_memory_with_cache(config, table, cache, slots)
    }

    /// [`EngramFeed::in_memory`] with an explicit cap and shared report.
    pub fn in_memory_with_cache(
        config: &Config,
        table: Vec<u8>,
        cache: EngramCache,
        slots: u32,
    ) -> Result<Self> {
        let Some(e) = config.engram.as_ref() else {
            if !table.is_empty() {
                return Err(EngramError::Invalid(
                    "the configuration has no Engram block, but table bytes were given".into(),
                ));
            }
            return Ok(Self::from_parts(None, config.n_vocab, None, slots, 0, 0, None));
        };
        let row_bytes = validate_engram(e, config.n_vocab)?;
        let limit = cache.limit;
        let planned = cache.budget.min(limit);
        if let Some(report) = &cache.report {
            report.prepare(planned, limit);
        }
        if let Err(error) = check_cache_bytes(row_bytes, planned) {
            if let Some(report) = &cache.report {
                report.note_failure(error.to_string());
            }
            return Err(error);
        }
        let total_rows = total_table_rows(e)?;
        let expected = usize::try_from(total_rows)
            .ok()
            .and_then(|rows| rows.checked_mul(row_bytes))
            .ok_or(EngramError::Overflow { what: "Engram table size" })?;
        if table.len() != expected {
            return Err(EngramError::TableSize { bytes: table.len(), expected });
        }
        let cache_rows = if planned > 0 {
            Some(RowCache::try_new(row_bytes, planned).map_err(|error| {
                let reason = error.to_string();
                if let Some(report) = &cache.report {
                    report.note_failure(reason.clone());
                }
                EngramError::Memory { what: "the Engram row cache", bytes: planned, reason }
            })?)
        } else {
            None
        };
        let capacity = cache_rows.as_ref().map_or(0, RowCache::capacity);
        let actual = if capacity == 0 { 0 } else { planned };
        if let Some(report) = &cache.report {
            report.note_budget(actual, capacity, row_bytes, false, false);
        }
        let memory = MemoryRows::new(table, row_bytes, total_rows, cache_rows);
        Ok(Self::from_parts(
            Some(e.clone()),
            config.n_vocab,
            Some(Store::Memory(memory)),
            slots,
            limit,
            actual,
            cache.report,
        ))
    }

    #[allow(clippy::too_many_arguments)]
    fn from_parts(
        engram: Option<Engram>,
        vocab: usize,
        store: Option<Store>,
        slots: u32,
        cache_limit: usize,
        cache_budget: usize,
        cache_report: Option<Arc<RowCacheReport>>,
    ) -> Self {
        Self {
            engram,
            vocab,
            store,
            gather: Batch::new(),
            rest: Batch::new(),
            batch: None,
            ahead: Vec::new(),
            stale: Vec::new(),
            hint: None,
            asked_rows: 0,
            asked_tokens: 0,
            reads: 0,
            next_key: 0,
            completed: 0,
            completions: Vec::new(),
            sequences: (0..slots as usize)
                .map(|_| Sequence { position: 0, recent: Vec::new() })
                .collect(),
            cache_limit,
            cache_budget,
            cache_shrinks: 0,
            cache_grows: 0,
            cache_failures: 0,
            cache_report,
        }
    }

    /// The Engram configuration, if the model has the block.
    pub fn engram(&self) -> Option<&Engram> {
        self.engram.as_ref()
    }

    /// The vocabulary size of the model.
    pub fn vocab(&self) -> usize {
        self.vocab
    }

    /// The bytes of one staged table row.
    pub fn row_bytes(&self) -> usize {
        self.store.as_ref().map_or(0, Store::row_bytes)
    }

    /// The explicit cap on the row cache.
    pub fn cache_limit(&self) -> usize {
        self.cache_limit
    }

    /// The row cache budget in use now.
    pub fn cache_budget(&self) -> usize {
        self.cache_budget
    }

    /// The rows the row cache can hold now.
    pub fn cache_capacity(&self) -> usize {
        self.store.as_ref().map_or(0, Store::cache_capacity)
    }

    /// Times the row cache was shrunk under memory pressure.
    pub fn cache_shrinks(&self) -> u64 {
        self.cache_shrinks
    }

    /// Times the row cache grew back within its cap.
    pub fn cache_grows(&self) -> u64 {
        self.cache_grows
    }

    /// Row-cache allocation failures met since opening.
    pub fn cache_failures(&self) -> u64 {
        self.cache_failures
    }

    /// Resizes the row cache to `budget` bytes within the explicit cap. This
    /// is the elastic adjustment point: a caller under memory pressure
    /// shrinks it, and one with room again grows it up to
    /// [`EngramFeed::cache_limit`]. A failed allocation leaves the cache
    /// empty, records the failure and returns the error naming the bytes.
    pub fn set_cache_budget(&mut self, budget: usize) -> Result<usize> {
        let Some(store) = self.store.as_mut() else {
            self.cache_budget = 0;
            return Ok(0);
        };
        if self.engram.is_none() {
            self.cache_budget = 0;
            return Ok(0);
        }
        let row_bytes = store.row_bytes();
        let budget = budget.min(self.cache_limit);
        if let Err(error) = check_cache_bytes(row_bytes, budget) {
            self.cache_failures = self.cache_failures.saturating_add(1);
            if let Some(report) = &self.cache_report {
                report.note_failure(error.to_string());
            }
            return Err(error);
        }
        let previous = self.cache_budget;
        match store.set_cache(budget) {
            Ok(()) => {
                let capacity = store.cache_capacity();
                let actual = if capacity == 0 { 0 } else { budget };
                self.cache_budget = actual;
                let shrink = actual < previous;
                let grow = actual > previous;
                if shrink {
                    self.cache_shrinks = self.cache_shrinks.saturating_add(1);
                }
                if grow {
                    self.cache_grows = self.cache_grows.saturating_add(1);
                }
                if let Some(report) = &self.cache_report {
                    report.note_budget(actual, capacity, row_bytes, shrink, grow);
                }
                Ok(actual)
            }
            Err(error) => {
                self.cache_budget = 0;
                self.cache_failures = self.cache_failures.saturating_add(1);
                let reason = error.to_string();
                if let Some(report) = &self.cache_report {
                    report.note_failure(reason.clone());
                    report.note_budget(0, 0, row_bytes, previous > 0, false);
                }
                Err(EngramError::Memory { what: "the Engram row cache", bytes: budget, reason })
            }
        }
    }

    /// The hash columns per token and Engram layer.
    pub fn cols(&self) -> usize {
        self.engram.as_ref().map_or(0, Engram::cols)
    }

    /// The table rows one token needs across all Engram layers.
    pub fn rows_per_token(&self) -> usize {
        self.engram().map_or(0, |e| e.layers.len() * e.cols())
    }

    /// The cell the next row of the sequence in `slot` takes.
    pub fn position(&self, slot: u32) -> u32 {
        self.sequences.get(slot as usize).map_or(0, |sequence| sequence.position)
    }

    fn sequence(&self, slot: u32) -> Result<&Sequence> {
        self.sequences
            .get(slot as usize)
            .ok_or(EngramError::Slot { slot, slots: self.sequences.len() })
    }

    /// Starts the sequence in `slot` over: its next row is cell 0.
    pub fn restart(&mut self, slot: u32) -> Result<()> {
        let slots = self.sequences.len();
        let sequence =
            self.sequences.get_mut(slot as usize).ok_or(EngramError::Slot { slot, slots })?;
        sequence.position = 0;
        sequence.recent.clear();
        Ok(())
    }

    /// The rows of `slot` start at cell `position`. A sequence that starts at
    /// cell 0 starts over; any other must be where the sequence is. One that
    /// is somewhere else is a fault of that sequence alone: the feed moves it
    /// to `position` without the tokens before, so the step's rows are wrong
    /// for it and right for every other sequence, and returns the fault.
    pub fn begin_sequence(&mut self, slot: u32, position: u32) -> Result<Option<SequenceFault>> {
        if position == 0 {
            return self.restart(slot).map(|()| None);
        }
        let slots = self.sequences.len();
        let sequence =
            self.sequences.get_mut(slot as usize).ok_or(EngramError::Slot { slot, slots })?;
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
    /// keeps it: position, count and the recent mapped tokens.
    pub fn saved_bytes(&self) -> u64 {
        saved_bytes(self.engram.as_ref())
    }

    fn encode_saved(&self, position: u32, recent: &[u32]) -> Result<Vec<u8>> {
        let bytes = usize::try_from(self.saved_bytes())
            .map_err(|_| EngramError::Overflow { what: "Engram saved sequence bytes" })?;
        if bytes == 0 {
            return Ok(Vec::new());
        }
        let mut out = Vec::new();
        reserve(&mut out, bytes, "Engram saved sequence")?;
        out.resize(bytes, 0);
        out[..4].copy_from_slice(&position.to_le_bytes());
        let count = u32::try_from(recent.len())
            .map_err(|_| EngramError::Overflow { what: "Engram recent token count" })?;
        out[4..8].copy_from_slice(&count.to_le_bytes());
        for (word, &token) in out[8..].as_chunks_mut::<4>().0.iter_mut().zip(recent) {
            word.copy_from_slice(&token.to_le_bytes());
        }
        Ok(out)
    }

    /// What the feed knows of the sequence in `slot`, for a checkpoint.
    pub fn save(&self, slot: u32) -> Result<Vec<u8>> {
        let sequence = self.sequence(slot)?;
        self.encode_saved(sequence.position, &sequence.recent)
    }

    /// The saved bytes of a sequence at cell `position` whose last raw tokens
    /// before it are `before` (at least as many as the hash reads, or all of
    /// the sequence's).
    pub fn saved_at(&self, position: u32, before: &[u32]) -> Result<Vec<u8>> {
        let Some(e) = &self.engram else {
            return Ok(Vec::new());
        };
        let keep = e.ngram_size.saturating_sub(1);
        let start = before.len().saturating_sub(keep);
        let mut recent = Vec::new();
        reserve(&mut recent, before.len().saturating_sub(start), "Engram recent tokens")?;
        for &token in &before[start..] {
            recent.push(map_token(e, token)?);
        }
        self.encode_saved(position, &recent)
    }

    /// Restores the sequence in `slot` from what [`EngramFeed::save`] gave of
    /// another.
    pub fn restore(&mut self, slot: u32, saved: &[u8]) -> Result<()> {
        let expected = usize::try_from(self.saved_bytes())
            .map_err(|_| EngramError::Overflow { what: "Engram saved sequence bytes" })?;
        if saved.len() != expected {
            return Err(EngramError::State(format!(
                "{} bytes of an Engram sequence; the feed keeps {expected}",
                saved.len()
            )));
        }
        if saved.is_empty() {
            return Ok(());
        }
        let slots = self.sequences.len();
        if slot as usize >= slots {
            return Err(EngramError::Slot { slot, slots });
        }
        let word = |at: usize| {
            u32::from_le_bytes([saved[at], saved[at + 1], saved[at + 2], saved[at + 3]])
        };
        let position = word(0);
        let count = word(4) as usize;
        let keep = self.engram.as_ref().map_or(0, |e| e.ngram_size.saturating_sub(1));
        if count > keep {
            return Err(EngramError::State(format!(
                "{count} recent tokens of an Engram sequence; the feed keeps at most {keep}"
            )));
        }
        if 8 + 4 * count > saved.len() {
            return Err(EngramError::State(format!(
                "{count} tokens of an Engram sequence do not fit in {} bytes",
                saved.len()
            )));
        }
        let mut recent = Vec::new();
        reserve(&mut recent, count, "Engram restored window")?;
        for index in 0..count {
            recent.push(word(8 + 4 * index));
        }
        self.restore_state(slot, position, &recent)
    }

    /// Restores the sequence in `slot` to cell `position` with `recent` being
    /// its newest compressed token ids, oldest first. Used by a checkpoint
    /// whose host block carries the position and the mapped tokens itself.
    pub fn restore_state(&mut self, slot: u32, position: u32, recent: &[u32]) -> Result<()> {
        let slots = self.sequences.len();
        if slot as usize >= slots {
            return Err(EngramError::Slot { slot, slots });
        }
        let keep = self.engram.as_ref().map_or(0, |e| e.ngram_size.saturating_sub(1));
        if recent.len() > keep {
            return Err(EngramError::State(format!(
                "{} recent tokens of an Engram sequence; the feed keeps at most {keep}",
                recent.len()
            )));
        }
        let compressed_vocab = self.engram.as_ref().map(|e| e.compressed_vocab);
        let mut restored = Vec::new();
        reserve(&mut restored, recent.len(), "Engram restored window")?;
        for &token in recent {
            if let Some(vocab) = compressed_vocab
                && u64::from(token) >= u64::from(vocab)
            {
                return Err(EngramError::State(format!(
                    "recent mapped token {token} is outside the {vocab} compressed token ids"
                )));
            }
            restored.push(token);
        }
        let sequence = &mut self.sequences[slot as usize];
        sequence.position = position;
        sequence.recent = restored;
        Ok(())
    }

    /// The rows of the step's parts (a slot and its tokens, one after the
    /// other, per token across the layers) hash to, before any read ahead is
    /// matched. The result is in token-major request order
    /// `[token][layer][column]`, which is also the order the rows are cached
    /// and prefixed by shorter steps.
    fn table_rows(&self, parts: &[(u32, &[u32])]) -> Result<(Vec<u64>, usize)> {
        let mut total_tokens = 0usize;
        for &(slot, tokens) in parts {
            self.sequence(slot)?;
            total_tokens = total_tokens
                .checked_add(tokens.len())
                .ok_or(EngramError::Overflow { what: "Engram token count" })?;
        }
        let Some(e) = &self.engram else {
            return Ok((Vec::new(), total_tokens));
        };
        let cols = (e.ngram_size.saturating_sub(1))
            .checked_mul(e.heads_per_ngram)
            .ok_or(EngramError::Overflow { what: "Engram column count" })?;
        let rows_per_token = e
            .layers
            .len()
            .checked_mul(cols)
            .ok_or(EngramError::Overflow { what: "Engram rows per token" })?;
        let total_rows = total_tokens
            .checked_mul(rows_per_token)
            .ok_or(EngramError::Overflow { what: "Engram row count" })?;
        let mut out = Vec::new();
        reserve(&mut out, total_rows, "Engram requested rows")?;
        let keep = e.ngram_size.saturating_sub(1);
        for &(slot, tokens) in parts {
            let sequence = self.sequence(slot)?;
            let mut before = Vec::new();
            reserve(
                &mut before,
                sequence.recent.len().max(keep).saturating_add(1),
                "Engram recent window",
            )?;
            before.extend_from_slice(&sequence.recent);
            let base_position = usize::try_from(sequence.position)
                .map_err(|_| EngramError::Overflow { what: "Engram sequence position" })?;
            for (at, &token) in tokens.iter().enumerate() {
                let current = map_token(e, token)?;
                let pos = base_position
                    .checked_add(at)
                    .ok_or(EngramError::Overflow { what: "Engram sequence position" })?;
                for layer_index in 0..e.layers.len() {
                    hash_rows_into(e, layer_index, pos, current, &before, &mut out)?;
                }
                before.push(current);
                let surplus = before.len().saturating_sub(keep);
                if surplus > 0 {
                    before.drain(..surplus);
                }
            }
        }
        Ok((out, total_tokens))
    }

    /// The rows a batch of explicit token requests needs, in request order
    /// `[request][layer][column]`. Each request names its slot, cell and raw
    /// token; the first request of a slot must be at the sequence's current
    /// cell and later requests of that slot must follow it without a gap.
    /// The windows of different slots advance independently, so requests of
    /// different slots may interleave.
    fn request_rows(&self, requests: &[RowRequest]) -> Result<(Vec<u64>, usize)> {
        let Some(e) = &self.engram else {
            for request in requests {
                self.sequence(request.slot)?;
            }
            return Ok((Vec::new(), requests.len()));
        };
        let tokens = requests.len();
        let cols = (e.ngram_size.saturating_sub(1))
            .checked_mul(e.heads_per_ngram)
            .ok_or(EngramError::Overflow { what: "Engram column count" })?;
        let rows_per_token = e
            .layers
            .len()
            .checked_mul(cols)
            .ok_or(EngramError::Overflow { what: "Engram rows per token" })?;
        let total_rows = tokens
            .checked_mul(rows_per_token)
            .ok_or(EngramError::Overflow { what: "Engram row count" })?;
        let mut out = Vec::new();
        reserve(&mut out, total_rows, "Engram requested rows")?;
        let keep = e.ngram_size.saturating_sub(1);
        let mut cursors: Vec<Option<RequestCursor>> =
            (0..self.sequences.len()).map(|_| None).collect();
        for request in requests {
            let slot = request.slot as usize;
            if slot >= self.sequences.len() {
                return Err(EngramError::Slot { slot: request.slot, slots: self.sequences.len() });
            }
            let cursor = if let Some(cursor) = cursors[slot].as_mut() {
                cursor
            } else {
                let sequence = &self.sequences[slot];
                let mut recent = Vec::new();
                reserve(
                    &mut recent,
                    sequence.recent.len().max(keep).saturating_add(1),
                    "Engram recent window",
                )?;
                recent.extend_from_slice(&sequence.recent);
                cursors[slot] =
                    Some(RequestCursor { position: u64::from(sequence.position), recent });
                cursors[slot].as_mut().expect("cursor was just set")
            };
            if u64::from(request.position) != cursor.position {
                return Err(EngramError::State(format!(
                    "the row of slot {} is at cell {} and its sequence is at cell {}",
                    request.slot, request.position, cursor.position
                )));
            }
            let current = map_token(e, request.token)?;
            let pos = usize::try_from(request.position)
                .map_err(|_| EngramError::Overflow { what: "Engram sequence position" })?;
            for layer_index in 0..e.layers.len() {
                hash_rows_into(e, layer_index, pos, current, &cursor.recent, &mut out)?;
            }
            cursor.recent.push(current);
            let surplus = cursor.recent.len().saturating_sub(keep);
            if surplus > 0 {
                cursor.recent.drain(..surplus);
            }
            cursor.position = u64::from(request.position) + 1;
        }
        Ok((out, tokens))
    }

    /// Asks for the rows a batch of explicit token requests needs, unless
    /// they were asked for already by read-ahead. The requests are hashed in
    /// order, their table rows are deduplicated and sorted by table row (file
    /// offset) before the read starts, and [`EngramFeed::rows`] gives the
    /// staged bytes in request order. The sequence state is not advanced;
    /// the caller commits it with [`EngramFeed::advance`].
    pub fn ask_rows(&mut self, requests: &[RowRequest]) -> Result<()> {
        let (table_rows, tokens) = self.request_rows(requests)?;
        let (unique, map) = unique_sorted_rows(&table_rows)?;
        drop(table_rows);
        self.asked_tokens = tokens;
        let last = std::mem::replace(&mut self.rest, Batch::new());
        self.retire(last);
        if unique.is_empty() {
            let last = std::mem::replace(&mut self.gather, Batch::new());
            self.retire(last);
            self.asked_rows = 0;
            self.batch = None;
            return Ok(());
        }
        let length = unique.len();
        let longer = self.ahead.iter().position(|ahead| ahead.rows.starts_with(&unique));
        let shorter = self
            .ahead
            .iter()
            .enumerate()
            .filter(|(_, ahead)| !ahead.rows.is_empty() && unique.starts_with(&ahead.rows))
            .max_by_key(|(_, ahead)| ahead.rows.len())
            .map(|(at, _)| at);
        let mut asked = length;
        let left: &[u64];
        match longer.or(shorter) {
            Some(at) => {
                let ahead = self.ahead.remove(at);
                asked = asked.min(ahead.rows.len());
                let last = std::mem::replace(&mut self.gather, ahead.gather);
                self.retire(last);
                left = &unique[asked..];
            }
            None => {
                let last = std::mem::replace(&mut self.gather, Batch::new());
                self.retire(last);
                asked = 0;
                left = &unique[..];
            }
        }
        let batch = UniqueBatch { map };
        if left.is_empty() {
            self.asked_rows = asked;
            self.batch = Some(batch);
            return Ok(());
        }
        let key = self.next_key(left.len())?;
        let Some(store) = &mut self.store else {
            self.asked_rows = 0;
            self.batch = None;
            return Ok(());
        };
        self.reads += 1;
        let into = if asked == 0 {
            self.asked_rows = left.len();
            &mut self.gather
        } else {
            self.asked_rows = asked;
            &mut self.rest
        };
        if let Err(error) = store.start(into, left, key, Class::Demand) {
            self.asked_rows = 0;
            self.batch = None;
            return Err(error);
        }
        self.batch = Some(batch);
        Ok(())
    }

    /// Prefetches the unique rows a batch of explicit token requests needs,
    /// sorted by table row, into the read-ahead slots and the row cache. The
    /// prefetch is capped to the rows the configured `row_cache` budget can
    /// hold: with no cache budget it reads nothing, and a smaller cache
    /// prefetches the lowest-offset prefix, which [`EngramFeed::ask_rows`]
    /// reuses before reading the rest. Rows already in the cache are skipped
    /// by [`RowReader`], and the read-ahead gathers are bounded by
    /// `AHEAD_KEPT` and counted by [`most_bytes`]. Returns the number of rows
    /// prefetched.
    pub fn prefetch_rows(&mut self, requests: &[RowRequest]) -> Result<usize> {
        let (table_rows, _) = self.request_rows(requests)?;
        if table_rows.is_empty() || self.store.is_none() {
            return Ok(0);
        }
        let capacity = self.cache_capacity();
        if capacity == 0 {
            return Ok(0);
        }
        let (mut unique, _) = unique_sorted_rows(&table_rows)?;
        if unique.len() > capacity {
            unique.truncate(capacity);
        }
        let rows = unique.len();
        self.read_ahead(unique)?;
        Ok(rows)
    }

    /// Asks for the rows a step with `parts` (slot and tokens) needs, unless
    /// they were asked for already by read-ahead.
    pub fn ask(&mut self, parts: &[(u32, &[u32])]) -> Result<()> {
        let (table_rows, tokens) = self.table_rows(parts)?;
        self.asked_tokens = tokens;
        self.batch = None;
        let last = std::mem::replace(&mut self.rest, Batch::new());
        self.retire(last);
        if table_rows.is_empty() {
            let last = std::mem::replace(&mut self.gather, Batch::new());
            self.retire(last);
            self.asked_rows = 0;
            return Ok(());
        }
        let length = table_rows.len();
        let longer = self.ahead.iter().position(|ahead| ahead.rows.starts_with(&table_rows));
        let shorter = self
            .ahead
            .iter()
            .enumerate()
            .filter(|(_, ahead)| !ahead.rows.is_empty() && table_rows.starts_with(&ahead.rows))
            .max_by_key(|(_, ahead)| ahead.rows.len())
            .map(|(at, _)| at);
        let mut asked = length;
        let left: &[u64];
        match longer.or(shorter) {
            Some(at) => {
                let ahead = self.ahead.remove(at);
                asked = asked.min(ahead.rows.len());
                let last = std::mem::replace(&mut self.gather, ahead.gather);
                self.retire(last);
                left = &table_rows[asked..];
            }
            None => {
                let last = std::mem::replace(&mut self.gather, Batch::new());
                self.retire(last);
                asked = 0;
                left = &table_rows[..];
            }
        }
        if left.is_empty() {
            self.asked_rows = asked;
            return Ok(());
        }
        let key = self.next_key(left.len())?;
        let Some(store) = &mut self.store else {
            self.asked_rows = 0;
            return Ok(());
        };
        self.reads += 1;
        let into = if asked == 0 {
            self.asked_rows = left.len();
            &mut self.gather
        } else {
            self.asked_rows = asked;
            &mut self.rest
        };
        if let Err(error) = store.start(into, left, key, Class::Demand) {
            self.asked_rows = 0;
            return Err(error);
        }
        Ok(())
    }

    fn next_key(&mut self, rows: usize) -> Result<Key> {
        let span = u64::try_from(rows).unwrap_or(u64::MAX).max(1);
        let base = self.next_key;
        self.next_key = self
            .next_key
            .checked_add(span)
            .ok_or_else(|| EngramError::State("the Engram read keys overflowed".into()))?;
        Ok(base)
    }

    /// Says what the next step will most likely be: for each sequence its
    /// slot and its next tokens, in the order the step will have them. The
    /// rows are read now, so the step finds them there; a step with other
    /// tokens reads its own.
    pub fn expect(&mut self, next: &[(u32, &[u32])]) -> Result<()> {
        if self.engram.is_none() {
            return Ok(());
        }
        let (rows, _) = self.table_rows(next)?;
        self.read_ahead(rows)
    }

    /// Says what a prompt's next step will most likely read: `tokens` from
    /// cell `position` of the sequence in `slot`. Their rows are read once
    /// the step before has asked for its own ([`EngramFeed::read_hint`]),
    /// behind them, and while it computes.
    pub fn hint(&mut self, slot: u32, position: u32, tokens: Vec<u32>) {
        if self.engram.is_some() && !tokens.is_empty() {
            self.hint = Some(Hint { slot, position, tokens });
        }
    }

    /// Starts the reads of the hint, if the sequence it is for has come to
    /// where its tokens start; a hint for anywhere else is dropped.
    pub fn read_hint(&mut self) -> Result<()> {
        let Some(hint) = self.hint.take() else {
            return Ok(());
        };
        if self.position(hint.slot) != hint.position {
            return Ok(());
        }
        let (rows, _) = self.table_rows(&[(hint.slot, &hint.tokens)])?;
        self.read_ahead(rows)
    }

    fn read_ahead(&mut self, rows: Vec<u64>) -> Result<()> {
        if rows.is_empty() || self.store.is_none() {
            return Ok(());
        }
        if self.ahead.iter().any(|ahead| ahead.rows == rows || ahead.rows.starts_with(&rows)) {
            return Ok(());
        }
        let key = self.next_key(rows.len())?;
        let mut batch = Batch::new();
        let Some(store) = &mut self.store else {
            return Ok(());
        };
        self.reads += 1;
        store.start(&mut batch, &rows, key, Class::Demand)?;
        self.ahead.push(Ahead { rows, gather: batch });
        if self.ahead.len() > AHEAD_KEPT {
            let oldest = self.ahead.remove(0);
            self.retire(oldest.gather);
        }
        Ok(())
    }

    fn retire(&mut self, mut batch: Batch) {
        let pending = self.store.as_ref().map_or(0, |store| store.pending(&batch));
        if pending == 0 {
            return;
        }
        if let Some(store) = &mut self.store {
            store.abandon(&mut batch);
        }
        if self.store.as_ref().is_some_and(|store| store.pending(&batch) > 0) {
            self.stale.push(batch);
        }
    }

    fn batch_done(&self, batch: &Batch) -> bool {
        self.store.as_ref().is_none_or(|store| store.done(batch))
    }

    /// Whether the rows of the step have arrived.
    pub fn is_done(&self) -> bool {
        self.batch_done(&self.gather) && self.batch_done(&self.rest)
    }

    /// Hands the reads of table rows that have completed to their gathers.
    /// Never waits.
    pub fn poll(&mut self) {
        let Some(Store::Disk(disk)) = &mut self.store else {
            return;
        };
        disk.reader.poll(&mut self.completions);
        self.completed += self.completions.len() as u64;
        if self.completions.is_empty() {
            return;
        }
        let DiskRows { reader, rows } = disk;
        for completion in self.completions.drain(..) {
            let mut left = rows.accept(reader, &mut self.gather.gather, completion);
            self.gather.done = self.gather.gather.is_done();
            if let Some(completion) = left.take() {
                left = rows.accept(reader, &mut self.rest.gather, completion);
                self.rest.done = self.rest.gather.is_done();
            }
            for ahead in &mut self.ahead {
                let Some(completion) = left.take() else {
                    break;
                };
                left = rows.accept(reader, &mut ahead.gather.gather, completion);
                ahead.gather.done = ahead.gather.gather.is_done();
            }
            for stale in &mut self.stale {
                let Some(completion) = left.take() else {
                    break;
                };
                left = rows.accept(reader, &mut stale.gather, completion);
            }
        }
        self.stale.retain(|batch| batch.gather.pending() > 0);
    }

    /// The reads of table rows that have completed so far.
    pub fn completed(&self) -> u64 {
        self.completed
    }

    /// The row cache statistics.
    pub fn cache_stats(&self) -> CacheStats {
        self.store.as_ref().map_or_else(CacheStats::default, Store::cache_stats)
    }

    /// The counters of the Engram table's reader, by read class.
    pub fn reader_stats(&self) -> ares_io::Stats {
        match &self.store {
            Some(Store::Disk(disk)) => disk.reader.stats(),
            _ => ares_io::Stats::default(),
        }
    }

    /// The staged rows of the step, in the layout of [`StagedRows`].
    pub fn rows(&self) -> Result<StagedRows> {
        let Some(e) = &self.engram else {
            return Ok(StagedRows {
                data: Vec::new(),
                tokens: self.asked_tokens,
                layers: 0,
                cols: 0,
                row_bytes: 0,
            });
        };
        let Some(store) = &self.store else {
            return Err(EngramError::NoTable { what: "stage the rows of a step" });
        };
        if !self.is_done() {
            return Err(EngramError::NotReady);
        }
        store.result(&self.gather)?;
        store.result(&self.rest)?;
        let row_bytes = row_bytes(e)?;
        if store.row_bytes() != row_bytes {
            return Err(EngramError::State(format!(
                "the Engram table has {}-byte rows; the configuration needs {row_bytes}",
                store.row_bytes()
            )));
        }
        let layers = e.layers.len();
        let cols = e.cols();
        let tokens = self.asked_tokens;
        if let Some(batch) = &self.batch {
            let rows_per_token = layers
                .checked_mul(cols)
                .ok_or(EngramError::Overflow { what: "Engram rows per token" })?;
            let expected_rows = tokens
                .checked_mul(rows_per_token)
                .ok_or(EngramError::Overflow { what: "Engram row count" })?;
            if batch.map.len() != expected_rows {
                return Err(EngramError::State(format!(
                    "the Engram batch map has {} entries for {tokens} tokens of {layers} layers and {cols} columns; expected {expected_rows}",
                    batch.map.len()
                )));
            }
            let gather_bytes = store.rows(&self.gather);
            let rest_bytes = store.rows(&self.rest);
            let gather_len = self
                .gather
                .n_rows
                .checked_mul(row_bytes)
                .ok_or(EngramError::Overflow { what: "Engram gathered bytes" })?;
            let rest_len = self
                .rest
                .n_rows
                .checked_mul(row_bytes)
                .ok_or(EngramError::Overflow { what: "Engram gathered bytes" })?;
            if gather_bytes.len() != gather_len || rest_bytes.len() != rest_len {
                return Err(EngramError::State(format!(
                    "the Engram gather holds {} and {} bytes; its row counts need {gather_len} and {rest_len}",
                    gather_bytes.len(),
                    rest_bytes.len()
                )));
            }
            if self.asked_rows > self.gather.n_rows {
                return Err(EngramError::State(format!(
                    "the step takes {} rows of an Engram gather of {} rows",
                    self.asked_rows, self.gather.n_rows
                )));
            }
            let unique_rows = self
                .asked_rows
                .checked_add(self.rest.n_rows)
                .ok_or(EngramError::Overflow { what: "Engram staged row count" })?;
            for &index in &batch.map {
                if index as usize >= unique_rows {
                    return Err(EngramError::State(format!(
                        "the Engram batch maps to row {index}, outside the {unique_rows} gathered rows"
                    )));
                }
            }
            let expected_bytes = expected_rows
                .checked_mul(row_bytes)
                .ok_or(EngramError::Overflow { what: "Engram staged bytes" })?;
            let mut data = Vec::new();
            reserve(&mut data, expected_bytes, "Engram staged rows")?;
            data.resize(expected_bytes, 0);
            for token in 0..tokens {
                for layer in 0..layers {
                    for column in 0..cols {
                        let request_row = (token * layers + layer) * cols + column;
                        let unique = batch.map[request_row] as usize;
                        let source = if unique < self.asked_rows {
                            &gather_bytes[unique * row_bytes..(unique + 1) * row_bytes]
                        } else {
                            let at = unique - self.asked_rows;
                            &rest_bytes[at * row_bytes..(at + 1) * row_bytes]
                        };
                        let destination = ((layer * tokens + token) * cols + column) * row_bytes;
                        data[destination..destination + row_bytes].copy_from_slice(source);
                    }
                }
            }
            return Ok(StagedRows { data, tokens, layers, cols, row_bytes });
        }
        let rows_per_token = layers
            .checked_mul(cols)
            .ok_or(EngramError::Overflow { what: "Engram rows per token" })?;
        let expected_rows = tokens
            .checked_mul(rows_per_token)
            .ok_or(EngramError::Overflow { what: "Engram row count" })?;
        let expected_bytes = expected_rows
            .checked_mul(row_bytes)
            .ok_or(EngramError::Overflow { what: "Engram staged bytes" })?;
        let gather_bytes = store.rows(&self.gather);
        let rest_bytes = store.rows(&self.rest);
        let gather_len = self
            .gather
            .n_rows
            .checked_mul(row_bytes)
            .ok_or(EngramError::Overflow { what: "Engram gathered bytes" })?;
        let rest_len = self
            .rest
            .n_rows
            .checked_mul(row_bytes)
            .ok_or(EngramError::Overflow { what: "Engram gathered bytes" })?;
        if gather_bytes.len() != gather_len || rest_bytes.len() != rest_len {
            return Err(EngramError::State(format!(
                "the Engram gather holds {} and {} bytes; its row counts need {gather_len} and {rest_len}",
                gather_bytes.len(),
                rest_bytes.len()
            )));
        }
        if self.asked_rows > self.gather.n_rows {
            return Err(EngramError::State(format!(
                "the step takes {} rows of an Engram gather of {} rows",
                self.asked_rows, self.gather.n_rows
            )));
        }
        let combined = self
            .asked_rows
            .checked_add(self.rest.n_rows)
            .ok_or(EngramError::Overflow { what: "Engram staged row count" })?;
        if combined != expected_rows {
            return Err(EngramError::State(format!(
                "{combined} table rows for {tokens} tokens of {layers} layers and {cols} columns; expected {expected_rows}"
            )));
        }
        let mut data = Vec::new();
        reserve(&mut data, expected_bytes, "Engram staged rows")?;
        data.resize(expected_bytes, 0);
        let mut copy = StagedCopy {
            destination: &mut data,
            first: gather_bytes,
            second: rest_bytes,
            first_rows: self.asked_rows,
            row_bytes,
        };
        for token in 0..tokens {
            for layer in 0..layers {
                let source = (token * layers + layer) * cols;
                let destination = (layer * tokens + token) * cols;
                copy.copy(source, destination, cols)?;
            }
        }
        Ok(StagedRows { data, tokens, layers, cols, row_bytes })
    }

    /// The rows of a sequence that are certain are now behind it: advances
    /// its position and window with raw vocabulary tokens.
    pub fn advance(&mut self, slot: u32, tokens: &[u32]) -> Result<()> {
        let slots = self.sequences.len();
        if slot as usize >= slots {
            return Err(EngramError::Slot { slot, slots });
        }
        let add = u32::try_from(tokens.len())
            .map_err(|_| EngramError::Overflow { what: "Engram sequence token count" })?;
        let mapped = self.engram.as_ref().map(|e| map_tokens(e, tokens)).transpose()?;
        let keep = self.engram.as_ref().map_or(0, |e| e.ngram_size.saturating_sub(1));
        let sequence = &mut self.sequences[slot as usize];
        let position = sequence.position.checked_add(add).ok_or_else(|| {
            EngramError::State(format!(
                "slot {slot} position {} overflows a 32-bit cell",
                sequence.position
            ))
        })?;
        if let Some(mapped) = mapped {
            reserve(&mut sequence.recent, mapped.len(), "Engram sequence window")?;
            sequence.position = position;
            sequence.recent.extend_from_slice(&mapped);
            let surplus = sequence.recent.len().saturating_sub(keep);
            if surplus > 0 {
                sequence.recent.drain(..surplus);
            }
        } else {
            sequence.position = position;
        }
        Ok(())
    }
}

struct StagedCopy<'a> {
    destination: &'a mut [u8],
    first: &'a [u8],
    second: &'a [u8],
    first_rows: usize,
    row_bytes: usize,
}

impl StagedCopy<'_> {
    fn copy(&mut self, source_row: usize, destination_row: usize, count: usize) -> Result<()> {
        let mut source_row = source_row;
        let mut destination_row = destination_row;
        let mut count = count;
        let first_rows = self.first_rows;
        let row_bytes = self.row_bytes;
        if source_row < first_rows {
            let take = count.min(first_rows - source_row);
            copy_span(self.destination, destination_row, self.first, source_row, row_bytes, take)?;
            source_row += take;
            destination_row += take;
            count -= take;
        }
        if count > 0 {
            copy_span(
                self.destination,
                destination_row,
                self.second,
                source_row - first_rows,
                row_bytes,
                count,
            )?;
        }
        Ok(())
    }
}

fn copy_span(
    dst: &mut [u8],
    destination_row: usize,
    source: &[u8],
    source_row: usize,
    row_bytes: usize,
    rows: usize,
) -> Result<()> {
    let len = rows
        .checked_mul(row_bytes)
        .ok_or(EngramError::Overflow { what: "Engram staged row bytes" })?;
    let source_at = source_row
        .checked_mul(row_bytes)
        .ok_or(EngramError::Overflow { what: "Engram source offset" })?;
    let destination_at = destination_row
        .checked_mul(row_bytes)
        .ok_or(EngramError::Overflow { what: "Engram destination offset" })?;
    let source_end =
        source_at.checked_add(len).ok_or(EngramError::Overflow { what: "Engram source offset" })?;
    let destination_end = destination_at
        .checked_add(len)
        .ok_or(EngramError::Overflow { what: "Engram destination offset" })?;
    let source = source.get(source_at..source_end).ok_or_else(|| {
        EngramError::State(format!(
            "Engram source range {source_at}..{source_end} is outside {} bytes",
            source.len()
        ))
    })?;
    let destination_len = dst.len();
    let target = dst.get_mut(destination_at..destination_end).ok_or_else(|| {
        EngramError::State(format!(
            "Engram staged range {destination_at}..{destination_end} is outside {destination_len} bytes"
        ))
    })?;
    target.copy_from_slice(source);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::deepseek41::reference;
    use crate::deepseek41::runtime::test_support::small_config;
    use ares_gguf::GgufBuilder;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::{Duration, Instant};

    static DISK_TEST: AtomicU64 = AtomicU64::new(0);

    fn synthetic_engram() -> Engram {
        let layers = vec![1, 14];
        let ngram_size = 4;
        let heads_per_ngram = 8;
        let row_dim = 32;
        let cols = (ngram_size - 1) * heads_per_ngram;
        let rows_per_layer = vec![500u64, 700];
        let mut offsets = Vec::with_capacity(layers.len() * cols);
        let mut primes = Vec::with_capacity(layers.len() * cols);
        for (layer, &rows) in rows_per_layer.iter().enumerate() {
            for column in 0..cols {
                let index = layer * cols + column;
                let prime = 13 + (index as u64 * 7) % 29;
                let offset = (index as u64 * 5) % 170;
                assert!(offset + prime <= rows);
                offsets.push(offset);
                primes.push(prime);
            }
        }
        let multipliers = vec![
            0x9E37_79B9_7F4A_7C15,
            0xBF58_476D_1CE4_E5B9,
            0x94D0_49BB_1331_11EB,
            0xD6E8_FEB8_6659_FD93,
            0x2545_F491_4F6C_DD1D,
            0x9E37_79B9_7F4A_7C15,
            0x632B_E59B_D9B4_E019,
            0xC2B2_AE3D_27D4_EB4F,
        ];
        let token_map: Vec<u32> = (0..64u32).map(|token| (token * 7 + 3) % 32).collect();
        let pad_token = token_map[2];
        Engram {
            layers,
            ngram_size,
            heads_per_ngram,
            row_dim,
            multipliers,
            primes,
            offsets,
            rows_per_layer,
            token_map,
            pad_token,
            compressed_vocab: 32,
        }
    }

    fn synthetic_table(rows: u64, row_bytes: usize) -> Vec<u8> {
        let mut table = vec![0u8; rows as usize * row_bytes];
        for row in 0..rows as usize {
            let at = row * row_bytes;
            table[at] = 0x00;
            table[at + 1] = 0x3c;
            for byte in 2..row_bytes {
                table[at + byte] = ((row * 31 + byte * 17) & 0xff) as u8;
            }
        }
        table
    }

    fn test_feed(
        e: &Engram,
        vocab: usize,
        table: Vec<u8>,
        cache_bytes: usize,
        slots: u32,
    ) -> EngramFeed {
        let row_bytes = row_bytes(e).unwrap();
        let total_rows = total_table_rows(e).unwrap();
        check_cache_bytes(row_bytes, cache_bytes).unwrap();
        let cache = (cache_bytes > 0).then(|| RowCache::new(row_bytes, cache_bytes));
        let actual =
            if cache.as_ref().is_some_and(|cache| cache.capacity() > 0) { cache_bytes } else { 0 };
        let memory = MemoryRows::new(table, row_bytes, total_rows, cache);
        EngramFeed::from_parts(
            Some(e.clone()),
            vocab,
            Some(Store::Memory(memory)),
            slots,
            cache_bytes,
            actual,
            None,
        )
    }

    fn memory_reads(feed: &EngramFeed) -> u64 {
        match feed.store.as_ref().unwrap() {
            Store::Memory(memory) => memory.reads,
            Store::Disk(_) => panic!("the test feed is in memory"),
        }
    }

    fn expected_rows(e: &Engram, layer: usize, pos: usize, token: u32, recent: &[u32]) -> Vec<u64> {
        let current = e.token_map[token as usize];
        let base = layer_row_base(e, layer).unwrap();
        reference::engram_hash_rows(e, layer, pos, current, recent)
            .into_iter()
            .map(|row| base + row)
            .collect()
    }

    #[test]
    fn hashes_match_reference_with_pad_window_and_layer_bases() {
        let e = synthetic_engram();
        assert_eq!(layer_row_base(&e, 0).unwrap(), 0);
        assert_eq!(layer_row_base(&e, 1).unwrap(), 500);
        assert_eq!(e.cols(), 24);
        let recent_full = [5u32, 9, 17];
        for pos in 0..=5usize {
            let recent = &recent_full[3 - pos.min(3)..];
            let current = 11u32;
            for layer in 0..2usize {
                let got = hash_rows(&e, layer, pos, current, recent).unwrap();
                let want: Vec<u64> = reference::engram_hash_rows(&e, layer, pos, current, recent)
                    .into_iter()
                    .map(|row| layer_row_base(&e, layer).unwrap() + row)
                    .collect();
                assert_eq!(got, want, "pos {pos} layer {layer}");
                assert_eq!(got.len(), e.cols());
            }
        }
        let got = hash_rows(&e, 0, 0, 5, &[]).unwrap();
        let mult = &e.multipliers[0..4];
        let pad = u64::from(e.pad_token);
        let first = 5u64.wrapping_mul(mult[0]) ^ pad.wrapping_mul(mult[1]);
        let second = first ^ pad.wrapping_mul(mult[2]);
        let third = second ^ pad.wrapping_mul(mult[3]);
        assert_eq!(got[0], e.offsets[0] + first % e.primes[0]);
        assert_eq!(got[8], e.offsets[8] + second % e.primes[8]);
        assert_eq!(got[16], e.offsets[16] + third % e.primes[16]);

        let err = hash_rows(&e, 2, 0, 0, &[]).unwrap_err();
        assert!(matches!(err, EngramError::Layer { index: 2, layers: 2 }));
        let err = hash_rows(&e, 0, 2, 1, &[1]).unwrap_err();
        assert!(matches!(err, EngramError::Recent { pos: 2, need: 2, have: 1 }));
        let mut broken = e.clone();
        broken.primes[0] = 0;
        assert!(matches!(hash_rows(&broken, 0, 0, 0, &[]), Err(EngramError::Invalid(_))));
        let mut broken = e.clone();
        broken.rows_per_layer[0] = 1;
        assert!(matches!(hash_rows(&broken, 0, 0, 0, &[]), Err(EngramError::HashRow { .. })));
    }

    #[test]
    fn feed_stages_tokens_columns_and_layers_for_engram_dequant() {
        let e = synthetic_engram();
        let table = synthetic_table(1200, 18);
        let mut feed = test_feed(&e, 64, table.clone(), 0, 1);
        assert!(feed.begin_sequence(0, 0).unwrap().is_none());
        let raw = [3u32, 5, 8];
        feed.ask(&[(0, &raw)]).unwrap();
        assert!(feed.is_done());
        let staged = feed.rows().unwrap();
        assert_eq!(staged.tokens(), 3);
        assert_eq!(staged.layers(), 2);
        assert_eq!(staged.cols(), 24);
        assert_eq!(staged.row_bytes(), 18);
        assert_eq!(staged.rows_per_token(), 48);
        assert_eq!(staged.dequant_chunk_tokens(), MAX_DEQUANT_ROWS / 24);
        assert_eq!(staged.bytes().len(), 2 * 3 * 24 * 18);

        let mut recent = Vec::new();
        let mut token_rows = Vec::new();
        for (at, &token) in raw.iter().enumerate() {
            let mut rows = Vec::new();
            for layer in 0..2usize {
                for row in expected_rows(&e, layer, at, token, &recent) {
                    rows.push((layer, row));
                }
            }
            token_rows.push(rows);
            recent.push(e.token_map[token as usize]);
            if recent.len() > 3 {
                recent.remove(0);
            }
        }

        for layer in 0..2usize {
            let mut expected_layer = Vec::new();
            for (at, rows) in token_rows.iter().enumerate() {
                let mut expected_token = Vec::new();
                for &(row_layer, row) in rows {
                    if row_layer == layer {
                        let start = row as usize * 18;
                        expected_token.extend_from_slice(&table[start..start + 18]);
                    }
                }
                assert_eq!(staged.token(layer, at).unwrap(), expected_token);
                expected_layer.extend_from_slice(&expected_token);
            }
            assert_eq!(staged.layer(layer).unwrap(), expected_layer);
        }

        let relative = reference::engram_hash_rows(&e, 1, 0, e.token_map[3], &[]);
        let row = (500 + relative[0]) as usize;
        assert_eq!(staged.row(1, 0, 0).unwrap(), &table[row * 18..(row + 1) * 18]);
        let row = token_rows[2].iter().filter(|(layer, _)| *layer == 0).nth(23).unwrap().1 as usize;
        assert_eq!(staged.row(0, 2, 23).unwrap(), &table[row * 18..(row + 1) * 18]);
        assert!(matches!(staged.layer(2), Err(EngramError::Layer { index: 2, layers: 2 })));
        assert!(matches!(
            staged.token(0, 3),
            Err(EngramError::Index { what: "token", index: 3, len: 3 })
        ));
        assert!(matches!(
            staged.row(0, 0, 24),
            Err(EngramError::Index { what: "column", index: 24, len: 24 })
        ));

        feed.advance(0, &raw).unwrap();
        assert_eq!(feed.position(0), 3);
        let saved = feed.save(0).unwrap();
        assert_eq!(saved, feed.saved_at(3, &raw).unwrap());
        assert_eq!(feed.saved_bytes(), 8 + 4 * 3);
    }

    #[test]
    fn feed_tracks_windows_saves_restores_and_sequence_faults() {
        let e = synthetic_engram();
        let table = synthetic_table(1200, 18);
        let mut feed = test_feed(&e, 64, table.clone(), 0, 2);
        assert!(feed.begin_sequence(0, 0).unwrap().is_none());
        assert!(feed.begin_sequence(1, 0).unwrap().is_none());
        let first = [3u32, 5];
        feed.ask(&[(0, &first), (1, &[8])]).unwrap();
        let staged = feed.rows().unwrap();
        assert_eq!(staged.tokens(), 3);
        let mapped3 = e.token_map[3];
        for (at, (token, pos, recent)) in
            [(3u32, 0usize, vec![]), (5, 1, vec![mapped3]), (8, 0, vec![])].into_iter().enumerate()
        {
            let rows = expected_rows(&e, 0, pos, token, &recent);
            let row = rows[0] as usize;
            assert_eq!(staged.row(0, at, 0).unwrap(), &table[row * 18..(row + 1) * 18]);
        }

        feed.advance(0, &first).unwrap();
        feed.advance(1, &[8]).unwrap();
        assert_eq!(feed.position(0), 2);
        assert_eq!(feed.position(1), 1);
        let saved = feed.save(0).unwrap();
        assert_eq!(saved, feed.saved_at(2, &first).unwrap());

        let second = [7u32];
        feed.ask(&[(0, &second), (1, &second)]).unwrap();
        let staged = feed.rows().unwrap();
        assert_eq!(staged.tokens(), 2);
        let recent0 = vec![e.token_map[3], e.token_map[5]];
        let rows = expected_rows(&e, 0, 2, 7, &recent0);
        let row = rows[0] as usize;
        assert_eq!(staged.row(0, 0, 0).unwrap(), &table[row * 18..(row + 1) * 18]);
        let recent1 = vec![e.token_map[8]];
        let rows = expected_rows(&e, 1, 1, 7, &recent1);
        let row = rows[0] as usize;
        assert_eq!(staged.row(1, 1, 0).unwrap(), &table[row * 18..(row + 1) * 18]);

        let mut other = test_feed(&e, 64, table, 0, 2);
        other.restore(1, &saved).unwrap();
        assert_eq!(other.position(1), 2);
        assert!(other.begin_sequence(1, 2).unwrap().is_none());
        let err = other.restore(0, &saved[..saved.len() - 1]).unwrap_err();
        assert!(matches!(err, EngramError::State(_)));
        let mut bad_count = saved.clone();
        bad_count[4..8].copy_from_slice(&4u32.to_le_bytes());
        assert!(matches!(other.restore(0, &bad_count), Err(EngramError::State(_))));
        let mut bad_token = saved.clone();
        bad_token[8..12].copy_from_slice(&999u32.to_le_bytes());
        assert!(matches!(other.restore(0, &bad_token), Err(EngramError::State(_))));

        feed.advance(0, &second).unwrap();
        assert_eq!(feed.position(0), 3);
        let fault = feed.begin_sequence(0, 9).unwrap().expect("slot 0 moved to cell 9");
        assert_eq!(fault.slot, 0);
        assert_eq!(
            fault.message,
            "the rows of slot 0 start at cell 9 and its sequence is at cell 3"
        );
        assert_eq!(feed.position(0), 9);
        assert!(feed.begin_sequence(0, 0).unwrap().is_none());
        assert_eq!(feed.position(0), 0);
    }

    #[test]
    fn disk_feed_reads_rows_of_a_real_iq4_nl_gguf_through_row_reader() {
        let mut e = synthetic_engram();
        e.token_map.truncate(32);
        let rows = total_table_rows(&e).unwrap();
        let row_bytes = row_bytes(&e).unwrap();
        let table = synthetic_table(rows, row_bytes);
        let bytes = GgufBuilder::new()
            .tensor(TABLE_TENSOR, &[e.row_dim as u64, rows], GgmlType::IQ4_NL, table.clone())
            .build();
        let n = DISK_TEST.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir()
            .join(format!("ares-ds4-engram-disk-{}-{n}.gguf", std::process::id()));
        std::fs::write(&path, bytes).unwrap();
        let gguf = Gguf::open(&path).unwrap();
        let mut config = small_config(4, true);
        config.engram = Some(e.clone());
        let report = Arc::new(RowCacheReport::new());
        let cache = EngramCache { budget: 1024, limit: 2048, report: Some(report.clone()) };
        let mut feed = EngramFeed::open_with_cache(&gguf, &config, cache, 1, &[]).unwrap();
        let _ = std::fs::remove_file(&path);
        let snapshot = report.snapshot();
        assert_eq!(snapshot.planned, 1024);
        assert_eq!(snapshot.limit, 2048);
        assert_eq!(snapshot.budget, 1024);
        assert!(snapshot.capacity > 0);
        assert_eq!(snapshot.failures, 0);
        assert!(feed.begin_sequence(0, 0).unwrap().is_none());
        let raw = [3u32, 5, 8];
        feed.ask(&[(0, &raw)]).unwrap();
        let deadline = Instant::now() + Duration::from_secs(10);
        while !feed.is_done() {
            feed.poll();
            assert!(Instant::now() < deadline, "the disk Engram feed did not finish");
            std::thread::sleep(Duration::from_micros(200));
        }
        let staged = feed.rows().unwrap();
        assert_eq!(staged.tokens(), 3);
        assert_eq!(staged.layers(), 2);
        assert_eq!(staged.cols(), e.cols());
        assert_eq!(staged.row_bytes(), row_bytes);
        let mut recent = Vec::new();
        for (at, &token) in raw.iter().enumerate() {
            for layer in 0..e.layers.len() {
                let expected = expected_rows(&e, layer, at, token, &recent);
                for (column, row) in expected.into_iter().enumerate() {
                    let start = row as usize * row_bytes;
                    assert_eq!(
                        staged.row(layer, at, column).unwrap(),
                        &table[start..start + row_bytes],
                        "token {token} at {at} layer {layer} column {column}"
                    );
                }
            }
            recent.push(e.token_map[token as usize]);
            if recent.len() > 3 {
                recent.remove(0);
            }
        }
        feed.advance(0, &raw).unwrap();
    }

    #[test]
    fn cache_reuses_rows_within_a_step_and_across_restarts() {
        let e = synthetic_engram();
        let table = synthetic_table(1200, 18);
        let token = 3u32;
        let rows = expected_rows(&e, 0, 0, token, &[]);
        let mut all: Vec<u64> = rows;
        all.extend(expected_rows(&e, 1, 0, token, &[]));
        let unique: std::collections::BTreeSet<u64> = all.iter().copied().collect();
        let total = all.len() as u64;
        let unique_count = unique.len() as u64;
        assert!(unique_count <= total);

        let cache_bytes = unique.len() * (18 + 25) * 2;
        let mut feed = test_feed(&e, 64, table.clone(), cache_bytes, 2);
        feed.ask(&[(0, &[token]), (1, &[token])]).unwrap();
        let staged = feed.rows().unwrap();
        assert_eq!(staged.tokens(), 2);
        assert_eq!(memory_reads(&feed), unique_count);
        let stats = feed.cache_stats();
        assert_eq!(stats.misses, unique_count);
        assert_eq!(stats.hits, 2 * total - unique_count);

        feed.restart(0).unwrap();
        feed.restart(1).unwrap();
        feed.ask(&[(0, &[token]), (1, &[token])]).unwrap();
        let _ = feed.rows().unwrap();
        assert_eq!(memory_reads(&feed), unique_count);
        let stats2 = feed.cache_stats();
        assert_eq!(stats2.hits, stats.hits + 2 * total);
        assert_eq!(stats2.misses, stats.misses);

        let mut uncached = test_feed(&e, 64, table, 0, 2);
        uncached.ask(&[(0, &[token]), (1, &[token])]).unwrap();
        let _ = uncached.rows().unwrap();
        assert_eq!(memory_reads(&uncached), 2 * total);
        assert_eq!(uncached.cache_stats(), CacheStats::default());
    }

    #[test]
    fn batch_ask_deduplicates_sorts_and_stages_every_request() {
        let rows = [9u64, 2, 9, 5, 2];
        let (unique, map) = unique_sorted_rows(&rows).unwrap();
        assert_eq!(unique, vec![2, 5, 9]);
        assert_eq!(map, vec![2, 0, 2, 1, 0]);

        let e = synthetic_engram();
        let table = synthetic_table(1200, 18);
        let mut feed = test_feed(&e, 64, table.clone(), 0, 2);
        feed.begin_sequence(0, 0).unwrap();
        feed.begin_sequence(1, 0).unwrap();
        let requests = [
            RowRequest { slot: 0, position: 0, token: 3 },
            RowRequest { slot: 1, position: 0, token: 3 },
            RowRequest { slot: 0, position: 1, token: 5 },
        ];
        let mapped3 = e.token_map[3];
        let expected: Vec<(usize, u32, Vec<u32>)> =
            vec![(0, 3, Vec::new()), (0, 3, Vec::new()), (1, 5, vec![mapped3])];
        let mut unique_rows = std::collections::BTreeSet::new();
        for &(pos, token, ref recent) in &expected {
            for layer in 0..e.layers.len() {
                unique_rows.extend(expected_rows(&e, layer, pos, token, recent));
            }
        }
        let unique_count = unique_rows.len() as u64;
        assert!(unique_count < (requests.len() * e.layers.len() * e.cols()) as u64);

        feed.ask_rows(&requests).unwrap();
        assert_eq!(memory_reads(&feed), unique_count);
        let staged = feed.rows().unwrap();
        assert_eq!(staged.tokens(), requests.len());
        assert_eq!(staged.layers(), e.layers.len());
        assert_eq!(staged.cols(), e.cols());
        assert_eq!(staged.row_bytes(), 18);
        for (request_index, &(pos, token, ref recent)) in expected.iter().enumerate() {
            for layer in 0..e.layers.len() {
                for (column, row) in
                    expected_rows(&e, layer, pos, token, recent).into_iter().enumerate()
                {
                    let start = row as usize * 18;
                    assert_eq!(
                        staged.row(layer, request_index, column).unwrap(),
                        &table[start..start + 18],
                        "request {request_index} layer {layer} column {column}"
                    );
                }
            }
        }
        feed.advance(0, &[3, 5]).unwrap();
        feed.advance(1, &[3]).unwrap();
        assert_eq!(feed.position(0), 2);
        assert_eq!(feed.position(1), 1);
    }

    #[test]
    fn batch_ask_prefetch_warms_cache_and_rejects_position_gaps() {
        let e = synthetic_engram();
        let table = synthetic_table(1200, 18);
        let tokens = [3u32, 5, 8, 3, 5, 8];
        let requests: Vec<RowRequest> = tokens
            .iter()
            .enumerate()
            .map(|(pos, &token)| RowRequest { slot: 0, position: pos as u32, token })
            .collect();
        let mut unique_rows = std::collections::BTreeSet::new();
        let mut recent = Vec::new();
        for (pos, &token) in tokens.iter().enumerate() {
            for layer in 0..e.layers.len() {
                unique_rows.extend(expected_rows(&e, layer, pos, token, &recent));
            }
            recent.push(e.token_map[token as usize]);
            if recent.len() > 3 {
                recent.remove(0);
            }
        }
        let unique_count = unique_rows.len() as u64;
        let cache_bytes = unique_rows.len() * (18 + 25) + 1024;
        let mut feed = test_feed(&e, 64, table.clone(), cache_bytes, 1);
        feed.begin_sequence(0, 0).unwrap();
        let reads_before = feed.reads;
        let prefetched = feed.prefetch_rows(&requests).unwrap();
        assert_eq!(prefetched as u64, unique_count);
        assert_eq!(feed.reads, reads_before + 1);
        assert_eq!(memory_reads(&feed), unique_count);

        feed.ask_rows(&requests).unwrap();
        assert_eq!(feed.reads, reads_before + 1, "the exact prefetch is reused");
        assert_eq!(memory_reads(&feed), unique_count);
        let staged = feed.rows().unwrap();
        assert_eq!(staged.tokens(), tokens.len());
        let mut recent = Vec::new();
        for (pos, &token) in tokens.iter().enumerate() {
            for layer in 0..e.layers.len() {
                for (column, row) in
                    expected_rows(&e, layer, pos, token, &recent).into_iter().enumerate()
                {
                    let start = row as usize * 18;
                    assert_eq!(
                        staged.row(layer, pos, column).unwrap(),
                        &table[start..start + 18],
                        "token {pos} layer {layer} column {column}"
                    );
                }
            }
            recent.push(e.token_map[token as usize]);
            if recent.len() > 3 {
                recent.remove(0);
            }
        }
        feed.advance(0, &tokens).unwrap();
        assert_eq!(feed.position(0), tokens.len() as u32);

        feed.restart(0).unwrap();
        let hits_before = feed.cache_stats().hits;
        let reads = memory_reads(&feed);
        feed.ask_rows(&requests).unwrap();
        let _ = feed.rows().unwrap();
        assert_eq!(memory_reads(&feed), reads, "the second step reads from the cache");
        assert_eq!(feed.cache_stats().hits, hits_before + unique_count);

        let error = feed.ask_rows(&[RowRequest { slot: 0, position: 1, token: 3 }]).unwrap_err();
        assert!(matches!(error, EngramError::State(_)));

        let mut limited = test_feed(&e, 64, table, 18 + 25, 1);
        limited.begin_sequence(0, 0).unwrap();
        assert_eq!(limited.cache_capacity(), 1);
        assert_eq!(limited.prefetch_rows(&requests).unwrap(), 1);
        assert_eq!(memory_reads(&limited), 1);
        limited.ask_rows(&requests).unwrap();
        let staged = limited.rows().unwrap();
        assert_eq!(staged.tokens(), tokens.len());
        assert_eq!(memory_reads(&limited), unique_count);

        let mut uncached = test_feed(&e, 64, synthetic_table(1200, 18), 0, 1);
        uncached.begin_sequence(0, 0).unwrap();
        assert_eq!(uncached.prefetch_rows(&requests).unwrap(), 0);
        assert_eq!(memory_reads(&uncached), 0);
    }

    #[test]
    fn read_ahead_is_reused_for_exact_shorter_and_wider_steps() {
        let e = synthetic_engram();
        let table = synthetic_table(1200, 18);
        let mut feed = test_feed(&e, 64, table, 0, 1);
        feed.begin_sequence(0, 0).unwrap();
        let first = [1u32, 2, 3];
        feed.ask(&[(0, &first)]).unwrap();
        let _ = feed.rows().unwrap();
        feed.advance(0, &first).unwrap();

        let second = [4u32, 5, 6];
        feed.hint(0, 3, second.to_vec());
        feed.read_hint().unwrap();
        assert_eq!(feed.ahead.len(), 1);
        let reads = feed.reads;
        feed.ask(&[(0, &second)]).unwrap();
        assert_eq!(feed.ahead.len(), 0);
        assert_eq!(feed.reads, reads);
        let _ = feed.rows().unwrap();
        feed.advance(0, &second).unwrap();

        let third = [7u32, 8, 9];
        feed.hint(0, 6, third.to_vec());
        feed.read_hint().unwrap();
        let reads = feed.reads;
        feed.ask(&[(0, &third[..2])]).unwrap();
        assert_eq!(feed.reads, reads);
        assert_eq!(feed.rows().unwrap().tokens(), 2);

        feed.restart(0).unwrap();
        feed.hint(0, 0, third[..2].to_vec());
        feed.read_hint().unwrap();
        let reads = feed.reads;
        feed.ask(&[(0, &third)]).unwrap();
        assert_eq!(feed.reads, reads + 1, "the wider step reads its last token");
        let staged = feed.rows().unwrap();
        assert_eq!(staged.tokens(), 3);
        let rows = expected_rows(&e, 0, 2, third[2], &[e.token_map[7], e.token_map[8]]);
        let table = match feed.store.as_ref().unwrap() {
            Store::Memory(memory) => &memory.data,
            Store::Disk(_) => panic!("memory"),
        };
        let row = rows[0] as usize;
        assert_eq!(staged.row(0, 2, 0).unwrap(), &table[row * 18..(row + 1) * 18]);
    }

    #[test]
    fn limits_and_failures_are_reported_clearly() {
        let e = synthetic_engram();
        let table = synthetic_table(1200, 18);
        let mut feed = test_feed(&e, 64, table, 0, 1);
        let err = feed.ask(&[(0, &[64u32])]).unwrap_err();
        assert!(matches!(err, EngramError::Token { token: 64, vocab: 64 }));
        assert!(feed.is_done());
        let err = feed.ask(&[(3, &[1u32])]).unwrap_err();
        assert!(matches!(err, EngramError::Slot { slot: 3, slots: 1 }));

        feed.begin_sequence(0, 0).unwrap();
        let err = feed.advance(0, &[1, 64]).unwrap_err();
        assert!(matches!(err, EngramError::Token { token: 64, vocab: 64 }));
        assert_eq!(feed.position(0), 0);
        feed.begin_sequence(0, u32::MAX).unwrap();
        let err = feed.advance(0, &[1]).unwrap_err();
        assert!(matches!(err, EngramError::State(_)));
        assert_eq!(feed.position(0), u32::MAX);

        feed.begin_sequence(0, 0).unwrap();
        feed.ask(&[(0, &[])]).unwrap();
        assert!(feed.is_done());
        let staged = feed.rows().unwrap();
        assert_eq!(staged.tokens(), 0);
        assert_eq!(staged.layers(), 2);
        assert!(staged.bytes().is_empty());

        if let Some(Store::Memory(memory)) = &mut feed.store {
            memory.fail = Some("synthetic disk failure".into());
        }
        let err = feed.ask(&[(0, &[1u32])]).unwrap_err();
        match err {
            EngramError::Read(message) => assert!(message.contains("synthetic disk failure")),
            other => panic!("unexpected error: {other}"),
        }
        if let Some(Store::Memory(memory)) = &mut feed.store {
            memory.fail = None;
        }
        feed.ask(&[(0, &[1u32])]).unwrap();
        let _ = feed.rows().unwrap();

        if let Some(Store::Memory(memory)) = &mut feed.store {
            let mut batch = Batch::new();
            let err = memory.start(&mut batch, &[memory.n_rows]).unwrap_err();
            assert!(matches!(
                err,
                EngramError::Layout(LayoutError::RowOutOfRange { row: 1200, rows: 1200 })
            ));
        }

        feed.begin_sequence(0, 0).unwrap();
        feed.ask(&[(0, &[1u32])]).unwrap();
        feed.asked_tokens = usize::MAX;
        assert!(matches!(feed.rows(), Err(EngramError::Overflow { .. })));

        assert_eq!(most_bytes(None, 1 << 20, 8), 0);
        assert_eq!(saved_bytes(Some(&e)), 8 + 4 * 3);
        assert!(most_bytes(Some(&e), 1 << 20, 16) > most_bytes(Some(&e), 1 << 20, 8));
        let mut broken = e.clone();
        broken.row_dim = 30;
        assert!(matches!(row_bytes(&broken), Err(EngramError::Invalid(_))));
    }

    #[test]
    fn row_cache_resizes_under_pressure_within_its_explicit_cap() {
        let e = synthetic_engram();
        let row_bytes = row_bytes(&e).unwrap();
        let table = synthetic_table(1200, row_bytes);
        let report = Arc::new(RowCacheReport::new());
        let slot = row_bytes + 25;
        let cache =
            EngramCache { budget: slot * 32, limit: slot * 64, report: Some(report.clone()) };
        let mut config = small_config(4, true);
        config.n_vocab = 64;
        config.engram = Some(e.clone());
        let mut feed = EngramFeed::in_memory_with_cache(&config, table, cache, 1).unwrap();
        assert_eq!(feed.cache_limit(), slot * 64);
        assert_eq!(feed.cache_budget(), slot * 32);
        assert_eq!(feed.cache_capacity(), 32);
        assert_eq!(report.snapshot().capacity, 32);

        let smaller = feed.set_cache_budget(slot * 16).unwrap();
        assert_eq!(smaller, slot * 16);
        assert_eq!(feed.cache_capacity(), 16);
        assert_eq!(feed.cache_shrinks(), 1);
        assert_eq!(feed.cache_grows(), 0);
        assert_eq!(report.snapshot().shrinks, 1);

        let capped = feed.set_cache_budget(usize::MAX).unwrap();
        assert_eq!(capped, slot * 64, "the explicit cap clamps growth");
        assert_eq!(feed.cache_capacity(), 64);
        assert_eq!(feed.cache_shrinks(), 1);
        assert_eq!(feed.cache_grows(), 1);
        assert_eq!(report.snapshot().budget, slot * 64);

        let none = feed.set_cache_budget(0).unwrap();
        assert_eq!(none, 0);
        assert_eq!(feed.cache_capacity(), 0);
        assert_eq!(feed.cache_shrinks(), 2);
        feed.ask(&[(0, &[3u32])]).unwrap();
        let staged = feed.rows().unwrap();
        assert_eq!(staged.tokens(), 1);
        assert_eq!(memory_reads(&feed), 48);
    }

    #[test]
    fn row_cache_oversized_growth_failure_is_reported_and_keeps_the_cache() {
        let e = Engram { row_dim: 256, ..synthetic_engram() };
        let row_bytes = row_bytes(&e).unwrap();
        let table = synthetic_table(1200, row_bytes);
        let report = Arc::new(RowCacheReport::new());
        let cache =
            EngramCache { budget: row_bytes + 25, limit: usize::MAX, report: Some(report.clone()) };
        let mut config = small_config(4, true);
        config.n_vocab = 64;
        config.engram = Some(e);
        let mut feed = EngramFeed::in_memory_with_cache(&config, table, cache, 1).unwrap();
        let before = feed.cache_budget();
        let error = feed.set_cache_budget(usize::MAX).unwrap_err();
        match error {
            EngramError::Memory { what, .. } => assert_eq!(what, "the Engram row cache"),
            other => panic!("unexpected error: {other}"),
        }
        assert_eq!(feed.cache_budget(), before);
        assert_eq!(feed.cache_failures(), 1);
        let snapshot = report.snapshot();
        assert_eq!(snapshot.failures, 1);
        assert!(snapshot.last_failure.is_some());
        assert_eq!(snapshot.budget, before);
        assert_ne!(before, usize::MAX);
    }

    #[test]
    fn an_oversized_row_cache_budget_is_refused_before_allocation() {
        let e = Engram { row_dim: 256, ..synthetic_engram() };
        let row_bytes = row_bytes(&e).unwrap();
        let table = synthetic_table(1200, row_bytes);
        let report = Arc::new(RowCacheReport::new());
        let cache =
            EngramCache { budget: usize::MAX, limit: usize::MAX, report: Some(report.clone()) };
        let mut config = small_config(4, true);
        config.n_vocab = 64;
        config.engram = Some(e);
        let error = EngramFeed::in_memory_with_cache(&config, table, cache, 1).unwrap_err();
        assert!(matches!(error, EngramError::Memory { what: "the Engram row cache", .. }));
        assert_eq!(report.snapshot().failures, 1);
    }
}
