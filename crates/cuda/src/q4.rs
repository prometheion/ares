//! The kernels of the `qwen4exp` architecture (Qwen3.8-Flash-Next, the preview
//! of Qwen4) beyond what [`LayerKernels`](crate::LayerKernels) and
//! [`AttentionKernels`](crate::AttentionKernels) have, from `kernels/q4.cu`:
//! the stream mixer, the device part of the hashed n-gram embedding, and the
//! indexer of the sparse attention with its block scores, the selection of
//! the cells a row attends to and the hand-over of that selection to the
//! attention kernels. `docs/dev/studies/qwen4exp-architecture.md` (sections 3.3,
//! 3.4 and 3.6) defines what they compute.
//!
//! They follow the layer kernels: sizes are arguments, the rows of a step and
//! their sequences come from the step record ([`StepRecord`](crate::StepRecord)),
//! a window reads recurrent state and never writes it, and a commit writes
//! the accepted rows (`CommitSet::Deferred` at the end of the step for
//! segments with drafts, `CommitSet::Direct` right after the window for
//! segments whose rows are certain).
//!
//! # A read and a write of the stream mixer
//!
//! ```text
//! stream_norm        R -> xn                    (or stream_write_norm: the write of the block
//!                                                before and this norm in one pass)
//! product down       xn -> down                 Kernels::matvec_exact: f32 activations
//! squash             down -> lo
//! product up         lo -> gate
//! product inject     xn -> inj
//! mix_quant          xn, gate -> m              as quantized activations for the block's products
//! ... the block ...
//! stream_write       R += out * 2 sigmoid(inj / hc)
//! ```
//!
//! The three projections of a mixer multiply unquantized values, whatever type the
//! file stores them in (float matrices in most files, Q8_0 in some):
//! [`Kernels::matvec_exact`](crate::Kernels::matvec_exact) reads only the f32 section
//! of an activation buffer, so `stream_norm` and `squash` write plain f32: point them
//! at that section (`values_at` of [`ares_quant::act::Layout`]) and no quantization runs in
//! front of
//! those products. For more rows than the decode kernels take, the prefill
//! activations are prepared from the same f32 values. The fused read
//! ([`Q4Kernels::read_down`], [`Q4Kernels::read_up`]) takes every weight type too.
//!
//! # The hashed n-gram embedding: what the host supplies
//!
//! Per row of the step the stored bytes of the table rows of all heads, in
//! head order, in one buffer that goes to the device with the step
//! ([`NgramShape::fetched_row_bytes`]: 1440 bytes per row for Flash-Next's
//! IQ4_NL table; the table may be of any weight type). The host computes the
//! row ids from the row's token and the tokens of the two cells before it in
//! the same sequence (for a row inside a window those are the rows before it)
//! and reads the rows from the model file. Then:
//!
//! ```text
//! ngram_decode       fetched -> emb
//! products           emb -> key (ple_key), value (ple_value)
//! ngram_gate         key, value, R -> gated, nrm
//! ngram_window       R += gated + silu(conv(history, nrm))      the history is not written
//! ngram_commit       history <- nrm of the accepted rows
//! ```
//!
//! # An attention layer's indexer
//!
//! State: a **key pool** per attention layer (a slot holds the pooled keys of
//! the `128 / B` blocks of one table entry, in [`KeyFormat`]), addressed
//! through a `u32` array parallel to the attention tables (same index, the
//! value is the slot in the key pool); and per sequence slot the **carried
//! state** ([`IndexerShape::carry_len`] f32: the raw keys of the cells of the
//! unfinished block and the rotation of its first cell).
//!
//! ```text
//! products           m -> iq (indexer.q_proj), raw (indexer.k_proj)
//! indexer_window     iq -> u (normed, rotated); pooled keys of the blocks the rows complete
//! indexer_commit(Direct)
//! block_scores       u, key pool -> scores      rows past the dense limit
//! select             scores -> lists of cell ranges per row, written into the attention plan
//! hand_over          lists -> the reserved items of the plan
//! AttentionKernels::attend
//! ... end of the step:
//! indexer_commit(Deferred)
//! ```
//!
//! The cell and the table of a row are read from the attention plan's row
//! array ([`AttnRow`]). All launches are `unsafe`: the device trusts the
//! addresses it is given.

use std::sync::{Arc, Mutex};

use ares_core::GgmlType;
use ares_core::ggml_type::ALL_TYPES;

use crate::attention::{AttnItem, AttnRow, ENTRY_CELLS};
use crate::device::Device;
use crate::error::{Error, Result, check_align, invalid};
use crate::kernels::types;
use crate::layers::{CommitSet, StepDims};
use crate::memory::{DeviceBuffer, DevicePtr};
use crate::module::{Args, Function, Image, Module, image};
use crate::stream::{Event, Stream};

static IMAGE: Image = image!("q4");

/// The fused read of the stream mixer for the quantized types (`kernels/q4_reads.cu`).
static READS_IMAGE: Image = image!("q4_reads");
/// The fused read in one launch for every reader (`kernels/q4_read_one.cu`).
static READ_ONE_IMAGE: Image = image!("q4_read_one");
/// The fused read on the tensor cores (`kernels/q4_read_tiles.cu`), and the type of `down` and
/// `up` it reads.
static READ_TILES_IMAGE: Image = image!("q4_read_tiles");
const TILES_TYPE: GgmlType = GgmlType::Q8_0;
/// The read of the stream mixer for the rows of a prompt (`kernels/q4_wide.cu`).
static WIDE_IMAGE: Image = image!("q4_wide");
/// The parts of it that keep the mixer's gate out of memory (`kernels/q4_prompt.cu`).
static PROMPT_IMAGE: Image = image!("q4_prompt");

// The kernels read these two types of the attention module by offset.
const _: () = {
    assert!(std::mem::size_of::<AttnRow>() == 16);
    assert!(std::mem::offset_of!(AttnRow, table) == 0 && std::mem::offset_of!(AttnRow, pos) == 4);
    assert!(std::mem::size_of::<AttnItem>() == 48);
    assert!(std::mem::offset_of!(AttnItem, ranges_off) == 16);
    assert!(std::mem::offset_of!(AttnItem, n_ranges) == 20);
    assert!(std::mem::offset_of!(AttnItem, total) == 24);
};

/// The most blocks of a sequence the selection handles (8 388 608 cells of 4), a limit both
/// backends share (`crates/gpu/tests/q4_twins.rs` holds them equal). Until 2026-12-13 CUDA's
/// selection counted the digits of the scores of four threads in 16 bits, which set it; nothing
/// of either kernel grows with the length now. Until 2026-12-07 it was 65 536 blocks (262 144
/// cells), which nothing checked, and a longer sequence wrote past the kernel's shared memory
/// (#236).
pub const SELECT_MAX_BLOCKS: u32 = 1 << 21;
/// The most blocks a row takes ([`IndexerShape::top_k`] / [`IndexerShape::block`]): the picks of a
/// row are a list in the selection's shared memory.
pub const SELECT_MAX_PICKS: u32 = 4096;
/// The rows of a thread block of the block scores (`Q4_SCORE_ROWS`, `Q4_WIDE_MAX_ROWS`).
const SCORE_ROWS: u32 = 4;
/// The rows of a thread block of the block scores on the tensor cores, and the keys it takes at a time
/// (`Q4_TILE_ROWS`, `Q4_TILE_KEYS`).
const SCORE_TILE_ROWS: u32 = 32;
const SCORE_TILE_KEYS: u32 = 32;
/// The shared memory of such a block (`Q4_TILE_SMEM`): its rows' queries, two times its keys, and
/// five words a row.
const SCORE_TILE_SHARED: u32 = 49_792;
/// The shared memory the wider block scores stage the queries of their rows in, at most.
const SCORE_WIDE_SHARED: u32 = 32 << 10;
/// The block scores of a launch (rows times blocks) past which the wider ones are scored for
/// several rows at a time.
const WIDE_GROUP_FROM: u64 = 1 << 17;
/// The threads of a block of the selection for a few rows, one block per row (`Q4_SEL_THREADS`).
const SELECT_THREADS: u32 = 1024;
/// The same for many rows (`Q4_SEL_MANY_THREADS`), or for rows short enough that its threads
/// hold their scores in registers.
const SELECT_MANY_THREADS: u32 = 256;
/// The scores a thread of the selection holds in registers at most (`Q4_SEL_REG_PER`).
const SELECT_REG_PER: u32 = 32;
/// The blocks of a chunk of a long row at most (`Q4_SEL_CHUNK`): what a block of
/// [`SELECT_MANY_THREADS`] holds in registers (#300).
const SELECT_CHUNK: u32 = SELECT_MANY_THREADS * SELECT_REG_PER;
/// The most blocks a row takes for which long rows are picked by chunks (`Q4_SEL_CHUNK_PICKS`): a
/// chunk's candidates, twice that many words with their numbers, are written over the start of
/// its scores.
const SELECT_CHUNK_PICKS: u32 = 2048;
/// The widest key of the indexer ([`IndexerShape::key_dim`]): a head is staged in shared memory
/// by the window.
pub const INDEXER_MAX_KEY_DIM: u32 = 256;
/// The most values of a row's indexer queries ([`IndexerShape::n_head`] times
/// [`IndexerShape::key_dim`]): the scores of a shape past 4 heads of 128 stage them in shared
/// memory (32 KiB). transformers' default for a dense Qwen4 is 16 heads of 256, the 35B's 4 of 128.
pub const INDEXER_MAX_QUERY_VALUES: u32 = 8192;
/// The most pieces a list is cut into by [`Q4Kernels::hand_over`].
pub const HAND_OVER_MAX_PIECES: u32 = 64;

/// [`check_align`] for each of `ptrs`.
fn check_all_aligned(what: &'static str, ptrs: &[DevicePtr], align: u64) -> Result<()> {
    ptrs.iter().try_for_each(|p| check_align(what, *p, align))
}

/// How the pooled keys of the indexer are stored in the key pool.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum KeyFormat {
    /// The definition: 4 bytes per value, 1536 bytes per cell over the 12
    /// attention layers of Flash-Next.
    F32,
    /// Half of that. A key is rounded once when its block completes (by up
    /// to 4e-4 of its largest value), which can swap blocks whose scores are
    /// that close: on random keys 5 of 28 714 selected cells differed from
    /// the selection with f32 keys.
    F16,
}

impl KeyFormat {
    /// Bytes per value.
    pub const fn bytes(self) -> u64 {
        match self {
            KeyFormat::F32 => 4,
            KeyFormat::F16 => 2,
        }
    }
}

/// The norm of an indexer's query heads and of its keys ([`Q4Kernels::indexer_window`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum IndexNorm {
    /// `x / rms(x) * w`, the epsilon under the root.
    Rms(f32),
    /// `(x - mean) / sqrt(variance + eps) * w + b`: the biases lie directly behind the weights.
    Layer(f32),
}

impl IndexNorm {
    pub const fn eps(self) -> f32 {
        match self {
            IndexNorm::Rms(eps) | IndexNorm::Layer(eps) => eps,
        }
    }

    /// The f32 values its tensor has for `n` values of `x`.
    pub const fn values(self, n: usize) -> usize {
        match self {
            IndexNorm::Rms(_) => n,
            IndexNorm::Layer(_) => 2 * n,
        }
    }

    /// Its bit in the configuration word of the window.
    const fn config(self) -> u64 {
        match self {
            IndexNorm::Rms(_) => 0,
            IndexNorm::Layer(_) => 1 << 52,
        }
    }
}

/// How a row past the dense limit picks its cells (difference 1 of the
/// architecture document).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum SelectionRule {
    /// The tail, then cells of the best blocks until `top_k + block - 1`
    /// cells are selected; the last block taken may give only its first cells.
    CellBudget = 0,
    /// The best `top_k / block` whole blocks and the tail.
    WholeBlocks = 1,
}

/// The shapes of the indexer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IndexerShape {
    /// Indexer query heads (4).
    pub n_head: u32,
    /// The width of a query head and of a key (128).
    pub key_dim: u32,
    /// Cells per block (4).
    pub block: u32,
    /// The selection budget in cells (2048).
    pub top_k: u32,
    /// The rotated values of a head (64).
    pub rope_dim: u32,
}

impl IndexerShape {
    /// The largest number of cells a row attends to without selection.
    pub const fn dense_limit(&self) -> u32 {
        self.top_k + self.block - 1
    }

    /// Blocks per table entry of 128 cells.
    pub const fn blocks_per_entry(&self) -> u32 {
        ENTRY_CELLS / self.block
    }

    /// Bytes of a slot of the key pool: the pooled keys of one table entry.
    pub const fn key_slot_bytes(&self, format: KeyFormat) -> u64 {
        self.blocks_per_entry() as u64 * self.key_dim as u64 * format.bytes()
    }

    /// The f32 values of the carried state of one sequence slot and layer:
    /// the raw keys of the cells of the unfinished block (`block - 1` of
    /// them at most), then the rotation of its first cell. None with blocks of one cell, which
    /// are never unfinished: [`Q4Kernels::indexer_commit`] does nothing then.
    pub const fn carry_len(&self) -> u64 {
        if self.block == 1 {
            return 0;
        }
        (self.block as u64 - 1) * self.key_dim as u64 + self.rope_dim as u64
    }

    /// The most ranges the two lists of a row have together when the row's
    /// table changes between converted and exact entries `kind_changes`
    /// times: the capacity [`Q4Kernels::select`] needs per row.
    pub const fn max_ranges(&self, kind_changes: u32) -> u32 {
        self.top_k / self.block + 2 + kind_changes
    }

    /// The most blocks a row past the dense limit takes, one that gives only part of its cells
    /// among them.
    const fn most_picks(&self) -> u32 {
        self.dense_limit().div_ceil(self.block)
    }

    fn config(&self, format: KeyFormat) -> u64 {
        u64::from(self.key_dim)
            | u64::from(self.n_head) << 16
            | u64::from(self.block) << 24
            | u64::from(self.rope_dim) << 32
            | (format as u64) << 48
    }

    fn check(&self) -> Result<()> {
        let bad = |detail: String| Err(invalid("indexer shape", detail));
        if self.key_dim == 0
            || !self.key_dim.is_multiple_of(32)
            || self.key_dim > INDEXER_MAX_KEY_DIM
        {
            return bad(format!(
                "key width {} (a multiple of 32, at most {INDEXER_MAX_KEY_DIM})",
                self.key_dim
            ));
        }
        // The configuration word holds the heads in 8 bits.
        if self.n_head == 0
            || self.n_head > 255
            || self.n_head * self.key_dim > INDEXER_MAX_QUERY_VALUES
        {
            return bad(format!(
                "{} query heads of {} (at most {INDEXER_MAX_QUERY_VALUES} values together)",
                self.n_head, self.key_dim
            ));
        }
        if !matches!(self.block, 1 | 2 | 4) {
            return bad(format!("blocks of {} cells (1, 2 or 4)", self.block));
        }
        if self.top_k == 0
            || !self.top_k.is_multiple_of(self.block)
            || self.top_k / self.block > SELECT_MAX_PICKS
        {
            return bad(format!(
                "a budget of {} cells in blocks of {} (at most {SELECT_MAX_PICKS} blocks)",
                self.top_k, self.block
            ));
        }
        if !self.rope_dim.is_multiple_of(2) || self.rope_dim > self.key_dim {
            return bad(format!("{} rotated values of {}", self.rope_dim, self.key_dim));
        }
        Ok(())
    }
}

/// What the attention plan reserved for a row whose lists are made on the
/// device, as [`Q4Kernels::hand_over`] reads it (32 bytes).
///
/// The row's lists occupy `3 * cap` words of the plan's `ranges` from
/// `ranges_off` on. The items of a list are contiguous in the plan's item
/// array, `kv_heads` items per piece, piece-major; the item of piece `i` and
/// KV head `h` is `item + i * kv_heads + h`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ListHandOver {
    /// Index in the plan's `ranges` (in `u32`) of the row's lists.
    pub ranges_off: u32,
    /// The first item of the converted list.
    pub item_conv: u32,
    /// Pieces reserved for the converted list (0 when the sequence has no
    /// converted entry).
    pub pieces_conv: u32,
    /// The first item of the exact list.
    pub item_exact: u32,
    /// Pieces reserved for the exact list.
    pub pieces_exact: u32,
    /// Items per piece: the KV heads in the pools.
    pub kv_heads: u32,
}

impl ListHandOver {
    /// Bytes of one record on the device.
    pub const BYTES: usize = 32;

    /// The records as the bytes to upload.
    pub fn to_bytes(hands: &[ListHandOver]) -> Vec<u8> {
        hands
            .iter()
            .flat_map(|h| {
                [
                    h.ranges_off,
                    h.item_conv,
                    h.pieces_conv,
                    h.item_exact,
                    h.pieces_exact,
                    h.kv_heads,
                    0,
                    0,
                ]
            })
            .flat_map(u32::to_le_bytes)
            .collect()
    }
}

/// The shapes of the hashed n-gram block.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NgramShape {
    /// Residual streams.
    pub n_stream: u32,
    /// The width of a stream.
    pub n_embd: u32,
    /// Table rows per position: the hash heads (16).
    pub heads: u32,
    /// Values of a table row (160).
    pub row_dim: u32,
    /// The type of the table's rows as the file stores them (IQ4_NL in the real file): any
    /// type of a table ([`GgmlType::is_table`]) whose blocks divide `row_dim`.
    pub ty: GgmlType,
    /// What the decoded values are multiplied by (1 for most tables).
    pub factor: f32,
    /// Taps of the convolution (4).
    pub conv_kernel: u32,
    /// Its dilation: the n-gram size (3).
    pub dilation: u32,
}

impl NgramShape {
    /// The width of the residual.
    pub const fn wide(&self) -> u32 {
        self.n_stream * self.n_embd
    }

    /// The cells of history the convolution reads.
    pub const fn back(&self) -> u32 {
        (self.conv_kernel - 1) * self.dilation
    }

    /// The f32 values of the history of one sequence slot.
    pub const fn history_len(&self) -> u64 {
        self.back() as u64 * self.wide() as u64
    }

    /// Bytes of one table row as the file stores it.
    pub const fn table_row_bytes(&self) -> u64 {
        let (values, bytes) = self.ty.block();
        (self.row_dim / values) as u64 * bytes as u64
    }

    /// Bytes the host supplies per row of a step: the table rows of all heads.
    pub const fn fetched_row_bytes(&self) -> u64 {
        self.heads as u64 * self.table_row_bytes()
    }

    fn check(&self) -> Result<()> {
        let bad = |detail: String| Err(invalid("n-gram shape", detail));
        if self.n_stream == 0 || self.n_embd == 0 {
            return bad(format!("{} streams of {}", self.n_stream, self.n_embd));
        }
        if !self.ty.is_table()
            || self.row_dim == 0
            || !self.row_dim.is_multiple_of(self.ty.block_values())
            || self.heads * self.row_dim != self.n_embd
        {
            return bad(format!(
                "{} rows of {} values of {} for a width of {}",
                self.heads, self.row_dim, self.ty, self.n_embd
            ));
        }
        if self.conv_kernel < 2 || self.conv_kernel > 8 || self.dilation == 0 || self.back() > 32 {
            return bad(format!(
                "{} taps with dilation {} (2 to 8 taps, a history of at most 32 cells)",
                self.conv_kernel, self.dilation
            ));
        }
        Ok(())
    }
}

/// The `qwen4exp` kernels on one device.
#[derive(Clone, Debug)]
pub struct Q4Kernels {
    device: Device,
    stream: Function,
    squash: Function,
    gate_scale: Function,
    mix_quant: Function,
    indexer_window: Function,
    indexer_commit: Function,
    block_scores: Function,
    block_scores_row: Function,
    block_scores_wide: Function,
    /// The three above for rows with a weight for each head.
    block_scores_weighted: Function,
    block_scores_row_weighted: Function,
    block_scores_wide_weighted: Function,
    /// The block scores of a prompt's rows on the tensor cores, plain and with weights
    /// (`kernels/q4_scores.cuh`); none where they are not built.
    tile_scores: Option<[Function; 2]>,
    select: Function,
    select_many: Function,
    select_chunks: Function,
    select_round: Function,
    select_merge: Function,
    hand_over: Function,
    ngram_decode: Function,
    ngram_gate: Function,
    ngram_window: Function,
    ngram_commit: Function,
    /// The two launches of the fused read per type of the matrix they read (the float
    /// types share one pair, which takes the type as an argument), with the most threads
    /// a block of each can have on this device.
    reads: Vec<Read>,
    /// The pair that decodes every type by its id at run time, and `inject` of any type,
    /// with the same.
    read_any: Read,
    /// The read on the tensor cores ([`Q4Kernels::can_read_in_tiles`]), for one row and for
    /// several; none on AMD's cards.
    tiles: Option<[Function; 2]>,
    /// What those can have on a multiprocessor, by whether for one row, threads and blocks.
    tile_rooms: Arc<Mutex<Vec<(TileRoomKey, Room)>>>,
    /// What the read kernels can have on a multiprocessor, found once per kernel and block
    /// size: (the launch, rows == 1, the kernel's type and whether it decodes by the type at run
    /// time, threads, blocks wanted).
    rooms: Arc<Mutex<Vec<(RoomKey, Room)>>>,
    /// What [`Q4Kernels::measure_read`] chose per shape of mixers, shared by the clones.
    read_choices: Arc<Mutex<Vec<(MixerReadShape, ReadChoice)>>>,
    /// The write of a read's first launch alone.
    read_write: Function,
    /// What goes around the products of a prompt's read ([`Q4Kernels::wide_read`]), its first
    /// kernel per type of `inject`.
    wide_reads: Vec<(GgmlType, Function)>,
    wide_squash: Function,
    wide_mix: Function,
    /// The same with the streams' values held in registers ([`Q4Kernels::holds_streams`]), per
    /// type of `inject`, and the product of `up` with the gated mean
    /// ([`Q4Kernels::wide_up_mix`]), per type of `up`; none on AMD's cards.
    prompt_reads: Vec<(GgmlType, Function)>,
    prompt_squash: Option<Function>,
    up_mixes: Vec<(GgmlType, [Function; 2])>,
    swap: Function,
    route_split: Function,
    route_recv: Function,
    relay: Function,
}

fn check_streams(what: &'static str, hc: u32, n: u32) -> Result<()> {
    if hc == 0 || n == 0 || !n.is_multiple_of(4) {
        return Err(invalid(what, format!("{hc} streams of {n} values (a multiple of 4)")));
    }
    Ok(())
}

impl Q4Kernels {
    /// Loads the kernels on `device`.
    pub fn load(device: &Device) -> Result<Self> {
        let module = Module::built(device, &IMAGE)?;
        let both = Module::built(device, &READ_ONE_IMAGE)?;
        let wide = Module::built(device, &WIDE_IMAGE)?;
        let (prompt_reads, prompt_squash, up_mixes) = Self::load_prompt(device)?;
        Ok(Self {
            device: device.clone(),
            stream: module.function("ares_q4_stream")?,
            squash: module.function("ares_q4_squash")?,
            gate_scale: module.function("ares_q4_gate_scale")?,
            mix_quant: module.function("ares_q4_mix_quant")?,
            indexer_window: module.function("ares_q4_indexer_window")?,
            indexer_commit: module.function("ares_q4_indexer_commit")?,
            block_scores: module.function("ares_q4_block_scores")?,
            block_scores_row: module.function("ares_q4_block_scores_row")?,
            block_scores_wide: module.function("ares_q4_block_scores_wide")?,
            block_scores_weighted: module.function("ares_q4_block_scores_weighted")?,
            block_scores_row_weighted: module.function("ares_q4_block_scores_row_weighted")?,
            block_scores_wide_weighted: module.function("ares_q4_block_scores_wide_weighted")?,
            tile_scores: Self::load_tile_scores(&module)?,
            select: module.function("ares_q4_select")?,
            select_many: module.function("ares_q4_select_many")?,
            select_chunks: module.function("ares_q4_select_chunks")?,
            select_round: module.function("ares_q4_select_round")?,
            select_merge: module.function("ares_q4_select_merge")?,
            hand_over: module.function("ares_q4_hand_over")?,
            ngram_decode: module.function("ares_q4_ngram_decode")?,
            ngram_gate: module.function("ares_q4_ngram_gate")?,
            ngram_window: module.function("ares_q4_ngram_window")?,
            ngram_commit: module.function("ares_q4_ngram_commit")?,
            reads: Self::load_reads(&module, &Module::built(device, &READS_IMAGE)?, &both, device)?,
            read_any: Read::load(&module, &both, "_any", device)?,
            tiles: Self::load_tiles(device)?,
            tile_rooms: Arc::default(),
            rooms: Arc::default(),
            read_choices: Arc::default(),
            read_write: module.function("ares_q4_read_write")?,
            wide_reads: ALL_TYPES
                .into_iter()
                .filter(|ty| ty.is_weight())
                .map(|ty| {
                    let name = format!("ares_q4_wide_read{}", read_suffix(ty));
                    Ok((ty, wide.function(&name)?))
                })
                .collect::<Result<_>>()?,
            wide_squash: wide.function("ares_q4_wide_squash")?,
            wide_mix: wide.function("ares_q4_wide_mix")?,
            prompt_reads,
            prompt_squash,
            up_mixes,
            swap: module.function("ares_q4_swap")?,
            route_split: module.function("ares_q4_route_split")?,
            route_recv: module.function("ares_q4_route_recv")?,
            relay: module.function("ares_q4_relay")?,
        })
    }

    /// The block scores on the tensor cores, plain and weighted, where the module has them.
    fn load_tile_scores(module: &Module) -> Result<Option<[Function; 2]>> {
        let load = |name| {
            let function = module.function(name)?;
            function.allow_dynamic_shared(SCORE_TILE_SHARED)?;
            Ok(function)
        };
        match load("ares_q4_tile_scores") {
            Ok(plain) => Ok(Some([plain, load("ares_q4_tile_scores_weighted")?])),
            Err(Error::NoSuchKernel(_)) => Ok(None),
            Err(error) => Err(error),
        }
    }

    /// The device the kernels are loaded on.
    pub fn device(&self) -> &Device {
        &self.device
    }

    /// The pairs of the fused read for every weight type: those of the float types and the
    /// one that decodes by the type at run time from `module`, those of the types whose read
    /// has its decoder inlined (`TypeInfo::inlined_read`) from `typed`, by the names
    /// `kernels/q4_reads.cu` gives them.
    fn load_reads(
        module: &Module,
        typed: &Module,
        both: &Module,
        device: &Device,
    ) -> Result<Vec<Read>> {
        let float = Read::load(module, both, "", device)?;
        let any = Read::load(module, both, "_any", device)?;
        ALL_TYPES
            .into_iter()
            .filter(|ty| ty.is_weight())
            .map(|ty| {
                let suffix = read_suffix(ty);
                let read = match suffix.as_str() {
                    "" => float.clone(),
                    "_any" => any.clone(),
                    _ => Read::load(typed, both, &suffix, device)?,
                };
                Ok(Read { ty, ..read })
            })
            .collect()
    }

    /// The kernels of `kernels/q4_prompt.cu`: the first part of a prompt's read by the type of
    /// `inject`, the squash, and the product of `up` with the mean by the type of `up`, in the
    /// two shapes of [`UP_MIX_ROWS`]. None on AMD's cards, and none of the last for a type whose
    /// tiles do not fit the shared memory of a block.
    #[allow(clippy::type_complexity)]
    fn load_prompt(
        device: &Device,
    ) -> Result<(Vec<(GgmlType, Function)>, Option<Function>, Vec<(GgmlType, [Function; 2])>)> {
        if device.info().gfx.is_some() {
            return Ok((Vec::new(), None, Vec::new()));
        }
        let module = Module::built(device, &PROMPT_IMAGE)?;
        let weights = || ALL_TYPES.into_iter().filter(|ty| ty.is_weight());
        let reads = weights()
            .map(|ty| {
                Ok((ty, module.function(&format!("ares_q4_prompt_read{}", read_suffix(ty)))?))
            })
            .collect::<Result<_>>()?;
        let limit = device.info().max_shared_per_block_optin;
        let mut mixes = Vec::new();
        for ty in weights().filter(|ty| types::info(*ty).is_some_and(|t| !t.factor)) {
            if UP_MIX_ROWS.into_iter().all(|rows| up_mix_shared_bytes(ty, rows) <= limit) {
                let shape = |name: &str, rows: u32| -> Result<Function> {
                    let function = module.function(&format!("ares_q4_up_mix{name}_{ty}"))?;
                    function.allow_dynamic_shared(up_mix_shared_bytes(ty, rows))?;
                    Ok(function)
                };
                mixes.push((ty, [shape("_few", UP_MIX_ROWS[0])?, shape("", UP_MIX_ROWS[1])?]));
            }
        }
        Ok((reads, Some(module.function("ares_q4_prompt_squash")?), mixes))
    }

    /// The read on the tensor cores of matrices of [`TILES_TYPE`], for one row and for several;
    /// none on AMD's cards.
    fn load_tiles(device: &Device) -> Result<Option<[Function; 2]>> {
        if device.info().gfx.is_some() {
            return Ok(None);
        }
        let module = Module::built(device, &READ_TILES_IMAGE)?;
        let suffix = read_suffix(TILES_TYPE);
        let function = |name: &str| -> Result<Function> {
            let f = module.function(&format!("{name}{suffix}"))?;
            let limit = device.info().max_shared_per_block_optin;
            f.allow_dynamic_shared(limit.saturating_sub(f.resources()?.1))?;
            Ok(f)
        };
        Ok(Some([function("ares_q4_read_tiles")?, function("ares_q4_read_rows_tiles")?]))
    }

    /// [`Room::of`] for a read kernel, remembered.
    fn room(
        &self,
        launch: Launch,
        rows: u32,
        read: &Read,
        threads: u32,
        blocks: Option<u32>,
    ) -> Result<Room> {
        let any = std::ptr::eq(read, &self.read_any);
        let key = (launch, rows == 1, read.ty.id(), any, threads, blocks);
        let mut rooms = self.rooms.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((_, room)) = rooms.iter().find(|(k, _)| *k == key) {
            return Ok(*room);
        }
        let room = Room::of(read.function(launch, rows), &self.device, threads, blocks)?;
        rooms.push((key, room));
        Ok(room)
    }

    /// The pair of the fused read for a matrix of `ty`.
    fn reads_of(&self, ty: GgmlType) -> Result<&Read> {
        self.reads.iter().find(|r| r.ty == ty).ok_or_else(|| {
            invalid("read", format!("a mixer matrix of {ty}, which holds no weights"))
        })
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn launch_stream(
        &self,
        stream: &Stream,
        r: DevicePtr,
        write: Option<(DevicePtr, DevicePtr)>,
        norm: Option<(DevicePtr, DevicePtr)>,
        rows: u32,
        hc: u32,
        n: u32,
        eps: f32,
    ) -> Result<()> {
        check_streams("stream mixer", hc, n)?;
        let (block_out, inj) = write.unwrap_or((DevicePtr::NULL, DevicePtr::NULL));
        let (weight, xn) = norm.unwrap_or((DevicePtr::NULL, DevicePtr::NULL));
        check_all_aligned("stream mixer", &[r, block_out, weight, xn], 16)?;
        let blocks = rows
            .checked_mul(hc)
            .ok_or_else(|| invalid("stream mixer", format!("{rows} rows of {hc} streams")))?;
        if blocks == 0 {
            return Ok(());
        }
        let args = Args::new()
            .ptr(r)
            .ptr(block_out)
            .ptr(inj)
            .ptr(weight)
            .ptr(xn)
            .u32(rows)
            .u32(hc)
            .u32(n)
            .f32(eps);
        // SAFETY: the argument list matches ares_q4_stream; the ranges are the caller's guarantee.
        unsafe { self.stream.launch(stream, [blocks, 1, 1], [256, 1, 1], 0, args) }
    }

    /// The norm of a read: `xn[row][c] = rms(r[row][c]) * norm[c]` for the
    /// `hc` streams of `n` values of every row, the RMS over the stream's own
    /// values. `norm` has a weight per value and stream (`hc * n`).
    ///
    /// # Safety
    ///
    /// On the stream's device and alive until the launch has run: `r` and
    /// `xn` must address `rows * hc * n` f32 values, `norm` `hc * n`, all
    /// 16-byte aligned; `xn` must not overlap the others.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn stream_norm(
        &self,
        stream: &Stream,
        r: DevicePtr,
        norm: DevicePtr,
        xn: DevicePtr,
        rows: u32,
        hc: u32,
        n: u32,
        eps: f32,
    ) -> Result<()> {
        // SAFETY: the caller's guarantee.
        unsafe { self.launch_stream(stream, r, None, Some((norm, xn)), rows, hc, n, eps) }
    }

    /// The write of a block's output back to the streams:
    /// `r[row][c] += block_out[row] * 2 * sigmoid(inj[row][c] / hc)`.
    ///
    /// # Safety
    ///
    /// As [`Q4Kernels::stream_norm`] for `r`; `block_out` must address
    /// `rows * n` f32 values (16-byte aligned) and `inj` `rows * hc`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn stream_write(
        &self,
        stream: &Stream,
        r: DevicePtr,
        block_out: DevicePtr,
        inj: DevicePtr,
        rows: u32,
        hc: u32,
        n: u32,
    ) -> Result<()> {
        // SAFETY: the caller's guarantee.
        unsafe { self.launch_stream(stream, r, Some((block_out, inj)), None, rows, hc, n, 0.0) }
    }

    /// [`Q4Kernels::stream_write`] and the [`Q4Kernels::stream_norm`] of the
    /// read that follows it, in one pass over the residual.
    ///
    /// # Safety
    ///
    /// As the two.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn stream_write_norm(
        &self,
        stream: &Stream,
        r: DevicePtr,
        block_out: DevicePtr,
        inj: DevicePtr,
        norm: DevicePtr,
        xn: DevicePtr,
        rows: u32,
        hc: u32,
        n: u32,
        eps: f32,
    ) -> Result<()> {
        // SAFETY: the caller's guarantee.
        unsafe {
            self.launch_stream(
                stream,
                r,
                Some((block_out, inj)),
                Some((norm, xn)),
                rows,
                hc,
                n,
                eps,
            )
        }
    }

    /// Whether [`Q4Kernels::wide_read`] and [`Q4Kernels::wide_squash`] run a mixer of these
    /// sizes; otherwise a prompt's read takes the separate kernels.
    pub fn reads_wide(hc: u32, n: u32, rank: u32) -> bool {
        (1..=READ_MAX_STREAMS).contains(&hc)
            && n > 0
            && n.is_multiple_of(32)
            && (1..=READ_MAX_RANK).contains(&rank)
            && rank.is_multiple_of(32)
    }

    /// What a read of any number of rows does before its product of `down`, in one pass over the
    /// residual: [`Q4Kernels::stream_write_norm`] (without `write` [`Q4Kernels::stream_norm`]),
    /// the normed streams at `x16` as `rows` rows of `hc * n` f16 activations (the form of
    /// `Kernels::prepare_prefill_activations`, byte for byte) and at `xn` as f32 where that is
    /// given, and with `inject` (the matrix and where its product goes) `inject @ xn`, `rows * hc`
    /// f32.
    ///
    /// # Safety
    ///
    /// The contract of [`Q4Kernels::stream_write_norm`]; `x16` must address the bytes of the f16
    /// form, 16-byte aligned; the matrix `hc` rows of `hc * n` values of its type.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn wide_read(
        &self,
        stream: &Stream,
        r: DevicePtr,
        write: Option<(DevicePtr, DevicePtr)>,
        (norm, xn, x16): (DevicePtr, Option<DevicePtr>, DevicePtr),
        inject: Option<(MixerMatrix, DevicePtr)>,
        rows: u32,
        (hc, n): (u32, u32),
        eps: f32,
    ) -> Result<()> {
        if !Self::reads_wide(hc, n, 32) {
            return Err(invalid("wide read", format!("{hc} streams of {n} values")));
        }
        if rows == 0 {
            return Ok(());
        }
        let null = DevicePtr::NULL;
        let xn = xn.unwrap_or(null);
        let (block_out, inj) = write.unwrap_or((null, null));
        let ty = inject.map_or(GgmlType::F32, |(m, _)| m.ty);
        let code = matrix_code(ty, hc * n)?;
        let (matrix, inj_out) = inject.map_or((null, null), |(m, out)| (m.ptr, out));
        check_all_aligned("wide read", &[r, block_out, norm, xn, x16, matrix], 16)?;
        let held = xn == null && Self::holds_streams(hc, n) && !self.prompt_reads.is_empty();
        let functions = if held { &self.prompt_reads } else { &self.wide_reads };
        let function = &functions
            .iter()
            .find(|(of, _)| *of == ty)
            .ok_or_else(|| invalid("wide read", format!("a matrix of {ty}")))?
            .1;
        let args = Args::new().ptr(r).ptr(block_out).ptr(inj).ptr(norm);
        let args = if held { args } else { args.ptr(xn) };
        let args = args
            .ptr(x16)
            .ptr(matrix)
            .ptr(inj_out)
            .u32(code)
            .u32(block_code(ty))
            .u32(rows)
            .u32(hc)
            .u32(n)
            .f32(eps);
        let threads = if held { (n / 4).next_multiple_of(32) } else { WIDE_READ_THREADS };
        // SAFETY: the argument list matches the ares_q4_wide_read and ares_q4_prompt_read kernels
        // (one per type of `inject`; the second take no `xn`); the ranges are the caller's guarantee.
        unsafe { function.launch(stream, [rows, 1, 1], [threads, 1, 1], 0, args) }
    }

    /// Whether the read of a prompt's rows holds the values of `hc` streams of `n` in registers
    /// (`ares_q4_prompt_read` in `kernels/q4_prompt.cuh`).
    fn holds_streams(hc: u32, n: u32) -> bool {
        hc <= UP_MIX_STREAMS && n <= PROMPT_READ_MAX_N
    }

    /// Whether [`Q4Kernels::wide_up_mix`] runs the product of `up` of a mixer of these sizes with
    /// a matrix of type `ty`. The device decides by whether it is an AMD card and by its shared
    /// memory for a block, never by the rows; steps of at most 8 rows take the fused read.
    pub fn mixes_in_up(&self, ty: GgmlType, (hc, n, rank): (u32, u32, u32)) -> bool {
        Self::reads_wide(hc, n, rank)
            && hc <= UP_MIX_STREAMS
            && rank.is_multiple_of(ty.block_values().max(up_mix_step(ty)))
            && self.up_mixes.iter().any(|(of, _)| *of == ty)
    }

    /// The product of `up` and [`Q4Kernels::wide_mix`] of a read of any number of rows in one
    /// launch, with no gate in memory: the mixed input at `act` (the layout of
    /// [`Q4Kernels::mix_quant`]) from the low-rank values at `lo16` as
    /// [`Q4Kernels::wide_squash`] left them and the normed streams at `x16` as
    /// [`Q4Kernels::wide_read`] did.
    ///
    /// # Safety
    ///
    /// On the stream's device and alive until the launch has run: `lo16` and `x16` the f16 form of
    /// `rows` rows of `rank` and of `hc * n` values, `up` `hc * n` rows of `rank` values of its
    /// type, none of them above the f16 range, `act` the bytes of [`Q4Kernels::mix_quant`].
    pub unsafe fn wide_up_mix(
        &self,
        stream: &Stream,
        (lo16, x16): (DevicePtr, DevicePtr),
        up: MixerMatrix,
        act: DevicePtr,
        rows: u32,
        (hc, n, rank): (u32, u32, u32),
    ) -> Result<()> {
        if !self.mixes_in_up(up.ty, (hc, n, rank)) {
            return Err(invalid(
                "up with the mean",
                format!("{hc} streams of {n}, rank {rank}, in {}", up.ty),
            ));
        }
        if rows == 0 {
            return Ok(());
        }
        check_all_aligned("up with the mean", &[lo16, x16, act], 16)?;
        if let Some(info) = types::info(up.ty) {
            check_align("up with the mean", up.ptr, info.tile.align)?;
        }
        let of_type = self.up_mixes.iter().find(|(of, _)| *of == up.ty);
        let (_, shapes) = of_type.expect("mixes_in_up found it");
        // The two shapes give a row the same bits.
        let shape = usize::from(rows > UP_MIX_ROWS[0]);
        let (function, block_rows) = (&shapes[shape], UP_MIX_ROWS[shape]);
        let grid = [n / UP_MIX_VALUES, rows.div_ceil(block_rows), 1];
        let args =
            Args::new().ptr(lo16).ptr(up.ptr).ptr(x16).ptr(act).u32(rows).u32(hc).u32(n).u32(rank);
        let shared = up_mix_shared_bytes(up.ty, block_rows);
        // SAFETY: the argument list matches the ares_q4_up_mix kernels; the ranges are the
        // caller's guarantee.
        unsafe { function.launch(stream, grid, [2 * block_rows, 1, 1], shared, args) }
    }

    /// [`Q4Kernels::squash`] of a read of any number of rows, of the product of `down` as the
    /// tile kernels leave it in `pieces` parts (`Kernels::matmul_parts`): `lo` as `rows * rank`
    /// f32 values, and at `lo16` as `rows` rows of f16 activations for the product of `up`.
    ///
    /// # Safety
    ///
    /// On the stream's device and alive until the launch has run: `parts` `pieces * rows *
    /// rank` f32 values, `lo` `rows * rank`, `lo16` the bytes of the f16 form
    /// (`Kernels::prefill_activation_bytes`), all 16-byte aligned.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn wide_squash(
        &self,
        stream: &Stream,
        (parts, pieces): (DevicePtr, u32),
        lo: DevicePtr,
        lo16: DevicePtr,
        rows: u32,
        rank: u32,
        hc: u32,
    ) -> Result<()> {
        if !Self::reads_wide(hc, 32, rank) || pieces == 0 {
            return Err(invalid("wide squash", format!("{hc} streams, rank {rank}")));
        }
        if rows == 0 {
            return Ok(());
        }
        check_all_aligned("wide squash", &[parts, lo, lo16], 16)?;
        let args =
            Args::new().ptr(parts).ptr(lo).ptr(lo16).u32(pieces).u32(rows).u32(rank).f32(hc as f32);
        // The two kernels give the same bits.
        let (function, threads) = match &self.prompt_squash {
            Some(f) if pieces <= PROMPT_SQUASH_PIECES => (f, PROMPT_SQUASH_THREADS),
            _ => (&self.wide_squash, 256),
        };
        // SAFETY: the argument list matches ares_q4_wide_squash and ares_q4_prompt_squash; the
        // ranges are the caller's.
        unsafe { function.launch(stream, [rows, 1, 1], [threads, 1, 1], 0, args) }
    }

    /// [`Q4Kernels::mix_quant`] of the normed streams as [`Q4Kernels::wide_read`] left them at `x16`.
    ///
    /// # Safety
    ///
    /// The contract of [`Q4Kernels::mix_quant`], with the f16 rows in the place of `xn`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn wide_mix(
        &self,
        stream: &Stream,
        x16: DevicePtr,
        gate: DevicePtr,
        act: DevicePtr,
        rows: u32,
        hc: u32,
        n: u32,
    ) -> Result<()> {
        // SAFETY: the caller's; the two kernels take the same arguments.
        unsafe { self.launch_mix(&self.wide_mix, stream, x16, gate, act, rows, hc, n) }
    }

    /// The low-rank activation of a read: `lo = silu(down / hc)` over
    /// `n_values` values (rows times the mixer's rank).
    ///
    /// # Safety
    ///
    /// `down` and `lo` must address `n_values` f32 values on the stream's
    /// device, alive until the launch has run. In place is allowed.
    pub unsafe fn squash(
        &self,
        stream: &Stream,
        down: DevicePtr,
        lo: DevicePtr,
        n_values: u32,
        hc: u32,
    ) -> Result<()> {
        if hc == 0 {
            return Err(invalid("squash", "no streams".into()));
        }
        if n_values == 0 {
            return Ok(());
        }
        let args = Args::new().ptr(down).ptr(lo).u32(n_values).f32(hc as f32);
        // SAFETY: the argument list matches ares_q4_squash.
        unsafe { self.squash.launch(stream, [n_values.div_ceil(256), 1, 1], [256, 1, 1], 0, args) }
    }

    /// The scalar gate of the shared expert of the mixture of experts:
    /// `out[row] = y[row] * sigmoid(s[row])` for `rows` rows of `n` values,
    /// with one gate value per row.
    ///
    /// # Safety
    ///
    /// `y` and `out` must address `rows * n` f32 values and `s` `rows`, on
    /// the stream's device, alive until the launch has run. In place
    /// (`out == y`) is allowed.
    pub unsafe fn gate_scale(
        &self,
        stream: &Stream,
        y: DevicePtr,
        s: DevicePtr,
        out: DevicePtr,
        rows: u32,
        n: u32,
    ) -> Result<()> {
        let n_values = rows
            .checked_mul(n)
            .ok_or_else(|| invalid("gate", format!("{rows} rows of {n} values")))?;
        if n_values == 0 {
            return Ok(());
        }
        let args = Args::new().ptr(y).ptr(s).ptr(out).u32(rows).u32(n);
        // SAFETY: the argument list matches ares_q4_gate_scale.
        unsafe {
            self.gate_scale.launch(stream, [n_values.div_ceil(256), 1, 1], [256, 1, 1], 0, args)
        }
    }

    /// The gated mean of a read, `m[row] = (1 / hc) * sum_c xn[row][c] *
    /// sigmoid(gate[row][c])`, written as quantized activations over
    /// `rows * n` values (the layout of `Kernels::quantize_activations`,
    /// [`ares_quant::act::Layout`]; the f32 values are its last section). `n` is a multiple
    /// of 32.
    ///
    /// # Safety
    ///
    /// `xn` and `gate` must address `rows * hc * n` f32 values and `act` the
    /// bytes above, 16-byte aligned, on the stream's device.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn mix_quant(
        &self,
        stream: &Stream,
        xn: DevicePtr,
        gate: DevicePtr,
        act: DevicePtr,
        rows: u32,
        hc: u32,
        n: u32,
    ) -> Result<()> {
        // SAFETY: the caller's.
        unsafe { self.launch_mix(&self.mix_quant, stream, xn, gate, act, rows, hc, n) }
    }

    /// The launch of a gated mean by `function`, whose streams are at `xn` in its form.
    ///
    /// # Safety
    ///
    /// As [`Q4Kernels::mix_quant`].
    #[allow(clippy::too_many_arguments)]
    unsafe fn launch_mix(
        &self,
        function: &Function,
        stream: &Stream,
        xn: DevicePtr,
        gate: DevicePtr,
        act: DevicePtr,
        rows: u32,
        hc: u32,
        n: u32,
    ) -> Result<()> {
        if hc == 0 || n == 0 || !n.is_multiple_of(32) {
            return Err(invalid("mix", format!("{hc} streams of {n} values (a multiple of 32)")));
        }
        check_all_aligned("mix", &[xn, gate, act], 16)?;
        let chunks = u64::from(rows) * u64::from(n / 4);
        let blocks = u32::try_from(chunks.div_ceil(256))
            .map_err(|_| invalid("mix", format!("{rows} rows of {n} values")))?;
        if blocks == 0 {
            return Ok(());
        }
        let args = Args::new().ptr(xn).ptr(gate).ptr(act).u32(rows).u32(hc).u32(n);
        // SAFETY: the argument list matches ares_q4_mix_quant and ares_q4_wide_mix.
        unsafe { function.launch(stream, [blocks, 1, 1], [256, 1, 1], 0, args) }
    }

    /// The indexer of one attention layer for the rows of a step: the queries
    /// `u[row][e] = rope(rms(iq[row][e]) * q_norm)` and the pooled keys of the
    /// blocks the segments complete (the mean of a block's raw keys through
    /// the RMS norm with `k_norm` and the rotation of the block's first cell),
    /// written into the key pool, except those of a replay segment (flagged
    /// in the record: its blocks are cached). The carried state is read, not
    /// written.
    ///
    /// - `attn_rows`: the attention plan's rows ([`AttnRow`] per row of the step).
    /// - `iq` `[row][n_head][key_dim]` and `raw` `[row][key_dim]`: the two
    ///   projections. `u_out` like `iq`; in place is allowed.
    /// - `norm`: the norm of the queries and the keys, whose tensors are `q_norm` and `k_norm`.
    /// - `iq` may be `None`: the queries are finished, or no row reads its own; then `q_norm` and
    ///   `u_out` are not read or written.
    /// - `rope`: the table of `LayerKernels::rope_table` for `shape.rope_dim`.
    /// - `carry`: the carried state, `carry_stride` f32 per sequence slot
    ///   (at least [`IndexerShape::carry_len`]).
    /// - `key_table`: per table entry the slot in `key_pool`.
    ///
    /// # Safety
    ///
    /// Every pointer must address live memory of these sizes on the stream's
    /// device (f32 arrays 4-byte aligned, `carry` 8-byte aligned), and the
    /// key table must name a slot of `key_pool` for every entry the rows'
    /// blocks lie in.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn indexer_window(
        &self,
        stream: &Stream,
        step: DevicePtr,
        dims: StepDims,
        shape: IndexerShape,
        format: KeyFormat,
        norm: IndexNorm,
        attn_rows: DevicePtr,
        iq: Option<DevicePtr>,
        raw: DevicePtr,
        q_norm: DevicePtr,
        k_norm: DevicePtr,
        rope: DevicePtr,
        u_out: DevicePtr,
        carry: DevicePtr,
        carry_stride: u64,
        key_table: DevicePtr,
        key_pool: DevicePtr,
    ) -> Result<()> {
        shape.check()?;
        check_all_aligned("indexer", &[carry], 8)?;
        if carry_stride < shape.carry_len() || !carry_stride.is_multiple_of(2) {
            return Err(invalid(
                "indexer",
                format!(
                    "a carried state of {carry_stride} values, {} are needed",
                    shape.carry_len()
                ),
            ));
        }
        let max_new_blocks = dims.max_seg_rows.div_ceil(shape.block);
        let queries = if iq.is_some() { u64::from(dims.n_rows) } else { 0 };
        let items =
            queries * u64::from(shape.n_head) + u64::from(dims.n_segs) * u64::from(max_new_blocks);
        let blocks = u32::try_from(items.div_ceil(8))
            .map_err(|_| invalid("indexer", "too many rows".into()))?;
        if dims.n_rows == 0 || blocks == 0 {
            return Ok(());
        }
        let args = Args::new()
            .ptr(step)
            .ptr(attn_rows)
            .ptr(iq.unwrap_or(DevicePtr::NULL))
            .ptr(raw)
            .ptr(q_norm)
            .ptr(k_norm)
            .ptr(rope)
            .ptr(u_out)
            .ptr(carry)
            .u64(carry_stride)
            .ptr(key_table)
            .ptr(key_pool)
            .u64(shape.config(format) | norm.config())
            .f32(norm.eps())
            .u32(max_new_blocks.max(1));
        // SAFETY: the argument list matches ares_q4_indexer_window.
        unsafe { self.indexer_window.launch(stream, [blocks, 1, 1], [256, 1, 1], 0, args) }
    }

    /// The commit of the carried indexer state of one attention layer: the
    /// raw keys of the cells of the block that is unfinished after the
    /// accepted rows, and the rotation of its first cell. `which` selects the
    /// segments as in `LayerKernels::conv_commit`.
    ///
    /// # Safety
    ///
    /// `raw` and `rope` must still hold what the window of the step read;
    /// the rest as [`Q4Kernels::indexer_window`].
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn indexer_commit(
        &self,
        stream: &Stream,
        step: DevicePtr,
        dims: StepDims,
        shape: IndexerShape,
        which: CommitSet,
        attn_rows: DevicePtr,
        raw: DevicePtr,
        rope: DevicePtr,
        carry: DevicePtr,
        carry_stride: u64,
    ) -> Result<()> {
        shape.check()?;
        check_all_aligned("indexer", &[carry], 8)?;
        if dims.n_segs == 0 || shape.block == 1 {
            return Ok(());
        }
        let args = Args::new()
            .ptr(step)
            .ptr(attn_rows)
            .ptr(raw)
            .ptr(rope)
            .ptr(carry)
            .u64(carry_stride)
            .u64(shape.config(KeyFormat::F32))
            .u32(which as u32);
        // SAFETY: the argument list matches ares_q4_indexer_commit.
        unsafe { self.indexer_commit.launch(stream, [dims.n_segs, 1, 1], [128, 1, 1], 0, args) }
    }

    /// The scores of the blocks the rows `row0 .. row0 + n_rows` of the step
    /// see: `scores[i][j] = sum_e max(0, u[row0 + i][e] . P[j])` for the
    /// complete blocks `j` of the row's sequence, with the pooled keys read
    /// from the key pool in its format. A row within the dense limit scores
    /// nothing and its part of `scores` is not written. `max_blocks` is the
    /// distance between the rows in `scores` and at least the blocks of the
    /// longest row.
    ///
    /// `weights` (`[row][n_head]` f32, for the rows of the step like `u`) says how much each head
    /// of a row counts, with a sign: `sum_e w[row0 + i][e] * max(0, u[row0 + i][e] . P[j])`.
    /// `None`: every head counts 1.
    ///
    /// Consecutive rows of one sequence (a draft window's, a prompt's) are scored up to four
    /// at a time from one read of each key; the scores are those of one row at a time, bit for
    /// bit.
    ///
    /// A long step is scored in pieces of rows to bound the scratch:
    /// `n_rows * max_blocks * 4` bytes per launch.
    ///
    /// # Safety
    ///
    /// `attn_rows`, `u` (`[row][n_head][key_dim]` f32) and `weights` must cover the rows
    /// of the launch, `scores` `n_rows * max_blocks` f32, and the key table
    /// and pool every block the rows see, on the stream's device.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn block_scores(
        &self,
        stream: &Stream,
        shape: IndexerShape,
        format: KeyFormat,
        attn_rows: DevicePtr,
        u: DevicePtr,
        weights: Option<DevicePtr>,
        key_table: DevicePtr,
        key_pool: DevicePtr,
        scores: DevicePtr,
        row0: u32,
        n_rows: u32,
        max_blocks: u32,
    ) -> Result<()> {
        shape.check()?;
        if n_rows == 0 || max_blocks == 0 {
            return Ok(());
        }
        // The rows of a thread block: up to four whose queries are in registers, or as many
        // as fit in 32 KiB of shared memory for the wider shapes (one at the widest). Staged
        // queries hold fewer thread blocks on a multiprocessor (two rows of 16 heads of 256
        // take 32 KiB, half as many), which pays only for long steps: up to WIDE_GROUP_FROM
        // block scores in all (four rows at 131 072 cells) one row a thread block is faster on
        // the RTX 4070 and 3060, up to twice at 4096 cells and 7% at 65 536; past it the group
        // is 1 to 4% faster.
        let wide = shape.n_head > 4 || shape.key_dim > 128;
        let staged = shape.n_head * shape.key_dim * 4;
        let long = u64::from(n_rows) * u64::from(max_blocks) > WIDE_GROUP_FROM;
        let group = match (wide, n_rows) {
            (true, _) if long => (SCORE_WIDE_SHARED / staged).clamp(1, SCORE_ROWS).min(n_rows),
            (true, _) | (false, 1) => 1,
            (false, _) => SCORE_ROWS,
        };
        let groups = n_rows.div_ceil(group);
        // Blocks per thread block: twice the thread blocks the device holds at once (six of 256
        // threads are resident per multiprocessor) when one group scores a long sequence, so
        // that no multiprocessor idles while the last ones finish; fewer per group when many
        // groups share the device.
        let wanted = 12 * self.device.info().multiprocessors;
        let span = max_blocks.div_ceil((wanted / groups).max(1)).max(64).next_multiple_of(8);
        let mut args = Args::new()
            .ptr(attn_rows)
            .ptr(u)
            .ptr(weights.unwrap_or(DevicePtr::NULL))
            .ptr(key_table)
            .ptr(key_pool)
            .ptr(scores)
            .u64(shape.config(format))
            .u32(row0)
            .u32(n_rows)
            .u32(max_blocks)
            .u32(span)
            .u32(shape.dense_limit());
        let grid = [max_blocks.div_ceil(span), groups, 1];
        if wide {
            args = args.u32(group);
            let function = match weights {
                Some(_) => &self.block_scores_wide_weighted,
                None => &self.block_scores_wide,
            };
            // SAFETY: the argument list matches ares_q4_block_scores_wide and its weighted form;
            // the queries of `group` rows take at most 32 KiB, or one row's at most 32 KiB by
            // `check`.
            unsafe { function.launch(stream, grid, [256, 1, 1], group * staged, args) }
        } else {
            // One row alone takes the kernel with one row's queries in registers, which holds
            // more threads on a multiprocessor.
            let function = match (group, weights) {
                (1, None) => &self.block_scores_row,
                (1, Some(_)) => &self.block_scores_row_weighted,
                (_, None) => &self.block_scores,
                (_, Some(_)) => &self.block_scores_weighted,
            };
            // SAFETY: the argument list matches ares_q4_block_scores and its forms.
            unsafe { function.launch(stream, grid, [256, 1, 1], 0, args) }
        }
    }

    /// [`Q4Kernels::block_scores`] for the rows of a step of more than
    /// [`MAX_BATCH`](crate::MAX_BATCH) rows, however few of them a launch has: on the tensor cores where the keys are
    /// f16 and the shape is one they take (up to 4 heads of up to 128 values), 32 rows from one
    /// read of each key. A row's scores do not depend on the rows beside it, and are not
    /// the bits [`Q4Kernels::block_scores`] gives it: its queries are rounded to f16.
    ///
    /// # Safety
    ///
    /// As [`Q4Kernels::block_scores`].
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn block_scores_of_many(
        &self,
        stream: &Stream,
        shape: IndexerShape,
        format: KeyFormat,
        attn_rows: DevicePtr,
        u: DevicePtr,
        weights: Option<DevicePtr>,
        key_table: DevicePtr,
        key_pool: DevicePtr,
        scores: DevicePtr,
        row0: u32,
        n_rows: u32,
        max_blocks: u32,
    ) -> Result<()> {
        shape.check()?;
        let takes = format == KeyFormat::F16
            && shape.n_head <= 4
            && shape.key_dim <= 128
            && shape.key_dim.is_multiple_of(16);
        let Some(functions) = self.tile_scores.as_ref().filter(|_| takes) else {
            // SAFETY: the caller's guarantees.
            return unsafe {
                self.block_scores(
                    stream, shape, format, attn_rows, u, weights, key_table, key_pool, scores,
                    row0, n_rows, max_blocks,
                )
            };
        };
        if n_rows == 0 || max_blocks == 0 {
            return Ok(());
        }
        let groups = n_rows.div_ceil(SCORE_TILE_ROWS);
        // Twice the thread blocks the device holds at once, two a multiprocessor; a block reads its
        // rows' queries first, which a few hundred keys pay for.
        let wanted = 4 * self.device.info().multiprocessors;
        let span = max_blocks.div_ceil((wanted / groups).max(1)).max(256);
        let span = span.next_multiple_of(SCORE_TILE_KEYS);
        let args = Args::new()
            .ptr(attn_rows)
            .ptr(u)
            .ptr(weights.unwrap_or(DevicePtr::NULL))
            .ptr(key_table)
            .ptr(key_pool)
            .ptr(scores)
            .u64(shape.config(format))
            .u32(row0)
            .u32(n_rows)
            .u32(max_blocks)
            .u32(span)
            .u32(shape.dense_limit());
        let grid = [max_blocks.div_ceil(span), groups, 1];
        let function = &functions[usize::from(weights.is_some())];
        // SAFETY: the argument list matches ares_q4_tile_scores and its weighted form.
        unsafe { function.launch(stream, grid, [128, 1, 1], SCORE_TILE_SHARED, args) }
    }

    /// The cells the rows `row0 .. row0 + n_rows` attend to, as two ascending
    /// lists of ranges per row: the cells in converted entries of the
    /// attention tables, then those in exact entries. A list is `(start,
    /// end, cells of the list before the range)` triples of `u32`, the form
    /// of an attention item's ranges; no range crosses between entries of
    /// different kinds.
    ///
    /// - `scores`: from [`Q4Kernels::block_scores`] for the same rows, `score_stride` apart, which
    ///   is at least the blocks of the longest row.
    /// - `tables`: the attention tables, or `None` when every entry is of one
    ///   kind: then all cells are in the first list.
    /// - `lists`: `cap` triples per row of the launch, the converted list
    ///   first and the exact list right behind it.
    /// - `counts`: 4 `u32` per row of the launch: ranges and cells of the
    ///   converted list, ranges and cells of the exact list. A row that
    ///   needs more than `cap` triples gets the counts and the first `cap`
    ///   triples ([`IndexerShape::max_ranges`] is enough).
    ///
    /// A row within the dense limit gets all its cells; its scores are not read.
    ///
    /// The scores are used up: a row of more than 32 768 blocks is picked in chunks of its blocks
    /// on blocks of threads of their own, and each chunk's best blocks are written over the start
    /// of its scores (#300). Score the rows again before another selection.
    ///
    /// # Safety
    ///
    /// The buffers must be live on the stream's device and of these sizes;
    /// no row of the launch may see more than [`SELECT_MAX_BLOCKS`] blocks.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn select(
        &self,
        stream: &Stream,
        shape: IndexerShape,
        rule: SelectionRule,
        attn_rows: DevicePtr,
        scores: DevicePtr,
        tables: Option<DevicePtr>,
        lists: DevicePtr,
        counts: DevicePtr,
        row0: u32,
        n_rows: u32,
        score_stride: u32,
        cap: u32,
    ) -> Result<()> {
        shape.check()?;
        if n_rows == 0 {
            return Ok(());
        }
        if cap == 0 {
            return Err(invalid("selection", "no room for ranges".into()));
        }
        let args = Args::new()
            .ptr(attn_rows)
            .ptr(scores)
            .ptr(tables.unwrap_or(DevicePtr::NULL))
            .ptr(lists)
            .ptr(counts)
            .u64(shape.config(KeyFormat::F32))
            .u32(row0)
            .u32(score_stride)
            .u32(shape.top_k)
            .u32(rule as u32)
            .u32(cap);
        // A block of 1024 threads per row while the rows fit on the multiprocessors at one row
        // each (a decode step); past that blocks of 256, of which several share one. Rows that
        // a block of 256 holds in registers (up to 8192 blocks, the longest no longer than the
        // stride) take it as well: a block of 1024 threads has a floor of about 15 us however
        // short the row, where one of 256 takes 6.5 us at 1024 blocks and 11 at 8192 (RTX 4070).
        let long = score_stride > SELECT_MANY_THREADS * SELECT_REG_PER;
        let few = n_rows <= self.device.info().multiprocessors;
        // The histograms of the radix passes, 256 words per warp, and after them the list of a
        // row's picks, in the same shared memory: at most 32 KiB.
        let shared = |threads: u32| (threads / 32 * 256).max(shape.top_k / shape.block + 2) * 4;
        // Past what a block of 1024 threads holds in registers, the scores of a row were read
        // again from memory on each of the radix passes, by one multiprocessor a row: 133 us for
        // a row of 786 432 cells on an RTX 4070 (#300). Such rows are picked in chunks of 8192
        // blocks first, a block of 256 threads each, and then among the chunks' picks by a block
        // of 1024 threads, which picks a shorter row of the launch as before. The rows of a
        // prompt too: 64 of 524 288 cells took a block of 256 threads each 285 us, in chunks 145.
        let picks = shape.most_picks();
        let held = SELECT_THREADS * SELECT_REG_PER;
        if score_stride > held && picks <= SELECT_CHUNK_PICKS {
            let threads = SELECT_MANY_THREADS;
            let mut chunks = score_stride.div_ceil(SELECT_CHUNK);
            let mut round = 0;
            loop {
                let mut chunk_args = Args::new()
                    .ptr(attn_rows)
                    .ptr(scores)
                    .u64(shape.config(KeyFormat::F32))
                    .u32(row0)
                    .u32(score_stride)
                    .u32(shape.top_k)
                    .u32(rule as u32);
                let function = if round == 0 {
                    &self.select_chunks
                } else {
                    chunk_args = chunk_args.u32(round);
                    &self.select_round
                };
                let grid = [chunks, n_rows, 1];
                // SAFETY: the argument lists match ares_q4_select_chunks and _round; every row's
                // chunks are within its stride of the scores.
                unsafe {
                    function.launch(stream, grid, [threads, 1, 1], shared(threads), chunk_args)?;
                }
                // The merge holds what the chunks left in registers, or a round picks among the
                // candidates of neighbouring chunks first (2048 picks past 131 072 blocks).
                if chunks * picks <= held {
                    break;
                }
                chunks = chunks.div_ceil(SELECT_CHUNK / picks);
                round += 1;
            }
            let threads = SELECT_THREADS;
            // SAFETY: the argument list matches ares_q4_select_merge.
            return unsafe {
                self.select_merge.launch(
                    stream,
                    [n_rows, 1, 1],
                    [threads, 1, 1],
                    shared(threads),
                    args,
                )
            };
        }
        let (function, threads) = if long && few {
            (&self.select, SELECT_THREADS)
        } else {
            (&self.select_many, SELECT_MANY_THREADS)
        };
        // SAFETY: the argument list matches ares_q4_select and _many.
        unsafe { function.launch(stream, [n_rows, 1, 1], [threads, 1, 1], shared(threads), args) }
    }

    /// Hands the lists of [`Q4Kernels::select`] to the attention kernels. The
    /// select launch must have written into the plan's `ranges` (its `lists`
    /// at `ranges + 4 * hands[0].ranges_off`, the rows `3 * cap` words apart
    /// as the records say). Each list is cut into its reserved pieces of about
    /// equal numbers of cells at range boundaries, and the items of a piece
    /// get their `ranges_off`, `n_ranges` and `total`; a piece without a range
    /// gets `total = 0`.
    ///
    /// - `hands`: one [`ListHandOver`] per row of the select launch, in its order.
    /// - `counts`: the counts the select launch wrote.
    /// - `ranges`, `items`: the plan's arrays on the device ([`AttnItem`]).
    ///
    /// # Safety
    ///
    /// The records must name items and ranges inside the plan's arrays, on
    /// the stream's device, and no other launch may read the plan in between.
    pub unsafe fn hand_over(
        &self,
        stream: &Stream,
        hands: DevicePtr,
        counts: DevicePtr,
        ranges: DevicePtr,
        items: DevicePtr,
        n_rows: u32,
    ) -> Result<()> {
        if n_rows == 0 {
            return Ok(());
        }
        let args = Args::new().ptr(hands).ptr(counts).ptr(ranges).ptr(items);
        // SAFETY: the argument list matches ares_q4_hand_over.
        unsafe { self.hand_over.launch(stream, [n_rows, 1, 1], [256, 1, 1], 0, args) }
    }

    /// Decodes the fetched table rows of the n-gram embedding: `fetched` holds
    /// [`NgramShape::fetched_row_bytes`] bytes per row of the step (the table
    /// rows of the heads in order, in the table's type), `emb` gets
    /// `n_rows * n_embd` f32.
    ///
    /// # Safety
    ///
    /// `fetched` (4-byte aligned) and `emb` must address these sizes on the
    /// stream's device.
    pub unsafe fn ngram_decode(
        &self,
        stream: &Stream,
        shape: NgramShape,
        fetched: DevicePtr,
        emb: DevicePtr,
        n_rows: u32,
    ) -> Result<()> {
        shape.check()?;
        // An F32 table is read in words, the f16 fields of the others in halves: every row
        // of every type keeps that alignment (the blocks of MXFP4, 17 bytes, are read in
        // bytes).
        check_all_aligned("n-gram rows", &[fetched], 4)?;
        let row_bytes = shape.table_row_bytes();
        let n_values = n_rows
            .checked_mul(shape.n_embd)
            .ok_or_else(|| invalid("n-gram rows", format!("{n_rows} rows")))?;
        if n_values == 0 {
            return Ok(());
        }
        let args = Args::new()
            .ptr(fetched)
            .ptr(emb)
            .u32(shape.ty.id())
            .u32(shape.row_dim)
            .u32(row_bytes as u32)
            .u32(n_values)
            .f32(shape.factor);
        // SAFETY: the argument list matches ares_q4_ngram_decode.
        unsafe {
            self.ngram_decode.launch(stream, [n_values.div_ceil(256), 1, 1], [256, 1, 1], 0, args)
        }
    }

    /// The gate of the n-gram block, the gated value and its norm:
    ///
    /// ```text
    /// s        = (rms(key[c]) * norm_key[c] . rms(r[c]) * norm_query[c]) / sqrt(n)
    /// g[c]     = sigmoid(sign(s) * sqrt(max(|s|, 1e-6)))
    /// gated[c] = value * g[c]
    /// nrm[c]   = rms(gated[c]) * norm_conv[c]
    /// ```
    ///
    /// `key`, `r`, `gated`, `nrm` are `[row][hc][n]`, `value` `[row][n]`, the
    /// three weights `[hc][n]`; `gate_out` (`[row][hc]`) receives `g` when given.
    ///
    /// # Safety
    ///
    /// The buffers must address these sizes (f32) on the stream's device.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn ngram_gate(
        &self,
        stream: &Stream,
        shape: NgramShape,
        eps: f32,
        key: DevicePtr,
        value: DevicePtr,
        r: DevicePtr,
        norm_key: DevicePtr,
        norm_query: DevicePtr,
        norm_conv: DevicePtr,
        gated: DevicePtr,
        nrm: DevicePtr,
        gate_out: Option<DevicePtr>,
        n_rows: u32,
    ) -> Result<()> {
        shape.check()?;
        let blocks = n_rows
            .checked_mul(shape.n_stream)
            .ok_or_else(|| invalid("n-gram gate", format!("{n_rows} rows")))?;
        if blocks == 0 {
            return Ok(());
        }
        let args = Args::new()
            .ptr(key)
            .ptr(value)
            .ptr(r)
            .ptr(norm_key)
            .ptr(norm_query)
            .ptr(norm_conv)
            .ptr(gated)
            .ptr(nrm)
            .ptr(gate_out.unwrap_or(DevicePtr::NULL))
            .u32(n_rows)
            .u32(shape.n_stream)
            .u32(shape.n_embd)
            .f32(eps);
        // SAFETY: the argument list matches ares_q4_ngram_gate.
        unsafe { self.ngram_gate.launch(stream, [blocks, 1, 1], [256, 1, 1], 0, args) }
    }

    /// The dilated convolution of the n-gram block over the histories of the
    /// sequences' slots and the rows' `nrm`, and the residual update `r +=
    /// gated + silu(conv)`. The histories are not written.
    ///
    /// - `taps`: `ple_conv1d` as the file stores it, `[wide][conv_kernel]` of
    ///   `taps_type` (F16 or F32).
    /// - `history`: `[slot][back][wide]` f32, oldest first, `slot_stride`
    ///   values per slot.
    ///
    /// # Safety
    ///
    /// `r`, `gated` and `nrm` must address `n_rows * wide` f32 values and the
    /// rest the sizes above, on the stream's device.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn ngram_window(
        &self,
        stream: &Stream,
        step: DevicePtr,
        dims: StepDims,
        shape: NgramShape,
        r: DevicePtr,
        gated: DevicePtr,
        nrm: DevicePtr,
        taps: DevicePtr,
        taps_type: GgmlType,
        history: DevicePtr,
        slot_stride: u64,
    ) -> Result<()> {
        shape.check()?;
        let taps_f16 = match taps_type {
            GgmlType::F16 => 1,
            GgmlType::F32 => 0,
            other => return Err(invalid("n-gram convolution", format!("taps of type {other}"))),
        };
        if dims.n_segs == 0 || dims.max_seg_rows == 0 {
            return Ok(());
        }
        let chunk_rows = 32u32;
        let args = Args::new()
            .ptr(step)
            .ptr(r)
            .ptr(gated)
            .ptr(nrm)
            .ptr(taps)
            .u32(taps_f16)
            .ptr(history)
            .u64(slot_stride)
            .u32(shape.wide())
            .u32(shape.conv_kernel)
            .u32(shape.dilation)
            .u32(chunk_rows);
        // SAFETY: the argument list matches ares_q4_ngram_window.
        unsafe {
            self.ngram_window.launch(
                stream,
                [shape.wide().div_ceil(256), dims.max_seg_rows.div_ceil(chunk_rows), dims.n_segs],
                [256, 1, 1],
                0,
                args,
            )
        }
    }

    /// The commit of the n-gram history: it becomes the last `back` of (the
    /// old history, then the `nrm` of the accepted rows). `which` selects the
    /// segments as in `LayerKernels::conv_commit`.
    ///
    /// # Safety
    ///
    /// `nrm` must still hold what [`Q4Kernels::ngram_gate`] wrote for the step.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn ngram_commit(
        &self,
        stream: &Stream,
        step: DevicePtr,
        dims: StepDims,
        shape: NgramShape,
        which: CommitSet,
        nrm: DevicePtr,
        history: DevicePtr,
        slot_stride: u64,
    ) -> Result<()> {
        shape.check()?;
        if dims.n_segs == 0 {
            return Ok(());
        }
        let args = Args::new()
            .ptr(step)
            .ptr(nrm)
            .ptr(history)
            .u64(slot_stride)
            .u32(shape.wide())
            .u32(shape.back())
            .u32(which as u32);
        // SAFETY: the argument list matches ares_q4_ngram_commit.
        unsafe {
            self.ngram_commit.launch(
                stream,
                [shape.wide().div_ceil(256), dims.n_segs, 1],
                [256, 1, 1],
                0,
                args,
            )
        }
    }
}

/// A matrix of a stream mixer on the device, of any weight type: the kernels multiply
/// unquantized values with its weights as ggml decodes them.
#[derive(Clone, Copy, Debug)]
pub struct MixerMatrix {
    /// Where the matrix is, rows contiguous, as the file stores them.
    pub ptr: DevicePtr,
    /// Its type.
    pub ty: GgmlType,
}

fn is_float(ty: GgmlType) -> bool {
    matches!(ty, GgmlType::F32 | GgmlType::F16 | GgmlType::BF16)
}

/// The suffix of the kernels that read a mixer's matrix of `ty`: none for the float types, the
/// type's name where its decoder is inlined (`TypeInfo::inlined_read`), else that of the
/// kernels that decode by the type at run time.
fn read_suffix(ty: GgmlType) -> String {
    if is_float(ty) {
        String::new()
    } else if types::info(ty).is_some_and(|t| t.inlined_read) {
        format!("_{}", ty.name())
    } else {
        "_any".into()
    }
}

impl MixerMatrix {
    /// Checks that the matrix's type holds weights and that rows of `values` values are
    /// whole blocks of it, and gives the type's ggml id, which the kernels know it by.
    fn code(&self, values: u32) -> Result<u32> {
        matrix_code(self.ty, values)
    }
}

/// [`MixerMatrix::code`] of a matrix of `ty`.
fn matrix_code(ty: GgmlType, values: u32) -> Result<u32> {
    if !ty.is_weight() || !values.is_multiple_of(ty.block_values()) {
        return Err(invalid(
            "read",
            format!("a mixer matrix of {ty} in rows of {values} values (whole blocks)"),
        ));
    }
    Ok(ty.id())
}

/// The two launches of a fused read for matrices of one type, the launch that does both,
/// and the most threads a block of each can have on the device (what its registers leave).
#[derive(Clone, Debug)]
struct Read {
    ty: GgmlType,
    /// The suffix of the kernels' names: matrices whose reads have the same one are read by
    /// the same kernels.
    suffix: String,
    /// The two launches for one row of activations, and for up to eight.
    one: [Function; 2],
    rows: [Function; 2],
    /// The most threads a block of the first launches can have on the device (what their
    /// registers leave).
    max_threads: u32,
    /// The read in one launch (`kernels/q4_read_one.cuh`) for one row and for up to eight,
    /// and the most threads a block of either can have.
    both: [Function; 2],
    both_max_threads: u32,
}

impl Read {
    /// The launches `ares_q4_read_{down,up}{suffix}` and `ares_q4_read_rows_{down,up}{suffix}`
    /// of `module`, each allowed as much dynamic shared memory as the device gives a block.
    /// The launch in one, `ares_q4_read_{one,rows_one}{suffix}`, comes from `both`.
    fn load(module: &Module, both: &Module, suffix: &str, device: &Device) -> Result<Self> {
        let function = |module: &Module, name: &str| -> Result<Function> {
            let f = module.function(&format!("ares_q4_read_{name}{suffix}"))?;
            let limit = device.info().max_shared_per_block_optin;
            f.allow_dynamic_shared(limit.saturating_sub(f.resources()?.1))?;
            Ok(f)
        };
        let one = [function(module, "down")?, function(module, "up")?];
        let rows = [function(module, "rows_down")?, function(module, "rows_up")?];
        let max_threads = one[0].max_threads()?.min(rows[0].max_threads()?);
        let both = [function(both, "one")?, function(both, "rows_one")?];
        let both_max_threads = both[0].max_threads()?.min(both[1].max_threads()?);
        let suffix = suffix.to_owned();
        Ok(Self { ty: GgmlType::F32, suffix, one, rows, max_threads, both, both_max_threads })
    }

    /// A launch for `rows` rows.
    fn function(&self, launch: Launch, rows: u32) -> &Function {
        let pair = if rows == 1 { &self.one } else { &self.rows };
        match launch {
            Launch::Down => &pair[0],
            Launch::Up => &pair[1],
            Launch::Both => &self.both[usize::from(rows != 1)],
        }
    }
}

/// The launches of a fused read: the first of two, the second, or both in one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Launch {
    Down,
    Up,
    Both,
}

/// How a read runs in one launch ([`Q4Kernels::read`]): the reader, its block, the first
/// half's plan, the second half's (`up_plan`), the dynamic shared memory of a block and the
/// blocks of the first half.
struct OneLaunch<'a> {
    read: &'a Read,
    threads: u32,
    plan: DownPlan,
    up_plan: (u32, u32, u32),
    shared: u32,
    down_blocks: u32,
}

/// How a read runs on the tensor cores ([`Q4Kernels::read`]): the kernel, the threads of a block
/// and its dynamic shared memory.
struct Tiles<'a> {
    function: &'a Function,
    threads: u32,
    shared: u32,
    /// The streams whose rows of `up` a block of the third group stages at once, and above the
    /// lowest byte the parts of a stream one of the second does.
    ring: u32,
    /// The blocks of the second group a stream has: tiles of `down`, and that of `inject`.
    of_stream: u32,
}

/// The sizes and the matrices' types of a model's stream mixers: what the choice of a read's
/// launches is kept for ([`Q4Kernels::measure_read`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MixerReadShape {
    /// Streams, values a stream, the mixer's rank.
    pub hc: u32,
    pub n: u32,
    pub rank: u32,
    pub down: GgmlType,
    /// `None` for the mixer in front of the head.
    pub inject: Option<GgmlType>,
    pub up: GgmlType,
}

/// The steps a [`ReadChoice`] is made for: steps of up to 1, 2, 4 and 8 rows.
pub const READ_ROWS: [u32; 4] = [1, 2, 4, 8];

/// The entry of [`READ_ROWS`] that a step of `rows` rows takes.
fn read_rows_index(rows: u32) -> usize {
    READ_ROWS.iter().position(|&r| rows <= r).unwrap_or(READ_ROWS.len() - 1)
}

/// How [`Q4Kernels::read`] reads mixers of a shape on a device ([`Q4Kernels::measure_read`]): on
/// the tensor cores, or on the CUDA cores, there per entry of [`READ_ROWS`] in one launch or in
/// the two. Those two give the same bits; the tensor cores round weights and values to f16, so
/// they read every step of a mixer or none, also where only some numbers of rows would fit them (a
/// row alone and among others has the same bits).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ReadChoice {
    /// On the tensor cores, for steps of any rows ([`Q4Kernels::can_read_in_tiles`]).
    pub tiles: bool,
    /// In one launch, for steps of up to that many rows.
    pub one_launch: [bool; 4],
    /// Whether it was decided for the shape (false: the two launches).
    pub measured: bool,
    /// The probe's microseconds of a read in two launches and in one ([`Q4Kernels::time_read`]);
    /// 0 where nothing was timed (on the tensor cores, and where only the two launches can run).
    pub us: [[f32; 2]; 4],
}

impl ReadChoice {
    /// The two launches everywhere, not measured.
    pub const DEFAULT: Self =
        Self { tiles: false, one_launch: [false; 4], measured: false, us: [[0.0; 2]; 4] };
    /// The one launch wherever it can run, not measured (tests and benches).
    pub const ONE_LAUNCH: Self = Self { one_launch: [true; 4], ..Self::DEFAULT };
    /// The tensor cores, for shapes they can read ([`Q4Kernels::can_read_in_tiles`]), not
    /// measured (benches).
    pub const TILES: Self = Self { tiles: true, ..Self::DEFAULT };
}

/// The ways of a fused read on the CUDA cores, in the order of [`Q4Kernels::time_read`]'s times.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Way {
    Two,
    One,
}

/// The timed rounds of each way per entry of [`READ_ROWS`] in [`Q4Kernels::time_read`],
/// after one that is not timed; a round is 16 reads back to back.
pub const READ_PROBE_ROUNDS: u32 = 5;
const READ_PROBE_BURST: u32 = 16;

/// The buffers of [`Q4Kernels::time_read`]: copies of a mixer of random bytes, together
/// twice the device's L2 cache, so that each read of a burst finds its matrices in memory (the
/// copies of each matrix side by side, as a model's layers have them); the read's scratch for
/// eight rows; its own stream and events.
struct ReadProbe {
    shape: MixerReadShape,
    stream: Stream,
    pool: DeviceBuffer,
    copies: u64,
    /// The bytes of a copy of `down`, `inject` and `up`.
    sizes: [u64; 3],
    r: DeviceBuffer,
    norm: DeviceBuffer,
    xn: DeviceBuffer,
    partials: DeviceBuffer,
    act: DeviceBuffer,
    inj: DeviceBuffer,
    start: Event,
    end: Event,
}

impl ReadProbe {
    fn new(device: &Device, shape: &MixerReadShape) -> Result<Self> {
        let MixerReadShape { hc, n, rank, down, inject, up } = *shape;
        let d = u64::from(hc) * u64::from(n);
        let bytes = |ty: GgmlType, values: u64| -> Result<u64> {
            ty.bytes_for(values)
                .map(|b| b.next_multiple_of(256))
                .ok_or_else(|| invalid("read probe", format!("{values} values of {ty}")))
        };
        let down_bytes = bytes(down, u64::from(rank) * d)?;
        let inject_bytes = inject.map_or(Ok(0), |ty| bytes(ty, u64::from(hc) * d))?;
        let sizes = [down_bytes, inject_bytes, bytes(up, d * u64::from(rank))?];
        let stride: u64 = sizes.iter().sum();
        let l2 = u64::from(device.info().l2_cache_bytes);
        let copies = (2 * l2).div_ceil(stride).max(2);
        let pool = DeviceBuffer::new(device, copies * stride)?;
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let random: Vec<u8> = (0..stride)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                // Small values, so that the scales of the quantized types are finite.
                ((state >> 32) as u8) & 0x2f
            })
            .collect();
        for copy in 0..copies {
            pool.write(copy * stride, &random)?;
        }
        let rows = u64::from(READ_MAX_ROWS);
        let zeroed = |len: u64| -> Result<DeviceBuffer> {
            let buffer = DeviceBuffer::new(device, len.max(64))?;
            buffer.write(0, &vec![0; buffer.len() as usize])?;
            Ok(buffer)
        };
        Ok(Self {
            shape: *shape,
            stream: Stream::new(device, 0)?,
            pool,
            copies,
            sizes,
            r: zeroed(rows * d * 4)?,
            norm: zeroed(d * 4)?,
            xn: zeroed(rows * d * 4)?,
            partials: zeroed(Q4Kernels::read_partials(READ_MAX_ROWS, hc, rank) * 4)?,
            act: zeroed(2 * rows * u64::from(n) * 4 + 4096)?,
            inj: zeroed(rows * u64::from(hc) * 4)?,
            start: Event::timed(device)?,
            end: Event::timed(device)?,
        })
    }

    /// The fastest round of each [`Way`] for steps of `rows` rows, in microseconds a read.
    fn time(&self, kernels: &Q4Kernels, rows: u32) -> Result<[f32; 2]> {
        let MixerReadShape { hc, n, rank, down, inject, up } = self.shape;
        let mut best = [f32::INFINITY; 2];
        let mut copy = 0;
        for round in 0..=READ_PROBE_ROUNDS {
            for way in [Way::Two, Way::One] {
                self.start.record(&self.stream)?;
                for _ in 0..READ_PROBE_BURST {
                    let [a, b, c] = self.sizes;
                    let at = |region: u64, size: u64| region * self.copies + copy * size;
                    let base = self.pool.ptr();
                    let matrix = |at: u64, ty: GgmlType| MixerMatrix { ptr: base.offset(at), ty };
                    let (down_at, inject_at, up_at) = (at(0, a), at(a, b), at(a + b, c));
                    copy = (copy + 1) % self.copies;
                    // SAFETY: every buffer is the probe's, sized for eight rows of the shape;
                    // the copies hold whole matrices of its types.
                    unsafe {
                        kernels.read_with(
                            Some(way),
                            &self.stream,
                            (self.r.ptr(), self.r.ptr()),
                            None,
                            (
                                self.norm.ptr(),
                                self.xn.ptr(),
                                matrix(down_at, down),
                                inject.map(|ty| matrix(inject_at, ty)),
                            ),
                            self.partials.ptr(),
                            (matrix(up_at, up), self.act.ptr(), Some(self.inj.ptr())),
                            None,
                            rows,
                            (hc, n, rank),
                            1e-6,
                        )?;
                    }
                }
                self.end.record(&self.stream)?;
                self.end.synchronize()?;
                if round > 0 {
                    let us =
                        self.end.elapsed_ms_since(&self.start)? * 1e3 / READ_PROBE_BURST as f32;
                    best[way as usize] = best[way as usize].min(us);
                }
            }
        }
        Ok(best)
    }
}

/// What the write in front of a read adds to the streams
/// ([`Q4Kernels::read_down`]).
#[derive(Clone, Copy, Debug)]
pub struct ReadWrite {
    /// This device's output of the last half block, `rows * n` f32, or `None`
    /// when only the peer has one.
    pub own: Option<DevicePtr>,
    /// The inject values of the read before, `rows * hc` f32.
    pub inj: DevicePtr,
    /// The peers' partial outputs of the same half block, which the kernel
    /// waits for and adds in their order.
    pub peers: Option<Arrivals>,
}

/// Something a peer device writes into this device's memory, and the flags
/// that announce it.
#[derive(Clone, Copy, Debug)]
pub struct Arrival {
    /// Where the data arrives.
    pub data: DevicePtr,
    /// The flags of the exchange (`u32`), in this device's memory.
    pub flags: DevicePtr,
    /// The number of the exchange.
    pub token: u32,
}

/// What several peers write into this device's memory, each into a region of its own laid
/// out alike: peer `k`'s data and flags lie `k * stride` bytes after `first`'s (peer 0's).
#[derive(Clone, Copy, Debug)]
pub struct Arrivals {
    /// Peer 0's data and flags, and the number of the exchange.
    pub first: Arrival,
    /// How many peers write.
    pub count: u32,
    /// The bytes from one peer's region to the next.
    pub stride: u64,
}

impl Arrivals {
    /// What one peer writes.
    pub fn one(arrival: Arrival) -> Self {
        Self { first: arrival, count: 1, stride: 0 }
    }

    /// What peer `k` writes.
    pub fn of(&self, k: u32) -> Arrival {
        let at = u64::from(k) * self.stride;
        Arrival {
            data: self.first.data.offset(at),
            flags: self.first.flags.offset(at),
            ..self.first
        }
    }
}

/// The devices a kernel writes into, each where its data go and its flags: a list of `count`
/// entries in the memory of the device the kernel runs on ([`Departures::entry`], laid out
/// as the kernels' `AresPeer`), and the number of the exchange.
#[derive(Clone, Copy, Debug)]
pub struct Departures {
    pub list: DevicePtr,
    pub count: u32,
    pub token: u32,
}

impl Departures {
    /// The bytes of one entry of a list.
    pub const ENTRY_BYTES: u64 = 16;

    /// The entry of a list for a device whose data go to `to.data` and whose flags are at
    /// `to.flags` (`to.token` is not a part of it).
    pub fn entry(to: &Departure) -> [u8; 16] {
        let mut entry = [0; 16];
        entry[..8].copy_from_slice(&to.data.as_raw().to_le_bytes());
        entry[8..].copy_from_slice(&to.flags.as_raw().to_le_bytes());
        entry
    }
}

/// Where a kernel writes into the peer's memory, and the flags it sets there
/// when the data is written.
#[derive(Clone, Copy, Debug)]
pub struct Departure {
    /// Where the data goes (peer memory: write only).
    pub data: DevicePtr,
    /// The peer's flags (peer memory: write only).
    pub flags: DevicePtr,
    /// The number of the exchange.
    pub token: u32,
}

/// The most residual streams and the largest rank the fused read takes
/// (`ARES_Q4_MAX_STREAMS`, `ARES_Q4_MAX_RANK`).
const READ_MAX_STREAMS: u32 = 8;
const READ_MAX_RANK: u32 = 1024;
/// The most values of a stream the fused read takes: a stage of one row of `down` in F32 must
/// fit three times in a block's shared memory beside the kernel's own arrays.
const READ_MAX_VALUES: u32 = 4096;
/// The most stages of weights on their way at once in a block (`ARES_Q4_MAX_RING`), the most
/// rows of `down` in one (`ARES_Q4_STAGE_ROWS`), and the most bytes of a unit of `up`.
const READ_MAX_RING: u32 = 8;
const READ_STAGE_ROWS: u32 = 8;
/// The rows of `down` of a block of the read on the tensor cores (`ARES_Q4_TILE_ROWS`), and the
/// parts it walks a stream in (`ARES_Q4_TILE_SEGMENTS`).
const READ_TILE_ROWS: u32 = 16;
const READ_TILE_PARTS: u32 = 4;
const READ_STAGE_BYTES: u32 = 12 << 10;
/// The threads of a block of [`Q4Kernels::relay`], the bytes one block copies before a relay
/// takes more blocks, and the most blocks of one.
const RELAY_THREADS: u32 = 256;
const RELAY_BLOCK_BYTES: u64 = 64 << 10;
const RELAY_MAX_BLOCKS: u32 = 128;
/// The threads of a block of the second launch (`ARES_Q4_UP_THREADS`).
const READ_UP_THREADS: u32 = 256;
/// The threads of a block of [`Q4Kernels::wide_read`] (`ARES_Q4_WIDE_THREADS`).
const WIDE_READ_THREADS: u32 = 512;

/// The widest stream `ares_q4_prompt_read` takes: a block has a thread for every four of its
/// values (`kernels/q4_prompt.cuh`), at most 1 024.
const PROMPT_READ_MAX_N: u32 = 4 * 1024;

/// The most parts of `down` `ares_q4_prompt_squash` adds, and the threads of its blocks
/// (`ARES_Q4_PROMPT_PIECES`, `ARES_Q4_PROMPT_SQUASH_THREADS` in `kernels/q4_prompt.cuh`).
const PROMPT_SQUASH_PIECES: u32 = 16;
const PROMPT_SQUASH_THREADS: u32 = 64;

/// The block of `ares_q4_up_mix` (`kernels/q4_prompt.cuh`): the most streams, the values of the
/// mixed input it computes, and the rows of the step in its two shapes, that for steps of up to so
/// many rows first. A block has two threads for each of its rows.
const UP_MIX_STREAMS: u32 = 4;
const UP_MIX_VALUES: u32 = 32;
const UP_MIX_ROWS: [u32; 2] = [64, 128];

/// The values of K in a stage of `ares_q4_up_mix`'s tiles for a type (`AresQ4UpTile::KC`): the
/// decoders of two types cut a row into items that lie 64 values apart.
fn up_mix_step(ty: GgmlType) -> u32 {
    if matches!(ty, GgmlType::Q4_K | GgmlType::Q5_K) { 64 } else { 32 }
}

/// The dynamic shared memory of a block of `ares_q4_up_mix` of `rows` rows of the step
/// (`AresQ4UpTile::BYTES`): three stages of 32 values of K in the wide shape and else two, of the
/// rows and the weights as f16, and the type's table.
fn up_mix_shared_bytes(ty: GgmlType, rows: u32) -> u32 {
    let step = up_mix_step(ty);
    let stages = if step == 32 && rows == UP_MIX_ROWS[1] { 3 } else { 2 };
    let table = types::info(ty).map_or(0, |t| t.tile.table);
    stages * (rows + UP_MIX_STREAMS * UP_MIX_VALUES) * 2 * step + table
}
/// The most rows a fused read takes (`ARES_MAX_BATCH`).
const READ_MAX_ROWS: u32 = 8;

/// Threads of a block of the first launch: two float4 chunks of a stream of `n` values per
/// thread (`ARES_Q4_RESIDENT`), whole warps, at least two.
fn read_block(what: &'static str, n: u32) -> Result<u32> {
    if n == 0 || !n.is_multiple_of(32) || n > READ_MAX_VALUES {
        return Err(invalid(
            what,
            format!("streams of {n} values (a multiple of 32, at most {READ_MAX_VALUES})"),
        ));
    }
    Ok((n / 8).next_multiple_of(32).max(64))
}

/// Threads of a block that keeps a row of `n` values in registers, a float4
/// per thread and resident chunk (`ARES_Q4_RESIDENT` is 2).
fn row_block(what: &'static str, n: u32) -> Result<u32> {
    let chunks = n / 4;
    let threads = if chunks <= 1024 { chunks } else { chunks.div_ceil(2) };
    let threads = threads.next_multiple_of(32).max(64);
    if n == 0 || !n.is_multiple_of(32) || threads > 1024 {
        return Err(invalid(what, format!("rows of {n} values (a multiple of 32, at most 8192)")));
    }
    Ok(threads)
}

/// The values (1, 32 or 256) and the bytes of a block of `ty`.
fn block_of(ty: GgmlType) -> (u32, u32) {
    let values = ty.block_values();
    (values, ty.bytes_for(u64::from(values)).unwrap_or(4) as u32)
}

/// How the read kernels walk a matrix of `ty`: the values of a block in the low byte (0 for
/// 256), its bytes in the next.
fn block_code(ty: GgmlType) -> u32 {
    let (values, bytes) = block_of(ty);
    debug_assert!(bytes < 256);
    (values & 0xff) | (bytes << 8)
}

/// The bytes between two rows of a stage of the first launch for a matrix of `ty`: the run of
/// blocks that holds `n` values of a row wherever they begin, rounded up to 16 bytes, and 16
/// bytes for where the run begins within its first 16.
fn stage_pitch(ty: GgmlType, n: u32) -> u32 {
    let (values, bytes) = block_of(ty);
    ((n.div_ceil(values) + 1) * bytes).next_multiple_of(16) + 16
}

/// How the first launch of a read is cut.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct DownPlan {
    /// Tiles of the rows of `down` per stream (`inject`, when there is one, is a tile more).
    tiles: u32,
    /// Rows of `down` per tile.
    tile_rows: u32,
    /// Rows per stage, the bytes between two of them, and the stages on their way at once.
    stage_rows: u32,
    pitch: u32,
    ring: u32,
}

impl DownPlan {
    /// The plan for `blocks` blocks over all `hc` streams of `n` values, each with `shared`
    /// bytes of shared memory for its stages: tiles of `down`'s `rank` rows, as many per stream
    /// as fill the blocks with the tile of `inject` when there is one; then as many of a tile's
    /// rows on their way at once as the shared memory holds, in up to `ARES_Q4_MAX_RING`
    /// stages.
    fn new(
        blocks: u32,
        shared: u32,
        (hc, n, rank): (u32, u32, u32),
        down: GgmlType,
        inject: Option<GgmlType>,
    ) -> Self {
        let per_stream = blocks.div_ceil(hc).max(1);
        let tiles = per_stream.saturating_sub(u32::from(inject.is_some())).max(1);
        let tile_rows = rank.div_ceil(tiles).max(rank.div_ceil(255)).max(hc);
        let pitch = inject.map_or(0, |ty| stage_pitch(ty, n)).max(stage_pitch(down, n));
        let in_flight = (shared / pitch).clamp(1, tile_rows);
        let stage_rows = in_flight.min(READ_STAGE_ROWS);
        let ring = (in_flight / stage_rows).clamp(1, READ_MAX_RING);
        Self { tiles: rank.div_ceil(tile_rows), tile_rows, stage_rows, pitch, ring }
    }

    /// The dynamic shared memory of a block.
    fn shared(&self) -> u32 {
        self.ring * self.stage_rows * self.pitch
    }

    /// `tile_rows`, `stage_rows` and `ring` as the kernel takes them.
    fn code(&self) -> u32 {
        self.tile_rows | (self.stage_rows << 16) | (self.ring << 24)
    }
}

/// How the second launch of a read stages `up` for `rows` rows: rows per unit (a divisor of
/// 32: a unit holds rows of one stream), the units on their way at once, as many as `shared`
/// bytes hold beside the launch's sums, and the bytes of a unit's buffer.
fn up_plan(up: GgmlType, (hc, rank): (u32, u32), rows: u32, shared: u32) -> (u32, u32, u32) {
    let row_bytes = up.bytes_for(u64::from(rank)).unwrap_or(4 * u64::from(rank)) as u32;
    let mut unit_rows = 32;
    while unit_rows > 1 && unit_rows * row_bytes > READ_STAGE_BYTES {
        unit_rows /= 2;
    }
    let unit_bytes = (unit_rows * row_bytes).next_multiple_of(16) + 16;
    let units = hc * (32 / unit_rows);
    let room = shared.saturating_sub(up_fixed_bytes(hc, rank, rows));
    let ring = (room / unit_bytes).clamp(1, READ_MAX_RING).min(units);
    (unit_rows, ring, unit_bytes)
}

/// The shared memory of the second launch beside its stages: the squashed sums and the gated
/// values of every row.
fn up_fixed_bytes(hc: u32, rank: u32, rows: u32) -> u32 {
    4 * rows * (rank + 32 * hc)
}

type RoomKey = (Launch, bool, u32, bool, u32, Option<u32>);
/// The same for a read on the tensor cores: whether for one row, threads, blocks.
type TileRoomKey = (bool, u32, u32);

/// What a launch of `threads` threads of a function can have on a multiprocessor: blocks, and
/// the dynamic shared memory each of that many blocks can have.
#[derive(Clone, Copy, Debug)]
struct Room {
    blocks: u32,
    shared: u32,
}

impl Room {
    /// `blocks` blocks of `threads` threads at once, or as many as the function's registers
    /// allow when `blocks` is `None`; the shared memory is found from the driver's occupancy
    /// (to 256 bytes).
    fn of(function: &Function, device: &Device, threads: u32, blocks: Option<u32>) -> Result<Self> {
        let most = function.blocks_per_multiprocessor(threads, 0)?.max(1);
        let blocks = blocks.map_or(most, |b| b.clamp(1, most));
        let limit =
            device.info().max_shared_per_block_optin.saturating_sub(function.resources()?.1);
        let (mut low, mut high) = (0u32, limit / 256);
        while low < high {
            let mid = (low + high).div_ceil(2);
            if function.blocks_per_multiprocessor(threads, mid * 256)? >= blocks {
                low = mid;
            } else {
                high = mid - 1;
            }
        }
        Ok(Self { blocks, shared: low * 256 })
    }
}

impl Q4Kernels {
    /// Whether [`Q4Kernels::read_down`] and [`Q4Kernels::read_up`] can run a
    /// mixer of these sizes and types; otherwise a read takes the separate
    /// kernels: up to eight streams of a multiple of 32 values, at most 4096, and a rank of
    /// at most 1024 that is a multiple of 4.
    /// Every weight type is read: `down` and `inject` in rows of `hc * n` values, `up`
    /// in rows of `rank`, as the file stores them.
    pub fn reads_fused(hc: u32, n: u32, rank: u32, matrices: &[GgmlType]) -> bool {
        (1..=READ_MAX_STREAMS).contains(&hc)
            && read_block("mixer", n).is_ok()
            && rank > 0
            && rank <= READ_MAX_RANK
            && rank.is_multiple_of(4)
            && matrices.iter().all(|ty| ty.is_weight())
    }

    /// The f32 values of the scratch between the two launches of a fused
    /// read: the partial sums per stream of `down @ xn` and `inject @ xn`.
    pub fn read_partials(rows: u32, hc: u32, rank: u32) -> u64 {
        u64::from(rows) * u64::from(hc) * u64::from(rank + hc)
    }

    /// The flags [`Q4Kernels::read_up`] sets for `rows` rows of `n` values.
    pub fn read_flags(rows: u32, n: u32) -> u32 {
        rows * (n / 32)
    }

    /// The first launch of a fused read, with the write of the last half
    /// block's output in front of it when there is one:
    ///
    /// - `write`: `r_dst[row][c] = r_src[row][c] + (own[row] + peer[row]) * 2
    ///   sigmoid(inj[row][c] / hc)`; without a write `r_dst` is not written.
    /// - `norm` (`(weights, xn, down, inject)`): `xn[row][c]` is
    ///   `rms(r[row][c])` times `weights[c]`, and per stream the partial sums
    ///   of `down @ xn` and of
    ///   `inject @ xn` into `partials` ([`Q4Kernels::read_partials`] f32),
    ///   which [`Q4Kernels::read_up`] adds up, for at most eight rows. Without `norm`
    ///   the launch is the write alone, of any number of rows.
    ///
    /// The blocks copy their parts of `down` and `inject` into shared memory and multiply
    /// all rows with them (`kernels/q4_fused.cuh`); how the launch is cut is found once
    /// per kernel and block size from the driver's occupancy on this device.
    ///
    /// # Safety
    ///
    /// On the stream's device and alive until the launch has run: `r_src` and
    /// `r_dst` `rows * hc * n` f32 (the same buffer only without a norm or
    /// without a write), `xn` the same, the weights `hc * n` f32, `down`
    /// `rank` rows and `inject` `hc` rows of `hc * n` values of their types,
    /// everything 16-byte aligned; a peer's data `rows * n` f32 and `rows`
    /// flags that a kernel of the peer sets to the token.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn read_down(
        &self,
        stream: &Stream,
        r_src: DevicePtr,
        r_dst: DevicePtr,
        write: Option<ReadWrite>,
        norm: Option<(DevicePtr, DevicePtr, MixerMatrix, Option<MixerMatrix>)>,
        partials: DevicePtr,
        rows: u32,
        hc: u32,
        n: u32,
        rank: u32,
        eps: f32,
    ) -> Result<()> {
        let threads = read_block("read", n)?;
        // The write alone takes any rows, a block per row; a read at most eight.
        let max_rows = if norm.is_some() { READ_MAX_ROWS } else { u32::MAX };
        if hc == 0 || hc > READ_MAX_STREAMS || rows == 0 || rows > max_rows {
            return Err(invalid("read", format!("{rows} rows of {hc} streams")));
        }
        let null = DevicePtr::NULL;
        let (own, inj, peers) = match write {
            Some(w) => (w.own.unwrap_or(null), w.inj, w.peers),
            None => (null, null, None),
        };
        let (peer_out, peer_flags, token, n_peers, stride) = match peers {
            Some(p) if p.count > 0 => {
                if !p.stride.is_multiple_of(16) && p.count > 1 {
                    return Err(invalid("read", format!("peers {} bytes apart", p.stride)));
                }
                (p.first.data, p.first.flags, p.first.token, p.count, p.stride)
            }
            _ => (null, null, 0, 0, 0),
        };
        let Some((weights, xn, down, inject)) = norm else {
            // The write alone: a block per stream and row.
            check_all_aligned("read", &[r_src, r_dst, own, peer_out], 16)?;
            let args = Args::new()
                .ptr(r_src)
                .ptr(r_dst)
                .ptr(own)
                .ptr(peer_out)
                .ptr(peer_flags)
                .u32(token)
                .u32(n_peers)
                .u64(stride)
                .ptr(inj)
                .u32(hc)
                .u32(n);
            // SAFETY: the argument list matches ares_q4_read_write; the ranges are the caller's
            // guarantee.
            return unsafe {
                self.read_write.launch(stream, [hc, rows, 1], [threads, 1, 1], 0, args)
            };
        };
        let down_ty = down.code(hc * n)?;
        let inject_ty = inject.map(|m| m.code(hc * n)).transpose()?;
        // The read of `down`'s type, which decodes another type of `inject` by its id; the read
        // that decodes everything by its type where its registers do not allow blocks this wide.
        let mut read = self.reads_of(down.ty)?;
        if threads > read.max_threads {
            read = &self.read_any;
        }
        let function = read.function(Launch::Down, rows);
        if rank == 0 || rank > READ_MAX_RANK {
            return Err(invalid("read", format!("a mixer of rank {rank}")));
        }
        // As many blocks as the device keeps at once, cut into tiles of rows: each block
        // multiplies its stream's part of its rows, which it reads once for a group of rows of
        // activations, and the blocks' copies of their rows into shared memory, all started at
        // once where they fit, fill the bus.
        let room = self.room(Launch::Down, rows, read, threads, None)?;
        let blocks = room.blocks * self.device.info().multiprocessors;
        let plan = DownPlan::new(blocks, room.shared, (hc, n, rank), down.ty, inject.map(|m| m.ty));
        let codes = block_code(down.ty) | (inject.map_or(0, |m| block_code(m.ty)) << 16);
        let (down, inject) = (down.ptr, inject.map_or(null, |m| m.ptr));
        let types = down_ty | (inject_ty.unwrap_or(0) << 8);
        check_all_aligned("read", &[r_src, r_dst, own, peer_out, weights, xn, down, inject], 16)?;
        let args = Args::new()
            .ptr(r_src)
            .ptr(r_dst)
            .ptr(own)
            .ptr(peer_out)
            .ptr(peer_flags)
            .u32(token)
            .u32(n_peers)
            .u64(stride)
            .ptr(inj)
            .ptr(weights)
            .ptr(xn)
            .ptr(down)
            .ptr(inject)
            .ptr(partials)
            .u32(types | (hc << 16) | (plan.tiles << 24))
            .u32(n)
            .u32(rank)
            .f32(eps)
            .u32(rows)
            .u32(plan.code())
            .u32(plan.pitch)
            .u32(codes);
        let blocks = hc * (plan.tiles + u32::from(inject != null));
        // SAFETY: the argument list matches the ares_q4_read_down kernels (one per type of
        // `down`); the ranges are the caller's guarantee.
        unsafe { function.launch(stream, [blocks, 1, 1], [threads, 1, 1], plan.shared(), args) }
    }

    /// The second launch of a fused read: `lo = silu(down / hc)`, `gate = up
    /// @ lo`, the gated mean of the streams, written as quantized activations
    /// over `rows * n` values into `act` (the layout of
    /// `Kernels::quantize_activations`), and the inject values of the read
    /// into `inj` (`rows * hc` f32) when it is given. With `peers` the
    /// activations are written into every peer's memory as well and
    /// [`Q4Kernels::read_flags`] flags are set there.
    ///
    /// # Safety
    ///
    /// On the stream's device and alive until the launch has run: `xn`,
    /// and `partials` as [`Q4Kernels::read_down`] wrote them, `up`
    /// `hc * n` rows of `rank` values, `act` the bytes of the layout, 16-byte
    /// aligned. `peers.list` must be on the stream's device and alive until the launch has
    /// run; every peer's data and flags memory this device can write (a device it has peer
    /// access to, or mapped page-locked memory), of the same sizes, 16-byte aligned.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn read_up(
        &self,
        stream: &Stream,
        xn: DevicePtr,
        partials: DevicePtr,
        up: MixerMatrix,
        act: DevicePtr,
        inj: Option<DevicePtr>,
        peers: Option<Departures>,
        rows: u32,
        hc: u32,
        n: u32,
        rank: u32,
    ) -> Result<()> {
        let up_ty = up.code(rank)?;
        if !Self::reads_fused(hc, n, rank, &[]) || rows == 0 || rows > READ_MAX_ROWS {
            return Err(invalid("read", format!("{rows} rows, {hc} streams of {n}, rank {rank}")));
        }
        // A block per group of 32 values: as many on a multiprocessor as the groups need, each
        // with the shared memory that leaves it.
        let read = self.reads_of(up.ty)?;
        let wanted = (n / 32).div_ceil(self.device.info().multiprocessors);
        let room = self.room(Launch::Up, rows, read, READ_UP_THREADS, Some(wanted))?;
        let (unit_rows, ring, unit_bytes) = up_plan(up.ty, (hc, rank), rows, room.shared);
        let shared = up_fixed_bytes(hc, rank, rows) + ring * unit_bytes;
        let null = DevicePtr::NULL;
        let (list, n_peers, token) = peers.map_or((null, 0, 0), |p| (p.list, p.count, p.token));
        check_all_aligned("read", &[xn, up.ptr, act, list], 16)?;
        let args = Args::new()
            .ptr(xn)
            .ptr(partials)
            .ptr(up.ptr)
            .ptr(act)
            .ptr(inj.unwrap_or(null))
            .ptr(list)
            .u32(n_peers)
            .u32(token)
            .u32(up_ty)
            .u32(hc)
            .u32(n)
            .u32(rank)
            .u32(rows)
            .u32(unit_rows | (ring << 8) | (unit_bytes << 12))
            .u32(block_code(up.ty));
        // SAFETY: the argument list matches the ares_q4_read_up kernels (one per type of
        // `up`).
        unsafe {
            read.function(Launch::Up, rows).launch(
                stream,
                [n / 32, 1, 1],
                [READ_UP_THREADS, 1, 1],
                shared,
                args,
            )
        }
    }

    /// A fused read, [`Q4Kernels::read_down`] with a norm and then [`Q4Kernels::read_up`]
    /// with the same arguments (the write of the last half block, the norm and the products
    /// of `down` and `inject`, then those of `up`, the gated mean and its quantization), in one
    /// launch where one reader takes all three matrices (`up` of the type of `down`, or both
    /// of the float types): a grid of the first launch's blocks and the second's, which wait
    /// for the first ones (`kernels/q4_read_one.cuh`; the stream's counters,
    /// `Stream::counters`). Its results are the bits of the two launches. Other matrices, and
    /// a device where the one launch would run the first half on fewer blocks than its own
    /// launch or does not hold all blocks of the second half at once, take the two launches
    /// ([`Q4Kernels::reads_in_one_launch`]). Where it can run in one launch, it does so only
    /// where [`Q4Kernels::measure_read`] found that faster for steps of this many rows on the
    /// device ([`ReadChoice`]); unmeasured, it takes the two launches.
    ///
    /// # Safety
    ///
    /// The contracts of [`Q4Kernels::read_down`] and [`Q4Kernels::read_up`].
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn read(
        &self,
        stream: &Stream,
        src_dst: (DevicePtr, DevicePtr),
        write: Option<ReadWrite>,
        norm: (DevicePtr, DevicePtr, MixerMatrix, Option<MixerMatrix>),
        partials: DevicePtr,
        up: (MixerMatrix, DevicePtr, Option<DevicePtr>),
        peers: Option<Departures>,
        rows: u32,
        shape: (u32, u32, u32),
        eps: f32,
    ) -> Result<()> {
        // SAFETY: the caller's.
        unsafe {
            self.read_with(
                None, stream, src_dst, write, norm, partials, up, peers, rows, shape, eps,
            )
        }
    }

    /// [`Q4Kernels::read`] as `way` says where that can run, else in the two launches; `None` as
    /// chosen.
    ///
    /// # Safety
    ///
    /// As for [`Q4Kernels::read`].
    #[allow(clippy::too_many_arguments)]
    unsafe fn read_with(
        &self,
        way: Option<Way>,
        stream: &Stream,
        (r_src, r_dst): (DevicePtr, DevicePtr),
        write: Option<ReadWrite>,
        (weights, xn, down, inject): (DevicePtr, DevicePtr, MixerMatrix, Option<MixerMatrix>),
        partials: DevicePtr,
        (up, act, inj): (MixerMatrix, DevicePtr, Option<DevicePtr>),
        peers: Option<Departures>,
        rows: u32,
        (hc, n, rank): (u32, u32, u32),
        eps: f32,
    ) -> Result<()> {
        let two = || {
            // SAFETY: the caller's.
            unsafe {
                self.read_down(
                    stream,
                    r_src,
                    r_dst,
                    write,
                    Some((weights, xn, down, inject)),
                    partials,
                    rows,
                    hc,
                    n,
                    rank,
                    eps,
                )?;
                self.read_up(stream, xn, partials, up, act, inj, peers, rows, hc, n, rank)
            }
        };
        let types = (down.ty, inject.map(|m| m.ty), up.ty);
        let tiles = match way {
            None => self.chosen_tiles(rows, (hc, n, rank), types)?,
            Some(_) => None,
        };
        let one = match way {
            _ if tiles.is_some() => None,
            None => self.chosen_one_launch(rows, (hc, n, rank), types)?,
            Some(Way::One) => self.one_launch(rows, (hc, n, rank), types)?,
            Some(Way::Two) => None,
        };
        if tiles.is_none() && one.is_none() {
            return two();
        }
        if rows == 0 || rows > READ_MAX_ROWS {
            return Err(invalid("read", format!("{rows} rows of {hc} streams")));
        }
        let down_ty = down.code(hc * n)?;
        let inject_ty = inject.map(|m| m.code(hc * n)).transpose()?;
        let up_ty = up.code(rank)?;
        let groups = n / 32;
        let counters = stream.counters()?;
        let null = DevicePtr::NULL;
        let (own, write_inj, arrivals) = match write {
            Some(w) => (w.own.unwrap_or(null), w.inj, w.peers),
            None => (null, null, None),
        };
        // The peers' partials as the first launch takes them (`Q4Kernels::read_down`).
        let (peer_out, peer_flags, token, n_peers, stride) = match arrivals {
            Some(p) if p.count > 0 => {
                if !p.stride.is_multiple_of(16) && p.count > 1 {
                    return Err(invalid("read", format!("peers {} bytes apart", p.stride)));
                }
                (p.first.data, p.first.flags, p.first.token, p.count, p.stride)
            }
            _ => (null, null, 0, 0, 0),
        };
        let (list, n_peers_out, token_out) =
            peers.map_or((null, 0, 0), |p| (p.list, p.count, p.token));
        let codes = block_code(down.ty) | (inject.map_or(0, |m| block_code(m.ty)) << 16);
        let types = down_ty | (inject_ty.unwrap_or(0) << 8);
        let inject = inject.map_or(null, |m| m.ptr);
        check_all_aligned(
            "read",
            &[r_src, r_dst, own, peer_out, weights, xn, down.ptr, inject, up.ptr, act, list],
            16,
        )?;
        let args = Args::new()
            .ptr(r_src)
            .ptr(r_dst)
            .ptr(own)
            .ptr(peer_out)
            .ptr(peer_flags)
            .u32(token)
            .u32(n_peers)
            .u64(stride)
            .ptr(write_inj)
            .ptr(weights)
            .ptr(xn)
            .ptr(down.ptr)
            .ptr(inject)
            .ptr(partials);
        let up_code = block_code(up.ty) | (up_ty << 16);
        if let Some(tiles) = tiles {
            let of_stream = tiles.of_stream;
            let args = args
                .u32(types | (hc << 16) | (of_stream << 24))
                .u32(n)
                .u32(rank)
                .f32(eps)
                .u32(rows)
                .u32(codes)
                .ptr(up.ptr)
                .ptr(act)
                .ptr(inj.unwrap_or(null))
                .ptr(list)
                .u32(n_peers_out)
                .u32(token_out)
                .u32(up_code)
                .ptr(counters)
                .u32(tiles.ring);
            // The kernel has no norms for one row.
            let norms = if rows > 1 { rows } else { 0 };
            let blocks = hc * (norms + of_stream) + groups;
            // SAFETY: the argument list matches the ares_q4_read_tiles kernels (one per reader);
            // the counters are the stream's; the ranges are the caller's guarantee.
            return unsafe {
                let (threads, shared) = (tiles.threads, tiles.shared);
                tiles.function.launch(stream, [blocks, 1, 1], [threads, 1, 1], shared, args)
            };
        }
        let Some(OneLaunch {
            read,
            threads,
            plan,
            up_plan: (unit_rows, ring, unit_bytes),
            shared,
            down_blocks,
        }) = one
        else {
            return two();
        };
        let function = read.function(Launch::Both, rows);
        let args = args
            .u32(types | (hc << 16) | (plan.tiles << 24))
            .u32(n)
            .u32(rank)
            .f32(eps)
            .u32(rows)
            .u32(plan.code())
            .u32(plan.pitch)
            .u32(codes)
            .ptr(up.ptr)
            .ptr(act)
            .ptr(inj.unwrap_or(null))
            .ptr(list)
            .u32(n_peers_out)
            .u32(token_out)
            .u32(unit_rows | (ring << 8) | (unit_bytes << 12))
            .u32(up_code)
            .ptr(counters)
            .u32(down_blocks);
        // SAFETY: the argument list matches the ares_q4_read_one kernels (one per reader); the
        // counters are the stream's; the ranges are the caller's guarantee.
        unsafe {
            function.launch(stream, [down_blocks + groups, 1, 1], [threads, 1, 1], shared, args)
        }
    }

    /// Whether [`Q4Kernels::read`] reads a mixer of these matrices (`down`, `inject`, `up`)
    /// in one launch on this device for `rows` rows, else in the two launches: where it can
    /// ([`Q4Kernels::can_read_in_one_launch`]) and the device's choice for the mixers' shape
    /// says so ([`Q4Kernels::measure_read`]). Errors as the read does for sizes and types it
    /// does not take.
    pub fn reads_in_one_launch(
        &self,
        rows: u32,
        shape: (u32, u32, u32),
        matrices: (GgmlType, Option<GgmlType>, GgmlType),
    ) -> Result<bool> {
        Ok(self.chosen_one_launch(rows, shape, matrices)?.is_some())
    }

    /// Whether [`Q4Kernels::read`] can read a mixer of these matrices in one launch on this
    /// device for `rows` rows (`Q4Kernels::one_launch` has the rules), whether or not it is
    /// chosen. Errors as the read does for sizes and types it does not take.
    pub fn can_read_in_one_launch(
        &self,
        rows: u32,
        shape: (u32, u32, u32),
        matrices: (GgmlType, Option<GgmlType>, GgmlType),
    ) -> Result<bool> {
        Ok(self.one_launch(rows, shape, matrices)?.is_some())
    }

    /// Whether [`Q4Kernels::read`] can read a mixer of these matrices on the tensor cores of this
    /// device at every number of rows (`Q4Kernels::tiles` has the rules), whether or not it is
    /// chosen. One row and `READ_MAX_ROWS` need the most shared memory, the one for its normed
    /// stream, the others for their low-rank values, and either may be what does not fit.
    pub fn can_read_in_tiles(
        &self,
        shape: (u32, u32, u32),
        matrices: (GgmlType, Option<GgmlType>, GgmlType),
    ) -> Result<bool> {
        Ok(self.tiles(1, shape, matrices)?.is_some()
            && self.tiles(READ_MAX_ROWS, shape, matrices)?.is_some())
    }

    /// The read on the tensor cores where it can run and is chosen.
    fn chosen_tiles(
        &self,
        rows: u32,
        (hc, n, rank): (u32, u32, u32),
        (down, inject, up): (GgmlType, Option<GgmlType>, GgmlType),
    ) -> Result<Option<Tiles<'_>>> {
        let shape = MixerReadShape { hc, n, rank, down, inject, up };
        if !self.read_choice(&shape).tiles {
            return Ok(None);
        }
        self.tiles(rows, (hc, n, rank), (down, inject, up))
    }

    /// How a read runs on the tensor cores (`kernels/q4_read_tiles.cuh`), or `None` where it
    /// cannot for this many rows: `down` and `up` are of [`TILES_TYPE`]; the streams are 2048 to
    /// 4096 values, a multiple of 256, and the rank a multiple of 32; and a part of a block's
    /// weights fits the shared memory it is to have. Errors for sizes and types no read takes.
    fn tiles(
        &self,
        rows: u32,
        (hc, n, rank): (u32, u32, u32),
        (down, inject, up): (GgmlType, Option<GgmlType>, GgmlType),
    ) -> Result<Option<Tiles<'_>>> {
        let threads = read_block("read", n)?;
        matrix_code(down, hc * n)?;
        if let Some(inject) = inject {
            matrix_code(inject, hc * n)?;
        }
        matrix_code(up, rank)?;
        let wide = n.is_multiple_of(256) && (2048..=READ_MAX_VALUES).contains(&n);
        let own = down == TILES_TYPE && up == TILES_TYPE;
        let Some(functions) = self.tiles.as_ref().filter(|_| own && wide) else {
            return Ok(None);
        };
        let function = &functions[usize::from(rows != 1)];
        if !Self::reads_wide(hc, n, rank) || threads > function.max_threads()? {
            return Ok(None);
        }
        // A stream in parts of whole blocks.
        let part = n / READ_TILE_PARTS;
        let types = [Some(down), inject].into_iter().flatten();
        if types.clone().any(|ty| !part.is_multiple_of(ty.block_values())) {
            return Ok(None);
        }
        // Two blocks a multiprocessor where so many hold the second group at once, each with more of
        // its weights on their way, else three (or those its registers hold): on an RTX 3060 with
        // two, the second group ran in two waves and a read took a fifth longer. What a block has
        // room for: the parts of a tile of `down`, or low-rank values and the rows of `up` of some
        // streams, that are on their way while it waits.
        let of_stream = rank.div_ceil(READ_TILE_ROWS) + u32::from(inject.is_some());
        let blocks = match 2 * self.device.info().multiprocessors >= hc * of_stream {
            true => 2,
            false => 3,
        };
        let room = self.tile_room(rows == 1, function, threads, blocks)?;
        let pitch = |bytes: u64| ((bytes + 30) & !15) as u32;
        let part_bytes = types
            .map(|ty| ty.bytes_for(u64::from(part)).map_or(u32::MAX, pitch))
            .max()
            .unwrap_or(u32::MAX)
            .saturating_mul(READ_TILE_ROWS);
        let stream_bytes = up.bytes_for(32 * u64::from(rank)).map_or(u32::MAX, pitch);
        let low_rank = rows * 4 * rank;
        // One row's blocks norm its stream themselves, into shared memory.
        let normed = if rows == 1 { 2 * n } else { 0 };
        let ring_down = (room.shared.saturating_sub(normed) / part_bytes).min(READ_TILE_PARTS);
        let ring_up = (room.shared.saturating_sub(low_rank) / stream_bytes).min(hc);
        if ring_down == 0 || ring_up == 0 {
            return Ok(None);
        }
        let shared = (ring_down * part_bytes + normed)
            .max(low_rank + ring_up * stream_bytes)
            // The sums of the warps, and the gated values.
            .max(threads / 32 * READ_TILE_ROWS * 8 * 4)
            .max(rows * hc * 32 * 4);
        let ring = ring_up | (ring_down << 8);
        Ok(Some(Tiles { function, threads, shared, ring, of_stream }))
    }

    /// [`Room::of`] for `blocks` blocks of a read on the tensor cores, remembered.
    fn tile_room(&self, one: bool, function: &Function, threads: u32, blocks: u32) -> Result<Room> {
        let key = (one, threads, blocks);
        let mut rooms = self.tile_rooms.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((_, room)) = rooms.iter().find(|(k, _)| *k == key) {
            return Ok(*room);
        }
        let room = Room::of(function, &self.device, threads, Some(blocks))?;
        rooms.push((key, room));
        Ok(room)
    }

    /// The one launch where it can run and is chosen for steps of `rows` rows.
    fn chosen_one_launch(
        &self,
        rows: u32,
        (hc, n, rank): (u32, u32, u32),
        (down, inject, up): (GgmlType, Option<GgmlType>, GgmlType),
    ) -> Result<Option<OneLaunch<'_>>> {
        let one = self.one_launch(rows, (hc, n, rank), (down, inject, up))?;
        let shape = MixerReadShape { hc, n, rank, down, inject, up };
        Ok(one.filter(|_| self.read_choice(&shape).one_launch[read_rows_index(rows)]))
    }

    /// How [`Q4Kernels::read`] reads mixers of `shape` on this device: what
    /// [`Q4Kernels::measure_read`] or [`Q4Kernels::keep_read_choice`] chose, else
    /// [`ReadChoice::DEFAULT`] (the two launches).
    pub fn read_choice(&self, shape: &MixerReadShape) -> ReadChoice {
        let choices = self.read_choices.lock().unwrap_or_else(|e| e.into_inner());
        choices.iter().find(|(s, _)| s == shape).map_or(ReadChoice::DEFAULT, |(_, c)| *c)
    }

    /// Reads mixers of `shape` as `choice` says from now on (a test or a bench that compares
    /// the launches; a loader measures, [`Q4Kernels::measure_read`]).
    pub fn keep_read_choice(&self, shape: &MixerReadShape, choice: ReadChoice) {
        let mut choices = self.read_choices.lock().unwrap_or_else(|e| e.into_inner());
        choices.retain(|(s, _)| s != shape);
        choices.push((*shape, choice));
    }

    /// Decides how the reads of `shape` run on this device and keeps it
    /// ([`Q4Kernels::read_choice`]).
    ///
    /// On the tensor cores where they can ([`Q4Kernels::can_read_in_tiles`]) and with `f16`
    /// (every weight of the mixers is one f16 holds, `WeightRange`). That is a rule and no
    /// measurement: it rounds otherwise than the launches on the CUDA cores, and two loads of a
    /// model give the same bits. It was faster at every number of rows on Ampere, Ada and Blackwell
    /// (`docs/dev/experiments/blackwell.md`, "The mixers after it").
    ///
    /// Else in one launch or in the two, which give the same bits, as the probe finds it faster for
    /// steps of 1, 2, 4 and 8 rows ([`READ_ROWS`]), where it can run in one. That depends on the
    /// device and the types, not only on what the rules of the one launch can see: on the RTX 4070
    /// the one launch for one row is 1.5 us faster for Q8_0 and 1.8 us for BF16 but a tie for
    /// Q4_K and Q5_K (and 1 us slower for them where L2 holds part of the matrices), while the RTX
    /// 3060 is 1 to 3 us faster in each (`docs/dev/experiments/qwen4-35b.md`, "The stream mixers'
    /// read in one launch"). A shape that cannot run in one launch at any row count is kept
    /// without a probe. An error of the probe (as one that finds no memory) leaves the choice as
    /// it was.
    pub fn measure_read(&self, shape: &MixerReadShape, f16: bool) -> Result<ReadChoice> {
        let MixerReadShape { hc, n, rank, down, inject, up } = *shape;
        let tiles = f16 && self.can_read_in_tiles((hc, n, rank), (down, inject, up))?;
        let mut choice = ReadChoice { tiles, measured: true, ..ReadChoice::DEFAULT };
        if !tiles {
            choice.us = self.time_read(shape)?;
            choice.one_launch = choice.us.map(|[two, one]| one > 0.0 && one < two);
        }
        self.keep_read_choice(shape, choice);
        Ok(choice)
    }

    /// Microseconds of a read of `shape` in two launches and in one, for steps of 1, 2, 4 and 8
    /// rows ([`READ_ROWS`]; both 0 where the two launches are the only way).
    ///
    /// The probe reads copies of a mixer of random bytes of the shape's types, together twice
    /// the device's L2 cache (72 MB on the RTX 4070), one after another, so that each read
    /// finds its matrices in memory as a model's step does; each way in bursts of
    /// back-to-back reads, [`READ_PROBE_ROUNDS`] times after one that is not timed, the
    /// fastest burst counting. It frees its memory when it ends and takes some tens of
    /// milliseconds.
    pub fn time_read(&self, shape: &MixerReadShape) -> Result<[[f32; 2]; 4]> {
        let MixerReadShape { hc, n, rank, down, inject, up } = *shape;
        let mut one = [false; 4];
        for (can, rows) in one.iter_mut().zip(READ_ROWS) {
            *can = self.one_launch(rows, (hc, n, rank), (down, inject, up))?.is_some();
        }
        let mut us = [[0.0; 2]; 4];
        if !one.contains(&true) {
            return Ok(us);
        }
        let probe = ReadProbe::new(&self.device, shape)?;
        for ((us, one), rows) in us.iter_mut().zip(one).zip(READ_ROWS) {
            if one {
                *us = probe.time(self, rows)?;
            }
        }
        Ok(us)
    }

    /// Every choice of [`Q4Kernels::measure_read`] and [`Q4Kernels::keep_read_choice`].
    pub fn read_choices(&self) -> Vec<(MixerReadShape, ReadChoice)> {
        self.read_choices.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    /// How [`Q4Kernels::read`] runs in one launch, or `None` for the two launches. One launch
    /// only where all of these hold:
    ///
    /// - the reader the first launch takes is the one `up`'s type takes;
    /// - the first launch's blocks are wide enough for the second's (streams of at least 2048
    ///   values);
    /// - the first half keeps as many blocks on a multiprocessor as its own launch: the one
    ///   launch's registers are those of its larger half, capped for one row at what the first
    ///   launch takes on Ampere and Ada (`kernels/q4_read_one.cuh`), and where the first launch
    ///   takes fewer (Blackwell's take 48 to 69, the one launch 80) the first half would read
    ///   `down` on fewer blocks than the first launch does;
    /// - the device holds all blocks of the second half at once: they wait for the first's, so
    ///   a second wave of them costs more than the launch it saves (the RTX 3060's 28
    ///   multiprocessors hold 56 blocks of eight rows, of 64 for streams of 2048);
    /// - the card is NVIDIA's. The second half's blocks spin until the first half's are done,
    ///   which ends only if a block starts no later than one with a higher number. NVIDIA's
    ///   cards do that, HIP promises no order between the blocks of a launch, and no AMD card
    ///   has shown it: a wrong guess hangs the card. `ARES_TEST_HIP_READ_ONE=1` tries it there.
    ///
    /// Errors as the two launches do.
    fn one_launch(
        &self,
        rows: u32,
        (hc, n, rank): (u32, u32, u32),
        (down, inject, up): (GgmlType, Option<GgmlType>, GgmlType),
    ) -> Result<Option<OneLaunch<'_>>> {
        let threads = read_block("read", n)?;
        if hc == 0 || hc > READ_MAX_STREAMS || rows == 0 || rows > READ_MAX_ROWS {
            return Err(invalid("read", format!("{rows} rows of {hc} streams")));
        }
        if !Self::reads_fused(hc, n, rank, &[]) {
            return Err(invalid("read", format!("{hc} streams of {n}, rank {rank}")));
        }
        matrix_code(down, hc * n)?;
        if let Some(inject) = inject {
            matrix_code(inject, hc * n)?;
        }
        matrix_code(up, rank)?;
        if self.device.info().gfx.is_some()
            && std::env::var_os("ARES_TEST_HIP_READ_ONE").is_none_or(|v| v != "1")
        {
            return Ok(None);
        }
        let mut read = self.reads_of(down)?;
        if threads > read.max_threads {
            read = &self.read_any;
        }
        let same = read.suffix == self.reads_of(up)?.suffix;
        let wide = (READ_UP_THREADS..=read.both_max_threads).contains(&threads);
        if !same || !wide {
            return Ok(None);
        }
        let room = self.room(Launch::Both, rows, read, threads, None)?;
        if room.blocks < self.room(Launch::Down, rows, read, threads, None)?.blocks {
            return Ok(None);
        }
        // The first half's blocks as many as the device keeps at once, cut as the first launch
        // cuts its own; the second half's, a block per group of 32 values, start as they end.
        let multiprocessors = self.device.info().multiprocessors;
        let resident = room.blocks * multiprocessors;
        let plan = DownPlan::new(resident, room.shared, (hc, n, rank), down, inject);
        let up_plan = up_plan(up, (hc, rank), rows, room.shared);
        let shared = plan.shared().max(up_fixed_bytes(hc, rank, rows) + up_plan.1 * up_plan.2);
        let fit = if shared > room.shared {
            read.function(Launch::Both, rows).blocks_per_multiprocessor(threads, shared)?
                * multiprocessors
        } else {
            resident
        };
        if fit < n / 32 {
            return Ok(None);
        }
        let down_blocks = hc * (plan.tiles + u32::from(inject.is_some()));
        Ok(Some(OneLaunch { read, threads, plan, up_plan, shared, down_blocks }))
    }

    /// The worker's side of an exchange between two devices, either half or
    /// both, in one launch:
    ///
    /// - `push` (`(a, b, s, to)`): writes `a[row] + b[row] * sigmoid(s[row])`
    ///   (`rows * n` f32; a missing `a` or `b` is zero, a missing `s` a factor
    ///   of 1) into the peer's memory and sets a flag per row there.
    /// - `wait` (`(flags, n_flags, token)`): then waits until that many of
    ///   this device's flags hold the token.
    /// - `gate` (`(inp, m, s_out)`): then `s_out[row] = inp . m[row]`, the
    ///   scalar gate of the shared expert from the mixed input that arrived.
    /// - `zero`: then clears `rows * n` f32.
    ///
    /// # Safety
    ///
    /// Every pointer on the stream's device (the departure in memory of a
    /// device it has peer access to), of the sizes above, 16-byte aligned,
    /// alive until the launch has run.
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    pub unsafe fn swap(
        &self,
        stream: &Stream,
        push: Option<(Option<DevicePtr>, Option<DevicePtr>, Option<DevicePtr>, Departure)>,
        wait: Option<(DevicePtr, u32, u32)>,
        gate: Option<(DevicePtr, DevicePtr, DevicePtr)>,
        zero: Option<DevicePtr>,
        rows: u32,
        n: u32,
    ) -> Result<()> {
        let threads = row_block("swap", n)?;
        if rows == 0 || (push.is_none() && wait.is_none()) {
            return Ok(());
        }
        let null = DevicePtr::NULL;
        let (a, b, s, to) = match push {
            Some((a, b, s, to)) => {
                (a.unwrap_or(null), b.unwrap_or(null), s.unwrap_or(null), Some(to))
            }
            None => (null, null, null, None),
        };
        let (peer_dst, peer_flags, token_out) =
            to.map_or((null, null, 0), |d| (d.data, d.flags, d.token));
        let (own_flags, n_flags, token_in) = wait.unwrap_or((null, 0, 0));
        let (inp, m, s_out) = gate.unwrap_or((null, null, null));
        check_all_aligned("swap", &[a, b, peer_dst, inp, m, zero.unwrap_or(null)], 16)?;
        let args = Args::new()
            .ptr(a)
            .ptr(b)
            .ptr(s)
            .ptr(peer_dst)
            .ptr(peer_flags)
            .u32(token_out)
            .ptr(own_flags)
            .u32(n_flags)
            .u32(token_in)
            .ptr(inp)
            .ptr(m)
            .ptr(s_out)
            .ptr(zero.unwrap_or(null))
            .u32(rows)
            .u32(n);
        // SAFETY: the argument list matches ares_q4_swap.
        unsafe { self.swap.launch(stream, [rows, 1, 1], [threads, 1, 1], 0, args) }
    }

    /// Cuts the route record of a layer into this device's record (`own`) and
    /// one per peer, which is written into the peer's memory and announced by
    /// the first of its flags: the groups of experts whose byte in `owner` (one
    /// per expert) is `k + 1` go to peer `k`, those whose byte is 0 stay. `zero`,
    /// when given, is cleared first (`(buffer, f32 values)`): the buffer this
    /// device's experts add to.
    ///
    /// # Safety
    ///
    /// `record` and `own` must be records for `cap` pairs (`rows * top_k`)
    /// on the stream's device, `owner` a byte per expert of the layer, `peers.list` on the
    /// stream's device, and each peer's a record of the same size in memory this device can
    /// write, and its flag.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn route_split(
        &self,
        stream: &Stream,
        record: DevicePtr,
        owner: DevicePtr,
        own: DevicePtr,
        peers: Departures,
        zero: Option<(DevicePtr, u32)>,
        cap: u32,
    ) -> Result<()> {
        let (zero, zero_values) = zero.unwrap_or((DevicePtr::NULL, 0));
        check_all_aligned("route split", &[record, own, peers.list, zero], 16)?;
        let args = Args::new()
            .ptr(record)
            .ptr(owner)
            .ptr(own)
            .ptr(peers.list)
            .u32(peers.count)
            .u32(peers.token)
            .ptr(zero)
            .u32(zero_values)
            .u32(cap);
        // SAFETY: the argument list matches ares_q4_route_split.
        unsafe { self.route_split.launch(stream, [1, 1, 1], [256, 1, 1], 0, args) }
    }

    /// Waits for the record the peer's [`Q4Kernels::route_split`] writes into
    /// `arrival.data`, then gives every group its slot from `slot_table`
    /// (this device's table of the layer) and counts the missing ones.
    ///
    /// # Safety
    ///
    /// `arrival.data` must be a record for `cap` pairs on the stream's
    /// device, `slot_table` an `i32` per expert, `arrival.flags` one flag.
    pub unsafe fn route_recv(
        &self,
        stream: &Stream,
        arrival: Arrival,
        slot_table: DevicePtr,
        cap: u32,
    ) -> Result<()> {
        check_all_aligned("route record", &[arrival.data, slot_table], 4)?;
        let args = Args::new()
            .ptr(arrival.data)
            .ptr(slot_table)
            .ptr(arrival.flags)
            .u32(arrival.token)
            .u32(cap);
        // SAFETY: the argument list matches ares_q4_route_recv.
        unsafe { self.route_recv.launch(stream, [1, 1, 1], [32, 1, 1], 0, args) }
    }

    /// The host route of an exchange, for devices without peer access: a peer's kernels write
    /// into page-locked host memory (`from`: the data, `n_flags` flags and the exchange's
    /// token), and this launch carries it to where this device's kernels wait for it (`to`:
    /// `bytes` of data and as many flags, in this device's memory). It waits until the flags
    /// hold the token, copies the bytes and then sets the flags at `to` to the values it found,
    /// so that the kernel behind it on the stream finds them as if the peer had written there.
    /// A relay whose flags never come copies and sets nothing.
    ///
    /// # Safety
    ///
    /// `from` must be page-locked host memory mapped for this device (data of `bytes` bytes
    /// and `n_flags` flags), `to` this device's memory of the same sizes, both 16-byte aligned,
    /// alive until the launch has run.
    pub unsafe fn relay(
        &self,
        stream: &Stream,
        from: Arrival,
        to: Departure,
        n_flags: u32,
        bytes: u64,
    ) -> Result<()> {
        if !bytes.is_multiple_of(16) {
            return Err(invalid("relay", format!("{bytes} bytes (a multiple of 16)")));
        }
        check_all_aligned("relay", &[from.data, to.data], 16)?;
        check_all_aligned("relay flags", &[from.flags, to.flags], 4)?;
        let launch = |blocks: u32, bytes: u64, flags: DevicePtr| {
            let args = Args::new()
                .ptr(from.data)
                .ptr(from.flags)
                .ptr(to.data)
                .ptr(flags)
                .u32(n_flags)
                .u32(from.token)
                .u64(bytes);
            // SAFETY: the argument list matches ares_q4_relay; the ranges are the caller's.
            unsafe { self.relay.launch(stream, [blocks, 1, 1], [RELAY_THREADS, 1, 1], 0, args) }
        };
        // A block reads a few kilobytes at a time over the link; a large relay (the rows of a
        // wide step) copies with many blocks and sets the flags in a launch of its own, after
        // every block has copied.
        let blocks = bytes.div_ceil(RELAY_BLOCK_BYTES).clamp(1, u64::from(RELAY_MAX_BLOCKS)) as u32;
        if blocks == 1 {
            return launch(1, bytes, to.flags);
        }
        launch(blocks, bytes, DevicePtr::NULL)?;
        launch(1, 0, to.flags)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The budget of a row is at most [`SELECT_MAX_PICKS`] blocks: the selection keeps its picks
    /// in a list of `top_k / block + 2` words sized by that (#236). Past it the list would
    /// overflow, so the shape is refused; this also narrows the cells of a budget in small
    /// blocks (blocks of 1 take at most 4096 cells).
    #[test]
    fn the_indexer_budget_is_at_most_the_selections_picks() {
        let shape = IndexerShape { n_head: 4, key_dim: 128, block: 4, top_k: 2048, rope_dim: 64 };
        assert!(shape.check().is_ok());
        for block in [1, 2, 4] {
            let most = SELECT_MAX_PICKS * block;
            assert!(IndexerShape { block, top_k: most, ..shape }.check().is_ok(), "{block}");
            let past = IndexerShape { block, top_k: most + block, ..shape }.check();
            let error = past.unwrap_err().to_string();
            assert!(error.contains("at most 4096 blocks"), "{error}");
        }
        assert!(IndexerShape { top_k: 0, ..shape }.check().is_err());
        assert!(IndexerShape { top_k: 2046, ..shape }.check().is_err());
    }

    /// The indexer takes the widths a configuration may give (#254): the 35B's 4 heads of 128,
    /// transformers' dense default of 16 heads of 256, up to 8192 query values a row; wider keys
    /// or more values than the scores stage are refused by name.
    #[test]
    fn the_indexer_takes_any_width_up_to_its_staged_queries() {
        let shape = IndexerShape { n_head: 4, key_dim: 128, block: 4, top_k: 2048, rope_dim: 64 };
        for (n_head, key_dim) in [(4, 128), (16, 256), (1, 32), (32, 256), (255, 32), (64, 128)] {
            let wide = IndexerShape { n_head, key_dim, rope_dim: key_dim.min(64), ..shape };
            assert!(wide.check().is_ok(), "{n_head}x{key_dim}");
        }
        for (n_head, key_dim) in [(0, 128), (33, 256), (256, 32), (4, 288), (4, 0), (4, 100)] {
            let error = IndexerShape { n_head, key_dim, ..shape }.check().unwrap_err().to_string();
            assert!(error.contains("indexer shape"), "{n_head}x{key_dim}: {error}");
        }
    }

    #[test]
    fn a_stage_row_holds_its_run_of_blocks_wherever_it_begins() {
        // Q8_0: 2048 values are 64 blocks of 34 bytes, one more where a stream begins inside
        // a block, rounded up to 16 bytes, and 16 for where the run begins in its first 16.
        assert_eq!(
            stage_pitch(GgmlType::Q8_0, 2048),
            (65 * 34usize).next_multiple_of(16) as u32 + 16
        );
        assert_eq!(stage_pitch(GgmlType::BF16, 2560), 2561 * 2 / 16 * 16 + 16 + 16);
        assert_eq!(block_code(GgmlType::Q8_0), 32 | (34 << 8));
        // 256 values are written as 0 in the byte, which the kernels read as 256.
        assert_eq!(block_code(GgmlType::Q6_K), 210 << 8);
        assert_eq!(block_code(GgmlType::F32), 1 | (4 << 8));
        for ty in ALL_TYPES.into_iter().filter(|t| t.is_weight()) {
            assert!(block_of(ty).1 < 256, "{ty}: a block's bytes fit a byte");
        }
    }

    #[test]
    fn the_first_launch_is_cut_into_the_blocks_the_device_keeps_and_its_tiles_fit_shared_memory() {
        // The 35B's mixers on 46 multiprocessors, three blocks on each, 32 KiB each.
        let plan =
            DownPlan::new(138, 32 << 10, (4, 2048, 256), GgmlType::Q8_0, Some(GgmlType::Q8_0));
        assert_eq!(plan.tiles, 32);
        assert_eq!(plan.tile_rows, 8);
        assert_eq!(4 * (plan.tiles + 1), 132, "the blocks, with inject's tile per stream");
        // A tile's eight rows fit at once: one stage of eight.
        assert_eq!((plan.stage_rows, plan.ring), (8, 1));
        assert!(plan.shared() <= 32 << 10);
        // Flash-Next's BF16 mixers with room for three rows of a tile of 30: one stage of three.
        let plan =
            DownPlan::new(46, 16 << 10, (4, 2560, 320), GgmlType::BF16, Some(GgmlType::BF16));
        assert_eq!((plan.tiles, plan.tile_rows), (11, 30));
        assert_eq!((plan.stage_rows, plan.ring), (3, 1));
        assert!(plan.shared() <= 16 << 10);
        // With room for 17 rows, two stages of eight.
        let plan =
            DownPlan::new(46, 88 << 10, (4, 2560, 320), GgmlType::BF16, Some(GgmlType::BF16));
        assert_eq!((plan.stage_rows, plan.ring), (8, 2));
        // Every row of `down` is in a tile, and the kernel's fields hold the plan.
        for (blocks, rank) in [(1, 1024), (500, 1024), (92, 260), (7, 4)] {
            let plan = DownPlan::new(blocks, 48 << 10, (4, 2048, rank), GgmlType::Q4_K, None);
            assert!(plan.tiles * plan.tile_rows >= rank && plan.tiles <= 255, "{blocks} {rank}");
            assert!(plan.stage_rows <= READ_STAGE_ROWS && plan.ring <= READ_MAX_RING);
            assert_eq!(plan.code() & 0xffff, plan.tile_rows);
        }
    }

    #[test]
    fn the_second_launch_stages_whole_rows_of_one_stream() {
        // Q8_0 rows of 256 values: 32 rows of a stream in a unit, all four streams at once.
        let (rows, ring, bytes) = up_plan(GgmlType::Q8_0, (4, 256), 1, 48 << 10);
        assert_eq!((rows, ring), (32, 4));
        assert_eq!(bytes, (32 * 272u32).next_multiple_of(16) + 16);
        // BF16 rows of 320 values are 640 bytes: 16 rows a unit, as many units as fit.
        let (rows, ring, bytes) = up_plan(GgmlType::BF16, (4, 320), 8, 40 << 10);
        assert_eq!(rows, 16);
        assert!(up_fixed_bytes(4, 320, 8) + ring * bytes <= 40 << 10 || ring == 1);
        // F32 rows of 1024 values: a unit of two rows, one on its way when nothing more fits.
        assert_eq!(up_plan(GgmlType::F32, (8, 1024), 8, 0), (2, 1, 2 * 4096 + 16));
    }
}
