//! The exact state of one `deepseek41` sequence, its layout, and its
//! checkpoint bytes.
//!
//! A sequence has two kinds of persistent state (see
//! `docs/dev/architecture/sequence-state.md` and `NOTES-ds4-memory.md`):
//!
//! - **Per slot**: the raw sliding-window K/V of every layer (128 cells of
//!   `head_dim` values in the model; `attention.sliding_window` here), the
//!   incomplete compressor inputs of the source layers (`pending_x`; one row of
//!   `n_embd` values only for ratio 2, none for ratio 1), the newest compressed
//!   token ids that Engram hashes (`ngram_size - 1`) and the raw tokens of the
//!   sliding window. This is what an Ares checkpoint keeps in the slot extent
//!   and the host bytes (`blocks/slots.rs`).
//! - **Per source layer**: the compressed K/V cells and their indexer keys.
//!   Only `attention.kv_source_layers` own them (layers 2, 8, 14 and 20 in the
//!   real model); later layers read the cells of the latest source at or
//!   before them (`attention.kv_source_of`), so layers 20 through 39 share
//!   layer 20's. These live in the prompt-cache pages in the engine; this
//!   module keeps them in a full exact state for checkpoints, oracles and
//!   tests.
//!
//! The indexer's per-row top-k cells and candidate block mask are not part of
//! this state: they are scratch recomputed from the row's query and the stored
//! indexer keys, and the candidate mask of one token is reused only by later
//! layers of that same token.
//!
//! The standalone [`SequenceState::save`] format has a fixed header with a
//! magic, a format version, the geometry, region sizes, a configuration tag
//! and a SHA-256 checksum. [`SlotState::save_checkpoint`] and
//! [`SlotState::restore_checkpoint`] give the raw bytes of an Ares checkpoint:
//! one fixed extent laid out at 64-byte boundaries exactly like
//! `blocks::slots::SlotLayout`, and a fixed host block with its own versioned
//! header and checksum.

use sha2::{Digest, Sha256};

use crate::deepseek41::config::Config;

/// Magic at the start of a standalone saved sequence state.
pub const STATE_MAGIC: [u8; 8] = *b"DS4STATE";
/// Version of the standalone saved sequence state.
pub const STATE_VERSION: u32 = 1;
/// Fixed header size of a standalone saved sequence state, in bytes.
pub const STATE_HEADER_BYTES: u64 = 192;
/// Alignment of the regions of a checkpoint slot extent, as in
/// `blocks::slots::SlotLayout`.
pub const EXTENT_ALIGNMENT: u64 = 64;
/// Magic at the start of the host bytes of a checkpoint.
pub const CHECKPOINT_HOST_MAGIC: [u8; 4] = *b"DS4H";
/// Version of the host bytes of a checkpoint.
pub const CHECKPOINT_HOST_VERSION: u32 = 1;
/// Fixed header size of the host bytes of a checkpoint, in bytes.
pub const CHECKPOINT_HOST_HEADER_BYTES: u64 = 128;

const STATE_HEADER: usize = 192;
const STATE_CHECKSUM_AT: usize = 160;
const STATE_TAG_AT: usize = 128;

const STATE_OFF_VERSION: usize = 8;
const STATE_OFF_HEADER_BYTES: usize = 12;
const STATE_OFF_FLAGS: usize = 16;
const STATE_OFF_RESERVED: usize = 20;
const STATE_OFF_TOTAL_BYTES: usize = 24;
const STATE_OFF_PAYLOAD_BYTES: usize = 32;
const STATE_OFF_POSITION: usize = 40;
const STATE_OFF_N_LAYER: usize = 48;
const STATE_OFF_N_EMBD: usize = 52;
const STATE_OFF_HEAD_DIM: usize = 56;
const STATE_OFF_INDEX_DIM: usize = 60;
const STATE_OFF_WINDOW_CELLS: usize = 64;
const STATE_OFF_NGRAM_KEEP: usize = 68;
const STATE_OFF_N_SOURCE: usize = 72;
const STATE_OFF_RECENT_LEN: usize = 76;
const STATE_OFF_WINDOW_TOKENS_LEN: usize = 80;
const STATE_OFF_RESERVED_2: usize = 84;
const STATE_OFF_COMPRESSED_BYTES: usize = 88;
const STATE_OFF_INDEX_KEYS_BYTES: usize = 96;
const STATE_OFF_WINDOWS_BYTES: usize = 104;
const STATE_OFF_PENDING_BYTES: usize = 112;
const STATE_OFF_TOKEN_BYTES: usize = 120;

const HOST_HEADER: usize = 128;
const HOST_OFF_VERSION: usize = 4;
const HOST_OFF_BYTES: usize = 8;
const HOST_OFF_FLAGS: usize = 12;
const HOST_OFF_POSITION: usize = 16;
const HOST_OFF_RECENT_LEN: usize = 24;
const HOST_OFF_WINDOW_TOKENS_LEN: usize = 28;
const HOST_OFF_RECENT_SLOTS: usize = 32;
const HOST_OFF_WINDOW_SLOTS: usize = 36;
const HOST_OFF_RESERVED: usize = 40;
const HOST_TAG_AT: usize = 48;
const HOST_CHECKSUM_AT: usize = 80;
const HOST_OFF_RESERVED_2: usize = 112;

/// Why a sequence state, its configuration or its bytes are not valid.
#[derive(Debug, PartialEq, Eq, thiserror::Error)]
pub enum StateError {
    /// A part of the state, the configuration or the layout does not agree
    /// with the rest.
    #[error("sequence state: {what}")]
    Inconsistent {
        /// What does not agree.
        what: String,
    },
    /// The input ends before the bytes its header or layout needs.
    #[error("truncated sequence state: need {need} bytes, got {got}")]
    Truncated {
        /// Bytes needed.
        need: usize,
        /// Bytes present.
        got: usize,
    },
    /// The input has more bytes than its header or layout expects.
    #[error("sequence state is {got} bytes, expected {expected}")]
    Length {
        /// Bytes expected.
        expected: usize,
        /// Bytes present.
        got: usize,
    },
    /// The input does not start with the format's magic bytes.
    #[error("the sequence state has the wrong magic")]
    Magic,
    /// The input has a format version this module does not read.
    #[error("sequence state version {found}, expected {expected}")]
    Version {
        /// Version found in the bytes.
        found: u32,
        /// Version this module writes.
        expected: u32,
    },
    /// A size, count, flag or reserved field of a header is wrong.
    #[error("sequence state header: {what}")]
    Header {
        /// What is wrong.
        what: String,
    },
    /// The bytes were written for another model configuration.
    #[error("sequence state configuration: {what}")]
    Config {
        /// What differs.
        what: String,
    },
    /// A geometry field of the bytes does not match the configuration.
    #[error("sequence state geometry: {what}")]
    Geometry {
        /// What differs.
        what: String,
    },
    /// The checksum over the bytes does not match.
    #[error("the sequence state checksum does not match")]
    Checksum,
}

/// The result type of this module.
pub type StateResult<T> = std::result::Result<T, StateError>;

fn inconsistent(what: impl Into<String>) -> StateError {
    StateError::Inconsistent { what: what.into() }
}

fn header_error(what: impl Into<String>) -> StateError {
    StateError::Header { what: what.into() }
}

fn geometry_error(what: impl Into<String>) -> StateError {
    StateError::Geometry { what: what.into() }
}

/// A contiguous range of bytes: an offset from the start of the buffer the
/// layout describes and its length.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Region {
    /// Offset in bytes.
    pub offset: u64,
    /// Bytes in the region.
    pub bytes: u64,
}

impl Region {
    /// The offset after the region.
    pub const fn end(&self) -> u64 {
        self.offset + self.bytes
    }
}

/// Where one source layer's compressed K/V, indexer keys and partial
/// compression input lie in the standalone saved state.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SourceStateLayout {
    /// The source layer.
    pub layer: usize,
    /// Its compression ratio (1 or 2).
    pub ratio: usize,
    /// Complete compressed cells after the sequence's position.
    pub cells: usize,
    /// Complete rows of the partial compressor block (`position % ratio`).
    pub pending_rows: usize,
    /// The compressed K/V cells, `cells * head_dim` f32 values, in the
    /// standalone state byte buffer.
    pub compressed: Region,
    /// The indexer keys of those cells, `cells * indexer.key_dim` f32 values,
    /// in the standalone state byte buffer.
    pub index_keys: Region,
    /// The fixed-capacity partial compressor input, `(ratio - 1) * n_embd`
    /// f32 values, in the standalone state byte buffer. The first
    /// `pending_rows * n_embd` values are in use; the rest are zero padding.
    pub pending: Region,
}

/// Where one layer's raw sliding window lies in the standalone saved state.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LayerStateLayout {
    /// The layer.
    pub layer: usize,
    /// Valid cells in the window (`min(position, sliding_window)`).
    pub window_rows: usize,
    /// The fixed-capacity window, `window_cells * head_dim` f32 values, in
    /// the standalone state byte buffer. The first `window_rows * head_dim`
    /// values are in use; the rest are zero padding.
    pub window: Region,
}

/// Where the recent Engram tokens and the window tokens lie in the standalone
/// saved state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TokenStateLayout {
    /// Valid recent Engram token ids (`min(position, ngram_size - 1)`,
    /// zero when the model has no Engram block).
    pub recent_len: usize,
    /// Valid raw window token ids (`min(position, sliding_window)`).
    pub window_tokens_len: usize,
    /// The fixed-capacity recent Engram token slots, `ngram_keep` u32 values.
    pub recent: Region,
    /// The fixed-capacity window token slots, `window_cells` u32 values.
    pub window_tokens: Region,
}

/// Byte offsets and sizes of a standalone saved sequence state, for one
/// configuration and position.
///
/// All offsets in this layout are from the start of the bytes returned by
/// [`SequenceState::save`], including the fixed 192-byte header.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StateLayout {
    /// The configuration tag the saved state carries.
    pub config_tag: [u8; 32],
    /// The cell of the next token.
    pub position: usize,
    /// Bytes of the fixed header.
    pub header_bytes: u64,
    /// Bytes of the whole saved state (`header_bytes + payload_bytes`).
    pub total_bytes: u64,
    /// Bytes after the header.
    pub payload_bytes: u64,
    /// Bytes of all compressed K/V regions.
    pub compressed_bytes: u64,
    /// Bytes of all indexer key regions.
    pub index_keys_bytes: u64,
    /// Bytes of all fixed-capacity layer windows.
    pub windows_bytes: u64,
    /// Bytes of all fixed-capacity pending compressor inputs.
    pub pending_bytes: u64,
    /// Bytes of the recent and window token slots.
    pub token_bytes: u64,
    /// Model layers.
    pub n_layer: usize,
    /// Residual width.
    pub n_embd: usize,
    /// Attention head width.
    pub head_dim: usize,
    /// Indexer key width.
    pub index_key_dim: usize,
    /// Sliding-window capacity in cells.
    pub window_cells: usize,
    /// Recent Engram token slots (`ngram_size - 1`, or 0 without Engram).
    pub ngram_keep: usize,
    /// Valid recent Engram token ids.
    pub recent_len: usize,
    /// Valid raw window token ids.
    pub window_tokens_len: usize,
    /// Source layers in ascending layer order.
    pub sources: Vec<SourceStateLayout>,
    /// Layers in ascending layer order.
    pub layers: Vec<LayerStateLayout>,
    /// Where the token slots lie.
    pub tokens: TokenStateLayout,
}

impl StateLayout {
    /// The layout of a standalone saved state of `config` at `position`.
    pub fn new(config: &Config, position: usize) -> StateResult<Self> {
        check_config(config)?;
        if position > config.n_ctx {
            return Err(inconsistent(format!(
                "position {position} is past the context of {}",
                config.n_ctx
            )));
        }
        let a = &config.attention;
        let window_cells = a.sliding_window;
        let ngram_keep = config.engram.as_ref().map_or(0, |e| e.ngram_size - 1);
        let recent_len = position.min(ngram_keep);
        let window_tokens_len = position.min(window_cells);
        let config_tag = config_tag(config);

        let mut sources: Vec<SourceStateLayout> = a
            .kv_source_layers
            .iter()
            .map(|&layer| {
                let ratio = a.compress_ratios[layer];
                SourceStateLayout {
                    layer,
                    ratio,
                    cells: position / ratio,
                    pending_rows: position % ratio,
                    compressed: Region { offset: 0, bytes: 0 },
                    index_keys: Region { offset: 0, bytes: 0 },
                    pending: Region { offset: 0, bytes: 0 },
                }
            })
            .collect();

        let mut at = STATE_HEADER_BYTES;
        let compressed_start = at;
        for source in &mut sources {
            let values = rows_width(source.cells, a.head_dim, "compressed K/V")?;
            let bytes = f32_bytes(values, "compressed K/V")?;
            source.compressed = Region { offset: at, bytes };
            at = add_bytes(at, bytes, "state payload")?;
        }
        let compressed_bytes = at - compressed_start;

        let index_start = at;
        for source in &mut sources {
            let values = rows_width(source.cells, a.indexer.key_dim, "indexer keys")?;
            let bytes = f32_bytes(values, "indexer keys")?;
            source.index_keys = Region { offset: at, bytes };
            at = add_bytes(at, bytes, "state payload")?;
        }
        let index_keys_bytes = at - index_start;

        let windows_start = at;
        let window_values = rows_width(window_cells, a.head_dim, "layer window")?;
        let window_bytes = f32_bytes(window_values, "layer window")?;
        let mut layers = Vec::with_capacity(config.n_layer);
        for layer in 0..config.n_layer {
            layers.push(LayerStateLayout {
                layer,
                window_rows: window_tokens_len,
                window: Region { offset: at, bytes: window_bytes },
            });
            at = add_bytes(at, window_bytes, "state payload")?;
        }
        let windows_bytes = at - windows_start;

        let pending_start = at;
        for source in &mut sources {
            let rows = source.ratio.saturating_sub(1);
            let values = rows_width(rows, config.n_embd, "pending compression input")?;
            let bytes = f32_bytes(values, "pending compression input")?;
            source.pending = Region { offset: at, bytes };
            at = add_bytes(at, bytes, "state payload")?;
        }
        let pending_bytes = at - pending_start;

        let token_start = at;
        let recent_bytes = u32_bytes(ngram_keep, "recent tokens")?;
        let recent = Region { offset: at, bytes: recent_bytes };
        at = add_bytes(at, recent_bytes, "state payload")?;
        let window_tokens_bytes = u32_bytes(window_cells, "window tokens")?;
        let window_tokens = Region { offset: at, bytes: window_tokens_bytes };
        at = add_bytes(at, window_tokens_bytes, "state payload")?;
        let token_bytes = at - token_start;

        let total_bytes = at;
        let payload_bytes = total_bytes - STATE_HEADER_BYTES;
        Ok(Self {
            config_tag,
            position,
            header_bytes: STATE_HEADER_BYTES,
            total_bytes,
            payload_bytes,
            compressed_bytes,
            index_keys_bytes,
            windows_bytes,
            pending_bytes,
            token_bytes,
            n_layer: config.n_layer,
            n_embd: config.n_embd,
            head_dim: a.head_dim,
            index_key_dim: a.indexer.key_dim,
            window_cells,
            ngram_keep,
            recent_len,
            window_tokens_len,
            sources,
            layers,
            tokens: TokenStateLayout { recent_len, window_tokens_len, recent, window_tokens },
        })
    }

    /// The layout of the source layer `layer`, when it owns compressed K/V.
    pub fn source(&self, layer: usize) -> Option<&SourceStateLayout> {
        self.sources.iter().find(|s| s.layer == layer)
    }

    /// The layout of the raw window of `layer`.
    pub fn layer(&self, layer: usize) -> Option<&LayerStateLayout> {
        self.layers.get(layer).filter(|l| l.layer == layer)
    }
}

/// Where the partial compressor input of one source layer lies in an Ares
/// checkpoint slot extent.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CheckpointSourceLayout {
    /// The source layer.
    pub layer: usize,
    /// Its compression ratio (1 or 2).
    pub ratio: usize,
    /// The fixed-capacity pending input, when `ratio > 1`; `None` for ratio 1.
    pub pending: Option<Region>,
}

/// Where the host block's header and token slots lie.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CheckpointHostLayout {
    /// The fixed host header.
    pub header: Region,
    /// The fixed-capacity recent Engram token slots.
    pub recent: Region,
    /// The fixed-capacity raw window token slots.
    pub window_tokens: Region,
}

/// Byte offsets and sizes of the two parts of an Ares checkpoint of one
/// `deepseek41` sequence.
///
/// The extent is the per-slot state copied by the device part (the raw window
/// of every layer and the partial compressor input of the source layers). Its
/// region offsets are from the start of the extent and every region starts at
/// a multiple of 64 bytes, like `blocks::slots::Checkpoint` expects of a
/// device slot arena. The host block starts at offset 0 of the host bytes that
/// `blocks::slots::Places` keeps after the extents; it carries the versioned
/// sequence metadata and the token slots.
///
/// Compressed K/V and indexer keys are not in a checkpoint: they lie in the
/// prompt cache's pages (see the module documentation and
/// `docs/dev/architecture/sequence-state.md`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CheckpointLayout {
    /// The configuration tag the host block carries.
    pub config_tag: [u8; 32],
    /// Bytes of the slot extent.
    pub extent_bytes: u64,
    /// Bytes of the host block.
    pub host_bytes: u64,
    /// Bytes of the whole checkpoint (`extent_bytes + host_bytes`).
    pub total_bytes: u64,
    /// Model layers.
    pub n_layer: usize,
    /// Attention head width.
    pub head_dim: usize,
    /// Sliding-window capacity in cells.
    pub window_cells: usize,
    /// Recent Engram token slots.
    pub ngram_keep: usize,
    /// Window regions in the extent, in layer order.
    pub windows: Vec<Region>,
    /// Source layers in ascending layer order and their pending regions.
    pub sources: Vec<CheckpointSourceLayout>,
    /// Regions of the host block.
    pub host: CheckpointHostLayout,
}

impl CheckpointLayout {
    /// The checkpoint layout of `config`.
    pub fn new(config: &Config) -> StateResult<Self> {
        check_config(config)?;
        let a = &config.attention;
        let window_values = rows_width(a.sliding_window, a.head_dim, "layer window")?;
        let window_bytes = f32_bytes(window_values, "layer window")?;

        let mut at = 0u64;
        let mut windows = Vec::with_capacity(config.n_layer);
        for _ in 0..config.n_layer {
            windows.push(Region { offset: at, bytes: window_bytes });
            at = align_up(add_bytes(at, window_bytes, "checkpoint extent")?, EXTENT_ALIGNMENT)?;
        }

        let mut sources = Vec::with_capacity(a.kv_source_layers.len());
        for &layer in &a.kv_source_layers {
            let ratio = a.compress_ratios[layer];
            let pending = if ratio > 1 {
                let values = rows_width(ratio - 1, config.n_embd, "pending compression input")?;
                let bytes = f32_bytes(values, "pending compression input")?;
                let region = Region { offset: at, bytes };
                at = align_up(add_bytes(at, bytes, "checkpoint extent")?, EXTENT_ALIGNMENT)?;
                Some(region)
            } else {
                None
            };
            sources.push(CheckpointSourceLayout { layer, ratio, pending });
        }
        let extent_bytes = at;

        let (ngram_keep, host, host_bytes) = checkpoint_host_layout(config)?;
        let total_bytes = add_bytes(extent_bytes, host_bytes, "checkpoint layout")?;
        Ok(Self {
            config_tag: config_tag(config),
            extent_bytes,
            host_bytes,
            total_bytes,
            n_layer: config.n_layer,
            head_dim: a.head_dim,
            window_cells: a.sliding_window,
            ngram_keep,
            windows,
            sources,
            host,
        })
    }

    /// Where the raw window of `layer` lies in the extent.
    pub fn window(&self, layer: usize) -> Option<Region> {
        self.windows.get(layer).copied()
    }

    /// Where the pending compressor input of `layer` lies, for a source layer
    /// with ratio above 1.
    pub fn pending(&self, layer: usize) -> Option<Region> {
        self.sources.iter().find(|s| s.layer == layer).and_then(|s| s.pending)
    }
}

/// Where the fixed host block of a checkpoint lies and the sizes of its token
/// slots, for `config`: the host header, the recent Engram token slots and the
/// raw window token slots.
fn checkpoint_host_layout(config: &Config) -> StateResult<(usize, CheckpointHostLayout, u64)> {
    let a = &config.attention;
    let ngram_keep = config.engram.as_ref().map_or(0, |e| e.ngram_size - 1);
    let recent_bytes = u32_bytes(ngram_keep, "recent tokens")?;
    let window_tokens_bytes = u32_bytes(a.sliding_window, "window tokens")?;
    let tokens_bytes = add_bytes(recent_bytes, window_tokens_bytes, "checkpoint host")?;
    let host_bytes = add_bytes(CHECKPOINT_HOST_HEADER_BYTES, tokens_bytes, "checkpoint host")?;
    if u32::try_from(host_bytes).is_err() {
        return Err(inconsistent(format!(
            "checkpoint host block of {host_bytes} bytes does not fit a 32-bit size"
        )));
    }
    let recent = Region { offset: CHECKPOINT_HOST_HEADER_BYTES, bytes: recent_bytes };
    let window_tokens = Region {
        offset: add_bytes(CHECKPOINT_HOST_HEADER_BYTES, recent_bytes, "checkpoint host")?,
        bytes: window_tokens_bytes,
    };
    Ok((
        ngram_keep,
        CheckpointHostLayout {
            header: Region { offset: 0, bytes: CHECKPOINT_HOST_HEADER_BYTES },
            recent,
            window_tokens,
        },
        host_bytes,
    ))
}

/// Byte offsets and sizes of the device-side checkpoint of one `deepseek41`
/// sequence as the runtime stores it: one converted window entry per layer,
/// the fixed partial compressor inputs of the ratio-2 source layers and the
/// versioned host block.
///
/// The converted window entries are the bytes the attention kernels read, one
/// `window_entry_bytes` block per layer, and the pending inputs are the raw
/// f32 rows the compressor kernels read. The offset of a window entry and a
/// pending input is the same in every sequence slot; `extent_bytes` is padded
/// to a whole number of window entries so that a slot's windows can be found
/// by scaling their slot number by `slot_entries`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeviceCheckpointLayout {
    /// The configuration tag the host block carries.
    pub config_tag: [u8; 32],
    /// Bytes of one layer's converted window entry.
    pub window_entry_bytes: u64,
    /// Bytes of the device slot extent.
    pub extent_bytes: u64,
    /// Bytes of the host block.
    pub host_bytes: u64,
    /// Bytes of the whole checkpoint (`extent_bytes + host_bytes`).
    pub total_bytes: u64,
    /// Model layers.
    pub n_layer: usize,
    /// Window capacity in cells.
    pub window_cells: usize,
    /// Recent Engram token slots.
    pub ngram_keep: usize,
    /// Bytes of a slot extent in window entries (`extent_bytes /
    /// window_entry_bytes`): the slot scale of the window tables.
    pub slot_entries: u64,
    /// Window regions in the extent, in layer order.
    pub windows: Vec<Region>,
    /// Source layers in ascending layer order and their pending regions.
    pub sources: Vec<CheckpointSourceLayout>,
    /// Regions of the host block.
    pub host: CheckpointHostLayout,
}

impl DeviceCheckpointLayout {
    /// The device checkpoint layout of `config` whose converted window entry
    /// takes `window_entry_bytes` bytes (a multiple of 64).
    pub fn new(config: &Config, window_entry_bytes: u64) -> StateResult<Self> {
        check_config(config)?;
        if window_entry_bytes == 0 || !window_entry_bytes.is_multiple_of(EXTENT_ALIGNMENT) {
            return Err(inconsistent(format!(
                "a converted window entry of {window_entry_bytes} bytes is not a non-zero multiple of {EXTENT_ALIGNMENT}"
            )));
        }
        let a = &config.attention;
        let mut at = 0u64;
        let mut windows = Vec::with_capacity(config.n_layer);
        for _ in 0..config.n_layer {
            windows.push(Region { offset: at, bytes: window_entry_bytes });
            at = add_bytes(at, window_entry_bytes, "checkpoint extent")?;
        }
        let mut sources = Vec::with_capacity(a.kv_source_layers.len());
        for &layer in &a.kv_source_layers {
            let ratio = a.compress_ratios[layer];
            let pending = if ratio > 1 {
                let values = rows_width(ratio - 1, config.n_embd, "pending compression input")?;
                let bytes = f32_bytes(values, "pending compression input")?;
                let offset = align_up(at, EXTENT_ALIGNMENT)?;
                let region = Region { offset, bytes };
                at = align_up(add_bytes(offset, bytes, "checkpoint extent")?, EXTENT_ALIGNMENT)?;
                Some(region)
            } else {
                None
            };
            sources.push(CheckpointSourceLayout { layer, ratio, pending });
        }
        let extent_bytes = align_up(at, window_entry_bytes)?;
        let slot_entries = extent_bytes / window_entry_bytes;
        let u32_entries = u32::try_from(slot_entries).map_err(|_| {
            inconsistent(format!(
                "a slot extent of {slot_entries} window entries does not fit a window table entry"
            ))
        })?;
        if u32_entries >= (1 << 30) {
            return Err(inconsistent(format!(
                "a slot extent of {slot_entries} window entries does not fit the 30-bit slot field"
            )));
        }
        let (ngram_keep, host, host_bytes) = checkpoint_host_layout(config)?;
        let total_bytes = add_bytes(extent_bytes, host_bytes, "checkpoint layout")?;
        Ok(Self {
            config_tag: config_tag(config),
            window_entry_bytes,
            extent_bytes,
            host_bytes,
            total_bytes,
            n_layer: config.n_layer,
            window_cells: a.sliding_window,
            ngram_keep,
            slot_entries,
            windows,
            sources,
            host,
        })
    }

    /// Where the converted window entry of `layer` lies in the extent.
    pub fn window(&self, layer: usize) -> Option<Region> {
        self.windows.get(layer).copied()
    }

    /// Where the pending compressor input of `layer` lies, for a source layer
    /// with ratio above 1.
    pub fn pending(&self, layer: usize) -> Option<Region> {
        self.sources.iter().find(|s| s.layer == layer).and_then(|s| s.pending)
    }
}

/// The state of one source layer's compressed cells.
#[derive(Clone, Debug, PartialEq)]
pub struct SourceState {
    layer: usize,
    compressed: Vec<f32>,
    index_keys: Vec<f32>,
}

impl SourceState {
    /// An empty state for source layer `layer`.
    pub fn new(layer: usize) -> Self {
        Self { layer, compressed: Vec::new(), index_keys: Vec::new() }
    }

    /// A source state from its values: `compressed` is `cells * head_dim`
    /// values and `index_keys` is `cells * indexer.key_dim` values.
    pub fn from_parts(layer: usize, compressed: Vec<f32>, index_keys: Vec<f32>) -> Self {
        Self { layer, compressed, index_keys }
    }

    /// The source layer.
    pub fn layer(&self) -> usize {
        self.layer
    }

    /// The compressed K/V cells, oldest first, `cells * head_dim` values.
    pub fn compressed(&self) -> &[f32] {
        &self.compressed
    }

    /// The indexer keys of the compressed cells, oldest first,
    /// `cells * indexer.key_dim` values.
    pub fn index_keys(&self) -> &[f32] {
        &self.index_keys
    }
}

/// The per-slot state that an Ares checkpoint keeps: the raw sliding windows
/// of all layers, the partial compressor inputs of the source layers, the
/// newest Engram token ids and the raw tokens of the window.
#[derive(Clone, Debug, PartialEq)]
pub struct SlotState {
    position: usize,
    recent: Vec<u32>,
    window_tokens: Vec<u32>,
    windows: Vec<Vec<f32>>,
    pending_x: Vec<Vec<f32>>,
}

impl SlotState {
    /// The state of a sequence that has not seen a token.
    pub fn new(config: &Config) -> Self {
        Self {
            position: 0,
            recent: Vec::new(),
            window_tokens: Vec::new(),
            windows: vec![Vec::new(); config.n_layer],
            pending_x: config.attention.kv_source_layers.iter().map(|_| Vec::new()).collect(),
        }
    }

    /// Builds and checks a slot state.
    ///
    /// `windows` has one slice per layer (`min(position, sliding_window) *
    /// head_dim` values, oldest first), and `pending_x` has one slice per
    /// source layer in `attention.kv_source_layers` order (`position % ratio`
    /// rows of `n_embd` values, oldest first).
    pub fn from_parts(
        config: &Config,
        position: usize,
        recent: Vec<u32>,
        window_tokens: Vec<u32>,
        windows: Vec<Vec<f32>>,
        pending_x: Vec<Vec<f32>>,
    ) -> StateResult<Self> {
        let state = Self { position, recent, window_tokens, windows, pending_x };
        state.validate(config)?;
        Ok(state)
    }

    /// The cell of the next token.
    pub fn position(&self) -> usize {
        self.position
    }

    /// The compressed token ids of the newest positions for Engram, oldest
    /// first, at most `ngram_size - 1`.
    pub fn recent_tokens(&self) -> &[u32] {
        &self.recent
    }

    /// The raw token ids of the newest window cells, oldest first, at most
    /// `sliding_window`.
    pub fn window_tokens(&self) -> &[u32] {
        &self.window_tokens
    }

    /// The raw window K/V cells of `layer`, oldest first, `rows * head_dim`
    /// values.
    pub fn window(&self, layer: usize) -> Option<&[f32]> {
        self.windows.get(layer).map(Vec::as_slice)
    }

    /// All layer windows, in layer order.
    pub fn windows(&self) -> &[Vec<f32>] {
        &self.windows
    }

    /// The partial compressor input of source `layer`, oldest first, `rows *
    /// n_embd` values. `None` for a layer that is not a source layer.
    pub fn pending_x(&self, config: &Config, layer: usize) -> Option<&[f32]> {
        let index = config.attention.kv_source_layers.iter().position(|&l| l == layer)?;
        self.pending_x.get(index).map(Vec::as_slice)
    }

    /// Checks the slot state against the configuration.
    pub fn validate(&self, config: &Config) -> StateResult<()> {
        check_config(config)?;
        if self.position > config.n_ctx {
            return Err(inconsistent(format!(
                "position {} is past the context of {}",
                self.position, config.n_ctx
            )));
        }
        let a = &config.attention;
        if self.windows.len() != config.n_layer {
            return Err(inconsistent(format!(
                "{} layer windows for {} layers",
                self.windows.len(),
                config.n_layer
            )));
        }
        let window_rows = self.position.min(a.sliding_window);
        let window_values = rows_width(window_rows, a.head_dim, "layer window")?;
        for (layer, window) in self.windows.iter().enumerate() {
            if window.len() != window_values {
                return Err(inconsistent(format!(
                    "layer {layer} window has {} values, expected {window_values}",
                    window.len()
                )));
            }
        }
        let sources = &a.kv_source_layers;
        if self.pending_x.len() != sources.len() {
            return Err(inconsistent(format!(
                "{} pending compressor inputs for {} source layers",
                self.pending_x.len(),
                sources.len()
            )));
        }
        for (index, &layer) in sources.iter().enumerate() {
            let ratio = a.compress_ratios[layer];
            let rows = self.position % ratio;
            let values = rows_width(rows, config.n_embd, "pending compression input")?;
            let pending = &self.pending_x[index];
            if pending.len() != values {
                return Err(inconsistent(format!(
                    "layer {layer} pending compressor input has {} values, expected {values}",
                    pending.len()
                )));
            }
        }
        let keep = config.engram.as_ref().map_or(0, |e| e.ngram_size - 1);
        let recent_len = self.position.min(keep);
        if self.recent.len() != recent_len {
            return Err(inconsistent(format!(
                "{} recent Engram tokens, expected {recent_len}",
                self.recent.len()
            )));
        }
        if let Some(engram) = &config.engram {
            for &token in &self.recent {
                if token >= engram.compressed_vocab {
                    return Err(inconsistent(format!(
                        "recent Engram token {token} is outside the compressed vocabulary of {}",
                        engram.compressed_vocab
                    )));
                }
            }
        }
        let window_tokens_len = self.position.min(a.sliding_window);
        if self.window_tokens.len() != window_tokens_len {
            return Err(inconsistent(format!(
                "{} window tokens, expected {window_tokens_len}",
                self.window_tokens.len()
            )));
        }
        for &token in &self.window_tokens {
            if u64::from(token) >= config.n_vocab as u64 {
                return Err(inconsistent(format!(
                    "window token {token} is outside the vocabulary of {}",
                    config.n_vocab
                )));
            }
        }
        Ok(())
    }

    /// The bytes of the whole checkpoint of `config` (extent plus host).
    pub fn checkpoint_bytes(config: &Config) -> StateResult<u64> {
        Ok(CheckpointLayout::new(config)?.total_bytes)
    }

    /// Saves the slot state as the two parts of an Ares checkpoint:
    /// `(extent, host)`.
    ///
    /// The extent is `CheckpointLayout::extent_bytes` bytes; the host block is
    /// `CheckpointLayout::host_bytes` bytes, ending with a versioned header
    /// and a checksum over the host block.
    pub fn save_checkpoint(&self, config: &Config) -> StateResult<(Vec<u8>, Vec<u8>)> {
        self.validate(config)?;
        let layout = CheckpointLayout::new(config)?;
        let extent = encode_extent(&layout, self)?;
        let host = encode_host(&layout, self)?;
        Ok((extent, host))
    }

    /// Restores a slot state from the two parts of an Ares checkpoint, the
    /// opposite of [`SlotState::save_checkpoint`].
    pub fn restore_checkpoint(config: &Config, extent: &[u8], host: &[u8]) -> StateResult<Self> {
        let layout = CheckpointLayout::new(config)?;
        let (position, recent, window_tokens) = decode_host(&layout, config, host)?;
        let ExtentParts { windows, pending_x } = decode_extent(&layout, config, position, extent)?;
        let state = Self { position, recent, window_tokens, windows, pending_x };
        state.validate(config)?;
        Ok(state)
    }
}

/// The host half of a sequence checkpoint that the runtime carries: the cell
/// of the next token, the newest compressed Engram token ids and the raw
/// tokens of the sliding window. The converted windows and pending inputs are
/// the device's bytes of the checkpoint extent; this is what the host block
/// of a checkpoint keeps of the sequence.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SlotHostState {
    position: usize,
    recent: Vec<u32>,
    window_tokens: Vec<u32>,
}

impl SlotHostState {
    /// The host state of a sequence that has not seen a token.
    pub fn new(_config: &Config) -> Self {
        Self { position: 0, recent: Vec::new(), window_tokens: Vec::new() }
    }

    /// Builds and checks a host state.
    pub fn from_parts(
        config: &Config,
        position: usize,
        recent: Vec<u32>,
        window_tokens: Vec<u32>,
    ) -> StateResult<Self> {
        let state = Self { position, recent, window_tokens };
        state.validate(config)?;
        Ok(state)
    }

    /// The cell of the next token.
    pub fn position(&self) -> usize {
        self.position
    }

    /// The newest compressed token ids for Engram, oldest first.
    pub fn recent_tokens(&self) -> &[u32] {
        &self.recent
    }

    /// The raw tokens of the sliding window, oldest first.
    pub fn window_tokens(&self) -> &[u32] {
        &self.window_tokens
    }

    /// Starts the sequence over at cell 0.
    pub fn reset(&mut self) {
        self.position = 0;
        self.recent.clear();
        self.window_tokens.clear();
    }

    /// Advances the host state over the raw token `token` and the cell
    /// `self.position`. The caller resets the state first for a sequence that
    /// starts again at cell 0.
    pub fn push_token(&mut self, config: &Config, token: u32) -> StateResult<()> {
        check_config(config)?;
        if u64::from(token) >= config.n_vocab as u64 {
            return Err(inconsistent(format!(
                "token {token} is outside the vocabulary of {}",
                config.n_vocab
            )));
        }
        let position = self
            .position
            .checked_add(1)
            .ok_or_else(|| inconsistent("the sequence position overflows"))?;
        if position > config.n_ctx {
            return Err(inconsistent(format!(
                "position {position} is past the context of {}",
                config.n_ctx
            )));
        }
        self.position = position;
        self.window_tokens.push(token);
        let keep_window = config.attention.sliding_window;
        let surplus = self.window_tokens.len().saturating_sub(keep_window);
        if surplus > 0 {
            self.window_tokens.drain(..surplus);
        }
        if let Some(engram) = &config.engram {
            let mapped = *engram.token_map.get(token as usize).ok_or_else(|| {
                inconsistent(format!("token {token} has no Engram token map entry"))
            })?;
            if u64::from(mapped) >= u64::from(engram.compressed_vocab) {
                return Err(inconsistent(format!(
                    "mapped Engram token {mapped} is outside the compressed vocabulary of {}",
                    engram.compressed_vocab
                )));
            }
            self.recent.push(mapped);
            let keep = engram.ngram_size.saturating_sub(1);
            let surplus = self.recent.len().saturating_sub(keep);
            if surplus > 0 {
                self.recent.drain(..surplus);
            }
        }
        Ok(())
    }

    /// Checks the host state against the configuration.
    pub fn validate(&self, config: &Config) -> StateResult<()> {
        check_config(config)?;
        if self.position > config.n_ctx {
            return Err(inconsistent(format!(
                "position {} is past the context of {}",
                self.position, config.n_ctx
            )));
        }
        let a = &config.attention;
        let keep = config.engram.as_ref().map_or(0, |e| e.ngram_size - 1);
        let recent_len = self.position.min(keep);
        if self.recent.len() != recent_len {
            return Err(inconsistent(format!(
                "{} recent Engram tokens, expected {recent_len}",
                self.recent.len()
            )));
        }
        if let Some(engram) = &config.engram {
            for &token in &self.recent {
                if u64::from(token) >= u64::from(engram.compressed_vocab) {
                    return Err(inconsistent(format!(
                        "recent Engram token {token} is outside the compressed vocabulary of {}",
                        engram.compressed_vocab
                    )));
                }
            }
        }
        let window_len = self.position.min(a.sliding_window);
        if self.window_tokens.len() != window_len {
            return Err(inconsistent(format!(
                "{} window tokens, expected {window_len}",
                self.window_tokens.len()
            )));
        }
        for &token in &self.window_tokens {
            if u64::from(token) >= config.n_vocab as u64 {
                return Err(inconsistent(format!(
                    "window token {token} is outside the vocabulary of {}",
                    config.n_vocab
                )));
            }
        }
        Ok(())
    }

    /// Encodes the host block of a checkpoint of `config`.
    pub fn save_checkpoint(&self, config: &Config) -> StateResult<Vec<u8>> {
        self.validate(config)?;
        encode_checkpoint_host(config, self.position, &self.recent, &self.window_tokens)
    }

    /// Restores a host block written by [`SlotHostState::save_checkpoint`].
    pub fn restore_checkpoint(config: &Config, host: &[u8]) -> StateResult<Self> {
        let (position, recent, window_tokens) = decode_checkpoint_host(config, host)?;
        Self::from_parts(config, position, recent, window_tokens)
    }
}

/// Encodes the host block of a checkpoint for a sequence at `position` with
/// its recent Engram ids and raw window tokens.
pub fn encode_checkpoint_host(
    config: &Config,
    position: usize,
    recent: &[u32],
    window_tokens: &[u32],
) -> StateResult<Vec<u8>> {
    check_config(config)?;
    if position > config.n_ctx {
        return Err(inconsistent(format!(
            "position {position} is past the context of {}",
            config.n_ctx
        )));
    }
    let (ngram_keep, host, host_bytes) = checkpoint_host_layout(config)?;
    if recent.len() != position.min(ngram_keep) {
        return Err(inconsistent(format!(
            "{} recent Engram tokens for position {position}, expected {}",
            recent.len(),
            position.min(ngram_keep)
        )));
    }
    if window_tokens.len() != position.min(config.attention.sliding_window) {
        return Err(inconsistent(format!(
            "{} window tokens for position {position}, expected {}",
            window_tokens.len(),
            position.min(config.attention.sliding_window)
        )));
    }
    let tag = config_tag(config);
    encode_host_values(
        &tag,
        host_bytes,
        &host,
        ngram_keep,
        config.attention.sliding_window,
        position,
        recent,
        window_tokens,
    )
}

/// Decodes the host block of a checkpoint.
pub fn decode_checkpoint_host(
    config: &Config,
    host: &[u8],
) -> StateResult<(usize, Vec<u32>, Vec<u32>)> {
    check_config(config)?;
    let (ngram_keep, regions, host_bytes) = checkpoint_host_layout(config)?;
    let tag = config_tag(config);
    decode_host_values(
        &tag,
        host_bytes,
        &regions,
        ngram_keep,
        config.attention.sliding_window,
        config,
        host,
    )
}

/// The exact state of one `deepseek41` sequence: the per-slot checkpoint
/// state and the per-source compressed K/V and indexer keys.
#[derive(Clone, Debug, PartialEq)]
pub struct SequenceState {
    slot: SlotState,
    sources: Vec<SourceState>,
}

impl SequenceState {
    /// The state of a sequence that has not seen a token.
    pub fn new(config: &Config) -> Self {
        Self {
            slot: SlotState::new(config),
            sources: config
                .attention
                .kv_source_layers
                .iter()
                .map(|&layer| SourceState::new(layer))
                .collect(),
        }
    }

    /// Builds and checks a full state from its parts.
    pub fn from_parts(
        config: &Config,
        slot: SlotState,
        sources: Vec<SourceState>,
    ) -> StateResult<Self> {
        let state = Self { slot, sources };
        state.validate(config)?;
        Ok(state)
    }

    /// The cell of the next token.
    pub fn position(&self) -> usize {
        self.slot.position()
    }

    /// The compressed token ids of the newest positions for Engram, oldest
    /// first.
    pub fn recent_tokens(&self) -> &[u32] {
        self.slot.recent_tokens()
    }

    /// The raw token ids of the newest window cells, oldest first.
    pub fn window_tokens(&self) -> &[u32] {
        self.slot.window_tokens()
    }

    /// The raw sliding-window K/V cells of `layer`, oldest first.
    pub fn window(&self, layer: usize) -> Option<&[f32]> {
        self.slot.window(layer)
    }

    /// All layer windows, in layer order.
    pub fn windows(&self) -> &[Vec<f32>] {
        self.slot.windows()
    }

    /// The partial compressor input of source `layer`.
    pub fn pending_x(&self, config: &Config, layer: usize) -> Option<&[f32]> {
        self.slot.pending_x(config, layer)
    }

    /// The per-slot part of the state.
    pub fn slot(&self) -> &SlotState {
        &self.slot
    }

    /// The source layers, in `attention.kv_source_layers` order.
    pub fn sources(&self) -> &[SourceState] {
        &self.sources
    }

    /// The state of source `layer`, when `layer` owns compressed K/V.
    pub fn source(&self, layer: usize) -> Option<&SourceState> {
        self.sources.iter().find(|s| s.layer == layer)
    }

    /// The compressed K/V cells owned by source `layer`. `None` for a layer
    /// that is not a source layer.
    pub fn compressed(&self, layer: usize) -> Option<&[f32]> {
        self.source(layer).map(SourceState::compressed)
    }

    /// The indexer keys owned by source `layer`. `None` for a layer that is
    /// not a source layer.
    pub fn index_keys(&self, layer: usize) -> Option<&[f32]> {
        self.source(layer).map(SourceState::index_keys)
    }

    /// The compressed K/V cells that `layer` reads, following
    /// `attention.kv_source_of`; layers 20 through 39 read layer 20.
    pub fn compressed_for(&self, config: &Config, layer: usize) -> Option<&[f32]> {
        let source = (*config.attention.kv_source_of.get(layer)?)?;
        self.compressed(source)
    }

    /// The indexer keys that `layer` scores, following
    /// `attention.kv_source_of`.
    pub fn index_keys_for(&self, config: &Config, layer: usize) -> Option<&[f32]> {
        let source = (*config.attention.kv_source_of.get(layer)?)?;
        self.index_keys(source)
    }

    /// Checks the full state against the configuration.
    pub fn validate(&self, config: &Config) -> StateResult<()> {
        check_config(config)?;
        self.slot.validate(config)?;
        let a = &config.attention;
        if self.sources.len() != a.kv_source_layers.len() {
            return Err(inconsistent(format!(
                "{} source states for {} source layers",
                self.sources.len(),
                a.kv_source_layers.len()
            )));
        }
        let position = self.slot.position();
        for (index, &layer) in a.kv_source_layers.iter().enumerate() {
            let source = &self.sources[index];
            if source.layer != layer {
                return Err(inconsistent(format!(
                    "source state {index} is for layer {}, expected layer {layer}",
                    source.layer
                )));
            }
            let ratio = a.compress_ratios[layer];
            let cells = position / ratio;
            let compressed_values = rows_width(cells, a.head_dim, "compressed K/V")?;
            if source.compressed.len() != compressed_values {
                return Err(inconsistent(format!(
                    "layer {layer} compressed K/V has {} values, expected {compressed_values}",
                    source.compressed.len()
                )));
            }
            let index_values = rows_width(cells, a.indexer.key_dim, "indexer keys")?;
            if source.index_keys.len() != index_values {
                return Err(inconsistent(format!(
                    "layer {layer} indexer keys have {} values, expected {index_values}",
                    source.index_keys.len()
                )));
            }
        }
        Ok(())
    }

    /// Saves the full exact state to deterministic, self-describing bytes.
    pub fn save(&self, config: &Config) -> StateResult<Vec<u8>> {
        self.validate(config)?;
        let layout = StateLayout::new(config, self.position())?;
        let total = usize::try_from(layout.total_bytes).map_err(|_| {
            inconsistent(format!("state of {} bytes is too large", layout.total_bytes))
        })?;
        let mut out = vec![0u8; total];
        write_state_header(&mut out, &layout)?;

        for (source_layout, source) in layout.sources.iter().zip(&self.sources) {
            let what = format!("layer {} compressed K/V", source.layer);
            write_f32_values(&mut out, source_layout.compressed, &source.compressed, &what)?;
            let what = format!("layer {} indexer keys", source.layer);
            write_f32_values(&mut out, source_layout.index_keys, &source.index_keys, &what)?;
        }
        for (layer_layout, window) in layout.layers.iter().zip(&self.slot.windows) {
            let what = format!("layer {} window", layer_layout.layer);
            write_f32_values(&mut out, layer_layout.window, window, &what)?;
        }
        for (source_layout, pending) in layout.sources.iter().zip(&self.slot.pending_x) {
            let what = format!("layer {} pending compressor input", source_layout.layer);
            write_f32_values(&mut out, source_layout.pending, pending, &what)?;
        }
        write_u32_slots(&mut out, layout.tokens.recent, &self.slot.recent, "recent tokens")?;
        write_u32_slots(
            &mut out,
            layout.tokens.window_tokens,
            &self.slot.window_tokens,
            "window tokens",
        )?;

        let mut hasher = Sha256::new();
        hasher.update(&out[..STATE_CHECKSUM_AT]);
        hasher.update(&out[STATE_HEADER..]);
        let checksum = hasher.finalize();
        out[STATE_CHECKSUM_AT..STATE_HEADER].copy_from_slice(&checksum);
        Ok(out)
    }

    /// Restores a full state from [`SequenceState::save`] bytes.
    pub fn restore(config: &Config, bytes: &[u8]) -> StateResult<Self> {
        check_config(config)?;
        if bytes.len() < STATE_HEADER {
            return Err(StateError::Truncated { need: STATE_HEADER, got: bytes.len() });
        }
        if bytes[..STATE_MAGIC.len()] != STATE_MAGIC[..] {
            return Err(StateError::Magic);
        }
        let version = get_u32(bytes, STATE_OFF_VERSION)?;
        if version != STATE_VERSION {
            return Err(StateError::Version { found: version, expected: STATE_VERSION });
        }
        let header_bytes = get_u32(bytes, STATE_OFF_HEADER_BYTES)?;
        if u64::from(header_bytes) != STATE_HEADER_BYTES {
            return Err(header_error(format!(
                "header is {header_bytes} bytes, expected {STATE_HEADER_BYTES}"
            )));
        }
        let flags = get_u32(bytes, STATE_OFF_FLAGS)?;
        let reserved = get_u32(bytes, STATE_OFF_RESERVED)?;
        let reserved_2 = get_u32(bytes, STATE_OFF_RESERVED_2)?;
        if flags != 0 || reserved != 0 || reserved_2 != 0 {
            return Err(header_error("flags and reserved fields must be zero"));
        }
        let position = as_usize(get_u64(bytes, STATE_OFF_POSITION)?, "position")?;
        let layout = StateLayout::new(config, position)?;

        let geometry = [
            ("block_count", get_u32(bytes, STATE_OFF_N_LAYER)?, layout.n_layer),
            ("embedding_length", get_u32(bytes, STATE_OFF_N_EMBD)?, layout.n_embd),
            ("head_dim", get_u32(bytes, STATE_OFF_HEAD_DIM)?, layout.head_dim),
            ("indexer.key_dim", get_u32(bytes, STATE_OFF_INDEX_DIM)?, layout.index_key_dim),
            ("sliding_window", get_u32(bytes, STATE_OFF_WINDOW_CELLS)?, layout.window_cells),
            ("ngram_keep", get_u32(bytes, STATE_OFF_NGRAM_KEEP)?, layout.ngram_keep),
            ("n_source_layers", get_u32(bytes, STATE_OFF_N_SOURCE)?, layout.sources.len()),
        ];
        for (what, found, expected) in geometry {
            check_u32_field(what, found, expected)?;
        }
        let counts = [
            ("recent length", get_u32(bytes, STATE_OFF_RECENT_LEN)?, layout.recent_len),
            (
                "window token length",
                get_u32(bytes, STATE_OFF_WINDOW_TOKENS_LEN)?,
                layout.window_tokens_len,
            ),
        ];
        for (what, found, expected) in counts {
            check_u32_field(what, found, expected)?;
        }

        if bytes[STATE_TAG_AT..STATE_TAG_AT + 32] != layout.config_tag[..] {
            return Err(StateError::Config {
                what: "the saved state was written for another configuration".into(),
            });
        }
        let sizes = [
            (
                "compressed bytes",
                get_u64(bytes, STATE_OFF_COMPRESSED_BYTES)?,
                layout.compressed_bytes,
            ),
            (
                "indexer key bytes",
                get_u64(bytes, STATE_OFF_INDEX_KEYS_BYTES)?,
                layout.index_keys_bytes,
            ),
            ("window bytes", get_u64(bytes, STATE_OFF_WINDOWS_BYTES)?, layout.windows_bytes),
            ("pending bytes", get_u64(bytes, STATE_OFF_PENDING_BYTES)?, layout.pending_bytes),
            ("token bytes", get_u64(bytes, STATE_OFF_TOKEN_BYTES)?, layout.token_bytes),
            ("payload bytes", get_u64(bytes, STATE_OFF_PAYLOAD_BYTES)?, layout.payload_bytes),
            ("total bytes", get_u64(bytes, STATE_OFF_TOTAL_BYTES)?, layout.total_bytes),
        ];
        for (what, found, expected) in sizes {
            if found != expected {
                return Err(header_error(format!("{what} is {found}, expected {expected}")));
            }
        }

        let expected_len = usize::try_from(layout.total_bytes).map_err(|_| {
            inconsistent(format!("state of {} bytes is too large", layout.total_bytes))
        })?;
        if bytes.len() < expected_len {
            return Err(StateError::Truncated { need: expected_len, got: bytes.len() });
        }
        if bytes.len() > expected_len {
            return Err(StateError::Length { expected: expected_len, got: bytes.len() });
        }

        let mut hasher = Sha256::new();
        hasher.update(&bytes[..STATE_CHECKSUM_AT]);
        hasher.update(&bytes[STATE_HEADER..]);
        let checksum = hasher.finalize();
        if bytes[STATE_CHECKSUM_AT..STATE_HEADER] != checksum[..] {
            return Err(StateError::Checksum);
        }

        let a = &config.attention;
        let mut sources = Vec::with_capacity(layout.sources.len());
        for source_layout in &layout.sources {
            let compressed_values = rows_width(source_layout.cells, a.head_dim, "compressed K/V")?;
            let compressed = read_f32_values(
                bytes,
                source_layout.compressed,
                compressed_values,
                &format!("layer {} compressed K/V", source_layout.layer),
            )?;
            let index_values = rows_width(source_layout.cells, a.indexer.key_dim, "indexer keys")?;
            let index_keys = read_f32_values(
                bytes,
                source_layout.index_keys,
                index_values,
                &format!("layer {} indexer keys", source_layout.layer),
            )?;
            sources.push(SourceState::from_parts(source_layout.layer, compressed, index_keys));
        }

        let mut windows = Vec::with_capacity(layout.layers.len());
        for layer_layout in &layout.layers {
            let values = rows_width(layer_layout.window_rows, a.head_dim, "layer window")?;
            windows.push(read_f32_values(
                bytes,
                layer_layout.window,
                values,
                &format!("layer {} window", layer_layout.layer),
            )?);
        }

        let mut pending_x = Vec::with_capacity(layout.sources.len());
        for source_layout in &layout.sources {
            let values =
                rows_width(source_layout.pending_rows, config.n_embd, "pending compression input")?;
            pending_x.push(read_f32_values(
                bytes,
                source_layout.pending,
                values,
                &format!("layer {} pending compressor input", source_layout.layer),
            )?);
        }

        let recent =
            read_u32_slots(bytes, layout.tokens.recent, layout.recent_len, "recent tokens")?;
        let window_tokens = read_u32_slots(
            bytes,
            layout.tokens.window_tokens,
            layout.window_tokens_len,
            "window tokens",
        )?;
        let slot = SlotState { position, recent, window_tokens, windows, pending_x };
        let state = Self { slot, sources };
        state.validate(config)?;
        Ok(state)
    }
}

/// A deterministic tag of the configuration values that the state layout and
/// the meaning of its tokens depend on.
pub fn config_tag(config: &Config) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(b"deepseek41.state.v1");
    tag_u64(&mut hasher, config.n_layer as u64);
    tag_u64(&mut hasher, config.n_embd as u64);
    tag_u64(&mut hasher, config.n_vocab as u64);
    tag_u64(&mut hasher, config.n_ctx as u64);

    let a = &config.attention;
    tag_u64(&mut hasher, a.n_head as u64);
    tag_u64(&mut hasher, a.n_head_kv as u64);
    tag_u64(&mut hasher, a.head_dim as u64);
    tag_u64(&mut hasher, a.rope_dim as u64);
    tag_u64(&mut hasher, a.sliding_window as u64);
    tag_u64(&mut hasher, a.indexer.n_head as u64);
    tag_u64(&mut hasher, a.indexer.key_dim as u64);
    tag_u64(&mut hasher, a.indexer.top_k as u64);
    tag_u64(&mut hasher, a.indexer.candidate_source_layer as u64);
    tag_u64(&mut hasher, a.indexer.candidate_top_k_blocks as u64);
    tag_u64(&mut hasher, a.indexer.candidate_block_size as u64);
    tag_len(&mut hasher, a.indexer.source_layers.len());
    for &layer in &a.indexer.source_layers {
        tag_u64(&mut hasher, layer as u64);
    }
    tag_len(&mut hasher, a.compress_ratios.len());
    for &ratio in &a.compress_ratios {
        tag_u64(&mut hasher, ratio as u64);
    }
    tag_len(&mut hasher, a.kv_source_layers.len());
    for &layer in &a.kv_source_layers {
        tag_u64(&mut hasher, layer as u64);
    }
    tag_len(&mut hasher, a.kv_source_of.len());
    for &source in &a.kv_source_of {
        tag_option_u64(&mut hasher, source.map(|v| v as u64));
    }

    match &config.engram {
        None => hasher.update([0u8]),
        Some(engram) => {
            hasher.update([1u8]);
            tag_len(&mut hasher, engram.layers.len());
            for &layer in &engram.layers {
                tag_u64(&mut hasher, layer as u64);
            }
            tag_u64(&mut hasher, engram.ngram_size as u64);
            tag_u64(&mut hasher, engram.heads_per_ngram as u64);
            tag_u64(&mut hasher, engram.row_dim as u64);
            tag_u64(&mut hasher, engram.compressed_vocab as u64);
            tag_u64(&mut hasher, engram.pad_token as u64);
            tag_u64(&mut hasher, engram.token_map.len() as u64);
        }
    }
    hasher.finalize().into()
}

fn tag_u64(hasher: &mut Sha256, value: u64) {
    hasher.update(value.to_le_bytes());
}

fn tag_len(hasher: &mut Sha256, value: usize) {
    tag_u64(hasher, value as u64);
}

fn tag_option_u64(hasher: &mut Sha256, value: Option<u64>) {
    match value {
        Some(value) => {
            hasher.update([1u8]);
            tag_u64(hasher, value);
        }
        None => hasher.update([0u8]),
    }
}

fn check_config(config: &Config) -> StateResult<()> {
    if config.n_layer == 0 {
        return Err(inconsistent("the model has no layers"));
    }
    if config.n_embd == 0 {
        return Err(inconsistent("the embedding width is zero"));
    }
    let a = &config.attention;
    if a.head_dim == 0 || a.indexer.key_dim == 0 {
        return Err(inconsistent("an attention or indexer key width is zero"));
    }
    if config.n_layer != a.compress_ratios.len() {
        return Err(inconsistent(format!(
            "{} compression ratios for {} layers",
            a.compress_ratios.len(),
            config.n_layer
        )));
    }
    if config.n_layer != a.kv_source_of.len() {
        return Err(inconsistent(format!(
            "{} source mappings for {} layers",
            a.kv_source_of.len(),
            config.n_layer
        )));
    }
    for (value, what) in [
        (config.n_layer, "block count"),
        (config.n_embd, "embedding width"),
        (a.head_dim, "head width"),
        (a.indexer.key_dim, "indexer key width"),
        (a.sliding_window, "sliding window"),
    ] {
        let _ = as_u32(value, what)?;
    }

    let sources = &a.kv_source_layers;
    if sources.windows(2).any(|w| w[0] >= w[1]) {
        return Err(inconsistent("attention.kv_source_layers must be strictly increasing"));
    }
    for &source in sources {
        if source >= config.n_layer {
            return Err(inconsistent(format!(
                "source layer {source} is beyond {} layers",
                config.n_layer
            )));
        }
        if a.compress_ratios[source] == 0 {
            return Err(inconsistent(format!("source layer {source} has compression ratio 0")));
        }
        if !a.indexer.source_layers.contains(&source) {
            return Err(inconsistent(format!(
                "source layer {source} is not an indexer source layer"
            )));
        }
    }
    let mut latest = None;
    for (layer, &ratio) in a.compress_ratios.iter().enumerate() {
        if ratio > 2 {
            return Err(inconsistent(format!(
                "layer {layer} has compression ratio {ratio}; only 0, 1 and 2 are valid"
            )));
        }
        if sources.contains(&layer) {
            latest = Some(layer);
        }
        if ratio > 0 {
            let source = a.kv_source_of[layer].ok_or_else(|| {
                inconsistent(format!(
                    "layer {layer} has compression ratio {ratio} but no source layer"
                ))
            })?;
            if latest != Some(source) {
                return Err(inconsistent(format!(
                    "layer {layer} maps to source layer {source}, expected {:?}",
                    latest
                )));
            }
            if a.compress_ratios[source] != ratio {
                return Err(inconsistent(format!(
                    "layer {layer} has compression ratio {ratio}, but source layer {source} has {}",
                    a.compress_ratios[source]
                )));
            }
        } else if let Some(source) = a.kv_source_of[layer] {
            return Err(inconsistent(format!(
                "layer {layer} has compression ratio 0 but maps to source layer {source}"
            )));
        }
    }
    if let Some(engram) = &config.engram {
        if engram.ngram_size < 2 {
            return Err(inconsistent(format!(
                "Engram n-gram size {} is less than 2",
                engram.ngram_size
            )));
        }
        if engram.row_dim == 0 {
            return Err(inconsistent("the Engram row width is zero"));
        }
        if engram.token_map.len() != config.n_vocab {
            return Err(inconsistent(format!(
                "the Engram token map has {} entries for {} tokens",
                engram.token_map.len(),
                config.n_vocab
            )));
        }
        for &layer in &engram.layers {
            if layer >= config.n_layer {
                return Err(inconsistent(format!(
                    "Engram layer {layer} is beyond {} layers",
                    config.n_layer
                )));
            }
        }
        let _ = as_u32(engram.ngram_size - 1, "Engram history")?;
    }
    Ok(())
}

fn as_u32(value: usize, what: &str) -> StateResult<u32> {
    u32::try_from(value)
        .map_err(|_| inconsistent(format!("{what} {value} does not fit a 32-bit header field")))
}

fn as_u64(value: usize, what: &str) -> StateResult<u64> {
    u64::try_from(value)
        .map_err(|_| inconsistent(format!("{what} {value} does not fit in 64 bits")))
}

fn as_usize(value: u64, what: &str) -> StateResult<usize> {
    usize::try_from(value)
        .map_err(|_| inconsistent(format!("{what} {value} does not fit this machine")))
}

fn add_bytes(left: u64, right: u64, what: &str) -> StateResult<u64> {
    left.checked_add(right).ok_or_else(|| inconsistent(format!("{what} size overflows")))
}

fn align_up(value: u64, alignment: u64) -> StateResult<u64> {
    let remainder = value % alignment;
    if remainder == 0 {
        Ok(value)
    } else {
        value
            .checked_add(alignment - remainder)
            .ok_or_else(|| inconsistent("extent alignment overflows"))
    }
}

fn rows_width(rows: usize, width: usize, what: &str) -> StateResult<usize> {
    rows.checked_mul(width).ok_or_else(|| inconsistent(format!("{what} element count overflows")))
}

fn f32_bytes(values: usize, what: &str) -> StateResult<u64> {
    let values = u64::try_from(values)
        .map_err(|_| inconsistent(format!("{what} element count does not fit in 64 bits")))?;
    values.checked_mul(4).ok_or_else(|| inconsistent(format!("{what} bytes overflow")))
}

fn u32_bytes(slots: usize, what: &str) -> StateResult<u64> {
    f32_bytes(slots, what)
}

fn check_u32_field(what: &str, found: u32, expected: usize) -> StateResult<()> {
    let expected = as_u32(expected, what)?;
    if found != expected {
        Err(geometry_error(format!("{what} is {found}, expected {expected}")))
    } else {
        Ok(())
    }
}

fn put_u32(out: &mut [u8], at: usize, value: u32) {
    out[at..at + 4].copy_from_slice(&value.to_le_bytes());
}

fn put_u64(out: &mut [u8], at: usize, value: u64) {
    out[at..at + 8].copy_from_slice(&value.to_le_bytes());
}

fn get_u32(bytes: &[u8], at: usize) -> StateResult<u32> {
    let end =
        at.checked_add(4).ok_or(StateError::Truncated { need: usize::MAX, got: bytes.len() })?;
    let slice = bytes.get(at..end).ok_or(StateError::Truncated { need: end, got: bytes.len() })?;
    let mut array = [0u8; 4];
    array.copy_from_slice(slice);
    Ok(u32::from_le_bytes(array))
}

fn get_u64(bytes: &[u8], at: usize) -> StateResult<u64> {
    let end =
        at.checked_add(8).ok_or(StateError::Truncated { need: usize::MAX, got: bytes.len() })?;
    let slice = bytes.get(at..end).ok_or(StateError::Truncated { need: end, got: bytes.len() })?;
    let mut array = [0u8; 8];
    array.copy_from_slice(slice);
    Ok(u64::from_le_bytes(array))
}

fn check_len(got: usize, expected: usize) -> StateResult<()> {
    if got < expected {
        Err(StateError::Truncated { need: expected, got })
    } else if got > expected {
        Err(StateError::Length { expected, got })
    } else {
        Ok(())
    }
}

fn write_f32_values(out: &mut [u8], region: Region, values: &[f32], what: &str) -> StateResult<()> {
    let needed = f32_bytes(values.len(), what)?;
    if needed > region.bytes {
        return Err(inconsistent(format!(
            "{what}: {needed} bytes do not fit a region of {} bytes",
            region.bytes
        )));
    }
    let base = as_usize(region.offset, "region offset")?;
    let total = as_usize(region.bytes, "region bytes")?;
    let end = base
        .checked_add(total)
        .ok_or_else(|| inconsistent(format!("{what}: region end overflows")))?;
    let slice = out
        .get_mut(base..end)
        .ok_or_else(|| inconsistent(format!("{what}: region is outside the buffer")))?;
    slice.fill(0);
    for (index, &value) in values.iter().enumerate() {
        let at = index * 4;
        slice[at..at + 4].copy_from_slice(&value.to_bits().to_le_bytes());
    }
    Ok(())
}

fn read_f32_values(
    bytes: &[u8],
    region: Region,
    values: usize,
    what: &str,
) -> StateResult<Vec<f32>> {
    let needed = f32_bytes(values, what)?;
    if needed > region.bytes {
        return Err(inconsistent(format!(
            "{what}: {needed} bytes do not fit a region of {} bytes",
            region.bytes
        )));
    }
    let base = as_usize(region.offset, "region offset")?;
    let total = as_usize(region.bytes, "region bytes")?;
    let end = base
        .checked_add(total)
        .ok_or_else(|| inconsistent(format!("{what}: region end overflows")))?;
    let slice =
        bytes.get(base..end).ok_or(StateError::Truncated { need: end, got: bytes.len() })?;
    let used = as_usize(needed, "region values")?;
    if slice[used..].iter().any(|&byte| byte != 0) {
        return Err(inconsistent(format!("{what}: non-zero padding")));
    }
    let mut out = Vec::with_capacity(values);
    for chunk in slice[..used].as_chunks::<4>().0 {
        out.push(f32::from_bits(u32::from_le_bytes(*chunk)));
    }
    Ok(out)
}

fn write_u32_slots(out: &mut [u8], region: Region, values: &[u32], what: &str) -> StateResult<()> {
    let needed = u32_bytes(values.len(), what)?;
    if needed > region.bytes {
        return Err(inconsistent(format!(
            "{what}: {needed} bytes do not fit a region of {} bytes",
            region.bytes
        )));
    }
    let base = as_usize(region.offset, "region offset")?;
    let total = as_usize(region.bytes, "region bytes")?;
    let end = base
        .checked_add(total)
        .ok_or_else(|| inconsistent(format!("{what}: region end overflows")))?;
    let slice = out
        .get_mut(base..end)
        .ok_or_else(|| inconsistent(format!("{what}: region is outside the buffer")))?;
    slice.fill(0);
    for (index, &value) in values.iter().enumerate() {
        let at = index * 4;
        slice[at..at + 4].copy_from_slice(&value.to_le_bytes());
    }
    Ok(())
}

fn read_u32_slots(
    bytes: &[u8],
    region: Region,
    values: usize,
    what: &str,
) -> StateResult<Vec<u32>> {
    let needed = u32_bytes(values, what)?;
    if needed > region.bytes {
        return Err(inconsistent(format!(
            "{what}: {needed} bytes do not fit a region of {} bytes",
            region.bytes
        )));
    }
    let base = as_usize(region.offset, "region offset")?;
    let total = as_usize(region.bytes, "region bytes")?;
    let end = base
        .checked_add(total)
        .ok_or_else(|| inconsistent(format!("{what}: region end overflows")))?;
    let slice =
        bytes.get(base..end).ok_or(StateError::Truncated { need: end, got: bytes.len() })?;
    let used = as_usize(needed, "region values")?;
    if slice[used..].iter().any(|&byte| byte != 0) {
        return Err(inconsistent(format!("{what}: non-zero padding")));
    }
    let mut out = Vec::with_capacity(values);
    for chunk in slice[..used].as_chunks::<4>().0 {
        out.push(u32::from_le_bytes(*chunk));
    }
    Ok(out)
}

fn write_state_header(out: &mut [u8], layout: &StateLayout) -> StateResult<()> {
    out[..STATE_MAGIC.len()].copy_from_slice(&STATE_MAGIC);
    put_u32(out, STATE_OFF_VERSION, STATE_VERSION);
    put_u32(
        out,
        STATE_OFF_HEADER_BYTES,
        u32::try_from(STATE_HEADER_BYTES)
            .map_err(|_| inconsistent("state header size does not fit a u32"))?,
    );
    put_u32(out, STATE_OFF_FLAGS, 0);
    put_u32(out, STATE_OFF_RESERVED, 0);
    put_u32(out, STATE_OFF_RESERVED_2, 0);
    put_u64(out, STATE_OFF_TOTAL_BYTES, layout.total_bytes);
    put_u64(out, STATE_OFF_PAYLOAD_BYTES, layout.payload_bytes);
    put_u64(out, STATE_OFF_POSITION, as_u64(layout.position, "position")?);
    put_u32(out, STATE_OFF_N_LAYER, as_u32(layout.n_layer, "block count")?);
    put_u32(out, STATE_OFF_N_EMBD, as_u32(layout.n_embd, "embedding width")?);
    put_u32(out, STATE_OFF_HEAD_DIM, as_u32(layout.head_dim, "head width")?);
    put_u32(out, STATE_OFF_INDEX_DIM, as_u32(layout.index_key_dim, "indexer key width")?);
    put_u32(out, STATE_OFF_WINDOW_CELLS, as_u32(layout.window_cells, "sliding window")?);
    put_u32(out, STATE_OFF_NGRAM_KEEP, as_u32(layout.ngram_keep, "Engram history")?);
    put_u32(out, STATE_OFF_N_SOURCE, as_u32(layout.sources.len(), "source layer count")?);
    put_u32(out, STATE_OFF_RECENT_LEN, as_u32(layout.recent_len, "recent length")?);
    put_u32(
        out,
        STATE_OFF_WINDOW_TOKENS_LEN,
        as_u32(layout.window_tokens_len, "window token length")?,
    );
    put_u64(out, STATE_OFF_COMPRESSED_BYTES, layout.compressed_bytes);
    put_u64(out, STATE_OFF_INDEX_KEYS_BYTES, layout.index_keys_bytes);
    put_u64(out, STATE_OFF_WINDOWS_BYTES, layout.windows_bytes);
    put_u64(out, STATE_OFF_PENDING_BYTES, layout.pending_bytes);
    put_u64(out, STATE_OFF_TOKEN_BYTES, layout.token_bytes);
    out[STATE_TAG_AT..STATE_TAG_AT + 32].copy_from_slice(&layout.config_tag);
    Ok(())
}

fn encode_extent(layout: &CheckpointLayout, slot: &SlotState) -> StateResult<Vec<u8>> {
    let extent_bytes = as_usize(layout.extent_bytes, "checkpoint extent")?;
    let mut out = vec![0u8; extent_bytes];
    for (layer, &region) in layout.windows.iter().enumerate() {
        let window = slot
            .windows
            .get(layer)
            .ok_or_else(|| inconsistent(format!("missing window of layer {layer}")))?;
        write_f32_values(&mut out, region, window, &format!("layer {layer} window"))?;
    }
    for (index, source) in layout.sources.iter().enumerate() {
        let Some(region) = source.pending else {
            continue;
        };
        let pending = slot.pending_x.get(index).ok_or_else(|| {
            inconsistent(format!("missing pending input of layer {}", source.layer))
        })?;
        write_f32_values(
            &mut out,
            region,
            pending,
            &format!("layer {} pending compressor input", source.layer),
        )?;
    }
    Ok(out)
}

struct ExtentParts {
    windows: Vec<Vec<f32>>,
    pending_x: Vec<Vec<f32>>,
}

fn decode_extent(
    layout: &CheckpointLayout,
    config: &Config,
    position: usize,
    extent: &[u8],
) -> StateResult<ExtentParts> {
    let extent_bytes = as_usize(layout.extent_bytes, "checkpoint extent")?;
    check_len(extent.len(), extent_bytes)?;
    let a = &config.attention;
    let window_rows = position.min(layout.window_cells);
    let window_values = rows_width(window_rows, a.head_dim, "layer window")?;
    let mut windows = Vec::with_capacity(layout.windows.len());
    for (layer, &region) in layout.windows.iter().enumerate() {
        windows.push(read_f32_values(
            extent,
            region,
            window_values,
            &format!("layer {layer} window"),
        )?);
    }
    let mut pending_x = Vec::with_capacity(layout.sources.len());
    for source in &layout.sources {
        let rows = position % source.ratio;
        let values = rows_width(rows, config.n_embd, "pending compression input")?;
        let what = format!("layer {} pending compressor input", source.layer);
        match source.pending {
            Some(region) => pending_x.push(read_f32_values(extent, region, values, &what)?),
            None => {
                if values != 0 {
                    return Err(inconsistent(format!(
                        "{what}: ratio 1 has no pending input, expected {values} values"
                    )));
                }
                pending_x.push(Vec::new());
            }
        }
    }
    Ok(ExtentParts { windows, pending_x })
}

fn encode_host(layout: &CheckpointLayout, slot: &SlotState) -> StateResult<Vec<u8>> {
    encode_host_values(
        &layout.config_tag,
        layout.host_bytes,
        &layout.host,
        layout.ngram_keep,
        layout.window_cells,
        slot.position,
        &slot.recent,
        &slot.window_tokens,
    )
}

#[allow(clippy::too_many_arguments)]
fn encode_host_values(
    config_tag: &[u8; 32],
    host_bytes: u64,
    host: &CheckpointHostLayout,
    ngram_keep: usize,
    window_cells: usize,
    position: usize,
    recent: &[u32],
    window_tokens: &[u32],
) -> StateResult<Vec<u8>> {
    let host_len = as_usize(host_bytes, "checkpoint host")?;
    let mut out = vec![0u8; host_len];
    out[..CHECKPOINT_HOST_MAGIC.len()].copy_from_slice(&CHECKPOINT_HOST_MAGIC);
    put_u32(&mut out, HOST_OFF_VERSION, CHECKPOINT_HOST_VERSION);
    put_u32(
        &mut out,
        HOST_OFF_BYTES,
        u32::try_from(host_bytes)
            .map_err(|_| inconsistent("checkpoint host size does not fit a u32"))?,
    );
    put_u32(&mut out, HOST_OFF_FLAGS, 0);
    put_u64(&mut out, HOST_OFF_POSITION, as_u64(position, "position")?);
    put_u32(&mut out, HOST_OFF_RECENT_LEN, as_u32(recent.len(), "recent length")?);
    put_u32(
        &mut out,
        HOST_OFF_WINDOW_TOKENS_LEN,
        as_u32(window_tokens.len(), "window token length")?,
    );
    put_u32(&mut out, HOST_OFF_RECENT_SLOTS, as_u32(ngram_keep, "recent token slots")?);
    put_u32(&mut out, HOST_OFF_WINDOW_SLOTS, as_u32(window_cells, "window token slots")?);
    out[HOST_TAG_AT..HOST_TAG_AT + 32].copy_from_slice(config_tag);
    write_u32_slots(&mut out, host.recent, recent, "recent tokens")?;
    write_u32_slots(&mut out, host.window_tokens, window_tokens, "window tokens")?;
    let checksum = Sha256::digest(&out);
    out[HOST_CHECKSUM_AT..HOST_CHECKSUM_AT + 32].copy_from_slice(&checksum);
    Ok(out)
}

fn decode_host(
    layout: &CheckpointLayout,
    config: &Config,
    host: &[u8],
) -> StateResult<(usize, Vec<u32>, Vec<u32>)> {
    decode_host_values(
        &layout.config_tag,
        layout.host_bytes,
        &layout.host,
        layout.ngram_keep,
        layout.window_cells,
        config,
        host,
    )
}

#[allow(clippy::too_many_arguments)]
fn decode_host_values(
    config_tag: &[u8; 32],
    host_bytes: u64,
    regions: &CheckpointHostLayout,
    ngram_keep: usize,
    window_cells: usize,
    config: &Config,
    host: &[u8],
) -> StateResult<(usize, Vec<u32>, Vec<u32>)> {
    let host_len = as_usize(host_bytes, "checkpoint host")?;
    check_len(host.len(), host_len)?;
    if host[..CHECKPOINT_HOST_MAGIC.len()] != CHECKPOINT_HOST_MAGIC[..] {
        return Err(StateError::Magic);
    }
    let version = get_u32(host, HOST_OFF_VERSION)?;
    if version != CHECKPOINT_HOST_VERSION {
        return Err(StateError::Version { found: version, expected: CHECKPOINT_HOST_VERSION });
    }
    let declared_bytes = get_u32(host, HOST_OFF_BYTES)?;
    if u64::from(declared_bytes) != host_bytes {
        return Err(header_error(format!(
            "checkpoint host is {declared_bytes} bytes, expected {host_bytes}"
        )));
    }
    let flags = get_u32(host, HOST_OFF_FLAGS)?;
    if flags != 0
        || host[HOST_OFF_RESERVED..HOST_OFF_RESERVED + 8].iter().any(|&b| b != 0)
        || host[HOST_OFF_RESERVED_2..HOST_HEADER].iter().any(|&b| b != 0)
    {
        return Err(header_error("flags and reserved fields must be zero"));
    }
    let position = as_usize(get_u64(host, HOST_OFF_POSITION)?, "position")?;
    if position > config.n_ctx {
        return Err(inconsistent(format!(
            "position {position} is past the context of {}",
            config.n_ctx
        )));
    }
    let recent_len = get_u32(host, HOST_OFF_RECENT_LEN)?;
    let expected_recent = position.min(ngram_keep);
    check_u32_field("recent length", recent_len, expected_recent)?;
    let window_len = get_u32(host, HOST_OFF_WINDOW_TOKENS_LEN)?;
    let expected_window = position.min(window_cells);
    check_u32_field("window token length", window_len, expected_window)?;
    let recent_slots = get_u32(host, HOST_OFF_RECENT_SLOTS)?;
    check_u32_field("recent token slots", recent_slots, ngram_keep)?;
    let window_slots = get_u32(host, HOST_OFF_WINDOW_SLOTS)?;
    check_u32_field("window token slots", window_slots, window_cells)?;
    if host[HOST_TAG_AT..HOST_TAG_AT + 32] != config_tag[..] {
        return Err(StateError::Config {
            what: "the checkpoint host block was written for another configuration".into(),
        });
    }
    let mut hasher = Sha256::new();
    hasher.update(&host[..HOST_CHECKSUM_AT]);
    hasher.update([0u8; 32]);
    hasher.update(&host[HOST_CHECKSUM_AT + 32..]);
    let checksum = hasher.finalize();
    if host[HOST_CHECKSUM_AT..HOST_CHECKSUM_AT + 32] != checksum[..] {
        return Err(StateError::Checksum);
    }
    let recent = read_u32_slots(host, regions.recent, expected_recent, "recent tokens")?;
    let window_tokens =
        read_u32_slots(host, regions.window_tokens, expected_window, "window tokens")?;
    Ok((position, recent, window_tokens))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::deepseek41::config::{
        Attention, Engram, Experts, HyperConnection, Indexer, RopeScaling,
    };

    fn small_config(engram: bool) -> Config {
        let n_layer = 4;
        Config {
            n_layer,
            n_embd: 64,
            n_vocab: 32,
            n_ctx: 64,
            rms_eps: 1e-5,
            attention: Attention {
                n_head: 4,
                n_head_kv: 1,
                head_dim: 32,
                rope_dim: 4,
                q_lora_rank: 4,
                output_groups: 2,
                output_lora_rank: 4,
                sliding_window: 4,
                rope_freq_base: 10_000.0,
                compress_rope_freq_base: 160_000.0,
                rope_scaling: RopeScaling {
                    factor: 16.0,
                    original_context: 64,
                    beta_fast: 32.0,
                    beta_slow: 1.0,
                },
                compress_ratios: vec![0, 0, 2, 1],
                kv_source_layers: vec![2, 3],
                kv_source_of: vec![None, None, Some(2), Some(3)],
                indexer: Indexer {
                    n_head: 2,
                    key_dim: 32,
                    top_k: 3,
                    candidate_source_layer: 3,
                    candidate_top_k_blocks: 2,
                    candidate_block_size: 2,
                    source_layers: vec![2, 3],
                },
            },
            hyper_connection: HyperConnection { count: 4, sinkhorn_iterations: 3, epsilon: 1e-6 },
            experts: Experts {
                count: 4,
                used: 2,
                ff: 8,
                shared: 1,
                weights_scale: 1.5,
                weights_norm: true,
            },
            swiglu_clamp_exp: vec![10.0; n_layer],
            swiglu_clamp_shexp: vec![10.0; n_layer],
            engram: engram.then(|| Engram {
                layers: vec![1],
                ngram_size: 3,
                heads_per_ngram: 1,
                row_dim: 8,
                multipliers: vec![12_345, 67_891, 111],
                primes: vec![7, 11],
                offsets: vec![0, 3],
                rows_per_layer: vec![8],
                token_map: (0..32).map(|i| i % 16).collect(),
                pad_token: 2,
                compressed_vocab: 16,
            }),
            dspark: None,
        }
    }

    fn real_config() -> Config {
        let n_layer = 40;
        let compress_ratios: Vec<usize> = (0..n_layer)
            .map(|layer| {
                if (2..20).contains(&layer) {
                    2
                } else if layer >= 20 {
                    1
                } else {
                    0
                }
            })
            .collect();
        let mut kv_source_of = vec![None; n_layer];
        for source in &mut kv_source_of[2..8] {
            *source = Some(2);
        }
        for source in &mut kv_source_of[8..14] {
            *source = Some(8);
        }
        for source in &mut kv_source_of[14..20] {
            *source = Some(14);
        }
        for source in &mut kv_source_of[20..40] {
            *source = Some(20);
        }
        Config {
            n_layer,
            n_embd: 5120,
            n_vocab: 129_280,
            n_ctx: 1_000_000,
            rms_eps: 1e-5,
            attention: Attention {
                n_head: 64,
                n_head_kv: 1,
                head_dim: 512,
                rope_dim: 64,
                q_lora_rank: 1280,
                output_groups: 8,
                output_lora_rank: 1024,
                sliding_window: 128,
                rope_freq_base: 10_000.0,
                compress_rope_freq_base: 160_000.0,
                rope_scaling: RopeScaling {
                    factor: 16.0,
                    original_context: 65_536,
                    beta_fast: 32.0,
                    beta_slow: 1.0,
                },
                compress_ratios,
                kv_source_layers: vec![2, 8, 14, 20],
                kv_source_of,
                indexer: Indexer {
                    n_head: 32,
                    key_dim: 128,
                    top_k: 512,
                    candidate_source_layer: 20,
                    candidate_top_k_blocks: 2048,
                    candidate_block_size: 8,
                    source_layers: vec![2, 8, 14, 20, 24, 28, 32, 36],
                },
            },
            hyper_connection: HyperConnection { count: 4, sinkhorn_iterations: 20, epsilon: 1e-6 },
            experts: Experts {
                count: 384,
                used: 6,
                ff: 2304,
                shared: 1,
                weights_scale: 1.5,
                weights_norm: true,
            },
            swiglu_clamp_exp: vec![10.0; n_layer],
            swiglu_clamp_shexp: vec![10.0; n_layer],
            engram: Some(Engram {
                layers: vec![1, 14],
                ngram_size: 4,
                heads_per_ngram: 8,
                row_dim: 256,
                multipliers: vec![1; 8],
                primes: vec![7; 48],
                offsets: vec![0; 48],
                rows_per_layer: vec![384_006_168, 384_016_682],
                token_map: vec![7; 129_280],
                pad_token: 2,
                compressed_vocab: 99_092,
            }),
            dspark: None,
        }
    }

    fn value(seed: usize, index: usize) -> f32 {
        let raw = ((seed * 131 + index * 17) % 2000) as f32 - 1000.0;
        raw / 128.0
    }

    fn sample_slot(config: &Config, position: usize) -> SlotState {
        let a = &config.attention;
        let window_rows = position.min(a.sliding_window);
        let windows = (0..config.n_layer)
            .map(|layer| (0..window_rows * a.head_dim).map(|index| value(layer, index)).collect())
            .collect();
        let pending_x = a
            .kv_source_layers
            .iter()
            .map(|&layer| {
                let ratio = a.compress_ratios[layer];
                let rows = position % ratio;
                (0..rows * config.n_embd).map(|index| value(layer + 10, index)).collect()
            })
            .collect();
        let keep = config.engram.as_ref().map_or(0, |e| e.ngram_size - 1);
        let compressed_vocab = config.engram.as_ref().map_or(1, |e| e.compressed_vocab);
        let recent =
            (0..position.min(keep)).map(|index| (index as u32 + 3) % compressed_vocab).collect();
        let window_tokens = (0..position.min(a.sliding_window))
            .map(|index| (index as u32 + 1) % config.n_vocab as u32)
            .collect();
        SlotState::from_parts(config, position, recent, window_tokens, windows, pending_x).unwrap()
    }

    fn sample_sources(config: &Config, position: usize) -> Vec<SourceState> {
        let a = &config.attention;
        a.kv_source_layers
            .iter()
            .map(|&layer| {
                let ratio = a.compress_ratios[layer];
                let cells = position / ratio;
                let compressed = (0..cells * a.head_dim).map(|index| value(layer, index)).collect();
                let index_keys =
                    (0..cells * a.indexer.key_dim).map(|index| value(layer + 50, index)).collect();
                SourceState::from_parts(layer, compressed, index_keys)
            })
            .collect()
    }

    fn sample_state(config: &Config, position: usize) -> SequenceState {
        SequenceState::from_parts(
            config,
            sample_slot(config, position),
            sample_sources(config, position),
        )
        .unwrap()
    }

    fn read_f32_at(bytes: &[u8], offset: u64) -> f32 {
        let at = offset as usize;
        let mut array = [0u8; 4];
        array.copy_from_slice(&bytes[at..at + 4]);
        f32::from_bits(u32::from_le_bytes(array))
    }

    #[test]
    fn real_model_layout_has_the_expected_sizes_and_offsets() {
        let config = real_config();
        assert_eq!(config.n_layer, 40);
        assert_eq!(config.attention.kv_source_layers, [2, 8, 14, 20]);
        assert_eq!(config.attention.sliding_window, 128);

        let zero = StateLayout::new(&config, 0).unwrap();
        assert_eq!(zero.header_bytes, STATE_HEADER_BYTES);
        assert_eq!(zero.sources.len(), 4);
        assert_eq!(
            zero.sources.iter().map(|s| (s.layer, s.ratio, s.cells)).collect::<Vec<_>>(),
            vec![(2, 2, 0), (8, 2, 0), (14, 2, 0), (20, 1, 0)]
        );
        assert_eq!(zero.compressed_bytes, 0);
        assert_eq!(zero.index_keys_bytes, 0);
        assert_eq!(zero.windows_bytes, 40 * 128 * 512 * 4);
        assert_eq!(zero.pending_bytes, 3 * 5120 * 4);
        assert_eq!(zero.token_bytes, 3 * 4 + 128 * 4);
        assert_eq!(zero.payload_bytes, 40 * 128 * 512 * 4 + 3 * 5120 * 4 + 3 * 4 + 128 * 4);
        assert_eq!(zero.total_bytes, STATE_HEADER_BYTES + zero.payload_bytes);
        assert_eq!(zero.recent_len, 0);
        assert_eq!(zero.window_tokens_len, 0);
        assert_eq!(zero.layers.len(), 40);
        assert_eq!(zero.layers[0].window.offset, STATE_HEADER_BYTES);
        assert_eq!(zero.layers[0].window.bytes, 128 * 512 * 4);
        assert_eq!(zero.layers[1].window.offset, STATE_HEADER_BYTES + 128 * 512 * 4);
        assert_eq!(zero.layers[39].window.offset, STATE_HEADER_BYTES + 39 * 128 * 512 * 4);
        assert_eq!(zero.sources[0].pending.bytes, 5120 * 4);
        assert_eq!(zero.sources[3].pending.bytes, 0);
        assert_eq!(zero.sources[0].pending.offset, STATE_HEADER_BYTES + zero.windows_bytes);
        assert_eq!(zero.sources[1].pending.offset, zero.sources[0].pending.offset + 5120 * 4);
        assert_eq!(
            zero.tokens.recent.offset,
            STATE_HEADER_BYTES + zero.windows_bytes + zero.pending_bytes
        );
        assert_eq!(zero.tokens.recent.bytes, 3 * 4);
        assert_eq!(zero.tokens.window_tokens.offset, zero.tokens.recent.end());
        assert_eq!(zero.tokens.window_tokens.bytes, 128 * 4);
        assert_eq!(zero.tokens.window_tokens.end(), zero.total_bytes);

        let one = StateLayout::new(&config, 1).unwrap();
        assert_eq!(one.sources[0].cells, 0);
        assert_eq!(one.sources[0].pending_rows, 1);
        assert_eq!(one.sources[3].cells, 1);
        assert_eq!(one.sources[3].pending_rows, 0);
        assert_eq!(one.compressed_bytes, 512 * 4);
        assert_eq!(one.index_keys_bytes, 128 * 4);
        assert_eq!(one.recent_len, 1);
        assert_eq!(one.window_tokens_len, 1);
        assert_eq!(one.sources[3].compressed.offset, STATE_HEADER_BYTES);
        assert_eq!(one.sources[3].compressed.bytes, 512 * 4);
        assert_eq!(one.sources[3].index_keys.offset, STATE_HEADER_BYTES + 512 * 4);
        assert_eq!(one.sources[3].index_keys.bytes, 128 * 4);
        assert_eq!(one.layers[0].window.offset, STATE_HEADER_BYTES + 512 * 4 + 128 * 4);
        assert_eq!(one.layers[0].window_rows, 1);
        assert_eq!(one.sources[0].pending.offset, one.layers[39].window.end());
        assert_eq!(one.sources[0].pending.bytes, 5120 * 4);
        assert_eq!(one.payload_bytes, one.total_bytes - STATE_HEADER_BYTES);

        let two = StateLayout::new(&config, 2).unwrap();
        assert_eq!(
            two.sources.iter().map(|s| (s.layer, s.cells, s.pending_rows)).collect::<Vec<_>>(),
            vec![(2, 1, 0), (8, 1, 0), (14, 1, 0), (20, 2, 0)]
        );
        assert_eq!(two.compressed_bytes, (3 + 2) * 512 * 4);
        assert_eq!(two.index_keys_bytes, (3 + 2) * 128 * 4);
        assert_eq!(two.sources[0].compressed.bytes, 512 * 4);
        assert_eq!(two.sources[3].compressed.bytes, 2 * 512 * 4);
        assert_eq!(two.sources[0].index_keys.bytes, 128 * 4);
        assert_eq!(two.sources[3].index_keys.bytes, 2 * 128 * 4);
    }

    #[test]
    fn standalone_layout_regions_cover_the_bytes_in_order() {
        let config = small_config(true);
        for position in [0, 1, 2, 5, 8] {
            let layout = StateLayout::new(&config, position).unwrap();
            let mut regions = Vec::new();
            for source in &layout.sources {
                regions.push(source.compressed);
            }
            for source in &layout.sources {
                regions.push(source.index_keys);
            }
            for layer in &layout.layers {
                regions.push(layer.window);
            }
            for source in &layout.sources {
                regions.push(source.pending);
            }
            regions.push(layout.tokens.recent);
            regions.push(layout.tokens.window_tokens);
            let mut at = STATE_HEADER_BYTES;
            for region in regions {
                assert_eq!(region.offset, at, "position {position}");
                at += region.bytes;
            }
            assert_eq!(at, layout.total_bytes, "position {position}");
            assert_eq!(at - STATE_HEADER_BYTES, layout.payload_bytes);
            assert_eq!(
                layout.sources.iter().map(|s| s.compressed.bytes).sum::<u64>()
                    + layout.sources.iter().map(|s| s.index_keys.bytes).sum::<u64>()
                    + layout.layers.iter().map(|l| l.window.bytes).sum::<u64>()
                    + layout.sources.iter().map(|s| s.pending.bytes).sum::<u64>()
                    + layout.tokens.recent.bytes
                    + layout.tokens.window_tokens.bytes,
                layout.payload_bytes
            );
        }
    }

    #[test]
    fn standalone_roundtrip_is_byte_for_byte_and_restores_the_state() {
        let config = small_config(true);
        let state = sample_state(&config, 5);
        assert_eq!(state.position(), 5);
        assert_eq!(state.recent_tokens().len(), 2);
        assert_eq!(state.window_tokens().len(), 4);
        assert_eq!(state.compressed(2).unwrap().len(), 2 * 32);
        assert_eq!(state.compressed(3).unwrap().len(), 5 * 32);
        assert_eq!(state.pending_x(&config, 2).unwrap().len(), 64);
        assert_eq!(state.pending_x(&config, 3).unwrap().len(), 0);

        let bytes = state.save(&config).unwrap();
        let layout = StateLayout::new(&config, 5).unwrap();
        assert_eq!(bytes.len() as u64, layout.total_bytes);
        assert_eq!(bytes[..STATE_MAGIC.len()], STATE_MAGIC);
        assert_eq!(get_u32(&bytes, STATE_OFF_VERSION).unwrap(), STATE_VERSION);
        assert_eq!(get_u64(&bytes, STATE_OFF_POSITION).unwrap(), 5);

        let source2 = layout.source(2).unwrap();
        assert_eq!(read_f32_at(&bytes, source2.compressed.offset), state.compressed(2).unwrap()[0]);
        assert_eq!(read_f32_at(&bytes, source2.index_keys.offset), state.index_keys(2).unwrap()[0]);
        assert_eq!(
            read_f32_at(&bytes, layout.layers[0].window.offset),
            state.window(0).unwrap()[0]
        );
        assert_eq!(
            read_f32_at(&bytes, layout.source(2).unwrap().pending.offset),
            state.pending_x(&config, 2).unwrap()[0]
        );

        let restored = SequenceState::restore(&config, &bytes).unwrap();
        assert_eq!(restored, state);
        let again = restored.save(&config).unwrap();
        assert_eq!(again, bytes);
        assert_eq!(restored.save(&config).unwrap(), bytes);

        let empty = SequenceState::new(&config);
        let empty_bytes = empty.save(&config).unwrap();
        assert_eq!(empty_bytes.len() as u64, StateLayout::new(&config, 0).unwrap().total_bytes);
        assert_eq!(SequenceState::restore(&config, &empty_bytes).unwrap(), empty);
    }

    #[test]
    fn real_model_roundtrip_keeps_windows_and_shared_kv() {
        let config = real_config();
        let state = sample_state(&config, 1);
        assert_eq!(state.window(0).unwrap().len(), 512);
        assert_eq!(state.window(39).unwrap().len(), 512);
        assert_eq!(state.pending_x(&config, 2).unwrap().len(), 5120);
        assert_eq!(state.pending_x(&config, 20).unwrap().len(), 0);
        assert_eq!(state.compressed(20).unwrap().len(), 512);
        assert_eq!(state.index_keys(20).unwrap().len(), 128);
        assert!(state.compressed(2).unwrap().is_empty());

        assert_eq!(state.compressed_for(&config, 20), state.compressed(20));
        assert_eq!(state.compressed_for(&config, 21), state.compressed(20));
        assert_eq!(state.compressed_for(&config, 39), state.compressed(20));
        assert_eq!(state.index_keys_for(&config, 39), state.index_keys(20));
        assert_eq!(state.compressed_for(&config, 2), state.compressed(2));
        assert_eq!(state.compressed_for(&config, 7), state.compressed(2));
        assert_eq!(state.compressed_for(&config, 19), state.compressed(14));
        assert!(state.compressed_for(&config, 0).is_none());
        assert!(state.compressed_for(&config, 1).is_none());

        let bytes = state.save(&config).unwrap();
        assert_eq!(bytes.len() as u64, StateLayout::new(&config, 1).unwrap().total_bytes);
        let restored = SequenceState::restore(&config, &bytes).unwrap();
        assert_eq!(restored, state);
        assert_eq!(restored.save(&config).unwrap(), bytes);
    }

    #[test]
    fn no_engram_configuration_has_no_recent_tokens() {
        let config = small_config(false);
        let state = sample_state(&config, 5);
        assert!(state.recent_tokens().is_empty());
        let layout = StateLayout::new(&config, 5).unwrap();
        assert_eq!(layout.ngram_keep, 0);
        assert_eq!(layout.recent_len, 0);
        assert_eq!(layout.tokens.recent.bytes, 0);
        let bytes = state.save(&config).unwrap();
        let restored = SequenceState::restore(&config, &bytes).unwrap();
        assert_eq!(restored, state);
        assert!(restored.recent_tokens().is_empty());
    }

    #[test]
    fn inconsistent_states_are_rejected() {
        let config = small_config(true);
        let slot = sample_slot(&config, 5);
        let sources = sample_sources(&config, 5);

        let mut bad = slot.clone();
        bad.windows[0].pop();
        assert!(bad.validate(&config).is_err());
        let mut bad = slot.clone();
        bad.pending_x[0].pop();
        assert!(bad.validate(&config).is_err());
        let mut bad = slot.clone();
        bad.recent.pop();
        assert!(bad.validate(&config).is_err());
        let mut bad = slot.clone();
        bad.window_tokens.pop();
        assert!(bad.validate(&config).is_err());
        let mut bad = slot.clone();
        bad.window_tokens[0] = config.n_vocab as u32;
        assert!(bad.validate(&config).is_err());
        let mut bad = slot.clone();
        bad.position = config.n_ctx + 1;
        assert!(bad.validate(&config).is_err());
        let mut bad = slot.clone();
        bad.recent[0] = 16;
        assert!(bad.validate(&config).is_err());

        let mut bad_sources = sources.clone();
        bad_sources[0] = SourceState::from_parts(9, Vec::new(), Vec::new());
        assert!(SequenceState::from_parts(&config, slot.clone(), bad_sources).is_err());
        let mut bad_sources = sources.clone();
        bad_sources[0].compressed.pop();
        assert!(SequenceState::from_parts(&config, slot.clone(), bad_sources).is_err());
        let mut bad_sources = sources.clone();
        bad_sources[0].index_keys.push(0.0);
        assert!(SequenceState::from_parts(&config, slot.clone(), bad_sources).is_err());
        assert!(SequenceState::from_parts(&config, slot, sources[..1].to_vec()).is_err());

        let mut bad_config = config.clone();
        bad_config.attention.compress_ratios[2] = 3;
        assert!(StateLayout::new(&bad_config, 0).is_err());
        let mut bad_config = config.clone();
        bad_config.attention.kv_source_of[2] = Some(3);
        assert!(StateLayout::new(&bad_config, 0).is_err());
        let mut bad_config = config.clone();
        bad_config.attention.sliding_window = 4;
        bad_config.n_ctx = 1;
        assert!(StateLayout::new(&bad_config, 2).is_err());
    }

    #[test]
    fn restore_rejects_truncated_extended_and_corrupted_bytes() {
        let config = small_config(true);
        let state = sample_state(&config, 5);
        let bytes = state.save(&config).unwrap();
        let total = bytes.len();

        for cut in [0, 1, STATE_HEADER - 1] {
            let error = SequenceState::restore(&config, &bytes[..cut]).unwrap_err();
            assert!(matches!(error, StateError::Truncated { .. }), "{error:?}");
        }
        let error = SequenceState::restore(&config, &bytes[..total - 1]).unwrap_err();
        assert_eq!(error, StateError::Truncated { need: total, got: total - 1 });
        let error = SequenceState::restore(&config, &bytes[..STATE_HEADER]).unwrap_err();
        assert!(matches!(error, StateError::Truncated { .. }), "{error:?}");
        let mut extended = bytes.clone();
        extended.push(0);
        assert_eq!(
            SequenceState::restore(&config, &extended).unwrap_err(),
            StateError::Length { expected: total, got: total + 1 }
        );

        let mutate = |at: usize, value: u8| {
            let mut bad = bytes.clone();
            bad[at] = value;
            bad
        };
        assert_eq!(
            SequenceState::restore(&config, &mutate(0, b'X')).unwrap_err(),
            StateError::Magic
        );
        assert!(matches!(
            SequenceState::restore(&config, &mutate(STATE_OFF_VERSION, 2)).unwrap_err(),
            StateError::Version { found: 2, expected: STATE_VERSION }
        ));
        assert!(matches!(
            SequenceState::restore(&config, &mutate(STATE_OFF_HEADER_BYTES, 0)).unwrap_err(),
            StateError::Header { .. }
        ));
        assert!(matches!(
            SequenceState::restore(&config, &mutate(STATE_OFF_FLAGS, 1)).unwrap_err(),
            StateError::Header { .. }
        ));
        assert!(matches!(
            SequenceState::restore(&config, &mutate(STATE_OFF_RESERVED, 1)).unwrap_err(),
            StateError::Header { .. }
        ));
        assert!(matches!(
            SequenceState::restore(&config, &mutate(STATE_OFF_RESERVED_2, 1)).unwrap_err(),
            StateError::Header { .. }
        ));
        assert!(matches!(
            SequenceState::restore(&config, &mutate(STATE_OFF_N_LAYER, 5)).unwrap_err(),
            StateError::Geometry { .. }
        ));
        assert!(matches!(
            SequenceState::restore(&config, &mutate(STATE_OFF_INDEX_KEYS_BYTES, 1)).unwrap_err(),
            StateError::Header { .. }
        ));
        assert!(matches!(
            SequenceState::restore(&config, &mutate(STATE_OFF_RECENT_LEN, 0)).unwrap_err(),
            StateError::Geometry { .. }
        ));
        assert!(matches!(
            SequenceState::restore(&config, &mutate(STATE_TAG_AT, 0)).unwrap_err(),
            StateError::Config { .. }
        ));
        assert_eq!(
            SequenceState::restore(&config, &mutate(STATE_HEADER, 1)).unwrap_err(),
            StateError::Checksum
        );
        assert_eq!(
            SequenceState::restore(&config, &mutate(STATE_CHECKSUM_AT, 0)).unwrap_err(),
            StateError::Checksum
        );
        let mut bad_total = bytes.clone();
        put_u64(&mut bad_total, STATE_OFF_TOTAL_BYTES, total as u64 + 1);
        assert!(matches!(
            SequenceState::restore(&config, &bad_total).unwrap_err(),
            StateError::Header { .. }
        ));
    }

    #[test]
    fn checkpoint_layout_offsets_match_the_ares_slot_alignment() {
        let config = real_config();
        let layout = CheckpointLayout::new(&config).unwrap();
        assert_eq!(layout.extent_bytes, 40 * 128 * 512 * 4 + 3 * 5120 * 4);
        assert_eq!(layout.host_bytes, CHECKPOINT_HOST_HEADER_BYTES + 3 * 4 + 128 * 4);
        assert_eq!(layout.total_bytes, layout.extent_bytes + layout.host_bytes);
        assert_eq!(SlotState::checkpoint_bytes(&config).unwrap(), layout.total_bytes);
        assert_eq!(layout.windows.len(), 40);
        assert_eq!(layout.windows[0], Region { offset: 0, bytes: 128 * 512 * 4 });
        assert_eq!(layout.windows[1].offset, 128 * 512 * 4);
        assert_eq!(
            layout.window(39).unwrap(),
            Region { offset: 39 * 128 * 512 * 4, bytes: 128 * 512 * 4 }
        );
        assert_eq!(
            layout.sources.iter().map(|s| (s.layer, s.ratio)).collect::<Vec<_>>(),
            vec![(2, 2), (8, 2), (14, 2), (20, 1)]
        );
        assert_eq!(
            layout.pending(2).unwrap(),
            Region { offset: 40 * 128 * 512 * 4, bytes: 5120 * 4 }
        );
        assert_eq!(layout.pending(8).unwrap().offset, layout.pending(2).unwrap().offset + 5120 * 4);
        assert_eq!(
            layout.pending(14).unwrap().offset,
            layout.pending(8).unwrap().offset + 5120 * 4
        );
        assert!(layout.pending(20).is_none());
        assert_eq!(
            layout.host,
            CheckpointHostLayout {
                header: Region { offset: 0, bytes: CHECKPOINT_HOST_HEADER_BYTES },
                recent: Region { offset: CHECKPOINT_HOST_HEADER_BYTES, bytes: 3 * 4 },
                window_tokens: Region {
                    offset: CHECKPOINT_HOST_HEADER_BYTES + 3 * 4,
                    bytes: 128 * 4
                },
            }
        );
        for window in &layout.windows {
            assert_eq!(window.offset % EXTENT_ALIGNMENT, 0);
        }
        for source in &layout.sources {
            if let Some(pending) = source.pending {
                assert_eq!(pending.offset % EXTENT_ALIGNMENT, 0);
            }
        }
    }

    #[test]
    fn checkpoint_roundtrip_saves_the_slot_state_and_rejects_bad_bytes() {
        let config = small_config(true);
        let slot = sample_slot(&config, 5);
        let layout = CheckpointLayout::new(&config).unwrap();
        let (extent, host) = slot.save_checkpoint(&config).unwrap();
        assert_eq!(extent.len() as u64, layout.extent_bytes);
        assert_eq!(host.len() as u64, layout.host_bytes);
        assert_eq!(extent.len() as u64 + host.len() as u64, layout.total_bytes);
        assert_eq!(host[..4], CHECKPOINT_HOST_MAGIC);
        assert_eq!(get_u32(&host, HOST_OFF_VERSION).unwrap(), CHECKPOINT_HOST_VERSION);

        let restored = SlotState::restore_checkpoint(&config, &extent, &host).unwrap();
        assert_eq!(restored, slot);
        let (extent_again, host_again) = restored.save_checkpoint(&config).unwrap();
        assert_eq!(extent_again, extent);
        assert_eq!(host_again, host);

        let error =
            SlotState::restore_checkpoint(&config, &extent[..extent.len() - 1], &host).unwrap_err();
        assert!(matches!(error, StateError::Truncated { .. }), "{error:?}");
        let mut long_extent = extent.clone();
        long_extent.push(0);
        let error = SlotState::restore_checkpoint(&config, &long_extent, &host).unwrap_err();
        assert!(matches!(error, StateError::Length { .. }), "{error:?}");
        let error =
            SlotState::restore_checkpoint(&config, &extent, &host[..host.len() - 1]).unwrap_err();
        assert!(matches!(error, StateError::Truncated { .. }), "{error:?}");
        let mut long_host = host.clone();
        long_host.push(0);
        let error = SlotState::restore_checkpoint(&config, &extent, &long_host).unwrap_err();
        assert!(matches!(error, StateError::Length { .. }), "{error:?}");

        let mutate_host = |at: usize, value: u8| {
            let mut bad = host.clone();
            bad[at] = value;
            bad
        };
        assert_eq!(
            SlotState::restore_checkpoint(&config, &extent, &mutate_host(0, b'X')).unwrap_err(),
            StateError::Magic
        );
        assert!(matches!(
            SlotState::restore_checkpoint(&config, &extent, &mutate_host(HOST_OFF_VERSION, 2))
                .unwrap_err(),
            StateError::Version { found: 2, expected: CHECKPOINT_HOST_VERSION }
        ));
        assert!(matches!(
            SlotState::restore_checkpoint(&config, &extent, &mutate_host(HOST_OFF_FLAGS, 1))
                .unwrap_err(),
            StateError::Header { .. }
        ));
        assert!(matches!(
            SlotState::restore_checkpoint(&config, &extent, &mutate_host(HOST_OFF_BYTES, 0))
                .unwrap_err(),
            StateError::Header { .. }
        ));
        assert_eq!(
            SlotState::restore_checkpoint(&config, &extent, &mutate_host(HOST_OFF_POSITION, 6))
                .unwrap_err(),
            StateError::Checksum
        );
        assert!(matches!(
            SlotState::restore_checkpoint(&config, &extent, &mutate_host(HOST_OFF_RECENT_LEN, 1))
                .unwrap_err(),
            StateError::Geometry { .. }
        ));
        assert!(matches!(
            SlotState::restore_checkpoint(&config, &extent, &mutate_host(HOST_TAG_AT, 0))
                .unwrap_err(),
            StateError::Config { .. }
        ));
        assert_eq!(
            SlotState::restore_checkpoint(&config, &extent, &mutate_host(HOST_CHECKSUM_AT, 0))
                .unwrap_err(),
            StateError::Checksum
        );
        let mut bad_host = host.clone();
        let end = bad_host.len();
        bad_host[end - 1] = 1;
        assert_eq!(
            SlotState::restore_checkpoint(&config, &extent, &bad_host).unwrap_err(),
            StateError::Checksum
        );

        let short = sample_slot(&config, 1);
        let (mut short_extent, short_host) = short.save_checkpoint(&config).unwrap();
        let window = layout.window(0).unwrap();
        let valid_bytes = config.attention.head_dim * 4;
        short_extent[window.offset as usize + valid_bytes] = 1;
        let error = SlotState::restore_checkpoint(&config, &short_extent, &short_host).unwrap_err();
        assert!(matches!(error, StateError::Inconsistent { .. }), "{error:?}");
    }

    #[test]
    fn configuration_tag_changes_with_state_layout_fields() {
        let base = small_config(true);
        let tag = config_tag(&base);
        assert_eq!(tag, config_tag(&base));

        let mut changed = base.clone();
        changed.attention.sliding_window = 8;
        assert_ne!(tag, config_tag(&changed));

        let mut changed = base.clone();
        changed.attention.compress_ratios[2] = 1;
        changed.attention.kv_source_of[2] = Some(2);
        assert_ne!(tag, config_tag(&changed));

        let mut changed = base.clone();
        changed.engram.as_mut().unwrap().ngram_size = 4;
        assert_ne!(tag, config_tag(&changed));

        let mut changed = base.clone();
        changed.n_ctx += 1;
        assert_ne!(tag, config_tag(&changed));
    }

    #[test]
    fn checkpoint_does_not_carry_compressed_pages() {
        let config = small_config(true);
        let state = sample_state(&config, 5);
        let mut other = state.clone();
        other.sources[0] = SourceState::from_parts(
            2,
            vec![123.0; other.sources[0].compressed().len()],
            vec![-4.0; other.sources[0].index_keys().len()],
        );
        let (extent_a, host_a) = state.slot().save_checkpoint(&config).unwrap();
        let (extent_b, host_b) = other.slot().save_checkpoint(&config).unwrap();
        assert_eq!(extent_a, extent_b);
        assert_eq!(host_a, host_b);
        let restored = SlotState::restore_checkpoint(&config, &extent_a, &host_a).unwrap();
        assert_eq!(restored, *state.slot());
        assert_ne!(state, other);
    }

    #[test]
    fn device_checkpoint_layout_places_converted_windows_and_pending_inputs() {
        let config = small_config(true);
        let entry = 256u64;
        let layout = DeviceCheckpointLayout::new(&config, entry).unwrap();
        let host = CheckpointLayout::new(&config).unwrap();
        assert_eq!(layout.windows.len(), 4);
        assert_eq!(layout.windows[0], Region { offset: 0, bytes: entry });
        assert_eq!(layout.windows[1], Region { offset: entry, bytes: entry });
        assert_eq!(layout.window(3), Some(Region { offset: 3 * entry, bytes: entry }));
        assert_eq!(
            layout.sources.iter().map(|s| (s.layer, s.ratio)).collect::<Vec<_>>(),
            vec![(2, 2), (3, 1)]
        );
        assert_eq!(layout.pending(2), Some(Region { offset: 4 * entry, bytes: 64 * 4 }));
        assert_eq!(layout.pending(3), None);
        assert_eq!(layout.extent_bytes, 5 * entry);
        assert_eq!(layout.slot_entries, 5);
        assert_eq!(layout.host_bytes, host.host_bytes);
        assert_eq!(layout.host, host.host);
        assert_eq!(layout.total_bytes, layout.extent_bytes + host.host_bytes);
        assert_eq!(layout.config_tag, host.config_tag);

        let no_engram = small_config(false);
        let layout = DeviceCheckpointLayout::new(&no_engram, entry).unwrap();
        assert_eq!(layout.ngram_keep, 0);
        assert_eq!(layout.host_bytes, CHECKPOINT_HOST_HEADER_BYTES + 4 * 4);

        assert!(DeviceCheckpointLayout::new(&config, 0).is_err());
        assert!(DeviceCheckpointLayout::new(&config, 40).is_err());

        let real = real_config();
        let entry = 139_264u64;
        let layout = DeviceCheckpointLayout::new(&real, entry).unwrap();
        assert_eq!(layout.extent_bytes, layout.slot_entries * entry);
        assert!(layout.extent_bytes >= 40 * entry + 3 * 5120 * 4);
        assert_eq!(
            layout.sources.iter().map(|s| s.pending.is_some()).collect::<Vec<_>>(),
            vec![true, true, true, false]
        );
    }

    #[test]
    fn slot_host_state_tracks_tokens_and_roundtrips_its_checkpoint() {
        let config = small_config(true);
        let mut state = SlotHostState::new(&config);
        for token in [1u32, 5, 7, 9, 3, 4] {
            state.push_token(&config, token).unwrap();
        }
        assert_eq!(state.position(), 6);
        assert_eq!(state.window_tokens(), &[7, 9, 3, 4]);
        assert_eq!(state.recent_tokens(), &[3, 4]);

        let host = state.save_checkpoint(&config).unwrap();
        assert_eq!(
            host.len() as u64,
            DeviceCheckpointLayout::new(&config, 256).unwrap().host_bytes
        );
        assert_eq!(SlotHostState::restore_checkpoint(&config, &host).unwrap(), state);

        let mut bad = host.clone();
        let last = bad.len() - 1;
        bad[last] ^= 1;
        assert_eq!(
            SlotHostState::restore_checkpoint(&config, &bad).unwrap_err(),
            StateError::Checksum
        );
        assert!(matches!(
            SlotHostState::restore_checkpoint(&config, &host[..host.len() - 1]).unwrap_err(),
            StateError::Truncated { .. }
        ));

        let mut other = config.clone();
        other.n_ctx += 1;
        assert!(matches!(
            SlotHostState::restore_checkpoint(&other, &host).unwrap_err(),
            StateError::Config { .. }
        ));

        state.reset();
        assert_eq!(state.position(), 0);
        assert!(state.recent_tokens().is_empty());
        assert!(state.window_tokens().is_empty());
        assert_eq!(
            SlotHostState::restore_checkpoint(&config, &state.save_checkpoint(&config).unwrap())
                .unwrap(),
            state
        );

        assert!(state.push_token(&config, config.n_vocab as u32).is_err());
        let mut full = SlotHostState::new(&config);
        for _ in 0..config.n_ctx {
            full.push_token(&config, 1).unwrap();
        }
        assert!(full.push_token(&config, 1).is_err());
    }
}
