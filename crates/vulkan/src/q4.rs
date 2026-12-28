//! The kernels of the `qwen4exp` architecture (Qwen3.8-Flash-Next, Qwen4-35B-A3B) beyond the
//! layer, attention and expert kernels, the counterpart of `ares-cuda`'s `Q4Kernels` with the
//! same entry points and arguments (read `ares_cuda::q4` for what they compute): the pointwise
//! parts of the stream mixer and the shared expert's gate (`shaders/q4_stream.comp`,
//! `q4_pointwise.comp`, `q4_mix_quant.comp`), the device part of the hashed n-gram embedding
//! (`q4_ngram_decode.comp`, `q4_ngram_gate.comp`, `q4_ngram_conv.comp`) and the indexer
//! (`indexer_window`, `indexer_commit`, `block_scores` in `q4_indexer.comp`, `select` and
//! `hand_over` in `q4_select.comp`). The mixers' matrices are multiplied by
//! `Kernels::matvec_exact` in a read of separate kernels, or by the fused read
//! (`read_down`, `read_up`: `q4_read_down.comp`, `q4_read_up.comp`), which reads each matrix once
//! for the rows of a step and decodes every weight type as ggml does.
//!
//! Not built (`docs/dev/architecture/vulkan.md`, "The mixture models' kernels"): the exchange
//! between two devices on every layer (`swap`, `route_split`, `route_recv`), which needs a route
//! into the peer's memory.

use std::sync::{Arc, OnceLock};

use ares_core::GgmlType;

use crate::device::Device;
use crate::error::{Error, Result};
use crate::kernels::{MAX_BATCH, grid_1d};
use crate::layers::{CommitSet, StepDims};
use crate::memory::{DeviceBuffer, DevicePtr};
use crate::module::{Args, Function, Module};
use crate::stream::Stream;
use crate::weights::{check_alignment, upload_tables};

macro_rules! spv {
    ($name:literal) => {
        include_bytes!(concat!(env!("OUT_DIR"), "/", $name, ".spv")) as &[u8]
    };
}

static STREAM: &[u8] = spv!("q4_stream");
static POINTWISE: &[u8] = spv!("q4_pointwise");
static MIX_QUANT: &[u8] = spv!("q4_mix_quant");
static NGRAM_DECODE: &[u8] = spv!("q4_ngram_decode");
static NGRAM_GATE: &[u8] = spv!("q4_ngram_gate");
static NGRAM_CONV: &[u8] = spv!("q4_ngram_conv");
static INDEXER: &[u8] = spv!("q4_indexer");
static SCORES_ROWS: &[u8] = spv!("q4_scores_rows");
static SELECT: &[u8] = spv!("q4_select");
static READ_DOWN: &[u8] = spv!("q4_read_down");
static READ_UP: &[u8] = spv!("q4_read_up");

/// The most residual streams, values of a stream and rows of a fused read, and the most values of
/// `lo` (rows times the rank) its second launch keeps in shared memory (`q4_read_down.comp`,
/// `q4_read_up.comp`).
const READ_MAX_STREAMS: u32 = 8;
const READ_MAX_VALUES: u32 = 4096;
const READ_MAX_ROWS: u32 = 8;
const READ_LO_VALUES: u32 = 4096;
/// Rows of `down` a workgroup of the first launch takes.
const READ_TILE_ROWS: u32 = 8;
/// The bytes of a stage of a matrix in shared memory (`q4_stage.glsl`'s `STAGE_WORDS`).
const READ_STAGE_BYTES: u32 = 16384;
/// The shared memory of the second launch: `lo`, the stage, the gated values and the means.
const READ_UP_SHARED_BYTES: u32 = 4
    * (READ_LO_VALUES + READ_MAX_ROWS * READ_MAX_STREAMS * 32 + READ_MAX_ROWS * 32)
    + READ_STAGE_BYTES;

/// Whether a read stages a matrix of `ty` in shared memory: the types a mixer's matrices come in
/// (`q4_stage.glsl`); any other is decoded from device memory.
fn staged(ty: GgmlType) -> bool {
    matches!(ty, GgmlType::F32 | GgmlType::F16 | GgmlType::BF16 | GgmlType::Q8_0)
}

/// The bytes a run of `len` bytes takes in a stage (`stage_pitch` of `q4_stage.glsl`).
fn stage_pitch(len: u64) -> u64 {
    (len + 3 + 4) & !3
}

/// How the first launch stages a matrix of `ty` with rows of `row_bytes` whose runs are `pitch`
/// bytes apart in the stage: the rows of a stage, at most the eight a workgroup reduces at once;
/// 0 to decode it from device memory (also where its rows do not start on whole words, as
/// `stage_runs` takes them).
fn stage_rows(ty: GgmlType, row_bytes: u64, pitch: u64) -> u32 {
    if staged(ty) && row_bytes.is_multiple_of(4) {
        (u64::from(READ_STAGE_BYTES) / pitch).min(u64::from(READ_TILE_ROWS)) as u32
    } else {
        0
    }
}

/// The rows of `up` (rows of `row_bytes`) a stage of the second launch holds: a divisor of 32;
/// 0 to decode it from device memory.
fn unit_rows(ty: GgmlType, row_bytes: u64) -> u32 {
    if !staged(ty) {
        return 0;
    }
    let mut unit = 32u32;
    while unit > 0 && stage_pitch(u64::from(unit) * row_bytes) > u64::from(READ_STAGE_BYTES) {
        unit /= 2;
    }
    unit
}

/// A matrix of a stream mixer on the device, of any weight type: `ares_cuda::MixerMatrix`.
#[derive(Clone, Copy, Debug)]
pub struct MixerMatrix {
    /// Where the matrix is, rows contiguous, as the file stores them.
    pub ptr: DevicePtr,
    /// Its type.
    pub ty: GgmlType,
}

impl MixerMatrix {
    /// Checks that the type holds weights and that rows of `values` values are whole blocks of
    /// it, and gives its ggml id.
    fn code(&self, values: u32) -> Result<u32> {
        let ty = self.ty;
        if !ty.is_weight() || !values.is_multiple_of(ty.block_values()) {
            return Err(Error::invalid(
                "read",
                format!("a mixer matrix of {ty} in rows of {values} values (whole blocks)"),
            ));
        }
        Ok(ty.id())
    }
}

/// What the write in front of a read adds to the streams ([`Q4Kernels::read_down`]):
/// `ares_cuda::ReadWrite` without the peer's part, which Vulkan does not exchange.
#[derive(Clone, Copy, Debug)]
pub struct ReadWrite {
    /// This device's output of the last half block, `rows * n` f32 (`None`: nothing to add).
    pub own: Option<DevicePtr>,
    /// The inject values of the read before, `rows * hc` f32.
    pub inj: DevicePtr,
}

/// The most blocks of a sequence the selection handles (8 388 608 cells of 4), `ares-cuda`'s:
/// nothing of the selection grows with the length. Until 2026-12-07 it was 65 536 blocks (262 144
/// cells), the size of a bitmap of the blocks in shared memory (#236).
pub const SELECT_MAX_BLOCKS: u32 = 1 << 21;
/// The most blocks a row takes ([`IndexerShape::top_k`] / [`IndexerShape::block`]): the picks of a
/// row are a list in the selection's shared memory.
pub const SELECT_MAX_PICKS: u32 = 4096;
/// The most pieces a list is cut into by [`Q4Kernels::hand_over`].
pub const HAND_OVER_MAX_PIECES: u32 = 64;

/// A row of more blocks than this is picked in chunks of at most [`SELECT_CHUNK`] blocks first
/// (`CHUNKED_FROM` and `CHUNK` of `q4_select.comp`).
const SELECT_CHUNKED_FROM: u32 = 32_768;
const SELECT_CHUNK: u32 = 8192;
/// The most blocks a row takes for which that is done: a chunk's picks, two words each, are
/// written over the start of its scores.
const SELECT_CHUNK_PICKS: u32 = 2048;

/// The shared memory of the selection: the list of a row's picks, the prefix sums of 256
/// invocations and a few words (`shaders/q4_select.comp`).
const SELECT_SHARED_BYTES: u32 = 4 * (SELECT_MAX_PICKS + 2 + 256 + 16 + 4 + 2 * 65);

// The kernels read these two types of the attention module by offset.
const _: () = {
    use crate::attention::{AttnItem, AttnRow};
    assert!(std::mem::size_of::<AttnRow>() == 16);
    assert!(std::mem::offset_of!(AttnRow, table) == 0 && std::mem::offset_of!(AttnRow, pos) == 4);
    assert!(std::mem::size_of::<AttnItem>() == 48);
    assert!(std::mem::offset_of!(AttnItem, ranges_off) == 16);
    assert!(std::mem::offset_of!(AttnItem, n_ranges) == 20);
    assert!(std::mem::offset_of!(AttnItem, total) == 24);
};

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

/// How a row past the dense limit picks its cells. `ares_cuda::SelectionRule`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum SelectionRule {
    /// The tail, then cells of the best blocks until `top_k + block - 1` cells are selected;
    /// the last block taken may give only its first cells.
    CellBudget = 0,
    /// The best `top_k / block` whole blocks and the tail.
    WholeBlocks = 1,
}

/// What the attention plan reserved for a row whose lists are made on the device, as
/// [`Q4Kernels::hand_over`] reads it (32 bytes). `ares_cuda::ListHandOver`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ListHandOver {
    /// Index in the plan's `ranges` (in `u32`) of the row's lists.
    pub ranges_off: u32,
    /// The first item of the converted list.
    pub item_conv: u32,
    /// Pieces reserved for the converted list (0 when the sequence has no converted entry).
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

/// Cells of an entry of the attention tables (`ENTRY_CELLS` of the attention module).
const ENTRY_CELLS: u32 = 128;

/// How the pooled keys of the indexer are stored in the key pool. `ares_cuda::KeyFormat`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum KeyFormat {
    /// The definition: 4 bytes per value.
    F32,
    /// Half of that: a key is rounded once when its block completes.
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

/// The widest key of the indexer. `ares_cuda::INDEXER_MAX_KEY_DIM`.
pub const INDEXER_MAX_KEY_DIM: u32 = 256;
/// The most values of a row's indexer queries. `ares_cuda::INDEXER_MAX_QUERY_VALUES`: the
/// scores stage up to 4 heads of 128 in shared memory and read wider queries from the buffer.
pub const INDEXER_MAX_QUERY_VALUES: u32 = 8192;

/// The shapes of the indexer. `ares_cuda::IndexerShape`.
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

    /// The f32 values of the carried state of one sequence slot and layer: the raw keys of the
    /// cells of the unfinished block (`block - 1` of them at most), then the rotation of its
    /// first cell.
    pub const fn carry_len(&self) -> u64 {
        if self.block == 1 {
            return 0;
        }
        (self.block as u64 - 1) * self.key_dim as u64 + self.rope_dim as u64
    }

    /// The most blocks a row past the dense limit takes, one that gives only part of its cells
    /// among them.
    const fn most_picks(&self) -> u32 {
        self.dense_limit().div_ceil(self.block)
    }

    /// The most ranges the two lists of a row have together when the row's table changes
    /// between converted and exact entries `kind_changes` times.
    pub const fn max_ranges(&self, kind_changes: u32) -> u32 {
        self.top_k / self.block + 2 + kind_changes
    }

    fn config(&self, format: KeyFormat) -> u64 {
        u64::from(self.key_dim)
            | u64::from(self.n_head) << 16
            | u64::from(self.block) << 24
            | u64::from(self.rope_dim) << 32
            | (format as u64) << 48
    }

    fn check(&self) -> Result<()> {
        let bad = |detail: String| Err(Error::invalid("indexer shape", detail));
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

/// The pointers of a launch of `shaders/q4_indexer.comp`, in its order; what each means
/// depends on the mode (see the shader).
struct IndexerArgs {
    step: DevicePtr,
    attn_rows: DevicePtr,
    iq: DevicePtr,
    raw: DevicePtr,
    q_norm: DevicePtr,
    k_norm: DevicePtr,
    rope: DevicePtr,
    u_out: DevicePtr,
    carry: DevicePtr,
    carry_stride: u64,
    key_table: DevicePtr,
    key_pool: DevicePtr,
    cfg: u64,
    mode: u32,
    eps: f32,
    max_new_blocks: u32,
    which: u32,
    dense_limit: u32,
}

impl Default for IndexerArgs {
    fn default() -> Self {
        let null = DevicePtr::NULL;
        Self {
            step: null,
            attn_rows: null,
            iq: null,
            raw: null,
            q_norm: null,
            k_norm: null,
            rope: null,
            u_out: null,
            carry: null,
            carry_stride: 0,
            key_table: null,
            key_pool: null,
            cfg: 0,
            mode: 0,
            eps: 0.0,
            max_new_blocks: 0,
            which: 0,
            dense_limit: 0,
        }
    }
}

impl IndexerArgs {
    fn args(&self) -> Args {
        Args::new()
            .ptr(self.step)
            .ptr(self.attn_rows)
            .ptr(self.iq)
            .ptr(self.raw)
            .ptr(self.q_norm)
            .ptr(self.k_norm)
            .ptr(self.rope)
            .ptr(self.u_out)
            .ptr(self.carry)
            .u64(self.carry_stride)
            .ptr(self.key_table)
            .ptr(self.key_pool)
            .u64(self.cfg)
            .u32(self.mode)
            .f32(self.eps)
            .u32(self.max_new_blocks)
            .u32(self.which)
            .u32(self.dense_limit)
    }
}

/// The most taps of the n-gram convolution and the most cells of its history.
const NGRAM_MAX_TAPS: u32 = 8;
const NGRAM_MAX_BACK: u32 = 32;

/// The shapes of the hashed n-gram block. `ares_cuda::NgramShape`.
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
    /// The type of the table's rows as the file stores them.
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
        let bad = |detail: String| Err(Error::invalid("n-gram shape", detail));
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
        if self.conv_kernel < 2
            || self.conv_kernel > NGRAM_MAX_TAPS
            || self.dilation == 0
            || self.back() > NGRAM_MAX_BACK
        {
            return bad(format!(
                "{} taps with dilation {} (2 to 8 taps, a history of at most 32 cells)",
                self.conv_kernel, self.dilation
            ));
        }
        Ok(())
    }
}

fn check_streams(what: &'static str, hc: u32, n: u32) -> Result<()> {
    if hc == 0 || n == 0 || !n.is_multiple_of(4) {
        return Err(Error::invalid(what, format!("{hc} streams of {n} values (a multiple of 4)")));
    }
    Ok(())
}

/// The `qwen4exp` kernels on one device that are built so far (see the module docs).
#[derive(Clone, Debug)]
pub struct Q4Kernels {
    device: Device,
    stream: Function,
    pointwise: Function,
    mix_quant: Function,
    ngram_decode: Function,
    ngram_gate: Function,
    ngram_conv: Function,
    indexer: Function,
    /// The block scores of a prompt's rows, eight together.
    scores_rows: Function,
    /// `indexer` and `scores_rows` for rows with a weight for each head, made at their first use:
    /// a model without weights does not wait for them.
    weighted: Arc<OnceLock<Result<[Function; 2]>>>,
    /// The selection and its hand-over, on a device with the shared memory they need.
    select: Option<Function>,
    /// The two launches of the fused read, made at their first use ([`Q4Kernels::reads`]): no
    /// step takes them (`fused_read_fits` says why), and the driver took 35.7 to 165 s to
    /// compile `q4_read_down` at a first start, nearly all of a load's (#345).
    reads: Arc<OnceLock<Result<(Function, Function)>>>,
    /// The codebooks of the i-quants, for the n-gram rows.
    tables: Arc<DeviceBuffer>,
}

impl Q4Kernels {
    /// Loads the kernels on `device`. Refused, with the reason, on a device without the
    /// quantized weight kernels (the gated mean writes quantized activations with their
    /// clustered operations).
    pub fn load(device: &Device) -> Result<Self> {
        if let Some(reason) = &device.physical().quantized_unsupported {
            return Err(Error::Unsupported {
                device: device.info().name.clone(),
                reason: format!("the qwen4exp kernels need the quantized weight kernels: {reason}"),
            });
        }
        let main = |image: &[u8]| Module::load(device, image)?.function("main");
        Ok(Self {
            device: device.clone(),
            stream: main(STREAM)?,
            pointwise: main(POINTWISE)?,
            mix_quant: main(MIX_QUANT)?,
            ngram_decode: main(NGRAM_DECODE)?,
            ngram_gate: main(NGRAM_GATE)?,
            ngram_conv: main(NGRAM_CONV)?,
            indexer: main(INDEXER)?,
            scores_rows: main(SCORES_ROWS)?,
            weighted: Arc::new(OnceLock::new()),
            select: if device.physical().max_shared_memory >= SELECT_SHARED_BYTES {
                Some(main(SELECT)?)
            } else {
                None
            },
            reads: Arc::new(OnceLock::new()),
            tables: upload_tables(device)?,
        })
    }

    /// Whether [`Q4Kernels::read_down`] and [`Q4Kernels::read_up`] can run a mixer of these
    /// sizes and types here: up to eight streams of a multiple of 32 values, at most 4096, a
    /// rank that is a multiple of 4 with at most 4096 values of `lo` for eight rows (a rank of
    /// 512), matrices of weight types, on a device with the shared memory of the second launch.
    ///
    /// Unlike `ares_cuda::Q4Kernels::reads_fused` this does not say a read should take them:
    /// the read is 1.5 to 4.5 times slower than the separate kernels on every device measured,
    /// although it stages the F32, F16, BF16 and Q8_0 matrices in shared memory as CUDA's does
    /// (`shaders/q4_stage.glsl`; other types are decoded from device memory). The slow half is
    /// the first launch (`q4_read_down.comp`), for a reason not found yet: with no matrix
    /// loads and no decode it still takes 125 us where the same launch without matrix rows
    /// takes 24 (`docs/dev/experiments/vulkan-mixture-kernels.md`). So `ares_gpu`'s choice is
    /// the separate kernels.
    pub fn fused_read_fits(&self, hc: u32, n: u32, rank: u32, matrices: &[GgmlType]) -> bool {
        self.reads_fit()
            && (1..=READ_MAX_STREAMS).contains(&hc)
            && n > 0
            && n.is_multiple_of(32)
            && n <= READ_MAX_VALUES
            && rank > 0
            && rank.is_multiple_of(4)
            && rank * READ_MAX_ROWS <= READ_LO_VALUES
            && matrices.iter().all(|ty| ty.is_weight())
    }

    /// The first launch of a fused read, with the write of the last half block's output in
    /// front of it when there is one (`ares_cuda::Q4Kernels::read_down`, without a peer):
    ///
    /// - `write`: `r_dst[row][c] = r_src[row][c] + own[row] * 2 sigmoid(inj[row][c] / hc)`;
    ///   without a write `r_dst` is not written.
    /// - `norm` (`(weights, xn, down, inject)`): `xn[row][c]` is `rms(r[row][c])` times
    ///   `weights[c]`, and per stream the partial sums of `down @ xn` and of `inject @ xn` into
    ///   `partials` (`read_partials` f32), which [`Q4Kernels::read_up`] adds up, for at most
    ///   eight rows. Without `norm` the launch is the write alone, of any number of rows.
    ///
    /// # Safety
    ///
    /// As `ares_cuda::Q4Kernels::read_down`: on the stream's device and alive until the launch
    /// has run, `r_src` and `r_dst` `rows * hc * n` f32 (the same buffer only without a norm or
    /// without a write), `xn` the same, the weights `hc * n` f32, `down` `rank` rows and
    /// `inject` `hc` rows of `hc * n` values of their types, everything 16-byte aligned.
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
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
        let Some((down_fn, _)) = self.reads()? else {
            return Err(self.no_reads());
        };
        let max_rows = if norm.is_some() { READ_MAX_ROWS } else { u32::MAX };
        if hc == 0 || hc > READ_MAX_STREAMS || rows == 0 || rows > max_rows {
            return Err(Error::invalid("read", format!("{rows} rows of {hc} streams")));
        }
        if n == 0 || !n.is_multiple_of(32) || n > READ_MAX_VALUES {
            return Err(Error::invalid(
                "read",
                format!("streams of {n} values (a multiple of 32, at most {READ_MAX_VALUES})"),
            ));
        }
        let null = DevicePtr::NULL;
        let (own, inj) = match write {
            Some(w) => (w.own.unwrap_or(null), w.inj),
            None => (null, null),
        };
        let (weights, xn, down, inject, down_ty, inject_ty) = match norm {
            Some((weights, xn, down, inject)) => {
                if !self.fused_read_fits(hc, n, rank, &[]) {
                    return Err(Error::invalid("read", format!("a mixer of rank {rank}")));
                }
                let down_ty = down.code(hc * n)?;
                let inject_ty = inject.map(|m| m.code(hc * n)).transpose()?.unwrap_or(0);
                (weights, xn, down.ptr, inject.map_or(null, |m| m.ptr), down_ty, inject_ty)
            }
            None => (null, null, null, null, 0, 0),
        };
        for ptr in [r_src, r_dst, own, weights, xn, down, inject] {
            check_alignment("read", ptr, 16)?;
        }
        let tiles = if norm.is_some() { rank.div_ceil(READ_TILE_ROWS) } else { 0 };
        // The stage: runs of n values of a row of `down` or `inject`, as many rows as it holds.
        let (stage, pitch) = match norm {
            Some((_, _, down, inject)) => {
                let run = |m: MixerMatrix| m.ty.bytes_for(u64::from(n)).unwrap_or(u64::MAX / 2);
                let pitch = stage_pitch(run(down).max(inject.map_or(0, run)));
                let rows_of = |m: MixerMatrix| {
                    let row = m.ty.bytes_for(u64::from(hc * n)).unwrap_or(1);
                    stage_rows(m.ty, row, pitch)
                };
                let inject_rows = inject.map_or(0, rows_of);
                (rows_of(down) | (inject_rows << 8), pitch.min(u64::from(u32::MAX)) as u32)
            }
            None => (0, 0),
        };
        let groups = if norm.is_some() {
            hc * (tiles + u32::from(inject != null))
        } else {
            rows.checked_mul(hc)
                .ok_or_else(|| Error::invalid("read", format!("{rows} rows of {hc} streams")))?
        };
        let args = Args::new()
            .ptr(r_src)
            .ptr(r_dst)
            .ptr(own)
            .ptr(inj)
            .ptr(weights)
            .ptr(xn)
            .ptr(down)
            .ptr(inject)
            .ptr(partials)
            .ptr(self.tables.ptr())
            .u32(down_ty | (inject_ty << 8) | (hc << 16) | (tiles << 24))
            .u32(n)
            .u32(rank)
            .f32(eps)
            .u32(rows)
            .u32(READ_TILE_ROWS)
            .u32(stage)
            .u32(pitch);
        // SAFETY: the argument list matches q4_read_down.comp; the ranges are the caller's.
        unsafe { down_fn.launch(stream, self.grid(groups), args) }
    }

    /// The second launch of a fused read (`ares_cuda::Q4Kernels::read_up`, without a peer):
    /// `lo = silu(down / hc)`, `gate = up @ lo`, the gated mean of the streams, written as
    /// quantized activations over `rows * n` values into `act` (the layout of
    /// `Kernels::quantize_activations`), and the inject values of the read into `inj`
    /// (`rows * hc` f32) when it is given.
    ///
    /// # Safety
    ///
    /// As `ares_cuda::Q4Kernels::read_up`: on the stream's device and alive until the launch
    /// has run, `xn` and `partials` as [`Q4Kernels::read_down`] wrote them, `up` `hc * n` rows
    /// of `rank` values, `act` the bytes of the layout, 16-byte aligned.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn read_up(
        &self,
        stream: &Stream,
        xn: DevicePtr,
        partials: DevicePtr,
        up: MixerMatrix,
        act: DevicePtr,
        inj: Option<DevicePtr>,
        rows: u32,
        hc: u32,
        n: u32,
        rank: u32,
    ) -> Result<()> {
        let Some((_, up_fn)) = self.reads()? else {
            return Err(self.no_reads());
        };
        let up_ty = up.code(rank)?;
        if !self.fused_read_fits(hc, n, rank, &[]) || rows == 0 || rows > READ_MAX_ROWS {
            return Err(Error::invalid(
                "read",
                format!("{rows} rows, {hc} streams of {n}, rank {rank}"),
            ));
        }
        for ptr in [xn, up.ptr, act] {
            check_alignment("read", ptr, 16)?;
        }
        let args = Args::new()
            .ptr(xn)
            .ptr(partials)
            .ptr(up.ptr)
            .ptr(act)
            .ptr(inj.unwrap_or(DevicePtr::NULL))
            .ptr(self.tables.ptr())
            .u32(up_ty)
            .u32(hc)
            .u32(n)
            .u32(rank)
            .u32(rows)
            .u32(unit_rows(up.ty, up.ty.bytes_for(u64::from(rank)).unwrap_or(u64::MAX / 64)));
        // SAFETY: the argument list matches q4_read_up.comp; the ranges are the caller's.
        unsafe { up_fn.launch(stream, self.grid(n / 32), args) }
    }

    /// Whether the device has the shared memory of the fused read's second launch.
    fn reads_fit(&self) -> bool {
        self.device.physical().max_shared_memory >= READ_UP_SHARED_BYTES
    }

    /// The two launches of the fused read, made the first time they are asked for; `None` on a
    /// device without the shared memory they need.
    fn reads(&self) -> Result<Option<&(Function, Function)>> {
        if !self.reads_fit() {
            return Ok(None);
        }
        let main = |image: &[u8]| Module::load(&self.device, image)?.function("main");
        let made = self.reads.get_or_init(|| Ok((main(READ_DOWN)?, main(READ_UP)?)));
        made.as_ref().map(Some).map_err(Clone::clone)
    }

    fn no_reads(&self) -> Error {
        Error::Unsupported {
            device: self.device.info().name.clone(),
            reason: format!(
                "the fused read of a stream mixer needs {READ_UP_SHARED_BYTES} bytes of shared \
                 memory a workgroup; a read runs the separate kernels"
            ),
        }
    }

    /// The device the kernels are loaded on.
    pub fn device(&self) -> &Device {
        &self.device
    }

    fn grid(&self, groups: u32) -> [u32; 3] {
        grid_1d(groups, self.device.physical().max_work_group_count[0])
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
        for ptr in [r, block_out, weight, xn] {
            check_alignment("stream mixer", ptr, 16)?;
        }
        let groups = rows.checked_mul(hc).ok_or_else(|| {
            Error::invalid("stream mixer", format!("{rows} rows of {hc} streams"))
        })?;
        if groups == 0 {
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
        // SAFETY: the argument list matches q4_stream.comp; the ranges are the caller's.
        unsafe { self.stream.launch(stream, self.grid(groups), args) }
    }

    /// The norm of a read: `xn[row][c] = rms(r[row][c]) * norm[c]` for the `hc` streams of `n`
    /// values of every row, the RMS over the stream's own values. `norm` has a weight per value
    /// and stream (`hc * n`).
    ///
    /// # Safety
    ///
    /// On the stream's device and alive until the launch has run: `r` and `xn` must address
    /// `rows * hc * n` f32 values, `norm` `hc * n`, all 16-byte aligned; `xn` must not overlap
    /// the others.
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
    /// As [`Q4Kernels::stream_norm`] for `r`; `block_out` must address `rows * n` f32 values
    /// (16-byte aligned) and `inj` `rows * hc`.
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

    /// [`Q4Kernels::stream_write`] and the [`Q4Kernels::stream_norm`] of the read that follows
    /// it, in one pass over the residual.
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

    #[allow(clippy::too_many_arguments)]
    unsafe fn launch_pointwise(
        &self,
        stream: &Stream,
        x: DevicePtr,
        s: DevicePtr,
        y: DevicePtr,
        mode: u32,
        n_values: u32,
        n: u32,
        hc: f32,
    ) -> Result<()> {
        if n_values == 0 {
            return Ok(());
        }
        let args = Args::new().ptr(x).ptr(s).ptr(y).u32(mode).u32(n_values).u32(n).f32(hc);
        // SAFETY: the argument list matches q4_pointwise.comp; the ranges are the caller's.
        unsafe { self.pointwise.launch(stream, self.grid(n_values.div_ceil(256)), args) }
    }

    /// The low-rank activation of a read: `lo = silu(down / hc)` over `n_values` values (rows
    /// times the mixer's rank).
    ///
    /// # Safety
    ///
    /// `down` and `lo` must address `n_values` f32 values on the stream's device, alive until
    /// the launch has run. In place is allowed.
    pub unsafe fn squash(
        &self,
        stream: &Stream,
        down: DevicePtr,
        lo: DevicePtr,
        n_values: u32,
        hc: u32,
    ) -> Result<()> {
        if hc == 0 {
            return Err(Error::invalid("squash", "no streams"));
        }
        // SAFETY: the caller's guarantee.
        unsafe {
            self.launch_pointwise(stream, down, DevicePtr::NULL, lo, 0, n_values, 1, hc as f32)
        }
    }

    /// The scalar gate of the shared expert of the mixture of experts:
    /// `out[row] = y[row] * sigmoid(s[row])` for `rows` rows of `n` values, with one gate value
    /// per row.
    ///
    /// # Safety
    ///
    /// `y` and `out` must address `rows * n` f32 values and `s` `rows`, on the stream's device,
    /// alive until the launch has run. In place (`out == y`) is allowed.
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
            .ok_or_else(|| Error::invalid("gate", format!("{rows} rows of {n} values")))?;
        // SAFETY: the caller's guarantee.
        unsafe { self.launch_pointwise(stream, y, s, out, 1, n_values, n.max(1), 1.0) }
    }

    /// The gated mean of a read, `m[row] = (1 / hc) * sum_c xn[row][c] * sigmoid(gate[row][c])`,
    /// written as quantized activations over `rows * n` values (the layout of
    /// `Kernels::quantize_activations`, [`ares_quant::act::Layout`]; the f32 values are its last
    /// section). `n` is a multiple of 32.
    ///
    /// # Safety
    ///
    /// `xn` and `gate` must address `rows * hc * n` f32 values and `act` the bytes above,
    /// 16-byte aligned, on the stream's device.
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
        if hc == 0 || n == 0 || !n.is_multiple_of(32) {
            return Err(Error::invalid(
                "mix",
                format!("{hc} streams of {n} values (a multiple of 32)"),
            ));
        }
        for ptr in [xn, gate, act] {
            check_alignment("mix", ptr, 16)?;
        }
        let chunks = u64::from(rows) * u64::from(n / 4);
        let groups = u32::try_from(chunks.div_ceil(256))
            .map_err(|_| Error::invalid("mix", format!("{rows} rows of {n} values")))?;
        if groups == 0 {
            return Ok(());
        }
        let args = Args::new().ptr(xn).ptr(gate).ptr(act).u32(rows).u32(hc).u32(n);
        // SAFETY: the argument list matches q4_mix_quant.comp.
        unsafe { self.mix_quant.launch(stream, self.grid(groups), args) }
    }

    /// Decodes the fetched table rows of the n-gram embedding: `fetched` holds
    /// [`NgramShape::fetched_row_bytes`] bytes per row of the step (the table rows of the heads
    /// in order, in the table's type), `emb` gets `n_rows * n_embd` f32. Every weight type whose
    /// blocks divide a row, as on CUDA (`shaders/weight_value.glsl`).
    ///
    /// # Safety
    ///
    /// `fetched` (4-byte aligned) and `emb` must address these sizes on the stream's device.
    pub unsafe fn ngram_decode(
        &self,
        stream: &Stream,
        shape: NgramShape,
        fetched: DevicePtr,
        emb: DevicePtr,
        n_rows: u32,
    ) -> Result<()> {
        shape.check()?;
        check_alignment("n-gram rows", fetched, 4)?;
        let row_bytes = shape.table_row_bytes();
        let n_values = n_rows
            .checked_mul(shape.n_embd)
            .ok_or_else(|| Error::invalid("n-gram rows", format!("{n_rows} rows")))?;
        if n_values == 0 {
            return Ok(());
        }
        let args = Args::new()
            .ptr(fetched)
            .ptr(emb)
            .ptr(self.tables.ptr())
            .u32(shape.ty.id())
            .u32(shape.row_dim)
            .u32(row_bytes as u32)
            .u32(n_values)
            .f32(shape.factor);
        // SAFETY: the argument list matches q4_ngram_decode.comp.
        unsafe { self.ngram_decode.launch(stream, self.grid(n_values.div_ceil(256)), args) }
    }

    /// The gate of the n-gram block, the gated value and its norm (`ares_cuda`'s
    /// `Q4Kernels::ngram_gate`): `key`, `r`, `gated`, `nrm` are `[row][hc][n]`, `value`
    /// `[row][n]`, the three weights `[hc][n]`; `gate_out` (`[row][hc]`) receives the gate when
    /// given. The sums are float-float (about 48 bits) where CUDA's are f64, so no device
    /// feature beyond f32 is needed (`shaders/q4_ngram_gate.comp`).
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
        let groups = n_rows
            .checked_mul(shape.n_stream)
            .ok_or_else(|| Error::invalid("n-gram gate", format!("{n_rows} rows")))?;
        if groups == 0 {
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
        // SAFETY: the argument list matches q4_ngram_gate.comp.
        unsafe { self.ngram_gate.launch(stream, self.grid(groups), args) }
    }

    #[allow(clippy::too_many_arguments)]
    fn conv_args(
        step: DevicePtr,
        r: DevicePtr,
        gated: DevicePtr,
        nrm: DevicePtr,
        taps: DevicePtr,
        history: DevicePtr,
        slot_stride: u64,
        mode: u32,
        taps_f16: u32,
        shape: &NgramShape,
        chunk_rows: u32,
        which: u32,
    ) -> Args {
        Args::new()
            .ptr(step)
            .ptr(r)
            .ptr(gated)
            .ptr(nrm)
            .ptr(taps)
            .ptr(history)
            .u64(slot_stride)
            .u32(mode)
            .u32(taps_f16)
            .u32(shape.wide())
            .u32(shape.conv_kernel)
            .u32(shape.dilation)
            .u32(chunk_rows)
            .u32(shape.back())
            .u32(which)
    }

    fn check_grid(&self, what: &'static str, grid: [u32; 3]) -> Result<()> {
        let limit = self.device.physical().max_work_group_count;
        if grid.iter().zip(limit).any(|(g, l)| *g > l) {
            return Err(Error::invalid(
                what,
                format!("a grid of {grid:?} workgroups; the device allows {limit:?}"),
            ));
        }
        Ok(())
    }

    /// The dilated convolution of the n-gram block over the histories of the sequences' slots
    /// and the rows' `nrm`, and the residual update `r += gated + silu(conv)`. The histories are
    /// not written.
    ///
    /// - `taps`: `ple_conv1d` as the file stores it, `[wide][conv_kernel]` of `taps_type` (F16
    ///   or F32).
    /// - `history`: `[slot][back][wide]` f32, oldest first, `slot_stride` values per slot.
    ///
    /// # Safety
    ///
    /// `r`, `gated` and `nrm` must address `n_rows * wide` f32 values and the rest the sizes
    /// above, on the stream's device.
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
            other => {
                return Err(Error::invalid("n-gram convolution", format!("taps of type {other}")));
            }
        };
        if dims.n_segs == 0 || dims.max_seg_rows == 0 {
            return Ok(());
        }
        let chunk_rows = 32u32;
        let args = Self::conv_args(
            step,
            r,
            gated,
            nrm,
            taps,
            history,
            slot_stride,
            0,
            taps_f16,
            &shape,
            chunk_rows,
            0,
        );
        let grid =
            [shape.wide().div_ceil(256), dims.max_seg_rows.div_ceil(chunk_rows), dims.n_segs];
        self.check_grid("n-gram convolution", grid)?;
        // SAFETY: the argument list matches q4_ngram_conv.comp.
        unsafe { self.ngram_conv.launch(stream, grid, args) }
    }

    /// The commit of the n-gram history: it becomes the last `back` of (the old history, then
    /// the `nrm` of the accepted rows). `which` selects the segments as in
    /// `LayerKernels::conv_commit`.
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
        let args = Self::conv_args(
            step,
            DevicePtr::NULL,
            DevicePtr::NULL,
            nrm,
            DevicePtr::NULL,
            history,
            slot_stride,
            1,
            0,
            &shape,
            0,
            which as u32,
        );
        let grid = [shape.wide().div_ceil(256), dims.n_segs, 1];
        self.check_grid("n-gram commit", grid)?;
        // SAFETY: the argument list matches q4_ngram_conv.comp.
        unsafe { self.ngram_conv.launch(stream, grid, args) }
    }

    /// The indexer of one attention layer for the rows of a step: the queries
    /// `u[row][e] = rope(rms(iq[row][e]) * q_norm)` and the pooled keys of the blocks the
    /// segments complete (the mean of a block's raw keys through the RMS norm with `k_norm` and
    /// the rotation of the block's first cell), written into the key pool, except those of a
    /// replay segment. The carried state is read, not written. The arguments are
    /// `ares_cuda::Q4Kernels::indexer_window`'s.
    ///
    /// # Safety
    ///
    /// Every pointer must address live memory of these sizes on the stream's device (f32 arrays
    /// 4-byte aligned, `carry` 8-byte aligned), and the key table must name a slot of `key_pool`
    /// for every entry the rows' blocks lie in.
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
        check_alignment("indexer", carry, 8)?;
        if carry_stride < shape.carry_len() || !carry_stride.is_multiple_of(2) {
            return Err(Error::invalid(
                "indexer",
                format!(
                    "a carried state of {carry_stride} values, {} are needed",
                    shape.carry_len()
                ),
            ));
        }
        let max_new_blocks = dims.max_seg_rows.div_ceil(shape.block).max(1);
        let queries = if iq.is_some() { u64::from(dims.n_rows) } else { 0 };
        let items =
            queries * u64::from(shape.n_head) + u64::from(dims.n_segs) * u64::from(max_new_blocks);
        let items = u32::try_from(items).map_err(|_| Error::invalid("indexer", "too many rows"))?;
        if dims.n_rows == 0 || items == 0 {
            return Ok(());
        }
        let args = IndexerArgs {
            step,
            attn_rows,
            iq: iq.unwrap_or(DevicePtr::NULL),
            raw,
            q_norm,
            k_norm,
            rope,
            u_out,
            carry,
            carry_stride,
            key_table,
            key_pool,
            cfg: shape.config(format) | norm.config(),
            mode: 0,
            eps: norm.eps(),
            max_new_blocks,
            ..IndexerArgs::default()
        };
        // SAFETY: the argument list matches q4_indexer.comp; the ranges are the caller's.
        unsafe { self.indexer.launch(stream, self.grid(items), args.args()) }
    }

    /// The commit of the carried indexer state of one attention layer: the raw keys of the
    /// cells of the block that is unfinished after the accepted rows, and the rotation of its
    /// first cell. `which` selects the segments as in `LayerKernels::conv_commit`.
    ///
    /// # Safety
    ///
    /// `raw` and `rope` must still hold what the window of the step read; the rest as
    /// [`Q4Kernels::indexer_window`].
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
        check_alignment("indexer", carry, 8)?;
        if dims.n_segs == 0 || shape.block == 1 {
            return Ok(());
        }
        let args = IndexerArgs {
            step,
            attn_rows,
            raw,
            rope,
            carry,
            carry_stride,
            cfg: shape.config(KeyFormat::F32),
            mode: 1,
            which: which as u32,
            ..IndexerArgs::default()
        };
        self.check_grid("indexer commit", [dims.n_segs, 1, 1])?;
        // SAFETY: the argument list matches q4_indexer.comp.
        unsafe { self.indexer.launch(stream, [dims.n_segs, 1, 1], args.args()) }
    }

    /// The scores of the blocks the rows `row0 .. row0 + n_rows` of the step see:
    /// `scores[i][j] = sum_e max(0, u[row0 + i][e] . P[j])` for the complete blocks `j` of the
    /// row's sequence, with the pooled keys read from the key pool in its format. A row within
    /// the dense limit scores nothing and its part of `scores` is not written. `max_blocks` is
    /// the distance between the rows in `scores` and at least the blocks of the longest row.
    ///
    /// `weights` (`[row][n_head]` f32, for the rows of the step like `u`) says how much each head
    /// of a row counts, with a sign: `sum_e w[row0 + i][e] * max(0, u[row0 + i][e] . P[j])`.
    /// `None`: every head counts 1.
    ///
    /// # Safety
    ///
    /// `attn_rows`, `u` (`[row][n_head][key_dim]` f32) and `weights` must cover the rows of the
    /// launch, `scores` `n_rows * max_blocks` f32, and the key table and pool every block the rows see,
    /// on the stream's device.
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
        let [indexer, scores_rows] = match weights {
            Some(_) => self.weighted()?,
            None => [&self.indexer, &self.scores_rows],
        };
        let weights = weights.unwrap_or(DevicePtr::NULL);
        // The rows of a prompt read each key once for eight of them (`q4_scores_rows.comp`, whose
        // shared memory holds four heads of 128 of each). A decode step keeps the kernel of one
        // row: its bits do not depend on the rows beside it.
        if n_rows > MAX_BATCH
            && shape.n_head <= 4
            && shape.key_dim <= 128
            && shape.key_dim.is_multiple_of(4)
        {
            let args = Args::new()
                .ptr(attn_rows)
                .ptr(u)
                .ptr(key_table)
                .ptr(key_pool)
                .ptr(scores)
                .u64(shape.config(format))
                .u32(row0)
                .u32(n_rows)
                .u32(max_blocks)
                .u32(shape.dense_limit())
                .ptr(weights);
            let grid = [max_blocks.div_ceil(128), n_rows.div_ceil(8), 1];
            self.check_grid("block scores", grid)?;
            // SAFETY: the argument list matches q4_scores_rows.comp; the ranges are the caller's.
            return unsafe { scores_rows.launch(stream, grid, args) };
        }
        let args = IndexerArgs {
            attn_rows,
            iq: u,
            raw: weights,
            q_norm: scores,
            key_table,
            key_pool,
            cfg: shape.config(format),
            mode: 2,
            max_new_blocks: row0,
            which: max_blocks,
            dense_limit: shape.dense_limit(),
            ..IndexerArgs::default()
        };
        // An invocation per block, 64 to a workgroup (the workgroup size of the shader).
        let grid = [max_blocks.div_ceil(64), n_rows, 1];
        self.check_grid("block scores", grid)?;
        // SAFETY: the argument list matches q4_indexer.comp.
        unsafe { indexer.launch(stream, grid, args.args()) }
    }

    /// The score kernels for rows with a weight for each head.
    fn weighted(&self) -> Result<[&Function; 2]> {
        let made = self.weighted.get_or_init(|| {
            let weighted =
                |image: &[u8]| Module::load(&self.device, image)?.function_with("main", &[(0, 1)]);
            Ok([weighted(INDEXER)?, weighted(SCORES_ROWS)?])
        });
        made.as_ref().map(|[one, many]| [one, many]).map_err(Clone::clone)
    }

    fn select_kernel(&self) -> Result<&Function> {
        self.select.as_ref().ok_or_else(|| Error::Unsupported {
            device: self.device.info().name.clone(),
            reason: format!(
                "the indexer's selection needs {SELECT_SHARED_BYTES} bytes of shared memory; \
                 the device has {}",
                self.device.physical().max_shared_memory
            ),
        })
    }

    /// The cells the rows `row0 .. row0 + n_rows` attend to, as two ascending lists of ranges
    /// per row: the cells in converted entries of the attention tables, then those in exact
    /// entries, as `(start, end, cells of the list before the range)` triples. The arguments
    /// and results are `ares_cuda::Q4Kernels::select`'s: `scores` from
    /// [`Q4Kernels::block_scores`], `score_stride` apart; `tables` the attention tables or
    /// `None` when every entry is of one kind; `lists` `cap` triples per row; `counts` 4 `u32`
    /// per row (ranges and cells of each list). A row within the dense limit gets all its
    /// cells.
    ///
    /// # Safety
    ///
    /// The buffers must be live on the stream's device and of these sizes; no row of the launch
    /// may see more than [`SELECT_MAX_BLOCKS`] blocks. The scores of a row of more than 32 768
    /// blocks are used up, as `ares_cuda::Q4Kernels::select` says: score the rows again before
    /// another selection.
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
        let function = self.select_kernel()?;
        if n_rows == 0 {
            return Ok(());
        }
        if cap == 0 {
            return Err(Error::invalid("selection", "no room for ranges"));
        }
        // `last`: the capacity of the lists, or the round of the chunks.
        let args = |mode: u32, last: u32| {
            Args::new()
                .ptr(attn_rows)
                .ptr(scores)
                .ptr(tables.unwrap_or(DevicePtr::NULL))
                .ptr(lists)
                .ptr(counts)
                .u64(shape.config(KeyFormat::F32))
                .u32(mode)
                .u32(row0)
                .u32(score_stride)
                .u32(shape.top_k)
                .u32(rule as u32)
                .u32(last)
        };
        // One workgroup reads the scores of its row nine times, so the long rows are picked in
        // chunks of 8192 blocks first, a workgroup each, as CUDA's are: the chunks leave their
        // best blocks, and rounds pick among those until at most 32 768 are left.
        let picks = shape.most_picks();
        let chunked = score_stride > SELECT_CHUNKED_FROM && picks <= SELECT_CHUNK_PICKS;
        if chunked {
            let mut chunks = score_stride.div_ceil(SELECT_CHUNK);
            let mut round = 0;
            loop {
                let grid = [chunks, n_rows, 1];
                self.check_grid("selection in chunks", grid)?;
                // SAFETY: the argument list matches q4_select.comp; every row's chunks are within
                // its stride of the scores.
                unsafe { function.launch(stream, grid, args(2, round))? };
                if chunks * picks <= SELECT_CHUNKED_FROM {
                    break;
                }
                chunks = chunks.div_ceil(SELECT_CHUNK / picks);
                round += 1;
            }
        }
        self.check_grid("selection", [n_rows, 1, 1])?;
        // SAFETY: the argument list matches q4_select.comp.
        unsafe { function.launch(stream, [n_rows, 1, 1], args(if chunked { 3 } else { 0 }, cap)) }
    }

    /// Hands the lists of [`Q4Kernels::select`] to the attention kernels: each list is cut
    /// into its reserved pieces of about equal numbers of cells at range boundaries, and the
    /// items of a piece get their `ranges_off`, `n_ranges` and `total`; a piece without a range
    /// gets `total = 0`. The arguments are `ares_cuda::Q4Kernels::hand_over`'s.
    ///
    /// # Safety
    ///
    /// The records must name items and ranges inside the plan's arrays, on the stream's device,
    /// and no other launch may read the plan in between.
    pub unsafe fn hand_over(
        &self,
        stream: &Stream,
        hands: DevicePtr,
        counts: DevicePtr,
        ranges: DevicePtr,
        items: DevicePtr,
        n_rows: u32,
    ) -> Result<()> {
        let function = self.select_kernel()?;
        if n_rows == 0 {
            return Ok(());
        }
        let args = Args::new()
            .ptr(hands)
            .ptr(counts)
            .ptr(ranges)
            .ptr(items)
            .ptr(DevicePtr::NULL)
            .u64(0)
            .u32(1);
        self.check_grid("hand-over", [n_rows, 1, 1])?;
        // SAFETY: the argument list matches q4_select.comp.
        unsafe { function.launch(stream, [n_rows, 1, 1], args) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn flash_next() -> NgramShape {
        NgramShape {
            n_stream: 4,
            n_embd: 2560,
            heads: 16,
            row_dim: 160,
            ty: GgmlType::IQ4_NL,
            factor: 1.0,
            conv_kernel: 4,
            dilation: 3,
        }
    }

    #[test]
    fn the_ngram_shape_has_cudas_sizes() {
        let s = flash_next();
        assert_eq!(s.wide(), 10240);
        assert_eq!(s.back(), 9);
        assert_eq!(s.table_row_bytes(), 5 * 18);
        assert_eq!(s.fetched_row_bytes(), 1440);
        assert!(s.check().is_ok());
        assert!(NgramShape { conv_kernel: 9, ..s }.check().is_err());
        assert!(NgramShape { heads: 15, ..s }.check().is_err());
        // Every type of a table whose blocks divide a row is taken; a row of 160 values is not
        // whole blocks of the 256-value types, and a type without weights is refused.
        for ty in ares_core::ggml_type::ALL_TYPES {
            let fits = ty.is_table() && 160 % ty.block_values() == 0;
            assert_eq!(NgramShape { ty, ..s }.check().is_ok(), fits, "{ty}");
        }
        assert!(NgramShape { ty: GgmlType::Q6_K, row_dim: 256, heads: 10, ..s }.check().is_ok());
    }

    /// The widths of `ares_cuda`'s check (#254): any key width up to 256 and up to 8192 query
    /// values a row.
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
}
