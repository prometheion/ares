//! The kernels of the DFlash drafter (`kernels/dflash.cu`): its taps, the
//! dynamic convolution, the per-head norm and rotary turn, the ring of keys
//! and values per sequence, the attention of a block over its ring and itself,
//! the best candidates of each row, and the selector with the walk that makes
//! the drafts. The products are the weight kernels of [`Kernels`](crate::Kernels).

use crate::device::Device;
use crate::error::{Result, invalid};
use crate::memory::DevicePtr;
use crate::module::{Args, Function, Module};
use crate::stream::Stream;

/// The module `build.rs` compiled from `kernels/dflash.cu`.
static IMAGE: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/dflash.fatbin"));

/// Threads of the kernels with one thread per value.
const THREADS: u32 = 256;

/// The head size the attention takes.
pub const DFLASH_HEAD_DIM: u32 = 128;
/// The longest block the attention takes.
pub const DFLASH_MAX_BLOCK: u32 = 16;
/// The most queries of one K/V head the attention takes: the heads it serves times the rows of the
/// block (`ARES_DFLASH_ATT_WARPS * ARES_DFLASH_ATT_QPW` in the kernel).
pub const DFLASH_ATTEND_QUERIES: u32 = 64;
/// The ring cells of one block of the attention's first stage (`ARES_DFLASH_ATT_CHUNK`).
pub const DFLASH_ATTEND_CHUNK: u32 = 256;
/// The floats of the attention's partial result of one query and chunk (`ARES_DFLASH_ATT_PART`).
const ATTEND_PART_FLOATS: u64 = 132;
/// The shared memory of a block of the attention's first stage, besides its queries: a tile of 32
/// cells of K (rows padded to 136 halves) and V.
const ATTEND_TILE_BYTES: u32 = 32 * 136 * 2 + 32 * 128 * 2;
/// The most candidates per position and the largest rank of the selector.
pub const DFLASH_MAX_TOP_K: u32 = 16;
pub const DFLASH_MAX_RANK: u32 = 256;
/// The columns of one chunk of [`DflashKernels::top`]'s first stage
/// (`ARES_DFLASH_TOP_CHUNK` in the kernel).
pub const DFLASH_TOP_CHUNK: u32 = 2048;
/// The most chunks of a row that the second stage of the top merges: its candidates go through
/// 48 KiB of shared memory (`chunks * k * 8` bytes).
const TOP_MAX_CHUNKS: u32 = 384;

/// The scratch bytes [`DflashKernels::top`] needs for `rows` rows of `n` columns and the best
/// `k`: the candidates of every chunk, a column and a value each.
pub fn dflash_top_scratch_bytes(rows: u32, n: u32, k: u32) -> u64 {
    u64::from(rows) * u64::from(n.div_ceil(DFLASH_TOP_CHUNK)) * u64::from(k) * 8
}

/// The chunks of the attention's first stage over a ring window of `window` cells: those of the
/// ring's cells, and one for the block's own rows.
fn attend_chunks(window: u32) -> u32 {
    window.div_ceil(DFLASH_ATTEND_CHUNK) + 1
}

/// The scratch bytes [`DflashKernels::attend`] needs for `sequences` blocks of `block` rows of
/// `heads` heads over a window of `window` cells: the partial result of every query and chunk.
pub fn dflash_attend_scratch_bytes(sequences: u32, heads: u32, block: u32, window: u32) -> u64 {
    u64::from(sequences)
        * u64::from(heads)
        * u64::from(block)
        * u64::from(attend_chunks(window))
        * ATTEND_PART_FLOATS
        * 4
}

/// One sequence of a pass, as [`DflashKernels::attend`] reads it: its slot,
/// the position of its block's first row, and the first position its ring
/// holds a cell of.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DflashSeq {
    pub slot: u32,
    pub position: u32,
    pub from: u32,
}

impl DflashSeq {
    pub const BYTES: usize = 16;

    pub fn to_bytes(&self) -> [u8; 16] {
        let mut out = [0u8; 16];
        for (i, v) in [self.slot, self.position, self.from, 0].into_iter().enumerate() {
            out[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }
        out
    }
}

/// One sequence for [`DflashKernels::select`]: its newest token, the row of
/// the step record that takes its first draft (`u32::MAX` for none), how many
/// drafts its window takes, and where they go in the host's list.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DflashSelect {
    pub newest: u32,
    pub record_row: u32,
    pub wanted: u32,
    pub place: u32,
}

impl DflashSelect {
    pub const BYTES: usize = 16;

    pub fn to_bytes(&self) -> [u8; 16] {
        let mut out = [0u8; 16];
        let words = [self.newest, self.record_row, self.wanted, self.place];
        for (i, v) in words.into_iter().enumerate() {
            out[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }
        out
    }
}

/// One node of the best-first draft tree of a pass (`ares_dflash_tree`): the
/// token, its parent node in the window (`-1` for a child of the newest token,
/// `-2` for an unused place), its depth and the chance of its path.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct DflashTreeNode {
    pub token: u32,
    pub parent: i32,
    pub depth: u32,
    pub chance: f32,
}

impl DflashTreeNode {
    pub const BYTES: usize = 16;

    pub fn from_bytes(bytes: &[u8]) -> Self {
        let word = |at: usize| u32::from_le_bytes(bytes[at..at + 4].try_into().expect("4 bytes"));
        Self {
            token: word(0),
            parent: word(4) as i32,
            depth: word(8),
            chance: f32::from_bits(word(12)),
        }
    }
}

/// The shape of the ring of keys and values: per slot and layer the keys of
/// `cells` cells, then their values, `kv` f16 values per cell.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ring {
    pub ptr: DevicePtr,
    pub layers: u32,
    pub cells: u32,
    pub kv: u32,
}

impl Ring {
    /// The bytes of one slot's ring.
    pub fn slot_bytes(layers: u32, cells: u32, kv: u32) -> u64 {
        u64::from(layers) * 2 * u64::from(cells) * u64::from(kv) * 2
    }
}

/// The selector's tables and sizes, for [`DflashKernels::select`].
#[derive(Clone, Copy, Debug)]
pub struct Selector {
    pub successor: DevicePtr,
    pub predecessor: DevicePtr,
    /// The ggml type id of the tables and the bytes of one row.
    pub ty: u32,
    pub row_bytes: u32,
    pub rank: u32,
    pub top_k: u32,
}

/// The drafter's kernels on one device.
#[derive(Clone, Debug)]
pub struct DflashKernels {
    tap: Function,
    conv: Function,
    head_norm_rope: Function,
    head_norm_rope_qk: Function,
    final_norm: Function,
    ring_write: Function,
    attend_part: Function,
    attend_merge: Function,
    swiglu: Function,
    top_part: Function,
    top_merge: Function,
    lattice: Function,
    walk: Function,
    tree: Function,
}

fn blocks(values: u32) -> u32 {
    values.div_ceil(THREADS)
}

impl DflashKernels {
    pub fn load(device: &Device) -> Result<Self> {
        let module = Module::load(device, IMAGE)?;
        let attend_part = module.function("ares_dflash_attend_part")?;
        // The queries of a block go to shared memory with a tile: past the 48 KiB of a launch.
        attend_part.allow_dynamic_shared(DFLASH_ATTEND_QUERIES * 128 * 4 + ATTEND_TILE_BYTES)?;
        Ok(Self {
            tap: module.function("ares_dflash_tap")?,
            conv: module.function("ares_dflash_conv")?,
            head_norm_rope: module.function("ares_dflash_head_norm_rope")?,
            head_norm_rope_qk: module.function("ares_dflash_head_norm_rope_qk")?,
            final_norm: module.function("ares_dflash_final_norm")?,
            ring_write: module.function("ares_dflash_ring_write")?,
            attend_part,
            attend_merge: module.function("ares_dflash_attend_merge")?,
            swiglu: module.function("ares_dflash_swiglu")?,
            top_part: module.function("ares_dflash_top_part")?,
            top_merge: module.function("ares_dflash_top_merge")?,
            lattice: module.function("ares_dflash_lattice")?,
            walk: module.function("ares_dflash_walk")?,
            tree: module.function("ares_dflash_tree")?,
        })
    }

    /// `dst` row `r` (rows `dst_pitch` values apart) = the mean over `n`
    /// streams of `src` row `r`: stream `s` starts `stream_pitch` values after
    /// stream `s - 1`, its rows are `row_pitch` values apart. One stream is a
    /// copy.
    ///
    /// # Safety
    ///
    /// The ranges named must be f32 memory of the stream's device.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn tap(
        &self,
        stream: &Stream,
        src: DevicePtr,
        n: u32,
        stream_pitch: u64,
        row_pitch: u32,
        dst: DevicePtr,
        dst_pitch: u32,
        d: u32,
        rows: u32,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let args = Args::new()
            .ptr(src)
            .u32(n)
            .u64(stream_pitch)
            .u32(row_pitch)
            .ptr(dst)
            .u32(dst_pitch)
            .u32(d);
        // SAFETY: the arguments match the kernel; the ranges are the caller's.
        unsafe { self.tap.launch(stream, [blocks(d), rows, 1], [THREADS, 1, 1], 0, args) }
    }

    /// The dynamic convolution of `side` (0 before, 1 after) over `rows` rows
    /// of `d` values in blocks of `block`, into `y`: see `kernels/dflash.cu`.
    ///
    /// # Safety
    ///
    /// `x` and `y` hold `rows * d` f32, `dynamic` `rows` rows of
    /// `d / group * kernel * 2`, `base` `d * kernel * 2`; `y` overlaps nothing.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn conv(
        &self,
        stream: &Stream,
        x: DevicePtr,
        dynamic: DevicePtr,
        base: DevicePtr,
        y: DevicePtr,
        d: u32,
        group: u32,
        kernel: u32,
        side: u32,
        block: u32,
        rows: u32,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let args = Args::new()
            .ptr(x)
            .ptr(dynamic)
            .ptr(base)
            .ptr(y)
            .u32(d)
            .u32(group)
            .u32(kernel)
            .u32(side)
            .u32(block);
        // SAFETY: as documented.
        unsafe { self.conv.launch(stream, [blocks(d), rows, 1], [THREADS, 1, 1], 0, args) }
    }

    /// The norm of each head (when `norm` is some weights) and the rotary turn
    /// of its pairs by the row's position, in place.
    ///
    /// # Safety
    ///
    /// `x` holds `rows * heads * dim` f32, `positions` `rows` u32, `norm`
    /// `dim` f32.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn head_norm_rope(
        &self,
        stream: &Stream,
        x: DevicePtr,
        norm: Option<DevicePtr>,
        heads: u32,
        dim: u32,
        positions: DevicePtr,
        base: f32,
        eps: f32,
        rows: u32,
    ) -> Result<()> {
        if !dim.is_multiple_of(64) || dim > 512 {
            return Err(invalid("dflash heads", format!("heads of {dim} values")));
        }
        if rows == 0 {
            return Ok(());
        }
        let args = Args::new()
            .ptr(x)
            .ptr(norm.unwrap_or(DevicePtr::NULL))
            .u32(heads)
            .u32(dim)
            .ptr(positions)
            .f32(base)
            .f32(eps)
            .u32(u32::from(norm.is_some()));
        // SAFETY: as documented.
        unsafe { self.head_norm_rope.launch(stream, [heads, rows, 1], [dim / 2, 1, 1], 0, args) }
    }

    /// [`DflashKernels::head_norm_rope`] of the heads of `q` (`q_heads` in each of its rows, norm
    /// weights `q_norm`) and of `k` (`k_heads`, `k_norm`) in one launch, each head as it would be
    /// alone: the same bits. A norm of `None` is no norm of that tensor's heads.
    ///
    /// # Safety
    ///
    /// `q` holds `rows * q_heads * dim` f32, `k` `rows * k_heads * dim`, `positions` `rows` u32,
    /// each norm `dim` f32; `q` and `k` overlap nothing.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn head_norm_rope_qk(
        &self,
        stream: &Stream,
        q: DevicePtr,
        q_norm: Option<DevicePtr>,
        q_heads: u32,
        k: DevicePtr,
        k_norm: Option<DevicePtr>,
        k_heads: u32,
        dim: u32,
        positions: DevicePtr,
        base: f32,
        eps: f32,
        rows: u32,
    ) -> Result<()> {
        if !dim.is_multiple_of(64) || dim > 512 {
            return Err(invalid("dflash heads", format!("heads of {dim} values")));
        }
        if rows == 0 {
            return Ok(());
        }
        let args = Args::new()
            .ptr(q)
            .ptr(q_norm.unwrap_or(DevicePtr::NULL))
            .u32(q_heads)
            .ptr(k)
            .ptr(k_norm.unwrap_or(DevicePtr::NULL))
            .u32(k_heads)
            .u32(dim)
            .ptr(positions)
            .f32(base)
            .f32(eps);
        let grid = [q_heads + k_heads, rows, 1];
        // SAFETY: as documented.
        unsafe { self.head_norm_rope_qk.launch(stream, grid, [dim / 2, 1, 1], 0, args) }
    }

    /// The final norm of a pass: rows `1 ..= positions` of each of `sequences` blocks of `block`
    /// rows of `n` values at `x` (`y = x / sqrt(mean(x^2) + eps) * weight`), one after the other
    /// into `y`, as `Kernels::rms_norm_f32` norms each (the same bits), in one launch. `weight`
    /// holds `n` values or is [`DevicePtr::NULL`].
    ///
    /// # Safety
    ///
    /// `x` holds `sequences * block` rows, `y` `sequences * positions` rows, `weight` `n` f32;
    /// `positions < block`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn final_norm(
        &self,
        stream: &Stream,
        x: DevicePtr,
        weight: DevicePtr,
        y: DevicePtr,
        n: u32,
        block: u32,
        positions: u32,
        sequences: u32,
        eps: f32,
    ) -> Result<()> {
        if positions == 0 || positions >= block {
            return Err(invalid(
                "dflash final norm",
                format!("{positions} positions in a block of {block} rows"),
            ));
        }
        if n == 0 || sequences == 0 {
            return Ok(());
        }
        let args = Args::new().ptr(x).ptr(weight).ptr(y).u32(n).u32(block).u32(positions).f32(eps);
        // SAFETY: as documented.
        unsafe {
            self.final_norm.launch(stream, [sequences * positions, 1, 1], [THREADS, 1, 1], 0, args)
        }
    }

    /// Writes rows of keys and values (`kv` f32 each) into `ring` at layer
    /// `layer`, the slot and position of each row read from `slots` and
    /// `positions` (a slot `u32::MAX` is skipped).
    ///
    /// # Safety
    ///
    /// The arrays hold `rows` entries; every slot named has its ring.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn ring_write(
        &self,
        stream: &Stream,
        k: DevicePtr,
        v: DevicePtr,
        ring: &Ring,
        slots: DevicePtr,
        positions: DevicePtr,
        layer: u32,
        rows: u32,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let args = Args::new()
            .ptr(k)
            .ptr(v)
            .ptr(ring.ptr)
            .ptr(slots)
            .ptr(positions)
            .u32(layer)
            .u32(ring.layers)
            .u32(ring.cells)
            .u32(ring.kv);
        // SAFETY: as documented.
        unsafe { self.ring_write.launch(stream, [rows, 1, 1], [THREADS, 1, 1], 0, args) }
    }

    /// Attention of `sequences` blocks of `block` rows: queries `q` (rows of
    /// `heads * 128`), the block's keys and values `k`, `v` (rows of
    /// `kv_heads * 128`), the ring's cells of the last `window` positions, into
    /// `out` (rows of `heads * 128`). `seqs` holds a [`DflashSeq`] per block.
    /// A row attends every row of its block, or with `causal` the rows up to
    /// its own.
    ///
    /// Two launches: a block per K/V head and chunk of 256 ring cells (and one for the block's
    /// rows) reads its cells once for all the queries of the head and leaves a partial result per
    /// query in `scratch`, which the second launch combines in the order of the chunks
    /// ([`dflash_attend_scratch_bytes`] bytes).
    ///
    /// # Safety
    ///
    /// Every buffer holds what is named above, on the stream's device.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn attend(
        &self,
        stream: &Stream,
        q: DevicePtr,
        k: DevicePtr,
        v: DevicePtr,
        ring: &Ring,
        out: DevicePtr,
        seqs: DevicePtr,
        scratch: DevicePtr,
        layer: u32,
        window: u32,
        block: u32,
        causal: bool,
        heads: u32,
        kv_heads: u32,
        sequences: u32,
    ) -> Result<()> {
        if kv_heads == 0
            || !heads.is_multiple_of(kv_heads)
            || ring.kv != kv_heads * DFLASH_HEAD_DIM
            || block == 0
            || block > DFLASH_MAX_BLOCK
            || window == 0
            || heads / kv_heads * block > DFLASH_ATTEND_QUERIES
        {
            return Err(invalid(
                "dflash attention",
                format!(
                    "{heads} heads over {kv_heads} K/V heads in rows of {}, blocks of {block}, \
                     a window of {window}: the kernel takes blocks of 1 to {DFLASH_MAX_BLOCK} \
                     rows and at most {DFLASH_ATTEND_QUERIES} queries per K/V head",
                    ring.kv
                ),
            ));
        }
        if sequences == 0 {
            return Ok(());
        }
        let scale = 1.0 / (DFLASH_HEAD_DIM as f32).sqrt();
        let chunks = attend_chunks(window);
        let queries = heads / kv_heads * block;
        let shared = queries * DFLASH_HEAD_DIM * 4 + ATTEND_TILE_BYTES;
        let args = Args::new()
            .ptr(q)
            .ptr(k)
            .ptr(v)
            .ptr(ring.ptr)
            .ptr(scratch)
            .ptr(seqs)
            .u32(layer)
            .u32(ring.layers)
            .u32(ring.cells)
            .u32(window)
            .u32(block)
            .u32(heads)
            .u32(kv_heads)
            .u32(causal.into())
            .f32(scale);
        // SAFETY: as documented.
        unsafe {
            self.attend_part.launch(
                stream,
                [sequences, kv_heads, chunks],
                [THREADS, 1, 1],
                shared,
                args,
            )?;
        }
        let args = Args::new()
            .ptr(scratch)
            .ptr(out)
            .ptr(seqs)
            .u32(window)
            .u32(block)
            .u32(heads)
            .u32(chunks);
        // SAFETY: as documented.
        unsafe {
            self.attend_merge.launch(stream, [sequences * heads * block, 1, 1], [32, 1, 1], 0, args)
        }
    }

    /// `out = silu(gate) * up` over `n` values.
    ///
    /// # Safety
    ///
    /// Each buffer holds `n` f32.
    pub unsafe fn swiglu(
        &self,
        stream: &Stream,
        gate: DevicePtr,
        up: DevicePtr,
        out: DevicePtr,
        n: u32,
    ) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        let args = Args::new().ptr(gate).ptr(up).ptr(out).u32(n);
        // SAFETY: as documented.
        unsafe { self.swiglu.launch(stream, [blocks(n), 1, 1], [THREADS, 1, 1], 0, args) }
    }

    /// The best `k` of the first `n` columns of each of `rows` rows of
    /// logits (`stride` apart), the best first (equal values by column), into
    /// `cols` and `vals` (`k` per row). Two stages: the best `k` of each chunk of
    /// [`DFLASH_TOP_CHUNK`] columns, then the best `k` of the chunks' candidates. Under the
    /// strict order of value, then column, the best `k` of a row is one list however the row
    /// is cut, so the result is that of a scan of the whole row. The logits are numbers,
    /// infinities included, never NaN.
    ///
    /// # Safety
    ///
    /// `logits` holds the rows, `cols` and `vals` `rows * k` entries, `scratch`
    /// [`dflash_top_scratch_bytes`] bytes.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn top(
        &self,
        stream: &Stream,
        logits: DevicePtr,
        n: u32,
        stride: u32,
        k: u32,
        cols: DevicePtr,
        vals: DevicePtr,
        scratch: DevicePtr,
        rows: u32,
    ) -> Result<()> {
        if k == 0 || k > n || k > DFLASH_MAX_TOP_K {
            return Err(invalid("dflash candidates", format!("the best {k} of {n} columns")));
        }
        let chunks = n.div_ceil(DFLASH_TOP_CHUNK);
        if chunks > TOP_MAX_CHUNKS {
            return Err(invalid(
                "dflash candidates",
                format!("{n} columns; the top takes at most {}", TOP_MAX_CHUNKS * DFLASH_TOP_CHUNK),
            ));
        }
        if rows == 0 {
            return Ok(());
        }
        let count = chunks * k;
        let part_cols = scratch;
        let part_vals = scratch.offset(u64::from(rows) * u64::from(count) * 4);
        let args = Args::new().ptr(logits).u32(n).u32(stride).u32(k).ptr(part_cols).ptr(part_vals);
        // SAFETY: as documented.
        unsafe { self.top_part.launch(stream, [rows, chunks, 1], [THREADS, 1, 1], 0, args)? };
        let args = Args::new().ptr(part_cols).ptr(part_vals).u32(count).u32(k).ptr(cols).ptr(vals);
        // SAFETY: as documented; the second stage reads what the first wrote.
        unsafe { self.top_merge.launch(stream, [rows, 1, 1], [32, 1, 1], count * 8, args) }
    }

    /// The selector and the walk for `sequences` passes of `positions` draft
    /// positions each: see `kernels/dflash.cu`. The scores of the positions are
    /// made in parallel (a block each), then the walk of each sequence follows
    /// them. `seqs` holds a
    /// [`DflashSelect`] per sequence; `lattice` receives `k + k * k` f32 per
    /// sequence and position; the drafts go into `record_tokens` and `drafts`,
    /// their shares into `probs`.
    ///
    /// # Safety
    ///
    /// Every buffer holds what is named; the tables hold a row for every token
    /// the candidates and the newest tokens name.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn select(
        &self,
        stream: &Stream,
        cols: DevicePtr,
        vals: DevicePtr,
        gate: DevicePtr,
        head_tokens: DevicePtr,
        selector: &Selector,
        positions: u32,
        seqs: DevicePtr,
        lattice: DevicePtr,
        record_tokens: DevicePtr,
        drafts: DevicePtr,
        probs: DevicePtr,
        sequences: u32,
    ) -> Result<()> {
        if selector.top_k > DFLASH_MAX_TOP_K || selector.rank > DFLASH_MAX_RANK {
            return Err(invalid(
                "dflash selector",
                format!("{} candidates and a rank of {}", selector.top_k, selector.rank),
            ));
        }
        if sequences == 0 || positions == 0 {
            return Ok(());
        }
        let args = Args::new()
            .ptr(cols)
            .ptr(vals)
            .ptr(gate)
            .ptr(head_tokens)
            .ptr(selector.successor)
            .ptr(selector.predecessor)
            .u32(selector.ty)
            .u32(selector.row_bytes)
            .u32(selector.rank)
            .u32(selector.top_k)
            .u32(positions)
            .ptr(seqs)
            .ptr(lattice);
        // SAFETY: as documented.
        unsafe {
            self.lattice.launch(stream, [positions, sequences, 1], [THREADS, 1, 1], 0, args)?;
        }
        let args = Args::new()
            .ptr(cols)
            .ptr(head_tokens)
            .u32(selector.top_k)
            .u32(positions)
            .ptr(seqs)
            .ptr(lattice)
            .ptr(record_tokens)
            .ptr(drafts)
            .ptr(probs);
        // SAFETY: as documented; the walk reads what the lattice kernel wrote.
        unsafe { self.walk.launch(stream, [sequences, 1, 1], [32, 1, 1], 0, args) }
    }

    /// Fills the best-first draft trees of `sequences` passes from the lattice
    /// [`DflashKernels::select`] kept: per place one [`DflashTreeNode`] per
    /// node, the nodes in best-first order.
    ///
    /// # Safety
    ///
    /// `vals`, `lattice` and `seqs` are those of the selector pass, and `tree`
    /// holds a node for every draft row of the pass.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn tree(
        &self,
        stream: &Stream,
        vals: DevicePtr,
        lattice: DevicePtr,
        seqs: DevicePtr,
        k: u32,
        positions: u32,
        tree: DevicePtr,
        sequences: u32,
    ) -> Result<()> {
        if sequences == 0 {
            return Ok(());
        }
        if k == 0 || k > DFLASH_MAX_TOP_K {
            return Err(invalid(
                "dflash tree",
                format!("{k} candidates; the tree kernel takes 1 to {DFLASH_MAX_TOP_K}"),
            ));
        }
        let args = Args::new().ptr(vals).ptr(lattice).ptr(seqs).u32(k).u32(positions).ptr(tree);
        // SAFETY: as documented.
        unsafe { self.tree.launch(stream, [sequences, 1, 1], [32, 1, 1], 0, args) }
    }
}
