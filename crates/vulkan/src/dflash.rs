//! The kernels of the DFlash drafter (`shaders/dflash_*.comp`): its taps of the model's
//! residual stream, the dynamic convolution, the per-head norm and rotary turn, the ring of keys
//! and values per sequence, the attention of a block over its ring and itself, SwiGLU, the best
//! candidates of each row, the selector with the walk that makes the drafts, and the draft tree.
//! The counterpart of `ares_cuda::DflashKernels` with the same entry points and arguments; the
//! products are the weight kernels of [`Kernels`](crate::Kernels).
//!
//! The family's load refuses a device without the layer kernels' features (subgroups that are a
//! multiple of 32 wide), without `shaderFloat64` (the rotary angles are exact in double), or
//! whose workgroups cannot hold 256 invocations.

use std::sync::Arc;

use crate::device::Device;
use crate::error::{Error, Result};
use crate::kernels::grid_1d;
use crate::memory::{DeviceBuffer, DevicePtr};
use crate::module::{Args, Function, Module};
use crate::stream::Stream;
use crate::weights::upload_tables;

macro_rules! spv {
    ($name:literal) => {
        include_bytes!(concat!(env!("OUT_DIR"), "/", $name, ".spv")) as &[u8]
    };
}

static TAP: &[u8] = spv!("dflash_tap");
static CONV: &[u8] = spv!("dflash_conv");
static HEAD_NORM_ROPE: &[u8] = spv!("dflash_head_norm_rope");
static RING_WRITE: &[u8] = spv!("dflash_ring_write");
static ATTEND: &[u8] = spv!("dflash_attend");
static SWIGLU: &[u8] = spv!("dflash_swiglu");
static TOP: &[u8] = spv!("dflash_top");
static SELECT: &[u8] = spv!("dflash_select");
static TREE: &[u8] = spv!("dflash_tree");

/// Threads of the kernels with one thread per value.
const THREADS: u32 = 256;

/// The head size the attention takes.
pub const DFLASH_HEAD_DIM: u32 = 128;
/// The longest block the attention takes.
pub const DFLASH_MAX_BLOCK: u32 = 16;
/// The most candidates per position and the largest rank of the selector.
pub const DFLASH_MAX_TOP_K: u32 = 16;
pub const DFLASH_MAX_RANK: u32 = 256;

/// One sequence of a pass, as [`DflashKernels::attend`] reads it: its slot, the position of its
/// block's first row, and the first position its ring holds a cell of.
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

/// One sequence for [`DflashKernels::select`]: its newest token, the row of the step record that
/// takes its first draft (`u32::MAX` for none), how many drafts its window takes, and where they
/// go in the host's list.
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

/// One node of the best-first draft tree of a pass (`shaders/dflash_tree.comp`): the token, its
/// parent node in the window (`-1` for a child of the newest token, `-2` for an unused place),
/// its depth and the chance of its path.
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

/// The shape of the ring of keys and values: per slot and layer the keys of `cells` cells, then
/// their values, `kv` f16 values per cell.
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

/// Why the DFlash drafter's kernels cannot run on a device that reports these, if they cannot:
/// what the attention kernels need (the layer kernels' features, shuffled clusters a multiple of
/// 32 wide), `shaderFloat64`, and the invocations of the largest workgroup.
fn dflash_requirements(
    attention_unsupported: Option<&str>,
    shader_float64: bool,
    workgroup: u32,
) -> Option<String> {
    if let Some(reason) = attention_unsupported {
        Some(format!("the DFlash drafter's kernels need what the attention kernels need: {reason}"))
    } else if !shader_float64 {
        Some(
            "it lacks shaderFloat64: the DFlash drafter's rotary angles are double-precision \
             arithmetic that the host repeats for the reference"
                .to_owned(),
        )
    } else if workgroup < THREADS {
        Some(format!("its workgroups have {workgroup} invocations, at least {THREADS} are needed"))
    } else {
        None
    }
}

/// The drafter's kernels on one device.
#[derive(Clone, Debug)]
pub struct DflashKernels {
    device: Device,
    tap: Function,
    conv: Function,
    head_norm_rope: Function,
    ring_write: Function,
    attend: Function,
    swiglu: Function,
    top: Function,
    select: Function,
    tree: Function,
    /// The codebooks of the i-quants (`weights::upload_tables`), for the selector.
    tables: Arc<DeviceBuffer>,
}

fn blocks(values: u32) -> u32 {
    values.div_ceil(THREADS)
}

impl DflashKernels {
    pub fn load(device: &Device) -> Result<Self> {
        let physical = device.physical();
        if let Some(reason) = dflash_requirements(
            physical.attention_unsupported.as_deref(),
            physical.shader_float64,
            physical.max_workgroup_size,
        ) {
            return Err(Error::Unsupported { device: device.info().name.clone(), reason });
        }
        let main = |image: &[u8]| Module::load(device, image)?.function("main");
        Ok(Self {
            device: device.clone(),
            tap: main(TAP)?,
            conv: main(CONV)?,
            head_norm_rope: main(HEAD_NORM_ROPE)?,
            ring_write: main(RING_WRITE)?,
            attend: main(ATTEND)?,
            swiglu: main(SWIGLU)?,
            top: main(TOP)?,
            select: main(SELECT)?,
            tree: main(TREE)?,
            tables: upload_tables(device)?,
        })
    }

    /// The device these kernels are on.
    pub fn device(&self) -> &Device {
        &self.device
    }

    /// `dst` row `r` (rows `dst_pitch` values apart) = the mean over `n` streams of `src` row `r`:
    /// stream `s` starts `stream_pitch` values after stream `s - 1`, its rows are `row_pitch`
    /// values apart. One stream is a copy.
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
        unsafe { self.tap.launch(stream, [blocks(d), rows, 1], args) }
    }

    /// The dynamic convolution of `side` (0 before, 1 after) over `rows` rows of `d` values in
    /// blocks of `block`, into `y`: see `shaders/dflash_conv.comp`.
    ///
    /// # Safety
    ///
    /// `x` and `y` hold `rows * d` f32, `dynamic` `rows` rows of `d / group * kernel * 2`, `base`
    /// `d * kernel * 2`; `y` overlaps nothing.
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
        unsafe { self.conv.launch(stream, [blocks(d), rows, 1], args) }
    }

    /// The norm of each head (when `norm` is some weights) and the rotary turn in place:
    /// `x[head pair i, i + dim / 2]` turns by `positions[row] * base^(-2 i / dim)`, exact in
    /// double for a position below about 1.6 million (`|theta| < 2^20 * pi / 2`), the turn
    /// `sincos_f32` in `shaders/dflash_sincos.glsl`.
    ///
    /// # Safety
    ///
    /// `x` holds `rows * heads * dim` f32, `positions` `rows` u32, `norm` `dim` f32; `dim` is
    /// a multiple of 64 at most 512.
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
            return Err(Error::invalid("dflash heads", format!("heads of {dim} values")));
        }
        if rows == 0 {
            return Ok(());
        }
        // The frequency base^(-2/dim) in double, so that its i-th power rounded once to f32 is
        // the correctly rounded value (GLSL `pow` is not accurate enough at million-token
        // positions).
        let inv_freq = f64::from(base).powf(-2.0 / f64::from(dim));
        let args = Args::new()
            .ptr(x)
            .ptr(norm.unwrap_or(DevicePtr::NULL))
            .u32(heads)
            .u32(dim)
            .ptr(positions)
            .u64(inv_freq.to_bits())
            .f32(eps)
            .u32(u32::from(norm.is_some()));
        // SAFETY: as documented.
        unsafe { self.head_norm_rope.launch(stream, [heads, rows, 1], args) }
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
        let grid = grid_1d(blocks(n), self.device.physical().max_work_group_count[0]);
        // SAFETY: as documented.
        unsafe { self.swiglu.launch(stream, grid, args) }
    }

    /// Writes rows of keys and values (`kv` f32 each) into `ring` at layer `layer`, the slot and
    /// position of each row read from `slots` and `positions` (a slot `u32::MAX` is skipped).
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
        unsafe { self.ring_write.launch(stream, [rows, 1, 1], args) }
    }

    /// Attention of `sequences` blocks of `block` rows: row `r` of each block at position
    /// `position + r` reads the ring cells of positions `[max(from, position + r - window + 1,
    /// 0), position)` and the block's rows (all of them, or with `causal` rows up to its own),
    /// into `out`. Head `h` reads KV head `h / (heads / kv_heads)`; head size 128.
    ///
    /// # Safety
    ///
    /// `q` and `out` hold `sequences * block * heads * 128` f32, `k` and `v`
    /// `sequences * block * kv_heads * 128` f32, `seqs` holds a [`DflashSeq`] per sequence, and
    /// `ring` holds `ring.kv == kv_heads * 128` f16 values per cell of `sequences` slots.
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
        layer: u32,
        window: u32,
        block: u32,
        causal: bool,
        heads: u32,
        kv_heads: u32,
        sequences: u32,
    ) -> Result<()> {
        if ring.kv != kv_heads * DFLASH_HEAD_DIM || block > DFLASH_MAX_BLOCK || block > 32 {
            return Err(Error::invalid(
                "dflash attention",
                format!("{kv_heads} K/V heads in rows of {}, blocks of {block}", ring.kv),
            ));
        }
        if sequences == 0 {
            return Ok(());
        }
        let scale = 1.0 / (DFLASH_HEAD_DIM as f32).sqrt();
        let args = Args::new()
            .ptr(q)
            .ptr(k)
            .ptr(v)
            .ptr(ring.ptr)
            .ptr(out)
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
        unsafe { self.attend.launch(stream, [sequences, heads, block.div_ceil(4)], args) }
    }

    /// The best `k` columns of each row of `n` logits (rows `stride` f32 apart): the larger
    /// values first, equal values by the smaller column, into `cols` and `vals` (rows of `k`).
    ///
    /// # Safety
    ///
    /// `logits` holds `rows * stride` f32 and `cols`/`vals` `rows * k`; `k <= n`.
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
        rows: u32,
    ) -> Result<()> {
        if k == 0 || k > n {
            return Err(Error::invalid(
                "dflash candidates",
                format!("the best {k} of {n} columns"),
            ));
        }
        if rows == 0 {
            return Ok(());
        }
        let args = Args::new().ptr(logits).ptr(cols).ptr(vals).u32(n).u32(stride).u32(k);
        // SAFETY: as documented.
        unsafe { self.top.launch(stream, [rows, 1, 1], args) }
    }

    /// The selector and the walk for `sequences` passes of `positions` draft positions each:
    /// see `shaders/dflash_select.comp`. `seqs` holds a [`DflashSelect`] per sequence; `lattice`
    /// receives `k + k * k` f32 per sequence and position; the drafts go into `record_tokens`
    /// and `drafts`, their shares into `probs`.
    ///
    /// # Safety
    ///
    /// Every buffer holds what is named; the tables hold a row for every token the candidates
    /// and the newest tokens name.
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
            return Err(Error::invalid(
                "dflash selector",
                format!("{} candidates and a rank of {}", selector.top_k, selector.rank),
            ));
        }
        if sequences == 0 {
            return Ok(());
        }
        let args = Args::new()
            .ptr(cols)
            .ptr(vals)
            .ptr(gate)
            .ptr(head_tokens)
            .ptr(selector.successor)
            .ptr(selector.predecessor)
            .ptr(seqs)
            .ptr(lattice)
            .ptr(record_tokens)
            .ptr(drafts)
            .ptr(probs)
            .ptr(self.tables.ptr())
            .u32(selector.ty)
            .u32(selector.row_bytes)
            .u32(selector.rank)
            .u32(selector.top_k)
            .u32(positions);
        // SAFETY: as documented.
        unsafe { self.select.launch(stream, [sequences, 1, 1], args) }
    }

    /// Fills the best-first draft trees of `sequences` passes from the lattice
    /// [`Self::select`] kept: per place one [`DflashTreeNode`] per node, the nodes in best-first
    /// order (a parent's index below every child's). A window that runs out of candidates has
    /// nodes with parent `-2` after its last node.
    ///
    /// # Safety
    ///
    /// `vals`, `lattice` and `seqs` are those of the selector pass, and `tree` holds a node for
    /// every draft row of the pass.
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
            return Err(Error::invalid(
                "dflash tree",
                format!("{k} candidates; the tree kernel takes 1 to {DFLASH_MAX_TOP_K}"),
            ));
        }
        let args = Args::new().ptr(vals).ptr(lattice).ptr(seqs).ptr(tree).u32(k).u32(positions);
        // SAFETY: as documented.
        unsafe { self.tree.launch(stream, [sequences, 1, 1], args) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_load_refuses_by_name_and_only_what_it_needs() {
        let reason = dflash_requirements(Some("no shuffles"), true, 1024).expect("refused");
        assert!(
            reason.starts_with("the DFlash drafter's kernels need what the attention kernels need"),
            "{reason}"
        );
        assert!(reason.contains("no shuffles"));
        let reason = dflash_requirements(None, false, 1024).expect("refused");
        assert!(reason.contains("shaderFloat64"), "{reason}");
        let reason = dflash_requirements(None, true, 128).expect("refused");
        assert!(reason.contains("128") && reason.contains("256"), "{reason}");
        assert_eq!(dflash_requirements(None, true, THREADS), None);
        assert_eq!(dflash_requirements(None, true, 1024), None);
    }
}
