//! The layer kernels: everything a model needs between the matrix products and
//! attention, from `shaders/layer_*.comp`. The counterpart of `ares_cuda::LayerKernels`,
//! with the same step record (byte for byte), the same arguments and the same semantics,
//! so that a runtime drives either backend with the same code.
//!
//! They take their sizes as arguments and read what varies from step to step
//! (which rows belong to which sequence, their tokens and positions, which
//! slot of recurrent state a sequence owns) from the **step record**
//! ([`StepRecord`]): one small buffer that the conductor uploads once per step. A step
//! carries rows of any mix of sequences, one [`Segment`] of consecutive rows per sequence.
//!
//! What the conductor puts in the record, per step:
//!
//! - per segment: the first row, the number of rows (the length of the window),
//!   the sequence's slot in the recurrent state arrays, the position of the
//!   first row, whether the segment is *direct* (every row is certain to be
//!   accepted: a slice of a prompt, a generation row without drafts) and, after
//!   verification and before the commit kernels run, the number of accepted
//!   rows;
//! - per row: the token (embedding gather) and four positions (time, height,
//!   width, extra; a text token has `(p, p, p, 0)`), from which the rotary table
//!   is built;
//! - the rows whose logits are wanted.
//!
//! Recurrent state is addressed by slot: `base + slot * slot_stride` (in
//! elements) per layer, in the layout of `ares_model`'s `SequenceState`: the
//! convolution window `[channel][K-1]` oldest first, the delta-rule matrices
//! `[value head][value index][key index]`.
//!
//! # A recurrent block in a step
//!
//! ```text
//! rms_norm, prepare activations, products: qkv, z, beta_in, alpha     (existing kernels)
//! conv_window      qkv -> q, kv        reads the windows, never writes them
//! delta_window     q, kv, alpha, beta_in -> o     writes the matrices of direct segments only
//! conv_commit(Direct)                 direct segments: windows advance now, while qkv is there
//! gated_norm_quant o, z -> activations for ssm_out                    (then the product, residual)
//! ... end of the step, after verification wrote `accepted` into the record:
//! commit           conv windows and matrices of the deferred segments, from the kept
//!                  qkv, kv, alpha, beta_in
//! ```
//!
//! # Against `ares-cuda`
//!
//! - The fused kernels ([`LayerKernels::gated_norm_quant`], [`LayerKernels::hidden_quant`])
//!   write the quantized activations in this crate's format
//!   ([`crate::Kernels::quantize_activations`]: codes and pairs) and, behind them, the f32
//!   values they computed: the whole of [`ares_quant::act::Layout`], the copy at its
//!   `values_at`. CUDA's own format carries that copy inside; here the weight kernels of the
//!   float types and the conversion to f16 for the tensor cores are pointed at it.
//! - The rotary table is computed in 64-bit integers, not in f64 (GLSL has no sine of a
//!   double and a device need not have doubles): see `shaders/layer_rope_table.comp`. It
//!   needs `freq_base > 1`.
//! - The delta rule stages 8 rows of a segment at a time, not 16, so that its shared memory
//!   fits the 16 KiB every Vulkan device has.
//! - There is no `delta_window_fork_design` (a benchmark baseline of the CUDA layer) and no
//!   `merge_push` (a kernel that writes into a peer's memory: Vulkan has no peer memory).
//! - The pipelines are made when a kernel is first launched, or by
//!   [`LayerKernels::prepare`].
//!
//! All launches are `unsafe`: the device trusts the addresses it is given.

use std::sync::Arc;

use ares_core::{Activation, GatedNorm, GgmlType, LayerForms, RecurrentShape};

use crate::device::Device;
use crate::error::{Error, Result};
use crate::kernels::{Kernels, grid_1d};
use crate::memory::DevicePtr;
use crate::module::{Args, ByActivation, Function, Lazy};
use crate::stream::Stream;
use crate::weights::{forms, image};

const SEG_BYTES: usize = 32;
const HEADER_BYTES: usize = 32;
const FLAG_DIRECT: u32 = 1;
/// The rows of the segment are a replay: their cells are cached already, and
/// they write none (the runtime's record has the same bit). Of the kernels here
/// the indexer reads it (`Q4Kernels::indexer_window`), as on CUDA.
const FLAG_REPLAY: u32 = 4;
/// One path of a draft tree: its rows are a chain from the slot's state and its
/// cells are temporary (the accepted prefix commits at the canonical position).
const FLAG_TREE: u32 = 8;
/// A segment of a commit record (the runtime record's bit 4).
const FLAG_COMMIT: u32 = 16;

/// One sequence's rows in a step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Segment {
    /// The first row of the segment among the rows of the step.
    pub row0: u32,
    /// The number of rows: the length of the window.
    pub n_rows: u32,
    /// The sequence's slot in the recurrent state arrays.
    pub slot: u32,
    /// The position of the first row.
    pub pos0: i32,
    /// All rows will be accepted: the delta-rule window kernel writes the state
    /// itself, and the deferred commit skips the segment.
    pub direct: bool,
}

/// The sizes of a step that decide grid sizes. The host knows them without
/// reading the record back.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StepDims {
    /// Rows of the step.
    pub n_rows: u32,
    /// Segments (sequences) of the step.
    pub n_segs: u32,
    /// The length of the longest segment.
    pub max_seg_rows: u32,
    /// Rows whose logits are wanted.
    pub n_out: u32,
}

/// Where the embedding gather finds the rows of a token embedding table: a table of
/// `n_vocab` rows of `n_embd` values of type `ty`, of which the device keeps some rows and
/// the host stages others for the step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EmbedRows {
    pub ty: GgmlType,
    pub n_vocab: u32,
    pub n_embd: u32,
    /// The rows the device keeps.
    pub kept: KeptRows,
    /// The rows staged for the step, in the table's form: row `r` of the step is the `r`-th
    /// row here. Null: the host staged none.
    pub staged: DevicePtr,
}

impl EmbedRows {
    /// The bytes of one row of the table.
    pub fn row_bytes(&self) -> u64 {
        self.ty.bytes_for(u64::from(self.n_embd)).expect("whole blocks")
    }
}

/// The rows of a table that lie on the device.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KeptRows {
    /// The rows, `count` of them, in the table's form.
    pub rows: DevicePtr,
    /// The tokens of the rows (u32 each, ascending), or null when the rows are those of the
    /// first `count` tokens.
    pub tokens: DevicePtr,
    pub count: u32,
}

impl KeptRows {
    /// No row at all.
    pub const NONE: Self = Self { rows: DevicePtr::NULL, tokens: DevicePtr::NULL, count: 0 };
}

/// The step record: header, segments, tokens, positions and output rows in the
/// layout `shaders/layer_common.glsl` documents (the CUDA layer's, byte for byte). Upload [`StepRecord::as_bytes`]
/// to a device buffer (16-byte aligned) and pass its address to the kernels.
#[derive(Clone, Debug)]
pub struct StepRecord {
    bytes: Vec<u8>,
    dims: StepDims,
}

impl StepRecord {
    /// Builds a record. `tokens` has one id per row. `positions` has four
    /// positions per row, or is `None` for plain text: row `t` of a segment gets
    /// `(pos0 + t, pos0 + t, pos0 + t, 0)`. `out_rows` lists the rows whose
    /// logits are wanted.
    pub fn new(
        segments: &[Segment],
        tokens: &[u32],
        positions: Option<&[[i32; 4]]>,
        out_rows: &[u32],
    ) -> Result<Self> {
        Self::new_with_trees(segments, tokens, positions, out_rows, &[])
    }

    /// Builds a record whose tree table is written when some segment is a
    /// draft tree (one flag per segment; empty: none).
    pub fn new_with_trees(
        segments: &[Segment],
        tokens: &[u32],
        positions: Option<&[[i32; 4]]>,
        out_rows: &[u32],
        trees: &[bool],
    ) -> Result<Self> {
        let n_rows = tokens.len();
        let bad = |detail: String| Error::Invalid { what: "step record", detail };
        if let Some(p) = positions
            && p.len() != n_rows
        {
            return Err(bad(format!("{} position sets for {n_rows} rows", p.len())));
        }
        let mut covered = vec![false; n_rows];
        for (i, s) in segments.iter().enumerate() {
            let end = s.row0 as usize + s.n_rows as usize;
            if end > n_rows {
                return Err(bad(format!("segment {i} ends at row {end} of {n_rows}")));
            }
            for (row, seen) in covered.iter_mut().enumerate().take(end).skip(s.row0 as usize) {
                if std::mem::replace(seen, true) {
                    return Err(bad(format!("segment {i} overlaps another at row {row}")));
                }
            }
        }
        if let Some(&r) = out_rows.iter().find(|&&r| r as usize >= n_rows) {
            return Err(bad(format!("output row {r} of {n_rows}")));
        }
        if !trees.is_empty() && trees.len() != segments.len() {
            return Err(bad(format!("{} tree flags for {} segments", trees.len(), segments.len())));
        }
        let has_trees = trees.iter().any(|&tree| tree);
        let align = |n: usize| n.next_multiple_of(16);
        let off_segs = HEADER_BYTES;
        let off_tokens = align(off_segs + segments.len() * SEG_BYTES);
        let off_pos = align(off_tokens + n_rows * 4);
        let off_out = align(off_pos + n_rows * 16);
        let off_tree = if has_trees { align(off_out + out_rows.len() * 4) } else { 0 };
        let end = if has_trees { off_tree + n_rows * 8 } else { off_out + out_rows.len() * 4 };
        let total = align(end).max(HEADER_BYTES + 16);
        let mut bytes = vec![0u8; total];
        let put = |bytes: &mut [u8], at: usize, v: u32| {
            bytes[at..at + 4].copy_from_slice(&v.to_le_bytes())
        };
        put(&mut bytes, 0, n_rows as u32);
        put(&mut bytes, 4, segments.len() as u32);
        put(&mut bytes, 8, out_rows.len() as u32);
        put(&mut bytes, 12, off_tree as u32);
        put(&mut bytes, 16, off_segs as u32);
        put(&mut bytes, 20, off_tokens as u32);
        put(&mut bytes, 24, off_pos as u32);
        put(&mut bytes, 28, off_out as u32);
        let mut max_seg_rows = 0;
        for (i, s) in segments.iter().enumerate() {
            let at = off_segs + i * SEG_BYTES;
            put(&mut bytes, at, s.row0);
            put(&mut bytes, at + 4, s.n_rows);
            put(&mut bytes, at + 8, s.slot);
            put(&mut bytes, at + 12, s.n_rows); // accepted: all, until the verifier says otherwise
            put(&mut bytes, at + 16, s.pos0 as u32);
            put(&mut bytes, at + 20, if s.direct { FLAG_DIRECT } else { 0 });
            max_seg_rows = max_seg_rows.max(s.n_rows);
            if positions.is_none() {
                for t in 0..s.n_rows as usize {
                    let p = s.pos0 + t as i32;
                    let row = s.row0 as usize + t;
                    for (k, v) in [p, p, p, 0].into_iter().enumerate() {
                        put(&mut bytes, off_pos + row * 16 + k * 4, v as u32);
                    }
                }
            }
        }
        for (row, &token) in tokens.iter().enumerate() {
            put(&mut bytes, off_tokens + row * 4, token);
        }
        if let Some(p) = positions {
            for (row, set) in p.iter().enumerate() {
                for (k, v) in set.iter().enumerate() {
                    put(&mut bytes, off_pos + row * 16 + k * 4, *v as u32);
                }
            }
        }
        for (i, &r) in out_rows.iter().enumerate() {
            put(&mut bytes, off_out + i * 4, r);
        }
        let dims = StepDims {
            n_rows: n_rows as u32,
            n_segs: segments.len() as u32,
            max_seg_rows,
            n_out: out_rows.len() as u32,
        };
        Ok(Self { bytes, dims })
    }

    /// The bytes to upload.
    pub fn as_bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// The sizes that decide grids.
    pub fn dims(&self) -> StepDims {
        self.dims
    }

    /// Where the token of the first row is in [`StepRecord::as_bytes`], as the header
    /// says (`ares_cuda::StepRecord::tokens_offset`): a step's tokens lie there, one u32 per
    /// row.
    pub fn tokens_offset(&self) -> u32 {
        u32::from_le_bytes(self.bytes[20..24].try_into().expect("a header of 32 bytes"))
    }

    /// Marks segment `segment`, a direct one, as a replay: its rows read the
    /// cells their sequence has cached already and write none, and the
    /// kernels that write per segment (the pooled keys of an indexer) leave
    /// it out (`ares_cuda::StepRecord::mark_replay`).
    pub fn mark_replay(&mut self, segment: usize) -> Result<()> {
        let at = HEADER_BYTES + segment * SEG_BYTES + 20;
        if segment >= self.dims.n_segs as usize {
            return Err(Error::Invalid {
                what: "step record",
                detail: format!("segment {segment} of {}", self.dims.n_segs),
            });
        }
        let flags = u32::from_le_bytes(self.bytes[at..at + 4].try_into().unwrap());
        if flags & FLAG_DIRECT == 0 {
            return Err(Error::Invalid {
                what: "step record",
                detail: format!("segment {segment} is a replay and not direct"),
            });
        }
        self.bytes[at..at + 4].copy_from_slice(&(flags | FLAG_REPLAY).to_le_bytes());
        Ok(())
    }

    /// Sets the number of accepted rows of segment `segment` (at most its rows).
    /// In the engine the verifier writes this field on the device after the
    /// window; the host can also rewrite the record and upload again.
    pub fn set_accepted(&mut self, segment: usize, accepted: u32) -> Result<()> {
        let at = HEADER_BYTES + segment * SEG_BYTES;
        if segment >= self.dims.n_segs as usize {
            return Err(Error::Invalid {
                what: "step record",
                detail: format!("segment {segment} of {}", self.dims.n_segs),
            });
        }
        let n_rows = u32::from_le_bytes(self.bytes[at + 4..at + 8].try_into().unwrap());
        if accepted > n_rows {
            return Err(Error::Invalid {
                what: "step record",
                detail: format!("{accepted} accepted rows of {n_rows}"),
            });
        }
        self.bytes[at + 12..at + 16].copy_from_slice(&accepted.to_le_bytes());
        Ok(())
    }

    /// Marks segment `segment` as one draft tree: its rows run with their
    /// branch states saved in the tree scratch and their cells are temporary.
    pub fn mark_tree(&mut self, segment: usize) -> Result<()> {
        let at = HEADER_BYTES + segment * SEG_BYTES + 20;
        if segment >= self.dims.n_segs as usize {
            return Err(Error::Invalid {
                what: "step record",
                detail: format!("segment {segment} of {}", self.dims.n_segs),
            });
        }
        if u32::from_le_bytes(self.bytes[12..16].try_into().unwrap()) == 0 {
            return Err(Error::Invalid {
                what: "step record",
                detail: "a tree segment in a record without a tree table".into(),
            });
        }
        let flags = u32::from_le_bytes(self.bytes[at..at + 4].try_into().unwrap()) | FLAG_TREE;
        self.bytes[at..at + 4].copy_from_slice(&flags.to_le_bytes());
        Ok(())
    }

    /// Appends the accepted path rows of a tree commit segment to the record
    /// bytes and names them in the segment's first reserved word (a byte
    /// offset from the start of the record).
    pub fn set_commit_path(&mut self, segment: usize, path: &[u32]) -> Result<()> {
        if segment >= self.dims.n_segs as usize {
            return Err(Error::Invalid {
                what: "step record",
                detail: format!("segment {segment} of {}", self.dims.n_segs),
            });
        }
        while !self.bytes.len().is_multiple_of(4) {
            self.bytes.push(0);
        }
        let at = self.bytes.len();
        for &row in path {
            self.bytes.extend_from_slice(&row.to_le_bytes());
        }
        let segment_at = HEADER_BYTES + segment * SEG_BYTES + 24;
        self.bytes[segment_at..segment_at + 4].copy_from_slice(&(at as u32).to_le_bytes());
        Ok(())
    }

    /// Writes the whole tree table: the parent row and traversal step word of
    /// every row of the record.
    pub fn set_tree_arrays(&mut self, parents: &[i32], steps: &[u32]) {
        assert_eq!(parents.len(), steps.len(), "a parent and a step per row");
        assert_eq!(parents.len(), self.dims.n_rows as usize, "one tree entry per row");
        let off_tree = u32::from_le_bytes(self.bytes[12..16].try_into().unwrap()) as usize;
        assert!(off_tree != 0, "the record has no tree table");
        for (i, (&parent, &step)) in parents.iter().zip(steps).enumerate() {
            let at = off_tree + i * 8;
            self.bytes[at..at + 4].copy_from_slice(&(parent as u32).to_le_bytes());
            self.bytes[at + 4..at + 8].copy_from_slice(&step.to_le_bytes());
        }
    }

    /// Writes the tree table rows of a tree segment (parent row and traversal
    /// step word per row).
    pub fn set_tree_rows(&mut self, first_row: u32, parents: &[i32], steps: &[u32]) {
        assert_eq!(parents.len(), steps.len(), "a parent and a step per tree row");
        let off_tree = u32::from_le_bytes(self.bytes[12..16].try_into().unwrap()) as usize;
        assert!(off_tree != 0, "the record has no tree table");
        for (i, (&parent, &step)) in parents.iter().zip(steps).enumerate() {
            let at = off_tree + (first_row as usize + i) * 8;
            self.bytes[at..at + 4].copy_from_slice(&(parent as u32).to_le_bytes());
            self.bytes[at + 4..at + 8].copy_from_slice(&step.to_le_bytes());
        }
    }

    /// The parent row of tree row `i` (`-1` for the root of a segment).
    pub fn tree_parent(&self, i: u32) -> i32 {
        let off_tree = u32::from_le_bytes(self.bytes[12..16].try_into().unwrap()) as usize;
        let at = off_tree + i as usize * 8;
        u32::from_le_bytes(self.bytes[at..at + 4].try_into().unwrap()) as i32
    }

    /// The traversal step word of tree row `i`.
    pub fn tree_step(&self, i: u32) -> u32 {
        let off_tree = u32::from_le_bytes(self.bytes[12..16].try_into().unwrap()) as usize;
        let at = off_tree + i as usize * 8 + 4;
        u32::from_le_bytes(self.bytes[at..at + 4].try_into().unwrap())
    }

    /// Whether segment `segment` is one path of a draft tree.
    pub fn tree(&self, segment: usize) -> bool {
        let at = HEADER_BYTES + segment * SEG_BYTES + 20;
        segment < self.dims.n_segs as usize
            && u32::from_le_bytes(self.bytes[at..at + 4].try_into().unwrap()) & FLAG_TREE != 0
    }

    /// Sets the canonical position of segment `segment`.
    pub fn set_position(&mut self, segment: usize, position: i32) -> Result<()> {
        let at = HEADER_BYTES + segment * SEG_BYTES + 16;
        if segment >= self.dims.n_segs as usize {
            return Err(Error::Invalid {
                what: "step record",
                detail: format!("segment {segment} of {}", self.dims.n_segs),
            });
        }
        self.bytes[at..at + 4].copy_from_slice(&position.to_le_bytes());
        Ok(())
    }

    /// Marks segment `segment` as one of a commit record.
    pub fn mark_commit(&mut self, segment: usize) -> Result<()> {
        let at = HEADER_BYTES + segment * SEG_BYTES + 20;
        if segment >= self.dims.n_segs as usize {
            return Err(Error::Invalid {
                what: "step record",
                detail: format!("segment {segment} of {}", self.dims.n_segs),
            });
        }
        let flags = u32::from_le_bytes(self.bytes[at..at + 4].try_into().unwrap()) | FLAG_COMMIT;
        self.bytes[at..at + 4].copy_from_slice(&flags.to_le_bytes());
        Ok(())
    }

    /// The segment `segment` as the record carries it.
    pub fn segment(&self, segment: usize) -> Result<Segment> {
        if segment >= self.dims.n_segs as usize {
            return Err(Error::Invalid {
                what: "step record",
                detail: format!("segment {segment} of {}", self.dims.n_segs),
            });
        }
        let at = HEADER_BYTES + segment * SEG_BYTES;
        let get = |off: usize| -> u32 {
            u32::from_le_bytes(self.bytes[at + off..at + off + 4].try_into().unwrap())
        };
        Ok(Segment {
            row0: get(0),
            n_rows: get(4),
            slot: get(8),
            pos0: get(16) as i32,
            direct: get(20) & FLAG_DIRECT != 0,
        })
    }

    /// The byte offset of the `accepted` field of segment `segment` in the
    /// record, for a kernel that writes it on the device.
    pub fn accepted_offset(segment: usize) -> u64 {
        (HEADER_BYTES + segment * SEG_BYTES + 12) as u64
    }
}

/// A read of a residual whose streams are mixed by constants ([`LayerKernels::stream_step`]).
#[derive(Clone, Copy, Debug)]
pub struct StreamRead {
    /// What the sum takes of each stream (`hc` f32).
    pub read: DevicePtr,
    /// The weights of the RMS norm behind the sum (`n` f32).
    pub norm: DevicePtr,
    /// Where the rows go, as activations (`Kernels::quantize_activations`).
    pub act: DevicePtr,
}

/// Refuses sizes of a recurrent block that no kernel takes.
fn checked(shape: &RecurrentShape) -> Result<()> {
    shape.check().map_err(|detail| invalid("recurrent shape", detail))
}

/// How the delta-rule matrices are stored. The arithmetic is f32 either way.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StateFormat {
    /// As f32.
    F32,
    /// As f16: half the bytes, every value rounded when a launch stores the state.
    F16,
}

impl StateFormat {
    /// Bytes per value.
    pub fn bytes(self) -> u64 {
        match self {
            StateFormat::F32 => 4,
            StateFormat::F16 => 2,
        }
    }
}

/// What a norm kernel divides by.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NormKind {
    /// `x / sqrt(mean(x^2) + eps) * weight`
    Rms,
    /// `x / sqrt(sum(x^2) + eps) * weight`: the q/k norm of the delta rule.
    L2,
}

/// The rotary embedding.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RopeParams {
    /// The number of rotated values of a head (64).
    pub dim: u32,
    /// The base of the frequencies: pair `p` turns by `freq_base^(-2p / dim)` per position.
    pub freq_base: f32,
    /// The interleaved sections of the pairs over (time, height, width, extra). Ignored when
    /// `normal` is set.
    pub sections: [u32; 4],
    /// Plain adjacent-pair RoPE: every pair takes the token position, without sections.
    pub normal: bool,
    /// How the angles are scaled past the trained context, `None` for not at all.
    pub yarn: Option<RopeYarn>,
}

/// YaRN's scaling of the rotary angles past the trained context, as the table kernel takes
/// it (`ares_model::yarn`): pair `p` turns by its angle times
/// `mix + (1 - mix) / factor`, where `mix` is `keep` for `p <= low`, 0 for `p >= high` and
/// falls linearly between, and cosine and sine are multiplied by `magnitude`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RopeYarn {
    /// How many times the trained context the positions reach; more than 1.
    pub factor: f32,
    /// The last pair that keeps its angle whole (times `keep`).
    pub low: u32,
    /// The first pair whose angle is divided by `factor` whole.
    pub high: u32,
    /// The share of the trained angle the pairs up to `low` keep, from 0 to 1 (YaRN's
    /// `ext_factor`).
    pub keep: f32,
    /// What cosine and sine are multiplied by.
    pub magnitude: f32,
}

/// The shapes of attention's inputs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttentionShape {
    /// Query heads.
    pub n_head: u32,
    /// Key and value heads.
    pub n_kv_head: u32,
    /// The width of a head.
    pub head_dim: u32,
    /// The query projection holds the queries alone and the gate is separate.
    pub separate_gate: bool,
    /// Rotate adjacent pairs rather than `(p, p + head_dim / 2)`.
    pub normal_rope: bool,
}

/// Which segments a convolution commit handles.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum CommitSet {
    /// Segments that are not direct, with their accepted rows.
    Deferred = 0,
    /// Direct segments, with all their rows.
    Direct = 1,
    /// Both.
    All = 2,
}

/// One compiled shape of the delta-rule kernels.
#[derive(Clone, Debug)]
struct DeltaKernels {
    /// Rows of the matrix per workgroup: the grid has `head_dim / rows_per_group`
    /// workgroups per head.
    rows_per_group: u32,
    window_f32: Arc<Lazy>,
    window_f16: Arc<Lazy>,
    commit_f32: Arc<Lazy>,
    commit_f16: Arc<Lazy>,
}

/// The compiled shapes of the delta rule: name, shader suffix, rows of the matrix per
/// workgroup. The first is the default: two invocations per row of the matrix (64 values
/// each in registers), 64 rows per workgroup, 8 rows of the segment staged at a time. The
/// others are for tuning (`examples/vk_layer_bench.rs`); `lpr1_rb64` uses no subgroup
/// operation at all.
const DELTA_VARIANTS: [(&str, &str, u32); 6] = [
    ("d128", "", 64),
    ("lpr1_rb64", "_lpr1_rb64", 64),
    ("lpr4_rb64", "_lpr4_rb64", 64),
    ("lpr2_rb32", "_lpr2_rb32", 32),
    ("lpr4_rb32", "_lpr4_rb32", 32),
    ("lpr2_rb64_tc16", "_lpr2_rb64_tc16", 64),
];

/// Rows of the matrix per workgroup of the delta rule's tree window shaders
/// (`layer_delta_tree_*.comp`) and of all shaders of the delta product (`layer_delta_*_u3.comp`),
/// which are built in the default shape only.
const DELTA_ROWS_PER_GROUP: u32 = 64;

/// The most streams [`LayerKernels::stream_step`] takes (`STREAMS_MAX` in the shader), and the widest rows.
const STREAMS_MAX: u32 = 4;
const STREAMS_MAX_WIDTH: u32 = 8192;

/// The layer kernels on one device.
#[derive(Clone, Debug)]
pub struct LayerKernels {
    device: Device,
    /// The weight kernels of the device: the embedding gather reads their codebooks.
    kernels: Kernels,
    embed_gather: Arc<Lazy>,
    head_norm: Arc<Lazy>,
    gather_rows: Arc<Lazy>,
    rope_table: Arc<Lazy>,
    attn_prep: Arc<Lazy>,
    /// Of the gated norm, the form of Qwen's layers and the others' ([`gated_form`]).
    gated_norm_quant: [Arc<Lazy>; 2],
    hidden_quant: ByActivation,
    gated_norm_f16: [Arc<Lazy>; 2],
    hidden_f16: ByActivation,
    place_rows: Arc<Lazy>,
    partial_to_wire: Arc<Lazy>,
    merge_wire: Arc<Lazy>,
    conv_window: Arc<Lazy>,
    conv_commit: Arc<Lazy>,
    delta: Vec<(&'static str, DeltaKernels)>,
    delta_selected: usize,
    /// The delta rule's window shaders that also walk the segments of draft trees
    /// (`DELTA_TREE`), in the default shape: used only for a step that has a tree segment,
    /// because the tree walk keeps more values alive than the row walk. Their pipelines are
    /// made when a step first has a tree.
    delta_tree_f32: Arc<Lazy>,
    delta_tree_f16: Arc<Lazy>,
    /// The shaders of the delta product, three updates a row of values of 64, and those that walk
    /// its trees (f32, f16). Their pipelines are made when a step first runs them.
    product: DeltaKernels,
    product_tree: [Arc<Lazy>; 2],
    stream_step: Arc<Lazy>,
}

/// Refuses a kernel that computes in f16 (`layer_f16.glsl`) on a device opened without f16
/// arithmetic in shaders: its pipeline would be made with a capability the device lacks.
fn needs_float16(stream: &Stream, what: &str) -> Result<()> {
    let device = stream.device();
    if device.has_float16() {
        return Ok(());
    }
    Err(Error::Unsupported {
        device: device.info().name.clone(),
        reason: format!("{what} computes in f16 (shaderFloat16), which this device does not have"),
    })
}

fn check_align(what: &'static str, ptr: DevicePtr, align: u64) -> Result<()> {
    crate::weights::check_alignment(what, ptr, align)
}

fn invalid(what: &'static str, detail: String) -> Error {
    Error::Invalid { what, detail }
}

/// Where the product with the gate matrix lies, as a kernel of `activation` takes it: null for an
/// activation without a gate. A gate that is missing, or that nothing would read, is refused.
pub(crate) fn gate_of(activation: Activation, gate: Option<DevicePtr>) -> Result<DevicePtr> {
    match (activation.has_gate(), gate) {
        (true, Some(gate)) => Ok(gate),
        (false, None) => Ok(DevicePtr::NULL),
        _ => Err(invalid("hidden values", format!("a gate for {activation:?}: {gate:?}"))),
    }
}

/// The value of `GATED_PLAIN` in `shaders/layer_common.glsl` for the forms of the gated norm that are
/// not Qwen's.
const GATED_OTHER: &[(u32, u32)] = &[(102, 0)];

/// Which pipeline of the gated norm computes `norm` with weights for `weight_heads` heads: the first
/// has the gate behind the norm and one weight for all heads, the second computes every form.
fn gated_form(norm: GatedNorm, weight_heads: u32) -> usize {
    usize::from(norm.in_front || weight_heads != 1)
}

impl LayerKernels {
    /// Loads the layer kernels on the device of `kernels`, whose codebooks the embedding
    /// gather decodes the i-quants with. No pipeline is made yet: a kernel's is made when it is
    /// first launched, or by [`LayerKernels::prepare`].
    ///
    /// The kernels give rows and heads to clusters of 8 and 32 invocations and reduce over
    /// them with clustered subgroup operations, and the embedding gather reads single bytes:
    /// what the quantized weight kernels need too ([`crate::Kernels::has_quantized_kernels`]).
    /// A device without it is refused here, with the reason.
    pub fn load(kernels: &Kernels) -> Result<Self> {
        let device = kernels.device();
        if let Some(reason) = &device.physical().quantized_unsupported {
            return Err(Error::Unsupported {
                device: device.info().name.clone(),
                reason: format!("the layer kernels need what the weight kernels need: {reason}"),
            });
        }
        let lazy = |name: &str| -> Result<Arc<Lazy>> { Ok(Lazy::new(device, image(name)?)) };
        let clusters =
            |name: &str| -> Result<Arc<Lazy>> { Ok(Lazy::new_clusters(device, image(name)?)) };
        let narrow = |name: &str| -> Result<Arc<Lazy>> {
            Ok(Lazy::new_warped(device, forms(name)?.next().expect("a shader has a variant")))
        };
        let gated = |name: &str| -> Result<[Arc<Lazy>; 2]> {
            let plain = lazy(name)?;
            let other = Lazy::specialized(std::slice::from_ref(&plain), GATED_OTHER).remove(0);
            Ok([plain, other])
        };
        let delta = DELTA_VARIANTS
            .iter()
            .map(|&(name, suffix, rows_per_group)| {
                Ok((
                    name,
                    DeltaKernels {
                        rows_per_group,
                        window_f32: clusters(&format!("layer_delta_window_f32{suffix}"))?,
                        window_f16: clusters(&format!("layer_delta_window_f16{suffix}"))?,
                        commit_f32: clusters(&format!("layer_delta_commit_f32{suffix}"))?,
                        commit_f16: clusters(&format!("layer_delta_commit_f16{suffix}"))?,
                    },
                ))
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            device: device.clone(),
            kernels: kernels.clone(),
            embed_gather: lazy("layer_embed_gather")?,
            head_norm: narrow("layer_head_norm")?,
            gather_rows: lazy("layer_gather_rows")?,
            rope_table: lazy("layer_rope_table")?,
            attn_prep: narrow("layer_attn_prep")?,
            gated_norm_quant: gated("layer_gated_norm_quant")?,
            hidden_quant: ByActivation::new(vec![lazy("layer_hidden_quant")?]),
            gated_norm_f16: gated("layer_gated_norm_f16")?,
            hidden_f16: ByActivation::new(vec![lazy("layer_hidden_f16")?]),
            place_rows: lazy("layer_place_rows")?,
            partial_to_wire: lazy("layer_partial_to_wire")?,
            merge_wire: lazy("layer_merge_wire")?,
            conv_window: narrow("layer_conv_window")?,
            conv_commit: lazy("layer_conv_commit")?,
            delta,
            delta_selected: 0,
            delta_tree_f32: clusters("layer_delta_tree_f32")?,
            delta_tree_f16: clusters("layer_delta_tree_f16")?,
            product: DeltaKernels {
                rows_per_group: DELTA_ROWS_PER_GROUP,
                window_f32: clusters("layer_delta_window_f32_u3")?,
                window_f16: clusters("layer_delta_window_f16_u3")?,
                commit_f32: clusters("layer_delta_commit_f32_u3")?,
                commit_f16: clusters("layer_delta_commit_f16_u3")?,
            },
            product_tree: [
                clusters("layer_delta_tree_f32_u3")?,
                clusters("layer_delta_tree_f16_u3")?,
            ],
            stream_step: lazy("layer_stream_step")?,
        })
    }

    /// The device the kernels are on.
    pub fn device(&self) -> &Device {
        &self.device
    }

    /// Makes the pipelines now that the steps of a model whose layers have `forms` launch, on all
    /// cores: a load calls this, so that no step pays for a compilation. Those of the walk that takes
    /// draft trees are made when a step first has a tree, and those that compute in f16 only on a
    /// device that does.
    pub fn prepare(&self, forms: &LayerForms) -> Result<()> {
        let f16 = self.device.has_float16();
        let mut all = vec![&self.embed_gather, &self.gather_rows, &self.attn_prep];
        all.extend(forms.rotates.then_some(&self.rope_table));
        for activation in &forms.activations {
            all.extend(self.hidden_quant.of(*activation));
            all.extend(self.hidden_f16.of(*activation).iter().filter(|_| f16));
        }
        if let Some(form) = &forms.recurrent {
            let k = match Self::is_product(&form.shape)? {
                true => &self.product,
                false => &self.delta[self.delta_selected].1,
            };
            let gated = gated_form(form.norm, form.norm_heads);
            all.extend([&self.conv_window, &self.conv_commit, &self.gated_norm_quant[gated]]);
            all.extend(f16.then_some(&self.gated_norm_f16[gated]));
            all.extend(match form.state_f16 {
                true => [&k.window_f16, &k.commit_f16],
                false => [&k.window_f32, &k.commit_f32],
            });
        }
        all.extend(forms.fixed_streams.then_some(&self.stream_step));
        // Two activations may share a pipeline: it is made once.
        let mut once: Vec<&Arc<Lazy>> = Vec::with_capacity(all.len());
        for lazy in all {
            if !once.iter().any(|known| Arc::ptr_eq(known, lazy)) {
                once.push(lazy);
            }
        }
        crate::module::make_all(&self.device, &once)
    }

    fn grid(&self, groups: u32) -> [u32; 3] {
        grid_1d(groups, self.device.physical().max_work_group_count[0])
    }

    /// A launch whose grid dimensions mean something to the kernel (segments, chunks of
    /// rows): refused when one of them is more than the device allows.
    unsafe fn launch_3d(
        &self,
        what: &'static str,
        function: &Function,
        stream: &Stream,
        grid: [u32; 3],
        args: Args,
    ) -> Result<()> {
        let limit = self.device.physical().max_work_group_count;
        if grid.iter().zip(limit).any(|(g, l)| *g > l) {
            return Err(invalid(
                what,
                format!("a grid of {grid:?} workgroups; the device allows {limit:?}"),
            ));
        }
        // SAFETY: the caller's guarantee.
        unsafe { function.launch(stream, grid, args) }
    }

    /// The names of the compiled shapes of the delta rule (for tuning); the
    /// first is the default.
    pub fn delta_variants() -> impl Iterator<Item = &'static str> {
        DELTA_VARIANTS.iter().map(|v| v.0)
    }

    /// Selects a compiled shape of the delta rule by name. `lpr2_rb64_tc16` needs 24.6 KiB
    /// of shared memory per workgroup, more than every device has.
    pub fn select_delta_variant(&mut self, name: &str) -> Result<()> {
        let at = self
            .delta
            .iter()
            .position(|(n, _)| *n == name)
            .ok_or_else(|| invalid("delta variant", format!("no variant '{name}'")))?;
        self.delta_selected = at;
        Ok(())
    }

    /// Embedding gather: `out[r]` is the row of the table for the token of row `r` of the
    /// step, decoded to f32, for the `dims.n_rows` rows of the step. The rows are stored as
    /// GGUF stores the table (any of the 28 weight types, `source.row_bytes()` each, aligned
    /// to 4 bytes) and come from where [`EmbedRows`] says. A token past `n_vocab`, and one
    /// that neither the rows kept on the device nor the staged rows hold, gives a row of
    /// zeros.
    ///
    /// # Safety
    ///
    /// `step` must address the uploaded record, `source` rows that are alive until the
    /// launch has run (the kept rows and their tokens, a staged row for every row of the
    /// step) and `out` `n_rows * n_embd` f32 values, all on the stream's device.
    pub unsafe fn embed_gather(
        &self,
        stream: &Stream,
        step: DevicePtr,
        dims: StepDims,
        source: &EmbedRows,
        out: DevicePtr,
    ) -> Result<()> {
        let EmbedRows { ty, n_vocab, n_embd, kept, staged } = *source;
        if !ty.is_weight() {
            return Err(invalid("embedding gather", format!("{ty} is not a weight type")));
        }
        if !n_embd.is_multiple_of(ty.block_values()) {
            return Err(invalid(
                "embedding gather",
                format!("{n_embd} values are not whole {ty} blocks of {}", ty.block_values()),
            ));
        }
        if kept.count > n_vocab {
            return Err(invalid(
                "embedding gather",
                format!("{} kept rows for a table of {n_vocab}", kept.count),
            ));
        }
        if kept.count > 0 {
            check_align("kept embedding rows", kept.rows, 4)?;
            if kept.tokens != DevicePtr::NULL {
                check_align("tokens of the kept embedding rows", kept.tokens, 4)?;
            }
        }
        if staged != DevicePtr::NULL {
            check_align("staged embedding rows", staged, 4)?;
        }
        if dims.n_rows == 0 {
            return Ok(());
        }
        let args = Args::new()
            .ptr(step)
            .ptr(kept.rows)
            .ptr(kept.tokens)
            .ptr(staged)
            .u64(source.row_bytes())
            .ptr(out)
            .ptr(self.kernels.quantized()?.tables())
            .u32(kept.count)
            .u32(ty.id())
            .u32(n_vocab)
            .u32(n_embd);
        // SAFETY: the argument list matches layer_embed_gather.comp; ranges are the caller's
        // guarantee.
        unsafe { self.embed_gather.get()?.launch(stream, self.grid(dims.n_rows), args) }
    }

    /// A norm of `rows` rows of `width` values with a weight of `width` values
    /// shared by all rows (`None` for none): the per-head norms of q, k and the
    /// delta rule's L2 norm. In place (`y == x`) is allowed. `width` is a
    /// multiple of 4 and at most 1024.
    ///
    /// # Safety
    ///
    /// `x` and `y` must address `rows * width` f32 values, `weight` `width`
    /// values, all 16-byte aligned, on the stream's device.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn head_norm(
        &self,
        stream: &Stream,
        kind: NormKind,
        x: DevicePtr,
        weight: Option<DevicePtr>,
        y: DevicePtr,
        rows: u32,
        width: u32,
        eps: f32,
    ) -> Result<()> {
        if width == 0 || !width.is_multiple_of(4) || width > 1024 {
            return Err(invalid(
                "head norm",
                format!("width {width} (a multiple of 4, at most 1024)"),
            ));
        }
        check_align("head norm input", x, 16)?;
        check_align("head norm output", y, 16)?;
        if let Some(w) = weight {
            check_align("head norm weight", w, 16)?;
        }
        if rows == 0 {
            return Ok(());
        }
        let args = Args::new()
            .ptr(x)
            .ptr(weight.unwrap_or(DevicePtr::NULL))
            .ptr(y)
            .u32(rows)
            .u32(width)
            .f32(eps)
            .u32(u32::from(kind == NormKind::Rms));
        // SAFETY: the argument list matches layer_head_norm.comp.
        unsafe { self.head_norm.get()?.launch(stream, self.grid(rows.div_ceil(8)), args) }
    }

    /// The rows whose logits are wanted: `y[i] = x[out_rows[i]]` for `i <
    /// dims.n_out`, normalised by `weight` (an RMS norm over `d` values) when
    /// given, copied otherwise.
    ///
    /// # Safety
    ///
    /// `x` must address all rows of the step (`n_rows * d` f32 values), `y`
    /// `n_out * d`, `weight` `d` values.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gather_rows(
        &self,
        stream: &Stream,
        step: DevicePtr,
        dims: StepDims,
        x: DevicePtr,
        weight: Option<DevicePtr>,
        y: DevicePtr,
        d: u32,
        eps: f32,
    ) -> Result<()> {
        if dims.n_out == 0 {
            return Ok(());
        }
        let args = Args::new()
            .ptr(step)
            .ptr(x)
            .ptr(weight.unwrap_or(DevicePtr::NULL))
            .ptr(y)
            .u32(d)
            .f32(eps);
        // SAFETY: the argument list matches layer_gather_rows.comp.
        unsafe { self.gather_rows.get()?.launch(stream, self.grid(dims.n_out), args) }
    }

    /// The rotary table of a step: `(cos, sin)` per row and pair, `n_rows *
    /// rope.dim / 2` pairs of f32, each the correctly rounded value of the exact
    /// angle to about 1e-10 (the kernel computes in 64-bit integers). Built once per
    /// step; every attention layer reads it. `rope.freq_base` must be above 1.
    ///
    /// # Safety
    ///
    /// `table` must address `n_rows * rope.dim / 2 * 8` bytes, 8-byte aligned.
    pub unsafe fn rope_table(
        &self,
        stream: &Stream,
        step: DevicePtr,
        dims: StepDims,
        table: DevicePtr,
        rope: RopeParams,
    ) -> Result<()> {
        let half = rope.dim / 2;
        let total: u32 = rope.sections.iter().sum();
        if rope.dim == 0
            || !rope.dim.is_multiple_of(2)
            || half > 1024
            || (!rope.normal && total == 0)
        {
            return Err(invalid("rope", format!("{rope:?}")));
        }
        // The frequency of pair p is r^p; the kernel takes r as a fraction of 2^64.
        let r = f64::from(rope.freq_base).powf(-2.0 / f64::from(rope.dim));
        if !(r > 0.0 && r < 1.0) {
            return Err(invalid(
                "rope",
                format!("frequency base {} (it must be above 1)", rope.freq_base),
            ));
        }
        check_align("rope table", table, 8)?;
        if dims.n_rows == 0 {
            return Ok(());
        }
        let r64 = (r * 18_446_744_073_709_551_616.0) as u64;
        // YaRN as fractions of 2^64 (`layer_rope_table.comp`); `inv64` 0 is no scaling.
        let (inv64, keep64, ramp64, low, high, magnitude) = match rope.yarn {
            None => (0, 0, 0, 0, 0, 1.0),
            Some(y) => {
                if !(y.factor > 1.0 && (0.0..=1.0).contains(&y.keep)) {
                    return Err(invalid("rope", format!("{rope:?}")));
                }
                let fraction =
                    |x: f64| (x * 18_446_744_073_709_551_616.0).min(u64::MAX as f64) as u64;
                let ramp = u64::MAX / u64::from(y.high.saturating_sub(y.low).max(1));
                let (keep, inv) =
                    (fraction(f64::from(y.keep)), fraction(1.0 / f64::from(y.factor)));
                (inv, keep, ramp, y.low, y.high, y.magnitude)
            }
        };
        let [s0, s1, s2, s3] = rope.sections;
        let args = Args::new()
            .ptr(step)
            .ptr(table)
            .u64(r64)
            .u32(rope.dim)
            .u32(s0)
            .u32(s1)
            .u32(s2)
            .u32(s3)
            .u32(u32::from(rope.normal))
            .u64(inv64)
            .u64(keep64)
            .u64(ramp64)
            .u32(low)
            .u32(high)
            .f32(magnitude);
        let pairs = u64::from(dims.n_rows) * u64::from(half);
        let groups = u32::try_from(pairs.div_ceil(256))
            .map_err(|_| invalid("rope", format!("{} rows of {half} pairs", dims.n_rows)))?;
        // SAFETY: the argument list matches layer_rope_table.comp.
        unsafe { self.rope_table.get()?.launch(stream, self.grid(groups), args) }
    }

    /// Prepares attention's inputs for the rows of a step. From `qg` (per row
    /// `n_head` heads of query then gate, `2 * head_dim` each) and `k` (`n_kv_head`
    /// heads): `q_out` gets the queries with the per-head RMS norm by `q_norm`
    /// and the rotation, `gate_out` the gates (`None` to leave them in `qg`),
    /// `k_out` the keys with `k_norm` and the rotation (a norm of `None`: the heads as they
    /// are, rotated). `v` is not touched.
    ///
    /// # Safety
    ///
    /// The buffers must hold `n_rows` rows of their shapes (f32), `table` the
    /// rotary table of the step, all on the stream's device.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn attn_prep(
        &self,
        stream: &Stream,
        step: DevicePtr,
        dims: StepDims,
        shape: AttentionShape,
        rope_dim: u32,
        eps: f32,
        qg: DevicePtr,
        k: DevicePtr,
        q_norm: Option<DevicePtr>,
        k_norm: Option<DevicePtr>,
        table: DevicePtr,
        q_out: DevicePtr,
        gate_out: Option<DevicePtr>,
        k_out: DevicePtr,
    ) -> Result<()> {
        let hd = shape.head_dim;
        if hd == 0
            || !hd.is_multiple_of(32)
            || hd > 256
            || rope_dim > hd
            || !rope_dim.is_multiple_of(2)
        {
            return Err(invalid(
                "attention prep",
                format!("{shape:?} with {rope_dim} rotated values"),
            ));
        }
        for p in [qg, k, q_out, k_out] {
            check_align("attention prep", p, 16)?;
        }
        if shape.separate_gate && gate_out.is_some() {
            return Err(invalid(
                "attention prep",
                "gate_out is unused with a separate gate projection".into(),
            ));
        }
        if dims.n_rows == 0 {
            return Ok(());
        }
        let items = u64::from(dims.n_rows) * u64::from(shape.n_head + shape.n_kv_head);
        let args = Args::new()
            .ptr(step)
            .ptr(qg)
            .ptr(k)
            .ptr(q_norm.unwrap_or(DevicePtr::NULL))
            .ptr(k_norm.unwrap_or(DevicePtr::NULL))
            .ptr(table)
            .ptr(q_out)
            .ptr(gate_out.unwrap_or(DevicePtr::NULL))
            .ptr(k_out)
            .u32(shape.n_head)
            .u32(shape.n_kv_head)
            .u32(hd)
            .u32(rope_dim)
            .u32(u32::from(shape.separate_gate))
            .u32(u32::from(shape.normal_rope))
            .f32(eps);
        let groups = u32::try_from(items.div_ceil(8))
            .map_err(|_| invalid("attention prep", "too many heads".into()))?;
        // SAFETY: the argument list matches layer_attn_prep.comp.
        unsafe { self.attn_prep.get()?.launch(stream, self.grid(groups), args) }
    }

    /// The causal convolution with SiLU over the rows of the step, from the
    /// committed windows of the sequences' slots (never written here), with the
    /// split into `q_out` (`[rows][key_dim]`) and `kv_out`
    /// (`[rows][key_dim + value_dim]`: keys, then values) and, when
    /// `l2_eps` is `Some`, the L2 normalisation of every query and key head.
    ///
    /// `taps` is `ssm_conv1d.weight` (`[conv_dim][K]` f32), `conv_state` the
    /// windows (`[slot][channel][K-1]`, `conv_slot_stride` f32 values per slot).
    ///
    /// # Safety
    ///
    /// All buffers on the stream's device and big enough for the step; `qkv`
    /// `n_rows * conv_dim` f32 values, 16-byte aligned.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn conv_window(
        &self,
        stream: &Stream,
        step: DevicePtr,
        dims: StepDims,
        shape: RecurrentShape,
        l2_eps: Option<f32>,
        (qkv, apart): (DevicePtr, Option<u32>),
        taps: DevicePtr,
        conv_state: DevicePtr,
        conv_slot_stride: u64,
        q_out: DevicePtr,
        kv_out: DevicePtr,
    ) -> Result<()> {
        checked(&shape)?;
        if let Some(apart) = apart
            && apart < dims.n_rows
        {
            return Err(invalid(
                "convolution",
                format!("{apart} rows apart for {} rows of the step", dims.n_rows),
            ));
        }
        for p in [qkv, q_out, kv_out] {
            check_align("convolution", p, 16)?;
        }
        if dims.n_segs == 0 || dims.max_seg_rows == 0 {
            return Ok(());
        }
        let tiles = shape.conv_dim() / 128;
        // Enough chunks of rows to occupy the device when a segment is long, few
        // enough that a short one is a single trip of a cluster.
        let chunk_rows = 64u32;
        let warps = 4;
        let args = Args::new()
            .ptr(step)
            .ptr(qkv)
            .ptr(taps)
            .ptr(conv_state)
            .u64(conv_slot_stride)
            .ptr(q_out)
            .ptr(kv_out)
            .u32(shape.conv_dim())
            .u32(shape.key_dim())
            .u32(shape.norm_dim())
            .u32(apart.unwrap_or(0))
            .u32(shape.conv_kernel)
            .u32(chunk_rows)
            .f32(l2_eps.unwrap_or(-1.0));
        let grid = [tiles.div_ceil(warps), dims.max_seg_rows.div_ceil(chunk_rows), dims.n_segs];
        // SAFETY: the argument list matches layer_conv_window.comp.
        unsafe { self.launch_3d("convolution", self.conv_window.get()?, stream, grid, args) }
    }

    /// Whether `shape` is a delta product, or the gated delta rule: refused by its sizes where no
    /// shader is built for them.
    fn is_product(shape: &RecurrentShape) -> Result<bool> {
        checked(shape)?;
        match (shape.updates, shape.head_v_dim) {
            (1, 128) => Ok(false),
            (3, 64) => Ok(true),
            (updates, width) => Err(invalid(
                "delta rule",
                format!(
                    "{updates} updates of values {width} wide (the shaders are built for one of \
                     128 and for three of 64)"
                ),
            )),
        }
    }

    /// The pipeline of the delta rule of `shape` (the gated rule in the selected variant) and its
    /// rows per workgroup.
    fn delta_kernel(
        &self,
        shape: &RecurrentShape,
        window: bool,
        format: StateFormat,
    ) -> Result<(&Function, u32)> {
        let product = Self::is_product(shape)?;
        let k = if product { &self.product } else { &self.delta[self.delta_selected].1 };
        let lazy = match (window, format) {
            (true, StateFormat::F32) => &k.window_f32,
            (true, StateFormat::F16) => &k.window_f16,
            (false, StateFormat::F32) => &k.commit_f32,
            (false, StateFormat::F16) => &k.commit_f16,
        };
        Ok((lazy.get()?, k.rows_per_group))
    }

    /// The pipeline of the delta rule's window that also walks draft trees, and its rows per
    /// workgroup.
    fn delta_tree_kernel(
        &self,
        shape: &RecurrentShape,
        format: StateFormat,
    ) -> Result<(&Function, u32)> {
        let [f32_, f16_] = if Self::is_product(shape)? {
            [&self.product_tree[0], &self.product_tree[1]]
        } else {
            [&self.delta_tree_f32, &self.delta_tree_f16]
        };
        let lazy = match format {
            StateFormat::F32 => f32_,
            StateFormat::F16 => f16_,
        };
        Ok((lazy.get()?, DELTA_ROWS_PER_GROUP))
    }

    /// The state must be 16-byte aligned and a slot a whole number of 16-byte units from
    /// the next, so that every row of a matrix is.
    fn check_state(format: StateFormat, state: DevicePtr, slot_stride: u64) -> Result<()> {
        check_align("delta rule state", state, 16)?;
        let unit = 16 / format.bytes();
        if !slot_stride.is_multiple_of(unit) {
            return Err(invalid(
                "delta rule state",
                format!("slots {slot_stride} values apart (a multiple of {unit})"),
            ));
        }
        Ok(())
    }

    /// The delta rule of `shape` over the rows of the step from the committed
    /// matrices of the sequences' slots: `out` (`[rows][value_dim]`)
    /// gets the outputs. The matrices are written only for segments flagged
    /// direct (all rows certain to be accepted); for the others the state is
    /// untouched and [`LayerKernels::delta_commit`] advances it later from what
    /// the window kept.
    ///
    /// Inputs: `q` (`[rows][key_dim]`) and `kv` (`[rows][kv_dim]`)
    /// from [`LayerKernels::conv_window`]; `alpha` (`[rows][n_v_heads]`) and `beta_in`
    /// (`[rows][beta_dim]`, update by update)
    /// the raw outputs of the `ssm_alpha` and `ssm_beta` products; `dt_bias` and
    /// `ssm_a` (`[n_v_heads]`). The decay `exp(softplus(alpha + dt_bias) * a)`
    /// and `sigmoid(beta_in)` are computed inside.
    ///
    /// `tree_scratch` is the branch-state memory of the draft trees (`tree_branch_stride`
    /// values of `format` between two branch slots) and is null for a step with no tree
    /// segment: that step runs the shader that has no tree walk, which keeps the registers of
    /// the row walk. A step with a tree segment passes the scratch and runs the shader that
    /// walks its trees and the chains beside them.
    ///
    /// # Safety
    ///
    /// All buffers on the stream's device and big enough; `state` addresses
    /// `n_slots * state_slot_stride` values of `format`; a step with a tree segment has a
    /// `tree_scratch`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn delta_window(
        &self,
        stream: &Stream,
        step: DevicePtr,
        dims: StepDims,
        shape: RecurrentShape,
        format: StateFormat,
        q: DevicePtr,
        kv: DevicePtr,
        alpha: DevicePtr,
        beta_in: DevicePtr,
        dt_bias: DevicePtr,
        ssm_a: DevicePtr,
        state: DevicePtr,
        state_slot_stride: u64,
        out: DevicePtr,
        tree_scratch: DevicePtr,
        tree_branch_stride: u64,
    ) -> Result<()> {
        checked(&shape)?;
        for p in [q, kv, out] {
            check_align("delta rule", p, 16)?;
        }
        Self::check_state(format, state, state_slot_stride)?;
        if dims.n_segs == 0 || dims.max_seg_rows == 0 {
            return Ok(());
        }
        // A step with a tree segment runs the shader that walks trees (and the chains beside
        // them); every other step runs the shader without the tree walk.
        let trees = tree_scratch != DevicePtr::NULL;
        let (function, rows_per_group) = if trees {
            self.delta_tree_kernel(&shape, format)?
        } else {
            self.delta_kernel(&shape, true, format)?
        };
        let args = Args::new()
            .ptr(step)
            .ptr(q)
            .ptr(kv)
            .ptr(alpha)
            .ptr(beta_in)
            .ptr(dt_bias)
            .ptr(ssm_a)
            .ptr(state)
            .u64(state_slot_stride)
            .ptr(out)
            .u32(shape.n_k_heads)
            .u32(shape.n_v_heads);
        let args = if trees { args.ptr(tree_scratch).u64(tree_branch_stride) } else { args };
        let grid = [shape.value_dim() / rows_per_group, dims.n_segs, 1];
        // SAFETY: the argument list matches layer_delta.glsl.
        unsafe { self.launch_3d("delta rule", function, stream, grid, args) }
    }

    /// Advances the delta-rule matrices of the segments that are not direct over
    /// their first `accepted` rows, from the kept `kv`, `alpha` and `beta_in`
    /// of the window (the arguments of [`LayerKernels::delta_window`]).
    ///
    /// # Safety
    ///
    /// As [`LayerKernels::delta_window`]; the kept buffers must still hold the
    /// window's values.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn delta_commit(
        &self,
        stream: &Stream,
        step: DevicePtr,
        dims: StepDims,
        shape: RecurrentShape,
        format: StateFormat,
        kv: DevicePtr,
        alpha: DevicePtr,
        beta_in: DevicePtr,
        dt_bias: DevicePtr,
        ssm_a: DevicePtr,
        state: DevicePtr,
        state_slot_stride: u64,
    ) -> Result<()> {
        checked(&shape)?;
        check_align("delta commit", kv, 16)?;
        Self::check_state(format, state, state_slot_stride)?;
        if dims.n_segs == 0 || dims.max_seg_rows == 0 {
            return Ok(());
        }
        let (function, rows_per_group) = self.delta_kernel(&shape, false, format)?;
        let args = Args::new()
            .ptr(step)
            .ptr(DevicePtr::NULL)
            .ptr(kv)
            .ptr(alpha)
            .ptr(beta_in)
            .ptr(dt_bias)
            .ptr(ssm_a)
            .ptr(state)
            .u64(state_slot_stride)
            .ptr(DevicePtr::NULL)
            .u32(shape.n_k_heads)
            .u32(shape.n_v_heads);
        let grid = [shape.value_dim() / rows_per_group, dims.n_segs, 1];
        // SAFETY: the argument list matches layer_delta.glsl.
        unsafe { self.launch_3d("delta commit", function, stream, grid, args) }
    }

    /// Advances the convolution windows over the accepted rows. `which`
    /// selects the segments: [`CommitSet::Deferred`] those that are not direct
    /// (with `accepted` rows, at the end of the step), [`CommitSet::Direct`] the
    /// direct ones (with all their rows, right after their window, while the
    /// raw inputs `qkv` are still there), [`CommitSet::All`] both.
    ///
    /// # Safety
    ///
    /// `qkv` must still hold the raw projections of the window.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn conv_commit(
        &self,
        stream: &Stream,
        step: DevicePtr,
        dims: StepDims,
        shape: RecurrentShape,
        which: CommitSet,
        (qkv, apart): (DevicePtr, Option<u32>),
        conv_state: DevicePtr,
        conv_slot_stride: u64,
    ) -> Result<()> {
        checked(&shape)?;
        if let Some(apart) = apart
            && apart < dims.n_rows
        {
            return Err(invalid(
                "convolution commit",
                format!("{apart} rows apart for {} rows of the step", dims.n_rows),
            ));
        }
        if dims.n_segs == 0 {
            return Ok(());
        }
        let args = Args::new()
            .ptr(step)
            .ptr(qkv)
            .ptr(conv_state)
            .u64(conv_slot_stride)
            .u32(shape.conv_dim())
            .u32(shape.key_dim())
            .u32(shape.norm_dim())
            .u32(apart.unwrap_or(0))
            .u32(shape.conv_kernel)
            .u32(which as u32);
        let grid = [shape.conv_dim().div_ceil(128), dims.n_segs, 1];
        // SAFETY: the argument list matches layer_conv_commit.comp.
        unsafe { self.launch_3d("convolution commit", self.conv_commit.get()?, stream, grid, args) }
    }

    /// The commit of a recurrent block: [`LayerKernels::conv_commit`] for the
    /// deferred segments and [`LayerKernels::delta_commit`]. Segments that were
    /// direct are done by their window (and `conv_commit(Direct)`).
    ///
    /// # Safety
    ///
    /// As the two it calls.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn commit(
        &self,
        stream: &Stream,
        step: DevicePtr,
        dims: StepDims,
        shape: RecurrentShape,
        format: StateFormat,
        qkv: (DevicePtr, Option<u32>),
        kv: DevicePtr,
        alpha: DevicePtr,
        beta_in: DevicePtr,
        dt_bias: DevicePtr,
        ssm_a: DevicePtr,
        conv_state: DevicePtr,
        conv_slot_stride: u64,
        state: DevicePtr,
        state_slot_stride: u64,
    ) -> Result<()> {
        // SAFETY: the callers' guarantees are those of the two functions.
        unsafe {
            self.conv_commit(
                stream,
                step,
                dims,
                shape,
                CommitSet::Deferred,
                qkv,
                conv_state,
                conv_slot_stride,
            )?;
            self.delta_commit(
                stream,
                step,
                dims,
                shape,
                format,
                kv,
                alpha,
                beta_in,
                dt_bias,
                ssm_a,
                state,
                state_slot_stride,
            )
        }
    }

    /// The step between two halves of a layer whose residual has streams mixed by constants: the
    /// write of a half's output `update` into the `streams` (`h[s] = keep[s] * h[s] + write[s] * u`,
    /// with `keep` and then `write` at the second address), then up to two reads of them,
    /// `rms(sum_s read[s] * h[s]) * norm`, as activations. `streams` has `rows` rows of `hc`
    /// streams of `n` f32 values and is written in place.
    ///
    /// # Safety
    ///
    /// `streams` must address `rows * hc * n` f32 values and the update `rows * n`, both 16-byte
    /// aligned, its weights `2 * hc`; of every read the weights `hc`, the norm `n` values (16-byte
    /// aligned) and the activations the bytes of `Kernels::quantize_activations` for `rows` rows of
    /// `n` values, all on the stream's device.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn stream_step(
        &self,
        stream: &Stream,
        streams: DevicePtr,
        write: Option<(DevicePtr, DevicePtr)>,
        reads: &[StreamRead],
        rows: u32,
        (hc, n): (u32, u32),
        eps: f32,
    ) -> Result<()> {
        if hc == 0
            || hc > STREAMS_MAX
            || n == 0
            || !n.is_multiple_of(32)
            || n > STREAMS_MAX_WIDTH
            || reads.len() > 2
        {
            return Err(invalid(
                "stream step",
                format!(
                    "{} reads of {hc} streams of {n} values (two of {STREAMS_MAX} of \
                     {STREAMS_MAX_WIDTH}, a multiple of 32)",
                    reads.len()
                ),
            ));
        }
        check_align("streams", streams, 16)?;
        if let Some((update, _)) = write {
            check_align("the update of the streams", update, 16)?;
        }
        for read in reads {
            check_align("the norm of a read of the streams", read.norm, 16)?;
            check_align("the rows of a read of the streams", read.act, 16)?;
        }
        if rows == 0 || (write.is_none() && reads.is_empty()) {
            return Ok(());
        }
        let (update, by) = write.unwrap_or((DevicePtr::NULL, DevicePtr::NULL));
        let mut args = Args::new().ptr(streams).ptr(update).ptr(by);
        for i in 0..2 {
            let (read, norm, act) =
                reads.get(i).map_or((DevicePtr::NULL, DevicePtr::NULL, DevicePtr::NULL), |r| {
                    (r.read, r.norm, r.act)
                });
            args = args.ptr(read).ptr(norm).ptr(act);
        }
        let args = args.u32(rows).u32(hc).u32(n).f32(eps);
        // SAFETY: the argument list matches layer_stream_step.comp.
        unsafe { self.stream_step.get()?.launch(stream, self.grid(rows), args) }
    }

    /// The gated norm of the recurrent block followed by the quantization of
    /// its result for the output projection: for every of `items` (row, head)
    /// pairs of `width` values, `rms_norm(o) * weight * gate(z)`, written as
    /// quantized activations (the layout of `Kernels::quantize_activations` over
    /// `items * width` values, then the f32 values; the bytes of
    /// [`ares_quant::act::Layout`], 16-byte aligned). `width` is 64, 128 or 256.
    ///
    /// # Safety
    ///
    /// `o` and `z` must address `items * width` f32 values (16-byte aligned),
    /// `weight` `width` values, `act` the bytes above; `f32_out`, when given,
    /// must address `items * width` f32 values (16-byte aligned) and receives
    /// the same values in f32.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gated_norm_quant(
        &self,
        stream: &Stream,
        norm: GatedNorm,
        o: DevicePtr,
        z: DevicePtr,
        (weight, weight_heads): (DevicePtr, u32),
        act: DevicePtr,
        items: u32,
        width: u32,
        eps: f32,
        f32_out: Option<DevicePtr>,
    ) -> Result<()> {
        if !matches!(width, 64 | 128 | 256) {
            return Err(invalid("gated norm", format!("width {width} (64, 128 or 256)")));
        }
        for p in [o, z, weight, act] {
            check_align("gated norm", p, 16)?;
        }
        if let Some(out) = f32_out {
            check_align("gated norm f32 output", out, 16)?;
        }
        if items.checked_mul(width).is_none() {
            return Err(invalid("gated norm", format!("{items} items of {width} values")));
        }
        if weight_heads == 0 || !items.is_multiple_of(weight_heads) {
            return Err(invalid(
                "gated norm",
                format!("weights of {weight_heads} heads for {items} items"),
            ));
        }
        if items == 0 {
            return Ok(());
        }
        let args = Args::new()
            .ptr(o)
            .ptr(z)
            .ptr(weight)
            .ptr(act)
            .u32(items)
            .u32(width)
            .f32(eps)
            .u32(norm.code())
            .u32(weight_heads)
            .ptr(f32_out.unwrap_or(DevicePtr::NULL));
        // SAFETY: the argument list matches layer_gated_norm_quant.comp.
        unsafe {
            let form = &self.gated_norm_quant[gated_form(norm, weight_heads)];
            form.get()?.launch(stream, self.grid(items.div_ceil(8)), args)
        }
    }

    /// The hidden values of a feed-forward part (what `activation` makes of the products `gate` and
    /// `up`) quantized for the down projection, over `n_values` values (a multiple of 32): `act`
    /// gets the layout of `Kernels::quantize_activations`, then the f32 values (the bytes of
    /// [`ares_quant::act::Layout`]).
    ///
    /// # Safety
    ///
    /// `gate` (where the activation has one) and `up` must address `n_values` f32 values (16-byte
    /// aligned), `act` the bytes of [`ares_quant::act::Layout`] for them.
    pub unsafe fn hidden_quant(
        &self,
        stream: &Stream,
        activation: Activation,
        gate: Option<DevicePtr>,
        up: DevicePtr,
        act: DevicePtr,
        n_values: u32,
    ) -> Result<()> {
        if n_values == 0 || !n_values.is_multiple_of(32) {
            return Err(invalid("hidden values", format!("{n_values} values (a multiple of 32)")));
        }
        let gate = gate_of(activation, gate)?;
        for p in [gate, up, act] {
            check_align("hidden values", p, 16)?;
        }
        let (act_form, clamp) = activation.code();
        let args = Args::new().ptr(gate).ptr(up).ptr(act).u32(n_values).u32(act_form).f32(clamp);
        let threads = n_values / 4;
        let kernel = self.hidden_quant.of(activation)[0].get()?;
        // SAFETY: the argument list matches layer_hidden_quant.comp.
        unsafe { kernel.launch(stream, self.grid(threads.div_ceil(256)), args) }
    }

    /// The gated norm of the recurrent block as f16 activations for the output projection:
    /// for each of `n_rows` rows its `n_heads` heads of `width` values,
    /// `rms_norm(o) * weight * gate(z)`, written as `n_rows` rows of `n_heads * width` f16
    /// values in the form of `Kernels::prepare_activations` with `ActivationForm::F16`, the
    /// bytes its conversion of the values [`LayerKernels::gated_norm_quant`] keeps would give.
    /// `width` is 64, 128 or 256. (CUDA's keeps a row in registers and takes at most 64 heads;
    /// this one computes a row twice and takes any number.) A device without f16 arithmetic in
    /// shaders (`shaderFloat16`) is refused by name.
    ///
    /// # Safety
    ///
    /// `o` and `z` must address `n_rows * n_heads * width` f32 values, `weight` `width`
    /// values and `act` the f16 activations of `n_rows` rows of `n_heads * width` values, all
    /// 16-byte aligned, on the stream's device; `f32_out`, when given, must address
    /// `n_rows * n_heads * width` f32 values and receives the same values in f32.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gated_norm_f16(
        &self,
        stream: &Stream,
        norm: GatedNorm,
        o: DevicePtr,
        z: DevicePtr,
        (weight, weight_heads): (DevicePtr, u32),
        act: DevicePtr,
        n_rows: u32,
        n_heads: u32,
        width: u32,
        eps: f32,
        f32_out: Option<DevicePtr>,
    ) -> Result<()> {
        needs_float16(stream, "the gated norm into f16 activations")?;
        if !matches!(width, 64 | 128 | 256) {
            return Err(invalid("gated norm", format!("width {width} (64, 128 or 256)")));
        }
        for p in [o, z, weight, act] {
            check_align("gated norm", p, 16)?;
        }
        if let Some(out) = f32_out {
            check_align("gated norm f32 output", out, 16)?;
        }
        if weight_heads != 1 && weight_heads != n_heads {
            return Err(invalid(
                "gated norm",
                format!("weights of {weight_heads} heads for {n_heads}"),
            ));
        }
        if n_heads.checked_mul(width).is_none() {
            return Err(invalid("gated norm", format!("{n_heads} heads of {width} values")));
        }
        if n_rows == 0 || n_heads == 0 {
            return Ok(());
        }
        let args = Args::new()
            .ptr(o)
            .ptr(z)
            .ptr(weight)
            .ptr(act)
            .u32(n_rows)
            .u32(n_heads)
            .u32(width)
            .f32(eps)
            .u32(norm.code())
            .u32(weight_heads)
            .ptr(f32_out.unwrap_or(DevicePtr::NULL));
        // SAFETY: the argument list matches layer_gated_norm_f16.comp.
        unsafe {
            let form = &self.gated_norm_f16[gated_form(norm, weight_heads)];
            form.get()?.launch(stream, self.grid(n_rows), args)
        }
    }

    /// The hidden values of a feed-forward part (what `activation` makes of the products `gate`
    /// and `up`) as f16 activations for the down projection: `n_rows` rows of `n_in`
    /// values (a multiple of 32), in the form of `Kernels::prepare_activations` with
    /// `ActivationForm::F16`, the bytes its conversion of the values
    /// [`LayerKernels::hidden_quant`] keeps would give. (CUDA's keeps a row in registers and
    /// takes at most 24576 values; this one computes a row twice and takes any width.) A
    /// device without f16 arithmetic in shaders is refused by name, as for the gated norm.
    ///
    /// # Safety
    ///
    /// `gate` (where the activation has one) and `up` must address `n_rows * n_in` f32 values and
    /// `act` the f16 activations of `n_rows` rows of `n_in` values, all 16-byte aligned, on the
    /// stream's device.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn hidden_f16(
        &self,
        stream: &Stream,
        activation: Activation,
        gate: Option<DevicePtr>,
        up: DevicePtr,
        act: DevicePtr,
        n_rows: u32,
        n_in: u32,
    ) -> Result<()> {
        needs_float16(stream, "hidden values as f16 activations")?;
        if n_in == 0 || !n_in.is_multiple_of(32) {
            return Err(invalid(
                "hidden values",
                format!("rows of {n_in} values (a multiple of 32)"),
            ));
        }
        let gate = gate_of(activation, gate)?;
        for p in [gate, up, act] {
            check_align("hidden values", p, 16)?;
        }
        if n_rows == 0 {
            return Ok(());
        }
        let (act_form, clamp) = activation.code();
        let args =
            Args::new().ptr(gate).ptr(up).ptr(act).u32(n_rows).u32(n_in).u32(act_form).f32(clamp);
        let kernel = self.hidden_f16.of(activation)[0].get()?;
        // SAFETY: the argument list matches layer_hidden_f16.comp.
        unsafe { kernel.launch(stream, self.grid(n_rows), args) }
    }

    /// Puts `n_rows` rows of `width` f32 values at `src` into rows of `dst_width` values at
    /// `dst`, from column `at` on: the place of a result that was computed as some columns of
    /// a wider one (the logits of a head that lies on the device in parts).
    ///
    /// # Safety
    ///
    /// `src` must address `n_rows * width` f32 values and `dst` `n_rows * dst_width`, on the
    /// stream's device, not overlapping.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn place_rows(
        &self,
        stream: &Stream,
        src: DevicePtr,
        dst: DevicePtr,
        n_rows: u32,
        width: u32,
        dst_width: u32,
        at: u32,
    ) -> Result<()> {
        let fits = at.checked_add(width).is_some_and(|end| end <= dst_width);
        let groups = (u64::from(n_rows) * u64::from(width)).div_ceil(256);
        if !fits || groups > u64::from(u32::MAX) {
            return Err(invalid(
                "place rows",
                format!("{n_rows} rows of {width} values at column {at} of {dst_width}"),
            ));
        }
        if groups == 0 {
            return Ok(());
        }
        let args = Args::new().ptr(src).ptr(dst).u32(n_rows).u32(width).u32(dst_width).u32(at);
        // SAFETY: the argument list matches layer_place_rows.comp.
        unsafe { self.place_rows.get()?.launch(stream, self.grid(groups as u32), args) }
    }
}

/// What a merge of a tensor split does with the residual stream after it
/// added the devices' partial results to it (`shaders/layer_merge_wire.comp`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum MergeNorm {
    /// Nothing.
    None,
    /// The RMS norm with `weight`, as f32 rows at `out`.
    Rows { weight: DevicePtr, out: DevicePtr },
    /// The RMS norm with `weight`, quantized into `act` for the weight
    /// kernels: the layout of `Kernels::quantize_activations` over all rows, then the
    /// f32 values (the bytes of [`ares_quant::act::Layout`]).
    Quantized { weight: DevicePtr, act: DevicePtr },
    /// Sum the partials, RMS-normalise the sum with `post_weight` and
    /// `post_eps`, add that to the residual, and nothing more.
    PostNone { post_weight: DevicePtr, post_eps: f32 },
    /// As [`MergeNorm::PostNone`], then [`MergeNorm::Rows`].
    PostRows { post_weight: DevicePtr, post_eps: f32, weight: DevicePtr, out: DevicePtr },
    /// As [`MergeNorm::PostNone`], then [`MergeNorm::Quantized`].
    PostQuantized { post_weight: DevicePtr, post_eps: f32, weight: DevicePtr, act: DevicePtr },
}

impl MergeNorm {
    /// The kernel's arguments: weight, rows, activations, the post-norm weight
    /// and epsilon, and the mode with the bit for the wide wire form.
    fn args(self, wire: Wire) -> (DevicePtr, DevicePtr, DevicePtr, DevicePtr, f32, u32) {
        let wide = match wire {
            Wire::F16 => 0,
            Wire::F32 => 256,
        };
        match self {
            Self::None => {
                (DevicePtr::NULL, DevicePtr::NULL, DevicePtr::NULL, DevicePtr::NULL, 0.0, wide)
            }
            Self::Rows { weight, out } => {
                (weight, out, DevicePtr::NULL, DevicePtr::NULL, 0.0, 1 | wide)
            }
            Self::Quantized { weight, act } => {
                (weight, DevicePtr::NULL, act, DevicePtr::NULL, 0.0, 2 | wide)
            }
            Self::PostNone { post_weight, post_eps } => {
                (DevicePtr::NULL, DevicePtr::NULL, DevicePtr::NULL, post_weight, post_eps, 8 | wide)
            }
            Self::PostRows { post_weight, post_eps, weight, out } => {
                (weight, out, DevicePtr::NULL, post_weight, post_eps, 9 | wide)
            }
            Self::PostQuantized { post_weight, post_eps, weight, act } => {
                (weight, DevicePtr::NULL, act, post_weight, post_eps, 10 | wide)
            }
        }
    }
}

/// How a partial result crosses between the devices of a tensor split.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Wire {
    /// As f16, each row with a power of two that keeps it in range: half the
    /// bytes, and every value rounded to 11 bits.
    F16,
    /// As f32: the exact sum.
    F32,
}

/// The bytes `n_rows` rows of `d` values take on the wire between the devices
/// of a tensor split: the rows and one f32 factor per row. The form is the CUDA
/// layer's, byte for byte.
pub fn partial_wire_bytes(wire: Wire, n_rows: u32, d: u32) -> u64 {
    let values = u64::from(n_rows) * u64::from(d);
    let rows = match wire {
        Wire::F16 => (values * 2).next_multiple_of(4),
        Wire::F32 => values * 4,
    };
    rows + u64::from(n_rows) * 4
}

/// The widest row the merge kernels hold in registers: 256 invocations of 4 values times the
/// 8 chunks each keeps in `layer_merge_wire.comp`.
pub const MAX_MERGE_WIDTH: u32 = 8192;

/// Rows of the merge kernels are whole groups of 32 values (the groups of the quantized
/// activations), at most [`MAX_MERGE_WIDTH`] values.
fn check_merge_width(what: &'static str, d: u32) -> Result<()> {
    if d == 0 || !d.is_multiple_of(32) || d > MAX_MERGE_WIDTH {
        return Err(invalid(
            what,
            format!("rows of {d} values (a multiple of 32, at most {MAX_MERGE_WIDTH})"),
        ));
    }
    Ok(())
}

/// The merges of a tensor split. A partial crosses between Vulkan devices as a copy
/// ([`crate::Mesh`], [`crate::Lane`]); there is no kernel that writes into a peer's memory
/// (`merge_push` of the CUDA layer), because Vulkan has no peer memory.
impl LayerKernels {
    /// Writes the wire form `form` of `n_rows` rows of `d` f32 values at `p`
    /// to `wire` ([`partial_wire_bytes`] bytes).
    ///
    /// # Safety
    ///
    /// `p` must address `n_rows * d` f32 values and `wire` the bytes above,
    /// both 16-byte aligned, on the stream's device.
    pub unsafe fn partial_to_wire(
        &self,
        stream: &Stream,
        form: Wire,
        p: DevicePtr,
        wire: DevicePtr,
        n_rows: u32,
        d: u32,
    ) -> Result<()> {
        check_merge_width("partial to wire", d)?;
        check_align("partial to wire", p, 16)?;
        check_align("partial to wire", wire, 16)?;
        if n_rows == 0 {
            return Ok(());
        }
        let args =
            Args::new().ptr(p).ptr(wire).u32(n_rows).u32(d).u32(u32::from(form == Wire::F32));
        // SAFETY: the argument list matches layer_partial_to_wire.comp.
        unsafe { self.partial_to_wire.get()?.launch(stream, self.grid(n_rows), args) }
    }

    /// `x += ` the sum of all devices' partials of `n_rows` rows of `d`
    /// values, then what `norm` says. The partials are in wire form `form`: this
    /// device's at `own`, the `n_peers` others' in device order at `peers`,
    /// `peer_stride` bytes apart; `own_rank` is this device's place in that
    /// order. Every device that merges the same partials gets the same sum, bit for bit.
    ///
    /// # Safety
    ///
    /// `x` must address `n_rows * d` f32 values, `own` and every peer region
    /// [`partial_wire_bytes`] bytes, and the buffers of `norm` what it says,
    /// all 16-byte aligned, on the stream's device.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn merge_wire(
        &self,
        stream: &Stream,
        form: Wire,
        x: DevicePtr,
        own: DevicePtr,
        peers: DevicePtr,
        peer_stride: u64,
        n_peers: u32,
        own_rank: u32,
        n_rows: u32,
        d: u32,
        norm: MergeNorm,
        eps: f32,
    ) -> Result<()> {
        check_merge_width("merge", d)?;
        if n_peers >= 8 || own_rank > n_peers || !peer_stride.is_multiple_of(16) {
            return Err(invalid(
                "merge",
                format!(
                    "device {own_rank} of {} with regions {peer_stride} bytes apart",
                    n_peers + 1
                ),
            ));
        }
        let (weight, xn, act, post_weight, post_eps, mode) = norm.args(form);
        for ptr in [x, own, peers, weight, xn, act, post_weight] {
            check_align("merge", ptr, 16)?;
        }
        if n_rows == 0 {
            return Ok(());
        }
        let args = Args::new()
            .ptr(x)
            .ptr(own)
            .ptr(peers)
            .u64(peer_stride)
            .ptr(weight)
            .ptr(xn)
            .ptr(act)
            .u32(n_peers)
            .u32(own_rank)
            .u32(n_rows)
            .u32(d)
            .f32(eps)
            .u32(mode)
            .ptr(post_weight)
            .f32(post_eps);
        // SAFETY: the argument list matches layer_merge_wire.comp.
        unsafe { self.merge_wire.get()?.launch(stream, self.grid(n_rows), args) }
    }
}

#[cfg(test)]
mod tests {
    use ares_core::{OutputGate, RecurrentForm};

    use super::*;

    /// A load makes the pipelines of the layers its model has and no others: of Mistral 5 Nano the
    /// delta product, the gated norm with the gate in front and a weight for each head, its
    /// activation and the step of its streams; of a Qwen model the gated delta rule and its forms.
    #[test]
    fn a_load_makes_the_pipelines_of_the_layers_its_model_has() {
        if std::env::var_os("ARES_TEST_VULKAN").is_none() {
            eprintln!("skipped: set ARES_TEST_VULKAN=1 to run the tests that open Vulkan devices");
            return;
        }
        let made = |lazy: &Arc<Lazy>| lazy.is_made();
        for ordinal in crate::test_devices().unwrap() {
            let device = Device::open(ordinal).unwrap();
            if device.physical().quantized_unsupported.is_some() {
                continue;
            }
            let kernels = Kernels::load(&device).unwrap();
            let shape = RecurrentShape {
                n_k_heads: 24,
                n_v_heads: 24,
                head_dim: 128,
                head_v_dim: 64,
                updates: 3,
                conv_kernel: 4,
            };
            let squared = Activation::SquaredRelu { bound: 16.0 };
            let nano = LayerForms {
                recurrent: Some(RecurrentForm {
                    shape,
                    state_f16: false,
                    norm: GatedNorm { gate: OutputGate::Silu, in_front: true },
                    norm_heads: 24,
                }),
                activations: vec![squared],
                fixed_streams: true,
                rotates: false,
            };
            let qwen = LayerForms {
                recurrent: Some(RecurrentForm {
                    shape: RecurrentShape::delta_rule(16, 32, 128, 4),
                    state_f16: true,
                    norm: GatedNorm::behind(OutputGate::Sigmoid),
                    norm_heads: 1,
                }),
                activations: vec![Activation::PLAIN],
                fixed_streams: false,
                rotates: true,
            };
            for (forms, is_nano) in [(&nano, true), (&qwen, false)] {
                let k = LayerKernels::load(&kernels).unwrap();
                k.prepare(forms).unwrap();
                let rule = &k.delta[k.delta_selected].1;
                let what = format!("{}, Mistral's: {is_nano}", device.info().name);
                assert!(made(&k.embed_gather) && made(&k.conv_window), "{what}");
                assert!(!made(&k.head_norm), "{what}: the head norm is launched by nothing");
                for (lazy, name, of_nano) in [
                    (&k.rope_table, "the rope table", false),
                    (&k.product.window_f32, "the product's window", true),
                    (&k.product.commit_f32, "the product's commit", true),
                    (&k.gated_norm_quant[1], "the norm behind the gate", true),
                    (&k.hidden_quant.of(squared)[0], "the squared ReLU", true),
                    (&k.stream_step, "the streams' step", true),
                    (&rule.window_f16, "the rule's window", false),
                    (&rule.commit_f16, "the rule's commit", false),
                    (&k.gated_norm_quant[0], "the gate behind the norm", false),
                    (&k.hidden_quant.of(Activation::PLAIN)[0], "SwiGLU", false),
                ] {
                    assert_eq!(made(lazy), of_nano == is_nano, "{what}: {name}");
                }
            }
        }
    }

    /// The widest row of the merge kernels is what the shader holds in registers: 256
    /// invocations of 4 values times `MAX_CHUNKS_PER_THREAD` chunks. The number is written in two
    /// places, so a change to one is caught here.
    #[test]
    fn the_widest_merge_row_is_what_the_shader_holds() {
        let source = include_str!("../shaders/layer_merge_wire.comp");
        let chunks: u32 = source
            .lines()
            .find_map(|line| line.strip_prefix("const uint MAX_CHUNKS_PER_THREAD = "))
            .and_then(|rest| rest.trim_end_matches(';').parse().ok())
            .expect("the shader names MAX_CHUNKS_PER_THREAD");
        let invocations: u32 = source
            .lines()
            .find_map(|line| line.strip_prefix("layout(local_size_x = "))
            .and_then(|rest| rest.split(')').next()?.parse().ok())
            .expect("the shader names its workgroup size");
        assert_eq!(MAX_MERGE_WIDTH, invocations * 4 * chunks);
        // The loops over the registers are unrolled, or the array is indexed at run time.
        for line in source.lines().filter(|l| l.contains("i < MAX_CHUNKS_PER_THREAD")) {
            assert!(line.contains("[[unroll]]"), "{line}");
        }
    }
}
