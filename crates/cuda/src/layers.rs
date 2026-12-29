//! The layer kernels: everything a model needs between the matrix products and
//! attention, from `kernels/layers.cu`.
//!
//! They take their sizes as arguments and read what varies from step to step
//! (which rows belong to which sequence, their tokens and positions, which
//! slot of recurrent state a sequence owns) from the **step record**
//! ([`StepRecord`]): one small buffer that the conductor writes into pinned
//! memory and uploads once per step. A step carries rows of any mix of
//! sequences, one [`Segment`] of consecutive rows per sequence.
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
//!                  (a prompt's long direct segments in chunks on the tensor cores, which
//!                  leave their products in place of q and the keys of kv)
//! conv_commit(Direct)                 direct segments: windows advance now, while qkv is there
//! gated_norm_quant o, z -> activations for ssm_out                    (then the product, residual)
//! ... end of the step, after verification wrote `accepted` into the record:
//! commit           conv windows and matrices of the deferred segments, from the kept
//!                  qkv, kv, alpha, beta_in
//! ```
//!
//! What a block keeps for the commit of deferred segments: `qkv` (`conv_dim` values per
//! row), `kv` (`key_dim + value_dim`), `alpha` and `beta_in` (`n_v_heads` each): 18 528
//! values per row for the 27B. Direct segments need none of it after their own launches, so
//! a step without drafts can reuse one set of buffers for all blocks.
//!
//! The delta rule of prompts in chunks ([`LayerKernels::delta_path`], [`DeltaPath`]):
//! `kernels/layer_delta_chunk.cuh`, ported from Basalt (`docs/dev/architecture/kernels.md`).
//!
//! All launches are `unsafe`: the device trusts the addresses it is given.

use ares_core::{Activation, GatedNorm, GgmlType, RecurrentShape};

use crate::device::Device;
use crate::error::{Error, Result, check_align, invalid};
use crate::memory::DevicePtr;
use crate::mesh::{PUSH_MAX_ROWS, PushSlot};
use crate::module::{Args, Function, Image, Module, image};
use crate::stream::Stream;

static IMAGE: Image = image!("layers");

const SEG_BYTES: usize = 32;
const HEADER_BYTES: usize = 32;
const FLAG_DIRECT: u32 = 1;
/// The rows of the segment are a replay: their cells are cached already, and
/// they write none (the runtime's record has the same bit).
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
    pub n_rows: u32,
    pub n_segs: u32,
    /// The length of the longest segment.
    pub max_seg_rows: u32,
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
/// layout `kernels/layer_step.cuh` documents. Upload [`StepRecord::as_bytes`]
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
    /// says (`RecordView::tokens_offset` reads the same in `ares-runtime`): a step's tokens
    /// lie there, one u32 per row.
    pub fn tokens_offset(&self) -> u32 {
        u32::from_le_bytes(self.bytes[20..24].try_into().expect("a header of 32 bytes"))
    }

    /// Marks segment `segment`, a direct one, as a replay: its rows read the
    /// cells their sequence has cached already and write none, and the
    /// kernels that write per segment (the pooled keys of an indexer) leave
    /// it out.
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

/// How the delta-rule matrices are stored. The arithmetic is f32 either way.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StateFormat {
    F32,
    F16,
}

impl StateFormat {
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
    pub n_head: u32,
    pub n_kv_head: u32,
    pub head_dim: u32,
    /// The query projection holds the queries alone, and the gate comes from a separate
    /// projection already in `gate_out` (`muse-glimmer`), instead of the query then its
    /// gate per head.
    pub separate_gate: bool,
    /// Rotate adjacent pairs `(2p, 2p + 1)` (llama.cpp's normal RoPE) rather than
    /// `(p, p + head_dim / 2)`.
    pub normal_rope: bool,
}

/// The kernels that walk the rows of a step over the matrices of one kind of delta rule
/// (`ARES_DELTA_KERNELS` in `kernels/layers.cu`). Each by the format of the state, f32 and f16.
#[derive(Clone, Debug)]
struct DeltaWalk {
    window: [Function; 2],
    /// The window kernels that also walk the segments of draft trees: launched only for a step
    /// that has one, because the tree walk costs registers that the chain kernels above do not
    /// pay.
    tree: [Function; 2],
    commit: [Function; 2],
    /// Rows of the matrix a block takes, and its threads: `RB` and `RB * LPR` there.
    rows: u32,
    threads: u32,
}

impl DeltaWalk {
    /// The kernels named `suffix`, whose blocks take `rows` rows with `lanes` lanes each.
    fn load(module: &Module, suffix: &str, [lanes, rows]: [u32; 2]) -> Result<Self> {
        let both = |what: &str| -> Result<[Function; 2]> {
            Ok([
                module.function(&format!("ares_delta_{what}_f32_{suffix}"))?,
                module.function(&format!("ares_delta_{what}_f16_{suffix}"))?,
            ])
        };
        Ok(Self {
            window: both("window")?,
            tree: both("tree")?,
            commit: both("commit")?,
            rows,
            threads: lanes * rows,
        })
    }
}

/// The place of the kernels of `format` in a [`DeltaWalk`].
const fn by_format(format: StateFormat) -> usize {
    match format {
        StateFormat::F32 => 0,
        StateFormat::F16 => 1,
    }
}

/// The delta-rule kernels: the row walks of the two kinds, and the chunked kernels of prompts
/// (`ARES_DELTA_CHUNK_KERNELS`, `kernels/layer_delta_chunk.cuh`) with what the device holds of
/// each stripe width.
#[derive(Clone, Debug)]
struct DeltaKernels {
    /// The gated delta rule: one update, values as wide as keys.
    rule: DeltaWalk,
    /// The delta product: three updates of values half as wide as the keys.
    product: DeltaWalk,
    prepare: Function,
    /// By stripe width ([`DELTA_CHUNK_STRIPES`]).
    chunk_f32: [Function; 3],
    chunk_f16: [Function; 3],
    /// Blocks of each stripe width one multiprocessor holds at once.
    chunk_resident: [u32; 3],
    multiprocessors: u32,
    /// Whether [`LayerKernels::delta_window`] takes chunks on this device's class
    /// ([`chunks_by_default`]).
    chunks_by_default: bool,
}

impl DeltaKernels {
    /// The row walk of `shape`, refused by its sizes where no kernel is built for them.
    fn walk(&self, shape: &RecurrentShape) -> Result<&DeltaWalk> {
        checked(shape)?;
        match (shape.updates, shape.head_v_dim) {
            (1, 128) => Ok(&self.rule),
            (3, 64) => Ok(&self.product),
            (updates, width) => Err(invalid(
                "delta rule",
                format!(
                    "{updates} updates of values {width} wide (the kernels are built for one of \
                     128 and for three of 64)"
                ),
            )),
        }
    }
}

/// Refuses sizes of a recurrent block that no kernel takes.
fn checked(shape: &RecurrentShape) -> Result<()> {
    shape.check().map_err(|detail| invalid("recurrent shape", detail))
}

/// Whether the chunked delta rule is built for `shape`.
fn chunks_take(shape: &RecurrentShape) -> bool {
    shape.head_dim == DELTA_CHUNK_WIDTH
        && (shape.updates, shape.head_v_dim) == (1, DELTA_CHUNK_WIDTH)
        && shape.n_k_heads > 0
        && shape.n_v_heads.is_multiple_of(shape.n_k_heads)
        && shape.n_v_heads / shape.n_k_heads <= DELTA_CHUNK_GROUP
}

/// The lanes a row and the rows a block of the row walks, of the gated delta rule and of the delta
/// product (`ARES_DELTA_KERNELS` in `kernels/layers.cu`).
const DELTA_RULE_SHAPE: [u32; 2] = [2, 64];
const DELTA_PRODUCT_SHAPE: [u32; 2] = [4, 32];

/// Rows of a chunk of the chunked delta rule (`ARES_DELTA_CHUNK_ROWS`).
pub const DELTA_CHUNK_ROWS: u32 = 16;
/// The head width the chunked delta rule takes (`ARES_DELTA_CHUNK_WIDTH`).
const DELTA_CHUNK_WIDTH: u32 = 128;
/// The most value heads per key head the chunked delta rule takes (`ARES_DELTA_CHUNK_GROUP`):
/// their controls lie in place of the keys.
const DELTA_CHUNK_GROUP: u32 = 3;
/// The stripe widths (value columns a block) the chunked kernels are built for.
pub const DELTA_CHUNK_STRIPES: [u32; 3] = [16, 32, 64];
/// Threads of the chunked delta rule's preparation (`ARES_DELTA_CHUNK_PREPARE_THREADS`).
const DELTA_CHUNK_PREPARE_THREADS: u32 = 128;
/// The fewest rows of a direct segment the chunked delta rule takes by default.
pub const DELTA_CHUNK_MIN_ROWS: u32 = 64;

/// Dynamic shared memory of a chunked delta-rule block: the ring of `ARES_DELTA_CHUNK_STAGES`
/// (2) packets of q and k (8192 bytes each) and two barriers a stage. On an AMD card (`amd`) two
/// stages of a packet, k a second time across and the control (`AresDeltaStage` in
/// `kernels/hip/delta_chunk_tiles.cuh`).
const fn delta_chunk_ring_bytes(amd: bool) -> u32 {
    if amd { 2 * (8192 + 4096 + 2176) } else { 2 * 8192 + 2 * 2 * 8 }
}

/// Threads of a chunked delta-rule block of stripe width `stripe`: a warp per 8 value columns
/// and the producer.
const fn delta_chunk_threads(stripe: u32) -> u32 {
    (stripe / 8 + 1) * 32
}

/// The stripe width of the chunked delta rule for `n_v_heads` value heads on a device of
/// `multiprocessors` that holds `resident[i]` blocks of the width `DELTA_CHUNK_STRIPES[i]` at
/// once; `None` if it holds none of any width.
///
/// Each block walks all chunks of its segment on the tensor cores of its multiprocessor, so
/// the time of the launch is that of the busiest multiprocessor: the blocks it holds at once
/// share it, and the blocks that find no place run the segment again after them. The cost of
/// a width is the blocks the busiest multiprocessor runs, in its full rounds and in the last,
/// times a block's work: its columns and a fixed part for the chunk's q, k and control, which
/// every block loads (`DELTA_CHUNK_BLOCK_COLUMNS`, 8 columns' worth). The cheapest width wins,
/// the wider at a tie.
pub fn chunk_stripe(n_v_heads: u32, multiprocessors: u32, resident: [u32; 3]) -> Option<u32> {
    let mut best: Option<(u64, u32)> = None;
    for (i, stripe) in DELTA_CHUNK_STRIPES.into_iter().enumerate() {
        if resident[i] == 0 || multiprocessors == 0 {
            continue;
        }
        let blocks = u64::from(n_v_heads) * u64::from(DELTA_CHUNK_WIDTH / stripe);
        let sms = u64::from(multiprocessors);
        let capacity = sms * u64::from(resident[i]);
        let busiest =
            blocks / capacity * u64::from(resident[i]) + (blocks % capacity).div_ceil(sms);
        let cost = busiest * u64::from(stripe + DELTA_CHUNK_BLOCK_COLUMNS);
        if best.is_none_or(|(lowest, _)| cost <= lowest) {
            best = Some((cost, stripe));
        }
    }
    best.map(|(_, stripe)| stripe)
}

/// The fixed work of a block of the chunked delta rule in value columns' worth (see
/// [`chunk_stripe`]). With 8 the rule picks, for a step of 512 rows, the fastest width or one
/// within 1.3 % of it for the 27B's and the 35B-A3B's heads on the RTX 4070 and the RTX 3060
/// (`layers_bench`, 2026-12-09); with 32 it took stripes of 64, 5 to 13 % slower on the RTX 4070.
const DELTA_CHUNK_BLOCK_COLUMNS: u32 = 8;

/// The GPU classes (compute capabilities) on which the chunked delta rule was held to the row
/// walk (`ares-cuda --test layers`) and timed against it (`layers_bench`, the stripe widths
/// [`chunk_stripe`] picks among): Ampere's GeForce cards (8.6, the RTX 3060) and Ada's (8.9,
/// the RTX 4070), 2026-12-09. On any other class [`LayerKernels::delta_window`] keeps the row
/// walk until both have run there: a class joins this list with its measurement
/// (`docs/dev/architecture/kernels.md`). Blackwell (12.0) is owed; ptxas spills 16 bytes in
/// the stripes of 32 and 64 there and on 10.0. Turing (7.5) is owed too: its paths of the
/// chunked kernels (f32 products in place of TF32, a shared word in place of `mbarrier`) were
/// held to the row walk in a test build of them on 8.6 and 8.9, not timed.
const DELTA_CHUNK_CLASSES: [(u32, u32); 2] = [(8, 6), (8, 9)];

/// Whether prompts take the chunked delta rule by default on a device of compute capability
/// `class`: the classes it was held to the row walk and timed against it on (Ampere's and Ada's
/// GeForce cards, 8.6 and 8.9; `DELTA_CHUNK_CLASSES`).
pub fn chunks_by_default(class: (u32, u32)) -> bool {
    DELTA_CHUNK_CLASSES.contains(&class)
}

/// How [`LayerKernels::delta_window_on`] runs the delta rule over the rows of a step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeltaPath {
    /// Row by row, every segment (`layer_delta.cuh`).
    Rows,
    /// The direct segments of at least `min_rows` rows in chunks of [`DELTA_CHUNK_ROWS`] on the
    /// tensor cores, blocks of `stripe` value columns (one of [`DELTA_CHUNK_STRIPES`]); their
    /// last rows past a whole chunk and every other segment row by row.
    Chunks { min_rows: u32, stripe: u32 },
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

/// The most streams [`LayerKernels::stream_step`] takes (`ARES_STREAMS_MAX`), and the widest rows.
const STREAMS_MAX: u32 = 4;
const STREAMS_MAX_WIDTH: u32 = 8192;

/// The layer kernels on one device.
#[derive(Clone, Debug)]
pub struct LayerKernels {
    device: Device,
    embed_gather: Function,
    head_norm: Function,
    gather_rows: Function,
    rope_table: Function,
    attn_prep: Function,
    gated_norm_quant: Function,
    hidden_quant: Function,
    gated_norm_f16: Function,
    hidden_f16: Function,
    place_rows: Function,
    partial_to_wire: Function,
    merge_wire: Function,
    merge_push: Function,
    merge_push2: Function,
    conv_window: Function,
    conv_commit: Function,
    stream_step: Function,
    delta: DeltaKernels,
}

impl LayerKernels {
    /// Loads the layer kernels on `device`.
    pub fn load(device: &Device) -> Result<Self> {
        let module = Module::built(device, &IMAGE)?;
        let delta = DeltaKernels {
            rule: DeltaWalk::load(&module, "d128", DELTA_RULE_SHAPE)?,
            product: DeltaWalk::load(&module, "d128_v64_u3", DELTA_PRODUCT_SHAPE)?,
            prepare: module.function("ares_delta_chunk_prepare_d128")?,
            chunk_f32: [
                module.function("ares_delta_chunk_f32_d128_v16")?,
                module.function("ares_delta_chunk_f32_d128_v32")?,
                module.function("ares_delta_chunk_f32_d128_v64")?,
            ],
            chunk_f16: [
                module.function("ares_delta_chunk_f16_d128_v16")?,
                module.function("ares_delta_chunk_f16_d128_v32")?,
                module.function("ares_delta_chunk_f16_d128_v64")?,
            ],
            chunk_resident: [0; 3],
            multiprocessors: device.info().multiprocessors,
            chunks_by_default: chunks_by_default(device.info().compute_capability),
        };
        let mut delta = delta;
        for (i, stripe) in DELTA_CHUNK_STRIPES.into_iter().enumerate() {
            let threads = delta_chunk_threads(stripe);
            let ring = delta_chunk_ring_bytes(device.info().gfx.is_some());
            let mut resident = u32::MAX;
            for function in [&delta.chunk_f32[i], &delta.chunk_f16[i]] {
                function.allow_dynamic_shared(ring)?;
                resident = resident.min(function.blocks_per_multiprocessor(threads, ring)?);
            }
            delta.chunk_resident[i] = resident;
        }
        Ok(Self {
            device: device.clone(),
            embed_gather: module.function("ares_embed_gather")?,
            head_norm: module.function("ares_head_norm")?,
            gather_rows: module.function("ares_gather_rows")?,
            rope_table: module.function("ares_rope_table")?,
            attn_prep: module.function("ares_attn_prep")?,
            gated_norm_quant: module.function("ares_gated_norm_quant")?,
            hidden_quant: module.function("ares_hidden_quant")?,
            gated_norm_f16: module.function("ares_gated_norm_f16")?,
            hidden_f16: module.function("ares_hidden_f16")?,
            place_rows: module.function("ares_place_rows")?,
            partial_to_wire: module.function("ares_partial_to_wire")?,
            merge_wire: module.function("ares_merge_wire")?,
            merge_push: module.function("ares_merge_push")?,
            merge_push2: module.function("ares_merge_push2")?,
            conv_window: module.function("ares_conv_window")?,
            conv_commit: module.function("ares_conv_commit")?,
            stream_step: module.function("ares_stream_step")?,
            delta,
        })
    }

    pub fn device(&self) -> &Device {
        &self.device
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
        let row_bytes = source.row_bytes();
        let args = Args::new()
            .ptr(step)
            .ptr(kept.rows)
            .ptr(kept.tokens)
            .u32(kept.count)
            .ptr(staged)
            .u32(ty.id())
            .u64(row_bytes)
            .u32(n_vocab)
            .u32(n_embd)
            .ptr(out);
        // SAFETY: the argument list matches ares_embed_gather; ranges are the caller's guarantee.
        unsafe { self.embed_gather.launch(stream, [dims.n_rows, 1, 1], [256, 1, 1], 0, args) }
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
        for (what, p) in [("x", x), ("y", y)] {
            check_align(if what == "x" { "head norm input" } else { "head norm output" }, p, 16)?;
        }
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
        // SAFETY: the argument list matches ares_head_norm.
        unsafe { self.head_norm.launch(stream, [rows.div_ceil(8), 1, 1], [256, 1, 1], 0, args) }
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
        // SAFETY: the argument list matches ares_gather_rows.
        unsafe { self.gather_rows.launch(stream, [dims.n_out, 1, 1], [256, 1, 1], 0, args) }
    }

    /// The rotary table of a step: `(cos, sin)` per row and pair, `n_rows *
    /// rope.dim / 2` pairs of f32, computed in f64. Built once per step; every
    /// attention layer reads it.
    ///
    /// # Safety
    ///
    /// `table` must address `n_rows * rope.dim / 2 * 8` bytes.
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
        if dims.n_rows == 0 {
            return Ok(());
        }
        let [s0, s1, s2, s3] = rope.sections;
        // A factor of 0 is no scaling; cosine and sine are then taken as they are.
        let yarn = rope.yarn.unwrap_or(RopeYarn {
            factor: 0.0,
            low: 0,
            high: 0,
            keep: 0.0,
            magnitude: 1.0,
        });
        if rope.yarn.is_some() && !(yarn.factor > 1.0 && (0.0..=1.0).contains(&yarn.keep)) {
            return Err(invalid("rope", format!("{rope:?}")));
        }
        let args = Args::new()
            .ptr(step)
            .ptr(table)
            .u32(rope.dim)
            .f32(rope.freq_base)
            .u32(s0)
            .u32(s1)
            .u32(s2)
            .u32(s3)
            .u32(u32::from(rope.normal))
            .f32(yarn.factor)
            .u32(yarn.low)
            .u32(yarn.high)
            .f32(yarn.keep)
            .f32(yarn.magnitude);
        // SAFETY: the argument list matches ares_rope_table.
        unsafe {
            self.rope_table.launch(
                stream,
                [dims.n_rows, 1, 1],
                [half.next_multiple_of(32), 1, 1],
                0,
                args,
            )
        }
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
        let blocks = u32::try_from(items.div_ceil(8))
            .map_err(|_| invalid("attention prep", "too many heads".into()))?;
        // SAFETY: the argument list matches ares_attn_prep.
        unsafe { self.attn_prep.launch(stream, [blocks, 1, 1], [256, 1, 1], 0, args) }
    }

    /// The causal convolution with SiLU over the rows of the step, from the
    /// committed windows of the sequences' slots (never written here), with the
    /// split into `q_out` (`[rows][key_dim]`) and `kv_out`
    /// (`[rows][kv_dim]`: the keys of every update, then the values) and, when
    /// `l2_eps` is `Some`, the L2 normalisation of every query and key head.
    ///
    /// `qkv` has the raw projections: the rows of one product, `conv_dim` values each
    /// (`apart` is `None`), or those of three, the queries, the keys and the values, one behind
    /// the other with room for `apart` rows each.
    ///
    /// `taps` is `ssm_conv1d.weight` (`[conv_dim][K]` f32), `conv_state` the
    /// windows (`[slot][channel][K-1]`, `conv_slot_stride` f32 values per slot).
    ///
    /// # Safety
    ///
    /// All buffers on the stream's device and big enough for the step; `qkv`
    /// `n_rows * conv_dim` f32 values, or `apart * conv_dim` with `apart` at least `n_rows`,
    /// 16-byte aligned.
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
        // enough that a short one is a single warp-iteration.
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
        // SAFETY: the argument list matches ares_conv_window.
        unsafe {
            self.conv_window.launch(
                stream,
                [tiles.div_ceil(warps), dims.max_seg_rows.div_ceil(chunk_rows), dims.n_segs],
                [warps * 32, 1, 1],
                0,
                args,
            )
        }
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
    /// The direct segments of a prompt run in chunks of [`DELTA_CHUNK_ROWS`] rows where
    /// [`LayerKernels::delta_path`] says so: their whole chunks' rows of `q` and the keys of
    /// `kv` hold the chunks' prepared products afterwards, not what the convolution wrote.
    /// Nothing reads those after the window: a commit replays only segments that were not
    /// direct.
    ///
    /// `tree_scratch` is the branch-state memory of the draft trees (`tree_branch_stride`
    /// values of `format` between two branch slots) and is null for a step with no tree
    /// segment: that step runs the window kernel that has no tree walk, which keeps the
    /// registers of the row walk. A step with a tree segment passes the scratch and runs the
    /// kernel that walks its trees and the chains beside them.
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
        let path = self.delta_path(shape, dims);
        // SAFETY: the caller's guarantees.
        unsafe {
            self.delta_window_on(
                path,
                stream,
                step,
                dims,
                shape,
                format,
                q,
                kv,
                alpha,
                beta_in,
                dt_bias,
                ssm_a,
                state,
                state_slot_stride,
                out,
                tree_scratch,
                tree_branch_stride,
            )
        }
    }

    /// What the compiler made of the two window kernels of the delta rule of `shape` for `format`,
    /// each as registers per thread and static shared bytes per block: first the kernel every step
    /// without a tree segment runs, then the one that also walks draft trees. The first keeps
    /// the registers of the row walk (the blocks an SM holds); the tree walk costs the second
    /// more, which is why a step pays for it only when it has a tree.
    pub fn delta_window_resources(
        &self,
        shape: RecurrentShape,
        format: StateFormat,
    ) -> Result<[(u32, u32); 2]> {
        let (walk, at) = (self.delta.walk(&shape)?, by_format(format));
        Ok([walk.window[at].resources()?, walk.tree[at].resources()?])
    }

    /// How [`LayerKernels::delta_window`] runs the rows of a step of `dims` with the heads of
    /// `shape` on this device: in chunks when the device's class is one the chunks were
    /// measured on ([`chunks_by_default`]), a segment may have [`DELTA_CHUNK_MIN_ROWS`] rows
    /// and the chunked kernels take the shape (one update, heads of 128, at most three value heads
    /// per key head), row by row otherwise. The stripe width is the one whose blocks the device's
    /// multiprocessors finish first by [`chunk_stripe`]; row by row if it holds no block of
    /// any.
    pub fn delta_path(&self, shape: RecurrentShape, dims: StepDims) -> DeltaPath {
        if !self.delta.chunks_by_default
            || !chunks_take(&shape)
            || dims.max_seg_rows < DELTA_CHUNK_MIN_ROWS
        {
            return DeltaPath::Rows;
        }
        let k = &self.delta;
        match chunk_stripe(shape.n_v_heads, k.multiprocessors, k.chunk_resident) {
            Some(stripe) => DeltaPath::Chunks { min_rows: DELTA_CHUNK_MIN_ROWS, stripe },
            None => DeltaPath::Rows,
        }
    }

    /// [`LayerKernels::delta_window`] on the given path: [`DeltaPath::Rows`] is the reference
    /// the chunked path is held against.
    ///
    /// # Safety
    ///
    /// As [`LayerKernels::delta_window`].
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn delta_window_on(
        &self,
        path: DeltaPath,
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
        let walk = self.delta.walk(&shape)?;
        for p in [q, kv, out, state] {
            check_align("delta rule", p, 16)?;
        }
        if dims.n_segs == 0 || dims.max_seg_rows == 0 {
            return Ok(());
        }
        let k = &self.delta;
        let chunk_min = match path {
            DeltaPath::Rows => u32::MAX,
            DeltaPath::Chunks { min_rows, stripe } => {
                let Some(at) = DELTA_CHUNK_STRIPES.iter().position(|&w| w == stripe) else {
                    return Err(invalid(
                        "delta rule",
                        format!("no chunked kernel for stripes of {stripe} columns"),
                    ));
                };
                if !chunks_take(&shape) {
                    return Err(invalid(
                        "delta rule",
                        format!("the chunked kernels do not take {shape:?}"),
                    ));
                }
                let min_rows = min_rows.max(DELTA_CHUNK_ROWS);
                if dims.max_seg_rows >= min_rows {
                    let args = Args::new()
                        .ptr(step)
                        .ptr(q)
                        .ptr(kv)
                        .ptr(alpha)
                        .ptr(beta_in)
                        .ptr(dt_bias)
                        .ptr(ssm_a)
                        .u32(shape.n_k_heads)
                        .u32(shape.n_v_heads)
                        .u32(min_rows);
                    let chunks = dims.max_seg_rows / DELTA_CHUNK_ROWS;
                    // SAFETY: the argument list matches ares_delta_chunk_prepare_d128.
                    unsafe {
                        k.prepare.launch(
                            stream,
                            [chunks, shape.n_k_heads, dims.n_segs],
                            [DELTA_CHUNK_PREPARE_THREADS, 1, 1],
                            0,
                            args,
                        )?;
                    }
                    let function = match format {
                        StateFormat::F32 => &k.chunk_f32[at],
                        StateFormat::F16 => &k.chunk_f16[at],
                    };
                    let args = Args::new()
                        .ptr(step)
                        .ptr(q)
                        .ptr(kv)
                        .ptr(state)
                        .u64(state_slot_stride)
                        .ptr(out)
                        .u32(shape.n_k_heads)
                        .u32(shape.n_v_heads)
                        .u32(min_rows);
                    let blocks = shape.n_v_heads * (DELTA_CHUNK_WIDTH / stripe);
                    // SAFETY: the argument list matches ares_delta_chunk_*_d128_v*.
                    unsafe {
                        function.launch(
                            stream,
                            [blocks, dims.n_segs, 1],
                            [delta_chunk_threads(stripe), 1, 1],
                            delta_chunk_ring_bytes(self.device.info().gfx.is_some()),
                            args,
                        )?;
                    }
                }
                min_rows
            }
        };
        // A step with a tree segment runs the kernel that walks trees (and the chains beside
        // them); every other step runs the kernel without the tree walk.
        let trees = tree_scratch != DevicePtr::NULL;
        let kernels = if trees { &walk.tree } else { &walk.window };
        let function = &kernels[by_format(format)];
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
            .u32(shape.n_v_heads)
            .u32(chunk_min);
        let args = if trees { args.ptr(tree_scratch).u64(tree_branch_stride) } else { args };
        let blocks = shape.value_dim() / walk.rows;
        // SAFETY: the argument list matches ares_delta_window_* or ares_delta_tree_*.
        unsafe { function.launch(stream, [blocks, dims.n_segs, 1], [walk.threads, 1, 1], 0, args) }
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
        let walk = self.delta.walk(&shape)?;
        check_align("delta commit", state, 16)?;
        if dims.n_segs == 0 || dims.max_seg_rows == 0 {
            return Ok(());
        }
        let function = &walk.commit[by_format(format)];
        let args = Args::new()
            .ptr(step)
            .ptr(kv)
            .ptr(alpha)
            .ptr(beta_in)
            .ptr(dt_bias)
            .ptr(ssm_a)
            .ptr(state)
            .u64(state_slot_stride)
            .u32(shape.n_k_heads)
            .u32(shape.n_v_heads);
        let blocks = shape.value_dim() / walk.rows;
        // SAFETY: the argument list matches ares_delta_commit_*.
        unsafe { function.launch(stream, [blocks, dims.n_segs, 1], [walk.threads, 1, 1], 0, args) }
    }

    /// Advances the convolution windows over the accepted rows. `which`
    /// selects the segments: [`CommitSet::Deferred`] those that are not direct
    /// (with `accepted` rows, at the end of the step), [`CommitSet::Direct`] the
    /// direct ones (with all their rows, right after their window, while the
    /// raw inputs `qkv` are still there), [`CommitSet::All`] both.
    ///
    /// # Safety
    ///
    /// `qkv` must still hold the raw projections of the window, laid out as it read them.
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
        // SAFETY: the argument list matches ares_conv_commit.
        unsafe {
            self.conv_commit.launch(
                stream,
                [shape.conv_dim().div_ceil(128), dims.n_segs, 1],
                [128, 1, 1],
                0,
                args,
            )
        }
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
        // A thread for every four values of a row, up to a block's.
        let threads = (n / 4).next_multiple_of(32).min(1024);
        // SAFETY: the argument list matches ares_stream_step.
        unsafe { self.stream_step.launch(stream, [rows, 1, 1], [threads, 1, 1], 0, args) }
    }

    /// The gated norm of the recurrent block followed by the quantization of
    /// its result for the output projection: for every of `items` (row, head)
    /// pairs of `width` values, `rms_norm(o) * weight * gate(z)` or what else `norm` says,
    /// written as
    /// quantized activations (the layout of `Kernels::quantize_activations`, over
    /// `items * width` values; [`ares_quant::act::Layout`]'s bytes, 16-byte
    /// aligned) that every weight kernel takes. `width` is 64, 128 or 256. The norm's weight has
    /// `width` values for each of `weight_heads` heads, which the items take in turn: 1, or the
    /// heads of a row.
    ///
    /// # Safety
    ///
    /// `o` and `z` must address `items * width` f32 values (16-byte aligned),
    /// `weight` `weight_heads * width` values, `act` the bytes above; `f32_out`, when given,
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
        // SAFETY: the argument list matches ares_gated_norm_quant.
        unsafe {
            self.gated_norm_quant.launch(stream, [items.div_ceil(8), 1, 1], [256, 1, 1], 0, args)
        }
    }

    /// The hidden values of a feed-forward part (what `activation` makes of the products `gate` and
    /// `up`) quantized for the down projection, over `n_values` values (a multiple of 32): `act`
    /// gets the layout of `Kernels::quantize_activations`.
    ///
    /// # Safety
    ///
    /// `gate` (where the activation has one) and `up` must address `n_values` f32 values (16-byte
    /// aligned), `act` the bytes [`ares_quant::act::Layout`] gives for them.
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
        // SAFETY: the argument list matches ares_hidden_quant.
        unsafe {
            self.hidden_quant.launch(stream, [threads.div_ceil(256), 1, 1], [256, 1, 1], 0, args)
        }
    }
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

/// float4 chunks a thread of `ares_hidden_f16` keeps in registers
/// (`ARES_HIDDEN_F16_RESIDENT`), and heads a warp of `ares_gated_norm_f16`
/// keeps (`ARES_GATED_NORM_F16_HEADS`).
const HIDDEN_F16_RESIDENT: u32 = 6;
const GATED_NORM_F16_HEADS: u32 = 2;

/// The fused kernels that write f16 activations: what
/// [`LayerKernels::gated_norm_quant`] and [`LayerKernels::hidden_quant`] are
/// for a product that reads 8-bit activations, for one that reads f16 (a
/// matrix in its device layout). They write what a conversion of the same
/// values would (`Kernels::prepare_activations` for `ActivationForm::F16`,
/// `Kernels::activation_bytes` bytes: `kernels/layer_act_f16.cuh`), in the
/// launch that computes them.
impl LayerKernels {
    /// The widest row [`LayerKernels::hidden_f16`] takes: a block of 1024
    /// threads keeps the row in registers.
    pub const HIDDEN_F16_MAX_WIDTH: u32 = 4 * HIDDEN_F16_RESIDENT * 1024;

    /// The most heads of a row [`LayerKernels::gated_norm_f16`] takes: the 32
    /// warps of a block keep the row in registers.
    pub const GATED_NORM_F16_MAX_HEADS: u32 = GATED_NORM_F16_HEADS * 32;

    /// The gated norm of the recurrent block as f16 activations for the
    /// output projection: for each of `n_rows` rows its `n_heads` heads (at
    /// most [`LayerKernels::GATED_NORM_F16_MAX_HEADS`]) of `width` values,
    /// `rms_norm(o) * weight * gate(z)` or what else `norm` says, written as `n_rows` rows of
    /// `n_heads * width` f16 values. `width` is 64, 128 or 256. The norm's weight is one for
    /// all heads (`weight_heads` 1), or has `width` values for each of the `n_heads`.
    ///
    /// # Safety
    ///
    /// `o` and `z` must address `n_rows * n_heads * width` f32 values,
    /// `weight` `weight_heads * width` values and `act` the f16 activations of `n_rows` rows
    /// of `n_heads * width` values, all 16-byte aligned, on the stream's
    /// device; `f32_out`, when given, must address `n_rows * n_heads * width`
    /// f32 values and receives the same values in f32.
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
        if !matches!(width, 64 | 128 | 256) {
            return Err(invalid("gated norm", format!("width {width} (64, 128 or 256)")));
        }
        if n_heads > Self::GATED_NORM_F16_MAX_HEADS {
            return Err(invalid(
                "gated norm",
                format!("{n_heads} heads (at most {})", Self::GATED_NORM_F16_MAX_HEADS),
            ));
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
        // A warp per head, up to the 32 warps of a block; with more heads the
        // warps keep several each.
        let threads = 32 * n_heads.min(32);
        // SAFETY: the argument list matches ares_gated_norm_f16.
        unsafe { self.gated_norm_f16.launch(stream, [n_rows, 1, 1], [threads, 1, 1], 0, args) }
    }

    /// The hidden values of a feed-forward part (what `activation` makes of the products `gate`
    /// and `up`) as f16 activations for the down projection: `n_rows`
    /// rows of `n_in` values (a multiple of 32, at most
    /// [`LayerKernels::HIDDEN_F16_MAX_WIDTH`]).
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
        if n_in == 0 || !n_in.is_multiple_of(32) || n_in > Self::HIDDEN_F16_MAX_WIDTH {
            return Err(invalid(
                "hidden values",
                format!(
                    "rows of {n_in} values (a multiple of 32 up to {})",
                    Self::HIDDEN_F16_MAX_WIDTH
                ),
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
        // A thread per four values, up to the 1024 of a block, before a
        // thread takes more: it waits for each of its loads.
        let threads = (n_in / 4).next_multiple_of(32).min(1024);
        // SAFETY: the argument list matches ares_hidden_f16.
        unsafe { self.hidden_f16.launch(stream, [n_rows, 1, 1], [threads, 1, 1], 0, args) }
    }

    /// Puts `n_rows` rows of `width` f32 values at `src` into rows of
    /// `dst_width` values at `dst`, from column `at` on: the place of a
    /// result that was computed as some columns of a wider one (the logits of
    /// a head that lies on the device in parts).
    ///
    /// # Safety
    ///
    /// `src` must address `n_rows * width` f32 values and `dst`
    /// `n_rows * dst_width`, on the stream's device, not overlapping.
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
        let blocks = (u64::from(n_rows) * u64::from(width)).div_ceil(256);
        if !fits || blocks > u64::from(u32::MAX) {
            return Err(invalid(
                "place rows",
                format!("{n_rows} rows of {width} values at column {at} of {dst_width}"),
            ));
        }
        if blocks == 0 {
            return Ok(());
        }
        let args = Args::new().ptr(src).ptr(dst).u32(n_rows).u32(width).u32(dst_width).u32(at);
        // SAFETY: the argument list matches ares_place_rows.
        unsafe { self.place_rows.launch(stream, [blocks as u32, 1, 1], [256, 1, 1], 0, args) }
    }
}

/// What a merge of a tensor split does with the residual stream after it
/// added the devices' partial results to it (`kernels/layer_merge.cuh`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum MergeNorm {
    /// Nothing.
    None,
    /// The RMS norm with `weight`, as f32 rows at `out`.
    Rows { weight: DevicePtr, out: DevicePtr },
    /// The RMS norm with `weight`, quantized into `act` for the weight
    /// kernels: the layout of `Kernels::quantize_activations` over all rows
    /// (the bytes [`ares_quant::act::Layout`] gives).
    Quantized { weight: DevicePtr, act: DevicePtr },
    /// The RMS norm with `weight`, as f16 activations at `act` for the
    /// products that read those (matrices in their device layout): the layout
    /// of `Kernels::prepare_activations` for `ActivationForm::F16`
    /// (`Kernels::activation_bytes` bytes).
    F16 { weight: DevicePtr, act: DevicePtr },
    /// Both: quantized at `quantized` and as f16 at `f16`, for a half block
    /// whose matrices read one or the other.
    Both { weight: DevicePtr, quantized: DevicePtr, f16: DevicePtr },
    /// Sum the partials, RMS-normalise the sum with `post_weight` and
    /// `post_eps`, add that to the residual, and nothing more.
    PostNone { post_weight: DevicePtr, post_eps: f32 },
    /// Sum the partials, RMS-normalise the sum with `post_weight` and
    /// `post_eps`, add that to the residual, then the RMS norm as [`MergeNorm::Rows`].
    PostRows { post_weight: DevicePtr, post_eps: f32, weight: DevicePtr, out: DevicePtr },
    /// As [`MergeNorm::PostRows`], then [`MergeNorm::Quantized`].
    PostQuantized { post_weight: DevicePtr, post_eps: f32, weight: DevicePtr, act: DevicePtr },
    /// As [`MergeNorm::PostRows`], then [`MergeNorm::F16`].
    PostF16 { post_weight: DevicePtr, post_eps: f32, weight: DevicePtr, act: DevicePtr },
    /// As [`MergeNorm::PostRows`], then [`MergeNorm::Both`].
    PostBoth {
        post_weight: DevicePtr,
        post_eps: f32,
        weight: DevicePtr,
        quantized: DevicePtr,
        f16: DevicePtr,
    },
}

impl MergeNorm {
    /// The kernels' arguments: weight, rows (or f16 activations), quantized
    /// activations, the post-norm weight and epsilon, and the mode with the bit
    /// for the wide wire form.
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
            // The f16 activations travel in the argument of the rows, which
            // these modes do not write.
            Self::F16 { weight, act } => {
                (weight, act, DevicePtr::NULL, DevicePtr::NULL, 0.0, 3 | wide)
            }
            Self::Both { weight, quantized, f16 } => {
                (weight, f16, quantized, DevicePtr::NULL, 0.0, 4 | wide)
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
            Self::PostF16 { post_weight, post_eps, weight, act } => {
                (weight, act, DevicePtr::NULL, post_weight, post_eps, 11 | wide)
            }
            Self::PostBoth { post_weight, post_eps, weight, quantized, f16 } => {
                (weight, f16, quantized, post_weight, post_eps, 12 | wide)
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
/// of a tensor split: the rows and one f32 factor per row.
pub fn partial_wire_bytes(wire: Wire, n_rows: u32, d: u32) -> u64 {
    let values = u64::from(n_rows) * u64::from(d);
    let rows = match wire {
        Wire::F16 => (values * 2).next_multiple_of(4),
        Wire::F32 => values * 4,
    };
    rows + u64::from(n_rows) * 4
}

/// The widest row the merge kernels take.
pub const MERGE_MAX_WIDTH: u32 = 16 * MERGE_RESIDENT * 1024;

/// float4 chunks a thread of the merge kernels keeps in registers
/// (`ARES_MERGE_RESIDENT`).
const MERGE_RESIDENT: u32 = 6;

/// The threads per row of the merge kernels for rows of `d` values.
fn merge_threads(what: &'static str, d: u32) -> Result<u32> {
    if d == 0 || !d.is_multiple_of(32) || d > MERGE_MAX_WIDTH {
        return Err(invalid(
            what,
            format!("rows of {d} values (a multiple of 32 up to {MERGE_MAX_WIDTH})"),
        ));
    }
    Ok((d / 4).div_ceil(MERGE_RESIDENT).next_multiple_of(32).max(256))
}

/// The merges of a tensor split.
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
        let threads = merge_threads("partial to wire", d)?;
        check_align("partial to wire", p, 16)?;
        check_align("partial to wire", wire, 16)?;
        if n_rows == 0 {
            return Ok(());
        }
        let args =
            Args::new().ptr(p).ptr(wire).u32(n_rows).u32(d).u32(u32::from(form == Wire::F32));
        // SAFETY: the argument list matches ares_partial_to_wire.
        unsafe { self.partial_to_wire.launch(stream, [n_rows, 1, 1], [threads, 1, 1], 0, args) }
    }

    /// `x += ` the sum of all devices' partials of `n_rows` rows of `d`
    /// values, then what `norm` says. The partials are in wire form `form`: this
    /// device's at `own`, the `n_peers` others' in device order at `peers`,
    /// `peer_stride` bytes apart; `own_rank` is this device's place in that
    /// order. Every device that merges the same partials gets the same bits.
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
        let threads = merge_threads("merge", d)?;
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
            .u32(n_peers)
            .u32(own_rank)
            .u32(n_rows)
            .u32(d)
            .ptr(weight)
            .ptr(xn)
            .ptr(act)
            .f32(eps)
            .u32(mode)
            .ptr(post_weight)
            .f32(post_eps);
        // SAFETY: the argument list matches ares_merge_wire.
        unsafe { self.merge_wire.launch(stream, [n_rows, 1, 1], [threads, 1, 1], 0, args) }
    }

    /// `x += ` the sum of every device's `p` in device order, each rounded as
    /// the wire form `form` rounds, then what `norm` says: the merge of
    /// devices with peer access between every two, in one kernel per device,
    /// for up to [`PUSH_MAX_ROWS`] rows. `slot` is this device's
    /// [`Mesh::push`](crate::Mesh::push) of the sum, which says its place.
    ///
    /// # Safety
    ///
    /// `p` and `x` must address `n_rows * d` f32 values and the buffers of
    /// `norm` what it says, all 16-byte aligned, on the stream's device. Every
    /// other device must enqueue the same merge with its push of the same
    /// number.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn merge_push(
        &self,
        stream: &Stream,
        form: Wire,
        p: DevicePtr,
        x: DevicePtr,
        slot: PushSlot,
        n_rows: u32,
        d: u32,
        norm: MergeNorm,
        eps: f32,
    ) -> Result<()> {
        let threads = merge_threads("merge push", d)?;
        if n_rows > PUSH_MAX_ROWS
            || n_rows > slot.n_flags
            || threads < slot.n_flags
            || partial_wire_bytes(form, n_rows, d) > slot.bytes
        {
            return Err(invalid(
                "merge push",
                format!(
                    "{n_rows} rows of {d} values; a push takes {PUSH_MAX_ROWS} rows and {} bytes",
                    slot.bytes
                ),
            ));
        }
        let (weight, xn, act, post_weight, post_eps, mode) = norm.args(form);
        for ptr in [p, x, weight, xn, act, post_weight] {
            check_align("merge push", ptr, 16)?;
        }
        if n_rows == 0 {
            return Ok(());
        }
        let args = Args::new()
            .ptr(p)
            .ptr(x)
            .ptr(slot.peers)
            .ptr(slot.own_recv)
            .ptr(slot.own_flags)
            .u64(slot.bytes)
            .u32(slot.n_flags)
            .u32(slot.n_peers)
            .u32(slot.rank)
            .u32(slot.token)
            .u32(n_rows)
            .u32(d)
            .ptr(weight)
            .ptr(xn)
            .ptr(act)
            .f32(eps)
            .u32(mode)
            .ptr(post_weight)
            .f32(post_eps);
        // Two devices take the kernel whose loops over the devices are unrolled.
        let function = if slot.n_peers == 1 { &self.merge_push2 } else { &self.merge_push };
        // SAFETY: the argument list matches ares_merge_push and
        // ares_merge_push2; the slot's pointers are the mesh's buffers on this
        // device and the others.
        unsafe { function.launch(stream, [n_rows, 1, 1], [threads, 1, 1], 0, args) }
    }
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

#[cfg(test)]
mod tests {
    use super::*;

    /// The stripe width of the chunked delta rule follows the device: where every block of
    /// the narrower widths cannot find a place at once, the wide stripes (fewer blocks) win;
    /// a device with many multiprocessors for the heads takes narrower ones, which spread the
    /// work over more of them.
    #[test]
    fn the_chunked_delta_rule_takes_the_stripe_the_device_finishes_first() {
        // Blocks a multiprocessor holds of the widths 16, 32 and 64 (the kernels' bounds).
        let resident = [5, 4, 2];
        // The RTX 4070 (46) and 3060 (28) with the heads of the 27B (48) and the 35B-A3B (32):
        // the widths that measured fastest there.
        for sms in [46, 28] {
            for heads in [48, 32] {
                assert_eq!(
                    chunk_stripe(heads, sms, resident),
                    Some(32),
                    "{sms} SMs, {heads} heads"
                );
            }
        }
        // A device of 170 multiprocessors: 32 heads in stripes of 32 fill it once; 16 heads
        // take stripes of 16.
        assert_eq!(chunk_stripe(32, 170, resident), Some(32));
        assert_eq!(chunk_stripe(16, 170, resident), Some(16));
        // A width the device holds no block of is never taken; with none, no chunks.
        assert_eq!(chunk_stripe(48, 46, [5, 4, 0]), Some(32));
        assert_eq!(chunk_stripe(48, 46, [0; 3]), None);
        assert_eq!(chunk_stripe(48, 0, resident), None);
    }

    /// The arithmetic of the chunked delta rule (`layer_delta_chunk.cuh`'s header, Infernix's
    /// formulation) in f64, one value head, against the row walk of `layer_delta.cuh`'s header.
    mod chunk_formulation {
        use super::DELTA_CHUNK_ROWS;

        const D: usize = 128;
        const C: usize = DELTA_CHUNK_ROWS as usize;

        /// The rows of a segment: q and k of length 1, v, the log of the decay, beta.
        struct Rows {
            q: Vec<[f64; D]>,
            k: Vec<[f64; D]>,
            v: Vec<[f64; D]>,
            g: Vec<f64>,
            beta: Vec<f64>,
        }

        /// The state as `[key][value]`.
        type State = Vec<[f64; D]>;

        fn generator(seed: u64) -> impl FnMut() -> f64 {
            let mut x = seed;
            move || {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                (x >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0
            }
        }

        fn rows(n: usize, g: impl Fn(&mut dyn FnMut() -> f64) -> f64, seed: u64) -> Rows {
            let mut next = generator(seed);
            let unit = |next: &mut dyn FnMut() -> f64| {
                let mut x = [0.0; D];
                x.iter_mut().for_each(|v| *v = next());
                let norm = x.iter().map(|v| v * v).sum::<f64>().sqrt();
                x.map(|v| v / norm)
            };
            let mut r = Rows { q: vec![], k: vec![], v: vec![], g: vec![], beta: vec![] };
            for _ in 0..n {
                r.q.push(unit(&mut next));
                r.k.push(unit(&mut next));
                let mut v = [0.0; D];
                v.iter_mut().for_each(|x| *x = next());
                r.v.push(v);
                r.g.push(g(&mut next));
                r.beta.push(1.0 / (1.0 + (-2.0 * next()).exp()));
            }
            r
        }

        fn dot(a: &[f64; D], b: &[f64; D]) -> f64 {
            a.iter().zip(b).map(|(x, y)| x * y).sum()
        }

        /// The row walk over rows `range`: the outputs, and the state advanced in place.
        fn walk(r: &Rows, range: std::ops::Range<usize>, s: &mut State) -> Vec<[f64; D]> {
            let scale = 1.0 / (D as f64).sqrt();
            let mut out = vec![];
            for t in range {
                let decay = r.g[t].exp();
                let mut d = [0.0; D];
                for (m, dm) in d.iter_mut().enumerate() {
                    let sk: f64 = (0..D).map(|i| s[i][m] * r.k[t][i]).sum();
                    *dm = r.beta[t] * (r.v[t][m] - decay * sk);
                }
                for (i, row) in s.iter_mut().enumerate() {
                    for m in 0..D {
                        row[m] = decay * row[m] + r.k[t][i] * d[m];
                    }
                }
                let mut o = [0.0; D];
                for (m, om) in o.iter_mut().enumerate() {
                    *om = (0..D).map(|i| s[i][m] * r.q[t][i]).sum::<f64>() * scale;
                }
                out.push(o);
            }
            out
        }

        /// A segment's whole chunks as the preparation and the recurrence compute them, then
        /// the rows past the last whole chunk by the walk.
        fn chunked(r: &Rows, s: &mut State) -> Vec<[f64; D]> {
            let scale = 1.0 / (D as f64).sqrt();
            let n = r.g.len();
            let mut out = vec![];
            for c0 in (0..n / C * C).step_by(C) {
                // The preparation: the sums of the logs, L, the solve and mqk (j <= i only:
                // exp(G_i - G_j) above the diagonal can overflow), the decays of the rows.
                let mut sums = [0.0; C];
                let mut sum = 0.0;
                for i in 0..C {
                    sum += r.g[c0 + i];
                    sums[i] = sum;
                }
                let mut lower = [[0.0; C]; C];
                let mut mqk = [[0.0; C]; C];
                for i in 0..C {
                    for j in 0..=i {
                        let decay = (sums[i] - sums[j]).exp();
                        if j < i {
                            lower[i][j] = r.beta[c0 + i] * decay * dot(&r.k[c0 + i], &r.k[c0 + j]);
                        }
                        mqk[i][j] = decay * dot(&r.q[c0 + i], &r.k[c0 + j]);
                    }
                }
                // (I + L)^-1 by forward substitution, a column at a time, times diag(beta).
                let mut solve = [[0.0; C]; C];
                for col in 0..C {
                    let mut x = [0.0; C];
                    for i in 0..C {
                        let v = if i == col { 1.0 } else { 0.0 };
                        x[i] = v - (0..i).map(|j| lower[i][j] * x[j]).sum::<f64>();
                    }
                    for i in 0..C {
                        solve[i][col] = x[i] * r.beta[c0 + col];
                    }
                }
                let prefix = sums.map(f64::exp);
                let suffix = sums.map(|g| (sums[C - 1] - g).exp());
                // The recurrence: R = V - diag(exp(G)) K S0, Delta = solve R,
                // O = diag(exp(G)) Q S0 + mqk Delta, S1 = exp(G_15) S0 + K^T diag(suffix) Delta.
                let mut residual = [[0.0; D]; C];
                let mut qs = [[0.0; D]; C];
                for i in 0..C {
                    for m in 0..D {
                        let ks: f64 = (0..D).map(|a| r.k[c0 + i][a] * s[a][m]).sum();
                        residual[i][m] = r.v[c0 + i][m] - prefix[i] * ks;
                        qs[i][m] =
                            prefix[i] * (0..D).map(|a| r.q[c0 + i][a] * s[a][m]).sum::<f64>();
                    }
                }
                let mut delta = [[0.0; D]; C];
                for i in 0..C {
                    for m in 0..D {
                        delta[i][m] = (0..C).map(|j| solve[i][j] * residual[j][m]).sum();
                    }
                }
                for i in 0..C {
                    let mut o = [0.0; D];
                    for m in 0..D {
                        let local: f64 = (0..=i).map(|j| mqk[i][j] * delta[j][m]).sum();
                        o[m] = (qs[i][m] + local) * scale;
                    }
                    out.push(o);
                }
                for (a, row) in s.iter_mut().enumerate() {
                    for m in 0..D {
                        let add: f64 =
                            (0..C).map(|i| r.k[c0 + i][a] * suffix[i] * delta[i][m]).sum();
                        row[m] = prefix[C - 1] * row[m] + add;
                    }
                }
            }
            out.extend(walk(r, n / C * C..n, s));
            out
        }

        fn rel(got: &[[f64; D]], want: &[[f64; D]]) -> f64 {
            let big = want.iter().flatten().fold(0.0f64, |m, v| m.max(v.abs()));
            let diff = got.iter().flatten().zip(want.iter().flatten()).map(|(g, w)| (g - w).abs());
            diff.fold(0.0f64, f64::max) / big
        }

        /// Over whole chunks and a tail, with a short and a long memory, and with decays whose
        /// sums over a chunk lie far below f64's exponent range: the chunks give the walk's
        /// outputs and state to f64's rounding.
        #[test]
        fn the_chunks_compute_the_row_walk() {
            let start = |seed| {
                let mut next = generator(seed);
                (0..D).map(|_| std::array::from_fn(|_| 0.3 * next())).collect::<State>()
            };
            let short = |next: &mut dyn FnMut() -> f64| -(1.0 + next()) * 0.7;
            let long = |next: &mut dyn FnMut() -> f64| -(1.0 + next()) * 1e-3;
            let steep = |next: &mut dyn FnMut() -> f64| -60.0 - 10.0 * next();
            for (name, g) in [
                ("short", &short as &dyn Fn(&mut dyn FnMut() -> f64) -> f64),
                ("long", &long),
                ("steep", &steep),
            ] {
                for n in [C, 3 * C, 5 * C + 7] {
                    let r = rows(n, g, 0x251 + n as u64);
                    let (mut s_walk, mut s_chunks) = (start(7), start(7));
                    let o_walk = walk(&r, 0..n, &mut s_walk);
                    let o_chunks = chunked(&r, &mut s_chunks);
                    let (e_out, e_state) = (rel(&o_chunks, &o_walk), rel(&s_chunks, &s_walk));
                    assert!(o_chunks.iter().flatten().all(|v| v.is_finite()), "{name} {n}");
                    assert!(e_out < 1e-12 && e_state < 1e-12, "{name} {n}: {e_out:e} {e_state:e}");
                }
            }
        }
    }

    /// Prompts take chunks by default only on the classes they were measured on; every other
    /// class keeps the row walk.
    #[test]
    fn the_chunked_delta_rule_is_on_by_default_only_where_it_was_measured() {
        assert!(chunks_by_default((8, 6)));
        assert!(chunks_by_default((8, 9)));
        for class in [(7, 5), (8, 0), (8, 7), (9, 0), (10, 0), (12, 0), (12, 1)] {
            assert!(!chunks_by_default(class), "{class:?}");
        }
    }

    /// The tokens of a step lie where the record's header says, whatever the segments in
    /// front of them take.
    #[test]
    fn the_tokens_lie_at_the_offset_the_record_names() {
        for n_segments in [1u32, 2, 5] {
            let segments: Vec<Segment> = (0..n_segments)
                .map(|i| Segment { row0: i, n_rows: 1, slot: i, pos0: 7, direct: true })
                .collect();
            let tokens: Vec<u32> = (0..n_segments).map(|i| 1000 + i).collect();
            let record = StepRecord::new(&segments, &tokens, None, &[0]).unwrap();
            let at = record.tokens_offset() as usize;
            let read: Vec<u32> = record.as_bytes()[at..at + 4 * tokens.len()]
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| u32::from_le_bytes(*b))
                .collect();
            assert_eq!(read, tokens);
        }
    }
}
