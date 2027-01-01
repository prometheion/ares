//! The plain data of a step: what the layer kernels and the conductor read and write.

use crate::memory::DevicePtr;
use crate::{GgmlType, Invalid};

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
/// layout `kernels/layer_step.cuh` and `shaders/layer_common.glsl` read. Upload
/// [`StepRecord::as_bytes`] to a device buffer (16-byte aligned) and pass its
/// address to the kernels.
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
    ) -> Result<Self, Invalid> {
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
    ) -> Result<Self, Invalid> {
        let n_rows = tokens.len();
        let bad = |detail: String| Invalid::new("step record", detail);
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
    pub fn mark_replay(&mut self, segment: usize) -> Result<(), Invalid> {
        let at = HEADER_BYTES + segment * SEG_BYTES + 20;
        if segment >= self.dims.n_segs as usize {
            return Err(Invalid::new(
                "step record",
                format!("segment {segment} of {}", self.dims.n_segs),
            ));
        }
        let flags = u32::from_le_bytes(self.bytes[at..at + 4].try_into().unwrap());
        if flags & FLAG_DIRECT == 0 {
            return Err(Invalid::new(
                "step record",
                format!("segment {segment} is a replay and not direct"),
            ));
        }
        self.bytes[at..at + 4].copy_from_slice(&(flags | FLAG_REPLAY).to_le_bytes());
        Ok(())
    }

    /// Sets the number of accepted rows of segment `segment` (at most its rows).
    /// In the engine the verifier writes this field on the device after the
    /// window; the host can also rewrite the record and upload again.
    pub fn set_accepted(&mut self, segment: usize, accepted: u32) -> Result<(), Invalid> {
        let at = HEADER_BYTES + segment * SEG_BYTES;
        if segment >= self.dims.n_segs as usize {
            return Err(Invalid::new(
                "step record",
                format!("segment {segment} of {}", self.dims.n_segs),
            ));
        }
        let n_rows = u32::from_le_bytes(self.bytes[at + 4..at + 8].try_into().unwrap());
        if accepted > n_rows {
            return Err(Invalid::new(
                "step record",
                format!("{accepted} accepted rows of {n_rows}"),
            ));
        }
        self.bytes[at + 12..at + 16].copy_from_slice(&accepted.to_le_bytes());
        Ok(())
    }

    /// Marks segment `segment` as one draft tree: its rows run with their
    /// branch states saved in the tree scratch and their cells are temporary.
    pub fn mark_tree(&mut self, segment: usize) -> Result<(), Invalid> {
        let at = HEADER_BYTES + segment * SEG_BYTES + 20;
        if segment >= self.dims.n_segs as usize {
            return Err(Invalid::new(
                "step record",
                format!("segment {segment} of {}", self.dims.n_segs),
            ));
        }
        if u32::from_le_bytes(self.bytes[12..16].try_into().unwrap()) == 0 {
            return Err(Invalid::new(
                "step record",
                "a tree segment in a record without a tree table",
            ));
        }
        let flags = u32::from_le_bytes(self.bytes[at..at + 4].try_into().unwrap()) | FLAG_TREE;
        self.bytes[at..at + 4].copy_from_slice(&flags.to_le_bytes());
        Ok(())
    }

    /// Appends the accepted path rows of a tree commit segment to the record
    /// bytes and names them in the segment's first reserved word (a byte
    /// offset from the start of the record).
    pub fn set_commit_path(&mut self, segment: usize, path: &[u32]) -> Result<(), Invalid> {
        if segment >= self.dims.n_segs as usize {
            return Err(Invalid::new(
                "step record",
                format!("segment {segment} of {}", self.dims.n_segs),
            ));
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
    pub fn set_position(&mut self, segment: usize, position: i32) -> Result<(), Invalid> {
        let at = HEADER_BYTES + segment * SEG_BYTES + 16;
        if segment >= self.dims.n_segs as usize {
            return Err(Invalid::new(
                "step record",
                format!("segment {segment} of {}", self.dims.n_segs),
            ));
        }
        self.bytes[at..at + 4].copy_from_slice(&position.to_le_bytes());
        Ok(())
    }

    /// Marks segment `segment` as one of a commit record.
    pub fn mark_commit(&mut self, segment: usize) -> Result<(), Invalid> {
        let at = HEADER_BYTES + segment * SEG_BYTES + 20;
        if segment >= self.dims.n_segs as usize {
            return Err(Invalid::new(
                "step record",
                format!("segment {segment} of {}", self.dims.n_segs),
            ));
        }
        let flags = u32::from_le_bytes(self.bytes[at..at + 4].try_into().unwrap()) | FLAG_COMMIT;
        self.bytes[at..at + 4].copy_from_slice(&flags.to_le_bytes());
        Ok(())
    }

    /// The segment `segment` as the record carries it.
    pub fn segment(&self, segment: usize) -> Result<Segment, Invalid> {
        if segment >= self.dims.n_segs as usize {
            return Err(Invalid::new(
                "step record",
                format!("segment {segment} of {}", self.dims.n_segs),
            ));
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

/// A read of a residual whose streams are mixed by constants.
#[derive(Clone, Copy, Debug)]
pub struct StreamRead {
    /// What the sum takes of each stream (`hc` f32).
    pub read: DevicePtr,
    /// The weights of the RMS norm behind the sum (`n` f32).
    pub norm: DevicePtr,
    /// Where the rows go, as activations.
    pub act: DevicePtr,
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
