//! The plain data of the attention kernels: formats, rows, items and plan layout.

/// Cells per table entry: one tile.
pub const ENTRY_CELLS: u32 = 128;

/// The bit of a converted entry that puts it in the far pool: bits 0 to 29 are the slot there.
pub const FAR_ENTRY: u32 = 1 << 30;

/// Bits of the status word of the writing kernels.
pub const ATTN_STATUS_NONFINITE: u32 = 1;
/// The rotation of a group overflowed f32.
pub const ATTN_STATUS_OVERFLOW: u32 = 2;
/// A row was written directly into an entry of a format with a mean.
pub const ATTN_STATUS_DIRECT_MEAN: u32 = 4;

/// The flags of an [`AttnItem`].
pub const ITEM_CONVERTED: u32 = 1;
pub const ITEM_CAUSAL: u32 = 2;
pub const ITEM_FINAL: u32 = 4;
/// The item runs on the tensor-core kernels whatever its vectors and formats.
pub const ITEM_TENSOR: u32 = 8;
/// The item's rows see only their newest `window` cells up to their position (a sliding window).
pub const ITEM_SLIDING: u32 = 16;
/// The rows of the item read their cells in a tile with others (set on the device).
pub const ITEM_SKIP: u32 = 32;

/// A storage format of K or V rows: the ladder of `ares_quant::KvFormat`, in the
/// same order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CacheFormat {
    F16,
    Q8,
    Q7,
    Q6,
    Q5,
    Q4,
}

impl CacheFormat {
    pub const ALL: [CacheFormat; 6] = [
        CacheFormat::F16,
        CacheFormat::Q8,
        CacheFormat::Q7,
        CacheFormat::Q6,
        CacheFormat::Q5,
        CacheFormat::Q4,
    ];

    /// The number the kernels use (the index in [`CacheFormat::ALL`]).
    pub const fn id(self) -> u32 {
        self as u32
    }

    /// Code width of a `qB` format, 0 for f16.
    pub const fn bits(self) -> u32 {
        match self {
            CacheFormat::F16 => 0,
            other => 9 - other as u32,
        }
    }

    /// Bytes of a group of 32 values.
    pub const fn group_bytes(self) -> u32 {
        match self {
            CacheFormat::F16 => 64,
            other => 2 + 4 * other.bits(),
        }
    }

    /// Whether rows are stored per tile relative to a mean (q7 to q4).
    pub const fn has_mean(self) -> bool {
        self as u32 >= 2
    }

    /// Whether stored values are rotated (every `qB` format).
    pub const fn is_rotated(self) -> bool {
        self as u32 >= 1
    }

    /// Bytes of a row of `head_dim` values.
    pub const fn row_bytes(self, head_dim: u32) -> u32 {
        head_dim / 32 * self.group_bytes()
    }

    /// Bytes of the mean of a tile (`head_dim` f16), 0 without one.
    pub const fn mean_bytes(self, head_dim: u32) -> u32 {
        if self.has_mean() { 2 * head_dim } else { 0 }
    }
}

/// One row of a step as the kernels see it (16 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AttnRow {
    /// Index of the first entry of the row's sequence in the table array.
    pub table: u32,
    /// Position of the cell the row writes; a causal row sees cells `0..=pos`.
    pub pos: u32,
    /// First state slot of the row (see the attention kernels).
    pub slot_base: u32,
    /// Number of pieces the row has.
    pub n_slots: u32,
}

impl AttnRow {
    /// The rows as the bytes to upload.
    pub fn to_bytes(rows: &[AttnRow]) -> Vec<u8> {
        rows.iter()
            .flat_map(|r| [r.table, r.pos, r.slot_base, r.n_slots])
            .flat_map(u32::to_le_bytes)
            .collect()
    }
}

/// One block of work, as the kernels read it (48 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AttnItem {
    /// Index of the first entry of the sequence's table in the table array.
    pub table: u32,
    /// Index in the row-id list of the item's first row.
    pub row0: u32,
    pub n_rows: u32,
    /// The KV head among those in the pools.
    pub kv_head: u32,
    /// Index in the range array of the item's `(start, end, cells before)` triples.
    pub ranges_off: u32,
    pub n_ranges: u32,
    /// Cells in all of the ranges.
    pub total: u32,
    pub flags: u32,
    /// Which piece of its rows the item is.
    pub slot: u32,
    /// One more than the tile whose entry the item takes from `swap_entry`
    /// instead of the table; 0 for none.
    pub swap_tile: u32,
    pub swap_entry: u32,
    /// For an item with `ITEM_SLIDING`: the newest cells each row reads.
    pub window: u32,
}

impl AttnItem {
    /// Whether the item may run on the direct kernel, as far as the item
    /// says: it reads converted entries and is not bound to the tensor cores.
    pub fn direct(&self) -> bool {
        self.flags & ITEM_CONVERTED != 0 && self.flags & ITEM_TENSOR == 0
    }

    pub fn to_bytes(items: &[AttnItem]) -> Vec<u8> {
        items
            .iter()
            .flat_map(|i| {
                [
                    i.table,
                    i.row0,
                    i.n_rows,
                    i.kv_head,
                    i.ranges_off,
                    i.n_ranges,
                    i.total,
                    i.flags,
                    i.slot,
                    i.swap_tile,
                    i.swap_entry,
                    i.window,
                ]
            })
            .flat_map(u32::to_le_bytes)
            .collect()
    }
}

/// Where the four arrays of a plan lie in one block of bytes: offsets from its start,
/// each a multiple of 16, and the length of the block. Ranges that a kernel writes come last,
/// behind everything the host writes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PlanLayout {
    /// Offset of the items (48 bytes each).
    pub items: u64,
    /// Offset of the ranges of cells (three `u32` each: start, end, cells before).
    pub ranges: u64,
    /// Offset of the rows (16 bytes each).
    pub rows: u64,
    /// Offset of the row lists of the items (`u32` each).
    pub row_ids: u64,
    /// Length of the part the host writes, from the start of the block: all of it, or what lies
    /// in front of the ranges a kernel writes. A step sends no more than this.
    pub written: u64,
    /// Length of the block.
    pub bytes: u64,
}

/// The formats and head counts one set of pools is laid out for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CacheGeometry {
    pub k: CacheFormat,
    pub v: CacheFormat,
    /// Values per head: 128 or 256 (a multiple of 32).
    pub head_dim: u32,
    /// KV heads held in the pools of this device.
    pub kv_heads: u32,
    /// KV heads of the model (the stride of the K and V rows a step writes).
    pub kv_total: u32,
    /// The first KV head of the model that this device holds.
    pub first_kv_head: u32,
    /// Query heads per KV head.
    pub q_per_kv: u32,
}

impl CacheGeometry {
    /// Bytes of an exact slot: `kv_heads * (K + V rows of 128 cells as f16)`.
    pub const fn exact_entry_bytes(&self) -> u64 {
        self.kv_heads as u64 * ENTRY_CELLS as u64 * 4 * self.head_dim as u64
    }

    /// Bytes of one head in a converted slot.
    pub const fn converted_head_bytes(&self) -> u64 {
        self.k.mean_bytes(self.head_dim) as u64
            + self.v.mean_bytes(self.head_dim) as u64
            + ENTRY_CELLS as u64
                * (self.k.row_bytes(self.head_dim) + self.v.row_bytes(self.head_dim)) as u64
    }

    /// Bytes of a converted slot.
    pub const fn converted_entry_bytes(&self) -> u64 {
        self.kv_heads as u64 * self.converted_head_bytes()
    }

    /// Bytes of a state slot, a row's partial result: per query head of the pools the weighted V
    /// and the log of the sum, in f32.
    pub const fn state_slot_bytes(&self) -> u64 {
        (self.kv_heads * self.q_per_kv) as u64 * (self.head_dim as u64 + 1) * 4
    }

    /// The 64-bit configuration word the kernels take.
    pub fn config(&self) -> u64 {
        u64::from(self.k.id())
            | u64::from(self.v.id()) << 4
            | u64::from(self.kv_heads) << 8
            | u64::from(self.kv_total) << 16
            | u64::from(self.first_kv_head) << 24
            | u64::from(self.q_per_kv) << 32
            | u64::from(self.head_dim) << 40
    }
}
