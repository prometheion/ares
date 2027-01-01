//! The plain data of the DFlash drafter's kernels.

use crate::memory::DevicePtr;

/// The head size the attention takes.
pub const DFLASH_HEAD_DIM: u32 = 128;
/// The longest block the attention takes.
pub const DFLASH_MAX_BLOCK: u32 = 16;
/// The most candidates per position and the largest rank of the selector.
pub const DFLASH_MAX_TOP_K: u32 = 16;
pub const DFLASH_MAX_RANK: u32 = 256;

/// One sequence of a pass, as `DflashKernels::attend` reads it: its slot,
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

/// One sequence for `DflashKernels::select`: its newest token, the row of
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

/// One node of the best-first draft tree of a pass : the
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

/// The selector's tables and sizes, for `DflashKernels::select`.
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
