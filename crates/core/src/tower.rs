//! The plain data of the image towers' kernels.

/// The shape of the tower's attention over one image: `n_head` heads of
/// `head_dim` values for each of `n_patches` patches.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HeadShape {
    pub n_head: u32,
    pub head_dim: u32,
    pub n_patches: u32,
}

impl HeadShape {
    /// The f16 values of one head's row of query, key or value: the head's
    /// values, then zeros up to a multiple of 16 (the tensor cores' step).
    pub fn pitch(&self) -> u32 {
        self.head_dim.next_multiple_of(16)
    }

    /// The bytes of query, key and value of every head and patch in the form
    /// `TowerKernels::rotate_heads` writes and `TowerKernels::attention`
    /// reads: `[part][head][patch][pitch]` f16 values, the parts query, key and
    /// value.
    pub fn bytes(&self) -> u64 {
        3 * u64::from(self.n_head) * u64::from(self.n_patches) * u64::from(self.pitch()) * 2
    }

    /// The values of a row of the tower: all heads of a patch.
    pub fn width(&self) -> u32 {
        self.n_head * self.head_dim
    }
}

/// The grid of patches of one image and the learned position table: what
/// `TowerKernels::positions` resizes the table to.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PositionGrid {
    /// Values of a patch row.
    pub n: u32,
    /// The table's side, in patches: `side * side` rows of `n` values.
    pub side: u32,
    /// Patches per line and lines of the image; both even.
    pub pw: u32,
    pub ph: u32,
    /// The source cells per output cell along a line and a column: the host's
    /// `(pw - 1) / (side - 1)` and `(ph - 1) / (side - 1)` in f32, as the
    /// reference forms them. Not used when the grid is the table's size.
    pub sfx: f32,
    pub sfy: f32,
}
