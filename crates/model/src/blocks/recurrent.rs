//! The **recurrent block**: the layers of the gated delta rule on a device,
//! with the state of every sequence slot (a convolution window and the
//! delta-rule matrices of each layer) and the inputs a draft window keeps.
//!
//! What a step's rows do to the state:
//!
//! - **Direct rows** (a slice of a prompt, a generated token without drafts)
//!   advance the state in their own launches.
//! - **Window rows** (a sequence's newest token and its drafts) leave the state
//!   as it is: the window reads it and keeps its inputs, the products the model
//!   wrote for its rows, until the commit ([`Recurrent::inputs`]).
//! - **The commit** of a window replays its accepted rows from the kept
//!   inputs into the state ([`Recurrent::commit`]), before the next step.
//!
//! The block declares its extents in a slot ([`Layout`]); the slot arena that
//! holds them, beside the state of other blocks, is [`super::slots::Arena`]. The products
//! that write the inputs, the norm and gate of the output and the product
//! after it are the model's launch plan.

use ares_core::Ledger;
use ares_gpu::{
    CommitLayer, CommitSet, Cuda, DevicePtr, Gpu, GpuDevice, RecurrentShape, StateFormat, StepDims,
};
use ares_gpu::{DeviceBuffer as _, LayerKernels as _};
use ares_runtime::ModelError;

use super::invalid;
use super::slots::SlotLayout;

/// Where a recurrent layer keeps the state of a sequence in a slot of the
/// state arena, and where a draft window keeps the layer's inputs.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Layer {
    pub shape: RecurrentShape,
    /// Offsets in a slot: the convolution window and the delta-rule matrices.
    pub conv: u64,
    pub delta: u64,
    /// Offsets in the kept inputs: qkv, kv, alpha, beta.
    pub kept: [u64; 4],
}

/// Places the state of a layer of `shape` in `slot`: the convolution
/// windows, then the delta-rule matrices. Returns where each starts.
pub(crate) fn place(
    shape: &RecurrentShape,
    format: StateFormat,
    slot: &mut SlotLayout,
) -> (u64, u64) {
    let conv = slot.take(shape.conv_state_len() * 4);
    let delta = slot.take(shape.delta_state_len() * format.bytes());
    (conv, delta)
}

/// Lays out the recurrent layers of a device: their extents in a slot, which
/// they share with other state of the model, and their kept inputs.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Layout {
    format: StateFormat,
    /// The most rows of a draft window.
    window: u64,
    kept: u64,
    /// The layers placed so far.
    layers: u32,
    /// The largest delta-rule state of one layer and slot, in bytes.
    max_delta: u64,
}

impl Layout {
    /// No layers yet, for windows of up to `window_rows` rows (0: no windows).
    pub(crate) fn new(format: StateFormat, window_rows: u32) -> Self {
        Self { format, window: u64::from(window_rows), kept: 0, layers: 0, max_delta: 0 }
    }

    /// Places a layer of `shape` in `slot`, behind the extents declared there
    /// before, and its kept inputs behind those of the layers before.
    pub(crate) fn layer(&mut self, shape: RecurrentShape, slot: &mut SlotLayout) -> Layer {
        let (conv, delta) = place(&shape, self.format, slot);
        self.layers += 1;
        self.max_delta = self.max_delta.max(shape.delta_state_len() * self.format.bytes());
        let mut kept = [0u64; 4];
        let sizes = [
            u64::from(shape.conv_dim()),
            u64::from(shape.key_dim() + shape.value_dim()),
            u64::from(shape.n_v_heads),
            u64::from(shape.n_v_heads),
        ];
        for (at, size) in kept.iter_mut().zip(sizes) {
            *at = self.kept;
            self.kept = (self.kept + self.window * size * 4).next_multiple_of(64);
        }
        Layer { shape, conv, delta, kept }
    }

    /// Bytes of the kept inputs of the layers placed so far.
    pub(crate) fn kept_bytes(&self) -> u64 {
        self.kept
    }

    /// Branch state slots all the trees of a step can need: every row of the
    /// step's windows belongs to at most one tree, and a forest of `rows`
    /// rows has at most `(rows - 1) / 2` branching nodes.
    fn branch_slots(&self) -> u32 {
        if self.window <= 1 {
            0
        } else {
            ((self.window - 1) / 2).min(u64::from(ares_runtime::MAX_TREE_BRANCH_SLOTS)) as u32
        }
    }

    /// Bytes of the branch state slots ([`Layout::branch_slots`]).
    pub(crate) fn tree_bytes(&self) -> u64 {
        self.max_delta * u64::from(self.branch_slots())
    }
}

/// How the commit of layers of these `shapes` goes into the table: the layers of one shape
/// follow each other (the first shape first, in the order the layers have), and the groups say
/// where each shape's layers are. The order lists the index of the layer of each table entry.
fn commit_groups(shapes: &[RecurrentShape]) -> (Vec<usize>, Vec<CommitGroup>) {
    let mut kinds: Vec<RecurrentShape> = Vec::new();
    for shape in shapes {
        if !kinds.contains(shape) {
            kinds.push(*shape);
        }
    }
    let mut order = Vec::with_capacity(shapes.len());
    let mut groups = Vec::with_capacity(kinds.len());
    for shape in kinds {
        let first = order.len() as u32;
        order.extend((0..shapes.len()).filter(|&i| shapes[i] == shape));
        groups.push(CommitGroup { shape, first, layers: order.len() as u32 - first });
    }
    (order, groups)
}

/// Where the rows of a step put a layer's inputs: the convolution's input
/// (`qkv`), its output of keys and values (`kv`), and the gates of the delta
/// rule (`alpha`, `beta`).
#[derive(Clone, Copy, Debug)]
pub(crate) struct Inputs {
    pub qkv: DevicePtr,
    pub kv: DevicePtr,
    pub alpha: DevicePtr,
    pub beta: DevicePtr,
}

/// What the table of the commit of all layers needs of a layer beyond its [`Layer`]: where its
/// weights `dt_bias` and `ssm_a` are.
#[derive(Clone, Copy, Debug)]
pub(crate) struct CommitEntry<'a> {
    pub layer: &'a Layer,
    pub dt_bias: DevicePtr,
    pub ssm_a: DevicePtr,
}

/// The layers of one shape in the table of the commit, which are the entries `first` to
/// `first + layers`.
#[derive(Clone, Copy, Debug)]
struct CommitGroup {
    shape: RecurrentShape,
    first: u32,
    layers: u32,
}

/// The recurrent layers of a device: how their delta-rule matrices are stored,
/// and the inputs a draft window keeps until its commit.
#[derive(Debug)]
pub(crate) struct Recurrent<B: Gpu = Cuda> {
    format: StateFormat,
    kept: Option<B::DeviceBuffer>,
    /// The addresses the commit of every layer reads and writes, one entry a layer
    /// ([`Recurrent::fill_commit_table`]); the layers of one shape follow each other.
    commit_table: Option<B::DeviceBuffer>,
    commit_groups: Vec<CommitGroup>,
    /// Branch states of tree rows, one layer's delta matrices per branch
    /// slot, reused by every layer in turn. Every tree of a step uses a
    /// branch slot range of its own (assigned when the record is written).
    tree: Option<B::DeviceBuffer>,
    tree_branch_stride: u64,
}

impl<B: Gpu> Recurrent<B> {
    /// The block of layers laid out by `layout`; the kept inputs are reserved
    /// in `ledger` under a name that starts with `label`. Allocates nothing on
    /// a device whose layers keep nothing.
    pub(crate) fn new<D: GpuDevice<Gpu = B>>(
        device: &D,
        ledger: &mut Ledger,
        label: &str,
        layout: &Layout,
        trees: bool,
    ) -> Result<Self, ModelError> {
        let bytes = layout.kept_bytes();
        if bytes > 0 {
            ledger.reserve(format!("{label} draft window inputs"), bytes)?;
        }
        let device = ares_gpu::device_of(device);
        let kept = (bytes > 0).then(|| B::DeviceBuffer::new(device, bytes)).transpose()?;
        let table_bytes = u64::from(layout.layers) * CommitLayer::BYTES;
        let commit_table = if table_bytes > 0 {
            ledger.reserve(format!("{label} commit table"), table_bytes)?;
            Some(B::DeviceBuffer::new(device, table_bytes)?)
        } else {
            None
        };
        let branch_slots = layout.branch_slots();
        let format = layout.format;
        let elements = layout.max_delta / format.bytes();
        let (tree, tree_branch_stride) = if trees && branch_slots > 0 && elements > 0 {
            let branch_stride = elements;
            let bytes = branch_stride * u64::from(branch_slots) * format.bytes();
            ledger.reserve(format!("{label} tree branch state"), bytes)?;
            let buffer = B::DeviceBuffer::new(device, bytes)?;
            (Some(buffer), branch_stride)
        } else {
            (None, 0)
        };
        Ok(Self { format, kept, commit_table, commit_groups: Vec::new(), tree, tree_branch_stride })
    }

    /// Bytes a draft window's kept inputs take.
    pub(crate) fn kept_bytes(&self) -> u64 {
        self.kept.as_ref().map_or(0, |kept| kept.len())
    }

    /// Where the rows of a step put the inputs of `layer`: a step that verifies
    /// drafts (`deferred`) keeps them until its commit, any other uses the
    /// `scratch` every layer shares.
    pub(crate) fn inputs(
        &self,
        layer: &Layer,
        deferred: bool,
        scratch: Inputs,
    ) -> Result<Inputs, ModelError> {
        match (&self.kept, deferred) {
            (Some(kept), true) => {
                let k = |i: usize| kept.ptr().offset(layer.kept[i]);
                Ok(Inputs { qkv: k(0), kv: k(1), alpha: k(2), beta: k(3) })
            }
            (None, true) => Err(invalid("no draft windows were reserved")),
            _ => Ok(scratch),
        }
    }

    /// The window of `layer` over the rows of a step whose inputs are in
    /// `io` (the products wrote `qkv`, `alpha` and `beta`): the convolution
    /// (into `q` and `io.kv`, with its taps), the delta rule (into `out`, with
    /// the layer's `dt_bias` and `ssm_a`), and the commit of the convolution
    /// windows of the direct rows. Window rows leave the state as it is.
    /// `arena` is the state arena, `slot_bytes` the bytes of one of its slots.
    /// `trees`: some segment of the step is a draft tree; only then does the delta rule run
    /// the kernel that walks trees, the one every other step runs has no tree walk.
    ///
    /// # Safety
    ///
    /// The inputs, `q` and `out` hold the step's rows of the layer's widths,
    /// the weights are the layer's on this device, and the arena holds a slot
    /// for every sequence the step record names.
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn window(
        &self,
        kernels: &B::LayerKernels,
        stream: &B::Stream,
        step: DevicePtr,
        dims: StepDims,
        layer: &Layer,
        eps: f32,
        io: &Inputs,
        q: DevicePtr,
        out: DevicePtr,
        taps: DevicePtr,
        dt_bias: DevicePtr,
        ssm_a: DevicePtr,
        arena: DevicePtr,
        slot_bytes: u64,
        trees: bool,
    ) -> Result<(), ModelError> {
        let shape = layer.shape;
        let (conv, delta) = (arena.offset(layer.conv), arena.offset(layer.delta));
        let tree_scratch = match (&self.tree, trees) {
            (_, false) => DevicePtr::NULL,
            (Some(scratch), true) => scratch.ptr(),
            (None, true) => return Err(invalid("a draft tree in a step, but no tree scratch")),
        };
        let (conv_stride, delta_stride) = (slot_bytes / 4, slot_bytes / self.format.bytes());
        // SAFETY: the caller's contract.
        unsafe {
            kernels.conv_window(
                stream,
                step,
                dims,
                shape,
                Some(eps),
                io.qkv,
                taps,
                conv,
                conv_stride,
                q,
                io.kv,
            )?;
            kernels.delta_window(
                stream,
                step,
                dims,
                shape,
                self.format,
                q,
                io.kv,
                io.alpha,
                io.beta,
                dt_bias,
                ssm_a,
                delta,
                delta_stride,
                out,
                tree_scratch,
                self.tree_branch_stride,
            )?;
            kernels.conv_commit(
                stream,
                step,
                dims,
                shape,
                CommitSet::Direct,
                io.qkv,
                conv,
                conv_stride,
            )?;
        }
        Ok(())
    }

    /// Writes the table of the commit of every layer: `entries` are the layers placed in
    /// the layout of [`Recurrent::new`], in any order, whose state lies in the arena at `arena`
    /// (`Arena::ptr`: it does not move). The layers of one shape are committed in one launch.
    pub(crate) fn fill_commit_table<'a>(
        &mut self,
        entries: impl IntoIterator<Item = CommitEntry<'a>>,
        arena: DevicePtr,
    ) -> Result<(), ModelError> {
        let entries: Vec<CommitEntry<'a>> = entries.into_iter().collect();
        let shapes: Vec<RecurrentShape> = entries.iter().map(|e| e.layer.shape).collect();
        let (order, groups) = commit_groups(&shapes);
        let layers: Vec<CommitLayer> = order
            .into_iter()
            .map(|i| {
                let e = &entries[i];
                // (Without draft windows there is nothing kept, and no commit runs.)
                let kept = |at: usize| {
                    self.kept.as_ref().map_or(DevicePtr::NULL, |k| k.ptr().offset(e.layer.kept[at]))
                };
                CommitLayer {
                    qkv: kept(0),
                    kv: kept(1),
                    alpha: kept(2),
                    beta_in: kept(3),
                    dt_bias: e.dt_bias,
                    ssm_a: e.ssm_a,
                    conv_state: arena.offset(e.layer.conv),
                    state: arena.offset(e.layer.delta),
                }
            })
            .collect();
        self.commit_groups = groups;
        match (&self.commit_table, layers.is_empty()) {
            (_, true) => Ok(()),
            (Some(table), false) => Ok(table.write(0, &CommitLayer::table(&layers))?),
            (None, false) => Err(invalid("more layers than the layout placed")),
        }
    }

    /// Commits the draft windows of the last step to the state of every layer, in one launch
    /// for the convolution windows and one for the delta-rule matrices of each shape the
    /// layers have: `step` is a record with that step's deferred segments and their accepted
    /// rows, whose inputs are kept. `slot_bytes` is the bytes of one slot of the state arena.
    /// A block without layers has nothing to commit.
    ///
    /// # Safety
    ///
    /// The kept inputs hold the rows of the last step, which nothing has overwritten since, and
    /// the arena a slot for every sequence the record names.
    pub(crate) unsafe fn commit(
        &self,
        kernels: &B::LayerKernels,
        stream: &B::Stream,
        step: DevicePtr,
        dims: StepDims,
        slot_bytes: u64,
    ) -> Result<(), ModelError> {
        let Some(table) = &self.commit_table else { return Ok(()) };
        if self.kept.is_none() {
            return Err(invalid("no draft windows were reserved"));
        }
        for group in &self.commit_groups {
            // SAFETY: the caller's contract; the table was filled with the layers' addresses.
            unsafe {
                kernels.commit_layers(
                    stream,
                    step,
                    dims,
                    group.shape,
                    self.format,
                    table.ptr().offset(u64::from(group.first) * CommitLayer::BYTES),
                    group.layers,
                    slot_bytes / 4,
                    slot_bytes / self.format.bytes(),
                )?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn shape(n_v_heads: u32) -> RecurrentShape {
        RecurrentShape { n_k_heads: 2, n_v_heads, head_dim: 128, conv_kernel: 4 }
    }

    #[test]
    fn layers_of_one_shape_are_committed_in_one_launch() {
        let (a, b) = (shape(4), shape(8));
        let (order, groups) = commit_groups(&[a, b, a, a, b]);
        assert_eq!(order, [0, 2, 3, 1, 4]);
        let spans: Vec<_> = groups.iter().map(|g| (g.shape, g.first, g.layers)).collect();
        assert_eq!(spans, [(a, 0, 3), (b, 3, 2)]);
        let (order, groups) = commit_groups(&[a; 48]);
        assert_eq!(order.len(), 48);
        assert_eq!(groups.len(), 1);
        assert!(commit_groups(&[]).1.is_empty());
    }
}
