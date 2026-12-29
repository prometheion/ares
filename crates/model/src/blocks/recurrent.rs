//! The **recurrent block**: the layers of a delta rule on a device (of the gated delta rule, or of
//! the delta product, whose rows update the state more than once),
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
use ares_gpu::{CommitSet, Cuda, DevicePtr, Gpu, GpuDevice, RecurrentShape, StateFormat, StepDims};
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
    /// The epsilon in the norm of queries and keys.
    key_eps: f32,
    /// The most rows of a draft window.
    window: u64,
    kept: u64,
    /// The largest delta-rule state of one layer and slot, in bytes.
    max_delta: u64,
}

impl Layout {
    /// No layers yet, for windows of up to `window_rows` rows (0: no windows); `key_eps` is the
    /// epsilon in the norm of their queries and keys.
    pub(crate) fn new(format: StateFormat, window_rows: u32, key_eps: f32) -> Self {
        Self { format, key_eps, window: u64::from(window_rows), kept: 0, max_delta: 0 }
    }

    /// Places a layer of `shape` in `slot`, behind the extents declared there
    /// before, and its kept inputs behind those of the layers before.
    pub(crate) fn layer(&mut self, shape: RecurrentShape, slot: &mut SlotLayout) -> Layer {
        let (conv, delta) = place(&shape, self.format, slot);
        self.max_delta = self.max_delta.max(shape.delta_state_len() * self.format.bytes());
        let mut kept = [0u64; 4];
        let sizes = [
            u64::from(shape.conv_dim()),
            u64::from(shape.kv_dim()),
            u64::from(shape.n_v_heads),
            u64::from(shape.beta_dim()),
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

/// Where the rows of a step put a layer's inputs: the convolution's input
/// (`qkv`), its output of keys and values (`kv`), and the gates of the delta
/// rule (`alpha`, `beta`).
#[derive(Clone, Copy, Debug)]
pub(crate) struct Inputs {
    pub qkv: DevicePtr,
    /// `None` where one product writes `qkv`; else three do, the queries, the keys and the values,
    /// one behind the other, each with room for this many rows ([`Inputs::parts`]).
    pub apart: Option<u32>,
    pub kv: DevicePtr,
    pub alpha: DevicePtr,
    pub beta: DevicePtr,
}

impl Inputs {
    /// Where the products of the queries, of the keys and of the values of a layer of `shape` write
    /// their rows, where they are three.
    pub(crate) fn parts(&self, shape: RecurrentShape) -> [DevicePtr; 3] {
        let rows = u64::from(self.apart.unwrap_or(0));
        [0, shape.key_dim(), shape.norm_dim()]
            .map(|channel| self.qkv.offset(u64::from(channel) * rows * 4))
    }
}

/// The recurrent layers of a device: how their delta-rule matrices are stored,
/// and the inputs a draft window keeps until its commit.
#[derive(Debug)]
pub(crate) struct Recurrent<B: Gpu = Cuda> {
    format: StateFormat,
    key_eps: f32,
    /// The most rows of a draft window, which the kept inputs have room for.
    window: u32,
    kept: Option<B::DeviceBuffer>,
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
        let (key_eps, window) = (layout.key_eps, layout.window as u32);
        Ok(Self { format, key_eps, window, kept, tree, tree_branch_stride })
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
                let apart = scratch.apart.map(|_| self.window);
                Ok(Inputs { qkv: k(0), apart, kv: k(1), alpha: k(2), beta: k(3) })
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
                Some(self.key_eps),
                (io.qkv, io.apart),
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
                (io.qkv, io.apart),
                conv,
                conv_stride,
            )?;
        }
        Ok(())
    }

    /// Commits the draft windows of the last step to the state of `layer`:
    /// `step` is a record with that step's deferred segments and their
    /// accepted rows, whose inputs are kept; `apart` says that three products wrote the
    /// convolution's ([`Inputs::apart`]).
    ///
    /// # Safety
    ///
    /// The kept inputs hold the rows of the last step, which nothing has
    /// overwritten since, and the arena a slot for every sequence the record
    /// names.
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn commit(
        &self,
        kernels: &B::LayerKernels,
        stream: &B::Stream,
        step: DevicePtr,
        dims: StepDims,
        layer: &Layer,
        apart: bool,
        dt_bias: DevicePtr,
        ssm_a: DevicePtr,
        arena: DevicePtr,
        slot_bytes: u64,
    ) -> Result<(), ModelError> {
        let kept = self.kept.as_ref().ok_or_else(|| invalid("no draft windows were reserved"))?;
        let k = |i: usize| kept.ptr().offset(layer.kept[i]);
        // SAFETY: the caller's contract.
        unsafe {
            kernels.commit(
                stream,
                step,
                dims,
                layer.shape,
                self.format,
                (k(0), apart.then_some(self.window)),
                k(1),
                k(2),
                k(3),
                dt_bias,
                ssm_a,
                arena.offset(layer.conv),
                slot_bytes / 4,
                arena.offset(layer.delta),
                slot_bytes / self.format.bytes(),
            )?;
        }
        Ok(())
    }
}
