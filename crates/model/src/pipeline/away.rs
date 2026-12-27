//! A drafter on a device of its own (`--draft-device`): the device the model does not use
//! holds the drafter's weights, its keys and values and its step buffers, and the thread of the
//! device with the head drives it.
//!
//! - **The device** ([`Away`]) has its own stream, kernels and books of memory: the runtime
//!   does not know it, and nothing but the drafter takes its memory. Two lanes of the backend
//!   connect it with the head's device (`ares_gpu::Lane`, peer copies where the two reach each
//!   other's memory, page-locked host memory between them otherwise): the rows the drafter
//!   reads go out by one, its drafts come back by the other.
//! - **The order** of the two devices' work: what the drafter reads of a step is sent once the
//!   head's device has it, and the drafter's device waits for it there, so the model's steps
//!   never wait for the drafter, except a step that only drafts, whose drafts the head's
//!   device receives before the step ends (the runtime reads them from there). The host waits
//!   for the drafter's device ([`Away::settle`]) only before it writes host memory the
//!   drafter's earlier work reads: its records, which it copies at the start of its share of
//!   a step and of a pass ([`Away::mark`]).
//! - **The draft head** ([`DraftHead`]) is a copy of the model's: the first rows of the output
//!   head in the order of the head view, as the file stores them, and the token of each.

use std::ops::Range;

use ares_core::{GgmlType, Ledger};
use ares_cuda::WeightRange;
use ares_gpu::Stream as _;
use ares_gpu::{Device as _, DeviceBuffer as _, Event as _, Kernels as _, Lane as _, Mesh as _};
use ares_gpu::{DevicePtr, Gpu, WeightPtr};
use ares_runtime::ModelError;

use crate::blocks::arena::{ALIGN, Reader, Source, row_bytes};
use crate::blocks::head::{HeadView, runs_of};
use crate::files::Matrix;

/// The parcels a lane holds at once: one in use and the next.
const SLOTS: u32 = 2;

/// The values of the mesh's own exchanges, which the drafter does not use.
const MESH_VALUES: u32 = 256;

/// The device a drafter runs on, apart from the model's.
pub(crate) struct Away<B: Gpu> {
    pub device: B::Device,
    pub stream: B::Stream,
    pub kernels: B::Kernels,
    /// The device's books: what the drafter takes of it.
    pub ledger: Ledger,
    /// From the head's device to the drafter's, and back.
    pub to: B::Lane,
    pub back: B::Lane,
    /// The end of the drafter's work that reads host memory, enqueued last.
    done: B::Event,
    marked: bool,
    /// The two devices, which the lanes are of: kept as long as they are.
    _mesh: B::Mesh,
}

impl<B: Gpu> std::fmt::Debug for Away<B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Away").field("device", &self.device.ordinal()).finish_non_exhaustive()
    }
}

impl<B: Gpu> Away<B> {
    /// Opens `device` for a drafter of the model whose head is on `head`, with lanes of
    /// `to_values` f32 from the head's device and `back_values` back. The device's books start
    /// with what the device has room for now.
    pub(crate) fn open(
        head: &B::Device,
        device: &B::Device,
        to_values: u32,
        back_values: u32,
    ) -> Result<Self, ModelError> {
        if head.ordinal() == device.ordinal() {
            return Err(ModelError::Invalid(format!(
                "the drafter's own device {} is the device of the model's head",
                device.ordinal()
            )));
        }
        let room = device.room()?;
        let mut ledger = Ledger::new(format!("device {} (the drafter's)", device.ordinal()), room);
        // The lane to the drafter keeps its parcels on the drafter's device; the one back keeps
        // a few drafts on the head's.
        let parcels = u64::from(SLOTS) * u64::from(to_values.max(1)) * 4;
        ledger.reserve("the drafter's parcels from the model's device", parcels)?;
        let mesh = B::Mesh::new(&[head.clone(), device.clone()], MESH_VALUES)?;
        let to = B::Lane::new(&mesh, 0, 1, SLOTS, to_values.max(1))?;
        let back = B::Lane::new(&mesh, 1, 0, SLOTS, back_values.max(1))?;
        Ok(Self {
            device: device.clone(),
            stream: B::Stream::new(device)?,
            kernels: B::Kernels::load(device)?,
            ledger,
            to,
            back,
            done: B::Event::new(device)?,
            marked: false,
            _mesh: mesh,
        })
    }

    /// Marks the end of the drafter's work enqueued so far that reads host memory the host
    /// writes again later, and hands the work to the device.
    pub(crate) fn mark(&mut self) -> Result<(), ModelError> {
        self.done.record(&self.stream)?;
        self.marked = true;
        self.flush()
    }

    /// Hands the drafter's work enqueued so far to the device.
    pub(crate) fn flush(&mut self) -> Result<(), ModelError> {
        Ok(self.stream.flush()?)
    }

    /// Waits on the host until the drafter's work marked last has run: before the host writes
    /// memory that work reads.
    pub(crate) fn settle(&mut self) -> Result<(), ModelError> {
        if std::mem::take(&mut self.marked) {
            self.done.synchronize()?;
        }
        Ok(())
    }
}

impl<B: Gpu> Drop for Away<B> {
    fn drop(&mut self) {
        // The drafter's buffers go after this: nothing may run on them then.
        let _ = self.stream.synchronize();
    }
}

/// What a drafter on a device of its own took there, for reports.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct AwayReport {
    /// The device, by its ordinal among its backend's.
    pub ordinal: u32,
    /// What the drafter took of it, and what the device had room for when the drafter came.
    pub taken: u64,
    pub room: u64,
}

impl AwayReport {
    pub(crate) fn of<B: Gpu>(away: &Away<B>) -> Self {
        Self {
            ordinal: away.device.ordinal(),
            taken: away.ledger.reserved(),
            room: away.ledger.capacity(),
        }
    }
}

/// The model's draft head on the drafter's device.
pub(crate) struct DraftHead<B: Gpu> {
    arena: ares_gpu::Arena<B>,
    pub ty: GgmlType,
    pub range: WeightRange,
    factor: f32,
    /// The rows: the columns of the drafter's logits.
    pub rows: u32,
    /// The token of each row, where a draft vocabulary orders them.
    tokens: Option<B::DeviceBuffer>,
}

impl<B: Gpu> std::fmt::Debug for DraftHead<B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DraftHead").field("rows", &self.rows).finish_non_exhaustive()
    }
}

impl<B: Gpu> DraftHead<B> {
    /// Uploads the draft head of `view` (its first rows of the output head `output`, in its
    /// order) to `device`, booked in `ledger`.
    pub(crate) fn upload(
        device: &B::Device,
        ledger: &mut Ledger,
        output: &Matrix<'_>,
        view: &HeadView,
    ) -> Result<Self, ModelError> {
        let tokens = view.draft_tokens();
        let runs: Vec<Range<usize>> = runs_of(&tokens);
        let bytes = (tokens.len() * row_bytes(output)) as u64;
        ledger.reserve("the draft head", bytes.next_multiple_of(ALIGN).max(ALIGN))?;
        let arena =
            ares_gpu::Arena::<B>::new(device, bytes.next_multiple_of(ALIGN).max(ALIGN), &[0])?;
        Source::Rows(*output, runs).write(&arena, 0, &mut Reader::new())?;
        let tokens = match &view.order {
            Some(_) => {
                let words: Vec<u8> = tokens.iter().flat_map(|t| t.to_le_bytes()).collect();
                ledger.reserve("the draft head's tokens", words.len() as u64)?;
                let buffer = B::DeviceBuffer::new(device, words.len() as u64)?;
                buffer.write(0, &words)?;
                Some(buffer)
            }
            None => None,
        };
        Ok(Self {
            arena,
            ty: output.ty(),
            range: WeightRange::of(output.ty(), output.bytes()),
            factor: output.factor(),
            rows: view.rows,
            tokens,
        })
    }

    /// The head's rows as a product takes them.
    pub(crate) fn weights(&self) -> WeightPtr {
        WeightPtr { at: self.arena.ptr(0), factor: self.factor }
    }

    /// The token of each column of the drafter's logits; null where column `i` is token `i`.
    pub(crate) fn tokens(&self) -> DevicePtr {
        self.tokens.as_ref().map_or(DevicePtr::NULL, B::DeviceBuffer::ptr)
    }
}
