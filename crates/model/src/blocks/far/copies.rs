//! The copies in VRAM of the far blocks the steps read (#318, [`ares_gpu::FarBlocks`]).
//!
//! Past the dense limit a decode row reads the 512 blocks of 4 cells its indexer picks and its
//! tail, and consecutive steps pick mostly the same blocks. A row that reads them in place from
//! the far pool crosses the link for every cell of every pick, again in every step and for
//! every row of a window. The copies keep the picked blocks of each attention layer in VRAM
//! from step to step: after the selection the backend's resolve marks the blocks the rows read
//! that are there, takes a slot for each that is not (a clock with a second chance), and copies
//! those over the link once; the attention then reads a far cell from its copy where the map
//! names one and in place where it names none. Writers forget the blocks they write: the
//! kernels' append and conversion, and [`FarCopies::forget`] for a far slot the host fills.
//!
//! One buffer holds every layer's map (`[far slot][32]` ints), state and copies.

use ares_core::Ledger;
use ares_gpu::{
    AttentionKernels, CacheGeometry, DeviceBuffer as _, DevicePtr, FarBlocks, FarCounters, Gpu,
    GpuDevice,
};
use ares_runtime::ModelError;

/// The sections of a layer start at multiples of this.
const ALIGN: u64 = 256;

/// The copies of the far blocks of a group's layers.
#[derive(Debug)]
pub(crate) struct FarCopies<B: Gpu> {
    buffer: B::DeviceBuffer,
    layers: Vec<FarBlocks>,
}

/// Where a layer's sections lie in the buffer, from its start: map, state, copies, and the end.
fn layout(geo: &CacheGeometry, far_slots: u32, slots: u32) -> [u64; 4] {
    let map = 0;
    let state = (map + FarBlocks::map_bytes(far_slots)).next_multiple_of(ALIGN);
    let blocks = (state + FarBlocks::state_bytes(slots)).next_multiple_of(ALIGN);
    let end = (blocks + FarBlocks::block_bytes(geo) * u64::from(slots)).next_multiple_of(ALIGN);
    [map, state, blocks, end]
}

/// The bytes of VRAM the copies of layers of geometries `geos` take: `slots` blocks a layer, and
/// the map of `far_slots` far slots.
pub(crate) fn copies_bytes(geos: &[CacheGeometry], far_slots: u32, slots: u32) -> u64 {
    geos.iter().map(|geo| layout(geo, far_slots, slots)[3]).sum()
}

impl<B: Gpu> FarCopies<B> {
    /// The copies of layers of geometries `geos`, all forgotten, booked in `ledger`.
    pub(crate) fn new<D: GpuDevice<Gpu = B>>(
        device: &D,
        ledger: &mut Ledger,
        what: &str,
        geos: &[CacheGeometry],
        far_slots: u32,
        slots: u32,
    ) -> Result<Self, ModelError> {
        let bytes = copies_bytes(geos, far_slots, slots);
        ledger.reserve(format!("{what}: far blocks in VRAM"), bytes)?;
        let buffer = B::DeviceBuffer::new(ares_gpu::device_of(device), bytes)?;
        let mut layers = Vec::with_capacity(geos.len());
        let mut at = 0;
        for geo in geos {
            let [map, state, blocks, end] = layout(geo, far_slots, slots);
            let base = buffer.ptr().offset(at);
            layers.push(FarBlocks {
                map: base.offset(map),
                state: base.offset(state),
                blocks: base.offset(blocks),
                far_slots,
                slots,
            });
            // Every block forgotten (-1), the counters zero, every slot free (-1, a stamp of
            // -1, no reference).
            buffer.write(at + map, &vec![0xff; FarBlocks::map_bytes(far_slots) as usize])?;
            let mut image = vec![0u8; FarCounters::BYTES];
            image.extend(std::iter::repeat_n(0xff, 2 * 4 * slots as usize));
            image.resize(FarBlocks::state_bytes(slots) as usize, 0);
            buffer.write(at + state, &image)?;
            at += end;
        }
        Ok(Self { buffer, layers })
    }

    /// The copies of the group's `i`th layer.
    pub(crate) fn layer(&self, i: usize) -> &FarBlocks {
        &self.layers[i]
    }

    /// Forgets the copies of the blocks of far slot `slot` in every layer: the host fills it by
    /// a copy of its own on `stream`.
    pub(crate) fn forget(
        &self,
        kernels: &B::AttentionKernels,
        stream: &B::Stream,
        slot: u32,
    ) -> Result<(), ModelError> {
        for far in &self.layers {
            // SAFETY: the layer's map lies in the buffer, which lives as long as `self`.
            unsafe { kernels.far_forget(stream, far, slot..slot + 1)? };
        }
        Ok(())
    }

    /// What the copies did since they were made, over all layers. Reads the device: call it
    /// where the stream that resolves is idle or a step's counts may be missing.
    pub(crate) fn counters(&self) -> Result<FarCounters, ModelError> {
        let mut sum = FarCounters::default();
        let base = self.buffer.ptr();
        for far in &self.layers {
            let at = far.state.as_raw() - base.as_raw();
            let mut bytes = vec![0u8; FarCounters::BYTES];
            self.buffer.read(at, &mut bytes)?;
            sum += FarCounters::from_bytes(&bytes);
        }
        Ok(sum)
    }

    /// The device address of the map of the `i`th layer (what the writers forget through).
    pub(crate) fn map(&self, i: usize) -> DevicePtr {
        self.layers[i].map
    }
}
