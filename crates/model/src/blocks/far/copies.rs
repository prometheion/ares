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
//! One buffer holds every layer's map (`[far slot][32]` ints), state and copies. Where the
//! backend maps host memory for the device, each resolve also leaves its layer's counters there
//! ([`FarBlocks::totals`]), so that [`FarCopies::counters`] reads them without waiting for the
//! device (the server's `/metrics`).

use std::sync::atomic::{AtomicBool, Ordering};

use ares_core::Ledger;
use ares_gpu::{
    AttentionKernels, CacheGeometry, DeviceBuffer as _, DevicePtr, FarBlocks, FarCounters, Gpu,
    GpuDevice, PinnedBuffer as _,
};
use ares_runtime::ModelError;

/// The sections of a layer start at multiples of this.
const ALIGN: u64 = 256;

/// Whether the copies are paused ([`pause_far_copies`]).
static PAUSED: AtomicBool = AtomicBool::new(false);

/// For measurements only (`qwen4exp_run --far-ab`): while paused, the attention layers of every
/// group in the process neither bring far blocks into their copies nor read from them, so that
/// every far block is read where it lies, as without copies (their VRAM stays taken). The
/// writers still forget the blocks they write, so the copies are right again when the pause
/// ends. Takes effect from the next step enqueued.
pub fn pause_far_copies(paused: bool) {
    PAUSED.store(paused, Ordering::Relaxed);
}

/// Whether [`pause_far_copies`] paused the copies.
pub(crate) fn far_copies_paused() -> bool {
    PAUSED.load(Ordering::Relaxed)
}

/// The copies of the far blocks of a group's layers.
#[derive(Debug)]
pub(crate) struct FarCopies<B: Gpu> {
    buffer: B::DeviceBuffer,
    layers: Vec<FarBlocks>,
    /// Where their resolves leave the counters, if the backend maps host memory.
    totals: Option<FarTotals<B>>,
}

/// The counters a group's resolves leave in host memory mapped for the device: [`TOTALS_BYTES`]
/// a layer. A handle the engine keeps to read them while steps run.
#[derive(Debug)]
pub(crate) struct FarTotals<B: Gpu> {
    host: std::sync::Arc<B::PinnedBuffer>,
    layers: usize,
}

impl<B: Gpu> Clone for FarTotals<B> {
    fn clone(&self) -> Self {
        Self { host: self.host.clone(), layers: self.layers }
    }
}

impl<B: Gpu> FarTotals<B> {
    /// The counters over all layers as the resolves so far left them, without waiting for the
    /// device (a resolve still running is missing).
    pub(crate) fn read(&self) -> FarCounters {
        let mut sum = FarCounters::default();
        for i in 0..self.layers {
            let mut words = [0u64; 5];
            for (k, word) in words.iter_mut().enumerate() {
                // SAFETY: the mirror holds TOTALS_BYTES a layer (checked in `FarCopies::new`),
                // 8-byte aligned (page-locked allocations are page-aligned); the device writes
                // it whole words at a time, so a read sees a word before or after a write.
                *word = unsafe {
                    std::ptr::read_volatile(
                        self.host.as_ptr().add(i * TOTALS_BYTES + 8 * k).cast::<u64>(),
                    )
                };
            }
            sum += FarCounters::from_totals(words);
        }
        sum
    }
}

/// Bytes of a layer's counters in the host's mirror ([`FarBlocks::totals`]).
pub(crate) const TOTALS_BYTES: usize = FarCounters::TOTALS_BYTES;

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
    /// The copies of layers of geometries `geos`, all forgotten, booked in `ledger`. `totals`:
    /// host memory mapped for the device, [`TOTALS_BYTES`] a layer and zeroed, with its device
    /// address, for the counters ([`FarCopies::counters`]).
    pub(crate) fn new<D: GpuDevice<Gpu = B>>(
        device: &D,
        ledger: &mut Ledger,
        what: &str,
        geos: &[CacheGeometry],
        (far_slots, slots): (u32, u32),
        totals: Option<(B::PinnedBuffer, DevicePtr)>,
    ) -> Result<Self, ModelError> {
        if let Some((host, _)) = &totals
            && host.len() < geos.len() * TOTALS_BYTES
        {
            return Err(ModelError::Invalid(format!(
                "far blocks: {} bytes of counters for {} layers",
                host.len(),
                geos.len()
            )));
        }
        let bytes = copies_bytes(geos, far_slots, slots);
        ledger.reserve(format!("{what}: far blocks in VRAM"), bytes)?;
        let buffer = B::DeviceBuffer::new(ares_gpu::device_of(device), bytes)?;
        let mut layers = Vec::with_capacity(geos.len());
        let mut at = 0;
        for (i, geo) in geos.iter().enumerate() {
            let [map, state, blocks, end] = layout(geo, far_slots, slots);
            let base = buffer.ptr().offset(at);
            layers.push(FarBlocks {
                map: base.offset(map),
                state: base.offset(state),
                blocks: base.offset(blocks),
                far_slots,
                slots,
                totals: totals
                    .as_ref()
                    .map_or(DevicePtr::NULL, |(_, ptr)| ptr.offset((i * TOTALS_BYTES) as u64)),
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
        let totals = totals
            .map(|(host, _)| FarTotals { host: std::sync::Arc::new(host), layers: geos.len() });
        Ok(Self { buffer, layers, totals })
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

    /// What the copies did since they were made, over all layers. From the host's mirror where
    /// there is one: as the resolves so far left them, without waiting (a resolve still running
    /// is missing). Otherwise it reads the device: call it where the stream that resolves is
    /// idle or a step's counts may be missing.
    pub(crate) fn counters(&self) -> Result<FarCounters, ModelError> {
        if let Some(totals) = &self.totals {
            return Ok(totals.read());
        }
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

    /// The handle of the counters in host memory, where the backend maps it.
    pub(crate) fn totals(&self) -> Option<FarTotals<B>> {
        self.totals.clone()
    }

    /// The device address of the map of the `i`th layer (what the writers forget through).
    pub(crate) fn map(&self, i: usize) -> DevicePtr {
        self.layers[i].map
    }
}
