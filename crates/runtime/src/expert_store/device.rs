//! The device side of the expert store: slot memory and slot tables.
//!
//! The store decides; a [`SlotDevice`] moves bytes. Everything is enqueued
//! and nothing waits: copies into and out of slots and writes of table
//! entries run in the order they were enqueued, on a stream of their own
//! next to the model's, and a [`SlotDevice::mark`] tells the store later
//! that the device has got that far.

use std::collections::{HashMap, VecDeque};
use std::time::Duration;

use ares_core::Ledger;
use ares_cuda::DeviceRegion;
use ares_gpu::{
    Cuda, Device as _, DeviceBuffer as _, DevicePtr, Event as _, FarExpert, Gpu, HostShare,
    PinnedBuffer as _, Stream as _, Vulkan,
};

use super::StoreError;

/// Slot memory of one device and the slot tables its kernels read.
pub trait SlotDevice {
    /// Enqueues a copy of `len` bytes from `src` into slot `slot` of pool
    /// `pool`, `offset` bytes into the slot.
    ///
    /// # Safety
    ///
    /// `src` must be valid for reads of `len` bytes and stay valid and
    /// unchanged until a mark made after this call has been passed.
    unsafe fn upload(
        &mut self,
        pool: usize,
        slot: u32,
        offset: u64,
        src: *const u8,
        len: usize,
    ) -> Result<(), StoreError>;

    /// Enqueues a copy of `len` bytes out of a slot into `dst`.
    ///
    /// # Safety
    ///
    /// `dst` must be valid for writes of `len` bytes, stay valid, and not be
    /// read or written by anyone else, until a mark made after this call has
    /// been passed.
    unsafe fn download(
        &mut self,
        pool: usize,
        slot: u32,
        offset: u64,
        dst: *mut u8,
        len: usize,
    ) -> Result<(), StoreError>;

    /// Enqueues the move of an expert on the device, in the order of the
    /// copies out of slots (a `mark(true)` follows it): `parts` (offset in a
    /// slot, bytes) of slot `from` of pool `from_pool` are copied into slot
    /// `slot` of pool `pool`, and behind them the table entry of `expert` of
    /// `layer` is written to name that slot. It runs behind the copy down of
    /// what the slot held and keeps no upload waiting. Both slots are inside
    /// their pools.
    #[allow(clippy::too_many_arguments)]
    fn adopt(
        &mut self,
        from_pool: usize,
        from: u32,
        pool: usize,
        slot: u32,
        parts: &[(u64, usize)],
        layer: usize,
        expert: u32,
    ) -> Result<(), StoreError>;

    /// Enqueues the write of a table entry: `expert` of `layer` is in slot
    /// `slot` of the layer's pool, or (-1) in none.
    fn set_entry(&mut self, layer: usize, expert: u32, slot: i32) -> Result<(), StoreError>;

    /// A mark behind the uploads and table entries enqueued so far, or
    /// (`down`) behind the copies out of slots: the two kinds run side by
    /// side, each in its own order.
    fn mark(&mut self, down: bool) -> Result<u64, StoreError>;

    /// Whether the device has done everything enqueued before `mark`.
    fn passed(&mut self, mark: u64) -> Result<bool, StoreError>;

    /// The device's own time for an upload it has finished since the last call, and the
    /// upload's bytes (what was uploaded up to the next mark): what the link needs for them,
    /// without the time the upload waited behind others or the host took to notice its end.
    /// `None` when it timed none: one upload is timed at a time, not every one.
    fn uploaded(&mut self) -> Result<Option<(Duration, u64)>, StoreError>;

    /// Enqueues the host's claim of `groups` of the record `token` of
    /// `layer`: the CPU computes those experts, and the kernels that wait
    /// for them stop waiting (`ares_cuda::HostShare`). The store keeps the
    /// rule that goes with it: no table entry for a claimed expert while the
    /// step is at the layer.
    fn claim(&mut self, layer: usize, token: u32, groups: &[u32]) -> Result<(), StoreError>;

    /// Enqueues the host's sums for the record `token` of `layer` (rows of
    /// `n_embd` values), and behind them the mark that lets the layer go on.
    fn deliver(&mut self, layer: usize, token: u32, sums: &[f32]) -> Result<(), StoreError>;

    /// Makes the uploads and table entries enqueued from now on run behind
    /// the copies out of slots enqueued so far, the moves among them: a move
    /// writes its expert's entry on the stream of copies out of slots, and a
    /// later entry of the same expert (its eviction, a new upload) must not
    /// overtake it on the other stream. The next step waits for the moves
    /// ([`Slots::fence`]).
    fn order(&mut self) -> Result<(), StoreError> {
        Ok(())
    }

    /// The other way round: makes the copies out of slots and the moves enqueued from now on run
    /// behind the uploads and table entries enqueued so far. The entry of an expert that has just
    /// come into a slot may still wait there when the expert is moved to another.
    fn order_moves(&mut self) -> Result<(), StoreError> {
        Ok(())
    }

    /// Publishes `record` for `expert` of `layer` in the layer's table of experts in RAM
    /// (`ares_cuda::FarExpert`, #219): the kernels read the expert where it lies from then on.
    /// With `now` the record is enqueued at once, in the order of the uploads and table
    /// entries (a step may wait for it); otherwise with the next [`SlotDevice::flush_far`],
    /// which the store makes before the next step. A device whose kernels do not read RAM
    /// refuses.
    fn publish(
        &mut self,
        _layer: usize,
        _expert: u32,
        _record: FarExpert,
        _now: bool,
    ) -> Result<(), StoreError> {
        Err(StoreError::Plan("the device reads no experts in RAM".into()))
    }

    /// Withdraws the record of `expert` of `layer`: with the next [`SlotDevice::flush_far`],
    /// which a step's [`CudaSlots::fence`] waits for. No kernel may read the record until
    /// then: between steps, or in a step for an expert the layer's route record did not pick.
    fn withdraw(&mut self, _layer: usize, _expert: u32) -> Result<(), StoreError> {
        Ok(())
    }

    /// Enqueues what [`SlotDevice::publish`] and [`SlotDevice::withdraw`] left for it.
    /// Between steps only.
    fn flush_far(&mut self) -> Result<(), StoreError> {
        Ok(())
    }

    /// The pieces the memory of pool `pool` is given back and taken in: the
    /// bytes of a piece (the last one may be shorter) and how many. `(0, 0)`:
    /// the pool's memory stays as it is.
    fn pieces(&self, _pool: usize) -> (u64, usize) {
        (0, 0)
    }

    /// Gives the memory of piece `piece` of pool `pool` back to the device:
    /// no slot of it is in use, and the device has done everything that read
    /// or wrote it.
    fn give_piece(&mut self, _pool: usize, _piece: usize) {}

    /// Takes memory for piece `piece` of pool `pool` again. False when the
    /// device has no room for it now, or its memory is not yet given back.
    fn take_piece(&mut self, _pool: usize, _piece: usize) -> Result<bool, StoreError> {
        Ok(false)
    }

    /// Whether piece `piece` of pool `pool` has memory behind it: a pool may start with some
    /// pieces without, which the store takes when it may hold more ([`Slots::new`]'s `now`).
    fn piece_mapped(&self, _pool: usize, _piece: usize) -> bool {
        true
    }
}

/// The bytes the memory of a pool of slots is given back and taken in, about
/// (rounded up to the device's granularity, 2 MiB on the cards measured):
/// taking or giving 64 MiB costs the driver a millisecond or less (see
/// `ares_cuda::DeviceRegion`), and it is the piece of the RAM tier.
pub const VRAM_PIECE: u64 = 64 << 20;

/// Table entries on their way to the device: a ring in pinned memory. An
/// entry's copy reads its cell when the stream gets to it, so a cell is
/// reused only after the stream has been waited for.
const ENTRY_RING: usize = 1 << 16;

/// The memory of a pool of slots on a backend: one range of device memory, which on CUDA is
/// in pieces of [`VRAM_PIECE`] that the store gives back and takes again
/// (`ares_cuda::DeviceRegion`), and on Vulkan one buffer that stays.
pub trait SlotMemory: Gpu {
    /// A pool's memory.
    type Pool: Send + Sync + std::fmt::Debug;

    /// Whether a pool's memory is in pieces that can start without memory behind them and
    /// be taken later ([`SlotMemory::pool`]'s `mapped`).
    const PIECES: bool = false;

    /// A pool of `bytes` on `device`, which the devices of `peers` (the model's others) may
    /// write into where the backend lets them. Of a pool in pieces, those at its high end that
    /// hold at most `mapped` bytes have memory behind them at the start, as far as the device
    /// has room; a pool that stays as it is takes all its memory.
    fn pool(
        device: &Self::Device,
        bytes: u64,
        mapped: u64,
        peers: &[Self::Device],
    ) -> Result<Self::Pool, StoreError>;

    /// Whether piece `piece` has memory behind it.
    fn pool_mapped(_pool: &Self::Pool, _piece: usize) -> bool {
        true
    }

    /// Where the pool begins.
    fn pool_ptr(pool: &Self::Pool) -> DevicePtr;

    /// The bytes of a piece and how many ([`SlotDevice::pieces`]); `(0, 0)` for a pool that
    /// cannot give memory back.
    fn pool_pieces(_pool: &Self::Pool) -> (u64, usize) {
        (0, 0)
    }

    /// Gives piece `piece` back to the device.
    fn give_pool_piece(_pool: &mut Self::Pool, _piece: usize) {}

    /// Takes piece `piece` again; false when the device has no room for it.
    fn take_pool_piece(_pool: &mut Self::Pool, _piece: usize) -> Result<bool, StoreError> {
        Ok(true)
    }
}

impl SlotMemory for Cuda {
    type Pool = DeviceRegion;

    const PIECES: bool = true;

    fn pool(
        device: &ares_cuda::Device,
        bytes: u64,
        mapped: u64,
        peers: &[ares_cuda::Device],
    ) -> Result<DeviceRegion, StoreError> {
        // A peer writes into a pool's memory only over peer access.
        let mut writers = Vec::new();
        for peer in peers.iter().filter(|p| p.ordinal() != device.ordinal()) {
            if ares_cuda::peer_access(peer.ordinal(), device.ordinal())?.0 {
                writers.push(peer.clone());
            }
        }
        Ok(DeviceRegion::within(device, bytes, VRAM_PIECE, &writers, mapped)?)
    }

    fn pool_mapped(pool: &DeviceRegion, piece: usize) -> bool {
        pool.is_mapped(piece)
    }

    fn pool_ptr(pool: &DeviceRegion) -> DevicePtr {
        pool.ptr()
    }

    fn pool_pieces(pool: &DeviceRegion) -> (u64, usize) {
        (pool.piece_bytes(), pool.n_pieces())
    }

    fn give_pool_piece(pool: &mut DeviceRegion, piece: usize) {
        pool.unmap(piece);
    }

    fn take_pool_piece(pool: &mut DeviceRegion, piece: usize) -> Result<bool, StoreError> {
        Ok(pool.map(piece)?)
    }
}

impl SlotMemory for Vulkan {
    type Pool = <Vulkan as Gpu>::DeviceBuffer;

    fn pool(
        device: &<Vulkan as Gpu>::Device,
        bytes: u64,
        _mapped: u64,
        _peers: &[<Vulkan as Gpu>::Device],
    ) -> Result<Self::Pool, StoreError> {
        Ok(<Self::Pool as ares_gpu::DeviceBuffer<Vulkan>>::new(device, bytes)?)
    }

    fn pool_ptr(pool: &Self::Pool) -> DevicePtr {
        ares_gpu::DeviceBuffer::<Vulkan>::ptr(pool)
    }
}

/// The expert slots of one CUDA device.
pub type CudaSlots = Slots<Cuda>;

/// The expert slots of one device.
///
/// It owns the pools (one buffer per slot size), the slot tables of all
/// layers (`n_experts` i32 per layer, -1 where an expert has no slot) and
/// two streams of its own: one for uploads and table entries, so that
/// bringing an expert in never waits behind the model's kernels and never
/// holds them up, and one for the copies down to RAM of what was evicted, so
/// that an upload a step waits for never queues behind them. An upload into
/// a slot whose old content is still on its way down waits for that copy,
/// on the device.
#[derive(Debug)]
pub struct Slots<B: SlotMemory = Cuda> {
    stream: B::Stream,
    down: B::Stream,
    /// Slots (pool, slot) with a copy down enqueued and no upload since, and
    /// the event behind that copy.
    going_down: HashMap<(usize, u32), B::Event>,

    /// One range per pool, its memory in pieces of [`VRAM_PIECE`] that the
    /// tier gives back when other programs need the device's memory
    /// (`vram.rs`), and the bytes from one slot to the next.
    pools: Vec<(B::Pool, u64)>,
    tables: B::DeviceBuffer,
    n_experts: u32,
    entries: B::PinnedBuffer,
    next_entry: usize,
    /// The marks of the upload stream and of the stream of copies down. A
    /// mark's number says which it is on (its lowest bit).
    marks: [VecDeque<(u64, B::Event)>; 2],
    spare: Vec<B::Event>,
    next_mark: u64,
    passed: [u64; 2],
    timer: UploadTimer<B>,
    fence: B::Event,
    /// Whether `fence` has been recorded at all.
    removed: bool,
    shares: Option<Shares<B>>,
    /// The layers' tables of experts in RAM, which hold records only where the store has the
    /// device read its misses there (`far.rs`).
    far: Option<FarTables<B>>,
    /// Whether the upload stream and the stream of replies got work since the last
    /// [`Slots::hand_over`].
    sent: [bool; 2],
}

/// Times one upload at a time on the upload stream, by the device's clock.
///
/// The host's clock cannot: it sees an upload done when a thread next looks, which in a
/// prompt's pass is up to a layer's time later. The prices the store learned so were 1.4 to
/// 4.9 ms, once 39 ms, for uploads of 50 to 90 us (35B on an RTX 4070), and the cost model gave
/// the CPU what the link would have brought sooner.
#[derive(Debug)]
struct UploadTimer<B: Gpu> {
    start: B::Event,
    end: B::Event,
    state: Timing,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Timing {
    Idle,
    /// The start is recorded, and copies of this many bytes behind it.
    Open(u64),
    /// The end is recorded too.
    Closed(u64),
}

impl<B: Gpu> UploadTimer<B> {
    fn new(device: &B::Device) -> Result<Self, StoreError> {
        let (start, end) = (B::Event::timed(device)?, B::Event::timed(device)?);
        Ok(Self { start, end, state: Timing::Idle })
    }

    /// A copy of `bytes` bytes goes on `stream` next.
    fn before_copy(&mut self, stream: &B::Stream, bytes: u64) -> Result<(), StoreError> {
        self.state = match self.state {
            Timing::Idle => {
                self.start.mark(stream)?;
                Timing::Open(bytes)
            }
            Timing::Open(before) => Timing::Open(before + bytes),
            closed @ Timing::Closed(_) => closed,
        };
        Ok(())
    }

    /// The copies of an upload are on `stream`, all of them.
    fn after_upload(&mut self, stream: &B::Stream) -> Result<(), StoreError> {
        if let Timing::Open(bytes) = self.state {
            self.end.mark(stream)?;
            self.state = Timing::Closed(bytes);
        }
        Ok(())
    }

    /// The time and the bytes of the upload that was timed, once the device has done it.
    fn take(&mut self) -> Result<Option<(Duration, u64)>, StoreError> {
        let Timing::Closed(bytes) = self.state else { return Ok(None) };
        if !self.end.is_done()? {
            return Ok(None);
        }
        self.state = Timing::Idle;
        let ms = f64::from(self.end.elapsed_ms_since(&self.start)?);
        Ok(Some((Duration::from_secs_f64(ms.max(0.0) / 1e3), bytes)))
    }
}

/// The tables of experts in RAM of the layers on a device (`ares_cuda::FarExpert`), and their
/// copy in pinned memory, which the host writes and the device's copies read.
#[derive(Debug)]
struct FarTables<B: Gpu> {
    device: B::DeviceBuffer,
    mirror: B::PinnedBuffer,
    /// The range of records written since the last flush, in records.
    dirty: Option<(usize, usize)>,
    /// What a record published at once was copied from: a ring of records in pinned memory
    /// that is reused only after the stream has been waited for, as the ring of entries.
    ring: B::PinnedBuffer,
    next: usize,
}

/// Records of the ring of [`FarTables`].
const FAR_RING: usize = 1 << 12;

/// The host shares of the layers on a device, and what feeds them.
#[derive(Debug)]
struct Shares<B: Gpu> {
    /// Claims and sums go on a stream of their own: they are a few
    /// kilobytes that a step waits for, and on the upload stream they
    /// would queue behind megabytes of experts (the promotions that are on
    /// their way while a step runs): measured once that way, a layer's sums
    /// took 1.8 ms from its record at the median instead of 0.2 to 0.3 ms.
    reply: B::Stream,
    /// One share per layer, `bytes` apart.
    device: B::DeviceBuffer,
    /// The same layout in pinned memory: what the copies read. A layer's
    /// part is written once per step, when the step is at the layer, so a
    /// copy of the step before has long run.
    staging: B::PinnedBuffer,
    bytes: u64,
}

/// The name `base` (what a device's slots book in the page-locked RAM all devices share, named
/// by the device's number) in `pinned`, or with ` #2`, ` #3`, ... behind it where another part
/// of the same device booked it first: the tests run several parts on one card (three devices
/// on two cards), and the pinned ledger refused the second part's tables by name.
fn pinned_name(pinned: &Ledger, base: String) -> String {
    let taken = |name: &str| pinned.entries().any(|(n, _)| n == name);
    if !taken(&base) {
        return base;
    }
    (2..).map(|k| format!("{base} #{k}")).find(|name| !taken(name)).unwrap_or(base)
}

impl<B: SlotMemory> Slots<B> {
    /// Allocates the pools (`(slot bytes, slots)` each, in the order of the
    /// store's plan for this device) and the tables of `n_layers` layers of
    /// `n_experts` experts, after reserving them in the ledgers: `vram` for
    /// this device, `pinned` for page-locked host memory. `peers` are the
    /// other devices of the model, which may write into the pools' memory
    /// while it is lent to a step's scratch. Of the pools' bytes, `now` have memory behind
    /// them at the start (`u64::MAX`: all), divided among the pools by their bytes, and only
    /// that much is reserved in `vram`: a pool in pieces takes the rest when the store may
    /// hold more, as the memory other models' tiers give back comes free (the pool of the
    /// process's expert tiers, `pool.rs`).
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        device: &B::Device,
        peers: &[B::Device],
        vram: &mut Ledger,
        pinned: &mut Ledger,
        pools: &[(u64, u32)],
        n_layers: usize,
        n_experts: u32,
        now: u64,
    ) -> Result<Self, StoreError> {
        let stream = B::Stream::new(device)?;
        let table_bytes = 4 * n_layers as u64 * u64::from(n_experts);
        vram.reserve("expert slot tables", table_bytes)?;
        pinned.reserve(
            pinned_name(
                pinned,
                format!("expert table entries {}{}", device.backend_name(), device.ordinal()),
            ),
            4 * ENTRY_RING as u64,
        )?;
        let tables = B::DeviceBuffer::new(device, table_bytes)?;
        // SAFETY: the whole buffer, on this stream's device.
        unsafe { stream.fill(tables.ptr(), 0xFF, table_bytes as usize)? };
        let mut buffers = Vec::with_capacity(pools.len());
        let total: u64 = pools.iter().map(|(stride, slots)| stride * u64::from(*slots)).sum();
        for (index, (stride, slots)) in pools.iter().enumerate() {
            let bytes = stride * u64::from(*slots);
            let share = match now >= total {
                true => u64::MAX,
                false => (u128::from(now) * u128::from(bytes) / u128::from(total.max(1))) as u64,
            };
            // The most the pool may take now is booked before the device is asked for it.
            let first = format!("expert slots {index} ({slots} of {stride} bytes)");
            let reserved = bytes.min(share);
            vram.reserve(first.clone(), reserved)?;
            let pool = B::pool(device, bytes.max(16), share, peers)?;
            let (piece, n) = B::pool_pieces(&pool);
            let mapped = match n {
                0 => bytes,
                n => (0..n)
                    .filter(|k| B::pool_mapped(&pool, *k))
                    .map(|k| piece.min(bytes.max(16).saturating_sub(k as u64 * piece)))
                    .sum::<u64>()
                    .min(bytes),
            };
            if mapped != reserved {
                vram.release(&first)?;
                let label = match mapped < bytes {
                    true => format!("{first}, {mapped} of their {bytes} bytes at the start"),
                    false => first,
                };
                vram.reserve(label, mapped)?;
            }
            buffers.push((pool, *stride));
        }
        stream.synchronize()?;
        Self {
            down: B::Stream::new(device)?,
            going_down: HashMap::new(),
            stream,
            pools: buffers,
            tables,
            n_experts,
            entries: B::PinnedBuffer::new(device, 4 * ENTRY_RING)?,
            next_entry: 0,
            marks: [VecDeque::new(), VecDeque::new()],
            spare: Vec::new(),
            next_mark: 0,
            passed: [0, 0],
            timer: UploadTimer::new(device)?,
            fence: B::Event::new(device)?,
            removed: false,
            shares: None,
            far: None,
            sent: [true, true],
        }
        .with_far_tables(vram, pinned)
    }

    /// Gives the layers tables of experts in RAM (32 bytes an expert of every layer, empty),
    /// after reserving them in the ledgers: the expert kernels read an expert of the RAM tier
    /// where it lies, over the link, where its record is published (#219, `far.rs`). The
    /// memory of the RAM tier is mapped for the device at its host addresses.
    fn with_far_tables(
        mut self,
        vram: &mut Ledger,
        pinned: &mut Ledger,
    ) -> Result<Self, StoreError> {
        let device = self.stream.device().clone();
        let n_layers = self.tables.len() / (4 * u64::from(self.n_experts));
        let bytes = n_layers * u64::from(self.n_experts) * FarExpert::BYTES;
        vram.reserve("expert tables in RAM", bytes)?;
        pinned.reserve(
            pinned_name(
                pinned,
                format!("expert tables in RAM {}{}", device.backend_name(), device.ordinal()),
            ),
            bytes + FarExpert::BYTES * FAR_RING as u64,
        )?;
        let table = B::DeviceBuffer::new(&device, bytes.max(16))?;
        // SAFETY: the whole buffer, on this stream's device.
        unsafe { self.stream.fill(table.ptr(), 0, bytes.max(16) as usize)? };
        let mut mirror = B::PinnedBuffer::new(&device, bytes.max(16) as usize)?;
        // SAFETY: the whole of the pinned buffer, which nothing reads yet.
        unsafe { std::ptr::write_bytes(mirror.as_mut_ptr(), 0, bytes.max(16) as usize) };
        self.stream.synchronize()?;
        self.far = Some(FarTables {
            device: table,
            mirror,
            dirty: None,
            ring: B::PinnedBuffer::new(&device, FarExpert::BYTES as usize * FAR_RING)?,
            next: 0,
        });
        Ok(self)
    }

    /// The table of experts in RAM of `layer`, for the expert kernels: its records are
    /// published only where the store has the device read its misses there.
    pub fn far(&self, layer: usize) -> Option<DevicePtr> {
        let stride = u64::from(self.n_experts) * FarExpert::BYTES;
        self.far.as_ref().map(|far| far.device.ptr().offset(layer as u64 * stride))
    }

    /// Writes `record` into the pinned copy of the tables (record `at`).
    fn far_mirror(&mut self, at: usize, record: FarExpert) -> Result<(), StoreError> {
        let far = self.far.as_mut().ok_or_else(|| {
            StoreError::Plan("a record in RAM for a device that reads none there".into())
        })?;
        let bytes = record.to_bytes();
        // SAFETY: `at` is a record of the tables (the store's layer and expert), inside the
        // pinned copy; a copy that may still read it reads either value, see `flush_far`.
        unsafe {
            std::ptr::copy_nonoverlapping(
                bytes.as_ptr(),
                far.mirror.as_mut_ptr().add(at * FarExpert::BYTES as usize),
                bytes.len(),
            );
        }
        far.dirty = Some(far.dirty.map_or((at, at + 1), |(a, b)| (a.min(at), b.max(at + 1))));
        Ok(())
    }

    /// Gives every layer a host share of `share_bytes` bytes
    /// (`ExpertShape::host_share_bytes` for the most rows of a step), after
    /// reserving them in the ledgers: the device's memory and the pinned
    /// copy the host writes. Without shares the device can only be streamed
    /// to.
    pub fn add_host_shares(
        &mut self,
        vram: &mut Ledger,
        pinned: &mut Ledger,
        share_bytes: u64,
    ) -> Result<(), StoreError> {
        let device = self.stream.device();
        let n_layers = self.tables.len() / (4 * u64::from(self.n_experts));
        let bytes = share_bytes.next_multiple_of(16);
        let total = n_layers * bytes;
        vram.reserve("expert host shares", total)?;
        let name = pinned_name(
            pinned,
            format!("expert host shares {}{}", device.backend_name(), device.ordinal()),
        );
        pinned.reserve(name, total)?;
        let buffer = B::DeviceBuffer::new(device, total.max(16))?;
        // SAFETY: the whole buffer, on this stream's device.
        unsafe { self.stream.fill(buffer.ptr(), 0, total as usize)? };
        self.stream.synchronize()?;
        self.shares = Some(Shares {
            reply: B::Stream::new(device)?,
            device: buffer,
            staging: B::PinnedBuffer::new(device, total.max(16) as usize)?,
            bytes,
        });
        Ok(())
    }

    /// The host share of `layer`, for the expert kernels; `None` when the
    /// device has none.
    pub fn host_share(&self, layer: usize) -> Option<DevicePtr> {
        self.shares.as_ref().map(|s| s.device.ptr().offset(layer as u64 * s.bytes))
    }

    /// Where pool `pool` starts, and the bytes from one slot to the next.
    pub fn pool(&self, pool: usize) -> (DevicePtr, u64) {
        (B::pool_ptr(&self.pools[pool].0), self.pools[pool].1)
    }

    /// The slot table of `layer`: what the expert kernels take.
    pub fn table(&self, layer: usize) -> DevicePtr {
        self.tables.ptr().offset(4 * layer as u64 * u64::from(self.n_experts))
    }

    /// Makes work enqueued on `stream` after this call wait until the device
    /// has removed every table entry whose removal was enqueued so far. A
    /// step's stream calls it before its first expert kernel: what the store
    /// evicted between the steps is then gone from the tables before a
    /// router can find it. The same for the moves of experts between slots, which
    /// [`SlotDevice::order`] follows: the host gives a step of many rows the addresses of the new
    /// slots. Copies that were enqueued after the last removal or move are not waited for.
    pub fn fence(&mut self, stream: &B::Stream) -> Result<(), StoreError> {
        if self.removed {
            stream.wait_event(&self.fence)?;
        }
        Ok(())
    }

    /// Makes work enqueued on `stream` after this call wait until the device has run every
    /// upload, table entry, claim and sum enqueued so far on the upload stream and the stream
    /// of replies: what a step waits for before it enqueues the experts of a layer whose
    /// misses the store has handed over ([`ExpertStore::misses_handed`](super::ExpertStore::misses_handed)),
    /// on a device whose kernels cannot wait for them (#214). Copies down are not waited for.
    /// `stream` is always the same one, the step's: where the steps keep to it
    /// (`ares_gpu::Device::splits_on_one_stream`), it waits only for a stream that got work
    /// since the last call.
    pub fn hand_over(&mut self, stream: &B::Stream) -> Result<(), StoreError> {
        let always = !self.stream.device().splits_on_one_stream();
        if always || self.sent[0] {
            let uploads = self.event()?;
            uploads.record(&self.stream)?;
            stream.wait_event(&uploads)?;
            self.spare.push(uploads);
            // Only behind the wait: after an error the next call waits again.
            self.sent[0] = false;
        }
        if let Some(shares) = self.shares.as_ref().filter(|_| always || self.sent[1]) {
            let replies = match self.spare.pop() {
                Some(event) => event,
                None => B::Event::new(self.stream.device())?,
            };
            replies.record(&shares.reply)?;
            stream.wait_event(&replies)?;
            self.spare.push(replies);
            self.sent[1] = false;
        }
        Ok(())
    }

    fn slot_ptr(&self, pool: usize, slot: u32, offset: u64) -> DevicePtr {
        let (base, stride) = self.pool(pool);
        base.offset(u64::from(slot) * stride + offset)
    }

    /// A cell of the ring of table entries that holds `slot`, for a copy
    /// enqueued next on either stream.
    fn entry_cell(&mut self, slot: i32) -> Result<*const u8, StoreError> {
        if self.next_entry == ENTRY_RING {
            // Every cell has a copy that may not have run yet.
            self.stream.synchronize()?;
            self.down.synchronize()?;
            self.next_entry = 0;
        }
        // SAFETY: the cell is inside the pinned ring, and no enqueued copy
        // reads it any more (the ring was waited for when it wrapped).
        let cell = unsafe { self.entries.as_mut_ptr().add(4 * self.next_entry) };
        self.next_entry += 1;
        // SAFETY: as above; a pinned allocation is aligned for i32.
        unsafe { cell.cast::<i32>().write(slot) };
        Ok(cell.cast_const())
    }

    fn event(&mut self) -> Result<B::Event, StoreError> {
        match self.spare.pop() {
            Some(event) => Ok(event),
            None => Ok(B::Event::new(self.stream.device())?),
        }
    }
}

impl<B: SlotMemory> SlotDevice for Slots<B> {
    unsafe fn upload(
        &mut self,
        pool: usize,
        slot: u32,
        offset: u64,
        src: *const u8,
        len: usize,
    ) -> Result<(), StoreError> {
        if let Some(event) = self.going_down.remove(&(pool, slot)) {
            // The slot's old content first.
            self.stream.wait_event(&event)?;
            self.spare.push(event);
        }
        self.timer.before_copy(&self.stream, len as u64)?;
        self.sent[0] = true;
        // SAFETY: the slot is inside the pool (the store's plan sized it) and
        // the source is the caller's guarantee.
        unsafe { self.stream.copy_from_host(self.slot_ptr(pool, slot, offset), src, len)? };
        Ok(())
    }

    unsafe fn download(
        &mut self,
        pool: usize,
        slot: u32,
        offset: u64,
        dst: *mut u8,
        len: usize,
    ) -> Result<(), StoreError> {
        // SAFETY: as in `upload`.
        unsafe { self.down.copy_to_host(dst, self.slot_ptr(pool, slot, offset), len)? };
        let event = match self.going_down.remove(&(pool, slot)) {
            Some(event) => event,
            None => self.event()?,
        };
        event.record(&self.down)?;
        self.going_down.insert((pool, slot), event);
        Ok(())
    }

    fn adopt(
        &mut self,
        from_pool: usize,
        from: u32,
        pool: usize,
        slot: u32,
        parts: &[(u64, usize)],
        layer: usize,
        expert: u32,
    ) -> Result<(), StoreError> {
        for (offset, len) in parts {
            let src = self.slot_ptr(from_pool, from, *offset);
            let dst = self.slot_ptr(pool, slot, *offset);
            // SAFETY: both slots are inside their pools (the store's plan
            // sized them), which are different buffers of this device.
            unsafe { self.down.copy(dst, src, *len)? };
        }
        let cell = self.entry_cell(slot as i32)?;
        let entry = self.table(layer).offset(4 * u64::from(expert));
        // SAFETY: the entry is inside the tables, the cell stays unchanged
        // until the ring wraps.
        unsafe { self.down.copy_from_host(entry, cell, 4)? };
        // An upload into the slot waits for all of this, as for a copy down.
        let event = match self.going_down.remove(&(pool, slot)) {
            Some(event) => event,
            None => self.event()?,
        };
        event.record(&self.down)?;
        self.going_down.insert((pool, slot), event);
        Ok(())
    }

    fn set_entry(&mut self, layer: usize, expert: u32, slot: i32) -> Result<(), StoreError> {
        let cell = self.entry_cell(slot)?;
        let entry = self.table(layer).offset(4 * u64::from(expert));
        // SAFETY: the entry is inside the tables, the cell stays unchanged
        // until the ring wraps.
        unsafe { self.stream.copy_from_host(entry, cell, 4)? };
        self.sent[0] = true;
        if slot < 0 {
            // What `fence` waits for: the last removal.
            self.fence.record(&self.stream)?;
            self.removed = true;
        }
        Ok(())
    }

    fn publish(
        &mut self,
        layer: usize,
        expert: u32,
        record: FarExpert,
        now: bool,
    ) -> Result<(), StoreError> {
        let at = layer * self.n_experts as usize + expert as usize;
        self.far_mirror(at, record)?;
        if !now {
            return Ok(());
        }
        if self.far.as_ref().is_some_and(|far| far.next == FAR_RING) {
            // Every record of the ring has a copy that may not have run yet.
            self.stream.synchronize()?;
            if let Some(far) = self.far.as_mut() {
                far.next = 0;
            }
        }
        let Some(far) = self.far.as_mut() else { return Ok(()) };
        let cell = far.next;
        far.next += 1;
        let bytes = record.to_bytes();
        let target = far.device.ptr().offset(at as u64 * FarExpert::BYTES);
        // SAFETY: the cell is inside the pinned ring and no enqueued copy reads it any more
        // (the ring was waited for when it wrapped); the record is inside the tables. `up` and
        // `down` go first, `gate` behind them: a kernel that sees `gate` reads the others.
        unsafe {
            let src = far.ring.as_mut_ptr().add(cell * FarExpert::BYTES as usize);
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), src, bytes.len());
            let rest = FarExpert::REST_OFFSET;
            self.stream.copy_from_host(target.offset(rest), src.add(rest as usize), 16)?;
            self.stream.copy_from_host(target, src, 8)?;
        }
        self.sent[0] = true;
        Ok(())
    }

    fn withdraw(&mut self, layer: usize, expert: u32) -> Result<(), StoreError> {
        let at = layer * self.n_experts as usize + expert as usize;
        self.far_mirror(at, FarExpert::default())
    }

    fn flush_far(&mut self) -> Result<(), StoreError> {
        let Some(far) = self.far.as_mut() else { return Ok(()) };
        let Some((first, end)) = far.dirty.take() else { return Ok(()) };
        let size = FarExpert::BYTES as usize;
        // SAFETY: the range is inside both copies of the tables. The pinned copy may be written
        // again before the copy runs: a record published at once later, which the copy then
        // takes a step early, or one withdrawn at the next flush, which copies it again; no
        // kernel runs between the steps, and the next step's expert kernels wait for this copy
        // (`fence`).
        unsafe {
            self.stream.copy_from_host(
                far.device.ptr().offset((first * size) as u64),
                far.mirror.as_ptr().add(first * size),
                (end - first) * size,
            )?;
        }
        self.sent[0] = true;
        // What `fence` waits for: the records withdrawn with it.
        self.fence.record(&self.stream)?;
        self.removed = true;
        Ok(())
    }

    fn mark(&mut self, down: bool) -> Result<u64, StoreError> {
        if !down {
            self.timer.after_upload(&self.stream)?;
        }
        let event = self.event()?;
        event.record(if down { &self.down } else { &self.stream })?;
        self.next_mark += 1;
        let id = self.next_mark * 2 + u64::from(down);
        self.marks[usize::from(down)].push_back((id, event));
        Ok(id)
    }

    fn passed(&mut self, mark: u64) -> Result<bool, StoreError> {
        let queue = (mark & 1) as usize;
        while let Some((id, event)) = self.marks[queue].front() {
            if !event.is_done()? {
                break;
            }
            self.passed[queue] = *id;
            if let Some((_, event)) = self.marks[queue].pop_front() {
                self.spare.push(event);
            }
        }
        Ok(mark <= self.passed[queue])
    }

    fn uploaded(&mut self) -> Result<Option<(Duration, u64)>, StoreError> {
        self.timer.take()
    }

    fn claim(&mut self, layer: usize, token: u32, groups: &[u32]) -> Result<(), StoreError> {
        let Some(shares) = self.shares.as_mut() else {
            return Err(StoreError::Plan("a claim on a device without host shares".into()));
        };
        let Some(words) = groups.iter().max().map(|g| *g as usize + 1) else { return Ok(()) };
        if words > HostShare::MAX_GROUPS as usize {
            return Err(StoreError::Plan(format!("a claim of group {} of a record", words - 1)));
        }
        let at = layer * shares.bytes as usize;
        // SAFETY: the claim words of this layer are inside the pinned copy
        // and inside the share, and no enqueued copy reads them any more
        // (they were last written a step ago).
        unsafe {
            let cells = shares.staging.as_mut_ptr().add(at).cast::<u32>();
            for word in 0..words {
                cells.add(word).write(0);
            }
            for group in groups {
                cells.add(*group as usize).write(HostShare::mark(token));
            }
            shares.reply.copy_from_host(
                shares.device.ptr().offset(at as u64),
                cells.cast::<u8>().cast_const(),
                4 * words,
            )?;
        }
        self.sent[1] = true;
        Ok(())
    }

    fn order(&mut self) -> Result<(), StoreError> {
        let event = self.event()?;
        event.record(&self.down)?;
        self.stream.wait_event(&event)?;
        // What the stream waits for, the step waits for with it.
        self.sent[0] = true;
        self.spare.push(event);
        // What `fence` waits for: the moves, whose entries the kernels of a step read, and whose slots the
        // host names to a step of many rows as soon as they are enqueued.
        self.fence.record(&self.stream)?;
        self.removed = true;
        Ok(())
    }

    fn order_moves(&mut self) -> Result<(), StoreError> {
        let event = self.event()?;
        event.record(&self.stream)?;
        self.down.wait_event(&event)?;
        self.spare.push(event);
        Ok(())
    }

    fn pieces(&self, pool: usize) -> (u64, usize) {
        B::pool_pieces(&self.pools[pool].0)
    }

    fn give_piece(&mut self, pool: usize, piece: usize) {
        B::give_pool_piece(&mut self.pools[pool].0, piece);
    }

    fn take_piece(&mut self, pool: usize, piece: usize) -> Result<bool, StoreError> {
        B::take_pool_piece(&mut self.pools[pool].0, piece)
    }

    fn piece_mapped(&self, pool: usize, piece: usize) -> bool {
        B::pool_mapped(&self.pools[pool].0, piece)
    }

    fn deliver(&mut self, layer: usize, token: u32, sums: &[f32]) -> Result<(), StoreError> {
        let Some(shares) = self.shares.as_mut() else {
            return Err(StoreError::Plan("sums for a device without host shares".into()));
        };
        let len = size_of_val(sums);
        if HostShare::SUM_OFFSET + len as u64 > shares.bytes {
            return Err(StoreError::Plan(format!("{} sums do not fit a host share", sums.len())));
        }
        let at = layer * shares.bytes as usize;
        // SAFETY: the sums and the mark of this layer are inside the pinned
        // copy and inside the share; as in `claim`, nothing reads them now.
        unsafe {
            let base = shares.staging.as_mut_ptr().add(at);
            let staged = base.add(HostShare::SUM_OFFSET as usize);
            std::ptr::copy_nonoverlapping(sums.as_ptr().cast::<u8>(), staged, len);
            let done = base.add(HostShare::DONE_OFFSET as usize);
            done.cast::<u32>().write(HostShare::mark(token));
            let share = shares.device.ptr().offset(at as u64);
            // The sums first, then their mark: the kernels read the sums
            // once they see the mark.
            shares.reply.copy_from_host(share.offset(HostShare::SUM_OFFSET), staged, len)?;
            shares.reply.copy_from_host(share.offset(HostShare::DONE_OFFSET), done, 4)?;
        }
        self.sent[1] = true;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Two parts of the expert store on one device (the tests' three devices on two cards) book
    /// their page-locked tables under names of their own; the first keeps the plain name.
    #[test]
    fn two_parts_on_one_device_book_their_pinned_tables_apart() {
        let mut pinned = Ledger::new("pinned RAM", 1 << 20);
        for want in ["expert table entries CUDA0", "expert table entries CUDA0 #2"] {
            let name = pinned_name(&pinned, "expert table entries CUDA0".to_owned());
            assert_eq!(name, want);
            pinned.reserve(name, 64).unwrap();
        }
        let third = pinned_name(&pinned, "expert table entries CUDA0".to_owned());
        assert_eq!(third, "expert table entries CUDA0 #3");
        assert_eq!(
            pinned_name(&pinned, "expert table entries CUDA1".to_owned()),
            "expert table entries CUDA1"
        );
    }
}
