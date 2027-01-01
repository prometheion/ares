//! Several devices working on one step: the counterpart of the CUDA layer's `mesh` module,
//! as far as Vulkan is built for it.
//!
//! A [`Mesh`] is the devices of a layer split and the route their hand-overs take; [`Lane`] is
//! the hand-over of activations from the device that holds one range of layers to the one that
//! holds the next. There is no tensor split here (CUDA's sum of partial results over devices)
//! and no direct route into another device's video memory: the server refuses both on Vulkan
//! (#42, 2027-01-01), and the code that built them is gone.
//!
//! A lane is built so that the host does not wait inside a step: everything is enqueued on the
//! devices' streams and the order between devices is kept on the devices themselves (the
//! [`Route::Staged`] route is the exception, see below). What differs from CUDA is how little
//! Vulkan lets two logical devices share.
//!
//! # What the routes are, and what they need
//!
//! A mesh picks the best route that **works**, by building each in turn and running a real
//! exchange over it when the mesh is made: that a Vulkan call succeeds does not say that the data
//! arrives, and nothing here depends on a device's name.
//!
//! - [`Route::Host`]: both devices import the same page-locked host pages
//!   (`VK_EXT_external_memory_host`) and exchange data through them. Needs nothing but that
//!   extension and shared timeline semaphores (`VK_KHR_external_semaphore_fd`), which every
//!   desktop driver of the last years has. A device that takes no host pages
//!   ([`Device::host_rule`]: AMD's drivers, #438) leaves the route out, and the mesh falls to
//!   the next.
//! - [`Route::Staged`]: each device has its own host-visible buffer and the **host** copies
//!   between them, waiting for the devices inside every receive. Works everywhere; it is the
//!   safety net, not a route to run a model on.
//!
//! # What was measured on the development machine
//!
//! RTX 4070 (PCIe 4.0 x16) + RTX 3060 (PCIe 3.0 x4), driver 615.78.08, patched for
//! peer-to-peer in CUDA (see `docs/dev/architecture/devices.md`, "Several devices"). This is
//! why there is no route into another device's video memory:
//!
//! - Memory exported as `OPAQUE_FD` by one card is imported without error by the other, but it
//!   is not the same memory: writes through the import never reach the owner. The cards have
//!   different `deviceUUID`s, for which the specification says the import is invalid; the driver
//!   does not refuse it. (Two logical devices of one GPU do share memory this way.)
//! - `DMA_BUF`: exporting works, but the importing card reports no memory type it can place the
//!   dma-buf in. Importing the other card's video memory through the PCI aperture as host memory
//!   is refused with `ERROR_OUT_OF_DEVICE_MEMORY`.
//! - Host pages imported by both cards work in every direction: kernels and the copy engine of
//!   either card write them and read them. A kernel that polls host memory while someone else
//!   writes it never sees the write (16 million polls, with a `volatile` load, an `atomicAdd`
//!   or an `atomicLoad`, on either card): the GPU keeps the line in its cache. So the order on
//!   the host route is kept by semaphores, and no flag or push kernel is built on host pages.
//! - A timeline semaphore exported by one card and imported by the other works: the order is
//!   kept on the devices.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, Weak};
use std::time::{Duration, Instant};

use crate::device::Device;
use crate::error::{Error, Result};
use crate::memory::{DeviceBuffer, DevicePtr, HostPages, StagingBuffer};
use crate::stream::{Event, Stream, StreamInner};
use crate::timeline::SharedTimeline;

/// How parcels travel between devices.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Route {
    /// Through host pages that all devices import.
    Host,
    /// Through host buffers of the devices that the host copies between,
    /// waiting inside the receive.
    Staged,
}

/// Memory that every device of a group addresses, each by its own address.
struct Shared {
    /// The start of the memory as device `i` sees it.
    views: Vec<DevicePtr>,
    _buffers: Vec<DeviceBuffer>,
    _pages: Arc<HostPages>,
}

impl std::fmt::Debug for Shared {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Shared").field("devices", &self.views.len()).finish()
    }
}

impl Shared {
    /// `bytes` of host pages, imported by every device.
    fn host(devices: &[Device], bytes: u64) -> Result<Self> {
        let refs: Vec<&Device> = devices.iter().collect();
        let pages = Arc::new(HostPages::new(&refs, bytes as usize)?);
        let mut views = Vec::new();
        let mut buffers = Vec::new();
        for device in devices {
            let buffer = DeviceBuffer::import_host(device, &pages)?;
            views.push(buffer.ptr());
            buffers.push(buffer);
        }
        Ok(Self { views, _buffers: buffers, _pages: pages })
    }
}

/// A host buffer that only the devices' copies and the host's `memcpy` touch.
struct Staging {
    buffer: StagingBuffer,
    ptr: *mut u8,
}

// SAFETY: the pointer addresses memory owned by `buffer`; it is only used for
// `memcpy` while no device copy is in flight on the bytes it touches.
unsafe impl Send for Staging {}
// SAFETY: as above.
unsafe impl Sync for Staging {}

impl Staging {
    fn new(device: &Device, len: usize) -> Result<Self> {
        let mut buffer = StagingBuffer::new(device, len)?;
        let ptr = buffer.as_mut_ptr();
        Ok(Self { buffer, ptr })
    }
}

/// A group of devices that hand parcels over to each other.
pub struct Mesh {
    devices: Vec<Device>,
    route: Route,
    /// Routes that were tried before the one this mesh has, and why they were
    /// not taken.
    rejected: Vec<(Route, String)>,
}

impl std::fmt::Debug for Mesh {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Mesh")
            .field("devices", &self.devices.iter().map(Device::ordinal).collect::<Vec<_>>())
            .field("route", &self.route)
            .finish()
    }
}

impl Mesh {
    /// A mesh over `devices` on the fastest route that works: every route is tried from the
    /// best down, and a real exchange verifies it (see [`Mesh::rejected`] for what failed).
    pub fn new(devices: &[Device]) -> Result<Self> {
        let mut rejected = Vec::new();
        for route in [Route::Host, Route::Staged] {
            match Self::build(devices, route) {
                Ok(mut mesh) => {
                    mesh.rejected = rejected;
                    return Ok(mesh);
                }
                // A request that can never work, whatever the route.
                Err(error @ Error::Invalid { .. }) => return Err(error),
                Err(error) => rejected.push((route, error.to_string())),
            }
        }
        // The staged route needs nothing but host memory; if it failed, so does
        // everything else.
        Err(Error::invalid(
            "mesh",
            format!("no route works: {}", rejected.last().map_or("", |(_, why)| why.as_str())),
        ))
    }

    /// A mesh on a given route. Fails when the route does not work on these
    /// devices.
    pub fn with_route(devices: &[Device], route: Route) -> Result<Self> {
        Self::build(devices, route)
    }

    fn build(devices: &[Device], route: Route) -> Result<Self> {
        if devices.is_empty() {
            return Err(Error::invalid("mesh", "a mesh needs a device"));
        }
        for (i, a) in devices.iter().enumerate() {
            if devices[..i].iter().any(|b| a.same_device(b)) {
                return Err(Error::invalid("mesh", "the same device is in the mesh twice"));
            }
        }
        let mesh = Self {
            devices: devices.to_vec(),
            route: if devices.len() == 1 { Route::Staged } else { route },
            rejected: Vec::new(),
        };
        if devices.len() == 1 {
            return Ok(mesh);
        }
        // The host route imports the lanes' pages into every device; one that takes no host
        // pages (AMD's drivers, #438) leaves it out, whoever asks for the route.
        if route == Route::Host
            && let Some(refuses) = devices.iter().find(|d| !d.imports_host_pages())
        {
            return Err(Error::Unsupported {
                device: refuses.info().name.clone(),
                reason: format!("it takes no host pages in place: {}", refuses.host_rule()),
            });
        }
        // Counters first: they are the cheaper test of whether devices can share anything at
        // all, and a value set by one device must be seen by the other before the rest is
        // worth building.
        if route == Route::Host {
            check_timelines_carry(devices)?;
        }
        mesh.verify()?;
        Ok(mesh)
    }

    /// Hands real parcels over a lane from each device to its neighbour and back, and compares
    /// what arrives with what was sent: a call that succeeds does not say that the data
    /// arrives. There are more parcels than slots, so that a slot is used again. Nothing here
    /// blocks for longer than a few seconds.
    fn verify(&self) -> Result<()> {
        for first in 0..self.devices.len() - 1 {
            self.exchange(first, first + 1)?;
            self.exchange(first + 1, first)?;
        }
        Ok(())
    }

    /// Three parcels of [`Mesh::verify`] from device `from` to device `to`.
    fn exchange(&self, from: usize, to: usize) -> Result<()> {
        const VALUES: u32 = 4096;
        const SLOTS: u32 = 2;
        const PARCELS: u32 = 3;
        let lane = Lane::new(self, from, to, SLOTS, VALUES)?;
        let (sender, receiver) =
            (Stream::new(&self.devices[from])?, Stream::new(&self.devices[to])?);
        let bytes = u64::from(VALUES) * 4;
        // A parcel's values are its number and its place, exact in f32.
        let parcel_values = |n: u32| -> Vec<u8> {
            (0..VALUES).flat_map(|i| (((n + 1) * 10_000 + i) as f32).to_le_bytes()).collect()
        };
        let (mut sources, mut sinks) = (Vec::new(), Vec::new());
        for n in 0..PARCELS {
            let source = DeviceBuffer::new(&self.devices[from], bytes)?;
            source.write(0, &parcel_values(n))?;
            sources.push(source);
            sinks.push(DeviceBuffer::new(&self.devices[to], bytes)?);
        }
        for n in 0..PARCELS as usize {
            // SAFETY: whole buffers of `VALUES` values on the streams' devices, alive until the
            // streams are idle (below).
            unsafe {
                let parcel = lane.send_f32(&sender, sources[n].ptr(), VALUES)?;
                sender.flush()?;
                let arrived = lane.receive(&receiver, &parcel)?;
                receiver.copy(sinks[n].ptr(), arrived, bytes as usize)?;
                lane.release(&receiver, parcel)?;
            }
        }
        sender.flush()?;
        receiver.flush()?;
        let deadline = Instant::now() + Duration::from_secs(10);
        for stream in [&sender, &receiver] {
            while !stream.is_idle()? {
                if Instant::now() > deadline {
                    return Err(self.failed(
                        "the devices did not finish a test exchange within ten seconds".into(),
                    ));
                }
                std::thread::yield_now();
            }
        }
        for (n, sink) in sinks.iter().enumerate() {
            let mut got = vec![0u8; bytes as usize];
            sink.read(0, &mut got)?;
            if got != parcel_values(n as u32) {
                return Err(self.failed(format!(
                    "a test parcel ({} to {}) did not arrive as it was sent",
                    self.devices[from].info().name,
                    self.devices[to].info().name
                )));
            }
        }
        Ok(())
    }

    /// A route that does not work: not a mistake of the caller.
    fn failed(&self, reason: String) -> Error {
        let names: Vec<&str> = self.devices.iter().map(|d| d.info().name.as_str()).collect();
        Error::Unsupported { device: names.join(" and "), reason }
    }

    /// The route the mesh takes.
    pub fn route(&self) -> Route {
        self.route
    }

    /// The routes that were tried and did not work, with the reason: what the
    /// driver refused, or what the test exchange got wrong.
    pub fn rejected(&self) -> &[(Route, String)] {
        &self.rejected
    }

    /// The devices of the mesh, in the order the mesh was made with.
    pub fn devices(&self) -> impl Iterator<Item = &Device> {
        self.devices.iter()
    }
}

/// Fails unless a value that one device sets on a shared counter is seen by
/// the other devices, which the copy path is built on.
fn check_timelines_carry(devices: &[Device]) -> Result<()> {
    let timeline = SharedTimeline::new(devices)?;
    let stream = Stream::new(&devices[0])?;
    timeline.signal(&stream, 1)?;
    let deadline = Instant::now() + Duration::from_secs(2);
    for device in &devices[1..] {
        while timeline.value(device)? < 1 {
            if Instant::now() > deadline {
                return Err(Error::Unsupported {
                    device: device.info().name.clone(),
                    reason: "a value set on a shared semaphore by another device is not seen"
                        .into(),
                });
            }
            std::thread::yield_now();
        }
    }
    Ok(())
}

/// A one-way path for activations from one device to another: what a layer
/// split needs at each boundary between devices.
///
/// The sender does not wait for the receiver. It writes each parcel into the
/// next slot of a small ring on the receiver's side and goes on with its
/// next step, so both devices stay busy as long as there is independent work
/// (the chunks of a prompt, the rows of several sequences): this is what makes
/// a layer split a pipeline and not a relay. The sender is held back, on the
/// device, only when it is a whole ring ahead of the receiver.
///
/// The ring is the only memory a lane costs: `slots * max_values` f32 on the
/// receiver, plus the same in host memory.
///
/// On [`Route::Staged`] the receiving side waits for the sender inside
/// [`Lane::receive`] (the host copies the parcel), so the sender's work up to
/// the parcel must be able to run without the host enqueuing more.
pub struct Lane {
    from: Device,
    to: Device,
    route: Route,
    max_values: u32,
    slots: u32,
    /// Where parcels land on the receiver.
    inbox: DeviceBuffer,
    /// `Host`: the zone the sender writes into and the counters.
    link: Option<LaneLink>,
    /// `Staged`: the host buffers and the events.
    stage: Option<LaneStage>,
    sent_count: AtomicU64,
    released_count: AtomicU64,
    /// The stream of the last send, to link with the receiver's.
    sender: Mutex<Option<Weak<StreamInner>>>,
}

struct LaneLink {
    /// One ring of parcels: the sender's address is index 0, the receiver's 1.
    zone: Shared,
    /// Set by the sender to the number of parcels sent.
    sent: SharedTimeline,
    /// Set by the receiver to the number of parcels released.
    consumed: SharedTimeline,
}

struct LaneStage {
    out: Staging,
    inn: Staging,
    /// Per slot, on the sender: the parcel has left.
    sent: Vec<Event>,
    /// Per slot, on the receiver: the parcel has been read.
    consumed: Vec<Event>,
}

impl std::fmt::Debug for Lane {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Lane")
            .field("from", &self.from.ordinal())
            .field("to", &self.to.ordinal())
            .field("route", &self.route)
            .field("slots", &self.slots)
            .finish()
    }
}

/// A parcel on its way through a [`Lane`]. It must be received and then
/// released, in the order the parcels were sent.
#[derive(Debug)]
#[must_use = "a parcel that is not released blocks its slot of the lane"]
pub struct Parcel {
    sequence: u64,
    slot: u32,
    n: u32,
}

impl Parcel {
    /// The number of f32 values in the parcel.
    pub fn len(&self) -> u32 {
        self.n
    }

    /// Whether the parcel holds no values.
    pub fn is_empty(&self) -> bool {
        self.n == 0
    }
}

impl Lane {
    /// A lane from device `from` to device `to` of `mesh` (indices in the
    /// order the mesh was built with), with a ring of `slots` parcels of up
    /// to `max_values` f32 values. It uses the mesh's route.
    pub fn new(mesh: &Mesh, from: usize, to: usize, slots: u32, max_values: u32) -> Result<Self> {
        let count = mesh.devices.len();
        if from >= count || to >= count || from == to || slots == 0 || max_values == 0 {
            return Err(Error::invalid(
                "lane",
                format!(
                    "from {from} to {to} of {count} devices, {slots} slots of {max_values} values"
                ),
            ));
        }
        let (a, b) = (mesh.devices[from].clone(), mesh.devices[to].clone());
        let slot_bytes = u64::from(max_values) * 4;
        let ring = slot_bytes * u64::from(slots);
        let pair = [a.clone(), b.clone()];
        let inbox = DeviceBuffer::new(&b, ring)?;
        let mut lane = Self {
            from: a,
            to: b,
            route: mesh.route,
            max_values,
            slots,
            inbox,
            link: None,
            stage: None,
            sent_count: AtomicU64::new(0),
            released_count: AtomicU64::new(0),
            sender: Mutex::new(None),
        };
        match mesh.route {
            Route::Host => {
                lane.link = Some(LaneLink {
                    zone: Shared::host(&pair, ring)?,
                    sent: SharedTimeline::new(&pair)?,
                    consumed: SharedTimeline::new(&pair)?,
                });
            }
            Route::Staged => {
                lane.stage = Some(LaneStage {
                    out: Staging::new(&lane.from, ring as usize)?,
                    inn: Staging::new(&lane.to, ring as usize)?,
                    sent: (0..slots).map(|_| Event::new(&lane.from)).collect::<Result<_>>()?,
                    consumed: (0..slots).map(|_| Event::new(&lane.to)).collect::<Result<_>>()?,
                });
            }
        }
        Ok(lane)
    }

    /// The bytes of device memory the ring takes, on the receiving device.
    pub fn device_bytes(&self) -> u64 {
        u64::from(self.slots) * self.slot_bytes()
    }

    /// The number of parcels the ring holds.
    pub fn slots(&self) -> u32 {
        self.slots
    }

    fn slot_bytes(&self) -> u64 {
        u64::from(self.max_values) * 4
    }

    /// Where a slot is on the receiver.
    fn received_at(&self, slot: u32) -> DevicePtr {
        let offset = u64::from(slot) * self.slot_bytes();
        self.inbox.ptr().offset(offset)
    }

    /// Enqueues, on the sender's stream, sending `n` f32 values at `src`.
    /// The sender's stream goes on without waiting for the receiver, unless
    /// the slot's previous parcel has not been read yet.
    ///
    /// Fails, with nothing enqueued, when `slots` parcels are sent and not
    /// yet released: the caller enqueues the receiving side of earlier
    /// parcels first.
    ///
    /// # Safety
    ///
    /// `sender` must be a stream of the lane's sending device and `src` must
    /// address `n` f32 values on it, alive until the enqueued work has run.
    /// All calls on one lane must come from one thread at a time, but for a [`Lane::receive`],
    /// which may run beside the sends of later parcels (it touches its own slot alone).
    pub unsafe fn send_f32(&self, sender: &Stream, src: DevicePtr, n: u32) -> Result<Parcel> {
        if n > self.max_values {
            return Err(Error::invalid(
                "lane",
                format!("{n} values; the lane was sized for {}", self.max_values),
            ));
        }
        if !sender.device().same_device(&self.from) {
            return Err(Error::invalid("lane", "the stream is not on the sending device"));
        }
        let sequence = self.sent_count.load(Ordering::Relaxed);
        let in_flight = sequence - self.released_count.load(Ordering::Relaxed);
        if in_flight >= u64::from(self.slots) {
            return Err(Error::invalid(
                "lane",
                format!("all {} slots hold parcels that are not released yet", self.slots),
            ));
        }
        let slot = (sequence % u64::from(self.slots)) as u32;
        let bytes = n as usize * 4;
        *self.sender.lock().unwrap_or_else(std::sync::PoisonError::into_inner) =
            Some(sender.weak());
        if let Some(link) = &self.link {
            // The slot's previous parcel must have been released. Its release
            // was enqueued before this call (checked above).
            if sequence >= u64::from(self.slots) {
                link.consumed.wait(sender, sequence - u64::from(self.slots) + 1)?;
            }
            let at = link.zone.views[0].offset(u64::from(slot) * self.slot_bytes());
            // SAFETY: the slot is a region of `max_values >= n` values of the
            // zone, part of a live buffer of the sender; `src` is the caller's
            // guarantee.
            unsafe { sender.copy(at, src, bytes)? };
            link.sent.signal(sender, sequence + 1)?;
        } else {
            let stage = self.stage.as_ref().expect("a staged lane has buffers");
            let at = slot as usize * self.slot_bytes() as usize;
            // SAFETY: the slot of the host buffer is not read by the host
            // until the sent event has happened; `src` is the caller's guarantee.
            unsafe { sender.copy_to_staging(&stage.out.buffer, at, src, bytes)? };
            stage.sent[slot as usize].record(sender)?;
        }
        self.sent_count.store(sequence + 1, Ordering::Relaxed);
        Ok(Parcel { sequence, slot, n })
    }

    /// Enqueues, on the receiver's stream, waiting for `parcel`, and returns
    /// where its values are on the receiving device. Work enqueued on that
    /// stream afterwards can read them there until the parcel is released.
    ///
    /// # Safety
    ///
    /// `receiver` must be a stream of the lane's receiving device, and
    /// `parcel` must come from this lane.
    pub unsafe fn receive(&self, receiver: &Stream, parcel: &Parcel) -> Result<DevicePtr> {
        if !receiver.device().same_device(&self.to) {
            return Err(Error::invalid("lane", "the stream is not on the receiving device"));
        }
        let slot = parcel.slot;
        let bytes = parcel.n as usize * 4;
        if let Some(sender) = self
            .sender
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .as_ref()
            .and_then(Weak::upgrade)
        {
            receiver.link_inner(&sender);
        }
        let offset = u64::from(slot) * self.slot_bytes();
        if let Some(link) = &self.link {
            link.sent.wait(receiver, parcel.sequence + 1)?;
            // SAFETY: the zone slot and the inbox slot both hold
            // `max_values >= parcel.n` values; the sender's copy has
            // finished (the wait above).
            unsafe {
                receiver.copy(
                    self.inbox.ptr().offset(offset),
                    link.zone.views[1].offset(offset),
                    bytes,
                )?
            };
        } else {
            let stage = self.stage.as_ref().expect("a staged lane has buffers");
            // What the receiver's stream holds runs while the host waits for the sender.
            receiver.flush()?;
            // The parcel has left the sender, and the receiver has read what
            // this slot held before; then the host moves the bytes.
            stage.sent[slot as usize].synchronize()?;
            stage.consumed[slot as usize].synchronize()?;
            // SAFETY: both buffers hold the slot; the sender's copy has
            // finished and the receiver's copy of the previous parcel has too.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    stage.out.ptr.add(offset as usize),
                    stage.inn.ptr.add(offset as usize),
                    bytes,
                );
                receiver.copy_from_staging(
                    self.inbox.ptr().offset(offset),
                    &stage.inn.buffer,
                    offset as usize,
                    bytes,
                )?;
            }
        }
        Ok(self.received_at(slot))
    }

    /// Enqueues, on the receiver's stream, the end of the receiver's use of
    /// `parcel`: work enqueued before this call has read it, and the slot may
    /// be written again once that work has run.
    ///
    /// Parcels are released in the order they were sent.
    pub fn release(&self, receiver: &Stream, parcel: Parcel) -> Result<()> {
        let expected = self.released_count.load(Ordering::Relaxed);
        if parcel.sequence != expected {
            return Err(Error::invalid(
                "lane",
                format!(
                    "parcel {} released while parcel {expected} is the oldest in flight",
                    parcel.sequence
                ),
            ));
        }
        if let Some(link) = &self.link {
            link.consumed.signal(receiver, expected + 1)?;
        } else {
            let stage = self.stage.as_ref().expect("a staged lane has buffers");
            stage.consumed[parcel.slot as usize].record(receiver)?;
        }
        self.released_count.store(expected + 1, Ordering::Relaxed);
        Ok(())
    }
}
