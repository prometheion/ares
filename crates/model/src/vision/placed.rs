//! Where an image tower's weights stay between images, and how a pass reaches them: the part
//! both towers share ([`crate::qwen3vl::DeviceTower`], [`crate::muse_glimmer::vision`]).
//!
//! A tower lays its weights out as one image of bytes cut into *units* that a pass uses one
//! after the other (its plan). In [`Home::Vram`] the image is uploaded once and a unit is read
//! where it lies. In [`Home::Ram`] the image lies in page-locked RAM and every pass uploads it
//! unit by unit into two slots of VRAM, as large as the largest unit, on a stream of its own:
//! the upload of the next unit runs while the current one computes, and a slot is written
//! again once the unit in it is done (events on both streams order them). Both homes run the
//! same units on the same kernels, so they give the same rows bit for bit.

use std::ops::Range;
use std::time::Duration;

use ares_gpu::DeviceBuffer as _;
use ares_gpu::{DevicePtr, Event as _, Gpu, PinnedBuffer as _, Stream as _};

use crate::qwen3vl::{Home, Result};

/// The weights in page-locked RAM and what streams them to the device.
struct Streamed<B: Gpu> {
    host: B::PinnedBuffer,
    slots: [B::DeviceBuffer; 2],
    copy: B::Stream,
    /// Recorded on the copy stream when a unit is in its slot.
    uploaded: [B::Event; 2],
    /// Recorded on the pass's stream when the unit in a slot is done with.
    consumed: [B::Event; 2],
}

enum Kind<B: Gpu> {
    Vram(B::DeviceBuffer),
    Ram(Streamed<B>),
}

/// A tower's weights in their home.
pub(crate) struct Placed<B: Gpu> {
    kind: Kind<B>,
    /// Every unit: its offset in the image and its bytes.
    units: Vec<(u64, u64)>,
}

impl<B: Gpu> Drop for Placed<B> {
    /// In the RAM home the uploads read the page-locked image and the passes read the slots:
    /// both wait for what is under way before they are freed.
    fn drop(&mut self) {
        if let Kind::Ram(s) = &self.kind {
            let _ = s.copy.synchronize();
            for event in &s.consumed {
                let _ = event.synchronize();
            }
        }
    }
}

impl<B: Gpu> Placed<B> {
    /// Lays out an image of `image` bytes whose units are `units` (offset, bytes; none larger
    /// than `slot`) on `device` in `home`: `write(u, bytes)` writes unit `u` into its bytes,
    /// which are uploaded to VRAM or kept in page-locked RAM.
    pub(crate) fn new(
        device: &B::Device,
        home: Home,
        image: u64,
        slot: u64,
        units: Vec<(u64, u64)>,
        mut write: impl FnMut(usize, &mut [u8]),
    ) -> Result<Self> {
        let kind = match home {
            Home::Vram => {
                let arena = B::DeviceBuffer::new(device, image)?;
                let mut staging = vec![0u8; slot as usize];
                for (u, &(at, bytes)) in units.iter().enumerate() {
                    let staged = &mut staging[..bytes as usize];
                    write(u, staged);
                    arena.write(at, staged)?;
                }
                Kind::Vram(arena)
            }
            Home::Ram => {
                let mut host = B::PinnedBuffer::new(device, image as usize)?;
                for (u, &(at, bytes)) in units.iter().enumerate() {
                    write(u, &mut host[at as usize..(at + bytes) as usize]);
                }
                let slot = || B::DeviceBuffer::new(device, slot);
                Kind::Ram(Streamed {
                    host,
                    slots: [slot()?, slot()?],
                    copy: B::Stream::new(device)?,
                    uploaded: [B::Event::new(device)?, B::Event::new(device)?],
                    consumed: [B::Event::new(device)?, B::Event::new(device)?],
                })
            }
        };
        Ok(Self { kind, units })
    }

    pub(crate) fn home(&self) -> Home {
        match self.kind {
            Kind::Vram(_) => Home::Vram,
            Kind::Ram(_) => Home::Ram,
        }
    }

    /// The VRAM the weights hold between images: the whole image in VRAM, the two slots in RAM.
    pub(crate) fn vram_bytes(&self) -> u64 {
        match &self.kind {
            Kind::Vram(arena) => arena.len(),
            Kind::Ram(s) => s.slots.iter().map(|slot| slot.len()).sum(),
        }
    }

    /// The page-locked RAM the weights hold: the whole image in RAM, nothing in VRAM.
    pub(crate) fn pinned_bytes(&self) -> u64 {
        match &self.kind {
            Kind::Vram(_) => 0,
            Kind::Ram(s) => s.host.len() as u64,
        }
    }

    /// Enqueues units `range` (cut to the units there are) on `stream`: `run(u, base)` enqueues
    /// the work of unit `u` whose weights lie at `base`. In the RAM home the uploads run on the
    /// copy stream, ordered against `stream` by events; a pass may be enqueued in several
    /// ranges one after the other on the same stream.
    pub(crate) fn run(
        &self,
        stream: &B::Stream,
        range: Range<usize>,
        mut run: impl FnMut(usize, DevicePtr) -> Result<()>,
    ) -> Result<()> {
        let end = range.end.min(self.units.len());
        let range = range.start.min(end)..end;
        match &self.kind {
            Kind::Vram(arena) => {
                for u in range {
                    run(u, arena.ptr().offset(self.units[u].0))?;
                }
            }
            Kind::Ram(s) => {
                let units = &self.units[..range.end];
                let upload = |u: usize| -> Result<()> {
                    let slot = u % 2;
                    let (at, bytes) = units[u];
                    s.copy.wait_event(&s.consumed[slot])?;
                    // SAFETY: the unit lies inside the pinned image, which lives as long as
                    // the weights, and fits the slot (the slot is the largest unit); the
                    // slot is free once the unit before in it is done (the wait above).
                    unsafe {
                        s.copy.copy_from_host(
                            s.slots[slot].ptr(),
                            s.host.as_ptr().add(at as usize),
                            bytes as usize,
                        )?;
                    }
                    s.uploaded[slot].record(&s.copy)?;
                    Ok(())
                };
                for u in range.start..units.len().min(range.start + 2) {
                    upload(u)?;
                }
                for u in range.start..units.len() {
                    let slot = u % 2;
                    stream.wait_event(&s.uploaded[slot])?;
                    // A unit that fails half enqueued still marks its slot, so that the
                    // next upload into it waits for the launches it did enqueue.
                    let ran = run(u, s.slots[slot].ptr());
                    s.consumed[slot].record(stream)?;
                    ran?;
                    if u + 2 < units.len() {
                        upload(u + 2)?;
                    }
                }
            }
        }
        Ok(())
    }

    /// The time the uploads of all units take in the RAM home, alone on the copy stream
    /// (`None` in the VRAM home). For measurements; no pass may run meanwhile.
    pub(crate) fn upload_time(&mut self, device: &B::Device) -> Result<Option<Duration>> {
        let Kind::Ram(s) = &self.kind else { return Ok(None) };
        let (start, end) = (B::Event::timed(device)?, B::Event::timed(device)?);
        s.copy.wait_event(&s.consumed[0])?;
        s.copy.wait_event(&s.consumed[1])?;
        start.record(&s.copy)?;
        for (u, &(at, bytes)) in self.units.iter().enumerate() {
            // SAFETY: as in `run`; no pass uses the slots meanwhile (the waits above, and
            // `&mut self`), and the slots are written again by the next pass's uploads before
            // it reads them.
            unsafe {
                s.copy.copy_from_host(
                    s.slots[u % 2].ptr(),
                    s.host.as_ptr().add(at as usize),
                    bytes as usize,
                )?;
            }
        }
        end.record(&s.copy)?;
        end.synchronize()?;
        let ms = end.elapsed_ms_since(&start)?;
        Ok(Some(Duration::from_secs_f64(f64::from(ms) / 1000.0)))
    }
}
