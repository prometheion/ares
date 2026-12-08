//! An arena of device memory larger than one buffer may be: the weights of a model on a device,
//! laid out as one range of offsets and held in as few buffers as the device's largest buffer
//! allows ([`crate::Device::max_buffer_bytes`]), each cut where a tensor begins, so that no
//! tensor lies across two (#257: Mesa's ANV makes buffers of at most 4 GiB, and the 27B's
//! weights were one buffer of 6.4 GiB). On CUDA, and on a Vulkan device whose limit the arena
//! keeps under, it is one buffer, as before.
//!
//! An offset of the arena is an address in one of its buffers ([`Arena::ptr`]); the addresses of
//! two buffers are not contiguous, which is why a tensor never crosses a cut.

use crate::{DeviceBuffer as _, DevicePtr, Gpu, Result};

/// Device memory of `len` bytes, addressed by offset, in buffers cut where tensors begin.
#[derive(Debug)]
pub struct Arena<B: Gpu> {
    /// The buffers, each with the offset of the arena it begins at, in order.
    pieces: Vec<(u64, B::DeviceBuffer)>,
    len: u64,
}

impl<B: Gpu> Arena<B> {
    /// An arena of `len` bytes on `device` whose tensors begin at `starts` (offsets below
    /// `len`, in any order), in buffers no larger than the device makes.
    pub fn new(device: &B::Device, len: u64, starts: &[u64]) -> Result<Self> {
        Self::with_limit(device, len, starts, crate::Device::max_buffer_bytes(device))
    }

    /// [`Arena::new`] with buffers of at most `limit` bytes (a test sets a small one).
    pub fn with_limit(device: &B::Device, len: u64, starts: &[u64], limit: u64) -> Result<Self> {
        let cuts = cuts(len, starts, limit).map_err(|detail| {
            crate::Error::from(ares_cuda::Error::Invalid { what: "device arena", detail })
        })?;
        let mut pieces = Vec::with_capacity(cuts.len());
        for (i, &start) in cuts.iter().enumerate() {
            let end = cuts.get(i + 1).copied().unwrap_or(len);
            pieces.push((start, B::DeviceBuffer::new(device, end - start)?));
        }
        Ok(Self { pieces, len })
    }

    /// The bytes of the arena.
    pub fn len(&self) -> u64 {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The buffers it is held in.
    pub fn buffers(&self) -> usize {
        self.pieces.len()
    }

    /// The buffer that holds offset `at`, and the offset there.
    fn piece(&self, at: u64) -> (&B::DeviceBuffer, u64) {
        let i = self.pieces.partition_point(|(start, _)| *start <= at).saturating_sub(1);
        let (start, buffer) = &self.pieces[i];
        (buffer, at - start)
    }

    /// The device address of offset `at`.
    pub fn ptr(&self, at: u64) -> DevicePtr {
        let (buffer, offset) = self.piece(at);
        buffer.ptr().offset(offset)
    }

    /// The address of `len` bytes from offset `at`, checked to lie in the arena and in one of
    /// its buffers.
    pub fn slice(&self, at: u64, len: u64) -> Result<DevicePtr> {
        let (buffer, offset) = self.piece(at);
        buffer.slice(offset, len)
    }

    /// A synchronous, bounds-checked write, across buffers where it spans a cut.
    pub fn write(&self, at: u64, data: &[u8]) -> Result<()> {
        self.each(at, data.len() as u64, |buffer, offset, range| buffer.write(offset, &data[range]))
    }

    /// A synchronous, bounds-checked read, across buffers where it spans a cut.
    pub fn read(&self, at: u64, out: &mut [u8]) -> Result<()> {
        let len = out.len() as u64;
        let mut done = 0usize;
        self.each(at, len, |buffer, offset, range| {
            let n = range.len();
            buffer.read(offset, &mut out[done..done + n])?;
            done += n;
            Ok(())
        })
    }

    /// Calls `f` with each buffer's part of `len` bytes from `at`: the buffer, the offset in it
    /// and the range of the bytes.
    fn each(
        &self,
        at: u64,
        len: u64,
        mut f: impl FnMut(&B::DeviceBuffer, u64, std::ops::Range<usize>) -> Result<()>,
    ) -> Result<()> {
        if at.checked_add(len).is_none_or(|end| end > self.len) {
            return Err(ares_cuda::Error::Invalid {
                what: "device arena",
                detail: format!("{len} bytes at {at} of an arena of {}", self.len),
            }
            .into());
        }
        let mut done = 0u64;
        while done < len {
            let (buffer, offset) = self.piece(at + done);
            let n = (buffer.len() - offset).min(len - done);
            f(buffer, offset, done as usize..(done + n) as usize)?;
            done += n;
        }
        Ok(())
    }
}

/// Where the buffers of an arena of `len` bytes begin: at 0, then at the furthest start of a
/// tensor that keeps the buffer before it at most `limit` bytes. Refused, with the tensor named
/// by its offset, where one tensor alone is larger than `limit`.
pub(crate) fn cuts(len: u64, starts: &[u64], limit: u64) -> std::result::Result<Vec<u64>, String> {
    let mut starts: Vec<u64> = starts.iter().copied().filter(|s| *s > 0 && *s < len).collect();
    starts.sort_unstable();
    starts.dedup();
    starts.push(len);
    let mut cuts = vec![0u64];
    let mut i = 0;
    while *cuts.last().expect("one cut") < len {
        let begin = *cuts.last().expect("one cut");
        // The furthest boundary within the limit.
        let mut end = None;
        while i < starts.len() && starts[i] - begin <= limit {
            end = Some(starts[i]);
            i += 1;
        }
        let Some(end) = end else {
            let next = starts[i];
            return Err(format!(
                "the tensor at offset {begin} takes {} bytes, more than the device's largest \
                 buffer of {limit} bytes",
                next - begin
            ));
        };
        if end < len {
            cuts.push(end);
        } else {
            break;
        }
    }
    Ok(cuts)
}

#[cfg(test)]
mod tests {
    use super::cuts;

    const GIB: u64 = 1 << 30;

    #[test]
    fn an_arena_under_the_limit_is_one_buffer() {
        assert_eq!(cuts(100, &[0, 10, 50], u64::MAX).unwrap(), vec![0]);
        assert_eq!(cuts(100, &[0, 10, 50], 100).unwrap(), vec![0]);
    }

    /// The 27B's 6.4 GiB of weights on Mesa's ANV, whose buffers take at most 4 GiB: two
    /// buffers, cut where a tensor begins, neither over the limit (#257).
    #[test]
    fn a_larger_arena_is_cut_where_tensors_begin() {
        let len = 6 * GIB + (400 << 20);
        let starts: Vec<u64> = (0..64).map(|i| i * (len / 64) / 4096 * 4096).collect();
        let cut = cuts(len, &starts, 4 * GIB).unwrap();
        assert_eq!(cut.len(), 2);
        assert!(starts.contains(&cut[1]));
        assert!(cut[1] <= 4 * GIB && len - cut[1] <= 4 * GIB);
        // Small pieces: every buffer at most the limit, every cut a tensor's start.
        let cut = cuts(1000, &[0, 100, 250, 300, 600, 700, 990], 300).unwrap();
        assert_eq!(cut, vec![0, 300, 600, 700]);
        // The order of the starts does not matter.
        assert_eq!(cuts(1000, &[990, 600, 0, 300, 700, 250, 100], 300).unwrap(), cut);
    }

    #[test]
    fn a_tensor_larger_than_a_buffer_is_refused_by_name() {
        let error = cuts(1000, &[0, 100, 600], 300).unwrap_err();
        assert!(error.contains("offset 100 takes 500 bytes"), "{error}");
        let error = cuts(1000, &[0], 300).unwrap_err();
        assert!(error.contains("offset 0 takes 1000 bytes"), "{error}");
    }
}
