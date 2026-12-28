//! The stream mixer (the hyper-connections of the `qwen4exp` architecture: a residual of several
//! streams, read into a half block and written back from it) and the shared expert's gate
//! ([`MixerKernels`]), and the exchange of two devices that both run every layer
//! ([`ExchangeKernels`]), with `ares_cuda::Q4Kernels`'s methods (read `ares_cuda::q4` for what
//! they compute).
//!
//! A read is either fused, two launches that stage the mixer's matrices in shared memory
//! (`read_down`, `read_up`, where [`MixerKernels::reads_fused`] says the device runs them; `read`
//! runs both, on the tensor cores or in one launch where [`MixerKernels::measure_read`] chose
//! that), or the chain of separate kernels (`stream_norm`, the products, `squash`, `mix_quant`).
//! A backend can have that chain's pointwise kernels in the forms the products read and write,
//! each with what comes before it (`wide_read`, `wide_squash`, `wide_mix`, where
//! [`MixerKernels::reads_wide`] says so), and the last of them in one launch with the product of
//! `up` (`wide_up_mix`, where [`MixerKernels::mixes_in_up`] says so). Both backends have the pointwise kernels with CUDA's
//! arguments; the exchange needs a route into the peer's memory that a kernel writes and polls,
//! which Vulkan does not have, so it refuses by name there.

use ares_core::GgmlType;

use crate::{
    Arrival, Departure, Departures, DevicePtr, Error, Gpu, MixerMatrix, MixerReadShape, ReadChoice,
    ReadWrite, Result,
};

/// The stream mixer's kernels on a device, with `ares_cuda::Q4Kernels`'s methods of these
/// names.
///
/// # Safety
///
/// Every launch is `unsafe` with the contract of the `ares-cuda` method of its name.
#[allow(clippy::too_many_arguments, clippy::missing_safety_doc, clippy::type_complexity)]
pub trait MixerKernels<B: Gpu>: Clone + Send + Sync + std::fmt::Debug + Sized {
    fn load(device: &B::Device) -> Result<Self>;
    /// Whether [`MixerKernels::read_down`] and [`MixerKernels::read_up`] run a mixer of these
    /// sizes and types on this device (`ares_cuda::Q4Kernels::reads_fused`, which depends on
    /// the sizes alone; on Vulkan also on the device's shared memory).
    fn reads_fused(&self, hc: u32, n: u32, rank: u32, matrices: &[GgmlType]) -> bool;
    /// The f32 values of the scratch between the two launches of a fused read.
    fn read_partials(rows: u32, hc: u32, rank: u32) -> u64;
    /// The flags [`MixerKernels::read_up`] sets in a peer's memory for `rows` rows of `n`
    /// values.
    fn read_flags(rows: u32, n: u32) -> u32;
    unsafe fn stream_norm(
        &self,
        stream: &B::Stream,
        r: DevicePtr,
        norm: DevicePtr,
        xn: DevicePtr,
        rows: u32,
        hc: u32,
        n: u32,
        eps: f32,
    ) -> Result<()>;
    unsafe fn stream_write(
        &self,
        stream: &B::Stream,
        r: DevicePtr,
        block_out: DevicePtr,
        inj: DevicePtr,
        rows: u32,
        hc: u32,
        n: u32,
    ) -> Result<()>;
    unsafe fn stream_write_norm(
        &self,
        stream: &B::Stream,
        r: DevicePtr,
        block_out: DevicePtr,
        inj: DevicePtr,
        norm: DevicePtr,
        xn: DevicePtr,
        rows: u32,
        hc: u32,
        n: u32,
        eps: f32,
    ) -> Result<()>;
    /// Whether [`MixerKernels::wide_read`], [`MixerKernels::wide_squash`] and
    /// [`MixerKernels::wide_mix`] run mixers of these sizes
    /// (`ares_cuda::Q4Kernels::reads_wide`). By default there are none, and the rows of a prompt
    /// take the pointwise kernels.
    fn reads_wide(hc: u32, n: u32, rank: u32) -> bool {
        let _ = (hc, n, rank);
        false
    }
    /// The write, the norm, the f16 form of the normed streams and the product of `inject` of
    /// a read of any number of rows (`ares_cuda::Q4Kernels::wide_read`).
    unsafe fn wide_read(
        &self,
        stream: &B::Stream,
        r: DevicePtr,
        write: Option<(DevicePtr, DevicePtr)>,
        norm: (DevicePtr, Option<DevicePtr>, DevicePtr),
        inject: Option<(MixerMatrix, DevicePtr)>,
        rows: u32,
        sizes: (u32, u32),
        eps: f32,
    ) -> Result<()> {
        let _ = (stream, r, write, norm, inject, rows, sizes, eps);
        Err(Error::not_here("wide read"))
    }
    /// The low-rank values of such a read from the parts of the product of `down`
    /// (`ares_cuda::Q4Kernels::wide_squash`).
    unsafe fn wide_squash(
        &self,
        stream: &B::Stream,
        parts: (DevicePtr, u32),
        lo: DevicePtr,
        lo16: DevicePtr,
        rows: u32,
        rank: u32,
        hc: u32,
    ) -> Result<()> {
        let _ = (stream, parts, lo, lo16, rows, rank, hc);
        Err(Error::not_here("wide squash"))
    }
    /// The gated mean of such a read, of the f16 streams (`ares_cuda::Q4Kernels::wide_mix`).
    unsafe fn wide_mix(
        &self,
        stream: &B::Stream,
        x16: DevicePtr,
        gate: DevicePtr,
        act: DevicePtr,
        rows: u32,
        hc: u32,
        n: u32,
    ) -> Result<()> {
        let _ = (stream, x16, gate, act, rows, hc, n);
        Err(Error::not_here("wide mix"))
    }
    /// Whether [`MixerKernels::wide_up_mix`] takes the place of the product of `up`, a matrix of
    /// type `ty`, and of [`MixerKernels::wide_mix`] for mixers of these sizes (streams, their
    /// values, rank; `ares_cuda::Q4Kernels::mixes_in_up`). By default it never does.
    fn mixes_in_up(&self, ty: GgmlType, sizes: (u32, u32, u32)) -> bool {
        let _ = (ty, sizes);
        false
    }
    /// The product of `up` and the gated mean of such a read in one launch
    /// (`ares_cuda::Q4Kernels::wide_up_mix`).
    unsafe fn wide_up_mix(
        &self,
        stream: &B::Stream,
        inputs: (DevicePtr, DevicePtr),
        up: MixerMatrix,
        act: DevicePtr,
        rows: u32,
        sizes: (u32, u32, u32),
    ) -> Result<()> {
        let _ = (stream, inputs, up, act, rows, sizes);
        Err(Error::not_here("wide up with the mean"))
    }
    unsafe fn squash(
        &self,
        stream: &B::Stream,
        down: DevicePtr,
        lo: DevicePtr,
        n_values: u32,
        hc: u32,
    ) -> Result<()>;
    unsafe fn gate_scale(
        &self,
        stream: &B::Stream,
        y: DevicePtr,
        s: DevicePtr,
        out: DevicePtr,
        rows: u32,
        n: u32,
    ) -> Result<()>;
    unsafe fn mix_quant(
        &self,
        stream: &B::Stream,
        xn: DevicePtr,
        gate: DevicePtr,
        act: DevicePtr,
        rows: u32,
        hc: u32,
        n: u32,
    ) -> Result<()>;
    unsafe fn read_down(
        &self,
        stream: &B::Stream,
        r_src: DevicePtr,
        r_dst: DevicePtr,
        write: Option<ReadWrite>,
        norm: Option<(DevicePtr, DevicePtr, MixerMatrix, Option<MixerMatrix>)>,
        partials: DevicePtr,
        rows: u32,
        hc: u32,
        n: u32,
        rank: u32,
        eps: f32,
    ) -> Result<()>;
    unsafe fn read_up(
        &self,
        stream: &B::Stream,
        xn: DevicePtr,
        partials: DevicePtr,
        up: MixerMatrix,
        act: DevicePtr,
        inj: Option<DevicePtr>,
        peers: Option<Departures>,
        rows: u32,
        hc: u32,
        n: u32,
        rank: u32,
    ) -> Result<()>;
    /// Decides how [`MixerKernels::read`] reads mixers of `shape`: on the tensor cores where
    /// they can and f16 holds the weights (`f16`), else in one launch or in two, as measured for
    /// steps of 1, 2, 4 and 8 rows (`ares_cuda::Q4Kernels::measure_read`; a loader calls it once
    /// per shape). By default there is one way and nothing to measure.
    fn measure_read(&self, shape: &MixerReadShape, f16: bool) -> Result<ReadChoice> {
        let _ = (shape, f16);
        Ok(ReadChoice::DEFAULT)
    }
    /// What [`MixerKernels::measure_read`] chose, per shape.
    fn read_choices(&self) -> Vec<(MixerReadShape, ReadChoice)> {
        Vec::new()
    }
    /// [`MixerKernels::read_down`] with a norm, then [`MixerKernels::read_up`] with the same
    /// arguments (`ares_cuda::Q4Kernels::read`, one launch where one reader takes the three
    /// matrices and [`MixerKernels::measure_read`] found it faster); the two launches by
    /// default.
    unsafe fn read(
        &self,
        stream: &B::Stream,
        (r_src, r_dst): (DevicePtr, DevicePtr),
        write: Option<ReadWrite>,
        norm: (DevicePtr, DevicePtr, MixerMatrix, Option<MixerMatrix>),
        partials: DevicePtr,
        (up, act, inj): (MixerMatrix, DevicePtr, Option<DevicePtr>),
        peers: Option<Departures>,
        rows: u32,
        (hc, n, rank): (u32, u32, u32),
        eps: f32,
    ) -> Result<()> {
        let xn = norm.1;
        // SAFETY: the caller's.
        unsafe {
            self.read_down(
                stream,
                r_src,
                r_dst,
                write,
                Some(norm),
                partials,
                rows,
                hc,
                n,
                rank,
                eps,
            )?;
            self.read_up(stream, xn, partials, up, act, inj, peers, rows, hc, n, rank)
        }
    }
}

/// The exchange of two devices that both run every layer (the mixture's roles on two devices):
/// partial outputs and route records written into the peer's memory with flags, with
/// `ares_cuda::Q4Kernels`'s methods of these names.
///
/// # Safety
///
/// Every launch is `unsafe` with the contract of the `ares-cuda` method of its name.
#[allow(clippy::too_many_arguments, clippy::missing_safety_doc, clippy::type_complexity)]
pub trait ExchangeKernels<B: Gpu>: Clone + Send + Sync + std::fmt::Debug + Sized {
    fn load(device: &B::Device) -> Result<Self>;
    unsafe fn swap(
        &self,
        stream: &B::Stream,
        push: Option<(Option<DevicePtr>, Option<DevicePtr>, Option<DevicePtr>, Departure)>,
        wait: Option<(DevicePtr, u32, u32)>,
        gate: Option<(DevicePtr, DevicePtr, DevicePtr)>,
        zero: Option<DevicePtr>,
        rows: u32,
        n: u32,
    ) -> Result<()>;
    unsafe fn route_split(
        &self,
        stream: &B::Stream,
        record: DevicePtr,
        owner: DevicePtr,
        own: DevicePtr,
        peers: Departures,
        zero: Option<(DevicePtr, u32)>,
        cap: u32,
    ) -> Result<()>;
    unsafe fn route_recv(
        &self,
        stream: &B::Stream,
        arrival: Arrival,
        slot_table: DevicePtr,
        cap: u32,
    ) -> Result<()>;
    /// The host route of an exchange between devices without peer access: carries what the
    /// peer wrote into page-locked host memory to where this device's kernels wait for it.
    unsafe fn relay(
        &self,
        stream: &B::Stream,
        from: Arrival,
        to: Departure,
        n_flags: u32,
        bytes: u64,
    ) -> Result<()>;
}
