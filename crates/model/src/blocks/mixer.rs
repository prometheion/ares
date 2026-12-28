//! The stream mixer (hc, the hyper-connections of the `qwen4exp` architecture) as a block both
//! pipelines run: a residual of `hc` streams of `n` values, read into each half block (and the
//! head) by a mixer of rank `rank`, and written back from it. Over the backend's
//! [`ares_gpu::MixerKernels`].
//!
//! A **read** takes the residual's streams, writes into them the output of the half block
//! before (the pending write: the half's own output and its inject, and a peer's share where
//! two devices share the layer), norms them, and mixes them into the half's input:
//!
//! ```text
//! xn   = rms(r) * norm                    (per stream)
//! lo   = squash(down xn)                  (rank values per stream)
//! gate = up lo
//! m    = mix(xn, gate)                    (n values: the half's input, as activations)
//! inj  = inject xn                        (what the half's write adds back to every stream)
//! ```
//!
//! It runs one of two ways: **fused** ([`Mixer::fused_read`]), one launch (two where the
//! backend has no one launch for the matrices' types) that stages the mixer's matrices in
//! shared memory, for steps of a few rows where the device runs them
//! ([`ares_gpu::MixerKernels::reads_fused`]); or as the **chain** of separate kernels
//! ([`Mixer::chain_read`]), whose three products are the pipeline's (the exact products of its
//! matrices, a wide step's tile kernels). For the rows of a prompt a backend can have a shorter
//! chain ([`Mixer::wide_read`], [`ares_gpu::MixerKernels::reads_wide`]), whose kernels compute
//! `inject xn` themselves and leave each product its input as f16 activations; where the last of
//! them multiplies `up` as well ([`ares_gpu::MixerKernels::mixes_in_up`]), the gate stays in its
//! registers. The residual's buffers, the scratch, which way a step reads and the exchange with a peer are the pipeline's;
//! the order of the launches and their arguments are the block's.

use ares_gpu::{Departures, DevicePtr, Gpu, MixerKernels, MixerMatrix, ReadWrite};
use ares_runtime::ModelError;

/// A model's stream mixers: the streams, their width, the mixer's rank and the norm's epsilon.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Mixer {
    pub hc: u32,
    pub n: u32,
    pub rank: u32,
    pub eps: f32,
}

/// One stream mixer's weights as the kernels read them: the norm's weights (a value per value
/// and stream, f32), the down and up projections, and the inject (`None` for the mixer in front
/// of the head, or a read that does not want it).
#[derive(Clone, Copy, Debug)]
pub(crate) struct MixerWeights {
    pub norm: DevicePtr,
    pub down: MixerMatrix,
    pub up: MixerMatrix,
    pub inject: Option<MixerMatrix>,
}

/// The matrices of a mixer, for the pipeline's products in a chain read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Product {
    Down,
    Up,
    Inject,
}

/// Where a read takes and leaves its values.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Read {
    /// The write of the half block before, when there is one.
    pub write: Option<ReadWrite>,
    /// The normed streams' values (`hc * n` f32 a row), and the scratch between the fused
    /// read's two launches ([`ares_gpu::MixerKernels::read_partials`]).
    pub xn: DevicePtr,
    pub partials: DevicePtr,
    /// The half's input, as activations.
    pub m: DevicePtr,
    /// Where the inject goes, when the half block wants it.
    pub inj: Option<DevicePtr>,
    pub rows: u32,
}

/// The buffers of a chain read beside [`Read`]'s: the inputs of the products as the pipeline's
/// products read them (the normed streams and the squashed low-rank values), the down
/// projection's output, the low-rank values (`rank` f32 a stream), and the mixer's gate.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Chain {
    pub xn_in: DevicePtr,
    pub down: DevicePtr,
    pub lo: DevicePtr,
    pub lo_in: DevicePtr,
    pub gate: DevicePtr,
}

/// The buffers of a wide read beside [`Read`]'s: the normed streams as f16 activations, and as
/// f32 where a product of the pipeline's reads them so ([`Read::xn`] is not written), the parts
/// of the down projection's output, the low-rank values (`rank` f32 a row, and f16 activations),
/// and the mixer's gate, which a read whose product of `up` takes the mean along
/// (`mix_in_up`, [`ares_gpu::MixerKernels::wide_up_mix`]) does not write.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Wide {
    pub xn16: DevicePtr,
    pub xn: Option<DevicePtr>,
    pub parts: DevicePtr,
    pub lo: DevicePtr,
    pub lo16: DevicePtr,
    pub gate: DevicePtr,
    pub mix_in_up: bool,
}

impl Mixer {
    /// The fused read from the residual at `src` into `dst` (the other residual buffer when
    /// the read writes, so that every block of the launch reads the streams as they were;
    /// `src` itself when it does not), with `push`, the peer's memory where the mixed input
    /// goes as well. Returns whether the read wrote: then the residual is in `dst`.
    ///
    /// # Safety
    ///
    /// The contract of `ares_cuda::Q4Kernels::read`.
    pub unsafe fn fused_read<B: Gpu>(
        &self,
        kernels: &B::MixerKernels,
        stream: &B::Stream,
        w: &MixerWeights,
        (src, dst): (DevicePtr, DevicePtr),
        r: &Read,
        push: Option<Departures>,
    ) -> Result<bool, ModelError> {
        let inject = w.inject.filter(|_| r.inj.is_some());
        let writes = r.write.is_some_and(|w| w.own.is_some() || w.peers.is_some());
        let (hc, n, rank) = (self.hc, self.n, self.rank);
        let inj = r.inj.filter(|_| inject.is_some());
        // SAFETY: the caller's.
        unsafe {
            kernels.read(
                stream,
                (src, dst),
                r.write,
                (w.norm, r.xn, w.down, inject),
                r.partials,
                (w.up, r.m, inj),
                push,
                r.rows,
                (hc, n, rank),
                self.eps,
            )?;
        }
        Ok(writes)
    }

    /// The read as the chain of separate kernels, on the residual `r` in place, with
    /// `product`, the pipeline's exact product of a mixer's matrix (`which`) from one buffer
    /// into another. A peer's share of the half before is written in a launch of its own,
    /// which waits for it.
    ///
    /// # Safety
    ///
    /// The contracts of `ares_cuda::Q4Kernels::{read_down, stream_norm, stream_write_norm,
    /// squash, mix_quant}`, and `product`'s.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn chain_read<B: Gpu>(
        &self,
        kernels: &B::MixerKernels,
        stream: &B::Stream,
        w: &MixerWeights,
        residual: DevicePtr,
        rd: &Read,
        c: &Chain,
        product: &dyn Fn(Product, DevicePtr, DevicePtr) -> Result<(), ModelError>,
    ) -> Result<(), ModelError> {
        let (hc, n, rank, rows) = (self.hc, self.n, self.rank, rd.rows);
        // SAFETY: the caller's.
        unsafe {
            match self.write_of_peers::<B>(kernels, stream, residual, rd)? {
                Some((out, inj)) => kernels.stream_write_norm(
                    stream, residual, out, inj, w.norm, rd.xn, rows, hc, n, self.eps,
                ),
                None => kernels.stream_norm(stream, residual, w.norm, rd.xn, rows, hc, n, self.eps),
            }?;
            product(Product::Down, c.xn_in, c.down)?;
            kernels.squash(stream, c.down, c.lo, rows * rank, hc)?;
            product(Product::Up, c.lo_in, c.gate)?;
            if let (Some(_), Some(inj)) = (w.inject, rd.inj) {
                product(Product::Inject, c.xn_in, inj)?;
            }
            kernels.mix_quant(stream, rd.xn, c.gate, rd.m, rows, hc, n)?;
        }
        Ok(())
    }

    /// The read of any number of rows on the residual `r` in place where the backend has the
    /// kernels for it ([`ares_gpu::MixerKernels::reads_wide`]), with `product`, the pipeline's
    /// product of f16 activations from one buffer into another. That of `down` leaves its sums
    /// in parts and says how many. That of `inject`, whose weights the kernel has multiplied, is
    /// only what the pipeline adds to a product (a LoRA delta).
    ///
    /// # Safety
    ///
    /// The contracts of `ares_cuda::Q4Kernels::{read_down, wide_read, wide_squash, wide_mix,
    /// wide_up_mix}`, and the products'.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn wide_read<B: Gpu>(
        &self,
        kernels: &B::MixerKernels,
        stream: &B::Stream,
        w: &MixerWeights,
        residual: DevicePtr,
        rd: &Read,
        c: &Wide,
        product: &dyn Fn(Product, DevicePtr, DevicePtr) -> Result<u32, ModelError>,
    ) -> Result<(), ModelError> {
        let (hc, n, rank, rows) = (self.hc, self.n, self.rank, rd.rows);
        // SAFETY: the caller's.
        unsafe {
            let write = self.write_of_peers::<B>(kernels, stream, residual, rd)?;
            let inject = w.inject.zip(rd.inj);
            let norm = (w.norm, c.xn, c.xn16);
            kernels.wide_read(stream, residual, write, norm, inject, rows, (hc, n), self.eps)?;
            if let Some((_, inj)) = inject {
                product(Product::Inject, c.xn16, inj)?;
            }
            let pieces = product(Product::Down, c.xn16, c.parts)?;
            kernels.wide_squash(stream, (c.parts, pieces), c.lo, c.lo16, rows, rank, hc)?;
            if c.mix_in_up {
                let sizes = (hc, n, rank);
                kernels.wide_up_mix(stream, (c.lo16, c.xn16), w.up, rd.m, rows, sizes)?;
            } else {
                product(Product::Up, c.lo16, c.gate)?;
                kernels.wide_mix(stream, c.xn16, c.gate, rd.m, rows, hc, n)?;
            }
        }
        Ok(())
    }

    /// The write of a peer's share of the half before, in a launch of its own that waits for it.
    /// Returns what is left to write: this device's output and its inject values.
    ///
    /// # Safety
    ///
    /// The contract of `ares_cuda::Q4Kernels::read_down`.
    unsafe fn write_of_peers<B: Gpu>(
        &self,
        kernels: &B::MixerKernels,
        stream: &B::Stream,
        residual: DevicePtr,
        rd: &Read,
    ) -> Result<Option<(DevicePtr, DevicePtr)>, ModelError> {
        let Some(write) = rd.write else {
            return Ok(None);
        };
        if write.peers.is_none() {
            return Ok(write.own.map(|out| (out, write.inj)));
        }
        // SAFETY: the caller's.
        unsafe {
            kernels.read_down(
                stream,
                residual,
                residual,
                Some(write),
                None,
                rd.partials,
                rd.rows,
                self.hc,
                self.n,
                self.rank,
                self.eps,
            )?;
        }
        Ok(None)
    }
}
