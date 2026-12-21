//! A residual of several streams in the dense pipeline (Q7 of `docs/dev/architecture/pipelines.md`):
//! the dense Qwen4's, whose every half block reads its input from the streams through a stream
//! mixer and writes its output back through it (`blocks/mixer.rs`). The part keeps the residual
//! in two buffers, `x` and `x2`: a read that takes the write of the half before goes from the
//! one to the other, so that every block of its launch reads the streams as they were. The write
//! of a half is pending until the next read (or the head's) takes it in.
//!
//! The reads are fused (two launches that stage the mixer's matrices), in pieces of
//! [`READ_ROWS`] rows; a device that cannot run them for the model's mixers reads through the
//! chain of separate kernels in place (`blocks/mixer.rs`), its products exact
//! (`ares_gpu::Kernels::matvec_exact`), in pieces as well. The MTP block reads every stream of
//! the residual after the last layer, where the step leaves it (`part/block.rs`); DFlash is
//! refused by name (not built for several streams yet). Split by layers, a device hands its
//! rows over with the write of its last half taken in, and every group of a step's rows starts
//! in `x`. Within the indexer's dense limit every row reads all its cells, which is what the
//! attention without the indexer computes; a row past it reads the cells the indexer selects
//! (`part/index.rs`).

use ares_gpu::{DevicePtr, Gpu, Kernels as _, MixerKernels as _, MixerMatrix, ReadWrite};
use ares_gpu::{LayerKernels as _, Stream as _};
use ares_runtime::ModelError;

use super::super::load::{BlockW, Mat, StreamMixerW};
use super::graph::Half;
use super::profile::Phase;
use super::scratch::READ_ROWS;
use super::{Part, Prepared, StepEnv};
use crate::blocks::invalid;
use crate::blocks::mixer::{Chain, Mixer, MixerWeights, Product, Read};
use crate::dense::DenseArchitecture;
use crate::dense::arch::{HalfKind, LayerHalf};

/// What a part of a residual of several streams keeps between its reads.
pub(super) struct Streams<B: Gpu> {
    pub(super) mixer: Mixer,
    pub(super) kernels: B::MixerKernels,
    /// Whether the device reads through the fused read; otherwise through the chain.
    fused: bool,
    /// Whether the residual is in `x2`.
    flipped: bool,
    /// The write of the half before: its output and its inject (offsets of the scratch).
    pending: Option<(u64, u64)>,
    /// Where the inject of the last read went.
    last_inj: u64,
}

impl<B: Gpu> Streams<B> {
    pub(super) fn new(mixer: Mixer, kernels: B::MixerKernels, fused: bool) -> Self {
        Self { mixer, kernels, fused, flipped: false, pending: None, last_inj: 0 }
    }
}

impl<B: Gpu> std::fmt::Debug for Streams<B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Streams").field("mixer", &self.mixer).finish_non_exhaustive()
    }
}

impl<B: Gpu, A: DenseArchitecture> Part<B, A> {
    fn streams(&self) -> Result<&Streams<B>, ModelError> {
        self.streams.as_ref().ok_or_else(|| invalid("a part of one stream read its streams"))
    }

    fn mixer_weights(&self, m: &StreamMixerW, inject: bool) -> MixerWeights {
        let matrix = |m: &Mat| MixerMatrix { ptr: self.w.mat(m), ty: m.ty };
        MixerWeights {
            norm: self.w.at(m.norm),
            down: matrix(&m.down),
            up: matrix(&m.up),
            inject: m.inject.as_ref().filter(|_| inject).map(matrix),
        }
    }

    /// The values of a row of the residual: every stream's.
    pub(crate) fn residual_width(&self) -> u32 {
        self.streams.as_ref().map_or(self.d, |st| st.mixer.hc * self.d)
    }

    /// The rows being enqueued of the residual, where the reads so far left them, and of the
    /// other buffer.
    pub(super) fn residual(&self) -> (DevicePtr, DevicePtr) {
        let width = self.residual_width();
        let (x, x2) = (self.rows(self.s.x, width), self.rows(self.s.x2, width));
        match self.streams.as_ref().is_some_and(|s| s.flipped) {
            true => (x2, x),
            false => (x, x2),
        }
    }

    /// The residual of the rows being enqueued, with the pending write taken in, for the device
    /// after under a layer split: the write alone, in place, behind the last half of this
    /// device's layers.
    pub(super) fn streams_hand_over(
        &mut self,
        env: &StepEnv<'_, B>,
    ) -> Result<DevicePtr, ModelError> {
        let (r, _) = self.residual();
        let st = self.streams()?;
        if let Some((own, inj)) = st.pending {
            let (mix, n) = (st.mixer, env.dims.n_rows);
            let write = ReadWrite {
                own: Some(self.rows(own, self.d)),
                inj: self.rows(inj, mix.hc),
                peers: None,
            };
            let partials = self.at(self.s.partials);
            // SAFETY: the residual holds the rows being enqueued of every stream, the output
            // and the inject theirs.
            unsafe {
                if !st.fused {
                    let own = self.rows(own, self.d);
                    st.kernels.stream_write(env.stream, r, own, write.inj, n, mix.hc, mix.n)?;
                } else {
                    st.kernels.read_down(
                        env.stream,
                        r,
                        r,
                        Some(write),
                        None,
                        partials,
                        n,
                        mix.hc,
                        mix.n,
                        mix.rank,
                        mix.eps,
                    )?;
                }
            }
        }
        if let Some(st) = &mut self.streams {
            st.pending = None;
        }
        Ok(r)
    }

    /// The residual of the device before arrived in `x`: nothing is pending.
    pub(super) fn streams_received(&mut self) {
        self.streams_begin();
    }

    /// Starts a step: the embedding is written into `x`.
    pub(super) fn streams_begin(&mut self) {
        if let Some(st) = &mut self.streams {
            (st.flipped, st.pending) = (false, None);
        }
    }

    /// The embedding of the step's rows, which the gather left in `xn` (`d` values a row), in
    /// every stream of the residual: the write of the embedding into zeroed streams, as the
    /// mixture's first part writes it.
    pub(super) fn embed_into_streams(&mut self, env: &StepEnv<'_, B>) -> Result<(), ModelError> {
        let st = self.streams()?;
        let (stream, n) = (env.stream, env.dims.n_rows);
        let (x, xn, zeros) = (self.at(self.s.x), self.at(self.s.xn), self.at(self.s.zeros));
        let (hc, d) = (st.mixer.hc, self.d);
        // SAFETY: `x` holds the step's rows of every stream, `xn` its rows of one, `zeros` its
        // injects.
        unsafe {
            stream.fill(x, 0, (u64::from(n) * u64::from(hc * d) * 4) as usize)?;
            st.kernels.stream_write(stream, x, xn, zeros, n, hc, d)?;
        }
        Ok(())
    }

    /// Under a tensor split, the sum of the devices' partial results of the rows being enqueued
    /// (in `merged`) into the streams: the first sum (`of` none) is the embedding, written into
    /// zeroed streams as [`Part::embed_into_streams`] writes it; every later one the output of
    /// half `of`, written in place with the inject of that half's read (the groups of a step
    /// pass a half one after the other, so the read of the next half may have run for another
    /// group). Nothing is left pending, so the read behind it reads the streams where they are.
    pub(super) fn streams_from_merged(
        &mut self,
        env: &StepEnv<'_, B>,
        of: Option<Half>,
    ) -> Result<(), ModelError> {
        let Some(half) = of else {
            let st = self.streams()?;
            let (stream, n, hc, d) = (env.stream, env.dims.n_rows, st.mixer.hc, self.d);
            let (x, merged) = (self.residual().0, self.rows(self.s.merged, d));
            let zeros = self.rows(self.s.zeros, hc);
            // SAFETY: `x` holds the rows being enqueued of every stream, `merged` their rows of
            // one, `zeros` their injects.
            unsafe {
                stream.fill(x, 0, (u64::from(n) * u64::from(hc * d) * 4) as usize)?;
                st.kernels.stream_write(stream, x, merged, zeros, n, hc, d)?;
            }
            return Ok(());
        };
        let inj = if half == Half::Mixer { self.s.inj_a } else { self.s.inj_f };
        let st = self.streams.as_mut().ok_or_else(|| invalid("no streams"))?;
        st.pending = Some((self.s.merged, inj));
        self.streams_hand_over(env)?;
        Ok(())
    }

    /// Reads the input of `half` from the streams through the half's mixer, with the pending
    /// write of the half before, and prepares it for the half's products
    /// ([`DenseArchitecture::read_half`] of an architecture with several streams).
    pub(crate) fn stream_read(
        &mut self,
        env: &StepEnv<'_, B>,
        half: &LayerHalf<'_>,
    ) -> Result<(), ModelError> {
        let (block, which) = match &half.kind {
            HalfKind::Recurrent { block, .. } | HalfKind::Attention { block, .. } => {
                (*block, Half::Mixer)
            }
            HalfKind::Ffn { block, .. } => (*block, Half::Ffn),
        };
        self.stream_read_alone(env, block, which)?;
        let readers =
            self.readers(block, which).ok_or_else(|| invalid("a half with no readers"))?;
        let (stream, n) = (env.stream, env.dims.n_rows);
        let xn = self.rows(self.s.xn, self.d);
        // SAFETY: `xn` holds the step's rows of `d` values; the scratch the prepared forms of the
        // widest input.
        unsafe { self.prepare(stream, xn, self.d, n, readers.mats(), Prepared::default()) }
    }

    /// The read of half `which` of `block` from the streams through the half's mixer, with the
    /// pending write: the half's input in `xn` and its inject, which the write after the half
    /// takes. Under a tensor split a device that holds nothing of a half reads it as well, for
    /// the inject (the streams of every device take the same writes).
    pub(super) fn stream_read_alone(
        &mut self,
        env: &StepEnv<'_, B>,
        block: &BlockW,
        which: Half,
    ) -> Result<(), ModelError> {
        let i = self
            .w
            .blocks
            .iter()
            .position(|b| b.layer == block.layer)
            .ok_or_else(|| invalid("a half of a block this device does not hold"))?;
        let mixers = self.w.streams.as_ref().ok_or_else(|| invalid("no stream mixers"))?;
        let mixer = mixers.blocks[i][usize::from(which == Half::Ffn)];
        let inj = if which == Half::Mixer { self.s.inj_a } else { self.s.inj_f };
        self.read_streams(env, &mixer, Some(inj))
    }

    /// The half's output (in the partial rows) and its inject wait for the next read
    /// ([`DenseArchitecture::write_half`] of an architecture with several streams).
    pub(crate) fn stream_pend(&mut self) -> Result<(), ModelError> {
        let p = self.s.p;
        let st = self.streams.as_mut().ok_or_else(|| invalid("no streams"))?;
        st.pending = Some((p, st.last_inj));
        Ok(())
    }

    /// The rows whose logits are wanted, read from the streams through the head's mixer with
    /// the write of the last half, into the head's input
    /// ([`DenseArchitecture::read_head`] of an architecture with several streams).
    pub(crate) fn stream_head(&mut self, env: &StepEnv<'_, B>) -> Result<(), ModelError> {
        let mixers = self.w.streams.as_ref().ok_or_else(|| invalid("no stream mixers"))?;
        let head = mixers.head.ok_or_else(|| invalid("no mixer of the head on this device"))?;
        self.read_streams(env, &head, None)?;
        let (stream, dims) = (env.stream, env.dims);
        // SAFETY: `xn` holds the step's rows of `d` values, `picked` `logit_rows` rows (`n_out`
        // is checked against it).
        unsafe {
            self.layers.gather_rows(
                stream,
                env.step,
                dims,
                self.at(self.s.xn),
                None,
                self.at(self.s.picked),
                self.d,
                self.eps,
            )?;
        }
        self.mark(stream, Phase::Layers)
    }

    /// The final mix of a draft block of the model's kind (`part/block.rs`): every row read
    /// through the block's mixer in front of the model's head, with the write of the last half.
    /// Returns where the residual of the rows is then (every stream) and the mix (`d` values a
    /// row, in `xn`).
    pub(super) fn block_final(
        &mut self,
        env: &StepEnv<'_, B>,
    ) -> Result<(DevicePtr, DevicePtr), ModelError> {
        let mixers = self.w.streams.as_ref().ok_or_else(|| invalid("no stream mixers"))?;
        let head = mixers.head.ok_or_else(|| invalid("no final mixer of the draft block"))?;
        self.read_streams(env, &head, None)?;
        Ok((self.residual().0, self.at(self.s.xn)))
    }

    /// The read of `mixer` for every row of the step, in pieces of [`READ_ROWS`] rows, with
    /// the pending write: the mixed input's values in `xn` (`d` a row), the inject in `inj`
    /// where given.
    fn read_streams(
        &mut self,
        env: &StepEnv<'_, B>,
        mixer: &StreamMixerW,
        inj: Option<u64>,
    ) -> Result<(), ModelError> {
        let (stream, n) = (env.stream, env.dims.n_rows);
        let weights = self.mixer_weights(mixer, inj.is_some());
        let st = self.streams()?;
        let (mix, hc, d) = (st.mixer, u64::from(st.mixer.hc), u64::from(self.d));
        let write = st.pending.map(|(own, inj)| (self.rows(own, self.d), self.rows(inj, mix.hc)));
        let (src, other) = self.residual();
        let fused = st.fused;
        // The chain reads and writes in place; the fused read goes to the other buffer.
        let dst = if write.is_some() && fused { other } else { src };
        let (sxn, partials, sm) =
            (self.at(self.s.sxn), self.at(self.s.partials), self.at(self.s.sm));
        let xn = self.rows(self.s.xn, self.d);
        let mut row0 = 0u32;
        while row0 < n {
            let rows = READ_ROWS.min(n - row0);
            let at = u64::from(row0);
            let read = Read {
                write: write.map(|(own, inj)| ReadWrite {
                    own: Some(own.offset(at * d * 4)),
                    inj: inj.offset(at * hc * 4),
                    peers: None,
                }),
                xn: sxn,
                partials,
                m: sm,
                inj: inj.map(|inj| self.rows(inj, mix.hc).offset(at * hc * 4)),
                rows,
            };
            let width = hc * d * 4;
            let st = self.streams()?;
            // SAFETY: the residual's buffers hold the step's rows of every stream, the read's
            // buffers `READ_ROWS` rows, `xn` the step's rows of one stream; the weights are in
            // the arena.
            unsafe {
                if fused {
                    mix.fused_read::<B>(
                        &st.kernels,
                        stream,
                        &weights,
                        (src.offset(at * width), dst.offset(at * width)),
                        &read,
                        None,
                    )?;
                } else {
                    self.chain_read(env, mixer, &weights, src.offset(at * width), read, row0)?;
                }
                // The mixed input's values, which the read leaves behind its activations.
                let values = sm.offset(ares_quant::act::Layout::of(d * u64::from(rows)).values_at);
                stream.copy(xn.offset(at * d * 4), values, (u64::from(rows) * d * 4) as usize)?;
            }
            row0 += rows;
        }
        let st = self.streams.as_mut().ok_or_else(|| invalid("no streams"))?;
        st.flipped ^= write.is_some() && fused;
        st.pending = None;
        if let Some(inj) = inj {
            st.last_inj = inj;
        }
        self.mark(stream, Phase::Layers)
    }

    /// The read of `rd.rows` rows at `residual` through the chain of separate kernels, in place:
    /// the normed streams as activations in `sxn`, whose values the exact products read.
    ///
    /// # Safety
    ///
    /// `residual` holds the rows of every stream, the read's buffers [`READ_ROWS`] rows; the
    /// weights are in the arena.
    unsafe fn chain_read(
        &self,
        env: &StepEnv<'_, B>,
        mixer: &StreamMixerW,
        weights: &MixerWeights,
        residual: DevicePtr,
        mut rd: Read,
        row0: u32,
    ) -> Result<(), ModelError> {
        let st = self.streams()?;
        let (mix, stream, rows) = (st.mixer, env.stream, rd.rows);
        let values = |at: u64, n: u32| {
            let layout = ares_quant::act::Layout::of(u64::from(n) * u64::from(rows));
            self.at(at).offset(layout.values_at)
        };
        rd.xn = values(self.s.sxn, mix.hc * self.d);
        let chain = Chain {
            xn_in: self.at(self.s.sxn),
            down: self.at(self.s.down),
            lo: values(self.s.lo, mix.rank),
            lo_in: self.at(self.s.lo),
            gate: self.at(self.s.mgate),
        };
        let product = |which: Product, input: DevicePtr, output: DevicePtr| {
            let m = match which {
                Product::Down => &mixer.down,
                Product::Up => &mixer.up,
                Product::Inject => mixer.inject.as_ref().ok_or_else(|| invalid("no inject"))?,
            };
            let src = match which {
                Product::Up => values(self.s.lo, mix.rank),
                Product::Down | Product::Inject => values(self.s.sxn, mix.hc * self.d),
            };
            // SAFETY: the read's; the matrix is in the arena as the file stores it.
            unsafe {
                self.kernels.matvec_exact(
                    stream,
                    m.ty,
                    self.w.mat(m),
                    input,
                    output,
                    m.n_in,
                    m.n_out,
                    rows,
                )?;
                self.lora_add_rows(stream, m, src, output, rows, row0)
            }
        };
        // SAFETY: the caller's.
        unsafe {
            mix.chain_read::<B>(&st.kernels, stream, weights, residual, &rd, &chain, &product)
        }
    }
}
