//! A part that is the model's MTP block (section 4 of the specification):
//! one layer of the attention kind with a mixture of experts of its own, as a
//! model of one layer whose residual comes from elsewhere and whose output
//! head is the model's.
//!
//! Such a part runs steps of its own next to the steps of the part that holds
//! the model's head, on the same device and stream: links of up to
//! [`MAX_BATCH`] rows on the decode kernels, and rows that only write keys in
//! steps as wide as the part was opened for, on the many-row kernels where they
//! are wider. Besides what every part does it has:
//!
//! - **The input.** A row starts from a residual (the trunk's after its last
//!   layer, or the block's own of the link before) and the embedding of the
//!   token it is paired with ([`Part::mtp_input`]):
//!
//!   ```text
//!   e     = fc_embedding (rms(embedding) * norm_embedding)
//!   hn[c] = rms(residual[c]) * norm_hidden[c]
//!   R[c]  = fc_hidden hn[c] + e
//!   ```
//!
//!   The MTP driver gathers the embeddings on the device (`blocks/mtp.rs`);
//!   `e` is added to every stream by the stream write. A block on a plain residual
//!   (Mistral 5 Nano's, [`BlockResidual::Plain`]) has one stream, and in the residual's place the
//!   state behind the norm in front of the head; its file has both projections side by side in
//!   one matrix, whose product over the two inputs is this sum.
//! - **Steps one after the other without the host.** The driver enqueues a
//!   chain's links and the rows that follow the model back to back, so the
//!   part sends each step's record and plan from a buffer of a ring
//!   ([`Part::set_inbox_ring`]) that it writes again only when the device has
//!   read it.
//! - **Rows that only write.** A cell of the block the model has passed gets
//!   its keys and values and the indexer's key and reads nothing
//!   ([`Part::enqueue_keys`]): the first half of the layer up to the write,
//!   without the queries, the attention and the mixture of experts.
//! - **A state that can be put back.** The links of a chain behind the first
//!   are provisional: the indexer's carried keys of a sequence are saved before
//!   them and restored behind them ([`Part::save_slot`], [`Part::restore_slot`]);
//!   keys and values of their cells are overwritten when the model has passed.
//! - **Experts that VRAM may not hold.** The block's experts are a drafter's
//!   layer of the expert store, in the tiers by their heat. A link leaves out a
//!   pick that has no slot (the router's pruning, rule skip, the others'
//!   weights renormalised, from the slot table at the start of every link,
//!   `PartPrune::drafter`), and counts every pick on the device; the host
//!   reads the counts after the step ([`Part::enqueue_pick_counts`],
//!   [`Part::pick_counts`]) and hands them to the store as heat.

use ares_core::Ledger;
use ares_gpu::{DevicePtr, MAX_BATCH};
use ares_runtime::ModelError;

use super::super::indexer_of;
use super::core;
use super::{
    ActivationForm, MTP_KV, Options, Part, PartShape, Role, StepEnv, WeightLayout, invalid, wide,
};
use crate::mixture::backend::prelude::*;
use crate::mixture::load::{DeviceWeights, Mat, MixerW};
use crate::mixture::prune::PartPrune;
use crate::pipeline::{BlockResidual, Shape, StreamsBlockTensors};
use ares_gpu::Cuda;

/// The buffers of the ring a part that runs an MTP block sends the records and
/// the plans of its steps from.
const INBOX_RING: usize = 8;

/// The buffers of an MTP block's input, for the most rows of a step of the part.
pub(super) struct State<B: MixtureGpu = Cuda> {
    scratch: B::DeviceBuffer,
    /// Offsets in the scratch: the normed values (`rows * D` f32), the
    /// projected embeddings (`rows * N`), the input of the block
    /// (`rows * D`), and the activations of up to `rows` rows of `N` values
    /// prepared for a product: quantized (`act`) and, for a wide step whose
    /// products read f16, in f16 (`act_f16`).
    normed: u64,
    e: u64,
    input: u64,
    act: u64,
    act_f16: u64,
    rows: u32,
    /// The state of every sequence slot as it was saved.
    saved: B::DeviceBuffer,
    /// The picks of the block's router per expert since they were last read (u32 each), on
    /// the device and as the host reads them.
    counts: B::DeviceBuffer,
    counts_host: B::PinnedBuffer,
}

impl<B: MixtureGpu> State<B> {
    /// Where the device counts the router's picks.
    pub(super) fn counts(&self) -> DevicePtr {
        self.counts.ptr()
    }
}

/// Where the buffers of an MTP block's input lie in their scratch ([`State`]), and what the block
/// takes beside a part of one layer.
struct Room {
    e: u64,
    input: u64,
    act: u64,
    act_f16: u64,
    /// The bytes of the scratch, of the saved state and of the counts of picks.
    scratch: u64,
    saved: u64,
    counts: u64,
}

impl Room {
    fn of<B: MixtureGpu>(c: &Shape, opts: &Options, slot_bytes: u64) -> Self {
        let rows = u64::from(opts.max_rows);
        let (row, n) = (c.wide() as u64 * 4, c.n_embd as u32);
        let e = rows * row;
        let input = e + rows * u64::from(n) * 4;
        let act = (input + rows * row).next_multiple_of(ares_cuda::Kernels::ACTIVATION_LINE);
        // The projections of a wide step take up to `rows` rows of `N` values at a time,
        // a link's eight at a time.
        let act_rows = opts.max_rows.max(MAX_BATCH);
        let act_f16 = (act + B::Kernels::quantized_activation_bytes(n, act_rows))
            .next_multiple_of(ares_cuda::Kernels::ACTIVATION_LINE);
        let f16_bytes = if opts.max_rows > MAX_BATCH {
            B::Kernels::prefill_activation_bytes(ares_gpu::PrefillPath::F16, n, opts.max_rows)
        } else {
            0
        };
        let scratch = act_f16 + f16_bytes;
        let saved = slot_bytes * u64::from(opts.max_slots);
        let counts = c.experts().count as u64 * 4;
        Self { e, input, act, act_f16, scratch, saved, counts }
    }

    fn bytes(&self) -> u64 {
        self.scratch + self.saved + self.counts
    }
}

/// The bytes an MTP block's part of `c` with the options `opts` takes beside those of any part of
/// that shape: what [`Part::open_mtp`] reserves beside [`Part::assemble`].
pub(in crate::mixture) fn own_bytes<B: MixtureGpu>(
    c: &Shape,
    opts: &Options,
    slot_bytes: u64,
) -> u64 {
    Room::of::<B>(c, opts, slot_bytes).bytes() + PartPrune::<B>::drafter_bytes(c.experts().count)
}

impl<B: MixtureGpu> Part<B> {
    /// Builds the part of an MTP block: `c` is the block as a model of one
    /// layer ([`Shape::draft_block`]), `w` its weights, and `output` the
    /// model's output head on `device` with its description
    /// ([`Part::output`] of the part that holds it, which must outlive this
    /// one). `opts.max_rows` is the most rows of a step that only writes keys;
    /// a link has at most `opts.logit_rows`, which must be at most
    /// [`MAX_BATCH`]: links run the decode kernels.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn open_mtp(
        name: &str,
        c: &Shape,
        w: &StreamsBlockTensors<'_>,
        opts: &Options,
        index: usize,
        output: (Mat, DevicePtr),
        device: &B::Device,
        ledger: &mut Ledger,
    ) -> Result<Self, ModelError> {
        if c.n_layer() != 1 || !c.is_attention(0) || c.lookup.is_some() {
            return Err(invalid("an MTP block is one attention layer without the n-gram block"));
        }
        if opts.logit_rows > MAX_BATCH || opts.max_rows < opts.logit_rows {
            return Err(invalid(format!(
                "an MTP block runs links of up to {MAX_BATCH} rows, not {}, in steps of at \
                 least as many rows, not {}",
                opts.logit_rows, opts.max_rows
            )));
        }
        let window = opts.mtp_window.cells;
        if window > 0 && window < indexer_of(c).dense_limit() as u32 {
            return Err(invalid(format!(
                "an MTP block's links over a window of {window} cells, fewer than the {} cells \
                 a row reads in whole",
                indexer_of(c).dense_limit()
            )));
        }
        // The block's K and V are in 4 bits, whatever the model's, and lie where
        // the model's lie: those of the pages from `opts.near_pages` on in host
        // memory ([`Part::open_far`]), so that the VRAM is the experts'.
        let opts = &Options { kv: MTP_KV, prune: None, lora: None, ..opts.clone() };
        let shape = PartShape::whole(c, 0..1, true);
        let f = Self::frame(c, opts, &shape, device)?;
        let weights =
            DeviceWeights::load_block(name, device, ledger, c, w, output, opts.lora.clone())?;
        let mut part = Self::assemble(
            c,
            opts,
            index,
            Role::Whole,
            true,
            f,
            weights,
            device,
            ledger,
            false,
            &format!("{name} MTP block"),
        )?;
        let room = Room::of::<B>(c, opts, part.f.slot_bytes);
        ledger.reserve(format!("{name} MTP block input"), room.bytes())?;
        let counts = B::DeviceBuffer::new(device, room.counts)?;
        counts.write(0, &vec![0u8; room.counts as usize])?;
        part.mtp = Some(State {
            scratch: B::DeviceBuffer::new(device, room.scratch)?,
            normed: 0,
            e: room.e,
            input: room.input,
            act: room.act,
            act_f16: room.act_f16,
            rows: opts.max_rows,
            // Nothing for an indexer that scores every cell alone, which carries no state.
            saved: B::DeviceBuffer::new(device, room.saved.max(16))?,
            counts,
            counts_host: B::PinnedBuffer::new(device, room.counts as usize)?,
        });
        part.prune = Some(PartPrune::drafter(name, device, ledger, c.experts().count)?);
        if w.residual == BlockResidual::Plain {
            part.leave_states();
        }
        part.set_inbox_ring(device, INBOX_RING)?;
        part.measure_mixers();
        part.measure_experts(&[w.layer.ffn.experts()]);
        Ok(part)
    }

    /// The model's output head on this part's device and its description, for
    /// an MTP block on the same device; `None` for a part without the head.
    pub(crate) fn output(&self) -> Option<(Mat, DevicePtr)> {
        if self.role == Role::Worker { None } else { self.w.output() }
    }

    /// Enqueues the input of an MTP block for `rows` rows and returns where
    /// it is (`rows * D` f32, valid until the next call): what
    /// [`StepEnv::inbound`] of the block's step names. `residual` addresses
    /// the rows' residuals on this device (`rows * D` f32) and `embeddings`
    /// the embeddings of the paired tokens (`rows * N` f32).
    ///
    /// # Safety
    ///
    /// `residual` and `embeddings` must address their values on this part's
    /// device, 16-byte aligned, and stay as they are until the launches have
    /// run.
    pub unsafe fn mtp_input(
        &mut self,
        stream: &B::Stream,
        residual: DevicePtr,
        embeddings: DevicePtr,
        rows: u32,
    ) -> Result<DevicePtr, ModelError> {
        let (n, hc, eps) = (self.n, self.hc, self.eps);
        let input = self.w.mtp_in.ok_or_else(|| invalid("the part is no MTP block"))?;
        let zeros = self.at(self.f.s.zeros);
        let block = self.mtp.as_ref().ok_or_else(|| invalid("the part is no MTP block"))?;
        if rows == 0 || rows > block.rows {
            return Err(invalid(format!(
                "the input of an MTP block for {rows} rows, of at most {}",
                block.rows
            )));
        }
        let at = |offset: u64| block.scratch.ptr().offset(offset);
        let (normed, e, out) = (at(block.normed), at(block.e), at(block.input));
        // SAFETY: the scratch holds `block.rows` rows of `D` values in each of `normed`
        // and `input`, of `N` values in `e`; the rest is the caller's guarantee.
        unsafe {
            // e, once per row.
            self.kernels.rms_norm_f32(
                stream,
                embeddings,
                self.w.at(input.norm_embedding),
                normed,
                n,
                rows,
                eps,
            )?;
            self.mtp_project(stream, &input.fc_embedding, normed, e, rows, Self::is_wide(rows))?;
            // The residual, every stream normed by itself, then each stream
            // through its projection, and `e` added to every stream (the
            // write adds `e * 2 sigmoid(0)`, which is `e`).
            self.q4.mixer.stream_norm(
                stream,
                residual,
                self.w.at(input.norm_hidden),
                normed,
                rows,
                hc,
                n,
                eps,
            )?;
            self.mtp_project(
                stream,
                &input.fc_hidden,
                normed,
                out,
                rows * hc,
                Self::is_wide(rows),
            )?;
            self.q4.mixer.stream_write(stream, out, e, zeros, rows, hc, n)?;
        }
        Ok(out)
    }

    /// `y = m x` for `count` rows of f32 values at `x` (`N` a row) into `y`, through the
    /// block's buffers of prepared activations: eight rows at a time on the decode kernels,
    /// or (`wide`) as many rows at a time as the block's steps have, on the kernels a wide
    /// step of the model takes (a float matrix on [`Part::wide_float`]).
    ///
    /// # Safety
    ///
    /// `x` and `y` must address `count` rows of `N` f32 values on this part's device that
    /// nothing else writes until the launches have run.
    unsafe fn mtp_project(
        &self,
        stream: &B::Stream,
        m: &Mat,
        x: DevicePtr,
        y: DevicePtr,
        count: u32,
        wide: bool,
    ) -> Result<(), ModelError> {
        let block = self.mtp.as_ref().ok_or_else(|| invalid("the part is no MTP block"))?;
        let (act, act_f16) =
            (block.scratch.ptr().offset(block.act), block.scratch.ptr().offset(block.act_f16));
        let n = self.n;
        let chunk = if wide { block.rows } else { MAX_BATCH };
        let mut done = 0;
        while done < count {
            let rows = (count - done).min(chunk);
            let (x, y) =
                (x.offset(u64::from(done * n) * 4), y.offset(u64::from(done * m.n_out) * 4));
            // SAFETY: the buffers hold `chunk` rows; the rest is the caller's guarantee.
            unsafe {
                if !Self::is_wide(rows) {
                    self.kernels.quantize_activations(stream, x, act, n, rows)?;
                    self.kernels.matvec(
                        stream,
                        m.ty,
                        self.w.mat(m),
                        act,
                        y,
                        m.n_in,
                        m.n_out,
                        rows,
                    )?;
                } else if wide::is_float(m.ty) {
                    self.kernels.prepare_activations(
                        stream,
                        ActivationForm::Int8,
                        x,
                        act,
                        n,
                        rows,
                    )?;
                    self.wide_float(stream, m, act, y, rows)?;
                } else {
                    let (layout, precision) = (WeightLayout::File, self.opts.precision);
                    let form = self.kernels.activation_form(m.ty, layout, precision, rows)?;
                    let input = if form == ActivationForm::F16 { act_f16 } else { act };
                    self.kernels.prepare_activations(stream, form, x, input, n, rows)?;
                    self.kernels.product(
                        stream,
                        m.ty,
                        layout,
                        precision,
                        self.w.mat(m),
                        input,
                        y,
                        m.n_in,
                        m.n_out,
                        rows,
                    )?;
                }
                self.lora_add(stream, m, x, y, rows)?;
            }
            done += rows;
        }
        Ok(())
    }

    /// Enqueues the first half of attention layer `i` for the rows of the
    /// step up to their keys: the read of the layer's mixer, keys and values
    /// into the pages, the indexer's keys. The rows read nothing and the
    /// layer's mixture of experts does not run. Between [`Part::begin`] and
    /// [`Part::end_keys`].
    pub fn enqueue_keys(&mut self, env: &StepEnv<'_, B>, i: usize) -> Result<(), ModelError> {
        let layer =
            *self.w.layers.get(i).ok_or_else(|| {
                invalid(format!("layer {i} of a part of {}", self.w.layers.len()))
            })?;
        let (MixerW::Attention(a), Some((mixer, _))) = (&layer.core, layer.mixers) else {
            return Err(invalid("only an attention layer with its mixers writes keys alone"));
        };
        let rows = env.record.dims().n_rows;
        let s = self.f.s;
        let write = self.take_write();
        self.read(
            env.stream,
            &mixer,
            write,
            Some(self.at(s.inj_a)),
            self.at(s.m),
            None,
            None,
            rows,
        )?;
        let at = self.f.attention[i].ok_or_else(|| invalid("not an attention layer"))?;
        core::follow(self, env, a, (i, at))
    }

    /// Ends a step whose rows only wrote keys ([`Part::enqueue_keys`]): no
    /// residual is written back and no head runs. What writing the keys
    /// reported is read with the next step that runs the whole layer
    /// ([`Part::end`]): the host does not wait between steps of this kind.
    pub fn end_keys(&mut self, env: &StepEnv<'_, B>) -> Result<(), ModelError> {
        if env.segments.iter().any(|s| !s.direct) {
            return Err(invalid("rows that only write keys are certain"));
        }
        self.pending = None;
        Ok(())
    }

    /// Enqueues a copy of the state of sequence slot `slot` (what the part
    /// carries of a sequence besides its pages) to where
    /// [`Part::restore_slot`] finds it.
    pub fn save_slot(&self, stream: &B::Stream, slot: u32) -> Result<(), ModelError> {
        let (state, saved, len) = self.slot_copy(slot)?;
        if len > 0 {
            // SAFETY: both ranges are one slot of buffers of `max_slots` slots.
            unsafe { stream.copy(saved, state, len)? };
        }
        Ok(())
    }

    /// Enqueues putting back the state of `slot` as [`Part::save_slot`] left
    /// it.
    pub fn restore_slot(&self, stream: &B::Stream, slot: u32) -> Result<(), ModelError> {
        let (state, saved, len) = self.slot_copy(slot)?;
        if len > 0 {
            // SAFETY: as in `save_slot`.
            unsafe { stream.copy(state, saved, len)? };
        }
        Ok(())
    }

    /// Enqueues the copy of the picks the block's router counted to where
    /// [`Part::pick_counts`] reads them once the stream has run it, and starts
    /// the counts again.
    pub fn enqueue_pick_counts(&self, stream: &B::Stream) -> Result<(), ModelError> {
        let block = self.mtp.as_ref().ok_or_else(|| invalid("the part is no MTP block"))?;
        let len = block.counts_host.len();
        // SAFETY: both buffers hold a count per expert and live as long as the part; the
        // host reads its copy only after the stream has run the copy.
        unsafe {
            stream.copy_to_host(block.counts_host.as_ptr().cast_mut(), block.counts.ptr(), len)?;
            stream.fill(block.counts.ptr(), 0, len)?;
        }
        Ok(())
    }

    /// The picks per expert of the block's router that the last
    /// [`Part::enqueue_pick_counts`] copied: read once the stream has run it.
    pub fn pick_counts(&self) -> Vec<u32> {
        let Some(block) = &self.mtp else { return Vec::new() };
        block.counts_host.as_chunks::<4>().0.iter().map(|b| u32::from_le_bytes(*b)).collect()
    }

    fn slot_copy(&self, slot: u32) -> Result<(DevicePtr, DevicePtr, usize), ModelError> {
        let block = self.mtp.as_ref().ok_or_else(|| invalid("the part is no MTP block"))?;
        if slot >= self.opts.max_slots {
            return Err(invalid(format!("slot {slot} of {}", self.opts.max_slots)));
        }
        let at = u64::from(slot) * self.f.slot_bytes;
        Ok((self.state.ptr().offset(at), block.saved.ptr().offset(at), self.f.slot_bytes as usize))
    }
}
