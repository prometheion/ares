//! A part that is the model's MTP block (section 4 of the specification):
//! one layer of the attention kind with a mixture of experts of its own, as a
//! model of one layer whose residual comes from elsewhere and whose output
//! head is the model's.
//!
//! Such a part runs steps of its own, of up to [`MAX_BATCH`] rows, next to the
//! steps of the part that holds the model's head, on the same device and
//! stream. Besides what every part does it has:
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
//!   `e` is added to every stream by the stream write.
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
use ares_cuda::{Device, DeviceBuffer, DevicePtr, Kernels, MAX_BATCH, PinnedBuffer, Stream};
use ares_runtime::ModelError;

use super::{Frame, MTP_KV, Options, Part, PartShape, Role, StepEnv, invalid};
use crate::qwen4exp::Config;
use crate::qwen4exp::device::load::{CoreW, DeviceWeights, Mat};
use crate::qwen4exp::device::prune::PartPrune;
use crate::qwen4exp::weights::MtpWeights;

/// The buffers of the ring a part that runs an MTP block sends the records and
/// the plans of its steps from.
const INBOX_RING: usize = 8;

/// The buffers of an MTP block's input, for [`MAX_BATCH`] rows.
pub(super) struct State {
    scratch: DeviceBuffer,
    /// Offsets in the scratch: the normed values (`rows * D` f32), the
    /// projected embeddings (`rows * N`), the input of the block
    /// (`rows * D`), and quantized activations of [`MAX_BATCH`] rows of `N`
    /// values.
    normed: u64,
    e: u64,
    input: u64,
    act: u64,
    /// The state of every sequence slot as it was saved.
    saved: DeviceBuffer,
    /// The picks of the block's router per expert since they were last read (u32 each), on
    /// the device and as the host reads them.
    counts: DeviceBuffer,
    counts_host: PinnedBuffer,
}

impl State {
    /// Where the device counts the router's picks.
    pub(super) fn counts(&self) -> DevicePtr {
        self.counts.ptr()
    }
}

impl Part {
    /// Builds the part of an MTP block: `c` is the block as a model of one
    /// layer (`reference::mtp_config`), `w` its weights, and `output` the
    /// model's output head on `device` with its description
    /// ([`Part::output`] of the part that holds it, which must outlive this
    /// one). `opts.max_rows` must be at most [`MAX_BATCH`]: the block runs the
    /// decode kernels.
    pub(crate) fn open_mtp(
        c: &Config,
        w: &MtpWeights<'_>,
        opts: &Options,
        index: usize,
        output: (Mat, DevicePtr),
        device: &Device,
        ledger: &mut Ledger,
    ) -> Result<Self, ModelError> {
        if c.n_layer != 1 || !c.is_attention(0) || c.ngram.is_some() {
            return Err(invalid("an MTP block is one attention layer without the n-gram block"));
        }
        if opts.max_rows > MAX_BATCH {
            return Err(invalid(format!(
                "an MTP block runs steps of up to {MAX_BATCH} rows, not {}",
                opts.max_rows
            )));
        }
        // The block's K and V are in 4 bits, whatever the model's, and lie where
        // the model's lie: those of the pages from `opts.near_pages` on in host
        // memory ([`Part::open_far`]), so that the VRAM is the experts'.
        let opts = &Options { kv: MTP_KV, prune: None, ..opts.clone() };
        let shape = PartShape::whole(c, 0..1, true);
        let f = Frame::new(c, opts, &shape, device.info().multiprocessors)?;
        let weights = DeviceWeights::load_block(device, ledger, c, w, output)?;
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
            "qwen4exp MTP block",
        )?;
        let rows = u64::from(MAX_BATCH);
        let row = c.wide() as u64 * 4;
        let (normed, e, input) = (0, rows * row, 2 * rows * row);
        let act = 3 * rows * row;
        let len = act + Kernels::quantized_activation_bytes(c.n_embd as u32, MAX_BATCH);
        let saved = part.f.slot_bytes * u64::from(opts.max_slots);
        let count_bytes = c.experts.count as u64 * 4;
        ledger.reserve("qwen4exp MTP block input", len + saved + count_bytes)?;
        let counts = DeviceBuffer::new(device, count_bytes)?;
        counts.write(0, &vec![0u8; count_bytes as usize])?;
        part.mtp = Some(State {
            scratch: DeviceBuffer::new(device, len)?,
            normed,
            e,
            input,
            act,
            saved: DeviceBuffer::new(device, saved)?,
            counts,
            counts_host: PinnedBuffer::new(device, count_bytes as usize)?,
        });
        part.prune = Some(PartPrune::drafter(device, ledger, c.experts.count)?);
        part.set_inbox_ring(device, INBOX_RING)?;
        part.measure_experts(&[&w.layer.moe]);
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
        stream: &Stream,
        residual: DevicePtr,
        embeddings: DevicePtr,
        rows: u32,
    ) -> Result<DevicePtr, ModelError> {
        let (n, hc, eps) = (self.n, self.hc, self.eps);
        let input = self.w.mtp_in.ok_or_else(|| invalid("the part is no MTP block"))?;
        let zeros = self.at(self.f.s.zeros);
        let block = self.mtp.as_mut().ok_or_else(|| invalid("the part is no MTP block"))?;
        if rows == 0 || rows > MAX_BATCH {
            return Err(invalid(format!("the input of an MTP block for {rows} rows")));
        }
        let at = |offset: u64| block.scratch.ptr().offset(offset);
        // SAFETY: every section of the scratch holds `MAX_BATCH` rows of `D`
        // values; the rest is the caller's guarantee.
        unsafe {
            let project = |m: &Mat, from: u64, to: u64, count: u32| -> Result<(), ModelError> {
                let mut done = 0;
                while done < count {
                    let batch = (count - done).min(MAX_BATCH);
                    let x = at(from + u64::from(done * n) * 4);
                    self.kernels.quantize_activations(stream, x, at(block.act), n, batch)?;
                    self.kernels.matvec(
                        stream,
                        m.ty,
                        self.w.mat(m),
                        at(block.act),
                        at(to + u64::from(done * n) * 4),
                        m.n_in,
                        m.n_out,
                        batch,
                    )?;
                    done += batch;
                }
                Ok(())
            };
            // e, once per row.
            self.kernels.rms_norm_f32(
                stream,
                embeddings,
                self.w.at(input.norm_embedding),
                at(block.normed),
                n,
                rows,
                eps,
            )?;
            project(&input.fc_embedding, block.normed, block.e, rows)?;
            // The residual, every stream normed by itself, then each stream
            // through its projection, and `e` added to every stream (the
            // write adds `e * 2 sigmoid(0)`, which is `e`).
            self.q4.stream_norm(
                stream,
                residual,
                self.w.at(input.norm_hidden),
                at(block.normed),
                rows,
                hc,
                n,
                eps,
            )?;
            project(&input.fc_hidden, block.normed, block.input, rows * hc)?;
            self.q4.stream_write(stream, at(block.input), at(block.e), zeros, rows, hc, n)?;
        }
        Ok(at(block.input))
    }

    /// Enqueues the first half of attention layer `i` for the rows of the
    /// step up to their keys: the read of the layer's mixer, keys and values
    /// into the pages, the indexer's keys. The rows read nothing and the
    /// layer's mixture of experts does not run. Between [`Part::begin`] and
    /// [`Part::end_keys`].
    pub fn enqueue_keys(&mut self, env: &StepEnv<'_>, i: usize) -> Result<(), ModelError> {
        let layer =
            *self.w.layers.get(i).ok_or_else(|| {
                invalid(format!("layer {i} of a part of {}", self.w.layers.len()))
            })?;
        let (CoreW::Attention(a), Some((mixer, _))) = (&layer.core, layer.mixers) else {
            return Err(invalid("only an attention layer with its mixers writes keys alone"));
        };
        let rows = env.record.dims().n_rows;
        let s = self.f.s;
        let write = self.take_write();
        self.read(env.stream, &mixer, write, Some(self.at(s.inj_a)), self.at(s.m), None, rows)?;
        self.attend_rows(env, i, a, true)
    }

    /// Ends a step whose rows only wrote keys ([`Part::enqueue_keys`]): no
    /// residual is written back and no head runs. What writing the keys
    /// reported is read with the next step that runs the whole layer
    /// ([`Part::end`]): the host does not wait between steps of this kind.
    pub fn end_keys(&mut self, env: &StepEnv<'_>) -> Result<(), ModelError> {
        if env.segments.iter().any(|s| !s.direct) {
            return Err(invalid("rows that only write keys are certain"));
        }
        self.pending = None;
        Ok(())
    }

    /// Enqueues a copy of the state of sequence slot `slot` (what the part
    /// carries of a sequence besides its pages) to where
    /// [`Part::restore_slot`] finds it.
    pub fn save_slot(&self, stream: &Stream, slot: u32) -> Result<(), ModelError> {
        let (state, saved, len) = self.slot_copy(slot)?;
        // SAFETY: both ranges are one slot of buffers of `max_slots` slots.
        unsafe { stream.copy(saved, state, len)? };
        Ok(())
    }

    /// Enqueues putting back the state of `slot` as [`Part::save_slot`] left
    /// it.
    pub fn restore_slot(&self, stream: &Stream, slot: u32) -> Result<(), ModelError> {
        let (state, saved, len) = self.slot_copy(slot)?;
        // SAFETY: as in `save_slot`.
        unsafe { stream.copy(state, saved, len)? };
        Ok(())
    }

    /// Enqueues the copy of the picks the block's router counted to where
    /// [`Part::pick_counts`] reads them once the stream has run it, and starts
    /// the counts again.
    pub fn enqueue_pick_counts(&self, stream: &Stream) -> Result<(), ModelError> {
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
        block
            .counts_host
            .chunks_exact(4)
            .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect()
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
