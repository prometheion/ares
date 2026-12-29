//! A part that is the model's MTP block of the model's own kind (the dense Qwen4's, Q7 of
//! `docs/dev/architecture/pipelines.md`): one attention layer with its indexer and a dense
//! feed-forward part between stream mixers, opened as a model of one layer whose residual comes
//! from elsewhere and whose head is the model's, as the mixture's block is
//! (`mixture/part/mtp.rs`). The part that holds the model's head drives it through the MTP
//! driver (`blocks/mtp.rs`, `part/mtp.rs`), on the same device and stream.
//!
//! - **The input.** A row starts from a residual (the trunk's after its last layer, or the
//!   block's own of the link before) and the embedding of the token it is paired with
//!   ([`Part::block_input`]):
//!
//!   ```text
//!   e     = fc_embedding (rms(embedding) * norm_embedding)
//!   hn[c] = rms(residual[c]) * norm_hidden[c]
//!   R[c]  = fc_hidden hn[c] + e
//!   ```
//!
//!   `e` goes into every stream with the stream write.
//! - **Rows that only write.** A cell the model has passed gets its keys and values and the
//!   indexer's key and reads nothing ([`Part::enqueue_keys`]): the read of the attention half
//!   and nothing read.
//! - **Links.** The whole layer and the block's final mixer ([`Part::block_final`]); the draft
//!   head is the first rows of the model's head on the part that holds it, which multiplies the
//!   final mix: no weight is held twice.
//! - **Launches back to back.** The driver enqueues a chain's links and the rows that follow the
//!   model one behind the other without the host, so the attention plans of the block's launches
//!   go one behind the other into its room for plans, a ring
//!   ([`Part::ring_start`]): the host waits for the device only when the ring wraps.
//! - **State that is put back.** The links behind the first are provisional: the indexer's carry
//!   of a sequence is saved before them and put back behind them ([`Part::save_slot`]); keys
//!   and values of their cells are written again when the model has passed them.
//! - **Where its cells lie.** In the model's pages, behind the model's attention layers
//!   ([`BlockSetup`]): page `p` of a sequence holds the same cells of the model and of the
//!   block, and the prefix cache copies them with the page. Its K/V group is its own (the
//!   block's formats are [`MTP_KV`]), prepared once a step by the model's part for the cells
//!   the step reaches. The indexer's carry is in the block's slots, which the model's
//!   checkpoints keep.

use ares_gpu::{DeviceBuffer as _, MAX_BATCH, PinnedBuffer as _};
use ares_gpu::{DevicePtr, Gpu, Kernels as _, MixerKernels as _, Stream as _};
use ares_runtime::ModelError;

use super::super::load::MixerW;
use super::graph::Half;
use super::scratch::{PLAN_LINE, Survey};
use super::{MTP_KV, Options, Part, PartSetup, Prepared, StepEnv, geometry};
use crate::blocks::invalid;
use crate::dense::Placement;
use crate::dense::halves;
use crate::files::Matrix;
use crate::pipeline::shape::FeedForward;
use crate::pipeline::{BlockResidual, Shape, StreamsBlockTensors, Tensors};

/// The launches that follow a step of the model's rows: the rows of a launch that only writes
/// keys are a share of the model's ([`block_rows`]).
const KEY_LAUNCHES: u32 = 8;

/// The most launches of the block in one step of the model, for the room of their plans: its
/// following of the step before, its newest cells and the links of its chains.
const ROUND_LAUNCHES: usize = KEY_LAUNCHES as usize + 2 + MAX_BATCH as usize;

/// The rows of a launch of a draft block of the model's own kind beside a model opened with
/// `opts` for `slots` sequences: a share of the model's steps ([`KEY_LAUNCHES`] launches follow
/// such a step), and at least a row for every sequence, which a link has.
pub fn block_rows(opts: &Options, slots: u32) -> u32 {
    (opts.max_rows / KEY_LAUNCHES).max(slots).max(1)
}

/// The bytes of the input's scratch of a draft block of the model's own kind for `rows` rows:
/// the normed residual (every stream), the projected embeddings, the zeros of the write.
pub fn block_input_bytes(c: &Shape, rows: u32) -> u64 {
    let (hc, n) = (c.n_stream as u64, c.n_embd as u64);
    u64::from(rows) * (hc * n + n + hc) * 4
}

/// The bytes the block's cells take of a pool of `pages` pages whose first `near` keep their K
/// and V in VRAM: its keys and values in [`MTP_KV`] of those, and the indexer's pooled keys of
/// every page.
pub(super) fn block_pool_bytes(c: &Shape, pages: u32, near: u32) -> u64 {
    let kv = geometry(c, MTP_KV, c.attention.n_head_kv as u32).converted_entry_bytes();
    let keys = c.attention_indexer().map_or(0, |ix| ix.page_bytes());
    kv * u64::from(near.min(pages)) + keys * u64::from(pages)
}

/// Where a draft block of the model's own kind lies in the model part's pages, and what its K/V
/// group must know of the model's.
#[derive(Clone, Copy, Debug)]
pub(super) struct BlockSetup {
    /// The offset of the block's region in the model's pages, and its bytes.
    pub pool_base: u64,
    pub pool_bytes: u64,
    /// The model's attention layers keep exact K/V entries, so the step's page table names
    /// exact slots the block's layer must not read: its group keeps a table of its own.
    pub main_exact: bool,
}

impl BlockSetup {
    /// Moves the block's pools behind the model's in the model's pages.
    pub(super) fn place(&self, survey: &mut Survey) -> Result<(), ModelError> {
        if survey.pool > self.pool_bytes {
            return Err(invalid(format!(
                "a draft block's cells take {} bytes of the pages, {} were kept for them",
                survey.pool, self.pool_bytes
            )));
        }
        for at in survey.attention_at.iter_mut().flatten() {
            if !at.kv.ring {
                at.kv.pool += self.pool_base;
            }
            if let Some(index) = &mut at.index {
                index.key_pool += self.pool_base;
            }
        }
        survey.pool += self.pool_base;
        Ok(())
    }
}

/// What a part that is a draft block of the model's own kind keeps besides a part's state.
#[derive(Debug)]
pub(super) struct Inbound<B: Gpu> {
    /// The input's scratch: the normed rows (every stream), the projected embeddings, and a
    /// gate of zeros for the write of `e` into every stream.
    scratch: B::DeviceBuffer,
    normed: u64,
    e: u64,
    zeros: u64,
    /// The indexer's carry of every slot as [`Part::save_slot`] left it.
    saved: B::DeviceBuffer,
    /// Where the next launch's plans go in the room, and the most bytes a launch's take.
    ring_at: usize,
    ring_bound: usize,
}

impl<B: Gpu> Inbound<B> {
    /// Bytes of the input's scratch and of the saved carries.
    pub(super) fn bytes(&self) -> u64 {
        self.scratch.len() + self.saved.len()
    }
}

impl<B: Gpu> Part<B> {
    /// Builds the draft block of a model of shape `c` from `block` on the device of `setup`,
    /// beside the model's part opened with `opts`; `embedding` is the model's table (the block
    /// embeds nothing itself: the driver gathers the rows of its tokens). Its steps have up to
    /// [`block_rows`] rows.
    pub(super) fn open_block(
        c: &Shape,
        block: &StreamsBlockTensors<'_>,
        embedding: &Matrix<'_>,
        opts: &Options,
        setup: PartSetup<'_, B>,
        at: BlockSetup,
    ) -> Result<Self, ModelError> {
        if c.n_stream < 2 {
            return Err(invalid("a draft block of the model's kind reads several streams"));
        }
        if block.residual != BlockResidual::Streams {
            return Err(invalid(
                "the dense pipeline runs a draft block of the model's streams alone",
            ));
        }
        let ff = FeedForward::swiglu(block.layer.ffn.dense().up.rows());
        let shape = c.draft_block(ff, block.residual);
        let tensors = Tensors {
            embedding: *embedding,
            output_norm: Vec::new(),
            output: None,
            layers: vec![block.layer.clone()],
            mtp: None,
            head_mixer: Some(block.output_mixer.clone()),
            inbound: Some(block.inbound.clone()),
        };
        let mut placement = Placement::single(&shape);
        placement.devices[0].embedding = false;
        placement.devices[0].head = 0..0;
        let rows = block_rows(opts, setup.max_slots);
        let opts = Options {
            kv: MTP_KV,
            max_rows: rows,
            logit_rows: rows,
            window_rows: 1,
            pipeline_rows: 0,
            graphs: false,
            profile: None,
            mtp: false,
            mtp_file: None,
            dflash: None,
            draft_vocabulary: None,
            ..opts.clone()
        };
        let PartSetup {
            name,
            index,
            device,
            kernels,
            ledger,
            max_slots,
            pages,
            table_stride,
            checkpoints,
            ram,
            table,
        } = setup;
        let inner = PartSetup {
            name,
            index,
            device,
            kernels,
            ledger: &mut *ledger,
            max_slots,
            pages,
            table_stride,
            checkpoints,
            ram,
            table,
        };
        let mut part = Self::open_with(&shape, &tensors, &placement, &opts, inner, None, Some(at))?;
        let (hc, n) = (c.n_stream as u64, c.n_embd as u64);
        let rows = u64::from(rows);
        let mut len = 0u64;
        let mut take = |bytes: u64| {
            let at = len;
            len = (len + bytes.max(16)).next_multiple_of(64);
            at
        };
        let (normed, e, zeros) = (take(rows * hc * n * 4), take(rows * n * 4), take(rows * hc * 4));
        let saved = part.state.slot_bytes() * u64::from(max_slots);
        ledger.reserve(format!("{name} MTP block input"), len + saved)?;
        let scratch = B::DeviceBuffer::new(device, len)?;
        scratch.write(zeros, &vec![0u8; (rows * hc * 4) as usize])?;
        let ring_bound = part.plan_host.len();
        part.grow_plan_room(device, ledger, name, ROUND_LAUNCHES * ring_bound)?;
        part.inbound = Some(Inbound {
            scratch,
            normed,
            e,
            zeros,
            saved: B::DeviceBuffer::new(device, saved.max(16))?,
            ring_at: 0,
            ring_bound,
        });
        Ok(part)
    }

    /// The room for the plans of [`ROUND_LAUNCHES`] launches of the block.
    fn grow_plan_room(
        &mut self,
        device: &B::Device,
        ledger: &mut ares_core::Ledger,
        name: &str,
        bytes: usize,
    ) -> Result<(), ModelError> {
        let more = bytes.saturating_sub(self.plan_host.len());
        ledger.reserve(format!("{name} MTP block ring of plans"), more as u64)?;
        self.plan_host = B::PinnedBuffer::new(device, bytes)?;
        self.plan_device = B::DeviceBuffer::new(device, bytes as u64)?;
        Ok(())
    }

    /// Where the plans of the launch being begun start in the room: at 0 for a part of the
    /// model, whose steps do not overlap; behind the last launch's for a draft block, back at 0
    /// when they would not fit, once the device has passed every launch before.
    pub(super) fn ring_start(&mut self, stream: &B::Stream) -> Result<usize, ModelError> {
        let room = self.plan_host.len();
        let Some(inbound) = &mut self.inbound else { return Ok(0) };
        if inbound.ring_at + inbound.ring_bound > room {
            stream.synchronize()?;
            inbound.ring_at = 0;
        }
        Ok(inbound.ring_at)
    }

    /// The plans of the launch end at `planned`.
    pub(super) fn ring_end(&mut self, planned: usize) {
        if let Some(inbound) = &mut self.inbound {
            inbound.ring_at = planned.next_multiple_of(PLAN_LINE as usize);
        }
    }

    /// Begins a launch of the block for the rows of `env`: their record checked, the streams
    /// empty, the indexer's carry of a sequence that starts cleared, the attention plans and the
    /// rotary table of the rows' cells.
    pub(super) fn begin_launch(&mut self, env: &StepEnv<'_, B>) -> Result<(), ModelError> {
        if self.inbound.is_none() {
            return Err(invalid("the part is no draft block"));
        }
        self.check(env)?;
        self.streams_begin();
        self.state.clear_starting(env.stream, env.segments)?;
        self.plan_step(env)?;
        self.enqueue_rope(env)
    }

    /// Enqueues the input of the block's rows into the residual: `residual` addresses the rows'
    /// residuals (every stream, `rows * n_stream * n_embd` f32) and `embeddings` the embeddings
    /// of the paired tokens (`rows * n_embd` f32). After [`Part::begin_launch`].
    ///
    /// # Safety
    ///
    /// `residual` and `embeddings` must address their values on this part's device and stay as
    /// they are until the launches have run.
    pub(super) unsafe fn block_input(
        &mut self,
        stream: &B::Stream,
        residual: DevicePtr,
        embeddings: DevicePtr,
        rows: u32,
    ) -> Result<(), ModelError> {
        let input = self.w.inbound.ok_or_else(|| invalid("the part is no draft block"))?;
        let inbound = self.inbound.as_ref().ok_or_else(|| invalid("the part is no draft block"))?;
        let st = self.streams.as_ref().ok_or_else(|| invalid("a draft block without streams"))?;
        if rows == 0 || rows > self.opts.max_rows {
            return Err(invalid(format!(
                "the input of a draft block for {rows} rows, of at most {}",
                self.opts.max_rows
            )));
        }
        let (hc, n, eps) = (st.mixer.hc, self.d, self.eps);
        let at = |offset: u64| inbound.scratch.ptr().offset(offset);
        let (normed, e, zeros) = (at(inbound.normed), at(inbound.e), at(inbound.zeros));
        let x = self.at(self.s.x);
        // SAFETY: the input's scratch holds `max_rows` rows of every stream in `normed`, of
        // `n` values in `e`, the zeros of every stream; `x` the step's rows of the residual;
        // the activations of the products are prepared for at most `max_rows` rows at a time.
        unsafe {
            self.kernels.rms_norm_f32(
                stream,
                embeddings,
                self.w.at(input.norm_embedding),
                normed,
                n,
                rows,
                eps,
            )?;
            self.prepare(stream, normed, n, rows, &[&input.fc_embedding], Prepared::default())?;
            self.product(stream, &input.fc_embedding, normed, rows, e)?;
            st.kernels.stream_norm(
                stream,
                residual,
                self.w.at(input.norm_hidden),
                normed,
                rows,
                hc,
                n,
                eps,
            )?;
            // Every stream is a row of the projection.
            let (total, mut done) = (rows * hc, 0u32);
            while done < total {
                let count = (total - done).min(self.opts.max_rows);
                let (src, dst) = (u64::from(done * n) * 4, u64::from(done * n) * 4);
                let mats = [&input.fc_hidden];
                self.prepare(stream, normed.offset(src), n, count, &mats, Prepared::default())?;
                self.product(stream, &input.fc_hidden, normed.offset(src), count, x.offset(dst))?;
                done += count;
            }
            st.kernels.stream_write(stream, x, e, zeros, rows, hc, n)?;
        }
        Ok(())
    }

    /// Enqueues what the rows of the step that only follow the model compute: the read of the
    /// attention half and its keys, values and the indexer's keys, nothing read. Between
    /// [`Part::block_input`] and the next launch; nothing is written back.
    pub(super) fn enqueue_keys(&mut self, env: &StepEnv<'_, B>) -> Result<(), ModelError> {
        let block = self.w.blocks.first().cloned().ok_or_else(|| invalid("no block"))?;
        let MixerW::Attention(weights) = &block.mixer else {
            return Err(invalid("only an attention layer writes keys alone"));
        };
        let state = self.attention_at[0].ok_or_else(|| invalid("attention pool"))?;
        self.read_half(env, &block, Half::Mixer)?;
        halves::attend(self, env, weights, &state, true)
    }

    /// Enqueues a copy of the indexer's carry of `slot` to where [`Part::restore_slot`] finds
    /// it.
    pub(super) fn save_slot(&self, stream: &B::Stream, slot: u32) -> Result<(), ModelError> {
        let (state, saved, len) = self.slot_copy(slot)?;
        // SAFETY: both ranges are one slot of buffers of `max_slots` slots.
        unsafe { stream.copy(saved, state, len)? };
        Ok(())
    }

    /// Enqueues putting back the carry of `slot` as [`Part::save_slot`] left it.
    pub(super) fn restore_slot(&self, stream: &B::Stream, slot: u32) -> Result<(), ModelError> {
        let (state, saved, len) = self.slot_copy(slot)?;
        // SAFETY: as in `save_slot`.
        unsafe { stream.copy(state, saved, len)? };
        Ok(())
    }

    fn slot_copy(&self, slot: u32) -> Result<(DevicePtr, DevicePtr, usize), ModelError> {
        let inbound = self.inbound.as_ref().ok_or_else(|| invalid("the part is no draft block"))?;
        self.state.check(slot)?;
        let bytes = self.state.slot_bytes();
        let at = u64::from(slot) * bytes;
        Ok((self.state.ptr().offset(at), inbound.saved.ptr().offset(at), bytes as usize))
    }

    /// Whether a row of `slot` that writes cell `cell` would write into a tile the block's K/V
    /// group holds converted.
    pub(super) fn block_writes_converted(&self, slot: u32, cell: u32) -> bool {
        self.kv.writes_converted(slot, cell, &self.page_tab)
    }

    /// The first `cells` cells of `slot` are settled in the block's K/V group.
    pub(super) fn block_settle(&mut self, slot: u32, cells: u32) {
        self.kv.settled(slot, cells, &self.page_tab);
    }
}
