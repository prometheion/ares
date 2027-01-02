//! The memory of a part: how its scratch, its inputs (the inbox), its
//! pools and its exchanges are laid out for the rows it takes ([`Frame`]),
//! computed before anything is allocated so that the placement and the
//! server can size a part without opening it.

use std::ops::Range;

use ares_core::GgmlType;
// The sizes are CUDA's: the planner's configuration (`PlanConfig`, `MixtureGpu::plan_config`)
// and the stream mixer's read (`Q4Kernels`), plain host arithmetic.
use ares_cuda::{Kernels, PlanConfig, Q4Kernels};
use ares_gpu::{
    CacheFormat, CacheGeometry, Departures, DevicePtr, IndexerShape, ListHandOver, MAX_BATCH,
    NgramShape,
};
use ares_quant::act;
use ares_runtime::ModelError;
use ares_runtime::expert_store::cpu::act_bytes as cpu_act_bytes;

use super::super::indexer_of;
use super::super::load::{LayerShare, Role};
use super::{AttentionAt, Options, RecurrentAt, wide};
use crate::blocks::indexer::{self, Indexer, MAX_PIECES};
use crate::blocks::slots::{SlotLayout, TAILS_PER_SLOT};
use crate::blocks::{invalid, kv, recurrent};

use crate::pipeline::Shape;
use crate::pipeline::shape::{CellScore, StreamMix};

/// The values a row of the scratch of the mixers' gate holds, which the parts of the router's
/// product take when the mixers are done: the gate's own, one a value of every stream, or a stream's
/// where the streams are mixed by constants.
pub(super) fn parts_width(c: &Shape) -> u64 {
    match c.stream_mix {
        StreamMix::LowRank { .. } => c.wide() as u64,
        StreamMix::Fixed => c.n_embd as u64,
    }
}

/// The lists of a mixer's departures per layer ([`Frame::departure_bytes`]): the input of
/// the recurrent half, the experts' input, the route record.
pub(super) const DEPARTURE_LISTS: usize = 3;

/// What a part is and holds: its role and, per layer from `first` on, its
/// share.
#[derive(Clone, Debug)]
pub(crate) struct PartShape {
    pub role: Role,
    pub first: usize,
    pub shares: Vec<LayerShare>,
    pub head: bool,
    /// How many devices the part exchanges with on every layer ([`super::super::PartPlan`]).
    pub peers: usize,
}

impl PartShape {
    /// Whole layers `layers`, as a split by layers gives them to a device.
    pub(crate) fn whole(c: &Shape, layers: Range<usize>, head: bool) -> Self {
        Self {
            role: Role::Whole,
            first: layers.start,
            shares: layers.map(|l| LayerShare::whole(c, l)).collect(),
            head,
            peers: 0,
        }
    }
}

/// Offsets of the step scratch.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Scratch {
    /// Bytes of partial attention states it holds for a plan, and of the block scores, which the
    /// rows of a prompt that read together use after them: a step's own scratch has fewer than a
    /// lent one.
    pub(super) attn_state_bytes: u64,
    pub(super) scores_bytes: u64,
    pub(super) r: u64,
    /// The second buffer of the residual: a read that writes goes from one
    /// to the other.
    pub(super) r2: u64,
    /// The partial sums between the two launches of a read.
    pub(super) partials: u64,
    /// The router's record before it is cut between two devices.
    pub(super) rec_full: u64,
    pub(super) zeros: u64,
    pub(super) xn: u64,
    pub(super) lo: u64,
    pub(super) down: u64,
    pub(super) gate: u64,
    pub(super) inj_a: u64,
    pub(super) inj_f: u64,
    pub(super) m: u64,
    pub(super) p: u64,
    pub(super) out: u64,
    // Recurrent and attention: two wide buffers and the smaller ones.
    pub(super) w1: u64,
    pub(super) w2: u64,
    pub(super) alpha: u64,
    pub(super) beta: u64,
    pub(super) q: u64,
    pub(super) kv: u64,
    pub(super) o: u64,
    pub(super) k: u64,
    pub(super) v: u64,
    pub(super) agate: u64,
    pub(super) iq: u64,
    /// The weights of the indexer's query heads.
    pub(super) iw: u64,
    pub(super) raw: u64,
    pub(super) rope: u64,
    pub(super) scores: u64,
    pub(super) counts: u64,
    pub(super) act: u64,
    pub(super) attn_state: u64,
    pub(super) status: u64,
    /// The low-rank temporary of the LoRA kernels: `max_rows * max_rank` f32 values.
    pub(super) lora: u64,
    // Mixture of experts.
    pub(super) logits: u64,
    pub(super) hidden: u64,
    pub(super) sg: u64,
    pub(super) su: u64,
    /// Of experts narrower than the model: their rows in f32, then the sum of their outputs, and
    /// in a wide step the rows as the CPU reads them.
    pub(super) z: u64,
    pub(super) z_act: u64,
    /// The rows that router and experts of a wide step read of the streams in front of the
    /// layer's mixer, as activations; 0 where they read the input of their half.
    pub(super) early: u64,
    pub(super) ysh: u64,
    pub(super) s: u64,
    // n-gram block.
    pub(super) emb: u64,
    pub(super) key: u64,
    pub(super) value: u64,
    pub(super) gated: u64,
    pub(super) nrm: u64,
    // Head.
    pub(super) picked: u64,
    pub(super) act_p: u64,
    pub(super) head: u64,
    // Steps wider than the decode kernels take ([`wide`]): the f16 form of the mixed input
    // and of the outputs that are quantized, the addresses of the experts of the rounds,
    // the plan, the hidden values and the f16 form of the mixed input for the experts.
    pub(super) mixed_f16: u64,
    /// The mixed input of a half block as the mixer pushed it, f32, before it is
    /// prepared (on a worker).
    pub(super) m_raw: u64,
    pub(super) out_f16: u64,
    /// The f16 form of the input of a float product ([`wide::float_f16_bytes`]).
    pub(super) float_f16: u64,
    pub(super) addresses: u64,
    pub(super) plan_rows: u64,
    pub(super) hidden_rows: u64,
    pub(super) experts_f16: u64,
    /// The routed experts' sums of the rows of a wide step in fixed point
    /// (`ares_gpu::ExpertShape::rows_sum_bytes`): every round and the CPU add to them, and
    /// the layer's end adds them to `out` ([`wide`]).
    pub(super) experts_sum: u64,
    /// The sums of the experts the CPU computed for rows of a wide step, f32, for steps
    /// of up to [`Options::cpu_rows`] rows ([`wide`]).
    pub(super) cpu_sums: u64,
    /// The bytes of `zeros`, which a step on lent VRAM clears first.
    pub(super) zeros_len: u64,
    /// Steps on lent VRAM: where the converted entries of a layer's pages in
    /// host memory are copied before its attention reads them, and the bytes
    /// for all of them (0 when no page is far or no step is lent for).
    pub(super) far_stage: u64,
    pub(super) far_stage_len: u64,
    pub(super) len: u64,
}

/// VRAM lent by the expert slots in pieces (a piece of each pool a loan takes): per piece,
/// where it starts in the layout of the scratch ([`Frame::new_in`]) and where it lies.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Pieces(pub Vec<(u64, DevicePtr)>);

impl Pieces {
    /// Where the scratch's offset `offset` lies: in the last piece that starts at or before
    /// it.
    pub fn address(&self, offset: u64) -> DevicePtr {
        let at = self.0.iter().rposition(|(start, _)| *start <= offset).unwrap_or(0);
        let (start, base) = self.0[at];
        base.offset(offset - start)
    }
}

/// Offsets of what the host sends with a step.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Inbox {
    pub(super) record: u64,
    pub(super) record_cap: u64,
    /// The rows of the step's tokens in the table's form, as the host staged
    /// them (`blocks/rows.rs`), and the gather's output: their values, on the
    /// device only.
    pub(super) rows: u64,
    pub(super) x: u64,
    pub(super) plan: u64,
    pub(super) plan_cap: u64,
    pub(super) ngram: u64,
    /// The record of the step before, with its accepted counts.
    pub(super) commit: u64,
    /// The bytes the host writes (everything but `x`), and all.
    pub(super) host_len: u64,
    pub(super) len: u64,
}

/// What the layers of a part keep and where, before the scratch: the slot of
/// a sequence (each layer's recurrent state or its indexer's carry, and the
/// n-gram block's history), the pools of K/V and keys, and what a draft window
/// keeps of the indexer's inputs.
struct Layers {
    slot: SlotLayout,
    pool_bytes: u64,
    raw_bytes: u64,
    rec_layout: recurrent::Layout,
    recurrent: Vec<Option<RecurrentAt>>,
    attention: Vec<Option<AttentionAt>>,
    ngram_history: Option<u64>,
    layer_slot: Vec<Range<u64>>,
    any_recurrent: bool,
    any_attention: bool,
    any_ngram: bool,
}

impl Layers {
    /// The layers of a part of `shape` (one that holds the streams when
    /// `streams`), with `exact_slots` exact entries of K and V per layer.
    fn of(c: &Shape, opts: &Options, shape: &PartShape, streams: bool, exact_slots: u32) -> Self {
        let window = u64::from(opts.window_rows);
        let geo = geometry(c, opts.kv);
        let indexer = indexer_with(c, opts);
        let ng = ngram_shape(c);
        let pages = u64::from(opts.pages());
        // The converted entries of K and V of the pages in VRAM; the indexer's
        // keys of every page.
        let near = u64::from(opts.near_pages());
        let r = &c.recurrent;
        let id = indexer_of(c).key_dim as u64;
        let mut exact_at = 0u64;
        let (mut slot, mut pool_bytes, mut raw_bytes) = (SlotLayout::new(), 0u64, 0u64);
        let mut rec_layout = recurrent::Layout::new(opts.state, opts.window_rows, r.key_eps);
        let mut recurrent = Vec::new();
        let mut attention = Vec::new();
        let mut ngram_history = None;
        let (mut any_recurrent, mut any_attention, mut any_ngram) = (false, false, false);
        let mut keep = |bytes: u64| {
            let at = raw_bytes;
            raw_bytes = (raw_bytes + window * bytes).next_multiple_of(64);
            at
        };
        let mut layer_slot = Vec::with_capacity(shape.shares.len());
        for (i, share) in shape.shares.iter().enumerate() {
            let layer = shape.first + i;
            let heads = u64::from(share.heads.end.saturating_sub(share.heads.start));
            let (mut r_at, mut a_at) = (None, None);
            let slot_start = slot.bytes();
            if heads == 0 {
                // The layer's heads are all on the peer.
            } else if c.is_attention(layer) {
                any_attention = true;
                let kv_pool = pool_bytes;
                let key_pool = (kv_pool + near * geo.converted_entry_bytes()).next_multiple_of(64);
                pool_bytes = (key_pool + pages * indexer.key_slot_bytes()).next_multiple_of(64);
                let carry = slot.take(indexer.carry_bytes());
                let exact = exact_at;
                exact_at += u64::from(exact_slots) * geo.exact_entry_bytes();
                let kept_raw = keep(id * 4);
                a_at = Some(AttentionAt { kv_pool, key_pool, carry, kept_raw, exact });
            } else {
                any_recurrent = true;
                // The part's key heads with their value heads: a narrower
                // layer.
                r_at = Some(rec_layout.layer(r.kernel_shape(heads as usize), &mut slot));
            }
            if streams
                && c.lookup.as_ref().is_some_and(|g| g.layers.iter().any(|l| l.layer == layer))
            {
                any_ngram = true;
                let history = ng.as_ref().map_or(0, NgramShape::history_len);
                ngram_history = Some(slot.take(history * 4));
            }
            recurrent.push(r_at);
            attention.push(a_at);
            layer_slot.push(slot_start..slot.bytes());
        }
        Self {
            slot,
            pool_bytes,
            raw_bytes,
            rec_layout,
            recurrent,
            attention,
            ngram_history,
            layer_slot,
            any_recurrent,
            any_attention,
            any_ngram,
        }
    }
}

/// The scratch of a step as it is carved buffer by buffer, every buffer from
/// the start of a line of the devices' caches ([`Kernels::ACTIVATION_LINE`],
/// as the 27B's scratch: the tile kernels read the f16 activations fastest
/// from there), in `pieces` when it is laid out in VRAM the expert slots lend:
/// a buffer that the end of a piece would cut goes to the start of the next,
/// and what each piece holds is counted. A piece starts at a slot of its
/// pool, and a slot of a real file's experts is a multiple of 256 bytes.
struct PieceCarve {
    len: u64,
    /// The pieces as ranges of the layout's offsets, and what each holds.
    starts: Vec<u64>,
    ends: Vec<u64>,
    held: Vec<u64>,
    fits: bool,
}

impl PieceCarve {
    fn new(pieces: &[u64]) -> Self {
        let starts: Vec<u64> = pieces
            .iter()
            .scan(0u64, |at, bytes| {
                let start = *at;
                *at += bytes / 256 * 256;
                Some(start)
            })
            .collect();
        let ends: Vec<u64> =
            starts.iter().zip(pieces).map(|(start, bytes)| start + bytes / 256 * 256).collect();
        Self { len: 0, starts, ends, held: vec![0; pieces.len()], fits: true }
    }

    /// The offset of the next buffer, of `bytes` bytes (at least 16).
    fn take(&mut self, bytes: u64) -> u64 {
        let bytes = bytes.max(16);
        let mut at = self.len;
        if !self.ends.is_empty() {
            let ends = &self.ends;
            let mut k = ends.iter().position(|end| at < *end).unwrap_or(ends.len());
            while k < ends.len() && at + bytes > ends[k] {
                k += 1;
                at = at.max(ends[k - 1]);
            }
            match self.held.get_mut(k) {
                Some(held) => *held = (*held).max(at + bytes - self.starts[k]),
                None => self.fits = false,
            }
        }
        self.len = (at + bytes).next_multiple_of(Kernels::ACTIVATION_LINE);
        at
    }

    /// The bytes the scratch takes of each piece; `None` without pieces or when
    /// it does not fit in them.
    fn lent(self) -> Option<Vec<u64>> {
        (!self.held.is_empty() && self.fits).then_some(self.held)
    }
}

impl Inbox {
    /// Where the hand-overs of a plan's lists lie, one for each of the step's `rows`: right in
    /// front of the record, with which they are sent.
    pub(super) fn hands_at(&self, rows: u64) -> u64 {
        self.record - rows * ListHandOver::BYTES as u64
    }

    /// What the host sends with a step of `opts.max_rows` rows: the record,
    /// the attention plan with its hands (a part with attention layers), the
    /// n-gram rows (a part with the block) and the record of the step before,
    /// the staged rows of the table and the rows they decode to.
    fn lay_out(
        opts: &Options,
        n: u64,
        geo: &CacheGeometry,
        ix: &IndexerShape,
        ng: Option<&NgramShape>,
        any_attention: bool,
        any_ngram: bool,
    ) -> Self {
        let (att, gram) = (u64::from(any_attention), u64::from(any_ngram));
        let rows = u64::from(opts.max_rows);
        let whole = u64::from(opts.whole_rows());
        let mut inbox = Inbox::default();
        let mut len = 0u64;
        let mut take = |bytes: u64| {
            let at = len;
            len = (len + bytes.max(16)).next_multiple_of(64);
            at
        };
        // The hand-overs of a plan of lists, against the start of the record
        // ([`Inbox::hands_at`]), so that a step without them sends none of their room.
        take(att * whole * ListHandOver::BYTES as u64);
        // A record: header, a segment per slot, a token, four positions and
        // the tree table per row, the output rows, and the accepted tree
        // paths a commit appends.
        inbox.record_cap = (64 + 32 * u64::from(opts.max_slots) + 36 * rows).next_multiple_of(64);
        inbox.record = take(inbox.record_cap);
        // A plan: the planner's dense plans are a few dozen bytes per row and
        // item; a plan of device-made lists has `MAX_PIECES` items per row
        // and KV head and three words per range.
        // A step that only writes keys sends the rows of its plan alone.
        let listed = whole
            * (u64::from(MAX_PIECES) * u64::from(geo.kv_heads) * 48
                + u64::from(ix.max_ranges(0)) * 12
                + 32);
        inbox.plan_cap = att * (listed.max(64 << 10) + 96 * rows + 256).next_multiple_of(64);
        // The ranges of a plan of lists come last in it, and the copy of a step ends where they
        // begin.
        inbox.plan = take(inbox.plan_cap);
        inbox.ngram = take(gram * rows * ng.map_or(0, NgramShape::fetched_row_bytes));
        inbox.commit = take(inbox.record_cap);
        // The staged rows of a table of any type, at most four bytes a value,
        // and the rows they decode to, which only the device writes.
        inbox.rows = take(rows * n * 4);
        inbox.x = take(rows * n * 4);
        inbox.host_len = inbox.x;
        inbox.len = len;
        inbox
    }
}

/// Every size and offset of a part: what [`Part::open`] allocates and what a
/// placement counts.
#[derive(Clone, Debug)]
pub(crate) struct Frame {
    pub(super) slot_bytes: u64,
    /// Per layer of the part, the bytes of a slot that hold its state (its recurrent state,
    /// its indexer's carried keys, the n-gram history at its layer): what a save inside a
    /// pass copies of the layer as the pass goes past the position.
    pub(super) layer_slot: Vec<Range<u64>>,
    /// The exact slots of the K/V group, and the bytes it takes besides the
    /// pages on the device and in page-locked host memory.
    pub(super) exact_slots: u32,
    pub(super) exact_device: u64,
    pub(super) exact_host: u64,
    pub(super) recurrent: Vec<Option<RecurrentAt>>,
    pub(super) attention: Vec<Option<AttentionAt>>,
    pub(super) ngram_history: Option<u64>,
    pub(super) pool_bytes: u64,
    /// The recurrent layers' extents and kept inputs.
    pub(super) rec: recurrent::Layout,
    /// Bytes of the indexer's kept inputs of a window.
    pub(super) raw_bytes: u64,
    pub(super) s: Scratch,
    /// The scratch the part keeps for good: `s` itself, or the layout of a
    /// step of [`Options::own_rows`] rows when wider steps run on lent VRAM.
    pub(super) own: Scratch,
    /// Whether steps wider than the own scratch run on lent VRAM.
    pub(super) lends: bool,
    /// Laid out in pieces ([`Frame::new_in`]): what each piece holds, or `None` when the
    /// scratch does not fit in them.
    pub(super) lent_pieces: Option<Vec<u64>>,
    pub(super) inbox: Inbox,
    /// The layers of the part that have experts.
    pub(crate) moe_layers: u64,
    pub(super) record_stride: u64,
    /// Bytes from one layer's input of the mixture of experts to the next,
    /// on the device (the whole activations) and on the host (what the CPU
    /// reads of them).
    pub(super) act_stride: u64,
    /// The same of what experts narrower than the model read; 0 where they read those rows.
    pub(super) latent_stride: u64,
    pub(super) act_host_stride: u64,
    pub(super) geo: CacheGeometry,
    pub(super) ix: IndexerShape,
    /// The indexer of the attention layers (`blocks/indexer.rs`).
    pub(super) indexer: Indexer,
    pub(super) ng: Option<NgramShape>,
    pub(super) plan_config: PlanConfig,
    /// The flags of the exchange with a peer and the bytes of the exchange
    /// buffer, a region per peer (flags, then a partial output), and of one
    /// region; 0 for a whole part.
    pub(super) x_flags: u32,
    pub(in crate::mixture) x_bytes: u64,
    pub(in crate::mixture) x_region: u64,
    /// Bytes of a mixer's lists of where its kernels write into its workers
    /// (`ares_cuda::Departures`): per layer one for the input of the recurrent
    /// half, one for the experts' input and one for the route record.
    pub(in crate::mixture) departure_bytes: u64,
    /// Bytes of the mixed input of a half block as a mixer pushes it in a wide step (`m_raw`
    /// of the widest step); 0 when steps have at most [`MAX_BATCH`] rows.
    pub(super) m_raw_bytes: u64,
    /// Bytes of the table that says which experts the peer owns.
    pub(super) owner_bytes: u64,
    /// Bytes of page-locked memory per layer for the address tables of the rounds of a
    /// wide step; 0 when steps have at most [`MAX_BATCH`] rows.
    pub(super) addr_stage: u64,
    /// The layers after a layer whose picks the part predicts (0 for none), the bytes of
    /// one list of predicted picks, and of the logits of the routers ahead for the rows of a
    /// decode step.
    pub(super) ahead_layers: u32,
    pub(super) ahead_list_bytes: u64,
    pub(super) ahead_logits_bytes: u64,
    /// In wide steps (when the part predicts): the bytes of the f16 form of a step's rows,
    /// of their logits and of their picks by the next layer's router; and, per layer, the
    /// bytes of the picks' ids the host gets. 0 without wide steps.
    pub(super) wide_input_bytes: u64,
    pub(super) wide_logits_bytes: u64,
    pub(super) wide_record_bytes: u64,
    pub(super) wide_ids_bytes: u64,
    /// Page-locked bytes for the CPU's part of a wide step: the rows' activations the CPU
    /// reads and the sums it gives back, for steps of up to [`Options::cpu_rows`] rows; 0
    /// without wide steps.
    pub(super) wide_cpu_host: u64,
}

/// The bytes of the quantized form of `rows` rows of `n_in` activations.
pub(super) fn act_bytes(n_in: u64, rows: u64) -> u64 {
    act::Layout::of(n_in * rows).bytes
}

/// The K/V geometry of an attention layer: every KV head on the layer's
/// device.
pub(crate) fn geometry(c: &Shape, kv: (CacheFormat, CacheFormat)) -> CacheGeometry {
    let a = &c.attention;
    CacheGeometry {
        k: kv.0,
        v: kv.1,
        head_dim: a.head_dim as u32,
        kv_heads: a.n_head_kv as u32,
        kv_total: a.n_head_kv as u32,
        first_kv_head: 0,
        q_per_kv: (a.n_head / a.n_head_kv) as u32,
    }
}

/// The layer of the K/V group that the attention layer at `at` is.
pub(super) fn kv_layer(f: &Frame, at: &AttentionAt) -> kv::Layer {
    kv::Layer { geo: f.geo, pool: at.kv_pool, exact: at.exact, window: None, ring: false }
}

/// The indexer of the model's attention layers, which keeps and selects as `opts` say.
fn indexer_with(c: &Shape, opts: &Options) -> Indexer {
    Indexer::of(c, opts.keys, opts.rule).expect("a mixture's attention layers have an indexer")
}

pub(super) fn indexer_shape(c: &Shape) -> IndexerShape {
    indexer_of(c).kernel_shape(c.indexer_rope())
}

pub(in super::super) fn ngram_shape(c: &Shape) -> Option<NgramShape> {
    c.lookup.as_ref().map(|g| NgramShape {
        n_stream: c.n_stream as u32,
        n_embd: c.n_embd as u32,
        heads: g.n_heads() as u32,
        row_dim: g.row_dim as u32,
        ty: g.table_type,
        factor: g.table_factor,
        conv_kernel: g.conv_kernel as u32,
        dilation: g.ngram_size as u32,
    })
}

impl Frame {
    /// The sizes of a part of `shape` on a device with `multiprocessors`
    /// multiprocessors (the attention plans are cut by it). With
    /// [`Options::own_rows`] below `max_rows`, the part's own scratch is laid out
    /// for that many rows and `s` is the layout of a step on lent VRAM.
    pub(crate) fn new(
        c: &Shape,
        opts: &Options,
        shape: &PartShape,
        multiprocessors: u32,
    ) -> Result<Self, ModelError> {
        Self::new_in(c, opts, shape, multiprocessors, &[])
    }

    /// [`Frame::new`] whose scratch for steps on lent VRAM lies in pieces of at most
    /// `pieces` bytes each, in their order (the pieces a loan of several pools of expert
    /// slots is made of): no buffer is cut by the end of a piece. Empty: one piece as large
    /// as it needs. [`Frame::lent_pieces`] says what each piece holds, and whether the
    /// scratch fits.
    pub(crate) fn new_in(
        c: &Shape,
        opts: &Options,
        shape: &PartShape,
        multiprocessors: u32,
        pieces: &[u64],
    ) -> Result<Self, ModelError> {
        Self::new_for(c, opts, shape, multiprocessors, pieces, frame_plan_config(multiprocessors))
    }

    /// [`Frame::new_in`] with the partial states of the attention plans sized for the
    /// planner's configuration `config` of the device (CUDA's is the frame's own, without
    /// waves; another backend's planner bounds its states by its own rule).
    pub(crate) fn new_for<C: ares_gpu::PlanConfig>(
        c: &Shape,
        opts: &Options,
        shape: &PartShape,
        multiprocessors: u32,
        pieces: &[u64],
        config: C,
    ) -> Result<Self, ModelError> {
        let own = opts.own_rows();
        let lends = own < opts.max_rows;
        let pieces = if lends { pieces } else { &[] };
        let mut frame = Self::widest(c, opts, shape, multiprocessors, config, lends, pieces)?;
        if lends {
            let small = Options { max_rows: own, own_rows: 0, ..opts.clone() };
            frame.own = Self::widest(c, &small, shape, multiprocessors, config, false, &[])?.s;
            frame.lends = true;
        }
        Ok(frame)
    }

    /// The sizes of a part whose scratch holds a step of `opts.max_rows` rows. With
    /// `overlay` (the scratch of a step on lent VRAM, which verifies no drafts) the buffers
    /// of the read of a stream mixer, of the recurrent or attention half and of the n-gram
    /// block share their place: a layer uses them one after the other.
    ///
    /// The scratch lies in `pieces` as [`Frame::new_in`] says.
    pub(super) fn widest<C: ares_gpu::PlanConfig>(
        c: &Shape,
        opts: &Options,
        shape: &PartShape,
        multiprocessors: u32,
        config: C,
        overlay: bool,
        pieces: &[u64],
    ) -> Result<Self, ModelError> {
        let head = shape.head;
        let streams = shape.role != Role::Worker;
        if opts.max_rows == 0 || u64::from(opts.max_rows) * c.wide() as u64 >= 1 << 32 {
            return Err(invalid(format!("steps of up to {} rows", opts.max_rows)));
        }
        if opts.logit_rows == 0 || opts.logit_rows > opts.max_rows || opts.max_slots == 0 {
            return Err(invalid(
                "a part needs a logit row (at most the rows of a step) and a slot",
            ));
        }
        if opts.window_rows > opts.whole_rows() || opts.logit_rows > opts.whole_rows() {
            return Err(invalid(
                "a draft window and the logits have at most the rows of a step of whole layers",
            ));
        }
        let rows = u64::from(opts.max_rows);
        // The rows of a step that runs whole layers: a wider one only writes keys and
        // values (`Options::whole_rows`), and the buffers of what it skips are not sized
        // for it.
        let whole = u64::from(opts.whole_rows());
        let (n, hc) = (c.n_embd as u64, c.n_stream as u64);
        // What the reads by weights of low rank take, and those by constants do not.
        let low = u64::from(c.stream_mix != StreamMix::Fixed);
        let (wide, rank) = (c.wide() as u64, c.stream_mix.rank() as u64);
        let geo = geometry(c, opts.kv);
        let ix = indexer_shape(c);
        let indexer = indexer_with(c, opts);
        indexer.check_cells(opts.cells)?;
        let ng = ngram_shape(c);
        let plan_config = frame_plan_config(multiprocessors);
        let (pages, near) = (u64::from(opts.pages()), u64::from(opts.near_pages()));
        // The exact slots of the K/V group, when its formats have a tile mean,
        // with the tails the prefix cache may hold.
        let sizing = kv::Sizing {
            slots: opts.max_slots,
            rows: opts.max_rows,
            tails: opts.max_slots * TAILS_PER_SLOT,
        };
        let exact_slots = kv::slots_for(opts.kv.0, opts.kv.1, sizing);

        let r = &c.recurrent;
        let (cd, kd, vd, nv) =
            (r.conv_dim() as u64, r.key_dim() as u64, r.value_dim() as u64, r.n_v_heads as u64);
        let (kvd, nb) = (r.kv_dim() as u64, r.beta_dim() as u64);
        let (hq, hkv) = c.attention_dims();
        let (hq, hkv) = (hq as u64, hkv as u64);
        let (iq, id) = (u64::from(ix.n_head * ix.key_dim), u64::from(ix.key_dim));

        let Layers {
            slot,
            pool_bytes,
            raw_bytes,
            rec_layout,
            recurrent,
            attention,
            ngram_history,
            layer_slot,
            any_recurrent,
            any_attention,
            any_ngram,
        } = Layers::of(c, opts, shape, streams, exact_slots);

        // The layers the part has route records and inputs of experts for.
        let moe_layers = c.moe_range(shape.first..shape.first + shape.shares.len()).len() as u64;

        // The scratch of a step.
        let mut s = Scratch::default();
        let mut carve = PieceCarve::new(pieces);
        macro_rules! take {
            ($bytes:expr $(,)?) => {
                carve.take($bytes)
            };
        }
        s.r = take!(rows * wide * 4);
        s.r2 = take!(low * u64::from(streams) * rows * wide * 4);
        s.partials = take!(
            low * Q4Kernels::read_partials(whole as u32, c.n_stream as u32, rank as u32) * 4,
        );
        s.zeros = take!(rows * hc * 4);
        s.zeros_len = rows * hc * 4;
        s.inj_a = take!(low * rows * hc * 4);
        s.inj_f = take!(low * whole * hc * 4);
        s.m = take!(act_bytes(n, rows));
        s.p = take!(whole * n * 4);
        s.out = take!(whole * n * 4);
        let (rec, att) = (u64::from(any_recurrent), u64::from(any_attention));
        s.rope = take!(rows * att * (c.attention.rope.dim as u64 / 2) * 8);
        // The shared expert's, or a dense part's of another layer.
        let shared_ff = c.experts().shared_ff.max(c.widest_ff()) as u64;
        // Experts narrower than the model: their input, then their sum (`part/latent.rs`).
        let width = c.experts().width as u64;
        let latent = u64::from(width != n);
        // The output of a half before its projection, and before it the normed input of an
        // indexer's queries.
        let core = (rec * vd).max(att * hq).max(att * c.indexer_input() as u64);
        // The widest of them that a product reads next, which stands in `act` and `out_f16`.
        let output = core.max(shared_ff).max(latent * width);
        s.act = take!(act_bytes(output, whole));
        // Three groups of buffers that a layer uses one after the other: the read of a
        // stream mixer's, the recurrent or attention half's, and the n-gram block's (which
        // runs before the read of its layer). On lent VRAM (`overlay`) they lie in
        // the same place: a step on a loan verifies no drafts, whose windows keep the
        // n-gram block's `nrm` until their commit. Elsewhere they lie one after the other.
        let shared_at = carve.len;
        let mut shared_end = carve.len;
        s.xn = take!(low * act_bytes(wide, rows));
        s.lo = take!(low * act_bytes(rank, rows));
        s.down = take!(rows * rank * 4);
        // Beside a mixer's gate it holds the parts of the router's product (`Part::parts_width`).
        s.gate = take!(rows * parts_width(c) * 4);
        if overlay {
            shared_end = shared_end.max(carve.len);
            carve.len = shared_at;
        }
        // The keys and values a row writes are sized for all rows; the queries, the
        // attention's output and the recurrent half for the rows of whole layers.
        s.w1 = take!(whole * (rec * cd).max(att * 2 * hq) * 4);
        s.w2 = take!(rows * (rec * vd).max(att * hkv) * 4);
        s.alpha = take!(whole * rec * nv * 4);
        s.beta = take!(whole * rec * nb * 4);
        s.q = take!(whole * (rec * kd).max(att * hq) * 4);
        s.kv = take!(whole * rec * kvd * 4);
        s.o = take!(whole * core * 4);
        s.k = take!(rows * att * hkv * 4);
        s.v = take!(rows * att * hkv * 4);
        s.agate = take!(whole * att * hq * 4);
        s.iq = take!(rows * att * iq * 4);
        if indexer_of(c).score == CellScore::Weighted {
            s.iw = take!(whole * att * u64::from(ix.n_head) * 4);
        }
        s.raw = take!(rows * att * id * 4);
        // A row's block scores take 4 bytes per block of the longest sequence
        // (256 KiB a row at 262 144 cells): a step scores and selects its rows
        // a few hundred at a time (`blocks/indexer.rs`), so the scratch does not
        // grow with the rows.
        s.scores_bytes = indexer.scores_bytes(whole, att, opts.cells);
        s.scores = take!(s.scores_bytes);
        s.counts = take!(whole * 16);
        // The most partial states a plan makes: the planner's bound for dense
        // rows (`PlanConfig::state_slots_bound`, as the 27B: a row that reads its
        // prefix with another sequence, or past its first tiles with a tile
        // mean, has several pieces; no row more than its sequence has entries,
        // which is the smaller bound for short sequences) and the pieces of
        // device-made lists (`build_plan`).
        let alone = opts.window_rows.max(opts.max_slots);
        let mean = opts.kv.0.has_mean() || opts.kv.1.has_mean();
        let dense = config
            .state_slots_bound(
                geo.kv_heads,
                geo.q_per_kv,
                whole as u32,
                alone,
                opts.max_slots,
                mean,
            )
            .min((whole + u64::from(alone)) * C::row_slots_bound(opts.cells));
        let lists = list_state_slots(config.target_blocks(), geo.kv_heads, whole, alone);
        let state_slots = dense.max(lists);
        // A state is, per query head, the weighted V and the log of the sum.
        let state = c.attention.n_head as u64 * (u64::from(geo.head_dim) + 1) * 4;
        s.attn_state_bytes = att * state_slots * state;
        s.attn_state = take!(s.attn_state_bytes);
        let gram = u64::from(any_ngram);
        if overlay {
            shared_end = shared_end.max(carve.len);
            carve.len = shared_at;
        }
        s.emb = take!(gram * act_bytes(n, rows));
        s.key = take!(gram * rows * wide * 4);
        s.value = take!(gram * rows * n * 4);
        s.gated = take!(gram * rows * wide * 4);
        s.nrm = take!(gram * rows * wide * 4);
        carve.len = carve.len.max(shared_end);
        s.status = take!(16);
        let lora_rank = opts.lora.as_ref().map_or(0, |l| l.max_rank);
        s.lora = if lora_rank > 0 { take!(rows * u64::from(lora_rank) * 4) } else { 0 };
        // The types of the matrices say nothing about the buffers of a step.
        let expert_shape = c.experts().shape(c.n_embd, GgmlType::IQ2_S, GgmlType::Q2_0);
        // The records of the decode kernels have 8 rows; a wide step's record is the ids and
        // the weights of the router's picks.
        let decode_rows = opts.max_rows.min(MAX_BATCH);
        let record_bytes = expert_shape
            .record_bytes(decode_rows)
            .max(wide::record_bytes(&expert_shape, whole as u32));
        s.rec_full = take!(record_bytes);
        let ahead_layers = if shape.role == Role::Worker {
            0
        } else {
            opts.predict.min(2).min(moe_layers.saturating_sub(1) as u32)
        };
        // Wide steps predict the next layer's picks as well. A prompt read layer by layer
        // does not run the wide step's next-layer router (`part/wide.rs`), so where the
        // parts are opened for one (a pass wider than the own rows, and the model can read
        // them layer by layer), the predictions of wide steps stay sized for the own rows,
        // whose scratch they would run on.
        let pass_mode =
            opts.pass_rows > opts.own_rows() && super::super::reads_layer_by_layer(opts, false);
        let wide_ahead = u64::from(ahead_layers > 0 && opts.max_rows > MAX_BATCH);
        let wide_rows = match pass_mode {
            true => opts.own_rows(),
            false => opts.max_rows,
        };
        s.logits = take!(expert_shape.logits_bytes(whole as u32));
        s.hidden = take!(expert_shape.hidden_bytes(decode_rows));
        s.sg = take!(whole * shared_ff * 4);
        s.su = take!(whole * shared_ff * 4);
        s.ysh = take!(whole * n * 4);
        s.s = take!(whole * 4);
        s.z = if latent > 0 { take!(whole * width * 4) } else { 0 };
        // What a wide step's router and experts read of the streams in front of the mixer.
        let early = c.experts().early && opts.max_rows > MAX_BATCH;
        s.early = if early { take!(act_bytes(n, whole)) } else { 0 };
        let logit_rows = u64::from(opts.logit_rows);
        let heads = u64::from(head);
        s.picked = take!(heads * logit_rows * n * 4);
        s.act_p = take!(heads * act_bytes(n, logit_rows));
        s.head = take!(heads * logit_rows * c.n_vocab as u64 * 4);
        if opts.max_rows > MAX_BATCH {
            let f16 = |width: u64| {
                Kernels::prefill_activation_bytes(
                    ares_gpu::PrefillPath::F16,
                    width as u32,
                    opts.max_rows,
                )
            };
            s.mixed_f16 = take!(f16(n));
            s.m_raw = take!(rows * n * 4);
            s.float_f16 = take!(wide::float_f16_bytes(streams && low > 0, wide, n, opts.max_rows));
        }
        // What only a wide step of whole layers uses: the attention's output in f16 and the
        // experts of many rows.
        if whole > u64::from(MAX_BATCH) {
            let whole = whole as u32;
            let f16 = |width: u64| {
                Kernels::prefill_activation_bytes(ares_gpu::PrefillPath::F16, width as u32, whole)
            };
            s.out_f16 = take!(f16(output));
            s.z_act = if latent > 0 { take!(act_bytes(width, u64::from(whole))) } else { 0 };
            s.addresses = take!(wide::ROUNDS * 8 * c.experts().count as u64);
            s.plan_rows = take!(wide::plan_bytes(&expert_shape, whole));
            s.hidden_rows = take!(expert_shape.rows_hidden_bytes(whole));
            s.experts_f16 = take!(expert_shape.rows_activation_bytes(whole));
            s.experts_sum = take!(expert_shape.rows_sum_bytes(whole));
            s.cpu_sums = take!(u64::from(opts.cpu_sums_rows(width)) * width * 4);
        }
        // A wide step on lent VRAM: every row of a prompt reads the cells of its
        // own pick, so a layer's K and V beyond VRAM are copied to VRAM once for
        // all rows, behind the step's append, and read there. A prompt read layer
        // by layer keeps that copy in the loan of its pass (`part/pass.rs`), which
        // the micro-batches read whether they run on the own scratch or on lent
        // VRAM: the scratch of such a pass carries none.
        if opts.max_rows > opts.own_rows() && !pass_mode && any_attention && near < pages {
            s.far_stage_len = (pages - near) * geo.converted_entry_bytes();
            s.far_stage = take!(s.far_stage_len);
        }
        s.len = carve.len;
        let lent_pieces = carve.lent();

        // A flag per block of a read, and one for a route record.
        let x_flags = Q4Kernels::read_flags(opts.max_rows, c.n_embd as u32) + 16;
        let x_region = if shape.role == Role::Whole {
            0
        } else {
            (u64::from(x_flags) * 4).next_multiple_of(64) + rows * n * 4
        };

        // What the host sends with a step.
        let inbox = Inbox::lay_out(opts, n, &geo, &ix, ng.as_ref(), any_attention, any_ngram);

        let geos = vec![geo; attention.iter().flatten().count()];
        let (exact_device, exact_host) =
            kv::group_bytes(&geos, exact_slots, u64::from(opts.table_entries()));
        Ok(Self {
            slot_bytes: slot.bytes().max(64),
            layer_slot,
            exact_slots,
            exact_device,
            exact_host,
            recurrent,
            attention,
            ngram_history,
            pool_bytes: pool_bytes.max(64),
            rec: rec_layout,
            raw_bytes,
            s,
            own: s,
            lends: false,
            lent_pieces,
            inbox,
            moe_layers,
            record_stride: record_bytes.next_multiple_of(64),
            act_stride: act_bytes(n, u64::from(decode_rows)).next_multiple_of(64),
            latent_stride: latent * act_bytes(width, u64::from(decode_rows)).next_multiple_of(64),
            act_host_stride: (cpu_act_bytes(width as usize, decode_rows as usize) as u64)
                .next_multiple_of(64),
            geo,
            ix,
            indexer,
            ng,
            plan_config,
            x_flags,
            m_raw_bytes: if opts.max_rows > MAX_BATCH { rows * n * 4 } else { 0 },
            x_bytes: x_region * shape.peers as u64,
            x_region,
            departure_bytes: if shape.role == Role::Mixer {
                (shape.shares.len() * DEPARTURE_LISTS * shape.peers) as u64
                    * Departures::ENTRY_BYTES
            } else {
                0
            },
            owner_bytes: if shape.role == Role::Mixer {
                (shape.shares.len() as u64 * c.experts().count as u64).next_multiple_of(64)
            } else {
                0
            },
            addr_stage: if opts.max_rows > MAX_BATCH {
                wide::ROUNDS * 8 * c.experts().count as u64
            } else {
                0
            },
            ahead_layers,
            ahead_list_bytes: expert_shape.predict_list_bytes(decode_rows),
            ahead_logits_bytes: u64::from(ahead_layers) * expert_shape.logits_bytes(decode_rows),
            wide_input_bytes: wide_ahead
                * Kernels::prefill_activation_bytes(
                    ares_gpu::PrefillPath::F16,
                    n as u32,
                    wide_rows,
                ),
            wide_logits_bytes: wide_ahead * expert_shape.logits_bytes(wide_rows),
            wide_record_bytes: wide_ahead * wide::record_bytes(&expert_shape, wide_rows),
            wide_ids_bytes: wide_ahead
                * (4 * u64::from(expert_shape.top_k) * u64::from(wide_rows)).next_multiple_of(64),
            wide_cpu_host: if opts.max_rows > MAX_BATCH {
                wide::cpu_host_bytes(
                    width,
                    (opts.wide_cpu_rows(width), opts.cpu_rows_beside(width)),
                    opts.cpu_sums_rows(width),
                )
            } else {
                0
            },
        })
    }

    /// Laid out in pieces ([`Frame::new_in`]): the bytes the scratch of a step on lent VRAM
    /// takes of each piece, without the pieces it does not reach; `None` when it does not fit
    /// in them or no step is wider than the part's own scratch.
    pub(crate) fn lent_pieces(&self) -> Option<Vec<u64>> {
        let mut pieces = self.lent_pieces.clone().filter(|_| self.lends)?;
        while pieces.last() == Some(&0) {
            pieces.pop();
        }
        Some(pieces)
    }

    /// Where the input of a half block lies in the scratch of a step on lent VRAM.
    pub(crate) fn lent_raw(&self) -> u64 {
        self.s.m_raw
    }

    /// Bytes of the lists of predicted picks of every layer of the part, on the device and
    /// in page-locked memory.
    pub(super) fn predict_lists_bytes(&self) -> u64 {
        u64::from(self.ahead_layers) * self.ahead_list_bytes * self.moe_layers
    }

    /// Bytes of recurrent state per sequence slot.
    pub(crate) fn state_bytes_per_slot(&self) -> u64 {
        self.slot_bytes
    }

    /// Bytes of the K/V pools and key pools.
    pub(crate) fn pool_bytes(&self) -> u64 {
        self.pool_bytes
    }

    /// The bytes a page takes in the part's attention layers: the converted
    /// entries of K and V, which lie in host memory for a page beyond VRAM,
    /// and the indexer's keys, which are in VRAM for every page.
    pub(crate) fn page_parts(&self) -> (u64, u64) {
        let layers = self.attention.iter().flatten().count() as u64;
        (layers * self.geo.converted_entry_bytes(), layers * self.indexer.key_slot_bytes())
    }

    /// Bytes of everything a step needs besides weights, state and pools:
    /// scratch, kept window inputs, route records, the step's inputs, tables.
    pub(crate) fn step_bytes(&self, opts: &Options) -> u64 {
        let attention_layers = self.attention.iter().flatten().count() as u64;
        let tree_kv = if opts.trees {
            2 * attention_layers
                * u64::from(self.geo.kv_total)
                * u64::from(self.geo.head_dim)
                * 4
                * u64::from(opts.window_rows)
        } else {
            0
        };
        let tree_state = if opts.trees { self.rec.tree_bytes() } else { 0 };
        self.own.len
            + self.rec.kept_bytes()
            + tree_state
            + tree_kv
            + self.raw_bytes
            + (self.record_stride + self.act_stride + self.latent_stride) * self.moe_layers
            + self.inbox.len
            + self.tables_bytes(opts)
            + self.x_bytes
            + self.departure_bytes
            + self.owner_bytes
            + self.exact_device
            + self.predict_bytes()
            + self.far_copies_bytes(opts)
    }

    /// Bytes of the copies in VRAM of the far blocks the steps read (`blocks/far/copies.rs`),
    /// as the part allocates them where the backend keeps them.
    pub(crate) fn far_copies_bytes(&self, opts: &Options) -> u64 {
        match opts.far_copies() {
            0 => 0,
            slots => {
                let geos: Vec<_> =
                    self.attention.iter().flatten().map(|at| kv_layer(self, at).geo).collect();
                let far_slots = opts.pages() - opts.near_pages();
                crate::blocks::far::copies_bytes(
                    &geos,
                    far_slots,
                    slots.max(ares_gpu::FAR_MIN_SLOTS),
                )
            }
        }
    }

    /// Bytes of the predictions on the device, as `predict::State::open` allocates them.
    pub(super) fn predict_bytes(&self) -> u64 {
        if self.ahead_layers == 0 {
            return 0;
        }
        self.ahead_logits_bytes.next_multiple_of(256)
            + self.predict_lists_bytes().max(64).next_multiple_of(256)
            + self.wide_input_bytes.next_multiple_of(256)
            + self.wide_logits_bytes.next_multiple_of(256)
            + self.wide_record_bytes.next_multiple_of(256)
    }

    /// Bytes of page-locked host memory the part holds: the route records
    /// and rows of its layers with experts, the step's inputs, those of a pass, the mirror of the
    /// tables and the status word.
    pub(crate) fn pinned_bytes(&self, opts: &Options) -> u64 {
        (self.record_stride + self.act_host_stride + self.addr_stage) * self.moe_layers
            + (u64::from(self.ahead_layers) * self.ahead_list_bytes + self.wide_ids_bytes)
                * self.moe_layers
            + self.inbox.host_len
            + self.tables_bytes(opts)
            + self.exact_host
            + self.wide_cpu_host
            + self.pass_host(opts)
            + 16
    }

    /// Bytes of the page-locked buffers of a part that reads prompts layer by layer
    /// (`Part::prepare_passes`): the ring of the inboxes and the plans of the rounds.
    fn pass_host(&self, opts: &Options) -> u64 {
        if opts.pass_rows == 0 {
            return 0;
        }
        super::PASS_RING as u64 * self.inbox.host_len + opts.pieces.plan_stage as u64
    }

    /// Bytes of the tables of a part: the sequences' rows of K/V entries and of the indexer's
    /// keys, and where the group keeps exact entries (formats with a tile mean) the shadow rows
    /// of both that rows of draft windows read from a tile's leaving point on (`kv::Shadow`).
    pub(super) fn tables_bytes(&self, opts: &Options) -> u64 {
        let regions = if kv::has_exact(opts.kv.0, opts.kv.1) { 4 } else { 2 };
        (regions * 4 * u64::from(opts.table_entries())).next_multiple_of(64)
    }
}

/// CUDA's planner configuration for a part's frame on a device of `multiprocessors`
/// multiprocessors (`MixtureGpu::frame_plan`). A step whose rows all read dense windows
/// (`Part::build_plan`) ends at most at the dense limit, 2051 cells of the shipped models; every
/// later one is made of lists, which the prompt budget does not cut. At so few cells none of the
/// measured plans takes more pieces than the budget of the decode kernels gives, and the partial
/// states they would need cost expert slots (22 MB and 48 slots of the attention card, an RTX
/// 4070 beside an RTX 3060): no waves beyond that budget.
pub(crate) fn frame_plan_config(multiprocessors: u32) -> PlanConfig {
    PlanConfig { prompt_waves: 0, ..PlanConfig::for_multiprocessors(multiprocessors) }
}

/// The most partial states a plan of device-made lists takes (`Part::build_plan`, a step with
/// a row past the dense limit): [`indexer::list_state_slots`] for this device's plans.
fn list_state_slots(target_blocks: u32, kv_heads: u32, rows: u64, alone: u32) -> u64 {
    indexer::list_state_slots(target_blocks, kv_heads, rows, alone)
}

#[cfg(test)]
mod tests {
    use ares_cuda::{KeyFormat, SELECT_MAX_BLOCKS, SelectionRule};

    use super::*;

    /// The load refuses a context per sequence past the selection's [`SELECT_MAX_BLOCKS`]
    /// blocks, and takes one up to it: the 35B's own 1 048 576 cells in blocks of 4 fit.
    #[test]
    fn a_sequence_past_the_selections_blocks_is_refused() {
        let takes = |cells: u32, block: u32| {
            let shape = IndexerShape { n_head: 1, key_dim: 4, block, top_k: 8, rope_dim: 4 };
            let rule = SelectionRule::CellBudget;
            let norm = ares_gpu::IndexNorm::Rms(1e-6);
            let indexer = Indexer { shape, keys: KeyFormat::F32, rule, norm };
            indexer.check_cells(cells)
        };
        for block in [1, 2, 4] {
            let most = SELECT_MAX_BLOCKS * block;
            assert!(takes(most, block).is_ok(), "{block}");
            assert!(takes(most - 1, block).is_ok(), "{block}");
            let error = takes(most + 1, block).unwrap_err().to_string();
            assert!(error.contains("the indexer's selection takes at most"), "{error}");
        }
        assert!(takes(1 << 20, 4).is_ok());
        assert!(takes(u32::MAX, 4).is_err());
    }

    /// Every step of device-made lists stays in [`list_state_slots`]: `prompt` rows of
    /// prompts with the step's pieces and `alone` rows with their own, each with a piece
    /// of exact entries (the counts of `Part::build_plan`).
    #[test]
    fn device_made_lists_stay_in_their_bound_of_states() {
        for sms in [28, 34, 46, 170] {
            let config = PlanConfig::for_multiprocessors(sms);
            for kv_heads in [1, 2, 4] {
                for (rows, most_alone) in [(8u32, 8u32), (64, 8), (512, 4), (4096, 8)] {
                    let bound = list_state_slots(
                        config.target_blocks,
                        kv_heads,
                        u64::from(rows),
                        most_alone,
                    );
                    let alone_pieces = (config.target_blocks / kv_heads).clamp(1, MAX_PIECES);
                    for alone in 0..=most_alone.min(rows) {
                        let prompt = rows - alone;
                        let step = (config.target_blocks / (prompt.max(1) * kv_heads))
                            .clamp(1, MAX_PIECES);
                        let slots = u64::from(prompt * (step + 1) + alone * (alone_pieces + 1));
                        assert!(
                            slots <= bound,
                            "{sms} {kv_heads} {rows} {alone}: {slots} > {bound}"
                        );
                    }
                }
            }
        }
    }

    /// The MTP block beside parts whose own steps have 512 rows follows the model in
    /// launches of 64 rows that only write keys, and runs links of up to eight: the
    /// buffers of what writing keys skips (the queries, the attention's output, the
    /// experts) hold eight rows, those of the keys and values 64. Until 2026-12-07 the
    /// block's steps had eight rows at most; on the 35B a frame of 64 whole rows took 57 MiB
    /// more than one of eight where the lean one takes 11 (the block's buffers in all, with
    /// the follow's uploads and key inputs, 18 MiB more: `mtp::KEY_LAUNCHES`).
    #[test]
    fn the_mtp_blocks_steps_that_only_write_keys_keep_buffers_for_keys_alone() {
        use crate::mixture::describe;
        use crate::mixture::mtp::block_options;
        let path = std::env::temp_dir().join(format!("frame-mtp-{}.gguf", std::process::id()));
        std::fs::write(&path, crate::qwen4exp::synthetic::Synthetic::small(1).bytes()).unwrap();
        let (_, config) = describe(&ares_gguf::Gguf::open(&path).unwrap()).unwrap();
        let _ = std::fs::remove_file(&path);
        let block = config.draft_block(config.ff[0], crate::pipeline::BlockResidual::Streams);
        let part = Options { max_rows: 512, max_slots: 2, cells: 4096, ..Options::default() };
        let opts = block_options(&part);
        assert_eq!((opts.max_rows, opts.whole_rows(), opts.logit_rows), (64, 8, 8));
        let shape = PartShape::whole(&block, 0..1, true);
        let lean = Frame::new(&block, &opts, &shape, 28).unwrap();
        let whole = Frame::new(&block, &Options { whole_rows: 0, ..opts.clone() }, &shape, 28);
        let eight = Frame::new(&block, &Options { max_rows: 8, ..opts.clone() }, &shape, 28);
        let (whole, eight) = (whole.unwrap(), eight.unwrap());
        assert!(eight.s.len < lean.s.len && lean.s.len < whole.s.len);
        let (hq, hkv) = block.attention_dims();
        let (hq, hkv) = (hq as u64, hkv as u64);
        let (s, w) = (lean.s, whole.s);
        // Keys and values: 64 rows; the attention's output and its gates: eight.
        assert!(s.v - s.k >= 64 * hkv * 4 && s.agate - s.v >= 64 * hkv * 4);
        assert!(s.k - s.o >= 8 * hq * 4 && s.k - s.o < 64 * hq * 4);
        assert!(w.k - w.o >= 64 * hq * 4);
        // The attention's partial states: those of eight rows.
        assert_eq!(lean.s.attn_state_bytes, eight.s.attn_state_bytes);
        // A plan of 64 rows that only write keys fits the step's inputs.
        assert!(lean.inbox.plan_cap >= 96 * 64 && lean.inbox.plan_cap < whole.inbox.plan_cap);
    }

    /// A model that takes lent wide steps keeps the wide step's far copy and prediction
    /// buffers for its lent scratch; one opened for passes drops both, since a pass keeps its
    /// far copy in its own loan and runs no wide step's predictions (#409 review).
    #[test]
    fn pass_frames_drop_the_wide_far_copy_and_prediction_buffers() {
        use crate::mixture::describe;
        let path = std::env::temp_dir().join(format!("frame-pass-{}.gguf", std::process::id()));
        let mut synthetic = crate::qwen4exp::synthetic::Synthetic::small(1);
        // A head width with converted entries in the K/V pools (a converted entry of a 12-wide
        // head would be empty).
        synthetic.shape.head_dim = 128;
        synthetic.shape.indexer_dim = 128;
        std::fs::write(&path, synthetic.bytes()).unwrap();
        let (_, config) = describe(&ares_gguf::Gguf::open(&path).unwrap()).unwrap();
        let _ = std::fs::remove_file(&path);
        let shape = PartShape::whole(&config, 0..config.n_layer(), true);
        let opts = Options {
            max_rows: 64,
            own_rows: 16,
            max_slots: 2,
            cells: 4096,
            pool_pages: 16,
            near_pages: Some(1),
            ..Options::default()
        };
        let lent = Frame::new(&config, &opts, &shape, 28).unwrap();
        assert!(lent.lends);
        assert!(lent.s.far_stage_len > 0, "a lent wide step copies a layer's far slots");
        let passed =
            Frame::new(&config, &Options { pass_rows: 512, ..opts.clone() }, &shape, 28).unwrap();
        assert_eq!(passed.s.far_stage_len, 0);
        // A step on the part's own scratch has that scratch's sizes, and not the lent one's.
        let small = Options { max_rows: 16, own_rows: 0, ..opts.clone() };
        let small = Frame::new(&config, &small, &shape, 28).unwrap().s;
        for (own, lent, small) in [
            (lent.own.scores_bytes, lent.s.scores_bytes, small.scores_bytes),
            (lent.own.attn_state_bytes, lent.s.attn_state_bytes, small.attn_state_bytes),
        ] {
            assert!(own == small && own < lent, "{own} of {small}, {lent} lent");
        }
        assert!(lent.own.counts - lent.own.scores >= lent.own.scores_bytes);
        assert!(lent.wide_logits_bytes > passed.wide_logits_bytes);
        assert!(lent.wide_input_bytes > passed.wide_input_bytes);
    }

    #[test]
    fn the_carve_starts_every_buffer_on_a_line_and_in_one_piece() {
        let line = Kernels::ACTIVATION_LINE;
        for pieces in [vec![], vec![3000, 5000, 100_000], vec![1 << 20, 4096]] {
            let mut carve = PieceCarve::new(&pieces);
            let ends: Vec<u64> = carve.ends.clone();
            let starts: Vec<u64> = carve.starts.clone();
            for bytes in [1, 16, 80, 130, 700, 2049, 64, 3, 1000, 1500] {
                let at = carve.take(bytes);
                assert_eq!(at % line, 0, "{pieces:?}: a buffer of {bytes} at {at}");
                let inside = starts.iter().zip(&ends).any(|(s, e)| at >= *s && at + bytes <= *e);
                assert!(pieces.is_empty() || inside || !carve.fits, "{pieces:?}: {at}+{bytes}");
            }
        }
    }
}
