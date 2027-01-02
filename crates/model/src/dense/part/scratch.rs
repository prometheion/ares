//! The memory of a step on a device: the buffers of the scratch, laid out for
//! the widest block of the part ([`Survey`], [`Scratch`]), the records of a
//! step's groups, and the room for its attention plans ([`plan_bytes`],
//! [`stage_plan`]).

use ares_cuda::MAX_BATCH;
use ares_gpu::{CacheGeometry, Gpu, ListHandOver, ListedRow, PlanConfig as _, PrefillPath};
use ares_gpu::{Kernels as _, MixerKernels as _, Plan as _};
use ares_runtime::Split;

use super::super::load::{DeviceWeights, MixerW};
use super::super::placement::Placement;
use super::super::steps::most_groups;
use super::{AttentionAt, IndexAt, Options, RecurrentAt, geometry, mtp, partial_state_bytes};
use crate::blocks::indexer::{self, Indexer, MAX_PIECES};
use crate::blocks::kv;
use crate::blocks::recurrent::{self};
use crate::blocks::rings::RingShape;
use crate::blocks::slots::SlotLayout;
use crate::pipeline::Shape;
use crate::pipeline::shape::CellScore;

/// The line of the devices' caches buffers of activations start on (CUDA's
/// `Kernels::ACTIVATION_LINE`, which holds on the other backends' devices too).
pub(super) const ACTIVATION_LINE: u64 = ares_cuda::Kernels::ACTIVATION_LINE;

/// Hands out the buffers of a scratch, one behind the other, each from the
/// start of a line of the devices' caches ([`ACTIVATION_LINE`]).
///
/// The f16 activations have to start there: a step of the tile kernels reads
/// one line of each of their rows from a start on a line and two from a start
/// between two, which made a prompt on the second device of a tensor split
/// 1 % slower when 64 bytes came to lie in front of its buffers. So where a
/// buffer starts does not depend on the sizes of the ones in front of it.
#[derive(Debug, Default)]
pub(super) struct Carve {
    pub(super) len: u64,
}

impl Carve {
    /// The offset of the next buffer, of `bytes` bytes (at least 16).
    pub(super) fn take(&mut self, bytes: u64) -> u64 {
        let at = self.len;
        self.len = (at + bytes.max(16)).next_multiple_of(ACTIVATION_LINE);
        at
    }
}

/// Offsets of the step scratch. The working buffers of a layer (`w1` to `v`) are what its
/// halves write their intermediate rows to (`Part::rows`).
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Scratch {
    /// The rows of the embedding table that the host staged for the step.
    pub(super) stage: u64,
    pub(super) x: u64,
    pub(super) xn: u64,
    pub(super) p: u64,
    pub(crate) w1: u64,
    pub(crate) w2: u64,
    /// The gate and the up projection of the feed-forward part, which lie
    /// where the mixers' `w1` to `o` do: the two never are in use at once.
    pub(crate) gate: u64,
    pub(crate) up: u64,
    pub(crate) alpha: u64,
    pub(crate) beta: u64,
    pub(crate) q: u64,
    pub(crate) kv: u64,
    pub(crate) o: u64,
    pub(crate) k: u64,
    pub(crate) v: u64,
    pub(super) rope: u64,
    pub(super) act_q: u64,
    /// The bytes of `act_q`, whose rest behind the codes and scales of a step's rows is lent to
    /// the products (`ares_cuda::Lent`).
    pub(super) act_q_bytes: u64,
    pub(super) act_h: u64,
    pub(super) picked: u64,
    pub(super) logits: u64,
    pub(super) logit_parts: u64,
    pub(super) attn_state: u64,
    pub(super) attn_state_bytes: u64,
    /// The bytes at `scores`.
    pub(super) scores_bytes: u64,
    pub(super) status: u64,
    /// The low-rank temporary of the LoRA kernels: `max_rows * max_rank` f32 values.
    pub(super) lora: u64,
    /// For a residual of several streams (`streams.rs`): the other buffer of the residual,
    /// which a read that writes goes to; a read's normed streams and the partials between its
    /// two launches, for [`READ_ROWS`] rows; the half's input of those rows as activations; the
    /// injects of the two halves of a layer, for all rows; and zeros, the inject of the
    /// embedding's write; for the chain of separate kernels where a device has no fused read,
    /// its low-rank values, the down projection's output and the mixer's gate, for
    /// [`READ_ROWS`] rows. All 0 for one stream.
    pub(super) x2: u64,
    pub(super) sxn: u64,
    pub(super) partials: u64,
    pub(super) sm: u64,
    pub(super) lo: u64,
    pub(super) down: u64,
    pub(super) mgate: u64,
    pub(super) inj_a: u64,
    pub(super) inj_f: u64,
    pub(super) zeros: u64,
    /// For a residual of several streams under a tensor split: the sum of the devices' partial
    /// results of a half, which is written into the streams (`d` values a row, all rows).
    pub(super) merged: u64,
    /// The indexer's queries (normed in place) and raw keys of the step's rows, the scores of
    /// the rows it scores at a time, and the counts of their lists.
    pub(crate) iq: u64,
    /// The weights of the indexer's query heads.
    pub(crate) iw: u64,
    pub(crate) raw: u64,
    pub(super) scores: u64,
    pub(super) counts: u64,
    pub(super) len: u64,
}

/// The most rows a fused read of a stream mixer takes in one launch (`ares_cuda::Q4Kernels`'s
/// `READ_MAX_ROWS`): a step of more rows reads them in pieces of this many.
pub(super) const READ_ROWS: u32 = 8;

/// What the blocks of a part ask of the step's buffers and of the pools, read
/// off its weights: the widest row of each kind of buffer, where each block
/// keeps its recurrent state or its K and V, and the bytes of the pools and of
/// the attention's partial states.
pub(super) struct Survey {
    /// The widest convolution, value and key rows and the most value heads of
    /// a recurrent block, the widest query and K/V rows of an attention block,
    /// and the widest feed-forward row.
    pub(super) cd: u64,
    pub(super) vd: u64,
    pub(super) kd: u64,
    pub(super) nv: u64,
    pub(super) hq: u64,
    pub(super) hkv: u64,
    pub(super) f: u64,
    pub(super) recurrent_at: Vec<Option<RecurrentAt>>,
    pub(super) attention_at: Vec<Option<AttentionAt>>,
    pub(super) slot: SlotLayout,
    pub(super) rec_layout: recurrent::Layout,
    pub(super) pool: u64,
    /// The rings of the sliding layers (`None` when they stay in the pages), and the bytes of
    /// their converted entries, layer by layer.
    pub(super) rings: Option<RingShape>,
    pub(super) ring_pool: u64,
    pub(super) state_slots: u64,
    /// The indexer of the attention blocks, where they have one, and the cells a sequence may
    /// have (its table's).
    pub(super) indexer: Option<Indexer>,
    pub(super) cells: u32,
    /// The bytes of the raw keys a draft window's rows keep, all blocks together.
    pub(super) kept_raw: u64,
}

impl Survey {
    /// The survey of the blocks of `w`, with pools of `pages` pages (the K and V of the
    /// near pages of `opts` alone, [`Options::near_of`]) and
    /// `exact_slots` exact entries for `max_slots` sequences of up to `cells` cells, and the
    /// `indexer` of the attention blocks that have one.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn of<B: Gpu>(
        c: &Shape,
        w: &DeviceWeights<B>,
        opts: &Options,
        pages: u32,
        exact_slots: u32,
        max_slots: u32,
        cells: u32,
        indexer: Option<Indexer>,
        plan_config: B::PlanConfig,
    ) -> Self {
        let mut v = Self {
            cd: 0,
            vd: 0,
            kd: 0,
            nv: 0,
            hq: 0,
            hkv: 0,
            f: 0,
            recurrent_at: Vec::new(),
            attention_at: Vec::new(),
            slot: SlotLayout::new(),
            rec_layout: recurrent::Layout::new(opts.state, opts.window_rows, c.recurrent.key_eps),
            pool: 0,
            rings: c.rings(opts.kv, opts.max_rows),
            ring_pool: 0,
            state_slots: 0,
            indexer,
            cells,
            kept_raw: 0,
        };
        let (mut exact_at, mut ring_exact_at) = (0u64, 0u64);
        let near = opts.near_of(pages).unwrap_or(pages);
        for block in &w.blocks {
            let layer = block.layer;
            let (mut r_at, mut a_at) = (None, None);
            match &block.mixer {
                MixerW::Recurrent(r) => {
                    let s = r.shape;
                    v.cd = v.cd.max(u64::from(s.conv_dim()));
                    v.vd = v.vd.max(u64::from(s.value_dim()));
                    v.kd = v.kd.max(u64::from(s.key_dim()));
                    v.nv = v.nv.max(u64::from(s.n_v_heads));
                    r_at = Some(v.rec_layout.layer(s, &mut v.slot));
                }
                MixerW::Attention(a) => {
                    let geo = geometry(c, opts.kv, a.n_kv);
                    v.hq = v.hq.max(u64::from(a.n_head) * u64::from(geo.head_dim));
                    v.hkv = v.hkv.max(u64::from(a.n_kv) * u64::from(geo.head_dim));
                    let rings = v.rings.filter(|_| c.ringed(layer, opts.max_rows));
                    let ring = rings.is_some();
                    let kv = kv::Layer {
                        geo,
                        pool: if ring { v.ring_pool } else { v.pool },
                        exact: if ring { ring_exact_at } else { exact_at },
                        window: c.window(layer).map(|w| w as u32),
                        ring,
                    };
                    if let Some(rings) = rings {
                        let (converted, exact) = rings.sequence_bytes(&geo);
                        v.ring_pool += u64::from(max_slots) * converted;
                        ring_exact_at +=
                            u64::from(max_slots) * exact + rings.step_bytes(&geo, max_slots);
                    } else {
                        // The converted entries of the near pages; those of the pages beyond are
                        // in the far pool (`Part::open_far`).
                        v.pool += u64::from(near) * geo.converted_entry_bytes();
                        exact_at += u64::from(exact_slots) * geo.exact_entry_bytes();
                    }
                    let mut partial = partial_state_bytes(plan_config, &geo, opts, max_slots);
                    // The indexer's pooled keys after the block's K and V in the pages, its
                    // carry in the slot, a draft window's raw keys in the kept buffer; a step
                    // with a row past the dense limit reads device-made lists, whose partial
                    // states have a bound of their own.
                    let index = match (&a.indexer, &v.indexer) {
                        (Some(_), Some(ix)) => {
                            let at = IndexAt {
                                key_pool: v.pool,
                                carry: v.slot.take(ix.carry_bytes()),
                                kept_raw: v.kept_raw,
                            };
                            v.pool += u64::from(pages) * ix.key_slot_bytes();
                            v.kept_raw +=
                                u64::from(opts.window_rows) * u64::from(ix.shape.key_dim) * 4;
                            let alone = opts.window_rows.max(max_slots);
                            let rows = u64::from(opts.max_rows);
                            let lists = indexer::list_state_slots(
                                plan_config.target_blocks(),
                                geo.kv_heads,
                                rows,
                                alone,
                            );
                            let state = u64::from(geo.kv_heads * geo.q_per_kv)
                                * (u64::from(geo.head_dim) + 1)
                                * 4;
                            partial = partial.max(lists * state);
                            Some(at)
                        }
                        _ => None,
                    };
                    a_at = Some(AttentionAt { kv, index });
                    v.state_slots = v.state_slots.max(partial);
                }
                MixerW::Empty => {}
            }
            if let Some(ffn) = &block.ffn {
                v.f = v.f.max(u64::from(ffn.gate.n_out));
            }
            v.recurrent_at.push(r_at);
            v.attention_at.push(a_at);
        }
        v
    }
}

impl Scratch {
    /// The scratch of a step of `opts.max_rows` rows for blocks as `survey`
    /// found them (with the MTP block's needs in it), the rows the host staged
    /// in front when the part stages them (`stage`, their bytes), and room for
    /// the MTP block's activations (`mtp`).
    pub(super) fn lay_out<B: Gpu>(
        c: &Shape,
        opts: &Options,
        survey: &Survey,
        w: &DeviceWeights<B>,
        stage: Option<u64>,
        mtp: Option<&mtp::MtpSizes>,
    ) -> Self {
        let Survey { cd, vd, kd, nv, hq, hkv, f, state_slots, .. } = *survey;
        let (d, rows) = (c.n_embd as u64, u64::from(opts.max_rows));
        let wide = d * c.n_stream as u64;
        let mut s = Scratch::default();
        let mut carve = Carve::default();
        let mut take = |bytes: u64| carve.take(bytes);
        let rope_pairs = (c.attention.rope.dim / 2) as u64;
        // The rows of the embedding table the host staged (`blocks/rows.rs`).
        // A part that stages none has no such buffer: nothing in front of the
        // others.
        s.stage = stage.map_or(0, &mut take);
        s.x = take(rows * wide * 4);
        s.xn = take(rows * d * 4);
        s.p = take(rows * d * 4);
        // The buffers of a mixer (the projections, the queries and keys, the
        // output) and the two of the feed-forward part (gate and up) are in use
        // in turn, so they share one region: the larger of the two sets. A head
        // in parts also computes in it, after the last block.
        let logit_rows = u64::from(opts.logit_rows);
        let head_rows = w.head.as_ref().map_or(0, |h| u64::from(h.n_out));
        let in_parts = w.head.as_ref().is_some_and(|h| h.parts.len() > 1);
        // The output of a mixer, and before it the normed input of an indexer's queries.
        let out = vd.max(hq).max(c.indexer_input() as u64);
        let widths = [cd.max(2 * hq), vd.max(hkv), kd.max(hq), (kd + vd).max(hq), out];
        let place = |width: u64| (rows * width * 4).next_multiple_of(64);
        let mixer: u64 = widths.iter().map(|w| place(*w)).sum();
        let region = take(mixer.max(2 * place(f)).max(if in_parts {
            logit_rows * head_rows * 4
        } else {
            0
        }));
        s.w1 = region;
        s.w2 = s.w1 + place(widths[0]);
        s.q = s.w2 + place(widths[1]);
        s.kv = s.q + place(widths[2]);
        s.o = s.kv + place(widths[3]);
        s.gate = region;
        s.up = region + place(f);
        s.logit_parts = region;
        s.alpha = take(rows * nv * 4);
        s.beta = take(rows * nv * 4);
        s.k = take(rows * hkv * 4);
        s.v = take(rows * hkv * 4);
        s.rope = take(rows * rope_pairs * 8);
        let widest = d.max(vd).max(hq).max(f);
        // The decode kernels in several launches (`Part::in_batches`) read the rows in batches
        // of `MAX_BATCH`, each batch with its scales behind it: room for the last, partial one
        // as for a whole batch, and for the padding between the batches.
        s.act_q_bytes = B::Kernels::quantized_activation_bytes(
            widest as u32,
            opts.max_rows.next_multiple_of(MAX_BATCH),
        )
        .max(B::Kernels::quantized_activation_bytes(
            d as u32,
            opts.logit_rows.next_multiple_of(MAX_BATCH),
        ))
        .max(mtp.map_or(0, |sizes| sizes.act_q))
            + 256;
        s.act_q = take(s.act_q_bytes);
        s.act_h = take(
            B::Kernels::prefill_activation_bytes(
                PrefillPath::F16,
                widest as u32,
                opts.max_rows.max(opts.logit_rows),
            )
            .max(mtp.map_or(0, |sizes| sizes.act_h)),
        );
        s.picked = take(logit_rows * d * 4);
        s.logits = take(logit_rows * head_rows * 4);
        s.attn_state = take(state_slots);
        s.attn_state_bytes = state_slots;
        s.status = take(16);
        let lora_rank =
            w.lora_groups.iter().flat_map(|g| g.entries.iter()).map(|e| e.rank).max().unwrap_or(0);
        s.lora = if lora_rank > 0 { take(rows * u64::from(lora_rank) * 4) } else { 0 };
        if c.n_stream > 1 {
            let (hc, rank) = (c.n_stream as u32, c.stream_mix.rank() as u32);
            let piece = u64::from(READ_ROWS.min(opts.max_rows));
            s.x2 = take(rows * wide * 4);
            let act = |n: u64| ares_quant::act::Layout::of(n).bytes;
            // As activations, whose values the chain's products read.
            s.sxn = take(act(piece * wide));
            s.partials = take(B::MixerKernels::read_partials(piece as u32, hc, rank) * 4);
            s.sm = take(act(d * piece));
            s.lo = take(act(piece * u64::from(rank)));
            s.down = take(piece * u64::from(rank) * 4);
            s.mgate = take(piece * wide * 4);
            s.inj_a = take(rows * u64::from(hc) * 4);
            s.inj_f = take(rows * u64::from(hc) * 4);
            s.zeros = take(rows * u64::from(hc) * 4);
            s.merged = take(rows * d * 4);
        }
        if let Some(ix) = &survey.indexer {
            let (heads, key) = (u64::from(ix.shape.n_head), u64::from(ix.shape.key_dim));
            s.iq = take(rows * heads * key * 4);
            s.raw = take(rows * key * 4);
            let weighted = c.attention_indexer().is_some_and(|ix| ix.score == CellScore::Weighted);
            if weighted {
                s.iw = take(rows * heads * 4);
            }
            s.scores_bytes = ix.scores_bytes(rows, 1, survey.cells);
            s.scores = take(s.scores_bytes);
            s.counts = take(rows * 16);
        }
        s.len = carve.len;
        s
    }
}

/// The bytes of the records of the groups of a step: per group a header, its
/// segments, and a token and four positions per row.
pub(super) fn group_bytes(placement: &Placement, opts: &Options, max_slots: u32) -> u64 {
    if placement.split != Split::Single && opts.pipeline_rows > 0 {
        let (groups, _) = most_groups(placement.split, opts.pipeline_rows, opts.max_rows);
        let groups = u64::from(groups);
        let rows = u64::from(opts.max_rows);
        (groups * (96 + 32 * u64::from(max_slots)) + 24 * rows).next_multiple_of(64)
    } else {
        64
    }
}

/// Room for the attention plans of a step: one per group of rows and number
/// of KV heads a block of the part has (`attention_at`), each as large as a plan
/// of a step can be (`PlanConfig::plan_bytes_bound`, with the rows alone and the
/// sequences of the partial states' bound), on a line of its own. A step puts
/// its plans there ([`stage_plan`]) and never allocates or waits for the device
/// for one: an allocation or a blocking copy inside a step can wait for a kernel
/// that waits for the other device's thread, the libcuda deadlock of
/// `ares_cuda::gate`.
pub(super) fn plan_bytes<B: Gpu>(
    survey: &Survey,
    placement: &Placement,
    opts: &Options,
    config: B::PlanConfig,
    slots: u32,
) -> u64 {
    let mut geos: Vec<(CacheGeometry, Option<u32>, bool)> =
        survey.attention_at.iter().flatten().map(|a| (a.geo, a.kv.window, a.kv.ring)).collect();
    geos.sort_unstable_by_key(|(geo, window, ring)| (geo.kv_heads, *window, *ring));
    geos.dedup_by_key(|(geo, window, ring)| (geo.kv_heads, *window, *ring));
    let (groups, _) = most_groups(placement.split, opts.pipeline_rows, opts.max_rows);
    let groups = u64::from(groups);
    let alone = opts.window_rows.max(slots);
    let mean = opts.kv.0.has_mean() || opts.kv.1.has_mean();
    let plan = |geo: &CacheGeometry, window: Option<u32>| {
        let mut planned = config
            .plan_bytes_bound(geo.kv_heads, geo.q_per_kv, opts.max_rows, alone, slots, mean)
            .next_multiple_of(PLAN_LINE);
        if window.is_some() {
            // A sliding layer plans prompt rows past the window as sparse rows of their own (on
            // Vulkan, and the rows a step has beyond its prompt tiles), one item per KV
            // head and piece: cover rows + the budget's pieces, each with ranges, cut by rows
            // where the device's shapes hold fewer vectors.
            let items = (u64::from(opts.max_rows) + u64::from(config.target_blocks()))
                * u64::from(geo.kv_heads)
                * config.cut_items_bound(geo.q_per_kv);
            planned += (items * (48 + 4 * 12)).next_multiple_of(PLAN_LINE);
        }
        // A step with a row past an indexer's dense limit reads device-made lists: the most
        // pieces on every row, and the hand-over of each row in front of the plan.
        let listed = survey.indexer.as_ref().map_or(0, |ix| {
            let pieces = (config.target_blocks() / geo.kv_heads.max(1)).clamp(1, MAX_PIECES);
            let rows: Vec<ListedRow> = (0..opts.max_rows)
                .map(|row| ListedRow { row, table: 0, pos: 0, converted: pieces, exact: 1 })
                .collect();
            let (plan, _) = <B::Plan as ares_gpu::Plan<B>>::listed(
                opts.max_rows,
                &rows,
                geo.kv_heads,
                geo.q_per_kv,
                ix.list_cap(),
            );
            plan.bytes().next_multiple_of(PLAN_LINE)
                + (u64::from(opts.max_rows) * ListHandOver::BYTES as u64)
                    .next_multiple_of(PLAN_LINE)
        });
        planned.max(listed)
    };
    (groups * geos.iter().map(|(geo, window, _)| plan(geo, *window)).sum::<u64>()).max(PLAN_LINE)
}

/// Where each plan of a step starts in the room for plans ([`plan_bytes`]).
pub(super) const PLAN_LINE: u64 = 64;

/// How far the plans of a step fill the room for plans: the end of the last one, and the end of
/// what the host wrote, which is all a step sends (behind it lie ranges the device writes).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Planned {
    pub(super) used: usize,
    pub(super) written: usize,
}

impl Planned {
    /// Room for `bytes` that the host writes, on a line of its own; `None` when they do not fit.
    pub(super) fn take<'r>(&mut self, room: &'r mut [u8], bytes: usize) -> Option<&'r mut [u8]> {
        let at = self.used.next_multiple_of(PLAN_LINE as usize);
        let taken = room.get_mut(at..at.checked_add(bytes)?)?;
        (self.used, self.written) = (at + bytes, at + bytes);
        Some(taken)
    }
}

/// Writes `plan` into `room` (page-locked memory that one copy of the step
/// sends to the device) after what the step's plans took before
/// and returns where it starts, a multiple of [`PLAN_LINE`]; `planned` then covers
/// it. `None` when the plan does not fit: the room holds every plan a step of
/// the part can make, and a step neither allocates nor waits for the device
/// for one that is larger (`Plan::upload` would do both).
pub(super) fn stage_plan<B: Gpu>(
    room: &mut [u8],
    planned: &mut Planned,
    plan: &B::Plan,
) -> Option<u64> {
    let (bytes, written) = (plan.bytes() as usize, plan.written() as usize);
    let mut after = *planned;
    plan.write(after.take(room, bytes)?);
    let at = after.used - bytes;
    after.written = at + written;
    *planned = after;
    Some(at as u64)
}

#[cfg(test)]
mod tests {
    use ares_gpu::{CacheFormat, Cuda, ENTRY_CELLS};

    use super::*;

    /// A step's plans go into the room for plans one after the other, each on a line; one
    /// larger than what is left is refused and leaves the room as it was, so a step never
    /// takes the path that allocates and waits for the device (`Plan::upload`, the libcuda
    /// deadlock of `ares_cuda::gate`).
    #[test]
    fn a_plan_larger_than_the_room_is_refused_not_uploaded() {
        let geo = CacheGeometry {
            k: CacheFormat::Q8,
            v: CacheFormat::Q8,
            head_dim: 256,
            kv_heads: 4,
            kv_total: 4,
            first_kv_head: 0,
            q_per_kv: 6,
        };
        let config = ares_cuda::PlanConfig::for_multiprocessors(46);
        let plan = |rows: u32, pos0: u32| {
            let entries: Vec<u32> = (0..(pos0 + rows).div_ceil(ENTRY_CELLS)).collect();
            let mut planner = ares_cuda::Planner::new(geo, config, rows);
            planner.dense(0, &entries, 0, rows, pos0);
            planner.finish()
        };
        let (small, large) = (plan(8, 300), plan(256, 20_000));
        let small_bytes = small.layout().bytes as usize;
        assert!(large.layout().bytes as usize > 2 * small_bytes);
        let mut room = vec![0u8; 2 * small_bytes.next_multiple_of(PLAN_LINE as usize)];
        let mut used = Planned { used: 0, written: 0 };
        assert_eq!(stage_plan::<Cuda>(&mut room, &mut used, &small), Some(0));
        assert_eq!((used.used, used.written), (small_bytes, small_bytes));
        let (before, taken) = (room.clone(), used);
        assert_eq!(
            stage_plan::<Cuda>(&mut room, &mut used, &large),
            None,
            "the large plan is refused"
        );
        assert_eq!((used, &room), (taken, &before), "a refused plan leaves the room");
        let at =
            stage_plan::<Cuda>(&mut room, &mut used, &small).expect("a second small plan fits");
        assert_eq!(at, small_bytes.next_multiple_of(PLAN_LINE as usize) as u64);
        let mut written = vec![0u8; small_bytes];
        small.write(&mut written);
        assert_eq!(&room[at as usize..at as usize + small_bytes], &written[..]);
        // The ranges a kernel writes take their room and are not among the bytes to send.
        let row = ListedRow { row: 0, table: 0, pos: 9000, converted: 2, exact: 0 };
        let (listed, _) = <ares_cuda::Plan as ares_gpu::Plan<Cuda>>::listed(1, &[row], 2, 8, 514);
        let mut room = vec![0u8; listed.layout().bytes as usize];
        let mut used = Planned { used: 0, written: 0 };
        assert_eq!(stage_plan::<Cuda>(&mut room, &mut used, &listed), Some(0));
        assert_eq!(used.used, room.len());
        assert!(used.used - used.written >= 514 * 12, "{used:?}");
    }

    /// Every buffer of a scratch starts on a line, whatever the sizes of the
    /// buffers in front of it, and none reaches into the next.
    #[test]
    fn the_buffers_of_a_scratch_start_on_a_line() {
        let line = ACTIVATION_LINE;
        let sizes = [0, 1, 16, 63, 64, 65, 127, 128, 192, 2200, 17600, 1_126_400, 10_485_760];
        for first in sizes {
            let mut carve = Carve::default();
            let mut end = 0;
            for bytes in std::iter::once(first).chain(sizes) {
                let at = carve.take(bytes);
                assert_eq!(at % line, 0, "{bytes} bytes behind {first} start at {at}");
                assert!(at >= end, "{bytes} bytes at {at} lie in the buffer that ends at {end}");
                end = at + bytes.max(16);
            }
            assert!(carve.len >= end);
            assert_eq!(carve.len % line, 0);
        }
    }
}
