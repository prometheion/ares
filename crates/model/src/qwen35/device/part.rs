//! One device's part of the model: its weights, its recurrent state, its
//! scratch, and the kernels of a step.
//!
//! A step is enqueued whole on the device's stream and nothing here waits for
//! the device or allocates: the attention plans of a step go into room the
//! part keeps for the largest plans its steps can make ([`stage_plan`]).
//!
//! Under a tensor split a part is a narrower model (fewer heads, fewer inner
//! rows) whose two outputs per block are partial sums; under a layer split it
//! is a range of whole blocks.

use std::ops::Range;
use std::sync::{Arc, Mutex};

use ares_core::Ledger;
use ares_cuda::{MAX_BATCH, PUSH_MAX_ROWS, PUSH_MAX_VALUES, Segment, WeightRange};
use ares_gpu::{
    ActivationForm, AttentionShape, CacheFormat, CacheGeometry, Cuda, DevicePtr, ENTRY_CELLS,
    EmbedRows, Gpu, OutputGate, Precision, PrefillPath, PushSlot, RopeParams, StateFormat,
    StepDims, WeightLayout, Wire,
};
use ares_gpu::{
    AttentionKernels as _, Device as _, DeviceBuffer as _, Event as _, Kernels as _,
    LayerKernels as _, PinnedBuffer as _, Plan as _, PlanBuffers as _, PlanConfig as _,
    Planner as _, Stream as _,
};
use ares_quant::act;
use ares_runtime::{GraphCounts, Links, Logits, ModelError, PinnedRam, Split};

use super::choose::{Balance, LayoutReport, Layouts, decode_in_batches, file_path};
use super::load::{
    AttentionW, BlockW, DeviceWeights, FfnW, LoadOptions, Mat, MixerW, RecurrentW, read_matrix,
};
use super::placement::Placement;
use crate::blocks::rows::{self, EmbeddingReport, HostTable, Stage};
use crate::qwen35::Config;
use crate::qwen35::weights::Weights;

mod dflash;
#[path = "mtp.rs"]
mod mtp;
mod resume;
mod tensor;

use crate::blocks::forms::Reach;
use crate::blocks::graphs::{self, StepGraphs};
use crate::blocks::invalid;
use crate::blocks::kv;
use crate::blocks::recurrent::{self, Inputs, Recurrent};
use crate::blocks::slots::{Arena, Checkpoint, Extent, Places, SlotLayout};
use crate::blocks::step;

pub use crate::blocks::slots::CopyTimes;
pub use mtp::{MtpBytes, MtpChain, MtpStep, MtpTimes};
pub(crate) use resume::declared;
pub use resume::{checkpoint_bytes, state_slot_bytes};

pub use crate::blocks::PAGE_ENTRY;

pub use crate::blocks::mtp::MTP_KV;

/// The partly used pages (tails) per sequence slot that the prefix cache may
/// hold. A tail keeps an exact entry for as long as it exists, so the exact
/// pool is sized for them: one per slot serves a conversation that goes on from
/// its last answer (`blocks/slots.rs`, the same for every model).
pub const TAILS_PER_SLOT: u32 = crate::blocks::slots::TAILS_PER_SLOT;

/// The most rows of a step whose blocks run as CUDA graphs: the steps of a generating
/// sequence and its draft windows. A wider step reads a prompt, whose row counts differ from
/// step to step, and whose kernels are long enough that the time between them does not
/// count.
pub const GRAPH_ROWS: u32 = 16;

/// The choices of a device implementation.
#[derive(Clone, Debug)]
pub struct Options {
    /// How the matrix products round. A matrix in its device layout is
    /// multiplied with f16 operands at any number of rows, and the two
    /// differ only in how the tensor cores add up: [`Precision::Exact`]
    /// always in f32. For a matrix in the file's layout
    /// [`Precision::Fast`] takes the decode kernels (8-bit activations) for
    /// steps of up to eight rows and each type's fastest tensor-core path
    /// above; [`Precision::Exact`] takes the f16 tensor-core path for every
    /// product. The server always runs [`Precision::Fast`]; the exact products
    /// are a tool of the tests, which hold the device to the CPU reference.
    pub precision: Precision,
    /// How the partial results of a tensor split cross between the devices
    /// ([`Options::wire`]): f16 by default, f32 in the exact mode whatever
    /// this says. The server always runs the default; f32 with the fast
    /// products is a tool of the tests and the reference of the measurement
    /// of fewer bits on the link (`docs/dev/experiments/merge-bits.md`).
    pub wire: Wire,
    /// How each matrix gets its layout on the device: by default measured
    /// per matrix when the model is loaded, decode steps first.
    pub layouts: Layouts,
    /// How the delta-rule matrices are stored.
    pub state: StateFormat,
    /// The formats of K and of V of the model's attention blocks. With a tile
    /// mean (`q7` to `q4`) the device keeps a second, small pool of exact
    /// entries and converts tiles as they leave the newest cells
    /// ([`PAGE_ENTRY`] names the converted entry of a page).
    pub kv: (CacheFormat, CacheFormat),
    /// The most rows of a step: decides the scratch. Every weight type has
    /// a tile kernel, so a wide step pays for every file. The default is
    /// where the rate of reading a prompt stopped growing on Qwen3.8-27B
    /// (2026-11-12, an RTX 4070 and an RTX 3060, prompts of 2048 tokens): the
    /// `Q4_K_S` file on a tensor split of 0.625 / 0.375 read 870, 952, 1238,
    /// 1358, 1363 and 1370 tokens per second in steps of 128, 256, 384, 512,
    /// 768 and 1024 rows (a scratch of 59, 90, 122, 153, 216 and 279 MiB on
    /// the RTX 4070), the `IQ2_XXS` file on one RTX 4070 1008, 1131, 1172 and
    /// 1213 in steps of 128, 256, 512 and 1024 rows (76, 119, 205 and 377
    /// MiB). Files in `f32`, `f16` or `bf16` have not been measured.
    pub max_rows: u32,
    /// The most rows of a step whose logits are wanted.
    pub logit_rows: u32,
    /// The most rows of a step that verifies drafts (a window whose rows may
    /// be rejected keeps its inputs per recurrent block); 0 for none.
    pub window_rows: u32,
    /// The tokens the model's MTP block may propose (a model with a
    /// next-token-prediction block drafts with it whenever `window_rows`
    /// allows drafts): the rows of these tokens come first in the output
    /// head, and the draft head reads only them. `None`: the tokens whose
    /// rows are on the block's device, which are all of them unless a tensor
    /// split cuts the head.
    pub draft_vocabulary: Option<Arc<[u32]>>,
    /// Whether the next-token-prediction block drafts, when the model has one
    /// and windows may carry drafts.
    pub mtp: bool,
    /// The MTP block from a file of its own (architecture
    /// [`crate::qwen35::MTP_ARCHITECTURE`]), in place of the model file's.
    pub mtp_file: Option<Arc<ares_gguf::Gguf>>,
    /// A DFlash drafter from a file of its own: it drafts when windows may
    /// carry drafts, on the device that embeds (not under a layer split).
    pub dflash: Option<Arc<crate::dflash::File>>,
    /// Under a layer split, the rows a device hands to the next at a time: a
    /// step of at least twice as many certain rows is cut into groups of this
    /// size, and the devices work on different groups of the step at once.
    /// Under a tensor split, a step of more certain rows than this is cut
    /// into groups of this size, and a group's partial results travel while
    /// the device computes the next group. 0 keeps every step whole.
    ///
    /// The default of 256 is a measurement on compute capabilities 8.6 and
    /// 8.9 (RTX 3060 and RTX 4070, Qwen3.8-27B: 128 rows read a prompt 25 %
    /// slower, 512 rows without a second group 34 % slower). No other class
    /// was measured; the right size is where the tensor-core kernels of a
    /// class reach their rate and a group's parcel still crosses the link
    /// in less time than the next group computes.
    pub pipeline_rows: u32,
    /// Where the parts add up the device time of their kernels, by kind.
    pub profile: Option<Arc<Profile>>,
    /// Whether steps of few rows run their blocks as CUDA graphs (`GRAPH_ROWS`,
    /// `blocks/graphs.rs`). The server always runs them; the launches kernel by kernel are a
    /// tool of the tests and of `qwen35_run --launches`, which hold the graphs to the bits of
    /// the launches.
    pub graphs: bool,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            precision: Precision::Fast,
            wire: Wire::F16,
            layouts: Layouts::default(),
            state: StateFormat::F32,
            kv: (CacheFormat::Q8, CacheFormat::Q8),
            max_rows: 512,
            logit_rows: 8,
            window_rows: 0,
            draft_vocabulary: None,
            mtp: true,
            mtp_file: None,
            dflash: None,
            pipeline_rows: 256,
            profile: None,
            graphs: true,
        }
    }
}

/// Where an attention block keeps a tile of a sequence, for tests that read
/// the stored keys and values ([`Part::kv_place`]).
#[derive(Clone, Copy, Debug)]
pub struct KvPlace {
    pub geo: CacheGeometry,
    /// A converted entry, at `offset` in the engine's pool of pages; otherwise
    /// an exact entry, at `offset` in [`Part::exact_kv`].
    pub converted: bool,
    pub offset: u64,
}

/// What a stretch of a step's kernels is, for [`Profile`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    /// Matrix products and the preparation of their activations.
    Weights = 0,
    /// Norms, convolution, delta rule, fused activations, gathers, adds.
    Layers = 1,
    /// Attention: preparing q and k, writing K and V, the attention itself.
    Attention = 2,
    /// Sums across devices and hand-overs. For the sums and hand-overs that
    /// make the stream wait inside one call (the push of a few rows, a
    /// hand-over), including the wait for the other device.
    Exchange = 3,
    /// Everything else between the start of a step and its end.
    Other = 4,
    /// The stream idle in front of a merge of a tensor split: the other
    /// devices' partial results are not there yet.
    Wait = 5,
}

/// The phases, in the order of their numbers.
pub const PHASES: [Phase; 6] =
    [Phase::Weights, Phase::Layers, Phase::Attention, Phase::Exchange, Phase::Other, Phase::Wait];

/// Device time per phase and device, added up over steps.
#[derive(Debug, Default)]
pub struct Profile {
    inner: Mutex<ProfileData>,
}

#[derive(Clone, Debug, Default)]
struct ProfileData {
    /// `[device][phase]` milliseconds.
    ms: Vec<[f64; 6]>,
    steps: Vec<u64>,
    /// `[device][merge of the step]`: the milliseconds of the device's own
    /// work in front of the merge, and of the merge with its waiting.
    merges: Vec<Vec<[f64; 2]>>,
    /// `[device]` what the copies of the prefix cache took.
    copies: Vec<CopyTimes>,
}

impl Profile {
    /// An empty profile.
    pub fn new() -> Self {
        Self::default()
    }

    fn add(&self, device: usize, ms: &[f64; 6], merges: &[[f64; 2]]) {
        let mut data = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if data.ms.len() <= device {
            data.ms.resize(device + 1, [0.0; 6]);
            data.steps.resize(device + 1, 0);
            data.merges.resize(device + 1, Vec::new());
        }
        for (sum, v) in data.ms[device].iter_mut().zip(ms) {
            *sum += v;
        }
        data.steps[device] += 1;
        let sums = &mut data.merges[device];
        if sums.len() < merges.len() {
            sums.resize(merges.len(), [0.0; 2]);
        }
        for (sum, v) in sums.iter_mut().zip(merges) {
            sum[0] += v[0];
            sum[1] += v[1];
        }
    }

    /// Per device and merge of a step under a tensor split, summed over the
    /// steps counted: the milliseconds of the device's own work between the
    /// merge before and this one, and of this merge with its waiting for the
    /// other devices. Merge `j` of a step that is not cut into groups follows
    /// half block `j - 1` (the mixer of block 0 is half 0); merge 0 follows
    /// the embedding.
    pub fn merges(&self) -> Vec<Vec<[f64; 2]>> {
        self.inner.lock().unwrap_or_else(|e| e.into_inner()).merges.clone()
    }

    /// Per device: the steps counted and the milliseconds per phase (indexed
    /// by the phase's number), summed over those steps.
    pub fn totals(&self) -> Vec<(u64, [f64; 6])> {
        let data = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        data.steps.iter().copied().zip(data.ms.iter().copied()).collect()
    }

    /// Forgets everything counted so far.
    pub fn reset(&self) {
        *self.inner.lock().unwrap_or_else(|e| e.into_inner()) = ProfileData::default();
    }
}

/// The marks of one step on a part's stream.
#[derive(Debug)]
struct Marks<B: Gpu> {
    profile: Arc<Profile>,
    events: Vec<B::Event>,
    /// The marks that end a merge of a tensor split.
    merges: Vec<usize>,
    /// The phase that ends at each event (the first event starts the step).
    phases: Vec<Phase>,
}

/// The paths to the other devices, as a part uses them: the runtime's links
/// seen from device `index`, whose stream waits for them.
#[derive(Clone, Copy, Debug)]
pub struct Exchange<'a, B: Gpu = Cuda> {
    pub links: &'a Links<B>,
    pub index: usize,
    pub stream: &'a B::Stream,
}

impl<B: Gpu> Exchange<'_, B> {
    /// The bytes one pushed sum may write, or 0 when the devices have no
    /// push path.
    fn push_bytes(&self) -> u64 {
        self.links.push_bytes()
    }

    /// The next pushed sum of this device, for its merge kernel.
    fn push(&self) -> Result<PushSlot, ModelError> {
        self.links.push(self.index)
    }

    /// Where this device writes its next parcel of `slot`.
    fn outbox(&self, slot: u32) -> Result<DevicePtr, ModelError> {
        self.links.outbox(self.index, slot)
    }

    /// Sends `bytes` bytes of this device's parcel of `slot` to the other
    /// devices; the stream does not wait for it.
    fn post(&self, slot: u32, bytes: u64) -> Result<(), ModelError> {
        self.links.post(self.index, slot, bytes)
    }

    /// Makes the stream wait for the other devices' parcels of `slot` and
    /// returns where they are, in device order, until [`Exchange::consumed`].
    /// They are [`Links::slot_bytes`] apart.
    fn arrive(&self, slot: u32) -> Result<DevicePtr, ModelError> {
        self.links.arrive(self.index, slot)
    }

    /// Ends the use of the parcels of `slot` that arrived.
    fn consumed(&self, slot: u32) -> Result<(), ModelError> {
        self.links.consumed(self.index, slot)
    }

    /// Hands `n` f32 values at `src` to the next device.
    fn send(&self, src: DevicePtr, n: u32) -> Result<(), ModelError> {
        self.links.send(self.index, self.stream, src, n)
    }

    /// Where the values the previous device handed over are, until
    /// [`Exchange::release`].
    fn receive(&self) -> Result<DevicePtr, ModelError> {
        self.links.receive(self.index - 1, self.stream)
    }

    /// Ends the use of the received values.
    fn release(&self) -> Result<(), ModelError> {
        self.links.release(self.index - 1, self.stream)
    }
}

/// What a part is built from.
#[derive(Debug)]
pub struct PartSetup<'a, B: Gpu = Cuda> {
    /// Which part of the placement this is.
    pub index: usize,
    pub device: &'a B::Device,
    pub kernels: &'a B::Kernels,
    /// The device's memory accounts.
    pub ledger: &'a mut Ledger,
    /// Sequences at once: the slots of recurrent state.
    pub max_slots: u32,
    /// Pages of the pool: the K/V entries of every attention block.
    pub pages: u32,
    /// Entries per sequence in the page tables.
    pub table_stride: u32,
    /// The places for checkpoints of recurrent state, locked in `ram` when
    /// they are first used.
    pub checkpoints: u32,
    pub ram: &'a PinnedRam,
    /// The token embedding table on the host, which the parts of a model
    /// share (`blocks/rows.rs`); `None` and a part that needs it reads one.
    pub table: Option<Arc<HostTable>>,
}

/// One step, as a part needs it.
pub struct StepEnv<'a, B: Gpu = Cuda> {
    pub stream: &'a B::Stream,
    /// The step record on the device, in the layout of the layer kernels.
    pub step: DevicePtr,
    pub dims: StepDims,
    /// The token of each row of the step, as the host knows it: the device
    /// that embeds gets the rows of these tokens from the host. A row whose
    /// token the model's own draft chain picks on the device holds any token
    /// here (the record's placeholder); the chain's pick is what the gather
    /// reads.
    pub tokens: &'a [u32],
    /// The segments of the record.
    pub segments: &'a [Segment],
    /// The page tables on the device (`table_stride` entries per slot) and the
    /// memory of the pages.
    pub tables: DevicePtr,
    pub pages: DevicePtr,
    pub exchange: Option<&'a Exchange<'a, B>>,
    /// The rows of the step that are a replay (rows of the whole step): they
    /// read the cells their sequence has cached already and append none.
    pub replay: &'a [Range<u32>],
}

impl<B: Gpu> std::fmt::Debug for StepEnv<'_, B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StepEnv").field("dims", &self.dims).finish_non_exhaustive()
    }
}

/// The line of the devices' caches buffers of activations start on (CUDA's
/// `Kernels::ACTIVATION_LINE`, which holds on the other backends' devices too).
const ACTIVATION_LINE: u64 = ares_cuda::Kernels::ACTIVATION_LINE;

/// Hands out the buffers of a scratch, one behind the other, each from the
/// start of a line of the devices' caches ([`ACTIVATION_LINE`]).
///
/// The f16 activations have to start there: a step of the tile kernels reads
/// one line of each of their rows from a start on a line and two from a start
/// between two, which made a prompt on the second device of a tensor split
/// 1 % slower when 64 bytes came to lie in front of its buffers. So where a
/// buffer starts does not depend on the sizes of the ones in front of it.
#[derive(Debug, Default)]
struct Carve {
    len: u64,
}

impl Carve {
    /// The offset of the next buffer, of `bytes` bytes (at least 16).
    fn take(&mut self, bytes: u64) -> u64 {
        let at = self.len;
        self.len = (at + bytes.max(16)).next_multiple_of(ACTIVATION_LINE);
        at
    }
}

/// Offsets of the step scratch.
#[derive(Clone, Copy, Debug, Default)]
struct Scratch {
    /// The rows of the embedding table that the host staged for the step.
    stage: u64,
    x: u64,
    xn: u64,
    p: u64,
    w1: u64,
    w2: u64,
    /// The gate and the up projection of the feed-forward part, which lie
    /// where the mixers' `w1` to `o` do: the two never are in use at once.
    gate: u64,
    up: u64,
    alpha: u64,
    beta: u64,
    q: u64,
    kv: u64,
    o: u64,
    k: u64,
    v: u64,
    rope: u64,
    act_q: u64,
    act_h: u64,
    picked: u64,
    logits: u64,
    logit_parts: u64,
    attn_state: u64,
    attn_state_bytes: u64,
    status: u64,
    len: u64,
}

/// What the blocks of a part ask of the step's buffers and of the pools, read
/// off its weights: the widest row of each kind of buffer, where each block
/// keeps its recurrent state or its K and V, and the bytes of the pools and of
/// the attention's partial states.
struct Survey {
    /// The widest convolution, value and key rows and the most value heads of
    /// a recurrent block, the widest query and K/V rows of an attention block,
    /// and the widest feed-forward row.
    cd: u64,
    vd: u64,
    kd: u64,
    nv: u64,
    hq: u64,
    hkv: u64,
    f: u64,
    recurrent_at: Vec<Option<RecurrentAt>>,
    attention_at: Vec<Option<AttentionAt>>,
    slot: SlotLayout,
    rec_layout: recurrent::Layout,
    pool: u64,
    state_slots: u64,
}

impl Survey {
    /// The survey of the blocks of `w`, with pools of `pages` pages and
    /// `exact_slots` exact entries for `max_slots` sequences.
    fn of<B: Gpu>(
        c: &Config,
        w: &DeviceWeights<B>,
        opts: &Options,
        pages: u32,
        exact_slots: u32,
        max_slots: u32,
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
            rec_layout: recurrent::Layout::new(opts.state, opts.window_rows),
            pool: 0,
            state_slots: 0,
        };
        let mut exact_at = 0u64;
        for block in &w.blocks {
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
                    a_at = Some(AttentionAt { geo, pool: v.pool, exact: exact_at });
                    v.pool += u64::from(pages) * geo.converted_entry_bytes();
                    exact_at += u64::from(exact_slots) * geo.exact_entry_bytes();
                    let partial = partial_state_bytes(plan_config, &geo, opts, max_slots);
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
    fn lay_out<B: Gpu>(
        c: &Config,
        opts: &Options,
        survey: &Survey,
        w: &DeviceWeights<B>,
        stage: Option<u64>,
        mtp: Option<&mtp::MtpSizes>,
    ) -> Self {
        let Survey { cd, vd, kd, nv, hq, hkv, f, state_slots, .. } = *survey;
        let (d, rows) = (c.n_embd as u64, u64::from(opts.max_rows));
        let mut s = Scratch::default();
        let mut carve = Carve::default();
        let mut take = |bytes: u64| carve.take(bytes);
        let rope_pairs = (c.attention.rope.dim / 2) as u64;
        // The rows of the embedding table the host staged (`blocks/rows.rs`).
        // A part that stages none has no such buffer: nothing in front of the
        // others.
        s.stage = stage.map_or(0, &mut take);
        s.x = take(rows * d * 4);
        s.xn = take(rows * d * 4);
        s.p = take(rows * d * 4);
        // The buffers of a mixer (the projections, the queries and keys, the
        // output) and the two of the feed-forward part (gate and up) are in use
        // in turn, so they share one region: the larger of the two sets. A head
        // in parts also computes in it, after the last block.
        let logit_rows = u64::from(opts.logit_rows);
        let head_rows = w.head.as_ref().map_or(0, |h| u64::from(h.n_out));
        let in_parts = w.head.as_ref().is_some_and(|h| h.parts.len() > 1);
        let widths = [cd.max(2 * hq), vd.max(hkv), kd.max(hq), (kd + vd).max(hq), vd.max(hq)];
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
        s.act_q = take(
            B::Kernels::quantized_activation_bytes(
                widest as u32,
                opts.max_rows.next_multiple_of(MAX_BATCH),
            )
            .max(B::Kernels::quantized_activation_bytes(
                d as u32,
                opts.logit_rows.next_multiple_of(MAX_BATCH),
            ))
            .max(mtp.map_or(0, |sizes| sizes.act_q))
                + 256,
        );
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
        s.len = carve.len;
        s
    }
}

/// The bytes of the records of the groups of a step: per group a header, its
/// segments, and a token and four positions per row.
fn group_bytes(placement: &Placement, opts: &Options, max_slots: u32) -> u64 {
    if placement.split != Split::Single && opts.pipeline_rows > 0 {
        let groups = u64::from(opts.max_rows.div_ceil(opts.pipeline_rows));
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
fn plan_bytes<C: ares_gpu::PlanConfig>(
    attention_at: &[Option<AttentionAt>],
    placement: &Placement,
    opts: &Options,
    config: C,
    slots: u32,
) -> u64 {
    let mut geos: Vec<CacheGeometry> = attention_at.iter().flatten().map(|a| a.geo).collect();
    geos.sort_unstable_by_key(|geo| geo.kv_heads);
    geos.dedup_by_key(|geo| geo.kv_heads);
    let groups = match (placement.split, opts.pipeline_rows) {
        (Split::Single, _) | (_, 0) => 1,
        (_, per) => u64::from(opts.max_rows.div_ceil(per)),
    };
    let alone = opts.window_rows.max(slots);
    let mean = opts.kv.0.has_mean() || opts.kv.1.has_mean();
    let plan = |geo: &CacheGeometry| {
        config
            .plan_bytes_bound(geo.kv_heads, geo.q_per_kv, opts.max_rows, alone, slots, mean)
            .next_multiple_of(PLAN_LINE)
    };
    (groups * geos.iter().map(plan).sum::<u64>()).max(PLAN_LINE)
}

/// Where each plan of a step starts in the room for plans ([`plan_bytes`]).
const PLAN_LINE: u64 = 64;

/// Writes `plan` into `room` (page-locked memory that one copy of the step
/// sends to the device) after the `used` bytes the step's plans took before,
/// and returns where it starts, a multiple of [`PLAN_LINE`]; `used` then covers
/// it. `None` when the plan does not fit: the room holds every plan a step of
/// the part can make, and a step neither allocates nor waits for the device
/// for one that is larger (`Plan::upload` would do both).
fn stage_plan<B: Gpu>(room: &mut [u8], used: &mut usize, plan: &B::Plan) -> Option<u64> {
    let at = used.next_multiple_of(PLAN_LINE as usize);
    let bytes = plan.bytes() as usize;
    plan.write(room.get_mut(at..at.checked_add(bytes)?)?);
    *used = at + bytes;
    Some(at as u64)
}

/// Where a recurrent block keeps its state and what a draft window keeps: a
/// layer of the recurrent block.
type RecurrentAt = recurrent::Layer;

/// Where an attention block has its pool, and its geometry: a layer of its
/// K/V group.
type AttentionAt = kv::Layer;

/// The prepared forms of an input that the products of a group of matrices
/// read.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Forms {
    /// Quantized, all rows in one layout at `act_q`.
    int8: bool,
    /// Quantized launch by launch, for the decode kernels in several
    /// launches ([`Part::in_batches`]).
    batched: bool,
    /// f16, at `act_h`.
    f16: bool,
}

/// What a merge has prepared of an input already.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Prepared {
    /// All rows quantized in one layout at `act_q`, with their f32 copy.
    int8: bool,
    /// All rows as f16 at `act_h`.
    f16: bool,
}

/// What the merge of a tensor split left of the norm of the rows being
/// enqueued, for the half block that reads it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum Normed {
    /// Nothing: the half block normalises the residual stream itself.
    #[default]
    No,
    /// The normalised rows.
    Rows,
    /// The normalised rows as the activations the half's products read.
    Prepared(Prepared),
}

/// A group of consecutive rows of a step that a layer split hands over on
/// its own, or whose partial results a tensor split sums on their own: a
/// smaller step, whose record is at `record` of the group records.
#[derive(Clone, Debug)]
struct Group {
    first_row: u32,
    dims: StepDims,
    segments: Vec<Segment>,
    record: u64,
}

/// One device's part of the model.
pub struct Part<B: Gpu = Cuda> {
    index: usize,
    n_devices: usize,
    split: Split,
    opts: Options,
    device: B::Device,
    kernels: B::Kernels,
    layers: B::LayerKernels,
    attention: Option<B::AttentionKernels>,
    w: DeviceWeights<B>,
    /// The embedding table in host memory, when this part embeds and the
    /// host stages rows (`blocks/rows.rs`).
    embed: Option<Stage>,
    /// Rows of the next step that another source computed (`blocks/rows.rs`).
    spliced: Vec<rows::Splice>,
    /// The rotary positions of the next step's rows when they are not their
    /// cells (a sequence with images): what the records of its groups carry.
    /// Empty for a step whose rows are at their cells.
    rotary: Vec<[i32; 4]>,
    // Model sizes.
    d: u32,
    eps: f32,
    rope: RopeParams,
    attn_head_dim: u32,
    scratch: B::DeviceBuffer,
    s: Scratch,
    /// Per block of `w.blocks`.
    recurrent_at: Vec<Option<RecurrentAt>>,
    attention_at: Vec<Option<AttentionAt>>,
    /// The slot arena: the recurrent state of every sequence slot.
    state: Arena<B>,
    /// What a checkpoint of a sequence keeps, and the places for checkpoints
    /// on the host (`resume.rs`).
    checkpoint: Checkpoint,
    places: Places<B>,
    /// Pages of the pool.
    n_pages: u32,
    /// The recurrent blocks: their state's format and a draft window's kept
    /// inputs.
    rec: Recurrent<B>,
    /// The step whose deferred segments wait for their commit.
    has_deferred: bool,
    /// The outcome of the last step's draft windows, as (slot, rows that
    /// count), until the MTP block has followed that step.
    outcomes: Vec<(u32, u32)>,
    /// Whether every row of the step being enqueued is generated: a single
    /// row or a row of a draft window, none of a prompt.
    generating: bool,
    table_stride: u32,
    max_slots: u32,
    /// The page tables as the conductor wrote them: the entries of the pool's
    /// pages.
    page_tab: Vec<u32>,
    /// The K/V group of the model's attention blocks: their exact pool and
    /// table, and the rules of their rows.
    kv: kv::Group<B>,
    plan_config: B::PlanConfig,
    /// The attention plans of the step, by group and number of KV heads.
    plans: Vec<(usize, u32, B::PlanBuffers)>,
    /// Where the plans of a step are written on the host and where one copy
    /// on the step's stream puts them on the device.
    plan_host: B::PinnedBuffer,
    plan_device: B::DeviceBuffer,
    /// The groups of the step, when it is cut into groups; their records on
    /// the host and on the device.
    groups: Vec<Group>,
    group_host: B::PinnedBuffer,
    group_records: B::DeviceBuffer,
    /// The group being enqueued and its first row: buffers of the step's
    /// rows are addressed from there.
    group: usize,
    row_base: u32,
    status_host: B::PinnedBuffer,
    status_pending: bool,
    marks: Option<Marks<B>>,
    /// The most rows of a sum that is pushed (tensor split).
    push_rows: u32,
    /// Per slot of the exchange: where this device's parcel is.
    parcels: Vec<DevicePtr>,
    /// What the last merge left for the half block that follows it.
    normed: Normed,
    /// Whether the last [`Part::prepare`] or fused kernel prepared for the
    /// decode kernels in several launches ([`Part::in_batches`]).
    batched: std::cell::Cell<bool>,
    page_bytes: u64,
    /// The model's MTP block, on the device that holds it.
    mtp: Option<mtp::Mtp<B>>,
    /// A DFlash drafter from a file of its own, on the device of the draft
    /// plan.
    dflash: Option<crate::dflash::Drafter<B>>,
    /// The blocks of steps of few rows, recorded as CUDA graphs in pieces (by the piece's
    /// first block), and whether steps use them.
    graphs: StepGraphs<usize>,
    use_graphs: bool,
}

impl<B: Gpu> std::fmt::Debug for Part<B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Part")
            .field("index", &self.index)
            .field("blocks", &self.w.blocks.len())
            .field("weights", &self.w.bytes())
            .finish_non_exhaustive()
    }
}

/// The bytes one page (128 cells) takes on a device under `placement`, for K
/// and V in the formats of `opts`: the converted entries of the attention
/// blocks the device holds.
pub fn page_bytes(c: &Config, placement: &Placement, index: usize, opts: &Options) -> u64 {
    placement.devices[index]
        .blocks
        .iter()
        .enumerate()
        .filter_map(|(layer, slice)| {
            let slice = slice.as_ref()?;
            (c.is_attention(layer) && !slice.heads.is_empty())
                .then(|| geometry(c, opts.kv, slice.heads.len() as u32).converted_entry_bytes())
        })
        .sum::<u64>()
        // The MTP block's keys and values, on the device that holds it.
        + placement.mtp().filter(|d| d.device == index).map_or(0, |_| {
            geometry(c, MTP_KV, c.attention.n_head_kv as u32).converted_entry_bytes()
        })
}

/// The bytes of exact K/V entries a device holds for `slots` sequences, when
/// the formats of `opts` have a tile mean: the exact pool of its attention
/// blocks and of its MTP block.
pub fn exact_bytes(
    c: &Config,
    placement: &Placement,
    index: usize,
    opts: &Options,
    slots: u32,
) -> u64 {
    let sizing = kv::Sizing { slots, rows: opts.max_rows, tails: slots * TAILS_PER_SLOT };
    let main: Vec<CacheGeometry> = placement.devices[index]
        .blocks
        .iter()
        .enumerate()
        .filter_map(|(layer, slice)| {
            let slice = slice.as_ref()?;
            (c.is_attention(layer) && !slice.heads.is_empty())
                .then(|| geometry(c, opts.kv, slice.heads.len() as u32))
        })
        .collect();
    let draft: Vec<CacheGeometry> = placement
        .mtp()
        .filter(|d| d.device == index)
        .map(|_| geometry(c, MTP_KV, c.attention.n_head_kv as u32))
        .into_iter()
        .collect();
    kv::exact_pool_bytes(&main, kv::slots_for(opts.kv.0, opts.kv.1, sizing))
        + kv::exact_pool_bytes(&draft, kv::slots_for(MTP_KV.0, MTP_KV.1, sizing))
}

/// The bytes of partial states the attention plans of an attention block with geometry
/// `geo` can take on a device with `opts` and `slots` sequences
/// ([`ares_gpu::PlanConfig::state_slots_bound`]): a step of up to `max_rows` rows, of which the
/// generated rows (one per sequence) or the rows of draft windows (`window_rows`) are
/// planned alone. A state is, per query head, the weighted V and the log of the sum.
pub fn partial_state_bytes<C: ares_gpu::PlanConfig>(
    config: C,
    geo: &CacheGeometry,
    opts: &Options,
    slots: u32,
) -> u64 {
    let alone = opts.window_rows.max(slots);
    let mean = opts.kv.0.has_mean() || opts.kv.1.has_mean();
    let state_slots =
        config.state_slots_bound(geo.kv_heads, geo.q_per_kv, opts.max_rows, alone, slots, mean);
    state_slots * u64::from(geo.kv_heads * geo.q_per_kv) * (u64::from(geo.head_dim) + 1) * 4
}

/// The most bytes of partial states any attention block of device `index` of
/// `placement` can take ([`partial_state_bytes`]), for a CUDA device of
/// `multiprocessors` multiprocessors (the estimate before a model is opened; a
/// part sizes its own by its device's plan).
pub fn attention_state_bytes(
    c: &Config,
    placement: &Placement,
    index: usize,
    opts: &Options,
    slots: u32,
    multiprocessors: u32,
) -> u64 {
    let config = ares_cuda::PlanConfig::for_multiprocessors(multiprocessors);
    placement.devices[index]
        .blocks
        .iter()
        .enumerate()
        .filter_map(|(layer, slice)| {
            let slice = slice.as_ref()?;
            (c.is_attention(layer) && !slice.heads.is_empty()).then(|| {
                partial_state_bytes(
                    config,
                    &geometry(c, opts.kv, slice.heads.len() as u32),
                    opts,
                    slots,
                )
            })
        })
        .max()
        .unwrap_or(0)
}

fn geometry(c: &Config, kv: (CacheFormat, CacheFormat), kv_heads: u32) -> CacheGeometry {
    let a = &c.attention;
    CacheGeometry {
        k: kv.0,
        v: kv.1,
        head_dim: a.head_dim as u32,
        kv_heads,
        kv_total: kv_heads,
        first_kv_head: 0,
        q_per_kv: (a.n_head / a.n_head_kv) as u32,
    }
}

impl<B: Gpu> Part<B> {
    /// Builds part `setup.index` of `placement`: uploads its weights and
    /// reserves and allocates its state and scratch.
    pub fn open(
        c: &Config,
        weights: &Weights<'_>,
        placement: &Placement,
        opts: &Options,
        setup: PartSetup<'_, B>,
    ) -> Result<Self, ModelError> {
        Self::open_balanced(c, weights, placement, opts, setup, None)
    }

    /// [`Part::open`] for the parts of a tensor split that are opened at the
    /// same time, one per device: through `balance` they tell each other
    /// what the weight products cost them, and each chooses the layouts of
    /// its matrices knowing where a step waits for it ([`Layouts`]). Every
    /// part of the placement must be opened with the same `balance`, or the
    /// ones that are wait for the others in vain before they decide alone.
    pub fn open_balanced(
        c: &Config,
        weights: &Weights<'_>,
        placement: &Placement,
        opts: &Options,
        setup: PartSetup<'_, B>,
        balance: Option<&Balance>,
    ) -> Result<Self, ModelError> {
        let PartSetup {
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
        let plan = placement
            .devices
            .get(index)
            .ok_or_else(|| invalid(format!("the placement has no device {index}")))?;
        if opts.max_rows == 0 || opts.logit_rows == 0 || max_slots == 0 {
            return Err(invalid("a part needs at least one row, one logit row and one slot"));
        }
        // The rows the matrices will be multiplied with, for the choice of
        // their layouts: a decode step is one row, and so is the probe of a
        // model that verifies windows of drafts. The layout decides the
        // arithmetic of a product (the device layout's is the same for a row
        // in any window, the file's integer kernels' is not that of its tile
        // kernels), so a choice that depended on the window would let drafts
        // change the text; prompts are read in groups under a split
        // (`Part::plan_groups`) and in whole steps otherwise.
        let decode_rows = 1;
        let prompt_rows = match (placement.split, opts.pipeline_rows) {
            (Split::Single, _) | (_, 0) => opts.max_rows,
            (Split::Layer, per) if opts.max_rows < 2 * per => opts.max_rows,
            (_, per) => per.min(opts.max_rows),
        };
        let layers = B::LayerKernels::load(kernels)?;
        let w = DeviceWeights::load(
            device,
            kernels,
            &layers,
            ledger,
            c,
            weights,
            plan,
            placement.draft.as_ref(),
            index,
            LoadOptions {
                layouts: opts.layouts,
                precision: opts.precision,
                decode_rows,
                prompt_rows,
                merged: placement.split == Split::Tensor && placement.n_devices() > 1,
            },
            balance,
        )?;

        let (d, rows) = (c.n_embd as u64, u64::from(opts.max_rows));
        let sizing =
            kv::Sizing { slots: max_slots, rows: opts.max_rows, tails: max_slots * TAILS_PER_SLOT };
        let exact_slots = kv::slots_for(opts.kv.0, opts.kv.1, sizing);
        // How the planner cuts a step on this device (for its multiprocessors on CUDA, for
        // what it was measured to run at once on Vulkan).
        let attention_kernels = B::AttentionKernels::load(device)?;
        let plan_config = attention_kernels.plan_config();
        let mut survey = Survey::of(c, &w, opts, pages, exact_slots, max_slots, plan_config);
        // The K/V group of the attention blocks, with the exact pool when their
        // formats have a tile mean.
        let kv = kv::Group::new(
            device,
            ledger,
            "qwen35 attention blocks",
            survey.attention_at.iter().flatten().copied().collect(),
            opts.kv,
            exact_slots,
            pages,
            max_slots,
            table_stride,
            false,
        )?;
        // The MTP block: its pool after the blocks', and room in the step's
        // buffers for the rows it computes there (`mtp.rs`).
        let mtp_sizes =
            mtp::sizes(c, &w, max_slots, pages, plan_config.target_blocks(), survey.pool);
        let without_mtp = (survey.hq, survey.hkv, survey.state_slots);
        if let Some(sizes) = &mtp_sizes {
            survey.pool += sizes.pool;
            survey.hq = survey.hq.max(sizes.kv_values);
            survey.hkv = survey.hkv.max(sizes.kv_values);
            survey.state_slots = survey.state_slots.max(sizes.attn_state);
        }
        let page_bytes = survey.pool / u64::from(pages.max(1));

        // The rows of the embedding table the host staged (`blocks/rows.rs`).
        // A part that stages none has no such buffer: nothing in front of the
        // others.
        // The table on the host is the model's, or read here when a part
        // needs it alone: to stage the step's rows when it embeds, or the
        // rows of the tokens the MTP block reads that it does not keep.
        let needs_table = w.embedding.is_some_and(|e| e.stages());
        let table = match (table, needs_table, &w.embedding) {
            (Some(table), true, _) => Some(table),
            (None, true, Some(e)) => {
                let m = &weights.token_embd;
                let host = device.host();
                Some(Arc::new(HostTable::pinned(&host, e.table, |bytes| read_matrix(m, bytes))?))
            }
            _ => None,
        };
        let embed = match (&w.embedding, &table) {
            (Some(e), Some(table)) if e.embeds => {
                Some(Stage::new(&device.host(), table.clone(), opts.max_rows)?)
            }
            _ => None,
        };
        let stage_bytes = embed.as_ref().map(|host| rows * host.row_bytes() as u64);
        let s = Scratch::lay_out::<B>(c, opts, &survey, &w, stage_bytes, mtp_sizes.as_ref());

        ledger.reserve("qwen35 step scratch", s.len)?;
        let scratch = B::DeviceBuffer::new(device, s.len)?;
        let state =
            Arena::new(device, ledger, "qwen35 recurrent state", survey.slot.bytes(), max_slots)?;
        let rec = Recurrent::new(device, ledger, "qwen35", &survey.rec_layout)?;
        scratch.write(s.status, &[0u8; 16])?;

        let group_bytes = group_bytes(placement, opts, max_slots);
        ledger.reserve("qwen35 group records", group_bytes)?;
        let plan_bytes = plan_bytes(&survey.attention_at, placement, opts, plan_config, max_slots);
        ledger.reserve("qwen35 attention plans", plan_bytes)?;
        let has_attention = survey.attention_at.iter().any(Option::is_some) || mtp_sizes.is_some();
        let attention = has_attention.then_some(attention_kernels);
        let marks = opts.profile.as_ref().map(|profile| Marks {
            profile: profile.clone(),
            events: Vec::new(),
            merges: Vec::new(),
            phases: Vec::new(),
        });
        // What the step's buffers grew by for the MTP block, at most: K and
        // V of all its heads, queries as wide, partial states.
        let mtp_growth =
            rows * 4 * (2 * (survey.hkv - without_mtp.1) + 5 * (survey.hq - without_mtp.0))
                + (survey.state_slots - without_mtp.2);
        let mtp = mtp::Mtp::open(
            c,
            device,
            ledger,
            &w,
            opts,
            mtp::Setup { max_slots, pages, table_stride, main_exact: exact_slots > 0 },
            mtp_sizes,
            mtp_growth,
            table,
        )?;
        let dflash = dflash::open(c, weights, placement, opts, index, device, ledger, max_slots)?;
        // A checkpoint is the slot's recurrent state and, where the draft
        // block is, one row of its carry.
        let mut checkpoint = Checkpoint { extents: vec![state.extent()], host: 0 };
        if let Some(m) = &mtp {
            let base = m.driver.carry().ptr();
            checkpoint.extents.push(Extent { base, stride: d * 4, bytes: d * 4 });
        }
        let places =
            Places::new(device, ram, checkpoint.bytes(), checkpoints, opts.profile.is_some())?;
        let rope = &c.attention.rope;
        Ok(Self {
            index,
            n_devices: placement.n_devices(),
            split: placement.split,
            opts: opts.clone(),
            device: device.clone(),
            kernels: kernels.clone(),
            layers,
            attention,
            w,
            embed,
            spliced: Vec::new(),
            rotary: Vec::new(),
            d: d as u32,
            eps: c.rms_eps,
            rope: RopeParams {
                dim: rope.dim as u32,
                freq_base: rope.freq_base,
                sections: rope.sections.map(|s| s as u32),
            },
            attn_head_dim: c.attention.head_dim as u32,
            scratch,
            s,
            recurrent_at: survey.recurrent_at,
            attention_at: survey.attention_at,
            state,
            checkpoint,
            places,
            n_pages: pages,
            rec,
            has_deferred: false,
            outcomes: Vec::new(),
            generating: false,
            table_stride,
            max_slots,
            page_tab: vec![0; max_slots as usize * table_stride as usize],
            kv,
            plan_config,
            plans: Vec::new(),
            plan_host: B::PinnedBuffer::new(device, plan_bytes as usize)?,
            plan_device: B::DeviceBuffer::new(device, plan_bytes)?,
            groups: Vec::new(),
            group_host: B::PinnedBuffer::new(device, group_bytes as usize)?,
            group_records: B::DeviceBuffer::new(device, group_bytes)?,
            group: 0,
            row_base: 0,
            status_host: B::PinnedBuffer::new(device, 16)?,
            status_pending: false,
            marks,
            push_rows: (PUSH_MAX_VALUES / d as u32).clamp(1, opts.max_rows).min(PUSH_MAX_ROWS),
            parcels: Vec::new(),
            normed: Normed::No,
            batched: std::cell::Cell::new(false),
            page_bytes,
            mtp,
            dflash,
            graphs: StepGraphs::default(),
            use_graphs: opts.graphs,
        })
    }

    // --- facts -------------------------------------------------------------

    /// Bytes of weights on the device.
    pub fn weight_bytes(&self) -> u64 {
        self.w.bytes()
    }

    /// How long the upload of the weights took.
    pub fn upload_time(&self) -> std::time::Duration {
        self.w.upload
    }

    /// Which matrices got which layout on this device, and what the choice
    /// took.
    pub fn layouts(&self) -> &LayoutReport {
        &self.w.layouts
    }

    /// Bytes of recurrent state per sequence on this device.
    pub fn state_bytes_per_slot(&self) -> u64 {
        self.state.slot_bytes()
    }

    /// Bytes of scratch for a step of the most rows.
    pub fn scratch_bytes(&self) -> u64 {
        self.s.len
    }

    /// Bytes a draft window's kept inputs take.
    pub fn kept_bytes(&self) -> u64 {
        self.rec.kept_bytes()
    }

    /// Bytes of K and V per page (128 cells) on this device.
    pub fn page_bytes(&self) -> u64 {
        self.page_bytes
    }

    /// Bytes of exact K/V entries of the attention blocks (and their page
    /// table), when their formats have a tile mean.
    pub fn exact_bytes(&self) -> u64 {
        self.kv.bytes()
    }

    /// The exact slots of the attention blocks and of the MTP block: how many
    /// there are and how many hold a page now.
    pub fn exact_slots(&self) -> [(u32, u32); 2] {
        [self.kv.slots(), self.mtp.as_ref().map_or((0, 0), |m| m.layer.kv.slots())]
    }

    /// Logits per row this part produces: its slice of the vocabulary.
    pub fn logits_per_row(&self) -> u32 {
        self.w.head.as_ref().map_or(0, |h| h.n_out)
    }

    /// The number of blocks (slices of blocks) on this device.
    pub fn n_blocks(&self) -> usize {
        self.w.blocks.len()
    }

    /// The model's block index of block `i` of this part.
    pub fn layer_of(&self, i: usize) -> usize {
        self.w.blocks[i].layer
    }

    fn at(&self, offset: u64) -> DevicePtr {
        self.scratch.ptr().offset(offset)
    }

    /// Where the rows of the group being enqueued start in a buffer of the
    /// step's rows with `width` f32 values per row.
    fn rows(&self, offset: u64, width: u32) -> DevicePtr {
        self.at(offset + u64::from(self.row_base) * u64::from(width) * 4)
    }

    /// The scratch buffer, for reading results in tests.
    pub fn scratch(&self) -> &B::DeviceBuffer {
        &self.scratch
    }

    /// Offset of the residual stream in [`Part::scratch`].
    pub fn x_offset(&self) -> u64 {
        self.s.x
    }

    /// Offset of the logits in [`Part::scratch`].
    pub fn logits_offset(&self) -> u64 {
        self.s.logits
    }

    // --- page tables ---------------------------------------------------------

    /// Tells the part that entries `first..` of the table of `slot` are now
    /// `entries` (as the device copy will be when the step runs).
    pub fn update_table(
        &mut self,
        slot: u32,
        first: u32,
        entries: impl ExactSizeIterator<Item = u32>,
    ) -> Result<(), ModelError> {
        if slot >= self.max_slots || first as usize + entries.len() > self.table_stride as usize {
            return Err(invalid(format!(
                "table update of slot {slot} at {first} is outside {} slots of {} entries",
                self.max_slots, self.table_stride
            )));
        }
        let at = slot as usize * self.table_stride as usize + first as usize;
        let count = entries.len();
        for (dst, entry) in self.page_tab[at..].iter_mut().zip(entries) {
            *dst = entry;
        }
        self.kv.written(at, &self.page_tab[at..at + count]);
        Ok(())
    }

    // --- profile ---------------------------------------------------------------

    fn mark(&mut self, stream: &B::Stream, phase: Phase) -> Result<(), ModelError> {
        let Some(marks) = &mut self.marks else { return Ok(()) };
        let i = marks.phases.len();
        if marks.events.len() <= i {
            marks.events.push(B::Event::timed(&self.device)?);
        }
        marks.events[i].record(stream)?;
        marks.phases.push(phase);
        Ok(())
    }

    /// Notes that the last mark ended a merge of a tensor split.
    fn mark_merge(&mut self) {
        if let Some(marks) = &mut self.marks {
            marks.merges.push(marks.phases.len().saturating_sub(1));
        }
    }

    /// Adds the marks of the last step to the profile. The step must have
    /// run: the next step's enqueue calls this, and a caller that reads the
    /// profile after the last step does.
    pub fn flush_profile(&mut self) -> Result<(), ModelError> {
        self.mtp_flush()?;
        let Some(marks) = &mut self.marks else { return Ok(()) };
        if marks.phases.len() > 1 {
            let mut ms = [0.0f64; 6];
            let mut merges = Vec::with_capacity(marks.merges.len());
            let (mut own, mut exchange, mut next) = (0.0f64, 0.0f64, 0);
            for i in 1..marks.phases.len() {
                let elapsed = f64::from(marks.events[i].elapsed_ms_since(&marks.events[i - 1])?);
                ms[marks.phases[i] as usize] += elapsed;
                match marks.phases[i] {
                    Phase::Exchange | Phase::Wait => exchange += elapsed,
                    _ => own += elapsed,
                }
                if marks.merges.get(next) == Some(&i) {
                    merges.push([own, exchange]);
                    (own, exchange, next) = (0.0, 0.0, next + 1);
                }
            }
            marks.profile.add(self.index, &ms, &merges);
        }
        marks.phases.clear();
        marks.merges.clear();
        Ok(())
    }

    // --- products ----------------------------------------------------------------

    /// Which kernel family multiplies the matrix `m` in the file's layout
    /// with `n` rows: `None` for the decode kernels. A float matrix takes
    /// only what the size of its weights leaves of the tile kernels
    /// (`WeightRange`, found when the model was loaded).
    fn path(&self, m: &Mat, n: u32) -> Result<Option<PrefillPath>, ModelError> {
        Ok(m.range.path(file_path::<B>(&self.kernels, self.opts.precision, m.ty, n)?))
    }

    /// Whether the products of `mats` with `n` rows are taken, for those in
    /// the file's layout, by the decode kernels in several launches of up to
    /// [`MAX_BATCH`] rows each: a window of a few more rows than one launch
    /// takes, where every such matrix's decode kernel still beats its
    /// tensor-core kernel. Where that is, is not decided here:
    /// `Kernels::decode_kernel_rows` says it per weight type. (The tile
    /// kernels of the file's layout decode a whole matrix whatever the rows.
    /// On Qwen3.8-27B over an RTX 4070 and an RTX 3060 that is a step of about
    /// 80 ms from 9 to 24 rows, while the decode kernels take 36 ms for 8. A
    /// matrix in its device layout has no such gap.) The decision is the
    /// group's: the matrices that read the same input are all multiplied in
    /// launches or none. A float matrix with a weight beyond the range of
    /// f16 (`WeightRange::Beyond`) has no other kernel, so its group takes
    /// the launches for any number of rows above one launch's.
    ///
    /// A step whose rows are all generated (single rows and draft windows,
    /// `Part::generating`) takes the launches too, whatever the types, with
    /// the fast kernels: a row of a window must be multiplied by the kernel
    /// that multiplies it alone, and that is the decode kernel.
    fn in_batches(&self, mats: &[&Mat], n: u32) -> bool {
        let file = || mats.iter().filter(|m| m.layout == WeightLayout::File);
        let fast = matches!(self.opts.precision, Precision::Fast);
        file().next().is_some()
            && (decode_in_batches::<B>(self.opts.precision, file().map(|m| m.ty), n)
                || (n > MAX_BATCH && fast && self.generating)
                || (n > MAX_BATCH && file().any(|m| m.range == WeightRange::Beyond)))
    }

    /// The forms of an input of `n` rows that the products with `mats` read.
    fn forms(&self, mats: &[&Mat], n: u32) -> Result<Forms, ModelError> {
        let batched = self.in_batches(mats, n);
        let mut forms = Forms { batched, ..Forms::default() };
        for m in mats {
            match m.layout {
                WeightLayout::Device => forms.f16 = true,
                WeightLayout::File if batched => {}
                WeightLayout::File => match self.path(m, n)? {
                    None | Some(PrefillPath::Int8) => forms.int8 = true,
                    Some(PrefillPath::F16 | PrefillPath::F16Flush) => forms.f16 = true,
                },
            }
        }
        Ok(forms)
    }

    /// The rows of each launch that writes or reads the quantized activations
    /// of `n` rows of `n_in` values, and where that launch's activations are:
    /// all rows at `act_q`, or, for a group of matrices that [`Part::in_batches`]
    /// decided on (`batched`, the group's decision, not any one matrix's), the
    /// first row, rows and place of every launch.
    fn act_ranges(
        &self,
        batched: bool,
        n_in: u32,
        n: u32,
    ) -> impl Iterator<Item = (u32, u32, DevicePtr)> + use<B> {
        let act_q = self.at(self.s.act_q);
        let per = if batched { MAX_BATCH } else { n.max(1) };
        let stride = B::Kernels::quantized_activation_bytes(n_in, per).next_multiple_of(64);
        (0..n.div_ceil(per))
            .map(move |b| (b * per, per.min(n - b * per), act_q.offset(u64::from(b) * stride)))
    }

    /// Prepares `n` rows of `n_in` values at `x` for the products with
    /// `mats`: quantized into `act_q`, as f16 into `act_h`, or both, as their
    /// layouts and kernels ask. What `have` names is there already (a merge
    /// wrote it) and only the rest is made; with `have.int8` the rows are
    /// read from the copy in the quantized layout and `x` is not used.
    ///
    /// # Safety
    ///
    /// `x` must address `n * n_in` f32 values on the stream's device, unless
    /// `have.int8`; the scratch must hold what `have` names.
    unsafe fn prepare(
        &self,
        stream: &B::Stream,
        x: DevicePtr,
        n_in: u32,
        n: u32,
        mats: &[&Mat],
        have: Prepared,
    ) -> Result<(), ModelError> {
        let forms = self.forms(mats, n)?;
        self.batched.set(forms.batched);
        let (act_q, act_h) = (self.at(self.s.act_q), self.at(self.s.act_h));
        let rows = if have.int8 {
            // The f32 copy at the end of the quantized layout.
            let values = u64::from(n_in) * u64::from(n);
            act_q.offset(act::Layout::of(values).values_at)
        } else {
            x
        };
        if (forms.batched && (have.int8 || have.f16)) || (forms.int8 && have.f16 && !have.int8) {
            return Err(invalid(
                "a merge prepared activations in another form than the half block reads",
            ));
        }
        // SAFETY: the scratch buffers hold the prepared forms of the widest
        // input for the most rows; the rows are the caller's guarantee.
        unsafe {
            if forms.batched {
                for (first, count, act) in self.act_ranges(forms.batched, n_in, n) {
                    let at = rows.offset(u64::from(first) * u64::from(n_in) * 4);
                    self.kernels.quantize_activations(stream, at, act, n_in, count)?;
                }
            }
            if forms.int8 && !have.int8 {
                if n <= MAX_BATCH {
                    self.kernels.quantize_activations(stream, rows, act_q, n_in, n)?;
                } else {
                    self.kernels.prepare_prefill_activations(
                        stream,
                        PrefillPath::Int8,
                        rows,
                        act_q,
                        n_in,
                        n,
                    )?;
                }
            }
            if forms.f16 && !have.f16 {
                self.kernels.prepare_activations(
                    stream,
                    ActivationForm::F16,
                    rows,
                    act_h,
                    n_in,
                    n,
                )?;
            }
        }
        Ok(())
    }

    /// The gated norm of the output `o` of a recurrent block with the gate
    /// `z`, `n` rows, prepared for the output projection in the one form it
    /// reads, by one fused kernel.
    ///
    /// # Safety
    ///
    /// `o` and `z` must address `n` rows of the block's value heads on the
    /// stream's device.
    unsafe fn gated_norm(
        &self,
        stream: &B::Stream,
        r: &RecurrentW,
        o: DevicePtr,
        z: DevicePtr,
        n: u32,
    ) -> Result<(), ModelError> {
        let shape = r.shape;
        let forms = self.forms(&[&r.out], n)?;
        self.batched.set(forms.batched);
        let weight = self.w.at(r.ssm_norm);
        // SAFETY: the scratch holds either form of the widest input for the
        // most rows; the weight is in the arena.
        unsafe {
            if forms.f16 && shape.n_v_heads <= B::LayerKernels::GATED_NORM_F16_MAX_HEADS {
                self.layers.gated_norm_f16(
                    stream,
                    OutputGate::Silu,
                    o,
                    z,
                    weight,
                    self.at(self.s.act_h),
                    n,
                    shape.n_v_heads,
                    shape.head_dim,
                    self.eps,
                )?;
                return Ok(());
            }
            for (first, rows, act) in self.act_ranges(forms.batched, shape.value_dim(), n) {
                let at = u64::from(first) * u64::from(shape.value_dim()) * 4;
                self.layers.gated_norm_quant(
                    stream,
                    OutputGate::Silu,
                    o.offset(at),
                    z.offset(at),
                    weight,
                    act,
                    rows * shape.n_v_heads,
                    shape.head_dim,
                    self.eps,
                )?;
            }
            // More heads than the fused kernel for f16 keeps: converted from
            // the copy the quantizing one left.
            if forms.f16 {
                let have = Prepared { int8: true, f16: false };
                self.prepare(stream, o, shape.value_dim(), n, &[&r.out], have)?;
            }
        }
        Ok(())
    }

    /// `silu(gate) * up` of `n` rows of `inner` values, prepared for the
    /// product with `down` in the one form it reads, by one fused kernel.
    ///
    /// # Safety
    ///
    /// `gate` and `up` must address `n * inner` f32 values on the stream's
    /// device.
    unsafe fn swiglu(
        &self,
        stream: &B::Stream,
        gate: DevicePtr,
        up: DevicePtr,
        inner: u32,
        n: u32,
        down: &Mat,
    ) -> Result<(), ModelError> {
        let forms = self.forms(&[down], n)?;
        self.batched.set(forms.batched);
        // SAFETY: the scratch holds either form of the widest input for the
        // most rows.
        unsafe {
            if forms.f16 && inner <= B::LayerKernels::SWIGLU_F16_MAX_WIDTH {
                self.layers.swiglu_f16(stream, gate, up, self.at(self.s.act_h), n, inner)?;
                return Ok(());
            }
            for (first, rows, act) in self.act_ranges(forms.batched, inner, n) {
                let at = u64::from(first) * u64::from(inner) * 4;
                self.layers.swiglu_quant(
                    stream,
                    gate.offset(at),
                    up.offset(at),
                    act,
                    rows * inner,
                )?;
            }
            // A wider row than the fused kernel for f16 keeps: converted from
            // the copy the quantizing one left.
            if forms.f16 {
                let have = Prepared { int8: true, f16: false };
                self.prepare(stream, gate, inner, n, &[down], have)?;
            }
        }
        Ok(())
    }

    /// The norm of the residual stream with `weight`, prepared for the
    /// products with `mats`. Under a tensor split the merge in front of the
    /// half block has normalised the rows already.
    ///
    /// # Safety
    ///
    /// `weight` must address `d` f32 values on the stream's device.
    unsafe fn normed_input(
        &mut self,
        env: &StepEnv<'_, B>,
        weight: DevicePtr,
        mats: &[&Mat],
    ) -> Result<(), ModelError> {
        let (stream, n) = (env.stream, env.dims.n_rows);
        let (x, xn) = (self.rows(self.s.x, self.d), self.rows(self.s.xn, self.d));
        // SAFETY: `x` and `xn` hold the step's rows, the scratch the prepared
        // forms of the widest input; the weight is the caller's guarantee.
        unsafe {
            match std::mem::take(&mut self.normed) {
                Normed::No => {
                    self.kernels.rms_norm_f32(stream, x, weight, xn, self.d, n, self.eps)?;
                    self.mark(stream, Phase::Layers)?;
                    self.prepare(stream, xn, self.d, n, mats, Prepared::default())
                }
                Normed::Rows => self.prepare(stream, xn, self.d, n, mats, Prepared::default()),
                Normed::Prepared(have) => self.prepare(stream, xn, self.d, n, mats, have),
            }
        }
    }

    /// `y = m x` for the `n` rows that [`Part::prepare`] or a fused kernel
    /// prepared.
    ///
    /// # Safety
    ///
    /// `y` must address `n * m.n_out` f32 values on the stream's device.
    unsafe fn product(
        &self,
        stream: &B::Stream,
        m: &Mat,
        n: u32,
        y: DevicePtr,
    ) -> Result<(), ModelError> {
        let w = self.w.mat(m);
        if m.layout == WeightLayout::Device {
            // SAFETY: the matrix is in the arena in its device layout and the
            // f16 activations were prepared for it.
            unsafe {
                self.kernels.product(
                    stream,
                    m.ty,
                    WeightLayout::Device,
                    self.opts.precision,
                    w,
                    self.at(self.s.act_h),
                    y,
                    m.n_in,
                    m.n_out,
                    n,
                )?;
            }
            return Ok(());
        }
        if self.batched.get() {
            for (first, rows, act) in self.act_ranges(true, m.n_in, n) {
                let at = y.offset(u64::from(first) * u64::from(m.n_out) * 4);
                // SAFETY: as below; the range is inside the caller's rows.
                unsafe {
                    self.kernels.matvec(stream, m.ty, w, act, at, m.n_in, m.n_out, rows)?;
                }
            }
            return Ok(());
        }
        // SAFETY: the matrix is in the arena as the file stores it and the
        // activations were prepared for this path by `prepare`.
        unsafe {
            match self.path(m, n)? {
                None => self.kernels.matvec(
                    stream,
                    m.ty,
                    w,
                    self.at(self.s.act_q),
                    y,
                    m.n_in,
                    m.n_out,
                    n,
                )?,
                Some(path) => {
                    let act = match path {
                        PrefillPath::Int8 => self.s.act_q,
                        PrefillPath::F16 | PrefillPath::F16Flush => self.s.act_h,
                    };
                    self.kernels.matmul(
                        stream,
                        m.ty,
                        path,
                        w,
                        self.at(act),
                        y,
                        m.n_in,
                        m.n_out,
                        n,
                    )?
                }
            }
        }
        Ok(())
    }

    // --- exchange ----------------------------------------------------------------

    /// Adds the result `p` of a half block to the residual stream. (Under a
    /// tensor split `p` is a partial result and the merges of
    /// `Part::enqueue_tensor` do this.)
    fn merge(&mut self, env: &StepEnv<'_, B>) -> Result<(), ModelError> {
        let n = env.dims.n_rows;
        let (x, p) = (self.rows(self.s.x, self.d), self.rows(self.s.p, self.d));
        // SAFETY: `x` and `p` hold the step's rows of `d` values.
        unsafe { self.kernels.add_f32(env.stream, x, p, n * self.d)? };
        self.mark(env.stream, Phase::Layers)
    }

    /// Zeroes the partial result: this device holds nothing of the part of the
    /// block that is being summed.
    fn zero_partial(&self, env: &StepEnv<'_, B>) -> Result<(), ModelError> {
        let bytes = env.dims.n_rows as usize * self.d as usize * 4;
        // SAFETY: `p` holds the step's rows.
        unsafe { env.stream.fill(self.rows(self.s.p, self.d), 0, bytes)? };
        Ok(())
    }

    // --- the step ------------------------------------------------------------------

    fn check(&self, env: &StepEnv<'_, B>) -> Result<(), ModelError> {
        let dims = env.dims;
        if dims.n_rows > self.opts.max_rows || dims.n_out > self.opts.logit_rows {
            return Err(invalid(format!(
                "a step of {} rows with {} logit rows; the model was opened for {} and {}",
                dims.n_rows, dims.n_out, self.opts.max_rows, self.opts.logit_rows
            )));
        }
        if env.tokens.len() != dims.n_rows as usize {
            return Err(invalid(format!(
                "{} tokens for the {} rows of the step",
                env.tokens.len(),
                dims.n_rows
            )));
        }
        let cells = u64::from(self.table_stride) * u64::from(ENTRY_CELLS);
        step::check_segments(env.segments, self.max_slots, cells, self.opts.kv)?;
        let deferred = env.segments.iter().any(|s| !s.direct);
        if deferred && dims.n_rows > self.opts.window_rows {
            return Err(invalid(format!(
                "a step of {} rows verifies drafts; the model keeps the inputs of {} rows",
                dims.n_rows, self.opts.window_rows
            )));
        }
        Ok(())
    }

    /// What must happen before the kernels of a step are enqueued: the result
    /// of the last step's checks, its profile, and the attention plans.
    fn begin(&mut self, env: &StepEnv<'_, B>) -> Result<(), ModelError> {
        self.check(env)?;
        if self.has_deferred {
            return Err(invalid(
                "the draft windows of the last step were not committed before this step",
            ));
        }
        if std::mem::take(&mut self.status_pending) {
            let status = u32::from_le_bytes([
                self.status_host[0],
                self.status_host[1],
                self.status_host[2],
                self.status_host[3],
            ]);
            if status != 0 {
                return Err(invalid(format!(
                    "the K/V writer reported status {status:#x} in the last step \
                     (1: a value that is not finite, 2: overflow)"
                )));
            }
        }
        self.flush_profile()?;
        self.generating = env.segments.iter().all(|s| !s.direct || s.n_rows == 1);
        self.prepare_kv(env)?;
        self.plan_groups(env)?;
        self.plans.clear();
        let mut planned = 0usize;
        let whole =
            [Group { first_row: 0, dims: env.dims, segments: env.segments.to_vec(), record: 0 }];
        let groups = if self.groups.is_empty() { &whole[..] } else { &self.groups[..] };
        for (g, group) in groups.iter().enumerate() {
            // The K/V group plans the rows: a prompt's together, a generated
            // row as the only row of a step.
            let plans = self.kv.plans(
                self.plan_config,
                group.dims.n_rows,
                &group.segments,
                &self.page_tab,
                self.table_stride,
                self.s.attn_state_bytes,
            )?;
            for (heads, plan) in plans {
                // The plan goes to the device with the one copy below, which
                // the stream orders in front of the step's kernels; nothing
                // is allocated and the host does not wait.
                let at =
                    stage_plan::<B>(&mut self.plan_host, &mut planned, &plan).ok_or_else(|| {
                        invalid(format!(
                            "an attention plan of {} bytes ({heads} KV heads, a step of {} rows) \
                         does not fit the {} bytes kept for the plans of a step, {planned} of \
                         them taken",
                            plan.bytes(),
                            env.dims.n_rows,
                            self.plan_host.len()
                        ))
                    })?;
                // SAFETY: the copy below puts the plan's bytes at `at` of the
                // device's room before any launch of the step reads them, and
                // the room lives as long as the part.
                let buffers = unsafe { plan.on_device(self.plan_device.ptr().offset(at)) };
                self.plans.push((g, heads, buffers));
            }
        }
        if planned > 0 {
            // SAFETY: both buffers hold `planned` bytes (the plans were
            // written inside the pinned one), and the pinned one is not
            // written again before the next step, when this step has run.
            unsafe {
                env.stream.copy_from_host(
                    self.plan_device.ptr(),
                    self.plan_host.as_ptr(),
                    planned,
                )?;
            }
        }
        self.mark(env.stream, Phase::Other)
    }

    /// Brings the exact K/V entries of the step up to date: tiles that left
    /// their sequence's newest cells are converted, the pages the rows write
    /// get exact slots, and the tables of the groups that have exact entries
    /// name them. The conversions are queued here, in front of the step's
    /// kernels.
    fn prepare_kv(&mut self, env: &StepEnv<'_, B>) -> Result<(), ModelError> {
        let reaches = kv::reaches(env.segments, env.replay);
        let (kernels, status) = (self.attention.as_ref(), self.at(self.s.status));
        let (stream, tables, pages) = (env.stream, env.tables, env.pages);
        self.kv.prepare(kernels, stream, &reaches, &self.page_tab, tables, pages, status, true)?;
        self.prepare_mtp_kv(env, &reaches)
    }

    /// The MTP block's part of [`Part::prepare_kv`]: its exact entries and
    /// table for the cells the step's rows reach.
    fn prepare_mtp_kv(
        &mut self,
        env: &StepEnv<'_, B>,
        reaches: &[Reach],
    ) -> Result<(), ModelError> {
        let (kernels, status) = (self.attention.as_ref(), self.at(self.s.status));
        let (stream, tables, pages) = (env.stream, env.tables, env.pages);
        if let Some(m) = &mut self.mtp {
            // The MTP block attends a link at a time: no window reads its tiles.
            let kv = &mut m.layer.kv;
            kv.prepare(kernels, stream, reaches, &self.page_tab, tables, pages, status, false)?;
        }
        Ok(())
    }

    /// A step that only drafts: the MTP block follows the last step, and
    /// makes the chains for the windows of [`Part::mtp_step`]; nothing of the
    /// model runs. The cells of links after the first are provisional; the
    /// step after the round that verifies the drafts writes them from the
    /// model's hidden states.
    pub fn enqueue_chains(&mut self, env: &StepEnv<'_, B>) -> Result<(), ModelError> {
        self.check(env)?;
        if self.has_deferred {
            return Err(invalid(
                "the draft windows of the last step were not committed before this step",
            ));
        }
        self.mtp_follow(env.stream, env.tables, env.pages)?;
        let reaches = kv::reaches(env.segments, env.replay);
        self.prepare_mtp_kv(env, &reaches)?;
        self.mtp_before(env, true)
    }

    /// Tells the part that the pool freed these pages, so it gives back what
    /// it kept for them.
    pub fn release_pages(&mut self, pages: impl IntoIterator<Item = u32> + Clone) {
        self.kv.release(pages.clone());
        if let Some(m) = &mut self.mtp {
            m.layer.kv.release(pages);
        }
    }

    /// Tells the part how the draft windows of the last step ended: for each,
    /// the slot and the rows of its window that count. The cells of its
    /// sequence up to them are settled, and the MTP block follows those rows.
    pub fn commit_windows(&mut self, accepted: impl IntoIterator<Item = (u32, u32)>) {
        let accepted: Vec<(u32, u32)> = accepted.into_iter().collect();
        self.kv.commit_windows(&accepted, &self.page_tab);
        if let Some(m) = &mut self.mtp {
            m.layer.kv.commit_windows(&accepted, &self.page_tab);
        }
        self.outcomes = accepted;
    }

    /// Cuts a step into groups of rows, which a layer split hands over one by
    /// one and a tensor split sums one by one, and enqueues the upload of
    /// their records. A step that verifies drafts, or a short one, stays
    /// whole.
    fn plan_groups(&mut self, env: &StepEnv<'_, B>) -> Result<(), ModelError> {
        self.groups.clear();
        let n = env.dims.n_rows;
        // A layer split hands over groups of `pipeline_rows` rows once there
        // are two full ones; a tensor split cuts any step of more rows. The
        // groups are full ones and a rest, not equal parts, so that all rows
        // but the rest run at the size the parameter names: the tensor-core
        // kernels are sensitive to it (Qwen3.8-27B on an RTX 4070 with an
        // RTX 3060, the only cards measured: a prompt in groups of 171 rows
        // is read at 1007 tokens per second and in groups of 256 at 1464).
        let per = match (self.split, self.opts.pipeline_rows) {
            (_, 0) | (Split::Single, _) => return Ok(()),
            (Split::Layer, per) if n >= 2 * per => per,
            (Split::Tensor, per) if n > per => per,
            _ => return Ok(()),
        };
        if env.segments.iter().any(|s| !s.direct) {
            return Ok(());
        }
        let mut at = 0u64;
        let mut first = 0;
        while first < env.dims.n_rows {
            let end = (first + per).min(env.dims.n_rows);
            // The parts of the step's segments inside the group, with rows
            // counted from the group's first.
            let segments: Vec<Segment> = env
                .segments
                .iter()
                .filter_map(|s| {
                    let (a, b) = (s.row0.max(first), (s.row0 + s.n_rows).min(end));
                    (a < b).then(|| Segment {
                        row0: a - first,
                        n_rows: b - a,
                        slot: s.slot,
                        pos0: s.pos0 + (a - s.row0) as i32,
                        direct: true,
                    })
                })
                .collect();
            // The rows' rotary positions, where they are not their cells.
            let rotary =
                (!self.rotary.is_empty()).then(|| &self.rotary[first as usize..end as usize]);
            let record = ares_cuda::StepRecord::new(
                &segments,
                &vec![0; (end - first) as usize],
                rotary,
                &[],
            )?;
            let bytes = record.as_bytes();
            if at as usize + bytes.len() > self.group_host.len() {
                return Err(invalid("the records of the step's groups do not fit their buffer"));
            }
            // SAFETY: the range is inside the pinned buffer (checked above),
            // which no copy reads now: the last step has run.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    bytes.as_ptr(),
                    self.group_host.as_mut_ptr().add(at as usize),
                    bytes.len(),
                );
            }
            self.groups.push(Group { first_row: first, dims: record.dims(), segments, record: at });
            at = (at + bytes.len() as u64).next_multiple_of(64);
            first = end;
        }
        // SAFETY: both buffers hold `at` bytes; the pinned one stays unchanged
        // until the step has run.
        unsafe {
            env.stream.copy_from_host(
                self.group_records.ptr(),
                self.group_host.as_ptr(),
                at as usize,
            )?;
        }
        Ok(())
    }

    /// Clears the recurrent state of the slots in which a sequence starts.
    fn start_sequences(&self, env: &StepEnv<'_, B>) -> Result<(), ModelError> {
        self.state.clear_starting(env.stream, env.segments)
    }

    /// Enqueues one step: the embedding (or the hand-over from the device
    /// before), this device's blocks, and the head or the hand-over to the
    /// next device. Returns where the logits of the wanted rows will be.
    pub fn enqueue(&mut self, env: &StepEnv<'_, B>) -> Result<Option<Logits>, ModelError> {
        // The MTP block follows the last step before anything of this one
        // converts the tiles it writes.
        self.mtp_follow(env.stream, env.tables, env.pages)?;
        self.begin(env)?;
        self.dflash_begin(env)?;
        self.start_sequences(env)?;
        self.stage_embedding(env)?;
        // The MTP block's newest cells and chains come first: the rows that
        // verify drafts read them from the step record.
        self.mtp_before(env, false)?;
        if self.split == Split::Tensor {
            self.enqueue_tensor(env)?;
        } else if self.groups.is_empty() {
            self.enqueue_input(env)?;
            self.enqueue_blocks(env, |part, i| part.enqueue_block(env, i))?;
            self.enqueue_handover(env)?;
        } else {
            // The first device embeds the whole step; every device then takes
            // the step group by group, so that the next device has a group to
            // work on while this one computes the following.
            if self.index == 0 {
                self.enqueue_input(env)?;
            } else {
                self.enqueue_rope(env)?;
            }
            let groups = std::mem::take(&mut self.groups);
            let mut result = Ok(());
            for (g, group) in groups.iter().enumerate() {
                let group_env = StepEnv {
                    stream: env.stream,
                    step: self.group_records.ptr().offset(group.record),
                    dims: group.dims,
                    tokens: &env.tokens[group.first_row as usize..][..group.dims.n_rows as usize],
                    segments: &group.segments,
                    tables: env.tables,
                    pages: env.pages,
                    exchange: env.exchange,
                    replay: env.replay,
                };
                (self.group, self.row_base) = (g, group.first_row);
                result = self.enqueue_group(&group_env);
                if result.is_err() {
                    break;
                }
            }
            (self.group, self.row_base) = (0, 0);
            self.groups = groups;
            result?;
        }
        let logits = self.enqueue_head(env)?;
        self.mtp_after(env)?;
        self.dflash_inject(env)?;
        self.finish(env)?;
        Ok(logits)
    }

    /// One group of a step under a layer split: its rows from the device
    /// before, this device's blocks, its rows to the device after.
    fn enqueue_group(&mut self, env: &StepEnv<'_, B>) -> Result<(), ModelError> {
        if self.index > 0 {
            self.enqueue_receive(env)?;
        }
        for i in 0..self.w.blocks.len() {
            self.enqueue_block(env, i)?;
        }
        self.enqueue_handover(env)
    }

    /// Takes the rows of the step (or group) from the device before.
    fn enqueue_receive(&mut self, env: &StepEnv<'_, B>) -> Result<(), ModelError> {
        let exchange =
            env.exchange.ok_or_else(|| invalid("a layer split needs the paths between devices"))?;
        let bytes = env.dims.n_rows as usize * self.d as usize * 4;
        let received = exchange.receive()?;
        // SAFETY: the parcel holds the rows and `x` has room for them; the
        // copy is ordered after the parcel's arrival by the stream.
        unsafe { env.stream.copy(self.rows(self.s.x, self.d), received, bytes)? };
        exchange.release()?;
        self.mark(env.stream, Phase::Exchange)
    }

    /// Hands the rows of the step (or group) to the device after, under a
    /// layer split.
    fn enqueue_handover(&mut self, env: &StepEnv<'_, B>) -> Result<(), ModelError> {
        if self.split == Split::Layer && self.index + 1 < self.n_devices {
            let exchange = env
                .exchange
                .ok_or_else(|| invalid("a layer split needs the paths between devices"))?;
            exchange.send(self.rows(self.s.x, self.d), env.dims.n_rows * self.d)?;
            self.mark(env.stream, Phase::Exchange)?;
        }
        Ok(())
    }

    /// Enqueues the commit of the deferred segments of the last step:
    /// `step` is a record with those segments and their accepted rows.
    pub fn enqueue_commit(
        &mut self,
        stream: &B::Stream,
        step: DevicePtr,
        dims: StepDims,
    ) -> Result<(), ModelError> {
        if !std::mem::take(&mut self.has_deferred) {
            return Err(invalid("there is no draft window to commit"));
        }
        for (block, at) in self.w.blocks.iter().zip(&self.recurrent_at) {
            let (MixerW::Recurrent(r), Some(at)) = (&block.mixer, at) else { continue };
            // (A part without recurrent blocks keeps no inputs and has
            // nothing to commit here.)
            // SAFETY: the kept buffers hold the inputs of the last step's
            // rows (it had at most `window_rows` rows), the state arena every
            // slot the record names; all on this device.
            unsafe {
                self.rec.commit(
                    &self.layers,
                    stream,
                    step,
                    dims,
                    at,
                    self.w.at(r.dt_bias),
                    self.w.at(r.ssm_a),
                    self.state.ptr(),
                    self.state.slot_bytes(),
                )?;
            }
        }
        Ok(())
    }

    /// The first stage of [`Part::enqueue`], for tests that drive a block
    /// alone: checks and plans.
    pub fn enqueue_begin(&mut self, env: &StepEnv<'_, B>) -> Result<(), ModelError> {
        self.begin(env)
    }

    /// The last stage of [`Part::enqueue`].
    pub fn enqueue_finish(&mut self, env: &StepEnv<'_, B>) -> Result<(), ModelError> {
        self.finish(env)
    }

    fn finish(&mut self, env: &StepEnv<'_, B>) -> Result<(), ModelError> {
        if self.attention.is_some() {
            // SAFETY: the pinned word lives as long as the part and is read
            // only after the step has run.
            unsafe {
                env.stream.copy_to_host(
                    self.status_host.as_mut_ptr(),
                    self.at(self.s.status),
                    4,
                )?;
            }
            self.status_pending = true;
        }
        self.has_deferred = env.segments.iter().any(|s| !s.direct);
        self.mark(env.stream, Phase::Other)
    }

    /// Copies the rows of the embedding table that the step's tokens need to
    /// the stage and enqueues their upload, beside the step record. The
    /// copy of the step before has run: a step ends before the next one is
    /// enqueued. A part that does not embed, or keeps the whole table, has
    /// nothing to stage.
    pub(super) fn stage_embedding(&mut self, env: &StepEnv<'_, B>) -> Result<(), ModelError> {
        let Some(host) = &mut self.embed else { return Ok(()) };
        if env.tokens.is_empty() {
            return Ok(());
        }
        // SAFETY: the stage of the scratch holds a row of the table's form for
        // every row of the largest step.
        unsafe { host.upload::<B>(env.stream, self.scratch.ptr().offset(self.s.stage), env.tokens) }
    }

    /// Where the gather finds the rows of the embedding: the rows this part
    /// keeps, and the staged rows of the step when the host stages any.
    fn embed_rows(&self) -> Result<EmbedRows, ModelError> {
        let staged = self.embed.as_ref().map_or(DevicePtr::NULL, |_| self.at(self.s.stage));
        self.w.embed_rows(staged).ok_or_else(|| invalid("this part does not embed the tokens"))
    }

    /// Rows of the next step whose values another source computed: row `r`
    /// of the step takes the `d` f32 at the address over its gathered row
    /// (the image tower's rows at an image's positions). The addresses stay
    /// valid until the step has run.
    pub fn splice_rows(&mut self, rows: Vec<rows::Splice>) {
        self.spliced = rows;
    }

    /// The model's width: the values of a row of the residual stream.
    pub fn width(&self) -> u32 {
        self.d
    }

    /// The rotary positions of the next step's rows, a set of four per row, or
    /// none when every row is at its cell (`(p, p, p, 0)` for cell `p`).
    pub fn set_rotary(&mut self, rotary: Vec<[i32; 4]>) {
        self.rotary = rotary;
    }

    /// The rotary positions of the step's rows, as [`Part::set_rotary`] gave them.
    pub(super) fn rotary_of_step(&self) -> Vec<[i32; 4]> {
        self.rotary.clone()
    }

    /// What the embedding takes on this part and where it lies.
    pub fn embedding_report(&self) -> EmbeddingReport {
        let Some(e) = &self.w.embedding else { return EmbeddingReport::default() };
        let kept = e.kept;
        EmbeddingReport {
            embeds: e.embeds,
            table_bytes: e.table.bytes(),
            host_bytes: self.embed.as_ref().map_or(0, |s| s.locked() + s.table().locked()),
            kept_rows: kept.map_or(0, |k| k.rows.n_out),
            kept_bytes: kept.filter(|k| !k.shared_with_head).map_or(0, |k| k.rows.bytes()),
            shared_with_head: kept.is_some_and(|k| k.shared_with_head),
            staged_bytes: self
                .embed
                .as_ref()
                .map_or(0, |host| u64::from(self.opts.max_rows) * host.row_bytes() as u64),
        }
    }

    fn enqueue_input(&mut self, env: &StepEnv<'_, B>) -> Result<(), ModelError> {
        let (stream, dims) = (env.stream, env.dims);
        let x = self.at(self.s.x);
        if self.w.embedding.is_some_and(|e| e.embeds) {
            let source = self.embed_rows()?;
            // SAFETY: the kept rows are in the arena, the staged rows in the
            // scratch, `x` holds the step's rows; the spliced rows are the
            // caller's.
            unsafe {
                self.layers.embed_gather(stream, env.step, dims, &source, x)?;
                rows::splice(stream, x, self.d, &std::mem::take(&mut self.spliced))?;
            }
            self.mark(stream, Phase::Layers)?;
        }
        if self.split == Split::Layer && self.index > 0 {
            self.enqueue_receive(env)?;
        }
        self.enqueue_rope(env)
    }

    /// Enqueues the rotary table of the step's rows, which every attention
    /// block of the step reads. [`Part::enqueue`] does this with the input.
    pub fn enqueue_rope(&mut self, env: &StepEnv<'_, B>) -> Result<(), ModelError> {
        if self.attention.is_some() {
            // SAFETY: the table buffer holds a row of pairs per step row.
            unsafe {
                self.layers.rope_table(
                    env.stream,
                    env.step,
                    env.dims,
                    self.at(self.s.rope),
                    self.rope,
                )?;
            }
            self.mark(env.stream, Phase::Attention)?;
        }
        Ok(())
    }

    fn enqueue_head(&mut self, env: &StepEnv<'_, B>) -> Result<Option<Logits>, ModelError> {
        let (stream, dims) = (env.stream, env.dims);
        let Some(head) = self.w.head.clone() else { return Ok(None) };
        if dims.n_out == 0 {
            return Ok(None);
        }
        let (picked, logits) = (self.at(self.s.picked), self.at(self.s.logits));
        let parts: Vec<&Mat> = head.parts.iter().collect();
        // SAFETY: `picked` holds `logit_rows` rows of `d` values, `logits`
        // as many rows of this device's slice of the vocabulary and, for a
        // head in parts, `logit_parts` the same; `n_out` is at most
        // `logit_rows` (checked in `check`).
        unsafe {
            self.layers.gather_rows(
                stream,
                env.step,
                dims,
                self.at(self.s.x),
                Some(self.w.at(self.w.output_norm)),
                picked,
                self.d,
                self.eps,
            )?;
            self.mark(stream, Phase::Layers)?;
            self.prepare(stream, picked, self.d, dims.n_out, &parts, Prepared::default())?;
            match (parts.as_slice(), dims.n_out) {
                ([whole], n) => self.product(stream, whole, n, logits)?,
                // One row: every part writes its columns where they belong.
                (parts, 1) => {
                    let mut at = 0u64;
                    for part in parts {
                        self.product(stream, part, 1, logits.offset(at * 4))?;
                        at += u64::from(part.n_out);
                    }
                }
                // Several rows: a part's rows lie as far apart as it is wide,
                // so they are computed aside and put in their place.
                (parts, n) => {
                    let (mut aside, mut at) = (self.at(self.s.logit_parts), 0u32);
                    for part in parts {
                        self.product(stream, part, n, aside)?;
                        self.layers
                            .place_rows(stream, aside, logits, n, part.n_out, head.n_out, at)?;
                        aside = aside.offset(u64::from(n) * u64::from(part.n_out) * 4);
                        at += part.n_out;
                    }
                }
            }
        }
        self.mark(stream, Phase::Weights)?;
        Ok(Some(Logits { ptr: logits, stride: head.n_out, first_token: head.first_token }))
    }

    /// Enqueues every block of the step with `block`: for a step of few rows (at most
    /// [`GRAPH_ROWS`]) in pieces recorded as CUDA graphs (`blocks/graphs.rs`), otherwise
    /// launch by launch. The profile's marks are events the
    /// host reads, which a graph does not record: a part that keeps a profile launches.
    pub(super) fn enqueue_blocks(
        &mut self,
        env: &StepEnv<'_, B>,
        mut block: impl FnMut(&mut Self, usize) -> Result<(), ModelError>,
    ) -> Result<(), ModelError> {
        let n_blocks = self.w.blocks.len();
        let rows = env.dims.n_rows;
        // CUDA graphs are CUDA's: a part on another backend launches.
        let cuda = B::cuda_stream(env.stream);
        let Some(stream) = cuda.filter(|_| {
            self.use_graphs && !self.graphs.failed && self.marks.is_none() && rows <= GRAPH_ROWS
        }) else {
            return (0..n_blocks).try_for_each(|i| block(self, i));
        };
        let mut step_graphs = std::mem::take(&mut self.graphs);
        let result = graphs::pieces(n_blocks).into_iter().try_for_each(|piece| {
            step_graphs.run(stream, piece.start, self, |part| {
                piece.clone().try_for_each(|i| block(part, i))
            })
        });
        self.graphs = step_graphs;
        result
    }

    /// Whether steps of few rows run their blocks as CUDA graphs (`Part::enqueue_blocks`):
    /// on unless a test compares them with the launches.
    pub fn set_graphs(&mut self, on: bool) {
        self.use_graphs = on;
    }

    /// How many pieces of steps ran as graphs, and how many of them needed an instance of
    /// their own.
    pub fn graph_counts(&self) -> GraphCounts {
        self.graphs.counts
    }

    /// Enqueues block `i` of this part for the rows of the step.
    pub fn enqueue_block(&mut self, env: &StepEnv<'_, B>, i: usize) -> Result<(), ModelError> {
        if self.split == Split::Tensor {
            return Err(invalid("a block of a tensor split cannot be enqueued without its merges"));
        }
        self.dflash_tap(env, i)?;
        let block: BlockW = self.w.blocks[i].clone();
        match &block.mixer {
            MixerW::Recurrent(r) => {
                let at = self.recurrent_at[i].ok_or_else(|| invalid("recurrent state"))?;
                self.recurrent(env, &block, r, at)?;
            }
            MixerW::Attention(a) => {
                let at = self.attention_at[i].ok_or_else(|| invalid("attention pool"))?;
                self.attend(env, &block, a, at)?;
            }
            MixerW::Empty => self.zero_partial(env)?,
        }
        self.merge(env)?;
        match &block.ffn {
            Some(ffn) => self.ffn(env, &block, ffn)?,
            None => self.zero_partial(env)?,
        }
        self.merge(env)
    }

    fn recurrent(
        &mut self,
        env: &StepEnv<'_, B>,
        block: &BlockW,
        r: &RecurrentW,
        at: RecurrentAt,
    ) -> Result<(), ModelError> {
        let (stream, dims, n) = (env.stream, env.dims, env.dims.n_rows);
        let s = self.s;
        let shape = r.shape;
        let deferred = env.segments.iter().any(|s| !s.direct);
        // A step that verifies drafts keeps the inputs of this block until its
        // commit; any other step uses the scratch every block shares.
        let scratch = Inputs {
            qkv: self.rows(s.w1, shape.conv_dim()),
            kv: self.rows(s.kv, shape.key_dim() + shape.value_dim()),
            alpha: self.rows(s.alpha, shape.n_v_heads),
            beta: self.rows(s.beta, shape.n_v_heads),
        };
        let io = self.rec.inputs(&at, deferred, scratch)?;
        let (z, o) = (self.rows(s.w2, shape.value_dim()), self.rows(s.o, shape.value_dim()));
        let q = self.rows(s.q, shape.key_dim());
        // SAFETY: every buffer is scratch of this part sized for the most
        // rows and the widest block, weights in the arena, or the state
        // arena with a slot per sequence (segments checked in `check`); the
        // kept buffers hold `window_rows` rows, which bounds a deferred step.
        unsafe {
            self.normed_input(env, self.w.at(block.attn_norm), &[&r.qkv, &r.z, &r.beta, &r.alpha])?;
            // The products of one input into separate outputs run side by side where the
            // backend can (Vulkan: no barrier between them, `Stream::next_independent`).
            self.product(stream, &r.qkv, n, io.qkv)?;
            stream.next_independent();
            self.product(stream, &r.z, n, z)?;
            stream.next_independent();
            self.product(stream, &r.beta, n, io.beta)?;
            stream.next_independent();
            self.product(stream, &r.alpha, n, io.alpha)?;
            self.mark(stream, Phase::Weights)?;
            self.rec.window(
                &self.layers,
                stream,
                env.step,
                dims,
                &at,
                self.eps,
                &io,
                q,
                o,
                self.w.at(r.taps),
                self.w.at(r.dt_bias),
                self.w.at(r.ssm_a),
                self.state.ptr(),
                self.state.slot_bytes(),
            )?;
            self.gated_norm(stream, r, o, z, n)?;
            self.mark(stream, Phase::Layers)?;
            self.product(stream, &r.out, n, self.rows(s.p, self.d))?;
        }
        self.mark(stream, Phase::Weights)
    }

    fn attend(
        &mut self,
        env: &StepEnv<'_, B>,
        block: &BlockW,
        a: &AttentionW,
        at: AttentionAt,
    ) -> Result<(), ModelError> {
        let (stream, dims, n) = (env.stream, env.dims, env.dims.n_rows);
        let s = self.s;
        let kernels = self.attention.clone().ok_or_else(|| invalid("attention kernels"))?;
        let hd = at.geo.head_dim;
        let (hq, hkv) = (a.n_head * hd, a.n_kv * hd);
        let (qg, k_raw, v) = (self.rows(s.w1, 2 * hq), self.rows(s.w2, hkv), self.rows(s.v, hkv));
        let (q, gate) = (self.rows(s.q, hq), self.rows(s.kv, hq));
        let (k, o) = (self.rows(s.k, hkv), self.rows(s.o, hq));
        let rope = self.rows(s.rope, self.rope.dim);
        let shape = AttentionShape { n_head: a.n_head, n_kv_head: a.n_kv, head_dim: hd };
        // SAFETY: scratch and weights as in `recurrent`; the tables hold the
        // entries the plan names (the plan was built from their host copy)
        // and the pool the pages those entries name.
        unsafe {
            self.normed_input(env, self.w.at(block.attn_norm), &[&a.q, &a.k, &a.v])?;
            self.product(stream, &a.q, n, qg)?;
            stream.next_independent();
            self.product(stream, &a.k, n, k_raw)?;
            stream.next_independent();
            self.product(stream, &a.v, n, v)?;
            self.mark(stream, Phase::Weights)?;
            self.layers.attn_prep(
                stream,
                env.step,
                dims,
                shape,
                self.rope.dim,
                self.eps,
                qg,
                k_raw,
                self.w.at(a.q_norm),
                self.w.at(a.k_norm),
                rope,
                q,
                Some(gate),
                k,
            )?;
            let plan = self
                .plans
                .iter()
                .find(|(group, heads, _)| *group == self.group && *heads == a.n_kv)
                .map(|(_, _, plan)| plan)
                .ok_or_else(|| invalid("the step has no attention plan"))?;
            // The rows of a replay read cells that are cached already and
            // append none.
            self.kv.append(
                &kernels,
                stream,
                &at,
                plan.rows(),
                k,
                v,
                env.tables,
                env.pages,
                self.at(s.status),
                env.replay,
                self.row_base,
                n,
            )?;
            self.kv.attend(
                &kernels,
                stream,
                &at,
                plan,
                env.tables,
                env.pages,
                q,
                Some(gate),
                o,
                self.at(s.attn_state),
                1.0 / (self.attn_head_dim as f32).sqrt(),
                None,
            )?;
            self.mark(stream, Phase::Attention)?;
            self.prepare(stream, o, a.out.n_in, n, &[&a.out], Prepared::default())?;
            self.product(stream, &a.out, n, self.rows(s.p, self.d))?;
        }
        self.mark(stream, Phase::Weights)
    }

    fn ffn(&mut self, env: &StepEnv<'_, B>, block: &BlockW, f: &FfnW) -> Result<(), ModelError> {
        let (stream, n) = (env.stream, env.dims.n_rows);
        let s = self.s;
        let inner = f.gate.n_out;
        let (gate, up) = (self.rows(s.gate, inner), self.rows(s.up, inner));
        // SAFETY: scratch and weights as in `recurrent`.
        unsafe {
            self.normed_input(env, self.w.at(block.post_norm), &[&f.gate, &f.up])?;
            self.product(stream, &f.gate, n, gate)?;
            stream.next_independent();
            self.product(stream, &f.up, n, up)?;
            self.mark(stream, Phase::Weights)?;
            self.swiglu(stream, gate, up, inner, n, &f.down)?;
            self.mark(stream, Phase::Layers)?;
            self.product(stream, &f.down, n, self.rows(s.p, self.d))?;
        }
        self.mark(stream, Phase::Weights)
    }

    // --- access for tests ------------------------------------------------------------

    /// Where block `i` of this part keeps the convolution windows and the
    /// delta-rule matrices of `slot`, as offsets and lengths in bytes of
    /// [`Part::state`]; `None` for a block that is not recurrent here.
    pub fn recurrent_state_at(&self, i: usize, slot: u32) -> Option<[(u64, u64); 2]> {
        let (MixerW::Recurrent(r), Some(at)) = (&self.w.blocks[i].mixer, self.recurrent_at[i])
        else {
            return None;
        };
        let base = u64::from(slot) * self.state.slot_bytes();
        Some([
            (base + at.conv, r.shape.conv_state_len() * 4),
            (base + at.delta, r.shape.delta_state_len() * self.opts.state.bytes()),
        ])
    }

    /// The arena of recurrent state.
    pub fn state(&self) -> &B::DeviceBuffer {
        self.state.buffer()
    }

    /// Where attention block `i` keeps tile `tile` of the sequence in `slot`,
    /// by the table of the last step; `None` for a block that is not
    /// attention here.
    pub fn kv_place(&self, i: usize, slot: u32, tile: u32) -> Option<KvPlace> {
        let at = self.attention_at.get(i).copied().flatten()?;
        let entry = self.kv.entries(&self.page_tab)[(slot * self.table_stride + tile) as usize];
        let (converted, index) = (entry & PAGE_ENTRY != 0, u64::from(entry & !PAGE_ENTRY));
        let offset = if converted {
            at.pool + index * at.geo.converted_entry_bytes()
        } else {
            at.exact + index * at.geo.exact_entry_bytes()
        };
        Some(KvPlace { geo: at.geo, converted, offset })
    }

    /// The pool of exact K/V entries of the attention blocks, when their
    /// formats have a tile mean.
    pub fn exact_kv(&self) -> Option<&B::DeviceBuffer> {
        self.kv.exact_buffer()
    }

    /// Writes K and V rows of `n` consecutive cells from cell `pos0` of the
    /// sequence in `slot` into the pool of block `i`, as a step does:
    /// `k` and `v` are `[cell][kv head][head_dim]` f32 on the device. Waits
    /// for the device.
    #[allow(clippy::too_many_arguments)]
    pub fn write_kv(
        &mut self,
        stream: &B::Stream,
        tables: DevicePtr,
        pages: DevicePtr,
        i: usize,
        slot: u32,
        pos0: u32,
        n: u32,
        k: DevicePtr,
        v: DevicePtr,
    ) -> Result<(), ModelError> {
        let at = self.attention_at[i].ok_or_else(|| invalid("not an attention block"))?;
        if self.kv.has_exact() {
            return Err(invalid("write_kv is for K/V formats without a tile mean"));
        }
        let kernels = self.attention.clone().ok_or_else(|| invalid("attention kernels"))?;
        let table = slot * self.table_stride;
        let need = (pos0 + n).div_ceil(ENTRY_CELLS) as usize;
        let mut planner = B::Planner::new(at.geo, self.plan_config, n);
        planner.dense(table, &self.page_tab[table as usize..table as usize + need], 0, n, pos0);
        let plan = planner.finish().upload(&self.device)?;
        // SAFETY: the caller's buffers hold `n` rows of the block's KV heads;
        // tables and pool as in `attend`.
        unsafe {
            kernels.append(
                stream,
                &at.geo,
                plan.rows(),
                n,
                k,
                v,
                tables,
                DevicePtr::NULL,
                pages.offset(at.pool),
                DevicePtr::NULL,
                self.at(self.s.status),
            )?;
        }
        stream.synchronize()?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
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
        let mut used = 0;
        assert_eq!(stage_plan::<Cuda>(&mut room, &mut used, &small), Some(0));
        assert_eq!(used, small_bytes);
        let before = room.clone();
        assert_eq!(
            stage_plan::<Cuda>(&mut room, &mut used, &large),
            None,
            "the large plan is refused"
        );
        assert_eq!((used, &room), (small_bytes, &before), "a refused plan leaves the room");
        let at =
            stage_plan::<Cuda>(&mut room, &mut used, &small).expect("a second small plan fits");
        assert_eq!(at, small_bytes.next_multiple_of(PLAN_LINE as usize) as u64);
        let mut written = vec![0u8; small_bytes];
        small.write(&mut written);
        assert_eq!(&room[at as usize..at as usize + small_bytes], &written[..]);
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
