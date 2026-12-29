//! The mixture of experts on a device: the router of a layer and its routed experts for the rows
//! of a decode step, the counterpart of `ares-cuda`'s `ExpertKernels` with the same entry points,
//! arguments, record, slots and host share (read the docs of `ares_cuda::experts` for the
//! design), from `shaders/expert_route.comp` and `shaders/expert_ffn.glsl`.
//!
//! - [`ExpertKernels::route`] computes the router's logits for the rows (the F32 decode kernel on
//!   the f32 copy of the activations), picks each row's experts and writes the layer's **route
//!   record**: the picks and weights per row and the list of distinct experts with the rows that
//!   picked each ([`RouteRecord`] reads a copy of it on the host). [`ExpertKernels::route_pruned`]
//!   prunes the picks only the file holds, [`ExpertKernels::predict`] predicts the picks of later
//!   layers, [`ExpertKernels::pick_rows`] picks for any number of rows, and
//!   [`ExpertKernels::present`] and [`ExpertKernels::count_picks`] serve a drafter's layers
//!   (`shaders/expert_drafter.comp`).
//! - [`ExpertKernels::experts`] computes the picked experts through the layer's slot table, each
//!   one's weights read once for all its rows, in every weight type, and adds the weighted sum to
//!   the rows' outputs.
//!
//! What differs from CUDA:
//! - One form of the decode kernels per type and number of rows. CUDA's other forms (`_w4_`,
//!   `_whole_`, `_rows_`, the down kernel of Q2_0 in its fields) give the same bits and are chosen
//!   by a measurement; there is nothing to choose here yet, so there is no choice and no probe,
//!   and the hidden values are stored in the order of their values ([`ExpertKernels::hidden_order`]
//!   is 0).
//! - The wait for a missing expert polls with atomics, at most [`ExpertKernels::max_polls`]
//!   times, and by default only once ([`EXPERT_DEFAULT_POLLS`]). On a device with one queue
//!   nothing runs beside a waiting kernel, and on the NVIDIA driver of the development machine a
//!   kernel never sees a write of the CPU to host memory it polls (the `mesh` module), so nothing
//!   can end a longer wait: CUDA's bound would hold the device for minutes, until the driver
//!   resets it (a TDR after 2 s on Windows, a job timeout and a lost device on amdgpu), instead
//!   of leaving NaN in the rows. A caller hands these kernels a record whose missing experts
//!   were uploaded or claimed before the launch was submitted; a longer wait
//!   ([`ExpertKernels::with_max_polls`]) is for a route that can deliver during the launch,
//!   once one is measured to work.
//! - The router's selection is one workgroup of 1024 invocations; the device must run that many.
//!
//! The plain data ([`ExpertShape`], [`RouteRecord`], [`HostShare`], ...) are twins of
//! `ares-cuda`'s, byte for byte (a host test of `ares-gpu` holds them to each other).

use std::sync::{Arc, Mutex};

use ares_core::{ExpertForm, GgmlType};

use crate::device::Device;
use crate::error::{Error, Result};
use crate::kernels::{MAX_BATCH, grid_1d};
use crate::memory::{DevicePtr, ExpertTable};
use crate::module::{Args, ByActivation, Function, Lazy, Module};
use crate::stream::Stream;
use crate::weights::{self, Quantized, check_alignment};

static EXPERT_ROUTE: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/expert_route.spv"));
static EXPERT_DRAFTER: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/expert_drafter.spv"));

/// The most experts a layer may have: the router's selection takes one invocation per expert.
pub const EXPERT_MAX_EXPERTS: u32 = 1024;

/// The most experts the router picks per row.
pub const EXPERT_MAX_K: u32 = 16;

/// CUDA's bound on the polls for an expert that has no slot (and of the down kernel for the
/// host's sums), `ARES_EXPERT_MAX_POLLS`: on CUDA another stream can end the wait. Not the
/// default here ([`EXPERT_DEFAULT_POLLS`]).
pub const EXPERT_MAX_POLLS: u32 = 0xF000_0000;

/// How often a workgroup polls for an expert that has no slot, and the down kernel for the
/// host's sums, before it gives up and leaves NaN in the rows that wanted it, unless
/// [`ExpertKernels::with_max_polls`] says otherwise: once. Nothing can write the slot table or
/// the host share while a kernel runs on Vulkan (the module docs), so what a launch can see is
/// there at its first read; one poll still reads the host's claim of the group.
pub const EXPERT_DEFAULT_POLLS: u32 = 1;

/// The values of a row that an activation scale covers.
const ACT_GROUP: u32 = 32;

/// Bytes of the record's header and of one group.
const HEADER_BYTES: usize = 16;
const GROUP_BYTES: usize = 48;

/// The hidden values one workgroup of the gate and up kernel computes.
const GATE_UP_VALUES: u32 = 32;

/// Output rows of a workgroup of the down kernel: 4 warps of 2 (`EXPERT_ROLES` in build.rs).
const DOWN_ROWS_PER_GROUP: u32 = 8;

/// The most rows of a step each form of the decode kernels takes (the variants build.rs makes).
const EXPERT_ROWS: [u32; 4] = [1, 2, 4, MAX_BATCH];

/// The host share of a layer: where the host writes which groups of a record it computes on the
/// CPU, and their sums. `ares_cuda::HostShare`, the same layout and rules.
#[derive(Clone, Copy, Debug)]
pub struct HostShare;

impl HostShare {
    /// The most groups a record has.
    pub const MAX_GROUPS: u32 = 128;
    /// Byte offset of the `done` word.
    pub const DONE_OFFSET: u64 = 4 * Self::MAX_GROUPS as u64;
    /// Byte offset of the sums.
    pub const SUM_OFFSET: u64 = Self::DONE_OFFSET + 16;

    /// What marks a claim or the sums as those of the record with `token`; never 0 for a token
    /// below `u32::MAX`, so a zeroed share marks nothing.
    pub fn mark(token: u32) -> u32 {
        token.wrapping_add(1)
    }

    /// Byte offset of the claim word of group `group` of a record.
    pub fn claim_offset(group: u32) -> u64 {
        4 * u64::from(group)
    }
}

/// The routed experts of one layer: sizes, types, and how an expert lies in its slot.
/// `ares_cuda::ExpertShape`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ExpertShape {
    /// What an expert reads and writes (the width of the model, or a narrower one): the columns
    /// of gate and up, the rows of down.
    pub n_embd: u32,
    /// Inner width of an expert.
    pub n_ff: u32,
    /// Experts of the layer.
    pub n_experts: u32,
    /// Experts the router picks per row.
    pub top_k: u32,
    /// The type of gate and up.
    pub gate_ty: GgmlType,
    /// The type of down.
    pub down_ty: GgmlType,
    /// What the router and the experts compute with these.
    pub form: ExpertForm,
}

impl ExpertShape {
    /// Rows of each of the two matrices the kernels read side by side, the **pair**: gate and up.
    /// An expert without a gate is stored as the two halves of up's rows, one behind the other,
    /// so its pair has half as many rows.
    pub fn pair_rows(&self) -> u32 {
        if self.form.activation.has_gate() { self.n_ff } else { self.n_ff / 2 }
    }

    /// Bytes of one matrix of the pair: [`ExpertShape::pair_rows`] rows of `n_embd` values.
    /// `None` when `n_embd` is not whole blocks of the type.
    pub fn pair_bytes(&self) -> Option<u64> {
        Some(self.gate_ty.bytes_for(u64::from(self.n_embd))? * u64::from(self.pair_rows()))
    }

    /// The width of the rows the router reads.
    pub fn router_width(&self) -> u32 {
        self.form.router_width.unwrap_or(self.n_embd)
    }

    /// Bytes of one expert's down matrix: `n_embd` rows of `n_ff` values.
    pub fn down_bytes(&self) -> Option<u64> {
        Some(self.down_ty.bytes_for(u64::from(self.n_ff))? * u64::from(self.n_embd))
    }

    /// Bytes of one expert in the file: the pair and down.
    pub fn expert_bytes(&self) -> Option<u64> {
        Some(2 * self.pair_bytes()? + self.down_bytes()?)
    }

    /// Where the second matrix of the pair (up, or the second half of an up without a gate)
    /// starts in a slot; each matrix starts on a multiple of 16 bytes.
    pub fn up_offset(&self) -> Option<u64> {
        Some(self.pair_bytes()?.next_multiple_of(16))
    }

    /// Where the down matrix starts in a slot.
    pub fn down_offset(&self) -> Option<u64> {
        Some((self.up_offset()? + self.pair_bytes()?).next_multiple_of(16))
    }

    /// Bytes of a slot: the distance from one slot of a pool to the next.
    pub fn slot_bytes(&self) -> Option<u64> {
        Some((self.down_offset()? + self.down_bytes()?).next_multiple_of(16))
    }

    /// Bytes of the layer's router matrix (F32, `n_experts` rows of
    /// [`ExpertShape::router_width`]).
    pub fn router_bytes(&self) -> u64 {
        4 * u64::from(self.n_experts) * u64::from(self.router_width())
    }

    /// Bytes of a route record for a step of `n_rows` rows.
    pub fn record_bytes(&self, n_rows: u32) -> u64 {
        HEADER_BYTES as u64 + self.pairs(n_rows) * (8 + GROUP_BYTES as u64)
    }

    /// Bytes of a layer's [`HostShare`] for steps of up to `n_rows` rows.
    pub fn host_share_bytes(&self, n_rows: u32) -> u64 {
        HostShare::SUM_OFFSET + 4 * u64::from(n_rows) * u64::from(self.n_embd)
    }

    /// Bytes of the logits scratch for `n_rows` rows.
    pub fn logits_bytes(&self, n_rows: u32) -> u64 {
        4 * u64::from(self.n_experts) * u64::from(n_rows)
    }

    /// Bytes of one list of predicted experts ([`ExpertKernels::predict`]) for a step of
    /// `n_rows` rows: the step's token, the number of experts and at most `top_k` per row, in
    /// words, rounded up to 64 bytes.
    pub fn predict_list_bytes(&self, n_rows: u32) -> u64 {
        (4 * (2 + self.pairs(n_rows))).next_multiple_of(64)
    }

    /// Bytes of the scratch that holds the quantized hidden values of every (row, expert) pair
    /// of a step of `n_rows` rows.
    pub fn hidden_bytes(&self, n_rows: u32) -> u64 {
        self.hidden_scales_offset(n_rows) + self.pairs(n_rows) * u64::from(self.n_ff / 32) * 8
    }

    fn pairs(&self, n_rows: u32) -> u64 {
        u64::from(self.top_k) * u64::from(n_rows)
    }

    fn hidden_scales_offset(&self, n_rows: u32) -> u64 {
        (self.pairs(n_rows) * u64::from(self.n_ff)).next_multiple_of(16)
    }

    /// The weight types the kernels compute an expert in: every type a model file stores
    /// weights in.
    pub fn types() -> impl Iterator<Item = GgmlType> {
        ares_core::ggml_type::ALL_TYPES.into_iter().filter(|t| t.is_weight())
    }

    /// Whether the kernels can compute a layer of this shape, and if not, why: every weight
    /// type is taken; refused is a width that is not whole blocks of the type or whole groups
    /// of 32 values, and more experts or picks than the router takes.
    pub fn check(&self) -> Result<()> {
        let what = "expert shape";
        for (matrix, ty) in [("gate and up", self.gate_ty), ("down", self.down_ty)] {
            if !ty.is_weight() {
                return Err(Error::invalid(
                    what,
                    format!("{matrix} of type {ty}, which holds no weights"),
                ));
            }
        }
        if self.n_embd == 0
            || !self.n_embd.is_multiple_of(self.gate_ty.block_values())
            || !self.n_embd.is_multiple_of(ACT_GROUP)
        {
            return Err(Error::invalid(
                what,
                format!(
                    "width {} is not whole blocks of {} and groups of {ACT_GROUP}",
                    self.n_embd, self.gate_ty
                ),
            ));
        }
        if self.n_ff == 0
            || !self.n_ff.is_multiple_of(self.down_ty.block_values())
            || !self.n_ff.is_multiple_of(GATE_UP_VALUES)
        {
            return Err(Error::invalid(
                what,
                format!(
                    "inner width {} is not whole blocks of {} and groups of {GATE_UP_VALUES}",
                    self.n_ff, self.down_ty
                ),
            ));
        }
        if self.n_experts == 0 || self.n_experts > EXPERT_MAX_EXPERTS {
            return Err(Error::invalid(
                what,
                format!("{} experts; a layer has 1 to {EXPERT_MAX_EXPERTS}", self.n_experts),
            ));
        }
        if self.top_k == 0 || self.top_k > EXPERT_MAX_K || self.top_k > self.n_experts {
            return Err(Error::invalid(
                what,
                format!(
                    "{} experts per row; the router picks 1 to {EXPERT_MAX_K}, at most all {}",
                    self.top_k, self.n_experts
                ),
            ));
        }
        // Each matrix of a pair of halves is whole groups of 32 hidden values.
        if !self.form.activation.has_gate() && !self.n_ff.is_multiple_of(2 * GATE_UP_VALUES) {
            return Err(Error::invalid(
                what,
                format!(
                    "inner width {} without a gate is not whole groups of {}",
                    self.n_ff,
                    2 * GATE_UP_VALUES
                ),
            ));
        }
        if let Some(problem) = self.form.problem() {
            return Err(Error::invalid(what, problem));
        }
        if self.router_width() == 0 || !self.router_width().is_multiple_of(ACT_GROUP) {
            return Err(Error::invalid(
                what,
                format!("a router's width of {} is not groups of {ACT_GROUP}", self.router_width()),
            ));
        }
        Ok(())
    }
}

/// One picked expert of a route record and the rows that picked it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RouteGroup {
    pub expert: u32,
    /// The expert's slot when the router ran; `None` when it had none.
    pub slot: Option<u32>,
    /// Bit `b` is set when row `b` of the step picked the expert.
    pub rows: u32,
    /// Row `b`'s renormalised weight for the expert (0 for rows not in `rows`).
    pub weight: [f32; MAX_BATCH as usize],
}

/// A route record as the host reads it: a copy of what [`ExpertKernels::route`] wrote.
#[derive(Clone, Copy, Debug)]
pub struct RouteRecord<'a> {
    bytes: &'a [u8],
    top_k: usize,
    n_rows: usize,
}

impl<'a> RouteRecord<'a> {
    /// Reads `bytes` as the record of a step of `n_rows` rows with `top_k` picks each. `None`
    /// when the bytes are too few or the header does not describe such a step.
    pub fn parse(bytes: &'a [u8], top_k: u32, n_rows: u32) -> Option<Self> {
        let (top_k, n_rows) = (top_k as usize, n_rows as usize);
        let cap = top_k * n_rows;
        if bytes.len() < HEADER_BYTES + cap * (8 + GROUP_BYTES) {
            return None;
        }
        let record = Self { bytes, top_k, n_rows };
        (record.word(12) as usize == cap && record.n_groups() <= cap).then_some(record)
    }

    fn word(&self, at: usize) -> u32 {
        let mut word = [0u8; 4];
        word.copy_from_slice(&self.bytes[at..at + 4]);
        u32::from_le_bytes(word)
    }

    fn cap(&self) -> usize {
        self.top_k * self.n_rows
    }

    /// The rows of the step the record was written for.
    pub fn rows(&self) -> usize {
        self.n_rows
    }

    /// The number the record was written with.
    pub fn token(&self) -> u32 {
        self.word(0)
    }

    /// Distinct experts the rows picked.
    pub fn n_groups(&self) -> usize {
        self.word(4) as usize
    }

    /// Of those, how many had no slot when the router ran.
    pub fn n_missing(&self) -> usize {
        self.word(8) as usize
    }

    /// The experts row `row` picked, the largest probability first.
    pub fn ids(&self, row: usize) -> impl Iterator<Item = u32> + '_ {
        let base = HEADER_BYTES + 4 * row * self.top_k;
        (0..self.top_k).map(move |j| self.word(base + 4 * j))
    }

    /// The weights of row `row`'s picks, in the order of [`RouteRecord::ids`].
    pub fn weights(&self, row: usize) -> impl Iterator<Item = f32> + '_ {
        let base = HEADER_BYTES + 4 * self.cap() + 4 * row * self.top_k;
        (0..self.top_k).map(move |j| f32::from_bits(self.word(base + 4 * j)))
    }

    /// The picked experts, each once, in ascending order.
    pub fn groups(&self) -> impl Iterator<Item = RouteGroup> + '_ {
        let base = HEADER_BYTES + 8 * self.cap();
        (0..self.n_groups()).map(move |g| {
            let at = base + g * GROUP_BYTES;
            let slot = self.word(at + 4) as i32;
            let mut weight = [0.0; MAX_BATCH as usize];
            for (b, w) in weight.iter_mut().enumerate() {
                *w = f32::from_bits(self.word(at + 16 + 4 * b));
            }
            RouteGroup {
                expert: self.word(at),
                slot: u32::try_from(slot).ok(),
                rows: self.word(at + 8),
                weight,
            }
        })
    }
}

/// What the router does with a pick whose expert only the file holds
/// ([`ExpertKernels::route_pruned`]). `ares_cuda::PruneRule`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PruneRule {
    /// The pick is left out and contributes nothing.
    Skip,
    /// The router's best expert that is in a tier and that the row did not pick stands in.
    Router,
    /// The first of the pick's most similar experts ([`NearEntry`]) that is in a tier and that
    /// the row did not pick stands in; a pick without one stays.
    Similar,
}

/// The weights of what a pruned row computes. `ares_cuda::PruneWeights`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PruneWeights {
    /// Every untouched pick keeps the router's weight; a stand-in takes the weight of the pick
    /// it stands in for.
    Keep,
    /// Every computed expert gets its probability over the sum of the computed ones'.
    Renormalise,
    /// As [`PruneWeights::Keep`], a stand-in's weight times the scale of its similarity entry.
    Scaled,
}

/// The dial of the pruning: a pick is touched when its expert is in no tier, its rank (0 the
/// strongest) is `from_rank` or more, its weight is below `below_weight`, and, for
/// [`PruneRule::Similar`], a stand-in has a closeness of `min_closeness` or more.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Prune {
    pub rule: PruneRule,
    pub weights: PruneWeights,
    pub from_rank: u32,
    pub below_weight: f32,
    pub min_closeness: f32,
}

impl Prune {
    /// `rule` for the picks from rank `from_rank` on, with the weights the rule is measured best
    /// with: the router's kept for skip and similar, renormalised for the router's stand-ins.
    pub fn new(rule: PruneRule, from_rank: u32) -> Self {
        let weights = match rule {
            PruneRule::Router => PruneWeights::Renormalise,
            PruneRule::Skip | PruneRule::Similar => PruneWeights::Keep,
        };
        Self { rule, weights, from_rank, below_weight: f32::INFINITY, min_closeness: 0.0 }
    }
}

/// One entry of an expert's list of most similar experts, as the router's pruning reads it:
/// 8 bytes. `ares_cuda::NearEntry`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NearEntry {
    pub expert: u16,
    /// How alike the two experts' outputs are, 0 to 1.
    pub closeness: f32,
    /// The factor that brings the stand-in's output nearest to the pick's.
    pub scale: f32,
}

impl NearEntry {
    /// Bytes of an entry.
    pub const BYTES: usize = 8;

    /// The entry as the kernels read it.
    pub fn to_bytes(&self) -> [u8; 8] {
        let mut out = [0u8; 8];
        out[0..2].copy_from_slice(&self.expert.to_le_bytes());
        out[2..4].copy_from_slice(&closeness_code(self.closeness).to_le_bytes());
        out[4..8].copy_from_slice(&self.scale.to_le_bytes());
        out
    }
}

/// A closeness of 0 to 1 as the kernels compare it: 0 to 65535.
fn closeness_code(closeness: f32) -> u16 {
    (closeness.clamp(0.0, 1.0) * 65535.0).round() as u16
}

/// Where the pruning of one layer reads on the device.
#[derive(Clone, Copy, Debug)]
pub struct PruneLayer {
    /// `n_experts` bytes: 0 for an expert only the file holds.
    pub cached: DevicePtr,
    /// `n_experts * near_count` [`NearEntry`]s, each expert's most similar first; null when
    /// there is no table.
    pub near: DevicePtr,
    pub near_count: u32,
}

/// A list of predicted experts as the host reads it: a copy of what [`ExpertKernels::predict`]
/// wrote for one router.
#[derive(Clone, Copy, Debug)]
pub struct PredictedList<'a> {
    bytes: &'a [u8],
    n: usize,
}

impl<'a> PredictedList<'a> {
    /// Reads `bytes` as the list of the step with `token`. `None` when the list is of another
    /// step or does not hold what it says.
    pub fn parse(bytes: &'a [u8], token: u32) -> Option<Self> {
        let word = |at: usize| -> Option<u32> {
            Some(u32::from_le_bytes(bytes.get(4 * at..4 * at + 4)?.try_into().ok()?))
        };
        if word(0)? != token {
            return None;
        }
        let n = word(1)? as usize;
        (bytes.len() >= 4 * (2 + n)).then_some(Self { bytes, n })
    }

    /// The predicted experts, by their best rank among the rows' picks, then by number.
    pub fn experts(&self) -> impl Iterator<Item = u32> + '_ {
        (0..self.n).map(move |i| {
            let at = 4 * (2 + i);
            u32::from_le_bytes(self.bytes[at..at + 4].try_into().unwrap_or([0; 4]))
        })
    }

    pub fn len(&self) -> usize {
        self.n
    }

    pub fn is_empty(&self) -> bool {
        self.n == 0
    }
}

/// The decode kernels of one weight type, for steps of up to 1, 2, 4 and 8 rows.
#[derive(Debug, Clone)]
struct Typed {
    ty: GgmlType,
    gate_up: ByActivation,
    down: Vec<Arc<Lazy>>,
}

/// How the decode kernels of the experts run the layers of one shape on one device:
/// `ares_cuda::ExpertChoice`, the same fields. CUDA chooses between forms of its kernels that
/// give the same bits by a measurement ([`ExpertKernels::measure`]); Vulkan has one form, so every
/// choice runs it, and the fields are kept for a caller that serves both backends.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ExpertChoice {
    /// For steps of up to 1, 2, 4 and 8 rows: whether gate and up take CUDA's second shape.
    pub gate_up_w4: [bool; 4],
    /// For steps of up to 1, 2, 4 and 8 rows: whether down takes CUDA's kernel in rows.
    pub down_rows: [bool; 4],
    /// Whether this was measured on the device.
    pub measured: bool,
    /// What a probe measured, microseconds a layer (CUDA's fields; 0 here, nothing is probed).
    pub gate_up_us: [[f32; 2]; 4],
    pub down_us: [[f32; 2]; 4],
}

impl ExpertChoice {
    /// The kernels a shape runs that was not measured.
    pub const DEFAULT: Self = Self {
        gate_up_w4: [false; 4],
        down_rows: [false; 4],
        measured: false,
        gate_up_us: [[0.0; 2]; 4],
        down_us: [[0.0; 2]; 4],
    };
}

/// The bytes of one of a model's experts, as a slot holds them: `ares_cuda::ExpertSample`, what
/// [`ExpertKernels::measure`] takes (and, with one form of the kernels, does not need).
#[derive(Clone, Copy, Debug)]
pub struct ExpertSample<'a> {
    /// Gate, up and down, each the bytes of one expert's matrix in the shape's types.
    pub gate: &'a [u8],
    pub up: &'a [u8],
    pub down: &'a [u8],
}

/// The kernels of the mixture of experts on one device.
#[derive(Debug, Clone)]
pub struct ExpertKernels {
    device: Device,
    /// The decode kernels of the weight types: the router's logits are the F32 kernel's.
    quantized: Quantized,
    route: Function,
    /// The drafter's two small kernels (`present`, `count_picks`).
    drafter: Function,
    typed: Vec<Typed>,
    max_polls: u32,
    /// What [`ExpertKernels::measure`] and [`ExpertKernels::keep_choice`] chose, per shape.
    choices: Arc<Mutex<Vec<(ExpertShape, ExpertChoice)>>>,
}

fn check_rows(n_rows: u32) -> Result<()> {
    if n_rows == 0 || n_rows > MAX_BATCH {
        return Err(Error::invalid(
            "expert kernels",
            format!("{n_rows} rows; a launch takes 1 to {MAX_BATCH}"),
        ));
    }
    Ok(())
}

/// The arguments of `shaders/expert_route.comp` for the record at `record`; the pruning's and the
/// rows' fields are given by the caller.
struct RouteArgs {
    logits: DevicePtr,
    slot_of: DevicePtr,
    record: DevicePtr,
    mode: u32,
    n_rows: u32,
    row0: u32,
    record_rows: u32,
    token: u32,
    /// The router's bias, or null; for a prediction the first router's and the second's.
    bias: DevicePtr,
    second_bias: DevicePtr,
}

impl ExpertKernels {
    /// Loads the kernels on `device`: the router's selection now, the decode kernels of the
    /// experts on their first launch or [`ExpertKernels::prepare`]. Refused, with the reason, on
    /// a device without the quantized weight kernels or with workgroups of fewer than 1024
    /// invocations.
    pub fn load(device: &Device) -> Result<Self> {
        let physical = device.physical();
        if let Some(reason) = &physical.quantized_unsupported {
            return Err(Error::Unsupported {
                device: device.info().name.clone(),
                reason: format!("the expert kernels need the quantized weight kernels: {reason}"),
            });
        }
        if physical.max_workgroup_size < EXPERT_MAX_EXPERTS {
            return Err(Error::Unsupported {
                device: device.info().name.clone(),
                reason: format!(
                    "the router's selection takes a workgroup of {EXPERT_MAX_EXPERTS} \
                     invocations; the device runs {}",
                    physical.max_workgroup_size
                ),
            });
        }
        let typed = ExpertShape::types()
            .map(|ty| {
                let lazy = |role: &str| -> Result<Vec<Arc<Lazy>>> {
                    let forms = weights::forms(&format!("expert_{role}_{}", ty.name()))?;
                    Ok(Lazy::family(device, forms))
                };
                let gate_up = ByActivation::new(lazy("gate_up")?);
                Ok(Typed { ty, gate_up, down: lazy("down")? })
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            device: device.clone(),
            quantized: Quantized::load(device)?,
            route: Module::load(device, EXPERT_ROUTE)?.function("main")?,
            drafter: Module::load(device, EXPERT_DRAFTER)?.function("main")?,
            typed,
            max_polls: EXPERT_DEFAULT_POLLS,
            choices: Arc::new(Mutex::new(Vec::new())),
        })
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    /// Makes the decode kernels of the experts of `shape` now, on all cores, so that no step
    /// pays for it.
    pub fn prepare(&self, shape: &ExpertShape) -> Result<()> {
        let mut all = Vec::new();
        for t in &self.typed {
            if t.ty == shape.gate_ty {
                all.extend(t.gate_up.of(shape.form.activation).iter());
            }
            if t.ty == shape.down_ty {
                all.extend(t.down.iter());
            }
        }
        self.quantized.prepare(&[GgmlType::F32])?;
        crate::module::make_all(&self.device, &all)
    }

    /// The most times a workgroup polls for a missing expert or the host's sums
    /// ([`EXPERT_DEFAULT_POLLS`] unless [`ExpertKernels::with_max_polls`] said otherwise).
    pub fn max_polls(&self) -> u32 {
        self.max_polls
    }

    /// These kernels with another bound on the polls of the wait for a missing expert: for a
    /// route that can write the slot table or the host share while a kernel runs (a mapped BAR,
    /// a second queue; none is measured to work yet), where CUDA's [`EXPERT_MAX_POLLS`] may fit.
    pub fn with_max_polls(&self, polls: u32) -> Self {
        Self { max_polls: polls, ..self.clone() }
    }

    /// How the kernels run layers of `shape` on this device: what [`ExpertKernels::measure`]
    /// or [`ExpertKernels::keep_choice`] chose, else [`ExpertChoice::DEFAULT`]
    /// (`ares_cuda::ExpertKernels::choice`). Every choice runs the one form of the kernels.
    pub fn choice(&self, shape: &ExpertShape) -> ExpertChoice {
        let choices = self.choices.lock().unwrap_or_else(|e| e.into_inner());
        choices.iter().find(|(s, _)| s == shape).map_or(ExpertChoice::DEFAULT, |(_, c)| *c)
    }

    /// Keeps `choice` for layers of `shape` (`ares_cuda::ExpertKernels::keep_choice`); it is
    /// what [`ExpertKernels::choice`] returns from now on, and the kernels run as before.
    pub fn keep_choice(&self, shape: &ExpertShape, choice: ExpertChoice) {
        let mut choices = self.choices.lock().unwrap_or_else(|e| e.into_inner());
        choices.retain(|(s, _)| s != shape);
        choices.push((*shape, choice));
    }

    /// `ares_cuda::ExpertKernels::measure`: there is one form of the kernels per type, so
    /// nothing is probed, and the choice is the default, marked as measured, as CUDA's for a
    /// shape whose types have one kernel each. Refused for a shape the kernels cannot run.
    pub fn measure(
        &self,
        shape: &ExpertShape,
        _samples: &[ExpertSample<'_>],
    ) -> Result<ExpertChoice> {
        let known = self.choice(shape);
        if known.measured {
            return Ok(known);
        }
        shape.check()?;
        let choice = ExpertChoice { measured: true, ..ExpertChoice::DEFAULT };
        self.keep_choice(shape, choice);
        Ok(choice)
    }

    /// The order in which [`ExpertKernels::experts`] stores the hidden values of a pair in its
    /// scratch (`ares_cuda::hidden_position`): always the order of the values here.
    pub fn hidden_order(&self, _shape: &ExpertShape) -> u32 {
        0
    }

    fn grid(&self, groups: u32) -> [u32; 3] {
        grid_1d(groups, self.device.physical().max_work_group_count[0])
    }

    /// One launch of the router's selection.
    ///
    /// # Safety
    ///
    /// The addresses must be what the shader's `mode` reads and writes.
    unsafe fn launch_route(
        &self,
        stream: &Stream,
        shape: &ExpertShape,
        args: RouteArgs,
        prune: Option<(&Prune, &PruneLayer)>,
        grid: u32,
    ) -> Result<()> {
        let (cached, near, near_count, rule, mode, from_rank, below, closeness) = match prune {
            None => (DevicePtr::NULL, args.second_bias, 0, 0, 0, 0, f32::MAX, 0),
            Some((prune, layer)) => (
                layer.cached,
                layer.near,
                layer.near_count,
                match prune.rule {
                    PruneRule::Skip => 1,
                    PruneRule::Router => 2,
                    PruneRule::Similar => 3,
                },
                match prune.weights {
                    PruneWeights::Keep => 0,
                    PruneWeights::Renormalise => 1,
                    PruneWeights::Scaled => 2,
                },
                prune.from_rank,
                if prune.below_weight.is_finite() { prune.below_weight } else { f32::MAX },
                u32::from(closeness_code(prune.min_closeness)),
            ),
        };
        check_alignment("router bias", args.bias, 4)?;
        let router = &shape.form.router;
        let launch = Args::new()
            .ptr(args.logits)
            .ptr(args.slot_of)
            .ptr(args.record)
            .ptr(cached)
            .ptr(near)
            .ptr(args.bias)
            .u32(args.mode)
            .u32(shape.n_experts)
            .u32(shape.top_k)
            .u32(args.n_rows)
            .u32(args.row0)
            .u32(args.record_rows)
            .u32(args.token)
            .u32(rule)
            .u32(mode)
            .u32(from_rank)
            .f32(below)
            .u32(closeness)
            .u32(near_count)
            .u32(router.score_code())
            .u32(router.bias_on_logit())
            .f32(router.scale)
            .f32(router.floor);
        // SAFETY: the argument list matches expert_route.comp; the ranges are the caller's.
        unsafe { self.route.launch(stream, [grid, 1, 1], launch) }
    }

    /// Routes `n_rows` rows (1 to [`MAX_BATCH`]) through a router: the logits of every expert
    /// ([`ExpertKernels::logits`]), then the picks ([`ExpertKernels::select`]), into the route
    /// record at `record` with `token` in its header.
    ///
    /// # Safety
    ///
    /// Those of [`ExpertKernels::logits`] and [`ExpertKernels::select`].
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn route(
        &self,
        stream: &Stream,
        shape: &ExpertShape,
        router: DevicePtr,
        bias: Option<DevicePtr>,
        act: DevicePtr,
        logits: DevicePtr,
        slot_table: DevicePtr,
        record: DevicePtr,
        n_rows: u32,
        token: u32,
    ) -> Result<()> {
        // SAFETY: the caller's guarantees are those of the two functions.
        unsafe {
            self.logits(stream, shape, router, act, logits, n_rows)?;
            self.select(stream, shape, logits, bias, slot_table, record, n_rows, token)
        }
    }

    /// [`ExpertKernels::route`] with pruning: the same picks and weights go into the record (the
    /// router's), and the groups, which are what the expert kernels compute, follow `prune` for
    /// the picks whose expert `layer.cached` says only the file holds.
    ///
    /// # Safety
    ///
    /// Those of [`ExpertKernels::route`], and `layer.cached` must address `n_experts` bytes and
    /// `layer.near`, for [`PruneRule::Similar`], `n_experts * near_count` entries, alive until
    /// the launches have run.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn route_pruned(
        &self,
        stream: &Stream,
        shape: &ExpertShape,
        router: DevicePtr,
        bias: Option<DevicePtr>,
        act: DevicePtr,
        logits: DevicePtr,
        slot_table: DevicePtr,
        record: DevicePtr,
        n_rows: u32,
        token: u32,
        prune: &Prune,
        layer: &PruneLayer,
    ) -> Result<()> {
        shape.check()?;
        check_rows(n_rows)?;
        check_alignment("router logits", logits, 4)?;
        check_alignment("slot table", slot_table, 4)?;
        check_alignment("route record", record, 4)?;
        check_alignment("pruning table", layer.near, 4)?;
        if prune.rule == PruneRule::Similar
            && (layer.near == DevicePtr::NULL || layer.near_count == 0)
        {
            return Err(Error::invalid(
                "expert pruning",
                "the rule of similar experts without a table",
            ));
        }
        // SAFETY: the caller's guarantees.
        unsafe {
            self.logits(stream, shape, router, act, logits, n_rows)?;
            let (mode, grid) = if n_rows == 1 { (0, 1) } else { (1, n_rows) };
            let args = RouteArgs {
                logits,
                slot_of: slot_table,
                record,
                mode,
                n_rows,
                row0: 0,
                record_rows: n_rows,
                token,
                bias: bias.unwrap_or(DevicePtr::NULL),
                second_bias: DevicePtr::NULL,
            };
            self.launch_route(stream, shape, args, Some((prune, layer)), grid)?;
            if n_rows > 1 {
                self.group(stream, shape, logits, slot_table, record, n_rows, token)?;
            }
        }
        Ok(())
    }

    /// The router's logits: `logits[b][e]` is row `e` of the router matrix times row `b` of the
    /// step, in f32 (the matrix is F32 and multiplies the unquantized activations: the F32
    /// decode kernel on the f32 copy behind the quantized ones).
    ///
    /// # Safety
    ///
    /// On the stream's device and alive until the launch has run: `router` must address the
    /// router matrix (F32, `n_experts` rows of `n_embd`, 16-byte aligned); `act` the rows'
    /// activations as `Kernels::quantize_activations` writes them for `n_embd` and `n_rows`
    /// (16-byte aligned); `logits` [`ExpertShape::logits_bytes`] bytes that overlap neither.
    pub unsafe fn logits(
        &self,
        stream: &Stream,
        shape: &ExpertShape,
        router: DevicePtr,
        act: DevicePtr,
        logits: DevicePtr,
        n_rows: u32,
    ) -> Result<()> {
        shape.check()?;
        check_rows(n_rows)?;
        check_alignment("router logits", logits, 4)?;
        let limit = self.device.physical().max_work_group_count[0];
        // SAFETY: the caller's guarantee is the F32 decode kernel's.
        unsafe {
            self.quantized.matvec(
                stream,
                GgmlType::F32,
                router.into(),
                act,
                logits,
                shape.router_width(),
                shape.n_experts,
                n_rows,
                limit,
            )
        }
    }

    /// Picks the experts of `n_rows` rows from their logits: each row's `top_k` experts with the
    /// largest choice (`RouterForm`; equal values: the lower index first), their weights, and the distinct experts with the rows that picked each and the slot the table has for
    /// them. A step of several rows overwrites `logits`.
    ///
    /// # Safety
    ///
    /// On the stream's device and alive until the launches have run: `logits` must address
    /// `n_rows` rows of `n_experts` f32; `bias`, if given, `n_experts` f32; `slot_table` `n_experts` i32; `record`
    /// [`ExpertShape::record_bytes`] bytes, 4-byte aligned, overlapping neither.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn select(
        &self,
        stream: &Stream,
        shape: &ExpertShape,
        logits: DevicePtr,
        bias: Option<DevicePtr>,
        slot_table: DevicePtr,
        record: DevicePtr,
        n_rows: u32,
        token: u32,
    ) -> Result<()> {
        shape.check()?;
        check_rows(n_rows)?;
        check_alignment("router logits", logits, 4)?;
        check_alignment("slot table", slot_table, 4)?;
        check_alignment("route record", record, 4)?;
        let args = RouteArgs {
            logits,
            slot_of: slot_table,
            record,
            mode: 0,
            n_rows,
            row0: 0,
            record_rows: n_rows,
            token,
            bias: bias.unwrap_or(DevicePtr::NULL),
            second_bias: DevicePtr::NULL,
        };
        if n_rows == 1 {
            // SAFETY: the caller's guarantees.
            return unsafe { self.launch_route(stream, shape, args, None, 1) };
        }
        // Several rows: a workgroup per row picks, then one makes the groups.
        // SAFETY: the caller's guarantees.
        unsafe {
            self.launch_route(stream, shape, RouteArgs { mode: 1, ..args }, None, n_rows)?;
            self.group(stream, shape, logits, slot_table, record, n_rows, token)
        }
    }

    /// The groups and the header of the record of a step whose rows were picked into `logits`.
    ///
    /// # Safety
    ///
    /// Those of [`ExpertKernels::select`].
    #[allow(clippy::too_many_arguments)]
    unsafe fn group(
        &self,
        stream: &Stream,
        shape: &ExpertShape,
        logits: DevicePtr,
        slot_table: DevicePtr,
        record: DevicePtr,
        n_rows: u32,
        token: u32,
    ) -> Result<()> {
        let args = RouteArgs {
            logits,
            slot_of: slot_table,
            record,
            mode: 2,
            n_rows,
            row0: 0,
            record_rows: n_rows,
            token,
            bias: DevicePtr::NULL,
            second_bias: DevicePtr::NULL,
        };
        // SAFETY: the caller's guarantees.
        unsafe { self.launch_route(stream, shape, args, None, 1) }
    }

    /// Predicts what the routers `routers` of later layers (one or two, F32 like a layer's own,
    /// of the layers of `shape`) will pick for the `n_rows` rows of `act`: per router the
    /// experts that some row would pick among its `top_k`, by their best rank over the rows,
    /// then by number. A list per router is written at `lists`, `list_bytes` apart
    /// ([`ExpertShape::predict_list_bytes`], read with [`PredictedList`]), headed by `token`.
    ///
    /// # Safety
    ///
    /// On the stream's device and alive until the launches have run: `routers` as the router of
    /// [`ExpertKernels::logits`]; `act` the activations of `n_rows` rows as
    /// `Kernels::quantize_activations` writes them; `logits` `routers.len()` times
    /// [`ExpertShape::logits_bytes`] bytes; `lists` `routers.len() * list_bytes` bytes, 4-byte
    /// aligned. The outputs overlap neither each other nor the inputs.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn predict(
        &self,
        stream: &Stream,
        shape: &ExpertShape,
        routers: &[(DevicePtr, Option<DevicePtr>)],
        act: DevicePtr,
        logits: DevicePtr,
        lists: DevicePtr,
        list_bytes: u64,
        n_rows: u32,
        token: u32,
    ) -> Result<()> {
        shape.check()?;
        check_rows(n_rows)?;
        if routers.is_empty() || routers.len() > 2 {
            return Err(Error::invalid(
                "expert prediction",
                format!("{} routers; a prediction takes one or two", routers.len()),
            ));
        }
        if list_bytes < shape.predict_list_bytes(n_rows) || !list_bytes.is_multiple_of(4) {
            return Err(Error::invalid(
                "expert prediction",
                format!("lists of {list_bytes} bytes for {n_rows} rows"),
            ));
        }
        check_alignment("predicted experts", lists, 4)?;
        for (i, (router, _)) in routers.iter().enumerate() {
            let out = logits.offset(i as u64 * shape.logits_bytes(n_rows));
            // SAFETY: the caller's guarantee, for each router's share of `logits`.
            unsafe { self.logits(stream, shape, *router, act, out, n_rows)? };
        }
        let bias = |i: usize| routers.get(i).and_then(|r| r.1).unwrap_or(DevicePtr::NULL);
        check_alignment("router bias", bias(1), 4)?;
        let args = RouteArgs {
            logits,
            slot_of: DevicePtr::NULL,
            record: lists,
            mode: 3,
            n_rows,
            row0: 0,
            record_rows: (list_bytes / 4) as u32,
            token,
            bias: bias(0),
            second_bias: bias(1),
        };
        // SAFETY: the caller's guarantees.
        unsafe { self.launch_route(stream, shape, args, None, routers.len() as u32) }
    }

    /// Writes a byte per expert of a layer into `present`: 1 where `slot_table` names a slot,
    /// 0 where it has none. A drafter's layer routes with it as the pruning's bytes
    /// ([`ExpertKernels::route_pruned`] with [`PruneRule::Skip`]), as on CUDA.
    ///
    /// # Safety
    ///
    /// On the stream's device and alive until the launch has run: `slot_table` the layer's
    /// `n_experts` entries (4-byte aligned), `present` `n_experts` bytes.
    pub unsafe fn present(
        &self,
        stream: &Stream,
        slot_table: DevicePtr,
        present: DevicePtr,
        n_experts: u32,
    ) -> Result<()> {
        check_alignment("slot table", slot_table, 4)?;
        if n_experts == 0 {
            return Ok(());
        }
        let args = Args::new().ptr(slot_table).ptr(present).u32(0).u32(n_experts).u32(n_experts);
        // SAFETY: the argument list matches expert_drafter.comp; the ranges are the caller's.
        unsafe { self.drafter.launch(stream, self.grid(n_experts.div_ceil(256)), args) }
    }

    /// Adds the router's picks of the record at `record` (for `n_rows` rows) to `counts`, a u32
    /// per expert: whether pruning left them out or not, as the router made them.
    ///
    /// # Safety
    ///
    /// On the stream's device and alive until the launch has run: `record` a route record of
    /// `n_rows` rows of `shape` (4-byte aligned) that the router has written before on the
    /// stream, `counts` `shape.n_experts` u32 (4-byte aligned).
    pub unsafe fn count_picks(
        &self,
        stream: &Stream,
        shape: &ExpertShape,
        record: DevicePtr,
        counts: DevicePtr,
        n_rows: u32,
    ) -> Result<()> {
        shape.check()?;
        check_rows(n_rows)?;
        check_alignment("route record", record, 4)?;
        check_alignment("pick counts", counts, 4)?;
        let cap = shape.top_k * n_rows;
        let args = Args::new().ptr(record).ptr(counts).u32(1).u32(cap).u32(shape.n_experts);
        // SAFETY: the argument list matches expert_drafter.comp; the ranges are the caller's.
        unsafe { self.drafter.launch(stream, self.grid(cap.div_ceil(256)), args) }
    }

    /// The router's logits for any number of rows, from activations in the layout of
    /// `Kernels::quantize_activation_rows` for `n_rows` rows: the F32 kernel on the f32 copy,
    /// in launches of [`MAX_BATCH`] rows. `logits[b][e]` is as [`ExpertKernels::logits`] gives
    /// it.
    ///
    /// # Safety
    ///
    /// Those of [`ExpertKernels::logits`], with `act` the layout of `n_rows` rows and `logits`
    /// [`ExpertShape::logits_bytes`] of `n_rows`.
    pub unsafe fn logits_rows(
        &self,
        stream: &Stream,
        shape: &ExpertShape,
        router: DevicePtr,
        act: DevicePtr,
        logits: DevicePtr,
        n_rows: u32,
    ) -> Result<()> {
        shape.check()?;
        let row_bytes = 4 * u64::from(shape.router_width());
        if n_rows == 0 || u64::from(n_rows) * u64::from(shape.router_width()) >= 1 << 32 {
            return Err(Error::invalid(
                "expert kernels",
                format!("{n_rows} rows of {} values", shape.router_width()),
            ));
        }
        let f32_at = |rows: u32| {
            ares_quant::act::Layout::of(u64::from(shape.router_width()) * u64::from(rows)).values_at
        };
        let mut first = 0;
        while first < n_rows {
            let rows = (n_rows - first).min(MAX_BATCH);
            // A launch of `rows` rows finds its f32 values `f32_at(rows)` bytes behind its
            // pointer; those are the chunk's own rows of the caller's buffer.
            let chunk = act.offset(f32_at(n_rows) + row_bytes * u64::from(first) - f32_at(rows));
            let out = logits.offset(4 * u64::from(first) * u64::from(shape.n_experts));
            // SAFETY: the chunk's rows are inside the caller's buffers.
            unsafe { self.logits(stream, shape, router, chunk, out, rows)? };
            first += rows;
        }
        Ok(())
    }

    /// Picks the experts of any number of rows from their logits into `record` in the form the
    /// many-row kernels read: a header of 16 bytes, `n_rows * top_k` ids (`u32`), then as many
    /// weights (`f32`). The header and the groups are not written. `logits` is overwritten.
    ///
    /// # Safety
    ///
    /// `logits` must address `n_rows` rows of `n_experts` f32, `bias`, if given, `n_experts` f32 and `record`
    /// `16 + 8 * n_rows * top_k` bytes, 4-byte aligned, on the stream's device, overlapping
    /// neither, alive until the launch has run.
    pub unsafe fn pick_rows(
        &self,
        stream: &Stream,
        shape: &ExpertShape,
        logits: DevicePtr,
        bias: Option<DevicePtr>,
        record: DevicePtr,
        n_rows: u32,
    ) -> Result<()> {
        // SAFETY: the caller's guarantee, for a record of the step's rows.
        unsafe { self.pick_rows_into(stream, shape, logits, bias, record, n_rows, 0, n_rows) }
    }

    /// [`ExpertKernels::pick_rows`] into a record of `record_rows` rows, of which the `n_rows`
    /// rows of `logits` are the rows from `row0` on.
    ///
    /// # Safety
    ///
    /// `logits` must address `n_rows` rows of `n_experts` f32, `bias`, if given, `n_experts` f32 and `record`
    /// `16 + 8 * record_rows * top_k` bytes, 4-byte aligned, on the stream's device, overlapping
    /// neither, alive until the launch has run.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn pick_rows_into(
        &self,
        stream: &Stream,
        shape: &ExpertShape,
        logits: DevicePtr,
        bias: Option<DevicePtr>,
        record: DevicePtr,
        n_rows: u32,
        row0: u32,
        record_rows: u32,
    ) -> Result<()> {
        shape.check()?;
        if n_rows == 0 {
            return Err(Error::invalid("expert kernels", "a pick of no rows"));
        }
        if row0.checked_add(n_rows).is_none_or(|end| end > record_rows) {
            return Err(Error::invalid(
                "expert kernels",
                format!("rows {row0}..+{n_rows} of a record of {record_rows} rows"),
            ));
        }
        check_alignment("router logits", logits, 4)?;
        check_alignment("route record", record, 4)?;
        let limit = self.device.physical().max_work_group_count[0];
        let mut first = 0;
        while first < n_rows {
            // One launch takes at most as many workgroups as a dispatch's x dimension.
            let rows = (n_rows - first).min(limit);
            let args = RouteArgs {
                logits: logits.offset(4 * u64::from(first) * u64::from(shape.n_experts)),
                slot_of: DevicePtr::NULL,
                record,
                mode: 1,
                n_rows: rows,
                row0: row0 + first,
                record_rows,
                token: 0,
                bias: bias.unwrap_or(DevicePtr::NULL),
                second_bias: DevicePtr::NULL,
            };
            // SAFETY: the caller's guarantees.
            unsafe { self.launch_route(stream, shape, args, None, rows)? };
            first += rows;
        }
        Ok(())
    }

    /// Computes the experts a route record names for the rows it was routed from and adds, for
    /// every row, the sum of its experts' outputs times their weights to the row's `n_embd`
    /// values at `out`.
    ///
    /// `groups` is the number of distinct experts in the record when the host knows it; `None`
    /// launches for the most a step of `n_rows` rows can have, and the surplus workgroups return
    /// at once.
    ///
    /// An expert of the record whose table entry is -1 is waited for on the device until the
    /// entry is written or, with a `host` share, until the host has claimed its group there (at
    /// most [`ExpertKernels::max_polls`] polls; see the module docs for what such a wait can
    /// see on Vulkan). If any group was claimed, the down kernel waits for the host's sums and
    /// adds them to `out` ([`HostShare`]).
    ///
    /// `far` is CUDA's table of experts read where they lie in RAM (`ares_cuda::FarExpert`,
    /// #219); Vulkan reads none there yet (#214) and refuses one.
    ///
    /// # Safety
    ///
    /// On the stream's device and alive until the launches have run: `pool` must address the
    /// layer's slots, [`ExpertShape::slot_bytes`] apart and 16-byte aligned, each expert's
    /// matrices at the offsets the shape gives; `slot_table` `n_experts` i32 whose entries name
    /// slots of the pool that hold the expert (or are negative); `record` the record that
    /// [`ExpertKernels::route`] wrote for these rows and this table; `act` the same
    /// activations; `hidden` [`ExpertShape::hidden_bytes`] bytes of scratch, 16-byte aligned;
    /// `out` `n_rows * n_embd` f32; `host`, if given, [`ExpertShape::host_share_bytes`] bytes,
    /// 16-byte aligned, that only change by the rules of [`HostShare`]. `hidden` and `out` must
    /// not overlap anything else named here.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn experts(
        &self,
        stream: &Stream,
        shape: &ExpertShape,
        pool: DevicePtr,
        slot_table: impl Into<ExpertTable>,
        far: Option<DevicePtr>,
        record: DevicePtr,
        act: DevicePtr,
        hidden: DevicePtr,
        out: DevicePtr,
        host: Option<DevicePtr>,
        n_rows: u32,
        groups: Option<u32>,
    ) -> Result<()> {
        let slot_table = slot_table.into();
        shape.check()?;
        check_rows(n_rows)?;
        if far.is_some() {
            return Err(Error::invalid("expert kernels", "Vulkan reads no experts in RAM"));
        }
        let host = host.unwrap_or(DevicePtr::NULL);
        check_alignment("host share", host, 16)?;
        let geometry = || Error::invalid("expert shape", "sizes overflow");
        let stride = shape.slot_bytes().ok_or_else(geometry)?;
        let up_offset =
            u32::try_from(shape.up_offset().ok_or_else(geometry)?).map_err(|_| geometry())?;
        let down_offset =
            u32::try_from(shape.down_offset().ok_or_else(geometry)?).map_err(|_| geometry())?;
        let rows = EXPERT_ROWS.iter().position(|r| n_rows <= *r).unwrap_or(EXPERT_ROWS.len() - 1);
        let kernels = |ty: GgmlType| {
            self.typed
                .iter()
                .find(|t| t.ty == ty)
                .ok_or_else(|| Error::invalid("expert shape", format!("no expert kernel for {ty}")))
        };
        let gate_up = kernels(shape.gate_ty)?.gate_up.of(shape.form.activation)[rows].get()?;
        let down = kernels(shape.down_ty)?.down[rows].get()?;
        check_alignment("expert pool", pool, 16)?;
        check_alignment("slot table", slot_table.at, 4)?;
        check_alignment("route record", record, 4)?;
        check_alignment("activations", act, 16)?;
        check_alignment("hidden scratch", hidden, 16)?;
        check_alignment("expert output", out, 4)?;
        let cap = shape.top_k * n_rows;
        let groups = groups.unwrap_or(cap).min(cap);
        if groups == 0 {
            return Ok(());
        }
        let hidden_scales = hidden.offset(shape.hidden_scales_offset(n_rows));
        let tables = self.quantized.tables();
        let (act_form, clamp) = shape.form.activation.code();

        let args = Args::new()
            .ptr(pool)
            .u64(stride)
            .ptr(slot_table.at)
            .ptr(record)
            .ptr(act)
            .ptr(hidden)
            .ptr(hidden_scales)
            .ptr(host)
            .ptr(tables)
            .u32(up_offset)
            .u32(shape.n_embd)
            .u32(shape.n_ff)
            .u32(n_rows)
            .u32(shape.top_k)
            .u32(self.max_polls)
            .ptr(slot_table.factors)
            .u32(act_form)
            .f32(clamp);
        let tiles = shape.pair_rows() / GATE_UP_VALUES;
        // SAFETY: the argument list matches the gate and up kernels of expert_ffn.glsl; the
        // ranges are the caller's guarantee.
        unsafe { gate_up.launch(stream, [tiles, groups, 1], args)? };

        let args = Args::new()
            .ptr(pool)
            .u64(stride)
            .ptr(slot_table.at)
            .ptr(record)
            .ptr(hidden)
            .ptr(hidden_scales)
            .ptr(out)
            .ptr(host)
            .ptr(tables)
            .u32(down_offset)
            .u32(shape.n_ff)
            .u32(shape.n_embd)
            .u32(n_rows)
            .u32(shape.top_k)
            .u32(self.max_polls)
            .ptr(slot_table.factors);
        let blocks = shape.n_embd.div_ceil(DOWN_ROWS_PER_GROUP * down.warps_in_32());
        // SAFETY: the argument list matches the down kernels of expert_ffn.glsl.
        unsafe { down.launch(stream, self.grid(blocks), args) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn shape(gate_ty: GgmlType, down_ty: GgmlType) -> ExpertShape {
        ExpertShape {
            n_embd: 2560,
            n_ff: 640,
            n_experts: 512,
            top_k: 10,
            gate_ty,
            down_ty,
            form: ExpertForm::PLAIN,
        }
    }

    #[test]
    fn a_slot_holds_the_three_matrices_on_16_bytes() {
        let s = shape(GgmlType::IQ2_XXS, GgmlType::Q2_0);
        let gate = s.pair_bytes().unwrap();
        assert_eq!(gate, 640 * 2560 / 256 * 66);
        assert_eq!(s.up_offset().unwrap(), gate.next_multiple_of(16));
        assert!(s.down_offset().unwrap() >= s.up_offset().unwrap() + gate);
        assert!(s.slot_bytes().unwrap().is_multiple_of(16));
        // The record: a header, ids and weights, and a group of 48 bytes per pair.
        assert_eq!(s.record_bytes(8), 16 + 80 * (8 + 48));
        assert_eq!(s.hidden_bytes(1), 6400 + 10 * 20 * 8);
    }

    #[test]
    fn shapes_the_kernels_cannot_take_are_refused_by_name() {
        assert!(shape(GgmlType::Q4_K, GgmlType::Q8_0).check().is_ok());
        // The 35B's experts are 512 wide, which K-quants divide; Flash-Next's 640 is not.
        assert!(ExpertShape { n_ff: 512, ..shape(GgmlType::Q4_K, GgmlType::Q6_K) }.check().is_ok());
        assert!(shape(GgmlType::Q4_K, GgmlType::Q6_K).check().is_err());
        let bad = ExpertShape { n_embd: 2560 + 32, ..shape(GgmlType::Q4_K, GgmlType::Q8_0) };
        assert!(bad.check().unwrap_err().to_string().contains("whole blocks of q4_K"));
        let many = ExpertShape { n_experts: 2048, ..shape(GgmlType::Q8_0, GgmlType::Q8_0) };
        assert!(many.check().is_err());
        let picks = ExpertShape { top_k: 17, ..shape(GgmlType::Q8_0, GgmlType::Q8_0) };
        assert!(picks.check().is_err());
        let not_weight =
            ExpertShape { gate_ty: GgmlType::I32, ..shape(GgmlType::Q8_0, GgmlType::Q8_0) };
        assert!(not_weight.check().is_err());
    }

    #[test]
    fn every_weight_type_has_its_two_kernels_for_every_number_of_rows() {
        let types: Vec<GgmlType> = ExpertShape::types().collect();
        assert_eq!(types.len(), 28);
        for ty in types {
            for role in ["gate_up", "down"] {
                let variants = weights::variants(&format!("expert_{role}_{}", ty.name())).unwrap();
                assert_eq!(variants.len(), EXPERT_ROWS.len(), "{role} of {ty}");
            }
        }
    }

    #[test]
    fn a_route_record_reads_back_what_the_kernels_write() {
        let (k, rows) = (2u32, 2u32);
        let s = ExpertShape { n_experts: 8, top_k: k, ..shape(GgmlType::Q8_0, GgmlType::Q8_0) };
        let mut bytes = vec![0u8; s.record_bytes(rows) as usize];
        let put = |bytes: &mut [u8], at: usize, v: u32| {
            bytes[at..at + 4].copy_from_slice(&v.to_le_bytes())
        };
        put(&mut bytes, 0, 9);
        put(&mut bytes, 4, 1);
        put(&mut bytes, 8, 1);
        put(&mut bytes, 12, k * rows);
        put(&mut bytes, 16, 3);
        put(&mut bytes, 16 + 4 * 4, 0.75f32.to_bits());
        let group = 16 + 8 * 4;
        put(&mut bytes, group, 3);
        put(&mut bytes, group + 4, u32::MAX);
        put(&mut bytes, group + 8, 0b01);
        put(&mut bytes, group + 16, 0.75f32.to_bits());
        let record = RouteRecord::parse(&bytes, k, rows).unwrap();
        assert_eq!((record.token(), record.n_groups(), record.n_missing()), (9, 1, 1));
        assert_eq!(record.ids(0).next(), Some(3));
        assert_eq!(record.weights(0).next(), Some(0.75));
        let g = record.groups().next().unwrap();
        assert_eq!((g.expert, g.slot, g.rows, g.weight[0]), (3, None, 1, 0.75));
        assert!(RouteRecord::parse(&bytes, k, rows + 1).is_none());
    }
}
