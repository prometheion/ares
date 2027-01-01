//! The mixture of experts on a device: the router of a layer and its routed
//! experts for the rows of a decode step (`kernels/experts.cu`).
//!
//! A layer's experts are not all on the device. Those that are sit in
//! **slots** of a pool, each expert's three matrices one behind the other in
//! the file's quantized bytes ([`ExpertShape`] says where), and a **slot
//! table** per layer maps an expert to its slot or to -1. The kernels find
//! every expert through that table:
//!
//! - [`ExpertKernels::route`] computes the router's logits for the rows,
//!   picks each row's experts and writes the layer's **route record**: the
//!   picks and weights per row and the list of distinct experts with the rows
//!   that picked each ([`RouteRecord`] reads a copy of it on the host).
//! - [`ExpertKernels::experts`] computes the picked experts, each one's
//!   weights read once for all its rows, and adds the weighted sum to the
//!   rows' outputs.
//!
//! An expert's matrices are stored in any weight type a model file has
//! ([`ExpertShape::types`]): gate and up of a layer share one type, down has
//! its own, and both families of kernels have one per type and role. What a
//! shape must have is rows of whole blocks of its types
//! ([`ExpertShape::check`], and [`ExpertShape::check_rows`] for the many-row
//! kernels).
//!
//! An expert that was picked and has no slot when its kernels run is waited
//! for **on the device**: the thread blocks of that expert poll its table
//! entry until the host has uploaded the expert and written the entry, while
//! the blocks of the other experts compute. A step can therefore be enqueued
//! whole, across all layers, without the host knowing which experts it will
//! need; the host follows the copies of the route records and repairs what is
//! missing. The rules for changing the table under running kernels are in
//! `kernels/expert_layout.cuh`.
//!
//! The host may repair a miss in a second way: it computes the expert on the
//! CPU. A layer then has a **host share** on the device ([`HostShare`] says
//! how it is laid out): the host marks the groups of the record it computes,
//! the kernels leave them out, and the down kernel adds the host's sums to
//! the rows' outputs, waiting for them on the device. A layer whose experts
//! are all in slots never reads its share.
//!
//! Those kernels take at most [`MAX_BATCH`] rows. [`ExpertRowKernels`], further down,
//! takes as many as there is memory for, for prompts and windows of drafts: a plan sorts
//! the rows' picks by expert on the device and tensor-core kernels read each expert once
//! for all the rows that picked it, from an address the caller gives for the expert (a
//! slot, transit memory).

use std::sync::{Arc, Mutex};

use ares_core::{Activation, ExpertForm, GgmlType};

use crate::device::Device;
use crate::error::{Error, Result, check_align, invalid};
use crate::kernels::types::{self, TYPES, TypeInfo};
use crate::kernels::{MAX_BATCH, MMVQ_ROWS_PER_BLOCK, MMVQ_THREADS};
use crate::memory::{DevicePtr, ExpertTable};
use crate::module::{Args, Function, Image, Module, image};
use crate::stream::Stream;

mod measure;
mod tiles;

pub use measure::{ExpertSample, InRamPrice};
pub use tiles::{RowsChoice, RowsForm, RowsSection};

/// The kernels of the mixture of experts as a fat binary (`build.rs`).
static IMAGE: Image = image!("experts");

/// Warps of a block of the down kernel of Q2_0 (`ARES_EXPERT_FIELDS_WARPS` in
/// `kernels/expert_down_q2.cuh`).
const FIELDS_WARPS: u32 = 4;

/// Output rows a lane of the down kernel of Q2_0 takes, for its kernels of up to 1, 2, 4 and 8
/// rows (`kernels/experts.cu`): 3 for 8 rows, where a block's weights are multiplied with
/// more hidden values, 2 below. Measured 2026-11-29 on the RTX 3060, RTX 4070 and RTX 4060 Ti
/// (both tested classes) on Flash-Next's layers: against 2 at 8 rows, 0.7 to 4 % faster when the
/// rows share their experts and at most 0.7 % slower when they do not.
const FIELDS_ROWS: [u32; 4] = [2, 2, 2, 3];

/// The gate and up types whose decode kernels are the whole-row form (`kernels/expert_ffn.cuh`,
/// `ares_expert_gate_up_whole_rows`): a group of lanes takes a whole row. Measured 2026-11-29
/// on Flash-Next's layers (2560 x 640) on the RTX 3060, RTX 4070 and RTX 4060 Ti (both tested
/// classes), 1 to 8 rows: IQ2_XXS and IQ1_M 1 to 25 % faster at 2 to 8 rows on all three and 1.5
/// to 12 % at one row, except IQ2_XXS at one row with all 10 experts on the RTX 4070 (0.8 %
/// slower; 17 to 20 % faster with the 4 to 6 experts that card computes of a layer in the
/// model). IQ2_S, Q4_K and Q5_K were slower at one row, so they keep the plain form.
const WHOLE_ROW_GATE_UP: [GgmlType; 2] = [GgmlType::IQ2_XXS, GgmlType::IQ1_M];

/// The gate and up types of the plain form that have its second shape (`ares_expert_gate_up_w4_*`
/// in `kernels/experts.cu`: 4 warps a block, each 8 values two at a time, the same bits as the
/// first): the types of the Flash-Next files that take the plain form. Which shape runs for each
/// number of rows is measured on the device ([`ExpertKernels::measure`]).
const GATE_UP_SHAPED: [GgmlType; 3] = [GgmlType::IQ2_S, GgmlType::Q4_K, GgmlType::Q5_K];

/// The down types that have a kernel in rows (`ares_expert_down_rows_*`: a warp takes 4 output
/// rows whole, 2 warps a block): those of blocks of 32 values in the UD files. It gives the bits
/// of the template's kernel; which of the two runs for each number of rows is measured
/// ([`ExpertKernels::measure`]).
const DOWN_IN_ROWS: [GgmlType; 2] = [GgmlType::Q5_1, GgmlType::Q8_0];

/// Threads of a block of the second shape of gate and up, and output rows of a block of the
/// kernel in rows.
const GATE_UP_W4_THREADS: u32 = 128;
const DOWN_ROWS_THREADS: u32 = 64;
const DOWN_ROWS_PER_BLOCK: u32 = 8;

/// How the decode kernels of the experts run the layers of one shape on one device
/// ([`ExpertKernels::measure`]). Every choice gives the same bits: the two shapes of gate and up
/// give the same hidden values, and the two down kernels the same sums.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ExpertChoice {
    /// For steps of up to 1, 2, 4 and 8 rows: whether gate and up take the second shape of the
    /// plain form.
    pub gate_up_w4: [bool; 4],
    /// For steps of up to 1, 2, 4 and 8 rows: whether down takes the kernel in rows.
    pub down_rows: [bool; 4],
    /// Whether this was measured on the device; otherwise the kernels of the first shape and of
    /// the template run.
    pub measured: bool,
    /// What the probe measured, microseconds a layer, for 1, 2, 4 and 8 rows: gate and up in
    /// the first and the second shape, and the layer's experts whole (gate and up in the first
    /// shape) with down in the template's kernel and in rows; 0 where nothing was measured (a
    /// type without the other kernel).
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

/// The order in which the decode kernels store a pair's hidden values
/// (`ares_hidden_position` in `kernels/expert_layout.cuh`): the value `j` of every group of
/// 32 is at [`hidden_position`]`(order, j)` of the group.
pub fn hidden_position(order: u32, j: u32) -> u32 {
    if order == 0 { j } else { (j & 16) | ((j & 3) << 2) | ((j >> 2) & 3) }
}

/// Warps of a block of the router's logits, a warp per expert (`ARES_ROUTER_WARPS` in
/// `kernels/expert_layout.cuh`).
const ROUTER_WARPS: u32 = 2;

/// The most experts a layer may have (`ARES_EXPERT_MAX_EXPERTS`).
pub const EXPERT_MAX_EXPERTS: u32 = 1024;

/// The most experts the router picks per row (`ARES_EXPERT_MAX_K`).
pub const EXPERT_MAX_K: u32 = 16;

/// The values of a row that an activation scale covers: a row of an expert's matrix is
/// whole groups of them, whatever the type's own block.
const ACT_GROUP: u32 = 32;

/// The host share of a layer (`AresHostShare` in
/// `kernels/expert_layout.cuh`): where the host writes which groups of a
/// record it computes on the CPU, and their sums.
///
/// The share is `claim[HostShare::MAX_GROUPS]` (`u32`), a `done` word, and
/// from [`HostShare::SUM_OFFSET`] on the sums: `n_rows` rows of `n_embd`
/// `f32`, row `b`'s the sum over the claimed experts it picked of weight
/// times expert output. For the record with token `t`:
///
/// 1. the host writes [`HostShare::mark`]`(t)` into `claim[g]` of every
///    group `g` it computes: the kernels that waited for those experts stop
///    waiting and leave them out;
/// 2. it writes the sums, and after them the same mark into `done`: the
///    down kernel, which waits for that, adds the sums.
///
/// The rules the kernels rely on: a missing expert of the running step gets
/// a table entry or a claim, never both; the sums are on the device before
/// `done` is marked; and two records that use a share one after the other
/// have different tokens.
#[derive(Clone, Copy, Debug)]
pub struct HostShare;

impl HostShare {
    /// The most groups a record has (`ARES_HOST_MAX_GROUPS`).
    pub const MAX_GROUPS: u32 = 128;
    /// Byte offset of the `done` word.
    pub const DONE_OFFSET: u64 = 4 * Self::MAX_GROUPS as u64;
    /// Byte offset of the sums (`ARES_HOST_SUM_OFFSET`).
    pub const SUM_OFFSET: u64 = Self::DONE_OFFSET + 16;

    /// What marks a claim or the sums as those of the record with `token`.
    /// It is never 0 for a token below `u32::MAX`, so a zeroed share marks
    /// nothing.
    pub fn mark(token: u32) -> u32 {
        token.wrapping_add(1)
    }

    /// Byte offset of the claim word of group `group` of a record.
    pub fn claim_offset(group: u32) -> u64 {
        4 * u64::from(group)
    }
}

/// An expert of the RAM tier that the decode kernels read where it lies, over the link
/// (`AresFarExpert` of `kernels/expert_layout.cuh`, #219): a layer's table of these lies next
/// to its slot table, one record per expert, and names the addresses of the expert's three
/// matrices in page-locked host memory that is mapped for the device. A record is published by
/// writing `up` and `down` and then `gate` (a kernel that finds `gate` set reads the others), and
/// withdrawn by writing `gate` as 0 while no kernel of the layer runs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FarExpert {
    /// The device's addresses of gate, up and down; 0 for gate: not published.
    pub gate: u64,
    pub up: u64,
    pub down: u64,
}

impl FarExpert {
    /// Bytes of a record.
    pub const BYTES: u64 = 32;
    /// Byte offset of `gate`, the word that publishes a record.
    pub const GATE_OFFSET: u64 = 0;
    /// Byte offset of `up` and `down`, which go first.
    pub const REST_OFFSET: u64 = 8;

    /// The record as the device reads it.
    pub fn to_bytes(self) -> [u8; 32] {
        let mut out = [0; 32];
        out[0..8].copy_from_slice(&self.gate.to_le_bytes());
        out[8..16].copy_from_slice(&self.up.to_le_bytes());
        out[16..24].copy_from_slice(&self.down.to_le_bytes());
        out
    }
}

/// Bytes of the record's header and of one group (`AresRouteHeader`,
/// `AresExpertGroup`).
const HEADER_BYTES: usize = 16;
const GROUP_BYTES: usize = 48;

/// Threads of a block of the gate and up kernel, and the hidden values it
/// computes (`ARES_EXPERT_GU_WARPS`).
const GATE_UP_THREADS: u32 = 256;
const GATE_UP_VALUES: u32 = 32;

/// The routed experts of one layer: sizes, types, and how an expert lies in
/// its slot.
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
    /// The type of gate and up (a layer's two always agree).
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
    /// starts in a slot. The first starts at 0; each matrix starts on a multiple of 16 bytes.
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
        let cap = u64::from(self.top_k) * u64::from(n_rows);
        HEADER_BYTES as u64 + cap * (8 + GROUP_BYTES as u64)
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
    /// `n_rows` rows: the step's token, the number of experts and at most `top_k` per row,
    /// in words, rounded up to 64 bytes.
    pub fn predict_list_bytes(&self, n_rows: u32) -> u64 {
        (4 * (2 + u64::from(self.top_k) * u64::from(n_rows))).next_multiple_of(64)
    }

    /// Bytes of the scratch that holds the quantized hidden values of every
    /// (row, expert) pair of a step of `n_rows` rows.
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
        TYPES.iter().map(|t| t.ty)
    }

    /// Whether the kernels can compute a layer of this shape, and if not, why. Every
    /// weight type is taken, for gate and up and for down; what is refused is a width
    /// that is not whole blocks of the type or whole groups of 32 values (the activations
    /// and the hidden values are scaled per 32).
    pub fn check(&self) -> Result<()> {
        let what = "expert shape";
        for (matrix, ty) in [("gate and up", self.gate_ty), ("down", self.down_ty)] {
            if types::index(ty).is_none() {
                return Err(invalid(
                    what,
                    format!("{matrix} of type {ty}, which holds no weights"),
                ));
            }
        }
        if self.n_embd == 0
            || !self.n_embd.is_multiple_of(self.gate_ty.block_values())
            || !self.n_embd.is_multiple_of(ACT_GROUP)
        {
            return Err(invalid(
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
            return Err(invalid(
                what,
                format!(
                    "inner width {} is not whole blocks of {} and groups of {GATE_UP_VALUES}",
                    self.n_ff, self.down_ty
                ),
            ));
        }
        if self.n_experts == 0 || self.n_experts > EXPERT_MAX_EXPERTS {
            return Err(invalid(
                what,
                format!("{} experts; a layer has 1 to {EXPERT_MAX_EXPERTS}", self.n_experts),
            ));
        }
        if self.top_k == 0 || self.top_k > EXPERT_MAX_K || self.top_k > self.n_experts {
            return Err(invalid(
                what,
                format!(
                    "{} experts per row; the router picks 1 to {EXPERT_MAX_K}, at most all {}",
                    self.top_k, self.n_experts
                ),
            ));
        }
        // Each matrix of a pair of halves is whole groups of 32 hidden values.
        if !self.form.activation.has_gate() && !self.n_ff.is_multiple_of(2 * GATE_UP_VALUES) {
            return Err(invalid(
                what,
                format!(
                    "inner width {} without a gate is not whole groups of {}",
                    self.n_ff,
                    2 * GATE_UP_VALUES
                ),
            ));
        }
        if let Some(problem) = self.form.problem() {
            return Err(invalid(what, problem));
        }
        if self.router_width() == 0 || !self.router_width().is_multiple_of(ACT_GROUP) {
            return Err(invalid(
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
    /// The expert's slot when the router ran; `None` when it had none, which
    /// is what the host repairs.
    pub slot: Option<u32>,
    /// Bit `b` is set when row `b` of the step picked the expert.
    pub rows: u32,
    /// Row `b`'s renormalised weight for the expert (0 for rows not in `rows`).
    pub weight: [f32; MAX_BATCH as usize],
}

/// A route record as the host reads it: a copy of what
/// [`ExpertKernels::route`] wrote on the device.
#[derive(Clone, Copy, Debug)]
pub struct RouteRecord<'a> {
    bytes: &'a [u8],
    top_k: usize,
    n_rows: usize,
}

impl<'a> RouteRecord<'a> {
    /// Reads `bytes` as the record of a step of `n_rows` rows with `top_k`
    /// picks each. `None` when the bytes are too few or the header does not
    /// describe such a step.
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
/// ([`ExpertKernels::route_pruned`], `kernels/expert_router.cuh`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PruneRule {
    /// The pick is left out and contributes nothing.
    Skip,
    /// The router's best expert that is in a tier and that the row did not
    /// pick stands in for it.
    Router,
    /// The first of the pick's most similar experts ([`NearEntry`]) that is
    /// in a tier and that the row did not pick stands in for it; a pick
    /// without one stays.
    Similar,
}

/// The weights of what a pruned row computes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PruneWeights {
    /// Every untouched pick keeps the router's weight; a stand-in takes the
    /// weight of the pick it stands in for.
    Keep,
    /// Every computed expert gets its probability over the sum of the
    /// probabilities of the computed experts.
    Renormalise,
    /// As [`PruneWeights::Keep`], a stand-in's weight times the scale of its
    /// entry in the table of similar experts.
    Scaled,
}

/// The dial of the pruning: which picks a rule may touch. A pick is touched
/// when its expert is in no tier, its rank (0 the strongest) is `from_rank`
/// or more, its weight is below `below_weight`, and, for
/// [`PruneRule::Similar`], a stand-in has a closeness of `min_closeness` or
/// more.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Prune {
    pub rule: PruneRule,
    pub weights: PruneWeights,
    pub from_rank: u32,
    pub below_weight: f32,
    pub min_closeness: f32,
}

impl Prune {
    /// `rule` for the picks from rank `from_rank` on (0 the strongest), with
    /// the weights the rule is measured best with: the router's kept for
    /// skip and similar, renormalised for the router's own stand-ins.
    pub fn new(rule: PruneRule, from_rank: u32) -> Self {
        let weights = match rule {
            PruneRule::Router => PruneWeights::Renormalise,
            PruneRule::Skip | PruneRule::Similar => PruneWeights::Keep,
        };
        Self { rule, weights, from_rank, below_weight: f32::INFINITY, min_closeness: 0.0 }
    }
}

/// One entry of an expert's list of most similar experts, as the router's
/// pruning reads it (`AresNear`): 8 bytes.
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
    /// `n_experts * near_count` [`NearEntry`]s, each expert's most similar
    /// first; null when there is no table.
    pub near: DevicePtr,
    pub near_count: u32,
}

/// A list of predicted experts as the host reads it: a copy of what
/// [`ExpertKernels::predict`] wrote for one router.
#[derive(Clone, Copy, Debug)]
pub struct PredictedList<'a> {
    bytes: &'a [u8],
    n: usize,
}

impl<'a> PredictedList<'a> {
    /// Reads `bytes` as the list of the step with `token`. `None` when the list is of
    /// another step (no prediction was made in this one) or does not hold what it says.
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

/// The kernels of `table` (per type of [`TYPES`]) for `ty`, when `chosen` and the type has them.
fn other_kernel(
    table: &[Option<[Function; 4]>],
    ty: GgmlType,
    chosen: bool,
) -> Option<&[Function; 4]> {
    types::index(ty).and_then(|i| table[i].as_ref()).filter(|_| chosen)
}

/// Which kernels of a layer's experts a launch runs ([`ExpertKernels::experts_with`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Launch {
    Both,
    GateUp,
}

/// The kernels of the mixture of experts on one device.
#[derive(Debug, Clone)]
pub struct ExpertKernels {
    device: Device,
    logits: Function,
    select: Function,
    pick: Function,
    group: Function,
    select_pruned: Function,
    pick_pruned: Function,
    predict_logits: Function,
    predict_pick: Function,
    present: Function,
    count_picks: Function,
    /// Per type of [`TYPES`]: the gate and up kernel and the down kernel, for steps of up
    /// to 1, 2, 4 and 8 rows ([`EXPERT_ROWS`]): a kernel issues the loads and products of
    /// all its rows for every expert, whether a row picked it or not.
    typed: Vec<[(Function, Function); 4]>,
    /// The down kernels of Q2_0 that multiply the codes in their fields
    /// (`kernels/expert_down_q2.cuh`), for steps of up to 1, 2, 4 and 8 rows: in place of
    /// the type's kernel in `typed` where the inner width allows ([`ExpertKernels::fields`]).
    down_fields: [Function; 4],
    /// Per type of [`TYPES`], for steps of up to 1, 2, 4 and 8 rows: the second shape of gate
    /// and up ([`GATE_UP_SHAPED`]) and down in rows ([`DOWN_IN_ROWS`]), where the type has them.
    gate_up_w4: Vec<Option<[Function; 4]>>,
    down_rows: Vec<Option<[Function; 4]>>,
    /// What [`ExpertKernels::measure`] chose per shape, shared by the clones.
    choices: Arc<Mutex<Vec<(ExpertShape, ExpertChoice)>>>,
}

/// The most rows of a step each of the decode kernels of the experts takes (`_r1`, `_r2`,
/// `_r4` and the kernels without a suffix in `kernels/experts.cu`). They issue the work of
/// all their rows for every expert: a step of one row on the kernels of eight took a quarter
/// longer for the experts of a layer of Flash-Next (RTX 4070 71.4 against 53.6 us, RTX 3060
/// 141 against 102; the same bits).
const EXPERT_ROWS: [u32; 4] = [1, 2, 4, MAX_BATCH];

impl ExpertKernels {
    /// Loads the kernels on `device`.
    pub fn load(device: &Device) -> Result<Self> {
        let module = Module::built(device, &IMAGE)?;
        let typed = TYPES
            .iter()
            .map(|t| {
                let form = if WHOLE_ROW_GATE_UP.contains(&t.ty) { "whole_" } else { "" };
                let pair = |suffix: &str| -> Result<(Function, Function)> {
                    Ok((
                        module.function(&format!("ares_expert_gate_up_{form}{}{suffix}", t.ty))?,
                        module.function(&format!("ares_expert_down_{}{suffix}", t.ty))?,
                    ))
                };
                Ok([pair("_r1")?, pair("_r2")?, pair("_r4")?, pair("")?])
            })
            .collect::<Result<Vec<_>>>()?;
        let fields =
            |suffix: &str| module.function(&format!("ares_expert_down_fields_q2_0{suffix}"));
        let down_fields = [fields("_r1")?, fields("_r2")?, fields("_r4")?, fields("")?];
        let other = |prefix: &str, types: &[GgmlType]| -> Result<Vec<Option<[Function; 4]>>> {
            TYPES
                .iter()
                .map(|t| {
                    if !types.contains(&t.ty) {
                        return Ok(None);
                    }
                    let f = |suffix: &str| module.function(&format!("{prefix}{}{suffix}", t.ty));
                    Ok(Some([f("_r1")?, f("_r2")?, f("_r4")?, f("")?]))
                })
                .collect()
        };
        let gate_up_w4 = other("ares_expert_gate_up_w4_", &GATE_UP_SHAPED)?;
        let down_rows = other("ares_expert_down_rows_", &DOWN_IN_ROWS)?;
        Ok(Self {
            device: device.clone(),
            logits: module.function("ares_expert_logits")?,
            select: module.function("ares_expert_select")?,
            pick: module.function("ares_expert_pick")?,
            group: module.function("ares_expert_group")?,
            select_pruned: module.function("ares_expert_select_pruned")?,
            pick_pruned: module.function("ares_expert_pick_pruned")?,
            predict_logits: module.function("ares_expert_predict_logits")?,
            predict_pick: module.function("ares_expert_predict_pick")?,
            present: module.function("ares_expert_present")?,
            count_picks: module.function("ares_expert_count_picks")?,
            typed,
            down_fields,
            gate_up_w4,
            down_rows,
            choices: Arc::new(Mutex::new(Vec::new())),
        })
    }

    /// How the kernels run layers of `shape` on this device: what [`ExpertKernels::measure`]
    /// or [`ExpertKernels::keep_choice`] chose, else [`ExpertChoice::DEFAULT`].
    pub fn choice(&self, shape: &ExpertShape) -> ExpertChoice {
        let choices = self.choices.lock().unwrap_or_else(|e| e.into_inner());
        choices.iter().find(|(s, _)| s == shape).map_or(ExpertChoice::DEFAULT, |(_, c)| *c)
    }

    /// Runs layers of `shape` as `choice` says from now on (a test or a bench that compares
    /// the kernels; a loader measures, [`ExpertKernels::measure`]). A choice of a kernel the
    /// shape's types do not have is taken as the default's.
    pub fn keep_choice(&self, shape: &ExpertShape, choice: ExpertChoice) {
        let mut choices = self.choices.lock().unwrap_or_else(|e| e.into_inner());
        choices.retain(|(s, _)| s != shape);
        choices.push((*shape, choice));
    }

    /// Whether the down matrices of `shape` go through the down kernel of Q2_0 that multiplies
    /// the codes in their fields: Q2_0 with an inner width of at most 32 blocks (2048
    /// values), so that a row is one segment of a warp.
    fn fields(shape: &ExpertShape) -> bool {
        shape.down_ty == GgmlType::Q2_0
            && shape.n_ff.is_multiple_of(64)
            && shape.n_ff / 64 <= 32
            && shape.down_bytes().is_some_and(|b| b <= u64::from(u32::MAX))
    }

    /// The order in which [`ExpertKernels::experts`] stores the hidden values of a pair of
    /// `shape` in its scratch ([`hidden_position`]): that of the down kernel it runs.
    pub fn hidden_order(&self, shape: &ExpertShape) -> u32 {
        u32::from(Self::fields(shape))
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    /// Routes `n_rows` rows (1 to [`MAX_BATCH`]) through a router: the logits
    /// of every expert ([`ExpertKernels::logits`]), then the picks
    /// ([`ExpertKernels::select`]). Everything goes into the route record at
    /// `record`, with `token` in its header; copy the record to the host to
    /// read it with [`RouteRecord`].
    ///
    /// The router need not be the one of the layer whose table is given: the
    /// router of a later layer on this layer's rows is the prediction of that
    /// layer's picks, and its record says which of them have no slot.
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

    /// [`ExpertKernels::route`] with pruning: the same picks and weights go
    /// into the record (the router's), and the groups, which are what the
    /// expert kernels compute, follow `prune` for the picks whose expert
    /// `layer.cached` says only the file holds. A row with no such pick
    /// computes what [`ExpertKernels::route`] gives it.
    ///
    /// # Safety
    ///
    /// Those of [`ExpertKernels::route`], and `layer.cached` must address
    /// `n_experts` bytes and `layer.near`, for [`PruneRule::Similar`],
    /// `n_experts * near_count` entries, on the stream's device and alive
    /// until the launches have run.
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
        check_align("router logits", logits, 4)?;
        check_align("slot table", slot_table, 4)?;
        check_align("route record", record, 4)?;
        check_align("pruning table", layer.near, 4)?;
        if prune.rule == PruneRule::Similar
            && (layer.near == DevicePtr::NULL || layer.near_count == 0)
        {
            return Err(invalid(
                "expert pruning",
                "the rule of similar experts without a table".into(),
            ));
        }
        let rule = match prune.rule {
            PruneRule::Skip => 1,
            PruneRule::Router => 2,
            PruneRule::Similar => 3,
        };
        let mode = match prune.weights {
            PruneWeights::Keep => 0,
            PruneWeights::Renormalise => 1,
            PruneWeights::Scaled => 2,
        };
        let (bias, router_form) = (bias.unwrap_or(DevicePtr::NULL), &shape.form.router);
        check_align("router bias", bias, 4)?;
        let below = if prune.below_weight.is_finite() { prune.below_weight } else { f32::MAX };
        let tail = |args: Args| {
            args.ptr(layer.cached)
                .ptr(layer.near)
                .u32(rule)
                .u32(mode)
                .u32(prune.from_rank)
                .f32(below)
                .u32(u32::from(closeness_code(prune.min_closeness)))
                .u32(layer.near_count)
                .ptr(bias)
                .u32(router_form.score_code())
                .u32(router_form.bias_on_logit())
                .f32(router_form.scale)
                .f32(router_form.floor)
        };
        // SAFETY: the caller's guarantees.
        unsafe { self.logits(stream, shape, router, act, logits, n_rows)? };
        let threads = shape.n_experts.next_multiple_of(32);
        if n_rows == 1 {
            let args = tail(
                Args::new()
                    .ptr(logits)
                    .ptr(slot_table)
                    .ptr(record)
                    .u32(shape.n_experts)
                    .u32(shape.top_k)
                    .u32(token),
            );
            // SAFETY: the argument list matches ares_expert_select_pruned.
            return unsafe {
                self.select_pruned.launch(stream, [1, 1, 1], [threads, 1, 1], 0, args)
            };
        }
        let args = tail(
            Args::new().ptr(logits).ptr(record).u32(shape.n_experts).u32(shape.top_k).u32(n_rows),
        );
        // SAFETY: the argument list matches ares_expert_pick_pruned.
        unsafe { self.pick_pruned.launch(stream, [n_rows, 1, 1], [threads, 1, 1], 0, args)? };
        let args = Args::new()
            .ptr(logits)
            .ptr(slot_table)
            .ptr(record)
            .u32(shape.n_experts)
            .u32(shape.top_k)
            .u32(n_rows)
            .u32(token);
        // SAFETY: the argument list matches ares_expert_group.
        unsafe { self.group.launch(stream, [1, 1, 1], [threads, 1, 1], 0, args) }
    }

    /// The router's logits: `logits[b][e]` is row `e` of the router matrix
    /// times row `b` of the step, exactly (the matrix is F32 and multiplies
    /// the unquantized activations).
    ///
    /// # Safety
    ///
    /// On the stream's device and alive until the launch has run: `router`
    /// must address the router matrix (F32, `n_experts` rows of
    /// [`ExpertShape::router_width`],
    /// 4-byte aligned); `act` the rows' activations as
    /// `Kernels::quantize_activations` writes them for that width and `n_rows`
    /// (16-byte aligned); `logits` [`ExpertShape::logits_bytes`] bytes that
    /// overlap neither.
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
        check_align("router matrix", router, 4)?;
        check_align("activations", act, 16)?;
        check_align("router logits", logits, 4)?;
        let args = Args::new()
            .ptr(router)
            .ptr(act)
            .ptr(logits)
            .u32(shape.router_width())
            .u32(shape.n_experts)
            .u32(n_rows);
        let blocks = shape.n_experts.div_ceil(ROUTER_WARPS);
        // SAFETY: the argument list matches ares_expert_logits (the float
        // weight kernel); the ranges are the caller's guarantee.
        unsafe { self.logits.launch(stream, [blocks, 1, 1], [ROUTER_WARPS * 32, 1, 1], 0, args) }
    }

    /// Picks the experts of `n_rows` rows from their logits: each row's
    /// `top_k` experts with the largest choice (`RouterForm`; equal values: the
    /// lower index first), their weights, and the distinct experts
    /// with the rows that picked each and the slot the table has for them.
    /// A step of several rows overwrites `logits`.
    ///
    /// # Safety
    ///
    /// On the stream's device and alive until the launches have run:
    /// `logits` must address `n_rows` rows of `n_experts` f32; `bias`, if given, `n_experts` f32; `slot_table`
    /// `n_experts` i32; `record` [`ExpertShape::record_bytes`] bytes, 4-byte
    /// aligned, overlapping neither.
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
        check_align("router logits", logits, 4)?;
        check_align("slot table", slot_table, 4)?;
        check_align("route record", record, 4)?;
        let (bias, router) = (bias.unwrap_or(DevicePtr::NULL), &shape.form.router);
        check_align("router bias", bias, 4)?;
        let threads = shape.n_experts.next_multiple_of(32);
        if n_rows == 1 {
            let args = Args::new()
                .ptr(logits)
                .ptr(slot_table)
                .ptr(record)
                .u32(shape.n_experts)
                .u32(shape.top_k)
                .u32(token)
                .ptr(bias)
                .u32(router.score_code())
                .u32(router.bias_on_logit())
                .f32(router.scale)
                .f32(router.floor);
            // SAFETY: the argument list matches ares_expert_select.
            return unsafe { self.select.launch(stream, [1, 1, 1], [threads, 1, 1], 0, args) };
        }
        // Several rows: a block per row picks, then one block makes the groups.
        let args = Args::new()
            .ptr(logits)
            .ptr(record)
            .u32(shape.n_experts)
            .u32(shape.top_k)
            .u32(n_rows)
            .u32(0)
            .u32(n_rows)
            .ptr(bias)
            .u32(router.score_code())
            .u32(router.bias_on_logit())
            .f32(router.scale)
            .f32(router.floor);
        // SAFETY: the argument list matches ares_expert_pick.
        unsafe { self.pick.launch(stream, [n_rows, 1, 1], [threads, 1, 1], 0, args)? };
        let args = Args::new()
            .ptr(logits)
            .ptr(slot_table)
            .ptr(record)
            .u32(shape.n_experts)
            .u32(shape.top_k)
            .u32(n_rows)
            .u32(token);
        // SAFETY: the argument list matches ares_expert_group.
        unsafe { self.group.launch(stream, [1, 1, 1], [threads, 1, 1], 0, args) }
    }

    /// Predicts what the routers `routers` of later layers (one or two, F32 like a layer's
    /// own, of the layers of `shape`) will pick for the `n_rows` rows of `act`, the rows a
    /// router of this step read (Pre-gated MoE, FATE): per router the experts that some row
    /// would pick among its `top_k` (ranked by logit, or by the choice with a bias),
    /// by their best rank over the rows, then by number. A list per router is written at
    /// `lists`, `list_bytes` apart ([`ExpertShape::predict_list_bytes`], read with
    /// [`PredictedList`]), headed by `token`. Two launches whatever the number of routers.
    ///
    /// # Safety
    ///
    /// On the stream's device and alive until the launches have run: `routers` as the router
    /// of [`ExpertKernels::logits`], each with its bias (`n_experts` f32) where it has one; `act` the activations of `n_rows` rows as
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
        let (first, second) = match routers {
            [one] => (one, one),
            [one, two] => (one, two),
            _ => {
                return Err(invalid(
                    "expert prediction",
                    format!("{} routers; a prediction takes one or two", routers.len()),
                ));
            }
        };
        if list_bytes < shape.predict_list_bytes(n_rows) || !list_bytes.is_multiple_of(4) {
            return Err(invalid(
                "expert prediction",
                format!("lists of {list_bytes} bytes for {n_rows} rows"),
            ));
        }
        for (router, bias) in routers {
            check_align("router matrix", *router, 4)?;
            check_align("router bias", bias.unwrap_or(DevicePtr::NULL), 4)?;
        }
        check_align("activations", act, 16)?;
        check_align("router logits", logits, 4)?;
        check_align("predicted experts", lists, 4)?;
        let n = routers.len() as u32;
        let args = Args::new()
            .ptr(first.0)
            .ptr(second.0)
            .ptr(act)
            .ptr(logits)
            .u32(shape.router_width())
            .u32(shape.n_experts)
            .u32(n_rows);
        let blocks = shape.n_experts.div_ceil(ROUTER_WARPS);
        // SAFETY: the argument list matches ares_expert_predict_logits; the ranges are the
        // caller's guarantee.
        unsafe {
            self.predict_logits.launch(
                stream,
                [blocks, n, 1],
                [ROUTER_WARPS * 32, 1, 1],
                0,
                args,
            )?;
        }
        let threads = shape.n_experts.next_multiple_of(32);
        let args = Args::new()
            .ptr(logits)
            .ptr(lists)
            .u32((list_bytes / 4) as u32)
            .u32(shape.n_experts)
            .u32(shape.top_k)
            .u32(n_rows)
            .u32(token)
            .ptr(first.1.unwrap_or(DevicePtr::NULL))
            .ptr(second.1.unwrap_or(DevicePtr::NULL))
            .u32(shape.form.router.score_code())
            .u32(shape.form.router.bias_on_logit());
        // SAFETY: the argument list matches ares_expert_predict_pick.
        unsafe { self.predict_pick.launch(stream, [n, 1, 1], [threads, 1, 1], 0, args) }
    }

    /// Writes a byte per expert of a layer into `present`: 1 where `slot_table` names a slot,
    /// 0 where it has none. A drafter's layer routes with it as the pruning's bytes
    /// ([`ExpertKernels::route_pruned`] with [`PruneRule::Skip`]): its steps run on the device
    /// alone and leave out what VRAM does not hold (`kernels/expert_drafter.cuh`).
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
        check_align("slot table", slot_table, 4)?;
        let args = Args::new().ptr(slot_table).ptr(present).u32(n_experts);
        let blocks = n_experts.div_ceil(256).max(1);
        // SAFETY: the argument list matches ares_expert_present; the ranges are the caller's.
        unsafe { self.present.launch(stream, [blocks, 1, 1], [256, 1, 1], 0, args) }
    }

    /// Adds the router's picks of the record at `record` (for `n_rows` rows) to `counts`, a
    /// u32 per expert: whether pruning left them out or not, as the router made them. The host
    /// learns a drafter layer's picks from these after the step.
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
        check_align("route record", record, 4)?;
        check_align("pick counts", counts, 4)?;
        let cap = shape.top_k * n_rows;
        let args = Args::new().ptr(record).u32(cap).u32(shape.n_experts).ptr(counts);
        // SAFETY: the argument list matches ares_expert_count_picks.
        unsafe { self.count_picks.launch(stream, [cap.div_ceil(64), 1, 1], [64, 1, 1], 0, args) }
    }

    /// The router's logits for any number of rows, from activations in the layout of
    /// [`Kernels::quantize_activations`](crate::Kernels::quantize_activations) for `n_rows`
    /// rows (what the fused kernels that quantize write). The float router multiplies the f32
    /// section of the buffer, in launches of [`MAX_BATCH`] rows that each read the router
    /// matrix once. `logits[b][e]` is as [`ExpertKernels::logits`] gives it.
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
            return Err(invalid(
                "expert kernels",
                format!("{n_rows} rows of {} values", shape.router_width()),
            ));
        }
        let f32_at = |rows: u32| {
            crate::Kernels::quantized_activation_bytes(shape.router_width(), rows)
                - row_bytes * u64::from(rows)
        };
        let mut first = 0;
        while first < n_rows {
            let rows = (n_rows - first).min(MAX_BATCH);
            // A launch of `rows` rows finds its f32 values `f32_at(rows)` bytes behind its
            // pointer. Those are the chunk's own rows, which lie in the caller's buffer, so
            // the pointer is inside it too.
            let chunk = act.offset(f32_at(n_rows) + row_bytes * u64::from(first) - f32_at(rows));
            let out = logits.offset(4 * u64::from(first) * u64::from(shape.n_experts));
            // SAFETY: the chunk's rows are inside the caller's buffers.
            unsafe { self.logits(stream, shape, router, chunk, out, rows)? };
            first += rows;
        }
        Ok(())
    }

    /// Picks the experts of any number of rows from their logits: each row's `top_k` experts
    /// with the largest probability (equal values: the lower index first) and their
    /// renormalised weights go into `record`, in the form the many-row kernels read
    /// ([`ExpertRowKernels::plan_rows`]): a header of 16 bytes, `n_rows * top_k` ids
    /// (`u32`), then as many weights (`f32`). The header and the groups of the decode kernels
    /// are not written. `logits` is overwritten.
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

    /// [`ExpertKernels::pick_rows`] into a record of `record_rows` rows, of which the
    /// `n_rows` rows of `logits` are the rows from `row0` on: their ids and weights go where
    /// those rows' go in the larger record. A prompt read layer by layer routes its
    /// micro-batches one after the other into the record of their chunk this way.
    ///
    /// # Safety
    ///
    /// `logits` must address `n_rows` rows of `n_experts` f32, `bias`, if given, `n_experts` f32 and `record`
    /// `16 + 8 * record_rows * top_k` bytes, 4-byte aligned, on the stream's device,
    /// overlapping neither, alive until the launch has run.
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
            return Err(invalid("expert kernels", "a pick of no rows".into()));
        }
        if row0.checked_add(n_rows).is_none_or(|end| end > record_rows) {
            return Err(invalid(
                "expert kernels",
                format!("rows {row0}..+{n_rows} of a record of {record_rows} rows"),
            ));
        }
        check_align("router logits", logits, 4)?;
        check_align("route record", record, 4)?;
        let (bias, router) = (bias.unwrap_or(DevicePtr::NULL), &shape.form.router);
        check_align("router bias", bias, 4)?;
        let args = Args::new()
            .ptr(logits)
            .ptr(record)
            .u32(shape.n_experts)
            .u32(shape.top_k)
            .u32(n_rows)
            .u32(row0)
            .u32(record_rows)
            .ptr(bias)
            .u32(router.score_code())
            .u32(router.bias_on_logit())
            .f32(router.scale)
            .f32(router.floor);
        let threads = shape.n_experts.next_multiple_of(32);
        // SAFETY: the argument list matches ares_expert_pick.
        unsafe { self.pick.launch(stream, [n_rows, 1, 1], [threads, 1, 1], 0, args) }
    }

    /// Computes the experts a route record names for the rows it was routed
    /// from and adds, for every row, the sum of its experts' outputs times
    /// their weights to the row's `n_embd` values at `out`.
    ///
    /// `groups` is the number of distinct experts in the record when the host
    /// knows it; `None` launches for the most a step of `n_rows` rows can
    /// have, and the surplus blocks return at once.
    ///
    /// An expert of the record whose table entry is -1 is read where it lies
    /// in RAM when `far` publishes it there ([`FarExpert`]), and otherwise
    /// waited for on the device until the entry is written or the record is
    /// published, or, with a `host` share, until the host has claimed its
    /// group there; only its own blocks wait. If any group was claimed, the
    /// launch ends with a wait for the host's sums, which it adds to `out`
    /// ([`HostShare`]).
    ///
    /// # Safety
    ///
    /// On the stream's device and alive until the launches have run: `pool`
    /// must address the layer's slots, [`ExpertShape::slot_bytes`] apart and
    /// 16-byte aligned, each expert's matrices at the offsets the shape
    /// gives; `slot_table` `n_experts` i32 whose entries name slots of the
    /// pool that hold the expert (or are negative), and that change only by
    /// the rules of `kernels/expert_layout.cuh`; `far`, if given, the
    /// layer's `n_experts` [`FarExpert`] records, under the same rules, whose
    /// published addresses the device can read; `record` the record that
    /// [`ExpertKernels::route`] wrote for these rows and this table; `act` the
    /// same activations; `hidden` [`ExpertShape::hidden_bytes`] bytes of
    /// scratch, 16-byte aligned; `out` `n_rows * n_embd` f32; `host`, if
    /// given, [`ExpertShape::host_share_bytes`] bytes, 16-byte aligned, that
    /// only change by the rules of [`HostShare`]. `hidden` and `out` must not
    /// overlap anything else named here.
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
        let choice = self.choice(shape);
        // SAFETY: the caller's guarantee.
        unsafe {
            self.experts_with(
                stream,
                shape,
                pool,
                slot_table.into(),
                far,
                record,
                act,
                hidden,
                out,
                host,
                n_rows,
                groups,
                &choice,
                Launch::Both,
            )
        }
    }

    /// [`ExpertKernels::experts`] with the kernels `choice` names, and only gate and up when
    /// `launch` says so (the probe of [`ExpertKernels::measure`] times them alone).
    ///
    /// # Safety
    ///
    /// That of [`ExpertKernels::experts`].
    #[allow(clippy::too_many_arguments)]
    unsafe fn experts_with(
        &self,
        stream: &Stream,
        shape: &ExpertShape,
        pool: DevicePtr,
        slot_table: ExpertTable,
        far: Option<DevicePtr>,
        record: DevicePtr,
        act: DevicePtr,
        hidden: DevicePtr,
        out: DevicePtr,
        host: Option<DevicePtr>,
        n_rows: u32,
        groups: Option<u32>,
        choice: &ExpertChoice,
        launch: Launch,
    ) -> Result<()> {
        shape.check()?;
        check_rows(n_rows)?;
        let host = host.unwrap_or(DevicePtr::NULL);
        check_align("host share", host, 16)?;
        let far = far.unwrap_or(DevicePtr::NULL);
        check_align("experts in RAM", far, 8)?;
        let geometry = || invalid("expert shape", "sizes overflow".into());
        let stride = shape.slot_bytes().ok_or_else(geometry)?;
        let up_offset =
            u32::try_from(shape.up_offset().ok_or_else(geometry)?).map_err(|_| geometry())?;
        let down_offset =
            u32::try_from(shape.down_offset().ok_or_else(geometry)?).map_err(|_| geometry())?;
        let rows = EXPERT_ROWS.iter().position(|r| n_rows <= *r).unwrap_or(EXPERT_ROWS.len() - 1);
        let kernel = |ty: GgmlType| {
            types::index(ty)
                .map(|i| &self.typed[i][rows])
                .ok_or_else(|| invalid("expert shape", "no kernel for the types".into()))
        };
        let (gate_up, down) = (&kernel(shape.gate_ty)?.0, &kernel(shape.down_ty)?.1);
        let gate_up_w4 = other_kernel(&self.gate_up_w4, shape.gate_ty, choice.gate_up_w4[rows])
            .map(|f| &f[rows]);
        let down_rows =
            other_kernel(&self.down_rows, shape.down_ty, choice.down_rows[rows]).map(|f| &f[rows]);
        check_align("expert pool", pool, 16)?;
        check_align("slot table", slot_table.at, 4)?;
        check_align("route record", record, 4)?;
        check_align("activations", act, 16)?;
        check_align("hidden scratch", hidden, 16)?;
        check_align("expert output", out, 4)?;
        let cap = shape.top_k * n_rows;
        let groups = groups.unwrap_or(cap).min(cap);
        if groups == 0 {
            return Ok(());
        }
        let hidden_scales = hidden.offset(shape.hidden_scales_offset(n_rows));
        let order = self.hidden_order(shape);
        let (act_form, clamp) = shape.form.activation.code();

        let args = Args::new()
            .ptr(pool)
            .u64(stride)
            .u32(up_offset)
            .ptr(slot_table.at)
            .ptr(far)
            .ptr(record)
            .ptr(act)
            .ptr(hidden)
            .ptr(hidden_scales)
            .ptr(host)
            .u32(shape.n_embd)
            .u32(shape.n_ff)
            .u32(n_rows)
            .u32(shape.top_k)
            .u32(order)
            .ptr(slot_table.factors)
            .u32(act_form)
            .f32(clamp);
        let tiles = shape.pair_rows() / GATE_UP_VALUES;
        let (gate_up, threads) = match gate_up_w4 {
            Some(w4) => (w4, GATE_UP_W4_THREADS),
            None => (gate_up, GATE_UP_THREADS),
        };
        // SAFETY: the argument list matches the ares_expert_gate_up_* kernels;
        // the ranges are the caller's guarantee.
        unsafe { gate_up.launch(stream, [tiles, groups, 1], [threads, 1, 1], 0, args)? };
        if launch == Launch::GateUp {
            return Ok(());
        }

        let args = Args::new()
            .ptr(pool)
            .u64(stride)
            .u32(down_offset)
            .ptr(slot_table.at)
            .ptr(far)
            .ptr(record)
            .ptr(hidden)
            .ptr(hidden_scales)
            .ptr(out)
            .ptr(host)
            .u32(shape.n_ff)
            .u32(shape.n_embd)
            .u32(n_rows)
            .u32(shape.top_k);
        if order == 1 {
            // A warp takes 32 / (n_ff / 64) rows at a time, FIELDS_ROWS of them a lane.
            let block_rows = FIELDS_WARPS * (32 / (shape.n_ff / 64)) * FIELDS_ROWS[rows];
            let blocks = shape.n_embd.div_ceil(block_rows);
            // SAFETY: the argument list matches the ares_expert_down_fields_q2_0* kernels,
            // the shape is one they take (`fields`).
            unsafe {
                self.down_fields[rows].launch(
                    stream,
                    [blocks, 1, 1],
                    [FIELDS_WARPS * 32, 1, 1],
                    0,
                    args,
                )
            }
        } else if let Some(rows) = down_rows {
            let blocks = shape.n_embd.div_ceil(DOWN_ROWS_PER_BLOCK);
            // SAFETY: the argument list matches the ares_expert_down_rows_* kernels.
            unsafe { rows.launch(stream, [blocks, 1, 1], [DOWN_ROWS_THREADS, 1, 1], 0, args) }
        } else {
            let blocks = shape.n_embd.div_ceil(MMVQ_ROWS_PER_BLOCK);
            let args = args.ptr(slot_table.factors);
            // SAFETY: the argument list matches the ares_expert_down_* kernels.
            unsafe { down.launch(stream, [blocks, 1, 1], [MMVQ_THREADS, 1, 1], 0, args) }
        }
    }
}

// ---------------------------------------------------------------------------
// Many rows: a plan on the device and tile kernels on the tensor cores.

/// The tensor-core kernels of the experts for any number of rows as fat binaries
/// (`build.rs`). `kernels/expertrows.cu` has the plan and the types with a decoder written
/// for these kernels; the other four have every other type, through the decoders of the
/// dense tile kernels (`kernels/expertrows_mm.cuh`). Which module holds the kernels of a type
/// and role is found by asking each for them ([`ExpertRowKernels::load`]).
static ROWS_IMAGES: [Image; 5] = [
    image!("expertrows"),
    image!("expertrows_k"),
    image!("expertrows_i"),
    image!("expertrows_l"),
    image!("expertrows_f"),
];

/// The sizes of an item that the many-row kernels exist for: the plan cuts an
/// expert's run of pairs into items of at most this many, and a kernel built for a
/// tile holds that many rows of activations in shared memory. Smaller tiles waste
/// fewer tensor-core columns on an expert with few pairs; larger ones read the
/// expert's weights once for more of them.
pub const ROWS_TILES: [u32; 4] = [8, 16, 32, 64];

/// What the names of the kernels for them end with.
const ROWS_SUFFIXES: [&str; 4] = ["n1", "n2", "n4", "n8"];

/// Pairs a block of the plan sorts (`ARES_ER_PLAN_THREADS`).
const ROWS_PLAN_BLOCK: u32 = 1024;

/// Threads of a block of the tile kernels (`ARES_ER_THREADS`): four warps with 16
/// rows of the weight matrices each, 64 rows to a block.
const ROWS_THREADS: u32 = 128;
const ROWS_WEIGHT_ROWS: u32 = 64;

/// The stages of activations in shared memory of the gate and up kernels by tile (the
/// `STAGES` of the instances in `kernels/expertrows.cu`): three, and two for the largest
/// tile, which would otherwise leave room for one block on a multiprocessor. The down
/// kernel has 4 for every tile.
const ROWS_GATE_UP_STAGES: [u64; 4] = [3, 3, 3, 2];
const ROWS_DOWN_STAGES: u64 = 4;

/// The values of a row the many-row gate and up kernel takes per step, and the values of
/// a row of down per stage (`kernels/expertrows_gate_up.cuh`, `expertrows_down.cuh`).
const ROWS_GATE_CHUNK: u32 = 128;
const ROWS_DOWN_BLOCK: u32 = 64;

/// The bytes of shared memory the decoder of a type keeps its tables in: in the gate and up
/// kernel (the decoder written for these kernels where the type has one, else the item
/// decoder of the dense tile kernels) and in the down kernel (Q2_0, whose down decoder is
/// written for it, has none either way).
fn rows_table_bytes(t: &TypeInfo) -> (u64, u64) {
    let tile = u64::from(t.tile.table);
    (t.rows_gate_up_table.map_or(tile, u64::from), tile)
}

/// Where the parts of a plan lie in its buffer (`AresErLayout` in
/// `kernels/expertrows_layout.cuh`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RowsPlanLayout {
    n_experts: u32,
    n_pairs: u32,
    max_items: u32,
    /// Bytes of the whole plan.
    pub bytes: u64,
}

/// Bytes of the header of a plan: `n_items`, `n_valid`, `missing_pairs`, `token`, and
/// room for more.
const PLAN_HEADER_BYTES: u64 = 64;
/// Bytes of an item of a plan: the expert, its first position, the count and a pad.
const PLAN_ITEM_BYTES: u64 = 16;

impl RowsPlanLayout {
    /// The layout of a plan of `n_pairs` pairs (rows times picks) over `n_experts`
    /// experts with items of at most `tile` pairs.
    pub fn new(n_experts: u32, n_pairs: u32, tile: u32) -> Self {
        let max_items = n_pairs.min(n_experts) + n_pairs / tile.max(1);
        let mut layout = Self { n_experts, n_pairs, max_items, bytes: 0 };
        // The plan of more than one block of pairs keeps the block counts behind it.
        let blocks = if n_pairs > ROWS_PLAN_BLOCK {
            4 * u64::from(n_pairs.div_ceil(ROWS_PLAN_BLOCK)) * u64::from(n_experts)
        } else {
            0
        };
        layout.bytes = layout.block_counts_at() + blocks;
        layout
    }

    /// The most items the plan can hold. The tile kernels are launched for this many
    /// blocks in x; those past the plan's own count return at once.
    pub fn max_items(&self) -> u32 {
        self.max_items
    }

    /// The bytes of a plan the host writes ([`RowsPlanLayout::write`]): what the kernels read of one.
    pub fn written_bytes(&self) -> u64 {
        self.pair_pos_at()
    }

    /// Writes a plan of `items` over `pairs`, the row and the router weight of the pair at each sorted
    /// position, into `out` ([`RowsPlanLayout::written_bytes`]). The layout is that of as many
    /// pairs, and an item lies within them. Such a plan can hold any part of the pairs of a step's
    /// picks, an item may have fewer pairs than the tile wherever it stands, and what a
    /// device-made plan has beside it (the positions of the picks, the experts' first positions)
    /// is not in it.
    pub fn write(&self, items: &[RowsItem], pairs: &[(u32, f32)], out: &mut [u8]) -> Result<()> {
        let fits = pairs.len() == self.n_pairs as usize
            && items.len() <= self.max_items as usize
            && out.len() as u64 >= self.written_bytes()
            && items.iter().all(|i| i.expert < self.n_experts && i.first + i.count <= self.n_pairs);
        if !fits {
            return Err(invalid(
                "a plan of the host",
                format!("{} items of {} pairs in {self:?}", items.len(), pairs.len()),
            ));
        }
        let words = |out: &mut [u8], at: u64, words: &[u32]| {
            let out = &mut out[at as usize..][..4 * words.len()];
            for (to, word) in out.as_chunks_mut::<4>().0.iter_mut().zip(words) {
                *to = word.to_le_bytes();
            }
        };
        out[..PLAN_HEADER_BYTES as usize].fill(0);
        words(out, 0, &[items.len() as u32, self.n_pairs]);
        for (i, item) in items.iter().enumerate() {
            let at = self.items_at() + PLAN_ITEM_BYTES * i as u64;
            words(out, at, &[item.expert, item.first, item.count, 0]);
        }
        let (rows, weights) = (self.pair_row_at() as usize, self.pair_weight_at() as usize);
        let (head, tail) = out.split_at_mut(weights);
        let rows = head[rows..].as_chunks_mut::<4>().0;
        for (((row, weight), to_row), to_weight) in
            pairs.iter().zip(rows).zip(tail.as_chunks_mut::<4>().0)
        {
            *to_row = row.to_le_bytes();
            *to_weight = weight.to_le_bytes();
        }
        Ok(())
    }

    fn expert_base_at(&self) -> u64 {
        PLAN_HEADER_BYTES
    }

    fn items_at(&self) -> u64 {
        (self.expert_base_at() + 4 * (u64::from(self.n_experts) + 1)).next_multiple_of(16)
    }

    fn pair_row_at(&self) -> u64 {
        self.items_at() + PLAN_ITEM_BYTES * u64::from(self.max_items)
    }

    fn pair_weight_at(&self) -> u64 {
        self.pair_row_at() + 4 * u64::from(self.n_pairs)
    }

    fn pair_pos_at(&self) -> u64 {
        self.pair_weight_at() + 4 * u64::from(self.n_pairs)
    }

    fn missing_at(&self) -> u64 {
        self.pair_pos_at() + 4 * u64::from(self.n_pairs)
    }

    fn block_counts_at(&self) -> u64 {
        (self.missing_at() + 4 * u64::from(self.n_experts)).next_multiple_of(16)
    }
}

/// One item of a plan: up to a tile of the pairs of one expert.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RowsItem {
    pub expert: u32,
    /// The sorted position of the item's first pair.
    pub first: u32,
    pub count: u32,
}

/// A plan on the device as a call of the tile kernels takes it: one the device made
/// ([`ExpertRowKernels::plan_rows`]) of the picks of all rows of the call, or one of any pairs of them that the
/// host wrote ([`RowsPlanLayout::write`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PlannedRows {
    pub at: DevicePtr,
    /// The pairs its layout is made for, and the items the kernels are launched for.
    pub pairs: u32,
    pub items: u32,
    /// The most pairs of an item, one of [`ROWS_TILES`].
    pub tile: u32,
    /// The bytes of the buffer the pairs' hidden values are written to.
    pub held: u64,
    /// The form of the rows the call reads.
    pub form: RowsForm,
}

impl PlannedRows {
    /// The plan at `at` that the device makes for `n_rows` rows of `shape`, which are f16 values.
    pub fn made(shape: &ExpertShape, at: DevicePtr, n_rows: u32, tile: u32) -> Self {
        let pairs = n_rows.saturating_mul(shape.top_k);
        let items = RowsPlanLayout::new(shape.n_experts, pairs, tile).max_items();
        let held = shape.rows_hidden_bytes(n_rows);
        Self { at, pairs, items, tile, held, form: RowsForm::Halves }
    }
}

/// A plan as the host reads it: a copy of the buffer that
/// [`ExpertRowKernels::plan_rows`] wrote.
///
/// The pairs are numbered `row * top_k + j` for the `j`-th pick of a row, as the route
/// record has them. The plan lists them sorted by expert, the pairs of an expert in the
/// order of their numbers; a *sorted position* is an index into that list.
#[derive(Clone, Copy, Debug)]
pub struct RowsPlan<'a> {
    bytes: &'a [u8],
    layout: RowsPlanLayout,
}

impl<'a> RowsPlan<'a> {
    /// Reads `bytes` as the plan of `n_rows` rows of `shape` with items of `tile`
    /// pairs. `None` when there are too few bytes.
    pub fn parse(bytes: &'a [u8], shape: &ExpertShape, n_rows: u32, tile: u32) -> Option<Self> {
        let n_pairs = n_rows.checked_mul(shape.top_k)?;
        let layout = RowsPlanLayout::new(shape.n_experts, n_pairs, tile);
        (bytes.len() as u64 >= layout.bytes).then_some(Self { bytes, layout })
    }

    fn word(&self, at: u64) -> u32 {
        let at = at as usize;
        let mut word = [0u8; 4];
        word.copy_from_slice(&self.bytes[at..at + 4]);
        u32::from_le_bytes(word)
    }

    /// Items in the plan.
    pub fn n_items(&self) -> u32 {
        self.word(0)
    }

    /// Pairs that have a position: those whose expert id was in range.
    pub fn n_valid(&self) -> u32 {
        self.word(4)
    }

    /// Pairs whose expert had no address when a tile kernel looked: the sum of the
    /// counts of their items. Zero when the plan is built; the gate and up kernel adds
    /// to it.
    pub fn missing_pairs(&self) -> u32 {
        self.word(8)
    }

    /// The number the plan was built with.
    pub fn token(&self) -> u32 {
        self.word(12)
    }

    /// The first sorted position of `expert`; for `n_experts` it is `n_valid`.
    pub fn first(&self, expert: u32) -> u32 {
        self.word(self.layout.expert_base_at() + 4 * u64::from(expert))
    }

    /// How many pairs picked `expert`.
    pub fn count(&self, expert: u32) -> u32 {
        self.first(expert + 1) - self.first(expert)
    }

    /// The items, in the order of their experts.
    pub fn items(&self) -> impl Iterator<Item = RowsItem> + '_ {
        (0..self.n_items()).map(move |i| {
            let at = self.layout.items_at() + PLAN_ITEM_BYTES * u64::from(i);
            RowsItem { expert: self.word(at), first: self.word(at + 4), count: self.word(at + 8) }
        })
    }

    /// The row of the pair at sorted position `pos`.
    pub fn pair_row(&self, pos: u32) -> u32 {
        self.word(self.layout.pair_row_at() + 4 * u64::from(pos))
    }

    /// Its router weight.
    pub fn pair_weight(&self, pos: u32) -> f32 {
        f32::from_bits(self.word(self.layout.pair_weight_at() + 4 * u64::from(pos)))
    }

    /// The sorted position of pair `pair` (`row * top_k + j`); `None` when its expert
    /// id was out of range.
    pub fn position(&self, pair: u32) -> Option<u32> {
        let pos = self.word(self.layout.pair_pos_at() + 4 * u64::from(pair));
        (pos != u32::MAX).then_some(pos)
    }

    /// Whether a tile kernel found `expert` without an address.
    pub fn was_missing(&self, expert: u32) -> bool {
        self.word(self.layout.missing_at() + 4 * u64::from(expert)) != 0
    }
}

impl ExpertShape {
    /// Whether the many-row kernels ([`ExpertRowKernels`]) can compute a layer of this shape:
    /// what [`ExpertShape::check`] asks, and widths in whole steps of those kernels (128
    /// values of the model's width, 64 of the rows of a pair).
    pub fn check_rows(&self) -> Result<()> {
        self.check()?;
        if !self.n_embd.is_multiple_of(ROWS_GATE_CHUNK)
            || !self.pair_rows().is_multiple_of(ROWS_DOWN_BLOCK)
        {
            return Err(invalid(
                "expert shape",
                format!(
                    "the many-row kernels take widths in steps of {ROWS_GATE_CHUNK} and inner \
                     widths in steps of {}, not {} and {}",
                    ROWS_DOWN_BLOCK * (self.n_ff / self.pair_rows()),
                    self.n_embd,
                    self.n_ff
                ),
            ));
        }
        Ok(())
    }

    /// Bytes of the plan of `n_rows` rows with items of `tile` pairs.
    pub fn rows_plan_bytes(&self, n_rows: u32, tile: u32) -> u64 {
        RowsPlanLayout::new(self.n_experts, n_rows.saturating_mul(self.top_k), tile).bytes
    }

    /// Bytes of the hidden values of `n_rows` rows: `n_ff` f16 values for each pair,
    /// then (at the next multiple of 16 bytes) the f32 power of two that each block of
    /// 64 of them was divided by, `n_ff / 64` rows of one per pair.
    pub fn rows_hidden_bytes(&self, n_rows: u32) -> u64 {
        self.pairs_hidden_bytes(self.pairs(n_rows))
    }

    /// [`ExpertShape::rows_hidden_bytes`] of any number of pairs.
    pub fn pairs_hidden_bytes(&self, pairs: u64) -> u64 {
        self.pairs_hidden_scales_offset(pairs) + 4 * u64::from(self.n_ff / 64) * pairs
    }

    /// Bytes of the fixed-point sums of the routed experts of `n_rows` rows that
    /// [`ExpertRowKernels::rows_down`] adds to: 8 bytes a value, `n_embd` values a row.
    pub fn rows_sum_bytes(&self, n_rows: u32) -> u64 {
        8 * u64::from(self.n_embd) * u64::from(n_rows)
    }

    fn pairs_hidden_scales_offset(&self, pairs: u64) -> u64 {
        (2 * u64::from(self.n_ff) * pairs).next_multiple_of(16)
    }

    /// Bytes of the activations of `n_rows` rows in the form the many-row kernels read:
    /// that of [`PrefillPath::F16`](crate::PrefillPath::F16), the same number as
    /// [`Kernels::prefill_activation_bytes`](crate::Kernels::prefill_activation_bytes)
    /// gives for it.
    pub fn rows_activation_bytes(&self, n_rows: u32) -> u64 {
        self.rows_activation_scales_offset(n_rows) + 4 * u64::from(n_rows)
    }

    /// Where the f32 factors of the rows lie in their activations ([`Self::rows_activation_bytes`]),
    /// one a row: the power of two each row was divided by. They set the fixed point of the
    /// rows' sums ([`ExpertRowKernels::rows_down`]).
    pub fn rows_activation_scales_offset(&self, n_rows: u32) -> u64 {
        let lines = (u64::from(self.n_embd) * 2).div_ceil(128) + 1;
        ((lines | 1) * 128 * u64::from(n_rows)).next_multiple_of(16)
    }
}

/// Dynamic shared memory of the gate and up kernel for items of `tile` pairs: the
/// type's tables, the stages of activations (256 bytes a row each; AMD's kernels have two of
/// 128, `kernels/hip/expert_rows.cuh`), the rows of the item and the largest hidden value of
/// each of the four warps for each column.
fn rows_gate_up_shared(table: u64, tile: u32, amd: bool) -> u64 {
    let stages = ROWS_GATE_UP_STAGES[ROWS_TILES.iter().position(|t| *t == tile).unwrap_or(0)];
    let staged = if amd { 2 * 128 } else { stages * 256 };
    table + u64::from(tile) * (staged + 4 + 16)
}

/// Dynamic shared memory of the down kernel for items of `tile` pairs: the type's tables,
/// the stages of hidden values (128 bytes a row each; AMD's kernels have two, with the scale of
/// each row behind them), and the rows and weights of the item.
fn rows_down_shared(table: u64, tile: u32, amd: bool) -> u64 {
    let staged = if amd { 2 * (128 + 4) } else { ROWS_DOWN_STAGES * 128 };
    table + u64::from(tile) * (staged + 8)
}

/// The index of `tile` in [`ROWS_TILES`].
fn tile_index(tile: u32) -> Result<usize> {
    ROWS_TILES.iter().position(|t| *t == tile).ok_or_else(|| {
        invalid(
            "many-row experts",
            format!("items of {tile} pairs; the kernels exist for {ROWS_TILES:?}"),
        )
    })
}

/// The tensor-core kernels of the routed experts for any number of rows on one
/// device: a plan built on the device from the rows' picks, and kernels for gate and
/// up and for down that read each expert's weights once for all the rows that picked
/// it. Where the decode kernels ([`ExpertKernels`]) take up to eight rows, these take
/// as many as there is memory for, and are meant for prompts and windows of drafts.
///
/// A call goes through stages that are all on the device, none needs the host:
///
/// 1. [`ExpertRowKernels::plan_rows`] sorts the pairs of the rows' picks by expert and
///    cuts each expert's run into items of at most `tile` pairs.
/// 2. [`ExpertRowKernels::rows_gate_up`] computes `silu(gate x) * (up x)` of every
///    pair and leaves it as f16 in the hidden buffer.
/// 3. [`ExpertRowKernels::rows_down`] multiplies the hidden values by down, scales by
///    the router weights and adds to the rows' sums with `red.add`, in fixed point
///    (64-bit integers, [`ExpertShape::rows_sum_bytes`], in units of 4^e / 2^32 for a row
///    whose activations were divided by 2^e): integers add up to the same bits in any
///    order, so a row's sum depends neither on the schedule nor on how its picks were
///    divided between calls.
/// 4. [`ExpertRowKernels::rows_sum_fold`] adds the rows' sums, rounded once to f32, to
///    their outputs, once every call has added to them ([`ExpertRowKernels::rows_sum_add`]
///    adds f32 sums computed elsewhere, such as the CPU's).
///
/// [`ExpertRowKernels::rows_experts`] runs stages 2 and 3. The plan does not depend on
/// where the experts are, so one plan serves several calls of stages 2 and 3 with
/// different address tables.
///
/// **The address table.** The kernels find an expert through a table of one device
/// address per expert (`u64`, 0 for none): the expert's *slot*, in which the gate
/// matrix starts at the slot's first byte, up at [`ExpertShape::up_offset`] and down
/// at [`ExpertShape::down_offset`], each in the file's quantized bytes. A slot of the
/// expert store, a place in transit memory or any other 16-byte aligned memory with
/// that layout will do, and the table can name different ones in each call: the
/// experts that are resident are read in place and the others from where they were
/// streamed to. An expert of the plan without an address is **not read**: its pairs add
/// nothing to the output, are counted in [`RowsPlan::missing_pairs`] and the expert is
/// flagged in [`RowsPlan::was_missing`].
///
/// **Arithmetic.** Weights are decoded to f16 and multiplied with f16 activations on
/// the tensor cores with f32 accumulation, so each product is the exact one up to the
/// f16 rounding of the weights and the activations (the activations are divided per
/// row by a power of two, see
/// [`Kernels::prepare_prefill_activations`](crate::Kernels::prepare_prefill_activations),
/// so that nothing overflows). The hidden values are f16 as well, with a power of two
/// scale per pair and 64 values. The value of a pair is the same bits whatever other
/// rows the call has.
///
/// **Types.** Every weight type has its kernels for gate and up and for down. IQ2_S,
/// IQ2_XXS, IQ1_M and IQ1_S as gate and up and Q2_0 as down have a decoder written for
/// these kernels (`kernels/expertrows_types.cuh`); every other type and role decodes with
/// the item decoder of the dense tile kernels (`kernels/expertrows_mm.cuh`), which holds
/// more in registers per step. `docs/dev/experiments/kernel-measurements.md` has the measured
/// times of each.
#[derive(Debug, Clone)]
pub struct ExpertRowKernels {
    device: Device,
    plan_small: Function,
    plan_count: Function,
    plan_offsets: Function,
    plan_scatter: Function,
    /// Per type of [`TYPES`]: the bytes of shared memory of its tables and the kernels by
    /// tile, for gate and up and for down.
    gate_up: Vec<(u64, [Function; 4])>,
    down: Vec<(u64, [Function; 4])>,
    /// Per type and tile the gate and up kernel of the activations that are not SwiGLU without a
    /// clamp, where that of `gate_up` computes nothing else (`ARES_ER_GATE_UP_TWO` in
    /// `kernels/expertrows_gate_up.cuh`).
    gate_up_any: Vec<[Option<Function>; 4]>,
    /// Whether these are the kernels for AMD's cards, which stage less in shared memory.
    amd: bool,
    sum_add: Function,
    sum_fold: Function,
    /// The kernels whose products are written once, which NVIDIA's cards have.
    tiles: Option<tiles::RowTiles>,
}

impl ExpertRowKernels {
    /// Loads the kernels on `device`.
    pub fn load(device: &Device) -> Result<Self> {
        let limit = u64::from(device.info().max_shared_per_block_optin);
        let amd = device.info().gfx.is_some();
        // The kernels of one type by tile, each allowed the shared memory `shared` gives.
        let tiled = |module: &Module, name: &str, shared: &dyn Fn(u32) -> u64| {
            let mut functions = Vec::with_capacity(ROWS_TILES.len());
            for (tile, suffix) in ROWS_TILES.into_iter().zip(ROWS_SUFFIXES) {
                let function = module.function(&format!("{name}_{suffix}"))?;
                let bytes = shared(tile);
                if bytes > limit {
                    return Err(invalid(
                        "many-row experts",
                        format!(
                            "{name} for {tile} pairs needs {bytes} bytes of shared memory; the \
                             device allows {limit}"
                        ),
                    ));
                }
                function.allow_dynamic_shared(bytes as u32)?;
                functions.push(function);
            }
            <[Function; 4]>::try_from(functions)
                .map_err(|_| invalid("many-row experts", "a kernel per tile".into()))
        };
        let modules = ROWS_IMAGES
            .iter()
            .map(|image| Module::built(device, image))
            .collect::<Result<Vec<_>>>()?;
        // The module that holds the kernels named `name`.
        let holder = |name: &str| -> Result<&Module> {
            for module in &modules {
                match module.function(&format!("{name}_n1")) {
                    Ok(_) => return Ok(module),
                    Err(Error::NoSuchKernel(_)) => {}
                    Err(error) => return Err(error),
                }
            }
            Err(invalid("many-row experts", format!("no module has the kernels {name}")))
        };
        let mut gate_up = Vec::with_capacity(TYPES.len());
        let mut gate_up_any = Vec::with_capacity(TYPES.len());
        let mut down = Vec::with_capacity(TYPES.len());
        for t in &TYPES {
            let (gate_up_table, down_table) = rows_table_bytes(t);
            let name = format!("ares_er_gate_up_{}", t.ty);
            let shared = |tile| rows_gate_up_shared(gate_up_table, tile, amd);
            let module = holder(&name)?;
            gate_up.push((gate_up_table, tiled(module, &name, &shared)?));
            let mut any = [None, None, None, None];
            for ((any, tile), suffix) in any.iter_mut().zip(ROWS_TILES).zip(ROWS_SUFFIXES) {
                match module.function(&format!("{name}_any_{suffix}")) {
                    Ok(function) => {
                        function.allow_dynamic_shared(shared(tile) as u32)?;
                        *any = Some(function);
                    }
                    Err(Error::NoSuchKernel(_)) => {}
                    Err(error) => return Err(error),
                }
            }
            gate_up_any.push(any);
            let name = format!("ares_er_down_{}", t.ty);
            let shared = |tile| rows_down_shared(down_table, tile, amd);
            down.push((down_table, tiled(holder(&name)?, &name, &shared)?));
        }
        let module = &modules[0];
        Ok(Self {
            device: device.clone(),
            plan_small: module.function("ares_er_plan_small")?,
            plan_count: module.function("ares_er_plan_count")?,
            plan_offsets: module.function("ares_er_plan_offsets")?,
            plan_scatter: module.function("ares_er_plan_scatter")?,
            gate_up,
            down,
            gate_up_any,
            amd,
            sum_add: module.function("ares_er_sum_add")?,
            sum_fold: module.function("ares_er_sum_fold")?,
            tiles: (!amd).then(|| tiles::RowTiles::load(device)).transpose()?,
        })
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    /// Checks what every call has to: the shape, the rows and the tile. Returns the
    /// number of pairs and the index of the tile.
    fn check_call(shape: &ExpertShape, n_rows: u32, tile: u32) -> Result<(u32, usize)> {
        shape.check_rows()?;
        let index = tile_index(tile)?;
        let pairs = n_rows.checked_mul(shape.top_k).filter(|p| n_rows > 0 && *p < 1 << 28);
        let Some(pairs) = pairs else {
            return Err(invalid(
                "many-row experts",
                format!("{n_rows} rows of {} picks; a call takes 1 to 2^28 pairs", shape.top_k),
            ));
        };
        Ok((pairs, index))
    }

    /// Builds the plan of `n_rows` rows from their route record.
    ///
    /// The record is the one the router writes
    /// ([`ExpertShape::record_bytes`] for 8 rows or less, in general): a header of 16
    /// bytes, then `n_rows * top_k` expert ids (`u32`, row `b`'s picks at
    /// `[b * top_k, (b + 1) * top_k)`) and `n_rows * top_k` weights (`f32`). Only
    /// those two arrays are read, so a record written by the picking kernel for a
    /// larger step has the same form. An id not below `n_experts` is dropped: the
    /// pair has no position and no kernel computes it.
    ///
    /// `token` goes into the plan's header ([`RowsPlan::token`]). The plan is
    /// `ExpertShape::rows_plan_bytes(n_rows, tile)` bytes.
    ///
    /// # Safety
    ///
    /// On the stream's device and alive until the launches have run: `record` must
    /// address the arrays above, 16-byte aligned; `plan` the plan's bytes, 16-byte
    /// aligned, overlapping neither.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn plan_rows(
        &self,
        stream: &Stream,
        shape: &ExpertShape,
        n_rows: u32,
        tile: u32,
        record: DevicePtr,
        plan: DevicePtr,
        token: u32,
    ) -> Result<()> {
        let (pairs, _) = Self::check_call(shape, n_rows, tile)?;
        check_align("route record", record, 16)?;
        check_align("plan", plan, 16)?;
        let block = [ROWS_PLAN_BLOCK, 1, 1];
        if pairs <= ROWS_PLAN_BLOCK {
            let args = Args::new()
                .ptr(record)
                .ptr(plan)
                .u32(shape.n_experts)
                .u32(pairs)
                .u32(shape.top_k)
                .u32(tile)
                .u32(token);
            // SAFETY: the argument list matches ares_er_plan_small.
            return unsafe { self.plan_small.launch(stream, [1, 1, 1], block, 0, args) };
        }
        let blocks = pairs.div_ceil(ROWS_PLAN_BLOCK);
        let args = Args::new()
            .ptr(record)
            .ptr(plan)
            .u32(shape.n_experts)
            .u32(pairs)
            .u32(shape.top_k)
            .u32(tile);
        // SAFETY: the argument list matches ares_er_plan_count.
        unsafe { self.plan_count.launch(stream, [blocks, 1, 1], block, 0, args)? };
        let args = Args::new().ptr(plan).u32(shape.n_experts).u32(pairs).u32(tile).u32(token);
        // SAFETY: the argument list matches ares_er_plan_offsets.
        unsafe { self.plan_offsets.launch(stream, [1, 1, 1], block, 0, args)? };
        let args = Args::new()
            .ptr(record)
            .ptr(plan)
            .u32(shape.n_experts)
            .u32(pairs)
            .u32(shape.top_k)
            .u32(tile);
        // SAFETY: the argument list matches ares_er_plan_scatter.
        unsafe { self.plan_scatter.launch(stream, [blocks, 1, 1], block, 0, args) }
    }

    /// Computes the hidden values (`silu(gate x) * (up x)`, or what the shape's activation makes)
    /// of every pair of the plan whose expert has an address, for the activations `act` of
    /// `n_rows` rows.
    ///
    /// `act` is the f16 form of [`Kernels::prepare_prefill_activations`](
    /// crate::Kernels::prepare_prefill_activations) for `n_embd` values per row
    /// ([`ExpertShape::rows_activation_bytes`]). `hidden` receives
    /// [`ExpertShape::rows_hidden_bytes`] bytes: the pair at sorted position `p` has its
    /// `n_ff` f16 values at `p * n_ff` (in the order [`ExpertRowKernels::rows_down`]
    /// reads, not the order of the matrix rows) and the power of two they were divided
    /// by at the scale rows behind them. The plan's `missing_pairs` is added to for
    /// every pair of an expert without an address.
    ///
    /// # Safety
    ///
    /// On the stream's device and alive until the launches have run: `addresses` must
    /// address `n_experts` `u64`, 8-byte aligned, each 0 or the address of a slot of the
    /// shape's layout (16-byte aligned, all three matrices readable) that nothing writes
    /// while the launch runs; `plan` the plan of these rows and this `tile` that
    /// [`ExpertRowKernels::plan_rows`] wrote; `act` and `hidden` the bytes above,
    /// 16-byte aligned, overlapping nothing else named here.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn rows_gate_up(
        &self,
        stream: &Stream,
        shape: &ExpertShape,
        n_rows: u32,
        tile: u32,
        addresses: impl Into<ExpertTable>,
        plan: DevicePtr,
        act: DevicePtr,
        hidden: DevicePtr,
    ) -> Result<()> {
        Self::check_call(shape, n_rows, tile)?;
        let form = self.rows_form(shape, tile);
        let plan = PlannedRows { form, ..PlannedRows::made(shape, plan, n_rows, tile) };
        // SAFETY: the caller's guarantees.
        unsafe { self.planned_gate_up(stream, shape, n_rows, plan, addresses.into(), act, hidden) }
    }

    /// [`ExpertRowKernels::rows_gate_up`] for the pairs of any plan: `hidden` holds those pairs' values
    /// ([`ExpertShape::pairs_hidden_bytes`]), `act` the activations of `n_rows` rows.
    #[allow(clippy::too_many_arguments)]
    unsafe fn planned_gate_up(
        &self,
        stream: &Stream,
        shape: &ExpertShape,
        n_rows: u32,
        plan: PlannedRows,
        addresses: ExpertTable,
        act: DevicePtr,
        hidden: DevicePtr,
    ) -> Result<()> {
        shape.check_rows()?;
        let needed = shape.pairs_hidden_bytes(u64::from(plan.pairs));
        if needed > plan.held {
            let what = format!(
                "the values of {} pairs take {needed} bytes, the buffer has {}",
                plan.pairs, plan.held
            );
            return Err(invalid("hidden values", what));
        }
        check_align("expert addresses", addresses.at, 8)?;
        check_align("plan", plan.at, 16)?;
        check_align("activations", act, 16)?;
        check_align("hidden values", hidden, 16)?;
        // SAFETY: the caller's guarantees.
        unsafe {
            match (self.route(shape, plan)?, &self.tiles) {
                (tiles::Route::Tiles { gate_up, .. }, Some(tiles)) => {
                    tiles.gate_up(gate_up, stream, shape, n_rows, plan, addresses, act, hidden)
                }
                _ => self.first_gate_up(stream, shape, n_rows, plan, addresses, act, hidden),
            }
        }
    }

    /// The kernels for a plan: both stages take the same form of hidden values from it.
    fn route(&self, shape: &ExpertShape, plan: PlannedRows) -> Result<tiles::Route> {
        match &self.tiles {
            Some(tiles) => tiles.route(shape, plan.tile, plan.form),
            None => Ok(tiles::Route::First),
        }
    }

    /// Gate and up by the first kernels: f16 rows, f32 sums.
    #[allow(clippy::too_many_arguments)]
    unsafe fn first_gate_up(
        &self,
        stream: &Stream,
        shape: &ExpertShape,
        n_rows: u32,
        plan: PlannedRows,
        addresses: ExpertTable,
        act: DevicePtr,
        hidden: DevicePtr,
    ) -> Result<()> {
        let index = tile_index(plan.tile)?;
        let PlannedRows { at: plan_at, pairs, items, tile, .. } = plan;
        let Some(ty) = types::index(shape.gate_ty) else {
            return Err(invalid("expert shape", "no many-row kernel for the types".into()));
        };
        let (table, kernels) = &self.gate_up[ty];
        let kernel = match &self.gate_up_any[ty][index] {
            Some(any) if shape.form.activation != Activation::PLAIN => any,
            _ => &kernels[index],
        };
        let geometry = || invalid("expert shape", "sizes overflow".into());
        let up_offset =
            u32::try_from(shape.up_offset().ok_or_else(geometry)?).map_err(|_| geometry())?;
        let (act_form, clamp) = shape.form.activation.code();
        let args = Args::new()
            .ptr(addresses.at)
            .u32(up_offset)
            .ptr(plan_at)
            .ptr(act)
            .ptr(act.offset(shape.rows_activation_scales_offset(n_rows)))
            .ptr(hidden)
            .ptr(hidden.offset(shape.pairs_hidden_scales_offset(u64::from(pairs))))
            .u32(shape.n_embd)
            .u32(shape.n_ff)
            .u32(shape.n_experts)
            .u32(pairs)
            .ptr(addresses.factors)
            .u32(act_form)
            .f32(clamp);
        let grid = [items, shape.pair_rows() / ROWS_WEIGHT_ROWS, 1];
        let shared = rows_gate_up_shared(*table, tile, self.amd) as u32;
        // SAFETY: the argument list matches the ares_er_gate_up_* kernels; the ranges
        // are the caller's guarantee.
        unsafe { kernel.launch(stream, grid, [ROWS_THREADS, 1, 1], shared, args) }
    }

    /// Multiplies the hidden values of every pair of the plan whose expert has an
    /// address by the expert's down matrix and the pair's router weight, and adds the
    /// product to the pair's row of `sum`, the rows' fixed-point sums
    /// ([`ExpertShape::rows_sum_bytes`]), with `red.add`. The sums are the same bits
    /// whatever the order of the adds; [`ExpertRowKernels::rows_sum_fold`] adds them to the
    /// rows' f32 outputs.
    ///
    /// # Safety
    ///
    /// Those of [`ExpertRowKernels::rows_gate_up`], and: `hidden` must hold what that
    /// wrote for this plan and these `addresses` (or for an address table with
    /// the same experts present); `sum` [`ExpertShape::rows_sum_bytes`] for `n_rows` rows,
    /// 8-byte aligned, overlapping nothing else named.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn rows_down(
        &self,
        stream: &Stream,
        shape: &ExpertShape,
        n_rows: u32,
        tile: u32,
        addresses: impl Into<ExpertTable>,
        plan: DevicePtr,
        act: DevicePtr,
        hidden: DevicePtr,
        sum: DevicePtr,
    ) -> Result<()> {
        Self::check_call(shape, n_rows, tile)?;
        let form = self.rows_form(shape, tile);
        let plan = PlannedRows { form, ..PlannedRows::made(shape, plan, n_rows, tile) };
        let addresses = addresses.into();
        // SAFETY: the caller's guarantees.
        unsafe { self.planned_down(stream, shape, n_rows, plan, addresses, act, hidden, sum) }
    }

    /// [`ExpertRowKernels::rows_down`] for the pairs of any plan, as
    /// [`ExpertRowKernels::planned_gate_up`].
    #[allow(clippy::too_many_arguments)]
    unsafe fn planned_down(
        &self,
        stream: &Stream,
        shape: &ExpertShape,
        n_rows: u32,
        plan: PlannedRows,
        addresses: ExpertTable,
        act: DevicePtr,
        hidden: DevicePtr,
        sum: DevicePtr,
    ) -> Result<()> {
        shape.check_rows()?;
        check_align("expert addresses", addresses.at, 8)?;
        check_align("plan", plan.at, 16)?;
        check_align("activations", act, 16)?;
        check_align("hidden values", hidden, 16)?;
        check_align("experts' sums", sum, 8)?;
        // SAFETY: the caller's guarantees.
        unsafe {
            match (self.route(shape, plan)?, &self.tiles) {
                (tiles::Route::Tiles { down, .. }, Some(tiles)) => {
                    tiles.down(down, stream, shape, n_rows, plan, addresses, act, hidden, sum)
                }
                _ => self.first_down(stream, shape, n_rows, plan, addresses, act, hidden, sum),
            }
        }
    }

    /// Down by the first kernels: f16 hidden values, f32 sums.
    #[allow(clippy::too_many_arguments)]
    unsafe fn first_down(
        &self,
        stream: &Stream,
        shape: &ExpertShape,
        n_rows: u32,
        plan: PlannedRows,
        addresses: ExpertTable,
        act: DevicePtr,
        hidden: DevicePtr,
        sum: DevicePtr,
    ) -> Result<()> {
        let index = tile_index(plan.tile)?;
        let PlannedRows { at: plan_at, pairs, items, tile, .. } = plan;
        let geometry = || invalid("expert shape", "sizes overflow".into());
        let down_offset =
            u32::try_from(shape.down_offset().ok_or_else(geometry)?).map_err(|_| geometry())?;
        let args = Args::new()
            .ptr(addresses.at)
            .u32(down_offset)
            .ptr(plan_at)
            .ptr(hidden)
            .ptr(hidden.offset(shape.pairs_hidden_scales_offset(u64::from(pairs))))
            .ptr(act.offset(shape.rows_activation_scales_offset(n_rows)))
            .ptr(sum)
            // No scratch and the atomic sum: the kernel's other branch is kept for the layout
            // nvcc gives it (`kernels/expertrows_down.cuh`).
            .ptr(DevicePtr::NULL)
            .u32(shape.n_ff)
            .u32(shape.n_embd)
            .u32(shape.n_experts)
            .u32(pairs)
            .u32(1)
            .ptr(addresses.factors);
        // The blocks of an item one after the other on NVIDIA's cards: each reads all its hidden
        // values, and finds more of them in the L2 cache. (The activations of gate and up are
        // few enough to stay there in any order.)
        let tiles = shape.n_embd / ROWS_WEIGHT_ROWS;
        let grid = if self.amd { [items, tiles, 1] } else { [tiles, items, 1] };
        let Some((table, kernels)) = types::index(shape.down_ty).map(|i| &self.down[i]) else {
            return Err(invalid("expert shape", "no many-row kernel for the types".into()));
        };
        let shared = rows_down_shared(*table, tile, self.amd) as u32;
        // SAFETY: the argument list matches the ares_er_down_* kernels.
        unsafe { kernels[index].launch(stream, grid, [ROWS_THREADS, 1, 1], shared, args) }
    }

    /// Stages 2 and 3: gate and up, then down.
    ///
    /// # Safety
    ///
    /// Those of [`ExpertRowKernels::rows_gate_up`] and [`ExpertRowKernels::rows_down`].
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn rows_experts(
        &self,
        stream: &Stream,
        shape: &ExpertShape,
        n_rows: u32,
        tile: u32,
        addresses: impl Into<ExpertTable>,
        plan: DevicePtr,
        act: DevicePtr,
        hidden: DevicePtr,
        sum: DevicePtr,
    ) -> Result<()> {
        let addresses = addresses.into();
        // SAFETY: the caller's guarantees are those of the functions called.
        unsafe {
            self.rows_gate_up(stream, shape, n_rows, tile, addresses, plan, act, hidden)?;
            self.rows_down(stream, shape, n_rows, tile, addresses, plan, act, hidden, sum)
        }
    }

    /// [`ExpertRowKernels::rows_experts`] for the pairs of `plan`, which the host may have written:
    /// `act` and `sum` are those of `n_rows` rows, among which the plan's rows are, and `hidden` holds
    /// `plan.held` bytes ([`ExpertRowKernels::planned_hidden_bytes`]). A plan whose hidden values take more is
    /// refused.
    ///
    /// # Safety
    ///
    /// Those of [`ExpertRowKernels::rows_gate_up`] and [`ExpertRowKernels::rows_down`], and the plan at
    /// `plan.at` must be of the layout its numbers say, with `plan.items` items or fewer and rows below `n_rows`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn planned_experts(
        &self,
        stream: &Stream,
        shape: &ExpertShape,
        n_rows: u32,
        plan: PlannedRows,
        addresses: impl Into<ExpertTable>,
        act: DevicePtr,
        hidden: DevicePtr,
        sum: DevicePtr,
    ) -> Result<()> {
        let addresses = addresses.into();
        // SAFETY: the caller's guarantees.
        unsafe {
            self.planned_gate_up(stream, shape, n_rows, plan, addresses, act, hidden)?;
            self.planned_down(stream, shape, n_rows, plan, addresses, act, hidden, sum)
        }
    }

    /// The bytes [`ExpertRowKernels::planned_experts`] needs for the hidden values of `pairs` pairs of
    /// `n_rows` rows.
    pub fn planned_hidden_bytes(shape: &ExpertShape, _n_rows: u32, pairs: u32) -> u64 {
        shape.pairs_hidden_bytes(u64::from(pairs))
    }

    /// Adds the f32 values of `n_rows` rows at `x` to their fixed-point sums at `sum` (as
    /// [`ExpertRowKernels::rows_down`] adds a product): sums of experts computed elsewhere,
    /// such as the CPU's. `factors` are the rows' factors, as their activations hold them
    /// ([`ExpertShape::rows_activation_scales_offset`]). The sums are the same bits whatever
    /// the order of the adds.
    ///
    /// # Safety
    ///
    /// On the stream's device and alive until the launch has run: `sum` must address
    /// `n_rows * n_embd` sums (8 bytes each, 8-byte aligned), `x` as many f32 values and
    /// `factors` `n_rows` f32 values, `sum` overlapping neither.
    pub unsafe fn rows_sum_add(
        &self,
        stream: &Stream,
        shape: &ExpertShape,
        n_rows: u32,
        factors: DevicePtr,
        sum: DevicePtr,
        x: DevicePtr,
    ) -> Result<()> {
        let values = Self::sum_values(shape, n_rows)?;
        if values == 0 {
            return Ok(());
        }
        check_align("experts' sums", sum, 8)?;
        let args = Args::new().ptr(sum).ptr(x).ptr(factors).u32(shape.n_embd).u32(values);
        // SAFETY: the argument list matches ares_er_sum_add; the ranges are the caller's
        // guarantee.
        unsafe { self.sum_add.launch(stream, [values.div_ceil(256), 1, 1], [256, 1, 1], 0, args) }
    }

    /// Adds the fixed-point sums of `n_rows` rows at `sum`, each rounded once to f32, to
    /// their f32 values at `out`: the rows' sums of the routed experts into the layer's
    /// output, once every [`ExpertRowKernels::rows_down`] and
    /// [`ExpertRowKernels::rows_sum_add`] of the layer has added to them. `factors` as for
    /// [`ExpertRowKernels::rows_sum_add`].
    ///
    /// # Safety
    ///
    /// On the stream's device and alive until the launch has run: `out` must address
    /// `n_rows * n_embd` f32 values, `sum` as many sums (8 bytes each, 8-byte aligned) and
    /// `factors` `n_rows` f32 values, `out` overlapping neither.
    pub unsafe fn rows_sum_fold(
        &self,
        stream: &Stream,
        shape: &ExpertShape,
        n_rows: u32,
        factors: DevicePtr,
        out: DevicePtr,
        sum: DevicePtr,
    ) -> Result<()> {
        let values = Self::sum_values(shape, n_rows)?;
        if values == 0 {
            return Ok(());
        }
        check_align("experts' sums", sum, 8)?;
        let args = Args::new().ptr(out).ptr(sum).ptr(factors).u32(shape.n_embd).u32(values);
        // SAFETY: the argument list matches ares_er_sum_fold; the ranges are the caller's
        // guarantee.
        unsafe { self.sum_fold.launch(stream, [values.div_ceil(256), 1, 1], [256, 1, 1], 0, args) }
    }

    /// The values of `n_rows` rows of the shape, if they fit in 32 bits.
    fn sum_values(shape: &ExpertShape, n_rows: u32) -> Result<u32> {
        n_rows.checked_mul(shape.n_embd).ok_or_else(|| {
            invalid("experts' sums", format!("{n_rows} rows of {} values", shape.n_embd))
        })
    }
}

impl ExpertShape {
    /// The route record of the decode kernels for up to [`MAX_BATCH`] rows, written on the
    /// host instead of by the router: the header, the ids and weights (every pick of a row
    /// with the same weight), and the groups (each picked expert once, ascending, with the
    /// rows that picked it and the slot `slot_of` gives it). `picks` has `top_k` experts for
    /// each row. For measurements, which need picks and no router.
    pub fn host_record(&self, picks: &[Vec<u32>], slot_of: &[i32]) -> Vec<u8> {
        let k = self.top_k as usize;
        let cap = picks.len() * k;
        let mut bytes = vec![0u8; self.record_bytes(picks.len() as u32) as usize];
        let mut put = |at: usize, v: u32| bytes[at..at + 4].copy_from_slice(&v.to_le_bytes());
        let mut groups: std::collections::BTreeMap<u32, (u32, [f32; MAX_BATCH as usize])> =
            Default::default();
        for (b, ids) in picks.iter().enumerate() {
            for (j, id) in ids.iter().enumerate() {
                let weight = 1.0 / k as f32;
                put(HEADER_BYTES + 4 * (b * k + j), *id);
                put(HEADER_BYTES + 4 * cap + 4 * (b * k + j), weight.to_bits());
                let entry = groups.entry(*id).or_insert((0, [0.0; MAX_BATCH as usize]));
                entry.0 |= 1 << b;
                entry.1[b] = weight;
            }
        }
        put(4, groups.len() as u32);
        put(12, cap as u32);
        let mut first_pair = 0;
        for (g, (expert, (mask, weight))) in groups.iter().enumerate() {
            let at = HEADER_BYTES + 8 * cap + GROUP_BYTES * g;
            put(at, *expert);
            put(at + 4, slot_of[*expert as usize] as u32);
            put(at + 8, *mask);
            put(at + 12, first_pair);
            for (b, w) in weight.iter().enumerate() {
                put(at + 16 + 4 * b, w.to_bits());
            }
            first_pair += mask.count_ones();
        }
        bytes
    }
}

impl ExpertRowKernels {
    /// The tile for a call of `n_rows` rows: the size of the items the plan cuts, which
    /// decides how many rows of activations a block of the tile kernels takes.
    ///
    /// The choice follows the number of pairs an expert gets on average, `n_rows * top_k /
    /// n_experts`: below 2.5 the smallest tile (an expert is picked by a row or two and a
    /// wider tile only adds columns of zeros to the tensor cores' work), below 10 the second
    /// (16), below 40 the third (32), else 64. Those limits are where the tiles crossed
    /// when timed on the recorded routes of Qwen3.8-Flash-Next on an RTX 4070 and an RTX
    /// 3060 (`examples/expert_rows_bench.rs`); they depend on the density of the routes
    /// and not on the card, which only shifts the times of all tiles together.
    pub fn tile_for(shape: &ExpertShape, n_rows: u32) -> u32 {
        let per_expert =
            f64::from(n_rows) * f64::from(shape.top_k) / f64::from(shape.n_experts.max(1));
        let index = [2.5, 10.0, 40.0].iter().filter(|limit| per_expert >= **limit).count();
        ROWS_TILES[index]
    }
}

fn check_rows(n_rows: u32) -> Result<()> {
    if n_rows == 0 || n_rows > MAX_BATCH {
        return Err(invalid(
            "expert kernels",
            format!("{n_rows} rows; one launch takes 1 to {MAX_BATCH}"),
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use ares_core::{Activation, RouterForm, Score};

    use super::*;

    fn flash_next(gate_ty: GgmlType) -> ExpertShape {
        ExpertShape {
            n_embd: 2560,
            n_ff: 640,
            n_experts: 512,
            top_k: 10,
            gate_ty,
            down_ty: GgmlType::Q2_0,
            form: ExpertForm::PLAIN,
        }
    }

    #[test]
    fn slot_layout_matches_the_file_sizes() {
        let shape = flash_next(GgmlType::IQ2_S);
        assert_eq!(shape.pair_bytes(), Some(524_800));
        assert_eq!(shape.down_bytes(), Some(460_800));
        assert_eq!(shape.expert_bytes(), Some(1_510_400));
        assert_eq!(shape.up_offset(), Some(524_800));
        assert_eq!(shape.down_offset(), Some(1_049_600));
        assert_eq!(shape.slot_bytes(), Some(1_510_400));
        assert_eq!(flash_next(GgmlType::IQ2_XXS).slot_bytes(), Some(1_305_600));
        assert_eq!(flash_next(GgmlType::IQ1_M).slot_bytes(), Some(1_177_600));
        assert!(shape.check().is_ok());
        assert_eq!(HostShare::SUM_OFFSET, 528);
        assert_eq!(shape.host_share_bytes(2), 528 + 2 * 2560 * 4);
        assert_eq!(HostShare::mark(0), 1);
    }

    #[test]
    fn an_expert_without_a_gate_is_a_pair_of_halves() {
        // Mistral 5 Nano: 768 values in, 4096 inside, two matrices in MXFP4.
        let form = ExpertForm {
            router: RouterForm { score: Score::Sigmoid, scale: 3.16, ..RouterForm::PLAIN },
            activation: Activation::SquaredRelu { bound: 16.0 },
            router_width: Some(3072),
        };
        let ty = GgmlType::MXFP4;
        let shape = ExpertShape {
            n_embd: 768,
            n_ff: 4096,
            n_experts: 512,
            top_k: 10,
            gate_ty: ty,
            down_ty: ty,
            form,
        };
        let up = ty.bytes_for(768).unwrap() * 4096;
        assert_eq!(shape.pair_rows(), 2048);
        assert_eq!(shape.pair_bytes(), Some(up / 2));
        assert_eq!(shape.up_offset(), Some(up / 2));
        assert_eq!(shape.expert_bytes(), Some(up + ty.bytes_for(4096).unwrap() * 768));
        assert_eq!(shape.router_bytes(), 4 * 512 * 3072);
        // With a gate the same widths are three matrices.
        let gated = ExpertShape { form: ExpertForm::PLAIN, ..shape };
        assert_eq!(gated.pair_bytes(), Some(up));
        assert_eq!(gated.router_bytes(), 4 * 512 * 768);
        let odd = ExpertShape { n_ff: 4096 + 32, ..shape };
        assert!(odd.check().is_err_and(|e| e.to_string().contains("without a gate")));
    }

    #[test]
    fn every_weight_type_is_taken_and_a_row_must_be_whole_blocks() {
        assert_eq!(ExpertShape::types().count(), 28);
        for ty in ExpertShape::types() {
            // Gate and up: rows of 2560 values are whole blocks of every type.
            assert!(flash_next(ty).check().is_ok(), "gate and up of {ty}");
            assert!(flash_next(ty).check_rows().is_ok(), "gate and up of {ty}, many rows");
            // Down: rows of 640 values are whole blocks of the types of up to 128 values.
            let mut shape = flash_next(GgmlType::IQ2_S);
            shape.down_ty = ty;
            assert_eq!(shape.check().is_ok(), 640 % ty.block_values() == 0, "down of {ty}");
            shape.n_ff = 768;
            assert!(shape.check_rows().is_ok(), "down of {ty} with rows of 768 values");
            let (gate_up, down) = rows_table_bytes(types::info(ty).unwrap());
            assert!(gate_up.is_multiple_of(16) && down.is_multiple_of(16), "{ty}");
        }
        // Mixed: any pair of types whose blocks divide the widths.
        let mut shape = flash_next(GgmlType::Q4_K);
        shape.down_ty = GgmlType::BF16;
        assert!(shape.check().is_ok());
        // What holds no weights.
        for ty in [GgmlType::I8, GgmlType::I32, GgmlType::F64, GgmlType::Q8_K, GgmlType::Q8_1] {
            assert!(flash_next(ty).check().is_err(), "{ty}");
        }
        let mut shape = flash_next(GgmlType::IQ2_S);
        shape.top_k = 17;
        assert!(shape.check().is_err());
        shape.top_k = 10;
        shape.n_ff = 600;
        assert!(shape.check().is_err());
        // Widths the decode kernels take and the many-row kernels do not.
        let narrow = ExpertShape { n_embd: 96, n_ff: 32, ..flash_next(GgmlType::Q4_0) };
        let narrow = ExpertShape { down_ty: GgmlType::Q4_0, ..narrow };
        assert!(narrow.check().is_ok() && narrow.check_rows().is_err());
    }

    #[test]
    fn the_plan_layout_is_what_the_kernels_compute() {
        // 1024 rows of ten picks over 512 experts, items of 32: the numbers are those
        // of `ares_er_layout` in kernels/expertrows_layout.cuh worked out by hand (the
        // device tests then check that the kernels write where the host reads).
        let layout = RowsPlanLayout::new(512, 10240, 32);
        assert_eq!(layout.max_items(), 512 + 320);
        assert_eq!(layout.items_at(), 2128);
        assert_eq!(layout.pair_row_at(), 2128 + 16 * 832);
        assert_eq!(layout.missing_at(), 138_320);
        assert_eq!(layout.bytes, 140_368 + 4 * 10 * 512);
        // Up to 1024 pairs there is one block and no block counts behind the plan.
        let small = RowsPlanLayout::new(512, 80, 8);
        assert_eq!(small.max_items(), 80 + 10);
        assert_eq!(small.bytes, small.block_counts_at());
    }

    #[test]
    fn the_sizes_of_the_buffers_of_many_rows_follow_the_shape() {
        assert_eq!(flash_next(GgmlType::IQ2_S).rows_hidden_bytes(2), 2 * 640 * 20 + 10 * 4 * 20);
    }

    #[test]
    fn amds_many_row_kernels_fit_their_shared_memory() {
        // hip/expert_rows.cuh: 276 and 272 bytes a row of the item behind the tables, in 64 KiB.
        assert_eq!(rows_gate_up_shared(4096, 64, true), 4096 + 64 * 276);
        assert_eq!(rows_down_shared(0, 8, true), 8 * 272);
        for t in &TYPES {
            let (gate_up, down) = rows_table_bytes(t);
            for tile in ROWS_TILES {
                assert!(rows_gate_up_shared(gate_up, tile, true) <= 65536, "{}", t.ty);
                assert!(rows_down_shared(down, tile, true) <= 65536, "{}", t.ty);
                let nvidia = rows_gate_up_shared(gate_up, tile, false);
                assert!(rows_gate_up_shared(gate_up, tile, true) < nvidia, "{}", t.ty);
            }
        }
    }

    #[test]
    fn the_tile_follows_the_pairs_per_expert() {
        let shape = flash_next(GgmlType::IQ2_S);
        let tiles: Vec<u32> = [1, 8, 64, 256, 1024, 4096, 16384]
            .iter()
            .map(|rows| ExpertRowKernels::tile_for(&shape, *rows))
            .collect();
        assert_eq!(tiles, [8, 8, 8, 16, 32, 64, 64]);
    }

    #[test]
    fn reads_a_record() {
        let shape = flash_next(GgmlType::IQ2_S);
        let mut bytes = vec![0u8; shape.record_bytes(1) as usize];
        let mut put = |at: usize, v: u32| bytes[at..at + 4].copy_from_slice(&v.to_le_bytes());
        put(0, 7);
        put(4, 1);
        put(8, 1);
        put(12, 10);
        put(16, 33);
        put(16 + 40, 0.5f32.to_bits());
        let group = 16 + 80;
        put(group, 33);
        put(group + 4, (-1i32) as u32);
        put(group + 8, 1);
        put(group + 16, 0.5f32.to_bits());
        let record = RouteRecord::parse(&bytes, 10, 1).expect("a record");
        assert_eq!((record.token(), record.n_groups(), record.n_missing()), (7, 1, 1));
        assert_eq!(record.ids(0).next(), Some(33));
        assert_eq!(record.weights(0).next(), Some(0.5));
        let group = record.groups().next().expect("one group");
        assert_eq!((group.expert, group.slot, group.rows, group.weight[0]), (33, None, 1, 0.5));
        assert!(RouteRecord::parse(&bytes, 10, 2).is_none());
    }
}
