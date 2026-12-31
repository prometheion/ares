//! The routed experts of a mixture of experts for any number of rows: the counterpart of
//! `ares_cuda::ExpertRowKernels` with the same entry points and the same plan, byte for byte.
//! Where the decode kernels ([`crate::ExpertKernels`]) take up to eight rows, these take as many
//! as there is memory for: prompts.
//!
//! A call goes through three stages, all on the device:
//!
//! 1. [`ExpertRowKernels::plan_rows`] (`shaders/expert_rows_plan.comp`) sorts the pairs of the
//!    rows' picks by expert and cuts each expert's run into items of at most `tile` pairs.
//! 2. [`ExpertRowKernels::rows_gate_up`] computes `silu(gate x) * (up x)` of every pair as f16
//!    into the hidden buffer.
//! 3. [`ExpertRowKernels::rows_down`] multiplies the hidden values by down, scales by the router
//!    weights and adds to the rows' sums atomically, in fixed point ([`ExpertShape::rows_sum_bytes`],
//!    the units of `ares_cuda`'s): integers add up to the same bits in any order.
//! 4. [`ExpertRowKernels::rows_sum_fold`] adds the rows' sums, rounded once to f32, to their
//!    outputs; [`ExpertRowKernels::rows_sum_add`] adds f32 sums computed elsewhere to them.
//!
//! Stages 2 and 3 are `shaders/expert_rows_head.glsl` and `expert_rows_core.glsl` over the
//! decoders of the dense tile kernels (`mmd_<type>.glsl`), so every weight type has them. They
//! come in the two families of the dense tile kernels, and the device's experts take the one its
//! dense f16 products take ([`crate::PrefillFamily`]: by the load's check of the matrices and its
//! probe): cooperative matrices of f16 with f32 sums, or tiles in shared memory.
//!
//! On a device whose decode kernels run in narrow warps and measured faster than the tiles
//! (`kernels/paths.rs`: Intel's integrated GPUs) stages 2 and 3 are `shaders/expert_runs.glsl` where
//! both of an expert's types are quantized: the integer products of the decode kernels, a weight
//! decoded once for 16 pairs. The hidden buffer then holds int8 codes, and the activations' behind
//! them. Its error is that of a decode step.
//!
//! The address table, the experts without an address and the arithmetic are CUDA's (read
//! `ares_cuda::ExpertRowKernels`), with two differences in what lies between the stages: the f16
//! activations are this backend's dense rows, and the hidden values are in the order of their
//! rows with an exponent (a signed byte) per 16 of them.

use std::sync::{Arc, Mutex};

use ares_core::GgmlType;

use crate::device::Device;
use crate::error::{Error, Result};
use crate::experts::ExpertShape;
use crate::instance::Physical;
use crate::kernels::{Kernels, grid_1d};
use crate::memory::{DevicePtr, ExpertTable};
use crate::module::{Args, ByActivation, Function, Lazy, Module};
use crate::prefill::{GENERIC, Prefill, PrefillKernels, PrefillPath};
use crate::stream::Stream;
use crate::weights::{check_alignment, image};

static PLAN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/expert_rows_plan.spv"));
static SUM: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/expert_rows_sum.spv"));

/// The sizes of an item the plan may be cut for: `ares_cuda::ROWS_TILES`.
pub const ROWS_TILES: [u32; 4] = [8, 16, 32, 64];

/// The pairs a workgroup of the tile kernels takes, by family (`ER_NT`, build.rs): an item of
/// fewer pairs runs on the smallest that holds it.
const MATRIX_PAIRS: [u32; 3] = [16, 32, 64];
const TILE_PAIRS: [u32; 2] = [32, 64];

/// The pairs of an item a workgroup of the kernels in narrow warps takes (`EXPERT_RUN` in build.rs),
/// and its hidden values or rows of down (`TILE` in `shaders/expert_runs.glsl`).
const RUN_PAIRS: u32 = 16;
const RUN_ROWS: u32 = 32;

/// Pairs a workgroup of the plan sorts (`PLAN_BLOCK` in `shaders/expert_rows_plan.glsl`).
const PLAN_BLOCK: u32 = 1024;

/// Weight rows of a workgroup of the tile kernels: hidden values of gate and up, and rows of
/// down.
const HIDDEN_ROWS: u32 = 32;
const DOWN_ROWS: u32 = 64;

/// Values of K of a step of the tile kernels.
const STEP: u32 = 64;

/// Hidden values that share an exponent (`HIDDEN_BLOCK` in the shader).
const HIDDEN_BLOCK: u32 = 16;

/// The shared memory of a workgroup of the tile kernels at 64 pairs
/// (`shaders/expert_rows_head.glsl`): two stages of two tiles of 64 rows of 36 words, a row
/// number and an exponent a pair, and the table of the types whose codes index 16 values.
const SHARED_BYTES: u32 = 2 * 2 * 64 * 36 * 4 + 2 * 64 * 4 + 16 * 32 * 4;

/// Bytes of the header of a plan and of an item.
const PLAN_HEADER_BYTES: u64 = 64;
const PLAN_ITEM_BYTES: u64 = 16;

/// Where the parts of a plan lie in its buffer: `ares_cuda::RowsPlanLayout`
/// (`shaders/expert_rows_plan.glsl`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RowsPlanLayout {
    n_experts: u32,
    n_pairs: u32,
    max_items: u32,
    /// Bytes of the whole plan.
    pub bytes: u64,
}

impl RowsPlanLayout {
    /// The layout of a plan of `n_pairs` pairs (rows times picks) over `n_experts` experts with
    /// items of at most `tile` pairs.
    pub fn new(n_experts: u32, n_pairs: u32, tile: u32) -> Self {
        let max_items = n_pairs.min(n_experts) + n_pairs / tile.max(1);
        let mut layout = Self { n_experts, n_pairs, max_items, bytes: 0 };
        let blocks = if n_pairs > PLAN_BLOCK {
            4 * u64::from(n_pairs.div_ceil(PLAN_BLOCK)) * u64::from(n_experts)
        } else {
            0
        };
        layout.bytes = layout.block_counts_at() + blocks;
        layout
    }

    /// The most items the plan can hold. The tile kernels are launched for this many; those past
    /// the plan's own count return at once.
    pub fn max_items(&self) -> u32 {
        self.max_items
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

/// A plan on the device as a call of the tile kernels takes it (`ares_cuda::PlannedRows`): one the
/// device made of the picks of all rows of the call, or one of any pairs of them that the host wrote.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PlannedRows {
    pub at: DevicePtr,
    /// The pairs its layout is made for.
    pub pairs: u32,
    /// The most pairs of an item, one of [`ROWS_TILES`].
    pub tile: u32,
    /// The bytes of the buffer the pairs' hidden values are written to.
    pub held: u64,
}

/// One item of a plan: up to a tile of the pairs of one expert.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RowsItem {
    pub expert: u32,
    /// The sorted position of the item's first pair.
    pub first: u32,
    pub count: u32,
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
    /// what [`ExpertShape::check`] asks, and widths in whole steps of those kernels.
    pub fn check_rows(&self) -> Result<()> {
        self.check()?;
        if !self.n_embd.is_multiple_of(STEP) || !self.pair_rows().is_multiple_of(STEP) {
            return Err(Error::invalid(
                "expert shape",
                format!(
                    "the many-row kernels take widths and inner widths in steps of {STEP} (twice \
                     that for an inner width without a gate), not {} and {}",
                    self.n_embd, self.n_ff
                ),
            ));
        }
        Ok(())
    }

    fn row_pairs(&self, n_rows: u32) -> u64 {
        u64::from(n_rows) * u64::from(self.top_k)
    }

    /// Bytes of the plan of `n_rows` rows with items of `tile` pairs.
    pub fn rows_plan_bytes(&self, n_rows: u32, tile: u32) -> u64 {
        RowsPlanLayout::new(self.n_experts, n_rows.saturating_mul(self.top_k), tile).bytes
    }

    /// Bytes of the hidden values of `n_rows` rows: `n_ff` f16 values for each pair, then (at the
    /// next multiple of 16 bytes) the exponents of their blocks of 16, a signed byte each. As many
    /// as CUDA's, which keeps an f32 per 64 values.
    pub fn rows_hidden_bytes(&self, n_rows: u32) -> u64 {
        self.pairs_hidden_bytes(self.row_pairs(n_rows))
    }

    /// [`ExpertShape::rows_hidden_bytes`] of any number of pairs.
    pub fn pairs_hidden_bytes(&self, pairs: u64) -> u64 {
        self.exponents_offset(pairs) + u64::from(self.n_ff / HIDDEN_BLOCK) * pairs
    }

    fn exponents_offset(&self, pairs: u64) -> u64 {
        (2 * u64::from(self.n_ff) * pairs).next_multiple_of(16)
    }

    /// Bytes of the fixed-point sums of the routed experts of `n_rows` rows that
    /// [`ExpertRowKernels::rows_down`] adds to: 8 bytes a value, `n_embd` values a row.
    pub fn rows_sum_bytes(&self, n_rows: u32) -> u64 {
        8 * u64::from(self.n_embd) * u64::from(n_rows)
    }

    /// Where the f32 factors of the rows lie in their activations
    /// ([`ExpertShape::rows_activation_bytes`]), one a row: the power of two each was divided by.
    /// They set the fixed point of the rows' sums.
    pub fn rows_activation_scales_offset(&self, n_rows: u32) -> u64 {
        self.rows_activation_bytes(n_rows) - 4 * u64::from(n_rows)
    }

    /// Bytes of the activations of `n_rows` rows as the many-row kernels read them: those of
    /// [`PrefillPath::F16`].
    pub fn rows_activation_bytes(&self, n_rows: u32) -> u64 {
        Prefill::activation_bytes(PrefillPath::F16, self.n_embd, n_rows)
    }
}

/// The kernels of a weight type, by the pairs a workgroup takes ([`family_pairs`]).
#[derive(Debug, Clone)]
struct Typed {
    ty: GgmlType,
    gate_up: ByActivation,
    down: Vec<Arc<Lazy>>,
}

/// The pairs a workgroup of the tile kernels takes, in the order of a [`Typed`]'s kernels.
fn family_pairs(family: PrefillKernels) -> &'static [u32] {
    match family {
        PrefillKernels::Cooperative => &MATRIX_PAIRS,
        PrefillKernels::Tiles => &TILE_PAIRS,
    }
}

/// The kernels in narrow warps (`shaders/expert_runs.glsl`), whose products are the decode kernels'
/// integer ones, on a device whose decode kernels run so.
#[derive(Debug, Clone)]
struct Runs {
    /// Quantizes the activation rows (`shaders/expert_runs_act.comp`).
    act: Arc<Lazy>,
    typed: Vec<RunKernels>,
    /// The types [`ExpertRowKernels::prepare`] found faster so than on the tiles.
    faster: Arc<Mutex<Vec<GgmlType>>>,
}

/// The kernels in narrow warps of one quantized type.
#[derive(Debug, Clone)]
struct RunKernels {
    ty: GgmlType,
    gate_up: ByActivation,
    down: Arc<Lazy>,
}

/// Where the parts of the hidden buffer lie for the kernels in narrow warps, in bytes: the codes of
/// the hidden values of the pairs, their (scale, sum) pairs, the codes of the activation rows and
/// theirs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct RunsLayout {
    hidden_pairs: u64,
    act: u64,
    act_pairs: u64,
    bytes: u64,
}

impl RunsLayout {
    /// The layout for `pairs` pairs of `n_rows` rows in a buffer of `held` bytes. `None` where it does not
    /// fit, or where that of all pairs of the rows takes more than the f16 form of their values: a call
    /// of fewer pairs then has the kernels of the whole, so what a pair is multiplied by does not
    /// depend on which other experts are there, and no call of fewer pairs needs a larger buffer.
    fn of(shape: &ExpertShape, n_rows: u32, pairs: u32, held: u64) -> Option<Self> {
        let all = shape.row_pairs(n_rows);
        let whole = Self::new(shape, n_rows, u32::try_from(all).ok()?);
        let layout = Self::new(shape, n_rows, pairs);
        (whole.bytes <= shape.pairs_hidden_bytes(all) && layout.bytes <= held).then_some(layout)
    }

    fn new(shape: &ExpertShape, n_rows: u32, pairs: u32) -> Self {
        let run = |rows: u64, n: u32| {
            let codes = (rows * u64::from(n)).next_multiple_of(16);
            (codes, (rows * u64::from(n / 32) * 8).next_multiple_of(16))
        };
        let (hidden_codes, hidden_pairs) = run(u64::from(pairs), shape.n_ff);
        let (act_codes, act_pairs) = run(u64::from(n_rows), shape.n_embd);
        let act = hidden_codes + hidden_pairs;
        Self {
            hidden_pairs: hidden_codes,
            act,
            act_pairs: act + act_codes,
            bytes: act + act_codes + act_pairs,
        }
    }
}

/// The kernels of the routed experts for any number of rows on one device (the module docs).
#[derive(Debug, Clone)]
pub struct ExpertRowKernels {
    device: Device,
    /// The codebooks of the i-quants stay with these kernels.
    kernels: Kernels,
    family: PrefillKernels,
    plan: Function,
    sum: Function,
    typed: Vec<Typed>,
    runs: Option<Runs>,
}

/// Refuses `pairs` pairs whose hidden values take more than the `held` bytes there are for them.
fn check_held(shape: &ExpertShape, pairs: u32, held: u64) -> Result<()> {
    let needed = shape.pairs_hidden_bytes(u64::from(pairs));
    if needed <= held {
        return Ok(());
    }
    let what =
        format!("the hidden values of {pairs} pairs take {needed} bytes, the buffer has {held}");
    Err(Error::invalid("many-row experts", what))
}

/// Why a device cannot run the many-row kernels, if it cannot, before anything is loaded on it.
fn unsupported(physical: &Physical) -> Option<String> {
    if let Some(reason) = &physical.quantized_unsupported {
        return Some(reason.clone());
    }
    if !physical.shader_float16 {
        return Some("it lacks shaderFloat16, in which they hold weights and activations".into());
    }
    if !physical.atomic_int64 {
        return Some(
            "it lacks shaderBufferInt64Atomics, with which they add the experts of a row".into(),
        );
    }
    if physical.max_shared_memory < SHARED_BYTES {
        return Some(format!(
            "its workgroups have {} bytes of shared memory, they need {SHARED_BYTES}",
            physical.max_shared_memory
        ));
    }
    if physical.max_workgroup_size < PLAN_BLOCK {
        return Some(format!(
            "the plan of a layer takes a workgroup of {PLAN_BLOCK} invocations, it runs {}",
            physical.max_workgroup_size
        ));
    }
    None
}

/// The types of `types` whose rows of a prompt the int8 path computes fastest, by `measure`. A
/// type whose measurement finds no memory keeps the tiles.
fn faster_types(
    types: impl IntoIterator<Item = GgmlType>,
    measure: impl Fn(GgmlType) -> Result<PrefillPath>,
) -> Result<Vec<GgmlType>> {
    let mut faster = Vec::new();
    for ty in types {
        match measure(ty) {
            Ok(PrefillPath::Int8) => {
                if !faster.contains(&ty) {
                    faster.push(ty);
                }
            }
            Ok(_) => {}
            Err(error) if error.is_out_of_memory() => {
                eprintln!(
                    "{ty}: the int8 measurement found no memory, so its rows of a prompt stay on \
                     the f16 tiles: {error}"
                );
            }
            Err(error) => return Err(error),
        }
    }
    Ok(faster)
}

impl ExpertRowKernels {
    /// Why `device` cannot run these kernels, if it cannot: they need the quantized weight
    /// kernels' features, f16 arithmetic, 64-bit atomics, 39424 bytes of shared memory and a
    /// workgroup of 1024.
    pub fn unsupported(device: &Device) -> Option<String> {
        unsupported(device.physical())
    }

    /// Loads the kernels on the device of `kernels`, in the family its dense f16 products take.
    /// The pipelines of the experts are made on their first launch or by
    /// [`ExpertRowKernels::prepare`].
    pub fn load(kernels: &Kernels) -> Result<Self> {
        let device = kernels.device();
        let refuse = |reason: String| Error::Unsupported {
            device: device.info().name.clone(),
            reason: format!("the many-row expert kernels cannot run: {reason}"),
        };
        if let Some(reason) = Self::unsupported(device) {
            return Err(refuse(reason));
        }
        let family = kernels
            .prefill_family()
            .filter(|_| kernels.has_prefill_path(PrefillPath::F16))
            .ok_or_else(|| refuse("the device has no f16 prefill kernels".into()))?
            .kernels;
        let sizes = |role: &str, name: &str| -> Result<Vec<Arc<Lazy>>> {
            let letter = match family {
                PrefillKernels::Cooperative => "m",
                PrefillKernels::Tiles => "t",
            };
            family_pairs(family)
                .iter()
                .map(|n| {
                    let image = image(&format!("expert_rows_{role}_{letter}{n}_{name}"))?;
                    Ok(match family {
                        PrefillKernels::Cooperative => Lazy::new_32(device, image),
                        PrefillKernels::Tiles => Lazy::new_any(device, image),
                    })
                })
                .collect()
        };
        let typed = GENERIC
            .iter()
            .map(|(ty, name, _)| {
                let gate_up = ByActivation::new(sizes("gate_up", name)?);
                Ok(Typed { ty: *ty, gate_up, down: sizes("down", name)? })
            })
            .collect::<Result<Vec<_>>>()?;
        let runs = (family == PrefillKernels::Tiles && device.runs_narrow_warps())
            .then(|| -> Result<Runs> {
                let lazy = |role: &str, ty: GgmlType| -> Result<Arc<Lazy>> {
                    let name = format!("expert_runs_{role}_{}", ty.name());
                    Ok(Lazy::new_narrow(device, image(&name)?))
                };
                let typed = GENERIC
                    .iter()
                    .filter(|(ty, ..)| ty.is_quantized())
                    .map(|(ty, ..)| {
                        Ok(RunKernels {
                            ty: *ty,
                            gate_up: ByActivation::new(vec![lazy("gate_up", *ty)?]),
                            down: lazy("down", *ty)?,
                        })
                    })
                    .collect::<Result<Vec<_>>>()?;
                let act = Lazy::new(device, image("expert_runs_act")?);
                Ok(Runs { act, typed, faster: Arc::default() })
            })
            .transpose()?;
        Ok(Self {
            device: device.clone(),
            kernels: kernels.clone(),
            runs,
            family,
            plan: Module::load(device, PLAN)?.function("main")?,
            sum: Module::load(device, SUM)?.function("main")?,
            typed,
        })
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    /// Which kernels compute the experts: on cooperative matrices or on tiles in shared memory.
    pub fn family(&self) -> PrefillKernels {
        self.family
    }

    fn typed(&self, ty: GgmlType) -> Result<&Typed> {
        self.typed
            .iter()
            .find(|t| t.ty == ty)
            .ok_or_else(|| Error::invalid("expert shape", format!("no many-row kernel for {ty}")))
    }

    /// Makes the kernels of the experts of `shapes` now, on all cores, so that no prompt pays for
    /// it.
    pub fn prepare(&self, shapes: &[ExpertShape]) -> Result<()> {
        // Which kernels a type's experts take is the choice of its dense products.
        if let Some(runs) = &self.runs {
            let types = shapes.iter().flat_map(|shape| [shape.gate_ty, shape.down_ty]);
            let measured = faster_types(types, |ty| {
                self.kernels.measure_prefill_path(ty).map(|choice| choice.path)
            })?;
            let mut faster = runs.faster.lock().unwrap_or_else(|e| e.into_inner());
            for ty in measured {
                if !faster.contains(&ty) {
                    faster.push(ty);
                }
            }
        }
        let mut all: Vec<&Arc<Lazy>> = Vec::new();
        for shape in shapes {
            if let Some((act, gate_up, down)) =
                self.run_kernels(shape, 1, shape.top_k, shape.rows_hidden_bytes(1))?
            {
                all.extend([act, gate_up, down]);
            }
        }
        for t in &self.typed {
            for shape in shapes.iter().filter(|s| s.gate_ty == t.ty) {
                for lazy in t.gate_up.of(shape.form.activation) {
                    if !all.iter().any(|other| Arc::ptr_eq(other, lazy)) {
                        all.push(lazy);
                    }
                }
            }
            if shapes.iter().any(|s| s.down_ty == t.ty) {
                all.extend(&t.down);
            }
        }
        crate::module::make_all(&self.device, &all)
    }

    /// The kernels in narrow warps for experts of `shape` (the activations', gate and up's, and
    /// down's), where the device has them, both types measured fastest on the int8 path
    /// ([`ExpertRowKernels::prepare`]) and a hidden buffer of `held` bytes takes the codes of `pairs` pairs
    /// of `n_rows` rows and those of the activations ([`RunsLayout::of`]); the f16 tiles compute the others.
    #[allow(clippy::type_complexity)]
    fn run_kernels(
        &self,
        shape: &ExpertShape,
        n_rows: u32,
        pairs: u32,
        held: u64,
    ) -> Result<Option<(&Arc<Lazy>, &Arc<Lazy>, &Arc<Lazy>)>> {
        let Some(runs) = &self.runs else { return Ok(None) };
        let of = |ty| runs.typed.iter().find(|kernels| kernels.ty == ty);
        let (Some(pair), Some(down)) = (of(shape.gate_ty), of(shape.down_ty)) else {
            return Ok(None);
        };
        let gate_up = &pair.gate_up.of(shape.form.activation)[0];
        let faster = runs.faster.lock().unwrap_or_else(|e| e.into_inner());
        let chosen = faster.contains(&shape.gate_ty) && faster.contains(&shape.down_ty);
        let fits = RunsLayout::of(shape, n_rows, pairs, held).is_some();
        Ok((chosen && fits).then_some((&runs.act, gate_up, &down.down)))
    }

    /// Whether a call of `n_rows` rows of experts of `shape` runs on the integer products of the
    /// decode kernels, once [`ExpertRowKernels::prepare`] has measured its types: with their error,
    /// about 1 % of a sum, and int8 codes in the hidden buffer.
    pub fn runs_int8(&self, shape: &ExpertShape, n_rows: u32) -> bool {
        let pairs = n_rows.saturating_mul(shape.top_k);
        let held = shape.rows_hidden_bytes(n_rows);
        self.run_kernels(shape, n_rows, pairs, held).is_ok_and(|kernels| kernels.is_some())
    }

    /// The bytes [`ExpertRowKernels::planned_experts`] needs for the hidden values of up to `pairs` pairs of
    /// up to `n_rows` rows: no fewer pairs of no fewer rows need more. Where all pairs of the rows are
    /// computed in int8, those are the bytes of the pairs' values, or if they are more of their codes and the
    /// activations' behind them.
    pub fn planned_hidden_bytes(shape: &ExpertShape, n_rows: u32, pairs: u32) -> u64 {
        let values = shape.pairs_hidden_bytes(u64::from(pairs));
        match RunsLayout::of(shape, n_rows, pairs, u64::MAX) {
            Some(runs) => values.max(runs.bytes),
            None => values,
        }
    }

    /// The tile for a call of `n_rows` rows: the pairs of the items the plan cuts, by how many
    /// pairs an expert gets on average. The limits are CUDA's
    /// (`ares_cuda::ExpertRowKernels::tile_for`: they follow the density of the routes, not the
    /// card), without the tile of 8, which no kernel here is made for.
    pub fn tile_for(shape: &ExpertShape, n_rows: u32) -> u32 {
        let per_expert =
            f64::from(n_rows) * f64::from(shape.top_k) / f64::from(shape.n_experts.max(1));
        match per_expert {
            p if p < 10.0 => 16,
            p if p < 40.0 => 32,
            _ => 64,
        }
    }

    /// Checks what every call has to: the shape, the rows and the tile. Returns the number of
    /// pairs.
    fn check_call(shape: &ExpertShape, n_rows: u32, tile: u32) -> Result<u32> {
        shape.check_rows()?;
        if !ROWS_TILES.contains(&tile) {
            return Err(Error::invalid(
                "many-row experts",
                format!("items of {tile} pairs; the plan cuts them at {ROWS_TILES:?}"),
            ));
        }
        n_rows.checked_mul(shape.top_k).filter(|p| n_rows > 0 && *p < 1 << 28).ok_or_else(|| {
            Error::invalid(
                "many-row experts",
                format!("{n_rows} rows of {} picks; a call takes 1 to 2^28 pairs", shape.top_k),
            )
        })
    }

    fn grid(&self, groups: u32) -> [u32; 3] {
        grid_1d(groups, self.device.physical().max_work_group_count[0])
    }

    /// Builds the plan of `n_rows` rows from their route record
    /// (`ares_cuda::ExpertRowKernels::plan_rows`): a header of 16 bytes, `n_rows * top_k` expert
    /// ids and as many f32 weights, as [`crate::ExpertKernels::pick_rows`] leaves them. A pair
    /// whose id is not below `n_experts` gets no position and is computed by no kernel.
    ///
    /// # Safety
    ///
    /// On the stream's device and alive until the launches have run: `record` must address the
    /// arrays above and `plan` [`ExpertShape::rows_plan_bytes`] bytes, both 16-byte aligned, and
    /// they must not overlap.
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
        let pairs = Self::check_call(shape, n_rows, tile)?;
        check_alignment("route record", record, 16)?;
        check_alignment("plan", plan, 16)?;
        let launch = |mode: u32, blocks: u32| {
            let args = Args::new()
                .ptr(record)
                .ptr(plan)
                .u32(shape.n_experts)
                .u32(pairs)
                .u32(shape.top_k)
                .u32(tile)
                .u32(token)
                .u32(mode);
            // SAFETY: the argument list matches expert_rows_plan.comp; the ranges are the
            // caller's guarantee.
            unsafe { self.plan.launch(stream, self.grid(blocks), args) }
        };
        if pairs <= PLAN_BLOCK {
            return launch(0, 1);
        }
        let blocks = pairs.div_ceil(PLAN_BLOCK);
        launch(1, blocks)?;
        launch(2, 1)?;
        launch(3, blocks)
    }

    /// The kernel of `sizes` for items of `tile` pairs.
    fn sized<'a>(&self, kernels: &'a [Arc<Lazy>], tile: u32) -> Result<&'a Function> {
        let mut sizes = family_pairs(self.family).iter().zip(kernels);
        let (_, lazy) = sizes
            .find(|(pairs, _)| **pairs >= tile)
            .ok_or_else(|| Error::invalid("many-row experts", "no kernel for the tile"))?;
        lazy.get()
    }

    /// Computes the hidden values of every pair of the plan whose expert has an address
    /// (`ares_cuda::ExpertRowKernels::rows_gate_up`), for the activations `act` of `n_rows` rows in
    /// the form of [`PrefillPath::F16`]. `hidden` receives [`ExpertShape::rows_hidden_bytes`]
    /// bytes. The pairs of an expert without an address are counted in the plan's header.
    ///
    /// # Safety
    ///
    /// On the stream's device and alive until the launch has run: `addresses` must address
    /// `n_experts` `u64`, 8-byte aligned, each 0 or the address of a slot of the shape's layout
    /// (16-byte aligned, all three matrices readable) that nothing writes while the launch runs;
    /// `plan` the plan of these rows and this `tile` that [`ExpertRowKernels::plan_rows`] wrote;
    /// `act` and `hidden` the bytes above, 16-byte aligned, overlapping nothing else named here.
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
        let pairs = Self::check_call(shape, n_rows, tile)?;
        let plan = PlannedRows { at: plan, pairs, tile, held: shape.rows_hidden_bytes(n_rows) };
        // SAFETY: the caller's guarantees.
        unsafe { self.planned_gate_up(stream, shape, n_rows, plan, addresses.into(), act, hidden) }
    }

    /// [`ExpertRowKernels::rows_gate_up`] for the pairs of any plan: `hidden` holds
    /// [`ExpertRowKernels::planned_hidden_bytes`], `act` the activations of `n_rows` rows.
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
        let PlannedRows { at: plan, pairs, tile, held } = plan;
        check_held(shape, pairs, held)?;
        check_alignment("expert addresses", addresses.at, 8)?;
        check_alignment("plan", plan, 16)?;
        check_alignment("activations", act, 16)?;
        check_alignment("hidden values", hidden, 16)?;
        let geometry = || Error::invalid("expert shape", "sizes overflow");
        let up_offset =
            u32::try_from(shape.up_offset().ok_or_else(geometry)?).map_err(|_| geometry())?;
        let (act_form, clamp) = shape.form.activation.code();
        let items = RowsPlanLayout::new(shape.n_experts, pairs, tile).max_items();
        if let Some((quantize, gate_up, _)) = self.run_kernels(shape, n_rows, pairs, held)? {
            let at = RunsLayout::new(shape, n_rows, pairs);
            let args = Args::new()
                .ptr(act)
                .ptr(act.offset(shape.rows_activation_scales_offset(n_rows)))
                .ptr(hidden.offset(at.act))
                .ptr(hidden.offset(at.act_pairs))
                .u32(shape.n_embd)
                .u32(n_rows);
            let values = shape.n_embd.checked_mul(n_rows).ok_or_else(geometry)?;
            // SAFETY: the argument list matches expert_runs_act.comp; the rows lie in `act` and
            // their codes in `hidden`, behind those of the hidden values.
            unsafe { quantize.get()?.launch(stream, self.grid(values.div_ceil(1024)), args)? };
            let args = Args::new()
                .ptr(addresses.at)
                .ptr(plan)
                .ptr(hidden.offset(at.act))
                .ptr(hidden.offset(at.act_pairs))
                .ptr(hidden)
                .ptr(hidden.offset(at.hidden_pairs))
                .ptr(self.kernels.quantized()?.tables())
                .u32(up_offset)
                .u32(shape.n_embd)
                .u32(shape.n_ff)
                .u32(shape.n_experts)
                .u32(pairs)
                .u32(tile)
                .ptr(addresses.factors)
                .u32(act_form)
                .f32(clamp);
            let tiles = shape.pair_rows() / RUN_ROWS;
            let grid = self.groups(items, tiles * tile.div_ceil(RUN_PAIRS))?;
            // SAFETY: the argument list matches expert_runs.glsl; the ranges are the caller's
            // guarantee.
            return unsafe { gate_up.get()?.launch(stream, grid, args) };
        }
        let args = Args::new()
            .ptr(addresses.at)
            .ptr(plan)
            .ptr(act)
            .ptr(act.offset(shape.rows_activation_scales_offset(n_rows)))
            .ptr(hidden)
            .ptr(hidden.offset(shape.exponents_offset(u64::from(pairs))))
            .ptr(self.kernels.quantized()?.tables())
            .u32(up_offset)
            .u32(shape.n_embd)
            .u32(shape.n_ff)
            .u32(shape.n_experts)
            .u32(pairs)
            .u32(tile)
            .ptr(addresses.factors)
            .u32(act_form)
            .f32(clamp);
        let kernel =
            self.sized(self.typed(shape.gate_ty)?.gate_up.of(shape.form.activation), tile)?;
        // SAFETY: the argument list matches expert_rows_head.glsl; the ranges are the caller's
        // guarantee.
        unsafe { kernel.launch(stream, self.groups(items, shape.pair_rows() / HIDDEN_ROWS)?, args) }
    }

    /// The grid of `items` items by `tiles` tiles of weight rows.
    fn groups(&self, items: u32, tiles: u32) -> Result<[u32; 3]> {
        items.checked_mul(tiles).map(|groups| self.grid(groups)).ok_or_else(|| {
            Error::invalid("many-row experts", format!("{items} items of {tiles} workgroups"))
        })
    }

    /// Multiplies the hidden values of every pair of the plan whose expert has an address by the
    /// expert's down matrix and the pair's router weight and adds the product to the pair's row of
    /// `sum`, the rows' fixed-point sums (`ares_cuda::ExpertRowKernels::rows_down`). `act` are the
    /// activations gate and up took: the factors of the rows are read of them.
    ///
    /// # Safety
    ///
    /// Those of [`ExpertRowKernels::rows_gate_up`], and: `hidden` must hold what that wrote for
    /// this plan and these `addresses` (or a table with the same experts present); `sum`
    /// [`ExpertShape::rows_sum_bytes`] bytes, 8-byte aligned, overlapping nothing else named.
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
        let pairs = Self::check_call(shape, n_rows, tile)?;
        let held = shape.rows_hidden_bytes(n_rows);
        let (plan, addresses) = (PlannedRows { at: plan, pairs, tile, held }, addresses.into());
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
        let PlannedRows { at: plan, pairs, tile, held } = plan;
        check_held(shape, pairs, held)?;
        check_alignment("expert addresses", addresses.at, 8)?;
        check_alignment("plan", plan, 16)?;
        check_alignment("hidden values", hidden, 16)?;
        check_alignment("activations", act, 16)?;
        check_alignment("experts' sums", sum, 8)?;
        let geometry = || Error::invalid("expert shape", "sizes overflow");
        let down_offset =
            u32::try_from(shape.down_offset().ok_or_else(geometry)?).map_err(|_| geometry())?;
        let items = RowsPlanLayout::new(shape.n_experts, pairs, tile).max_items();
        let run = self.run_kernels(shape, n_rows, pairs, held)?.map(|(_, _, down)| down);
        let beside = match run {
            Some(_) => RunsLayout::new(shape, n_rows, pairs).hidden_pairs,
            None => shape.exponents_offset(u64::from(pairs)),
        };
        let args = Args::new()
            .ptr(addresses.at)
            .ptr(plan)
            .ptr(hidden)
            .ptr(hidden.offset(beside))
            .ptr(sum)
            .ptr(act.offset(shape.rows_activation_scales_offset(n_rows)))
            .ptr(self.kernels.quantized()?.tables())
            .u32(down_offset)
            .u32(shape.n_ff)
            .u32(shape.n_embd)
            .u32(shape.n_experts)
            .u32(pairs)
            .u32(tile)
            .ptr(addresses.factors);
        if let Some(down) = run {
            let grid = self.groups(items, shape.n_embd / RUN_ROWS * tile.div_ceil(RUN_PAIRS))?;
            // SAFETY: the argument list matches expert_runs.glsl; the ranges are the caller's
            // guarantee.
            return unsafe { down.get()?.launch(stream, grid, args) };
        }
        let kernel = self.sized(&self.typed(shape.down_ty)?.down, tile)?;
        // SAFETY: as above.
        unsafe { kernel.launch(stream, self.groups(items, shape.n_embd / DOWN_ROWS)?, args) }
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

    /// [`ExpertRowKernels::rows_experts`] for the pairs of `plan`, which the host may have written
    /// (`ares_cuda::ExpertRowKernels::planned_experts`).
    ///
    /// # Safety
    ///
    /// Those of [`ExpertRowKernels::rows_gate_up`] and [`ExpertRowKernels::rows_down`]; the plan at
    /// `plan.at` must be of the layout its numbers say, with rows below `n_rows`, and `hidden` hold
    /// `plan.held` bytes. A plan whose hidden values take more is refused.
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

    /// Adds the f32 values of `n_rows` rows at `x` to their fixed-point sums at `sum`
    /// (`ares_cuda::ExpertRowKernels::rows_sum_add`): sums of experts computed elsewhere, such as
    /// the CPU's. `factors` are the rows' factors, as their activations hold them
    /// ([`ExpertShape::rows_activation_scales_offset`]).
    ///
    /// # Safety
    ///
    /// On the stream's device and alive until the launch has run: `sum` must address `n_rows *
    /// n_embd` sums (8 bytes each, 8-byte aligned), `x` as many f32 values and `factors` `n_rows`
    /// f32 values, `sum` overlapping neither.
    pub unsafe fn rows_sum_add(
        &self,
        stream: &Stream,
        shape: &ExpertShape,
        n_rows: u32,
        factors: DevicePtr,
        sum: DevicePtr,
        x: DevicePtr,
    ) -> Result<()> {
        // SAFETY: the caller's guarantees.
        unsafe { self.launch_sum(stream, shape, n_rows, factors, sum, x, 0) }
    }

    /// Adds the fixed-point sums of `n_rows` rows at `sum`, each rounded once to f32, to their f32
    /// values at `out` (`ares_cuda::ExpertRowKernels::rows_sum_fold`), once every
    /// [`ExpertRowKernels::rows_down`] and [`ExpertRowKernels::rows_sum_add`] of the layer has
    /// added to them.
    ///
    /// # Safety
    ///
    /// Those of [`ExpertRowKernels::rows_sum_add`], with `out` for `x`.
    pub unsafe fn rows_sum_fold(
        &self,
        stream: &Stream,
        shape: &ExpertShape,
        n_rows: u32,
        factors: DevicePtr,
        out: DevicePtr,
        sum: DevicePtr,
    ) -> Result<()> {
        // SAFETY: the caller's guarantees.
        unsafe { self.launch_sum(stream, shape, n_rows, factors, sum, out, 1) }
    }

    /// A launch of `shaders/expert_rows_sum.comp`.
    ///
    /// # Safety
    ///
    /// Those of [`ExpertRowKernels::rows_sum_add`].
    #[allow(clippy::too_many_arguments)]
    unsafe fn launch_sum(
        &self,
        stream: &Stream,
        shape: &ExpertShape,
        n_rows: u32,
        factors: DevicePtr,
        sum: DevicePtr,
        x: DevicePtr,
        mode: u32,
    ) -> Result<()> {
        let values = n_rows.checked_mul(shape.n_embd).ok_or_else(|| {
            Error::invalid("experts' sums", format!("{n_rows} rows of {} values", shape.n_embd))
        })?;
        if values == 0 {
            return Ok(());
        }
        check_alignment("experts' sums", sum, 8)?;
        let args = Args::new().ptr(sum).ptr(x).ptr(factors).u32(shape.n_embd).u32(values).u32(mode);
        // SAFETY: the argument list matches expert_rows_sum.comp; the ranges are the caller's.
        unsafe { self.sum.launch(stream, self.grid(values.div_ceil(256)), args) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A pass has one hidden buffer for all its launches, sized for the most pairs of its longest
    /// chunk. No launch of fewer pairs or rows writes past it, whichever kernels it takes, and it takes the
    /// kernels of the whole. Until 2026-12-30 512 rows of the made-up Qwen4 had 202 752 bytes and a round
    /// with fewer pairs wrote up to 286 640.
    #[test]
    fn no_launch_of_fewer_pairs_needs_a_larger_hidden_buffer() {
        let mut int8 = 0;
        for (n_embd, n_ff, top_k) in [
            (256, 64, 3),
            (128, 128, 4),
            (64, 32, 1),
            (2048, 32, 1),
            (2048, 512, 8),
            (2560, 640, 10),
            (768, 4096, 10),
            (4096, 1536, 8),
        ] {
            let shape = ExpertShape {
                n_embd,
                n_ff,
                n_experts: 512,
                top_k,
                gate_ty: GgmlType::Q4_0,
                down_ty: GgmlType::Q4_0,
                form: crate::ExpertForm::PLAIN,
            };
            for most_rows in [1u32, 9, 33, 100, 512, 1000, 8192] {
                let all = most_rows * top_k;
                for most in [all, all / 2 + 1, all.min(700)] {
                    let held = ExpertRowKernels::planned_hidden_bytes(&shape, most_rows, most);
                    for rows in [most_rows, most_rows.div_ceil(2), most_rows.min(7), 1] {
                        let whole = RunsLayout::of(&shape, rows, rows * top_k, u64::MAX).is_some();
                        let step = (most / 97).max(1) as usize;
                        for pairs in (1..=most.min(rows * top_k)).step_by(step).chain([most]) {
                            let pairs = pairs.min(rows * top_k);
                            let what = format!("{shape:?}: {pairs} pairs of {rows} rows in {held}");
                            check_held(&shape, pairs, held)
                                .unwrap_or_else(|e| panic!("{what}: {e}"));
                            let need = ExpertRowKernels::planned_hidden_bytes(&shape, rows, pairs);
                            assert!(need <= held, "{what}: {need}");
                            let runs = RunsLayout::of(&shape, rows, pairs, held);
                            assert_eq!(runs.is_some(), whole, "{what}: other kernels");
                            assert!(runs.as_ref().is_none_or(|runs| runs.bytes <= held), "{what}");
                            int8 += usize::from(runs.is_some());
                        }
                    }
                    let more = u32::try_from(held / shape.pairs_hidden_bytes(1) + 2).unwrap();
                    assert!(check_held(&shape, 2 * more, held).is_err(), "{shape:?}: {more}");
                }
            }
        }
        assert!(int8 > 1000, "{int8}: both kinds of kernels are among them");
    }

    /// A measurement that finds no memory keeps the type on the f16 tiles; another error is
    /// returned.
    #[test]
    fn a_type_that_cannot_be_measured_for_lack_of_memory_keeps_the_tiles() {
        let types = [GgmlType::I8, GgmlType::Q4_K, GgmlType::F16];
        let faster = faster_types(types, |ty| match ty {
            GgmlType::I8 | GgmlType::F16 => Ok(PrefillPath::Int8),
            GgmlType::Q4_K => {
                Err(Error::vk("vkAllocateMemory", ash::vk::Result::ERROR_OUT_OF_DEVICE_MEMORY))
            }
            other => panic!("unexpected type {other}"),
        })
        .expect("out of memory keeps the tiles");
        assert_eq!(faster, vec![GgmlType::I8, GgmlType::F16]);

        let error = faster_types(types, |ty| match ty {
            GgmlType::I8 | GgmlType::F16 => Ok(PrefillPath::Int8),
            GgmlType::Q4_K => {
                Err(Error::vk("vkAllocateMemory", ash::vk::Result::ERROR_INITIALIZATION_FAILED))
            }
            other => panic!("unexpected type {other}"),
        })
        .expect_err("another error is returned");
        assert!(
            matches!(
                error,
                Error::Vulkan { code, .. }
                    if code == ash::vk::Result::ERROR_INITIALIZATION_FAILED.as_raw()
            ),
            "{error}"
        );
    }

    /// Every weight type has its kernels in both roles, both families and every size.
    #[test]
    fn every_weight_type_has_its_many_row_kernels() {
        for ty in ExpertShape::types() {
            let (_, name, _) =
                GENERIC.iter().find(|(t, ..)| *t == ty).unwrap_or_else(|| panic!("{ty}"));
            for role in ["gate_up", "down"] {
                for (family, pairs) in [("m", &MATRIX_PAIRS[..]), ("t", &TILE_PAIRS[..])] {
                    for n in pairs {
                        let kernel = format!("expert_rows_{role}_{family}{n}_{name}");
                        assert!(image(&kernel).is_ok(), "{ty}: no {kernel}");
                    }
                }
            }
        }
    }

    /// The shared memory the host asks of a device is what the shaders declare.
    #[test]
    fn the_shared_memory_of_the_many_row_kernels_agrees_with_the_shaders() {
        let head = include_str!("../shaders/expert_rows_head.glsl");
        for line in [
            "const uint MT = 64;",
            "const uint ROW16 = 9;",
            "const uint ROW = ROW16 * 4;",
            "shared uint sa[2 * MT * ROW];",
            "shared uvec4 sb[2 * NT * ROW16];",
            "shared uint sb[2 * NT * ROW];",
            "shared uint pair_row[NT];",
            "shared int row_exponent[NT];",
        ] {
            assert!(head.contains(line), "expert_rows_head.glsl no longer says {line}");
        }
        assert!(include_str!("../shaders/mmd_common.glsl").contains("shared uint kvlut[16 * 32];"));
        assert_eq!(SHARED_BYTES, 39424);
        assert_eq!(MATRIX_PAIRS.last(), Some(&64));
        assert_eq!(TILE_PAIRS.last(), Some(&64));
    }
}
