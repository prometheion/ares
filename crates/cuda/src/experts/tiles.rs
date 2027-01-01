//! The many-row kernels whose products are written once (`kernels/expertrows_tile.cuh`), and the
//! measurement at load that chooses between them and the *first* kernels, which have a loop for each
//! role, f16 rows and f32 sums (`kernels/expertrows_gate_up.cuh`, `expertrows_down.cuh`).
//!
//! A call of the many-row kernels takes its rows in one of two forms ([`RowsForm`]): f16 values, or
//! bytes with a scale for every 128 of them. Of a form there are kernels for blocks of 8 to 64 pairs,
//! which take a plan of any tile apart (`ares_ert_item`), so gate and up and down each run the block
//! they are fastest with.
//!
//! **The choice** ([`RowTiles::measure`]) is made for each weight type in each role at each tile of a
//! plan: the time of every kernel that fits it, on experts of random bytes. Between the forms the
//! sum of both roles decides: the most exact of those within [`AS_FAST_WITHIN`] of the fastest. Bytes are
//! taken only from [`BYTES_TILE`] on, where an expert has ten pairs and more: those are prompts.
//! A step of reply rows alone keeps f16; a reply's row that rides in a step with a piece of a prompt takes
//! that step's form.

use std::sync::{Arc, Mutex};

use ares_core::GgmlType;

use super::{ExpertRowKernels, ExpertShape, PlannedRows, ROWS_TILES, RowsItem, RowsPlanLayout};
use crate::device::Device;
use crate::error::{Result, invalid};
use crate::kernels::Kernels;
use crate::kernels::types::{self, TypeInfo};
use crate::memory::{DeviceBuffer, DevicePtr, ExpertTable};
use crate::module::{Args, Function, Image, Module, image};
use crate::stream::{Event, Stream};

/// The modules, and the types whose kernels each has: those with a reader
/// (`kernels/expertrows_read.cuh`).
static MODULES: [(Image, &[GgmlType]); 4] = [
    (image!("expertrows_t1"), &[GgmlType::Q8_0, GgmlType::Q2_0, GgmlType::IQ1_M]),
    (image!("expertrows_t2"), &[GgmlType::IQ2_S, GgmlType::IQ2_XS, GgmlType::IQ2_XXS]),
    (image!("expertrows_t3"), &[GgmlType::IQ4_XS, GgmlType::IQ3_S, GgmlType::IQ3_XXS]),
    (image!("expertrows_t4"), &[GgmlType::Q4_K, GgmlType::Q5_K, GgmlType::Q6_K]),
];

/// The module with the kernel that makes bytes of the rows, of [`MODULES`].
const ROWS_MODULE: usize = 0;

/// The module with the kernels of `ty`, of [`MODULES`]; `None` for a type without a reader.
fn module_of(ty: GgmlType) -> Option<usize> {
    MODULES.iter().position(|(_, types)| types.contains(&ty))
}

/// Threads of a block, and the rows of weights its four warps hold: two strips of 64.
const THREADS: u32 = 128;
const STRIPS: u32 = 2;
const STRIP_ROWS: u32 = 64;
/// Values of K a stage holds, which have one scale in a row of bytes and in the hidden values.
const CHUNK: u32 = 128;

/// The chunks of a row a warp of the kernel that makes bytes of it takes (`ARES_ERT_ROW_CHUNKS`).
const ROW_CHUNKS: u32 = 4;

/// The smallest tile of a plan whose rows may be bytes.
pub const BYTES_TILE: u32 = 32;

/// Of the forms within this of the fastest the most exact is taken.
const AS_FAST_WITHIN: f32 = 1.05;

/// The form in which a call of the many-row kernels takes its rows
/// ([`ExpertRowKernels::rows_form`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum RowsForm {
    /// f16 values, as [`Kernels::prepare_prefill_activations`] leaves them for
    /// [`PrefillPath::F16`](crate::PrefillPath::F16).
    #[default]
    Halves,
    /// Signed bytes with a scale for every 128 values.
    Bytes,
}

/// The parts of the rows of a form, each `bytes` a row from `at` on: where a caller that puts the rows of
/// several calls together copies them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RowsSection {
    pub at: u64,
    pub bytes: u64,
}

/// One kernel of every type: its form, the pairs of a block over 8, and its stages of rows
/// (`ARES_ERT_TYPE` in `kernels/expertrows_tile.cuh` has the same list).
#[derive(Clone, Copy, Debug)]
struct Kind {
    form: RowsForm,
    eights: u32,
    stages: u32,
}

const fn kind(form: RowsForm, eights: u32, stages: u32) -> Kind {
    Kind { form, eights, stages }
}

const GATE_UP: [Kind; 6] = [
    kind(RowsForm::Halves, 1, 3),
    kind(RowsForm::Halves, 2, 2),
    kind(RowsForm::Halves, 4, 2),
    kind(RowsForm::Bytes, 2, 3),
    kind(RowsForm::Bytes, 4, 2),
    kind(RowsForm::Bytes, 8, 3),
];

/// Down has no block of 64 pairs: two of 32 were as fast or faster with every type.
const DOWN: [Kind; 5] = [
    kind(RowsForm::Halves, 1, 3),
    kind(RowsForm::Halves, 2, 2),
    kind(RowsForm::Halves, 4, 2),
    kind(RowsForm::Bytes, 2, 3),
    kind(RowsForm::Bytes, 4, 2),
];

impl Kind {
    fn pairs(&self) -> u32 {
        8 * self.eights
    }

    /// The end of the kernel's name, for a type.
    fn name(&self, role: &str, ty: GgmlType) -> String {
        let form = if self.form == RowsForm::Bytes { "b" } else { "h" };
        format!("ares_ert_{role}_{form}{}_{ty}", self.eights)
    }

    /// The dynamic shared memory of a block: `AresErtRoom` and what each role puts behind it.
    fn shared(&self, t: &TypeInfo, down: bool) -> u64 {
        let table = super::rows_table_bytes(t).1;
        let pairs = u64::from(self.pairs());
        let row = if self.form == RowsForm::Bytes { 128 } else { 256 };
        let weights = weights_pitch(t.ty) * u64::from(STRIPS * STRIP_ROWS) + 16;
        let own = if down { 8 } else { 16 };
        table + u64::from(self.stages) * pairs * (row + 4) + weights + pairs * (4 + own)
    }
}

/// From one row of weights to the next in shared memory (`ErRoom::PITCH` in
/// `kernels/expertrows_read.cuh`): the 16-byte pieces that can hold a unit of it, an odd number.
fn weights_pitch(ty: GgmlType) -> u64 {
    let (values, block) = (u64::from(ty.block_values()), u64::from(ty.block_bytes()));
    let bytes = values.max(u64::from(CHUNK)) / values * block;
    let step = 1u64 << bytes.trailing_zeros().min(4);
    ((16 - step + bytes).div_ceil(16) | 1) * 16
}

/// A kernel a device holds: its type, whether it is down's, its place in [`GATE_UP`] or [`DOWN`], and the
/// shared memory it is launched with.
#[derive(Debug, Clone)]
struct Fetched {
    ty: GgmlType,
    down: bool,
    at: usize,
    function: Function,
    shared: u32,
}

/// What was measured of a type in a role at a tile of a plan: microseconds of the first kernel and of the
/// fastest of each form, with its place in the role's list.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Timed {
    first: f32,
    halves: (u8, f32),
    bytes: (u8, f32),
}

impl Timed {
    /// The place of the fastest kernel of `form` in the role's list.
    fn best(&self, form: RowsForm) -> usize {
        usize::from(if form == RowsForm::Bytes { self.bytes.0 } else { self.halves.0 })
    }
}

/// The times of a type in a role, one for each of [`ROWS_TILES`].
type Role = [Timed; ROWS_TILES.len()];

/// What a role's times depend on, and the device.
#[derive(Clone, Copy, Debug, PartialEq)]
struct RoleKey {
    ordinal: u32,
    down: bool,
    ty: GgmlType,
    n_embd: u32,
    n_ff: u32,
    plain: bool,
}

/// Every role measured in this process: a part opened again, or a model, takes the first measurement.
static MEASURED: Mutex<Vec<(RoleKey, Role)>> = Mutex::new(Vec::new());

/// The forms that tests gave experts of a shape on a device ([`ExpertRowKernels::assume`]).
static ASSUMED: Mutex<Vec<(u32, ExpertShape, RowsForm)>> = Mutex::new(Vec::new());

/// What decides a shape's kernels.
#[derive(Clone, Copy, Debug)]
enum Known {
    /// The times of its two roles.
    Measured(Role, Role),
    /// A test's word.
    Assumed(RowsForm),
}

/// What was chosen for experts of a shape at a tile of a plan ([`ExpertRowKernels::rows_choice`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RowsChoice {
    /// Microseconds of the probe's layer with the first kernels (f16 and f32 sums), the written-once ones
    /// on f16 (f16 sums) and on bytes.
    pub us: [f32; 3],
    /// Which of the three is the most exact within 5 % of the fastest.
    pub chosen: usize,
}

impl RowsChoice {
    fn of(us: [f32; 3], tile: u32) -> Self {
        let open = |i: usize| i != 2 || tile >= BYTES_TILE;
        let least = (0..3).filter(|i| open(*i)).map(|i| us[i]).fold(f32::INFINITY, f32::min);
        let chosen = (0..3).find(|i| open(*i) && us[*i] <= least * AS_FAST_WITHIN).unwrap_or(0);
        Self { us, chosen }
    }

    /// Whether the first kernels take a plan of f16 rows: as chosen, and where bytes were chosen and the
    /// plan is of f16 rows all the same, the better of the two f16 families.
    fn first_of_halves(&self) -> bool {
        match self.chosen {
            0 => true,
            1 => false,
            _ => self.us[0] <= self.us[1] * AS_FAST_WITHIN,
        }
    }
}

/// The kernels of the loop that is written once, on a device of NVIDIA's. A kernel's code takes VRAM
/// from when it is asked for by name, so only those of the types that are measured are.
#[derive(Debug, Clone)]
pub(super) struct RowTiles {
    modules: Vec<Module>,
    as_bytes: Function,
    fetched: Arc<Mutex<Vec<Fetched>>>,
    /// The shapes whose kernels are decided.
    known: Arc<Mutex<Vec<(ExpertShape, Known)>>>,
    /// A form every call takes, whatever was measured: for tests and benches.
    forced: Option<RowsForm>,
}

/// The kernels of a call: the first ones, or one of each list.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Route {
    First,
    Tiles { form: RowsForm, gate_up: usize, down: usize },
}

impl RowTiles {
    pub(super) fn load(device: &Device) -> Result<Self> {
        let modules = MODULES
            .iter()
            .map(|(image, _)| Module::built(device, image))
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            as_bytes: modules[ROWS_MODULE].function("ares_ert_rows_as_bytes")?,
            modules,
            fetched: Arc::default(),
            known: Arc::default(),
            forced: None,
        })
    }

    pub(super) fn force(&mut self, form: RowsForm) {
        self.forced = Some(form);
    }

    /// Whether the kernels exist for experts of `shape`: both types have a reader, and the widths are
    /// whole chunks.
    fn fit(shape: &ExpertShape) -> bool {
        module_of(shape.gate_ty).is_some()
            && module_of(shape.down_ty).is_some()
            && shape.n_embd.is_multiple_of(CHUNK)
            && shape.n_ff.is_multiple_of(CHUNK)
            && shape.n_embd <= ROW_CHUNKS * CHUNK * 32
    }

    fn known(&self, shape: &ExpertShape) -> Option<Known> {
        let known = self.known.lock().unwrap_or_else(|e| e.into_inner());
        known.iter().find(|(s, _)| s == shape).map(|(_, known)| *known)
    }

    /// The form every call for experts of `shape` takes: a test's word.
    fn told(&self, shape: &ExpertShape) -> Option<RowsForm> {
        self.forced.or(match self.known(shape) {
            Some(Known::Assumed(form)) => Some(form),
            _ => None,
        })
    }

    pub(super) fn choice(&self, shape: &ExpertShape, tile: u32) -> Option<RowsChoice> {
        let at = super::tile_index(tile).ok()?;
        match self.known(shape)? {
            Known::Assumed(form) => {
                let chosen = if form == RowsForm::Bytes { 2 } else { 1 };
                Some(RowsChoice { us: [0.0; 3], chosen })
            }
            Known::Measured(gate_up, down) => {
                let (g, d) = (gate_up[at], down[at]);
                let us = [g.first + d.first, g.halves.1 + d.halves.1, g.bytes.1 + d.bytes.1];
                Some(RowsChoice::of(us, tile))
            }
        }
    }

    /// The form of the rows of a call of `shape` whose plan's largest items have `tile` pairs.
    pub(super) fn form(&self, shape: &ExpertShape, tile: u32) -> RowsForm {
        match self.told(shape) {
            _ if !Self::fit(shape) => RowsForm::Halves,
            Some(form) => form,
            None if self.choice(shape, tile).is_some_and(|c| c.chosen == 2) => RowsForm::Bytes,
            None => RowsForm::Halves,
        }
    }

    /// The kernels for a plan of `tile` of rows in `form`.
    pub(super) fn route(&self, shape: &ExpertShape, tile: u32, form: RowsForm) -> Result<Route> {
        let at = super::tile_index(tile)?;
        if !Self::fit(shape) {
            return match form {
                RowsForm::Halves => Ok(Route::First),
                RowsForm::Bytes => {
                    Err(invalid("many-row experts", "no kernels for rows of bytes".into()))
                }
            };
        }
        // f16 rows serve both families: the first where nothing was measured, or where they were chosen.
        let first = self.told(shape).is_none()
            && form == RowsForm::Halves
            && self.choice(shape, tile).is_none_or(|choice| choice.first_of_halves());
        if first {
            return Ok(Route::First);
        }
        let (gate_up, down) = match self.known(shape) {
            Some(Known::Measured(g, d)) => (g[at].best(form), d[at].best(form)),
            _ => (nearest(&GATE_UP, form, tile), nearest(&DOWN, form, tile)),
        };
        Ok(Route::Tiles { form, gate_up, down })
    }

    /// Makes the rows of `form` of `n_rows` rows of `n_embd` f32 values ([`sections`]).
    ///
    /// # Safety
    ///
    /// `values` and `rows` must be alive on the stream's device until the launch has run and hold the
    /// rows, `rows` [`ExpertShape::rows_activation_bytes`].
    pub(super) unsafe fn rows_as_bytes(
        &self,
        stream: &Stream,
        shape: &ExpertShape,
        n_rows: u32,
        values: DevicePtr,
        rows: DevicePtr,
    ) -> Result<()> {
        let [codes, scales, factors] = sections(shape, RowsForm::Bytes, n_rows);
        let args = Args::new()
            .ptr(values)
            .ptr(rows.offset(codes.at))
            .ptr(rows.offset(scales.at))
            .ptr(rows.offset(factors.at))
            .u32(shape.n_embd);
        let threads = (shape.n_embd / CHUNK * 32).min(1024);
        // SAFETY: the argument list matches ares_ert_rows_as_bytes; the ranges are the caller's.
        unsafe { self.as_bytes.launch(stream, [n_rows, 1, 1], [threads, 1, 1], 0, args) }
    }

    /// Gate and up of a plan with kernel `at` of [`GATE_UP`].
    ///
    /// # Safety
    ///
    /// Those of [`ExpertRowKernels::planned_experts`], `act` in the kernel's form.
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn gate_up(
        &self,
        at: usize,
        stream: &Stream,
        shape: &ExpertShape,
        n_rows: u32,
        plan: PlannedRows,
        addresses: ExpertTable,
        act: DevicePtr,
        hidden: DevicePtr,
    ) -> Result<()> {
        let kind = &GATE_UP[at];
        let (function, shared) = self.kernel(shape.gate_ty, false, at)?;
        let geometry = || invalid("expert shape", "sizes overflow".into());
        let up_offset =
            u32::try_from(shape.up_offset().ok_or_else(geometry)?).map_err(|_| geometry())?;
        let [_, scales, factors] = sections(shape, kind.form, n_rows);
        let (act_form, clamp) = shape.form.activation.code();
        let args = Args::new()
            .ptr(addresses.at)
            .u32(up_offset)
            .ptr(plan.at)
            .ptr(act)
            .ptr(act.offset(scales.at))
            .ptr(act.offset(factors.at))
            .ptr(hidden)
            .ptr(hidden.offset(hidden_scales_at(shape, kind.form, plan.pairs)))
            .u32(shape.n_embd)
            .u32(shape.n_ff)
            .u32(shape.n_experts)
            .u32(plan.pairs)
            .u32(plan.tile)
            .ptr(addresses.factors)
            .u32(act_form)
            .f32(clamp);
        let grid = [plan.items * (plan.tile / kind.pairs()).max(1), shape.n_ff / CHUNK, 1];
        // SAFETY: the argument list matches ARES_ERT_GATE_UP; the ranges are the caller's.
        unsafe { function.launch(stream, grid, [THREADS, 1, 1], shared, args) }
    }

    /// Down of a plan with kernel `at` of [`DOWN`].
    ///
    /// # Safety
    ///
    /// Those of [`ExpertRowKernels::planned_experts`]; `hidden` as [`RowTiles::gate_up`] left it in the
    /// kernel's form.
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn down(
        &self,
        at: usize,
        stream: &Stream,
        shape: &ExpertShape,
        n_rows: u32,
        plan: PlannedRows,
        addresses: ExpertTable,
        act: DevicePtr,
        hidden: DevicePtr,
        sum: DevicePtr,
    ) -> Result<()> {
        let kind = &DOWN[at];
        let (function, shared) = self.kernel(shape.down_ty, true, at)?;
        let geometry = || invalid("expert shape", "sizes overflow".into());
        let down_offset =
            u32::try_from(shape.down_offset().ok_or_else(geometry)?).map_err(|_| geometry())?;
        let [.., factors] = sections(shape, kind.form, n_rows);
        let strips = shape.n_embd / (STRIPS * STRIP_ROWS);
        let args = Args::new()
            .ptr(addresses.at)
            .u32(down_offset)
            .ptr(plan.at)
            .ptr(hidden)
            .ptr(hidden.offset(hidden_scales_at(shape, kind.form, plan.pairs)))
            .ptr(act.offset(factors.at))
            .ptr(sum)
            .u32(shape.n_ff)
            .u32(shape.n_embd)
            .u32(shape.n_experts)
            .u32(plan.pairs)
            .u32(plan.tile)
            .u32(DOWN_PASSES)
            .ptr(addresses.factors);
        // The blocks of an item one after the other: each reads all its hidden values, and finds more
        // of them in the L2 cache.
        let parts = (plan.tile / kind.pairs()).max(1);
        let grid = [strips.div_ceil(DOWN_PASSES), plan.items * parts, 1];
        // SAFETY: the argument list matches ARES_ERT_DOWN; the ranges are the caller's.
        unsafe { function.launch(stream, grid, [THREADS, 1, 1], shared, args) }
    }

    /// The kernel `at` of a role's list for `ty`, asked of its module the first time.
    fn kernel(&self, ty: GgmlType, down: bool, at: usize) -> Result<(Function, u32)> {
        let mut fetched = self.fetched.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(f) = fetched.iter().find(|f| (f.ty, f.down, f.at) == (ty, down, at)) {
            return Ok((f.function.clone(), f.shared));
        }
        let (Some(module), Some(info)) = (module_of(ty), types::index(ty)) else {
            return Err(invalid("expert shape", "no many-row kernel for the types".into()));
        };
        let (role, kind) = if down { ("down", &DOWN[at]) } else { ("gate_up", &GATE_UP[at]) };
        let shared = kind.shared(&types::TYPES[info], down) as u32;
        let function = self.modules[module].function(&kind.name(role, ty))?;
        function.allow_dynamic_shared(shared)?;
        fetched.push(Fetched { ty, down, at, function: function.clone(), shared });
        Ok((function, shared))
    }

    /// Measures both roles of `shape`, once for each in the process, and keeps the times for
    /// [`RowTiles::route`]. Nothing for a shape the kernels do not fit.
    pub(super) fn measure(&self, kernels: &ExpertRowKernels, shape: &ExpertShape) -> Result<()> {
        if !Self::fit(shape) || self.known(shape).is_some() {
            return Ok(());
        }
        let ordinal = kernels.device().ordinal();
        let assumed = ASSUMED.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((.., form)) = assumed.iter().find(|(d, s, _)| *d == ordinal && s == shape) {
            let mut known = self.known.lock().unwrap_or_else(|e| e.into_inner());
            known.push((*shape, Known::Assumed(*form)));
            return Ok(());
        }
        drop(assumed);
        let key = |down: bool| RoleKey {
            ordinal,
            down,
            ty: if down { shape.down_ty } else { shape.gate_ty },
            n_embd: shape.n_embd,
            n_ff: shape.n_ff,
            plain: shape.form.activation == ares_core::Activation::PLAIN,
        };
        let known = |down: bool| {
            let measured = MEASURED.lock().unwrap_or_else(|e| e.into_inner());
            measured.iter().find(|(k, _)| *k == key(down)).map(|(_, role)| *role)
        };
        let mut roles = [known(false), known(true)];
        if roles.iter().any(Option::is_none) {
            let probe = Probe::new(kernels, self, shape)?;
            for (role, down) in roles.iter_mut().zip([false, true]) {
                if role.is_none() {
                    let times = probe.role(down)?;
                    let mut measured = MEASURED.lock().unwrap_or_else(|e| e.into_inner());
                    measured.push((key(down), times));
                    *role = Some(times);
                }
            }
        }
        if let [Some(gate_up), Some(down)] = roles {
            // What a prompt may run is here before the expert slots take the memory: roles measured by a
            // part opened before this one have asked this part's modules for nothing yet.
            for form in [RowsForm::Halves, RowsForm::Bytes] {
                for (g, d) in gate_up.iter().zip(&down) {
                    self.kernel(shape.gate_ty, false, g.best(form))?;
                    self.kernel(shape.down_ty, true, d.best(form))?;
                }
            }
            let mut known = self.known.lock().unwrap_or_else(|e| e.into_inner());
            known.push((*shape, Known::Measured(gate_up, down)));
        }
        Ok(())
    }
}

/// The largest block of `form` for plans of `tile`, or the smallest there is: for what was not measured.
fn nearest(kinds: &[Kind], form: RowsForm, tile: u32) -> usize {
    let of = |most: u32| kinds.iter().rposition(|k| k.form == form && k.pairs() <= most);
    of(tile).or_else(|| kinds.iter().position(|k| k.form == form)).unwrap_or(0)
}

/// Times a block of down computes two strips of output values: a block's start, which reads the plan and
/// fills its stages, costs about as much as one of the few chunks of down's rows.
const DOWN_PASSES: u32 = 2;

/// Where the parts of `n_rows` rows of `form` lie: the values, the scales of their chunks (none for
/// f16) and the power of two each row was divided by, which lies where
/// [`ExpertShape::rows_activation_scales_offset`] says in both forms.
pub(super) fn sections(shape: &ExpertShape, form: RowsForm, n_rows: u32) -> [RowsSection; 3] {
    let factors = RowsSection { at: shape.rows_activation_scales_offset(n_rows), bytes: 4 };
    match form {
        RowsForm::Halves => {
            let lines = (u64::from(shape.n_embd) * 2).div_ceil(128) + 1;
            [
                RowsSection { at: 0, bytes: (lines | 1) * 128 },
                RowsSection { at: 0, bytes: 0 },
                factors,
            ]
        }
        RowsForm::Bytes => {
            let pitch = bytes_pitch(shape.n_embd);
            let scales = 4 * u64::from(shape.n_embd / CHUNK);
            [
                RowsSection { at: 0, bytes: pitch },
                RowsSection { at: pitch * u64::from(n_rows), bytes: scales },
                factors,
            ]
        }
    }
}

/// From one row of `n` bytes to the next (`ares_ert_pitch`).
fn bytes_pitch(n: u32) -> u64 {
    (u64::from(n).div_ceil(64) | 1) * 64
}

/// From the hidden values of a pair to the next one's (`ares_ert_pitch`).
pub(super) fn hidden_pitch(shape: &ExpertShape, form: RowsForm) -> u64 {
    match form {
        RowsForm::Bytes => bytes_pitch(shape.n_ff),
        RowsForm::Halves => 2 * u64::from(shape.n_ff) + u64::from(shape.n_ff / 512 * 16),
    }
}

/// Where the scales of the hidden values of `pairs` pairs lie behind them, one for every 128 values.
pub(super) fn hidden_scales_at(shape: &ExpertShape, form: RowsForm, pairs: u32) -> u64 {
    hidden_pitch(shape, form) * u64::from(pairs)
}

/// The layer a role is timed on: experts of random bytes, and a plan for each tile whose items are full
/// and as many as fill the device some times over.
struct Probe<'a> {
    kernels: &'a ExpertRowKernels,
    tiles: &'a RowTiles,
    shape: &'a ExpertShape,
    stream: Stream,
    table: DeviceBuffer,
    _pool: DeviceBuffer,
    plans: Vec<(DeviceBuffer, PlannedRows)>,
    act: DeviceBuffer,
    hidden: DeviceBuffer,
    sum: DeviceBuffer,
    start: Event,
    end: Event,
}

impl<'a> Probe<'a> {
    /// The rows the items' pairs are of.
    const ROWS: u32 = 256;
    /// The experts there are weights for.
    const EXPERTS: u32 = 8;

    fn new(
        kernels: &'a ExpertRowKernels,
        tiles: &'a RowTiles,
        shape: &'a ExpertShape,
    ) -> Result<Self> {
        let device = kernels.device();
        let stream = Stream::new(device, 0)?;
        let slot =
            shape.slot_bytes().ok_or_else(|| invalid("expert shape", "sizes overflow".into()))?;
        let experts = Self::EXPERTS.min(shape.n_experts);
        let pool = DeviceBuffer::new(device, u64::from(experts) * slot)?;
        // How fast a codebook type decodes depends on which entries its bytes name.
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let pattern: Vec<u8> = (0..(1usize << 20).min(pool.len() as usize))
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                (state >> 32) as u8
            })
            .collect();
        let mut at = 0;
        while at < pool.len() {
            let len = (pool.len() - at).min(pattern.len() as u64) as usize;
            pool.write(at, &pattern[..len])?;
            at += len as u64;
        }
        let addresses: Vec<u8> = (0..shape.n_experts)
            .flat_map(|e| (pool.ptr().as_raw() + u64::from(e % experts) * slot).to_le_bytes())
            .collect();
        let table = DeviceBuffer::new(device, addresses.len() as u64)?;
        table.write(0, &addresses)?;
        // Items for four blocks of gate and up on every multiprocessor at once.
        let blocks = 4 * device.info().multiprocessors;
        let items = (blocks * CHUNK / shape.n_ff).clamp(16, 128);
        let most = items * ROWS_TILES[ROWS_TILES.len() - 1];
        let held = shape.pairs_hidden_bytes(u64::from(most));
        let plans = ROWS_TILES
            .into_iter()
            .map(|tile| {
                let pairs = items * tile;
                let layout = RowsPlanLayout::new(shape.n_experts, pairs, tile);
                let list: Vec<RowsItem> = (0..items)
                    .map(|i| RowsItem { expert: i % shape.n_experts, first: i * tile, count: tile })
                    .collect();
                let rows: Vec<(u32, f32)> =
                    (0..pairs).map(|p| (p.wrapping_mul(37) % Self::ROWS, 0.125)).collect();
                // The layout has room for an item an expert and one a full tile of its pairs.
                let mut bytes = vec![0u8; layout.written_bytes() as usize];
                layout.write(&list, &rows, &mut bytes)?;
                let plan = DeviceBuffer::new(device, layout.bytes)?;
                plan.write(0, &bytes)?;
                let planned = PlannedRows {
                    at: plan.ptr(),
                    pairs,
                    items,
                    tile,
                    held,
                    form: RowsForm::Halves,
                };
                Ok((plan, planned))
            })
            .collect::<Result<Vec<_>>>()?;
        let act = DeviceBuffer::new(device, shape.rows_activation_bytes(Self::ROWS))?;
        let hidden = DeviceBuffer::new(device, held)?;
        let sum = DeviceBuffer::new(device, shape.rows_sum_bytes(Self::ROWS))?;
        // SAFETY: the whole of each buffer. 0x3c is a finite number in every form.
        unsafe {
            stream.fill(act.ptr(), 0x3c, act.len() as usize)?;
            stream.fill(hidden.ptr(), 0x3c, hidden.len() as usize)?;
            stream.fill(sum.ptr(), 0, sum.len() as usize)?;
        }
        let (start, end) = (Event::timed(device)?, Event::timed(device)?);
        Ok(Self {
            kernels,
            tiles,
            shape,
            stream,
            table,
            _pool: pool,
            plans,
            act,
            hidden,
            sum,
            start,
            end,
        })
    }

    /// The times of one role at every tile.
    fn role(&self, down: bool) -> Result<Role> {
        let kinds: &[Kind] = if down { &DOWN } else { &GATE_UP };
        let mut role = [Timed { first: 0.0, halves: (0, 0.0), bytes: (0, 0.0) }; ROWS_TILES.len()];
        for (timed, (_, plan)) in role.iter_mut().zip(&self.plans) {
            // The blocks of the plan's tile and of half of it; the smallest there is of a form.
            let fits = |form: RowsForm| -> Vec<usize> {
                let of = |range: std::ops::RangeInclusive<u32>| {
                    (0..kinds.len())
                        .filter(|i| kinds[*i].form == form && range.contains(&kinds[*i].pairs()))
                        .collect::<Vec<_>>()
                };
                let near = of(plan.tile / 2..=plan.tile);
                if near.is_empty() { of(16..=16) } else { near }
            };
            let (halves, bytes) = (fits(RowsForm::Halves), fits(RowsForm::Bytes));
            let runs: Vec<Option<usize>> = std::iter::once(None)
                .chain(halves.iter().chain(&bytes).map(|i| Some(*i)))
                .collect();
            let times = ares_core::timing::fastest(runs.len(), 1, 3, |run| {
                self.time(down, runs[run], *plan)
            })?;
            let best = |of: &[usize]| {
                runs.iter()
                    .zip(&times)
                    .filter_map(|(run, us)| run.filter(|i| of.contains(i)).map(|i| (i as u8, *us)))
                    .min_by(|a, b| a.1.total_cmp(&b.1))
                    .unwrap_or((0, f32::INFINITY))
            };
            *timed = Timed { first: times[0], halves: best(&halves), bytes: best(&bytes) };
        }
        Ok(role)
    }

    /// Microseconds of a launch of a role's kernel `at`, or of the first kernels' for `None`.
    fn time(&self, down: bool, at: Option<usize>, plan: PlannedRows) -> Result<f32> {
        let (stream, shape, table) =
            (&self.stream, self.shape, ExpertTable::from(self.table.ptr()));
        let (act, hidden, sum) = (self.act.ptr(), self.hidden.ptr(), self.sum.ptr());
        self.start.record(stream)?;
        // SAFETY: the buffers were made for the shape, the plan's pairs and ROWS rows, of which every
        // pair's row is; every expert has an address.
        unsafe {
            let rows = Self::ROWS;
            match (at, down) {
                (None, false) => {
                    self.kernels.first_gate_up(stream, shape, rows, plan, table, act, hidden)?
                }
                (None, true) => {
                    self.kernels.first_down(stream, shape, rows, plan, table, act, hidden, sum)?
                }
                (Some(at), false) => {
                    self.tiles.gate_up(at, stream, shape, rows, plan, table, act, hidden)?;
                }
                (Some(at), true) => {
                    self.tiles.down(at, stream, shape, rows, plan, table, act, hidden, sum)?;
                }
            }
        }
        self.end.record(stream)?;
        self.end.synchronize()?;
        Ok(self.end.elapsed_ms_since(&self.start)? * 1e3)
    }
}

impl ExpertRowKernels {
    /// Measures which kernels run experts of `shapes` on this device ([`RowsChoice`]), once for each type
    /// in the process, while the device is idle; about 20 ms a type and role, and for that time 8 slots and
    /// some MiB beside them. Returns the shapes there was no room to measure: they, those that are not
    /// measured at all, and every shape on a device of AMD's run the first kernels.
    pub fn measure(&self, shapes: &[ExpertShape]) -> Result<Vec<ExpertShape>> {
        let Some(tiles) = &self.tiles else { return Ok(Vec::new()) };
        let mut left = Vec::new();
        for shape in shapes {
            match tiles.measure(self, shape) {
                Err(e) if e.is_out_of_memory() && !left.contains(shape) => left.push(*shape),
                Err(e) if !e.is_out_of_memory() => return Err(e),
                _ => {}
            }
        }
        Ok(left)
    }

    /// Makes every later [`ExpertRowKernels::measure`] of `shape` on the device `ordinal` in this process
    /// take the kernels written once on rows of `form` without probing, or probe again for `None`: for a test
    /// that runs a whole model on a form the probe may not choose.
    pub fn assume(ordinal: u32, shape: &ExpertShape, form: Option<RowsForm>) {
        let mut assumed = ASSUMED.lock().unwrap_or_else(|e| e.into_inner());
        assumed.retain(|(device, s, _)| !(*device == ordinal && s == shape));
        assumed.extend(form.map(|form| (ordinal, *shape, form)));
    }

    /// These kernels with every call on the kernels written once and on rows of `form` where they fit
    /// the shape, whatever was measured: for tests and benches.
    pub fn forced(mut self, form: RowsForm) -> Self {
        if let Some(tiles) = &mut self.tiles {
            tiles.force(form);
        }
        self
    }

    /// What was measured for experts of `shape` at items of `tile` pairs, if it was.
    pub fn rows_choice(&self, shape: &ExpertShape, tile: u32) -> Option<RowsChoice> {
        self.tiles.as_ref()?.choice(shape, tile)
    }

    /// The form of the rows of a call for experts of `shape` whose plan has items of up to `tile` pairs:
    /// [`ExpertRowKernels::prepare_rows`] makes it, and the calls of the plan read it.
    pub fn rows_form(&self, shape: &ExpertShape, tile: u32) -> RowsForm {
        self.tiles.as_ref().map_or(RowsForm::Halves, |tiles| tiles.form(shape, tile))
    }

    /// Where the parts of `n_rows` rows of `form` lie, for a caller that puts rows together.
    pub fn rows_sections(shape: &ExpertShape, form: RowsForm, n_rows: u32) -> [RowsSection; 3] {
        sections(shape, form, n_rows)
    }

    /// Makes `n_rows` rows of `form` at `rows` of the f32 `values`, `n_embd` a row.
    ///
    /// # Safety
    ///
    /// On the stream's device and alive until the launch has run: `values` must hold the rows,
    /// `rows` [`ExpertShape::rows_activation_bytes`], 16-byte aligned, and not overlap them.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn prepare_rows(
        &self,
        kernels: &Kernels,
        stream: &Stream,
        shape: &ExpertShape,
        form: RowsForm,
        n_rows: u32,
        values: DevicePtr,
        rows: DevicePtr,
    ) -> Result<()> {
        // SAFETY: the caller's guarantees.
        unsafe {
            match (form, &self.tiles) {
                (RowsForm::Bytes, Some(tiles)) => {
                    tiles.rows_as_bytes(stream, shape, n_rows, values, rows)
                }
                (RowsForm::Bytes, None) => {
                    Err(invalid("many-row experts", "no kernels for rows of bytes".into()))
                }
                (RowsForm::Halves, _) => kernels.prepare_prefill_activations(
                    stream,
                    crate::PrefillPath::F16,
                    values,
                    rows,
                    shape.n_embd,
                    n_rows,
                ),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn shape(gate_ty: GgmlType, down_ty: GgmlType) -> ExpertShape {
        ExpertShape {
            n_embd: 2048,
            n_ff: 512,
            n_experts: 256,
            top_k: 8,
            gate_ty,
            down_ty,
            form: ares_core::ExpertForm::PLAIN,
        }
    }

    /// The layout of a block's shared memory is the kernels' own (`AresErtRoom`), worked out by hand for a
    /// type whose blocks begin at any even byte, one aligned to 16 and one of blocks of 32 values. A
    /// kernel that is given less stops (`ares_check_smem`).
    #[test]
    fn the_rows_of_weights_lie_as_the_kernels_lay_them() {
        // 110 bytes from any even one: 8 pieces, and a ninth so that the number is odd.
        assert_eq!(weights_pitch(GgmlType::IQ3_S), 144);
        // 144 bytes from a multiple of 16: 9 pieces.
        assert_eq!(weights_pitch(GgmlType::Q4_K), 144);
        // Four blocks of 34 bytes from a multiple of 8: 9 pieces.
        assert_eq!(weights_pitch(GgmlType::Q8_0), 144);
        // 210 bytes from any even one: 14 pieces, and one more.
        assert_eq!(weights_pitch(GgmlType::Q6_K), 240);
        let q4 = &types::TYPES[types::index(GgmlType::Q4_K).unwrap()];
        // Three stages of 64 rows of 132 bytes, 128 rows of weights, 16 bytes, a word and four floats a row.
        assert_eq!(GATE_UP[5].shared(q4, false), 3 * 64 * 132 + 128 * 144 + 16 + 64 * 20);
        // Two stages of 32 rows of 260 bytes; three words a row.
        assert_eq!(DOWN[2].shared(q4, true), 2 * 32 * 260 + 128 * 144 + 16 + 32 * 12);
    }

    /// Both forms of the rows fit the room of the f16 ones, with the factors in the same place, and both
    /// forms of the hidden values that of the first kernels': the callers' buffers are sized once.
    #[test]
    fn every_form_fits_the_buffers_of_the_first() {
        for (n_embd, n_ff) in [(128, 128), (512, 256), (768, 4096), (2048, 512), (2560, 640)] {
            let shape = ExpertShape { n_embd, n_ff, ..shape(GgmlType::Q8_0, GgmlType::Q8_0) };
            for rows in [1, 7, 512] {
                let [codes, scales, factors] = sections(&shape, RowsForm::Bytes, rows);
                assert_eq!(scales.at, codes.bytes * u64::from(rows));
                assert!(scales.at + scales.bytes * u64::from(rows) <= factors.at);
                let halves = sections(&shape, RowsForm::Halves, rows);
                assert_eq!(halves[2], factors);
                assert!(halves[0].bytes * u64::from(rows) <= factors.at);
                for form in [RowsForm::Halves, RowsForm::Bytes] {
                    let scales = hidden_scales_at(&shape, form, rows);
                    assert!(scales.is_multiple_of(16));
                    let end = scales + 4 * u64::from(n_ff / CHUNK) * u64::from(rows);
                    assert!(end <= shape.pairs_hidden_bytes(u64::from(rows)), "{n_ff}, {form:?}");
                }
            }
        }
    }

    /// The kernels that run are the chosen ones, also where the fastest is the third and the first two are
    /// close: until the review of 2027-01-01 the first ran here where f16 was chosen and logged.
    #[test]
    fn f16_rows_run_on_the_family_that_was_chosen() {
        let of = |us, tile| {
            let choice = RowsChoice::of(us, tile);
            (choice.chosen, choice.first_of_halves())
        };
        assert_eq!(of([104.0, 100.0, 98.0], 32), (1, false));
        assert_eq!(of([102.0, 100.0, 98.0], 32), (0, true));
        // Bytes are no candidate for few pairs an expert.
        assert_eq!(of([104.0, 100.0, 50.0], 16), (0, true));
        // Bytes chosen, and a plan of f16 rows: the better family of the two.
        assert_eq!(of([104.0, 100.0, 50.0], 32), (2, true));
        assert_eq!(of([120.0, 100.0, 50.0], 32), (2, false));
    }

    #[test]
    fn every_type_with_a_reader_is_in_one_module() {
        let all: Vec<GgmlType> =
            MODULES.iter().flat_map(|(_, types)| types.iter().copied()).collect();
        assert_eq!(all.len(), 12);
        for ty in &all {
            assert_eq!(all.iter().filter(|other| *other == ty).count(), 1, "{ty}");
            assert!(types::index(*ty).is_some());
        }
        assert_eq!(module_of(GgmlType::MXFP4), None);
    }

    #[test]
    fn a_tile_without_a_measurement_takes_the_largest_block_it_fills() {
        let pairs = |kinds: &[Kind], form, tile| kinds[nearest(kinds, form, tile)].pairs();
        assert_eq!(ROWS_TILES.map(|t| pairs(&GATE_UP, RowsForm::Halves, t)), [8, 16, 32, 32]);
        assert_eq!(ROWS_TILES.map(|t| pairs(&GATE_UP, RowsForm::Bytes, t)), [16, 16, 32, 64]);
        assert_eq!(ROWS_TILES.map(|t| pairs(&DOWN, RowsForm::Bytes, t)), [16, 16, 32, 32]);
    }
}
