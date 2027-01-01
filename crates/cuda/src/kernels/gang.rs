//! The gang kernels (`kernels/mmg.cuh`): a matrix in the file's layout times a few hundred
//! activation rows and more, where the thread blocks that need the same weights decode them
//! together once a launch, into a ring of slots that stays in L2, and not each for itself as
//! those of the tile kernels do ([`Kernels::matmul`]).
//!
//! Their products are the bits of the tile kernels' on the same path. So which of the two
//! multiplies a matrix is a matter of time alone: a load measures it per shape
//! ([`Kernels::measure_gangs`]), and a measurement that a busy machine disturbed costs time and
//! changes no reply. They pay where decoding is dear (the types with a codebook) and a step is
//! wide: on an RTX 4070 IQ3_S gains 15 % at 512 rows and 32 % at 1024, IQ2_XXS nothing at 512 and
//! 10 % at 1024 (`docs/dev/experiments/muse-glimmer-strata.md`). The types with a device layout
//! have none: their kernels decode in registers.
//!
//! **The ring has no memory of its own.** The caller lends it ([`Lent`]): the 8-bit form of a
//! step's activations ends in an f32 copy that only float matrices read, four bytes a value,
//! which is more than the slots need.

use std::sync::{Arc, Mutex};

use ares_core::GgmlType;
use ares_quant::act;

use super::timing::time_best;
use super::{Kernels, PrefillPath, Shape, TYPES, check_factor, types};
use crate::device::Device;
use crate::error::{Error, Result, check_align};
use crate::memory::{DeviceBuffer, DevicePtr, WeightPtr};
use crate::module::{Args, Function, Image, Module, image};
use crate::stream::{Event, Stream};

/// The gang kernels, compiled from `kernels/prefill_gang.cu`.
static IMAGE: Image = image!("prefill_gang");

/// The weight rows and activation rows of a thread block (`ARES_GANG_ROWS`) and its threads.
const SHAPE: Shape = Shape { weight_rows: 128, batch_rows: 128, threads: 256 };
/// The steps of 64 values a block holds at once (`ARES_GANG_STAGES`).
const STAGES: u32 = 3;
/// The values the kernels take at once: a row is a whole number of them.
const STEP: u32 = 256;
/// The words of the state in front of its counters, of which each weight tile has three
/// (`ARES_GANG_STATE_WORDS`).
const STATE_WORDS: u64 = 32;
/// Where the ring starts: on a line of the caches, as the activations do.
const LINE: u64 = Kernels::ACTIVATION_LINE;

/// The bit of a step's status word (`ARES_GANG_STUCK` in `kernels/mmg.cuh`, beside
/// [`ATTN_STATUS_NONFINITE`](crate::ATTN_STATUS_NONFINITE) and its kin): a block of a gang waited
/// for seconds for others and gave up, so the products of the step are wrong. The kernels cannot
/// come there by the order in which a device starts blocks; it is the end of a wait that would
/// otherwise hold the device for ever.
pub const GANG_STATUS_STUCK: u32 = 0x100;

/// The fewest rows a gang is measured at. Below three tiles of activations it never paid: its
/// blocks decode once for so few rows, and store and load the weights besides.
pub const GANG_MIN_ROWS: u32 = 384;
/// The numbers of rows a gang is measured at first, as far as the steps go: those of a step of a
/// prompt. Then the one below the fewest it wins at, or between the two.
const STEP_ROWS: [u32; 2] = [512, 1024];
const BETWEEN_ROWS: u32 = 768;
/// A gang is taken where its product takes at most this part of the tile kernel's time: what two
/// measurements of one kernel differ by.
const FASTER: f32 = 0.97;

/// `CUDA_ERROR_OUT_OF_MEMORY`.
const OUT_OF_MEMORY: i32 = 2;

/// Memory a caller lends a product for its time, and where the product says that it failed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Lent {
    pub at: DevicePtr,
    pub bytes: u64,
    /// The status word of the step (a u32, [`GANG_STATUS_STUCK`]).
    pub status: DevicePtr,
}

impl Lent {
    /// What a buffer of `bytes` bytes at `act_q` for the 8-bit form of activations has left
    /// behind the codes and the scales of `n_rows` rows of `n_in` values, which start it: the
    /// f32 copy of those rows, and whatever the buffer has beyond them for wider ones.
    pub fn behind(act_q: DevicePtr, bytes: u64, n_in: u32, n_rows: u32, status: DevicePtr) -> Self {
        let taken = act::Layout::of(u64::from(n_in) * u64::from(n_rows)).values_at;
        Self { at: act_q.offset(taken.min(bytes)), bytes: bytes.saturating_sub(taken), status }
    }
}

/// How a gang runs in lent memory: the slots of its ring, and where that starts behind the state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Ring {
    slots: u32,
    ring_at: u64,
}

/// The bytes of the state of a launch over `n_out` weight rows.
fn state_bytes(n_out: u32) -> u64 {
    4 * (STATE_WORDS + 3 * u64::from(n_out.div_ceil(SHAPE.weight_rows)))
}

/// The bytes of a slot: 128 weight rows of `n_in` values, as codes with a pair of f32 for every
/// 32 of them, or as f16.
fn slot_bytes(path: PrefillPath, n_in: u32) -> u64 {
    let row = match path {
        PrefillPath::Int8 => u64::from(n_in) * 5 / 4,
        PrefillPath::F16 | PrefillPath::F16Flush => u64::from(n_in) * 2,
    };
    row * u64::from(SHAPE.weight_rows)
}

/// The ring of a launch with `n_rows` activation rows in `lent`: a slot for every weight tile the
/// `blocks` blocks a device runs at once are at, and one more, which the first blocks of the next
/// tile fill while the last of the one before still multiply; no more than the matrix has tiles
/// and the memory holds. `None` where that is not one.
fn ring(
    path: PrefillPath,
    n_in: u32,
    n_out: u32,
    n_rows: u32,
    blocks: u32,
    lent: &Lent,
) -> Option<Ring> {
    let ring_at = (lent.at.as_raw() + state_bytes(n_out)).next_multiple_of(LINE) - lent.at.as_raw();
    let holds = lent.bytes.saturating_sub(ring_at) / slot_bytes(path, n_in).max(1);
    let wanted = blocks.div_ceil(n_rows.div_ceil(SHAPE.batch_rows).max(1)) + 1;
    let slots =
        wanted.min(n_out.div_ceil(SHAPE.weight_rows)).min(holds.min(u64::from(u32::MAX)) as u32);
    (slots > 0).then_some(Ring { slots, ring_at })
}

/// What was measured of a gang against the tile kernel for one shape of matrix on one device.
#[derive(Clone, Debug, PartialEq)]
pub struct GangChoice {
    pub ty: GgmlType,
    pub n_out: u32,
    pub n_in: u32,
    /// The path both ran on, the one [`Kernels::prefill_path_for`] names.
    pub path: PrefillPath,
    /// The activation rows, rising, and the milliseconds of the tile kernel and of the gang with
    /// them.
    pub measured: Vec<(u32, f32, f32)>,
    /// From how many rows on the gang multiplies the matrix; `None`: never.
    pub from_rows: Option<u32>,
}

impl GangChoice {
    /// The milliseconds of the product at a measured number of rows, by the faster kernel.
    pub fn ms(&self, rows: u32) -> Option<f32> {
        let gang = self.from_rows.is_some_and(|from| rows >= from);
        let of = |(_, tile, of_gang): &(u32, f32, f32)| if gang { *of_gang } else { *tile };
        self.measured.iter().find(|(n, ..)| *n == rows).map(of)
    }
}

/// The fewest rows from which on the gang was the faster one at every number measured (in rising
/// order).
fn threshold(measured: &[(u32, f32, f32)]) -> Option<u32> {
    let faster = |(_, tile, gang): &&(u32, f32, f32)| *gang <= *tile * FASTER;
    measured.iter().rev().take_while(faster).last().map(|(rows, ..)| *rows)
}

/// Every choice made in this process, with the ordinal of its device and the bytes of the buffer
/// that lends: as for the paths (`paths.rs`), so that kernels loaded again (before the plan of a
/// load and for its parts, or for the model a second time) decide the same without measuring.
type Known = Vec<(u32, u64, GangChoice)>;
static MEASURED: Mutex<Known> = Mutex::new(Vec::new());

/// The gang kernels of a device and what was measured of them.
#[derive(Debug, Clone)]
pub(super) struct GangKernels {
    /// The kernels of each type of [`TYPES`] by path (`[int8, f16, f16 flushed]`); empty on a
    /// device they are not built for.
    types: Vec<[Option<Function>; 3]>,
    /// The blocks the device runs at once.
    blocks: u32,
    choices: Arc<Mutex<Vec<GangChoice>>>,
}

/// Whether there are gang kernels for weights of `ty`: a quantized type without a device layout.
fn has_kernels(ty: GgmlType) -> bool {
    ty.is_quantized() && types::index(ty).is_some() && !Kernels::has_device_layout(ty, STEP)
}

impl GangKernels {
    pub(super) fn load(device: &Device) -> Result<Self> {
        let info = device.info();
        let mut gangs =
            Self { types: Vec::new(), blocks: info.multiprocessors, choices: Arc::default() };
        // The kernels are not built for the Turing paths and AMD's cards.
        if info.turing_paths() {
            return Ok(gangs);
        }
        let module = Module::built(device, &IMAGE)?;
        for t in &TYPES {
            let kernel = |variant: &str, path: PrefillPath| -> Result<Option<Function>> {
                let bytes = shared_bytes(path);
                let missing = path == PrefillPath::Int8 && !t.tile.int8;
                if !has_kernels(t.ty) || missing || bytes > info.max_shared_per_block_optin {
                    return Ok(None);
                }
                let function = module.function(&format!("ares_gang_{variant}_{}", t.ty))?;
                function.allow_dynamic_shared(bytes)?;
                Ok(Some(function))
            };
            gangs.types.push([
                kernel("i8", PrefillPath::Int8)?,
                kernel("f16", PrefillPath::F16)?,
                kernel("h", PrefillPath::F16Flush)?,
            ]);
        }
        Ok(gangs)
    }

    fn kernel(&self, ty: GgmlType, path: PrefillPath) -> Option<&Function> {
        self.types.get(types::index(ty)?)?[path.index()].as_ref()
    }
}

/// The shared memory of a block (`AresGangI8::BYTES`, `AresGangF16::BYTES`): the stages of both
/// tiles of 64 values a row, and for int8 their scales. The tables of the types lie in it while
/// the block decodes.
const fn shared_bytes(path: PrefillPath) -> u32 {
    let rows = SHAPE.weight_rows + SHAPE.batch_rows;
    let scales = if matches!(path, PrefillPath::Int8) { 16 } else { 0 };
    STAGES * rows * (64 * path.value_bytes() + scales)
}

/// Which products the gang kernels take ([`Kernels::measure_gangs`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Gangs {
    /// Those they were measured to be faster at: what the server runs.
    #[default]
    Measured,
    /// All they have kernels for, from [`GANG_MIN_ROWS`] rows on, and none: tools of the tests,
    /// which hold the two against each other.
    Always,
    Never,
}

/// The shapes a load asks about, what they are multiplied with, and what it lends.
#[derive(Clone, Copy, Debug)]
pub struct GangAsk<'a> {
    /// The type, rows and columns of each matrix; one shape may come many times.
    pub shapes: &'a [(GgmlType, u32, u32)],
    /// The most activation rows of a step.
    pub max_rows: u32,
    /// The bytes of the buffer of 8-bit activations that lends ([`Lent::behind`]).
    pub buffer: u64,
    pub take: Gangs,
}

impl Kernels {
    /// Whether some matrix of `ty` can be multiplied by a gang kernel on `device`: what a load
    /// asks before it measures ([`Kernels::measure_gangs`]). They are not built for the Turing
    /// paths and AMD's cards.
    pub fn has_gang(device: &Device, ty: GgmlType) -> bool {
        !device.info().turing_paths() && has_kernels(ty)
    }

    /// `y[b] = W x[b]` as [`Kernels::matmul`], the same bits, by the gang kernel where it was
    /// measured to be the faster one for this shape and number of rows
    /// ([`Kernels::measure_gangs`]) and `lent` holds its ring, and otherwise by the tile kernel.
    ///
    /// # Safety
    ///
    /// As [`Kernels::matmul`]. `lent` must be memory of the stream's device that nothing else
    /// reads or writes until the launch has run, apart from `w`, `act` and `y`, and its status
    /// word a u32.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn matmul_lent(
        &self,
        stream: &Stream,
        ty: GgmlType,
        path: PrefillPath,
        w: impl Into<WeightPtr>,
        act: DevicePtr,
        y: DevicePtr,
        n_in: u32,
        n_out: u32,
        n_rows: u32,
        lent: Lent,
    ) -> Result<()> {
        let w = w.into();
        let gang = n_rows >= GANG_MIN_ROWS && {
            let choices = self.prefill.gangs.choices.lock().unwrap_or_else(|e| e.into_inner());
            choices
                .iter()
                .find(|c| (c.ty, c.n_out, c.n_in, c.path) == (ty, n_out, n_in, path))
                .is_some_and(|c| c.from_rows.is_some_and(|from| n_rows >= from))
        };
        // SAFETY: the caller's guarantee.
        unsafe {
            if gang && self.matmul_gang(stream, ty, path, w, act, y, n_in, n_out, n_rows, lent)? {
                return Ok(());
            }
            self.matmul(stream, ty, path, w, act, y, n_in, n_out, n_rows)
        }
    }

    /// The product of [`Kernels::matmul`] by the gang kernel, whatever was measured. `false`:
    /// nothing was launched, because the device or the type has no gang kernel for `path`, the
    /// rows are not a whole number of 256 values, or `lent` does not hold one slot.
    ///
    /// # Safety
    ///
    /// As [`Kernels::matmul_lent`].
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn matmul_gang(
        &self,
        stream: &Stream,
        ty: GgmlType,
        path: PrefillPath,
        w: impl Into<WeightPtr>,
        act: DevicePtr,
        y: DevicePtr,
        n_in: u32,
        n_out: u32,
        n_rows: u32,
        lent: Lent,
    ) -> Result<bool> {
        let w = w.into();
        let gangs = &self.prefill.gangs;
        let Some(function) = gangs.kernel(ty, path) else { return Ok(false) };
        if n_in == 0 || !n_in.is_multiple_of(STEP) || n_out == 0 || n_rows == 0 {
            return Ok(false);
        }
        let Some(ring) = ring(path, n_in, n_out, n_rows, gangs.blocks, &lent) else {
            return Ok(false);
        };
        check_align("weight matrix", w.at, types::info(ty).map_or(16, |t| t.tile.align))?;
        check_factor(ty, w.factor)?;
        check_align("prepared activations", act, 16)?;
        check_align("lent memory", lent.at, 16)?;
        check_align("status word", lent.status, 4)?;
        let blocks = u64::from(n_out.div_ceil(SHAPE.weight_rows))
            * u64::from(n_rows.div_ceil(SHAPE.batch_rows));
        let blocks = u32::try_from(blocks).map_err(|_| Error::Invalid {
            what: "gang kernel batch",
            detail: format!("{n_out} x {n_rows} needs more blocks than a grid has"),
        })?;
        // SAFETY: the state lies at the start of the lent memory, which holds it and a slot.
        unsafe {
            stream.fill(lent.at, 0, state_bytes(n_out) as usize)?;
            launch(stream, function, path, w, act, y, (n_in, n_out, n_rows), blocks, ring, lent)?;
        }
        Ok(true)
    }

    /// What was measured of the gangs on these kernels ([`Kernels::measure_gangs`]).
    pub fn gang_choices(&self) -> Vec<GangChoice> {
        self.prefill.gangs.choices.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    /// Measures, for every shape of `ask` that has a gang kernel, from how many activation rows
    /// on that is faster than the tile kernel on the path of its type
    /// ([`Kernels::measure_prefill_path`], which comes first), and keeps it for
    /// [`Kernels::matmul_lent`]. Returns the choices of the shapes asked about.
    ///
    /// The two run in turn at 512 and 1024 rows, as far as the steps go, and then at 384 rows
    /// where the gang wins from 512 on, or at 768 where it wins at 1024 only; on random weights
    /// that no cache holds, with the slots the products will have in memory lent as
    /// [`Lent::behind`] says. It takes a few milliseconds a shape and size, and up to a few
    /// hundred MiB of the device, freed on return. Without that memory nothing is chosen and the
    /// tile kernels go on. A shape measured on the device before in this process is not measured
    /// again.
    pub fn measure_gangs(&self, ask: GangAsk<'_>) -> Result<Vec<GangChoice>> {
        let ordinal = self.device.ordinal();
        if ask.max_rows < GANG_MIN_ROWS || ask.take == Gangs::Never {
            return Ok(Vec::new());
        }
        let mut sizes: Vec<u32> = STEP_ROWS.into_iter().filter(|n| *n < ask.max_rows).collect();
        sizes.push(ask.max_rows.min(2 * STEP_ROWS[1]));
        let mut found: Vec<GangChoice> = Vec::new();
        let mut open: Vec<(GgmlType, u32, u32, PrefillPath)> = Vec::new();
        for &(ty, n_out, n_in) in ask.shapes {
            if !has_kernels(ty) || !n_in.is_multiple_of(STEP) || n_in == 0 || n_out == 0 {
                continue;
            }
            let path = self.prefill_choice(ty)?.path;
            let same = |c: &GangChoice| (c.ty, c.n_out, c.n_in, c.path) == (ty, n_out, n_in, path);
            if self.prefill.gangs.kernel(ty, path).is_none()
                || found.iter().any(same)
                || open.contains(&(ty, n_out, n_in, path))
            {
                continue;
            }
            if ask.take == Gangs::Always {
                let from_rows = Some(GANG_MIN_ROWS);
                found.push(GangChoice { ty, n_out, n_in, path, measured: Vec::new(), from_rows });
                continue;
            }
            let known = MEASURED.lock().unwrap_or_else(|e| e.into_inner());
            let known = known.iter().find(|(device, buffer, c)| {
                let sizes = sizes.iter().all(|n| c.measured.iter().any(|(rows, ..)| rows == n));
                *device == ordinal && *buffer == ask.buffer && same(c) && sizes
            });
            match known {
                Some((.., choice)) => found.push(choice.clone()),
                None => open.push((ty, n_out, n_in, path)),
            }
        }
        if !open.is_empty() {
            let probe = match Probe::new(self, &open, *sizes.last().expect("a size"), ask.buffer) {
                Ok(probe) => probe,
                Err(error) if error.code() == Some(OUT_OF_MEMORY) => return Ok(found),
                Err(error) => return Err(error),
            };
            for (ty, n_out, n_in, path) in open {
                let time = |rows: u32| -> Result<(u32, f32, f32)> {
                    let [tile, gang] = probe.time(self, ty, path, n_out, n_in, rows)?;
                    Ok((rows, tile, gang))
                };
                let mut measured =
                    sizes.iter().map(|rows| time(*rows)).collect::<Result<Vec<_>>>()?;
                let next = match threshold(&measured) {
                    Some(rows) if rows <= STEP_ROWS[0] => Some(GANG_MIN_ROWS),
                    Some(_) => Some(BETWEEN_ROWS),
                    None => None,
                };
                if let Some(rows) = next.filter(|rows| !sizes.contains(rows)) {
                    measured.push(time(rows)?);
                    measured.sort_by_key(|(rows, ..)| *rows);
                }
                let from_rows = threshold(&measured);
                let choice = GangChoice { ty, n_out, n_in, path, measured, from_rows };
                let mut all = MEASURED.lock().unwrap_or_else(|e| e.into_inner());
                all.push((ordinal, ask.buffer, choice.clone()));
                found.push(choice);
            }
        }
        let mut kept = self.prefill.gangs.choices.lock().unwrap_or_else(|e| e.into_inner());
        for choice in &found {
            kept.retain(|c| (c.ty, c.n_out, c.n_in) != (choice.ty, choice.n_out, choice.n_in));
            kept.push(choice.clone());
        }
        Ok(found)
    }
}

/// Launches `function` over a state that is ready.
///
/// # Safety
///
/// As [`Kernels::matmul_lent`], with `lent` holding the state and `ring`.
#[allow(clippy::too_many_arguments)]
unsafe fn launch(
    stream: &Stream,
    function: &Function,
    path: PrefillPath,
    w: WeightPtr,
    act: DevicePtr,
    y: DevicePtr,
    (n_in, n_out, n_rows): (u32, u32, u32),
    blocks: u32,
    ring: Ring,
    lent: Lent,
) -> Result<()> {
    let args = Args::new()
        .ptr(w.at)
        .ptr(act)
        .ptr(y)
        .ptr(lent.at.offset(ring.ring_at))
        .ptr(lent.at)
        .ptr(lent.status)
        .u32(n_in)
        .u32(n_out)
        .u32(n_rows)
        .u32(ring.slots)
        .f32(w.factor);
    // SAFETY: the argument list matches the ares_gang_* kernels; the ranges are the caller's.
    unsafe {
        function.launch(stream, [blocks, 1, 1], [SHAPE.threads, 1, 1], shared_bytes(path), args)
    }
}

/// The memory and the clock of the measurement.
struct Probe {
    stream: Stream,
    start: Event,
    end: Event,
    w: DeviceBuffer,
    /// The 8-bit form of the activations with what it lends, and the f16 form.
    act_q: DeviceBuffer,
    act_h: DeviceBuffer,
    y: DeviceBuffer,
    status: DeviceBuffer,
}

/// The most bytes of products a probe writes: a matrix of more rows is measured with fewer.
const RESULT_BYTES: u64 = 96 << 20;
/// The bytes of random weights, at least a quarter more than L2 holds, so that the kernels read
/// their weights from memory as they do from a model's matrices.
const WEIGHT_BYTES: (u64, u64) = (64 << 20, 192 << 20);
/// The products of a run take this many operations at least: about a millisecond at 100 TOPS.
const RUN_OPERATIONS: f64 = 1e11;

impl Probe {
    fn new(
        kernels: &Kernels,
        shapes: &[(GgmlType, u32, u32, PrefillPath)],
        most_rows: u32,
        buffer: u64,
    ) -> Result<Self> {
        let device = &kernels.device;
        let stream = Stream::new(device, 0)?;
        let widest = shapes.iter().map(|s| s.2).max().unwrap_or(STEP);
        let l2 = u64::from(device.info().l2_cache_bytes);
        let w = DeviceBuffer::new(device, (l2 * 5 / 4).clamp(WEIGHT_BYTES.0, WEIGHT_BYTES.1))?;
        super::paths::fill_random(&stream, &w)?;
        // Numbers in either form, all of the byte 0x3c, as `Kernels::measure_prefill_path` has
        // them: no kernel's time depends on what they are.
        let int8 = Kernels::prefill_activation_bytes(PrefillPath::Int8, widest, most_rows);
        let act_q = DeviceBuffer::new(device, int8.max(buffer))?;
        let f16 = Kernels::prefill_activation_bytes(PrefillPath::F16, widest, most_rows);
        let act_h = DeviceBuffer::new(device, f16)?;
        let status = DeviceBuffer::new(device, 16)?;
        // SAFETY: whole buffers of this device.
        unsafe {
            stream.fill(act_q.ptr(), 0x3c, act_q.len() as usize)?;
            stream.fill(act_h.ptr(), 0x3c, act_h.len() as usize)?;
            stream.fill(status.ptr(), 0, 16)?;
        }
        Ok(Self {
            start: Event::timed(device)?,
            end: Event::timed(device)?,
            w,
            act_q,
            act_h,
            y: DeviceBuffer::new(device, RESULT_BYTES)?,
            status,
            stream,
        })
    }

    /// The milliseconds of a product by the tile kernel and by the gang: infinite for a gang that
    /// has no room.
    fn time(
        &self,
        kernels: &Kernels,
        ty: GgmlType,
        path: PrefillPath,
        n_out: u32,
        n_in: u32,
        rows: u32,
    ) -> Result<[f32; 2]> {
        let row_bytes = ty.bytes_for(u64::from(n_in)).unwrap_or(u64::MAX);
        // Whole tiles of a matrix that is cut to the probe's memory.
        let most = (self.w.len() / row_bytes).min(RESULT_BYTES / 4 / u64::from(rows));
        let most = (most as u32 / SHAPE.weight_rows).max(1) * SHAPE.weight_rows;
        let n_out = n_out.min(most);
        let bytes = (u64::from(n_out) * row_bytes).next_multiple_of(64);
        let operations = 2.0 * f64::from(n_out) * f64::from(n_in) * f64::from(rows);
        let burst = (RUN_OPERATIONS / operations).ceil().clamp(1.0, 16.0) as u32;
        let act = match path {
            PrefillPath::Int8 => self.act_q.ptr(),
            PrefillPath::F16 | PrefillPath::F16Flush => self.act_h.ptr(),
        };
        let lent = Lent::behind(self.act_q.ptr(), self.act_q.len(), n_in, rows, self.status.ptr());
        let (mut at, mut room) = (0, true);
        let best = time_best(&self.stream, (&self.start, &self.end), 2, 1, 2, |kernel| {
            for _ in 0..burst {
                // The next place of the weights, so that no cache holds them.
                at = if at + 2 * bytes <= self.w.len() { at + bytes } else { 0 };
                let (w, y) = (self.w.ptr().offset(at), self.y.ptr());
                // SAFETY: the buffers hold a matrix of `n_out` rows of `n_in` values, `rows` rows
                // of activations in either form and their products; what `lent` names lies behind
                // the codes and scales of the activations.
                unsafe {
                    if kernel == 0 {
                        kernels.matmul(&self.stream, ty, path, w, act, y, n_in, n_out, rows)?;
                    } else {
                        room &= kernels.matmul_gang(
                            &self.stream,
                            ty,
                            path,
                            w,
                            act,
                            y,
                            n_in,
                            n_out,
                            rows,
                            lent,
                        )?;
                    }
                }
            }
            Ok(())
        })?;
        let [tile, gang] = [best[0], best[1]].map(|ms| ms / burst as f32);
        Ok([tile, if room { gang } else { f32::INFINITY }])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lent(bytes: u64) -> Lent {
        Lent { at: DevicePtr::from_raw(0x1_0010), bytes, status: DevicePtr::from_raw(0x100) }
    }

    /// The ring has a slot for every weight tile in work and one more, and gives way to the
    /// tiles of the matrix and to the memory lent.
    #[test]
    fn a_ring_has_the_slots_the_blocks_in_flight_need() {
        let slots = |n_out, rows, bytes| {
            ring(PrefillPath::Int8, 6656, n_out, rows, 46, &lent(bytes)).map(|r| r.slots)
        };
        let plenty = 1 << 30;
        assert_eq!(slots(19968, 512, plenty), Some(13), "46 blocks of 4 a tile");
        assert_eq!(slots(19968, 1024, plenty), Some(7));
        assert_eq!(slots(1024, 512, plenty), Some(8), "no more than the matrix has tiles");
        let slot = 128 * 6656 * 5 / 4;
        assert_eq!(slots(19968, 512, state_bytes(19968) + 128 + 5 * slot), Some(5));
        assert_eq!(slots(19968, 512, slot), None, "the state comes first");
        assert_eq!(slots(19968, 512, 0), None);
        let ring = ring(PrefillPath::F16, 6656, 19968, 512, 46, &lent(plenty)).unwrap();
        assert_eq!((lent(plenty).at.as_raw() + ring.ring_at) % LINE, 0);
        assert!(ring.ring_at >= state_bytes(19968));
    }

    /// The f32 copy of the 8-bit form lends most of the slots the widest matrix of a model needs
    /// in a step of its own rows, and all in a wide one.
    #[test]
    fn the_copy_of_the_activations_holds_the_ring() {
        for (rows, least) in [(512, 12), (1024, 25)] {
            let buffer = Kernels::quantized_activation_bytes(19968, rows);
            let lent =
                Lent::behind(DevicePtr::from_raw(0), buffer, 19968, rows, DevicePtr::from_raw(0));
            assert!(lent.at.as_raw() >= u64::from(rows) * 19968 * 5 / 4, "codes and scales stay");
            assert_eq!(lent.at.as_raw() + lent.bytes, buffer);
            let ring = ring(PrefillPath::Int8, 19968, 6656, rows, 1000, &lent).unwrap();
            assert_eq!(ring.slots, least, "{rows} rows");
        }
    }

    /// The threshold is where the gang begins to win and never loses again.
    #[test]
    fn a_gang_runs_from_where_it_wins_at_every_size() {
        assert_eq!(threshold(&[(384, 1.0, 1.1), (512, 1.0, 0.9), (1024, 2.0, 1.5)]), Some(512));
        assert_eq!(threshold(&[(384, 1.0, 0.9), (512, 1.0, 1.0), (1024, 2.0, 1.5)]), Some(1024));
        assert_eq!(threshold(&[(384, 1.0, 0.9), (512, 1.0, 0.98)]), None, "within the noise");
        assert_eq!(threshold(&[]), None);
        assert_eq!(threshold(&[(512, 1.0, f32::INFINITY)]), None);
    }

    /// The types with gang kernels are those the module has (`kernels/prefill_gang.cu`), and
    /// their tables fit the memory of a block while it decodes.
    #[test]
    fn the_types_without_a_device_layout_have_gang_kernels() {
        let source = include_str!("../../kernels/prefill_gang.cu");
        for t in &TYPES {
            let listed = |kind: &str| source.contains(&format!("ARES_GANG_{kind}({}, ", t.ty));
            assert_eq!(listed("F16"), has_kernels(t.ty), "{}", t.ty);
            assert_eq!(listed("I8"), has_kernels(t.ty) && t.tile.int8, "{}", t.ty);
            if has_kernels(t.ty) {
                assert!(64 + 2 * 8192 + t.tile.table <= shared_bytes(PrefillPath::F16));
                assert!(
                    !t.tile.int8 || 64 + 4 * 5120 + t.tile.table <= shared_bytes(PrefillPath::Int8)
                );
            }
        }
        assert_eq!([PrefillPath::Int8, PrefillPath::F16].map(shared_bytes), [61_440, 98_304]);
    }

    /// A gang whose pieces somebody claimed and never stored gives up and says so, instead of
    /// holding the device: the launch ends, the bit is in the status word, and the next launch
    /// over a fresh state is right again.
    #[test]
    fn a_gang_that_waits_in_vain_ends_with_a_status() {
        if std::env::var_os("ARES_TEST_CUDA").is_none() {
            return;
        }
        for ordinal in 0..crate::devices().unwrap().len() as u32 {
            let device = Device::open(ordinal, crate::Wait::Block).unwrap();
            let kernels = Kernels::load(&device).unwrap();
            let (ty, path) = (GgmlType::IQ3_S, PrefillPath::Int8);
            let Some(function) = kernels.prefill.gangs.kernel(ty, path) else { continue };
            let (n_in, n_out, rows) = (512, 256, 256);
            let stream = Stream::new(&device, 0).unwrap();
            let buffer = |bytes: u64| {
                let buffer = DeviceBuffer::new(&device, bytes).unwrap();
                // SAFETY: the whole buffer.
                unsafe { stream.fill(buffer.ptr(), 0, bytes as usize).unwrap() };
                buffer
            };
            let w = buffer(u64::from(n_out) * ty.bytes_for(u64::from(n_in)).unwrap());
            let bytes = Kernels::quantized_activation_bytes(n_in, rows);
            let (act, y) = (buffer(bytes), buffer(u64::from(n_out * rows) * 4));
            let status = buffer(16);
            let lent = Lent::behind(act.ptr(), bytes, n_in, rows, status.ptr());
            let ring = ring(path, n_in, n_out, rows, 8, &lent).unwrap();
            let said = || {
                stream.synchronize().unwrap();
                let mut word = [0u8; 4];
                status.read(0, &mut word).unwrap();
                u32::from_le_bytes(word)
            };
            // SAFETY: the buffers were sized for these shapes; the counters lie in the state.
            unsafe {
                stream.fill(lent.at, 0, state_bytes(n_out) as usize).unwrap();
                // Every piece of the first weight tile is claimed already.
                stream.fill(lent.at.offset(4 * STATE_WORDS), 0x01, 4).unwrap();
                let shape = (n_in, n_out, rows);
                launch(
                    &stream,
                    function,
                    path,
                    w.ptr().into(),
                    act.ptr(),
                    y.ptr(),
                    shape,
                    4,
                    ring,
                    lent,
                )
                .unwrap();
                assert_eq!(said(), GANG_STATUS_STUCK);
                stream.fill(status.ptr(), 0, 4).unwrap();
                let ran = kernels
                    .matmul_gang(
                        &stream,
                        ty,
                        path,
                        w.ptr(),
                        act.ptr(),
                        y.ptr(),
                        n_in,
                        n_out,
                        rows,
                        lent,
                    )
                    .unwrap();
                assert!(ran);
                assert_eq!(said(), 0);
            }
        }
    }
}
