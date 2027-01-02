//! The engine's kernels, loaded on a device, with one typed launch per kernel.
//!
//! The launches are `unsafe` because the device trusts the addresses it is
//! given. The layers above hold the allocations and are the ones that can
//! promise the ranges are right; this layer turns shapes into grid sizes and
//! keeps the argument lists in one place next to the kernel names.

use std::sync::Arc;

use ares_core::{Activation, GgmlType};

use crate::device::Device;
use crate::error::{Error, Result, check_align, invalid};
use crate::memory::{DeviceBuffer, DevicePtr, WeightPtr};
use crate::module::{Args, Function, Image, Module, image};
use crate::stream::{Event, Stream};
use types::TYPES;

mod fp4;
mod gang;
mod layout;
mod paths;
mod rows;
mod timing;
pub(crate) mod types;

pub use fp4::Fp4;
pub use gang::{GANG_MIN_ROWS, GANG_STATUS_STUCK, GangAsk, GangChoice, Gangs, Lent};
pub use layout::{
    ActivationForm, FEW_ROWS, FewPlan, FewPlans, LayoutKernel, LayoutRows, LayoutTable,
    WeightLayout,
};
pub use paths::{Fp4Times, PrefillChoice};

/// The kernel module `build.rs` compiled from `kernels/module.cu`.
static IMAGE: Image = image!("module");

/// The module of the weight kernels that multiply unquantized activations with a quantized
/// matrix, compiled from `kernels/mmv_exact.cu`.
static EXACT_IMAGE: Image = image!("mmv_exact");

/// The module of the decode kernels that multiply two matrices of one type with the same
/// activations in one launch ([`Kernels::matvec_two`]), compiled from `kernels/mmvq_two.cu`.
static TWO_IMAGE: Image = image!("mmvq_two");

/// The prefill module, compiled from `kernels/prefill.cu`: the tensor-core
/// weight kernels.
static PREFILL_IMAGE: Image = image!("prefill");

/// The second prefill module, from `kernels/prefill_more.cu`: the tensor-core weight
/// kernels of the types the first has none for, in the two f16 variants.
static PREFILL_MORE_IMAGE: Image = image!("prefill_more");

/// The LoRA kernels, from `kernels/lora.cu`.
static LORA_IMAGE: Image = image!("lora");

/// The most activation rows one launch of a weight kernel handles
/// (`ARES_MAX_BATCH` in `kernels/common.cuh`).
pub const MAX_BATCH: u32 = 8;

/// The blocks of a peer sum launch, each with its own flag
/// (`ARES_SUM_PEER_BLOCKS` in `kernels/sum_peer.cuh`).
pub(crate) const SUM_PEER_BLOCKS: u32 = 8;

/// Threads per block for kernels that reduce over a block.
const REDUCE_THREADS: u32 = 256;

/// The launch shape of the fast weight kernels (`ARES_MMVQ_WARPS` and
/// `ARES_MMVQ_ROWS` in `kernels/mmvq.cuh`): a thread block of 4 warps computes 8
/// output rows. The experts' down kernel and the router's logits have it too.
pub(crate) const MMVQ_THREADS: u32 = 128;
pub(crate) const MMVQ_ROWS_PER_BLOCK: u32 = 8;

/// A decode kernel whose codebook in shared memory takes at least this many bytes (IQ1_S and
/// IQ1_M: 16 KiB) copies it once per thread block and then walks several tiles of rows
/// (`ARES_MMVQ_WALK_TABLE_BYTES` in `kernels/mmvq.cuh`), so its launches have fewer blocks
/// than the matrix has tiles ([`DECODE_WALK_BLOCKS_PER_SM`] per multiprocessor). The other
/// codebooks (1 to 8 KiB) are cheap enough to copy for every tile, and a block per tile keeps
/// more warps resident: persistent launches of those lost 10% of the speed of IQ2_XS and
/// IQ3_S. Which kernel walks is read from the kernel when it is loaded: its static shared
/// memory is its codebook, so the launch and the kernel cannot disagree.
const DECODE_WALK_TABLE_BYTES: u32 = 16384;
const DECODE_WALK_BLOCKS_PER_SM: u32 = 12;

/// One shape of the prefill kernels (`kernels/prefill.cu`): the weight rows and
/// activation rows a thread block computes, and its threads.
#[derive(Clone, Copy, Debug)]
struct Shape {
    weight_rows: u32,
    batch_rows: u32,
    threads: u32,
}

impl Shape {
    /// The dynamic shared memory of a block (`AresMmLayout` in `kernels/mm.cuh`): two
    /// stages of a weight tile and an activation tile of 64 values per row, each row
    /// 16 bytes longer than its data so that `ldmatrix` finds no bank conflicts, with
    /// the (d, s) scales of both tiles in the int8 variant, then the type's table.
    /// `elem` is the bytes of a value in the tile: 1 for int8, 2 for f16.
    const fn shared_bytes(self, elem: u32, table: u32) -> u32 {
        let rows = self.weight_rows + self.batch_rows;
        let tiles = rows * (64 * elem + 16);
        let scales = if elem == 1 { 2 * rows * 8 } else { 0 };
        2 * (tiles + scales) + table
    }
}

/// The shapes, `[large, medium, small]` (the same for every path), and the numbers of
/// activation rows they take: up to [`MM_SMALL_ROWS`] the small one, up to
/// [`MM_MEDIUM_ROWS`] the medium one, more the large one. The large shape is a block of 16
/// warps with the whole SM to itself, which is what lets the decoding of a weight tile be
/// shared by 128 activation rows; the others are blocks of 4 warps, three (int8) or two
/// (f16) to an SM, for the rows where there are not enough tiles to fill the large ones.
const MM_SMALL_ROWS: u32 = 32;
const MM_MEDIUM_ROWS: u32 = 64;
const SHAPES: [Shape; 3] = [
    Shape { weight_rows: 128, batch_rows: 128, threads: 512 },
    Shape { weight_rows: 64, batch_rows: 64, threads: 128 },
    Shape { weight_rows: 64, batch_rows: 32, threads: 128 },
];

/// The large shape of the f16 paths on AMD's cards (`kernels/mm_shapes.cuh`): NVIDIA's does not
/// fit the 64 KiB of shared memory a block has there. The wider side is that of the activations,
/// which are cheaper to bring in than the weights are to decode.
const AMD_F16_LARGE: Shape = Shape { weight_rows: 64, batch_rows: 128, threads: 256 };

/// The shapes of the tile kernels with values of `elem` bytes, on an AMD card or not.
const fn tile_shapes(amd: bool, elem: u32) -> [Shape; 3] {
    if amd && elem == 2 { [AMD_F16_LARGE, SHAPES[1], SHAPES[2]] } else { SHAPES }
}

/// The kernels' name part for each shape.
const SHAPE_SUFFIX: [&str; 3] = ["", "m", "s"];
/// What a launch gets without asking for more shared memory.
const DEFAULT_SHARED: u32 = 48 << 10;

/// The smallest L2 cache, in bytes, for which the small and medium shapes ask L2 to
/// prefetch the next group of four steps of every row they read (see
/// `kernels/mm.cuh`). On an RTX 4070 (36 MiB) it takes the small shape from 0.34 to
/// 0.19 ms at 32 rows; on an RTX 3060 (3 MiB) it costs about 10%.
const MM_PREFETCH_L2_BYTES: u32 = 16 << 20;

/// How the prefill family reads its activations and which of its two kernels it
/// runs. See [`Kernels::prefill_path_for`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrefillPath {
    /// Integer `mma` over the weights' integer codes and activations quantized
    /// to int8 ([`Kernels::quantize_activations`]'s format, the decode kernels'
    /// too): the arithmetic of the decode kernels on the tensor cores.
    Int8,
    /// f16 `mma` with f32 accumulation over the dequantised weights and f16
    /// activations: the direct product, which rounds nothing but the f16
    /// inputs.
    F16,
    /// The f16 path with f16 accumulation, flushed to f32 every four `mma` (64
    /// values of K): the same tiles and activations as [`PrefillPath::F16`], at
    /// the rate GeForce cards give f16 accumulation (twice that of f32
    /// accumulation). 0.04 % rms from the exact product on the test data, against
    /// 1.1 % for [`PrefillPath::Int8`]. Partial sums are at most 64 products of a
    /// weight and a value of magnitude below 1 (the activations are divided per
    /// row by a power of two, see [`Kernels::prepare_prefill_activations`]), so
    /// they cannot overflow for weights up to [`WeightRange::F16_SUMS_MAX`], and
    /// they are rounded to f16 after every 8 products: a partial sum below
    /// 1.2e-4 of the row's factor to a multiple of 2^-24 of it, which an output
    /// of very small weights feels (`docs/dev/architecture/kernels.md`, "Float matrices").
    F16Flush,
}

impl PrefillPath {
    /// The index of the path in the kernels of a type (`[int8, f16, f16 flushed]`).
    const fn index(self) -> usize {
        match self {
            Self::Int8 => 0,
            Self::F16 => 1,
            Self::F16Flush => 2,
        }
    }

    /// The bytes of a value of a tile of the path: 1 for int8, 2 for f16.
    const fn value_bytes(self) -> u32 {
        match self {
            Self::Int8 => 1,
            Self::F16 | Self::F16Flush => 2,
        }
    }
}

/// What the size of a float matrix's weights (F32, F16, BF16) leaves of the tile kernels
/// ([`Kernels::matmul`]), which hold these weights as f16 without a scale. The decode kernels
/// ([`Kernels::matvec`]) multiply the weights as stored, in f32, whatever their size.
///
/// A loader asks once per matrix ([`WeightRange::of`], a pass over its bytes) and takes the
/// path [`WeightRange::path`] leaves, so that a product is never infinite where the exact one
/// is finite. A matrix of another type is always [`WeightRange::Any`]: its scales are f16
/// in the file.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum WeightRange {
    /// Every path: no weight is larger than [`WeightRange::F16_SUMS_MAX`].
    #[default]
    Any,
    /// Not [`PrefillPath::F16Flush`]: a weight is larger than [`WeightRange::F16_SUMS_MAX`],
    /// so an f16 sum of 64 products could overflow. [`PrefillPath::F16`] sums in f32.
    F32Sums,
    /// No tile kernel: a weight is larger than the largest f16 (65504), infinite or not a
    /// number, and would be an infinity in the tile.
    Beyond,
}

impl WeightRange {
    /// The largest weight the path with f16 accumulation takes: 2^9. Its partial sums are 64
    /// products of a weight and an activation of at most 1 (the rows are divided by a power
    /// of two above their largest value), so they stay below 2^15, half the range of f16,
    /// and the roundings on the way (at most a spacing of f16 each) cannot reach the rest.
    pub const F16_SUMS_MAX: f32 = 512.0;

    /// The range of a matrix of `ty` stored in `bytes`: the largest magnitude decides.
    /// Bytes beyond the last whole value are ignored.
    pub fn of(ty: GgmlType, bytes: &[u8]) -> Self {
        Self::largest(ty, bytes).map_or(Self::Any, Self::of_largest)
    }

    /// The largest magnitude of a weight of a float matrix of `ty` (F32, F16, BF16) stored in
    /// `bytes` (an infinity for an infinity or a NaN); `None` for another type.
    pub fn largest(ty: GgmlType, bytes: &[u8]) -> Option<f32> {
        // The bits of a float without its sign order as its magnitude does, and those of an
        // infinity or a NaN are above every finite number's.
        Some(match ty {
            GgmlType::F32 => {
                let bits = bytes.as_chunks::<4>().0.iter().map(|b| u32::from_le_bytes(*b));
                f32::from_bits(bits.fold(0, |m, b| m.max(b & 0x7FFF_FFFF)))
            }
            GgmlType::F16 => {
                let bits = bytes.as_chunks::<2>().0.iter().map(|b| u16::from_le_bytes(*b));
                match bits.fold(0, |m, b| m.max(b & 0x7FFF)) {
                    0x7C00.. => f32::INFINITY,
                    // A subnormal: far below any limit.
                    bits @ ..0x0400 => f32::from(bits) * 2f32.powi(-24),
                    bits => {
                        f32::from(0x0400 | (bits & 0x03FF)) * 2f32.powi(i32::from(bits >> 10) - 25)
                    }
                }
            }
            GgmlType::BF16 => {
                let bits = bytes.as_chunks::<2>().0.iter().map(|b| u16::from_le_bytes(*b));
                match bits.fold(0, |m, b| m.max(b & 0x7FFF)) {
                    0x7F80.. => f32::INFINITY,
                    bits => f32::from_bits(u32::from(bits) << 16),
                }
            }
            _ => return None,
        })
    }

    /// The range of a float matrix whose largest magnitude is `largest`.
    pub fn of_largest(largest: f32) -> Self {
        if largest <= Self::F16_SUMS_MAX {
            Self::Any
        } else if largest <= 65504.0 {
            Self::F32Sums
        } else {
            Self::Beyond
        }
    }

    /// The more restrictive of two ranges: that of a matrix made of both.
    pub fn and(self, other: Self) -> Self {
        match (self, other) {
            (Self::Beyond, _) | (_, Self::Beyond) => Self::Beyond,
            (Self::F32Sums, _) | (_, Self::F32Sums) => Self::F32Sums,
            _ => Self::Any,
        }
    }

    /// The path a matrix of this range takes where one of [`WeightRange::Any`] takes `path`:
    /// `None` is the decode kernels.
    pub fn path(self, path: Option<PrefillPath>) -> Option<PrefillPath> {
        match (self, path) {
            (Self::Beyond, _) => None,
            (Self::F32Sums, Some(PrefillPath::F16Flush)) => Some(PrefillPath::F16),
            _ => path,
        }
    }
}

/// The values of K in a piece of [`Kernels::matmul_parts`], and the most rows of a matrix
/// whose product is cut. 1024 values are whole blocks of every type.
const PIECE_VALUES: u32 = 1024;
const PIECE_MAX_ROWS: u32 = 512;

/// How one shape of the prefill kernels runs on a device
/// ([`Kernels::prefill_shapes`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PrefillShape {
    /// The weight rows and the activation rows one thread block computes.
    pub weight_rows: u32,
    pub batch_rows: u32,
    pub threads: u32,
    /// Dynamic shared memory per block, in bytes.
    pub shared_bytes: u32,
    /// Registers per thread, as the compiler allocated them.
    pub registers: u32,
    /// Blocks of this kernel one multiprocessor holds at once (registers and shared
    /// memory permitting).
    pub blocks_per_sm: u32,
    /// The most activation rows this shape is used for (`u32::MAX` for the last).
    pub up_to_rows: u32,
}

/// What a caller of the weight kernels asks for.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Precision {
    /// The fastest path per type ([`Kernels::prefill_path_for`]), measured on every
    /// device, capped or not: of the paths as fast as the fastest the most exact. What
    /// the engine runs; the server has no other.
    #[default]
    Fast,
    /// Always the f16 path with f32 accumulation, and the exact kernels' tables of the
    /// device layouts. A tool of the tests and benches, which hold a device to the CPU
    /// reference with it: no option of the server reaches it.
    Exact,
}

/// The tile kernels of one type, indexed `[path][shape]`; a type has none for a path it has no
/// variant of, and a device none of a shape whose shared memory it does not give a block
/// (the large shape of the f16 paths on Turing, 64 KiB): the next smaller shape takes its rows.
type PrefillKernels = [Option<[Option<Function>; 3]>; 3];

/// The kernels of the prefill modules on one device.
#[derive(Debug, Clone)]
struct Prefill {
    /// The kernels of each type of [`TYPES`].
    types: Vec<PrefillKernels>,
    /// The kernels over the device layouts and their tables.
    layouts: layout::Layouts,
    /// The kernels that decode every weight once a launch.
    gangs: gang::GangKernels,
    /// The kernels for a few more rows than a decode step has ([`Kernels::matvec_rows`]).
    rows: rows::Lazy,
    convert_f16: Function,
    /// Adds the sums of a product cut along K ([`Kernels::sum_pieces`]).
    sum_pieces: Function,
    /// Whether `mma` with f32 accumulation runs as fast as with f16
    /// accumulation (measured at load).
    full_rate: bool,
    /// The paths measured per type ([`Kernels::measure_prefill_path`]).
    choices: paths::Choices,
    /// The FP4 products, on class 12.0.
    fp4: Option<Fp4>,
}

/// One matrix of [`Kernels::matvec_two`]: `y = W x` for the `n_out` rows of the matrix at
/// `w`, into `n_batch * n_out` f32 values at `y`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MatvecPart {
    pub w: WeightPtr,
    pub y: DevicePtr,
    pub n_out: u32,
}

/// What one launch of [`Kernels::matvec_two`] computes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MatvecTwo {
    /// The type of `first` and `second`.
    pub ty: GgmlType,
    pub first: MatvecPart,
    pub second: Option<MatvecPart>,
    /// An F32 matrix beside them (qwen4exp's scalar gate of the shared expert, one row).
    pub side: Option<MatvecPart>,
    /// Multiplies the outputs of `first` for activation row `b` by `sigmoid(scale[b])`.
    pub scale: Option<DevicePtr>,
}

/// The decode kernel of a type on a device.
#[derive(Debug, Clone)]
struct Decode {
    function: Function,
    /// Its kernel of [`Kernels::matvec_two`] (`ares_mmvq_two_<type>`).
    two: Function,
    /// Whether a thread block walks several tiles of rows ([`DECODE_WALK_TABLE_BYTES`]).
    walks: bool,
}

/// The kernels of the engine on one device.
#[derive(Debug, Clone)]
pub struct Kernels {
    device: Device,
    add_f32: Function,
    add_to_f32: Function,
    copy_bytes: Function,
    sum_peer_f32: Function,
    sum_peer2_f32: Function,
    rms_norm_f32: Function,
    layer_norm_f32: Function,
    scale_softcap_f32: Function,
    quantize_act: Function,
    /// The decode kernel of each type of [`TYPES`].
    decode: Vec<Decode>,
    /// The kernel of [`Kernels::matvec_exact`] of each type of [`TYPES`] that has one.
    exact: Vec<Option<Function>>,
    /// The tensor-core weight kernels.
    prefill: Prefill,
    /// The LoRA kernels.
    lora_rank: Function,
    lora_add: Function,
    lora_add_picked: Function,
    lora_embed_add: Function,
    hidden_f32: Function,
}

impl Prefill {
    fn load(device: &Device) -> Result<Self> {
        let module = Module::built(device, &PREFILL_IMAGE)?;
        let more = Module::built(device, &PREFILL_MORE_IMAGE)?;
        let limit = device.info().max_shared_per_block_optin;
        let amd = device.info().gfx.is_some();
        let types = TYPES
            .iter()
            .map(|t| Self::load_type(if t.tile.int8 { &module } else { &more }, t, limit, amd))
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            types,
            layouts: layout::Layouts::load(&module, limit, amd)?,
            gangs: gang::GangKernels::load(device)?,
            rows: rows::Lazy::default(),
            convert_f16: module.function("ares_convert_f16")?,
            sum_pieces: module.function("ares_mm_sum_pieces")?,
            // AMD's matrix cores sum f16 products in f32 at the rate they have.
            full_rate: amd || probe_full_rate(device, &module)?,
            choices: Arc::default(),
            fp4: Fp4::load(device)?,
        })
    }

    /// The tile kernels of the type `t` in `module`: the int8 variant where it has one, and
    /// the two f16 ones, which are one kernel on an AMD card: its f32 sums cost nothing.
    fn load_type(
        module: &Module,
        t: &types::TypeInfo,
        limit: u32,
        amd: bool,
    ) -> Result<PrefillKernels> {
        let mut paths = Vec::new();
        for (path, (variant, elem)) in
            [("i8", 1u32), ("f16", 2u32), (if amd { "f16" } else { "h" }, 2u32)]
                .into_iter()
                .enumerate()
        {
            if path == 0 && !t.tile.int8 {
                paths.push(None);
                continue;
            }
            let mut shapes = Vec::new();
            for (shape, part) in tile_shapes(amd, elem).iter().zip(SHAPE_SUFFIX) {
                let function = module.function(&format!("ares_mm_{variant}{part}_{}", t.ty))?;
                let bytes = shape.shared_bytes(elem, t.tile.table);
                if bytes > limit {
                    shapes.push(None);
                    continue;
                }
                if bytes > DEFAULT_SHARED {
                    function.allow_dynamic_shared(bytes)?;
                }
                shapes.push(Some(function));
            }
            // The small shape takes the rows of every shape that does not fit.
            if shapes[2].is_none() {
                let bytes = SHAPES[2].shared_bytes(elem, t.tile.table);
                return Err(Error::Invalid {
                    what: "prefill kernel",
                    detail: format!(
                        "{} needs {bytes} bytes of shared memory per block, the device allows {limit}",
                        t.ty
                    ),
                });
            }
            paths.push(Some(<[Option<Function>; 3]>::try_from(shapes).expect("three shapes")));
        }
        Ok(<PrefillKernels>::try_from(paths).expect("three paths"))
    }
}

/// Whether the tensor cores of `device` run f16 `mma` with f32 accumulation as
/// fast as with f16 accumulation. NVIDIA caps the first at half the rate of the
/// second on GeForce cards (unless the cap is lifted, for example with
/// gpu-unlock); professional cards run both at the same rate. The two kernels of
/// the module (`ares_probe_mma_*`) issue the same number of `mma` and are timed
/// alternately a few times; the fastest run of each is compared, which keeps the
/// clocks of a card that is still waking up out of the result.
fn probe_full_rate(device: &Device, module: &Module) -> Result<bool> {
    /// Rounds of 8 `mma` per warp: about a millisecond on the cards measured.
    const ITERS: u32 = 1024;
    /// Warps per SM: enough to keep the tensor cores busy.
    const BLOCKS_PER_SM: u32 = 4;
    const THREADS: u32 = 256;
    /// A capped card measures about 2.0, an uncapped one 1.0.
    const CAPPED_ABOVE: f32 = 1.5;
    const ROUNDS: usize = 4;

    let f32_acc = module.function("ares_probe_mma_f32")?;
    let f16_acc = module.function("ares_probe_mma_f16")?;
    let stream = Stream::new(device, 0)?;
    let blocks = device.info().multiprocessors * BLOCKS_PER_SM;
    let out = DeviceBuffer::new(device, u64::from(blocks) * u64::from(THREADS) * 4)?;
    let (start, end) = (Event::timed(device)?, Event::timed(device)?);
    // The f16 kernel before the f32 one in every round; the first round warms up.
    let kernels = [&f16_acc, &f32_acc];
    let best = timing::time_best(&stream, (&start, &end), kernels.len(), 1, ROUNDS, |k| {
        let args = Args::new().ptr(out.ptr()).u32(ITERS);
        // SAFETY: `out` has one f32 per thread of the grid, as the probe kernels write.
        unsafe { kernels[k].launch(&stream, [blocks, 1, 1], [THREADS, 1, 1], 0, args) }
    })?;
    let (best_f16, best_f32) = (best[0], best[1]);
    Ok(best_f32 < best_f16 * CAPPED_ABOVE)
}

/// The bytes of shared memory of a block that holds a row of `floats` values, allowed for
/// `function` where they pass what every kernel may take.
pub(crate) fn row_shared(
    device: &Device,
    what: &'static str,
    function: &Function,
    floats: u32,
) -> Result<u32> {
    let bytes = floats
        .checked_mul(4)
        .filter(|b| *b <= device.info().max_shared_per_block_optin)
        .ok_or_else(|| {
            invalid(what, format!("a row of {floats} values does not fit in shared memory"))
        })?;
    if bytes > 48 << 10 {
        function.allow_dynamic_shared(bytes)?;
    }
    Ok(bytes)
}

impl Kernels {
    /// Loads the kernel modules on `device`. This also measures, in a few
    /// milliseconds, whether its tensor cores run `mma` with f32 accumulation
    /// at full rate ([`Kernels::tensor_cores_full_rate`]).
    pub fn load(device: &Device) -> Result<Self> {
        let module = Module::built(device, &IMAGE)?;
        let prefill = Prefill::load(device)?;
        let two_module = Module::built(device, &TWO_IMAGE)?;
        let decode = TYPES
            .iter()
            .map(|t| {
                let function = module.function(&format!("ares_mmvq_{}", t.ty))?;
                let two = two_module.function(&format!("ares_mmvq_two_{}", t.ty))?;
                let (_, table) = function.resources()?;
                Ok(Decode { function, two, walks: table >= DECODE_WALK_TABLE_BYTES })
            })
            .collect::<Result<Vec<_>>>()?;
        let exact_module = Module::built(device, &EXACT_IMAGE)?;
        let exact = TYPES
            .iter()
            .map(|t| {
                t.exact_align
                    .map(|_| exact_module.function(&format!("ares_mmv_exact_{}", t.ty)))
                    .transpose()
            })
            .collect::<Result<Vec<_>>>()?;
        let lora_module = Module::built(device, &LORA_IMAGE)?;
        Ok(Self {
            device: device.clone(),
            add_f32: module.function("ares_add_f32")?,
            add_to_f32: module.function("ares_add_to_f32")?,
            copy_bytes: module.function("ares_copy_bytes")?,
            sum_peer_f32: module.function("ares_sum_peer_f32")?,
            sum_peer2_f32: module.function("ares_sum_peer2_f32")?,
            rms_norm_f32: module.function("ares_rms_norm_f32")?,
            layer_norm_f32: module.function("ares_layer_norm_f32")?,
            scale_softcap_f32: module.function("ares_scale_softcap_f32")?,
            quantize_act: module.function("ares_quantize_act")?,
            decode,
            exact,
            prefill,
            lora_rank: lora_module.function("ares_lora_rank")?,
            lora_add: lora_module.function("ares_lora_add")?,
            lora_add_picked: lora_module.function("ares_lora_add_picked")?,
            lora_embed_add: lora_module.function("ares_lora_embed_add")?,
            hidden_f32: lora_module.function("ares_hidden_f32")?,
        })
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    /// `tmp = A x` for a low-rank adapter: `x` has `rows` rows of `n_in` f32 values, `a` is
    /// `rank` rows of `n_in` f32 values, and `tmp` receives `rows * rank` f32 values.
    ///
    /// # Safety
    ///
    /// The buffers must be on the stream's device and alive until the launch has run; `x`, `a`
    /// and `tmp` must not overlap.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn lora_rank(
        &self,
        stream: &Stream,
        x: DevicePtr,
        a: DevicePtr,
        tmp: DevicePtr,
        rows: u32,
        n_in: u32,
        rank: u32,
    ) -> Result<()> {
        if rows == 0 || rank == 0 || n_in == 0 {
            return Ok(());
        }
        check_align("lora input", x, 4)?;
        check_align("lora a", a, 4)?;
        check_align("lora tmp", tmp, 4)?;
        let args = Args::new().ptr(x).ptr(a).ptr(tmp).u32(rows).u32(n_in).u32(rank);
        // A warp for each rank, eight to a block.
        let grid = [rows, rank.div_ceil(8), 1];
        // SAFETY: the argument list matches ares_lora_rank; the ranges are the caller's.
        unsafe { self.lora_rank.launch(stream, grid, [256, 1, 1], 0, args) }
    }

    /// `y[row][j] += scales[row * scale_stride] * sum_r B[r][j] * tmp[row][r]`.
    ///
    /// # Safety
    ///
    /// The buffers must be on the stream's device and alive until the launch has run.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn lora_add(
        &self,
        stream: &Stream,
        tmp: DevicePtr,
        b: DevicePtr,
        y: DevicePtr,
        scales: DevicePtr,
        rows: u32,
        rank: u32,
        n_out: u32,
        scale_stride: u32,
    ) -> Result<()> {
        if rows == 0 || rank == 0 || n_out == 0 {
            return Ok(());
        }
        check_align("lora tmp", tmp, 4)?;
        check_align("lora b", b, 4)?;
        check_align("lora output", y, 4)?;
        check_align("lora scales", scales, 4)?;
        let args = Args::new()
            .ptr(tmp)
            .ptr(b)
            .ptr(y)
            .ptr(scales)
            .u32(rows)
            .u32(rank)
            .u32(n_out)
            .u32(scale_stride);
        let grid = [rows, n_out.div_ceil(256), 1];
        // SAFETY: the argument list matches ares_lora_add; the ranges are the caller's.
        unsafe { self.lora_add.launch(stream, grid, [256, 1, 1], 0, args) }
    }

    /// As [`Kernels::lora_add`], for wanted rows: the scale of row `row` is that of record
    /// row `row_offset + picked[row]` from the record's list of picked rows, and `record` is
    /// the step record on the device.
    ///
    /// # Safety
    ///
    /// As [`Kernels::lora_add`], with `record` addressing the step record whose picked rows
    /// the rows name.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn lora_add_picked(
        &self,
        stream: &Stream,
        record: DevicePtr,
        tmp: DevicePtr,
        b: DevicePtr,
        y: DevicePtr,
        scales: DevicePtr,
        rows: u32,
        rank: u32,
        n_out: u32,
        scale_stride: u32,
        row_offset: u32,
    ) -> Result<()> {
        if rows == 0 || rank == 0 || n_out == 0 {
            return Ok(());
        }
        check_align("lora record", record, 4)?;
        check_align("lora tmp", tmp, 4)?;
        check_align("lora b", b, 4)?;
        check_align("lora output", y, 4)?;
        check_align("lora scales", scales, 4)?;
        let args = Args::new()
            .ptr(record)
            .ptr(tmp)
            .ptr(b)
            .ptr(y)
            .ptr(scales)
            .u32(rows)
            .u32(rank)
            .u32(n_out)
            .u32(scale_stride)
            .u32(row_offset);
        let grid = [rows, n_out.div_ceil(256), 1];
        // SAFETY: the argument list matches ares_lora_add_picked; the ranges are the caller's.
        unsafe { self.lora_add_picked.launch(stream, grid, [256, 1, 1], 0, args) }
    }

    /// `x[row][j] += scales[row * scale_stride] * sum_r B[r][j] * A[token][r]` for the token of
    /// each row in the step record `record`.
    ///
    /// # Safety
    ///
    /// As [`Kernels::lora_add`], with `x` `rows * n_embd` f32 values and `record` the step record on
    /// the device.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn lora_embed_add(
        &self,
        stream: &Stream,
        record: DevicePtr,
        a: DevicePtr,
        b: DevicePtr,
        x: DevicePtr,
        scales: DevicePtr,
        rows: u32,
        rank: u32,
        n_embd: u32,
        n_vocab: u32,
        scale_stride: u32,
    ) -> Result<()> {
        if rows == 0 || rank == 0 || n_embd == 0 || n_vocab == 0 {
            return Ok(());
        }
        let args = Args::new()
            .ptr(record)
            .ptr(a)
            .ptr(b)
            .ptr(x)
            .ptr(scales)
            .u32(rows)
            .u32(rank)
            .u32(n_embd)
            .u32(n_vocab)
            .u32(scale_stride);
        let grid = [rows, n_embd.div_ceil(256), 1];
        // SAFETY: the argument list matches ares_lora_embed_add; the ranges are the caller's.
        unsafe { self.lora_embed_add.launch(stream, grid, [256, 1, 1], 0, args) }
    }

    /// `out[i]` is what `activation` makes of `gate[i]` and `up[i]` (`silu(gate[i]) * up[i]`), for
    /// `n` f32 values; `out` may be `gate` or `up`.
    ///
    /// # Safety
    ///
    /// `gate` (where the activation has one), `up` and `out` must address `n` f32 values on the
    /// stream's device.
    pub unsafe fn hidden_f32(
        &self,
        stream: &Stream,
        activation: Activation,
        gate: Option<DevicePtr>,
        up: DevicePtr,
        out: DevicePtr,
        n: u32,
    ) -> Result<()> {
        let gate = crate::layers::gate_of(activation, gate)?;
        if n == 0 {
            return Ok(());
        }
        let (act_form, clamp) = activation.code();
        let args = Args::new().ptr(gate).ptr(up).ptr(out).u32(n).u32(act_form).f32(clamp);
        // SAFETY: the argument list matches ares_hidden_f32; the ranges are the caller's.
        unsafe { self.hidden_f32.launch(stream, [n.div_ceil(256), 1, 1], [256, 1, 1], 0, args) }
    }

    /// `y[i] += x[i]` for `n` f32 values.
    ///
    /// # Safety
    ///
    /// `y` and `x` must each address `n` f32 values on the stream's device,
    /// alive until the launch has run.
    pub unsafe fn add_f32(
        &self,
        stream: &Stream,
        y: DevicePtr,
        x: DevicePtr,
        n: u32,
    ) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        let args = Args::new().ptr(y).ptr(x).u32(n);
        // SAFETY: the argument list matches ares_add_f32; the ranges are the
        // caller's guarantee.
        unsafe { self.add_f32.launch(stream, [n.div_ceil(256), 1, 1], [256, 1, 1], 0, args) }
    }

    /// `out[i] = a[i] + b[i]` for `n` f32 values. `out` may be `a` or `b`.
    ///
    /// # Safety
    ///
    /// `out`, `a` and `b` must each address `n` f32 values on the stream's
    /// device, alive until the launch has run.
    pub unsafe fn add_to_f32(
        &self,
        stream: &Stream,
        out: DevicePtr,
        a: DevicePtr,
        b: DevicePtr,
        n: u32,
    ) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        let args = Args::new().ptr(out).ptr(a).ptr(b).u32(n);
        // SAFETY: the argument list matches ares_add_to_f32; the ranges are
        // the caller's guarantee.
        unsafe { self.add_to_f32.launch(stream, [n.div_ceil(256), 1, 1], [256, 1, 1], 0, args) }
    }

    /// One device's part of a sum over peer access: writes `data` into every other device's
    /// receive area of `slot` and `slot.token` into its flags, waits for the others' tokens in
    /// its own flags, and writes the sum of all devices' data, in device order, to `out`. See
    /// `kernels/sum_peer.cuh`. [`Mesh`](crate::Mesh) is the caller.
    ///
    /// # Safety
    ///
    /// `data` and `out` must address `n` f32 values on the stream's device, and `slot` must be
    /// this device's push of a mesh whose regions hold `n` values. Every other device must launch
    /// its part with the same token, or this kernel waits until it gives up and writes NaN.
    /// Copies `len` bytes from `src` to `dst` with the device's cores. `src` may be
    /// page-locked host memory mapped for the device ([`PinnedBuffer::mapped`]): the loads
    /// read it over the link, and the copy does not queue at the link's copy engine behind
    /// what other streams copy (an upload of experts on another stream held a step's inbox
    /// back until it had all arrived).
    ///
    /// # Safety
    ///
    /// `dst` must address `len` bytes on the stream's device and `src` `len` bytes the
    /// device reads (its own memory, a peer's it may read, or mapped host memory), neither
    /// overlapping the other, alive and unchanged until the launch has run.
    ///
    /// [`PinnedBuffer::mapped`]: crate::PinnedBuffer::mapped
    pub unsafe fn copy_bytes(
        &self,
        stream: &Stream,
        dst: DevicePtr,
        src: DevicePtr,
        len: usize,
    ) -> Result<()> {
        if len == 0 {
            return Ok(());
        }
        // A thread a word of 16 bytes, at most 1024 blocks: the loop strides over the rest.
        let blocks = (len as u64).div_ceil(16 * 256).clamp(1, 1024) as u32;
        let args = Args::new().ptr(dst).ptr(src).u64(len as u64);
        // SAFETY: the argument list matches ares_copy_bytes; the ranges are the caller's
        // guarantee.
        unsafe { self.copy_bytes.launch(stream, [blocks, 1, 1], [256, 1, 1], 0, args) }
    }

    pub(crate) unsafe fn sum_peer_f32(
        &self,
        stream: &Stream,
        data: DevicePtr,
        out: DevicePtr,
        slot: &crate::PushSlot,
        n: u32,
    ) -> Result<()> {
        let args = Args::new()
            .ptr(data)
            .ptr(out)
            .ptr(slot.peers)
            .ptr(slot.own_recv)
            .ptr(slot.own_flags)
            .u64(slot.bytes)
            .u32(slot.n_flags)
            .u32(slot.n_peers)
            .u32(slot.rank)
            .u32(n)
            .u32(slot.token);
        // Two devices take the kernel whose loops over the devices are unrolled.
        let function = if slot.n_peers == 1 { &self.sum_peer2_f32 } else { &self.sum_peer_f32 };
        // SAFETY: the argument list matches ares_sum_peer_f32 and ares_sum_peer2_f32.
        unsafe { function.launch(stream, [SUM_PEER_BLOCKS, 1, 1], [256, 1, 1], 0, args) }
    }

    /// RMS normalisation of `rows` rows of `n` values:
    /// `y = x / sqrt(mean(x^2) + eps) * weight`. `weight` holds `n` values or
    /// is [`DevicePtr::NULL`] for no weight. `y` may be `x`.
    ///
    /// # Safety
    ///
    /// `x` and `y` must each address `rows * n` f32 values and `weight`, when
    /// not null, `n` values, on the stream's device, alive until the launch
    /// has run.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn rms_norm_f32(
        &self,
        stream: &Stream,
        x: DevicePtr,
        weight: DevicePtr,
        y: DevicePtr,
        n: u32,
        rows: u32,
        eps: f32,
    ) -> Result<()> {
        if n == 0 || rows == 0 {
            return Ok(());
        }
        let args = Args::new().ptr(x).ptr(weight).ptr(y).u32(n).f32(eps);
        // SAFETY: the argument list matches ares_rms_norm_f32.
        unsafe { self.rms_norm_f32.launch(stream, [rows, 1, 1], [REDUCE_THREADS, 1, 1], 0, args) }
    }

    /// Layer norm of `rows` rows of `n` f32 values:
    /// `y = (x - mean) / sqrt(variance + eps) * weight + bias`, the mean and variance in f32.
    /// `n` a multiple of 4. `y` may be `x`.
    ///
    /// # Safety
    ///
    /// On the stream's device and alive until the launch has run: `x` and `y` must address
    /// `rows * n` f32 values, 16-byte aligned, and `weight` and `bias` `n` each.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn layer_norm_f32(
        &self,
        stream: &Stream,
        x: DevicePtr,
        weight: DevicePtr,
        bias: DevicePtr,
        y: DevicePtr,
        n: u32,
        rows: u32,
        eps: f32,
    ) -> Result<()> {
        if n == 0 || !n.is_multiple_of(4) {
            return Err(invalid("layer norm", format!("rows of {n} values: a multiple of 4")));
        }
        if rows == 0 {
            return Ok(());
        }
        let shared = row_shared(&self.device, "layer norm", &self.layer_norm_f32, n)?;
        let args = Args::new().ptr(x).ptr(weight).ptr(bias).ptr(y).u32(n).f32(eps);
        let threads = [REDUCE_THREADS, 1, 1];
        // SAFETY: the argument list matches ares_layer_norm_f32; the ranges are the caller's.
        unsafe { self.layer_norm_f32.launch(stream, [rows, 1, 1], threads, shared, args) }
    }

    /// Scales `n` logits by `scale` and applies the tanh soft cap `cap * tanh(v / cap)`
    /// when `cap > 0`, in place.
    ///
    /// # Safety
    ///
    /// `x` must address `n` f32 values on the stream's device, alive until the launch has run.
    pub unsafe fn scale_softcap_f32(
        &self,
        stream: &Stream,
        x: DevicePtr,
        n: u32,
        scale: f32,
        cap: f32,
    ) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        let args = Args::new().ptr(x).u32(n).f32(scale).f32(cap);
        // SAFETY: the argument list matches ares_scale_softcap_f32.
        unsafe {
            self.scale_softcap_f32.launch(stream, [n.div_ceil(256), 1, 1], [256, 1, 1], 0, args)
        }
    }

    /// The bytes that [`Kernels::quantize_activations`] writes for `n_batch`
    /// rows of `n_in` activations: the int8 values, then (from the next
    /// multiple of 16 bytes) one `(scale, sum)` pair of f32 per group of 32
    /// values, then (again from the next multiple of 16) the activations
    /// themselves as f32, which the float weight types multiply exactly
    /// ([`ares_quant::act`], `kernels/quantize_act.cuh`).
    pub fn quantized_activation_bytes(n_in: u32, n_batch: u32) -> u64 {
        ares_quant::act::Layout::of(u64::from(n_in) * u64::from(n_batch)).bytes
    }

    /// Whether [`Kernels::matvec`] has a kernel for weights of type `ty`.
    pub fn has_fast_matvec(ty: GgmlType) -> bool {
        types::index(ty).is_some()
    }

    /// Quantizes `n_batch` rows of `n_in` f32 activations to the int8 format
    /// the fast weight kernels read ([`Kernels::matvec`]). One quantization
    /// serves every matrix that multiplies the same activations, whatever
    /// their types.
    ///
    /// The quantized weight types need `n_in` to be a multiple of their block (32 or
    /// 256 values; [`Kernels::matvec`] checks it); the float types take any `n_in`.
    /// `q` receives
    /// [`Kernels::quantized_activation_bytes`] bytes.
    ///
    /// # Safety
    ///
    /// On the stream's device and alive until the launch has run: `x` must
    /// address `n_batch * n_in` f32 values and `q` the bytes above, 16-byte
    /// aligned, not overlapping `x`.
    pub unsafe fn quantize_activations(
        &self,
        stream: &Stream,
        x: DevicePtr,
        q: DevicePtr,
        n_in: u32,
        n_batch: u32,
    ) -> Result<()> {
        if n_in == 0 {
            return Err(Error::Invalid {
                what: "activation quantization",
                detail: "rows of 0 values".into(),
            });
        }
        check_batch(n_batch)?;
        // SAFETY: the caller's guarantee is the one of the function it forwards to.
        unsafe { self.quantize_rows(stream, x, q, n_in, n_batch) }
    }

    /// The quantization of [`Kernels::quantize_activations`] for any number of
    /// rows (`n_in * n_batch` values must fit in 32 bits).
    unsafe fn quantize_rows(
        &self,
        stream: &Stream,
        x: DevicePtr,
        q: DevicePtr,
        n_in: u32,
        n_batch: u32,
    ) -> Result<()> {
        check_align("quantized activations", q, 16)?;
        let n_values = n_in.checked_mul(n_batch).ok_or(Error::Invalid {
            what: "activation quantization",
            detail: "size overflows u32".into(),
        })?;
        let args = Args::new().ptr(x).ptr(q).u32(n_values);
        // SAFETY: the argument list matches ares_quantize_act; the ranges are the
        // caller's guarantee.
        unsafe {
            self.quantize_act.launch(stream, [n_values.div_ceil(256), 1, 1], [256, 1, 1], 0, args)
        }
    }

    /// `y[b] = W x[b]` for a matrix `w` of type `ty` with `n_out` rows and
    /// `n_in` columns and `n_batch` (1 to [`MAX_BATCH`]) rows of activations
    /// that [`Kernels::quantize_activations`] has quantized into `q`. The
    /// weights are read once however many rows there are.
    ///
    /// This is the decode kernel, for every weight type a GGUF file can carry
    /// except the integer and double types and the activation formats Q8_1 and
    /// Q8_K. The quantized types compute with integer dot products over the
    /// quantized activations, so their results differ from the exact product by
    /// about 1% rms (the rounding of the activations; the weights are exact);
    /// the float types (F32, F16, BF16) multiply the activations as they are, and
    /// differ from it by f32 rounding only. A type without a fast kernel (see
    /// [`Kernels::has_fast_matvec`]) is refused with an error.
    ///
    /// # Safety
    ///
    /// On the stream's device and alive until the launch has run: `w` must
    /// address the matrix as GGUF stores it (`n_out` rows of `n_in` values in
    /// whole blocks of `ty`), aligned to 16 bytes for Q4_K and Q5_K, to 8 for
    /// IQ4_XS and IQ1_M, to 4 for F32, Q4_1, Q5_1, Q2_K and NVFP4, to 1 for MXFP4
    /// and to 2 for the other types (checked); `q` the quantized activations of
    /// this `n_in` and `n_batch`, 16-byte aligned (checked); `y`
    /// `n_batch * n_out` f32 values. `y` must not overlap the inputs. A matrix of
    /// MXFP4 (17-byte blocks) is read in aligned words, so the word that holds its
    /// last byte may reach up to 3 bytes past the matrix.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn matvec(
        &self,
        stream: &Stream,
        ty: GgmlType,
        w: impl Into<WeightPtr>,
        q: DevicePtr,
        y: DevicePtr,
        n_in: u32,
        n_out: u32,
        n_batch: u32,
    ) -> Result<()> {
        let w = w.into();
        let Some(index) = types::index(ty) else {
            return Err(Error::Invalid {
                what: "weight kernel type",
                detail: format!(
                    "{ty} has no fast weight kernel (it has one for {})",
                    types::names(|_| true)
                ),
            });
        };
        let (align, decode) = (TYPES[index].decode_align, &self.decode[index]);
        let block_values = ty.block_values();
        if n_in == 0 || !n_in.is_multiple_of(block_values) {
            return Err(Error::Invalid {
                what: "weight matrix",
                detail: format!(
                    "{n_in} columns are not a whole number of {ty} blocks of {block_values} values"
                ),
            });
        }
        check_batch(n_batch)?;
        check_factor(ty, w.factor)?;
        if n_out == 0 {
            return Ok(());
        }
        check_align("weight matrix", w.at, align)?;
        check_align("quantized activations", q, 16)?;
        let tiles = n_out.div_ceil(MMVQ_ROWS_PER_BLOCK);
        let blocks = if decode.walks {
            tiles.min(DECODE_WALK_BLOCKS_PER_SM * self.device.info().multiprocessors)
        } else {
            tiles
        };
        let args = Args::new().ptr(w.at).ptr(q).ptr(y).u32(n_in).u32(n_out).u32(n_batch);
        let args = args.f32(w.factor);
        // SAFETY: the argument list matches the ares_mmvq_* kernels; the ranges are the
        // caller's guarantee.
        unsafe { decode.function.launch(stream, [blocks, 1, 1], [MMVQ_THREADS, 1, 1], 0, args) }
    }

    /// Two products of the same activations in one launch, as two calls of
    /// [`Kernels::matvec`] would compute them, bit for bit: `first` and `second` (if any)
    /// are matrices of type `ty`, `side` (if any) an F32 matrix, all with `n_in` columns.
    /// With `scale` the outputs of `first` for activation row `b` are multiplied by
    /// `sigmoid(scale[b])`, with the arithmetic of `Q4Kernels::gate_scale`.
    ///
    /// For the products of a decode step that are bound by the latency of a launch rather
    /// than by their bytes (issue #265): qwen4exp's shared expert (gate and up with the
    /// scalar gate beside them, then its down product written scaled), and the small
    /// products of one input in the recurrent and attention blocks. Each matrix's thread
    /// blocks are those of its own launch, so two of them cost one launch's latency.
    ///
    /// # Safety
    ///
    /// As [`Kernels::matvec`] for each matrix (the F32 matrix aligned to 4 bytes), and
    /// `scale` must address `n_batch` f32 values. No output may overlap an input or
    /// another output.
    pub unsafe fn matvec_two(
        &self,
        stream: &Stream,
        two: &MatvecTwo,
        q: DevicePtr,
        n_in: u32,
        n_batch: u32,
    ) -> Result<()> {
        let ty = two.ty;
        let Some(index) = types::index(ty) else {
            return Err(Error::Invalid {
                what: "weight kernel type",
                detail: format!(
                    "{ty} has no fast weight kernel (it has one for {})",
                    types::names(|_| true)
                ),
            });
        };
        let (align, decode) = (TYPES[index].decode_align, &self.decode[index]);
        for (block_values, what) in
            [(ty.block_values(), "weight matrix"), (GgmlType::F32.block_values(), "f32 matrix")]
        {
            if n_in == 0 || !n_in.is_multiple_of(block_values) {
                return Err(Error::Invalid {
                    what,
                    detail: format!(
                        "{n_in} columns are not a whole number of blocks of {block_values} values"
                    ),
                });
            }
        }
        check_batch(n_batch)?;
        check_align("quantized activations", q, 16)?;
        let none = MatvecPart { w: DevicePtr::NULL.into(), y: DevicePtr::NULL, n_out: 0 };
        let second = two.second.unwrap_or(none);
        let side = two.side.unwrap_or(none);
        for (part, what) in [(&two.first, "weight matrix"), (&second, "second weight matrix")] {
            if part.n_out > 0 {
                check_align(what, part.w.at, align)?;
                check_factor(ty, part.w.factor)?;
            }
        }
        if side.n_out > 0 {
            check_align("f32 matrix", side.w.at, 4)?;
            check_factor(GgmlType::F32, side.w.factor)?;
        }
        let tiles: u32 = [two.first.n_out, second.n_out, side.n_out]
            .iter()
            .map(|n| n.div_ceil(MMVQ_ROWS_PER_BLOCK))
            .sum();
        if tiles == 0 {
            return Ok(());
        }
        let blocks = if decode.walks {
            tiles.min(DECODE_WALK_BLOCKS_PER_SM * self.device.info().multiprocessors)
        } else {
            tiles
        };
        let args = Args::new()
            .ptr(two.first.w.at)
            .ptr(two.first.y)
            .u32(two.first.n_out)
            .ptr(second.w.at)
            .ptr(second.y)
            .u32(second.n_out)
            .ptr(side.w.at)
            .ptr(side.y)
            .u32(side.n_out)
            .ptr(two.scale.unwrap_or(DevicePtr::NULL))
            .ptr(q)
            .u32(n_in)
            .u32(n_batch)
            .f32(two.first.w.factor)
            .f32(second.w.factor);
        // SAFETY: the argument list matches the ares_mmvq_two_* kernels; the ranges are the
        // caller's guarantee.
        unsafe { decode.two.launch(stream, [blocks, 1, 1], [MMVQ_THREADS, 1, 1], 0, args) }
    }

    /// `y[b] = W x[b]` as [`Kernels::matvec`], with the activations as they are: the f32
    /// section of the prepared rows at `q` (the layout of
    /// [`Kernels::quantize_activations`]; its int8 codes are not read and need not be
    /// written). The float types take their kernel of [`Kernels::matvec`], which reads the
    /// same section; a quantized type takes a kernel that decodes each weight as ggml does
    /// and sums in f32 in the order of the float kernel, so its product is that of its
    /// decoded copy in F32 up to the last bit of a weight (a decoder may fuse a multiply and
    /// an add where the CPU rounds twice). It is for the matrices the engine multiplies
    /// exactly, whatever type the file stores them in: the stream mixers and the n-gram
    /// block of qwen4exp. Every weight type has such a kernel.
    ///
    /// # Safety
    ///
    /// As [`Kernels::matvec`], except that only the f32 section of `q` is read (16-byte
    /// aligned, at the offset the layout of `n_in` and `n_batch` gives it).
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn matvec_exact(
        &self,
        stream: &Stream,
        ty: GgmlType,
        w: impl Into<WeightPtr>,
        q: DevicePtr,
        y: DevicePtr,
        n_in: u32,
        n_out: u32,
        n_batch: u32,
    ) -> Result<()> {
        let w = w.into();
        let exact =
            types::index(ty).and_then(|i| Some((TYPES[i].exact_align?, self.exact[i].as_ref()?)));
        let Some((align, function)) = exact else {
            // SAFETY: the caller's guarantee covers the float kernels, which read the f32
            // section only.
            return unsafe { self.matvec(stream, ty, w, q, y, n_in, n_out, n_batch) };
        };
        let block_values = ty.block_values();
        if n_in == 0 || !n_in.is_multiple_of(block_values) {
            return Err(Error::Invalid {
                what: "weight matrix",
                detail: format!(
                    "{n_in} columns are not a whole number of {ty} blocks of {block_values} values"
                ),
            });
        }
        check_batch(n_batch)?;
        check_factor(ty, w.factor)?;
        if n_out == 0 {
            return Ok(());
        }
        check_align("weight matrix", w.at, align)?;
        check_align("activations", q, 16)?;
        let blocks = n_out.div_ceil(MMVQ_ROWS_PER_BLOCK);
        let args = Args::new().ptr(w.at).ptr(q).ptr(y).u32(n_in).u32(n_out).u32(n_batch);
        let args = args.f32(w.factor);
        // SAFETY: the argument list matches the ares_mmv_exact_* kernels; the ranges are the
        // caller's guarantee.
        unsafe { function.launch(stream, [blocks, 1, 1], [MMVQ_THREADS, 1, 1], 0, args) }
    }

    /// Whether the tensor cores of this device run f16 `mma` with f32
    /// accumulation at the same rate as with f16 accumulation, measured when the
    /// kernels were loaded. GeForce cards halve the first (and not the integer
    /// `mma`) unless the cap has been lifted. Which path of the tile kernels is the
    /// fast one for a type is measured on every card all the same
    /// ([`Kernels::measure_prefill_path`]); this decides only between f32 and f16
    /// accumulation where nothing was measured.
    pub fn tensor_cores_full_rate(&self) -> bool {
        self.prefill.full_rate
    }

    /// The rule for which weight kernel family to use at which number of
    /// activation rows: up to this many rows the decode kernels
    /// ([`Kernels::matvec`], in launches of [`MAX_BATCH`] rows, activations
    /// quantized with [`Kernels::quantize_activations`]) are the faster family
    /// for weights of type `ty`; with more rows the tensor-core kernels
    /// ([`Kernels::matmul`]) are. `None` for a type that has no kernels.
    ///
    /// The decode kernels read the weights once per launch, so their time grows
    /// by a launch with every 8 rows; the tensor-core kernels take about the same
    /// time (0.2 to 0.3 ms for a 17408 x 5120 matrix on an RTX 4070, 0.45 to 0.75 on
    /// an RTX 3060) for any number of rows up to 48, since the time of the small
    /// shapes is that of reading and decoding the weights. They cross at 12 to 20
    /// rows (the first row count, of 8, 12, 16, 20 ..., at which the tensor-core
    /// kernels are faster in `examples/prefill_bench.rs`): 12 or 16 for the types
    /// whose decode kernels reach the memory bandwidth (the K-quants of 4 and 5 bits,
    /// IQ4_XS, IQ4_NL, IQ3_S, IQ3_XXS), 8 for Q6_K, Q3_K and Q8_0, whose decode
    /// kernels turn arithmetic-bound at a few rows, and 12 for IQ2_S and IQ2_XS. The
    /// table holds, per type, the row count with the least total loss over both GPUs
    /// and the row counts 8, 12, ..., 32: following it costs at most 13% against
    /// the faster family at any of them. It was measured with the int8 path, the one
    /// both GPUs take; the f16 path of a device with full-rate tensor cores has its
    /// own crossover, not measured. The types of the second prefill module have no
    /// int8 path: theirs were measured against the f16 path with f16 accumulation (the
    /// same rule, rows 8 to 32 on both GPUs; at most 6 % lost in total at the row count
    /// given: IQ2_XXS 16, IQ1_S 12, IQ1_M 12, Q2_0 16, Q4_0 16). Q2_K, whose decode
    /// kernel loses from 9 rows on, and the types not measured have no entry: above
    /// eight rows they take the tile kernels.
    pub fn decode_kernel_rows(ty: GgmlType) -> Option<u32> {
        types::info(ty)?.decode_rows
    }

    /// The bytes of shared memory the tile kernels' decoder of `ty` keeps its tables in
    /// (`SMEM_BYTES` of the type in `kernels/mm_types*.cuh`); `None` for a type without a
    /// tile kernel. The many-row expert kernels, which decode with the same decoders, lay
    /// out their shared memory with it.
    pub fn tile_table_bytes(ty: GgmlType) -> Option<u32> {
        Some(types::info(ty)?.tile.table)
    }

    /// Whether [`Kernels::matmul`] has a kernel of `path` for weights of type `ty` on this
    /// device: every type of [`Kernels::has_fast_matvec`] has the two f16 variants, those
    /// that are not in the first module (the float types among them) have no int8 one.
    pub fn has_prefill_path(&self, ty: GgmlType, path: PrefillPath) -> bool {
        types::index(ty).is_some_and(|i| self.prefill.types[i][path.index()].is_some())
    }

    /// The path to use for a matrix of `ty` under `precision`. [`Precision::Exact`] is
    /// always [`PrefillPath::F16`]. [`Precision::Fast`] is the path
    /// [`Kernels::measure_prefill_path`] measured for the type on this device, capped or
    /// not (the most exact of those as fast as the fastest). A type that was not measured
    /// takes the rule kept from the cards the kernels were written on, on every card:
    /// int8, except f16 for the types where f16 with f16 accumulation was not slower
    /// there (at 1024 rows on an RTX 4070 and an RTX 3060: Q4_K 1.04 and 1.02 times, IQ2_S
    /// 1.18 and 1.05, IQ2_XS 1.08 and 1.06; for the others 0.74 to 0.91) and for those
    /// without an int8 kernel, with f32 accumulation where the tensor cores run it at full
    /// rate ([`Kernels::tensor_cores_full_rate`]) and as [`PrefillPath::F16Flush`] where
    /// they do not. The activations are prepared per path
    /// ([`Kernels::prepare_prefill_activations`]), so a caller with matrices of several
    /// types prepares an input in each format it uses.
    pub fn prefill_path_for(&self, ty: GgmlType, precision: Precision) -> Result<PrefillPath> {
        match precision {
            Precision::Exact => Ok(PrefillPath::F16),
            Precision::Fast => Ok(self.prefill_choice(ty)?.path),
        }
    }

    /// The shapes the prefill kernels of `ty` come in for `path` on this device, largest
    /// first: what each needs and how it sits on this device, and up to how many activation
    /// rows [`Kernels::matmul`] uses it. A shape whose shared memory the device does not give
    /// a block (the large shape of the f16 paths on Turing) is left out, and the next one
    /// takes its rows.
    pub fn prefill_shapes(&self, ty: GgmlType, path: PrefillPath) -> Result<Vec<PrefillShape>> {
        let Some(index) = types::index(ty) else {
            return Err(Error::Invalid {
                what: "prefill kernel type",
                detail: format!("{ty} has no prefill kernel"),
            });
        };
        let (table, kernels) = (TYPES[index].tile.table, &self.prefill.types[index]);
        let (path_index, elem) = (path.index(), path.value_bytes());
        let kernels = kernels[path_index].as_ref().ok_or_else(|| no_variant(ty, path))?;
        // The largest shape the device holds takes all the rows above the next one's.
        let largest = (0..3).find(|shape| kernels[*shape].is_some()).unwrap_or(2);
        let shapes = tile_shapes(self.device.info().gfx.is_some(), elem);
        let up_to = [u32::MAX, MM_MEDIUM_ROWS, MM_SMALL_ROWS];
        (largest..3)
            .filter_map(|shape| Some((shape, kernels[shape].as_ref()?)))
            .map(|(shape, function)| {
                let info = shapes[shape];
                let shared_bytes = info.shared_bytes(elem, table);
                let (registers, _) = function.resources()?;
                Ok(PrefillShape {
                    weight_rows: info.weight_rows,
                    batch_rows: info.batch_rows,
                    threads: info.threads,
                    shared_bytes,
                    registers,
                    blocks_per_sm: function
                        .blocks_per_multiprocessor(info.threads, shared_bytes)?,
                    up_to_rows: if shape == largest { u32::MAX } else { up_to[shape] },
                })
            })
            .collect()
    }

    /// The bytes of a line of the devices' caches, and where a buffer of f16
    /// activations ([`PrefillPath::F16`], [`PrefillPath::F16Flush`]) should start: at a
    /// multiple of it. The rows of that form lie a whole number of lines apart, counted
    /// from the start of the buffer, and a step of the tile kernels reads 64 values of a
    /// row, which is one line. From a start that is 64 bytes off a line every step reads
    /// two, and the products are slower (docs/dev/architecture/devices.md, "The token embedding of
    /// `qwen35`": 1 % of a prompt on an RTX 3060). 16 bytes are all the kernels ask for;
    /// the 8-bit form, of which a step reads 64 bytes of a row, is as fast from either.
    pub const ACTIVATION_LINE: u64 = 128;

    /// The bytes [`Kernels::prepare_prefill_activations`] writes for `n_rows`
    /// rows of `n_in` activations in the format of `path`.
    pub fn prefill_activation_bytes(path: PrefillPath, n_in: u32, n_rows: u32) -> u64 {
        match path {
            PrefillPath::Int8 => Self::quantized_activation_bytes(n_in, n_rows),
            PrefillPath::F16 | PrefillPath::F16Flush => {
                // The rows lie a whole, odd number of lines of 128 bytes apart
                // (`ares_act_f16_pitch` in `kernels/mm.cuh`), so that the same place of
                // many rows does not fall into one set of the caches.
                let line = Self::ACTIVATION_LINE;
                let pitch = ((u64::from(n_in) * 2).div_ceil(line) + 1) | 1;
                let values = pitch * line * u64::from(n_rows);
                // Then, at the next multiple of 16 bytes, one f32 per row: the power of
                // two the row was divided by.
                values.next_multiple_of(16) + 4 * u64::from(n_rows)
            }
        }
    }

    /// Prepares `n_rows` rows of `n_in` f32 activations for [`Kernels::matmul`]:
    /// quantizes them to int8 ([`PrefillPath::Int8`], the format of
    /// [`Kernels::quantize_activations`], so the same bytes serve the decode
    /// kernels) or converts them to f16 ([`PrefillPath::F16`]). One preparation
    /// serves every matrix that multiplies the same activations.
    ///
    /// `n_in` must be a multiple of 32, `n_in * n_rows` must fit in 32 bits.
    ///
    /// # Safety
    ///
    /// On the stream's device and alive until the launch has run: `x` must
    /// address `n_rows * n_in` f32 values and `out` the
    /// [`Kernels::prefill_activation_bytes`] of the path, 16-byte aligned
    /// (checked), not overlapping `x`. The f16 paths are fastest when `out`
    /// starts on a line ([`Kernels::ACTIVATION_LINE`]).
    pub unsafe fn prepare_prefill_activations(
        &self,
        stream: &Stream,
        path: PrefillPath,
        x: DevicePtr,
        out: DevicePtr,
        n_in: u32,
        n_rows: u32,
    ) -> Result<()> {
        let prefill = &self.prefill;
        if n_in == 0 || !n_in.is_multiple_of(32) || n_rows == 0 {
            return Err(Error::Invalid {
                what: "prefill activations",
                detail: format!(
                    "{n_rows} rows of {n_in} values: rows must be a whole number of groups of 32 and not empty"
                ),
            });
        }
        match path {
            // SAFETY: the caller's guarantee is the one of the function it forwards to.
            PrefillPath::Int8 => unsafe { self.quantize_rows(stream, x, out, n_in, n_rows) },
            PrefillPath::F16 | PrefillPath::F16Flush => {
                check_align("prefill activations", out, 16)?;
                n_in.checked_mul(n_rows).ok_or(Error::Invalid {
                    what: "prefill activations",
                    detail: "size overflows u32".into(),
                })?;
                let args = Args::new().ptr(x).ptr(out).u32(n_in).u32(n_rows);
                // SAFETY: the argument list matches ares_convert_f16; the ranges are the
                // caller's guarantee.
                unsafe { prefill.convert_f16.launch(stream, [n_rows, 1, 1], [1024, 1, 1], 0, args) }
            }
        }
    }

    /// `y[b] = W x[b]` for a matrix `w` of type `ty` with `n_out` rows and
    /// `n_in` columns and `n_rows` rows of activations that
    /// [`Kernels::prepare_prefill_activations`] has prepared in the format of
    /// `path` into `act`. Any `n_rows` from 1 up: this is the tensor-core
    /// kernel for prompt processing, which dequantises a tile of the weights per
    /// step and uses it for 16 to 64 rows of activations (see
    /// `kernels/mm.cuh`). It is faster than the decode kernels
    /// ([`Kernels::matvec`]) from [`Kernels::decode_kernel_rows`] + 1 rows on.
    ///
    /// Int8 and f16 accumulate in f32 and agree with the decode kernels up to the
    /// rounding of what they compute with: int8 with the decode kernels'
    /// quantization of the activations, f16 with the rounding of weights and
    /// activations to f16; [`PrefillPath::F16Flush`] also rounds partial sums of
    /// 64 products to f16. The float types (F32, F16, BF16) have the two f16 paths
    /// only, with their weights as f16 operands without a scale: F16 weights are
    /// exact, BF16 weights exact within the range of normal f16 numbers, F32 weights
    /// rounded to 11 bits; a weight beyond 65504 is an infinity in the tile, so the
    /// outputs that read it are infinite or NaN, and one below 6.1e-5 keeps what an f16
    /// subnormal holds (error at most 2^-25); [`WeightRange`] tells a loader which
    /// path holds the weights of a matrix. A type without a prefill kernel is
    /// refused with an error.
    ///
    /// # Safety
    ///
    /// On the stream's device and alive until the launch has run: `w` must
    /// address the matrix as GGUF stores it (`n_out` rows of `n_in` values in
    /// whole blocks of `ty`; `n_in` a multiple of 32 as well), aligned to 16 bytes for Q4_K,
    /// Q5_K and the float types, to 8 for IQ4_XS and to 2 for the other types (checked);
    /// `act` the activations
    /// prepared for this `path`, `n_in` and `n_rows`, 16-byte aligned
    /// (checked); `y` `n_rows * n_out` f32 values. `y` must not overlap the
    /// inputs.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn matmul(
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
    ) -> Result<()> {
        // SAFETY: the caller's; one piece of all of K.
        unsafe { self.tiles(stream, ty, path, w.into(), act, y, n_in, n_out, n_rows, n_in) }
    }

    /// Into how many pieces of K [`Kernels::matmul_parts`] cuts a product with a matrix of
    /// `n_out` rows of `n_in` values: 1 for a matrix with many rows, whose tiles fill a
    /// device. The shape alone decides, not the device and not the rows of activations, so
    /// that a row's sums are the same bits everywhere.
    pub fn product_pieces(n_in: u32, n_out: u32) -> u32 {
        if n_out <= PIECE_MAX_ROWS { n_in.div_ceil(PIECE_VALUES).max(1) } else { 1 }
    }

    /// [`Kernels::matmul`] of an f16 path with the sum over K cut into
    /// [`Kernels::product_pieces`] pieces, each a grid of tiles of its own, for a matrix with few
    /// rows: 256 rows of 8192 values with 512 rows of activations are 8 tiles, and as many
    /// blocks leave most of a device idle. The f32 sums of piece `p` go to
    /// `parts + p * n_rows * n_out`; the product is their sum in the order of the pieces
    /// ([`Kernels::sum_pieces`], or a kernel that reads the pieces itself). Returns how many
    /// there are.
    ///
    /// # Safety
    ///
    /// The contract of [`Kernels::matmul`], with `parts` in the place of `y`, of
    /// `product_pieces * n_rows * n_out` f32 values.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn matmul_parts(
        &self,
        stream: &Stream,
        ty: GgmlType,
        path: PrefillPath,
        w: impl Into<WeightPtr>,
        act: DevicePtr,
        parts: DevicePtr,
        n_in: u32,
        n_out: u32,
        n_rows: u32,
    ) -> Result<u32> {
        // The int8 kernels take a whole row.
        let pieces = if path == PrefillPath::Int8 { 1 } else { Self::product_pieces(n_in, n_out) };
        let piece = if pieces == 1 { n_in } else { PIECE_VALUES };
        // SAFETY: the caller's.
        unsafe { self.tiles(stream, ty, path, w.into(), act, parts, n_in, n_out, n_rows, piece)? };
        Ok(pieces)
    }

    /// Adds the `pieces` parts of a product ([`Kernels::matmul_parts`]) of `values` sums
    /// (rows times outputs) into `y`, in their order.
    ///
    /// # Safety
    ///
    /// On the stream's device and alive until the launch has run: `parts` must address
    /// `pieces * values` f32 values and `y` `values`, apart from `parts`.
    pub unsafe fn sum_pieces(
        &self,
        stream: &Stream,
        parts: DevicePtr,
        y: DevicePtr,
        values: u32,
        pieces: u32,
    ) -> Result<()> {
        if values == 0 {
            return Ok(());
        }
        let args = Args::new().ptr(parts).ptr(y).u32(values).u32(pieces);
        let blocks = values.div_ceil(256);
        // SAFETY: the argument list matches ares_mm_sum_pieces; the ranges are the caller's.
        unsafe { self.prefill.sum_pieces.launch(stream, [blocks, 1, 1], [256, 1, 1], 0, args) }
    }

    /// The launch of [`Kernels::matmul`] with K in pieces of `piece` values (`n_in` for one;
    /// only the f16 paths take less), the sums of piece `p` at `y + p * n_rows * n_out`.
    ///
    /// # Safety
    ///
    /// As [`Kernels::matmul`], with `y` of all pieces' sums.
    #[allow(clippy::too_many_arguments)]
    unsafe fn tiles(
        &self,
        stream: &Stream,
        ty: GgmlType,
        path: PrefillPath,
        w: WeightPtr,
        act: DevicePtr,
        y: DevicePtr,
        n_in: u32,
        n_out: u32,
        n_rows: u32,
        piece: u32,
    ) -> Result<()> {
        let Some(index) = types::index(ty) else {
            return Err(Error::Invalid {
                what: "prefill kernel type",
                detail: format!(
                    "{ty} has no prefill kernel (it has one for {})",
                    types::names(|_| true)
                ),
            });
        };
        let (tile, kernels) = (TYPES[index].tile, &self.prefill.types[index]);
        // The kernels take the weights in items of 32 values; a float type has blocks of one.
        let block_values = ty.block_values().max(32);
        if n_in == 0 || !n_in.is_multiple_of(block_values) {
            return Err(Error::Invalid {
                what: "weight matrix",
                detail: format!(
                    "{n_in} columns are not a whole number of {ty} blocks of {block_values} values"
                ),
            });
        }
        if n_rows == 0 || n_in.checked_mul(n_rows).is_none() {
            return Err(Error::Invalid {
                what: "prefill kernel batch",
                detail: format!("{n_rows} rows of {n_in} values: not 1 or more, or too many"),
            });
        }
        if n_out == 0 {
            return Ok(());
        }
        check_align("weight matrix", w.at, tile.align)?;
        check_factor(ty, w.factor)?;
        check_align("prepared activations", act, 16)?;
        let (path_index, elem) = (path.index(), path.value_bytes());
        // The bytes of a row of activations: the int8 codes with their pairs (8 bytes per
        // 32 values), or f16 values.
        let act_row_bytes = match path {
            PrefillPath::Int8 => u64::from(n_in) * 9 / 8,
            PrefillPath::F16 | PrefillPath::F16Flush => u64::from(n_in) * 2,
        };
        let kernels = kernels[path_index].as_ref().ok_or_else(|| no_variant(ty, path))?;
        // The shape for the rows, or the next smaller one the device holds.
        let (shape, function) = (shape_index(n_rows)..3)
            .find_map(|shape| Some((shape, kernels[shape].as_ref()?)))
            .expect("the small shape is held");
        let shape_info = tile_shapes(self.device.info().gfx.is_some(), elem)[shape];
        let Shape { weight_rows, batch_rows, threads } = shape_info;
        let shared = shape_info.shared_bytes(elem, tile.table);
        let n_weight_tiles = n_out.div_ceil(weight_rows);
        let n_batch_tiles = n_rows.div_ceil(batch_rows);
        // The grid is ordered in groups of activation tiles that take every weight tile
        // in turn (`kernels/mm.cuh`), sized as for the kernels of the device layouts.
        let group = layout::group_of(
            self.device.info().l2_cache_bytes,
            u64::from(batch_rows) * act_row_bytes,
            n_batch_tiles,
        );
        let pieces = n_in.div_ceil(piece);
        let blocks = u64::from(n_weight_tiles) * u64::from(n_batch_tiles) * u64::from(pieces);
        let blocks = u32::try_from(blocks).map_err(|_| Error::Invalid {
            what: "prefill kernel batch",
            detail: format!("{n_out} x {n_rows} needs more blocks than a grid has"),
        })?;
        let prefetch =
            u32::from(shape != 0 && self.device.info().l2_cache_bytes >= MM_PREFETCH_L2_BYTES);
        let args = Args::new()
            .ptr(w.at)
            .ptr(act)
            .ptr(y)
            .u32(n_in)
            .u32(n_out)
            .u32(n_rows)
            .u32(group)
            .u32(prefetch)
            .f32(w.factor);
        // The f16 kernels take the piece as well.
        let args = if path == PrefillPath::Int8 { args } else { args.u32(piece) };
        // SAFETY: the argument list matches the ares_mm_* kernels; the ranges are the
        // caller's guarantee.
        unsafe { function.launch(stream, [blocks, 1, 1], [threads, 1, 1], shared, args) }
    }
}

/// The error for a path a type has no variant of (the types of the second module have
/// no int8 one).
fn no_variant(ty: GgmlType, path: PrefillPath) -> Error {
    Error::Invalid {
        what: "prefill kernel path",
        detail: format!("{ty} has no prefill kernel for the {path:?} path"),
    }
}

/// Which of the shapes takes `n_rows` rows of activations.
const fn shape_index(n_rows: u32) -> usize {
    if n_rows <= MM_SMALL_ROWS {
        2
    } else if n_rows <= MM_MEDIUM_ROWS {
        1
    } else {
        0
    }
}

/// Only the kernels of the types whose matrices carry a factor in a file apply it.
pub(crate) fn check_factor(ty: GgmlType, factor: f32) -> Result<()> {
    if factor == 1.0 || types::info(ty).is_some_and(|t| t.factor) {
        return Ok(());
    }
    Err(Error::Invalid {
        what: "weight matrix",
        detail: format!("the kernels of {ty} apply no factor ({factor}) of a matrix"),
    })
}

fn check_batch(n_batch: u32) -> Result<()> {
    if n_batch == 0 || n_batch > MAX_BATCH {
        return Err(Error::Invalid {
            what: "weight kernel batch",
            detail: format!("{n_batch} activation rows; one launch takes 1 to {MAX_BATCH}"),
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use ares_core::GgmlType;
    use ares_quant::{f32_to_bf16, f32_to_f16};

    use super::{PrefillPath, WeightRange};

    fn bytes(ty: GgmlType, values: &[f32]) -> Vec<u8> {
        values
            .iter()
            .flat_map(|v| match ty {
                GgmlType::F32 => v.to_le_bytes().to_vec(),
                GgmlType::F16 => f32_to_f16(*v).to_le_bytes().to_vec(),
                _ => f32_to_bf16(*v).to_le_bytes().to_vec(),
            })
            .collect()
    }

    /// The largest magnitude decides, of either sign and wherever it is; the limits belong
    /// to the range below them. The values are ones every float type holds.
    #[test]
    fn the_range_of_a_float_matrix_is_that_of_its_largest_weight() {
        for ty in [GgmlType::F32, GgmlType::F16, GgmlType::BF16] {
            let range = |values: &[f32]| WeightRange::of(ty, &bytes(ty, values));
            assert_eq!(range(&[]), WeightRange::Any, "{ty}");
            assert_eq!(range(&[0.0, -0.0, 3.0e-7, 0.25, -8.5]), WeightRange::Any, "{ty}");
            assert_eq!(range(&[0.25, -512.0, 3.0]), WeightRange::Any, "{ty}");
            assert_eq!(range(&[0.25, 3.0, -520.0]), WeightRange::F32Sums, "{ty}");
            assert_eq!(range(&[65280.0, 0.25]), WeightRange::F32Sums, "{ty}");
            assert_eq!(range(&[0.25, f32::INFINITY, 1.0]), WeightRange::Beyond, "{ty}");
            assert_eq!(range(&[f32::NEG_INFINITY]), WeightRange::Beyond, "{ty}");
            assert_eq!(range(&[1.0, f32::NAN]), WeightRange::Beyond, "{ty}");
        }
        // The largest f16 is within f16; the next bf16 and f32 are not.
        assert_eq!(WeightRange::of(GgmlType::F16, &0x7BFFu16.to_le_bytes()), WeightRange::F32Sums);
        assert_eq!(WeightRange::of(GgmlType::F32, &65504f32.to_le_bytes()), WeightRange::F32Sums);
        assert_eq!(WeightRange::of(GgmlType::F32, &65505f32.to_le_bytes()), WeightRange::Beyond);
        for ty in [GgmlType::F32, GgmlType::BF16] {
            assert_eq!(WeightRange::of(ty, &bytes(ty, &[1.0, -7.0e4])), WeightRange::Beyond);
            assert_eq!(WeightRange::of(ty, &bytes(ty, &[1.0e30, 2.0])), WeightRange::Beyond);
        }
        // The scales of the other types are f16 in the file: any bytes are in range.
        assert_eq!(WeightRange::of(GgmlType::Q4_K, &[0xFF; 144]), WeightRange::Any);
    }

    #[test]
    fn a_range_leaves_the_paths_that_hold_its_weights() {
        use PrefillPath::{F16, F16Flush, Int8};
        for path in [None, Some(Int8), Some(F16), Some(F16Flush)] {
            assert_eq!(WeightRange::Any.path(path), path);
            assert_eq!(WeightRange::Beyond.path(path), None);
        }
        assert_eq!(WeightRange::F32Sums.path(Some(F16Flush)), Some(F16));
        assert_eq!(WeightRange::F32Sums.path(Some(F16)), Some(F16));
        assert_eq!(WeightRange::F32Sums.path(None), None);
        let all = [WeightRange::Any, WeightRange::F32Sums, WeightRange::Beyond];
        for (i, a) in all.into_iter().enumerate() {
            for (j, b) in all.into_iter().enumerate() {
                assert_eq!(a.and(b), all[i.max(j)]);
            }
        }
    }

    /// On Turing (64 KiB of shared memory per block) every type loads: the medium and small
    /// shapes of every path fit, and the large shape of the f16 paths, which does not, leaves
    /// its rows to the medium one. On the other classes (99 KiB) every shape fits.
    #[test]
    fn every_type_has_tile_kernels_on_turing() {
        use super::{SHAPES, TYPES};
        for t in TYPES {
            for elem in [1, 2] {
                if elem == 1 && !t.tile.int8 {
                    continue;
                }
                let bytes = SHAPES.map(|shape| shape.shared_bytes(elem, t.tile.table));
                assert!(bytes[1] <= crate::TURING_SHARED_PER_BLOCK, "{} {elem}: {bytes:?}", t.ty);
                assert!(bytes[2] <= bytes[1], "{} {elem}: {bytes:?}", t.ty);
                assert!(bytes[0] <= 101_376, "{} {elem}: {bytes:?}", t.ty);
                if elem == 2 {
                    assert!(bytes[0] > crate::TURING_SHARED_PER_BLOCK, "{} {elem}", t.ty);
                }
            }
        }
    }

    /// AMD's cards have the same 64 KiB. Their large f16 shape fits it for every type whose
    /// tables take at most 8 KiB; IQ1_S's and IQ1_M's 16 KiB leave its rows to the medium one.
    #[test]
    fn the_large_shapes_fit_an_amd_card() {
        use super::{TYPES, tile_shapes};
        for t in TYPES {
            for elem in [1, 2] {
                let [large, medium, small] =
                    tile_shapes(true, elem).map(|shape| shape.shared_bytes(elem, t.tile.table));
                let fits = large <= crate::TURING_SHARED_PER_BLOCK;
                assert_eq!(fits, elem == 1 || t.tile.table <= 8192, "{} {elem}: {large}", t.ty);
                assert!(small <= medium && medium <= crate::TURING_SHARED_PER_BLOCK, "{}", t.ty);
            }
        }
    }
}
