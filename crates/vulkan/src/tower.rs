//! The kernels of the image towers (`qwen3vl_merger`, `muse-glimmer-1.5`, `pixtral`): what their passes
//! need besides the matrix products, which are the tile kernels of [`Kernels`]
//! ([`Kernels::matmul`] over activations in the f16 form of
//! [`Kernels::prepare_prefill_activations`]). The counterpart of
//! `ares_cuda::TowerKernels`, with the same methods, arguments and semantics, so that the tower
//! of `ares-model` is written once for both backends:
//!
//! - layer norm with a bias, and the tanh GELU after a bias, each written as the f16 activations
//!   of the next product (`shaders/tower_norm_f16.comp`, `tower_gelu_f16.comp`);
//! - the residual add with the product's bias, and the placing of the columns of a matrix
//!   computed in parts;
//! - the patches' bias and the learned position table resized to the grid of the image;
//! - the bias of query, key and value, the rotation of query and key by the patch's row and
//!   column, and their f16 rows per head;
//! - attention of every patch of a window over every patch of it, no mask: the whole image for
//!   Qwen's towers, windows of it for Muse Glimmer's sparse layers
//!   (`shaders/tower_attention_tile.glsl`);
//! - for Muse Glimmer: the exact (erf) GELU, the learned positions at each patch's place, the 2D
//!   rotation of query and key from three separate products, and a gather of rows
//!   (`shaders/tower_gelu_erf_f16.comp`, `tower_positions_at.comp`, `tower_rotate_planes.comp`,
//!   `tower_gather.comp`). The layer norm that starts its residual is the shared kernels'.
//! - for pixtral: the RMS norm without bias that writes the next product's f16 input, the SiLU
//!   gate `silu(gate) * up` written the same way, and the 2D rotation in this projector's order
//!   (`shaders/tower_rms_norm_f16.comp`, `tower_gate_f16.comp`, `tower_rotate_2d.comp`).
//!
//! Qwen's patches are in the merger's order (the 2 x 2 groups row by row, inside a group (0,0),
//! (0,1), (1,0), (1,1)); Muse Glimmer's in the order of its windows and pixtral's line by
//! line, with each patch's place in a buffer.
//!
//! # Against `ares_cuda::TowerKernels`
//!
//! - The f16 activations are the dense rows of `convert_act_f16.comp` with the factors behind
//!   them, [`Kernels::prefill_activation_bytes`] of this backend, not CUDA's rows at a pitch.
//! - The products of this backend need their inputs in steps of 64 values, not 32 (the tile
//!   kernels of [`Kernels::matmul`]): a matrix and the activations that feed it are padded with
//!   zero columns to it, which is the caller's (`n_pad` of [`TowerKernels::gelu_f16`]).
//! - The rotation's angles reach hundreds of radians, where GLSL's sine is not defined; they
//!   come from `shaders/trig.glsl`, the integer sine and cosine of the rotary table.
//! - The attention is a kernel on cooperative matrices where the device has them and trusts
//!   them ([`Kernels::f16_matrices`]), checked against the kernel on tiles in shared memory at
//!   load and timed against it on the same problem (the attention is not the prefill's product,
//!   so the prefill's choice of family does not decide it); the tiles, which need nothing of
//!   the device but f16 values, run where it has no matrices, the check fails, or they are not
//!   faster ([`TowerKernels::attention_kind`], which the load log names).
//!
//! All launches are `unsafe`: the device trusts the addresses it is given.

use std::sync::Arc;

use crate::device::{ComponentType, Device};
use crate::error::{Error, Result};
use crate::kernels::{Kernels, grid_1d};
use crate::memory::{DeviceBuffer, DevicePtr};
use crate::module::{Args, Lazy};
use crate::prefill::has_shape;
use crate::stream::Stream;
use crate::weights::{check_alignment, image};

/// Invocations of the kernels that work on one row per workgroup, and of those with one
/// invocation per value (`local_size_x` of the shaders).
const ROW_THREADS: u32 = 256;
/// The most input rows one output row of [`TowerKernels::norm_f16`] holds.
const NORM_MAX_GROUP: u32 = 8;
/// The most pairs of a head [`TowerKernels::rotate_heads`] keeps angles for.
const ROTATE_MAX_PAIRS: u32 = 128;
/// Queries of one workgroup of the attention on tiles (`QUERIES` of
/// `tower_attention_tile.glsl`) and of the one on matrices (`tower_attention_cm.glsl`).
const ATTENTION_QUERIES: u32 = 64;
const MATRIX_ATTENTION_QUERIES: u32 = 64;
/// The queries of one launch of the attention: a command of the device runs for a bounded time
/// (an integrated GPU's driver resets a device whose command runs for seconds), and the stream
/// submits between launches. A multiple of [`ATTENTION_QUERIES`].
const ATTENTION_CHUNK: u32 = 2048;

/// The head sizes the attention has a kernel for, and the names of the images of its two
/// kernels: on tiles in shared memory, and on cooperative matrices. Qwen's towers have heads of
/// 72 values, Muse Glimmer's of 96, pixtral's of 128.
const ATTENTION_HEADS: [(u32, &str, &str); 3] = [
    (72, "tower_attention_tile_d72", "tower_attention_cm_d72"),
    (96, "tower_attention_tile_d96", "tower_attention_cm_d96"),
    (128, "tower_attention_tile_d128", "tower_attention_cm_d128"),
];

/// The shared memory the attention on cooperative matrices takes for heads of `head_dim` values
/// (`shaders/tower_attention_cm.glsl`: keys and values of 32 rows and the queries' staging in
/// rows of the pitch and 8 halves, 88 for heads of 72, the probabilities of 4 subgroups in rows
/// of 40 halves, their scores in rows of 36 floats, and the 16 factors of each subgroup's
/// rows). A test holds it to the workgroup variables of the compiled shaders.
const fn matrix_attention_shared_bytes(head_dim: u32) -> u32 {
    let row = head_dim.next_multiple_of(16) + 8;
    2 * (2 * 32 * row + 4 * 16 * 40) + 4 * (4 * 16 * 36 + 4 * 16)
}

/// The shared memory the attention on tiles takes for heads of `head_dim` values
/// (`shaders/tower_attention_tile.glsl`: keys and values of a chunk's rows of the head's f32
/// values, and the 64 queries' f16 probabilities of a chunk in pairs). A chunk has 16 keys, or
/// the even number that fits 16 KiB. A test holds it to the compiled shaders.
#[cfg(test)]
const fn tile_attention_shared_bytes(head_dim: u32) -> u32 {
    let per_key = 2 * head_dim * 4 + 64 / 2 * 4;
    let fit = 16 * 1024 / per_key / 2 * 2;
    per_key * if fit < 16 { fit } else { 16 }
}
/// How far the attention on cooperative matrices may be from the one on tiles in the check at
/// load (relative root of the summed squares): both sum the same f16 products in f32, so they
/// part by the order of the sums and by probabilities that round to another f16 (about 1e-4).
const MATRIX_ATTENTION_TOLERANCE: f64 = 5e-3;
/// The check's problem: patches (not a multiple of the kernels' tiles, of 16 keys and 64 queries
/// or of 32 keys) and heads (the 27B's projector has 16). It is also what the two kernels are
/// timed on, so it is large enough that a launch takes milliseconds (2 ms on the matrices of an
/// RTX 4070, 4 ms on its tiles) and fills a device, and small enough to cost the load little
/// where the kernels are slow.
const CHECK_PATCHES: u32 = 2001;
const CHECK_HEADS: u32 = 16;
/// How many times each kernel is timed in the check, the best of them counting.
const CHECK_RUNS: usize = 3;

/// The shape of the tower's attention over one image: `n_head` heads of `head_dim` values for
/// each of `n_patches` patches (`ares_cuda::HeadShape`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HeadShape {
    pub n_head: u32,
    pub head_dim: u32,
    pub n_patches: u32,
}

impl HeadShape {
    /// The f16 values of one head's row of query, key or value: the head's values, then zeros
    /// up to a multiple of 16.
    pub fn pitch(&self) -> u32 {
        self.head_dim.next_multiple_of(16)
    }

    /// The bytes of query, key and value of every head and patch in the form
    /// [`TowerKernels::rotate_heads`] writes and [`TowerKernels::attention`] reads:
    /// `[part][head][patch][pitch]` f16 values, the parts query, key and value.
    pub fn bytes(&self) -> u64 {
        3 * u64::from(self.n_head) * u64::from(self.n_patches) * u64::from(self.pitch()) * 2
    }

    /// The values of a row of the tower: all heads of a patch.
    pub fn width(&self) -> u32 {
        self.n_head * self.head_dim
    }
}

/// The grid of patches of one image and the learned position table: what
/// [`TowerKernels::positions`] resizes the table to (`ares_cuda::PositionGrid`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PositionGrid {
    /// Values of a patch row.
    pub n: u32,
    /// The table's side, in patches: `side * side` rows of `n` values.
    pub side: u32,
    /// Patches per line and lines of the image; both even.
    pub pw: u32,
    pub ph: u32,
    /// The source cells per output cell along a line and a column: the host's
    /// `(pw - 1) / (side - 1)` and `(ph - 1) / (side - 1)` in f32, as the reference forms them.
    /// Not used when the grid is the table's size.
    pub sfx: f32,
    pub sfy: f32,
}

/// What the check at load found of the attention on cooperative matrices, on a made-up problem
/// of 16 heads of the tower's head size over 2001 patches.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AttentionCheck {
    /// How far the kernel on matrices was from the one on tiles (relative root of the summed
    /// squares).
    pub distance: f64,
    /// The time of one launch of the kernel on matrices, in ms (the best of a few).
    pub matrices_ms: f32,
    /// The same of the kernel on tiles.
    pub tiles_ms: f32,
}

/// Which kernel runs the attention of the head size the kernels were loaded for on a device, and
/// why.
#[derive(Clone, Debug, PartialEq)]
pub enum AttentionKind {
    /// Cooperative matrices, which the check at load found within tolerance of the tiles'
    /// kernel and faster than it.
    Matrices(AttentionCheck),
    /// Tiles in shared memory, because the device says no to the matrices or the check at load
    /// does (`why`); `check` is what it measured, where it ran.
    Tiles { why: String, check: Option<AttentionCheck> },
}

impl std::fmt::Display for AttentionKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            AttentionKind::Matrices(check) => write!(
                f,
                "the attention runs on cooperative matrices (measured at load on {CHECK_PATCHES} \
                 patches of {CHECK_HEADS} heads: {:.2} ms on matrices, {:.2} ms on tiles, \
                 {:.1e} apart)",
                check.matrices_ms, check.tiles_ms, check.distance
            ),
            AttentionKind::Tiles { why, .. } => {
                write!(f, "the attention runs on tiles in shared memory ({why})")
            }
        }
    }
}

/// The tower's kernels on one device. Pipelines are made when a kernel is first launched.
#[derive(Clone, Debug)]
pub struct TowerKernels {
    device: Device,
    norm_f16: Arc<Lazy>,
    gelu_f16: Arc<Lazy>,
    residual: Arc<Lazy>,
    place: Arc<Lazy>,
    positions: Arc<Lazy>,
    rotate_heads: Arc<Lazy>,
    angles: Arc<Lazy>,
    gelu_erf_f16: Arc<Lazy>,
    positions_at: Arc<Lazy>,
    rotate_planes: Arc<Lazy>,
    gather: Arc<Lazy>,
    rms_norm_f16: Arc<Lazy>,
    gate_f16: Arc<Lazy>,
    rotate_2d: Arc<Lazy>,
    /// The attention on tiles, by head size.
    attention: Vec<(u32, Arc<Lazy>)>,
    /// The attention on cooperative matrices, by head size (subgroups of exactly 32).
    attention_matrices: Vec<(u32, Arc<Lazy>)>,
    /// The head size the check at load ran for, and what it picked; other head sizes run on
    /// tiles.
    head_dim: u32,
    kind: AttentionKind,
}

fn invalid(what: &'static str, detail: String) -> Error {
    Error::Invalid { what, detail }
}

impl TowerKernels {
    /// Loads the kernels on the device of `kernels` for a tower whose heads have `head_dim`
    /// values: the check at load picks the attention's kernel for that head size
    /// ([`TowerKernels::attention_kind`]); an attention of another head size runs on tiles. The
    /// tower computes in f16 (`shaderFloat16`), as the f16 prefill kernels it multiplies with
    /// do: a device without it is refused here, with the reason.
    pub fn load(kernels: &Kernels, head_dim: u32) -> Result<Self> {
        let device = kernels.device();
        if !device.has_float16() {
            return Err(Error::Unsupported {
                device: device.info().name.clone(),
                reason: "the image tower computes in f16 (shaderFloat16), which this device does \
                         not have"
                    .into(),
            });
        }
        let lazy = |name: &str| -> Result<Arc<Lazy>> { Ok(Lazy::new(device, image(name)?)) };
        let mut tower = Self {
            device: device.clone(),
            norm_f16: lazy("tower_norm_f16")?,
            gelu_f16: lazy("tower_gelu_f16")?,
            residual: lazy("tower_residual")?,
            place: lazy("tower_place")?,
            positions: lazy("tower_positions")?,
            rotate_heads: lazy("tower_rotate_heads")?,
            angles: lazy("tower_angles")?,
            gelu_erf_f16: lazy("tower_gelu_erf_f16")?,
            positions_at: lazy("tower_positions_at")?,
            rotate_planes: lazy("tower_rotate_planes")?,
            gather: lazy("tower_gather")?,
            rms_norm_f16: lazy("tower_rms_norm_f16")?,
            gate_f16: lazy("tower_gate_f16")?,
            rotate_2d: lazy("tower_rotate_2d")?,
            attention: ATTENTION_HEADS
                .iter()
                .map(|(d, tile, _)| Ok((*d, lazy(tile)?)))
                .collect::<Result<_>>()?,
            attention_matrices: ATTENTION_HEADS
                .iter()
                .map(|(d, _, matrices)| Ok((*d, Lazy::new_32(device, image(matrices)?))))
                .collect::<Result<_>>()?,
            head_dim,
            kind: AttentionKind::Tiles { why: String::new(), check: None },
        };
        tower.kind = if !Self::has_attention(head_dim) {
            AttentionKind::Tiles {
                why: format!("heads of {head_dim} values have no kernel of either kind"),
                check: None,
            }
        } else {
            match matrices_unsupported(kernels, head_dim) {
                Some(why) => AttentionKind::Tiles { why, check: None },
                None => kind_after_check(tower.check_matrices()),
            }
        };
        Ok(tower)
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    /// Which kernel runs the attention of the head size the kernels were loaded for here, and
    /// why (for the load log).
    pub fn attention_kind(&self) -> &AttentionKind {
        &self.kind
    }

    /// Whether the attention of heads of `head_dim` values runs on cooperative matrices.
    fn on_matrices(&self, head_dim: u32) -> bool {
        head_dim == self.head_dim && matches!(self.kind, AttentionKind::Matrices(_))
    }

    /// Runs the attention of both kernels on a made-up problem and measures how far apart they
    /// are and how long each takes: the kernel on cooperative matrices is used only where it is
    /// the tiles' within [`MATRIX_ATTENTION_TOLERANCE`], whatever the driver's matrices do, and
    /// where it is faster. The attention is a product of f16 values with no weights, not the
    /// quantized product the prefill kernels' family is chosen by, so the kernels are timed on
    /// their own problem. The error is why the matrices are not to be used.
    fn check_matrices(&self) -> std::result::Result<AttentionCheck, String> {
        let failed =
            |what: &str, e: Error| format!("the check of the matrices failed at {what}: {e}");
        let shape =
            HeadShape { n_head: CHECK_HEADS, head_dim: self.head_dim, n_patches: CHECK_PATCHES };
        let (heads_bytes, out_bytes) =
            (shape.bytes(), u64::from(CHECK_PATCHES) * u64::from(shape.width()) * 4);
        let mut raw = vec![0u8; heads_bytes as usize];
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        for (i, half) in raw.as_chunks_mut::<2>().0.iter_mut().enumerate() {
            if (i % shape.pitch() as usize) < shape.head_dim as usize {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                let value = ((state >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 6.0;
                *half = ares_quant::f32_to_f16(value).to_le_bytes();
            }
        }
        let stream = Stream::new(&self.device).map_err(|e| failed("the stream", e))?;
        let heads =
            DeviceBuffer::new(&self.device, heads_bytes).map_err(|e| failed("memory", e))?;
        heads.write(0, &raw).map_err(|e| failed("memory", e))?;
        let out_tiles =
            DeviceBuffer::new(&self.device, out_bytes).map_err(|e| failed("memory", e))?;
        let out_matrices =
            DeviceBuffer::new(&self.device, out_bytes).map_err(|e| failed("memory", e))?;
        let run = |tiles: bool| -> Result<f32> {
            let out = if tiles { &out_tiles } else { &out_matrices };
            let started = std::time::Instant::now();
            // SAFETY: both buffers have the sizes of `shape`, and the stream is waited for below.
            unsafe {
                self.launch_attention(
                    &stream,
                    heads.ptr(),
                    out.ptr(),
                    shape,
                    (0, CHECK_PATCHES),
                    0.12,
                    tiles,
                )?
            };
            stream.synchronize()?;
            Ok(started.elapsed().as_secs_f32() * 1000.0)
        };
        let read = |buffer: &DeviceBuffer| -> Result<Vec<f32>> {
            let mut bytes = vec![0u8; out_bytes as usize];
            buffer.read(0, &mut bytes)?;
            Ok(bytes.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect())
        };
        // The first launch of each also makes its pipeline, which the timings leave out.
        run(true).map_err(|e| failed("the kernel on tiles", e))?;
        run(false).map_err(|e| failed("the kernel on matrices", e))?;
        let tiles = read(&out_tiles).map_err(|e| failed("the kernel on tiles", e))?;
        let matrices = read(&out_matrices).map_err(|e| failed("the kernel on matrices", e))?;
        let (mut diff, mut norm) = (0.0f64, 0.0f64);
        for (m, t) in matrices.iter().zip(&tiles) {
            diff += (f64::from(*m) - f64::from(*t)).powi(2);
            norm += f64::from(*t).powi(2);
        }
        let distance = (diff / norm.max(1e-30)).sqrt();
        if !distance.is_finite() || distance > MATRIX_ATTENTION_TOLERANCE {
            return Err(format!(
                "the cooperative matrices of this driver gave an attention {distance:.1e} from \
                 the tiles' (allowed {MATRIX_ATTENTION_TOLERANCE:.0e})"
            ));
        }
        let (mut matrices_ms, mut tiles_ms) = (f32::MAX, f32::MAX);
        for _ in 0..CHECK_RUNS {
            tiles_ms = tiles_ms.min(run(true).map_err(|e| failed("timing the tiles", e))?);
            matrices_ms =
                matrices_ms.min(run(false).map_err(|e| failed("timing the matrices", e))?);
        }
        Ok(AttentionCheck { distance, matrices_ms, tiles_ms })
    }

    /// Whether [`TowerKernels::attention`] has a kernel for heads of `head_dim` values.
    pub fn has_attention(head_dim: u32) -> bool {
        ATTENTION_HEADS.iter().any(|(d, ..)| *d == head_dim)
    }

    /// Makes the pipelines of every kernel now, so that no pass pays for a compilation.
    pub fn prepare(&self) -> Result<()> {
        let all = [
            &self.norm_f16,
            &self.gelu_f16,
            &self.residual,
            &self.place,
            &self.positions,
            &self.rotate_heads,
            &self.gelu_erf_f16,
            &self.positions_at,
            &self.rotate_planes,
            &self.gather,
            &self.rms_norm_f16,
            &self.gate_f16,
            &self.rotate_2d,
        ];
        for lazy in all {
            lazy.get()?;
        }
        let used = if self.on_matrices(self.head_dim) {
            &self.attention_matrices
        } else {
            &self.attention
        };
        for (_, lazy) in used.iter().filter(|(d, _)| *d == self.head_dim) {
            lazy.get()?;
        }
        Ok(())
    }

    fn grid(&self, groups: u32) -> [u32; 3] {
        grid_1d(groups, self.device.physical().max_work_group_count[0])
    }

    /// Layer norm of `n_rows * group` rows of `n` f32 values, written as `n_rows` rows of
    /// `n * group` f16 activations (the form of [`Kernels::prepare_prefill_activations`] with
    /// the f16 path): every input row is normalised on its own,
    /// `(x - mean) / sqrt(variance + eps) * weight + bias`, its mean and variance in f32, and
    /// `group` consecutive ones are one output row (the merger reads four patches as one row).
    /// `n` must be a multiple of 4, `group` 1 to 8.
    ///
    /// # Safety
    ///
    /// On the stream's device and alive until the launch has run: `x` must address
    /// `n_rows * group * n` f32 values, `weight` and `bias` `n` each, `out` the activation
    /// bytes of `n_rows` rows of `n * group` values, 16-byte aligned, not overlapping `x`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn norm_f16(
        &self,
        stream: &Stream,
        x: DevicePtr,
        weight: DevicePtr,
        bias: DevicePtr,
        out: DevicePtr,
        n: u32,
        group: u32,
        n_rows: u32,
        eps: f32,
    ) -> Result<()> {
        if n == 0
            || !n.is_multiple_of(4)
            || group == 0
            || group > NORM_MAX_GROUP
            || n.checked_mul(group).and_then(|w| w.checked_mul(n_rows)).is_none()
        {
            return Err(invalid(
                "tower norm",
                format!(
                    "{n_rows} rows of {n} values in groups of {group}: n a multiple of 4, groups \
                     1 to {NORM_MAX_GROUP}"
                ),
            ));
        }
        if n_rows == 0 {
            return Ok(());
        }
        check_alignment("tower norm output", out, 16)?;
        let args = Args::new()
            .ptr(x)
            .ptr(weight)
            .ptr(bias)
            .ptr(out)
            .u32(n)
            .u32(group)
            .u32(n_rows)
            .f32(eps);
        // SAFETY: the argument list matches tower_norm_f16.comp; the ranges are the caller's
        // guarantee.
        unsafe { self.norm_f16.get()?.launch(stream, self.grid(n_rows), args) }
    }

    /// The tanh GELU of `y + bias` for `n_rows` rows of `n` values, written as rows of `n_pad`
    /// f16 activations whose values from `n` on are zero (the input of a matrix padded with
    /// zero columns to `n_pad`, a multiple of 4).
    ///
    /// # Safety
    ///
    /// On the stream's device and alive until the launch has run: `y` must address
    /// `n_rows * n` f32 values, `bias` `n`, `out` the activation bytes of `n_rows` rows of
    /// `n_pad` values, 16-byte aligned, not overlapping `y`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gelu_f16(
        &self,
        stream: &Stream,
        y: DevicePtr,
        bias: DevicePtr,
        out: DevicePtr,
        n: u32,
        n_pad: u32,
        n_rows: u32,
    ) -> Result<()> {
        if n == 0 || n_pad < n || !n_pad.is_multiple_of(4) || n_pad.checked_mul(n_rows).is_none() {
            return Err(invalid(
                "tower GELU",
                format!("{n_rows} rows of {n} values padded to {n_pad} (a multiple of 4)"),
            ));
        }
        if n_rows == 0 {
            return Ok(());
        }
        check_alignment("tower GELU output", out, 16)?;
        let args = Args::new().ptr(y).ptr(bias).ptr(out).u32(n).u32(n_pad).u32(n_rows);
        // SAFETY: the argument list matches tower_gelu_f16.comp; the ranges are the caller's
        // guarantee.
        unsafe { self.gelu_f16.get()?.launch(stream, self.grid(n_rows), args) }
    }

    /// The residual: `x += y + bias` for `n_rows` rows of `n` values (`n` a multiple of 4), the
    /// bias added to the product before the product is added to the residual.
    ///
    /// # Safety
    ///
    /// On the stream's device and alive until the launch has run: `x` and `y` must address
    /// `n_rows * n` f32 values and `bias` `n`, all 16-byte aligned.
    pub unsafe fn residual(
        &self,
        stream: &Stream,
        x: DevicePtr,
        y: DevicePtr,
        bias: DevicePtr,
        n: u32,
        n_rows: u32,
    ) -> Result<()> {
        let values = u64::from(n) * u64::from(n_rows);
        if n == 0 || !n.is_multiple_of(4) || values > u64::from(u32::MAX) {
            return Err(invalid("tower residual", format!("{n_rows} rows of {n} values")));
        }
        if values == 0 {
            return Ok(());
        }
        for (what, ptr) in [("tower residual x", x), ("tower residual y", y), ("bias", bias)] {
            check_alignment(what, ptr, 16)?;
        }
        let groups = values.div_ceil(4).div_ceil(u64::from(ROW_THREADS));
        let args = Args::new().ptr(x).ptr(y).ptr(bias).u32(n).u32(values as u32);
        // SAFETY: the argument list matches tower_residual.comp.
        unsafe { self.residual.get()?.launch(stream, self.grid(groups as u32), args) }
    }

    /// Columns of a product computed in parts, put in their place:
    /// `dst[r][at + i] = src[r][i] + bias[i]` for `n_rows` rows of `width` values in `src` and
    /// of `dst_width` in `dst`. `bias` is the part's own (`width` values) or
    /// [`DevicePtr::NULL`] for none.
    ///
    /// # Safety
    ///
    /// On the stream's device and alive until the launch has run: `src` must address
    /// `n_rows * width` f32 values, `dst` `n_rows * dst_width`, `bias` `width` unless null;
    /// `src` and `dst` must not overlap.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn place(
        &self,
        stream: &Stream,
        src: DevicePtr,
        dst: DevicePtr,
        bias: DevicePtr,
        n_rows: u32,
        width: u32,
        dst_width: u32,
        at: u32,
    ) -> Result<()> {
        if at.checked_add(width).is_none_or(|end| end > dst_width) {
            return Err(invalid(
                "tower place",
                format!("{width} columns at {at} of rows of {dst_width}"),
            ));
        }
        let groups = (u64::from(n_rows) * u64::from(width)).div_ceil(u64::from(ROW_THREADS));
        if groups > u64::from(u32::MAX) {
            return Err(invalid("tower place", format!("{n_rows} rows of {width} values")));
        }
        if groups == 0 {
            return Ok(());
        }
        let args =
            Args::new().ptr(src).ptr(dst).ptr(bias).u32(n_rows).u32(width).u32(dst_width).u32(at);
        // SAFETY: the argument list matches tower_place.comp.
        unsafe { self.place.get()?.launch(stream, self.grid(groups as u32), args) }
    }

    /// The patches' bias and learned positions, in place: `x = (x + bias) + position` for the
    /// `grid.pw * grid.ph` patches of `x` (the patch product), the position of a patch being
    /// `table` resized bilinearly with aligned corners to the grid, or the table's own cell
    /// when the grid has its size. Every operation is the CPU reference's, in its order and in
    /// f32 without contraction.
    ///
    /// # Safety
    ///
    /// On the stream's device and alive until the launch has run: `x` must address
    /// `pw * ph * n` f32 values, `bias` `n` and `table` `side * side * n`.
    pub unsafe fn positions(
        &self,
        stream: &Stream,
        x: DevicePtr,
        bias: DevicePtr,
        table: DevicePtr,
        grid: PositionGrid,
    ) -> Result<()> {
        let PositionGrid { n, side, pw, ph, sfx, sfy } = grid;
        let patches = u64::from(pw) * u64::from(ph);
        if n == 0
            || side == 0
            || !pw.is_multiple_of(2)
            || !ph.is_multiple_of(2)
            || patches > u64::from(u32::MAX)
        {
            return Err(invalid(
                "tower positions",
                format!("a grid of {pw} x {ph} patches of {n} values from a table of side {side}"),
            ));
        }
        if patches == 0 {
            return Ok(());
        }
        let args = Args::new()
            .ptr(x)
            .ptr(bias)
            .ptr(table)
            .u32(n)
            .u32(side)
            .u32(pw)
            .u32(ph)
            .f32(sfx)
            .f32(sfy);
        // SAFETY: the argument list matches tower_positions.comp.
        unsafe { self.positions.get()?.launch(stream, self.grid(patches as u32), args) }
    }

    /// Query, key and value of patches `p0 .. p0 + n_rows` of an image of `shape.n_patches`
    /// patches (a grid of `nx` groups of 2 x 2 per line) as the attention reads them, from
    /// `qkv` (`n_rows` rows of query | key | value, each `shape.width()` values) and its
    /// `bias`: written into `heads` in the form of [`HeadShape::bytes`], query and key rotated.
    /// A head of `d` values has `d / 2` pairs `(k, k + d / 2)`; the first half of the pairs
    /// turns by the patch's row, the second by its column, pair `j` of a half by
    /// `position * step^j`, the angle built by multiplying on in f32 as the reference does.
    ///
    /// # Safety
    ///
    /// On the stream's device and alive until the launch has run: `qkv` must address
    /// `n_rows * 3 * shape.width()` f32 values, `bias` `3 * shape.width()` and `heads`
    /// [`HeadShape::bytes`].
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn rotate_heads(
        &self,
        stream: &Stream,
        qkv: DevicePtr,
        bias: DevicePtr,
        heads: DevicePtr,
        shape: HeadShape,
        p0: u32,
        n_rows: u32,
        nx: u32,
        step: f32,
    ) -> Result<()> {
        let pairs = shape.head_dim / 2;
        let fits = p0.checked_add(n_rows).is_some_and(|end| end <= shape.n_patches);
        if !shape.head_dim.is_multiple_of(4) || pairs > ROTATE_MAX_PAIRS || !fits {
            return Err(invalid(
                "tower rotation",
                format!(
                    "patches {p0} .. {p0} + {n_rows} of {} with heads of {} values (a multiple \
                     of 4, at most {})",
                    shape.n_patches,
                    shape.head_dim,
                    2 * ROTATE_MAX_PAIRS
                ),
            ));
        }
        if n_rows == 0 {
            return Ok(());
        }
        check_alignment("tower heads", heads, 4)?;
        let args = Args::new()
            .ptr(qkv)
            .ptr(bias)
            .ptr(heads)
            .u32(shape.n_head)
            .u32(shape.head_dim)
            .u32(shape.pitch())
            .u32(shape.n_patches)
            .u32(p0)
            .u32(nx)
            .u32(n_rows)
            .f32(step);
        // SAFETY: the argument list matches tower_rotate_heads.comp.
        unsafe { self.rotate_heads.get()?.launch(stream, self.grid(n_rows), args) }
    }

    /// The exact GELU, `0.5 x (1 + erf(x / sqrt 2))`, of `y + bias` for `n_rows` rows of `n`
    /// values, written as [`TowerKernels::gelu_f16`] writes the tanh one. `bias` may be
    /// [`DevicePtr::NULL`] for none. The erf is the approximation of Abramowitz and Stegun
    /// (within 1.5e-7), as llama.cpp's Vulkan backend computes it; CUDA's is `erff`.
    ///
    /// # Safety
    ///
    /// As [`TowerKernels::gelu_f16`], `bias` addressing `n` values unless null.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gelu_erf_f16(
        &self,
        stream: &Stream,
        y: DevicePtr,
        bias: DevicePtr,
        out: DevicePtr,
        n: u32,
        n_pad: u32,
        n_rows: u32,
    ) -> Result<()> {
        if n == 0 || n_pad < n || !n_pad.is_multiple_of(4) || n_pad.checked_mul(n_rows).is_none() {
            return Err(invalid(
                "tower GELU",
                format!("{n_rows} rows of {n} values padded to {n_pad} (a multiple of 4)"),
            ));
        }
        if n_rows == 0 {
            return Ok(());
        }
        check_alignment("tower GELU output", out, 16)?;
        let args = Args::new().ptr(y).ptr(bias).ptr(out).u32(n).u32(n_pad).u32(n_rows);
        // SAFETY: the argument list matches tower_gelu_erf_f16.comp; the ranges are the
        // caller's guarantee.
        unsafe { self.gelu_erf_f16.get()?.launch(stream, self.grid(n_rows), args) }
    }

    /// The learned positions at each patch's place, in place: `x += position` for the
    /// `pw * ph` patches of `x` in any order, patch `p` at column `pos[2 p]` and row
    /// `pos[2 p + 1]` (u32), its position the `side` x `side` table (rows `y * side + x` of `n`
    /// values) resized bilinearly to the `pw` x `ph` grid with ggml's half-cell centres, in f32
    /// in ggml's order of operations. No bias.
    ///
    /// # Safety
    ///
    /// On the stream's device and alive until the launch has run: `x` must address
    /// `pw * ph * n` f32 values, `table` `side * side * n` and `pos` `2 * pw * ph` u32 values
    /// (8-byte aligned), each place inside the grid.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn positions_at(
        &self,
        stream: &Stream,
        x: DevicePtr,
        table: DevicePtr,
        pos: DevicePtr,
        n: u32,
        side: u32,
        pw: u32,
        ph: u32,
    ) -> Result<()> {
        let patches = u64::from(pw) * u64::from(ph);
        if n == 0 || side == 0 || patches > u64::from(u32::MAX) {
            return Err(invalid(
                "tower positions",
                format!("a grid of {pw} x {ph} patches of {n} values from a table of side {side}"),
            ));
        }
        if patches == 0 {
            return Ok(());
        }
        check_alignment("tower places", pos, 8)?;
        let args = Args::new().ptr(x).ptr(table).ptr(pos).u32(n).u32(side).u32(pw).u32(ph);
        // SAFETY: the argument list matches tower_positions_at.comp.
        unsafe { self.positions_at.get()?.launch(stream, self.grid(patches as u32), args) }
    }

    /// Query, key and value of patches `p0 .. p0 + n_rows` of an image of `shape.n_patches`
    /// patches as the attention reads them, from three products (`planes`: the query's `n_rows`
    /// rows of `shape.width()` values, then the key's, then the value's; `bias` their three
    /// biases one after the other), query and key rotated by llama.cpp's 2D rotation: pairs of
    /// neighbours `(2 i, 2 i + 1)`, the first half turning by the patch's column + 1, the second
    /// by its row + 1 (`pos`, as for [`TowerKernels::positions_at`]), pair `i` of a half by
    /// `position * step^i`.
    ///
    /// # Safety
    ///
    /// On the stream's device and alive until the launch has run: `planes` must address
    /// `3 * n_rows * shape.width()` f32 values, `bias` `3 * shape.width()`, `pos`
    /// `2 * shape.n_patches` u32 values and `heads` [`HeadShape::bytes`].
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn rotate_planes(
        &self,
        stream: &Stream,
        planes: DevicePtr,
        bias: DevicePtr,
        heads: DevicePtr,
        pos: DevicePtr,
        shape: HeadShape,
        p0: u32,
        n_rows: u32,
        step: f32,
    ) -> Result<()> {
        let pairs = shape.head_dim / 2;
        let fits = p0.checked_add(n_rows).is_some_and(|end| end <= shape.n_patches);
        if !shape.head_dim.is_multiple_of(4) || pairs > ROTATE_MAX_PAIRS || !fits {
            return Err(invalid(
                "tower rotation",
                format!(
                    "patches {p0} .. {p0} + {n_rows} of {} with heads of {} values (a multiple \
                     of 4, at most {})",
                    shape.n_patches,
                    shape.head_dim,
                    2 * ROTATE_MAX_PAIRS
                ),
            ));
        }
        if n_rows == 0 {
            return Ok(());
        }
        check_alignment("tower heads", heads, 4)?;
        let args = Args::new()
            .ptr(planes)
            .ptr(bias)
            .ptr(heads)
            .ptr(pos)
            .u32(shape.n_head)
            .u32(shape.head_dim)
            .u32(shape.pitch())
            .u32(shape.n_patches)
            .u32(p0)
            .u32(n_rows)
            .f32(step);
        // SAFETY: the argument list matches tower_rotate_planes.comp.
        unsafe { self.rotate_planes.get()?.launch(stream, self.grid(n_rows), args) }
    }

    /// Rows by index: `dst[r] = src[index[r]]` for `n_rows` rows of `width` f32 values (`width`
    /// a multiple of 4), `index` u32 values.
    ///
    /// # Safety
    ///
    /// On the stream's device and alive until the launch has run: `dst` must address
    /// `n_rows * width` f32 values and `index` `n_rows` u32 values, each the index of a row of
    /// `src`; `src` and `dst` must not overlap and both be 16-byte aligned.
    pub unsafe fn gather(
        &self,
        stream: &Stream,
        src: DevicePtr,
        dst: DevicePtr,
        index: DevicePtr,
        n_rows: u32,
        width: u32,
    ) -> Result<()> {
        if width == 0 || !width.is_multiple_of(4) {
            return Err(invalid("tower gather", format!("rows of {width} values")));
        }
        let groups = (u64::from(n_rows) * u64::from(width / 4)).div_ceil(u64::from(ROW_THREADS));
        if groups > u64::from(u32::MAX) {
            return Err(invalid("tower gather", format!("{n_rows} rows of {width} values")));
        }
        if groups == 0 {
            return Ok(());
        }
        check_alignment("tower gather source", src, 16)?;
        check_alignment("tower gather output", dst, 16)?;
        let args = Args::new().ptr(src).ptr(dst).ptr(index).u32(n_rows).u32(width);
        // SAFETY: the argument list matches tower_gather.comp.
        unsafe { self.gather.get()?.launch(stream, self.grid(groups as u32), args) }
    }

    /// RMS normalisation of `n_rows` rows of `n` f32 values with `weight` (no bias), written
    /// as `n_rows` rows of `n_pad` f16 activations: see [`TowerKernels::rms_norm_f16`] in
    /// `ares-gpu` for the exact arithmetic, padding, rounding and factor layout.
    ///
    /// # Safety
    ///
    /// As [`TowerKernels::rms_norm_f16`] in `ares-gpu`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn rms_norm_f16(
        &self,
        stream: &Stream,
        x: DevicePtr,
        weight: DevicePtr,
        out: DevicePtr,
        n: u32,
        n_pad: u32,
        n_rows: u32,
        eps: f32,
    ) -> Result<()> {
        if n == 0 || !n.is_multiple_of(4) || n_pad < n || !n_pad.is_multiple_of(4) {
            return Err(invalid(
                "tower RMS norm",
                format!(
                    "rows of {n} values padded to {n_pad}: n and n_pad multiples of 4, n_pad >= n"
                ),
            ));
        }
        if n_rows == 0 {
            return Ok(());
        }
        check_alignment("tower RMS norm input", x, 16)?;
        check_alignment("tower RMS norm weight", weight, 16)?;
        check_alignment("tower RMS norm output", out, 16)?;
        let args = Args::new().ptr(x).ptr(weight).ptr(out).u32(n).u32(n_pad).u32(n_rows).f32(eps);
        // SAFETY: the argument list matches tower_rms_norm_f16.comp; the ranges are the caller's
        // guarantee.
        unsafe { self.rms_norm_f16.get()?.launch(stream, self.grid(n_rows), args) }
    }

    /// `silu(gate) * up` for `n_rows` rows of `n` values, written as f16 activations of `n_pad`
    /// values per row: see [`TowerKernels::gate_f16`] in `ares-gpu`.
    ///
    /// # Safety
    ///
    /// As [`TowerKernels::gate_f16`] in `ares-gpu`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gate_f16(
        &self,
        stream: &Stream,
        gate: DevicePtr,
        up: DevicePtr,
        out: DevicePtr,
        n: u32,
        n_pad: u32,
        n_rows: u32,
    ) -> Result<()> {
        if n == 0 || n_pad < n || !n_pad.is_multiple_of(4) {
            return Err(invalid(
                "tower gate",
                format!("rows of {n} values padded to {n_pad}: n_pad a multiple of 4, n_pad >= n"),
            ));
        }
        if n_rows == 0 {
            return Ok(());
        }
        check_alignment("tower gate output", out, 16)?;
        let args = Args::new().ptr(gate).ptr(up).ptr(out).u32(n).u32(n_pad).u32(n_rows);
        // SAFETY: the argument list matches tower_gate_f16.comp; the ranges are the caller's
        // guarantee.
        unsafe { self.gate_f16.get()?.launch(stream, self.grid(n_rows), args) }
    }

    /// The pixtral 2D rotation and the f16 rows per head of query, key and value: see
    /// [`TowerKernels::rotate_2d`] in `ares-gpu`.
    ///
    /// # Safety
    ///
    /// As [`TowerKernels::rotate_2d`] in `ares-gpu`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn rotate_2d(
        &self,
        stream: &Stream,
        planes: DevicePtr,
        heads: DevicePtr,
        pos: DevicePtr,
        shape: HeadShape,
        p0: u32,
        n_rows: u32,
        step: f32,
        odd: f32,
    ) -> Result<()> {
        let pairs = shape.head_dim / 2;
        let fits = p0.checked_add(n_rows).is_some_and(|end| end <= shape.n_patches);
        if !shape.head_dim.is_multiple_of(4) || pairs > ROTATE_MAX_PAIRS || !fits {
            return Err(invalid(
                "tower rotation",
                format!(
                    "patches {p0} .. {p0} + {n_rows} of {} with heads of {} values (a multiple \
                     of 4, at most {})",
                    shape.n_patches,
                    shape.head_dim,
                    2 * ROTATE_MAX_PAIRS
                ),
            ));
        }
        if n_rows == 0 {
            return Ok(());
        }
        check_alignment("tower heads", heads, 4)?;
        let args = Args::new()
            .ptr(planes)
            .ptr(heads)
            .ptr(pos)
            .u32(shape.n_head)
            .u32(shape.head_dim)
            .u32(shape.pitch())
            .u32(shape.n_patches)
            .u32(p0)
            .u32(n_rows)
            .f32(step)
            .f32(odd);
        // SAFETY: the argument list matches tower_rotate_2d.comp; the ranges are the caller's
        // guarantee.
        unsafe { self.rotate_2d.get()?.launch(stream, self.grid(n_rows), args) }
    }

    /// Attention of every patch over every patch, head by head:
    /// `out[p][h * d ..] = sum_j softmax_j(q_p . k_j * scale) v_j` from `heads` in the form of
    /// [`HeadShape::bytes`], written as rows of `shape.width()` f32 values. Products of f16
    /// operands with f32 sums, the softmax in f32, the probabilities rounded to f16 for the
    /// second product. The queries are launched in chunks, so that no command runs for long.
    /// The whole image is one window of [`TowerKernels::attention_window`].
    ///
    /// # Safety
    ///
    /// On the stream's device and alive until the launch has run: `heads` must address
    /// [`HeadShape::bytes`] and `out` `n_patches * shape.width()` f32 values, 16-byte aligned;
    /// they must not overlap.
    pub unsafe fn attention(
        &self,
        stream: &Stream,
        heads: DevicePtr,
        out: DevicePtr,
        shape: HeadShape,
        scale: f32,
    ) -> Result<()> {
        // SAFETY: the caller's guarantee; the window is the whole image.
        unsafe { self.attention_window(stream, heads, out, shape, 0, shape.n_patches, scale) }
    }

    /// The attention of the patches `first .. first + count` of an image among themselves, as
    /// [`TowerKernels::attention`] computes it for all of them: their queries attend their keys
    /// only, and their rows of `out` are written, no other. Muse Glimmer's sparse layers attend
    /// in windows, which its patch order makes ranges of patches.
    ///
    /// # Safety
    ///
    /// As [`TowerKernels::attention`].
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn attention_window(
        &self,
        stream: &Stream,
        heads: DevicePtr,
        out: DevicePtr,
        shape: HeadShape,
        first: u32,
        count: u32,
        scale: f32,
    ) -> Result<()> {
        let tiles = !self.on_matrices(shape.head_dim);
        // SAFETY: the caller's guarantee.
        unsafe { self.launch_attention(stream, heads, out, shape, (first, count), scale, tiles) }
    }

    /// [`TowerKernels::attention_window`] on the kernel on tiles in shared memory, whatever
    /// [`TowerKernels::attention_kind`] says: the reference the check at load holds the kernel on
    /// matrices to, which the tests hold to the host's attention as well.
    ///
    /// # Safety
    ///
    /// As [`TowerKernels::attention`].
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn attention_on_tiles(
        &self,
        stream: &Stream,
        heads: DevicePtr,
        out: DevicePtr,
        shape: HeadShape,
        first: u32,
        count: u32,
        scale: f32,
    ) -> Result<()> {
        // SAFETY: the caller's guarantee.
        unsafe { self.launch_attention(stream, heads, out, shape, (first, count), scale, true) }
    }

    /// [`TowerKernels::attention`] on the kernel on tiles or the one on matrices.
    ///
    /// # Safety
    ///
    /// As [`TowerKernels::attention`].
    #[allow(clippy::too_many_arguments)]
    unsafe fn launch_attention(
        &self,
        stream: &Stream,
        heads: DevicePtr,
        out: DevicePtr,
        shape: HeadShape,
        (window, count): (u32, u32),
        scale: f32,
        tiles: bool,
    ) -> Result<()> {
        let Some(end) = window.checked_add(count).filter(|end| *end <= shape.n_patches) else {
            return Err(invalid(
                "tower attention",
                format!("a window of {count} patches at {window} of {}", shape.n_patches),
            ));
        };
        let kernels = if tiles { &self.attention } else { &self.attention_matrices };
        let Some((_, kernel)) = kernels.iter().find(|(d, _)| *d == shape.head_dim) else {
            return Err(invalid(
                "tower attention",
                format!(
                    "heads of {} values have no kernel (there is one for {:?})",
                    shape.head_dim,
                    ATTENTION_HEADS.map(|(d, ..)| d)
                ),
            ));
        };
        if count == 0 || shape.n_head == 0 {
            return Ok(());
        }
        let limit = self.device.physical().max_work_group_count;
        if shape.n_head > limit[1] {
            return Err(invalid(
                "tower attention",
                format!("{} heads; the device launches at most {}", shape.n_head, limit[1]),
            ));
        }
        check_alignment("tower heads", heads, 16)?;
        check_alignment("tower attention output", out, 16)?;
        let function = kernel.get()?;
        let scale_log2 = (f64::from(scale) * std::f64::consts::LOG2_E) as f32;
        let mut first = window;
        while first < end {
            let queries = ATTENTION_CHUNK.min(end - first);
            let args = Args::new()
                .ptr(heads)
                .ptr(out)
                .u32(shape.n_patches)
                .u32(shape.n_head)
                .u32(first)
                .u32(window)
                .u32(end)
                .f32(scale_log2);
            let per_group = if tiles { ATTENTION_QUERIES } else { MATRIX_ATTENTION_QUERIES };
            let grid = [queries.div_ceil(per_group), shape.n_head, 1];
            // SAFETY: the argument list matches tower_attention_tile.glsl.
            unsafe { function.launch(stream, grid, args)? };
            first += queries;
        }
        Ok(())
    }

    /// Cosine and sine of `n` angles in radians, each at least 0 and below 2^24, as `n` pairs of
    /// f32 at `out`: the function behind the rotation of [`TowerKernels::rotate_heads`], correctly
    /// rounded for every angle (the CUDA kernel's `cosf` and `sinf` are within an ulp or two of
    /// it). Launched on its own, so that tests hold it to the host's over the whole range.
    ///
    /// # Safety
    ///
    /// On the stream's device and alive until the launch has run: `angles` must address `n` f32
    /// values and `out` `2 * n`, 8-byte aligned.
    pub unsafe fn cos_sin(
        &self,
        stream: &Stream,
        angles: DevicePtr,
        out: DevicePtr,
        n: u32,
    ) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        check_alignment("tower angles", out, 8)?;
        let args = Args::new().ptr(angles).ptr(out).u32(n);
        let groups = n.div_ceil(ROW_THREADS);
        // SAFETY: the argument list matches tower_angles.comp.
        unsafe { self.angles.get()?.launch(stream, self.grid(groups), args) }
    }
}

/// The kernel the check at load picks: the one on matrices where it passed the check and is
/// faster than the one on tiles (a tie is the tiles', which need less of the device), else the
/// tiles, with the reason.
fn kind_after_check(check: std::result::Result<AttentionCheck, String>) -> AttentionKind {
    match check {
        Ok(check) if check.matrices_ms < check.tiles_ms => AttentionKind::Matrices(check),
        Ok(check) => AttentionKind::Tiles {
            why: format!(
                "the cooperative matrices are not faster here: {:.2} ms against {:.2} ms on tiles \
                 for {CHECK_PATCHES} patches of {CHECK_HEADS} heads, measured at load",
                check.matrices_ms, check.tiles_ms
            ),
            check: Some(check),
        },
        Err(why) => AttentionKind::Tiles { why, check: None },
    }
}

/// Why the attention cannot run on cooperative matrices on the device of `kernels`, if it
/// cannot: the load must trust the device's matrices of f16 ([`Kernels::f16_matrices`]: the
/// shapes are there and, where the driver is not a known one, the load's check of them against
/// the host passed), with the shape of 16 x 16 x 16 of f16 into f32, subgroups of 32 and shared
/// memory for the tiles. Which family serves the prefill's quantized products does not matter:
/// the attention is timed against its own kernel on tiles.
fn matrices_unsupported(kernels: &Kernels, head_dim: u32) -> Option<String> {
    let device = kernels.device();
    let physical = device.physical();
    if !kernels.f16_matrices() {
        return Some(
            "no cooperative matrices of f16 that the load trusts (none, or its check of them \
             failed)"
                .into(),
        );
    }
    if !physical.runs_32 {
        return Some("the matrices' kernel needs subgroups of 32".into());
    }
    let needs = matrix_attention_shared_bytes(head_dim);
    if physical.max_shared_memory < needs {
        return Some(format!(
            "its workgroups have {} bytes of shared memory, the matrices' kernel needs {needs} \
             for heads of {head_dim} values",
            physical.max_shared_memory
        ));
    }
    if !has_shape(device, (16, 16, 16), ComponentType::F16, ComponentType::F16, ComponentType::F32)
    {
        return Some("no cooperative matrices of f16 with f32 sums".into());
    }
    None
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use super::*;
    use crate::module::spirv_words;

    fn check(matrices_ms: f32, tiles_ms: f32) -> AttentionCheck {
        AttentionCheck { distance: 3e-5, matrices_ms, tiles_ms }
    }

    /// The matrices are the attention's kernel where the check passed and they are faster than
    /// the tiles on the attention's own problem; where they are as fast or slower, or the check
    /// failed, the tiles are, and the kind says why (the load log prints it).
    #[test]
    fn the_attention_takes_the_matrices_where_the_check_finds_them_faster() {
        let faster = kind_after_check(Ok(check(4.0, 10.0)));
        assert_eq!(faster, AttentionKind::Matrices(check(4.0, 10.0)));
        assert!(faster.to_string().contains("4.00 ms on matrices, 10.00 ms on tiles"), "{faster}");
        for (matrices_ms, tiles_ms) in [(10.0, 4.0), (5.0, 5.0)] {
            let kind = kind_after_check(Ok(check(matrices_ms, tiles_ms)));
            let AttentionKind::Tiles { why, check: Some(found) } = &kind else {
                panic!("{kind:?}");
            };
            assert_eq!((found.matrices_ms, found.tiles_ms), (matrices_ms, tiles_ms));
            assert!(why.contains("not faster") && why.contains("measured at load"), "{why}");
        }
        let failed = kind_after_check(Err("the matrices gave 1e-1 from the tiles'".into()));
        assert_eq!(
            failed,
            AttentionKind::Tiles {
                why: "the matrices gave 1e-1 from the tiles'".into(),
                check: None
            }
        );
        assert!(failed.to_string().contains("on tiles in shared memory (the matrices gave"));
    }

    /// The bytes of the workgroup variables (`shared` in the shader) of a SPIR-V module: the
    /// shared memory a device must have for it.
    fn workgroup_bytes(words: &[u32]) -> u64 {
        const OP_TYPE_INT: u32 = 21;
        const OP_TYPE_FLOAT: u32 = 22;
        const OP_TYPE_VECTOR: u32 = 23;
        const OP_TYPE_ARRAY: u32 = 28;
        const OP_TYPE_POINTER: u32 = 32;
        const OP_CONSTANT: u32 = 43;
        const OP_VARIABLE: u32 = 59;
        const WORKGROUP: u32 = 4;
        // Result id to its size in bytes (types), to its value (constants), pointer type to the
        // type it points at, and the pointer types of the workgroup variables.
        let (mut size, mut value, mut pointee) = (HashMap::new(), HashMap::new(), HashMap::new());
        let mut variables = Vec::new();
        let mut at = 5;
        while at < words.len() {
            let (count, opcode) = ((words[at] >> 16) as usize, words[at] & 0xffff);
            let operands = &words[at + 1..at + count];
            match opcode {
                OP_TYPE_INT | OP_TYPE_FLOAT => {
                    size.insert(operands[0], u64::from(operands[1] / 8));
                }
                OP_TYPE_VECTOR => {
                    size.insert(operands[0], u64::from(operands[2]) * size[&operands[1]]);
                }
                OP_TYPE_ARRAY => {
                    size.insert(operands[0], u64::from(value[&operands[2]]) * size[&operands[1]]);
                }
                OP_TYPE_POINTER => {
                    pointee.insert(operands[0], operands[2]);
                }
                OP_CONSTANT => {
                    value.insert(operands[1], operands[2]);
                }
                OP_VARIABLE if operands[2] == WORKGROUP => variables.push(operands[0]),
                _ => {}
            }
            at += count;
        }
        variables.iter().map(|pointer| size[&pointee[pointer]]).sum()
    }

    /// The attention on tiles runs on every device, so its workgroup variables are within the 16
    /// KiB of shared memory Vulkan guarantees (the probabilities' read-back takes 2 KiB of the
    /// 11 for heads of 72 values, of the 14 for heads of 96); for heads of 128 a chunk of 14 keys
    /// takes the place of 16.
    #[test]
    fn the_attention_on_tiles_fits_the_shared_memory_every_device_has() {
        assert_eq!(tile_attention_shared_bytes(72), 11264);
        assert_eq!(tile_attention_shared_bytes(96), 14336);
        assert_eq!(tile_attention_shared_bytes(128), 16128);
        for (d, name, _) in ATTENTION_HEADS {
            let words = spirv_words(image(name).unwrap()).unwrap();
            let bytes = workgroup_bytes(&words);
            assert!(bytes <= 16 * 1024, "{name}: {bytes} bytes");
            assert_eq!(bytes, u64::from(tile_attention_shared_bytes(d)), "{name}");
        }
    }

    /// The constant that gates the attention on cooperative matrices by the device's shared
    /// memory is what the compiled shader declares: one that is too small passes a device the
    /// pipeline then cannot be made on.
    #[test]
    fn the_shared_memory_the_matrices_attention_needs_is_what_its_shader_declares() {
        assert_eq!(matrix_attention_shared_bytes(72), 25856);
        assert_eq!(matrix_attention_shared_bytes(96), 27904);
        assert_eq!(matrix_attention_shared_bytes(128), 32000);
        for (d, _, name) in ATTENTION_HEADS {
            let words = spirv_words(image(name).unwrap()).unwrap();
            let bytes = workgroup_bytes(&words);
            assert_eq!(u64::from(matrix_attention_shared_bytes(d)), bytes, "{name}");
        }
    }
}
