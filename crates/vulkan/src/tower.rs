//! The kernels of the image tower (`qwen3vl_merger`): what its pass needs besides the matrix
//! products, which are the tile kernels of [`Kernels`] ([`Kernels::matmul`] over activations in
//! the f16 form of [`Kernels::prepare_prefill_activations`]). The counterpart of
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
//! - attention of every patch over every patch, no mask (`shaders/tower_attention_tile.glsl`).
//!
//! Patches are in the merger's order (the 2 x 2 groups row by row, inside a group (0,0), (0,1),
//! (1,0), (1,1)).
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
//! - The attention is a kernel on cooperative matrices where the device has them (the kernel
//!   the prefill uses their tensor cores for), checked against the kernel on tiles in shared
//!   memory at load; the tiles, which need nothing of the device but f16 values, run where it
//!   has none or the check fails ([`TowerKernels::attention_kind`]).
//!
//! All launches are `unsafe`: the device trusts the addresses it is given.

use std::sync::Arc;

use crate::device::{ComponentType, Device};
use crate::error::{Error, Result};
use crate::kernels::{Kernels, grid_1d};
use crate::memory::{DeviceBuffer, DevicePtr};
use crate::module::{Args, Lazy};
use crate::prefill::{PrefillKernels, has_shape};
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
/// kernels: on tiles in shared memory, and on cooperative matrices.
const ATTENTION_HEADS: [(u32, &str, &str); 1] =
    [(72, "tower_attention_tile_d72", "tower_attention_cm_d72")];
/// The shared memory the attention on cooperative matrices takes
/// (`shaders/tower_attention_cm.glsl`: keys and values of 32 rows and the queries' staging in
/// rows of 88 halves, the probabilities of 4 subgroups in rows of 40 halves, their scores in
/// rows of 36 floats, and the rows' factors).
const MATRIX_ATTENTION_SHARED_BYTES: u32 = 2 * (2 * 32 * 88 + 4 * 16 * 40) + 4 * (4 * 16 * 36 + 16);
/// How far the attention on cooperative matrices may be from the one on tiles in the check at
/// load (relative root of the summed squares): both sum the same f16 products in f32, so they
/// part by the order of the sums and by probabilities that round to another f16 (about 1e-4).
const MATRIX_ATTENTION_TOLERANCE: f64 = 5e-3;
/// The check's problem: patches (not a multiple of the kernels' tiles) and heads.
const CHECK_PATCHES: u32 = 100;
const CHECK_HEADS: u32 = 2;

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

/// Which kernel runs the attention on a device, and why.
#[derive(Clone, Debug, PartialEq)]
pub enum AttentionKind {
    /// Cooperative matrices, which the check at load found `distance` from the tiles' kernel
    /// (relative root of the summed squares).
    Matrices { distance: f64 },
    /// Tiles in shared memory, because the device or the check says no to the matrices.
    Tiles { why: String },
}

impl std::fmt::Display for AttentionKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            AttentionKind::Matrices { distance } => write!(
                f,
                "the attention runs on cooperative matrices (checked at load: {distance:.1e} \
                 from the kernel on tiles)"
            ),
            AttentionKind::Tiles { why } => {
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
    /// The attention on tiles, by head size.
    attention: Vec<(u32, Arc<Lazy>)>,
    /// The attention on cooperative matrices, by head size (subgroups of exactly 32).
    attention_matrices: Vec<(u32, Arc<Lazy>)>,
    kind: AttentionKind,
}

fn invalid(what: &'static str, detail: String) -> Error {
    Error::Invalid { what, detail }
}

impl TowerKernels {
    /// Loads the kernels on the device of `kernels`. The tower computes in f16 (`shaderFloat16`),
    /// as the f16 prefill kernels it multiplies with do: a device without it is refused here,
    /// with the reason.
    pub fn load(kernels: &Kernels) -> Result<Self> {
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
            attention: ATTENTION_HEADS
                .iter()
                .map(|(d, tile, _)| Ok((*d, lazy(tile)?)))
                .collect::<Result<_>>()?,
            attention_matrices: ATTENTION_HEADS
                .iter()
                .map(|(d, _, matrices)| Ok((*d, Lazy::new_32(device, image(matrices)?))))
                .collect::<Result<_>>()?,
            kind: AttentionKind::Tiles { why: String::new() },
        };
        tower.kind = match matrices_unsupported(kernels) {
            Some(why) => AttentionKind::Tiles { why },
            None => match tower.check_matrices() {
                Ok(distance) => AttentionKind::Matrices { distance },
                Err(why) => AttentionKind::Tiles { why },
            },
        };
        Ok(tower)
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    /// Which kernel runs the attention here, and why (for the load log).
    pub fn attention_kind(&self) -> &AttentionKind {
        &self.kind
    }

    /// Runs the attention of both kernels on a small made-up problem and measures how far apart
    /// they are: the kernel on cooperative matrices is used only where it is the tiles' within
    /// [`MATRIX_ATTENTION_TOLERANCE`], whatever the driver's matrices do.
    fn check_matrices(&self) -> std::result::Result<f64, String> {
        let failed =
            |what: &str, e: Error| format!("the check of the matrices failed at {what}: {e}");
        let shape = HeadShape { n_head: CHECK_HEADS, head_dim: 72, n_patches: CHECK_PATCHES };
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
        let run = |tiles: bool| -> Result<Vec<f32>> {
            let stream = Stream::new(&self.device)?;
            let heads = DeviceBuffer::new(&self.device, heads_bytes)?;
            heads.write(0, &raw)?;
            let out = DeviceBuffer::new(&self.device, out_bytes)?;
            // SAFETY: both buffers have the sizes of `shape`, and the stream is waited for below.
            unsafe { self.launch_attention(&stream, heads.ptr(), out.ptr(), shape, 0.12, tiles)? };
            stream.synchronize()?;
            let mut bytes = vec![0u8; out_bytes as usize];
            out.read(0, &mut bytes)?;
            Ok(bytes.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect())
        };
        let tiles = run(true).map_err(|e| failed("the kernel on tiles", e))?;
        let matrices = run(false).map_err(|e| failed("the kernel on matrices", e))?;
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
        Ok(distance)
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
        ];
        for lazy in all {
            lazy.get()?;
        }
        let used = match self.kind {
            AttentionKind::Matrices { .. } => &self.attention_matrices,
            AttentionKind::Tiles { .. } => &self.attention,
        };
        for (_, lazy) in used {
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

    /// Attention of every patch over every patch, head by head:
    /// `out[p][h * d ..] = sum_j softmax_j(q_p . k_j * scale) v_j` from `heads` in the form of
    /// [`HeadShape::bytes`], written as rows of `shape.width()` f32 values. Products of f16
    /// operands with f32 sums, the softmax in f32, the probabilities rounded to f16 for the
    /// second product. The queries are launched in chunks, so that no command runs for long.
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
        let tiles = matches!(self.kind, AttentionKind::Tiles { .. });
        // SAFETY: the caller's guarantee.
        unsafe { self.launch_attention(stream, heads, out, shape, scale, tiles) }
    }

    /// [`TowerKernels::attention`] on the kernel on tiles in shared memory, whatever
    /// [`TowerKernels::attention_kind`] says: the reference the check at load holds the kernel on
    /// matrices to, which the tests hold to the host's attention as well.
    ///
    /// # Safety
    ///
    /// As [`TowerKernels::attention`].
    pub unsafe fn attention_on_tiles(
        &self,
        stream: &Stream,
        heads: DevicePtr,
        out: DevicePtr,
        shape: HeadShape,
        scale: f32,
    ) -> Result<()> {
        // SAFETY: the caller's guarantee.
        unsafe { self.launch_attention(stream, heads, out, shape, scale, true) }
    }

    /// [`TowerKernels::attention`] on the kernel on tiles or the one on matrices.
    ///
    /// # Safety
    ///
    /// As [`TowerKernels::attention`].
    unsafe fn launch_attention(
        &self,
        stream: &Stream,
        heads: DevicePtr,
        out: DevicePtr,
        shape: HeadShape,
        scale: f32,
        tiles: bool,
    ) -> Result<()> {
        let kernels = if tiles { &self.attention } else { &self.attention_matrices };
        let Some((_, kernel)) = kernels.iter().find(|(d, _)| *d == shape.head_dim) else {
            return Err(invalid(
                "tower attention",
                format!(
                    "heads of {} values have no kernel (it has one for {:?})",
                    shape.head_dim,
                    ATTENTION_HEADS.map(|(d, ..)| d)
                ),
            ));
        };
        if shape.n_patches == 0 || shape.n_head == 0 {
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
        let mut first = 0;
        while first < shape.n_patches {
            let queries = ATTENTION_CHUNK.min(shape.n_patches - first);
            let args = Args::new()
                .ptr(heads)
                .ptr(out)
                .u32(shape.n_patches)
                .u32(shape.n_head)
                .u32(first)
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

/// Why the attention cannot run on cooperative matrices on the device of `kernels`, if it
/// cannot: the prefill kernels must run on them (which the load's own check of the matrices
/// decided), with the shape of 16 x 16 x 16 of f16 into f32, subgroups of 32 and shared memory
/// for the tiles.
fn matrices_unsupported(kernels: &Kernels) -> Option<String> {
    let device = kernels.device();
    let physical = device.physical();
    if kernels.prefill_family().is_none_or(|f| f.kernels != PrefillKernels::Cooperative) {
        return Some(
            "the prefill kernels run on tiles here: no cooperative matrices to use".into(),
        );
    }
    if !physical.runs_32 {
        return Some("the matrices' kernel needs subgroups of 32".into());
    }
    if physical.max_shared_memory < MATRIX_ATTENTION_SHARED_BYTES {
        return Some(format!(
            "its workgroups have {} bytes of shared memory, the matrices' kernel needs \
             {MATRIX_ATTENTION_SHARED_BYTES}",
            physical.max_shared_memory
        ));
    }
    if !has_shape(device, (16, 16, 16), ComponentType::F16, ComponentType::F16, ComponentType::F32)
    {
        return Some("no cooperative matrices of f16 with f32 sums".into());
    }
    None
}
