//! The pixel work in front of Mistral 5 Nano's image tower and the order of
//! its rows: the size an image is resized to, the resize, the normalisation,
//! the patch rows, the 2D rotary positions, the merge of 2 x 2 patches into
//! one row, and where the `[IMG_BREAK]` and `[IMG_END]` markers go.
//!
//! Every operation follows llama.cpp's `mtmd` for this projector at
//! 50283ac, named in the comment at each item:
//!
//! - the size rule of `mtmd_image_preprocessor_longest_edge::get_target_size`
//!   (`tools/mtmd/mtmd-image.cpp:1083-1114`) and `calc_size_preserved_ratio`
//!   (`:192-233`), with the pixtral keys of `tools/mtmd/mtmd-model.cpp:496-529`
//!   (longest side `clip.vision.preproc_image_size`, patch, merge, and
//!   `image_resize_algo = bicubic_opencv`, which makes the pre-scale round half
//!   to even);
//! - the OpenCV bicubic resize `mtmd_image_f32::resize_bicubic_opencv`
//!   (`tools/mtmd/mtmd-image.cpp:37-93`);
//! - the normalisation `mtmd_image_f32::normalize` (`tools/mtmd/mtmd-impl.h:966-975`);
//! - the patches of `build_inp` (`tools/mtmd/mtmd-graph.cpp:342-352`), from a
//!   conv2d of stride `patch_size` whose output is transposed: the patches are
//!   in raster order (row by row, left to right), and a patch's values are in
//!   the kernel's order: channel, pixel row, pixel column;
//! - the 2D rotary positions (`tools/mtmd/mtmd-subcontext.cpp:2067-2079`):
//!   `pos_w` is the patch's column and `pos_h` its row, with no offset;
//! - the 2 x 2 merge of `pixtral.cpp:35-53`: the patches are reshaped to a grid
//!   and unfolded by `ggml_im2col` (`ggml/src/ggml-cpu/ops.cpp:6923-6956`),
//!   whose row is `c * 4 + dy * 2 + dx` (channel outer, the four patches of the
//!   cell row by row), and cells come row by row;
//! - the breaks of `pixtral.cpp:65-84`: one `[IMG_BREAK]` row after every
//!   output line but the last (`mtmd-model.cpp:5254-5265` counts the tokens
//!   the same way); `[IMG_END]` is the text marker `mtmd` writes once after
//!   the image (`mtmd.cpp:1239-1248`, `:2278-2279`), with no opening marker.

use std::sync::Mutex;

use crate::nemochonk::vision::Config;
use crate::qwen3vl::error::{Error, Result};

/// The name of the token whose embedding (`v.token_embd.img_break`) is the
/// row between two output lines (`tools/mtmd/mtmd-impl.h:182`).
pub const IMG_BREAK: &str = "[IMG_BREAK]";
/// The text marker `mtmd` writes after an image's rows (`tools/mtmd/mtmd.cpp:1242`).
pub const IMG_END: &str = "[IMG_END]";

/// The size, in pixels, that an image of `width` x `height` is resized to.
///
/// This is `mtmd_image_preprocessor_longest_edge::get_target_size`
/// (`tools/mtmd/mtmd-image.cpp:1083-1114`) with `image_round_half_even` set
/// (the real file's `bicubic_opencv`), at `--image-max-tokens 3025` (55 x 55
/// merged cells for the real file's longest side of 1540 pixels): when a side
/// is longer than [`Config::longest_edge`], both sides are multiplied by
/// `longest / longest side` and rounded to the nearest integer, ties to even,
/// at least one pixel; then `calc_size_preserved_ratio` (`:192-233`) raises
/// both to the next multiple of [`Config::align`]. By itself llama.cpp caps at
/// 2116 tokens (`tools/mtmd/mtmd-model.h:297-300`), where 1540 x 1540 becomes
/// 1288 x 1288; Ares keeps the maker's 3025 and gives 1540 x 1540.
pub fn target_size(config: &Config, width: usize, height: usize) -> Result<(usize, usize)> {
    target_size_with_limit(config, usize::MAX / config.align(), width, height)
}

/// [`target_size`], then cut to at most `max_cells` merged cells (`align` x `align` pixels each)
/// as llama.cpp's `calc_size_preserved_ratio` and `limit_long_edge` do with
/// `image_max_pixels = max_cells * align^2` (`tools/mtmd/mtmd-image.cpp:183-233`): when the
/// aligned size covers more, both sides are scaled by the square root of the excess and rounded
/// down to a whole number of cells (at least one), and the longer side is cut to the most cells
/// that fit the shorter one.
pub fn target_size_with_limit(
    config: &Config,
    max_cells: usize,
    width: usize,
    height: usize,
) -> Result<(usize, usize)> {
    let image = |problem: &str| Error::Image { width, height, problem: problem.to_owned() };
    if width == 0 || height == 0 {
        return Err(image("has no pixels"));
    }
    if i32::try_from(width).is_err() || i32::try_from(height).is_err() {
        return Err(image("is larger than the size rule can count"));
    }
    let (mut w, mut h) = (width, height);
    let longest = width.max(height);
    if longest > config.longest_edge {
        let ratio = longest as f64 / config.longest_edge as f64;
        let resize =
            |edge: usize| -> usize { (edge as f64 / ratio).round_ties_even().max(1.0) as usize };
        w = resize(width);
        h = resize(height);
    }
    let align = config.align();
    let up = |side: usize| side.div_ceil(align) * align;
    let (mut cw, mut ch) = (up(w), up(h));
    let max_pixels = max_cells.saturating_mul(align).saturating_mul(align);
    if max_cells > 0 && cw.saturating_mul(ch) > max_pixels {
        let beta = ((w as f64 * h as f64) / max_pixels as f64).sqrt();
        let floor = |side: usize| (side as f64 / beta) as usize / align * align;
        cw = floor(w).max(align);
        ch = floor(h).max(align);
        if cw.saturating_mul(ch) > max_pixels {
            let (long, short) = if cw > ch { (&mut cw, ch) } else { (&mut ch, cw) };
            *long = (max_pixels / short / align * align).max(align);
        }
    }
    Ok((cw, ch))
}

/// The filter of one direction of the OpenCV bicubic resize: for each output
/// pixel the four input indices and their f32 weights.
struct Filter {
    idx: [usize; 4],
    w: [f32; 4],
}

/// `mtmd_image_f32::resize_bicubic_opencv`'s filters
/// (`tools/mtmd/mtmd-image.cpp:52-71`): `pos = (i + 0.5) * in / out - 0.5` as
/// `f32`, the cubic with `a = -0.75`, indices clamped to the image.
fn filters(input: usize, output: usize) -> Vec<Filter> {
    let scale = input as f64 / output as f64;
    let a = -0.75f32;
    (0..output)
        .map(|i| {
            let pos = ((i as f64 + 0.5) * scale - 0.5) as f32;
            let base = pos.floor() as i32;
            let x = pos - base as f32;
            let y = 1.0f32 - x;
            let idx =
                std::array::from_fn(|j| (base + j as i32 - 1).clamp(0, input as i32 - 1) as usize);
            let w0 = a * x * y * y;
            let w1 = ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0;
            let w2 = ((a + 2.0) * y - (a + 3.0)) * y * y + 1.0;
            let w3 = 1.0 - w0 - w1 - w2;
            Filter { idx, w: [w0, w1, w2, w3] }
        })
        .collect()
}

/// The most threads a resize takes, and the values of the result that are worth one.
const MAX_RESIZE_THREADS: usize = 8;
const MIN_RESIZE_VALUES: usize = 1 << 18;

/// Resizes 8-bit RGB pixels to `out_width` x `out_height` as llama.cpp's
/// OpenCV bicubic does (`mtmd_image_f32::resize_bicubic_opencv`,
/// `tools/mtmd/mtmd-image.cpp:37-93`): four taps with `a = -0.75` and clamped
/// indices, in `f32`, no clipping of the overshoot, and the result divided by
/// 255. The same size is the bytes divided by 255.
///
/// # Panics
///
/// Panics when `rgb` is not `width * height` pixels or a size is zero.
pub fn resize(
    rgb: &[u8],
    width: usize,
    height: usize,
    out_width: usize,
    out_height: usize,
) -> Vec<f32> {
    assert!(width > 0 && height > 0 && out_width > 0 && out_height > 0, "a size is zero");
    assert_eq!(rgb.len(), width * height * 3, "rgb must be {width} x {height} pixels");
    if (out_width, out_height) == (width, height) {
        return rgb.iter().map(|v| f32::from(*v) / 255.0).collect();
    }
    let threads = std::thread::available_parallelism().map_or(1, usize::from);
    let values = out_width * out_height * 3;
    let threads = threads.min(MAX_RESIZE_THREADS).min(values.div_ceil(MIN_RESIZE_VALUES));
    resize_over(threads, rgb, (width, height), (out_width, out_height))
}

/// [`resize`] over at most `threads` threads, this one among them: a thread the system does not
/// give leaves its part to the others.
fn resize_over(
    threads: usize,
    rgb: &[u8],
    (width, height): (usize, usize),
    (out_width, out_height): (usize, usize),
) -> Vec<f32> {
    let cols = filters(width, out_width);
    let rows = filters(height, out_height);
    let line = |row: &Filter, out: &mut [f32]| {
        for (col, out) in cols.iter().zip(out.as_chunks_mut::<3>().0) {
            let mut rgb_out = [0.0f32; 3];
            for j in 0..4 {
                for i in 0..4 {
                    let at = (row.idx[j] * width + col.idx[i]) * 3;
                    let w = col.w[i] * row.w[j];
                    for c in 0..3 {
                        rgb_out[c] += f32::from(rgb[at + c]) * w;
                    }
                }
            }
            *out = rgb_out.map(|v| v / 255.0);
        }
    };
    // Every line is its own: they go over a few threads, since the tower's job waits for them.
    let mut out = vec![0.0f32; out_width * out_height * 3];
    let per_thread = out_height.div_ceil(threads);
    let parts = rows.chunks(per_thread).zip(out.chunks_mut(per_thread * out_width * 3));
    let parts = Mutex::new(parts.collect::<Vec<_>>());
    let next = || parts.lock().unwrap_or_else(|poisoned| poisoned.into_inner()).pop();
    let work = || {
        while let Some((rows, part)) = next() {
            for (row, out) in rows.iter().zip(part.chunks_exact_mut(out_width * 3)) {
                line(row, out);
            }
        }
    };
    std::thread::scope(|scope| {
        for _ in 1..threads {
            if std::thread::Builder::new().spawn_scoped(scope, work).is_err() {
                break;
            }
        }
        work();
    });
    drop(parts);
    out
}

/// `f32` pixels in `0..=1`, three a pixel, as the tower's input:
/// `(value - mean) / std` per channel in `f32`, as `mtmd_image_f32::normalize`
/// does (`tools/mtmd/mtmd-impl.h:966-975`).
pub fn normalize(config: &Config, pixels: &[f32]) -> Vec<f32> {
    let mut out = Vec::with_capacity(pixels.len());
    for pixel in pixels.as_chunks::<3>().0 {
        for ((value, mean), std) in pixel.iter().zip(&config.mean).zip(&config.std) {
            out.push((*value - mean) / std);
        }
    }
    out
}

/// One row of the projector's output.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Row {
    /// The merged row of output cell `cell`, row-major over the merged grid.
    Cell(usize),
    /// The `[IMG_BREAK]` row after a line of cells.
    Break,
}

/// The order of the patches of a grid of `pw` x `ph` patches in the tower and
/// of its merged rows:
///
/// - the tower's patches are raster order: row by row, left to right
///   (`build_inp`, `tools/mtmd/mtmd-graph.cpp:342-352`);
/// - each patch's 2D rotary position is `(pos_w, pos_h)` = (column, row)
///   (`tools/mtmd/mtmd-subcontext.cpp:2067-2079`);
/// - every 2 x 2 cell of patches is one merged row, cell by cell row-major,
///   with the four patches of a cell row by row (`s = dy * 2 + dx`) and their
///   channels interleaved `c * 4 + s` (`pixtral.cpp:35-53` and `ggml_im2col`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Order {
    /// Patches per line of the grid.
    pub pw: usize,
    /// Lines of the grid.
    pub ph: usize,
    /// Where the tower's row `i` lies: (column, row) in patches; also its
    /// `(pos_w, pos_h)`.
    pub places: Vec<(u32, u32)>,
    /// For every output cell `o` (row-major) and patch `s` of its 2 x 2 (row by
    /// row), the tower's row that goes there: `gather[4 o + s]`.
    pub gather: Vec<u32>,
}

impl Order {
    /// The order of a grid of `pw` x `ph` patches, both even, in raster order.
    pub fn new(pw: usize, ph: usize) -> Self {
        assert!(
            pw > 0 && ph > 0 && pw.is_multiple_of(2) && ph.is_multiple_of(2),
            "a 2 x 2 merge needs a grid of at least 2 x 2 patches, both sides even"
        );
        let mut places = Vec::with_capacity(pw * ph);
        for y in 0..ph {
            for x in 0..pw {
                places.push((x as u32, y as u32));
            }
        }
        let mut gather = Vec::with_capacity(pw * ph);
        for oy in 0..ph / 2 {
            for ox in 0..pw / 2 {
                for dy in 0..2 {
                    for dx in 0..2 {
                        gather.push(((2 * oy + dy) * pw + 2 * ox + dx) as u32);
                    }
                }
            }
        }
        Self { pw, ph, places, gather }
    }

    /// The tower's rows.
    pub fn n_patches(&self) -> usize {
        self.places.len()
    }

    /// Cells per output line.
    pub fn cols(&self) -> usize {
        self.pw / 2
    }

    /// Output lines.
    pub fn lines(&self) -> usize {
        self.ph / 2
    }

    /// The merged cells, one per 2 x 2 patches.
    pub fn cells(&self) -> usize {
        self.gather.len() / 4
    }

    /// The rows `llama.cpp`'s graph emits: every line of cells followed by one
    /// `[IMG_BREAK]` row, except after the last line (`pixtral.cpp:65-84`,
    /// `mtmd-model.cpp:5254-5265`).
    pub fn rows(&self) -> Vec<Row> {
        let (nx, ny) = (self.cols(), self.lines());
        let mut rows = Vec::with_capacity(self.cells() + ny.saturating_sub(1));
        for line in 0..ny {
            for x in 0..nx {
                rows.push(Row::Cell(line * nx + x));
            }
            if line + 1 < ny {
                rows.push(Row::Break);
            }
        }
        rows
    }

    /// The number of rows [`Order::rows`] gives.
    pub fn n_tokens(&self) -> usize {
        self.cells() + self.lines().saturating_sub(1)
    }
}

/// The tower's input: normalised pixels (three `f32` a pixel, row after row,
/// both sides multiples of [`Config::align`]) cut into patches, one row of
/// [`Config::patch_len`] values per patch in raster order ([`Order`]), each
/// row channel by channel and in a channel the patch's pixel rows
/// (`build_inp`, `tools/mtmd/mtmd-graph.cpp:342-352`). With them the order.
pub fn patch_rows(
    config: &Config,
    pixels: &[f32],
    width: usize,
    height: usize,
) -> Result<(Vec<f32>, Order)> {
    let align = config.align();
    let image = |problem: String| Error::Image { width, height, problem };
    if width == 0 || height == 0 || !width.is_multiple_of(align) || !height.is_multiple_of(align) {
        return Err(image(format!("is not made of squares of {align} pixels")));
    }
    if pixels.len() != width * height * 3 {
        return Err(image("does not have three values for every pixel".to_owned()));
    }
    let patch = config.patch;
    let order = Order::new(width / patch, height / patch);
    let mut rows = Vec::with_capacity(order.n_patches() * config.patch_len());
    for &(px, py) in &order.places {
        let (px, py) = (px as usize, py as usize);
        for channel in 0..3 {
            for ky in 0..patch {
                let start = ((py * patch + ky) * width + px * patch) * 3 + channel;
                rows.extend((0..patch).map(|kx| pixels[start + kx * 3]));
            }
        }
    }
    Ok((rows, order))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The parts of a resize are whoever's comes for them, so one thread alone, which is what is
    /// left when the system gives no other, makes the picture eight make.
    #[test]
    fn a_resize_is_the_same_over_any_number_of_threads() {
        let (from, to) = ((61usize, 40usize), (84usize, 56usize));
        let rgb: Vec<u8> = (0..from.0 * from.1 * 3).map(|i| (i * 7919 % 256) as u8).collect();
        let alone = resize_over(1, &rgb, from, to);
        assert_eq!(alone, resize(&rgb, from.0, from.1, to.0, to.1));
        for threads in [2, 5, 8, 100] {
            assert_eq!(alone, resize_over(threads, &rgb, from, to), "{threads} threads");
        }
    }
}
