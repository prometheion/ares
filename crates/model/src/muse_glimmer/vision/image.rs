//! The pixel work in front of Muse Glimmer's tower and the order of its patches: the size an
//! image is resized to, the resize, the normalisation, and the patch rows the tower reads, with
//! where each lies in the image, which windows the sparse layers attend in, and how the rows
//! go back into the merged rows of the adapter. Pixels are 8-bit RGB, row after row.
//!
//! The preprocessing follows llama.cpp's `mtmd` for this projector
//! (`mtmd_image_preprocessor_muse_glimmer`): the size rule of transformers'
//! `get_aspect_ratio_preserving_size` in `f64` as written there, a stretch to that size with
//! Pillow's Lanczos filter (`crate::qwen3vl::resize`), and `(value / 255 - mean) / std`.
//!
//! The tower's rows are in llama.cpp's window order (`muse_glimmer_sp_perm`): the windows of
//! [`Config::window`] x [`Config::window`] patches row by row over the grid, those at the right
//! and bottom edges cut to the grid, and inside a window its patches row by row. Every window is
//! then a range of rows, which the attention of a sparse layer reads as one image.

use std::ops::Range;

use crate::muse_glimmer::vision::config::Config;
use crate::qwen3vl::error::{Error, Result};

/// The size, in pixels, that an image of `width` x `height` is stretched to so that it becomes
/// at most `max_rows` rows: transformers' `get_aspect_ratio_preserving_size` as llama.cpp
/// writes it (`muse_glimmer_grid_size`). In cells of [`Config::align`] pixels, the image's
/// sides (scaled down by the square root of the excess when they cover more than `max_rows`
/// cells) are rounded down and up, and of the four sizes that fit, the one whose ratio of
/// height to width is closest to the image's is taken, the larger one on a tie. When none fits
/// (a side is under one cell), both sides are rounded to the nearest cell, at least one, and the
/// longer side is cut to the limit: llama.cpp keeps the rounded size, which for a thin strip is
/// more rows than the limit, and the tower's scratch holds `max_rows` rows. An image becomes one
/// row per cell, never more than `max_rows`.
pub fn target_size(
    config: &Config,
    max_rows: usize,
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
    let cell = config.align() as f64;
    let max = max_rows as f64;
    let mut nph = height as f64 / cell;
    let mut npw = width as f64 / cell;
    let ratio = if nph > 0.0 { npw / nph } else { 1.0 };
    if nph * npw > max {
        nph = (max / ratio).sqrt();
        npw = nph * ratio;
    }
    let target = height as f64 / width as f64;
    let mut best: Option<(usize, usize, f64)> = None;
    for h in [nph.floor(), nph.ceil()] {
        for w in [npw.floor(), npw.ceil()] {
            let (h, w) = (h as i32 as usize, w as i32 as usize);
            if h < 1 || w < 1 || h * w > max_rows {
                continue;
            }
            let d = (h as f64 / w as f64 - target).abs();
            let better = match best {
                None => true,
                Some((bh, bw, bd)) => d < bd || (d == bd && h * w > bh * bw),
            };
            if better {
                best = Some((h, w, d));
            }
        }
    }
    let (h, w) = match best {
        Some((h, w, _)) => (h, w),
        None => {
            let h = (nph.round() as i64).max(1) as usize;
            let w = (npw.round() as i64).max(1) as usize;
            match h >= w {
                true => ((max_rows / w).clamp(1, h), w),
                false => (h, (max_rows / h).clamp(1, w)),
            }
        }
    };
    if h * w > max_rows {
        return Err(image(&format!(
            "becomes {w} x {h} cells, more than the {max_rows} rows an image may take"
        )));
    }
    Ok((w * config.align(), h * config.align()))
}

/// 8-bit RGB pixels as the tower's input: `(value / 255 - mean) / std` per channel, in `f32`
/// and in this order of operations.
pub fn normalize(config: &Config, rgb: &[u8]) -> Vec<f32> {
    let mut out = Vec::with_capacity(rgb.len());
    for pixel in rgb.as_chunks::<3>().0 {
        for ((value, mean), std) in pixel.iter().zip(&config.mean).zip(&config.std) {
            out.push((f32::from(*value) / 255.0 - mean) / std);
        }
    }
    out
}

/// The order of the patches of a grid of `pw` x `ph` patches in the tower.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Order {
    /// Patches per line of the grid.
    pub pw: usize,
    /// Lines of the grid.
    pub ph: usize,
    /// Where the tower's row `i` lies: (column, row) in patches.
    pub places: Vec<(u32, u32)>,
    /// The rows of every window, first to last.
    pub windows: Vec<Range<usize>>,
    /// For every output row `o` (the merged cells row by row) and patch `s` of its 2 x 2
    /// (row by row), the tower's row that goes there: `gather[4 o + s]`.
    pub gather: Vec<u32>,
}

impl Order {
    /// The order of a grid of `pw` x `ph` patches, both even, in windows of `window` patches a
    /// side.
    pub fn new(pw: usize, ph: usize, window: usize) -> Self {
        let mut places = Vec::with_capacity(pw * ph);
        let mut windows = Vec::new();
        let mut row_of = vec![0u32; pw * ph];
        for wy in (0..ph).step_by(window) {
            for wx in (0..pw).step_by(window) {
                let start = places.len();
                for y in wy..(wy + window).min(ph) {
                    for x in wx..(wx + window).min(pw) {
                        row_of[y * pw + x] = places.len() as u32;
                        places.push((x as u32, y as u32));
                    }
                }
                windows.push(start..places.len());
            }
        }
        let mut gather = Vec::with_capacity(pw * ph);
        for oy in 0..ph / 2 {
            for ox in 0..pw / 2 {
                for ry in 0..2 {
                    for rx in 0..2 {
                        gather.push(row_of[(2 * oy + ry) * pw + 2 * ox + rx]);
                    }
                }
            }
        }
        Self { pw, ph, places, windows, gather }
    }

    /// The tower's rows.
    pub fn n_patches(&self) -> usize {
        self.places.len()
    }

    /// The output rows: one per 2 x 2 patches.
    pub fn n_rows(&self) -> usize {
        self.gather.len() / 4
    }
}

/// The tower's input: normalised pixels (three `f32` a pixel, row after row, both sides
/// multiples of [`Config::align`]) cut into patches, one row of [`Config::patch_len`] values per
/// patch in the tower's [`Order`], each row channel by channel and in a channel the patch's
/// pixel rows. With it the order.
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
    let order = Order::new(width / patch, height / patch, config.window());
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

/// The cells of a table's side of `side` cells around cell `i` of a side of `out` cells, and
/// the weight of the second: ggml's bilinear resize without aligned corners (centres at half
/// cells) in `f32` as its CPU path computes it: `x = (i + 0.5) / (out / side) - 0.5`, the lower
/// cell its floor, both cut to the table, the weight `x - lower` cut to `[0, 1]`.
pub fn half_around(i: usize, out: usize, side: usize) -> (usize, usize, f32) {
    let sf = out as f32 / side as f32;
    let x = (i as f32 + 0.5) / sf - 0.5;
    let f = x.floor() as i64;
    let last = side as i64 - 1;
    let (lo, hi) = (f.clamp(0, last), (f + 1).clamp(0, last));
    (lo as usize, hi as usize, (x - lo as f32).clamp(0.0, 1.0))
}

/// The learned position of the patch at (`x`, `y`) of a `pw` x `ph` grid: the `side` x `side`
/// table of rows of `n` values (row `y * side + x`) resized bilinearly to the grid
/// ([`half_around`]), in ggml's order of operations.
pub fn position_at(
    table: &[f32],
    n: usize,
    side: usize,
    (x, y): (usize, usize),
    pw: usize,
    ph: usize,
) -> Vec<f32> {
    let (y0, y1, dy) = half_around(y, ph, side);
    let (x0, x1, dx) = half_around(x, pw, side);
    let at = |y: usize, x: usize| &table[(y * side + x) * n..(y * side + x + 1) * n];
    let (a, b, c, d) = (at(y0, x0), at(y0, x1), at(y1, x0), at(y1, x1));
    let (ex, ey) = (1.0 - dx, 1.0 - dy);
    (0..n).map(|i| a[i] * ex * ey + b[i] * dx * ey + c[i] * ex * dy + d[i] * dx * dy).collect()
}
