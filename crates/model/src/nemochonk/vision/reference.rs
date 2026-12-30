//! The CPU reference of Mistral 5 Nano's pixtral pass: pixels in, the rows the
//! language model reads out.
//!
//! Its arithmetic is that of Muse Glimmer's and Qwen's references: values are
//! `f32`, every sum is accumulated in `f64` and rounded once, the order of
//! every sum is fixed by the length of the data alone, so the rows do not
//! depend on the number of threads. The angles of the rotation are computed in
//! `f32` as llama.cpp builds them (a chain of `f32` multiplications). The
//! activation of the blocks is the SiLU gate multiplied by up, and the
//! adapter's GELU is the tanh GELU (`qwen3vl::reference::gelu`), as llama.cpp's
//! `FFN_GELU` is (`tools/mtmd/models/pixtral.cpp:55-63`,
//! `tools/mtmd/mtmd-graph.cpp:456-497`).
//!
//! The pass follows llama.cpp's graph for `pixtral` (`tools/mtmd/models/pixtral.cpp`
//! and `build_vit` in `tools/mtmd/mtmd-graph.cpp`, at 50283ac): patches through
//! one kernel, optional `v.pre_ln` RMS norm, the blocks (RMS norm, query, key,
//! value, 2D rotation of adjacent pairs, full attention, output matrix,
//! residual, RMS norm, SiLU-gated MLP, residual), optional `v.post_ln` RMS norm,
//! the required `mm.input_norm` RMS norm, the 2 x 2 merge of patches into rows of
//! `4 * n_embd`, `mm.patch_merger` to `n_embd`, the adapter `mm.1` with the
//! tanh GELU and `mm.2` to `n_out`, and finally the rows the graph emits:
//! every line of merged cells with one `[IMG_BREAK]` row after it, except
//! after the last line (`pixtral.cpp:65-84`). `[IMG_END]` is the text marker
//! `mtmd` writes after the image (`tools/mtmd/mtmd.cpp:1239-1248`, `:2278-2279`),
//! not a row of the pass.
//!
//! [`Arithmetic::ForkCpu`] adds the roundings of llama.cpp's CPU path
//! (50283ac0): the patch rows and patch kernel to f16, the input of every
//! BF16 matrix to bf16, the rotated queries, keys and values to f16 before
//! attention, and the adapter's GELU through f16 (`gelu_fork`), as
//! `ares-side/reference-emulation.patch` of the review does. It is not what a
//! device should match.

use ares_core::GgmlType;
use ares_quant::{bf16_to_f32, f32_to_bf16};

use crate::files::Matrix;
use crate::nemochonk::vision::Config;
use crate::nemochonk::vision::image::{Order, Row, normalize, patch_rows, resize, target_size};
use crate::nemochonk::vision::weights::Weights;
use crate::qwen3vl::error::{Error, Result};
use crate::qwen3vl::reference::{add, gelu, gelu_fork, half_rows, matmul, to_half};
use crate::reference::{rms_norm, silu};
use crate::vision::reference::{AttentionShape, attention, merge, rotate};

/// Which roundings the reference applies.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Arithmetic {
    /// The pass as defined: no value is rounded below `f32`.
    Exact,
    /// With the roundings of llama.cpp's CPU path (50283ac0): the patch rows
    /// and patch kernel to f16, the input of every BF16 matrix to bf16, queries,
    /// keys and values to f16 before attention, and the adapter's GELU through
    /// f16 (`gelu_fork`). Matrices of other types read their rows as they are;
    /// the attention is in `f32` as there.
    ForkCpu,
    /// With the roundings of the device's products, as `crate::qwen3vl::Arithmetic::HalfOperands`
    /// describes them: rows into a product scaled and rounded to f16, every weight rounded to
    /// f16, the rotated queries and keys, the values and the probabilities rounded to f16. The
    /// device tests take their tolerance from its distance to the exact rows.
    HalfOperands,
}

/// A point of the pass whose values [`Reference::encode_traced`] hands out.
/// The values are rows of the tower's width in the tower's order unless said
/// otherwise. Stages of norms that the file does not hold are tapped with the
/// rows unchanged.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stage {
    /// The patches through the patch kernel.
    Patches,
    /// After the norm before the first block (or the same rows where the file
    /// has no `v.pre_ln.weight`).
    PreNorm,
    /// The first RMS norm of block `.0`.
    Ln1(usize),
    /// The rotated queries.
    QueryRotated(usize),
    /// The rotated keys.
    KeyRotated(usize),
    /// The values.
    Value(usize),
    /// The attention's weighted values, before the output matrix.
    Attention(usize),
    /// The attention's output matrix product.
    AttentionOut(usize),
    /// The residual after the attention.
    Residual(usize),
    /// The second RMS norm.
    Ln2(usize),
    /// The MLP's hidden layer after `silu(gate) * up`: rows of `n_ff`.
    Hidden(usize),
    /// The MLP's output, before the residual: rows of `n_embd`.
    Mlp(usize),
    /// The residual after the block.
    Block(usize),
    /// After the norm after the last block (or the same rows where the file
    /// has no `v.post_ln.weight`).
    PostNorm,
    /// After the required `mm.input_norm` norm before the merge.
    InputNorm,
    /// The merged rows going into the patch merger: rows of `4 * n_embd`, in
    /// the cells' order.
    Merged,
    /// After `mm.patch_merger`: rows of `n_embd`, one per merged cell.
    Merger,
    /// The adapter's hidden layer after `mm.1` and the tanh GELU: rows of
    /// `n_adapter`.
    AdapterHidden,
    /// The adapter's output before the break rows: rows of `n_out`, one per
    /// merged cell.
    AdapterOut,
    /// The rows the projector emits: `AdapterOut`'s cells with a `[IMG_BREAK]`
    /// row after every line but the last.
    Output,
}

/// The rows of one image: `nx` merged cells per line and `ny` lines. `data`
/// holds the rows the projector emits, one `[IMG_BREAK]` row after every line
/// but the last: `nx * ny + ny - 1` rows of `width` values, row-major.
#[derive(Clone, Debug, PartialEq)]
pub struct Rows {
    /// Merged cells per line.
    pub nx: usize,
    /// Lines of merged cells.
    pub ny: usize,
    /// Values per row: the language model's embedding width.
    pub width: usize,
    /// The rows, including the break rows.
    pub data: Vec<f32>,
}

impl Rows {
    /// The number of rows in [`Rows::data`], break rows included.
    pub fn n_rows(&self) -> usize {
        self.data.len() / self.width
    }
}

/// The reference of one projector.
#[derive(Clone, Copy, Debug)]
pub struct Reference<'a> {
    config: &'a Config,
    weights: &'a Weights<'a>,
    threads: usize,
    arithmetic: Arithmetic,
}

impl<'a> Reference<'a> {
    /// A reference in [`Arithmetic::Exact`] on all cores.
    pub fn new(config: &'a Config, weights: &'a Weights<'a>) -> Self {
        let threads = std::thread::available_parallelism().map_or(1, usize::from);
        Self { config, weights, threads, arithmetic: Arithmetic::Exact }
    }

    /// The same on up to `threads` threads. The rows do not depend on it.
    pub fn with_threads(self, threads: usize) -> Self {
        Self { threads: threads.max(1), ..self }
    }

    /// The same with other roundings.
    pub fn with_arithmetic(self, arithmetic: Arithmetic) -> Self {
        Self { arithmetic, ..self }
    }

    /// The rows of an image given as 8-bit RGB pixels of any size: the size
    /// rule, the OpenCV bicubic resize, the normalisation and the pass.
    pub fn encode_rgb(&self, rgb: &[u8], width: usize, height: usize) -> Result<Rows> {
        if rgb.len() != width.saturating_mul(height).saturating_mul(3) {
            return Err(Error::Image {
                width,
                height,
                problem: "does not have three bytes for every pixel".to_owned(),
            });
        }
        let (w, h) = target_size(self.config, width, height)?;
        let resized = resize(rgb, width, height, w, h);
        self.encode(&normalize(self.config, &resized), w, h)
    }

    /// The rows of normalised pixels (three `f32` a pixel, row after row)
    /// whose sides are multiples of [`Config::align`].
    pub fn encode(&self, pixels: &[f32], width: usize, height: usize) -> Result<Rows> {
        self.encode_traced(pixels, width, height, &mut |_, _| {})
    }

    /// [`Reference::encode`], handing every [`Stage`] to `tap` as it is reached.
    pub fn encode_traced(
        &self,
        pixels: &[f32],
        width: usize,
        height: usize,
        tap: &mut dyn FnMut(Stage, &[f32]),
    ) -> Result<Rows> {
        let (c, w) = (self.config, self.weights);
        let (rows, order) = patch_rows(c, pixels, width, height)?;
        let (n, e) = (order.n_patches(), c.n_embd);

        let mut x = self.patches(rows, n);
        tap(Stage::Patches, &x);
        if let Some(weight) = &w.pre_ln {
            x = rms_norm_rows(&x, weight, c.eps);
        }
        tap(Stage::PreNorm, &x);

        let rotation = self.rotation(&order);
        for (l, block) in w.blocks.iter().enumerate() {
            let normed = rms_norm_rows(&x, &block.ln1, c.eps);
            tap(Stage::Ln1(l), &normed);
            let mut query = self.product(&block.q, &normed, n);
            let mut key = self.product(&block.k, &normed, n);
            let mut value = self.product(&block.v, &normed, n);
            rotate(&mut query, e, c.head_dim(), &rotation);
            rotate(&mut key, e, c.head_dim(), &rotation);
            tap(Stage::QueryRotated(l), &query);
            tap(Stage::KeyRotated(l), &key);
            tap(Stage::Value(l), &value);
            if self.arithmetic != Arithmetic::Exact {
                for t in [&mut query, &mut key, &mut value] {
                    t.iter_mut().for_each(|v| *v = to_half(*v));
                }
            }
            let attended = attention(
                &query,
                &key,
                &value,
                AttentionShape { n_embd: e, head_dim: c.head_dim(), n_head: c.n_head },
                self.threads,
                std::slice::from_ref(&(0..n)),
                self.arithmetic == Arithmetic::HalfOperands,
            );
            tap(Stage::Attention(l), &attended);
            let out = self.product(&block.out, &attended, n);
            tap(Stage::AttentionOut(l), &out);
            add(&mut x, &out);
            tap(Stage::Residual(l), &x);

            let normed = rms_norm_rows(&x, &block.ln2, c.eps);
            tap(Stage::Ln2(l), &normed);
            let gate = self.product(&block.gate, &normed, n);
            let up = self.product(&block.up, &normed, n);
            let hidden: Vec<f32> =
                gate.iter().zip(&up).map(|(g, u)| (silu(f64::from(*g)) as f32) * *u).collect();
            tap(Stage::Hidden(l), &hidden);
            let mlp = self.product(&block.down, &hidden, n);
            tap(Stage::Mlp(l), &mlp);
            add(&mut x, &mlp);
            tap(Stage::Block(l), &x);
        }

        if let Some(weight) = &w.post_ln {
            x = rms_norm_rows(&x, weight, c.eps);
        }
        tap(Stage::PostNorm, &x);
        x = rms_norm_rows(&x, &w.input_norm, c.eps);
        tap(Stage::InputNorm, &x);

        let merged = merge(&x, e, &order.gather);
        tap(Stage::Merged, &merged);
        let cells = order.cells();
        let merged = self.product(&w.patch_merger, &merged, cells);
        tap(Stage::Merger, &merged);
        let mut hidden = self.product(&w.mm[0], &merged, cells);
        self.gelu(&mut hidden);
        tap(Stage::AdapterHidden, &hidden);
        let out = self.product(&w.mm[1], &hidden, cells);
        tap(Stage::AdapterOut, &out);

        let layout = order.rows();
        let mut data = Vec::with_capacity(layout.len() * c.n_out);
        for row in layout {
            match row {
                Row::Cell(cell) => {
                    data.extend_from_slice(&out[cell * c.n_out..(cell + 1) * c.n_out]);
                }
                Row::Break => data.extend_from_slice(&w.img_break),
            }
        }
        tap(Stage::Output, &data);
        Ok(Rows { nx: order.cols(), ny: order.lines(), width: c.n_out, data })
    }

    /// The patch rows through the single patch kernel. No bias.
    fn patches(&self, mut rows: Vec<f32>, n_patches: usize) -> Vec<f32> {
        let c = self.config;
        if self.arithmetic == Arithmetic::HalfOperands {
            half_rows(&mut rows, c.patch_len());
            let matrix: Vec<f32> = self.weights.patch.iter().map(|v| to_half(*v)).collect();
            return matmul(self.threads, &matrix, c.n_embd, c.patch_len(), &rows, n_patches);
        }
        if self.arithmetic == Arithmetic::ForkCpu {
            let half =
                |values: &[f32]| -> Vec<f32> { values.iter().map(|v| to_half(*v)).collect() };
            return matmul(
                self.threads,
                &half(&self.weights.patch),
                c.n_embd,
                c.patch_len(),
                &half(&rows),
                n_patches,
            );
        }
        matmul(self.threads, &self.weights.patch, c.n_embd, c.patch_len(), &rows, n_patches)
    }

    /// Cosine and sine of every rotated pair of every patch, per llama.cpp's
    /// `build_rope_2d` with `interleave_freq = true` (`tools/mtmd/mtmd-graph.cpp:631-678`):
    /// a head of `d` values has `d / 2` pairs of neighbours `(2 i, 2 i + 1)`;
    /// the first `d / 4` pairs turn by the patch's row (`pos_h`), then the last
    /// `d / 4` by its column (`pos_w`). The first half uses
    /// `base^(-2 / (d / 2))` between pairs; the second starts with the extra
    /// factor `base^(-2 / d)` (the odd frequencies). The angle is built by
    /// multiplying on in `f32` as ggml does.
    fn rotation(&self, order: &Order) -> Vec<(f32, f32)> {
        let d = self.config.head_dim();
        let pairs = d / 2;
        let per_half = pairs / 2;
        let step = self.config.rope_base.powf(-2.0 / (d / 2) as f32);
        let odd = self.config.rope_base.powf(-2.0 / d as f32);
        let mut table = Vec::with_capacity(order.n_patches() * pairs);
        for &(x, y) in &order.places {
            let mut theta = y as f32;
            for _ in 0..per_half {
                table.push((theta.cos(), theta.sin()));
                theta *= step;
            }
            let mut theta = x as f32;
            for _ in 0..per_half {
                let angle = odd * theta;
                table.push((angle.cos(), angle.sin()));
                theta *= step;
            }
        }
        table
    }

    /// `x` through a matrix: `n` rows.
    fn product(&self, m: &Matrix<'_>, x: &[f32], n: usize) -> Vec<f32> {
        let mut weights = m.decode();
        let rounded: Vec<f32>;
        let x = match (self.arithmetic, m.ty()) {
            (Arithmetic::HalfOperands, _) => {
                weights.iter_mut().for_each(|v| *v = to_half(*v));
                let mut rows = x.to_vec();
                half_rows(&mut rows, m.cols());
                rounded = rows;
                &rounded
            }
            (Arithmetic::ForkCpu, GgmlType::BF16) => {
                rounded = x.iter().map(|v| bf16_to_f32(f32_to_bf16(*v))).collect();
                &rounded
            }
            _ => x,
        };
        matmul(self.threads, &weights, m.rows(), m.cols(), x, n)
    }

    /// The tanh GELU of every value, in place; llama.cpp's f16 table in [`Arithmetic::ForkCpu`].
    fn gelu(&self, x: &mut [f32]) {
        let fork = self.arithmetic == Arithmetic::ForkCpu;
        let per = x.len().div_ceil(self.threads).max(1);
        std::thread::scope(|scope| {
            for part in x.chunks_mut(per) {
                scope.spawn(move || {
                    part.iter_mut().for_each(|v| *v = if fork { gelu_fork(*v) } else { gelu(*v) });
                });
            }
        });
    }
}

/// `x * rms_scale(x) * weight` for every row of `x` (`n_embd` values).
fn rms_norm_rows(x: &[f32], weight: &[f32], eps: f32) -> Vec<f32> {
    let n = weight.len();
    let mut out = vec![0.0f32; x.len()];
    for (row, dst) in x.chunks_exact(n).zip(out.chunks_exact_mut(n)) {
        rms_norm(row, weight, eps, dst);
    }
    out
}
