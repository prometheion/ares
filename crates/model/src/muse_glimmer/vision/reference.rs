//! The CPU reference of Muse Glimmer's pass: pixels in, the rows the language model reads out.
//!
//! Its arithmetic is that of Qwen's reference (`crate::qwen3vl::reference`, whose sums it
//! shares): values are `f32`, every sum is accumulated in `f64` and rounded once, the order of
//! every sum is fixed by the length of the data alone, so the rows do not depend on the number
//! of threads. The position table's resize and the angles of the rotation are computed in
//! `f32` as llama.cpp computes them. The exact GELU is computed in `f64` (`ares_testing::erf`).
//!
//! The pass follows llama.cpp's graph for `muse-glimmer-1.5` (`models/muse-glimmer.cpp` and
//! `build_vit`); the rows are in the tower's window order ([`Order`]) from the patches to the
//! last norm, and the adapter reads them through [`Order::gather`] as the file's `mm.0` reads
//! them, the four patches of a merged cell interleaved channel by channel (`c * 4 + s`).
//!
//! [`Arithmetic::ForkCpu`] adds the roundings of llama.cpp's CPU path, so that its numbers can
//! be compared closely; it is not what a device should match.

use ares_core::GgmlType;
use ares_quant::{bf16_to_f32, f16_to_f32, f32_to_bf16, f32_to_f16};

use crate::muse_glimmer::vision::config::{Config, ROPE_BASE};
use crate::muse_glimmer::vision::image::{Order, normalize, patch_rows, position_at, target_size};
use crate::muse_glimmer::vision::weights::{Linear, Matrix, Weights};
use crate::qwen3vl::Resample;
use crate::qwen3vl::error::{Error, Result};
use crate::qwen3vl::reference::{
    add, add_bias, attend, fast, half_rows, layer_norm, matmul, parallel, to_half,
};

pub use crate::qwen3vl::reference::Rows;

/// Which roundings the reference applies.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Arithmetic {
    /// The pass as defined: no value is rounded below `f32`.
    Exact,
    /// With the roundings of llama.cpp's CPU path (50283ac0, `-fa off`), which rounds the
    /// input of a matrix product to the type the matrix's dot product reads: the pixels and
    /// both patch kernels to f16 (its `im2col` of an F32 kernel is f16), the rows into a
    /// BF16 matrix to bf16, and the rows into a matrix of 32-value blocks (Q4_0, Q4_1, Q5_0,
    /// Q5_1, Q8_0) to 8 bits a value in blocks of 32 with an f16 scale (`quantize_row_q8_0`
    /// and `_q8_1` on x86-64: the scale `amax / 127`, the values `x * 127 / amax` rounded half
    /// to even). Matrices of other types read their rows as they are; the attention is in
    /// `f32` as there.
    ForkCpu,
    /// With the roundings of the device's products, as `crate::qwen3vl::Arithmetic::HalfOperands`
    /// describes them: rows into a product scaled and rounded to f16, every weight rounded to
    /// f16, the rotated queries and keys, the values and the probabilities rounded to f16.
    HalfOperands,
}

/// A point of the pass whose values [`Reference::encode_traced`] hands out: rows of the
/// tower's width in the tower's order unless said otherwise.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stage {
    /// The patches through the two kernels.
    Patches,
    /// With the learned positions added.
    Positions,
    /// After the first norm: the residual of the first block.
    PreNorm,
    /// The first norm of block `.0`.
    Ln1(usize),
    /// The rotated queries.
    QueryRotated(usize),
    /// The rotated keys.
    KeyRotated(usize),
    /// The values.
    Value(usize),
    /// The attention's weighted values, before the output matrix.
    Attention(usize),
    /// The attention's output, bias included.
    AttentionOut(usize),
    /// The residual after the attention.
    Residual(usize),
    /// The second norm.
    Ln2(usize),
    /// The MLP's hidden layer after the GELU: rows of `n_ff`.
    Gelu(usize),
    /// The residual after the block.
    Block(usize),
    /// After the last norm.
    PostNorm,
    /// The merged rows going into the adapter: rows of `4 * n_embd`, the output's order.
    Merged,
    /// The adapter's first hidden layer after its GELU: rows of `n_adapter`.
    Adapter0,
    /// The second.
    Adapter1,
    /// The output rows.
    Output,
}

impl Stage {
    /// The name llama.cpp gives the same tensor in its graph, where it has one.
    pub fn fork_name(self) -> Option<String> {
        let block = |name: &str, layer: usize| Some(format!("{name}-{layer}"));
        match self {
            Stage::Positions => Some("after_posemb".to_owned()),
            Stage::PreNorm => Some("pre_ln".to_owned()),
            Stage::Ln1(l) => block("layer_inp_normed", l),
            Stage::QueryRotated(l) => block("Qcur_pos", l),
            Stage::KeyRotated(l) => block("Kcur_pos", l),
            Stage::Value(l) => block("Vcur", l),
            Stage::AttentionOut(l) => block("attn_out", l),
            Stage::Residual(l) => block("ffn_inp", l),
            Stage::Ln2(l) => block("ffn_inp_normed", l),
            Stage::Block(l) => block("layer_out", l),
            Stage::Merged => Some("encoder_out".to_owned()),
            Stage::Output => Some("projected".to_owned()),
            _ => None,
        }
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

    /// The rows of an image given as 8-bit RGB pixels of any size: the size rule for at most
    /// `max_rows` rows, the Lanczos stretch, the normalisation and the pass.
    pub fn encode_rgb(
        &self,
        rgb: &[u8],
        width: usize,
        height: usize,
        max_rows: usize,
    ) -> Result<Rows> {
        if rgb.len() != width.saturating_mul(height).saturating_mul(3) {
            return Err(Error::Image {
                width,
                height,
                problem: "does not have three bytes for every pixel".to_owned(),
            });
        }
        let (w, h) = target_size(self.config, max_rows, width, height)?;
        let resized = crate::qwen3vl::resize(rgb, width, height, w, h, Resample::Lanczos);
        self.encode(&normalize(self.config, &resized), w, h)
    }

    /// The rows of normalised pixels (three `f32` a pixel, row after row) whose sides are
    /// multiples of [`Config::align`].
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
        let half = self.arithmetic == Arithmetic::HalfOperands;

        let mut x = self.patches(rows, n);
        tap(Stage::Patches, &x);
        for (row, &(px, py)) in x.chunks_exact_mut(e).zip(&order.places) {
            let place = (px as usize, py as usize);
            add(row, &position_at(&w.position, e, c.table_side, place, order.pw, order.ph));
        }
        tap(Stage::Positions, &x);
        let mut x = layer_norm(&w.pre_ln, c.eps, &x);
        tap(Stage::PreNorm, &x);

        let rotation = self.rotation(&order);
        for (l, block) in w.blocks.iter().enumerate() {
            let normed = layer_norm(&block.ln1, c.eps, &x);
            tap(Stage::Ln1(l), &normed);
            let mut query = self.linear(&block.q, &normed, n);
            let mut key = self.linear(&block.k, &normed, n);
            let mut value = self.linear(&block.v, &normed, n);
            self.rotate(&mut query, &rotation);
            self.rotate(&mut key, &rotation);
            if half {
                for v in query.iter_mut().chain(key.iter_mut()).chain(value.iter_mut()) {
                    *v = to_half(*v);
                }
            }
            tap(Stage::QueryRotated(l), &query);
            tap(Stage::KeyRotated(l), &key);
            tap(Stage::Value(l), &value);
            let whole = 0..n;
            let windows =
                if c.is_global(l) { std::slice::from_ref(&whole) } else { &order.windows[..] };
            let attended = self.attention(&query, &key, &value, windows);
            tap(Stage::Attention(l), &attended);
            let out = self.linear(&block.out, &attended, n);
            tap(Stage::AttentionOut(l), &out);
            add(&mut x, &out);
            tap(Stage::Residual(l), &x);

            let normed = layer_norm(&block.ln2, c.eps, &x);
            tap(Stage::Ln2(l), &normed);
            let mut hidden = self.linear(&block.up, &normed, n);
            self.gelu(&mut hidden);
            tap(Stage::Gelu(l), &hidden);
            let mlp = self.linear(&block.down, &hidden, n);
            add(&mut x, &mlp);
            tap(Stage::Block(l), &x);
        }

        let x = layer_norm(&w.post_ln, c.eps, &x);
        tap(Stage::PostNorm, &x);
        let merged = merge(&x, e, &order);
        tap(Stage::Merged, &merged);
        let rows = order.n_rows();
        let mut hidden = self.product(&w.mm[0], &merged, rows);
        self.gelu(&mut hidden);
        tap(Stage::Adapter0, &hidden);
        let mut hidden = self.product(&w.mm[1], &hidden, rows);
        self.gelu(&mut hidden);
        tap(Stage::Adapter1, &hidden);
        let data = self.product(&w.mm[2], &hidden, rows);
        tap(Stage::Output, &data);
        Ok(Rows { nx: order.pw / 2, ny: order.ph / 2, width: c.n_out, data })
    }

    /// The patch rows through the sum of the two patch kernels, formed in `f32`. No bias.
    fn patches(&self, mut rows: Vec<f32>, n_patches: usize) -> Vec<f32> {
        let (c, w) = (self.config, self.weights);
        let kernels = w.patch[0].iter().zip(&w.patch[1]);
        let mut matrix: Vec<f32> = if self.arithmetic == Arithmetic::ForkCpu {
            rows.iter_mut().for_each(|v| *v = to_half(*v));
            kernels.map(|(a, b)| to_half(*a) + to_half(*b)).collect()
        } else {
            kernels.map(|(a, b)| a + b).collect()
        };
        if self.arithmetic == Arithmetic::HalfOperands {
            matrix.iter_mut().for_each(|v| *v = to_half(*v));
            half_rows(&mut rows, c.patch_len());
        }
        matmul(self.threads, &matrix, c.n_embd, c.patch_len(), &rows, n_patches)
    }

    /// Cosine and sine of every rotated pair of every patch: a head of `d` values has `d / 2`
    /// pairs of neighbours `(2 i, 2 i + 1)`; the first half of the pairs turns by the patch's
    /// column + 1, the second by its row + 1, pair `i` of a half by
    /// `position * base^(-2 i / (d / 2))`, the angle built by multiplying on in `f32` as ggml's
    /// rotation builds it.
    fn rotation(&self, order: &Order) -> Vec<(f32, f32)> {
        let pairs = self.config.head_dim() / 2;
        let step = rotation_step(self.config);
        let mut table = Vec::with_capacity(order.n_patches() * pairs);
        for &(x, y) in &order.places {
            for position in [x, y] {
                let mut theta = (position + 1) as f32;
                for _ in 0..pairs / 2 {
                    table.push((theta.cos(), theta.sin()));
                    theta *= step;
                }
            }
        }
        table
    }

    /// Every head of the rows `x` (of `n_embd` values) rotated in place.
    fn rotate(&self, x: &mut [f32], rotation: &[(f32, f32)]) {
        let (e, d, pairs) =
            (self.config.n_embd, self.config.head_dim(), self.config.head_dim() / 2);
        for (row, angles) in x.chunks_exact_mut(e).zip(rotation.chunks_exact(pairs)) {
            for head in row.chunks_exact_mut(d) {
                for (pair, (cos, sin)) in head.as_chunks_mut::<2>().0.iter_mut().zip(angles) {
                    let [a, b] = pair.map(f64::from);
                    let (cos, sin) = (f64::from(*cos), f64::from(*sin));
                    *pair = [(a * cos - b * sin) as f32, (a * sin + b * cos) as f32];
                }
            }
        }
    }

    /// Softmax attention head by head, every patch of a window over the patches of its window.
    fn attention(
        &self,
        query: &[f32],
        key: &[f32],
        value: &[f32],
        windows: &[std::ops::Range<usize>],
    ) -> Vec<f32> {
        let (e, d) = (self.config.n_embd, self.config.head_dim());
        let n = query.len() / e;
        let scale = 1.0 / (d as f64).sqrt();
        let half = self.arithmetic == Arithmetic::HalfOperands;
        let mut out = vec![0.0f32; n * e];
        for head in 0..self.config.n_head {
            let of = |rows: &[f32]| -> Vec<f32> {
                rows.chunks_exact(e).flat_map(|r| &r[head * d..(head + 1) * d]).copied().collect()
            };
            let (q, k, v) = (of(query), of(key), of(value));
            for window in windows {
                let (k, v) =
                    (&k[window.start * d..window.end * d], &v[window.start * d..window.end * d]);
                let q = &q[window.start * d..window.end * d];
                let attended = parallel(self.threads, window.len(), |range| {
                    fast(|| attend(&q[range.start * d..range.end * d], k, v, d, scale, half))
                });
                let rows = out[window.start * e..window.end * e].chunks_exact_mut(e);
                for (dst, src) in rows.zip(attended.chunks_exact(d)) {
                    dst[head * d..(head + 1) * d].copy_from_slice(src);
                }
            }
        }
        out
    }

    /// `x` through a matrix and its bias: `n` rows.
    fn linear(&self, layer: &Linear<'_>, x: &[f32], n: usize) -> Vec<f32> {
        let mut y = self.product(&layer.weight, x, n);
        add_bias(&mut y, &layer.bias);
        y
    }

    /// `x` through a matrix: `n` rows.
    fn product(&self, m: &Matrix<'_>, x: &[f32], n: usize) -> Vec<f32> {
        let mut weights = m.decode();
        let rounded: Vec<f32>;
        let x = match (self.arithmetic, m.ty()) {
            (Arithmetic::HalfOperands, _) => {
                weights.iter_mut().for_each(|v| *v = to_half(*v));
                let mut r = x.to_vec();
                half_rows(&mut r, m.cols());
                rounded = r;
                &rounded
            }
            (Arithmetic::ForkCpu, GgmlType::BF16) => {
                rounded = x.iter().map(|v| bf16_to_f32(f32_to_bf16(*v))).collect();
                &rounded
            }
            (Arithmetic::ForkCpu, GgmlType::F16) => {
                rounded = x.iter().map(|v| to_half(*v)).collect();
                &rounded
            }
            (
                Arithmetic::ForkCpu,
                GgmlType::Q4_0 | GgmlType::Q4_1 | GgmlType::Q5_0 | GgmlType::Q5_1 | GgmlType::Q8_0,
            ) if m.cols().is_multiple_of(32) => {
                rounded = x.as_chunks::<32>().0.iter().flat_map(eight_bits).collect();
                &rounded
            }
            _ => x,
        };
        matmul(self.threads, &weights, m.rows(), m.cols(), x, n)
    }

    /// The exact GELU of every value, in place.
    fn gelu(&self, x: &mut [f32]) {
        let per = x.len().div_ceil(self.threads).max(1);
        std::thread::scope(|scope| {
            for part in x.chunks_mut(per) {
                scope.spawn(move || part.iter_mut().for_each(|v| *v = gelu_erf(*v)));
            }
        });
    }
}

/// The rows of the last norm (tower order, rows of `n`) as the adapter reads them: for every
/// merged cell its four patches interleaved channel by channel, value `c * 4 + s` the channel
/// `c` of patch `s` ([`Order::gather`]).
fn merge(x: &[f32], n: usize, order: &Order) -> Vec<f32> {
    let mut out = vec![0.0f32; order.gather.len() * n];
    for (dst, cell) in out.chunks_exact_mut(4 * n).zip(order.gather.as_chunks::<4>().0) {
        for (s, &row) in cell.iter().enumerate() {
            let src = &x[row as usize * n..(row as usize + 1) * n];
            for (c, v) in src.iter().enumerate() {
                dst[c * 4 + s] = *v;
            }
        }
    }
    out
}

/// A block of 32 values as ggml's x86-64 path quantizes it for the dot product of a matrix of
/// 32-value blocks (`quantize_row_q8_0`, `quantize_row_q8_1`): 8 bits a value, and the scale
/// rounded to f16 that the dot product multiplies by.
fn eight_bits(block: &[f32; 32]) -> [f32; 32] {
    let amax = block.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    let d = f16_to_f32(f32_to_f16(amax / 127.0));
    let id = if amax != 0.0 { 127.0 / amax } else { 0.0 };
    block.map(|v| (v * id).round_ties_even() * d)
}

/// The factor between the angles of two neighbouring pairs of a half of a head:
/// `base^(-2 / (head_dim / 2))`, in `f32` as ggml forms it (`powf(base, -2.0f / n_dims)`).
pub(crate) fn rotation_step(config: &Config) -> f32 {
    (ROPE_BASE as f32).powf(-2.0 / (config.head_dim() / 2) as f32)
}

/// `0.5 x (1 + erf(x / sqrt 2))` in `f64`, rounded to `f32`.
pub fn gelu_erf(x: f32) -> f32 {
    ares_testing::gelu_erf(f64::from(x)) as f32
}
