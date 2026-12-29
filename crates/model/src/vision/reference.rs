//! What the CPU references of the image towers share: the rotation of a head's
//! adjacent pairs, the softmax attention of every head over a window of patches,
//! and the merge of every 2 x 2 cell of patches into one row of `4 * n_embd`
//! values. Muse Glimmer's tower and Pixtral's use them; Qwen's has a rotation
//! over split pairs and a merger of its own.

use std::ops::Range;

use crate::qwen3vl::reference::{attend, fast, parallel};

/// Every head of the rows `x` (of `n_embd` values) rotated in place: a head of
/// `head_dim` values has `head_dim / 2` pairs of neighbours `(2 i, 2 i + 1)`,
/// each with its own `(cos, sin)`. The products are taken in `f64` and rounded
/// once.
pub(crate) fn rotate(x: &mut [f32], n_embd: usize, head_dim: usize, rotation: &[(f32, f32)]) {
    let pairs = head_dim / 2;
    for (row, angles) in x.chunks_exact_mut(n_embd).zip(rotation.chunks_exact(pairs)) {
        for head in row.chunks_exact_mut(head_dim) {
            for (pair, (cos, sin)) in head.as_chunks_mut::<2>().0.iter_mut().zip(angles) {
                let [a, b] = pair.map(f64::from);
                let (cos, sin) = (f64::from(*cos), f64::from(*sin));
                *pair = [(a * cos - b * sin) as f32, (a * sin + b * cos) as f32];
            }
        }
    }
}

/// The shape of a tower's attention for [`attention`].
#[derive(Clone, Copy, Debug)]
pub(crate) struct AttentionShape {
    pub n_embd: usize,
    pub head_dim: usize,
    pub n_head: usize,
}

/// Softmax attention head by head, every patch of a window over the patches of
/// its window. `half` rounds the probabilities to f16 before they are summed
/// and used, as the device's operands are.
pub(crate) fn attention(
    query: &[f32],
    key: &[f32],
    value: &[f32],
    shape: AttentionShape,
    threads: usize,
    windows: &[Range<usize>],
    half: bool,
) -> Vec<f32> {
    let AttentionShape { n_embd, head_dim, n_head } = shape;
    let n = query.len() / n_embd;
    let scale = 1.0 / (head_dim as f64).sqrt();
    let mut out = vec![0.0f32; n * n_embd];
    for head in 0..n_head {
        let of = |rows: &[f32]| -> Vec<f32> {
            rows.chunks_exact(n_embd)
                .flat_map(|r| &r[head * head_dim..(head + 1) * head_dim])
                .copied()
                .collect()
        };
        let (q, k, v) = (of(query), of(key), of(value));
        for window in windows {
            let (k, v) = (
                &k[window.start * head_dim..window.end * head_dim],
                &v[window.start * head_dim..window.end * head_dim],
            );
            let q = &q[window.start * head_dim..window.end * head_dim];
            let attended = parallel(threads, window.len(), |range| {
                fast(|| {
                    attend(
                        &q[range.start * head_dim..range.end * head_dim],
                        k,
                        v,
                        head_dim,
                        scale,
                        half,
                    )
                })
            });
            let rows = out[window.start * n_embd..window.end * n_embd].chunks_exact_mut(n_embd);
            for (dst, src) in rows.zip(attended.chunks_exact(head_dim)) {
                dst[head * head_dim..(head + 1) * head_dim].copy_from_slice(src);
            }
        }
    }
    out
}

/// The rows of a tower's last norm (in its row order, rows of `n`) as the
/// adapter reads them: for every merged cell its four patches interleaved
/// channel by channel, value `c * 4 + s` the channel `c` of patch `s`, whose
/// tower row is `gather[4 cell + s]`.
pub(crate) fn merge(x: &[f32], n: usize, gather: &[u32]) -> Vec<f32> {
    let mut out = vec![0.0f32; gather.len() * n];
    for (dst, cell) in out.chunks_exact_mut(4 * n).zip(gather.as_chunks::<4>().0) {
        for (s, &row) in cell.iter().enumerate() {
            let src = &x[row as usize * n..(row as usize + 1) * n];
            for (c, v) in src.iter().enumerate() {
                dst[c * 4 + s] = *v;
            }
        }
    }
    out
}
