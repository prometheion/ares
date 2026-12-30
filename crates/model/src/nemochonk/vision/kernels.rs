//! CPU twins of the pixtral tower's missing kernels: what
//! `ares_gpu::TowerKernels::rms_norm_f16`, `gate_f16` and `rotate_2d` compute, so that a
//! kernel can be held to it (`crates/model/tests/nemochonk_vision.rs` holds these to the
//! reference's stages). The arithmetic is that of the trait's doc comments: sums and
//! products in `f32` in the order given there, values before the row's power-of-two scaling
//! and f16 rounding (the kernel's output decoded is these values within that rounding).

/// `rms_norm_f16`: `n_rows` rows of `n` values with `weight` (no bias), rows of `n_pad` values
/// (padding zero), `n_pad >= n`. The sum of squares is taken in `f32` in increasing index
/// order; `scale = 1 / sqrt(sum / n + eps)` in `f32`; each value is `(x[i] * scale) * weight[i]`.
pub fn rms_norm_f16_values(
    x: &[f32],
    weight: &[f32],
    n: usize,
    n_pad: usize,
    n_rows: usize,
    eps: f32,
) -> Vec<f32> {
    assert_eq!(x.len(), n_rows * n, "rows of {n} values");
    assert_eq!(weight.len(), n, "a weight of {n} values");
    assert!(n_pad >= n, "n_pad {n_pad} below n {n}");
    let mut out = vec![0.0f32; n_rows * n_pad];
    for r in 0..n_rows {
        let row = &x[r * n..(r + 1) * n];
        let sum = row.iter().fold(0.0f32, |sum, v| sum + v * v);
        let scale = 1.0 / (sum / n as f32 + eps).sqrt();
        let dst = &mut out[r * n_pad..r * n_pad + n];
        for i in 0..n {
            dst[i] = row[i] * scale * weight[i];
        }
    }
    out
}

/// `gate_f16`: `hidden = silu(gate) * up` for `n_rows` rows of `n` values, rows of `n_pad`
/// values (padding zero): `silu(g) = g / (1 + exp(-g))` in `f32`, then `* up` in `f32`.
pub fn gate_f16_values(
    gate: &[f32],
    up: &[f32],
    n: usize,
    n_pad: usize,
    n_rows: usize,
) -> Vec<f32> {
    assert_eq!(gate.len(), n_rows * n, "rows of {n} values");
    assert_eq!(up.len(), n_rows * n, "rows of {n} values");
    assert!(n_pad >= n, "n_pad {n_pad} below n {n}");
    let mut out = vec![0.0f32; n_rows * n_pad];
    for r in 0..n_rows {
        let row = &gate[r * n..(r + 1) * n];
        let up = &up[r * n..(r + 1) * n];
        let dst = &mut out[r * n_pad..r * n_pad + n];
        for i in 0..n {
            let g = row[i];
            let silu = g / (1.0 + (-g).exp());
            dst[i] = silu * up[i];
        }
    }
    out
}

/// `rotate_2d`: query, key and value of `n_rows` rows in `planes` (`[part][row][width]`, part
/// 0 query, 1 key, 2 value, no bias), patches `p0 .. p0 + n_rows` of `n_patches`, written as
/// `[part][head][patch][pitch]` rows of `f32` values before f16 rounding, `pitch` the head's
/// values rounded up to 16, padding zero and patches outside the range zero. `.0` of a place
/// is the column and `.1` the row.
#[allow(clippy::too_many_arguments)]
pub fn rotate_2d_values(
    planes: &[f32],
    pos: &[(u32, u32)],
    n_head: usize,
    head_dim: usize,
    n_patches: usize,
    p0: usize,
    n_rows: usize,
    step: f32,
    odd: f32,
) -> Vec<f32> {
    assert!(head_dim.is_multiple_of(4), "head_dim {head_dim} is not a multiple of 4");
    let width = n_head.checked_mul(head_dim).expect("width fits");
    assert_eq!(planes.len(), 3 * n_rows * width, "three planes of {n_rows} rows");
    assert_eq!(pos.len(), n_patches, "a place per patch");
    assert!(p0 + n_rows <= n_patches, "patches {p0} .. {}", p0 + n_rows);
    let pitch = head_dim.next_multiple_of(16);
    let mut out = vec![0.0f32; 3 * n_head * n_patches * pitch];
    let pairs = head_dim / 2;
    let half = pairs / 2;
    for i in 0..n_rows {
        let p = p0 + i;
        let (column, row) = pos[p];
        for part in 0..3 {
            for head in 0..n_head {
                let src = &planes[(part * n_rows + i) * width + head * head_dim..][..head_dim];
                let dst = &mut out[((part * n_head + head) * n_patches + p) * pitch..][..head_dim];
                if part == 2 {
                    dst.copy_from_slice(src);
                    continue;
                }
                for j in 0..pairs {
                    let angle = if j < half {
                        let mut theta = row as f32;
                        for _ in 0..j {
                            theta *= step;
                        }
                        theta
                    } else {
                        let mut theta = column as f32;
                        for _ in 0..j - half {
                            theta *= step;
                        }
                        odd * theta
                    };
                    let (cos, sin) = (angle.cos(), angle.sin());
                    let (a, b) = (src[2 * j], src[2 * j + 1]);
                    dst[2 * j] = a * cos - b * sin;
                    dst[2 * j + 1] = a * sin + b * cos;
                }
            }
        }
    }
    out
}
