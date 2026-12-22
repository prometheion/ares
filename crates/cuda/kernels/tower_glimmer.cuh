// The row kernels Muse Glimmer's image tower (`muse-glimmer-1.5`, src/tower.rs) needs besides
// those of `tower_rows.cuh`: the layer norm that starts the residual, the exact (erf) GELU, the
// learned positions at each patch's place in the image, the rotation of query and key from
// separate products by the patch's column and row, and a gather of rows.
//
// Its patches are not in the merger's order: the host orders them so that the windows its
// sparse layers attend in are ranges (src/tower.rs), and hands each patch's place in the image
// to the kernels that need it, as `pos[2 p] = column, pos[2 p + 1] = row` (u32, from 0).
#pragma once

#include "tower_rows.cuh"

// Layer norm of `n_rows` rows of `n` f32 values in place, with weight and bias, the mean and
// variance in f32: the norm that starts the residual (`v.pre_ln`), whose output is the residual
// itself. The sums are of the values less the row's first value, which is exact for values near
// it, so that a row far from zero keeps the digits of its spread: a mean of 300 is off by up to
// half its last place (1.5e-5), which a value one away from it would carry as a part in 6e4.
// One block per row, the row in shared memory (`n` floats, the launch's dynamic shared memory);
// `n` a multiple of 4.
ARES_KERNEL ares_tower_norm_f32(float* x, const float* weight, const float* bias, uint32_t n, float eps) {
    extern __shared__ __align__(16) float row[];
    __shared__ float partial[32];
    float4* src = reinterpret_cast<float4*>(x + static_cast<size_t>(blockIdx.x) * n);
    float4* values = reinterpret_cast<float4*>(row);
    for (uint32_t c = threadIdx.x; c < n / 4; c += blockDim.x) {
        values[c] = src[c];
    }
    __syncthreads();
    const float shift = row[0];
    float sum = 0.0f;
    for (uint32_t i = threadIdx.x; i < n; i += blockDim.x) {
        sum += __fsub_rn(row[i], shift);
    }
    // The mean less the shift.
    const float mean = ares_block_sum(sum, partial) / static_cast<float>(n);
    __syncthreads();
    float squares = 0.0f;
    for (uint32_t i = threadIdx.x; i < n; i += blockDim.x) {
        const float d = __fsub_rn(__fsub_rn(row[i], shift), mean);
        squares += d * d;
    }
    const float variance = ares_block_sum(squares, partial) / static_cast<float>(n);
    const float scale = 1.0f / sqrtf(variance + eps);
    float* out = x + static_cast<size_t>(blockIdx.x) * n;
    for (uint32_t i = threadIdx.x; i < n; i += blockDim.x) {
        const float d = __fsub_rn(__fsub_rn(row[i], shift), mean);
        out[i] = __fadd_rn(__fmul_rn(__fmul_rn(d, scale), weight[i]), bias[i]);
    }
}

// The exact GELU, 0.5 x (1 + erf(x / sqrt 2)), in f32; below -5.5, where 1 + erf cancels, as
// 0.5 x erfc(-x / sqrt 2) (ggml's CPU `ggml_gelu_erf_f32`).
static __device__ __forceinline__ float ares_tower_gelu_erf(float x) {
    const float r = 0.70710678118654752f;
    return x < -5.5f ? 0.5f * x * erfcf(-x * r) : 0.5f * x * (1.0f + erff(x * r));
}

// The exact GELU of `y + bias` written as f16 activations, as `ares_tower_gelu_f16` writes the
// tanh one: rows of `n` values in, rows of `n_pad` out, the values from `n` on zero. `bias` may
// be null (the adapter's products have none). One block per row, the row in shared memory
// (`n_pad` floats).
ARES_KERNEL ares_tower_gelu_erf_f16(const float* y, const float* bias, __half* out, uint32_t n, uint32_t n_pad,
                                    uint32_t n_rows) {
    extern __shared__ __align__(16) float row[];
    __shared__ float partial[32];
    const float* src = y + static_cast<size_t>(blockIdx.x) * n;
    float peak = 0.0f;
    for (uint32_t i = threadIdx.x; i < n_pad; i += blockDim.x) {
        const float v = i < n ? ares_tower_gelu_erf(bias != nullptr ? __fadd_rn(src[i], bias[i]) : src[i]) : 0.0f;
        row[i] = v;
        peak = fmaxf(peak, fabsf(v));
    }
    peak = ares_tower_block_max(peak, partial);
    float down, up;
    ares_tower_act_scale(peak, &down, &up);
    __half* o = out + static_cast<size_t>(blockIdx.x) * ares_tower_act_pitch(n_pad);
    for (uint32_t i = threadIdx.x; i < n_pad; i += blockDim.x) {
        o[i] = __float2half_rn(row[i] * down);
    }
    if (threadIdx.x == 0) {
        ares_tower_act_factors(out, n_pad, n_rows)[blockIdx.x] = up;
    }
}

// The cells of the position table around output cell `i` of `out` cells along a side of `side`
// cells, and the weight of the second: ggml's bilinear resize without aligned corners (centres
// at half cells), in f32 as it computes it on the CPU: `x = (i + 0.5) / (out / side) - 0.5`,
// the lower cell its floor, both cut to the table, the weight `x - lower` cut to [0, 1].
static __device__ __forceinline__ void ares_tower_half_around(uint32_t i, uint32_t out, uint32_t side, uint32_t* lo,
                                                              uint32_t* hi, float* w) {
    const float sf = __fdiv_rn(static_cast<float>(out), static_cast<float>(side));
    const float pos = __fsub_rn(__fdiv_rn(__fadd_rn(static_cast<float>(i), 0.5f), sf), 0.5f);
    const int f = static_cast<int>(floorf(pos));
    const int last = static_cast<int>(side) - 1;
    const int a = min(max(f, 0), last), b = min(max(f + 1, 0), last);
    *lo = static_cast<uint32_t>(a);
    *hi = static_cast<uint32_t>(b);
    *w = fminf(fmaxf(__fsub_rn(pos, static_cast<float>(a)), 0.0f), 1.0f);
}

// The learned positions: x += position for `n_patches` patches of `n` values, where the
// position of the patch at column `pos[2 p]` and row `pos[2 p + 1]` of a `pw` x `ph` grid is
// the `side` x `side` table (rows `y * side + x`) resized bilinearly to the grid, at half cells
// (`ares_tower_half_around`), in ggml's order of operations without contraction. No bias. One
// block per patch.
ARES_KERNEL ares_tower_positions_at(float* x, const float* table, const uint32_t* pos, uint32_t n, uint32_t side,
                                    uint32_t pw, uint32_t ph) {
    const uint32_t p = blockIdx.x;
    const uint32_t px = pos[2 * p], py = pos[2 * p + 1];
    uint32_t y0, y1, x0, x1;
    float dy, dx;
    ares_tower_half_around(py, ph, side, &y0, &y1, &dy);
    ares_tower_half_around(px, pw, side, &x0, &x1, &dx);
    const float* a = table + (static_cast<size_t>(y0) * side + x0) * n;
    const float* b = table + (static_cast<size_t>(y0) * side + x1) * n;
    const float* c = table + (static_cast<size_t>(y1) * side + x0) * n;
    const float* d = table + (static_cast<size_t>(y1) * side + x1) * n;
    const float ex = __fsub_rn(1.0f, dx), ey = __fsub_rn(1.0f, dy);
    float* row = x + static_cast<size_t>(p) * n;
    for (uint32_t i = threadIdx.x; i < n; i += blockDim.x) {
        float v = __fmul_rn(__fmul_rn(a[i], ex), ey);
        v = __fadd_rn(v, __fmul_rn(__fmul_rn(b[i], dx), ey));
        v = __fadd_rn(v, __fmul_rn(__fmul_rn(c[i], ex), dy));
        v = __fadd_rn(v, __fmul_rn(__fmul_rn(d[i], dx), dy));
        row[i] = __fadd_rn(row[i], v);
    }
}

// Query, key and value of `n_rows` patches from three products (`planes`: the query's rows of
// `n_head * head_dim` values for the `n_rows` patches, then the key's, then the value's; `bias`
// their three biases one after the other), written as `ares_tower_rotate_heads` writes them:
// f16 rows of `pitch` values per head and patch, `heads[part][head][patch]`. Query and key are
// rotated by ggml's 2D rotation of llama.cpp's `build_rope_2d`: a head's values are pairs of
// neighbours (2 i, 2 i + 1); the first half of the pairs turns by the patch's column + 1, the
// second by its row + 1 (`pos`), pair `i` of a half by `position * step^i`, the angle built by
// multiplying on in f32 (`step` is the host's 10000^(-4 / head_dim)). The patches are
// `p0 .. p0 + n_rows` of `n_patches`. One block per patch.
ARES_KERNEL ares_tower_rotate_planes(const float* planes, const float* bias, __half* heads, const uint32_t* pos,
                                     uint32_t n_head, uint32_t head_dim, uint32_t pitch, uint32_t n_patches,
                                     uint32_t p0, uint32_t n_rows, float step) {
    __shared__ float2 turn[128];
    const uint32_t pairs = head_dim / 2, half = pairs / 2;
    const uint32_t p = p0 + blockIdx.x;
    if (threadIdx.x < pairs) {
        const uint32_t j = threadIdx.x;
        float theta = static_cast<float>((j < half ? pos[2 * p] : pos[2 * p + 1]) + 1);
        for (uint32_t k = 0; k < (j < half ? j : j - half); k++) {
            theta = __fmul_rn(theta, step);
        }
        turn[j] = make_float2(cosf(theta), sinf(theta));
    }
    __syncthreads();
    const uint32_t width = n_head * head_dim;
    const size_t plane = static_cast<size_t>(n_rows) * width;
    const float* row = planes + static_cast<size_t>(blockIdx.x) * width;
    const size_t part_stride = static_cast<size_t>(n_head) * n_patches * pitch;
    for (uint32_t i = threadIdx.x; i < 3 * n_head * pitch; i += blockDim.x) {
        const uint32_t part = i / (n_head * pitch);
        const uint32_t rest = i - part * n_head * pitch;
        const uint32_t head = rest / pitch, k = rest - head * pitch;
        float v = 0.0f;
        if (k < head_dim) {
            const uint32_t at = head * head_dim;
            const float* src = row + part * plane;
            const float* b = bias + part * width;
            v = __fadd_rn(src[at + k], b[at + k]);
            if (part < 2) {
                const uint32_t other = k ^ 1u;
                const float o = __fadd_rn(src[at + other], b[at + other]);
                const float2 cs = turn[k / 2];
                // even' = even cos - odd sin, odd' = odd cos + even sin.
                v = (k & 1u) == 0 ? fmaf(v, cs.x, -o * cs.y) : fmaf(v, cs.x, o * cs.y);
            }
        }
        heads[part * part_stride + (static_cast<size_t>(head) * n_patches + p) * pitch + k] = __float2half_rn(v);
    }
}

// Rows by index: dst[r] = src[index[r]] for `n_rows` rows of `width` f32 values (`width` a
// multiple of 4). One thread per four values.
ARES_KERNEL ares_tower_gather(const float* src, float* dst, const uint32_t* index, uint32_t n_rows,
                              uint32_t width) {
    const size_t c = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint32_t quads = width / 4;
    if (c >= static_cast<size_t>(n_rows) * quads) {
        return;
    }
    const size_t r = c / quads;
    const uint32_t q = static_cast<uint32_t>(c - r * quads);
    reinterpret_cast<float4*>(dst)[c] =
        reinterpret_cast<const float4*>(src)[static_cast<size_t>(index[r]) * quads + q];
}
