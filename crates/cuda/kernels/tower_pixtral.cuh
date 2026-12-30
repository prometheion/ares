// The row kernels the `pixtral` image tower (Mistral 5 Nano, src/tower.rs) needs besides those of
// `tower_rows.cuh` and `tower_glimmer.cuh`: the RMS norm that writes the next product's f16
// activations, the SiLU gate `silu(gate) * up` written the same way, and the rotation of query
// and key by the patch's row and column in this projector's order. No product of this tower has
// a bias.
#pragma once

#include "tower_rows.cuh"

// The row in shared memory written as f16 activations: `row[i]` for `i < n_pad`, whose largest
// magnitude over the thread's own values is `peak`, divided by the row's power of two, and the
// power of two behind the rows. `partial` as `ares_tower_block_max` wants it.
static __device__ __forceinline__ void ares_tower_write_act(const float* row, float peak, float* partial, __half* out,
                                                            uint32_t n_pad, uint32_t n_rows) {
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

// RMS norm of rows written as f16 activations: rows of `n` values in, `(x * scale) * weight`
// with `scale = 1 / sqrt(mean(x^2) + eps)`, the mean in f32; rows of `n_pad` values out, the
// values from `n` on zero. One block per row, the row in shared memory (`n_pad` floats). `n`
// and `n_pad` are multiples of 4.
ARES_KERNEL ares_tower_rms_norm_f16(const float* x, const float* weight, __half* out, uint32_t n, uint32_t n_pad,
                                    uint32_t n_rows, float eps) {
    extern __shared__ __align__(16) float row[];
    __shared__ float partial[32];
    const float4* src = reinterpret_cast<const float4*>(x + static_cast<size_t>(blockIdx.x) * n);
    float4* values = reinterpret_cast<float4*>(row);
    float squares = 0.0f;
    for (uint32_t c = threadIdx.x; c < n_pad / 4; c += blockDim.x) {
        const float4 v = c < n / 4 ? src[c] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        values[c] = v;
        squares += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    const float mean = ares_block_sum(squares, partial) / static_cast<float>(n);
    const float scale = 1.0f / sqrtf(mean + eps);
    __syncthreads();
    float peak = 0.0f;
    for (uint32_t i = threadIdx.x; i < n; i += blockDim.x) {
        const float v = row[i] * scale * weight[i];
        row[i] = v;
        peak = fmaxf(peak, fabsf(v));
    }
    ares_tower_write_act(row, peak, partial, out, n_pad, n_rows);
}

// The gated hidden layer `silu(gate) * up`, `silu(g) = g / (1 + exp(-g))` in f32, written as f16
// activations: rows of `n` values in, rows of `n_pad` out, the values from `n` on zero. One block
// per row, the row in shared memory (`n_pad` floats).
ARES_KERNEL ares_tower_gate_f16(const float* gate, const float* up, __half* out, uint32_t n, uint32_t n_pad,
                                uint32_t n_rows) {
    extern __shared__ __align__(16) float row[];
    __shared__ float partial[32];
    const size_t at = static_cast<size_t>(blockIdx.x) * n;
    float peak = 0.0f;
    for (uint32_t i = threadIdx.x; i < n_pad; i += blockDim.x) {
        float v = 0.0f;
        if (i < n) {
            const float g = gate[at + i];
            v = g / (1.0f + expf(-g)) * up[at + i];
        }
        row[i] = v;
        peak = fmaxf(peak, fabsf(v));
    }
    ares_tower_write_act(row, peak, partial, out, n_pad, n_rows);
}

// Query, key and value of `n_rows` patches from three products without biases (`planes`: the
// query's rows of `n_head * head_dim` values for the `n_rows` patches, then the key's, then the
// value's), written as `ares_tower_rotate_heads` writes them: f16 rows of `pitch` values per head
// and patch, `heads[part][head][patch]`. Query and key are rotated by llama.cpp's
// `build_rope_2d` with interleaved frequencies: a head's values are pairs of neighbours
// (2 i, 2 i + 1); pair `i` of the first half turns by `row * step^i`, pair `i` of the second by
// `odd * (column * step^i)`, the angle built by multiplying on in f32 (`pos[2 p]` is the
// patch's column, `pos[2 p + 1]` its row, both from 0). The patches are `p0 .. p0 + n_rows` of
// `n_patches`. One block per patch.
ARES_KERNEL ares_tower_rotate_2d(const float* planes, __half* heads, const uint32_t* pos, uint32_t n_head,
                                 uint32_t head_dim, uint32_t pitch, uint32_t n_patches, uint32_t p0, uint32_t n_rows,
                                 float step, float odd) {
    __shared__ float2 turn[128];
    const uint32_t pairs = head_dim / 2, half = pairs / 2;
    const uint32_t p = p0 + blockIdx.x;
    if (threadIdx.x < pairs) {
        const uint32_t j = threadIdx.x;
        float theta = static_cast<float>(j < half ? pos[2 * p + 1] : pos[2 * p]);
        for (uint32_t k = 0; k < (j < half ? j : j - half); k++) {
            theta = __fmul_rn(theta, step);
        }
        if (j >= half) {
            theta = __fmul_rn(odd, theta);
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
            const float* src = row + part * plane + head * head_dim;
            v = src[k];
            if (part < 2) {
                const float o = src[k ^ 1u];
                const float2 cs = turn[k / 2];
                // even' = even cos - odd sin, odd' = odd cos + even sin.
                v = (k & 1u) == 0 ? fmaf(v, cs.x, -o * cs.y) : fmaf(v, cs.x, o * cs.y);
            }
        }
        heads[part * part_stride + (static_cast<size_t>(head) * n_patches + p) * pitch + k] = __float2half_rn(v);
    }
}
