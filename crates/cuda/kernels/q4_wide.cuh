// The read of the stream mixer of qwen4exp for the rows of a prompt (q4_mixer.cuh has the
// formulas, q4_fused.cuh the read of a few rows): what goes around the products of `down` and
// `up`, which are the tile kernels' (mm.cuh). Each kernel leaves the input of the product behind it
// in the form that product reads, so nothing is converted by a launch of its own.
//
//   ares_q4_wide_read    the write of the last half block's output, the norm of the streams,
//                        the normed values as f16 activations, and `inject @ xn`
//   ares_q4_wide_squash  lo = silu(down / hc) from the pieces of `down @ xn`, as f32 and f16
//   ares_q4_wide_mix     the gated mean, of the f16 values
//
// The normed streams go through memory once, in f16: their f32 values would be as many bytes as
// the residual, written and read again. A caller that needs them (a LoRA delta) gets them too.
//
// `inject` has a row per stream. As a product of its own it was one row of tiles that walked
// all of K on as many blocks as there were tiles of rows, 217 us for 512 rows on an RTX 5060 Ti;
// here every row's block has the values in its registers already.
#pragma once

#include "act_f16.cuh"
#include "common.cuh"
#include "layer_math.cuh"
#include "q4_fused.cuh"
#include "q4_mixer.cuh"

// The threads of a block of the read, one block per row.
#define ARES_Q4_WIDE_THREADS 512
#define ARES_Q4_WIDE_WARPS (ARES_Q4_WIDE_THREADS / 32)

// The read of row `blockIdx.x` (one block per row, ARES_Q4_WIDE_THREADS threads):
//   block_out != null:  r[c][i] += block_out[i] * 2 * sigmoid(inj[c] / hc)
//   xn[c][i] = r[c][i] / sqrt(mean_i(r[c]^2) + eps) * norm[c][i]
//            where xn is not null
//   x16      the same values as f16 activations of rows of hc * n (act_f16.cuh)
//   inject != null:     inj_out[k] = sum_c sum_i inject[k][c * n + i] * xn[c][i]      k < hc
// n is a multiple of 4, hc at most ARES_Q4_MAX_STREAMS; `inject` is of type `ty` in blocks of
// `block & 0xff` values (0 for 256) and `block >> 8` bytes, read by `W`; the buffers are 16-byte
// aligned. `inj_out` may be `inj`.
template <class W>
static __device__ __forceinline__ void ares_q4_wide_read_t(float* r, const float* block_out, const float* inj,
                                                           const float* norm, float* xn, __half* x16,
                                                           const uint8_t* inject, float* inj_out, uint32_t ty,
                                                           uint32_t block, uint32_t rows, uint32_t hc, uint32_t n,
                                                           float eps) {
    __shared__ float red[ARES_Q4_WIDE_WARPS][2 * ARES_Q4_MAX_STREAMS];
    const uint32_t row = blockIdx.x;
    const uint32_t lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const uint32_t chunks = n >> 2;
    const float count = static_cast<float>(hc);
    float4* r4 = reinterpret_cast<float4*>(r) + static_cast<size_t>(row) * hc * chunks;
    const float4* o4 = reinterpret_cast<const float4*>(block_out) + static_cast<size_t>(row) * chunks;
    const float4* w4 = reinterpret_cast<const float4*>(norm);
    // The write, the sums of squares of the streams and the largest of |r * norm|, per warp.
    for (uint32_t c = 0; c < hc; c++) {
        float factor = 0.0f;
        if (block_out != nullptr) {
            factor = 2.0f * ares_sigmoid(inj[static_cast<size_t>(row) * hc + c] / count);
        }
        float ssq = 0.0f, peak = 0.0f;
        for (uint32_t k = threadIdx.x; k < chunks; k += blockDim.x) {
            float4 v = r4[c * chunks + k];
            if (block_out != nullptr) {
                const float4 o = o4[k];
                v = make_float4(fmaf(o.x, factor, v.x), fmaf(o.y, factor, v.y), fmaf(o.z, factor, v.z),
                                fmaf(o.w, factor, v.w));
                r4[c * chunks + k] = v;
            }
            const float4 w = w4[c * chunks + k];
            ssq += (v.x * v.x + v.y * v.y) + (v.z * v.z + v.w * v.w);
            peak = fmaxf(peak, ares_f16_act_max4(make_float4(v.x * w.x, v.y * w.y, v.z * w.z, v.w * w.w)));
        }
        ssq = ares_warp_sum(ssq);
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, offset));
        }
        if (lane == 0) {
            red[warp][2 * c] = ssq;
            red[warp][2 * c + 1] = peak;
        }
    }
    __syncthreads();
    float scale[ARES_Q4_MAX_STREAMS];
    float largest = 0.0f;
#pragma unroll
    for (uint32_t c = 0; c < ARES_Q4_MAX_STREAMS; c++) {
        scale[c] = 0.0f;
        if (c < hc) {
            const float ssq = ares_warp_sum(lane < ARES_Q4_WIDE_WARPS ? red[lane][2 * c] : 0.0f);
            float peak = lane < ARES_Q4_WIDE_WARPS ? red[lane][2 * c + 1] : 0.0f;
#pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, offset));
            }
            scale[c] = rsqrtf(ssq / static_cast<float>(n) + eps);
            largest = fmaxf(largest, peak * scale[c]);
        }
    }
    __syncthreads();
    float down, up;
    ares_f16_act_scale(largest, &down, &up);
    float4* x4 = reinterpret_cast<float4*>(xn) + static_cast<size_t>(row) * hc * chunks;
    __half* const h = x16 + static_cast<size_t>(row) * ares_f16_act_pitch(hc * n);
    if (threadIdx.x == 0) {
        ares_f16_act_factors(x16, hc * n, rows)[row] = up;
    }

    const uint32_t bv = (block & 0xffu) != 0 ? block & 0xffu : 256u;
    const size_t row_bytes = static_cast<size_t>(hc * n / bv) * (block >> 8);
    float acc[ARES_Q4_MAX_STREAMS];
#pragma unroll
    for (uint32_t k = 0; k < ARES_Q4_MAX_STREAMS; k++) {
        acc[k] = 0.0f;
    }
    for (uint32_t c = 0; c < hc; c++) {
        // Indexing registers by a value would put them in local memory.
        float s = scale[0];
#pragma unroll
        for (uint32_t k = 1; k < ARES_Q4_MAX_STREAMS; k++) {
            s = k == c ? scale[k] : s;
        }
        for (uint32_t k = threadIdx.x; k < chunks; k += blockDim.x) {
            const uint32_t at = c * chunks + k;
            // The thread wrote this chunk itself a few instructions ago.
            const float4 v = r4[at];
            const float4 w = w4[at];
            const float4 y = make_float4(v.x * s * w.x, v.y * s * w.y, v.z * s * w.z, v.w * s * w.w);
            if (xn != nullptr) {
                x4[at] = y;
            }
            ares_f16_act_store(h, at, y, down);
            if (inject != nullptr) {
#pragma unroll
                for (uint32_t j = 0; j < ARES_Q4_MAX_STREAMS; j++) {
                    if (j < hc) {
                        acc[j] += ares_q4_dot4(W::run4(inject + j * row_bytes, 4 * at, ty), y);
                    }
                }
            }
        }
    }
    if (inject == nullptr) {
        return;
    }
#pragma unroll
    for (uint32_t j = 0; j < ARES_Q4_MAX_STREAMS; j++) {
        if (j < hc) {
            const float s = ares_warp_sum(acc[j]);
            if (lane == 0) {
                red[warp][j] = s;
            }
        }
    }
    __syncthreads();
    if (threadIdx.x < hc) {
        float s = 0.0f;
        for (uint32_t w = 0; w < ARES_Q4_WIDE_WARPS; w++) {
            s += red[w][threadIdx.x];
        }
        inj_out[static_cast<size_t>(row) * hc + threadIdx.x] = s;
    }
}

#define ARES_Q4_WIDE_READ(NAME, W)                                                                              \
    extern "C" __global__ void __launch_bounds__(ARES_Q4_WIDE_THREADS)                                           \
        NAME(float* r, const float* block_out, const float* inj, const float* norm, float* xn, __half* x16,     \
             const uint8_t* inject, float* inj_out, uint32_t ty, uint32_t block, uint32_t rows, uint32_t hc,    \
             uint32_t n, float eps) {                                                                           \
        ares_q4_wide_read_t<W>(r, block_out, inj, norm, xn, x16, inject, inj_out, ty, block, rows, hc, n, eps); \
    }

// The low-rank values of row `blockIdx.x` of a read: lo = silu(down / hc), where `down` is the sum
// of the `pieces` parts of the product, in their order (`parts`, each rows * rank values:
// Kernels::matmul_parts), as f32 values and as the f16 activations of rows of `rank` values.
// One block per row, a thread per value and turn.
ARES_KERNEL ares_q4_wide_squash(const float* parts, float* lo, __half* lo16, uint32_t pieces, uint32_t rows,
                                uint32_t rank, float hc) {
    __shared__ float partial[32];
    __shared__ float values[ARES_Q4_MAX_RANK];
    const uint32_t row = blockIdx.x;
    const size_t at = static_cast<size_t>(row) * rank, all = static_cast<size_t>(rows) * rank;
    float peak = 0.0f;
    for (uint32_t i = threadIdx.x; i < rank; i += blockDim.x) {
        float s = parts[at + i];
        for (uint32_t p = 1; p < pieces; p++) {
            s += parts[p * all + at + i];
        }
        const float v = ares_silu(s / hc);
        lo[at + i] = v;
        values[i] = v;
        peak = fmaxf(peak, fabsf(v));
    }
    peak = ares_f16_act_block_max(peak, partial);
    float down, up;
    ares_f16_act_scale(peak, &down, &up);
    if (threadIdx.x == 0) {
        ares_f16_act_factors(lo16, rank, rows)[row] = up;
    }
    __half* const h = lo16 + static_cast<size_t>(row) * ares_f16_act_pitch(rank);
    for (uint32_t i = threadIdx.x; i < rank; i += blockDim.x) {
        h[i] = __float2half_rn(values[i] * down);
    }
}

// ares_q4_mix_quant of the normed streams as ares_q4_wide_read left them at `x16`.
ARES_KERNEL ares_q4_wide_mix(const __half* x16, const float* gate, int8_t* act, uint32_t rows, uint32_t hc,
                             uint32_t n) {
    const size_t pitch = ares_f16_act_pitch(hc * n);
    const float* factors = ares_f16_act_factors(const_cast<__half*>(x16), hc * n, rows);
    const auto load = [=](size_t row, size_t k) {
        const float up = factors[row];
        const uint2 h = reinterpret_cast<const uint2*>(x16 + row * pitch)[k];
        const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&h.x));
        const float2 b = __half22float2(*reinterpret_cast<const __half2*>(&h.y));
        return make_float4(a.x * up, a.y * up, b.x * up, b.y * up);
    };
    ares_q4_mix_quant_of(load, gate, act, rows, hc, n);
}
