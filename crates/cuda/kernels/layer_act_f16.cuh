// The fused layer kernels that write f16 activations: the gated norm of the
// recurrent block and the SwiGLU of the feed-forward part for a product that
// reads f16 (a matrix in its device layout, or the f16 tile kernels of the
// file's layout), and what the merges of a tensor split need to write the same
// form (layer_merge.cuh).
//
// The form is the one of `ares_convert_f16` (act_f16.cuh has its parts), byte for byte (the tests
// compare the bytes): row `b` of `n_in` values as f16 at
// `b * ares_f16_act_pitch(n_in)` values, each row divided by the power of two
// that brings its largest magnitude below 1, and behind the rows, at the next
// multiple of 16 bytes, the f32 power of two of every row. A fused kernel
// writes it in the launch that computes the values, where a separate
// conversion is one more launch per product input: 3 to 5 microseconds of a
// decode step each on an RTX 4070, 128 times per step of Qwen3.8-27B.
//
// The row's power of two needs the largest magnitude of the whole row before
// any value is written, so these kernels run one block per row, where the
// kernels that quantize to int8 (a scale per 32 values) take any grid.
#pragma once

#include "act_f16.cuh"
#include "common.cuh"
#include "expert_act.cuh"
#include "layer_math.cuh"
#include "quantize_act.cuh"

// The gated norm of one (row, head) item of `w` values, for the lane's one or
// two float4 chunks: y = o / sqrt(mean(o^2) + eps) * weight * gate(z). The
// arithmetic of ares_gated_norm_quant. Every lane of the warp must call it.
static __device__ __forceinline__ void ares_gated_norm_item(const float4* orow, const float4* zrow,
                                                            const float* weight, uint32_t chunks, uint32_t w,
                                                            float eps, uint32_t gate_kind, float4* y) {
    const uint32_t lane = threadIdx.x & 31;
    float4 v[2];
    float ssq = 0.0f;
#pragma unroll
    for (int k = 0; k < 2; k++) {
        const uint32_t c = lane + 32 * k;
        v[k] = c < chunks ? orow[c] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        ssq += v[k].x * v[k].x + v[k].y * v[k].y + v[k].z * v[k].z + v[k].w * v[k].w;
    }
    ssq = ares_warp_sum(ssq);
    const float scale = rsqrtf(ssq / static_cast<float>(w) + eps);
#pragma unroll
    for (int k = 0; k < 2; k++) {
        const uint32_t c = lane + 32 * k;
        y[k] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (c < chunks) {
            const float4 zz = zrow[c];
            const float4 wt = reinterpret_cast<const float4*>(weight)[c];
            const float4 vv = v[k];
            if (gate_kind == 0) {
                y[k] = make_float4(vv.x * scale * wt.x * ares_silu(zz.x), vv.y * scale * wt.y * ares_silu(zz.y),
                                   vv.z * scale * wt.z * ares_silu(zz.z), vv.w * scale * wt.w * ares_silu(zz.w));
            } else {
                y[k] =
                    make_float4(vv.x * scale * wt.x * ares_sigmoid(zz.x), vv.y * scale * wt.y * ares_sigmoid(zz.y),
                                vv.z * scale * wt.z * ares_sigmoid(zz.z), vv.w * scale * wt.w * ares_sigmoid(zz.w));
            }
        }
    }
}

// Heads of a row a warp of ares_gated_norm_f16 keeps in registers. A block of
// 1024 threads leaves a thread 64 registers, which two heads of two float4
// chunks and the arithmetic fit.
#define ARES_GATED_NORM_F16_HEADS 2

// ---------------------------------------------------------------------------
// The gated norm of the recurrent block as f16 activations for the output
// projection: for each of `n_rows` rows its `n_heads` heads of `w` values (w a
// multiple of 32, at most 256),
//   y = o / sqrt(mean(o^2) + eps) * weight * gate(z),  gate = silu (gate_kind 0) or sigmoid (1)
// written as `n_rows` rows of `n_heads * w` f16 values. One block per row; a
// warp takes the heads `warp`, `warp + warps`, ... and keeps them in registers
// between the row's largest magnitude and the write, so every value is loaded
// once: `n_heads <= ARES_GATED_NORM_F16_HEADS * blockDim.x / 32`. When `f32_out`
// is not null, y is also written there in f32 (it may be `o`).
extern "C" __global__ void __launch_bounds__(1024) ares_gated_norm_f16(const float* o, const float* z,
                                                                       const float* weight, __half* out,
                                                                       uint32_t n_rows, uint32_t n_heads, uint32_t w,
                                                                       float eps, uint32_t gate_kind,
                                                                       float* f32_out) {
    __shared__ float partial[32];
    const uint32_t lane = threadIdx.x & 31, warp = threadIdx.x >> 5, n_warps = blockDim.x >> 5;
    const uint32_t row = blockIdx.x;
    const uint32_t chunks = w >> 2;
    const uint32_t n_in = n_heads * w;
    const float4* orow = reinterpret_cast<const float4*>(o + static_cast<size_t>(row) * n_in);
    const float4* zrow = reinterpret_cast<const float4*>(z + static_cast<size_t>(row) * n_in);

    float4 y[ARES_GATED_NORM_F16_HEADS][2];
    float m = 0.0f;
#pragma unroll
    for (int k = 0; k < ARES_GATED_NORM_F16_HEADS; k++) {
        const uint32_t h = warp + k * n_warps;
        y[k][0] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        y[k][1] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        // The same for every lane of the warp, which the item's sum needs.
        if (h < n_heads) {
            ares_gated_norm_item(orow + static_cast<size_t>(h) * chunks, zrow + static_cast<size_t>(h) * chunks,
                                 weight, chunks, w, eps, gate_kind, y[k]);
            m = fmaxf(m, fmaxf(ares_f16_act_max4(y[k][0]), ares_f16_act_max4(y[k][1])));
        }
    }
    m = ares_f16_act_block_max(m, partial);
    float down, up;
    ares_f16_act_scale(m, &down, &up);

    __half* dst = out + static_cast<size_t>(row) * ares_f16_act_pitch(n_in);
#pragma unroll
    for (int k = 0; k < ARES_GATED_NORM_F16_HEADS; k++) {
        const uint32_t h = warp + k * n_warps;
        if (h < n_heads) {
#pragma unroll
            for (int j = 0; j < 2; j++) {
                const uint32_t c = lane + 32 * j;
                if (c < chunks) {
                    ares_f16_act_store(dst, h * chunks + c, y[k][j], down);
                    if (f32_out != nullptr) {
                        reinterpret_cast<float4*>(f32_out + static_cast<size_t>(row) * n_in +
                                                  static_cast<size_t>(h) * w)[c] = y[k][j];
                    }
                }
            }
        }
    }
    if (threadIdx.x == 0) {
        ares_f16_act_factors(out, n_in, n_rows)[row] = up;
    }
}

// float4 chunks a thread of ares_hidden_f16 keeps in registers.
#define ARES_HIDDEN_F16_RESIDENT 6

// ---------------------------------------------------------------------------
// The hidden values of a feed-forward part as f16 activations for the down
// projection: silu(gate) * up, or the activation `act` and `clamp` name
// (expert_act.cuh; without a gate `gate` is not read), for `n_rows` rows of
// `n_in` values (a multiple of 4), written as rows of f16. One
// block per row, which keeps the row in registers between its largest
// magnitude and the write: `n_in <= 16 * ARES_HIDDEN_F16_RESIDENT * blockDim.x / 4`.
// A thread waits for each of its loads, so the host gives a row as many
// threads as a block has before it gives a thread a second chunk.
extern "C" __global__ void __launch_bounds__(1024) ares_hidden_f16(const float* gate, const float* up_in,
                                                                   __half* out, uint32_t n_rows, uint32_t n_in,
                                                                   uint32_t act, float clamp) {
    __shared__ float partial[32];
    const uint32_t row = blockIdx.x;
    const uint32_t chunks = n_in >> 2;
    const float4* g = reinterpret_cast<const float4*>(gate + static_cast<size_t>(row) * n_in);
    const float4* u = reinterpret_cast<const float4*>(up_in + static_cast<size_t>(row) * n_in);

    float4 y[ARES_HIDDEN_F16_RESIDENT];
    float m = 0.0f;
#pragma unroll
    for (int k = 0; k < ARES_HIDDEN_F16_RESIDENT; k++) {
        const uint32_t c = threadIdx.x + k * blockDim.x;
        y[k] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (c < chunks) {
            y[k] = ares_act_at(g, u, c, act, clamp);
        }
        m = fmaxf(m, ares_f16_act_max4(y[k]));
    }
    m = ares_f16_act_block_max(m, partial);
    float down, up;
    ares_f16_act_scale(m, &down, &up);

    __half* dst = out + static_cast<size_t>(row) * ares_f16_act_pitch(n_in);
#pragma unroll
    for (int k = 0; k < ARES_HIDDEN_F16_RESIDENT; k++) {
        const uint32_t c = threadIdx.x + k * blockDim.x;
        if (c < chunks) {
            ares_f16_act_store(dst, c, y[k], down);
        }
    }
    if (threadIdx.x == 0) {
        ares_f16_act_factors(out, n_in, n_rows)[row] = up;
    }
}
