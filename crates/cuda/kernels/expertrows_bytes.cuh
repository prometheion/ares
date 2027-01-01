// The rows of values as the many-row expert kernels read them in bytes (expertrows_tile.cuh), a scale for
// every 128: after EssEnn's prototype, which made them of f16 rows (kernels/expertrows_b.cu at commit
// 507ca8592 of this project's branch essenn/proto-ada-fp8, #444).
#pragma once

#include "act_f16.cuh"
#include "expertrows_tile.cuh"

// f32 rows as bytes (ares_ert_pitch), the scales of their chunks behind them, and the factor of each
// row, the power of two that ares_convert_f16 divides it by: the scales are of the row after it. A block
// takes a row, a warp every `blockDim.x / 32`-th chunk of it, ARES_ERT_ROW_CHUNKS at most.
#define ARES_ERT_ROW_CHUNKS 4
ARES_KERNEL ares_ert_rows_as_bytes(const float* __restrict__ x, uint8_t* __restrict__ out, float* __restrict__ chunk_scales,
                                   float* __restrict__ factors, uint32_t n) {
    __shared__ float partial[32];
    const uint32_t lane = threadIdx.x & 31, warp = threadIdx.x >> 5, warps = blockDim.x >> 5, chunks = n / 128;
    const float4* const row = reinterpret_cast<const float4*>(x + static_cast<size_t>(blockIdx.x) * n);
    float4 v[ARES_ERT_ROW_CHUNKS];
    float top[ARES_ERT_ROW_CHUNKS], most = 0.0f;
#pragma unroll
    for (int k = 0; k < ARES_ERT_ROW_CHUNKS; k++) {
        const uint32_t c = warp + k * warps;
        v[k] = c < chunks ? row[32 * c + lane] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        top[k] = ares_ert_max(ares_ert_max(fabsf(v[k].x), fabsf(v[k].y)), ares_ert_max(fabsf(v[k].z), fabsf(v[k].w)));
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            top[k] = ares_ert_max(top[k], __shfl_xor_sync(0xffffffffu, top[k], o));
        }
        most = fmaxf(most, top[k]);
    }
    float down, up;
    ares_f16_act_scale(ares_f16_act_block_max(most, partial), &down, &up);
    uint32_t* const to = reinterpret_cast<uint32_t*>(out + blockIdx.x * ares_ert_pitch(ARES_ERT_BYTES, n));
#pragma unroll
    for (int k = 0; k < ARES_ERT_ROW_CHUNKS; k++) {
        const uint32_t c = warp + k * warps;
        if (c < chunks) {
            const float inv = top[k] > 0.0f ? 127.0f / top[k] : 0.0f;
            to[32 * c + lane] = (__float2int_rn(v[k].x * inv) & 0xFF) | (__float2int_rn(v[k].y * inv) & 0xFF) << 8 |
                                (__float2int_rn(v[k].z * inv) & 0xFF) << 16 | (__float2int_rn(v[k].w * inv) & 0xFF) << 24;
            if (lane == 0) {
                chunk_scales[static_cast<size_t>(blockIdx.x) * chunks + c] = top[k] * down * (1.0f / 127.0f);
            }
        }
    }
    if (threadIdx.x == 0) {
        factors[blockIdx.x] = up;
    }
}
