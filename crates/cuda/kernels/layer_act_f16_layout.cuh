// The layout of the f16 activations that `ares_convert_f16` (mm.cuh) writes,
// and the helpers the kernels that write it share: one row of `n_in` values as
// f16 at `b * ares_f16_act_pitch(n_in)` values, divided by a power of two, with
// the f32 powers behind the rows at the next multiple of 16 bytes.
#pragma once

#include "common.cuh"
#include "quantize_act.cuh"

// The f16 values from one row of f16 activations to the next. This is
// `ares_act_f16_pitch` of mm.cuh, which the layer kernels' binary does not
// include; the two must stay equal (tests/layers.rs compares what the fused
// kernels write with what `ares_convert_f16` writes).
static __host__ __device__ __forceinline__ size_t ares_f16_act_pitch(uint32_t n_in) {
    const size_t lines = (static_cast<size_t>(n_in) * 2 + 127) / 128 + 1;
    return (lines | 1) * 64;
}

// Where the f32 factors of the rows are, behind `n_rows` rows of `n_in` values.
static __device__ __forceinline__ float* ares_f16_act_factors(__half* out, uint32_t n_in, uint32_t n_rows) {
    return reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(out) +
                                    ares_act_ds_offset(static_cast<size_t>(n_rows) * ares_f16_act_pitch(n_in) * 2));
}

// The power of two a row whose largest magnitude is `m` is divided by (`*up`)
// and its inverse (`*down`): the arithmetic of ares_convert_f16.
static __device__ __forceinline__ void ares_f16_act_scale(float m, float* down, float* up) {
    int e = 0;
    if (m > 0.0f && isfinite(m)) {
        frexpf(m, &e);
        e = max(-100, min(100, e));
    }
    *up = ldexpf(1.0f, e);
    *down = ldexpf(1.0f, -e);
}

// Four consecutive values of a row, times `down`, as f16 at float4 `chunk` of
// the row that starts at `row`.
static __device__ __forceinline__ void ares_f16_act_store(__half* row, uint32_t chunk, float4 v, float down) {
    const uint64_t a = __half_as_ushort(__float2half_rn(v.x * down));
    const uint64_t b = __half_as_ushort(__float2half_rn(v.y * down));
    const uint64_t c = __half_as_ushort(__float2half_rn(v.z * down));
    const uint64_t e = __half_as_ushort(__float2half_rn(v.w * down));
    reinterpret_cast<uint64_t*>(row)[chunk] = a | (b << 16) | (c << 32) | (e << 48);
}

static __device__ __forceinline__ float ares_f16_act_max4(float4 v) {
    return fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
}

// The maximum of `v` over all threads of the block, returned to every thread.
// `partial` as for ares_block_sum.
static __device__ __forceinline__ float ares_f16_act_block_max(float v, float* partial) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, offset));
    }
    const uint32_t lane = threadIdx.x & 31;
    if (lane == 0) {
        partial[threadIdx.x >> 5] = v;
    }
    __syncthreads();
    const uint32_t n_warps = blockDim.x >> 5;
    float m = lane < n_warps ? partial[lane] : 0.0f;
    for (int offset = 16; offset > 0; offset >>= 1) {
        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, offset));
    }
    return m;
}

// float4 chunks a thread of ares_swiglu_f16 keeps in registers.
#define ARES_SWIGLU_F16_RESIDENT 6
