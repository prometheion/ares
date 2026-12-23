// Quantization of activations for the integer weight kernels (mmvq_*.cuh).
//
// A decode step reads every weight once, so the weight kernels are bound by
// memory and should spend as little as possible per weight byte. They do that
// with integer dot products (`dp4a`: four int8 products and a sum per
// instruction), which needs the activations as int8 too. The activations are
// few (one row of n_in values per sequence) and are quantized once per input
// of a group of matrices, not once per matrix.
//
// Format, per activation row of n_in values (n_in a multiple of 32):
//   q   n_in int8 values
//   ds  n_in / 32 pairs of f32: ds[g] = (d, s) for the group g of 32 values
//       x[32 g + i] ~ x^[32 g + i] = d * q[32 g + i], with d = max|x| / 127 of
//       the group, q = round-half-away-from-zero(x / d), and s = d * sum(q), the
//       sum of the x^ of the group. Types whose values have an offset per
//       sub-block (Q4_K, Q5_K) multiply the offset by s, so the offset cancels
//       the offset of the codes exactly and a weight kernel computes W x^, the
//       product of the exact weights with the dequantized activations, up to
//       f32 rounding. (The sum of the unquantized x would look more exact but
//       measures worse: on a Q4_K matrix of Qwen3.8-27B with synthetic
//       heavy-tailed activations it gave 1.4 times the error at 1 row and 2.6
//       times at 4, because it no longer cancels the rounding error that the
//       codes' mean makes.)
//   x   n_in f32 values: a copy of the activations, for the weight types that
//       are floats themselves (F32, F16, BF16), whose kernels multiply them
//       exactly instead of the int8 codes. The copy makes a prepared buffer
//       serve every type: all matrices that read the same activations take
//       the same buffer, whatever their types.
// The rows of a batch follow each other in the arrays, and each array starts
// at the next multiple of 16 bytes after the one before (ares_act_ds_offset,
// ares_act_x_offset).
//
// The scale is f32, not f16: the whole activation set is small next to the
// weights, and the rounding of an f16 scale would cost accuracy for no speed.
#pragma once

#include "common.cuh"

// Byte offset of the (d, s) pairs behind `n_values` = n_batch * n_in int8 values.
static __host__ __device__ __forceinline__ size_t ares_act_ds_offset(size_t n_values) {
    return (n_values + 15) & ~static_cast<size_t>(15);
}

// Byte offset of the f32 copy of the activations, behind the (d, s) pairs.
static __host__ __device__ __forceinline__ size_t ares_act_x_offset(size_t n_values) {
    return (ares_act_ds_offset(n_values) + (n_values + 31) / 32 * 8 + 15) & ~static_cast<size_t>(15);
}

// One thread per value; a group of 32 values is one warp (blocks are multiples
// of 32 threads and n_values a multiple of 32), so the group's maximum and sum
// of codes are warp reductions. Threads past n_values stay in the warp with a
// zero so the shuffles are complete.
ARES_KERNEL ares_quantize_act(const float* x, int8_t* q, uint32_t n_values) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    const float v = i < n_values ? x[i] : 0.0f;

    float amax = fabsf(v);
    for (int offset = 16; offset > 0; offset >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, offset));
    }

    const float d = amax / 127.0f;
    const float code = amax == 0.0f ? 0.0f : roundf(v / d);
    // The codes are integers of at most 127 in magnitude, so this f32 sum is exact
    // in any order.
    const float sum_codes = ares_warp_sum(i < n_values ? code : 0.0f);
    if (i < n_values) {
        q[i] = static_cast<int8_t>(code);
        reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(q) + ares_act_x_offset(n_values))[i] = v;
        if ((threadIdx.x & 31) == 0) {
            float2* ds = reinterpret_cast<float2*>(reinterpret_cast<uint8_t*>(q) + ares_act_ds_offset(n_values));
            ds[i >> 5] = make_float2(d, d * sum_codes);
        }
    }
}

// Sum of `v` over the `n` lanes of an aligned group of lanes (n = 2, 4, 8, ...).
template <int N>
static __device__ __forceinline__ float ares_group_sum(float v) {
#pragma unroll
    for (int offset = N / 2; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, offset);
    }
    return v;
}

template <int N>
static __device__ __forceinline__ float ares_group_max(float v) {
#pragma unroll
    for (int offset = N / 2; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, offset));
    }
    return v;
}

// Quantizes one float4 chunk (4 consecutive values) of a buffer of `n_values`
// values. Groups of 32 values are 8 consecutive chunks held by 8 consecutive
// lanes of an aligned group, so every lane of the warp must call this with the
// same control flow (lanes without data pass zeros and `live` = false).
// `chunk` is the index of the float4 in the whole buffer. The arithmetic is
// that of ares_quantize_act.
static __device__ __forceinline__ void ares_quant_chunk(float4 v, bool live, size_t chunk, int8_t* q,
                                                        size_t n_values) {
    float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    amax = ares_group_max<8>(amax);
    const float d = amax / 127.0f;
    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
    if (amax != 0.0f) {
        c0 = roundf(v.x / d);
        c1 = roundf(v.y / d);
        c2 = roundf(v.z / d);
        c3 = roundf(v.w / d);
    }
    // The codes are integers of at most 127 in magnitude: exact in any order.
    const float sum_codes = ares_group_sum<8>((c0 + c1) + (c2 + c3));
    if (live) {
        const uint32_t packed = (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(c0)))) |
                                (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(c1))) << 8) |
                                (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(c2))) << 16) |
                                (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(c3))) << 24);
        reinterpret_cast<uint32_t*>(q)[chunk] = packed;
        uint8_t* base = reinterpret_cast<uint8_t*>(q);
        reinterpret_cast<float4*>(base + ares_act_x_offset(n_values))[chunk] = v;
        if ((threadIdx.x & 7) == 0) {
            reinterpret_cast<float2*>(base + ares_act_ds_offset(n_values))[chunk >> 3] =
                make_float2(d, d * sum_codes);
        }
    }
}
