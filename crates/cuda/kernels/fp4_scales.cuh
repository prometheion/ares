// The scales of the 4-bit float types, shared by the weight kernels (mmvq_more.cuh)
// and the embedding gather (layer_embed.cuh), so that they cannot disagree about
// a format. Both return the scale halved, because the levels of the E2M1 table
// (`ares_kvalues_mxfp4`) are doubled to make them integers.
#pragma once

#include <type_traits>

#include "common.cuh"

// A file stores its NVFP4 matrices without a factor that belongs to every value of them, one for
// a matrix or one for each expert (`<matrix>.scale`, #471): far too small for the scales of the
// blocks, which hold up to 448. A kernel multiplies its outputs by it, once each.
//
// The decoder of such a type says so with `UNIT`, by which its values are smaller than those of
// the file's blocks; the kernels of the other types pass the factor over and are the code they
// were without it.
template <class T, class = void>
struct AresFactor : std::false_type {
    static constexpr float UNIT = 1.0f;
};
template <class T>
struct AresFactor<T, std::void_t<decltype(T::UNIT)>> : std::true_type {
    static constexpr float UNIT = T::UNIT;
};

// The factors of expert `expert` (gate, up, down, and one that is not read) for matrices of type
// `T`, from the layer's table, which is null where the file has none.
template <class T>
static __device__ __forceinline__ float3 ares_expert_factors(const float4* table, uint32_t expert) {
    constexpr float unit = AresFactor<T>::UNIT;
    if (!AresFactor<T>::value || table == nullptr) {
        return make_float3(unit, unit, unit);
    }
    const float4 f = __ldg(table + expert);
    return make_float3(f.x * unit, f.y * unit, f.z * unit);
}

// The scale of an MXFP4 block, 2^(e - 127) / 2, for its E8M0 byte `e`: e = 0 is
// the subnormal 2^-128 and e = 255, which the OCP specification reserves for
// NaN, is taken as the large finite 2^127 (as ggml's `ggml_e8m0_to_fp32_half`
// and the CPU reference do).
static __device__ __forceinline__ float ares_e8m0_half(uint32_t e) {
    return __uint_as_float(e < 2 ? (0x00200000u << e) : ((e - 1) << 23));
}

// The scale of an NVFP4 sub-block for its UE4M3 byte `x` (4 exponent bits with
// bias 7, 3 mantissa bits; the top bit is not read): zero and the NaN code 0x7f
// give 0.
static __device__ __forceinline__ float ares_ue4m3_half(uint32_t x) {
    if (x == 0 || x == 0x7f) {
        return 0.0f;
    }
    const uint32_t exp = (x >> 3) & 0xF;
    const float man = static_cast<float>(x & 7);
    const float raw = exp == 0 ? man * __uint_as_float(0x3b000000u)
                               : (1.0f + man * 0.125f) * __uint_as_float((exp + 120) << 23);
    return raw * 0.5f;
}
