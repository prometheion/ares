// The products of a wave over 16 x 16 outputs and 16 values of K, in the order AMD's cards take
// them: what a kernel that is ported in earnest builds on, instead of the stand-ins of matrix.cuh.
//
// The two operands are called after what they hold in the weight kernels:
//
//   rows   16 activation rows   (the A operand of a matrix instruction)
//   cols   16 weight rows       (the B operand)
//   sums   16 x 16              eight registers a lane, f32 or i32
//
// The weights are always the columns: lane l holds the sums of weight row l & 15, so a register
// of the sums is written to 16 neighbouring outputs, one line of memory for each half wave.
//
// Three forms, one interface. A kernel asks which row a lane loads (`ares_wave_row`), from which
// value of K on (`ares_wave_k0`) and how many values (`ARES_WAVE_K`), and which row a sum belongs
// to (`ares_wave_out`); the rest is the same source:
//
//   form                      rows: lane l loads          cols: lane l loads      sum e of lane l
//   RDNA 4, matrix cores      row l & 15, K 8 h .. + 8    col l & 15, the same K  row e + 8 h
//   RDNA 3, matrix cores      row l & 15, all 16 K        col l & 15, all 16 K    row 2 e + h
//   dot products (any card)   row (l & 7) + 8 h, all K    col l & 15, all 16 K    row e + 8 h
//
// with h = l >> 4, the half of the wave. (The orders of the matrix cores are those Mesa's
// radv_nir_lower_cooperative_matrix.c and the emulator use; the order along K is free as long as
// both operands have the same.) The dot products are RDNA 2's only form. A build with
// `ARES_HIP_PLAIN` takes them on every card: nothing in them depends on what a matrix core does
// with its operands, so a tester can hold the two against each other.
//
// Rounding: the matrix cores and the dot products add f16 products into an f32 sum. How they round
// inside one instruction is the hardware's business; the integer forms are exact.
#pragma once

#include "compat.cuh"

#ifndef ARES_HIP_PLAIN
#define ARES_HIP_PLAIN 0
#endif

// Whether the products run on the matrix cores.
#if ARES_GFX == 10 || ARES_HIP_PLAIN
#define ARES_WAVE_CORES 0
#else
#define ARES_WAVE_CORES 1
#endif

// The values of K a lane holds of a slab of 16: half of them only on RDNA 4's matrix cores.
#if ARES_WAVE_CORES && ARES_GFX == 12
#define ARES_WAVE_K 8
#else
#define ARES_WAVE_K 16
#endif

// Eight registers of sums a lane.
using AresWaveSums = float __attribute__((ext_vector_type(8)));
using AresWaveInts = int __attribute__((ext_vector_type(8)));
// A lane's share of an operand of 16 values of K: f16 pairs, or four int8 a word.
struct AresWaveF16 {
    uint32_t w[ARES_WAVE_K / 2];
};
struct AresWaveI8 {
    uint32_t w[ARES_WAVE_K / 4];
};

// The row of the 16 that lane l loads, its column, and the first value of K of either.
static __device__ __forceinline__ uint32_t ares_wave_row(uint32_t lane) {
#if ARES_WAVE_CORES
    return lane & 15;
#else
    return (lane & 7) + 8 * (lane >> 4);
#endif
}
static __device__ __forceinline__ uint32_t ares_wave_col(uint32_t lane) {
    return lane & 15;
}
static __device__ __forceinline__ uint32_t ares_wave_k0(uint32_t lane) {
    return ARES_WAVE_K == 8 ? 8 * (lane >> 4) : 0;
}
// The row of sum e (0..7) of lane l; its column is ares_wave_col(l).
static __device__ __forceinline__ uint32_t ares_wave_out(uint32_t e, uint32_t lane) {
#if ARES_WAVE_CORES && ARES_GFX == 11
    return 2 * e + (lane >> 4);
#else
    return e + 8 * (lane >> 4);
#endif
}

// The value of lane e of each group of eight lanes, in all eight. A value that lane l took for
// row ares_wave_out(l & 7, l) comes back as that of sum e.
template <int E>
static __device__ __forceinline__ uint32_t ares_wave_from8(uint32_t v) {
    return __builtin_amdgcn_mov_dpp8(v, 0x249249 * E);
}
template <int E>
static __device__ __forceinline__ float ares_wave_from8(float v) {
    return __uint_as_float(ares_wave_from8<E>(__float_as_uint(v)));
}

// The value of the same lane of the other half of the wave.
static __device__ __forceinline__ uint32_t ares_wave_other_half(uint32_t v) {
    return __builtin_amdgcn_permlanex16(v, v, 0x76543210u, 0xfedcba98u, false, false);
}

// ---------------------------------------------------------------- loads

// 16 and 8 bytes of LDS at an address of ares_hip_lds, a multiple of as many. As vectors: HIP's
// uint4 is a struct, whose words clang loaded in pairs in some kernels.
using ares_wave_u4 = uint32_t __attribute__((ext_vector_type(4)));
using ares_wave_u2 = uint32_t __attribute__((ext_vector_type(2)));
static __device__ __forceinline__ uint4 ares_wave_lds16(uint32_t p) {
    const ares_wave_u4 v = *reinterpret_cast<const ARES_HIP_LDS ares_wave_u4*>(p);
    return make_uint4(v.x, v.y, v.z, v.w);
}
static __device__ __forceinline__ uint2 ares_wave_lds8(uint32_t p) {
    const ares_wave_u2 v = *reinterpret_cast<const ARES_HIP_LDS ares_wave_u2*>(p);
    return make_uint2(v.x, v.y);
}
static __device__ __forceinline__ void ares_wave_lds16_store(uint32_t p, const uint4& v) {
    *reinterpret_cast<ARES_HIP_LDS ares_wave_u4*>(p) = ares_wave_u4{v.x, v.y, v.z, v.w};
}

// A lane's share of a slab of 16 values that starts at `p` in LDS, f16 or int8; the address must
// be a multiple of 16 (of 8 for int8). `p` is the start of the row the lane loads.
static __device__ __forceinline__ AresWaveF16 ares_wave_load_f16(uint32_t p, uint32_t lane) {
    AresWaveF16 f;
    const uint4 a = ares_wave_lds16(p + 2 * ares_wave_k0(lane));
    f.w[0] = a.x;
    f.w[1] = a.y;
    f.w[2] = a.z;
    f.w[3] = a.w;
#if ARES_WAVE_K == 16
    const uint4 b = ares_wave_lds16(p + 16);
    f.w[4] = b.x;
    f.w[5] = b.y;
    f.w[6] = b.z;
    f.w[7] = b.w;
#endif
    return f;
}
static __device__ __forceinline__ AresWaveI8 ares_wave_load_i8(uint32_t p, uint32_t lane) {
    AresWaveI8 f;
#if ARES_WAVE_K == 16
    const uint4 a = ares_wave_lds16(p);
    f.w[0] = a.x;
    f.w[1] = a.y;
    f.w[2] = a.z;
    f.w[3] = a.w;
#else
    const uint2 a = ares_wave_lds8(p + ares_wave_k0(lane));
    f.w[0] = a.x;
    f.w[1] = a.y;
#endif
    return f;
}

// ---------------------------------------------------------------- products

static __device__ __forceinline__ AresWaveSums ares_wave_zero() {
    return AresWaveSums{0, 0, 0, 0, 0, 0, 0, 0};
}
static __device__ __forceinline__ AresWaveInts ares_wave_ints(int v) {
    return AresWaveInts{v, v, v, v, v, v, v, v};
}

#if ARES_WAVE_CORES
template <class V, class F>
static __device__ __forceinline__ V ares_wave_operand(const F& f) {
    static_assert(sizeof(V) == sizeof(F), "an operand is a lane's share");
    V v;
    __builtin_memcpy(&v, f.w, sizeof(v));
    return v;
}
#else
// On RDNA 2 the instruction takes lane E of the group itself; clang folds no dpp8 into another
// instruction (as of 23), and 64 registers of moved values a tile do not fit beside the sums.
#if ARES_GFX == 10
#define ARES_WAVE_DOT_E(E, name, sum, a, b)                                                              \
    if constexpr (E == 0) asm(name " %0, %1, %2 dpp8:[0,0,0,0,0,0,0,0]" : "+v"(sum) : "v"(a), "v"(b));   \
    if constexpr (E == 1) asm(name " %0, %1, %2 dpp8:[1,1,1,1,1,1,1,1]" : "+v"(sum) : "v"(a), "v"(b));   \
    if constexpr (E == 2) asm(name " %0, %1, %2 dpp8:[2,2,2,2,2,2,2,2]" : "+v"(sum) : "v"(a), "v"(b));   \
    if constexpr (E == 3) asm(name " %0, %1, %2 dpp8:[3,3,3,3,3,3,3,3]" : "+v"(sum) : "v"(a), "v"(b));   \
    if constexpr (E == 4) asm(name " %0, %1, %2 dpp8:[4,4,4,4,4,4,4,4]" : "+v"(sum) : "v"(a), "v"(b));   \
    if constexpr (E == 5) asm(name " %0, %1, %2 dpp8:[5,5,5,5,5,5,5,5]" : "+v"(sum) : "v"(a), "v"(b));   \
    if constexpr (E == 6) asm(name " %0, %1, %2 dpp8:[6,6,6,6,6,6,6,6]" : "+v"(sum) : "v"(a), "v"(b));   \
    if constexpr (E == 7) asm(name " %0, %1, %2 dpp8:[7,7,7,7,7,7,7,7]" : "+v"(sum) : "v"(a), "v"(b))
#endif

template <int E>
static __device__ __forceinline__ float ares_wave_dot_f16(float sum, const AresWaveF16& rows, const AresWaveF16& cols) {
#pragma unroll
    for (int i = 0; i < 8; i++) {
#if ARES_GFX == 10
        ARES_WAVE_DOT_E(E, "v_dot2c_f32_f16_dpp", sum, rows.w[i], cols.w[i]);
#else
        sum = __builtin_amdgcn_fdot2(__builtin_bit_cast(ares_hip_h2, ares_wave_from8<E>(rows.w[i])),
                                     __builtin_bit_cast(ares_hip_h2, cols.w[i]), sum, false);
#endif
    }
    return sum;
}
template <int E>
static __device__ __forceinline__ int ares_wave_dot_i8(int sum, const AresWaveI8& rows, const AresWaveI8& cols) {
#pragma unroll
    for (int i = 0; i < 4; i++) {
#if ARES_GFX == 10
        ARES_WAVE_DOT_E(E, "v_dot4c_i32_i8_dpp", sum, rows.w[i], cols.w[i]);
#else
        sum = ares_hip_dp4a(ares_wave_from8<E>(rows.w[i]), cols.w[i], sum);
#endif
    }
    return sum;
}
#endif

// sums += rows * cols over 16 values of K, f16 operands and f32 sums.
static __device__ __forceinline__ void ares_wave_mul(AresWaveSums& sums, const AresWaveF16& rows, const AresWaveF16& cols) {
#if ARES_WAVE_CORES
    using V = _Float16 __attribute__((ext_vector_type(ARES_WAVE_K)));
#if ARES_GFX == 12
    sums = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(ares_wave_operand<V>(rows), ares_wave_operand<V>(cols), sums);
#else
    sums = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ares_wave_operand<V>(rows), ares_wave_operand<V>(cols), sums);
#endif
#else
    sums[0] = ares_wave_dot_f16<0>(sums[0], rows, cols);
    sums[1] = ares_wave_dot_f16<1>(sums[1], rows, cols);
    sums[2] = ares_wave_dot_f16<2>(sums[2], rows, cols);
    sums[3] = ares_wave_dot_f16<3>(sums[3], rows, cols);
    sums[4] = ares_wave_dot_f16<4>(sums[4], rows, cols);
    sums[5] = ares_wave_dot_f16<5>(sums[5], rows, cols);
    sums[6] = ares_wave_dot_f16<6>(sums[6], rows, cols);
    sums[7] = ares_wave_dot_f16<7>(sums[7], rows, cols);
#endif
}

// The same where only the first `n` of the 16 rows count (1 to 16): the sums of the others are
// anything. The matrix cores do all at once; the dot products leave out what they can.
static __device__ __forceinline__ void ares_wave_mul_rows(AresWaveSums& sums, const AresWaveF16& rows, const AresWaveF16& cols, uint32_t n) {
#if ARES_WAVE_CORES
    (void)n;
    ares_wave_mul(sums, rows, cols);
#else
    if (n >= 8) {
        ares_wave_mul(sums, rows, cols);
        return;
    }
    sums[0] = ares_wave_dot_f16<0>(sums[0], rows, cols);
    if (n > 1) sums[1] = ares_wave_dot_f16<1>(sums[1], rows, cols);
    if (n > 2) sums[2] = ares_wave_dot_f16<2>(sums[2], rows, cols);
    if (n > 3) sums[3] = ares_wave_dot_f16<3>(sums[3], rows, cols);
    if (n > 4) sums[4] = ares_wave_dot_f16<4>(sums[4], rows, cols);
    if (n > 5) sums[5] = ares_wave_dot_f16<5>(sums[5], rows, cols);
    if (n > 6) sums[6] = ares_wave_dot_f16<6>(sums[6], rows, cols);
#endif
}

// The same in integers: signed bytes times signed bytes, exact.
static __device__ __forceinline__ void ares_wave_mul(AresWaveInts& sums, const AresWaveI8& rows, const AresWaveI8& cols) {
#if ARES_WAVE_CORES
    using V = int __attribute__((ext_vector_type(ARES_WAVE_K / 4)));
#if ARES_GFX == 12
    sums = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, ares_wave_operand<V>(rows), true, ares_wave_operand<V>(cols), sums, false);
#else
    sums = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, ares_wave_operand<V>(rows), true, ares_wave_operand<V>(cols), sums, false);
#endif
#else
    sums[0] = ares_wave_dot_i8<0>(sums[0], rows, cols);
    sums[1] = ares_wave_dot_i8<1>(sums[1], rows, cols);
    sums[2] = ares_wave_dot_i8<2>(sums[2], rows, cols);
    sums[3] = ares_wave_dot_i8<3>(sums[3], rows, cols);
    sums[4] = ares_wave_dot_i8<4>(sums[4], rows, cols);
    sums[5] = ares_wave_dot_i8<5>(sums[5], rows, cols);
    sums[6] = ares_wave_dot_i8<6>(sums[6], rows, cols);
    sums[7] = ares_wave_dot_i8<7>(sums[7], rows, cols);
#endif
}

// a[e] and b[e]: what lane e of each group of eight holds in `v`, for the eight sums.
static __device__ __forceinline__ AresWaveSums ares_wave_spread(float v) {
    return AresWaveSums{ares_wave_from8<0>(v), ares_wave_from8<1>(v), ares_wave_from8<2>(v), ares_wave_from8<3>(v),
                        ares_wave_from8<4>(v), ares_wave_from8<5>(v), ares_wave_from8<6>(v), ares_wave_from8<7>(v)};
}
