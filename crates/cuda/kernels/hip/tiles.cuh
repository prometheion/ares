// Products of 16 x 16 tiles in the order of AMD's matrix cores (WMMA), for kernels that keep
// their tiles and accumulators in it: nothing is moved between lanes around a product, as the
// stand-ins of matrix.cuh do.
//
// C += A B, all 16 x 16, f16 operands and f32 sums, by a wave of 32 lanes. A lane belongs to one
// COLUMN of the result, `lane & 15`, and to one half of its rows, `lane >> 4`: it holds 8 of the
// column's 16 sums (`ares_tile_row` says which). Its column of B is in its registers. The rows of
// A lie in shared memory, 32 bytes each in two pieces of 16 that need not be neighbours.
//
//   RDNA 4      rows 0-7 / 8-15; a lane loads 8 of the 16 values of its row of A (K 0-7 / 8-15)
//               and holds the same half of its column of B
//   RDNA 3      even / odd rows; a lane has all 16 values of both
//   plain       rows 0-7 / 8-15; a lane has its whole column of B and reads the 8 rows of A it
//               sums over: ordinary dot products (v_dot2_f32_f16). RDNA 2 has no matrix cores and takes it,
//               and so does every card with ARES_HIP_PLAIN, to hold the matrix cores against.
//
// The layouts are those of Mesa's radv_nir_lower_cooperative_matrix.c, as Caldera's gdn_prompt.cu
// uses them (https://github.com/yassinsolim/caldera, MIT, commit 9d1e9cf2; the column of B from a
// result's registers, `ares_tile_column_of`, is taken from there).
#pragma once

#include "compat.cuh"

#if ARES_GFX >= 11 && !defined(ARES_HIP_PLAIN)
#define ARES_HIP_TILES ARES_GFX
#else
#define ARES_HIP_TILES 0
#endif

#define ARES_TILE_FN static __device__ __forceinline__

using ares_tile_half8 = _Float16 __attribute__((ext_vector_type(8)));
struct ares_tile_pairs {
    uint32_t of[8];
};
using ares_tile_half16 = _Float16 __attribute__((ext_vector_type(16)));

// A lane's 8 sums of its column of a result.
using AresTileC = float __attribute__((ext_vector_type(8)));
// A lane's part of its column of B.
#if ARES_HIP_TILES == 12
using AresTileB = ares_tile_half8;
#else
using AresTileB = ares_tile_half16;
#endif

ARES_TILE_FN int ares_tile_column() { return static_cast<int>(__lane_id()) & 15; }
ARES_TILE_FN int ares_tile_half() { return static_cast<int>(__lane_id()) >> 4; }

// The row (0 to 15) of register `i` of a result in a lane of half `half`.
ARES_TILE_FN int ares_tile_row(int i, int half) {
#if ARES_HIP_TILES == 11
    return 2 * i + half;
#else
    return i + 8 * half;
#endif
}

ARES_TILE_FN AresTileC ares_tile_zero() { return AresTileC{0, 0, 0, 0, 0, 0, 0, 0}; }

// 8 halves from a 16-byte aligned address of shared memory.
ARES_TILE_FN ares_tile_half8 ares_tile_load8(uint32_t at) {
    return *reinterpret_cast<const ARES_HIP_LDS ares_tile_half8*>(at);
}
ARES_TILE_FN ares_tile_half16 ares_tile_load16(uint32_t at0, uint32_t at1) {
    return __builtin_shufflevector(ares_tile_load8(at0), ares_tile_load8(at1), 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11,
                                   12, 13, 14, 15);
}

// `v` is computed, and every load before this is done with, where this stands. An unrolled loop
// of products otherwise loads all of its operands first and adds them up later, and runs out of
// registers.
template <class T>
ARES_TILE_FN void ares_tile_fence(T& v) {
    asm volatile("" : "+v"(v) : : "memory");
}

// `v`, computed anew from here on: what an address is made of, so that a loop does not carry every
// address it takes in some branch.
template <class T>
ARES_TILE_FN T ares_tile_anew(T v) {
    asm volatile("" : "+v"(v));
    return v;
}

// The lane's column of B from shared memory: K 8 piece .. 8 piece + 7 lie at `at(piece)`.
template <class At>
ARES_TILE_FN AresTileB ares_tile_column_at(const At& at) {
#if ARES_HIP_TILES == 12
    return ares_tile_load8(at(ares_tile_half()));
#else
    return ares_tile_load16(at(0), at(1));
#endif
}

// The lane's column of B from the registers of a result (its rows become K), rounded to f16.
ARES_TILE_FN AresTileB ares_tile_column_of(const AresTileC& c) {
    uint32_t mine[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const __half2 h = __floats2half2_rn(c[2 * j], c[2 * j + 1]);
        mine[j] = __builtin_bit_cast(uint32_t, h);
    }
    AresTileB b;
#if ARES_HIP_TILES == 12
    __builtin_memcpy(&b, mine, 16);
#else
    // the other half of the column is in lane ^ 16
    const bool upper = ares_tile_half() != 0;
    uint32_t w[8];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint32_t theirs = __shfl_xor_sync(0xffffffffu, mine[j], 16);
        const uint32_t first = upper ? theirs : mine[j], second = upper ? mine[j] : theirs;
#if ARES_HIP_TILES == 11
        w[2 * j] = (first & 0xffffu) | (second << 16);  // rows 4j (even lanes) and 4j + 1 (odd)
        w[2 * j + 1] = (first >> 16) | (second & 0xffff0000u);
#else
        w[j] = first;
        w[4 + j] = second;
#endif
    }
    __builtin_memcpy(&b, w, 32);
#endif
    return b;
}

// N products whose operands are in flight together: sum(n) += A_n b(n) for n = 0 .. N - 1, in
// turn. `at(n, row, piece)` is the address in shared memory of K 8 piece .. 8 piece + 7 of row
// `row` of A_n, a multiple of 16; `sum(n)` is a reference to an accumulator, which may be the same
// for several n; `b(n)` the lane's column of B, made or loaded there. Every lane of the wave has
// to come here. What follows does not begin before the last product.
template <int N, class Sum, class At, class B>
ARES_TILE_FN void ares_tile_products(const Sum& sum, const At& at, const B& b) {
#if ARES_HIP_TILES
    AresTileB rows[N], columns[N];
#pragma unroll
    for (int n = 0; n < N; ++n) {
        columns[n] = b(n);
        rows[n] = ares_tile_column_at([&](int piece) ARES_HIP_INLINE -> uint32_t {
            return at(n, ares_tile_column(), piece);
        });
    }
#pragma unroll
    for (int n = 0; n < N; ++n) {
#if ARES_HIP_TILES == 12
        sum(n) = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(rows[n], columns[n], sum(n));
#else
        sum(n) = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(rows[n], columns[n], sum(n));
#endif
    }
#pragma unroll
    for (int n = 0; n < N; ++n) ares_tile_fence(sum(n));
#else
    const int half = ares_tile_half();
#pragma unroll
    for (int n = 0; n < N; ++n) {
        const auto pb = __builtin_bit_cast(ares_tile_pairs, b(n));
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int row = ares_tile_row(i, half);
            const auto pa = __builtin_bit_cast(ares_tile_pairs, ares_tile_load16(at(n, row, 0), at(n, row, 1)));
            float dot = sum(n)[i];
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                dot = __builtin_amdgcn_fdot2(__builtin_bit_cast(ares_hip_h2, pa.of[k]),
                                             __builtin_bit_cast(ares_hip_h2, pb.of[k]), dot, false);
            }
            ares_tile_fence(dot);
            sum(n)[i] = dot;
        }
    }
#endif
}

// The 32-point Walsh-Hadamard transform (`rotate32` of attn_codec.cuh: the same stages, sums and
// differences in the same order, then the factor) of the 32 rows of two results, `lo` the
// values 0 to 15 of a group and `hi` 16 to 31, column by column.
ARES_TILE_FN void ares_tile_rotate32(AresTileC& lo, AresTileC& hi) {
    AresTileC* tile[2] = {&lo, &hi};
    const bool upper = ares_tile_half() != 0;
    constexpr int LANE_STAGE = ARES_HIP_TILES == 11 ? 0 : 3;  // the bit of the row that the lane's half is
#pragma unroll
    for (int stage = 0; stage < 4; ++stage) {
#pragma unroll
        for (int t = 0; t < 2; ++t) {
            AresTileC& c = *tile[t];
            if (stage == LANE_STAGE) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float mine = c[i], other = __shfl_xor_sync(0xffffffffu, mine, 16);
                    c[i] = upper ? __fsub_rn(other, mine) : __fadd_rn(mine, other);
                }
            } else {
                const int h = 1 << (stage - (LANE_STAGE == 0 ? 1 : 0));
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    if (i & h) continue;
                    const float a = c[i], b = c[i + h];
                    c[i] = __fadd_rn(a, b);
                    c[i + h] = __fsub_rn(a, b);
                }
            }
        }
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float a = lo[i], b = hi[i];
        lo[i] = __fmul_rn(__fadd_rn(a, b), __uint_as_float(0x3e3504f3u));
        hi[i] = __fmul_rn(__fsub_rn(a, b), __uint_as_float(0x3e3504f3u));
    }
}
