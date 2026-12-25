// What the tile kernels (mm.cuh) and the kernels over the device layouts (mmr.cuh) do in another
// form on AMD's cards: the products of a wave in the cards' own order (products.cuh), the loads
// from LDS that feed them, and the outputs.
//
// A wave has MT tiles of 16 weight rows and NW tiles of 16 activation rows. Every lane reads its
// row of a tile straight from LDS; nothing passes from lane to lane but the scales of the
// activations, which `dpp8` hands to the sums inside the instruction that uses them.
#pragma once

#include "products.cuh"

// N words from an address that is a multiple of 2 only. Global loads need no alignment on RDNA
// (ROCm runs its cards in the unaligned mode, and clang compiles for it).
template <int N>
static __device__ __forceinline__ void ares_wave_ld_words_a2(const uint8_t* p, uint32_t (&out)[N]) {
    using Four = uint32_t __attribute__((ext_vector_type(4), aligned(2)));
    using One = uint32_t __attribute__((aligned(2)));
#pragma unroll
    for (int i = 0; i < N / 4; i++) {
        const Four v = *reinterpret_cast<const Four*>(p + 16 * i);
        out[4 * i] = v.x;
        out[4 * i + 1] = v.y;
        out[4 * i + 2] = v.z;
        out[4 * i + 3] = v.w;
    }
#pragma unroll
    for (int i = N / 4 * 4; i < N; i++) {
        out[i] = *reinterpret_cast<const One*>(p + 4 * i);
    }
}

// a * b + c of integers of at most 24 bits: the shifts tell the compiler, which drops them.
static __device__ __forceinline__ int ares_wave_mad24(int a, int b, int c) {
    return ((a << 8) >> 8) * ((b << 8) >> 8) + c;
}

template <int MT, int NW>
static __device__ __forceinline__ void ares_mm_wave_zero(AresWaveSums (&acc)[MT][NW]) {
#pragma unroll
    for (int mi = 0; mi < MT; mi++) {
#pragma unroll
        for (int ni = 0; ni < NW; ni++) {
            acc[mi][ni] = ares_wave_zero();
        }
    }
}

// The products of 16 values of K, f16: `a` and `b` are the addresses in LDS of the weight and of
// the activation tile at the slab, `row` and `col` the wave's first row of either.
template <int PITCH, int MT, int NW>
static __device__ __forceinline__ void ares_mm_wave_slab_f16(
    AresWaveSums (&acc)[MT][NW], uint32_t a, uint32_t b, uint32_t row, uint32_t col, uint32_t lane) {
    a += (row + ares_wave_col(lane)) * PITCH;
    b += (col + ares_wave_row(lane)) * PITCH;
    AresWaveF16 weights[MT];
#pragma unroll
    for (int mi = 0; mi < MT; mi++) {
        weights[mi] = ares_wave_load_f16(a + mi * 16 * PITCH, lane);
    }
#pragma unroll
    for (int ni = 0; ni < NW; ni++) {
        const AresWaveF16 acts = ares_wave_load_f16(b + ni * 16 * PITCH, lane);
#pragma unroll
        for (int mi = 0; mi < MT; mi++) {
            ares_wave_mul(acc[mi][ni], acts, weights[mi]);
        }
    }
}

// The products of a step of the int8 variant, 32 values of K at a time, with the scales of both
// sides (`asc`, `bsc`): the arithmetic of ares_mm_i8, where the formulas are.
template <class T, int I, int J, int PITCH, int SUBS, bool MAGIC, int MT, int NW>
static __device__ __forceinline__ void ares_mm_wave_step_i8(
    AresWaveSums (&acc)[MT][NW], uint32_t a, uint32_t b, uint32_t asc, uint32_t bsc, uint32_t row, uint32_t col, uint32_t lane) {
    constexpr int MAGIC_BITS = 0x4B400000;
    constexpr float MAGIC_F = 12582912.0f;
    a += (row + ares_wave_col(lane)) * PITCH;
    b += (col + ares_wave_row(lane)) * PITCH;
    asc += (row + ares_wave_col(lane)) * 8;
    // Lane l takes the scales of the row that sum l & 7 of its group of eight belongs to.
    bsc += (col + ares_wave_out(lane & 7, lane)) * 8;
#pragma unroll
    for (int sub = 0; sub < SUBS; sub++) {
        AresWaveI8 w0[MT], w1[MT];
        float sw[MT], mw[MT], offset[MT];
        int s0[MT], s1[MT];
#pragma unroll
        for (int mi = 0; mi < MT; mi++) {
            w0[mi] = ares_wave_load_i8(a + mi * 16 * PITCH + sub * 32, lane);
            w1[mi] = ares_wave_load_i8(a + mi * 16 * PITCH + sub * 32 + 16, lane);
            const uint2 e = ares_wave_lds8(asc + (sub * I + mi * 16) * 8);
            sw[mi] = __uint_as_float(e.x);
            mw[mi] = -__uint_as_float(e.y);
            offset[mi] = -MAGIC_F * sw[mi];
            s0[mi] = static_cast<int16_t>(e.y & 0xFFFF);
            s1[mi] = static_cast<int>(e.y) >> 16;
        }
#pragma unroll
        for (int ni = 0; ni < NW; ni++) {
            const AresWaveI8 q0 = ares_wave_load_i8(b + ni * 16 * PITCH + sub * 32, lane);
            const AresWaveI8 q1 = ares_wave_load_i8(b + ni * 16 * PITCH + sub * 32 + 16, lane);
            const uint2 e = ares_wave_lds8(bsc + (sub * J + ni * 16) * 8);
            const AresWaveSums dx = ares_wave_spread(__uint_as_float(e.x));
            const AresWaveSums sx = ares_wave_spread(__uint_as_float(e.y));
#pragma unroll
            for (int mi = 0; mi < MT; mi++) {
                AresWaveSums& sums = acc[mi][ni];
                AresWaveInts c;
                if constexpr (T::SPLIT16) {
                    // A scale for each 16 values, as integers: total = s0 c0 + s1 c1.
                    AresWaveInts c0 = ares_wave_ints(0), c1 = ares_wave_ints(0);
                    ares_wave_mul(c0, q0, w0[mi]);
                    ares_wave_mul(c1, q1, w1[mi]);
#pragma unroll
                    for (int e8 = 0; e8 < 8; e8++) {
                        c[e8] = ares_wave_mad24(c1[e8], s1[mi], ares_wave_mad24(c0[e8], s0[mi], MAGIC ? MAGIC_BITS : 0));
                    }
                } else {
                    c = ares_wave_ints(MAGIC ? MAGIC_BITS : 0);
                    ares_wave_mul(c, q0, w0[mi]);
                    ares_wave_mul(c, q1, w1[mi]);
                }
#pragma unroll
                for (int e8 = 0; e8 < 8; e8++) {
                    const int total = c[e8];
                    if (MAGIC) {
                        sums[e8] = fmaf(fmaf(__int_as_float(total), sw[mi], offset[mi]), dx[e8], sums[e8]);
                    } else {
                        sums[e8] = fmaf(static_cast<float>(total) * sw[mi], dx[e8], sums[e8]);
                    }
                    if (T::HAS_MIN) {
                        sums[e8] = fmaf(mw[mi], sx[e8], sums[e8]);
                    }
                }
                // Left alone the compiler moves these sums into the block after the products, and all
                // the integer sums of the step wait for them in registers.
                asm volatile("" : "+v"(sums));
            }
        }
    }
}

// y[activation row][weight row] = the sums, times the factor of the activation row where `scale`
// is given. A register of the sums goes to 16 neighbouring weight rows of two activation rows.
template <int MT, int NW>
static __device__ __forceinline__ void ares_mm_wave_store(
    const AresWaveSums (&acc)[MT][NW], float* y, uint32_t row0, uint32_t col0, uint32_t n_out, uint32_t n_batch,
    const float* scale, uint32_t lane, float by = 1.0f) {
#pragma unroll
    for (int ni = 0; ni < NW; ni++) {
#pragma unroll
        for (int e = 0; e < 8; e++) {
            const uint32_t c = col0 + ni * 16 + ares_wave_out(e, lane);
            if (c < n_batch) {
                const float factor = scale == nullptr ? 1.0f : scale[c] * by;
#pragma unroll
                for (int mi = 0; mi < MT; mi++) {
                    const uint32_t r = row0 + mi * 16 + ares_wave_col(lane);
                    if (r < n_out) {
                        y[static_cast<size_t>(c) * n_out + r] = scale == nullptr ? acc[mi][ni][e] : acc[mi][ni][e] * factor;
                    }
                }
            }
        }
    }
}
