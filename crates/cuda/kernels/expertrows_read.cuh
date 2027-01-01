// The readers of an expert's weights for the products of expertrows_tile.cuh: where a lane finds the
// bytes of a sub-block of 32 values. What the bytes mean is the decoder's (mm_types.cuh,
// mm_types_more.cuh).
//
// The first many-row kernels load each field where it lies in global memory: a load of a warp touches
// 8 rows or more, a line each, for 1 to 16 bytes a lane, and the load unit takes the lines one after the
// other. Here the four lanes of a row load its bytes in 16-byte pieces, in the order they lie in, for a
// unit of 128 or 256 values at once: 8 loads a warp for a unit of IQ3_S in place of 72. The pieces wait in
// registers until the unit is due, go to shared memory, and the lanes read their fields there.
//
// A reader `ErRead<M>` of the decoder `M` has: Type, M; UNIT, the values of a row it takes at a time; SPAN,
// the bytes of the pieces that can hold a unit, and PITCH, from one row to the next in shared memory; and
// load(row, step, item), which is the decoder's own for a row in shared memory. A type's largest code is in
// ErCodes, for the kernels that make bytes of the weights.
#pragma once

#include "expertrows_mm.cuh"
#include "mm.cuh"

// The largest magnitude of a type's codes (the largest code where they are unsigned).
template <class M>
struct ErCodes;
template <> struct ErCodes<EngMmQ4K> { static constexpr float MOST = 15.0f; };
template <> struct ErCodes<EngMmQ5K> { static constexpr float MOST = 31.0f; };
template <> struct ErCodes<EngMmQ6K> { static constexpr float MOST = 32.0f; };
template <> struct ErCodes<EngMmQ3K> { static constexpr float MOST = 4.0f; };
template <> struct ErCodes<EngMmQ2K> { static constexpr float MOST = 3.0f; };
template <> struct ErCodes<EngMmQ80> { static constexpr float MOST = 128.0f; };
template <> struct ErCodes<EngMmIQ4XS> { static constexpr float MOST = 127.0f; };
template <> struct ErCodes<EngMmIQ4NL> { static constexpr float MOST = 127.0f; };
template <> struct ErCodes<EngMmIQ3XXS> { static constexpr float MOST = 62.0f; };
template <> struct ErCodes<EngMmIQ3S> { static constexpr float MOST = 15.0f; };
template <> struct ErCodes<EngMmIQ2XS> { static constexpr float MOST = 43.0f; };
template <> struct ErCodes<EngMmIQ2S> { static constexpr float MOST = 43.0f; };
template <> struct ErCodes<EngMmQ20> { static constexpr float MOST = 3.0f; };
template <> struct ErCodes<EngMmMXFP4> { static constexpr float MOST = 12.0f; };
template <> struct ErCodes<EngMmNVFP4> { static constexpr float MOST = 12.0f; };

// The decoders of two types that the tile kernels have in f16 alone, as codes.
//
// IQ2_XXS: d (2 s + 1) / 8 times a magnitude of the codebook and its sign.
struct ErMmIQ2XXS : EngMmErItem<ErIQ2XXS> {
    static __device__ __forceinline__ void decode(const Raw& r, uint32_t, uint32_t, const uint8_t* tab, AresMmDec& o) {
#pragma unroll
        for (int l = 0; l < 4; l++) {
            const uint2 g = reinterpret_cast<const uint2*>(tab)[(r.idx >> (8 * l)) & 0xFF];
            const uint32_t spread = ares_ksigns((r.aux >> (7 * l)) & 127) * 0x01010101u;
            o.w[2 * l] = static_cast<uint32_t>(ares_apply_sign4(g.x, ares_sign_mask4(spread, 0x08040201u)));
            o.w[2 * l + 1] = static_cast<uint32_t>(ares_apply_sign4(g.y, ares_sign_mask4(spread, 0x80402010u)));
        }
        o.sw[0] = o.sw[1] = static_cast<float>(2 * (r.aux >> 28) + 1) * ares_er_f16_at(r.d) * 0.125f;
        o.mw[0] = o.mw[1] = 0.0f;
    }
};
// IQ1_M: a scale of each half times b + 1/8 or b - 1/8, b of -1, 0 and 1: codes of 8 b + 1 or 8 b - 1.
struct ErMmIQ1M : EngMmErItem<ErIQ1M> {
    static __device__ __forceinline__ void decode(const Raw& r, uint32_t, uint32_t, const uint8_t* tab, AresMmDec& o) {
        const AresErScales s = ErIQ1M::scales(r, tab);
#pragma unroll
        for (int l = 0; l < 4; l++) {
            const uint32_t part = (r.qh >> (8 * (l >> 1))) & 0xFF;
            const uint2 g = reinterpret_cast<const uint2*>(tab)[((r.qs >> (8 * l)) & 0xFF) | ((part << (8 - 4 * (l & 1))) & 0x700)];
            const int delta = ((part >> (3 + 4 * (l & 1))) & 1u) ? static_cast<int>(0xFFFFFFFFu) : 0x01010101;
            o.w[2 * l] = static_cast<uint32_t>(__vadd4(static_cast<int>((g.x & 0x1F1F1F1Fu) << 3), delta));
            o.w[2 * l + 1] = static_cast<uint32_t>(__vadd4(static_cast<int>((g.y & 0x1F1F1F1Fu) << 3), delta));
        }
#pragma unroll
        for (int run = 0; run < 2; run++) {
            o.sw[run] = ares_er_f16_at(s.sc[run] & 0xFFFF) * 0.125f;
            o.mw[run] = 0.0f;
        }
    }
};
template <> struct ErCodes<ErMmIQ2XXS> { static constexpr float MOST = 43.0f; };
template <> struct ErCodes<ErMmIQ1M> { static constexpr float MOST = 9.0f; };

// Loads from shared memory.
static __device__ __forceinline__ uint32_t ares_sm_u32(uint32_t at) {
    uint32_t v;
    asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(at));
    return v;
}
static __device__ __forceinline__ uint32_t ares_sm_u16(const uint8_t* p) {
    uint16_t v;
    asm volatile("ld.shared.u16 %0, [%1];" : "=h"(v) : "r"(ares_er_smem_addr(p)));
    return v;
}
static __device__ __forceinline__ uint32_t ares_sm_u8(const uint8_t* p) {
    uint32_t v;
    asm volatile("ld.shared.u8 %0, [%1];" : "=r"(v) : "r"(ares_er_smem_addr(p)));
    return v;
}
// N words that may begin at any byte.
template <int N>
static __device__ __forceinline__ void ares_sm_words(const uint8_t* p, uint32_t (&out)[N]) {
    const uint32_t a = ares_er_smem_addr(p), base = a & ~3u, shift = (a & 3u) * 8;
    uint32_t w[N + 1];
#pragma unroll
    for (int i = 0; i <= N; i++) {
        w[i] = ares_sm_u32(base + 4 * i);
    }
#pragma unroll
    for (int i = 0; i < N; i++) {
        out[i] = __funnelshift_r(w[i], w[i + 1], shift);
    }
}

template <class M, uint32_t VALUES>
struct ErRoom {
    using Type = M;
    static constexpr uint32_t UNIT = VALUES;
    static constexpr uint32_t BYTES = UNIT / M::BLOCK_VALUES * M::BLOCK_BYTES;
    // Rows and blocks begin at any multiple of what divides both 16 and the bytes of a unit.
    static constexpr uint32_t STEP = BYTES % 16 == 0 ? 16 : BYTES % 8 == 0 ? 8 : BYTES % 4 == 0 ? 4 : BYTES % 2 == 0 ? 2 : 1;
    static constexpr uint32_t SPAN = (16 - STEP + BYTES + 15) / 16 * 16;
    // The eight rows a warp reads at a time are an odd multiple of 16 bytes apart: their words lie in
    // different banks.
    static constexpr uint32_t PITCH = (SPAN / 16 | 1) * 16;
};

template <class M>
struct ErRead;

template <>
struct ErRead<EngMmQ4K> : ErRoom<EngMmQ4K, 256> {
    static __device__ __forceinline__ EngMmQ4K::Raw load(const uint8_t* row, uint32_t step, uint32_t item) {
        const uint8_t* const blk = row + (step >> 2) * EngMmQ4K::BLOCK_BYTES;
        return {ares_er_lds128(blk), ares_er_lds128(blk + 16 + 32 * (step & 3) + 16 * item)};
    }
};

template <>
struct ErRead<EngMmQ5K> : ErRoom<EngMmQ5K, 256> {
    static __device__ __forceinline__ EngMmQ5K::Raw load(const uint8_t* row, uint32_t step, uint32_t item) {
        const uint8_t* const blk = row + (step >> 2) * EngMmQ5K::BLOCK_BYTES;
        return {ares_er_lds128(blk), ares_er_lds128(blk + 16 + 16 * item),
                ares_er_lds128(blk + 48 + 32 * (step & 3) + 16 * item)};
    }
};

template <>
struct ErRead<EngMmQ6K> : ErRoom<EngMmQ6K, 256> {
    static __device__ __forceinline__ EngMmQ6K::Raw load(const uint8_t* row, uint32_t step, uint32_t item) {
        const uint8_t* const blk = row + (step >> 2) * EngMmQ6K::BLOCK_BYTES;
        const uint32_t hh = (step >> 1) & 1, k = 2 * (step & 1) + item;
        EngMmQ6K::Raw r;
        ares_sm_words<8>(blk + 64 * hh + 32 * (k & 1), r.ql);
        ares_sm_words<8>(blk + 128 + 32 * hh, r.qh);
        r.scales = ares_sm_u16(blk + 192 + 8 * hh + 2 * k);
        r.d = ares_sm_u16(blk + 208);
        return r;
    }
};

template <>
struct ErRead<EngMmQ80> : ErRoom<EngMmQ80, 128> {
    static __device__ __forceinline__ EngMmQ80::Raw load(const uint8_t* row, uint32_t step, uint32_t item) {
        const uint8_t* const blk = row + (2 * step + item) * EngMmQ80::BLOCK_BYTES;
        EngMmQ80::Raw r;
        ares_sm_words<8>(blk + 2, r.q);
        r.d = ares_sm_u16(blk);
        return r;
    }
};

template <>
struct ErRead<EngMmIQ4XS> : ErRoom<EngMmIQ4XS, 256> {
    static __device__ __forceinline__ EngMmIQ4XS::Raw load(const uint8_t* row, uint32_t step, uint32_t item) {
        const uint8_t* const blk = row + (step >> 2) * EngMmIQ4XS::BLOCK_BYTES;
        const uint32_t ib = 2 * (step & 3) + item;
        uint32_t h[2], q[4];
#pragma unroll
        for (int i = 0; i < 2; i++) {
            h[i] = ares_sm_u32(ares_er_smem_addr(blk) + 4 * i);
        }
#pragma unroll
        for (int i = 0; i < 4; i++) {
            q[i] = ares_sm_u32(ares_er_smem_addr(blk) + 8 + 16 * ib + 4 * i);
        }
        return {make_uint2(h[0], h[1]), make_uint2(q[0], q[1]), make_uint2(q[2], q[3])};
    }
};

template <>
struct ErRead<EngMmIQ3XXS> : ErRoom<EngMmIQ3XXS, 256> {
    static __device__ __forceinline__ EngMmIQ3XXS::Raw load(const uint8_t* row, uint32_t step, uint32_t item) {
        const uint8_t* const blk = row + (step >> 2) * EngMmIQ3XXS::BLOCK_BYTES;
        const uint32_t ib = 2 * (step & 3) + item;
        uint32_t q[2], aux[1];
        ares_sm_words<2>(blk + 2 + 8 * ib, q);
        ares_sm_words<1>(blk + 66 + 4 * ib, aux);
        return {make_uint2(q[0], q[1]), aux[0], ares_sm_u16(blk)};
    }
};

template <>
struct ErRead<EngMmIQ3S> : ErRoom<EngMmIQ3S, 256> {
    static __device__ __forceinline__ EngMmIQ3S::Raw load(const uint8_t* row, uint32_t step, uint32_t item) {
        const uint8_t* const blk = row + (step >> 2) * EngMmIQ3S::BLOCK_BYTES;
        const uint32_t ib = 2 * (step & 3) + item;
        uint32_t q[2], signs[1];
        ares_sm_words<2>(blk + 2 + 8 * ib, q);
        ares_sm_words<1>(blk + 74 + 4 * ib, signs);
        return {make_uint2(q[0], q[1]), ares_sm_u8(blk + 66 + ib), signs[0], ares_sm_u8(blk + 106 + (ib >> 1)),
                ares_sm_u16(blk)};
    }
};

template <>
struct ErRead<EngMmIQ2S> : ErRoom<EngMmIQ2S, 256> {
    static __device__ __forceinline__ EngMmIQ2S::Raw load(const uint8_t* row, uint32_t step, uint32_t item) {
        const uint8_t* const blk = row + (step >> 2) * EngMmIQ2S::BLOCK_BYTES;
        const uint32_t ib = 2 * (step & 3) + item;
        uint32_t q[1], signs[1];
        ares_sm_words<1>(blk + 2 + 4 * ib, q);
        ares_sm_words<1>(blk + 34 + 4 * ib, signs);
        return {q[0], signs[0], ares_sm_u8(blk + 66 + ib), ares_sm_u8(blk + 74 + ib), ares_sm_u16(blk)};
    }
};

template <>
struct ErRead<EngMmIQ2XS> : ErRoom<EngMmIQ2XS, 256> {
    static __device__ __forceinline__ EngMmIQ2XS::Raw load(const uint8_t* row, uint32_t step, uint32_t item) {
        const uint8_t* const blk = row + (step >> 2) * EngMmIQ2XS::BLOCK_BYTES;
        const uint32_t ib = 2 * (step & 3) + item;
        uint32_t q[2];
        ares_sm_words<2>(blk + 2 + 8 * ib, q);
        return {make_uint2(q[0], q[1]), ares_sm_u8(blk + 66 + ib), ares_sm_u16(blk)};
    }
};

template <>
struct ErRead<EngMmQ20> : ErRoom<EngMmQ20, 128> {
    static __device__ __forceinline__ EngMmQ20::Raw load(const uint8_t* row, uint32_t step, uint32_t item) {
        const uint8_t* const blk = row + step * EngMmQ20::BLOCK_BYTES;
        uint32_t q[2];
        ares_sm_words<2>(blk + 2 + 8 * item, q);
        return {make_uint2(q[0], q[1]), ares_sm_u16(blk)};
    }
};

template <>
struct ErRead<ErMmIQ2XXS> : ErRoom<ErMmIQ2XXS, 256> {
    static __device__ __forceinline__ ErIQ2XXS::Raw load(const uint8_t* row, uint32_t step, uint32_t item) {
        const uint8_t* const blk = row + (step >> 2) * ErIQ2XXS::BLOCK_BYTES;
        uint32_t q[2];
        ares_sm_words<2>(blk + 2 + 8 * (2 * (step & 3) + item), q);
        return {q[0], q[1], ares_sm_u16(blk)};
    }
};

template <>
struct ErRead<ErMmIQ1M> : ErRoom<ErMmIQ1M, 256> {
    static __device__ __forceinline__ ErIQ1M::Raw load(const uint8_t* row, uint32_t step, uint32_t item) {
        const uint8_t* const blk = row + (step >> 2) * ErIQ1M::BLOCK_BYTES;
        const uint32_t ib = 2 * (step & 3) + item, at = ares_er_smem_addr(blk);
        return {ares_sm_u32(at + 4 * ib), ares_sm_u16(blk + 32 + 2 * ib), ib,
                make_uint2(ares_sm_u32(at + 48), ares_sm_u32(at + 52))};
    }
};
