// What a lane of an AMD wave holds of a matrix in the device layout (mmr_codes.cuh).
//
// The bytes of a tile are those of the layout NVIDIA's cards read, but for which lane finds which
// codes: a wave multiplies the tile as the 16 columns of its products (products.cuh), so lane l
// holds, of weight row l & 15 of the tile, the values 8 (l >> 4) to 8 (l >> 4) + 7 of each slab of
// 16, in four pairs i = 0..3 that lie in the lane's words as the registers a_i do in NVIDIA's
// (ares_repack_codes). One row a lane: one scale, and of a header only its own row's words. The
// headers lie as they do on NVIDIA's cards.
//
// Where a lane needs all 16 values of a slab (RDNA 3, and the dot products), the halves of the
// wave trade the weights they made: each code is read and made into a weight once. (The trade
// instead of a second decode is what Radiance measured to be faster on RDNA 3.5, in its MXFP4
// products; nothing here is its code.)
#pragma once

#include "mmr_wave.cuh"

// The pair (v, v) of the low (H = 0) or the high (H = 1) f16 of a word, as operands take it
// without an instruction.
template <int H>
static __device__ __forceinline__ ares_hip_h2 ares_wave_h2_dup(uint32_t v) {
    const ares_hip_h2 x = __builtin_bit_cast(ares_hip_h2, v);
    return __builtin_shufflevector(x, x, H, H);
}
// (1024 + b0, 1024 + b1) of two bytes, as f16.
static __device__ __forceinline__ uint32_t ares_wave_h2_bytes(uint32_t b0, uint32_t b1) {
    return 0x64006400u | b0 | b1 << 16;
}

// How a lane reads the header of its row `r` (0..15) of a tile and what S and C of a group are:
// `scale<j, kk>` gives the pair (S, C) of the group of slab kk of step j; C counts only for the
// types with a minimum (`Hdr::MIN`), whose weights are S * code + C; the others' are S * (code - OFFSET).
template <class Hdr>
struct AresWaveHdr;

template <>
struct AresWaveHdr<AresHdrK4> {
    const uint4* p;           // the row's header, super-block 0
    uint4 next;               // of the next super-block
    uint32_t sc[2], mn[2], dd;  // scales and minimums as bytes, (d, -dmin)
    __device__ __forceinline__ void open(const uint8_t* hdr, size_t, uint32_t tile, uint32_t n_in, uint32_t r, uint32_t sb) {
        p = reinterpret_cast<const uint4*>(hdr) + static_cast<size_t>(tile) * (n_in / 256) * 16 + r;
        next = __ldg(p + sb * 16);
    }
    __device__ __forceinline__ void super_block(uint32_t sb, uint32_t sb_end) {
        ares_mm_scales_k4(next, sc, mn);
        dd = next.x ^ 0x80000000u;
        if (sb + 1 < sb_end) {
            next = __ldg(p + (sb + 1) * 16);
        }
    }
    __device__ __forceinline__ void step(uint32_t, uint32_t) {}
    template <int j, int kk>
    __device__ __forceinline__ uint32_t scale() const {
        constexpr int at = 8 * (2 * (j & 1) + kk / 2);
        return ares_h2_mul(ares_h2_sub(ares_wave_h2_bytes((sc[j >> 1] >> at) & 0xFF, (mn[j >> 1] >> at) & 0xFF), 0x64006400u), dd);
    }
};

template <int SCALE_WORDS, int SCALE_AT, int D_AT, int SCALE_BIAS, int CODE_OFFSET, bool MIN_NIBBLE>
struct AresWaveHdr<AresHdrK16<SCALE_WORDS, SCALE_AT, D_AT, SCALE_BIAS, CODE_OFFSET, MIN_NIBBLE>> {
    using Hdr = AresHdrK16<SCALE_WORDS, SCALE_AT, D_AT, SCALE_BIAS, CODE_OFFSET, MIN_NIBBLE>;
    static constexpr int DW = Hdr::DW;
    const uint32_t* p;             // the scale words of the row, super-block 0
    const uint16_t* pd;            // its d (and dmin 2 further on)
    uint32_t nx[SCALE_WORDS], nd;  // of the next super-block; nd is (d, -dmin)
    uint32_t sc[4], dd;            // the 16 scale bytes, (d, -dmin)
    __device__ __forceinline__ void load(uint32_t sb) {
#pragma unroll
        for (int v = 0; v < SCALE_WORDS; v++) {
            nx[v] = __ldg(p + static_cast<size_t>(sb) * 16 * SCALE_WORDS + v);
        }
        const uint16_t* const q = pd + static_cast<size_t>(sb) * 16 * DW;
        nd = __ldg(q);
        if constexpr (MIN_NIBBLE) {
            nd |= (__ldg(q + 2) ^ 0x8000u) << 16;
        }
    }
    __device__ __forceinline__ void open(const uint8_t* hdr, size_t n_tiles, uint32_t tile, uint32_t n_in, uint32_t r, uint32_t sb) {
        const uint32_t n_sb = n_in / 256;
        const uint32_t* const base = reinterpret_cast<const uint32_t*>(hdr);
        p = base + (static_cast<size_t>(tile) * n_sb * 16 + r) * SCALE_WORDS;
        // Per row pair (r & 7, 8 more) a word of the two d, then one of the two dmin.
        pd = reinterpret_cast<const uint16_t*>(base + Hdr::scale_words(n_tiles, n_in) + (static_cast<size_t>(tile) * n_sb * 8 + (r & 7)) * DW) + (r >> 3);
        load(sb);
    }
    __device__ __forceinline__ void super_block(uint32_t sb, uint32_t sb_end) {
        if constexpr (SCALE_WORDS == 3) {
            // Q3_K's 12 bytes, as in AresHdrK16.
            const uint32_t a0 = nx[0], a1 = nx[1], t = nx[2];
            sc[0] = (a0 & 0x0F0F0F0Fu) | ((t & 0x03030303u) << 4);
            sc[1] = (a1 & 0x0F0F0F0Fu) | (((t >> 2) & 0x03030303u) << 4);
            sc[2] = ((a0 >> 4) & 0x0F0F0F0Fu) | (((t >> 4) & 0x03030303u) << 4);
            sc[3] = ((a1 >> 4) & 0x0F0F0F0Fu) | (((t >> 6) & 0x03030303u) << 4);
        } else {
#pragma unroll
            for (int v = 0; v < 4; v++) {
                sc[v] = nx[v];
            }
        }
        dd = nd;
        if (sb + 1 < sb_end) {
            load(sb + 1);
        }
    }
    __device__ __forceinline__ void step(uint32_t, uint32_t) {}
    template <int j, int kk>
    __device__ __forceinline__ uint32_t scale() const {
        const uint32_t b = (sc[j] >> (8 * kk)) & 0xFF;
        if constexpr (MIN_NIBBLE) {
            return ares_h2_mul(ares_h2_sub(ares_wave_h2_bytes(b & 15, b >> 4), 0x64006400u), dd);
        } else {
            return ares_h2_mul(ares_h2_sub(ares_wave_h2_bytes(b, 0), ares_h2_const(1024 + SCALE_BIAS)), dd);
        }
    }
};

template <int D_AT, int M_AT, int CODE_OFFSET>
struct AresWaveHdr<AresHdrB<D_AT, M_AT, CODE_OFFSET>> {
    static constexpr int MW = AresHdrB<D_AT, M_AT, CODE_OFFSET>::MW;
    const uint32_t* p;             // the words of row pair r & 7 of the tile, step 0
    uint32_t half;                 // which half of a word is the row's: a selector of bytes
    uint32_t nx[2 * MW], cur[2];   // the words of the next step; (S, C) of the two blocks of this one
    __device__ __forceinline__ void load(uint32_t step) {
        ares_ld_plane<2 * MW, false>(p + static_cast<size_t>(step) * 16 * MW, nx);
    }
    __device__ __forceinline__ void open(const uint8_t* hdr, size_t, uint32_t tile, uint32_t n_in, uint32_t r, uint32_t sb) {
        p = reinterpret_cast<const uint32_t*>(hdr) + (static_cast<size_t>(tile) * (n_in / 64) * 8 + (r & 7)) * 2 * MW;
        half = (r >> 3) != 0 ? 0x07060302u : 0x05040100u;
        load(4 * sb);
    }
    __device__ __forceinline__ void super_block(uint32_t, uint32_t) {}
    __device__ __forceinline__ void step(uint32_t step, uint32_t end_step) {
#pragma unroll
        for (int b = 0; b < 2; b++) {
            cur[b] = __builtin_amdgcn_perm(M_AT >= 0 ? nx[b * MW + MW - 1] : 0u, nx[b * MW], half);
        }
        if (step + 1 < end_step) {
            load(step + 1);
        }
    }
    template <int j, int kk>
    __device__ __forceinline__ uint32_t scale() const {
        return cur[kk / 2];
    }
};

template <>
struct AresWaveHdr<AresHdrX4> {
    const uint2* p;           // the row's header, super-block 0
    uint2 next;               // of the next super-block
    uint32_t sc[2], d;        // the 8 scales as bytes, d
    __device__ __forceinline__ void open(const uint8_t* hdr, size_t, uint32_t tile, uint32_t n_in, uint32_t r, uint32_t sb) {
        p = reinterpret_cast<const uint2*>(hdr) + static_cast<size_t>(tile) * (n_in / 256) * 16 + r;
        next = __ldg(p + sb * 16);
    }
    __device__ __forceinline__ void super_block(uint32_t sb, uint32_t sb_end) {
        const uint32_t hi = next.x >> 16, lo = next.y;
        sc[0] = AresHdrX4::spread4(lo & 0xFFFFu) | AresHdrX4::spread2(hi & 0xFFu);
        sc[1] = AresHdrX4::spread4(lo >> 16) | AresHdrX4::spread2(hi >> 8);
        d = next.x & 0xFFFFu;
        if (sb + 1 < sb_end) {
            next = __ldg(p + (sb + 1) * 16);
        }
    }
    __device__ __forceinline__ void step(uint32_t, uint32_t) {}
    template <int j, int kk>
    __device__ __forceinline__ uint32_t scale() const {
        constexpr int ib = 2 * j + kk / 2;
        const uint32_t b = (sc[ib / 4] >> (8 * (ib % 4))) & 0xFF;
        return ares_h2_mul(ares_h2_sub(ares_wave_h2_bytes(b, 0), ares_h2_const(1024 + 32)), d);
    }
};

// The layout of the type `P` for the kernels of hip/mmr_wave.cuh: the codes of the step in work
// and of the next in registers (step j of a super-block uses set j % 2, so none is ever moved).
template <class P>
struct AresWaveCodes {
    using H = typename P::Hdr;
    static constexpr int LW = P::LB, HW = P::HB, HN = HW > 0 ? HW : 1;

    struct Warp {
        const uint32_t* low;   // the lane's words of step 0 of the tile, in both planes
        const uint32_t* high;
        const uint8_t* hdr;
        size_t n_tiles;
        uint32_t tile, n_in, lane;
        uint32_t sb_end;       // the wave's part of K ends before this super-block
    };
    struct Tile {
        uint32_t lx[2][LW];
        uint32_t hx[2][HN];
        AresWaveHdr<H> h;
        uint32_t sc;           // (S, C) of the group in work
    };

    static __device__ __forceinline__ void open_warp(Warp& wp, const uint8_t* w, uint32_t n_out, uint32_t n_in, uint32_t tile, uint32_t lane) {
        wp.n_tiles = (n_out + 15) / 16;
        const uint32_t n_steps = n_in / 64;
        wp.tile = tile;
        wp.n_in = n_in;
        wp.lane = lane;
        wp.sb_end = n_in / 256;
        const size_t units = wp.n_tiles * n_steps * 32;
        const size_t at = static_cast<size_t>(tile) * n_steps * 32 + lane;
        const uint32_t* const base = reinterpret_cast<const uint32_t*>(w);
        wp.low = base + at * LW;
        wp.high = base + units * LW + at * HW;
        wp.hdr = w + units * (LW + HW) * 4;
    }

    static __device__ __forceinline__ void load(Tile& tl, const Warp& wp, uint32_t step, int set) {
        ares_ld_plane<LW, true>(wp.low + static_cast<size_t>(step) * 32 * LW, tl.lx[set]);
        if constexpr (HW > 0) {
            ares_ld_plane<HW, true>(wp.high + static_cast<size_t>(step) * 32 * HW, tl.hx[set]);
        }
    }

    static __device__ __forceinline__ void open(Tile& tl, const Warp& wp, uint32_t sb) {
        load(tl, wp, 4 * sb, 0);
        tl.h.open(wp.hdr, wp.n_tiles, wp.tile, wp.n_in, ares_wave_col(wp.lane), sb);
    }

    static __device__ __forceinline__ void super_block(Tile& tl, const Warp& wp, uint32_t sb) {
        tl.h.super_block(sb, wp.sb_end);
    }

    template <int j>
    static __device__ __forceinline__ void begin(Tile& tl, const Warp& wp, uint32_t step) {
        if (step + 1 < 4 * wp.sb_end) {
            load(tl, wp, step + 1, (j + 1) % 2);
        }
        tl.h.step(step, 4 * wp.sb_end);
    }

    // The f16 pair of two codes less the offset of the type, times the scale.
    static __device__ __forceinline__ uint32_t weight(uint32_t sc, uint32_t codes) {
        const ares_hip_h2 c = __builtin_bit_cast(ares_hip_h2, codes);
        if constexpr (H::MIN) {
            return __builtin_bit_cast(uint32_t, __builtin_elementwise_fma(c, ares_wave_h2_dup<0>(sc), ares_wave_h2_dup<1>(sc)));
        } else {
            return __builtin_bit_cast(uint32_t, c * ares_wave_h2_dup<0>(sc));
        }
    }

    template <int j, int kk>
    static __device__ __forceinline__ void fragment(Tile& tl, const Warp& wp, AresWaveF16& f) {
        constexpr int set = j % 2;
        if constexpr (kk % (H::GROUP / 16) == 0) {
            tl.sc = tl.h.template scale<j, kk>();
        }
        uint32_t own[4];
        if constexpr (P::TABLE) {
            // The 16 levels of IQ4_NL + 128, looked up as in AresFewCodes::fragment.
            const uint32_t t0 = 0x3F2D1801u, t1 = 0x766A5D4Fu, t2 = 0xA6998D81u, t3 = 0xF1D9C5B5u;
            const uint32_t w = tl.lx[set][kk], wo = w >> 16;
            const uint32_t even = __byte_perm(__byte_perm(t0, t1, w), __byte_perm(t2, t3, w), 0x3210u | ((w >> 1) & 0x4444u));
            const uint32_t odd = __byte_perm(__byte_perm(t0, t1, wo), __byte_perm(t2, t3, wo), 0x3210u | ((wo >> 1) & 0x4444u));
            constexpr uint32_t bias = ares_h2_const(1024 + H::OFFSET);
            // Pair i is (even byte i, odd byte i), each with 0x64 above it: 0x0c is a zero byte.
            own[0] = weight(tl.sc, ares_h2_sub(__builtin_amdgcn_perm(odd, even, 0x0C040C00u) | 0x64006400u, bias));
            own[1] = weight(tl.sc, ares_h2_sub(__builtin_amdgcn_perm(odd, even, 0x0C050C01u) | 0x64006400u, bias));
            own[2] = weight(tl.sc, ares_h2_sub(__builtin_amdgcn_perm(odd, even, 0x0C060C02u) | 0x64006400u, bias));
            own[3] = weight(tl.sc, ares_h2_sub(__builtin_amdgcn_perm(odd, even, 0x0C070C03u) | 0x64006400u, bias));
        } else {
            using Codes = AresFewCodes<P, 2>;
            own[0] = weight(tl.sc, Codes::template code_pair<kk, 0>(tl.lx[set], tl.hx[set]));
            own[1] = weight(tl.sc, Codes::template code_pair<kk, 1>(tl.lx[set], tl.hx[set]));
            own[2] = weight(tl.sc, Codes::template code_pair<kk, 2>(tl.lx[set], tl.hx[set]));
            own[3] = weight(tl.sc, Codes::template code_pair<kk, 3>(tl.lx[set], tl.hx[set]));
        }
#pragma unroll
        for (int i = 0; i < 4; i++) {
#if ARES_WAVE_K == 8
            f.w[i] = own[i];
#else
            const uint32_t other = ares_wave_other_half(own[i]);
            const bool upper = wp.lane >= 16;
            f.w[i] = upper ? other : own[i];
            f.w[4 + i] = upper ? own[i] : other;
#endif
        }
    }
};
