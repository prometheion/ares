// The routed experts of a decode step, streamed: the same two launches and the same results
// as ares_expert_gate_up / ares_expert_down (expert_ffn.cuh), for the weight types of the
// Qwen3.8-Flash-Next files, with the weights read the way the memory gives them fastest.
//
// Why another form
// ----------------
// An expert is small (Flash-Next: gate and up 640 rows of 2560 values, down 2560 rows of
// 640), its blocks are 2-byte aligned (82, 66, 18 bytes), and a step reads ten of them for a
// row. The kernels of expert_ffn.cuh reach a third of the bandwidth there (RTX 3060, one row:
// gate and up of IQ2_S 54 us, down of Q2_0 52 us for 10.5 and 4.6 MB): their lanes load 1 to
// 4 bytes from 2-byte aligned places, a warp of the down kernel takes 2 output rows (360 bytes
// of an expert) between its walks over the record, and the signs of the codebook types cost
// about ten integer instructions per four values (6.2 and 13 instructions per weight in all,
// with half the lanes idle in the down kernel). Here:
//
// - Each warp copies whole rows of an expert into a ring of stages in shared memory with
//   `cp.async` (16-byte pieces of the aligned envelope of the rows, kept out of L1) and
//   decodes them from there, a stage ahead of its work, so a warp has kilobytes on their way
//   to it and every byte comes from memory once in whole sectors.
// - A warp has one item: 32 hidden values of one expert (gate and up), or a tile of output
//   rows over all the experts of the record (down), so the walk over the record and the
//   reductions are paid once per item, not once per two rows.
// - The rows of the step that picked an expert are taken compactly: a group of one row runs
//   the code of one row, whatever the step's size (the kernels of expert_ffn.cuh issue the
//   loads and products of all their rows for every expert).
// - The codebook types take their signs from a table of 256 masks in shared memory (the
//   signed value is (g ^ mask) + (mask & 1) per byte: a magnitude is never 0, so no byte
//   carries), and Q2_0 as down multiplies its codes as they lie, four 2-bit fields of a word
//   at a time, against hidden values that the gate and up kernel stores in that order
//   (ares_hidden_position).
//
// What is computed is what expert_ffn.cuh computes: the same integer sums of the same codes
// and activations, the same quantization of the hidden values, a row's experts added in the
// order of the record. The float sums are taken in another order, so the bits differ from
// those kernels; a row has the same bits alone and in a batch, because every row's sums are
// formed alone (the compaction never mixes rows) in an order that depends on nothing but its
// own experts.
//
// The waits for a missing expert and the host share are those of expert_ffn.cuh: a warp's
// item waits for its expert's slot, a claimed group is left out and the down kernel adds the
// host's sums at the end.
#pragma once

#include "common.cuh"
#include "expert_layout.cuh"
#include "iq_tables.cuh"
#include "layer_math.cuh"
#include "mmvq.cuh"
#include "mmvq_q4_K.cuh"
#include "mmvq_kquants.cuh"
#include "mmvq_iquants.cuh"
#include "mmvq_more.cuh"

// Warps of a thread block of both kernels.
#define ARES_XS_WARPS 4

// Hidden values of an item of the gate and up kernel: one group of their quantization.
#define ARES_XS_ITEM_VALUES 32

// ---------------------------------------------------------------------------
// Copies into shared memory.

static __device__ __forceinline__ uint32_t ares_xs_smem(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

static __device__ __forceinline__ void ares_xs_copy16(uint32_t dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dst), "l"(src) : "memory");
}

static __device__ __forceinline__ void ares_xs_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
static __device__ __forceinline__ void ares_xs_wait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory");
}

// Copies `len` bytes from `src` (any alignment) into the stage at `dst` (16-byte aligned) as
// the 16-byte pieces that cover them, each lane of the warp taking every 32nd piece. Returns
// where in the stage the byte at `src` lands (src % 16). The pieces stay inside the
// allocation of `src` when it is a matrix of a slot: matrices start and slots end on
// multiples of 16 (src/experts.rs, ExpertShape).
static __device__ __forceinline__ uint32_t ares_xs_stage(uint8_t* dst, const uint8_t* src, uint32_t len, uint32_t lane) {
    const uintptr_t at = reinterpret_cast<uintptr_t>(src);
    const uint32_t lead = static_cast<uint32_t>(at & 15);
    const uint8_t* first = src - lead;
    const uint32_t pieces = (lead + len + 15) >> 4;
    const uint32_t to = ares_xs_smem(dst);
    for (uint32_t p = lane; p < pieces; p += 32) {
        ares_xs_copy16(to + 16 * p, first + 16 * static_cast<size_t>(p));
    }
    return lead;
}

// The bytes a stage needs for `len` bytes at any alignment, a multiple of 16.
static __host__ __device__ __forceinline__ uint32_t ares_xs_stage_bytes(uint32_t len) {
    return (len + 31) & ~15u;
}

// Words of shared memory at 2-byte aligned places.
static __device__ __forceinline__ uint32_t ares_xs_u16(const uint8_t* p) {
    return *reinterpret_cast<const uint16_t*>(p);
}

static __device__ __forceinline__ uint32_t ares_xs_u32_a2(const uint8_t* p) {
    return ares_xs_u16(p) | (ares_xs_u16(p + 2) << 16);
}

static __device__ __forceinline__ uint32_t ares_xs_u32(const uint8_t* p) {
    return *reinterpret_cast<const uint32_t*>(p);
}

static __device__ __forceinline__ float ares_xs_f16(uint32_t bits) {
    return __half2float(__ushort_as_half(static_cast<unsigned short>(bits)));
}

// A table of the codebook types' signs: entry s is the masks (0xFF where bit i of s is set,
// value i in byte i % 4 of word i / 4) of the eight values of a sign byte s, and the same
// masks and 0x01, which is what (g ^ mask) + (mask & 1) needs. `ksigns` makes the entry of a
// 7-bit index of IQ2_XXS (the eighth sign gives an even number of negative values).
static __device__ __forceinline__ void ares_xs_sign_table(uint8_t* dst, uint32_t entries, bool ksigns, uint32_t t, uint32_t n) {
    for (uint32_t s = t; s < entries; s += n) {
        const uint32_t bits = ksigns ? ares_ksigns(s) : s;
        uint4 m;
        m.x = __byte_perm(0u - (bits & 1u), 0u - ((bits >> 1) & 1u), 0x0040) |
              (__byte_perm(0u - ((bits >> 2) & 1u), 0u - ((bits >> 3) & 1u), 0x0040) << 16);
        m.y = __byte_perm(0u - ((bits >> 4) & 1u), 0u - ((bits >> 5) & 1u), 0x0040) |
              (__byte_perm(0u - ((bits >> 6) & 1u), 0u - ((bits >> 7) & 1u), 0x0040) << 16);
        m.z = m.x & 0x01010101u;
        m.w = m.y & 0x01010101u;
        reinterpret_cast<uint4*>(dst)[s] = m;
    }
}

// Four magnitudes with the signs of `mask` (bytes 0 or 0xFF), `one` = mask & 0x01010101.
static __device__ __forceinline__ int ares_xs_signed(uint32_t magnitudes, uint32_t mask, uint32_t one) {
    return static_cast<int>((magnitudes ^ mask) + one);
}

// Copies a codebook from global into shared memory, 16 bytes a thread at a time.
static __device__ __forceinline__ void ares_xs_copy_table(uint8_t* dst, const void* src, uint32_t bytes, uint32_t t, uint32_t n) {
    const uint32_t to = ares_xs_smem(dst);
    for (uint32_t i = 16 * t; i < bytes; i += 16 * n) {
        ares_xs_copy16(to + i, static_cast<const uint8_t*>(src) + i);
    }
}

// ---------------------------------------------------------------------------
// The weight types. A type `S` provides:
//   using T                     the decode trait of mmvq*.cuh whose W, A, load_a and dot_acc
//                               it uses (the same integer products as expert_ffn.cuh)
//   TABLE_BYTES, init(tab, t, n)  its tables in shared memory (cp.async or stores; both
//                               are complete after the kernel's wait and barrier)
//   W load(blk, slot, tab)     T::load_w from a block in shared memory
// A unit of a row is one slot of one block: T::LANES units a block.

// IQ2_S: the codebook of 1024 entries and the sign table.
struct XsIQ2S {
    using T = EngIQ2S;
    static constexpr uint32_t GRID_BYTES = 1024 * 8;
    static constexpr uint32_t TABLE_BYTES = GRID_BYTES + 256 * 16;
    static __device__ __forceinline__ void init(uint8_t* tab, uint32_t t, uint32_t n) {
        ares_xs_copy_table(tab, ares_iq2s_grid, GRID_BYTES, t, n);
        ares_xs_sign_table(tab + GRID_BYTES, 256, false, t, n);
    }
    static __device__ __forceinline__ T::W load(const uint8_t* blk, uint32_t ib, const uint8_t* tab) {
        const uint2* grid = reinterpret_cast<const uint2*>(tab);
        const uint4* signs = reinterpret_cast<const uint4*>(tab + GRID_BYTES);
        const uint32_t qs = ares_xs_u32_a2(blk + 2 + 4 * ib);
        const uint32_t sg = ares_xs_u32_a2(blk + 34 + 4 * ib);
        const uint32_t qh = blk[66 + ib];
        const uint32_t sc = blk[74 + ib];
        T::W w;
#pragma unroll
        for (int l = 0; l < 4; l++) {
            const uint32_t idx = ((qs >> (8 * l)) & 0xFF) | ((qh << (8 - 2 * l)) & 0x300);
            const uint2 g = grid[idx];
            const uint4 m = signs[(sg >> (8 * l)) & 0xFF];
            w.w[2 * l] = ares_xs_signed(g.x, m.x, m.z);
            w.w[2 * l + 1] = ares_xs_signed(g.y, m.y, m.w);
        }
        w.scale2[0] = static_cast<int>(2 * (sc & 0xF) + 1);
        w.scale2[1] = static_cast<int>(2 * (sc >> 4) + 1);
        w.d = ares_xs_f16(ares_xs_u16(blk));
        return w;
    }
};

// IQ2_XXS: the codebook of 256 entries and the sign table of the 7-bit indices.
struct XsIQ2XXS {
    using T = EngIQ2XXS;
    static constexpr uint32_t GRID_BYTES = 256 * 8;
    static constexpr uint32_t TABLE_BYTES = GRID_BYTES + 128 * 16;
    static __device__ __forceinline__ void init(uint8_t* tab, uint32_t t, uint32_t n) {
        ares_xs_copy_table(tab, ares_iq2xxs_grid, GRID_BYTES, t, n);
        ares_xs_sign_table(tab + GRID_BYTES, 128, true, t, n);
    }
    static __device__ __forceinline__ T::W load(const uint8_t* blk, uint32_t ib, const uint8_t* tab) {
        const uint2* grid = reinterpret_cast<const uint2*>(tab);
        const uint4* signs = reinterpret_cast<const uint4*>(tab + GRID_BYTES);
        const uint32_t idx = ares_xs_u32_a2(blk + 2 + 8 * ib);
        const uint32_t aux = ares_xs_u32_a2(blk + 6 + 8 * ib);
        T::W w;
#pragma unroll
        for (int l = 0; l < 4; l++) {
            const uint2 g = grid[(idx >> (8 * l)) & 0xFF];
            const uint4 m = signs[(aux >> (7 * l)) & 127];
            w.w[2 * l] = ares_xs_signed(g.x, m.x, m.z);
            w.w[2 * l + 1] = ares_xs_signed(g.y, m.y, m.w);
        }
        w.scale2[0] = static_cast<int>(2 * (aux >> 28) + 1);
        w.scale2[1] = w.scale2[0];
        w.d = ares_xs_f16(ares_xs_u16(blk));
        return w;
    }
};

// IQ1_M: the codebook of 2048 entries; blocks are 8-byte aligned.
struct XsIQ1M {
    using T = EngIQ1M;
    static constexpr uint32_t TABLE_BYTES = 2048 * 8;
    static __device__ __forceinline__ void init(uint8_t* tab, uint32_t t, uint32_t n) {
        ares_xs_copy_table(tab, ares_iq1s_grid, TABLE_BYTES, t, n);
    }
    static __device__ __forceinline__ T::W load(const uint8_t* blk, uint32_t ib, const uint8_t* tab) {
        const uint2* grid = reinterpret_cast<const uint2*>(tab);
        const uint32_t qs = ares_xs_u32(blk + 4 * ib);
        const uint32_t qh = ares_xs_u16(blk + 32 + 2 * ib);
        const uint2 sc = *reinterpret_cast<const uint2*>(blk + 48);
        const uint32_t sc0 = sc.x & 0xFFFF, sc1 = sc.x >> 16, sc2 = sc.y & 0xFFFF, sc3 = sc.y >> 16;
        const uint32_t d16 = (sc0 >> 12) | ((sc1 >> 8) & 0x00F0) | ((sc2 >> 4) & 0x0F00) | (sc3 & 0xF000);
        const float d = ares_xs_f16(d16);
        const uint32_t word = ((ib >> 2) ? sc.y : sc.x) >> (16 * ((ib >> 1) & 1));
        const uint32_t shift = 6 * (ib & 1);
        const float dl[2] = {d * static_cast<float>(2 * ((word >> shift) & 7) + 1),
                             d * static_cast<float>(2 * ((word >> (shift + 3)) & 7) + 1)};
        const uint32_t h0 = qh & 0xFF, h1 = qh >> 8;
        const uint32_t high[4] = {(h0 << 8) & 0x700, (h0 << 4) & 0x700, (h1 << 8) & 0x700, (h1 << 4) & 0x700};
        const bool neg[4] = {(h0 & 0x08) != 0, (h0 & 0x80) != 0, (h1 & 0x08) != 0, (h1 & 0x80) != 0};
        T::W w;
#pragma unroll
        for (int l = 0; l < 4; l++) {
            const uint2 g = grid[((qs >> (8 * l)) & 0xFF) | high[l]];
            w.w[2 * l] = static_cast<int>(g.x);
            w.w[2 * l + 1] = static_cast<int>(g.y);
            w.scale[l] = dl[l >> 1];
            w.delta[l] = neg[l] ? -0.125f : 0.125f;
        }
        return w;
    }
};

// The scales and minimums of the sub-blocks 2 j and 2 j + 1 of a Q4_K or Q5_K block from
// the words of its header: see EngQ4K::load_w.
static __device__ __forceinline__ void ares_xs_k4_scales(const uint4& hdr, uint32_t j, float d_hi_factor, float& d_lo, float& d_hi, float& m_lo, float& m_hi) {
    const uint32_t sh = 16 * (j & 1);
    const uint32_t t0 = (hdr.y >> sh) & 0xFFFF;
    const uint32_t t1 = (hdr.z >> sh) & 0xFFFF;
    const uint32_t t2 = (hdr.w >> sh) & 0xFFFF;
    const uint32_t hi = 0u - (j >> 1);
    const uint32_t sc = ((t0 & 0x3F3F) & ~hi) | (((t2 & 0x0F0F) | ((t0 & 0xC0C0) >> 2)) & hi);
    const uint32_t mn = ((t1 & 0x3F3F) & ~hi) | ((((t2 >> 4) & 0x0F0F) | ((t1 & 0xC0C0) >> 2)) & hi);
    const float d = ares_xs_f16(hdr.x);
    const float dmin = ares_xs_f16(hdr.x >> 16);
    d_lo = d * static_cast<float>(sc & 0xFF);
    d_hi = d * static_cast<float>(sc >> 8) * d_hi_factor;
    m_lo = 0.5f * dmin * static_cast<float>(mn & 0xFF);
    m_hi = 0.5f * dmin * static_cast<float>(mn >> 8);
}

// Q4_K: blocks of 144 bytes, 16-byte aligned in a row of whole blocks.
struct XsQ4K {
    using T = EngQ4K;
    static constexpr uint32_t TABLE_BYTES = 0;
    static __device__ __forceinline__ void init(uint8_t*, uint32_t, uint32_t) {}
    static __device__ __forceinline__ T::W load(const uint8_t* blk, uint32_t slot, const uint8_t*) {
        const uint32_t j = slot >> 1;
        const uint32_t h = slot & 1;
        const uint4 hdr = *reinterpret_cast<const uint4*>(blk);
        const uint4 qs = *reinterpret_cast<const uint4*>(blk + 16 + 32 * j + 16 * h);
        T::W w;
        w.lo[0] = qs.x & 0x0F0F0F0Fu;
        w.lo[1] = qs.y & 0x0F0F0F0Fu;
        w.lo[2] = qs.z & 0x0F0F0F0Fu;
        w.lo[3] = qs.w & 0x0F0F0F0Fu;
        w.hi[0] = qs.x & 0xF0F0F0F0u;
        w.hi[1] = qs.y & 0xF0F0F0F0u;
        w.hi[2] = qs.z & 0xF0F0F0F0u;
        w.hi[3] = qs.w & 0xF0F0F0F0u;
        ares_xs_k4_scales(hdr, j, 1.0f / 16.0f, w.d_lo, w.d_hi, w.m_lo, w.m_hi);
        return w;
    }
};

// Q5_K: blocks of 176 bytes, 16-byte aligned in a row of whole blocks.
struct XsQ5K {
    using T = EngQ5K;
    static constexpr uint32_t TABLE_BYTES = 0;
    static __device__ __forceinline__ void init(uint8_t*, uint32_t, uint32_t) {}
    static __device__ __forceinline__ T::W load(const uint8_t* blk, uint32_t slot, const uint8_t*) {
        const uint32_t j = slot >> 1;
        const uint32_t h = slot & 1;
        const uint4 hdr = *reinterpret_cast<const uint4*>(blk);
        const uint4 qh = *reinterpret_cast<const uint4*>(blk + 16 + 16 * h);
        const uint4 qs = *reinterpret_cast<const uint4*>(blk + 48 + 32 * j + 16 * h);
        T::W w;
        const uint32_t qhw[4] = {qh.x, qh.y, qh.z, qh.w};
        const uint32_t qsw[4] = {qs.x, qs.y, qs.z, qs.w};
#pragma unroll
        for (int i = 0; i < 4; i++) {
            w.lo[i] = (qsw[i] & 0x0F0F0F0Fu) | (((qhw[i] >> (2 * j)) & 0x01010101u) << 4);
            w.hi[i] = ((qsw[i] >> 4) & 0x0F0F0F0Fu) | (((qhw[i] >> (2 * j + 1)) & 0x01010101u) << 4);
        }
        ares_xs_k4_scales(hdr, j, 1.0f, w.d_lo, w.d_hi, w.m_lo, w.m_hi);
        return w;
    }
};

// Q5_1: blocks of 24 bytes, 8-byte aligned.
struct XsQ51 {
    using T = EngQ51;
    static constexpr uint32_t TABLE_BYTES = 0;
    static __device__ __forceinline__ void init(uint8_t*, uint32_t, uint32_t) {}
    static __device__ __forceinline__ T::W load(const uint8_t* blk, uint32_t s, const uint8_t*) {
        const uint32_t dm = ares_xs_u32(blk);
        const uint32_t qh = ares_xs_u32(blk + 4);
        const uint2 q = *reinterpret_cast<const uint2*>(blk + 8 + 8 * s);
        T::W w;
        w.d = ares_f16_lo(dm);
        w.m = 0.5f * ares_f16_hi(dm);
        const uint32_t word[2] = {q.x, q.y};
#pragma unroll
        for (int i = 0; i < 2; i++) {
            w.lo[i] = (word[i] & 0x0F0F0F0Fu) | (ares_spread_bits4((qh >> (8 * s + 4 * i)) & 0xF) << 4);
            w.hi[i] = ((word[i] >> 4) & 0x0F0F0F0Fu) | (ares_spread_bits4((qh >> (16 + 8 * s + 4 * i)) & 0xF) << 4);
        }
        return w;
    }
};

// Q8_0: blocks of 34 bytes, 2-byte aligned.
struct XsQ80 {
    using T = EngQ80;
    static constexpr uint32_t TABLE_BYTES = 0;
    static __device__ __forceinline__ void init(uint8_t*, uint32_t, uint32_t) {}
    static __device__ __forceinline__ T::W load(const uint8_t* blk, uint32_t s, const uint8_t*) {
        T::W w;
#pragma unroll
        for (int i = 0; i < 4; i++) {
            w.q[i] = ares_xs_u32_a2(blk + 2 + 16 * s + 4 * i);
        }
        w.d = ares_xs_f16(ares_xs_u16(blk));
        return w;
    }
};

// Q2_0 as down: a unit is half a block, 32 values (blocks of 64 in 18 bytes, 2-byte aligned):
// its two words of codes taken as they lie. Field c of every byte of word i is value
// 16 i + 4 m + c (byte m), which is word c of the hidden values' half i in the order of
// ares_hidden_position. value = d * (code - 1); the -1 multiplies the sum of the hidden
// values of the unit, which their scale carries.
struct XsQ20 {
    static constexpr int BLOCK_VALUES = 64;
    static constexpr int BLOCK_BYTES = 18;
    static constexpr int LANES = 2;
    static constexpr uint32_t TABLE_BYTES = 0;
    static __device__ __forceinline__ void init(uint8_t*, uint32_t, uint32_t) {}

    struct W {
        uint32_t f[8];  // field c of word i of the unit's codes in f[4 i + c], a code a byte
        float d;
    };
    struct A {
        uint4 q[2];  // the unit's 32 hidden values, 16 a half
        float2 ds;   // their (d, s)
    };

    static __device__ __forceinline__ W load(const uint8_t* blk, uint32_t slot, const uint8_t*) {
        W w;
#pragma unroll
        for (int i = 0; i < 2; i++) {
            const uint32_t word = ares_xs_u32_a2(blk + 2 + 8 * slot + 4 * i);
#pragma unroll
            for (int c = 0; c < 4; c++) {
                w.f[4 * i + c] = (word >> (2 * c)) & 0x03030303u;
            }
        }
        w.d = ares_xs_f16(ares_xs_u16(blk));
        return w;
    }

    // q: the block's 64 hidden values, ds: its two (d, s) pairs.
    static __device__ __forceinline__ A load_a(const int8_t* q, const float2* ds, uint32_t slot) {
        A a;
        a.q[0] = ares_ld_act_v4(q + 32 * slot);
        a.q[1] = ares_ld_act_v4(q + 32 * slot + 16);
        a.ds = ds[slot];
        return a;
    }

    static __device__ __forceinline__ void dot_acc(float& acc, const W& w, const A& a) {
        int t = 0;
#pragma unroll
        for (int i = 0; i < 2; i++) {
            // Value 16 i + 4 m + c lies in byte m of w.f[4 i + c]; its hidden value in byte m
            // of word c of the half i.
            t = ares_dp4a_us(w.f[4 * i + 0], static_cast<int>(a.q[i].x), t);
            t = ares_dp4a_us(w.f[4 * i + 1], static_cast<int>(a.q[i].y), t);
            t = ares_dp4a_us(w.f[4 * i + 2], static_cast<int>(a.q[i].z), t);
            t = ares_dp4a_us(w.f[4 * i + 3], static_cast<int>(a.q[i].w), t);
        }
        acc = fmaf(static_cast<float>(t), w.d * a.ds.x, acc);
        acc = fmaf(-w.d, a.ds.y, acc);
    }
};

// The trait whose activations and products a stream type uses: its own for XsQ20.
template <class S, class = void>
struct AresXsTrait {
    using type = typename S::T;
};
template <class S>
struct AresXsTrait<S, std::void_t<typename S::A>> {
    using type = S;
};

// ---------------------------------------------------------------------------
// Rows of a group, compactly: the rows of the step that picked an expert, in their order.

struct AresXsRows {
    uint32_t row[ARES_MAX_BATCH];  // the j-th row of the step in the group's mask
    uint32_t count;
};

template <int NB>
static __device__ __forceinline__ AresXsRows ares_xs_rows(uint32_t mask) {
    AresXsRows r;
    r.count = __popc(mask);
    uint32_t m = mask;
#pragma unroll
    for (int j = 0; j < NB; j++) {
        r.row[j] = m != 0 ? static_cast<uint32_t>(__ffs(m) - 1) : 0;
        m &= m - 1;
    }
    return r;
}

template <int STAGES>
static __device__ __forceinline__ void ares_xs_wait_stage() {
    ares_xs_wait<STAGES - 1>();
}

// ---------------------------------------------------------------------------
// Gate and up.
//
// Grid: groups * (n_ff / 32) blocks of ARES_XS_WARPS warps. Block x is group x / (n_ff / 32)
// of the record and its hidden values 32 * (x % (n_ff / 32)) .. + 31; warp w takes 8 of them,
// 8 w .. 8 w + 7, in stages of R rows of gate and the same rows of up. A stage's lanes take a
// row each, 32 / (2 R) lanes a row, and of each row every that many-th unit. Dynamic shared
// memory: ARES_XS_WARPS * STAGES * 2 * ares_xs_stage_bytes(R * row_bytes) bytes.
//
// Arguments as ares_expert_gate_up (order: ares_hidden_position).

// Hidden values of a warp of the gate and up kernel.
#define ARES_XS_WARP_VALUES (ARES_XS_ITEM_VALUES / ARES_XS_WARPS)

// The products of a warp's stages for RB (or fewer) rows of the step: lane q R + r (r < R)
// gets silu(gate) * up of the warp's hidden value q R + r for each of the rows.
template <class S, int R, int STAGES, int RB>
static __device__ __forceinline__ void ares_xs_gate_up_rows(
    const uint8_t* gate, const uint8_t* up, uint8_t* ring, uint32_t stage_bytes, uint32_t row_bytes,
    const int8_t* aq, const float2* ad, const AresXsRows& sel, const uint8_t* tab, uint32_t n_in,
    uint32_t lane, float (&hidden)[RB]) {
    using T = typename AresXsTrait<S>::type;
    constexpr uint32_t BV = T::BLOCK_VALUES;
    constexpr uint32_t BUNDLES = ARES_XS_WARP_VALUES / R;
    constexpr uint32_t PER_ROW = 32 / (2 * R);
    static_assert(ARES_XS_WARP_VALUES % R == 0 && PER_ROW >= 1, "whole stages of whole rows");
    const uint32_t units = n_in / BV * T::LANES;
    const uint32_t n_sub = n_in >> 5;
    const uint32_t my_row = lane / PER_ROW;  // 0 .. 2 R - 1: gate rows, then up rows
    const uint32_t first_unit = lane % PER_ROW;
    const bool is_up = my_row >= R;
    const uint8_t* src = is_up ? up : gate;
    // Gate and up rows are 4-byte aligned in their slot: where row r of a stage lands is the
    // same for every stage up to its 16-byte lead.
    const uint32_t span = R * row_bytes;

    const int8_t* aqr[RB];
    const float2* adr[RB];
#pragma unroll
    for (int j = 0; j < RB; j++) {
        aqr[j] = aq + static_cast<size_t>(sel.row[j]) * n_in;
        adr[j] = ad + static_cast<size_t>(sel.row[j]) * n_sub;
        hidden[j] = 0.0f;
    }

    const auto issue = [&](uint32_t q) {
        uint8_t* stage = ring + (q % STAGES) * stage_bytes;
        const size_t at = static_cast<size_t>(q) * span;
        ares_xs_stage(stage, gate + at, span, lane);
        ares_xs_stage(stage + stage_bytes / 2, up + at, span, lane);
    };
#pragma unroll
    for (uint32_t s = 0; s + 1 < STAGES; s++) {
        if (s < BUNDLES) {
            issue(s);
        }
        ares_xs_commit();
    }
#pragma unroll 1
    for (uint32_t q = 0; q < BUNDLES; q++) {
        if (q + STAGES - 1 < BUNDLES) {
            issue(q + STAGES - 1);
        }
        ares_xs_commit();
        ares_xs_wait_stage<STAGES>();
        __syncwarp();
        const size_t at = static_cast<size_t>(q) * span;
        const uint32_t lead = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(src + at) & 15);
        const uint8_t* row = ring + (q % STAGES) * stage_bytes + (is_up ? stage_bytes / 2 : 0) + lead +
                             (my_row - (is_up ? R : 0)) * row_bytes;
        float acc[RB];
#pragma unroll
        for (int j = 0; j < RB; j++) {
            acc[j] = 0.0f;
        }
#pragma unroll 2
        for (uint32_t u = first_unit; u < units; u += PER_ROW) {
            const uint32_t kb = u / T::LANES;
            const uint32_t slot = u % T::LANES;
            const typename T::W w = S::load(row + static_cast<size_t>(kb) * T::BLOCK_BYTES, slot, tab);
#pragma unroll
            for (int j = 0; j < RB; j++) {
                if (j < static_cast<int>(sel.count)) {
                    const typename T::A a = T::load_a(aqr[j] + static_cast<size_t>(kb) * BV,
                                                      adr[j] + static_cast<size_t>(kb) * (BV / 32), slot);
                    T::dot_acc(acc[j], w, a);
                }
            }
        }
        __syncwarp();
#pragma unroll
        for (int j = 0; j < RB; j++) {
            float v = acc[j];
#pragma unroll
            for (uint32_t off = 1; off < PER_ROW; off <<= 1) {
                v += __shfl_xor_sync(0xffffffffu, v, off);
            }
#pragma unroll
            for (uint32_t r = 0; r < R; r++) {
                const float g = __shfl_sync(0xffffffffu, v, r * PER_ROW);
                const float u = __shfl_sync(0xffffffffu, v, (R + r) * PER_ROW);
                if (lane == q * R + r) {
                    hidden[j] = ares_silu(g) * u;
                }
            }
        }
    }
}

template <class S, int NB, int R, int STAGES>
static __device__ __forceinline__ void ares_xs_gate_up(
    const uint8_t* __restrict__ pool, uint64_t stride, uint32_t up_offset, const int32_t* slot_of,
    const uint8_t* __restrict__ record, const int8_t* __restrict__ aq, int8_t* __restrict__ hq,
    float2* __restrict__ hds, const AresHostShare* host, uint32_t n_in, uint32_t n_ff, uint32_t n_rows,
    uint32_t k, uint32_t order) {
    using T = typename AresXsTrait<S>::type;
    __shared__ __align__(16) uint8_t tab[S::TABLE_BYTES > 0 ? S::TABLE_BYTES : 16];
    __shared__ float hidden_of[NB][ARES_XS_ITEM_VALUES];
    __shared__ int32_t slot_found;
    extern __shared__ __align__(16) uint8_t ares_xs_dynamic[];

    const uint32_t tiles = n_ff / ARES_XS_ITEM_VALUES;
    const uint32_t g = blockIdx.x / tiles;
    const uint32_t tile = blockIdx.x % tiles;
    if (g >= ares_route_header(record)->n_groups) {
        return;
    }
    const AresExpertGroup* group = ares_route_groups(record, n_rows * k) + g;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31;

    if (threadIdx.x == 0) {
        // The expert's slot, waited for if it is still on its way, until it has one or the
        // host says that it computes the expert (as ares_expert_gate_up).
        const volatile int32_t* entry = reinterpret_cast<const volatile int32_t*>(&slot_of[group->expert]);
        int32_t slot = *entry;
        if (slot < 0) {
            const uint32_t token = ares_route_header(record)->token + 1u;
            const volatile uint32_t* claim =
                host != nullptr ? reinterpret_cast<const volatile uint32_t*>(&host->claim[g]) : nullptr;
            uint32_t polls = 0;
            while (slot < 0 && ++polls != ARES_EXPERT_MAX_POLLS) {
                if (claim != nullptr && *claim == token) {
                    slot = ARES_EXPERT_ON_HOST;
                    break;
                }
                slot = *entry;
            }
        }
        slot_found = slot;
    }
    if (S::TABLE_BYTES > 0) {
        S::init(tab, threadIdx.x, ARES_XS_WARPS * 32);
        ares_xs_commit();
        ares_xs_wait<0>();
    }
    __syncthreads();
    const int32_t slot = slot_found;
    if (slot == ARES_EXPERT_ON_HOST) {
        // The host computes this expert: nothing of it is needed here.
        return;
    }

    const AresXsRows sel = ares_xs_rows<NB>(group->rows);
    if (slot >= 0) {
        const uint32_t row_bytes = n_in / T::BLOCK_VALUES * T::BLOCK_BYTES;
        const uint32_t stage_bytes = 2 * ares_xs_stage_bytes(R * row_bytes);
        uint8_t* ring = ares_xs_dynamic + warp * STAGES * stage_bytes;
        const size_t first = static_cast<size_t>(ARES_XS_ITEM_VALUES * tile + ARES_XS_WARP_VALUES * warp) * row_bytes;
        const uint8_t* gate = pool + static_cast<size_t>(slot) * stride + first;
        const uint8_t* up = gate + up_offset;
        const float2* ad = reinterpret_cast<const float2*>(aq + ares_act_ds_offset(static_cast<size_t>(n_rows) * n_in));
        // The rows of the group by their number: a group of one row runs the code of one row.
        if (sel.count <= 1 || NB == 1) {
            float h[1];
            ares_xs_gate_up_rows<S, R, STAGES, 1>(gate, up, ring, stage_bytes, row_bytes, aq, ad, sel, tab, n_in, lane, h);
            if (lane < ARES_XS_WARP_VALUES) {
                hidden_of[0][ARES_XS_WARP_VALUES * warp + lane] = h[0];
            }
        } else if (sel.count <= 2 || NB == 2) {
            constexpr int RB = NB < 2 ? NB : 2;
            float h[RB];
            ares_xs_gate_up_rows<S, R, STAGES, RB>(gate, up, ring, stage_bytes, row_bytes, aq, ad, sel, tab, n_in, lane, h);
#pragma unroll
            for (int j = 0; j < RB; j++) {
                if (lane < ARES_XS_WARP_VALUES) {
                    hidden_of[j][ARES_XS_WARP_VALUES * warp + lane] = h[j];
                }
            }
        } else if (sel.count <= 4 || NB == 4) {
            constexpr int RB = NB < 4 ? NB : 4;
            float h[RB];
            ares_xs_gate_up_rows<S, R, STAGES, RB>(gate, up, ring, stage_bytes, row_bytes, aq, ad, sel, tab, n_in, lane, h);
#pragma unroll
            for (int j = 0; j < RB; j++) {
                if (lane < ARES_XS_WARP_VALUES) {
                    hidden_of[j][ARES_XS_WARP_VALUES * warp + lane] = h[j];
                }
            }
        } else {
            float h[NB];
            ares_xs_gate_up_rows<S, R, STAGES, NB>(gate, up, ring, stage_bytes, row_bytes, aq, ad, sel, tab, n_in, lane, h);
#pragma unroll
            for (int j = 0; j < NB; j++) {
                if (lane < ARES_XS_WARP_VALUES) {
                    hidden_of[j][ARES_XS_WARP_VALUES * warp + lane] = h[j];
                }
            }
        }
    }
    __syncthreads();

    // Warp w quantizes the block's 32 values of rows w, w + 4 of the group in the format of
    // quantize_act.cuh. An expert that never arrived poisons the rows that wanted it.
    for (uint32_t j = warp; j < sel.count; j += ARES_XS_WARPS) {
        const float v = slot >= 0 ? hidden_of[j][lane] : __int_as_float(0x7fc00000);
        float amax = fabsf(v);
        for (int offset = 16; offset > 0; offset >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, offset));
        }
        const float d = amax / 127.0f;
        const float code = amax > 0.0f ? roundf(v / d) : 0.0f;
        const float sum_codes = ares_warp_sum(code);
        const size_t pair = group->first_pair + j;
        hq[pair * n_ff + ARES_XS_ITEM_VALUES * tile + ares_hidden_position(lane, order)] = static_cast<int8_t>(code);
        if (lane == 0) {
            hds[pair * (n_ff >> 5) + tile] = make_float2(d, d * sum_codes);
        }
    }
}

// ---------------------------------------------------------------------------
// Down.
//
// Grid: ceil(n_out / TR / ARES_XS_WARPS) blocks of ARES_XS_WARPS warps; warp w of block x
// takes the output rows (x * ARES_XS_WARPS + w) * TR .. + TR - 1 and walks the record's
// groups in their order, a stage per group: the tile's rows of the expert's down matrix.
// The lanes take 32 / TR lanes a row and of each row every that many-th unit. Dynamic shared
// memory: ARES_XS_WARPS * STAGES * ares_xs_stage_bytes(TR * row_bytes).
//
// Arguments as ares_expert_down.

// The products of one group's expert with the hidden values of its RB (or fewer) pairs for
// this lane's row of the stage, each weighted and added to the step row's sum in `acc`.
template <class S, int NB, int PER_ROW, int RB>
static __device__ __forceinline__ void ares_xs_down_group(
    const uint8_t* row, const uint8_t* tab, const int8_t* hq, const float2* hds, uint32_t n_ff,
    uint32_t first_unit, uint32_t first_pair, uint32_t mask, uint32_t count, const float* weight,
    float (&acc)[NB]) {
    using T = typename AresXsTrait<S>::type;
    constexpr uint32_t BV = T::BLOCK_VALUES;
    const uint32_t units = n_ff / BV * T::LANES;
    const uint32_t n_sub = n_ff >> 5;
    float part[RB];
    const int8_t* hqr[RB];
    const float2* hdr[RB];
#pragma unroll
    for (int j = 0; j < RB; j++) {
        part[j] = 0.0f;
        // The group's pairs follow its first in the order of the rows.
        hqr[j] = hq + static_cast<size_t>(first_pair + j) * n_ff;
        hdr[j] = hds + static_cast<size_t>(first_pair + j) * n_sub;
    }
#pragma unroll 2
    for (uint32_t u = first_unit; u < units; u += PER_ROW) {
        const uint32_t kb = u / T::LANES;
        const uint32_t slot = u % T::LANES;
        const typename T::W w = S::load(row + static_cast<size_t>(kb) * T::BLOCK_BYTES, slot, tab);
#pragma unroll
        for (int j = 0; j < RB; j++) {
            if (j < static_cast<int>(count)) {
                const typename T::A a = T::load_a(hqr[j] + static_cast<size_t>(kb) * BV,
                                                  hdr[j] + static_cast<size_t>(kb) * (BV / 32), slot);
                T::dot_acc(part[j], w, a);
            }
        }
    }
    // Row b of the step is pair popc(mask below b) of the group: the part is chosen by
    // selects, so that no sum is indexed by a number the compiler cannot see.
#pragma unroll
    for (int b = 0; b < NB; b++) {
        if ((mask >> b) & 1u) {
            const uint32_t j = __popc(mask & ((1u << b) - 1u));
            float p = part[0];
#pragma unroll
            for (int jj = 1; jj < RB; jj++) {
                p = j == static_cast<uint32_t>(jj) ? part[jj] : p;
            }
            acc[b] = fmaf(weight[b], p, acc[b]);
        }
    }
}

template <class S, int NB, int TR, int STAGES>
static __device__ __forceinline__ void ares_xs_down(
    const uint8_t* __restrict__ pool, uint64_t stride, uint32_t down_offset, const int32_t* slot_of,
    const uint8_t* __restrict__ record, const int8_t* __restrict__ hq, const float2* __restrict__ hds,
    float* __restrict__ out, const AresHostShare* host, uint32_t n_ff, uint32_t n_out, uint32_t n_rows,
    uint32_t k) {
    using T = typename AresXsTrait<S>::type;
    constexpr uint32_t PER_ROW = 32 / TR;
    static_assert(TR >= 1 && TR <= 32 && 32 % TR == 0, "a tile is whole rows of lanes");
    __shared__ __align__(16) uint8_t tab[S::TABLE_BYTES > 0 ? S::TABLE_BYTES : 16];
    extern __shared__ __align__(16) uint8_t ares_xs_dynamic[];
    if (S::TABLE_BYTES > 0) {
        S::init(tab, threadIdx.x, ARES_XS_WARPS * 32);
        ares_xs_commit();
        ares_xs_wait<0>();
        __syncthreads();
    }

    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31;
    const uint32_t row0 = (blockIdx.x * ARES_XS_WARPS + warp) * TR;
    if (row0 >= n_out) {
        return;
    }
    const uint32_t rows_here = min(static_cast<uint32_t>(TR), n_out - row0);
    const uint32_t row_bytes = n_ff / T::BLOCK_VALUES * T::BLOCK_BYTES;
    const uint32_t stage_bytes = ares_xs_stage_bytes(TR * row_bytes);
    uint8_t* ring = ares_xs_dynamic + warp * STAGES * stage_bytes;
    const uint32_t n_groups = ares_route_header(record)->n_groups;
    const AresExpertGroup* groups = ares_route_groups(record, n_rows * k);
    const uint32_t token = ares_route_header(record)->token + 1u;
    const size_t tile_at = static_cast<size_t>(down_offset) + static_cast<size_t>(row0) * row_bytes;

    // The stage of group g: its expert's rows of the tile, or nothing for an expert without a
    // slot (the host computes it, or it never arrived).
    const auto issue = [&](uint32_t g) {
        const int32_t slot = slot_of[groups[g].expert];
        if (slot >= 0) {
            ares_xs_stage(ring + (g % STAGES) * stage_bytes, pool + static_cast<size_t>(slot) * stride + tile_at,
                          rows_here * row_bytes, lane);
        }
    };

    float acc[NB];
#pragma unroll
    for (int b = 0; b < NB; b++) {
        acc[b] = 0.0f;
    }
    bool on_host = false;

#pragma unroll
    for (uint32_t s = 0; s + 1 < STAGES; s++) {
        if (s < n_groups) {
            issue(s);
        }
        ares_xs_commit();
    }
    const uint32_t first = lane % PER_ROW;
    const uint32_t row_in_stage = min(lane / PER_ROW, rows_here - 1) * row_bytes;
#pragma unroll 1
    for (uint32_t g = 0; g < n_groups; g++) {
        if (g + STAGES - 1 < n_groups) {
            issue(g + STAGES - 1);
        }
        ares_xs_commit();
        ares_xs_wait_stage<STAGES>();
        __syncwarp();
        const AresExpertGroup* group = groups + g;
        const int32_t slot = slot_of[group->expert];
        const uint32_t mask = group->rows;
        if (slot < 0 && host != nullptr && host->claim[g] == token) {
            on_host = true;
        } else if (slot < 0) {
            // No slot even now: the gate and up kernel gave up waiting.
#pragma unroll
            for (int b = 0; b < NB; b++) {
                if ((mask >> b) & 1u) {
                    acc[b] = __int_as_float(0x7fc00000);
                }
            }
        } else {
            const uint32_t count = __popc(mask);
            const uint8_t* src = pool + static_cast<size_t>(slot) * stride + tile_at;
            const uint32_t lead = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(src) & 15);
            const uint8_t* row = ring + (g % STAGES) * stage_bytes + lead + row_in_stage;
            const uint32_t fp = group->first_pair;
            const float* weight = group->weight;
            if (count <= 1 || NB == 1) {
                ares_xs_down_group<S, NB, PER_ROW, 1>(row, tab, hq, hds, n_ff, first, fp, mask, count, weight, acc);
            } else if (count <= 2 || NB == 2) {
                ares_xs_down_group<S, NB, PER_ROW, (NB < 2 ? NB : 2)>(row, tab, hq, hds, n_ff, first, fp, mask, count, weight, acc);
            } else if (count <= 4 || NB == 4) {
                ares_xs_down_group<S, NB, PER_ROW, (NB < 4 ? NB : 4)>(row, tab, hq, hds, n_ff, first, fp, mask, count, weight, acc);
            } else {
                ares_xs_down_group<S, NB, PER_ROW, NB>(row, tab, hq, hds, n_ff, first, fp, mask, count, weight, acc);
            }
        }
        __syncwarp();
    }

    // The host's sums, waited for like a slot (as ares_expert_down).
    const float* host_sum = nullptr;
    bool host_lost = false;
    if (__any_sync(0xffffffffu, on_host)) {
        if (lane == 0) {
            const volatile uint32_t* done = reinterpret_cast<const volatile uint32_t*>(&host->done);
            uint32_t polls = 0;
            while (*done != token && ++polls != ARES_EXPERT_MAX_POLLS) {
            }
            host_lost = *done != token;
        }
        host_lost = __shfl_sync(0xffffffffu, host_lost ? 1 : 0, 0) != 0;
        host_sum = reinterpret_cast<const float*>(reinterpret_cast<const uint8_t*>(host) + ARES_HOST_SUM_OFFSET);
    }

    const uint32_t my_row = row0 + lane / PER_ROW;
#pragma unroll
    for (int b = 0; b < NB; b++) {
        if (b < static_cast<int>(n_rows)) {
            float total = acc[b];
#pragma unroll
            for (uint32_t off = 1; off < PER_ROW; off <<= 1) {
                total += __shfl_xor_sync(0xffffffffu, total, off);
            }
            if (lane % PER_ROW == 0 && my_row < n_out) {
                if (host_sum != nullptr) {
                    total += host_lost ? __int_as_float(0x7fc00000) : host_sum[static_cast<size_t>(b) * n_out + my_row];
                }
                out[static_cast<size_t>(b) * n_out + my_row] += total;
            }
        }
    }
}

#define ARES_XS_GATE_UP_KERNEL(NAME, S, NB, R, STAGES)                                                   \
    extern "C" __global__ void __launch_bounds__(ARES_XS_WARPS * 32, 3) NAME(                             \
        const uint8_t* pool, uint64_t stride, uint32_t up_offset, const int32_t* slot_of,                 \
        const uint8_t* record, const int8_t* aq, int8_t* hq, float2* hds, const AresHostShare* host,      \
        uint32_t n_in, uint32_t n_ff, uint32_t n_rows, uint32_t k, uint32_t order) {                      \
        ares_xs_gate_up<S, NB, R, STAGES>(pool, stride, up_offset, slot_of, record, aq, hq, hds, host,   \
                                          n_in, n_ff, n_rows, k, order);                                  \
    }

#define ARES_XS_DOWN_KERNEL(NAME, S, NB, TR, STAGES)                                                     \
    extern "C" __global__ void __launch_bounds__(ARES_XS_WARPS * 32, 3) NAME(                             \
        const uint8_t* pool, uint64_t stride, uint32_t down_offset, const int32_t* slot_of,               \
        const uint8_t* record, const int8_t* hq, const float2* hds, float* out, const AresHostShare* host, \
        uint32_t n_ff, uint32_t n_out, uint32_t n_rows, uint32_t k) {                                     \
        ares_xs_down<S, NB, TR, STAGES>(pool, stride, down_offset, slot_of, record, hq, hds, out, host,  \
                                        n_ff, n_out, n_rows, k);                                          \
    }

// ===========================================================================
// The direct form (experiment): the same items as above, weights loaded straight from
// global memory by the decode traits of mmvq*.cuh (T::load_w), no staging.

// Gate and up. Grid and items as ares_xs_gate_up; warp w computes its 8 hidden values one
// after the other, a value's gate row in lanes 0..15 and its up row in lanes 16..31, each
// lane taking every 16th unit of its row.
template <class T, int RB>
static __device__ __forceinline__ void ares_xd_gate_up_rows(
    const uint8_t* gate, const uint8_t* up, uint32_t row_bytes, const int8_t* aq, const float2* ad,
    const AresXsRows& sel, const uint8_t* smem, uint32_t n_in, uint32_t lane, float (&hidden)[RB]) {
    constexpr uint32_t BV = T::BLOCK_VALUES;
    const uint32_t units = n_in / BV * T::LANES;
    const uint32_t n_sub = n_in >> 5;
    const bool is_up = lane >= 16;
    const uint32_t first_unit = lane & 15;
    const int8_t* aqr[RB];
    const float2* adr[RB];
#pragma unroll
    for (int j = 0; j < RB; j++) {
        aqr[j] = aq + static_cast<size_t>(sel.row[j]) * n_in;
        adr[j] = ad + static_cast<size_t>(sel.row[j]) * n_sub;
        hidden[j] = 0.0f;
    }
    const uint8_t* base = is_up ? up : gate;
#pragma unroll 1
    for (uint32_t v = 0; v < ARES_XS_WARP_VALUES; v++) {
        const uint8_t* row = base + static_cast<size_t>(v) * row_bytes;
        float acc[RB];
#pragma unroll
        for (int j = 0; j < RB; j++) {
            acc[j] = 0.0f;
        }
#pragma unroll 5
        for (uint32_t u = first_unit; u < units; u += 16) {
            const uint32_t kb = u / T::LANES;
            const uint32_t slot = u % T::LANES;
            const typename T::W w = T::load_w(row + static_cast<size_t>(kb) * T::BLOCK_BYTES, slot, smem);
#pragma unroll
            for (int j = 0; j < RB; j++) {
                if (j < static_cast<int>(sel.count)) {
                    const typename T::A a = T::load_a(aqr[j] + static_cast<size_t>(kb) * BV,
                                                      adr[j] + static_cast<size_t>(kb) * (BV / 32), slot);
                    T::dot_acc(acc[j], w, a);
                }
            }
        }
#pragma unroll
        for (int j = 0; j < RB; j++) {
            float s = acc[j];
#pragma unroll
            for (uint32_t off = 1; off < 16; off <<= 1) {
                s += __shfl_xor_sync(0xffffffffu, s, off);
            }
            const float g = __shfl_sync(0xffffffffu, s, 0);
            const float u = __shfl_sync(0xffffffffu, s, 16);
            if (lane == v) {
                hidden[j] = ares_silu(g) * u;
            }
        }
    }
}

template <class T, int NB>
static __device__ __forceinline__ void ares_xd_gate_up(
    const uint8_t* __restrict__ pool, uint64_t stride, uint32_t up_offset, const int32_t* slot_of,
    const uint8_t* __restrict__ record, const int8_t* __restrict__ aq, int8_t* __restrict__ hq,
    float2* __restrict__ hds, const AresHostShare* host, uint32_t n_in, uint32_t n_ff, uint32_t n_rows,
    uint32_t k, uint32_t order) {
    __shared__ __align__(16) uint8_t smem[T::SMEM_BYTES > 0 ? T::SMEM_BYTES : 1];
    __shared__ float hidden_of[NB][ARES_XS_ITEM_VALUES];
    __shared__ int32_t slot_found;

    const uint32_t tiles = n_ff / ARES_XS_ITEM_VALUES;
    const uint32_t g = blockIdx.x / tiles;
    const uint32_t tile = blockIdx.x % tiles;
    if (g >= ares_route_header(record)->n_groups) {
        return;
    }
    const AresExpertGroup* group = ares_route_groups(record, n_rows * k) + g;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31;

    if (threadIdx.x == 0) {
        const volatile int32_t* entry = reinterpret_cast<const volatile int32_t*>(&slot_of[group->expert]);
        int32_t slot = *entry;
        if (slot < 0) {
            const uint32_t token = ares_route_header(record)->token + 1u;
            const volatile uint32_t* claim =
                host != nullptr ? reinterpret_cast<const volatile uint32_t*>(&host->claim[g]) : nullptr;
            uint32_t polls = 0;
            while (slot < 0 && ++polls != ARES_EXPERT_MAX_POLLS) {
                if (claim != nullptr && *claim == token) {
                    slot = ARES_EXPERT_ON_HOST;
                    break;
                }
                slot = *entry;
            }
        }
        slot_found = slot;
    }
    if (T::SMEM_BYTES > 0) {
        T::init(smem, threadIdx.x, ARES_XS_WARPS * 32);
    }
    __syncthreads();
    const int32_t slot = slot_found;
    if (slot == ARES_EXPERT_ON_HOST) {
        return;
    }

    const AresXsRows sel = ares_xs_rows<NB>(group->rows);
    if (slot >= 0) {
        const uint32_t row_bytes = n_in / T::BLOCK_VALUES * T::BLOCK_BYTES;
        const size_t first = static_cast<size_t>(ARES_XS_ITEM_VALUES * tile + ARES_XS_WARP_VALUES * warp) * row_bytes;
        const uint8_t* gate = pool + static_cast<size_t>(slot) * stride + first;
        const uint8_t* up = gate + up_offset;
        const float2* ad = reinterpret_cast<const float2*>(aq + ares_act_ds_offset(static_cast<size_t>(n_rows) * n_in));
        if (sel.count <= 1 || NB == 1) {
            float h[1];
            ares_xd_gate_up_rows<T, 1>(gate, up, row_bytes, aq, ad, sel, smem, n_in, lane, h);
            if (lane < ARES_XS_WARP_VALUES) {
                hidden_of[0][ARES_XS_WARP_VALUES * warp + lane] = h[0];
            }
        } else if (sel.count <= 2 || NB == 2) {
            constexpr int RB = NB < 2 ? NB : 2;
            float h[RB];
            ares_xd_gate_up_rows<T, RB>(gate, up, row_bytes, aq, ad, sel, smem, n_in, lane, h);
#pragma unroll
            for (int j = 0; j < RB; j++) {
                if (lane < ARES_XS_WARP_VALUES) {
                    hidden_of[j][ARES_XS_WARP_VALUES * warp + lane] = h[j];
                }
            }
        } else if (sel.count <= 4 || NB == 4) {
            constexpr int RB = NB < 4 ? NB : 4;
            float h[RB];
            ares_xd_gate_up_rows<T, RB>(gate, up, row_bytes, aq, ad, sel, smem, n_in, lane, h);
#pragma unroll
            for (int j = 0; j < RB; j++) {
                if (lane < ARES_XS_WARP_VALUES) {
                    hidden_of[j][ARES_XS_WARP_VALUES * warp + lane] = h[j];
                }
            }
        } else {
            float h[NB];
            ares_xd_gate_up_rows<T, NB>(gate, up, row_bytes, aq, ad, sel, smem, n_in, lane, h);
#pragma unroll
            for (int j = 0; j < NB; j++) {
                if (lane < ARES_XS_WARP_VALUES) {
                    hidden_of[j][ARES_XS_WARP_VALUES * warp + lane] = h[j];
                }
            }
        }
    }
    __syncthreads();
    for (uint32_t j = warp; j < sel.count; j += ARES_XS_WARPS) {
        const float v = slot >= 0 ? hidden_of[j][lane] : __int_as_float(0x7fc00000);
        float amax = fabsf(v);
        for (int offset = 16; offset > 0; offset >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, offset));
        }
        const float d = amax / 127.0f;
        const float code = amax > 0.0f ? roundf(v / d) : 0.0f;
        const float sum_codes = ares_warp_sum(code);
        const size_t pair = group->first_pair + j;
        hq[pair * n_ff + ARES_XS_ITEM_VALUES * tile + ares_hidden_position(lane, order)] = static_cast<int8_t>(code);
        if (lane == 0) {
            hds[pair * (n_ff >> 5) + tile] = make_float2(d, d * sum_codes);
        }
    }
}

// Q2_0 as down for the direct form: a unit is one word of codes, 16 values (4 a block).
// The hidden values are in the order of ares_hidden_position (order 1); the -1 of the codes
// takes half the sum of the 32 values the unit's scale covers (the other half comes with the
// unit beside it, in the same row's sum).
struct XdQ20 {
    static constexpr int BLOCK_VALUES = 64;
    static constexpr int BLOCK_BYTES = 18;
    static constexpr int LANES = 4;
    static constexpr int SMEM_BYTES = 0;
    static __device__ __forceinline__ void init(uint8_t*, uint32_t, uint32_t) {}
    struct W {
        uint32_t f[4];
        float d;
    };
    struct A {
        uint4 q;
        float2 ds;
    };
    static __device__ __forceinline__ W load_w(const uint8_t* blk, uint32_t i, const uint8_t*) {
        const uint32_t word = ares_ld_stream_u32_a2(blk + 2 + 4 * i);
        W w;
#pragma unroll
        for (int c = 0; c < 4; c++) {
            w.f[c] = (word >> (2 * c)) & 0x03030303u;
        }
        w.d = ares_xs_f16(ares_ld_stream_u16(blk));
        return w;
    }
    static __device__ __forceinline__ A load_a(const int8_t* q, const float2* ds, uint32_t i) {
        A a;
        a.q = ares_ld_act_v4(q + 16 * i);
        a.ds = ds[i >> 1];
        return a;
    }
    static __device__ __forceinline__ void dot_acc(float& acc, const W& w, const A& a) {
        int t = ares_dp4a_us(w.f[0], static_cast<int>(a.q.x), 0);
        t = ares_dp4a_us(w.f[1], static_cast<int>(a.q.y), t);
        t = ares_dp4a_us(w.f[2], static_cast<int>(a.q.z), t);
        t = ares_dp4a_us(w.f[3], static_cast<int>(a.q.w), t);
        acc = fmaf(static_cast<float>(t), w.d * a.ds.x, acc);
        acc = fmaf(-0.5f * w.d, a.ds.y, acc);
    }
};

// Down. Grid: ceil(n_out / TR / ARES_XS_WARPS) blocks of ARES_XS_WARPS warps; warp w of block
// x takes the output rows (x * ARES_XS_WARPS + w) * TR .. + TR - 1 and walks the record's
// groups in their order; its lanes take 32 / TR lanes a row and every that many-th unit.
template <class T, int NB, int PER_ROW, int RB>
static __device__ __forceinline__ void ares_xd_down_group(
    const uint8_t* row, const uint8_t* smem, const int8_t* hq, const float2* hds, uint32_t n_ff,
    uint32_t first_unit, uint32_t first_pair, uint32_t mask, uint32_t count, const float* weight,
    float (&acc)[NB]) {
    constexpr uint32_t BV = T::BLOCK_VALUES;
    const uint32_t units = n_ff / BV * T::LANES;
    const uint32_t n_sub = n_ff >> 5;
    float part[RB];
    const int8_t* hqr[RB];
    const float2* hdr[RB];
#pragma unroll
    for (int j = 0; j < RB; j++) {
        part[j] = 0.0f;
        hqr[j] = hq + static_cast<size_t>(first_pair + j) * n_ff;
        hdr[j] = hds + static_cast<size_t>(first_pair + j) * n_sub;
    }
#pragma unroll 5
    for (uint32_t u = first_unit; u < units; u += PER_ROW) {
        const uint32_t kb = u / T::LANES;
        const uint32_t slot = u % T::LANES;
        const typename T::W w = T::load_w(row + static_cast<size_t>(kb) * T::BLOCK_BYTES, slot, smem);
#pragma unroll
        for (int j = 0; j < RB; j++) {
            if (j < static_cast<int>(count)) {
                const typename T::A a = T::load_a(hqr[j] + static_cast<size_t>(kb) * BV,
                                                  hdr[j] + static_cast<size_t>(kb) * (BV / 32), slot);
                T::dot_acc(part[j], w, a);
            }
        }
    }
#pragma unroll
    for (int b = 0; b < NB; b++) {
        if ((mask >> b) & 1u) {
            const uint32_t j = __popc(mask & ((1u << b) - 1u));
            float p = part[0];
#pragma unroll
            for (int jj = 1; jj < RB; jj++) {
                p = j == static_cast<uint32_t>(jj) ? part[jj] : p;
            }
            acc[b] = fmaf(weight[b], p, acc[b]);
        }
    }
}

template <class T, int NB, int TR>
static __device__ __forceinline__ void ares_xd_down(
    const uint8_t* __restrict__ pool, uint64_t stride, uint32_t down_offset, const int32_t* slot_of,
    const uint8_t* __restrict__ record, const int8_t* __restrict__ hq, const float2* __restrict__ hds,
    float* __restrict__ out, const AresHostShare* host, uint32_t n_ff, uint32_t n_out, uint32_t n_rows,
    uint32_t k) {
    constexpr uint32_t PER_ROW = 32 / TR;
    __shared__ __align__(16) uint8_t smem[T::SMEM_BYTES > 0 ? T::SMEM_BYTES : 1];
    if (T::SMEM_BYTES > 0) {
        T::init(smem, threadIdx.x, ARES_XS_WARPS * 32);
        __syncthreads();
    }
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31;
    const uint32_t row0 = (blockIdx.x * ARES_XS_WARPS + warp) * TR;
    if (row0 >= n_out) {
        return;
    }
    const uint32_t row_bytes = n_ff / T::BLOCK_VALUES * T::BLOCK_BYTES;
    const uint32_t my_row = row0 + lane / PER_ROW;
    const size_t row_at = static_cast<size_t>(down_offset) + static_cast<size_t>(min(my_row, n_out - 1)) * row_bytes;
    const uint32_t n_groups = ares_route_header(record)->n_groups;
    const AresExpertGroup* groups = ares_route_groups(record, n_rows * k);
    const uint32_t token = ares_route_header(record)->token + 1u;
    const uint32_t first = lane % PER_ROW;

    float acc[NB];
#pragma unroll
    for (int b = 0; b < NB; b++) {
        acc[b] = 0.0f;
    }
    bool on_host = false;
#pragma unroll 1
    for (uint32_t g = 0; g < n_groups; g++) {
        const AresExpertGroup* group = groups + g;
        const int32_t slot = slot_of[group->expert];
        const uint32_t mask = group->rows;
        if (slot < 0 && host != nullptr && host->claim[g] == token) {
            on_host = true;
        } else if (slot < 0) {
#pragma unroll
            for (int b = 0; b < NB; b++) {
                if ((mask >> b) & 1u) {
                    acc[b] = __int_as_float(0x7fc00000);
                }
            }
        } else {
            const uint32_t count = __popc(mask);
            const uint8_t* row = pool + static_cast<size_t>(slot) * stride + row_at;
            const uint32_t fp = group->first_pair;
            const float* weight = group->weight;
            if (count <= 1 || NB == 1) {
                ares_xd_down_group<T, NB, PER_ROW, 1>(row, smem, hq, hds, n_ff, first, fp, mask, count, weight, acc);
            } else if (count <= 2 || NB == 2) {
                ares_xd_down_group<T, NB, PER_ROW, (NB < 2 ? NB : 2)>(row, smem, hq, hds, n_ff, first, fp, mask, count, weight, acc);
            } else if (count <= 4 || NB == 4) {
                ares_xd_down_group<T, NB, PER_ROW, (NB < 4 ? NB : 4)>(row, smem, hq, hds, n_ff, first, fp, mask, count, weight, acc);
            } else {
                ares_xd_down_group<T, NB, PER_ROW, NB>(row, smem, hq, hds, n_ff, first, fp, mask, count, weight, acc);
            }
        }
    }

    const float* host_sum = nullptr;
    bool host_lost = false;
    if (__any_sync(0xffffffffu, on_host)) {
        if (lane == 0) {
            const volatile uint32_t* done = reinterpret_cast<const volatile uint32_t*>(&host->done);
            uint32_t polls = 0;
            while (*done != token && ++polls != ARES_EXPERT_MAX_POLLS) {
            }
            host_lost = *done != token;
        }
        host_lost = __shfl_sync(0xffffffffu, host_lost ? 1 : 0, 0) != 0;
        host_sum = reinterpret_cast<const float*>(reinterpret_cast<const uint8_t*>(host) + ARES_HOST_SUM_OFFSET);
    }
#pragma unroll
    for (int b = 0; b < NB; b++) {
        if (b < static_cast<int>(n_rows)) {
            float total = acc[b];
#pragma unroll
            for (uint32_t off = 1; off < PER_ROW; off <<= 1) {
                total += __shfl_xor_sync(0xffffffffu, total, off);
            }
            if (lane % PER_ROW == 0 && my_row < n_out) {
                if (host_sum != nullptr) {
                    total += host_lost ? __int_as_float(0x7fc00000) : host_sum[static_cast<size_t>(b) * n_out + my_row];
                }
                out[static_cast<size_t>(b) * n_out + my_row] += total;
            }
        }
    }
}

#define ARES_XD_GATE_UP_KERNEL(NAME, T, NB)                                                               \
    extern "C" __global__ void __launch_bounds__(ARES_XS_WARPS * 32) NAME(                               \
        const uint8_t* pool, uint64_t stride, uint32_t up_offset, const int32_t* slot_of,                 \
        const uint8_t* record, const int8_t* aq, int8_t* hq, float2* hds, const AresHostShare* host,      \
        uint32_t n_in, uint32_t n_ff, uint32_t n_rows, uint32_t k, uint32_t order) {                      \
        ares_xd_gate_up<T, NB>(pool, stride, up_offset, slot_of, record, aq, hq, hds, host, n_in, n_ff,  \
                               n_rows, k, order);                                                         \
    }

#define ARES_XD_DOWN_KERNEL(NAME, T, NB, TR)                                                              \
    extern "C" __global__ void __launch_bounds__(ARES_XS_WARPS * 32) NAME(                               \
        const uint8_t* pool, uint64_t stride, uint32_t down_offset, const int32_t* slot_of,               \
        const uint8_t* record, const int8_t* hq, const float2* hds, float* out, const AresHostShare* host, \
        uint32_t n_ff, uint32_t n_out, uint32_t n_rows, uint32_t k) {                                     \
        ares_xd_down<T, NB, TR>(pool, stride, down_offset, slot_of, record, hq, hds, out, host, n_ff,    \
                                n_out, n_rows, k);                                                        \
    }
