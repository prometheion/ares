// The products of many rows with an expert's matrices, written once: gate with up and the two
// halves of a strip of down go through the same loop (`ares_ert_products`), for every weight type
// and for two forms of the operands. A type brings its reader (expertrows_read.cuh) and the decoder
// it has in the dense tile kernels (mm_types.cuh).
//
// The loop, the rows and the hidden values as bytes with a scale for 128 and for 64 of them, and one scale
// for the weights of a chunk follow EssEnn's prototype for MXFP4: kernels/expertrows_b.cu at commit
// 507ca8592 of this project's branch essenn/proto-ada-fp8 (#444), which is expertrows_gate_up.cuh with
// products of bytes.
//
// A block multiplies an item (an expert and up to 8 NB of its pairs) by 2 x 16 x WARPS rows of
// weights: two strips of 16 WARPS rows, A and B, whose bytes are read once for all pairs. The step is
// a chunk of 128 values of K: lane 4 g + t of a warp holds rows g and g + 8 of its slab and the 32
// values of sub-block t of the chunk.
//
// Forms:
// - ARES_ERT_BYTES: `mma.m16n8k32` on signed bytes, exact sums of a chunk in i32. The rows have a
//   scale for every chunk. The weights get one too: the file's codes and the scales and minimums
//   of its blocks become bytes of the largest value the chunk's four blocks can hold, so a minimum
//   costs nothing and no sum needs a scale of its own before the chunk ends. That rounds a weight by
//   0.75 of a step of the bytes at most, one part in 169 of the largest value. A NaN in a chunk makes its scale NaN.
// - ARES_ERT_HALVES: `mma.m16n8k16` on f16 with f16 sums, added to f32 every 64 values.
#pragma once

#include "expertrows_read.cuh"

#define ARES_ERT_BYTES 0
#define ARES_ERT_HALVES 1

// ---------------------------------------------------------------------------
// The layout of rows in global memory: `n` values a row at this pitch, and behind the rows a scale for
// every chunk of 128. Bytes lie at an odd number of 64-byte pieces (ares_act_f16_pitch says why); halves,
// which are hidden values alone, have what ExpertShape::pairs_hidden_bytes leaves beside them.
static __host__ __device__ __forceinline__ size_t ares_ert_pitch(int form, uint32_t n) {
    return form == ARES_ERT_BYTES ? ((static_cast<size_t>(n) + 63) / 64 | 1) * 64 : 2 * static_cast<size_t>(n) + n / 512 * 16;
}

// Warps of a block.
#define ARES_ERT_WARPS 4

template <int FORM, int NB, int STAGES, class S>
struct AresErtRoom {
    static constexpr int WARPS = ARES_ERT_WARPS;
    static constexpr uint32_t ROWS = 8 * NB;
    static constexpr uint32_t ROW_BYTES = 128u << FORM;
    static constexpr uint32_t STAGE = ROWS * (ROW_BYTES + 4);
    static constexpr uint32_t THREADS = 32 * WARPS;
    // One unit of each row of weights, and a word a field read from a misplaced one may ask for behind them.
    static constexpr uint32_t WEIGHTS = S::PITCH * 2 * 16 * WARPS;
    static constexpr uint32_t AT_STAGES = S::Type::SMEM_BYTES;
    static constexpr uint32_t AT_WEIGHTS = AT_STAGES + STAGES * STAGE;
    static constexpr uint32_t AT_ROWS = AT_WEIGHTS + WEIGHTS + 16;
    static constexpr uint32_t AT_FREE = AT_ROWS + 4 * ROWS;
};

static __device__ __forceinline__ void ares_ert_cp4(void* dst, const void* src) {
#if ARES_TURING
    *reinterpret_cast<uint32_t*>(dst) = *reinterpret_cast<const uint32_t*>(src);
#else
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" ::"r"(ares_er_smem_addr(dst)), "l"(src));
#endif
}

static __device__ __forceinline__ void ares_ert_st16(void* dst, const uint4& v) {
    asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};" ::"r"(ares_er_smem_addr(dst)), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
}

// ---------------------------------------------------------------------------
// The weights as bytes of one scale.

// The larger of two, or NaN if either is none: fmaxf would drop it, and a byte cannot hold one, so the scale
// has to. One instruction, as fmaxf.
static __device__ __forceinline__ float ares_ert_max(float a, float b) {
#if ARES_TURING
    return a >= b || a != a ? a : b;
#else
    float r;
    asm("max.NaN.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
#endif
}

static __device__ __forceinline__ float ares_ert_rcp(float v) {
    float r;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(v));
    return r;
}

// Four codes (unsigned bytes) times `m` plus `k`, in units of 1/256, rounded to signed bytes. The
// arithmetic is modulo 2^16 in each half of a word; what the low half carries into the high one is
// a few units of 1/256 of a code.
static __device__ __forceinline__ uint32_t ares_ert_scaled(uint32_t codes, uint32_t m, uint32_t k) {
    const uint32_t even = (codes & 0x00FF00FFu) * m + k;
    const uint32_t odd = ((codes >> 8) & 0x00FF00FFu) * m + k;
    return __byte_perm(even, odd, 0x7351);
}

// The 32 codes of each of the four rows of a lane as bytes of one scale for the chunk, `dw`.
template <class M>
static __device__ __forceinline__ void ares_ert_bytes(const typename M::Raw (&raw)[4], uint32_t step, uint32_t item,
                                                      const uint8_t* tab, uint32_t (&w)[4][8], float (&dw)[4]) {
    constexpr float MOST = ErCodes<M>::MOST;
#pragma unroll
    for (int s = 0; s < 4; s++) {
        AresMmDec dec;
        M::decode(raw[s], step, item, tab, dec);
        float top = 0.0f;
#pragma unroll
        for (int run = 0; run < 2; run++) {
            if (M::HAS_MIN) {
                top = ares_ert_max(top, ares_ert_max(fabsf(dec.mw[run]), fabsf(fmaf(dec.sw[run], MOST, -dec.mw[run]))));
            } else {
                top = ares_ert_max(top, fabsf(dec.sw[run]) * MOST);
            }
        }
        top = ares_ert_max(top, __shfl_xor_sync(0xffffffffu, top, 1));
        top = ares_ert_max(top, __shfl_xor_sync(0xffffffffu, top, 2));
        // The scale keeps 11 bits, so that ARES_MM_MAGIC times it is exact (ares_ert_flush).
        const float d = __uint_as_float((__float_as_uint(top * (1.0f / 127.0f)) + 0xFFFu) & ~0xFFFu);
        const float inv = top > 0.0f ? 256.0f * ares_ert_rcp(d) : 0.0f;
        // The rounding carries the bits of a NaN over into a zero; this brings it back and changes no finite scale.
        dw[s] = fmaf(top, 0.0f, d);
#pragma unroll
        for (int run = 0; run < 2; run++) {
            const uint32_t m = __float_as_uint(fmaf(dec.sw[run], inv, ARES_MM_MAGIC)) - ARES_MM_MAGIC_BITS;
            uint32_t k = 128u;
            if (M::SIGNED_CODES) {
                k -= 128u * m;
            }
            if (M::HAS_MIN) {
                k += __float_as_uint(fmaf(-dec.mw[run], inv, ARES_MM_MAGIC)) - ARES_MM_MAGIC_BITS;
            }
            k = (k & 0xFFFFu) * 0x10001u;
#pragma unroll
            for (int i = 0; i < 4; i++) {
                const uint32_t c = M::SIGNED_CODES ? dec.w[4 * run + i] ^ 0x80808080u : dec.w[4 * run + i];
                w[s][4 * run + i] = ares_ert_scaled(c, m, k);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// The products.

template <bool FIRST>
static __device__ __forceinline__ void ares_ert_mma(int (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                    uint32_t b0, uint32_t b1) {
    if (FIRST) {
        c[0] = c[1] = c[2] = c[3] = ARES_MM_MAGIC_BITS;
    }
#if ARES_TURING
    ares_turing_mma_i8_k32<false>(c[0], c[1], c[2], c[3], a0, a1, a2, a3, b0, b1);
#else
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
}

// acc += (the sum of a chunk) dw dx. The sum is below 2^21, in the mantissa of ARES_MM_MAGIC.
static __device__ __forceinline__ void ares_ert_flush(float (&acc)[4], const int (&c)[4], float dw0, float dw1, float2 dx) {
#pragma unroll
    for (int e = 0; e < 4; e++) {
        const float d = e < 2 ? dw0 : dw1;
        acc[e] = fmaf(fmaf(__int_as_float(c[e]), d, -ARES_MM_MAGIC * d), (e & 1) ? dx.y : dx.x, acc[e]);
    }
}

// acc[strip][nb] = the products of the block's rows of weights with the rows of its item.
//
//   strip       the first row of each strip
//   row_bytes   from one row of weights to the next
//   x, pitch    the rows of values (ares_ert_pitch), of which the item has those that
//               `rows_sm` names; x_scale the scales of their chunks, n_chunks a row (SCALED, else all are 1)
template <class S, int FORM, int NB, int STAGES, bool SCALED>
static __device__ __forceinline__ void ares_ert_products(const uint8_t* const (&strip)[2], size_t row_bytes, const uint8_t* x,
                                                         size_t pitch, const float* x_scale, uint32_t count, uint32_t n_chunks,
                                                         uint8_t* smem, float (&acc)[2][NB][4]) {
    using M = typename S::Type;
    using Room = AresErtRoom<FORM, NB, STAGES, S>;
    constexpr int WARPS = ARES_ERT_WARPS;
    constexpr uint32_t THREADS = Room::THREADS, ROWS = Room::ROWS, ROW_BYTES = Room::ROW_BYTES;
    constexpr uint32_t PIECES = ROW_BYTES / 16;
    // Chunks of a unit of weights in shared memory.
    constexpr uint32_t CU = S::UNIT / 128;
    const uint8_t* const tab = smem;
    uint8_t* const stages = smem + Room::AT_STAGES;
    uint8_t* const weights = smem + Room::AT_WEIGHTS;
    const uint32_t* const rows_sm = reinterpret_cast<const uint32_t*>(smem + Room::AT_ROWS);
    const uint32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;

    // Lanes that read together (two rows, four threads) find their pieces in different banks.
    auto place = [](uint32_t q, uint32_t r) {
        return FORM == ARES_ERT_BYTES ? q ^ ((r & 1) * (M::RUN_STRIDE / 16)) : ares_er_phys_of(q, r & 1);
    };
    auto issue = [&](uint32_t chunk, uint32_t stage) {
        uint8_t* const dst = stages + stage * Room::STAGE;
        for (uint32_t idx = threadIdx.x; idx < ROWS * PIECES; idx += THREADS) {
            const uint32_t r = idx / PIECES, q = idx % PIECES;
            const bool live = r < count;
            const uint8_t* const src = x + static_cast<size_t>(rows_sm[r]) * pitch + chunk * ROW_BYTES + 16 * q;
            ares_er_cp16(dst + r * ROW_BYTES + 16 * place(q, r), live ? src : x, live ? 16 : 0);
        }
        if (SCALED) {
            for (uint32_t r = threadIdx.x; r < ROWS; r += THREADS) {
                if (r < count) {
                    ares_ert_cp4(dst + ROWS * ROW_BYTES + 4 * r, x_scale + static_cast<size_t>(rows_sm[r]) * n_chunks + chunk);
                }
            }
        }
    };
    // The bytes of a unit of a row of weights.
    constexpr uint32_t UNIT_BYTES = S::UNIT / M::BLOCK_VALUES * M::BLOCK_BYTES;
    const uint32_t n_units = n_chunks / CU;
    const uint32_t rw = 16 * warp + g;
    const uint8_t* const wrow[4] = {strip[0] + rw * row_bytes, strip[0] + (rw + 8) * row_bytes, strip[1] + rw * row_bytes,
                                    strip[1] + (rw + 8) * row_bytes};
    auto load = [&](uint32_t c, int s) {
        const uint32_t sb = 4 * c + t;
        const uint32_t u = c / CU;
        const uint32_t off = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(wrow[s]) + u * UNIT_BYTES) & 15u;
        const uint8_t* const row = weights + (rw + 8 * (s & 1) + 16 * WARPS * (s >> 1)) * S::PITCH + off;
        const uint32_t at = sb - u * (S::UNIT / 32);
        return S::load(row, at >> 1, at & 1);
    };

    // The pieces of a unit: in registers from their loads, a unit ahead, then in the warp's own shared
    // memory. The four lanes of a row take its pieces in turn.
    constexpr int LOADS = (S::SPAN / 16 + 3) / 4;
    uint4 held[4][LOADS];
    auto hold = [&](uint32_t u) {
#pragma unroll
        for (int s = 0; s < 4; s++) {
            const uintptr_t at = reinterpret_cast<uintptr_t>(wrow[s]) + u * UNIT_BYTES;
#pragma unroll
            for (int k = 0; k < LOADS; k++) {
                const uintptr_t from = (at & ~static_cast<uintptr_t>(15)) + 16 * (4 * k + t);
                if (from < at + UNIT_BYTES) {
                    held[s][k] = ares_ld_stream_v4(reinterpret_cast<const void*>(from));
                }
            }
        }
    };
    auto put = [&]() {
#pragma unroll
        for (int s = 0; s < 4; s++) {
            uint8_t* const row = weights + (rw + 8 * (s & 1) + 16 * WARPS * (s >> 1)) * S::PITCH;
#pragma unroll
            for (int k = 0; k < LOADS; k++) {
                if (4 * k + t < S::SPAN / 16) {
                    ares_ert_st16(row + 16 * (4 * k + t), held[s][k]);
                }
            }
        }
        __syncwarp();
    };

#pragma unroll
    for (int nb = 0; nb < NB; nb++) {
#pragma unroll
        for (int i = 0; i < 4; i++) {
            acc[0][nb][i] = acc[1][nb][i] = 0.0f;
        }
    }
    hold(0);
#pragma unroll
    for (uint32_t s = 0; s < STAGES - 1; s++) {
        if (s < n_chunks) {
            issue(s, s);
        }
        ares_er_cp_commit();
    }
    // The piece of 16 bytes of a row that lane t reads for half `h` of run `run` of its sub-block.
    auto piece = [&](uint32_t run, uint32_t h) {
        const uint32_t v = 64 * (t >> 1) + (t & 1) * M::ITEM_STRIDE + run * M::RUN_STRIDE;
        return FORM == ARES_ERT_BYTES ? v / 16 : v / 8 + h;
    };

    for (uint32_t c = 0; c < n_chunks; c++) {
        ares_er_cp_wait<STAGES - 2>();
        __syncthreads();
        if (c + STAGES - 1 < n_chunks) {
            issue(c + STAGES - 1, (c + STAGES - 1) % STAGES);
        }
        if (c % CU == 0) {
            put();
            if (c / CU + 1 < n_units) {
                hold(c / CU + 1);
            }
        }
        ares_er_cp_commit();

        typename M::Raw raw[4];
#pragma unroll
        for (int s = 0; s < 4; s++) {
            raw[s] = load(c, s);
        }
        const uint32_t step = 2 * c + (t >> 1), item = t & 1;
        const uint8_t* const stage = stages + (c % STAGES) * Room::STAGE;
        auto scale_of = [&](int nb) {
            return SCALED ? *reinterpret_cast<const float2*>(stage + ROWS * ROW_BYTES + 4 * (nb * 8 + 2 * t))
                                      : make_float2(1.0f, 1.0f);
        };
        if constexpr (FORM == ARES_ERT_BYTES) {
            uint32_t w[4][8];
            float dw[4];
            ares_ert_bytes<M>(raw, step, item, tab, w, dw);
            const uint32_t at0 = g * ROW_BYTES + 16 * place(piece(0, 0), g);
            const uint32_t at1 = g * ROW_BYTES + 16 * place(piece(1, 0), g);
#pragma unroll
            for (int nb = 0; nb < NB; nb++) {
                int ca[4], cb[4];
                const uint4 p = ares_er_lds128(stage + nb * 8 * ROW_BYTES + at0);
                const uint4 q = ares_er_lds128(stage + nb * 8 * ROW_BYTES + at1);
                ares_ert_mma<true>(ca, w[0][0], w[1][0], w[0][1], w[1][1], p.x, p.y);
                ares_ert_mma<true>(cb, w[2][0], w[3][0], w[2][1], w[3][1], p.x, p.y);
                ares_ert_mma<false>(ca, w[0][2], w[1][2], w[0][3], w[1][3], p.z, p.w);
                ares_ert_mma<false>(cb, w[2][2], w[3][2], w[2][3], w[3][3], p.z, p.w);
                ares_ert_mma<false>(ca, w[0][4], w[1][4], w[0][5], w[1][5], q.x, q.y);
                ares_ert_mma<false>(cb, w[2][4], w[3][4], w[2][5], w[3][5], q.x, q.y);
                ares_ert_mma<false>(ca, w[0][6], w[1][6], w[0][7], w[1][7], q.z, q.w);
                ares_ert_mma<false>(cb, w[2][6], w[3][6], w[2][7], w[3][7], q.z, q.w);
                const float2 dx = scale_of(nb);
                ares_ert_flush(acc[0][nb], ca, dw[0], dw[1], dx);
                ares_ert_flush(acc[1][nb], cb, dw[2], dw[3], dx);
            }
        } else {
            uint32_t v[4][2][8];
#pragma unroll
            for (int s = 0; s < 4; s++) {
                ares_mm_decode_item<M>(raw[s], step, item, tab, true, v[s]);
            }
#pragma unroll
            for (int run = 0; run < 2; run++) {
                const uint32_t at0 = g * ROW_BYTES + 16 * place(piece(run, 0), g);
                const uint32_t at1 = g * ROW_BYTES + 16 * place(piece(run, 1), g);
#pragma unroll
                for (int nb = 0; nb < NB; nb++) {
                    uint32_t ca[2], cb[2];
                    const uint4 p = ares_er_lds128(stage + nb * 8 * ROW_BYTES + at0);
                    const uint4 q = ares_er_lds128(stage + nb * 8 * ROW_BYTES + at1);
                    const uint32_t(&a)[8] = v[0][run];
                    const uint32_t(&b)[8] = v[1][run];
                    const uint32_t(&d)[8] = v[2][run];
                    const uint32_t(&e)[8] = v[3][run];
                    ares_mma_f16acc_k16<false>(ca, {a[0], b[0], a[1], b[1]}, p.x, p.y);
                    ares_mma_f16acc_k16<false>(cb, {d[0], e[0], d[1], e[1]}, p.x, p.y);
                    ares_mma_f16acc_k16<true>(ca, {a[2], b[2], a[3], b[3]}, p.z, p.w);
                    ares_mma_f16acc_k16<true>(cb, {d[2], e[2], d[3], e[3]}, p.z, p.w);
                    ares_mma_f16acc_k16<true>(ca, {a[4], b[4], a[5], b[5]}, q.x, q.y);
                    ares_mma_f16acc_k16<true>(cb, {d[4], e[4], d[5], e[5]}, q.x, q.y);
                    ares_mma_f16acc_k16<true>(ca, {a[6], b[6], a[7], b[7]}, q.z, q.w);
                    ares_mma_f16acc_k16<true>(cb, {d[6], e[6], d[7], e[7]}, q.z, q.w);
                    if (SCALED) {
                        const float2 dx = scale_of(nb);
                        float sa[4] = {}, sb[4] = {};
                        ares_flush_f16(sa, ca);
                        ares_flush_f16(sb, cb);
#pragma unroll
                        for (int i = 0; i < 4; i++) {
                            acc[0][nb][i] = fmaf(sa[i], (i & 1) ? dx.y : dx.x, acc[0][nb][i]);
                            acc[1][nb][i] = fmaf(sb[i], (i & 1) ? dx.y : dx.x, acc[1][nb][i]);
                        }
                    } else {
                        ares_flush_f16(acc[0][nb], ca);
                        ares_flush_f16(acc[1][nb], cb);
                    }
                }
            }
        }
    }
    ares_er_cp_wait<0>();
}

// The part of a plan's item that a block of a kernel for `room` pairs computes: the items of a plan
// of `tile` pairs are cut again into parts of `room`, so each stage takes the tile it is fastest with from
// one plan. `at` counts parts. False where there is no such item or part.
static __device__ __forceinline__ bool ares_ert_item(const AresErPlan& plan, uint32_t at, uint32_t tile, uint32_t room,
                                                     AresErItem& item) {
    const uint32_t parts = max(tile / room, 1u);
    if (at / parts >= plan.header()->n_items) {
        return false;
    }
    item = plan.items()[at / parts];
    const uint32_t skip = at % parts * room;
    if (skip >= item.count) {
        return false;
    }
    item.first += skip;
    item.count = min(room, item.count - skip);
    return true;
}

// ---------------------------------------------------------------------------
// Gate and up of the items of a plan (expertrows_gate_up.cuh says what of), to hidden values in the form
// of the rows. The products of down take one scale for 128 hidden values, so a block computes 128 of
// them before it stores any: with a gate in two passes over the rows, the 64 hidden values of a pass the
// strips of gate and up; without one in a single pass, the strips being the two halves of the 128.
//
//   x        the rows in FORM (for halves as Kernels::prepare_prefill_activations leaves them);
//   x_chunks the scales of the chunks of rows of bytes
//   xscale   a factor for each row
//   hidden   the hidden values: a row a pair at ares_ert_pitch, in the order of the matrices' rows;
//   hscale   their scales, n_ff / 128 a pair
//
// Grid: (items of the plan or more, hidden values / 128).
template <class S, int FORM, int NB, int STAGES>
static __device__ __forceinline__ void ares_ert_gate_up(
    const uint64_t* __restrict__ expert_addr, uint32_t up_offset, uint8_t* plan_bytes, const uint8_t* __restrict__ x,
    const float* __restrict__ x_chunks, const float* __restrict__ xscale, uint8_t* __restrict__ hidden,
    float* __restrict__ hscale, uint32_t n_embd, uint32_t n_ff, uint32_t n_experts, uint32_t n_pairs,
    uint32_t tile, const float4* __restrict__ expert_factors, uint32_t act, float clamp) {
    using M = typename S::Type;
    constexpr int WARPS = ARES_ERT_WARPS;
    using Room = AresErtRoom<FORM, NB, STAGES, S>;
    constexpr uint32_t NMAX = 8 * NB;
    extern __shared__ __align__(16) uint8_t smem[];
    ares_check_smem(Room::AT_FREE + 4 * WARPS * NMAX);
    uint32_t* const rows_sm = reinterpret_cast<uint32_t*>(smem + Room::AT_ROWS);
    float* const redmax = reinterpret_cast<float*>(smem + Room::AT_FREE);

    const AresErPlan plan(plan_bytes, n_experts, n_pairs, tile);
    AresErItem item;
    if (!ares_ert_item(plan, blockIdx.x, tile, NMAX, item)) {
        return;
    }
    const uint64_t addr = expert_addr[item.expert];
    if (addr == 0) {
        if (blockIdx.y == 0 && threadIdx.x == 0) {
            atomicAdd(&plan.header()->missing_pairs, item.count);
            plan.missing()[item.expert] = 1;
        }
        return;
    }
    const uint32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const uint32_t count = item.count, chunk = blockIdx.y;
    for (uint32_t i = threadIdx.x; i < NMAX; i += Room::THREADS) {
        rows_sm[i] = i < count ? plan.pair_row()[item.first + i] : 0;
    }
    if (M::SMEM_BYTES > 0) {
        M::init(smem, threadIdx.x, Room::THREADS);
    }
    __syncthreads();

    const bool gated = act == ARES_ACT_SWIGLU;
    const size_t row_bytes = static_cast<size_t>(n_embd / M::BLOCK_VALUES) * M::BLOCK_BYTES;
    const size_t pass_bytes = 64 * row_bytes;
    const uint8_t* const first = reinterpret_cast<const uint8_t*>(addr) + chunk * 2 * pass_bytes;
    const float3 by = ares_expert_factors<M>(expert_factors, item.expert);
    float h[2][2 * NB][2];
    for (int pass = 0; pass < (gated ? 2 : 1); pass++) {
        const uint8_t* const a = first + pass * pass_bytes;
        float acc[2][NB][4];
        ares_ert_products<S, FORM, NB, STAGES, FORM == ARES_ERT_BYTES>(
            {a, a + (gated ? up_offset : pass_bytes)}, row_bytes, x,
            FORM == ARES_ERT_BYTES ? ares_ert_pitch(FORM, n_embd) : 2 * ares_er_act_pitch(n_embd), x_chunks, count, n_embd >> 7,
            smem, acc);
        // The passes' hidden values in turn: what the second adds, the first keeps.
#pragma unroll
        for (int i = 0; i < 2 * NB; i++) {
            const uint32_t col = (i >> 1) * 8 + 2 * t + (i & 1);
            const float s = col < count ? xscale[rows_sm[col]] : 0.0f;
#pragma unroll
            for (int e = 0; e < 2; e++) {
                const float u = acc[0][i >> 1][2 * e + (i & 1)] * (s * by.x), v = acc[1][i >> 1][2 * e + (i & 1)] * (s * by.y);
                if (gated) {
                    const float y = ares_act_swiglu(u, v, clamp);
                    h[0][i][e] = pass == 0 ? y : h[0][i][e];
                    h[1][i][e] = y;
                } else {
                    h[0][i][e] = ares_act_squared_relu(u, clamp);
                    h[1][i][e] = ares_act_squared_relu(v, clamp);
                }
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 2 * NB; i++) {
        const uint32_t col = (i >> 1) * 8 + 2 * t + (i & 1);
        if ((i >> 1) * 8 < count) {
            float m = ares_ert_max(ares_ert_max(fabsf(h[0][i][0]), fabsf(h[0][i][1])), ares_ert_max(fabsf(h[1][i][0]), fabsf(h[1][i][1])));
            m = ares_ert_max(m, __shfl_xor_sync(0xffffffffu, m, 4));
            m = ares_ert_max(m, __shfl_xor_sync(0xffffffffu, m, 8));
            m = ares_ert_max(m, __shfl_xor_sync(0xffffffffu, m, 16));
            if (g == 0) {
                redmax[warp * NMAX + col] = m;
            }
        }
    }
    __syncthreads();
    const size_t pitch = ares_ert_pitch(FORM, n_ff);
#pragma unroll
    for (int i = 0; i < 2 * NB; i++) {
        const uint32_t col = (i >> 1) * 8 + 2 * t + (i & 1);
        if (col < count) {
            const float m = ares_ert_max(ares_ert_max(redmax[col], redmax[NMAX + col]), ares_ert_max(redmax[2 * NMAX + col], redmax[3 * NMAX + col]));
            const size_t pos = item.first + col;
            uint8_t* const to = hidden + pos * pitch;
            float inv, scale;
            if (FORM == ARES_ERT_BYTES) {
                // Of values that overflowed the scale says so.
                inv = m > 0.0f && isfinite(m) ? 127.0f / m : 0.0f;
                scale = isfinite(m) ? m * (1.0f / 127.0f) : m;
            } else {
                int ex = 0;
                if (m > 0.0f && isfinite(m)) {
                    frexpf(m, &ex);
                    ex = max(-100, min(100, ex));
                }
                inv = ldexpf(1.0f, -ex);
                scale = ldexpf(1.0f, ex);
            }
#pragma unroll
            for (int k = 0; k < 4; k++) {
                const uint32_t j = 128 * chunk + 64 * (k >> 1) + 16 * warp + 8 * (k & 1) + g;
                const float v = h[k >> 1][i][k & 1] * inv;
                if (FORM == ARES_ERT_BYTES) {
                    reinterpret_cast<int8_t*>(to)[j] = static_cast<int8_t>(__float2int_rn(v));
                } else {
                    reinterpret_cast<__half*>(to)[j] = __float2half_rn(v);
                }
            }
            if (warp == 0 && g == 0) {
                hscale[pos * (n_ff >> 7) + chunk] = scale;
            }
        }
    }
}

// Down of the items (expertrows_down.cuh says what of): a block computes two strips of 16 WARPS output
// values, and after them the next two, `passes` times: reading the plan and filling the stages costs
// as much as a chunk or two, and a row of down has four or five.
//
// Grid: (output values / (32 WARPS passes), rounded up; items or more times the parts of an item).
template <class S, int FORM, int NB, int STAGES>
static __device__ __forceinline__ void ares_ert_down(
    const uint64_t* __restrict__ expert_addr, uint32_t down_offset, uint8_t* plan_bytes, const uint8_t* __restrict__ hidden,
    const float* __restrict__ hscale, const float* __restrict__ factors, unsigned long long* __restrict__ sum, uint32_t n_ff,
    uint32_t n_embd, uint32_t n_experts, uint32_t n_pairs, uint32_t tile, uint32_t passes,
    const float4* __restrict__ expert_factors) {
    using M = typename S::Type;
    using Room = AresErtRoom<FORM, NB, STAGES, S>;
    constexpr int WARPS = ARES_ERT_WARPS;
    constexpr uint32_t NMAX = 8 * NB;
    extern __shared__ __align__(16) uint8_t smem[];
    ares_check_smem(Room::AT_FREE + 8 * NMAX);
    uint32_t* const pos_sm = reinterpret_cast<uint32_t*>(smem + Room::AT_ROWS);
    uint32_t* const rows_sm = reinterpret_cast<uint32_t*>(smem + Room::AT_FREE);
    float* const weight_sm = reinterpret_cast<float*>(rows_sm + NMAX);

    const AresErPlan plan(plan_bytes, n_experts, n_pairs, tile);
    AresErItem item;
    if (!ares_ert_item(plan, blockIdx.y, tile, NMAX, item)) {
        return;
    }
    const uint64_t addr = expert_addr[item.expert];
    if (addr == 0) {
        return;
    }
    const uint32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const uint32_t count = item.count;
    const float3 by = ares_expert_factors<M>(expert_factors, item.expert);
    for (uint32_t i = threadIdx.x; i < NMAX; i += Room::THREADS) {
        const uint32_t row = i < count ? plan.pair_row()[item.first + i] : 0;
        pos_sm[i] = item.first + i;
        rows_sm[i] = row;
        weight_sm[i] = i < count ? ldexpf(plan.pair_weight()[item.first + i] * by.z, ares_er_sum_shift(factors[row])) : 0.0f;
    }
    if (M::SMEM_BYTES > 0) {
        M::init(smem, threadIdx.x, Room::THREADS);
    }
    __syncthreads();

    const size_t row_bytes = static_cast<size_t>(n_ff / M::BLOCK_VALUES) * M::BLOCK_BYTES;
    for (uint32_t pass = 0; pass < passes; pass++) {
        const uint32_t row0 = (blockIdx.x * passes + pass) * 32 * WARPS;
        if (row0 >= n_embd) {
            return;
        }
        const uint8_t* const first = reinterpret_cast<const uint8_t*>(addr) + down_offset + row0 * row_bytes;
        float acc[2][NB][4];
        ares_ert_products<S, FORM, NB, STAGES, true>({first, first + 16 * WARPS * row_bytes}, row_bytes, hidden,
                                                            ares_ert_pitch(FORM, n_ff), hscale, count, n_ff >> 7, smem, acc);
        // The sums last, all of them under way before the first is looked at.
        int high[2 * NB][4];
        const uint32_t at[4] = {16 * warp + g, 16 * warp + g + 8, 16 * WARPS + 16 * warp + g, 16 * WARPS + 16 * warp + g + 8};
#pragma unroll
        for (int i = 0; i < 2 * NB; i++) {
            const uint32_t col = (i >> 1) * 8 + 2 * t + (i & 1);
            if (col < count) {
#pragma unroll
                for (int k = 0; k < 4; k++) {
                    const float v = acc[k >> 1][i >> 1][2 * (k & 1) + (i & 1)] * weight_sm[col];
                    high[i][k] = ares_er_sum_low(sum, n_embd, rows_sm[col], row0 + at[k], ares_er_fixed(v));
                }
            }
        }
#pragma unroll
        for (int i = 0; i < 2 * NB; i++) {
            const uint32_t col = (i >> 1) * 8 + 2 * t + (i & 1);
            if (col < count) {
#pragma unroll
                for (int k = 0; k < 4; k++) {
                    ares_er_sum_high(sum, n_embd, rows_sm[col], row0 + at[k], high[i][k]);
                }
            }
        }
        __syncthreads();
    }
}

// The kernels of a form and a number of blocks of 8 pairs for the type of the decoder `M`:
// `ares_ert_<role>_<form><pairs / 8>_<type>` (src/experts/tiles.rs makes the names and lists the same stages).
#define ARES_ERT_GATE_UP(FORM, NB, STAGES, SUFFIX, M)                                                                      \
    extern "C" __global__ void __launch_bounds__(128) ares_ert_gate_up_##FORM##NB##_##SUFFIX(                              \
        const uint64_t* expert_addr, uint32_t up_offset, uint8_t* plan, const uint8_t* x, const float* x_chunks,           \
        const float* xscale, uint8_t* hidden, float* hscale, uint32_t n_embd, uint32_t n_ff, uint32_t n_experts,           \
        uint32_t n_pairs, uint32_t tile, const float4* expert_factors, uint32_t act, float clamp) {                        \
        ares_ert_gate_up<ErRead<M>, ARES_ERT_FORM_##FORM, NB, STAGES>(expert_addr, up_offset, plan, x, x_chunks, xscale,   \
                                                                      hidden, hscale, n_embd, n_ff, n_experts, n_pairs,    \
                                                                      tile, expert_factors, act, clamp);                   \
    }
#define ARES_ERT_DOWN(FORM, NB, STAGES, SUFFIX, M)                                                                         \
    extern "C" __global__ void __launch_bounds__(128) ares_ert_down_##FORM##NB##_##SUFFIX(                                 \
        const uint64_t* expert_addr, uint32_t down_offset, uint8_t* plan, const uint8_t* hidden, const float* hscale,      \
        const float* factors, unsigned long long* sum, uint32_t n_ff, uint32_t n_embd, uint32_t n_experts,                 \
        uint32_t n_pairs, uint32_t tile, uint32_t passes, const float4* expert_factors) {                                  \
        ares_ert_down<ErRead<M>, ARES_ERT_FORM_##FORM, NB, STAGES>(expert_addr, down_offset, plan, hidden, hscale,         \
                                                                   factors, sum, n_ff, n_embd, n_experts, n_pairs, tile,   \
                                                                   passes, expert_factors);                                \
    }
#define ARES_ERT_FORM_b ARES_ERT_BYTES
#define ARES_ERT_FORM_h ARES_ERT_HALVES

// Every kernel of a type. The stages are those that were fastest on an RTX 4070 and an RTX 3060 for most
// types (docs/dev/experiments/expert-int8.md); which of a tile's kernels runs is measured at load.
#define ARES_ERT_TYPE(SUFFIX, M)         \
    ARES_ERT_GATE_UP(h, 1, 3, SUFFIX, M) \
    ARES_ERT_GATE_UP(h, 2, 2, SUFFIX, M) \
    ARES_ERT_GATE_UP(h, 4, 2, SUFFIX, M) \
    ARES_ERT_GATE_UP(b, 2, 3, SUFFIX, M) \
    ARES_ERT_GATE_UP(b, 4, 2, SUFFIX, M) \
    ARES_ERT_GATE_UP(b, 8, 3, SUFFIX, M) \
    ARES_ERT_DOWN(h, 1, 3, SUFFIX, M)    \
    ARES_ERT_DOWN(h, 2, 2, SUFFIX, M)    \
    ARES_ERT_DOWN(h, 4, 2, SUFFIX, M)    \
    ARES_ERT_DOWN(b, 2, 3, SUFFIX, M)    \
    ARES_ERT_DOWN(b, 4, 2, SUFFIX, M)
