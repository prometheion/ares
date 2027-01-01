// The many-row expert kernels on AMD's cards: gate and up, and down, of the items of a plan.
// The same launches, plan, decoders, buffers and results as expertrows_gate_up.cuh and
// expertrows_down.cuh, whose head comments say what is computed; another way through the tile
// (expert_tiles.cuh). A block has four waves, a wave 16 rows of the matrices and all columns of
// the item, in groups of 16.
//
// - Weights: lane l decodes, for its row and each matrix, the 32 values of half (l >> 4) of
//   every 64 values, and uses them in four steps of 8. NVIDIA's lanes take 32 of 128 values of
//   two rows: the same bytes a lane, half the decoded values in registers at a time.
// - Activations (or hidden values): two stages of 64 values in shared memory. The global loads
//   of a stage begin two steps before its use and the values wait in registers for one step,
//   while the wave computes: there is no cp.async, and a load that is stored at once would be
//   waited for at once.
// - One barrier a step: it says that the stage written before it may be read, and that nothing
//   reads the other one any more. It orders shared memory only, so the loads go on across it.
#pragma once

#include "expert_act.cuh"
#include "expert_tiles.cuh"

// 64 values a row of activations or hidden values, in f16: a row of a stage.
#define ARES_HT_ROW 128

// Stands behind the global loads that a step of a loop starts for the next one: no code, but the
// compiler may not move a load across it. clang otherwise loads a value that only the next step
// reads at the top of that step, just before its use, and the head start is gone.
#define ARES_HT_LOADS_STARTED() asm volatile("" : : : "memory")

// The pieces of 16 bytes of a stage of ROWS rows that a thread carries from global to shared
// memory. With fewer pieces than threads, several carry the same one.
template <int ROWS>
struct ErCarry {
    static constexpr int PIECES = ROWS * (ARES_HT_ROW / 16);
    static constexpr int MINE = (PIECES + ARES_ER_THREADS - 1) / ARES_ER_THREADS;
    const uint8_t* from[MINE];
    uint32_t to[MINE];
    // The compiler's own vector: HIP's uint4 is a union, which it left in scratch memory here.
    using Piece = uint32_t __attribute__((ext_vector_type(4)));
    Piece v[MINE];

    // `row_of(r)` is the global address of row `r`'s first value.
    template <class F>
    __device__ __forceinline__ void init(const F& row_of) {
#pragma unroll
        for (int m = 0; m < MINE; m++) {
            const uint32_t i = (threadIdx.x + ARES_ER_THREADS * m) % PIECES;
            from[m] = row_of(i >> 3) + 16 * (i & 7);
            to[m] = (i >> 3) * ARES_HT_ROW + 16 * ares_ht_place(i >> 3, i & 7);
        }
    }
    __device__ __forceinline__ void load(uint32_t step) {
#pragma unroll
        for (int m = 0; m < MINE; m++) {
            v[m] = *reinterpret_cast<const Piece*>(from[m] + static_cast<size_t>(step) * ARES_HT_ROW);
        }
    }
    __device__ __forceinline__ void store(uint32_t stage) const {
#pragma unroll
        for (int m = 0; m < MINE; m++) {
            *reinterpret_cast<ARES_HIP_LDS Piece*>(stage + to[m]) = v[m];
        }
    }
};

template <class T, class P, int NB>
static __device__ __forceinline__ void ares_er_gate_up_amd(
    const uint64_t* __restrict__ expert_addr, uint32_t up_offset, uint8_t* plan_bytes, const __half* __restrict__ xh,
    const float* __restrict__ xscale, __half* __restrict__ hidden, float* __restrict__ hscale, uint32_t n_embd, uint32_t n_ff,
    uint32_t n_experts, uint32_t n_pairs, const float4* __restrict__ expert_factors, uint32_t act, float clamp) {
    const bool gated = act == ARES_ACT_SWIGLU;
    constexpr uint32_t NMAX = 8 * NB;
    constexpr int NC = (NB + 1) / 2;       // groups of columns
    constexpr int C = NB == 1 ? 8 : 16;    // columns of a group that exist
    constexpr uint32_t STAGE_BYTES = NMAX * ARES_HT_ROW;
    extern __shared__ __align__(16) uint8_t smem[];
    uint8_t* tab = smem;
    const uint32_t stages = ares_hip_lds(smem) + T::TABLE_BYTES;
    uint32_t* rows_sm = reinterpret_cast<uint32_t*>(smem + T::TABLE_BYTES + 2 * STAGE_BYTES);
    float* redmax = reinterpret_cast<float*>(rows_sm + NMAX);

    const AresErPlan plan(plan_bytes, n_experts, n_pairs, NMAX);
    if (blockIdx.x >= plan.header()->n_items) {
        return;
    }
    const AresErItem item = plan.items()[blockIdx.x];
    const uint64_t addr = expert_addr[item.expert];
    if (addr == 0) {
        if (blockIdx.y == 0 && threadIdx.x == 0) {
            atomicAdd(&plan.header()->missing_pairs, item.count);
            plan.missing()[item.expert] = 1;
        }
        return;
    }

    const uint32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const uint32_t row = lane & 15, half = lane >> 4;
    const uint32_t count = item.count;
    const uint32_t tile = blockIdx.y;
    const uint32_t steps = n_embd >> 6;
    const size_t pitch = ares_er_act_pitch(n_embd);

    // The rows of the item; the places behind its last pair repeat it, and nothing of those
    // columns is stored.
    for (uint32_t i = threadIdx.x; i < NMAX; i += ARES_ER_THREADS) {
        rows_sm[i] = plan.pair_row()[item.first + min(i, count - 1)];
    }
    T::init(tab);
    __syncthreads();

    ErCarry<NMAX> acts;
    acts.init([&](uint32_t r) {
        return reinterpret_cast<const uint8_t*>(xh + static_cast<size_t>(rows_sm[r]) * pitch);
    });

    const uint8_t* gate = ares_hip_global(reinterpret_cast<const uint8_t*>(addr));
    const size_t row_bytes = static_cast<size_t>(n_embd / T::BLOCK_VALUES) * (T::BLOCK_BYTES);
    const uint32_t row0 = tile * 64 + warp * 16;
    const uint8_t* wrow[2] = {gate + (row0 + row) * row_bytes, gate + up_offset + (row0 + row) * row_bytes};

    typename P::template Sum<C> sum[2][NC];
#pragma unroll
    for (int nc = 0; nc < NC; nc++) {
        P::zero(sum[0][nc]);
        P::zero(sum[1][nc]);
    }

    acts.load(0);
    acts.store(stages);
    acts.load(min(1u, steps - 1));
    typename T::Raw raw[2] = {T::load(wrow[0], half), T::load(wrow[1], half)};

    for (uint32_t c = 0; c < steps; c++) {
        ares_hip_sync_shared();
        acts.store(stages + ((c + 1) & 1) * STAGE_BYTES);
        acts.load(min(c + 2, steps - 1));
        const uint32_t ahead = 2 * min(c + 1, steps - 1) + half;
        const typename T::Raw next[2] = {T::load(wrow[0], ahead), T::load(wrow[1], ahead)};
        ARES_HT_LOADS_STARTED();
        const typename T::Scales sc[2] = {T::scales(raw[0], tab), T::scales(raw[1], tab)};
        const uint32_t stage = stages + (c & 1) * STAGE_BYTES;
#pragma unroll
        for (int l = 0; l < 4; l++) {
            uint32_t h[2][4];
            T::group(raw[0], sc[0], l, tab, h[0]);
            T::group(raw[1], sc[1], l, tab, h[1]);
            const typename P::A a[2] = {P::weights(h[0]), P::weights(h[1])};
#pragma unroll
            for (int nc = 0; nc < NC; nc++) {
                typename P::template Sum<C>* const s[2] = {&sum[0][nc], &sum[1][nc]};
                P::add(s, a, stage + nc * 16 * ARES_HT_ROW, T::piece(0, l), T::piece(1, l));
            }
        }
        raw[0] = next[0];
        raw[1] = next[1];
    }

    // The hidden values of the rows g and g + 8, g = 4 half + i: silu(gate) * up, or without a
    // gate those of the two halves of up's rows, the second half's in `n0` and `n1`.
    const float3 by = ares_expert_factors<T>(expert_factors, item.expert);
    float h0[NC][4], h1[NC][4], n0[NC][4], n1[NC][4];
#pragma unroll
    for (int nc = 0; nc < NC; nc++) {
        if (nc * 16u < count) {
            const uint32_t col = nc * 16 + row;
            const float s = col < count ? xscale[rows_sm[col < NMAX ? col : 0]] : 0.0f;
            const float sg = s * by.x, su = s * by.y;
            float g0[4], g1[4], u0[4], u1[4];
            P::rows(sum[0][nc], g0, g1);
            P::rows(sum[1][nc], u0, u1);
#pragma unroll
            for (int i = 0; i < 4; i++) {
                const float a0 = g0[i] * sg, b0 = u0[i] * su, a1 = g1[i] * sg, b1 = u1[i] * su;
                h0[nc][i] = gated ? ares_act_swiglu(a0, b0, clamp) : ares_act_squared_relu(a0, clamp);
                h1[nc][i] = gated ? ares_act_swiglu(a1, b1, clamp) : ares_act_squared_relu(a1, clamp);
                n0[nc][i] = gated ? 0.0f : ares_act_squared_relu(b0, clamp);
                n1[nc][i] = gated ? 0.0f : ares_act_squared_relu(b1, clamp);
            }
        }
    }
    for (uint32_t part = 0; part < (gated ? 1u : 2u); part++) {
        if (part != 0) {
            // The largest values of the first part have been read.
            __syncthreads();
        }
#pragma unroll
        for (int nc = 0; nc < NC; nc++) {
            if (nc * 16u < count) {
                const uint32_t col = nc * 16 + row;
                float m = 0.0f;
#pragma unroll
                for (int i = 0; i < 4; i++) {
                    if (part != 0) {
                        h0[nc][i] = n0[nc][i];
                        h1[nc][i] = n1[nc][i];
                    }
                    m = fmaxf(m, fmaxf(fabsf(h0[nc][i]), fabsf(h1[nc][i])));
                }
                m = fmaxf(m, ares_ht_other(m, 16));
                if (half == 0 && col < count) {
                    redmax[warp * NMAX + col] = m;
                }
            }
        }
        __syncthreads();
#pragma unroll
        for (int nc = 0; nc < NC; nc++) {
            const uint32_t col = nc * 16 + row;
            if (col < count) {
                const float m = fmaxf(fmaxf(redmax[col], redmax[NMAX + col]), fmaxf(redmax[2 * NMAX + col], redmax[3 * NMAX + col]));
                int ex = 0;
                if (m > 0.0f && isfinite(m)) {
                    frexpf(m, &ex);
                    ex = max(-100, min(100, ex));
                }
                const float inv = ldexpf(1.0f, -ex);
                const uint32_t pos = item.first + col;
                const size_t at = static_cast<size_t>(pos) * n_ff + part * (n_ff >> 1) + row0;
                __half2* dst = reinterpret_cast<__half2*>(hidden + at) + 4 * half;
#pragma unroll
                for (int i = 0; i < 4; i++) {
                    dst[i] = __floats2half2_rn(h0[nc][i] * inv, h1[nc][i] * inv);
                }
                if (warp == 0 && half == 0) {
                    hscale[static_cast<size_t>(tile + part * (n_ff >> 7)) * n_pairs + pos] = ldexpf(1.0f, ex);
                }
            }
        }
    }
}

// The down decoder `D` of expertrows_down.cuh for a lane that takes the 32 values of half `h`
// of every 64: load(row, b, h) and decode(raw, b, h, tab, w) into two runs of 16 values, each
// eight f16 pairs (value j, value j + 8); run_at(h, u) says which 16 of the 64 run `u` is.
template <class D>
struct ErHalfOf;

template <>
struct ErHalfOf<ErQ20> {
    struct Raw {
        ErQ20::Raw r[2];
    };
    static __device__ __forceinline__ uint32_t run_at(uint32_t h, uint32_t u) { return 2 * h + u; }
    static __device__ __forceinline__ Raw load(const uint8_t* row, uint32_t b, uint32_t h) {
        return {{ErQ20::load(row, b, 2 * h), ErQ20::load(row, b, 2 * h + 1)}};
    }
    static __device__ __forceinline__ void decode(const Raw& r, uint32_t, uint32_t, const uint8_t* tab, uint32_t (&w)[2][8]) {
        ErQ20::decode(r.r[0], tab, w[0]);
        ErQ20::decode(r.r[1], tab, w[1]);
    }
};

template <class D, class P, int NB>
static __device__ __forceinline__ void ares_er_down_amd(
    const uint64_t* __restrict__ expert_addr, uint32_t down_offset, uint8_t* plan_bytes, const __half* __restrict__ hidden,
    const float* __restrict__ hscale, const float* __restrict__ factors, unsigned long long* __restrict__ sum,
    float* __restrict__ scratch, uint32_t n_ff, uint32_t n_embd, uint32_t n_experts, uint32_t n_pairs, uint32_t atomic,
    const float4* __restrict__ expert_factors) {
    using H = ErHalfOf<D>;
    constexpr uint32_t NMAX = 8 * NB;
    constexpr int NC = (NB + 1) / 2;
    constexpr int C = NB == 1 ? 8 : 16;
    // A stage: the hidden values of the rows, then the scale of each row's 64 values.
    constexpr uint32_t STAGE_BYTES = NMAX * (ARES_HT_ROW + 4);
    extern __shared__ __align__(16) uint8_t smem[];
    uint8_t* tab = smem;
    const uint32_t stages = ares_hip_lds(smem) + D::TABLE_BYTES;
    uint32_t* rows_sm = reinterpret_cast<uint32_t*>(smem + D::TABLE_BYTES + 2 * STAGE_BYTES);
    float* weight_sm = reinterpret_cast<float*>(rows_sm + NMAX);

    const AresErPlan plan(plan_bytes, n_experts, n_pairs, NMAX);
    if (blockIdx.x >= plan.header()->n_items) {
        return;
    }
    const AresErItem item = plan.items()[blockIdx.x];
    const uint64_t addr = expert_addr[item.expert];
    const uint32_t tile = blockIdx.y;
    const uint32_t count = item.count;
    if (addr == 0) {
        // The sum of the rows that wanted this expert gets nothing from it.
        if (atomic == 0) {
            for (uint32_t i = threadIdx.x; i < count * 64; i += ARES_ER_THREADS) {
                scratch[static_cast<size_t>(item.first + i / 64) * n_embd + tile * 64 + (i & 63)] = 0.0f;
            }
        }
        return;
    }

    const uint32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const uint32_t row = lane & 15, half = lane >> 4;
    const uint32_t steps = n_ff >> 6;

    // As in ares_er_down: a pair's weight carries the power of two of its row's fixed point and
    // the factor of the expert's matrix.
    const float3 by = ares_expert_factors<D>(expert_factors, item.expert);
    for (uint32_t i = threadIdx.x; i < NMAX; i += ARES_ER_THREADS) {
        const uint32_t r = i < count ? plan.pair_row()[item.first + i] : 0;
        rows_sm[i] = r;
        weight_sm[i] = i < count ? ldexpf(plan.pair_weight()[item.first + i] * by.z, ares_er_sum_shift(factors[r])) : 0.0f;
    }
    if (D::TABLE_BYTES > 0) {
        D::init(tab);
    }

    ErCarry<NMAX> acts;
    acts.init([&](uint32_t r) {
        return reinterpret_cast<const uint8_t*>(hidden + static_cast<size_t>(item.first + min(r, count - 1)) * n_ff);
    });
    // The scale of row `scaled` of a stage, carried as the values are.
    const uint32_t scaled = threadIdx.x % NMAX;
    const float* scale_from = hscale + item.first + min(scaled, count - 1);
    const uint32_t scale_to = NMAX * ARES_HT_ROW + 4 * scaled;
    float scale = 0.0f;
    auto load = [&](uint32_t b) {
        acts.load(b);
        scale = scale_from[static_cast<size_t>(b) * n_pairs];
    };
    auto store = [&](uint32_t stage) {
        acts.store(stage);
        *reinterpret_cast<ARES_HIP_LDS float*>(stage + scale_to) = scale;
    };

    const uint8_t* down = ares_hip_global(reinterpret_cast<const uint8_t*>(addr)) + down_offset;
    const size_t row_bytes = static_cast<size_t>(n_ff / D::BLOCK_VALUES) * D::BLOCK_BYTES;
    const uint32_t row0 = tile * 64 + warp * 16;
    const uint8_t* wrow = down + (row0 + row) * row_bytes;

    typename P::template Sum<C> acc[NC];
#pragma unroll
    for (int nc = 0; nc < NC; nc++) {
        P::zero(acc[nc]);
    }

    load(0);
    store(stages);
    load(min(1u, steps - 1));
    typename H::Raw raw = H::load(wrow, 0, half);

    for (uint32_t b = 0; b < steps; b++) {
        ares_hip_sync_shared();
        store(stages + ((b + 1) & 1) * STAGE_BYTES);
        load(min(b + 2, steps - 1));
        const typename H::Raw next = H::load(wrow, min(b + 1, steps - 1), half);
        ARES_HT_LOADS_STARTED();
        uint32_t w[2][8];
        H::decode(raw, b, half, tab, w);
        typename P::A a[4];
#pragma unroll
        for (int l = 0; l < 4; l++) {
            const uint32_t h[4] = {w[l >> 1][4 * (l & 1)], w[l >> 1][4 * (l & 1) + 1], w[l >> 1][4 * (l & 1) + 2],
                                   w[l >> 1][4 * (l & 1) + 3]};
            a[l] = P::weights(h);
        }
        const uint32_t stage = stages + (b & 1) * STAGE_BYTES;
#pragma unroll
        for (int nc = 0; nc < NC; nc++) {
            typename P::template Sum<C> tmp;
            P::zero(tmp);
            typename P::template Sum<C>* const s[1] = {&tmp};
#pragma unroll
            for (int l = 0; l < 4; l++) {
                const typename P::A one[1] = {a[l]};
                P::add(s, one, stage + nc * 16 * ARES_HT_ROW, 2 * H::run_at(0, l >> 1) + (l & 1),
                       2 * H::run_at(1, l >> 1) + (l & 1));
            }
            P::add_scaled(acc[nc], tmp, stage + NMAX * ARES_HT_ROW + 64 * nc);
        }
        raw = next;
    }

#pragma unroll
    for (int nc = 0; nc < NC; nc++) {
        if (nc * 16u < count) {
            float v0[4], v1[4];
            P::rows(acc[nc], v0, v1);
            const uint32_t col = nc * 16 + row;
            if (col < count) {
                const float w = weight_sm[col];
                const uint32_t at = row0 + 4 * half;
                if (atomic != 0) {
                    int high[4][2];
#pragma unroll
                    for (int i = 0; i < 4; i++) {
                        high[i][0] = ares_er_sum_low(sum, n_embd, rows_sm[col], at + i, ares_er_fixed(v0[i] * w));
                        high[i][1] = ares_er_sum_low(sum, n_embd, rows_sm[col], at + 8 + i, ares_er_fixed(v1[i] * w));
                    }
#pragma unroll
                    for (int i = 0; i < 4; i++) {
                        ares_er_sum_high(sum, n_embd, rows_sm[col], at + i, high[i][0]);
                        ares_er_sum_high(sum, n_embd, rows_sm[col], at + 8 + i, high[i][1]);
                    }
                } else {
                    float* dst = scratch + static_cast<size_t>(item.first + col) * n_embd + at;
#pragma unroll
                    for (int i = 0; i < 4; i++) {
                        dst[i] = v0[i] * w;
                        dst[8 + i] = v1[i] * w;
                    }
                }
            }
        }
    }
}

// The kernels of expertrows_gate_up.cuh and expertrows_down.cuh, named and launched as there:
// on the matrix cores where the target has them (`ErProduct`). `STAGES` is NVIDIA's; both kernels
// here have two of 64 values.
//
// Dynamic shared memory: gate and up T::TABLE_BYTES + 8 NB * 276, down D::TABLE_BYTES +
// 8 NB * 272 bytes (src/experts.rs).
#define ARES_ER_GATE_UP_KERNEL(NAME, T, NB, STAGES)                                              \
    extern "C" __global__ void __launch_bounds__(ARES_ER_THREADS) NAME(ARES_ER_GATE_UP_PARAMS) { \
        ares_er_gate_up_amd<T, ErProduct, NB>(ARES_ER_GATE_UP_ARGS);                             \
    }
#define ARES_ER_DOWN_KERNEL(NAME, D, NB, STAGES)                                                           \
    extern "C" __global__ void __launch_bounds__(ARES_ER_THREADS) NAME(                                    \
        const uint64_t* expert_addr, uint32_t down_offset, uint8_t* plan, const __half* hidden, const float* hscale, \
        const float* factors, unsigned long long* sum, float* scratch, uint32_t n_ff, uint32_t n_embd,        \
        uint32_t n_experts, uint32_t n_pairs, uint32_t atomic, const float4* expert_factors) {             \
        ares_er_down_amd<D, ErProduct, NB>(expert_addr, down_offset, plan, hidden, hscale, factors, sum, scratch, \
                                           n_ff, n_embd, n_experts, n_pairs, atomic, expert_factors);      \
    }
