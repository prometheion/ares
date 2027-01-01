// Down of the items of a plan on the tensor cores, with the router weights and the sum
// into the rows' sums of the routed experts:
//
//   sum[row] += sum over the row's picks of weight * (down_e hidden[pair])
//
// A thread block takes an item and 64 of the n_embd output values, a warp 16 of them
// (rows g and g + 8 of its slab). The weights are the A operand again, Q2_0 decoded in
// registers: thread t of a quad takes values 16 t to 16 t + 15 of every block of 64
// as one word of codes, and the hidden values (the B operand, a block of 64 per stage,
// 128 bytes a row) are stored in the order that makes the word's half2 (value j, value
// j + 8) the pair of the operand registers (the gate and up kernel writes them so).
//
// The block of 64 values is also what a power of two scale of the hidden values
// covers, so the four `mma` of a block start from zero and their sum is multiplied by
// the column's scale as it is added to the accumulators. The weights carry their own
// block scale d: the decoded value (code - 1) * d is exact in f16.
//
// A type `D` of the down kernel provides:
//   BLOCK_VALUES, BLOCK_BYTES, TABLE_BYTES, init(tab)   as in expertrows_types.cuh
//   Raw load(row, b, t)      the global loads of values 16 t to 16 t + 15 of the 64 values
//                            `b` of a row
//   decode(raw, tab, w)      those 16 values as 8 f16 pairs (value j, value j + 8)
// ErQ20 below is written for this kernel (the type of the model the kernels were made
// for); expertrows_mm.cuh makes one of any item decoder of the dense tile kernels.
//
// The experts' outputs are added to the rows with atomic adds of weight * value into the row
// of `sum` (`atomic` 1), in fixed point: 64-bit integers in units of a row's own size
// (ares_er_sum_shift), each in two words (ares_er_sum_low). Integers add up to the same bits in any order, so the sum of a row's
// picks does not depend on the schedule, on which round of a layer (`mixture/misses.rs`)
// computed which expert, or on when the CPU's sums came (ares_er_sum_add); the row's sum is
// rounded to f32 once and added to the layer's output at the end of the layer
// (ares_er_sum_fold). With f32 `red.add` the sum differed in its last bits from run to run,
// and the 35B carried that over a prompt of a few thousand rows to another first token
// (#362). The kernel keeps the branch of the ordered sum the engine had
// (`atomic` 0: the value, in the units of its row's sum, into `scratch[pair][n_embd]`), which
// the host never takes since
// 2026-11-24: without it nvcc lays out the kernel of 16 pairs of ErQ20 in 64 registers
// instead of 70, and that kernel was 5 % slower (examples/expert_types_bench, Q2_0 down at
// 64 rows on an RTX 4070). To go in the pass over all kernels, with a measured layout.
#pragma once

#include "expertrows_gate_up.cuh"

// The fixed point of a row's sum: a unit of the integer is 4^e / 2^ARES_ER_SUM_BITS of
// value, where 2^e is the power of two the row's activations were divided by (their largest
// magnitude lies in [2^(e - 1), 2^e), `layer_act_f16.cuh`). The experts' output grows as the
// square of their input (gate times up), so a row's sum holds up to 2^31 times 4^e in
// magnitude, to 4^e / 2^32, whatever the size of the row: far more than f32 keeps of a
// product of f16 values, and far more than an expert's output reaches (a few times 4^e).
#define ARES_ER_SUM_BITS 32

// The power of two a value of a row whose activations were divided by `factor` is multiplied
// by to be in the units of its sum (e kept within what f32 holds of 2^(32 - 2 e)).
static __device__ __forceinline__ int ares_er_sum_shift(float factor) {
    const int e = max(-47, min(79, ilogbf(factor)));
    return ARES_ER_SUM_BITS - 2 * e;
}

// `v`, in the units of its row's sum already, rounded to the nearest unit. What no sum holds
// becomes the largest magnitude there is, and a NaN the lowest number, so that an output that
// overflowed shows in the row.
static __device__ __forceinline__ unsigned long long ares_er_fixed(float v) {
#if ARES_HIP
    // AMD's cards have no such conversion, and clang's own makes 0 of a NaN.
    if (!(fabsf(v) < 0x1p63f)) {
        return v > 0.0f ? 0x7FFFFFFFFFFFFFFFull : 0x8000000000000000ull;
    }
#endif
    return static_cast<unsigned long long>(__float2ll_rn(v));
}

// A value of a row's sum is 64 bits in two words: a row of `sum` has the low words of its `n_embd`
// values, then the high ones. What is added is nearly always below 2^31, so a high word is read and
// written for few of the sums. The two words are the 64 bits a whole add gives, in any order of the adds,
// and a layer of many rows moves half the bytes: the sums of 8192 rows of 2048 values are 134 MB, which
// no L2 cache holds (docs/dev/experiments/expert-int8.md).
//
// Adds the low word of `v` to value `i` of row `row`. Returns what its high word gets, for
// ares_er_sum_high: a kernel starts all its low words before it waits for the first.
static __device__ __forceinline__ int ares_er_sum_low(unsigned long long* sum, uint32_t n_embd, uint32_t row, uint32_t i,
                                                      unsigned long long v) {
    const int low = static_cast<int>(v);
    const int high = static_cast<int>((v - static_cast<unsigned long long>(static_cast<long long>(low))) >> 32);
    const int old = atomicAdd(reinterpret_cast<int*>(sum + static_cast<size_t>(row) * n_embd) + i, low);
    const int now = static_cast<int>(static_cast<uint32_t>(old) + static_cast<uint32_t>(low));
    // A low word that wrapped carries.
    return high + (((old ^ now) & (low ^ now)) < 0 ? (low < 0 ? -1 : 1) : 0);
}

static __device__ __forceinline__ void ares_er_sum_high(unsigned long long* sum, uint32_t n_embd, uint32_t row, uint32_t i,
                                                        int high) {
    if (high != 0) {
        atomicAdd(reinterpret_cast<int*>(sum + static_cast<size_t>(row) * n_embd) + n_embd + i, high);
    }
}

// Q2_0: 64 values in 18 bytes: f16 d, 16 bytes of 2-bit codes, value j in byte j / 4 at
// shift 2 (j % 4); value = d * (code - 1).
struct ErQ20 {
    static constexpr uint32_t BLOCK_VALUES = 64;
    static constexpr uint32_t BLOCK_BYTES = 18;
    static constexpr uint32_t TABLE_BYTES = 0;
    static __device__ __forceinline__ void init(uint8_t*) {}

    struct Raw {
        uint32_t codes, d;
    };

    // The words of block `b` of the row that thread `t` of a quad decodes.
    static __device__ __forceinline__ Raw load(const uint8_t* row, uint32_t b, uint32_t t) {
        const uint8_t* blk = row + static_cast<size_t>(b) * BLOCK_BYTES;
        Raw r;
        r.codes = ares_ld_stream_u32_a2(blk + 2 + 4 * t);
        r.d = ares_ld_stream_u16(blk);
        return r;
    }

    // The 16 values as 8 half2: (value j, value 8 + j).
    static __device__ __forceinline__ void decode(const Raw& r, const uint8_t*, uint32_t (&w)[8]) {
        const uint32_t d2 = r.d | (r.d << 16);
#pragma unroll
        for (int j = 0; j < 8; j++) {
            const uint32_t h = ((r.codes >> (2 * j)) & 0x00030003u) | 0x64006400u;
            w[j] = ares_er_h2_mul(ares_er_h2_sub(h, 0x64016401u), d2);
        }
    }
};

#if ARES_HIP
#include "hip/expert_rows.cuh"
#else
template <class D, int NB, int STAGES>
static __device__ __forceinline__ void ares_er_down(
    const uint64_t* __restrict__ expert_addr, uint32_t down_offset, uint8_t* plan_bytes, const __half* __restrict__ hidden,
    const float* __restrict__ hscale, const float* __restrict__ factors, unsigned long long* __restrict__ sum,
    float* __restrict__ scratch, uint32_t n_ff, uint32_t n_embd, uint32_t n_experts, uint32_t n_pairs, uint32_t atomic,
    const float4* __restrict__ expert_factors) {
    constexpr uint32_t NMAX = 8 * NB;
    constexpr uint32_t STAGE_BYTES = NMAX * 128;
    extern __shared__ __align__(16) uint8_t dyn_smem[];
    uint8_t* tab = dyn_smem;
    uint8_t* smem = dyn_smem + D::TABLE_BYTES;
    uint32_t* rows_sm = reinterpret_cast<uint32_t*>(smem + STAGES * STAGE_BYTES);
    float* weight_sm = reinterpret_cast<float*>(rows_sm + NMAX);

    const AresErPlan plan(plan_bytes, n_experts, n_pairs, NMAX);
    if (blockIdx.y >= plan.header()->n_items) {
        return;
    }
    const AresErItem item = plan.items()[blockIdx.y];
    const uint64_t addr = expert_addr[item.expert];
    const uint32_t tile = blockIdx.x;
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
    const uint32_t g = lane >> 2, t = lane & 3;
    const uint32_t nb_act = (count + 7) >> 3;
    const uint32_t n_blocks = n_ff >> 6;

    // A pair's weight carries the power of two of its row's fixed point (ares_er_sum_shift),
    // so its products come out in the units of the row's sum, and the factor of the expert's matrix.
    const float3 by = ares_expert_factors<D>(expert_factors, item.expert);
    for (uint32_t i = threadIdx.x; i < NMAX; i += ARES_ER_THREADS) {
        const uint32_t row = i < count ? plan.pair_row()[item.first + i] : 0;
        rows_sm[i] = row;
        weight_sm[i] = i < count ? ldexpf(plan.pair_weight()[item.first + i] * by.z, ares_er_sum_shift(factors[row])) : 0.0f;
    }
    if (D::TABLE_BYTES > 0) {
        D::init(tab);
    }
    __syncthreads();

    // Block `b` of the item's hidden values into stage `stage`.
    auto issue = [&](uint32_t b, uint32_t stage) {
        uint8_t* dst = smem + stage * STAGE_BYTES;
        for (uint32_t idx = threadIdx.x; idx < NMAX * 8; idx += ARES_ER_THREADS) {
            const uint32_t r = idx >> 3, q = idx & 7;
            const bool live = r < count;
            const __half* src = hidden + static_cast<size_t>(item.first + r) * n_ff + 64 * b + 8 * q;
            ares_er_cp16(dst + r * 128 + 16 * (q ^ (r & 1)), live ? src : hidden, live ? 16 : 0);
        }
    };

    const uint8_t* down = reinterpret_cast<const uint8_t*>(addr) + down_offset;
    const size_t row_bytes = static_cast<size_t>(n_ff / D::BLOCK_VALUES) * D::BLOCK_BYTES;
    const uint32_t row0 = tile * 64 + warp * 16;
    const uint8_t* wrow[2] = {down + (row0 + g) * row_bytes, down + (row0 + g + 8) * row_bytes};

    float acc[NB][4];
#pragma unroll
    for (int nb = 0; nb < NB; nb++) {
#pragma unroll
        for (int i = 0; i < 4; i++) {
            acc[nb][i] = 0.0f;
        }
    }

#pragma unroll
    for (uint32_t s = 0; s < STAGES - 1; s++) {
        if (s < n_blocks) {
            issue(s, s);
        }
        ares_er_cp_commit();
    }
    typename D::Raw raw[2];
    float2 scale[NB];
#pragma unroll
    for (int s = 0; s < 2; s++) {
        raw[s] = D::load(wrow[s], 0, t);
    }
#pragma unroll
    for (int nb = 0; nb < NB; nb++) {
        const uint32_t col = nb * 8 + 2 * t;
        scale[nb] = make_float2(col < count ? hscale[item.first + col] : 0.0f, col + 1 < count ? hscale[item.first + col + 1] : 0.0f);
    }

    for (uint32_t b = 0; b < n_blocks; b++) {
        ares_er_cp_wait<STAGES - 2>();
        __syncthreads();
        if (b + STAGES - 1 < n_blocks) {
            issue(b + STAGES - 1, (b + STAGES - 1) % STAGES);
        }
        ares_er_cp_commit();

        typename D::Raw next[2];
        float2 next_scale[NB];
        if (b + 1 < n_blocks) {
#pragma unroll
            for (int s = 0; s < 2; s++) {
                next[s] = D::load(wrow[s], b + 1, t);
            }
#pragma unroll
            for (int nb = 0; nb < NB; nb++) {
                const uint32_t col = nb * 8 + 2 * t;
                const float* hs = hscale + static_cast<size_t>(b + 1) * n_pairs + item.first + col;
                next_scale[nb] = make_float2(col < count ? hs[0] : 0.0f, col + 1 < count ? hs[1] : 0.0f);
            }
        }
        uint32_t w0[8], w1[8];
        D::decode(raw[0], tab, w0);
        D::decode(raw[1], tab, w1);
        const uint8_t* stage = smem + (b % STAGES) * STAGE_BYTES;
#pragma unroll
        for (int nb = 0; nb < NB; nb++) {
            if (nb < static_cast<int>(nb_act)) {
                const uint8_t* row = stage + (nb * 8 + g) * 128;
                const uint4 p = ares_er_lds128(row + 16 * ((2 * t) ^ (g & 1)));
                const uint4 q = ares_er_lds128(row + 16 * ((2 * t + 1) ^ (g & 1)));
                float tmp[4];
                ares_er_mma0(tmp, w0[0], w1[0], w0[1], w1[1], p.x, p.y);
                ares_er_mma(tmp, w0[2], w1[2], w0[3], w1[3], p.z, p.w);
                ares_er_mma(tmp, w0[4], w1[4], w0[5], w1[5], q.x, q.y);
                ares_er_mma(tmp, w0[6], w1[6], w0[7], w1[7], q.z, q.w);
                acc[nb][0] = fmaf(tmp[0], scale[nb].x, acc[nb][0]);
                acc[nb][1] = fmaf(tmp[1], scale[nb].y, acc[nb][1]);
                acc[nb][2] = fmaf(tmp[2], scale[nb].x, acc[nb][2]);
                acc[nb][3] = fmaf(tmp[3], scale[nb].y, acc[nb][3]);
            }
        }
        if (b + 1 < n_blocks) {
#pragma unroll
            for (int s = 0; s < 2; s++) {
                raw[s] = next[s];
            }
#pragma unroll
            for (int nb = 0; nb < NB; nb++) {
                scale[nb] = next_scale[nb];
            }
        }
    }
    ares_er_cp_wait<0>();

    int high[2 * NB][2];
#pragma unroll
    for (int i = 0; i < 2 * NB; i++) {
        const uint32_t col = (i >> 1) * 8 + 2 * t + (i & 1);
        if (col < count) {
#pragma unroll
            for (int k = 0; k < 2; k++) {
                const float v = acc[i >> 1][2 * k + (i & 1)] * weight_sm[col];
                if (atomic != 0) {
                    high[i][k] = ares_er_sum_low(sum, n_embd, rows_sm[col], row0 + g + 8 * k, ares_er_fixed(v));
                } else {
                    scratch[static_cast<size_t>(item.first + col) * n_embd + row0 + g + 8 * k] = v;
                }
            }
        }
    }
    if (atomic != 0) {
#pragma unroll
        for (int i = 0; i < 2 * NB; i++) {
            const uint32_t col = (i >> 1) * 8 + 2 * t + (i & 1);
            if (col < count) {
#pragma unroll
                for (int k = 0; k < 2; k++) {
                    ares_er_sum_high(sum, n_embd, rows_sm[col], row0 + g + 8 * k, high[i][k]);
                }
            }
        }
    }
}

// Defines the down kernel `NAME` for the type `D`: `NB` blocks of 8 pairs, `STAGES` stages
// of hidden values. The host passes `atomic` 1 and no scratch (see the top of the file).
//
// Grid: (n_embd / 64, items of the plan or more): the blocks of an item run together and find its hidden
// values, which each of them reads whole, in the L2 cache; block: ARES_ER_THREADS; dynamic shared
// memory: D::TABLE_BYTES + STAGES * 8 NB * 128 + 8 NB * 8 bytes.
#define ARES_ER_DOWN_KERNEL(NAME, D, NB, STAGES)                                                               \
    extern "C" __global__ void __launch_bounds__(ARES_ER_THREADS) NAME(                                        \
        const uint64_t* expert_addr, uint32_t down_offset, uint8_t* plan, const __half* hidden, const float* hscale, \
        const float* factors, unsigned long long* sum, float* scratch, uint32_t n_ff, uint32_t n_embd,        \
        uint32_t n_experts, uint32_t n_pairs, uint32_t atomic, const float4* expert_factors) {                 \
        ares_er_down<D, NB, STAGES>(expert_addr, down_offset, plan, hidden, hscale, factors, sum, scratch, n_ff, \
                                    n_embd, n_experts, n_pairs, atomic, expert_factors);                       \
    }
#endif  // ARES_HIP

// The down kernels of a type by tile, with 4 stages each.
#define ARES_ER_DOWN_SIZES(PREFIX, D)                             \
    ARES_ER_DOWN_KERNEL(PREFIX##_n1, D, 1, 4)                     \
    ARES_ER_DOWN_KERNEL(PREFIX##_n2, D, 2, 4)                     \
    ARES_ER_DOWN_KERNEL(PREFIX##_n4, D, 4, 4)                     \
    ARES_ER_DOWN_KERNEL(PREFIX##_n8, D, 8, 4)
