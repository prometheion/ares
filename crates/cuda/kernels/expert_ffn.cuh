// The routed experts of a layer for the rows of a decode step:
//
//   f(e)   = down_e @ (silu(gate_e @ m) * (up_e @ m))      or, without a gate,
//   f(e)   = down_e @ squared_relu(up_e @ m)               (expert_act.cuh)
//   out[b] += sum over the experts e of row b of wt[b][e] * f(e)
//
// in two launches that read each picked expert's weights once, however many
// rows picked it. The weights are the file's quantized bytes in the expert's
// slot; the products are the integer dot products of the decode family
// (mmvq.cuh) with the decoders of the weight types (`T::load_w`, `T::load_a`,
// `T::dot_acc`), so a type that has a decode kernel can be an expert's type, and
// every one is (experts.cu); the float types through EngExpertFloat below.
//
// 1. ares_expert_gate_up_<type>: a thread block per picked expert and 32
//    rows of its pair of matrices. A warp reads row j of the gate and row j of
//    the up matrix together, both against the same activations, and leaves the
//    two sums of every row of the step that picked the expert in shared memory.
//    Behind the barrier the block makes silu(gate) * up of them and quantizes
//    its 32 values per row for the down product, in the format of
//    quantize_act.cuh (int8 with a scale per 32), so no kernel sits between the
//    two. The activation stands there and not in the loop over the rows, where a
//    branch over its form cost some kernels twice the registers.
//    An expert without a gate is stored as the two halves of up's rows
//    (ExpertShape::pair_rows): the same loop has the sums of row j and of row
//    n_ff / 2 + j, and the block quantizes 32 values of each half.
// 2. ares_expert_down_<type>: the layout of the decode kernels (a block per 8
//    output values, a warp per 2). Each warp walks the picked experts in
//    ascending order, multiplies its rows of every down matrix with the
//    hidden values of the rows that picked the expert, and adds the weighted
//    results to the rows' outputs. A row's experts are therefore always added
//    in the same order, whatever else the step computes.
//
// An expert that was picked and has no slot yet is waited for in step 1, by
// the blocks of that expert only, on the device (see expert_layout.cuh); the
// blocks of the experts that are there compute meanwhile. The wait ends with
// the expert's slot, or with the host's claim of the group: then the CPU
// computes the expert, both kernels leave it out, and the down kernel adds
// the host's sum for the rows at its end, waiting for it if it must. A record
// without a missing expert never looks at the host share.
#pragma once

#include "common.cuh"
#include "expert_layout.cuh"
#include "expert_act.cuh"
#include "layer_math.cuh"
#include "mmvq.cuh"
#include "mmvq_float.cuh"

// The float types (F32, F16, BF16) as a type of the decode family, for the experts: a
// "block" is the 32 values that share an activation scale, a lane takes 8 of them with the
// loads of the float weight kernel (`F::load8`, mmvq_float.cuh), and the product is the
// weights as stored times the int8 activations, the sum of a lane's eight scaled once.
// The dense float kernel (ares_mmvf) multiplies the unquantized f32 copy of the activations
// instead; the experts do not, so that gate, up and down of every type compute the same
// thing, W x^ for the rounded activations x^ (the hidden values exist as int8 only), and
// the host can compute an expert of any type with the same result.
//
// The rows of a matrix must be 16-byte aligned: its start is (a slot), and a row of whole
// groups of 32 values is 64 or 128 bytes a group.
template <class F>
struct EngExpertFloat {
    static constexpr int BLOCK_VALUES = 32;
    static constexpr int BLOCK_BYTES = 32 * F::ELEM_BYTES;
    static constexpr int LANES = 4;
    static constexpr int SMEM_BYTES = 0;
    static __device__ __forceinline__ void init(uint8_t*, uint32_t, uint32_t) {}

    struct W {
        float v[8];
    };
    struct A {
        uint2 q;
        float d;
    };

    static __device__ __forceinline__ W load_w(const uint8_t* blk, uint32_t slot, const uint8_t*) {
        W w;
        F::load8(blk + static_cast<size_t>(8 * slot) * F::ELEM_BYTES, w.v);
        return w;
    }

    static __device__ __forceinline__ A load_a(const int8_t* q, const float2* ds, uint32_t slot) {
        A a;
        a.q = *reinterpret_cast<const uint2*>(q + 8 * slot);
        a.d = ds->x;
        return a;
    }

    static __device__ __forceinline__ void dot_acc(float& acc, const W& w, const A& a) {
        float t = 0.0f;
#pragma unroll
        for (int k = 0; k < 4; k++) {
            t = fmaf(w.v[k], static_cast<float>(static_cast<int8_t>(a.q.x >> (8 * k))), t);
        }
#pragma unroll
        for (int k = 0; k < 4; k++) {
            t = fmaf(w.v[4 + k], static_cast<float>(static_cast<int8_t>(a.q.y >> (8 * k))), t);
        }
        acc = fmaf(t, a.d, acc);
    }
};

// The dot products of `ROWS` weight rows with the activation rows named in
// `mask`, added to `acc`: the inner loop of ares_mmvq, with the activation
// row of batch entry b at index `arow[b]` of the arrays at `q0` and `ds0`. The
// mask names rows below NB: the loop over the rows is unrolled and its test of
// the mask compiled into predicates, so every one of NB rows issues its loads
// and products for every expert, used or not, and a step of one row runs the
// kernels with NB = 1 (RTX 3060, a decode step of Flash-Next: the down products
// of a layer's ten experts were 8.2 million warp instructions with NB = 8).
template <class T, int ROWS, int NB>
static __device__ __forceinline__ void ares_expert_dots(
    const uint8_t* const* wrow, const int8_t* __restrict__ q0, const float2* __restrict__ ds0,
    const uint32_t* arow, uint32_t mask, uint32_t n_in, uint32_t lane, const uint8_t* smem,
    float (&acc)[ROWS][ARES_MAX_BATCH]) {
    const uint32_t blocks_per_row = n_in / T::BLOCK_VALUES;
    const uint32_t groups_per_row = n_in >> 5;
    const uint32_t slot = lane % T::LANES;
    const uint32_t kb_step = 32 / T::LANES;

    constexpr int U = AresUnroll<T>::value;
    uint32_t kb = lane / T::LANES;
    if constexpr (U > 1) {
        for (; kb + (U - 1) * kb_step < blocks_per_row; kb += U * kb_step) {
            typename T::W wr[U][ROWS];
#pragma unroll
            for (int u = 0; u < U; u++) {
#pragma unroll
                for (int r = 0; r < ROWS; r++) {
                    wr[u][r] = T::load_w(wrow[r] + static_cast<size_t>(kb + u * kb_step) * T::BLOCK_BYTES, slot, smem);
                }
            }
#pragma unroll
            for (int b = 0; b < NB; b++) {
                if ((mask >> b) & 1u) {
#pragma unroll
                    for (int u = 0; u < U; u++) {
                        const uint32_t kk = kb + u * kb_step;
                        const typename T::A a = T::load_a(
                            q0 + static_cast<size_t>(arow[b]) * n_in + static_cast<size_t>(kk) * T::BLOCK_VALUES,
                            ds0 + static_cast<size_t>(arow[b]) * groups_per_row +
                                static_cast<size_t>(kk) * (T::BLOCK_VALUES / 32),
                            slot);
#pragma unroll
                        for (int r = 0; r < ROWS; r++) {
                            T::dot_acc(acc[r][b], wr[u][r], a);
                        }
                    }
                }
            }
        }
    }
    for (; kb < blocks_per_row; kb += kb_step) {
        typename T::W wr[ROWS];
#pragma unroll
        for (int r = 0; r < ROWS; r++) {
            wr[r] = T::load_w(wrow[r] + static_cast<size_t>(kb) * T::BLOCK_BYTES, slot, smem);
        }
#pragma unroll
        for (int b = 0; b < NB; b++) {
            if ((mask >> b) & 1u) {
                const typename T::A a = T::load_a(
                    q0 + static_cast<size_t>(arow[b]) * n_in + static_cast<size_t>(kb) * T::BLOCK_VALUES,
                    ds0 + static_cast<size_t>(arow[b]) * groups_per_row +
                        static_cast<size_t>(kb) * (T::BLOCK_VALUES / 32),
                    slot);
#pragma unroll
                for (int r = 0; r < ROWS; r++) {
                    T::dot_acc(acc[r][b], wr[r], a);
                }
            }
        }
    }
}

// The launch shape of the gate and up kernel: 8 warps, each computes 4 of the
// block's 32 hidden values one after the other. Warp w then quantizes row w.
// The plain form has a second shape (ares_expert_gate_up with WARPS 4 and P 2):
// 4 warps of 8 values, two of them at a time, which gives a row the same bits
// (every value is the same warp's sum); which shape runs for a number of rows
// is measured on the device (ExpertKernels::measure in src/experts.rs).
#define ARES_EXPERT_GU_WARPS 8
#define ARES_EXPERT_GU_VALUES 4

static_assert(ARES_EXPERT_GU_WARPS == ARES_MAX_BATCH, "a warp quantizes one row of the step");
static_assert(ARES_EXPERT_GU_WARPS * ARES_EXPERT_GU_VALUES == 32, "a block is one group of 32 values");

// The gate and up products of the whole-row form (ares_expert_gate_up with WHOLE): each group
// of T::LANES lanes of a warp takes its hidden values of the tile one after the other, each
// time the whole gate row and the whole up row, every lane of the group busy (the plain form
// spreads a row over the warp, which leaves lanes idle when a row is not a multiple of
// 32 / T::LANES blocks: 10 blocks of IQ2_XXS over 4 groups of lanes), and computes only the
// rows of the step that picked the expert (`sel`). The two sums of row b go to
// sums[0][b][value] and sums[1][b][value]. The types that use it are those it was measured faster for
// (WHOLE_ROW_GATE_UP in src/experts.rs).
template <class T, int NB>
static __device__ __forceinline__ void ares_expert_gate_up_whole_rows(
    const uint8_t* gate, const uint8_t* up, const int8_t* __restrict__ aq, const float2* __restrict__ ad,
    const uint8_t* smem, uint32_t mask, uint32_t n_in, uint32_t n_ff, uint32_t tile, uint32_t warp,
    uint32_t lane, float (&sums)[2][ARES_MAX_BATCH][32]) {
    constexpr int GPW = 32 / T::LANES;
    constexpr int VPG = 32 / (ARES_EXPERT_GU_WARPS * GPW);
    static_assert(VPG >= 1 && ARES_EXPERT_GU_WARPS * GPW * VPG == 32, "a block is one group of 32 values");
    const uint32_t q = lane / T::LANES;
    const uint32_t sub = lane % T::LANES;
    const uint32_t n_sel = __popc(mask);
    const uint32_t blocks_per_row = n_in / T::BLOCK_VALUES;
    const size_t row_bytes = static_cast<size_t>(blocks_per_row) * T::BLOCK_BYTES;
    const uint32_t groups_per_row = n_in >> 5;
    // The rows that picked the expert, in order.
    uint32_t sel[NB];
#pragma unroll
    for (int i = 0; i < NB; i++) {
        sel[i] = NB == 1 ? 0u : (i < static_cast<int>(n_sel) ? __fns(mask, 0, i + 1) : 0u);
    }
    constexpr int U = AresUnroll<T>::value;
#pragma unroll
    for (int v = 0; v < VPG; v++) {
        const uint32_t in_tile = (warp * GPW + q) * VPG + v;
        const uint32_t j = min(tile * 32 + in_tile, n_ff - 1);
        const uint8_t* grow = gate + j * row_bytes;
        const uint8_t* urow = up + j * row_bytes;
        float accg[NB], accu[NB];
#pragma unroll
        for (int i = 0; i < NB; i++) {
            accg[i] = 0.0f;
            accu[i] = 0.0f;
        }
        uint32_t kb = 0;
        for (; kb + U <= blocks_per_row; kb += U) {
            typename T::W wg[U], wu[U];
#pragma unroll
            for (int u = 0; u < U; u++) {
                wg[u] = T::load_w(grow + static_cast<size_t>(kb + u) * T::BLOCK_BYTES, sub, smem);
                wu[u] = T::load_w(urow + static_cast<size_t>(kb + u) * T::BLOCK_BYTES, sub, smem);
            }
#pragma unroll
            for (int i = 0; i < NB; i++) {
                if (i < static_cast<int>(n_sel)) {
#pragma unroll
                    for (int u = 0; u < U; u++) {
                        const uint32_t kk = kb + u;
                        const typename T::A a = T::load_a(
                            aq + static_cast<size_t>(sel[i]) * n_in + static_cast<size_t>(kk) * T::BLOCK_VALUES,
                            ad + static_cast<size_t>(sel[i]) * groups_per_row + static_cast<size_t>(kk) * (T::BLOCK_VALUES / 32),
                            sub);
                        T::dot_acc(accg[i], wg[u], a);
                        T::dot_acc(accu[i], wu[u], a);
                    }
                }
            }
        }
        for (; kb < blocks_per_row; kb++) {
            const typename T::W wg = T::load_w(grow + static_cast<size_t>(kb) * T::BLOCK_BYTES, sub, smem);
            const typename T::W wu = T::load_w(urow + static_cast<size_t>(kb) * T::BLOCK_BYTES, sub, smem);
#pragma unroll
            for (int i = 0; i < NB; i++) {
                if (i < static_cast<int>(n_sel)) {
                    const typename T::A a = T::load_a(
                        aq + static_cast<size_t>(sel[i]) * n_in + static_cast<size_t>(kb) * T::BLOCK_VALUES,
                        ad + static_cast<size_t>(sel[i]) * groups_per_row + static_cast<size_t>(kb) * (T::BLOCK_VALUES / 32),
                        sub);
                    T::dot_acc(accg[i], wg, a);
                    T::dot_acc(accu[i], wu, a);
                }
            }
        }
#pragma unroll
        for (int i = 0; i < NB; i++) {
            float g = accg[i], u = accu[i];
#pragma unroll
            for (int offset = T::LANES / 2; offset > 0; offset >>= 1) {
                g += __shfl_xor_sync(0xffffffffu, g, offset);
                u += __shfl_xor_sync(0xffffffffu, u, offset);
            }
            if (sub == 0 && i < static_cast<int>(n_sel)) {
                sums[0][sel[i]][in_tile] = g;
                sums[1][sel[i]][in_tile] = u;
            }
        }
    }
}

// Grid: (rows of the pair / 32, groups): block (t, g) computes the hidden values
// [32 t, 32 t + 32) of group g of the record, and without a gate those n_ff / 2
// behind them too. Blocks of groups past the
// record's count return at once, so the launch may be sized for the most
// groups a step can have (n_rows * k) when the host does not know the count.
//
//   pool, stride, up_offset   the layer's slots (expert_layout.cuh)
//   slot_of                   its slot table
//   far                       its experts readable where they lie in RAM
//                             (AresFarExpert), or null
//   record                    the route record of the layer and step
//   aq                        the rows' activations (quantize_act.cuh), n_rows of n_in
//   hq, hds                   out: the hidden values of every pair, quantized:
//                             pair p has n_ff int8 at hq + p * n_ff and n_ff / 32
//                             (d, s) at hds + p * (n_ff / 32)
//   host                      the layer's host share, or null: without one a
//                             missing expert can only arrive in a slot
//   order                     the order of the hidden values a pair stores
//                             (ares_hidden_position): that of the down kernel
//   expert_factors            the factors of the experts' matrices, for a type whose matrices
//                             have them, or null (fp4_scales.cuh); without a gate that of up
//                             stands in both places
//   act, clamp                the activation (expert_act.cuh); without a gate
//                             `pool` and `up_offset` name the halves of up
// WHOLE: the products of the whole-row form (ares_expert_gate_up_whole_rows). The plain form
// takes WARPS warps a block, each 32 / WARPS values, P of them at a time (the whole-row form only
// 8 warps and 1).
template <class T, int NB, bool WHOLE, int WARPS = ARES_EXPERT_GU_WARPS, int P = 1>
static __device__ __forceinline__ void ares_expert_gate_up(
    const uint8_t* __restrict__ pool, uint64_t stride, uint32_t up_offset, const int32_t* slot_of,
    const AresFarExpert* far, const uint8_t* __restrict__ record, const int8_t* __restrict__ aq,
    int8_t* __restrict__ hq,
    float2* __restrict__ hds, const AresHostShare* host, uint32_t n_in, uint32_t n_ff, uint32_t n_rows,
    uint32_t k, uint32_t order, const float4* __restrict__ expert_factors, uint32_t act, float clamp) {
    static_assert(32 % T::LANES == 0, "a block is shared by whole lanes of a warp");
    constexpr int VALUES = 32 / WARPS;
    static_assert(WARPS * VALUES == 32 && VALUES % P == 0, "a block is one group of 32 values");
    static_assert(!WHOLE || (WARPS == ARES_EXPERT_GU_WARPS && P == 1), "the whole-row form has one shape");
    static_assert(!WHOLE || !AresFactor<T>::value, "the whole-row form knows no factors");
    __shared__ __align__(16) uint8_t smem[T::SMEM_BYTES > 0 ? T::SMEM_BYTES : 1];
    // The products of the two weight rows a value of the loop reads.
    __shared__ float sums[2][ARES_MAX_BATCH][32];
    __shared__ int32_t slot_found;
    __shared__ const uint8_t* far_found[2];

    if (blockIdx.y >= ares_route_header(record)->n_groups) {
        return;
    }
    const AresExpertGroup* group = ares_route_groups(record, n_rows * k) + blockIdx.y;
    const uint32_t expert = group->expert;
    const uint32_t mask = group->rows;
    const uint32_t first_pair = group->first_pair;

    if (threadIdx.x == 0) {
        // The expert's slot, waited for if the expert is still on its way,
        // until it has one, its bytes in RAM are published for the kernels,
        // or the host says that it computes the expert.
        const volatile int32_t* entry = reinterpret_cast<const volatile int32_t*>(&slot_of[expert]);
        int32_t slot = *entry;
        if (slot < 0) {
            const uint32_t mine = ares_route_header(record)->token + 1u;
            const volatile uint32_t* claim =
                host != nullptr ? reinterpret_cast<const volatile uint32_t*>(&host->claim[blockIdx.y]) : nullptr;
            const volatile uint64_t* in_ram =
                far != nullptr ? reinterpret_cast<const volatile uint64_t*>(&far[expert].gate) : nullptr;
            uint32_t polls = 0;
            while (slot < 0 && ++polls != ARES_EXPERT_MAX_POLLS) {
                if (claim != nullptr && *claim == mine) {
                    slot = ARES_EXPERT_ON_HOST;
                    break;
                }
                if (in_ram != nullptr) {
                    const uint64_t gate = *in_ram;
                    if (gate != 0) {
                        // `up` was written before `gate` (expert_layout.cuh).
                        const volatile uint64_t* up = reinterpret_cast<const volatile uint64_t*>(&far[expert].up);
                        far_found[0] = reinterpret_cast<const uint8_t*>(gate);
                        far_found[1] = reinterpret_cast<const uint8_t*>(*up);
                        slot = ARES_EXPERT_IN_RAM;
                        break;
                    }
                }
                slot = *entry;
            }
        }
        slot_found = slot;
    }
    if (T::SMEM_BYTES > 0) {
        T::init(smem, threadIdx.x, WARPS * 32);
    }
    __syncthreads();
    const int32_t slot = slot_found;
    if (slot == ARES_EXPERT_ON_HOST) {
        // The host computes this expert: nothing of it is needed here.
        return;
    }
    // Where the expert's gate and up are: its slot, or RAM; nowhere when it never arrived.
    const bool found = slot >= 0 || slot == ARES_EXPERT_IN_RAM;
    const uint8_t* gate = ARES_GLOBAL(slot >= 0 ? pool + static_cast<size_t>(slot) * stride : far_found[0]);
    const uint8_t* up = ARES_GLOBAL(slot >= 0 ? gate + up_offset : far_found[1]);
    const float3 by = ares_expert_factors<T>(expert_factors, expert);

    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31;
    const uint32_t tile = blockIdx.x;

    if constexpr (WHOLE) {
        if (found) {
            const float2* ad =
                reinterpret_cast<const float2*>(aq + ares_act_ds_offset(static_cast<size_t>(n_rows) * n_in));
            ares_expert_gate_up_whole_rows<T, NB>(gate, up, aq, ad, smem, mask, n_in, n_ff, tile, warp, lane,
                                                  sums);
        }
    } else if (found) {
        const size_t row_bytes = static_cast<size_t>(n_in / T::BLOCK_VALUES) * T::BLOCK_BYTES;
        const float2* ad =
            reinterpret_cast<const float2*>(aq + ares_act_ds_offset(static_cast<size_t>(n_rows) * n_in));
        uint32_t arow[ARES_MAX_BATCH];
#pragma unroll
        for (int b = 0; b < ARES_MAX_BATCH; b++) {
            arow[b] = b;
        }

        if constexpr (WARPS == ARES_EXPERT_GU_WARPS && P == 1) {
            // The first shape, as written before the second existed: the same code
            // compiled to fewer registers than the general loop below.
            for (uint32_t v = 0; v < ARES_EXPERT_GU_VALUES; v++) {
                const uint32_t in_tile = warp * ARES_EXPERT_GU_VALUES + v;
                const uint32_t j = min(tile * 32 + in_tile, n_ff - 1);
                const uint8_t* wrow[2] = {gate + j * row_bytes, up + j * row_bytes};
                float acc[2][ARES_MAX_BATCH];
#pragma unroll
                for (int b = 0; b < ARES_MAX_BATCH; b++) {
                    acc[0][b] = 0.0f;
                    acc[1][b] = 0.0f;
                }
                ares_expert_dots<T, 2, NB>(wrow, aq, ad, arow, mask, n_in, lane, smem, acc);
#pragma unroll
                for (int b = 0; b < NB; b++) {
                    if ((mask >> b) & 1u) {
                        float g = ares_warp_sum(acc[0][b]);
                        float u = ares_warp_sum(acc[1][b]);
                        if constexpr (AresFactor<T>::value) {
                            g *= by.x;
                            u *= by.y;
                        }
                        if (lane == 0) {
                            sums[0][b][in_tile] = g;
                            sums[1][b][in_tile] = u;
                        }
                    }
                }
            }
        } else {
            for (uint32_t v = 0; v < VALUES; v += P) {
                // The gate and up rows of P values, each summed as alone.
                const uint8_t* wrow[2 * P];
#pragma unroll
                for (int p = 0; p < P; p++) {
                    const uint32_t j = min(tile * 32 + warp * VALUES + v + p, n_ff - 1);
                    wrow[2 * p] = gate + j * row_bytes;
                    wrow[2 * p + 1] = up + j * row_bytes;
                }
                float acc[2 * P][ARES_MAX_BATCH];
#pragma unroll
                for (int r = 0; r < 2 * P; r++) {
#pragma unroll
                    for (int b = 0; b < ARES_MAX_BATCH; b++) {
                        acc[r][b] = 0.0f;
                    }
                }
                ares_expert_dots<T, 2 * P, NB>(wrow, aq, ad, arow, mask, n_in, lane, smem, acc);
#pragma unroll
                for (int p = 0; p < P; p++) {
#pragma unroll
                    for (int b = 0; b < NB; b++) {
                        if ((mask >> b) & 1u) {
                            float g = ares_warp_sum(acc[2 * p][b]);
                            float u = ares_warp_sum(acc[2 * p + 1][b]);
                            if constexpr (AresFactor<T>::value) {
                                g *= by.x;
                                u *= by.y;
                            }
                            if (lane == 0) {
                                sums[0][b][warp * VALUES + v + p] = g;
                                sums[1][b][warp * VALUES + v + p] = u;
                            }
                        }
                    }
                }
            }
        }
    }
    __syncthreads();

    // The hidden values, and their quantization: warp w takes rows w, w + WARPS, ..., 32 values
    // of a row, each lane one.
    static_assert(ARES_MAX_BATCH % WARPS == 0, "a warp quantizes whole rows");
    const bool gated = act == ARES_ACT_SWIGLU;
    for (uint32_t half = 0; half < (gated ? 1u : 2u); half++) {
        const uint32_t out_tile = tile + half * (n_ff >> 6);
#pragma unroll
        for (uint32_t r = 0; r < ARES_MAX_BATCH / WARPS; r++) {
            const uint32_t row = warp + r * WARPS;
            if (((mask >> row) & 1u) && tile * 32 + lane < n_ff) {
                // An expert that never arrived poisons the rows that wanted it.
                float v = __int_as_float(0x7fc00000);
                if (found) {
                    v = gated ? ares_act_swiglu(sums[0][row][lane], sums[1][row][lane], clamp)
                              : ares_act_squared_relu(sums[half][row][lane], clamp);
                }
                float amax = fabsf(v);
                for (int offset = 16; offset > 0; offset >>= 1) {
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, offset));
                }
                const float d = amax / 127.0f;
                const float code = amax > 0.0f ? roundf(v / d) : 0.0f;
                const float sum_codes = ares_warp_sum(code);
                const size_t pair = first_pair + ares_pair_of_row(mask, row);
                hq[pair * n_ff + out_tile * 32 + ares_hidden_position(lane, order)] = static_cast<int8_t>(code);
                if (lane == 0) {
                    hds[pair * (n_ff >> 5) + out_tile] = make_float2(d, d * sum_codes);
                }
            }
        }
    }
}

// Grid: ceil(n_out / (ARES_MMVQ_WARPS * ARES_MMVQ_ROWS)) blocks of
// ARES_MMVQ_WARPS warps.
//
//   pool, stride, down_offset, slot_of, far, record   as above
//   hq, hds   the pairs' hidden values, as ares_expert_gate_up wrote them
//   out       n_rows rows of n_out f32; the experts' weighted sum is added
//   host      the layer's host share, or null
template <class T, int NB>
static __device__ __forceinline__ void ares_expert_down(
    const uint8_t* __restrict__ pool, uint64_t stride, uint32_t down_offset, const int32_t* slot_of,
    const AresFarExpert* far, const uint8_t* __restrict__ record, const int8_t* __restrict__ hq,
    const float2* __restrict__ hds,
    float* __restrict__ out, const AresHostShare* host, uint32_t n_ff, uint32_t n_out, uint32_t n_rows,
    uint32_t k, const float4* __restrict__ expert_factors) {
    static_assert(32 % T::LANES == 0, "a block is shared by whole lanes of a warp");
    constexpr int ROWS = ARES_MMVQ_ROWS;
    __shared__ __align__(16) uint8_t smem[T::SMEM_BYTES > 0 ? T::SMEM_BYTES : 1];
    if (T::SMEM_BYTES > 0) {
        T::init(smem, threadIdx.x, ARES_MMVQ_WARPS * 32);
        __syncthreads();
    }

    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31;
    const uint32_t row0 = (blockIdx.x * ARES_MMVQ_WARPS + warp) * ROWS;
    const size_t row_bytes = static_cast<size_t>(n_ff / T::BLOCK_VALUES) * T::BLOCK_BYTES;
    const uint32_t n_groups = ares_route_header(record)->n_groups;
    const AresExpertGroup* groups = ares_route_groups(record, n_rows * k);

    float acc[ROWS][ARES_MAX_BATCH];
#pragma unroll
    for (int r = 0; r < ROWS; r++) {
#pragma unroll
        for (int b = 0; b < ARES_MAX_BATCH; b++) {
            acc[r][b] = 0.0f;
        }
    }

    // Whether the host computes any of the groups: only a group without a
    // slot can say so, so a record whose experts are all there reads nothing
    // of the host share.
    const uint32_t mine = ares_route_header(record)->token + 1u;
    bool on_host = false;

    for (uint32_t g = 0; g < n_groups; g++) {
        const AresExpertGroup group = groups[g];
        const uint32_t mask = group.rows;
        if (slot_of[group.expert] < 0 && host != nullptr && host->claim[g] == mine) {
            on_host = true;
            continue;
        }
        const uint8_t* down = ARES_GLOBAL(ares_expert_down_at(pool, stride, down_offset, slot_of, far, group.expert));
        float part[ROWS][ARES_MAX_BATCH];
#pragma unroll
        for (int r = 0; r < ROWS; r++) {
#pragma unroll
            for (int b = 0; b < ARES_MAX_BATCH; b++) {
                // No slot even now: the gate and up kernel gave up waiting.
                part[r][b] = down != nullptr ? 0.0f : __int_as_float(0x7fc00000);
            }
        }
        if (down != nullptr) {
            const uint8_t* wrow[ROWS];
#pragma unroll
            for (int r = 0; r < ROWS; r++) {
                wrow[r] = down + static_cast<size_t>(min(row0 + r, n_out - 1)) * row_bytes;
            }
            uint32_t arow[ARES_MAX_BATCH];
#pragma unroll
            for (int b = 0; b < ARES_MAX_BATCH; b++) {
                arow[b] = group.first_pair + ares_pair_of_row(mask, b);
            }
            ares_expert_dots<T, ROWS, NB>(wrow, hq, hds, arow, mask, n_ff, lane, smem, part);
        }
        const float3 by = ares_expert_factors<T>(expert_factors, group.expert);
#pragma unroll
        for (int r = 0; r < ROWS; r++) {
#pragma unroll
            for (int b = 0; b < NB; b++) {
                if ((mask >> b) & 1u) {
                    const float weight = AresFactor<T>::value ? group.weight[b] * by.z : group.weight[b];
                    acc[r][b] = fmaf(weight, part[r][b], acc[r][b]);
                }
            }
        }
    }

    // The host's sums, waited for like a slot: by the one thread of the warp
    // that writes the outputs. Sums that never arrive poison the rows.
    const float* host_sum = nullptr;
    bool host_lost = false;
    if (on_host && lane == 0) {
        const volatile uint32_t* done = reinterpret_cast<const volatile uint32_t*>(&host->done);
        uint32_t polls = 0;
        while (*done != mine && ++polls != ARES_EXPERT_MAX_POLLS) {
        }
        host_lost = *done != mine;
        host_sum = reinterpret_cast<const float*>(reinterpret_cast<const uint8_t*>(host) + ARES_HOST_SUM_OFFSET);
    }

#pragma unroll
    for (int r = 0; r < ROWS; r++) {
#pragma unroll
        for (int b = 0; b < NB; b++) {
            if (b < static_cast<int>(n_rows)) {
                float total = ares_warp_sum(acc[r][b]);
                if (lane == 0 && row0 + r < n_out) {
                    if (host_sum != nullptr) {
                        total += host_lost ? __int_as_float(0x7fc00000)
                                           : host_sum[static_cast<size_t>(b) * n_out + row0 + r];
                    }
                    out[static_cast<size_t>(b) * n_out + row0 + r] += total;
                }
            }
        }
    }
}

// The down products in rows: a warp takes R consecutive output rows of every down matrix, which
// are R * bpr blocks one behind the other in the matrix (bpr = n_ff / T::BLOCK_VALUES), and lane l
// the units (block, slot of the block's T::LANES) l, l + 32, ... of them, so that a load of the
// warp reads neighbouring bytes and no lane idles (the layout of ares_expert_down spreads a row
// over the warp: with Flash-Next's 640 hidden values a row of Q5_1 or Q8_0 is 20 blocks, 40 or
// 80 units, which leaves lanes idle in a warp's last step of a row). The arithmetic is that of
// ares_expert_down, so the two give the same bits (#147: which of them runs is measured, and
// the measurement must not change a reply): a lane sums the products of its units of a row for
// one expert in the order of the units, weights that sum and adds it to the row's, and before
// the sum over the warp the sums move to the lanes that hold the same units of the row in
// ares_expert_down (unit j of a row is with lane j mod 32 there, here with lane
// (r * units_per_row + j) mod 32, so a rotation of the warp by r * units_per_row).
//
// Grid: ceil(n_out / (WARPS * R)) blocks of WARPS warps. Arguments as ares_expert_down.
template <class T, int NB, int R, int WARPS>
static __device__ __forceinline__ void ares_expert_down_rows(
    const uint8_t* __restrict__ pool, uint64_t stride, uint32_t down_offset, const int32_t* slot_of,
    const AresFarExpert* far, const uint8_t* __restrict__ record, const int8_t* __restrict__ hq,
    const float2* __restrict__ hds,
    float* __restrict__ out, const AresHostShare* host, uint32_t n_ff, uint32_t n_out, uint32_t n_rows,
    uint32_t k) {
    static_assert(!AresFactor<T>::value, "the down products in rows know no factors");
    __shared__ __align__(16) uint8_t smem[T::SMEM_BYTES > 0 ? T::SMEM_BYTES : 1];
    if (T::SMEM_BYTES > 0) {
        T::init(smem, threadIdx.x, WARPS * 32);
        __syncthreads();
    }
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31;
    const uint32_t bpr = n_ff / T::BLOCK_VALUES;
    const uint32_t units_per_row = bpr * T::LANES;
    const uint32_t units = R * units_per_row;
    const uint32_t row0 = (blockIdx.x * WARPS + warp) * R;
    const size_t row_bytes = static_cast<size_t>(bpr) * T::BLOCK_BYTES;
    const uint32_t groups_per_row = n_ff >> 5;
    const uint32_t n_groups = ares_route_header(record)->n_groups;
    const AresExpertGroup* groups = ares_route_groups(record, n_rows * k);
    const uint32_t mine = ares_route_header(record)->token + 1u;
    bool on_host = false;

    float acc[R][NB];
#pragma unroll
    for (int r = 0; r < R; r++) {
#pragma unroll
        for (int b = 0; b < NB; b++) {
            acc[r][b] = 0.0f;
        }
    }

    for (uint32_t g = 0; g < n_groups; g++) {
        const AresExpertGroup& group = groups[g];
        const uint32_t mask = group.rows;
        if (slot_of[group.expert] < 0 && host != nullptr && host->claim[g] == mine) {
            on_host = true;
            continue;
        }
        const uint8_t* down = ARES_GLOBAL(ares_expert_down_at(pool, stride, down_offset, slot_of, far, group.expert));
        if (down == nullptr) {
            // No slot even now: the gate and up kernel gave up waiting.
#pragma unroll
            for (int b = 0; b < NB; b++) {
                if ((mask >> b) & 1u) {
#pragma unroll
                    for (int r = 0; r < R; r++) {
                        acc[r][b] = __int_as_float(0x7fc00000);
                    }
                }
            }
            continue;
        }
        const uint32_t first_pair = group.first_pair;
        // The expert's products of this lane's units, by row.
        float part[R][NB];
#pragma unroll
        for (int r = 0; r < R; r++) {
#pragma unroll
            for (int b = 0; b < NB; b++) {
                part[r][b] = 0.0f;
            }
        }
        for (uint32_t u = lane; u < units; u += 32) {
            const uint32_t r = u / units_per_row;
            const uint32_t in_row = u - r * units_per_row;
            const uint32_t kb = in_row / T::LANES;
            const uint32_t sub = in_row % T::LANES;
            const uint32_t o = min(row0 + r, n_out - 1);
            const typename T::W w =
                T::load_w(down + o * row_bytes + static_cast<size_t>(kb) * T::BLOCK_BYTES, sub, smem);
#pragma unroll
            for (int b = 0; b < NB; b++) {
                if ((mask >> b) & 1u) {
                    const uint32_t pair = first_pair + ares_pair_of_row(mask, b);
                    const typename T::A a = T::load_a(
                        hq + static_cast<size_t>(pair) * n_ff + static_cast<size_t>(kb) * T::BLOCK_VALUES,
                        hds + static_cast<size_t>(pair) * groups_per_row +
                            static_cast<size_t>(kb) * (T::BLOCK_VALUES / 32),
                        sub);
#pragma unroll
                    for (int rr = 0; rr < R; rr++) {
                        if (r == static_cast<uint32_t>(rr)) {
                            T::dot_acc(part[rr][b], w, a);
                        }
                    }
                }
            }
        }
#pragma unroll
        for (int r = 0; r < R; r++) {
#pragma unroll
            for (int b = 0; b < NB; b++) {
                if ((mask >> b) & 1u) {
                    acc[r][b] = fmaf(group.weight[b], part[r][b], acc[r][b]);
                }
            }
        }
    }

    // The host's sums, waited for like a slot (ares_expert_down).
    const float* host_sum = nullptr;
    bool host_lost = false;
    if (on_host) {
        const volatile uint32_t* done = reinterpret_cast<const volatile uint32_t*>(&host->done);
        uint32_t polls = 0;
        while (*done != mine && ++polls != ARES_EXPERT_MAX_POLLS) {
        }
        host_lost = *done != mine;
        host_sum = reinterpret_cast<const float*>(reinterpret_cast<const uint8_t*>(host) + ARES_HOST_SUM_OFFSET);
    }
#pragma unroll
    for (int r = 0; r < R; r++) {
        const uint32_t o = row0 + r;
        // The lane whose units of row r ares_expert_down gives this lane.
        const uint32_t from = (lane + r * units_per_row) & 31u;
#pragma unroll
        for (int b = 0; b < NB; b++) {
            if (b < static_cast<int>(n_rows)) {
                float total = ares_warp_sum(__shfl_sync(0xffffffffu, acc[r][b], from));
                if (lane == 0 && o < n_out) {
                    if (host_sum != nullptr) {
                        total += host_lost ? __int_as_float(0x7fc00000) : host_sum[static_cast<size_t>(b) * n_out + o];
                    }
                    out[static_cast<size_t>(b) * n_out + o] += total;
                }
            }
        }
    }
}

// The fewest blocks a multiprocessor is to hold of the gate and up kernel of type T for up to NB
// rows: a bound on its registers (4: 64 a thread, of the 65536 of a multiprocessor). 0 leaves it
// to the compiler (1 would not: it takes all it can use). experts.cu names the kernels that need
// a bound to keep the blocks they had when SwiGLU was all they computed.
template <class T, int NB>
struct AresGateUpBlocks {
    static constexpr int value = 0;
};

// The bounds of a gate and up kernel. AMD's have none on the blocks: they were chosen from the
// registers of NVIDIA's classes, and HIP's macro takes the comma of the template for one of its own.
#if ARES_HIP
#define ARES_GATE_UP_BOUNDS(T, NB) __launch_bounds__(ARES_EXPERT_GU_WARPS * 32)
#else
#define ARES_GATE_UP_BOUNDS(T, NB) __launch_bounds__(ARES_EXPERT_GU_WARPS * 32, AresGateUpBlocks<T, NB>::value)
#endif

// Defines the gate and up kernel `NAME` for the weight type `T` and steps of up to NB rows.
#define ARES_EXPERT_GATE_UP_KERNEL(NAME, T, NB)                                                 \
    extern "C" __global__ void ARES_GATE_UP_BOUNDS(T, NB) NAME(                                 \
        const uint8_t* pool, uint64_t stride, uint32_t up_offset, const int32_t* slot_of,       \
        const AresFarExpert* far, const uint8_t* record, const int8_t* aq, int8_t* hq,          \
        float2* hds, const AresHostShare* host, uint32_t n_in, uint32_t n_ff, uint32_t n_rows,  \
        uint32_t k, uint32_t order, const float4* expert_factors, uint32_t act, float clamp) {  \
        ares_expert_gate_up<T, NB, false>(pool, stride, up_offset, slot_of, far, record, aq, hq, \
                                          hds, host, n_in, n_ff, n_rows, k, order,               \
                                          expert_factors, act, clamp);                           \
    }

// The same in the plain form's second shape: 4 warps of 8 values, 2 at a time, with at least
// MIN_BLOCKS blocks a multiprocessor (8: at most 64 registers a thread, so that 8 blocks share the
// 65536 registers of a multiprocessor of these classes, and a step of one row of Flash-Next, 200
// blocks, is one wave from 25 multiprocessors on; 1: what the kernel needs, for the kernels that
// spill at 64).
#define ARES_EXPERT_GATE_UP_W4_KERNEL(NAME, T, NB, MIN_BLOCKS)                                  \
    extern "C" __global__ void __launch_bounds__(4 * 32, MIN_BLOCKS) NAME(                      \
        const uint8_t* pool, uint64_t stride, uint32_t up_offset, const int32_t* slot_of,       \
        const AresFarExpert* far, const uint8_t* record, const int8_t* aq, int8_t* hq,          \
        float2* hds, const AresHostShare* host, uint32_t n_in, uint32_t n_ff, uint32_t n_rows,  \
        uint32_t k, uint32_t order, const float4* expert_factors, uint32_t act, float clamp) {  \
        ares_expert_gate_up<T, NB, false, 4, 2>(pool, stride, up_offset, slot_of, far, record,  \
                                                aq, hq, hds, host, n_in, n_ff, n_rows, k,       \
                                                order, expert_factors, act, clamp);             \
    }

// The same in the whole-row form.
#define ARES_EXPERT_GATE_UP_WHOLE_KERNEL(NAME, T, NB)                                           \
    extern "C" __global__ void __launch_bounds__(ARES_EXPERT_GU_WARPS * 32) NAME(              \
        const uint8_t* pool, uint64_t stride, uint32_t up_offset, const int32_t* slot_of,       \
        const AresFarExpert* far, const uint8_t* record, const int8_t* aq, int8_t* hq,          \
        float2* hds, const AresHostShare* host, uint32_t n_in, uint32_t n_ff, uint32_t n_rows,  \
        uint32_t k, uint32_t order, const float4* expert_factors, uint32_t act, float clamp) {  \
        ares_expert_gate_up<T, NB, true>(pool, stride, up_offset, slot_of, far, record, aq, hq,  \
                                         hds, host, n_in, n_ff, n_rows, k, order,                \
                                         expert_factors, act, clamp);                            \
    }

// Defines the down kernel `NAME` for the weight type `T` and steps of up to NB rows.
#define ARES_EXPERT_DOWN_KERNEL(NAME, T, NB)                                                    \
    extern "C" __global__ void __launch_bounds__(ARES_MMVQ_WARPS * 32) NAME(                   \
        const uint8_t* pool, uint64_t stride, uint32_t down_offset, const int32_t* slot_of,     \
        const AresFarExpert* far, const uint8_t* record, const int8_t* hq, const float2* hds,    \
        float* out, const AresHostShare* host, uint32_t n_ff, uint32_t n_out, uint32_t n_rows,  \
        uint32_t k, const float4* expert_factors) {                                             \
        ares_expert_down<T, NB>(pool, stride, down_offset, slot_of, far, record, hq, hds, out,   \
                                host, n_ff, n_out, n_rows, k, expert_factors);                  \
    }

// Defines the down kernel `NAME` in rows (ares_expert_down_rows) for the weight type `T`, steps of
// up to NB rows, R output rows a warp and WARPS warps a block.
#define ARES_EXPERT_DOWN_ROWS_KERNEL(NAME, T, NB, R, WARPS)                                     \
    extern "C" __global__ void __launch_bounds__(WARPS * 32) NAME(                              \
        const uint8_t* pool, uint64_t stride, uint32_t down_offset, const int32_t* slot_of,     \
        const AresFarExpert* far, const uint8_t* record, const int8_t* hq, const float2* hds,    \
        float* out, const AresHostShare* host, uint32_t n_ff, uint32_t n_out, uint32_t n_rows,  \
        uint32_t k) {                                                                           \
        ares_expert_down_rows<T, NB, R, WARPS>(pool, stride, down_offset, slot_of, far, record,  \
                                               hq, hds, out, host, n_ff, n_out, n_rows, k);     \
    }
