// The router of a mixture-of-experts layer: from the logits of the E experts
// of each row to the K experts it uses, their weights, and the list of
// distinct experts of the step with the rows that picked each.
//
//   prob  = softmax(logit)                      over all E
//   ids   = the K experts with the largest prob; equal values: lower index first
//   wt[j] = prob[ids[j]] / max(sum_j prob[ids[j]], 2^-14)
//
// The logits are the product of the router matrix (F32, E x N) with the rows,
// which is the float weight kernel (experts.cu instantiates it). This kernel
// does the rest in one thread block with a thread per expert: every thread
// holds its expert's probability, counts how many experts come before it, and
// the K first write themselves into the row's list. Only the experts that can
// be among the K first count (ares_rank_top): those at or above the K-th
// largest of the warps' maxima, a few dozen of a layer's 512.
//
// The same thread then knows which rows picked its expert, so the groups
// (expert_layout.cuh) fall out of it: a thread whose expert was picked counts
// the picked experts below it and writes its group there. The groups are
// therefore in ascending order of the expert, whatever rows the step has, and
// a row's experts are summed in the same order alone and in a batch.
//
// A step of one row does both in one launch (ares_expert_select). The rows of
// a larger step are picked side by side, a block per row (ares_expert_pick),
// which leaves each expert's weight for the row where its logit was, and a
// second launch makes the groups (ares_expert_group): the selection of a row
// is a few hundred compares per thread, and eight of them one after the
// other in one block cost more than the launch.
#pragma once

#include "common.cuh"
#include "expert_layout.cuh"
#include "layer_math.cuh"

// The maximum of `v` over all threads of the block, returned to every thread.
// `partial` as in ares_block_sum.
static __device__ __forceinline__ float ares_block_max(float v, float* partial) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, offset));
    }
    const uint32_t lane = threadIdx.x & 31;
    if (lane == 0) {
        partial[threadIdx.x >> 5] = v;
    }
    __syncthreads();
    const uint32_t n_warps = blockDim.x >> 5;
    float m = lane < n_warps ? partial[lane] : -INFINITY;
    for (int offset = 16; offset > 0; offset >>= 1) {
        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, offset));
    }
    return m;
}

// Shared memory of ares_rank_top: the warps' maxima and the candidates, their values and
// experts, `count` of them.
struct AresRankShared {
    float warp_max[32];
    float value[ARES_EXPERT_MAX_EXPERTS];
    uint32_t expert[ARES_EXPERT_MAX_EXPERTS];
    uint32_t count;
};

// Shared memory of a block that picks.
struct AresPickShared {
    __align__(16) float prob_of[ARES_EXPERT_MAX_EXPERTS];
    AresRankShared rank;
    float partial[32];
    float top[ARES_EXPERT_MAX_K];
};

// The rank of this thread's value `v` among the block's (a thread per expert): how many are
// larger, or equal at a lower index. Exact for the k first; any other thread gets k or more.
// A thread past the experts (`live` false) takes no rank.
//
// The k-th largest of the warps' maxima bounds the k-th largest value from below (k warps have
// a value at least that large), so a value below it is not among the k first, and one at or
// above it is ranked only by the others at or above it: those are ranked among themselves, a
// few dozen where every thread used to compare itself with every expert. The same ranks, so the
// same picks bit for bit. A caller that ranks again must __syncthreads() first.
static __device__ __forceinline__ uint32_t ares_rank_top(float v, bool live, uint32_t k,
                                                         AresRankShared& sh) {
    const uint32_t e = threadIdx.x;
    const uint32_t lane = e & 31;
    const uint32_t n_warps = blockDim.x >> 5;
    float m = live ? v : -INFINITY;
    for (int offset = 16; offset > 0; offset >>= 1) {
        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, offset));
    }
    if (lane == 0) {
        sh.warp_max[e >> 5] = m;
    }
    if (e == 0) {
        sh.count = 0;
    }
    __syncthreads();
    // Every warp finds the bound: lane i ranks the maximum of warp i among the maxima. With
    // fewer warps than k every live expert is a candidate.
    float bound = -INFINITY;
    if (k <= n_warps) {
        const float mine = lane < n_warps ? sh.warp_max[lane] : -INFINITY;
        uint32_t r = 0;
        for (uint32_t o = 0; o < n_warps; o++) {
            const float other = sh.warp_max[o];
            r += (other > mine || (other == mine && o < lane)) ? 1u : 0u;
        }
        const uint32_t at = __ballot_sync(0xffffffffu, lane < n_warps && r == k - 1);
        bound = __shfl_sync(0xffffffffu, mine, __ffs(at) - 1);
    }
    const bool candidate = live && v >= bound;
    if (candidate) {
        const uint32_t i = atomicAdd(&sh.count, 1u);
        sh.value[i] = v;
        sh.expert[i] = e;
    }
    __syncthreads();
    uint32_t rank = k;
    if (candidate) {
        // The candidates lie in any order; the count does not depend on it.
        rank = 0;
        const uint32_t n = sh.count;
        for (uint32_t i = 0; i < n; i++) {
            const float other = sh.value[i];
            rank += (other > v || (other == v && sh.expert[i] < e)) ? 1u : 0u;
        }
    }
    return rank;
}

// Picks the experts of one row, in a block with a thread per expert: writes
// the row's `k` ids and weights (largest first) and returns this thread's
// expert's weight, or -1 when the row did not pick it.
static __device__ __forceinline__ float ares_expert_pick_row(
    const float* logits, uint32_t* ids, float* weights, uint32_t n_experts, uint32_t k,
    AresPickShared& sh) {
    const uint32_t e = threadIdx.x;
    const bool live = e < n_experts;
    const float logit = live ? logits[e] : -INFINITY;
    const float largest = ares_block_max(logit, sh.partial);
    __syncthreads();
    const float scaled = live ? expf(logit - largest) : 0.0f;
    const float total = ares_block_sum(scaled, sh.partial);
    const float prob = scaled / total;
    // How many experts come before this one: a larger probability, or the
    // same and a lower index.
    const uint32_t rank = ares_rank_top(prob, live, k, sh.rank);
    const bool picked = live && rank < k;
    if (picked) {
        sh.top[rank] = prob;
    }
    __syncthreads();
    float w = -1.0f;
    if (picked) {
        // Every picked thread adds the K values in the same order.
        float sum = 0.0f;
        for (uint32_t j = 0; j < k; j++) {
            sum += sh.top[j];
        }
        w = prob / fmaxf(sum, 6.103515625e-5f);
        ids[rank] = e;
        weights[rank] = w;
    }
    __syncthreads();
    return w;
}

// Writes the groups and the header of the record, in a block with a thread
// per expert: `rows` are the rows that picked this thread's expert and
// `weight` their weights. `rows_of` is shared memory, an entry per thread.
//
// A group's place and its first pair are the count of the picked experts below
// it and the sum of their rows: prefix sums over the block (a scan in each warp,
// then over the warps), where each thread used to walk all the experts below it
// and the first thread all of them for the header, one after the other.
static __device__ __forceinline__ void ares_expert_write_groups(
    uint32_t rows, const float* weight, const int32_t* slot_of, uint8_t* record,
    uint32_t n_experts, uint32_t cap, uint32_t token, uint32_t* rows_of) {
    const uint32_t e = threadIdx.x;
    const uint32_t lane = e & 31;
    const uint32_t warp = e >> 5;
    const uint32_t n_warps = blockDim.x >> 5;
    AresExpertGroup* groups =
        reinterpret_cast<AresExpertGroup*>(record + sizeof(AresRouteHeader) + 8 * static_cast<size_t>(cap));
    rows = e < n_experts ? rows : 0u;
    const int32_t slot = rows != 0 ? slot_of[e] : 0;
    const uint32_t picked = rows != 0 ? 1u : 0u;
    const uint32_t pairs = __popc(rows);
    uint32_t missing = rows != 0 && slot < 0 ? 1u : 0u;
    // Inclusive sums within the warp.
    uint32_t below = picked;
    uint32_t pairs_below = pairs;
    for (uint32_t offset = 1; offset < 32; offset <<= 1) {
        const uint32_t c = __shfl_up_sync(0xffffffffu, below, offset);
        const uint32_t p = __shfl_up_sync(0xffffffffu, pairs_below, offset);
        if (lane >= offset) {
            below += c;
            pairs_below += p;
        }
    }
    for (uint32_t offset = 16; offset > 0; offset >>= 1) {
        missing += __shfl_xor_sync(0xffffffffu, missing, offset);
    }
    // rows_of[0..32): the warps' counts, [32..64): their pairs, [64..96): their missing.
    if (lane == 31) {
        rows_of[warp] = below;
        rows_of[32 + warp] = pairs_below;
    }
    if (lane == 0) {
        rows_of[64 + warp] = missing;
    }
    __syncthreads();
    if (warp == 0) {
        // Exclusive sums over the warps, and the totals.
        uint32_t c = lane < n_warps ? rows_of[lane] : 0u;
        uint32_t p = lane < n_warps ? rows_of[32 + lane] : 0u;
        uint32_t m = lane < n_warps ? rows_of[64 + lane] : 0u;
        const uint32_t c0 = c;
        const uint32_t p0 = p;
        for (uint32_t offset = 1; offset < 32; offset <<= 1) {
            const uint32_t tc = __shfl_up_sync(0xffffffffu, c, offset);
            const uint32_t tp = __shfl_up_sync(0xffffffffu, p, offset);
            if (lane >= offset) {
                c += tc;
                p += tp;
            }
        }
        for (uint32_t offset = 16; offset > 0; offset >>= 1) {
            m += __shfl_xor_sync(0xffffffffu, m, offset);
        }
        const uint32_t n_groups = __shfl_sync(0xffffffffu, c, 31);
        __syncwarp();
        rows_of[lane] = c - c0;
        rows_of[32 + lane] = p - p0;
        if (lane == 0) {
            AresRouteHeader header;
            header.token = token;
            header.n_groups = n_groups;
            header.n_missing = m;
            header.n_pairs = cap;
            *reinterpret_cast<AresRouteHeader*>(record) = header;
        }
    }
    __syncthreads();
    if (rows != 0) {
        AresExpertGroup group;
        group.expert = e;
        group.slot = slot;
        group.rows = rows;
        group.first_pair = rows_of[32 + warp] + pairs_below - pairs;
#pragma unroll
        for (int i = 0; i < ARES_MAX_BATCH; i++) {
            group.weight[i] = weight[i];
        }
        groups[rows_of[warp] + below - picked] = group;
    }
}

// The router's selection for a step of one row: one block of n_experts
// threads (rounded up to whole warps).
//
//   logits   n_experts f32
//   slot_of  the layer's slot table: n_experts entries
//   record   the route record (expert_layout.cuh), written whole
//   token    goes into the record's header
ARES_KERNEL ares_expert_select(
    const float* logits, const int32_t* slot_of, uint8_t* record, uint32_t n_experts, uint32_t k,
    uint32_t token) {
    __shared__ AresPickShared sh;
    __shared__ uint32_t rows_of[ARES_EXPERT_MAX_EXPERTS];
    uint32_t* ids = reinterpret_cast<uint32_t*>(record + sizeof(AresRouteHeader));
    float* weights = reinterpret_cast<float*>(record + sizeof(AresRouteHeader) + 4 * static_cast<size_t>(k));
    float weight[ARES_MAX_BATCH];
#pragma unroll
    for (int b = 0; b < ARES_MAX_BATCH; b++) {
        weight[b] = 0.0f;
    }
    const float w = ares_expert_pick_row(logits, ids, weights, n_experts, k, sh);
    weight[0] = w;
    ares_expert_write_groups(w >= 0.0f ? 1u : 0u, weight, slot_of, record, n_experts, k, token, rows_of);
}

// The selection of each row of a larger step: a block per row. The row's ids
// and weights go into the record, and every expert's weight for the row (-1
// when the row did not pick it) replaces its logit, for ares_expert_group.
// The record holds `record_rows` rows and the step's rows are its rows from
// `row0` on (a micro-batch of a prompt read layer by layer writes into the
// record of its chunk); a step's own record has `row0` 0 and `record_rows`
// `n_rows`.
ARES_KERNEL ares_expert_pick(
    float* logits, uint8_t* record, uint32_t n_experts, uint32_t k, uint32_t n_rows, uint32_t row0,
    uint32_t record_rows) {
    __shared__ AresPickShared sh;
    const uint32_t b = blockIdx.x;
    const uint32_t cap = record_rows * k;
    const size_t at = static_cast<size_t>(row0 + b) * k;
    uint32_t* ids = reinterpret_cast<uint32_t*>(record + sizeof(AresRouteHeader)) + at;
    float* weights =
        reinterpret_cast<float*>(record + sizeof(AresRouteHeader) + 4 * static_cast<size_t>(cap)) + at;
    float* row = logits + static_cast<size_t>(b) * n_experts;
    const float w = ares_expert_pick_row(row, ids, weights, n_experts, k, sh);
    if (threadIdx.x < n_experts) {
        row[threadIdx.x] = w;
    }
}

// The groups and the header of the record of a step whose rows
// ares_expert_pick has picked: one block of n_experts threads.
ARES_KERNEL ares_expert_group(
    const float* picked, const int32_t* slot_of, uint8_t* record, uint32_t n_experts, uint32_t k,
    uint32_t n_rows, uint32_t token) {
    __shared__ uint32_t rows_of[ARES_EXPERT_MAX_EXPERTS];
    const uint32_t e = threadIdx.x;
    uint32_t rows = 0;
    float weight[ARES_MAX_BATCH];
#pragma unroll
    for (int b = 0; b < ARES_MAX_BATCH; b++) {
        weight[b] = 0.0f;
        if (b < static_cast<int>(n_rows) && e < n_experts) {
            const float w = picked[static_cast<size_t>(b) * n_experts + e];
            if (w >= 0.0f) {
                rows |= 1u << b;
                weight[b] = w;
            }
        }
    }
    ares_expert_write_groups(rows, weight, slot_of, record, n_experts, n_rows * k, token, rows_of);
}

// ---------------------------------------------------------------------------
// The DeepSeek-V4.1 router: the value of an expert is its score
// `sqrt(softplus(logit))`, its ranking value is `score + bias`, the K largest
// ranking values are picked (equal values: lower index first), and the weights
// are the picked scores over their sum plus 1e-20, times `route_scale`.
//
// The same shared memory and rank as the softmax router (`ares_rank_top`); the
// bias is f32 per expert and the weights come from the scores, not the biased
// values.
static __device__ __forceinline__ float ares_ds4_router_score(float logit) {
    return sqrtf(ares_softplus(logit));
}

static __device__ __forceinline__ float ares_expert_pick_row_sqrt_softplus(
    const float* logits, const float* bias, uint32_t* ids, float* weights, uint32_t n_experts,
    uint32_t k, float route_scale, AresPickShared& sh) {
    const uint32_t e = threadIdx.x;
    const bool live = e < n_experts;
    const float score = live ? ares_ds4_router_score(logits[e]) : 0.0f;
    const float biased = live ? score + bias[e] : -INFINITY;
    const uint32_t rank = ares_rank_top(biased, live, k, sh.rank);
    const bool picked = live && rank < k;
    if (picked) {
        sh.top[rank] = score;
    }
    __syncthreads();
    float w = -1.0f;
    if (picked) {
        float sum = 0.0f;
        for (uint32_t j = 0; j < k; j++) {
            sum += sh.top[j];
        }
        w = score / (sum + 1e-20f) * route_scale;
        ids[rank] = e;
        weights[rank] = w;
    }
    __syncthreads();
    return w;
}

// ares_expert_select for the DeepSeek-V4.1 router: one row.
ARES_KERNEL ares_expert_select_sqrt_softplus(
    const float* logits, const float* bias, uint32_t n_experts, uint32_t k, float route_scale,
    const int32_t* slot_of, uint8_t* record, uint32_t token) {
    __shared__ AresPickShared sh;
    __shared__ uint32_t rows_of[ARES_EXPERT_MAX_EXPERTS];
    uint32_t* ids = reinterpret_cast<uint32_t*>(record + sizeof(AresRouteHeader));
    float* weights = reinterpret_cast<float*>(record + sizeof(AresRouteHeader) + 4 * static_cast<size_t>(k));
    float weight[ARES_MAX_BATCH];
#pragma unroll
    for (int b = 0; b < ARES_MAX_BATCH; b++) {
        weight[b] = 0.0f;
    }
    const float w = ares_expert_pick_row_sqrt_softplus(logits, bias, ids, weights, n_experts, k, route_scale, sh);
    weight[0] = w;
    ares_expert_write_groups(w >= 0.0f ? 1u : 0u, weight, slot_of, record, n_experts, k, token, rows_of);
}

// ares_expert_pick for the DeepSeek-V4.1 router: a block per row, leaving each
// expert's weight for ares_expert_group in `logits`.
ARES_KERNEL ares_expert_pick_sqrt_softplus(
    float* logits, const float* bias, uint8_t* record, uint32_t n_experts, uint32_t k,
    float route_scale, uint32_t n_rows, uint32_t row0, uint32_t record_rows) {
    __shared__ AresPickShared sh;
    const uint32_t b = blockIdx.x;
    const uint32_t cap = record_rows * k;
    const size_t at = static_cast<size_t>(row0 + b) * k;
    uint32_t* ids = reinterpret_cast<uint32_t*>(record + sizeof(AresRouteHeader)) + at;
    float* weights =
        reinterpret_cast<float*>(record + sizeof(AresRouteHeader) + 4 * static_cast<size_t>(cap)) + at;
    float* row = logits + static_cast<size_t>(b) * n_experts;
    const float w = ares_expert_pick_row_sqrt_softplus(row, bias, ids, weights, n_experts, k, route_scale, sh);
    if (threadIdx.x < n_experts) {
        row[threadIdx.x] = w;
    }
}

// ---------------------------------------------------------------------------
// Pruning: what the router does with a pick whose expert only the file holds.
//
// The kernels above pick what the router says. The ones below pick the same,
// write the same ids and weights into the record (the router's picks, which
// the host reads), and then change what is *computed*, which is what the
// groups say: a pick that `cached` says is in no tier (no VRAM slot on any
// device, not in the RAM tier, not on its way), at a rank of `from_rank` or
// more and with a weight below `below_weight`, is touched by `rule`:
//
//   1 skip     it is left out and contributes nothing
//   2 router   the router's best expert that is in a tier and that the row
//              did not pick stands in for it (the j-th touched pick in rank
//              order gets the j-th best such expert)
//   3 similar  the first expert of the pick's list of most similar ones
//              (`near`, most similar first) that is in a tier, that the row
//              did not pick and that no earlier pick took, with a closeness of
//              `min_closeness` or more; a pick without one stays as it is
//
// and the weights of what is computed are, by `mode`:
//
//   0 keep         every untouched pick keeps its weight, a stand-in takes the
//                  weight of the pick it stands in for
//   1 renormalise  every computed expert gets its probability over the sum of
//                  the probabilities of the computed experts
//   2 scaled       as keep, with a stand-in's weight times its entry's scale
//                  (the least-squares factor of the similarity table)
//
// A row with no touched pick computes exactly what the kernels above compute.
//
// One entry of a pick's list of most similar experts.
struct AresNear {
    uint16_t expert;
    // How alike the outputs are, 0 to 65535 for 0 to 1.
    uint16_t closeness;
    // The factor that makes the stand-in's output nearest to the pick's.
    float scale;
};

static_assert(sizeof(AresNear) == 8, "the host writes the table by offsets");

// The dial of the pruning. The kernels take its fields as arguments of their
// own (a launch passes every argument in a slot of 8 bytes).
struct AresPrune {
    uint32_t rule;
    uint32_t mode;
    uint32_t from_rank;
    float below_weight;
    uint32_t min_closeness;
    uint32_t near_count;
};

// Shared memory of a block that picks and prunes.
struct AresPruneShared {
    uint32_t pick_id[ARES_EXPERT_MAX_K];
    float pick_w[ARES_EXPERT_MAX_K];
    int32_t touched[ARES_EXPERT_MAX_K];
    int32_t stand[ARES_EXPERT_MAX_K];
    float scale[ARES_EXPERT_MAX_K];
    uint32_t comp_id[ARES_EXPERT_MAX_K];
    float comp_w[ARES_EXPERT_MAX_K];
};

#define ARES_NO_EXPERT 0xFFFFFFFFu

// Picks the experts of one row as ares_expert_pick_row does (the same ids and
// weights into the record), prunes them, and returns this thread's expert's
// weight in what is computed, or -1 when the row does not compute it.
static __device__ __forceinline__ float ares_expert_pick_row_pruned(
    const float* logits, uint32_t* ids, float* weights, uint32_t n_experts, uint32_t k,
    const uint8_t* cached, const AresNear* near, const AresPrune prune, AresPickShared& sh,
    AresPruneShared& ps) {
    const uint32_t e = threadIdx.x;
    const bool live = e < n_experts;
    const float logit = live ? logits[e] : -INFINITY;
    const float largest = ares_block_max(logit, sh.partial);
    __syncthreads();
    const float scaled = live ? expf(logit - largest) : 0.0f;
    const float total = ares_block_sum(scaled, sh.partial);
    const float prob = scaled / total;
    sh.prob_of[e] = live ? prob : -1.0f;
    const uint32_t rank = ares_rank_top(prob, live, k, sh.rank);
    const bool picked = live && rank < k;
    if (picked) {
        sh.top[rank] = prob;
    }
    __syncthreads();
    float w = -1.0f;
    bool touched = false;
    if (picked) {
        float sum = 0.0f;
        for (uint32_t j = 0; j < k; j++) {
            sum += sh.top[j];
        }
        w = prob / fmaxf(sum, 6.103515625e-5f);
        ids[rank] = e;
        weights[rank] = w;
        touched = cached[e] == 0 && rank >= prune.from_rank && w < prune.below_weight;
        ps.pick_id[rank] = e;
        ps.pick_w[rank] = w;
        ps.touched[rank] = touched ? 1 : 0;
        ps.stand[rank] = -1;
        ps.scale[rank] = 1.0f;
    }
    if (__syncthreads_or(touched) == 0) {
        return w;
    }

    if (prune.rule == 2) {
        // The candidates: in a tier and not picked. Their rank among
        // themselves, by probability as the pick ranks.
        const bool candidate = live && !picked && cached[e] != 0;
        sh.prob_of[e] = candidate ? prob : -1.0f;
        __syncthreads();
        if (candidate) {
            uint32_t cand_rank = 0;
            for (uint32_t o = 0; o < n_experts; o++) {
                const float other = sh.prob_of[o];
                cand_rank += (other > prob || (other == prob && o < e)) ? 1u : 0u;
            }
            // The cand_rank-th touched pick in rank order takes this expert.
            uint32_t seen = 0;
            for (uint32_t j = 0; j < k; j++) {
                if (ps.touched[j] != 0) {
                    if (seen == cand_rank) {
                        ps.stand[j] = static_cast<int32_t>(e);
                    }
                    seen++;
                }
            }
        }
        __syncthreads();
    }
    if (e == 0) {
        if (prune.rule == 3) {
            for (uint32_t j = 0; j < k; j++) {
                if (ps.touched[j] == 0) {
                    continue;
                }
                const AresNear* list = near + static_cast<size_t>(ps.pick_id[j]) * prune.near_count;
                int32_t found = -1;
                for (uint32_t i = 0; i < prune.near_count && found < 0; i++) {
                    const AresNear entry = list[i];
                    if (entry.closeness < prune.min_closeness) {
                        break;
                    }
                    const uint32_t y = entry.expert;
                    if (y >= n_experts || cached[y] == 0) {
                        continue;
                    }
                    bool taken = false;
                    for (uint32_t o = 0; o < k; o++) {
                        taken = taken || ps.pick_id[o] == y || ps.stand[o] == static_cast<int32_t>(y);
                    }
                    if (!taken) {
                        found = static_cast<int32_t>(y);
                        ps.scale[j] = entry.scale;
                    }
                }
                ps.stand[j] = found;
                // A pick without a stand-in stays as it is.
                ps.touched[j] = found >= 0 ? 1 : 0;
            }
        }
        // What is computed, in rank order, and its weights.
        float sum = 0.0f;
        for (uint32_t j = 0; j < k; j++) {
            uint32_t id = ps.pick_id[j];
            float p = sh.top[j];
            float kept = ps.pick_w[j];
            if (ps.touched[j] != 0) {
                if (ps.stand[j] >= 0) {
                    id = static_cast<uint32_t>(ps.stand[j]);
                    // The stand-in's own probability. With the router's
                    // rule prob_of now holds the candidates' only, which the
                    // stand-ins are.
                    p = sh.prob_of[id];
                    kept = prune.mode == 2 ? kept * ps.scale[j] : kept;
                } else {
                    id = ARES_NO_EXPERT;
                }
            }
            ps.comp_id[j] = id;
            ps.comp_w[j] = id == ARES_NO_EXPERT ? 0.0f : (prune.mode == 1 ? p : kept);
            sum += id == ARES_NO_EXPERT ? 0.0f : p;
        }
        if (prune.mode == 1) {
            for (uint32_t j = 0; j < k; j++) {
                ps.comp_w[j] = ps.comp_w[j] / fmaxf(sum, 6.103515625e-5f);
            }
        }
    }
    __syncthreads();
    float mine = -1.0f;
    for (uint32_t j = 0; j < k; j++) {
        if (ps.comp_id[j] == e) {
            mine = ps.comp_w[j];
        }
    }
    __syncthreads();
    return mine;
}

// ares_expert_select with pruning: one row. `cached` is the layer's n_experts
// bytes (0: only the file holds the expert), `near` the layer's lists of most
// similar experts (n_experts * near_count entries; null unless rule 3).
ARES_KERNEL ares_expert_select_pruned(
    const float* logits, const int32_t* slot_of, uint8_t* record, uint32_t n_experts, uint32_t k,
    uint32_t token, const uint8_t* cached, const AresNear* near, uint32_t rule, uint32_t mode,
    uint32_t from_rank, float below_weight, uint32_t min_closeness, uint32_t near_count) {
    const AresPrune prune = {rule, mode, from_rank, below_weight, min_closeness, near_count};
    __shared__ AresPickShared sh;
    __shared__ AresPruneShared ps;
    __shared__ uint32_t rows_of[ARES_EXPERT_MAX_EXPERTS];
    uint32_t* ids = reinterpret_cast<uint32_t*>(record + sizeof(AresRouteHeader));
    float* weights = reinterpret_cast<float*>(record + sizeof(AresRouteHeader) + 4 * static_cast<size_t>(k));
    float weight[ARES_MAX_BATCH];
#pragma unroll
    for (int b = 0; b < ARES_MAX_BATCH; b++) {
        weight[b] = 0.0f;
    }
    const float w = ares_expert_pick_row_pruned(logits, ids, weights, n_experts, k, cached, near, prune, sh, ps);
    weight[0] = w;
    ares_expert_write_groups(w >= 0.0f ? 1u : 0u, weight, slot_of, record, n_experts, k, token, rows_of);
}

// ares_expert_pick with pruning: a block per row; ares_expert_group makes the
// groups from what it leaves in `logits`.
ARES_KERNEL ares_expert_pick_pruned(
    float* logits, uint8_t* record, uint32_t n_experts, uint32_t k, uint32_t n_rows,
    const uint8_t* cached, const AresNear* near, uint32_t rule, uint32_t mode, uint32_t from_rank,
    float below_weight, uint32_t min_closeness, uint32_t near_count) {
    const AresPrune prune = {rule, mode, from_rank, below_weight, min_closeness, near_count};
    __shared__ AresPickShared sh;
    __shared__ AresPruneShared ps;
    const uint32_t b = blockIdx.x;
    const uint32_t cap = n_rows * k;
    uint32_t* ids = reinterpret_cast<uint32_t*>(record + sizeof(AresRouteHeader)) + b * k;
    float* weights =
        reinterpret_cast<float*>(record + sizeof(AresRouteHeader) + 4 * static_cast<size_t>(cap)) + b * k;
    float* row = logits + static_cast<size_t>(b) * n_experts;
    const float w = ares_expert_pick_row_pruned(row, ids, weights, n_experts, k, cached, near, prune, sh, ps);
    if (threadIdx.x < n_experts) {
        row[threadIdx.x] = w;
    }
}
