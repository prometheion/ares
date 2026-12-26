// The prediction of a later layer's picks: the routers of the next layers applied to the rows
// a layer's router reads, and the experts each would pick, as a list the host reads ahead of
// those layers' own routers (Pre-gated MoE, FATE, Run My AI).
//
// The logits are the float weight kernel's (mmvq_float.cuh) with a router per row of the
// grid: blockIdx.y names the router, and its logits follow those of the router before. The
// picks are a block per router with a thread per expert: a thread counts, row by row, the
// experts with a larger logit (equal: a lower index), which is the rank the router's own
// selection gives (every score keeps the order of the logits; a router with a bias ranks by what
// its own selection ranks by), and keeps its best rank over the rows; only
// the experts that can be among the first `k` of a row count (ares_rank_top). An expert is
// predicted when some row ranks it among the first `k`; the list holds the predicted experts
// by their best rank, then by number.
//
// A list is `token`, the number of experts, then the experts:
//
//   list[0]      the step's token (the host ignores a list of another step)
//   list[1]      n, at most k * n_rows
//   list[2 + i]  the i-th expert
#pragma once

#include "common.cuh"
#include "expert_layout.cuh"
#include "expert_router.cuh"
#include "mmvq_float.cuh"

// The logits of two routers (`w1` may equal `w0` when one is wanted: the grid then has one
// row), for the rows of `aq` as ares_expert_logits reads them: y[r][b][e].
extern "C" __global__ void __launch_bounds__(ARES_ROUTER_WARPS * 32) ares_expert_predict_logits(
    const uint8_t* w0, const uint8_t* w1, const int8_t* aq, float* y, uint32_t n_in,
    uint32_t n_out, uint32_t n_batch) {
    const uint8_t* w = blockIdx.y == 0 ? w0 : w1;
    float* out = y + static_cast<size_t>(blockIdx.y) * n_batch * n_out;
    ares_mmvf<AresF32, ARES_ROUTER_WARPS, 1>(w, aq, out, n_in, n_out, n_batch);
}

// The predicted experts of each router: one block per router of n_experts threads (rounded up
// to whole warps). `bias0` and `bias1` are the routers' biases, or null. `logits` as ares_expert_predict_logits writes them; `lists` a list of
// `stride` words per router.
ARES_KERNEL ares_expert_predict_pick(
    const float* logits, uint32_t* lists, uint32_t stride, uint32_t n_experts, uint32_t k,
    uint32_t n_rows, uint32_t token, const float* bias0, const float* bias1, uint32_t score,
    uint32_t bias_on_logit) {
    const AresRouterForm form = {blockIdx.x == 0 ? bias0 : bias1, score, bias_on_logit, 1.0f, 0.0f};
    __shared__ AresRankShared sh;
    __shared__ float partial[32];
    __shared__ uint32_t count;
    const uint32_t e = threadIdx.x;
    const bool live = e < n_experts;
    const float* mine = logits + static_cast<size_t>(blockIdx.x) * n_rows * n_experts;
    if (e == 0) {
        count = 0;
    }
    // The rank of every row (exact for the first k: ares_rank_top), and the best of them.
    uint32_t best = 0xffffffffu;
    for (uint32_t b = 0; b < n_rows; b++) {
        float v = live ? mine[static_cast<size_t>(b) * n_experts + e] : -INFINITY;
        if (form.bias != nullptr) {
            v = ares_router_choice(v, ares_router_score(v, live, form, partial), live, form);
        }
        best = min(best, ares_rank_top(v, live, k, sh));
        __syncthreads();
    }
    // The predicted experts, ranked among themselves by their best rank, then by number.
    const bool picked = live && best < k;
    if (picked) {
        const uint32_t i = atomicAdd(&count, 1u);
        sh.value[i] = __uint_as_float(best);
        sh.expert[i] = e;
    }
    __syncthreads();
    uint32_t* list = lists + static_cast<size_t>(blockIdx.x) * stride;
    if (picked) {
        const uint32_t n = count;
        uint32_t at = 0;
        for (uint32_t i = 0; i < n; i++) {
            const uint32_t other = __float_as_uint(sh.value[i]);
            at += (other < best || (other == best && sh.expert[i] < e)) ? 1u : 0u;
        }
        list[2 + at] = e;
    }
    if (e == 0) {
        list[0] = token;
        list[1] = count;
    }
}
