// What a drafter's layer of experts needs besides the router and the expert kernels: its
// steps run on the device alone (a chain of links that the host neither waits for nor reads
// before the step ends), so a pick whose expert has no slot in VRAM is left out instead of
// waited for (the router's pruning, rule skip, with the weights renormalised), and the host
// learns the picks from counts the device keeps, after the step.
#pragma once

#include "common.cuh"
#include "expert_layout.cuh"

// present[e] = 1 where the slot table names a slot for expert e, 0 where it has none: the
// byte per expert the pruning reads. A thread per expert.
ARES_KERNEL ares_expert_present(const int32_t* slot_of, uint8_t* present, uint32_t n_experts) {
    const uint32_t e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e < n_experts) {
        present[e] = slot_of[e] >= 0 ? 1 : 0;
    }
}

// counts[e] += the rows of the record that picked expert e: the router's picks (the record's
// ids, which pruning leaves as the router made them), whether they were computed or not. A
// thread per pair.
ARES_KERNEL ares_expert_count_picks(const uint8_t* record, uint32_t cap, uint32_t n_experts, uint32_t* counts) {
    const uint32_t pair = blockIdx.x * blockDim.x + threadIdx.x;
    if (pair >= cap) {
        return;
    }
    const uint32_t* ids = reinterpret_cast<const uint32_t*>(record + sizeof(AresRouteHeader));
    const uint32_t id = ids[pair];
    if (id < n_experts) {
        atomicAdd(&counts[id], 1u);
    }
}
