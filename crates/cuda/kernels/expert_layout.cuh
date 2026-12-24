// What the kernels of the mixture of experts share: the route record that the
// router writes for a layer of a step, and the slot of an expert.
//
// A layer's experts are not all on the device. Those that are sit in slots of
// a pool: `stride` bytes each, the three matrices of an expert one behind the
// other in the file's quantized bytes (gate at 0, up at `up_offset`, down at
// `down_offset`; src/experts.rs `ExpertShape` computes them). The layer's
// slot table says where each expert is: `slot_of[e]` is its slot, or -1.
//
// The host changes the table while steps run (an upload ends with the write
// of its table entry), under two rules that the kernels rely on:
//
// - An entry appears only after the expert's bytes are in the slot.
// - An entry is removed, and its slot overwritten, only while no kernel of
//   the layer can be reading the slot: between the steps, or for an expert
//   that the layer's router did not pick in the step that is running.
//
// So an entry that a kernel finds stays valid while the kernel runs, and an
// expert that the router picked and that has no entry yet will get one: the
// kernel waits for it on the device (expert_ffn.cuh). The host never has to
// synchronise with the step to repair a miss.
//
// The host may also compute a missing expert itself, on the CPU, instead of
// uploading it. Each layer then has a **host share** on the device
// (AresHostShare below): the host claims groups of the layer's record in it,
// the kernels leave those groups out, and the down kernel adds the host's
// weighted sum of them to the rows' outputs, waiting for it on the device as
// it would for a slot. Three more rules:
//
// - A missing expert of the running step gets a table entry or a claim,
//   never both: the host does not write an entry for an expert it has
//   claimed until the step is past the layer.
// - A claim and a sum are marked with the token of the record they answer
//   (plus one, so that zeroed memory claims nothing), and the tokens of two
//   records that use the same share one after the other differ. Marks of an
//   earlier record are then never taken for the running one.
// - The sum is on the device before its mark is written.
//
// A layer whose record has no missing expert reads nothing of the share.
#pragma once

#include "common.cuh"

// The most experts a layer may have: the router's selection runs in one
// thread block with a thread per expert.
#define ARES_EXPERT_MAX_EXPERTS 1024

// Warps of a block of the router's logits, a warp per expert (experts.cu): blocks small enough
// that a layer's 512 experts spread evenly over the multiprocessors of the cards (the shape of
// the dense float kernel, 8 experts a block, gave 64 blocks: 2 or 3 on each of an RTX 3060's
// 28 multiprocessors).
#define ARES_ROUTER_WARPS 2

// The most experts the router picks per row.
#define ARES_EXPERT_MAX_K 16

// How long a block waits for an expert that has no slot before it gives up,
// in polls of the table entry: minutes. An expert that never arrives is a bug
// of the caller; the rows that wanted it then get NaN instead of a device
// that hangs for good.
#if ARES_HIP
// A poll goes to the card's memory and rests a while behind it (ares_hip_poll_pause): a
// microsecond or less, so about two minutes.
#define ARES_EXPERT_MAX_POLLS 0x08000000u
#else
#define ARES_EXPERT_MAX_POLLS 0xF0000000u
#endif

// What a copy of the host's writes while a kernel runs, on AMD's cards. The host does not make
// their kernels wait unless it is asked to (`expert_handoff` in crates/gpu/src/cuda.rs says why:
// a spinning kernel holds its hardware queue, which the copy may share), and what they read must
// not come from a cache that was filled before the copy:
//
// - `ARES_ARRIVING` makes a load volatile, one that passes every cache a copy passes. For what
//   lies beside words the kernel has read before (the host's sums behind its claims).
// - `ares_hip_arrived` empties the caches after a wait, for what is read in bulk (an expert's
//   weights). On RDNA 4 that is the L2 cache too: its copy engine writes past it.
#if ARES_HIP
#define ARES_ARRIVING volatile
#define ARES_POLL_PAUSE ares_hip_poll_pause();
#else
#define ARES_ARRIVING
#define ARES_POLL_PAUSE
#endif

// The most groups a record can have: ARES_MAX_BATCH rows of
// ARES_EXPERT_MAX_K picks.
#define ARES_HOST_MAX_GROUPS 128

// What the kernels' wait for a missing expert ends with instead of a slot,
// when the host has claimed the expert's group.
#define ARES_EXPERT_ON_HOST (-2)

// What the wait ends with when the expert is read where it lies in RAM (AresFarExpert).
#define ARES_EXPERT_IN_RAM (-3)

// An expert of the RAM tier that the decode kernels read where it lies, over the link (#219):
// the addresses of its three matrices in page-locked host memory that is mapped for the device.
// A layer that reads its misses so has a table of these next to its slot table, one per expert
// (`far` of the kernels; null where the layer has none), which the host keeps beside the slot
// table, under the rules of the slot table:
//
// - A record is published (its `gate` written, behind `up` and `down`) only once the expert's
//   bytes are in RAM, and it is withdrawn (`gate` 0), and the RAM slot written again, only while
//   no kernel of the layer can be reading it: between the steps.
// - The kernels read an expert from its VRAM slot where it has one, else from RAM where its
//   record is published, and wait for either otherwise. The two hold the same bytes.
// - An expert the host has claimed (AresHostShare) is not published while the step is at the
//   layer, as for a slot.
struct AresFarExpert {
    uint64_t gate;  // 0: the expert is not readable in RAM
    uint64_t up;
    uint64_t down;
    uint64_t reserved;
};

static_assert(sizeof(AresFarExpert) == 32, "the host writes the records by offsets");

// Where the down matrix of `expert` is for a kernel that runs after the gate and up kernel of the
// same record: in its slot, or where it lies in RAM; null where it is in neither (the host
// computes it, or it never arrived).
static __device__ __forceinline__ const uint8_t* ares_expert_down_at(const uint8_t* pool, uint64_t stride,
                                                                     uint32_t down_offset, const int32_t* slot_of,
                                                                     const AresFarExpert* far, uint32_t expert) {
    const int32_t slot = slot_of[expert];
    if (slot >= 0) {
        return pool + static_cast<size_t>(slot) * stride + down_offset;
    }
    if (far != nullptr && far[expert].gate != 0) {
        return reinterpret_cast<const uint8_t*>(far[expert].down);
    }
    return nullptr;
}

// The host share of a layer. Behind it, at ARES_HOST_SUM_OFFSET, are the sums:
// n_rows rows of n_out f32, row b's being the sum over the claimed groups
// that row b picked of weight * expert output.
struct AresHostShare {
    // claim[g] == token + 1: the host computes group g of the record `token`.
    uint32_t claim[ARES_HOST_MAX_GROUPS];
    // done == token + 1: the sums for the record `token` are behind this.
    uint32_t done;
    uint32_t reserved[3];
};

#define ARES_HOST_SUM_OFFSET 528

static_assert(sizeof(AresHostShare) == ARES_HOST_SUM_OFFSET, "the host writes the share by offsets");

// The head of a route record. The record of a layer and step is, in this
// order (cap = n_rows * k):
//   AresRouteHeader
//   uint32_t ids[cap]          row b's picks at [b * k, (b + 1) * k), largest first
//   float    weights[cap]      their renormalised weights
//   AresExpertGroup groups[cap]  the picked experts, each once, ascending
struct AresRouteHeader {
    uint32_t token;      // the caller's number for the record
    uint32_t n_groups;   // distinct experts picked by the rows
    uint32_t n_missing;  // of those, how many had no slot when the router ran
    uint32_t n_pairs;    // n_rows * k
};

// One picked expert and the rows that picked it.
struct AresExpertGroup {
    uint32_t expert;
    int32_t slot;         // the table's entry when the router ran, -1 for none
    uint32_t rows;        // bit b: row b picked the expert
    uint32_t first_pair;  // pairs (row, expert) of the groups before this one
    float weight[ARES_MAX_BATCH];  // row b's weight for the expert
};

static_assert(sizeof(AresRouteHeader) == 16, "the host reads the record by offsets");
static_assert(sizeof(AresExpertGroup) == 48, "the host reads the record by offsets");

static __device__ __forceinline__ const AresRouteHeader* ares_route_header(const uint8_t* record) {
    return reinterpret_cast<const AresRouteHeader*>(record);
}

static __device__ __forceinline__ const AresExpertGroup* ares_route_groups(const uint8_t* record, uint32_t cap) {
    return reinterpret_cast<const AresExpertGroup*>(record + sizeof(AresRouteHeader) + 8 * static_cast<size_t>(cap));
}

// The index, among the pairs of a group, of row `b` (which must be in `rows`).
static __device__ __forceinline__ uint32_t ares_pair_of_row(uint32_t rows, uint32_t b) {
    return __popc(rows & ((1u << b) - 1u));
}

// The position of hidden value `j` (0..31) in its group of 32 as the gate and up kernel stores
// the hidden values of a pair (ares_expert_gate_up): `order` 0 in the order of the values, 1
// for the down kernel of Q2_0 (expert_down_q2.cuh): in each half of 16, position 4 c + m holds
// value 4 m + c, so that word c of a half holds the values that a 32-bit word of Q2_0 codes
// has in its fields 2 c of every byte.
static __device__ __forceinline__ uint32_t ares_hidden_position(uint32_t j, uint32_t order) {
    return order == 0 ? j : (j & 16) | ((j & 3) << 2) | ((j >> 2) & 3);
}
