// The other devices of a push over peer access (sum_peer.cuh, layer_merge.cuh):
// where one device writes its partial and its token on each of them.
//
// A push of N devices gives every device a receive area of N - 1 regions, one
// per other device in device order, and N - 1 groups of flags. Device `s`
// writes its partial into region `s < r ? s : s - 1` of device `r` and its
// token into the flags of that group. The mesh keeps a table of the targets
// on every device (`Mesh::push`): an entry per other device, in device order.
// Every device then adds the N partials in device order, its own at its rank,
// so that all of them hold the bitwise same sum. For two devices that is the
// sum of the two partials, as before there were more.
#pragma once

#include <cstdint>

// The most devices of one push (ARES_MERGE_MAX_DEVICES, MAX_DEVICES of the runtime).
#define ARES_PUSH_MAX_DEVICES 8

struct AresPushPeer {
    // This device's region of the other device's receive area (peer memory: write only).
    uint8_t* recv;
    // This device's group of the other device's flags (peer memory: write only).
    uint32_t* flags;
};

// The region of device `from` in the receive area of device `to`.
static __device__ __forceinline__ uint32_t ares_push_region(uint32_t from, uint32_t to) {
    return from < to ? from : from - 1;
}

// Whether every flag of `n_peers` groups `stride` apart at `at` holds `token` or a later one (a
// peer may be a call ahead: in unsigned arithmetic, at most 2^31 - 1 ahead). Polls each in turn,
// at most `max_polls` times in all; false when it gave up.
static __device__ __forceinline__ bool ares_push_wait(const uint32_t* flags, uint32_t stride, uint32_t n_peers,
                                                      uint32_t at, uint32_t token, uint32_t max_polls) {
    uint32_t polls = 0;
    for (uint32_t k = 0; k < n_peers; k++) {
        const volatile uint32_t* flag = reinterpret_cast<const volatile uint32_t*>(&flags[k * stride + at]);
        while (*flag - token > 0x7fffffffu) {
            if (++polls == max_polls) {
                return false;
            }
        }
    }
    return true;
}
