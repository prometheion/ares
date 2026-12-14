// The sum of the devices' partial results over peer access, as one kernel per
// device and no copy.
//
// This is the peer-to-peer AllReduce of Piggidragon's llama.cpp fork
// (ggml-cuda/allreduce-p2p.cu), with f32 on the link so every device gets the
// exact sum, for any number of devices (push_peer.cuh). On consumer cards with
// patched peer access a kernel can write into another device's memory but
// cannot read from it, so the data is pushed: each device writes its partial
// into every other device's receive area and then a token into that device's
// flags, waits for the tokens the others write into its own flags, and adds
// the partials in device order. Only local memory is polled, and the data
// crosses each link once, as posted writes.
#pragma once

#include "common.cuh"
#include "push_peer.cuh"

// The number of blocks of every launch. Each block has its own flag.
#define ARES_SUM_PEER_BLOCKS 8

// How long a block waits for its peers before it gives up, in polls of their
// flags: minutes, far beyond any real wait for another device's layer. A peer
// that never arrives is a bug in the caller; the result is then NaN
// everywhere instead of a device that hangs for good.
#define ARES_SUM_PEER_MAX_POLLS 0xF0000000u

// out = the sum of every device's data in device order, n values, grid of
// ARES_SUM_PEER_BLOCKS blocks.
//
//   data, out    on this device; out may be data
//   peers        the other devices, in device order: where this device writes
//                (n_peers entries, on this device; push_peer.cuh)
//   own_recv     this device's receive area for this call: the others' data,
//                n_peers regions `stride` bytes apart, in device order
//   own_flags    this device's flags: n_peers groups of `n_flags`
//   own_rank     this device's place in the device order
//   token        the number of this call; it grows by one per call
//
// `ares_sum_peer2_f32` is the same for two devices, its loops over the devices
// unrolled.
template <uint32_t MAX_DEVICES>
static __device__ __forceinline__ void ares_sum_peer_of(const float* data, float* out, const AresPushPeer* peers,
                                                        const uint8_t* own_recv, const uint32_t* own_flags,
                                                        uint64_t stride, uint32_t n_flags, uint32_t n_peers,
                                                        uint32_t own_rank, uint32_t n, uint32_t token) {
    __shared__ uint32_t arrived;

    const uint32_t per = (n + gridDim.x - 1) / gridDim.x;
    const uint32_t i0 = blockIdx.x * per;
    const uint32_t i1 = i0 + per < n ? i0 + per : n;

    const uint32_t n_devices = n_peers + 1 < MAX_DEVICES ? n_peers + 1 : MAX_DEVICES;
    for (uint32_t k = 0; k + 1 < n_devices; k++) {
        float* dst = reinterpret_cast<float*>(peers[k].recv);
        for (uint32_t i = i0 + threadIdx.x; i < i1; i += blockDim.x) {
            dst[i] = data[i];
        }
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        // The data must be on its way before the tokens that announce it.
        __threadfence_system();
        for (uint32_t k = 0; k + 1 < n_devices; k++) {
            *reinterpret_cast<volatile uint32_t*>(&peers[k].flags[blockIdx.x]) = token;
        }
        const bool ok =
            ares_push_wait(own_flags, n_flags, n_devices - 1, blockIdx.x, token, ARES_SUM_PEER_MAX_POLLS);
        __threadfence();
        arrived = ok ? 1u : 0u;
    }
    __syncthreads();

    const bool ok = arrived != 0;
    for (uint32_t i = i0 + threadIdx.x; i < i1; i += blockDim.x) {
        float s = 0.0f;
#pragma unroll
        for (uint32_t r = 0; r < MAX_DEVICES; r++) {
            if (r >= n_devices) {
                break;
            }
            const float t = r == own_rank
                                ? data[i]
                                : reinterpret_cast<const float*>(own_recv + ares_push_region(r, own_rank) * stride)[i];
            s = r == 0 ? t : s + t;
        }
        out[i] = ok ? s : __int_as_float(0x7fc00000);
    }
}

ARES_KERNEL ares_sum_peer_f32(const float* data, float* out, const AresPushPeer* peers, const uint8_t* own_recv,
                              const uint32_t* own_flags, uint64_t stride, uint32_t n_flags, uint32_t n_peers,
                              uint32_t own_rank, uint32_t n, uint32_t token) {
    ares_sum_peer_of<ARES_PUSH_MAX_DEVICES>(data, out, peers, own_recv, own_flags, stride, n_flags, n_peers, own_rank,
                                            n, token);
}

ARES_KERNEL ares_sum_peer2_f32(const float* data, float* out, const AresPushPeer* peers, const uint8_t* own_recv,
                               const uint32_t* own_flags, uint64_t stride, uint32_t n_flags, uint32_t n_peers,
                               uint32_t own_rank, uint32_t n, uint32_t token) {
    ares_sum_peer_of<2>(data, out, peers, own_recv, own_flags, stride, n_flags, n_peers, own_rank, n, token);
}
