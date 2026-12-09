// The fused read of a stream mixer in one launch (q4_fused.cuh has its two halves): the
// write of the last half block's output, the norm of the streams, `down @ xn` and
// `inject @ xn`, then lo, `up @ lo`, the gated mean and its quantization.
//
// The second half needs every sum of the first (each of its blocks multiplies `up` with all
// of `lo`), so the read was two launches, each with a fixed cost of some 4 us (the launch,
// the reads before the weights arrive, the tail) on a read of 20. Here one grid has the
// blocks of both: the first `down_blocks` do the first launch's work and count up a word of
// the stream's counters when they are done; the others do the second's, and start the copies
// of their rows of `up` into shared memory before they wait for that count, so those bytes
// are on their way while the first half ends. The device starts the blocks of a grid in the
// order of their numbers (as a single-pass scan's look-back assumes, CUB's), so a block of the
// second half starts only when every block it waits for has started, and the first half has
// as many blocks as the device keeps at once, as its own launch has. The last block of the
// second half leaves the counters zero for the next read of the stream. The halves are the
// device functions of the two launches with their arguments, so a read gives the bits of the
// two launches.
//
// The kernel for one row keeps to the registers of the first launch's on Ampere and Ada (80:
// three blocks of 256 threads on a multiprocessor of 64K registers); without the cap the second
// half's code takes it to 86, two blocks, and the first half runs on two thirds of the blocks.
// Where the first launch takes fewer (Blackwell's, 48 to 69), the cap keeps fewer of its blocks
// on a multiprocessor than its own launch has, and the Rust side (`Q4Kernels::one_launch` in
// src/q4.rs) takes the two launches; so it does wherever the one launch's registers leave
// fewer blocks of the first half than the first launch's. Where they do not, a probe at load
// decides (`Q4Kernels::measure_read`): for one row of Q4_K and Q5_K the RTX 4070 gains nothing
// from the one launch.
#pragma once

#include "q4_fused.cuh"

// The read in one launch: the arguments of ares_q4_read_down, then those of ares_q4_read_up
// that it does not share (its inject values `inj_out`, its peers' list and count with their
// token, its plan, and the block code of `up` with its type in bits 16 to 23), then the
// stream's counters (two words, zero) and the number of blocks of the first half. The block
// is that of the first launch (n / 8 threads rounded up to whole warps), at least
// ARES_Q4_UP_THREADS; its dynamic shared memory is what the larger half needs.
template <class W, int GD, int GU>
static __device__ __forceinline__ void ares_q4_read_one_t(
    const float* r_src, float* r_dst, const float* block_out, const float* peer_out, const uint32_t* peer_flags,
    uint32_t token, uint32_t n_peers, uint64_t peer_stride, const float* inj, const float* norm, float* xn,
    const uint8_t* down, const uint8_t* inject, float* downp, uint32_t shape, uint32_t n, uint32_t rank, float eps,
    uint32_t rows, uint32_t plan, uint32_t pitch, uint32_t blocks, const uint8_t* up, int8_t* act, float* inj_out,
    const AresPeer* peers_out, uint32_t n_peers_out, uint32_t token_out, uint32_t up_plan, uint32_t up_code,
    uint32_t* counters, uint32_t down_blocks) {
    if (blockIdx.x < down_blocks) {
        ares_q4_read_down_t<W, GD>(r_src, r_dst, block_out, peer_out, peer_flags, token, n_peers, peer_stride, inj,
                                   norm, xn, down, inject, downp, shape, n, rank, eps, rows, plan, pitch, blocks,
                                   blockIdx.x);
        // Every thread's sums, normed values and residual are in memory before the count.
        __threadfence();
        __syncthreads();
        if (threadIdx.x == 0) {
            atomicAdd(&counters[0], 1u);
        }
        return;
    }
    const uint32_t hc = (shape >> 16) & 0xffu;
    const uint32_t group = blockIdx.x - down_blocks;
    ares_q4_read_up_t<W, GU>(xn, downp, up, act, inj_out, peers_out, n_peers_out, token_out,
                             (up_code >> 16) & 0xffu, hc, n, rank, rows, up_plan, up_code & 0xffffu, group,
                             counters, down_blocks);
    // Thread 0 is past its wait, as every block of the second half that counts here: the
    // last one leaves the counters zero.
    if (threadIdx.x == 0 && atomicAdd(&counters[1], 1u) == (n >> 5) - 1) {
        counters[0] = 0;
        counters[1] = 0;
    }
}

// The read in one launch for one reader of `down`, `inject` (of its type, else by its id) and
// `up` (of its type): `ares_q4_read_one##SUFFIX` for one row and `ares_q4_read_rows_one##SUFFIX`
// for up to ARES_MAX_BATCH, the groups of rows of the two launches. `BOUNDS` as for them.
#define ARES_Q4_READ_ONE(NAME, W, GD, GU, BOUNDS)                                                                \
    extern "C" __global__ void BOUNDS NAME(                                                                      \
        const float* r_src, float* r_dst, const float* block_out, const float* peer_out,                         \
        const uint32_t* peer_flags, uint32_t token, uint32_t n_peers, uint64_t peer_stride, const float* inj,    \
        const float* norm, float* xn, const uint8_t* down, const uint8_t* inject, float* downp, uint32_t shape,  \
        uint32_t n, uint32_t rank, float eps, uint32_t rows, uint32_t plan, uint32_t pitch, uint32_t blocks,     \
        const uint8_t* up, int8_t* act, float* inj_out, const AresPeer* peers_out, uint32_t n_peers_out,         \
        uint32_t token_out, uint32_t up_plan, uint32_t up_code, uint32_t* counters, uint32_t down_blocks) {      \
        ares_q4_read_one_t<W, GD, GU>(r_src, r_dst, block_out, peer_out, peer_flags, token, n_peers,             \
                                      peer_stride, inj, norm, xn, down, inject, downp, shape, n, rank, eps,      \
                                      rows, plan, pitch, blocks, up, act, inj_out, peers_out, n_peers_out,       \
                                      token_out, up_plan, up_code, counters, down_blocks);                       \
    }
#define ARES_Q4_READS_ONE(SUFFIX, W, BOUNDS, BOUNDS_ONE)                         \
    ARES_Q4_READ_ONE(ares_q4_read_one##SUFFIX, W, 1, 1, BOUNDS_ONE)              \
    ARES_Q4_READ_ONE(ares_q4_read_rows_one##SUFFIX, W, 4, ARES_MAX_BATCH, BOUNDS)
// The register cap of the kernels for one row.
#define ARES_Q4_ONE_REGS __maxnreg__(80)
