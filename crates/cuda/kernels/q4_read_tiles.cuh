// The fused read of a stream mixer on the tensor cores: what q4_read_one.cuh does in one launch
// (the write of the last half block's output, the norm of the streams, `down @ xn` and
// `inject @ xn`, lo, `up @ lo`, the gated mean and its quantization), with f16 products of 16 rows
// of weights by eight columns, one per row of activations, whatever the rows of the step.
//
// The two halves of q4_fused.cuh sum in f32 on the CUDA cores: every weight costs instructions
// per row, the values of more than four rows do not fit the registers (`down` was read twice for
// eight), and each block of the first half norms its stream again. Here the instruction takes
// eight columns at once, so one row and eight take the same time, a read's time is that of
// its bytes, and a row's bits do not depend on the others by construction: the columns do the same
// arithmetic on it.
//
// One grid has three groups of blocks, each of which waits for the one before with a count
// (`counters`, as ares_q4_read_one: a device starts the blocks of a grid in the order of their
// numbers, so what a block waits for has started):
//
//   norms   rows * hc blocks (none for one row): the write and the norm of a stream of a
//           row, its values as f16 divided by a power of two (act_f16.cuh)
//   downs   hc * tiles blocks: a tile of 16 rows of `down` (or the rows of `inject`)
//           against a stream of every row, one partial sum per stream
//   ups     n / 32 blocks: 32 values of the mixed input of every row
//
// The blocks of the last two start the copies of their weights into shared memory before they
// wait, so nearly all bytes of a mixer are on their way while the norms run.
//
// The weights are decoded from shared memory into the registers the instruction takes, as f16:
// the values of a type rounded once, as the tile kernels of the prompts round them (mm.cuh). The
// sums are f32. Not for AMD's cards, which promise no order between the blocks of a grid.
#pragma once

#include "act_f16.cuh"
#include "q4_fused.cuh"

#if !ARES_HIP

// The rows of weights of an instruction and of a block of the second group.
#define ARES_Q4_TILE_ROWS 16
// The parts a stream's values are walked in, and the steps of 16 values of a part that a warp
// takes: a block has n / 256 warps.
#define ARES_Q4_TILE_SEGMENTS 4
#define ARES_Q4_TILE_STEPS 4
// The most warps of a block (streams of 4096 values).
#define ARES_Q4_TILE_WARPS 16

// The part of 16 consecutive values of a row of weights (`j` a multiple of 16, as `run4`'s) that
// the lanes with column `pair` of an instruction hold: values 2 * pair and 2 * pair + 1 in
// `lo`, those 8 further on in `hi`, each two f16.
template <class W>
struct AresQ4Tile {
    static __device__ __forceinline__ void run16(const uint8_t* s, uint32_t j, uint32_t pair, uint32_t ty,
                                                 uint32_t& lo, uint32_t& hi) {
        const uint32_t four = j + (pair >> 1) * 4;
        const float4 a = W::run4(s, four, ty), b = W::run4(s, four + 8, ty);
        const bool second = (pair & 1) != 0;
        lo = second ? pack_half2(a.z, a.w) : pack_half2(a.x, a.y);
        hi = second ? pack_half2(b.z, b.w) : pack_half2(b.x, b.y);
    }
};

// Two signed bytes in the low half of `q` times the f16 pair `d`: a byte with its top bit
// flipped is the low byte of the f16 number 1024 + (q + 128), less 1152 it is q.
static __device__ __forceinline__ uint32_t ares_q4_tile_codes(uint32_t q, __half2 d) {
    const uint32_t bits = __byte_perm(q ^ 0x8080u, 0x64646464u, 0x4140), bias = 0x64806480u;
    const __half2 code = __hsub2(*reinterpret_cast<const __half2*>(&bits), *reinterpret_cast<const __half2*>(&bias));
    const __half2 v = __hmul2(code, d);
    return *reinterpret_cast<const uint32_t*>(&v);
}

// Q8_0: the four values are in one block.
template <>
struct AresQ4Tile<AresQ4Blocks<8>> {
    static __device__ __forceinline__ void run16(const uint8_t* s, uint32_t j, uint32_t pair, uint32_t, uint32_t& lo,
                                                 uint32_t& hi) {
        const uint8_t* b = s + (j >> 5) * 34;
        const __half h = *reinterpret_cast<const __half*>(b);
        const __half2 d = __halves2half2(h, h);
        const uint16_t* q = reinterpret_cast<const uint16_t*>(b + 2 + (j & 16) + 2 * pair);
        lo = ares_q4_tile_codes(q[0], d);
        hi = ares_q4_tile_codes(q[4], d);
    }
};

// Waits until `count` blocks have counted up `counter`. False when they never did.
static __device__ __forceinline__ bool ares_q4_wait_count(const uint32_t* counter, uint32_t count) {
    const volatile uint32_t* c = reinterpret_cast<const volatile uint32_t*>(counter);
    uint32_t polls = 0;
    while (*c < count) {
        if (++polls == ARES_Q4_MAX_POLLS) {
            return false;
        }
        ARES_POLL_PAUSE
    }
    __threadfence();
    return true;
}

// Counts the block up in `counter` behind everything its threads wrote.
static __device__ __forceinline__ void ares_q4_count_up(uint32_t* counter) {
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        atomicAdd(counter, 1u);
    }
}

// The arguments of a read that its blocks share.
struct AresQ4TileRead {
    const float* r_src;
    float* r_dst;
    const float* block_out;
    const float* peer_out;
    const uint32_t* peer_flags;
    uint64_t peer_stride;
    const float* inj;
    const float* norm;
    uint32_t token, n_peers;
    // The normed streams: rows * hc * n f16, then the factor of each (row, stream), f32.
    __half* xn;
    float* factors;
    float* downp;
    float* injp;
    uint32_t rows, hc, n, rank;
};

// The write and the norm of stream `c` of row `row` by the threads of a block: into the residual
// and the normed streams where `keep`, and the normed values into `local` as well, in shared
// memory, where it is not null. `behind` runs once the loads of the stream are on their way: the
// copies of a block's weights, which would hold them up. Gives the power of two they were
// divided by.
template <class F>
static __device__ __forceinline__ float ares_q4_tile_norm(const AresQ4TileRead& a, uint32_t row, uint32_t c, float eps,
                                                          bool keep, __half* local, F behind) {
    __shared__ float part[32];
    __shared__ float peaks[32];
    __shared__ uint32_t arrived;
    const uint32_t chunks = a.n >> 2;
    const bool write = a.block_out != nullptr || a.peer_out != nullptr;
    if (a.peer_out != nullptr) {
        if (threadIdx.x == 0) {
            const bool there = ares_q4_wait_peers(a.peer_flags, a.n_peers, a.peer_stride, row, a.token);
            __threadfence();
            arrived = there ? 1u : 0u;
        }
        __syncthreads();
    }
    const bool ok = a.peer_out == nullptr || arrived != 0;
    const size_t at = (static_cast<size_t>(row) * a.hc + c) * chunks;
    const float4* src4 = reinterpret_cast<const float4*>(a.r_src) + at;
    const float4* own4 = reinterpret_cast<const float4*>(a.block_out) + static_cast<size_t>(row) * chunks;
    const float4* w4 = reinterpret_cast<const float4*>(a.norm) + static_cast<size_t>(c) * chunks;
    const float factor =
        write ? 2.0f * ares_sigmoid(a.inj[static_cast<size_t>(row) * a.hc + c] / static_cast<float>(a.hc)) : 0.0f;
    float4 v[ARES_Q4_RESIDENT], w[ARES_Q4_RESIDENT], own[ARES_Q4_RESIDENT];
#pragma unroll
    for (int k = 0; k < ARES_Q4_RESIDENT; k++) {
        const uint32_t i = threadIdx.x + k * blockDim.x;
        v[k] = w[k] = own[k] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (i < chunks) {
            v[k] = src4[i];
            w[k] = w4[i];
            if (a.block_out != nullptr) {
                own[k] = own4[i];
            }
        }
    }
    behind();
    float ssq = 0.0f, peak = 0.0f;
#pragma unroll
    for (int k = 0; k < ARES_Q4_RESIDENT; k++) {
        const uint32_t i = threadIdx.x + k * blockDim.x;
        if (i < chunks) {
            float4 x = v[k];
            if (write) {
                float4 o = own[k];
                // The peers' shares in the order of the peers.
                for (uint32_t q = 0; a.peer_out != nullptr && q < a.n_peers; q++) {
                    const float4 p = (reinterpret_cast<const float4*>(ares_q4_region(a.peer_out, q, a.peer_stride)) +
                                      static_cast<size_t>(row) * chunks)[i];
                    o = make_float4(o.x + p.x, o.y + p.y, o.z + p.z, o.w + p.w);
                }
                x = make_float4(fmaf(o.x, factor, x.x), fmaf(o.y, factor, x.y), fmaf(o.z, factor, x.z),
                                fmaf(o.w, factor, x.w));
                if (!ok) {
                    const float nan = __int_as_float(0x7fc00000);
                    x = make_float4(nan, nan, nan, nan);
                }
                if (keep) {
                    (reinterpret_cast<float4*>(a.r_dst) + at)[i] = x;
                }
            }
            v[k] = x;
            ssq += ares_q4_dot4(x, x);
            peak = fmaxf(peak, ares_f16_act_max4(make_float4(x.x * w[k].x, x.y * w[k].y, x.z * w[k].z, x.w * w[k].w)));
        }
    }
    const float scale = rsqrtf(ares_block_sum(ssq, part) / static_cast<float>(a.n) + eps);
    peak = ares_f16_act_block_max(peak, peaks) * scale;
    float down, up;
    ares_f16_act_scale(peak, &down, &up);
    __half* const h = a.xn + at * 4;
#pragma unroll
    for (int k = 0; k < ARES_Q4_RESIDENT; k++) {
        const uint32_t i = threadIdx.x + k * blockDim.x;
        if (i < chunks) {
            const float4 y = make_float4(v[k].x * scale * w[k].x, v[k].y * scale * w[k].y, v[k].z * scale * w[k].z,
                                         v[k].w * scale * w[k].w);
            if (keep) {
                ares_f16_act_store(h, i, y, down);
            }
            if (local != nullptr) {
                ares_f16_act_store(local, i, y, down);
            }
        }
    }
    if (keep && threadIdx.x == 0) {
        a.factors[static_cast<size_t>(row) * a.hc + c] = up;
    }
    return up;
}

// The 16 bytes of shared memory between the rows of a stage of `len` bytes a row, at whatever
// alignment each begins.
static __host__ __device__ __forceinline__ uint32_t ares_q4_tile_pitch(uint32_t len) {
    return (len + 30) & ~15u;
}

// Block `item` of the second group: stream `item / tiles` of every row against tile
// `item % tiles` of the rows of `down`, the last tile those of `inject` when there is one
// (`with_inject`). A step of one row (`ONE`) has no norms: each block makes its stream's values
// itself, which costs less than waiting for them, and the first tile keeps them. The stream is
// walked in ARES_Q4_TILE_SEGMENTS parts of its values, of which
// `ring` are in shared memory or on their way at once, each part shared by the warps.
template <class W, bool ONE>
static __device__ __forceinline__ void ares_q4_tile_down(const AresQ4TileRead& a, uint32_t item, uint32_t tiles,
                                                         bool with_inject, const uint8_t* down, const uint8_t* inject,
                                                         uint32_t types, uint32_t blocks, uint32_t ring, float eps,
                                                         const uint32_t* normed) {
    __shared__ uint32_t there;
    constexpr int SEGMENTS = ARES_Q4_TILE_SEGMENTS, STEPS = ARES_Q4_TILE_STEPS;
    const uint32_t lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const uint32_t gq = lane >> 2, tq = lane & 3;
    const uint32_t c = item / tiles, tile = item - c * tiles;
    const bool is_inject = with_inject && tile + 1 == tiles;
    const uint32_t ty = is_inject ? (types >> 8) & 0xffu : types & 0xffu;
    const uint32_t code = is_inject ? blocks >> 16 : blocks & 0xffffu;
    const uint32_t bv = (code & 0xffu) != 0 ? code & 0xffu : 256u, bb = code >> 8;
    // The values and bytes of a part, whole blocks of the type.
    const uint32_t part = a.n / SEGMENTS, len = part / bv * bb;
    const size_t row_bytes = static_cast<size_t>(a.hc) * SEGMENTS * len;
    const uint32_t j0 = is_inject ? 0u : tile * ARES_Q4_TILE_ROWS;
    const uint32_t nj = is_inject ? a.hc : min(a.rank - j0, static_cast<uint32_t>(ARES_Q4_TILE_ROWS));
    const uint8_t* src = (is_inject ? inject : down) + j0 * row_bytes + static_cast<size_t>(c) * SEGMENTS * len;
    const uint32_t pitch = ares_q4_tile_pitch(len), pieces = pitch >> 4;
    const uint32_t stage = ARES_Q4_TILE_ROWS * pitch;
    auto issue = [&](uint32_t s) {
        if (s < SEGMENTS) {
            uint8_t* to = ares_q4_dynamic + s % ring * stage;
            for (uint32_t p = threadIdx.x; p < nj * pieces; p += blockDim.x) {
                const uint32_t j = p / pieces, o = (p - j * pieces) * 16;
                const uintptr_t from = reinterpret_cast<uintptr_t>(src + j * row_bytes + s * len);
                const uintptr_t first = from & ~static_cast<uintptr_t>(15);
                if (first + o < from + len) {
                    cp_async16(to + j * pitch + o, reinterpret_cast<const uint8_t*>(first + o));
                }
            }
        }
        cp_async_commit();
    };
    auto issue_ring = [&]() {
        for (uint32_t s = 0; s < ring; s++) {
            issue(s);
        }
    };
    __half* const local = reinterpret_cast<__half*>(ares_q4_dynamic + ring * stage);
    float factor = 0.0f;
    if constexpr (ONE) {
        factor = ares_q4_tile_norm(a, 0, c, eps, tile == 0, local, issue_ring);
    } else {
        issue_ring();
        if (threadIdx.x == 0) {
            there = ares_q4_wait_count(normed, a.rows * a.hc) ? 1u : 0u;
        }
    }
    __syncthreads();
    // The warp's values of the stream as the columns of its instructions, and the power of two they
    // were divided by: read past L1, as another block of the launch wrote them.
    uint32_t b[SEGMENTS][STEPS][2];
    const uint32_t q = threadIdx.x, t = q & 7;
    [[maybe_unused]] const __half* x = a.xn + (static_cast<size_t>(gq) * a.hc + c) * a.n + warp * STEPS * 16 + 2 * tq;
#pragma unroll
    for (int s = 0; s < SEGMENTS; s++) {
#pragma unroll
        for (int f = 0; f < STEPS; f++) {
            b[s][f][0] = b[s][f][1] = 0u;
            if (gq < a.rows) {
                if constexpr (ONE) {
                    const uint32_t* at =
                        reinterpret_cast<const uint32_t*>(local + s * part + (warp * STEPS + f) * 16 + 2 * tq);
                    b[s][f][0] = at[0];
                    b[s][f][1] = at[4];
                } else {
                    const uint32_t* at = reinterpret_cast<const uint32_t*>(x + s * part + 16 * f);
                    b[s][f][0] = __ldcg(at);
                    b[s][f][1] = __ldcg(at + 4);
                }
            }
        }
    }
    if constexpr (!ONE) {
        factor = t < a.rows ? __ldcg(&a.factors[static_cast<size_t>(t) * a.hc + c]) : 0.0f;
    }
    float sum[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
    const uint32_t r0 = min(gq, nj - 1), r1 = min(gq + 8, nj - 1);
    auto multiply = [&](auto reader) {
        using Reader = decltype(reader);
#pragma unroll
        for (int s = 0; s < SEGMENTS; s++) {
            ares_q4_wait_copies(ring - 1);
            __syncthreads();
            const uint8_t* base = ares_q4_dynamic + s % ring * stage;
            const uint8_t* w0 = base + r0 * pitch + (reinterpret_cast<uintptr_t>(src + r0 * row_bytes + s * len) & 15);
            const uint8_t* w1 = base + r1 * pitch + (reinterpret_cast<uintptr_t>(src + r1 * row_bytes + s * len) & 15);
#pragma unroll
            for (int f = 0; f < STEPS; f++) {
                const uint32_t j = (warp * STEPS + f) * 16;
                uint32_t m[4];
                Reader::run16(w0, j, tq, ty, m[0], m[2]);
                Reader::run16(w1, j, tq, ty, m[1], m[3]);
                mma_f16_f32(sum[f & 1], m, b[s][f][0], b[s][f][1]);
            }
            // The next part into the place of this one, once every warp has read it.
            if (s + ring < SEGMENTS) {
                __syncthreads();
            }
            issue(s + ring);
        }
    };
    if (!is_inject || (types & 0xffu) == ty) {
        multiply(AresQ4Tile<W>());
    } else {
        multiply(AresQ4Tile<AresQ4Any>());
    }
    // The warps' sums take the place of the weights, which every warp has read.
    __syncthreads();
    float(*red)[ARES_Q4_TILE_ROWS * 8] = reinterpret_cast<float(*)[ARES_Q4_TILE_ROWS * 8]>(ares_q4_dynamic);
#pragma unroll
    for (int e = 0; e < 4; e++) {
        red[warp][(gq + 8 * (e >> 1)) * 8 + 2 * tq + (e & 1)] = sum[0][e] + sum[1][e];
    }
    __syncthreads();
    const uint32_t j = q >> 3;
    if (j < nj && t < a.rows) {
        const uint32_t n_warps = blockDim.x >> 5;
        float total = 0.0f;
        for (uint32_t w = 0; w < n_warps; w++) {
            total += red[w][q];
        }
        total = ONE || there != 0 ? total * factor : __int_as_float(0x7fc00000);
        const size_t at = static_cast<size_t>(t) * a.hc + c;
        if (is_inject) {
            a.injp[at * a.hc + j] = total;
        } else {
            a.downp[at * a.rank + j0 + j] = total;
        }
    }
}

// Block `group` of the last group: the values [32 group, 32 group + 32) of the mixed input of
// every row.
template <class W>
static __device__ __forceinline__ void ares_q4_tile_up(const AresQ4TileRead& a, uint32_t group, const uint8_t* up,
                                                       uint32_t up_ty, uint32_t block, int8_t* act, float* inj_out,
                                                       const AresPeer* peers, uint32_t n_peers, uint32_t token,
                                                       const uint32_t* summed, uint32_t n_downs, uint32_t ring) {
    // The power of two the low-rank values of a row are divided by, and what puts it back.
    __shared__ float2 factors[8];
    __shared__ uint32_t there;
    const uint32_t lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const uint32_t gq = lane >> 2, tq = lane & 3;
    const uint32_t bv = (block & 0xffu) != 0 ? block & 0xffu : 256u;
    const uint32_t row_bytes = a.rank / bv * (block >> 8);
    // The low-rank values of the rows, then the rows of `up` of `ring` streams; the gated values
    // take the place of all of it once every gate is made.
    float* lo = reinterpret_cast<float*>(ares_q4_dynamic);
    float* mixed = lo;
    uint8_t* stages = reinterpret_cast<uint8_t*>(lo + a.rows * a.rank);
    const uint32_t stage_bytes = ares_q4_tile_pitch(32 * row_bytes);
    const uint8_t* rows0 = up + static_cast<size_t>(group) * 32 * row_bytes;
    const size_t stream_bytes = static_cast<size_t>(a.n) * row_bytes;
    for (uint32_t c = 0; c < min(ring, a.hc); c++) {
        ares_q4_stage(stages + c * stage_bytes, rows0 + c * stream_bytes, 32 * row_bytes);
    }
    cp_async_commit();
    if (threadIdx.x == 0) {
        there = ares_q4_wait_count(summed, n_downs) ? 1u : 0u;
    }
    __syncthreads();
    const float count = static_cast<float>(a.hc);
    // lo = silu(down / hc), four values of a row and turn; the loads of two turns and of four
    // streams are on their way together.
    const uint32_t fours = a.rows * a.rank >> 2;
    for (uint32_t at = threadIdx.x; at < fours; at += 2 * blockDim.x) {
        float4 d[2];
        d[0] = d[1] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (uint32_t c0 = 0; c0 < a.hc; c0 += 4) {
            float4 v[2][4];
#pragma unroll
            for (uint32_t k = 0; k < 2; k++) {
                const uint32_t u = at + k * blockDim.x, t = u / (a.rank >> 2), j = u - t * (a.rank >> 2);
#pragma unroll
                for (uint32_t c = 0; c < 4; c++) {
                    v[k][c] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    if (u < fours && c0 + c < a.hc) {
                        v[k][c] = __ldcg(reinterpret_cast<const float4*>(a.downp) +
                                         (static_cast<size_t>(t) * a.hc + c0 + c) * (a.rank >> 2) + j);
                    }
                }
            }
#pragma unroll
            for (uint32_t k = 0; k < 2; k++) {
#pragma unroll
                for (uint32_t c = 0; c < 4; c++) {
                    d[k] = make_float4(d[k].x + v[k][c].x, d[k].y + v[k][c].y, d[k].z + v[k][c].z, d[k].w + v[k][c].w);
                }
            }
        }
#pragma unroll
        for (uint32_t k = 0; k < 2; k++) {
            const uint32_t u = at + k * blockDim.x;
            if (u < fours) {
                float4 v = make_float4(ares_silu(d[k].x / count), ares_silu(d[k].y / count), ares_silu(d[k].z / count),
                                       ares_silu(d[k].w / count));
                if (there == 0) {
                    v.x = v.y = v.z = v.w = __int_as_float(0x7fc00000);
                }
                reinterpret_cast<float4*>(lo)[u] = v;
            }
        }
    }
    __syncthreads();
    // Row t's largest value by warp t.
    if (warp < a.rows) {
        float peak = 0.0f;
        for (uint32_t j = lane; j < a.rank >> 2; j += 32) {
            peak = fmaxf(peak, ares_f16_act_max4(reinterpret_cast<const float4*>(lo + warp * a.rank)[j]));
        }
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, offset));
        }
        float divide, multiply;
        ares_f16_act_scale(peak, &divide, &multiply);
        if (lane == 0) {
            factors[warp] = make_float2(divide, multiply);
        }
    }
    if (group == 0 && inj_out != nullptr) {
        for (uint32_t q = threadIdx.x; q < a.rows * a.hc; q += blockDim.x) {
            const uint32_t t = q / a.hc, k = q - t * a.hc;
            float s = 0.0f;
            for (uint32_t c = 0; c < a.hc; c++) {
                s += __ldcg(&a.injp[(static_cast<size_t>(t) * a.hc + c) * a.hc + k]);
            }
            inj_out[q] = s;
        }
    }
    // The gates: a tile of 16 of the 32 rows of a stream per warp, the rows of activations the
    // columns (those past the step's hold what was there; nothing reads their sums).
    const uint32_t n_warps = blockDim.x >> 5;
    // At least eight warps: a warp has one tile of up to four streams, two of eight.
    float gates[2][4];
    uint32_t q = warp;
    for (uint32_t first = 0; first < a.hc; first += ring) {
        cp_async_wait<0>();
        __syncthreads();
        const uint32_t end = min(first + ring, a.hc);
        for (; q < 2 * end; q += n_warps) {
            const uint32_t c = q >> 1, i0 = (q & 1) * ARES_Q4_TILE_ROWS;
            const uint8_t* w0 = stages + (c - first) * stage_bytes +
                                (reinterpret_cast<uintptr_t>(rows0 + c * stream_bytes) & 15) +
                                (i0 + gq) * row_bytes;
            const uint8_t* w1 = w0 + 8 * row_bytes;
            const float* x = lo + gq * a.rank + 2 * tq;
            const float divide = gq < a.rows ? factors[gq].x : 0.0f;
            float s[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
            for (uint32_t j = 0; j < a.rank; j += 32) {
#pragma unroll
                for (int f = 0; f < 2; f++) {
                    uint32_t m[4];
                    AresQ4Tile<W>::run16(w0, j + 16 * f, tq, up_ty, m[0], m[2]);
                    AresQ4Tile<W>::run16(w1, j + 16 * f, tq, up_ty, m[1], m[3]);
                    float2 b0 = make_float2(0.0f, 0.0f), b1 = b0;
                    if (gq < a.rows) {
                        b0 = *reinterpret_cast<const float2*>(x + j + 16 * f);
                        b1 = *reinterpret_cast<const float2*>(x + j + 16 * f + 8);
                    }
                    mma_f16_f32(s[f], m, pack_half2(b0.x * divide, b0.y * divide),
                                pack_half2(b1.x * divide, b1.y * divide));
                }
            }
#pragma unroll
            for (int e = 0; e < 4; e++) {
                const uint32_t t = 2 * tq + (e & 1);
                if (t < a.rows) {
                    const float gate = ares_sigmoid((s[0][e] + s[1][e]) * factors[t].y);
                    if (q < n_warps) {
                        gates[0][e] = gate;
                    } else {
                        gates[1][e] = gate;
                    }
                }
            }
        }
        if (end < a.hc) {
            __syncthreads();
            for (uint32_t c = end; c < min(end + ring, a.hc); c++) {
                ares_q4_stage(stages + (c - end) * stage_bytes, rows0 + c * stream_bytes, 32 * row_bytes);
            }
            cp_async_commit();
        }
    }
    __syncthreads();
#pragma unroll
    for (int k = 0; k < 2; k++) {
        const uint32_t tile = warp + k * n_warps, c = tile >> 1;
#pragma unroll
        for (int e = 0; e < 4; e++) {
            const uint32_t t = 2 * tq + (e & 1), i = (tile & 1) * ARES_Q4_TILE_ROWS + gq + 8 * (e >> 1);
            if (tile < 2 * a.hc && t < a.rows) {
                const size_t stream = static_cast<size_t>(t) * a.hc + c;
                const float x = __half2float(__ushort_as_half(
                    __ldcg(reinterpret_cast<const unsigned short*>(a.xn + stream * a.n + group * 32 + i))));
                mixed[stream * 32 + i] = x * __ldcg(&a.factors[stream]) * gates[k][e];
            }
        }
    }
    __syncthreads();
    if (warp < a.rows) {
        ares_q4_mix_rows(mixed, act, peers, n_peers, token, a.hc, a.n, a.rows, group);
    }
}

// The read for one reader of `down` and `up` (`inject` of its type, else by its id), a kernel for
// one row (`ares_q4_read_tiles##SUFFIX`) and one for two to eight
// (`ares_q4_read_rows_tiles##SUFFIX`), which give a row the same bits. The arguments are
// ares_q4_read_one's, without its plans: `shape` holds the types of `down` and `inject`, hc and
// the tiles of a stream (with that of `inject`, when it is not null), `blocks` the values and
// bytes of their blocks, `up_code` those of `up` and its type. `xn` is scratch of rows * hc * n
// f32. Blocks of n / 8 threads (n a multiple of 256, from 2048 to 4096); the rank a multiple of
// 32. `ring` holds, in its lowest byte, the streams whose rows of `up` a block of the last group
// stages at once, and above it the parts of a stream one of the second does.
template <class W, bool ONE>
static __device__ __forceinline__ void ares_q4_read_tiles_t(
    const float* r_src, float* r_dst, const float* block_out, const float* peer_out, const uint32_t* peer_flags,
    uint32_t token, uint32_t n_peers, uint64_t peer_stride, const float* inj, const float* norm, float* xn,
    const uint8_t* down, const uint8_t* inject, float* downp, uint32_t shape, uint32_t n, uint32_t rank, float eps,
    uint32_t rows, uint32_t blocks, const uint8_t* up, int8_t* act, float* inj_out, const AresPeer* peers_out,
    uint32_t n_peers_out, uint32_t token_out, uint32_t up_code, uint32_t* counters, uint32_t ring) {
    const uint32_t hc = (shape >> 16) & 0xffu, tiles = shape >> 24;
    rows = ONE ? 1u : rows;
    AresQ4TileRead a;
    a.r_src = r_src;
    a.r_dst = r_dst;
    a.block_out = block_out;
    a.peer_out = peer_out;
    a.peer_flags = peer_flags;
    a.peer_stride = peer_stride;
    a.inj = inj;
    a.norm = norm;
    a.token = token;
    a.n_peers = n_peers;
    a.xn = reinterpret_cast<__half*>(xn);
    a.factors = xn + (static_cast<size_t>(rows) * hc * n >> 1);
    a.downp = downp;
    a.injp = downp + static_cast<size_t>(rows) * hc * rank;
    a.rows = rows;
    a.hc = hc;
    a.n = n;
    a.rank = rank;
    const uint32_t downs = hc * tiles;
    uint32_t block = blockIdx.x;
    if constexpr (!ONE) {
        const uint32_t norms = rows * hc;
        if (block < norms) {
            ares_q4_tile_norm(a, block / hc, block % hc, eps, true, nullptr, []() {});
            ares_q4_count_up(&counters[0]);
            return;
        }
        block -= norms;
    }
    if (block < downs) {
        ares_q4_tile_down<W, ONE>(a, block, tiles, inject != nullptr, down, inject, shape & 0xffffu, blocks, ring >> 8,
                                  eps, &counters[0]);
        ares_q4_count_up(&counters[1]);
        return;
    }
    ares_q4_tile_up<W>(a, block - downs, up, (up_code >> 16) & 0xffu, up_code & 0xffffu, act, inj_out, peers_out,
                       n_peers_out, token_out, &counters[1], downs, ring & 0xffu);
    __syncthreads();
    // Every block that waits is past its wait: the last one leaves the counters zero.
    if (threadIdx.x == 0 && atomicAdd(&counters[2], 1u) == (n >> 5) - 1) {
        counters[0] = 0;
        counters[1] = 0;
        counters[2] = 0;
    }
}

// The registers are those with which a multiprocessor of 64K holds three blocks of 256 threads
// (ARES_Q4_ONE_REGS).
#define ARES_Q4_READ_TILES_OF(NAME, W, ONE)                                                                           \
    extern "C" __global__ void __maxnreg__(80) NAME(                                                                  \
        const float* r_src, float* r_dst, const float* block_out, const float* peer_out, const uint32_t* peer_flags,  \
        uint32_t token, uint32_t n_peers, uint64_t peer_stride, const float* inj, const float* norm, float* xn,       \
        const uint8_t* down, const uint8_t* inject, float* downp, uint32_t shape, uint32_t n, uint32_t rank, float eps,\
        uint32_t rows, uint32_t blocks, const uint8_t* up, int8_t* act, float* inj_out, const AresPeer* peers_out,    \
        uint32_t n_peers_out, uint32_t token_out, uint32_t up_code, uint32_t* counters, uint32_t ring) {              \
        ares_q4_read_tiles_t<W, ONE>(                                                                                 \
            r_src, r_dst, block_out, peer_out, peer_flags, token, n_peers, peer_stride, inj, norm, xn, down,          \
            inject, downp, shape, n, rank, eps, rows, blocks, up, act, inj_out, peers_out, n_peers_out,               \
            token_out, up_code, counters, ring);                                                                      \
    }
#define ARES_Q4_READ_TILES(SUFFIX, W)                          \
    ARES_Q4_READ_TILES_OF(ares_q4_read_tiles##SUFFIX, W, true) \
    ARES_Q4_READ_TILES_OF(ares_q4_read_rows_tiles##SUFFIX, W, false)

#endif  // !ARES_HIP
