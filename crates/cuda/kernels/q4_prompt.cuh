// The read of the stream mixer of qwen4exp for the rows of a prompt, without the gate in memory:
//
//   ares_q4_prompt_read    a block a row: the write of the last half block's output, the norm of
//                          the streams, the normed values as f16 activations (the input of the
//                          product of `down`), and `inject @ xn`
//   ares_q4_prompt_squash  lo = silu(down / hc) from the pieces of `down @ xn`, as f32 and f16
//   ares_q4_up_mix         the product of `up` on the tensor cores, whose sums stay in registers
//                          and go straight into the gated mean of the streams and its quantization
//
// Between the first two is the product of `down` in pieces (mm.cuh). The kernels of q4_wide.cuh
// have the steps apart: `up`'s sums go through memory there, four times the bytes of the mixed
// input, written once and read once.
//
// The first and the last are ported from Basalt (https://github.com/jesdga95/basalt, commit
// 14a54d72362ff3c92d15acc19fd3054cf20bc3b6, MIT License, Copyright (c) 2026 Jesus Gulfo),
// src/models/qwen4exp/prefill/kernels_body_hc.inc:
//
//   - `hc_read_kernel`: the streams' values held in registers from the write to the encoding, and
//     the dots of `inject` over the held values. A stream has 256 threads of its own there; here
//     every thread has a part of all streams, so that two blocks fit a multiprocessor, not one;
//   - `gr_up_mix_kernel` and `gr_up_mix_q_kernel`: tiles of 128 rows by 32 values of every stream,
//     three stages of shared memory, the order of the weight rows that gives a lane four adjacent
//     values, and the mean in the epilogue.
//
// Basalt follows ninfer's fused prefill mix there (https://github.com/Neroued/ninfer,
// src/ops/gated_residual/mix/fp8/rtx5090/fused_prefill.cuh, Apache License 2.0). What differs here:
//
//   - the matrices are in the file's type and decoded by the readers of the tile kernels
//     (mm_types.cuh) and of the fused read (q4_fused.cuh), not converted to rows of FP8;
//   - the products are of f16 with f32 sums, the residual is f32, and the normed streams are read
//     back as the f16 rows the product of `down` reads;
//   - the mixed input is written as quantized activations (quantize_act.cuh);
//   - the widths are arguments.
//
// A row's bits depend on the shape of the mixer alone: a sum is one chain over K in order whatever
// block and lane it falls to. Not built for AMD's cards, whose reads keep q4_wide.cuh.
#pragma once

#include "common.cuh"

#if !ARES_HIP

#include "act_f16.cuh"
#include "layer_math.cuh"
#include "mm_types.cuh"
#include "mm_types_more.cuh"
#include "q4_fused.cuh"

// The most streams of a mixer the two kernels take, and the most threads of a block of the first:
// one for every four values of a stream.
#define ARES_Q4_PROMPT_STREAMS 4
#define ARES_Q4_PROMPT_MAX_THREADS 1024
// The rows of a step that ask L2 for the weights of `inject`: more than start at once on a card
// find them there.
#define ARES_Q4_PROMPT_FIRST 64

static __device__ __forceinline__ float ares_warp_max(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, offset));
    }
    return v;
}

// The read of row `blockIdx.x` up to the product of `down`: the arguments and results of
// ares_q4_wide_read_t (q4_wide.cuh) but for the normed streams in f32, which it does not give.
// That kernel reads the residual it has just written again; here a thread holds its values from the
// write to the f16 rows. One block per row, with a thread for four values of every stream (n / 4 of
// them, rounded up to whole warps), so that it holds one run of them a stream.
template <class W>
static __device__ __forceinline__ void ares_q4_prompt_read_t(float* r, const float* block_out, const float* inj,
                                                             const float* norm, __half* x16, const uint8_t* inject,
                                                             float* inj_out, uint32_t ty, uint32_t block, uint32_t rows,
                                                             uint32_t hc, uint32_t n, float eps) {
    constexpr uint32_t HC = ARES_Q4_PROMPT_STREAMS;
    __shared__ float squares[HC][32], peaks[32], dots[HC][32];
    const uint32_t row = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, warps = blockDim.x >> 5;
    const uint32_t chunks = n >> 2;
    const bool live = tid < chunks, write = block_out != nullptr;
    float4* const r4 = reinterpret_cast<float4*>(r) + static_cast<size_t>(row) * hc * chunks + tid;
    const float4* const w4 = reinterpret_cast<const float4*>(norm) + tid;
    const float4 zero = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    // The first rows of a step find the mixer's weights in no cache. `inject` is read behind the
    // first wait of the block, a stream at a time: they ask L2 for this thread's part of it now, a
    // thread for eight (at most a line of 128 bytes).
    const uint32_t bv = (block & 0xffu) != 0 ? block & 0xffu : 256u;
    const size_t row_bytes = static_cast<size_t>(hc * n / bv) * (block >> 8);
    if (inject != nullptr && live && row < ARES_Q4_PROMPT_FIRST && lane % 8 == 0) {
#pragma unroll
        for (uint32_t c = 0; c < HC; c++) {
#pragma unroll
            for (uint32_t j = 0; j < HC; j++) {
                if (c < hc && j < hc) {
                    const uint32_t at = 4 * (c * chunks + tid) / bv;
                    ares_prefetch_l2(inject + j * row_bytes + static_cast<size_t>(at) * (block >> 8));
                }
            }
        }
    }
    // Every load is on its way before the first value is used, the norm's weights too.
    float4 v[HC], w[HC], o = zero;
    float factor[HC];
#pragma unroll
    for (uint32_t c = 0; c < HC; c++) {
        v[c] = live && c < hc ? r4[c * chunks] : zero;
        w[c] = live && c < hc ? w4[c * chunks] : zero;
        factor[c] = write && c < hc ? inj[static_cast<size_t>(row) * hc + c] : 0.0f;
    }
    if (write && live) {
        o = reinterpret_cast<const float4*>(block_out)[static_cast<size_t>(row) * chunks + tid];
    }
#pragma unroll
    for (uint32_t c = 0; c < HC; c++) {
        if (c < hc) {
            float4 x = v[c];
            if (write && live) {
                const float f = 2.0f * ares_sigmoid(factor[c] / static_cast<float>(hc));
                x = make_float4(fmaf(o.x, f, x.x), fmaf(o.y, f, x.y), fmaf(o.z, f, x.z), fmaf(o.w, f, x.w));
                r4[c * chunks] = x;
                v[c] = x;
            }
            const float ssq = ares_warp_sum((x.x * x.x + x.y * x.y) + (x.z * x.z + x.w * x.w));
            if (lane == 0) {
                squares[c][warp] = ssq;
            }
        }
    }
    __syncthreads();
    float peak = 0.0f, dot[HC];
#pragma unroll
    for (uint32_t j = 0; j < HC; j++) {
        dot[j] = 0.0f;
    }
#pragma unroll
    for (uint32_t c = 0; c < HC; c++) {
        if (c < hc) {
            const float ssq = ares_warp_sum(lane < warps ? squares[c][lane] : 0.0f);
            const float scale = rsqrtf(ssq / static_cast<float>(n) + eps);
            if (live) {
                const uint32_t at = c * chunks;
                const float4 x = v[c], y = w[c];
                v[c] = make_float4(x.x * scale * y.x, x.y * scale * y.y, x.z * scale * y.z, x.w * scale * y.w);
                peak = fmaxf(peak, ares_f16_act_max4(v[c]));
                if (inject != nullptr) {
#pragma unroll
                    for (uint32_t j = 0; j < HC; j++) {
                        if (j < hc) {
                            dot[j] += ares_q4_dot4(W::run4(inject + j * row_bytes, 4 * (at + tid), ty), v[c]);
                        }
                    }
                }
            }
        }
    }
    peak = ares_warp_max(peak);
    if (lane == 0) {
        peaks[warp] = peak;
    }
#pragma unroll
    for (uint32_t j = 0; j < HC; j++) {
        if (inject != nullptr && j < hc) {
            const float s = ares_warp_sum(dot[j]);
            if (lane == 0) {
                dots[j][warp] = s;
            }
        }
    }
    __syncthreads();
    if (inject != nullptr && tid < hc) {
        float s = 0.0f;
        for (uint32_t w = 0; w < warps; w++) {
            s += dots[tid][w];
        }
        inj_out[static_cast<size_t>(row) * hc + tid] = s;
    }
    float down, up;
    ares_f16_act_scale(ares_warp_max(lane < warps ? peaks[lane] : 0.0f), &down, &up);
    if (tid == 0) {
        ares_f16_act_factors(x16, hc * n, rows)[row] = up;
    }
    __half* const h = x16 + static_cast<size_t>(row) * ares_f16_act_pitch(hc * n);
#pragma unroll
    for (uint32_t c = 0; c < HC; c++) {
        if (live && c < hc) {
            ares_f16_act_store(h, c * chunks + tid, v[c], down);
        }
    }
}

#define ARES_Q4_PROMPT_READ(NAME, W)                                                                          \
    extern "C" __global__ void __launch_bounds__(ARES_Q4_PROMPT_MAX_THREADS)                                   \
        NAME(float* r, const float* block_out, const float* inj, const float* norm, __half* x16,              \
             const uint8_t* inject, float* inj_out, uint32_t ty, uint32_t block, uint32_t rows, uint32_t hc,  \
             uint32_t n, float eps) {                                                                         \
        ares_q4_prompt_read_t<W>(r, block_out, inj, norm, x16, inject, inj_out, ty, block, rows, hc, n, eps); \
    }

// ---------------------------------------------------------------------------
// The low-rank values, with the arguments and the bits of ares_q4_wide_squash (q4_wide.cuh), for
// up to ARES_Q4_PROMPT_PIECES parts of `down`. That kernel reads the parts of a value one after the
// other, each a wait for L2; here a thread has four values and asks for them in every part at once.
// One block per row; a rank of ARES_Q4_MAX_RANK is four turns of its 64 threads.
#define ARES_Q4_PROMPT_PIECES 16
#define ARES_Q4_PROMPT_SQUASH_THREADS 64

extern "C" __global__ void __launch_bounds__(ARES_Q4_PROMPT_SQUASH_THREADS)
    ares_q4_prompt_squash(const float* parts, float* lo, __half* lo16, uint32_t pieces, uint32_t rows, uint32_t rank,
                          float hc) {
    constexpr uint32_t PIECES = ARES_Q4_PROMPT_PIECES, THREADS = ARES_Q4_PROMPT_SQUASH_THREADS;
    constexpr uint32_t TURNS = ARES_Q4_MAX_RANK / 4 / THREADS;
    __shared__ float partial[32];
    const uint32_t row = blockIdx.x, chunks = rank >> 2;
    const size_t at = static_cast<size_t>(row) * chunks, all = static_cast<size_t>(rows) * chunks;
    const float4* const p4 = reinterpret_cast<const float4*>(parts) + at;
    float4 v[TURNS];
    float peak = 0.0f;
#pragma unroll
    for (uint32_t u = 0; u < TURNS; u++) {
        const uint32_t i = threadIdx.x + u * THREADS;
        v[u] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (i < chunks) {
            float4 part[PIECES];
#pragma unroll
            for (uint32_t p = 0; p < PIECES; p++) {
                if (p < pieces) {
                    part[p] = p4[p * all + i];
                }
            }
            float4 s = part[0];
#pragma unroll
            for (uint32_t p = 1; p < PIECES; p++) {
                if (p < pieces) {
                    s = make_float4(s.x + part[p].x, s.y + part[p].y, s.z + part[p].z, s.w + part[p].w);
                }
            }
            v[u] = make_float4(ares_silu(s.x / hc), ares_silu(s.y / hc), ares_silu(s.z / hc), ares_silu(s.w / hc));
            reinterpret_cast<float4*>(lo)[at + i] = v[u];
            peak = fmaxf(peak, ares_f16_act_max4(v[u]));
        }
    }
    peak = ares_f16_act_block_max(peak, partial);
    float down, up;
    ares_f16_act_scale(peak, &down, &up);
    if (threadIdx.x == 0) {
        ares_f16_act_factors(lo16, rank, rows)[row] = up;
    }
    __half* const h = lo16 + static_cast<size_t>(row) * ares_f16_act_pitch(rank);
#pragma unroll
    for (uint32_t u = 0; u < TURNS; u++) {
        const uint32_t i = threadIdx.x + u * THREADS;
        if (i < chunks) {
            ares_f16_act_store(h, i, v[u], down);
        }
    }
}

// ---------------------------------------------------------------------------
// The product of `up` with the gated mean.
//
// A block takes ROWS rows of the step and ARES_Q4_UP_VALUES values of the mixed input, so the rows
// of `up` of those values in every stream: 128 at four streams. The rows of the step are the A
// operand of `mma` (16 rows) and the weights the B operand (8 columns); a warp has 32 rows and 16
// values, all streams.
//
// ROWS is 128, or 64 for steps of up to 64 rows: half of a wide block's warps would have no rows
// there, and two such blocks fill the registers of a multiprocessor, so the 64 blocks of a width
// of 2048 did not all fit an RTX 3060 (28 of them) at once. Narrow blocks fit four times. The
// sums are the same chains in both, bit for bit.
#define ARES_Q4_UP_VALUES 32
#define ARES_Q4_UP_WEIGHTS (ARES_Q4_PROMPT_STREAMS * ARES_Q4_UP_VALUES)

// The tiles in shared memory: `KC` values of K a stage, rows without a gap. Two of the types cut
// an item of 32 values into runs 32 values apart (mm.cuh), so their stages hold 64.
template <class T, int ROWS>
struct AresQ4UpTile {
    static constexpr int THREADS = ROWS * 2;
    static constexpr int KC = T::RUN_STRIDE == 16 ? 32 : 64;
    static constexpr int STAGES = KC == 32 && ROWS == 128 ? 3 : 2;
    static constexpr int ROW = KC * 2;  // bytes
    static constexpr int CHUNKS = ROW / 16;
    static constexpr int STAGE = (ROWS + ARES_Q4_UP_WEIGHTS) * ROW;
    static constexpr int BYTES = STAGES * STAGE + T::SMEM_BYTES;
    // Blocks that fit a multiprocessor: its blocks share about 100 KB, and at 128 registers a
    // thread 512 threads.
    static constexpr int BLOCKS = STAGES * STAGE <= 24576 ? 4 : STAGES * STAGE <= 49152 ? 2 : 1;
    // Where 16 bytes of a row are: their index is mixed with the row's, so that the eight rows an
    // `ldmatrix` reads lie in distinct banks.
    static __device__ __forceinline__ uint32_t at(uint32_t row, uint32_t chunk) {
        return row * ROW + ((chunk ^ ((row / (128 / ROW)) & (CHUNKS - 1))) << 4);
    }
};

// The value of the mixed input (of a block's 32) whose weights are column `g` of the tile. A warp
// has two instructions' columns, eight each; column c of instruction db is value 4 (c / 2) + 2 db +
// c % 2, so the lane that holds columns 2 q and 2 q + 1 of both has the values 4 q to 4 q + 3.
static __device__ __forceinline__ uint32_t ares_q4_up_value(uint32_t g) {
    const uint32_t s = g & 15, db = s >> 3, c = s & 7;
    return (g & 16) + 4 * (c >> 1) + 2 * db + (c & 1);
}

// 1 / (1 + e^-x) without the special cases of expf and of an exact division: above 88 it is 1 and
// below -88 it is 0, as the exact one is to f32.
static __device__ __forceinline__ float ares_q4_up_sigmoid(float x) {
    return __fdividef(1.0f, 1.0f + __expf(-x));
}

// lo16   `rows` rows of `rank` f16 activations (ares_q4_wide_squash)
// up     hc * n rows of `rank` values of the type T
// x16    `rows` rows of hc * n f16 activations, the normed streams
// act    the mixed input as quantized activations over rows * n values:
//          m[row][i] = (1 / hc) * sum_c x[row][c][i] * sigmoid(sum_k up[c n + i][k] * lo[row][k])
// rank and n are multiples of 32 (rank of 64 where a stage has as many), hc is at most
// ARES_Q4_PROMPT_STREAMS. The grid is n / 32 blocks by a block for every ROWS rows.
template <class T, int ROWS>
static __device__ __forceinline__ void ares_q4_up_mix_t(const __half* __restrict__ lo16, const uint8_t* __restrict__ up,
                                                        const __half* __restrict__ x16, int8_t* __restrict__ act,
                                                        uint32_t rows, uint32_t hc, uint32_t n, uint32_t rank) {
    using Tile = AresQ4UpTile<T, ROWS>;
    constexpr int STAGES = Tile::STAGES, KC = Tile::KC, HC = ARES_Q4_PROMPT_STREAMS;
    constexpr uint32_t THREADS = Tile::THREADS, A_BYTES = ROWS * Tile::ROW, ROW_WARPS = ROWS / 32;
    constexpr int A_PIECES = ROWS * Tile::CHUNKS / THREADS, ITEMS = KC / 32;
    // The items of 32 weights of a stage a thread decodes: one, or none in half of a wide block.
    constexpr int DECODES = ARES_Q4_UP_WEIGHTS * ITEMS > THREADS ? ARES_Q4_UP_WEIGHTS * ITEMS / THREADS : 1;
    static_assert(!AresFactor<T>::value, "the mixers of these files have no factors");
    ares_check_smem(Tile::BYTES);
    const uint32_t tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const uint32_t wm = warp % ROW_WARPS, wn = warp / ROW_WARPS;  // 32 rows of the step by 16 values
    const uint32_t row0 = blockIdx.y * ROWS, i0 = blockIdx.x * ARES_Q4_UP_VALUES;
    const uint32_t steps = rank / KC;
    // A warp without a row of the step decodes weights for the others and multiplies nothing.
    const bool live = row0 + wm * 32 < rows;
    const size_t lo_pitch = ares_act_f16_pitch(rank), x_pitch = ares_act_f16_pitch(hc * n);
    const size_t up_bytes = static_cast<size_t>(rank / T::BLOCK_VALUES) * T::BLOCK_BYTES;
    uint8_t* const table = ares_dyn_smem + STAGES * Tile::STAGE;
    if (T::SMEM_BYTES > 0) {
        T::init(table, tid, THREADS);
    }

    // The rows of the step: 16 bytes a thread and turn, by copies that run beside the products.
    const __half* from[A_PIECES];
    uint32_t to[A_PIECES];
    bool on[A_PIECES];
#pragma unroll
    for (int u = 0; u < A_PIECES; u++) {
        const uint32_t id = tid + u * THREADS, row = id / Tile::CHUNKS, chunk = id % Tile::CHUNKS;
        on[u] = row0 + row < rows;
        from[u] = lo16 + (on[u] ? row0 + row : 0) * lo_pitch + chunk * 8;
        to[u] = Tile::at(row, chunk);
    }
    auto load_rows = [&](uint32_t step) {
        uint8_t* const stage = ares_dyn_smem + (step % STAGES) * Tile::STAGE;
#pragma unroll
        for (int u = 0; u < A_PIECES; u++) {
            ares_cp_async16(stage + to[u], from[u] + step * KC, on[u] ? 16u : 0u);
        }
        ares_cp_commit();
    };
    // The weights: items of 32 values of a row, read into registers and decoded into the tile after
    // the products of the step before.
    struct Held {
        typename T::Raw raw[DECODES];
    };
    uint32_t item[DECODES], weight[DECODES];
    const uint8_t* w_row[DECODES];
    bool decodes[DECODES];
#pragma unroll
    for (int u = 0; u < DECODES; u++) {
        const uint32_t id = tid + u * THREADS;
        item[u] = id % ITEMS;
        weight[u] = id / ITEMS;
        const uint32_t stream = weight[u] / ARES_Q4_UP_VALUES;
        decodes[u] = weight[u] < ARES_Q4_UP_WEIGHTS && stream < hc;
        w_row[u] = up + (static_cast<size_t>(stream) * n + i0 + ares_q4_up_value(weight[u] % ARES_Q4_UP_VALUES)) * up_bytes;
    }
    auto load_weights = [&](uint32_t step, Held& held) {
#pragma unroll
        for (int u = 0; u < DECODES; u++) {
            if (decodes[u]) {
                const uint32_t g32 = step * ITEMS + item[u];
                held.raw[u] = ares_mm_load<T, true>(w_row[u], g32 >> 1, g32 & 1);
            }
        }
    };
    auto store_weights = [&](uint32_t step, const Held& held) {
        uint8_t* const to = ares_dyn_smem + (step % STAGES) * Tile::STAGE + A_BYTES;
#pragma unroll
        for (int u = 0; u < DECODES; u++) {
            if (decodes[u]) {
                const uint32_t g32 = step * ITEMS + item[u];
                uint32_t v[2][8];
                ares_mm_decode_item<T>(held.raw[u], g32 >> 1, g32 & 1, table, true, v);
#pragma unroll
                for (int run = 0; run < 2; run++) {
                    const uint32_t chunk = (item[u] * T::ITEM_STRIDE + run * T::RUN_STRIDE) >> 3;
                    *reinterpret_cast<uint4*>(to + Tile::at(weight[u], chunk)) =
                        make_uint4(v[run][0], v[run][1], v[run][2], v[run][3]);
                    *reinterpret_cast<uint4*>(to + Tile::at(weight[u], chunk + 1)) =
                        make_uint4(v[run][4], v[run][5], v[run][6], v[run][7]);
                }
            }
        }
    };

    // The streams' values the mean reads, into L2 while the product runs.
#pragma unroll
    for (int u = 0; u < 2; u++) {
        const uint32_t id = tid + u * THREADS, row = row0 + id / HC, c = id % HC;
        if (row < rows && c < hc) {
            ares_prefetch_l2(x16 + row * x_pitch + static_cast<size_t>(c) * n + i0);
        }
    }
    float acc[2][HC][2][4];
#pragma unroll
    for (int mt = 0; mt < 2; mt++) {
#pragma unroll
        for (int c = 0; c < HC; c++) {
#pragma unroll
            for (int db = 0; db < 2; db++) {
#pragma unroll
                for (int e = 0; e < 4; e++) {
                    acc[mt][c][db][e] = 0.0f;
                }
            }
        }
    }
    Held raw[STAGES - 1];
#pragma unroll
    for (int s = 0; s < STAGES - 1; s++) {
        if (s < static_cast<int>(steps)) {
            load_rows(s);
            load_weights(s, raw[s]);
        }
    }
    if (T::SMEM_BYTES > 0) {
        __syncthreads();
    }
#pragma unroll
    for (int s = 0; s < STAGES - 1; s++) {
        if (s < static_cast<int>(steps)) {
            store_weights(s, raw[s]);
        }
    }
#pragma unroll 1
    for (uint32_t step = 0; step < steps; step++) {
        const uint32_t next = step + STAGES - 1;
        if (next <= steps) {
            ares_cp_wait_group<STAGES - 2>();
        } else {
            ares_cp_wait_all();
        }
        __syncthreads();
        if (next < steps) {
            load_rows(next);
            load_weights(next, raw[0]);
        }
        const uint8_t* const a_at = ares_dyn_smem + (step % STAGES) * Tile::STAGE;
        const uint8_t* const b_at = a_at + A_BYTES;
        if (live) {
#pragma unroll
            for (int kk = 0; kk < KC / 16; kk++) {
                uint32_t a[2][4], b[HC][4];
#pragma unroll
                for (int mt = 0; mt < 2; mt++) {
                    ares_ldmatrix_x4(a[mt], a_at + Tile::at(wm * 32 + mt * 16 + (lane & 15), kk * 2 + (lane >> 4)));
                }
#pragma unroll
                for (int c = 0; c < HC; c++) {
                    const uint32_t row = c * ARES_Q4_UP_VALUES + wn * 16 + (lane & 7) + ((lane >> 4) << 3);
                    ares_ldmatrix_x4(b[c], b_at + Tile::at(row, kk * 2 + ((lane >> 3) & 1)));
                }
#pragma unroll
                for (int mt = 0; mt < 2; mt++) {
#pragma unroll
                    for (int c = 0; c < HC; c++) {
#pragma unroll
                        for (int db = 0; db < 2; db++) {
                            ares_mma_f16_k16(acc[mt][c][db], a[mt], b[c][db * 2], b[c][db * 2 + 1]);
                        }
                    }
                }
            }
        }
        if (next < steps) {
            store_weights(next, raw[0]);
        }
    }

    // The mean, by the formulas of ares_q4_mix_quant_of: a lane has four adjacent values of four
    // rows of the step. The arithmetic is a fifth of the time of a block, so the divisions are by
    // reciprocals and the sigmoid is of the fast functions (a few units in the last place of f32,
    // where the f16 inputs have 13 bits less).
    const float* const lo_factors = reinterpret_cast<const float*>(
        reinterpret_cast<const uint8_t*>(lo16) + ares_act_ds_offset(static_cast<size_t>(rows) * lo_pitch * 2));
    const float* const x_factors = reinterpret_cast<const float*>(
        reinterpret_cast<const uint8_t*>(x16) + ares_act_ds_offset(static_cast<size_t>(rows) * x_pitch * 2));
    const uint32_t g = lane >> 2, q = lane & 3, i = i0 + wn * 16 + 4 * q;
    const float share = 1.0f / static_cast<float>(hc);
    // A group of 32 values that shares a scale is two warps wide: they exchange their part of its
    // maximum, then of its codes' sum, over the products' shared memory.
    float* const shared = reinterpret_cast<float*>(ares_dyn_smem);
    float4 m[2][2];
    __syncthreads();
#pragma unroll
    for (int mt = 0; mt < 2; mt++) {
#pragma unroll
        for (int rh = 0; rh < 2; rh++) {
            const uint32_t at = wm * 32 + mt * 16 + rh * 8 + g, row = row0 + at;
            float4 s = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (row < rows) {
                const float by = lo_factors[row], x_by = x_factors[row];
                uint2 h[HC];
#pragma unroll
                for (uint32_t c = 0; c < HC; c++) {
                    if (c < hc) {
                        h[c] = *reinterpret_cast<const uint2*>(x16 + row * x_pitch + static_cast<size_t>(c) * n + i);
                    }
                }
#pragma unroll
                for (uint32_t c = 0; c < HC; c++) {
                    if (c < hc) {
                        const float2 xa = __half22float2(*reinterpret_cast<const __half2*>(&h[c].x));
                        const float2 xb = __half22float2(*reinterpret_cast<const __half2*>(&h[c].y));
                        s.x = fmaf(xa.x * x_by, ares_q4_up_sigmoid(acc[mt][c][0][rh * 2] * by), s.x);
                        s.y = fmaf(xa.y * x_by, ares_q4_up_sigmoid(acc[mt][c][0][rh * 2 + 1] * by), s.y);
                        s.z = fmaf(xb.x * x_by, ares_q4_up_sigmoid(acc[mt][c][1][rh * 2] * by), s.z);
                        s.w = fmaf(xb.y * x_by, ares_q4_up_sigmoid(acc[mt][c][1][rh * 2 + 1] * by), s.w);
                    }
                }
                s = make_float4(s.x * share, s.y * share, s.z * share, s.w * share);
            }
            m[mt][rh] = s;
            float peak = ares_f16_act_max4(s);
            peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, 1));
            peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, 2));
            if (q == 0) {
                shared[2 * at + wn] = peak;
            }
        }
    }
    __syncthreads();
    const size_t values = static_cast<size_t>(rows) * n;
    uint8_t* const base = reinterpret_cast<uint8_t*>(act);
    float scale[2][2];
#pragma unroll
    for (int mt = 0; mt < 2; mt++) {
#pragma unroll
        for (int rh = 0; rh < 2; rh++) {
            const uint32_t at = wm * 32 + mt * 16 + rh * 8 + g, row = row0 + at;
            const float4 s = m[mt][rh];
            const float peak = fmaxf(shared[2 * at], shared[2 * at + 1]);
            const float d = peak / 127.0f;
            float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
            // Below this a group counts as zeros: 1 / d would leave f32, and 0 * inf is NaN.
            if (peak > 1e-36f) {
                const float inverse = 1.0f / d;
                c0 = roundf(s.x * inverse);
                c1 = roundf(s.y * inverse);
                c2 = roundf(s.z * inverse);
                c3 = roundf(s.w * inverse);
            }
            scale[mt][rh] = d;
            // Whole numbers of at most 127: their f32 sum is exact in any order.
            float sum = (c0 + c1) + (c2 + c3);
            sum += __shfl_xor_sync(0xffffffffu, sum, 1);
            sum += __shfl_xor_sync(0xffffffffu, sum, 2);
            if (q == 0) {
                shared[2 * (ROWS + at) + wn] = sum;
            }
            if (row < rows) {
                const size_t chunk = (static_cast<size_t>(row) * n + i) >> 2;
                reinterpret_cast<uint32_t*>(base)[chunk] =
                    static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(c0))) |
                    (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(c1))) << 8) |
                    (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(c2))) << 16) |
                    (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(c3))) << 24);
                reinterpret_cast<float4*>(base + ares_act_x_offset(values))[chunk] = s;
            }
        }
    }
    __syncthreads();
    if (wn == 0 && q == 0) {
#pragma unroll
        for (int mt = 0; mt < 2; mt++) {
#pragma unroll
            for (int rh = 0; rh < 2; rh++) {
                const uint32_t at = wm * 32 + mt * 16 + rh * 8 + g, row = row0 + at;
                if (row < rows) {
                    const float sum = shared[2 * (ROWS + at)] + shared[2 * (ROWS + at) + 1];
                    const float d = scale[mt][rh];
                    reinterpret_cast<float2*>(base + ares_act_ds_offset(values))[(static_cast<size_t>(row) * n + i0) >> 5] =
                        make_float2(d, d * sum);
                }
            }
        }
    }
}

// The kernels of a type, `ares_q4_up_mix_<type>` and `ares_q4_up_mix_few_<type>` for few rows.
#define ARES_Q4_UP_MIX_ROWS(NAME, T, ROWS)                                                                          \
    extern "C" __global__ void __launch_bounds__(AresQ4UpTile<T, ROWS>::THREADS, AresQ4UpTile<T, ROWS>::BLOCKS) NAME( \
        const __half* lo16, const uint8_t* up, const __half* x16, int8_t* act, uint32_t rows, uint32_t hc,          \
        uint32_t n, uint32_t rank) {                                                                                \
        ares_q4_up_mix_t<T, ROWS>(lo16, up, x16, act, rows, hc, n, rank);                                           \
    }
#define ARES_Q4_UP_MIX(NAME, T)                       \
    ARES_Q4_UP_MIX_ROWS(ares_q4_up_mix_##NAME, T, 128) \
    ARES_Q4_UP_MIX_ROWS(ares_q4_up_mix_few_##NAME, T, 64)

#endif  // !ARES_HIP
