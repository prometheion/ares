// The gated delta rule of the recurrent block over the direct segments of a
// prompt in chunks of 16 rows on the tensor cores, beside the row-by-row walk
// of layer_delta.cuh, which decode, windows and commits keep.
//
// Ported from Basalt (https://github.com/jesdga95/basalt, MIT),
// src/kernels/cuda/gdn_prompt.cu at commit d2a53006, which adapts the chunked
// formulation of Infernix (https://github.com/Wallawalla47/Infernix,
// Apache-2.0, src/ops/linear_attention/gated_delta_net/chunked/) and the
// pipeline and warp-local state of ninfer (https://github.com/Neroued/ninfer,
// Apache-2.0, src/ops/linear_attention/gated_delta_net/recurrence/rtx5090/
// chunk_recurrence.cuh). What differs from Basalt: the convolution and the
// norm of q and k ran before (ares_conv_window), so the kernels read q and kv
// as the row walk does; q, k and the state go to the tensor cores as f16, not
// bf16; the products of the solve are rounded to TF32 to nearest; the state
// lies in Ares's layout ([value head][value][key], f32 or f16) and the outputs
// are f32; the step record names the segments; and the prepared chunks lie in
// place of q and the keys of kv, so the kernels need no memory of their own.
//
// The arithmetic (Infernix's). Of a chunk of rows 0..15 with the state S0
// before it (S as [key][value] here), g_t the log of row t's decay, G_i the
// sum of g_0 .. g_i, beta_t the row's beta, and
//   L_ij = beta_i exp(G_i - G_j) k_i.k_j        (j < i)
//   solve = (I + L)^-1 diag(beta),  mqk_ij = exp(G_i - G_j) q_i.k_j  (j <= i):
//   R     = V - diag(exp(G)) K S0                (the residual of the rows)
//   Delta = solve R
//   O     = diag(exp(G)) Q S0 + mqk Delta        (then / sqrt(d))
//   S1    = exp(G_15) S0 + K^T diag(exp(G_15 - G)) Delta
// which is the row walk's d_t, o_t and S_t, summed in another order.
//
// Two kernels:
// - ares_delta_chunk_prepare: a block per (chunk, key head, segment). Reads the
//   chunk's q and k (f32, 16 x 128 each) and the gates of the key head's value
//   heads, and writes the chunk's packet (q and k as f16, laid out for
//   ldmatrix) over the q it read, and per value head the control (solve, mqk,
//   exp(G), exp(G_15 - G)) over the k it read. The Gram products K K^T and
//   Q K^T take the f16 rows, as the recurrence's products do. Both regions are the block's
//   alone: nothing else reads them before the recurrence. At most
//   ARES_DELTA_CHUNK_GROUP value heads per key head fit there.
// - ares_delta_chunk_<state>_v<DV>: a block per (value head, stripe of DV value
//   columns, segment): DV / 8 consumer warps, warp w owning value columns
//   8w .. 8w + 7 of the stripe and all 128 key rows of the state in its mma
//   accumulators, and one producer warp that streams the chunks' packets
//   through a ring of stages by cp.async; the consumers read the control and
//   their values themselves. A consumer never waits on another: the state goes
//   from accumulator to mma operand by movmatrix transposes, so a chunk has no
//   block barrier.
//
// Only whole chunks run here: a segment of n rows takes n / 16 * 16 of them,
// and the row walk then takes the rest from the state this wrote. A segment
// runs here when it is direct and has at least `chunk_min` rows; the row walk
// gets the same `chunk_min` and does only the tails of those.
//
// With an f16 state the matrix is loaded once, carried in f32 over the
// segment's chunks and rounded to f16 once at the end (the row walk rounds it
// after every row). The products K S and Q S take the state rounded to f16:
// its values must lie within f16's range, as they must for the f16 state.
#pragma once

#include <cuda_fp16.h>

#include "common.cuh"
#include "layer_math.cuh"
#include "layer_step.cuh"
#if ARES_HIP
#include "hip/tiles.cuh"
#endif

#define ARES_DELTA_CHUNK_ROWS 16
#define ARES_DELTA_CHUNK_WIDTH 128
// The most value heads per key head whose controls fit in place of the keys.
#define ARES_DELTA_CHUNK_GROUP 3
// Stages of the recurrence's ring.
#define ARES_DELTA_CHUNK_STAGES 2
#define ARES_DELTA_CHUNK_PREPARE_THREADS 128

// The control of a chunk and value head: solve and mqk in TF32 A-fragment
// order (ares_dc_fragment_index), exp(G_i) and exp(G_15 - G_i).
struct __align__(16) AresDeltaControl {
    float solve[ARES_DELTA_CHUNK_ROWS * ARES_DELTA_CHUNK_ROWS];
    float mqk[ARES_DELTA_CHUNK_ROWS * ARES_DELTA_CHUNK_ROWS];
    float prefix[ARES_DELTA_CHUNK_ROWS];
    float suffix[ARES_DELTA_CHUNK_ROWS];
};
// q and k of a chunk and key head as f16, rows swizzled by ares_dc_vector_index.
struct __align__(16) AresDeltaPacket {
    __half q[ARES_DELTA_CHUNK_ROWS * ARES_DELTA_CHUNK_WIDTH];
    __half k[ARES_DELTA_CHUNK_ROWS * ARES_DELTA_CHUNK_WIDTH];
};
static_assert(sizeof(AresDeltaControl) == 2176, "the control's size");
static_assert(sizeof(AresDeltaPacket) == 8192, "the packet's size");
// The room of a chunk and key head in q (and in the keys of kv): 16 rows of 128 f32.
#define ARES_DELTA_CHUNK_ROOM (ARES_DELTA_CHUNK_ROWS * ARES_DELTA_CHUNK_WIDTH * 4)
static_assert(sizeof(AresDeltaPacket) <= ARES_DELTA_CHUNK_ROOM, "the packet fits in place of q");
static_assert(ARES_DELTA_CHUNK_GROUP * sizeof(AresDeltaControl) <= ARES_DELTA_CHUNK_ROOM,
              "the controls fit in place of k");

static __host__ __device__ constexpr int ares_dc_vector_index(int row, int col) {
    return row * ARES_DELTA_CHUNK_WIDTH + (col ^ (row * 8));
}
// A 16 x 16 matrix in TF32 mma A-fragment order: lane (row % 8, col % 8 / 2)
// holds, per 8 columns, (row, even col), (row + 8, even col), (row, odd col),
// (row + 8, odd col) as one 16-byte word (ninfer's control_fragment_index).
static __host__ __device__ constexpr int ares_dc_fragment_index(int row, int col) {
#if ARES_HIP
    return row * ARES_DELTA_CHUNK_ROWS + col;  // AMD's lanes read the matrices by rows
#endif
    return (col / 8 * 32 + (row % 8) * 4 + (col % 8) / 2) * 4 + (col % 2) * 2 + row / 8;
}

// Byte `b` of a room of 16 rows of 128 f32 that starts at `row0`, rows `stride`
// floats apart.
static __device__ __forceinline__ char* ares_dc_room(float* row0, size_t stride, uint32_t b) {
    return reinterpret_cast<char*>(row0 + static_cast<size_t>(b / 512) * stride) + b % 512;
}
static __device__ __forceinline__ const char* ares_dc_room(const float* row0, size_t stride, uint32_t b) {
    return reinterpret_cast<const char*>(row0 + static_cast<size_t>(b / 512) * stride) + b % 512;
}

static __device__ __forceinline__ bool ares_dc_takes(const AresSeg& seg, uint32_t chunk_min) {
    return (seg.flags & ARES_SEG_DIRECT) != 0 && seg.n_rows >= chunk_min &&
           seg.n_rows >= ARES_DELTA_CHUNK_ROWS;
}

#if ARES_TURING
// Turing has no TF32: its products of the solve run in f32 (ares_dc_mma_tf32), and the operands
// keep their f32 values.
static __device__ __forceinline__ float ares_dc_tf32(float x) { return x; }
#else
static __device__ __forceinline__ float ares_dc_tf32(float x) {
    uint32_t y;
    asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(y) : "f"(x));
    return __uint_as_float(y);
}
#endif

// ---------------------------------------------------------------- the preparation

static __device__ __forceinline__ unsigned ares_dc_smem(const void* p) {
    return static_cast<unsigned>(__cvta_generic_to_shared(p));
}
static __device__ __forceinline__ void ares_dc_ldsm_x2(unsigned (&r)[2], unsigned a) {
#if ARES_HIP
    ares_hip_ldmatrix_x2(r[0], r[1], a);
#else
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(r[0]), "=r"(r[1]) : "r"(a));
#endif
}
static __device__ __forceinline__ void ares_dc_ldsm_x4(unsigned (&r)[4], unsigned a) {
#if ARES_HIP
    ares_hip_ldmatrix_x4(r[0], r[1], r[2], r[3], a);
#else
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(a));
#endif
}
static __device__ __forceinline__ void ares_dc_mma_f16(float (&c)[4], const unsigned (&a)[4], unsigned b0,
                                                       unsigned b1) {
#if ARES_TURING
    ares_turing_mma_f16_f32(c[0], c[1], c[2], c[3], a[0], a[1], a[2], a[3], b0, b1);
#else
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
        "{%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#endif
}
static __device__ __forceinline__ void ares_dc_load_a(const __half* p, int k, int lane, unsigned (&a)[4]) {
    ares_dc_ldsm_x4(a, ares_dc_smem(p + ares_dc_vector_index((lane & 7) + ((lane >> 3) & 1) * 8, k + (lane >> 4) * 8)));
}

// grid (chunks of the longest segment, key heads, segments), 128 threads.
ARES_KERNEL __launch_bounds__(ARES_DELTA_CHUNK_PREPARE_THREADS) ares_delta_chunk_prepare_d128(
    const AresStep* step, float* q, float* kv, const float* alpha, const float* beta_in, const float* dt_bias,
    const float* ssm_a, uint32_t n_k_heads, uint32_t n_v_heads, uint32_t chunk_min) {
    constexpr int C = ARES_DELTA_CHUNK_ROWS, W = ARES_DELTA_CHUNK_WIDTH, MG = ARES_DELTA_CHUNK_GROUP;
    constexpr int NTH = ARES_DELTA_CHUNK_PREPARE_THREADS;
    __shared__ AresDeltaPacket packet;
    __shared__ AresDeltaControl control[MG];
    __shared__ float gram[2][C][C + 1];  // K K^T and Q K^T of the f16 rows
    __shared__ float cums[MG][C], betas[MG][C];
    __shared__ float lower[MG][C][C + 1];

    const AresSeg seg = ares_step_segs(step)[blockIdx.z];
    const uint32_t chunk = blockIdx.x;
    if (!ares_dc_takes(seg, chunk_min) || chunk >= seg.n_rows / C) {
        return;
    }
    const uint32_t kh = blockIdx.y;
    const int group = static_cast<int>(n_v_heads / n_k_heads);
    const uint32_t key_dim = n_k_heads * W;
    const size_t kv_stride = key_dim + static_cast<size_t>(n_v_heads) * W;
    const size_t row0 = static_cast<size_t>(seg.row0) + static_cast<size_t>(chunk) * C;
    float* q_room = q + row0 * key_dim + static_cast<size_t>(kh) * W;
    float* k_room = kv + row0 * kv_stride + static_cast<size_t>(kh) * W;
    const int tid = threadIdx.x, lane = tid & 31, warp = ARES_WARP_UNIFORM(tid >> 5);

    // q and k as f16, the form the recurrence's products and the Gram products take.
    for (int idx = tid; idx < 2 * C * (W / 4); idx += NTH) {
        const int which = idx / (C * (W / 4)), r = (idx / (W / 4)) % C, c = 4 * (idx % (W / 4));
        const float4 v = which == 0 ? *reinterpret_cast<const float4*>(q_room + static_cast<size_t>(r) * key_dim + c)
                                    : *reinterpret_cast<const float4*>(k_room + static_cast<size_t>(r) * kv_stride + c);
        __half* dst = which == 0 ? packet.q : packet.k;
        const __half2 lo = __floats2half2_rn(v.x, v.y), hi = __floats2half2_rn(v.z, v.w);
        uint2 raw;
        raw.x = *reinterpret_cast<const uint32_t*>(&lo);
        raw.y = *reinterpret_cast<const uint32_t*>(&hi);
        *reinterpret_cast<uint2*>(dst + ares_dc_vector_index(r, c)) = raw;
    }
    // The logs of the decays and the betas of the key head's value heads kh, kh + n_k_heads, ...
    if (tid < C * group) {
        const int j = tid / C, i = tid % C;
        const uint32_t h = kh + j * n_k_heads;
        const size_t at = (row0 + i) * n_v_heads + h;
        cums[j][i] = ares_softplus(alpha[at] + dt_bias[h]) * ssm_a[h];
        betas[j][i] = ares_sigmoid(beta_in[at]);
    }
    __syncthreads();
    // K K^T (warp 0) and Q K^T (warp 1) on the tensor cores; the sums of the logs (warps 2, 3).
#if ARES_HIP
    if (warp < 2) {
        // A lane is a row of k, K^T's column, and holds 8 of the products with it.
        const uint32_t aat = ares_hip_lds(warp == 0 ? packet.k : packet.q), kat = ares_hip_lds(packet.k);
        const int col = lane & 15, half = lane >> 4;
        AresTileC acc = ares_tile_zero();
#pragma unroll
        for (int tile = 0; tile < W / 16; tile += 4) {
            ares_tile_products<4>(
                [&](int) ARES_HIP_INLINE -> AresTileC& { return acc; },
                [&](int n, int row, int piece) ARES_HIP_INLINE -> uint32_t {
                    return aat + 2 * ares_dc_vector_index(row, 16 * (tile + n) + 8 * piece);
                },
                [&](int n) ARES_HIP_INLINE {
                    return ares_tile_column_at([&](int piece) ARES_HIP_INLINE -> uint32_t {
                        return kat + 2 * ares_dc_vector_index(col, 16 * (tile + n) + 8 * piece);
                    });
                });
        }
#pragma unroll
        for (int i = 0; i < 8; i++) {
            gram[warp][ares_tile_row(i, half)][col] = acc[i];
        }
    } else if (tid - 64 < group) {
#else
    if (warp < 2) {
        const __half* a = warp == 0 ? packet.k : packet.q;
        float acc[2][4] = {};
#pragma unroll
        for (int off = 0; off < W; off += 16) {
            unsigned af[4];
            ares_dc_load_a(a, off, lane, af);
#pragma unroll
            for (int n = 0; n < 2; n++) {
                unsigned b[2];
                ares_dc_ldsm_x2(b, ares_dc_smem(packet.k + ares_dc_vector_index(n * 8 + (lane & 7),
                                                                                 off + ((lane >> 3) & 1) * 8)));
                ares_dc_mma_f16(acc[n], af, b[0], b[1]);
            }
        }
#pragma unroll
        for (int n = 0; n < 2; n++) {
#pragma unroll
            for (int i = 0; i < 4; i++) {
                gram[warp][lane / 4 + (i / 2) * 8][n * 8 + (lane & 3) * 2 + (i & 1)] = acc[n][i];
            }
        }
    } else if (tid - 64 < group) {
#endif
        const int j = tid - 64;
        float sum = 0.0f;
        for (int i = 0; i < C; i++) {
            sum += cums[j][i];
            cums[j][i] = sum;
        }
    }
    __syncthreads();
    for (int e = tid; e < group * C * C; e += NTH) {
        const int j = e / (C * C), r = (e / C) % C, c = e % C;
        // no exponential above the diagonal: the sums of the logs can be large negatives
        const float decay = r >= c ? expf(cums[j][r] - cums[j][c]) : 0.0f;
        lower[j][r][c] = r > c ? betas[j][r] * decay * gram[0][r][c] : 0.0f;
        control[j].mqk[ares_dc_fragment_index(r, c)] = r >= c ? ares_dc_tf32(decay * gram[1][r][c]) : 0.0f;
    }
    if (tid < C * group) {
        const int j = tid / C, i = tid % C;
        control[j].prefix[i] = expf(cums[j][i]);
        control[j].suffix[i] = expf(cums[j][C - 1] - cums[j][i]);
    }
    __syncthreads();
    // (I + L)^-1 by forward substitution, warp j for value head j, a column per
    // lane held in registers; then times diag(beta).
    if (warp < group && lane < C) {
        const int c = lane;
        float col[C];
#pragma unroll
        for (int r = 0; r < C; r++) {
            float v = r == c ? 1.0f : 0.0f;
#pragma unroll
            for (int s = 0; s < r; s++) {
                v = fmaf(-lower[warp][r][s], col[s], v);
            }
            col[r] = v;
        }
        const float beta = betas[warp][c];
#pragma unroll
        for (int r = 0; r < C; r++) {
            control[warp].solve[ares_dc_fragment_index(r, c)] = ares_dc_tf32(col[r] * beta);
        }
    }
    __syncthreads();
    // Every read of the rooms is done (the first barrier): the packet goes over q,
    // the controls over k.
    for (int i = tid; i < static_cast<int>(sizeof(AresDeltaPacket) / 16); i += NTH) {
        *reinterpret_cast<uint4*>(ares_dc_room(q_room, key_dim, 16 * i)) = reinterpret_cast<const uint4*>(&packet)[i];
    }
    const int control_words = group * static_cast<int>(sizeof(AresDeltaControl) / 16);
    for (int i = tid; i < control_words; i += NTH) {
        *reinterpret_cast<uint4*>(ares_dc_room(k_room, kv_stride, 16 * i)) =
            reinterpret_cast<const uint4*>(control)[i];
    }
}

// ---------------------------------------------------------------- the recurrence

static __device__ __forceinline__ uint32_t ares_dc_pack(float lo, float hi) {
    const __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&h);
}
static __device__ __forceinline__ void ares_dc_ldsm_x4_t(unsigned (&r)[4], unsigned a) {
#if ARES_HIP
    ares_hip_ldmatrix_x4_trans(r[0], r[1], r[2], r[3], a);
#else
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(a));
#endif
}
#if ARES_TURING
// Turing has no TF32 products: the same product m16n8k8 in f32 on the cores, each lane taking
// its rows of a and columns of b from the lanes that hold them. The fragments are TF32's: a0
// (row g, column t), a1 (g + 8, t), a2 (g, t + 4), a3 (g + 8, t + 4); b0 (row t, column g), b1
// (t + 4, g); c0 c1 (g, 2t and 2t + 1), c2 c3 (g + 8, 2t and 2t + 1).
static __device__ __forceinline__ void ares_dc_mma_tf32(float (&c)[4], uint4 a, unsigned b0, unsigned b1) {
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
#pragma unroll
    for (int k = 0; k < 8; k++) {
        const int from = k & 3;
        const unsigned row = k < 4 ? a.x : a.z, row8 = k < 4 ? a.y : a.w, col = k < 4 ? b0 : b1;
        const float x0 = __uint_as_float(__shfl_sync(0xffffffffu, row, g * 4 + from));
        const float x1 = __uint_as_float(__shfl_sync(0xffffffffu, row8, g * 4 + from));
        const float y0 = __uint_as_float(__shfl_sync(0xffffffffu, col, 8 * t + from));
        const float y1 = __uint_as_float(__shfl_sync(0xffffffffu, col, 8 * t + 4 + from));
        c[0] = fmaf(x0, y0, c[0]);
        c[1] = fmaf(x0, y1, c[1]);
        c[2] = fmaf(x1, y0, c[2]);
        c[3] = fmaf(x1, y1, c[3]);
    }
}
static __device__ __forceinline__ void ares_dc_cp16(void* dst, const void* src) {
    ares_turing_copy16(dst, src, 16);
}
// Turing has no mbarrier: a barrier is a word of shared memory, the count of arrivals it
// expects in the high half and the arrivals so far in the low half. The phases it has
// completed are the arrivals over the count; a wait for the phase of a parity spins until the
// completed phases have the other parity, as mbarrier.test_wait.parity does. An arrival fences
// the thread's writes to shared memory first, and a wait fences after it, so that what the
// producer stored before its arrival is seen by the consumers after their wait.
static __device__ __forceinline__ void ares_dc_mbar_init(uint64_t* b, unsigned count) {
    *b = static_cast<uint64_t>(count) << 32;
}
static __device__ __forceinline__ void ares_dc_mbar_wait(uint64_t* b, unsigned parity) {
    const volatile unsigned* word = reinterpret_cast<const volatile unsigned*>(b);
    const unsigned count = word[1];
    while ((word[0] / count & 1u) == parity) {
    }
    __threadfence_block();
}
static __device__ __forceinline__ void ares_dc_mbar_arrive(uint64_t* b) {
    __threadfence_block();
    atomicAdd(reinterpret_cast<unsigned*>(b), 1u);
}
// The producer's copies are done when they return: its lanes arrive as the other threads do.
static __device__ __forceinline__ void ares_dc_mbar_arrive_cp_async(uint64_t* b) { ares_dc_mbar_arrive(b); }
#else
static __device__ __forceinline__ void ares_dc_mma_tf32(float (&c)[4], uint4 a, unsigned b0, unsigned b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
        "{%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}
static __device__ __forceinline__ void ares_dc_cp16(void* dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(ares_dc_smem(dst)), "l"(src));
}
static __device__ __forceinline__ void ares_dc_mbar_init(uint64_t* b, unsigned count) {
    asm volatile("mbarrier.init.shared.b64 [%0], %1;" ::"r"(ares_dc_smem(b)), "r"(count) : "memory");
}
// test_wait, not try_wait: the latter is sm_90's.
static __device__ __forceinline__ void ares_dc_mbar_wait(uint64_t* b, unsigned parity) {
    asm volatile(
        "{\n"
        ".reg .pred done;\n"
        "wait_%=:\n"
        "mbarrier.test_wait.parity.shared.b64 done, [%0], %1;\n"
        "@!done bra wait_%=;\n"
        "}" ::"r"(ares_dc_smem(b)),
        "r"(parity)
        : "memory");
}
static __device__ __forceinline__ void ares_dc_mbar_arrive(uint64_t* b) {
    uint64_t state;
    asm volatile("mbarrier.arrive.shared.b64 %0, [%1];" : "=l"(state) : "r"(ares_dc_smem(b)) : "memory");
    (void)state;
}
static __device__ __forceinline__ void ares_dc_mbar_arrive_cp_async(uint64_t* b) {
    asm volatile("cp.async.mbarrier.arrive.noinc.shared.b64 [%0];" ::"r"(ares_dc_smem(b)) : "memory");
}
#endif
static __device__ __forceinline__ unsigned ares_dc_movmatrix_t(unsigned pair) {
#if ARES_HIP
    return ares_hip_movmatrix_m8n8_trans_b16(pair);
#else
    unsigned v;
    asm("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(v) : "r"(pair));
    return v;
#endif
}
// The 8 x 8 transpose of an accumulator pair, f32 kept: the two 16-bit halves
// move separately. Lane (g, t) holding X[g][2t], X[g][2t+1] gets X[2t][g] (lo)
// and X[2t+1][g] (hi).
static __device__ __forceinline__ void ares_dc_transpose(float x, float y, float& lo, float& hi) {
    const unsigned a = __float_as_uint(x), b = __float_as_uint(y);
    const unsigned low = ares_dc_movmatrix_t(__byte_perm(a, b, 0x5410));
    const unsigned high = ares_dc_movmatrix_t(__byte_perm(a, b, 0x7632));
    lo = __uint_as_float(__byte_perm(low, high, 0x5410));
    hi = __uint_as_float(__byte_perm(low, high, 0x7632));
}
static __device__ __forceinline__ void ares_dc_load_at(const __half* p, int key, int lane, unsigned (&a)[4]) {
    ares_dc_ldsm_x4_t(a,
                      ares_dc_smem(p + ares_dc_vector_index((lane & 7) + (lane >> 4) * 8, key + ((lane >> 3) & 1) * 8)));
}
// acc += M[16 x 16] x X[16 x 8], X in accumulator layout (lane (g, t): rows g
// and g + 8, columns 2t and 2t + 1), M in TF32 A-fragment order, the lane's
// two words of it in a0 and a1. The B operand is X transposed with f32 kept,
// rounded to TF32.
static __device__ __forceinline__ void ares_dc_matrix_x(float (&acc)[4], uint4 a0, uint4 a1, const float (&x)[4]) {
    float lo0, hi0, lo1, hi1;
    ares_dc_transpose(x[0], x[1], lo0, hi0);
    ares_dc_transpose(x[2], x[3], lo1, hi1);
    ares_dc_mma_tf32(acc, a0, __float_as_uint(ares_dc_tf32(lo0)), __float_as_uint(ares_dc_tf32(hi0)));
    ares_dc_mma_tf32(acc, a1, __float_as_uint(ares_dc_tf32(lo1)), __float_as_uint(ares_dc_tf32(hi1)));
}

// The ring of the recurrence: the packets of the chunks in flight. The
// controls and the values are read by the consumers themselves (from L2).
struct AresDeltaRing {
    AresDeltaPacket packet[ARES_DELTA_CHUNK_STAGES];
    uint64_t full[ARES_DELTA_CHUNK_STAGES], empty[ARES_DELTA_CHUNK_STAGES];
};

static __device__ __forceinline__ float ares_dc_load(const float* p) { return *p; }
static __device__ __forceinline__ float ares_dc_load(const __half* p) { return __half2float(*p); }
static __device__ __forceinline__ void ares_dc_store(float* p, float v) { *p = v; }
static __device__ __forceinline__ void ares_dc_store(__half* p, float v) { *p = __float2half_rn(v); }

// grid (value heads x 128 / DV, segments), (DV / 8 + 1) warps, the ring in
// dynamic shared memory.
template <int DV, typename ST>
static __device__ __forceinline__ void ares_delta_chunk_body(const AresStep* step, const float* q, const float* kv,
                                                             ST* state, uint64_t slot_stride, float* out,
                                                             uint32_t n_k_heads, uint32_t n_v_heads,
                                                             uint32_t chunk_min) {
    constexpr int C = ARES_DELTA_CHUNK_ROWS, W = ARES_DELTA_CHUNK_WIDTH, NS = ARES_DELTA_CHUNK_STAGES;
    constexpr int NC = DV / 8;  // consumer warps
    constexpr int MT = W / 16;  // key tiles
    extern __shared__ __align__(16) unsigned char ares_dc_backing[];
    auto& sm = *reinterpret_cast<AresDeltaRing*>(ares_dc_backing);

    const AresSeg seg = ares_step_segs(step)[blockIdx.y];
    if (!ares_dc_takes(seg, chunk_min)) {
        return;
    }
    const int chunks = static_cast<int>(seg.n_rows / C);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const uint32_t h = blockIdx.x / (W / DV), vstart = (blockIdx.x % (W / DV)) * DV;
    const uint32_t kh = h % n_k_heads, j = h / n_k_heads;
    const uint32_t key_dim = n_k_heads * W, value_dim = n_v_heads * W;
    const size_t kv_stride = key_dim + static_cast<size_t>(value_dim);

    if (threadIdx.x == 0) {
#pragma unroll
        for (int i = 0; i < NS; i++) {
            ares_dc_mbar_init(&sm.full[i], 32);  // the producer's cp.async arrivals
            ares_dc_mbar_init(&sm.empty[i], NC);
        }
    }
    __syncthreads();

    if (warp == NC) {
        // The producer only copies the packets.
        for (int chunk = 0; chunk < chunks; chunk++) {
            const int slot = chunk % NS;
            if (chunk >= NS) {
                ares_dc_mbar_wait(&sm.empty[slot], ((chunk / NS) - 1) & 1);
            }
            const size_t row0 = static_cast<size_t>(seg.row0) + static_cast<size_t>(chunk) * C;
            const float* q_room = q + row0 * key_dim + static_cast<size_t>(kh) * W;
            char* packet = reinterpret_cast<char*>(&sm.packet[slot]);
#pragma unroll 4
            for (int i = lane; i < static_cast<int>(sizeof(AresDeltaPacket) / 16); i += 32) {
                ares_dc_cp16(packet + 16 * i, ares_dc_room(q_room, key_dim, 16 * i));
            }
            ares_dc_mbar_arrive_cp_async(&sm.full[slot]);
        }
        return;
    }

    // A consumer.
    const int g = lane / 4, t = lane & 3;
    const int col = warp * 8 + t * 2;
    const float scale = rsqrtf(static_cast<float>(W));
    const uint32_t control0 = j * static_cast<uint32_t>(sizeof(AresDeltaControl));
    ST* head_state = state + static_cast<size_t>(seg.slot) * slot_stride + static_cast<size_t>(h) * W * W;
    // S[key][value] tiles as mma accumulators; the state lies as [value][key].
    float s[MT][4];
#pragma unroll
    for (int m = 0; m < MT; m++) {
        const int key = m * 16 + g;
        const size_t v0 = static_cast<size_t>(vstart + col) * W, v1 = v0 + W;
        s[m][0] = ares_dc_load(head_state + v0 + key);
        s[m][1] = ares_dc_load(head_state + v1 + key);
        s[m][2] = ares_dc_load(head_state + v0 + key + 8);
        s[m][3] = ares_dc_load(head_state + v1 + key + 8);
    }
    for (int chunk = 0; chunk < chunks; chunk++) {
        const int slot = chunk % NS;
        const size_t row0 = static_cast<size_t>(seg.row0) + static_cast<size_t>(chunk) * C;
        // The chunk's control and values, from L2, while the products run.
        const float* k_room = kv + row0 * kv_stride + static_cast<size_t>(kh) * W;
        const auto word = [&](uint32_t b) {
            return *reinterpret_cast<const uint4*>(ares_dc_room(k_room, kv_stride, control0 + b));
        };
        const auto scalar = [&](uint32_t b) {
            return *reinterpret_cast<const float*>(ares_dc_room(k_room, kv_stride, control0 + b));
        };
        constexpr uint32_t SOLVE = 0, MQK = C * C * 4, PREFIX = 2 * C * C * 4, SUFFIX = PREFIX + C * 4;
        const uint4 solve0 = word(SOLVE + 16 * lane), solve1 = word(SOLVE + 16 * (32 + lane));
        const float pg = scalar(PREFIX + 4 * g), pg8 = scalar(PREFIX + 4 * (g + 8));
        const float* values = kv + row0 * kv_stride + key_dim + static_cast<size_t>(h) * W + vstart + col;
        const float2 v0 = *reinterpret_cast<const float2*>(values + g * kv_stride);
        const float2 v1 = *reinterpret_cast<const float2*>(values + (g + 8) * kv_stride);

        ares_dc_mbar_wait(&sm.full[slot], (chunk / NS) & 1);
        const AresDeltaPacket& pk = sm.packet[slot];
        float hist[4] = {}, pred[4] = {};
        // pred = K S and hist = Q S (f16 mma, the state rounded to f16 as their shared B operand)
#pragma unroll
        for (int m = 0; m < MT; m++) {
            unsigned ka[4], qa[4];
            ares_dc_load_a(pk.k, m * 16, lane, ka);
            ares_dc_load_a(pk.q, m * 16, lane, qa);
            const unsigned b0 = ares_dc_movmatrix_t(ares_dc_pack(s[m][0], s[m][1]));
            const unsigned b1 = ares_dc_movmatrix_t(ares_dc_pack(s[m][2], s[m][3]));
            ares_dc_mma_f16(pred, ka, b0, b1);
            ares_dc_mma_f16(hist, qa, b0, b1);
        }
        // R = V - diag(prefix) K S
        const float r[4] = {v0.x - pg * pred[0], v0.y - pg * pred[1], v1.x - pg8 * pred[2], v1.y - pg8 * pred[3]};
        // The rest of the control, read while the solve runs.
        const uint4 mqk0 = word(MQK + 16 * lane), mqk1 = word(MQK + 16 * (32 + lane));
        const float sg0 = scalar(SUFFIX + 4 * g), sg8 = scalar(SUFFIX + 4 * (g + 8));
        const float decay = scalar(PREFIX + 4 * (C - 1));
        // Delta = solve R
        float d[4] = {};
        ares_dc_matrix_x(d, solve0, solve1, r);
        // O = diag(prefix) Q S + mqk Delta
        hist[0] *= pg;
        hist[1] *= pg;
        hist[2] *= pg8;
        hist[3] *= pg8;
        ares_dc_matrix_x(hist, mqk0, mqk1, d);
        {
            float* o = out + (row0 + g) * value_dim + static_cast<size_t>(h) * W + vstart + col;
            *reinterpret_cast<float2*>(o) = make_float2(hist[0] * scale, hist[1] * scale);
            *reinterpret_cast<float2*>(o + 8 * static_cast<size_t>(value_dim)) =
                make_float2(hist[2] * scale, hist[3] * scale);
        }
        // S = decay S + K^T diag(suffix) Delta; the state stays f32, Delta goes to f16 for this product only.
        const unsigned db0 = ares_dc_movmatrix_t(ares_dc_pack(d[0] * sg0, d[1] * sg0));
        const unsigned db1 = ares_dc_movmatrix_t(ares_dc_pack(d[2] * sg8, d[3] * sg8));
#pragma unroll
        for (int m = 0; m < MT; m++) {
            s[m][0] *= decay;
            s[m][1] *= decay;
            s[m][2] *= decay;
            s[m][3] *= decay;
            unsigned af[4];
            ares_dc_load_at(pk.k, m * 16, lane, af);
            ares_dc_mma_f16(s[m], af, db0, db1);
        }
        __syncwarp();
        if (lane == 0) {
            ares_dc_mbar_arrive(&sm.empty[slot]);
        }
    }
#pragma unroll
    for (int m = 0; m < MT; m++) {
        const int key = m * 16 + g;
        const size_t v0 = static_cast<size_t>(vstart + col) * W, v1 = v0 + W;
        ares_dc_store(head_state + v0 + key, s[m][0]);
        ares_dc_store(head_state + v1 + key, s[m][1]);
        ares_dc_store(head_state + v0 + key + 8, s[m][2]);
        ares_dc_store(head_state + v1 + key + 8, s[m][3]);
    }
}

#if ARES_HIP
#include "hip/delta_chunk_tiles.cuh"
#define ARES_DELTA_CHUNK_BODY ares_delta_chunk_tiles
#else
#define ARES_DELTA_CHUNK_BODY ares_delta_chunk_body
#endif

// The registers of a block are held to what lets a multiprocessor keep this
// many of them (65536 registers on every class Ares runs) without spilling:
// each block walks the whole segment, so a block that finds no place runs it
// again after the others.
#if ARES_HIP
// (to clang the number is waves per SIMD: 5 would leave 192 registers)
#define ARES_DELTA_CHUNK_BLOCKS_SM(DV) 1
#else
#define ARES_DELTA_CHUNK_BLOCKS_SM(DV) ((DV) >= 64 ? 2 : (DV) >= 32 ? 4 : 5)
#endif

// One extern "C" kernel per (state type, stripe width).
#define ARES_DELTA_CHUNK_KERNELS(DV)                                                                            \
    ARES_KERNEL __launch_bounds__((DV / 8 + 1) * 32, ARES_DELTA_CHUNK_BLOCKS_SM(DV)) ares_delta_chunk_f32_d128_v##DV(                           \
        const AresStep* step, const float* q, const float* kv, float* state, uint64_t slot_stride, float* out,   \
        uint32_t n_k_heads, uint32_t n_v_heads, uint32_t chunk_min) {                                            \
        ARES_DELTA_CHUNK_BODY<DV, float>(step, q, kv, state, slot_stride, out, n_k_heads, n_v_heads, chunk_min); \
    }                                                                                                            \
    ARES_KERNEL __launch_bounds__((DV / 8 + 1) * 32, ARES_DELTA_CHUNK_BLOCKS_SM(DV)) ares_delta_chunk_f16_d128_v##DV(                           \
        const AresStep* step, const float* q, const float* kv, __half* state, uint64_t slot_stride, float* out,  \
        uint32_t n_k_heads, uint32_t n_v_heads, uint32_t chunk_min) {                                            \
        ARES_DELTA_CHUNK_BODY<DV, __half>(step, q, kv, state, slot_stride, out, n_k_heads, n_v_heads,            \
                                          chunk_min);                                                            \
    }
