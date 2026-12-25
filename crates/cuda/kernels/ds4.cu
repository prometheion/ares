// The DeepSeek-V4.1 kernels of the reference path: embedding streams,
// hyper-connections and their initial state, the rotaries and row finishing
// (norm, RoPE, reference roundings), the storage of q8/f16 rows and indexer keys,
// sparse attention, the compressor pool, the indexer queries, keys, scores,
// candidate blocks and selection, the clamped SwiGLU of the shared expert, and
// the Engram row dequantisation and gate.
//
// Written from the `deepseek41` CPU reference and the design of Project Maya
// (https://github.com/mw00/project-maya, src/ds4/ds4_kernels.cu, commit
// 58ad9406b09306780e809c23f8ec70463f398b73, MIT). The arithmetic of the
// roundings is the one of crates/model/src/deepseek41/reference/ops.rs, in
// double precision; the q8 row bytes are those of crates/quant/src/kv.rs
// (encode_row), through attn_codec.cuh.

#include "common.cuh"
#include "attn_kernel.cuh"
#include "attn_layout.cuh"
#include "attn_prompt.cuh"
#include "layer_act_f16_layout.cuh"
#include "layer_math.cuh"
#include "quantize_act.cuh"
#include "mmvq_q4_K.cuh"
#include "mmvq_kquants.cuh"
#include "mmvq_iquants.cuh"
#include "mmvq_more.cuh"
#include "mmvq_float.cuh"
#include "weight_value.cuh"

#include <cfloat>
#include <cmath>

static __device__ __forceinline__ float ares_ds4_bf16_round(float x) {
    uint32_t bits = __float_as_uint(x);
    const uint32_t lsb = (bits >> 16) & 1u;
    bits = (bits + 0x7fffu + lsb) & 0xffff0000u;
    return __uint_as_float(bits);
}

static __device__ __forceinline__ double ares_ds4_warp_sum_d(double v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, offset);
    }
    return v;
}

static __device__ __forceinline__ double ares_ds4_block_sum_d(double v, double* partial) {
    v = ares_ds4_warp_sum_d(v);
    const uint32_t lane = threadIdx.x & 31u;
    if (lane == 0u) partial[threadIdx.x >> 5] = v;
    __syncthreads();
    const uint32_t n_warps = blockDim.x >> 5;
    return ares_ds4_warp_sum_d(lane < n_warps ? partial[lane] : 0.0);
}

// y = W x for one activation row, summing each output in double from the f32 values
// of the weights and activations. Grid ceil(n_out / 8), block 256 (8 warps of one
// output row).
template <uint32_t TY>
static __device__ __forceinline__ void ares_ds4_mv_precise(const uint8_t* __restrict__ w,
                                                            const int8_t* __restrict__ aq,
                                                            float* __restrict__ y, uint32_t n_in,
                                                            uint32_t n_out, uint32_t n_batch) {
    using T = AresWeight<TY>;
    const float* __restrict__ x =
        reinterpret_cast<const float*>(aq + ares_act_x_offset(static_cast<size_t>(n_batch) * n_in));
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row = blockIdx.x * (blockDim.x >> 5) + warp;
    if (row >= n_out) return;
    const size_t row_bytes = static_cast<size_t>(n_in / T::VALUES) * T::BYTES;
    const uint8_t* wrow = w + static_cast<size_t>(row) * row_bytes;
    double acc = 0.0;
    for (uint32_t e = lane; e < n_in; e += 32u) {
        acc += static_cast<double>(T::value(wrow, e)) *
               static_cast<double>(x[static_cast<size_t>(e)]);
    }
    acc = ares_ds4_warp_sum_d(acc);
    if (lane == 0u && row < n_out) y[row] = static_cast<float>(acc);
}

#define ARES_DS4_MV_PRECISE(NAME, TY)                                                          \
    extern "C" __global__ void __launch_bounds__(256) ares_ds4_mv_precise_##NAME(             \
        const uint8_t* w, const int8_t* aq, float* y, uint32_t n_in, uint32_t n_out,          \
        uint32_t n_batch) {                                                                    \
        ares_ds4_mv_precise<TY>(w, aq, y, n_in, n_out, n_batch);                               \
    }
ARES_DS4_MV_PRECISE(q4_K, 12)
ARES_DS4_MV_PRECISE(q5_K, 13)
ARES_DS4_MV_PRECISE(q6_K, 14)
ARES_DS4_MV_PRECISE(q3_K, 11)
ARES_DS4_MV_PRECISE(q2_K, 10)
ARES_DS4_MV_PRECISE(iq4_xs, 23)
ARES_DS4_MV_PRECISE(iq4_nl, 20)
ARES_DS4_MV_PRECISE(iq3_s, 21)
ARES_DS4_MV_PRECISE(iq3_xxs, 18)
ARES_DS4_MV_PRECISE(iq2_s, 22)
ARES_DS4_MV_PRECISE(iq2_xs, 17)
ARES_DS4_MV_PRECISE(iq2_xxs, 16)
ARES_DS4_MV_PRECISE(iq1_s, 19)
ARES_DS4_MV_PRECISE(iq1_m, 29)
ARES_DS4_MV_PRECISE(q8_0, 8)
ARES_DS4_MV_PRECISE(q4_0, 2)
ARES_DS4_MV_PRECISE(q4_1, 3)
ARES_DS4_MV_PRECISE(q5_0, 6)
ARES_DS4_MV_PRECISE(q5_1, 7)
ARES_DS4_MV_PRECISE(tq1_0, 34)
ARES_DS4_MV_PRECISE(tq2_0, 35)
ARES_DS4_MV_PRECISE(mxfp4, 39)
ARES_DS4_MV_PRECISE(nvfp4, 40)
ARES_DS4_MV_PRECISE(q1_0, 41)
ARES_DS4_MV_PRECISE(q2_0, 42)
ARES_DS4_MV_PRECISE(f32, 0)
ARES_DS4_MV_PRECISE(f16, 1)
ARES_DS4_MV_PRECISE(bf16, 30)

// Q6_K block staging for the fast precise head kernel. A block is 210 bytes at a
// 2-byte-aligned address; the warp stages it in 224 bytes of shared memory per
// warp with the 16-byte-aligned chunks wholly inside the block and 2-byte loads
// for the bytes before the first and after the last full chunk. No load reads
// outside the block, so the last row of a matrix needs no special case.
static constexpr uint32_t ARES_DS4_Q6K_BLOCK_BYTES = 210;
static constexpr uint32_t ARES_DS4_Q6K_STAGE_BYTES = 224;
static constexpr uint32_t ARES_DS4_MV_PRECISE_WARPS = 8;

static __device__ __forceinline__ float ares_ds4_q6k_value(float d, int scale, int code) {
    return (d * static_cast<float>(scale)) * static_cast<float>(code);
}

// y = W x for one activation row of a Q6_K matrix, with each output row still
// one warp, each lane summing the same columns `e = lane, lane + 32, ...` in
// double in the same order, and the same warp reduction as
// `ares_ds4_mv_precise_q6_K`. Each Q6_K block is staged once into shared memory
// and each of its 16-byte chunks loaded once with a 16-byte load; the eight
// values of a lane in the block are decoded from the bytes it needs instead of
// running the per-value decoder (and reloading its ql, qh, scale and d bytes)
// eight times. The result is bit for bit that of `ares_ds4_mv_precise_q6_K`.
extern "C" __global__ void __launch_bounds__(256)
ares_ds4_mv_precise_q6_K_fast(const uint8_t* __restrict__ w, const int8_t* __restrict__ aq,
                              float* __restrict__ y, uint32_t n_in, uint32_t n_out) {
    __shared__ __align__(16)
        uint8_t staged[ARES_DS4_MV_PRECISE_WARPS * ARES_DS4_Q6K_STAGE_BYTES];
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row = blockIdx.x * ARES_DS4_MV_PRECISE_WARPS + warp;
    if (row >= n_out) return;
    const float* __restrict__ x = reinterpret_cast<const float*>(
        aq + ares_act_x_offset(static_cast<size_t>(n_in)));
    const uint32_t blocks = n_in >> 8;
    const size_t row_bytes = static_cast<size_t>(blocks) * ARES_DS4_Q6K_BLOCK_BYTES;
    const uint8_t* wrow = w + static_cast<size_t>(row) * row_bytes;
    uint8_t* const sh = staged + warp * ARES_DS4_Q6K_STAGE_BYTES;
    const uint32_t scale_base = lane >> 4;
    double acc = 0.0;
    for (uint32_t b = 0; b < blocks; ++b) {
        const uint8_t* const p = wrow + static_cast<size_t>(b) * ARES_DS4_Q6K_BLOCK_BYTES;
        const uintptr_t addr = reinterpret_cast<uintptr_t>(p);
        const uint32_t offset = static_cast<uint32_t>(addr & 15u);
        const uint8_t* const base =
            reinterpret_cast<const uint8_t*>(addr & ~static_cast<uintptr_t>(15u));
        const uint32_t first_full = offset == 0u ? 0u : 1u;
        const uint32_t end_full = (offset + ARES_DS4_Q6K_BLOCK_BYTES) >> 4;
        const uint32_t full = end_full - first_full;
        if (lane < full) {
            const uint32_t chunk = first_full + lane;
            const uint4 v = ares_ld_stream_v4(base + 16u * chunk);
            *reinterpret_cast<uint4*>(sh + 16u * chunk) = v;
        }
        const uint32_t head_words = offset == 0u ? 0u : (16u - offset) >> 1;
        const uint32_t tail =
            (offset + ARES_DS4_Q6K_BLOCK_BYTES) - (end_full << 4);
        const uint32_t tail_words = tail >> 1;
        if (lane < head_words + tail_words) {
            const bool head = lane < head_words;
            const uint32_t word = head ? lane : lane - head_words;
            const uint8_t* src = head
                                     ? (p + 2u * word)
                                     : (p + ARES_DS4_Q6K_BLOCK_BYTES - tail + 2u * word);
            uint8_t* dst = head ? (sh + offset + 2u * word)
                                : (sh + (end_full << 4) + 2u * word);
            *reinterpret_cast<uint16_t*>(dst) =
                static_cast<uint16_t>(ares_ld_stream_u16(src));
        }
        __syncwarp();
        const uint8_t* const sb = sh + offset;
        const float d = ares_f16_at(sb + 208);
        const float* xb = x + static_cast<size_t>(b) * 256u + lane;
        float xv[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            xv[j] = __ldg(xb + 32 * j);
        }
        const uint32_t ql0 = sb[lane];
        const uint32_t ql0b = sb[lane + 32];
        const uint32_t ql1 = sb[lane + 64];
        const uint32_t ql1b = sb[lane + 96];
        const uint32_t qh0 = sb[lane + 128];
        const uint32_t qh1 = sb[lane + 160];
        const int code[8] = {
            static_cast<int>((ql0 & 0xFu) | ((qh0 & 3u) << 4)) - 32,
            static_cast<int>((ql0b & 0xFu) | (((qh0 >> 2) & 3u) << 4)) - 32,
            static_cast<int>((ql0 >> 4) | (((qh0 >> 4) & 3u) << 4)) - 32,
            static_cast<int>((ql0b >> 4) | (((qh0 >> 6) & 3u) << 4)) - 32,
            static_cast<int>((ql1 & 0xFu) | ((qh1 & 3u) << 4)) - 32,
            static_cast<int>((ql1b & 0xFu) | (((qh1 >> 2) & 3u) << 4)) - 32,
            static_cast<int>((ql1 >> 4) | (((qh1 >> 4) & 3u) << 4)) - 32,
            static_cast<int>((ql1b >> 4) | (((qh1 >> 6) & 3u) << 4)) - 32,
        };
        const int scale[8] = {
            static_cast<int8_t>(sb[192 + scale_base]),
            static_cast<int8_t>(sb[194 + scale_base]),
            static_cast<int8_t>(sb[196 + scale_base]),
            static_cast<int8_t>(sb[198 + scale_base]),
            static_cast<int8_t>(sb[200 + scale_base]),
            static_cast<int8_t>(sb[202 + scale_base]),
            static_cast<int8_t>(sb[204 + scale_base]),
            static_cast<int8_t>(sb[206 + scale_base]),
        };
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float wv = ares_ds4_q6k_value(d, scale[j], code[j]);
            acc += static_cast<double>(wv) * static_cast<double>(xv[j]);
        }
        __syncwarp();
    }
    const double total = ares_ds4_warp_sum_d(acc);
    if (lane == 0u) y[row] = static_cast<float>(total);
}

// y[b][row] = W[row] . x[b] for `n_batch` activation rows (1 < n_batch <= 1024)
// with each output row's weights decoded once into shared memory and reused for
// every row. Grid n_out, block 256 (8 warps), dynamic shared memory
// `n_in * sizeof(float)` bytes (the decoded row in f32).
//
// The arithmetic and the order of the sums are those of one-row launches:
// after decoding, each warp takes groups of up to ARES_DS4_MV_BATCH_ROWS batch
// rows, a lane accumulates `e = lane, lane + 32, ...` in double, and the
// reduction is ares_ds4_warp_sum_d. Thus y[b * n_out + row] is the same f32
// bits as `matvec_precise` with n_batch = 1 on row b. The f32 weight value in
// shared memory is the value T::value returns (the same decoder), so the product
// and its rounding do not change. No f64 array is materialised: each lane keeps
// one f64 accumulator per row of its group (4 doubles, 8 registers).
static constexpr uint32_t ARES_DS4_MV_BATCH_ROWS = 4;

template <uint32_t TY>
static __device__ __forceinline__ void ares_ds4_mv_precise_batch(
    const uint8_t* __restrict__ w, const int8_t* __restrict__ aq, float* __restrict__ y,
    uint32_t n_in, uint32_t n_out, uint32_t n_batch) {
    using T = AresWeight<TY>;
    extern __shared__ __align__(16) uint8_t ares_ds4_mv_smem[];
    float* __restrict__ shared_w = reinterpret_cast<float*>(ares_ds4_mv_smem);
    const uint32_t row = blockIdx.x;
    if (row >= n_out) return;
    const float* __restrict__ x =
        reinterpret_cast<const float*>(aq + ares_act_x_offset(static_cast<size_t>(n_batch) * n_in));
    const size_t row_bytes = static_cast<size_t>(n_in / T::VALUES) * T::BYTES;
    const uint8_t* wrow = w + static_cast<size_t>(row) * row_bytes;
    for (uint32_t e = threadIdx.x; e < n_in; e += blockDim.x) {
        shared_w[e] = T::value(wrow, e);
    }
    __syncthreads();
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n_warps = blockDim.x >> 5;
    for (uint32_t b0 = warp * ARES_DS4_MV_BATCH_ROWS; b0 < n_batch;
         b0 += n_warps * ARES_DS4_MV_BATCH_ROWS) {
        const uint32_t remaining = n_batch - b0;
        const uint32_t count = remaining < ARES_DS4_MV_BATCH_ROWS ? remaining : ARES_DS4_MV_BATCH_ROWS;
        const float* xrow[ARES_DS4_MV_BATCH_ROWS];
#pragma unroll
        for (uint32_t j = 0; j < ARES_DS4_MV_BATCH_ROWS; ++j) {
            const uint32_t b = b0 + j < n_batch - 1 ? b0 + j : n_batch - 1;
            xrow[j] = x + static_cast<size_t>(b) * n_in;
        }
        double acc[ARES_DS4_MV_BATCH_ROWS];
#pragma unroll
        for (uint32_t j = 0; j < ARES_DS4_MV_BATCH_ROWS; ++j) {
            acc[j] = 0.0;
        }
        for (uint32_t e = lane; e < n_in; e += 32u) {
            const double wv = static_cast<double>(shared_w[e]);
#pragma unroll
            for (uint32_t j = 0; j < ARES_DS4_MV_BATCH_ROWS; ++j) {
                acc[j] += wv * static_cast<double>(xrow[j][e]);
            }
        }
#pragma unroll
        for (uint32_t j = 0; j < ARES_DS4_MV_BATCH_ROWS; ++j) {
            const double total = ares_ds4_warp_sum_d(acc[j]);
            if (j < count && lane == 0u) {
                y[static_cast<size_t>(b0 + j) * n_out + row] = static_cast<float>(total);
            }
        }
    }
}

#define ARES_DS4_MV_PRECISE_BATCH(NAME, TY)                                                   \
    extern "C" __global__ void __launch_bounds__(256) ares_ds4_mv_precise_batch_##NAME(       \
        const uint8_t* w, const int8_t* aq, float* y, uint32_t n_in, uint32_t n_out,          \
        uint32_t n_batch) {                                                                    \
        ares_ds4_mv_precise_batch<TY>(w, aq, y, n_in, n_out, n_batch);                          \
    }
ARES_DS4_MV_PRECISE_BATCH(q4_K, 12)
ARES_DS4_MV_PRECISE_BATCH(q5_K, 13)
ARES_DS4_MV_PRECISE_BATCH(q6_K, 14)
ARES_DS4_MV_PRECISE_BATCH(q3_K, 11)
ARES_DS4_MV_PRECISE_BATCH(q2_K, 10)
ARES_DS4_MV_PRECISE_BATCH(iq4_xs, 23)
ARES_DS4_MV_PRECISE_BATCH(iq4_nl, 20)
ARES_DS4_MV_PRECISE_BATCH(iq3_s, 21)
ARES_DS4_MV_PRECISE_BATCH(iq3_xxs, 18)
ARES_DS4_MV_PRECISE_BATCH(iq2_s, 22)
ARES_DS4_MV_PRECISE_BATCH(iq2_xs, 17)
ARES_DS4_MV_PRECISE_BATCH(iq2_xxs, 16)
ARES_DS4_MV_PRECISE_BATCH(iq1_s, 19)
ARES_DS4_MV_PRECISE_BATCH(iq1_m, 29)
ARES_DS4_MV_PRECISE_BATCH(q8_0, 8)
ARES_DS4_MV_PRECISE_BATCH(q4_0, 2)
ARES_DS4_MV_PRECISE_BATCH(q4_1, 3)
ARES_DS4_MV_PRECISE_BATCH(q5_0, 6)
ARES_DS4_MV_PRECISE_BATCH(q5_1, 7)
ARES_DS4_MV_PRECISE_BATCH(tq1_0, 34)
ARES_DS4_MV_PRECISE_BATCH(tq2_0, 35)
ARES_DS4_MV_PRECISE_BATCH(mxfp4, 39)
ARES_DS4_MV_PRECISE_BATCH(nvfp4, 40)
ARES_DS4_MV_PRECISE_BATCH(q1_0, 41)
ARES_DS4_MV_PRECISE_BATCH(q2_0, 42)
ARES_DS4_MV_PRECISE_BATCH(f32, 0)
ARES_DS4_MV_PRECISE_BATCH(f16, 1)
ARES_DS4_MV_PRECISE_BATCH(bf16, 30)

static __device__ __forceinline__ float ares_ds4_silu_exact(float x) {
    return static_cast<float>(static_cast<double>(x) / (1.0 + exp(-static_cast<double>(x))));
}

static __device__ __forceinline__ float ares_ds4_swiglu_exact(float g, float u, float lim) {
    if (lim > 0.0f) {
        if (g > lim) g = lim;
        if (u > lim) u = lim;
        else if (u < -lim) u = -lim;
    }
    return ares_ds4_silu_exact(g) * u;
}

// h[(row * hc + s) * dim + e] = bf16(row[row * dim + e]) for s < hc.
// Grid rows, 256 threads.
ARES_KERNEL ares_ds4_embed_streams(const float* row, float* h, uint32_t rows, uint32_t dim,
                                   uint32_t hc) {
    const uint32_t r = blockIdx.x;
    if (r >= rows) return;
    for (uint32_t e = threadIdx.x; e < dim; e += blockDim.x) {
        const float v = ares_ds4_bf16_round(row[uint64_t(r) * dim + e]);
        for (uint32_t s = 0; s < hc; ++s) {
            h[(uint64_t(r) * hc + s) * dim + e] = v;
        }
    }
}

// pre[row * 8 + s] = (s == 0 ? 1 : 0) for s < 8.
// Grid rows, 32 threads.
ARES_KERNEL ares_ds4_init_pre(float* pre, uint32_t rows, uint32_t hc) {
    const uint32_t r = blockIdx.x;
    if (r >= rows) return;
    for (uint32_t s = threadIdx.x; s < 8; s += blockDim.x) {
        pre[uint64_t(r) * 8 + s] = s < hc && s == 0 ? 1.0f : 0.0f;
    }
}

// mixes[row * 32 + m] = (h · fn[m]) / rms(h). Grid (n_mix, rows), 256 threads.
// Computed in f32 (error ~1e-6 vs f64, well below the 1e-4 test tolerance) to avoid
// Turing's 1/32 FP64 rate.
ARES_KERNEL ares_ds4_hc_mix(const float* h, const float* fn, uint32_t hcdim, uint32_t n_mix,
                            uint32_t rows, float eps, float* mixes) {
    __shared__ float partial[32];
    const uint32_t m = blockIdx.x;
    const uint32_t r = blockIdx.y;
    if (m >= n_mix || r >= rows) return;
    const float* row = h + uint64_t(r) * hcdim;
    const float* f = fn + uint64_t(m) * hcdim;
    float dot = 0.0f;
    float ss = 0.0f;
    const uint32_t words = hcdim / 4;
    const float4* rv = reinterpret_cast<const float4*>(row);
    const float4* fv = reinterpret_cast<const float4*>(f);
    for (uint32_t i = threadIdx.x; i < words; i += blockDim.x) {
        const float4 a = rv[i];
        const float4 b = fv[i];
        dot = fmaf(a.x, b.x, dot);
        dot = fmaf(a.y, b.y, dot);
        dot = fmaf(a.z, b.z, dot);
        dot = fmaf(a.w, b.w, dot);
        ss = fmaf(a.x, a.x, ss);
        ss = fmaf(a.y, a.y, ss);
        ss = fmaf(a.z, a.z, ss);
        ss = fmaf(a.w, a.w, ss);
    }
    for (uint32_t i = words * 4 + threadIdx.x; i < hcdim; i += blockDim.x) {
        const float a = row[i];
        const float b = f[i];
        dot = fmaf(a, b, dot);
        ss = fmaf(a, a, ss);
    }
    dot = ares_block_sum(dot, partial);
    __syncthreads();
    ss = ares_block_sum(ss, partial);
    if (threadIdx.x == 0u) {
        const float inv = rsqrtf(ss / static_cast<float>(hcdim) + eps);
        mixes[uint64_t(r) * 32 + m] = dot * inv;
    }
}

// Splits the mixes of each row into pre, post and comb, with the sinkhorn
// normalisation in f32. Grid rows, 32 threads. For `hc == 4`, 16 lanes run
// the 4x4 Sinkhorn matrix in parallel via warp shuffles and reciprocals
// instead of 640 serial IEEE double divisions on thread 0.
ARES_KERNEL ares_ds4_hc_split(const float* mixes, const float* scale, const float* base,
                              uint32_t hc, uint32_t iters, float eps, uint32_t rows, float* pre,
                              float* post, float* comb_out) {
    const uint32_t r = blockIdx.x;
    if (r >= rows || hc == 0 || hc > 8) return;
    const float* mix = mixes + uint64_t(r) * 32;
    if (hc == 4u) {
        const uint32_t lane = threadIdx.x;
        if (lane < 4u) {
            float raw = mix[lane] * scale[0] + base[lane];
            pre[uint64_t(r) * 8 + lane] = 1.0f / (1.0f + expf(-raw)) + eps;
            raw = mix[4u + lane] * scale[1] + base[4u + lane];
            post[uint64_t(r) * 8 + lane] = 2.0f / (1.0f + expf(-raw));
            pre[uint64_t(r) * 8 + 4u + lane] = 0.0f;
            post[uint64_t(r) * 8 + 4u + lane] = 0.0f;
        }
        if (lane < 16u) {
            const uint32_t at = 8u + lane;
            float v = mix[at] * scale[2] + base[at];
            float m = v;
            m = fmaxf(m, __shfl_xor_sync(0x0000ffffu, m, 1));
            m = fmaxf(m, __shfl_xor_sync(0x0000ffffu, m, 2));
            v = expf(v - m);
            float sum = v;
            sum += __shfl_xor_sync(0x0000ffffu, sum, 1);
            sum += __shfl_xor_sync(0x0000ffffu, sum, 2);
            v = v * (1.0f / sum) + eps;
            float col = v;
            col += __shfl_xor_sync(0x0000ffffu, col, 4);
            col += __shfl_xor_sync(0x0000ffffu, col, 8);
            v *= 1.0f / (col + eps);
            for (uint32_t it = 1; it < iters; ++it) {
                float row = v;
                row += __shfl_xor_sync(0x0000ffffu, row, 1);
                row += __shfl_xor_sync(0x0000ffffu, row, 2);
                v *= 1.0f / (row + eps);
                col = v;
                col += __shfl_xor_sync(0x0000ffffu, col, 4);
                col += __shfl_xor_sync(0x0000ffffu, col, 8);
                v *= 1.0f / (col + eps);
            }
            comb_out[uint64_t(r) * 64 + lane] = v;
        }
        for (uint32_t s = 16u + lane; s < 64u; s += 32u) {
            comb_out[uint64_t(r) * 64 + s] = 0.0f;
        }
        return;
    }
    if (threadIdx.x != 0) return;
    for (uint32_t s = 0; s < 8; ++s) {
        pre[uint64_t(r) * 8 + s] = 0.0f;
        post[uint64_t(r) * 8 + s] = 0.0f;
    }
    for (uint32_t s = 0; s < 64; ++s) {
        comb_out[uint64_t(r) * 64 + s] = 0.0f;
    }
    for (uint32_t i = 0; i < hc; ++i) {
        float raw = mix[i] * scale[0] + base[i];
        pre[uint64_t(r) * 8 + i] = 1.0f / (1.0f + expf(-raw)) + eps;
        raw = mix[hc + i] * scale[1] + base[hc + i];
        post[uint64_t(r) * 8 + i] = 2.0f / (1.0f + expf(-raw));
    }
    float c[64];
    for (uint32_t j = 0; j < hc; ++j) {
        float m = -FLT_MAX;
        for (uint32_t k = 0; k < hc; ++k) {
            const uint32_t at = 2 * hc + j * hc + k;
            const float raw = mix[at] * scale[2] + base[at];
            c[j * hc + k] = raw;
            m = fmaxf(m, raw);
        }
        float sum = 0.0f;
        for (uint32_t k = 0; k < hc; ++k) {
            const float ex = expf(c[j * hc + k] - m);
            c[j * hc + k] = ex;
            sum += ex;
        }
        const float inv = 1.0f / sum;
        for (uint32_t k = 0; k < hc; ++k) {
            c[j * hc + k] = c[j * hc + k] * inv + eps;
        }
    }
    for (uint32_t k = 0; k < hc; ++k) {
        float col = 0.0f;
        for (uint32_t j = 0; j < hc; ++j) col += c[j * hc + k];
        const float inv = 1.0f / (col + eps);
        for (uint32_t j = 0; j < hc; ++j) c[j * hc + k] *= inv;
    }
    for (uint32_t it = 1; it < iters; ++it) {
        for (uint32_t j = 0; j < hc; ++j) {
            float row = 0.0f;
            for (uint32_t k = 0; k < hc; ++k) row += c[j * hc + k];
            const float inv = 1.0f / (row + eps);
            for (uint32_t k = 0; k < hc; ++k) c[j * hc + k] *= inv;
        }
        for (uint32_t k = 0; k < hc; ++k) {
            float col = 0.0f;
            for (uint32_t j = 0; j < hc; ++j) col += c[j * hc + k];
            const float inv = 1.0f / (col + eps);
            for (uint32_t j = 0; j < hc; ++j) c[j * hc + k] *= inv;
        }
    }
    for (uint32_t j = 0; j < hc; ++j) {
        for (uint32_t k = 0; k < hc; ++k) {
            comb_out[uint64_t(r) * 64 + j * hc + k] = c[j * hc + k];
        }
    }
}

// x[row * dim + e] = rmsnorm(sum_s mix[row * 8 + s] * h[(row * hc + s) * dim + e], weight)[e],
// where weight may be absent. Grid rows, 1024 threads.
ARES_KERNEL ares_ds4_hc_pre_norm(const float* h, const float* mix, const float* weight,
                                 uint32_t dim, uint32_t hc, uint32_t rows, float eps, float* x) {
    __shared__ float partial[32];
    const uint32_t r = blockIdx.x;
    if (r >= rows) return;
    float* out = x + uint64_t(r) * dim;
    const float* row = h + uint64_t(r) * hc * dim;
    const float* p = mix + uint64_t(r) * 8;
    float local[8];
    float ss = 0.0f;
    uint32_t count = 0;
    for (uint32_t e = threadIdx.x; e < dim; e += blockDim.x) {
        float v = 0.0f;
        for (uint32_t s = 0; s < hc; ++s) {
            v = fmaf(p[s], row[uint64_t(s) * dim + e], v);
        }
        if (count < 8) local[count] = v;
        ss = fmaf(v, v, ss);
        ++count;
    }
    ss = ares_block_sum(ss, partial);
    const float inv = rsqrtf(ss / static_cast<float>(dim) + eps);
    uint32_t i = 0;
    for (uint32_t e = threadIdx.x; e < dim; e += blockDim.x, ++i) {
        const float v = i < 8 ? local[i] : 0.0f;
        const float w = weight != nullptr ? weight[e] : 1.0f;
        out[e] = v * inv * w;
    }
}

// out[(row * hc + k) * dim + e] = post[k] * y[row * dim + e]
//   + sum_j comb[j * hc + k] * res[(row * hc + j) * dim + e].
// Grid (ceil(dim / 256), rows), 256 threads. out may equal res.
ARES_KERNEL ares_ds4_hc_post(const float* y, const float* res, const float* post,
                             const float* comb, uint32_t dim, uint32_t hc, uint32_t rows,
                             float* out) {
    const uint32_t e = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t r = blockIdx.y;
    if (e >= dim || r >= rows) return;
    const float yv = y[uint64_t(r) * dim + e];
    float rv[8];
    for (uint32_t j = 0; j < hc; ++j) {
        rv[j] = res[(uint64_t(r) * hc + j) * dim + e];
    }
    const float* p = post + uint64_t(r) * 8;
    const float* c = comb + uint64_t(r) * 64;
    for (uint32_t k = 0; k < hc; ++k) {
        float sum = p[k] * yv;
        for (uint32_t j = 0; j < hc; ++j) {
            sum = fmaf(c[j * hc + k], rv[j], sum);
        }
        out[(uint64_t(r) * hc + k) * dim + e] = sum;
    }
}

// --- Reference roundings (ops.rs:8-106), in double -------------------------

// 2^e as a normal double; e is in [-1022, 1023].
static __device__ __forceinline__ double ares_ds4_pow2(int e) {
    return __longlong_as_double(static_cast<long long>(e + 1023) << 52);
}

// 2^ceil(log2(x)) for a positive normal double, from the exponent and
// mantissa bits alone, so no libm rounding can move an exact power of two.
static __device__ __forceinline__ double ares_ds4_pow2_ceil(double x) {
    const unsigned long long bits = static_cast<unsigned long long>(__double_as_longlong(x));
    const int exponent = static_cast<int>((bits >> 52) & 0x7ffull) - 1023;
    const bool exact_power = (bits & 0x000fffffffffffffull) == 0ull;
    return ares_ds4_pow2(exact_power ? exponent : exponent + 1);
}

// e4m3_round of the reference: the finite E4M3FN grid, saturating at 448,
// ties to even, with subnormals of step 2^-9. Input and output are f32.
static __device__ __forceinline__ float ares_ds4_e4m3_round(float value) {
    double x = static_cast<double>(value);
    if (x < -448.0) x = -448.0;
    if (x > 448.0) x = 448.0;
    if (x == 0.0) return static_cast<float>(x);
    const double sign = __double_as_longlong(x) < 0 ? -1.0 : 1.0;
    const double a = fabs(x);
    if (a < 0.015625) {
        // Below the smallest normal 2^-6; subnormal step 2^-9.
        double q = rint(a * 512.0);
        if (q < 0.0) q = 0.0;
        if (q > 8.0) q = 8.0;
        return static_cast<float>(sign * q * ares_ds4_pow2(-9));
    }
    // The exponent field of a normal double is floor(log2(a)); a >= 2^-6.
    const unsigned long long bits = static_cast<unsigned long long>(__double_as_longlong(a));
    int exponent = static_cast<int>((bits >> 52) & 0x7ffull) - 1023;
    const double scaled = a * ares_ds4_pow2(3 - exponent);
    int m = static_cast<int>(rint(scaled));
    if (m == 16) {
        exponent += 1;
        m = 8;
    }
    if (exponent > 8) return static_cast<float>(sign * 448.0);
    if (exponent == 8 && m > 14) m = 14;
    const double rounded = (static_cast<double>(m) / 8.0) * ares_ds4_pow2(exponent);
    return static_cast<float>(sign * rounded);
}

// e2m1_round of the reference: the grid {0, 0.5, 1, 1.5, 2, 3, 4, 6} with the
// sign of x, ties to the even mantissa. Written as thresholds of the same grid.
static __device__ __forceinline__ double ares_ds4_e2m1_round(double x) {
    const double sign = __double_as_longlong(x) < 0 ? -1.0 : 1.0;
    const double a = fabs(x);
    if (a >= 6.0) return sign * 6.0;
    double level;
    if (a <= 0.25) {
        level = 0.0;
    } else if (a < 0.75) {
        level = 0.5;
    } else if (a <= 1.25) {
        level = 1.0;
    } else if (a < 1.75) {
        level = 1.5;
    } else if (a <= 2.5) {
        level = 2.0;
    } else if (a < 3.5) {
        level = 3.0;
    } else if (a <= 5.0) {
        level = 4.0;
    } else {
        level = 6.0;
    }
    return sign * level;
}

// One value of fp8_round(..., 32) with the group's power-of-two scale.
static __device__ __forceinline__ float ares_ds4_fp8_value(float value, double scale) {
    double scaled = static_cast<double>(value) / scale;
    if (scaled < -448.0) scaled = -448.0;
    if (scaled > 448.0) scaled = 448.0;
    const float rounded = ares_ds4_e4m3_round(static_cast<float>(scaled));
    return static_cast<float>(static_cast<double>(rounded) * scale);
}

// One value of fp4_round with the group's E4M3 or power-of-two scale.
static __device__ __forceinline__ float ares_ds4_fp4_value(float value, double scale) {
    double q = static_cast<double>(value) / scale;
    if (q < -6.0) q = -6.0;
    if (q > 6.0) q = 6.0;
    return static_cast<float>(ares_ds4_e2m1_round(q) * scale);
}

// Bit-identical f32 counterparts of the power-of-two scale and E4M3FN helpers
// above (`e4m3` has 3 mantissa bits, `float` has 24, and scaling by a power of
// two is exact in normal `float` range).
static __device__ __forceinline__ float ares_ds4_pow2_f32(int e) {
    return __uint_as_float(static_cast<uint32_t>(e + 127) << 23);
}

static __device__ __forceinline__ float ares_ds4_pow2_ceil_f32(float x) {
    const uint32_t bits = __float_as_uint(x);
    const int exponent = static_cast<int>((bits >> 23) & 0xffu) - 127;
    const bool exact_power = (bits & 0x007fffffu) == 0u;
    return ares_ds4_pow2_f32(exact_power ? exponent : exponent + 1);
}

static __device__ __forceinline__ float ares_ds4_e4m3_round_f32(float value) {
    if (value < -448.0f) value = -448.0f;
    if (value > 448.0f) value = 448.0f;
    if (value == 0.0f) return value;
    const float sign = (__float_as_uint(value) & 0x80000000u) ? -1.0f : 1.0f;
    const float a = fabsf(value);
    if (a < 0.015625f) {
        float q = rintf(a * 512.0f);
        if (q < 0.0f) q = 0.0f;
        if (q > 8.0f) q = 8.0f;
        return sign * q * ares_ds4_pow2_f32(-9);
    }
    int exponent = static_cast<int>((__float_as_uint(a) >> 23) & 0xffu) - 127;
    const float scaled = a * ares_ds4_pow2_f32(3 - exponent);
    int m = static_cast<int>(rintf(scaled));
    if (m == 16) {
        exponent += 1;
        m = 8;
    }
    if (exponent > 8) return sign * 448.0f;
    if (exponent == 8 && m > 14) m = 14;
    return sign * (static_cast<float>(m) * 0.125f) * ares_ds4_pow2_f32(exponent);
}

static __device__ __forceinline__ float ares_ds4_fp8_value_f32(float value, float scale) {
    const float inv_scale = 1.0f / scale;
    float scaled = value * inv_scale;
    if (scaled < -448.0f) scaled = -448.0f;
    if (scaled > 448.0f) scaled = 448.0f;
    return ares_ds4_e4m3_round_f32(scaled) * scale;
}

static __device__ __forceinline__ float ares_ds4_e2m1_round_f32(float x) {
    const float sign = (__float_as_uint(x) & 0x80000000u) ? -1.0f : 1.0f;
    const float a = fabsf(x);
    if (a >= 6.0f) return sign * 6.0f;
    float level;
    if (a <= 0.25f) {
        level = 0.0f;
    } else if (a < 0.75f) {
        level = 0.5f;
    } else if (a <= 1.25f) {
        level = 1.0f;
    } else if (a < 1.75f) {
        level = 1.5f;
    } else if (a <= 2.5f) {
        level = 2.0f;
    } else if (a < 3.5f) {
        level = 3.0f;
    } else if (a <= 5.0f) {
        level = 4.0f;
    } else {
        level = 6.0f;
    }
    return sign * level;
}

static __device__ __forceinline__ float ares_ds4_fp4_value_f32(float value, float scale) {
    float q = value / scale;
    if (q < -6.0f) q = -6.0f;
    if (q > 6.0f) q = 6.0f;
    return ares_ds4_e2m1_round_f32(q) * scale;
}

// --- Rotary table ----------------------------------------------------------

// table[row][p] = (cos, sin) of positions[row] * freq[p], for p < rot / 2.
// freq[p] = base^(-2p/rot), with the yarn ramp of ops.rs:110-135 when
// original_context > 0. Grid rows, block 32 (one pair per lane; more pairs
// loop). The table is float2; the angle and sincos are in double.
ARES_KERNEL ares_ds4_rope_table(const int32_t* positions, float2* table, uint32_t rot, uint32_t rows,
                                float freq_base, float factor, uint32_t original_context, float beta_fast,
                                float beta_slow) {
    const uint32_t row = blockIdx.x;
    if (row >= rows || rot == 0 || (rot & 1u) != 0) return;
    const uint32_t half = rot >> 1;
    const double base = static_cast<double>(freq_base);
    const double log_base = log(base);
    const double scale_factor = static_cast<double>(factor);
    constexpr double pi = 3.14159265358979323846264338327950288;
    double low = 0.0;
    double high = 0.0;
    double den = 1.0;
    if (original_context > 0) {
        const double original = static_cast<double>(original_context);
        const double corr_fast =
            static_cast<double>(rot) * log(original / (static_cast<double>(beta_fast) * 2.0 * pi)) /
            (2.0 * log_base);
        const double corr_slow =
            static_cast<double>(rot) * log(original / (static_cast<double>(beta_slow) * 2.0 * pi)) /
            (2.0 * log_base);
        low = floor(corr_fast);
        if (low < 0.0) low = 0.0;
        high = ceil(corr_slow);
        const double cap = static_cast<double>(rot - 1);
        if (high > cap) high = cap;
        den = high - low;
        if (den < 1e-3) den = 1e-3;
    }
    const double position = static_cast<double>(positions[row]);
    for (uint32_t p = threadIdx.x; p < half; p += blockDim.x) {
        double freq = 1.0 / pow(base, 2.0 * static_cast<double>(p) / static_cast<double>(rot));
        if (original_context > 0) {
            double ramp = (static_cast<double>(p) - low) / den;
            if (ramp < 0.0) ramp = 0.0;
            if (ramp > 1.0) ramp = 1.0;
            const double smooth = 1.0 - ramp;
            freq = freq / scale_factor * (1.0 - smooth) + freq * smooth;
        }
        double sine, cosine;
        sincos(position * freq, &sine, &cosine);
        table[static_cast<size_t>(row) * half + p].x = static_cast<float>(cosine);
        table[static_cast<size_t>(row) * half + p].y = static_cast<float>(sine);
    }
}

// --- Norm, RoPE, rounding and output ---------------------------------------

// Finishes n_vec rows of len f32 values each, in blocks of 256 threads:
//   1. if weight != null: x = x * rsqrt(mean(x^2) + eps) * weight;
//   2. if rope_dim != 0: adjacent-pair RoPE of the last rope_dim values, with
//      the table row v / vectors_per_position; inverse conjugates;
//   3. if quant != 0: reference rounding per group: 1 fp8 block 32,
//      2 fp4 block 16 with E4M3 scale, 3 fp4 block 32 with power-of-two scale;
//   4. write f32 to dst with dst_stride (or to x when dst is null) or f16
//      halves to dst when dst_f16 != 0.
// The strides are in elements of their arrays (f32 for x and f32 dst, f16 for
// a half dst). len must be a multiple of 32 and at most 8 * 256 = 2048; rope_dim
// is 0 or a multiple of 32 at most len; vectors_per_position is at least 1.
// Every thread loads its values before writing, so x may be updated in place.
ARES_KERNEL ares_ds4_finish_f32(float* x, uint32_t n_vec, uint32_t len, uint64_t stride, const float* weight,
                                float eps, uint32_t rope_dim, uint32_t vectors_per_position, const float2* rope,
                                uint32_t inverse, uint32_t quant, uint32_t dst_f16, float* dst,
                                uint64_t dst_stride) {
    __shared__ float partial[32];
    const uint32_t v = blockIdx.x;
    const uint32_t block = blockDim.x;
    if (v >= n_vec) return;
    float r[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const uint32_t e = threadIdx.x + static_cast<uint32_t>(j) * block;
        r[j] = e < len ? x[static_cast<size_t>(v) * stride + e] : 0.0f;
    }
    if (weight != nullptr) {
        float sum_squares = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint32_t e = threadIdx.x + static_cast<uint32_t>(j) * block;
            if (e < len) sum_squares += r[j] * r[j];
        }
        sum_squares = ares_block_sum(sum_squares, partial);
        const float inv = rsqrtf(sum_squares / static_cast<float>(len) + eps);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint32_t e = threadIdx.x + static_cast<uint32_t>(j) * block;
            if (e < len) r[j] = r[j] * inv * weight[e];
        }
    }
    if (rope_dim != 0 && rope_dim <= len && rope != nullptr) {
        const uint32_t start = len - rope_dim;
        const uint32_t half = rope_dim >> 1;
        const uint32_t lane = threadIdx.x & 31u;
        const float2* row_table =
            rope + static_cast<size_t>(v / vectors_per_position) * half;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint32_t e = threadIdx.x + static_cast<uint32_t>(j) * block;
            const float value = r[j];
            // All lanes call the shuffle; only the pairs of the rotated tail use it.
            const float other = __shfl_xor_sync(0xffffffffu, value, 1);
            if (e < len && e >= start) {
                const uint32_t pair = (e - start) >> 1;
                const float2 cs = row_table[pair];
                const float c = cs.x;
                const float s = inverse ? -cs.y : cs.y;
                const float a = (lane & 1u) ? other : value;
                const float b = (lane & 1u) ? value : other;
                r[j] = (lane & 1u) ? (a * s + b * c) : (a * c - b * s);
            }
        }
    }
    if (quant == 1) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint32_t e = threadIdx.x + static_cast<uint32_t>(j) * block;
            double amax = static_cast<double>(warp_max32(fabsf(r[j])));
            if (amax < 1e-4) amax = 1e-4;
            const double scale = ares_ds4_pow2_ceil(amax / 448.0);
            if (e < len) r[j] = ares_ds4_fp8_value(r[j], scale);
        }
    } else if (quant == 2) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint32_t e = threadIdx.x + static_cast<uint32_t>(j) * block;
            float amax_f = fabsf(r[j]);
#pragma unroll
            for (int offset = 8; offset > 0; offset >>= 1) {
                amax_f = fmaxf(amax_f, __shfl_xor_sync(0xffffffffu, amax_f, offset));
            }
            double amax = static_cast<double>(amax_f);
            const double floor_amax = 6.0 * ares_ds4_pow2(-9);
            if (amax < floor_amax) amax = floor_amax;
            const double scale = static_cast<double>(
                ares_ds4_e4m3_round(static_cast<float>(amax / 6.0)));
            if (e < len) r[j] = ares_ds4_fp4_value(r[j], scale);
        }
    } else if (quant == 3) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint32_t e = threadIdx.x + static_cast<uint32_t>(j) * block;
            double amax = static_cast<double>(warp_max32(fabsf(r[j])));
            const double floor_amax = 6.0 * ares_ds4_pow2(-126);
            if (amax < floor_amax) amax = floor_amax;
            const double scale = ares_ds4_pow2_ceil(amax / 6.0);
            if (e < len) r[j] = ares_ds4_fp4_value(r[j], scale);
        }
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const uint32_t e = threadIdx.x + static_cast<uint32_t>(j) * block;
        if (e < len) {
            const float value = r[j];
            if (dst != nullptr) {
                if (dst_f16 != 0) {
                    reinterpret_cast<__half*>(dst)[static_cast<size_t>(v) * dst_stride + e] =
                        __float2half_rn(value);
                } else {
                    dst[static_cast<size_t>(v) * dst_stride + e] = value;
                }
            } else {
                x[static_cast<size_t>(v) * stride + e] = value;
            }
        }
    }
}

// --- Storing rows into Ares' attention pools -------------------------------

// Stores n_vec rows of len f32 values as q8 rows of Ares in both the K and the
// V row of the cell of a converted entry, as f16 rows of a converted entry when
// the geometry is f16/f16, or as f16 rows of an exact entry.
// Cell v is cells[v], or cell0 + v * cell_step when cells is null. A page
// holds cells_per_page cells (128 for ratio 1 and the window, 64 for ratio 2):
// its entry is attn_table[table_base + cell / cells_per_page] and its place in
// the entry is cell % cells_per_page. The pools use AttnGeo from cfg; the
// geometry is the DeepSeek one with one KV head, whose local head 0 is written.
// A converted entry is encoded as encode_row(Q8): rotate32 and encode_group
// with 8 bits (34 bytes per group of 32 values), and the same bytes go to K and
// V. An exact entry gets saturating f16 (to_f16_saturating, as encode_row(F16)).
// Grid n_vec, block 256; len is a multiple of 32.
ARES_KERNEL ares_ds4_store_entry_rows(const float* src, uint32_t n_vec, uint32_t len, uint64_t src_stride,
                                      const uint32_t* cells, uint32_t cell0, uint32_t cell_step,
                                      uint32_t cells_per_page, const uint32_t* attn_table,
                                      uint32_t table_base, uint8_t* exact_pool, uint8_t* conv_pool,
                                      uint64_t cfg) {
    __shared__ uint8_t group_bytes[8][34];
    const uint32_t v = blockIdx.x;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warps = blockDim.x >> 5;
    if (v >= n_vec || warp >= 8) return;
    const uint32_t group_step = warps < 8 ? warps : 8;
    const AttnGeo g = attn_geo(cfg);
    const uint64_t cell =
        cells != nullptr ? static_cast<uint64_t>(cells[v])
                         : static_cast<uint64_t>(cell0) + static_cast<uint64_t>(v) * cell_step;
    const uint32_t entry = attn_table[static_cast<size_t>(table_base) +
                                      static_cast<size_t>(cell / cells_per_page)];
    const uint32_t cell_in_tile = static_cast<uint32_t>(cell % cells_per_page);
    const uint32_t groups = len >> 5;
    const float* row = src + static_cast<size_t>(v) * src_stride;
    if (entry & ATTN_CONVERTED_BIT) {
        const uint32_t slot = entry & ~ATTN_CONVERTED_BIT;
        // DeepSeek has one KV head; the pool holds it at local head 0.
        uint8_t* head = conv_pool + static_cast<size_t>(slot) * g.entry_c;
        uint8_t* dst_k = head + g.k_rows_off + static_cast<size_t>(cell_in_tile) * g.rbk;
        uint8_t* dst_v = head + g.v_rows_off + static_cast<size_t>(cell_in_tile) * g.rbv;
        if (g.kf == FMT_F16 && g.vf == FMT_F16) {
            for (uint32_t group = warp; group < groups; group += group_step) {
                const float value = row[static_cast<size_t>(group) * 32 + lane];
                const unsigned short half = static_cast<unsigned short>(to_f16_saturating(value));
                const size_t at = (static_cast<size_t>(group) * 32 + lane) * 2;
                *reinterpret_cast<unsigned short*>(dst_k + at) = half;
                *reinterpret_cast<unsigned short*>(dst_v + at) = half;
            }
        } else {
            for (uint32_t group = warp; group < groups; group += group_step) {
                const float value = row[static_cast<size_t>(group) * 32 + lane];
                const float rotated = rotate32(value, lane);
                uint8_t* encoded = group_bytes[warp];
                encode_group(rotated, 8, encoded, lane);
                __syncwarp();
                uint8_t* k_out = dst_k + static_cast<size_t>(group) * 34;
                uint8_t* v_out = dst_v + static_cast<size_t>(group) * 34;
                for (uint32_t i = lane; i < 34; i += 32) {
                    const uint8_t byte = encoded[i];
                    k_out[i] = byte;
                    v_out[i] = byte;
                }
                __syncwarp();
            }
        }
    } else {
        uint8_t* head = exact_pool + static_cast<size_t>(entry) * g.entry_e;
        uint8_t* dst_k = head + static_cast<size_t>(cell_in_tile) * 2 * g.D;
        uint8_t* dst_v =
            head + static_cast<size_t>(ATTN_TILE_CELLS) * 2 * g.D +
            static_cast<size_t>(cell_in_tile) * 2 * g.D;
        for (uint32_t group = warp; group < groups; group += group_step) {
            const float value = row[static_cast<size_t>(group) * 32 + lane];
            const unsigned short half = static_cast<unsigned short>(to_f16_saturating(value));
            const size_t at = (static_cast<size_t>(group) * 32 + lane) * 2;
            *reinterpret_cast<unsigned short*>(dst_k + at) = half;
            *reinterpret_cast<unsigned short*>(dst_v + at) = half;
        }
    }
}

// Copies n_vec f16 keys of key_dim values into the indexer key pool. Cell v is
// cells[v], or v when cells is null. A page holds cells_per_page cells (128
// for ratio 1, 64 for ratio 2): its slot is key_table[table_base +
// cell / cells_per_page]; the key goes to the cell's place in that slot,
// key_dim * 2 bytes (i.e. (cell % cells_per_page) * key_dim * 2 bytes into the
// slot). src_stride and slot_bytes are in halves and bytes respectively. Grid
// n_vec, block 128.
ARES_KERNEL ares_ds4_store_index_keys(const __half* src, uint32_t n_vec, uint32_t key_dim, uint64_t src_stride,
                                      uint32_t cells_per_page, const uint32_t* cells,
                                      const uint32_t* key_table, uint32_t table_base,
                                      uint8_t* key_pool, uint64_t slot_bytes) {
    const uint32_t v = blockIdx.x;
    if (v >= n_vec) return;
    const uint64_t cell = cells != nullptr ? static_cast<uint64_t>(cells[v]) : static_cast<uint64_t>(v);
    const uint32_t slot = key_table[static_cast<size_t>(table_base) +
                                    static_cast<size_t>(cell / cells_per_page)];
    uint8_t* dst = key_pool + static_cast<size_t>(slot) * slot_bytes +
                   static_cast<size_t>(cell % cells_per_page) * static_cast<size_t>(key_dim) * 2;
    const uint8_t* row = reinterpret_cast<const uint8_t*>(src + static_cast<size_t>(v) * src_stride);
    const size_t bytes = static_cast<size_t>(key_dim) * 2;
    for (size_t i = threadIdx.x; i < bytes; i += blockDim.x) dst[i] = row[i];
}

// Phase 3 kernels of the DeepSeek-V4.1 path: the compressor pool, the
// indexer's query and key finishing, its cell scores, its candidate block
// mask and its top-k selection.
//
// Written from the `deepseek41` CPU reference
// (crates/model/src/deepseek41/reference/{mod,ops}.rs) and from Project Maya
// (https://github.com/mw00/project-maya, src/ds4/ds4_kernels.cu at commit
// 58ad9406b09306780e809c23f8ec70463f398b73, MIT). The radix selection follows
// the structure of Ares's q4_select.cuh (Strata, MIT; see THIRD-PARTY-NOTICES).
//
// The attention headers provide the swizzle, ldmatrix and mma helpers.

#define DS4_INDEX_HEADS 32u
#define DS4_INDEX_KEY_DIM 128u
#define DS4_INDEX_ROPE_DIM 64u
#define DS4_INDEX_ENTRY_CELLS 128u
#define DS4_INDEX_TILE_CELLS 64u
#define DS4_INDEX_KEY_SLOT_BYTES (DS4_INDEX_ENTRY_CELLS * DS4_INDEX_KEY_DIM * 2u)

// ---------------------------------------------------------------------------
// Helpers: reference roundings and the ordered key of a float.

// 2^ceil(log2(x)) for a positive normal x (the reference's round scale).
static __device__ __forceinline__ float ares_ds4_pow2_ceil(float x) {
    const uint32_t b = __float_as_uint(x);
    const int e = (int)((b >> 23) & 0xffu) - 127 + ((b & 0x7fffffu) != 0u ? 1 : 0);
    return __uint_as_float((uint32_t)(e + 127) << 23);
}

// The E2M1 grid {0, 0.5, 1, 1.5, 2, 3, 4, 6}, ties to the even mantissa.
static __device__ __forceinline__ float ares_ds4_e2m1_round(float v) {
    const float a = fabsf(v);
    float r;
    if (a <= 0.25f) r = 0.0f;
    else if (a < 0.75f) r = 0.5f;
    else if (a <= 1.25f) r = 1.0f;
    else if (a < 1.75f) r = 1.5f;
    else if (a <= 2.5f) r = 2.0f;
    else if (a < 3.5f) r = 3.0f;
    else if (a <= 5.0f) r = 4.0f;
    else r = 6.0f;
    return copysignf(r, v);
}

// `fp4_round(values, 32, e4m3_scale=false)` for one warp: lane `l` holds value
// l of the group. Every lane of the warp must call it.
static __device__ __forceinline__ float ares_ds4_round_fp4_pow2(float v) {
    float a = fabsf(v);
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, offset));
    }
    const float floor_amax = 6.0f * 1.1754943508222875e-38f;  // 6 * 2^-126
    const float scale = ares_ds4_pow2_ceil(__fdiv_rn(fmaxf(a, floor_amax), 6.0f));
    const float q = fminf(fmaxf(__fdiv_rn(v, scale), -6.0f), 6.0f);
    return __fmul_rn(ares_ds4_e2m1_round(q), scale);
}

// A float as an unsigned key whose order is `f32::total_cmp`'s: larger floats
// have larger keys. `-inf` is 0x007fffff and `-0.0` is ordered below `+0.0`.
static __device__ __forceinline__ uint32_t ares_ds4_ord_key(float f) {
    const uint32_t b = __float_as_uint(f);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

// ---------------------------------------------------------------------------
// Compressor pool.
//
// `compress_pool` consumes projected rows (`comp.kv @ x` and `comp.gate @ x`)
// in order and carries the incomplete block in `[ratio][dim]` state arrays.
//
//   ratio == 1: latent[t] = rms_norm(kv_proj[t], weight), one block per row
//               (grid.x = rows; the state pointers and gate_proj are unused).
//   ratio > 1 : one block walks t = 0..rows-1, writes slot (p0 + t) % ratio
//               and, when (p0 + t + 1) % ratio == 0, mixes all slots with a
//               per-dimension softmax of score_state and writes the next
//               latent row:
//                 m[d] = max_s score_state[s][d]
//                 w[d] = exp(score_state[s][d] - m[d]) / sum_s exp(...)
//                 l[d] = sum_s w[d] * kv_state[s][d]
//                 latent[g][d] = l[d] * rsqrt(mean(l^2) + eps) * weight[d]
//               The g-th latent row is cell floor(p0 / ratio) + g.
//
// Grid (rows,1,1) for ratio 1, (1,1,1) for ratio > 1. Block is 512 threads for
// dim <= 512 and 1024 threads otherwise (dim may exceed the block: each thread
// strides over the dimensions). Shared memory is `float partial[32]` (128 B).
ARES_KERNEL ares_ds4_compress_pool(const float* kv_proj, const float* gate_proj,
                                   const float* weight, float* kv_state, float* score_state,
                                   uint32_t ratio, int64_t p0, uint32_t rows, uint32_t dim,
                                   float eps, float* latent) {
    __shared__ float partial[32];
    const uint32_t tid = threadIdx.x;

    if (ratio == 1) {
        const uint32_t t = blockIdx.x;
        if (t >= rows) return;
        const float* x = kv_proj + (size_t)t * dim;
        float* out = latent + (size_t)t * dim;
        float ss = 0.0f;
        for (uint32_t e = tid; e < dim; e += blockDim.x) {
            const float v = x[e];
            out[e] = v;
            ss = fmaf(v, v, ss);
        }
        ss = ares_block_sum(ss, partial);
        const float inv = rsqrtf(ss / static_cast<float>(dim) + eps);
        for (uint32_t e = tid; e < dim; e += blockDim.x) {
            out[e] = out[e] * inv * weight[e];
        }
        return;
    }

    uint32_t g = 0;
    for (uint32_t t = 0; t < rows; ++t) {
        const int64_t pos = p0 + (int64_t)t;
        const uint32_t slot = (uint32_t)(pos % (int64_t)ratio);
        for (uint32_t e = tid; e < dim; e += blockDim.x) {
            kv_state[(size_t)slot * dim + e] = kv_proj[(size_t)t * dim + e];
            score_state[(size_t)slot * dim + e] = gate_proj[(size_t)t * dim + e];
        }
        __syncthreads();
        if ((pos + 1) % (int64_t)ratio != 0) continue;

        float ss = 0.0f;
        float* out = latent + (size_t)g * dim;
        for (uint32_t e = tid; e < dim; e += blockDim.x) {
            float m = -FLT_MAX;
            for (uint32_t s = 0; s < ratio; ++s) {
                m = fmaxf(m, score_state[(size_t)s * dim + e]);
            }
            float den = 0.0f;
            for (uint32_t s = 0; s < ratio; ++s) {
                den += expf(score_state[(size_t)s * dim + e] - m);
            }
            const float inv_den = 1.0f / den;
            float acc = 0.0f;
            for (uint32_t s = 0; s < ratio; ++s) {
                const float w = expf(score_state[(size_t)s * dim + e] - m) * inv_den;
                acc = fmaf(w, kv_state[(size_t)s * dim + e], acc);
            }
            out[e] = acc;
            ss = fmaf(acc, acc, ss);
        }
        ss = ares_block_sum(ss, partial);
        const float inv = rsqrtf(ss / static_cast<float>(dim) + eps);
        for (uint32_t e = tid; e < dim; e += blockDim.x) {
            out[e] = out[e] * inv * weight[e];
        }
        ++g;
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// Indexer rotary table.
//
// `table[row][p] = (cos, sin)(positions[row] * freq[p])`, `p < rot / 2`, with
// the yarn correction of the reference when `original_context > 0`; computed in
// double and stored as f32 pairs. Grid rows, block next multiple of 32 of
// rot / 2 (32 for the model's rot = 64).
ARES_KERNEL ares_ds4_indexer_rope_table(const int32_t* positions, float2* table, uint32_t rows,
                                        uint32_t rot, float freq_base, float factor,
                                        uint32_t original_context, float beta_fast,
                                        float beta_slow) {
    const uint32_t row = blockIdx.x;
    const uint32_t half = rot >> 1;
    const uint32_t p = threadIdx.x;
    if (row >= rows || p >= half) return;
    const double base = (double)freq_base;
    double f = pow(base, -2.0 * (double)p / (double)rot);
    if (original_context > 0) {
        const double pi = 3.14159265358979323846;
        const double orig = (double)original_context;
        const double corr_fast = (double)rot * log(orig / ((double)beta_fast * 2.0 * pi)) /
                                 (2.0 * log(base));
        const double corr_slow = (double)rot * log(orig / ((double)beta_slow * 2.0 * pi)) /
                                 (2.0 * log(base));
        const double low = fmax(0.0, floor(corr_fast));
        const double high = fmin((double)(rot - 1), ceil(corr_slow));
        const double den = fmax(high - low, 1e-3);
        const double ramp = fmin(fmax(((double)p - low) / den, 0.0), 1.0);
        const double smooth = 1.0 - ramp;
        f = f / (double)factor * (1.0 - smooth) + f * smooth;
    }
    double s, c;
    sincos((double)positions[row] * f, &s, &c);
    table[(size_t)row * half + p] = make_float2((float)c, (float)s);
}

// ---------------------------------------------------------------------------
// Indexer query finishing: per head of 128 values,
//   q = fp4_round(rope(q[key_dim - rope_dim ..], table[row], false), 32, pow2)
// One block of 128 threads per (row, head). Every warp is one group of 32
// values for the per-group scale; the rotated tail is warps 2 and 3.
// `q` and `out` are `[rows][n_head][key_dim]` f32 and may alias. Grid
// rows * n_head, block 128, no shared memory.
ARES_KERNEL ares_ds4_indexer_query_finish(const float* q, const float2* ropet, float* out,
                                          uint32_t rows, uint32_t n_head, uint32_t key_dim,
                                          uint32_t rope_dim) {
    const uint32_t items = rows * n_head;
    const uint32_t item = blockIdx.x;
    if (item >= items) return;
    const uint32_t e = threadIdx.x;
    if (e >= key_dim) return;
    const uint32_t row = item / n_head;
    float v = q[(size_t)item * key_dim + e];
    if (e >= key_dim - rope_dim) {
        const uint32_t p = (e - (key_dim - rope_dim)) >> 1;
        const float2 cs = ropet[(size_t)row * (rope_dim >> 1) + p];
        const float other = __shfl_xor_sync(0xffffffffu, v, 1);
        v = (e & 1u) ? __fmaf_rn(other, cs.y, __fmul_rn(v, cs.x))
                     : __fmaf_rn(-other, cs.y, __fmul_rn(v, cs.x));
    }
    v = ares_ds4_round_fp4_pow2(v);
    out[(size_t)item * key_dim + e] = v;
}

// ---------------------------------------------------------------------------
// Indexer key finishing and key-pool store.
//
// Per cell (one block of 128 threads):
//   k = rms_norm(k[row], k_norm)
//   k = rope(k[64..], table[row], false)
//   k = fp4_round(k, 32, pow2)
//   key_pool[key_table[table_base + cell / cells_per_page]][cell % cells_per_page]
//     = f16(k)
// where cell = cell0 + row and cells_per_page is 128 for ratio 1 or 64 for
// ratio 2. The key pool slot layout is the QSA key layout (`q4_indexer.cuh`):
// 128 cells of 128 f16 values, 32768 bytes per slot.
// Grid rows, block 128, shared `float partial[32]`.
ARES_KERNEL ares_ds4_indexer_key_finish(const float* k, const float* k_norm, const float2* ropet,
                                        const uint32_t* key_table, uint8_t* key_pool,
                                        uint32_t table_base, uint32_t cell0, uint32_t cells_per_page,
                                        uint32_t rows, uint32_t key_dim, uint32_t rope_dim, float eps) {
    __shared__ float partial[32];
    const uint32_t r = blockIdx.x;
    if (r >= rows) return;
    const uint32_t e = threadIdx.x;
    if (e >= key_dim) return;
    const float x = k[(size_t)r * key_dim + e];
    float ss = x * x;
    ss = ares_block_sum(ss, partial);
    const float inv = rsqrtf(ss / (float)key_dim + eps);
    float v = x * inv * k_norm[e];
    if (e >= key_dim - rope_dim) {
        const uint32_t p = (e - (key_dim - rope_dim)) >> 1;
        const float2 cs = ropet[(size_t)r * (rope_dim >> 1) + p];
        const float other = __shfl_xor_sync(0xffffffffu, v, 1);
        v = (e & 1u) ? __fmaf_rn(other, cs.y, __fmul_rn(v, cs.x))
                     : __fmaf_rn(-other, cs.y, __fmul_rn(v, cs.x));
    }
    v = ares_ds4_round_fp4_pow2(v);
    const uint32_t cell = cell0 + r;
    const uint32_t slot = key_table[table_base + cell / cells_per_page];
    __half* dst = reinterpret_cast<__half*>(
        key_pool + (size_t)slot * DS4_INDEX_KEY_SLOT_BYTES +
        (size_t)(cell % cells_per_page) * key_dim * 2u);
    dst[e] = __float2half_rn(v);
}

// ---------------------------------------------------------------------------
// Indexer cell scores.
//
// score[row][cell] = sum_{h < n_head} max(dot(q[row][h], key[cell]), 0) * w[row][h] * wscale
// for cell < n_cells[row]. A masked row (`cand_mask` not null) writes -INFINITY
// for a cell whose candidate block bit ((cell / cand_block) bit in
// `cand_mask[row * mask_stride_words + block / 32]`) is zero. Cells past
// n_cells[row] are not written.
//
// The key pool is the QSA layout: cell j of a sequence at `table_base` is in
// slot key_table[table_base + j / cells_per_page], offset
// (j % cells_per_page) * 128 * 2 bytes (cells_per_page 128 for ratio 1, 64 for
// ratio 2). Keys and queries are staged as f16 tiles in shared memory and
// multiplied as 16 heads x 16 values by 16 values x 8 cells with `mma_f32`
// (m16n8k16, two m16n8k8 on Turing). Grid (ceil(max_cells / 64), rows), block
// 256 (8 warps, 8 cells per warp); static shared memory is 24704 bytes: a
// 16-byte aligned buffer of 32 x 128 f16 queries plus 64 x 128 f16 keys
// (24576 B) and 32 f32 head weights (128 B). The host requires n_head == 32
// and key_dim == 128.
ARES_KERNEL ares_ds4_indexer_score(const float* q, const float* w, float wscale,
                                   const uint8_t* key_pool, const uint32_t* key_table,
                                   uint32_t table_base, uint32_t cells_per_page, uint32_t key_dim,
                                   uint32_t n_head, const uint32_t* n_cells,
                                   const uint32_t* cand_mask, uint32_t cand_block,
                                   uint32_t mask_stride_words, uint32_t rows, uint32_t max_cells,
                                   float* scores, uint32_t score_stride) {
    __shared__ __align__(16) uint8_t ci_smem[DS4_INDEX_HEADS * DS4_INDEX_KEY_DIM * 2u +
                                               DS4_INDEX_TILE_CELLS * DS4_INDEX_KEY_DIM * 2u];
    __shared__ float ws[DS4_INDEX_HEADS];
    __half* qs = reinterpret_cast<__half*>(ci_smem);
    __half* kt = qs + DS4_INDEX_HEADS * DS4_INDEX_KEY_DIM;

    const uint32_t row = blockIdx.y;
    if (row >= rows) return;
    const uint32_t n = n_cells[row];
    const uint32_t cell0 = blockIdx.x * DS4_INDEX_TILE_CELLS;
    if (n == 0 || cell0 >= n || cell0 >= max_cells) return;

    const uint32_t tid = threadIdx.x;
    const float* qrow = q + (size_t)row * n_head * key_dim;
    for (uint32_t i = tid; i < DS4_INDEX_HEADS * DS4_INDEX_KEY_DIM; i += blockDim.x) {
        const uint32_t h = i / DS4_INDEX_KEY_DIM;
        const uint32_t e = i % DS4_INDEX_KEY_DIM;
        float v = 0.0f;
        if (h < n_head && e < key_dim) {
            v = qrow[(size_t)h * key_dim + e];
        }
        qs[swz<128>((int)h, (int)e)] = __float2half_rn(v);
    }
    for (uint32_t i = tid; i < DS4_INDEX_TILE_CELLS * DS4_INDEX_KEY_DIM; i += blockDim.x) {
        const uint32_t lc = i / DS4_INDEX_KEY_DIM;
        const uint32_t e = i % DS4_INDEX_KEY_DIM;
        const uint32_t cell = cell0 + lc;
        float v = 0.0f;
        if (cell < n && e < key_dim) {
            const uint32_t slot = key_table[table_base + cell / cells_per_page];
            const uint8_t* src =
                key_pool + (size_t)slot * DS4_INDEX_KEY_SLOT_BYTES +
                (size_t)(cell % cells_per_page) * key_dim * 2u + (size_t)e * 2u;
            v = __half2float(*reinterpret_cast<const __half*>(src));
        }
        kt[swz<128>((int)lc, (int)e)] = __float2half_rn(v);
    }
    if (tid < DS4_INDEX_HEADS) {
        ws[tid] = tid < n_head ? w[(size_t)row * n_head + tid] * wscale : 0.0f;
    }
    __syncthreads();

    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t tq = lane & 3u;
    const uint32_t local_base = warp * 8u;
    float sum0 = 0.0f, sum1 = 0.0f;
    const uint32_t ksteps = key_dim / 16u;

#pragma unroll
    for (uint32_t h0 = 0; h0 < DS4_INDEX_HEADS; h0 += 16) {
        if (h0 >= n_head) break;
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint32_t ks = 0; ks < ksteps; ++ks) {
            const uint32_t arow = h0 + (lane & 7u) + ((lane >> 3) & 1u) * 8u;
            const uint32_t apiece = 2u * ks + (lane >> 4);
            const uint32_t brow = local_base + (lane & 7u);
            const uint32_t bpiece = 2u * ks + ((lane >> 3) & 1u);
            uint32_t a[4];
            uint32_t b[4];
            const __half* aptr =
                qs + arow * DS4_INDEX_KEY_DIM +
                (((apiece ^ (lane & 7u))) << 3);
            const __half* bptr =
                kt + brow * DS4_INDEX_KEY_DIM +
                (((bpiece ^ (brow & 7u))) << 3);
            ldmatrix_x4(a, aptr);
            ldmatrix_x2(b, bptr);
            mma_f32(acc, a, b[0], b[1]);
        }
        const uint32_t ha = h0 + g;
        const uint32_t hb = ha + 8u;
        const float wa = ha < n_head ? ws[ha] : 0.0f;
        const float wb = hb < n_head ? ws[hb] : 0.0f;
        sum0 += fmaxf(acc[0], 0.0f) * wa + fmaxf(acc[2], 0.0f) * wb;
        sum1 += fmaxf(acc[1], 0.0f) * wa + fmaxf(acc[3], 0.0f) * wb;
    }
    sum0 += __shfl_xor_sync(0xffffffffu, sum0, 4);
    sum0 += __shfl_xor_sync(0xffffffffu, sum0, 8);
    sum0 += __shfl_xor_sync(0xffffffffu, sum0, 16);
    sum1 += __shfl_xor_sync(0xffffffffu, sum1, 4);
    sum1 += __shfl_xor_sync(0xffffffffu, sum1, 8);
    sum1 += __shfl_xor_sync(0xffffffffu, sum1, 16);

    if (g == 0) {
        const uint32_t cell_a = cell0 + local_base + 2u * tq;
        const uint32_t cell_b = cell_a + 1u;
        const uint32_t* mask_row =
            cand_mask != nullptr ? cand_mask + (size_t)row * mask_stride_words : nullptr;
        if (cell_a < n) {
            float out = sum0;
            if (mask_row != nullptr) {
                const uint32_t block = cell_a / cand_block;
                if (((mask_row[block >> 5] >> (block & 31u)) & 1u) == 0u) out = -INFINITY;
            }
            scores[(size_t)row * score_stride + cell_a] = out;
        }
        if (cell_b < n) {
            float out = sum1;
            if (mask_row != nullptr) {
                const uint32_t block = cell_b / cand_block;
                if (((mask_row[block >> 5] >> (block & 31u)) & 1u) == 0u) out = -INFINITY;
            }
            scores[(size_t)row * score_stride + cell_b] = out;
        }
    }
}

// ---------------------------------------------------------------------------
// Candidate block maximum.
//
// block_scores[row][b] = max of scores[row][b * block .. min((b+1)*block, n)].
// The row's last (possibly incomplete) block is pinned to +INFINITY, as in the
// reference (`candidate_blocks`). Grid (ceil(max_blocks / 256), rows), block
// 256, no shared memory.
ARES_KERNEL ares_ds4_candidate_max(const float* scores, const uint32_t* n_cells,
                                   float* block_scores, uint32_t rows, uint32_t score_stride,
                                   uint32_t block_stride, uint32_t block) {
    const uint32_t r = blockIdx.y;
    if (r >= rows) return;
    const uint32_t n = n_cells[r];
    const uint32_t nb = (n + block - 1u) / block;
    const uint32_t b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= nb) return;
    const uint32_t start = b * block;
    const uint32_t end = min(start + block, n);
    const float* row = scores + (size_t)r * score_stride;
    float m = -INFINITY;
    for (uint32_t p = start; p < end; ++p) {
        m = fmaxf(m, row[p]);
    }
    if (b == (n - 1u) / block) m = INFINITY;
    block_scores[(size_t)r * block_stride + b] = m;
}

// ---------------------------------------------------------------------------
// Radix threshold and selection helpers (see q4_select.cuh).

// Finds the k-th largest key among `row[0..n)` and returns it in shared[0];
// shared[2] gets how many of the keys equal to it are taken. `k` is in
// 1..=n. Uses shared `hist[256]` and `shared[4]`. All threads of the block
// participate.
static __device__ __forceinline__ void ares_ds4_kth_largest(const float* row, uint32_t n,
                                                            uint32_t k, uint32_t* hist,
                                                            uint32_t* shared) {
    const uint32_t tid = threadIdx.x;
    if (tid == 0) {
        shared[0] = 0u;
        shared[1] = 0u;
        shared[2] = k;
    }
    __syncthreads();
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (uint32_t i = tid; i < 256; i += blockDim.x) hist[i] = 0u;
        __syncthreads();
        const uint32_t prefix = shared[0];
        const uint32_t mask = shared[1];
        for (uint32_t i = tid; i < n; i += blockDim.x) {
            const uint32_t key = ares_ds4_ord_key(row[i]);
            if ((key & mask) == prefix) {
                atomicAdd(&hist[(key >> shift) & 0xffu], 1u);
            }
        }
        __syncthreads();
        if (tid == 0) {
            const uint32_t rem = shared[2];
            uint32_t cum = 0u;
            for (int d = 255; d >= 0; --d) {
                const uint32_t h = hist[d];
                if (cum + h >= rem) {
                    shared[0] = prefix | ((uint32_t)d << shift);
                    shared[1] = mask | (0xffu << shift);
                    shared[2] = rem - cum;
                    break;
                }
                cum += h;
            }
        }
        __syncthreads();
    }
}

// Candidate block mask. Selects the min(topk_blocks, n_blocks[row]) blocks
// with the largest `block_scores[row][b]` (ties by lower block index) and sets
// bit b of `mask_words[row * mask_stride_words + b / 32]` for each selected
// block whose score is strictly greater than -INFINITY. The row's words are
// zeroed first; bits past n_blocks stay zero. Grid (rows,1,1), block 512.
ARES_KERNEL __launch_bounds__(512) ares_ds4_candidate_blocks(
    const float* block_scores, const uint32_t* n_blocks, uint32_t* mask_words, uint32_t rows,
    uint32_t block_stride, uint32_t topk_blocks, uint32_t mask_stride_words) {
    __shared__ uint32_t hist[256];
    __shared__ uint32_t warp_eq[32];
    __shared__ uint32_t shared[8];
    const uint32_t row = blockIdx.x;
    if (row >= rows) return;
    const uint32_t tid = threadIdx.x;
    uint32_t* mask_row = mask_words + (size_t)row * mask_stride_words;
    for (uint32_t w = tid; w < mask_stride_words; w += blockDim.x) mask_row[w] = 0u;
    __syncthreads();
    const uint32_t nb = n_blocks[row];
    if (nb == 0) return;
    const uint32_t k = min(topk_blocks, nb);
    if (k == 0) return;
    const float* scores = block_scores + (size_t)row * block_stride;
    if (k >= nb) {
        for (uint32_t b = tid; b < nb; b += blockDim.x) {
            if (scores[b] > -INFINITY) {
                atomicOr(&mask_row[b >> 5], 1u << (b & 31u));
            }
        }
        return;
    }
    ares_ds4_kth_largest(scores, nb, k, hist, shared);
    const uint32_t thr = shared[0];
    const uint32_t rem_ties = shared[2];
    if (tid == 0) shared[4] = 0u;
    __syncthreads();
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    const uint32_t warps = blockDim.x >> 5;
    const unsigned below = (1u << lane) - 1u;
    for (uint32_t i0 = 0; i0 < nb; i0 += blockDim.x) {
        const uint32_t i = i0 + tid;
        const float s = i < nb ? scores[i] : 0.0f;
        const uint32_t key = i < nb ? ares_ds4_ord_key(s) : 0u;
        const bool gt = i < nb && key > thr;
        const bool eq = i < nb && key == thr;
        const unsigned be = __ballot_sync(0xffffffffu, eq);
        if (lane == 0) warp_eq[warp] = (uint32_t)__popc(be);
        const uint32_t seen = shared[4];
        __syncthreads();
        uint32_t eq_before = 0u, eq_chunk = 0u;
        for (uint32_t w = 0; w < warps; ++w) {
            const uint32_t c = warp_eq[w];
            eq_chunk += c;
            if (w < warp) eq_before += c;
        }
        const uint32_t tie_rank = seen + eq_before + (uint32_t)__popc(be & below);
        const bool sel = i < nb && (gt || (eq && tie_rank < rem_ties));
        if (sel && s > -INFINITY) {
            atomicOr(&mask_row[i >> 5], 1u << (i & 31u));
        }
        __syncthreads();
        if (tid == 0) shared[4] = seen + eq_chunk;
        __syncthreads();
    }
}

// Top-k cells of each row, returned in ascending cell order.
//
// Picks min(top_k, n_cells[row]) cells with the largest score (ties by lower
// cell index), then writes their indices sorted ascending into
// `cells[row * cell_stride + 0 .. count)` and `counts[row]`. `counts` and
// `cells` are u32 arrays; cells past the count are not written. Grid
// (rows,1,1), block 512.
ARES_KERNEL __launch_bounds__(512) ares_ds4_select_cells(
    const float* scores, const uint32_t* n_cells, uint32_t* cells, uint32_t* counts,
    uint32_t rows, uint32_t score_stride, uint32_t top_k, uint32_t cell_stride) {
    __shared__ uint32_t hist[256];
    __shared__ uint32_t warp_eq[32];
    __shared__ uint32_t warp_sel[32];
    __shared__ uint32_t shared[8];
    const uint32_t row = blockIdx.x;
    if (row >= rows) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t n = n_cells[row];
    if (n == 0 || top_k == 0) {
        if (tid == 0) counts[row] = 0u;
        return;
    }
    uint32_t* out = cells + (size_t)row * cell_stride;
    const uint32_t k = min(top_k, n);
    if (k >= n) {
        for (uint32_t i = tid; i < n; i += blockDim.x) out[i] = i;
        if (tid == 0) counts[row] = n;
        return;
    }
    const float* row_scores = scores + (size_t)row * score_stride;
    ares_ds4_kth_largest(row_scores, n, k, hist, shared);
    const uint32_t thr = shared[0];
    const uint32_t rem_ties = shared[2];
    if (tid == 0) {
        shared[4] = 0u;  // equal keys seen in previous chunks
        shared[5] = 0u;  // cells written
    }
    __syncthreads();
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    const uint32_t warps = blockDim.x >> 5;
    const unsigned below = (1u << lane) - 1u;
    for (uint32_t i0 = 0; i0 < n; i0 += blockDim.x) {
        const uint32_t i = i0 + tid;
        const uint32_t key = i < n ? ares_ds4_ord_key(row_scores[i]) : 0u;
        const bool gt = i < n && key > thr;
        const bool eq = i < n && key == thr;
        const unsigned be = __ballot_sync(0xffffffffu, eq);
        if (lane == 0) warp_eq[warp] = (uint32_t)__popc(be);
        const uint32_t seen = shared[4];
        __syncthreads();
        uint32_t eq_before = 0u, eq_chunk = 0u;
        for (uint32_t w = 0; w < warps; ++w) {
            const uint32_t c = warp_eq[w];
            eq_chunk += c;
            if (w < warp) eq_before += c;
        }
        const uint32_t tie_rank = seen + eq_before + (uint32_t)__popc(be & below);
        const bool sel = i < n && (gt || (eq && tie_rank < rem_ties));
        const unsigned ms = __ballot_sync(0xffffffffu, sel);
        if (lane == 0) warp_sel[warp] = (uint32_t)__popc(ms);
        __syncthreads();
        const uint32_t written = shared[5];
        uint32_t sel_before = 0u;
        for (uint32_t w = 0; w < warp; ++w) sel_before += warp_sel[w];
        const uint32_t at = written + sel_before + (uint32_t)__popc(ms & below);
        if (sel) out[at] = i;
        __syncthreads();
        if (tid == 0) {
            shared[4] = seen + eq_chunk;
            uint32_t chunk_sel = 0u;
            for (uint32_t w = 0; w < warps; ++w) chunk_sel += warp_sel[w];
            shared[5] = written + chunk_sel;
        }
        __syncthreads();
    }
    if (tid == 0) counts[row] = shared[5];
}

// DeepSeek-V4.1 attention: sparse window + selected compressed cells + sinks.
//
// Written for the DeepSeek-V4.1 attention of `crates/model/src/deepseek41`
// (head_dim 512, 64 query heads, one KV head, K and V of a cell the same
// vector) and the page layout of Ares (`attn_layout.cuh`, `attn_decode.cuh`).
// The arithmetic follows the CPU reference (`reference/mod.rs` attention):
// per head a softmax over the sliding window, the selected compressed cells
// and the learned sink, then inverse RoPE of the last 64 values and
// `fp8_round(32)` of the output. For `q8` rows the query is rotated once by
// the 32-point WHT (in 16-value halves per lane, bit-identical to `rotate32`),
// the score reads the rotated decoded rows, and each piece's output is
// un-rotated once before it becomes a partial state.
//
// The pieces are Ares `AttnItem`s: one item is one row's 64 query heads over
// its ranges of cells in one kind of entry (`ITEM_CONVERTED` or exact `f16`).
// Window rows and compressed cells can be separate items (and separate
// launches if their pools live in different attention layers), each writing one
// partial state (`st_acc`, `st_lse`); `ares_ds4_attn_merge` combines the pieces
// and adds the sink once. `ares_ds4_attn_finish` applies the reference finish
// (inverse RoPE of the last 64 values per head and `fp8_round(32)`).
//
// Written from the CPU reference and the design of Project Maya
// (https://github.com/mw00/project-maya, src/ds4/ds4_kernels.cu at commit
// 58ad9406b09306780e809c23f8ec70463f398b73, MIT) and reuses the Ares
// attention headers (`attn_kernel.cuh`, `attn_decode.cuh`, `attn_layout.cuh`,
// `attn_codec.cuh`).

#define ARES_DS4_ATTN_D 512
#define ARES_DS4_ATTN_HEADS 64
#define ITEM_CELLS_64 32u
#define ARES_DS4_ATTN_HEADS_PER_BLOCK 8
#define ARES_DS4_ATTN_THREADS 256
#define ARES_DS4_ATTN_STAGE 16
#define ARES_DS4_ATTN_TILE 64
#define ARES_DS4_LOG2_E 1.4426950408889634f

static __device__ __forceinline__ float ares_ds4_attn_warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    }
    return v;
}

// The 32-point orthonormal WHT of the q8 format, folded into 16 values per
// lane: lane 2g holds group g's values 0..15, lane 2g+1 values 16..31. The
// in-thread stages 1, 2, 4 and 8 are the butterfly of `rotate32`, and stage 16
// is one cross-lane exchange with the paired lane (lower gets a + b, upper
// a - b). Every operation is explicit round-to-nearest, and the single
// multiply by 1/sqrt(32) (`0x3e3504f3`) comes after all stages.
static __device__ __forceinline__ void ares_ds4_attn_rotate16(float (&v)[16], int lane) {
#pragma unroll
    for (int h = 1; h < 16; h <<= 1) {
#pragma unroll
        for (int base = 0; base < 16; base += 2 * h) {
#pragma unroll
            for (int j = 0; j < h; ++j) {
                const float a = v[base + j];
                const float b = v[base + j + h];
                v[base + j] = __fadd_rn(a, b);
                v[base + j + h] = __fsub_rn(a, b);
            }
        }
    }
    const bool odd = (lane & 1) != 0;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const float other = __shfl_xor_sync(0xffffffffu, v[j], 1);
        v[j] = odd ? __fsub_rn(other, v[j]) : __fadd_rn(v[j], other);
    }
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        v[j] = __fmul_rn(v[j], __uint_as_float(0x3e3504f3u));
    }
}

// Offset of half `col` in row `row` of a 16 x 512 f16 tile: the 8-half pieces
// p of row r are stored at p ^ (r & 7), the same swizzle as `swz<512>` in
// `attn_prompt.cuh`. `row` is local to the staged subchunk.
static __device__ __forceinline__ int ares_ds4_attn_tile_offset(int row, int col) {
    const int chunk = (col >> 3) ^ (row & 7);
    return row * ARES_DS4_ATTN_D + (chunk << 3) + (col & 7);
}

// Decodes the 32 values of group `part` of one stored row into four 8-half
// pieces of the staged tile at local row `sr`. `p` is non-null; the caller
// stages zeros for masked cells.
template <int FMT>
static __device__ __forceinline__ void ares_ds4_attn_stage_row(
    uint16_t* tile, int sr, int part, const uint8_t* p) {
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const uint4 v = decode_unit<FMT>(p, part, q);
        *reinterpret_cast<uint4*>(tile + ares_ds4_attn_tile_offset(sr, part * 32 + q * 8)) = v;
    }
}

// Sparse attention of one block per 8 query heads of one item row.
//
// Grid: (n_items * (G / 8), 1, 1), block 256 (8 warps, one warp per head of
// the block). Shared memory: static, 16 KiB staged tile + 512 B scores + 512 B
// row pointers + 96 B running state (~17 KiB, no dynamic shared).
//
// Each item is one row (`item.n_rows == 1`, its 64 heads are `G` query heads
// of `item.kv_head`), and holds a flat list of `(start, end, before)` ranges of
// cells. A page holds 128 cells, or 64 for an item with `ITEM_CELLS_64`
// (ratio-2 source layers); the range's table entry is `tables[item.table +
// cell / cells_per_page]`, with the item's `swap_tile` override when present.
// `ITEM_CONVERTED` items read the converted entries in `conv_pool` (also the
// far pool and the optional copies in `far_blocks` through `conv_rows`); other
// items read the exact `f16` rows in `exact_pool`. The kernel reads only the K
// row; K and V of every cell are the same vector.
//
// `ITEM_CAUSAL` masks cells past `rows[row].pos`; `ITEM_SLIDING` with
// `item.window > 0` masks cells before the newest `window` up to that
// position. Items of runs of positions can therefore carry a full `0..pos+1`
// range, or the planner can list only the visible ranges.
//
// States: item `slot` writes `st_acc[(slot * Hq + hl) * 512]` and
// `st_lse[slot * Hq + hl]` with `slot = rows[row].slot_base + item.slot`,
// `Hq = kv_heads * G` and `hl = item.kv_head * G + local_head`. The output is
// in the original domain (un-rotated for q8 V) and normalized by the piece's
// own log-sum; the sink and other pieces enter in `ares_ds4_attn_merge`.
extern "C" __global__ void __launch_bounds__(ARES_DS4_ATTN_THREADS, 3) ares_ds4_sparse_attn(
    const AttnItem* items, const uint32_t* ranges, const AttnRow* rows, const uint32_t* row_ids,
    const uint32_t* tables, const uint8_t* exact_pool, const uint8_t* conv_pool,
    const uint8_t* far_pool, const int* far_map, const uint8_t* far_blocks, const float* q,
    float* st_acc, float* st_lse, uint64_t cfg, float scale_log2) {
    __shared__ __align__(16) uint8_t tile_store[ARES_DS4_ATTN_STAGE * ARES_DS4_ATTN_D * 2];
    __shared__ float sc[ARES_DS4_ATTN_HEADS_PER_BLOCK][ARES_DS4_ATTN_STAGE];
    __shared__ const uint8_t* rowp[ARES_DS4_ATTN_TILE];
    __shared__ float m_run[ARES_DS4_ATTN_HEADS_PER_BLOCK];
    __shared__ float den_run[ARES_DS4_ATTN_HEADS_PER_BLOCK];
    __shared__ float tile_scale[ARES_DS4_ATTN_HEADS_PER_BLOCK];

    const AttnGeo g = attn_geo(cfg);
    if (g.D != ARES_DS4_ATTN_D || g.G == 0 || (g.G & 7) != 0) return;
    const int blocks_per_item = (int)(g.G >> 3);
    const int item_idx = (int)(blockIdx.x / (uint32_t)blocks_per_item);
    const int group = (int)(blockIdx.x % (uint32_t)blocks_per_item);
    const AttnItem it = items[item_idx];
    if (it.n_rows != 1 || it.kv_head != 0) return;
    const int G = (int)g.G;
    const int Hq = (int)g.H * G;
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int sr = tid >> 4;
    const int part = tid & 15;
    const int local = group * ARES_DS4_ATTN_HEADS_PER_BLOCK + warp;

    uint16_t* tile = reinterpret_cast<uint16_t*>(tile_store);
    const uint32_t row = row_ids[it.row0];
    const AttnRow ar = rows[row];
    if (ar.n_slots == 0 || it.slot >= ar.n_slots) return;
    const uint32_t pos = ar.pos;
    const uint32_t cells_per_page = (it.flags & ITEM_CELLS_64) ? 64u : ATTN_TILE_CELLS;
    const bool conv = (it.flags & ITEM_CONVERTED) != 0;
    const int kf = conv ? g.kf : FMT_F16;
    if (kf != FMT_F16 && kf != FMT_Q8) return;
    const bool rotated = conv && fmt_rotated(g.kf);
    const bool unrotate = conv && fmt_rotated(g.vf);

    if (tid < ARES_DS4_ATTN_HEADS_PER_BLOCK) {
        m_run[tid] = -INFINITY;
        den_run[tid] = 0.0f;
    }

    // ---- the query of this warp's head: 16 values of this lane, WHT-rotated
    // when the stored rows are q8 (rotated domain)
    const size_t head_global = (size_t)(g.head0 + it.kv_head) * G + local;
    const float* qptr = q + ((size_t)row * g.kv_total * G + head_global) * ARES_DS4_ATTN_D;
    float qr[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        qr[j] = qptr[lane * 16 + j];
    }
    if (rotated) ares_ds4_attn_rotate16(qr, lane);

    float o0[ARES_DS4_ATTN_HEADS_PER_BLOCK];
    float o1[ARES_DS4_ATTN_HEADS_PER_BLOCK];
#pragma unroll
    for (int h = 0; h < ARES_DS4_ATTN_HEADS_PER_BLOCK; ++h) {
        o0[h] = 0.0f;
        o1[h] = 0.0f;
    }

    uint32_t cell_lo = 0;
    uint32_t cell_hi = it.flags & ITEM_CAUSAL ? pos : 0xffffffffu;
    if ((it.flags & ITEM_SLIDING) && it.window > 0) {
        const uint32_t p1 = pos + 1;
        cell_lo = p1 > it.window ? p1 - it.window : 0;
    }

    const int total = (int)it.total;
    const uint32_t* rg = ranges + it.ranges_off;
    const int n_ranges = (int)it.n_ranges;
    const int c = tid * 2;

    auto stage = [&](int s0, int ns) {
        if (sr >= ns) return;
        const uint8_t* p = rowp[s0 + sr];
        if (p == nullptr) {
            const uint4 z = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                *reinterpret_cast<uint4*>(tile + ares_ds4_attn_tile_offset(sr, part * 32 + q * 8)) =
                    z;
            }
        } else if (kf == FMT_Q8) {
            ares_ds4_attn_stage_row<FMT_Q8>(tile, sr, part, p);
        } else {
            ares_ds4_attn_stage_row<FMT_F16>(tile, sr, part, p);
        }
    };

    __syncthreads();
    for (int t0 = 0; t0 < total; t0 += ARES_DS4_ATTN_TILE) {
        const int nt = min(ARES_DS4_ATTN_TILE, total - t0);

        // ---- the cells of this tile: range entry, masks, and the K row of
        // each cell (K == V in DeepSeek-V4.1). A masked cell is staged as
        // zeros, scored as -inf and enters V with weight zero.
        if (tid < nt) {
            const uint32_t j = (uint32_t)(t0 + tid);
            const uint8_t* p = nullptr;
            if (n_ranges > 0) {
                int lo = 0, hi = n_ranges - 1;
                while (lo < hi) {
                    const int mid = (lo + hi + 1) >> 1;
                    if (rg[3 * mid + 2] <= j) {
                        lo = mid;
                    } else {
                        hi = mid - 1;
                    }
                }
                const uint32_t start = rg[3 * lo];
                const uint32_t end = rg[3 * lo + 1];
                const uint32_t before = rg[3 * lo + 2];
                if (j >= before && j < before + (end - start)) {
                    const uint32_t cell = start + (j - before);
                    if (cell >= cell_lo && cell <= cell_hi) {
                        const uint32_t tile = cell / cells_per_page;
                        const uint32_t ent = tile + 1 == it.swap_tile
                                                 ? it.swap_entry
                                                 : tables[it.table + tile];
                        const uint32_t cell_in_tile = cell % cells_per_page;
                        if (conv) {
                            const uint8_t* kp;
                            const uint8_t* vp;
                            conv_rows(
                                g, conv_pool, far_pool, far_map, far_blocks,
                                ent & ~ATTN_CONVERTED_BIT, cell_in_tile, (int)it.kv_head,
                                kp, vp);
                            p = kp;
                        } else {
                            const size_t slot =
                                (size_t)(ent & ~(ATTN_CONVERTED_BIT | ATTN_FAR_BIT));
                            p = exact_pool + slot * g.entry_e +
                                (size_t)it.kv_head * g.head_e +
                                (size_t)cell_in_tile * 2 * ARES_DS4_ATTN_D;
                        }
                    }
                }
            }
            rowp[tid] = p;
        }
        __syncthreads();

        // ---- one pass over the 16-cell subchunks: stage K, score and update
        // the online softmax, then accumulate the same rows as V. K == V in
        // DeepSeek-V4.1, so the staged tile serves both products and there is
        // no second stage. The online rescale order (base 2) is mathematically
        // the same as the tile-wide softmax but rounds in f32 per subchunk.
        for (int s0 = 0; s0 < nt; s0 += ARES_DS4_ATTN_STAGE) {
            const int ns = min(ARES_DS4_ATTN_STAGE, nt - s0);
            stage(s0, ns);
            __syncthreads();

            // Score the staged rows for this warp's head; lane r keeps the
            // score of local row r (ns <= 16, so at most one row per lane).
            float my_score = -INFINITY;
            for (int r = 0; r < ns; ++r) {
                const int row_tile = s0 + r;
                if (rowp[row_tile] == nullptr) continue;
                const uint4 a =
                    *reinterpret_cast<const uint4*>(tile + ares_ds4_attn_tile_offset(r, lane * 16));
                const uint4 b = *reinterpret_cast<const uint4*>(
                    tile + ares_ds4_attn_tile_offset(r, lane * 16 + 8));
                const uint16_t* pa = reinterpret_cast<const uint16_t*>(&a);
                const uint16_t* pb = reinterpret_cast<const uint16_t*>(&b);
                float s = 0.0f;
#pragma unroll
                for (int x = 0; x < 8; ++x) {
                    s = fmaf(qr[x], __half2float(__ushort_as_half(pa[x])), s);
                }
#pragma unroll
                for (int x = 0; x < 8; ++x) {
                    s = fmaf(qr[8 + x], __half2float(__ushort_as_half(pb[x])), s);
                }
                s = ares_warp_sum(s);
                if (lane == r) my_score = s * scale_log2;
            }

            // Online softmax (base 2) of this head over this subchunk.
            const float m_old = m_run[warp];
            const float m_sub = ares_ds4_attn_warp_max(my_score);
            const float m_new = fmaxf(m_old, m_sub);
            const bool empty = m_new == -INFINITY;
            const float p = (!empty && lane < ns) ? exp2f(my_score - m_new) : 0.0f;
            if (lane < ARES_DS4_ATTN_STAGE) sc[warp][lane] = p;
            const float s = ares_warp_sum(p);
            if (lane == 0) {
                const float ts = m_new == m_old
                                     ? 1.0f
                                     : (m_old == -INFINITY ? 0.0f : exp2f(m_old - m_new));
                tile_scale[warp] = ts;
                den_run[warp] = den_run[warp] * ts + s;
                m_run[warp] = m_new;
            }
            __syncthreads();

            // Rescale the accumulators of all heads and add this subchunk's V
            // from the tile still in shared memory.
#pragma unroll
            for (int h = 0; h < ARES_DS4_ATTN_HEADS_PER_BLOCK; ++h) {
                const float ts = tile_scale[h];
                o0[h] *= ts;
                o1[h] *= ts;
            }
            for (int r = 0; r < ns; ++r) {
                const uint32_t pr = *reinterpret_cast<const uint32_t*>(
                    tile + ares_ds4_attn_tile_offset(r, c));
                const float2 vv = __half22float2(*reinterpret_cast<const __half2*>(&pr));
#pragma unroll
                for (int h = 0; h < ARES_DS4_ATTN_HEADS_PER_BLOCK; ++h) {
                    const float w = sc[h][r];
                    o0[h] = fmaf(w, vv.x, o0[h]);
                    o1[h] = fmaf(w, vv.y, o1[h]);
                }
            }

            // The next subchunk overwrites the tile and scores, so wait for
            // the V pass. The final subchunk of a tile needs no barrier: the
            // V pass reads no rowp, and the next tile's metadata barrier orders
            // it before the next stage.
            if (s0 + ARES_DS4_ATTN_STAGE < nt) __syncthreads();
        }
    }

    // ---- the piece's normalized output in the original domain, and its log2
    // sum of exponentials. The staged tile's 16 KiB is reused for the 8x512
    // floats of this block's heads.
    __syncthreads();
    float* out_tile = reinterpret_cast<float*>(tile_store);
#pragma unroll
    for (int h = 0; h < ARES_DS4_ATTN_HEADS_PER_BLOCK; ++h) {
        const float den = den_run[h];
        const float inv = den > 0.0f ? 1.0f / den : 0.0f;
        out_tile[h * ARES_DS4_ATTN_D + c] = o0[h] * inv;
        out_tile[h * ARES_DS4_ATTN_D + c + 1] = o1[h] * inv;
    }
    __syncthreads();

    if (local < G) {
        const int hl = (int)it.kv_head * G + local;
        const uint32_t slot = ar.slot_base + it.slot;
        if (lane == 0) {
            const float den = den_run[warp];
            st_lse[(size_t)slot * Hq + hl] =
                den > 0.0f ? m_run[warp] + log2f(den) : -INFINITY;
        }
        float* dst = st_acc + ((size_t)slot * Hq + hl) * ARES_DS4_ATTN_D;
#pragma unroll
        for (int gi = 0; gi < ARES_DS4_ATTN_D / 32; ++gi) {
            float x = out_tile[warp * ARES_DS4_ATTN_D + gi * 32 + lane];
            if (unrotate) x = rotate32(x, lane);
            dst[gi * 32 + lane] = x;
        }
    }
}

// Merges the partial states of each row and adds the learned attention sink.
// Grid: (n_rows, n_head, 1), block 256, no shared memory.
//
// `rows[row].slot_base + i` for `i < rows[row].n_slots` names the states;
// `st_acc[(slot * n_head + h) * dim]`, `st_lse[slot * n_head + h]` (base 2);
// `sinks[h]` is scaled by log2(e). Rows with zero slots are left untouched.
// The output `out[(row * n_head + h) * dim]` is in the original domain; call
// `ares_ds4_attn_finish` for inverse RoPE + `fp8_round(32)`.
extern "C" __global__ void __launch_bounds__(ARES_DS4_ATTN_THREADS) ares_ds4_attn_merge(
    const AttnRow* rows, const float* st_acc, const float* st_lse, const float* sinks,
    uint32_t n_rows, uint32_t n_head, uint32_t dim, float* out) {
    const uint32_t row = blockIdx.x;
    const uint32_t h = blockIdx.y;
    if (row >= n_rows || h >= n_head || dim == 0) return;
    const AttnRow r = rows[row];
    if (r.n_slots == 0) return;
    const float sink_log2 = sinks[h] * ARES_DS4_LOG2_E;
    float m = sink_log2;
    for (uint32_t i = 0; i < r.n_slots; ++i) {
        const uint32_t slot = r.slot_base + i;
        m = fmaxf(m, st_lse[(size_t)slot * n_head + h]);
    }
    const bool empty = m == -INFINITY;
    const float wsink = empty ? 0.0f : exp2f(sink_log2 - m);
    for (uint32_t e = threadIdx.x; e < dim; e += blockDim.x) {
        float x = 0.0f;
        if (!empty) {
            float acc = 0.0f;
            float den = wsink;
            for (uint32_t i = 0; i < r.n_slots; ++i) {
                const uint32_t slot = r.slot_base + i;
                const float lse = st_lse[(size_t)slot * n_head + h];
                const float w = exp2f(lse - m);
                den += w;
                acc = fmaf(w, st_acc[((size_t)slot * n_head + h) * dim + e], acc);
            }
            if (den > 0.0f) x = acc / den;
        }
        out[((size_t)row * n_head + h) * dim + e] = x;
    }
}

// Software E4M3 round of `e4m3_round` in the reference (ties to even,
// saturating at +-448, subnormals of 2^-9). The value is f32; the arithmetic
// is f64 as in the reference.
static __device__ __forceinline__ float ares_ds4_attn_e4m3_round(float x) {
    const double xd = fmin(fmax((double)x, -448.0), 448.0);
    if (xd == 0.0) return (float)xd;
    const double sign = xd < 0.0 ? -1.0 : 1.0;
    const double a = fabs(xd);
    if (a < 0.015625) {
        double q = rint(a * 512.0);
        q = fmin(fmax(q, 0.0), 8.0);
        return (float)(sign * q * 0.001953125);
    }
    int exp = (int)floor(log2(a));
    const double scaled = a * exp2((double)(3 - exp));
    int m = (int)rint(scaled);
    if (m == 16) {
        exp += 1;
        m = 8;
    }
    if (exp > 8) return (float)(sign * 448.0);
    if (exp == 8 && m > 14) m = 14;
    const double value = (double)m / 8.0 * exp2((double)exp);
    return (float)(sign * value);
}

// The reference finish of the attention output: inverse RoPE of the last 64
// values of each head (the frequencies are the layer's `rope_dim / 2` f64
// frequencies, forward at `positions[row]` with the sign negated), then
// `fp8_round(32)` over the head's 512 values. Grid (n_rows, n_head, 1), block
// 256, no shared memory. The table is shared by `finish_f32` in the ds4 module
// when that kernel is present; this one is self-contained for tests.
extern "C" __global__ void __launch_bounds__(ARES_DS4_ATTN_THREADS) ares_ds4_attn_finish(
    float* out, const uint32_t* positions, const double* freqs, uint32_t n_rows, uint32_t n_head,
    uint32_t dim) {
    const uint32_t row = blockIdx.x;
    const uint32_t h = blockIdx.y;
    if (row >= n_rows || h >= n_head || dim != ARES_DS4_ATTN_D) return;
    float* v = out + ((size_t)row * n_head + h) * ARES_DS4_ATTN_D;
    const uint32_t pos = positions[row];

    if (threadIdx.x < 32) {
        const int i = (int)threadIdx.x;
        const double angle = (double)pos * freqs[i] * -1.0;
        double s, c;
        sincos(angle, &s, &c);
        const int at = (int)dim - 64 + 2 * i;
        const double x0 = (double)v[at];
        const double x1 = (double)v[at + 1];
        v[at] = (float)(x0 * c - x1 * s);
        v[at + 1] = (float)(x0 * s + x1 * c);
    }
    __syncthreads();

    const int lane = (int)threadIdx.x & 31;
    const int warp = (int)threadIdx.x >> 5;
    const int nwarps = (int)(blockDim.x >> 5);
    const int groups = (int)dim / 32;
    for (int grp = warp; grp < groups; grp += nwarps) {
        const int at = grp * 32 + lane;
        double amax = fabs((double)v[at]);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            amax = fmax(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        }
        amax = fmax(amax, 1e-4);
        const double scale = exp2(ceil(log2(amax / 448.0)));
        const double q = fmin(fmax((double)v[at] / scale, -448.0), 448.0);
        const float rounded = ares_ds4_attn_e4m3_round((float)q);
        v[at] = (float)((double)rounded * scale);
    }
}

// SwiGLU of the shared expert with the layer's clamp, quantized for the down
// product: y = silu(min(gate, lim)) * clamp(up, -lim, lim) over n_values (a
// multiple of 32) in the layout of ares_quantize_act. Grid
// ceil(n_values / 4 / 256), 256 threads.
ARES_KERNEL ares_ds4_swiglu_clamp_quant(const float* gate, const float* up, float lim, int8_t* q,
                                        uint32_t n_values) {
    const size_t chunk = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const bool live = chunk < (n_values >> 2);
    float4 y = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (live) {
        const float4 g = reinterpret_cast<const float4*>(gate)[chunk];
        const float4 u = reinterpret_cast<const float4*>(up)[chunk];
        y = make_float4(ares_ds4_swiglu_exact(g.x, u.x, lim), ares_ds4_swiglu_exact(g.y, u.y, lim),
                        ares_ds4_swiglu_exact(g.z, u.z, lim), ares_ds4_swiglu_exact(g.w, u.w, lim));
    }
    ares_quant_chunk(y, live, chunk, q, n_values);
}

// SwiGLU of the shared expert with the layer's clamp as f16 activations: y =
// silu(min(gate, lim)) * clamp(up, -lim, lim) for n_rows rows of n_in values (a
// multiple of 32), in the layout of ares_swiglu_f16. Grid n_rows, one block
// per row.
ARES_KERNEL ares_ds4_swiglu_clamp_f16(const float* gate, const float* up_in, float lim, __half* out,
                                      uint32_t n_rows, uint32_t n_in) {
    __shared__ float partial[32];
    const uint32_t row = blockIdx.x;
    const uint32_t chunks = n_in >> 2;
    const float4* g = reinterpret_cast<const float4*>(gate + static_cast<size_t>(row) * n_in);
    const float4* u = reinterpret_cast<const float4*>(up_in + static_cast<size_t>(row) * n_in);
    float4 y[ARES_SWIGLU_F16_RESIDENT];
    float m = 0.0f;
#pragma unroll
    for (int k = 0; k < ARES_SWIGLU_F16_RESIDENT; k++) {
        const uint32_t c = threadIdx.x + k * blockDim.x;
        y[k] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (c < chunks) {
            const float4 gg = g[c];
            const float4 uu = u[c];
            y[k] = make_float4(ares_swiglu_clamped(gg.x, uu.x, lim), ares_swiglu_clamped(gg.y, uu.y, lim),
                               ares_swiglu_clamped(gg.z, uu.z, lim), ares_swiglu_clamped(gg.w, uu.w, lim));
        }
        m = fmaxf(m, ares_f16_act_max4(y[k]));
    }
    m = ares_f16_act_block_max(m, partial);
    float down, up;
    ares_f16_act_scale(m, &down, &up);
    __half* dst = out + static_cast<size_t>(row) * ares_f16_act_pitch(n_in);
#pragma unroll
    for (int k = 0; k < ARES_SWIGLU_F16_RESIDENT; k++) {
        const uint32_t c = threadIdx.x + k * blockDim.x;
        if (c < chunks) {
            ares_f16_act_store(dst, c, y[k], down);
        }
    }
    if (threadIdx.x == 0) {
        ares_f16_act_factors(out, n_in, n_rows)[row] = up;
    }
}

// Engram kernels of DeepSeek-V4.1: the IQ4_NL table rows decoded to f32
// rounded to bf16, and the per-stream gate and value update of the residual.
//
// The formulas follow `crates/model/src/deepseek41/reference/mod.rs`
// (`apply_engram`, `engram_hash_rows`) and `reference/ops.rs` (`bf16_round`).
// The IQ4_NL decoder is the shared one of `weight_value.cuh` (the same
// `ares_kvalues_iq4nl` table as `ares_quant`).

// The most bytes of one IQ4_NL row staged in shared memory: 256 values = 8
// blocks of 18 bytes = 144 bytes, the real Engram row.
#define ARES_DS4_ENGRAM_MAX_ROW_BYTES 144

// The values of one thread of a 256-thread block for a row of 5120 values
// (the model's `n_embd`), kept in registers between the sums and the update.
#define ARES_DS4_ENGRAM_RESIDENT 20

// `staged` holds `rows` IQ4_NL rows, each `row_dim` values in `row_bytes`
// bytes (`row_dim = 256`, `row_bytes = 144`), row after row. Row `r` is one
// hash column of one token (`r = token * cols + column`, with
// `cols = (ngram_size - 1) * heads_per_ngram`), staged by the host in the
// order `engram_hash_rows` returns the hashes. The output row
// `out[r * row_dim + e]` is `bf16_round(d * kvalues[nibble])`, so the rows of
// one token are the `cols * row_dim` input values of `engram_kv`.
//
// Grid rows, 256 threads, one shared row buffer of at most 144 bytes.
ARES_KERNEL ares_ds4_engram_dequant(const uint8_t* staged, uint32_t rows, uint32_t row_bytes,
                                    uint32_t row_dim, uint32_t ty, float* out) {
    __shared__ __align__(16) uint8_t sh[ARES_DS4_ENGRAM_MAX_ROW_BYTES];
    const uint32_t r = blockIdx.x;
    if (r >= rows) return;
    const uint8_t* row = staged + uint64_t(r) * row_bytes;
    for (uint32_t b = threadIdx.x; b < row_bytes; b += blockDim.x) {
        sh[b] = row[b];
    }
    __syncthreads();
    float* dst = out + uint64_t(r) * row_dim;
    for (uint32_t e = threadIdx.x; e < row_dim; e += blockDim.x) {
        const float v = ares_embed_value(sh, ty, e);
        dst[e] = ares_ds4_bf16_round(v);
    }
}

static __device__ __forceinline__ double ares_ds4_warp_sum_f64(double v) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, offset);
    }
    return v;
}

static __device__ __forceinline__ double ares_ds4_block_sum_f64(double v, double* partial) {
    v = ares_ds4_warp_sum_f64(v);
    const uint32_t lane = threadIdx.x & 31;
    if (lane == 0) {
        partial[threadIdx.x >> 5] = v;
    }
    __syncthreads();
    const uint32_t n_warps = blockDim.x >> 5;
    return ares_ds4_warp_sum_f64(lane < n_warps ? partial[lane] : 0.0);
}

// Applies the Engram gate and value update of every stream of every token, in
// place. `h` is `[rows][hc][dim]` f32; `kv` is `[rows][hc + 1][dim]` f32, the
// `engram_kv @ gathered` product of each token with the keys in streams
// `0..hc` and the shared value in stream `hc`; `w` is `[hc][dim]` f32
// (`engram_gate.weight`, stream-major). For each row `t` and stream `s`:
//
//   sh  = sum_d h[s][d]^2
//   sk  = sum_d kv[s][d]^2
//   sd  = sum_d h[s][d] * w[s][d] * kv[s][d]       (the sums in f64)
//   dot = sd * (1 / sqrt(sh / dim + eps))
//            * (1 / sqrt(sk / dim + eps)) / sqrt(dim)
//   gate = sigmoid(copysign(sqrt(max(abs(dot), 1e-6)), dot))
//   h[s][d] += gate * kv[hc][d]
//
// `gate` is rounded to f32 before the update, as the reference does. Grid
// `(hc, rows)`, 256 threads, shared 32 doubles (256 B).
ARES_KERNEL ares_ds4_engram_gate(float* h, const float* kv, const float* w, uint32_t hc,
                                 uint32_t dim, uint32_t rows, float eps) {
    __shared__ double partial[32];
    const uint32_t s = blockIdx.x;
    const uint32_t t = blockIdx.y;
    if (s >= hc || t >= rows) return;
    const uint64_t hbase = (uint64_t(t) * hc + s) * dim;
    const uint64_t kvbase = uint64_t(t) * (hc + 1) * dim;
    const uint64_t kbase = kvbase + uint64_t(s) * dim;
    const uint64_t vbase = kvbase + uint64_t(hc) * dim;
    const uint64_t wbase = uint64_t(s) * dim;
    const bool cached = dim <= blockDim.x * ARES_DS4_ENGRAM_RESIDENT;
    float hv[ARES_DS4_ENGRAM_RESIDENT];
    double sh = 0.0;
    double sk = 0.0;
    double sd = 0.0;
    uint32_t j = 0;
    for (uint32_t e = threadIdx.x; e < dim; e += blockDim.x, ++j) {
        const float he = h[hbase + e];
        const float ke = kv[kbase + e];
        const float we = w[wbase + e];
        if (cached) hv[j] = he;
        sh += static_cast<double>(he) * static_cast<double>(he);
        sk += static_cast<double>(ke) * static_cast<double>(ke);
        sd += static_cast<double>(he) * static_cast<double>(we) * static_cast<double>(ke);
    }
    sh = ares_ds4_block_sum_f64(sh, partial);
    __syncthreads();
    sk = ares_ds4_block_sum_f64(sk, partial);
    __syncthreads();
    sd = ares_ds4_block_sum_f64(sd, partial);
    const double width = static_cast<double>(dim);
    const double rms_h = 1.0 / sqrt(sh / width + static_cast<double>(eps));
    const double rms_k = 1.0 / sqrt(sk / width + static_cast<double>(eps));
    double dot = sd * (rms_h * rms_k);
    dot *= 1.0 / sqrt(width);
    const double signed_dot = copysign(sqrt(fmax(fabs(dot), 1e-6)), dot);
    const float gate = static_cast<float>(1.0 / (1.0 + exp(-signed_dot)));
    const double g = static_cast<double>(gate);
    j = 0;
    for (uint32_t e = threadIdx.x; e < dim; e += blockDim.x, ++j) {
        const double old =
            cached ? static_cast<double>(hv[j]) : static_cast<double>(h[hbase + e]);
        const double value = static_cast<double>(kv[vbase + e]);
        h[hbase + e] = static_cast<float>(old + g * value);
    }
}

// --- Accurate runtime kernels ----------------------------------------------

ARES_KERNEL ares_ds4_rope_table_f64(const int32_t* positions, double2* table, uint32_t rot,
                                    uint32_t rows, const double* freqs) {
    const uint32_t row = blockIdx.x;
    if (row >= rows || rot == 0 || (rot & 1u) != 0) return;
    const uint32_t half = rot >> 1;
    const double position = static_cast<double>(positions[row]);
    for (uint32_t p = threadIdx.x; p < half; p += blockDim.x) {
        double s, c;
        sincos(position * freqs[p], &s, &c);
        table[static_cast<size_t>(row) * half + p] = make_double2(c, s);
    }
}

ARES_KERNEL ares_ds4_finish_exact(float* x, uint32_t n_vec, uint32_t len, uint64_t stride,
                                  const float* weight, float eps, uint32_t rope_dim,
                                  uint32_t vectors_per_position, const double2* rope,
                                  uint32_t inverse, uint32_t quant, float* dst,
                                  uint64_t dst_stride) {
    __shared__ float partial[32];
    const uint32_t v = blockIdx.x;
    const uint32_t block = blockDim.x;
    if (v >= n_vec) return;
    float r[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const uint32_t e = threadIdx.x + static_cast<uint32_t>(j) * block;
        r[j] = e < len ? x[static_cast<size_t>(v) * stride + e] : 0.0f;
    }
    if (weight != nullptr) {
        float sum_squares = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint32_t e = threadIdx.x + static_cast<uint32_t>(j) * block;
            if (e < len) {
                sum_squares = fmaf(r[j], r[j], sum_squares);
            }
        }
        sum_squares = ares_block_sum(sum_squares, partial);
        const float inv = rsqrtf(sum_squares / static_cast<float>(len) + eps);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint32_t e = threadIdx.x + static_cast<uint32_t>(j) * block;
            if (e < len) {
                r[j] = r[j] * inv * weight[e];
            }
        }
    }
    if (rope_dim != 0 && rope_dim <= len && rope != nullptr) {
        const uint32_t start = len - rope_dim;
        const uint32_t half = rope_dim >> 1;
        const double2* row_table =
            rope + static_cast<size_t>(v / vectors_per_position) * half;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint32_t e = threadIdx.x + static_cast<uint32_t>(j) * block;
            const float value = r[j];
            const float other = __shfl_xor_sync(0xffffffffu, value, 1);
            if (e < len && e >= start) {
                const uint32_t pair = (e - start) >> 1;
                const double2 cs = row_table[pair];
                const float c = static_cast<float>(cs.x);
                const float s = static_cast<float>(inverse ? -cs.y : cs.y);
                const float x0 = (threadIdx.x & 1u) ? other : value;
                const float x1 = (threadIdx.x & 1u) ? value : other;
                r[j] = (threadIdx.x & 1u) ? fmaf(x0, s, x1 * c) : fmaf(x0, c, -x1 * s);
            }
        }
    }
    if (quant == 1) {
        const float inv_448 = 1.0f / 448.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint32_t e = threadIdx.x + static_cast<uint32_t>(j) * block;
            float amax = warp_max32(fabsf(r[j]));
            if (amax < 1e-4f) amax = 1e-4f;
            const float scale = ares_ds4_pow2_ceil_f32(amax * inv_448);
            if (e < len) r[j] = ares_ds4_fp8_value_f32(r[j], scale);
        }
    } else if (quant == 2) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint32_t e = threadIdx.x + static_cast<uint32_t>(j) * block;
            float amax_f = fabsf(r[j]);
#pragma unroll
            for (int offset = 8; offset > 0; offset >>= 1) {
                amax_f = fmaxf(amax_f, __shfl_xor_sync(0xffffffffu, amax_f, offset));
            }
            double amax = static_cast<double>(amax_f);
            const double floor_amax = 6.0 * ares_ds4_pow2(-9);
            if (amax < floor_amax) amax = floor_amax;
            const double scale = static_cast<double>(
                ares_ds4_e4m3_round_f32(static_cast<float>(amax / 6.0)));
            if (e < len) r[j] = ares_ds4_fp4_value(r[j], scale);
        }
    } else if (quant == 3) {
        const float min_scale = ares_ds4_pow2_f32(-126);
        const float floor_amax = 6.0f * min_scale;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint32_t e = threadIdx.x + static_cast<uint32_t>(j) * block;
            float amax = warp_max32(fabsf(r[j]));
            if (amax < floor_amax) amax = floor_amax;
            const float scale = ares_ds4_pow2_ceil_f32(fmaxf(amax / 6.0f, min_scale));
            if (e < len) r[j] = ares_ds4_fp4_value_f32(r[j], scale);
        }
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const uint32_t e = threadIdx.x + static_cast<uint32_t>(j) * block;
        if (e < len) {
            const float value = r[j];
            if (dst != nullptr) {
                dst[static_cast<size_t>(v) * dst_stride + e] = value;
            } else {
                x[static_cast<size_t>(v) * stride + e] = value;
            }
        }
    }
}

// Exact attention of one row of 64 query heads over the sliding window and the
// selected compressed cells, all in double and cast once to f32. Scores are
// computed one warp per cell (16 values per lane, coalesced across the warp)
// and reduced once per cell; the value loop keeps the original per-column
// accumulation order.
static __device__ __forceinline__ double ares_ds4_half_to_double(const __half h) {
    double d;
    asm("cvt.f64.f16 %0, %1;" : "=d"(d) : "h"(__half_as_ushort(h)));
    return d;
}

ARES_KERNEL ares_ds4_attn_exact(const float* q, const float* sinks, const uint8_t* win_pool,
                                uint32_t pos, uint32_t win_cap, uint32_t win_rows,
                                const uint8_t* comp_pool, const uint32_t* page_table,
                                uint32_t table_base, uint32_t cells_per_page, uint32_t entry_bytes,
                                uint32_t row_bytes, const uint32_t* cells, uint32_t n_cells,
                                float* out) {
    extern __shared__ double scores[];
    __shared__ double warp_max[8];
    __shared__ double warp_part[8];
    __shared__ double sh_den;
    const int head = blockIdx.x;
    if (head >= 64) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    const uint32_t nwarps = blockDim.x >> 5;
    const double scale = 1.0 / sqrt(512.0);
    const __half* (*unused_fn)(uint32_t) = nullptr;
    (void)unused_fn;
    auto cell_row = [&](uint32_t t) -> const __half* {
        if (t < win_rows) {
            const uint32_t p = pos + 1u - win_rows + t;
            const uint32_t ring = p % win_cap;
            return reinterpret_cast<const __half*>(
                win_pool + static_cast<size_t>(ring) * row_bytes);
        }
        const uint32_t cell = cells[t - win_rows];
        const uint32_t entry = page_table[static_cast<size_t>(table_base) +
                                          static_cast<size_t>(cell / cells_per_page)];
        const uint32_t slot = entry & 0x7fffffffu;
        return reinterpret_cast<const __half*>(
            comp_pool + static_cast<size_t>(slot) * entry_bytes +
            static_cast<size_t>(cell % cells_per_page) * row_bytes);
    };
    const uint32_t total = win_rows + n_cells;
    // The query values this lane needs when a warp scores a whole cell.
    double qv[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const uint32_t d = lane + 32u * static_cast<uint32_t>(j);
        qv[j] = static_cast<double>(q[static_cast<size_t>(head) * 512 + d]);
    }
    double max_w = -INFINITY;
    for (uint32_t t = warp; t < total; t += nwarps) {
        const __half* row = cell_row(t);
        double part0 = 0.0;
        double part1 = 0.0;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const uint32_t d = lane + 32u * static_cast<uint32_t>(j);
            const double x = ares_ds4_half_to_double(row[d]);
            if (j & 1) {
                part1 += qv[j] * x;
            } else {
                part0 += qv[j] * x;
            }
        }
        double part = ares_ds4_warp_sum_d(part0 + part1);
        if (lane == 0u) {
            const double s = part * scale;
            scores[t] = s;
            if (s > max_w) max_w = s;
        }
    }
    if (lane == 0u) warp_max[warp] = max_w;
    __syncthreads();
    double m = -INFINITY;
    for (uint32_t w = 0; w < nwarps; ++w) m = fmax(m, warp_max[w]);
    const double sink = static_cast<double>(sinks[head]);
    m = fmax(m, fmax(sink, -1e30));
    double sum_p = 0.0;
    for (uint32_t i = tid; i < total; i += blockDim.x) {
        const double p = exp(scores[i] - m);
        scores[i] = p;
        sum_p += p;
    }
    sum_p = ares_ds4_warp_sum_d(sum_p);
    if (lane == 0u) warp_part[warp] = sum_p;
    __syncthreads();
    if (tid == 0u) {
        double den = exp(sink - m);
        for (uint32_t w = 0; w < nwarps; ++w) den += warp_part[w];
        sh_den = den;
    }
    __syncthreads();
    const double den = sh_den;
    double acc[4] = {0.0, 0.0, 0.0, 0.0};
    for (uint32_t t = 0; t < total; ++t) {
        const double p = scores[t];
        const __half* row = cell_row(t);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t d = tid + 128u * static_cast<uint32_t>(j);
            acc[j] += p * ares_ds4_half_to_double(row[d]);
        }
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint32_t d = tid + 128u * static_cast<uint32_t>(j);
        out[static_cast<size_t>(head) * 512 + d] = static_cast<float>(acc[j] / den);
    }
}

// Release compute: the exact kernel above with f32 scores, softmax and V
// accumulation instead of f64. It reads the same converted f16 window entry
// and selected compressed cells with the same indexing and adds the learned
// sink; the f64 inverse RoPE and fp8 finish stay in `ares_ds4_finish_exact`.
// Grid 64 blocks (one per head), 256 threads (8 warps); dynamic shared memory
// is `total` f32 scores.
ARES_KERNEL ares_ds4_attn_f32(const float* q, const float* sinks, const uint8_t* win_pool,
                              uint32_t pos, uint32_t win_cap, uint32_t win_rows,
                              const uint8_t* comp_pool, const uint32_t* page_table,
                              uint32_t table_base, uint32_t cells_per_page, uint32_t entry_bytes,
                              uint32_t row_bytes, const uint32_t* cells, uint32_t n_cells,
                              float* out) {
    extern __shared__ float scores_f32[];
    __shared__ float warp_max[8];
    __shared__ float warp_part[8];
    __shared__ float sh_den;
    __shared__ float sh_v0[8][256];
    __shared__ float sh_v1[8][256];
    const int head = blockIdx.x;
    if (head >= 64) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    const uint32_t nwarps = blockDim.x >> 5;
    const float scale = 1.0f / sqrtf(512.0f);
    const float log2e = 1.4426950408889634f;
    const uint32_t win_base = pos + 1u - win_rows;
    auto win_row = [&](uint32_t t) -> const __half* {
        const uint32_t ring = (win_base + t) % win_cap;
        return reinterpret_cast<const __half*>(win_pool + static_cast<size_t>(ring) * row_bytes);
    };
    auto comp_row = [&](uint32_t ci) -> const __half* {
        const uint32_t cell = cells[ci];
        const uint32_t entry = page_table[static_cast<size_t>(table_base) +
                                          static_cast<size_t>(cell / cells_per_page)];
        const uint32_t slot = entry & 0x7fffffffu;
        return reinterpret_cast<const __half*>(
            comp_pool + static_cast<size_t>(slot) * entry_bytes +
            static_cast<size_t>(cell % cells_per_page) * row_bytes);
    };
    const uint32_t total = win_rows + n_cells;
    const bool aligned4 = (reinterpret_cast<uintptr_t>(q) & 7u) == 0u &&
                          (reinterpret_cast<uintptr_t>(win_pool) & 3u) == 0u &&
                          (reinterpret_cast<uintptr_t>(comp_pool) & 3u) == 0u &&
                          (row_bytes & 3u) == 0u && (entry_bytes & 3u) == 0u;
    float max_w = -INFINITY;
    if (aligned4) {
        const float2* q2 = reinterpret_cast<const float2*>(q + static_cast<size_t>(head) * 512);
        float2 qv2[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            qv2[j] = q2[lane + 32u * static_cast<uint32_t>(j)];
        }
        for (uint32_t t = warp; t < win_rows; t += nwarps) {
            const __half2* row2 = reinterpret_cast<const __half2*>(win_row(t));
            float part0 = 0.0f;
            float part1 = 0.0f;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float2 x2 = __half22float2(row2[lane + 32u * static_cast<uint32_t>(j)]);
                part0 = fmaf(qv2[j].x, x2.x, part0);
                part1 = fmaf(qv2[j].y, x2.y, part1);
            }
            const float part = ares_warp_sum(part0 + part1);
            if (lane == 0u) {
                const float s = part * scale;
                scores_f32[t] = s;
                if (s > max_w) max_w = s;
            }
        }
        for (uint32_t ci = warp; ci < n_cells; ci += nwarps) {
            const __half2* row2 = reinterpret_cast<const __half2*>(comp_row(ci));
            float part0 = 0.0f;
            float part1 = 0.0f;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float2 x2 = __half22float2(row2[lane + 32u * static_cast<uint32_t>(j)]);
                part0 = fmaf(qv2[j].x, x2.x, part0);
                part1 = fmaf(qv2[j].y, x2.y, part1);
            }
            const float part = ares_warp_sum(part0 + part1);
            if (lane == 0u) {
                const float s = part * scale;
                scores_f32[win_rows + ci] = s;
                if (s > max_w) max_w = s;
            }
        }
    } else {
        float qv[16];
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const uint32_t d = lane + 32u * static_cast<uint32_t>(j);
            qv[j] = q[static_cast<size_t>(head) * 512 + d];
        }
        for (uint32_t t = warp; t < win_rows; t += nwarps) {
            const __half* row = win_row(t);
            float part0 = 0.0f;
            float part1 = 0.0f;
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                const uint32_t d = lane + 32u * static_cast<uint32_t>(j);
                const float x = __half2float(row[d]);
                if (j & 1) {
                    part1 = fmaf(qv[j], x, part1);
                } else {
                    part0 = fmaf(qv[j], x, part0);
                }
            }
            const float part = ares_warp_sum(part0 + part1);
            if (lane == 0u) {
                const float s = part * scale;
                scores_f32[t] = s;
                if (s > max_w) max_w = s;
            }
        }
        for (uint32_t ci = warp; ci < n_cells; ci += nwarps) {
            const __half* row = comp_row(ci);
            float part0 = 0.0f;
            float part1 = 0.0f;
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                const uint32_t d = lane + 32u * static_cast<uint32_t>(j);
                const float x = __half2float(row[d]);
                if (j & 1) {
                    part1 = fmaf(qv[j], x, part1);
                } else {
                    part0 = fmaf(qv[j], x, part0);
                }
            }
            const float part = ares_warp_sum(part0 + part1);
            if (lane == 0u) {
                const float s = part * scale;
                scores_f32[win_rows + ci] = s;
                if (s > max_w) max_w = s;
            }
        }
    }
    if (lane == 0u) warp_max[warp] = max_w;
    __syncthreads();
    float m = -INFINITY;
    for (uint32_t w = 0; w < nwarps; ++w) m = fmaxf(m, warp_max[w]);
    const float sink = sinks[head];
    m = fmaxf(m, fmaxf(sink, -1e30f));
    float sum_p = 0.0f;
    for (uint32_t i = tid; i < total; i += blockDim.x) {
        const float p = exp2f((scores_f32[i] - m) * log2e);
        scores_f32[i] = p;
        sum_p += p;
    }
    sum_p = ares_warp_sum(sum_p);
    if (lane == 0u) warp_part[warp] = sum_p;
    __syncthreads();
    if (tid == 0u) {
        float den = exp2f((sink - m) * log2e);
        for (uint32_t w = 0; w < nwarps; ++w) den += warp_part[w];
        sh_den = den;
    }
    __syncthreads();
    const float inv_den = 1.0f / sh_den;
    if (aligned4) {
        float acc0[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        float acc1[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        for (uint32_t t = warp; t < win_rows; t += nwarps) {
            const float p = scores_f32[t];
            const __half2* row2 = reinterpret_cast<const __half2*>(win_row(t));
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float2 x2 = __half22float2(row2[lane + 32u * static_cast<uint32_t>(j)]);
                acc0[j] = fmaf(p, x2.x, acc0[j]);
                acc1[j] = fmaf(p, x2.y, acc1[j]);
            }
        }
        for (uint32_t ci = warp; ci < n_cells; ci += nwarps) {
            const float p = scores_f32[win_rows + ci];
            const __half2* row2 = reinterpret_cast<const __half2*>(comp_row(ci));
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float2 x2 = __half22float2(row2[lane + 32u * static_cast<uint32_t>(j)]);
                acc0[j] = fmaf(p, x2.x, acc0[j]);
                acc1[j] = fmaf(p, x2.y, acc1[j]);
            }
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint32_t d2 = lane + 32u * static_cast<uint32_t>(j);
            sh_v0[warp][d2] = acc0[j];
            sh_v1[warp][d2] = acc1[j];
        }
        __syncthreads();
        float s0 = 0.0f;
        float s1 = 0.0f;
        for (uint32_t w = 0; w < nwarps; ++w) {
            s0 += sh_v0[w][tid];
            s1 += sh_v1[w][tid];
        }
        const size_t at = static_cast<size_t>(head) * 512 + static_cast<size_t>(tid) * 2u;
        out[at] = s0 * inv_den;
        out[at + 1u] = s1 * inv_den;
    } else {
        float acc[2] = {0.0f, 0.0f};
        for (uint32_t t = 0; t < win_rows; ++t) {
            const float p = scores_f32[t];
            const __half* row = win_row(t);
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const uint32_t d = tid + 256u * static_cast<uint32_t>(j);
                acc[j] = fmaf(p, __half2float(row[d]), acc[j]);
            }
        }
        for (uint32_t ci = 0; ci < n_cells; ++ci) {
            const float p = scores_f32[win_rows + ci];
            const __half* row = comp_row(ci);
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const uint32_t d = tid + 256u * static_cast<uint32_t>(j);
                acc[j] = fmaf(p, __half2float(row[d]), acc[j]);
            }
        }
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const uint32_t d = tid + 256u * static_cast<uint32_t>(j);
            out[static_cast<size_t>(head) * 512 + d] = acc[j] * inv_den;
        }
    }
}

// Grouped attention output projection of one row: `groups` independent
// products `y[g * n_out + r] = W_g[r] . x_g` of `n_in` values (`W_g` starts at
// `g * n_out` rows of the base matrix, `x_g` is activation row `g` of the
// prepared batch the host quantized in one `quantize_activations` call). Every
// tile of output rows is computed by `ares_mmvq_tile`/`ares_mmvf_tile` with
// `n_batch = 1`, so each output has the bits of the separate per-group
// `Kernels::matvec` launch. Grid: all tiles of all groups (or a walking grid
// for a type with a large codebook).
#define ARES_DS4_OUTPUT_A_TILE_ROWS (ARES_MMVQ_WARPS * ARES_MMVQ_ROWS)

template <class T>
static __device__ __forceinline__ void ares_ds4_output_a_grouped_quant(
    const uint8_t* __restrict__ w, const int8_t* __restrict__ act, float* __restrict__ y,
    uint32_t n_in, uint32_t n_out, uint32_t groups) {
    __shared__ __align__(16) uint8_t smem[T::SMEM_BYTES > 0 ? T::SMEM_BYTES : 1];
    if (T::SMEM_BYTES > 0) {
        T::init(smem, threadIdx.x, ARES_MMVQ_WARPS * 32);
        __syncthreads();
    }
    const uint32_t tiles_per_group =
        (n_out + ARES_DS4_OUTPUT_A_TILE_ROWS - 1) / ARES_DS4_OUTPUT_A_TILE_ROWS;
    const uint32_t total_tiles = groups * tiles_per_group;
    const size_t row_bytes = static_cast<size_t>(n_in / T::BLOCK_VALUES) * T::BLOCK_BYTES;
    const size_t group_weight_bytes = static_cast<size_t>(n_out) * row_bytes;
    const uint32_t groups_per_row = n_in >> 5;
    const float2* ad_base = reinterpret_cast<const float2*>(
        act + ares_act_ds_offset(static_cast<size_t>(groups) * n_in));
    for (uint32_t tile_all = blockIdx.x; tile_all < total_tiles; tile_all += gridDim.x) {
        const uint32_t g = tile_all / tiles_per_group;
        const uint32_t tile = tile_all % tiles_per_group;
        const uint8_t* wg = w + static_cast<size_t>(g) * group_weight_bytes;
        const int8_t* aq = act + static_cast<size_t>(g) * n_in;
        const float2* ad = ad_base + static_cast<size_t>(g) * groups_per_row;
        float* yg = y + static_cast<size_t>(g) * n_out;
        ares_mmvq_tile<T, ARES_MMVQ_WARPS, ARES_MMVQ_ROWS>(
            wg, aq, ad, yg, n_in, n_out, 1, tile, smem, nullptr);
    }
}

template <class T>
static __device__ __forceinline__ void ares_ds4_output_a_grouped_float(
    const uint8_t* __restrict__ w, const int8_t* __restrict__ act, float* __restrict__ y,
    uint32_t n_in, uint32_t n_out, uint32_t groups) {
    const uint32_t tiles_per_group =
        (n_out + ARES_DS4_OUTPUT_A_TILE_ROWS - 1) / ARES_DS4_OUTPUT_A_TILE_ROWS;
    const uint32_t total_tiles = groups * tiles_per_group;
    const size_t row_bytes = static_cast<size_t>(n_in) * T::ELEM_BYTES;
    const size_t group_weight_bytes = static_cast<size_t>(n_out) * row_bytes;
    const float* x_base = reinterpret_cast<const float*>(
        act + ares_act_x_offset(static_cast<size_t>(groups) * n_in));
    for (uint32_t tile_all = blockIdx.x; tile_all < total_tiles; tile_all += gridDim.x) {
        const uint32_t g = tile_all / tiles_per_group;
        const uint32_t tile = tile_all % tiles_per_group;
        const uint8_t* wg = w + static_cast<size_t>(g) * group_weight_bytes;
        const float* xg = x_base + static_cast<size_t>(g) * n_in;
        float* yg = y + static_cast<size_t>(g) * n_out;
        ares_mmvf_tile<T, ARES_MMVQ_WARPS, ARES_MMVQ_ROWS>(
            wg, xg, yg, n_in, n_out, 1, tile, nullptr);
    }
}

#define ARES_DS4_OUTPUT_A_GROUPED_KERNEL(NAME, T)                                              \
    extern "C" __global__ void __launch_bounds__(ARES_MMVQ_WARPS * 32) NAME(                  \
        const uint8_t* w, const int8_t* act, float* y, uint32_t n_in, uint32_t n_out,         \
        uint32_t groups) {                                                                    \
        ares_ds4_output_a_grouped_quant<T>(w, act, y, n_in, n_out, groups);                    \
    }
#define ARES_DS4_OUTPUT_A_GROUPED_FLOAT(NAME, T)                                               \
    extern "C" __global__ void __launch_bounds__(ARES_MMVQ_WARPS * 32) NAME(                  \
        const uint8_t* w, const int8_t* act, float* y, uint32_t n_in, uint32_t n_out,         \
        uint32_t groups) {                                                                    \
        ares_ds4_output_a_grouped_float<T>(w, act, y, n_in, n_out, groups);                    \
    }

ARES_DS4_OUTPUT_A_GROUPED_KERNEL(ares_ds4_output_a_grouped_q4_K, EngQ4K)
ARES_DS4_OUTPUT_A_GROUPED_KERNEL(ares_ds4_output_a_grouped_q5_K, EngQ5K)
ARES_DS4_OUTPUT_A_GROUPED_KERNEL(ares_ds4_output_a_grouped_q6_K, EngQ6K)
ARES_DS4_OUTPUT_A_GROUPED_KERNEL(ares_ds4_output_a_grouped_q3_K, EngQ3K)
ARES_DS4_OUTPUT_A_GROUPED_KERNEL(ares_ds4_output_a_grouped_q2_K, EngQ2K)
ARES_DS4_OUTPUT_A_GROUPED_KERNEL(ares_ds4_output_a_grouped_iq4_xs, EngIQ4XS)
ARES_DS4_OUTPUT_A_GROUPED_KERNEL(ares_ds4_output_a_grouped_iq4_nl, EngIQ4NL)
ARES_DS4_OUTPUT_A_GROUPED_KERNEL(ares_ds4_output_a_grouped_iq3_s, EngIQ3S)
ARES_DS4_OUTPUT_A_GROUPED_KERNEL(ares_ds4_output_a_grouped_iq3_xxs, EngIQ3XXS)
ARES_DS4_OUTPUT_A_GROUPED_KERNEL(ares_ds4_output_a_grouped_iq2_s, EngIQ2S)
ARES_DS4_OUTPUT_A_GROUPED_KERNEL(ares_ds4_output_a_grouped_iq2_xs, EngIQ2XS)
ARES_DS4_OUTPUT_A_GROUPED_KERNEL(ares_ds4_output_a_grouped_iq2_xxs, EngIQ2XXS)
ARES_DS4_OUTPUT_A_GROUPED_KERNEL(ares_ds4_output_a_grouped_iq1_s, EngIQ1S)
ARES_DS4_OUTPUT_A_GROUPED_KERNEL(ares_ds4_output_a_grouped_iq1_m, EngIQ1M)
ARES_DS4_OUTPUT_A_GROUPED_KERNEL(ares_ds4_output_a_grouped_q8_0, EngQ80)
ARES_DS4_OUTPUT_A_GROUPED_KERNEL(ares_ds4_output_a_grouped_q4_0, EngQ40)
ARES_DS4_OUTPUT_A_GROUPED_KERNEL(ares_ds4_output_a_grouped_q4_1, EngQ41)
ARES_DS4_OUTPUT_A_GROUPED_KERNEL(ares_ds4_output_a_grouped_q5_0, EngQ50)
ARES_DS4_OUTPUT_A_GROUPED_KERNEL(ares_ds4_output_a_grouped_q5_1, EngQ51)
ARES_DS4_OUTPUT_A_GROUPED_KERNEL(ares_ds4_output_a_grouped_tq1_0, EngTQ10)
ARES_DS4_OUTPUT_A_GROUPED_KERNEL(ares_ds4_output_a_grouped_tq2_0, EngTQ20)
ARES_DS4_OUTPUT_A_GROUPED_KERNEL(ares_ds4_output_a_grouped_mxfp4, EngMXFP4)
ARES_DS4_OUTPUT_A_GROUPED_KERNEL(ares_ds4_output_a_grouped_nvfp4, EngNVFP4)
ARES_DS4_OUTPUT_A_GROUPED_KERNEL(ares_ds4_output_a_grouped_q1_0, EngQ10)
ARES_DS4_OUTPUT_A_GROUPED_KERNEL(ares_ds4_output_a_grouped_q2_0, EngQ20)
ARES_DS4_OUTPUT_A_GROUPED_FLOAT(ares_ds4_output_a_grouped_f32, AresF32)
ARES_DS4_OUTPUT_A_GROUPED_FLOAT(ares_ds4_output_a_grouped_f16, AresF16)
ARES_DS4_OUTPUT_A_GROUPED_FLOAT(ares_ds4_output_a_grouped_bf16, AresBF16)

// DeepSeek-V4.1 router pick on the device: one block of `n_experts` threads
// (rounded to whole warps). For every expert the score is
// `sqrt(softplus(logit))` in f64 then rounded to f32, the ranking value is
// `score + bias` in f32, and `top_k` experts are picked by descending ranking
// value with ties to the lower index. The picked weights are
// `score / (sum of picked scores + 1e-20) * route_scale` in f64 then rounded to
// f32, the order and arithmetic of the host router in `Part::moe`. The same
// math functions on another libm can differ by an ulp; the runtime keeps this
// path opt-in (`ARES_DS4_ROUTER_GPU=1`) until its A/B and picks are checked.
#define DS4_ROUTER_MAX_EXPERTS 1024u
#define DS4_ROUTER_MAX_PICKS 64u

static __device__ __forceinline__ int32_t ares_ds4_float_order(float v) {
    const uint32_t bits = __float_as_uint(v);
    return static_cast<int32_t>(bits ^ ((bits & 0x80000000u) ? 0x7fffffffu : 0u));
}

ARES_KERNEL ares_ds4_router_pick(const float* logits, const float* bias, uint32_t* ids,
                                 float* weights, uint32_t n_experts, uint32_t top_k,
                                 float route_scale) {
    __shared__ float sh_score[DS4_ROUTER_MAX_EXPERTS];
    __shared__ int32_t sh_order[DS4_ROUTER_MAX_EXPERTS];
    __shared__ float sh_top[DS4_ROUTER_MAX_PICKS];
    if (n_experts > DS4_ROUTER_MAX_EXPERTS || top_k > DS4_ROUTER_MAX_PICKS || top_k == 0) {
        return;
    }
    const uint32_t e = threadIdx.x;
    const bool live = e < n_experts;
    float score = 0.0f;
    if (live) {
        const double x = static_cast<double>(logits[e]);
        const double sp = x > 34.0 ? x : log1p(exp(x));
        score = static_cast<float>(sqrt(sp));
        sh_score[e] = score;
        sh_order[e] = ares_ds4_float_order(score + bias[e]);
    }
    __syncthreads();
    uint32_t rank = top_k;
    if (live) {
        const int32_t mine = sh_order[e];
        rank = 0;
        for (uint32_t j = 0; j < n_experts; ++j) {
            const int32_t other = sh_order[j];
            if (other > mine || (other == mine && j < e)) ++rank;
        }
        if (rank < top_k) {
            sh_top[rank] = score;
            ids[rank] = e;
        }
    }
    __syncthreads();
    if (live && rank < top_k) {
        double sum = 0.0;
        for (uint32_t j = 0; j < top_k; ++j) sum += static_cast<double>(sh_top[j]);
        weights[rank] = static_cast<float>((static_cast<double>(score) / (sum + 1e-20)) *
                                           static_cast<double>(route_scale));
    }
}

ARES_KERNEL ares_ds4_weighted_add_f32(float* out, const float* x, uint32_t n, float weight) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = fmaf(weight, x[i], out[i]);
    }
}

// Copies `width` values of each of `rows` rows from column `src_at` of a
// source stride to column `dst_at` of a destination stride:
//   dst[r * dst_stride + dst_at + c] = src[r * src_stride + src_at + c]
// Grid ceil(rows * width / 256), 256 threads. Used by the batched prefill for
// the grouped attention output projection and the row gathers.
ARES_KERNEL ares_ds4_copy_strided(const float* src, float* dst, uint32_t rows,
                                  uint32_t src_stride, uint32_t src_at, uint32_t width,
                                  uint32_t dst_stride, uint32_t dst_at) {
    const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t total = static_cast<uint64_t>(rows) * width;
    if (idx >= total || width == 0) return;
    const uint32_t r = static_cast<uint32_t>(idx / width);
    const uint32_t c = static_cast<uint32_t>(idx % width);
    dst[static_cast<uint64_t>(r) * dst_stride + dst_at + c] =
        src[static_cast<uint64_t>(r) * src_stride + src_at + c];
}

// Mean of the `hc` hyper-connection streams of every row: `h` is `rows`
// rows of `hc * dim` f32 values, `out` `rows * dim`. Grid ceil(rows*dim/256).
ARES_KERNEL ares_ds4_hc_mean(const float* h, float* out, uint32_t rows,
                             uint32_t dim, uint32_t hc) {
    const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t total = static_cast<uint64_t>(rows) * dim;
    if (idx >= total || dim == 0 || hc == 0) return;
    const uint32_t r = static_cast<uint32_t>(idx / dim);
    const uint32_t d = static_cast<uint32_t>(idx % dim);
    const float* row = h + static_cast<uint64_t>(r) * dim * hc;
    float sum = 0.0f;
    for (uint32_t s = 0; s < hc; ++s) sum += row[static_cast<uint64_t>(s) * dim + d];
    out[idx] = sum * (1.0f / static_cast<float>(hc));
}

// DSpark block attention: every row of the `n_block` block queries sees the
// `ring_len` ring cells (`ring_head` is the ring slot of the oldest) and all
// `n_block` block K/V rows (one shared 512-value vector each). One block of
// 4 warps (128 threads) per (row, head), 512 values per head, computed in f32
// with coalesced float4 loads (scalar fallback when unaligned) and exp2f.
ARES_KERNEL ares_ds4_dspark_attn(const float* q, const float* sinks,
                                 const float* ring, uint32_t window,
                                 uint32_t ring_len, uint32_t ring_head,
                                 const float* block_kv, uint32_t n_block,
                                 uint32_t n_head, uint32_t head_dim, float scale,
                                 float* out) {
    const uint32_t item = blockIdx.x;
    const uint32_t total_heads = n_block * n_head;
    if (item >= total_heads || head_dim != 512 || window == 0) return;
    const uint32_t n_keys = ring_len + n_block;
    if (n_keys > 256) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    const uint32_t nwarps = blockDim.x >> 5;
    const uint32_t t = item / n_head;
    const uint32_t head = item % n_head;
    const float* qh = q + (static_cast<uint64_t>(t) * n_head + head) * 512;
    float* oh = out + (static_cast<uint64_t>(t) * n_head + head) * 512;
    const uint32_t ring_start = ring_head < window ? ring_head : (ring_head % window);
    const float log2e = 1.4426950408889634f;
    __shared__ float sc[256];
    __shared__ float warp_max[8];
    __shared__ float warp_sum[8];
    __shared__ float sh_den;
    const bool aligned4 = ((reinterpret_cast<uintptr_t>(q) | reinterpret_cast<uintptr_t>(ring) |
                            reinterpret_cast<uintptr_t>(block_kv) |
                            reinterpret_cast<uintptr_t>(out)) &
                           15u) == 0u;
    float max_w = -INFINITY;
    if (aligned4) {
        const float4* qh4 = reinterpret_cast<const float4*>(qh);
        float4 qv4[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            qv4[j] = qh4[lane + 32u * static_cast<uint32_t>(j)];
        }
        for (uint32_t k = warp; k < n_keys; k += nwarps) {
            const float* key;
            if (k < ring_len) {
                uint32_t slot = ring_start + k;
                if (slot >= window) slot -= window;
                key = ring + static_cast<uint64_t>(slot) * 512;
            } else {
                key = block_kv + static_cast<uint64_t>(k - ring_len) * 512;
            }
            const float4* key4 = reinterpret_cast<const float4*>(key);
            float part0 = 0.0f;
            float part1 = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float4 kv = key4[lane + 32u * static_cast<uint32_t>(j)];
                part0 = fmaf(qv4[j].x, kv.x, part0);
                part1 = fmaf(qv4[j].y, kv.y, part1);
                part0 = fmaf(qv4[j].z, kv.z, part0);
                part1 = fmaf(qv4[j].w, kv.w, part1);
            }
            const float s = ares_warp_sum(part0 + part1) * scale;
            if (lane == 0u) {
                sc[k] = s;
                if (s > max_w) max_w = s;
            }
        }
    } else {
        float qv[16];
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            qv[j] = qh[lane + 32u * static_cast<uint32_t>(j)];
        }
        for (uint32_t k = warp; k < n_keys; k += nwarps) {
            const float* key;
            if (k < ring_len) {
                uint32_t slot = ring_start + k;
                if (slot >= window) slot -= window;
                key = ring + static_cast<uint64_t>(slot) * 512;
            } else {
                key = block_kv + static_cast<uint64_t>(k - ring_len) * 512;
            }
            float part0 = 0.0f;
            float part1 = 0.0f;
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                const float kv = key[lane + 32u * static_cast<uint32_t>(j)];
                if (j & 1) {
                    part1 = fmaf(qv[j], kv, part1);
                } else {
                    part0 = fmaf(qv[j], kv, part0);
                }
            }
            const float s = ares_warp_sum(part0 + part1) * scale;
            if (lane == 0u) {
                sc[k] = s;
                if (s > max_w) max_w = s;
            }
        }
    }
    if (lane == 0u) warp_max[warp] = max_w;
    __syncthreads();
    const float sink = sinks[head];
    float m = sink;
    for (uint32_t w = 0; w < nwarps; ++w) m = fmaxf(m, warp_max[w]);
    float sum_p = 0.0f;
    for (uint32_t k = tid; k < n_keys; k += blockDim.x) {
        const float p = exp2f((sc[k] - m) * log2e);
        sc[k] = p;
        sum_p += p;
    }
    sum_p = ares_warp_sum(sum_p);
    if (lane == 0u) warp_sum[warp] = sum_p;
    __syncthreads();
    if (tid == 0u) {
        float den = exp2f((sink - m) * log2e);
        for (uint32_t w = 0; w < nwarps; ++w) den += warp_sum[w];
        sh_den = den;
    }
    __syncthreads();
    const float inv_den = 1.0f / sh_den;
    if (aligned4) {
        float4* oh4 = reinterpret_cast<float4*>(oh);
        for (uint32_t d4 = tid; d4 < 128u; d4 += blockDim.x) {
            float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            uint32_t slot = ring_start;
            for (uint32_t k = 0; k < ring_len; ++k) {
                const float p = sc[k];
                const float4 kv =
                    reinterpret_cast<const float4*>(ring + static_cast<uint64_t>(slot) * 512)[d4];
                acc.x = fmaf(p, kv.x, acc.x);
                acc.y = fmaf(p, kv.y, acc.y);
                acc.z = fmaf(p, kv.z, acc.z);
                acc.w = fmaf(p, kv.w, acc.w);
                if (++slot == window) slot = 0u;
            }
            for (uint32_t k = 0; k < n_block; ++k) {
                const float p = sc[ring_len + k];
                const float4 kv =
                    reinterpret_cast<const float4*>(block_kv + static_cast<uint64_t>(k) * 512)[d4];
                acc.x = fmaf(p, kv.x, acc.x);
                acc.y = fmaf(p, kv.y, acc.y);
                acc.z = fmaf(p, kv.z, acc.z);
                acc.w = fmaf(p, kv.w, acc.w);
            }
            oh4[d4] = make_float4(acc.x * inv_den, acc.y * inv_den, acc.z * inv_den,
                                  acc.w * inv_den);
        }
    } else {
        for (uint32_t d = tid; d < 512u; d += blockDim.x) {
            float acc = 0.0f;
            uint32_t slot = ring_start;
            for (uint32_t k = 0; k < ring_len; ++k) {
                acc = fmaf(sc[k], ring[static_cast<uint64_t>(slot) * 512 + d], acc);
                if (++slot == window) slot = 0u;
            }
            for (uint32_t k = 0; k < n_block; ++k) {
                acc = fmaf(sc[ring_len + k], block_kv[static_cast<uint64_t>(k) * 512 + d], acc);
            }
            oh[d] = acc * inv_den;
        }
    }
}

// Computes the hidden-state half of DSpark's confidence logit for `rows` rows:
//   out[r] = sum_{d=0..dim-1} (sum_{s=0..hc-1} pre[r * 8 + s] * h[(r * hc + s) * dim + d])
//                             * conf_proj[d]
// in double precision (matching the host loop in dspark.rs).
// Grid: `rows` blocks of 256 threads.
ARES_KERNEL ares_ds4_dspark_conf_h(const float* __restrict__ h, const float* __restrict__ pre,
                                   const float* __restrict__ conf_proj, uint32_t dim, uint32_t hc,
                                   uint32_t rows, double* __restrict__ out) {
    __shared__ double partial[32];
    const uint32_t r = blockIdx.x;
    if (r >= rows || dim == 0u || hc == 0u) return;
    const float* row = h + static_cast<uint64_t>(r) * hc * dim;
    const float* pr = pre + static_cast<uint64_t>(r) * 8u;
    float pre_r[8];
    const uint32_t nhc = hc < 8u ? hc : 8u;
    for (uint32_t s = 0u; s < nhc; ++s) pre_r[s] = pr[s];
    double acc = 0.0;
    for (uint32_t d = threadIdx.x; d < dim; d += blockDim.x) {
        float sum = 0.0f;
        for (uint32_t s = 0u; s < nhc; ++s) {
            sum += pre_r[s] * row[static_cast<uint64_t>(s) * dim + d];
        }
        acc += static_cast<double>(sum) * static_cast<double>(conf_proj[d]);
    }
    acc = ares_ds4_block_sum_d(acc, partial);
    if (threadIdx.x == 0u) out[r] = acc;
}

// Fused DSpark Markov head + logit addition + block argmax:
//   score[v] = logits[v] + dot(w2_bf16[v], e[0..rank])
// Grid: `n_blocks` (1..=256) blocks of 128 threads (4 warps).
// Requirements: `rank` is a positive multiple of 8 and <= 1024, `w2` is
// 16-byte aligned. Writes one (best_val, best_idx) per block; a 1-block launch
// of `ares_ds4_argmax_pairs` reduces those to the winning u32 token.
#define ARES_DS4_MARKOV_MAX_RANK 1024u
#define ARES_DS4_MARKOV_WARPS 4u

ARES_KERNEL ares_ds4_markov_argmax_bf16(const uint8_t* __restrict__ w2,
                                        const float* __restrict__ e,
                                        const float* __restrict__ logits, uint32_t n_vocab,
                                        uint32_t rank, float* __restrict__ partial_val,
                                        uint32_t* __restrict__ partial_idx) {
    __shared__ float sh_e[ARES_DS4_MARKOV_MAX_RANK];
    __shared__ float sh_best_v[ARES_DS4_MARKOV_WARPS];
    __shared__ uint32_t sh_best_i[ARES_DS4_MARKOV_WARPS];
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    for (uint32_t k = tid; k < rank; k += blockDim.x) {
        sh_e[k] = e[k];
    }
    __syncthreads();
    const size_t row_bytes = static_cast<size_t>(rank) * 2u;
    float best_v = -INFINITY;
    uint32_t best_i = 0xFFFFFFFFu;
    const uint32_t stride = gridDim.x * ARES_DS4_MARKOV_WARPS;
    for (uint32_t row = blockIdx.x * ARES_DS4_MARKOV_WARPS + warp; row < n_vocab; row += stride) {
        const uint8_t* wrow = w2 + static_cast<size_t>(row) * row_bytes;
        float acc = 0.0f;
        for (uint32_t k = lane * 8u; k < rank; k += 256u) {
            const uint4 a = ares_ld_stream_v4(wrow + static_cast<size_t>(k) * 2u);
            const uint32_t word[4] = {a.x, a.y, a.z, a.w};
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float w0 = __uint_as_float(word[i] << 16);
                const float w1 = __uint_as_float(word[i] & 0xFFFF0000u);
                acc = fmaf(w0, sh_e[k + 2 * i], acc);
                acc = fmaf(w1, sh_e[k + 2 * i + 1], acc);
            }
        }
        const float bias = ares_warp_sum(acc);
        if (lane == 0u) {
            const float val = logits[row] + bias;
            if (val > best_v || (val == best_v && row < best_i)) {
                best_v = val;
                best_i = row;
            }
        }
    }
    if (lane == 0u) {
        sh_best_v[warp] = best_v;
        sh_best_i[warp] = best_i;
    }
    __syncthreads();
    if (tid == 0u) {
        float bv = sh_best_v[0];
        uint32_t bi = sh_best_i[0];
        for (uint32_t w = 1u; w < ARES_DS4_MARKOV_WARPS; ++w) {
            const float v = sh_best_v[w];
            const uint32_t i = sh_best_i[w];
            if (v > bv || (v == bv && i < bi)) {
                bv = v;
                bi = i;
            }
        }
        partial_val[blockIdx.x] = bv;
        partial_idx[blockIdx.x] = bi;
    }
}

// Reduces `count` (<= 256) (val, idx) pairs to the winning index, breaking ties
// to the lower index. One block of 256 threads.
ARES_KERNEL ares_ds4_argmax_pairs(const float* __restrict__ partial_val,
                                  const uint32_t* __restrict__ partial_idx, uint32_t count,
                                  uint32_t* __restrict__ out_token) {
    __shared__ float sh_v[256];
    __shared__ uint32_t sh_i[256];
    const uint32_t tid = threadIdx.x;
    sh_v[tid] = tid < count ? partial_val[tid] : -INFINITY;
    sh_i[tid] = tid < count ? partial_idx[tid] : 0xFFFFFFFFu;
    __syncthreads();
    for (uint32_t s = 128u; s > 0u; s >>= 1) {
        if (tid < s) {
            const float ov = sh_v[tid + s];
            const uint32_t oi = sh_i[tid + s];
            if (ov > sh_v[tid] || (ov == sh_v[tid] && oi < sh_i[tid])) {
                sh_v[tid] = ov;
                sh_i[tid] = oi;
            }
        }
        __syncthreads();
    }
    if (tid == 0u) {
        out_token[0] = sh_i[0] == 0xFFFFFFFFu ? 0u : sh_i[0];
    }
}
