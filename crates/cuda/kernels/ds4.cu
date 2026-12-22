// The DeepSeek-V4.1 kernels of the reference path: embedding streams,
// hyper-connections and their initial state.
//
// Written from the `deepseek41` CPU reference and the design of Project Maya
// (https://github.com/mw00/project-maya, src/ds4/ds4_kernels.cu, commit
// 58ad9406b09306780e809c23f8ec70463f398b73, MIT).

#include "common.cuh"

#include <cfloat>

static __device__ __forceinline__ float ares_ds4_bf16_round(float x) {
    uint32_t bits = __float_as_uint(x);
    const uint32_t lsb = (bits >> 16) & 1u;
    bits = (bits + 0x7fffu + lsb) & 0xffff0000u;
    return __uint_as_float(bits);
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
        dot += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
        ss += a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w;
    }
    for (uint32_t i = words * 4 + threadIdx.x; i < hcdim; i += blockDim.x) {
        const float a = row[i];
        dot += a * f[i];
        ss += a * a;
    }
    dot = ares_block_sum(dot, partial);
    __syncthreads();
    ss = ares_block_sum(ss, partial);
    mixes[uint64_t(r) * 32 + m] = dot * rsqrtf(ss / float(hcdim) + eps);
}

// Splits the mixes of each row into pre, post and comb, with the sinkhorn
// normalisation of the reference. Grid rows, 32 threads.
ARES_KERNEL ares_ds4_hc_split(const float* mixes, const float* scale, const float* base,
                              uint32_t hc, uint32_t iters, float eps, uint32_t rows, float* pre,
                              float* post, float* comb_out) {
    const uint32_t r = blockIdx.x;
    if (r >= rows || hc == 0 || hc > 8) return;
    if (threadIdx.x != 0) return;
    const float* mix = mixes + uint64_t(r) * 32;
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
            const float e = expf(c[j * hc + k] - m);
            c[j * hc + k] = e;
            sum += e;
        }
        for (uint32_t k = 0; k < hc; ++k) {
            c[j * hc + k] = c[j * hc + k] / sum + eps;
        }
    }
    for (uint32_t k = 0; k < hc; ++k) {
        float col = 0.0f;
        for (uint32_t j = 0; j < hc; ++j) col += c[j * hc + k];
        const float den = col + eps;
        for (uint32_t j = 0; j < hc; ++j) c[j * hc + k] /= den;
    }
    for (uint32_t it = 1; it < iters; ++it) {
        for (uint32_t j = 0; j < hc; ++j) {
            float row = 0.0f;
            for (uint32_t k = 0; k < hc; ++k) row += c[j * hc + k];
            const float den = row + eps;
            for (uint32_t k = 0; k < hc; ++k) c[j * hc + k] /= den;
        }
        for (uint32_t k = 0; k < hc; ++k) {
            float col = 0.0f;
            for (uint32_t j = 0; j < hc; ++j) col += c[j * hc + k];
            const float den = col + eps;
            for (uint32_t j = 0; j < hc; ++j) c[j * hc + k] /= den;
        }
    }
    for (uint32_t j = 0; j < hc; ++j) {
        for (uint32_t k = 0; k < hc; ++k) {
            comb_out[uint64_t(r) * 64 + j * hc + k] = c[j * hc + k];
        }
    }
}

// x[row * dim + e] = rmsnorm(sum_s mix[s] * h[(row * hc + s) * dim + e], weight)[e],
// where weight may be absent. Grid rows, 1024 threads.
ARES_KERNEL ares_ds4_hc_pre_norm(const float* h, const float* mix, const float* weight,
                                 uint32_t dim, uint32_t hc, uint32_t rows, float eps, float* x) {
    __shared__ float partial[32];
    const uint32_t r = blockIdx.x;
    if (r >= rows) return;
    float* out = x + uint64_t(r) * dim;
    const float* row = h + uint64_t(r) * hc * dim;
    const float* p = mix + uint64_t(r) * 32;
    float local[8];
    float ss = 0.0f;
    uint32_t count = 0;
    for (uint32_t e = threadIdx.x; e < dim; e += blockDim.x) {
        float v = 0.0f;
        for (uint32_t s = 0; s < hc; ++s) {
            v += p[s] * row[uint64_t(s) * dim + e];
        }
        if (count < 8) local[count] = v;
        ss += v * v;
        ++count;
    }
    ss = ares_block_sum(ss, partial);
    const float inv = rsqrtf(ss / float(dim) + eps);
    uint32_t i = 0;
    for (uint32_t e = threadIdx.x; e < dim; e += blockDim.x, ++i) {
        const float v = i < 8 ? local[i] : 0.0f;
        out[e] = v * inv * (weight != nullptr ? weight[e] : 1.0f);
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
            sum += c[j * hc + k] * rv[j];
        }
        out[(uint64_t(r) * hc + k) * dim + e] = sum;
    }
}
