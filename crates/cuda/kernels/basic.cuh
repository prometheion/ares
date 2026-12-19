// Small kernels over f32 rows.
#pragma once

#include "common.cuh"

// y[i] += x[i] for i < n. One thread per value.
//
// This is the combine step of a sum across devices: a device adds the partial
// result it received from its peer to its own.
ARES_KERNEL ares_add_f32(float* y, const float* x, uint32_t n) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        y[i] += x[i];
    }
}

// out[i] = a[i] + b[i] for i < n. One thread per value. out may be a or b.
ARES_KERNEL ares_add_to_f32(float* out, const float* a, const float* b, uint32_t n) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = a[i] + b[i];
    }
}

// x[i] = scale * x[i], then by the tanh soft cap `cap * tanh(v / cap)` when `cap > 0`.
ARES_KERNEL ares_scale_softcap_f32(float* x, uint32_t n, float scale, float cap) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = x[i] * scale;
        if (cap > 0.0f) {
            v = cap * tanhf(v / cap);
        }
        x[i] = v;
    }
}

// The longest row, in values per thread, that ares_rms_norm_f32 keeps in
// registers (a row of 256 * 24 = 6144 values with the launch of 256 threads).
#define ARES_NORM_RESIDENT 24

// RMS normalisation of rows: y = x / sqrt(mean(x^2) + eps) * weight.
// `weight` may be null for a plain normalisation. One block per row.
//
// A normalisation is latency, not work: one block reads a row, reduces it and
// writes it back. The straightforward version reads the row twice, with the
// reduction in between, which is two dependent round trips to memory; for a row
// that fits, each thread therefore loads its values once, all loads in flight
// together, and keeps them in registers for the scaling. (Measured for 5120
// values: 6.5 us -> 4.4 us on an RTX 4070 and 10.6 -> 5.3 us on an RTX 3060.) The
// sums are formed in the same order as in the loop for longer rows, so the
// result is the same bit for bit.
ARES_KERNEL ares_rms_norm_f32(const float* x, const float* weight, float* y, uint32_t n, float eps) {
    __shared__ float partial[32];
    const float* xr = x + static_cast<size_t>(blockIdx.x) * n;
    float* yr = y + static_cast<size_t>(blockIdx.x) * n;

    if (n <= blockDim.x * ARES_NORM_RESIDENT) {
        float v[ARES_NORM_RESIDENT];
        float sum = 0.0f;
#pragma unroll
        for (int k = 0; k < ARES_NORM_RESIDENT; k++) {
            const uint32_t i = threadIdx.x + k * blockDim.x;
            v[k] = i < n ? xr[i] : 0.0f;
        }
#pragma unroll
        for (int k = 0; k < ARES_NORM_RESIDENT; k++) {
            sum += v[k] * v[k];
        }
        sum = ares_block_sum(sum, partial);
        const float scale = rsqrtf(sum / static_cast<float>(n) + eps);
#pragma unroll
        for (int k = 0; k < ARES_NORM_RESIDENT; k++) {
            const uint32_t i = threadIdx.x + k * blockDim.x;
            if (i < n) {
                yr[i] = v[k] * scale * (weight != nullptr ? weight[i] : 1.0f);
            }
        }
        return;
    }

    float sum = 0.0f;
    for (uint32_t i = threadIdx.x; i < n; i += blockDim.x) {
        sum += xr[i] * xr[i];
    }
    sum = ares_block_sum(sum, partial);
    const float scale = rsqrtf(sum / static_cast<float>(n) + eps);

    for (uint32_t i = threadIdx.x; i < n; i += blockDim.x) {
        yr[i] = xr[i] * scale * (weight != nullptr ? weight[i] : 1.0f);
    }
}

// dst[i] = src[i] for the n bytes at src, by the cores: src may be page-locked host memory
// mapped for the device, which the loads read over the link, so the copy does not queue at the
// link's copy engine behind other streams' copies. Words of 16 bytes where both addresses
// allow, single bytes for the rest. A grid-stride loop: any grid copies all of it.
ARES_KERNEL ares_copy_bytes(unsigned char* dst, const unsigned char* src, unsigned long long n) {
    const unsigned long long stride = static_cast<unsigned long long>(gridDim.x) * blockDim.x;
    const unsigned long long first = static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    const bool aligned = ((reinterpret_cast<uintptr_t>(dst) | reinterpret_cast<uintptr_t>(src)) & 15) == 0;
    const unsigned long long words = aligned ? n / 16 : 0;
    for (unsigned long long i = first; i < words; i += stride) {
        reinterpret_cast<uint4*>(dst)[i] = reinterpret_cast<const uint4*>(src)[i];
    }
    for (unsigned long long i = words * 16 + first; i < n; i += stride) {
        dst[i] = src[i];
    }
}
