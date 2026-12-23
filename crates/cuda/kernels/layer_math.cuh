// Scalar functions of the layer kernels, in f32 with the full-precision expf.
#pragma once

#include "common.cuh"

static __device__ __forceinline__ float ares_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

static __device__ __forceinline__ float ares_silu(float x) {
    return x / (1.0f + expf(-x));
}

// ln(1 + e^x), x itself above 20 (where the difference is below f32 rounding).
static __device__ __forceinline__ float ares_softplus(float x) {
    return x > 20.0f ? x : log1pf(expf(x));
}

// SwiGLU with the DeepSeek-V4.1 clamp: when `lim > 0` the gate is capped above and
// the up value is clamped both sides; otherwise both stay as they are.
static __device__ __forceinline__ float ares_swiglu_clamped(float g, float u, float lim) {
    if (lim > 0.0f) {
        if (g > lim) g = lim;
        if (u > lim) u = lim;
        else if (u < -lim) u = -lim;
    }
    return ares_silu(g) * u;
}
