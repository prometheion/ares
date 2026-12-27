// The activation of an expert's hidden values, for every kernel that makes some: which one, and
// its clamp or bound, are arguments (`Activation` in ares-core).
#pragma once

#include "layer_math.cuh"

#define ARES_ACT_SWIGLU 0u
#define ARES_ACT_SQUARED_RELU 1u

// silu(gate) * up, the gate cut from above at `clamp` and up on both sides. No clamp is infinity:
// the comparisons never hold, and a value passes as it is, one that is no number too (fminf
// would drop it).
static __device__ __forceinline__ float ares_act_swiglu(float g, float u, float clamp) {
    g = g > clamp ? clamp : g;
    u = u > clamp ? clamp : u;
    u = u < -clamp ? -clamp : u;
    return ares_silu(g) * u;
}

// max(0, bound * tanh(up / bound))^2, of a part without a gate.
static __device__ __forceinline__ float ares_act_squared_relu(float u, float bound) {
    const float bent = bound * tanhf(u / bound);
    return bent < 0.0f ? 0.0f : bent * bent;
}
