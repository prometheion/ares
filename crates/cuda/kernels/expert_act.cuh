// The activation of the hidden values of an expert or of a dense part, for every kernel that makes
// some: which one, and its clamp or bound, are arguments (`Activation` in ares-core).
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

// The hidden value `i` of a part whose products lie at `gate` and `up`; without a gate only `up`
// is read. The second form makes four values at once.
static __device__ __forceinline__ float ares_act_at(const float* gate, const float* up, size_t i, uint32_t act,
                                                    float clamp) {
    return act == ARES_ACT_SWIGLU ? ares_act_swiglu(gate[i], up[i], clamp) : ares_act_squared_relu(up[i], clamp);
}

static __device__ __forceinline__ float4 ares_act_at(const float4* gate, const float4* up, size_t i, uint32_t act,
                                                     float clamp) {
    const float4 u = up[i];
    if (act == ARES_ACT_SWIGLU) {
        const float4 g = gate[i];
        // The comparisons of a clamp for four values show in a kernel that does nothing else.
        if (clamp == INFINITY) {
            return make_float4(ares_silu(g.x) * u.x, ares_silu(g.y) * u.y, ares_silu(g.z) * u.z, ares_silu(g.w) * u.w);
        }
        return make_float4(ares_act_swiglu(g.x, u.x, clamp), ares_act_swiglu(g.y, u.y, clamp),
                           ares_act_swiglu(g.z, u.z, clamp), ares_act_swiglu(g.w, u.w, clamp));
    }
    return make_float4(ares_act_squared_relu(u.x, clamp), ares_act_squared_relu(u.y, clamp),
                       ares_act_squared_relu(u.z, clamp), ares_act_squared_relu(u.w, clamp));
}
