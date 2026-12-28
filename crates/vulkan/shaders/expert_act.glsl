// The activation of an expert's hidden values, for every kernel that makes some: which one, and
// its clamp or bound, are push constants (`Activation` in ares-core). CUDA's
// `kernels/expert_act.cuh`.
#ifndef EXPERT_ACT_GLSL
#define EXPERT_ACT_GLSL

#define ACT_SWIGLU 0u
#define ACT_SQUARED_RELU 1u

// silu(gate) * up.
float act_plain(float g, float u) {
    precise float denominator = 1.0 + exp(-g);
    precise float silu = g / denominator;
    precise float h = silu * u;
    return h;
}

// silu(gate) * up, the gate cut from above at `clamp_at` and up on both sides. No clamp is
// infinity: the comparisons never hold, and a value passes as it is, one that is no number too.
float act_swiglu(float g, float u, float clamp_at) {
    g = g > clamp_at ? clamp_at : g;
    u = u > clamp_at ? clamp_at : u;
    u = u < -clamp_at ? -clamp_at : u;
    return act_plain(g, u);
}

// max(0, bound * tanh(up / bound))^2, of a part without a gate.
float act_squared_relu(float u, float bound) {
    // tanh may overflow inside for a large argument, where it is 1 long before.
    const float x = u / bound;
    const float bent = bound * (x > 20.0 ? 1.0 : x < -20.0 ? -1.0 : tanh(x));
    return bent < 0.0 ? 0.0 : bent * bent;
}

#endif
