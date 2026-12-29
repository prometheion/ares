// Shared declarations of the layer kernels (`layer_*.comp`): the step record as the
// kernels read it, the scalar functions, and the quantization of activations fused into
// the kernels that feed a matrix product.
//
// The step record is the one of the CUDA layer (`kernels/layer_step.cuh`), byte for byte:
//   header   32 bytes: n_rows, n_segs, n_out, reserved, then the byte offsets of the
//            segments, tokens, positions and output rows
//   segment  32 bytes: row0, n_rows, slot, accepted, pos0, flags, two reserved words
//   uint     [n_rows]      token of each row
//   int      [n_rows][4]   position of each row: time, height, width, extra
//   uint     [n_out]       the rows whose logits are wanted
//
// Lanes: the kernels give work to clusters of 8 or 32 consecutive invocations of a
// workgroup and reduce over them with clustered subgroup operations, as the weight kernels
// do. The host loads them only on a device whose subgroups are a multiple of 32 wide
// (`LayerKernels::load`).
// (A kernel that includes mmvq_common.glsl first, for its narrow loads, defines
// ARES_COMMON_INCLUDED: common.glsl has no include guard.)
#ifndef ARES_COMMON_INCLUDED
#include "common.glsl"
#endif
#extension GL_KHR_shader_subgroup_clustered : require
#include "expert_act.glsl"

layout(buffer_reference, std430, buffer_reference_align = 16) buffer LVec4 { vec4 v[]; };
layout(buffer_reference, std430, buffer_reference_align = 16) readonly buffer LVec4RO { vec4 v[]; };
layout(buffer_reference, std430, buffer_reference_align = 8) buffer LVec2 { vec2 v[]; };
layout(buffer_reference, std430, buffer_reference_align = 8) buffer LHalf4 { uvec2 v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) buffer LWord { uint v[]; };

vec4 ldv4(uint64_t a) { return LVec4RO(a).v[0]; }
float ldf(uint64_t a) { return FloatRefRO(a).v[0]; }
uint ldu(uint64_t a) { return WordRef(a).v[0]; }

// Segment flag: all rows of the segment will be accepted.
const uint SEG_DIRECT = 1u;
const uint SEG_REPLAY = 4u;
const uint SEG_TREE = 8u;
const uint SEG_COMMIT = 16u;

struct Seg {
    uint row0;
    uint n_rows;
    uint slot;
    uint accepted;
    uint pos0;
    uint flags;
    uint reserved0;
    uint reserved1;
};

uint step_n_rows(uint64_t step) { return ldu(step); }
uint step_n_out(uint64_t step) { return ldu(step + 8); }
Seg step_seg(uint64_t step, uint i) {
    const uint64_t a = step + ldu(step + 16) + 32 * uint64_t(i);
    return Seg(ldu(a), ldu(a + 4), ldu(a + 8), ldu(a + 12), ldu(a + 16), ldu(a + 20),
               ldu(a + 24), ldu(a + 28));
}
int step_tree_parent(uint64_t step, uint row) {
    return int(ldu(step + uint64_t(ldu(step + 12)) + 8 * uint64_t(row)));
}
uint step_tree_step(uint64_t step, uint row) {
    return ldu(step + uint64_t(ldu(step + 12)) + 8 * uint64_t(row) + 4);
}
uint step_commit_row(uint64_t step, Seg seg, uint index) {
    if ((seg.flags & SEG_TREE) != 0u && seg.reserved0 != 0u) {
        return ldu(step + uint64_t(seg.reserved0) + 4 * uint64_t(index));
    }
    return seg.row0 + index;
}

// The scalar functions, in f32.
float l_sigmoid(float x) { return 1.0 / (1.0 + exp(-x)); }
float l_silu(float x) { return x / (1.0 + exp(-x)); }
vec4 l_sigmoid(vec4 x) { return 1.0 / (1.0 + exp(-x)); }
vec4 l_silu(vec4 x) { return x / (1.0 + exp(-x)); }
// ln(1 + e^x), x itself above 20. GLSL has no log1p: ln(u) * e / (u - 1) with u = 1 + e
// is exact to rounding where 1 + e loses the low bits of e (Kahan's form).
float l_softplus(float x) {
    if (x > 20.0) {
        return x;
    }
    precise float e = exp(x);
    precise float u = 1.0 + e;
    if (u == 1.0) {
        return e;
    }
    precise float r = log(u) * e / (u - 1.0);
    return r;
}

// --- the values the fused kernels compute ------------------------------------------------
//
// One function per value, which the kernels that write int8 activations and those that write
// f16 activations both call, `precise` so that no compiler contracts the two differently: the
// tests hold the f16 form to the conversion of the f32 values the int8 form keeps, byte for
// byte.

// Four hidden values of a feed-forward part, of its products at `gate` and `up`: silu(gate) * up,
// or the activation `act` and `clamp_at` name (expert_act.glsl; without a gate `gate` is not read).
vec4 hidden4(uint64_t gate, uint64_t up, uint act, float clamp_at) {
    vec4 u = ldv4(up);
    if (PLAIN) {
        precise vec4 y = l_silu(ldv4(gate)) * u;
        return y;
    }
    if (act != ACT_SWIGLU) {
        return vec4(act_squared_relu(u.x, clamp_at), act_squared_relu(u.y, clamp_at),
                    act_squared_relu(u.z, clamp_at), act_squared_relu(u.w, clamp_at));
    }
    vec4 g = ldv4(gate);
    // Choices and no min or max: a value that is no number passes as it is. The device's compiler
    // folds the choice into a minimum, which drops it, so each component names it first.
    const float low = -clamp_at;
    g = vec4(
        isnan(g.x) ? g.x : (g.x > clamp_at ? clamp_at : g.x),
        isnan(g.y) ? g.y : (g.y > clamp_at ? clamp_at : g.y),
        isnan(g.z) ? g.z : (g.z > clamp_at ? clamp_at : g.z),
        isnan(g.w) ? g.w : (g.w > clamp_at ? clamp_at : g.w));
    u = vec4(
        isnan(u.x) ? u.x : (u.x > clamp_at ? clamp_at : (u.x < low ? low : u.x)),
        isnan(u.y) ? u.y : (u.y > clamp_at ? clamp_at : (u.y < low ? low : u.y)),
        isnan(u.z) ? u.z : (u.z > clamp_at ? clamp_at : (u.z < low ? low : u.z)),
        isnan(u.w) ? u.w : (u.w > clamp_at ? clamp_at : (u.w < low ? low : u.w)));
    precise vec4 y = l_silu(g) * u;
    return y;
}

// The gated norm of a (row, head) item of `w` values (64, 128 or 256) at `orow` and `zrow`:
//   y = o / sqrt(mean(o^2) + eps) * weight * gate(z)
// with gate = silu, or sigmoid with GATE_SIGMOID in `gate_kind`; with GATE_IN_FRONT the gated
// values are normed, y = x / sqrt(mean(x^2) + eps) * weight of x = o * gate(z) (CUDA's
// `ares_gated_norm_item`). For the chunks of 4 values `lane` and `lane + 32` of a cluster of 32 invocations (zeros
// past `w / 4`). Every invocation of the cluster calls it in the same control flow.
const uint GATE_SIGMOID = 1u;
const uint GATE_IN_FRONT = 2u;
// Whether the gate is behind the norm and all heads have the same weights, as Qwen's: then no
// value asks for the other form, which would cost these layers up to a tenth of the kernel
// (`GATED_OTHER` in src/layers.rs makes the pipelines of the other).
layout(constant_id = 102) const bool GATED_PLAIN = true;
vec4 gate4(vec4 z, uint gate_kind) {
    return (gate_kind & GATE_SIGMOID) == 0u ? l_silu(z) : l_sigmoid(z);
}
void gated_item(uint64_t orow, uint64_t zrow, uint64_t weight, uint lane, uint w, float eps,
                uint gate_kind, out vec4 y[2]) {
    const uint chunks = w >> 2;
    const bool front = !GATED_PLAIN && (gate_kind & GATE_IN_FRONT) != 0u;
    vec4 v[2];
    precise float ssq = 0.0;
    [[unroll]] for (uint k = 0; k < 2; k++) {
        const uint c = lane + 32 * k;
        v[k] = c < chunks ? ldv4(orow + 16 * c) : vec4(0.0);
        if (front && c < chunks) {
            precise vec4 x = v[k] * gate4(ldv4(zrow + 16 * c), gate_kind);
            v[k] = x;
        }
        ssq += dot(v[k], v[k]);
    }
    ssq = subgroupClusteredAdd(ssq, 32);
    precise float scale = inversesqrt(ssq / float(w) + eps);
    [[unroll]] for (uint k = 0; k < 2; k++) {
        const uint c = lane + 32 * k;
        y[k] = vec4(0.0);
        if (c < chunks) {
            const vec4 wt = ldv4(weight + 16 * c);
            precise vec4 r = v[k] * scale * wt;
            if (!front) {
                r = r * gate4(ldv4(zrow + 16 * c), gate_kind);
            }
            y[k] = r;
        }
    }
}

// --- quantization of activations, the arithmetic and the bytes of quantize_act.comp ------
//
// Behind the int8 codes and the (scale, sum) pairs, which are what the weight kernels read
// (`Kernels::quantized_activation_bytes`), the fused kernels keep the f32 values they
// computed, at the next multiple of 16 bytes: the weight kernels of the float types and
// the conversion to f16 for the tensor cores read those.
uint64_t act_ds_at(uint64_t n_values) { return (n_values + 15) & ~uint64_t(15); }
uint64_t act_x_at(uint64_t n_values) {
    return (act_ds_at(n_values) + (n_values / 32) * 8 + 15) & ~uint64_t(15);
}

// `round_away` and `div_rn` (a correctly rounded division) are in common.glsl.

// Quantizes chunk `chunk` (4 consecutive values) of a buffer of `n_values` values at `q`.
// A group of 32 values is 8 consecutive chunks held by a cluster of 8 invocations, so every
// invocation of the cluster calls this in the same control flow; one without data passes
// zeros and `live` = false.
void quant_chunk(vec4 v, bool live, uint64_t chunk, uint64_t q, uint64_t n_values) {
    float amax = max(max(abs(v.x), abs(v.y)), max(abs(v.z), abs(v.w)));
    amax = subgroupClusteredMax(amax, 8);
    const float d = div_rn(amax, 127.0);
    vec4 code = vec4(0.0);
    if (amax != 0.0) {
        code = vec4(
            round_away(div_rn(v.x, d)), round_away(div_rn(v.y, d)), round_away(div_rn(v.z, d)),
            round_away(div_rn(v.w, d)));
    }
    // Integers of at most 127 in magnitude: the sum is exact in any order.
    const float sum_codes = subgroupClusteredAdd(code.x + code.y + code.z + code.w, 8);
    if (live) {
        const ivec4 c = ivec4(code);
        LWord(q + 4 * chunk).v[0] =
            (uint(c.x) & 0xFFu) | ((uint(c.y) & 0xFFu) << 8) | ((uint(c.z) & 0xFFu) << 16) | (uint(c.w) << 24);
        LVec4(q + act_x_at(n_values) + 16 * chunk).v[0] = v;
        if ((gl_SubgroupInvocationID & 7u) == 0u) {
            LVec2(q + act_ds_at(n_values) + 8 * (chunk >> 3)).v[0] = vec2(d, d * sum_codes);
        }
    }
}
