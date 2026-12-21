// Shared declarations of the kernels.
//
// Conventions:
// - Every kernel is a compute shader whose entry point is `main`, in a file
//   named after the kernel (`add_f32.comp`). The host finds it by that name.
// - Buffers are never bound. A kernel receives the device addresses of its
//   buffers in push constants (VK_KHR_buffer_device_address), next to its
//   sizes, exactly like the CUDA kernels receive pointers. No descriptor set
//   exists, so a launch costs one push and one dispatch whatever it touches.
// - Kernels take sizes as arguments. Nothing about a batch is compiled in, so
//   a change of batch shape costs nothing on the device. The one compiled-in
//   number is the workgroup size, which the host picks from a fixed set of
//   pipelines made at load.
// - Push constants are laid out as std430: addresses first (8 bytes, 8-byte
//   aligned), then 4-byte values. `Args` on the host packs them the same way.
// - Workgroup sizes are multiples of 32 and the subgroup is at least 8
//   invocations wide, so a workgroup has at most 32 subgroups.

#extension GL_EXT_buffer_reference : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#extension GL_EXT_control_flow_attributes : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require

// The most rows of activations one launch of a weight kernel handles.
#define ARES_MAX_BATCH 8

// Pointers to f32 values, to 32-bit words and to 16-byte units, as buffer
// references. The alignment is a promise to the compiler: a reference to
// 16-byte units must be 16-byte aligned, and one to floats 4-byte aligned.
layout(buffer_reference, std430, buffer_reference_align = 4) buffer FloatRef { float v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer FloatRefRO { float v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer WordRef { uint v[]; };
layout(buffer_reference, std430, buffer_reference_align = 16) readonly buffer Vec4Ref { uvec4 v[]; };
layout(buffer_reference, std430, buffer_reference_align = 16) readonly buffer FloatVec4Ref { vec4 v[]; };

// The index of the workgroup in a launch of one logical dimension. A device
// may cap the x dimension of a dispatch below what a long vector needs; the
// host then folds the launch into x and y, and this undoes the fold.
uint64_t ares_group() {
    return uint64_t(gl_WorkGroupID.y) * gl_NumWorkGroups.x + gl_WorkGroupID.x;
}

// The step record accessors the layer shaders and the LoRA kernels share.
uint step_token(uint64_t step, uint row) {
    return WordRef(step + uint64_t(WordRef(step + 20).v[0]) + 4 * uint64_t(row)).v[0];
}
int step_pos(uint64_t step, uint row, uint kind) {
    return int(WordRef(step + uint64_t(WordRef(step + 24).v[0]) + 16 * uint64_t(row) +
                       4 * uint64_t(kind)).v[0]);
}
uint step_out_row(uint64_t step, uint i) {
    return WordRef(step + uint64_t(WordRef(step + 28).v[0]) + 4 * uint64_t(i)).v[0];
}

// --- correctly rounded division ---------------------------------------------------------------
//
// The quotient a / b rounded to the nearest float, as the CPU's and CUDA's division: GLSL's `/`
// may be 2.5 ulp off. This used to be corrected by fused multiply-adds, but a shader cannot ask
// for one: GLSL's `fma` is a `GLSL.std.450 Fma`, which glslang never marks `NoContraction`, and
// whose precision Vulkan defines as a multiplication followed by an addition. Mesa splits such
// an `fma` into the two (`ffma_weak` with contraction allowed) unless the driver keeps it, and
// may or may not fuse them again; split, the correction rounds twice and about one quotient in
// eight comes out an ulp off. So the remainder is computed exactly from `precise`
// multiplications and additions alone, which Vulkan rounds correctly (Dekker's product: a
// float split into two halves of 12 bits, whose products are exact). The operands are first
// brought to [0.5, 1) by their exponents (exact), so that nothing overflows or underflows; the
// quotient is scaled back at the end, exactly unless it is below the normal floats.

// x = hi + lo, each of at most 12 significant bits (Veltkamp's split).
void ares_split(float x, out float hi, out float lo) {
    precise float c = 4097.0 * x;
    precise float h = c - (c - x);
    precise float l = x - h;
    hi = h;
    lo = l;
}

// a - q * b for a and b in [0.5, 1): exact where q is one of the two floats around a / b (the
// remainder is then a float, and so is a - p by Sterbenz's lemma), close to it where q is a
// few ulp further.
float ares_remainder(float a, float q, float b) {
    float qh, ql, bh, bl;
    ares_split(q, qh, ql);
    ares_split(b, bh, bl);
    precise float p = q * b;
    // q * b = p + e exactly.
    precise float e = ((qh * bh - p) + qh * bl + ql * bh) + ql * bl;
    precise float r = (a - p) - e;
    return r;
}

float div_rn(float a, float b) {
    if (a == 0.0 || isinf(a) || isnan(a) || b == 0.0 || isinf(b) || isnan(b)) {
        precise float plain = a / b;
        return plain;
    }
    int ea, eb;
    const float ma = frexp(a, ea);
    const float mb = frexp(b, eb);
    precise float r = 1.0 / mb;
    precise float q0 = ma * r;
    // A few ulp from ma / mb; one step by the remainder brings it within an ulp.
    precise float step = ares_remainder(ma, q0, mb) * r;
    precise float q = q0 + step;
    // q is one of the two floats around ma / mb (which is in (0.5, 2), so q is not 0). The
    // other one, `next`, is the nearer where the remainder is more than half the gap times mb
    // (both exact: the gap is a power of two). A quotient of two floats is never exactly
    // halfway between two floats.
    const float rem = ares_remainder(ma, q, mb);
    if (rem != 0.0) {
        const bool above = (rem > 0.0) == (mb > 0.0);
        const uint bits = floatBitsToUint(q);
        const float next = uintBitsToFloat(above == (q > 0.0) ? bits + 1u : bits - 1u);
        precise float gap = next - q;
        precise float twice = rem + rem;
        precise float limit = gap * mb;
        if (abs(twice) > abs(limit)) {
            q = next;
        }
    }
    return ldexp(q, ea - eb);
}

// round-half-away-from-zero, as roundf: x - trunc(x) is exact, so a half is seen as one (adding
// 0.5 and flooring would round 0.49999997 up).
float round_away(float x) {
    precise float t = trunc(x);
    precise float f = x - t;
    precise float s = t + sign(x);
    return abs(f) >= 0.5 ? s : t;
}
