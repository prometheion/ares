// The f16 activations of the layer kernels that write them for the products on the tensor
// cores (`layer_*_f16.comp`): the bytes of `convert_act_f16.comp`, whose conversion they
// repeat. Included after `layer_common.glsl`; it needs 16-bit floats in the shader, which a
// device with cooperative matrices of f16 has.
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require

// --- f16 activations, the bytes of convert_act_f16.comp -----------------------------------
//
// Row `b` of `n_in` values as f16 at `2 * b * n_in` bytes, divided by the power of two that
// brings the row's largest magnitude below 1, and behind the rows (at the next multiple of 16
// bytes) the f32 power of two of every row.

// The power of two a row whose largest magnitude is `m` is divided by (`up`) and its inverse.
void f16_act_scale(float m, out float down, out float up) {
    int e = 0;
    if (m > 0.0 && !isinf(m) && !isnan(m)) {
        float f = frexp(m, e);
        e = clamp(e, -100, 100);
    }
    up = ldexp(1.0, e);
    down = ldexp(1.0, -e);
}

// Four values of a row, times `down`, as f16 at value `at` of the activations at `act`.
void f16_act_store(uint64_t act, uint64_t at, vec4 v, float down) {
    LHalf4(act + 2 * at).v[0] = uvec2(packFloat2x16(f16vec2(v.xy * down)),
                                      packFloat2x16(f16vec2(v.zw * down)));
}

// Where the factor of row `row` is, behind `n_rows` rows of `n_in` values at `act`.
uint64_t f16_act_factor(uint64_t act, uint n_in, uint n_rows, uint row) {
    return act + ((2 * uint64_t(n_rows) * n_in + 15) & ~uint64_t(15)) + 4 * uint64_t(row);
}
