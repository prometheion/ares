// The weight kernel that multiplies unquantized activations with a matrix of a quantized type,
// CUDA's `ares_mmv_exact` (kernels/mmv_exact.cuh): `y[b] = W x[b]`, each weight decoded as ggml
// decodes it (exact_value.glsl), the sums f32. It is the float kernel (mmvf.glsl) with a decoder
// per value in place of the float loads, so the order of the sums is the float kernel's and a
// matrix gives the bits its decoded copy in F32 gives there (up to the last bit of a weight of
// a type with an offset, `d * q + m`). It reads the f32 section of the prepared activations.
// For the matrices the engine multiplies exactly whatever type the file stores them in: the
// stream mixers and the n-gram block of qwen4exp.
//
// build.rs makes one per type (EXACT_TY, a ggml type id of exact_value.glsl's 32-value types)
// and number of activation rows; the including file has included mmvq_common.glsl.
#include "exact_value.glsl"

const uint EXACT_BLOCK_BYTES = (EXACT_TY == EXACT_Q4_0 || EXACT_TY == EXACT_IQ4_NL) ? 18
                             : EXACT_TY == EXACT_Q4_1                              ? 20
                             : EXACT_TY == EXACT_Q5_0                              ? 22
                             : EXACT_TY == EXACT_Q5_1                              ? 24
                                                                                   : 34;

void exact_load8(uint64_t row, uint c, out float v[8]) {
    [[unroll]] for (uint k = 0; k < 8; k++) {
        v[k] = exact_value(EXACT_TY, row, 8 * c + k);
    }
}

#define MMVF_ROW_BYTES(n_in) (uint64_t((n_in) / 32) * EXACT_BLOCK_BYTES)
#define MMVF_LOAD8(row, c, v) exact_load8(row, c, v)

#include "mmvf.glsl"
