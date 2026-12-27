// The weight kernel that multiplies unquantized activations with a matrix of any weight type,
// CUDA's `ares_mmv_exact` (kernels/mmv_exact.cuh): `y[b] = W x[b]`, each weight decoded as ggml
// decodes it (weight_value.glsl), the sums f32. It is the float kernel (mmvf.glsl) with a decoder
// per value in place of the float loads, so the order of the sums is the float kernel's and a
// matrix gives the bits its decoded copy in F32 gives there. It reads the f32 section of the
// prepared activations, and the codebooks of the i-quants at `tables`. For the matrices the
// engine multiplies exactly whatever type the file stores them in: the stream mixers and the
// n-gram block of qwen4exp.
//
// build.rs makes one per quantized type (EXACT_TY, a ggml type id) and number of activation
// rows; the including file has included mmvq_common.glsl. A row starts on an even byte.
#include "weight_value.glsl"

void exact_load8(uint64_t row, uint c, uint64_t tables, out float v[8]) {
    [[unroll]] for (uint k = 0; k < 8; k++) {
        v[k] = weight_value(row, EXACT_TY, 8 * c + k, tables);
    }
}

#define MMVF_ROW_BYTES(n_in) weight_row_bytes(EXACT_TY, n_in)
#define MMVF_LOAD8(row, c, v) exact_load8(row, c, pc.tables, v)
// A matrix of NVFP4 has a factor of its own (fp4_scales.glsl).
#define MMVF_FACTOR (EXACT_TY == 40u ? pc.factor : 1.0)

#include "mmvf.glsl"
