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

#if ARES_NARROW && (EXACT_TY == 8 || EXACT_TY == 12 || EXACT_TY == 13 || EXACT_TY == 14)
#define EXACT_EIGHT 1
// The same values, of a type whose eight neighbours share their scales: every load is a message of
// its own to the devices that run narrow warps (mmvq_common.glsl), so the codes are read eight at
// once and the scales once. The arithmetic of a value is weight_value's.
uint byte_of(uvec2 eight, uint k) { return (eight[k >> 2] >> (8 * (k & 3u))) & 0xFFu; }

void exact_eight(uint64_t row, uint j, out float v[8]) {
#if EXACT_TY == 8
    const uint64_t b = row + uint64_t(j >> 5) * 34;
    const uvec2 q = ld8_a2(b + 2 + (j & 31u));
    const float d = f16_at(b);
    [[unroll]] for (uint k = 0; k < 8; k++) {
        v[k] = float(s8(byte_of(q, k))) * d;
    }
#elif EXACT_TY == 14
    const uint64_t b = row + uint64_t(j >> 8) * 210;
    const uint half_ = (j >> 7) & 1u;
    const uint part = (j >> 5) & 3u;
    const uint l = j & 31u;
    const uvec2 low = ld8_a2(b + half_ * 64 + l + 32 * (part & 1u));
    const uvec2 high = ld8_a2(b + 128 + half_ * 32 + l);
    const int sc = s8(ld1(b + 192 + half_ * 8 + (l >> 4) + 2 * part));
    const float scale = f16_at(b + 208) * float(sc);
    [[unroll]] for (uint k = 0; k < 8; k++) {
        const uint nib = (byte_of(low, k) >> (part >= 2 ? 4 : 0)) & 0xFu;
        const uint hi = (byte_of(high, k) >> (2 * part)) & 3u;
        v[k] = scale * float(int(nib | (hi << 4)) - 32);
    }
#else
    const uint64_t b = row + uint64_t(j >> 8) * (EXACT_TY == 12 ? 144 : 176);
    const uint chunk = (j >> 6) & 3u;
    const bool high = (j & 63u) >= 32;
    const uint l = j & 31u;
    uint sc, mn;
    k4_scale_min(b + 4, 2 * chunk + (high ? 1u : 0u), sc, mn);
    const uvec2 q = ld8_a2(b + (EXACT_TY == 12 ? 16 : 48) + chunk * 32 + l);
#if EXACT_TY == 13
    const uvec2 bits = ld8_a2(b + 16 + l);
#endif
    const float d = f16_at(b), dmin = f16_at(b + 2);
    [[unroll]] for (uint k = 0; k < 8; k++) {
        uint code = (byte_of(q, k) >> (high ? 4 : 0)) & 0xFu;
#if EXACT_TY == 13
        code |= ((byte_of(bits, k) >> (2 * chunk + (high ? 1u : 0u))) & 1u) << 4;
#endif
        precise float y = d * float(sc) * float(code) - dmin * float(mn);
        v[k] = y;
    }
#endif
}
#endif

void exact_load8(uint64_t row, uint c, uint64_t tables, out float v[8]) {
#ifdef EXACT_EIGHT
    exact_eight(row, 8 * c, v);
#else
    [[unroll]] for (uint k = 0; k < 8; k++) {
        v[k] = weight_value(row, EXACT_TY, 8 * c + k, tables);
    }
#endif
}

#define MMVF_ROW_BYTES(n_in) weight_row_bytes(EXACT_TY, n_in)
#define MMVF_LOAD8(row, c, v) exact_load8(row, c, pc.tables, v)
// A matrix of NVFP4 has a factor of its own (fp4_scales.glsl).
#define MMVF_FACTOR (EXACT_TY == 40u ? pc.factor : 1.0)

#include "mmvf.glsl"
