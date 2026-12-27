// The values of a weight row in every weight type a GGUF file can carry, one value at a time:
// `weight_value(row, ty, j, tables)`, value `j` of the row at `row` stored in type `ty` (a ggml
// type id), and `weight_row_bytes(ty, n)`, the bytes of a row of `n` values. The layouts are those
// of ggml's dequantize_row_* functions, which `ares_quant::dequantize` reproduces; CUDA's twin is
// `kernels/weight_value.cuh`. The decoders are plain functions of (row, value index), a handful of
// byte loads per value and no shared memory, made for kernels that touch a few values per
// invocation: the embedding gather (layer_embed_gather.comp), the n-gram rows
// (q4_ngram_decode.comp) and the weight kernel that multiplies unquantized activations with any
// type (mmvx.glsl). The codebooks are those of the weight kernels (iq_tables.glsl; the large ones
// are read from `tables`, the buffer the host uploads for them) and the scales of the 4-bit floats
// are theirs too (fp4_scales.glsl).
//
// A value computes as ggml computes it, each product and sum rounded on its own: the values with
// an offset (`d * q + m`, and the K types' `d * sc * q - dmin * m`) are `precise`, so that no
// compiler fuses them. A row starts on an even byte (the f16 scales are read as 16-bit words);
// MXFP4's blocks are read a byte at a time. The including file has included mmvq_common.glsl.
#include "iq_tables.glsl"
#include "fp4_scales.glsl"

float f16_at(uint64_t a) { return half_of(ld2(a)); }
int s8(uint b) { return int(b << 24) >> 24; }
// Four bytes from any address.
uint ld4_b(uint64_t a) { return ld1(a) | (ld1(a + 1) << 8) | (ld1(a + 2) << 16) | (ld1(a + 3) << 24); }

// The 6-bit scale of sub-block s (0..15) of a Q3_K block: four low bits from `scales[s % 8]`
// (low nibble for s < 8, high nibble after) and two high bits from `scales[8 + s % 4]`.
int q3k_scale(uint64_t scales, uint s) {
    const uint low = s < 8 ? (ld1(scales + s) & 0xFu) : (ld1(scales + s - 8) >> 4);
    const uint high = (ld1(scales + 8 + (s & 3u)) >> (2 * (s >> 2))) & 3u;
    return int(low | (high << 4)) - 32;
}

// Scale and minimum of sub-block j (0..7) of a Q4_K or Q5_K block (ggml's get_scale_min_k4).
void k4_scale_min(uint64_t q, uint j, out uint sc, out uint mn) {
    if (j < 4) {
        sc = ld1(q + j) & 63u;
        mn = ld1(q + j + 4) & 63u;
    } else {
        sc = (ld1(q + j + 4) & 0xFu) | ((ld1(q + j - 4) >> 6) << 4);
        mn = (ld1(q + j + 4) >> 4) | ((ld1(q + j) >> 6) << 4);
    }
}

// Byte k (0..7) of an entry of a codebook of 8 magnitudes.
float grid_byte(uvec2 entry, uint k) {
    return float(((k < 4u ? entry.x : entry.y) >> (8u * (k & 3u))) & 0xFFu);
}

// -1 or +1 by bit k of the sign byte (ggml's kmask_iq2xs).
float sign_of(uint signs, uint k) { return ((signs >> k) & 1u) != 0u ? -1.0 : 1.0; }

// The sign byte for a 7-bit index (the table of ggml's ksigns_iq2xs, as the kernels compute it):
// bit 7 makes the number of negative values even.
uint ksigns(uint v7) { return v7 ^ ((bitCount(v7) & 1u) << 7); }

// The scale of the 16 values l (0..3 is the group of 8) of a 32-value sub-block of IQ2_XS and
// IQ2_S: two 4-bit scales in a byte, the low one for the first 16 values.
float iq2_scale(float d, uint scales, uint l) {
    return d * (0.5 + float((scales >> (4u * (l >> 1))) & 0xFu)) * 0.25;
}

// Value k (0..7) of an IQ1 codebook entry: the table keeps 2 bits per value, value + 1.
float iq1_grid(uint64_t tables, uint index, uint k) {
    return float(int((ld2(tables + TBL_IQ1S + 2 * uint64_t(index)) >> (2u * k)) & 3u) - 1);
}

// Value `j` of the row at `row` stored in type `ty` (a ggml type id); NaN for a type that holds
// no weights.
float weight_value(uint64_t row, uint ty, uint j, uint64_t tables) {
    switch (ty) {
    case 0u:  // F32
        return uintBitsToFloat(ld4_a2(row + 4 * uint64_t(j)));
    case 1u:  // F16
        return f16_at(row + 2 * uint64_t(j));
    case 30u:  // BF16
        return uintBitsToFloat(ld2(row + 2 * uint64_t(j)) << 16);
    case 2u: {  // Q4_0: 18 bytes, d, 16 bytes of nibbles (low nibbles are values 0..15)
        const uint64_t b = row + uint64_t(j >> 5) * 18;
        const uint jj = j & 31u;
        const uint q = ld1(b + 2 + (jj & 15u));
        const int nib = int(jj < 16 ? (q & 0xFu) : (q >> 4));
        return float(nib - 8) * f16_at(b);
    }
    case 3u: {  // Q4_1: 20 bytes, d, m
        const uint64_t b = row + uint64_t(j >> 5) * 20;
        const uint jj = j & 31u;
        const uint q = ld1(b + 4 + (jj & 15u));
        const uint nib = jj < 16 ? (q & 0xFu) : (q >> 4);
        precise float v = float(nib) * f16_at(b) + f16_at(b + 2);
        return v;
    }
    case 6u: {  // Q5_0: 22 bytes, d, qh (32 bits), 16 bytes of nibbles
        const uint64_t b = row + uint64_t(j >> 5) * 22;
        const uint jj = j & 31u;
        const uint qh = ld4_b(b + 2);
        const uint q = ld1(b + 6 + (jj & 15u));
        const uint nib = jj < 16 ? (q & 0xFu) : (q >> 4);
        const uint hi = (qh >> jj) & 1u;
        return float(int(nib | (hi << 4)) - 16) * f16_at(b);
    }
    case 7u: {  // Q5_1: 24 bytes, d, m, qh, nibbles
        const uint64_t b = row + uint64_t(j >> 5) * 24;
        const uint jj = j & 31u;
        const uint qh = ld4_b(b + 4);
        const uint q = ld1(b + 8 + (jj & 15u));
        const uint nib = jj < 16 ? (q & 0xFu) : (q >> 4);
        const uint hi = (qh >> jj) & 1u;
        precise float v = float(nib | (hi << 4)) * f16_at(b) + f16_at(b + 2);
        return v;
    }
    case 8u: {  // Q8_0: 34 bytes, d, 32 int8
        const uint64_t b = row + uint64_t(j >> 5) * 34;
        return float(s8(ld1(b + 2 + (j & 31u)))) * f16_at(b);
    }
    case 10u: {  // Q2_K: 84 bytes, scales[16], qs[64], d, dmin
        const uint64_t b = row + uint64_t(j >> 8) * 84;
        const uint jj = j & 255u;
        const uint half_ = jj >> 7;
        const uint within = jj & 127u;
        const uint group = within >> 5;
        const uint l = within & 31u;
        const uint sc = ld1(b + half_ * 8 + group * 2 + (l >> 4));
        const uint q = (ld1(b + 16 + half_ * 32 + l) >> (2 * group)) & 3u;
        const float d = f16_at(b + 80);
        const float dmin = f16_at(b + 82);
        precise float v = d * float(sc & 0xFu) * float(q) - dmin * float(sc >> 4);
        return v;
    }
    case 11u: {  // Q3_K: 110 bytes, hmask[32], qs[64], scales[12], d
        const uint64_t b = row + uint64_t(j >> 8) * 110;
        const uint jj = j & 255u;
        const uint half_ = jj >> 7;
        const uint within = jj & 127u;
        const uint group = within >> 5;
        const uint l = within & 31u;
        const uint s = half_ * 8 + group * 2 + (l >> 4);
        const float dl = f16_at(b + 108) * float(q3k_scale(b + 96, s));
        const int low = int((ld1(b + 32 + half_ * 32 + l) >> (2 * group)) & 3u);
        const uint high = (ld1(b + l) >> (half_ * 4 + group)) & 1u;
        return dl * float(low - (high != 0u ? 0 : 4));
    }
    case 12u: {  // Q4_K: 144 bytes, d, dmin, scales[12], qs[128]
        const uint64_t b = row + uint64_t(j >> 8) * 144;
        const uint jj = j & 255u;
        const uint chunk = jj >> 6;
        const uint within = jj & 63u;
        const bool high = within >= 32;
        uint sc, mn;
        k4_scale_min(b + 4, 2 * chunk + (high ? 1u : 0u), sc, mn);
        const uint q = ld1(b + 16 + chunk * 32 + (within & 31u));
        const float v = float(high ? (q >> 4) : (q & 0xFu));
        precise float y = f16_at(b) * float(sc) * v - f16_at(b + 2) * float(mn);
        return y;
    }
    case 13u: {  // Q5_K: 176 bytes, d, dmin, scales[12], qh[32], qs[128]
        const uint64_t b = row + uint64_t(j >> 8) * 176;
        const uint jj = j & 255u;
        const uint chunk = jj >> 6;
        const uint within = jj & 63u;
        const bool high = within >= 32;
        const uint l = within & 31u;
        uint sc, mn;
        k4_scale_min(b + 4, 2 * chunk + (high ? 1u : 0u), sc, mn);
        const uint q = ld1(b + 48 + chunk * 32 + l);
        const uint bit = (ld1(b + 16 + l) >> (2 * chunk + (high ? 1u : 0u))) & 1u;
        const float v = float((high ? (q >> 4) : (q & 0xFu)) + (bit != 0u ? 16u : 0u));
        precise float y = f16_at(b) * float(sc) * v - f16_at(b + 2) * float(mn);
        return y;
    }
    case 14u: {  // Q6_K: 210 bytes, ql[128], qh[64], scales[16] (int8), d
        const uint64_t b = row + uint64_t(j >> 8) * 210;
        const uint jj = j & 255u;
        const uint half_ = jj >> 7;
        const uint within = jj & 127u;
        const uint part = within >> 5;  // 0..3: values l, l + 32, l + 64, l + 96
        const uint l = within & 31u;
        const uint64_t ql = b + half_ * 64;
        const uint64_t qh = b + 128 + half_ * 32;
        const uint lo = (part & 1u) != 0u ? ld1(ql + l + 32) : ld1(ql + l);
        const uint nib = part >= 2 ? (lo >> 4) : (lo & 0xFu);
        const uint hi = (ld1(qh + l) >> (2 * part)) & 3u;
        const int q = int(nib | (hi << 4)) - 32;
        const int sc = s8(ld1(b + 192 + half_ * 8 + (l >> 4) + 2 * part));
        return f16_at(b + 208) * float(sc) * float(q);
    }
    case 20u: {  // IQ4_NL: 18 bytes, d, 16 bytes of nibbles through a table
        const uint64_t b = row + uint64_t(j >> 5) * 18;
        const uint jj = j & 31u;
        const uint q = ld1(b + 2 + (jj & 15u));
        const uint nib = jj < 16 ? (q & 0xFu) : (q >> 4);
        return f16_at(b) * float(ares_kvalues_iq4nl[nib]);
    }
    case 23u: {  // IQ4_XS: 136 bytes, d, scales_h (16 bits), scales_l[4], qs[128]
        const uint64_t b = row + uint64_t(j >> 8) * 136;
        const uint jj = j & 255u;
        const uint ib = jj >> 5;
        const uint jb = jj & 31u;
        const uint scales_h = ld2(b + 2);
        const int ls = int(((ld1(b + 4 + (ib >> 1)) >> (4 * (ib & 1u))) & 0xFu) |
                           (((scales_h >> (2 * ib)) & 3u) << 4));
        const uint q = ld1(b + 8 + ib * 16 + (jb & 15u));
        const uint nib = jb < 16 ? (q & 0xFu) : (q >> 4);
        return f16_at(b) * float(ls - 32) * float(ares_kvalues_iq4nl[nib]);
    }
    case 16u: {  // IQ2_XXS: 66 bytes, d, per 32 values 4 codebook indices and a word of 4 sign indices + scale
        const uint64_t b = row + uint64_t(j >> 8) * 66;
        const uint jj = j & 255u;
        const uint ib32 = jj >> 5;
        const uint l = (jj >> 3) & 3u;
        const uint k = jj & 7u;
        const uint aux = ld4_a2(b + 6 + 8 * ib32);
        const float db = f16_at(b) * (0.5 + float(aux >> 28)) * 0.25;
        const uvec2 grid = ld8(tables + TBL_IQ2XXS + 8 * uint64_t(ld1(b + 2 + 8 * ib32 + l)));
        return db * grid_byte(grid, k) * sign_of(ksigns((aux >> (7 * l)) & 127u), k);
    }
    case 17u: {  // IQ2_XS: 74 bytes, d, 32 x (9-bit index, 7-bit sign index), 8 scale bytes
        const uint64_t b = row + uint64_t(j >> 8) * 74;
        const uint jj = j & 255u;
        const uint ib32 = jj >> 5;
        const uint l = (jj >> 3) & 3u;
        const uint k = jj & 7u;
        const uint q = ld2(b + 2 + 2 * (4 * ib32 + l));
        const float db = iq2_scale(f16_at(b), ld1(b + 66 + ib32), l);
        const uvec2 grid = ld8(tables + TBL_IQ2XS + 8 * uint64_t(q & 511u));
        return db * grid_byte(grid, k) * sign_of(ksigns(q >> 9), k);
    }
    case 22u: {  // IQ2_S: 82 bytes, d, qs[64] (indices, then sign bytes), qh[8], scales[8]
        const uint64_t b = row + uint64_t(j >> 8) * 82;
        const uint jj = j & 255u;
        const uint ib32 = jj >> 5;
        const uint l = (jj >> 3) & 3u;
        const uint k = jj & 7u;
        const uint idx = ld1(b + 2 + 4 * ib32 + l) | ((ld1(b + 66 + ib32) << (8 - 2 * l)) & 0x300u);
        const float db = iq2_scale(f16_at(b), ld1(b + 74 + ib32), l);
        const uvec2 grid = ld8(tables + TBL_IQ2S + 8 * uint64_t(idx));
        return db * grid_byte(grid, k) * sign_of(ld1(b + 34 + 4 * ib32 + l), k);
    }
    case 18u: {  // IQ3_XXS: 98 bytes, d, qs[64] (indices), per 32 values a word of 4 sign indices + scale
        const uint64_t b = row + uint64_t(j >> 8) * 98;
        const uint jj = j & 255u;
        const uint ib32 = jj >> 5;
        const uint l = (jj >> 3) & 3u;
        const uint k = jj & 7u;
        const uint aux = ld4_a2(b + 66 + 4 * ib32);
        const float db = f16_at(b) * (0.5 + float(aux >> 28)) * 0.5;
        const uint grid = ld4(tables + TBL_IQ3XXS + 4 * uint64_t(ld1(b + 2 + 8 * ib32 + 2 * l + (k >> 2))));
        return db * float((grid >> (8u * (k & 3u))) & 0xFFu) * sign_of(ksigns((aux >> (7 * l)) & 127u), k);
    }
    case 21u: {  // IQ3_S: 110 bytes, d, qs[64], qh[8], signs[32], scales[4]
        const uint64_t b = row + uint64_t(j >> 8) * 110;
        const uint jj = j & 255u;
        const uint ib32 = jj >> 5;
        const uint l = (jj >> 3) & 3u;
        const uint k = jj & 7u;
        const uint part = k >> 2;
        const uint scale = (ld1(b + 106 + (ib32 >> 1)) >> (4 * (ib32 & 1u))) & 0xFu;
        const float db = f16_at(b) * float(1 + 2 * scale);
        const uint idx = ld1(b + 2 + 8 * ib32 + 2 * l + part) | ((ld1(b + 66 + ib32) << (8 - 2 * l - part)) & 256u);
        const uint grid = ld4(tables + TBL_IQ3S + 4 * uint64_t(idx));
        return db * float((grid >> (8u * (k & 3u))) & 0xFFu) * sign_of(ld1(b + 74 + 4 * ib32 + l), k);
    }
    case 19u: {  // IQ1_S: 50 bytes, d, qs[32], qh[8] (u16: 4 x 3 index bits, 3-bit scale, delta sign)
        const uint64_t b = row + uint64_t(j >> 8) * 50;
        const uint jj = j & 255u;
        const uint ib = jj >> 5;
        const uint l = (jj >> 3) & 3u;
        const uint k = jj & 7u;
        const uint qh = ld2(b + 34 + 2 * ib);
        const float dl = f16_at(b) * float(2 * ((qh >> 12) & 7u) + 1);
        const float delta = (qh & 0x8000u) != 0u ? -0.125 : 0.125;
        const uint idx = ld1(b + 2 + 4 * ib + l) | (((qh >> (3 * l)) & 7u) << 8);
        return dl * (iq1_grid(tables, idx, k) + delta);
    }
    case 29u: {  // IQ1_M: 56 bytes, qs[32], qh[16], scales[8] (four u16 that also carry the f16 d)
        const uint64_t b = row + uint64_t(j >> 8) * 56;
        const uint jj = j & 255u;
        const uint ib = jj >> 5;
        const uint l = (jj >> 3) & 3u;
        const uint k = jj & 7u;
        const uint sc0 = ld2(b + 48);
        const uint sc1 = ld2(b + 50);
        const uint sc2 = ld2(b + 52);
        const uint sc3 = ld2(b + 54);
        const uint d_bits = (sc0 >> 12) | ((sc1 >> 8) & 0x00F0u) | ((sc2 >> 4) & 0x0F00u) | (sc3 & 0xF000u);
        const uint sc = ld2(b + 48 + 2 * (ib >> 1));
        const float dl = half_of(d_bits) * float(2 * ((sc >> (6 * (ib & 1u) + 3 * (l >> 1))) & 7u) + 1);
        const uint h = ld1(b + 32 + 2 * ib + (l >> 1));
        const uint idx = ld1(b + 4 * ib + l) | (((l & 1u) != 0u ? (h << 4) : (h << 8)) & 0x700u);
        const float delta = (h & ((l & 1u) != 0u ? 0x80u : 0x08u)) != 0u ? -0.125 : 0.125;
        return dl * (iq1_grid(tables, idx, k) + delta);
    }
    case 34u: {  // TQ1_0: 54 bytes, qs[48] (5 base-3 digits a byte), qh[4] (4 digits a byte), d
        const uint64_t b = row + uint64_t(j >> 8) * 54;
        const uint jj = j & 255u;
        // The digit planes: 5 of 32 bytes (values 0..159), 5 of 16 bytes (160..239), 4 of 4 bytes.
        uint digit, byte_;
        if (jj < 160u) {
            digit = jj >> 5;
            byte_ = ld1(b + (jj & 31u));
        } else if (jj < 240u) {
            digit = (jj - 160u) >> 4;
            byte_ = ld1(b + 32 + ((jj - 160u) & 15u));
        } else {
            digit = (jj - 240u) >> 2;
            byte_ = ld1(b + 48 + ((jj - 240u) & 3u));
        }
        uint pow3 = 1u;
        for (uint i = 0; i < digit; i++) {
            pow3 *= 3u;
        }
        // Times 3^digit moves the digit to the top of the byte's fraction; * 3 >> 8 reads it.
        const int trit = int((((byte_ * pow3) & 0xFFu) * 3u) >> 8) - 1;
        return float(trit) * f16_at(b + 52);
    }
    case 35u: {  // TQ2_0: 66 bytes, qs[64] (4 codes a byte, in planes of 32 bytes), d
        const uint64_t b = row + uint64_t(j >> 8) * 66;
        const uint jj = j & 255u;
        const uint code = (ld1(b + 32 * (jj >> 7) + (jj & 31u)) >> (2 * ((jj >> 5) & 3u))) & 3u;
        return float(int(code) - 1) * f16_at(b + 64);
    }
    case 39u: {  // MXFP4: 17 bytes, E8M0 scale, 16 bytes of nibbles through the E2M1 levels
        const uint64_t b = row + uint64_t(j >> 5) * 17;
        const uint jj = j & 31u;
        const uint q = ld1(b + 1 + (jj & 15u));
        const uint nib = jj < 16 ? (q & 0xFu) : (q >> 4);
        return float(ares_kvalues_mxfp4[nib]) * e8m0_half(ld1(b));
    }
    case 40u: {  // NVFP4: 36 bytes, 4 UE4M3 scales, 4 sub-blocks of 16 values in 8 bytes of nibbles
        const uint64_t b = row + uint64_t(j >> 6) * 36;
        const uint jj = j & 63u;
        const uint s = jj >> 4;
        const uint r = jj & 15u;
        const uint q = ld1(b + 4 + 8 * s + (r & 7u));
        const uint nib = r < 8 ? (q & 0xFu) : (q >> 4);
        return float(ares_kvalues_mxfp4[nib]) * ue4m3_half(ld1(b + s));
    }
    case 41u: {  // Q1_0: 18 bytes, d, 128 sign bits (set is +d)
        const uint64_t b = row + uint64_t(j >> 7) * 18;
        const uint jj = j & 127u;
        const float d = f16_at(b);
        return ((ld1(b + 2 + (jj >> 3)) >> (jj & 7u)) & 1u) != 0u ? d : -d;
    }
    case 42u: {  // Q2_0: 18 bytes, d, 64 codes of 2 bits (-1, 0, 1, 2 times d)
        const uint64_t b = row + uint64_t(j >> 6) * 18;
        const uint jj = j & 63u;
        const uint code = (ld1(b + 2 + (jj >> 2)) >> (2 * (jj & 3u))) & 3u;
        return float(int(code) - 1) * f16_at(b);
    }
    case 43u: {  // F8_E4M3: a sign, 4 exponent bits with bias 7, 3 mantissa bits; the largest is NaN
        const uint x = ld1(row + j);
        const uint exp_ = (x >> 3) & 0xFu;
        const uint man = x & 7u;
        if ((x & 0x7Fu) == 0x7Fu) {
            return uintBitsToFloat(0x7fc00000u);
        }
        const float magnitude =
            exp_ == 0u ? float(man) * (1.0 / 512.0) : uintBitsToFloat(((exp_ + 120u) << 23) | (man << 20));
        return (x & 0x80u) != 0u ? -magnitude : magnitude;
    }
    default:
        return uintBitsToFloat(0x7fc00000u);  // NaN: the host refuses unsupported types
    }
}

// The bytes of a row of `n` values of type `ty` (`n` whole blocks of it); 0 for a type that holds
// no weights.
uint64_t weight_row_bytes(uint ty, uint n) {
    uint values, bytes;
    switch (ty) {
    case 0u: values = 1u; bytes = 4u; break;      // F32
    case 1u: values = 1u; bytes = 2u; break;      // F16
    case 30u: values = 1u; bytes = 2u; break;     // BF16
    case 2u: values = 32u; bytes = 18u; break;    // Q4_0
    case 3u: values = 32u; bytes = 20u; break;    // Q4_1
    case 6u: values = 32u; bytes = 22u; break;    // Q5_0
    case 7u: values = 32u; bytes = 24u; break;    // Q5_1
    case 8u: values = 32u; bytes = 34u; break;    // Q8_0
    case 10u: values = 256u; bytes = 84u; break;  // Q2_K
    case 11u: values = 256u; bytes = 110u; break; // Q3_K
    case 12u: values = 256u; bytes = 144u; break; // Q4_K
    case 13u: values = 256u; bytes = 176u; break; // Q5_K
    case 14u: values = 256u; bytes = 210u; break; // Q6_K
    case 20u: values = 32u; bytes = 18u; break;   // IQ4_NL
    case 23u: values = 256u; bytes = 136u; break; // IQ4_XS
    case 16u: values = 256u; bytes = 66u; break;  // IQ2_XXS
    case 17u: values = 256u; bytes = 74u; break;  // IQ2_XS
    case 22u: values = 256u; bytes = 82u; break;  // IQ2_S
    case 18u: values = 256u; bytes = 98u; break;  // IQ3_XXS
    case 21u: values = 256u; bytes = 110u; break; // IQ3_S
    case 19u: values = 256u; bytes = 50u; break;  // IQ1_S
    case 29u: values = 256u; bytes = 56u; break;  // IQ1_M
    case 34u: values = 256u; bytes = 54u; break;  // TQ1_0
    case 35u: values = 256u; bytes = 66u; break;  // TQ2_0
    case 39u: values = 32u; bytes = 17u; break;   // MXFP4
    case 40u: values = 64u; bytes = 36u; break;   // NVFP4
    case 41u: values = 128u; bytes = 18u; break;  // Q1_0
    case 42u: values = 64u; bytes = 18u; break;   // Q2_0
    default: return 0ul;
    }
    return uint64_t(n / values) * bytes;
}
