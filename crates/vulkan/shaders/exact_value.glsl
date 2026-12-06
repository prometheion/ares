// The value i of a row of weights at `row`, decoded as ggml decodes it, for the types whose
// rows the engine multiplies exactly or decodes on the device (q4_ngram_decode.comp, mmvx.glsl):
// the floats and the types of 32-value blocks Q4_0, Q4_1, Q5_0, Q5_1, Q8_0 and IQ4_NL, by their
// ggml type id. Bytes are read one at a time, so a row may start on any byte. The including file
// has included mmvq_common.glsl (for `ld1`).
#include "iq_tables.glsl"

#define EXACT_F32 0u
#define EXACT_F16 1u
#define EXACT_Q4_0 2u
#define EXACT_Q4_1 3u
#define EXACT_Q5_0 6u
#define EXACT_Q5_1 7u
#define EXACT_Q8_0 8u
#define EXACT_IQ4_NL 20u
#define EXACT_BF16 30u

uint byte_at(uint64_t a) { return ld1(a); }
uint half_at(uint64_t a) { return byte_at(a) | (byte_at(a + 1) << 8); }
float f16_at(uint64_t a) { return unpackHalf2x16(half_at(a)).x; }
uint word_at(uint64_t a) { return half_at(a) | (half_at(a + 2) << 16); }

// The 4-bit code of value j (0..31) of a block whose 16 bytes of codes are at `qs`: the low
// nibbles hold values 0..15, the high ones 16..31.
uint nibble(uint64_t qs, uint j) {
    return j < 16 ? (byte_at(qs + j) & 0xFu) : (byte_at(qs + j - 16) >> 4);
}

float exact_value(uint ty, uint64_t row, uint i) {
    switch (ty) {
    case 0:  // F32
        return uintBitsToFloat(word_at(row + 4 * i));
    case 1:  // F16
        return f16_at(row + 2 * i);
    case 30:  // BF16
        return uintBitsToFloat(half_at(row + 2 * i) << 16);
    default:
        break;
    }
    const uint j = i & 31u;
    const uint b = i >> 5;
    switch (ty) {
    case 2: {  // Q4_0: f16 d, 16 bytes of codes; d * (q - 8)
        const uint64_t blk = row + 18 * uint64_t(b);
        return f16_at(blk) * float(int(nibble(blk + 2, j)) - 8);
    }
    case 3: {  // Q4_1: f16 d, f16 m, 16 bytes; d * q + m
        const uint64_t blk = row + 20 * uint64_t(b);
        precise float v = f16_at(blk) * float(nibble(blk + 4, j)) + f16_at(blk + 2);
        return v;
    }
    case 6: {  // Q5_0: f16 d, 32 high bits, 16 bytes; d * (q - 16)
        const uint64_t blk = row + 22 * uint64_t(b);
        const uint q = nibble(blk + 6, j) | (((word_at(blk + 2) >> j) & 1u) << 4);
        return f16_at(blk) * float(int(q) - 16);
    }
    case 7: {  // Q5_1: f16 d, f16 m, 32 high bits, 16 bytes; d * q + m
        const uint64_t blk = row + 24 * uint64_t(b);
        const uint q = nibble(blk + 8, j) | (((word_at(blk + 4) >> j) & 1u) << 4);
        precise float v = f16_at(blk) * float(q) + f16_at(blk + 2);
        return v;
    }
    case 8: {  // Q8_0: f16 d, 32 signed bytes
        const uint64_t blk = row + 34 * uint64_t(b);
        return f16_at(blk) * float(int(byte_at(blk + 2 + j) << 24) >> 24);
    }
    case 20: {  // IQ4_NL: f16 d, 16 bytes of indices into the 16 levels
        const uint64_t blk = row + 18 * uint64_t(b);
        return f16_at(blk) * float(ares_kvalues_iq4nl[nibble(blk + 2, j)]);
    }
    default:
        return uintBitsToFloat(0x7fc00000u);
    }
}

