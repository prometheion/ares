// Cosine and sine of an angle, correctly rounded to f32 on every driver, in 64-bit integers.
//
// GLSL's `sin` and `cos` are only accurate in [-pi, pi] (Vulkan gives them an absolute error
// of 2^-11 there and nothing outside), and a device need not have doubles, so the two kernels
// that turn by hundreds of radians (the rotary table of the language models, the image tower's
// rotation of query and key) compute in integers every device has:
// - the angle is kept in turns as a fraction of 2^64, so a multiplication by a position wraps
//   around the circle by itself and loses nothing;
// - sine and cosine of the remainder in [-pi/4, pi/4] are their Taylor series in fixed point
//   with 63 fraction bits, rounded once to f32.
// The result is the correctly rounded f32 of the exact value up to about 1e-10, on every
// driver. Included after `common.glsl` (it needs 64-bit integers).

// The high 64 bits of a * b.
uint64_t mulhi64(uint64_t a, uint64_t b) {
    const uint64_t al = a & 0xFFFFFFFFul;
    const uint64_t ah = a >> 32;
    const uint64_t bl = b & 0xFFFFFFFFul;
    const uint64_t bh = b >> 32;
    const uint64_t ll = al * bl;
    const uint64_t lh = al * bh;
    const uint64_t hl = ah * bl;
    const uint64_t mid = (ll >> 32) + (lh & 0xFFFFFFFFul) + (hl & 0xFFFFFFFFul);
    return ah * bh + (lh >> 32) + (hl >> 32) + (mid >> 32);
}

// 1 with 63 fraction bits, and the product of two numbers of that form (both at most 1).
const uint64_t ONE = 1ul << 63;
uint64_t mul63(uint64_t a, uint64_t b) { return mulhi64(a, b) << 1; }

// 1 / (2 pi) and pi / 4 as fractions of 2^64.
const uint64_t INV_TWO_PI = 0x28BE60DB9391054Aul;
const uint64_t QUARTER_PI = 0xC90FDAA22168C235ul;

// A number with 63 fraction bits (at most 1) as the nearest f32.
float from_q63(uint64_t v) {
    if (v == 0ul) {
        return 0.0;
    }
    const uint hi = uint(v >> 32);
    const int msb = hi != 0u ? 32 + findMSB(hi) : findMSB(uint(v));
    const float unit = uintBitsToFloat(uint(127 - 63) << 23);  // 2^-63
    if (msb <= 23) {
        return float(uint(v)) * unit;
    }
    const int shift = msb - 23;
    const uint64_t m = (v + (1ul << (shift - 1))) >> shift;  // 2^23 .. 2^24, exact as f32
    return float(uint(m)) * uintBitsToFloat(uint(127 + shift - 63) << 23);
}

// (cos, sin) of the angle that is `phase` turns, as a fraction of 2^64 (`phase = 2^64` is
// one full turn: the number wraps).
vec2 ares_cos_sin_turns(uint64_t phase) {
    // angle = quadrant * pi/2 + r with r in [-pi/4, pi/4).
    const uint64_t eighth = 1ul << 61;
    const uint64_t shifted = phase + eighth;
    const uint quadrant = uint(shifted >> 62);
    const uint64_t rem = shifted & ((1ul << 62) - 1ul);
    const bool negative = rem < eighth;
    const uint64_t magnitude = negative ? eighth - rem : rem - eighth;  // of r, in 2^-64 turns
    // |r| in radians with 63 fraction bits: (magnitude / 2^61) * pi / 4.
    const uint64_t x = mulhi64(magnitude << 2, QUARTER_PI);
    const uint64_t x2 = mul63(x, x);

    uint64_t s = ONE - mul63(x2, ONE / 156ul);
    s = ONE - mul63(mul63(x2, ONE / 110ul), s);
    s = ONE - mul63(mul63(x2, ONE / 72ul), s);
    s = ONE - mul63(mul63(x2, ONE / 42ul), s);
    s = ONE - mul63(mul63(x2, ONE / 20ul), s);
    s = ONE - mul63(mul63(x2, ONE / 6ul), s);
    const float sin_r = from_q63(mul63(x, s)) * (negative ? -1.0 : 1.0);

    uint64_t c = ONE - mul63(x2, ONE / 182ul);
    c = ONE - mul63(mul63(x2, ONE / 132ul), c);
    c = ONE - mul63(mul63(x2, ONE / 90ul), c);
    c = ONE - mul63(mul63(x2, ONE / 56ul), c);
    c = ONE - mul63(mul63(x2, ONE / 30ul), c);
    c = ONE - mul63(mul63(x2, ONE / 12ul), c);
    const float cos_r = from_q63(ONE - mul63(x2 >> 1, c));

    vec2 cs;
    switch (quadrant) {
    case 0u:
        cs = vec2(cos_r, sin_r);
        break;
    case 1u:
        cs = vec2(-sin_r, cos_r);
        break;
    case 2u:
        cs = vec2(-cos_r, -sin_r);
        break;
    default:
        cs = vec2(sin_r, -cos_r);
        break;
    }
    return cs;
}

// (cos, sin) of an angle in radians, `0 <= angle < 2^24`, as the f32 it is (exact: the
// angle's own value, not a decimal). The angle in turns is its 24-bit significand times 1 / (2 pi)
// as a fraction of 2^64, shifted by its exponent: a product of 88 bits whose low 64 bits
// (after the shift) are the phase. 1 / (2 pi) is cut at 2^-64 turns, so the phase is off by at
// most `angle` times 2^-64 turns, below 1e-12 radians for any angle of the range.
vec2 ares_cos_sin(float angle) {
    int exponent = 0;
    const float fraction = frexp(angle, exponent);  // angle = fraction * 2^exponent
    const uint64_t significand = uint64_t(uint(fraction * 16777216.0));  // exact, < 2^24
    // angle = significand * 2^(exponent - 24), and exponent <= 24: a shift right by `drop`.
    const uint drop = uint(24 - exponent);
    const uint64_t low = significand * INV_TWO_PI;  // the low 64 bits of the 88-bit product
    const uint64_t high = mulhi64(significand, INV_TWO_PI);
    uint64_t phase;
    if (drop == 0u) {
        phase = low;
    } else if (drop < 64u) {
        phase = (low >> drop) | (high << (64u - drop));
    } else if (drop < 128u) {
        phase = high >> (drop - 64u);
    } else {
        phase = 0ul;
    }
    return ares_cos_sin_turns(phase);
}
