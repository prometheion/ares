// IEEE binary64 in 64-bit integers, rounded to nearest even, for devices without `shaderFloat64`:
// a value is the bits of the double. Subnormal numbers, infinities and signed zeros are the
// standard's; a NaN is some quiet NaN. `src/soft_double.rs` is this file on the host, function for
// function, where a test holds it to the processor's doubles.
//
// Between unpacking and rounding a number is (-1)^sign * sig / 2^63 * 2^e with `sig` a 64-bit
// integer, whose lowest bit also stands for everything below it that was not zero ("sticky"): 53
// bits are kept, so the ten and more below them are enough for the rounding to be right.
#ifndef ARES_SOFT_DOUBLE_ARITHMETIC
#define ARES_SOFT_DOUBLE_ARITHMETIC

const uint64_t SD_SIGN = 0x8000000000000000UL;
const uint64_t SD_INF = 0x7ff0000000000000UL;
const uint64_t SD_NAN = 0x7ff8000000000000UL;

bool sd_is_nan(uint64_t a) { return (a & ~SD_SIGN) > SD_INF; }
bool sd_is_inf(uint64_t a) { return (a & ~SD_SIGN) == SD_INF; }
bool sd_is_zero(uint64_t a) { return (a & ~SD_SIGN) == 0ul; }
uint64_t sd_neg(uint64_t a) { return a ^ SD_SIGN; }

// The highest set bit of v, which is not 0.
int sd_top_bit(uint64_t v) {
    const uint high = uint(v >> 32);
    return high != 0u ? 32 + findMSB(high) : findMSB(uint(v));
}

// v >> n with the bits shifted out kept as one sticky bit.
uint64_t sd_shift_sticky(uint64_t v, int n) {
    if (n <= 0) {
        return v;
    }
    if (n >= 64) {
        return v != 0ul ? 1ul : 0ul;
    }
    return (v >> n) | ((v << (64 - n)) != 0ul ? 1ul : 0ul);
}

// The double nearest to sig / 2^63 * 2^e, with the sign bit `sign`; `sig` need not have its top
// bit set.
uint64_t sd_round(uint64_t sign, int e, uint64_t sig) {
    if (sig == 0ul) {
        return sign;
    }
    const int up = 63 - sd_top_bit(sig);
    sig <<= up;
    e -= up;
    int biased = e + 1023;
    if (biased <= 0) {
        // Below the normal numbers: fewer bits are kept.
        sig = sd_shift_sticky(sig, 1 - biased);
        biased = 0;
    }
    uint64_t kept = sig >> 11;
    const uint rest = uint(sig) & 0x7ffu;
    if (rest > 0x400u || (rest == 0x400u && (uint(kept) & 1u) != 0u)) {
        kept += 1ul;
    }
    // `kept` has the implicit bit in place for a normal number, which adds one to the exponent
    // field, and so does a carry out of the rounding.
    if (biased >= 0x7ff) {
        return sign | SD_INF;
    }
    const uint64_t field = biased > 0 ? uint64_t(biased - 1) << 52 : 0ul;
    const uint64_t bits = field + kept;
    return sign | (bits >= SD_INF ? SD_INF : bits);
}

// A finite number other than 0 as (e, sig), the top bit of sig set.
void sd_unpack(uint64_t a, out int e, out uint64_t sig) {
    const uint field = uint(a >> 52) & 0x7ffu;
    const uint64_t fraction = a & 0x000fffffffffffffUL;
    if (field != 0u) {
        e = int(field) - 1023;
        sig = (fraction | 0x0010000000000000UL) << 11;
    } else {
        const int up = 63 - sd_top_bit(fraction);
        e = -1022 + 11 - up;
        sig = fraction << up;
    }
}

uint64_t sd_add(uint64_t a, uint64_t b) {
    if (sd_is_nan(a) || sd_is_nan(b)) {
        return SD_NAN;
    }
    if (sd_is_inf(a)) {
        return sd_is_inf(b) && a != b ? SD_NAN : a;
    }
    if (sd_is_inf(b)) {
        return b;
    }
    if (sd_is_zero(a)) {
        // +0 + -0 is +0.
        return sd_is_zero(b) ? (a & b) : b;
    }
    if (sd_is_zero(b)) {
        return a;
    }
    if ((a & ~SD_SIGN) < (b & ~SD_SIGN)) {
        const uint64_t swap = a;
        a = b;
        b = swap;
    }
    int ea, eb;
    uint64_t sa, sb;
    sd_unpack(a, ea, sa);
    sd_unpack(b, eb, sb);
    // One bit of room for the carry: the 11 lowest bits are 0, so nothing is lost.
    sa >>= 1;
    sb = sd_shift_sticky(sb >> 1, ea - eb);
    const uint64_t sign = a & SD_SIGN;
    if (((a ^ b) & SD_SIGN) == 0ul) {
        return sd_round(sign, ea + 1, sa + sb);
    }
    // Equal numbers cancel to +0.
    return sa == sb ? 0ul : sd_round(sign, ea + 1, sa - sb);
}

uint64_t sd_mul(uint64_t a, uint64_t b) {
    const uint64_t sign = (a ^ b) & SD_SIGN;
    if (sd_is_nan(a) || sd_is_nan(b)) {
        return SD_NAN;
    }
    if (sd_is_inf(a) || sd_is_inf(b)) {
        return sd_is_zero(a) || sd_is_zero(b) ? SD_NAN : sign | SD_INF;
    }
    if (sd_is_zero(a) || sd_is_zero(b)) {
        return sign;
    }
    int ea, eb;
    uint64_t sa, sb;
    sd_unpack(a, ea, sa);
    sd_unpack(b, eb, sb);
    // The upper 64 bits of the product of 128, by its four products of 32.
    const uint64_t a0 = sa & 0xffffffffUL, a1 = sa >> 32;
    const uint64_t b0 = sb & 0xffffffffUL, b1 = sb >> 32;
    const uint64_t p00 = a0 * b0, p01 = a0 * b1, p10 = a1 * b0;
    const uint64_t middle = (p00 >> 32) + (p01 & 0xffffffffUL) + (p10 & 0xffffffffUL);
    const uint64_t high = a1 * b1 + (p01 >> 32) + (p10 >> 32) + (middle >> 32);
    const bool rest = ((middle & 0xffffffffUL) | (p00 & 0xffffffffUL)) != 0ul;
    return sd_round(sign, ea + eb + 1, high | (rest ? 1ul : 0ul));
}

uint64_t sd_div(uint64_t a, uint64_t b) {
    const uint64_t sign = (a ^ b) & SD_SIGN;
    if (sd_is_nan(a) || sd_is_nan(b)) {
        return SD_NAN;
    }
    if (sd_is_inf(a)) {
        return sd_is_inf(b) ? SD_NAN : sign | SD_INF;
    }
    if (sd_is_inf(b)) {
        return sign;
    }
    if (sd_is_zero(b)) {
        return sd_is_zero(a) ? SD_NAN : sign | SD_INF;
    }
    if (sd_is_zero(a)) {
        return sign;
    }
    int ea, eb;
    uint64_t rest, divisor;
    sd_unpack(a, ea, rest);
    sd_unpack(b, eb, divisor);
    // 56 bits of the quotient, one at a time: the rest stays below 2^64.
    rest >>= 1;
    divisor >>= 1;
    uint64_t quotient = 0ul;
    for (uint i = 0u; i < 56u; ++i) {
        quotient <<= 1;
        if (rest >= divisor) {
            rest -= divisor;
            quotient |= 1ul;
        }
        rest <<= 1;
    }
    return sd_round(sign, ea - eb, (quotient << 8) | (rest != 0ul ? 1ul : 0ul));
}

uint64_t sd_sqrt(uint64_t a) {
    if (sd_is_nan(a) || sd_is_zero(a)) {
        return a;
    }
    if ((a & SD_SIGN) != 0ul) {
        return SD_NAN;
    }
    if (sd_is_inf(a)) {
        return a;
    }
    int e;
    uint64_t sig;
    sd_unpack(a, e, sig);
    // The number is radicand / 2^62 * 2^even, the radicand from 2^62 to 2^64: two of its bits
    // and one of the root at a time.
    const int odd = e & 1;
    uint64_t radicand = odd != 0 ? sig : sig >> 1;
    uint64_t root = 0ul, rest = 0ul;
    for (uint i = 0u; i < 56u; ++i) {
        rest = (rest << 2) | (radicand >> 62);
        radicand <<= 2;
        const uint64_t trial = (root << 2) | 1ul;
        root <<= 1;
        if (rest >= trial) {
            rest -= trial;
            root |= 1ul;
        }
    }
    return sd_round(0ul, (e - odd) / 2, (root << 8) | (rest != 0ul ? 1ul : 0ul));
}

// The largest integer not above a.
uint64_t sd_floor(uint64_t a) {
    const int e = int(uint(a >> 52) & 0x7ffu) - 1023;
    if (e >= 52) {
        return a;
    }
    const bool negative = (a & SD_SIGN) != 0ul;
    if (e < 0) {
        return sd_is_zero(a) || !negative ? (a & SD_SIGN) : 0xbff0000000000000UL;
    }
    const uint64_t below = 0x000fffffffffffffUL >> e;
    if ((a & below) == 0ul) {
        return a;
    }
    // Away from zero for a negative number: the carry may go into the exponent, as it should.
    return (negative ? a + below : a) & ~below;
}

bool sd_less(uint64_t a, uint64_t b) {
    if (sd_is_nan(a) || sd_is_nan(b) || (sd_is_zero(a) && sd_is_zero(b))) {
        return false;
    }
    const bool na = (a & SD_SIGN) != 0ul, nb = (b & SD_SIGN) != 0ul;
    return na != nb ? na : (na ? b < a : a < b);
}

bool sd_less_equal(uint64_t a, uint64_t b) {
    if (sd_is_nan(a) || sd_is_nan(b)) {
        return false;
    }
    return !sd_less(b, a);
}

uint64_t sd_from_u64(uint64_t v) { return sd_round(0ul, 63, v); }

// The double equal to the float whose bits are `v`.
uint64_t sd_from_f32(uint v) {
    const uint64_t sign = uint64_t(v & 0x80000000u) << 32;
    const uint field = (v >> 23) & 0xffu, fraction = v & 0x007fffffu;
    if (field == 0xffu) {
        return fraction != 0u ? SD_NAN : sign | SD_INF;
    }
    if (field == 0u) {
        return sd_round(sign, 63 - 149, uint64_t(fraction));
    }
    return sign | (uint64_t(field + 896u) << 52) | (uint64_t(fraction) << 29);
}

// The bits of the float nearest to a.
uint sd_to_f32(uint64_t a) {
    const uint sign = uint(a >> 32) & 0x80000000u;
    if (sd_is_nan(a)) {
        return 0x7fc00000u;
    }
    if (sd_is_inf(a)) {
        return sign | 0x7f800000u;
    }
    if (sd_is_zero(a)) {
        return sign;
    }
    int e;
    uint64_t sig;
    sd_unpack(a, e, sig);
    int biased = e + 127;
    if (biased <= 0) {
        sig = sd_shift_sticky(sig, 1 - biased);
        biased = 0;
    }
    if (biased >= 0xff) {
        return sign | 0x7f800000u;
    }
    uint kept = uint(sig >> 40);
    const uint64_t rest = sig & 0xffffffffffUL;
    if (rest > 0x8000000000UL || (rest == 0x8000000000UL && (kept & 1u) != 0u)) {
        kept += 1u;
    }
    return sign | ((biased > 0 ? uint(biased - 1) << 23 : 0u) + kept);
}

// a without its fraction, for 0 <= a < 2^32.
uint sd_to_u32(uint64_t a) {
    const int e = int(uint(a >> 52) & 0x7ffu) - 1023;
    if (e < 0) {
        return 0u;
    }
    return uint((((a & 0x000fffffffffffffUL) | 0x0010000000000000UL) << 11) >> (63 - e));
}

// The same for -2^31 < a < 2^31.
int sd_to_i32(uint64_t a) {
    const int magnitude = int(sd_to_u32(a & ~SD_SIGN));
    return (a & SD_SIGN) != 0ul ? -magnitude : magnitude;
}

#endif
