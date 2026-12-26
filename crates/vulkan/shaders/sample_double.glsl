// The sampler's double precision (entropy and deviation of a set, dynamic temperature, mirostat's
// limit and exponent, the logarithm of a probability's divisor), for the kernels that finish a
// stage. Included after `sample_common.glsl`.
//
// Two forms of one arithmetic, IEEE binary64 rounded to nearest even, so that the text of a seed
// is the same on every device and on the host (`ares_sampler::arith`):
//
//   ARES_SOFT_DOUBLE 0   the device's `double` (`shaderFloat64`)
//   ARES_SOFT_DOUBLE 1   64-bit integers that hold the bits of a double, for a device without
//                        doubles (Intel's Xe, most phones): `soft_double.glsl`
//
// A kernel names the type `real64` and calls only the functions below: no operator on a
// `real64`, and every constant is a `DK(bits, value)`, of which one form takes the bits and the
// other the value (`src/soft_double.rs` checks that they agree). A row computes a few hundred of
// these operations at most, so their price in integers does not matter.
#ifndef ARES_SAMPLE_DOUBLE
#define ARES_SAMPLE_DOUBLE

#ifndef ARES_SOFT_DOUBLE
#define ARES_SOFT_DOUBLE 0
#endif

#if ARES_SOFT_DOUBLE

#include "soft_double.glsl"
#define real64 uint64_t
#define DK(bits, value) bits

real64 double_of(uint64_t v) { return v; }
uint64_t bits_of(real64 x) { return x; }
real64 dadd(real64 a, real64 b) { return sd_add(a, b); }
real64 dsub(real64 a, real64 b) { return sd_add(a, sd_neg(b)); }
real64 dmul(real64 a, real64 b) { return sd_mul(a, b); }
real64 ddiv(real64 a, real64 b) { return sd_div(a, b); }
real64 dsqrt(real64 a) { return sd_sqrt(a); }
real64 dneg(real64 a) { return sd_neg(a); }
real64 dfloor(real64 a) { return sd_floor(a); }
bool dless(real64 a, real64 b) { return sd_less(a, b); }
bool dless_equal(real64 a, real64 b) { return sd_less_equal(a, b); }
real64 d_from_u64(uint64_t v) { return sd_from_u64(v); }
real64 d_from_i32(int v) {
    return v < 0 ? sd_neg(sd_from_u64(uint64_t(-int64_t(v)))) : sd_from_u64(uint64_t(v));
}
real64 d_from_f32(float x) { return sd_from_f32(floatBitsToUint(x)); }
float d_to_f32(real64 x) { return uintBitsToFloat(sd_to_f32(x)); }
int d_to_i32(real64 x) { return sd_to_i32(x); }
uint d_to_u32(real64 x) { return sd_to_u32(x); }

#else

#define real64 double
#define DK(bits, value) value

// The double whose bits are `v`.
double double_of(uint64_t v) { return packDouble2x32(uvec2(uint(v), uint(v >> 32))); }

uint64_t bits_of(double x) {
    const uvec2 w = unpackDouble2x32(x);
    return (uint64_t(w.y) << 32) | uint64_t(w.x);
}

double dadd(double a, double b) { precise double r = a + b; return r; }
double dsub(double a, double b) { precise double r = a - b; return r; }
double dmul(double a, double b) { precise double r = a * b; return r; }
// a / b correctly rounded, as `div_rn` of common.glsl (which says why no `fma`) in double
// precision: halves of 27 bits.
void ares_dsplit(double x, out double hi, out double lo) {
    precise double c = 134217729.0LF * x;
    precise double h = c - (c - x);
    precise double l = x - h;
    hi = h;
    lo = l;
}
double ares_dremainder(double a, double q, double b) {
    double qh, ql, bh, bl;
    ares_dsplit(q, qh, ql);
    ares_dsplit(b, bh, bl);
    precise double p = q * b;
    precise double e = ((qh * bh - p) + qh * bl + ql * bh) + ql * bl;
    precise double r = (a - p) - e;
    return r;
}
double ddiv(double a, double b) {
    if (a == 0.0LF || isinf(a) || isnan(a) || b == 0.0LF || isinf(b) || isnan(b)) {
        precise double plain = a / b;
        return plain;
    }
    int ea, eb;
    const double ma = frexp(a, ea);
    const double mb = frexp(b, eb);
    precise double r = 1.0LF / mb;
    precise double q0 = ma * r;
    precise double step = ares_dremainder(ma, q0, mb) * r;
    precise double q = q0 + step;
    const double rem = ares_dremainder(ma, q, mb);
    if (rem != 0.0LF) {
        const bool above = (rem > 0.0LF) == (mb > 0.0LF);
        const uint64_t bits = doubleBitsToUint64(q);
        const double next = uint64BitsToDouble(above == (q > 0.0LF) ? bits + 1ul : bits - 1ul);
        precise double gap = next - q;
        precise double twice = rem + rem;
        precise double limit = gap * mb;
        if (abs(twice) > abs(limit)) {
            q = next;
        }
    }
    return ldexp(q, ea - eb);
}

double dsqrt(double a) { return sqrt(a); }
double dneg(double a) { return -a; }
double dfloor(double a) { return floor(a); }
bool dless(double a, double b) { return a < b; }
bool dless_equal(double a, double b) { return a <= b; }
double d_from_u64(uint64_t v) { return double(v); }
double d_from_i32(int v) { return double(v); }
double d_from_f32(float x) { return double(x); }
float d_to_f32(double x) { return float(x); }
int d_to_i32(double x) { return int(x); }
uint d_to_u32(double x) { return uint(x); }

#endif

const real64 ZERO_D = DK(0x0000000000000000UL, 0.0LF);
const real64 ONE_D = DK(0x3ff0000000000000UL, 1.0LF);
const real64 LN2_HI = DK(0x3fe62e42fee00000UL, 6.93147180369123816490e-01LF);
const real64 LN2_LO = DK(0x3dea39ef35793c76UL, 1.90821492927058770002e-10LF);
const real64 LN2 = DK(0x3fe62e42fefa39efUL, 0.693147180559945309417232LF);

// Whether x is neither infinite nor a NaN.
bool dfinite(real64 x) { return ((bits_of(x) >> 52) & 0x7ffUL) != 0x7ffUL; }

// exp(x) for x between -700 and 700.
real64 sample_exp_d(real64 x) {
    const real64 least = DK(0xc085e00000000000UL, -700.0LF), most = DK(0x4085e00000000000UL, 700.0LF);
    x = dless(x, least) ? least : (dless(most, x) ? most : x);
    const real64 k = dfloor(
        dadd(dmul(x, DK(0x3ff71547652b82feUL, 1.44269504088896340736LF)), DK(0x3fe0000000000000UL, 0.5LF)));
    const real64 r = dsub(dsub(x, dmul(k, LN2_HI)), dmul(k, LN2_LO));
    real64 p = DK(0x3de6124613a86d09UL, 1.0LF / 6227020800.0LF);
    const real64 coef[13] = real64[13](
        DK(0x3e21eed8eff8d898UL, 1.0LF / 479001600.0LF),
        DK(0x3e5ae64567f544e4UL, 1.0LF / 39916800.0LF),
        DK(0x3e927e4fb7789f5cUL, 1.0LF / 3628800.0LF),
        DK(0x3ec71de3a556c734UL, 1.0LF / 362880.0LF),
        DK(0x3efa01a01a01a01aUL, 1.0LF / 40320.0LF),
        DK(0x3f2a01a01a01a01aUL, 1.0LF / 5040.0LF),
        DK(0x3f56c16c16c16c17UL, 1.0LF / 720.0LF),
        DK(0x3f81111111111111UL, 1.0LF / 120.0LF),
        DK(0x3fa5555555555555UL, 1.0LF / 24.0LF),
        DK(0x3fc5555555555555UL, 1.0LF / 6.0LF),
        DK(0x3fe0000000000000UL, 0.5LF),
        DK(0x3ff0000000000000UL, 1.0LF),
        DK(0x3ff0000000000000UL, 1.0LF));
    [[unroll]] for (uint i = 0u; i < 13u; ++i) {
        p = dadd(dmul(p, r), coef[i]);
    }
    return dmul(p, double_of(uint64_t(uint(d_to_i32(k) + 1023) << 20) << 32));
}

// ln(x) for a positive normal x.
real64 sample_ln_d(real64 x) {
    const uint64_t b = bits_of(x);
    int e = int(uint(b >> 52) & 0x7ffu) - 1023;
    const uint64_t mant = b & 0x000fffffffffffffUL;
    real64 m;
    if (mant > 0x0006a09e667f3bcdUL) {
        e += 1;
        m = double_of(mant | 0x3fe0000000000000UL);
    } else {
        m = double_of(mant | 0x3ff0000000000000UL);
    }
    const real64 s = ddiv(dsub(m, ONE_D), dadd(m, ONE_D));
    const real64 z = dmul(s, s);
    real64 p = DK(0x3fa642c8590b2164UL, 1.0LF / 23.0LF);
    const real64 coef[11] = real64[11](
        DK(0x3fa8618618618618UL, 1.0LF / 21.0LF),
        DK(0x3faaf286bca1af28UL, 1.0LF / 19.0LF),
        DK(0x3fae1e1e1e1e1e1eUL, 1.0LF / 17.0LF),
        DK(0x3fb1111111111111UL, 1.0LF / 15.0LF),
        DK(0x3fb3b13b13b13b14UL, 1.0LF / 13.0LF),
        DK(0x3fb745d1745d1746UL, 1.0LF / 11.0LF),
        DK(0x3fbc71c71c71c71cUL, 1.0LF / 9.0LF),
        DK(0x3fc2492492492492UL, 1.0LF / 7.0LF),
        DK(0x3fc999999999999aUL, 1.0LF / 5.0LF),
        DK(0x3fd5555555555555UL, 1.0LF / 3.0LF),
        DK(0x3ff0000000000000UL, 1.0LF));
    [[unroll]] for (uint i = 0u; i < 11u; ++i) {
        p = dadd(dmul(p, z), coef[i]);
    }
    const real64 lm = dmul(dmul(DK(0x4000000000000000UL, 2.0LF), s), p);
    const real64 ed = d_from_i32(e);
    return dadd(dmul(ed, LN2_HI), dadd(dmul(ed, LN2_LO), lm));
}

// x to the power y for x >= 0.
real64 sample_pow_d(real64 x, real64 y) {
    if (bits_of(x) << 1 == 0ul) {
        return dless(ZERO_D, y)
            ? ZERO_D : (dless(y, ZERO_D) ? double_of(0x7ff0000000000000UL) : ONE_D);
    }
    return sample_exp_d(dmul(y, sample_ln_d(x)));
}

// The natural logarithm of a fixed-point sum of weights (40 fractional bits).
real64 sample_ln_fixed(uint64_t sum) {
    return dsub(sample_ln_d(d_from_u64(sum)), dmul(DK(0x4044000000000000UL, 40.0LF), LN2));
}

#endif
