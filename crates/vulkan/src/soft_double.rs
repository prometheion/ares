//! `shaders/soft_double.glsl` on the host, function for function: IEEE binary64 in 64-bit
//! integers, for devices without `shaderFloat64`. The tests hold it to the processor's doubles, so
//! that the method is known to be right where every result can be compared; what a driver's
//! compiler makes of the shader is checked on the device (`tests/sampler.rs`).

const SIGN: u64 = 0x8000_0000_0000_0000;
const INF: u64 = 0x7ff0_0000_0000_0000;
const NAN: u64 = 0x7ff8_0000_0000_0000;
const FRACTION: u64 = 0x000f_ffff_ffff_ffff;

fn is_nan(a: u64) -> bool {
    (a & !SIGN) > INF
}

fn is_inf(a: u64) -> bool {
    (a & !SIGN) == INF
}

fn is_zero(a: u64) -> bool {
    (a & !SIGN) == 0
}

fn neg(a: u64) -> u64 {
    a ^ SIGN
}

fn top_bit(v: u64) -> i32 {
    63 - v.leading_zeros() as i32
}

fn shift_sticky(v: u64, n: i32) -> u64 {
    if n <= 0 {
        return v;
    }
    if n >= 64 {
        return u64::from(v != 0);
    }
    (v >> n) | u64::from((v << (64 - n)) != 0)
}

fn round(sign: u64, mut e: i32, mut sig: u64) -> u64 {
    if sig == 0 {
        return sign;
    }
    let up = 63 - top_bit(sig);
    sig <<= up;
    e -= up;
    let mut biased = e + 1023;
    if biased <= 0 {
        sig = shift_sticky(sig, 1 - biased);
        biased = 0;
    }
    let mut kept = sig >> 11;
    let rest = sig as u32 & 0x7ff;
    if rest > 0x400 || (rest == 0x400 && kept & 1 != 0) {
        kept += 1;
    }
    if biased >= 0x7ff {
        return sign | INF;
    }
    let field = if biased > 0 { ((biased - 1) as u64) << 52 } else { 0 };
    let bits = field + kept;
    sign | if bits >= INF { INF } else { bits }
}

fn unpack(a: u64) -> (i32, u64) {
    let field = (a >> 52) as i32 & 0x7ff;
    let fraction = a & FRACTION;
    if field != 0 {
        (field - 1023, (fraction | (1 << 52)) << 11)
    } else {
        let up = 63 - top_bit(fraction);
        (-1022 + 11 - up, fraction << up)
    }
}

fn add(mut a: u64, mut b: u64) -> u64 {
    if is_nan(a) || is_nan(b) {
        return NAN;
    }
    if is_inf(a) {
        return if is_inf(b) && a != b { NAN } else { a };
    }
    if is_inf(b) {
        return b;
    }
    if is_zero(a) {
        return if is_zero(b) { a & b } else { b };
    }
    if is_zero(b) {
        return a;
    }
    if (a & !SIGN) < (b & !SIGN) {
        std::mem::swap(&mut a, &mut b);
    }
    let (ea, sa) = unpack(a);
    let (eb, sb) = unpack(b);
    let sa = sa >> 1;
    let sb = shift_sticky(sb >> 1, ea - eb);
    let sign = a & SIGN;
    if (a ^ b) & SIGN == 0 {
        return round(sign, ea + 1, sa + sb);
    }
    if sa == sb { 0 } else { round(sign, ea + 1, sa - sb) }
}

fn mul(a: u64, b: u64) -> u64 {
    let sign = (a ^ b) & SIGN;
    if is_nan(a) || is_nan(b) {
        return NAN;
    }
    if is_inf(a) || is_inf(b) {
        return if is_zero(a) || is_zero(b) { NAN } else { sign | INF };
    }
    if is_zero(a) || is_zero(b) {
        return sign;
    }
    let (ea, sa) = unpack(a);
    let (eb, sb) = unpack(b);
    let (a0, a1) = (sa & 0xffff_ffff, sa >> 32);
    let (b0, b1) = (sb & 0xffff_ffff, sb >> 32);
    let (p00, p01, p10) = (a0 * b0, a0 * b1, a1 * b0);
    let middle = (p00 >> 32) + (p01 & 0xffff_ffff) + (p10 & 0xffff_ffff);
    let high = a1 * b1 + (p01 >> 32) + (p10 >> 32) + (middle >> 32);
    let rest = (middle & 0xffff_ffff) | (p00 & 0xffff_ffff) != 0;
    round(sign, ea + eb + 1, high | u64::from(rest))
}

fn div(a: u64, b: u64) -> u64 {
    let sign = (a ^ b) & SIGN;
    if is_nan(a) || is_nan(b) {
        return NAN;
    }
    if is_inf(a) {
        return if is_inf(b) { NAN } else { sign | INF };
    }
    if is_inf(b) {
        return sign;
    }
    if is_zero(b) {
        return if is_zero(a) { NAN } else { sign | INF };
    }
    if is_zero(a) {
        return sign;
    }
    let (ea, sa) = unpack(a);
    let (eb, sb) = unpack(b);
    let (mut rest, divisor) = (sa >> 1, sb >> 1);
    let mut quotient = 0u64;
    for _ in 0..56 {
        quotient <<= 1;
        if rest >= divisor {
            rest -= divisor;
            quotient |= 1;
        }
        rest <<= 1;
    }
    round(sign, ea - eb, (quotient << 8) | u64::from(rest != 0))
}

fn sqrt(a: u64) -> u64 {
    if is_nan(a) || is_zero(a) {
        return a;
    }
    if a & SIGN != 0 {
        return NAN;
    }
    if is_inf(a) {
        return a;
    }
    let (e, sig) = unpack(a);
    let odd = e & 1;
    let mut radicand = if odd != 0 { sig } else { sig >> 1 };
    let (mut root, mut rest) = (0u64, 0u64);
    for _ in 0..56 {
        rest = (rest << 2) | (radicand >> 62);
        radicand <<= 2;
        let trial = (root << 2) | 1;
        root <<= 1;
        if rest >= trial {
            rest -= trial;
            root |= 1;
        }
    }
    round(0, (e - odd) / 2, (root << 8) | u64::from(rest != 0))
}

fn floor(a: u64) -> u64 {
    let e = ((a >> 52) as i32 & 0x7ff) - 1023;
    if e >= 52 {
        return a;
    }
    let negative = a & SIGN != 0;
    if e < 0 {
        return if is_zero(a) || !negative { a & SIGN } else { 0xbff0_0000_0000_0000 };
    }
    let below = FRACTION >> e;
    if a & below == 0 {
        return a;
    }
    (if negative { a + below } else { a }) & !below
}

fn less(a: u64, b: u64) -> bool {
    if is_nan(a) || is_nan(b) || (is_zero(a) && is_zero(b)) {
        return false;
    }
    let (na, nb) = (a & SIGN != 0, b & SIGN != 0);
    if na != nb {
        na
    } else if na {
        b < a
    } else {
        a < b
    }
}

fn less_equal(a: u64, b: u64) -> bool {
    !is_nan(a) && !is_nan(b) && !less(b, a)
}

fn from_u64(v: u64) -> u64 {
    round(0, 63, v)
}

fn from_f32(v: u32) -> u64 {
    let sign = u64::from(v & 0x8000_0000) << 32;
    let (field, fraction) = ((v >> 23) & 0xff, v & 0x007f_ffff);
    if field == 0xff {
        return if fraction != 0 { NAN } else { sign | INF };
    }
    if field == 0 {
        return round(sign, 63 - 149, u64::from(fraction));
    }
    sign | (u64::from(field + 896) << 52) | (u64::from(fraction) << 29)
}

fn to_f32(a: u64) -> u32 {
    let sign = (a >> 32) as u32 & 0x8000_0000;
    if is_nan(a) {
        return 0x7fc0_0000;
    }
    if is_inf(a) {
        return sign | 0x7f80_0000;
    }
    if is_zero(a) {
        return sign;
    }
    let (e, mut sig) = unpack(a);
    let mut biased = e + 127;
    if biased <= 0 {
        sig = shift_sticky(sig, 1 - biased);
        biased = 0;
    }
    if biased >= 0xff {
        return sign | 0x7f80_0000;
    }
    let mut kept = (sig >> 40) as u32;
    let rest = sig & 0xff_ffff_ffff;
    if rest > 0x80_0000_0000 || (rest == 0x80_0000_0000 && kept & 1 != 0) {
        kept += 1;
    }
    sign | (if biased > 0 { ((biased - 1) as u32) << 23 } else { 0 } + kept)
}

fn to_u32(a: u64) -> u32 {
    let e = ((a >> 52) as i32 & 0x7ff) - 1023;
    if e < 0 {
        return 0;
    }
    ((((a & FRACTION) | (1 << 52)) << 11) >> (63 - e)) as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }

        /// A double of any kind: any bits, an exponent near 1, few significant bits (ties and
        /// exact results), a subnormal, or a special value.
        fn double(&mut self) -> f64 {
            let bits = self.next();
            let near = 1023 - 40 + self.next() % 80;
            f64::from_bits(match self.next() % 8 {
                0 => bits,
                1..=3 => (bits & (SIGN | FRACTION)) | near << 52,
                4 => (bits & (SIGN | 0x000f_fff0_0000_0000)) | near << 52,
                5 => (bits & SIGN) | near << 52 | (bits & 7),
                6 => bits & (SIGN | FRACTION),
                _ => [
                    0,
                    SIGN,
                    INF,
                    INF | SIGN,
                    NAN,
                    1,
                    0x7fef_ffff_ffff_ffff,
                    0x0010_0000_0000_0000,
                    1.0f64.to_bits(),
                    FRACTION,
                ][(bits % 10) as usize],
            })
        }
    }

    /// Equal bits, or both a NaN.
    fn same(got: u64, want: f64) -> bool {
        if want.is_nan() { is_nan(got) } else { got == want.to_bits() }
    }

    #[test]
    fn every_operation_has_the_bits_of_the_processors_doubles() {
        let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
        for _ in 0..2_000_000 {
            let (x, y) = (rng.double(), rng.double());
            let (a, b) = (x.to_bits(), y.to_bits());
            assert!(same(add(a, b), x + y), "{x:e} + {y:e}");
            assert!(same(add(a, neg(b)), x - y), "{x:e} - {y:e}");
            assert!(same(mul(a, b), x * y), "{x:e} * {y:e}");
            assert!(same(div(a, b), x / y), "{x:e} / {y:e}");
            assert!(same(sqrt(a), x.sqrt()), "sqrt {x:e}");
            assert!(same(floor(a), x.floor()), "floor {x:e}");
            assert_eq!(less(a, b), x < y, "{x:e} < {y:e}");
            assert_eq!(less_equal(a, b), x <= y, "{x:e} <= {y:e}");
            let single = f32::from_bits(to_f32(a));
            assert!(
                single.to_bits() == (x as f32).to_bits() || (single.is_nan() && x.is_nan()),
                "{x:e} as f32"
            );
            if x.abs() < 4_294_967_296.0 {
                assert_eq!(to_u32(a & !SIGN), x.abs() as u32, "{x:e} as u32");
            }
        }
    }

    #[test]
    fn conversions_have_the_bits_of_the_processors() {
        let mut rng = Rng(0x1234_5678_9abc_def1);
        for i in 0..2_000_000u64 {
            let v = rng.next() >> (i % 64);
            assert_eq!(from_u64(v), (v as f64).to_bits(), "{v}");
            let f = f32::from_bits(rng.next() as u32 & [u32::MAX, 0x807f_ffff][(i % 2) as usize]);
            assert!(same(from_f32(f.to_bits()), f64::from(f)), "{f:e}");
        }
        assert_eq!(from_u64(0), 0);
        assert_eq!(from_u64(u64::MAX), (u64::MAX as f64).to_bits());
    }

    /// Every constant of the sampler's kernels stands there as its bits and as a number
    /// (`DK(bits, value)`), of which a device uses one: they are the same.
    #[test]
    fn the_constants_in_bits_are_the_constants_in_numbers() {
        let mut checked = 0;
        for entry in std::fs::read_dir(concat!(env!("CARGO_MANIFEST_DIR"), "/shaders")).unwrap() {
            let path = entry.unwrap().path();
            let text = std::fs::read_to_string(&path).unwrap_or_default();
            for part in text.split("DK(0x").skip(1) {
                let (bits, rest) = part.split_once(',').unwrap();
                let bits = u64::from_str_radix(bits.trim_end_matches("UL"), 16).unwrap();
                let value = rest.split(')').next().unwrap();
                let value = value
                    .split('/')
                    .map(|n| n.trim().trim_end_matches("LF").parse::<f64>().unwrap())
                    .reduce(|a, b| a / b)
                    .unwrap();
                assert_eq!(bits, value.to_bits(), "{}: {value:e}", path.display());
                checked += 1;
            }
        }
        assert!(checked > 30, "{checked} constants");
    }
}
