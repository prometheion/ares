//! A model on the host of the shaders' correctly rounded division (`div_rn` in
//! `shaders/common.glsl`, `ddiv` in `shaders/sample_common.glsl`), step for step, so that the
//! method can be tested where every rounding is known: against the CPU's division, with the
//! reciprocal a few ulp off as a driver's may be, and without any fused multiply-add.
//!
//! The older form corrected the quotient with GLSL's `fma`, which Mesa may split into a
//! multiplication and an addition (Vulkan defines its precision as theirs); a test shows what
//! that did.

/// `frexp`: x = m * 2^e with |m| in [0.5, 1), for a finite x other than 0.
fn frexp(x: f32) -> (f32, i32) {
    let bits = x.to_bits();
    let biased = ((bits >> 23) & 0xff) as i32;
    if biased == 0 {
        // Below the normal floats: scaled up first (exactly).
        let (m, e) = frexp(x * f32::from_bits((127 + 32) << 23));
        return (m, e - 32);
    }
    (f32::from_bits((bits & !(0xff << 23)) | (126 << 23)), biased - 126)
}

/// `ldexp`: x * 2^e, rounded once.
fn ldexp(x: f32, e: i32) -> f32 {
    (f64::from(x) * 2f64.powi(e)) as f32
}

fn split(x: f32) -> (f32, f32) {
    let c = 4097.0 * x;
    let hi = c - (c - x);
    (hi, x - hi)
}

fn remainder(a: f32, q: f32, b: f32) -> f32 {
    let (qh, ql) = split(q);
    let (bh, bl) = split(b);
    let p = q * b;
    let e = ((qh * bh - p) + qh * bl + ql * bh) + ql * bl;
    (a - p) - e
}

/// `div_rn` of the shaders, with the reciprocal `off` ulp from the correctly rounded one.
fn div_rn(a: f32, b: f32, off: i32) -> f32 {
    if a == 0.0 || !a.is_finite() || b == 0.0 || !b.is_finite() {
        return a / b;
    }
    let (ma, ea) = frexp(a);
    let (mb, eb) = frexp(b);
    let r = f32::from_bits((1.0 / mb).to_bits().wrapping_add_signed(off));
    let q0 = ma * r;
    let mut q = q0 + remainder(ma, q0, mb) * r;
    let rem = remainder(ma, q, mb);
    if rem != 0.0 {
        let above = (rem > 0.0) == (mb > 0.0);
        let next =
            f32::from_bits(if above == (q > 0.0) { q.to_bits() + 1 } else { q.to_bits() - 1 });
        if (rem + rem).abs() > ((next - q) * mb).abs() {
            q = next;
        }
    }
    ldexp(q, ea - eb)
}

/// The older correction, with every `fma` either fused or split into two roundings.
fn div_by_fma(a: f32, b: f32, fused: bool) -> f32 {
    let fma = |x: f32, y: f32, z: f32| if fused { x.mul_add(y, z) } else { x * y + z };
    let r = 1.0 / b;
    let e = fma(-b, r, 1.0);
    let r = fma(e, r, r);
    let q = a * r;
    let rem = fma(-q, b, a);
    fma(rem, r, q)
}

fn ddiv_frexp(x: f64) -> (f64, i32) {
    let bits = x.to_bits();
    let biased = ((bits >> 52) & 0x7ff) as i32;
    if biased == 0 {
        let (m, e) = ddiv_frexp(x * f64::from_bits((1023 + 64) << 52));
        return (m, e - 64);
    }
    (f64::from_bits((bits & !(0x7ff << 52)) | (1022 << 52)), biased - 1022)
}

fn dsplit(x: f64) -> (f64, f64) {
    let c = 134_217_729.0 * x;
    let hi = c - (c - x);
    (hi, x - hi)
}

fn dremainder(a: f64, q: f64, b: f64) -> f64 {
    let (qh, ql) = dsplit(q);
    let (bh, bl) = dsplit(b);
    let p = q * b;
    let e = ((qh * bh - p) + qh * bl + ql * bh) + ql * bl;
    (a - p) - e
}

/// `ddiv` of the sampler, as `div_rn` in double precision. The scaling back is exact for the
/// normal quotients the test asks for.
fn ddiv(a: f64, b: f64, off: i64) -> f64 {
    if a == 0.0 || !a.is_finite() || b == 0.0 || !b.is_finite() {
        return a / b;
    }
    let (ma, ea) = ddiv_frexp(a);
    let (mb, eb) = ddiv_frexp(b);
    let r = f64::from_bits((1.0 / mb).to_bits().wrapping_add_signed(off));
    let q0 = ma * r;
    let mut q = q0 + dremainder(ma, q0, mb) * r;
    let rem = dremainder(ma, q, mb);
    if rem != 0.0 {
        let above = (rem > 0.0) == (mb > 0.0);
        let next =
            f64::from_bits(if above == (q > 0.0) { q.to_bits() + 1 } else { q.to_bits() - 1 });
        if (rem + rem).abs() > ((next - q) * mb).abs() {
            q = next;
        }
    }
    // `ldexp` in two powers of two, since 2^(ea - eb) alone may be beyond the doubles.
    let e = ea - eb;
    q * 2f64.powi(e / 2) * 2f64.powi(e - e / 2)
}

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    /// A float of either sign with a random significand and a biased exponent in `exponents`.
    fn float(&mut self, exponents: std::ops::Range<u64>) -> f32 {
        let bits = (self.next() as u32 & 0x807f_ffff)
            | ((exponents.start + self.next() % (exponents.end - exponents.start)) as u32) << 23;
        f32::from_bits(bits)
    }
}

#[test]
fn the_division_is_correctly_rounded_without_a_fused_multiply_add() {
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    for _ in 0..200_000 {
        // Every normal exponent, and quotients that stay normal.
        let a = rng.float(1..255);
        let b = rng.float(1..255);
        let want = a / b;
        if !(want.is_normal() || want == 0.0) {
            continue;
        }
        for off in -3..=3 {
            let got = div_rn(a, b, off);
            assert_eq!(got.to_bits(), want.to_bits(), "{a:e} / {b:e}, reciprocal {off} ulp off");
        }
    }
    // Operands below the normal floats, quotients at the ends of the range and of the binades.
    for (a, b) in [
        (f32::from_bits(1), 1.0),
        (f32::from_bits(0x0040_0000), 0.5),
        (f32::MIN_POSITIVE * 3.0, 3.0),
        (f32::MAX, 2.0),
        (f32::MAX, 0.5),
        (1e-30, 1e30),
        (1.0, 3.0),
        (-1.0, 3.0),
        (127.0, 127.0),
        (0.25, 0.25 / 127.0),
        (-3.5, 3.5 / 127.0),
    ] {
        assert_eq!(div_rn(a, b, 0).to_bits(), (a / b).to_bits(), "{a:e} / {b:e}");
    }
}

#[test]
fn the_activations_scale_and_codes_are_the_cpus() {
    // What `quantize_act` divides: d = max|x| / 127 and every x / d.
    let mut rng = Rng(0x2545_f491_4f6c_dd1d);
    for _ in 0..20_000 {
        let x: Vec<f32> = (0..32).map(|_| rng.float(110..135)).collect();
        let amax = x.iter().fold(0f32, |m, v| m.max(v.abs()));
        let d = amax / 127.0;
        assert_eq!(div_rn(amax, 127.0, 0).to_bits(), d.to_bits(), "{amax:e} / 127");
        for v in &x {
            assert_eq!(div_rn(*v, d, 2).to_bits(), (v / d).to_bits(), "{v:e} / {d:e}");
        }
    }
}

#[test]
fn the_older_correction_needed_a_fused_multiply_add() {
    // Fused, it was right; split into two roundings (what Mesa may make of GLSL's `fma`) it is
    // an ulp off for many quotients, and so for some scales of the activations.
    let mut rng = Rng(0x1234_5678_9abc_def1);
    let (mut fused_wrong, mut split_wrong, mut scales_wrong) = (0, 0, 0);
    for _ in 0..100_000 {
        let (a, b) = (rng.float(100..150), rng.float(100..150));
        fused_wrong += usize::from(div_by_fma(a, b, true) != a / b);
        split_wrong += usize::from(div_by_fma(a, b, false) != a / b);
        let amax = rng.float(110..135).abs();
        scales_wrong += usize::from(div_by_fma(amax, 127.0, false) != amax / 127.0);
    }
    assert_eq!(fused_wrong, 0);
    assert!(split_wrong > 1000, "{split_wrong}");
    assert!(scales_wrong > 0, "{scales_wrong}");
}

#[test]
fn the_double_division_is_correctly_rounded_without_a_fused_multiply_add() {
    let mut rng = Rng(0x0bad_cafe_f00d_1234);
    for _ in 0..200_000 {
        let exponent = |rng: &mut Rng| (1 + rng.next() % 2046) << 52;
        let a = f64::from_bits((rng.next() & 0x800f_ffff_ffff_ffff) | exponent(&mut rng));
        let b = f64::from_bits((rng.next() & 0x800f_ffff_ffff_ffff) | exponent(&mut rng));
        let want = a / b;
        if !(want.is_normal() || want == 0.0) {
            continue;
        }
        for off in -3..=3 {
            let got = ddiv(a, b, off);
            assert_eq!(got.to_bits(), want.to_bits(), "{a:e} / {b:e}, reciprocal {off} ulp off");
        }
    }
}
