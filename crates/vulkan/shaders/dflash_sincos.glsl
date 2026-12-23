// Sine and cosine of an f32 angle by Cody and Waite's reduction in double precision: exact to
// the last bit for |theta| < 2^20 * pi / 2 (1,647,099 radians).
//
// The angle is split around the nearest multiple of pi/2: k = roundEven(theta * 2/pi), r =
// theta - k * pi/2, with pi/2 cut into three doubles of 33 significant bits (`PIO2_1` to
// `PIO2_3`). A product k * PIO2_n has at most 53 bits for k below 2^20 and is exact, and so is
// each subtraction of the three terms. The sine and cosine of r (|r| <= pi/4) are their Taylor
// series in double, up to r^17 and r^16 (error below 1e-16). The quadrant swaps and negates the
// results, and each is rounded once to f32.
//
// The constants come from pi/2 to 40 digits:
//   1.57079632673412561417, 6.07710050630396597660e-11, 2.02226624871116645580e-21,
// and 2/pi as 0.63661977236758138243. A host test derives them from pi and checks them here.
// Included after `common.glsl`; needs `shaderFloat64` (refused by `DflashKernels::load` where
// the device lacks it).

const double INV_PIO2 = 0.63661977236758138243LF;
const double PIO2_1 = 1.57079632673412561417LF;
const double PIO2_2 = 6.07710050630396597660e-11LF;
const double PIO2_3 = 2.02226624871116645580e-21LF;

void sincos_f32(float theta, out float s, out float c) {
    const double x = double(theta);
    const double k = roundEven(x * INV_PIO2);
    precise double kp1 = k * PIO2_1;
    precise double r1 = x - kp1;
    precise double kp2 = k * PIO2_2;
    precise double r2_1 = r1 - kp2;
    precise double kp3 = k * PIO2_3;
    const double r = r2_1 - kp3;
    const double r2 = r * r;
    // Horner for sin(r) / r through r^16, and cos(r) through r^16.
    double sp = 1.0LF / 355687428096000.0LF;
    sp = sp * r2 - 1.0LF / 1307674368000.0LF;
    sp = sp * r2 + 1.0LF / 6227020800.0LF;
    sp = sp * r2 - 1.0LF / 39916800.0LF;
    sp = sp * r2 + 1.0LF / 362880.0LF;
    sp = sp * r2 - 1.0LF / 5040.0LF;
    sp = sp * r2 + 1.0LF / 120.0LF;
    sp = sp * r2 - 1.0LF / 6.0LF;
    sp = sp * r2 + 1.0LF;
    const double sin_r = r * sp;
    double cp = 1.0LF / 20922789888000.0LF;
    cp = cp * r2 - 1.0LF / 87178291200.0LF;
    cp = cp * r2 + 1.0LF / 479001600.0LF;
    cp = cp * r2 - 1.0LF / 3628800.0LF;
    cp = cp * r2 + 1.0LF / 40320.0LF;
    cp = cp * r2 - 1.0LF / 720.0LF;
    cp = cp * r2 + 1.0LF / 24.0LF;
    cp = cp * r2 - 0.5LF;
    cp = cp * r2 + 1.0LF;
    const double cos_r = cp;
    const int quadrant = int(k) & 3;
    double out_s, out_c;
    if (quadrant == 0) {
        out_s = sin_r;
        out_c = cos_r;
    } else if (quadrant == 1) {
        out_s = cos_r;
        out_c = -sin_r;
    } else if (quadrant == 2) {
        out_s = -sin_r;
        out_c = -cos_r;
    } else {
        out_s = -cos_r;
        out_c = sin_r;
    }
    s = float(out_s);
    c = float(out_c);
}
