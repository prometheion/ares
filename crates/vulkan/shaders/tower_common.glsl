// Declarations shared by the kernels of the image tower (`tower_*.comp`, `src/tower.rs`): the
// counterparts of CUDA's `kernels/tower_rows.cuh`.
//
// The tower is a vision transformer: layer norms with a bias, biases on every product, the
// tanh GELU, a learned position table resized to the grid of the image, and a rotation of
// query and key by the patch's row and column. Its residual reaches values in the thousands
// next to values near one, so the residual and the statistics of the norms are f32
// throughout; what goes into a product is written in the f16 form of `convert_act_f16.comp`
// (`layer_f16.glsl`), which divides each row by a power of two and keeps its precision
// whatever its size. Unlike CUDA's rows, which sit at a pitch, these are dense: row `r` of
// `n_in` values starts at `2 * r * n_in` bytes, and the factors follow the rows.
//
// Patches are in the order of the merger: the 2 x 2 groups row by row, inside a group
// (0,0), (0,1), (1,0), (1,1). Patch `p` of a grid of `nx` groups per line lies at row
// 2 (p / 4 / nx) + (p % 4) / 2 and column 2 (p / 4 % nx) + p % 2.
//
// The kernels need 16-bit floats in the shader and the subgroup operations of
// `common.glsl`; the host loads them only on a device that has both
// (`TowerKernels::load`).
#include "layer_common.glsl"
#include "layer_f16.glsl"

// Where patch `p` lies in the grid of patches: (row, column).
uvec2 patch_at(uint p, uint nx) {
    const uint group = p / 4;
    return uvec2(2 * (group / nx) + (p % 4) / 2, 2 * (group % nx) + p % 2);
}

// The sum and the maximum of `v` over the workgroup, returned to every invocation. The
// partial results are summed in the order of the subgroups, so a sum does not depend on the
// order the subgroups ran in.
shared float tower_partial[32];

float tower_block_sum(float v) {
    v = subgroupAdd(v);
    barrier();
    if (subgroupElect()) {
        tower_partial[gl_SubgroupID] = v;
    }
    barrier();
    float total = 0.0;
    for (uint i = 0; i < gl_NumSubgroups; i++) {
        total += tower_partial[i];
    }
    return total;
}

float tower_block_max(float v) {
    v = subgroupMax(v);
    barrier();
    if (subgroupElect()) {
        tower_partial[gl_SubgroupID] = v;
    }
    barrier();
    float top = 0.0;
    for (uint i = 0; i < gl_NumSubgroups; i++) {
        top = max(top, tower_partial[i]);
    }
    return top;
}

// `x` rounded to the nearest f16 (ties to even) and back, as CUDA's `__float2half_rn` and
// `__half2float`: the probabilities of the attention are rounded so before they are summed and
// multiplied with the values. It is done on the bits, as `f2h` of `attn_common.glsl` is,
// because Vulkan leaves the rounding of a conversion open (`float(float16_t(x))` is the
// identity on the NVIDIA driver's compiler, which folds the pair away, and a driver is free
// to cut the bits instead of rounding them). Overflow gives infinity, which no probability
// (at most 1) reaches.
float tower_round_f16(float x) {
    const uint u = floatBitsToUint(x);
    const uint sign = (u >> 16) & 0x8000u;
    const uint e = (u >> 23) & 0xffu;
    uint m = u & 0x7fffffu;
    uint bits;
    if (e == 255u) {
        bits = sign | 0x7c00u | (m != 0u ? (0x200u | (m >> 13)) : 0u);
    } else {
        const int ex = int(e) - 127 + 15;
        if (ex >= 31) {
            bits = sign | 0x7c00u;
        } else if (ex <= 0) {
            // Subnormal or zero: the 24-bit significand shifted into the 10 bits below 2^-14.
            if (ex < -10) {
                bits = sign;
            } else {
                m |= 0x800000u;
                const uint shift = uint(14 - ex);
                uint half_bits = m >> shift;
                const uint rem = m & ((1u << shift) - 1u);
                const uint mid = 1u << (shift - 1u);
                if (rem > mid || (rem == mid && (half_bits & 1u) != 0u)) {
                    half_bits++;
                }
                bits = sign | half_bits;
            }
        } else {
            uint half_bits = (uint(ex) << 10) | (m >> 13);
            const uint rem = m & 0x1fffu;
            if (rem > 0x1000u || (rem == 0x1000u && (half_bits & 1u) != 0u)) {
                half_bits++;
            }
            bits = sign | half_bits;
        }
    }
    return unpackHalf2x16(bits).x;
}

// The tanh GELU, 0.5 x (1 + tanh(sqrt(2 / pi) x (1 + 0.044715 x^2))), in f32. Written as
// x / (1 + exp(-2 a)) for the argument `a` of the tanh: the same function, with a precision
// that does not depend on the driver's tanh (Vulkan leaves its accuracy open) and a result of
// 0 where `a` is far below zero.
float tower_gelu(float x) {
    const float a = 0.7978845608028654 * x * (1.0 + 0.044715 * x * x);
    return x / (1.0 + exp(-2.0 * a));
}
