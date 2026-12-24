// The products of the many-row expert kernels on AMD's cards: 16 rows of a weight matrix by
// the columns of an item (the rows of activations that picked the expert), a wave of 32 lanes.
//
// NVIDIA's kernels (expertrows_gate_up.cuh, expertrows_down.cuh) spread a tile over a warp in
// the order `mma.m16n8k16` wants. Carrying that order into AMD's matrix cores costs 40 to 56
// moves between lanes a product (matrix.cuh). Here the tile lies in the matrix cores' own order
// from the start, so nothing moves between the loads and the epilogue:
//
// - The wave multiplies 16 values of K at a time. Lane l holds row (l & 15) of the weights and
//   half h = l >> 4 of the 16 values: 8 consecutive values as the decoders give them (four f16
//   pairs, the `group` of expertrows_types.cuh). Which 8 values of the row those are does not
//   matter as long as the activations are read in the same order.
// - As the second operand, lane l holds column (l & 15) and the same half: 16 bytes straight
//   from shared memory.
// - RDNA 4's matrix cores take exactly that. RDNA 3's want all 16 values in lanes 0 to 15 and
//   again in 16 to 31: each lane gets the other half from lane l ^ 16 (one move of a register
//   a word), and reads both halves of its column.
// - The sums stay in the matrix cores' order until the end: lane l has column (l & 15) and 8 of
//   the 16 rows, one a register.
//
// `ErPlain` computes the same tile without matrix cores, with the lanes' f16 values multiplied
// and added in f32 (v_fma_mix): the only form of RDNA 2, which has no matrix cores, and on RDNA 3
// and 4 the form to compare the other with (a build with ARES_HIP_PLAIN=1). The same decoders, stages and epilogue; only the sums are
// kept another way (one a column, per lane its row and half) and turned at the end.
//
// An item of 8 pairs has 8 columns (`C`), while the matrix cores take 16: lanes 8 to 15 read the
// columns of lanes 0 to 7 again, and nothing of theirs is stored. A stage has no rows for them, and
// a read behind the shared memory of a launch ends the process on RDNA 4 (MEMVIOL).
//
// The matrix instructions' layouts are those of Mesa's radv_nir_lower_cooperative_matrix.c, as
// matrix.cuh uses them.
#pragma once

#include <cstdint>

// The value `v` of the lane whose number differs in the bits of `x` (a constant).
template <class T>
static __device__ __forceinline__ T ares_ht_other(T v, int x) {
    return __shfl_xor_sync(0xffffffffu, v, x);
}

// The place in a row's 128 bytes of a stage where piece `q` (16 bytes, 0 to 7) of row `r` is.
// The lanes of a wave read 16 rows, 128 bytes apart, at once: turned by the row they fall on
// all 32 banks of LDS (4 bytes each) and not on the same four.
static __device__ __forceinline__ uint32_t ares_ht_place(uint32_t r, uint32_t q) {
    return (q ^ r) & 7u;
}

// 16 bytes of shared memory at the 32-bit address `at`.
static __device__ __forceinline__ uint4 ares_ht_lds(uint32_t at) {
    return *reinterpret_cast<const ARES_HIP_LDS uint4*>(at);
}

#if ARES_GFX >= 11
// 16 rows by 16 columns on the matrix cores.
struct ErMatrix {
    using F8 = float __attribute__((ext_vector_type(8)));
#if ARES_GFX == 12
    using H = _Float16 __attribute__((ext_vector_type(8)));
#else
    using H = _Float16 __attribute__((ext_vector_type(16)));
#endif
    // Columns `C` of a group of 16 that have activations: 8 or 16.
    template <int C>
    struct Sum {
        F8 v;
    };
    struct A {
        H v;
    };

    // The column of a stage the lane reads.
    template <int C>
    static __device__ __forceinline__ uint32_t column() {
        static_assert(C == 8 || C == 16, "a group has 8 or 16 columns");
        return threadIdx.x & (C - 1);
    }

    template <int C>
    static __device__ __forceinline__ void zero(Sum<C>& c) {
        c.v = F8{0, 0, 0, 0, 0, 0, 0, 0};
    }

    // The weights of a step, from the 8 values of the lane.
    static __device__ __forceinline__ A weights(const uint32_t (&h)[4]) {
        A a;
#if ARES_GFX == 12
        __builtin_memcpy(&a.v, h, 16);
#else
        const bool second = (threadIdx.x & 16) != 0;
        uint32_t w[8];
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const uint32_t o = ares_ht_other(h[i], 16);
            w[i] = second ? o : h[i];
            w[4 + i] = second ? h[i] : o;
        }
        __builtin_memcpy(&a.v, w, 32);
#endif
        return a;
    }

    // Adds the products of `N` matrices' weights `a` with the 16 values of the `C` columns that
    // begin at the shared memory address `at` (128 bytes a column), pieces `q0` (the lanes of the
    // first half) and `q1`.
    template <int N, int C>
    static __device__ __forceinline__ void add(Sum<C>* const (&c)[N], const A (&a)[N], uint32_t at, uint32_t q0, uint32_t q1) {
        const uint32_t n = column<C>();
        H b;
#if ARES_GFX == 12
        const uint4 x = ares_ht_lds(at + n * 128 + 16 * ares_ht_place(n, (threadIdx.x & 16) != 0 ? q1 : q0));
        __builtin_memcpy(&b, &x, 16);
#else
        const uint4 x[2] = {ares_ht_lds(at + n * 128 + 16 * ares_ht_place(n, q0)),
                            ares_ht_lds(at + n * 128 + 16 * ares_ht_place(n, q1))};
        __builtin_memcpy(&b, x, 32);
#endif
#pragma unroll
        for (int i = 0; i < N; i++) {
#if ARES_GFX == 12
            c[i]->v = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a[i].v, b, c[i]->v);
#else
            c[i]->v = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a[i].v, b, c[i]->v);
#endif
        }
    }

    // c += t * scale, the scale of each column at the shared memory address `scales`.
    template <int C>
    static __device__ __forceinline__ void add_scaled(Sum<C>& c, const Sum<C>& t, uint32_t scales) {
        const float s = reinterpret_cast<const ARES_HIP_LDS float*>(scales)[column<C>()];
#pragma unroll
        for (int r = 0; r < 8; r++) {
            c.v[r] = fmaf(t.v[r], s, c.v[r]);
        }
    }

    // The sums in the order all epilogues take: lane l has column (l & 15) and in p[i], q[i]
    // (i 0 to 3) the rows g and g + 8, g = 4 (l >> 4) + i.
    template <int C>
    static __device__ __forceinline__ void rows(const Sum<C>& c, float (&p)[4], float (&q)[4]) {
        const bool second = (threadIdx.x & 16) != 0;
        // The registers, taken out of the sums whole: of a choice between two of them clang makes
        // a load at an address that varies, and then the sums live in scratch memory all along.
        const F8 v = c.v;
#pragma unroll
        for (int i = 0; i < 4; i++) {
#if ARES_GFX == 12
            // Register r is row r + 8 (l >> 4): registers 0 to 3 of the second half are the
            // partners of the first half's, and 4 to 7 of the first those of the second's.
            const float o = ares_ht_other(second ? v[i] : v[4 + i], 16);
            p[i] = second ? o : v[i];
            q[i] = second ? v[4 + i] : o;
#else
            // Register r is row 2 r + (l >> 4): rows 2 r' + half of the wanted ones lie in
            // registers 2 (l >> 4) + i / 2 of the lane of half i & 1.
            const int r = i >> 1;
            const bool own = second == ((i & 1) != 0);
            const float op = ares_ht_other(second ? v[r] : v[2 + r], 16);
            const float oq = ares_ht_other(second ? v[4 + r] : v[6 + r], 16);
            p[i] = own ? (second ? v[2 + r] : v[r]) : op;
            q[i] = own ? (second ? v[6 + r] : v[4 + r]) : oq;
#endif
        }
    }
};
#endif

// The same without matrix cores: a lane keeps a sum per column of its own 8 values of K, and
// the halves of a row are added at the end.
struct ErPlain {
    template <int C>
    struct Sum {
        float v[C];
    };
    struct A {
        uint32_t w[4];
    };

    template <int C>
    static __device__ __forceinline__ void zero(Sum<C>& c) {
#pragma unroll
        for (int n = 0; n < C; n++) {
            c.v[n] = 0.0f;
        }
    }

    static __device__ __forceinline__ A weights(const uint32_t (&h)[4]) {
        return {{h[0], h[1], h[2], h[3]}};
    }

    static __device__ __forceinline__ float value(uint32_t w, int i) {
        const ares_hip_h2 h = __builtin_bit_cast(ares_hip_h2, w);
        return static_cast<float>(i == 0 ? h.x : h.y);
    }

    template <int N, int C>
    static __device__ __forceinline__ void add(Sum<C>* const (&c)[N], const A (&a)[N], uint32_t at, uint32_t q0, uint32_t q1) {
        const uint32_t q = (threadIdx.x & 16) != 0 ? q1 : q0;
#pragma unroll
        for (int n = 0; n < C; n++) {
            const uint4 b = ares_ht_lds(at + n * 128 + 16 * ares_ht_place(n, q));
            const uint32_t x[4] = {b.x, b.y, b.z, b.w};
#pragma unroll
            for (int i = 0; i < N; i++) {
                float s = c[i]->v[n];
#pragma unroll
                for (int k = 0; k < 8; k++) {
                    s = fmaf(value(a[i].w[k >> 1], k & 1), value(x[k >> 1], k & 1), s);
                }
                c[i]->v[n] = s;
            }
        }
    }

    template <int C>
    static __device__ __forceinline__ void add_scaled(Sum<C>& c, const Sum<C>& t, uint32_t scales) {
        const auto* s = reinterpret_cast<const ARES_HIP_LDS float*>(scales);
#pragma unroll
        for (int n = 0; n < C; n++) {
            c.v[n] = fmaf(t.v[n], s[n], c.v[n]);
        }
    }

    template <int C>
    static __device__ __forceinline__ void rows(const Sum<C>& c, float (&p)[4], float (&q)[4]) {
        const uint32_t lane = threadIdx.x & 31;
        // v[n]: column n of the lane's row, both halves of K.
        float v[16];
#pragma unroll
        for (int n = 0; n < 16; n++) {
            v[n] = n < C ? c.v[n < C ? n : 0] + ares_ht_other(c.v[n < C ? n : 0], 16) : 0.0f;
        }
        // Turned: v[n] becomes row n of column (lane & 15), an exchange a bit of the number.
#pragma unroll
        for (int bit = 8; bit > 0; bit >>= 1) {
            const bool set = (lane & bit) != 0;
#pragma unroll
            for (int n = 0; n < 16; n++) {
                if ((n & bit) == 0) {
                    const float o = ares_ht_other(set ? v[n] : v[n | bit], bit);
                    const float lo = set ? o : v[n], hi = set ? v[n | bit] : o;
                    v[n] = lo;
                    v[n | bit] = hi;
                }
            }
        }
        const bool second = (lane & 16) != 0;
#pragma unroll
        for (int i = 0; i < 4; i++) {
            p[i] = second ? v[4 + i] : v[i];
            q[i] = second ? v[12 + i] : v[8 + i];
        }
    }
};

#if ARES_GFX >= 11 && !ARES_HIP_PLAIN
using ErProduct = ErMatrix;
#else
using ErProduct = ErPlain;
#endif
