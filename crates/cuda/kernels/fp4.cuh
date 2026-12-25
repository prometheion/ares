// A prompt's products of NVFP4 matrices on the FP4 instruction of the tensor cores of class 12.0:
// `mma` of E2M1 codes on both sides with a UE4M3 scale for every 16 values, 406 TOPS on an RTX
// 5060 Ti beside 203 for int8 and 103 for f16 (docs/dev/experiments/blackwell.md). Built for
// sm_120a, which alone has it, and loaded only there (fp4.cu, src/kernels/fp4.rs).
//
// Ported from Basalt, src/prefill/fp4_dense.cu at 14a54d72362ff3c92d15acc19fd3054cf20bc3b6
// (https://github.com/jesdga95/basalt, MIT, Copyright (c) 2026 Jesús Gulfo): the plain product with
// f32 outputs and the rounding of the activations. Basalt adapted the structure of the tile from
// Infernix's nvfp4_a4_tma_kernel (https://github.com/Wallawalla47/Infernix, Apache-2.0, Ian Ranson
// and contributors). Left out: the SwiGLU, BF16 and adding forms, the calibrated input scale and the
// norm before the rounding. THIRD-PARTY-NOTICES has both licences. What is Ares's own:
//
// - **The weights are read as the file stores them**, blocks of 36 bytes with their scales in front,
//   where Basalt has the codes and the scales in planes of their own. The four warps that wait for
//   the tensor copies take them apart: a thread loads the 72 bytes of a row and a stage and stores
//   them where the products read them. So decode, the other paths and this one read one copy.
// - **A row of activations is two terms**, the nearest FP4 numbers and those of what is left: 0.9 %
//   from the row where one term is 9.5 % away. The terms are rows of the tile, 16 of the first and
//   the same 16 of the second, with one factor for both, and add up in one accumulator.
// - The codes keep the order of the file's blocks: value j of 16 in the low half of byte j, value
//   j + 8 in the high half. The activations are stored in it too, and a sum does not ask.
//
// The tile: 128 weight rows x 128 activation rows (256 of terms) x 128 values of K a stage, three
// stages in shared memory, in a ring of `mbarrier`s, full and empty. Four warps fill the stages and
// eight multiply, each 64 rows by 64 of terms; `setmaxnreg` moves registers from the first to the
// others. Activation tiles walk fastest, so that the blocks that run together share a weight tile
// and the matrix is read about once.
#pragma once

#include <cuda.h>

#include "common.cuh"

namespace ares_fp4 {

constexpr int TERMS = 2;             // of an activation row
constexpr int BT = 256;              // rows of terms per block
constexpr int BATCH = BT / TERMS;    // activation rows per block
constexpr int BR = 128;              // weight rows per block
constexpr int STAGES = 3;
constexpr int CONSUMER_WARPS = 8;    // 4 quarters of the rows of terms x 2 halves of the weight rows
constexpr int PRODUCER_THREADS = BR;  // a weight row each; a warpgroup, so that setmaxnreg can move registers
constexpr int PRODUCER_REGS = 64, CONSUMER_REGS = 216;  // of 384 threads with 168
constexpr int THREADS = CONSUMER_WARPS * 32 + PRODUCER_THREADS;
constexpr int WARP_T = BT / 4, WARP_R = BR / 2;
constexpr int MMA_T = WARP_T / 16, MMA_R = WARP_R / 8;
constexpr int K64 = 2;               // `mma` steps of 64 values a stage
constexpr int SCALE_SLOTS = (STAGES + 2) / 2;  // a tile of activation scales (256 values of K) serves two stages
constexpr int SCALE_TILE_BYTES = BT * 16;
constexpr int BLOCK_VALUES = 64, BLOCK_BYTES = 36;  // NVFP4: four scales, then 8 bytes of codes for each

// Where term `term` of activation row `row` lies among the rows of terms.
static __device__ __forceinline__ uint32_t term_row(uint32_t row, uint32_t term) {
    return (row / 16) * (16 * TERMS) + 16 * term + row % 16;
}

static __device__ __forceinline__ uint32_t smem_addr(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

static __device__ __forceinline__ void mbar_init(uint64_t* b, uint32_t n) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(smem_addr(b)), "r"(n) : "memory");
}
static __device__ __forceinline__ void mbar_wait(uint64_t* b, uint32_t phase) {
    asm volatile(
        "{\n.reg .pred done;\nwait_loop_%=:\n"
        "mbarrier.try_wait.parity.shared::cta.b64 done, [%0], %1, %2;\n"
        "@done bra wait_done_%=;\nbra wait_loop_%=;\nwait_done_%=:\n}\n"
        :
        : "r"(smem_addr(b)), "r"(phase), "r"(0x989680u)
        : "memory");
}
static __device__ __forceinline__ void mbar_arrive(uint64_t* b) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(smem_addr(b)) : "memory");
}
static __device__ __forceinline__ void mbar_expect_tx(uint64_t* b, uint32_t bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(smem_addr(b)), "r"(bytes) : "memory");
}
// A thread that read a stage orders its loads before the tensor copy that fills it again: an
// arrive alone orders them only against ordinary writes.
static __device__ __forceinline__ void fence_reads_before_refill() {
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}

static __device__ __forceinline__ void tma_load_2d(void* dst, const CUtensorMap* map, int c0, int c1, uint64_t* bar) {
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
        :
        : "r"(smem_addr(dst)), "l"(map), "r"(c0), "r"(c1), "r"(smem_addr(bar))
        : "memory");
}

static __device__ __forceinline__ void ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
}

// c += A (16 activation rows x 64 values) * B (64 x 8 weight rows), both E2M1 with a UE4M3 scale
// for every 16 values.
static __device__ __forceinline__ void mma_fp4(float* c, const uint32_t* a, uint32_t b0, uint32_t b1, uint32_t sfa,
                                               uint32_t sfb) {
    constexpr unsigned short id = 0;
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sfa), "h"(id), "h"(id), "r"(sfb), "h"(id),
          "h"(id));
}

// A tensor map as the argument of a launch: its bytes at the boundary the hardware needs.
struct alignas(64) TensorMap {
    unsigned long long w[16];
};
static_assert(sizeof(TensorMap) == sizeof(CUtensorMap), "a descriptor argument is the descriptor's size");

// What the host fills in (`Product` in src/kernels/fp4.rs, field by field).
struct Params {
    TensorMap a_codes, a_scales;
    const uint8_t* w;
    const float* row_scale;  // the factor of each activation row
    float* y;
    int n_batch, n_in, n_out, batch_tiles;
    float factor;            // the matrix's own (fp4_scales.cuh)
};

struct alignas(128) Shared {
    alignas(128) uint8_t a_codes[STAGES][BT * 64];
    alignas(128) uint8_t b_codes[STAGES][BR * 64];
    alignas(16) uint32_t a_scales[SCALE_SLOTS][BT * 4];
    alignas(16) uint32_t b_scales[STAGES][BR * K64];
    alignas(8) uint64_t full[STAGES];
    alignas(8) uint64_t empty[STAGES];
};
static_assert(sizeof(Shared) <= 99 * 1024, "one block's shared memory");

template <int N, class F>
static __device__ __forceinline__ void with_live(int live, F&& f) {
    if (live >= N) {
        f(std::integral_constant<int, N>{});
    } else if constexpr (N > 1) {
        with_live<N - 1>(live, f);
    }
}

// The bytes of weight scales with the code of a NaN, 0x7f, as ggml decodes it: zero. The top bit is
// not read.
static __device__ __forceinline__ uint32_t scales_of(uint32_t bytes) {
    const uint32_t x = bytes & 0x7F7F7F7Fu;
    const uint32_t nan = ((x + 0x01010101u) >> 7) & 0x01010101u;
    return x & ~(nan * 0x7Fu);
}

// Where the 16-byte piece at `byte` of a row of a stage lies: the pieces are swizzled by the row, as
// the tensor copies put those of the activations, so that a load of a warp meets no bank twice.
static __device__ __forceinline__ int piece(int row, int byte) {
    return row * 64 + (((byte >> 4) ^ ((row >> 1) & 3)) << 4);
}

// Fills the stages: every thread a weight row, thread 0 the copies of the activations.
static __device__ __forceinline__ void produce(const Params& p, Shared& sh, int batch_tile, int row0, int k_stages) {
    const auto map = [](const TensorMap& m) { return reinterpret_cast<const CUtensorMap*>(&m); };
    const int lane = threadIdx.x & 31, row = threadIdx.x;
    const size_t row_bytes = static_cast<size_t>(p.n_in / BLOCK_VALUES) * BLOCK_BYTES;
    // A row past the end repeats the last one; its outputs are not written.
    const uint8_t* const from = p.w + static_cast<size_t>(min(row0 + row, p.n_out - 1)) * row_bytes;
    constexpr int WORDS = K64 * BLOCK_BYTES / 4;
    // The next stage's bytes are on their way while this one's are stored.
    uint32_t held[WORDS], ahead[WORDS];
    const auto load = [&](int kt, uint32_t (&to)[WORDS]) {
#pragma unroll
        for (int i = 0; i < WORDS / 2; i++) {
            const uint2 v = __ldg(reinterpret_cast<const uint2*>(from + static_cast<size_t>(kt) * (K64 * BLOCK_BYTES)) + i);
            to[2 * i] = v.x;
            to[2 * i + 1] = v.y;
        }
    };
    load(0, held);
#pragma unroll 1
    for (int kt = 0; kt < k_stages; kt++) {
        const int stage = kt % STAGES;
        mbar_wait(&sh.empty[stage], 1u ^ ((kt / STAGES) & 1u));
        if (threadIdx.x == 0) {
            // A tile of activation scales covers two stages: fetched on the even one.
            const bool scales = (kt & 1) == 0;
            mbar_expect_tx(&sh.full[stage], BT * 64 + (scales ? SCALE_TILE_BYTES : 0));
            tma_load_2d(sh.a_codes[stage], map(p.a_codes), kt * 64, batch_tile * BT, &sh.full[stage]);
            if (scales) {
                const int tile = batch_tile * (p.n_in / 256) + kt / 2;
                tma_load_2d(sh.a_scales[(kt / 2) % SCALE_SLOTS], map(p.a_scales), 0, tile * 16, &sh.full[stage]);
            }
        }
        if (kt + 1 < k_stages) {
            load(kt + 1, ahead);
        }
#pragma unroll
        for (int k = 0; k < K64; k++) {
            const uint32_t* const block = held + k * (BLOCK_BYTES / 4);
            sh.b_scales[stage][row * K64 + k] = scales_of(block[0]);
#pragma unroll
            for (int half = 0; half < 2; half++) {
                const uint32_t* const q = block + 1 + 4 * half;
                *reinterpret_cast<uint4*>(sh.b_codes[stage] + piece(row, k * 32 + half * 16)) = make_uint4(q[0], q[1], q[2], q[3]);
            }
        }
        __syncwarp();
        if (lane == 0) {
            mbar_arrive(&sh.full[stage]);
        }
#pragma unroll
        for (int i = 0; i < WORDS; i++) {
            held[i] = ahead[i];
        }
    }
}

// Y = X W^T for `n_out` rows of blocks at `w`. Grid: weight tiles times activation tiles; THREADS;
// sizeof(Shared).
static __device__ __forceinline__ void product(const Params& p) {
    extern __shared__ __align__(128) unsigned char ares_fp4_smem[];
    Shared& sh = *reinterpret_cast<Shared*>(ares_fp4_smem);

    const int batch_tile = static_cast<int>(blockIdx.x) % p.batch_tiles;
    const int row0 = (static_cast<int>(blockIdx.x) / p.batch_tiles) * BR;
    const int col0 = batch_tile * BATCH;
    const int k_stages = p.n_in / 128;

    if (threadIdx.x == 0) {
#pragma unroll
        for (int s = 0; s < STAGES; s++) {
            // The producers' warps, and the copies thread 0 asks for.
            mbar_init(&sh.full[s], PRODUCER_THREADS / 32 + 1);
            mbar_init(&sh.empty[s], CONSUMER_WARPS);
        }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();

    if (threadIdx.x < PRODUCER_THREADS) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" ::"n"(PRODUCER_REGS) : "memory");
        produce(p, sh, batch_tile, row0, k_stages);
        return;
    }

    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" ::"n"(CONSUMER_REGS) : "memory");
    const int ct = static_cast<int>(threadIdx.x) - PRODUCER_THREADS;
    const int lane = ct & 31, warp = ct >> 5;
    const int warp_t = warp >> 1, warp_r = warp & 1;

    const int a_matrix = lane >> 3;
    const int a_row = (lane & 7) + ((a_matrix & 1) << 3);
    const int a_byte = (a_matrix >> 1) * 16;
    // One load of four matrices gives two neighbouring fragments of eight weight rows.
    const int b_row = (lane & 7) + (lane >> 4) * 8;
    const int b_byte = ((lane >> 3) & 1) * 16;
    const int sfa_row = ((lane & 1) << 3) | (lane >> 2);
    const int sfb_row = lane >> 2;

    // Both terms of 16 activation rows add up in one place.
    constexpr int GROUPS = MMA_T / TERMS;
    float acc[GROUPS][MMA_R][4] = {};
    // `live` of the warp's groups of 16 activation rows hold rows of the call: the others run no
    // `mma`.
    const auto consume = [&](const auto live) {
#pragma unroll 1
        for (int kt = 0; kt < k_stages; kt++) {
            const int stage = kt % STAGES;
            mbar_wait(&sh.full[stage], (kt / STAGES) & 1u);
#pragma unroll
            for (int k = 0; k < K64; k++) {
                uint32_t af[MMA_T][4], bf[MMA_R][2], as[MMA_T], bs[MMA_R];
#pragma unroll
                for (int t = 0; t < MMA_T; t++) {
                    if (t >= TERMS * decltype(live)::value) {
                        continue;
                    }
                    const int first = warp_t * WARP_T + t * 16;
                    ldmatrix_x4(af[t][0], af[t][1], af[t][2], af[t][3],
                                smem_addr(sh.a_codes[stage] + piece(first + a_row, k * 32 + a_byte)));
                    as[t] = sh.a_scales[(kt / 2) % SCALE_SLOTS][(first + sfa_row) * 4 + (kt & 1) * K64 + k];
                }
#pragma unroll
                for (int r = 0; r < MMA_R; r++) {
                    const int first = warp_r * WARP_R + r * 8;
                    if ((r & 1) == 0) {
                        ldmatrix_x4(bf[r][0], bf[r][1], bf[r + 1][0], bf[r + 1][1],
                                    smem_addr(sh.b_codes[stage] + piece(first + b_row, k * 32 + b_byte)));
                    }
                    const int row = first + sfb_row;
                    bs[r] = sh.b_scales[stage][row * K64 + k];
                }
#pragma unroll
                for (int t = 0; t < MMA_T; t++) {
                    if (t >= TERMS * decltype(live)::value) {
                        continue;
                    }
#pragma unroll
                    for (int r = 0; r < MMA_R; r++) {
                        mma_fp4(acc[t / TERMS][r], af[t], bf[r][0], bf[r][1], as[t], bs[r]);
                    }
                }
            }
            fence_reads_before_refill();
            __syncwarp();
            if (lane == 0) {
                mbar_arrive(&sh.empty[stage]);
            }
        }
    };
    const int groups = (p.n_batch - col0 - warp_t * (WARP_T / TERMS) + 15) / 16;
    if (groups > 0) {
        with_live<GROUPS>(groups, consume);
    } else {
        // No row of the call: the barriers alone keep the ring turning.
#pragma unroll 1
        for (int kt = 0; kt < k_stages; kt++) {
            const int stage = kt % STAGES;
            mbar_wait(&sh.full[stage], (kt / STAGES) & 1u);
            fence_reads_before_refill();
            __syncwarp();
            if (lane == 0) {
                mbar_arrive(&sh.empty[stage]);
            }
        }
        return;
    }

    // A lane holds activation rows lane / 4 and lane / 4 + 8 of each fragment, and weight rows
    // 2 (lane & 3) and the next.
#pragma unroll
    for (int t = 0; t < GROUPS; t++) {
#pragma unroll
        for (int h = 0; h < 2; h++) {
            const int c = col0 + warp_t * (WARP_T / TERMS) + t * 16 + (lane >> 2) + 8 * h;
            if (c >= p.n_batch) {
                continue;
            }
            const float by = p.row_scale[c] * p.factor;
#pragma unroll
            for (int f = 0; f < MMA_R; f++) {
                const int r = row0 + warp_r * WARP_R + 8 * f + 2 * (lane & 3);
                float* const out = p.y + static_cast<size_t>(c) * p.n_out;
#pragma unroll
                for (int e = 0; e < 2; e++) {
                    if (r + e < p.n_out) {
                        out[r + e] = acc[t][f][2 * h + e] * by;
                    }
                }
            }
        }
    }
}

// The largest UE4M3 scale's reach: a row is divided by its largest value over this.
constexpr float REACH = 6.0f * 448.0f;

// The nearest E4M3 to `v` >= 0, which is a UE4M3 scale, and its value.
static __device__ __forceinline__ uint32_t to_e4m3(float v, float& value) {
    unsigned short c;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %1;" : "=h"(c) : "f"(v));
    const uint32_t exp = (c >> 3) & 0xF, man = c & 7;
    value = exp == 0 ? static_cast<float>(man) * (1.0f / 512.0f) : __uint_as_float(((exp + 120) << 23) | (man << 20));
    return c & 0x7F;
}

// The value of an E2M1 code.
static __device__ __forceinline__ float level(uint32_t code) {
    const uint32_t exp = (code >> 1) & 3, man = code & 1;
    const float magnitude = exp == 0 ? 0.5f * static_cast<float>(man) : __uint_as_float(((exp + 126) << 23) | (man << 22));
    return (code & 8) != 0 ? -magnitude : magnitude;
}

// The rows of activations as FP4: for every row a factor, its largest value over REACH; for each
// term and every 16 values a UE4M3 scale and the codes of the nearest levels. The second term is of
// what the first leaves. One warp a row, eight rows a block.
//
//   x       n_batch rows of n_in f32 values
//   codes   n_in / 2 bytes a row of terms (term_row), value j of 16 in the low half of byte j and
//           value j + 8 in the high half
//   scales  tiles of 256 rows of terms by 256 values of K, 16 bytes a row, the rows of the last
//           tile past the call zero
static __device__ __forceinline__ void quantize(const float* __restrict__ x, uint8_t* __restrict__ codes,
                                                uint8_t* __restrict__ scales, float* __restrict__ row_scale, uint32_t n_in,
                                                uint32_t n_batch) {
    const uint32_t lane = threadIdx.x & 31;
    const uint32_t row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const uint32_t groups = n_in / 16, k_tiles = n_in / 256;
    // The scales of a term and of tile `k` of K.
    const auto scales_at = [&](uint32_t term, uint32_t k) {
        const uint32_t at = term_row(row, term);
        return scales + (static_cast<size_t>(at / BT) * k_tiles + k) * SCALE_TILE_BYTES + (at % BT) * 16;
    };
    if (row >= n_batch) {
        for (uint32_t k = lane; k < k_tiles; k += 32) {
#pragma unroll
            for (uint32_t term = 0; term < TERMS; term++) {
                *reinterpret_cast<uint4*>(scales_at(term, k)) = make_uint4(0, 0, 0, 0);
            }
        }
        return;
    }
    const float* const xr = x + static_cast<size_t>(row) * n_in;
    // The largest magnitude by its bits, in which a NaN is above infinity and infinity above every
    // number: `fmaxf` and the rounding to FP4 lose a NaN, and the row would come out as numbers. With
    // the factor of the row not finite every product of the row is a NaN.
    const auto larger = [](uint32_t a, uint32_t b) { return a > b ? a : b; };
    const auto largest_of = [&](const uint4 v) {
        constexpr uint32_t M = 0x7FFFFFFFu;
        return larger(larger(v.x & M, v.y & M), larger(v.z & M, v.w & M));
    };
    uint32_t top = 0;
    for (uint32_t b = lane; b < groups; b += 32) {
#pragma unroll
        for (int i = 0; i < 4; i++) {
            top = larger(top, largest_of(*reinterpret_cast<const uint4*>(xr + 16 * b + 4 * i)));
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        top = larger(top, __shfl_xor_sync(0xffffffffu, top, o));
    }
    const float largest = __uint_as_float(top);
    const float g = largest * (1.0f / REACH);
    if (lane == 0) {
        row_scale[row] = g;
    }
    const auto inverse = [](float v) {
        const float i = v > 0.0f ? 1.0f / v : 0.0f;
        return isfinite(i) ? i : 0.0f;
    };
    const float inv_g = inverse(g);
    for (uint32_t b = lane; b < groups; b += 32) {
        float v[16];
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const float4 t = *reinterpret_cast<const float4*>(xr + 16 * b + 4 * i);
            v[4 * i] = t.x, v[4 * i + 1] = t.y, v[4 * i + 2] = t.z, v[4 * i + 3] = t.w;
        }
#pragma unroll
        for (uint32_t term = 0; term < TERMS; term++) {
            float m = 0.0f;
#pragma unroll
            for (int i = 0; i < 16; i++) {
                m = fmaxf(m, fabsf(v[i]));
            }
            float s;
            const uint32_t byte = to_e4m3(m * inv_g * (1.0f / 6.0f), s);
            const float unit = s * g, inv = inverse(unit);
            uint32_t w[2] = {0, 0};
#pragma unroll
            for (int j = 0; j < 8; j++) {
                unsigned short c;
                // The first source is the high half of the byte.
                asm("{ .reg .b8 t; cvt.rn.satfinite.e2m1x2.f32 t, %2, %1; cvt.u16.u8 %0, t; }"
                    : "=h"(c)
                    : "f"(v[j] * inv), "f"(v[j + 8] * inv));
                w[j >> 2] |= static_cast<uint32_t>(c & 0xff) << (8 * (j & 3));
                v[j] = fmaf(-level(c), unit, v[j]);
                v[j + 8] = fmaf(-level(c >> 4), unit, v[j + 8]);
            }
            const size_t at = static_cast<size_t>(term_row(row, term)) * (n_in / 2) + 8 * b;
            *reinterpret_cast<uint2*>(codes + at) = make_uint2(w[0], w[1]);
            scales_at(term, b / 16)[b & 15] = static_cast<uint8_t>(byte);
        }
    }
}

}  // namespace ares_fp4
