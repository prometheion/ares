// Two products of the same activations in one launch: the decode kernels of mmvq.cuh and
// mmvq_float.cuh for two matrices of one weight type, and beside them a small F32 matrix
// that reads the f32 copy of the activations. A module of its own (build.rs), so that it
// compiles beside module.cu. The Rust side makes the names from the types of
// src/kernels/types.rs (`ares_mmvq_two_<type>`).
//
// Why: in a decode step of a mixture the products of 64 rows or fewer (the shared expert's
// gate and up, attention's K and V, the recurrent block's beta and alpha) are bound by the
// latency of a launch, not by their bytes: about 4 us each on an RTX 4070 for 1 MB (#265).
// Their thread blocks are few, so the blocks of both matrices (and of the shared expert's
// scalar gate, one F32 row) fit the device at once in a single launch.
//
// Each tile of rows is computed by the code of the one-matrix kernel (ares_mmvq_tile,
// ares_mmvf_tile), so every output has the bits of that kernel. `scale` (may be null)
// multiplies the outputs of the first matrix by sigmoid(scale[b]) for batch row b, with the
// arithmetic of ares_q4_gate_scale: the shared expert's down product written already
// scaled by its scalar gate. `factor0` and `factor1` are those of the two matrices, for a type
// whose matrices have one (fp4_scales.cuh).
//
// Grid: the tiles of the first matrix, then those of the second, then those of the F32
// matrix, a thread block each; for a type that walks (ARES_MMVQ_WALK_TABLE_BYTES) fewer
// blocks, each taking tiles in steps of the grid.

#include "mmvq_q4_K.cuh"
#include "mmvq_kquants.cuh"
#include "mmvq_iquants.cuh"
#include "mmvq_more.cuh"
#include "mmvq_float.cuh"

#define ARES_MMVQ_TILE_ROWS (ARES_MMVQ_WARPS * ARES_MMVQ_ROWS)

// One tile of the F32 matrix beside the two.
static __device__ __forceinline__ void ares_mmvq_two_side(
    const uint8_t* side, float* y_side, uint32_t n_side, const int8_t* aq, uint32_t n_in,
    uint32_t n_batch, uint32_t tile) {
    const float* x = reinterpret_cast<const float*>(aq + ares_act_x_offset(static_cast<size_t>(n_batch) * n_in));
    ares_mmvf_tile<AresF32, ARES_MMVQ_WARPS, ARES_MMVQ_ROWS>(side, x, y_side, n_in, n_side, n_batch, tile,
                                                             nullptr);
}

// The two products for a quantized type `T`.
template <class T>
static __device__ __forceinline__ void ares_mmvq_two(
    const uint8_t* w0, float* y0, uint32_t n_out0, const uint8_t* w1, float* y1, uint32_t n_out1,
    const uint8_t* side, float* y_side, uint32_t n_side, const float* scale, const int8_t* aq,
    uint32_t n_in, uint32_t n_batch, float factor0, float factor1) {
    __shared__ __align__(16) uint8_t smem[T::SMEM_BYTES > 0 ? T::SMEM_BYTES : 1];
    if (T::SMEM_BYTES > 0) {
        T::init(smem, threadIdx.x, ARES_MMVQ_WARPS * 32);
        __syncthreads();
    }
    const float2* ad =
        reinterpret_cast<const float2*>(aq + ares_act_ds_offset(static_cast<size_t>(n_batch) * n_in));
    const uint32_t t0 = (n_out0 + ARES_MMVQ_TILE_ROWS - 1) / ARES_MMVQ_TILE_ROWS;
    const uint32_t t1 = (n_out1 + ARES_MMVQ_TILE_ROWS - 1) / ARES_MMVQ_TILE_ROWS;
    const uint32_t ts = (n_side + ARES_MMVQ_TILE_ROWS - 1) / ARES_MMVQ_TILE_ROWS;
    const auto one = [&](const uint32_t tile) {
        if (tile < t0) {
            ares_mmvq_tile<T, ARES_MMVQ_WARPS, ARES_MMVQ_ROWS>(w0, aq, ad, y0, n_in, n_out0, n_batch, tile, smem,
                                                               scale, factor0);
        } else if (tile < t0 + t1) {
            ares_mmvq_tile<T, ARES_MMVQ_WARPS, ARES_MMVQ_ROWS>(w1, aq, ad, y1, n_in, n_out1, n_batch, tile - t0,
                                                               smem, nullptr, factor1);
        } else {
            ares_mmvq_two_side(side, y_side, n_side, aq, n_in, n_batch, tile - t0 - t1);
        }
    };
    if constexpr (T::SMEM_BYTES >= ARES_MMVQ_WALK_TABLE_BYTES) {
        for (uint32_t tile = blockIdx.x; tile < t0 + t1 + ts; tile += gridDim.x) {
            one(tile);
        }
    } else {
        one(blockIdx.x);
    }
}

// The two products for a float type `T` (F32, F16, BF16).
template <class T>
static __device__ __forceinline__ void ares_mmvf_two(
    const uint8_t* w0, float* y0, uint32_t n_out0, const uint8_t* w1, float* y1, uint32_t n_out1,
    const uint8_t* side, float* y_side, uint32_t n_side, const float* scale, const int8_t* aq,
    uint32_t n_in, uint32_t n_batch, float, float) {
    const float* x = reinterpret_cast<const float*>(aq + ares_act_x_offset(static_cast<size_t>(n_batch) * n_in));
    const uint32_t t0 = (n_out0 + ARES_MMVQ_TILE_ROWS - 1) / ARES_MMVQ_TILE_ROWS;
    const uint32_t t1 = (n_out1 + ARES_MMVQ_TILE_ROWS - 1) / ARES_MMVQ_TILE_ROWS;
    const uint32_t tile = blockIdx.x;
    if (tile < t0) {
        ares_mmvf_tile<T, ARES_MMVQ_WARPS, ARES_MMVQ_ROWS>(w0, x, y0, n_in, n_out0, n_batch, tile, scale);
    } else if (tile < t0 + t1) {
        ares_mmvf_tile<T, ARES_MMVQ_WARPS, ARES_MMVQ_ROWS>(w1, x, y1, n_in, n_out1, n_batch, tile - t0, nullptr);
    } else {
        ares_mmvq_two_side(side, y_side, n_side, aq, n_in, n_batch, tile - t0 - t1);
    }
}

#define ARES_MMVQ_TWO_ARGS                                                                     \
    const uint8_t *w0, float *y0, uint32_t n_out0, const uint8_t *w1, float *y1, uint32_t n_out1, \
        const uint8_t *side, float *y_side, uint32_t n_side, const float *scale, const int8_t *aq, \
        uint32_t n_in, uint32_t n_batch, float factor0, float factor1
#define ARES_MMVQ_TWO_PASS w0, y0, n_out0, w1, y1, n_out1, side, y_side, n_side, scale, aq, n_in, n_batch, \
    factor0, factor1

#define ARES_MMVQ_TWO_KERNEL(NAME, T)                                                          \
    extern "C" __global__ void __launch_bounds__(ARES_MMVQ_WARPS * 32) NAME(ARES_MMVQ_TWO_ARGS) { \
        ares_mmvq_two<T>(ARES_MMVQ_TWO_PASS);                                                    \
    }
#define ARES_MMVF_TWO_KERNEL(NAME, T)                                                          \
    extern "C" __global__ void __launch_bounds__(ARES_MMVQ_WARPS * 32) NAME(ARES_MMVQ_TWO_ARGS) { \
        ares_mmvf_two<T>(ARES_MMVQ_TWO_PASS);                                                    \
    }

ARES_MMVQ_TWO_KERNEL(ares_mmvq_two_q4_K, EngQ4K)
ARES_MMVQ_TWO_KERNEL(ares_mmvq_two_q5_K, EngQ5K)
ARES_MMVQ_TWO_KERNEL(ares_mmvq_two_q6_K, EngQ6K)
ARES_MMVQ_TWO_KERNEL(ares_mmvq_two_q3_K, EngQ3K)
ARES_MMVQ_TWO_KERNEL(ares_mmvq_two_iq4_xs, EngIQ4XS)
ARES_MMVQ_TWO_KERNEL(ares_mmvq_two_iq4_nl, EngIQ4NL)
ARES_MMVQ_TWO_KERNEL(ares_mmvq_two_iq3_s, EngIQ3S)
ARES_MMVQ_TWO_KERNEL(ares_mmvq_two_iq3_xxs, EngIQ3XXS)
ARES_MMVQ_TWO_KERNEL(ares_mmvq_two_iq2_s, EngIQ2S)
ARES_MMVQ_TWO_KERNEL(ares_mmvq_two_iq2_xs, EngIQ2XS)
ARES_MMVQ_TWO_KERNEL(ares_mmvq_two_q8_0, EngQ80)
ARES_MMVQ_TWO_KERNEL(ares_mmvq_two_q4_0, EngQ40)
ARES_MMVQ_TWO_KERNEL(ares_mmvq_two_q4_1, EngQ41)
ARES_MMVQ_TWO_KERNEL(ares_mmvq_two_q5_0, EngQ50)
ARES_MMVQ_TWO_KERNEL(ares_mmvq_two_q5_1, EngQ51)
ARES_MMVQ_TWO_KERNEL(ares_mmvq_two_mxfp4, EngMXFP4)
ARES_MMVQ_TWO_KERNEL(ares_mmvq_two_nvfp4, EngNVFP4)
ARES_MMVQ_TWO_KERNEL(ares_mmvq_two_q2_K, EngQ2K)
ARES_MMVQ_TWO_KERNEL(ares_mmvq_two_iq2_xxs, EngIQ2XXS)
ARES_MMVQ_TWO_KERNEL(ares_mmvq_two_iq1_s, EngIQ1S)
ARES_MMVQ_TWO_KERNEL(ares_mmvq_two_iq1_m, EngIQ1M)
ARES_MMVQ_TWO_KERNEL(ares_mmvq_two_tq1_0, EngTQ10)
ARES_MMVQ_TWO_KERNEL(ares_mmvq_two_tq2_0, EngTQ20)
ARES_MMVQ_TWO_KERNEL(ares_mmvq_two_q1_0, EngQ10)
ARES_MMVQ_TWO_KERNEL(ares_mmvq_two_q2_0, EngQ20)
ARES_MMVF_TWO_KERNEL(ares_mmvq_two_f32, AresF32)
ARES_MMVF_TWO_KERNEL(ares_mmvq_two_f16, AresF16)
ARES_MMVF_TWO_KERNEL(ares_mmvq_two_bf16, AresBF16)
