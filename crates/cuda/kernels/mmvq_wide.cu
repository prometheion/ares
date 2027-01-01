// The decode kernels of mmvq.cuh and mmvq_float.cuh for 16 rows of activations in one launch, for the
// types whose tile kernels have no int8 form (mm_stream.cu has the others): the wide steps of a mixture
// that are only a little wider than a decode step. The tile kernels (mm.cuh) decode a whole matrix
// into shared memory whatever the rows; here the weights stream through registers, as for one row, and
// are read once for all rows. A module of its own (build.rs). The Rust side makes the names from
// the types of src/kernels/types.rs (`ares_mmvq_wide_<type>`, Kernels::matvec_rows).
//
// A warp computes one output row in place of two, so a lane holds as many sums as for eight rows of
// activations. Every output is made by the code of the kernel for eight rows (ares_mmvq_tile,
// ares_mmvf_tile), so a row has the same bits whatever rows are beside it.

#include "mmvq_q4_K.cuh"
#include "mmvq_kquants.cuh"
#include "mmvq_iquants.cuh"
#include "mmvq_more.cuh"
#include "mmvq_float.cuh"

#define ARES_MMVQ_WIDE_ROWS 16
#define ARES_MMVQ_WIDE(SUFFIX, T)                                                              \
    extern "C" __global__ void __launch_bounds__(ARES_MMVQ_WARPS * 32) ares_mmvq_wide_##SUFFIX( \
        const uint8_t* w, const int8_t* aq, float* y, uint32_t n_in, uint32_t n_out,         \
        uint32_t n_batch, float factor) {                                                     \
        ares_mmvq<T, ARES_MMVQ_WARPS, 1, ARES_MMVQ_WIDE_ROWS>(w, aq, y, n_in, n_out, n_batch, factor); \
    }
#define ARES_MMVF_WIDE(SUFFIX, T)                                                              \
    extern "C" __global__ void __launch_bounds__(ARES_MMVQ_WARPS * 32) ares_mmvq_wide_##SUFFIX( \
        const uint8_t* w, const int8_t* aq, float* y, uint32_t n_in, uint32_t n_out,         \
        uint32_t n_batch, float) {                                                            \
        ares_mmvf<T, ARES_MMVQ_WARPS, 1, ARES_MMVQ_WIDE_ROWS>(w, aq, y, n_in, n_out, n_batch);  \
    }

ARES_MMVQ_WIDE(q4_0, EngQ40)
ARES_MMVQ_WIDE(q4_1, EngQ41)
ARES_MMVQ_WIDE(q5_0, EngQ50)
ARES_MMVQ_WIDE(q5_1, EngQ51)
ARES_MMVQ_WIDE(mxfp4, EngMXFP4)
ARES_MMVQ_WIDE(nvfp4, EngNVFP4)
ARES_MMVQ_WIDE(q2_K, EngQ2K)
ARES_MMVQ_WIDE(iq2_xxs, EngIQ2XXS)
ARES_MMVQ_WIDE(iq1_s, EngIQ1S)
ARES_MMVQ_WIDE(iq1_m, EngIQ1M)
ARES_MMVQ_WIDE(tq1_0, EngTQ10)
ARES_MMVQ_WIDE(tq2_0, EngTQ20)
ARES_MMVQ_WIDE(q1_0, EngQ10)
ARES_MMVQ_WIDE(q2_0, EngQ20)
ARES_MMVF_WIDE(f32, AresF32)
ARES_MMVF_WIDE(f16, AresF16)
ARES_MMVF_WIDE(bf16, AresBF16)
