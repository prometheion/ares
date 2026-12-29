// The kernels of the mixture of experts: the router and the routed experts of
// a decode step, addressed through a slot table. One fat binary (build.rs),
// loaded by `ExpertKernels` (src/experts.rs).

#include "common.cuh"
#include "mmvq.cuh"
#include "mmvq_q4_K.cuh"
#include "mmvq_kquants.cuh"
#include "mmvq_iquants.cuh"
#include "mmvq_more.cuh"
#include "mmvq_float.cuh"
#include "expert_layout.cuh"
#include "expert_router.cuh"
#include "expert_ffn.cuh"
#include "expert_down_q2.cuh"
#include "expert_predict.cuh"
#include "expert_drafter.cuh"

// The router's logits: its matrix is F32 and multiplies the rows exactly. A warp takes one
// expert, ARES_ROUTER_WARPS of them a block (ares_mmvf sums a row the same way whatever its
// warp takes and its block holds, so the logits have the same bits in any such shape).
extern "C" __global__ void __launch_bounds__(ARES_ROUTER_WARPS * 32) ares_expert_logits(
    const uint8_t* w, const int8_t* aq, float* y, uint32_t n_in, uint32_t n_out, uint32_t n_batch) {
    ares_mmvf<AresF32, ARES_ROUTER_WARPS, 1>(w, aq, y, n_in, n_out, n_batch);
}

// The gate and up kernels that the compiler gave other registers with the activation as an argument
// than before it: more, enough that fewer blocks would share a multiprocessor, or fewer, at the
// price of a slower loop. Bounded so, each is as fast as it was (examples/expert_types_bench.rs on
// an RTX 5060 Ti, a 4070 and a 3060; docs/dev/experiments/expert-kinds.md).
#define ARES_GATE_UP_BLOCKS(T, NB, BLOCKS)           \
    template <>                                      \
    struct AresGateUpBlocks<T, NB> {                 \
        static constexpr int value = BLOCKS;         \
    };
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
ARES_GATE_UP_BLOCKS(EngIQ2S, 2, 4)
ARES_GATE_UP_BLOCKS(EngIQ3S, 1, 3)
ARES_GATE_UP_BLOCKS(EngIQ3S, 2, 3)
ARES_GATE_UP_BLOCKS(EngIQ3S, ARES_MAX_BATCH, 3)
ARES_GATE_UP_BLOCKS(EngIQ3XXS, 2, 3)
ARES_GATE_UP_BLOCKS(EngIQ4NL, 1, 5)
ARES_GATE_UP_BLOCKS(EngMXFP4, 4, 6)
ARES_GATE_UP_BLOCKS(EngNVFP4, 2, 5)
ARES_GATE_UP_BLOCKS(EngQ3K, 1, 5)
ARES_GATE_UP_BLOCKS(EngQ51, 1, 5)
ARES_GATE_UP_BLOCKS(EngQ6K, 2, 3)
ARES_GATE_UP_BLOCKS(EngTQ10, 1, 4)
ARES_GATE_UP_BLOCKS(EngTQ20, 4, 4)
#else
ARES_GATE_UP_BLOCKS(EngIQ1S, 1, 3)
ARES_GATE_UP_BLOCKS(EngIQ2XS, ARES_MAX_BATCH, 4)
ARES_GATE_UP_BLOCKS(EngIQ4NL, ARES_MAX_BATCH, 4)
ARES_GATE_UP_BLOCKS(EngIQ3S, 1, 4)
ARES_GATE_UP_BLOCKS(EngIQ4XS, 1, 3)
ARES_GATE_UP_BLOCKS(EngIQ4XS, 2, 4)
ARES_GATE_UP_BLOCKS(EngQ3K, 2, 4)
ARES_GATE_UP_BLOCKS(EngQ3K, 4, 4)
ARES_GATE_UP_BLOCKS(EngQ3K, ARES_MAX_BATCH, 4)
ARES_GATE_UP_BLOCKS(EngQ40, ARES_MAX_BATCH, 3)
ARES_GATE_UP_BLOCKS(EngQ50, 1, 2)
ARES_GATE_UP_BLOCKS(EngQ6K, 1, 4)
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 890
ARES_GATE_UP_BLOCKS(EngIQ3S, 4, 4)
#else
ARES_GATE_UP_BLOCKS(EngQ2K, 2, 4)
#endif
#endif

// Gate and up, and down, for every weight type: an expert's matrices may be stored in any
// of them (a row must be whole blocks of the type). The Rust side (src/experts.rs) makes
// the same names from the types of src/kernels/types.rs. Each for steps of up to 8 rows,
// and `_r1`, `_r2`, `_r4` for steps of up to 1, 2 and 4 (expert_ffn.cuh, `ares_expert_dots`).
#define ARES_EXPERT_ROWS(SUFFIX, T, NB)                                      \
    ARES_EXPERT_GATE_UP_KERNEL(ares_expert_gate_up_##SUFFIX, T, NB)          \
    ARES_EXPERT_DOWN_KERNEL(ares_expert_down_##SUFFIX, T, NB)
#define ARES_EXPERT_TYPE(SUFFIX, T)                  \
    ARES_EXPERT_ROWS(SUFFIX, T, ARES_MAX_BATCH)      \
    ARES_EXPERT_ROWS(SUFFIX##_r1, T, 1)              \
    ARES_EXPERT_ROWS(SUFFIX##_r2, T, 2)              \
    ARES_EXPERT_ROWS(SUFFIX##_r4, T, 4)

ARES_EXPERT_TYPE(q4_K, EngQ4K)
ARES_EXPERT_TYPE(q5_K, EngQ5K)
ARES_EXPERT_TYPE(q6_K, EngQ6K)
ARES_EXPERT_TYPE(q3_K, EngQ3K)
ARES_EXPERT_TYPE(q2_K, EngQ2K)
ARES_EXPERT_TYPE(iq4_xs, EngIQ4XS)
ARES_EXPERT_TYPE(iq4_nl, EngIQ4NL)
ARES_EXPERT_TYPE(iq3_s, EngIQ3S)
ARES_EXPERT_TYPE(iq3_xxs, EngIQ3XXS)
ARES_EXPERT_TYPE(iq2_s, EngIQ2S)
ARES_EXPERT_TYPE(iq2_xs, EngIQ2XS)
ARES_EXPERT_TYPE(iq2_xxs, EngIQ2XXS)
ARES_EXPERT_TYPE(iq1_s, EngIQ1S)
ARES_EXPERT_TYPE(iq1_m, EngIQ1M)
ARES_EXPERT_TYPE(q8_0, EngQ80)
ARES_EXPERT_TYPE(q4_0, EngQ40)
ARES_EXPERT_TYPE(q4_1, EngQ41)
ARES_EXPERT_TYPE(q5_0, EngQ50)
ARES_EXPERT_TYPE(q5_1, EngQ51)
ARES_EXPERT_TYPE(tq1_0, EngTQ10)
ARES_EXPERT_TYPE(tq2_0, EngTQ20)
ARES_EXPERT_TYPE(mxfp4, EngMXFP4)
ARES_EXPERT_TYPE(nvfp4, EngNVFP4)
ARES_EXPERT_TYPE(q1_0, EngQ10)
ARES_EXPERT_TYPE(q2_0, EngQ20)
ARES_EXPERT_TYPE(f32, EngExpertFloat<AresF32>)
ARES_EXPERT_TYPE(f16, EngExpertFloat<AresF16>)
ARES_EXPERT_TYPE(bf16, EngExpertFloat<AresBF16>)

// Q2_0 as down, its codes multiplied in their fields (expert_down_q2.cuh): for steps of up to
// 1, 2, 4 and 8 rows, with 2, 2, 2 and 3 rows a lane (FIELDS_ROWS in src/experts.rs).
ARES_EXPERT_DOWN_FIELDS_KERNEL(ares_expert_down_fields_q2_0, ARES_MAX_BATCH, 3)
ARES_EXPERT_DOWN_FIELDS_KERNEL(ares_expert_down_fields_q2_0_r1, 1, 2)
ARES_EXPERT_DOWN_FIELDS_KERNEL(ares_expert_down_fields_q2_0_r2, 2, 2)
ARES_EXPERT_DOWN_FIELDS_KERNEL(ares_expert_down_fields_q2_0_r4, 4, 2)

// Gate and up in the whole-row form (expert_ffn.cuh) for the types where it is faster
// (WHOLE_ROW_GATE_UP in src/experts.rs).
#define ARES_EXPERT_WHOLE_TYPE(SUFFIX, T)                                              \
    ARES_EXPERT_GATE_UP_WHOLE_KERNEL(ares_expert_gate_up_whole_##SUFFIX, T, ARES_MAX_BATCH) \
    ARES_EXPERT_GATE_UP_WHOLE_KERNEL(ares_expert_gate_up_whole_##SUFFIX##_r1, T, 1)    \
    ARES_EXPERT_GATE_UP_WHOLE_KERNEL(ares_expert_gate_up_whole_##SUFFIX##_r2, T, 2)    \
    ARES_EXPERT_GATE_UP_WHOLE_KERNEL(ares_expert_gate_up_whole_##SUFFIX##_r4, T, 4)

ARES_EXPERT_WHOLE_TYPE(iq2_xxs, EngIQ2XXS)
ARES_EXPERT_WHOLE_TYPE(iq1_m, EngIQ1M)

// Gate and up in the plain form's second shape (expert_ffn.cuh), for the types of the Flash-Next
// files whose gate and up take the plain form: which shape runs for each number of rows is
// measured on the device (ExpertKernels::measure in src/experts.rs, GATE_UP_SHAPED).
#define ARES_EXPERT_W4_TYPE(SUFFIX, T, MIN_BLOCKS_2)                                         \
    ARES_EXPERT_GATE_UP_W4_KERNEL(ares_expert_gate_up_w4_##SUFFIX, T, ARES_MAX_BATCH, 1)         \
    ARES_EXPERT_GATE_UP_W4_KERNEL(ares_expert_gate_up_w4_##SUFFIX##_r1, T, 1, 8)                \
    ARES_EXPERT_GATE_UP_W4_KERNEL(ares_expert_gate_up_w4_##SUFFIX##_r2, T, 2, MIN_BLOCKS_2)     \
    ARES_EXPERT_GATE_UP_W4_KERNEL(ares_expert_gate_up_w4_##SUFFIX##_r4, T, 4, 1)

// At one row each fits 64 registers; at two IQ2_S does, Q4_K and Q5_K spill (ptxas, sm_86).
// Bounded so, gate and up of IQ2_S at one row took 38.7 us on the RTX 4060 Ti against 42.5
// unbounded and 42.6 in the first shape (the micro bench, random weights).
ARES_EXPERT_W4_TYPE(iq2_s, EngIQ2S, 8)
ARES_EXPERT_W4_TYPE(q4_K, EngQ4K, 1)
ARES_EXPERT_W4_TYPE(q5_K, EngQ5K, 1)

// Down in rows (expert_ffn.cuh, ares_expert_down_rows: 4 output rows a warp, 2 warps a block) for
// the down types of the UD files with blocks of 32 values; whether it runs in place of the
// template's kernel is measured on the device (DOWN_IN_ROWS in src/experts.rs).
#define ARES_EXPERT_ROWS_TYPE(SUFFIX, T)                                                        \
    ARES_EXPERT_DOWN_ROWS_KERNEL(ares_expert_down_rows_##SUFFIX, T, ARES_MAX_BATCH, 4, 2)       \
    ARES_EXPERT_DOWN_ROWS_KERNEL(ares_expert_down_rows_##SUFFIX##_r1, T, 1, 4, 2)               \
    ARES_EXPERT_DOWN_ROWS_KERNEL(ares_expert_down_rows_##SUFFIX##_r2, T, 2, 4, 2)               \
    ARES_EXPERT_DOWN_ROWS_KERNEL(ares_expert_down_rows_##SUFFIX##_r4, T, 4, 4, 2)

ARES_EXPERT_ROWS_TYPE(q5_1, EngQ51)
ARES_EXPERT_ROWS_TYPE(q8_0, EngQ80)
