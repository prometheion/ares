// The streamed decode kernels of the routed experts (expert_stream.cuh) for the weight types
// of the Qwen3.8-Flash-Next files: gate and up IQ2_S, IQ2_XXS, IQ1_M (IQ2_XS), Q4_K, Q5_K
// (UD-Q4_K_XL, UD-Q5_K_XL); down Q2_0, Q5_1, Q8_0. One fat binary (build.rs), loaded by
// `ExpertKernels` (src/experts.rs) beside the kernels of every type (experts.cu), which the
// other types and roles keep. A kernel's name says its geometry: gate and up
// `<type>_<rows of a stage>x<stages>`, down `<type>_<rows of a warp>x<stages>`, which
// STREAM_GATE_UP and STREAM_DOWN in src/experts.rs name.

#include "expert_stream.cuh"

#define ARES_XS_ALL(KIND, NAME, S, G, STAGES)                                                     \
    ARES_XS_##KIND##_KERNEL(ares_expert_stream_##NAME##_##G##x##STAGES, S, ARES_MAX_BATCH, G, STAGES) \
    ARES_XS_##KIND##_KERNEL(ares_expert_stream_##NAME##_##G##x##STAGES##_r1, S, 1, G, STAGES)     \
    ARES_XS_##KIND##_KERNEL(ares_expert_stream_##NAME##_##G##x##STAGES##_r2, S, 2, G, STAGES)     \
    ARES_XS_##KIND##_KERNEL(ares_expert_stream_##NAME##_##G##x##STAGES##_r4, S, 4, G, STAGES)

ARES_XS_ALL(GATE_UP, gate_up_iq2_s, XsIQ2S, 1, 2)
ARES_XS_ALL(GATE_UP, gate_up_iq2_s, XsIQ2S, 1, 3)
ARES_XS_ALL(GATE_UP, gate_up_iq2_s, XsIQ2S, 2, 2)
ARES_XS_ALL(GATE_UP, gate_up_iq2_xxs, XsIQ2XXS, 1, 3)
ARES_XS_ALL(GATE_UP, gate_up_iq1_m, XsIQ1M, 1, 3)
ARES_XS_ALL(GATE_UP, gate_up_q4_K, XsQ4K, 1, 3)
ARES_XS_ALL(GATE_UP, gate_up_q5_K, XsQ5K, 1, 3)
ARES_XS_ALL(DOWN, down_q2_0, XsQ20, 8, 2)
ARES_XS_ALL(DOWN, down_q2_0, XsQ20, 8, 3)
ARES_XS_ALL(DOWN, down_q2_0, XsQ20, 16, 3)
ARES_XS_ALL(DOWN, down_q5_1, XsQ51, 8, 3)
ARES_XS_ALL(DOWN, down_q8_0, XsQ80, 8, 2)

// The direct form (experiment): names `ares_expert_direct_<role>_<type>[_<rows of a warp>]`.
#define ARES_XD_GATE_UP_ALL(NAME, T)                                     \
    ARES_XD_GATE_UP_KERNEL(ares_expert_direct_gate_up_##NAME, T, ARES_MAX_BATCH) \
    ARES_XD_GATE_UP_KERNEL(ares_expert_direct_gate_up_##NAME##_r1, T, 1) \
    ARES_XD_GATE_UP_KERNEL(ares_expert_direct_gate_up_##NAME##_r2, T, 2) \
    ARES_XD_GATE_UP_KERNEL(ares_expert_direct_gate_up_##NAME##_r4, T, 4)
#define ARES_XD_DOWN_ALL(NAME, T, TR)                                                   \
    ARES_XD_DOWN_KERNEL(ares_expert_direct_down_##NAME##_##TR, T, ARES_MAX_BATCH, TR)  \
    ARES_XD_DOWN_KERNEL(ares_expert_direct_down_##NAME##_##TR##_r1, T, 1, TR)          \
    ARES_XD_DOWN_KERNEL(ares_expert_direct_down_##NAME##_##TR##_r2, T, 2, TR)          \
    ARES_XD_DOWN_KERNEL(ares_expert_direct_down_##NAME##_##TR##_r4, T, 4, TR)

ARES_XD_GATE_UP_ALL(iq2_s, EngIQ2S)
ARES_XD_GATE_UP_ALL(iq2_xxs, EngIQ2XXS)
ARES_XD_GATE_UP_ALL(iq1_m, EngIQ1M)
ARES_XD_GATE_UP_ALL(q4_K, EngQ4K)
ARES_XD_GATE_UP_ALL(q5_K, EngQ5K)
ARES_XD_DOWN_ALL(q2_0, XdQ20, 4)
ARES_XD_DOWN_ALL(q2_0, XdQ20, 8)
ARES_XD_DOWN_ALL(q5_1, EngQ51, 4)
ARES_XD_DOWN_ALL(q5_1, EngQ51, 8)
ARES_XD_DOWN_ALL(q8_0, EngQ80, 4)
ARES_XD_DOWN_ALL(q8_0, EngQ80, 8)
