// Many-row expert kernels of more weight types (see expertrows.cu and expertrows_mm.cuh):
// the i-quants of 3 bits and fewer (gate and up of four of them are in expertrows.cu, so only their down is here) and gate and up of Q2_0. A module of its own so that the compiler runs side by side with the
// others; built like expertrows.cu and loaded by `ExpertRowKernels` (src/experts.rs).

#include "common.cuh"
#include "expertrows_mm.cuh"

// Measured with the activation as an argument on classes 8.6 and 8.9
// (docs/dev/experiments/expert-kinds.md); Turing (75) was not timed and takes no bound here.
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 1200
ARES_ER_GATE_UP_BLOCKS(ErOfMm<EngMmIQ3XXS>, 4, 4)
ARES_ER_GATE_UP_BLOCKS(ErOfMm<EngMmIQ2XS>, 4, 4)
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
ARES_ER_GATE_UP_BLOCKS(ErOfMm<EngMmQ20>, 2, 5)
#endif
ARES_ER_GATE_UP_BLOCKS(ErOfMm<EngMmQ20>, 8, 2)
#endif

// No bound keeps these as fast with the activation as an argument: SwiGLU without a clamp has them
// to itself (the same page).
ARES_ER_GATE_UP_TWO(iq2_xs, ErOfMm<EngMmIQ2XS>, 2, 3)

ARES_ER_MM_TYPE(iq3_s, EngMmIQ3S)
ARES_ER_MM_TYPE(iq3_xxs, EngMmIQ3XXS)
ARES_ER_MM_TYPE(iq2_xs, EngMmIQ2XS)
ARES_ER_MM_DOWN(iq2_s, EngMmIQ2S)
ARES_ER_MM_DOWN(iq2_xxs, EngMmIQ2XXS)
ARES_ER_MM_DOWN(iq1_s, EngMmIQ1S)
ARES_ER_MM_DOWN(iq1_m, EngMmIQ1M)
ARES_ER_MM_GATE_UP(q2_0, EngMmQ20)
