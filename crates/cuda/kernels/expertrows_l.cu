// Many-row expert kernels of more weight types (see expertrows.cu and expertrows_mm.cuh):
// the legacy 4- and 5-bit types and the ternary ones. A module of its own so that the compiler runs side by side with the
// others; built like expertrows.cu and loaded by `ExpertRowKernels` (src/experts.rs).

#include "common.cuh"
#include "expertrows_mm.cuh"

// Measured with the activation as an argument on classes 8.6 and 8.9
// (docs/dev/experiments/expert-kinds.md); Turing (75) was not timed and takes no bound here.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
ARES_ER_GATE_UP_BLOCKS(ErOfMm<EngMmQ40>, 2, 5)
ARES_ER_GATE_UP_BLOCKS(ErOfMm<EngMmQ41>, 2, 5)
#elif !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
ARES_ER_GATE_UP_BLOCKS(ErOfMm<EngMmQ40>, 8, 3)
#endif

// No bound keeps these as fast with the activation as an argument: SwiGLU without a clamp has them
// to itself (the same page).
ARES_ER_GATE_UP_TWO(q5_0, ErOfMm<EngMmQ50>, 1, 3)
ARES_ER_GATE_UP_TWO(q5_0, ErOfMm<EngMmQ50>, 8, 2)

ARES_ER_MM_TYPE(q4_0, EngMmQ40)
ARES_ER_MM_TYPE(q4_1, EngMmQ41)
ARES_ER_MM_TYPE(q5_0, EngMmQ50)
ARES_ER_MM_TYPE(q5_1, EngMmQ51)
ARES_ER_MM_TYPE(tq1_0, EngMmTQ10)
ARES_ER_MM_TYPE(tq2_0, EngMmTQ20)
