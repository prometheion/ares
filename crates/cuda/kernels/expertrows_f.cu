// Many-row expert kernels of more weight types (see expertrows.cu and expertrows_mm.cuh):
// the 4-bit float types, Q1_0 and the floats. A module of its own so that the compiler runs side by side with the
// others; built like expertrows.cu and loaded by `ExpertRowKernels` (src/experts.rs).

#include "common.cuh"
#include "expertrows_mm.cuh"

// Measured with the activation as an argument (docs/dev/experiments/expert-kinds.md).
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 1200
ARES_ER_GATE_UP_BLOCKS(ErOfMm<EngMmMXFP4>, 2, 2)
ARES_ER_GATE_UP_BLOCKS(ErOfMm<EngMmQ10>, 2, 3)
ARES_ER_GATE_UP_BLOCKS(ErOfMm<EngMmF32>, 8, 2)
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 890
ARES_ER_GATE_UP_BLOCKS(ErOfMm<EngMmNVFP4>, 2, 3)
#else
ARES_ER_GATE_UP_BLOCKS(ErOfMm<EngMmNVFP4>, 2, 4)
#endif
#endif

// No bound keeps these as fast with the activation as an argument: SwiGLU without a clamp has them
// to itself (the same page).
ARES_ER_GATE_UP_TWO(mxfp4, ErOfMm<EngMmMXFP4>, 4, 3)
ARES_ER_GATE_UP_TWO(mxfp4, ErOfMm<EngMmMXFP4>, 8, 2)

ARES_ER_MM_TYPE(mxfp4, EngMmMXFP4)
ARES_ER_MM_TYPE(nvfp4, EngMmNVFP4)
ARES_ER_MM_TYPE(q1_0, EngMmQ10)
ARES_ER_MM_TYPE(f32, EngMmF32)
ARES_ER_MM_TYPE(f16, EngMmF16)
ARES_ER_MM_TYPE(bf16, EngMmBF16)
