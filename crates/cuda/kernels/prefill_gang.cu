// The third prefill module: the gang kernels (mmg.cuh), which decode every weight once a launch,
// for the types that have no device layout (mmr_codes.cuh). The Rust side makes the same names
// from the types of src/kernels/types.rs that `has_kernels` (src/kernels/gang.rs) picks.

#include "common.cuh"

// Empty where they are not built: Turing's paths and AMD's cards (src/kernels/gang.rs loads none).
#if !ARES_TURING
#include "mm_types.cuh"
#include "mm_types_more.cuh"
#include "mmg.cuh"

ARES_GANG_I8(iq3_s, EngMmIQ3S)
ARES_GANG_I8(iq3_xxs, EngMmIQ3XXS)
ARES_GANG_I8(iq2_s, EngMmIQ2S)
ARES_GANG_I8(iq2_xs, EngMmIQ2XS)

ARES_GANG_F16(iq3_s, EngMmIQ3S)
ARES_GANG_F16(iq3_xxs, EngMmIQ3XXS)
ARES_GANG_F16(iq2_s, EngMmIQ2S)
ARES_GANG_F16(iq2_xs, EngMmIQ2XS)
ARES_GANG_F16(iq2_xxs, EngMmIQ2XXS)
ARES_GANG_F16(iq1_s, EngMmIQ1S)
ARES_GANG_F16(iq1_m, EngMmIQ1M)
ARES_GANG_F16(q2_0, EngMmQ20)
ARES_GANG_F16(tq1_0, EngMmTQ10)
ARES_GANG_F16(tq2_0, EngMmTQ20)
ARES_GANG_F16(mxfp4, EngMmMXFP4)
ARES_GANG_F16(nvfp4, EngMmNVFP4)
ARES_GANG_F16(q1_0, EngMmQ10)
#endif
