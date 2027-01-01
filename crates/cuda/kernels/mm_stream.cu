// The products of steps of 9 to 64 rows (mm_stream.cuh), for the types whose tile kernels have an
// int8 form. A module of its own (build.rs). The Rust side makes the names from the types of
// src/kernels/types.rs: ares_mm_st<rows>_<type>.

#include "common.cuh"
#include "mm_stream.cuh"

#if ARES_HIP
#define ARES_MM_STREAM_KERNEL(NAME, T, R)
#else
#define ARES_MM_STREAM_KERNEL(NAME, T, R)                                                     \
    extern "C" __global__ void __launch_bounds__(ARES_ST_WARPS * 32) NAME(                      \
        const uint8_t* w, const int8_t* aq, float* y, uint32_t n_in, uint32_t n_out,          \
        uint32_t n_batch) {                                                                    \
        ares_mm_stream<T, R>(w, aq, y, n_in, n_out, n_batch);                                   \
    }
#endif
#define ARES_MM_STREAM(SUFFIX, T)                    \
    ARES_MM_STREAM_KERNEL(ares_mm_st16_##SUFFIX, T, 16) \
    ARES_MM_STREAM_KERNEL(ares_mm_st32_##SUFFIX, T, 32) \
    ARES_MM_STREAM_KERNEL(ares_mm_st64_##SUFFIX, T, 64)

ARES_MM_STREAM(q4_K, EngMmQ4K)
ARES_MM_STREAM(q5_K, EngMmQ5K)
ARES_MM_STREAM(q6_K, EngMmQ6K)
ARES_MM_STREAM(q3_K, EngMmQ3K)
ARES_MM_STREAM(iq4_xs, EngMmIQ4XS)
ARES_MM_STREAM(iq4_nl, EngMmIQ4NL)
ARES_MM_STREAM(iq3_s, EngMmIQ3S)
ARES_MM_STREAM(iq3_xxs, EngMmIQ3XXS)
ARES_MM_STREAM(iq2_s, EngMmIQ2S)
ARES_MM_STREAM(iq2_xs, EngMmIQ2XS)
ARES_MM_STREAM(q8_0, EngMmQ80)
