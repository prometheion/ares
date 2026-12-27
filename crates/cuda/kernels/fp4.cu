// The FP4 products of class 12.0 (fp4.cuh). A module of its own, built for sm_120a alone (build.rs):
// machine code of sm_120 cannot hold the instruction, and no other class has it. Empty for the
// other classes, where nothing loads it (src/kernels/fp4.rs).

#include <type_traits>

#include "fp4.cuh"

extern "C" __global__ void __launch_bounds__(ares_fp4::THREADS, 1) ares_fp4_product(const __grid_constant__ ares_fp4::Params p) {
    ares_fp4::product(p);
}

ARES_KERNEL ares_fp4_quantize(const float* x, uint8_t* codes, uint8_t* scales, float* row_scale, uint32_t n_in, uint32_t n_batch) {
    ares_fp4::quantize(x, codes, scales, row_scale, n_in, n_batch);
}
