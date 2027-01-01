// The many-row expert kernels: the plan of a layer's picks and the tile kernels that
// compute the experts' products for any number of rows on the tensor cores. A module
// of its own (see build.rs); it uses `mma.m16n8k16` with f16 inputs and `cp.async`, as
// the prefill module does.
// Loaded by `ExpertRowKernels` (src/experts.rs), which makes the same names from the types
// of src/kernels/types.rs and finds the module of each by asking for it.

#include "common.cuh"
#include "expertrows_plan.cuh"
#include "expertrows_down.cuh"
#include "mm_types_more.cuh"

// Gate and up of the types that have a decoder written for these kernels
// (expertrows_types.cuh; IQ1_S's is next to its tile kernel in mm_types_more.cuh), and down
// of Q2_0: the types of the model the kernels were made for. Every other type, and these in
// the other role, come through the decoders of the dense tile kernels
// (expertrows_k.cu, expertrows_i.cu, expertrows_l.cu, expertrows_f.cu).
// Measured with the activation as an argument (docs/dev/experiments/expert-kinds.md).
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
ARES_ER_GATE_UP_BLOCKS(ErIQ2XXS, 1, 4)
ARES_ER_GATE_UP_BLOCKS(ErIQ2XXS, 8, 2)
#else
ARES_ER_GATE_UP_BLOCKS(ErIQ1S, 4, 2)
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 890
ARES_ER_GATE_UP_BLOCKS(ErIQ2XXS, 1, 2)
#endif
#endif
// No bound keeps these as fast with the activation as an argument: SwiGLU without a clamp has them
// to itself (the same page).
ARES_ER_GATE_UP_TWO(iq2_xxs, ErIQ2XXS, 4, 3)
ARES_ER_GATE_UP_TWO(iq1_m, ErIQ1M, 1, 3)
ARES_ER_GATE_UP_SIZES(ares_er_gate_up_iq2_s, ErIQ2S)
ARES_ER_GATE_UP_SIZES(ares_er_gate_up_iq2_xxs, ErIQ2XXS)
ARES_ER_GATE_UP_SIZES(ares_er_gate_up_iq1_m, ErIQ1M)
ARES_ER_GATE_UP_SIZES(ares_er_gate_up_iq1_s, ErIQ1S)

ARES_ER_DOWN_SIZES(ares_er_down_q2_0, ErQ20)

// sum[row][i] += x[row][i] in the units of the row's fixed-point sum, for `rows` rows of
// `n_embd` values whose activations were divided by `factors[row]`: what the CPU computed of
// a layer's experts, into the rows' sums. One thread per value.
extern "C" __global__ void ares_er_sum_add(unsigned long long* sum, const float* x, const float* factors,
                                           uint32_t n_embd, uint32_t values) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < values) {
        const uint32_t row = i / n_embd, col = i % n_embd;
        const int high = ares_er_sum_low(sum, n_embd, row, col, ares_er_fixed(ldexpf(x[i], ares_er_sum_shift(factors[row]))));
        ares_er_sum_high(sum, n_embd, row, col, high);
    }
}

// out[row][i] += sum[row][i], rounded once to f32, for `rows` rows of `n_embd` values as in
// ares_er_sum_add: the routed experts' sum of each row into the layer's output, once every
// round and the CPU have added to it. One thread per value.
extern "C" __global__ void ares_er_sum_fold(float* out, const unsigned long long* sum, const float* factors,
                                            uint32_t n_embd, uint32_t values) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < values) {
        const uint32_t row = i / n_embd;
        const int* const low = reinterpret_cast<const int*>(sum + static_cast<size_t>(row) * n_embd) + i % n_embd;
        const unsigned long long whole =
            (static_cast<unsigned long long>(static_cast<uint32_t>(low[n_embd])) << 32) + static_cast<unsigned long long>(static_cast<long long>(low[0]));
        out[i] += ldexpf(__ll2float_rn(static_cast<long long>(whole)), -ares_er_sum_shift(factors[row]));
    }
}
