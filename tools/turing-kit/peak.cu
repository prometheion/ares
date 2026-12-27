// What this card can do at most, for the shares in the table of tools/turing-kit/run.py: the products
// Turing's tensor cores have, f32 on the ordinary cores, and a plain read of the card's memory.
//
//     nvcc -O3 -std=c++17 -arch=sm_75 -o peak peak.cu && ./peak
//
// One line of JSON: tera operations a second (a product and its sum are two) and GB/s. The loops
// have no memory access but their last store, so no weight kernel can be faster than them. The
// shapes are Turing's (m8n8k16 in int8, m16n8k8 in f16), which the Turing paths use on every card.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

#include <cuda_runtime.h>

enum Product { INT8, F16_F32, F16_F16, F32 };

constexpr int CHAINS = 8;       // sums side by side, so that no product waits for the one before
constexpr int THREADS = 256;    // eight warps a block
constexpr int BLOCKS_PER_SM = 4;

template <Product P>
__global__ void products(uint32_t* out, uint32_t a, uint32_t b, int rounds) {
    uint32_t d[CHAINS][4];
    float f[CHAINS][4];
    for (int c = 0; c < CHAINS; ++c) {
        for (int i = 0; i < 4; ++i) {
            d[c][i] = 0;
            f[c][i] = 0.0f;
        }
    }
    for (int r = 0; r < rounds; ++r) {
#pragma unroll
        for (int c = 0; c < CHAINS; ++c) {
            if (P == INT8) {
                asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%0, %1};"
                             : "+r"(d[c][0]), "+r"(d[c][1]) : "r"(a), "r"(b));
            } else if (P == F16_F32) {
                asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %4}, {%5}, {%0, %1, %2, %3};"
                             : "+f"(f[c][0]), "+f"(f[c][1]), "+f"(f[c][2]), "+f"(f[c][3]) : "r"(a), "r"(b));
            } else if (P == F16_F16) {
                asm volatile("mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0, %1}, {%2, %2}, {%3}, {%0, %1};"
                             : "+r"(d[c][0]), "+r"(d[c][1]) : "r"(a), "r"(b));
            } else {
                asm volatile("fma.rn.f32 %0, %1, %2, %0;"
                             : "+f"(f[c][0]) : "f"(__uint_as_float(a)), "f"(__uint_as_float(b)));
            }
        }
    }
    uint32_t sum = 0;
    for (int c = 0; c < CHAINS; ++c) {
        for (int i = 0; i < 4; ++i) sum ^= d[c][i] ^ __float_as_uint(f[c][i]);
    }
    out[blockIdx.x * blockDim.x + threadIdx.x] = sum;
}

// Every thread walks its own places of the buffer, 16 bytes a time.
__global__ void read_all(const uint4* in, size_t n, uint32_t* out) {
    const size_t stride = size_t(gridDim.x) * blockDim.x;
    const size_t me = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    uint32_t sum = 0;
    for (size_t i = me; i < n; i += stride) {
        const uint4 v = in[i];
        sum ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    out[me] = sum;
}

static void check(cudaError_t status, const char* what) {
    if (status != cudaSuccess) {
        fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(status));
        exit(1);
    }
}

// The fastest of eight launches, milliseconds, after two to warm up.
template <typename Launch>
static float best_ms(Launch launch) {
    cudaEvent_t begin, end;
    check(cudaEventCreate(&begin), "event");
    check(cudaEventCreate(&end), "event");
    float best = 1e30f;
    for (int i = 0; i < 10; ++i) {
        cudaEventRecord(begin);
        launch();
        cudaEventRecord(end);
        check(cudaEventSynchronize(end), "kernel");
        float ms = 0;
        cudaEventElapsedTime(&ms, begin, end);
        if (i >= 2) best = std::min(best, ms);
    }
    cudaEventDestroy(begin);
    cudaEventDestroy(end);
    return best;
}

int main() {
    cudaDeviceProp card;
    check(cudaGetDeviceProperties(&card, 0), "no CUDA device");
    const int blocks = card.multiProcessorCount * BLOCKS_PER_SM;
    uint32_t* out;
    check(cudaMalloc(&out, sizeof(uint32_t) * blocks * THREADS), "memory");

    // Operations of one launch: a warp's product of m x n x k is 2 * m * n * k of them.
    const int rounds = 200000;
    const double warps = double(blocks) * THREADS / 32 * rounds * CHAINS;
    auto rate = [&](double per_warp, float ms) { return warps * per_warp / (ms * 1e-3) / 1e12; };
    const dim3 grid(blocks), block(THREADS);
    const uint32_t bytes = 0x01010101u, halves = 0x14001400u;
    // Warms the card up, so that its clocks are up for the first number too.
    best_ms([&] { products<F32><<<grid, block>>>(out, 0, 0, rounds); });
    const double int8 = rate(2 * 8 * 8 * 16, best_ms([&] { products<INT8><<<grid, block>>>(out, bytes, bytes, rounds); }));
    const double f16_f32 = rate(2 * 16 * 8 * 8, best_ms([&] { products<F16_F32><<<grid, block>>>(out, halves, halves, rounds); }));
    const double f16_f16 = rate(2 * 16 * 8 * 8, best_ms([&] { products<F16_F16><<<grid, block>>>(out, halves, halves, rounds); }));
    const double f32 = rate(2 * 32, best_ms([&] { products<F32><<<grid, block>>>(out, 0, 0, rounds); }));

    size_t free_bytes = 0, total = 0;
    check(cudaMemGetInfo(&free_bytes, &total), "memory");
    const size_t size = std::min<size_t>(size_t(2) << 30, free_bytes / 2) & ~size_t(0xfffff);
    uint4* buffer;
    check(cudaMalloc(&buffer, size), "memory");
    check(cudaMemset(buffer, 1, size), "memory");
    const float ms = best_ms([&] { read_all<<<grid, block>>>(buffer, size / 16, out); });

    printf("{\"int8\": %.2f, \"f16_f32\": %.2f, \"f16_f16\": %.2f, \"f32\": %.2f, \"read_gbs\": %.1f, "
           "\"multiprocessors\": %d, \"class\": \"%d.%d\"}\n",
           int8, f16_f32, f16_f16, f32, double(size) / (ms * 1e-3) / 1e9, card.multiProcessorCount, card.major, card.minor);
    return 0;
}
