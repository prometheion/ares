// The Turing paths (compute capability 7.5).
//
// Turing lacks some of what the kernels use of Ampere: `cp.async`, the tensor-core shapes
// m16n8k16 (f16, and int8) and m16n8k32 (int8), the TF32 products, `mbarrier` and the warp
// reductions `__reduce_*_sync`. Where a kernel uses one of them it has a Turing path behind
// `ARES_TURING`, which the sm_75 build takes; Ampere, Ada and Blackwell keep their own code,
// unchanged. A test build (`ARES_CUDA_TURING_PATHS=1`, see build.rs) compiles the newer classes
// with `ARES_TURING` as well, so that the Turing paths run against the reference on the cards a
// developer has: the same source, the same macros, other machine code.
//
// The helpers here stand in for one Ampere instruction each:
// - `cp.async` of 16, 8 or 4 bytes becomes a load into registers and a store to shared memory.
//   The copy is done when the helper returns, so the commits and waits of the async groups
//   have nothing left to do and the kernels' barriers order the stores as before.
// - The f16 product m16n8k16 is two m16n8k8 over the two halves of K, and the int8 products
//   m16n8k16 and m16n8k32 are two and four m8n8k16. The fragments of the larger shape are
//   those of the smaller ones side by side, so a kernel passes the same registers. The int8
//   sums are exact either way; f32 accumulation rounds once more between the halves, and f16
//   accumulation rounds to f16 between them (each kernel says why that is safe). Taken from
//   llama.cpp (https://github.com/ggml-org/llama.cpp, MIT), ggml/src/ggml-cuda/mma.cuh at
//   commit d92ea9bb126ab957849dd0c0f1f881a64de7dc86 (`mma` of the tiles, its Turing branches).
//
// A HIP build (`ARES_HIP`, hip/compat.cuh) takes these paths too: AMD's cards have none of the
// instructions above either, and 64 KB of shared memory a block, as Turing has. Its products
// are those of hip/matrix.cuh.
#pragma once

#include <cstdint>

#ifndef ARES_HIP
#define ARES_HIP 0
#define ARES_HIP_INLINE
#define ARES_WARP_UNIFORM(v) v
#define ARES_HIP_ORDER(v)
#define ARES_HIP_THREADS(n)
#endif

#if ARES_HIP
#define ARES_TURING 1
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 800 || defined(ARES_TURING_PATHS))
#define ARES_TURING 1
#else
#define ARES_TURING 0
#endif

#if ARES_TURING

// 16 bytes from global to shared memory through registers, of which `bytes` (0 to 16) are read
// and the rest are zero: `cp.async.cg ... 16, bytes`. The load caches in L2 only, as .cg does.
static __device__ __forceinline__ void ares_turing_copy16(void* dst, const void* src, uint32_t bytes) {
    if (bytes >= 16) {
        *reinterpret_cast<uint4*>(dst) = __ldcg(reinterpret_cast<const uint4*>(src));
    } else if (bytes == 0) {
        *reinterpret_cast<uint4*>(dst) = make_uint4(0, 0, 0, 0);
    } else {
        uint8_t* d = reinterpret_cast<uint8_t*>(dst);
        const uint8_t* s = reinterpret_cast<const uint8_t*>(src);
        for (uint32_t i = 0; i < 16; ++i) {
            d[i] = i < bytes ? s[i] : 0;
        }
    }
}

// 8 bytes, `bytes` (0 to 8) of them read: `cp.async.ca ... 8, bytes`.
static __device__ __forceinline__ void ares_turing_copy8(void* dst, const void* src, uint32_t bytes) {
    if (bytes >= 8) {
        *reinterpret_cast<uint2*>(dst) = *reinterpret_cast<const uint2*>(src);
    } else if (bytes == 0) {
        *reinterpret_cast<uint2*>(dst) = make_uint2(0, 0);
    } else {
        uint8_t* d = reinterpret_cast<uint8_t*>(dst);
        const uint8_t* s = reinterpret_cast<const uint8_t*>(src);
        for (uint32_t i = 0; i < 8; ++i) {
            d[i] = i < bytes ? s[i] : 0;
        }
    }
}

// d += a * b, m16n8k16, f16 inputs, f32 accumulators: two m16n8k8. Fragment registers as
// m16n8k16's: a0 a1 are K 0..7 (rows g and g + 8), a2 a3 K 8..15; b0 K 0..7, b1 K 8..15.
static __device__ __forceinline__ void ares_turing_mma_f16_f32(
    float& d0, float& d1, float& d2, float& d3, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
#if ARES_HIP
    ares_hip_mma_m16n8k16_f32_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
#else
    asm("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5}, {%6}, "
        "{%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(b0));
    asm("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5}, {%6}, "
        "{%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a2), "r"(a3), "r"(b1));
#endif
}

// d += a * b, m16n8k16, f16 inputs, f16 accumulators (two half2): two m16n8k8.
static __device__ __forceinline__ void ares_turing_mma_f16_f16(
    uint32_t& d0, uint32_t& d1, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
    uint32_t b1) {
#if ARES_HIP
    ares_hip_mma_m16n8k16_f16_f16(d0, d1, a0, a1, a2, a3, b0, b1);
#else
    asm("mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0, %1}, {%2, %3}, {%4}, {%0, %1};\n"
        : "+r"(d0), "+r"(d1)
        : "r"(a0), "r"(a1), "r"(b0));
    asm("mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0, %1}, {%2, %3}, {%4}, {%0, %1};\n"
        : "+r"(d0), "+r"(d1)
        : "r"(a2), "r"(a3), "r"(b1));
#endif
}

// d += a * b, m16n8k32 in integers: four m8n8k16. a0 a1 are K 0..15 (rows g and g + 8), a2
// a3 K 16..31; b0 K 0..15, b1 K 16..31. `UA` takes the bytes of a as unsigned.
template <bool UA>
static __device__ __forceinline__ void ares_turing_mma_i8_k32(
    int& d0, int& d1, int& d2, int& d3, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
#if ARES_HIP
    if (UA) {
        ares_hip_mma_m16n8k32_s32_u8_s8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
    } else {
        ares_hip_mma_m16n8k32_s32_s8_s8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
    }
#else
    if (UA) {
        asm("mma.sync.aligned.m8n8k16.row.col.s32.u8.s8.s32 {%0, %1}, {%2}, {%3}, {%0, %1};\n"
            : "+r"(d0), "+r"(d1) : "r"(a0), "r"(b0));
        asm("mma.sync.aligned.m8n8k16.row.col.s32.u8.s8.s32 {%0, %1}, {%2}, {%3}, {%0, %1};\n"
            : "+r"(d2), "+r"(d3) : "r"(a1), "r"(b0));
        asm("mma.sync.aligned.m8n8k16.row.col.s32.u8.s8.s32 {%0, %1}, {%2}, {%3}, {%0, %1};\n"
            : "+r"(d0), "+r"(d1) : "r"(a2), "r"(b1));
        asm("mma.sync.aligned.m8n8k16.row.col.s32.u8.s8.s32 {%0, %1}, {%2}, {%3}, {%0, %1};\n"
            : "+r"(d2), "+r"(d3) : "r"(a3), "r"(b1));
    } else {
        asm("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%0, %1};\n"
            : "+r"(d0), "+r"(d1) : "r"(a0), "r"(b0));
        asm("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%0, %1};\n"
            : "+r"(d2), "+r"(d3) : "r"(a1), "r"(b0));
        asm("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%0, %1};\n"
            : "+r"(d0), "+r"(d1) : "r"(a2), "r"(b1));
        asm("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%0, %1};\n"
            : "+r"(d2), "+r"(d3) : "r"(a3), "r"(b1));
    }
#endif
}

// d += a * b, m16n8k16 in signed integers: two m8n8k16. a0 is row g, a1 row g + 8.
static __device__ __forceinline__ void ares_turing_mma_s8_k16(
    int& d0, int& d1, int& d2, int& d3, uint32_t a0, uint32_t a1, uint32_t b0) {
#if ARES_HIP
    ares_hip_mma_m16n8k16_s32_s8_s8(d0, d1, d2, d3, a0, a1, b0);
#else
    asm("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%0, %1};\n"
        : "+r"(d0), "+r"(d1) : "r"(a0), "r"(b0));
    asm("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%0, %1};\n"
        : "+r"(d2), "+r"(d3) : "r"(a1), "r"(b0));
#endif
}

// The sum of `v` over the 32 lanes, returned to every lane: `__reduce_add_sync` of all lanes.
static __device__ __forceinline__ int ares_turing_warp_add(int v) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, offset);
    }
    return v;
}

#endif  // ARES_TURING
