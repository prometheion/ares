// The Ampere instructions the attention kernels use: cp.async, ldmatrix and the
// f16 mma with f32 accumulation (m16n8k16); Turing's stand-ins are in turing.cuh.
#pragma once

#include "common.cuh"

static __device__ __forceinline__ uint32_t smem_addr(const void* p) {
    return (uint32_t)__cvta_generic_to_shared(p);
}

#if ARES_TURING
// Turing: the copies are done when they return (turing.cuh).
static __device__ __forceinline__ void cp_async16(void* dst, const void* src) {
    ares_turing_copy16(dst, src, 16);
}

static __device__ __forceinline__ void cp_async16_link(void* dst, const void* src) {
    ares_turing_copy16(dst, src, 16);
}

static __device__ __forceinline__ void cp_async8(void* dst, const void* src) {
    ares_turing_copy8(dst, src, 8);
}

static __device__ __forceinline__ void cp_async_commit() {}

template <int N>
static __device__ __forceinline__ void cp_async_wait() {}
#else
static __device__ __forceinline__ void cp_async16(void* dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(smem_addr(dst)), "l"(src)
                 : "memory");
}

// The same for a row in host memory, through L1 (`.ca`), which asks the link for the 16-byte pieces
// of a warp together. Past L1 (`.cg`) the RTX 5060 Ti asks for each piece alone: 1250 ns a cell of
// 544 bytes against 85 to 109 (`far_attention_bench`). From VRAM `.ca` is 3 to 5 % slower.
static __device__ __forceinline__ void cp_async16_link(void* dst, const void* src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" ::"r"(smem_addr(dst)), "l"(src)
                 : "memory");
}

static __device__ __forceinline__ void cp_async8(void* dst, const void* src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"(smem_addr(dst)), "l"(src)
                 : "memory");
}

static __device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::);
}

template <int N>
static __device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}
#endif

// Four 8x8 b16 matrices; lane l gives the address of row (l & 7) of matrix (l >> 3).
static __device__ __forceinline__ void ldmatrix_x4(uint32_t (&r)[4], const void* p) {
#if ARES_HIP
    ares_hip_ldmatrix_x4(r[0], r[1], r[2], r[3], smem_addr(p));
#else
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(smem_addr(p))
                 : "memory");
#endif
}

static __device__ __forceinline__ void ldmatrix_x2(uint32_t (&r)[4], const void* p) {
#if ARES_HIP
    ares_hip_ldmatrix_x2(r[0], r[1], smem_addr(p));
#else
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                 : "=r"(r[0]), "=r"(r[1])
                 : "r"(smem_addr(p))
                 : "memory");
#endif
}

static __device__ __forceinline__ void ldmatrix_x4_trans(uint32_t (&r)[4], const void* p) {
#if ARES_HIP
    ares_hip_ldmatrix_x4_trans(r[0], r[1], r[2], r[3], smem_addr(p));
#else
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(smem_addr(p))
                 : "memory");
#endif
}

// c += a * b, a: 16x16 (row), b: 16x8 (col), f16 inputs, f32 accumulators.
static __device__ __forceinline__ void mma_f16_f32(
    float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if ARES_TURING
    ares_turing_mma_f16_f32(c[0], c[1], c[2], c[3], a[0], a[1], a[2], a[3], b0, b1);
#else
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, "
        "{%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#endif
}

static __device__ __forceinline__ uint32_t pack_half2(float lo, float hi) {
    const __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&h);
}
