// CUDA's names for a HIP build of the kernels.
//
// The kernels are one source for both vendors. In a HIP build `<cuda_fp16.h>` is the file
// beside this one, so every kernel gets, before anything else, HIP's headers and here what they
// lack or do otherwise:
//
// - `ARES_HIP` is 1 (0 with nvcc, turing.cuh) and `ARES_GFX` the generation: 10 is RDNA 2
//   (gfx103x), 11 RDNA 3 and 3.5 (gfx110x, gfx115x), 12 RDNA 4 (gfx120x).
// - Names HIP has not: the rounding float operators, __dp4a, __vsub4, __ldcg, __trap ...
// - Names HIP has in a dearer form: the warp functions with a mask (HIP loops over the masks of
//   a wave; every kernel here passes the full mask), __byte_perm (HIP picks bytes one by one).
// - `ares_hip_*`: what the kernels write in PTX for NVIDIA. The products are in matrix.cuh.
//
// Every wave has 32 lanes (HIP's default on RDNA), as a warp has.
#pragma once

#include <cstddef>
#include <cstdint>

#include <hip/hip_runtime.h>

#include <hip/hip_fp16.h>

#define ARES_HIP 1

#if defined(__gfx12_generic__) || defined(__gfx1200__) || defined(__gfx1201__)
#define ARES_GFX 12
#elif defined(__gfx11_generic__) || defined(__gfx1100__) || defined(__gfx1101__) ||   \
    defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) ||           \
    defined(__gfx1151__) || defined(__gfx1152__) || defined(__gfx1153__)
#define ARES_GFX 11
#elif defined(__gfx10_3_generic__) || defined(__gfx1030__) || defined(__gfx1031__) || \
    defined(__gfx1032__) || defined(__gfx1033__) || defined(__gfx1034__) ||           \
    defined(__gfx1035__) || defined(__gfx1036__)
#define ARES_GFX 10
#else
#error "the kernels are not written for this AMD target: RDNA 2, 3 and 4 only"
#endif

// 1 in a build that computes every product without matrix cores (`ARES_HIP_PLAIN=1`, build.rs), to
// hold them against each other on a card that has them. RDNA 2 has none and takes that form always.
#ifndef ARES_HIP_PLAIN
#define ARES_HIP_PLAIN 0
#endif

// ---------------------------------------------------------------- attributes

// AMD's compiler sets registers by the kernel; there is no limit to ask for.
#undef __maxnreg__
#define __maxnreg__(n)

// The most threads a block of the kernel has, for a kernel that names none to nvcc: clang takes
// 1024 then and leaves each wave the registers with which 32 of them fit (128 on RDNA 2).
#define ARES_HIP_THREADS(n) __launch_bounds__(n)

// clang leaves a large function or lambda as a call, whose arrays and saved registers go through
// memory; nvcc inlines them. Stands after `static __device__`, or after a lambda's parameters.
#define ARES_HIP_INLINE __attribute__((always_inline))

// ---------------------------------------------------------------- rounded operators
//
// clang fuses a product and a sum where both are written with plain operators, as nvcc does.
// These are never fused: `contract(off)` marks the operation itself, also once it is inlined.
// clang's own __fmul_rn and the like are the plain operators, and do get fused.

#define ARES_HIP_ROUNDED(name, type, op)                                             \
    static __device__ __forceinline__ type ares_hip_##name(type a, type b) {         \
        _Pragma("clang fp contract(off)") return a op b;                             \
    }
ARES_HIP_ROUNDED(fadd, float, +)
ARES_HIP_ROUNDED(fsub, float, -)
ARES_HIP_ROUNDED(fmul, float, *)
ARES_HIP_ROUNDED(fdiv, float, /)
ARES_HIP_ROUNDED(dadd, double, +)
ARES_HIP_ROUNDED(dsub, double, -)
ARES_HIP_ROUNDED(dmul, double, *)
ARES_HIP_ROUNDED(ddiv, double, /)
#undef ARES_HIP_ROUNDED
#define __fadd_rn ares_hip_fadd
#define __fsub_rn ares_hip_fsub
#define __fmul_rn ares_hip_fmul
#define __fdiv_rn ares_hip_fdiv
#define __dadd_rn ares_hip_dadd
#define __dsub_rn ares_hip_dsub
#define __dmul_rn ares_hip_dmul
#define __ddiv_rn ares_hip_ddiv

// ---------------------------------------------------------------- integers

// c + the dot product of four signed bytes each.
static __device__ __forceinline__ int ares_hip_dp4a(uint32_t a, uint32_t b, int c) {
#if ARES_GFX == 10
    return __builtin_amdgcn_sdot4(static_cast<int>(a), static_cast<int>(b), c, false);
#else
    return __builtin_amdgcn_sudot4(true, a, true, b, c, false);
#endif
}
static __device__ __forceinline__ int __dp4a(int a, int b, int c) {
    return ares_hip_dp4a(static_cast<uint32_t>(a), static_cast<uint32_t>(b), c);
}

// The same with the bytes of `a` unsigned (dp4a.u32.s32). RDNA 2 has no mixed form: a - 128 is
// signed, and 128 times the sum of b's bytes comes back.
static __device__ __forceinline__ int ares_hip_dp4a_us(uint32_t a, int b, int c) {
#if ARES_GFX == 10
    const int sum = __builtin_amdgcn_sdot4(0x01010101, b, 0, false);
    return __builtin_amdgcn_sdot4(static_cast<int>(a ^ 0x80808080u), b, c, false) + (sum << 7);
#else
    return __builtin_amdgcn_sudot4(false, a, true, static_cast<uint32_t>(b), c, false);
#endif
}

// Bytes of y:x by the low three bits of each of the four low nibbles of s; the rest of s is
// ignored (callers pass a word of eight selectors shifted down).
static __device__ __forceinline__ uint32_t ares_hip_byte_perm(uint32_t x, uint32_t y, uint32_t s) {
    const uint32_t pairs = (s & 0xFFu) | ((s & 0xFF00u) << 8);
    const uint32_t bytes = (pairs | (pairs << 4)) & 0x07070707u;
    return __builtin_amdgcn_perm(y, x, bytes);
}
#undef __byte_perm
#define __byte_perm ares_hip_byte_perm

// a - b in each byte, modulo 256.
static __device__ __forceinline__ uint32_t __vsub4(uint32_t a, uint32_t b) {
    return ((a | 0x80808080u) - (b & 0x7F7F7F7Fu)) ^ ((a ^ ~b) & 0x80808080u);
}

// 0xFF in each byte that differs, else 0.
static __device__ __forceinline__ uint32_t __vcmpne4(uint32_t a, uint32_t b) {
    const uint32_t d = a ^ b;
    const uint32_t differs = ((((d & 0x7F7F7F7Fu) + 0x7F7F7F7Fu) | d) >> 7) & 0x01010101u;
    return (differs << 8) - differs;
}

// c + a.lo * b.byte0 + a.hi * b.byte1 (dp2a.lo.s32.u32), or bytes 2 and 3 (dp2a.hi): signed
// 16-bit values times unsigned bytes.
static __device__ __forceinline__ int ares_hip_dp2a_lo(int a, uint32_t b, int c) {
    return c + static_cast<short>(a) * static_cast<int>(b & 0xFF) + (a >> 16) * static_cast<int>((b >> 8) & 0xFF);
}
static __device__ __forceinline__ int ares_hip_dp2a_hi(int a, uint32_t b, int c) {
    return ares_hip_dp2a_lo(a, b >> 16, c);
}

// ---------------------------------------------------------------- packed f16

// Two f16 at once, as bits: a * b + c rounded once, a * b, a - b.
using ares_hip_h2 = _Float16 __attribute__((ext_vector_type(2)));
static __device__ __forceinline__ uint32_t ares_hip_h2_fma(uint32_t a, uint32_t b, uint32_t c) {
    return __builtin_bit_cast(uint32_t, __builtin_elementwise_fma(__builtin_bit_cast(ares_hip_h2, a),
                                                                  __builtin_bit_cast(ares_hip_h2, b),
                                                                  __builtin_bit_cast(ares_hip_h2, c)));
}
static __device__ __forceinline__ uint32_t ares_hip_h2_mul(uint32_t a, uint32_t b) {
#pragma clang fp contract(off)
    return __builtin_bit_cast(uint32_t, __builtin_bit_cast(ares_hip_h2, a) * __builtin_bit_cast(ares_hip_h2, b));
}
static __device__ __forceinline__ uint32_t ares_hip_h2_sub(uint32_t a, uint32_t b) {
#pragma clang fp contract(off)
    return __builtin_bit_cast(uint32_t, __builtin_bit_cast(ares_hip_h2, a) - __builtin_bit_cast(ares_hip_h2, b));
}

// `v` is computed, and every load before this is done with, where this stands; nvcc sees nothing.
// clang unrolls a loop of products, loads all of its operands first and adds them up later, and so
// runs out of registers.
#define ARES_HIP_ORDER(v) asm volatile("" : "+v"(v) : : "memory");

// Keeps a value in its register: the compiler may not compute it again.
#define ares_hip_keep(v) asm volatile("" : "+v"(v))

// ---------------------------------------------------------------- memory

// Loads that pass the first cache: another device's or the host's writes are seen through
// fences (__threadfence_system) and volatile, not through a cache hint.
template <class T>
static __device__ __forceinline__ T ares_hip_ldcg(const T* p) {
    return *p;
}
#undef __ldcg
#define __ldcg ares_hip_ldcg

// A load the compiler may neither drop nor move, from memory another device or the host writes.
static __device__ __forceinline__ uint4 __ldcv(const uint4* p) {
    const volatile uint32_t* w = reinterpret_cast<const volatile uint32_t*>(p);
    uint4 v;
    v.x = w[0];
    v.y = w[1];
    v.z = w[2];
    v.w = w[3];
    return v;
}

// What another device or a copy wrote while this kernel runs is read from memory from here on,
// not from a cache: an acquire of the whole system (LLVM's AMDGPUUsage, "Memory Model GFX12";
// `global_inv scope:SCOPE_SYS`, on RDNA 2 and 3 `buffer_gl1_inv` and `buffer_gl0_inv`).
static __device__ __forceinline__ void ares_hip_arrived() { __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, ""); }

// __syncthreads() for a step whose waves share nothing but shared memory (LDS). The whole barrier
// waits for every global load a wave has on its way and empties the first cache, so a loop that
// loads ahead would wait for its loads at each step and read each line of the weights again.
// Fences of LDS alone ("local", LLVM's AMDGPUUsage, "Memory Model"): global loads stay on their
// way across it. Global writes of one wave are NOT seen by another behind it.
static __device__ __forceinline__ void ares_hip_sync_shared() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

// A rest between two polls of a word: 64 to 128 clocks, in which the wave issues nothing.
static __device__ __forceinline__ void ares_hip_poll_pause() { __builtin_amdgcn_s_sleep(2); }

// Shared memory (LDS) has its own addresses of 32 bits. A pointer that went through an integer
// or through lanes is one of any memory to the compiler (a flat load, which waits for both
// memories); these two keep it one of LDS.
#define ARES_HIP_LDS __attribute__((address_space(3)))
static __device__ __forceinline__ uint32_t ares_hip_lds(const void* p) {
    return reinterpret_cast<uint32_t>((const ARES_HIP_LDS void*)p);
}
#undef __cvta_generic_to_shared
#define __cvta_generic_to_shared ares_hip_lds

// A pointer into global memory, said to the compiler: one that came out of memory (an address
// in a table, one a lane left in LDS) could point anywhere to it, and every access through it
// becomes a flat one, which waits for LDS and global memory both.
template <class T>
static __device__ __forceinline__ T* ares_hip_global(T* p) {
    // Through an integer: a cast there and back is dropped before it is made use of.
    return (T*)reinterpret_cast<__attribute__((address_space(1))) T*>(reinterpret_cast<uintptr_t>(p));
}

#undef __trap
#define __trap() __builtin_trap()

// ---------------------------------------------------------------- lanes
//
// CUDA's masks are 32 bits, HIP's 64, and HIP runs a loop over the masks it finds in the wave.
// Every kernel of this engine passes the full mask, with all 32 lanes there, so the forms
// without a mask do.

template <class T>
static __device__ __forceinline__ T ares_hip_shfl(uint32_t, T v, int lane) {
    return __shfl(v, lane, 32);
}
template <class T>
static __device__ __forceinline__ T ares_hip_shfl_xor(uint32_t, T v, int offset) {
    return __shfl(v, static_cast<int>(__lane_id()) ^ offset, 32);
}
template <class T>
static __device__ __forceinline__ T ares_hip_shfl_up(uint32_t, T v, int offset) {
    const int from = static_cast<int>(__lane_id()) - offset;
    const T moved = __shfl(v, from & 31, 32);
    return from < 0 ? v : moved;
}
template <class T>
static __device__ __forceinline__ T ares_hip_shfl_down(uint32_t, T v, int offset) {
    const int from = static_cast<int>(__lane_id()) + offset;
    const T moved = __shfl(v, from & 31, 32);
    return from > 31 ? v : moved;
}
static __device__ __forceinline__ uint32_t ares_hip_ballot(uint32_t, bool predicate) {
    return static_cast<uint32_t>(__ballot(predicate));
}
static __device__ __forceinline__ int ares_hip_all(uint32_t, bool predicate) { return __all(predicate); }
#undef __shfl_sync
#undef __shfl_xor_sync
#undef __shfl_up_sync
#undef __shfl_down_sync
#undef __ballot_sync
#undef __all_sync
#define __shfl_sync ares_hip_shfl
#define __shfl_xor_sync ares_hip_shfl_xor
#define __shfl_up_sync ares_hip_shfl_up
#define __shfl_down_sync ares_hip_shfl_down
#define __ballot_sync ares_hip_ballot
#define __all_sync ares_hip_all

// A value that is the same in every lane of the wave, told to the compiler, which knows it of the
// block's index and of arguments but not of `threadIdx.x >> 5`: it goes to a scalar register, and
// a branch or a loop on it needs no masks and no second copy of what the loop changes.
static __device__ __forceinline__ int ares_hip_uniform(int v) { return __builtin_amdgcn_readfirstlane(v); }
static __device__ __forceinline__ uint32_t ares_hip_uniform(uint32_t v) {
    return static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(v)));
}
#define ARES_WARP_UNIFORM(v) ares_hip_uniform(v)

// The lanes whose value is this lane's: one turn per value the wave holds.
static __device__ __forceinline__ uint32_t ares_hip_match_any(uint32_t, uint32_t v) {
    uint32_t mine = 0;
    bool done = false;
    while (__ballot(!done) != 0) {
        if (!done) {
            const uint32_t first = __builtin_amdgcn_readfirstlane(v);
            const uint32_t same = static_cast<uint32_t>(__ballot(v == first));
            if (v == first) {
                mine = same;
                done = true;
            }
        }
    }
    return mine;
}
#undef __match_any_sync
#define __match_any_sync ares_hip_match_any

#include "matrix.cuh"
