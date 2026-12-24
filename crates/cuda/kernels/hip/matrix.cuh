// NVIDIA's `ldmatrix`, `mma.sync` and `movmatrix` for AMD's waves of 32 lanes: the same
// fragments go in and come out, on the matrix cores (WMMA) of RDNA 3 and RDNA 4 and in dot
// products on RDNA 2.
//
// Taken from Caldera (https://github.com/yassinsolim/caldera, MIT), include/basalt/gpu/hip_mma.cuh
// at commit 9d1e9cf21c7b3c716f66caf1b6e82dc00feee79d.
//
// These are stand-ins: they carry NVIDIA's fragment order into WMMA's and back around every
// product, which costs more than the product. A kernel that is ported in earnest keeps its
// tiles and accumulators in WMMA's own order and reorders once.
#pragma once

#include <cstdint>

// ---- Wave32 ldmatrix.sync.aligned.m8n8.x{2,4}[.trans] -------------------------------------------

static __device__ __forceinline__ const void* ares_hip_shfl_ptr_w32(const void* p, int src_lane) {
    const uintptr_t u = reinterpret_cast<uintptr_t>(p);
    const uint32_t lo = __shfl(static_cast<uint32_t>(u), src_lane, 32);
    const uint32_t hi = __shfl(static_cast<uint32_t>(u >> 32), src_lane, 32);
    return reinterpret_cast<const void*>((static_cast<uintptr_t>(hi) << 32) | static_cast<uintptr_t>(lo));
}

static __device__ __forceinline__ void ares_hip_ldmatrix_x2(uint32_t& r0, uint32_t& r1, const void* p) {
    const int lane = static_cast<int>(__lane_id());
    const int g = lane >> 2;
    const int t = lane & 3;
    r0 = reinterpret_cast<const uint32_t*>(ares_hip_shfl_ptr_w32(p, g))[t];
    r1 = reinterpret_cast<const uint32_t*>(ares_hip_shfl_ptr_w32(p, 8 + g))[t];
}

static __device__ __forceinline__ void ares_hip_ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* p) {
    const int lane = static_cast<int>(__lane_id());
    const int g = lane >> 2;
    const int t = lane & 3;
    r0 = reinterpret_cast<const uint32_t*>(ares_hip_shfl_ptr_w32(p, g))[t];
    r1 = reinterpret_cast<const uint32_t*>(ares_hip_shfl_ptr_w32(p, 8 + g))[t];
    r2 = reinterpret_cast<const uint32_t*>(ares_hip_shfl_ptr_w32(p, 16 + g))[t];
    r3 = reinterpret_cast<const uint32_t*>(ares_hip_shfl_ptr_w32(p, 24 + g))[t];
}

static __device__ __forceinline__ void ares_hip_ldmatrix_x2_trans(uint32_t& r0, uint32_t& r1, const void* p) {
    const int lane = static_cast<int>(__lane_id());
    const int g = lane >> 2;
    const int t = lane & 3;
    const auto* p0e = reinterpret_cast<const uint16_t*>(ares_hip_shfl_ptr_w32(p, 2 * t));
    const auto* p0o = reinterpret_cast<const uint16_t*>(ares_hip_shfl_ptr_w32(p, 2 * t + 1));
    const auto* p1e = reinterpret_cast<const uint16_t*>(ares_hip_shfl_ptr_w32(p, 8 + 2 * t));
    const auto* p1o = reinterpret_cast<const uint16_t*>(ares_hip_shfl_ptr_w32(p, 8 + 2 * t + 1));
    r0 = uint32_t(p0e[g]) | (uint32_t(p0o[g]) << 16);
    r1 = uint32_t(p1e[g]) | (uint32_t(p1o[g]) << 16);
}

static __device__ __forceinline__ void ares_hip_ldmatrix_x4_trans(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3,
                                                  const void* p) {
    const int lane = static_cast<int>(__lane_id());
    const int g = lane >> 2;
    const int t = lane & 3;
    const auto* p0e = reinterpret_cast<const uint16_t*>(ares_hip_shfl_ptr_w32(p, 2 * t));
    const auto* p0o = reinterpret_cast<const uint16_t*>(ares_hip_shfl_ptr_w32(p, 2 * t + 1));
    const auto* p1e = reinterpret_cast<const uint16_t*>(ares_hip_shfl_ptr_w32(p, 8 + 2 * t));
    const auto* p1o = reinterpret_cast<const uint16_t*>(ares_hip_shfl_ptr_w32(p, 8 + 2 * t + 1));
    const auto* p2e = reinterpret_cast<const uint16_t*>(ares_hip_shfl_ptr_w32(p, 16 + 2 * t));
    const auto* p2o = reinterpret_cast<const uint16_t*>(ares_hip_shfl_ptr_w32(p, 16 + 2 * t + 1));
    const auto* p3e = reinterpret_cast<const uint16_t*>(ares_hip_shfl_ptr_w32(p, 24 + 2 * t));
    const auto* p3o = reinterpret_cast<const uint16_t*>(ares_hip_shfl_ptr_w32(p, 24 + 2 * t + 1));
    r0 = uint32_t(p0e[g]) | (uint32_t(p0o[g]) << 16);
    r1 = uint32_t(p1e[g]) | (uint32_t(p1o[g]) << 16);
    r2 = uint32_t(p2e[g]) | (uint32_t(p2o[g]) << 16);
    r3 = uint32_t(p3e[g]) | (uint32_t(p3o[g]) << 16);
}

// ---- Wave32 mma.sync.aligned.m16n8k16 / m16n8k8 / m16n8k32 equivalents --------------------------

#if ARES_GFX == 11
using ares_wmma_v4i32   = int __attribute__((ext_vector_type(4)));
using ares_wmma_v8i32   = int __attribute__((ext_vector_type(8)));
using ares_wmma_v8f32   = float __attribute__((ext_vector_type(8)));
using ares_wmma_v16f16  = _Float16 __attribute__((ext_vector_type(16)));

static __device__ __forceinline__ void ares_hip_wmma_unpack_f32_m16n8_gfx11(
    const ares_wmma_v8f32& acc, float& d0, float& d1, float& d2, float& d3) {
    const int lane = static_cast<int>(__lane_id());
    const int g = lane >> 2;
    const int t = lane & 3;
    const int half_off = (g & 1) << 4;
    const int l0 = half_off + 2 * t;
    const int l1 = l0 + 1;
    const int r_idx = g >> 1;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const float v_lo = acc[r];
        const float v_hi = acc[4 + r];
        const float x0 = __shfl(v_lo, l0, 32);
        const float x1 = __shfl(v_lo, l1, 32);
        const float x2 = __shfl(v_hi, l0, 32);
        const float x3 = __shfl(v_hi, l1, 32);
        if (r_idx == r) { s0 = x0; s1 = x1; s2 = x2; s3 = x3; }
    }
    d0 += s0; d1 += s1; d2 += s2; d3 += s3;
}

static __device__ __forceinline__ void ares_hip_wmma_unpack_f32_m16n16_gfx11(
    const ares_wmma_v8f32& acc,
    float& d0_0, float& d1_0, float& d2_0, float& d3_0,
    float& d0_1, float& d1_1, float& d2_1, float& d3_1) {
    const int lane = static_cast<int>(__lane_id());
    const int g = lane >> 2;
    const int t = lane & 3;
    const int half_off = (g & 1) << 4;
    const int l0 = half_off + 2 * t;
    const int l1 = l0 + 1;
    const int r_idx = g >> 1;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const float v_lo = acc[r];
        const float v_hi = acc[4 + r];
        const float x0 = __shfl(v_lo, l0, 32);
        const float x1 = __shfl(v_lo, l1, 32);
        const float x2 = __shfl(v_hi, l0, 32);
        const float x3 = __shfl(v_hi, l1, 32);
        const float y0 = __shfl(v_lo, l0 + 8, 32);
        const float y1 = __shfl(v_lo, l1 + 8, 32);
        const float y2 = __shfl(v_hi, l0 + 8, 32);
        const float y3 = __shfl(v_hi, l1 + 8, 32);
        if (r_idx == r) {
            s0 = x0; s1 = x1; s2 = x2; s3 = x3;
            t0 = y0; t1 = y1; t2 = y2; t3 = y3;
        }
    }
    d0_0 += s0; d1_0 += s1; d2_0 += s2; d3_0 += s3;
    d0_1 += t0; d1_1 += t1; d2_1 += t2; d3_1 += t3;
}

static __device__ __forceinline__ ares_wmma_v16f16 ares_hip_wmma_pack_a_m16k16_f16_gfx11(
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3) {
    const int lane = static_cast<int>(__lane_id());
    const int l_r = lane & 15;
    const int r_ptx = l_r & 7;
    const int hi_row = l_r >> 3;
    uint32_t au[8];
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        const int src = r_ptx * 4 + s;
        const uint32_t u0 = __shfl(a0, src, 32);
        const uint32_t u1 = __shfl(a1, src, 32);
        const uint32_t u2 = __shfl(a2, src, 32);
        const uint32_t u3 = __shfl(a3, src, 32);
        au[s]     = hi_row ? u1 : u0;
        au[4 + s] = hi_row ? u3 : u2;
    }
    ares_wmma_v16f16 va;
    __builtin_memcpy(&va, au, 32);
    return va;
}

static __device__ __forceinline__ void ares_hip_wmma_unpack_i32_m16n8_gfx11(
    const ares_wmma_v8i32& acc, int& d0, int& d1, int& d2, int& d3) {
    const int lane = static_cast<int>(__lane_id());
    const int g = lane >> 2;
    const int t = lane & 3;
    const int half_off = (g & 1) << 4;
    const int l0 = half_off + 2 * t;
    const int l1 = l0 + 1;
    const int r_idx = g >> 1;
    int s0 = 0, s1 = 0, s2 = 0, s3 = 0;
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int v_lo = acc[r];
        const int v_hi = acc[4 + r];
        const int x0 = __shfl(v_lo, l0, 32);
        const int x1 = __shfl(v_lo, l1, 32);
        const int x2 = __shfl(v_hi, l0, 32);
        const int x3 = __shfl(v_hi, l1, 32);
        if (r_idx == r) { s0 = x0; s1 = x1; s2 = x2; s3 = x3; }
    }
    d0 += s0; d1 += s1; d2 += s2; d3 += s3;
}
#endif

#if ARES_GFX == 12

using ares_wmma_v2i32  = int __attribute__((ext_vector_type(2)));
using ares_wmma_v8i32  = int __attribute__((ext_vector_type(8)));
using ares_wmma_v8f32  = float __attribute__((ext_vector_type(8)));
using ares_wmma_v8f16  = _Float16 __attribute__((ext_vector_type(8)));

static __device__ __forceinline__ void ares_hip_wmma_unpack_f32_m16n8(
    const ares_wmma_v8f32& acc, float& d0, float& d1, float& d2, float& d3) {
    const int lane = static_cast<int>(__lane_id());
    const int g = lane >> 2;
    const int t = lane & 3;
    const int c0 = 2 * t;
    const int c1 = c0 + 1;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const float v = acc[r];
        const float x0 = __shfl(v, c0, 32);
        const float x1 = __shfl(v, c1, 32);
        const float x2 = __shfl(v, 16 + c0, 32);
        const float x3 = __shfl(v, 16 + c1, 32);
        if (g == r) { s0 = x0; s1 = x1; s2 = x2; s3 = x3; }
    }
    d0 += s0; d1 += s1; d2 += s2; d3 += s3;
}

static __device__ __forceinline__ void ares_hip_wmma_unpack_f32_m16n16(
    const ares_wmma_v8f32& acc,
    float& d0_0, float& d1_0, float& d2_0, float& d3_0,
    float& d0_1, float& d1_1, float& d2_1, float& d3_1) {
    const int lane = static_cast<int>(__lane_id());
    const int g = lane >> 2;
    const int t = lane & 3;
    const int c0 = 2 * t;
    const int c1 = c0 + 1;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const float v = acc[r];
        const float x0 = __shfl(v, c0, 32);
        const float x1 = __shfl(v, c1, 32);
        const float x2 = __shfl(v, 16 + c0, 32);
        const float x3 = __shfl(v, 16 + c1, 32);
        const float y0 = __shfl(v, 8 + c0, 32);
        const float y1 = __shfl(v, 8 + c1, 32);
        const float y2 = __shfl(v, 24 + c0, 32);
        const float y3 = __shfl(v, 24 + c1, 32);
        if (g == r) {
            s0 = x0; s1 = x1; s2 = x2; s3 = x3;
            t0 = y0; t1 = y1; t2 = y2; t3 = y3;
        }
    }
    d0_0 += s0; d1_0 += s1; d2_0 += s2; d3_0 += s3;
    d0_1 += t0; d1_1 += t1; d2_1 += t2; d3_1 += t3;
}

static __device__ __forceinline__ ares_wmma_v8f16 ares_hip_wmma_pack_a_m16k16_f16(
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3) {
    const int lane = static_cast<int>(__lane_id());
    const int l_r = lane & 15;
    const int l_h = lane >> 4;
    const int r_ptx = l_r & 7;
    const int hi_row = l_r >> 3;
    uint32_t au[4];
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        const int src = r_ptx * 4 + s;
        const uint32_t u0 = __shfl(a0, src, 32);
        const uint32_t u1 = __shfl(a1, src, 32);
        const uint32_t u2 = __shfl(a2, src, 32);
        const uint32_t u3 = __shfl(a3, src, 32);
        au[s] = l_h ? (hi_row ? u3 : u2) : (hi_row ? u1 : u0);
    }
    ares_wmma_v8f16 va;
    __builtin_memcpy(&va, au, 16);
    return va;
}

static __device__ __forceinline__ void ares_hip_wmma_unpack_i32_m16n8(
    const ares_wmma_v8i32& acc, int& d0, int& d1, int& d2, int& d3) {
    const int lane = static_cast<int>(__lane_id());
    const int g = lane >> 2;
    const int t = lane & 3;
    const int c0 = 2 * t;
    const int c1 = c0 + 1;
    int s0 = 0, s1 = 0, s2 = 0, s3 = 0;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int v = acc[r];
        const int x0 = __shfl(v, c0, 32);
        const int x1 = __shfl(v, c1, 32);
        const int x2 = __shfl(v, 16 + c0, 32);
        const int x3 = __shfl(v, 16 + c1, 32);
        if (g == r) { s0 = x0; s1 = x1; s2 = x2; s3 = x3; }
    }
    d0 += s0; d1 += s1; d2 += s2; d3 += s3;
}
#endif

static __device__ __forceinline__ void ares_hip_mma_m16n8k16_f32_f16(float& d0, float& d1, float& d2, float& d3,
                                                     uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                     uint32_t b0, uint32_t b1) {
#if ARES_GFX == 12
    const int lane = static_cast<int>(__lane_id());
    const int l_r = lane & 15;
    const int l_h = lane >> 4;
    const int r_ptx = l_r & 7;
    const int hi_row = l_r >> 3;
    uint32_t au[4], bu[4];
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        const int src = r_ptx * 4 + s;
        const uint32_t u0 = __shfl(a0, src, 32);
        const uint32_t u1 = __shfl(a1, src, 32);
        const uint32_t u2 = __shfl(a2, src, 32);
        const uint32_t u3 = __shfl(a3, src, 32);
        au[s] = l_h ? (hi_row ? u3 : u2) : (hi_row ? u1 : u0);
        const uint32_t v0 = __shfl(b0, src, 32);
        const uint32_t v1 = __shfl(b1, src, 32);
        bu[s] = l_h ? v1 : v0;
    }
    ares_wmma_v8f16 va, vb;
    __builtin_memcpy(&va, au, 16);
    __builtin_memcpy(&vb, bu, 16);
    ares_wmma_v8f32 acc = {0, 0, 0, 0, 0, 0, 0, 0};
    acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(va, vb, acc);
    ares_hip_wmma_unpack_f32_m16n8(acc, d0, d1, d2, d3);
#elif ARES_GFX == 11
    const int lane = static_cast<int>(__lane_id());
    const int l_r = lane & 15;
    const int r_ptx = l_r & 7;
    const int hi_row = l_r >> 3;
    uint32_t au[8], bu[8];
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        const int src = r_ptx * 4 + s;
        const uint32_t u0 = __shfl(a0, src, 32);
        const uint32_t u1 = __shfl(a1, src, 32);
        const uint32_t u2 = __shfl(a2, src, 32);
        const uint32_t u3 = __shfl(a3, src, 32);
        au[s]     = hi_row ? u1 : u0;
        au[4 + s] = hi_row ? u3 : u2;
        bu[s]     = __shfl(b0, src, 32);
        bu[4 + s] = __shfl(b1, src, 32);
    }
    ares_wmma_v16f16 va, vb;
    __builtin_memcpy(&va, au, 32);
    __builtin_memcpy(&vb, bu, 32);
    ares_wmma_v8f32 acc = {0, 0, 0, 0, 0, 0, 0, 0};
    acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(va, vb, acc);
    ares_hip_wmma_unpack_f32_m16n8_gfx11(acc, d0, d1, d2, d3);
#else
    const int lane = static_cast<int>(__lane_id());
    const int g = lane >> 2;
    const int t = lane & 3;
    const int n0 = (2 * t) * 4;
    const int n1 = (2 * t + 1) * 4;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        const uint32_t ua0 = __shfl(a0, g * 4 + s, 32);
        const uint32_t ua1 = __shfl(a1, g * 4 + s, 32);
        const uint32_t ub0 = __shfl(b0, n0 + s, 32);
        const uint32_t ub1 = __shfl(b0, n1 + s, 32);
        const float2 fa0 = __half22float2(*reinterpret_cast<const __half2*>(&ua0));
        const float2 fa1 = __half22float2(*reinterpret_cast<const __half2*>(&ua1));
        const float2 fb0 = __half22float2(*reinterpret_cast<const __half2*>(&ub0));
        const float2 fb1 = __half22float2(*reinterpret_cast<const __half2*>(&ub1));
        d0 = fmaf(fa0.x, fb0.x, fmaf(fa0.y, fb0.y, d0));
        d1 = fmaf(fa0.x, fb1.x, fmaf(fa0.y, fb1.y, d1));
        d2 = fmaf(fa1.x, fb0.x, fmaf(fa1.y, fb0.y, d2));
        d3 = fmaf(fa1.x, fb1.x, fmaf(fa1.y, fb1.y, d3));
    }
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        const uint32_t ua2 = __shfl(a2, g * 4 + s, 32);
        const uint32_t ua3 = __shfl(a3, g * 4 + s, 32);
        const uint32_t ub0 = __shfl(b1, n0 + s, 32);
        const uint32_t ub1 = __shfl(b1, n1 + s, 32);
        const float2 fa2 = __half22float2(*reinterpret_cast<const __half2*>(&ua2));
        const float2 fa3 = __half22float2(*reinterpret_cast<const __half2*>(&ua3));
        const float2 fb0 = __half22float2(*reinterpret_cast<const __half2*>(&ub0));
        const float2 fb1 = __half22float2(*reinterpret_cast<const __half2*>(&ub1));
        d0 = fmaf(fa2.x, fb0.x, fmaf(fa2.y, fb0.y, d0));
        d1 = fmaf(fa2.x, fb1.x, fmaf(fa2.y, fb1.y, d1));
        d2 = fmaf(fa3.x, fb0.x, fmaf(fa3.y, fb0.y, d2));
        d3 = fmaf(fa3.x, fb1.x, fmaf(fa3.y, fb1.y, d3));
    }
#endif
}

static __device__ __forceinline__ void ares_hip_mma_m16n16k16_f32_f16(
    float& d0_0, float& d1_0, float& d2_0, float& d3_0,
    float& d0_1, float& d1_1, float& d2_1, float& d3_1,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0_0, uint32_t b1_0, uint32_t b0_1, uint32_t b1_1) {
#if ARES_GFX == 12
    const int lane = static_cast<int>(__lane_id());
    const int l_r = lane & 15;
    const int l_h = lane >> 4;
    const int r_ptx = l_r & 7;
    const int hi_row = l_r >> 3;
    uint32_t au[4], bu[4];
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        const int src = r_ptx * 4 + s;
        const uint32_t u0 = __shfl(a0, src, 32);
        const uint32_t u1 = __shfl(a1, src, 32);
        const uint32_t u2 = __shfl(a2, src, 32);
        const uint32_t u3 = __shfl(a3, src, 32);
        au[s] = l_h ? (hi_row ? u3 : u2) : (hi_row ? u1 : u0);
        const uint32_t v0_0 = __shfl(b0_0, src, 32);
        const uint32_t v1_0 = __shfl(b1_0, src, 32);
        const uint32_t v0_1 = __shfl(b0_1, src, 32);
        const uint32_t v1_1 = __shfl(b1_1, src, 32);
        bu[s] = hi_row ? (l_h ? v1_1 : v0_1) : (l_h ? v1_0 : v0_0);
    }
    ares_wmma_v8f16 va, vb;
    __builtin_memcpy(&va, au, 16);
    __builtin_memcpy(&vb, bu, 16);
    ares_wmma_v8f32 acc = {0, 0, 0, 0, 0, 0, 0, 0};
    acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(va, vb, acc);
    ares_hip_wmma_unpack_f32_m16n16(acc, d0_0, d1_0, d2_0, d3_0, d0_1, d1_1, d2_1, d3_1);
#elif ARES_GFX == 11
    const int lane = static_cast<int>(__lane_id());
    const int l_r = lane & 15;
    const int r_ptx = l_r & 7;
    const int hi_row = l_r >> 3;
    uint32_t au[8], bu[8];
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        const int src = r_ptx * 4 + s;
        const uint32_t u0 = __shfl(a0, src, 32);
        const uint32_t u1 = __shfl(a1, src, 32);
        const uint32_t u2 = __shfl(a2, src, 32);
        const uint32_t u3 = __shfl(a3, src, 32);
        au[s]     = hi_row ? u1 : u0;
        au[4 + s] = hi_row ? u3 : u2;
        const uint32_t v0_0 = __shfl(b0_0, src, 32);
        const uint32_t v1_0 = __shfl(b1_0, src, 32);
        const uint32_t v0_1 = __shfl(b0_1, src, 32);
        const uint32_t v1_1 = __shfl(b1_1, src, 32);
        bu[s]     = hi_row ? v0_1 : v0_0;
        bu[4 + s] = hi_row ? v1_1 : v1_0;
    }
    ares_wmma_v16f16 va, vb;
    __builtin_memcpy(&va, au, 32);
    __builtin_memcpy(&vb, bu, 32);
    ares_wmma_v8f32 acc = {0, 0, 0, 0, 0, 0, 0, 0};
    acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(va, vb, acc);
    ares_hip_wmma_unpack_f32_m16n16_gfx11(acc, d0_0, d1_0, d2_0, d3_0, d0_1, d1_1, d2_1, d3_1);
#else
    ares_hip_mma_m16n8k16_f32_f16(d0_0, d1_0, d2_0, d3_0, a0, a1, a2, a3, b0_0, b1_0);
    ares_hip_mma_m16n8k16_f32_f16(d0_1, d1_1, d2_1, d3_1, a0, a1, a2, a3, b0_1, b1_1);
#endif
}

static __device__ __forceinline__ void ares_hip_mma_m16n8k16_f16_f16(uint32_t& d0, uint32_t& d1,
                                                     uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                     uint32_t b0, uint32_t b1) {
    const float2 c0 = __half22float2(*reinterpret_cast<const __half2*>(&d0));
    const float2 c1 = __half22float2(*reinterpret_cast<const __half2*>(&d1));
    float f0 = c0.x, f1 = c0.y, f2 = c1.x, f3 = c1.y;
    ares_hip_mma_m16n8k16_f32_f16(f0, f1, f2, f3, a0, a1, a2, a3, b0, b1);
    const __half2 h0 = __floats2half2_rn(f0, f1);
    const __half2 h1 = __floats2half2_rn(f2, f3);
    d0 = *reinterpret_cast<const uint32_t*>(&h0);
    d1 = *reinterpret_cast<const uint32_t*>(&h1);
}

static __device__ __forceinline__ void ares_hip_mma_m16n8k32_s32_s8_s8(int& d0, int& d1, int& d2, int& d3,
                                                       uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                       uint32_t b0, uint32_t b1) {
#if ARES_GFX == 12
    const int lane = static_cast<int>(__lane_id());
    const int l_r = lane & 15;
    const int l_h = lane >> 4;
    const int base = (l_r & 7) * 4 + l_h * 2;
    const int hi_row = l_r >> 3;
    const int a0_0 = static_cast<int>(__shfl(a0, base, 32));
    const int a0_1 = static_cast<int>(__shfl(a0, base + 1, 32));
    const int a1_0 = static_cast<int>(__shfl(a1, base, 32));
    const int a1_1 = static_cast<int>(__shfl(a1, base + 1, 32));
    const ares_wmma_v2i32 va0 = {hi_row ? a1_0 : a0_0, hi_row ? a1_1 : a0_1};
    const ares_wmma_v2i32 vb0 = {static_cast<int>(__shfl(b0, base, 32)), static_cast<int>(__shfl(b0, base + 1, 32))};
    ares_wmma_v8i32 acc = {0, 0, 0, 0, 0, 0, 0, 0};
    acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, va0, true, vb0, acc, false);

    const int a2_0 = static_cast<int>(__shfl(a2, base, 32));
    const int a2_1 = static_cast<int>(__shfl(a2, base + 1, 32));
    const int a3_0 = static_cast<int>(__shfl(a3, base, 32));
    const int a3_1 = static_cast<int>(__shfl(a3, base + 1, 32));
    const ares_wmma_v2i32 va1 = {hi_row ? a3_0 : a2_0, hi_row ? a3_1 : a2_1};
    const ares_wmma_v2i32 vb1 = {static_cast<int>(__shfl(b1, base, 32)), static_cast<int>(__shfl(b1, base + 1, 32))};
    acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, va1, true, vb1, acc, false);
    ares_hip_wmma_unpack_i32_m16n8(acc, d0, d1, d2, d3);
#elif ARES_GFX == 11
    const int lane = static_cast<int>(__lane_id());
    const int l_r = lane & 15;
    const int base = (l_r & 7) * 4;
    const int hi_row = l_r >> 3;
    ares_wmma_v4i32 va0, vb0, va1, vb1;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        const int u0 = static_cast<int>(__shfl(a0, base + s, 32));
        const int u1 = static_cast<int>(__shfl(a1, base + s, 32));
        va0[s] = hi_row ? u1 : u0;
        vb0[s] = static_cast<int>(__shfl(b0, base + s, 32));
        const int u2 = static_cast<int>(__shfl(a2, base + s, 32));
        const int u3 = static_cast<int>(__shfl(a3, base + s, 32));
        va1[s] = hi_row ? u3 : u2;
        vb1[s] = static_cast<int>(__shfl(b1, base + s, 32));
    }
    ares_wmma_v8i32 acc = {0, 0, 0, 0, 0, 0, 0, 0};
    acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, va0, true, vb0, acc, false);
    acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, va1, true, vb1, acc, false);
    ares_hip_wmma_unpack_i32_m16n8_gfx11(acc, d0, d1, d2, d3);
#else
    const int lane = static_cast<int>(__lane_id());
    const int g = lane >> 2;
    const int t = lane & 3;
    const int n0 = (2 * t) * 4;
    const int n1 = (2 * t + 1) * 4;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        const uint32_t ua0 = __shfl(a0, g * 4 + s, 32);
        const uint32_t ua1 = __shfl(a1, g * 4 + s, 32);
        const uint32_t ub0 = __shfl(b0, n0 + s, 32);
        const uint32_t ub1 = __shfl(b0, n1 + s, 32);
        d0 = ares_hip_dp4a(ua0, ub0, d0);
        d1 = ares_hip_dp4a(ua0, ub1, d1);
        d2 = ares_hip_dp4a(ua1, ub0, d2);
        d3 = ares_hip_dp4a(ua1, ub1, d3);
    }
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        const uint32_t ua2 = __shfl(a2, g * 4 + s, 32);
        const uint32_t ua3 = __shfl(a3, g * 4 + s, 32);
        const uint32_t ub0 = __shfl(b1, n0 + s, 32);
        const uint32_t ub1 = __shfl(b1, n1 + s, 32);
        d0 = ares_hip_dp4a(ua2, ub0, d0);
        d1 = ares_hip_dp4a(ua2, ub1, d1);
        d2 = ares_hip_dp4a(ua3, ub0, d2);
        d3 = ares_hip_dp4a(ua3, ub1, d3);
    }
#endif
}

static __device__ __forceinline__ void ares_hip_mma_m16n8k32_s32_u8_s8(int& d0, int& d1, int& d2, int& d3,
                                                       uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                       uint32_t b0, uint32_t b1) {
#if ARES_GFX == 12
    const int lane = static_cast<int>(__lane_id());
    const int l_r = lane & 15;
    const int l_h = lane >> 4;
    const int base = (l_r & 7) * 4 + l_h * 2;
    const int hi_row = l_r >> 3;
    const int a0_0 = static_cast<int>(__shfl(a0, base, 32));
    const int a0_1 = static_cast<int>(__shfl(a0, base + 1, 32));
    const int a1_0 = static_cast<int>(__shfl(a1, base, 32));
    const int a1_1 = static_cast<int>(__shfl(a1, base + 1, 32));
    const ares_wmma_v2i32 va0 = {hi_row ? a1_0 : a0_0, hi_row ? a1_1 : a0_1};
    const ares_wmma_v2i32 vb0 = {static_cast<int>(__shfl(b0, base, 32)), static_cast<int>(__shfl(b0, base + 1, 32))};
    ares_wmma_v8i32 acc = {0, 0, 0, 0, 0, 0, 0, 0};
    acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(false, va0, true, vb0, acc, false);

    const int a2_0 = static_cast<int>(__shfl(a2, base, 32));
    const int a2_1 = static_cast<int>(__shfl(a2, base + 1, 32));
    const int a3_0 = static_cast<int>(__shfl(a3, base, 32));
    const int a3_1 = static_cast<int>(__shfl(a3, base + 1, 32));
    const ares_wmma_v2i32 va1 = {hi_row ? a3_0 : a2_0, hi_row ? a3_1 : a2_1};
    const ares_wmma_v2i32 vb1 = {static_cast<int>(__shfl(b1, base, 32)), static_cast<int>(__shfl(b1, base + 1, 32))};
    acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(false, va1, true, vb1, acc, false);
    ares_hip_wmma_unpack_i32_m16n8(acc, d0, d1, d2, d3);
#elif ARES_GFX == 11
    const int lane = static_cast<int>(__lane_id());
    const int l_r = lane & 15;
    const int base = (l_r & 7) * 4;
    const int hi_row = l_r >> 3;
    ares_wmma_v4i32 va0, vb0, va1, vb1;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        const int u0 = static_cast<int>(__shfl(a0, base + s, 32));
        const int u1 = static_cast<int>(__shfl(a1, base + s, 32));
        va0[s] = hi_row ? u1 : u0;
        vb0[s] = static_cast<int>(__shfl(b0, base + s, 32));
        const int u2 = static_cast<int>(__shfl(a2, base + s, 32));
        const int u3 = static_cast<int>(__shfl(a3, base + s, 32));
        va1[s] = hi_row ? u3 : u2;
        vb1[s] = static_cast<int>(__shfl(b1, base + s, 32));
    }
    ares_wmma_v8i32 acc = {0, 0, 0, 0, 0, 0, 0, 0};
    acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(false, va0, true, vb0, acc, false);
    acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(false, va1, true, vb1, acc, false);
    ares_hip_wmma_unpack_i32_m16n8_gfx11(acc, d0, d1, d2, d3);
#else
    const int lane = static_cast<int>(__lane_id());
    const int g = lane >> 2;
    const int t = lane & 3;
    const int n0 = (2 * t) * 4;
    const int n1 = (2 * t + 1) * 4;
    int b0_sum = 0, b1_sum = 0;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        const int ua0 = static_cast<int>(__shfl(a0, g * 4 + s, 32) ^ 0x80808080u);
        const int ua1 = static_cast<int>(__shfl(a1, g * 4 + s, 32) ^ 0x80808080u);
        const int ub0 = static_cast<int>(__shfl(b0, n0 + s, 32));
        const int ub1 = static_cast<int>(__shfl(b0, n1 + s, 32));
        b0_sum = __builtin_amdgcn_sdot4(0x01010101, ub0, b0_sum, false);
        b1_sum = __builtin_amdgcn_sdot4(0x01010101, ub1, b1_sum, false);
        d0 = __builtin_amdgcn_sdot4(ua0, ub0, d0, false);
        d1 = __builtin_amdgcn_sdot4(ua0, ub1, d1, false);
        d2 = __builtin_amdgcn_sdot4(ua1, ub0, d2, false);
        d3 = __builtin_amdgcn_sdot4(ua1, ub1, d3, false);
    }
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        const int ua2 = static_cast<int>(__shfl(a2, g * 4 + s, 32) ^ 0x80808080u);
        const int ua3 = static_cast<int>(__shfl(a3, g * 4 + s, 32) ^ 0x80808080u);
        const int ub0 = static_cast<int>(__shfl(b1, n0 + s, 32));
        const int ub1 = static_cast<int>(__shfl(b1, n1 + s, 32));
        b0_sum = __builtin_amdgcn_sdot4(0x01010101, ub0, b0_sum, false);
        b1_sum = __builtin_amdgcn_sdot4(0x01010101, ub1, b1_sum, false);
        d0 = __builtin_amdgcn_sdot4(ua2, ub0, d0, false);
        d1 = __builtin_amdgcn_sdot4(ua2, ub1, d1, false);
        d2 = __builtin_amdgcn_sdot4(ua3, ub0, d2, false);
        d3 = __builtin_amdgcn_sdot4(ua3, ub1, d3, false);
    }
    b0_sum <<= 7;
    b1_sum <<= 7;
    d0 += b0_sum; d1 += b1_sum; d2 += b0_sum; d3 += b1_sum;
#endif
}

static __device__ __forceinline__ void ares_hip_mma_m16n8k16_s32_s8_s8(int& d0, int& d1, int& d2, int& d3,
                                                       uint32_t a0, uint32_t a1, uint32_t b0) {
#if ARES_GFX == 12
    const int lane = static_cast<int>(__lane_id());
    const int l_r = lane & 15;
    const int l_h = lane >> 4;
    const int base = (l_r & 7) * 4 + l_h * 2;
    const int hi_row = l_r >> 3;
    const int a0_0 = static_cast<int>(__shfl(a0, base, 32));
    const int a0_1 = static_cast<int>(__shfl(a0, base + 1, 32));
    const int a1_0 = static_cast<int>(__shfl(a1, base, 32));
    const int a1_1 = static_cast<int>(__shfl(a1, base + 1, 32));
    const ares_wmma_v2i32 va0 = {hi_row ? a1_0 : a0_0, hi_row ? a1_1 : a0_1};
    const ares_wmma_v2i32 vb0 = {static_cast<int>(__shfl(b0, base, 32)), static_cast<int>(__shfl(b0, base + 1, 32))};
    ares_wmma_v8i32 acc = {0, 0, 0, 0, 0, 0, 0, 0};
    acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, va0, true, vb0, acc, false);
    ares_hip_wmma_unpack_i32_m16n8(acc, d0, d1, d2, d3);
#elif ARES_GFX == 11
    const int lane = static_cast<int>(__lane_id());
    const int l_r = lane & 15;
    const int base = (l_r & 7) * 4;
    const int hi_row = l_r >> 3;
    ares_wmma_v4i32 va0, vb0;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        const int u0 = static_cast<int>(__shfl(a0, base + s, 32));
        const int u1 = static_cast<int>(__shfl(a1, base + s, 32));
        va0[s] = hi_row ? u1 : u0;
        vb0[s] = static_cast<int>(__shfl(b0, base + s, 32));
    }
    ares_wmma_v8i32 acc = {0, 0, 0, 0, 0, 0, 0, 0};
    acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, va0, true, vb0, acc, false);
    ares_hip_wmma_unpack_i32_m16n8_gfx11(acc, d0, d1, d2, d3);
#else
    const int lane = static_cast<int>(__lane_id());
    const int g = lane >> 2;
    const int t = lane & 3;
    const int n0 = (2 * t) * 4;
    const int n1 = (2 * t + 1) * 4;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        const uint32_t ua0 = __shfl(a0, g * 4 + s, 32);
        const uint32_t ua1 = __shfl(a1, g * 4 + s, 32);
        const uint32_t ub0 = __shfl(b0, n0 + s, 32);
        const uint32_t ub1 = __shfl(b0, n1 + s, 32);
        d0 = ares_hip_dp4a(ua0, ub0, d0);
        d1 = ares_hip_dp4a(ua0, ub1, d1);
        d2 = ares_hip_dp4a(ua1, ub0, d2);
        d3 = ares_hip_dp4a(ua1, ub1, d3);
    }
#endif
}

// ---------------------------------------------------------------------------
// Wave32 movmatrix.sync.aligned.m8n8.trans.b16
// ---------------------------------------------------------------------------
static __device__ __forceinline__ uint32_t ares_hip_movmatrix_m8n8_trans_b16(uint32_t pair) {
    const int lane = __lane_id();
    const int r = lane >> 2;
    const int c0 = (lane & 3) << 1;
    const int c1 = c0 | 1;
    const uint32_t v0 = __shfl(pair, (c0 << 2) | (r >> 1));
    const uint32_t v1 = __shfl(pair, (c1 << 2) | (r >> 1));
    const uint32_t lo = (r & 1) ? (v0 >> 16) : (v0 & 0xFFFFu);
    const uint32_t hi = (r & 1) ? (v1 >> 16) : (v1 & 0xFFFFu);
    return lo | (hi << 16);
}
