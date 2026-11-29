// The merge of a tensor split: what a device does with the partial results of
// a half block.
//
// Under a tensor split every device computes a slice of each half of a block
// (the mixer, the feed-forward part) and gets rows of `d` values that are a
// partial sum. The residual stream of every device then needs the sum of all
// devices' partials, and the next half its norm. These kernels do that in one
// launch per device: add the partials, add the sum to the residual stream,
// normalise it for the next half, and write the norm in the form the next
// products read: quantized where they take 8-bit activations, as f16 where
// they take those (matrices in their device layout), or both when a half has
// matrices of each kind. (TensorRT-LLM fuses the residual and the norm into
// its sum across GPUs the same way.)
//
// **On the wire a partial is f16.** A row crosses the link as `d` f16 values
// and one f32 factor: the row is multiplied by a power of two before it is
// rounded, so that its largest magnitude is below 32768, and the factor puts
// it back. The factor is 1 for every row that fits f16 as it is, which is the
// normal case; it exists so that no finite f32 partial can overflow. Every
// device adds the same rounded values in the same order (device order), its
// own included, so all devices hold the bitwise same residual stream. The
// residual stream itself stays f32.
//
// The wire form of `n_rows` rows: the rows' f16 values, then (at the next
// multiple of 4 bytes) one f32 factor per row.
//
// The other wire forms are tools of the tests and measurements (GitHub issue
// #108, docs/dev/experiments/merge-bits.md), with the factors in the same
// place behind the values and always 1:
// - *f32* (the wide form): the exact sum, twice the bytes. The reference the
//   others are measured against, and the form of the model's exact mode.
// - *bf16*: the bytes of f16 with 8 bits of the value instead of 11.
// - *e4m3* and *q8*: a byte a value and an f32 scale per block of 32 values
//   (1.125 bytes a value): the value over the scale as fp8 e4m3 (3 bits of
//   mantissa, the block's largest magnitude at 448) or as an integer of -127
//   to 127 (Q8_0's form). The scales lie behind the values, in block order.
//
// Two ways to cross:
// - `ares_partial_to_wire` + a copy by the copy engine + `ares_merge_wire`:
//   for many rows. The copy leaves the processors free, so the device can
//   compute other rows while a partial travels.
// - `ares_merge_push`: for a few rows, with peer access. The push of the
//   llama.cpp fork (see sum_peer.cuh): the kernel writes its rows straight
//   into the peer's memory, then a token, waits for the peer's token in its
//   own memory, and merges. No copy and no event.
//
// All three run one block per row with a thread per four values, which the
// row must be a multiple of 32 of (the groups of the quantized activations),
// and keep the row in registers: `d <= 16 * ARES_MERGE_RESIDENT * blockDim.x`.
#pragma once

#include "common.cuh"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include "quantize_act.cuh"
#include "layer_norm.cuh"
#include "layer_act_f16.cuh"

// float4 chunks a thread keeps in registers.
#define ARES_MERGE_RESIDENT 6

// The most devices whose partials one merge adds.
#define ARES_MERGE_MAX_DEVICES 8

// What a merge does after the sum (the `mode` argument).
#define ARES_MERGE_SUM 0u    // nothing
#define ARES_MERGE_NORM 1u   // the RMS norm of the new rows, as f32 rows
#define ARES_MERGE_QUANT 2u  // the RMS norm, quantized for the weight kernels
#define ARES_MERGE_F16 3u    // the RMS norm, as f16 activations (layer_act_f16.cuh)
#define ARES_MERGE_BOTH 4u   // the RMS norm, quantized and as f16 activations
#define ARES_MERGE_MODE 7u   // the bits of `mode` that hold one of the above

// The wire forms (the bits of `mode` from ARES_MERGE_WIRE_SHIFT on).
#define ARES_WIRE_F16 0u
#define ARES_WIRE_F32 1u
#define ARES_WIRE_BF16 2u
#define ARES_WIRE_E4M3 3u
#define ARES_WIRE_Q8 4u
#define ARES_MERGE_WIRE_SHIFT 8

// As ARES_SUM_PEER_MAX_POLLS (sum_peer.cuh): a peer that never arrives gives
// NaN instead of a device that hangs for good.
#define ARES_MERGE_PUSH_MAX_POLLS 0xF0000000u

// Whether a wire form has a byte a value and a scale per block of 32.
static __device__ __forceinline__ bool ares_wire_blocked(uint32_t form) {
    return form == ARES_WIRE_E4M3 || form == ARES_WIRE_Q8;
}

// Byte offset of the factors behind the values (and the scales) of `n_rows`
// rows.
static __device__ __forceinline__ size_t ares_wire_factors(uint32_t n_rows, uint32_t d, uint32_t form) {
    const size_t values = static_cast<size_t>(n_rows) * d;
    if (form == ARES_WIRE_F32) {
        return values * 4;
    }
    if (ares_wire_blocked(form)) {
        return values + values / 32 * 4;
    }
    return (values * 2 + 3) & ~static_cast<size_t>(3);
}

// The powers of two for a row whose largest magnitude is `m`: `down` brings
// the row below 32768, `up` puts it back. Both are 1 unless the row would
// overflow f16. A row that is not finite gets a pair that keeps it not finite.
// Only the f16 form scales its rows.
static __device__ __forceinline__ void ares_wire_scale(float m, uint32_t form, float* down, float* up) {
    *down = 1.0f;
    *up = 1.0f;
    if (form != ARES_WIRE_F16) {
        return;
    }
    // m = f * 2^e with f in [0.5, 1).
    const int e = static_cast<int>((__float_as_uint(m) >> 23) & 0xffu) - 126;
    const int k = e > 15 ? e - 15 : 0;
    *down = __uint_as_float(static_cast<uint32_t>(127 - k) << 23);
    *up = __uint_as_float(static_cast<uint32_t>(127 + k) << 23);
}

// Four values as f16 or bf16, in one word.
static __device__ __forceinline__ uint64_t ares_wire_pack(float4 v, float down, bool brain) {
    if (brain) {
        const uint64_t a = __bfloat16_as_ushort(__float2bfloat16_rn(v.x));
        const uint64_t b = __bfloat16_as_ushort(__float2bfloat16_rn(v.y));
        const uint64_t c = __bfloat16_as_ushort(__float2bfloat16_rn(v.z));
        const uint64_t e = __bfloat16_as_ushort(__float2bfloat16_rn(v.w));
        return a | (b << 16) | (c << 32) | (e << 48);
    }
    const uint64_t a = __half_as_ushort(__float2half_rn(v.x * down));
    const uint64_t b = __half_as_ushort(__float2half_rn(v.y * down));
    const uint64_t c = __half_as_ushort(__float2half_rn(v.z * down));
    const uint64_t e = __half_as_ushort(__float2half_rn(v.w * down));
    return a | (b << 16) | (c << 32) | (e << 48);
}

static __device__ __forceinline__ float4 ares_wire_unpack(uint64_t bits, float up, bool brain) {
    if (brain) {
        return make_float4(__uint_as_float(static_cast<uint32_t>(bits & 0xffffu) << 16),
                           __uint_as_float(static_cast<uint32_t>((bits >> 16) & 0xffffu) << 16),
                           __uint_as_float(static_cast<uint32_t>((bits >> 32) & 0xffffu) << 16),
                           __uint_as_float(static_cast<uint32_t>((bits >> 48) & 0xffffu) << 16));
    }
    return make_float4(__half2float(__ushort_as_half(static_cast<unsigned short>(bits))) * up,
                       __half2float(__ushort_as_half(static_cast<unsigned short>(bits >> 16))) * up,
                       __half2float(__ushort_as_half(static_cast<unsigned short>(bits >> 32))) * up,
                       __half2float(__ushort_as_half(static_cast<unsigned short>(bits >> 48))) * up);
}

// Two fp8 e4m3 values as floats.
static __device__ __forceinline__ float2 ares_e4m3_to_float2(uint32_t pair) {
    const __half2_raw raw = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(pair), __NV_E4M3);
    __half2 h;
    h = *reinterpret_cast<const __half2*>(&raw);
    return __half22float2(h);
}

// Four values of a blocked form (a byte each) as one word, and back, with the
// block's scale. `inverse` is 1 / scale, or 0 for a block of zeros.
static __device__ __forceinline__ uint32_t ares_wire_pack8(float4 v, float inverse, uint32_t form) {
    if (form == ARES_WIRE_E4M3) {
        const uint32_t lo = __nv_cvt_float2_to_fp8x2(make_float2(v.x * inverse, v.y * inverse), __NV_SATFINITE,
                                                     __NV_E4M3);
        const uint32_t hi = __nv_cvt_float2_to_fp8x2(make_float2(v.z * inverse, v.w * inverse), __NV_SATFINITE,
                                                     __NV_E4M3);
        return lo | (hi << 16);
    }
    const auto q = [&](float x) {
        const int i = __float2int_rn(fminf(fmaxf(x * inverse, -127.0f), 127.0f));
        return static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(i)));
    };
    return q(v.x) | (q(v.y) << 8) | (q(v.z) << 16) | (q(v.w) << 24);
}

static __device__ __forceinline__ float4 ares_wire_unpack8(uint32_t bits, float scale, uint32_t form) {
    if (form == ARES_WIRE_E4M3) {
        const float2 lo = ares_e4m3_to_float2(bits & 0xffffu);
        const float2 hi = ares_e4m3_to_float2(bits >> 16);
        return make_float4(lo.x * scale, lo.y * scale, hi.x * scale, hi.y * scale);
    }
    const auto v = [&](int shift) {
        return static_cast<float>(static_cast<int8_t>(static_cast<uint8_t>(bits >> shift))) * scale;
    };
    return make_float4(v(0), v(8), v(16), v(24));
}

static __device__ __forceinline__ float ares_max4(float4 v) {
    return fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
}

// Writes float4 `chunk` of a wire form of `n_values` values and returns the
// values as a reader of the wire form gets them. Every thread of the block
// calls it for the same `k`, `live` or not (the blocked forms find a block's
// largest magnitude across the eight lanes that hold it); a dead chunk writes
// nothing. The rows are whole blocks, so the eight lanes of a block are live
// together.
static __device__ __forceinline__ float4 ares_wire_store(uint8_t* wire, size_t n_values, size_t chunk, float4 v,
                                                         bool live, float down, float up, uint32_t form) {
    if (ares_wire_blocked(form)) {
        float m = live ? ares_max4(v) : 0.0f;
        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 4));
        const float scale = m / (form == ARES_WIRE_E4M3 ? 448.0f : 127.0f);
        const float inverse = m > 0.0f ? 1.0f / scale : 0.0f;
        if (!live) {
            return v;
        }
        const uint32_t bits = ares_wire_pack8(v, inverse, form);
        reinterpret_cast<uint32_t*>(wire)[chunk] = bits;
        if ((chunk & 7) == 0) {
            reinterpret_cast<float*>(wire + n_values)[chunk >> 3] = scale;
        }
        return ares_wire_unpack8(bits, scale, form);
    }
    if (!live) {
        return v;
    }
    if (form == ARES_WIRE_F32) {
        reinterpret_cast<float4*>(wire)[chunk] = v;
        return v;
    }
    const bool brain = form == ARES_WIRE_BF16;
    const uint64_t bits = ares_wire_pack(v, down, brain);
    reinterpret_cast<uint64_t*>(wire)[chunk] = bits;
    return ares_wire_unpack(bits, up, brain);
}

// float4 `chunk` of a wire form of `n_values` values whose row has the factor
// `up`.
static __device__ __forceinline__ float4 ares_wire_load(const uint8_t* wire, size_t n_values, size_t chunk, float up,
                                                        uint32_t form) {
    if (form == ARES_WIRE_F32) {
        return reinterpret_cast<const float4*>(wire)[chunk];
    }
    if (ares_wire_blocked(form)) {
        const float scale = reinterpret_cast<const float*>(wire + n_values)[chunk >> 3];
        return ares_wire_unpack8(reinterpret_cast<const uint32_t*>(wire)[chunk], scale, form);
    }
    return ares_wire_unpack(reinterpret_cast<const uint64_t*>(wire)[chunk], up, form == ARES_WIRE_BF16);
}

static __device__ __forceinline__ float ares_sumsq4(float4 v) {
    return v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
}

// The maximum of `v` over all threads of the block, returned to every thread.
// `partial` as for ares_block_sum.
static __device__ __forceinline__ float ares_block_max(float v, float* partial) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, offset));
    }
    const uint32_t lane = threadIdx.x & 31;
    if (lane == 0) {
        partial[threadIdx.x >> 5] = v;
    }
    __syncthreads();
    const uint32_t n_warps = blockDim.x >> 5;
    float m = lane < n_warps ? partial[lane] : 0.0f;
    for (int offset = 16; offset > 0; offset >>= 1) {
        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, offset));
    }
    return m;
}

// The end of a merge: the norm of the row `v` (its sum of squares over this
// thread's values in `ssq`), written as `mode` says. `chunk0` is the index of
// the row's first float4 in the buffers of all rows. The f16 activations of
// the modes F16 and BOTH go to `xn`, which those modes do not write rows to.
// `v` is the caller's to give up: those modes overwrite it.
static __device__ __forceinline__ void ares_merge_norm(float4* v, float ssq, float* partial, uint32_t chunks,
                                                       size_t chunk0, uint32_t d, size_t n_values,
                                                       const float* weight, float* xn, int8_t* act, float eps,
                                                       uint32_t mode) {
    ssq = ares_block_sum(ssq, partial);
    const float scale = rsqrtf(ssq / static_cast<float>(d) + eps);
    if (mode == ARES_MERGE_F16 || mode == ARES_MERGE_BOTH) {
        // The row's power of two needs its largest magnitude first. The
        // normalised row takes the place of the row in the registers.
        float4* y = v;
        float m = 0.0f;
#pragma unroll
        for (int k = 0; k < ARES_MERGE_RESIDENT; k++) {
            const uint32_t c = threadIdx.x + k * blockDim.x;
            float4 n = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (c < chunks) {
                const float4 wt = reinterpret_cast<const float4*>(weight)[c];
                n = make_float4(v[k].x * scale * wt.x, v[k].y * scale * wt.y, v[k].z * scale * wt.z,
                                v[k].w * scale * wt.w);
            }
            y[k] = n;
            m = fmaxf(m, ares_f16_act_max4(n));
        }
        // `partial` held the sum of squares until every thread had read it.
        __syncthreads();
        m = ares_f16_act_block_max(m, partial);
        float down, up;
        ares_f16_act_scale(m, &down, &up);
        const uint32_t row = static_cast<uint32_t>(chunk0 / chunks);
        const uint32_t n_rows = static_cast<uint32_t>(n_values / d);
        __half* out = reinterpret_cast<__half*>(xn);
        __half* dst = out + static_cast<size_t>(row) * ares_f16_act_pitch(d);
#pragma unroll
        for (int k = 0; k < ARES_MERGE_RESIDENT; k++) {
            const uint32_t c = threadIdx.x + k * blockDim.x;
            const bool live = c < chunks;
            if (mode == ARES_MERGE_BOTH) {
                ares_quant_chunk(y[k], live, chunk0 + c, act, n_values);
            }
            if (live) {
                ares_f16_act_store(dst, c, y[k], down);
            }
        }
        if (threadIdx.x == 0) {
            ares_f16_act_factors(out, d, n_rows)[row] = up;
        }
        return;
    }
#pragma unroll
    for (int k = 0; k < ARES_MERGE_RESIDENT; k++) {
        const uint32_t c = threadIdx.x + k * blockDim.x;
        const bool live = c < chunks;
        float4 y = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (live) {
            const float4 wt = reinterpret_cast<const float4*>(weight)[c];
            y = make_float4(v[k].x * scale * wt.x, v[k].y * scale * wt.y, v[k].z * scale * wt.z,
                            v[k].w * scale * wt.w);
        }
        if (mode == ARES_MERGE_QUANT) {
            ares_quant_chunk(y, live, chunk0 + c, act, n_values);
        } else if (live) {
            reinterpret_cast<float4*>(xn)[chunk0 + c] = y;
        }
    }
}

// The wire form `form` (ARES_WIRE_*) of `n_rows` rows of `d` f32 values at
// `p`. One block per row.
ARES_KERNEL ares_partial_to_wire(const float* p, uint8_t* wire, uint32_t n_rows, uint32_t d, uint32_t form) {
    __shared__ float partial[32];
    const uint32_t row = blockIdx.x;
    const uint32_t chunks = d >> 2;
    const size_t chunk0 = static_cast<size_t>(row) * chunks;
    const float4* pr = reinterpret_cast<const float4*>(p) + chunk0;

    float4 a[ARES_MERGE_RESIDENT];
    float m = 0.0f;
#pragma unroll
    for (int k = 0; k < ARES_MERGE_RESIDENT; k++) {
        const uint32_t c = threadIdx.x + k * blockDim.x;
        a[k] = c < chunks ? pr[c] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        m = fmaxf(m, ares_max4(a[k]));
    }
    m = ares_block_max(m, partial);
    float down, up;
    ares_wire_scale(m, form, &down, &up);
    const size_t n_values = static_cast<size_t>(n_rows) * d;
#pragma unroll
    for (int k = 0; k < ARES_MERGE_RESIDENT; k++) {
        const uint32_t c = threadIdx.x + k * blockDim.x;
        ares_wire_store(wire, n_values, chunk0 + c, a[k], c < chunks, down, up, form);
    }
    if (threadIdx.x == 0) {
        reinterpret_cast<float*>(wire + ares_wire_factors(n_rows, d, form))[row] = up;
    }
}

// x += the sum of the devices' partials, all in wire form, and what `mode`
// says. One block per row.
//
//   own          this device's partial
//   peers        the other devices' partials, in device order, `peer_stride`
//                bytes apart
//   own_rank     this device's place in the device order
//   weight       the weight of the norm (every mode but SUM)
//   xn           the normalised rows (mode NORM), or the f16 activations of
//                all rows in the layout of ares_convert_f16 (modes F16, BOTH)
//   act          the quantized activations of all rows, in the layout of
//                ares_quantize_act over n_rows * d values (modes QUANT, BOTH)
ARES_KERNEL ares_merge_wire(float* x, const uint8_t* own, const uint8_t* peers, uint64_t peer_stride,
                            uint32_t n_peers, uint32_t own_rank, uint32_t n_rows, uint32_t d, const float* weight,
                            float* xn, int8_t* act, float eps, uint32_t mode) {
    __shared__ float partial[32];
    const uint32_t row = blockIdx.x;
    const uint32_t chunks = d >> 2;
    const size_t chunk0 = static_cast<size_t>(row) * chunks;
    const uint32_t form = mode >> ARES_MERGE_WIRE_SHIFT;
    mode &= ARES_MERGE_MODE;
    const size_t n_values = static_cast<size_t>(n_rows) * d;
    const size_t factors = ares_wire_factors(n_rows, d, form);

    const uint8_t* src[ARES_MERGE_MAX_DEVICES];
    float up[ARES_MERGE_MAX_DEVICES];
    const uint32_t n = n_peers + 1 < ARES_MERGE_MAX_DEVICES ? n_peers + 1 : ARES_MERGE_MAX_DEVICES;
    for (uint32_t r = 0; r < n; r++) {
        src[r] = r == own_rank ? own : peers + static_cast<size_t>(r < own_rank ? r : r - 1) * peer_stride;
        up[r] = reinterpret_cast<const float*>(src[r] + factors)[row];
    }

    float4* xr = reinterpret_cast<float4*>(x) + chunk0;
    float4 v[ARES_MERGE_RESIDENT];
    float ssq = 0.0f;
#pragma unroll
    for (int k = 0; k < ARES_MERGE_RESIDENT; k++) {
        const uint32_t c = threadIdx.x + k * blockDim.x;
        v[k] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (c < chunks) {
            float4 s = ares_wire_load(src[0], n_values, chunk0 + c, up[0], form);
            for (uint32_t r = 1; r < n; r++) {
                const float4 t = ares_wire_load(src[r], n_values, chunk0 + c, up[r], form);
                s = make_float4(s.x + t.x, s.y + t.y, s.z + t.z, s.w + t.w);
            }
            const float4 y0 = xr[c];
            const float4 y = make_float4(y0.x + s.x, y0.y + s.y, y0.z + s.z, y0.w + s.w);
            xr[c] = y;
            v[k] = y;
            ssq += ares_sumsq4(y);
        }
    }
    if (mode == ARES_MERGE_SUM) {
        return;
    }
    ares_merge_norm(v, ssq, partial, chunks, chunk0, d, n_values, weight, xn, act, eps, mode);
}

// x += p + (the peer's p), both rounded through the wire form, and what
// `mode` says: the merge of two devices with peer access, as one kernel per
// device. One block per row; each block has its own flag.
//
//   p            this device's partial, f32
//   peer_recv    the peer's receive area for this call (peer memory)
//   peer_flags   the peer's flags, n_flags of them (peer memory)
//   own_recv     this device's receive area for this call
//   own_flags    this device's flags
//   token        the number of this call; it grows by one per call
//   own_first    whether this device is the first in device order
//
// A flag counts as arrived when it holds this call's token or a later one, as
// in ares_sum_peer_f32. The flags of rows this call does not have are set to
// the token as well, so that no flag falls 2^31 calls behind and then looks
// ahead. `blockDim.x >= n_flags`.
ARES_KERNEL ares_merge_push(const float* p, float* x, uint8_t* peer_recv, uint32_t* peer_flags,
                            const uint8_t* own_recv, const uint32_t* own_flags, uint32_t n_flags, uint32_t token,
                            uint32_t own_first, uint32_t n_rows, uint32_t d, const float* weight, float* xn,
                            int8_t* act, float eps, uint32_t mode) {
    __shared__ float partial[32];
    __shared__ uint32_t arrived;
    const uint32_t row = blockIdx.x;
    const uint32_t chunks = d >> 2;
    const size_t chunk0 = static_cast<size_t>(row) * chunks;
    const uint32_t form = mode >> ARES_MERGE_WIRE_SHIFT;
    mode &= ARES_MERGE_MODE;
    const size_t n_values = static_cast<size_t>(n_rows) * d;
    const size_t factors = ares_wire_factors(n_rows, d, form);
    const float4* pr = reinterpret_cast<const float4*>(p) + chunk0;

    float4 a[ARES_MERGE_RESIDENT];
    float m = 0.0f;
#pragma unroll
    for (int k = 0; k < ARES_MERGE_RESIDENT; k++) {
        const uint32_t c = threadIdx.x + k * blockDim.x;
        a[k] = c < chunks ? pr[c] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        m = fmaxf(m, ares_max4(a[k]));
    }
    m = ares_block_max(m, partial);
    float down, up;
    ares_wire_scale(m, form, &down, &up);
#pragma unroll
    for (int k = 0; k < ARES_MERGE_RESIDENT; k++) {
        const uint32_t c = threadIdx.x + k * blockDim.x;
        // This device adds what the peer will read, not what it computed.
        a[k] = ares_wire_store(peer_recv, n_values, chunk0 + c, a[k], c < chunks, down, up, form);
    }
    if (threadIdx.x == 0) {
        reinterpret_cast<float*>(peer_recv + factors)[row] = up;
    }
    if (row == 0 && threadIdx.x >= n_rows && threadIdx.x < n_flags) {
        *reinterpret_cast<volatile uint32_t*>(&peer_flags[threadIdx.x]) = token;
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        // The data must be on its way before the token that announces it.
        __threadfence_system();
        *reinterpret_cast<volatile uint32_t*>(&peer_flags[row]) = token;

        uint32_t polls = 0;
        uint32_t ok = 1;
        while (*reinterpret_cast<const volatile uint32_t*>(&own_flags[row]) - token > 0x7fffffffu) {
            if (++polls == ARES_MERGE_PUSH_MAX_POLLS) {
                ok = 0;
                break;
            }
        }
        __threadfence();
        arrived = ok;
    }
    __syncthreads();

    const bool ok = arrived != 0;
    const float peer_up = reinterpret_cast<const float*>(own_recv + factors)[row];
    float4* xr = reinterpret_cast<float4*>(x) + chunk0;
    float ssq = 0.0f;
#pragma unroll
    for (int k = 0; k < ARES_MERGE_RESIDENT; k++) {
        const uint32_t c = threadIdx.x + k * blockDim.x;
        if (c < chunks) {
            const float4 b = ares_wire_load(own_recv, n_values, chunk0 + c, peer_up, form);
            const float4 lo = own_first ? a[k] : b;
            const float4 hi = own_first ? b : a[k];
            const float4 y0 = xr[c];
            float4 y = make_float4(y0.x + (lo.x + hi.x), y0.y + (lo.y + hi.y), y0.z + (lo.z + hi.z),
                                   y0.w + (lo.w + hi.w));
            if (!ok) {
                const float nan = __int_as_float(0x7fc00000);
                y = make_float4(nan, nan, nan, nan);
            }
            xr[c] = y;
            a[k] = y;
            ssq += ares_sumsq4(y);
        }
    }
    if (mode == ARES_MERGE_SUM) {
        return;
    }
    ares_merge_norm(a, ssq, partial, chunks, chunk0, d, n_values, weight, xn, act, eps, mode);
}
