// The two loops of the direct attention kernels (attn_direct.cuh) on AMD's cards.
//
// What differs from NVIDIA's:
// - There is no dp2a and no prefetch. The queries are quantized so that a value is 256 hi + lo
//   with both bytes signed (`ATTN_Q_MAX`), and four codes are multiplied by four high or four low
//   bytes in one instruction (dot4, which RDNA 2 has too): the same exact integer sum.
// - A load in flight holds registers, so the stored rows are read a few groups (K) or cells (V)
//   at a time: a warp waits for memory twice for its cells' keys at a head size of 256 and four
//   times for their values, not once a group and once a cell.
// - The codes of a group are whole words from its third byte on, and loads take any even
//   address, so nothing is realigned.
#pragma once

#include "tiles.cuh"

// The largest query code: 127 * 256 + 127, so that both bytes are signed.
#define ATTN_Q_MAX 32639.0f
#define ATTN_GROUPS_IN_FLIGHT 4
#define ATTN_CELLS_IN_FLIGHT 8
#define ATTN_GLOBAL __attribute__((address_space(1)))

// The codes of quarter `q` of a group from its code words `w` (BITS of them, without the scale),
// as `codes_of` gives them (offset binary); for q8 as the signed bytes they are.
template <int FMT>
static __device__ __forceinline__ void attn_quarter_codes(const uint32_t* w, int q, uint32_t (&cw)[2]) {
    constexpr int bits = fmt_bits(FMT);
    if constexpr (bits == 8) {
        cw[0] = w[2 * q];
        cw[1] = w[2 * q + 1];
    } else {
        const uint32_t hi2 = bits >= 6 ? (w[4 + (q >> 1)] >> (16 * (q & 1))) & 0xffffu : 0u;
        const uint32_t top = bits == 7 ? (w[6] >> (8 * q)) & 0xffu : bits == 5 ? (w[4] >> (8 * q)) & 0xffu : 0u;
        codes_of<FMT>(w[q], 0, hi2, top, cw);
    }
}

// Where the query words of one quarter lie: [high, low][code word][8 vectors] after `quarter`
// quarters before it.
static __device__ __forceinline__ int attn_query_word(int quarter, int part, int word) {
    return ((quarter * 2 + part) * 2 + word) * 8;
}

// The codes of `ATTN_GROUPS_IN_FLIGHT` groups of a stored row from group `g0` on, with their
// scales: eight words a group, `attn_quarter_codes` of its quarters in turn.
template <int FMT>
static __device__ __forceinline__ void attn_read_groups(
    const uint8_t* row, int g0, uint32_t (&cw)[ATTN_GROUPS_IN_FLIGHT][8], float (&scale)[ATTN_GROUPS_IN_FLIGHT]) {
    constexpr int BITS = fmt_bits(FMT), GB = fmt_group_bytes(FMT);
    uint32_t w[ATTN_GROUPS_IN_FLIGHT][BITS];
#pragma unroll
    for (int u = 0; u < ATTN_GROUPS_IN_FLIGHT; ++u) {
        const uint8_t* p = row + (g0 + u) * GB;
#pragma unroll
        for (int i = 0; i < BITS; ++i) w[u][i] = reinterpret_cast<const attn_u32_any*>(p + 2)[i];
        scale[u] = h2f_bits(ld_u16(p));
    }
#pragma unroll
    for (int u = 0; u < ATTN_GROUPS_IN_FLIGHT; ++u) {
        // one group after the other, and one quarter: taken apart all at once they need 60 registers
#pragma unroll
        for (int i = 0; i < BITS; ++i) ares_tile_fence(w[u][i]);
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            uint32_t c[2];
            attn_quarter_codes<FMT>(w[u], q, c);
            cw[u][2 * q] = ares_tile_anew(c[0]);
            cw[u][2 * q + 1] = ares_tile_anew(c[1]);
        }
    }
}

// S = Q K^T for the cell of the lane (`direct_scores`): per group the integer sums of the high
// and of the low bytes, scaled by the query's scale and the group's. Only the reading depends on
// the format: a switch around the products would keep a second copy of the sums (and five of
// the code).
template <int D, int NV>
static __device__ __forceinline__ void attn_direct_scores(
    int fmt, const uint8_t* kp, const uint32_t* Qw, const float* qscale, const int* qoff, float (&s)[NV]) {
    constexpr int GROUPS = D / 32, N = ATTN_GROUPS_IN_FLIGHT;
    static_assert(GROUPS % N == 0, "groups in flight");
#pragma unroll
    for (int g0 = 0; g0 < GROUPS; g0 += N) {
        uint32_t cw[N][8];
        float scale[N];
        switch (fmt) {
            case FMT_Q8: attn_read_groups<FMT_Q8>(kp, g0, cw, scale); break;
            case FMT_Q7: attn_read_groups<FMT_Q7>(kp, g0, cw, scale); break;
            case FMT_Q6: attn_read_groups<FMT_Q6>(kp, g0, cw, scale); break;
            case FMT_Q5: attn_read_groups<FMT_Q5>(kp, g0, cw, scale); break;
            default: attn_read_groups<FMT_Q4>(kp, g0, cw, scale); break;
        }
#pragma unroll
        for (int u = 0; u < N; ++u) {
            const int gi = g0 + u;
            int acc[NV];
#pragma unroll
            for (int v = 0; v < NV; ++v) acc[v] = 0;
#pragma unroll
            for (int part = 0; part < 2; ++part) {
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const int4* qw = reinterpret_cast<const int4*>(Qw + attn_query_word(gi * 4 + (k >> 1), part, k & 1));
                    int qv[8];
                    *reinterpret_cast<int4*>(&qv[0]) = qw[0];
                    if constexpr (NV > 4) *reinterpret_cast<int4*>(&qv[4]) = qw[1];
#pragma unroll
                    for (int v = 0; v < NV; ++v) {
                        acc[v] = __dp4a(qv[v], static_cast<int>(cw[u][k]), acc[v]);
                        ares_tile_fence(acc[v]);
                    }
                }
                if (part == 0) {
#pragma unroll
                    for (int v = 0; v < NV; ++v) acc[v] = static_cast<int>(static_cast<uint32_t>(acc[v]) << 8);
                }
            }
#pragma unroll
            for (int v = 0; v < NV; ++v) {
                s[v] = fmaf(static_cast<float>(acc[v] + qoff[gi * 8 + v]) * qscale[gi * 8 + v], scale[u], s[v]);
                ares_tile_fence(s[v]);
            }
        }
    }
}

// The lane's 8 codes (`codes_of`) and their scale in `ATTN_CELLS_IN_FLIGHT` rows, at every
// `CPI`th pointer from `vptr` on: quarter `vq` of group `vg`.
template <int FMT, int CPI>
static __device__ __forceinline__ void attn_read_cells(
    const unsigned long long* vptr, int vg, int vq, uint32_t (&cw)[ATTN_CELLS_IN_FLIGHT][2],
    float (&scale)[ATTN_CELLS_IN_FLIGHT]) {
    constexpr int BITS = fmt_bits(FMT), N = ATTN_CELLS_IN_FLIGHT;
    uint32_t a[N], b[N], hi2[N], top[N];
#pragma unroll
    for (int u = 0; u < N; ++u) {
        unsigned long long at = vptr[u * CPI];
        ares_tile_fence(at);  // one row's addresses at a time
        // (global memory, said so: an address out of shared memory is one of any to the compiler)
        const auto* p = reinterpret_cast<const ATTN_GLOBAL uint8_t*>(at) + vg * fmt_group_bytes(FMT);
        const auto* codes = p + 2;
        b[u] = hi2[u] = top[u] = 0;
        if constexpr (BITS == 8) {
            a[u] = reinterpret_cast<const ATTN_GLOBAL attn_u32_any*>(codes + 8 * vq)[0];
            b[u] = reinterpret_cast<const ATTN_GLOBAL attn_u32_any*>(codes + 8 * vq)[1];
        } else {
            a[u] = *reinterpret_cast<const ATTN_GLOBAL attn_u32_any*>(codes + 4 * vq);
            if (BITS >= 6) hi2[u] = *reinterpret_cast<const ATTN_GLOBAL unsigned short*>(codes + 16 + 2 * vq);
            if (BITS == 7 || BITS == 5) top[u] = codes[(BITS == 7 ? 24 : 16) + vq];
        }
        scale[u] = h2f_bits(*reinterpret_cast<const ATTN_GLOBAL unsigned short*>(p));
    }
#pragma unroll
    for (int u = 0; u < N; ++u) {
        ares_tile_fence(a[u]);
        if (BITS == 8) ares_tile_fence(b[u]);
        if (BITS >= 6 && BITS < 8) ares_tile_fence(hi2[u]);
        if (BITS == 7 || BITS == 5) ares_tile_fence(top[u]);
        codes_of<FMT>(a[u], b[u], hi2[u], top[u], cw[u]);
        ares_tile_fence(cw[u][0]);
        ares_tile_fence(cw[u][1]);
    }
}

// O += P V over the unit's cells for the 8 values of the lane: quarter `vq` of group `vg` of the
// rows at `vptr`, in `steps` steps of `CPI` cells side by side in the warp (the lane's is `vc`).
// Every one of the 32 pointers is a row (cells past the end have no weight).
template <int NV, int CPI>
static __device__ __forceinline__ void attn_direct_values(
    int fmt, const unsigned long long* vptr, const float* Pt, int steps, int vc, int vg, int vq, AresTileC (&o)[NV]) {
    constexpr int N = ATTN_CELLS_IN_FLIGHT;
    const float offset = -static_cast<float>(1 << (fmt_bits(fmt) - 1));
    for (int step = 0; step < steps; step += N) {
        const int i0 = step * CPI + vc;
        uint32_t cw[N][2];
        float scale[N];
        switch (fmt) {
            case FMT_Q8: attn_read_cells<FMT_Q8, CPI>(vptr + i0, vg, vq, cw, scale); break;
            case FMT_Q7: attn_read_cells<FMT_Q7, CPI>(vptr + i0, vg, vq, cw, scale); break;
            case FMT_Q6: attn_read_cells<FMT_Q6, CPI>(vptr + i0, vg, vq, cw, scale); break;
            case FMT_Q5: attn_read_cells<FMT_Q5, CPI>(vptr + i0, vg, vq, cw, scale); break;
            default: attn_read_cells<FMT_Q4, CPI>(vptr + i0, vg, vq, cw, scale); break;
        }
#pragma unroll
        for (int u = 0; u < N; ++u) {
            const float* pt = Pt + (i0 + u * CPI) * 8;
            float w[8];
            *reinterpret_cast<float4*>(&w[0]) = *reinterpret_cast<const float4*>(pt);
            if constexpr (NV > 4) *reinterpret_cast<float4*>(&w[4]) = *reinterpret_cast<const float4*>(pt + 4);
            // code + 2^(B-1), a byte, times the scale, less 2^(B-1) times the scale: rounded once,
            // and the product of the code and the scale is exact
            const float less = offset * scale[u];
            float val[8];
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const uint32_t c = ares_tile_anew(cw[u][j]);
#pragma unroll
                for (int t = 0; t < 4; ++t) val[4 * j + t] = fmaf(static_cast<float>((c >> (8 * t)) & 0xffu), scale[u], less);
            }
#pragma unroll
            for (int v = 0; v < NV; ++v) {
#pragma unroll
                for (int t = 0; t < 8; ++t) o[v][t] = fmaf(w[v], val[t], o[v][t]);
                ares_tile_fence(o[v]);
            }
        }
    }
}
