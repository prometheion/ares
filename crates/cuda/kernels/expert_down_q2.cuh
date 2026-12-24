// The down kernel of the routed experts for Q2_0 (Flash-Next's 2-bit files), in place of the
// one of expert_ffn.cuh for that type: the same products, the same host share, a row's
// experts added in the order of the record; twice to four times as fast on the RTX 3060 and
// the RTX 4070 (docs/dev/architecture/kernels.md, "Experts in every weight type").
//
// Why a kernel of its own
// -----------------------
// The down kernel of the decode family takes 2 output rows a warp and the blocks of a row
// 4 lanes a block, so with Flash-Next's inner width of 640 (10 blocks of 64 values) half its
// lanes have nothing to do in the second step of a row; it spreads every 2-bit code into a
// byte before `dp4a` (6 instructions a byte of codes), and walks the record for every 2 rows.
// On the RTX 3060 it was bound by its integer work and reached 59 to 90 GB/s of 341.
//
// Here
// ----
// - Lane j of a segment of bpr = n_ff / 64 lanes takes block j of a row: 32 / bpr rows at a
//   time (3 for Flash-Next, 30 of the 32 lanes busy), RPL of them a lane, over all the
//   record's groups, GA groups' weights loaded before the first is used. A block is 18 bytes
//   at any even address: the lane loads the 5 aligned words around it and takes its scale and
//   its 4 words of codes out of them with funnel shifts.
// - The codes are multiplied as they lie: word c of the codes holds in field m of each byte
//   the values 16 c + 4 b + m (b the byte), so (word >> 2 m) & 0x03030303 has four values that
//   are 4 apart. The gate and up kernel stores the hidden values of such a pair in that order
//   (ares_hidden_position, order 1), so one 16-byte load of hidden values feeds four `dp4a`.
// - A group adds its weighted sum for a row to the lane's running sum of that row, and the
//   lanes of a segment are added at the end in a fixed order: a row's sum depends on its own
//   experts only, so it has the same bits alone, in a batch and in every kernel of the four.
//
// Value of a code: d * (code - 1). For the 32 values of a group of the hidden quantization
// with scale dh and sum of codes s (the stored (d, d * s)): sum (code - 1) * h = dh * (sum
// code * q) - dh * s.
#pragma once

#include "common.cuh"
#include "expert_layout.cuh"

// Warps of a block.
#define ARES_EXPERT_FIELDS_WARPS 4

// Groups whose weights a lane loads before it multiplies the first of them.
#define ARES_EXPERT_FIELDS_AHEAD 2

// A 32-bit word of the weights, kept in L1 for the neighbouring lanes' loads.
static __device__ __forceinline__ uint32_t ares_fields_load(const uint8_t* p) {
#if ARES_HIP
    return *reinterpret_cast<const uint32_t*>(p);
#else
    uint32_t v;
    asm("ld.global.nc.L1::evict_first.u32 {%0}, [%1];" : "=r"(v) : "l"(p));
    return v;
#endif
}

// The sum over the `n` lanes of a segment of the warp (lanes s * n .. s * n + n - 1, `j` the
// lane's place in it), always added in the same order; the first lane of the segment has it.
static __device__ __forceinline__ float ares_fields_segment_sum(float v, uint32_t j, uint32_t n) {
    for (uint32_t offset = 1; offset < n; offset <<= 1) {
        const float t = __shfl_down_sync(0xffffffffu, v, offset);
        if ((j & (2 * offset - 1)) == 0 && j + offset < n) {
            v += t;
        }
    }
    return v;
}

// Grid: ceil(n_out / (ARES_EXPERT_FIELDS_WARPS * (32 / (n_ff / 64)) * RPL)) blocks of
// ARES_EXPERT_FIELDS_WARPS warps. n_ff a multiple of 64 and at most 2048. Arguments as
// ares_expert_down (expert_ffn.cuh); the hidden values in order 1.
template <int NB, int RPL>
static __device__ __forceinline__ void ares_expert_down_fields_q20(
    const uint8_t* __restrict__ pool, uint64_t stride, uint32_t down_offset, const int32_t* slot_of,
    const AresFarExpert* far, const uint8_t* __restrict__ record, const int8_t* __restrict__ hq,
    const float2* __restrict__ hds,
    float* __restrict__ out, const AresHostShare* host, uint32_t n_ff, uint32_t n_out, uint32_t n_rows,
    uint32_t k) {
    constexpr int GA = ARES_EXPERT_FIELDS_AHEAD;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31;
    const uint32_t bpr = n_ff >> 6;
    const uint32_t per = 32 / bpr;
    // The lanes past the last segment compute a copy of its rows and write nothing.
    const uint32_t seg = min(lane / bpr, per - 1);
    const uint32_t j = lane % bpr;
    const bool writes = lane < per * bpr && j == 0;
    const uint32_t row0 = (blockIdx.x * ARES_EXPERT_FIELDS_WARPS + warp) * per * RPL + seg;
    const uint32_t row_bytes = bpr * 18;
    const uint32_t n_groups = ares_route_header(record)->n_groups;
    const AresExpertGroup* groups = ares_route_groups(record, n_rows * k);
    const uint32_t mine = ares_route_header(record)->token + 1u;
    bool on_host = false;

    // Where the lane's block of each of its rows starts in a down matrix.
    uint32_t at[RPL];
#pragma unroll
    for (int r = 0; r < RPL; r++) {
        at[r] = min(row0 + r * per, n_out - 1) * row_bytes + 18 * j;
    }

    float acc[RPL][NB];
#pragma unroll
    for (int r = 0; r < RPL; r++) {
#pragma unroll
        for (int b = 0; b < NB; b++) {
            acc[r][b] = 0.0f;
        }
    }

    for (uint32_t g0 = 0; g0 < n_groups; g0 += GA) {
        uint32_t codes[GA][RPL][4];
        float d[GA][RPL];
        bool found[GA];
        uint32_t masks[GA];
#pragma unroll
        for (int x = 0; x < GA; x++) {
            const uint32_t g = min(g0 + x, n_groups - 1);
            masks[x] = g0 + x < n_groups ? groups[g].rows : 0u;
            const uint8_t* down =
                ARES_GLOBAL(ares_expert_down_at(pool, stride, down_offset, slot_of, far, groups[g].expert));
            found[x] = down != nullptr;
#pragma unroll
            for (int r = 0; r < RPL; r++) {
                const uint32_t aligned = at[r] & ~3u;
                const uint32_t shift = (at[r] & 3u) * 8;
                uint32_t w[5];
#pragma unroll
                for (int i = 0; i < 5; i++) {
                    w[i] = found[x] ? ares_fields_load(down + aligned + 4 * i) : 0u;
                }
                d[x][r] = __half2float(__ushort_as_half(static_cast<unsigned short>(__funnelshift_rc(w[0], w[1], shift) & 0xFFFF)));
#pragma unroll
                for (int i = 0; i < 4; i++) {
                    codes[x][r][i] = __funnelshift_rc(w[i], w[i + 1], shift + 16);
                }
            }
        }
#pragma unroll
        for (int x = 0; x < GA; x++) {
            const uint32_t g = g0 + x;
            const uint32_t mask = masks[x];
            if (mask == 0u) {
                continue;
            }
            if (!found[x]) {
                if (host != nullptr && host->claim[g] == mine) {
                    on_host = true;
                    continue;
                }
                // No slot even now: the gate and up kernel gave up waiting.
#pragma unroll
                for (int b = 0; b < NB; b++) {
                    if ((mask >> b) & 1u) {
#pragma unroll
                        for (int r = 0; r < RPL; r++) {
                            acc[r][b] = __int_as_float(0x7fc00000);
                        }
                    }
                }
                continue;
            }
            const uint32_t first_pair = groups[g].first_pair;
#pragma unroll
            for (int b = 0; b < NB; b++) {
                if ((mask >> b) & 1u) {
                    const float weight = groups[g].weight[b];
                    const uint32_t pair = first_pair + ares_pair_of_row(mask, b);
                    const int8_t* hp = hq + static_cast<size_t>(pair) * n_ff + 64 * j;
                    uint4 h[4];
#pragma unroll
                    for (int i = 0; i < 4; i++) {
                        h[i] = __ldg(reinterpret_cast<const uint4*>(hp + 16 * i));
                    }
                    // (d, d * s) of the block's two groups of 32.
                    const float4 s = __ldg(reinterpret_cast<const float4*>(hds + static_cast<size_t>(pair) * (n_ff >> 5) + 2 * j));
#pragma unroll
                    for (int r = 0; r < RPL; r++) {
                        int t[2];
#pragma unroll
                        for (int half = 0; half < 2; half++) {
                            int sum = 0;
#pragma unroll
                            for (int c = 0; c < 2; c++) {
                                const uint32_t cw = codes[x][r][2 * half + c];
                                const uint4 hh = h[2 * half + c];
                                sum = ares_dp4a_us(cw & 0x03030303u, static_cast<int>(hh.x), sum);
                                sum = ares_dp4a_us((cw >> 2) & 0x03030303u, static_cast<int>(hh.y), sum);
                                sum = ares_dp4a_us((cw >> 4) & 0x03030303u, static_cast<int>(hh.z), sum);
                                sum = ares_dp4a_us((cw >> 6) & 0x03030303u, static_cast<int>(hh.w), sum);
                            }
                            t[half] = sum;
                        }
                        const float p = d[x][r] * fmaf(static_cast<float>(t[0]), s.x,
                                                       fmaf(static_cast<float>(t[1]), s.z, -(s.y + s.w)));
                        acc[r][b] = fmaf(weight, p, acc[r][b]);
                    }
                }
            }
        }
    }

    // The host's sums, waited for like a slot (expert_ffn.cuh).
    const ARES_ARRIVING float* host_sum = nullptr;
    bool host_lost = false;
    if (on_host) {
        const volatile uint32_t* done = reinterpret_cast<const volatile uint32_t*>(&host->done);
        uint32_t polls = 0;
        while (*done != mine && ++polls != ARES_EXPERT_MAX_POLLS) {
            ARES_POLL_PAUSE
        }
        host_lost = *done != mine;
        host_sum = reinterpret_cast<const ARES_ARRIVING float*>(reinterpret_cast<const uint8_t*>(host) + ARES_HOST_SUM_OFFSET);
    }
#pragma unroll
    for (int r = 0; r < RPL; r++) {
        const uint32_t o = row0 + r * per;
#pragma unroll
        for (int b = 0; b < NB; b++) {
            if (b < static_cast<int>(n_rows)) {
                float total = ares_fields_segment_sum(acc[r][b], j, bpr);
                if (writes && o < n_out) {
                    if (host_sum != nullptr) {
                        total += host_lost ? __int_as_float(0x7fc00000) : host_sum[static_cast<size_t>(b) * n_out + o];
                    }
                    out[static_cast<size_t>(b) * n_out + o] += total;
                }
            }
        }
    }
}

// Defines the down kernel `NAME` of Q2_0 for steps of up to NB rows, RPL rows a lane.
#define ARES_EXPERT_DOWN_FIELDS_KERNEL(NAME, NB, RPL)                                                 \
    extern "C" __global__ void __launch_bounds__(ARES_EXPERT_FIELDS_WARPS * 32) NAME(                 \
        const uint8_t* pool, uint64_t stride, uint32_t down_offset, const int32_t* slot_of,           \
        const AresFarExpert* far, const uint8_t* record, const int8_t* hq, const float2* hds,          \
        float* out, const AresHostShare* host, uint32_t n_ff, uint32_t n_out, uint32_t n_rows,        \
        uint32_t k) {                                                                                 \
        ares_expert_down_fields_q20<NB, RPL>(pool, stride, down_offset, slot_of, far, record, hq, hds, \
                                             out, host, n_ff, n_out, n_rows, k);                      \
    }
