// The block scores of a prompt's rows on the tensor cores:
//   score[row][j] = sum_e w[row][e] * max(0, u[row][e] . P[j])
// as ares_q4_block_scores (q4_indexer.cuh), for steps of many rows of one sequence. That kernel
// reads a key once for four rows and multiplies on the CUDA cores: 512 rows over 100 000 single
// cells took it 17 ms a layer on an RTX 5060 Ti, twice what everything else of the layer takes.
//
// A thread block takes 32 rows and `span` consecutive blocks of cells. The rows' queries lie in
// shared memory in f16 (4 heads of 128 values: 32 KiB), each row's divided by a power of two so that
// none is above 1, with the sizes of its heads' weights in them; the keys follow in stages of 32,
// one on its way while the other is multiplied. Four warps take 16 rows by 16 keys each: the
// products of a head are an operand of their own, so its sum is rectified alone, with f32 sums.
//
// What a row gets does not depend on the rows beside it. It is not the bits of the other kernel: a query's
// values are rounded to f16 once (a relative error of 5e-4 of a value, of a score far less). A step
// takes one of the two by its rows, so a decode step's row and a prompt's differ by that.
//
// Not on AMD's cards nor before Ampere, whose tensor cores add f16 products up in f16: the other
// kernel runs there.
#pragma once

#include "q4_indexer.cuh"

#if !ARES_HIP && !ARES_TURING

#define Q4_TILE_ROWS 32
#define Q4_TILE_KEYS 32
#define Q4_TILE_THREADS 128
#define Q4_TILE_WIDTH 128
// Bytes of shared memory of a block (`SCORE_TILE_SHARED` of src/q4.rs).
#define Q4_TILE_SMEM 49792

// Value `col` of row `row` of a tile, both of 128 f16 a row: rows read together lie in other banks.
static __device__ __forceinline__ int q4_tile_index(int row, int col) {
    return row * Q4_TILE_WIDTH + (col ^ ((row & 15) * 8));
}

static __device__ __forceinline__ uint32_t q4_tile_smem(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
static __device__ __forceinline__ void q4_tile_load2(uint32_t (&r)[2], const __half* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];" : "=r"(r[0]), "=r"(r[1]) : "r"(q4_tile_smem(p)));
}
static __device__ __forceinline__ void q4_tile_load4(uint32_t (&r)[4], const __half* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(q4_tile_smem(p)));
}
// 16 rows by 8 keys, 16 values of each.
static __device__ __forceinline__ void q4_tile_mma(float (&c)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

static __device__ __forceinline__ void q4_tile_copy(__half* dst, const void* src, bool live) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(q4_tile_smem(dst)), "l"(src), "r"(live ? 16 : 0));
}

template <bool WEIGHTED>
static __device__ __forceinline__ void q4_tile_scores(const Q4AttnRow* attn_rows, const float* u, const float* weights,
                                                      const uint32_t* key_table, const uint8_t* key_pool,
                                                      float* scores, uint64_t cfg, uint32_t row0, uint32_t n_rows,
                                                      uint32_t score_stride, uint32_t span, uint32_t dense_limit) {
    constexpr int R = Q4_TILE_ROWS, C = Q4_TILE_KEYS, W = Q4_TILE_WIDTH, H = Q4_SCORE_MAX_IH;
    // Q4_TILE_SMEM bytes, which the launch asks for: more than a kernel may declare.
    extern __shared__ __align__(16) uint8_t q4_tile_shared[];
    __half(*queries)[R * W] = reinterpret_cast<__half(*)[R * W]>(q4_tile_shared);
    __half(*keys)[C * W] = reinterpret_cast<__half(*)[C * W]>(queries + H);
    uint32_t* tables = reinterpret_cast<uint32_t*>(keys + 2);
    uint32_t *blocks = tables + R, *signs = blocks + R;
    float *most = reinterpret_cast<float*>(signs + R), *factors = most + R;
    static_assert(2 * (H * R + 2 * C) * W + 20 * R == Q4_TILE_SMEM, "the bytes of the launch");
    const Q4Geo g = q4_geo(cfg);
    const uint32_t count = q4_score_group(attn_rows, row0, n_rows, R, g.block, dense_limit, tables, blocks);
    const uint32_t first = blockIdx.y * R;
    const uint32_t j0 = blockIdx.x * span;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const size_t row_values = static_cast<size_t>(g.ih) * g.id;

    // The largest value of each row's weighted queries, a warp a row, and the signs of its weights.
    for (uint32_t q = warp; q < R; q += Q4_TILE_THREADS / 32) {
        float m = 0.0f;
        uint32_t negative = 0;
        if (q < count) {
            const float* ur = u + (static_cast<size_t>(row0) + first + q) * row_values;
            for (uint32_t e = 0; e < g.ih; e++) {
                const float w = WEIGHTED ? weights[(static_cast<size_t>(row0) + first + q) * g.ih + e] : 1.0f;
                negative |= w < 0.0f ? 0x80000000u >> e : 0u;
                for (uint32_t i = lane; i < g.id; i += 32) {
                    m = fmaxf(m, fabsf(ur[e * g.id + i] * w));
                }
            }
        }
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, offset));
        }
        if (lane == 0) {
            int ex = 0;
            if (m > 0.0f && isfinite(m)) {
                frexpf(m, &ex);
                ex = max(-100, min(100, ex));
            }
            most[q] = ldexpf(1.0f, -ex);
            factors[q] = ldexpf(1.0f, ex);
            signs[q] = negative;
        }
    }
    __syncthreads();
    for (uint32_t i = tid; i < R * H * (W / 4); i += Q4_TILE_THREADS) {
        const uint32_t c = 4 * (i % (W / 4)), e = i / (W / 4) % H, q = i / (W / 4 * H);
        float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (q < count && e < g.ih && c < g.id) {
            const size_t row = static_cast<size_t>(row0) + first + q;
            v = *reinterpret_cast<const float4*>(u + row * row_values + e * g.id + c);
            const float by = (WEIGHTED ? fabsf(weights[row * g.ih + e]) : 1.0f) * most[q];
            v = make_float4(v.x * by, v.y * by, v.z * by, v.w * by);
        }
        const __half2 lo = __floats2half2_rn(v.x, v.y), hi = __floats2half2_rn(v.z, v.w);
        uint2 raw;
        raw.x = *reinterpret_cast<const uint32_t*>(&lo);
        raw.y = *reinterpret_cast<const uint32_t*>(&hi);
        *reinterpret_cast<uint2*>(queries[e] + q4_tile_index(q, c)) = raw;
    }
    __syncthreads();

    const int at_rows = 16 * (warp & 1), at_keys = 16 * (warp >> 1);
    const int a_row = at_rows + (lane & 7) + ((lane >> 3) & 1) * 8, a_col = (lane >> 4) * 8;
    const int b_col = ((lane >> 3) & 1) * 8;
    const int my_rows[2] = {at_rows + (lane >> 2), at_rows + (lane >> 2) + 8};
    const float my_factor[2] = {factors[my_rows[0]], factors[my_rows[1]]};
    const uint32_t my_signs[2] = {signs[my_rows[0]], signs[my_rows[1]]};
    const int steps = static_cast<int>(g.id) / 16;

    // The runs of rows of one table, in order (a step of a prompt has one).
    for (uint32_t r0 = 0; r0 < count;) {
        uint32_t r1 = r0 + 1, run_blocks = blocks[r0];
        while (r1 < count && tables[r1] == tables[r0]) {
            run_blocks = max(run_blocks, blocks[r1]);
            r1++;
        }
        const uint32_t table = tables[r0], j1 = min(j0 + span, run_blocks);
        // The keys from `j` on into stage `s`.
        const auto stage = [&](uint32_t j, int s) {
#pragma unroll
            for (int i = 0; i < C * W / 8 / Q4_TILE_THREADS; i++) {
                const uint32_t idx = tid + i * Q4_TILE_THREADS;
                const uint32_t key = idx / (W / 8), c = 8 * (idx % (W / 8));
                const bool live = j + key < j1 && c < g.id;
                const uint8_t* from =
                    live ? q4_key_at(g, key_table, const_cast<uint8_t*>(key_pool), table, j + key) : key_pool;
                q4_tile_copy(keys[s] + q4_tile_index(key, c), from + (live ? 2 * c : 0), live);
            }
            asm volatile("cp.async.commit_group;");
        };
        if (j0 < j1) {
            stage(j0, 0);
        }
        for (uint32_t j = j0, s = 0; j < j1; j += C, s ^= 1) {
            if (j + C < j1) {
                stage(j + C, s ^ 1);
                asm volatile("cp.async.wait_group 1;");
            } else {
                asm volatile("cp.async.wait_group 0;");
            }
            __syncthreads();
            float acc[2][H][4] = {};
            for (int k = 0; k < steps; k++) {
                uint32_t b[2][2];
#pragma unroll
                for (int n = 0; n < 2; n++) {
                    q4_tile_load2(b[n], keys[s] + q4_tile_index(at_keys + 8 * n + (lane & 7), 16 * k + b_col));
                }
#pragma unroll
                for (int e = 0; e < H; e++) {
                    uint32_t a[4];
                    q4_tile_load4(a, queries[e] + q4_tile_index(a_row, 16 * k + a_col));
#pragma unroll
                    for (int n = 0; n < 2; n++) {
                        q4_tile_mma(acc[n][e], a, b[n]);
                    }
                }
            }
#pragma unroll
            for (int h = 0; h < 2; h++) {
                const uint32_t row = my_rows[h];
                const bool mine = row >= r0 && row < r1;
                float* out = scores + (static_cast<size_t>(first) + row) * score_stride;
#pragma unroll
                for (int n = 0; n < 2; n++) {
#pragma unroll
                    for (int i = 0; i < 2; i++) {
                        float score = 0.0f;
#pragma unroll
                        for (int e = 0; e < H; e++) {
                            score += q4_signed_part<WEIGHTED>(fmaxf(acc[n][e][2 * h + i], 0.0f), my_signs[h], e);
                        }
                        const uint32_t at = j + at_keys + 8 * n + 2 * (lane & 3) + i;
                        if (mine && at < blocks[row]) {
                            out[at] = score * my_factor[h];
                        }
                    }
                }
            }
            // The stage is read: the next copy may write it.
            __syncthreads();
        }
        r0 = r1;
    }
}

ARES_KERNEL __launch_bounds__(Q4_TILE_THREADS, 2)
    ares_q4_tile_scores(const Q4AttnRow* attn_rows, const float* u, const float* weights, const uint32_t* key_table,
                        const uint8_t* key_pool, float* scores, uint64_t cfg, uint32_t row0, uint32_t n_rows,
                        uint32_t score_stride, uint32_t span, uint32_t dense_limit) {
    q4_tile_scores<false>(attn_rows, u, weights, key_table, key_pool, scores, cfg, row0, n_rows, score_stride, span,
                          dense_limit);
}

ARES_KERNEL __launch_bounds__(Q4_TILE_THREADS, 2)
    ares_q4_tile_scores_weighted(const Q4AttnRow* attn_rows, const float* u, const float* weights,
                                 const uint32_t* key_table, const uint8_t* key_pool, float* scores, uint64_t cfg,
                                 uint32_t row0, uint32_t n_rows, uint32_t score_stride, uint32_t span,
                                 uint32_t dense_limit) {
    q4_tile_scores<true>(attn_rows, u, weights, key_table, key_pool, scores, cfg, row0, n_rows, score_stride, span,
                         dense_limit);
}

#endif  // !ARES_HIP && !ARES_TURING
