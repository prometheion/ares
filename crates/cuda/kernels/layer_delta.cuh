// The delta rule of the recurrent block over the rows of segments, and its
// commit: the gated delta rule (one update of the matrix a row), and the delta
// product of Mistral 5 Nano (three, with keys, values and betas of their own),
// which are the same code with U and DV.
//
// For a value head h with key head j = h mod n_k_heads (tiled), the matrix
// S_h of dv x d values stored as [m][i] (row m = value index, i = key index,
// contiguous), and for each row t of a segment:
//   decay = exp(g),  g = softplus(alpha + dt_bias[h]) * a[h]     (g <= 0)
//   for every update u in order, with its k and v and beta = sigmoid(beta_in):
//     sk[m] = sum_i S[m][i] k[i]                  (times decay in the first)
//     d[m]  = beta * (v[m] - sk[m])
//     S[m][i] = S[m][i] + k[i] d[m]               (S times decay in the first)
//   o[m]  = sum_i S[m][i] q[i] / sqrt(d)
// The keys of a row lie update by update, all heads of the first, then of the
// second, and behind them the values in the same order; so do the betas.
// The rows m of S are independent of each other: a thread group owns one row
// (LPR lanes, each holding d / LPR values of it in registers) and walks the
// rows of the segment in order; nothing is exchanged between groups except the
// inputs of the row (k, q, v, g, beta), which a block stages in shared memory
// TC rows at a time. A block owns RB rows of S of one head of one segment:
// the grid is (n_v_heads * dv / RB, n_segs). Segments of different lengths
// share a launch; a block of a short segment is done early.
//
// Window: reads the committed state of the segment's slot, writes the outputs,
// and writes the state only for direct segments (all rows certain to be
// accepted). Commit: replays the first `accepted` rows into the state without
// outputs, for the segments that are not direct. A direct segment of at least
// `chunk_min` rows ran its whole chunks of 16 rows on the tensor cores before
// (layer_delta_chunk.cuh): the window walks only the rows behind them.
//
// The state is f32 or f16 in memory (ST); the arithmetic is f32 either way.
// With f16 in memory the matrix is rounded to f16 after every row, in the
// registers too: a step of one row stores the rounded matrix and the next
// step loads it, and the rows of a window, a prompt or a commit must go on
// from the same values, or a row would depend on the step it was computed in.
#pragma once

#include "common.cuh"
#include "layer_math.cuh"
#include "layer_step.cuh"
#include "layer_delta_chunk.cuh"

static __device__ __forceinline__ float4 ares_delta_load4(const float* p) {
    return *reinterpret_cast<const float4*>(p);
}
static __device__ __forceinline__ float4 ares_delta_load4(const __half* p) {
    const uint2 raw = *reinterpret_cast<const uint2*>(p);
    const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
    const float2 b = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
    return make_float4(a.x, a.y, b.x, b.y);
}
static __device__ __forceinline__ void ares_delta_store4(float* p, float4 v) {
    *reinterpret_cast<float4*>(p) = v;
}
static __device__ __forceinline__ void ares_delta_store4(__half* p, float4 v) {
    const __half2 a = __floats2half2_rn(v.x, v.y);
    const __half2 b = __floats2half2_rn(v.z, v.w);
    uint2 raw;
    raw.x = *reinterpret_cast<const uint32_t*>(&a);
    raw.y = *reinterpret_cast<const uint32_t*>(&b);
    *reinterpret_cast<uint2*>(p) = raw;
}

// The values as the state holds them between two rows: themselves for f32,
// rounded to f16 for f16 (what a store and a load would give).
static __device__ __forceinline__ float4 ares_delta_held(const float*, float4 v) {
    return v;
}
static __device__ __forceinline__ float4 ares_delta_held(const __half*, float4 v) {
    const float2 a = __half22float2(__floats2half2_rn(v.x, v.y));
    const float2 b = __half22float2(__floats2half2_rn(v.z, v.w));
    return make_float4(a.x, a.y, b.x, b.y);
}

// One row of a segment on the values `s` that this lane holds of a row of S: the
// decay, the `U` updates one after the other, and with WINDOW the read with q,
// returned as the sum over the lanes of the row (0 without). `kt`, `vt` and `bt`
// are the row's keys, values and betas, update by update, and `r` the row of S
// inside the block.
template <int DK, int U, int LPR, int RB, bool WINDOW>
static __device__ __forceinline__ float ares_delta_row(float4 (&s)[DK / 4 / LPR], const float (&kt)[U][DK],
                                                       const float (&qt)[DK], const float (&vt)[U][RB],
                                                       const float (&bt)[U], float decay, uint32_t r, uint32_t sub) {
    constexpr int PER_LANE = DK / 4 / LPR;
    float o0 = 0.0f, o1 = 0.0f;
#pragma unroll
    for (int u = 0; u < U; u++) {
        const float4* k = reinterpret_cast<const float4*>(kt[u]);
        float sk0 = 0.0f, sk1 = 0.0f;
#pragma unroll
        for (int j = 0; j < PER_LANE; j++) {
            const float4 k4 = k[sub + LPR * j];
            sk0 = fmaf(s[j].x, k4.x, sk0);
            sk1 = fmaf(s[j].y, k4.y, sk1);
            sk0 = fmaf(s[j].z, k4.z, sk0);
            sk1 = fmaf(s[j].w, k4.w, sk1);
            ARES_HIP_ORDER(sk0)
            ARES_HIP_ORDER(sk1)
        }
        float sk = sk0 + sk1;
#pragma unroll
        for (int offset = LPR / 2; offset > 0; offset >>= 1) {
            sk += __shfl_xor_sync(0xffffffffu, sk, offset);
        }
        // The decay acts once, with the first update; the read comes once, with the last.
        const bool first = u == 0, read = WINDOW && u == U - 1;
        const float d = first ? bt[u] * (vt[u][r] - decay * sk) : bt[u] * (vt[u][r] - sk);
        const float4* q = reinterpret_cast<const float4*>(qt);
#pragma unroll
        for (int j = 0; j < PER_LANE; j++) {
            const float4 k4 = k[sub + LPR * j];
            const float4 q4 = read ? q[sub + LPR * j] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (first) {
                s[j].x = fmaf(decay, s[j].x, k4.x * d);
                s[j].y = fmaf(decay, s[j].y, k4.y * d);
                s[j].z = fmaf(decay, s[j].z, k4.z * d);
                s[j].w = fmaf(decay, s[j].w, k4.w * d);
            } else {
                s[j].x = fmaf(k4.x, d, s[j].x);
                s[j].y = fmaf(k4.y, d, s[j].y);
                s[j].z = fmaf(k4.z, d, s[j].z);
                s[j].w = fmaf(k4.w, d, s[j].w);
            }
            if (read) {
                o0 = fmaf(s[j].x, q4.x, o0);
                o1 = fmaf(s[j].y, q4.y, o1);
                o0 = fmaf(s[j].z, q4.z, o0);
                o1 = fmaf(s[j].w, q4.w, o1);
                ARES_HIP_ORDER(o0)
                ARES_HIP_ORDER(o1)
            }
        }
    }
    float o = o0 + o1;
    if (WINDOW) {
#pragma unroll
        for (int offset = LPR / 2; offset > 0; offset >>= 1) {
            o += __shfl_xor_sync(0xffffffffu, o, offset);
        }
    }
    return o;
}

// DK: width of a query and key head, DV: of a value head, U: updates of S a row
// of the segment makes, LPR: lanes per row of S, RB: rows of S per block, TC: rows
// of the segment staged at a time.
// WINDOW: true for the window kernel (outputs, state written only if direct),
// false for the commit (no outputs, deferred segments only).
// TREE: true for the window kernel that also walks the segments of draft trees
// (ARES_SEG_TREE), with branch states saved in the tree scratch. The tree walk
// keeps more values alive than the row walk: it is its own kernel, launched only
// for a step that has a tree segment, so that the kernels every chain step and
// every decode step runs keep their registers (and the blocks an SM holds).
template <int DK, int DV, int U, int LPR, int RB, int TC, typename ST, bool WINDOW, bool TREE>
static __device__ __forceinline__ void ares_delta_body(const AresStep* step, const float* q, const float* kv,
                                                       const float* alpha, const float* beta_in,
                                                       const float* dt_bias, const float* ssm_a, ST* state,
                                                       uint64_t slot_stride, float* out, uint32_t n_k_heads,
                                                       uint32_t n_v_heads, uint32_t chunk_min,
                                                       ST* tree_scratch, uint64_t tree_branch_stride) {
    constexpr int THREADS = RB * LPR;
    constexpr int CHUNKS = DK / 4;          // float4 chunks per row of S
    constexpr int PER_LANE = CHUNKS / LPR;  // chunks held by one lane
    static_assert(CHUNKS % LPR == 0, "a row of S must split evenly over its lanes");
    static_assert(32 % LPR == 0, "the lanes of a row must lie in one warp");
    static_assert(DV % RB == 0, "a block holds rows of one head");
    static_assert(!TREE || WINDOW, "only the window kernel walks trees");

    __shared__ __align__(16) float ks[TC][U][DK];
    __shared__ __align__(16) float qs[WINDOW ? TC : 1][DK];
    __shared__ float vs[TC][U][RB];
    __shared__ float os[WINDOW ? TC : 1][RB];
    __shared__ float decays[TC], betas[TC][U];
    __shared__ uint32_t tree_nodes[TREE ? TC : 1], tree_restore[TREE ? TC : 1], tree_save[TREE ? TC : 1];

    const AresSeg seg = ares_step_segs(step)[blockIdx.y];
    const bool direct = (seg.flags & ARES_SEG_DIRECT) != 0;
    uint32_t n_rows;
    if (WINDOW) {
        n_rows = seg.n_rows;
    } else {
        if (direct) {
            return;
        }
        n_rows = min(seg.accepted, seg.n_rows);
    }
    if (n_rows == 0) {
        return;
    }
    const bool write_state = !WINDOW || direct;
    // A direct segment of at least `chunk_min` rows ran its whole chunks in
    // layer_delta_chunk.cuh, which left the state after them: the walk takes
    // the rows behind them.
    uint32_t first = 0;
    if (WINDOW && direct && n_rows >= chunk_min && n_rows >= ARES_DELTA_CHUNK_ROWS) {
        first = n_rows / ARES_DELTA_CHUNK_ROWS * ARES_DELTA_CHUNK_ROWS;
        if (first == n_rows) {
            return;
        }
    }

    const uint32_t slices = DV / RB;
    const uint32_t h = blockIdx.x / slices;
    const uint32_t slice = blockIdx.x % slices;
    const uint32_t kh = h % n_k_heads;
    const uint32_t key_dim = n_k_heads * DK;
    const uint32_t value_dim = n_v_heads * DV;
    const uint32_t kv_stride = U * (key_dim + value_dim);
    const uint32_t tid = threadIdx.x;
    const uint32_t r = tid / LPR;   // the row of S inside the slice
    const uint32_t sub = tid % LPR;  // the lane inside the row

    ST* row_state = state + static_cast<size_t>(seg.slot) * slot_stride +
                    (static_cast<size_t>(h) * DV + static_cast<size_t>(slice) * RB + r) * DK;
    float4 s[PER_LANE];
#pragma unroll
    for (int j = 0; j < PER_LANE; j++) {
        s[j] = ares_delta_load4(row_state + 4 * (sub + LPR * j));
    }

    const float scale = rsqrtf(static_cast<float>(DK));
    const float dt = dt_bias[h], a = ssm_a[h];

    // Stages the inputs of `tc` rows of the step, `row_of(t)` being the number of row t.
    const auto stage = [&](uint32_t tc, auto row_of) {
        for (uint32_t idx = tid; idx < tc * CHUNKS; idx += THREADS) {
            const uint32_t t = idx / CHUNKS, c = idx % CHUNKS;
            const size_t row = row_of(t);
#pragma unroll
            for (int u = 0; u < U; u++) {
                reinterpret_cast<float4*>(ks[t][u])[c] =
                    *reinterpret_cast<const float4*>(kv + row * kv_stride + (u * n_k_heads + kh) * DK + 4 * c);
            }
            if (WINDOW) {
                reinterpret_cast<float4*>(qs[t])[c] =
                    *reinterpret_cast<const float4*>(q + row * key_dim + kh * DK + 4 * c);
            }
        }
        for (uint32_t idx = tid; idx < tc * RB; idx += THREADS) {
            const uint32_t t = idx / RB, m = idx % RB;
            const size_t row = row_of(t);
#pragma unroll
            for (int u = 0; u < U; u++) {
                vs[t][u][m] =
                    kv[row * kv_stride + U * key_dim + (u * n_v_heads + h) * DV + slice * RB + m];
            }
        }
        if (tid < tc) {
            const size_t row = row_of(tid);
            decays[tid] = expf(ares_softplus(alpha[row * n_v_heads + h] + dt) * a);
#pragma unroll
            for (int u = 0; u < U; u++) {
                betas[tid][u] = ares_sigmoid(beta_in[row * (U * n_v_heads) + u * n_v_heads + h]);
            }
        }
    };

    if (TREE && (seg.flags & ARES_SEG_TREE) != 0) {
        // A tree: walk the DFS schedule; the state follows the current path and
        // branch saves live in the tree scratch.
        const uint64_t within = (static_cast<uint64_t>(h) * DV +
                                 static_cast<uint64_t>(slice) * RB + r) * DK;
        auto tree_state_at = [&](uint32_t branch) -> ST* {
            return tree_scratch + static_cast<uint64_t>(branch) * tree_branch_stride + within;
        };
        for (uint32_t t0 = 0; t0 < n_rows; t0 += TC) {
            const uint32_t tc = min(static_cast<uint32_t>(TC), n_rows - t0);
            if (tid < tc) {
                const uint32_t word = ares_tree_step(step, seg.row0 + t0 + tid);
                tree_nodes[tid] = word & 0xffffu;
                tree_restore[tid] = (word >> 16) & 0xffu;
                tree_save[tid] = (word >> 24) & 0xffu;
            }
            __syncthreads();
            stage(tc, [&](uint32_t t) { return static_cast<size_t>(seg.row0) + tree_nodes[t]; });
            __syncthreads();
            for (uint32_t t = 0; t < tc; t++) {
                const uint32_t restore = ARES_WARP_UNIFORM(tree_restore[t]);
                if (restore > 0) {
                    ST* save = tree_state_at(restore - 1);
#pragma unroll
                    for (int j = 0; j < PER_LANE; j++) {
                        s[j] = ares_delta_load4(save + 4 * (sub + LPR * j));
                    }
                }
                const float o =
                    ares_delta_row<DK, U, LPR, RB, true>(s, ks[t], qs[t], vs[t], betas[t], decays[t], r, sub);
                if (sub == 0) {
                    os[t][r] = o * scale;
                }
#pragma unroll
                for (int j = 0; j < PER_LANE; j++) {
                    s[j] = ares_delta_held(row_state, s[j]);
                }
                const uint32_t save_slot = ARES_WARP_UNIFORM(tree_save[t]);
                if (save_slot > 0) {
                    ST* save = tree_state_at(save_slot - 1);
#pragma unroll
                    for (int j = 0; j < PER_LANE; j++) {
                        ares_delta_store4(save + 4 * (sub + LPR * j), s[j]);
                        ARES_HIP_ORDER(s[j].w)
                    }
                }
            }
            __syncthreads();
            for (uint32_t idx = tid; idx < tc * RB; idx += THREADS) {
                const uint32_t t = idx / RB, m = idx % RB;
                const size_t row = static_cast<size_t>(seg.row0) + tree_nodes[t];
                out[row * value_dim + h * DV + slice * RB + m] = os[t][m];
            }
            __syncthreads();
        }
        return;
    }

    for (uint32_t t0 = first; t0 < n_rows; t0 += TC) {
        const uint32_t tc = min(static_cast<uint32_t>(TC), n_rows - t0);
        // Stage the inputs of rows t0 .. t0 + tc - 1.
        const bool commit_tree = !WINDOW && (seg.flags & ARES_SEG_TREE) != 0;
        stage(tc, [&](uint32_t t) {
            return commit_tree ? static_cast<size_t>(ares_commit_row(step, seg, t0 + t))
                               : static_cast<size_t>(seg.row0) + t0 + t;
        });
        __syncthreads();

        for (uint32_t t = 0; t < tc; t++) {
            const float o = ares_delta_row<DK, U, LPR, RB, WINDOW>(s, ks[t], qs[WINDOW ? t : 0], vs[t], betas[t],
                                                                   decays[t], r, sub);
            if (WINDOW && sub == 0) {
                os[t][r] = o * scale;
            }
#pragma unroll
            for (int j = 0; j < PER_LANE; j++) {
                s[j] = ares_delta_held(row_state, s[j]);
            }
        }
        if (WINDOW) {
            __syncthreads();
            for (uint32_t idx = tid; idx < tc * RB; idx += THREADS) {
                const uint32_t t = idx / RB, m = idx % RB;
                out[(static_cast<size_t>(seg.row0) + t0 + t) * value_dim + h * DV + slice * RB + m] = os[t][m];
            }
        }
        __syncthreads();
    }

    if (write_state) {
#pragma unroll
        for (int j = 0; j < PER_LANE; j++) {
            ares_delta_store4(row_state + 4 * (sub + LPR * j), s[j]);
        }
    }
}

// One extern "C" kernel per (state type, window, tree window or commit); the shape
// template arguments are chosen here, the sizes of the model are arguments. The window
// kernel runs the segments that are chains; the tree window kernel runs those and the
// segments of draft trees, and is launched only for a step that has one.
#define ARES_DELTA_KERNELS(SUFFIX, DK, DV, U, LPR, RB, TC)                                                           \
    ARES_KERNEL ARES_HIP_THREADS((RB) * (LPR)) ares_delta_window_f32_##SUFFIX(const AresStep* step, const float* q, const float* kv,        \
                                               const float* alpha, const float* beta_in, const float* dt_bias, \
                                               const float* ssm_a, float* state, uint64_t slot_stride,       \
                                               float* out, uint32_t n_k_heads, uint32_t n_v_heads,             \
                                               uint32_t chunk_min) {                                         \
        ares_delta_body<DK, DV, U, LPR, RB, TC, float, true, false>(step, q, kv, alpha, beta_in, dt_bias, ssm_a,   \
                                                             state, slot_stride, out, n_k_heads, n_v_heads,  \
                                                             chunk_min, nullptr, 0);                         \
    }                                                                                                        \
    ARES_KERNEL ARES_HIP_THREADS((RB) * (LPR)) ares_delta_window_f16_##SUFFIX(const AresStep* step, const float* q, const float* kv,        \
                                               const float* alpha, const float* beta_in, const float* dt_bias, \
                                               const float* ssm_a, __half* state, uint64_t slot_stride,      \
                                               float* out, uint32_t n_k_heads, uint32_t n_v_heads,             \
                                               uint32_t chunk_min) {                                         \
        ares_delta_body<DK, DV, U, LPR, RB, TC, __half, true, false>(step, q, kv, alpha, beta_in, dt_bias, ssm_a,  \
                                                              state, slot_stride, out, n_k_heads, n_v_heads, \
                                                              chunk_min, nullptr, 0);                        \
    }                                                                                                        \
    ARES_KERNEL ARES_HIP_THREADS((RB) * (LPR)) ares_delta_tree_f32_##SUFFIX(const AresStep* step, const float* q, const float* kv,          \
                                             const float* alpha, const float* beta_in, const float* dt_bias, \
                                             const float* ssm_a, float* state, uint64_t slot_stride,         \
                                             float* out, uint32_t n_k_heads, uint32_t n_v_heads,             \
                                             uint32_t chunk_min, float* tree_scratch,                        \
                                             uint64_t tree_branch_stride) {                                  \
        ares_delta_body<DK, DV, U, LPR, RB, TC, float, true, true>(step, q, kv, alpha, beta_in, dt_bias, ssm_a,    \
                                                            state, slot_stride, out, n_k_heads, n_v_heads,   \
                                                            chunk_min, tree_scratch, tree_branch_stride);    \
    }                                                                                                        \
    ARES_KERNEL ARES_HIP_THREADS((RB) * (LPR)) ares_delta_tree_f16_##SUFFIX(const AresStep* step, const float* q, const float* kv,          \
                                             const float* alpha, const float* beta_in, const float* dt_bias, \
                                             const float* ssm_a, __half* state, uint64_t slot_stride,        \
                                             float* out, uint32_t n_k_heads, uint32_t n_v_heads,             \
                                             uint32_t chunk_min, __half* tree_scratch,                       \
                                             uint64_t tree_branch_stride) {                                  \
        ares_delta_body<DK, DV, U, LPR, RB, TC, __half, true, true>(step, q, kv, alpha, beta_in, dt_bias, ssm_a,   \
                                                             state, slot_stride, out, n_k_heads, n_v_heads,  \
                                                             chunk_min, tree_scratch, tree_branch_stride);   \
    }                                                                                                        \
    ARES_KERNEL ARES_HIP_THREADS((RB) * (LPR)) ares_delta_commit_f32_##SUFFIX(const AresStep* step, const float* kv, const float* alpha,    \
                                               const float* beta_in, const float* dt_bias,                   \
                                               const float* ssm_a, float* state, uint64_t slot_stride,       \
                                               uint32_t n_k_heads, uint32_t n_v_heads) {                      \
        ares_delta_body<DK, DV, U, LPR, RB, TC, float, false, false>(step, nullptr, kv, alpha, beta_in, dt_bias,   \
                                                              ssm_a, state, slot_stride, nullptr, n_k_heads, \
                                                              n_v_heads, 0xffffffffu, nullptr, 0);           \
    }                                                                                                        \
    ARES_KERNEL ARES_HIP_THREADS((RB) * (LPR)) ares_delta_commit_f16_##SUFFIX(const AresStep* step, const float* kv, const float* alpha,    \
                                               const float* beta_in, const float* dt_bias,                   \
                                               const float* ssm_a, __half* state, uint64_t slot_stride,      \
                                               uint32_t n_k_heads, uint32_t n_v_heads) {                      \
        ares_delta_body<DK, DV, U, LPR, RB, TC, __half, false, false>(step, nullptr, kv, alpha, beta_in, dt_bias,  \
                                                               ssm_a, state, slot_stride, nullptr,           \
                                                               n_k_heads, n_v_heads, 0xffffffffu, nullptr,   \
                                                               0);                                           \
    }
