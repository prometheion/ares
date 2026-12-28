// The indexer of qwen4exp's sparse attention (section 3.6 of
// docs/dev/studies/qwen4exp-architecture.md): the queries of the rows, the
// pooled keys of the blocks a step completes, the raw keys a sequence carries
// for its unfinished block, and the scores of the blocks a row sees.
//
// Where things lie on the device:
//
//   pooled keys   a key pool per attention layer. A slot holds the keys of the
//                 128 / B blocks of one entry of 128 cells, ID values each, as
//                 f32 or f16 (the format of the pool). The slot of an entry is
//                 key_table[table + cell / 128]: a u32 array parallel to the
//                 attention tables (attn_layout.cuh), same index, because an
//                 attention entry changes its pool and slot when it is
//                 converted and the keys stay where they are.
//   carried state per sequence slot and layer, `carry_stride` f32 values:
//                 [B - 1][ID] the raw keys of the cells of the unfinished block
//                 in cell order, then rot / 2 (cos, sin) pairs: the rotation of
//                 that block's first cell. Read by the window, written by the
//                 commit only.
//   rows          the cell and the table of a row come from the attention
//                 plan's row array (AttnRow: table, pos), which the K/V append
//                 reads too; the cell of a segment's first row is the `pos` of
//                 its first row and the rows of a segment are consecutive cells.
//
// The configuration word of the kernels: bits 0-15 ID, 16-23 IH (query heads),
// 24-31 B (cells per block), 32-47 rot (rotated values of a head), 48-51 the
// format of the key pool (0 f32, 1 f16), 52 the norm of queries and keys
// (0 RMS with a weight, 1 a layer norm with a weight and a bias).
#pragma once

#include "common.cuh"
#include "layer_step.cuh"

// The first 16 bytes of this are AttnRow of attn_layout.cuh.
struct Q4AttnRow {
    uint32_t table;  // index of the first entry of the row's sequence in the tables
    uint32_t pos;    // the cell the row writes
    uint32_t slot_base;
    uint32_t n_slots;
};

#define Q4_ENTRY_CELLS 128u
#define Q4_MAX_ID 256u
#define Q4_KEY_F16 1u

struct Q4Geo {
    uint32_t id, ih, block, rot, fmt;
    bool layer_norm;
    uint32_t bpe;       // blocks per entry
    size_t key_bytes;   // bytes of one pooled key in the pool
    size_t slot_bytes;  // bytes of a slot of the pool
};

static __device__ __forceinline__ Q4Geo q4_geo(uint64_t cfg) {
    Q4Geo g;
    g.id = static_cast<uint32_t>(cfg & 0xffffu);
    g.ih = static_cast<uint32_t>((cfg >> 16) & 0xffu);
    g.block = static_cast<uint32_t>((cfg >> 24) & 0xffu);
    g.rot = static_cast<uint32_t>((cfg >> 32) & 0xffffu);
    g.fmt = static_cast<uint32_t>((cfg >> 48) & 0xfu);
    g.layer_norm = ((cfg >> 52) & 1u) != 0;
    g.bpe = Q4_ENTRY_CELLS / g.block;
    g.key_bytes = static_cast<size_t>(g.id) * (g.fmt == Q4_KEY_F16 ? 2 : 4);
    g.slot_bytes = g.key_bytes * g.bpe;
    return g;
}

// The pooled key of block j of the sequence whose table starts at `table`.
static __device__ __forceinline__ uint8_t* q4_key_at(const Q4Geo& g, const uint32_t* key_table, uint8_t* key_pool,
                                                      uint32_t table, uint32_t j) {
    const uint32_t slot = key_table[table + j / g.bpe];
    return key_pool + static_cast<size_t>(slot) * g.slot_bytes + static_cast<size_t>(j % g.bpe) * g.key_bytes;
}

// The rotation of a normed head staged in shared memory: element i of the
// result. Pair p < rot / 2 is (x[p], x[p + rot / 2]).
static __device__ __forceinline__ float q4_rotated(const float* x, const float2* tab, uint32_t i, uint32_t half) {
    if (i < half) {
        const float2 cs = tab[i];
        return x[i] * cs.x - x[i + half] * cs.y;
    }
    if (i < 2 * half) {
        const float2 cs = tab[i - half];
        return x[i - half] * cs.y + x[i] * cs.x;
    }
    return x[i];
}

// The norm of the ID values a warp staged in shared memory, in place: x / rms(x) * w, or with
// `layer_norm` (x - mean) / sqrt(variance + eps) * w + b, whose ID biases lie behind the ID
// weights. The mean is taken of the values less the first one, so that a key far from zero keeps
// the digits of its spread (as ares_layer_norm_f32), and a constant key is its bias exactly.
static __device__ __forceinline__ void q4_head_norm(float* x, const Q4Geo& g, uint32_t lane, const float* weight,
                                                    float eps) {
    if (g.layer_norm) {
        __syncwarp();
        const float shift = x[0];
        float sum = 0.0f;
        for (uint32_t i = lane; i < g.id; i += 32) {
            sum += x[i] - shift;
        }
        const float mean = ares_warp_sum(sum) / static_cast<float>(g.id);  // less the shift
        for (uint32_t i = lane; i < g.id; i += 32) {
            x[i] = (x[i] - shift) - mean;
        }
    }
    float ssq = 0.0f;
    for (uint32_t i = lane; i < g.id; i += 32) {
        ssq = fmaf(x[i], x[i], ssq);
    }
    ssq = ares_warp_sum(ssq);
    const float scale = rsqrtf(ssq / static_cast<float>(g.id) + eps);
    for (uint32_t i = lane; i < g.id; i += 32) {
        x[i] = x[i] * scale * weight[i];
    }
    if (g.layer_norm) {
        for (uint32_t i = lane; i < g.id; i += 32) {
            x[i] += weight[g.id + i];
        }
    }
    __syncwarp();
}

// The indexer of one attention layer for the rows of a step, one warp per item (rms: the norm of
// q4_head_norm):
//
//   items [0, n_rows * IH): a query head. u[row][e] = rope(rms(iq[row][e]) * q_norm, row).
//   None with a null `iq`: the queries are finished, or no row reads.
//   then n_segs * max_new_blocks items: block b of the blocks segment s
//   completes. With c0 the cell of the segment's first row, block j = c0 / B + b
//   is complete inside the window when j < (c0 + n_rows) / B, and its key is
//       P[j] = rope(rms(mean of the raw keys of cells B j .. B j + B - 1) * k_norm, cell B j)
//   with the raw keys of cells before c0 from the carried state and the others
//   from `raw` ([row][ID]), rotated by the step's rotary table when the block
//   begins inside the window and by the carried rotation otherwise. The key is
//   written into the key pool, also for a segment whose rows may be rejected:
//   a key is read only by rows that see its whole block, and a block that is
//   cut by a rejection is completed and written again later. A replay
//   (ARES_SEG_REPLAY) writes no key: its blocks are cached.
//
// Nothing of the carried state is written. `rope` is the table of
// ares_rope_table ([row][rot / 2] pairs of cos, sin). ID is at most 256.
ARES_KERNEL ares_q4_indexer_window(const AresStep* step, const Q4AttnRow* attn_rows, const float* iq,
                                   const float* raw, const float* q_norm, const float* k_norm, const float2* rope,
                                   float* u_out, const float* carry, uint64_t carry_stride,
                                   const uint32_t* key_table, uint8_t* key_pool, uint64_t cfg, float eps,
                                   uint32_t max_new_blocks) {
    __shared__ float stage[8][Q4_MAX_ID];
    const Q4Geo g = q4_geo(cfg);
    const uint32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const size_t item = static_cast<size_t>(blockIdx.x) * (blockDim.x >> 5) + warp;
    const size_t n_query = iq != nullptr ? static_cast<size_t>(step->n_rows) * g.ih : 0;
    const uint32_t half = g.rot >> 1;
    float* x = stage[warp];

    if (item < n_query) {
        const size_t row = item / g.ih;
        const float* src = iq + item * g.id;
        for (uint32_t i = lane; i < g.id; i += 32) {
            x[i] = src[i];
        }
        q4_head_norm(x, g, lane, q_norm, eps);
        const float2* tab = rope + row * half;
        float* dst = u_out + item * g.id;
        for (uint32_t i = lane; i < g.id; i += 32) {
            dst[i] = q4_rotated(x, tab, i, half);
        }
        return;
    }

    const size_t pool_item = item - n_query;
    const uint32_t s = static_cast<uint32_t>(pool_item / max_new_blocks);
    const uint32_t b = static_cast<uint32_t>(pool_item % max_new_blocks);
    if (s >= step->n_segs) {
        return;
    }
    const AresSeg seg = ares_step_segs(step)[s];
    // A replay's blocks are in the key pool already, which other sequences read.
    if (seg.n_rows == 0 || (seg.flags & ARES_SEG_REPLAY) != 0) {
        return;
    }
    const bool tree = (seg.flags & ARES_SEG_TREE) != 0;
    const bool commit = (seg.flags & ARES_SEG_COMMIT) != 0;
    // A tree's rows pool nothing in the step that verifies them (their cells
    // are temporary); the commit pools the accepted path at its canonical cells.
    if (tree != commit) {
        return;
    }
    const Q4AttnRow first_row = attn_rows[seg.row0];
    const uint32_t c0 = tree ? (uint32_t)seg.pos0 : first_row.pos;
    const uint32_t n = tree ? min(seg.accepted, seg.n_rows) : seg.n_rows;
    const uint32_t j = c0 / g.block + b;
    if (j >= (c0 + n) / g.block) {
        return;
    }
    const uint32_t first = j * g.block;  // the block's first cell
    const float* carried = carry + static_cast<size_t>(seg.slot) * carry_stride;
    const uint32_t carried_first = (c0 / g.block) * g.block;
    for (uint32_t i = lane; i < g.id; i += 32) {
        float sum = 0.0f;
        for (uint32_t m = 0; m < g.block; m++) {
            const uint32_t cell = first + m;
            sum += cell < c0
                       ? carried[static_cast<size_t>(cell - carried_first) * g.id + i]
                       : raw[static_cast<size_t>(ares_commit_row(step, seg, cell - c0)) * g.id + i];
        }
        x[i] = sum / static_cast<float>(g.block);
    }
    q4_head_norm(x, g, lane, k_norm, eps);
    const float2* tab =
        first >= c0
            ? rope + static_cast<size_t>(ares_commit_row(step, seg, first - c0)) * half
            : reinterpret_cast<const float2*>(carried + static_cast<size_t>(g.block - 1) * g.id);
    uint8_t* dst = q4_key_at(g, key_table, key_pool, first_row.table, j);
    for (uint32_t i = lane; i < g.id; i += 32) {
        const float v = q4_rotated(x, tab, i, half);
        if (g.fmt == Q4_KEY_F16) {
            reinterpret_cast<__half*>(dst)[i] = __float2half_rn(v);
        } else {
            reinterpret_cast<float*>(dst)[i] = v;
        }
    }
}

// The commit of the carried indexer state of one attention layer: after the
// first m rows of a segment (m = accepted, or all rows of a direct segment)
// the sequence has e = c0 + m cells, and it carries the raw keys of the cells
// B * floor(e / B) .. e - 1 and the rotation of the first of them. Cells of
// that block from before the window are already in place (the block was
// unfinished then too), so only the window's rows are written, and the
// rotation when the block begins inside the window.
//   which = 0: the segments that are not direct; 1: the direct ones; 2: both.
// One block per segment, one thread per value. Not launched for blocks of one cell (B = 1): none
// is ever unfinished, and nothing is carried.
ARES_KERNEL ares_q4_indexer_commit(const AresStep* step, const Q4AttnRow* attn_rows, const float* raw,
                                   const float2* rope, float* carry, uint64_t carry_stride, uint64_t cfg,
                                   uint32_t which) {
    const Q4Geo g = q4_geo(cfg);
    const AresSeg seg = ares_step_segs(step)[blockIdx.x];
    const bool direct = (seg.flags & ARES_SEG_DIRECT) != 0;
    if ((which == 0 && direct) || (which == 1 && !direct)) {
        return;
    }
    const uint32_t m = direct ? seg.n_rows : min(seg.accepted, seg.n_rows);
    if (m == 0) {
        return;
    }
    const uint32_t c0 = (seg.flags & ARES_SEG_TREE) ? (uint32_t)seg.pos0 : attn_rows[seg.row0].pos;
    const uint32_t end = c0 + m;
    const uint32_t first = (end / g.block) * g.block;
    float* carried = carry + static_cast<size_t>(seg.slot) * carry_stride;
    for (uint32_t cell = max(first, c0); cell < end; cell++) {
        const float* src =
            raw + static_cast<size_t>(ares_commit_row(step, seg, cell - c0)) * g.id;
        float* dst = carried + static_cast<size_t>(cell - first) * g.id;
        for (uint32_t i = threadIdx.x; i < g.id; i += blockDim.x) {
            dst[i] = src[i];
        }
    }
    if (first >= c0 && first < end) {
        const uint32_t half = g.rot >> 1;
        const float2* src =
            rope + static_cast<size_t>(ares_commit_row(step, seg, first - c0)) * half;
        float2* dst = reinterpret_cast<float2*>(carried + static_cast<size_t>(g.block - 1) * g.id);
        for (uint32_t p = threadIdx.x; p < half; p += blockDim.x) {
            dst[p] = src[p];
        }
    }
}

// The scores of the blocks the rows of a launch see:
//   score[row][j] = sum_e max(0, u[row][e] . P[j])       for j < floor(n / B), n = pos + 1
// for the rows row0 .. row0 + n_rows - 1 of the step that see more than `dense_limit` cells (the
// others attend to everything and score nothing). Keys are read from the key pool in its format.
// `scores` gets `score_stride` f32 per row of the launch.
//
// A thread block takes `span` consecutive blocks of a group of up to `group` consecutive rows
// (grid.y is the group). The rows of a group that share a sequence (the same table: a draft
// window's rows, a prompt's) are scored together, so that each key is read once for all of
// them and not once per row: the idea of Strata's block_scores_multi_kernel
// (https://github.com/Niko1221/Strata, engine/src/kernels/cuda/qsa_select.cu at
// 117c554a849ee34b46be7055de552d32fb1aa2b1, MIT; THIRD-PARTY-NOTICES), in Ares's grid of spans.
// Until 2026-12-13 a grid row was one query row, and a window of R rows read the keys R times.
//
// A warp computes one block at a time: lane l holds the values l, l + 32, ... of the key and of
// the query heads, so a key is one coalesced read per 32 values. Each head's dot product is the
// lane's chain of fused multiply-adds over its values, then the sum over the lanes in the order of
// ares_warp_sum, then the rectified sums over the heads in head order: the bits of the kernel
// before, which summed one head at a time. Here the warp sums of 16 dot products at once
// (q4_warp_sums) take 16 shuffles where 16 of ares_warp_sum take 80.
//
// WEIGHTED: the rows have a weight for each head, weights[row][e], which may be negative:
//   score[row][j] = sum_e w[row][e] * max(0, u[row][e] . P[j])
// w * max(0, u . P) is the sign of w times max(0, (|w| u) . P), so the size of a weight goes into
// the queries where they are loaded, and the walk over the keys flips the signs of some parts. It
// is a form of its own (ares_q4_block_scores*_weighted) and not a weight of 1.0 for a model
// without weights: that gave the same bits, but the four weights took registers from the queries,
// and four rows took 1.7 times as long (docs/dev/architecture/indexer.md).
#define Q4_SCORE_MAX_IH 4
#define Q4_SCORE_LANE_VALUES 4
// The rows of a group of ares_q4_block_scores: their queries are in registers (4 x 4 x 4 a lane).
// ares_q4_block_scores_row takes one row a thread block, for a step of one row.
#define Q4_SCORE_ROWS 4

// The warp sums of V values every lane holds (V = 4 or 16), each the sum ares_warp_sum gives
// (the same lanes added in the same pairs and order): lane l gets the sum of v[(l >> S) & (V - 1)],
// S = 3 for 4 values, 1 for 16. In the butterfly's first steps a lane passes half of its values to
// its partner and keeps the other half, of which the partner sends it its own: the pairs of
// ares_warp_sum, with fewer values to move at each step. `v` is used up.
template <int V, int HALF, int OFFSET>
static __device__ __forceinline__ void q4_warp_halve(float (&v)[V], uint32_t lane) {
    const bool upper = (lane & static_cast<uint32_t>(OFFSET)) != 0;
#pragma unroll
    for (int k = 0; k < HALF; k++) {
        const float send = upper ? v[k] : v[k + HALF];
        const float keep = upper ? v[k + HALF] : v[k];
        v[k] = keep + __shfl_xor_sync(0xffffffffu, send, OFFSET);
    }
}

template <int V>
static __device__ __forceinline__ float q4_warp_sums(float (&v)[V], uint32_t lane) {
    static_assert(V == 4 || V == 16, "4 or 16 values");
    if constexpr (V == 16) {
        q4_warp_halve<V, 8, 16>(v, lane);
        q4_warp_halve<V, 4, 8>(v, lane);
        q4_warp_halve<V, 2, 4>(v, lane);
        q4_warp_halve<V, 1, 2>(v, lane);
        return v[0] + __shfl_xor_sync(0xffffffffu, v[0], 1);
    } else {
        q4_warp_halve<V, 2, 16>(v, lane);
        q4_warp_halve<V, 1, 8>(v, lane);
        float x = v[0];
        x += __shfl_xor_sync(0xffffffffu, x, 4);
        x += __shfl_xor_sync(0xffffffffu, x, 2);
        x += __shfl_xor_sync(0xffffffffu, x, 1);
        return x;
    }
}

// The group of rows of a thread block: the tables and the blocks to score of its rows (0 for a row
// within the dense limit or past the launch), in shared memory, and how many rows it has.
static __device__ __forceinline__ uint32_t q4_score_group(const Q4AttnRow* attn_rows, uint32_t row0, uint32_t n_rows,
                                                          uint32_t group, uint32_t block, uint32_t dense_limit,
                                                          uint32_t* tables, uint32_t* blocks) {
    const uint32_t first = blockIdx.y * group;
    const uint32_t count = min(group, n_rows - first);
    if (threadIdx.x < group) {
        uint32_t table = 0, nb = 0;
        if (threadIdx.x < count) {
            const Q4AttnRow r = attn_rows[row0 + first + threadIdx.x];
            const uint32_t n = r.pos + 1;
            table = r.table;
            nb = n > dense_limit ? n / block : 0;
        }
        tables[threadIdx.x] = table;
        blocks[threadIdx.x] = nb;
    }
    __syncthreads();
    return count;
}

// `part` with its sign turned round where the head's bit is set (bit 31 - e of `negative`).
template <bool WEIGHTED>
static __device__ __forceinline__ float q4_signed_part(float part, uint32_t negative, int e) {
    return WEIGHTED ? __uint_as_float(__float_as_uint(part) ^ ((negative << e) & 0x80000000u)) : part;
}

template <int ROWS, bool WEIGHTED>
static __device__ __forceinline__ void q4_block_scores(const Q4AttnRow* attn_rows, const float* u,
                                                       const float* weights, const uint32_t* key_table,
                                                       const uint8_t* key_pool, float* scores, uint64_t cfg,
                                                       uint32_t row0, uint32_t n_rows, uint32_t score_stride,
                                                       uint32_t span, uint32_t dense_limit) {
    constexpr int V = ROWS * Q4_SCORE_MAX_IH;  // the dot products of a key
    constexpr uint32_t S = V == 16 ? 1 : 3;     // lane (q * 4 + e) << S holds row q's head e
    __shared__ uint32_t tables[ROWS], blocks[ROWS];
    const Q4Geo g = q4_geo(cfg);
    const uint32_t count = q4_score_group(attn_rows, row0, n_rows, ROWS, g.block, dense_limit, tables, blocks);
    const uint32_t first = blockIdx.y * ROWS;
    const uint32_t j0 = blockIdx.x * span;
    const uint32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31, warps = blockDim.x >> 5;
    const uint32_t lane_values = g.id >> 5;

    float uu[ROWS][Q4_SCORE_MAX_IH][Q4_SCORE_LANE_VALUES];
#pragma unroll
    for (int q = 0; q < ROWS; q++) {
        const float* ur = u + (static_cast<size_t>(row0) + first + q) * g.ih * g.id;
#pragma unroll
        for (int e = 0; e < Q4_SCORE_MAX_IH; e++) {
#pragma unroll
            for (int k = 0; k < Q4_SCORE_LANE_VALUES; k++) {
                uu[q][e][k] = (q < count && e < g.ih && k < lane_values)
                                  ? ur[static_cast<size_t>(e) * g.id + k * 32 + lane]
                                  : 0.0f;
            }
        }
    }
    // Lane (4 q + e) << S holds the sum of row q's head e after q4_warp_sums; lane 4 q << S
    // writes row q.
    const uint32_t my_row = lane >> (S + 2);
    float* out = scores + (static_cast<size_t>(first) + my_row) * score_stride;
    uint32_t negative = 0;  // the heads of my_row with a weight below 0
    if constexpr (WEIGHTED) {
#pragma unroll
        for (int q = 0; q < ROWS; q++) {
            const float* wr = weights + (static_cast<size_t>(row0) + first + q) * g.ih;
#pragma unroll
            for (int e = 0; e < Q4_SCORE_MAX_IH; e++) {
                const float w = q < count && e < g.ih ? wr[e] : 0.0f;
                if (q == my_row && w < 0.0f) {
                    negative |= 0x80000000u >> e;
                }
#pragma unroll
                for (int k = 0; k < Q4_SCORE_LANE_VALUES; k++) {
                    uu[q][e][k] *= fabsf(w);
                }
            }
        }
    }
    // The runs of rows of one table, in order.
    for (uint32_t r0 = 0; r0 < count;) {
        uint32_t r1 = r0 + 1, run_blocks = blocks[r0];
        while (r1 < count && tables[r1] == tables[r0]) {
            run_blocks = max(run_blocks, blocks[r1]);
            r1++;
        }
        const uint32_t table = tables[r0];
        const uint32_t my_blocks = (my_row >= r0 && my_row < r1) ? blocks[my_row] : 0u;
        const uint32_t j1 = min(j0 + span, run_blocks);
        // A group's kernel reads two keys a turn of the warp, both before either is scored: its
        // rows' queries take most of a thread's registers, so a multiprocessor holds few of its
        // warps, and with one key in flight a warp four rows read f32 keys 6 to 12 % slower
        // (RTX 4070, #333). One row alone keeps one key a turn (two read its f16 keys 8 %
        // slower). Each key's sums are as with one.
        constexpr int T = ROWS > 1 ? 2 : 1;
        for (uint32_t j = j0 + warp; j < j1; j += T * warps) {
            uint32_t jj[T];
            float p[T][Q4_SCORE_LANE_VALUES];
#pragma unroll
            for (int t = 0; t < T; t++) {
                jj[t] = j + t * warps;
            }
#pragma unroll
            for (int t = 0; t < T; t++) {
                const bool real = jj[t] < j1;
                const uint8_t* key =
                    real ? q4_key_at(g, key_table, const_cast<uint8_t*>(key_pool), table, jj[t]) : nullptr;
#pragma unroll
                for (int k = 0; k < Q4_SCORE_LANE_VALUES; k++) {
                    p[t][k] = 0.0f;
                    if (real && k < lane_values) {
                        p[t][k] = g.fmt == Q4_KEY_F16
                                      ? __half2float(reinterpret_cast<const __half*>(key)[k * 32 + lane])
                                      : reinterpret_cast<const float*>(key)[k * 32 + lane];
                    }
                }
            }
#pragma unroll
            for (int t = 0; t < T; t++) {
                if (jj[t] >= j1) {
                    break;
                }
                float dots[V];
#pragma unroll
                for (int q = 0; q < ROWS; q++) {
#pragma unroll
                    for (int e = 0; e < Q4_SCORE_MAX_IH; e++) {
                        float dot = 0.0f;
#pragma unroll
                        for (int k = 0; k < Q4_SCORE_LANE_VALUES; k++) {
                            dot = fmaf(uu[q][e][k], p[t][k], dot);
                        }
                        dots[q * Q4_SCORE_MAX_IH + e] = dot;
                    }
                }
                const float sum = q4_warp_sums<V>(dots, lane);
                float score = 0.0f;
#pragma unroll
                for (int e = 0; e < Q4_SCORE_MAX_IH; e++) {
                    const uint32_t from = (lane & (31u ^ ((4u << S) - 1u))) | (static_cast<uint32_t>(e) << S);
                    const float head = __shfl_sync(0xffffffffu, sum, from);
                    if (e < g.ih) {
                        score += q4_signed_part<WEIGHTED>(fmaxf(head, 0.0f), negative, e);
                    }
                }
                if ((lane & ((4u << S) - 1u)) == 0 && jj[t] < my_blocks) {
                    out[jj[t]] = score;
                }
            }
        }
        r0 = r1;
    }
}

// `weights` is read by the weighted forms alone; the others get null.
ARES_KERNEL __launch_bounds__(256)
    ares_q4_block_scores(const Q4AttnRow* attn_rows, const float* u, const float* weights, const uint32_t* key_table,
                         const uint8_t* key_pool, float* scores, uint64_t cfg, uint32_t row0, uint32_t n_rows,
                         uint32_t score_stride, uint32_t span, uint32_t dense_limit) {
    q4_block_scores<Q4_SCORE_ROWS, false>(attn_rows, u, weights, key_table, key_pool, scores, cfg, row0, n_rows,
                                         score_stride, span, dense_limit);
}

ARES_KERNEL __launch_bounds__(256)
    ares_q4_block_scores_row(const Q4AttnRow* attn_rows, const float* u, const float* weights,
                             const uint32_t* key_table, const uint8_t* key_pool, float* scores,
                             uint64_t cfg, uint32_t row0, uint32_t n_rows, uint32_t score_stride,
                             uint32_t span, uint32_t dense_limit) {
    q4_block_scores<1, false>(attn_rows, u, weights, key_table, key_pool, scores, cfg, row0, n_rows, score_stride,
                              span, dense_limit);
}

ARES_KERNEL __launch_bounds__(256)
    ares_q4_block_scores_weighted(const Q4AttnRow* attn_rows, const float* u, const float* weights,
                                  const uint32_t* key_table, const uint8_t* key_pool, float* scores,
                                  uint64_t cfg, uint32_t row0, uint32_t n_rows, uint32_t score_stride,
                                  uint32_t span, uint32_t dense_limit) {
    q4_block_scores<Q4_SCORE_ROWS, true>(attn_rows, u, weights, key_table, key_pool, scores, cfg, row0, n_rows,
                                        score_stride, span, dense_limit);
}

ARES_KERNEL __launch_bounds__(256)
    ares_q4_block_scores_row_weighted(const Q4AttnRow* attn_rows, const float* u, const float* weights,
                                      const uint32_t* key_table, const uint8_t* key_pool, float* scores,
                                      uint64_t cfg, uint32_t row0, uint32_t n_rows, uint32_t score_stride,
                                      uint32_t span, uint32_t dense_limit) {
    q4_block_scores<1, true>(attn_rows, u, weights, key_table, key_pool, scores, cfg, row0, n_rows, score_stride,
                             span, dense_limit);
}

// ares_q4_block_scores for wider shapes (more than 4 query heads, or keys of more than 128
// values; ID <= 256): the queries of a group's rows are staged in dynamic shared memory (`group`
// rows of IH * ID f32, which the launch sizes), a lane holds its values of the key, and each row
// is scored in turn from it. The heads go 16 at a time through q4_warp_sums; each head's dot
// product and the sum over the heads are those of the register kernel, in the same order.
#define Q4_WIDE_LANE_VALUES (Q4_MAX_ID / 32)
#define Q4_WIDE_HEADS 16
#define Q4_WIDE_MAX_ROWS 4

template <bool WEIGHTED>
static __device__ __forceinline__ void q4_block_scores_wide(const Q4AttnRow* attn_rows, const float* u,
                                                            const float* weights, const uint32_t* key_table,
                                                            const uint8_t* key_pool, float* scores, uint64_t cfg,
                                                            uint32_t row0, uint32_t n_rows, uint32_t score_stride,
                                                            uint32_t span, uint32_t dense_limit, uint32_t group) {
    extern __shared__ float uu[];
    __shared__ uint32_t tables[Q4_WIDE_MAX_ROWS], blocks[Q4_WIDE_MAX_ROWS];
    // The signs of a row's weights, 16 heads a word from bit 31 down (a shape has at most 255).
    __shared__ uint32_t negative[WEIGHTED ? Q4_WIDE_MAX_ROWS : 1][WEIGHTED ? 256 / Q4_WIDE_HEADS : 1];
    const Q4Geo g = q4_geo(cfg);
    const uint32_t count = q4_score_group(attn_rows, row0, n_rows, group, g.block, dense_limit, tables, blocks);
    const uint32_t first = blockIdx.y * group;
    const uint32_t j0 = blockIdx.x * span;
    const uint32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31, warps = blockDim.x >> 5;
    const uint32_t lane_values = g.id >> 5;
    const uint32_t row_values = g.ih * g.id;

    const float* ur = u + (static_cast<size_t>(row0) + first) * row_values;
    for (uint32_t i = threadIdx.x; i < count * row_values; i += blockDim.x) {
        uu[i] = ur[i];
        if constexpr (WEIGHTED) {
            uu[i] *= fabsf(weights[(static_cast<size_t>(row0) + first) * g.ih + i / g.id]);
        }
    }
    if constexpr (WEIGHTED) {
        const uint32_t words = (g.ih + Q4_WIDE_HEADS - 1) / Q4_WIDE_HEADS;
        for (uint32_t i = threadIdx.x; i < count * words; i += blockDim.x) {
            const uint32_t q = i / words, e0 = i % words * Q4_WIDE_HEADS;
            const float* wr = weights + (static_cast<size_t>(row0) + first + q) * g.ih;
            uint32_t bits = 0;
            for (uint32_t c = 0; c < Q4_WIDE_HEADS && e0 + c < g.ih; c++) {
                bits |= wr[e0 + c] < 0.0f ? 0x80000000u >> c : 0u;
            }
            negative[q][e0 / Q4_WIDE_HEADS] = bits;
        }
    }
    __syncthreads();
    for (uint32_t r0 = 0; r0 < count;) {
        uint32_t r1 = r0 + 1, run_blocks = blocks[r0];
        while (r1 < count && tables[r1] == tables[r0]) {
            run_blocks = max(run_blocks, blocks[r1]);
            r1++;
        }
        const uint32_t table = tables[r0];
        const uint32_t j1 = min(j0 + span, run_blocks);
        for (uint32_t j = j0 + warp; j < j1; j += warps) {
            const uint8_t* key = q4_key_at(g, key_table, const_cast<uint8_t*>(key_pool), table, j);
            float p[Q4_WIDE_LANE_VALUES];
#pragma unroll
            for (int k = 0; k < Q4_WIDE_LANE_VALUES; k++) {
                p[k] = 0.0f;
                if (k < lane_values) {
                    p[k] = g.fmt == Q4_KEY_F16 ? __half2float(reinterpret_cast<const __half*>(key)[k * 32 + lane])
                                               : reinterpret_cast<const float*>(key)[k * 32 + lane];
                }
            }
            for (uint32_t q = r0; q < r1; q++) {
                if (j >= blocks[q]) {
                    continue;
                }
                const float* uq = uu + static_cast<size_t>(q) * row_values + lane;
                float score = 0.0f;
                for (uint32_t e0 = 0; e0 < g.ih; e0 += Q4_WIDE_HEADS) {
                    float dots[Q4_WIDE_HEADS];
#pragma unroll
                    for (int c = 0; c < Q4_WIDE_HEADS; c++) {
                        float dot = 0.0f;
                        if (e0 + c < g.ih) {
                            const float* ue = uq + static_cast<size_t>(e0 + c) * g.id;
#pragma unroll
                            for (int k = 0; k < Q4_WIDE_LANE_VALUES; k++) {
                                if (k < lane_values) {
                                    dot = fmaf(ue[k * 32], p[k], dot);
                                }
                            }
                        }
                        dots[c] = dot;
                    }
                    const float sum = q4_warp_sums<Q4_WIDE_HEADS>(dots, lane);
                    const uint32_t signs = WEIGHTED ? negative[q][e0 / Q4_WIDE_HEADS] : 0u;
#pragma unroll
                    for (int c = 0; c < Q4_WIDE_HEADS; c++) {
                        const float head = __shfl_sync(0xffffffffu, sum, 2 * c);
                        if (e0 + c < g.ih) {
                            score += q4_signed_part<WEIGHTED>(fmaxf(head, 0.0f), signs, c);
                        }
                    }
                }
                if (lane == 0) {
                    scores[(static_cast<size_t>(first) + q) * score_stride + j] = score;
                }
            }
        }
        r0 = r1;
    }
}

ARES_KERNEL __launch_bounds__(256)
    ares_q4_block_scores_wide(const Q4AttnRow* attn_rows, const float* u, const float* weights,
                              const uint32_t* key_table, const uint8_t* key_pool, float* scores, uint64_t cfg,
                              uint32_t row0, uint32_t n_rows, uint32_t score_stride, uint32_t span,
                              uint32_t dense_limit, uint32_t group) {
    q4_block_scores_wide<false>(attn_rows, u, weights, key_table, key_pool, scores, cfg, row0, n_rows, score_stride,
                                span, dense_limit, group);
}

ARES_KERNEL __launch_bounds__(256)
    ares_q4_block_scores_wide_weighted(const Q4AttnRow* attn_rows, const float* u, const float* weights,
                                       const uint32_t* key_table, const uint8_t* key_pool, float* scores,
                                       uint64_t cfg, uint32_t row0, uint32_t n_rows, uint32_t score_stride,
                                       uint32_t span, uint32_t dense_limit, uint32_t group) {
    q4_block_scores_wide<true>(attn_rows, u, weights, key_table, key_pool, scores, cfg, row0, n_rows, score_stride,
                               span, dense_limit, group);
}
