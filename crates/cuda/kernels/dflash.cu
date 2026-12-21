// The kernels of the DFlash drafter (src/dflash.rs, `DflashKernels`): what its
// inject and its block pass need besides the weight products (the decode and
// tile kernels of the main modules), the RMS norm and the sums.
//
// - ares_dflash_tap: a tap of the model, the mean of `n` streams of rows (one
//   stream: a copy), as rows the next product reads;
// - ares_dflash_conv: the dynamic convolution over the rows of each block;
// - ares_dflash_head_norm_rope: the RMS norm of each head (optional) and the
//   rotary turn of its pairs (i, i + head_dim / 2) by the row's position;
// - ares_dflash_ring_write: the keys and values of rows into the ring of
//   their sequence, in f16, at the cell of their position;
// - ares_dflash_attend: each row of a block over the ring's cells of the last
//   `window` positions before it and over the rows of the block (every row,
//   or with `causal` the rows up to its own);
// - ares_dflash_swiglu: silu(gate) * up;
// - ares_dflash_top_part and ares_dflash_top_merge: the best k columns of each
//   row of logits, in two stages (the best k of each chunk of 2048 columns, then
//   the best k of the chunks' candidates);
// - ares_dflash_select: the selector's scores between the candidates of
//   neighbouring positions and the greedy walk through them: the drafts.
//
// Everything is f32 but the ring. Each kernel is a plain loop: the drafter's
// rows are few (a block of 8 per sequence) and its time is in its weights.

#include "common.cuh"
#include "layer_embed.cuh"

#include <cfloat>

#define ARES_DFLASH_WARP 32

static __device__ __forceinline__ float ares_dflash_warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

static __device__ __forceinline__ float ares_dflash_warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

// dst[r * dst_pitch + i] = (1 / n) * sum over s of src[s * stream_pitch + r * row_pitch + i].
// Grid (ceil(d / 256), rows), 256 threads.
extern "C" __global__ void ares_dflash_tap(const float* src, uint32_t n, uint64_t stream_pitch,
                                           uint32_t row_pitch, float* dst, uint32_t dst_pitch,
                                           uint32_t d) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t r = blockIdx.y;
    if (i >= d) return;
    float sum = 0.0f;
    for (uint32_t s = 0; s < n; ++s) sum += src[s * stream_pitch + uint64_t(r) * row_pitch + i];
    dst[uint64_t(r) * dst_pitch + i] = n == 1 ? sum : sum / float(n);
}

// The dynamic convolution of side `side` (0 before the part, 1 after) over
// rows that come in blocks of `block`: y[t][c] = sum over taps j < min(kernel,
// block) with j <= t of (dyn[t][g(c) + groups * (j + kernel * side)] +
// base[c + d * (j + kernel * side)]) * x[t - j][c], g(c) = c / group.
// Grid (ceil(d / 256), rows), 256 threads.
extern "C" __global__ void ares_dflash_conv(const float* x, const float* dyn, const float* base,
                                            float* y, uint32_t d, uint32_t group,
                                            uint32_t kernel, uint32_t side, uint32_t block) {
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t row = blockIdx.y;
    if (c >= d) return;
    const uint32_t groups = d / group;
    const uint32_t values = groups * kernel * 2;
    const uint32_t t = row % block;
    const uint32_t g = c / group;
    float sum = 0.0f;
    for (uint32_t j = 0; j < kernel && j < block; ++j) {
        if (j > t) break;
        const uint32_t at = j + kernel * side;
        const float w = dyn[uint64_t(row) * values + g + groups * at] + base[c + uint64_t(d) * at];
        sum += w * x[uint64_t(row - j) * d + c];
    }
    y[uint64_t(row) * d + c] = sum;
}

// Each head of each row: with `norm`, x = x / rms(x) * w (eps inside the
// root); then the pairs (i, i + dim / 2) turn by positions[row] * base^(-2i/dim).
// Grid (heads, rows), dim / 2 threads (dim at most 512).
extern "C" __global__ void ares_dflash_head_norm_rope(float* x, const float* w, uint32_t heads,
                                                      uint32_t dim, const uint32_t* positions,
                                                      float base, float eps, uint32_t norm) {
    __shared__ float part[ARES_DFLASH_WARP];
    const uint32_t half = dim / 2;
    const uint32_t i = threadIdx.x;
    float* h = x + (uint64_t(blockIdx.y) * heads + blockIdx.x) * dim;
    float a = h[i], b = h[i + half];
    if (norm) {
        float sq = ares_dflash_warp_sum(a * a + b * b);
        const uint32_t warp = i / ARES_DFLASH_WARP, lane = i % ARES_DFLASH_WARP;
        if (lane == 0) part[warp] = sq;
        __syncthreads();
        sq = 0.0f;
        for (uint32_t k = 0; k < (half + ARES_DFLASH_WARP - 1) / ARES_DFLASH_WARP; ++k) sq += part[k];
        const float scale = rsqrtf(sq / float(dim) + eps);
        a *= scale * w[i];
        b *= scale * w[i + half];
    }
    const float theta = float(positions[blockIdx.y]) * powf(base, -2.0f * float(i) / float(dim));
    float s, c;
    sincosf(theta, &s, &c);
    h[i] = a * c - b * s;
    h[i + half] = a * s + b * c;
}

// Row r's keys and values (kv values each) into its sequence's ring, as f16:
// the ring of slot s, layer l holds the keys of `cells` cells, then their
// values, at ((s * layers + l) * 2 + part) * cells * kv halves; position p is
// cell p % cells. A row whose slot is ~0 is skipped. Grid (rows), 256 threads.
extern "C" __global__ void ares_dflash_ring_write(const float* k, const float* v, __half* ring,
                                                  const uint32_t* slots,
                                                  const uint32_t* positions, uint32_t layer,
                                                  uint32_t layers, uint32_t cells, uint32_t kv) {
    const uint32_t r = blockIdx.x;
    const uint32_t slot = slots[r];
    if (slot == 0xffffffffu) return;
    const uint64_t cell = positions[r] % cells;
    __half* keys = ring + ((uint64_t(slot) * layers + layer) * 2) * cells * kv + cell * kv;
    __half* values = keys + uint64_t(cells) * kv;
    for (uint32_t i = threadIdx.x; i < kv; i += blockDim.x) {
        keys[i] = __float2half(k[uint64_t(r) * kv + i]);
        values[i] = __float2half(v[uint64_t(r) * kv + i]);
    }
}

// One sequence's block in the attention: its slot, the position of its first
// row, and the first position of its ring that holds a cell of it.
struct AresDflashSeq {
    uint32_t slot;
    uint32_t position;
    uint32_t from;
    uint32_t unused;
};

// Attention of the rows of each block. Row r of sequence q (rows q * block +
// r of `qv`, `kb`, `vb`) at position P = position + r, head h, reads the ring
// cells of positions [max(from, P - window + 1), position) and the keys and
// values of the rows of its block (every row; with `causal` rows 0 to r),
// head h / (heads / kv_heads); out = softmax(q k * scale) v. Head size 128.
// Grid (sequences, heads), one warp per row of the block (block * 32
// threads).
extern "C" __global__ void ares_dflash_attend(const float* qv, const float* kb, const float* vb,
                                              const __half* ring, float* out,
                                              const AresDflashSeq* seqs, uint32_t layer,
                                              uint32_t layers, uint32_t cells, uint32_t window,
                                              uint32_t block, uint32_t heads, uint32_t kv_heads,
                                              uint32_t causal, float scale) {
    constexpr uint32_t DIM = 128;
    constexpr uint32_t PER = DIM / ARES_DFLASH_WARP;
    __shared__ float qs[16][DIM];
    const uint32_t q = blockIdx.x, h = blockIdx.y;
    const uint32_t r = threadIdx.x / ARES_DFLASH_WARP, lane = threadIdx.x % ARES_DFLASH_WARP;
    if (r >= block) return;
    const AresDflashSeq seq = seqs[q];
    const uint32_t kh = h / (heads / kv_heads);
    const uint32_t kv = kv_heads * DIM;
    const uint64_t row = uint64_t(q) * block + r;
    const float* qrow = qv + row * heads * DIM + h * DIM;
    for (uint32_t i = lane; i < DIM; i += ARES_DFLASH_WARP) qs[r][i] = qrow[i] * scale;
    __syncwarp();
    const int64_t at = int64_t(seq.position) + r;
    int64_t lo = at - int64_t(window) + 1;
    if (lo < int64_t(seq.from)) lo = seq.from;
    if (lo < 0) lo = 0;
    const int64_t hi = seq.position;
    const __half* keys = ring + ((uint64_t(seq.slot) * layers + layer) * 2) * cells * kv;
    const __half* values = keys + uint64_t(cells) * kv;
    float m = -FLT_MAX, sum = 0.0f;
    float acc[PER];
#pragma unroll
    for (uint32_t e = 0; e < PER; ++e) acc[e] = 0.0f;
    // The ring's cells, 32 at a time: lane l scores cell `first + l`.
    for (int64_t first = lo; first < hi; first += ARES_DFLASH_WARP) {
        const int64_t mine = first + lane;
        float s = -FLT_MAX;
        if (mine < hi) {
            const __half* kr = keys + uint64_t(mine % cells) * kv + kh * DIM;
            float dot = 0.0f;
            for (uint32_t i = 0; i < DIM; i += 8) {
                const uint4 raw = *reinterpret_cast<const uint4*>(kr + i);
                const __half2* p = reinterpret_cast<const __half2*>(&raw);
#pragma unroll
                for (uint32_t e = 0; e < 4; ++e) {
                    const float2 f = __half22float2(p[e]);
                    dot += f.x * qs[r][i + 2 * e] + f.y * qs[r][i + 2 * e + 1];
                }
            }
            s = dot;
        }
        const float mn = fmaxf(m, ares_dflash_warp_max(s));
        const float p = mine < hi ? __expf(s - mn) : 0.0f;
        const float fix = __expf(m - mn);
        sum = sum * fix + ares_dflash_warp_sum(p);
#pragma unroll
        for (uint32_t e = 0; e < PER; ++e) acc[e] *= fix;
        m = mn;
        const int64_t count = hi - first < ARES_DFLASH_WARP ? hi - first : ARES_DFLASH_WARP;
        for (int64_t j = 0; j < count; ++j) {
            const float wj = __shfl_sync(0xffffffffu, p, uint32_t(j));
            const __half* vr = values + uint64_t((first + j) % cells) * kv + kh * DIM + lane * PER;
#pragma unroll
            for (uint32_t e = 0; e < PER; ++e) acc[e] += wj * __half2float(vr[e]);
        }
    }
    // The rows of the block: all of them, or with `causal` those up to r.
    {
        const uint32_t seen = causal ? r + 1 : block;
        float s = -FLT_MAX;
        if (lane < seen) {
            const float* kr = kb + (uint64_t(q) * block + lane) * kv + kh * DIM;
            float dot = 0.0f;
            for (uint32_t i = 0; i < DIM; ++i) dot += kr[i] * qs[r][i];
            s = dot;
        }
        const float mn = fmaxf(m, ares_dflash_warp_max(s));
        const float p = lane < seen ? __expf(s - mn) : 0.0f;
        const float fix = __expf(m - mn);
        sum = sum * fix + ares_dflash_warp_sum(p);
#pragma unroll
        for (uint32_t e = 0; e < PER; ++e) acc[e] *= fix;
        for (uint32_t j = 0; j < seen; ++j) {
            const float wj = __shfl_sync(0xffffffffu, p, j);
            const float* vr = vb + (uint64_t(q) * block + j) * kv + kh * DIM + lane * PER;
#pragma unroll
            for (uint32_t e = 0; e < PER; ++e) acc[e] += wj * vr[e];
        }
    }
    float* o = out + row * heads * DIM + h * DIM + lane * PER;
#pragma unroll
    for (uint32_t e = 0; e < PER; ++e) o[e] = acc[e] / sum;
}

// out[i] = silu(gate[i]) * up[i]. Grid ceil(n / 256), 256 threads.
extern "C" __global__ void ares_dflash_swiglu(const float* gate, const float* up, float* out,
                                              uint32_t n) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float g = gate[i];
    out[i] = g / (1.0f + __expf(-g)) * up[i];
}

// Whether (v, c) comes before (bv, bc): the larger value first, equal values
// by the smaller column. A strict total order on columns, so the best k of a
// row under it is one set in one order, however the row is cut.
static __device__ __forceinline__ bool ares_dflash_before(float v, uint32_t c, float bv,
                                                          uint32_t bc) {
    return v > bv || (v == bv && c < bc);
}

// No column: a lane or a place that holds no candidate.
#define ARES_DFLASH_NONE 0xffffffffu

// The columns of one chunk of the top (a block of 8 warps, 256 columns each).
// `DFLASH_TOP_CHUNK` in src/dflash.rs is this number.
#define ARES_DFLASH_TOP_CHUNK 2048
#define ARES_DFLASH_TOP_WARPS 8

// The first by `before` of what the 32 lanes of a warp hold, in every lane:
// each lane gives a value and its column (ARES_DFLASH_NONE for none).
static __device__ __forceinline__ void ares_dflash_warp_best(float& v, uint32_t& c) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, v, o);
        const uint32_t oc = __shfl_xor_sync(0xffffffffu, c, o);
        if (oc != ARES_DFLASH_NONE && (c == ARES_DFLASH_NONE || ares_dflash_before(ov, oc, v, c))) {
            v = ov;
            c = oc;
        }
    }
}

// First stage of the best k columns of each row of logits (n columns, rows
// `stride` apart): chunk y of row x is columns [y * 2048, y * 2048 + 2048). Each
// warp holds 256 columns in its lanes' registers and takes its best k round
// by round (a lane's column is the one that wins, so only its lane marks it
// taken); warp 0 then takes the best k of the 8 warps' picks. The chunk's k
// candidates, the best first, go to `cols` and `vals` at (x * gridDim.y + y) * k
// (the column ~0 and -FLT_MAX where the chunk has fewer than k columns). Grid
// (rows, chunks), 256 threads.
extern "C" __global__ void ares_dflash_top_part(const float* logits, uint32_t n, uint32_t stride,
                                                uint32_t k, uint32_t* cols, float* vals) {
    __shared__ float sv[ARES_DFLASH_TOP_WARPS * 16];
    __shared__ uint32_t sc[ARES_DFLASH_TOP_WARPS * 16];
    const uint32_t warp = threadIdx.x / ARES_DFLASH_WARP, lane = threadIdx.x % ARES_DFLASH_WARP;
    const float* row = logits + uint64_t(blockIdx.x) * stride;
    // Lane l of the warp holds the columns first + 32 j + l, j < 8.
    const uint32_t first = blockIdx.y * ARES_DFLASH_TOP_CHUNK + warp * 256;
    float x[8];
    uint32_t live = 0;
#pragma unroll
    for (uint32_t j = 0; j < 8; ++j) {
        const uint32_t col = first + j * ARES_DFLASH_WARP + lane;
        x[j] = col < n ? row[col] : 0.0f;
        live |= (col < n ? 1u : 0u) << j;
    }
    for (uint32_t round = 0; round < k; ++round) {
        float v = 0.0f;
        uint32_t c = ARES_DFLASH_NONE;
#pragma unroll
        for (uint32_t j = 0; j < 8; ++j) {
            const uint32_t col = first + j * ARES_DFLASH_WARP + lane;
            if (((live >> j) & 1u) && (c == ARES_DFLASH_NONE || ares_dflash_before(x[j], col, v, c))) {
                v = x[j];
                c = col;
            }
        }
        ares_dflash_warp_best(v, c);
        // `first` is a multiple of 32: the winner's lane is its column's low bits.
        if (c != ARES_DFLASH_NONE && (c & 31u) == lane) live &= ~(1u << ((c - first) >> 5));
        if (lane == 0) {
            sv[warp * 16 + round] = v;
            sc[warp * 16 + round] = c;
        }
    }
    __syncthreads();
    if (warp != 0) return;
    // The 128 places of the 8 warps' picks, four to a lane.
    float y[4];
    uint32_t cy[4];
    uint32_t held = 0;
#pragma unroll
    for (uint32_t t = 0; t < 4; ++t) {
        const uint32_t at = lane + ARES_DFLASH_WARP * t;
        const bool real = (at & 15u) < k && sc[at] != ARES_DFLASH_NONE;
        y[t] = real ? sv[at] : 0.0f;
        cy[t] = real ? sc[at] : ARES_DFLASH_NONE;
        held |= (real ? 1u : 0u) << t;
    }
    const uint64_t out = (uint64_t(blockIdx.x) * gridDim.y + blockIdx.y) * k;
    for (uint32_t round = 0; round < k; ++round) {
        float v = 0.0f;
        uint32_t c = ARES_DFLASH_NONE;
#pragma unroll
        for (uint32_t t = 0; t < 4; ++t) {
            if (((held >> t) & 1u) && (c == ARES_DFLASH_NONE || ares_dflash_before(y[t], cy[t], v, c))) {
                v = y[t];
                c = cy[t];
            }
        }
        ares_dflash_warp_best(v, c);
#pragma unroll
        for (uint32_t t = 0; t < 4; ++t) {
            if (((held >> t) & 1u) && cy[t] == c) held &= ~(1u << t);
        }
        if (lane == 0) {
            cols[out + round] = c;
            vals[out + round] = c == ARES_DFLASH_NONE ? -FLT_MAX : v;
        }
    }
}

// Second stage: the best k columns of each row from its chunks' candidates
// (`count` of them per row, in `part_cols` and `part_vals`), the best first,
// into `cols` and `vals` (k per row). Round by round, the best of what comes
// after the pick of the round before, as the row itself would be scanned; a
// row that has no such column gets column 0 and -FLT_MAX. Grid (rows), one
// warp, count * 8 bytes of shared memory.
extern "C" __global__ void ares_dflash_top_merge(const uint32_t* part_cols, const float* part_vals,
                                                 uint32_t count, uint32_t k, uint32_t* cols,
                                                 float* vals) {
    extern __shared__ uint32_t shared[];
    uint32_t* sc = shared;
    float* sv = reinterpret_cast<float*>(shared + count);
    const uint32_t lane = threadIdx.x;
    const uint64_t from = uint64_t(blockIdx.x) * count;
    for (uint32_t i = lane; i < count; i += ARES_DFLASH_WARP) {
        sc[i] = part_cols[from + i];
        sv[i] = part_vals[from + i];
    }
    __syncwarp();
    float last_v = FLT_MAX;
    uint32_t last_c = 0;
    for (uint32_t round = 0; round < k; ++round) {
        float v = -FLT_MAX;
        uint32_t c = ARES_DFLASH_NONE;
        for (uint32_t i = lane; i < count; i += ARES_DFLASH_WARP) {
            const uint32_t ci = sc[i];
            if (ci == ARES_DFLASH_NONE) continue;
            const float xi = sv[i];
            // Only what comes after the last pick.
            if (round > 0 && !ares_dflash_before(last_v, last_c, xi, ci)) continue;
            if (c == ARES_DFLASH_NONE || ares_dflash_before(xi, ci, v, c)) {
                v = xi;
                c = ci;
            }
        }
        ares_dflash_warp_best(v, c);
        if (c == ARES_DFLASH_NONE) {
            c = 0;
            v = -FLT_MAX;
        }
        if (lane == 0) {
            cols[uint64_t(blockIdx.x) * k + round] = c;
            vals[uint64_t(blockIdx.x) * k + round] = v;
        }
        last_v = v;
        last_c = c;
    }
}

// One sequence's pass for the selector: its newest token, the first draft row
// of its window in the step record (or ~0), the drafts the window takes, and
// where its drafts go in the list the host reads.
struct AresDflashSelect {
    uint32_t newest;
    uint32_t record_row;
    uint32_t wanted;
    uint32_t place;
};

// The selector of the drafter and the walk. For sequence q (grid x) and draft
// position j = 0 .. positions - 1 (rows q * positions + j of `cols`, `vals`
// and `gate`): the candidates are the head columns `cols` (tokens through
// `head_tokens`, or the columns themselves when it is null), and the score of
// candidate c after candidate p of the position before (after the newest
// token at j = 0) is vals[c] + sum over the rank of succ[token c][i] *
// pred[token p][i] * gate[i], the two tables rows of `rank` values in type
// `ty` (row_bytes each). The scores go to `lattice` (per sequence and
// position: k tokens as floats, then k * k scores, the rows after p = 0 of
// position 0 equal to it); the walk takes at each position the best score
// after its pick before (the first of equal ones) and its share of the
// softmax of that row. The first `wanted` drafts go into the record's token
// array at `record_row` + j, and with their shares into the host's lists at
// `place` + j. Grid (sequences), 256 threads; k at most 16, rank at most 256.
extern "C" __global__ void ares_dflash_select(
    const uint32_t* cols, const float* vals, const float* gate, const uint32_t* head_tokens,
    const uint8_t* succ, const uint8_t* pred, uint32_t ty, uint32_t row_bytes, uint32_t rank,
    uint32_t k, uint32_t positions, const AresDflashSelect* seqs, float* lattice,
    uint32_t* record_tokens, uint32_t* drafts, float* probs) {
    __shared__ float s_rows[16][256];
    __shared__ float p_rows[16][256];
    __shared__ uint32_t tokens[2][16];
    __shared__ float scores[16][16];
    __shared__ uint32_t picked;
    const uint32_t q = blockIdx.x;
    const AresDflashSelect seq = seqs[q];
    const uint32_t tid = threadIdx.x;
    const uint32_t stride = k + k * k;
    if (tid == 0) picked = 0;
    for (uint32_t j = 0; j < positions; ++j) {
        const uint32_t at = q * positions + j;
        const uint32_t now = j & 1, before = now ^ 1;
        if (tid < k) {
            const uint32_t c = cols[at * k + tid];
            tokens[now][tid] = head_tokens ? head_tokens[c] : c;
        }
        __syncthreads();
        // The successor rows of this position's candidates, the predecessor
        // rows of the position before's (or of the newest token), each times
        // the gate.
        const uint32_t n_pred = j == 0 ? 1 : k;
        for (uint32_t i = tid; i < k * rank; i += blockDim.x) {
            const uint32_t c = i / rank, e = i % rank;
            s_rows[c][e] = ares_embed_value(succ + uint64_t(tokens[now][c]) * row_bytes, ty, e);
        }
        for (uint32_t i = tid; i < n_pred * rank; i += blockDim.x) {
            const uint32_t p = i / rank, e = i % rank;
            const uint32_t t = j == 0 ? seq.newest : tokens[before][p];
            p_rows[p][e] = ares_embed_value(pred + uint64_t(t) * row_bytes, ty, e) *
                           gate[uint64_t(at) * rank + e];
        }
        __syncthreads();
        for (uint32_t i = tid; i < k * k; i += blockDim.x) {
            const uint32_t p = i / k, c = i % k;
            float dot = 0.0f;
            if (p < n_pred) {
                for (uint32_t e = 0; e < rank; ++e) dot += s_rows[c][e] * p_rows[p][e];
            }
            scores[p][c] = vals[at * k + c] + dot;
        }
        __syncthreads();
        if (j == 0) {
            for (uint32_t i = tid; i < k * k; i += blockDim.x) scores[i / k][i % k] = scores[0][i % k];
            __syncthreads();
        }
        float* out = lattice + uint64_t(at) * stride;
        for (uint32_t i = tid; i < k; i += blockDim.x) out[i] = float(tokens[now][i]);
        for (uint32_t i = tid; i < k * k; i += blockDim.x) out[k + i] = scores[i / k][i % k];
        if (tid == 0) {
            const float* row = scores[picked];
            uint32_t best = 0;
            for (uint32_t c = 1; c < k; ++c) {
                if (row[c] > row[best]) best = c;
            }
            float sum = 0.0f;
            for (uint32_t c = 0; c < k; ++c) sum += __expf(row[c] - row[best]);
            if (j < seq.wanted) {
                const uint32_t token = tokens[now][best];
                if (seq.record_row != 0xffffffffu) record_tokens[seq.record_row + j] = token;
                drafts[seq.place + j] = token;
                probs[seq.place + j] = 1.0f / sum;
            }
            picked = best;
        }
        __syncthreads();
    }
}

// One node of the best-first draft tree of a pass.
struct AresDflashTree {
    uint32_t token;
    int32_t parent;   // node index in this window, -1 for a child of the newest token
    uint32_t depth;   // draft position, 1-based
    float chance;     // chance of the whole path
};

#define ARES_DFLASH_TREE_CAP 64

// Appends the children of a node at draft position `depth` after candidate `pred`
// (the head's logits alone with `weight = 0.6` and temperature `1.5`, at most four
// children) to the best-first heap. One thread runs the whole kernel for a sequence.
static __device__ void ares_dflash_tree_children(
    const float* vals, const float* lattice, uint32_t q, uint32_t k, uint32_t positions,
    uint32_t depth, uint32_t pred, int parent, float parent_logp,
    float* h_logp, uint32_t* h_seq, int* h_parent, uint32_t* h_depth,
    uint32_t* h_token, uint32_t* h_pred, uint32_t* heap, uint32_t* seq) {
    if (depth >= positions) return;
    const uint32_t at = q * positions + depth;
    const uint32_t stride = k + k * k;
    const float* row = lattice + uint64_t(at) * stride;
    const float* scores = row + k;
    const float* unary = vals + uint64_t(at) * k;
    float logits[32];
    float best = -FLT_MAX;
    for (uint32_t c = 0; c < k; ++c) {
        const float u = unary[c];
        const float s = u + 0.6f * (scores[uint64_t(pred) * k + c] - u);
        logits[c] = s / 1.5f;
        best = fmaxf(best, logits[c]);
    }
    float sum = 0.0f;
    for (uint32_t c = 0; c < k; ++c) sum += __expf(logits[c] - best);
    if (isnan(best) || isnan(sum)) return;
    sum = fmaxf(sum, FLT_MIN);
    bool used[32];
    for (uint32_t c = 0; c < k; ++c) used[c] = false;
    const uint32_t branch = min(k, 4u);
    for (uint32_t r = 0; r < branch; ++r) {
        int pick = -1;
        float pbest = -1.0f;
        for (uint32_t c = 0; c < k; ++c) {
            if (used[c]) continue;
            const float p = __expf(logits[c] - best) / sum;
            if (p > pbest) { pbest = p; pick = (int)c; }
        }
        if (pick < 0 || pbest <= 0.0f) break;
        used[pick] = true;
        if (*heap >= ARES_DFLASH_TREE_CAP) break;
        const uint32_t idx = *heap;
        h_logp[idx] = parent_logp + logf(pbest);
        h_seq[idx] = (*seq)++;
        h_parent[idx] = parent;
        h_depth[idx] = depth + 1;
        h_token[idx] = (uint32_t)row[pick];
        h_pred[idx] = (uint32_t)pick;
        *heap += 1;
        // Sift up (max-heap by logp, ties by lower sequence number).
        uint32_t i = idx;
        while (i > 0) {
            const uint32_t up = (i - 1) >> 1;
            const bool better = h_logp[i] > h_logp[up] ||
                (h_logp[i] == h_logp[up] && h_seq[i] < h_seq[up]);
            if (!better) break;
            {
                float t = h_logp[i]; h_logp[i] = h_logp[up]; h_logp[up] = t;
                uint32_t s = h_seq[i]; h_seq[i] = h_seq[up]; h_seq[up] = s;
                int ti = h_parent[i]; h_parent[i] = h_parent[up]; h_parent[up] = ti;
                uint32_t td = h_depth[i]; h_depth[i] = h_depth[up]; h_depth[up] = td;
                uint32_t tt = h_token[i]; h_token[i] = h_token[up]; h_token[up] = tt;
                uint32_t tp = h_pred[i]; h_pred[i] = h_pred[up]; h_pred[up] = tp;
            }
            i = up;
        }
    }
}

// Fills the best-first draft tree of each sequence of a pass from the lattice the
// selector kept: per place one `AresDflashTree` per node, the nodes in best-first
// order (a parent's index is below every child's). A window that runs out of
// candidates has nodes with parent -2 after its last node. Grid (sequences).
extern "C" __global__ void ares_dflash_tree(
    const float* vals, const float* lattice, const AresDflashSelect* seqs,
    uint32_t k, uint32_t positions, AresDflashTree* out) {
    if (threadIdx.x != 0) return;
    const uint32_t q = blockIdx.x;
    const AresDflashSelect seq = seqs[q];
    float h_logp[ARES_DFLASH_TREE_CAP];
    uint32_t h_seq[ARES_DFLASH_TREE_CAP];
    int h_parent[ARES_DFLASH_TREE_CAP];
    uint32_t h_depth[ARES_DFLASH_TREE_CAP];
    uint32_t h_token[ARES_DFLASH_TREE_CAP];
    uint32_t h_pred[ARES_DFLASH_TREE_CAP];
    uint32_t heap = 0, order = 0;
    ares_dflash_tree_children(vals, lattice, q, k, positions, 0, 0, -1, 0.0f,
                              h_logp, h_seq, h_parent, h_depth, h_token, h_pred, &heap, &order);
    uint32_t made = 0;
    while (heap > 0 && made < seq.wanted) {
        // Pop the root of the heap.
        const float logp = h_logp[0];
        const uint32_t parent = h_parent[0];
        const uint32_t depth = h_depth[0];
        const uint32_t token = h_token[0];
        const uint32_t pred = h_pred[0];
        --heap;
        if (heap > 0) {
            h_logp[0] = h_logp[heap]; h_seq[0] = h_seq[heap]; h_parent[0] = h_parent[heap];
            h_depth[0] = h_depth[heap]; h_token[0] = h_token[heap]; h_pred[0] = h_pred[heap];
            uint32_t i = 0;
            for (;;) {
                const uint32_t l = 2 * i + 1, r = l + 1;
                uint32_t top = i;
                if (l < heap && (h_logp[l] > h_logp[top] ||
                    (h_logp[l] == h_logp[top] && h_seq[l] < h_seq[top]))) top = l;
                if (r < heap && (h_logp[r] > h_logp[top] ||
                    (h_logp[r] == h_logp[top] && h_seq[r] < h_seq[top]))) top = r;
                if (top == i) break;
                float tl = h_logp[i]; h_logp[i] = h_logp[top]; h_logp[top] = tl;
                uint32_t ts = h_seq[i]; h_seq[i] = h_seq[top]; h_seq[top] = ts;
                int tp = h_parent[i]; h_parent[i] = h_parent[top]; h_parent[top] = tp;
                uint32_t td = h_depth[i]; h_depth[i] = h_depth[top]; h_depth[top] = td;
                uint32_t tt = h_token[i]; h_token[i] = h_token[top]; h_token[top] = tt;
                uint32_t tq = h_pred[i]; h_pred[i] = h_pred[top]; h_pred[top] = tq;
                i = top;
            }
        }
        const AresDflashTree node = {
            token, (int32_t)parent, depth, fminf(expf(logp), 1.0f)};
        out[seq.place + made] = node;
        const int node_index = (int32_t)made;
        ++made;
        ares_dflash_tree_children(vals, lattice, q, k, positions, depth, pred, node_index, logp,
                                  h_logp, h_seq, h_parent, h_depth, h_token, h_pred, &heap, &order);
    }
    for (uint32_t j = made; j < seq.wanted; ++j) {
        AresDflashTree empty = {0u, -2, 0u, 0.0f};
        out[seq.place + j] = empty;
    }
}
