// The selection of the cells a row of qwen4exp attends to (section 3.6 of
// docs/dev/studies/qwen4exp-architecture.md) and its hand-over to the attention
// kernels as lists of cell ranges.
//
// A row that sees n = pos + 1 cells has floor(n / B) blocks and a tail of
// n % B cells. Up to top_k + B - 1 cells it attends to all of them. Past that
// it takes its tail and the best blocks by score, equal scores by the lower
// block first:
//   rule 0 (cell budget):  until top_k + B - 1 cells are selected in all; the
//                          last block taken gives only its first cells when
//                          the budget ends inside it
//   rule 1 (whole blocks): the best top_k / B blocks whole
//
// The result of a row is two ascending lists of ranges, one for the cells in
// converted entries of the attention tables and one for those in exact
// entries, as (start, end, cells of the list before this range) triples: the
// form the ranges of an AttnItem have (attn_kernel.cuh). A range never
// crosses from an entry of one kind into one of the other.
#pragma once

#include "common.cuh"
#include "q4_indexer.cuh"

// The select kernels: one thread block per row, a radix select over 8-bit digits (four passes
// over the scores), and the scores of a row in registers while they fit (32 a thread): the
// design of Strata's block_topk_reg_kernel and block_topk_wide_kernel
// (https://github.com/Niko1221/Strata, engine/src/kernels/cuda/qsa_select.cu at
// 117c554a849ee34b46be7055de552d32fb1aa2b1, MIT; THIRD-PARTY-NOTICES), fitted to the rule above
// and to the lists of ranges. Until 2026-12-13 the kernel took 256 threads and eight passes of 4
// bits, each over the scores in memory: 0.44 ms for one row of 786 432 cells on an RTX 4070
// (docs/dev/experiments/qwen4-35b.md, "The indexer's kernels").
// ares_q4_select takes a block of 1024 threads per row, for a few long rows (a decode step's);
// ares_q4_select_many 256, so that several rows share a multiprocessor (a prompt's), and for
// rows of up to 8192 blocks, which its threads hold in registers (Q4Kernels::select chooses).
#define Q4_SEL_THREADS 1024u
#define Q4_SEL_MANY_THREADS 256u
#define Q4_SEL_BINS 256u
// The histograms of a radix pass are one per warp, 256 words each. The dynamic shared memory of
// the kernel holds them during the passes and the picks after them.
// The most scores of a row a thread keeps in registers.
#define Q4_SEL_REG_PER 32u
// The picks of a row are a list of block numbers in that shared memory, of top_k / B + 2 words
// (the budget's blocks, the block that gives only part of its cells and the tail; at most
// 4096 + 2, IndexerShape::check), as SGLang's top-k keeps its indices (sgl-kernel's
// legacy_radix_topk.cuh): nothing in shared memory grows with the length of the sequence. Until
// 2026-12-07 the picks were a bitmap of every block of the row, 2^16 blocks at most, and a row past
// 262 144 cells wrote past it (#236).
#define Q4_SEL_NONE 0xffffffffu
// The blocks of a chunk of a long row at most (#300): what a block of Q4_SEL_MANY_THREADS holds in
// registers. A row past what a block of Q4_SEL_THREADS holds in registers (Q4_SEL_CHUNKED_FROM
// blocks), in a launch of few rows, is picked in two kernels: ares_q4_select_chunks takes the best
// k of each chunk on a block of its own, so that the row's scores are read once and on many
// multiprocessors (before, each of the radix passes read them again, on one multiprocessor), and
// ares_q4_select_merge then picks among those candidates. The best k of a row are among the best
// k of their chunks (equal scores by the lower block first in both), so the picks are the same.
// Where all chunks together leave more candidates than the merge holds in registers (2048 picks of
// a row past 131 072 blocks: blocks of one cell), ares_q4_select_round goes between the two: it
// picks the best k of the candidates of neighbouring chunks, a quarter of what was left, as often
// as it takes.
#define Q4_SEL_CHUNK 8192u
#define Q4_SEL_CHUNKED_FROM 32768u
// The most picks of a chunk (SELECT_CHUNK_PICKS of q4.rs): a chunk has at least 6300 blocks, and
// the keys and numbers of its picks lie over the start of its scores.
#define Q4_SEL_CHUNK_PICKS 2048u
#define Q4_MAX_PIECES 64u

// How the small functions of a selection hold what they use. clang turns the choice between two
// captured values into one between their addresses in scratch memory, and loads it from there
// with an instruction that waits for every memory; held by value they stay in registers.
#if ARES_HIP
#define ARES_Q4_BY =
#else
#define ARES_Q4_BY &
#endif

// The exclusive prefix sum of `v` over the threads of the block in thread
// order; `*total` gets the sum over all threads. `warp_totals` is shared
// memory with one word per warp.
static __device__ __forceinline__ uint32_t q4_block_scan(uint32_t v, uint32_t* warp_totals, uint32_t* total) {
    const uint32_t lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    uint32_t inclusive = v;
#pragma unroll
    for (int offset = 1; offset < 32; offset <<= 1) {
        const uint32_t below = __shfl_up_sync(0xffffffffu, inclusive, offset);
        if (lane >= static_cast<uint32_t>(offset)) {
            inclusive += below;
        }
    }
    __syncthreads();  // the previous use of warp_totals is over
    if (lane == 31) {
        warp_totals[warp] = inclusive;
    }
    __syncthreads();
    uint32_t before = 0, all = 0;
    const uint32_t warps = blockDim.x >> 5;
    for (uint32_t w = 0; w < warps; w++) {
        const uint32_t t = warp_totals[w];
        before += w < warp ? t : 0;
        all += t;
    }
    *total = all;
    return before + inclusive - v;
}

// The order of scores as unsigned integers from 1 up; 0 is no score, a place past the end of the
// row. Scores have a sign: an indexer that weighs its heads gives negative ones, and most of a
// row's can be. A score that is not negative gets its bits with the highest one set, a negative
// one its bits inverted, so that they lie below in the order of their values. Both zeros are the
// value 0.0 (a weight below 0 times a product cut to 0 is -0.0), so they tie.
static __device__ __forceinline__ uint32_t q4_score_key(float score) {
    const uint32_t bits = __float_as_uint(score);
    if ((bits << 1) == 0) {
        return 0x80000000u;
    }
    return (bits >> 31) != 0 ? ~bits : (bits | 0x80000000u);
}

// Where the picks choose from. `Q4Scores`: the blocks of a row, the place of a block its number.
// `Q4Chunks`: the candidates the chunk kernel left for a long row (ares_q4_select_chunks), the
// keys and block numbers of `k` candidates at the start of each of the row's chunks of `S`
// blocks, in the order of the blocks.
struct Q4Scores {
    const float* s;
    __device__ __forceinline__ uint32_t key(uint32_t b) const { return q4_score_key(s[b]); }
    __device__ __forceinline__ uint32_t block(uint32_t b) const { return b; }
};

struct Q4Chunks {
    const uint32_t* w;  // the row's scores, as words
    uint32_t k;         // candidates of a chunk
    uint32_t S;         // blocks of a chunk
    __device__ __forceinline__ uint32_t key(uint32_t p) const {
        return w[static_cast<size_t>(p / k) * S + p % k];
    }
    __device__ __forceinline__ uint32_t block(uint32_t p) const {
        return w[static_cast<size_t>(p / k) * S + k + p % k];
    }
};

// The places of such candidates: a round picks places, and reads their keys and blocks after it.
struct Q4Places {
    Q4Chunks c;
    __device__ __forceinline__ uint32_t key(uint32_t p) const { return c.key(p); }
    __device__ __forceinline__ uint32_t block(uint32_t p) const { return p; }
};

// The chunks of a long row, and the blocks of each (the last one's are fewer).
struct Q4Cut {
    uint32_t chunks, S;
};

static __device__ __forceinline__ Q4Cut q4_cut(uint32_t nb) {
    const uint32_t chunks = (nb + Q4_SEL_CHUNK - 1) / Q4_SEL_CHUNK;
    return Q4Cut{chunks, (nb + chunks - 1) / chunks};
}

// The chunks whose candidates a block of the next round takes together.
static __device__ __forceinline__ uint32_t q4_round_chunks(uint32_t k) { return Q4_SEL_CHUNK / k; }

// Whether chunks that hold k candidates each take one more round before the merge; `cut` becomes
// what the round leaves. The host launches as many rounds as the longest row needs, and a row
// that needs fewer sits the others out.
static __device__ __forceinline__ bool q4_next_round(uint32_t k, Q4Cut& cut) {
    if (cut.chunks * k <= Q4_SEL_CHUNKED_FROM) {
        return false;
    }
    const uint32_t g = q4_round_chunks(k);
    cut.chunks = (cut.chunks + g - 1) / g;
    cut.S *= g;
    return true;
}

static __device__ __forceinline__ uint32_t q4_warp_sum_u32(uint32_t v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, offset);
    }
    return v;
}

// The picks of a row of nb blocks past the dense limit: the k_rem blocks of the highest scores,
// equal scores by the lower block first, written ascending into picks[0 .. max_picks). Returns
// how many are taken (k_rem). With `want_part`, shared[2] gets the last of them in rank order:
// the block that gives only part of its cells.
//
// Warp w owns the blocks w * 32 * per .. (w + 1) * 32 * per - 1, per = ceil(nb / 1024), and at
// its step j lane l holds block w * 32 * per + 32 j + l: a warp reads 32 consecutive scores at a
// time, and the warps' runs are in the order of the blocks. With PER > 0 (per <= PER) a thread
// reads its scores once into registers; with PER = 0 every pass reads them again.
//
// The K-th largest score is found digit by digit from the top, 8 bits a pass: each warp counts
// the digits of the scores that match the digits found so far into a histogram of its own, the
// first 256 threads sum the warps' histograms from the highest digit down, and the digit at which
// the count from the top reaches the blocks still wanted is the next one. Blocks above the K-th
// score are taken, and of the blocks equal to it the lowest: one more pass counts both per warp,
// and each warp then writes its picks in order, each lane at the place a ballot over the lanes
// below gives it.
template <uint32_t THREADS, uint32_t PER, class Src>
static __device__ __forceinline__ uint32_t q4_select_picks(Src src, uint32_t nb, uint32_t k_rem, bool want_part,
                                                           uint32_t* smem, uint32_t* warp_totals,
                                                           uint32_t (*warp_counts)[THREADS / 32], uint32_t* shared,
                                                           uint32_t max_picks) {
    constexpr uint32_t WARPS = THREADS / 32;
    const uint32_t tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const uint32_t per = (nb + THREADS - 1) / THREADS;
    const uint32_t base = warp * 32 * per + lane;  // the block of step 0
    constexpr uint32_t HELD = PER == 0 ? 1 : PER;
    uint32_t key[HELD];
    if constexpr (PER > 0) {
#pragma unroll
        for (uint32_t j = 0; j < PER; j++) {
            const uint32_t b = base + 32 * j;
            key[j] = (j < per && b < nb) ? src.key(b) : 0u;
        }
    }
    // f(step, key) for each step of the thread's run, the same steps in every lane of a warp;
    // key 0 is a place past the end of the row. Without registers the scores are read in chunks
    // of 8 steps, so that a chunk's loads are in flight together.
    auto steps = [&](auto&& f) {
        if constexpr (PER > 0) {
#pragma unroll
            for (uint32_t j = 0; j < PER; j++) {
                if (j < per) {
                    f(j, key[j]);
                }
            }
        } else {
            for (uint32_t j0 = 0; j0 < per; j0 += 8) {
                uint32_t k[8];
#pragma unroll
                for (uint32_t i = 0; i < 8; i++) {
                    const uint32_t b = base + 32 * (j0 + i);
                    k[i] = (j0 + i < per && b < nb) ? src.key(b) : 0u;
                }
#pragma unroll
                for (uint32_t i = 0; i < 8; i++) {
                    if (j0 + i < per) {
                        f(j0 + i, k[i]);
                    }
                }
            }
        }
    };

    uint32_t* hist = smem + warp * Q4_SEL_BINS;
    uint32_t prefix = 0, mask = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (uint32_t i = lane; i < Q4_SEL_BINS; i += 32) {
            hist[i] = 0;
        }
        __syncwarp();
        steps([&](uint32_t, uint32_t k) {
            if (k != 0 && (k & mask) == prefix) {
                atomicAdd(&hist[(k >> shift) & (Q4_SEL_BINS - 1)], 1u);
            }
        });
        __syncthreads();
        // Thread t < 256 sums digit 255 - t over the warps; the prefix sum over the threads is the
        // count of the digits above. The digit is the first from the top at which the count
        // reaches k_rem (digit 0 when none does, as a walk down from the top ends).
        uint32_t v = 0;
        if (tid < Q4_SEL_BINS) {
            for (uint32_t w = 0; w < WARPS; w++) {
                v += smem[w * Q4_SEL_BINS + (Q4_SEL_BINS - 1 - tid)];
            }
        }
        uint32_t total;
        const uint32_t above = q4_block_scan(v, warp_totals, &total);
        if (tid < Q4_SEL_BINS && above < k_rem && (above + v >= k_rem || tid == Q4_SEL_BINS - 1)) {
            shared[0] = prefix | ((Q4_SEL_BINS - 1 - tid) << shift);
            shared[1] = k_rem - above;
        }
        __syncthreads();
        prefix = shared[0];
        k_rem = shared[1];
        mask |= (Q4_SEL_BINS - 1) << shift;
    }

    // Blocks above `prefix` are taken, and the k_rem lowest of the blocks equal to it.
    uint32_t n_over = 0, n_ties = 0;
    steps([&](uint32_t, uint32_t k) {
        n_over += k > prefix ? 1u : 0u;
        n_ties += k == prefix ? 1u : 0u;
    });
    n_over = q4_warp_sum_u32(n_over);
    n_ties = q4_warp_sum_u32(n_ties);
    if (lane == 0) {
        warp_counts[0][warp] = n_over;
        warp_counts[1][warp] = n_ties;
    }
    __syncthreads();  // also: the histograms are read, the picks may overwrite them
    uint32_t over_before = 0, ties_before = 0, all_over = 0, all_ties = 0;
    for (uint32_t w = 0; w < WARPS; w++) {
        const uint32_t o = warp_counts[0][w], t = warp_counts[1][w];
        over_before += w < warp ? o : 0;
        ties_before += w < warp ? t : 0;
        all_over += o;
        all_ties += t;
    }
    uint32_t* picks = smem;
    uint32_t at = over_before + min(ties_before, k_rem);  // where the warp's next pick goes
    uint32_t rank = ties_before;                          // the ties in the blocks before
    const uint32_t below = (1u << lane) - 1u;
    steps([&](uint32_t j, uint32_t k) {
        const bool tie = k == prefix;
        const uint32_t ties = __ballot_sync(0xffffffffu, tie);
        const uint32_t my_rank = rank + static_cast<uint32_t>(__popc(ties & below));
        const bool take = k > prefix || (tie && my_rank < k_rem);
        const uint32_t chosen = __ballot_sync(0xffffffffu, take);
        if (take) {
            const uint32_t b = base + 32 * j;
            const uint32_t to = at + static_cast<uint32_t>(__popc(chosen & below));
            if (to < max_picks) {
                picks[to] = src.block(b);
            }
            if (want_part && tie && my_rank + 1 == k_rem) {
                shared[2] = src.block(b);  // the last block in rank order gives `rem` cells
            }
        }
        rank += static_cast<uint32_t>(__popc(ties));
        at += static_cast<uint32_t>(__popc(chosen));
    });
    return all_over + min(all_ties, k_rem);
}

// q4_select_picks with the scores in registers where a thread holds them (per <= 32).
template <uint32_t THREADS, class Src>
static __device__ __forceinline__ uint32_t q4_pick(Src src, uint32_t nb, uint32_t k_rem, bool want_part, uint32_t* smem,
                                                   uint32_t* warp_totals, uint32_t (*warp_counts)[THREADS / 32],
                                                   uint32_t* shared, uint32_t max_picks) {
    const uint32_t per = (nb + THREADS - 1) / THREADS;
    if (per <= 8) {
        return q4_select_picks<THREADS, 8>(src, nb, k_rem, want_part, smem, warp_totals, warp_counts, shared,
                                           max_picks);
    } else if (per <= 16) {
        return q4_select_picks<THREADS, 16>(src, nb, k_rem, want_part, smem, warp_totals, warp_counts, shared,
                                            max_picks);
    } else if (per <= Q4_SEL_REG_PER) {
        return q4_select_picks<THREADS, Q4_SEL_REG_PER>(src, nb, k_rem, want_part, smem, warp_totals, warp_counts,
                                                        shared, max_picks);
    }
    return q4_select_picks<THREADS, 0>(src, nb, k_rem, want_part, smem, warp_totals, warp_counts, shared, max_picks);
}

// Selection for the rows row0 .. row0 + grid.x - 1 of the step, one thread
// block per row (THREADS of them). With CHUNKED, a row of more than Q4_SEL_CHUNK blocks picks
// among the candidates ares_q4_select_chunks left in its scores.
//
//   scores   [row of the launch][score_stride] f32 from ares_q4_block_scores
//            (not read for a row within the dense limit)
//   tables   the attention tables (bit 31 of an entry: converted), or null when
//            all entries are of one kind: then everything is in the first list
//   lists    [row of the launch][cap] triples; the converted list first, the
//            exact list behind it
//   counts   [row of the launch][4]: ranges and cells of the converted list,
//            ranges and cells of the exact list. A row whose lists need more
//            than `cap` triples gets the counts and only the first `cap` triples.
//
// The picks are the blocks of q4_select_picks, ascending, then the tail. Every thread then
// writes the ranges of its run of picks at offsets given by prefix sums.
// B is 1, 2 or 4, so that an entry of 128 cells is whole words of 32 blocks.
template <uint32_t THREADS, bool CHUNKED>
static __device__ __forceinline__ void q4_select(const Q4AttnRow* attn_rows, const float* scores,
                                                 const uint32_t* tables, uint32_t* lists, uint32_t* counts,
                                                 uint64_t cfg, uint32_t row0, uint32_t score_stride, uint32_t top_k,
                                                 uint32_t rule, uint32_t cap) {
    extern __shared__ uint32_t smem[];  // max(THREADS / 32 * 256, top_k / B + 2) words
    __shared__ uint32_t warp_totals[THREADS / 32];
    __shared__ uint32_t warp_counts[2][THREADS / 32];
    __shared__ uint32_t shared[4];

    const Q4Geo g = q4_geo(cfg);
    const uint32_t tid = threadIdx.x, threads = THREADS;
    const Q4AttnRow r = attn_rows[row0 + blockIdx.x];
    const uint32_t n = r.pos + 1;
    const uint32_t B = g.block;
    const uint32_t nb = n / B, tail = n % B;
    const float* s = scores + static_cast<size_t>(blockIdx.x) * score_stride;
    const uint32_t dense_limit = top_k + B - 1;
    const bool dense = n <= dense_limit;
    const uint32_t max_picks = top_k / B + 2;
    uint32_t* picks = smem;

    if (tid == 0) {
        shared[2] = Q4_SEL_NONE;
    }
    uint32_t rem = 0;
    uint32_t taken = 0;  // the blocks picked, the tail not counted
    if (dense) {
        for (uint32_t j = tid; j < nb; j += threads) {
            picks[j] = j;
        }
        taken = nb;
    } else {
        const uint32_t budget = rule == 0 ? dense_limit - tail : top_k;
        rem = budget % B;
        // The row sees more blocks than it takes (n > top_k + B - 1), so the K-th exists.
        const uint32_t k_rem = budget / B + (rem != 0 ? 1 : 0);
        if (CHUNKED && nb > Q4_SEL_CHUNKED_FROM) {
            // k_rem candidates at the start of each chunk, in the order of the blocks.
            Q4Cut cut = q4_cut(nb);
            while (q4_next_round(k_rem, cut)) {
            }
            const Q4Chunks src{reinterpret_cast<const uint32_t*>(s), k_rem, cut.S};
            taken = q4_pick<THREADS>(src, cut.chunks * k_rem, k_rem, rem != 0, smem, warp_totals, warp_counts, shared,
                                     max_picks);
        } else {
            taken = q4_pick<THREADS>(Q4Scores{s}, nb, k_rem, rem != 0, smem, warp_totals, warp_counts, shared,
                                     max_picks);
        }
    }
    const uint32_t m = min(taken + (tail != 0 ? 1u : 0u), max_picks);
    if (tid == 0 && tail != 0) {
        picks[m - 1] = nb;  // the tail, as one more block of `tail` cells
    }
    __syncthreads();
    const uint32_t part = shared[2];  // the block that gives only `rem` cells, if any

    // Ranges. A thread owns a run of consecutive picks; list 0 is converted, list 1 exact. A
    // range starts at a pick whose block does not follow the pick before (or follows the block
    // that gives only part of its cells, or lies in an entry of the other kind), and ends where
    // the next one does not go on from it.
    auto kind_of = [ARES_Q4_BY](uint32_t j) -> uint32_t {
        return (tables == nullptr || (tables[r.table + j / g.bpe] >> 31) != 0) ? 0u : 1u;
    };
    auto cells_of = [ARES_Q4_BY](uint32_t j) -> uint32_t { return j == part ? rem : (j == nb ? tail : B); };
    auto starts_at = [ARES_Q4_BY](uint32_t i, uint32_t j, uint32_t kind) -> bool {
        if (i == 0) {
            return true;
        }
        const uint32_t before = picks[i - 1];
        return before + 1 != j || before == part || kind_of(before) != kind;
    };
    auto ends_at = [ARES_Q4_BY](uint32_t i, uint32_t j, uint32_t kind) -> bool {
        if (i + 1 == m) {
            return true;
        }
        const uint32_t after = picks[i + 1];
        return j + 1 != after || j == part || kind_of(after) != kind;
    };
    const uint32_t per = (m + threads - 1) / threads;
    const uint32_t i_lo = min(tid * per, m), i_hi = min(i_lo + per, m);
    // Counts per thread, the two lists packed as 16 bits each (a list has at most 65535
    // ranges and cells: top_k is far below that).
    uint32_t n_starts = 0, n_cells = 0;
    for (uint32_t i = i_lo; i < i_hi; i++) {
        const uint32_t j = picks[i];
        const uint32_t kind = kind_of(j);
        const uint32_t shift = 16 * kind;
        n_starts += (starts_at(i, j, kind) ? 1u : 0u) << shift;
        n_cells += cells_of(j) << shift;
    }
    uint32_t all_starts, all_cells;
    const uint32_t start_base = q4_block_scan(n_starts, warp_totals, &all_starts);
    const uint32_t cell_base = q4_block_scan(n_cells, warp_totals, &all_cells);
    const uint32_t n_conv = all_starts & 0xffffu;
    // The ranges begun so far, as indices of the triples, and the cells before, per list.
    uint32_t si[2] = {start_base & 0xffffu, n_conv + (start_base >> 16)};
    uint32_t cb[2] = {cell_base & 0xffffu, cell_base >> 16};
    uint32_t* list = lists + static_cast<size_t>(blockIdx.x) * cap * 3;
    for (uint32_t i = i_lo; i < i_hi; i++) {
        const uint32_t j = picks[i];
        const uint32_t kind = kind_of(j);
        const uint32_t cells = cells_of(j);
        if (starts_at(i, j, kind)) {
            const uint32_t at = si[kind]++;
            if (at < cap) {
                list[3 * at] = B * j;
                list[3 * at + 2] = cb[kind];
            }
        }
        if (ends_at(i, j, kind)) {
            const uint32_t at = si[kind] - 1;  // the range this pick is in
            if (at < cap) {
                list[3 * at + 1] = B * j + cells;
            }
        }
        cb[kind] += cells;
    }
    if (tid == 0) {
        uint32_t* count = counts + static_cast<size_t>(blockIdx.x) * 4;
        count[0] = n_conv;
        count[1] = all_cells & 0xffffu;
        count[2] = all_starts >> 16;
        count[3] = all_cells >> 16;
    }
}

ARES_KERNEL __launch_bounds__(Q4_SEL_THREADS) ares_q4_select(const Q4AttnRow* attn_rows, const float* scores,
                                                             const uint32_t* tables, uint32_t* lists, uint32_t* counts,
                                                             uint64_t cfg, uint32_t row0, uint32_t score_stride,
                                                             uint32_t top_k, uint32_t rule, uint32_t cap) {
    q4_select<Q4_SEL_THREADS, false>(attn_rows, scores, tables, lists, counts, cfg, row0, score_stride, top_k, rule,
                                     cap);
}

ARES_KERNEL __launch_bounds__(Q4_SEL_MANY_THREADS, 4)
    ares_q4_select_many(const Q4AttnRow* attn_rows, const float* scores, const uint32_t* tables, uint32_t* lists,
                        uint32_t* counts, uint64_t cfg, uint32_t row0, uint32_t score_stride, uint32_t top_k,
                        uint32_t rule, uint32_t cap) {
    q4_select<Q4_SEL_MANY_THREADS, false>(attn_rows, scores, tables, lists, counts, cfg, row0, score_stride, top_k,
                                          rule, cap);
}

// The first kernels of the selection of long rows (#300): grid (chunks, rows), a block of
// Q4_SEL_MANY_THREADS per chunk of a row past Q4_SEL_CHUNKED_FROM blocks. The row's nb blocks are
// cut into chunks = ceil(nb / Q4_SEL_CHUNK) chunks of S = ceil(nb / chunks) (the last shorter by
// less than `chunks` blocks); each block picks the k best of its chunk (k: what the row takes,
// equal scores by the lower block first) and writes their keys and block numbers, in the order of
// the blocks, over the start of the chunk's scores: k keys, then k numbers. The callers take k at
// most Q4_SEL_CHUNK_PICKS, which 2 k words of a chunk hold. Rows within the dense limit or of at
// most Q4_SEL_CHUNKED_FROM blocks are left alone: ares_q4_select_merge holds them in registers.
//
// ROUND: the same for the candidates of q4_round_chunks(k) neighbouring chunks of the round
// before, `round` from 1 up; the picks go to where the first of those chunks began.
template <bool ROUND>
static __device__ __forceinline__ void q4_select_chunks(const Q4AttnRow* attn_rows, float* scores, uint64_t cfg,
                                                        uint32_t row0, uint32_t score_stride, uint32_t top_k,
                                                        uint32_t rule, uint32_t round) {
    constexpr uint32_t THREADS = Q4_SEL_MANY_THREADS;
    extern __shared__ uint32_t smem[];  // max(THREADS / 32 * 256, k) words
    __shared__ uint32_t warp_totals[THREADS / 32];
    __shared__ uint32_t warp_counts[2][THREADS / 32];
    __shared__ uint32_t shared[4];
    const Q4Geo g = q4_geo(cfg);
    const Q4AttnRow r = attn_rows[row0 + blockIdx.y];
    const uint32_t n = r.pos + 1;
    const uint32_t B = g.block;
    const uint32_t nb = n / B, tail = n % B;
    const uint32_t dense_limit = top_k + B - 1;
    if (n <= dense_limit || nb <= Q4_SEL_CHUNKED_FROM) {
        return;
    }
    const uint32_t budget = rule == 0 ? dense_limit - tail : top_k;
    const uint32_t k = budget / B + (budget % B != 0 ? 1 : 0);
    Q4Cut cut = q4_cut(nb), before = cut;  // what this launch leaves, and what it reads
    if constexpr (ROUND) {
        for (uint32_t i = 0; i < round; i++) {
            before = cut;
            if (!q4_next_round(k, cut)) {
                return;
            }
        }
    }
    if (blockIdx.x >= cut.chunks) {
        return;
    }
    const uint32_t lo = blockIdx.x * cut.S;
    float* s = scores + static_cast<size_t>(blockIdx.y) * score_stride + lo;
    const Q4Chunks held{reinterpret_cast<const uint32_t*>(s), k, before.S};
    // The chunk has more blocks than k, so its K-th exists and k are taken.
    uint32_t taken;
    if constexpr (ROUND) {
        const uint32_t joined = min(q4_round_chunks(k), before.chunks - blockIdx.x * q4_round_chunks(k));
        taken = q4_pick<THREADS>(Q4Places{held}, joined * k, k, false, smem, warp_totals, warp_counts, shared, k);
    } else {
        taken = q4_pick<THREADS>(Q4Scores{s}, min(cut.S, nb - lo), k, false, smem, warp_totals, warp_counts, shared, k);
    }
    __syncthreads();
    // The picks' keys and numbers, all read before any score is written over (k <= 2048: eight a
    // thread at most).
    constexpr uint32_t HELD = Q4_SEL_CHUNK_PICKS / THREADS;
    uint32_t keys[HELD], blocks[HELD];
#pragma unroll
    for (uint32_t i = 0; i < HELD; i++) {
        const uint32_t at = threadIdx.x + i * THREADS;
        if (at < taken) {
            const uint32_t b = smem[at];
            keys[i] = ROUND ? held.key(b) : q4_score_key(s[b]);
            blocks[i] = ROUND ? held.block(b) : lo + b;
        }
    }
    __syncthreads();
    uint32_t* w = reinterpret_cast<uint32_t*>(s);
#pragma unroll
    for (uint32_t i = 0; i < HELD; i++) {
        const uint32_t at = threadIdx.x + i * THREADS;
        if (at < taken) {
            w[at] = keys[i];
            w[k + at] = blocks[i];
        }
    }
}

ARES_KERNEL __launch_bounds__(Q4_SEL_MANY_THREADS)
    ares_q4_select_chunks(const Q4AttnRow* attn_rows, float* scores, uint64_t cfg, uint32_t row0,
                          uint32_t score_stride, uint32_t top_k, uint32_t rule) {
    q4_select_chunks<false>(attn_rows, scores, cfg, row0, score_stride, top_k, rule, 0);
}

ARES_KERNEL __launch_bounds__(Q4_SEL_MANY_THREADS)
    ares_q4_select_round(const Q4AttnRow* attn_rows, float* scores, uint64_t cfg, uint32_t row0,
                         uint32_t score_stride, uint32_t top_k, uint32_t rule, uint32_t round) {
    q4_select_chunks<true>(attn_rows, scores, cfg, row0, score_stride, top_k, rule, round);
}

// The last kernel of the selection of long rows: ares_q4_select, with a row past
// Q4_SEL_CHUNKED_FROM blocks picking among the candidates the chunks and their rounds left.
ARES_KERNEL __launch_bounds__(Q4_SEL_THREADS)
    ares_q4_select_merge(const Q4AttnRow* attn_rows, const float* scores, const uint32_t* tables, uint32_t* lists,
                         uint32_t* counts, uint64_t cfg, uint32_t row0, uint32_t score_stride, uint32_t top_k,
                         uint32_t rule, uint32_t cap) {
    q4_select<Q4_SEL_THREADS, true>(attn_rows, scores, tables, lists, counts, cfg, row0, score_stride, top_k, rule,
                                    cap);
}

// What the attention plan reserved for a row whose lists are made on the
// device (32 bytes).
struct Q4Hand {
    uint32_t ranges_off;    // index in the plan's `ranges` (in u32) of the row's lists
    uint32_t item_conv;     // first of the items for the converted list: [piece][KV head]
    uint32_t pieces_conv;   // pieces reserved for it (0: the row has no converted entries)
    uint32_t item_exact;    // the same for the exact list
    uint32_t pieces_exact;
    uint32_t kv_heads;      // items per piece
    uint32_t reserved0;
    uint32_t reserved1;
};

// The fields of AttnItem (attn_kernel.cuh, 48 bytes) the hand-over writes.
#define Q4_ITEM_WORDS 12u
#define Q4_ITEM_RANGES_OFF 4u
#define Q4_ITEM_N_RANGES 5u
#define Q4_ITEM_TOTAL 6u

// The hand-over of the lists of ares_q4_select to the attention kernels, one
// thread block per row of the launch. The select kernel wrote the row's lists
// into the plan's `ranges` at `hand.ranges_off` (its `lists` argument is that
// address for the first row and `cap` the distance between rows). Each list
// is cut into its reserved pieces of about equal numbers of cells, at range
// boundaries: the `before` of every range is made relative to its piece, and
// the items of piece i get their `ranges_off`, `n_ranges` and `total`. A piece
// that gets no range has `total = 0`.
ARES_KERNEL ares_q4_hand_over(const Q4Hand* hands, const uint32_t* counts, uint32_t* ranges, uint32_t* items) {
    __shared__ uint32_t first[Q4_MAX_PIECES + 1];
    __shared__ uint32_t base[Q4_MAX_PIECES + 1];
    const Q4Hand hand = hands[blockIdx.x];
    const uint32_t* count = counts + static_cast<size_t>(blockIdx.x) * 4;
    const uint32_t tid = threadIdx.x;
    uint32_t list_at = 0;  // triples of the row's lists before this one
    for (uint32_t kind = 0; kind < 2; kind++) {
        const uint32_t n = count[2 * kind], cells = count[2 * kind + 1];
        const uint32_t pieces = min(kind == 0 ? hand.pieces_conv : hand.pieces_exact, Q4_MAX_PIECES);
        const uint32_t item0 = kind == 0 ? hand.item_conv : hand.item_exact;
        uint32_t* list = ranges + hand.ranges_off + 3 * static_cast<size_t>(list_at);
        list_at += n;
        if (pieces == 0) {
            continue;
        }
        for (uint32_t i = tid; i <= pieces; i += blockDim.x) {
            first[i] = Q4_SEL_NONE;
            base[i] = 0;
        }
        __syncthreads();
        // The piece of a range is where its first cell falls among the cells of the list.
        auto piece_of = [&](uint32_t before) -> uint32_t {
            return static_cast<uint32_t>(static_cast<uint64_t>(before) * pieces / max(cells, 1u));
        };
        for (uint32_t i = tid; i < n; i += blockDim.x) {
            const uint32_t before = list[3 * i + 2];
            const uint32_t piece = piece_of(before);
            if (i == 0 || piece_of(list[3 * (i - 1) + 2]) != piece) {
                first[piece] = i;
                base[piece] = before;
            }
        }
        __syncthreads();
        if (tid == 0) {
            first[pieces] = n;
            base[pieces] = cells;
            for (uint32_t i = pieces; i-- > 0;) {
                if (first[i] == Q4_SEL_NONE) {
                    first[i] = first[i + 1];
                    base[i] = base[i + 1];
                }
            }
        }
        __syncthreads();
        for (uint32_t i = tid; i < n; i += blockDim.x) {
            const uint32_t before = list[3 * i + 2];
            list[3 * i + 2] = before - base[piece_of(before)];
        }
        const uint32_t list_off = hand.ranges_off + 3 * (list_at - n);
        for (uint32_t i = tid; i < pieces * hand.kv_heads; i += blockDim.x) {
            const uint32_t piece = i / hand.kv_heads;
            uint32_t* item = items + static_cast<size_t>(item0 + i) * Q4_ITEM_WORDS;
            item[Q4_ITEM_RANGES_OFF] = list_off + 3 * first[piece];
            item[Q4_ITEM_N_RANGES] = first[piece + 1] - first[piece];
            item[Q4_ITEM_TOTAL] = base[piece + 1] - base[piece];
        }
        __syncthreads();
    }
}
