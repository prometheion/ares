// The union of the cells that the rows of a tile picked, for the prompt kernel.
//
// A row past the indexer's dense limit reads some 2000 cells of its own (ares_q4_select). One
// item a row, each row of a micro-batch loads and decodes them by itself: 512 rows of Qwen4-35B
// read 1.1 GB of K and V a layer where the whole sequence has 16 MB at 15 000 cells, so each cell
// is read dozens of times and the card waits for its memory. Neighbouring rows pick much the same
// cells. So a tile of rows (up to 128 query vectors of a KV head) walks the blocks that any of
// them picked once, in the prompt kernel's chunks of 32 cells, and a bit per row and cell keeps
// the cells a row did not pick out of its softmax.
//
// That eight neighbouring rows can share such a walk is NInfer's (Apache-2.0,
// src/ops/softmax_attention/qsa/sparse_gqa/rtx5090/block_union.cu), which Basalt uses for its
// prompts (MIT, src/models/qwen4exp/kernels/qsa_prompt_union.cu at 14a54d723); the kernel, the
// records and the choice per tile are Ares's own.
//
// `ares_attn_union` makes the records of a step's tiles behind the selection's hand-over, and
// decides for each tile whether the union pays: where its rows share too little (long sequences),
// the rows keep their own items and the tile's are empty; else the rows' items are marked
// ITEM_SKIP. Both kernels are launched, and each finds what is its.
#pragma once

#include "attn_kernel.cuh"

// A record: the 8 blocks of a chunk of 32 cells, then 16 words, one per row of the tile, whose
// bit i says that the row picked cell i of the chunk.
#define UNION_BLOCKS 8u
#define UNION_ROWS 16u
#define UNION_RECORD (UNION_BLOCKS + UNION_ROWS)
#define UNION_NO_BLOCK 0xffffffffu
// A block of 4 cells by where its rows lie: in the converted pool or the far pool, as 32 times
// the slot and its number in the entry, or the copy of a far block in VRAM.
#define UNION_PLACE 0xc0000000u
#define UNION_FAR 0x40000000u
#define UNION_COPY 0x80000000u
// The last cell (0 to 3) of the block that any row of the tile picked. Those behind it may never
// have been written: the tail of a sequence whose length is no multiple of 4. A weight of 0 does
// not hide what lies there (0 times a NaN is a NaN), so the prompt kernel reads zeros for them.
#define UNION_LAST_SHIFT 28
#define UNION_LAST (3u << UNION_LAST_SHIFT)
#define UNION_THREADS 256
#define PROMPT_CHUNK_CELLS 32u

// The stored row of K (`side` 0) or V of cell `r` of 4 of a block, for KV head `h` of the pools.
static __device__ __forceinline__ const uint8_t* union_rows(
    const AttnGeo& g, const uint8_t* conv_pool, const uint8_t* far_pool, const uint8_t* far_blocks,
    uint32_t block, int r, int h, int side) {
    const uint32_t at = block & ~(UNION_PLACE | UNION_LAST), place = block & UNION_PLACE;
    if (place == UNION_COPY) {
        const uint8_t* b = far_blocks + (size_t)at * g.far_block_c + (size_t)h * g.far_head_c;
        return side == 0 ? b + r * g.rbk : b + (size_t)ATTN_FAR_BLOCK_CELLS * g.rbk + r * g.rbv;
    }
    const uint8_t* head = (place == UNION_FAR ? far_pool : conv_pool) +
                          (size_t)(at / ATTN_FAR_BLOCKS) * g.entry_c + (size_t)h * g.head_c;
    const int cell = (int)(at % ATTN_FAR_BLOCKS) * (int)ATTN_FAR_BLOCK_CELLS + r;
    return side == 0 ? head + g.k_rows_off + (size_t)cell * g.rbk : head + g.v_rows_off + (size_t)cell * g.rbv;
}

// The records of a step's tiles, a thread block a tile.
//   items   the plan's items: those of the tiles' rows, filled by ares_q4_hand_over
//   unions  the tiles' items, [tile][piece][KV head]: table, row0, n_rows, kv_head, slot and, in
//           swap_tile, the index of the first item of the tile's first row (an item a KV head,
//           row behind row)
//   rows    the plan's rows: a row's states are as many as its tile has pieces, or its own one
//   recs    room for `room` records a tile
//   words   32-bit words that hold a bit per block of the longest row
//   most    the union is taken where its cells are at most `most` / 256 of the cells its rows
//           read on their own, all added up
extern "C" __global__ void __launch_bounds__(UNION_THREADS) ares_attn_union(
    AttnItem* items, AttnItem* unions, uint32_t pieces, AttnRow* rows, const uint32_t* ranges,
    const uint32_t* tables, const int* far_map, uint32_t* recs, uint32_t room, uint32_t words,
    uint32_t most, uint64_t cfg) {
    extern __shared__ __align__(16) uint8_t smem[];
    uint32_t* bits = reinterpret_cast<uint32_t*>(smem);  // [words] the blocks of the union
    uint32_t* before = bits + words;                     // [words] those of the words before
    __shared__ uint32_t sums[UNION_THREADS / 32];
    const uint32_t tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int H = (int)((cfg >> 8) & 255);
    const uint32_t tile = blockIdx.x;
    AttnItem* mine = unions + (size_t)tile * pieces * H;
    const AttnItem first = mine[0];
    AttnItem* own = items + first.swap_tile;
    for (uint32_t i = tid; i < words; i += UNION_THREADS) bits[i] = 0u;
    __syncthreads();
    uint32_t cells = 0;
    for (uint32_t o = 0; o < first.n_rows; ++o) {
        const AttnItem row = own[o * H];
        const uint32_t* list = ranges + row.ranges_off;
        cells += row.total;
        for (uint32_t i = tid; i < row.n_ranges; i += UNION_THREADS) {
            const uint32_t from = list[3 * i] / ATTN_FAR_BLOCK_CELLS, to = (list[3 * i + 1] - 1) / ATTN_FAR_BLOCK_CELLS;
            for (uint32_t b = from; b <= to; ++b) atomicOr(&bits[b / 32], 1u << (b % 32));
        }
    }
    __syncthreads();
    // the blocks before each word: a thread adds up its share of the words
    const uint32_t per = (words + UNION_THREADS - 1) / UNION_THREADS;
    uint32_t sum = 0;
    for (uint32_t i = tid * per; i < min(words, (tid + 1) * per); ++i) sum += __popc(bits[i]);
    uint32_t upto = sum;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const uint32_t x = __shfl_up_sync(0xffffffffu, upto, o);
        if (lane >= (uint32_t)o) upto += x;
    }
    if (lane == 31) sums[warp] = upto;
    __syncthreads();
    uint32_t at = upto - sum, total = 0;
#pragma unroll
    for (uint32_t w = 0; w < UNION_THREADS / 32; ++w) {
        at += w < warp ? sums[w] : 0u;
        total += sums[w];
    }
    const uint32_t chunks = (total + UNION_BLOCKS - 1) / UNION_BLOCKS;
    const bool take = chunks != 0 && chunks <= room && (uint64_t)chunks * (PROMPT_CHUNK_CELLS * 256) <= (uint64_t)cells * most;
    for (uint32_t i = tid; i < first.n_rows * H; i += UNION_THREADS) {
        own[i].flags = take ? own[i].flags | ITEM_SKIP : own[i].flags & ~ITEM_SKIP;
    }
    // An empty piece writes no partial state, so a union of fewer chunks than pieces has as many
    // pieces as chunks, and its rows that many states.
    const uint32_t filled = min(pieces, chunks);
    if ((first.flags & ITEM_FINAL) == 0) {
        for (uint32_t r = tid; r < first.n_rows; r += UNION_THREADS) rows[first.row0 + r].n_slots = take ? filled : 1u;
    }
    const uint32_t base = tile * room * UNION_RECORD;
    for (uint32_t i = tid; i < pieces * H; i += UNION_THREADS) {
        const uint32_t p = i / H;
        const bool full = take && p < filled;
        const uint32_t c0 = full ? chunks * p / filled : 0u, c1 = full ? chunks * (p + 1) / filled : 0u;
        mine[i].ranges_off = base + c0 * UNION_RECORD;
        mine[i].n_ranges = c1 - c0;
        mine[i].total = (c1 - c0) * PROMPT_CHUNK_CELLS;
    }
    if (!take) return;
    uint32_t* rec = recs + base;
    for (uint32_t i = tid; i < chunks * UNION_ROWS; i += UNION_THREADS) {
        rec[i / UNION_ROWS * UNION_RECORD + UNION_BLOCKS + i % UNION_ROWS] = 0u;
    }
    for (uint32_t i = total + tid; i < chunks * UNION_BLOCKS; i += UNION_THREADS) {
        rec[i / UNION_BLOCKS * UNION_RECORD + i % UNION_BLOCKS] = UNION_NO_BLOCK;
    }
    // the blocks in the order of the cells; a word is an entry of the sequence's table
    static_assert(ATTN_FAR_BLOCKS == 32, "a word of blocks is a table entry");
    for (uint32_t i = tid * per; i < min(words, (tid + 1) * per); ++i) {
        before[i] = at;
        uint32_t set = bits[i];
        if (set == 0) continue;
        const uint32_t ent = tables[first.table + i] & ~ATTN_CONVERTED_BIT;
        while (set != 0) {
            const uint32_t b = __ffs(set) - 1;
            set &= set - 1;
            const uint32_t slot = (ent & ~ATTN_FAR_BIT) * ATTN_FAR_BLOCKS + b;
            uint32_t place = (ent & ATTN_FAR_BIT) != 0 ? UNION_FAR | slot : slot;
            if ((ent & ATTN_FAR_BIT) != 0 && far_map != nullptr && far_map[slot] >= 0) place = UNION_COPY | far_map[slot];
            rec[at / UNION_BLOCKS * UNION_RECORD + at % UNION_BLOCKS] = place;
            ++at;
        }
    }
    __syncthreads();
    for (uint32_t o = 0; o < first.n_rows; ++o) {
        const AttnItem row = own[o * H];
        const uint32_t* list = ranges + row.ranges_off;
        for (uint32_t i = tid; i < row.n_ranges; i += UNION_THREADS) {
            const uint32_t start = list[3 * i], end = list[3 * i + 1];
            for (uint32_t cell = start; cell < end;) {
                const uint32_t b = cell / ATTN_FAR_BLOCK_CELLS, in = cell % ATTN_FAR_BLOCK_CELLS;
                const uint32_t n = min(end - cell, ATTN_FAR_BLOCK_CELLS - in);
                const uint32_t k = before[b / 32] + __popc(bits[b / 32] & ((1u << (b % 32)) - 1u));
                atomicOr(&rec[k / UNION_BLOCKS * UNION_RECORD + UNION_BLOCKS + o],
                         ((1u << n) - 1u) << in << (k % UNION_BLOCKS * ATTN_FAR_BLOCK_CELLS));
                cell += n;
            }
        }
    }
    __syncthreads();
    for (uint32_t i = tid; i < chunks; i += UNION_THREADS) {
        uint32_t* r = rec + i * UNION_RECORD;
        uint32_t any = 0u;
#pragma unroll
        for (uint32_t k = 0; k < UNION_ROWS; ++k) any |= r[UNION_BLOCKS + k];
#pragma unroll
        for (uint32_t k = 0; k < UNION_BLOCKS; ++k) {
            const uint32_t cells4 = (any >> (k * ATTN_FAR_BLOCK_CELLS)) & 15u;
            if (cells4 != 0) r[k] |= (31u - __clz(cells4)) << UNION_LAST_SHIFT;
        }
    }
}
