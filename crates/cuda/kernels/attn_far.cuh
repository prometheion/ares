// The far blocks in VRAM: copies of the blocks of 4 cells of a layer's far slots that the rows
// of a step read, kept from step to step (attn_layout.cuh says how the readers find them).
//
// After Strata's KV streaming (https://github.com/Niko1221/Strata,
// engine/src/kernels/cuda/kv_stream.cu and engine/include/strata/kernels/kv_stream.hpp at
// 117c554a849ee34b46be7055de552d32fb1aa2b1, MIT; THIRD-PARTY-NOTICES): the resolve of one thread
// block that marks the hits and claims the misses, the clock sweep with a second chance that
// never takes a slot the call uses, and the copy of the misses over the link. Fitted to Ares:
//
// - The rows' picks are the lists of ranges of ares_q4_select (the converted list of each row,
//   q4_select.cuh), and a cell's entry comes from the attention tables. Only far entries take
//   part; a block is 4 cells of one far slot, `far slot * 32 + cell / 4` in the map.
// - The map is a cache, not the page table: a block it does not name is read in place from the
//   far pool, so a call that has more misses than free slots leaves the rest where they are
//   and nothing waits or fails.
// - Writers forget instead of writing twice: the append and the conversion set a written
//   block's map entry to -1 (attn_write.cuh), and so does the host for a far slot it fills by a
//   copy of its own (`ares_attn_far_forget`). A slot whose block was forgotten keeps its
//   `slot_block` until the sweep takes it, so an eviction clears the map only where the map
//   still names the slot.
#pragma once

#include "attn_layout.cuh"

#define ATTN_FAR_THREADS 1024

// The state of one layer's copies, all in VRAM (`ares_cuda::FarBlocks` lays them out): the
// map, [far slots][32] ints, the slot of each block, -1, or while a call claims it -2 less the
// other lookups of the block that follow the claim; and one array of ints `state`:
//   [0, 16)     ctl: 0 the calls so far (the stamp), 1 the hand, 2 the misses the last call
//               placed, 3 the calls that placed fewer than they missed; u64 at 4 the misses
//               placed, at 6 the lookups, at 8 the lookups read in place (no slot)
//   then n_slots each: slot_block (the map index a slot holds, or -1), slot_stamp (the call
//   that last used it), slot_ref (the clock's reference bit), miss_block and miss_slot (the
//   misses of the last call and the slots they took)
#define ATTN_FAR_CTL 16
struct AttnFarState {
    int* map;
    int* slot_block;
    int* slot_stamp;
    int* slot_ref;
    int* miss_block;
    int* miss_slot;
    int* ctl;
    uint32_t n_map;
    uint32_t n_slots;
};

static __device__ __forceinline__ AttnFarState far_state(int* map, int* state, uint32_t n_map, uint32_t n_slots) {
    AttnFarState m;
    m.map = map;
    m.ctl = state;
    m.slot_block = state + ATTN_FAR_CTL;
    m.slot_stamp = m.slot_block + n_slots;
    m.slot_ref = m.slot_stamp + n_slots;
    m.miss_block = m.slot_ref + n_slots;
    m.miss_slot = m.miss_block + n_slots;
    m.n_map = n_map;
    m.n_slots = n_slots;
    return m;
}

// Block-wide exclusive prefix sum of one int per thread; `total` is the sum over the block.
static __device__ int far_block_scan(int v, int* warp_sums, int& total) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    int x = v;
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, x, o);
        if (lane >= o) x += y;
    }
    if (lane == 31) warp_sums[w] = x;
    __syncthreads();
    if (w == 0) {
        int t = warp_sums[lane];
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, t, o);
            if (lane >= o) t += y;
        }
        warp_sums[lane] = t;
    }
    __syncthreads();
    total = warp_sums[31];
    const int excl = x - v + (w > 0 ? warp_sums[w - 1] : 0);
    __syncthreads();
    return excl;
}

// The resolve of the far blocks the rows of a step read. One block of 1024 threads.
//   rows    the plan's rows (their `table`, and `pos` for rows without lists), n_rows of them
//   lists   [row][cap] triples (start, end, before) of ares_q4_select, the converted list first;
//           null for rows that read every cell they see (cells 0 ..= pos: a dense plan's), or
//           with `window` > 0 the newest `window` of them (pos + 1 - window ..= pos: the links
//           of an MTP block that attend over a window of the newest cells, #327)
//   counts  [row][4], counts[0] the triples of the converted list (null with the lists)
//   tables  the attention tables: a cell's entry, with ATTN_FAR_BIT for a far slot
//   totals  null, or 5 u64 in host memory mapped for the device that get the counters after
//           the call (lookups, misses placed, calls, short calls, lookups read in place), for
//           the host to read without waiting for the device
// Every lookup is one of: a hit (the block has a copy after the call, there before it or made
// for another lookup of this call), the miss that took the slot and is copied, or a read in
// place (its block got no slot: the claim's and those of the lookups that followed it).
extern "C" __global__ void __launch_bounds__(ATTN_FAR_THREADS) ares_attn_far_resolve(
    int* map, int* state, uint32_t n_map, uint32_t n_slots, const AttnRow* rows, uint32_t n_rows,
    const uint32_t* lists, const uint32_t* counts, uint32_t cap, uint32_t window,
    const uint32_t* tables, unsigned long long* totals) {
    const AttnFarState m = far_state(map, state, n_map, n_slots);
    __shared__ int s_nmiss, s_lookups, s_in_place, s_cut;
    __shared__ int warp_sums[32];
    const int stamp = m.ctl[0] + 1;
    if (threadIdx.x == 0) {
        s_nmiss = 0;
        s_lookups = 0;
        s_in_place = 0;
    }
    __syncthreads();
    // 1. a hit takes this call's stamp and its reference bit; a missing block is claimed once
    //    (-1 -> -2) into the list of misses, and the other lookups of a claimed block count
    //    themselves in its map entry (-2 -> -3 ...), so that the reads in place are counted
    //    whole. A thread takes a range at a time.
    int lookups = 0, in_place = 0;
    const bool dense = lists == nullptr;
    for (uint32_t row = 0; row < n_rows; ++row) {
        const AttnRow r = rows[row];
        // A thread takes a range of the lists at a time, or a block of the cells a row sees
        // (from the block of the window's first cell).
        const uint32_t first = window > 0 && r.pos + 1 > window ? r.pos + 1 - window : 0;
        const uint32_t first_block = first / ATTN_FAR_BLOCK_CELLS;
        const uint32_t n = dense ? (r.pos + ATTN_FAR_BLOCK_CELLS) / ATTN_FAR_BLOCK_CELLS - first_block
                                 : min(counts[(size_t)row * 4], cap);
        const uint32_t* list = dense ? nullptr : lists + (size_t)row * cap * 3;
        const uint32_t table = r.table;
        for (uint32_t i = threadIdx.x; i < n; i += ATTN_FAR_THREADS) {
            const uint32_t block_start = (first_block + i) * ATTN_FAR_BLOCK_CELLS;
            const uint32_t start = dense ? max(block_start, first) : list[3 * i];
            const uint32_t end = dense ? min(block_start + ATTN_FAR_BLOCK_CELLS, r.pos + 1) : list[3 * i + 1];
            for (uint32_t cell = start - start % ATTN_FAR_BLOCK_CELLS; cell < end; cell += ATTN_FAR_BLOCK_CELLS) {
                const uint32_t ent = tables[table + cell / ATTN_TILE_CELLS];
                if ((ent & ATTN_CONVERTED_BIT) == 0 || (ent & ATTN_FAR_BIT) == 0) continue;
                const uint32_t b = (ent & ~(ATTN_CONVERTED_BIT | ATTN_FAR_BIT)) * ATTN_FAR_BLOCKS +
                                   (cell % ATTN_TILE_CELLS) / ATTN_FAR_BLOCK_CELLS;
                if (b >= m.n_map) continue;
                ++lookups;
                // In this phase the map of a block only goes -1 -> claimed (-2, -3, ...) -> -1:
                // a block it names stays named.
                int sl = m.map[b];
                while (true) {
                    if (sl >= 0) {
                        m.slot_stamp[sl] = stamp;
                        m.slot_ref[sl] = 1;
                        break;
                    }
                    const int was = atomicCAS(&m.map[b], sl, sl == -1 ? -2 : sl - 1);
                    if (was != sl) {
                        sl = was;  // claimed, followed or given back meanwhile: look again
                        continue;
                    }
                    if (sl == -1) {
                        const int k = atomicAdd(&s_nmiss, 1);
                        if (k < (int)m.n_slots) {
                            m.miss_block[k] = (int)b;
                        } else {
                            // More misses than slots: read where it lies, this lookup and those
                            // that followed the claim.
                            in_place += 1 + (-2 - atomicExch(&m.map[b], -1));
                        }
                    }
                    break;
                }
            }
        }
    }
    if (lookups > 0) atomicAdd(&s_lookups, lookups);
    __syncthreads();
    // 2. a victim per miss, by a clock sweep from the hand. A slot this call uses (its stamp)
    //    is never taken; a referenced one loses its bit as the hand passes and is taken on the
    //    next pass.
    const int need = min(s_nmiss, (int)m.n_slots), n = (int)m.n_slots;
    int hand = m.ctl[1], got = 0;
    for (int scanned = 0; got < need && scanned < 3 * n; scanned += ATTN_FAR_THREADS) {
        const int j = (int)(((long long)hand + threadIdx.x) % n);
        const bool mine = m.slot_stamp[j] == stamp;
        const bool cand = !mine && (m.slot_block[j] < 0 || m.slot_ref[j] == 0);
        int total = 0;
        const int rank = far_block_scan(cand ? 1 : 0, warp_sums, total);
        const int want = need - got;
        if (threadIdx.x == 0) s_cut = ATTN_FAR_THREADS;
        __syncthreads();
        if (cand && rank == want - 1) s_cut = threadIdx.x + 1;  // the hand stops past the last slot taken
        __syncthreads();
        const int cut = s_cut;
        if (cand && rank < want) {
            m.miss_slot[got + rank] = j;
            m.slot_stamp[j] = stamp;  // taken: a sweep that wraps around must not take it twice
        } else if (threadIdx.x < cut && !mine) {
            m.slot_ref[j] = 0;
        }
        got += total < want ? total : want;
        hand = (int)(((long long)hand + cut) % n);
        __syncthreads();
    }
    // 3. the map names the new places; the copy kernel fills them. An eviction clears the map
    //    only where it still names the slot (a writer may have forgotten the block since).
    const int placed = got < need ? got : need;
    for (int k = threadIdx.x; k < need; k += ATTN_FAR_THREADS) {
        const int b = m.miss_block[k];
        if (k >= placed) {
            in_place += 1 + (-2 - m.map[b]);  // the claim and the lookups that followed it
            m.map[b] = -1;
            continue;
        }
        const int sl = m.miss_slot[k];
        const int old = m.slot_block[sl];
        if (old >= 0 && m.map[old] == sl) m.map[old] = -1;
        m.slot_block[sl] = b;
        m.slot_stamp[sl] = stamp;
        m.slot_ref[sl] = 1;
    }
    if (in_place > 0) atomicAdd(&s_in_place, in_place);
    __syncthreads();
    // The new places only after every eviction: an evicted block that a later miss of this call
    // takes again must end up named.
    for (int k = threadIdx.x; k < placed; k += ATTN_FAR_THREADS) m.map[m.miss_block[k]] = m.miss_slot[k];
    if (threadIdx.x == 0) {
        m.ctl[0] = stamp;
        m.ctl[1] = hand;
        m.ctl[2] = placed;
        if (placed < s_nmiss) m.ctl[3] += 1;
        unsigned long long* c = reinterpret_cast<unsigned long long*>(m.ctl + 4);
        c[0] += (unsigned long long)placed;
        c[1] += (unsigned long long)s_lookups;
        c[2] += (unsigned long long)s_in_place;
        if (totals != nullptr) {
            volatile unsigned long long* t = totals;
            t[0] = c[1];
            t[1] = c[0];
            t[2] = (unsigned long long)(unsigned)m.ctl[0];
            t[3] = (unsigned long long)(unsigned)m.ctl[3];
            t[4] = c[2];
        }
    }
}

// The copy of the misses of the last resolve from the far pool into their slots, 16 bytes a
// thread: a thread block per miss (grid-stride), every head's K rows and V rows of the block.
extern "C" __global__ void ares_attn_far_copy(
    int* state, uint32_t n_slots, const uint8_t* far_pool, uint8_t* blocks, uint64_t cfg) {
    const AttnGeo g = attn_geo(cfg);
    const AttnFarState m = far_state(nullptr, state, 0, n_slots);
    const int* miss_block = m.miss_block;
    const int* miss_slot = m.miss_slot;
    const int need = m.ctl[2];
    const int kw = (int)ATTN_FAR_BLOCK_CELLS * g.rbk / 16, vw = (int)ATTN_FAR_BLOCK_CELLS * g.rbv / 16;
    for (int k = blockIdx.x; k < need; k += gridDim.x) {
        const uint32_t b = (uint32_t)miss_block[k];
        const uint32_t slot = b / ATTN_FAR_BLOCKS, cell = (b % ATTN_FAR_BLOCKS) * ATTN_FAR_BLOCK_CELLS;
        const uint8_t* entry = far_pool + (size_t)slot * g.entry_c;
        uint8_t* dst = blocks + (size_t)miss_slot[k] * g.far_block_c;
        for (int h = 0; h < g.H; ++h) {
            const uint4* ks = reinterpret_cast<const uint4*>(entry + (size_t)h * g.head_c + g.k_rows_off +
                                                             (size_t)cell * g.rbk);
            const uint4* vs = reinterpret_cast<const uint4*>(entry + (size_t)h * g.head_c + g.v_rows_off +
                                                             (size_t)cell * g.rbv);
            uint4* kd = reinterpret_cast<uint4*>(dst + (size_t)h * g.far_head_c);
            uint4* vd = reinterpret_cast<uint4*>(dst + (size_t)h * g.far_head_c + ATTN_FAR_BLOCK_CELLS * g.rbk);
            for (int i = threadIdx.x; i < kw + vw; i += blockDim.x) {
                if (i < kw) {
                    kd[i] = ks[i];
                } else {
                    vd[i - kw] = vs[i - kw];
                }
            }
        }
    }
}

// Every block forgotten: the map all -1, the slots free, the counters zero.
extern "C" __global__ void ares_attn_far_reset(int* map, int* state, uint32_t n_map, uint32_t n_slots) {
    const AttnFarState m = far_state(map, state, n_map, n_slots);
    const size_t i0 = (size_t)blockIdx.x * blockDim.x + threadIdx.x, st = (size_t)gridDim.x * blockDim.x;
    for (size_t i = i0; i < m.n_map; i += st) m.map[i] = -1;
    for (size_t i = i0; i < m.n_slots; i += st) {
        m.slot_block[i] = -1;
        m.slot_stamp[i] = -1;
        m.slot_ref[i] = 0;
    }
    if (i0 < ATTN_FAR_CTL) m.ctl[i0] = 0;
}

// The copies of the blocks of far slots [first, first + n) forgotten: the host filled those
// slots by a copy of its own (a page brought in, a copy on write).
extern "C" __global__ void ares_attn_far_forget(int* map, uint32_t first, uint32_t n, uint32_t n_map) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * ATTN_FAR_BLOCKS) return;
    const uint32_t b = first * ATTN_FAR_BLOCKS + i;
    if (b < n_map) map[b] = -1;
}
