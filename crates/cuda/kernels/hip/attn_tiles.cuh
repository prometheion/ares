// What attention does otherwise on AMD's cards than on NVIDIA's: rows copied to shared memory
// several at a time (there is no cp.async and no prefetch, a load in flight holds registers), the
// tile of V stored across, and the mean of a V tile added to accumulators in the order of the
// matrix cores (tiles.cuh).
//
// A tile of V is the operand A of O^T = V^T P^T, whose rows are the values of V and whose columns
// the cells. It is stored that way round, [cells / 16][value][16 cells], when it is decoded:
// each value is written once and read by every warp of the block.
#pragma once

#include "tiles.cuh"

// Loads at a multiple of 2 bytes only: HSA runs global memory in its unaligned mode.
typedef uint32_t attn_u32_any __attribute__((aligned(2), may_alias));

// Tiles whose operands are in flight together: two where the output takes 128 registers.
#define ATTN_TILES_IN_FLIGHT(D) ((D) == 256 ? 2 : 4)

// Rows a warp has in flight at once, K and V of each.
#define ATTN_ROWS_IN_FLIGHT 4

// Where the K and V rows of several cells lie (`conv_rows` for each of them): cells and entries
// in turn in `cell`. The map of the far blocks is read for all before any answer is used.
static __device__ __forceinline__ void attn_rows_of(
    const AttnGeo& g, const uint8_t* conv_pool, const uint8_t* far_pool, const int* far_map,
    const uint8_t* far_blocks, const uint32_t* cell, int h, const uint8_t** kp, const uint8_t** vp) {
    int at[ATTN_ROWS_IN_FLIGHT];
#pragma unroll
    for (int u = 0; u < ATTN_ROWS_IN_FLIGHT; ++u) {
        const uint32_t ent = cell[2 * u + 1], r = cell[2 * u] % ATTN_TILE_CELLS;
        at[u] = -1;
        if (cell[2 * u] != CELL_NONE && (ent & ATTN_FAR_BIT) && far_map != nullptr) {
            at[u] = far_map[(size_t)(ent & ~ATTN_FAR_BIT) * ATTN_FAR_BLOCKS + r / ATTN_FAR_BLOCK_CELLS];
        }
    }
#pragma unroll
    for (int u = 0; u < ATTN_ROWS_IN_FLIGHT; ++u) {
        const uint32_t ent = cell[2 * u + 1], r = cell[2 * u] % ATTN_TILE_CELLS;
        const uint8_t* head = conv_entry(conv_pool, far_pool, ent, g.entry_c) + (size_t)h * g.head_c;
        const uint8_t* copy = far_blocks + (size_t)at[u] * g.far_block_c + (size_t)h * g.far_head_c;
        const uint32_t in = r % ATTN_FAR_BLOCK_CELLS;
        kp[u] = at[u] >= 0 ? copy + (size_t)in * g.rbk : head + g.k_rows_off + (size_t)r * g.rbk;
        vp[u] = at[u] >= 0 ? copy + (size_t)ATTN_FAR_BLOCK_CELLS * g.rbk + (size_t)in * g.rbv
                           : head + g.v_rows_off + (size_t)r * g.rbv;
    }
}

// The warp's rows of a chunk into shared memory: slots first, first + step, ... below `nc` of the
// metadata `m`, `rbk` bytes of K to `kd` + slot rows and `rbv` of V to `vd`, 16 or 8 bytes a lane.
template <class Place>
static __device__ __forceinline__ void attn_copy_rows(
    const uint32_t* m, int nc, int first, int step, int rbk, int rbv, uint8_t* kd, uint8_t* vd, const Place& place) {
    const int lane = threadIdx.x & 31;
    const int pk = rbk % 16 == 0 ? 16 : 8, pv = rbv % 16 == 0 ? 16 : 8;
    for (int s0 = first; s0 < nc; s0 += ATTN_ROWS_IN_FLIGHT * step) {
        uint32_t cell[2 * ATTN_ROWS_IN_FLIGHT];
        const uint8_t *kp[ATTN_ROWS_IN_FLIGHT], *vp[ATTN_ROWS_IN_FLIGHT];
        uint4 k[ATTN_ROWS_IN_FLIGHT], v[ATTN_ROWS_IN_FLIGHT];
#pragma unroll
        for (int u = 0; u < ATTN_ROWS_IN_FLIGHT; ++u) {
            const int slot = s0 + u * step;
            cell[2 * u] = slot < nc ? m[slot * 3] : CELL_NONE;
            cell[2 * u + 1] = slot < nc ? m[slot * 3 + 1] : 0;
        }
        place(cell, kp, vp);
        const auto load = [&](const uint8_t* p, int piece) ARES_HIP_INLINE -> uint4 {
            if (piece == 16) return *reinterpret_cast<const uint4*>(p + lane * 16);
            const uint2 w = *reinterpret_cast<const uint2*>(p + lane * 8);
            return make_uint4(w.x, w.y, 0, 0);
        };
#pragma unroll
        for (int u = 0; u < ATTN_ROWS_IN_FLIGHT; ++u) {
            if (cell[2 * u] == CELL_NONE) continue;
            if (lane * pk < rbk) k[u] = load(kp[u], pk);
            if (lane * pv < rbv) v[u] = load(vp[u], pv);
        }
        const auto store = [&](uint8_t* p, int piece, const uint4& w) ARES_HIP_INLINE {
            if (piece == 16) {
                *reinterpret_cast<uint4*>(p + lane * 16) = w;
            } else {
                *reinterpret_cast<uint2*>(p + lane * 8) = make_uint2(w.x, w.y);
            }
        };
#pragma unroll
        for (int u = 0; u < ATTN_ROWS_IN_FLIGHT; ++u) {
            if (cell[2 * u] == CELL_NONE) continue;
            const int slot = s0 + u * step;
            if (lane * pk < rbk) store(kd + (size_t)slot * rbk, pk, k[u]);
            if (lane * pv < rbv) store(vd + (size_t)slot * rbv, pv, v[u]);
        }
    }
}

// Stores the 8 halves `w`, values `col` .. `col` + 7 of cell `slot`, into a tile stored across.
template <int D>
static __device__ __forceinline__ void attn_store_across(__half* tile, int slot, int col, const uint4& w) {
    unsigned short* at = reinterpret_cast<unsigned short*>(tile) + (size_t)(slot >> 4) * (D * 16) + col * 16 + (slot & 15);
    const uint32_t part[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        at[32 * i] = (unsigned short)part[i];
        at[32 * i + 16] = (unsigned short)(part[i] >> 16);
    }
}

// `decode_side` of attn_decode.cuh, with the tile stored across for V.
template <int FMT, int D, int NT, int CHUNK, bool ACROSS>
static __device__ __forceinline__ void attn_decode(
    const uint8_t* raw, int rb, const uint32_t* meta, int nc, __half* tile, int qs, int t) {
    constexpr int UNITS = D / 8, STEP = NT / UNITS;
    const int ug = t % UNITS, g = ug >> 2, q = ug & 3;
    for (int slot = t / UNITS; slot < nc; slot += STEP) {
        uint4 w = make_uint4(0, 0, 0, 0);
        if (meta[slot * 3] != CELL_NONE) w = decode_unit<FMT>(raw + (size_t)slot * rb, g, q);
        if constexpr (ACROSS) {
            attn_store_across<D>(tile, slot, ug * 8, w);
        } else {
            *reinterpret_cast<uint4*>(tile + slot * qs + ug * 8) = w;
        }
    }
}

template <int D, int NT, int CHUNK, bool ACROSS>
static __device__ __forceinline__ void attn_decode_any(
    int fmt, const uint8_t* raw, int rb, const uint32_t* meta, int nc, __half* tile, int qs, int t) {
    switch (fmt) {
        case FMT_F16: attn_decode<FMT_F16, D, NT, CHUNK, ACROSS>(raw, rb, meta, nc, tile, qs, t); break;
        case FMT_Q8: attn_decode<FMT_Q8, D, NT, CHUNK, ACROSS>(raw, rb, meta, nc, tile, qs, t); break;
        case FMT_Q7: attn_decode<FMT_Q7, D, NT, CHUNK, ACROSS>(raw, rb, meta, nc, tile, qs, t); break;
        case FMT_Q6: attn_decode<FMT_Q6, D, NT, CHUNK, ACROSS>(raw, rb, meta, nc, tile, qs, t); break;
        case FMT_Q5: attn_decode<FMT_Q5, D, NT, CHUNK, ACROSS>(raw, rb, meta, nc, tile, qs, t); break;
        default: attn_decode<FMT_Q4, D, NT, CHUNK, ACROSS>(raw, rb, meta, nc, tile, qs, t); break;
    }
}

// O^T += mean w: the mean of a V tile (D halves in global memory) times the lane's weight.
template <int D>
static __device__ __forceinline__ void attn_add_mean(AresTileC (&o)[D / 16], float w, const uint8_t* mean) {
    const unsigned short* mv = reinterpret_cast<const unsigned short*>(mean);
    const int half = ares_tile_half();
    // (unrolled whole: an array with an index that varies would lie in memory)
#pragma unroll
    for (int dt = 0; dt < D / 16; dt += 2) {
        unsigned short m[16];
#pragma unroll
        for (int i = 0; i < 16; ++i) m[i] = mv[(dt + (i >> 3)) * 16 + ares_tile_row(i & 7, half)];
#pragma unroll
        for (int i = 0; i < 16; ++i) o[dt + (i >> 3)][i & 7] = fmaf(w, h2f_bits(m[i]), o[dt + (i >> 3)][i & 7]);
        ares_tile_fence(o[dt]);
        ares_tile_fence(o[dt + 1]);
    }
}
