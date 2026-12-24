// The image tower's attention in the order of AMD's matrix cores: `ares_tower_attention_body` of
// tower_attention.cuh, which says what is computed, for a wave of 32 lanes.
//
// Both products are formed the other way round, so that a lane belongs to one query throughout and
// nothing moves between lanes but the halves of a sum (the tiles of tiles.cuh):
//
//   S^T = K Q^T    a row of A is a key, a column of B a query: a lane has 8 of a tile's 16 keys
//                  for its query, which is what the softmax reads and what P^T needs as B
//   O^T = V^T P^T  a row of A is a value of the head over 16 keys, a column of B a query: a lane
//                  has 8 values of its query's output, side by side
//
// So a chunk's V lies transposed in shared memory: 64 keys beside each other for every value of
// the head. A block holds 128 queries of one head, 8 waves of 16 (lanes l and l + 16 share one),
// their rows in registers straight from memory. While a chunk is computed the loads of the next
// one are under way into registers, where cp.async would have put them into a second stage.
//
// With ARES_HIP_PLAIN, and on RDNA 2, the tiles are ordinary dot products.
#pragma once

#include "tiles.cuh"

// The shared memory of a launch: one chunk of 64 keys and 64 values, without gaps between rows
// (`attention_shared` in src/tower.rs).
#define ARES_TOWER_ATT_SMEM(PITCH) (2 * ARES_TOWER_ATT_KEYS * (PITCH) * 2)

template <int D, int PITCH>
static __device__ __forceinline__ void ares_tower_attention_body(const __half* heads, float* out, uint32_t n_patches,
                                                                 uint32_t n_head, uint32_t first, uint32_t count,
                                                                 float scale_log2) {
    static_assert(PITCH % 16 == 0 && PITCH >= D && PITCH - D < 16, "PITCH is D rounded up to 16");
    constexpr int KEYS = ARES_TOWER_ATT_KEYS;
    constexpr int KS = PITCH / 16;    // tiles of 16 values of a head
    constexpr int KT = KEYS / 16;     // tiles of 16 keys
    constexpr int PIECES = PITCH / 8; // 16-byte pieces of a row
    // Pieces a thread brings of a chunk's K, and of its V.
    constexpr int MINE = (KEYS * PIECES + 32 * ARES_TOWER_ATT_WARPS - 1) / (32 * ARES_TOWER_ATT_WARPS);
    extern __shared__ __align__(16) __half smem[];
    const uint32_t ks = ares_hip_lds(smem);                    // [key][value]
    const uint32_t vs = ks + KEYS * PITCH * 2;                 // [value][key]

    const uint32_t head = blockIdx.y, q0 = first + blockIdx.x * ARES_TOWER_ATT_QUERIES;
    const uint32_t end = first + count;
    const size_t part = static_cast<size_t>(n_head) * n_patches * PITCH;
    const __half* Q = heads + static_cast<size_t>(head) * n_patches * PITCH;
    const __half* K = Q + part;
    const __half* V = K + part;
    const uint32_t tid = threadIdx.x, wave = tid >> 5;
    const int column = ares_tile_column(), half = ares_tile_half();
    const uint32_t query = q0 + wave * 16 + column;
    const uint32_t n_chunks = (count + KEYS - 1) / KEYS;

    // The lane's query, from memory: 8 or 16 values of each tile. A query past the window reads
    // the window's last one, and is not written.
    const __half* q = Q + static_cast<size_t>(query < end ? query : end - 1) * PITCH;
    AresTileB qf[KS];
#pragma unroll
    for (int s = 0; s < KS; s++) {
#if ARES_HIP_TILES == 12
        qf[s] = *reinterpret_cast<const ares_tile_half8*>(q + 16 * s + 8 * half);
#else
        const ares_tile_half8* at = reinterpret_cast<const ares_tile_half8*>(q + 16 * s);
        qf[s] = __builtin_shufflevector(at[0], at[1], 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
#endif
    }

    // Piece i of chunk `from`: 8 values of key i / PIECES; zeros past the window. A vector of the
    // compiler's: HIP's uint4 is a struct, which ROCm's clang keeps in scratch memory here.
    using Piece = uint32_t __attribute__((ext_vector_type(4)));
    Piece kreg[MINE], vreg[MINE];
    const auto fetch = [&](uint32_t from) {
#pragma unroll
        for (int u = 0; u < MINE; u++) {
            const uint32_t i = tid + u * 32 * ARES_TOWER_ATT_WARPS;
            const uint32_t row = from + i / PIECES;
            kreg[u] = Piece{0, 0, 0, 0};
            vreg[u] = Piece{0, 0, 0, 0};
            if (i < KEYS * PIECES && row < end) {
                const size_t at = static_cast<size_t>(row) * PITCH + 8 * (i % PIECES);
                kreg[u] = *reinterpret_cast<const Piece*>(K + at);
                vreg[u] = *reinterpret_cast<const Piece*>(V + at);
            }
        }
    };
    fetch(first);

    AresTileC o[KS];
#pragma unroll
    for (int j = 0; j < KS; j++) o[j] = ares_tile_zero();
    // The running maximum, and this lane's half of the running sum.
    float m = -INFINITY, l = 0.0f;

    for (uint32_t c = 0; c < n_chunks; c++) {
        __syncthreads();
#pragma unroll
        for (int u = 0; u < MINE; u++) {
            const uint32_t i = tid + u * 32 * ARES_TOWER_ATT_WARPS;
            if (i < KEYS * PIECES) {
                const uint32_t key = i / PIECES, value = 8 * (i % PIECES);
                *reinterpret_cast<ARES_HIP_LDS Piece*>(ks + (key * PITCH + value) * 2) = kreg[u];
                const uint32_t w[4] = {vreg[u].x, vreg[u].y, vreg[u].z, vreg[u].w};
#pragma unroll
                for (int e = 0; e < 8; e++) {
                    *reinterpret_cast<ARES_HIP_LDS uint16_t*>(vs + ((value + e) * KEYS + key) * 2) =
                        static_cast<uint16_t>(w[e >> 1] >> (16 * (e & 1)));
                }
            }
        }
        __syncthreads();
        if (c + 1 < n_chunks) fetch(first + (c + 1) * KEYS);

        // S^T = K Q^T.
        AresTileC s[KT];
#pragma unroll
        for (int j = 0; j < KT; j++) {
            s[j] = ares_tile_zero();
            // The rows of one result's products are under way at a time, not a whole chunk's, which
            // would take the registers.
            ares_tile_products<KS>([&](int) ARES_HIP_INLINE -> AresTileC& { return s[j]; },
                                   [&](int k, int row, int piece) ARES_HIP_INLINE -> uint32_t {
                                       return ks + ((16 * j + row) * PITCH + 16 * k + 8 * piece) * 2;
                                   },
                                   [&](int k) ARES_HIP_INLINE -> AresTileB { return qf[k]; });
        }

        // The online softmax of the lane's query.
        const bool last = (c + 1) * KEYS > count;
        float top = -INFINITY;
#pragma unroll
        for (int j = 0; j < KT; j++) {
#pragma unroll
            for (int i = 0; i < 8; i++) {
                s[j][i] *= scale_log2;
                if (last && c * KEYS + 16 * j + ares_tile_row(i, half) >= count) s[j][i] = -INFINITY;
                top = fmaxf(top, s[j][i]);
            }
        }
        top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, 16));
        const float next = fmaxf(m, top), fix = exp2f(m - next);
        m = next;
        float sum = 0.0f;
#pragma unroll
        for (int j = 0; j < KT; j++) {
#pragma unroll
            for (int i = 0; i < 8; i++) {
                // Rounded to f16 and summed as rounded; P^T below rounds the same value again. The
                // instruction itself, which gives zero for a result below 2^-126.
                s[j][i] = __half2float(__float2half_rn(__builtin_amdgcn_exp2f(s[j][i] - next)));
                sum += s[j][i];
            }
            ares_tile_fence(s[j]);
        }
        l = l * fix + sum;
#pragma unroll
        for (int j = 0; j < KS; j++) o[j] *= fix;

        // O^T += V^T P^T.
#pragma unroll
        for (int k = 0; k < KT; k++) {
            const AresTileB p = ares_tile_column_of(s[k]);
            ares_tile_products<KS>([&](int j) ARES_HIP_INLINE -> AresTileC& { return o[j]; },
                                   [&](int j, int row, int piece) ARES_HIP_INLINE -> uint32_t {
                                       return vs + ((16 * j + row) * KEYS + 16 * k + 8 * piece) * 2;
                                   },
                                   [&](int) ARES_HIP_INLINE -> AresTileB { return p; });
        }
    }

    l += __shfl_xor_sync(0xffffffffu, l, 16);
    if (query >= end) return;
    float* to = out + static_cast<size_t>(query) * n_head * D + head * D;
#pragma unroll
    for (int j = 0; j < KS; j++) {
#pragma unroll
        for (int i = 0; i < 8; i++) {
            const int value = 16 * j + ares_tile_row(i, half);
            if (value < D) to[value] = o[j][i] / l;
        }
    }
}
