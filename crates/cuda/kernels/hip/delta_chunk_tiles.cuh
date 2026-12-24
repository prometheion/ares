// The recurrence of the chunked delta rule (layer_delta_chunk.cuh) in the order of AMD's matrix
// cores (tiles.cuh).
//
// The consumer is after Caldera's `consume_gfx12` (https://github.com/yassinsolim/caldera, MIT,
// src/kernels/cuda/gdn_prompt.cu at commit 9d1e9cf21c7b3c716f66caf1b6e82dc00feee79d), which is
// Basalt's chunk recurrence on HIP: a lane is a value column, the state's accumulators are the
// operand of K S and Q S as they lie, and the two triangular products run in f32 in the lanes.
// What differs: Ares's arithmetic and memory (layer_delta_chunk.cuh says which), the keys lie a
// second time across for K^T, and one block barrier a chunk stands in place of the ring's
// barriers: a chunk is the same work for every consumer, and the producers fill the other stage
// meanwhile.
//
// The threads are those of NVIDIA's kernel, DV / 8 + 1 warps: DV / 16 of them consume, 16 value
// columns each, and the others copy.
#pragma once

#include "tiles.cuh"

// A chunk in shared memory: q and k as the packet has them, k across ([key][row]), the control.
struct AresDeltaStage {
    AresDeltaPacket packet;
    __half across[ARES_DELTA_CHUNK_WIDTH * ARES_DELTA_CHUNK_ROWS];
    AresDeltaControl control;
};
// src/layers.rs asks for this much (`delta_chunk_ring_bytes`).
static_assert(sizeof(AresDeltaStage) == 14464, "the stage's size");

using ares_dc_f32x4 = float __attribute__((ext_vector_type(4)));

// All 16 rows of the lane's column of a result.
static __device__ __forceinline__ void ares_dc_column(const AresTileC& c, float (&all)[16]) {
    const bool upper = ares_tile_half() != 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float mine = c[i], theirs = __shfl_xor_sync(0xffffffffu, mine, 16);
        all[ares_tile_row(i, 0)] = upper ? theirs : mine;
        all[ares_tile_row(i, 1)] = upper ? mine : theirs;
    }
}

// The rows of the lane's half of M x, M a 16 x 16 matrix in shared memory by rows, added to `c`.
static __device__ __forceinline__ void ares_dc_matrix(AresTileC& c, const float* matrix, const float (&x)[16]) {
    const int half = ares_tile_half();
    const uint32_t at = ares_hip_lds(matrix);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const auto* row = reinterpret_cast<const ARES_HIP_LDS ares_dc_f32x4*>(at + (uint32_t)ares_tile_row(i, half) * 64);
        float sum = c[i];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const ares_dc_f32x4 m = row[j];
#pragma unroll
            for (int k = 0; k < 4; ++k) sum = fmaf(m[k], x[4 * j + k], sum);
        }
        ares_tile_fence(sum);
        c[i] = sum;
    }
}

template <int DV, typename ST>
static __device__ __forceinline__ void ares_delta_chunk_tiles(const AresStep* step, const float* q, const float* kv,
                                                              ST* state, uint64_t slot_stride, float* out,
                                                              uint32_t n_k_heads, uint32_t n_v_heads,
                                                              uint32_t chunk_min) {
    constexpr int C = ARES_DELTA_CHUNK_ROWS, W = ARES_DELTA_CHUNK_WIDTH, NS = ARES_DELTA_CHUNK_STAGES;
    constexpr int NC = DV / 16, NP = DV / 8 + 1 - NC;  // warps that consume and that copy
    constexpr int MT = W / 16;                         // key tiles
    constexpr int PACKET = sizeof(AresDeltaPacket) / 16, WORDS = PACKET + sizeof(AresDeltaControl) / 16;
    constexpr int PER = (WORDS + NP * 32 - 1) / (NP * 32);  // 16-byte words of a copying lane,
    constexpr int BATCH = PER > 8 ? (PER + 1) / 2 : PER;    // and how many it has in flight
    extern __shared__ __align__(16) unsigned char ares_dc_backing[];
    AresDeltaStage* stages = reinterpret_cast<AresDeltaStage*>(ares_dc_backing);

    const AresSeg seg = ares_step_segs(step)[blockIdx.y];
    if (!ares_dc_takes(seg, chunk_min)) {
        return;
    }
    const int chunks = static_cast<int>(seg.n_rows / C);
    const int tid = threadIdx.x, warp = ares_hip_uniform(tid >> 5), lane = tid & 31;
    const uint32_t h = blockIdx.x / (W / DV), vstart = (blockIdx.x % (W / DV)) * DV;
    const uint32_t kh = h % n_k_heads, j = h / n_k_heads;
    const uint32_t key_dim = n_k_heads * W, value_dim = n_v_heads * W;
    const size_t kv_stride = key_dim + static_cast<size_t>(value_dim);
    const uint32_t control0 = j * static_cast<uint32_t>(sizeof(AresDeltaControl));

    // A copying warp's part of a chunk: the packet, k across beside it, and the control.
    const bool consumes = warp < NC;
    const int first = (warp - NC) * 32 + lane;
    const auto copy = [&](int chunk) ARES_HIP_INLINE {
        const size_t row0 = static_cast<size_t>(seg.row0) + static_cast<size_t>(chunk) * C;
        const float* q_room = q + row0 * key_dim + static_cast<size_t>(kh) * W;
        const float* k_room = kv + row0 * kv_stride + static_cast<size_t>(kh) * W;
        AresDeltaStage& to = stages[chunk % NS];
        for (int i0 = 0; i0 < WORDS; i0 += BATCH * NP * 32) {
            const int from = i0 + first;
            uint4 word[BATCH];
#pragma unroll
            for (int n = 0; n < BATCH; n++) {
                const int i = ares_tile_anew(from) + n * NP * 32;  // one address after the other
                const char* at = i < PACKET ? ares_dc_room(q_room, key_dim, 16 * i)
                                            : ares_dc_room(k_room, kv_stride, control0 + 16 * (i - PACKET));
                if (i < WORDS) {
                    word[n] = *reinterpret_cast<const uint4*>(at);
                }
            }
#pragma unroll
            for (int n = 0; n < BATCH; n++) {
                const int i = from + n * NP * 32;
                if (i >= WORDS) {
                    continue;
                }
                if (i >= PACKET) {
                    reinterpret_cast<uint4*>(&to.control)[i - PACKET] = word[n];
                    continue;
                }
                reinterpret_cast<uint4*>(&to.packet)[i] = word[n];
                const int at = i - PACKET / 2;  // k: piece `at % 16` of row `at / 16`, swizzled by the row
                if (at >= 0) {
                    const int row = at / 16, key = ((at % 16) ^ row) * 8;
                    unsigned short* dst = reinterpret_cast<unsigned short*>(to.across) + key * C + row;
                    const uint32_t part[4] = {word[n].x, word[n].y, word[n].z, word[n].w};
#pragma unroll
                    for (int p = 0; p < 4; p++) {
                        dst[2 * p * C] = static_cast<unsigned short>(part[p]);
                        dst[(2 * p + 1) * C] = static_cast<unsigned short>(part[p] >> 16);
                    }
                }
            }
        }
    };

    // ---- a consumer's state: S[key][value] tiles as accumulators; the state lies as [value][key]
    const int half = lane >> 4, col = warp * 16 + (lane & 15);
    const float scale = rsqrtf(static_cast<float>(W));
    ST* column = state + static_cast<size_t>(seg.slot) * slot_stride +
                 (static_cast<size_t>(h) * W + vstart + col) * W;
    AresTileC s[MT];
#pragma unroll
    for (int m = 0; m < MT; m++) {
        s[m] = ares_tile_zero();
    }
    if (consumes) {
#pragma unroll
        for (int m = 0; m < MT; m++) {
#pragma unroll
            for (int i = 0; i < 8; i++) {
                s[m][i] = ares_dc_load(column + m * 16 + ares_tile_row(i, half));
            }
        }
    }
    for (int chunk = 0; chunk < chunks; chunk++) {
        const size_t row0 = static_cast<size_t>(seg.row0) + static_cast<size_t>(chunk) * C;
        const float* values = kv + row0 * kv_stride + key_dim + static_cast<size_t>(h) * W + vstart + col;
        AresTileC v = ares_tile_zero();
        if (consumes) {
#pragma unroll
            for (int i = 0; i < 8; i++) {
                v[i] = values[static_cast<size_t>(ares_tile_row(i, half)) * kv_stride];
            }
        } else {
            copy(chunk);
        }
        // The chunk is in its stage, and the consumers are done with the one before: while they
        // take this one, the copying warps fill the other stage.
        __syncthreads();
        if (!consumes) {
            continue;
        }
        const AresDeltaStage& from = stages[chunk % NS];
        const uint32_t kat = ares_hip_lds(from.packet.k), qat = ares_hip_lds(from.packet.q);
        const uint32_t tat = ares_hip_lds(from.across);
        // pred = K S and hist = Q S, the state rounded to f16 as their shared operand
        AresTileC pred = ares_tile_zero(), hist = ares_tile_zero();
#pragma unroll
        for (int m = 0; m < MT; m++) {
            const AresTileB b = ares_tile_column_of(s[m]);
            ares_tile_products<2>(
                [&](int n) ARES_HIP_INLINE -> AresTileC& { return n == 0 ? pred : hist; },
                [&](int n, int row, int piece) ARES_HIP_INLINE -> uint32_t {
                    // piece p of row r of the packet is at p ^ r, of 16 pieces
                    return (n == 0 ? kat : qat) + static_cast<uint32_t>(row * 2 * W + ((2 * m + piece) ^ row) * 16);
                },
                [&](int) ARES_HIP_INLINE { return b; });
        }
        // R = V - diag(prefix) K S, then Delta = solve R
        float prefix[8], x[16];
#pragma unroll
        for (int i = 0; i < 8; i++) {
            prefix[i] = from.control.prefix[ares_tile_row(i, half)];
            pred[i] = v[i] - prefix[i] * pred[i];
        }
        ares_dc_column(pred, x);
        AresTileC d = ares_tile_zero();
        ares_dc_matrix(d, from.control.solve, x);
        // O = diag(prefix) Q S + mqk Delta
#pragma unroll
        for (int i = 0; i < 8; i++) {
            hist[i] = hist[i] * prefix[i];
        }
        ares_dc_column(d, x);
        ares_dc_matrix(hist, from.control.mqk, x);
        float* o = out + row0 * value_dim + static_cast<size_t>(h) * W + vstart + col;
#pragma unroll
        for (int i = 0; i < 8; i++) {
            o[static_cast<size_t>(ares_tile_row(i, half)) * value_dim] = hist[i] * scale;
        }
        // S = decay S + K^T diag(suffix) Delta; the state stays f32, Delta goes to f16 for this product only.
        const float decay = from.control.prefix[C - 1];
#pragma unroll
        for (int i = 0; i < 8; i++) {
            d[i] = d[i] * from.control.suffix[ares_tile_row(i, half)];
        }
        const AresTileB db = ares_tile_column_of(d);
#pragma unroll
        for (int m = 0; m < MT; m += 2) {
            s[m] = s[m] * decay;
            s[m + 1] = s[m + 1] * decay;
            ares_tile_products<2>(
                [&](int n) ARES_HIP_INLINE -> AresTileC& { return s[m + n]; },
                [&](int n, int row, int piece) ARES_HIP_INLINE -> uint32_t {
                    return tat + static_cast<uint32_t>(row * 2 * C + piece * 16 + (m + n) * 32 * C);
                },
                [&](int) ARES_HIP_INLINE { return db; });
        }
    }
    if (!consumes) {
        return;
    }
#pragma unroll
    for (int m = 0; m < MT; m++) {
#pragma unroll
        for (int i = 0; i < 8; i++) {
            ares_dc_store(column + m * 16 + ares_tile_row(i, half), s[m][i]);
        }
    }
}
