// The products of a step with a few more rows than a decode step: 9 to 32 rows of activations.
//
// The decode kernels (mmvq.cuh) stream the weights through registers and multiply them on the CUDA
// cores: bound by the memory up to some 8 rows, by the products from there. The tile kernels (mm.cuh)
// multiply on the tensor cores, but decode tiles of 64 weight rows for a whole thread block, a
// barrier every 64 values and three blocks a multiprocessor: what is in flight between memory and the
// card is too little, so a matrix takes them as long for 9 rows as for 64. Here each warp decodes for
// itself: 8 weight rows, 128 values at a time, by the decoders of the tile kernels (mm_types.cuh) into
// a tile of its own, 1.4 KB, and multiplies it with every row of activations. Warps wait for no
// other but where the block's next piece of the activations is staged, so a multiprocessor has two
// dozen of them asking for weights.
//
// The arithmetic is that of ares_mm_i8: exact integer sums of 32 (or 16) values, the scales in f32.
//
//   w    n_out rows of n_in / BLOCK_VALUES blocks
//   aq   n_batch rows of n_in int8 values, then the (d, s) pairs (quantize_act.cuh)
//   y    n_batch rows of n_out f32 values
//
// Grid: ceil(n_out / 32) blocks of 4 warps. R: the rows of activations the kernel holds (a multiple
// of 16); n_batch is at most R.
#pragma once

#include "mm_types.cuh"

#define ARES_ST_WARPS 4
#define ARES_ST_ROWS 8       // weight rows of a warp
#define ARES_ST_VALUES 128   // values of a warp's tile
#define ARES_ST_STAGE 256    // values of a stage of the activations

template <class T, int R>
struct AresStLayout {
    static constexpr int A_PITCH = ARES_ST_STAGE + 16;            // rows read together lie in other banks
    static constexpr int A_STAGE = R * A_PITCH + ARES_ST_STAGE / 32 * R * 8;  // codes, then (d, s) by group
    static constexpr int W_PITCH = ARES_ST_VALUES + 16;
    static constexpr int W_TILE = ARES_ST_ROWS * W_PITCH + 4 * ARES_ST_ROWS * 8;  // codes, then scales by item
    static constexpr int BYTES = 2 * A_STAGE + ARES_ST_WARPS * W_TILE + T::SMEM_BYTES;
};

#if !ARES_HIP
template <class T, int R>
static __device__ __forceinline__ void ares_mm_stream(
    const uint8_t* __restrict__ w, const int8_t* __restrict__ aq, float* __restrict__ y, uint32_t n_in,
    uint32_t n_out, uint32_t n_batch) {
    using Lay = AresStLayout<T, R>;
    constexpr int NT = ARES_ST_WARPS * 32, KA = ARES_ST_STAGE, MT = R / 16;
    constexpr int PIECES = (R * (KA / 16) + NT - 1) / NT, PAIRS = (R * (KA / 32) + NT - 1) / NT;
    constexpr bool MAGIC = T::MAGIC;
    ares_check_smem(Lay::BYTES);
    const uint32_t tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const uint32_t g = lane >> 2, t = lane & 3;
    uint8_t* const mine = ares_dyn_smem + 2 * Lay::A_STAGE + warp * Lay::W_TILE;
    float2* const ents = reinterpret_cast<float2*>(mine + ARES_ST_ROWS * Lay::W_PITCH);  // [item][row]
    uint8_t* const table = ares_dyn_smem + 2 * Lay::A_STAGE + ARES_ST_WARPS * Lay::W_TILE;
    if (T::SMEM_BYTES > 0) {
        T::init(table, tid, NT);
        __syncthreads();
    }
    const float2* const ds = reinterpret_cast<const float2*>(aq + ares_act_ds_offset(static_cast<size_t>(n_batch) * n_in));
    const uint32_t groups = n_in >> 5;
    const uint32_t row0 = (blockIdx.x * ARES_ST_WARPS + warp) * ARES_ST_ROWS;
    const size_t row_bytes = static_cast<size_t>(n_in / T::BLOCK_VALUES) * T::BLOCK_BYTES;
    const uint8_t* const w_row = w + static_cast<size_t>(min(row0 + g, n_out - 1)) * row_bytes;
    // Where the lane's two runs of 16 codes of an item go (the contract in mm.cuh).
    uint8_t* const run0 = mine + g * Lay::W_PITCH + (t >> 1) * 64 + (t & 1) * T::ITEM_STRIDE;

    // The activations of a stage, 16 bytes of a row a copy, zero past their ends.
    auto stage_acts = [&](uint32_t stage, int to) {
        uint8_t* const base = ares_dyn_smem + to * Lay::A_STAGE;
#pragma unroll
        for (int u = 0; u < PIECES; u++) {
            const uint32_t item = tid + u * NT, b = item / (KA / 16), k = stage * KA + 16 * (item % (KA / 16));
            if (item < R * (KA / 16)) {
                const bool on = b < n_batch && k < n_in;
                ares_cp_async16(base + b * Lay::A_PITCH + (k - stage * KA), on ? aq + static_cast<size_t>(b) * n_in + k : aq,
                                on ? 16u : 0u);
            }
        }
#pragma unroll
        for (int u = 0; u < PAIRS; u++) {
            const uint32_t item = tid + u * NT, b = item % R, k = stage * (KA / 32) + item / R;
            if (item < R * (KA / 32)) {
                const bool on = b < n_batch && k < groups;
                ares_cp_async8(base + R * Lay::A_PITCH + 8 * item, on ? ds + static_cast<size_t>(b) * groups + k : ds,
                               on ? 8u : 0u);
            }
        }
    };
    // The stored bytes of the lane's item of tile `q`: item t of its 4, 32 values.
    auto load = [&](uint32_t q, typename T::Raw& raw) {
        const uint32_t g32 = 4 * q + t;
        if (g32 < groups) {
            raw = T::load(w_row, g32 >> 1, g32 & 1);
            // Once a row and 256 values: the lines of the values after the next.
            if (t == 0 && (q & 1) == 0 && 128 * (q + 4) < n_in) {
                const uint8_t* ahead = w_row + static_cast<size_t>(128 * (q + 4) / T::BLOCK_VALUES) * T::BLOCK_BYTES;
                ares_prefetch_l2(ahead);
                if (256 / T::BLOCK_VALUES * T::BLOCK_BYTES > 128) ares_prefetch_l2(ahead + 128);
            }
        }
    };

    float acc[MT][4];
#pragma unroll
    for (int i = 0; i < MT; i++) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.0f;
    const uint32_t tiles = (n_in + ARES_ST_VALUES - 1) / ARES_ST_VALUES;
    typename T::Raw raw, next;
    stage_acts(0, 0);
    ares_cp_commit();
    load(0, next);
    for (uint32_t q = 0; q < tiles; q++) {
        constexpr uint32_t PER = KA / ARES_ST_VALUES;
        const uint32_t stage = q / PER, at = stage & 1;
        if (q % PER == 0) {
            ares_cp_wait_all();
            __syncthreads();  // the stage is there, and every warp is done with the one before it
            if ((stage + 1) * KA < n_in) stage_acts(stage + 1, at ^ 1);
            ares_cp_commit();
        }
        raw = next;
        if (q + 1 < tiles) load(q + 1, next);
        AresMmDec dec;
        const uint32_t g32 = 4 * q + t;
        if (g32 < groups) {
            T::decode(raw, g32 >> 1, g32 & 1, table, dec);
        } else {
#pragma unroll
            for (int i = 0; i < 8; i++) dec.w[i] = 0;
            dec.ent = make_float2(0.0f, 0.0f);
        }
        __syncwarp();  // every lane has read the tile before
        *reinterpret_cast<uint4*>(run0) = make_uint4(dec.w[0], dec.w[1], dec.w[2], dec.w[3]);
        *reinterpret_cast<uint4*>(run0 + T::RUN_STRIDE) = make_uint4(dec.w[4], dec.w[5], dec.w[6], dec.w[7]);
        ents[t * ARES_ST_ROWS + g] = dec.ent;
        __syncwarp();
        const uint8_t* const acts = ares_dyn_smem + at * Lay::A_STAGE;
        const float2* const pairs = reinterpret_cast<const float2*>(acts + R * Lay::A_PITCH) + (q % PER) * 4 * R;
#pragma unroll
        for (int half = 0; half < 2; half++) {
            uint32_t b[4];
            ares_ldmatrix_x4(b, mine + (lane & 7) * Lay::W_PITCH + half * 64 + (lane >> 3) * 16);
#pragma unroll
            for (int s = 0; s < 2; s++) {
                const int sub = 2 * half + s;
                // (scale, minimum) of the two weight rows whose sums the lane holds
                const float4 sw = *reinterpret_cast<const float4*>(ents + sub * ARES_ST_ROWS + 2 * t);
                const float neg0 = -ARES_MM_MAGIC * sw.x, neg1 = -ARES_MM_MAGIC * sw.z;
#pragma unroll
                for (int mi = 0; mi < MT; mi++) {
                    if (mi > 0 && mi * 16 >= static_cast<int>(n_batch)) break;
                    uint32_t a[4];
                    ares_ldmatrix_x4(a, acts + (mi * 16 + (lane & 7) + ((lane >> 3) & 1) * 8) * Lay::A_PITCH +
                                            (q % PER) * ARES_ST_VALUES + sub * 32 + (lane >> 4) * 16);
                    const float2 x0 = pairs[sub * R + mi * 16 + g], x1 = pairs[sub * R + mi * 16 + g + 8];
                    int c[4], c1[4];
                    if (T::SPLIT16) {
                        ares_mma_s8_k16(c, a[0], a[1], b[2 * s]);
                        ares_mma_s8_k16(c1, a[2], a[3], b[2 * s + 1]);
                    } else {
                        ares_mma_s8_k32(c, a, b[2 * s], b[2 * s + 1], MAGIC ? ARES_MM_MAGIC_BITS : 0);
                    }
#pragma unroll
                    for (int e = 0; e < 4; e++) {
                        const float scale = (e & 1) ? sw.z : sw.x, second = (e & 1) ? sw.w : sw.y;
                        const float2 x = (e >> 1) ? x1 : x0;
                        int total = c[e];
                        if (T::SPLIT16) {
                            const int packed = __float_as_int(second);
                            total = static_cast<int>(static_cast<int16_t>(packed & 0xFFFF)) * c[e] + (packed >> 16) * c1[e] +
                                    (MAGIC ? ARES_MM_MAGIC_BITS : 0);
                        }
                        if (MAGIC) {
                            const float u = fmaf(__int_as_float(total), scale, (e & 1) ? neg1 : neg0);
                            acc[mi][e] = fmaf(u, x.x, acc[mi][e]);
                        } else {
                            acc[mi][e] = fmaf(static_cast<float>(total), scale * x.x, acc[mi][e]);
                        }
                        if (T::HAS_MIN) acc[mi][e] = fmaf(-second, x.y, acc[mi][e]);
                    }
                }
            }
        }
    }
#pragma unroll
    for (int mi = 0; mi < MT; mi++) {
#pragma unroll
        for (int e = 0; e < 4; e++) {
            const uint32_t b = mi * 16 + g + (e >> 1) * 8, r = row0 + 2 * t + (e & 1);
            if (b < n_batch && r < n_out) y[static_cast<size_t>(b) * n_out + r] = acc[mi][e];
        }
    }
}
#endif
