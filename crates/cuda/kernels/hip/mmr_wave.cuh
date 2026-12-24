// The kernels over the device layouts (mmr.cuh) on AMD's cards: the same grids, parts of K and
// arguments as NVIDIA's, with the products in the cards' own order (products.cuh).
//
// A layout `T` gives a lane its share of a tile of 16 weight rows (AresWaveCodes, hip/mmr_codes_wave.cuh):
//   open_warp(Warp&, w, n_out, n_in, tile, lane)   where the lane's share of the tile lies
//   open(Tile&, const Warp&, sb)                   to start at super-block sb: asks for its first step
//   super_block(Tile&, const Warp&, sb)            before step 4 sb
//   begin<j>(Tile&, const Warp&, step)             asks for the codes of the next step
//   fragment<j, kk>(Tile&, const Warp&, AresWaveF16&)   the weights of slab kk of step j
//
// Nothing copies beside the products here (there is no `cp.async`): what a step reads is asked for
// one step ahead, in registers.
#pragma once

#include <type_traits>

#include "mm_wave.cuh"

// y = W x for 17 and more activation rows: `ares_mmr` with NB fragments of 8 rows as NB / 2 tiles of 16.
template <class T, int WM, int TA, int NB>
static __device__ __forceinline__ void ares_mmr_wave(
    const uint8_t* __restrict__ w, const __half* __restrict__ ax, float* __restrict__ y,
    uint32_t n_in, uint32_t n_out, uint32_t n_batch, uint32_t wt, uint32_t bt, size_t pitch, const float* row_scale) {
    static_assert(NB % 2 == 0, "tiles of 16 activation rows");
    constexpr int NT = WM * 32, NW = NB / 2, J = NB * 8;
    constexpr int STAGES = 2;  // the step that is multiplied and the one that is stored
    constexpr int PITCH = 64 * 2 + 16;
    constexpr int PIECES = J * 8;  // pieces of 16 bytes of activations per step
    constexpr int BI = (PIECES + NT - 1) / NT;
    const uint32_t tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const uint32_t col0 = bt * J;
    const uint32_t n_tiles = (n_out + 15) / 16, n_steps = n_in / 64, n_sb = n_in / 256;
    const uint32_t tile0 = (wt * WM + warp) * TA;
    const uint32_t lds = ares_hip_lds(ares_dyn_smem);

    // The tiles past the end of the matrix repeat the last one; their results are not written.
    typename T::Warp wp[TA];
    typename T::Tile tl[TA];
#pragma unroll
    for (int a = 0; a < TA; a++) {
        T::open_warp(wp[a], w, n_out, n_in, min(tile0 + a, n_tiles - 1), lane);
        T::open(tl[a], wp[a], 0);
    }

    // Piece i of a step is the part i % 8 of row i / 8; thread tid moves the pieces tid + u NT.
    // Rows past the end of the batch are zeros.
    const __half* b_src[BI];
    bool b_on[BI];
#pragma unroll
    for (int u = 0; u < BI; u++) {
        const uint32_t c = (tid + u * NT) / 8;
        b_src[u] = ax + static_cast<size_t>(min(col0 + c, n_batch - 1)) * pitch + 8 * (tid % 8);
        b_on[u] = tid + u * NT < PIECES && col0 + c < n_batch;
    }
    uint4 held[BI];
    auto fetch_acts = [&](uint32_t step) {
#pragma unroll
        for (int u = 0; u < BI; u++) {
            held[u] = b_on[u] ? *reinterpret_cast<const uint4*>(b_src[u] + 64 * step) : make_uint4(0, 0, 0, 0);
        }
    };
    auto store_acts = [&](uint32_t step) {
        const uint32_t dst = lds + (step % STAGES) * J * PITCH + (tid / 8) * PITCH + 16 * (tid % 8);
#pragma unroll
        for (int u = 0; u < BI; u++) {
            if (tid + u * NT < PIECES) {
                *reinterpret_cast<ARES_HIP_LDS uint4*>(dst + u * (NT / 8) * PITCH) = held[u];
            }
        }
    };
    fetch_acts(0);
    store_acts(0);

    AresWaveSums acc[TA][NW];
    ares_mm_wave_zero(acc);
    for (uint32_t sb = 0; sb < n_sb; sb++) {
#pragma unroll
        for (int a = 0; a < TA; a++) {
            T::super_block(tl[a], wp[a], sb);
        }
        auto step_fn = [&](auto jc) {
            constexpr int j = decltype(jc)::value;
            const uint32_t step = sb * 4 + j;
            __syncthreads();
            if (step + 1 < n_steps) {
                fetch_acts(step + 1);
            }
#pragma unroll
            for (int a = 0; a < TA; a++) {
                T::template begin<j>(tl[a], wp[a], step);
            }
            const uint32_t b_base = lds + (step % STAGES) * J * PITCH + ares_wave_row(lane) * PITCH;
            auto slab = [&](auto kc) {
                constexpr int kk = decltype(kc)::value;
                AresWaveF16 weights[TA];
#pragma unroll
                for (int a = 0; a < TA; a++) {
                    T::template fragment<j, kk>(tl[a], wp[a], weights[a]);
                }
#pragma unroll
                for (int ni = 0; ni < NW; ni++) {
                    const AresWaveF16 acts = ares_wave_load_f16(b_base + ni * 16 * PITCH + kk * 32, lane);
#pragma unroll
                    for (int a = 0; a < TA; a++) {
                        ares_wave_mul(acc[a][ni], acts, weights[a]);
                    }
                }
            };
            slab(std::integral_constant<int, 0>{});
            slab(std::integral_constant<int, 1>{});
            slab(std::integral_constant<int, 2>{});
            slab(std::integral_constant<int, 3>{});
            if (step + 1 < n_steps) {
                store_acts(step + 1);
            }
        };
        step_fn(std::integral_constant<int, 0>{});
        step_fn(std::integral_constant<int, 1>{});
        step_fn(std::integral_constant<int, 2>{});
        step_fn(std::integral_constant<int, 3>{});
    }
    ares_mm_wave_store(acc, y, tile0 * 16, col0, n_out, n_batch, row_scale, lane);
}

// y = W x for up to 8 NB activation rows (`ares_mmr_few`), PARTS parts of K each summed from zero
// and added in order, so that no bit depends on the launch. Every lane reads its activations from
// memory itself, a step ahead: the 16 rows of a step are 2 KB, each byte read once a wave (twice
// where a lane holds all 16 values of a slab), and the first cache serves them. `sums` is the
// address in LDS of the parts the warps of a block hand to each other.
template <class T, int BW, int NB, int PARTS>
static __device__ __forceinline__ void ares_mmr_few_wave(
    const uint8_t* __restrict__ w, const __half* __restrict__ ax, float* __restrict__ y,
    uint32_t n_in, uint32_t n_out, uint32_t n_batch, uint32_t log2_warps, size_t pitch, const float* row_scale, uint32_t sums) {
    static_assert(NB == 1 || NB == 2, "one tile of 16 activation rows, or half of one");
    constexpr uint32_t ROWS = NB * 8, OUT = ROWS * 16;
    const uint32_t warps = 1u << log2_warps;
    const uint32_t tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const uint32_t slot = warp >> log2_warps, kw = warp & (warps - 1);
    const uint32_t n_tiles = (n_out + 15) / 16, n_sb = n_in / 256;
    const uint32_t tile = blockIdx.x * (BW >> log2_warps) + slot;
    const uint32_t pa = kw * (PARTS >> log2_warps), pb = pa + (PARTS >> log2_warps);

    // A tile past the end of the matrix repeats the last one; its results are not written.
    typename T::Warp wp;
    typename T::Tile tl;
    T::open_warp(wp, w, n_out, n_in, min(tile, n_tiles - 1), lane);
    wp.sb_end = pb * n_sb / PARTS;
    const uint32_t first_sb = pa * n_sb / PARTS, end_step = 4 * wp.sb_end;

    // The activations of the step in work and of the next, by the parity of the step. Rows past
    // the batch repeat its last one: they reach only outputs that are not written.
    const __half* const arow = ax + static_cast<size_t>(min(ares_wave_row(lane), n_batch - 1)) * pitch + ares_wave_k0(lane);
    AresWaveF16 acts[2][4];
    auto fetch_acts = [&](uint32_t step, int set) {
#pragma unroll
        for (int kk = 0; kk < 4; kk++) {
#pragma unroll
            for (int v = 0; v < ARES_WAVE_K / 8; v++) {
                const uint4 x = *reinterpret_cast<const uint4*>(arow + 64 * step + 16 * kk + 8 * v);
                acts[set][kk].w[4 * v] = x.x;
                acts[set][kk].w[4 * v + 1] = x.y;
                acts[set][kk].w[4 * v + 2] = x.z;
                acts[set][kk].w[4 * v + 3] = x.w;
            }
        }
    };
    if (4 * first_sb < end_step) {
        T::open(tl, wp, first_sb);
        fetch_acts(4 * first_sb, 0);
    }

    AresWaveSums total[1][1];
    ares_mm_wave_zero(total);
    sums += slot * PARTS * OUT * 4;
    for (uint32_t p = pa; p < pb; p++) {
        AresWaveSums acc = ares_wave_zero();
        for (uint32_t sb = p * n_sb / PARTS; sb < (p + 1) * n_sb / PARTS; sb++) {
            T::super_block(tl, wp, sb);
            auto step_fn = [&](auto jc) {
                constexpr int j = decltype(jc)::value;
                const uint32_t step = sb * 4 + j;
                T::template begin<j>(tl, wp, step);
                if (step + 1 < end_step) {
                    fetch_acts(step + 1, (j + 1) % 2);
                }
                auto slab = [&](auto kc) {
                    constexpr int kk = decltype(kc)::value;
                    AresWaveF16 weights;
                    T::template fragment<j, kk>(tl, wp, weights);
                    ares_wave_mul_rows(acc, acts[j % 2][kk], weights, n_batch);
                };
                slab(std::integral_constant<int, 0>{});
                slab(std::integral_constant<int, 1>{});
                slab(std::integral_constant<int, 2>{});
                slab(std::integral_constant<int, 3>{});
            };
            step_fn(std::integral_constant<int, 0>{});
            step_fn(std::integral_constant<int, 1>{});
            step_fn(std::integral_constant<int, 2>{});
            step_fn(std::integral_constant<int, 3>{});
        }
        // One warp on a tile adds the parts in registers, in order; otherwise they are kept apart
        // for the sum below, the sum of activation row c and weight row r at 16 c + r.
        if (log2_warps == 0) {
#pragma unroll
            for (int e = 0; e < 8; e++) {
                total[0][0][e] = p == 0 ? acc[e] : total[0][0][e] + acc[e];
            }
        } else {
#pragma unroll
            for (int e = 0; e < 8; e++) {
                const uint32_t c = ares_wave_out(e, lane);
                if (c < ROWS) {
                    reinterpret_cast<ARES_HIP_LDS float*>(sums)[p * OUT + c * 16 + ares_wave_col(lane)] = acc[e];
                }
            }
        }
    }
    if (log2_warps == 0) {
        ares_mm_wave_store(total, y, tile * 16, 0, n_out, n_batch, row_scale, lane);
        return;
    }
    __syncthreads();
    // The warps of the tile take every `warps`-th group of 32 of the outputs.
    for (uint32_t o = kw * 32 + lane; o < OUT; o += warps * 32) {
        const ARES_HIP_LDS float* const part = reinterpret_cast<const ARES_HIP_LDS float*>(sums);
        float sum = part[o];
        for (uint32_t p = 1; p < PARTS; p++) {
            sum += part[p * OUT + o];
        }
        const uint32_t c = o / 16, r = tile * 16 + o % 16;
        if (r < n_out && c < n_batch) {
            y[static_cast<size_t>(c) * n_out + r] = sum * row_scale[c];
        }
    }
}
