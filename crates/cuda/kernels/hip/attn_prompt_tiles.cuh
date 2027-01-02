// The prompt kernel (attn_prompt.cuh) in the order of AMD's matrix cores (tiles.cuh): the same
// items, chunks, decoders and online softmax; the two products are S^T = K Q^T and
// O^T = V^T P^T, in which a lane is one vector.
//
// Otherwise than on NVIDIA's cards:
// - The kernels with integer scores (`p128i`) are this kernel too, with K decoded to f16. AMD's
//   matrix cores take 16 values of K a product whatever their type, so scores of 15-bit queries
//   would be twice the products. (Turing's kernels at a head size of 256 do the same.)
// - O is summed in f32 on the matrix cores: that costs no more than f16 there.
// - V's tile is stored across, [cells / 16][value][16 cells], when it is decoded.
//
// Shared memory: the queries [vectors][D] and the K tile [32][D], both swizzled as in
// attn_prompt.cuh (piece p of row r at p ^ (r & 7)), and the V tile, all f16: `prompt_smem_bytes`
// without integer scores, which is no more than the host asks for.
#pragma once

#include "attn_tiles.cuh"

// The words of a stored group from its first byte, which is 2-byte aligned: `prompt_load` and
// `prompt_realign` in one, as AMD's loads take any even address.
template <int BYTES>
static __device__ __forceinline__ void attn_load_group(const uint8_t* p, uint32_t (&w)[PROMPT_RAW_WORDS]) {
    constexpr int WHOLE = BYTES / 4;
    static_assert(BYTES % 4 == 2 && WHOLE < PROMPT_RAW_WORDS, "group size");
#pragma unroll
    for (int i = 0; i < PROMPT_RAW_WORDS; ++i) w[i] = i < WHOLE ? reinterpret_cast<const attn_u32_any*>(p)[i] : 0u;
    w[WHOLE] = ld_u16(p + 4 * WHOLE);
}

static __device__ __forceinline__ void attn_load_group_any(int fmt, const uint8_t* p, uint32_t (&w)[PROMPT_RAW_WORDS]) {
    switch (fmt) {
        case FMT_Q8: attn_load_group<34>(p, w); break;
        case FMT_Q7: attn_load_group<30>(p, w); break;
        case FMT_Q6: attn_load_group<26>(p, w); break;
        case FMT_Q5: attn_load_group<22>(p, w); break;
        default: attn_load_group<18>(p, w); break;
    }
}

// `prompt_decode_halves` into the tile stored across: values 32 g .. 32 g + 31 of cell `slot`.
template <int BITS, int D>
static __device__ __forceinline__ void attn_group_across(
    const uint32_t (&w)[PROMPT_RAW_WORDS], __half* tile, int slot, int g) {
    const __half2 sc = __half2half2(__ushort_as_half((unsigned short)(w[0] & 0xffffu)));
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const uint2 a = prompt_halves4<BITS>(prompt_offset4<BITS>(w, 2 * p), sc);
        const uint2 b = prompt_halves4<BITS>(prompt_offset4<BITS>(w, 2 * p + 1), sc);
        attn_store_across<D>(tile, slot, 32 * g + 8 * p, make_uint4(a.x, a.y, b.x, b.y));
    }
}

template <int D>
static __device__ __forceinline__ void attn_group_across_any(
    int fmt, const uint32_t (&w)[PROMPT_RAW_WORDS], __half* tile, int slot, int g) {
    switch (fmt) {
        case FMT_Q8: attn_group_across<8, D>(w, tile, slot, g); break;
        case FMT_Q7: attn_group_across<7, D>(w, tile, slot, g); break;
        case FMT_Q6: attn_group_across<6, D>(w, tile, slot, g); break;
        case FMT_Q5: attn_group_across<5, D>(w, tile, slot, g); break;
        default: attn_group_across<4, D>(w, tile, slot, g); break;
    }
}

template <int D, bool SLIDING>
static __device__ ARES_HIP_INLINE void attn_prompt_tiles(
    const AttnItem* items, const uint32_t* ranges, const AttnRow* rows, const uint32_t* row_ids,
    const uint32_t* tables, const uint8_t* exact_pool, const uint8_t* conv_pool,
    const uint8_t* far_pool, const uint8_t* /*far_blocks*/, const float* q, const float* gate, float* out, float* st_acc,
    float* st_lse, uint64_t cfg, float scale_log2) {
    constexpr int VECS = 16 * prompt_warps<D>(), NT = prompt_warps<D>() * 32;
    constexpr int C = PROMPT_CHUNK, GROUPS = D / 32, TILES = D / 16, N = ATTN_TILES_IN_FLIGHT(D);
    constexpr int UNITS = 2 * C * GROUPS, PER = UNITS / NT;  // groups to decode a chunk, a thread's
    static_assert((PER == 1 || PER % 2 == 0) && UNITS % NT == 0, "units per thread");
    extern __shared__ __align__(16) uint8_t smem[];
    __half* Qs = reinterpret_cast<__half*>(smem);
    __half* Kt = Qs + VECS * D;
    __half* Vt = Kt + C * D;

    const AttnItem it = items[blockIdx.x];
    const AttnGeo g = attn_geo(cfg);
    const int tid = threadIdx.x, warp = ares_hip_uniform(tid >> 5), lane = tid & 31;
    const int half = lane >> 4, vec = warp * 16 + (lane & 15);
    const bool conv = (it.flags & ITEM_CONVERTED) != 0;
    const int kf = conv ? g.kf : FMT_F16, vf = conv ? g.vf : FMT_F16;
    const int G = g.G;
    const int nvec = (int)it.n_rows * G;
    const bool k_mean = conv && fmt_has_mean(g.kf), v_mean = conv && fmt_has_mean(g.vf);
    const size_t head_c = (size_t)it.kv_head * g.head_c;
    const size_t head_e = (size_t)it.kv_head * g.head_e;
    const uint32_t start = ranges[it.ranges_off], end = start + it.total;

    // ---- the lane's vector: the newest cell it sees and, in a sliding window, the oldest
    const uint32_t pos = vec < nvec ? rows[row_ids[it.row0 + vec / G]].pos : 0xffffffffu;
    const uint32_t lim = (it.flags & ITEM_CAUSAL) ? pos : 0xffffffffu;
    const uint32_t low = SLIDING && vec < nvec && pos + 1 > it.window ? pos + 1 - it.window : 0u;
    // over the warp: chunks between these two need no mask
    uint32_t lim_min = lim, low_max = low;
#pragma unroll
    for (int h = 1; h < 16; h <<= 1) {
        lim_min = min(lim_min, __shfl_xor_sync(0xffffffffu, lim_min, h));
        if (SLIDING) low_max = max(low_max, __shfl_xor_sync(0xffffffffu, low_max, h));
    }
    lim_min = ares_hip_uniform(lim_min);
    low_max = ares_hip_uniform(low_max);

    // ---- the warp's 16 queries: scaled, rotated where K is, f16; four rows in flight at once
    for (int v0 = warp * 16; v0 < warp * 16 + 16; v0 += 4) {
        float x[4][GROUPS];
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int v = v0 + u;
#pragma unroll
            for (int gi = 0; gi < GROUPS; ++gi) x[u][gi] = 0.0f;
            if (v < nvec) {
                const size_t head = (size_t)(g.head0 + it.kv_head) * G + v % G;
                const float* src = q + ((size_t)row_ids[it.row0 + v / G] * g.kv_total * G + head) * D + lane;
#pragma unroll
                for (int gi = 0; gi < GROUPS; ++gi) x[u][gi] = src[gi * 32];
            }
        }
        const bool turned = conv && fmt_rotated(g.kf);
#pragma unroll
        for (int u = 0; u < 4; ++u) {
#pragma unroll
            for (int gi = 0; gi < GROUPS; ++gi) {
                const float y = turned ? rotate32(x[u][gi], lane) : x[u][gi];
                Qs[swz<D>(v0 + u, gi * 32 + lane)] = __float2half_rn(y * scale_log2);
            }
        }
    }

    // ---- the stored rows of a chunk: unit u is side u / (C GROUPS), row (u % (C GROUPS)) / GROUPS,
    // group u % GROUPS; a thread takes `PER` of them
    const int n_chunks = (int)((it.total + C - 1) / C);
    auto entry_of = [&](uint32_t cell) ARES_HIP_INLINE -> uint32_t { return tables[it.table + cell / ATTN_TILE_CELLS]; };
    const int rbk = GROUPS * fmt_group_bytes(kf), rbv = GROUPS * fmt_group_bytes(vf);
    uint32_t raw[PER][PROMPT_RAW_WORDS];
    auto unit_of = [&](int t, int i, int& side, int& row, int& grp) ARES_HIP_INLINE {
        const int u = t + i * NT;
        // (the same for a whole warp, and with several units a thread known from `i`)
        side = PER > 1 ? (i >= PER / 2 ? 1 : 0) : ares_hip_uniform(u / (C * GROUPS));
        row = (u % (C * GROUPS)) / GROUPS;
        grp = u % GROUPS;
    };
    auto stored = [&](uint32_t cell, int side, int grp) ARES_HIP_INLINE -> const uint8_t* {
        const uint32_t ent = entry_of(cell), r = cell % ATTN_TILE_CELLS;
        if (!conv) {
            return exact_pool + (size_t)ent * g.entry_e + head_e + (size_t)side * ATTN_TILE_CELLS * 2 * D +
                   (size_t)r * 2 * D + grp * 64;
        }
        const uint8_t* head = conv_entry(conv_pool, far_pool, ent & ~ATTN_CONVERTED_BIT, g.entry_c) + head_c;
        return side == 0 ? head + g.k_rows_off + (size_t)r * rbk + grp * fmt_group_bytes(kf)
                         : head + g.v_rows_off + (size_t)r * rbv + grp * fmt_group_bytes(vf);
    };
    // the quantized groups of chunk c into registers, where they arrive while the products run
    auto prefetch = [&](int c) ARES_HIP_INLINE {
        const int t = ares_tile_anew(tid);
#pragma unroll
        for (int i = 0; i < PER; ++i) {
            int side, row, grp;
            unit_of(t, i, side, row, grp);
            const int f = side == 0 ? kf : vf;
            const uint32_t cell = start + (uint32_t)c * C + row;
            if (f != FMT_F16 && cell < end) attn_load_group_any(f, stored(cell, side, grp), raw[i]);
        }
    };
    // the thread's units of chunk c into the tiles, zero past the range; f16 is read here
    auto fill = [&](int c) ARES_HIP_INLINE {
        const int t = ares_tile_anew(tid);
#pragma unroll
        for (int i = 0; i < PER; ++i) {
            int side, row, grp;
            unit_of(t, i, side, row, grp);
            const int f = side == 0 ? kf : vf;
            const uint32_t cell = start + (uint32_t)c * C + row;
            if (f != FMT_F16 && cell < end) {
                if (side == 0) {
                    prompt_decode_halves_any<D>(f, raw[i], Kt, row, grp);
                } else {
                    attn_group_across_any<D>(f, raw[i], Vt, row, grp);
                }
                continue;
            }
            uint4 w[4];
#pragma unroll
            for (int p = 0; p < 4; ++p) w[p] = make_uint4(0, 0, 0, 0);
            if (cell < end) {
                const uint4* src = reinterpret_cast<const uint4*>(stored(cell, side, grp));
#pragma unroll
                for (int p = 0; p < 4; ++p) w[p] = src[p];
            }
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                if (side == 0) {
                    *reinterpret_cast<uint4*>(Kt + swz<D>(row, 32 * grp + 8 * p)) = w[p];
                } else {
                    attn_store_across<D>(Vt, row, 32 * grp + 8 * p, w[p]);
                }
            }
        }
    };

    // ---- state of the lane: the vector's running max (base 2), its part of the sum, 8 values
    // of every 16 of the output, the weights of the current tile's cells (V mean), and the
    // query's product with the current tile's K mean
    AresTileC o[TILES];
#pragma unroll
    for (int dt = 0; dt < TILES; ++dt) o[dt] = ares_tile_zero();
    float m = -INFINITY, l = 0.0f, w_tile = 0.0f, k_dot = 0.0f;
    uint32_t cur_ent = 0xffffffffu;
    const bool warp_active = warp * 16 < nvec;
    const uint32_t qat = smem_addr(Qs) + (uint32_t)vec * (2 * D), kat = smem_addr(Kt), vat = smem_addr(Vt);
    // piece `p` (8 values) of the swizzled row `row` at `at`: written so that the pieces 8 apart
    // share an address and differ by the offset of the load
    auto piece_at = [&](uint32_t at, int row, int p) ARES_HIP_INLINE -> uint32_t {
        return at + (uint32_t)(((p & 7) ^ (row & 7)) * 16) + (uint32_t)((p >> 3) * 128);
    };
    auto mean_of = [&](uint32_t ent) ARES_HIP_INLINE -> const uint8_t* {
        return conv_entry(conv_pool, far_pool, ent & ~ATTN_CONVERTED_BIT, g.entry_c) + head_c;
    };
    auto flush_mean = [&]() ARES_HIP_INLINE {
        attn_add_mean<D>(o, w_tile + __shfl_xor_sync(0xffffffffu, w_tile, 16), mean_of(cur_ent) + g.v_mean_off);
        w_tile = 0.0f;
    };
    // a new tile: the V mean of the one before, the product of the queries with this one's K mean,
    // half of the values in each lane of the vector
    auto new_tile = [&](uint32_t ent) ARES_HIP_INLINE {
        if (v_mean && cur_ent != 0xffffffffu) flush_mean();
        cur_ent = ent;
        if (k_mean) {
            const uint8_t* mk = mean_of(ent);
            float sum = 0.0f;
#pragma unroll 4
            for (int j = 0; j < TILES; ++j) {
                const int p = 2 * j + half;
                const ares_tile_half8 a = ares_tile_load8(piece_at(qat, vec, p));
                const ares_tile_half8 b = *reinterpret_cast<const ares_tile_half8*>(mk + p * 16);
#pragma unroll
                for (int k = 0; k < 8; ++k) sum = fmaf(static_cast<float>(a[k]), static_cast<float>(b[k]), sum);
            }
            k_dot = sum + __shfl_xor_sync(0xffffffffu, sum, 16);
        }
    };

    prefetch(0);
    for (int c = 0; c < n_chunks; ++c) {
        const uint32_t c0 = start + (uint32_t)c * C;
        __syncthreads();  // every warp is done with the tiles of the previous chunk
        fill(c);
        if (warp_active && (c == 0 || c0 % ATTN_TILE_CELLS == 0)) new_tile(entry_of(c0));
        if (c + 1 < n_chunks) prefetch(c + 1);
        __syncthreads();  // the tiles are complete
        if (!warp_active) continue;

        // S^T = K Q^T, 32 cells x 16 vectors
        AresTileC s[2] = {ares_tile_zero(), ares_tile_zero()};
#pragma unroll
        for (int ks = 0; ks < TILES; ++ks) {
            const AresTileB b = ares_tile_column_at([&](int piece) ARES_HIP_INLINE -> uint32_t {
                return piece_at(qat, vec, 2 * ks + piece);
            });
            ares_tile_products<2>(
                [&](int t) ARES_HIP_INLINE -> AresTileC& { return s[t]; },
                [&](int t, int row, int piece) ARES_HIP_INLINE -> uint32_t {
                    return piece_at(kat + (uint32_t)row * (2 * D), row, 2 * ks + piece) + (uint32_t)(t * 32 * D);
                },
                [&](int) ARES_HIP_INLINE { return b; });
        }
        // the mean term, the mask, the online softmax over the 32 cells
        const bool mask = c0 + C - 1 > lim_min || c0 + C > end || (SLIDING && c0 < low_max);
        float cmax = -INFINITY;
#pragma unroll
        for (int t = 0; t < 2; ++t) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                float a = s[t][i] + k_dot;
                if (mask) {
                    const uint32_t cell = c0 + t * 16 + ares_tile_row(i, half);
                    a = (cell < end && cell <= lim && (!SLIDING || cell >= low)) ? a : -INFINITY;
                }
                s[t][i] = a;
                cmax = fmaxf(cmax, a);
            }
        }
        const float nm = fmaxf(m, fmaxf(cmax, __shfl_xor_sync(0xffffffffu, cmax, 16)));
        const float u = nm == -INFINITY ? 0.0f : nm;
        const float alpha = exp2f(m - u);  // exp2(-inf) = 0
        m = nm;
        float sum = 0.0f;
#pragma unroll
        for (int t = 0; t < 2; ++t) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                s[t][i] = exp2f(s[t][i] - u);
                sum += s[t][i];
            }
        }
        l = l * alpha + sum;
        w_tile = w_tile * alpha + sum;
        // The running maximum rarely moves once it has settled: then nothing is rescaled.
        if (!__all_sync(0xffffffffu, alpha == 1.0f)) {
#pragma unroll
            for (int dt = 0; dt < TILES; ++dt) o[dt] = o[dt] * alpha;
        }
        // O^T += V^T P^T
#pragma unroll
        for (int t = 0; t < 2; ++t) {
            const AresTileB weights = ares_tile_column_of(s[t]);
#pragma unroll
            for (int dt = 0; dt < TILES; dt += N) {
                ares_tile_products<N>(
                    [&](int n) ARES_HIP_INLINE -> AresTileC& { return o[dt + n]; },
                    [&](int n, int row, int piece) ARES_HIP_INLINE -> uint32_t {
                        return vat + (uint32_t)row * 32 + (uint32_t)((t * D + (dt + n) * 16) * 32 + piece * 16);
                    },
                    [&](int) ARES_HIP_INLINE { return weights; });
            }
        }
    }
    if (!warp_active) return;
    if (v_mean && cur_ent != 0xffffffffu) flush_mean();

    // ---- the end of the item: normalize, un-rotate, write
    l += __shfl_xor_sync(0xffffffffu, l, 16);
    const float inv = l > 0.0f ? 1.0f / l : 0.0f;
#pragma unroll
    for (int dt = 0; dt < TILES; ++dt) o[dt] = o[dt] * inv;
    if (conv && fmt_rotated(g.vf)) {
#pragma unroll
        for (int gi = 0; gi < GROUPS; ++gi) ares_tile_rotate32(o[2 * gi], o[2 * gi + 1]);
    }
    if (vec >= nvec) return;
    const size_t row = row_ids[it.row0 + vec / G];
    const int hl = it.kv_head * G + vec % G;
    const bool final = (it.flags & ITEM_FINAL) != 0;
    const size_t line = final ? row * g.kv_total * G + (size_t)(g.head0 * G + hl)
                              : (size_t)(rows[row].slot_base + it.slot) * (g.H * G) + hl;
    float* dst = (final ? out : st_acc) + line * D;
    const bool gated = final && gate != nullptr;
#pragma unroll
    for (int dt = 0; dt < TILES; ++dt) {
        if (gated) {
            AresTileC gt;
#pragma unroll
            for (int i = 0; i < 8; ++i) gt[i] = gate[line * D + dt * 16 + ares_tile_row(i, half)];
#pragma unroll
            for (int i = 0; i < 8; ++i) o[dt][i] = o[dt][i] * (1.0f / (1.0f + expf(-gt[i])));
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) dst[dt * 16 + ares_tile_row(i, half)] = o[dt][i];
    }
    if (!final && half == 0) st_lse[line] = l > 0.0f ? m + log2f(l) : -INFINITY;
}
