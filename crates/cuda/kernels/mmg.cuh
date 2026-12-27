// The gang kernels: a quantized matrix in the file's layout times many activation rows (from a
// few hundred on), where every weight is decoded once a launch and not once for each tile of
// activations.
//
// Why a third family
// ------------------
// A block of the tile kernels (mm.cuh) decodes the weights of its tile itself. A tile takes 128
// activation rows, so a step of 512 rows decodes the matrix four times and one of 1024 eight
// times, and a wider step is no faster a row. For the types with a codebook the decoding is a
// third to a half of the time. Here the blocks that need the same 128 weight rows decode them
// together, once, into memory that stays in L2, and then each multiplies them with its own 128
// activation rows. To unpack the weights once a step is the order of work of Strata
// (https://github.com/EssEnn/strata, MIT); no code is taken from it. The products are those of
// ares_mm_i8 and ares_mm_f16, in the same order, so the outputs are the same bits, and which
// family runs is a matter of time alone (src/kernels/gang.rs measures it).
//
// How the blocks work together
// ----------------------------
// - A block takes a ticket from a counter. The tickets go through the activation tiles of the
//   first weight tile, then through those of the second, and so on: ticket / activation tiles is
//   its weight tile, the rest its activation tile.
// - The blocks of a weight tile claim pieces of it from a counter, decode them and store them in
//   a slot of a ring. When no piece is left they wait until every piece is stored.
// - They multiply. The last thing a block does is to say that it is done with the slot, which the
//   blocks of a later weight tile wait for before they write there.
//
// No order in which the device starts the blocks can hold them up: a block waits only for blocks
// of lower tickets, or for pieces that others have claimed, and whoever has a ticket or a claim
// runs already. A wait that lasts seconds all the same (ARES_GANG_SPINS) ends: the block writes
// ARES_GANG_STUCK into the step's status word, every other wait ends with it, and the step
// after reports it (the outputs are wrong then).
//
// The order of memory (PTX ISA, "Memory Consistency Model"): `bar.sync` synchronizes the threads
// of a block, a fence and then an atomic write are a release pattern, a load with .acquire is an
// acquire pattern, and causality is transitive over the three. So the stores of a block's threads
// are seen by the threads of another when the first block goes through a barrier, then its thread
// 0 through a fence and an atomic add, and the second block's thread 0 through an acquiring load
// that sees the add, then its block through a barrier. `cp.async` is a weak operation of the same
// (generic) proxy and is asked for after that barrier.
//
// The ring
// --------
// A slot holds 128 weight rows in the order in which the lanes of the product read them, the
// fragments of `mma`, so that a warp stores and loads whole lines: L2 of an RTX 4070 takes 1230
// GB/s of such stores and 400 of stores 64 bytes apart. In a slot lie 8 tiles of 16 rows one
// behind the other, each
//   int8   1024 bytes of codes for every 64 values, then, behind the codes of all values, 256
//          bytes of scale entries for every 64 values: 1.25 bytes a weight;
//   f16    2048 bytes for every 64 values: 2 bytes a weight.
// Another format of the tensor cores (FP8, FP4) would be another slot: its bytes, how a piece is
// stored and how a step is multiplied.
//
// Not built for Turing, which has no copy that runs beside the products and too little shared
// memory for the f16 kernels, nor for AMD's cards.
#pragma once

#include "mm.cuh"

// The tile of a block: weight rows and activation rows; its warps, 4 x 2, each with 32 weight
// rows and 64 activation rows; the steps of 64 values that are in shared memory at once.
#define ARES_GANG_ROWS 128
#define ARES_GANG_THREADS 256
#define ARES_GANG_STAGES 3
// A piece is this many groups of 256 values in a row.
#define ARES_GANG_SPAN 4
// The looks at a word before a wait is given up: about 5 seconds.
#define ARES_GANG_SPINS 4000000
// The state of a launch: the next ticket, whether a wait was given up, then, from this word on,
// three counters for every weight tile: the pieces claimed, the pieces stored, the blocks done.
#define ARES_GANG_STATE_WORDS 32
// The bit of the step's status word (beside ATTN_STATUS_*, attn_codec.cuh).
#define ARES_GANG_STUCK 0x100u

static __device__ __forceinline__ uint32_t ares_gang_look(const uint32_t* p) {
    uint32_t v;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

// Waits (one thread of a block) until the counter at `word` is at least `least`.
static __device__ __forceinline__ void ares_gang_wait(const uint32_t* word, uint32_t least, uint32_t* state, uint32_t* status) {
    for (uint32_t n = 1; ares_gang_look(word) < least; n++) {
        if ((n & 1023) == 0 && ares_gang_look(state + 1) != 0) {
            return;
        }
        if (n >= ARES_GANG_SPINS) {
            atomicOr(state + 1, 1u);
            atomicOr(status, ARES_GANG_STUCK);
            return;
        }
    }
}

// What a block knows of its launch.
struct AresGang {
    uint32_t wt, bt;           // its weight tile and its activation tile
    uint32_t n_bt;             // the activation tiles
    uint32_t tiles16;          // the tiles of 16 weight rows its weight tile has
    uint32_t *claim, *ready, *done;  // the counters of its weight tile
};

// Takes a ticket. `word` is a word of shared memory.
static __device__ __forceinline__ AresGang ares_gang_enter(uint32_t* state, uint32_t* word, uint32_t n_out, uint32_t n_batch) {
    if (threadIdx.x == 0) {
        *word = atomicAdd(state, 1u);
    }
    __syncthreads();
    const uint32_t n_wt = (n_out + ARES_GANG_ROWS - 1) / ARES_GANG_ROWS;
    AresGang gang;
    gang.n_bt = (n_batch + ARES_GANG_ROWS - 1) / ARES_GANG_ROWS;
    gang.wt = *word / gang.n_bt;
    gang.bt = *word - gang.wt * gang.n_bt;
    gang.tiles16 = min(static_cast<uint32_t>(ARES_GANG_ROWS / 16), (n_out + 15) / 16 - gang.wt * (ARES_GANG_ROWS / 16));
    gang.claim = state + ARES_GANG_STATE_WORDS + gang.wt;
    gang.ready = gang.claim + n_wt;
    gang.done = gang.ready + n_wt;
    __syncthreads();
    return gang;
}

// Waits until the blocks that had this block's slot before are done with it.
static __device__ __forceinline__ void ares_gang_open(const AresGang& gang, uint32_t slots, uint32_t* state, uint32_t* status) {
    if (gang.wt >= slots) {
        if (threadIdx.x == 0) {
            ares_gang_wait(gang.done - slots, gang.n_bt, state, status);
        }
        __syncthreads();
    }
}

// Says that this block stored `made` pieces of its weight tile and waits for all `pieces`.
static __device__ __forceinline__ void ares_gang_stored(const AresGang& gang, uint32_t made, uint32_t pieces, uint32_t* state, uint32_t* status) {
    __syncthreads();
    if (threadIdx.x == 0) {
        if (made != 0) {
            __threadfence();
            atomicAdd(gang.ready, made);
        }
        ares_gang_wait(gang.ready, pieces, state, status);
    }
    __syncthreads();
}

// Gives the slot back.
static __device__ __forceinline__ void ares_gang_leave(const AresGang& gang) {
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        atomicAdd(gang.done, 1u);
    }
}

// Where the piece of 16 bytes `c` of row `r` lies in a tile of shared memory with rows of 64 or
// 128 bytes: the pieces of a row are swapped so that the eight rows of one `ldmatrix` matrix fall
// into different banks without bytes between the rows.
static __device__ __forceinline__ uint32_t ares_gang_at8(uint32_t r, uint32_t c) {
    return r * 64 + ((c ^ ((r >> 1) & 3)) << 4);
}
static __device__ __forceinline__ uint32_t ares_gang_at16(uint32_t r, uint32_t c) {
    return r * 128 + ((c ^ (r & 7)) << 4);
}

static __device__ __forceinline__ void ares_gang_zero(float (&acc)[2][8][4]) {
#pragma unroll
    for (int i = 0; i < 2; i++) {
#pragma unroll
        for (int j = 0; j < 8; j++) {
#pragma unroll
            for (int e = 0; e < 4; e++) {
                acc[i][j][e] = 0.0f;
            }
        }
    }
}

static __device__ __forceinline__ void ares_gang_fragment(uint32_t (&a)[4], const uint8_t* tile, uint32_t at) {
    const uint4 v = reinterpret_cast<const uint4*>(tile)[at];
    a[0] = v.x;
    a[1] = v.y;
    a[2] = v.z;
    a[3] = v.w;
}

// ---------------------------------------------------------------------------
// The int8 variant: the arithmetic of ares_mm_i8.

// The groups of 256 values a thread decodes at a time.
#define ARES_GANG_WIDTH 2
// Of a group of 256 values of 16 rows in shared memory: the codes, then the scale entries.
#define ARES_GANG_GROUP_BYTES 5120

template <class T>
struct AresGangI8 {
    static constexpr int TILE = ARES_GANG_ROWS * 64, SCALES = ARES_GANG_ROWS * 16;
    // A stage: the codes, the activations, the scales of both.
    static constexpr int STAGE = 2 * TILE + 2 * SCALES;
    // While it unpacks: the claims, the groups of the two halves of the block, the type's table.
    static constexpr int TABLE_AT = 64 + 2 * ARES_GANG_WIDTH * ARES_GANG_GROUP_BYTES;
    static constexpr uint32_t BYTES = ARES_GANG_STAGES * STAGE;
    static_assert(TABLE_AT + T::SMEM_BYTES <= BYTES, "the unpacking fits the memory of the product");
};

// Unpacks what no other block has claimed of the weight tile. The tile is four pairs of 16 rows
// by n_in / 256 groups of values; a piece is ARES_GANG_SPAN of them in a row, of which each half
// of the block takes 16 rows. The loads of the next groups are under way while some are decoded,
// and the next piece is claimed when one begins.
template <class T>
static __device__ __forceinline__ void ares_gang_unpack_i8(
    const uint8_t* __restrict__ w, uint8_t* __restrict__ slot, const AresGang& gang,
    uint32_t n_in, uint32_t n_out, uint32_t* state, uint32_t* status) {
    constexpr int WIDTH = ARES_GANG_WIDTH, SPAN = ARES_GANG_SPAN, TURNS = SPAN / WIDTH, GROUP = ARES_GANG_GROUP_BYTES;
    uint8_t* const sm = ares_dyn_smem;
    uint32_t* const claims = reinterpret_cast<uint32_t*>(sm);
    uint8_t* const table = sm + AresGangI8<T>::TABLE_AT;
    const uint32_t tid = threadIdx.x, lane = tid & 31;
    if constexpr (T::SMEM_BYTES > 0) {
        T::init(table, tid, ARES_GANG_THREADS);
        __syncthreads();
    }
    // This thread decodes item `it` of row `r` of its half's 16 rows, then stores for warp `w4`.
    const uint32_t half = tid / 128, w4 = (tid & 127) >> 5, r = (tid & 127) / 8, it = tid % 8;
    const uint32_t nk = n_in / 256, groups = 4 * nk, pieces = (groups + SPAN - 1) / SPAN;
    const size_t tile16 = static_cast<size_t>(n_in / 64) * 1280, codes16 = static_cast<size_t>(n_in / 64) * 1024;
    uint8_t* const buf = sm + 64 + half * WIDTH * GROUP;
    const size_t row_bytes = static_cast<size_t>(n_in / T::BLOCK_VALUES) * T::BLOCK_BYTES;
    const uint8_t* const w0 = w + static_cast<size_t>(gang.wt) * ARES_GANG_ROWS * row_bytes;
    const uint32_t rows_here = min(static_cast<uint32_t>(ARES_GANG_ROWS), n_out - gang.wt * ARES_GANG_ROWS);
    typename T::Raw raw[2][WIDTH];
    auto ask = [&](uint32_t piece, uint32_t turn, typename T::Raw (&to)[WIDTH]) {
#pragma unroll
        for (int v = 0; v < WIDTH; v++) {
            const uint32_t n = piece * SPAN + turn * WIDTH + v;
            if (piece < pieces && n < groups) {
                const uint32_t pair = n / nk, k = n - pair * nk, row = min((pair * 2 + half) * 16 + r, rows_here - 1);
                to[v] = ares_mm_load<T, true>(w0 + row * row_bytes, k * 4 + (it >> 1), it & 1);
            }
        }
    };
    uint32_t made = 0;
    if (tid == 0) {
        claims[0] = atomicAdd(gang.claim, 1u);
    }
    __syncthreads();
    uint32_t piece = claims[0], round = 1, next = pieces;
    ask(piece, 0, raw[0]);
    while (piece < pieces) {
        made++;
        if (tid == 0) {
            claims[round & 1] = atomicAdd(gang.claim, 1u);
        }
#pragma unroll
        for (int turn = 0; turn < TURNS; turn++) {
            if (turn + 1 < TURNS) {
                ask(piece, turn + 1, raw[1]);
            } else {
                ask(next, 0, raw[1]);
            }
#pragma unroll
            for (int v = 0; v < WIDTH; v++) {
                const uint32_t n = piece * SPAN + turn * WIDTH + v, k = n % nk;
                if (n < groups) {
                    AresMmDec dec;
                    T::decode(raw[0][v], k * 4 + (it >> 1), it & 1, table, dec);
#pragma unroll
                    for (int run = 0; run < 2; run++) {
                        const uint32_t c = 4 * (it >> 1) + ((it & 1) * T::ITEM_STRIDE + run * T::RUN_STRIDE) / 16;
                        *reinterpret_cast<uint4*>(buf + v * GROUP + r * 256 + ((c ^ (r & 7)) << 4)) =
                            make_uint4(dec.w[4 * run], dec.w[4 * run + 1], dec.w[4 * run + 2], dec.w[4 * run + 3]);
                    }
                    reinterpret_cast<float2*>(buf + v * GROUP + 4096)[it * 16 + r] = dec.ent;
                }
            }
            __syncthreads();
            if (turn == 0) {
                next = claims[round & 1];
            }
#pragma unroll
            for (int v = 0; v < WIDTH; v++) {
                const uint32_t n = piece * SPAN + turn * WIDTH + v, pair = n / nk, k = n - pair * nk, tile = pair * 2 + half;
                if (n < groups && tile < gang.tiles16) {
                    uint8_t* const at = slot + tile * tile16;
                    uint4* const dst = reinterpret_cast<uint4*>(at + (k * 4 + w4) * 1024) + lane;
                    const uint32_t rr = (lane & 7) + ((lane >> 3) & 1) * 8;
#pragma unroll
                    for (int kk = 0; kk < 2; kk++) {
                        uint32_t a[4];
                        const uint32_t c = 4 * w4 + 2 * kk + (lane >> 4);
                        ares_ldmatrix_x4(a, buf + v * GROUP + rr * 256 + ((c ^ (rr & 7)) << 4));
                        dst[32 * kk] = make_uint4(a[0], a[1], a[2], a[3]);
                    }
                    reinterpret_cast<float2*>(at + codes16 + (k * 4 + w4) * 256)[lane] =
                        reinterpret_cast<const float2*>(buf + v * GROUP + 4096)[w4 * 32 + lane];
                }
            }
            __syncthreads();
#pragma unroll
            for (int v = 0; v < WIDTH; v++) {
                raw[0][v] = raw[1][v];
            }
        }
        piece = next;
        round++;
    }
    ares_gang_stored(gang, made, pieces, state, status);
}

template <class T>
static __device__ __forceinline__ void ares_gang_i8(
    const uint8_t* __restrict__ w, const int8_t* __restrict__ aq, float* __restrict__ y, uint8_t* __restrict__ ring,
    uint32_t* state, uint32_t* status, uint32_t n_in, uint32_t n_out, uint32_t n_batch, uint32_t slots, float) {
    using Lay = AresGangI8<T>;
    static_assert(!AresFactor<T>::value, "the int8 kernels know no factors");
    constexpr int I = ARES_GANG_ROWS, J = ARES_GANG_ROWS, NT = ARES_GANG_THREADS, STAGES = ARES_GANG_STAGES;
    constexpr int MT = 2, NTL = 8, TILE = Lay::TILE, SCALES = Lay::SCALES;
    constexpr bool MAGIC = T::MAGIC;
    ares_check_smem(Lay::BYTES);
    uint8_t* const sm = ares_dyn_smem;
    const uint32_t tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, wm = warp / 2, wn = warp % 2, g = lane >> 2, t = lane & 3;
    const uint32_t steps = n_in / 64;
    const size_t tile16 = static_cast<size_t>(steps) * 1280, codes16 = static_cast<size_t>(steps) * 1024;

    const AresGang gang = ares_gang_enter(state, reinterpret_cast<uint32_t*>(sm), n_out, n_batch);
    uint8_t* const slot = ring + (gang.wt % slots) * tile16 * (I / 16);
    ares_gang_open(gang, slots, state, status);
    ares_gang_unpack_i8<T>(w, slot, gang, n_in, n_out, state, status);

    const uint32_t row0 = gang.wt * I, col0 = gang.bt * J;
    float acc[MT][NTL][4];
    ares_gang_zero(acc);
    // The pieces of 16 bytes this thread copies a step: two of the codes, two of the
    // activations, and one of the scales of the weights (the first half of the threads) or of
    // the activations. Rows past the matrix read the last tile and are not stored; rows past the
    // batch are zeros.
    const float2* const ds = reinterpret_cast<const float2*>(aq + ares_act_ds_offset(static_cast<size_t>(n_batch) * n_in));
    const uint8_t* w_src[2];
    const int8_t* b_src[2];
    uint32_t b_dst[2];
    bool b_on[2];
#pragma unroll
    for (int u = 0; u < 2; u++) {
        const uint32_t i = tid + u * NT, c = i / 4, s = i % 4;
        w_src[u] = slot + static_cast<size_t>(min(i / 64, gang.tiles16 - 1)) * tile16 + 16 * (i % 64);
        b_src[u] = aq + static_cast<size_t>(min(col0 + c, n_batch - 1)) * n_in + 16 * s;
        b_dst[u] = TILE + ares_gang_at8(c, s);
        b_on[u] = col0 + c < n_batch;
    }
    const uint32_t sc = tid & 127, of_acts = tid >> 7, s_step = of_acts ? 16 : 256;
    const uint8_t* const s_src = of_acts
        ? reinterpret_cast<const uint8_t*>(ds + static_cast<size_t>(min(col0 + sc, n_batch - 1)) * (n_in / 32))
        : slot + static_cast<size_t>(min(sc / 16, gang.tiles16 - 1)) * tile16 + codes16 + 16 * (sc % 16);
    const uint32_t s_dst = 2 * TILE + of_acts * SCALES + 16 * sc;
    const bool s_on = !of_acts || col0 + sc < n_batch;
    auto load = [&](uint32_t step) {
        uint8_t* const d = sm + (step % STAGES) * Lay::STAGE;
#pragma unroll
        for (int u = 0; u < 2; u++) {
            ares_cp_async16(d + (tid + u * NT) * 16, w_src[u] + static_cast<size_t>(step) * 1024, 16u);
            ares_cp_async16(d + b_dst[u], b_src[u] + 64 * step, b_on[u] ? 16u : 0u);
        }
        ares_cp_async16(d + s_dst, s_src + static_cast<size_t>(step) * s_step, s_on ? 16u : 0u);
    };
#pragma unroll
    for (int s = 0; s < STAGES - 1; s++) {
        load(s);
        ares_cp_commit();
    }
    for (uint32_t step = 0; step < steps; step++) {
        ares_cp_wait_group<STAGES - 2>();
        __syncthreads();
        const uint8_t* const d = sm + (step % STAGES) * Lay::STAGE;
#pragma unroll
        for (int sub = 0; sub < 2; sub++) {
            uint32_t a[MT][4];
            float2 sa[MT][2];
            float neg_m[MT][2];
            int s0[MT][2], s1[MT][2];
#pragma unroll
            for (int mi = 0; mi < MT; mi++) {
                ares_gang_fragment(a[mi], d + (wm * MT + mi) * 1024, sub * 32 + lane);
                const float2* const e = reinterpret_cast<const float2*>(d + 2 * TILE + (wm * MT + mi) * 256) + sub * 16 + g;
#pragma unroll
                for (int hi = 0; hi < 2; hi++) {
                    sa[mi][hi] = e[8 * hi];
                    neg_m[mi][hi] = -ARES_MM_MAGIC * sa[mi][hi].x;
                    if (T::SPLIT16) {
                        const int packed = __float_as_int(sa[mi][hi].y);
                        s0[mi][hi] = static_cast<int>(static_cast<int16_t>(packed & 0xFFFF));
                        s1[mi][hi] = packed >> 16;
                    }
                }
            }
#pragma unroll
            for (int nj = 0; nj < NTL / 2; nj++) {
                uint32_t b[4];
                ares_ldmatrix_x4(b, d + TILE + ares_gang_at8(wn * 64 + nj * 16 + (lane & 7) + ((lane >> 4) & 1) * 8, 2 * sub + ((lane >> 3) & 1)));
#pragma unroll
                for (int f = 0; f < 2; f++) {
                    const int ni = 2 * nj + f;
                    // (d, s) of the two activation rows this thread holds in column pair ni.
                    const float2* const bs = reinterpret_cast<const float2*>(d + 2 * TILE + SCALES) + (wn * 64 + ni * 8 + 2 * t) * 2 + sub;
                    const float2 b0 = bs[0], b1 = bs[2];
#pragma unroll
                    for (int mi = 0; mi < MT; mi++) {
                        int c0[4], c1[4];
                        if (T::SPLIT16) {
                            ares_mma_s8_k16(c0, a[mi][0], a[mi][1], b[2 * f]);
                            ares_mma_s8_k16(c1, a[mi][2], a[mi][3], b[2 * f + 1]);
                        } else {
                            ares_mma_s8_k32(c0, a[mi], b[2 * f], b[2 * f + 1], MAGIC ? ARES_MM_MAGIC_BITS : 0);
                        }
#pragma unroll
                        for (int e = 0; e < 4; e++) {
                            const int hi = e >> 1;
                            const float dx = (e & 1) ? b1.x : b0.x;
                            int total = c0[e];
                            if (T::SPLIT16) {
                                total = s0[mi][hi] * c0[e] + s1[mi][hi] * c1[e] + (MAGIC ? ARES_MM_MAGIC_BITS : 0);
                            }
                            if (MAGIC) {
                                const float u = fmaf(__int_as_float(total), sa[mi][hi].x, neg_m[mi][hi]);
                                acc[mi][ni][e] = fmaf(u, dx, acc[mi][ni][e]);
                            } else {
                                acc[mi][ni][e] = fmaf(static_cast<float>(total), sa[mi][hi].x * dx, acc[mi][ni][e]);
                            }
                            if (T::HAS_MIN) {
                                acc[mi][ni][e] = fmaf(-sa[mi][hi].y, (e & 1) ? b1.y : b0.y, acc[mi][ni][e]);
                            }
                        }
                    }
                }
                // The copies of a later step, once the products of this one have begun.
                if (sub == 0 && nj == 0) {
                    if (step + STAGES - 1 < steps) {
                        load(step + STAGES - 1);
                    }
                    ares_cp_commit();
                }
            }
        }
    }
    ares_gang_leave(gang);
#pragma unroll
    for (int ni = 0; ni < NTL; ni++) {
#pragma unroll
        for (int mi = 0; mi < MT; mi++) {
#pragma unroll
            for (int e = 0; e < 4; e++) {
                const uint32_t r = row0 + wm * 32 + mi * 16 + g + (e >> 1) * 8, c = col0 + wn * 64 + ni * 8 + 2 * t + (e & 1);
                if (r < n_out && c < n_batch) {
                    y[static_cast<size_t>(c) * n_out + r] = acc[mi][ni][e];
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// The f16 variant: the arithmetic of ares_mm_f16, with sums in f32 (FLUSH = 0) or in f16, added
// to f32 after every 4 products (FLUSH = 4, a step).

template <class T>
struct AresGangF16 {
    static constexpr int TILE = ARES_GANG_ROWS * 128, STAGE = 2 * TILE;
    static constexpr int TABLE_AT = 64 + 2 * 8192;
    static constexpr uint32_t BYTES = ARES_GANG_STAGES * STAGE;
    static_assert(TABLE_AT + T::SMEM_BYTES <= BYTES, "the unpacking fits the memory of the product");
};

// As ares_gang_unpack_i8; a piece is 16 rows by ARES_GANG_SPAN groups of 256 values, and each
// half of the block takes pieces of its own.
template <class T>
static __device__ __forceinline__ void ares_gang_unpack_f16(
    const uint8_t* __restrict__ w, uint8_t* __restrict__ slot, const AresGang& gang,
    uint32_t n_in, uint32_t n_out, uint32_t* state, uint32_t* status) {
    constexpr int SPAN = ARES_GANG_SPAN;
    uint8_t* const sm = ares_dyn_smem;
    uint32_t* const claims = reinterpret_cast<uint32_t*>(sm);
    uint8_t* const table = sm + AresGangF16<T>::TABLE_AT;
    const uint32_t tid = threadIdx.x, lane = tid & 31;
    if constexpr (T::SMEM_BYTES > 0) {
        T::init(table, tid, ARES_GANG_THREADS);
        __syncthreads();
    }
    const uint32_t half = tid / 128, w4 = (tid & 127) >> 5, r = (tid & 127) / 8, it = tid % 8;
    const uint32_t nk = n_in / 256, spans = (nk + SPAN - 1) / SPAN, pieces = gang.tiles16 * spans;
    uint8_t* const buf = sm + 64 + half * 8192;
    const size_t row_bytes = static_cast<size_t>(n_in / T::BLOCK_VALUES) * T::BLOCK_BYTES;
    uint32_t made = 0;
    for (;;) {
        if ((tid & 127) == 0) {
            claims[half] = atomicAdd(gang.claim, 1u);
        }
        __syncthreads();
        const uint32_t first = claims[0], second = claims[1], piece = half ? second : first;
        __syncthreads();
        if (first >= pieces && second >= pieces) {
            break;
        }
        // The pieces of both halves, counted by every thread.
        made += (first < pieces) + (second < pieces);
        const uint32_t tile = piece / spans, k0 = (piece - tile * spans) * SPAN;
#pragma unroll 1
        for (int q = 0; q < SPAN; q++) {
            const uint32_t k = k0 + q;
            const bool on = piece < pieces && k < nk;
            if (on) {
                const uint32_t row = min((gang.wt * (ARES_GANG_ROWS / 16) + tile) * 16 + r, n_out - 1), chunk = k * 4 + (it >> 1);
                const typename T::Raw raw = ares_mm_load<T, true>(w + row * row_bytes, chunk, it & 1);
                uint32_t out[2][8];
                ares_mm_decode_item<T>(raw, chunk, it & 1, table, true, out);
#pragma unroll
                for (int run = 0; run < 2; run++) {
                    const uint32_t c = 8 * (it >> 1) + ((it & 1) * T::ITEM_STRIDE + run * T::RUN_STRIDE) / 8;
                    *reinterpret_cast<uint4*>(buf + r * 512 + ((c ^ (r & 7)) << 4)) = make_uint4(out[run][0], out[run][1], out[run][2], out[run][3]);
                    *reinterpret_cast<uint4*>(buf + r * 512 + (((c + 1) ^ (r & 7)) << 4)) = make_uint4(out[run][4], out[run][5], out[run][6], out[run][7]);
                }
            }
            __syncthreads();
            if (on) {
                uint4* const dst = reinterpret_cast<uint4*>(slot) + (static_cast<size_t>(tile) * (n_in / 64) + k * 4 + w4) * 128 + lane;
                const uint32_t rr = (lane & 7) + ((lane >> 3) & 1) * 8;
#pragma unroll
                for (int kk = 0; kk < 4; kk++) {
                    uint32_t a[4];
                    const uint32_t c = 8 * w4 + 2 * kk + (lane >> 4);
                    ares_ldmatrix_x4(a, buf + rr * 512 + ((c ^ (rr & 7)) << 4));
                    dst[32 * kk] = make_uint4(a[0], a[1], a[2], a[3]);
                }
            }
            __syncthreads();
        }
    }
    ares_gang_stored(gang, made, pieces, state, status);
}

template <class T, int FLUSH>
static __device__ __forceinline__ void ares_gang_f16(
    const uint8_t* __restrict__ w, const __half* __restrict__ ax, float* __restrict__ y, uint8_t* __restrict__ ring,
    uint32_t* state, uint32_t* status, uint32_t n_in, uint32_t n_out, uint32_t n_batch, uint32_t slots,
    float factor) {
    using Lay = AresGangF16<T>;
    constexpr int I = ARES_GANG_ROWS, J = ARES_GANG_ROWS, NT = ARES_GANG_THREADS, STAGES = ARES_GANG_STAGES;
    constexpr int MT = 2, NTL = 8, TILE = Lay::TILE, UNITS = I * 8 / NT;
    static_assert(FLUSH == 0 || FLUSH == 4, "the partial sums end with a step");
    ares_check_smem(Lay::BYTES);
    uint8_t* const sm = ares_dyn_smem;
    const uint32_t tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, wm = warp / 2, wn = warp % 2, g = lane >> 2, t = lane & 3;
    const uint32_t steps = n_in / 64;

    const AresGang gang = ares_gang_enter(state, reinterpret_cast<uint32_t*>(sm), n_out, n_batch);
    uint8_t* const slot = ring + (gang.wt % slots) * static_cast<size_t>(n_in) * 2 * I;
    ares_gang_open(gang, slots, state, status);
    ares_gang_unpack_f16<T>(w, slot, gang, n_in, n_out, state, status);

    const uint32_t row0 = gang.wt * I, col0 = gang.bt * J;
    const size_t pitch = ares_act_f16_pitch(n_in);
    float acc[MT][NTL][4];
    ares_gang_zero(acc);
    const uint8_t* w_src[UNITS];
    const __half* b_src[UNITS];
    uint32_t b_dst[UNITS];
    bool b_on[UNITS];
#pragma unroll
    for (int u = 0; u < UNITS; u++) {
        const uint32_t i = tid + u * NT, c = i / 8, s = i % 8;
        w_src[u] = slot + static_cast<size_t>(min(i / 128, gang.tiles16 - 1)) * steps * 2048 + 16 * (i % 128);
        b_src[u] = ax + static_cast<size_t>(min(col0 + c, n_batch - 1)) * pitch + 8 * s;
        b_dst[u] = TILE + ares_gang_at16(c, s);
        b_on[u] = col0 + c < n_batch;
    }
    auto load = [&](uint32_t step) {
        uint8_t* const d = sm + (step % STAGES) * Lay::STAGE;
#pragma unroll
        for (int u = 0; u < UNITS; u++) {
            ares_cp_async16(d + (tid + u * NT) * 16, w_src[u] + static_cast<size_t>(step) * 2048, 16u);
        }
#pragma unroll
        for (int u = 0; u < UNITS; u++) {
            ares_cp_async16(d + b_dst[u], b_src[u] + 64 * step, b_on[u] ? 16u : 0u);
        }
    };
#pragma unroll
    for (int s = 0; s < STAGES - 1; s++) {
        load(s);
        ares_cp_commit();
    }
    for (uint32_t step = 0; step < steps; step++) {
        ares_cp_wait_group<STAGES - 2>();
        __syncthreads();
        const uint8_t* const d = sm + (step % STAGES) * Lay::STAGE;
        uint32_t hacc[MT][NTL][2];
#pragma unroll
        for (int kk = 0; kk < 4; kk++) {
            uint32_t a[MT][4];
#pragma unroll
            for (int mi = 0; mi < MT; mi++) {
                ares_gang_fragment(a[mi], d + (wm * MT + mi) * 2048, kk * 32 + lane);
            }
#pragma unroll
            for (int nj = 0; nj < NTL / 2; nj++) {
                uint32_t b[4];
                ares_ldmatrix_x4(b, d + TILE + ares_gang_at16(wn * 64 + nj * 16 + (lane & 7) + ((lane >> 4) & 1) * 8, 2 * kk + ((lane >> 3) & 1)));
#pragma unroll
                for (int f = 0; f < 2; f++) {
#pragma unroll
                    for (int mi = 0; mi < MT; mi++) {
                        if constexpr (FLUSH == 0) {
                            ares_mma_f16_k16(acc[mi][2 * nj + f], a[mi], b[2 * f], b[2 * f + 1]);
                        } else if (kk == 0) {
                            ares_mma_f16acc_k16<false>(hacc[mi][2 * nj + f], a[mi], b[2 * f], b[2 * f + 1]);
                        } else {
                            ares_mma_f16acc_k16<true>(hacc[mi][2 * nj + f], a[mi], b[2 * f], b[2 * f + 1]);
                        }
                    }
                }
            }
            if (kk == 0) {
                if (step + STAGES - 1 < steps) {
                    load(step + STAGES - 1);
                }
                ares_cp_commit();
            }
        }
        if constexpr (FLUSH != 0) {
#pragma unroll
            for (int mi = 0; mi < MT; mi++) {
#pragma unroll
                for (int j = 0; j < NTL; j++) {
                    ares_flush_f16(acc[mi][j], hacc[mi][j]);
                }
            }
        }
    }
    ares_gang_leave(gang);
    // The rows were divided by their scale (ares_convert_f16): put it back, with the matrix's own
    // factor as ares_mm_f16 does (fp4_scales.cuh).
    const float by = AresFactor<T>::value ? factor * AresFactor<T>::UNIT : 1.0f;
    const float* const row_scale =
        reinterpret_cast<const float*>(reinterpret_cast<const uint8_t*>(ax) + ares_act_ds_offset(static_cast<size_t>(n_batch) * pitch * 2));
#pragma unroll
    for (int ni = 0; ni < NTL; ni++) {
        const uint32_t c0 = col0 + wn * 64 + ni * 8 + 2 * t;
        const float scale0 = c0 < n_batch ? row_scale[c0] * by : 0.0f, scale1 = c0 + 1 < n_batch ? row_scale[c0 + 1] * by : 0.0f;
#pragma unroll
        for (int mi = 0; mi < MT; mi++) {
#pragma unroll
            for (int e = 0; e < 4; e++) {
                const uint32_t r = row0 + wm * 32 + mi * 16 + g + (e >> 1) * 8, c = c0 + (e & 1);
                if (r < n_out && c < n_batch) {
                    y[static_cast<size_t>(c) * n_out + r] = acc[mi][ni][e] * ((e & 1) ? scale1 : scale0);
                }
            }
        }
    }
}

// One kernel of a type: ares_gang_<i8|f16|h>_<type>, as the tile kernels are named.
#define ARES_GANG_KERNEL(NAME, ACT, ...)                                                                          \
    extern "C" __global__ void __launch_bounds__(ARES_GANG_THREADS, 1) NAME(                                      \
        const uint8_t* w, const ACT* act, float* y, uint8_t* ring, uint32_t* state, uint32_t* status,             \
        uint32_t n_in, uint32_t n_out, uint32_t n_batch, uint32_t slots, float factor) {                          \
        __VA_ARGS__(w, act, y, ring, state, status, n_in, n_out, n_batch, slots, factor);                         \
    }
#define ARES_GANG_I8(NAME, T) ARES_GANG_KERNEL(ares_gang_i8_##NAME, int8_t, ares_gang_i8<T>)
#define ARES_GANG_F16(NAME, T)                                     \
    ARES_GANG_KERNEL(ares_gang_f16_##NAME, __half, ares_gang_f16<T, 0>) \
    ARES_GANG_KERNEL(ares_gang_h_##NAME, __half, ares_gang_f16<T, 4>)
