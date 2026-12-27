// Fused kernels of the stream mixer of qwen4exp, and what a model that is
// spread over two devices exchanges between them.
//
// A read of the stream mixer (q4_mixer.cuh has the formulas) is two launches
// here instead of six:
//
//   ares_q4_read_down   the write of the last block's output, the norm of the
//                       streams, and `down @ xn` and `inject @ xn` as one
//                       partial sum per stream
//   ares_q4_read_up     lo = silu(down / hc), gate = up @ lo, the gated mean
//                       and its quantization
//
// The three matrices of a mixer multiply unquantized values. They may be of
// any weight type: each thread decodes the values it multiplies (weight_value.cuh,
// four at a time for the inlined types below) and the sums are those of the same
// matrix in F32. The launches come in one kernel per reader of `down` and `up`:
// `ares_q4_read_down` and `ares_q4_read_up` for the float types, `_<type>` for the
// common quantized types (q4_reads.cu) and `_any` for every type by its id at run
// time; `inject` is read by the reader of `down` when its type is the same, else by
// its id. Each comes for one row and for up to eight (`ares_q4_read_rows_*`).
// q4_read_one.cuh runs both in one launch where one reader takes the three matrices:
// the two halves below take the number of their block (`item`, `group`) for that, and
// the second the count it waits for.
//
// **Bandwidth.** A read is short (a 35B mixer is 4.5 MB in Q8_0), so it is bound by
// how many bytes are in flight and by the instructions per value, not by the bus
// alone. Each block copies its part of a matrix into shared memory with 16-byte
// cp.async copies, as many as its share of the multiprocessor holds, all started
// before it waits for any; the copies are 16-byte pieces of the matrix's own bytes,
// so every type is read at the full width whatever the alignment of its blocks
// (Q8_0's 34). The values are decoded from shared memory and multiplied with every
// row of the step, so the weights are read once for all rows. The first launch has
// as many blocks as the device keeps at once (the driver's occupancy, so no shape is
// fixed to a card).
//
// **Several devices.** One device, the mixer, holds the residual streams and runs
// every read. The others, the workers, get the mixed input of each half block
// and return their partial outputs:
//
//   mixer   ares_q4_read_up writes the activations into every worker's memory
//           as well, and a flag per block behind them
//   worker  ares_q4_swap waits for the flags, computes nothing itself; the
//           worker's products follow it; the next ares_q4_swap writes the
//           worker's partial output into its region of the mixer's memory,
//           then a flag
//   mixer   the next ares_q4_read_down waits for every worker's flag and adds
//           their partials to its own, in the order of the workers, while it
//           writes the streams
//
// The router runs on the mixer. ares_q4_route_split cuts its record into one
// record per device (the expert kernels walk the groups of a record, so each
// device computes the experts of its record) and writes each worker's into the
// worker's memory; ares_q4_route_recv waits for it there.
//
// Everything that crosses is written into the peer's memory by the sender
// (kernels can write peer memory, not read it) and announced by a flag: a u32
// that holds the number of the exchange, or a later one. The data is written,
// and fenced, before its flag.
#pragma once

#include "attn_ptx.cuh"
#include "common.cuh"
#include "expert_layout.cuh"
#include "layer_math.cuh"
#include "quantize_act.cuh"
#include "weight_value.cuh"

// The float types of a mixer's matrices (the `ty` arguments are ggml type ids).
#define ARES_Q4_F32 0u
#define ARES_Q4_F16 1u
#define ARES_Q4_BF16 30u

// float4 chunks of a stream a thread of the first launch keeps per row: a block has n / 8
// threads.
#define ARES_Q4_RESIDENT 2
// The most residual streams.
#define ARES_Q4_MAX_STREAMS 8
// The largest rank of a mixer.
#define ARES_Q4_MAX_RANK 1024
// The most stages of a launch's weights in shared memory: the host chooses how many are on their
// way at once (the ring), as many as the block's share of the multiprocessor's shared memory
// holds.
#define ARES_Q4_MAX_RING 8
// The most rows of `down` in a stage of the first launch.
#define ARES_Q4_STAGE_ROWS 8
// The threads of a block of the second launch: eight warps, of which warp t quantizes row t.
#define ARES_Q4_UP_THREADS 256
// As ARES_MERGE_PUSH_MAX_POLLS: a peer that never arrives gives NaN instead
// of a device that hangs for good.
#if ARES_HIP
// A poll goes to the card's memory and rests a while behind it: a microsecond or less, so
// about two minutes.
#define ARES_Q4_MAX_POLLS 0x08000000u
#define ARES_POLL_PAUSE ares_hip_poll_pause();
#else
#define ARES_Q4_MAX_POLLS 0xF0000000u
#define ARES_POLL_PAUSE
#endif

static __device__ __forceinline__ uint32_t ares_q4_value_bytes(uint32_t ty) {
    return ty == ARES_Q4_F32 ? 4u : 2u;
}

// Four consecutive values of a row of a float matrix. `p` is aligned to the
// bytes of the four.
static __device__ __forceinline__ float4 ares_q4_load4(const uint8_t* p, uint32_t ty) {
    if (ty == ARES_Q4_F32) {
        return *reinterpret_cast<const float4*>(p);
    }
    const uint64_t b = *reinterpret_cast<const uint64_t*>(p);
    if (ty == ARES_Q4_BF16) {
        return make_float4(__uint_as_float(static_cast<uint32_t>(b & 0xffffu) << 16),
                           __uint_as_float(static_cast<uint32_t>((b >> 16) & 0xffffu) << 16),
                           __uint_as_float(static_cast<uint32_t>((b >> 32) & 0xffffu) << 16),
                           __uint_as_float(static_cast<uint32_t>(b >> 48) << 16));
    }
    return make_float4(__half2float(__ushort_as_half(static_cast<unsigned short>(b))),
                       __half2float(__ushort_as_half(static_cast<unsigned short>(b >> 16))),
                       __half2float(__ushort_as_half(static_cast<unsigned short>(b >> 32))),
                       __half2float(__ushort_as_half(static_cast<unsigned short>(b >> 48))));
}

// How the read kernels decode the weights they copied into shared memory: `run4(s, j, ty)` is
// values `j` to `j + 3` (`j` a multiple of 4) of a run of whole blocks of type `ty` that starts
// at `s`, at the alignment the run has in the matrix.
//
// The float types, by their type at run time.
struct AresQ4Float {
    static __device__ __forceinline__ float4 run4(const uint8_t* s, uint32_t j, uint32_t ty) {
        return ares_q4_load4(s + static_cast<size_t>(j) * ares_q4_value_bytes(ty), ty);
    }
};

// A type of blocks known at compile time (ggml type id `TY`).
template <uint32_t TY>
struct AresQ4Blocks {
    static __device__ __forceinline__ float4 run4(const uint8_t* s, uint32_t j, uint32_t) {
        return ares_weight4<TY>(s, j);
    }
};

// Q8_0: the four values are four bytes of one block, two bytes past a 2-byte boundary: two
// 2-byte loads and one of the scale instead of a load per value and scale. A byte becomes a
// float without the conversion unit: 2^23 + (q + 128) in a float's bits, less 2^23 + 128, is q
// exactly. The products are those of `AresWeight<8>::value`.
template <>
struct AresQ4Blocks<8> {
    static __device__ __forceinline__ float4 run4(const uint8_t* s, uint32_t j, uint32_t) {
        const uint8_t* b = s + (j >> 5) * 34;
        const float d = ares_f16_at(b);
        const uint16_t* q = reinterpret_cast<const uint16_t*>(b + 2 + (j & 31));
        const uint32_t u = (static_cast<uint32_t>(q[0]) | (static_cast<uint32_t>(q[1]) << 16)) ^ 0x80808080u;
        const float bias = 8388736.0f;
        return make_float4((__uint_as_float(__byte_perm(u, 0x4B000000u, 0x7540)) - bias) * d,
                           (__uint_as_float(__byte_perm(u, 0x4B000000u, 0x7541)) - bias) * d,
                           (__uint_as_float(__byte_perm(u, 0x4B000000u, 0x7542)) - bias) * d,
                           (__uint_as_float(__byte_perm(u, 0x4B000000u, 0x7543)) - bias) * d);
    }
};

// The other types the read inlines, four values at a time: the four are in one sub-block, so
// the scale (and minimum) is found once and their bytes are read in two loads. Each value is
// the product `AresWeight<TY>::value` computes, in the same order.
//
// `a * b + c` with two roundings, as ggml computes it on the CPU.
static __device__ __forceinline__ float ares_q4_madd(float a, float b, float c) {
    return __fadd_rn(__fmul_rn(a, b), c);
}

// Four bytes at a 2-byte boundary.
static __device__ __forceinline__ uint32_t ares_q4_bytes4(const uint8_t* p) {
    const uint16_t* q = reinterpret_cast<const uint16_t*>(p);
    return static_cast<uint32_t>(q[0]) | (static_cast<uint32_t>(q[1]) << 16);
}

// The nibbles of four bytes, low ones (`high` false) or high ones, one per byte.
static __device__ __forceinline__ uint32_t ares_q4_nibbles(uint32_t w, bool high) {
    return (high ? w >> 4 : w) & 0x0f0f0f0fu;
}

// Byte k of a word, as a float (the conversion unit is not needed: see AresQ4Blocks<8>).
static __device__ __forceinline__ float ares_q4_byte(uint32_t w, uint32_t k) {
    return __uint_as_float(__byte_perm(w, 0x4B000000u, 0x7540 | k)) - 8388608.0f;
}

// Q4_0: (nib - 8) * d
template <>
struct AresQ4Blocks<2> {
    static __device__ __forceinline__ float4 run4(const uint8_t* s, uint32_t j, uint32_t) {
        const uint8_t* b = s + (j >> 5) * 18;
        const uint32_t jj = j & 31;
        const float d = ares_f16_at(b);
        const uint32_t q = ares_q4_nibbles(ares_q4_bytes4(b + 2 + (jj & 15)), jj >= 16);
        return make_float4((ares_q4_byte(q, 0) - 8.0f) * d, (ares_q4_byte(q, 1) - 8.0f) * d,
                           (ares_q4_byte(q, 2) - 8.0f) * d, (ares_q4_byte(q, 3) - 8.0f) * d);
    }
};

// Q4_1: nib * d + m
template <>
struct AresQ4Blocks<3> {
    static __device__ __forceinline__ float4 run4(const uint8_t* s, uint32_t j, uint32_t) {
        const uint8_t* b = s + (j >> 5) * 20;
        const uint32_t jj = j & 31;
        const float d = ares_f16_at(b), m = ares_f16_at(b + 2);
        const uint32_t q = ares_q4_nibbles(ares_q4_bytes4(b + 4 + (jj & 15)), jj >= 16);
        return make_float4(ares_q4_madd(ares_q4_byte(q, 0), d, m), ares_q4_madd(ares_q4_byte(q, 1), d, m),
                           ares_q4_madd(ares_q4_byte(q, 2), d, m), ares_q4_madd(ares_q4_byte(q, 3), d, m));
    }
};

// The fifth bits of values jj to jj + 3 of a Q5 block, at bit 4 of each byte.
static __device__ __forceinline__ uint32_t ares_q4_fifth_bits(uint32_t qh, uint32_t jj) {
    const uint32_t h = qh >> jj;
    return ((h & 1u) << 4) | ((h & 2u) << 11) | ((h & 4u) << 18) | ((h & 8u) << 25);
}

// Q5_0: ((nib | hi << 4) - 16) * d
template <>
struct AresQ4Blocks<6> {
    static __device__ __forceinline__ float4 run4(const uint8_t* s, uint32_t j, uint32_t) {
        const uint8_t* b = s + (j >> 5) * 22;
        const uint32_t jj = j & 31;
        const float d = ares_f16_at(b);
        const uint32_t q = ares_q4_nibbles(ares_q4_bytes4(b + 6 + (jj & 15)), jj >= 16) |
                           ares_q4_fifth_bits(ares_q4_bytes4(b + 2), jj);
        return make_float4((ares_q4_byte(q, 0) - 16.0f) * d, (ares_q4_byte(q, 1) - 16.0f) * d,
                           (ares_q4_byte(q, 2) - 16.0f) * d, (ares_q4_byte(q, 3) - 16.0f) * d);
    }
};

// Q5_1: (nib | hi << 4) * d + m
template <>
struct AresQ4Blocks<7> {
    static __device__ __forceinline__ float4 run4(const uint8_t* s, uint32_t j, uint32_t) {
        const uint8_t* b = s + (j >> 5) * 24;
        const uint32_t jj = j & 31;
        const float d = ares_f16_at(b), m = ares_f16_at(b + 2);
        const uint32_t q = ares_q4_nibbles(ares_q4_bytes4(b + 8 + (jj & 15)), jj >= 16) |
                           ares_q4_fifth_bits(ares_q4_bytes4(b + 4), jj);
        return make_float4(ares_q4_madd(ares_q4_byte(q, 0), d, m), ares_q4_madd(ares_q4_byte(q, 1), d, m),
                           ares_q4_madd(ares_q4_byte(q, 2), d, m), ares_q4_madd(ares_q4_byte(q, 3), d, m));
    }
};

// IQ4_NL: d * kvalues[nib]
template <>
struct AresQ4Blocks<20> {
    static __device__ __forceinline__ float4 run4(const uint8_t* s, uint32_t j, uint32_t) {
        const uint8_t* b = s + (j >> 5) * 18;
        const uint32_t jj = j & 31;
        const float d = ares_f16_at(b);
        const uint32_t q = ares_q4_nibbles(ares_q4_bytes4(b + 2 + (jj & 15)), jj >= 16);
        return make_float4(d * static_cast<float>(ares_kvalues_iq4nl[q & 0xffu]),
                           d * static_cast<float>(ares_kvalues_iq4nl[(q >> 8) & 0xffu]),
                           d * static_cast<float>(ares_kvalues_iq4nl[(q >> 16) & 0xffu]),
                           d * static_cast<float>(ares_kvalues_iq4nl[q >> 24]));
    }
};

// Q4_K: d * sc * v - dmin * mn, the scale and minimum of the 32 values the four are in.
template <>
struct AresQ4Blocks<12> {
    static __device__ __forceinline__ float4 run4(const uint8_t* s, uint32_t j, uint32_t) {
        const uint8_t* b = s + (j >> 8) * 144;
        const uint32_t jj = j & 255;
        const uint32_t chunk = jj >> 6, within = jj & 63;
        const bool high = within >= 32;
        int sc, mn;
        ares_k4_scale_min(b + 4, static_cast<int>(2 * chunk + (high ? 1 : 0)), sc, mn);
        const float a = ares_f16_at(b) * static_cast<float>(sc);
        const float m = ares_f16_at(b + 2) * static_cast<float>(mn);
        const uint32_t q = ares_q4_nibbles(ares_q4_bytes4(b + 16 + chunk * 32 + (within & 31)), high);
        return make_float4(ares_q4_madd(a, ares_q4_byte(q, 0), -m), ares_q4_madd(a, ares_q4_byte(q, 1), -m),
                           ares_q4_madd(a, ares_q4_byte(q, 2), -m), ares_q4_madd(a, ares_q4_byte(q, 3), -m));
    }
};

// Q5_K: as Q4_K, with a fifth bit per value from qh.
template <>
struct AresQ4Blocks<13> {
    static __device__ __forceinline__ float4 run4(const uint8_t* s, uint32_t j, uint32_t) {
        const uint8_t* b = s + (j >> 8) * 176;
        const uint32_t jj = j & 255;
        const uint32_t chunk = jj >> 6, within = jj & 63;
        const bool high = within >= 32;
        const uint32_t l = within & 31;
        int sc, mn;
        ares_k4_scale_min(b + 4, static_cast<int>(2 * chunk + (high ? 1 : 0)), sc, mn);
        const float a = ares_f16_at(b) * static_cast<float>(sc);
        const float m = ares_f16_at(b + 2) * static_cast<float>(mn);
        const uint32_t shift = 2 * chunk + (high ? 1 : 0);
        const uint32_t bits = ((ares_q4_bytes4(b + 16 + l) >> shift) & 0x01010101u) << 4;
        const uint32_t q = ares_q4_nibbles(ares_q4_bytes4(b + 48 + chunk * 32 + l), high) + bits;
        return make_float4(ares_q4_madd(a, ares_q4_byte(q, 0), -m), ares_q4_madd(a, ares_q4_byte(q, 1), -m),
                           ares_q4_madd(a, ares_q4_byte(q, 2), -m), ares_q4_madd(a, ares_q4_byte(q, 3), -m));
    }
};

// Q6_K: d * sc * (q - 32), the 16 values the four are in sharing sc.
template <>
struct AresQ4Blocks<14> {
    static __device__ __forceinline__ float4 run4(const uint8_t* s, uint32_t j, uint32_t) {
        const uint8_t* b = s + (j >> 8) * 210;
        const uint32_t jj = j & 255;
        const uint32_t half = jj >> 7, within = jj & 127;
        const uint32_t part = within >> 5, l = within & 31;
        const uint32_t lo = ares_q4_bytes4(b + half * 64 + ((part & 1) ? 32 : 0) + l);
        const uint32_t hi = (ares_q4_bytes4(b + 128 + half * 32 + l) >> (2 * part)) & 0x03030303u;
        const uint32_t q = ares_q4_nibbles(lo, part >= 2) | (hi << 4);
        const int sc = static_cast<int8_t>(b[192 + half * 8 + (l >> 4) + 2 * part]);
        const float a = ares_f16_at(b + 208) * static_cast<float>(sc);
        return make_float4(a * (ares_q4_byte(q, 0) - 32.0f), a * (ares_q4_byte(q, 1) - 32.0f),
                           a * (ares_q4_byte(q, 2) - 32.0f), a * (ares_q4_byte(q, 3) - 32.0f));
    }
};

// Any weight type, known at run time.
struct AresQ4Any {
    static __device__ __forceinline__ bool is_float(uint32_t ty) {
        return ty == ARES_Q4_F32 || ty == ARES_Q4_F16 || ty == ARES_Q4_BF16;
    }
    static __device__ __forceinline__ float4 run4(const uint8_t* s, uint32_t j, uint32_t ty) {
        return is_float(ty) ? AresQ4Float::run4(s, j, ty) : ares_weight4_any(s, ty, j);
    }
};

// The dot product of four values with the multiplies and adds it fuses named, so that no other
// fusion is left to the compiler: it fused where it liked, and it liked differently in the
// launches for one row and for several, whose sums must agree to the bit (drafts must not
// change a token). An add of a dot product to a sum has no multiply to fuse.
static __device__ __forceinline__ float ares_q4_dot4(float4 a, float4 b) {
    return fmaf(a.y, b.y, a.x * b.x) + fmaf(a.w, b.w, a.z * b.z);
}

// Starts the copy of the `len` bytes at `src` into shared memory at `dst` by the threads of the
// block, in 16-byte pieces from the 16-byte boundary at or before `src` to the one at or after
// its end (a piece that holds a byte of the matrix lies in its allocation), and gives where
// byte `src` lands: the run keeps its alignment. `dst` is 16-byte aligned with room for
// `len + 30` bytes.
static __device__ __forceinline__ const uint8_t* ares_q4_stage(uint8_t* dst, const uint8_t* src, uint32_t len) {
    const uintptr_t a = reinterpret_cast<uintptr_t>(src);
    const uintptr_t first = a & ~static_cast<uintptr_t>(15);
    const uint32_t span = static_cast<uint32_t>(((a + len + 15) & ~static_cast<uintptr_t>(15)) - first);
    for (uint32_t o = threadIdx.x * 16; o < span; o += blockDim.x * 16) {
        cp_async16(dst + o, reinterpret_cast<const uint8_t*>(first) + o);
    }
    return dst + (a & 15);
}

// Waits until at most `pending` of the groups of copies this thread started are on their way.
static __device__ __forceinline__ void ares_q4_wait_copies(uint32_t pending) {
    switch (pending) {
    case 0:
        cp_async_wait<0>();
        break;
    case 1:
        cp_async_wait<1>();
        break;
    case 2:
        cp_async_wait<2>();
        break;
    case 3:
        cp_async_wait<3>();
        break;
    case 4:
        cp_async_wait<4>();
        break;
    case 5:
        cp_async_wait<5>();
        break;
    case 6:
        cp_async_wait<6>();
        break;
    default:
        cp_async_wait<7>();
        break;
    }
}

// Waits until `flag` holds `token` or a later number. False when it never did.
static __device__ __forceinline__ bool ares_q4_wait(const uint32_t* flag, uint32_t token) {
    const volatile uint32_t* f = reinterpret_cast<const volatile uint32_t*>(flag);
    uint32_t polls = 0;
    while (*f - token > 0x7fffffffu) {
        if (++polls == ARES_Q4_MAX_POLLS) {
            return false;
        }
        ARES_POLL_PAUSE
    }
#if ARES_HIP
    // What the flag announces came from another device.
    ares_hip_arrived();
#endif
    return true;
}

// Where one of several peers' data or flags lie: peer `k`'s region begins `k * stride` bytes
// after peer 0's (`ares_cuda::Arrivals`).
template <class T>
static __device__ __forceinline__ const T* ares_q4_region(const T* first, uint32_t k, uint64_t stride) {
    return reinterpret_cast<const T*>(reinterpret_cast<const uint8_t*>(first) + k * stride);
}

// Waits until flag `at` of every one of `n_peers` peers' regions holds `token` (or a later
// number). False when one never did.
static __device__ __forceinline__ bool ares_q4_wait_peers(const uint32_t* flags, uint32_t n_peers, uint64_t stride,
                                                          uint32_t at, uint32_t token) {
    bool there = true;
    for (uint32_t k = 0; k < n_peers; k++) {
        there = ares_q4_wait(ares_q4_region(flags, k, stride) + at, token) && there;
    }
    return there;
}

// A device a kernel writes into (`ares_cuda::Departures`): where its data go and its flags.
struct AresPeer {
    uint8_t* data;
    uint32_t* flags;
};

// The shared memory of the read kernels beyond their fixed arrays: the stages of weights, and
// in the second launch the squashed sums and the gated values in front of them.
extern __shared__ __align__(16) uint8_t ares_q4_dynamic[];

// The products of one stage of the first launch: `nr` rows of the matrix (in shared memory at
// `base`, `pitch` bytes apart, row `jj` at byte `(first + jj * step) & 15` of its place, where
// its run of blocks begins, value `skip` of which is the stream's first) against the normed
// values `v` of the group's rows, summed over the block into `out[t * stride + jj]`. The sums
// run in an order that does not depend on the type: per thread over its chunks, then over the
// lanes of a warp, then over the warps in order.
template <class R, int G>
static __device__ __forceinline__ void ares_q4_down_stage(const uint8_t* base, uint32_t first, uint32_t step,
                                                          uint32_t pitch, uint32_t nr, uint32_t skip, uint32_t ty,
                                                          uint32_t chunks, uint32_t rows,
                                                          const float4 (&v)[G][ARES_Q4_RESIDENT],
                                                          float (*red)[ARES_Q4_STAGE_ROWS * G], float* out,
                                                          size_t stride) {
    const uint32_t lane = threadIdx.x & 31;
    const uint32_t warp = threadIdx.x >> 5;
    for (uint32_t jj = 0; jj < nr; jj++) {
        const uint8_t* w = base + jj * pitch + ((first + jj * step) & 15);
        float acc[G];
#pragma unroll
        for (int t = 0; t < G; t++) {
            acc[t] = 0.0f;
        }
#pragma unroll
        for (int k = 0; k < ARES_Q4_RESIDENT; k++) {
            const uint32_t i = threadIdx.x + k * blockDim.x;
            if (i < chunks) {
                const float4 x = R::run4(w, skip + 4 * i, ty);
#pragma unroll
                for (int t = 0; t < G; t++) {
                    if (G == 1 || static_cast<uint32_t>(t) < rows) {
                        acc[t] += ares_q4_dot4(x, v[t][k]);
                    }
                }
            }
        }
#pragma unroll
        for (int t = 0; t < G; t++) {
            if (G == 1 || static_cast<uint32_t>(t) < rows) {
                const float s = ares_warp_sum(acc[t]);
                if (lane == 0) {
                    red[warp][jj * G + t] = s;
                }
            }
        }
    }
    __syncthreads();
    const uint32_t q = threadIdx.x;
    const uint32_t jj = q / G, t = q % G;
    if (jj < nr && t < rows) {
        const uint32_t n_warps = blockDim.x >> 5;
        float s = 0.0f;
        for (uint32_t w = 0; w < n_warps; w++) {
            s += red[w][q];
        }
        out[t * stride + jj] = s;
    }
}

// The write of the first launch alone, for any number of rows (a step that reads its mixers
// with the separate kernels): block (c, row) of grid (hc, rows) writes stream c of row `row`, as
// ares_q4_read_down_t writes it.
ARES_KERNEL ares_q4_read_write(const float* r_src, float* r_dst, const float* block_out, const float* peer_out,
                               const uint32_t* peer_flags, uint32_t token, uint32_t n_peers, uint64_t peer_stride,
                               const float* inj, uint32_t hc, uint32_t n) {
    __shared__ uint32_t arrived;
    const uint32_t c = blockIdx.x;
    const uint32_t row = blockIdx.y;
    const uint32_t chunks = n >> 2;
    if (peer_out != nullptr) {
        if (threadIdx.x == 0) {
            const bool there = ares_q4_wait_peers(peer_flags, n_peers, peer_stride, row, token);
            __threadfence();
            arrived = there ? 1u : 0u;
        }
        __syncthreads();
    }
    const bool ok = peer_out == nullptr || arrived != 0;
    const float factor = 2.0f * ares_sigmoid(inj[static_cast<size_t>(row) * hc + c] / static_cast<float>(hc));
    const size_t at = (static_cast<size_t>(row) * hc + c) * chunks;
    const float4* src4 = reinterpret_cast<const float4*>(r_src) + at;
    for (uint32_t i = threadIdx.x; i < chunks; i += blockDim.x) {
        float4 o = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (block_out != nullptr) {
            o = (reinterpret_cast<const float4*>(block_out) + static_cast<size_t>(row) * chunks)[i];
        }
        // The peers' shares in the order of the peers: every run sums alike.
        for (uint32_t k = 0; peer_out != nullptr && k < n_peers; k++) {
            const float4 p =
                (reinterpret_cast<const float4*>(ares_q4_region(peer_out, k, peer_stride)) + static_cast<size_t>(row) * chunks)[i];
            o = make_float4(o.x + p.x, o.y + p.y, o.z + p.z, o.w + p.w);
        }
        const float4 x = src4[i];
        float4 y = make_float4(fmaf(o.x, factor, x.x), fmaf(o.y, factor, x.y), fmaf(o.z, factor, x.z),
                               fmaf(o.w, factor, x.w));
        if (!ok) {
            const float nan = __int_as_float(0x7fc00000);
            y = make_float4(nan, nan, nan, nan);
        }
        (reinterpret_cast<float4*>(r_dst) + at)[i] = y;
    }
}

// The first launch of a read. Grid (hc * (tiles + 1 when inject is not null)): block
// c * (that) + tile has stream c of every row, and a tile of the rows of `down` (`tile_rows`
// each; tile `tiles` is the `hc` rows of `inject`). Each block copies the part of its rows
// that multiplies its stream into shared memory in stages of `stage_rows` rows `pitch` bytes
// apart, `ring` stages on their way at once, and multiplies the rows of activations with
// them, `G` at a time (in its registers): the weights are read once for that many.
// Block `item` of the launch does this. `blockDim.x` is n / 8 rounded up to whole warps, at
// least 64; n is a multiple of 32; rows at most ARES_MAX_BATCH. `norm` is not null: the write alone is ares_q4_read_write.
//
//   write (block_out or peer_out not null):
//     r_dst[row][c] = r_src[row][c] + (block_out[row] + peer_out[row]) * 2 * sigmoid(inj[row][c] / hc)
//     `peer_out` is the sum of `n_peers` peers' outputs, in their order, each in a region
//     `peer_stride` bytes after the one before, and waited for: flag `row` of every region's
//     `peer_flags` must hold `token`.
//     With a norm and more than one tile, r_dst must not be r_src: every tile
//     reads the stream and tile 0 writes it.
//   norm (norm not null):
//     xn[row][c] = rms(r[row][c]) * norm[c]
//     downp[row][c][j] = sum_i down[j][c * n + i] * xn[row][c][i]        j < rank
//     injp[row][c][k]  = sum_i inject[k][c * n + i] * xn[row][c][i]      k < hc, when inject is not null
//   The sums over c of `downp` and `injp` are the two products of the read;
//   ares_q4_read_up adds them.
//
// `downp` is followed by `injp` (at rows * hc * rank values). `shape` holds the type of `down`
// in its lowest byte, the type of `inject` in the next (ggml type ids), then hc, then tiles;
// `plan` the tile rows in its low half, the stage rows and the ring in the two bytes above.
// `blocks` holds, for `down` in its low half and `inject` in its high half, the values of a
// block of the type (the low byte) and its bytes (the high byte). `W` reads `down`, and
// `inject` when it is of the same type; another type of `inject` is decoded by its id at run
// time.
template <class W, int G>
static __device__ __forceinline__ void ares_q4_read_down_t(const float* r_src, float* r_dst, const float* block_out,
                                                           const float* peer_out, const uint32_t* peer_flags,
                                                           uint32_t token, uint32_t n_peers, uint64_t peer_stride,
                                                           const float* inj, const float* norm,
                                                           float* xn, const uint8_t* down, const uint8_t* inject,
                                                           float* downp, uint32_t shape, uint32_t n, uint32_t rank,
                                                           float eps, uint32_t rows, uint32_t plan, uint32_t pitch,
                                                           uint32_t blocks, uint32_t item) {
    const uint32_t hc = (shape >> 16) & 0xffu;
    const uint32_t tiles = shape >> 24;
    const uint32_t all_tiles = tiles + (inject != nullptr ? 1u : 0u);
    float* injp = downp + static_cast<size_t>(rows) * hc * rank;
    __shared__ float part[32][G];
    __shared__ float red[32][ARES_Q4_STAGE_ROWS * G];
    __shared__ uint32_t arrived[ARES_MAX_BATCH];
    const uint32_t c = item / all_tiles;
    const uint32_t tile = item - c * all_tiles;
    const uint32_t chunks = n >> 2;
    const bool write = block_out != nullptr || peer_out != nullptr;
    const uint32_t lane = threadIdx.x & 31;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t n_warps = blockDim.x >> 5;

    // The block's rows, a tile of `down` or the rows of `inject`, and the run of blocks of each
    // that holds the values of stream c.
    const uint32_t down_ty = shape & 0xffu;
    const uint32_t inject_ty = (shape >> 8) & 0xffu;
    const bool is_inject = tile == tiles;
    const uint32_t ty = is_inject ? inject_ty : down_ty;
    const uint32_t code = is_inject ? blocks >> 16 : blocks & 0xffffu;
    const uint32_t bv = code & 0xffu ? code & 0xffu : 256u, bb = code >> 8;
    const uint32_t first_block = c * n / bv;
    const uint32_t skip = c * n - first_block * bv;
    const uint32_t run_bytes = ((c + 1) * n + bv - 1) / bv * bb - first_block * bb;
    const size_t row_bytes = static_cast<size_t>(hc) * n / bv * bb;
    const uint32_t tile_rows = plan & 0xffffu;
    const uint32_t stage_rows = (plan >> 16) & 0xffu;
    const uint32_t ring = plan >> 24;
    const uint32_t j0 = is_inject ? 0u : tile * tile_rows;
    const uint32_t nj = is_inject ? hc : (j0 >= rank ? 0u : min(rank - j0, tile_rows));
    const uint8_t* rows0 = (is_inject ? inject : down) + j0 * row_bytes + static_cast<size_t>(first_block) * bb;
    const uint32_t step = static_cast<uint32_t>(row_bytes & 15);
    const uint32_t n_stages = norm == nullptr ? 0u : (nj + stage_rows - 1) / stage_rows;
    const uint32_t stage_bytes = stage_rows * pitch;
    // Starts the copies of stage `s` into buffer `buf`.
    auto issue = [&](uint32_t s, uint32_t buf) {
        if (s < n_stages) {
            uint8_t* base = ares_q4_dynamic + buf * stage_bytes;
            const uint32_t r0 = s * stage_rows;
            const uint32_t nr = min(stage_rows, nj - r0);
            const uint8_t* src = rows0 + r0 * row_bytes;
            for (uint32_t jj = 0; jj < nr; jj++) {
                ares_q4_stage(base + jj * pitch, src + jj * row_bytes, run_bytes);
            }
        }
        cp_async_commit();
    };

    if (peer_out != nullptr) {
        if (threadIdx.x < rows) {
            const bool there = ares_q4_wait_peers(peer_flags, n_peers, peer_stride, threadIdx.x, token);
            __threadfence();
            arrived[threadIdx.x] = there ? 1u : 0u;
        }
        __syncthreads();
    }
    float* out = is_inject ? injp + static_cast<size_t>(c) * hc : downp + static_cast<size_t>(c) * rank + j0;
    const size_t stride = is_inject ? static_cast<size_t>(hc) * hc : static_cast<size_t>(hc) * rank;
    const bool own_type = !is_inject || inject_ty == down_ty;
    const float4* w4 = reinterpret_cast<const float4*>(norm) + static_cast<size_t>(c) * chunks;
    for (uint32_t g0 = 0; g0 < rows; g0 += G) {
        const uint32_t group_rows = min(static_cast<uint32_t>(G), rows - g0);
        // The first stages are on their way while the streams are written and normed.
        for (uint32_t s = 0; s < ring; s++) {
            issue(s, s);
        }
        float4 w[ARES_Q4_RESIDENT];
#pragma unroll
        for (int k = 0; k < ARES_Q4_RESIDENT; k++) {
            const uint32_t i = threadIdx.x + k * blockDim.x;
            w[k] = norm != nullptr && i < chunks ? w4[i] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        float4 v[G][ARES_Q4_RESIDENT];
        float ssq[G];
#pragma unroll
        for (int t = 0; t < G; t++) {
            ssq[t] = 0.0f;
#pragma unroll
            for (int k = 0; k < ARES_Q4_RESIDENT; k++) {
                v[t][k] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
            if (G > 1 && static_cast<uint32_t>(t) >= group_rows) {
                continue;
            }
            const uint32_t row = g0 + t;
            const size_t at = (static_cast<size_t>(row) * hc + c) * chunks;
            const bool ok = peer_out == nullptr || arrived[row] != 0;
            const float factor =
                write ? 2.0f * ares_sigmoid(inj[static_cast<size_t>(row) * hc + c] / static_cast<float>(hc)) : 0.0f;
            const float4* src4 = reinterpret_cast<const float4*>(r_src) + at;
            const float4* own4 = reinterpret_cast<const float4*>(block_out) + static_cast<size_t>(row) * chunks;
#pragma unroll
            for (int k = 0; k < ARES_Q4_RESIDENT; k++) {
                const uint32_t i = threadIdx.x + k * blockDim.x;
                if (i < chunks) {
                    float4 x = src4[i];
                    if (write) {
                        float4 o = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                        if (block_out != nullptr) {
                            o = own4[i];
                        }
                        // The peers' shares in the order of the peers.
                        for (uint32_t q = 0; peer_out != nullptr && q < n_peers; q++) {
                            const float4 p = (reinterpret_cast<const float4*>(ares_q4_region(peer_out, q, peer_stride)) +
                                              static_cast<size_t>(row) * chunks)[i];
                            o = make_float4(o.x + p.x, o.y + p.y, o.z + p.z, o.w + p.w);
                        }
                        x = make_float4(fmaf(o.x, factor, x.x), fmaf(o.y, factor, x.y), fmaf(o.z, factor, x.z),
                                        fmaf(o.w, factor, x.w));
                        if (!ok) {
                            const float nan = __int_as_float(0x7fc00000);
                            x = make_float4(nan, nan, nan, nan);
                        }
                        if (tile == 0) {
                            (reinterpret_cast<float4*>(r_dst) + at)[i] = x;
                        }
                    }
                    v[t][k] = x;
                    ssq[t] += ares_q4_dot4(x, x);
                }
            }
        }
        if (norm == nullptr) {
            continue;
        }
        // The sums of squares of the rows over the block: per warp, then over the warps.
#pragma unroll
        for (int t = 0; t < G; t++) {
            if (G == 1 || static_cast<uint32_t>(t) < group_rows) {
                const float s = ares_warp_sum(ssq[t]);
                if (lane == 0) {
                    part[warp][t] = s;
                }
            }
        }
        __syncthreads();
#pragma unroll
        for (int t = 0; t < G; t++) {
            if (G > 1 && static_cast<uint32_t>(t) >= group_rows) {
                continue;
            }
            const float total = ares_warp_sum(lane < n_warps ? part[lane][t] : 0.0f);
            const float scale = rsqrtf(total / static_cast<float>(n) + eps);
            const size_t at = (static_cast<size_t>(g0 + t) * hc + c) * chunks;
#pragma unroll
            for (int k = 0; k < ARES_Q4_RESIDENT; k++) {
                const uint32_t i = threadIdx.x + k * blockDim.x;
                if (i < chunks) {
                    v[t][k] = make_float4(v[t][k].x * scale * w[k].x, v[t][k].y * scale * w[k].y,
                                          v[t][k].z * scale * w[k].z, v[t][k].w * scale * w[k].w);
                    if (tile == 0) {
                        (reinterpret_cast<float4*>(xn) + at)[i] = v[t][k];
                    }
                }
            }
        }

        // The block's rows against the group's values, a stage at a time.
        const uint32_t first = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(rows0) & 15);
        uint32_t buf = 0;
        for (uint32_t s = 0; s < n_stages; s++) {
            ares_q4_wait_copies(ring - 1);
            __syncthreads();
            const uint8_t* base = ares_q4_dynamic + buf * stage_bytes;
            const uint32_t r0 = s * stage_rows;
            const uint32_t nr = min(stage_rows, nj - r0);
            const uint32_t at = first + r0 * step;
            float* stage_out = out + g0 * stride + r0;
            if (own_type) {
                ares_q4_down_stage<W, G>(base, at, step, pitch, nr, skip, ty, chunks, group_rows, v, red, stage_out,
                                         stride);
            } else {
                ares_q4_down_stage<AresQ4Any, G>(base, at, step, pitch, nr, skip, ty, chunks, group_rows, v, red,
                                                 stage_out, stride);
            }
            // Every thread is past its reads of the buffer (the stage ends with a barrier).
            issue(s + ring, buf);
            buf = buf + 1 == ring ? 0 : buf + 1;
        }
        cp_async_wait<0>();
        __syncthreads();
    }
}

// The end of a read for the group `group` of 32 values of every row, whose gated values are
// in shared memory, mixed[(row * hc + stream) * 32 + i]: their mean over the streams, quantized
// into `act` and into every peer's memory, with a flag there (ares_q4_read_up_t has the
// layouts). For warp t < rows, which writes row t; the whole warp must call it.
static __device__ __forceinline__ void ares_q4_mix_rows(const float* mixed, int8_t* act, const AresPeer* peers,
                                                        uint32_t n_peers, uint32_t token, uint32_t hc, uint32_t n,
                                                        uint32_t rows, uint32_t group) {
    const uint32_t lane = threadIdx.x & 31;
    // Warp t has row t's group: lane i its value i. The arithmetic of ares_quantize_act.
    const uint32_t t = threadIdx.x >> 5;
    float m = 0.0f;
    for (uint32_t s = 0; s < hc; s++) {
        m += mixed[(t * hc + s) * 32 + lane];
    }
    m /= static_cast<float>(hc);
    float amax = fabsf(m);
    for (int offset = 16; offset > 0; offset >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, offset));
    }
    const float d = amax / 127.0f;
    const float code = amax != 0.0f ? roundf(m / d) : 0.0f;
    const float sum_codes = ares_warp_sum(code);
    // Four codes in a word, written by the first lane of the four.
    uint32_t packed = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(code))) << (8 * (lane & 3));
    packed |= __shfl_xor_sync(0xffffffffu, packed, 1);
    packed |= __shfl_xor_sync(0xffffffffu, packed, 2);
    const size_t n_values = static_cast<size_t>(rows) * n;
    const size_t index = static_cast<size_t>(t) * n + group * 32 + lane;
    for (uint32_t target = 0; target <= n_peers; target++) {
        uint8_t* base = ARES_GLOBAL(target == 0 ? reinterpret_cast<uint8_t*>(act) : peers[target - 1].data);
        if (base != nullptr) {
            if ((lane & 3) == 0) {
                reinterpret_cast<uint32_t*>(base)[index >> 2] = packed;
            }
            reinterpret_cast<float*>(base + ares_act_x_offset(n_values))[index] = m;
            if (lane == 0) {
                reinterpret_cast<float2*>(base + ares_act_ds_offset(n_values))[index >> 5] =
                    make_float2(d, d * sum_codes);
            }
        }
    }
    if (n_peers > 0) {
        __syncwarp();
        if (lane == 0) {
            // The data must be on its way before the flags that announce it.
            __threadfence_system();
            for (uint32_t k = 0; k < n_peers; k++) {
                uint32_t* flags = ARES_GLOBAL(peers[k].flags);
                *reinterpret_cast<volatile uint32_t*>(&flags[static_cast<size_t>(t) * (n >> 5) + group]) = token;
            }
        }
    }
}

// The second launch of a read. Grid (n / 32): block g computes the values [32 g, 32 g + 32)
// of the mixed input of every row and quantizes them as one group per row. ARES_Q4_UP_THREADS
// threads; rows at most G (at most ARES_MAX_BATCH). The rows c * n + 32 g + i of `up` are copied
// into shared memory in units of `plan & 0xff` rows (a divisor of 32), each in a buffer of
// `plan >> 12` bytes, `(plan >> 8) & 0xf` units on their way at once; eight lanes share a row.
//
//   lo[row][j]      = silu(sum_c downp[row][c][j] / hc)
//   gate[row][c][i] = sum_j up[c * n + i][j] * lo[row][j]
//   m[row][i]       = (1 / hc) * sum_c xn[row][c][i] * sigmoid(gate[row][c][i])
//   act             the activations of all rows in the layout of ares_quantize_act
//                   over rows * n values
//   inj[row][k]     = sum_c injp[row][c][k]        when inj is not null
//   peers           `n_peers` devices that get the same activations once more, in their
//                   memory, with flag `row * (n / 32) + g` of each one's flags set to
//                   `token` behind them
// `W` reads `up`, of type `up_ty` (`block` as for the first launch, in the low half).
template <class W, int G>
static __device__ __forceinline__ void ares_q4_read_up_t(const float* xn, const float* downp, const uint8_t* up,
                                                         int8_t* act, float* inj, const AresPeer* peers,
                                                         uint32_t n_peers, uint32_t token, uint32_t up_ty,
                                                         uint32_t hc, uint32_t n, uint32_t rank, uint32_t rows,
                                                         uint32_t plan, uint32_t block, uint32_t group,
                                                         const uint32_t* ready, uint32_t need) {
    const float* injp = downp + static_cast<size_t>(rows) * hc * rank;
    float* lo = reinterpret_cast<float*>(ares_q4_dynamic);
    float* mixed = lo + static_cast<size_t>(rows) * rank;
    uint8_t* stages = reinterpret_cast<uint8_t*>(mixed + static_cast<size_t>(rows) * hc * 32);
    const float count = static_cast<float>(hc);
    const uint32_t unit_rows = plan & 0xffu;
    const uint32_t ring = (plan >> 8) & 0xfu;
    const uint32_t unit_bytes = plan >> 12;
    const uint32_t bv = block & 0xffu ? block & 0xffu : 256u;
    const uint32_t row_bytes = rank / bv * (block >> 8);
    // Units of a stream: a power of two.
    const uint32_t shift = 5 - (31 - __clz(unit_rows));
    const uint32_t n_units = hc << shift;
    const uint8_t* rows0 = up + static_cast<size_t>(group) * 32 * row_bytes;
    auto src_of = [&](uint32_t u) {
        const uint32_t c = u >> shift;
        const uint32_t i0 = (u & ((1u << shift) - 1)) * unit_rows;
        return rows0 + (static_cast<size_t>(c) * n + i0) * row_bytes;
    };
    auto issue = [&](uint32_t u, uint32_t buf) {
        if (u < n_units) {
            ares_q4_stage(stages + buf * unit_bytes, src_of(u), unit_rows * row_bytes);
        }
        cp_async_commit();
    };
    for (uint32_t u = 0; u < ring; u++) {
        issue(u, u);
    }
    // In a read of one launch (ares_q4_read_one) the first half's blocks count up `ready`:
    // the copies of `up` are on their way while they end.
    __shared__ uint32_t ready_ok;
    if (ready != nullptr) {
        if (threadIdx.x == 0) {
            const volatile uint32_t* r = ready;
            uint32_t polls = 0;
            while (*r < need && ++polls != ARES_Q4_MAX_POLLS) {
                ARES_POLL_PAUSE
            }
            __threadfence();
            ready_ok = *r >= need ? 1u : 0u;
        }
        __syncthreads();
    }
    const bool ok = ready == nullptr || ready_ok != 0;
    for (uint32_t t = 0; t < rows; t++) {
        for (uint32_t j = threadIdx.x; j < rank; j += blockDim.x) {
            float d = 0.0f;
            for (uint32_t c = 0; c < hc; c++) {
                // The first launch's sums: read past L1, which a launch of both halves may not
                // have seen them reach (ares_q4_read_one).
                d += __ldcg(&downp[(static_cast<size_t>(t) * hc + c) * rank + j]);
            }
            lo[t * rank + j] = ok ? ares_silu(d / count) : __int_as_float(0x7fc00000);
        }
    }
    if (group == 0 && inj != nullptr) {
        for (uint32_t t = 0; t < rows; t++) {
            if (threadIdx.x < hc) {
                const uint32_t k = threadIdx.x;
                float s = 0.0f;
                for (uint32_t c = 0; c < hc; c++) {
                    s += __ldcg(&injp[(static_cast<size_t>(t) * hc + c) * hc + k]);
                }
                inj[static_cast<size_t>(t) * hc + k] = s;
            }
        }
    }

    // Lanes 8 r to 8 r + 7 of warp w share row 4 w + r of a unit, each the chunks of four
    // values p, p + 8, ... of it.
    const uint32_t lane = threadIdx.x & 31;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t ii = warp * 4 + (lane >> 3);
    const uint32_t p = lane & 7;
    const float4* lo4 = reinterpret_cast<const float4*>(lo);
    const uint32_t chunks = rank >> 2;
    uint32_t buf = 0;
    for (uint32_t u = 0; u < n_units; u++) {
        ares_q4_wait_copies(ring - 1);
        __syncthreads();
        const uint32_t c = u >> shift;
        const uint32_t i0 = (u & ((1u << shift) - 1)) * unit_rows;
        float acc[G];
#pragma unroll
        for (int t = 0; t < G; t++) {
            acc[t] = 0.0f;
        }
        if (ii < unit_rows) {
            const uint8_t* row =
                stages + buf * unit_bytes + (reinterpret_cast<uintptr_t>(src_of(u)) & 15) + ii * row_bytes;
            for (uint32_t k = p; k < chunks; k += 8) {
                const float4 x = W::run4(row, 4 * k, up_ty);
#pragma unroll
                for (int t = 0; t < G; t++) {
                    if (G == 1 || static_cast<uint32_t>(t) < rows) {
                        acc[t] += ares_q4_dot4(x, lo4[t * chunks + k]);
                    }
                }
            }
        }
#pragma unroll
        for (int t = 0; t < G; t++) {
            if (G == 1 || static_cast<uint32_t>(t) < rows) {
                float g = acc[t];
                g += __shfl_xor_sync(0xffffffffu, g, 4);
                g += __shfl_xor_sync(0xffffffffu, g, 2);
                g += __shfl_xor_sync(0xffffffffu, g, 1);
                if (ii < unit_rows && p == 0) {
                    const uint32_t i = i0 + ii;
                    mixed[(t * hc + c) * 32 + i] =
                        __ldcg(&xn[(static_cast<size_t>(t) * hc + c) * n + group * 32 + i]) * ares_sigmoid(g);
                }
            }
        }
        __syncthreads();
        issue(u + ring, buf);
        buf = buf + 1 == ring ? 0 : buf + 1;
    }
    cp_async_wait<0>();
    __syncthreads();
    if (warp >= rows) {
        return;
    }

    ares_q4_mix_rows(mixed, act, peers, n_peers, token, hc, n, rows, group);
}

// The launches of a read for one reader of `down` and `up` (`W`): `SUFFIX` names them, the
// launches of one row (`ares_q4_read_down##SUFFIX`, `ares_q4_read_up##SUFFIX`) and those of
// up to ARES_MAX_BATCH (`ares_q4_read_rows_down##SUFFIX`, `ares_q4_read_rows_up##SUFFIX`, four
// rows of activations at a time in the first). `BOUNDS` is empty or the launch bounds of the
// first launches.
#define ARES_Q4_READ_DOWN(NAME, W, G, BOUNDS)                                                                    \
    extern "C" __global__ void BOUNDS NAME(const float* r_src, float* r_dst, const float* block_out,             \
                                           const float* peer_out, const uint32_t* peer_flags, uint32_t token,    \
                                           uint32_t n_peers, uint64_t peer_stride, const float* inj,             \
                                           const float* norm, float* xn, const uint8_t* down,                    \
                                           const uint8_t* inject, float* downp, uint32_t shape, uint32_t n,      \
                                           uint32_t rank, float eps, uint32_t rows, uint32_t plan,               \
                                           uint32_t pitch, uint32_t blocks) {                                    \
        ares_q4_read_down_t<W, G>(r_src, r_dst, block_out, peer_out, peer_flags, token, n_peers, peer_stride,    \
                                  inj, norm, xn, down, inject, downp, shape, n, rank, eps, rows, plan, pitch,    \
                                  blocks, blockIdx.x);                                                           \
    }
#define ARES_Q4_READ_UP(NAME, W, G)                                                                              \
    ARES_KERNEL NAME(const float* xn, const float* downp, const uint8_t* up, int8_t* act, float* inj,            \
                     const AresPeer* peers, uint32_t n_peers, uint32_t token, uint32_t up_ty, uint32_t hc,       \
                     uint32_t n, uint32_t rank, uint32_t rows, uint32_t plan, uint32_t block) {                  \
        ares_q4_read_up_t<W, G>(xn, downp, up, act, inj, peers, n_peers, token, up_ty, hc, n, rank, rows, plan,  \
                                block, blockIdx.x, nullptr, 0);                                                  \
    }
#define ARES_Q4_READS(SUFFIX, W, BOUNDS)                                 \
    ARES_Q4_READ_DOWN(ares_q4_read_down##SUFFIX, W, 1, BOUNDS)           \
    ARES_Q4_READ_DOWN(ares_q4_read_rows_down##SUFFIX, W, 4, BOUNDS)      \
    ARES_Q4_READ_UP(ares_q4_read_up##SUFFIX, W, 1)                       \
    ARES_Q4_READ_UP(ares_q4_read_rows_up##SUFFIX, W, ARES_MAX_BATCH)

// The worker's side of an exchange, either half or both. One block per row,
// `n / 4 <= ARES_Q4_RESIDENT * blockDim.x`.
//
//   push (peer_dst not null):  peer_dst[row] = a[row] + b[row] * sigmoid(s[row])
//     in the peer's memory, then flag `row` of `peer_flags` = token_out.
//     `a` or `b` may be null (a zero); without `s` the factor is 1.
//   wait (own_flags not null): until the `n_flags` flags hold `token_in`.
//     Then, each when its output is not null:
//     zero[row] = 0                          (n values)
//     s_out[row] = sum_i inp[i] * m[row][i]   (the scalar gate of the shared expert)
ARES_KERNEL ares_q4_swap(const float* a, const float* b, const float* s, float* peer_dst, uint32_t* peer_flags,
                         uint32_t token_out, const uint32_t* own_flags, uint32_t n_flags, uint32_t token_in,
                         const float* inp, const float* m, float* s_out, float* zero, uint32_t rows,
                         uint32_t n) {
    __shared__ float partial[32];
    __shared__ uint32_t arrived;
    const uint32_t row = blockIdx.x;
    if (row >= rows) {
        return;
    }
    const uint32_t chunks = n >> 2;
    const size_t at = static_cast<size_t>(row) * chunks;
    if (peer_dst != nullptr) {
        const float gate = s != nullptr ? ares_sigmoid(s[row]) : 1.0f;
        for (uint32_t i = threadIdx.x; i < chunks; i += blockDim.x) {
            float4 x = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (a != nullptr) {
                x = (reinterpret_cast<const float4*>(a) + at)[i];
            }
            if (b != nullptr) {
                const float4 y = (reinterpret_cast<const float4*>(b) + at)[i];
                x = make_float4(fmaf(y.x, gate, x.x), fmaf(y.y, gate, x.y), fmaf(y.z, gate, x.z),
                                fmaf(y.w, gate, x.w));
            }
            (reinterpret_cast<float4*>(peer_dst) + at)[i] = x;
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            __threadfence_system();
            *reinterpret_cast<volatile uint32_t*>(&peer_flags[row]) = token_out;
        }
    }
    if (own_flags == nullptr) {
        return;
    }
    if (threadIdx.x == 0) {
        arrived = 1u;
    }
    __syncthreads();
    bool mine = true;
    for (uint32_t f = threadIdx.x; f < n_flags; f += blockDim.x) {
        mine = ares_q4_wait(&own_flags[f], token_in) && mine;
    }
    if (!mine) {
        arrived = 0u;
    }
    __threadfence();
    __syncthreads();
    const bool ok = arrived != 0;
    if (zero != nullptr) {
        for (uint32_t i = threadIdx.x; i < chunks; i += blockDim.x) {
            (reinterpret_cast<float4*>(zero) + at)[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }
    if (s_out != nullptr) {
        float sum = 0.0f;
        for (uint32_t i = threadIdx.x; i < chunks; i += blockDim.x) {
            sum += ares_q4_dot4(reinterpret_cast<const float4*>(inp)[i], (reinterpret_cast<const float4*>(m) + at)[i]);
        }
        sum = ares_block_sum(sum, partial);
        if (threadIdx.x == 0) {
            s_out[row] = ok ? sum : __int_as_float(0x7fc00000);
        }
    }
}

// Cuts the route record of a layer (expert_layout.cuh) into the record of
// this device and one record per peer: group g goes to peer k when
// `owner[expert]` is k + 1, and stays when it is 0. Every record keeps the picks
// and weights per row; its groups are the device's own, with `first_pair` counted
// over them. A peer's record is written into the peer's memory with -1 for every
// slot (its own table says where its experts are: ares_q4_route_recv), then the
// first of its flags = token. One block.
//
//   zero   `zero_values` f32 (a multiple of 4) that are cleared first, or
//          null: the buffer the device's experts add their outputs to
//   cap    n_rows * k of the record
ARES_KERNEL ares_q4_route_split(const uint8_t* record, const uint8_t* owner, uint8_t* own, const AresPeer* peers,
                                uint32_t n_peers, uint32_t token, float* zero, uint32_t zero_values,
                                uint32_t cap) {
    if (zero != nullptr) {
        for (uint32_t i = threadIdx.x; i < zero_values >> 2; i += blockDim.x) {
            reinterpret_cast<float4*>(zero)[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }
    const uint32_t* src = reinterpret_cast<const uint32_t*>(record + sizeof(AresRouteHeader));
    for (uint32_t i = threadIdx.x; i < 2 * cap; i += blockDim.x) {
        const uint32_t word = src[i];
        reinterpret_cast<uint32_t*>(own + sizeof(AresRouteHeader))[i] = word;
        for (uint32_t k = 0; k < n_peers; k++) {
            reinterpret_cast<uint32_t*>(ARES_GLOBAL(peers[k].data) + sizeof(AresRouteHeader))[i] = word;
        }
    }
    if (threadIdx.x == 0) {
        const AresRouteHeader head = *ares_route_header(record);
        const AresExpertGroup* groups = ares_route_groups(record, cap);
        // Each device's groups in the order of the record: this device's (owner 0), then
        // every peer's.
        for (uint32_t d = 0; d <= n_peers; d++) {
            uint8_t* to = ARES_GLOBAL(d == 0 ? own : peers[d - 1].data);
            AresExpertGroup* mine = const_cast<AresExpertGroup*>(ares_route_groups(to, cap));
            uint32_t n_mine = 0, pairs = 0, missing = 0;
            for (uint32_t g = 0; g < head.n_groups; g++) {
                AresExpertGroup group = groups[g];
                if (owner[group.expert] != d) {
                    continue;
                }
                group.first_pair = pairs;
                if (d == 0) {
                    missing += group.slot < 0 ? 1u : 0u;
                } else {
                    group.slot = -1;
                }
                mine[n_mine++] = group;
                pairs += __popc(group.rows);
            }
            AresRouteHeader out = head;
            out.n_groups = n_mine;
            out.n_missing = missing;
            *reinterpret_cast<AresRouteHeader*>(to) = out;
        }
    }
    __syncthreads();
    if (threadIdx.x == 0 && n_peers > 0) {
        __threadfence_system();
        for (uint32_t k = 0; k < n_peers; k++) {
            *reinterpret_cast<volatile uint32_t*>(ARES_GLOBAL(peers[k].flags)) = token;
        }
    }
}

// Waits for the record ares_q4_route_split wrote here, then gives every
// group its slot from this device's table and counts the experts without
// one. A record that never arrives becomes a record without groups. One
// block; one thread works.
ARES_KERNEL ares_q4_route_recv(uint8_t* record, const int32_t* slot_of, const uint32_t* flag, uint32_t token,
                               uint32_t cap) {
    if (threadIdx.x != 0) {
        return;
    }
    const bool ok = ares_q4_wait(flag, token);
    __threadfence();
    AresRouteHeader* head = reinterpret_cast<AresRouteHeader*>(record);
    if (!ok) {
        head->n_groups = 0;
        head->n_missing = 0;
        head->n_pairs = cap;
        return;
    }
    AresExpertGroup* groups = const_cast<AresExpertGroup*>(ares_route_groups(record, cap));
    uint32_t missing = 0;
    for (uint32_t g = 0; g < head->n_groups; g++) {
        const int32_t slot = slot_of[groups[g].expert];
        groups[g].slot = slot;
        missing += slot < 0 ? 1u : 0u;
    }
    head->n_missing = missing;
}

// The host route of an exchange (no peer access): what a peer's kernels wrote into page-locked
// host memory (`src`, announced by the `n_flags` flags at `src_flags`) is carried to where this
// device's kernels wait for it. Every block waits until the flags hold `token` or a later
// number, then copies its share of the `bytes` (a multiple of 16) to `dst`. With `dst_flags`
// (a launch of one block) the flags are then set there to the values the block found, so a
// kernel behind the relay that waits for `token` goes on, and one let go by the host (which
// writes the flags far ahead) stays let go. Flags that never come: nothing is copied or set,
// and the kernel behind waits as it would for the peer.
ARES_KERNEL ares_q4_relay(const uint8_t* src, const uint32_t* src_flags, uint8_t* dst, uint32_t* dst_flags,
                          uint32_t n_flags, uint32_t token, unsigned long long bytes) {
    __shared__ uint32_t arrived;
    if (threadIdx.x == 0) {
        arrived = 1u;
    }
    __syncthreads();
    bool mine = true;
    for (uint32_t f = threadIdx.x; f < n_flags; f += blockDim.x) {
        mine = ares_q4_wait(&src_flags[f], token) && mine;
    }
    if (!mine) {
        arrived = 0u;
    }
    __syncthreads();
    if (arrived == 0u) {
        return;
    }
    __threadfence_system();
    const unsigned long long chunks = bytes >> 4;
    const unsigned long long stride = static_cast<unsigned long long>(gridDim.x) * blockDim.x;
    for (unsigned long long i = static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x; i < chunks;
         i += stride) {
        reinterpret_cast<uint4*>(dst)[i] = __ldcv(reinterpret_cast<const uint4*>(src) + i);
    }
    if (dst_flags == nullptr) {
        return;
    }
    __threadfence();
    __syncthreads();
    for (uint32_t f = threadIdx.x; f < n_flags; f += blockDim.x) {
        const uint32_t value = reinterpret_cast<const volatile uint32_t*>(src_flags)[f];
        reinterpret_cast<volatile uint32_t*>(dst_flags)[f] = value;
    }
}
