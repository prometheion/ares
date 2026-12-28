// The loop over K and the products of the f16 prefill kernels without cooperative matrices; see
// `mm_tile_head.glsl`. The weights piece before it defines
//   void weights_setup()              once, after tid, wt and n_steps are known
//   void weights_load(uint s)         requests the data of step s (into registers)
//   void weights_store(uint s, uint st)  decodes it and writes the A tile of stage st
// The data of step s + 1 is loaded after the products of step s, into the other stage of the
// tiles, so that one barrier per step serves; the loads do not overlap the products within a
// workgroup (other workgroups cover them), which leaves the registers to the sums. Loaded
// before the products, as the kernels on cooperative matrices do, the probe product (Q4_K,
// 1024 x 4096 by 256 rows) took 11.9 ms against 10.7 on an Arrow Lake iGPU, where the
// compiler spilled, and 0.268 against 0.270 ms on an RTX 5060 Ti.
//
// The products are the register tiling of the branch without cooperative matrices of
// llama.cpp's `ggml/src/ggml-vulkan/vulkan-shaders/mul_mm.comp` (MIT, commit
// d92ea9bb126ab957849dd0c0f1f881a64de7dc86) in its medium shape, with the constants written
// in: 128 invocations in four groups of 32 ("warps", which here only order the invocations,
// they need not be subgroups), each group a 32 x 32 corner of the 64 x 64 tile (WM = WN = 32),
// each invocation two blocks of 4 weight rows (WMITER = 2, TM = 4) by two blocks of 2
// activation rows (WNITER = 2, TN = 2): 8 x 4 sums in f32. The tiles hold f16 pairs along K,
// as llama.cpp's `buf_a` and `buf_b` of FLOAT_TYPEV2, and each pair is one `dot_product` of
// two fused multiply-adds. The words of two pairs of a row are read together (PAIRS): one pair
// at a time, as the port did, the probe took 19.3 ms on the iGPU and 0.258 / 0.274 ms (f32 /
// f16 sums) on the RTX 5060 Ti, two at a time 10.7 and 0.270 / 0.197.
//
//   ARES_ACC32 = 1   f32 accumulation (PrefillPath::F16): each pair is unpacked to f32
//   ARES_ACC32 = 0   f16 accumulation in pairs (one f16vec2 fused multiply-add per pair, the
//                    even and the odd values of K in its two halves), added to the f32 sums
//                    after every step of 64 values of K (PrefillPath::F16Flush; the activations
//                    are divided per row by a power of two so that the largest is below 1, so
//                    no partial sum of 32 products can overflow). Where the device runs f16 at
//                    twice the rate of f32, as Intel's and AMD's GPUs do, this is up to twice as
//                    fast, and the host measures which at load.

const uint WM = 32;
const uint WN = 32;
const uint WMITER = 2;
const uint TM = 4;
const uint TN = 2;
const uint WNITER = (WM * WN) / (32 * TM * TN * WMITER);
const uint WSUBM = WM / WMITER;
const uint WSUBN = WN / WNITER;
const uint PAIRS = 2;

void main() {
    const uint n_wt = (pc.n_out + MT - 1) / MT;
    const uint n_bt = (pc.n_rows + NT - 1) / NT;
    // The workgroups of one group of activation tiles take all weight tiles in turn.
    const uint64_t group = ares_group();
    if (group >= uint64_t(n_wt) * uint64_t(n_bt)) {
        return;
    }
    const uint id = uint(group);
    const uint g_all = pc.group * n_wt;
    const uint gi = id / g_all;
    const uint g_eff = min(pc.group, n_bt - gi * pc.group);
    const uint within = id - gi * g_all;
    wt = within / g_eff;
    const uint bt = gi * pc.group + within % g_eff;
    if (wt >= n_wt) {
        return;
    }
    tid = gl_LocalInvocationID.x;
    n_steps = pc.n_in >> 6;

    // mul_mm.comp's warp_i, tiw, tiwr, tiwc, warp_r and warp_c.
    const uint warp_i = tid / 32;
    const uint tiw = tid % 32;
    const uint tiwr = tiw % (WSUBM / TM);
    const uint tiwc = tiw / (WSUBM / TM);
    const uint warp_r = warp_i % (MT / WM);
    const uint warp_c = warp_i / (MT / WM);

    // sums[(wsic * TN + cc) * WMITER * TM + wsir * TM + j]: weight row
    // warp_r * WM + wsir * WSUBM + tiwr * TM + j by activation row
    // warp_c * WN + wsic * WSUBN + tiwc * TN + cc.
    float sums[WMITER * TM * WNITER * TN];
    [[unroll]] for (uint i = 0; i < WMITER * TM * WNITER * TN; i++) {
        sums[i] = 0.0;
    }
#if !ARES_ACC32
    f16vec2 part[WMITER * TM * WNITER * TN];
    [[unroll]] for (uint i = 0; i < WMITER * TM * WNITER * TN; i++) {
        part[i] = f16vec2(0.0hf);
    }
#endif

    weights_setup();
    barrier();

    // The activation tile of step s: 64 rows of 64 halves = 8 vectors of 16 bytes each,
    // 4 per invocation.
    uvec4 xa[4];

#define LOAD_ACT(s)                                                                         \
    [[unroll]] for (uint i = 0; i < 4; i++) {                                               \
        const uint idx = tid + 128 * i;                                                     \
        const uint row = min(bt * NT + (idx >> 3), pc.n_rows - 1);                          \
        xa[i] = ld16(pc.act + 2 * (uint64_t(row) * pc.n_in + uint64_t(s) * 64) +            \
                     16 * (idx & 7u));                                                      \
    }
#define STORE_ACT(st)                                                                       \
    [[unroll]] for (uint i = 0; i < 4; i++) {                                               \
        const uint idx = tid + 128 * i;                                                     \
        const uint at = (idx >> 3) * ROW + 4 * (idx & 7u);                                  \
        sb[st][at] = xa[i].x;                                                               \
        sb[st][at + 1] = xa[i].y;                                                           \
        sb[st][at + 2] = xa[i].z;                                                           \
        sb[st][at + 3] = xa[i].w;                                                           \
    }

    weights_load(0u);
    LOAD_ACT(0u)
    weights_store(0u, 0u);
    STORE_ACT(0u)
    barrier();

    for (uint ks = 0; ks < n_steps; ks++) {
        const uint cur = ks & 1u;
        const uint nxt = cur ^ 1u;
        const bool more = ks + 1 < n_steps;
        // --- the products of step ks: 32 pairs of K --------------------------------------
        // PAIRS pairs of K at a time: the words of a row lie side by side.
        for (uint i = 0; i < 32; i += PAIRS) {
            uint wa[WMITER * TM][PAIRS];
            [[unroll]] for (uint wsir = 0; wsir < WMITER; wsir++) {
                [[unroll]] for (uint j = 0; j < TM; j++) {
                    const uint at = (warp_r * WM + wsir * WSUBM + tiwr * TM + j) * ROW + i;
                    [[unroll]] for (uint h = 0; h < PAIRS; h++) {
                        wa[wsir * TM + j][h] = sa[cur][at + h];
                    }
                }
            }
            [[unroll]] for (uint wsic = 0; wsic < WNITER; wsic++) {
                [[unroll]] for (uint cc = 0; cc < TN; cc++) {
                    const uint at_b = (warp_c * WN + wsic * WSUBN + tiwc * TN + cc) * ROW + i;
                    uint wb[PAIRS];
                    [[unroll]] for (uint h = 0; h < PAIRS; h++) {
                        wb[h] = sb[cur][at_b + h];
                    }
                    [[unroll]] for (uint h = 0; h < PAIRS; h++) {
#if ARES_ACC32
                        const vec2 cache_b = unpackHalf2x16(wb[h]);
                        [[unroll]] for (uint m = 0; m < WMITER * TM; m++) {
                            const uint at = (wsic * TN + cc) * WMITER * TM + m;
                            const vec2 cache_a = unpackHalf2x16(wa[m][h]);
                            sums[at] = fma(cache_a.x, cache_b.x, fma(cache_a.y, cache_b.y, sums[at]));
                        }
#else
                        const f16vec2 cache_b = unpackFloat2x16(wb[h]);
                        [[unroll]] for (uint m = 0; m < WMITER * TM; m++) {
                            const uint at = (wsic * TN + cc) * WMITER * TM + m;
                            part[at] = fma(unpackFloat2x16(wa[m][h]), cache_b, part[at]);
                        }
#endif
                    }
                }
            }
        }
#if !ARES_ACC32
        // The partial sums of 64 products go to f32.
        [[unroll]] for (uint at = 0; at < WMITER * TM * WNITER * TN; at++) {
            sums[at] += float(part[at].x) + float(part[at].y);
            part[at] = f16vec2(0.0hf);
        }
#endif
        if (more) {
            weights_load(ks + 1);
            LOAD_ACT(ks + 1)
            weights_store(ks + 1, nxt);
            STORE_ACT(nxt)
        }
        barrier();
    }

    // --- the result, with the factor of each activation row (convert_act_f16.comp) put back.
    const uint64_t scales = pc.act + act_ds_offset(uint64_t(pc.n_rows) * pc.n_in * 2);
    [[unroll]] for (uint wsic = 0; wsic < WNITER; wsic++) {
        [[unroll]] for (uint cc = 0; cc < TN; cc++) {
            const uint n = bt * NT + warp_c * WN + wsic * WSUBN + tiwc * TN + cc;
            if (n >= pc.n_rows) {
                continue;
            }
            float factor = ldf1(scales + 4 * uint64_t(n));
#ifdef ARES_UNIT
            factor *= pc.factor * ARES_UNIT;
#endif
            [[unroll]] for (uint wsir = 0; wsir < WMITER; wsir++) {
                [[unroll]] for (uint j = 0; j < TM; j++) {
                    const uint m = wt * MT + warp_r * WM + wsir * WSUBM + tiwr * TM + j;
                    if (m < pc.n_out) {
                        FloatRef(pc.y + 4 * (uint64_t(n) * pc.n_out + m)).v[0] =
                            sums[(wsic * TN + cc) * WMITER * TM + wsir * TM + j] * factor;
                    }
                }
            }
        }
    }
}
