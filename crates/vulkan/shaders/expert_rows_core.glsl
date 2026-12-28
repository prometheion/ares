// The loop over K, the products and the epilogues of the many-row expert kernels; see
// `expert_rows_head.glsl`. The loads and the products are those of `mm_f16_core.glsl` (on
// cooperative matrices) and `mm_tile_core.glsl` (on tiles: the register tiling of llama.cpp's
// `ggml/src/ggml-vulkan/vulkan-shaders/mul_mm.comp`, MIT, commit
// d92ea9bb126ab957849dd0c0f1f881a64de7dc86).

const uint HIDDEN_BLOCK = 16;  // hidden values that share an exponent
const int LEAST_EXPONENT = -100;  // of a block, and the one of a block of zeros

layout(buffer_reference, std430, buffer_reference_align = 16) writeonly buffer OutVec4 { uvec4 v[]; };
layout(buffer_reference, std430, buffer_reference_align = 1) writeonly buffer OutByte { int8_t v[]; };
layout(buffer_reference, std430, buffer_reference_align = 8) readonly buffer Addresses { uint64_t v[]; };

uint64_t wrow;   // the weight row of this invocation
uint dec[16];    // its unit of 32 values of the step to come, as f16 pairs
uvec4 xa[NT / 16];

uint item_first;
uint item_count;
uint item_expert;

// The weight row `r` of the workgroup's tile. gate_up: 16 rows of gate, the same 16 of up, the
// next 16 of gate and of up, so that one subgroup's corner has both of a hidden value.
uint64_t weight_row(uint64_t slot, uint weight_tile, uint r) {
    const uint64_t row_bytes = uint64_t(pc.n_in / BLOCK_VALUES) * BLOCK_BYTES;
#if ER_DOWN
    return slot + pc.matrix + uint64_t(weight_tile * MT + r) * row_bytes;
#else
    const uint row = weight_tile * (MT / 2) + (r >> 5) * 16 + (r & 15u);
    return slot + ((r & 16u) != 0u ? uint64_t(pc.matrix) : uint64_t(0)) + uint64_t(row) * row_bytes;
#endif
}

void load_step(uint s) {
    md_unit(wrow, 2 * s + (tid & 1u), dec);
    [[unroll]] for (uint i = 0; i < NT / 16; i++) {
        const uint idx = tid + 128 * i;
        const uint n = idx >> 3;
        const uint q = idx & 7u;
        if (n < item_count) {
#if ER_DOWN
            const uint pos = item_first + n;
            const uvec4 h = ld16(pc.input_ + 2 * (uint64_t(pos) * pc.n_in + uint64_t(s) * 64) + 16 * q);
            // The exponent of the block of 16 these 8 values are in, against the row's.
            const uint word = ld4(pc.scales + uint64_t(pos) * (pc.n_in / HIDDEN_BLOCK) + 4 * s);
            const int e = int(word << (24 - 8 * (q >> 1))) >> 24;
            const f16vec2 f = f16vec2(float16_t(ldexp(1.0, max(e - row_exponent[n], -126))));
            [[unroll]] for (uint c = 0; c < 4; c++) {
                xa[i][c] = packFloat2x16(unpackFloat2x16(h[c]) * f);
            }
#else
            xa[i] = ld16(pc.input_ + 2 * (uint64_t(pair_row[n]) * pc.n_in + uint64_t(s) * 64) + 16 * q);
#endif
        } else {
            xa[i] = uvec4(0);
        }
    }
}

void store_step(uint stage) {
    const uint at = stage * MT * ROW + (tid >> 1) * ROW + 16 * (tid & 1u);
    [[unroll]] for (uint q = 0; q < 16; q++) {
        sa[at + q] = dec[q];
    }
    [[unroll]] for (uint i = 0; i < NT / 16; i++) {
        const uint idx = tid + 128 * i;
#if ER_COOP
        sb[stage * NT * ROW16 + (idx >> 3) * ROW16 + (idx & 7u)] = xa[i];
#else
        const uint to = stage * NT * ROW + (idx >> 3) * ROW + 4 * (idx & 7u);
        [[unroll]] for (uint c = 0; c < 4; c++) {
            sb[to + c] = xa[i][c];
        }
#endif
    }
}

#if ER_COOP
// Each of the four subgroups takes 32 weight rows (two matrices of 16) by half of the pairs, or with
// 16 pairs, which are one matrix, 16 weight rows. A sum adds its products in the order of K at
// every size, so that the values of a pair are the same bits whatever the size.
const uint NA = NT == 16 ? 1 : 2;
const uint NB = NT == 64 ? 2 : 1;

coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> acc[NA][NB];

// The first weight row and the first pair of this subgroup.
uint first_weight() { return NA == 1 ? (tid >> 5) * 16 : (tid >> 6) * 32; }
uint first_pair() { return NA == 1 ? 0 : ((tid >> 5) & 1u) * (NT / 2); }
#else
// The register tiling of mul_mm.comp as in mm_tile_core.glsl: 128 invocations in four groups of
// 32, each group 32 weight rows by half of the pairs, each invocation two blocks of 4 weight rows
// by one or two blocks of 2 pairs.
const uint WM = 32;
const uint WN = NT / 2;
const uint WMITER = 2;
const uint TM = 4;
const uint TN = 2;
const uint WNITER = NT / 32;
const uint WSUBM = WM / WMITER;
const uint WSUBN = WN / WNITER;
const uint PAIRS = 2;

float sums[WMITER * TM * WNITER * TN];
#endif

void products_begin() {
#if ER_COOP
    [[unroll]] for (uint a = 0; a < NA; a++) {
        [[unroll]] for (uint b = 0; b < NB; b++) {
            acc[a][b] = coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0.0);
        }
    }
#else
    [[unroll]] for (uint i = 0; i < WMITER * TM * WNITER * TN; i++) {
        sums[i] = 0.0;
    }
#endif
}

// The products of the 64 values of K in stage `cur`.
void products(uint cur) {
    const uint a0 = cur * MT * ROW;
#if ER_COOP
    const uint m_base = first_weight();
    const uint n_base = first_pair();
    const uint b0 = cur * NT * ROW16;
    [[unroll]] for (uint kk = 0; kk < 4; kk++) {
        coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA> ma[NA];
        coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB> mb[NB];
        [[unroll]] for (uint a = 0; a < NA; a++) {
            coopMatLoad(ma[a], sa, a0 + (m_base + 16 * a) * ROW + 8 * kk, ROW,
                        gl_CooperativeMatrixLayoutRowMajor);
        }
        [[unroll]] for (uint b = 0; b < NB; b++) {
            coopMatLoad(mb[b], sb, b0 + (n_base + 16 * b) * ROW16 + 2 * kk, ROW16,
                        gl_CooperativeMatrixLayoutColumnMajor);
        }
        [[unroll]] for (uint a = 0; a < NA; a++) {
            [[unroll]] for (uint b = 0; b < NB; b++) {
                acc[a][b] = coopMatMulAdd(ma[a], mb[b], acc[a][b]);
            }
        }
    }
#else
    const uint warp_r = (tid / 32) % 2;
    const uint warp_c = tid / 64;
    const uint tiwr = (tid % 32) % (WSUBM / TM);
    const uint tiwc = (tid % 32) / (WSUBM / TM);
    const uint b0 = cur * NT * ROW;
    for (uint i = 0; i < 32; i += PAIRS) {
        uint wa[WMITER * TM][PAIRS];
        [[unroll]] for (uint wsir = 0; wsir < WMITER; wsir++) {
            [[unroll]] for (uint j = 0; j < TM; j++) {
                const uint at = a0 + (warp_r * WM + wsir * WSUBM + tiwr * TM + j) * ROW + i;
                [[unroll]] for (uint h = 0; h < PAIRS; h++) {
                    wa[wsir * TM + j][h] = sa[at + h];
                }
            }
        }
        [[unroll]] for (uint wsic = 0; wsic < WNITER; wsic++) {
            [[unroll]] for (uint cc = 0; cc < TN; cc++) {
                const uint at_b = b0 + (warp_c * WN + wsic * WSUBN + tiwc * TN + cc) * ROW + i;
                [[unroll]] for (uint h = 0; h < PAIRS; h++) {
                    const vec2 vb = unpackHalf2x16(sb[at_b + h]);
                    [[unroll]] for (uint m = 0; m < WMITER * TM; m++) {
                        const uint at = (wsic * TN + cc) * WMITER * TM + m;
                        const vec2 va = unpackHalf2x16(wa[m][h]);
                        sums[at] = fma(va.x, vb.x, fma(va.y, vb.y, sums[at]));
                    }
                }
            }
        }
    }
#endif
}

// The sums into shared memory: weight row r of pair n at n * 64 + r.
void stage_sums() {
#if ER_COOP
    [[unroll]] for (uint a = 0; a < NA; a++) {
        [[unroll]] for (uint b = 0; b < NB; b++) {
            coopMatStore(acc[a][b], sa, (first_pair() + 16 * b) * MT + first_weight() + 16 * a, MT,
                         gl_CooperativeMatrixLayoutColumnMajor);
        }
    }
#else
    const uint warp_r = (tid / 32) % 2;
    const uint warp_c = tid / 64;
    const uint tiwr = (tid % 32) % (WSUBM / TM);
    const uint tiwc = (tid % 32) / (WSUBM / TM);
    [[unroll]] for (uint wsic = 0; wsic < WNITER; wsic++) {
        [[unroll]] for (uint cc = 0; cc < TN; cc++) {
            const uint n = warp_c * WN + wsic * WSUBN + tiwc * TN + cc;
            [[unroll]] for (uint wsir = 0; wsir < WMITER; wsir++) {
                [[unroll]] for (uint j = 0; j < TM; j++) {
                    sa[n * MT + warp_r * WM + wsir * WSUBM + tiwr * TM + j] =
                        floatBitsToUint(sums[(wsic * TN + cc) * WMITER * TM + wsir * TM + j]);
                }
            }
        }
    }
#endif
}

float staged_sum(uint n, uint r) { return uintBitsToFloat(sa[n * MT + r]); }

#ifdef ARES_UNIT
// What the outputs of matrix `which` (gate, up, down) of the item's expert are multiplied by.
float expert_factor(uint which) {
    return pc.factors == 0 ? ARES_UNIT
                           : ldf1(pc.factors + 16 * uint64_t(item_expert) + 4 * which) * ARES_UNIT;
}
#else
float expert_factor(uint which) { return 1.0; }
#endif

#if ER_DOWN

// The largest exponent of each of the item's pairs.
void setup_exponents() {
    if (tid < NT) {
        row_exponent[tid] = -128;
    }
    barrier();
    const uint words = pc.n_in / (4 * HIDDEN_BLOCK);
    for (uint i = tid; i < item_count * words; i += 128) {
        const uint n = i / words;
        const int w = int(ld4(pc.scales + 4 * (uint64_t(item_first + n) * words + i % words)));
        const int m = max(max(w >> 24, (w << 8) >> 24), max((w << 16) >> 24, (w << 24) >> 24));
        atomicMax(row_exponent[n], m);
    }
}

void epilogue(uint weight_tile, PlanAt l) {
    // Consecutive invocations add to consecutive values of one row.
    const uint r = tid & 63u;
    [[unroll]] for (uint i = 0; i < NT / 2; i++) {
        const uint n = (tid >> 6) + 2 * i;
        if (n < item_count) {
            const uint pos = item_first + n;
            const float weight = uintBitsToFloat(plan_word(l.weight, pos)) * expert_factor(2);
            const float v = ldexp(staged_sum(n, r), row_exponent[n]) * weight;
            const int shift = sum_shift(ldf1(pc.beside + 4 * uint64_t(pair_row[n])));
            sum_add(pc.output_ + 8 * (uint64_t(pair_row[n]) * pc.n_out + weight_tile * MT + r),
                    ldexp(v, shift));
        }
    }
}

#else

// Stores the block `block` of the hidden values of the pair at sorted position `pos`.
void store_block(uint pos, uint block, float v[HIDDEN_BLOCK]) {
    float m = 0.0;
    [[unroll]] for (uint j = 0; j < HIDDEN_BLOCK; j++) {
        m = max(m, abs(v[j]));
    }
    // The down kernel brings the blocks of a pair to its largest exponent: a block of zeros must
    // not be the one that sets it.
    int e = LEAST_EXPONENT;
    if (isinf(m) || isnan(m)) {
        e = 0;
    } else if (m > 0.0) {
        const float f = frexp(m, e);
        e = clamp(e, LEAST_EXPONENT, 100);
    }
    const float inv = ldexp(1.0, -e);
    uvec4 packed[2];
    [[unroll]] for (uint j = 0; j < 8; j++) {
        packed[j >> 2][j & 3u] =
            packFloat2x16(f16vec2(float16_t(v[2 * j] * inv), float16_t(v[2 * j + 1] * inv)));
    }
    const uint64_t at = pc.output_ + 2 * (uint64_t(pos) * pc.n_out + block * HIDDEN_BLOCK);
    OutVec4(at).v[0] = packed[0];
    OutVec4(at + 16).v[0] = packed[1];
    OutByte(pc.beside + uint64_t(pos) * (pc.n_out / HIDDEN_BLOCK) + block).v[0] = int8_t(e);
}

void epilogue(uint weight_tile, PlanAt l) {
    // A pair and a block of 16 rows an invocation: gate at rows 32 h .., up 16 behind. Without a
    // gate these are the two halves of up's rows, a block of hidden values each.
    const uint n = tid >> 1;
    const uint h = tid & 1u;
    if (n >= item_count) {
        return;
    }
    const float scale = ldf1(pc.scales + 4 * uint64_t(pair_row[n]));
    const float scale_a = scale * expert_factor(0), scale_b = scale * expert_factor(1);
    const bool gated = pc.act == ACT_SWIGLU;
    float v[HIDDEN_BLOCK];
    [[unroll]] for (uint j = 0; j < HIDDEN_BLOCK; j++) {
        const float a = staged_sum(n, 32 * h + j) * scale_a;
        const float b = staged_sum(n, 32 * h + 16 + j) * scale_b;
        v[j] = gated ? act_swiglu(a, b, pc.clamp_at) : act_squared_relu(a, pc.clamp_at);
    }
    const uint block = 2 * weight_tile + h;
    store_block(item_first + n, block, v);
    if (!gated) {
        [[unroll]] for (uint j = 0; j < HIDDEN_BLOCK; j++) {
            v[j] = act_squared_relu(staged_sum(n, 32 * h + 16 + j) * scale_b, pc.clamp_at);
        }
        store_block(item_first + n, block + pc.n_out / (2 * HIDDEN_BLOCK), v);
    }
}

#endif

void main() {
    const PlanAt l = plan_at(pc.plan, pc.n_experts, pc.n_pairs, pc.tile);
    const uint max_items = plan_max_items(pc.n_experts, pc.n_pairs, pc.tile);
    const uint group = uint(ares_group());
    const uint item = group % max_items;
    const uint weight_tile = group / max_items;
#if ER_DOWN
    const uint weight_tiles = pc.n_out / MT;
#else
    // 32 rows of the pair a workgroup; an up without a gate has half of its rows in each.
    const uint weight_tiles = pc.n_out / (pc.act == ACT_SWIGLU ? MT / 2 : MT);
#endif
    if (weight_tile >= weight_tiles || item >= plan_word(pc.plan, 0)) {
        return;
    }
    tid = gl_LocalInvocationID.x;
    const uint64_t item_at = l.items + 16 * uint64_t(item);
    const uint expert = plan_word(item_at, 0);
    item_expert = expert;
    item_first = plan_word(item_at, 1);
    item_count = plan_word(item_at, 2);
    const uint64_t slot = Addresses(pc.addresses + 8 * uint64_t(expert)).v[0];
    if (slot == 0) {
#if !ER_DOWN
        if (weight_tile == 0 && tid == 0) {
            atomicAdd(PlanWords(pc.plan).v[2], item_count, gl_ScopeQueueFamily,
                      gl_StorageSemanticsNone, gl_SemanticsRelaxed);
            PlanWords(l.missing + 4 * uint64_t(expert)).v[0] = 1;
        }
#endif
        return;
    }
    for (uint i = tid; i < NT; i += 128) {
        pair_row[i] = i < item_count ? plan_word(l.row, item_first + i) : 0;
    }
#if ER_DOWN
    setup_exponents();
#endif
    md_init();
    wrow = weight_row(slot, weight_tile, tid >> 1);
    products_begin();
    barrier();
    load_step(0);
    store_step(0);
    barrier();
    const uint n_steps = pc.n_in >> 6;
    for (uint ks = 0; ks < n_steps; ks++) {
        const uint cur = ks & 1u;
        const bool more = ks + 1 < n_steps;
        // On cooperative matrices the data of the next step is on its way while the products
        // run; on tiles it is loaded behind them, which leaves the registers to the sums
        // (measured on an Intel iGPU, `mm_tile_core.glsl`).
#if ER_COOP
        if (more) {
            load_step(ks + 1);
        }
#endif
        products(cur);
        if (more) {
#if !ER_COOP
            load_step(ks + 1);
#endif
            store_step(cur ^ 1u);
        }
        barrier();
    }
    stage_sums();
    barrier();
    epilogue(weight_tile, l);
}
