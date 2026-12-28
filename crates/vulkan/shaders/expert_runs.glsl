// The many-row expert kernels in narrow warps (warp.glsl): the same two stages as
// expert_rows_{head,core}.glsl over the same plan, with the integer products of the decode kernels
// (mmvq.glsl) in place of f16 tiles, for devices on which those are faster (`ExpertRowKernels`,
// Intel's integrated GPUs). build.rs makes a source per quantized type and role of
// mmvq_common.glsl, the type's file and this one.
//
//   gate_up (ER_DOWN 0)   hidden[pair] = silu(gate_e x) * (up_e x), or squared_relu(up_e x) of
//                         experts without a gate (expert_act.glsl), quantized to int8
//   down    (ER_DOWN 1)   sum[row] += weight * (down_e hidden[pair]), in fixed point
//
// A workgroup takes a run of up to ER_RUN pairs of an item and 32 hidden values or 32 rows of
// down. The weights of an output row are decoded once for the run. An expert without a gate is the
// two halves of up's rows in the places of gate and up: two tiles of 32 hidden values.
//
// - The activations are int8 rows with their (scale, sum) pairs (expert_runs_act.comp).
// - The hidden values of a pair are codes at its sorted position, `n_ff` bytes, with a pair per 32
//   of them behind the codes of all pairs, as the decode kernels write them (expert_ffn.glsl).
// - An expert without an address is not read: its pairs are counted in the plan's header and the
//   expert is flagged (gate_up), and add nothing.
//
// Grid: `max_items` items by the tiles of weight rows by the runs of an item, the items fastest.

#include "expert_rows_plan.glsl"
#include "warp.glsl"
#include "expert_act.glsl"
#extension GL_KHR_memory_scope_semantics : require
#extension GL_EXT_shader_explicit_arithmetic_types_int8 : require
#if ER_DOWN
#include "expert_rows_sum.glsl"
#endif

layout(local_size_x = ARES_MMVQ_WARPS * 32) in;

layout(push_constant, std430) uniform Push {
    uint64_t addresses;  // per expert a u64: where its slot begins, 0 for none
    uint64_t plan;
    uint64_t codes;      // gate_up: the activations; down: the hidden values
    uint64_t pairs;      // their (scale, sum) pairs
    uint64_t output_;    // gate_up: the hidden values; down: the rows' sums
    uint64_t beside;     // gate_up: the pairs of the hidden values; down: the factors of the rows
    uint64_t tables;
    uint matrix;         // gate_up: where up begins in a slot; down: where down begins
    uint n_in;           // the length of a weight row
    uint n_out;          // the weight rows
    uint n_experts;
    uint n_pairs;
    uint tile;           // the pairs of an item of the plan
    uint64_t factors;    // of the experts' matrices, four an expert; 0 where the file has none
#if !ER_DOWN
    uint act;            // the activation and its clamp or bound (expert_act.glsl)
    float clamp_at;
#endif
} pc;

layout(buffer_reference, std430, buffer_reference_align = 8) readonly buffer Addresses { uint64_t v[]; };
layout(buffer_reference, std430, buffer_reference_align = 1) writeonly buffer ByteOut { uint8_t v[]; };
layout(buffer_reference, std430, buffer_reference_align = 8) writeonly buffer PairOut { vec2 v[]; };

const uint NB = ER_RUN;
const uint TILE = 32;  // hidden values, or rows of down, of a workgroup
const uint WARPS = ARES_MMVQ_WARPS * 32 / WARP;
// Gate and up of one hidden value, or two rows of down.
const uint NR = 2;
const uint UNITS = ER_DOWN != 0 ? TILE / NR : TILE;

shared uint act_row[NB];

// What the outputs of matrix `which` (gate, up, down) of an expert are multiplied by.
float expert_factor(uint expert, uint which) {
#ifdef ARES_UNIT
    return pc.factors == 0 ? ARES_UNIT : ldf1(pc.factors + 16 * uint64_t(expert) + 4 * which) * ARES_UNIT;
#else
    return 1.0;
#endif
}

// The products of the NR weight rows at `wrow` with the run's activation rows: the loop of
// mmvq.glsl in narrow warps.
void dots(uint64_t wrow[NR], uint count, uint lane, inout float acc[NR][NB]) {
    const uint pieces = pc.n_in / BLOCK_VALUES * LANES;
    const uint groups_per_row = pc.n_in >> 5;
    for (uint piece = lane; piece < pieces; piece += WARP) {
        const uint kb = piece / LANES;
        const uint slot = piece % LANES;
        W wr[NR];
        [[unroll]] for (uint r = 0; r < NR; r++) {
            wr[r] = load_w(wrow[r] + uint64_t(kb) * BLOCK_BYTES, slot);
        }
        [[unroll]] for (uint b = 0; b < NB; b++) {
            if (b < count) {
                const A a = load_a(
                    pc.codes + uint64_t(act_row[b]) * pc.n_in + uint64_t(kb) * BLOCK_VALUES,
                    pc.pairs + 8 * (uint64_t(act_row[b]) * groups_per_row + uint64_t(kb) * (BLOCK_VALUES / 32)),
                    slot);
                [[unroll]] for (uint r = 0; r < NR; r++) {
                    dot_acc(acc[r][b], wr[r], a);
                }
            }
        }
    }
}

#if !ER_DOWN
// Whether the activation is SwiGLU without a clamp, known when the pipeline is made: the arguments
// `act` and `clamp_at` took 1 to 2 % of the time of these kernels
// (docs/dev/experiments/expert-kinds.md). expert_rows.rs makes the other pipeline where a model
// has another activation.
layout(constant_id = 101) const bool PLAIN = true;
// The tile's hidden values, and without a gate those of the second half of up's rows.
shared float hidden[PLAIN ? 1 : 2][NB][TILE];
// Of the NB / 4 rows an invocation quantizes one after the other: each warp's maximum and sum.
const uint TURNS = NB * TILE / (ARES_MMVQ_WARPS * 32);
shared float parts[TURNS][ARES_MMVQ_WARPS * 4];

// Quantizes the 32 values of every row of the run in `hidden[half_]` into the tile `out_tile` of
// its pairs: 32 invocations a row, as quantize_act.comp a group. All invocations of the workgroup
// call it together.
void store_hidden(uint half_, uint out_tile, uint first, uint count, uint warp, uint lane) {
    const uint tid = warp * WARP + lane;
    const uint value = tid & 31u;
    const uint warps = 32u / WARP;
    const uint first_warp = warp & ~(warps - 1u);
    float v[TURNS];
    float d[TURNS];
    float code[TURNS];
    [[unroll]] for (uint i = 0; i < TURNS; i++) {
        const uint b = (tid >> 5) + i * ARES_MMVQ_WARPS;
        v[i] = b < count ? hidden[half_][b][value] : 0.0;
        const float most = warp_max(abs(v[i]));
        if (lane == 0) {
            parts[i][warp] = most;
        }
    }
    barrier();
    [[unroll]] for (uint i = 0; i < TURNS; i++) {
        float amax = 0.0;
        for (uint w = 0; w < warps; w++) {
            amax = max(amax, parts[i][first_warp + w]);
        }
        d[i] = div_rn(amax, 127.0);
        code[i] = (amax != 0.0 && !isnan(amax)) ? round_away(div_rn(v[i], d[i])) : 0.0;
    }
    barrier();
    [[unroll]] for (uint i = 0; i < TURNS; i++) {
        const float sum = warp_add(code[i]);
        if (lane == 0) {
            parts[i][warp] = sum;
        }
    }
    barrier();
    [[unroll]] for (uint i = 0; i < TURNS; i++) {
        const uint b = (tid >> 5) + i * ARES_MMVQ_WARPS;
        if (b < count) {
            const uint64_t pos = first + b;
            ByteOut(pc.output_ + pos * pc.n_out + out_tile * TILE + value).v[0] = uint8_t(int(code[i]));
            if (value == 0) {
                float sum = 0.0;
                for (uint w = 0; w < warps; w++) {
                    sum += parts[i][first_warp + w];
                }
                precise float s = d[i] * sum;
                PairOut(pc.beside + 8 * (pos * (pc.n_out >> 5) + out_tile)).v[0] = vec2(d[i], s);
            }
        }
    }
}
#endif

void main() {
    const PlanAt l = plan_at(pc.plan, pc.n_experts, pc.n_pairs, pc.tile);
    const uint max_items = plan_max_items(pc.n_experts, pc.n_pairs, pc.tile);
#if ER_DOWN
    const uint weight_tiles = pc.n_out / TILE;
#else
    // 32 rows of the pair a workgroup; an up without a gate has half of its rows in each.
    const uint weight_tiles = pc.n_out / (PLAIN || pc.act == ACT_SWIGLU ? TILE : 2 * TILE);
#endif
    const uint group = uint(ares_group());
    const uint item = group % max_items;
    const uint weight_tile = group / max_items % weight_tiles;
    const uint run = group / max_items / weight_tiles;
    if (run * NB >= pc.tile || item >= plan_word(pc.plan, 0)) {
        return;
    }
    const uint64_t item_at = l.items + 16 * uint64_t(item);
    const uint expert = plan_word(item_at, 0);
    const uint in_item = plan_word(item_at, 2);
    if (run * NB >= in_item) {
        return;
    }
    const uint first = plan_word(item_at, 1) + run * NB;
    const uint count = min(in_item - run * NB, NB);
    const uint warp = warp_index();
    const uint lane = warp_lane();
    const uint tid = warp * WARP + lane;
    const uint64_t slot_at = Addresses(pc.addresses + 8 * uint64_t(expert)).v[0];
    if (slot_at == 0) {
#if !ER_DOWN
        if (weight_tile == 0 && tid == 0) {
            atomicAdd(PlanWords(pc.plan).v[2], count, gl_ScopeQueueFamily,
                      gl_StorageSemanticsNone, gl_SemanticsRelaxed);
            PlanWords(l.missing + 4 * uint64_t(expert)).v[0] = 1;
        }
#endif
        return;
    }
    mmvq_init(tid, pc.tables);
    mmvq_lane = lane;
    if (tid < NB) {
#if ER_DOWN
        act_row[tid] = first + tid;  // the hidden values lie at the sorted positions
#else
        act_row[tid] = tid < count ? plan_word(l.row, first + tid) : 0;
#endif
    }
    barrier();
    const uint64_t row_bytes = uint64_t(pc.n_in / BLOCK_VALUES) * BLOCK_BYTES;
    [[unroll]] for (uint turn = 0; turn < 4; turn++) {
        const uint unit = warp + turn * WARPS;
        if (unit < UNITS) {
            uint64_t wrow[NR];
#if ER_DOWN
            const uint row0 = weight_tile * TILE + NR * unit;
            [[unroll]] for (uint r = 0; r < NR; r++) {
                wrow[r] = slot_at + pc.matrix + uint64_t(row0 + r) * row_bytes;
            }
#else
            const uint row0 = weight_tile * TILE + unit;
            wrow[0] = slot_at + uint64_t(row0) * row_bytes;
            wrow[1] = wrow[0] + pc.matrix;
#endif
            float acc[NR][NB];
            [[unroll]] for (uint r = 0; r < NR; r++) {
                [[unroll]] for (uint b = 0; b < NB; b++) {
                    acc[r][b] = 0.0;
                }
            }
            dots(wrow, count, lane, acc);
            [[unroll]] for (uint b = 0; b < NB; b++) {
                if (b < count) {
                    const float s0 = warp_add(acc[0][b]);
                    const float s1 = warp_add(acc[1][b]);
                    if (lane == 0) {
#if ER_DOWN
                        const uint pos = first + b;
                        const uint row = plan_word(l.row, pos);
                        const float weight = uintBitsToFloat(plan_word(l.weight, pos)) * expert_factor(expert, 2);
                        const int shift = sum_shift(ldf1(pc.beside + 4 * uint64_t(row)));
                        const uint64_t at = pc.output_ + 8 * (uint64_t(row) * pc.n_out + row0);
                        sum_add(at, ldexp(s0 * weight, shift));
                        sum_add(at + 8, ldexp(s1 * weight, shift));
#else
                        const float a = s0 * expert_factor(expert, 0);
                        const float u = s1 * expert_factor(expert, 1);
                        if (PLAIN) {
                            hidden[0][b][unit] = act_plain(a, u);
                        } else if (pc.act == ACT_SWIGLU) {
                            hidden[0][b][unit] = act_swiglu(a, u, pc.clamp_at);
                        } else {
                            hidden[0][b][unit] = act_squared_relu(a, pc.clamp_at);
                            hidden[1][b][unit] = act_squared_relu(u, pc.clamp_at);
                        }
#endif
                    }
                }
            }
        }
    }
#if !ER_DOWN
    barrier();
    store_hidden(0u, weight_tile, first, count, warp, lane);
    if (!PLAIN && pc.act != ACT_SWIGLU) {
        barrier();
        store_hidden(1u, weight_tile + (pc.n_out >> 6), first, count, warp, lane);
    }
#endif
}
