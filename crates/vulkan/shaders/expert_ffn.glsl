// The routed experts of a layer for the rows of a decode step, the counterpart of CUDA's
// `kernels/expert_ffn.cuh` (read its comment for the design) with the same record, slots,
// host share and arithmetic:
//
//   f(e)   = down_e @ (silu(gate_e @ m) * (up_e @ m))      or, without a gate,
//   f(e)   = down_e @ squared_relu(up_e @ m)               (expert_act.glsl)
//   out[b] += sum over the experts e of row b of wt[b][e] * f(e)
//
// in two launches that read each picked expert's weights once, however many rows picked it,
// with the integer dot products of the decode kernels (`mmvq.glsl`) and the decoders of the
// weight types (`load_w`, `load_a`, `dot_acc` of a `mmvq_<type>.glsl`, or of
// `expert_float.glsl` for F32, F16 and BF16).
//
// A file that includes this one defines the type first, and one of
//   EXPERT_GATE_UP   ares_expert_gate_up: a workgroup of 8 warps per picked expert and 32 rows of
//                    its pair of matrices; warp w computes the sums of values 4 w .. 4 w + 3 of
//                    the tile for every row that picked the expert, then makes the hidden values
//                    of row w and quantizes them for the down product (int8 with a scale per 32,
//                    `quantize_act.comp`'s arithmetic). An expert without a gate is the two
//                    halves of up's rows in the places of gate and up: two tiles of 32 values
//   EXPERT_DOWN      ares_expert_down: 4 warps of ARES_MMVQ_ROWS output rows; each warp walks
//                    the picked experts in ascending order and adds their weighted products to
//                    the rows' outputs, so a row's experts are added in the same order whatever
//                    else the step computes
// and build.rs passes ARES_MMVQ_WARPS (8 and 4), ARES_MMVQ_ROWS and ARES_NB (the most rows of a
// step the kernel takes: 1, 2, 4 or 8; the loops over the rows are unrolled to it).
//
// An expert that was picked and has no slot is waited for in the gate and up kernel by its
// workgroups only, polling the table entry (and the host share's claim of its group) with
// atomic loads, at most `polls` times; it ends with the slot, or with the host's claim (the
// host computes the expert and the down kernel adds its sums, waiting for them as for a slot),
// or with NaN in the rows that wanted it. What that wait can see on Vulkan is in
// `docs/dev/architecture/vulkan.md`, "The mixture models' kernels".

#extension GL_KHR_memory_scope_semantics : require

#define EXPERT_ON_HOST (-2)
#define EXPERT_HOST_SUM_OFFSET 528

#include "warp.glsl"

layout(local_size_x = ARES_MMVQ_WARPS * 32) in;

layout(buffer_reference, std430, buffer_reference_align = 4) buffer PollRef { uint v[]; };
layout(buffer_reference, std430, buffer_reference_align = 1) writeonly buffer ByteOut { uint8_t v[]; };
layout(buffer_reference, std430, buffer_reference_align = 8) writeonly buffer PairOut { vec2 v[]; };

const uint NB = ARES_NB;
// More of them where a warp is narrower than 32 (warp.glsl): each then has fewer hidden values of
// the tile, or output rows of its own.
const uint WARPS = ARES_MMVQ_WARPS * 32 / WARP;

#ifdef EXPERT_GATE_UP
const uint NR = 2;
layout(push_constant, std430) uniform Push {
    uint64_t pool;
    uint64_t stride;
    uint64_t slot_of;
    uint64_t record;
    uint64_t aq;
    uint64_t hq;
    uint64_t hds;
    uint64_t host;
    uint64_t tables;
    uint up_offset;
    uint n_in;
    uint n_ff;
    uint n_rows;
    uint k;
    uint polls;
    uint64_t factors;  // of the experts' matrices, four an expert; 0 where the file has none
    // The activation and its clamp or bound (expert_act.glsl).
    uint act;
    float clamp_at;
} pc;
#else
const uint NR = ARES_MMVQ_ROWS;
layout(push_constant, std430) uniform Push {
    uint64_t pool;
    uint64_t stride;
    uint64_t slot_of;
    uint64_t record;
    uint64_t hq;
    uint64_t hds;
    uint64_t out_rows;
    uint64_t host;
    uint64_t tables;
    uint down_offset;
    uint n_ff;
    uint n_out;
    uint n_rows;
    uint k;
    uint polls;
    uint64_t factors;  // of the experts' matrices, four an expert; 0 where the file has none
} pc;
#endif

uint poll(uint64_t address) {
    // The scope of the queue family: the device scope would need vulkanMemoryModelDeviceScope,
    // which the engine does not ask for, and the family holds the one queue the work runs on.
    return atomicLoad(PollRef(address).v[0], gl_ScopeQueueFamily, gl_StorageSemanticsBuffer,
                      gl_SemanticsAcquire);
}

#ifdef ARES_UNIT
// What the outputs of matrix `which` (gate, up, down) of an expert are multiplied by.
float expert_factor(uint expert, uint which) {
    return pc.factors == 0 ? ARES_UNIT : ldf1(pc.factors + 16 * uint64_t(expert) + 4 * which) * ARES_UNIT;
}
#endif

uint record_word(uint at) {
    return ld4(pc.record + 4 * uint64_t(at));
}

// Where group `g` of the record starts, in words.
uint group_at(uint g) {
    return (16 + 8 * pc.n_rows * pc.k + 48 * g) / 4;
}

// The index, among the pairs of a group, of row `b` (which must be in `rows`).
uint pair_of_row(uint rows, uint b) {
    return bitCount(rows & ((1u << b) - 1u));
}

// The dot products of the NR weight rows at `wrow` with the activation rows in `mask`, added to
// `acc`: the inner loop of mmvq.glsl, with the activation row of batch entry b at index
// `arow[b]` of the values at `q0` and the pairs at `ds0`.
void dots(uint64_t wrow[NR], uint64_t q0, uint64_t ds0, uint arow[ARES_MAX_BATCH], uint mask,
          uint n_in, uint lane, inout float acc[NR][ARES_MAX_BATCH]) {
    const uint blocks_per_row = n_in / BLOCK_VALUES;
    const uint groups_per_row = n_in >> 5;
#if ARES_NARROW
    // As mmvq.glsl: a lane takes every WARP-th piece of the row.
    for (uint piece = lane; piece < blocks_per_row * LANES; piece += WARP) {
        const uint kb = piece / LANES;
        const uint slot = piece % LANES;
#else
    const uint slot = lane % LANES;
    const uint kb_step = 32 / LANES;
    for (uint kb = lane / LANES; kb < blocks_per_row; kb += kb_step) {
#endif
        W wr[NR];
        [[unroll]] for (uint r = 0; r < NR; r++) {
            wr[r] = load_w(wrow[r] + uint64_t(kb) * BLOCK_BYTES, slot);
        }
        [[unroll]] for (uint b = 0; b < NB; b++) {
            if (((mask >> b) & 1u) != 0u) {
                const A a = load_a(
                    q0 + uint64_t(arow[b]) * n_in + uint64_t(kb) * BLOCK_VALUES,
                    ds0 + 8 * (uint64_t(arow[b]) * groups_per_row + uint64_t(kb) * (BLOCK_VALUES / 32)),
                    slot);
                [[unroll]] for (uint r = 0; r < NR; r++) {
                    dot_acc(acc[r][b], wr[r], a);
                }
            }
        }
    }
}

#ifdef EXPERT_GATE_UP

#include "expert_act.glsl"

// The products of the two weight rows of each value, by row of the step.
shared float sums[2][ARES_MAX_BATCH][32];
shared int slot_found;

// The largest and the sum of a value of 32 consecutive invocations: of a warp of 32, or of several
// narrower ones, whose own results cross through shared memory.
#if ARES_NARROW
shared float warp_largest[ARES_MMVQ_WARPS * 4];
shared float warp_sum[ARES_MMVQ_WARPS * 4];

float max32(float v, uint warp) {
    float m = warp_max(v);
    if (subgroupElect()) {
        warp_largest[warp] = m;
    }
    barrier();
    const uint first = warp & ~(32u / WARP - 1u);
    for (uint i = 0u; i < 32u / WARP; ++i) {
        m = max(m, warp_largest[first + i]);
    }
    return m;
}

float add32(float v, uint warp) {
    const float mine = warp_add(v);
    if (subgroupElect()) {
        warp_sum[warp] = mine;
    }
    barrier();
    const uint first = warp & ~(32u / WARP - 1u);
    float s = 0.0;
    for (uint i = 0u; i < 32u / WARP; ++i) {
        s += warp_sum[first + i];
    }
    return s;
}
#else
#define max32(v, warp) warp_max(v)
#define add32(v, warp) warp_add(v)
#endif

// Makes the 32 hidden values of `row` in the tile `out_tile` of a pair and quantizes them, as
// quantize_act.comp quantizes a group: 32 invocations, each a value. `second`: of the second half
// of an up without a gate. All invocations of the workgroup call it together.
void store_hidden(uint row, bool live, bool found, uint second, uint warp, uint at_value, uint pair,
                  uint out_tile) {
    // An expert that never arrived poisons the rows that wanted it.
    float v = 0.0;
    if (live) {
        v = uintBitsToFloat(0x7fc00000u);
        if (found) {
            v = pc.act == ACT_SWIGLU
                    ? act_swiglu(sums[0][row][at_value], sums[1][row][at_value], pc.clamp_at)
                    : act_squared_relu(sums[second][row][at_value], pc.clamp_at);
        }
    }
    const float amax = max32(abs(v), warp);
    const float d = div_rn(amax, 127.0);
    const float code = (amax != 0.0 && !isnan(amax)) ? round_away(div_rn(v, d)) : 0.0;
    // The codes are integers of at most 127 in magnitude: this sum is exact in any order.
    const float sum_codes = add32(code, warp);
    if (live) {
        ByteOut(pc.hq + uint64_t(pair) * pc.n_ff + out_tile * 32 + at_value).v[0] = uint8_t(int(code));
        if (at_value == 0) {
            precise float s = d * sum_codes;
            PairOut(pc.hds + 8 * (uint64_t(pair) * (pc.n_ff >> 5) + out_tile)).v[0] = vec2(d, s);
        }
    }
}

void main() {
    const uint t = gl_LocalInvocationID.x;
    const uint g = gl_WorkGroupID.y;
    // Workgroups of groups past the record's count return at once, so a launch may be sized for
    // the most groups a step can have.
    if (g >= record_word(1)) {
        return;
    }
    const uint at = group_at(g);
    const uint expert = record_word(at);
    const uint mask = record_word(at + 2);
    const uint first_pair = record_word(at + 3);

    if (t == 0) {
        // The expert's slot, waited for while the expert is on its way, until it has one or the
        // host says that it computes the expert.
        int slot = int(poll(pc.slot_of + 4 * uint64_t(expert)));
        if (slot < 0) {
            const uint mine = record_word(0) + 1u;
            uint polls = 0;
            while (slot < 0 && polls < pc.polls) {
                polls++;
                if (pc.host != 0 && poll(pc.host + 4 * uint64_t(g)) == mine) {
                    slot = EXPERT_ON_HOST;
                    break;
                }
                slot = int(poll(pc.slot_of + 4 * uint64_t(expert)));
            }
        }
        slot_found = slot;
    }
    mmvq_init(t, pc.tables);
    barrier();
    const int slot = slot_found;
    if (slot == EXPERT_ON_HOST) {
        // The host computes this expert: nothing of it is needed here.
        return;
    }

    const uint lane = warp_lane();
    const uint warp = warp_index();
    mmvq_lane = lane;
    const uint tile = gl_WorkGroupID.x;

    if (slot >= 0) {
        const uint64_t gate = pc.pool + uint64_t(slot) * pc.stride;
        const uint64_t up = gate + pc.up_offset;
        const uint64_t row_bytes = uint64_t(pc.n_in / BLOCK_VALUES) * BLOCK_BYTES;
        const uint64_t ds0 = pc.aq + act_ds_offset(uint64_t(pc.n_rows) * pc.n_in);
        uint arow[ARES_MAX_BATCH];
        [[unroll]] for (uint b = 0; b < ARES_MAX_BATCH; b++) {
            arow[b] = b;
        }
        for (uint v = 0; v < 32 / WARPS; v++) {
            const uint in_tile = warp * (32 / WARPS) + v;
            const uint j = min(tile * 32 + in_tile, pc.n_ff - 1);
            uint64_t wrow[NR];
            wrow[0] = gate + uint64_t(j) * row_bytes;
            wrow[1] = up + uint64_t(j) * row_bytes;
            float acc[NR][ARES_MAX_BATCH];
            [[unroll]] for (uint b = 0; b < ARES_MAX_BATCH; b++) {
                acc[0][b] = 0.0;
                acc[1][b] = 0.0;
            }
            dots(wrow, pc.aq, ds0, arow, mask, pc.n_in, lane, acc);
            [[unroll]] for (uint b = 0; b < NB; b++) {
                if (((mask >> b) & 1u) != 0u) {
                    float gv = warp_add(acc[0][b]);
                    float uv = warp_add(acc[1][b]);
#ifdef ARES_UNIT
                    gv *= expert_factor(expert, 0);
                    uv *= expert_factor(expert, 1);
#endif
                    if (lane == 0) {
                        sums[0][b][in_tile] = gv;
                        sums[1][b][in_tile] = uv;
                    }
                }
            }
        }
    }
    barrier();

    // 32 invocations, a warp of 32 or several narrower ones, make the tile's 32 values of a row.
#if ARES_NARROW
    const uint row = warp * WARP / 32;
    const uint at_value = (warp * WARP + lane) & 31u;
#else
    const uint row = warp;
    const uint at_value = lane;
#endif
    const bool live = row < NB && ((mask >> row) & 1u) != 0u;
    const uint pair = live ? first_pair + pair_of_row(mask, row) : 0u;
    store_hidden(live ? row : 0u, live, slot >= 0, 0u, warp, at_value, pair, tile);
    if (pc.act != ACT_SWIGLU) {
        store_hidden(live ? row : 0u, live, slot >= 0, 1u, warp, at_value, pair,
                     tile + (pc.n_ff >> 6));
    }
}

#else

void main() {
    const uint64_t group = ares_group();
    mmvq_init(gl_LocalInvocationID.x, pc.tables);
    const uint lane = warp_lane();
    const uint warp = warp_index();
    mmvq_lane = lane;
    const uint row0 = (uint(group) * WARPS + warp) * NR;
    const uint64_t row_bytes = uint64_t(pc.n_ff / BLOCK_VALUES) * BLOCK_BYTES;
    const uint n_groups = record_word(1);
    const uint mine = record_word(0) + 1u;
    const float nan = uintBitsToFloat(0x7fc00000u);

    float acc[NR][ARES_MAX_BATCH];
    [[unroll]] for (uint r = 0; r < NR; r++) {
        [[unroll]] for (uint b = 0; b < ARES_MAX_BATCH; b++) {
            acc[r][b] = 0.0;
        }
    }
    // Whether the host computes any of the groups: only a group without a slot can say so, so a
    // record whose experts are all there reads nothing of the host share.
    bool on_host = false;
    for (uint g = 0; g < n_groups; g++) {
        const uint at = group_at(g);
        const uint expert = record_word(at);
        const uint mask = record_word(at + 2);
        const uint first_pair = record_word(at + 3);
        const int slot = int(poll(pc.slot_of + 4 * uint64_t(expert)));
        if (slot < 0 && pc.host != 0 && poll(pc.host + 4 * uint64_t(g)) == mine) {
            on_host = true;
            continue;
        }
        float part[NR][ARES_MAX_BATCH];
        [[unroll]] for (uint r = 0; r < NR; r++) {
            [[unroll]] for (uint b = 0; b < ARES_MAX_BATCH; b++) {
                // No slot even now: the gate and up kernel gave up waiting.
                part[r][b] = slot >= 0 ? 0.0 : nan;
            }
        }
        if (slot >= 0) {
            const uint64_t down = pc.pool + uint64_t(slot) * pc.stride + pc.down_offset;
            uint64_t wrow[NR];
            [[unroll]] for (uint r = 0; r < NR; r++) {
                wrow[r] = down + uint64_t(min(row0 + r, pc.n_out - 1)) * row_bytes;
            }
            uint arow[ARES_MAX_BATCH];
            [[unroll]] for (uint b = 0; b < ARES_MAX_BATCH; b++) {
                arow[b] = first_pair + pair_of_row(mask, b);
            }
            dots(wrow, pc.hq, pc.hds, arow, mask, pc.n_ff, lane, part);
        }
        [[unroll]] for (uint b = 0; b < NB; b++) {
            if (((mask >> b) & 1u) != 0u) {
                float weight = uintBitsToFloat(record_word(at + 4 + b));
#ifdef ARES_UNIT
                weight *= expert_factor(expert, 2);
#endif
                [[unroll]] for (uint r = 0; r < NR; r++) {
                    precise float sum = acc[r][b] + weight * part[r][b];
                    acc[r][b] = sum;
                }
            }
        }
    }

    // The host's sums, waited for like a slot, by the lane of the warp that writes the outputs.
    // Sums that never arrive poison the rows.
    bool host_lost = false;
    if (on_host && lane == 0) {
        uint polls = 0;
        while (poll(pc.host + 4 * 128) != mine && polls < pc.polls) {
            polls++;
        }
        host_lost = poll(pc.host + 4 * 128) != mine;
    }
    [[unroll]] for (uint r = 0; r < NR; r++) {
        [[unroll]] for (uint b = 0; b < NB; b++) {
            if (b < pc.n_rows) {
                precise float total = warp_add(acc[r][b]);
                if (lane == 0 && row0 + r < pc.n_out) {
                    const uint64_t at = 4 * (uint64_t(b) * pc.n_out + row0 + r);
                    if (on_host) {
                        total += host_lost ? nan
                                           : ldf1(pc.host + EXPERT_HOST_SUM_OFFSET + at);
                    }
                    FloatRef(pc.out_rows + at).v[0] += total;
                }
            }
        }
    }
}

#endif
