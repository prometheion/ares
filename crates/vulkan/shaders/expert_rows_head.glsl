// The many-row expert kernels: the declarations and the tile geometry. build.rs makes a source
// per weight type of this file, the type's decoder (`mmd_<type>.glsl`) and
// `expert_rows_core.glsl`, compiled per role, family and tile. The counterpart of CUDA's
// `kernels/expertrows_gate_up.cuh` and `expertrows_down.cuh`.
//
//   gate_up (ER_DOWN 0)   hidden[pair] = silu(gate_e x) * (up_e x), or without a gate
//                         squared_relu(up_e x) (expert_act.glsl)
//   down    (ER_DOWN 1)   sum[row] += weight * (down_e hidden[pair]), in fixed point
//                         (expert_rows_sum.glsl)
//
// for the pairs of the items of a plan (expert_rows_plan.glsl): an expert's weights are read once
// for up to `ER_NT` of the pairs that picked it. A workgroup takes one item and 64 rows of
// weights: 32 rows of gate and the same 32 of up (32 hidden values), 32 rows of each half of an up
// without a gate (64 hidden values), or 64 rows of down.
//
//   ER_COOP 1   the products on cooperative matrices of 16 x 16 x 16, f16 inputs and f32 sums, as
//               `mm_f16_core.glsl`; subgroups of exactly 32
//   ER_COOP 0   on tiles in shared memory, as `mm_tile_core.glsl` with f32 sums (the products of
//               llama.cpp's `mul_mm.comp`, see there); any subgroup width
//
// - The activations of gate_up are f16 rows divided by a power of two a row
//   (convert_act_f16.comp): `input` the rows, `scales` the factors.
// - The hidden values of a pair are `n_ff` f16 at its sorted position, in the order of the matrix
//   rows, each block of 16 divided by a power of two so that nothing overflows an f16. The
//   exponents are signed bytes behind the values, `n_ff / 16` a pair. down brings
//   the blocks of a pair to its largest exponent as it loads them.
// - An expert without an address is not read: its pairs are counted in the plan's header and the
//   expert is flagged (gate_up), and add nothing.
//
// Grid: `max_items` items by the tiles of weight rows, the items fastest, so that the items of
// one expert that run side by side read the same weights.

#include "mmvq_common.glsl"
#include "expert_rows_plan.glsl"

#extension GL_EXT_shader_explicit_arithmetic_types_int32 : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_KHR_memory_scope_semantics : require
#if ER_COOP
#extension GL_KHR_cooperative_matrix : require
#endif
#if ER_DOWN
#include "expert_rows_sum.glsl"
#else
#include "expert_act.glsl"
#endif

layout(local_size_x = 128) in;

layout(push_constant, std430) uniform Push {
    uint64_t addresses;  // per expert a u64: where its slot begins, 0 for none
    uint64_t plan;
    uint64_t input_;     // gate_up: the activations; down: the hidden values
    uint64_t scales;     // gate_up: the factor of each activation row; down: the exponents
    uint64_t output_;    // gate_up: the hidden values; down: the rows' sums
    uint64_t beside;     // gate_up: the exponents of the hidden values; down: the factors of the rows
    uint64_t tables;
    uint matrix;         // gate_up: where up begins in a slot; down: where down begins
    uint n_in;           // the length of a weight row
    uint n_out;          // the weight rows
    uint n_experts;
    uint n_pairs;
    uint tile;           // the pairs of an item of the plan, at most NT
    uint64_t factors;    // of the experts' matrices (gate, up, down, unread); 0 for none
#if !ER_DOWN
    uint act;            // the activation and its clamp or bound (expert_act.glsl)
    float clamp_at;
#endif
} pc;

const uint MT = 64;     // weight rows per workgroup
const uint NT = ER_NT;  // pairs per workgroup
// Rows of the shared tiles are 72 halves = 9 vectors of 16 bytes: 8 for the 64 values and one
// more, so that the rows read at the same time fall in different banks.
const uint ROW16 = 9;
const uint ROW = ROW16 * 4;

// Two stages of decoded weights as f16 pairs, row r of stage s at s * MT * ROW + r * ROW. After
// the products it holds their sums (f32 bits), the weight rows of a pair side by side: weight row
// r of pair n at n * 64 + r.
shared uint sa[2 * MT * ROW];
#if ER_COOP
shared uvec4 sb[2 * NT * ROW16];
#else
shared uint sb[2 * NT * ROW];
#endif
shared uint pair_row[NT];
#if ER_DOWN
shared int row_exponent[NT];
#endif

uint tid;  // in the workgroup
