// The attention of the image tower on cooperative matrices (the counterpart of CUDA's
// `ares_tower_attention_*` on tensor cores, `kernels/tower_attention.cuh`; the fast variant
// of `tower_attention_tile.glsl`, which has the same semantics, windows and push constants).
// Compiled once per head size (`-DTOWER_D=72`, `tower_attention_cm_d72`; 96 for Muse Glimmer,
// 128 for pixtral).
//
// The shape of FlashAttention 2 on 16 x 16 x 16 matrices of f16 with f32 sums: a workgroup of 4
// subgroups of 32 holds 64 queries of one head, 16 to a subgroup, as five matrices of A in
// registers (the head's 80 padded values are five slabs of 16, 96 six, 128 eight), and walks the keys in chunks of
// 32 staged in shared memory as f16 rows. For a chunk, a subgroup
// - forms S = Q K^T as two matrices of 16 x 16 (f32 sums of products of f16 operands, the same
//   products the tile kernel sums, only in the order of the tensor cores),
// - stores S in shared memory, where its 32 lanes take two to a row: the online softmax in f32 in
//   base 2 (the scores scaled by scale * log2 e), the probabilities rounded to f16 and summed as
//   rounded, as CUDA's kernel does (see "The rounding" below),
// - rescales the accumulators when a row's maximum rose (they are stored, scaled and loaded
//   again; a row's maximum rises rarely after the first chunks, so most chunks skip this), and
// - adds P V: the probabilities as matrices of A, the values as matrices of B, into as
//   many matrices of f32.
// At the end the accumulators are divided by the sums and written as f32 rows of the tower's
// width. Queries past the window's last patch are computed on zeros and not written; keys past
// it are staged as zeros and left out of the softmax.
//
// Queries, keys and values are f16 rows of PITCH values (the head's values, then zeros up to a
// multiple of 16), `heads[part][head][patch]` as `tower_rotate_heads.comp` writes them. The
// window is patches `w_first .. w_end`, its queries from `q_first` in this launch. Grid:
// (queries / 64 rounded up, heads). Needs cooperative matrices of 16 x 16 x 16 f16 with f32
// accumulators and subgroups of exactly 32; the host loads it only where the device has such
// matrices that the load trusts, and checks it against the tile kernel and times it against
// it first.
//
// The rounding: the probabilities are stored as f16 (the operand of P V), and the sum of a row
// is taken of the values read back from there, so that the sum and the product use the same
// numbers whatever rounding the driver's conversion does, and they are CUDA's (rounded to
// nearest) where it rounds so. It is not `float(float16_t(x))`, which the NVIDIA driver's
// compiler folds away (the first version of this kernel summed unrounded probabilities that
// way), and not the rounding on the bits (`f2h` of `attn_common.glsl`), which costs this
// kernel about a sixth of its time on an RTX 4070 where the read-back costs about 1 %.
#version 450
#include "tower_common.glsl"

#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : require
#extension GL_KHR_shader_subgroup_shuffle : require

#ifndef TOWER_D
#error "TOWER_D is the head size, set by the build"
#endif

const uint D = TOWER_D;
const uint PITCH = (D + 15) / 16 * 16;    // halves of a stored row
const uint SLABS = PITCH / 16;            // matrices across a head
const uint SUBGROUPS = 4;
const uint QUERIES = 16 * SUBGROUPS;      // queries of a workgroup
const uint KEYS = 32;                     // keys and values of a chunk
const uint KEY_BLOCKS = KEYS / 16;
// Rows of the shared tiles are a little longer than their values, so that the lanes of a matrix
// load do not meet in the same banks.
const uint ROW = PITCH + 8;               // halves of a row of keys, values or queries
const uint PROB_ROW = KEYS + 8;           // halves of a row of probabilities
const uint SCORE_ROW = KEYS + 4;          // floats of a row of scores
const float MASKED = -1.0e30;

layout(local_size_x = 128) in;

layout(push_constant, std430) uniform Push {
    uint64_t heads;
    uint64_t out_;
    uint n_patches;
    uint n_head;
    uint q_first;
    uint w_first;
    uint w_end;
    float scale_log2;
} pc;

layout(buffer_reference, std430, buffer_reference_align = 16) readonly buffer HalfOcta { uvec4 v[]; };

// Keys then values of a chunk, 32 rows of ROW halves each; at the start the queries of the
// workgroup take their place (64 rows of ROW halves, which is as large).
shared float16_t tiles[2 * KEYS * ROW];
shared float16_t probs[SUBGROUPS][16 * PROB_ROW];
shared float scores[SUBGROUPS][16 * SCORE_ROW];
shared float factors[SUBGROUPS][16];

// Eight f16 values at the address, as sixteen bytes.
uvec4 load_octa(uint64_t at) {
    return HalfOcta(at).v[0];
}

// Writes the eight halves of `w` at `tiles[at ..]`.
void put_octa(uint at, uvec4 w) {
    const f16vec2 a = unpackFloat2x16(w.x);
    const f16vec2 b = unpackFloat2x16(w.y);
    const f16vec2 c = unpackFloat2x16(w.z);
    const f16vec2 d = unpackFloat2x16(w.w);
    tiles[at + 0] = a.x;
    tiles[at + 1] = a.y;
    tiles[at + 2] = b.x;
    tiles[at + 3] = b.y;
    tiles[at + 4] = c.x;
    tiles[at + 5] = c.y;
    tiles[at + 6] = d.x;
    tiles[at + 7] = d.y;
}

void main() {
    const uint tid = gl_LocalInvocationID.x;
    const uint sg = tid >> 5;
    const uint lane = tid & 31u;
    const uint head = gl_WorkGroupID.y;
    const uint n = pc.n_patches;
    const uint q0 = pc.q_first + gl_WorkGroupID.x * QUERIES;
    const uint64_t part = uint64_t(pc.n_head) * n * PITCH;      // halves of query, key or value
    const uint64_t q_base = pc.heads + 2 * uint64_t(head) * n * PITCH;
    const uint64_t k_base = q_base + 2 * part;
    const uint64_t v_base = k_base + 2 * part;
    const uint octas = PITCH / 8;                                // 16-byte pieces of a row

    // The queries of the workgroup into shared memory, then into the matrices of A.
    for (uint i = tid; i < QUERIES * octas; i += 128) {
        const uint r = i / octas;
        const uint t = i - r * octas;
        const uint q = q0 + r;
        uvec4 w = uvec4(0u);
        if (q < pc.w_end) {
            w = load_octa(q_base + 2 * (uint64_t(q) * PITCH + 8 * t));
        }
        put_octa(r * ROW + 8 * t, w);
    }
    barrier();
    coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA> qa[SLABS];
    [[unroll]] for (uint s = 0; s < SLABS; s++) {
        coopMatLoad(qa[s], tiles, sg * 16 * ROW + 16 * s, ROW, gl_CooperativeMatrixLayoutRowMajor);
    }
    coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> acc[SLABS];
    [[unroll]] for (uint s = 0; s < SLABS; s++) {
        acc[s] = coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0.0);
    }

    // This lane's row of the subgroup's 16 queries, and its half of the row's 32 scores.
    const uint row = lane >> 1;
    const uint first = (lane & 1u) * 16;
    float m = MASKED;
    float l = 0.0;

    const uint n_chunks = (pc.w_end - pc.w_first + KEYS - 1) / KEYS;
    const uint w_count = pc.w_end - pc.w_first;
    for (uint c = 0; c < n_chunks; c++) {
        barrier();
        for (uint i = tid; i < 2 * KEYS * octas; i += 128) {
            const uint which = i / (KEYS * octas);          // 0: keys, 1: values
            const uint rest = i - which * KEYS * octas;
            const uint r = rest / octas;
            const uint t = rest - r * octas;
            const uint key = pc.w_first + c * KEYS + r;
            uvec4 w = uvec4(0u);
            if (key < pc.w_end) {
                w = load_octa((which == 0u ? k_base : v_base)
                              + 2 * (uint64_t(key) * PITCH + 8 * t));
            }
            put_octa((which * KEYS + r) * ROW + 8 * t, w);
        }
        barrier();

        // S = Q K^T: two blocks of 16 keys, summed over the slabs of the head.
        coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> s_acc[KEY_BLOCKS];
        [[unroll]] for (uint b = 0; b < KEY_BLOCKS; b++) {
            s_acc[b] = coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0.0);
        }
        [[unroll]] for (uint s = 0; s < SLABS; s++) {
            [[unroll]] for (uint b = 0; b < KEY_BLOCKS; b++) {
                coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB> kb;
                coopMatLoad(kb, tiles, 16 * b * ROW + 16 * s, ROW,
                            gl_CooperativeMatrixLayoutColumnMajor);
                s_acc[b] = coopMatMulAdd(qa[s], kb, s_acc[b]);
            }
        }
        [[unroll]] for (uint b = 0; b < KEY_BLOCKS; b++) {
            coopMatStore(s_acc[b], scores[sg], 16 * b, SCORE_ROW,
                         gl_CooperativeMatrixLayoutRowMajor);
        }
        subgroupMemoryBarrierShared();
        subgroupBarrier();

        // The online softmax of the row, two lanes to a row.
        float sv[16];
        float top = MASKED;
        [[unroll]] for (uint t = 0; t < 16; t++) {
            const bool valid = c * KEYS + first + t < w_count;
            sv[t] = valid ? scores[sg][row * SCORE_ROW + first + t] * pc.scale_log2 : MASKED;
            top = max(top, sv[t]);
        }
        top = max(top, subgroupShuffleXor(top, 1));
        const float next = max(m, top);
        const float alpha = exp2(m - next);
        float sum = 0.0;
        [[unroll]] for (uint t = 0; t < 16; t++) {
            const bool valid = c * KEYS + first + t < w_count;
            probs[sg][row * PROB_ROW + first + t] = float16_t(valid ? exp2(sv[t] - next) : 0.0);
        }
        [[unroll]] for (uint t = 0; t < 16; t++) {
            sum += float(probs[sg][row * PROB_ROW + first + t]);
        }
        sum += subgroupShuffleXor(sum, 1);
        l = l * alpha + sum;
        m = next;
        if ((lane & 1u) == 0u) {
            factors[sg][row] = alpha;
        }
        subgroupMemoryBarrierShared();
        subgroupBarrier();

        // The accumulators of the rows whose maximum rose are scaled: through shared memory.
        bool rose = false;
        [[unroll]] for (uint r = 0; r < 16; r++) {
            rose = rose || factors[sg][r] != 1.0;
        }
        if (rose) {
            [[unroll]] for (uint s2 = 0; s2 < SLABS; s2++) {
                coopMatStore(acc[s2], scores[sg], 0, 16, gl_CooperativeMatrixLayoutRowMajor);
                subgroupMemoryBarrierShared();
                subgroupBarrier();
                [[unroll]] for (uint e = 0; e < 8; e++) {
                    const uint idx = lane + 32 * e;
                    scores[sg][idx] *= factors[sg][idx >> 4];
                }
                subgroupMemoryBarrierShared();
                subgroupBarrier();
                coopMatLoad(acc[s2], scores[sg], 0, 16, gl_CooperativeMatrixLayoutRowMajor);
            }
        }

        // O += P V.
        [[unroll]] for (uint b = 0; b < KEY_BLOCKS; b++) {
            coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA> pa;
            coopMatLoad(pa, probs[sg], 16 * b, PROB_ROW, gl_CooperativeMatrixLayoutRowMajor);
            [[unroll]] for (uint s2 = 0; s2 < SLABS; s2++) {
                coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB> vb;
                coopMatLoad(vb, tiles, (KEYS + 16 * b) * ROW + 16 * s2, ROW,
                            gl_CooperativeMatrixLayoutRowMajor);
                acc[s2] = coopMatMulAdd(pa, vb, acc[s2]);
            }
        }
        subgroupMemoryBarrierShared();
        subgroupBarrier();
    }

    // O / l, written as f32 rows of the tower's width.
    if ((lane & 1u) == 0u) {
        factors[sg][row] = 1.0 / l;
    }
    subgroupMemoryBarrierShared();
    subgroupBarrier();
    [[unroll]] for (uint s2 = 0; s2 < SLABS; s2++) {
        coopMatStore(acc[s2], scores[sg], 0, 16, gl_CooperativeMatrixLayoutRowMajor);
        subgroupMemoryBarrierShared();
        subgroupBarrier();
        [[unroll]] for (uint e = 0; e < 8; e++) {
            const uint idx = lane + 32 * e;
            const uint r = idx >> 4;
            const uint dim = 16 * s2 + (idx & 15u);
            const uint q = q0 + sg * 16 + r;
            if (q < pc.w_end && dim < D) {
                const uint64_t at = pc.out_ + 4 * (uint64_t(q) * pc.n_head * D + uint64_t(head) * D + dim);
                FloatRef(at).v[0] = scores[sg][idx] * factors[sg][r];
            }
        }
        subgroupMemoryBarrierShared();
        subgroupBarrier();
    }
}
