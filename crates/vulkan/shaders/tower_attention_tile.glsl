// The attention of the image tower on every device (the counterpart of CUDA's
// `ares_tower_attention_*`, `kernels/tower_attention.cuh`): every patch of a window attends
// every patch of the window, head by head, with no mask and no cache. A window is a range of
// patches: the whole image (Qwen's towers), or one of the windows Muse Glimmer's sparse layers
// attend in, which its patch order makes ranges. Compiled once per head size (`-DTOWER_D=72`,
// `tower_attention_tile_d72`; 96 for Muse Glimmer, 128 for pixtral).
//
// The language models' attention reads stored pages and wants heads of a multiple of 32
// values; the towers' heads have 72, 96 or 128 and their keys are the image's patches, all present at once,
// up to 16384 of them. This kernel is the one that needs nothing of the device but f16 values
// in storage and 11 to 16 KiB of shared memory; the one on cooperative matrices
// (`tower_attention_cm.glsl`) is the fast one where the device has them.
//
// It has the semantics of the CUDA kernel, the shape of FlashAttention 2: a workgroup of 64
// invocations holds 64 queries of one head, one each, in registers, and walks the keys in chunks
// of 16 (14 for heads of 128) staged in shared memory as f32 (converted once per workgroup, not once per query):
// S = Q K^T with f32 sums of products of f16 operands (exact in f32, so only the order of the
// sum differs from the tensor cores'), the softmax online in f32 in base 2 (the scores scaled by
// scale * log2 e), the probabilities rounded to f16 and summed as rounded (see "The rounding"
// below), O += P V in f32, and O / l at the end. Queries past the window's last patch are
// computed on zeros and not written; keys past it are left out of the chunk.
//
// Queries, keys and values are f16 rows of PITCH values (the head's values, then zeros up to a
// multiple of 16), `heads[part][head][patch]` as `tower_rotate_heads.comp` writes them. `out_`
// has rows of `n_head * D` f32 values per patch. The window is patches `w_first .. w_end`. The
// host launches the window's queries in chunks: `q_first` is the first query of the launch.
// Grid: (queries / 64 rounded up, heads).
//
// The rounding: the probabilities go through shared memory as packed f16 pairs and are read back
// from there, so that the sum and the product use the same rounded numbers. It is not
// `float(float16_t(x))` and not `unpackHalf2x16(packHalf2x16(x))` in registers, which the NVIDIA
// driver's compiler folds away (the first version of this kernel summed and multiplied unrounded
// probabilities that way), and not the rounding on the bits (`f2h` of `attn_common.glsl`), which
// costs this kernel about 6 % of its time on an RTX 4070 where the read-back costs about 1 %.
#version 450
#include "tower_common.glsl"

#ifndef TOWER_D
#error "TOWER_D is the head size, set by the build"
#endif

const uint D = TOWER_D;
const uint D4 = D / 4;                   // vec4s of a head's row
const uint PITCH = (D + 15) / 16 * 16;   // halves of a stored row
const uint QUERIES = 64;                 // one invocation each
// Keys and values of a chunk: 16, or the even number whose rows (f32) and probabilities fit the
// 16 KiB of shared memory every device has (14 for heads of 128).
const uint KEYS = min(16u, 16384u / (8 * D + 2 * QUERIES) / 2 * 2);
const float MASKED = -1.0e30;

layout(local_size_x = 64) in;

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

layout(buffer_reference, std430, buffer_reference_align = 8) readonly buffer HalfQuad { uvec2 v[]; };

shared vec4 key_rows[KEYS * D4];
shared vec4 value_rows[KEYS * D4];
shared uint round_pairs[KEYS / 2 * QUERIES];

// Four f16 values at the address, as f32.
vec4 load_quad(uint64_t at) {
    const uvec2 w = HalfQuad(at).v[0];
    return vec4(unpackHalf2x16(w.x), unpackHalf2x16(w.y));
}

void main() {
    const uint tid = gl_LocalInvocationID.x;
    const uint head = gl_WorkGroupID.y;
    const uint q = pc.q_first + gl_WorkGroupID.x * QUERIES + tid;
    const uint n = pc.n_patches;
    const uint64_t part = uint64_t(pc.n_head) * n * PITCH;      // halves of query, key or value
    const uint64_t q_base = pc.heads + 2 * uint64_t(head) * n * PITCH;
    const uint64_t k_base = q_base + 2 * part;
    const uint64_t v_base = k_base + 2 * part;

    // The query and the sums of the output as f32 are two registers a value, which for heads of
    // 128 are more than the 256 of an NVIDIA or AMD thread: there the query stays in f16 pairs.
#if TOWER_D > 96
    uvec2 q2[D4];
#else
    vec4 q4[D4];
#endif
    vec4 o4[D4];
    [[unroll]] for (uint t = 0; t < D4; t++) {
        const uint64_t at = q_base + 2 * (uint64_t(q) * PITCH + 4 * t);
#if TOWER_D > 96
        q2[t] = q < pc.w_end ? HalfQuad(at).v[0] : uvec2(0u);
#else
        q4[t] = q < pc.w_end ? load_quad(at) : vec4(0.0);
#endif
        o4[t] = vec4(0.0);
    }
    float m = MASKED;
    float l = 0.0;

    const uint n_chunks = (pc.w_end - pc.w_first + KEYS - 1) / KEYS;
    for (uint c = 0; c < n_chunks; c++) {
        barrier();
        for (uint i = tid; i < KEYS * D4; i += QUERIES) {
            const uint r = i / D4;
            const uint t = i - r * D4;
            const uint key = pc.w_first + c * KEYS + r;
            if (key < pc.w_end) {
                key_rows[i] = load_quad(k_base + 2 * (uint64_t(key) * PITCH + 4 * t));
                value_rows[i] = load_quad(v_base + 2 * (uint64_t(key) * PITCH + 4 * t));
            } else {
                key_rows[i] = vec4(0.0);
                value_rows[i] = vec4(0.0);
            }
        }
        barrier();
        const uint valid = min(KEYS, pc.w_end - pc.w_first - c * KEYS);

        float s[KEYS];
        float top = MASKED;
#if TOWER_D > 96
        [[unroll]] for (uint j = 0; j < KEYS; j++) {
            s[j] = 0.0;
        }
        [[unroll]] for (uint t = 0; t < D4; t++) {
            const vec4 part_q = vec4(unpackHalf2x16(q2[t].x), unpackHalf2x16(q2[t].y));
            [[unroll]] for (uint j = 0; j < KEYS; j++) {
                s[j] += dot(part_q, key_rows[j * D4 + t]);
            }
        }
#else
        [[unroll]] for (uint j = 0; j < KEYS; j++) {
            float acc = 0.0;
            [[unroll]] for (uint t = 0; t < D4; t++) {
                acc += dot(q4[t], key_rows[j * D4 + t]);
            }
            s[j] = acc;
        }
#endif
        [[unroll]] for (uint j = 0; j < KEYS; j++) {
            s[j] = j < valid ? s[j] * pc.scale_log2 : MASKED;
            top = max(top, s[j]);
        }
        const float next = max(m, top);
        const float alpha = exp2(m - next);
        float sum = 0.0;
        // The pairs of a key pair are a row of the 64 queries' words, one bank each.
        [[unroll]] for (uint j = 0; j < KEYS; j += 2) {
            const float p0 = j < valid ? exp2(s[j] - next) : 0.0;
            const float p1 = j + 1 < valid ? exp2(s[j + 1] - next) : 0.0;
            round_pairs[(j / 2) * QUERIES + tid] = packHalf2x16(vec2(p0, p1));
        }
        [[unroll]] for (uint j = 0; j < KEYS; j += 2) {
            const vec2 p = unpackHalf2x16(round_pairs[(j / 2) * QUERIES + tid]);
            s[j] = p.x;
            s[j + 1] = p.y;
            sum += p.x;
            sum += p.y;
        }
        l = l * alpha + sum;
        m = next;
        [[unroll]] for (uint t = 0; t < D4; t++) {
            o4[t] *= alpha;
        }
        [[unroll]] for (uint j = 0; j < KEYS; j++) {
            [[unroll]] for (uint t = 0; t < D4; t++) {
                o4[t] += s[j] * value_rows[j * D4 + t];
            }
        }
    }

    if (q < pc.w_end) {
        const uint64_t at = pc.out_ + 4 * (uint64_t(q) * pc.n_head * D + uint64_t(head) * D);
        [[unroll]] for (uint t = 0; t < D4; t++) {
            LVec4(at + 16 * t).v[0] = o4[t] / l;
        }
    }
}
