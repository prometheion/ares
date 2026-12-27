// The skeleton of the quantized weight kernels: a quantized matrix times 1 to 8
// activation rows, with integer dot products over activations that
// quantize_act.comp has quantized to int8. The GLSL counterpart of `mmvq.cuh`, with
// the same structure and the same arithmetic; read its comment for why it looks
// like this. What differs: the loop over the activation rows is unrolled to exactly the
// number of rows (a pipeline per number, ARES_NB) because the activation loads are what
// bound the multi-row case on the 3060 (replacing them by constants made 8 rows as fast as
// 1), and the rows per warp are 4 or 8 where CUDA's are 2 (an activation load then serves
// more rows).
//
// A kernel file defines a type (a `mmvq_<type>.glsl`) and includes this file:
//   BLOCK_VALUES, BLOCK_BYTES    the geometry of a block (GGUF layout)
//   LANES                        lanes per block; divides 32
//   struct W, A                  what a lane holds for one block
//   void mmvq_init(uint t, uint64_t tables)
//                                copies the type's codebook to shared memory from the
//                                table buffer (or does nothing); every invocation calls
//                                it, with its index in the workgroup, before anything
//                                else
//   W load_w(uint64_t blk, uint slot)
//   A load_a(uint64_t q, uint64_t ds, uint slot)
//   void dot_acc(inout float acc, W w, A a)
//
// y[b][r] = sum over c of W[r][c] * x[b][c], for b < n_batch, r < n_out.
//   w   n_out rows of n_in / BLOCK_VALUES blocks, aligned for the widest load of
//       the type (16 bytes for Q4_K and Q5_K, 8 for IQ4_XS, 2 for the rest)
//   aq  the quantized activations (quantize_act.comp), 16-byte aligned
//   y   n_batch rows of n_out f32 values
//   tables  the codebooks of the i-quants (iq_tables.bin)
//
// A workgroup is 4 warps of 32 lanes and computes 4 ARES_MMVQ_ROWS output rows (build.rs
// chooses the number per kernel, 2 to 8 in the shapes measured), that many to a warp. On a
// device whose subgroup is 64 wide a subgroup is two warps. The warp is a logical
// unit here (the 32 lanes of a cluster of the subgroup); the sum over its lanes is
// a clustered reduction.
//
// Built with ARES_NARROW 1 (warp.glsl) the warps are 16 or 8 lanes wide, each with rows of its
// own, so a workgroup computes 2 or 4 times as many rows. A block may then have more lanes than a
// warp: a lane takes every WARP-th piece of the row, whichever block it lies in. What a lane loads
// it uses before it loads more, as far as the loops allow, since these devices have few registers.

#include "warp.glsl"

#ifndef ARES_NARROW_BY_ROW
#define ARES_NARROW_BY_ROW 1
#endif

layout(local_size_x = ARES_MMVQ_WARPS * 32) in;

layout(push_constant, std430) uniform Push {
    uint64_t w;
    uint64_t aq;
    uint64_t y;
    uint64_t tables;
    uint n_in;
    uint n_out;
    uint n_batch;
} pc;

// The number of activation rows when the kernel is built for one (ARES_NB, 1 to 8), so
// that the loop over them is unrolled to exactly that many and every load of the loop can
// be issued before the first is used; else 0, and a branch on the push constant cuts the
// loop of 8.
const uint SPEC_BATCH = ARES_NB;
const uint NB = SPEC_BATCH == 0 ? ARES_MAX_BATCH : SPEC_BATCH;

// Blocks of a row a lane loads before it uses any (ARES_UNROLL).
const uint UNROLL = ARES_UNROLL;

const uint WARPS = ARES_MMVQ_WARPS * 32 / WARP;
const uint ROWS = ARES_MMVQ_ROWS;

void main() {
    const uint64_t group = ares_group();
    // A whole workgroup returns here, before any barrier.
    if (group * (WARPS * ROWS) >= pc.n_out) {
        return;
    }
    mmvq_init(gl_LocalInvocationID.x, pc.tables);

    const uint lane = warp_lane();
    const uint warp = warp_index();
    mmvq_lane = lane;
    const uint row0 = uint(group) * (WARPS * ROWS) + warp * ROWS;

    const uint blocks_per_row = pc.n_in / BLOCK_VALUES;
    const uint64_t row_bytes = uint64_t(blocks_per_row) * BLOCK_BYTES;
    const uint groups_per_row = pc.n_in >> 5;
#if !ARES_NARROW
    const uint slot = lane % LANES;
    const uint kb_step = 32 / LANES;
#endif
    const uint64_t ad = pc.aq + act_ds_offset(uint64_t(pc.n_batch) * pc.n_in);

    // The rows past the end of the matrix repeat the last one; their results are
    // not written.
    uint64_t wrow[ROWS];
    [[unroll]] for (uint r = 0; r < ROWS; r++) {
        wrow[r] = pc.w + uint64_t(min(row0 + r, pc.n_out - 1)) * row_bytes;
    }

    float acc[ROWS][ARES_MAX_BATCH];
    [[unroll]] for (uint r = 0; r < ROWS; r++) {
        [[unroll]] for (uint b = 0; b < ARES_MAX_BATCH; b++) {
            acc[r][b] = 0.0;
        }
    }

#if ARES_NARROW
    const uint pieces = blocks_per_row * LANES;
    for (uint piece = lane; piece < pieces; piece += WARP) {
        const uint kb = piece / LANES;
        const uint slot = piece % LANES;
        if (ARES_NARROW_BY_ROW != 0 && SPEC_BATCH <= ROWS) {
            // The activations of the few rows stay, the weights go row by row.
            A a[NB];
            [[unroll]] for (uint b = 0; b < NB; b++) {
                a[b] = load_a(
                    pc.aq + uint64_t(b) * pc.n_in + uint64_t(kb) * BLOCK_VALUES,
                    ad + 8 * (uint64_t(b) * groups_per_row + uint64_t(kb) * (BLOCK_VALUES / 32)),
                    slot);
            }
            [[unroll]] for (uint r = 0; r < ROWS; r++) {
                const W w = load_w(wrow[r] + uint64_t(kb) * BLOCK_BYTES, slot);
                [[unroll]] for (uint b = 0; b < NB; b++) {
                    dot_acc(acc[r][b], w, a[b]);
                }
            }
        } else {
            W wr[ROWS];
            [[unroll]] for (uint r = 0; r < ROWS; r++) {
                wr[r] = load_w(wrow[r] + uint64_t(kb) * BLOCK_BYTES, slot);
            }
            [[unroll]] for (uint b = 0; b < NB; b++) {
                const A a = load_a(
                    pc.aq + uint64_t(b) * pc.n_in + uint64_t(kb) * BLOCK_VALUES,
                    ad + 8 * (uint64_t(b) * groups_per_row + uint64_t(kb) * (BLOCK_VALUES / 32)),
                    slot);
                [[unroll]] for (uint r = 0; r < ROWS; r++) {
                    dot_acc(acc[r][b], wr[r], a);
                }
            }
        }
    }
#else
    uint kb = lane / LANES;
    if (UNROLL > 1) {
        // The loads of UNROLL blocks of a row are issued before any is used, which keeps
        // more bytes in flight per warp for the types that need few bytes per step.
        for (; kb + (UNROLL - 1) * kb_step < blocks_per_row; kb += UNROLL * kb_step) {
            W wr[UNROLL][ROWS];
            [[unroll]] for (uint u = 0; u < UNROLL; u++) {
                [[unroll]] for (uint r = 0; r < ROWS; r++) {
                    wr[u][r] = load_w(wrow[r] + uint64_t(kb + u * kb_step) * BLOCK_BYTES, slot);
                }
            }
            [[unroll]] for (uint b = 0; b < NB; b++) {
                if (SPEC_BATCH == 0 && b >= pc.n_batch) {
                    break;
                }
                [[unroll]] for (uint u = 0; u < UNROLL; u++) {
                    const uint k = kb + u * kb_step;
                    const A a = load_a(
                        pc.aq + uint64_t(b) * pc.n_in + uint64_t(k) * BLOCK_VALUES,
                        ad + 8 * (uint64_t(b) * groups_per_row + uint64_t(k) * (BLOCK_VALUES / 32)),
                        slot);
                    [[unroll]] for (uint r = 0; r < ROWS; r++) {
                        dot_acc(acc[r][b], wr[u][r], a);
                    }
                }
            }
        }
    }
    for (; kb < blocks_per_row; kb += kb_step) {
        W wr[ROWS];
        [[unroll]] for (uint r = 0; r < ROWS; r++) {
            wr[r] = load_w(wrow[r] + uint64_t(kb) * BLOCK_BYTES, slot);
        }
        [[unroll]] for (uint b = 0; b < NB; b++) {
            if (SPEC_BATCH == 0 && b >= pc.n_batch) {
                break;
            }
            const A a = load_a(
                pc.aq + uint64_t(b) * pc.n_in + uint64_t(kb) * BLOCK_VALUES,
                ad + 8 * (uint64_t(b) * groups_per_row + uint64_t(kb) * (BLOCK_VALUES / 32)),
                slot);
            [[unroll]] for (uint r = 0; r < ROWS; r++) {
                dot_acc(acc[r][b], wr[r], a);
            }
        }
    }

#endif

    // Sum over the lanes of the warp; lane 0 writes.
    [[unroll]] for (uint r = 0; r < ROWS; r++) {
        [[unroll]] for (uint b = 0; b < NB; b++) {
            if (SPEC_BATCH == 0 && b >= pc.n_batch) {
                break;
            }
            const float total = warp_add(acc[r][b]);
            if (lane == 0 && row0 + r < pc.n_out) {
                FloatRef(pc.y + 4 * (uint64_t(b) * pc.n_out + row0 + r)).v[0] = total;
            }
        }
    }
}
