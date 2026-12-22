// The body of `layer_conv_commit.comp` and `layer_conv_commit_layers.comp`, which define CONV_LAYERS:
// 0 for the commit of one layer, 1 for the commit of every layer of a table in one launch.
#include "layer_common.glsl"

// The commit of the convolution window: after the first `m` rows of a segment the window is
// the last K-1 of (old window, then the first m raw inputs).
//   which = 0: the segments that are not direct, with m = accepted (the deferred commit)
//   which = 1: the direct segments, with m = n_rows (right after their window)
//   which = 2: both
// One invocation per channel; the window is read completely before it is written, so the
// update is in place. Grid: (ceil(conv_dim / 128), n_segs), and with CONV_LAYERS (n_layers) more:
// layer z of the table `layers` (64 bytes an entry, the addresses qkv at 0 and conv_state at 48,
// `AresCommitLayer` in `kernels/layer_step.cuh`), deferred segments only.
layout(local_size_x = 128) in;

#if CONV_LAYERS
layout(push_constant, std430) uniform Push {
    uint64_t step;
    uint64_t layers;
    uint64_t slot_stride;
    uint conv_dim;
    uint kernel;
} pc;
#else
layout(push_constant, std430) uniform Push {
    uint64_t step;
    uint64_t qkv;
    uint64_t conv_state;
    uint64_t slot_stride;
    uint conv_dim;
    uint kernel;
    uint which;
} pc;
#endif

const uint MAX_TAPS = 8;

void main() {
#if CONV_LAYERS
    const uint64_t layer = pc.layers + 64ul * uint64_t(gl_WorkGroupID.z);
    const uint64_t qkv = ldu64(layer);
    const uint64_t conv_state = ldu64(layer + 48ul);
    const uint which = 0u;
#else
    const uint64_t qkv = pc.qkv;
    const uint64_t conv_state = pc.conv_state;
    const uint which = pc.which;
#endif
    const Seg seg = step_seg(pc.step, gl_WorkGroupID.y);
    const bool direct = (seg.flags & SEG_DIRECT) != 0u;
    if ((which == 0u && direct) || (which == 1u && !direct)) {
        return;
    }
    const uint m = direct ? seg.n_rows : min(seg.accepted, seg.n_rows);
    const uint c = gl_WorkGroupID.x * 128 + gl_LocalInvocationID.x;
    if (m == 0u || c >= pc.conv_dim) {
        return;
    }
    const uint kk = pc.kernel - 1;
    const uint64_t state =
        conv_state + 4 * (uint64_t(seg.slot) * pc.slot_stride + uint64_t(c) * kk);
    float old[MAX_TAPS - 1];
    [[unroll]] for (uint i = 0; i < MAX_TAPS - 1; i++) {
        old[i] = i < kk ? ldf(state + 4 * i) : 0.0;
    }
    [[unroll]] for (uint i = 0; i < MAX_TAPS - 1; i++) {
        if (i < kk) {
            const uint at = m + i;
            float kept = 0.0;
            [[unroll]] for (uint j = 0; j < MAX_TAPS - 1; j++) {
                if (j == at) {
                    kept = old[j];
                }
            }
            FloatRef(state + 4 * i).v[0] =
                at < kk ? kept
                        : ldf(qkv + 4 * (uint64_t(step_commit_row(pc.step, seg, at - kk)) * uint64_t(pc.conv_dim) + c));
        }
    }
}
