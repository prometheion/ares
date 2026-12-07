// The float weight types (F32, F16, BF16) as a type of the decode kernels, for the experts
// (expert_ffn.glsl): CUDA's `EngExpertFloat` (kernels/expert_ffn.cuh). A "block" is the 32
// values that share an activation scale, a lane takes 8 of them, and the product is the weights
// as stored times the int8 activations, the sum of a lane's eight scaled once. The dense float
// kernel (mmvf.glsl) multiplies the f32 copy of the activations instead; the experts do not, so
// that gate, up and down of every type compute W x^ for the rounded activations x^ (the hidden
// values exist as int8 only), and the host can compute an expert of any type the same way.
//
// The including file defines BYTES_PER_VALUE and `load8(address, out float v[8])`, which reads
// 8 values from a 16-byte aligned address: a slot starts on 16 bytes and a row of whole groups
// of 32 values is 64 or 128 bytes a group.

const uint BLOCK_VALUES = 32;
const uint BLOCK_BYTES = 32 * BYTES_PER_VALUE;
const uint LANES = 4;

struct W {
    float v[8];
};

struct A {
    uvec2 q;
    float d;
};

uint mmvq_lane;
void mmvq_init(uint t, uint64_t tables) {}

W load_w(uint64_t blk, uint slot) {
    W w;
    load8(blk + uint64_t(8 * slot) * BYTES_PER_VALUE, w.v);
    return w;
}

A load_a(uint64_t q, uint64_t ds, uint slot) {
    A a;
    a.q = ld8(q + 8 * slot);
    a.d = ldf1(ds);
    return a;
}

void dot_acc(inout float acc, W w, A a) {
    precise float t = 0.0;
    [[unroll]] for (uint k = 0; k < 4; k++) {
        t += w.v[k] * float(bitfieldExtract(int(a.q.x), int(8 * k), 8));
    }
    [[unroll]] for (uint k = 0; k < 4; k++) {
        t += w.v[4 + k] * float(bitfieldExtract(int(a.q.y), int(8 * k), 8));
    }
    precise float sum = acc + t * a.d;
    acc = sum;
}
