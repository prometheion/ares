// BF16 experts (expert_float.glsl): bf16 is the top half of an f32.
const uint BYTES_PER_VALUE = 2;

void load8(uint64_t address, out float v[8]) {
    const uvec4 a = ldw16(address);
    [[unroll]] for (uint i = 0; i < 4; i++) {
        v[2 * i] = uintBitsToFloat(a[i] << 16);
        v[2 * i + 1] = uintBitsToFloat(a[i] & 0xFFFF0000u);
    }
}

#include "expert_float.glsl"
