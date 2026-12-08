// The staging of a fused read's matrices in shared memory (q4_read_down.comp, q4_read_up.comp),
// as CUDA's reads stage theirs (kernels/q4_fused.cuh): a run of a matrix's bytes is copied with
// loads that every invocation of the workgroup issues at once, and its values are decoded from
// shared memory. The types a mixer's matrices come in are staged (F32, F16, BF16, Q8_0,
// `staged_type`); any other type is decoded from device memory (weight_value.glsl), with the same
// values. The including file defines STAGE_WORDS, has included weight_value.glsl, and runs
// THREADS invocations.

shared uint stage[STAGE_WORDS];

bool staged_type(uint ty) {
    return ty == 0u || ty == 1u || ty == 30u || ty == 8u;
}

uint stage_byte(uint o) {
    return (stage[o >> 2] >> (8u * (o & 3u))) & 0xFFu;
}

uint stage_u16(uint o) {
    return stage_byte(o) | (stage_byte(o + 1u) << 8);
}

// Copies `count` runs of `len` bytes into the stage, run m from `first + m * stride` to byte
// `m * pitch` of the stage on, in 4-byte words from the one that holds a run's first byte to the
// one that holds its last (so at most three bytes on either side of a run, of the same words).
// Every invocation issues all its loads before it stores any (up to STAGE_WORDS / THREADS
// each), so the whole stage is on its way at once. Returns where in the stage the first run's
// first byte is; run m's is `m * pitch` further, as all runs start at the same offset within a
// word when `stride` is a multiple of 4 (the caller's). The caller puts barriers around it.
uint stage_runs(uint64_t first, uint64_t stride, uint len, uint count, uint pitch) {
    const uint64_t base = first & ~uint64_t(3);
    const uint lead = uint(first - base);
    const uint words = (lead + len + 3u) >> 2;
    const uint per_run = pitch >> 2;
    uint loaded[STAGE_WORDS / THREADS];
    [[unroll]] for (uint k = 0; k < STAGE_WORDS / THREADS; k++) {
        const uint q = gl_LocalInvocationID.x + k * THREADS;
        const uint m = q / per_run;
        const uint w = q % per_run;
        loaded[k] = 0u;
        if (m < count && w < words) {
            loaded[k] = P4(base + uint64_t(m) * stride + 4 * uint64_t(w)).v[0];
        }
    }
    [[unroll]] for (uint k = 0; k < STAGE_WORDS / THREADS; k++) {
        const uint q = gl_LocalInvocationID.x + k * THREADS;
        if (q / per_run < count) {
            stage[q] = loaded[k];
        }
    }
    return lead;
}

// The bytes a run of `len` bytes takes in the stage, its lead and tail included: a multiple of 4.
uint stage_pitch(uint len) {
    return (len + 3u + 4u) & ~3u;
}

// Value `j` of a row that starts at byte `o` of the stage, in a staged type: as weight_value
// decodes it.
float staged_value(uint o, uint ty, uint j) {
    switch (ty) {
    case 0u:
        return uintBitsToFloat(stage_u16(o + 4u * j) | (stage_u16(o + 4u * j + 2u) << 16));
    case 1u:
        return unpackHalf2x16(stage_u16(o + 2u * j)).x;
    case 30u:
        return uintBitsToFloat(stage_u16(o + 2u * j) << 16);
    default: {  // Q8_0: 34 bytes, d, 32 int8
        const uint b = o + (j >> 5) * 34u;
        return float(int(stage_byte(b + 2u + (j & 31u)) << 24) >> 24) * unpackHalf2x16(stage_u16(b)).x;
    }
    }
}
