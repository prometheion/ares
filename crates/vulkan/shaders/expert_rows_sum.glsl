// The fixed point of the routed experts' sum of a row, `ares_er_sum_shift` and `ares_er_fixed` of
// crates/cuda/kernels/expertrows_down.cuh (which says why): a unit of the 64-bit integer is
// 4^e / 2^32 of value for a row whose activations were divided by 2^e. Integers add up to the same
// bits in any order.

#extension GL_EXT_shader_atomic_int64 : require
#extension GL_KHR_memory_scope_semantics : require

layout(buffer_reference, std430, buffer_reference_align = 8) buffer Sums { uint64_t v[]; };

const int SUM_BITS = 32;

// The power of two a value of a row whose activations were divided by `factor` (a power of two) is
// multiplied by to be in the units of its sum.
int sum_shift(float factor) {
    int e;
    const float half_ = frexp(factor, e);
    return SUM_BITS - 2 * clamp(e - 1, -47, 79);
}

// Adds `v`, in the units of its row's sum already, rounded to the nearest unit, to the sum at `at`.
void sum_add(uint64_t at, float v) {
    // The scope of the queue family: the device scope would need vulkanMemoryModelDeviceScope.
    atomicAdd(Sums(at).v[0], uint64_t(int64_t(roundEven(v))), gl_ScopeQueueFamily,
              gl_StorageSemanticsNone, gl_SemanticsRelaxed);
}
