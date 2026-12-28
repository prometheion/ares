// The width of a warp: the invocations that share the work of a unit (an output row of a matrix,
// an activation row, a head) and add up its parts.
//
// The kernels were written for warps of 32, a subgroup of 32 or a cluster of a wider one. A
// device whose compiler gives a lane few registers at 32 (Intel's: 128 registers of 32 bytes a
// thread, so 32 words a lane at 32, 64 at 16 and 128 at 8) spills them there. A kernel that
// includes this file is built a second time with ARES_NARROW 1, in warps of 16 or 8: the host
// takes that form where a device can require such subgroups and the wide one spills
// (`module::warped`), requires the width of the pipeline and passes it as WARP. Everywhere else
// the wide form runs, whose SPIR-V does not know of this one.
//
// A narrower warp is a smaller one, not a part of one of 32: a workgroup then has more warps, each
// with units of its own (a launch takes as many fewer workgroups, `Function::warps_in_32`), and
// what a kernel must exchange among 32 invocations goes through shared memory.
#ifndef ARES_WARP
#define ARES_WARP

#extension GL_KHR_shader_subgroup_clustered : require

#ifndef ARES_NARROW
#define ARES_NARROW 0
#endif

#if ARES_NARROW

layout(constant_id = 100) const uint WARP = 16;

// The invocation's lane in its warp, and its warp in the workgroup.
uint warp_lane() { return gl_SubgroupInvocationID; }
uint warp_index() { return gl_SubgroupID; }
// The sum and the largest over the lanes of the warp.
float warp_add(float v) { return subgroupAdd(v); }
float warp_max(float v) { return subgroupMax(v); }

#ifdef ARES_ADD_32
// The sum of a value of 32 consecutive invocations of the workgroup, of ARES_ADD_32 in all, whose
// warps give their parts to each other through shared memory. All invocations of the workgroup call
// it together, since they wait for each other; `turn` is odd and even in turns where they call it
// again and again, so that a part is not written while the ones of the call before are read.
shared float warp_parts[2 * ARES_ADD_32 / 8];
float add_32(float v, uint turn) {
    const uint warps = 32u / WARP;
    const uint base = (turn & 1u) * (ARES_ADD_32 / 8);
    const float mine = subgroupAdd(v);
    if (gl_SubgroupInvocationID == 0u) {
        warp_parts[base + gl_SubgroupID] = mine;
    }
    barrier();
    const uint first = base + (gl_SubgroupID & ~(warps - 1u));
    // Two warps of 16, or four of 8.
    float sum = warp_parts[first] + warp_parts[first + 1u];
    if (warps == 4u) {
        sum += warp_parts[first + 2u] + warp_parts[first + 3u];
    }
    return sum;
}
#endif

#else

#define add_32(v, turn) subgroupClusteredAdd(v, 32)

// Macros, so that the SPIR-V of the wide form is what it is with their text in the kernel.
#define WARP 32u
#define warp_lane() (gl_SubgroupInvocationID & 31u)
#define warp_index() (gl_SubgroupID * (gl_SubgroupSize >> 5) + (gl_SubgroupInvocationID >> 5))
#define warp_add(v) subgroupClusteredAdd(v, 32)
#define warp_max(v) subgroupClusteredMax(v, 32)

#endif

#endif
