// The fused read of a stream mixer in one launch (q4_read_one.cuh) for every reader the two
// launches have (q4.cu and q4_reads.cu): the float types, the quantized types whose decoder
// is inlined, and the one that decodes by the type at run time. A module of its own (build.rs)
// so that it compiles beside the others. The Rust side (src/q4.rs) makes the same names.

#include "q4_read_one.cuh"

ARES_Q4_READS_ONE(, AresQ4Float, , ARES_Q4_ONE_REGS)
ARES_Q4_READS_ONE(_any, AresQ4Any, __launch_bounds__(1024), __launch_bounds__(1024))
ARES_Q4_READS_ONE(_q8_0, AresQ4Blocks<8>, , ARES_Q4_ONE_REGS)
ARES_Q4_READS_ONE(_q4_0, AresQ4Blocks<2>, , ARES_Q4_ONE_REGS)
ARES_Q4_READS_ONE(_q4_1, AresQ4Blocks<3>, , ARES_Q4_ONE_REGS)
ARES_Q4_READS_ONE(_q5_0, AresQ4Blocks<6>, , ARES_Q4_ONE_REGS)
ARES_Q4_READS_ONE(_q5_1, AresQ4Blocks<7>, , ARES_Q4_ONE_REGS)
ARES_Q4_READS_ONE(_iq4_nl, AresQ4Blocks<20>, , ARES_Q4_ONE_REGS)
ARES_Q4_READS_ONE(_q4_K, AresQ4Blocks<12>, , ARES_Q4_ONE_REGS)
ARES_Q4_READS_ONE(_q5_K, AresQ4Blocks<13>, , ARES_Q4_ONE_REGS)
ARES_Q4_READS_ONE(_q6_K, AresQ4Blocks<14>, , ARES_Q4_ONE_REGS)
