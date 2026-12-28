// The read of the stream mixer of qwen4exp for the rows of a prompt without the gate in memory
// (q4_prompt.cuh). A module of its own (build.rs) so that it compiles beside the others; empty for
// AMD's cards. The first kernel has one form per reader of `inject`, by the names of q4_wide.cu; the
// last has two per type of `up` (blocks of 128 and of 64 rows of the step), named after the type as
// ggml spells it. Not NVFP4, whose matrices have a factor that a mixer's do not carry.

#include "q4_prompt.cuh"

#if !ARES_HIP
ARES_Q4_PROMPT_READ(ares_q4_prompt_read, AresQ4Float)
ARES_Q4_PROMPT_READ(ares_q4_prompt_read_any, AresQ4Any)
ARES_Q4_PROMPT_READ(ares_q4_prompt_read_q8_0, AresQ4Blocks<8>)
ARES_Q4_PROMPT_READ(ares_q4_prompt_read_q4_0, AresQ4Blocks<2>)
ARES_Q4_PROMPT_READ(ares_q4_prompt_read_q4_1, AresQ4Blocks<3>)
ARES_Q4_PROMPT_READ(ares_q4_prompt_read_q5_0, AresQ4Blocks<6>)
ARES_Q4_PROMPT_READ(ares_q4_prompt_read_q5_1, AresQ4Blocks<7>)
ARES_Q4_PROMPT_READ(ares_q4_prompt_read_iq4_nl, AresQ4Blocks<20>)
ARES_Q4_PROMPT_READ(ares_q4_prompt_read_q4_K, AresQ4Blocks<12>)
ARES_Q4_PROMPT_READ(ares_q4_prompt_read_q5_K, AresQ4Blocks<13>)
ARES_Q4_PROMPT_READ(ares_q4_prompt_read_q6_K, AresQ4Blocks<14>)

ARES_Q4_UP_MIX(f32, EngMmF32)
ARES_Q4_UP_MIX(f16, EngMmF16)
ARES_Q4_UP_MIX(bf16, EngMmBF16)
ARES_Q4_UP_MIX(q8_0, EngMmQ80)
ARES_Q4_UP_MIX(q4_0, EngMmQ40)
ARES_Q4_UP_MIX(q4_1, EngMmQ41)
ARES_Q4_UP_MIX(q5_0, EngMmQ50)
ARES_Q4_UP_MIX(q5_1, EngMmQ51)
ARES_Q4_UP_MIX(iq4_nl, EngMmIQ4NL)
ARES_Q4_UP_MIX(q2_K, EngMmQ2K)
ARES_Q4_UP_MIX(q3_K, EngMmQ3K)
ARES_Q4_UP_MIX(q4_K, EngMmQ4K)
ARES_Q4_UP_MIX(q5_K, EngMmQ5K)
ARES_Q4_UP_MIX(q6_K, EngMmQ6K)
ARES_Q4_UP_MIX(iq1_s, EngMmIQ1S)
ARES_Q4_UP_MIX(iq1_m, EngMmIQ1M)
ARES_Q4_UP_MIX(iq2_xxs, EngMmIQ2XXS)
ARES_Q4_UP_MIX(iq2_xs, EngMmIQ2XS)
ARES_Q4_UP_MIX(iq2_s, EngMmIQ2S)
ARES_Q4_UP_MIX(iq3_xxs, EngMmIQ3XXS)
ARES_Q4_UP_MIX(iq3_s, EngMmIQ3S)
ARES_Q4_UP_MIX(iq4_xs, EngMmIQ4XS)
ARES_Q4_UP_MIX(q1_0, EngMmQ10)
ARES_Q4_UP_MIX(q2_0, EngMmQ20)
ARES_Q4_UP_MIX(tq1_0, EngMmTQ10)
ARES_Q4_UP_MIX(tq2_0, EngMmTQ20)
ARES_Q4_UP_MIX(mxfp4, EngMmMXFP4)
#endif
