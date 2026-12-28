// The read of the stream mixer of qwen4exp for the rows of a prompt (q4_wide.cuh), with a
// kernel per reader of `inject`: the ones of the fused read (q4.cu, q4_reads.cu), by the same names.

#include "q4_wide.cuh"

ARES_Q4_WIDE_READ(ares_q4_wide_read, AresQ4Float)
ARES_Q4_WIDE_READ(ares_q4_wide_read_any, AresQ4Any)
ARES_Q4_WIDE_READ(ares_q4_wide_read_q8_0, AresQ4Blocks<8>)
ARES_Q4_WIDE_READ(ares_q4_wide_read_q4_0, AresQ4Blocks<2>)
ARES_Q4_WIDE_READ(ares_q4_wide_read_q4_1, AresQ4Blocks<3>)
ARES_Q4_WIDE_READ(ares_q4_wide_read_q5_0, AresQ4Blocks<6>)
ARES_Q4_WIDE_READ(ares_q4_wide_read_q5_1, AresQ4Blocks<7>)
ARES_Q4_WIDE_READ(ares_q4_wide_read_iq4_nl, AresQ4Blocks<20>)
ARES_Q4_WIDE_READ(ares_q4_wide_read_q4_K, AresQ4Blocks<12>)
ARES_Q4_WIDE_READ(ares_q4_wide_read_q5_K, AresQ4Blocks<13>)
ARES_Q4_WIDE_READ(ares_q4_wide_read_q6_K, AresQ4Blocks<14>)
