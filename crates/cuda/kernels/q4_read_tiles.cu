// The fused read of a stream mixer on the tensor cores (q4_read_tiles.cuh). A module of its own
// (build.rs) so that it compiles beside the others; empty for AMD's cards.
//
// For Q8_0 alone, the type the files of Qwen4-35B-A3B store their mixers in. With the readers of
// the other types one row was slower than in the other launches on an RTX 5060 Ti (BF16 34.8
// against 27.3 us, Q6_K 29.3 against 21.0), however much eight gained (42.7 against 75.0, 40.8
// against 58.9), and a step's rows must all be read one way.

#include "q4_read_tiles.cuh"

#if !ARES_HIP
ARES_Q4_READ_TILES(_q8_0, AresQ4Blocks<8>)
#endif
