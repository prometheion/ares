// The many-row expert kernels of expertrows_tile.cuh for Q8_0, Q2_0 and IQ1_M. Four modules, so that
// the compiler runs side by side; loaded by `RowTiles` (src/experts/tiles.rs).

#include "expertrows_tile.cuh"
#include "expertrows_bytes.cuh"

ARES_ERT_TYPE(q8_0, EngMmQ80)
ARES_ERT_TYPE(q2_0, EngMmQ20)
ARES_ERT_TYPE(iq1_m, ErMmIQ1M)
