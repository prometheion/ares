// The many-row expert kernels of expertrows_tile.cuh for the K-quants of 4 to 6 bits. Four modules, so that
// the compiler runs side by side; loaded by `RowTiles` (src/experts/tiles.rs).

#include "expertrows_tile.cuh"

ARES_ERT_TYPE(q4_K, EngMmQ4K)
ARES_ERT_TYPE(q5_K, EngMmQ5K)
ARES_ERT_TYPE(q6_K, EngMmQ6K)
