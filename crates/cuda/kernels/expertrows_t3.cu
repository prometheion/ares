// The many-row expert kernels of expertrows_tile.cuh for the i-quants of 3 and 4 bits. Four modules, so that
// the compiler runs side by side; loaded by `RowTiles` (src/experts/tiles.rs).

#include "expertrows_tile.cuh"

ARES_ERT_TYPE(iq4_xs, EngMmIQ4XS)
ARES_ERT_TYPE(iq3_s, EngMmIQ3S)
ARES_ERT_TYPE(iq3_xxs, EngMmIQ3XXS)
