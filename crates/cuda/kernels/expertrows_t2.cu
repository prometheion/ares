// The many-row expert kernels of expertrows_tile.cuh for the i-quants of 2 bits. Four modules, so that
// the compiler runs side by side; loaded by `RowTiles` (src/experts/tiles.rs).

#include "expertrows_tile.cuh"

ARES_ERT_TYPE(iq2_s, EngMmIQ2S)
ARES_ERT_TYPE(iq2_xs, EngMmIQ2XS)
ARES_ERT_TYPE(iq2_xxs, ErMmIQ2XXS)
