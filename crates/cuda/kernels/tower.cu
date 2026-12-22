// The image tower's module: the row kernels (tower_rows.cuh, and Muse Glimmer's in
// tower_glimmer.cuh) and the attention (tower_attention.cuh) of the `qwen3vl_merger` and
// `muse-glimmer-1.5` projectors, loaded by
// `TowerKernels` (src/tower.rs). The attention uses cp.async, ldmatrix and the
// f16 mma of Ampere; the tower's products are the tile kernels of the prefill
// module.

#include "common.cuh"
#include "tower_rows.cuh"
#include "tower_glimmer.cuh"
#include "tower_attention.cuh"

// The attention per head size: the head's values and that rounded up to 16.
ARES_TOWER_ATTENTION(ares_tower_attention_d72, 72, 80, 2)
ARES_TOWER_ATTENTION(ares_tower_attention_d96, 96, 96, 1)
