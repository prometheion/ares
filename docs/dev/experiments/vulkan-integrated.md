# Models on an integrated GPU alone (2026-12-26 to 2026-12-27, #256, #207)

The machine: a Core Ultra 5 235HX with its integrated GPU, "Intel(R) Graphics (ARL)" (8086:7d67),
through Mesa's ANV 26.3.3, and 62 GiB of DDR5. The device has one heap, which is the machine's RAM,
no cooperative matrices, no `shaderFloat64`, subgroups of 8 to 32, integer dot products and f16. A
plain read of memory runs at 55 to 61 GB/s. Other lanes used the machine's NVIDIA card at times, so
the load is noted where it was above 3. "Before" is dev/0.2 at 39ecbeae. How it works:
[`vulkan.md`](../architecture/vulkan.md), "Subgroup width" and "Unified memory".

## The decode kernels in narrow warps

`vk_mmvq_bench`, a matrix of 17408 x 5120, GB/s of weights read for 1, 2, 4 and 8 activation rows.
Before, every kernel ran in subgroups of 32 and spilled 33 to 318 registers.

| Type | Before | Narrow warps, four output rows a warp |
| --- | --- | --- |
| IQ4_XS | 10.4 / 7.9 / 6.0 / 4.1 | 25.6 / 23.7 / 22.8 / 20.6 |
| IQ3_XXS | 12.6 / 8.8 / 5.5 / 3.9 | 20.8 / 20.4 / 20.2 / 16.9 |
| IQ2_XXS | 9.9 / 6.9 / 4.6 / 2.9 | 22.4 / 21.5 / 18.5 / 13.4 |
| Q8_0 | 24.7 / 18.1 / 15.1 / 9.9 | 45.3 / 37.1 / 34.5 / 22.6 |
| Q4_0 | 18.8 / 8.8 / 6.4 / 3.3 | 29.9 / 30.3 / 26.8 / 17.7 |
| Q4_K | not timed | 45.2 / 44.3 / 42.6 / 33.5 |
| Q6_K | not timed | 25.9 / 25.3 / 22.2 / 16.0 |
| Q3_K | not timed | 19.6 / 17.7 / 13.9 / 9.0 |
| F16 | 51.9 / 25.9 / 14.0 / 5.5 | 60.2 / 58.4 / 46.8 / 26.5 |

- The width chosen by the compiler's statistics (the widest without a spill) was as fast as the
  fastest one forced, or within 5 % of it, but for F16 with four rows (47 against 33 GB/s at 8).
- One and two output rows a warp were 0 to 40 % slower than four with eight activation rows. A first
  form that read the 2-byte aligned blocks in pieces of 16 bits and looked up one nibble at a time
  read IQ4_XS at 10.5 GB/s whatever the rows: whole words and a table of bytes doubled it.

PROMPTS

## Models

MODELS
