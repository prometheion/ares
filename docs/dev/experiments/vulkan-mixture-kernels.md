# The Vulkan kernels of the mixture models against CUDA's (2026-12-06)

The first timing of each kernel `ares-vulkan` got for `qwen4exp` (#42), next to CUDA's on the same
GPU with the same inputs: `crates/gpu/examples/vk_mixture_bench` at 4704c738, a launch (or the
launches of one entry point) 200 times after 20 to warm up, the mean from the wall clock to the end
of the stream. One run, under `quiet.sh exclusive` and the GPU lock; the load was 8.0 at the start
and 7.4 at the end (other agents' work outside the lock: not the quiet machine a speed claim
needs, so these are a first picture, not an A/B). Shapes of Qwen3.8-Flash-Next (IQ2_XS file:
gate and up IQ2_XXS, down Q2_0). CUDA ran its experts' first forms (a shape not measured at load);
the engine may choose faster ones there.

The Vulkan kernels are first versions, correct before fast (`docs/dev/architecture/vulkan.md`,
"The mixture models' kernels"). What stands out: the block scores (an invocation per block with
its dot products one after the other, where CUDA spreads a block over a warp: 7 to 11 times
CUDA's over 262 144 cells), the exact product of one row (a decoder that reads bytes one at a
time), and the experts of 8 rows (1.6 to 1.8 times CUDA's, whose 8-row kernels are tuned).

## NVIDIA GeForce RTX 4070

| kernel | Vulkan us | CUDA us | Vulkan / CUDA |
| --- | ---: | ---: | ---: |
| router and top-10 of 512, 1 rows | 21.8 | 11.9 | 1.84 |
| experts IQ2_XXS / Q2_0 2560 x 640, 1 rows | 36.1 | 27.5 | 1.31 |
| router and top-10 of 512, 8 rows | 37.0 | 25.3 | 1.46 |
| experts IQ2_XXS / Q2_0 2560 x 640, 8 rows | 387.0 | 238.3 | 1.62 |
| stream norm 4 x 2560, 1 rows | 3.4 | 2.8 | 1.21 |
| gated mean 4 x 2560, 1 rows | 4.2 | 3.4 | 1.23 |
| exact product Q8_0 10240 -> 320, 1 rows | 45.2 | 16.0 | 2.83 |
| stream norm 4 x 2560, 8 rows | 3.7 | 2.5 | 1.45 |
| gated mean 4 x 2560, 8 rows | 4.0 | 3.2 | 1.25 |
| exact product Q8_0 10240 -> 320, 8 rows | 45.2 | 39.1 | 1.16 |
| block scores, one row of 8192 cells | 23.3 | 6.1 | 3.81 |
| selection, one row of 8192 cells | 11.5 | 12.9 | 0.89 |
| block scores, one row of 262144 cells | 383.6 | 34.5 | 11.11 |
| selection, one row of 262144 cells | 280.3 | 158.4 | 1.77 |

## NVIDIA GeForce RTX 3060

| kernel | Vulkan us | CUDA us | Vulkan / CUDA |
| --- | ---: | ---: | ---: |
| router and top-10 of 512, 1 rows | 38.2 | 22.2 | 1.72 |
| experts IQ2_XXS / Q2_0 2560 x 640, 1 rows | 86.5 | 58.4 | 1.48 |
| router and top-10 of 512, 8 rows | 72.3 | 36.1 | 2.00 |
| experts IQ2_XXS / Q2_0 2560 x 640, 8 rows | 848.5 | 466.8 | 1.82 |
| stream norm 4 x 2560, 1 rows | 4.7 | 4.0 | 1.16 |
| gated mean 4 x 2560, 1 rows | 6.0 | 4.7 | 1.27 |
| exact product Q8_0 10240 -> 320, 1 rows | 75.2 | 28.3 | 2.66 |
| stream norm 4 x 2560, 8 rows | 5.0 | 4.1 | 1.22 |
| gated mean 4 x 2560, 8 rows | 5.8 | 4.4 | 1.30 |
| exact product Q8_0 10240 -> 320, 8 rows | 86.1 | 82.2 | 1.05 |
| block scores, one row of 8192 cells | 40.8 | 8.7 | 4.70 |
| selection, one row of 8192 cells | 16.1 | 16.9 | 0.95 |
| block scores, one row of 262144 cells | 804.8 | 113.3 | 7.10 |
| selection, one row of 262144 cells | 350.3 | 207.2 | 1.69 |
