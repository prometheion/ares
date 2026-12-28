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

## Prompts on the decode kernels

The load's probe (`Kernels::measure_prefill_path`), 64 rows of a matrix of 24 MiB in ms: the tiles in
shared memory with f32 and with f16 sums, which read prompts before, and the narrow decode kernels in
launches of 8 rows and of 16 rows (two or four output rows a warp, the faster of both).

| Type | Tiles, f32 / f16 sums | 8 rows a launch | 16 rows a launch |
| --- | --- | --- | --- |
| Q4_K | 21.4 / 28.7 | 5.4 | 4.7 |
| Q8_0 | 17.8 / 20.1 | 8.9 | 5.9 |
| IQ4_XS | 22.0 / 28.2 | 6.9 | 5.1 |
| IQ3_S | 23.1 / 30.5 | 6.2 | 5.6 |
| IQ2_XXS | 23.4 / 28.6 | 5.7 | 4.6 |
| Q6_K | not timed | 11.6 | 11.5 |
| Q3_K | 23.5 / 29.4 | 12.2 | 12.2 |

(The columns of 16 rows are of two runs; IQ4_XS, IQ2_XXS, Q6_K and Q3_K are scaled from 48 rows.)
Launches of 24 rows were at most 10 % faster than of 16, for the older types, and of 32 and 64 rows
with one output row a warp slower: there the activations are read once for each output row.

The many-row experts ran on the tiles at the price of a whole tile for each expert, however few
rows it had: a step of 16 rows of the 35B took 2.2 s and one of 32 rows 3.0 s. With the integer
products (`shaders/expert_runs.glsl`) and the dense products above they take 0.9 and 1.1 s, one of
128 rows 2.7 s and one of 1024 rows 19.4 s.

## Models

Through the server, one request at a time, greedy, without a drafter; prompts of 1100 to 1900 tokens,
decode at one row a step. llama.cpp is b13729 (its release for Ubuntu with Vulkan), `llama-bench` with
512 tokens of prompt and 24 of reply on the same device.

| Model | | Before | Now | llama.cpp |
| --- | --- | --- | --- | --- |
| Qwen3.5-0.8B Q4_K_M | prompt, tok/s | 74 | 492 | 605 |
| | decode, tok/s | 13.7 | 42.0 | 18.3 |
| Qwen3.8-27B UD-IQ2_XXS | prompt, tok/s | does not load | 16.5 | 25.6 |
| | decode, tok/s | does not load | 2.7 | 1.25 |
| Qwen4-35B-A3B UD-IQ3_XXS | prompt, tok/s | not run | 41 | 61 |
| | decode, tok/s | not run | 6.3 | 4.46 |

- Before, the 27B ended at the load with a value that is not finite: its prompt steps ran past the 20 s
  after which i915 ends a device's work. Now the load finds steps of 64 rows (3.7 s) and reads prompts so.
- The answers were right: 37 x 43, the capital of Australia, a Fibonacci function, and a word named once
  in the middle of a prompt of 1100 to 3800 tokens. (The 0.8B gets the product wrong.) The
  0.8B wrote the same text before and now.
- The plan of the 35B: one pool of 42.0 GiB, of which the device may take 31.5; all 10 240 experts in
  slots (13.2 GiB), dense weights of 2.1 GiB, 0.6 GiB for the tier in RAM (its reads from the file pass
  through it), the rest for the prompt cache.
- The 35B read the same prompt at 50 tok/s in steps of up to 1024 rows. The bound of 5 s a step leaves
  it 128 rows (one of 256 took 5.05 s), and its load is 22 s shorter without the longer ones' timing.
- Loads: 6.5 s the 0.8B (21 s before, with the kernels' first compilation), 54 s the 27B, 40 s the 35B.
- Where a decode step goes: of the 27B's 369 ms the weight kernels take 345 (6.7 GiB at 21 GB/s, bound by
  the i-quants' lookups), the delta rule 10.
