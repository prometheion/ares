# Routers and experts of other kinds: what was measured for the design

For [architecture/expert-kinds.md](../architecture/expert-kinds.md).

## What the arguments cost the kernels

2026-12-26, on dev/0.2 `39ecbeae`. `nvcc` 13 for classes 86, 89 and 120, the registers `ptxas`
reports. Decode: gate and up of Q4_K, Q6_K, Q8_0, IQ3_XXS, IQ2_S and MXFP4 at 1, 2, 4 and 8 rows,
IQ2_XXS in the whole-row form, IQ2_S and Q4_K with 4 warps (36 kernels). Many rows: the modules
`expertrows` and `expertrows_k`, 12 types in four tiles. 64 registers are a step that matters for
the decode kernels: with 256 threads a block, 64 leave four blocks on a multiprocessor and 72 three.

| Form, class 89 (86 is the same) | Decode kernels | Many-row kernels |
| --- | --- | --- |
| A branch on the gate inside the loop over the values | 25 of 36 change, 10 pass 64: IQ2_S at 2 rows 62 to 72, IQ3_XXS at 4 rows 64 to 71, Q8_0 at 2 rows 64 to 123 | 39 of 48 change, 32 grow: IQ4_NL at 16 pairs 128 to 158 |
| The activation behind the loop, the two weight rows chosen by the form | 12 change, 4 pass 64: Q6_K at 1 row 64 to 74, Q8_0 at 2 rows 64 to 75, IQ2_S at 8 rows 64 to 71, IQ2_XXS at 1 row 64 to 72 | 42 change, 25 grow |
| **The activation behind the loop, a pair of halves (the design)** | 7 change, 1 passes 64: Q6_K at 1 row, 77 | 24 change, 9 grow, the most IQ1_S at 32 pairs, 116 to 128; IQ2_S at 64 pairs falls from 220 to 180 |

With `__launch_bounds__(256, 4)` Q6_K at one row stays at 64, without a spill. On class 120 the
design changes 17 of the 36, and one passes 64 (IQ2_S at 2 rows, 70); of the many-row kernels 8 of
48 grow, the most IQ2_XXS at 64 pairs, 168 to 188. Registers are a hint and no time: the A B A B on
the cards decides.

The code behind the loops grows by 210 to 240 instructions a decode kernel (counted in four of
them). The compiled modules of the build that has the forms (2026-12-27, against `d0c2ab5a`), in MB:

| Module | Class 89 before | after | Class 120 before | after |
| --- | --- | --- | --- | --- |
| `experts` | 5.91 | 6.29 | 7.06 | 8.74 |
| `expertrows` | 0.84 | 1.16 | 0.99 | 1.39 |
| `expertrows_k` | 2.40 | 3.03 | 2.51 | 3.33 |
| `layers` | 0.87 | 0.89 | 1.11 | 1.13 |

That is 1.4 MB of code more for class 89 and 2.9 MB for class 120. The server's binary for classes 86
and 89 with Vulkan grows from 234 to 244 MB. The epilogue is unrolled twice in the many-row kernels,
which can be undone where it does not pay.

### The bounds, and the kernels with a second form

2026-12-28, dev/0.2 `2f3657fe` against the branch in turn, on an RTX 4070 (class 8.9), a 3060 (8.6)
and a 5060 Ti (12.0). A layer of Flash-Next's widths with 64 experts of random bytes, each of the 28
types as gate and up beside a down of Q2_0; the time is that of the whole layer. First every kernel
with every bound of 2 to 7 blocks a multiprocessor, two rounds (load 1 to 3); then the choice, four
rounds (load 14 to 18 on the local cards, 1 to 3 on the third; the device's own clock).

How much longer a layer takes than on dev/0.2, in per cent: the median over the types, and in
brackets the best and the worst.

| Rows | 4070, bounds from the registers alone | 4070, the choice | 3060, bounds from the registers alone | 3060, the choice | 5060 Ti, the choice |
| --- | --- | --- | --- | --- | --- |
| 1 | -0.1 (-7.7 to 5.1) | -0.9 (-9.2 to 1.4) | -0.5 (-3.2 to 7.0) | -0.9 (-10.4 to 1.7) | -1.4 (-14.2 to 2.8) |
| 2 | 0.0 (-3.0 to 2.9) | -0.1 (-2.4 to 2.4) | -0.1 (-3.4 to 3.8) | -0.2 (-3.5 to 0.5) | -0.4 (-24.8 to 0.8) |
| 4 | -0.1 (-5.0 to 0.5) | -0.2 (-4.6 to 0.2) | -0.3 (-7.2 to 7.2) | -0.7 (-9.5 to 1.1) | -0.2 (-7.1 to 3.7) |
| 8 | -0.7 (-4.1 to 0.3) | -0.6 (-4.3 to 0.4) | -1.1 (-12.2 to 1.0) | -1.4 (-10.3 to 0.6) | -0.4 (-4.8 to 0.7) |
| many: 8 | -0.2 (-4.5 to 6.6) | -0.1 (-26.0 to 5.0) | 0.1 (-3.6 to 26.8) | -0.2 (-32.4 to 0.8) | 0.1 (-9.4 to 1.7) |
| many: 64 | 0.1 (-6.9 to 7.7) | -0.1 (-15.3 to 1.8) | 0.2 (-3.4 to 4.4) | -0.2 (-4.1 to 1.2) | -0.2 (-6.5 to 1.4) |
| many: 256 | 0.0 (-3.6 to 3.0) | 0.1 (-2.1 to 1.5) | -0.5 (-3.8 to 4.5) | -0.2 (-3.4 to 1.6) | 0.0 (-1.6 to 0.5) |
| many: 512 | -0.1 (-5.1 to 6.6) | -0.3 (-5.7 to 1.0) | -0.2 (-2.7 to 3.9) | -0.4 (-3.1 to 0.4) | -0.7 (-3.1 to 0.9) |

- **Registers are a hint and no time.** Bounds that kept the blocks of dev/0.2 cost IQ2_XS for few
  pairs a quarter of its time and Q1_0 on the 3060 27 %.
- **What no bound mends** was Q6_K for 64 pairs (5.0 and 2.5 % on the 4070 and the 3060), Q8_0 for 16
  (3.7 and 4.4), Q5_0 (6.4 and 3.9), Q3_K, MXFP4, Q2_K (5.3 on the 5060 Ti), and four more by 2 %:
  13 kernels of 112. SwiGLU without a clamp has those to itself; they compile to the registers and
  the spills of dev/0.2 on all three classes.
- **What is left** above 2 %: IQ4_NL for few pairs on the 4070 (5.0), Q2_K at two rows there (2.4),
  MXFP4 at four rows on the 5060 Ti (3.7), Q5_1 and Q1_0 at one row there (2.4 and 2.8). None of
  them is a type of the 35B's files or of Flash-Next's gate and up. Kernels whose code did not
  change move by 1 to 3 % with their place in the module, so less than that says nothing.
- Every type gives the same bits as on dev/0.2 on the three cards, in both roles, at 1, 2, 4 and 8
  rows and on the four tiles.

**Turing (class 75) was not timed**, and none of the bounds was measured there. On 75 the Q4_0 for
8 pairs and Q2_0 for 2 pairs bounds are left out (`__CUDA_ARCH__ >= 800` in `expertrows_l.cu` and
`expertrows_i.cu`): with them the first spilled 240 bytes and the second 16, and without them
they compile to 176 and 92 registers with no spill (dev/0.2: 176 and 117). Five kernels grow on
75, enough that fewer blocks fit a multiprocessor, and stay so: IQ2_XXS for 1 pair 79 to 106
registers, IQ4_NL for 1 pair 122 to 143, IQ4_NL for 2 pairs 127 to 142, Q4_0 for 1 row 64 to 75,
and IQ2_XXS in the whole-row form for 1 row 64 to 73.

The 35B itself. UD-IQ3_XXS on one 5060 Ti (greedy, no drafts, `--ram 24G`, load 0.2 to
7.3), dev/0.2 and the branch in turn, tokens a second:

| | dev/0.2 | branch | dev/0.2 | branch |
| --- | ---: | ---: | ---: | ---: |
| Reading 32K, the first prompt after the load | 2397 | 2396 | 2411 | 2391 |
| Writing behind it | 75.3 | 74.2 | 75.8 | 73.8 |
| Reading 64K | 2651 | 2653 | 2664 | 2652 |
| Writing behind it | 86.2 | 87.6 | 87.4 | 88.4 |
| Writing English, German, code | 97.8, 100.0, 96.2 | 95.6, 99.5, 96.3 | 97.0, 99.4, 96.6 | 96.0, 100.6, 95.4 |

The same with the Swift IQ3_XXS on the local cards (`--ram 8G`, exclusive, load 0.9 to 4.2), whose
gate and up are IQ3_S in 18 layers of 41:

| | dev/0.2 | branch | dev/0.2 | branch |
| --- | ---: | ---: | ---: | ---: |
| RTX 4070: reading 64K | 3074 | 3083 | 3097 | 3094 |
| Writing behind it | 93.0 | 91.5 | 90.3 | 91.3 |
| Writing behind the first prompt, of 32K | 86.0 | 83.1 | 84.4 | 82.9 |
| Writing English, German, code | 106.9, 106.0, 109.1 | 105.4, 106.5, 109.8 | 106.6, 106.4, 109.5 | 106.3, 110.5, 110.4 |
| Both cards: reading 64K | 2628 | 2610 | 2594 | 2636 |
| Writing behind it | 86.7 | 86.8 | 86.7 | 85.8 |
| Writing behind the first prompt, of 32K | 77.5 | 78.4 | 76.1 | 77.6 |

**Behind the first prompt after the load** one card writes 1 to 2.5 % slower and two cards 1.6 % faster.
A server writes a text of its own in each run there, while the experts still come back into VRAM. So
one text for both builds, `qwen4exp_run --decode-at`, 256 steps, in turn and exclusive, the mean of
the rounds in ms a step:

| | dev/0.2 | branch |
| --- | ---: | ---: |
| 5060 Ti, behind 1000 tokens, four rounds | 11.04 | 11.04 |
| Behind 32 000 | 10.12 | 10.14 |
| RTX 4070, behind 32 000, four rounds | 9.12 | 9.00 |
| Behind 1000, cold tiers, five rounds | 9.75 | 9.92 |
| The steps among those in which no expert was missing (median) | 7.99 | 8.00 |
| Experts missing a step | 1.9 to 2.5 | 1.6 to 3.1 |

What moves is how many experts a cold run misses, not what a step takes.

The logits of 128 rows behind 33 000 tokens and 64 greedy tokens are those of
dev/0.2, bit for bit, on the 5060 Ti and on the 4070; so are 49 rows of short steps and draft windows
on one card and on both. The CPU's kernels take what they took (`expert_cpu_types`, three rounds in
turn on the third host's 12 workers: gate and up 0.7 to 0.8 % more in the median of the types; down,
whose code is the same, -0.8 to 1.6).

**What it costs in memory.** The compiled modules of the experts, the layers and the adapters are 18.3 MB
for class 8.9 against 15.1, and 22.1 against 17.0 for class 12.0. That code lies in VRAM: the servers
above report 4 MiB more a card.

### On Vulkan

2026-12-28, the LLM host, `vk_expert_rows_bench` with the machine to itself, dev/0.2 `2f3657fe` and
the branch in turn, three rounds (five on the integrated GPU), load 3 to 5. Gate and up in
microseconds, the medians: with `act` and `clamp` as push constants alone, and with a specialization
constant beside them that says that both do nothing, each against dev/0.2 in the same run.

| Device, kernels | Types, rows | dev/0.2 | Push constants alone | dev/0.2 | With the constant |
| --- | --- | ---: | ---: | ---: | ---: |
| RTX 5060 Ti, cooperative matrices | IQ3_XXS, 512 | 1636 | 1650 | 1646 | 1631 |
| | IQ3_XXS, 4096 | 5490 | 5605 | 5495 | 5485 |
| | Q4_K, 4096 | 4590 | 4713 | 4589 | 4574 |
| | Q8_0, 4096 | 7993 | 8123 | 8026 | 7986 |
| Arrow Lake's GPU, integer products in narrow warps | Q4_K, 64 | 7156 | 7278 | 7187 | 7188 |
| | Q4_K, 512 | 28 472 | 28 965 | 28 451 | 28 476 |
| | Q8_0, 512 | 53 095 | 53 680 | 53 066 | 53 060 |

So 2 to 3 % of a prompt's gate and up on the one and 1 to 2 % on the other are gone with it. The
decode kernels on the 5060 Ti (42 us for a row of ten experts, 473 for eight rows) were the same
either way. The tiles in shared memory were measured there with the constant only: as fast as
dev/0.2's.

The hidden values of a shared expert or a dense part are kernels of their own (`vk_layer_bench`,
17 408 values a row, one to eight rows, the same card): as f16 6.1 to 6.3 us on dev/0.2, 7.9 to 8.2
with the push constants alone and 6.1 to 6.3 with the constant; quantized 2.1 to 4.5, 2.2 to 5.3 and
2.1 to 4.4. CUDA's take 1.3 to 2.0 us there on dev/0.2 and 1.3 to 2.1 on the branch, whose one
comparison for four values tells that there is no clamp; with twelve it was 2.2.

## Mistral 5 Nano's router and hidden values

2026-12-26. UD-Q4_K_XL, the CPU reference, the three short texts of `nemochonk-real.txt` (60 rows:
English, German, code) in all 28 layers with experts; the experts' numbers from every fourth row in
ten layers (1400 experts).

| | |
| --- | --- |
| Logits | -16.0 to 7.7 |
| Sum of the ten picked scores | 0.14 to 7.2, so no floor of 2^-14 ever binds |
| Picks the bias changes | 24 % |
| Distance of the tenth choice from the eleventh | median 0.005; one row in a hundred below 5e-5 |
| Largest share of one pick | median 21 %, at most 74 % |
| Hidden values that are 0 | 90 %; as int8 codes 91 % |
| Groups of 32 that are all 0 | 8 % |
| Largest product in front of the activation | 6.9; the bound of 16 bends it by 6 % |

The error of a row's sum of experts against the exact one, median and largest: rows rounded to int8
0.54 and 1.2 %, hidden values rounded to int8 0.17 and 0.31 %, both 0.57 and 1.2 %. So the square
does not hurt the hidden values' eight bits: they lose a third of what the input loses. Both were
open questions of the [study](../studies/mistral-5-nano.md) (section 10, points 5 and 10). They hold
for these short texts.

## How far a made-up model spreads a rounding

2026-12-27. The mixture's suite holds the whole pass to the reference, and a made-up model may turn
the rounding of one layer into another choice of experts in the next. How much, the reference alone
says: 64 rows, with noise of the given size (of a row's RMS) added behind each of the eight layers, the
last residual against the one without, three texts. What a layer of the pipeline is off by itself
is 2e-4 to 5e-3 (`every_layer_by_itself_matches_the_reference`).

| Made-up model | Noise | Middle row | 90 % | Worst row |
| --- | --- | --- | --- | --- |
| Qwen4's | 2e-3 | 1.2 to 1.6e-2 | 6.5 to 8.2e-2 | 0.14 to 0.21 |
| A root of softplus, clamps | 2e-3 | 2.5 to 5.9e-2 | 0.12 to 0.13 | 0.19 to 0.28 |
| A sigmoid, narrow experts, norm of 0.5 to 1.5 | 2e-3 | 0.6 to 16e-2 | 0.17 to 0.62 | 0.55 to 0.79 |
| The same, an eighth of that norm | 2e-3 | 0.6 to 2.3e-2 | 1.0 to 7.7e-2 | 0.12 to 0.20 |
| The same | 4e-3 | 2.7 to 3.6e-2 | 0.08 to 0.11 | 0.19 to 0.20 |

So the narrow case has the small norm, and the two cases may be 0.3 off in their logits where Qwen4's
may be 0.2. What holds a part of a layer is the test of each layer alone.
