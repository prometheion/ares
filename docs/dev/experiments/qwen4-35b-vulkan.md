# Qwen4-35B-A3B through Vulkan (chunk F2)

The 35B through `--backend vulkan` on one card and on two split by layers, against the same
cards through CUDA: what the server's load plans, how fast it reads a prompt and answers, and
whether the answers hold.

## The setup

- Qwen4-35B-A3B UD-Q4_K_XL (two parts, 33.8 GiB), `--ram 14G --context 40960`, no drafter, the
  expert profile of earlier runs (the tiers filled from it at load). Device 0 is the RTX 4070
  and device 1 the RTX 3060 (NVIDIA 615.78) on both backends.
- One chat request at a time, greedy, `enable_thinking=false`, 256 tokens: a question after a
  filler of the repository's documents of about 1k and 32k tokens. Prompt and decode tok/s are
  the reply's `prompt_per_second` and `predicted_per_second`.
- Builds of the branch at the dev profile (`opt-level = 1`, not the release build). One run
  each, load 9 to 42 at the starts (other agents' builds): to repeat with a release build on a
  quiet machine.
- Round A, 2026-12-13 11:51-12:00: Vulkan then CUDA on device 0, at ebb1810c less the flush
  behind the held experts (a build of the branch ran during the Vulkan run's 32k prompt).
- Round B, 12:30-12:41: at 29c602e2, Vulkan on device 0, Vulkan on 0 and 1 (by layers, the
  default there), CUDA on 0 and 1 with `--split layer`.

## What the loads planned

| | Vulkan, one card | CUDA, one card | Vulkan, two cards | CUDA, two cards by layers |
| --- | --- | --- | --- | --- |
| Steps | up to 8 rows (no `ExpertRowKernels`) | up to 512 rows, a prompt alone in steps of up to 32768 | up to 8 rows | up to 512 rows |
| K and V | every page in VRAM | every page near (VRAM), as the plan of near pages chose | every page in VRAM | – |
| Expert slots in VRAM | 4280 (41.8 %) | 3960 (38.7 %) | 10086 (98.5 %) | 9642 (94.2 %) |
| Step buffers | 20.3 MiB | 325.1 MiB | – | – |
| Price of a step at load | 1 to 4 rows 26.9 ms, 8 rows 41.0 ms | – | – | – |

The two-card loads put layers 0..22 on device 0 and 22..40 on device 1.

## Speed

| Run | Prompt 1063 tokens | Decode after it | Prompt 32686 tokens | Decode after it |
| --- | --- | --- | --- | --- |
| A: Vulkan, one card | 147.5 | 44.9 | 147.1 | 28.3 |
| A: CUDA, one card | 209.7 | 48.1 | 1047.8 | 40.7 |
| B: Vulkan, one card | 136.4 | 42.2 | 149.9 | 36.3 |
| B: Vulkan, two cards | 197.3 | 47.4 | 200.8 | 45.8 |
| B: CUDA, two cards by layers | 456.5 | 65.4 | 1033.8 | 60.4 |

tok/s.

- Decode on one card through Vulkan is 88 to 93 % of CUDA's at 1k and 70 to 89 % at 32k: round
  B's 36.3 at 32k against round A's 28.3 has the flush behind the held experts (they run while
  the host enqueues the next layer) and no build beside it; one run each does not tell the two
  apart. On two cards Vulkan decodes at 72 to 76 % of CUDA's split by layers: there the experts
  nearly all have a slot, so the handoff costs little and what is left is the kernels and the
  step's host time (8-row steps, a split at every layer, the residual between the cards through
  host pages).
- A prompt on Vulkan goes through the decode kernels eight rows a step, so its speed does not
  grow with its length (136 to 150 tok/s on one card, about 200 on two); CUDA's many-row steps
  read 32k at 1034 to 1048 tok/s. Vulkan's `ExpertRowKernels` would close most of that gap
  (item 4 of F2, not built).
- Every reply began "The capital of France is Paris." (one of CUDA's under a heading first) and
  went on with an essay on the city's history; replies part after a few dozen tokens, at the
  rounding of different kernels and of the CPU's share of the misses.

## Correctness

- `real_qwen4`'s `qwen4_35b_answers_on_vulkan_devices` (named
  `qwen4_35b_answers_on_one_vulkan_device` at first) on Vulkan0 (`--ram 14G --context 8192`):
  German and English answers on topic, the hash table's answer begins "A hash table ", every
  pick of an expert a hit or a miss; 124.8 s. At 29c602e2 on Vulkan0 and on Vulkan0 and 1 split
  by layers, 108.9 s for both, and on Vulkan1 (the RTX 3060) alone, 32.3 s.
- `real_qwen4`'s `qwen4_35b_drafts_with_its_block_on_one_vulkan_device`: the MTP block on
  Vulkan0, 1732 drafts verified and 642 accepted; the greedy reply with drafts parts from the
  one without at token 12 of 80, a near tie (0.196 nats below the best without drafts; two
  replies without drafts differ by up to 1.318 nats before it, where the CPU computes misses).
  228.7 s.
- The hash table's fourth token is a near tie in the reference (" uses" -0.73, " is" -1.23):
  Vulkan's replies went on with " is" in round A's build and with " stores" at 29c602e2, on
  one card and on two. Not looked into: where the CPU computes misses the replies of one server
  differ at near ties from request to request (the gaps of two replies without drafts differed
  by up to 1.318 nats in the MTP test above), and 29c602e2 holds the device twins to the bit
  (`experts_uploaded_for_a_step_change_nothing_on_vulkan`, 0.0).

## Prompts on the many-row expert kernels (#486, 2026-12-23)

The same model in Swift's IQ3_XXS (experts in IQ1_M to IQ3_S and Q4_K; UD-Q4_K_XL is not on the
machine any more), `--ram 12G --context 65536 --parallel 1 --drafters none`, greedy, 128 tokens after
each prompt, release builds. main is 10ca1253 (steps of 8 rows), the branch a9535e4c. One hold of
the quiet lock, in the order main, branch, main, branch, CUDA (branch), CUDA (main), 03:57-04:09,
load 3 to 8 at the starts. The tiers start from one kept expert profile.

RTX 4070 alone, tokens a second:

| | 4037 tokens, English | 16 864, English | 16 117, code | decode after them |
| --- | --- | --- | --- | --- |
| main, Vulkan | 273, 278 | 276, 275 | 273, 271 | 56.5, 56.4, 56.9; 58.1, 58.2, 56.3 |
| branch, Vulkan | 1650, 1622 | 1731, 1743 | 1874, 1847 | 51.1, 49.5, 50.7; 50.8, 50.6, 52.6 |
| CUDA | 1945, 1955 | 2062, 2149 | 2135, 2300 | 110, 98, 104; 112, 105, 106 |

- Prompts are read 6.0 to 6.9 times as fast as before, at 81 to 87 % of CUDA's rate. A prompt of 33 690
  tokens ran at 1779 against CUDA's 2280 (one run each, other work beside them).
- **The first tokens after a prompt are written about 12 % slower.** The 8-row steps moved a prompt's
  experts into VRAM while they read it (at 15 s for 4000 tokens); a pass brings each expert once,
  through transit, and leaves the tiers nearly as they were, so the reply's first tokens miss more:
  about 3300 of the 41 000 picks of 128 tokens. CUDA's passes do the same. The scratch of 512-row
  steps also takes 326 MiB, 360 of 7920 expert slots.
- Both cards split by layers: 4037 tokens at 1389 and 1761 against main's 216 and 233, decode 45.0
  and 46.4 against 47.8 and 44.7, both with 36 and 4 layers. The bounds are now those with the fastest
  wide step, as on CUDA; main has no wide step on Vulkan and goes by its decode step, and under load it
  took 32 and 8.
- **Q6_K**, whose experts fit a third in VRAM (3560 of 10 240, `--ram 16G`): 972 tokens a second for the
  16 864 tokens (load 9).
- **Without cooperative matrices** (`ARES_TEST_VULKAN_PLAIN=1`, the experts and the dense products on
  tiles in shared memory): 710 and 765 tokens a second for 4037 and 16 864 tokens (load 6 to 12).

**Loading.** The start phase takes 3.3 to 3.6 s with the driver's cache of compiled kernels, as before.
The first start on a machine compiles 132 kernels instead of 96: 30 to 67 s of compiler time over all
cores, 8.4 to 11 s for the phase. On two cards the first start also times the splits by layers, which
compiles the kernels for each: 68 s for the devices phase instead of 42.
