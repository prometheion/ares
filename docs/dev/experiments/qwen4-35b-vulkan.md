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
machine any more), `--ram 12G --context 65536 --parallel 1 --drafters none`, greedy, release builds,
RTX 4070 alone, driver 620.85. main is 0a586516 (steps of 8 rows), the branch 6ff0a5bb. One hold of
the quiet lock, 18:00-18:11, main and branch in turn, CUDA last, load 0 to 9 at the starts. Every
load starts from the same copy of an expert profile and of the engine's cache.

Prompts, then the decode of 128 tokens after each, tokens a second:

| | 4037 tokens, English | 16 864, English | 16 117, code | decode after them |
| --- | --- | --- | --- | --- |
| main, Vulkan | 251, 260 | 270, 274 | 271, 278 | 55.3, 53.9, 53.3; 54.7, 57.7, 53.7 |
| branch, Vulkan | 1385, 1593 | 1797, 1793 | 1850, 1881 | 61.5, 58.0, 58.9; 62.2, 58.2, 58.5 |
| CUDA (branch) | 1790 | 2064 | 2147 | 110, 99, 103 |

Replies of 384 tokens to a prompt of 670, read anew and then from the cache, three loads each:

| | after the prompt | from the cache | the device idle between batches |
| --- | --- | --- | --- |
| main, Vulkan | 59.3, 58.8, 58.0 | 60.0, 60.4, 60.3 | 3.1 to 3.8 ms a step |
| branch, Vulkan | 64.5, 65.2, 64.1 | 65.3, 65.5, 65.1 | 2.0 to 2.3 ms a step |

- Prompts are read 5.5 to 6.9 times as fast as before, at 77 to 89 % of CUDA's rate.
- **Decode is 8 to 10 % faster, by a fault that was found on the way.** The first builds of the
  branch wrote 8 to 12 % slower than main, also with steps of 8 rows, the same slots and the same
  misses. The cause was not the wide steps: the launch of an exact weight kernel
  (`matvec_exact`, 240 a decode step) looked its rows up in the list of all shaders and made the
  kernel's name anew for each entry it passed. main passed about 430 entries, the branch, with the
  many-row kernels in front, 710: some 170 000 strings a step. The rows are now kept beside the
  pipelines. Ruled out before by measurement: the feature `shaderBufferInt64Atomics` switched on at
  the device, and one pipeline more. The device thread's samples (`nsys`) showed it.
- **What the wide steps cost a reply**: the scratch of 512 rows takes 326 MiB, 360 of 7920 expert
  slots, as on CUDA. A reply of 384 tokens from the cache missed 511 to 541 experts instead of 396
  to 406, about one more in three steps.
- Prompts on both cards, of Q6_K and on the tiles in shared memory were measured on earlier builds
  (a9535e4c and before):
  - Both cards split by layers: 4037 tokens at 1389 and 1761 against main's 216 and 233, both with
    36 and 4 layers. The bounds are now those with the fastest wide step, as on CUDA; main has no
    wide step on Vulkan and goes by its decode step, and under load it took 32 and 8.
  - **Q6_K**, whose experts fit a third in VRAM (3560 of 10 240, `--ram 16G`): 972 tokens a second
    for the 16 864 tokens (load 9).
  - **Without cooperative matrices** (`ARES_TEST_VULKAN_PLAIN=1`, the experts and the dense products
    on tiles in shared memory): 710 and 765 tokens a second for 4037 and 16 864 tokens (load 6 to
    12).

**Loading.** With the driver's cache of compiled kernels the start phase takes 3.8 to 3.9 s against
main's 3.8 to 4.1; pricing the steps takes 1.2 s instead of 0.3, since it times the wide steps too.
The first start on a machine compiles 128 kernels instead of 92: 30 s of compiler time over all
cores instead of 3, and 7.9 to 8.7 s for the phase instead of 5.7 to 6.2. On two cards the first
start also times the splits by layers, which compiles the kernels for each: 68 s for the devices
phase instead of 42.

### With the MTP block, on two cards and beside other requests

A second hold the same day, 23:29-23:42, load 3 to 9, main (c90a87be) and the branch (33fc7de0) in
turn, the same model and options but for what is named.

With the model's MTP block (`--drafters mtp`) on the RTX 4070: the prompt of 16 864 tokens, a reply of
256, then a follow-up turn of 35 new tokens on top of the cache and its reply, two loads each.

| | prompt | reply | reply of the follow-up | drafts accepted |
| --- | --- | --- | --- | --- |
| main, Vulkan | 260, 260 | 74.4, 79.7 | 81.3, 84.8 | 70 to 79 % |
| branch, Vulkan | 1480, 1543 | 79.3, 79.5 | 80.8, 80.1 | 66 to 74 % |

- The block follows a prompt in launches of 64 rows, on a wide state of its own, where main's took
  eight. Its replies are 3 % faster and those of the follow-up 3 % slower in the mean, no difference
  that two loads can show: the texts part, and with them the drafts that are accepted.
- Left to the default, a first load weighs the block as on CUDA (359 s at a load of 45) and kept it.

Replies of 384 tokens without a drafter, after a prompt of 670 and again from the cache (256 tokens
on the tiles and for Q6_K):

| | main | branch |
| --- | --- | --- |
| both cards, split by layers, two loads | 49.7, 46.0; 46.2, 44.2 | 50.9, 47.8; 53.1, 48.9 |
| RTX 4070, without cooperative matrices, one load | 56.5, 62.2 | 64.5, 65.0 |
| RTX 4070, Q6_K, one load | 35.9, 43.2 | 33.6, 46.8 |

Three requests at once (`--parallel 4`, the block on), one load each: a reply of 500 tokens, a prompt
of 4035 two seconds later, a short question two seconds after that. Then the prompt of 16 861 alone
and a short question two seconds into it. Seconds until each was done:

| | reply of 500 | prompt of 4035, 128 tokens | short question | prompt of 16 861, 128 tokens | question beside it |
| --- | --- | --- | --- | --- | --- |
| main, Vulkan | 16.9 | 22.7 | 7.8 | 66.9 | 5.8 |
| branch, Vulkan | 10.9 | 9.2 | 7.8 | 13.8 | 8.9 |

The question beside the long prompt ends three seconds later than on main: it writes at 18 tokens a
second instead of 33 between the pieces of a pass, whose loan has taken expert slots.
