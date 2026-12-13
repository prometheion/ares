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
