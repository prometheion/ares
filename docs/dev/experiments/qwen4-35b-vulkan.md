# Qwen4-35B-A3B through Vulkan (chunk F2)

The 35B on one card through `--backend vulkan`, against the same card through CUDA: what the
server's load plans, how fast it reads a prompt and answers, and whether the answers hold.

## The setup

- Qwen4-35B-A3B UD-Q4_K_XL (two parts, 33.8 GiB), the server on device 0 (RTX 4070, NVIDIA
  615.78; Vulkan0 and CUDA 0 are the same card), `--ram 14G --context 40960`, no drafter, the
  expert profile of earlier runs (the tiers filled from it at load).
- One chat request at a time, greedy, `enable_thinking=false`, 256 tokens: a question after a
  filler of the repository's documents of about 1k and 32k tokens. Prompt and decode tok/s are
  the reply's `prompt_per_second` and `predicted_per_second`.
- A build of the branch at the dev profile (`opt-level = 1`, not the release build), Vulkan
  before CUDA, 2026-12-13 11:51-12:00, load 9 to 42 at the starts (other agents' builds; a
  build of the branch ran during the Vulkan run's 32k prompt). One run each: to repeat with a
  release build on a quiet machine.
- The Vulkan run's build had the split handoff of 71d7b73d and the load of ebb1810c, but not
  the flush behind the held experts that ebb1810c added.

## What the loads planned

| | Vulkan | CUDA |
| --- | --- | --- |
| Steps | up to 8 rows (no `ExpertRowKernels`) | up to 512 rows, a prompt alone in steps of up to 32768 |
| K and V | every page in VRAM, 480.9 MiB with the indexer's keys | 480.9 MiB: every page near (VRAM), as the plan of near pages chose |
| Expert slots in VRAM | 4280 (41.8 %) | 3960 (38.7 %) |
| Step buffers | 20.3 MiB | 325.1 MiB |
| Price of a step at load | 1 to 4 rows 26.9 ms, 8 rows 41.0 ms | – |

## Speed

| Prompt | Vulkan prompt tok/s | CUDA prompt tok/s | Vulkan decode tok/s | CUDA decode tok/s |
| --- | --- | --- | --- | --- |
| 1063 tokens | 147.5 | 209.7 | 44.9 | 48.1 |
| 32686 tokens | 147.1 | 1047.8 | 28.3 | 40.7 |

- Decode on Vulkan is 93 % of CUDA's at 1k and 70 % at 32k: the step's attention over 32k cells
  costs more on Vulkan's kernels; the experts' handoff is the same at both lengths.
- A prompt on Vulkan goes through the decode kernels eight rows a step, so its speed does not
  grow with its length (147 tok/s at 1k and 32k); CUDA's many-row steps read 32k at 1048
  tok/s. Vulkan's `ExpertRowKernels` would close most of that gap (item 4 of F2, not built).
- Every reply began "The capital of France is Paris." and went on with an essay on the city's
  history; the replies of the two backends part after a few dozen tokens, at the rounding of
  different kernels.

## Correctness

- `real_qwen4`'s `qwen4_35b_answers_on_vulkan_devices` (then named `qwen4_35b_answers_on_one_vulkan_device`) on Vulkan0 (`--ram 14G --context
  8192`): German and English answers on topic, the hash table's answer begins as the CPU
  reference's ("A hash table is a data structure that stores key-value pairs by using a hash
  function"), every pick of an expert a hit or a miss. 124.8 s.
- `real_qwen4`'s `qwen4_35b_drafts_with_its_block_on_one_vulkan_device`: the MTP block on
  Vulkan0, 1732 drafts verified and 642 accepted; the greedy reply with drafts parts from the
  one without at token 12 of 80, a near tie (0.196 nats below the best without drafts; two
  replies without drafts differ by up to 1.318 nats before it, where the CPU computes misses).
  228.7 s.
