# Pauses of long prompts on Vulkan, and what a load measures (#533)

Measured 2026-12-24 on the RTX 4070 (PCIe 4.0 x16) and the RTX 3060 (PCIe 3.0 x4), NVIDIA 620.85.02,
through the server (`ares`) unless a line says otherwise, greedy, thinking off. "Exclusive" is a hold
with no build and no other GPU job beside; "shared" has other lanes' builds beside, at the load
given. No card of AMD's or Intel's has run any of it.

## The pauses are NVIDIA's driver

[`vulkan-cards.md`](vulkan-cards.md#one-card) found that about half of the prompts of 3900 tokens
stopped once for 0.1 to 4.7 s. Again with the 27B UD-IQ2_XXS on the RTX 4070, no drafter, five prompts a load,
exclusive, load 4 falling to 1.5:

| | Prompt of 3900 tokens, s |
| --- | --- |
| Vulkan, `--step-profile 1` | 9.26, 5.48, 5.49, 8.39, 8.17 |
| Vulkan | 7.01, 7.67, 5.49, 5.47, 8.35 |
| Vulkan, `--step-profile 1` | 7.77, 6.22, 8.75, 5.50, 5.50 |
| CUDA | 3.39, 3.44, 3.43, 3.43, 3.44 |

**Where the time goes.** In the kernels on the card. A step of 512 rows of the first prompt took 691 ms, then
866, 1824 and 2201 ms, all of it commands on the device, with 1.3 ms between its batches. And only
some kernels were slower, 3.5 to 4 times, while the others in the same step ran as ever:

| ms in one step of 512 rows | usual | two slow steps |
| --- | --- | --- |
| `mm_h_iq2_xxs`, 100 launches | 233 | 817, 656 |
| `mm_h_iq1_s`, 76 launches | 192 | 236, 765 |
| `mm_h_iq3_xxs`, 26 launches | 38 | 37, 154 |
| `layer_swiglu_f16`, 64 launches | 18 | 18, 18 |

Which kernels they are changes from stretch to stretch. While the card works, a thread of the driver
(`[vkrt] Analysis`) uses up to a whole core, and at times another (`[vkps] Update`) wakes; the driver's
library names a "vkpgoContext" beside them (profile-guided optimization).

**Without a model.** `vk_steady_bench` runs the tile kernels of a few weight types back to back and
nothing else. Every pipeline that stays busy becomes slow once, 4, 10, 15 or 20 s after the start or later, for
1.2 to 1.5 s, and is up to 2.5 % faster afterwards for as long as the process lives (512 rows by a
matrix of 17408 x 5120, ms a launch):

| | before | in the slow stretch | after |
| --- | --- | --- | --- |
| IQ2_XXS | 1.76 | 7.52 to 7.60 | 1.72 |
| IQ1_S | 1.64 | 7.34 to 7.42 | 1.62 |
| IQ2_S | 1.75 | 7.76 to 7.91 | 1.74 |

So the driver runs a busy pipeline in a form that counts what it does, then replaces it by one compiled with
the counts. That reading of the last step is an inference from the names and the times; NVIDIA documents nothing of it. A
C program of one pipeline, one buffer and no Ares code shows the same with the same shader, and not with a simple loop
of multiplications.

**What was ruled out:**

| Suspect | How |
| --- | --- |
| Clocks, power state | NVML every 10 ms: 2.58 to 2.79 GHz, memory at 10.5 GHz, P0, 190 to 200 W in the slow steps as in the others |
| The host's waits, submissions | the step profile: 67 submissions take 1.4 ms, 1.3 ms between the batches |
| Compiling at first use | the pipelines were made at load; a slow stretch comes in the fourth and fifth prompt too |
| Memory moved, the prompt cache's checkpoints | the bench has neither |
| Another program on the card | none but the compositor, idle; some kernels of a step are not slowed at all |
| Something of both backends | CUDA is steady in the same hold |

**What stops it.** Tried in the bench and the C program, 25 to 30 s a run:

| | Slow stretch |
| --- | --- |
| `VK_PIPELINE_CREATE_DISABLE_OPTIMIZATION_BIT` | yes |
| Capturing the compiler's statistics | yes |
| `VK_NV_device_diagnostics_config` (debug information; error reporting) | yes |
| A pipeline cache of one's own | yes |
| A pipeline from its binary (`VK_KHR_pipeline_binary`) | yes |
| A shader object (`VK_EXT_shader_object`) in place of the pipeline | no |

**That it is all of it** shows the 27B with one binary and every kernel made as a pipeline or as a shader
object in turn, six loads each of three prompts, exclusive, load 3.2 falling to 1.0:

| | pipelines (what Ares does) | shader objects (a trial) |
| --- | --- | --- |
| Prompts with a pause | 5 of 18 (5.88 to 8.76 s) | 0 of 18 |
| The others, s | 5.41 to 5.54 | 5.42 to 5.47 |
| Reply of 60 tokens, tok/s | 43.5 to 48.1 | 48.1 to 48.4 |

The four first loads of the pipelines had no pause within their 25 s and the last two had five. When the
driver begins was not found out, nor why earlier runs beside heavy builds had none; the bench met it at a load of
14 as well.

**Not built.** Shader objects would be a second way to make and bind every kernel, for one driver, and
the NVIDIA cards from Turing on run through CUDA. So prompts on NVIDIA's Vulkan driver still
pause ([`vulkan.md`](../architecture/vulkan.md#nvidias-driver-profiles-running-pipelines)).

## The choice of the weight layouts

Two loads of the 27B UD-Q4_K_S over both cards left 144 and 196 matrices of the RTX 4070 in the file's
layout. The driver's profile is not the main cause: with shader objects the choice varied as much
(118 to 124 on the RTX 4070 but 43 to 120 on the RTX 3060, exclusive). Three things were:

- **The time of a probe held the host's.** The start's stamp goes out in a submission of its own on Vulkan,
  and the card waited while the host recorded and submitted the 8 launches behind it, about 400 us of work.
  The same shape measured 53 to 61 us from load to load.
  Now launches that do not count run ahead of the stamp.
- **All runs of a shape came at one moment.** Now the shapes are timed in passes until two times agree.
- **A tie that noise decided.** The table of the device layout's kernels took the fastest at 8 rows,
  where `r8f` and `r16f` are a few percent apart, and `r16f` is 9 to 14 % slower at one row: such a load
  gave the file's layout to 227 matrices. It now has CUDA's rule (within 5 %, the narrowest).

Tried and taken back: the limit of 2 %, up to which the device layout counts as not slower, in the widest gap
between the shapes from 1 to 3 %. With a tensor split on CUDA many shapes lie there, the gap itself moved, and
57 to 129 matrices were in the file's layout for main's 48 to 57.

The device layout's time over the file's at one row, on the RTX 4070:

| | before, 8 loads, shared | now, 6 loads, exclusive |
| --- | --- | --- |
| IQ4_XS 10240 x 5120 | 0.97 to 1.13 | 0.974 to 0.976 |
| IQ4_XS 12288 x 5120 | 1.01 to 1.13 | 1.122 to 1.125 |
| IQ4_XS 17408 x 5120 | 0.95 to 1.08 | 0.987 to 0.990 |
| Q6_K 5120 x 6144 | 0.88 to 1.02 | 0.927 to 0.931 |

Main and the branch in turn, six loads each, the MTP block as the drafter, exclusive, load 2 to 3, 19:02 to 19:10
(the 27B UD-Q4_K_S, split by layers on Vulkan and by tensor on CUDA):

| | Vulkan, main | Vulkan, the branch | CUDA, main | CUDA, the branch |
| --- | --- | --- | --- | --- |
| Matrices in the file's layout, RTX 4070 | 53, 54, 116, 154, 164, 184 | 116, 117, 129, 129, 131, 141 | 48 to 79 | 70 to 78 |
| The same, RTX 3060 | 74 to 80 | 74 to 80 | 29 to 35 | 27 to 48 |
| Weight products of a decode step as measured, ms, RTX 4070 | 21.8 to 22.9 | 20.4 to 20.9 | 19.0 to 19.1 | 18.9 to 19.0 |

What still changes are matrices at the limit of 2 %, whose layouts are about as fast.

## The price of a step

The table the drafts are chosen from was wrong in two ways:

- **Clocks.** While the weights come from the drive the cards fall to 210 to 300 MHz (memory at 405 or 810 MHz)
  and need about a second of work to come up. The steps of one row, measured first, took 51 to 64 ms in
  7 of 20 loads, for 41 to 42.
- **A cold shader cache** (the point left from #143, in #42). The 27B with a draft block on the RTX 4070, `__GL_SHADER_DISK_CACHE_PATH`
  an empty folder: 4 to 8 rows were priced at 47 to 63 ms, and at 24 to 32 with the cache filled, though
  each size ran twice. With the MTP block over two cards and no cache on disk it was 70 to 155 ms for 2 to 8 rows, and
  42 to 47 is right. The second run of a size is still slow: the driver seems to improve a kernel's code after it
  has handed it out.

Now the longest step runs first (and once more where its rows would cost more than the next size's), and the short
ones in passes until two times agree. ms by rows, shared:

| | 1 | 4 | 8 | 16 | 64 | 512 |
| --- | --- | --- | --- | --- | --- | --- |
| One card, cache filled, main | 20.4 to 20.7 | 23.7 to 24.5 | 31.7 to 32.0 | 81.5 to 82.1 | 95 to 97 | 623 to 633 |
| One card, cache empty, main | 20.7, 20.8 | 47.1, 49.9 | 53.9, 62.9 | 85.2, 90.2 | 94.8 | 625 |
| One card, cache filled, the branch | 21.0, 21.1 | 24.3 | 30.8, 30.9 | 81.7, 81.8 | 94.9, 95.1 | 630 |
| One card, cache empty, the branch | 21.0 | 24.2, 24.3 | 30.6, 30.7 | 81.7, 82.4 | 94.6, 95.1 | 874, 899 |
| Two cards with drafts, no cache on disk, 7 loads, main | 41.2 to 62.7 | 80 to 100 | 80 to 155 | 80 to 166 | 101 to 191 | 467 to 485 |
| Two cards with drafts, no cache on disk, 7 loads, the branch | 41.6 to 41.8 | 43.4 to 43.6 | 46.6 to 46.9 | 72.8 to 75.2 | 98 to 99 | 465 to 469 |

(The branch without a cache ran before the rule of the second run on one card, and with a second run in every load on two.)
The 35B IQ3_XXS on one card with an empty cache: one row 104 ms on main and 16 on the branch, with a filled one 16.5 and 15.1.
The measurement takes as long as before in the loads without a cache (8.8 to 10.3 s of main's load with drafts, 8.7 to 10.7 of the branch's,
most of it compiling).

## Speed and load times

The same hold, two loads each with the client of [`vulkan-cards.md`](vulkan-cards.md), 24 576 tokens of context, two slots, and
before it another of three loads each (18:17 to 18:24, an earlier state of the branch, in brackets):

| | Vulkan, main | Vulkan, the branch | CUDA, main | CUDA, the branch |
| --- | --- | --- | --- | --- |
| Prompt of 3906 tokens, s | 5.04, 5.71 (4.68 to 4.96) | 4.63, 10.44 (4.60, 4.71, 8.47) | 3.19, 3.22 (3.22 to 3.24) | 3.23, 3.23 (3.21 to 3.22) |
| Its reply, tok/s | 37.9, 35.5 (38.3 to 41.0) | 38.8, 43.0 (40.0 to 43.5) | 70.0, 72.2 (72.0 to 74.0) | 69.2, 70.0 (70.8 to 72.2) |
| The reply behind the cache, tok/s | 48.8, 40.9 (57.8 to 62.0) | 58.0, 56.8 (53.8 to 58.9) | 96.0, 93.4 (96.9 to 109.1) | 102.2, 106.6 (96.1 to 101.3) |
| Two at once, tok/s together | 68.4, 74.4 (71.6 to 75.6) | 81.4, 81.9 (72.5 to 84.5) | 126.2, 125.1 (128.0 to 130.7) | 124.9, 128.4 (119.5 to 129.2) |
| One alone, tok/s | 101.5, 111.1 (98.6 to 122.2) | 123.5, 123.0 (97.6 to 123.3) | 187.6, 188.1 (186.7 to 187.4) | 186.3, 186.5 (186.7 to 188.2) |
| Weights and engine ready, s, 6 loads | 8.6 to 8.8 | 8.9 to 9.9 | 9.2 to 9.3 | 9.5 |

The prompts of 8.47 and 10.44 s are the driver's pause. Replies differ by how many drafts are
right, which the text decides; on CUDA nothing changed beyond that. The load takes 0.3 s longer on CUDA and 0.3 to 1.1 s on Vulkan,
for the second pass over the shapes and the steps measured again.
