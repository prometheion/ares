# Vulkan kernel measurements (2026-11-11 to 2026-12-07)

The per-GPU measurements of the Vulkan backend, moved verbatim from
[`architecture/vulkan.md`](../architecture/vulkan.md), which keeps the rules, the
invariants and the design reasons. Each section is a dated record. "Above" and "below" in
the text refer to the architecture page as it was then. The mixture models' kernels against
CUDA's: [`vulkan-mixture-kernels.md`](vulkan-mixture-kernels.md); where a step goes:
[`vulkan-step.md`](vulkan-step.md).

The device layouts, the mesh's peer route and sums, and the NVIDIA-only paths of these records were
removed on 2027-01-01 (#42, [`studies/vulkan-cut.md`](../studies/vulkan-cut.md)); their numbers stay
as history.

## Batches and submissions (#134, #255)

On the RTX 4070 the device's wait for the host inside a decode
step of the 27B fell from 0.35 to 0.15 ms, measured with the profile on and
an earlier rule that restarted at 16 whenever the device had caught up,
[`vulkan-step.md`](vulkan-step.md) (#134).

Batches of at most 16 commands until a batch of the run under way is measured (review 1 of #255; `tests/gpu.rs`, 128 copies of 64 MiB after light fills): 8
batches on the RTX 4070 and 3060, 4 without the rule. That costs a few submissions a run
(2000 small launches: 13 and 16 batches where the growth alone gives 11). A fast device's
batches keep their sizes otherwise (`tests/gpu.rs`:
48 copies of 256 MiB in 2 batches as usual, one a batch under a budget of 1 ms, on the RTX
4070, the RTX 3060 and the Arrow Lake iGPU).

## Memory locked for the device on RADV (#182)

After a long sequence had locked about a GiB of checkpoints, a step of one row on an RX 9070 XT spent 100 ms of the
host in its ten submissions, until a restart (read from the sources of
Mesa and Linux and the tester's profile; the RTX 4070's driver shows no
such cost).

## The Q4_K decode kernel and the device layout (2026-11-11)

- Its Q4_K kernel is not a port of the CUDA baseline but already restructured
  (a warp reads one block with consecutive weight and activation loads, a
  workgroup computes four output rows): 17408 x 5120 with one activation row
  takes 0.14 ms on the RTX 4070 (363 GB/s of weights) and 0.26 ms on the RTX
  3060 (194 GB/s). The straight port of the CUDA baseline's layout measures
  69 and 30 GB/s on Vulkan, which points at that layout, not at the backend,
  as what holds the CUDA baseline back.

Measured 2026-11-11, a pass over all weights of
Qwen3.8-27B on the two cards (split 0.625 / 0.375), device layout against
file layout: one row 21.9 against 21.6 ms, eight rows 24.0 against 40.7,
sixteen 33.6 against 96.8, sixty-four 68.1 against 102.4. CUDA's device
layout took 23.4, 25.4, 31.0 and 69.7 ms for the same passes (before its
few-row kernels). At 1024
rows a Q4_K matrix runs at 88.5 / 39.9 TOPS on the RTX 4070 / RTX 3060
and Q6_K at 75.5 / 34.3 *(measured by the agent that built the kernels;
CUDA: 88.8 / 39.3 and 74.5)*.

## Prompts without cooperative matrices (#216, 2026-12-07)

On the Arrow Lake iGPU of the test machine (Mesa's ANV)
the probe took 210 ms at the engine's required 32, where the compiler
spilled the 8 x 4 sums, and 19 ms at the 8 it picks, with none spilled.

On the RTX 4070 / 3060 the probe took 0.068 /
0.19 ms on the tensor cores and 0.33 / 0.72 ms on the port's tiles (6.6 /
3.0 TFLOPS), so the tensor cores serve there; with
`ARES_TEST_VULKAN_PLAIN=1` (the test binaries and the server take it) the
tiles serve and the tests of the prefill and of the model run them. Two
changes to the port's loop, each measured on the iGPU and on the test
machine's RTX 5060 Ti with its matrices hidden, best of three, alternating
(2026-12-07): the words of two pairs of K of a row read together, and the
next step's data loaded after the products, not before them (which frees
the registers it held during them). The probe with f32 / f16 sums went
from 19.3 / 21.3 to 10.7 / 13.6 ms on the iGPU (200 GFLOPS) and from
0.258 / 0.274 to 0.270 / 0.197 ms on the RTX 5060 Ti, where f16 sums then
serve; the order of the loads alone was 11.9 against 10.7 ms on the iGPU
and 0.268 against 0.270 on the RTX.

## Attention against CUDA (2026-11-12)

Measured 2026-11-12 on the shape of Qwen3.8-27B (head size 256, 4 KV heads
of 6 query heads), one attention layer, the best of two runs, Vulkan next
to CUDA on the same card, `ARES_LIBCUDA` from the p2p bench:

| case (per layer) | RTX 4070 Vulkan us | RTX 4070 CUDA us | ratio | RTX 3060 Vulkan us | RTX 3060 CUDA us | ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| f16/f16 1 rows over 1024 | 27 | 20 | 1.36 | 41 | 47 | 0.87 |
| f16/f16 8 rows over 1024 | 62 | 34 | 1.84 | 121 | 109 | 1.11 |
| f16/f16 64 rows over 1024 | 229 | 174 | 1.32 | 611 | 335 | 1.82 |
| f16/f16 1 rows over 32768 | 358 | 307 | 1.16 | 494 | 526 | 0.94 |
| f16/f16 8 rows over 32768 | 943 | 415 | 2.27 | 2,336 | 818 | 2.86 |
| f16/f16 64 rows over 32768 | 7,023 | 3,229 | 2.17 | 16,779 | 6,101 | 2.75 |
| f16/f16 1 rows over 262144 | 2,568 | 2,267 | 1.13 | 3,504 | 3,957 | 0.89 |
| f16/f16 8 rows over 262144 | 7,928 | 2,728 | 2.91 | 18,885 | 5,822 | 3.24 |
| f16/f16 64 rows over 262144 | 58,219 | 24,983 | 2.33 | 137,887 | 47,610 | 2.90 |
| f16/f16 list of 2051 over 32768 | 38 | 32 | 1.19 | 76 | 92 | 0.83 |
| q8/q8 1 rows over 1024 | 55 | 28 | 2.01 | 83 | 49 | 1.68 |
| q8/q8 8 rows over 1024 | 108 | 40 | 2.74 | 226 | 115 | 1.97 |
| q8/q8 64 rows over 1024 | 361 | 206 | 1.75 | 1,048 | 382 | 2.75 |
| q8/q8 1 rows over 32768 | 493 | 217 | 2.27 | 888 | 480 | 1.85 |
| q8/q8 8 rows over 32768 | 1,776 | 382 | 4.65 | 4,175 | 782 | 5.34 |
| q8/q8 64 rows over 32768 | 45,696 | 3,378 | 13.53 | 32,521 | 6,335 | 5.13 |
| q8/q8 1 rows over 262144 | 3,463 | 1,376 | 2.52 | 6,688 | 3,552 | 1.88 |
| q8/q8 8 rows over 262144 | 15,954 | 2,447 | 6.52 | 32,716 | 5,396 | 6.06 |
| q8/q8 64 rows over 262144 | 103,061 | 25,989 | 3.97 | 260,029 | 49,401 | 5.26 |
| q8/q8 list of 2051 over 32768 | 71 | 39 | 1.81 | 147 | 72 | 2.06 |
| q4/q4 1 rows over 1024 | 60 | 46 | 1.29 | 78 | 74 | 1.05 |
| q4/q4 8 rows over 1024 | 106 | 41 | 2.55 | 200 | 105 | 1.90 |
| q4/q4 64 rows over 1024 | 375 | 210 | 1.79 | 860 | 391 | 2.20 |
| q4/q4 1 rows over 32768 | 426 | 196 | 2.17 | 818 | 445 | 1.84 |
| q4/q4 8 rows over 32768 | 1,655 | 411 | 4.03 | 4,146 | 934 | 4.44 |
| q4/q4 64 rows over 32768 | 12,787 | 4,208 | 3.04 | 31,231 | 7,988 | 3.91 |
| q4/q4 1 rows over 262144 | 3,056 | 930 | 3.29 | 6,193 | 2,587 | 2.39 |
| q4/q4 8 rows over 262144 | 12,978 | 2,701 | 4.80 | 33,379 | 6,082 | 5.49 |
| q4/q4 64 rows over 262144 | 102,631 | 33,304 | 3.08 | 251,630 | 63,071 | 3.99 |
| q4/q4 list of 2051 over 32768 | 80 | 61 | 1.30 | 137 | 117 | 1.17 |

Where Vulkan is behind and what bounds it. With one row of `f16` over
32768 or more cells it is within 16 % of CUDA on the RTX 4070 (418 GB/s of
the card's 504 over 262144 cells) and 6 to 11 % faster on the RTX 3060:
memory bound. With one row of `q8` or `q4` it takes 1.05 to 3.3 times as
long on both cards: each invocation walks the row of its own cell through
2-byte loads (the groups of the formats are 2-byte aligned) and unpacks the
bit planes into `f32` before the products, so the kernel is bound by
instructions and not by memory (165 and 99 GB/s on the RTX 4070 against
CUDA's 413 and 321 for one row over 262144 cells). Windows of 8 and 64
rows take 1.1 to 6.5 times as long, mostly 2 to 5: an item holds 16
vectors, two rows of six heads, so a window of 8 rows is four items per KV
head that each read every cell (CUDA: one item of 48 vectors on tensor
cores), and 64 rows read them 32 times. A kernel for wide windows on the
cooperative matrices that the weight kernels already use is not built.
A list of 2051 cells takes 0.83 to 2.1 times as long as CUDA's.
One entry stands out: `q8`, 64 rows over 32768 cells, on the RTX 4070 takes
45.7 ms in both runs of the whole table, 13.5 times CUDA's. Alone in a
process it takes 12.6 ms (3.7 times CUDA's) with a planner target of 78, 121
or 138 workgroups, as it did in four earlier runs of the whole table, so it
is not the plan; it depends on what ran before or where the pools lie, and
the cause is not found.

## The far pool's near-page price (chunk I)

The RTX 4070
on Vulkan keeps host memory it has read in its L2 of 36 MiB (four copies of the same 2 MiB from
page-locked RAM ran at 73 GB/s, of 64 MiB at 25 GB/s, the link's rate), where CUDA's mapped
memory is read over the link every time; a step reads its far cells once, and the weights it
reads after them leave none in the cache. For Qwen4-35B-A3B (K and V in `q8`) the 4070 measures
a far cell 107.6 ns more per layer and an expert's upload (2 MiB) 87 us on Vulkan, 63.6 ns and
87 us on CUDA (14.3 ns and 28 us on Vulkan with the caches holding the host memory); at 128k
tokens the plan on Vulkan keeps the first 913 of 1028 pages in VRAM. A prompt of 104953 tokens
at 128k with 711 pages near (a load before the untimed launch was added) read its far pages and
answered (131 tokens a second for the prompt, 36.7 for 64 tokens after it).

## The cooperative-matrix gate and device faults (#440, #441, 2026-12-20)

Measured on the RTX 4070 and the RTX 3060 (driver 620.85.02, `VkDriverId` 4) with the gate of
[`architecture/vulkan.md`](../architecture/vulkan.md#cooperative-matrices-which-drivers)
and `VK_EXT_device_fault` on. No AMD or Intel device was at hand, so the table's other rows are
checked by host tests only.

**The check at load** (`ARES_TEST_VULKAN_CHECK_MATRICES=1` makes the trusted NVIDIA cards run it;
`crates/vulkan/tests/matrices.rs`). One problem of 160 outputs, 1024 inputs and 80 rows, the
same numbers on every device, run on each path and compared with a host sum in f64. The result
is the largest share of the limit any value or the rms of a path used (1.0 is the limit):

| path | worst, RTX 4070 | worst, RTX 3060 | limit (element, rms) |
| --- | --- | --- | --- |
| f16 products (`mm_f`, f32 sums, and `mm_h`, f16 sums flushed every 64) | 0.289 | 0.289 | 1/64 and 1/512 (exact), 1/16 and 1/128 (flushed) |
| int8 (`mm_q4_K`) | 0.0007 | 0.0007 | 1/1024 and 1/4096 |

Both cards give the same number to the last digit, so it is the rounding of the operands to f16,
not noise of the device. The plan wanted at most 0.25 for a trusted card; 0.289 left a margin of
3.5 against the limit, which stays as written, and the test's bound is 0.5. A wrong path (a
matrix element order, a lost accumulator) is many times its limit. The probe that picks the
family ran as before: the matrices won it on both cards (RTX 4070 0.074 ms against 0.270 ms
for the tiles, RTX 3060 1.30 against 3.78 ms).

**A real load** of the 27B (UD-IQ2_XXS, `--backend vulkan --devices 0 --kv q6`, no drafters) with
the check on prints "cooperative matrices checked at load against the host: f16 at 29 % of the
limit, int8 at 0 % of the limit" and gives the same temperature-0 answer as without it, with
the same kernels and the same family.

**A B A B** (A is d17d7940, B is this branch; one server a session on the RTX 4070 alone, `--ram
10G`, a fresh cache, nothing else of ours on the card; the prompt a single request of the size):

| session | 2048 rows (rows/s) | 8192 rows (rows/s) | 32768 rows (rows/s) | loaded after | unload |
| --- | --- | --- | --- | --- | --- |
| A1 | 624.4 | 645.6 | 356.2 | 22.6 s | 5.7 s |
| B1 | 637.9 | 648.5 | 367.2 | 15.1 s | 16.5 s |
| A2 | 720.0 | 411.6 | 291.1 | 12.2 s | 12.0 s |
| B2 | 676.9 | 400.7 | 293.1 | 4.7 s | 13.2 s |
| B with the check on (C1) | 725.0 | 393.5 | 293.7 | 12.5 s | 11.8 s |

The second pair ran slower than the first at 8192 and 32768 rows on the same binary (A: 645.6
and 356.2 against 411.6 and 291.1), so the pairs differ by more than the two binaries do. A
second run of eight sessions in one hold (A B B A A B B A, so that each binary is first and
second equally often; per session one warm request of 2048 rows, then three of 2048 and 8192,
and one of 32768; rows a second, the load at 1 and the host idle):

| session | warm 2048 | 2048 (best of 3) | 8192 (best of 3) | 32768 |
| --- | --- | --- | --- | --- |
| A R1 | 691 | 716 | 637 | 283 |
| B R2 | 701 | 488 | 471 | 303 |
| B R3 | 708 | 677 | 624 | 354 |
| A R4 | 709 | 741 | 654 | 366 |
| A R5 | 665 | 667 | 621 | 351 |
| B R6 | 653 | 733 | 649 | 280 |
| B R7 | 686 | 666 | 649 | 331 |
| mean A, mean B | 688, 687 | 708, 641 | 637, 598 | 334, 317 |

The cards run at their power cap (`clocks_event_reasons` 0x4 on the RTX 4070 at 199 W), and a
session's speed moves with it: A alone parts from 283 to 366 at 32768 rows, a whole session
(B R2) ran at two thirds of the others, and the first request of 2048 rows after the warm one
ran at half speed in every session. That is more than the 2 % this comparison was to resolve, so
it does not show B equal to A within 2 %, and it shows no step to B's disadvantage: the warm
request (the same condition in every session) is 688 and 687 rows a second, the load's probe of
the matrix kernel (1024 x 4096 by 256 rows) is 0.064 ms on the tensor cores and 0.238 ms in
shared memory in every session of A and B (0.068 and 0.252 in B1 only), and without B R2 the
means of B are 692 (2048), 641 (8192) and 322 (32768) against A's 708, 637 and 334. The device
and the products lines of the log differ only in the version, the gate text and "device faults
reported (VK_EXT_device_fault)"; the temperature-0 answers of all sessions are identical.
Decode with `--drafters none` and short prompts, which the gate does not touch, ran at 44.2 and
47.0 tokens a second in A1 and A2 and 49.3 and 49.0 in B1 and B2 (the second session of a hold
is the faster, in every pair). The VRAM in use after the load: 8750 and 8754 MiB (A1, B1), 8682
and 8669 MiB (A2, B2).

**What a healthy device says to `vkGetDeviceFaultInfoEXT`:** the first version of this lane asked
both cards, and NVIDIA's driver answered `ERROR_UNKNOWN`. That call is invalid on a device that
is not lost (VUID-vkGetDeviceFaultInfoEXT-device-07336), so the answer is the driver refusing a
bad call, not a "no fault" reply, and what another driver does is undefined. The question is now
private to the device and asked only after `ERROR_DEVICE_LOST`; the GPU test no longer asks it.
No device was lost on purpose: the cards also run the production, so the text a lost device
gives is checked by host tests of the report's fields only.

## Other numbers from the architecture page

- Sums between two cards through host pages that both import run at the speed of CUDA's host
  route: 55 against 47 µs for 10240 values; CUDA's peer route takes 18.
- The attention planner's concurrent workgroups of 1024 invocations, measured at load: 46 on the
  RTX 4070 and 27 on the RTX 3060, the same in every load (not so after an idle gap: see
  [below](#the-count-of-multiprocessors-2026-12-22)).
- Before unified memory was recognised (#207), on the Arrow Lake iGPU every allocation of 32 MiB
  or more waited 0.5 s, was made twice and was warned about.
- The probe that tells an exported import apart (`Shared::exported`) wrote through the import
  until chunk F2 and so wrote 256 bytes into whatever the importer held there (a mixture's dense
  weights under a split by layers, which then differed from the reference).

## The count of multiprocessors (2026-12-22)

#490: some loads of a dense model on the RTX 4070 decoded at 9.3 tokens a second after 16K tokens,
the others at 41 to 43. The planner's target came from a measurement at each load of the attention
kernels: launches of a spinning kernel with 1, 2, ... 1024 workgroups, each against the fastest of
the whole series. Under `gpu.sh shared`, load 8 to 12, NVIDIA 620.85.02:

| the measurement on the RTX 4070 | answers |
| --- | --- |
| 12 times back to back | 46 each time |
| 6 times beside another process's attention on the card | 46 each time |
| 4 times, 4 s idle before each | 46, 1, 1, 46 |

After the idle gap a launch took 0.30 to 0.56 ms against 0.054 at full clocks, and the clocks rose
somewhere up the series. Where they had risen by the end of it, even one workgroup was more than
half as slow again as the fastest launch, so the answer was the first number: a card of **one**
multiprocessor. The first measurement of a process follows the opening of the device; a dense part
measures again after it has read its weights, with the card idle meanwhile, so the log named 46
and the plan was cut for 1. The planner then aimed for 3 items and gave each of the 4 KV heads one
that reads the whole context.

Where a driver reports no count it is still measured, and other work on the card can also make the
answer too high: it lengthens the launches of one workgroup that a launch is compared with. On a
simulated device of 64 multiprocessors where each launch has the same chance to be longer by one or
two turns (500 series each), the wrong answers were:

| launches made longer | 20 % | 35 % | 50 % | 65 % | 80 % |
| --- | ---: | ---: | ---: | ---: | ---: |
| compared with four single launches right beside it | 1 | 18 | 251, up to 182 | 493, up to 182 | 500, up to 204 |
| compared with the fastest of 64 around it (kept) | 0 | 0 | 0 | 0 | 0 |

At 90 % the kept way was wrong in 3 of 500. On the cards (2026-12-23, `gpu.sh shared`, load 3 to 10)
it measured 46 on the RTX 4070 and 27 on the RTX 3060, whose drivers report 46 and 28, in 8 of 8
series each at rest, every other one after 3 s idle, and in 16 of 16 each beside another process's
attention tests, which ended during the last of them. A series took 0.2 to 1.0 s.

The 27B (IQ2_XXS, no drafters, 15,765 tokens of prompt) says the same. With the count set to 1
(`ARES_TEST_VULKAN_MULTIPROCESSORS=1`) it reserves the slow loads' 218.3 KiB of attention plans and
221.9 MiB of step scratch and decodes at their 9.3 tokens a second. With the driver's count ten loads
in a row reserved 231.4 KiB and 225.8 MiB and decoded at 40.5 to 41.6 tokens a second.

Main 1f7ab7e0 (A) against the branch (B), the same model on the RTX 4070 in one exclusive hold, load
3.2 at the start and 1.0 to 1.4 after it, 256 tokens an answer, greedy, in tokens a second:

| run | attention plans | English | code | tool use | English at 16K | tool use at 16K | load |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A1 | 218.3 KiB | 46.3 | 48.0 | 38.3 | 9.3 | 8.9 | 11.9 s (cold file) |
| B1 | 231.4 KiB | 47.4 | 49.0 | 48.5 | 42.8 | 42.8 | 4.1 s |
| A2 | 231.4 KiB | 47.2 | 48.4 | 47.8 | 42.4 | 42.2 | 4.4 s |
| B2 | 231.4 KiB | 47.0 | 48.4 | 48.2 | 42.4 | 42.3 | 4.1 s |

A1 is a load that measured one multiprocessor. A2 is main with the right count: the branch decodes
as it does, with the same texts on all five tasks.

The text still varies from load to load, though no longer by the plan: nine of the ten wrote one
text and the tenth another, which is also what the slow loads wrote. The conductor sizes the pieces
of a prompt by measured times, so they differ between loads (the log's progress lines show it), and
rows read in other pieces may round otherwise. That this decides it here is not shown: two loads
with the same progress lines wrote different texts.

A mixture's sparse attention suffers less from a wrong
count: one row's list of 2,051 cells took 440 us a layer when cut for one multiprocessor, and 63 us
when cut for 41, 46 or 64. An RX 9070 XT through RADV measured 64 in three loads (a user's log,
2026-12-22), which is its count of compute units.

One layer's attention of one row (`vk_attention_bench`, 4 KV heads of 6 query heads, `q8`), by the
items the planner aims for, in us:

| items | 8 | 16 | 32 | 64 | 80 | 96 | 120 | 136 | 176 | 224 | 256 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| RTX 4070, 16K cells | 2,802 | 1,442 | 738 | 423 | 372 | 350 | 304 | 261 | 228 | 233 | 269 |
| RTX 4070, 31K cells | 5,422 | 2,743 | 1,416 | 823 | 680 | 632 | 534 | 492 | 418 | 383 | 423 |
| RTX 3060, 16K cells | 3,377 | 1,735 | 972 | 554 | 493 | 456 | 407 | 356 | 458 | 371 | 374 |

So one step down the old ladder (41 for 46) costs little: the 27B with the count set to 41 took
301 us a layer where 46 took 251, 0.8 ms of a decode step of 24 ms, and decoded at 40.3 tokens a
second after 16K tokens. The steps in the table are those of the longest piece, which is of whole
entries of 128 cells. Three items a multiprocessor (138 on the RTX 4070, 84 on the RTX 3060) is not
the fastest target for `q8` on either card: about five (224 and 140) took 11 to 27 % less time at
these lengths, while `f16`, which is bound by memory, gained nothing. Not changed here: more items
take more state scratch.
