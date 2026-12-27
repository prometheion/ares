# Vulkan on NVIDIA's driver: filling the heap of host memory (#568)

2026-12-27. How much of the host heap the engine may page-lock on NVIDIA's own Vulkan driver, and
what a mixture gains from it. The cap and its headroom are in
[host-memory.md](../architecture/host-memory.md).

| Machine | Card | Driver | RAM | The host heap |
| --- | --- | --- | ---: | ---: |
| A, a container on a host of 31 GiB with other guests | GTX 1050 Ti, 4 GB, PCIe 3.0 x16 | 580.159.04 | 16 GiB | 12.00 GiB |
| B | RTX 5060 Ti, 16 GB | 620.85.02 | 62 GiB | 46.68 GiB |

The heap is three quarters of the RAM (of the container's on A).

## Up to the heap's size and past it

`vk_heap_fill 0 register` takes pieces of 64 MiB as the tier of experts does (the process's own
pages, imported), has the device read all of them again and again, and goes on past the heap's
size. `allocated` does the same with memory the driver allocates.

| | A, imported | A, the driver's memory | B, imported |
| --- | --- | --- | --- |
| Read by the device, at every size | 10.9 to 11.3 GiB/s | 10.9 to 11.1 GiB/s (the first GiB 8.0) | 6.0 GiB/s |
| Held when a piece was refused | 11.88 GiB | 11.88 GiB | 46.56 GiB |
| The process's use of the heap then (`VK_EXT_memory_budget`) | 11.941 GiB | 11.941 GiB | 46.629 GiB |
| The refusal | `vkAllocateMemory`: `ERROR_OUT_OF_DEVICE_MEMORY` | the same | the same |
| After it | everything read once more, every page right | the same | the same |
| Swapped out by the whole machine meanwhile | 97 MiB | 13 MiB | 79 MiB |

- The heap is a hard limit, and the only thing that happens at it is a refused allocation: the
  piece that would have passed the size was refused, no submission failed and no device was lost.
  (On amdgpu the submission fails: #346.)
- What was swapped out were cold pages of other programs, with 6.4 GiB (A's host) and 13 GiB (B)
  still free or in the page cache.
- **The budget says nothing about the machine.** It stayed at the heap's size, 12.000 GiB, while
  another process held 6 GiB of such memory, while another one held 10 GiB of ordinary memory
  (6.0 GiB were available then), and up to the refusal. The limit is each process's own. What keeps
  the machine its memory is the engine's watch over it, as on CUDA.
- In a container the kernel counts imported pages against the control group, and does not count
  memory the driver allocates: 11.88 GiB of it left the container's available memory where it was.

## What is outside the engine's books

The process's use of the heap against the engine's books (`PinnedRam`), once a second while the
model loaded and answered:

| Run | Books | The heap's use beside the books |
| --- | ---: | ---: |
| 35B IQ3_XXS on A, 8K context, 8 rows a step | 11.2 GiB | 14 MiB less |
| 35B IQ3_XXS on an RTX 4070, `--ram 8G`, a prompt of 30K tokens and four of 10K at once | 5.6 GiB | 319 MiB less |
| the same on an RTX 4070 and an RTX 3060, with the MTP block and the image tower's weights in RAM, the same prompts | up to 6.2 GiB | at least 284 MiB less on either card |

The process held 4.1 MiB of the heap when a load began (20.1 MiB with the image tower). The use is
below the books because they hold ordinary memory too (the reads of the n-gram table). So nothing
was seen that needs a headroom; the 512 MiB kept free are a margin, because a refused allocation
ends a load or a step.

## The 35B on machine A

Qwen4-35B-A3B IQ3_XXS, `--context 8192`, the model on a hard disk that gives 12 MiB/s for
scattered reads, answers at temperature 0. "Before" is the build of the 0.1.0 dry run, "after" the
same with this change. One run each.

A first start, with nothing known of the experts' use, and two questions:

| | before | after |
| --- | ---: | ---: |
| Page-locked at most | 9.00 GiB | 11.50 GiB |
| Slots in VRAM, in RAM | 1320, 6559 (7.59 GiB) | 1320, 8762 (10.08 GiB) |
| Experts with no slot | 2361 | 158 |
| Question 1 (17 tokens): picks read from the drive, wait for experts, decode | 2093, 138 s, 0.3 tok/s | 2120, 141 s, 0.3 tok/s |
| Question 2 (120 tokens) | 3616, 283 s, 0.4 tok/s | 2414, 186 s, 0.5 tok/s |

Question 1 gains nothing: the slots are empty after a first start (its warm-up is cut after two
minutes, 1.7 GiB at this drive), so nearly every expert a text picks for the first time is read
from the drive in both. The cap counts once the tier is full, here during question 2.

A later start, both with the usage profile the first one left, `--drafters mtp`, four questions
(17, 100, 100 and 100 tokens):

| | before | after |
| --- | ---: | ---: |
| Load | 547 s | 589 s |
| Filled at load from the profile | 7.34 GiB in 460 s | 7.50 GiB in 479 s |
| Slots in VRAM, in RAM | 1240, 6589 (7.62 GiB) | 1240, 8833 (10.13 GiB) |
| Experts with no slot | 2411 | 167 |
| Picks read from the drive | 4509 of 148 968 | 1483 of 126 013 |
| Read from the drive | 5.3 GiB | 2.0 GiB |
| Wait for experts | 374 s | 141 s |
| The four answers, prompts included | 520 s | 332 s |
| Decode by question | 0.9, 0.6, 0.7, 1.4 tok/s | 1.2, 1.9, 0.8, 1.3 tok/s |
| Drafts accepted | 34 of 206 | 93 of 189 |
| Least RAM available in the container, on the host | 7.8 GiB, 9.4 GiB | 5.4 GiB, 7.0 GiB |

The texts differ between the runs after some tokens, and so do the drafts, so the decode speeds are
not of the same work; the waits and the reads are what the change is for. The waits that are left
are for experts read for the first time: the fill at load reads only experts the profile knows, and the
other slots stay empty until a pick needs them.

## Past the heap: the rest of the tier in ordinary RAM

With the smaller headroom alone 167 to 210 experts of the 35B still had no slot on machine A. Now
the tier goes on in ordinary RAM ([`host-memory.md`](../architecture/host-memory.md)). The same
runs on machine A, 2026-12-27, one of each. This card has no 16-bit floats in shaders, so it reads
prompts eight rows a step and the store has no transit: its 16 staging slots are for these copies
alone. The container may lock 8 MiB, so the ordinary RAM was not locked, and the load said so.

| | heap but for a quarter | heap but for 512 MiB | and ordinary RAM past it |
| --- | ---: | ---: | ---: |
| First start: slots in RAM | 6559 (7.59 GiB) | 8762 (10.08 GiB) | 9600 (11.00 GiB, 0.87 of it ordinary) |
| Experts with no slot | 2361 | 158 | none |
| Question 1: wait for experts, picks read from the drive | 138 s, 2093 | 141 s, 2120 | 132 s, 2038 |
| Question 2 | 283 s, 3616 | 186 s, 2414 | 139 s, 2112 |
| Later start: load | 547 s | 589 s | 539 s |
| Filled at load from the profile | 7.34 GiB in 460 s | 7.50 GiB in 479 s | 7.50 GiB in 434 s |
| Experts with no slot | 2411 | 167 | none |
| Picks read from the drive | 4509 | 1483 | 1276 |
| Wait for experts | 374 s | 141 s | 96 s |
| The four answers, prompts included | 520 s | 332 s | 211 s |
| Decode by question, tok/s | 0.9, 0.6, 0.7, 1.4 | 1.2, 1.9, 0.8, 1.3 | 2.6, 2.8, 1.3, 2.1 |
| Least RAM available in the container | 7.8 GiB | 5.4 GiB | 4.7 GiB |

The last column is not all the ordinary RAM's doing. A run that took none by mistake (the store had
no staging) waited 236 s and answered in 407 s, so one run differs from the next by more than the
last 200 experts can bring: a drive with 12 MiB/s, texts that part, and drafts that are right or
not. What is sure is that no expert is read twice for want of a slot. The host wrote 200 MiB to
swap in each of the runs, with ordinary RAM and without.

The later start was repeated in the evening of the same day, when the machine was slower (the
measurement of a step's price took twice the time): the same build again, and the one with the fixes of
the review, which change nothing in such a run.

| | same build | with the fixes, twice |
| --- | ---: | ---: |
| Load | 580 s | 618 s, 608 s |
| Picks read from the drive | 1264 | 1239, 1353 |
| Wait for experts | 159 s | 142 s, 113 s |
| The four answers, prompts included | 357 s | 327 s, 285 s |

So the 211 s above are the best of four. The picks from the drive and the slots hold in all of them.

**What is left once the drive no longer matters.** The four questions asked a second time in the
same run, when every expert they need has been read: 11.9, 11.6, 7.7 and 16.2 tok/s (in another
run 6.8, 8.5, 6.5 and 5.3), with 1 to 6 s of waits each. In steps of one row, by `--step-profile`,
which slows them a little:

| | ms a step |
| --- | ---: |
| A step | 91 |
| The card's commands (1325) | 53 |
| of those: `mmvx_q8_0` (240) | 13.0 |
| `mmvq_q6_K` (10) | 5.8 |
| `mmvq_q5_K` (51) | 4.9 |
| the experts' down product, `expert_down_iq3_s` (30) | 4.3 |
| The card waits for the host between batches | 38 |
| Between two steps | 0.3 |

The waits between batches are the CPU's experts: about four of a layer's picks are not in VRAM, and
the requests count 34 ms a token of waiting for them. The load's estimate of 18 tok/s is the card's
53 ms alone.

**More of the tier in ordinary RAM.** With the cap made small for a run (6000 MiB, a patch for the
measurement), 5739 of the 9600 slots lay in ordinary RAM (6.50 GiB). The questions asked a second
time then ran at 18.2, 5.5, 5.7 and 8.9 tok/s, with waits of 1.6, 5.5, 5.7 and 5.1 s.
That lies within what the two runs above differ by, so one run shows no cost and rules none out.

**The same tokens.** `a_tier_past_the_devices_memory_changes_no_token_on_vulkan` runs a made-up
mixture on an RTX 4070 with every miss uploaded, once with all of the tier in memory the card reaches and once
with 286 of its 384 slots in ordinary RAM: the same answers to short prompts and to one of 300
tokens read layer by layer, with about 1120 experts uploaded through staging. The same holds where the
driver allocates the tier's memory, as on AMD's cards (`ARES_TEST_VULKAN_HOST_PAGES=allocated`).

## Not measured

Two devices at the limit at the same time; a card under NVK; a heap filled by several models of one
process; a dense model's use beside its books. Ordinary RAM past the heap on an AMD card, where it
is worth most: there the heap is half of the RAM, and a quarter of it is kept free.
