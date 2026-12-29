# Mistral 5 Nano in the server

The first runs of the real file (NemoChonk-Nano-95B-A7B, UD-Q4_K_XL, 49.7 GiB, 14 336 experts of 3.2
MiB) through `ares`, 2026-12-29, for #411. Nothing was tuned. The kinds of its layers are in
[architecture/recurrent-kinds.md](../architecture/recurrent-kinds.md), the model in
[the study](../studies/mistral-5-nano.md).

Two machines:

- **A**: an RTX 5060 Ti (16 GB, PCIe 4.0 x4), 62 GiB of RAM, 14 cores with AVX2 and AVX-VNNI. `--ram 44G`
  holds nearly every expert.
- **B**: an RTX 4070 and an RTX 3060 (12 GB each, the second at PCIe 3.0 x4), 31 GiB of RAM. With
  `--ram 12G` six of ten experts are on the drive (1.2 GB/s).

## Is it right

**Against llama.cpp's CPU** (50283ac0, the fixture `nemochonk-real.txt`): the best token behind every
beginning of three texts (English, German, code), 57 rows, asked through `/v1/completions`. The
differences are of the three largest logits of a row to its largest.

| | Same best token | The others | Differences: median, largest |
| --- | ---: | --- | --- |
| A, CUDA | 56 | 0.14 nats behind in llama.cpp | 0.04, 0.42 |
| A, Vulkan | 56 | 0.14 nats | 0.05, 0.48 |
| B, CUDA, both cards | 55 | 0.14 and 0.01 nats | 0.06, 0.64 |

**Answers**, greedy and with the file's sampling (temperature 1, min-p 0.005): a question in English, one
in German, a Python function and a call of a tool (`get_weather` with its arguments, as a call) are right
on both machines. In a prompt of 8715 tokens a fact 13 lines behind the start is found, read anew and
from the prompt cache (8704 tokens of it).

## What a load books

Machine A, with an expert profile of an earlier run. The context decides how many experts VRAM holds, since
the indexer's keys of all of it lie there: 256 bytes a cell and layer, 2.0 GiB for this model's own
context of 1 048 576 tokens, which is its default.

| | default context | `--context 262144` |
| --- | ---: | ---: |
| Dense weights | 4.28 GiB | 4.28 GiB |
| Indexer's keys, and K and V of the near pages | 3.89 GiB | 1.57 GiB |
| Copies of far cells | 279 MiB | none |
| Recurrent state of 4 sequences | 121 MiB | 121 MiB |
| Step buffers | 636 MiB | 444 MiB |
| Expert slots | 5.14 GiB, 1652 | 8.02 GiB, 2576 |
| Taken by the driver's count | 15.17 GiB | 15.21 GiB |
| Load, ready to serve | 51 to 53 s | 52 to 54 s |

Of the load 11 to 13 s are the weights and 34 to 38 s the tiers (39 to 42 GiB read). The first load of a
file has no profile: a text is read for it, and the tiers fill as the model serves. An unload takes 0.6 to
1.2 s. The process holds 43 to 44 GiB with `--ram 44G`.

## Far cells

A pick is one cell here, and a copy in VRAM is a block of four. A load measures what a cell read over the
link costs a row more than one in VRAM, and weighs the copies with it:

| | A cell more, per layer | An expert's upload | Copies at 1 048 576 tokens |
| --- | ---: | ---: | --- |
| RTX 5060 Ti | 1243 ns | 0.47 ms | kept: spare a row 4.1 ms, cost the slots 0.8 to 1.3 ms |
| RTX 4070 | 30 ns | 0.14 ms | not kept: they would cost a row 0.13 ms more than they spare |
| RTX 3060 | 285 ns | 1.01 ms | (one number for both cards) |

**The copies hold more than is reckoned.** The rule takes 62 % of the far blocks a row reads as kept from the
steps before (`FAR_KEPT`, the 35B's). Here it is 91 %: behind a prompt of 110 558 tokens, 256 tokens of prose,
twice (RTX 5060 Ti, `--vram 9G --parallel 1`, so that page 0 alone is near and 4096 copies a layer, 77 MiB, are
kept). No read went past them. The replies took 45.4 and 43.2 ms a token, the prompt was read at 978 tokens/s.
At the lengths of the other runs on this page all cells lie in the near pages and none is far.

**Single far cells are dear on the RTX 5060 Ti with CUDA.** The same card reads one of the 35B's cells, which
has twice the bytes and comes in blocks of four, for 204 ns, and through Vulkan one of this model's for 146.
So it is not the link. It has a price beside the steps: with 1243 ns the plan of the default context keeps
the K and V of 3638 pages near (1.9 GiB), with Vulkan's 146 it keeps 511 (272 MiB).

## Speed

Greedy, 256 tokens a reply, one request, K and V in q8. "Short" is a prompt of 30 to 190 tokens, "6000" one of
5900 new tokens. Prose, code and calls of tools, each twice.

**Machine A**, default context against 262 144, A B A B, exclusive, load average 1 to 10 (its own):

| | default context, two runs | `--context 262144`, two runs |
| --- | --- | --- |
| Decode, short (tokens/s) | 29.6 to 33.5; 30.9 to 34.1 | 33.9 to 38.4; 34.3 to 37.8 |
| Decode behind 6000 | 33.0 to 34.3; 31.8 to 33.7 | 37.1 to 38.8; 36.3 to 38.5 |
| Prompt of 5900 (tokens/s) | 776 to 811; 778 to 817 | 829 to 886; 844 to 892 |

The smaller context decodes 14 % faster here and reads prompts 8 % faster (means), by the slots it leaves.

**Machine B**, `--ram 12G`, default context, 96 tokens a reply, exclusive, load average 1 to 10 before a run. Left the split
the load chooses, right one that was named; A B A B:

| | layers 0..36 and 36..40, as measured at load | `--split layer --shares 0.65,0.35`: 0..26 and 26..40 |
| --- | --- | --- |
| Decode, short (tokens/s) | 6.6 to 8.1; 7.2 to 8.9 | 9.7 to 13.1; 9.5 to 12.9 |
| Decode behind 6000 | 7.8 to 9.1; 8.1 to 9.0 | 9.8 to 12.1; 10.5 to 12.1 |
| Prompt of 5900 (tokens/s) | 260 to 305; 266 to 306 | 364 to 411; 363 to 410 |
| Expert slots in VRAM | 2584 (18 %) | 4309 (30 %) |
| VRAM left empty on the RTX 3060 | 5.7 GiB | 0.2 GiB |
| Experts in no tier | 8512 | 6687 |

**The load chooses the slower split.** Its trial times steps whose experts are all in slots, since the choices
"hold about equally" what a step misses (`mixture/roles.rs`). That is so for the ways to share every
layer. It is not for a split by layers: a device that gets few layers holds all their experts and has
VRAM left over, while the other misses more. Here the drive serves those misses: with the split it chose, a
request waits for experts 90 to 93 % of its time.

**Where a decode step goes** (machine A, default context, `--step-profile 100`, 29 to 31 ms a step):

| | ms |
| --- | ---: |
| The host waits for the device and for missing experts, layer by layer | 20 to 21.5 |
| The host waits for the end of the step | 7.5 to 7.7 |
| Launches, the store's work, the end of a step | 1.4 |

Of the 280 picks of a step 105 to 117 have no slot: 22 to 26 are uploaded, 83 to 92 computed by the CPU, at 0.28 ms
an expert and row on one core. The routers of later layers, applied early, do foretell picks here: of
the experts they named, the layer's own router picked 55 % on machine A and 66 % on B. So a step is made of misses. What would shorten it, in this order: more slots
(the default context), a kernel of the CPU for MXFP4, which has none written by hand, and drafts.
