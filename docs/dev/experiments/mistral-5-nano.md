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

Machine A, with an expert profile of an earlier run, before the mend under "Far cells". The context decides how many experts VRAM holds, since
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
| RTX 5060 Ti (before the mend below) | 1243 ns | 0.47 ms | kept: spare a row 4.1 ms, cost the slots 0.8 to 1.3 ms |
| RTX 4070 | 30 ns | 0.14 ms | not kept: they would cost a row 0.13 ms more than they spare |
| RTX 3060 | 285 ns | 1.01 ms | (one number for both cards) |

**The copies hold more than is reckoned.** The rule takes 62 % of the far blocks a row reads as kept from the
steps before (`FAR_KEPT`, the 35B's). Here it is 91 %: behind a prompt of 110 558 tokens, 256 tokens of prose,
twice (RTX 5060 Ti, `--vram 9G --parallel 1`, so that page 0 alone is near and 4096 copies a layer, 77 MiB, are
kept). No read went past them. The replies took 45.4 and 43.2 ms a token, the prompt was read at 978 tokens/s.
In the other runs before the mend below all cells lay in the near pages and none was far.

**Single far cells were dear on the RTX 5060 Ti with CUDA, by the kernel's way of reading**, mended the same
day. The same card read one of the 35B's cells, which has twice the bytes and comes in blocks of four, for 204
ns, and through Vulkan one of this model's for 146. `far_attention_bench` reads the same 2048 cells with other
numbers of query heads: with 8 a KV head (the 35B's; the direct kernel, ordinary loads) a single cell cost 116
to 128 ns, with 12 or 16 (Flash-Next's and this model's; the tensor-core kernel) 1243 to 1265. That kernel took
its rows by `cp.async.cg`, which passes L1; it now takes them through L1 (`cp.async.ca`) ([kernels.md](../architecture/kernels.md#rows-in-host-memory)).
A B A B, exclusive, load average 2 to 3, ns a cell more than from VRAM:

| RTX 5060 Ti, `q8`, 2048 cells a row | before | after |
| --- | ---: | ---: |
| Mistral 5 Nano (1 KV head, 16 query heads, single cells), 8192 cells | 1243, 1250 | 108, 109 |
| the same, 262 144 cells | 1264, 1249 | 85, 85 |
| Flash-Next (2, 12, blocks of 4), 8192 cells | 678, 684 | 308, 313 |
| 35B (2, 8, blocks of 4), 8192 cells | 237, 237 | 237, 237 |
| A prompt of 32 rows, K and V in `f16` (the 27B's shape) | 4529, 4556 | 2097, 2098 |

The link needs 78 ns for the 544 bytes of this model's cell. The times from VRAM stay the same (36.7 and 36.8 us
a row). On the RTX 3060 a cell of this model went from 288 to 172 ns and one of Flash-Next's from 389 to 338,
A B A B too. On the RTX 4070 the link's own rate moved between 11 and 24 GB/s in these runs (load average 7 to
8), so its 59 to 80 ns before and 15 to 36 after do not say how much the kernel gained there; cells in VRAM
cost the same.

What the plan makes of it, machine A, the default context:

| | before | after |
| --- | ---: | ---: |
| A far cell | 1249 ns | 85 ns |
| Pages of K and V near | 3578, 1.86 GiB | 625, 332 MiB |
| Copies of far cells | 16 384 a layer, 279 MiB | none: they would cost a row more than they spare |
| Expert slots | 1902 | 2480 |

The 35B's plan stays (UD-Q4_K_XL, a far cell 234 to 235 ns, 463 and 467 near pages before, 464 and 464 after),
since its kernel is the other one. In the server, A B A B, exclusive, load average 4 to 6, all runs from one usage profile:

| Mistral 5 Nano, machine A, default context | before, two runs | after, two runs |
| --- | --- | --- |
| Decode, short (tokens/s) | 31.2 to 33.4; 31.0 to 33.7 | 33.8 to 36.8; 34.1 to 36.1 |
| Decode behind 6000 | 32.2 to 33.8; 32.4 to 34.1 | 34.9 to 36.7; 34.5 to 36.0 |
| Prompt of 5900 (tokens/s) | 778 to 810; 778 to 810 | 812 to 839; 815 to 839 |
| Prompt of 110 558 (tokens/s) | 1312; 1313 | 1292; 1293 |
| Decode behind it (ms a token) | 34.1, 32.2; 32.1, 32.5 | 32.3, 31.0; 32.2, 31.7 |
| Prompt of 407 028 (tokens/s) | 742; 741 | 729; 729 |
| Decode behind it (ms a token) | 38.2, 41.0, 37.1; 39.1, 41.9, 39.3 | 38.6, 41.2, 36.6; 38.9, 41.4, 36.4 |

Decode is 9 % faster at short prompts, 7 % behind 6000 tokens and level behind 407 028, where the far cells
cost about what the slots spare (means). **Cold long prompts got 1.5 to 1.7 % slower**, probably since a part of
their pages lies in RAM now, where none did; no run took the causes apart. The rule for near pages weighs
decode alone. It is accepted: decode at every depth ranks before cold long prompts.

The 35B (UD-Q4_K_XL, `--ram 40G`, no drafts, one usage profile, the same machine, A B A B) is not slower: decode
short 79.9 tokens/s before and 82.1 after, behind 6000 tokens 73.0 and 74.5, behind 120 771 tokens 16.0 to
17.4 ms a token and 15.3 to 17.3; its prompts of 6000 2514 to 2638 tokens/s and 2563 to 2632.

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

## Several prompts in one pass: what it could win

2026-12-29, machine A, before any code for it (#172). Prompts that arrive together are read one after the
other, each in a pass of its own. A: four prompts of 1500 new tokens, each behind a conversation of 8000
cached tokens, sent at once. B: one prompt of 6000 new tokens behind such a conversation: the pass that all
four would share. The texts are new each time (prose, code, output of tools), one token is asked for, and
the tiers go on from one usage profile. A B A B A B in each load, two loads of Nano and one of the 35B, exclusive, load average 2 to 7.

| | Nano, A: four of 1500 | Nano, B: one of 6000 | 35B (UD-Q4_K_XL), A | 35B, B |
| --- | ---: | ---: | ---: | ---: |
| Last first token (s) | 8.58 to 9.15 | 6.21 to 6.27 | 3.04 to 3.26 | 2.45 to 2.48 |
| First tokens of the four, about (s) | 2.2, 4.4, 6.6, 8.8 | all at 6.2 | 0.8, 1.5, 2.3, 3.1 | all at 2.5 |
| Experts uploaded | 12 244 to 13 253 (38 to 41 GiB) | 9464 to 9615 (30 GiB) | 2180 to 2697 | 3931 to 4010 |
| Experts computed by the CPU | 15 517 to 15 836 | none | 5933 to 6105 | none |
| Time waited for experts | 75 to 76 % | 69 to 70 % | 37 to 40 % | 33 % |

**By this test a joint pass would bring the last of four such prompts about 29 % sooner on Nano and 21 % on
the 35B (means).** The first two would wait longer: on Nano the first token of the first comes after 6.2 s instead
of 2.2, and the mean of the four after 6.2 instead of 5.5. It is no exact bound: the four short prompts have part of
their experts computed by the CPU, the long one none, and a real joint pass would carry four caches and four states.
