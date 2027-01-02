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

## Drafts

2026-12-30, machine A, default context, `--ram 44G`, each load from one usage profile and in an exclusive
hold of its own, in the order the numbers have (load average 1 to 12, the run's own). The MTP block is the
official file, in Q8_0 with its experts in MXFP4. The build is 1a245bda and the block (#0). "List" is `--draft-vocab`
with [`tekken-general.txt`](../../user/draft-vocab.md), 52 164 of 262 144 tokens. "Whole replies" are nine
greedy ones of 384 tokens, three of each kind. Tokens/s of prose, code and tool calls, each of two loads:

| | no drafts | the block | the block and the list |
| --- | --- | --- | --- |
| Decode, short | 44, 45, 50; 44, 45, 51 | 44, 47, 53; 44, 47, 53 | 46, 49, 59; 49, 50, 64 |
| Decode behind 6000 | 49, 48, 50; 49, 48, 50 | 50, 54, 61; 50, 54, 56 | 55, 57, 64; 53, 56, 59 |
| Whole replies | 50, 47, 51; 50, 47, 50 | 54, 49, 66; 55, 51, 67 | 54, 58, 68; 53, 56, 68 |
| Prompt of 5900 | 827; 832 | 822; 821 | 823; 821 |
| Four agents, turns a minute | 6.44; 6.49 | 6.35; 6.31 | 6.35; 6.37 |

Before #605 and #606, on 17fdff52 without drafts, the same questions had 31, 31, 34; 31, 31, 34 short, 33,
33, 34; 30, 29, 31 behind 6000 and 33, 30, 32; 33, 30, 33 for whole replies, and the agents 4.70 and 4.86
turns.

- **One request: the block adds 3 % to short replies, 10 % behind 6000 tokens and 15 % to whole ones; with
  the list 14, 17 and 21 %** (means). Tool calls gain most: there the n-gram drafter joins in.
- **Four agents gain nothing** and lose 2 %. A prompt waits beside the replies for 124 to 135 of the 148 to
  152 s, so hardly a step drafts. What is left is what the block costs: 2044 to 2072 expert slots in place
  of 2268, and 2.2 to 2.9 s in which it follows the prompts.
- **German** (three texts that go on without a template, two loads each): the list holds 65 % of its tokens.
  The two texts that did not run into repeating themselves had 47 tokens/s without drafts, 56 with the block
  and 57 with the list too (45 to 50, 48 to 64, 53 to 60). So the list gains nothing there, and loses
  nothing.

**What a link is right**, of those that were verified, both loads of the block without the list: the first
54 % in prose (517 links), 61 % in code (166), 72 % in calls (166); with the list 55, 67 and 65 % (966, 780,
336). The CPU reference, which has every expert of the block, has the first link right in 48 and 49 % of the
rows of two replies in prose, 70 % in code and 73 % in calls. So the picks a link leaves out (about 70 of
the block's 512 experts have a slot) cost little. Before #605 the block's layer was given four and eight
times its slots: whole replies fell from 36 to 33 and 29 tokens/s, and the first link was right in 70, 73
and 71 %.

**Code is where a load can go wrong.** In the three code replies the two loads of the block verified 132 and
34 first links, and the first start above 359: a load can hardly draft for more than a thousand tokens. The
list's loads do not (363 and 417), whose links cost a third. Why, and the mend, is
[below](#when-a-draft-is-worth-its-row): this table has the policy of before.

**What it costs.** A load prices steps of one, two and three rows at 17 to 18, 19 to 20 and 21 to 22 ms, and
a link at 2.4 ms, nearly all of it the head's 262 144 rows; 0.8 ms with the list. Of the links made only
about four in ten are then verified (1130 of 3069 in the first load). Basalt gains 22 to 28 tokens/s on this
card, from 87 ([the study](../studies/mistral-5-nano.md#4-the-drafter)).

**The first start finds it by itself.** Without `--drafters`, with nothing kept and the block's file there,
it measured 71.4 tokens/s written with the block and 50.8 without over its eight questions, and drafts with
it; it listened after 401 s, of which the first start's measurements and the loads they take were 369. A
line of 8 MiB/s would have held the load up longer than the 300 s a file nobody asked for may take; there
the model loads without the block and says so.

**The tokens** (the nine replies, greedy, with the picks' logprobs; two loads without drafts, one with the
block, and one of each on Vulkan). Any two of the five loads part in all nine replies, the two without
drafts as well: the clock decides which products the CPU computes and which the card. They part at near
ties: where a load without drafts parts from one with, its two tokens are at most 0.30 nats apart on CUDA
and 0.89 on Vulkan, and 0.41 where it parts from the other without. Over the rows before, the logprob of a
pick differs by 0.013 to 0.017 nats on average (99 %: 0.11 to 0.21) between any two, with drafts or without.
Where nothing depends on the clock, in the made-up model's tests, the tokens are the same.

**Vulkan** on the same card, one load each, without the list: whole replies 34, 33 and 35 tokens/s without
drafts, 34, 36 and 45 with the block.

### When a draft is worth its row

2026-12-30, the same machine and setup. Two rules of the draft policy took a draft's row for free or for
certain, and here it is neither: a load prices a second row at 2 to 3 ms and one of real text at 5 to 8,
where a link takes 2.4
([speculation.md](../architecture/speculation.md#the-chain-is-cut-by-the-drafters-own-probability)).

- *A chain ended by what a link costs, not by what the row costs that verifies it.* In the first load of the
  table above 3069 links were made and 1130 verified.
- *A window was chosen as if every draft were verified.* With a drafter that is right half of the time that
  is near break-even: 1.45 tokens in 30 ms against one in 20. After a text it guessed badly the block was
  not asked, so it showed nothing better, for a thousand tokens. That is the load above that hardly drafts
  code; it was there before the first rule was changed.

Now a link counts what a draft of each range of probability is worth beyond its row, and the first link is
asked for by the same rule. Nine loads each, old and the first form of the new rule in turn, the block without the
list:

| Mean of nine loads (least to most) | old | new |
| --- | ---: | ---: |
| Verified first links in the three code replies | 227 (131 to 353) | 341 (281 to 414) |
| Whole replies: prose | 52.8 (51.2 to 55.1) | 54.1 (52.2 to 56.0) |
| code | 51.1 (49.9 to 51.9) | 53.3 (52.0 to 55.3) |
| calls | 68.3 (65.6 to 71.3) | 69.7 (65.4 to 74.4) |
| Decode, short | 48.7 (47.3 to 50.0) | 51.0 (50.2 to 51.8) |
| behind 6000 | 54.3 (52.2 to 55.6) | 57.5 (56.2 to 59.5) |
| Links made in a load | 2916 (1916 to 3854) | 2102 (1963 to 2254) |

Every new load writes code faster than any old one. The end of the chains alone, without the first link, was
no gain: five loads had 56.1 tokens/s for whole replies, where the old rule has 57.4 (an hour before these, not
in turn with them).

With the list, two loads three hours after those of the table above: short replies 54.8 tokens/s, behind 6000
tokens 60.5, whole ones 61.5, where they have 52.9, 57.2 and 59.6.

**The first form was slower with four agents**, and the turns a minute, which were all that was looked at,
did not show it. What each form of the rule lost, against the old rule in turn with it:

| Form | what it lost |
| --- | --- |
| the first: the price of the one row a draft takes, and the whole link for every chain | the 27B with four agents wrote 43.3 tokens/s where no other prompt waited, not 47.5 (four loads each), at 13.4 turns a minute both |
| the row's average on to the window's end, the link shared by the chains that go on to it | the 27B took 65 rounds for a reply that calls tools, not 58 (four loads and ten); Nano with four agents took 6.39 turns a minute, not 6.55 (seven loads each) |

At the end of a launch of the weights a step costs 15 ms more, and the rows behind it next to nothing: that is no
price of one row. One bar for all texts ends a chain too soon where the drafter is right more often
than its probabilities say. And beside other sequences the first link was asked for too, the rounds took
longer, and the prompts that wait paid for it.

**The rule as it stands** also lets the bars of a sequence follow how its own drafts fare, and asks for the
first link by its own rule only for a sequence that drafts by itself. Old against new, in turn, no load
left out but a fourth pair of Nano's, whose results were deleted unread; tokens/s as the mean (least to most),
"beside a waiting prompt" while another request's prompt waits:

| | loads (with whole replies) | Decode, short | behind 6000 | whole replies | four agents: decode, no prompt waits | beside a waiting prompt | turns a minute |
| --- | ---: | --- | --- | --- | --- | --- | --- |
| Mistral 5 Nano (machine A, its block), old | 8 (3) | 48.4 (47.5 to 49.4) | 54.4 (52.8 to 56.1) | 58.0 (57.5 to 58.4) | 32.6 (29.4 to 36.5) | 14.0 (13.8 to 14.2) | 6.46 (6.26 to 6.91) |
| new | 8 (3) | 51.1 (50.2 to 52.2) | 57.1 (55.9 to 58.3) | 58.9 (57.4 to 60.7) | 32.4 (29.5 to 35.6) | 14.0 (13.6 to 14.3) | 6.42 (6.28 to 6.56) |
| Qwen4-35B (UD-Q4_K_XL, machine A, `--ram 40G`, its block), old | 4 (4) | 94.6 (92.0 to 97.9) | 99.8 (95.4 to 104.3) | 113.8 (111.3 to 116.6) | 50.6 (47.0 to 53.1) | 12.7 (11.8 to 13.1) | 16.64 (15.61 to 17.10) |
| new | 4 (4) | 101.3 (99.3 to 102.9) | 106.1 (104.1 to 108.9) | 116.9 (112.3 to 121.7) | 52.6 (51.5 to 53.5) | 12.4 (11.8 to 12.9) | 16.97 (16.67 to 17.16) |
| Qwen3.8-27B (UD-Q4_K_S, machine B, tensor split 0.625 to 0.375, K and V in q5, 262 144 tokens, its block), old | 6 (6) | 89.3 (87.1 to 91.6) | 80.4 (77.3 to 83.7) | 112.2 (109.6 to 113.9) | 44.4 (42.4 to 46.7) | 13.8 (13.1 to 15.1) | 13.34 (13.04 to 13.56) |
| new | 6 (6) | 89.9 (88.5 to 90.9) | 80.3 (79.3 to 83.0) | 113.2 (110.2 to 116.9) | 45.6 (43.1 to 48.1) | 14.1 (13.7 to 14.7) | 13.60 (13.31 to 13.89) |

For one request Nano writes 5 to 6 % faster in the short replies and behind 6000 tokens, the 35B 6 to 7 %; in the
whole replies both gain less than their loads differ by (1.5 and 2.8 %). The 27B, whose rows of one launch cost
next to nothing, is as fast as before. With four agents no line of the three models is lower by more than its
loads differ by. The first token of an agent's turn comes later on the 27B, 4.4 s in the median and not 3.9 (the
loads overlap: 3.8 to 5.2 and 3.5 to 4.3), and as before on the other two (14.2 and 13.9 s, 2.4 and 2.4). Of the 15
texts for one request three of code are 1.5 to 2.8 % slower on the 27B: 75.8 tokens/s and not 77.5, 154.4 and not
156.8, and 82.4 and not 84.8, this one in every load. DFlash2 ends no chain by bars: Muse Glimmer 1.5 30B had 89.2 and 90.2 tokens/s in
short replies and 45.5 and 46.5 with four agents, two loads each of the first form. On Vulkan the new rule has
not been measured.

Eight more pairs of Nano on 2026-12-31, the order swapped in every second, for the turns a minute alone, which the
form before had lowered: 6.49 (6.39 to 6.60) and 6.44 (6.35 to 6.50). Over all sixteen pairs that is 0.7 % fewer, with
a 95 % interval of -2.1 to +0.6 %: no loss is shown, and one of up to 2 % is not excluded. The short replies and
those behind 6000 tokens were 2 to 6 % faster over the sixteen.

## Prompts: the pass on both sides of the link

2026-12-30, machine A, default context, `--ram 44G`, K and V in q8, one usage profile. A prompt of new text
every time, one token asked for: cold, or behind a conversation of 8000 cached tokens. A prompt is a pass,
layer by layer.

**Where the time went** (nsys, one run each, before; seconds). "Link" is the time an upload runs; it does 6.9
GB/s then, its limit. The last three columns are worked out from the traces and from what the CPU's new
kernel takes in a bench, not run: the link busy from beginning to end; the CPU with as many
of the missing experts as make it end with the link; both.

| New tokens | the pass | device busy | link busy | both at once | GiB up | link always busy | CPU's best share | both |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1000 | 1.69 | 0.41 | 1.28 | 0.03 | 8.2 | 1.3 | 1.2 | 0.8 |
| 2000 | 2.26 | 0.84 | 1.51 | 0.12 | 9.7 | 1.5 | 1.8 | 1.1 |
| 6000 | 7.04 | 3.26 | 5.59 | 1.85 | 35.9 | 5.6 | 4.8 | 3.3 |
| 24 500 | 15.33 | 13.91 | 5.83 | 4.59 | 37.3 | 13.9 | 14.7 | 13.9 |
| 1000 behind 8000 | 1.86 | 0.51 | 0.99 | 0.05 | 6.4 | 1.0 | 1.1 | 0.6 |
| 2065 behind 8000 | 4.67 | 1.18 | 4.02 | 0.58 | 25.9 | 4.0 | 2.0 | 1.2 |
| 6000 behind 8000 | 6.48 | 3.45 | 4.43 | 1.79 | 28.5 | 4.4 | 4.6 | 3.5 |

Up to 2000 tokens link and device took turns. Past 2048 the CPU computed nothing. From 6000 on the device's
own work was the floor: 1.7 of its 3.3 s at 6000 and 6.7 of 13.9 at 24 500 were the experts' kernels, which read
each expert again for every 25 rows.

**What changed** ([flash-next-prompts.md](../architecture/flash-next-prompts.md)): the CPU has a kernel for many
rows an expert and takes part at every length; the host plans the experts' rounds, so a chunk has 8192 rows, not
1290; the routers of all micro-batches run before the mixers, so link and CPU work beside those; the block
scores of the sparse attention run on the tensor cores.

**Before and after**, 2026-12-31, A B A B, each load in an exclusive hold of its own, load average 2 to 11 (its own),
seconds to the first token, two prompts in each load, no drafts. The builds measured were ad5360373 against 24dd04c9,
before two rebases: #621, #622 and #624 came after, and #624 changes decode with the MTP block, which the four agents
and one row of the table below use. The rows behind 60 000 tokens and with the MTP block
are from the day before, from a build that ended a layer too early at times (below):

| New tokens | before | after | times as fast |
| --- | ---: | ---: | ---: |
| 300 | 1.10, 0.95; 1.04, 0.94 | 0.87, 0.85; 0.85, 0.87 | 1.2 |
| 1000 | 1.60, 1.52; 1.60, 1.51 | 0.88, 0.85; 0.87, 0.85 | 1.8 |
| 2000 | 2.17, 2.09; 2.17, 2.09 | 1.22, 1.18; 1.21, 1.19 | 1.8 |
| 6000 | 7.09, 7.19; 7.09, 7.19 | 2.49, 2.81; 2.51, 2.77 | 2.7 |
| 24 500 | 15.37, 15.54; 15.37, 15.52 | 10.16, 10.71; 10.17, 10.71 | 1.5 |
| 1000 behind 8000 | 1.50, 1.34; 1.50, 1.34 | 0.83, 0.75; 0.83, 0.75 | 1.8 |
| 2000 behind 8000 | 2.20, 2.01; 2.19, 2.01 | 1.18, 1.27; 1.19, 1.26 | 1.7 |
| 6000 behind 8000 | 6.21, 6.42; 6.16, 6.37 | 2.58, 2.92; 2.58, 2.91 | 2.3 |
| 24 500 behind 8000 | 15.76, 15.95; 15.79, 15.92 | 10.49, 11.02; 10.49, 11.01 | 1.5 |
| 1000 behind 60 000 | 1.66, 1.55; 1.66, 1.54 | 0.82, 0.79; 0.82, 0.81 | 2.0 |
| 6000 behind 60 000 | 7.01, 7.03; 6.96, 6.98 | 2.81, 2.82; 2.81, 2.83 | 2.5 |
| 6000 with the MTP block | 7.16, 7.12; 7.14, 7.12 | 2.56, 2.53; 2.55, 2.54 | 2.8 |

One request's decode is the same (means of all replies, tokens/s): 45.9 before (47.3 without one reply at 38.8) and 47.3 after at short prompts, 48.7 and 49.8 behind 6000.

**Four agents** (`tools/agent-load.py`, four turns each, replies of 300 tokens, the MTP block, one usage profile, the same
work, two loads of each in turn):

| | Nano, before | Nano, after | 35B, before | 35B, after |
| --- | ---: | ---: | ---: | ---: |
| Turns a minute | 6.31, 6.42 | 12.92, 12.76 | 16.89, 17.18 | 19.10, 19.41 |
| First token, median (s) | 14.3, 14.4 | 2.9, 2.8 | 2.4, 2.3 | 1.6, 1.8 |
| First token, worst (s) | 28.5, 28.7 | 4.5, 5.0 | 5.5, 5.2 | 4.5, 4.5 |
| A prompt waits beside a reply (s of the run) | 135, 132 | 37, 37 | 31, 30 | 23, 23 |
| A reply while another prompt waits (tokens/s) | 13.9, 14.1 | 14.6, 13.6 | 12.8, 12.7 | 12.2, 12.3 |
| A reply while none waits (tokens/s) | 34.3, 30.2 | 29.9, 28.8 | 52.3, 53.0 | 53.6, 56.0 |

Nano finishes twice as many turns, the 35B 13 % more. A reply of Nano while no prompt waits is about 9 % slower; before,
that was 23 s of replies in a run, after it 113 to 119, so more replies are written side by side then.

**The 35B** (UD-Q4_K_XL, `--ram 40G`, no drafts, one usage profile, the same machine, in turn) is level or up to 4 %
faster but in one case. Cold prompts, seconds, two in each of two loads: 1000 tokens 0.71, 0.57; 0.70, 0.56 before and
0.70, 0.55; 0.67, 0.54 after; 6000 2.42, 2.30; 2.40, 2.30 and 2.43, 2.26; 2.42, 2.27; 16 000 5.81, 5.66; 5.80,
5.66 and 5.75, 5.62; 5.74, 5.61. One request's decode is the same. **The first long prompt after a stretch of
decode is 3 to 4 % slower**: 6347 tokens at 2553 to 2575 tokens/s before and 2411 to 2502 after (seven loads of
each), the second, of 6322, about 1 %. Its cause is not found. The CPU's price is wrong there for the first two
layers (2.2 ms told, 12.6 taken), since it is fitted to the short steps before; a price with a point for every number of rows
an expert mended that, gained nothing here and made Nano's 1000 tokens slower (0.89 s to between 0.94 and 1.41),
so it is left out.

**Machine B** (`--ram 12G`, six of ten experts on the drive, split by layers at 26), new texts, two in each of two
loads: 3000 tokens 13.9, 12.3; 13.7, 12.3 s before and 13.5, 11.5; 13.6, 11.6 after; 6000 14.4, 14.0; 14.3, 14.0 and
13.7, 12.8; 13.4, 12.9; 9000 15.8, 15.6; 15.7, 15.7 and 14.5, 14.3; 14.5, 14.4. A chunk of 8192 rows makes
such a prompt one group, so the cards no longer overlap; it costs nothing here, where the drive is what a prompt
waits for. With every expert in RAM it was not measured.

**Flash-Next** (IQ2_S with Q2_0 experts, without a many-row kernel; the RTX 4070 alone, `--devices 0 --ram 12G
--context 65536 --drafters none`, a fresh prompt cache, one uncounted prompt, A B A B of 12631e86e against the branch at
426aea43) reads 300, 2000, 6000 and 12 000 new tokens in median 5.94, 11.23, 15.83 and 19.75 s before and 6.15, 11.58,
16.17 and 20.08 s after (the runs and their load are in the pull request's hand-back; 200 tokens of decode after 12 000
were 5.7 and 12.0 before against 13.8 and 7.4 tok/s after, as the RAM tier's hits varied). Vulkan, AMD's cards, a single
card of machine B, and two cards with every expert in RAM were not measured.

**The answers**: the first token's logprobs behind 40 prompts of 300 to 24 500 tokens, cold and behind 8000. The best token is
the same in all 40. Those within 7 nats differ by 0.022 at the median and 0.18 at 95 % from the build
before, whose own two loads differ by 0.019 and 0.16, since the clock decides which products the CPU
computes. A fact hidden in the text is found at all eight lengths. Of the 57 rows at the top of this page 56 have
llama.cpp's best token.

**A fault that these answers did not show.** The first version ended a layer as soon as its experts were computed.
Were they done before the last micro-batch was enqueued, that one wrote its rows of the output after the experts' sums had
gone in, and those rows had no routed experts. It takes a layer whose experts are nearly all in VRAM, which the real file does not
have on this card; made-up models with every expert in VRAM gave first tokens 0.4 to 1.5 of the RMS off. A review
found it (`a_pass_with_every_expert_in_vram_answers_as_steps_do`).

**What went wrong on the way.** The CPU was not to compute an expert that a guess had already brought to the card.
Every guess then looked right, the store guessed more, and short prompts waited for the uploads: 38 tokens
took 0.47 s instead of 0.32, 300 tokens 1.3 to 1.4 instead of 0.94, and the 35B read a short prompt behind a long
one a third slower. The long prompts, which the change was made for, did not show it. It is out again, as is
guessing the hottest experts first, which gained nothing.

**What is left** at 24 500 tokens, of 9.7 s on the device: the dense int8 products 3.3, the experts 3.1, attention
1.0 (nsys, one run). At 6000 it is busy for 2.3 of the 2.6 s, at 1000 for 0.4 of 1.0: there the wait for
experts is left.

## Images

2026-12-30, the branch of (#0) on 2d9da12b. `mmproj-BF16.gguf` (30 blocks of 2048, 3.14 GiB) with the kernels
of the `pixtral` tower ([images.md](../architecture/images.md#pixtrals-projector)).

**The rows** of the real tower on a picture of 280 x 224 pixels (87 rows) against the exact CPU reference, relative
root of the squared differences. The reference with the device's f16 operands is 6.9e-3 from it, and three
times that and 1e-3 is allowed (2.2e-2):

| | CUDA | Vulkan | Vulkan from CUDA |
| --- | ---: | ---: | ---: |
| RTX 4070 and RTX 3060 | 7.7e-3 | 6.1e-3 | 3.4e-3 |
| RTX 5060 Ti | 8.5e-3 | 7.7e-3 | 1.9e-3 |

**What a picture's pixels are rounded to matters.** Resized to 308 x 308 and rounded to bytes, as the other
projectors have it, a photo's rows were 0.146 from those of the unrounded pixels and a text's 0.036. llama.cpp's
own CPU roundings carry the same rows 0.050 and 0.058. So the pixels stay `f32`, as llama.cpp keeps them.

**Real pictures**, machine A, `--ram 44G --context 65536`, no drafts, greedy, `reasoning_effort` low. Five
questions with one answer: the door code on a sign, the number of green circles among orange squares, the month with the
most rain in a bar chart and its value, a photo (Apollo 17's Earth), and shape and colour of two pictures in
one message; and line 17 of a page of 24 lines of six words. All are right with CUDA and the tower's weights
in RAM, with CUDA and them in VRAM, and with Vulkan. `real_images` (a red circle and a blue square, asked in
English and in German) has the same right answers with CUDA and with Vulkan.

**A picture of 1000 x 1000 pixels** is 36 x 36 cells and 35 line ends, 1331 tokens, in a prompt of 1370. Each picture was
sent twice behind different words: the first time the tower runs, the second time its rows are in the image store, so
the difference is the tower. Shared with builds, load average 4 to 12:

| | CUDA, weights in RAM (default) | CUDA, weights in VRAM | Vulkan, weights in RAM |
| --- | ---: | ---: | ---: |
| First token, new picture (s) | 2.6 to 2.9 | 2.7 to 3.1 | 4.1 to 4.4 |
| First token, rows in the store (s) | 1.9 to 2.0 | 2.0 to 2.2 | 2.6 to 2.8 |
| The tower (s) | 0.73 to 0.85 | 0.71 to 0.88 | 1.5 to 1.7 |
| VRAM of the tower | 684 MiB | 3.61 GiB | 683 MiB |
| Expert slots (CUDA without `--mmproj`: 2968) | 2744 | 1792 | 2800 |

- On CUDA the upload of the weights is hidden behind the pass even at PCIe 4.0 x4, so the RAM home costs no time
  here and leaves 952 more slots. Vulkan uploads in the queue of the pass, which adds to it.
- The tower's RAM is within `--ram`: 3.14 GiB of page-locked memory.
- **Text prompts are as before.** Without `--mmproj` base and branch have the same 2968 slots, and on made-up models the
  same 768 greedy tokens for 12 prompts.

**The picture behind the text, and drafts.** The model's own template moves a turn's one picture that comes last to
its front, so both orders are the same prompt (540, 461, 696, 1287, 516 and 1360 tokens). The five questions and the page asked
that way, one in German and two that ask for about 150 words on a picture, in one load without drafts and two with the
MTP block (2604 slots): the answers are right in all three, but for the two long ones of the first load with
drafts, which had spent their 700 tokens thinking (with 1600 they are right). Drafts are taken behind a picture
about as often as without one, though the block reads its cells as the pad token:

| Drafts accepted, of those verified | first load | second load |
| --- | ---: | ---: |
| Eight short answers about a picture | 65 % of 271 | 69 % of 269 |
| Three longer ones | 67 % of 1114 | 72 % of 1148 |
| A text without a picture | 68 % of 210 | 61 % of 228 |

The answers part from those without drafts at near ties, as they do without a picture (above). Drafts behind a
picture were not run on Vulkan.

**The attention on tiles** in shared memory (`tower_attention_tile_d128`, for devices without cooperative matrices), the
load's check of 2001 patches and 16 heads, old and new kernel three times in turn: with the query in f16 pairs
in place of `f32` 3.7 ms instead of 5.8 on the RTX 4070 and 7.5 instead of 12.9 on the RTX 3060. The cooperative
matrices take 1.7 and 3.4 ms. The integrated Intel GPU of machine A runs the tiles and passes the kernels' tests.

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

## The model on two drives

2027-01-01, machine B (RTX 4070 and RTX 3060, 31 GiB of RAM), UD-Q4_K_XL, `--split layer --shares 0.65,0.35 --ram 8G
--context 131072 --drafters none`: 24 % of the experts that VRAM does not hold are in RAM, the rest is read from the drive.
The model lies on a Transcend 110S, its copy on a Crucial P3 Plus (`--model-copy`, #542). Exclusive runs, every one from the
same usage profile, load average 3 to 11 (the servers' own work in it).

**The drives add up.** Direct reads of 1.25 MiB at random places of the 46 GiB file, GB/s:

| In flight at each | Transcend alone | Crucial alone | both at once |
| ---: | ---: | ---: | ---: |
| 1 | 0.82 | 0.61 | 1.50 |
| 2 | 1.15 | 1.05 | 2.31 |
| 4 | 1.21 | 1.21 | 2.45 |
| 8 | 1.22 | 1.23 | 2.44 |
| 16 | 1.21 | 1.13 | 2.33 |

(The Crucial gave 2.0 within one stretch of 8 GiB: over the whole file it is no faster than the other.)

Without and with the copy, in turn, two rounds (the second the other way round, after the merge of #649):

| | without the copy | with it |
| --- | ---: | ---: |
| First token of a cold prompt of 1843 tokens (s) | 15.8, 15.9 | 9.1, 8.6 |
| First token of a cold prompt of 14 270 tokens (s) | 23.4, 23.5 | 14.7, 14.3 |
| Decode behind it, one reply (tokens/s) | 15.7, 15.7 | 20.3, 19.7 |
| One agent, two turns (turns a minute) | 2.28, 2.27 | 3.76, 3.74 |
| Four agents, two turns each (turns a minute) | 2.50, 2.47 | 3.97, 4.08 |
| Median first token of the four agents (s) | 70.8, 71.9 | 40.0, 36.6 |
| Ready after (s) | 41.6, 42.2 | 27.7, 28.0 |

Each drive is at its rate while it is asked (1.2 and 1.0 to 1.2 GB/s), and the steps still wait for both of them most of
the time. The replies are the same in both (all 20).

**Without a copy** the reader measures the drive anew all the same: it took the time of a MiB under load 4 to 45 times too
long (3000 to 45 000 us on drives of 870 to 950) and now reads 700 to 1200. Two policies go by it: how the prompt cache is weighed
against the experts in RAM, and how far reads go ahead of their router. The 35B (IQ3_XXS, the RTX 4070 alone,
`--ram 8G`, no drafter), which hardly reads the drive, is level, `dev/0.2` against this change, A B B A: the first prompt of
15 232 tokens 5.78 and 5.82 s before, 5.61 and 5.76 s after, the next three 4.42 to 4.54 and 4.40 to 4.47 s; in an earlier
A B B A four agents 33.6 and 34.0 turns a minute before, 34.8 and 35.0 after.
Nano, which reads 300 GB in such a run, does not get slower either (the setup of the table above without the copy, three turns an
agent, B A and A B, `dev/0.2` with #652): a cold prompt of 14 270 tokens 24.0 and 24.1 s before, 24.1 and 24.1 after; four
agents 2.43 and 2.43 turns a minute before, 2.46 and 2.51 after, with a median first token of 75.5 and 76.3 s before, 76.3 and
74.3 after. The tier in RAM (7.65 GB) and the cells from the prompt cache are the same. What changed is the reading ahead: 20 GB
of 309 instead of 9 of 314.

**What the first tries taught about measuring a drive.** The reader sends a read to the drive that will have it first, by
what it measured of each. Two builds left the second drive with 0.3 and 3 % of the bytes. A chunk of 4 to 28 KiB (an
expert's smallest matrix, the last piece of a guess) takes as long as a far larger one: by its bytes the drive looked dozens of
times slower. And the first chunk of a burst that came back last counted as one that had had the drive to itself. The
reader before this change had both faults and took numbers 4 to 45 times too slow; it still shared the work, as it forgot
them after a second. Bursts of 24 reads over both drives: 1.62 to 2.0 GB/s before, 1.95 to 2.1 now; of 450: 2.1 in both.

### A copy that Ares makes itself

2027-01-02, the same machine, cards and options; `--model-copy` names an empty directory (#542). What Nano reads while it runs is
47.9 GB (44.6 GiB). Four agents, two turns each, exclusive runs from one usage profile, turns a minute:

| | model on the Transcend (TLC), copy on the Crucial (QLC, 80 % full) | model on the Crucial, copy on the Transcend |
| --- | ---: | ---: |
| One drive | 2.47, 2.44 | 2.53 |
| While the copy is made, from nothing (to 10, 18 and 21 GB) | 2.54 | 3.10 (at most 15 % of the model's drive), 3.25 (50 %) |
| The next load, while it goes on from 10 to 19 GB | 2.92 | not run |
| A load with the copy complete | 3.91, 3.99 (ready after 29.2, 26.8 s) | not run |
| The copy made by hand | 4.12, 4.05 (25.3, 26.8 s) | not run |

- **How long it takes** is the new drive's speed. The Transcend took 110 to 135 MB/s while the agents ran and 165 after them, 73
  for the last 20 GB. The Crucial writes 25 to 65 MB/s, whoever writes (`dd` 38 to 57): about 20 minutes for the whole.
- **A drive that writes is a bad one to read from.** At first reads went to the Crucial between its writes: four agents made 2.06
  turns a minute while the copy grew, fewer than with one drive (2.47), and waited for the file twice as long. Now no read goes
  to a copy while a batch is written to it.
- **A share of whose time.** The copying was first bound to 15 % of its own time. Behind a busy model each of its reads waits
  20 ms, so the rest was as long again six times over: 10 MB/s. It is bound now by what its reads cost the model's drive, at the
  pace that drive shows under load, and has four reads there at once.
- **After many writes the Crucial reads slower for some minutes**, copies made by hand and by Ares alike: the first run of a hold
  got 0.57 to 0.83 GB/s from it, later ones 0.9 to 1.1.
- **Written in pieces of 512 KiB the copy read slower:** each became an extent of its own on btrfs, an expert's matrix lay in
  four, and random reads of 1.25 MiB gave 0.85 GB/s against 1.07 from the hand-made copy (four agents 3.68 and 3.81 turns a
  minute against 4.02 and 3.93). Ares writes up to 4 MiB at once now, a matrix as a whole, and the drive gives 1.03 and
  1.05 GB/s against 1.10 and 1.10 (the last two rows of the table; that copy was finished without the server, by the same code).
- **The 35B (IQ3_XXS, one RTX 4070), which hardly reads its drive,** pays while the copy is made: four agents 35.4 to 36.0 turns a
  minute in the first run after the load and 36.5 to 37.8 in the second, against 37.4 to 37.5 and 37.5 to 38.0 without; a cold
  prompt of 15 232 tokens 4.8 to 5.0 s against 4.5 and 4.6. 15 and 50 % of the drive gave the same.
- **Crash and damage,** tried with the 35B (34.4 GB with its n-gram table): killed (`SIGKILL`) after 6 GB, the next load compared what
  the record had and went on; all 131 053 pieces are the model's bytes. A stop in order needs no comparing. A byte turned over by
  another program was found by the next load: that piece was copied again, and the copy was whole 19 s after the load.
- **An unload in the middle of the copying** (2027-01-02, after the review; the 35B alone on the RTX 4070, its copy and the prompt
  cache of 15 275 tokens both on the Transcend, one exclusive run, P without `--model-copy` and M with it in the order P M M P P M):

  | Seconds | without | with |
  | --- | ---: | ---: |
  | Unload | 0.45, 0.52, 0.45 | 0.46, 0.56, 0.53 |
  | Load right after it | 10.6, 10.9, 11.4 | 10.2, 8.8, 9.6 |
  | Switch to another model (Qwen3.5-0.8B), to its first token | 2.26, 2.23, 2.20 | 2.19, 2.07, 2.19 |
  | `SIGTERM` after a cold prompt, to the end of the process | 0.82, 0.82, 0.82 | 0.77, 0.77, 0.77 |
  | First token of a turn whose history comes from the SSD cache | 0.31, 0.34, 0.37 | 0.43, 0.42, 0.44 |
  | The same after the reload | 0.38, 0.37, 0.47 | 0.37, 0.40, 0.34 |

  Every load found what the one before had copied. A drive that answers late was only made up (a sync of 3 s in the tests of
  `ares-io`): neither the unload nor the next load waits for it.
