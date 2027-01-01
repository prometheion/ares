# The experts of prompts: one loop, bytes, and where the time went (2027-01-01)

The many-row expert kernels (`kernels/expertrows*`) multiplied f16 with f32 sums for every weight type.
EssEnn's prototype for MXFP4 (`expertrows_b.cu`, #444) showed int8 a third faster. The question here: which
other formats gain, and why a layer of 4096 rows takes more than twice one of 2048.

**Most of the gain is not int8.** Three things held the kernels, in this order: how the weights were
loaded, how down was cut, and the memory traffic of the rows' sums. With those mended f16 alone is 16 to 38 %
faster from 128 rows on for the i-quants and Q6_K; bytes take up to half off the time of 2048 rows and more.

## The bench

One layer of Qwen4-35B-A3B (2048 x 512, 256 experts, 8 a row), a real layer's experts of each type in
VRAM, picks drawn with a popularity spread, made-up rows with two large dimensions. Microseconds of gate and
up plus down, each with its best tile, the fastest of five runs of three to five launches by the card's own events.
Shared with builds (load average 8 to 11). "First" are the kernels until now.

RTX 4070:

| Type | Rows | First | f16, written once | Bytes |
| --- | ---: | ---: | ---: | ---: |
| IQ3_S | 16 | 407 | 323 (-21 %) | |
| | 128 | 952 | 725 (-24 %) | 776 |
| | 512 | 1639 | 1220 (-26 %) | 1075 (-34 %) |
| | 2048 | 4167 | 2775 (-33 %) | 2171 (-48 %) |
| | 8192 | 13898 | 10845 (-22 %) | 8032 (-42 %) |
| IQ3_XXS | 512 | 1617 | 1241 (-23 %) | 1048 (-35 %) |
| | 2048 | 3633 | 2696 (-26 %) | 2131 (-41 %) |
| | 8192 | 12600 | 10581 (-16 %) | 7688 (-39 %) |
| IQ2_S | 512 | 1748 | 1148 (-34 %) | 1078 (-38 %) |
| | 2048 | 4240 | 2636 (-38 %) | 2109 (-50 %) |
| | 8192 | 13590 | 10419 (-23 %) | 7808 (-43 %) |
| Q4_K | 512 | 1349 | 1265 (-6 %) | 1038 (-23 %) |
| | 2048 | 3382 | 2706 (-20 %) | 2032 (-40 %) |
| | 8192 | 11452 | 10516 (-8 %) | 7508 (-34 %) |
| Q6_K | 16 | 829 | 576 (-31 %) | |
| | 512 | 2397 | 1816 (-24 %) | 1724 (-28 %) |
| | 2048 | 5024 | 3366 (-33 %) | 3045 (-39 %) |
| | 8192 | 16464 | 12224 (-26 %) | 11107 (-33 %) |
| Q8_0 | 512 | 2266 | 2308 (+2 %) | 1989 (-12 %) |
| | 2048 | 4182 | 3724 (-11 %) | 2729 (-35 %) |
| | 8192 | 13302 | 13206 (-1 %) | 9109 (-32 %) |

RTX 3060:

| Type | Rows | First | f16, written once | Bytes |
| --- | ---: | ---: | ---: | ---: |
| IQ3_S | 16 | 944 | 625 (-34 %) | |
| | 512 | 3821 | 2797 (-27 %) | 2474 (-35 %) |
| | 2048 | 10554 | 7088 (-33 %) | 5607 (-47 %) |
| | 8192 | 34113 | 25352 (-26 %) | 18336 (-46 %) |
| IQ3_XXS | 2048 | 9050 | 6869 (-24 %) | 5406 (-40 %) |
| IQ2_S | 2048 | 10020 | 6732 (-33 %) | 5393 (-46 %) |
| Q4_K | 512 | 2733 | 2868 (+5 %) | 2199 (-20 %) |
| | 2048 | 7405 | 7135 (-4 %) | 5134 (-31 %) |
| | 8192 | 26006 | 25485 (-2 %) | 16607 (-36 %) |
| Q6_K | 16 | 1123 | 942 (-16 %) | |
| | 2048 | 11368 | 8698 (-23 %) | 8053 (-29 %) |
| | 8192 | 39458 | 30672 (-22 %) | 27926 (-29 %) |
| Q8_0 | 512 | 3839 | 4425 (+15 %) | 3269 (-15 %) |
| | 2048 | 8821 | 10032 (+14 %) | 6700 (-24 %) |
| | 8192 | 30378 | 34557 (+14 %) | 23823 (-22 %) |

Q8_0 on the RTX 3060 is why the first kernels stay, and why the choice is measured.

Bytes do not pay below about ten pairs an expert (320 rows here): the weights' loads and the decoding, which
both forms share, are the time there. At 16 rows the experts that are picked hold 116 MB of IQ3_S, 242 us at the
card's 479 GB/s: 323 is near what there is to have.

## Steps of 9 to 64 rows

What several agents' replies make. f16 alone; microseconds of the bench's layer, first / written once:

| Rows | 4070 IQ3_S | 4070 Q6_K | 3060 IQ3_S | 3060 Q6_K |
| ---: | ---: | ---: | ---: | ---: |
| 8 | 219 / 196 | 479 / 337 | 552 / 385 | 646 / 551 |
| 9 | 262 / 211 | 530 / 378 | 628 / 404 | 708 / 586 |
| 16 | 433 / 337 | 851 / 587 | 1006 / 619 | 1123 / 938 |
| 32 | 568 / 457 | 1150 / 788 | 1347 / 850 | 1541 / 1283 |
| 64 | 748 / 578 | 1597 / 1104 | 1665 / 1175 | 2212 / 1800 |

In the model (35B IQ3_XXS, RTX 4070, `qwen4exp_run --prefill --breakdown` on code, experts in VRAM, second
reading, in turn twice, the undisturbed one of each, load average 5 to 12), milliseconds of a step and the experts' part:

| Rows | First | Measured choice | Tokens/s |
| ---: | ---: | ---: | ---: |
| 16 | 30.7 (14.3) | 26.8 (10.4) | 520, 595 |
| 32 | 35.4 (19.3) | 30.3 (14.2) | 901, 1052 |
| 128 | 71.3 (35.6) | 66.8 (30.0) | 1787, 1905 |
| 512 | 169.0 (87.0) | 144.2 (63.0) | 3004, 3531 |

The experts cost in proportion to the experts picked now, near what reading them takes. What is left of the jump
past eight rows is the dense products (4.2 ms at 8 rows, 10.9 at 16).

## Whole prompts and agents

The server with dev/0.2 at df15c5c5 and with this change, RTX 4070 alone, `--kv q8 --ram 12G --parallel 4`, MTP drafts,
in turn, nothing else on the card and no builds (load average 4 to 8, left from before):

| 35B IQ3_XXS | Before | After |
| --- | --- | --- |
| First token of a cold prompt of 14 400 tokens, s | 5.47, 5.28, 5.23 | 4.90, 4.72, 4.84 (-9.5 %) |
| First token of 1800 new tokens behind it, s | 0.83, 0.84, 0.86 | 0.79, 0.82, 0.82 (-4 %) |
| Four agents, turns a minute | 38.5, 36.7, 38.3 | 39.5, 39.4, 40.3 (+5 %) |
| A step by the load's own measurement, ms at 16 / 64 / 256 rows | 29.0 / 47.8 / 94.0 | 27.8 / 45.0 / 86.4 |

**Q6_K gains nothing there:** it does not fit the machine's memory and waits for the drive. Three runs each: a cold prompt
11.19, 10.73, 10.66 s before and 10.68, 10.69, 10.73 after; four agents 6.35, 7.03, 7.20 turns a minute before and
7.40, 6.44, 7.19 after.

## What held the kernels

By taking parts away (IQ3_S, bytes with the first kernels' loads, 2048 rows, tiles of 64, gate and up):
1391 us whole; 1297 without the tensor cores' products; 1053 with every row of weights at one address; 1054
without decoding. So not the arithmetic, as the comments of 2026-11-11 already said of f16.

- **Loads.** A lane read 1 to 8 bytes of each field where it lies: nine load instructions a row and chunk, each
  touching a line for every row of the warp. Now the four lanes of a row read its block in 16-byte pieces, in order,
  and find the fields in shared memory.
- **Down** decoded each group of 32 weights in two lanes, each for its half, and scaled its sums every 64 values.
  In the loop of gate and up (chunks of 128, two strips of rows) it decodes once.
- **Sums.** See the next section.

## Why 4096 rows took more than twice 2048

The rows' sums are 64-bit integers, one for each value of each row, added to once a pick. The adds alone on an
RTX 4070, tiles of 64, widths of the 35B:

| Rows | Sums | 64-bit adds | In two words |
| ---: | ---: | ---: | ---: |
| 512 | 8 MB | 85 us | 60 us |
| 2048 | 34 MB | 338 us | 228 us |
| 8192 | 134 MB | 5760 us | 1964 us |

Past the 36 MB of L2 every add reads and writes memory: 17 times the time for four times the rows, 5.8 ms of the 8.4
down took. On the prototype's widths (Mistral 5 Nano) the same edge lies between 2048 and 4096 rows, with the
hidden values beside the sums. Cutting the rows is no cure: each cut reads all experts again with fewer rows an
expert. Halving the bytes is: nearly every add fits the low 32 bits, so the high word of a sum is touched only for
a carry or a large value. The 64 bits are the same in any order.

## Weights as bytes: how

An i32 sum needs one scale for all it adds, and a block's scale holds for 16 or 32 values. Three ways:

- **Exact sums, each block's scale on them:** four times the sums to convert and scale, which is what bounds
  the dense int8 kernels (`mm.cuh`). By those instruction counts slower than the way below; not built.
- **One scale for a chunk of 128, codes moved to it.** Taken. Any type's 32 codes, two scales and two minimums
  (`AresMmDec`) become bytes with one multiply-add for two codes in 16-bit halves, so the minimum is free. For MXFP4
  that is EssEnn's shift. The rounding is at most 1/254 of the largest value the chunk's blocks can hold.
- **A mixture of both:** not tried, since the second holds its bar.

## Quality

The 35B (IQ3_XXS), prompts read in steps of 128 rows with every missing expert uploaded; English prose, Rust, shell
and git output, German manual pages, 16 384 tokens each; the last row of every step (512 rows). KL in nats, means.
"Exact" is `Precision::Exact` with the first expert kernels: the dense products in f16 with f32 sums too.

| | to exact | to the first kernels | same first token as the first |
| --- | ---: | ---: | ---: |
| First again | | 0 | 100 % |
| First | 9.1e-3 | | |
| f16, written once | 9.2e-3 | 8.7e-3 | 96.3 % |
| Bytes | 1.04e-2 | 1.10e-2 | 95.7 % |

By depth (bytes to exact): 1.0e-2 up to 2048 tokens, 1.1e-2 to 4096, 9.4e-3 to 8192, 1.1e-2 to 16 384: it does not grow.
By text: prose 1.4e-2, code 8e-3, tool output 2.3e-3, German 1.7e-2 (the first kernels 1.3e-2, 9e-3, 2.1e-3, 1.2e-2).

**Nothing meets a bar of 0.007 on this model, the f16 kernels included.** Their products are 7e-4 from the exact
ones and the KL is that of int8 within a fifth: a router or the indexer at a near tie picks otherwise whatever
the size of the change. So KL cannot tell a small loss from none here. Bytes add 1.3e-3 to what the prompt has today
from its dense int8 products. Q6_K, to the first kernels, 3072 tokens of each text (96 rows): f16 8.5e-3, bytes 1.2e-2.

What does tell is how likely the texts' own next tokens are (every 16th, 4092 of them, paired; nats a token):

| | mean | minus the first | minus exact |
| --- | ---: | ---: | ---: |
| Exact | 1.4123 | +0.0028 ± 0.0028 | |
| First | 1.4095 | | -0.0028 ± 0.0028 |
| f16, written once | 1.4100 | +0.0005 ± 0.0027 | -0.0023 ± 0.0026 |
| Bytes | 1.4105 | +0.0010 ± 0.0029 | -0.0017 ± 0.0029 |

No difference beyond the noise; by text bytes are -0.004 (prose) to +0.007 (German) from the first kernels.

A layer's output is 2.2 to 3.4 % from today's on real experts with made-up rows that have two large dimensions, and
1.2 to 1.6 % from the exact one for all twelve types where the rows are bytes without a rest (`expert_rows`).

## Fell

- **Weights through shared memory with `cp.async`, two stages:** as few loads, but 32 KB a block: one or two blocks a
  multiprocessor, slower at large tiles. Held in registers until due it is one stage.
- **Blocks of 8 warps** (128 or 256 rows of weights on one stage of rows): 10 to 20 % slower nearly everywhere.
- **Tiles of 128 pairs:** registers spill, twice the time.
- **Down's items in the order of their rows,** so that the blocks at work add to rows that lie together: 4 % off down
  at 8192 rows on the RTX 4070, 3 to 15 % more at 2048, since each expert's weights come from memory again.
- **A block's first weights asked for before it reads its rows:** between 6 % faster and 9 % slower, without a pattern.
- **Loads from global memory beside the held ones** as a choice for bytes: never more than 3 % (down) or 6 %
  (gate and up of Q4_K on the RTX 3060) faster. One reader is enough.

## Other engines

Read in their sources, not run:

- **Strata 0.2.42** has both halves of this. For Turing and Volta f16 tiles of up to 192 rows an expert, whose
  weights four warps decode into a ring in shared memory for the eight that multiply
  (`strata_hmma_grouped_experts.cuh`). For windows of up to 64 rows int8 tiles of 16 rows for the K-quants, with the
  weights staged in 16-byte pieces and, where a code of 2 or 3 bits times its scale fits a byte, the scale
  folded into the code exactly (`moe_tc_kq_w64.cuh`). Exact sums, so four scalings where one scale a chunk needs one.
- **llama.cpp** gathers the rows of each expert and runs its dense product for one expert after the other
  (`ggml-cuda.cu`, `mmid.cu`).
- **Basalt 0.11**, for NVFP4 on the 50 series: one warp of a block fills stages of weights and rows in 16-byte pieces and
  runs ahead into the next item, and the blocks walk the items until none is left, so none pays a start twice
  (`expert_tma.cuh`). Ours pay it once for 256 rows of down; the ring would be the next thing to try.
