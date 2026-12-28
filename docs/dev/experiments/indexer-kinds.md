# The indexer's kinds, timed

For the design in [architecture/indexer.md](../architecture/indexer.md): the finished kernels against the ones before,
and the prototype that decided their form.

## The finished kernels (2026-12-27)

Under the exclusive lock (load 5.3 falling to 1.0), release builds, `39ecbeae` (old) and the branch (new) in turn, twice.
`qsa_select_bench` on CUDA, `vk_mixture_bench` on Vulkan. Microseconds a layer.

**Qwen4, few rows, CUDA**, scores and selection together: no difference beyond the runs' own.

| Card | Cells | 1 row: old | new | 4 rows: old | new |
| --- | ---: | --- | --- | --- | --- |
| RTX 4070 | 16 384 | 14.6, 14.3 | 14.6, 14.3 | 16.4, 16.1 | 16.8, 16.2 |
| | 131 072 | 45.8, 44.5 | 46.8, 45.5 | 66.0, 63.9 | 67.1, 65.0 |
| | 524 288 | 109.8, 108.4 | 109.6, 109.6 | 178.4, 174.3 | 177.9, 177.7 |
| RTX 3060 | 16 384 | 22.5, 21.8 | 21.5, 21.8 | 33.0, 31.2 | 31.0, 31.5 |
| | 131 072 | 83.5, 77.6 | 79.6, 74.8 | 131.6, 122.9 | 118.8, 119.8 |
| | 524 288 | 191.5, 173.3 | 172.8, 173.8 | 350.0, 325.1 | 322.6, 323.8 |

**Qwen4, 64 rows of a prompt, CUDA**, the selection alone, which goes through the chunks now:

| Card | 262 144 cells: old | new | 524 288 cells: old | new |
| --- | --- | --- | --- | --- |
| RTX 4070 | 133.9, 129.2 | 91.1, 91.1 | 282.6, 275.5 | 159.7, 159.7 |
| RTX 3060 | 328.7, 320.5 | 199.7, 195.6 | 624.6, 627.7 | 304.1, 306.2 |

**The selection on Vulkan**, before and with its chunks (both runs agree within 1 %):

| Shape | Cells | Rows | RTX 4070: before | chunks | RTX 3060: before | chunks |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen4 | 8192 | 1 | 16 | 16 | 21 | 21 |
| Qwen4 | 262 144 | 1 | 295 | 86 | 371 | 113 |
| Qwen4 | 262 144 | 4 | 316 | 88 | 385 | 119 |
| Qwen4 | 262 144 | 64 | 382 | 312 | 887 | 689 |
| Qwen4 | 1 048 576 | 1 | 1159 | 168 | 1441 | 217 |
| Single cells | 131 072 | 1 | 590 | 261 | 734 | 333 |
| Single cells | 1 048 576 | 1 | 4613 | 323 | 10 900 | 501 |

**Single cells with weighted scores, CUDA** (4 heads of 128, 2048 picks, 75 to 84 % of the scores negative, every pick
compared with a sort of the scores: none wrong):

| Cells | Rows | RTX 4070: scores | selection | RTX 3060: scores | selection |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 20 000 | 1 | 13.6 | 25.3 | 28.9 | 36.6 |
| 20 000 | 4 | 25.9 | 26.3 | 62.0 | 38.4 |
| 131 072 | 1 | 79.2 | 52.7 | 143.1 | 74.2 |
| 131 072 | 4 | 144.6 | 57.1 | 289.3 | 89.1 |
| 1 000 000 | 1 | 576.5 | 77.6 | 1037.3 | 136.7 |
| 1 000 000 | 4 | 1008.4 | 130.6 | 1929.2 | 265.0 |
| 131 072 | 64 | 1615.9 | 193.5 | 3766.3 | 486.4 |
| 262 144 | 64 | 3541.0 | 361.5 | 7798.8 | 842.8 |

**Seen beside it, not changed here:** the block scores of a decode step on Vulkan take 13 times CUDA's for one row
(388 us against 29 for Qwen4 at 262 144 cells on the RTX 4070) and four times as long again for four rows (1500 against
55), while the kernel of a prompt's rows takes 613 for 64 of them. That kernel gives a row the same bits whatever rows
are beside it, so a decode step could take it. It would change the last bits of Vulkan's scores.

**The 35B** (Swift IQ3_XXS, all experts in VRAM of the RTX 4070 and the RTX 3060 together,
`qwen4exp_run --rows 2048 --cells 147456`), old and new in turn, two rounds, loads 1.2 to 3.2. Median milliseconds a step, 96 steps:

| Context | Rows a step | Old | New |
| ---: | ---: | --- | --- |
| 8000 | 1 | 10.44, 10.43 | 9.99, 9.92 |
| 8000 | 4 | 17.35, 17.37 | 17.04, 16.91 |
| 140 000 | 1 | 10.76, 10.74 | 10.15, 10.10 |
| 140 000 | 4 | 20.59, 17.98 | 17.46, 17.42 |

Reading the 140 000 tokens took 109 and 90 s with the old build and 90 and 90 with the new one; the first of the four
read the n-gram table's file from a cold drive. So prompts are level, and a decode step is 2 to 6 % shorter: it no longer
sends the ranges its selection writes, which with room for 2048 rows are 12.6 MB a step and a device. A part with room
for fewer rows sent fewer.

**The same bits:** the same model at 6000 and 33 000 cells, `--serve stream`, four steps of eight rows of a text each and
then 32 greedy tokens (`--divergence`): the logits as f32 and the tokens are those of the old build byte for byte, as
those of a second run of the old build are.

## The prototype (2026-12-26)

`qsa_select_bench` (an example of `ares-cuda`) at `39ecbeae` against prototypes on it, release builds, 2026-12-26, two shared GPU jobs:
builds could run beside them (loads 4.1 falling to 2.6, and 3.7), so differences of a few percent say
nothing. Keys in f16, times in microseconds a layer, the best burst of eight.

**Qwen4's shape** (4 heads of 128, blocks of 4, 2048 cells), three runs of each build in turn. *Key* is the new order of
scores alone. *All* is the key, the rounds and the weights as a compiled form.

| Card | Cells | Rows | Scores: old | Scores: all | Selection: old | Selection: key | Selection: all |
| --- | ---: | ---: | --- | --- | --- | --- | --- |
| RTX 4070 | 131 072 | 1 | 22.2 to 22.9 | 22.2 to 22.4 | 24.0 to 26.7 | 24.8 to 26.8 | 25.1 to 25.7 |
| | 131 072 | 4 | 41.3 to 44.7 | 41.9 to 42.5 | 24.2 to 26.9 | 25.1 to 27.0 | 25.3 to 25.9 |
| | 524 288 | 1 | 77.5 to 78.5 | 77.7 to 77.9 | 30.4 to 33.7 | 31.4 to 33.9 | 31.0 to 31.7 |
| | 524 288 | 4 | 131.1 to 141.9 | 133.1 to 135.2 | 35.3 to 38.7 | 36.4 to 38.9 | 35.8 to 36.6 |
| RTX 3060 | 131 072 | 1 | 37.8 to 40.3 | 37.8 | 36.2 to 38.8 | 35.8 to 37.1 | 37.1 to 37.7 |
| | 131 072 | 4 | 82.6 to 88.1 | 82.5 to 82.7 | 37.1 to 39.6 | 37.1 to 37.3 | 37.7 to 37.9 |
| | 524 288 | 1 | 127.5 to 127.6 | 127.4 to 127.6 | 42.7 | 43.2 | 42.7 to 43.3 |
| | 524 288 | 4 | 267.9 to 268.2 | 268.1 to 268.3 | 56.9 to 58.5 | 58.1 to 60.1 | 57.3 to 60.8 |

**Weights as a plain argument**, 1.0 for every head of Qwen4 (the first prototype, not taken): the
scores of four rows took 74.1 in place of 41.0 to 44.9 at 131 072 cells and 254 in place of 142 at 524 288 on the
RTX 4070, 134 to 135 in place of 82 to 88 and 466 in place of 266 on the RTX 3060; one row 8 to 9 % more
at 524 288 cells on both.

**Single cells with weighted scores** (4 heads of 128, 2048 picks), the prototype taken:

| Cells | Rows | RTX 4070: scores | selection | RTX 3060: scores | selection |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 20 000 | 1 | 17.2 | 25.3 | 28.9 | 36.0 |
| 20 000 | 4 | 31.6 | 26.2 | 61.7 | 37.2 |
| 131 072 | 1 | 79.1 | 51.7 | 142.8 | 71.2 |
| 131 072 | 4 | 144.6 | 57.9 | 288.9 | 85.2 |
| 262 144 | 1 | 154.0 | 53.4 | 260.6 | 71.4 |
| 262 144 | 4 | 274.7 | 66.0 | 518.7 | 117.8 |
| 1 000 000 | 1 | 575.7 | 78.6 | 990.8 | 133.0 |
| 1 000 000 | 4 | 957.6 | 127.1 | 1920.4 | 265.1 |

**64 rows at once**, the selection with a block of threads a row (today) and in chunks:

| Shape | Cells | RTX 4070: a row | chunks | RTX 3060: a row | chunks |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen4 | 262 144 | 151 | 103 | 330 | 197 |
| Qwen4 | 524 288 | 285 | 145 | 637 | 304 |
| Single cells | 131 072 | 294 | 223 | 650 | 488 |
| Single cells | 262 144 | 928 | 391 | 1272 | 833 |

The scores of those 64 rows of single cells take 1603 at 131 072 cells on the RTX 4070 and 3762 on the
RTX 3060.

**DeepSeek's shape** (32 heads of 128, 512 picks) through the wide kernel, one row on the RTX 4070: scores 411 at
65 536 keys and 2863 at 524 288, selection 33 and 47.

**The picks** were compared with a sort of the scores the kernel wrote: no row of any run differed (1, 3, 4 and 64
rows, 5000 to 1 000 000 cells, 60 to 88 % of the scores negative; 32 x 128 with nearly all of them).
