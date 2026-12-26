# The indexer's kinds: the prototype's times

For the design in [architecture/indexer.md](../architecture/indexer.md). `qsa_select_bench` (an example of
`ares-cuda`) at `39ecbeae` against prototypes on it, release builds, 2026-12-26, two shared GPU jobs:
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
