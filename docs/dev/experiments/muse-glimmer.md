# Muse Glimmer 1.5 30B: sliding-window prompt tiles, memory and the prompt kernel

Measurements of the `muse-glimmer` branch on 2026-12-19, on the development cards (RTX 4070
and RTX 3060, CUDA 13.5, `sm_86`/`sm_89`), against `8b770254`, the commit before the
sliding-window prompt tiles (`b1d142c5`). The Qwen3.5 prompt A/B and the long Muse prompts
were run in alternating order, A B A B, on the same machine; the one-minute loads at the
starts are noted for each set because other agents were compiling on the machine.

## Prompt kernel template: `ptxas -v` spill counts

`attention.cu` built with `nvcc -fatbin -O3 -std=c++17 --no-exceptions -Xptxas -v -gencode
arch=compute_86,code=sm_86 -gencode arch=compute_89,code=sm_89`; both `sm_86` and `sm_89`
gave the same numbers. Main is `8b770254`, the commit before the sliding-window prompt tiles;
the middle column is `ce1b22cc`, which had the sliding mask in every prompt kernel; the first
is the branch at head `b85c4346`, with the mask as a template parameter.

| Kernel | After: registers, spill stores / loads | `ce1b22cc`: registers, spill stores / loads | Main: registers, spill stores / loads |
| --- | --- | --- | --- |
| `ares_attn_d128_p128` (Muse, plain) | 213, 0 / 0 | 216, 0 / 0 | 213, 0 / 0 |
| `ares_attn_d128_p128i` (Muse, integer scores) | 229, 0 / 0 | 231, 0 / 0 | 229, 0 / 0 |
| `ares_attn_d128_p128s` (Muse, sliding) | 216, 0 / 0 | n/a | n/a |
| `ares_attn_d128_p128is` (Muse, sliding integer) | 231, 0 / 0 | n/a | n/a |
| `ares_attn_d256_p128` (qwen35, plain) | 255, 4 / 8 | 255, 16 / 20 | 255, 4 / 8 |
| `ares_attn_d256_p128i` (qwen35, integer scores) | 255, 8 / 16 | 255, 16 / 32 | 255, 8 / 16 |
| `ares_attn_d256_p128s` (sliding) | 255, 16 / 20 | n/a | n/a |
| `ares_attn_d256_p128is` (sliding integer) | 255, 16 / 32 | n/a | n/a |

The non-sliding prompt kernels, the ones every other model runs, have the registers and spills
they have on main: the template removes what `ce1b22cc` added (three registers at head size 128,
12 spill stores and 12 loads at head size 256) and no more. The sliding variants are new.
At Muse Glimmer's head size 128 no prompt kernel spilled then. Since 2027-01-01 a warp asks for all its
queries at once ([prompt-attention.md](prompt-attention.md)), and two of head size 128 spill two or
three registers each; whether that costs time there was not measured.

## Qwen3.5 prompt A/B (nothing slower)

Qwen3.5 0.8B `Q4_K_M` on device 0, `--context 32768`, raw `/v1/completions` of 10017 to
10018 fresh tokens (different first words, `cached 0`), `max_tokens: 1`, three requests a
run; `ares-base-8b` (`8b770254`) against `ares-current`, alternating rounds, loads 14.8 to
18.4 at the starts:

| Build | Round 1, tok/s | Round 2, tok/s | Round 3, tok/s | Median of nine |
| --- | --- | --- | --- | ---: |
| `8b770254` | 28591.7, 28205.1, 28276.6 | 27215.8, 26824.5, 26893.6 | 28691.4, 28161.2, 28295.9 | 28276.6 |
| branch | 28623.2, 28196.3, 28184.1 | 27190.9, 26772.1, 26919.5 | 28614.2, 28150.9, 28321.4 | 28196.3 |

The medians differ by 0.3 %, inside the spread between rounds (26772 to 28691 tok/s).

## Sliding-window prompt tiles: Muse Glimmer

`Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf` on the two cards, `--split tensor --context 65536`,
`--parallel 1`, raw `/v1/completions`, greedy 16 tokens. Fresh prompts with different first
words (`cached 0`), 4019 and 32780 tokens, alternating runs, loads 4.4 to 37.0 at the starts (other
builds on the machine: the medians compare runs that alternated under the same load, they are no quiet
absolute speeds):

| Prompt tokens | Build | Round 1, tok/s | Round 2, tok/s | Round 3, tok/s | Median |
| ---: | --- | ---: | ---: | ---: | ---: |
| 4019 | `8b770254` | 1028.6 | 1024.6 | 1028.0 | 1028 |
| 4019 | branch | 1218.1 | 1214.4 | 1208.0 | 1214 (+18.1 %) |
| 32780 | `8b770254` | 921.8 | 925.1 | 921.3 | 922 |
| 32780 | branch | 1130.9 | 1127.1 | 1129.3 | 1129 (+22.5 %) |

A short prompt step after a cached 2046-token prefix: the same request is extended by 52 or
57 tokens past the 2048-cell window (the step starts at cell 2046), loads 8.4 to 11.7 at
the starts, two alternating rounds:

| Step rows | `8b770254`, ms (steps) | branch, ms (steps) |
| ---: | --- | --- |
| 52 | 185.9, 305.5 | 165.1, 172.7 |
| 57 | 177.7, 309.7 | 166.1, 165.3 |

The sparse per-row plan launches about 104 attention items a layer; the sliding tiles
launch 28 to 42 with the shared prompt budget.

The attention layer alone, with `crates/cuda/examples/sliding_bench.rs` (Muse geometry:
head size 128, 2 KV heads, 16 query heads a KV head, window 2048, Q8 K and V, events over 200
launches after a 350 ms warm-up), rows starting at cell 2048: `Planner::sliding` against
`Planner::sparse` per row, and `Planner::sparse_alone` per row, which is how decode rows and
the rows of a draft window are planned (the pieces and the kernel of the row alone, so that
the bits do not depend on what else the step holds). The layer pools are as many as make the
launches of a run pass twice the card's L2 (58 pools of 1.26 MiB on the RTX 4070's 36 MiB, 8
on the RTX 3060, whose L2 the driver reports as 2 MiB), so that the reads come from memory on both cards. Release build,
2026-12-20 at load 20.9, quiet lock shared, one card at a time:

| Rows | Card | Sliding: items, us a layer | Sparse: items, us a layer | Sparse alone: items, us a layer | 39 sliding layers: sliding / sparse / alone, ms |
| ---: | --- | --- | --- | --- | --- |
| 16 | RTX 4070 | 44, 43.6 | 128, 127.0 | 256, 143.1 | 1.70 / 4.95 / 5.58 |
| 32 | RTX 4070 | 40, 57.2 | 128, 238.5 | 512, 276.0 | 2.23 / 9.30 / 10.76 |
| 52 | RTX 4070 | 42, 72.0 | 104, 432.3 | 832, 439.0 | 2.81 / 16.86 / 17.12 |
| 64 | RTX 4070 | 32, 91.5 | 128, 433.2 | 1024, 534.5 | 3.57 / 16.90 / 20.85 |
| 16 | RTX 3060 | 28, 86.5 | 64, 317.1 | 256, 333.3 | 3.37 / 12.37 / 13.00 |
| 32 | RTX 3060 | 24, 115.4 | 64, 608.1 | 512, 632.8 | 4.50 / 23.72 / 24.68 |
| 52 | RTX 3060 | 28, 144.4 | 104, 815.9 | 832, 1017.2 | 5.63 / 31.82 / 39.67 |
| 64 | RTX 3060 | 48, 219.6 | 128, 1014.1 | 1024, 1247.9 | 8.57 / 39.55 / 48.67 |

The sliding tile's budget share splits it into 2 to 6 pieces (items per tile and KV head)
on the two cards, so a short step fills the SMs instead of launching one block per row.

The rows that must be alone cannot take the sliding tiles. A 16-row draft window costs 0.6 ms
more over the 39 sliding layers than the plain per-row plan on either card (5.58 against 4.95
ms on the 4070, 13.00 against 12.37 ms on the 3060: 13 % and 5 % of the layers' attention),
a decode row (`--rows 1`) none (16 items either way, 36.2 us on the 4070 and 49.6 us on the
3060). What this is worth in a whole DFlash step, and whether the alone budget needs to be
cheaper on a small card, is for the end-to-end A/B of the next stage (alternating runs of
`b1d142c5` and the head, Muse UD-IQ2_XXS on the 3060 alone). The first version of the example
used 8 pools on both cards; they hold 10.6 MiB, which misses the 3060's L2 and not the 4070's
36 MiB, and the 4070 numbers above are within 3 % of the ones that version gave (32 rows: sliding
57.0 against 57.2 us, sparse 234.7 against 238.5; 52 rows: 71.8 against 72.0 and 425.3 against
432.3), so nothing in the speed-up rests on the cache.

## VRAM, load and unload

Muse Glimmer `UD-Q4_K_XL` on the two cards, tensor split, `--parallel 1`, one sequence:

| `--context` | Card | Weights | Sliding rings (per sequence) | K/V pages | Step scratch | Taken | Load, weights / since start | Unload |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 65536 | RTX 4070 | 8.06 GiB | 30.7 MiB | 272.5 MiB | 168.0 MiB | 8.57 GiB | 15.5 / 17.1 s | 296 ms |
| 65536 | RTX 3060 | 5.84 GiB | 23.7 MiB | 170.3 MiB | 124.1 MiB | 6.20 GiB | 12.2 s upload | |
| 524288 | RTX 4070 | 8.05 GiB | 30.7 MiB | 2.13 GiB | 168.0 MiB | 10.41 GiB | 17.9 / 21.8 s | 422 ms |
| 524288 | RTX 3060 | 5.85 GiB | 23.7 MiB | 1.33 GiB | 124.1 MiB | 7.38 GiB | 14.1 s upload | |

The rings are fixed per sequence (21 pages, 54.4 MiB together at `max_rows` 512 when these
rows were measured; the guard tile they had is gone, so they are 20 pages and 51.8 MiB now, and
the rows' rings 29.2 and 22.6 MiB); only the
13 global layers' pages grow with context (4.2 MiB per 1000 tokens on the 4070, 2.6 on the
3060). At 524288 cells the cards have 1.10 and 4.20 GiB free; at 1M context the 4070's
K/V pages would double to 4.26 GiB and no longer fit the 12 GiB card beside its weights.
The weights upload runs on both cards in parallel; a first load from the page cache took
15.5 to 17.9 s, a stop and release 296 to 422 ms.

## Rings with every format of K and V (2026-12-23, #496)

Until then the sliding layers kept full-context pages with `--kv q7` to `q4`, whose newest tiles
are exact: `main` is c90a87be, the branch holds every format in the rings
([sequence-state.md](../architecture/sequence-state.md#sliding-window-rings)).

VRAM the driver counts for the server after the load (`nvidia-smi`, MiB), `UD-IQ2_XXS`,
`--context 131072`:

| `--kv` | Tensor split over both cards, `--parallel 1`: `main` | branch | One RTX 4070, `--parallel 1`: branch | Tensor split, `--parallel 4`: branch | One RTX 4070, `--parallel 4`: branch |
| --- | ---: | ---: | ---: | ---: | ---: |
| `f16` | 12098 | 12098 | does not fit | 12402 | |
| `q8` | 11272 | 11272 | 11044 | 11440 | 11208 |
| `q7` | 13602 | 11256 | 11014 | 11444 | 11202 |
| `q6` | 13186 | 11146 | 10906 | 11328 | 11082 |
| `q5` | 12772 | 11034 | 10796 | 11212 | |
| `q4` | 12360 | 10934 | 10692 | 11106 | |

- The pages of the 13 global layers are what a format shrinks: 91 MiB from `q8` to `q7`, 104 MiB
  for each bit after it.
- Against that `q7` has exact entries, which `q8` has not: 15 MiB of the global layers for one
  sequence and 39 MiB for four, and 20 MiB of the rings for the tiles of a step. A sequence's own
  ring takes 51.8 MiB with both. The attention of a format with a tile mean also reserves 24 MiB
  more scratch on one card and 36 MiB on two. So with four sequences `q7` takes as much as `q8` at
  this context, and less from a longer one on.

Speed, `main` against the branch in the order A B B A, tensor split over both cards,
`--context 81920 --parallel 1`, no drafter, greedy, Rust source as text. Decode is 128 tokens
behind the prompt. The first five rows ran alone on the machine (load 2 to 5), the last two beside
nothing but light work (load 2.5 to 5).

| | `q6`, `main` | `q6`, branch | `q8`, `main` | `q8`, branch |
| --- | ---: | ---: | ---: | ---: |
| decode at 2K, tok/s | 43.4 43.9, 43.1 43.6 | 43.2 43.7, 43.0 43.6 | 43.4 43.6, 43.5 43.6 | 43.5 43.6, 43.4 43.5 |
| decode at 61K, tok/s | 36.3, 36.6 | 36.6, 36.4 | 37.8, 37.7 | 37.9, 37.7 |
| cold prompt of 2K, tok/s | 1026 1051, 1012 1040 | 999 1027, 989 1019 | 1002 1017, 1001 1016 | 1004 1033, 1000 1029 |
| cold prompt of 14.6K, tok/s | 818, 811 | 1012, 1004 | 1023, 1023 | 1031, 1024 |
| cold prompt of 61K, tok/s | 729, 730 | 912, 904 | 936, 933 | 943, 933 |
| `tools/agent-replay.py`, 15 turns: new prompt tokens, tok/s | 772, 765 | 902, 892 | 604, 599 | 920, 920 |
| the same, sum of the turns, s | 41.3, 42.7 | 38.4, 38.6 | 49.4, 49.7 | 36.7, 36.7 |

- **Long prompts with `q6`** are 24 % faster: the rows past the window run as sliding prompt tiles
  with exact tiles too (`Planner::sliding`), where each was a sparse item of its own.
- **An agent's turns** are a prompt of 1000 to 1500 new tokens each. A ring is state, so a prompt's
  step ended at every checkpoint due inside it, two or three times a turn. With the rings alone
  `q6` read these turns at 590 tok/s, slower than full pages, as `q8` did on `main`. A checkpoint inside a step
  is now saved behind the step, which makes the turns 53 % faster with `q8` and 17 % with `q6`.
- **A cold prompt of 2K with `q6`** is 2 % slower: it saves checkpoints, which full pages did not
  have. `q8` has the same cost on `main`.
- **An edit inside a message replays with `q6` too.** Full pages resumed at any page; a ring resumes
  from a checkpoint, and those lie where messages end. Two prompts of one message of 6900 tokens,
  asked again cut at 4700 and 5400 tokens, replayed 4480 and 5248 rows, up to 12 s to the first
  token with both at once. The rings of `q8` have always resumed so. Behind a message's end little
  is replayed (the next item).
- **DFlash, two requests at once and an image** (DFlash with `--window 16`, `--parallel 2`, tensor
  split, 2026-12-24), with 5e45912f as `main`: two cold conversations of 6900 and 7000 tokens in
  messages of about 1300; a second turn of 200 and 330 new tokens; the same turn with another end;
  both conversations cut after the fourth message; an image beside a cold prompt. The third and
  fourth resume from checkpoints saved inside steps (75 to 110 rows computed, at most 384 replayed
  for both). Each of the 10 replies a format was compared with the same request alone, undrafted and
  without the prompt cache:

  | | `q6`, `main` (full pages) | `q6`, branch | `q8`, `main` | `q8`, branch |
  | --- | ---: | ---: | ---: | ---: |
  | replies with the code or colour asked for | 10 | 10 | 10 | 10 |
  | replies alike for all tokens (up to 160) | 5 | 3 | 5 | 3 |
  | tokens both say before they part | 1042 | 837 | 974 | 931 |
  | their log probabilities apart, mean | 0.0110 | 0.0105 | 0.0106 | 0.0106 |
  | the same at 99 % and at most | 0.109, 0.387 | 0.105, 0.202 | 0.102, 0.351 | 0.095, 0.224 |
  | where they part, the reference's gap between the two tokens, at most | 0.353 | 0.260 | 0.380 | 0.254 |

  So the replies part at near ties, on `main` as on the branch, and the rings and the checkpoints
  inside steps add no error to what batching and drafting have on `main`.
- **`f16`**, two runs of each build with other builds beside them (load 20 to 23): the 14.6K prompt
  ran at 1041 and 1016 tok/s on `main`, at 1027 and 1013 on the branch; decode at 2K at 43.5 and
  42.9 tok/s on `main`, at 43.1 and 41.2 on the branch. The branch is 1 % slower on the prompt and
  2 % on decode by these means, less than two runs of one build differ.
- **Vulkan** (one RTX 4070, `q6`, A B B A twice, load 14 to 31): the 14.6K prompt ran at 527 tok/s
  on `main` and 524 on the branch, another of 16.8K at 486 on `main` and 492 on the branch; decode
  at 2K, in two runs of each, at 30.3 tok/s on `main` and 30.7 on the branch. The prompt rows past
  the window are sparse items of their own on either build.
