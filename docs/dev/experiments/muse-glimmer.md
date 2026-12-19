# Muse Glimmer 1.5 30B: sliding-window prompt tiles, memory and the prompt kernel

Measurements of the `muse-glimmer` branch on 2026-12-19, on the development cards (RTX 4070
and RTX 3060, CUDA 13.5, `sm_86`/`sm_89`), against `8b770254`, the commit before the
sliding-window prompt tiles (`b1d142c5`). The Qwen3.5 prompt A/B and the long Muse prompts
were run in alternating order, A B A B, on the same machine; the one-minute loads at the
starts are noted for each set because other agents were compiling on the machine.

## Prompt kernel template: `ptxas -v` spill counts

`attention.cu` built with `nvcc -fatbin -O3 -std=c++17 --no-exceptions -Xptxas -v -gencode
arch=compute_86,code=sm_86 -gencode arch=compute_89,code=sm_89`; both `sm_86` and `sm_89`
gave the same numbers. Before is `ce1b22cc` (the sliding mask in every prompt kernel); after
is the working tree with the mask as a template parameter.

| Kernel | After: registers, spill stores / loads | Before: registers, spill stores / loads |
| --- | --- | --- |
| `ares_attn_d128_p128` (Muse, plain) | 213, 0 / 0 | 216, 0 / 0 |
| `ares_attn_d128_p128i` (Muse, integer scores) | 229, 0 / 0 | 231, 0 / 0 |
| `ares_attn_d128_p128s` (Muse, sliding) | 216, 0 / 0 | — |
| `ares_attn_d128_p128is` (Muse, sliding integer) | 231, 0 / 0 | — |
| `ares_attn_d256_p128` (qwen35, plain) | 255, 4 / 8 | 255, 16 / 20 |
| `ares_attn_d256_p128i` (qwen35, integer scores) | 255, 8 / 16 | 255, 16 / 32 |
| `ares_attn_d256_p128s` (sliding) | 255, 16 / 20 | — |
| `ares_attn_d256_p128is` (sliding integer) | 255, 16 / 32 | — |

At Muse Glimmer's head size 128 the prompt kernels have no spills; the template removes
three registers from the non-sliding kernels. At head size 256 the non-sliding prompt
kernels spill less than before.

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
words (`cached 0`), 4019 and 32780 tokens, alternating runs, loads 4.4 to 37.0 at the starts:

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
head size 128, 2 KV heads, 16 query heads a KV head, window 2048, Q8 K and V, 8 layer
pools so the reads miss the L2, events over 200 to 300 launches after a 350 ms warm-up),
rows starting at cell 2048; `Planner::sliding` against `Planner::sparse` per row:

| Rows | Card | Sliding: items, us a layer | Sparse: items, us a layer | 39 sliding layers: sliding / sparse |
| ---: | --- | --- | --- | --- |
| 32 | RTX 4070 | 40, 57.0 | 128, 234.7 | 2.22 / 9.15 ms |
| 52 | RTX 4070 | 42, 71.8 | 104, 425.3 | 2.80 / 16.59 ms |
| 64 | RTX 4070 | 32, 91.5 | 128, 427.0 | 3.57 / 16.65 ms |
| 32 | RTX 3060 | 24, 114.2 | 64, 610.0 | 4.45 / 23.79 ms |
| 52 | RTX 3060 | 28, 148.0 | 104, 819.3 | 5.77 / 31.95 ms |
| 64 | RTX 3060 | 48, 225.0 | 128, 1019.3 | 8.77 / 39.75 ms |

The sliding tile's budget share splits it into 2 to 6 pieces (items per tile and KV head)
on the two cards, so a short step fills the SMs instead of launching one block per row.

## VRAM, load and unload

Muse Glimmer `UD-Q4_K_XL` on the two cards, tensor split, `--parallel 1`, one sequence:

| `--context` | Card | Weights | Sliding rings (per sequence) | K/V pages | Step scratch | Taken | Load, weights / since start | Unload |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 65536 | RTX 4070 | 8.06 GiB | 30.7 MiB | 272.5 MiB | 168.0 MiB | 8.57 GiB | 15.5 / 17.1 s | 296 ms |
| 65536 | RTX 3060 | 5.84 GiB | 23.7 MiB | 170.3 MiB | 124.1 MiB | 6.20 GiB | 12.2 s upload | |
| 524288 | RTX 4070 | 8.05 GiB | 30.7 MiB | 2.13 GiB | 168.0 MiB | 10.41 GiB | 17.9 / 21.8 s | 422 ms |
| 524288 | RTX 3060 | 5.85 GiB | 23.7 MiB | 1.33 GiB | 124.1 MiB | 7.38 GiB | 14.1 s upload | |

The rings are fixed per sequence (31 pages, 54.4 MiB together at `max_rows` 512); only the
13 global layers' pages grow with context (4.2 MiB per 1000 tokens on the 4070, 2.6 on the
3060). At 524288 cells the cards have 1.10 and 4.20 GiB free; at 1M context the 4070's
K/V pages would double to 4.26 GiB and no longer fit the 12 GiB card beside its weights.
The weights upload runs on both cards in parallel; a first load from the page cache took
15.5 to 17.9 s, a stop and release 296 to 422 ms.
