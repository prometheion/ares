# The measurements of 0.1.0

The runs behind [results.md](../../user/results.md). Those of 26 December 2026 ran on an RTX 4070 12 GB and an RTX
3060 12 GB (PCIe 3.0 x4), 31 GiB of RAM, NVIDIA driver 620.85.02; those of 27 December on
[an RTX 5060 Ti](#the-rtx-5060-ti-27-december). Exclusive runs: no builds and no other GPU work beside
them. Means of the runs, each run's own number in brackets.

`strata@one` is Strata with one slot of 512K, 14 GiB of experts in RAM and its MTP block; `-auto` adds
`--prefill auto`. In the first table Ares ran the 27B with a patched driver that lets the two cards copy
directly; in the third with NVIDIA's own.

## The first series, 03:34 to 07:43

Means of the runs that count; each run's own number in brackets.

| Setup | Engine | Prompt, 1 (tok/s) | Decode, 1 (tok/s) | agents, turns a minute | agents, tokens a second | first token, median (s) | VRAM (GiB) | RAM held (GiB) | with mapped files (GiB) | Runs |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3.8-27B Q4_K_S | ares | 1020 (1025, 1015) | 62.2 (61.8, 62.6) | 18.90 (18.98, 18.82) | 40.3 (40.5, 40.1) | 4.72 (4.95, 4.48) | 20.8 (20.8, 20.8) | 8.7 (8.7, 8.7) | 11.0 (10.7, 11.2) | 2 of 2 |
| Qwen3.8-27B Q4_K_S | llama | 1166 (1165, 1168) | 38.4 (37.3, 39.4) | 14.37 (14.40, 14.34) | 30.7 (30.7, 30.6) | 5.65 (6.08, 5.22) | 21.9 (21.9, 21.9) | 15.1 (14.5, 15.7) | 15.4 (14.8, 16.0) | 2 of 2 |
| Qwen4-35B-A3B Q8 | ares | 1571 (1589, 1553) | 40.1 (39.4, 40.7) | 7.24 (7.46, 7.03) | 15.1 (15.6, 14.7) | 21.20 (20.07, 22.34) | 11.4 (11.3, 11.4) | 20.3 (20.3, 20.3) | 20.6 (20.5, 20.7) | 2 of 2 |
| Qwen4-35B-A3B Q8 | strata@one | 419 (393, 445) | 5.6 (5.1, 6.2) | 1.06 (1.14, 0.98) | 2.2 (2.4, 2.0) | 128.05 (103.85, 152.25) | 11.2 (11.2, 11.2) | 20.6 (21.2, 20.0) | 24.4 (24.3, 24.6) | 4 of 4 |
| Qwen4-35B-A3B Q8 and Flash-Next IQ2_XS at once, qwen4-35b | ares | 595 (602, 587) | 39.0 (39.5, 38.5) | 1.39 (1.74, 1.04) | 2.6 (3.2, 1.9) | 84.85 (62.18, 107.53) | 11.4 (11.4, 11.4) | 20.4 (20.4, 20.3) | 20.9 (20.7, 21.0) | 2 of 2 |
| Qwen4-35B-A3B Q8 and Flash-Next IQ2_XS at once, flash-next | ares | 426 (429, 423) | 31.4 (31.8, 30.9) | 1.35 (1.69, 1.01) | 2.5 (3.2, 1.9) | 84.39 (59.91, 108.88) | 11.4 (11.4, 11.4) | 20.4 (20.4, 20.3) | 20.8 (20.7, 21.0) | 2 of 2 |
| Qwen4-35B-A3B Q8, eight agents on four slots | ares | – | – | 7.07 (7.40, 6.75) | 15.1 (15.8, 14.4) | 31.69 (31.42, 31.97) | 11.4 (11.4, 11.4) | 20.1 (20.1, 20.1) | 20.3 (20.3, 20.3) | 2 of 2 |
| Qwen3.8-Flash-Next IQ2_XS | ares | 895 (895, 894) | 28.7 (28.6, 28.7) | 5.21 (5.13, 5.29) | 11.1 (10.9, 11.3) | 30.81 (30.75, 30.86) | 11.4 (11.4, 11.4) | 20.3 (20.3, 20.3) | 21.2 (21.1, 21.2) | 2 of 2 |
| Qwen3.8-Flash-Next IQ2_XS | strata@one | 216 (215, 216) | 17.2 (17.7, 16.7) | 1.06 (1.08, 1.05) | 2.3 (2.3, 2.2) | 145.53 (131.48, 159.58) | 11.1 (11.1, 11.2) | 19.7 (19.6, 19.8) | 25.8 (25.5, 26.0) | 4 of 4 |

| Run | Version | Ready (s) | Load before, after | Least RAM available (MiB) | Problems |
| --- | --- | ---: | --- | ---: | --- |
| 27b-1-ares | ares 219689f7 (2026-12-25) | 25 | 3.23 6.55 7.07, 2.77 4.29 5.99 | 15436 | none |
| 27b-2-llama | version: 1.2.0-dev (build 13712, commit 0376b39f9) | 21 | 2.55 4.22 5.96, 1.49 2.43 4.69 | 10197 | none |
| 27b-3-llama | version: 1.2.0-dev (build 13712, commit 0376b39f9) | 22 | 5.16 8.08 8.79, 1.67 4.11 6.85 | 8850 | none |
| 27b-4-ares | ares 219689f7 (2026-12-25) | 25 | 1.67 4.11 6.85, 2.38 3.11 5.75 | 15430 | none |
| 35b-1-ares | ares 219689f7 (2026-12-25) | 44 | 1.50 3.48 5.03, 7.52 5.25 5.42 | 3602 | none |
| 35b-2-strata@one-single | 0.2.44 (strata-q4-lite 0.1.94, strata-engine 0.1.94) | 70 | 7.52 5.25 5.42, 12.49 11.12 7.99 | 4569 | none |
| 35b-3-strata@one-agents | 0.2.44 (strata-q4-lite 0.1.94, strata-engine 0.1.94) | 68 | 3.34 5.50 6.13, 11.07 9.66 7.88 | 4479 | none |
| 35b-4-strata@one-single | 0.2.44 (strata-q4-lite 0.1.94, strata-engine 0.1.94) | 64 | 1.93 6.22 7.38, 11.90 10.70 9.03 | 4274 | none |
| 35b-5-ares | ares 219689f7 (2026-12-25) | 36 | 11.03 10.54 8.99, 5.97 8.24 8.37 | 3663 | none |
| 35b-6-strata@one-agents | 0.2.44 (strata-q4-lite 0.1.94, strata-engine 0.1.94) | 66 | 0.00 1.09 4.36, 10.35 10.42 8.19 | 4792 | none |
| both-1-ares | ares 219689f7 (2026-12-25) | 79 | 0.23 0.84 2.15, 6.78 5.16 3.75 | 3486 | none |
| both-2-ares | ares 219689f7 (2026-12-25) | 77 | 0.00 0.68 2.10, 8.16 6.04 4.20 | 3605 | none |
| eight-1-ares | ares 219689f7 (2026-12-25) | 34 | 6.32 5.09 3.74, 4.25 5.00 4.03 | 3961 | none |
| eight-2-ares | ares 219689f7 (2026-12-25) | 36 | 7.51 5.94 4.18, 5.11 5.63 4.49 | 3825 | none |
| flash-1-ares | ares 219689f7 (2026-12-25) | 42 | 0.03 1.41 4.28, 5.30 3.22 4.47 | 3524 | none |
| flash-2-strata@one-single | 0.2.44 (strata-q4-lite 0.1.94, strata-engine 0.1.94) | 37 | 4.87 3.17 4.44, 7.15 5.56 5.16 | 5694 | none |
| flash-3-strata@one-agents | 0.2.44 (strata-q4-lite 0.1.94, strata-engine 0.1.94) | 36 | 0.25 0.83 2.71, 5.81 5.53 4.41 | 4940 | none |
| flash-4-strata@one-single | 0.2.44 (strata-q4-lite 0.1.94, strata-engine 0.1.94) | 34 | 0.02 0.77 2.31, 7.17 4.39 3.46 | 5021 | none |
| flash-5-ares | ares 219689f7 (2026-12-25) | 41 | 6.60 4.32 3.44, 5.60 4.70 3.74 | 3656 | none |
| flash-6-strata@one-agents | 0.2.44 (strata-q4-lite 0.1.94, strata-engine 0.1.94) | 35 | 0.06 0.67 1.96, 7.03 5.83 4.10 | 5316 | none |

## Strata on the 35B with `--prefill auto`, 08:03 to 10:25

In the first run Strata's log called the drive slow for its table, and the code prompt ran at 282 tok/s against
588 in the second.

Means of the runs that count; each run's own number in brackets.

| Setup | Engine | Prompt, 1 (tok/s) | Decode, 1 (tok/s) | agents, turns a minute | agents, tokens a second | first token, median (s) | VRAM (GiB) | RAM held (GiB) | with mapped files (GiB) | Runs |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen4-35B-A3B Q8 | strata@one-auto | 501 (426, 576) | 6.7 (6.6, 6.8) | 1.29 (1.33, 1.26) | 2.7 (2.8, 2.6) | 98.40 (90.38, 106.41) | 11.2 (11.2, 11.2) | 21.3 (21.2, 21.4) | 24.5 (24.4, 24.6) | 4 of 4 |

| Run | Version | Ready (s) | Load before, after | Least RAM available (MiB) | Problems |
| --- | --- | ---: | --- | ---: | --- |
| 35b-1-strata@one-auto-single | 0.2.44 (strata-q4-lite 0.1.94, strata-engine 0.1.94) | 68 | 2.04 3.22 4.04, 14.37 12.74 7.96 | 4759 | none |
| 35b-2-strata@one-auto-agents | 0.2.44 (strata-q4-lite 0.1.94, strata-engine 0.1.94) | 68 | 5.35 7.27 6.27, 9.50 9.47 7.96 | 4596 | none |
| 35b-3-strata@one-auto-single | 0.2.44 (strata-q4-lite 0.1.94, strata-engine 0.1.94) | 63 | 2.78 7.43 9.19, 13.74 12.13 10.72 | 4799 | none |
| 35b-4-strata@one-auto-agents | 0.2.44 (strata-q4-lite 0.1.94, strata-engine 0.1.94) | 66 | 3.62 4.32 6.97, 10.74 8.94 8.22 | 4459 | none |

## Ares on the 27B with NVIDIA's own driver, 08:24 to 09:24

Means of the runs that count; each run's own number in brackets.

| Setup | Engine | Prompt, 1 (tok/s) | Decode, 1 (tok/s) | agents, turns a minute | agents, tokens a second | first token, median (s) | VRAM (GiB) | RAM held (GiB) | with mapped files (GiB) | Runs |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3.8-27B Q4_K_S | ares | 1073 (1072, 1074) | 57.3 (56.8, 57.7) | 18.99 (18.64, 19.34) | 40.5 (39.8, 41.3) | 4.29 (4.03, 4.55) | 20.1 (20.1, 20.1) | 8.6 (8.6, 8.6) | 10.9 (11.0, 10.8) | 2 of 2 |

| Run | Version | Ready (s) | Load before, after | Least RAM available (MiB) | Problems |
| --- | --- | ---: | --- | ---: | --- |
| 27b-1-ares | ares 219689f7 (2026-12-25) | 40 | 3.50 3.64 4.77, 2.94 3.10 4.23 | 15389 | none |
| 27b-2-ares | ares 219689f7 (2026-12-25) | 40 | 5.22 8.01 8.39, 3.57 4.97 6.97 | 14696 | none |

## The RTX 5060 Ti, 27 December

An RTX 5060 Ti 16 GB (PCIe 4.0 x4), a Core Ultra 5 235HX with 14 cores, 62 GiB of RAM, one Samsung 990 1 TB, NVIDIA driver
620.85.02, Linux 7.4. Ares e5c733a5 built for class 12.0, with no kernels made for it; Strata 0.2.44 (engines 0.1.94);
llama.cpp b13712. Exclusive runs again, each pair in the order A B and later B A. All 62 runs count.

- A program that page-locks RAM ran beside the rows of 20, 28 and 40 GiB (35, 26 and 14 GiB of it). It takes 52 to 95 MiB of
  VRAM (52 at 40 GiB, 77 at 28, 95 at 20), the same for both engines and not in the table.
- `strata@one` is one slot of 512K with the MTP block and 14, 21 or 33 GiB for experts; by its own choice it has no
  such limit and `--kv-resident 32768`. `-auto` adds `--prefill auto` on the 35B,
  which has 4096 otherwise; Flash-Next always has `auto`.
- `ares@none` and `ares@mtp` name the drafter; `ares` alone drafts as its first load decided.
- `llama@dflash2` drafts up to 7 tokens with DFlash2 in Q4_K_M; `llama@none` does not draft. K and V in q8.

### 20 GiB, 24 GiB available

| Setup | Engine | Prompt, 1 (tok/s) | Decode, 1 (tok/s) | agents, turns a minute | agents, tokens a second | first token, median (s) | VRAM (GiB) | RAM held (GiB) | with mapped files (GiB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen4-35B-A3B Q8 | ares | 1619 (1628, 1611) | 47.2 (47.4, 47.0) | 12.46 (12.27, 12.66) | 26.0 (25.6, 26.4) | 8.02 (8.06, 7.98) | 15.2 (15.2, 15.2) | 20.4 (20.4, 20.4) | 20.9 (21.2, 20.6) |
| Qwen4-35B-A3B Q8 | strata@one-auto | 484 (490, 479) | 10.9 (11.3, 10.4) | 2.03 (2.08, 1.97) | 4.2 (4.4, 4.1) | 76.22 (56.47, 95.97) | 15.0 (15.0, 15.0) | 21.8 (21.6, 22.0) | 25.9 (25.8, 25.9) |
| Qwen3.8-Flash-Next IQ2_XS | ares@none | 1043 (1045, 1041) | 37.8 (37.6, 38.0) | 8.81 (8.54, 9.07) | 18.8 (18.2, 19.4) | 14.60 (15.64, 13.57) | 15.2 (15.2, 15.2) | 20.3 (20.4, 20.3) | 22.3 (23.7, 20.9) |
| Qwen3.8-Flash-Next IQ2_XS | strata@one | 179 (180, 178) | 22.2 (23.1, 21.3) | 0.99 (0.99, 0.99) | 2.1 (2.1, 2.1) | 183.75 (176.35, 191.16) | 14.8 (14.8, 14.8) | 20.3 (20.2, 20.4) | 26.5 (26.5, 26.6) |

### 28 GiB, 34 GiB available

| Setup | Engine | Prompt, 1 (tok/s) | Decode, 1 (tok/s) | agents, turns a minute | agents, tokens a second | first token, median (s) | VRAM (GiB) | RAM held (GiB) | with mapped files (GiB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen4-35B-A3B Q8 | ares | 1680 (1674, 1686) | 61.1 (59.7, 62.5) | 13.38 (13.54, 13.22) | 27.9 (28.3, 27.6) | 6.52 (6.53, 6.50) | 15.3 (15.3, 15.3) | 28.1 (28.2, 28.0) | 28.3 (28.4, 28.2) |
| Qwen4-35B-A3B Q8 | strata@one-auto | 1472 (1529, 1414) | 47.2 (47.1, 47.4) | 8.95 (8.85, 9.04) | 18.7 (18.5, 18.9) | 12.75 (12.86, 12.63) | 15.0 (15.0, 15.0) | 29.3 (29.3, 29.2) | 35.1 (35.1, 35.2) |
| Qwen4-35B-A3B Q8, two agents | ares | – | – | 10.84 (10.76, 10.91) | 23.1 (22.9, 23.3) | 5.83 (5.66, 5.99) | 15.3 (15.3, 15.3) | 26.2 (26.2, 26.2) | 26.4 (26.4, 26.4) |
| Qwen4-35B-A3B Q8, two agents | strata@one-auto | – | – | 8.44 (8.26, 8.62) | 18.0 (17.6, 18.4) | 9.36 (9.53, 9.19) | 15.0 (15.0, 15.0) | 28.5 (28.6, 28.5) | 35.4 (35.4, 35.4) |
| Qwen4-35B-A3B Q8, eight agents on four slots | ares | – | – | 11.72 (11.84, 11.60) | 25.0 (25.3, 24.7) | 19.13 (18.52, 19.74) | 15.3 (15.3, 15.3) | 28.2 (28.2, 28.2) | 28.3 (28.4, 28.3) |
| Qwen4-35B-A3B Q8, eight agents on four slots | strata@one-auto | – | – | 8.02 (8.09, 7.94) | 17.1 (17.3, 16.9) | 27.48 (29.85, 25.11) | 15.0 (15.0, 15.0) | 29.3 (29.4, 29.1) | 35.1 (35.1, 35.1) |
| Qwen3.8-Flash-Next IQ2_XS | ares | 1014 (1015, 1013) | 46.6 (42.1, 51.1) | 10.04 (9.98, 10.11) | 21.4 (21.3, 21.6) | 11.51 (11.64, 11.37) | 15.3 (15.3, 15.3) | 28.3 (28.3, 28.3) | 28.4 (28.4, 28.4) |
| Qwen3.8-Flash-Next IQ2_XS | strata@one | 577 (489, 666) | 34.6 (33.4, 35.8) | 4.16 (4.16, 4.17) | 8.9 (8.9, 8.9) | 30.70 (33.26, 28.15) | 14.8 (14.8, 14.8) | 28.5 (28.3, 28.7) | 35.2 (35.1, 35.3) |

The same rows of the 35B between 15:47 and 17:58, with `--prefill 4096` for Strata (`strata@one`). The later runs above
replace them in the results, because one trial with `--prefill auto` was faster (9.22 turns a minute against 8.23):

| Setup | Engine | Prompt, 1 (tok/s) | Decode, 1 (tok/s) | agents, turns a minute | agents, tokens a second | first token, median (s) | VRAM (GiB) | RAM held (GiB) | with mapped files (GiB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen4-35B-A3B Q8 | ares | 1673 (1670, 1676) | 59.9 (56.6, 63.2) | 13.12 (12.85, 13.40) | 27.4 (26.8, 28.0) | 6.58 (6.81, 6.36) | 15.3 (15.3, 15.3) | 28.2 (28.2, 28.2) | 28.4 (28.4, 28.4) |
| Qwen4-35B-A3B Q8 | strata@one | 1103 (1067, 1139) | 43.6 (43.7, 43.5) | 8.53 (8.94, 8.12) | 17.8 (18.7, 17.0) | 15.43 (12.92, 17.94) | 15.0 (15.0, 15.0) | 29.2 (29.3, 29.2) | 35.0 (35.0, 35.0) |
| Qwen4-35B-A3B Q8, two agents | ares | – | – | 10.96 (10.86, 11.06) | 23.4 (23.2, 23.6) | 4.85 (4.68, 5.02) | 15.3 (15.3, 15.3) | 26.2 (26.2, 26.2) | 26.4 (26.4, 26.4) |
| Qwen4-35B-A3B Q8, two agents | strata@one | – | – | 8.34 (7.85, 8.82) | 17.8 (16.8, 18.8) | 9.24 (10.13, 8.35) | 15.0 (15.0, 15.0) | 28.5 (28.4, 28.7) | 34.3 (34.8, 33.7) |
| Qwen4-35B-A3B Q8, eight agents on four slots | ares | – | – | 11.96 (12.17, 11.74) | 25.5 (26.0, 25.0) | 17.23 (16.41, 18.04) | 15.3 (15.3, 15.3) | 28.2 (28.2, 28.2) | 28.4 (28.4, 28.3) |
| Qwen4-35B-A3B Q8, eight agents on four slots | strata@one | – | – | 7.94 (8.00, 7.89) | 16.9 (17.1, 16.8) | 30.39 (37.40, 23.37) | 15.0 (15.0, 15.0) | 29.2 (29.4, 29.0) | 35.1 (35.0, 35.2) |

### 40 GiB, 46 GiB available

| Setup | Engine | Prompt, 1 (tok/s) | Decode, 1 (tok/s) | agents, turns a minute | agents, tokens a second | first token, median (s) | VRAM (GiB) | RAM held (GiB) | with mapped files (GiB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen4-35B-A3B Q8 | ares | 1681 (1668, 1694) | 59.7 (58.4, 61.0) | 13.41 (13.39, 13.42) | 28.0 (28.0, 28.0) | 6.63 (6.71, 6.54) | 15.3 (15.3, 15.3) | 28.2 (28.1, 28.2) | 28.6 (28.4, 28.8) |
| Qwen4-35B-A3B Q8 | strata@one | 1257 (1256, 1258) | 55.6 (55.9, 55.2) | 10.51 (10.53, 10.50) | 22.0 (22.0, 21.9) | 12.59 (12.50, 12.68) | 15.0 (15.0, 15.0) | 33.2 (33.3, 33.1) | 43.2 (43.6, 42.8) |
| Qwen3.8-Flash-Next IQ2_XS | ares@mtp | 1029 (1025, 1034) | 47.9 (44.7, 51.2) | 9.21 (9.50, 8.93) | 19.7 (20.3, 19.1) | 12.58 (11.44, 13.72) | 15.3 (15.3, 15.4) | 34.3 (34.2, 34.3) | 36.0 (35.9, 36.1) |
| Qwen3.8-Flash-Next IQ2_XS | strata@one | 1379 (1379, 1378) | 60.5 (57.0, 64.0) | 10.82 (10.86, 10.78) | 23.1 (23.2, 23.0) | 11.30 (11.58, 11.02) | 14.8 (14.8, 14.8) | 36.3 (36.1, 36.5) | 36.4 (36.2, 36.6) |

### Each engine's own choice, 60 GiB available

| Setup | Engine | Prompt, 1 (tok/s) | Decode, 1 (tok/s) | agents, turns a minute | agents, tokens a second | first token, median (s) | VRAM (GiB) | RAM held (GiB) | with mapped files (GiB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen4-35B-A3B Q8 | ares | 1696 (1695, 1697) | 61.2 (59.4, 63.0) | 13.51 (13.71, 13.31) | 28.2 (28.6, 27.8) | 6.52 (6.60, 6.44) | 15.3 (15.3, 15.3) | 28.1 (28.1, 28.1) | 29.1 (29.4, 28.8) |
| Qwen4-35B-A3B Q8 | strata@one | 1233 (1234, 1233) | 75.7 (79.4, 72.0) | 11.25 (11.01, 11.49) | 23.5 (23.0, 24.0) | 12.00 (12.04, 11.96) | 15.0 (15.0, 15.0) | 43.9 (43.9, 44.0) | 47.1 (47.1, 47.1) |
| Qwen3.8-Flash-Next IQ2_XS | ares | 1040 (1033, 1047) | 40.5 (40.4, 40.6) | 9.15 (8.98, 9.33) | 19.5 (19.2, 19.9) | 13.77 (14.25, 13.30) | 15.3 (15.3, 15.4) | 32.0 (32.0, 31.9) | 33.4 (33.8, 33.1) |
| Qwen3.8-Flash-Next IQ2_XS | strata@one | 1353 (1354, 1351) | 75.3 (72.8, 77.8) | 11.79 (11.94, 11.64) | 25.2 (25.5, 24.8) | 11.46 (11.11, 11.80) | 14.8 (14.8, 14.8) | 41.5 (41.6, 41.4) | 41.6 (41.7, 41.5) |

### The 27B on the one card

| Setup | Engine | Prompt, 1 (tok/s) | Decode, 1 (tok/s) | agents, turns a minute | agents, tokens a second | first token, median (s) | VRAM (GiB) | RAM held (GiB) | with mapped files (GiB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3.8-27B IQ3_XXS | ares | 837 (837, 837) | 50.5 (50.1, 50.9) | 14.18 (14.06, 14.30) | 30.3 (30.0, 30.5) | 6.01 (5.90, 6.11) | 14.5 (14.5, 14.5) | 8.4 (8.4, 8.4) | 15.0 (10.5, 19.5) |
| Qwen3.8-27B IQ3_XXS | llama@dflash2 | 949 (948, 949) | 41.0 (41.4, 40.5) | 12.22 (12.27, 12.17) | 26.1 (26.2, 26.0) | 7.34 (6.80, 7.89) | 15.0 (15.0, 15.0) | 13.6 (13.3, 13.9) | 14.2 (14.0, 14.5) |
| Qwen3.8-27B IQ3_XXS | llama@none | 965 (964, 966) | 27.1 (27.1, 27.1) | 13.30 (13.29, 13.31) | 28.4 (28.3, 28.4) | 3.72 (3.73, 3.71) | 13.3 (13.3, 13.3) | 13.1 (13.1, 13.1) | 13.7 (13.7, 13.7) |

### The runs in their order

| Started | RAM budget | Run | Ready (s) | Load before, after | Least RAM available (MiB) |
| --- | --- | --- | ---: | --- | ---: |
| 15:01 | 20 GiB | 35b-1-ares | 39 | 7.44 7.98 6.93, 7.09 7.53 6.91 | 3991 |
| 15:04 | 20 GiB | 35b-2-strata@one-auto-single | 75 | 7.09 7.53 6.91, 10.28 8.51 7.38 | 5043 |
| 15:08 | 20 GiB | 35b-3-strata@one-auto-agents | 75 | 9.46 8.36 7.34, 7.60 7.42 7.23 | 4785 |
| 15:26 | 20 GiB | flash-1-ares@none | 30 | 8.67 8.35 7.76, 7.61 7.75 7.60 | 4120 |
| 15:28 | 20 GiB | flash-2-strata@one-single | 49 | 7.61 7.75 7.60, 6.44 7.60 7.60 | 5706 |
| 15:32 | 20 GiB | flash-3-strata@one-agents | 48 | 5.92 7.48 7.55, 6.98 6.85 7.06 | 5800 |
| 15:47 | 28 GiB | 35b-1-ares | 39 | 5.61 7.54 7.36, 7.53 7.41 7.33 | 5434 |
| 15:50 | 28 GiB | 35b-2-strata@one | 76 | 6.93 7.29 7.29, 8.99 7.51 7.31 | 6117 |
| 15:54 | 28 GiB | flash-1-ares | 41 | 8.99 7.51 7.31, 7.72 7.24 7.22 | 5205 |
| 15:56 | 28 GiB | flash-2-strata@one | 58 | 7.72 7.24 7.22, 7.90 8.00 7.53 | 6678 |
| 16:02 | own choice | 35b-1-ares | 38 | 1.85 5.61 6.71, 6.34 5.99 6.70 | 32326 |
| 16:04 | own choice | 35b-2-strata@one | 89 | 5.83 5.89 6.66, 6.22 6.26 6.67 | 16423 |
| 16:08 | own choice | flash-1-ares | 36 | 5.73 6.16 6.63, 7.42 6.61 6.73 | 28325 |
| 16:10 | own choice | flash-2-strata@one | 59 | 7.42 6.61 6.73, 7.64 6.90 6.81 | 19906 |
| 16:15 | 40 GiB | 35b-1-ares | 39 | 1.82 4.75 6.01, 6.62 5.49 6.11 | 17897 |
| 16:18 | 40 GiB | 35b-2-strata@one | 78 | 6.09 5.40 6.07, 8.53 6.57 6.35 | 13060 |
| 16:21 | 40 GiB | flash-1-ares@mtp | 42 | 8.01 6.49 6.33, 7.55 6.64 6.39 | 11559 |
| 16:24 | 40 GiB | flash-2-strata@one | 68 | 7.55 6.64 6.39, 5.99 6.14 6.22 | 9695 |
| 16:29 | 28 GiB | two-1-ares | 39 | 9.62 11.23 8.45, 8.67 10.41 8.39 | 7309 |
| 16:30 | 28 GiB | two-2-strata@one | 80 | 7.97 10.23 8.35, 6.39 8.51 7.95 | 5892 |
| 16:33 | 28 GiB | eight-1-ares | 38 | 5.87 8.37 7.91, 8.44 8.41 8.00 | 5433 |
| 16:36 | 28 GiB | eight-2-strata@one | 80 | 7.85 8.29 7.96, 6.57 7.62 7.73 | 5872 |
| 16:42 | 8 GiB | 27b-1-ares | 30 | 8.64 7.96 7.84, 1.61 4.28 6.33 | 52694 |
| 16:46 | 8 GiB | 27b-2-llama@dflash2 | 6 | 1.48 4.21 6.29, 1.01 2.51 5.15 | 47871 |
| 16:50 | 8 GiB | 27b-3-llama@none | 4 | 1.01 2.51 5.15, 1.00 1.70 4.25 | 48112 |
| 16:56 | 8 GiB | 27b-4-llama@none | 4 | 1.28 1.49 3.67, 1.04 1.24 3.10 | 48117 |
| 17:00 | 8 GiB | 27b-5-llama@dflash2 | 4 | 0.96 1.22 3.08, 1.07 1.12 2.64 | 47331 |
| 17:04 | 8 GiB | 27b-6-ares | 15 | 0.98 1.10 2.63, 1.64 1.30 2.36 | 52681 |
| 17:11 | 28 GiB | two-3-strata@one | 79 | 0.59 1.33 2.21, 5.66 2.88 2.65 | 6341 |
| 17:13 | 28 GiB | two-4-ares | 39 | 5.21 2.83 2.64, 7.61 4.14 3.12 | 7404 |
| 17:15 | 28 GiB | eight-3-strata@one | 80 | 7.61 4.14 3.12, 6.91 6.19 4.23 | 5894 |
| 17:19 | 28 GiB | eight-4-ares | 38 | 6.36 6.09 4.20, 7.84 7.03 4.88 | 5412 |
| 17:23 | 40 GiB | flash-3-strata@one | 68 | 5.92 6.54 4.84, 7.57 6.62 5.09 | 9115 |
| 17:25 | 40 GiB | flash-4-ares@mtp | 41 | 7.57 6.62 5.09, 5.98 6.25 5.15 | 11357 |
| 17:28 | 40 GiB | 35b-3-strata@one | 78 | 5.98 6.25 5.15, 6.52 5.98 5.23 | 12823 |
| 17:31 | 40 GiB | 35b-4-ares | 38 | 6.00 5.88 5.20, 7.48 6.07 5.34 | 17686 |
| 17:34 | own choice | 35b-3-strata@one | 88 | 7.68 6.29 5.45, 7.43 6.88 5.88 | 16531 |
| 17:38 | own choice | 35b-4-ares | 38 | 7.43 6.88 5.88, 7.23 6.78 5.97 | 32365 |
| 17:40 | own choice | flash-3-strata@one | 60 | 6.65 6.67 5.94, 7.52 6.77 6.06 | 19731 |
| 17:43 | own choice | flash-4-ares | 38 | 6.92 6.66 6.02, 6.82 6.49 6.03 | 28594 |
| 17:46 | 28 GiB | flash-3-strata@one | 60 | 6.08 6.27 5.98, 5.95 6.55 6.17 | 6520 |
| 17:50 | 28 GiB | flash-4-ares | 42 | 5.48 6.44 6.14, 8.45 7.10 6.42 | 5257 |
| 17:52 | 28 GiB | 35b-3-strata@one | 83 | 7.77 6.99 6.38, 6.90 6.90 6.47 | 6057 |
| 17:56 | 28 GiB | 35b-4-ares | 40 | 6.35 6.79 6.43, 8.11 7.12 6.60 | 5336 |
| 17:58 | 20 GiB | flash-4-strata@one-agents | 52 | 6.94 6.90 6.53, 5.34 5.65 6.00 | 5653 |
| 18:08 | 20 GiB | flash-5-strata@one-single | 51 | 5.34 5.65 6.00, 5.72 6.40 6.26 | 5667 |
| 18:12 | 20 GiB | flash-6-ares@none | 37 | 5.26 6.29 6.22, 6.44 6.20 6.19 | 4116 |
| 18:14 | 20 GiB | 35b-4-strata@one-auto-agents | 77 | 5.68 6.05 6.14, 8.45 6.80 6.37 | 4454 |
| 18:22 | 20 GiB | 35b-5-strata@one-auto-single | 72 | 7.77 6.69 6.33, 7.49 7.88 6.92 | 5015 |
| 18:26 | 20 GiB | 35b-6-ares | 37 | 7.49 7.88 6.92, 6.53 7.31 6.84 | 4051 |
| 18:47 | 28 GiB | 35b-1-ares | 39 | 8.28 7.19 6.02, 7.56 7.12 6.15 | 5382 |
| 18:50 | 28 GiB | 35b-2-strata@one-auto | 78 | 7.56 7.12 6.15, 6.50 6.57 6.11 | 6023 |
| 18:53 | 28 GiB | two-1-ares | 40 | 5.58 6.37 6.04, 7.04 6.57 6.14 | 7434 |
| 18:55 | 28 GiB | two-2-strata@one-auto | 81 | 6.48 6.46 6.11, 8.42 6.72 6.21 | 5971 |
| 18:57 | 28 GiB | eight-1-ares | 38 | 8.42 6.72 6.21, 7.52 7.20 6.48 | 5418 |
| 19:00 | 28 GiB | eight-2-strata@one-auto | 84 | 7.52 7.20 6.48, 8.20 6.84 6.43 | 5870 |
| 19:05 | 28 GiB | two-3-strata@one-auto | 79 | 7.32 6.70 6.39, 7.28 6.63 6.38 | 5841 |
| 19:07 | 28 GiB | two-4-ares | 38 | 6.70 6.52 6.34, 6.85 6.71 6.43 | 7412 |
| 19:09 | 28 GiB | eight-3-strata@one-auto | 81 | 6.30 6.59 6.40, 5.99 6.24 6.27 | 5857 |
| 19:13 | 28 GiB | eight-4-ares | 39 | 5.99 6.24 6.27, 6.90 6.93 6.54 | 5454 |
| 19:16 | 28 GiB | 35b-3-strata@one-auto | 81 | 5.92 6.72 6.48, 7.53 6.81 6.52 | 5821 |
| 19:20 | 28 GiB | 35b-4-ares | 37 | 7.53 6.81 6.52, 7.27 6.74 6.52 | 5514 |

### Trials of Strata's slots

One run each on 27 December, agents only, turns a minute. The numbers in the column of one slot are trials too. Batched
drafting (`--batch-mtp`) with four slots, by its own choice of RAM: its engine ended in the first turns on the 35B, and
7.80 turns on Flash-Next.

| RAM budget | 35B, one slot | 35B, four slots | Flash-Next, one slot | Flash-Next, four slots |
| --- | ---: | ---: | ---: | ---: |
| 20 GiB | 1.89, with `--prefill auto` 2.08 | 2.12, with `--prefill 4096` | 1.04 | 1.03 |
| 28 GiB | 8.23, with `--prefill auto` 9.22 | 7.30, with `--prefill 4096` | 3.60 | 2.75 |
| 40 GiB | 10.50 | 7.91 | 10.69 | 7.73 |
| its own choice | 10.54 | 7.14 | 12.22 | 8.01 |
| 20 GiB, all of the machine's RAM free | 5.97 | 6.24 | – | – |
