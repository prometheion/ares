# The measurements of 0.1.0

The runs behind [results.md](../../user/results.md), 26 December 2026, an RTX 4070 12 GB and an RTX 3060 12 GB
(PCIe 3.0 x4), 31 GiB of RAM, NVIDIA driver 620.85.02. Exclusive runs: no builds and no other GPU work beside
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
