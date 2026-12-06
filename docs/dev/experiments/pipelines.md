# The two pipelines: the steps against main

What each step of [the two pipelines](../architecture/pipelines.md) did to speed. The steps
move code and change no arithmetic and no order of launches, so the measurement asks only
whether the build got slower.

## 2026-12-06: the dense module, the part in pieces, one timing loop

The branch `cleanup/two-pipelines` (steps 2 and 3, the record's token accessor, the timing
loop of `ares-cuda`) against main 48d5eb29. Qwen3.8-27B `UD-Q4_K_S` on the RTX 4070 and the
RTX 3060, tensor split 0.625 / 0.375, `qwen35_run` (release) with a prompt of 2048 tokens in
steps of 512 rows and 96 decode steps at 1000 cells (`/var/tmp/ares-tools/speed-ab.sh`),
three rounds alternating, under the exclusive quiet lock; then three more with the order
reversed (the branch first). Loads 1.4 to 2.1.

| Build | Decode, median ms per step (six runs) | Prompt, tokens/s (two passes a run) |
| --- | --- | --- |
| main | 23.62, 23.63, 23.63, 23.66, 23.58, 23.63 | 1378 to 1395 |
| branch | 23.65, 23.65, 23.64, 23.64, 23.64, 23.62 | 1379 to 1390 |

The means differ by 0.015 ms a step (0.06 %), less than a run moves with its place in the
order (23.58 to 23.66 for main). No difference.
