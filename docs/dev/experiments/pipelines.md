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

## 2026-12-06: the dense builder (step 6)

The branch `cleanup/dense-builder`: step 6 (18e87607, the pipeline generic over a dense
architecture, `qwen35/arch.rs` the builder) against step 5 (ef76517b) of the same branch,
which leaves every device's arena byte for byte as it was (the layout digests of
`dense::load`'s test). The same setup as above: Qwen3.8-27B `UD-Q4_K_S` on the RTX 4070 and
the RTX 3060, tensor split 0.625 / 0.375, `qwen35_run` (release), a prompt of 2048 tokens in
steps of 512 rows and 96 decode steps at 1000 cells, three rounds alternating under the
exclusive quiet lock and the GPU lock, then three with the order reversed. Loads 1.27 to 2.11
(1.39 and 1.27 at the starts).

| Build | Decode, median ms per step (six runs) | Prompt, tokens/s (two passes a run) |
| --- | --- | --- |
| step 5 | 23.63, 23.64, 23.65, 23.62, 23.62, 23.65 | 1373 to 1392 |
| step 6 | 23.62, 23.64, 23.65, 23.64, 23.65, 23.62 | 1373 to 1391 |

The means are 23.635 and 23.637 ms a step; the architecture's calls are monomorphized and
the launches are the same in the same order. No difference.

## The mixture's exchange through host memory (2026-12-08, chunk D of the rebuild)

Flash-Next IQ2_XS (`qwen4exp_run`, release, `--devices 0,1 --spread tensor --mixer 0 --core-share
0.5 --shared worker --ram-gib 8 --cells 4096 --decode-at 1000 --decode-steps 64 --prefill 512`), RTX
4070 + RTX 3060, peer route (`ARES_LIBCUDA`, the patched driver) against the host route (the
system's driver: the mailbox and the relays), A B A B under the exclusive lock; the machine was
not quiet (loads 6 to 12 at the starts).

| Route | Decode at 1000 cells, median (mean) | Prompt of 512 in steps of 8 rows |
| --- | ---: | ---: |
| peer | 19.13 (20.59) ms | 25.21 s |
| host | 20.59 (21.48) ms | 25.20 s |
| peer | 19.89 (20.58) ms | 24.80 s |
| host | 21.02 (22.01) ms | 25.33 s |

The host route costs about 1.3 ms a decode step (five relays a layer, each a launch that polls
host memory); the prompt's time is the experts read from the file in both. Wide steps (the
relay of many rows) are not measured.


## 2026-12-16: the record in parts and the load's skeleton (steps 13 and 14)

The release server of main (fc3b54d5) against the branch (edd04726: `write_record` in parts, the
conductor's record copied into the executor's; both loads through `load/phases.rs`), RTX 4070 +
RTX 3060, `--drafters none`, A B A B under the exclusive quiet lock and the GPU lock, after a
warm run of each model (loads 1.9 to 8.1 at the starts, MemAvailable never below 18 GiB). A
server's first load is timed from the process start to `/v1/models` saying `loaded`, then one
greedy request (a prompt of 3041 tokens, 256 tokens of reply), an unload, a load through the
API and an unload. Unload: from the request to the "engine has stopped" line.

| Model | Build | First load, s | Load through the API, s | Unloads, s | Prompt tok/s | Decode tok/s |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 35B UD-Q4_K_XL, `--ram 10G` | main | 17.6, 16.2 | 17.8, 17.9 | 0.76 each | 1234, 1225 | 71.1, 70.7 |
| | branch | 16.5, 16.4 | 18.1, 17.9 | 0.76 each | 1240, 1214 | (1 token), 72.1 |
| Flash-Next UD-Q4_K_XL, `--ram 8G` | main | 34.1, 35.5 | 34.1, 34.9 | 0.77 to 1.02 | 71, 72 | (1 token) |
| | branch | 36.1, 35.4 | 35.3, 35.6 | 0.76 to 1.03 | 72, 72 | (1 token) |
| 27B UD-Q4_K_S | main | 8.6, 8.6 | 7.7, 7.7 | 0.51 each | 1216, 1213 | 36.7, 36.7 |
| | branch | 8.6, 8.7 | 7.4, 7.7 | 0.51 each | 1217, 1214 | 36.8, 36.7 |

No load got slower. The Flash-Next loads differ in the start alone (the weights from the drive to
the devices: 5.6 to 7.6 s on main, 7.0 to 7.9 on the branch; main's first run had them in the
page cache); its warm-up (18.4 s) and the price of a step (9.8 s) take the same on both. The
branch's phase lines: the 35B plan 0.0 s, devices 0.5 to 0.7, budget 0.0, start 2.3 to 2.4,
warm-up 12.1 to 13.9, prices 1.1 to 1.2, log 0.0; Flash-Next start 6.5 to 7.3, warm-up 17.7 to
18.4, prices 9.8; the 27B devices 0.3 to 0.4 and start 7.1 to 8.3 (its price of a step is
measured in the start).

The greedy replies: the 27B gave the same first 64 tokens after each of 12 loads (six a build,
`dcheck.sh`), its first token's log-probabilities within 0.03 of each other on both builds (the
tensor split's shares are measured at each load). The 35B's reply differs from load to load on
main as well (its first token's top log-probability -0.9 to -3.1 over six loads of main, the
tiers and the near pages planned from prices measured at each load). A reply of a single end
token came on both: 2 of 17 loads of the branch, 1 of 18 of main (`dcheck.sh` with the first
token's top 8: the end token among them on 4 loads of the branch and 1 of main, at -2.3 to -4.1).
Flash-Next ended at once on every load of both builds.

`tools/agent-replay.py` on the 35B (`--ram 10G --context 131072 --cache <a fresh directory>`, 50
turns, the prompt growing to 76K, side requests every 10 turns), A B A B in one hold (loads 2.1
to 4.6 at the starts):

| Build | Wall of the 50 turns, s | Prompt of turns 2-50, s | Decode over the 55 requests, tok/s | Median request, tok/s |
| --- | ---: | ---: | ---: | ---: |
| main | 102.9, 105.4 | 65.4, 67.0 | 70.7, 71.1 | 72.1, 72.1 |
| branch | 109.7, 96.8 | 70.4, 65.8 | 68.2, 69.3 | 71.9, 72.0 |

Request by request the decode rates of the two builds agree within half a percent, except for
requests that fall into a slow mode past about 60K tokens (39 to 51 tok/s instead of 67 to 72),
which comes on both builds and on a different number of requests in each run (main 5 and 2, the
branch 6 and 5): that number is what the sums above differ by. The plans were the same (238 to
240 near pages, 9522 to 9544 expert slots).

## T3 on the two cards: the dense Qwen4's tensor split against the split by layers (2026-12-16, Q10)

T3 (`Shape::dense_h`, the guess of Qwen4-27B's shape: 64 layers of 5120, four streams of rank
320, 4 KV heads, an indexer of 16 heads, 28.9 B parameters) written by `q4synth` with Q3_K
weights and BF16 stream mixers: 14.94 GiB, of which the layers' matrices 9.96 GiB, the stream
mixers 3.25 GiB, the indexers 0.71 GiB, embedding and head 1.02 GiB. Through the server
(branch `model/n-split` at 70c7e3c4) on the RTX 4070 and the RTX 3060 with the P2P driver,
`--devices 0,1 --context 40000 --parallel 1 --drafters none`, every prompt with a new first line,
greedy and `ignore_eos`; shares by the copy rate at load (0.584 / 0.416 under the tensor split,
0.583 / 0.417 of the weights' bytes by layers). One exclusive hold, A B A B, the load average at
each start in brackets; a 16K prompt first, then the prompt's seconds and the decode of 128
tokens after it:

| run (load) | 4K prompt | decode at 4K | 32K prompt | decode at 32K |
|---|---:|---:|---:|---:|
| tensor A (1.40) | 25.32 s | 23.41 | 217.43 s | 22.94 |
| layers A (1.45) | 17.84 s | 19.70 | 146.53 s | 19.49 |
| tensor B (1.42) | 25.20 s | 23.38 | 216.50 s | 22.91 |
| layers B (1.48) | 17.81 s | 19.69 | 146.22 s | 19.48 |

An hour before (the branch at a8c4132d, the same settings) two more runs by layers gave the same
times (17.79-17.80 s and 19.68-19.69 tok/s at 4K, 146.06-146.14 s and 19.46-19.48 at 32K); the
tensor split failed there on its first prompt past the indexer's dense limit (its attention
blocks held 2 and 3 KV heads by turns, which device-made lists do not take: fixed in 70c7e3c4).

The tensor split decodes 18 % faster (42.7 against 50.8 ms a token) and reads prompts 1.4 to
1.5 times slower (159 against 225 tok/s at 4K, 148 against 219 at 32K). An agent's turn of 1.4K
new tokens costs it 2.6 s more prompt, which its decode wins back after about 325 tokens of
reply. That is no gain to put on the default path: a load that has to split a dense Qwen4 and is
not told how keeps the split by layers (`TENSOR_SPLIT_BY_DEFAULT` stays false).

What each device reads per token under the tensor split: 9.78 GiB on the RTX 4070 and 8.17 GiB
on the RTX 3060 (the load's estimate; 3 GiB more than the model, since every device holds every
stream mixer whole and the indexer of every attention layer it holds heads of). At the copy
rates measured at load that is about 23 and 27 ms, so of the 42.7 ms a token about 16 ms are
the split's 128 merges a token (two a layer) and the waits around them, not reads. Estimates for
the two cuts Q10 leaves (not built):

- **The stream mixers cut by rank.** `down` cut by its 320 ranks and their partial sums
  gathered (320 floats a row), `up` cut by its output columns and gathered (5120 floats a row):
  two syncs more a mixer, 256 a token, about 2.5 to 5 ms at 10 to 20 µs each. It saves the
  device's other share of 3.25 GiB a token (1.35 GiB on the RTX 4070, 1.9 GiB on the RTX 3060:
  about 3 and 6 ms) and as much VRAM. About even in decode; worth it for the VRAM, and once the
  syncs cost less.
- **The indexer once.** One device scores the blocks and hands the picks to the others: 0.71 GiB
  a token less on the other device (1.5 to 2 ms) and its pooled keys (16 KiB a page and layer),
  for one sync per attention layer (16 a token). A small gain.

Neither touches the 16 ms of merges and waits, the largest part of what the tensor split leaves
of its reads' speed. Why its prompts are slower is not profiled: the partials cross as f16, about
0.67 GB each way per 512 rows (5 MB a merge), which the groups of rows overlap with compute; every
device computes every stream mixer and the indexers of its attention layers; and the RTX 3060
takes 42 % of each matrix by the copy rate, a larger share than its share of the two cards'
compute.

## 2026-12-25: the pipeline that reads the description (steps 1 to 3 of the general pipelines)

The branch `pipelines/one-description` (421f6813: one table of architectures, the dense pipeline
without a type parameter and without hooks) against dev/0.2 at fa4cdd51. Release servers on the
RTX 4070 and the RTX 3060, `--split tensor`, `--kv q8`, `--drafters none`, one sequence, runs
shared with builds of others (loads 6 to 16), in turn: base, branch, branch, base. Decode is the
range over three greedy replies of 300 tokens (English, German, code), prompts the range over four
of about 7 600 tokens.

| Model | Build | Decode, tokens/s (two runs) | Prompts, tokens/s (two runs) |
| --- | --- | --- | --- |
| Qwen3.8-27B `UD-Q4_K_S` | base | 41.2 to 41.3, 41.6 to 41.7 | 1320 to 1329, 1339 to 1343 |
| | branch | 41.5 to 41.6, 41.4 to 41.8 | 1311 to 1334, 1340 to 1345 |
| Muse Glimmer 1.5 30B `UD-Q4_K_XL` | base | 40.2 to 40.4, 40.7 | 1185 to 1190, 1185 to 1190 |
| | branch | 39.7 to 40.6, 40.7 | 1187 to 1190, 1193 to 1196 |

The mixture shares the halves and the kernels that changed: Qwen4-35B-A3B at IQ3_XXS, both cards on
every layer (branch, base, branch, base, loads 4 to 6): decode 105.0 to 109.3 against 106.9 to
109.3 tokens/s, prompts 1446 to 1817 against 1463 to 1817, every reply the same.

No difference; the VRAM of both cards is the same to 4 MiB. Each build answers one of two texts to
some prompts, by which weight layouts a load measured as faster. With the layouts fixed
(`qwen35_run --layouts device` and `file --fingerprint`), all 285 picks of each model and the bits
of their logits are the same in both builds.

**The mixture's suite on both pipelines.** `mixture_pipeline.rs` in its form of today, with 96
experts a layer and with experts read where they lie in a small RAM tier, ran on the commit before the
halves changed (af0ca25c) and on the branch. Every check passes on both, and every number is the
same: logits within 0.161 of the reference on one CUDA device and by layers, 0.134 with both devices
on every layer and on Vulkan; 56 of 64 rows (Vulkan 57) with the reference's most likely token, the
others at most 0.264 of the RMS behind it. So the wider bounds of the suite come from the 96 experts,
not from the change.

## 2026-12-25: the mixture that reads the description (step 4 of the general pipelines)

The branch `pipelines/mixture-description` against dev/0.2 at dcea5c64: the same work with other
types, so nothing may move. RTX 4070 (device 0) and RTX 3060, `--ram 8G`; Qwen4-35B-A3B at IQ3_XXS
unless another is named.

**Plans.** The bytes of every device, the arenas tensor by tensor, the expert maps, the pages and the
tier's floor of six made-up mixtures and of three real headers were written down on the old code
(`tests/golden/mixture-plans.txt`). The new code gives every line. The load logs say the same but
for what a load measures, which differs between two loads of the old build too.

**Bits** (`qwen4exp_bits --serve stream`, two texts, 112 steps each, the logits hashed at every step):
all the same in both builds, for the 35B on one card, on both with every layer shared and on both
split by layers, and for Flash-Next at IQ2_XS with every layer shared. The 35B's greedy replies on
two cards (English, code, a tool call, two prompts of 7 700 tokens, with the MTP block) are the same
too. On one card, and on Vulkan, the old build does not repeat itself: the CPU computes the misses,
and which ones depends on when they arrive.

**Times** (`qwen4exp_run`, `--rows 512`, 128 steps, medians in ms; old, new, new, old; shared with
other work):

| Cards | What | Old | New | New | Old |
| --- | --- | --- | --- | --- | --- |
| both, every layer shared (loads 10 to 18, 9 to 14, 7 to 10, 4 to 7) | a decode step at 1 000 tokens | 9.21 | 9.32 | 9.26 | 9.23 |
| | a decode step at 8 000 | 10.79 | 9.89 | 9.97 | 9.93 |
| | a window of 8 rows at 8 400 | 25.97 | 25.91 | 25.82 | 25.75 |
| | a prompt of 4 096, the third time, tokens/s | 1617 | 1600 | 1613 | 1614 |
| the RTX 4070 (loads 4 to 5) | a decode step at 1 000 tokens | 8.33 | 8.29 | 8.35 | 8.24 |
| | a decode step at 8 000 | 8.98 | 8.91 | 8.90 | 8.87 |
| | a window of 8 rows at 8 400 | 21.38 | 21.29 | 21.24 | 21.23 |
| | a prompt of 4 096, the third time, tokens/s | 2394 | 2416 | 2477 | 2418 |

No difference.
