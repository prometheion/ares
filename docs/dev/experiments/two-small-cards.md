# Experiments: Flash-Next on two small cards

Where Ares loses to Strata on a colleague's machine with two RTX 3060 (2026-11-30), measured
here as far as the machines allow. Dated; not kept current.

## The report and the machine

A colleague runs Flash-Next (Unsloth's `UD-IQ3_XXS`, three parts, 82 GB) through Ares
ae4c72b7 in Docker and through Strata, both with a split by layers. The tester's debrief of
2026-11-30 (`/var/tmp/ares-pair/tester-2026-11-30/`, not in the repository):

| | |
| --- | --- |
| Cards | 2x RTX 3060 12 GB; GPU0 on PCIe 3.0 x4, GPU1 on PCIe 4.0 x16 and driving the display (748 MiB reserve); no peer access (`PHB`) |
| CPU, RAM, drive | Ryzen 5 3500X (6 cores, no SMT), 62 GiB, Kingston NV3 1 TB (QLC NVMe) |
| Ares preset | `devices = 0,1`, `split = layer`, `context = 131072`, `parallel = 4`, `kv = q5`, `ram = 30G`, `drafters = none` |
| Strata | `--spec 4 --mtp ... --kv q4_0 --kv-resident 32768`, GPU1 main and GPU0 helper, `layer_split=auto`, no RAM budget (the page cache) |

Tokens per second (decode: 500 tokens of an essay at temperature 1, the second of two runs;
prefill: a fresh prompt of 13 519 tokens, 8 out, the first run, the second is a cache hit):

| | Decode | Prefill |
| --- | --- | --- |
| Ares, both cards | 20.5 | 405 |
| Ares, `parallel 1`, `context 32768` | 21.7 | 400 |
| Ares, `ram = 34G` | 20.9 | 421 |
| Ares, GPU0 (x4) alone | 14.8 | 296 |
| Strata, MTP drafts | 31.3 | 622 |

Ares could not draft: Unsloth's own MTP file was refused.

## Where Ares loses, in short

- **Decode: Ares did not draft, Strata did.** Ares refused Unsloth's own MTP file (architecture
  `qwen4exp`, the block under llama.cpp's names); it takes it since 9790b5ce. On the test
  machine the block adds 13 to 23 % to the second decode (greedy, `kv = q8`; sampled with the
  colleague's `q5`, 18 to 38 %); on the local x4 + x16 pair 6 to 16 %. Strata's 31.3 includes
  its own drafts.
- **Prefill: `kv = q5` turns off the passes layer by layer.** A long prompt then runs in lent
  steps that each read the experts VRAM lacks again; with `kv = q8` one pass reads them once:
  +45 % on the test machine (630 to 916 tokens/s at 13 560 tokens, above Strata's 622 on the
  colleague's machine). The load now says why a prompt is not read layer by layer.
- **RAM: not the gap.** A tier that holds every expert changes decode by nothing and the prompt
  by 2 % (test machine), 2 to 4 % on the colleague's QLC drive (`ram = 34G`). With the MTP block,
  whose experts halve the VRAM tier, it matters again (+20 % decode from 30G to 48G with `q5`,
  sampled). The load now warns when `--ram` leaves experts on the drive while the machine has
  the memory.
- **The MTP block's VRAM.** Its experts stay resident: 2.49 GiB for Unsloth's recommended
  shared-Q8_0, which on the CPU reference guesses no better than Strata's Q2_0 block (0.66 GiB).
  The split by layers did not count them, so the head's card held its range of layers with
  2.6 GiB fewer slots (25 % of its experts in VRAM against 50 % on the other card); it counts
  them now. On the local cards, whose speeds differ, that moves three layers and changes decode
  and prompts within the spread of single sessions (below); on the colleague's equal cards it is
  what the split means to do.
- **The split** puts the head on the last card, as Strata's main card; the cards take turns on a
  token and on a prompt (neither engine pipelines a single prompt by default). The hand-offs
  through host memory cost the x4 card 7 % of a step; peer access would be worth 22 to 26 %.
- **Six cores** cost decode 10 to 23 % (more with the block) and the prompt nothing.
- **What to set** (the retest list below): `kv = q8`, the model's own MTP file, and no `ram` that
  is smaller than what the machine can give. On the test machine that takes his preset from 26.9
  to 34.0 tokens/s (40.0 with every expert in RAM) and from 630 to 805 tokens/s of prompt.

## What the file is

Read from the headers of the three parts (revision 766911a6 of `unsloth/Qwen3.8-Flash-Next-GGUF`,
the last with three parts; main has four since 2026-11-04): the `UD-IQ3_XXS` file holds **no
IQ3_XXS tensor**. Its experts are gate and up in IQ2_S (layer 2 in IQ3_S) and down in IQ4_NL,
45.3 GiB in all, 1.88 MiB an expert; the n-gram table is 26.8 GiB of IQ4_NL; the dense weights
about 5 GiB (Q6_K, Q8_0, BF16 indexer, F32 routers). So the expert kernels of IQ3_XXS are no
suspect: those of IQ2_S and IQ4_NL are the ones this file runs.

## What the tester's logs say

The counters of the server's log are totals since the load.

- **Decode is not bound by the drive.** In the 20 s of decode from 00:50:30 (about 380
  tokens) the demand reads grew by 1761 (587 experts, 1.08 GiB): 1.5 experts a token of the
  480 picked, at a median 1.1 ms. The 40 GiB the log shows is the total since the load: the
  fill of the tiers at the start (28 GiB of RAM tier and the VRAM slots).
- **"wide steps" are prompts.** Their 15.5 s waited for misses were spent before the decode
  (the warm-up and the first prompts on cold tiers); in steady state a prompt of 58 tokens
  waited 0.0 s for misses.
- **The prompt of 13.5k tokens reads from the drive.** In its 20 s from 00:51:10: 87 % of the
  picks had no slot in VRAM, the layers waited 8.3 s for their route records (the cards'
  work up to the router), 4.4 s for first rounds, 4.0 s for misses and 3.0 s for later rounds;
  the drive delivered 8.18 GiB at 419 MB/s (median 10 ms a read, p99 27 ms: the QLC drive at
  32 chunks in flight). At `ram = 30G` the experts no tier holds (about 15 % of a layer's) are
  read again by every pass.
- **The cards take turns.** nvidia-smi during Ares's decode: GPU0 (x4, the first range of
  layers) 61 % busy, GPU1 (x16, the last range and the head) 38 %; Strata's GPU1 60 to 100 %,
  GPU0 0 to 90 %. Ares gives the x4 card the larger range (the split maximises the smallest
  share of a range's experts in VRAM, and GPU1 has the display's 748 MiB and the head less).

## Which card leads, and how a pass crosses the split

Ares makes the last device of `--devices` the one with the head (and the MTP block); Strata's
app lists "Helpers first, the Main card last" (`app/host/server/native-control.mjs`), and its
engine runs the first layers on the first card. With `devices = 0,1` both put the head on the
x16 card, so the order is no difference between them.

A prompt read layer by layer crosses the split once: the second device waits until it has the
residual of every micro-batch (`device/runtime/pass.rs`, `enqueue_pass`: `while run.received <
run.micro.len()`), and the first device's last layer reaches the last micro-batch only at the
end of its share of the pass. So the two cards work one after the other on a prompt, as on a
token: the time of a pass is the sum of both shares. A pipeline would need the prompt cut into
sub-passes, each of which reads every layer's missing experts again.

## Flash-Next's own MTP files

Unsloth's repository ships the block in `MTP/` (the same files at revision 766911a6 and at
f5d175de): `mtp-Qwen3.8-Flash-Next-shared-{Q8_0,Q4_K_M,BF16}.gguf`, which take the embedding
and the head from the model, and self-contained `mtp-Qwen3.8-Flash-Next-{Q8_0,Q4_K_M,BF16}.gguf`
with copies of both. They are architecture `qwen4exp`, `block_count` 49 and
`nextn_predict_layers` 1, the block as `blk.48.*` under the model's own names and
`nextn.{eh_proj, enorm, hnorm, hc_head_norm, hc_head_down, hc_head_up}` (llama.cpp's converter,
`conversion/qwen4exp.py` and `qwen.py`: `eh_proj` is `fc_embedding` and `fc_hidden` side by
side, the embedding's columns first; every norm weight `1 + w`). Ares reads them since
9790b5ce. What the experts, which stay in VRAM on the card with the head, take there:

| File | Gate, up / down | Experts in VRAM |
| --- | --- | --- |
| `shared-Q8_0` (Unsloth recommends it) | Q8_0 / Q8_0 | 2.49 GiB |
| `shared-Q4_K_M` | Q4_K / Q8_0 | 1.71 GiB |
| Strata's `mtp-q2_0.gguf` | Q2_0 / Q2_0 | 0.66 GiB |

## The RAM tier at 30 and 48 GiB, on the test machine

UD-IQ3_XXS on the test machine (RTX 4060 Ti 16 GB on PCIe 4.0 x4, Core Ultra 5 235HX, 62 GiB,
Samsung 990), the colleague's preset on one card (`--parallel 4 --context 131072 --kv q5
--drafters none`), every session with the model's pages dropped from the page cache first, the
tester's two prompts twice each (tokens/s of the second decode; the first prefill):

| `--ram` | VRAM slots | RAM tier | In no tier | Decode | Prefill 13 560 | Ready after |
| --- | --- | --- | --- | --- | --- | --- |
| 30G (load 1.4) | 4224 (17.2 %) | 15 488 (29.19 GiB, 63 %) | 4864 (9.17 GiB) | 26.9 | 630.5 | 35.3 s |
| 48G (load 7.0) | 4224 | 21 360 (39.79 GiB) | none | 26.7 | 642.4 | 38.2 s |

At 30G the load now warns: "experts: 4864 (9.17 GiB) are in no tier ...: --ram 40G would hold
every expert in RAM". A tier that holds every expert changes decode by nothing and the prompt
by 2 %: on this drive the reads of the experts in no tier are not what bounds either. The
colleague's `ram = 34G` gave +2 % decode and +4 % prompt on a QLC drive. So **a larger RAM
budget does not close the gap**: at most a few percent of the prompt on a slow drive.

## K and V in q5 turn the passes off

`kv = q5` (the colleague's) keeps a pool of exact tiles, and a prompt read alone is then not
read layer by layer (`reads_layer_by_layer`): it runs in lent steps (8192 rows on the 16 GB
card, and by his log on the colleague's cards too), and every step reads the experts VRAM lacks
again.
The same card and file, `--ram 30G`, no drafts:

| `--kv` | VRAM slots | Prompt read | Decode | Prefill 13 560 |
| --- | --- | --- | --- | --- |
| q5 | 4224 | 2 lent steps of up to 8192 rows | 26.9 | 630.5 |
| q8 (load 1.4) | 4560 | 1 pass layer by layer | 29.6 | 915.6 |

`q8` is faster both ways here: the prompt by 45 %, and its step buffers leave 336 more slots
than `q5`'s exact pool. The load now says why a prompt is not read layer by layer.

## The MTP files measured on the test machine

UD-IQ3_XXS, `--ram 30G`, the colleague's preset otherwise, the tester's prompts sampled at
temperature 1 as he ran them (so a draft's acceptance varies from run to run: one session each
is a hint, not a measurement to a few percent). Decode and prefill as above; the acceptance is
the server's per request (accepted of proposed), first and second decode:

| `--kv`, drafter | VRAM slots | Decode 1st / 2nd | Acceptance | Prefill 13 560 |
| --- | --- | --- | --- | --- |
| q5, none | 4224 | 23.3 / 26.9 | | 630.5 |
| q5, shared-Q8_0 | 2304 | 25.7 / 31.7 | 0.59 / 0.66 | 354.5 |
| q5, shared-Q4_K_M | 2880 | 25.7 / 37.2 | 0.62 / 0.80 | 570.6 |
| q5, Strata's mtp-q2_0 | 3504 | 27.3 / 36.9 | 0.69 / 0.72 | 597.0 |
| q8, none | 4560 | 25.6 / 29.6 | | 915.6 |
| q8, shared-Q8_0 | 2496 | 26.5 / 34.0 | 0.70 / 0.82 | 805.0 |
| q5, shared-Q8_0, `--ram 48G` | 2304 | 32.8 / 38.0 | 0.77 / 0.79 | 393.2 |

A link of the block takes 2.75 to 2.93 ms on the RTX 4060 Ti; the first link of a window was
accepted 70 to 74 % of the times it was verified, the second 63 %.

The same greedy (temperature 0), `--kv q8`, `--ram 30G`, so that the blocks guess the same text:

| Drafter | VRAM slots | Decode 1st / 2nd | Acceptance | Link | Prefill 13 560 |
| --- | --- | --- | --- | --- | --- |
| none | 4560 (18.6 %) | 24.8 / 29.2 | | | 917.8 |
| Unsloth shared-Q8_0 | 2496 (10.2 %) | 25.6 / 34.1 | 0.71 / 0.81 | 2.93 ms | 802.2 |
| Unsloth shared-Q4_K_M | 3120 (12.7 %) | 27.5 / 33.1 | 0.64 / 0.72 | 2.75 ms | 806.9 |
| Strata's mtp-q2_0 | 3744 (15.2 %) | 29.4 / 36.0 | 0.68 / 0.64 | 2.88 ms | 835.3 |

Every block adds 13 to 23 % to the second decode and costs the prompt 9 to 13 %; the smaller its
experts, the more slots the tier keeps, and Strata's Q2_0 block is ahead on both here.

With `--ram 48G` (every expert in a tier), greedy, `q8`:

| Drafter | RAM tier | Decode 1st / 2nd | Acceptance | Prefill 13 560 |
| --- | --- | --- | --- | --- |
| none | 21 024 (39.17 GiB) | 26.2 / 30.3 | | 852.8 |
| Unsloth shared-Q8_0 | 22 800 (42.57 GiB) | 33.8 / 40.0 | 0.68 / 0.81 | 774.7 |
| Unsloth shared-Q4_K_M | 22 368 (41.72 GiB) | 32.0 / 39.1 | 0.61 / 0.72 | 775.3 |

With the block, the RAM tier that holds every expert adds 15 to 32 % to decode (34.1 to 40.0 for
Q8_0); without the block 4 to 6 %. The best of these, `q8`, a block and 48 GiB, decodes the
tester's essay at 40 tokens/s and reads his prompt at 775 tokens/s on one 16 GB card, against 26.9
and 630 with his settings.

*Checked against the CPU reference* (`qwen4exp_real` `the_mtp_block_guesses_what_the_trunk_writes`:
fed the trunk's residual, how often the block's largest logit is the token one further, on the
test's English text, which the IQ2_XS trunk wrote; chains of three links from every eighth cell):

| Trunk | Block | Single links right | Chains accepted per link |
| --- | --- | --- | --- |
| IQ2_XS | Unsloth shared-Q8_0 | 65 of 80 | [8, 7, 4] of [10, 8, 7] |
| IQ2_XS | Unsloth shared-Q4_K_M | 65 of 80 | [9, 7, 4] of [10, 9, 7] |
| IQ2_XS | Strata's mtp-q2_0 | 63 of 80 | [9, 6, 3] of [10, 9, 6] |
| UD-IQ3_XXS | Unsloth shared-Q8_0 | 58 of 80 | [7, 6, 4] of [10, 7, 6] |
| UD-IQ3_XXS | Strata's mtp-q2_0 | 58 of 80 | [8, 6, 4] of [10, 8, 6] |

The model's own block is right: it guesses the trunk's text as well as Strata's packing of the
same checkpoint, and its Q8_0 experts guess no better than Q4_K or Q2_0 ones, at 1.5 and 3.8
times their VRAM.

- *The block's experts cost the prompt.* They stay in VRAM (2.49 GiB for Q8_0), so the tier's
  slots fall by half and, with `q5`, the lent steps shrink (6144 rows with Q8_0: the prompt ran
  as 6144, 2048 and 5361 rows, the step of 2048 rows alone 16.7 s). With `q8` the prompt is one
  pass whatever the slots, and the block costs it 12 %.
- *With the block the RAM tier matters again*: from 30G to 48G decode went from 31.7 to 38.0
  (without the block 26.9 to 26.7), since the half-sized VRAM tier misses more.

## Six cores

The colleague's CPU has six cores without SMT. On the test machine the server ran in a cgroup of
its six performance cores (`systemd-run --user --scope -p AllowedCPUs=0-5`: unlike `taskset`, its
threads cannot widen the set when Ares binds its workers), UD-IQ3_XXS, `--ram 30G`, sampled:

| Cores | `--kv`, drafter | CPU job an expert | Decode 1st / 2nd | Prefill 13 560 |
| --- | --- | --- | --- | --- |
| 14 | q5, none (his settings) | 70 us | 23.3 / 26.9 | 630.5 |
| 6 | q5, none | 120 us | 21.1 / 22.1 | 630.3 |
| 14 | q8, shared-Q8_0 | | 26.5 / 34.0 | 805.0 |
| 6 | q8, shared-Q8_0 | | 20.9 / 26.1 | 804.7 |

Six cores cost decode 10 to 18 % with his settings and 21 to 23 % with the block, whose experts
halve the VRAM tier so that the CPU serves more misses; the prompt does not wait for the CPU.
On six cores the recommended settings still give +18 % decode and +28 % prompt over his.

## How Strata reads the prompt on a split

Strata's engine reads a prompt in chunks of up to 8192 rows whose buffers its expert cache can
lend (`--prefill auto`), each stage of a split by layers one after the other; a pipeline of the
stages (`--prefill-pipe R`) is opt-in and off (`engine/src/program/generate.cpp` at c23477403,
the help text). It probes each stage's link (`GpuStage::link_gbps`) and sends a stage's misses
over it by that share, as Ares times an upload per device. So both read the colleague's 13.5k
prompt in two pieces of up to 8192 rows (the tester's log shows Ares's progress at 8192 and
13 512 tokens, 19.1 and 31.2 s), each stage after the other. What a pass layer by layer
(`kv = q8`) changes on the colleague's cards is not measured: on the test machine +45 %.

## The split by layers without peer access, on the local cards

The local RTX 3060 sits on PCIe 3.0 x4 like the colleague's GPU0 and the RTX 4070 on PCIe 4.0
x16 like his GPU1, so `--devices 1,0` puts them in his order: the x4 card first, the x16 card
last with the head (and the MTP block). No `ARES_LIBCUDA`: no peer access, the hand-offs go
through page-locked host memory. Swift IQ2_XS (63.5 GiB, experts 33 GiB), `--ram 16G`, the
colleague's preset otherwise, sampled, the tester's prompts (load at the start of each session):

| Cards (`--devices`) | Layers | VRAM slots | Decode 1st / 2nd | Prefill 13 560 |
| --- | --- | --- | --- | --- |
| x4 first (`1,0`; 1.47) | 3060 0..25, 4070 25..48 | 6225 + 5451 (47.5 %) | 30.5 / 44.8 | 467.8 |
| x4 first, Unsloth's shared-Q8_0 (3.97) | the same | 6250 + 2967 (37.5 %) | 32.2 / 52.0 | 283.4 |
| x16 first (`0,1`; 4.17) | 4070 0..25, 3060 25..48 | 6175 + 5497 (47.5 %) | 36.8 / 49.1 | 491.7 |
| the 3060 alone (`1`; 3.98) | all | 4464 (18.2 %) | 17.7 / 27.5 | 337.9 |

Two cards against the x4 card alone: decode +63 %, the prompt +38 % (the colleague: +39 % and
+37 %). The faster card first decodes 10 to 20 % faster and reads the prompt 5 % faster: the
split balances the share of each card's experts in VRAM, not the cards' speed, and with the
order the 4070 takes 25 layers instead of 23. The MTP block raises decode by 6 and 16 % here and
costs the prompt 39 % with `kv = q5` (the block's experts on the 4070 leave its 23 layers 25 % of
their experts in VRAM).

### Where a decode step goes on the split

`qwen4exp_run --spread layers --ram-gib 16 --cells 8192 --rows 512 --decode-at 4000
--decode-steps 256 --breakdown` (a context of 4000 tokens of German, English and code read in
steps of 512 rows, then 256 decode steps untimed and 256 with timed events; b1; load 1.5 to 6.7):

| | x4 first | x16 first | x4 first, 5 CPU workers | the 3060 alone |
| --- | --- | --- | --- | --- |
| Step, median | 23.24 ms (41.5 tokens/s) | 21.84 ms (44.6) | 23.12 ms (42.8) | 42.33 ms (22.9) |
| Picks in a VRAM slot | 94.4 % | 96.3 % | 96.5 % | 77.6 % |
| Misses a step (on the CPU) | 26.9 (26.5) | 17.6 (17.1) | 16.8 (16.4) | 107.4 (107.4) |
| Waits a step: CPU / file | 1.71 / 0.25 ms | 1.26 / 0.59 ms | 1.38 / 0.46 ms | 4.68 / 11.42 ms |
| Device time, RTX 3060 | 15.09 ms (exchange 1.62) | 14.58 ms (exchange 1.53) | 14.96 ms (exchange 1.58) | |
| Device time, RTX 4070 | 9.05 ms (exchange 0.22) | 8.95 ms (exchange 0.23) | 9.07 ms (exchange 0.22) | |

- *The cards take turns*: the two devices' times add up to the step (24.1 against 23.2 to 27.0
  ms timed), and a step of one row cannot overlap them.
- *The hand-offs through host memory* cost the x4 card 1.5 to 1.6 ms a step ("exchange": its
  copies of the residual and its waits at the lane), the x16 card 0.2 ms: 7 % of a step on the
  x4 card, whichever comes first.
- *With peer access* (the patched driver, `--spread tensor`; the roles' trial put the experts
  only on the 3060) a step takes 17.12 ms (56.6 tokens/s), 22 to 26 % less than either order of
  the split by layers: what peer access is worth on these cards. The colleague's cards have none
  (`PHB`); whether the patched driver gives it to two RTX 3060 behind a host bridge is untested.
- *The CPU* serves the misses at 0.10 to 0.12 ms a layer; five workers do it as fast as fifteen
  while VRAM holds 95 % of the picks. With the colleague's file (1.88 MiB experts, about a third
  of them in VRAM) the misses are several times as many, and his six cores are what serves them.

### The drafters' bytes in the split, A/B

b1 (main's placement) against b2 (the drafters' bytes counted on the head's device), Unsloth's
shared-Q8_0, `--kv q5 --ram 16G`, greedy (load at each session's start):

| Order | Build | Load | Layers on the head's card | Its slots | Decode 1st / 2nd | Acceptance | Prefill |
| --- | --- | --- | --- | --- | --- | --- | --- |
| x4 first | b1 | 1.44 | 4070 25..48 | 2967 | 34.4 / 63.7 | 0.63 / 0.84 | 403.5 |
| x4 first | b2 | 4.17 | 4070 28..48 | 3140 | 33.7 / 58.0 | 0.58 / 0.70 | 405.7 |
| x16 first | b1 | 4.03 | 3060 25..48 | 3013 | 28.0 / 50.8 | 0.55 / 0.61 | 419.7 |
| x16 first | b2 | 3.74 | 3060 28..48 | 3180 | 33.7 / 51.9 | 0.58 / 0.77 | 406.0 |

The head's card gets 5 to 6 % more slots for fewer layers and the other card keeps 4 % fewer
for more; decode moves with the drafts' acceptance, which differs between sessions of the same
greedy text by the windows the policy chooses (0.61 to 0.84), and the prompt within 3 %. Second
round in the colleague's order: (hold-l5).

## Proposals (not built)

Ranked by what they would give the colleague's setup:

1. **Passes layer by layer with the tile formats of K and V** (`q7` to `q4`). They are off
   because the exact tiles convert per step for every layer at once; a pass would have to
   convert per micro-batch and layer. With them, `kv = q5` would read a long prompt as `q8`
   does (+45 % on the test machine) and keep its smaller K and V. Until then the server says
   why it does not.
2. **The MTP block's experts in fewer bits.** Unsloth's shared-Q8_0 takes 2.49 GiB of VRAM for
   experts that guess no better on the CPU reference than Strata's Q2_0 (0.66 GiB): converting
   them at load (to Q4_0, which `ares_quant` writes) would halve that at the cost of load time.
   A trade-off for the owner; until then shared-Q4_K_M (1.71 GiB) is the file to recommend on
   12 GiB cards with `q5`, and Q8_0 is fine with `q8`.
3. **An upload's time from the device.** The cost model divides a layer's misses between the CPU
   and the link by the measured time of an upload, which the store takes from the enqueue to the
   moment a thread serving it sees the copy done. On the split by layers the local x4 card
   measured 73 and 227 us and the x16 card 414 and 753 us, the wrong way round (with peer access
   on 11-23: 950 and 240 us). Events on the upload stream would time the link itself.
4. **A split by the cards' speed.** The split balances the share of each card's experts in VRAM;
   with unequal cards the faster one first decoded 10 to 20 % faster locally. Timing a decode
   step of each card at load, as the roles' trial does for the tensor split, would let the split
   weigh it.
5. **A lent step cut at a checkpoint.** With `q5` and the Q8_0 block on the 16 GB card, a lent
   step of 6144 rows was followed by one of 2048 rows to reach the checkpoint at 8192, which took
   16.7 s alone (the CPU path of steps of up to 2048 rows); two steps of 4096 would reach the same
   checkpoint.
6. **A pipeline of the split's stages for a long prompt** (Strata's `--prefill-pipe`, off by
   default there too): sub-passes would let the cards overlap, at the cost of reading every
   layer's missing experts once per sub-pass.

## The retest list for the tester (2026-11-30)

Build the branch `perf/two-small-cards` (at the commit the coordinator names once it is pushed)
the same way as before:

```sh
cd inference/ares && git fetch origin && git checkout <commit> && cd ../..
docker compose build ares && docker compose up -d --force-recreate ares
```

Run every test as before (`docker restart ares`, the 27B unloaded, the prompt cache cleared, the
two prompts twice), and keep for each test:

- the **whole** Ares log from the start (`docker logs ares > ares-<test>.log 2>&1`), not only the
  tail: the lines `plan:`, `estimate`, `device N (...)`, `experts:` and `steps of up to` say how
  the model was placed;
- `curl -s http://localhost:<port>/metrics > metrics-<test>.txt` after the decode runs;
- `nvidia-smi` samples during the decode **and during the prefill**, as before.

All tests change only `[qwen3.8-flash-next]` (the 27B stays unloaded):

| Test | Change against test 1 of the debrief | What it shows |
| --- | --- | --- |
| A | `kv = q8` | a long prompt read in one pass layer by layer instead of lent steps of up to 8192 rows |
| B | `kv = q8`, `drafters = /models/Qwen3.8-Flash-Next-GGUF/MTP/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf` | the model's own MTP file |
| C | as B with `mtp-Qwen3.8-Flash-Next-shared-Q4_K_M.gguf` | the smaller block: 1.71 GiB of VRAM on GPU1 instead of 2.49 |
| D | as B, and delete `ram = 30G` here and `ram = 44G` in `[*]` (or set `ram = 52G`) | the RAM tier with the block |
| E | Strata without drafts (no `--spec 4` and `--mtp`, or drafting off in its config) | Strata like for like with Ares without drafts |

For B to D the log should name the MTP file in `plan: K in q8, V in q8; the model's MTP block
(...) drafts` and print `draft acceptance = ...` for every request. Also send
`sha256sum /opt/ai/models/Qwen3.8-Flash-Next-GGUF/UD-IQ3_XXS/*.gguf` (which revision of
Unsloth's repository the file is) and the Strata version.
