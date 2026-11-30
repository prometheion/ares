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
  machine the block adds 10 to 18 % at the colleague's settings and 15 to 26 % with `kv = q8`
  (below); on the local x4 + x16 pair 6 to 16 %. Strata's 31.3 includes its own drafts.
- **Prefill: `kv = q5` turns off the passes layer by layer.** A long prompt then runs in lent
  steps that each read the experts VRAM lacks again; with `kv = q8` one pass reads them once:
  +45 % on the test machine (630 to 916 tokens/s at 13 560 tokens, above Strata's 622 on the
  colleague's machine). The load now says why a prompt is not read layer by layer.
- **RAM: not the gap.** A tier that holds every expert changes decode by nothing and the prompt
  by 2 % (test machine), 2 to 4 % on the colleague's QLC drive (`ram = 34G`). With the MTP block,
  whose experts halve the VRAM tier, it matters again (+20 % decode from 30G to 48G). The load
  now warns when `--ram` leaves experts on the drive while the machine has the memory.
- **The MTP block's VRAM.** Its experts stay resident: 2.49 GiB for Unsloth's recommended
  shared-Q8_0, which on the CPU reference guesses no better than Strata's Q2_0 block (0.66 GiB).
  The split by layers did not count them, so the head's card held its range of layers with
  2.6 GiB fewer slots (25 % of its experts in VRAM against 50 % on the other card); it counts
  them now (b2, A/B below).
- **The split** puts the head on the last card, as Strata's main card; the cards take turns on a
  token and on a prompt (neither engine pipelines a single prompt by default).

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

*Checked against the CPU reference* (`qwen4exp_real` `the_mtp_block_guesses_what_the_trunk_writes`,
the UD-IQ3_XXS trunk on the test's English text, written by the IQ2_XS trunk): Unsloth's
shared-Q8_0 guesses 58 of 80 single links right, chains of three are accepted [7, 6, 4] of
[10, 7, 6]; Strata's mtp-q2_0 on the same trunk 58 of 80 and [8, 6, 4] of [10, 8, 6]. On this
text the Q8_0 experts guess no better than the Q2_0 ones, at 3.8 times their VRAM.

- *The block's experts cost the prompt.* They stay in VRAM (2.49 GiB for Q8_0), so the tier's
  slots fall by half and, with `q5`, the lent steps shrink (6144 rows with Q8_0: the prompt ran
  as 6144, 2048 and 5361 rows, the step of 2048 rows alone 16.7 s). With `q8` the prompt is one
  pass whatever the slots, and the block costs it 12 %.
- *With the block the RAM tier matters again*: from 30G to 48G decode went from 31.7 to 38.0
  (without the block 26.9 to 26.7), since the half-sized VRAM tier misses more.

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
| A | `kv = q8` | a long prompt read in one pass layer by layer instead of four lent steps |
| B | `kv = q8`, `drafters = /models/Qwen3.8-Flash-Next-GGUF/MTP/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf` | the model's own MTP file |
| C | as B with `mtp-Qwen3.8-Flash-Next-shared-Q4_K_M.gguf` | the smaller block: 1.71 GiB of VRAM on GPU1 instead of 2.49 |
| D | as B, and delete `ram = 30G` here and `ram = 44G` in `[*]` (or set `ram = 52G`) | the RAM tier with the block |
| E | Strata without drafts (no `--spec 4` and `--mtp`, or drafting off in its config) | Strata like for like with Ares without drafts |

For B to D the log should name the MTP file in `plan: K in q8, V in q8; the model's MTP block
(...) drafts` and print `draft acceptance = ...` for every request. Also send
`sha256sum /opt/ai/models/Qwen3.8-Flash-Next-GGUF/UD-IQ3_XXS/*.gguf` (which revision of
Unsloth's repository the file is) and the Strata version.
