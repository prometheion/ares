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

Tokens per second, the second of two runs (decode: 500 tokens of an essay at temperature 1;
prefill: a fresh prompt of 13 519 tokens, 8 out):

| | Decode | Prefill |
| --- | --- | --- |
| Ares, both cards | 20.5 | 405 |
| Ares, `parallel 1`, `context 32768` | 21.7 | 400 |
| Ares, `ram = 34G` | 20.9 | 421 |
| Ares, GPU0 (x4) alone | 14.8 | 296 |
| Strata, MTP drafts | 31.3 | 622 |

Ares could not draft: Unsloth's own MTP file was refused.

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
