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

Every number below is one session unless it says otherwise, and the sessions of a table ran
one after the other in a fixed order: the tables name the 1-minute load at each start. Where
the fix round ran alternating sessions (A, B, A, B, each started at a load below 1.5), the
section says so.

- **Decode: the drafts are part of the gap, not all of it.** Ares refused Unsloth's own MTP file
  (architecture `qwen4exp`, the block under llama.cpp's names); it takes it since 9790b5ce.
  The block added 13 to 23 % to the second decode on the test machine (single sessions,
  greedy, `kv = q8`; +20 and +28 % in two alternating pairs at low load), 18 to 38 % sampled
  with the colleague's `q5` (single sessions), and
  6 / 16 % on the local x4 + x16 pair. The colleague's gap is +53 % (20.5 against 31.3): the
  best greedy gain takes his 20.5 to about 25, the best single sampled session (+38 %, the
  Q4_K_M block with `q5`) to about 28. **Part of the gap is not explained by the drafts** (more
  than half by the greedy numbers), and nothing here measured Strata without its drafts (retest
  E is the first). What the data
  point to, none of it measured on his machine: his six cores (here -9 to -18 % decode with his
  settings), the QLC drive under a RAM tier that leaves experts in no tier (on the test machine
  with the drive held to 420 MB/s: +3 to 8 % decode from 30G to 48G, alternating), and the
  split's turns and hand-offs through host memory (7 % of a step on the x4 card).
- **Prefill: `kv = q5` turns off the passes layer by layer.** A long prompt then runs in lent
  steps that each read the experts VRAM lacks again; with `kv = q8` one pass reads them once:
  630 to 916 tokens/s at 13 560 tokens on the test machine (three `q5` sessions at 630 to 643,
  two `q8` sessions at 916 and 918; above Strata's 622 on the colleague's machine). The load now
  says why a prompt is not read layer by layer. **But on a split by layers without peer access
  `kv = q8` does not load:** locally (x4 + x16, IQ2_XS, `--ram 16G`) the warm-up's first pass
  stood still on the first card after two layers, and the second card gave up after 30 s
  waiting for its rows ("a step stood still for 30s while the device before handed a pass's
  rows over"), in both orders of the cards, with and without the MTP block, with main's
  placement (b1) and this branch's (b4) alike (four sessions, each at load below 1.5). Not
  fixed: until it is, `q8` is for one card or the tensor split.
- **RAM: on a slow drive the prompt loses half.** On the test machine's fast drive (Samsung 990)
  a tier that holds every expert changed little (single sessions in a fixed order, within their
  spread), and the colleague's `ram = 34G` (+4 GiB, far from a tier that holds every expert) gave
  +2 / +4 %. With the drive's reads held to 420 MB/s (his drive's rate in his log), his settings
  read the 13.5k prompt at 312 and 316 tokens/s with `--ram 30G` and at 606 and 589 with `--ram
  48G` (+91 %, two alternating pairs), and decoded 3 to 8 % faster. So on his QLC drive his
  `ram = 30G` likely costs a large part of the prompt's gap; retest F measures it there. With the
  MTP block, whose experts halve the VRAM tier, the RAM tier matters more (single
  sessions: 31.7 to 37.9 tokens/s from 30G to 48G with `q5`, sampled). The load now warns when
  `--ram` leaves experts on the drive while the machine has the memory.
- **The MTP block's VRAM.** Its experts stay resident: 2.49 GiB for Unsloth's recommended
  shared-Q8_0, which on the CPU reference guesses no better than Strata's Q2_0 block (0.66 GiB).
  The split by layers did not count them, so the head's card held its range of layers with
  2.6 GiB fewer slots than planned; it counts them now (6d4f7e64). That did not balance the
  split: at runtime the head's card still had 1.6 GiB less for slots than the estimate (31 % of
  its layers' experts in VRAM against 42 % on the other card). The rest, found in this round:
  the residual's inbox on every card after the first (0.62 GiB with steps of 8192 rows, with or
  without a block), the embedding rows the block keeps (0.49 GiB), and transit slots sized by
  the block's 5 MiB experts, which never miss (about 0.65 GiB against about 0.2 at the model's
  width). All three are fixed (272e4537, e7aeb3ae, ce50ad86): the estimate now matches the
  runtime to transit (0.25 GiB a card) and the shares come out balanced (38.5 / 38.9 % locally).
  On the local unequal cards that moves two more layers to the slower x4 card: in two
  alternating pairs the first decode was 6 / 10 % faster, the second 21 % slower and the prompt
  16 / 2 % slower than with the transit fix alone. On the colleague's equal cards untested. The
  transit fix alone gives the block's sessions on one card 12 to 13 % more slots, with decode
  within 3 %.
- **The split** puts the head on the last card, as Strata's main card; the cards take turns on a
  token and on a prompt (neither engine pipelines a single prompt by default). The hand-offs
  through host memory cost the x4 card 7 % of a step; peer access would be worth 22 to 26 %.
- **Six cores** cost decode 9 to 23 % (more with the block) and the prompt nothing.
- **What to set** (the retest list below): the model's own MTP file and a `ram` that holds
  every expert (52G on his machine, or none); `kv = q8` only once its passes load on a split by
  layers (above). On the test machine (one card), sampled, at his `ram = 30G`: from 26.9 to 33.9 tokens/s and from 630 to 805 tokens/s
  of prompt (single sessions, the second at load 6.5). Greedy with every expert in RAM (`--ram
  48G`, other sessions) the block decoded at 39.9. Whether `ram` above 30G helps on his drive is
  what retest D and F answer.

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
tester's two prompts twice each (tokens/s of the second decode; the first prefill). Single
sessions, 30G first:

| `--ram` | Load at start | VRAM slots | RAM tier | In no tier | Decode | Prefill 13 560 | Ready after |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 30G | 1.42 | 4224 (17.2 %) | 15 488 (29.19 GiB, 63 %) | 4864 (9.17 GiB) | 26.9 | 630.5 | 35.3 s |
| 48G | 5.65 | 4224 | 21 360 (39.79 GiB) | none | 26.7 | 642.4 | 38.2 s |

Greedy with `--kv q8` (single sessions, 30G first): decode 29.1 against 30.3 (+4 %), the prompt
917.8 against 852.8 (-7 %; two `q8` sessions at 30G gave 915.6 and 917.8, so the drop is more
than their spread and is not explained).

At 30G the load now warns: "experts: 4864 (9.17 GiB) are in no tier ...: --ram 40G would hold
every expert in RAM". On this drive (4 GB/s) the reads of the experts in no tier are not what
bounds decode or the prompt. That says nothing of the colleague's QLC drive: his log of the
13.5k prompt read 8.18 GiB at 419 MB/s (median 10 ms a read) and waited 4.0 of 19.8 s of layer
time for misses at `ram = 30G`, and every lent step of `q5` reads the missing experts again. His
`ram = 34G` (+4 GiB, still far from a tier that holds every expert) gave +2 % decode and +4 %
prompt.

*The drive held to the colleague's rate* (fix round): the server in a cgroup whose reads of the
system drive are limited to 420 MB/s (`systemd-run --user --scope -p "IOReadBandwidthMax=/dev/nvme0n1
420M"`; dd read 434 MB/s in it against 4.0 GB/s outside), his settings (`--kv q5 --drafters
none`), sampled, alternating 30G and 48G, each session started below load 1.5, the model's
pages dropped from the page cache first:

| Session | `--ram` | In no tier | Decode 1st / 2nd | Prefill 13 560 | Read from the drive in the runs | Ready after |
| --- | --- | --- | --- | --- | --- | --- |
| c1 | 30G | 4864 (9.17 GiB) | 24.0 / 28.8 | 311.6 | 14.5 GiB | 114.6 s |
| c1 | 48G | none | 25.8 / 29.8 | 605.9 | 5.2 GiB | 111.0 s |
| c2 | 30G | 4864 (9.17 GiB) | 24.0 / 28.3 | 316.2 | 15.1 GiB | 114.7 s |
| c2 | 48G | none | 26.0 / 30.4 | 589.4 | 5.0 GiB | 110.8 s |

On a drive of his rate the tier that holds every expert reads the prompt 1.9 times as fast and
decodes 3 to 8 % faster (the first decode 8 %): the experts in no tier are read again by every
lent step of `q5`. The fill of the tiers at load takes 111 to 115 s there either way (35 s on the
fast drive). On the fast drive (the table above) neither changed much. The test machine's other
differences from his (one 16 GB card, 14 cores) remain; retest F measures it on his machine.
Since Ares already takes what the machine has when `--ram` is not named, the load's warning
(the experts a named `--ram` leaves on the drive while the machine has the memory) is the
change; whether a named limit that small deserves more than a warning is the owner's call.

## K and V in q5 turn the passes off

`kv = q5` (the colleague's) keeps a pool of exact tiles, and a prompt read alone is then not
read layer by layer (`reads_layer_by_layer`): it runs in lent steps (8192 rows on the 16 GB
card, and by his log on the colleague's cards too), and every step reads the experts VRAM lacks
again.
The same card and file, `--ram 30G`, no drafts:

| `--kv` | Load at start | VRAM slots | Prompt read | Decode | Prefill 13 560 |
| --- | --- | --- | --- | --- | --- |
| q5 | 1.42 | 4224 | 2 lent steps of up to 8192 rows | 26.9 | 630.5 |
| q8 | 1.41 | 4560 | 1 pass layer by layer | 29.5 | 915.6 |

`q8` is faster both ways here: the prompt by 45 % (the other sessions agree: `q5` 630.3 and 643.1
on six cores, `q8` 917.8 greedy), and its step buffers leave 336 more slots than `q5`'s exact
pool; decode by 10 %, single sessions. On one card. On the local split by layers without peer
access `q8` did not load (the warm-up's pass stood still, see the summary), so this is no setting
for the colleague's two cards yet. The load now says why a prompt is not read layer by layer.

## The MTP files measured on the test machine

UD-IQ3_XXS, `--ram 30G`, the colleague's preset otherwise, the tester's prompts sampled at
temperature 1 as he ran them (so a draft's acceptance varies from run to run: one session each
is a hint, not a measurement to a few percent). The sessions ran in a fixed order, each
drafter's after another session (load 6 to 7.5 at their start), the drafterless ones first after a
pause (load 1.4): the load favours the sessions without drafts. Decode and prefill as above; the
acceptance is the server's per request (accepted of proposed), first and second decode; VRAM
slots before the transit fix of this round:

| `--kv`, drafter | Load at start | VRAM slots | Decode 1st / 2nd | Acceptance | Prefill 13 560 |
| --- | --- | --- | --- | --- | --- |
| q5, none | 1.42 | 4224 | 23.2 / 26.9 | | 630.5 |
| q5, shared-Q8_0 | 7.02 | 2304 | 25.7 / 31.7 | 0.59 / 0.66 | 354.5 |
| q5, shared-Q4_K_M | 7.51 | 2880 | 25.7 / 37.1 | 0.62 / 0.80 | 570.6 |
| q5, Strata's mtp-q2_0 | 6.75 | 3504 | 27.3 / 36.8 | 0.69 / 0.72 | 597.0 |
| q8, none | 1.41 | 4560 | 25.6 / 29.5 | | 915.6 |
| q8, shared-Q8_0 | 6.49 | 2496 | 26.4 / 33.9 | 0.70 / 0.82 | 805.0 |
| q5, shared-Q8_0, `--ram 48G` | 7.49 | 2304 | 32.7 / 37.9 | 0.77 / 0.79 | 393.2 |

A link of the block takes 2.75 to 2.93 ms on the RTX 4060 Ti; the first link of a window was
accepted 70 to 74 % of the times it was verified, the second 63 %.

The same greedy (temperature 0), `--kv q8`, `--ram 30G`, so that the blocks guess the same text
(single sessions in this order, the same load bias):

| Drafter | Load at start | VRAM slots | Decode 1st / 2nd | Acceptance | Link | Prefill 13 560 |
| --- | --- | --- | --- | --- | --- | --- |
| none | 1.48 | 4560 (18.6 %) | 24.7 / 29.1 | | | 917.8 |
| Unsloth shared-Q8_0 | 7.82 | 2496 (10.2 %) | 25.6 / 34.1 | 0.71 / 0.81 | 2.93 ms | 802.2 |
| Unsloth shared-Q4_K_M | 7.27 | 3120 (12.7 %) | 27.4 / 33.0 | 0.64 / 0.72 | 2.75 ms | 806.9 |
| Strata's mtp-q2_0 | 8.73 | 3744 (15.2 %) | 29.3 / 35.9 | 0.68 / 0.64 | 2.88 ms | 835.3 |

In these sessions every block added 13 to 23 % to the second decode and cost the prompt 9 to
13 %; the smaller its experts, the more slots the tier keeps, and Strata's Q2_0 block was ahead
on both.

*Alternating, at low load* (fix round, the transit fix built in: b3, 272e4537): no block and
shared-Q8_0 in turn (none, Q8_0, none, Q8_0), greedy, `--kv q8 --ram 30G`, each session started
below load 1.5:

| Session | Drafter | Load at start | VRAM slots | Decode 1st / 2nd | Acceptance | Prefill 13 560 |
| --- | --- | --- | --- | --- | --- | --- |
| a1 | none | 1.44 | 4560 (18.6 %) | 24.8 / 28.8 | | 900.3 |
| a1 | shared-Q8_0 | 1.44 | 2832 (11.5 %) | 28.5 / 34.6 | 0.61 / 0.69 | 815.6 |
| a2 | none | 1.39 | 4560 | 24.9 / 29.0 | | 900.7 |
| a2 | shared-Q8_0 | 1.43 | 2832 | 28.1 / 37.1 | 0.57 / 0.80 | 814.5 |

The block adds 13 to 15 % to the first decode, 20 and 28 % to the second (the acceptance of the
second varies, 0.69 and 0.80), and costs the prompt 9.5 %, both pairs alike. With transit sized
by the model's layers the block's sessions keep 2832 slots instead of 2496 (+13 %).

With `--ram 48G` (every expert in a tier), greedy, `q8` (single sessions in this order):

| Drafter | Load at start | RAM tier | Decode 1st / 2nd | Acceptance | Prefill 13 560 |
| --- | --- | --- | --- | --- | --- |
| none | 1.41 | 21 024 (39.17 GiB) | 26.1 / 30.3 | | 852.8 |
| Unsloth shared-Q8_0 | 6.05 | 22 800 (42.57 GiB) | 33.8 / 39.9 | 0.68 / 0.81 | 774.7 |
| Unsloth shared-Q4_K_M | 6.61 | 22 368 (41.72 GiB) | 32.0 / 39.0 | 0.61 / 0.72 | 775.3 |

Against the greedy sessions at 30G, the tier that holds every expert gave 17 to 18 % more second
decode with a block (34.1 to 39.9 for Q8_0, 33.0 to 39.0 for Q4_K_M) and 4 % without (29.1 to
30.3). The best of these, `q8`, a block and 48 GiB, decoded the tester's essay at 39.9 tokens/s
greedy and read his prompt at 775 tokens/s on one 16 GB card; his settings gave 26.9 and 630
sampled (another session, so not like for like).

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
- *With the block the RAM tier matters more*: from 30G to 48G decode went from 31.7 to 37.9
  (sampled, single sessions; without the block 26.9 to 26.7), since the half-sized VRAM tier
  misses more.

## Six cores

The colleague's CPU has six cores without SMT. On the test machine the server ran in a cgroup of
its six performance cores (`systemd-run --user --scope -p AllowedCPUs=0-5`: unlike `taskset`, its
threads cannot widen the set when Ares binds its workers), UD-IQ3_XXS, `--ram 30G`, sampled:

| Cores | `--kv`, drafter | Load at start | CPU job an expert | Decode 1st / 2nd | Prefill 13 560 |
| --- | --- | --- | --- | --- | --- |
| 14 | q5, none (his settings) | 1.42 | 70 us | 23.2 / 26.9 | 630.5 |
| 6 | q5, none | 0.18 | 120 us | 21.1 / 22.1 | 630.3 |
| 14 | q8, shared-Q8_0 | 6.49 | | 26.4 / 33.9 | 805.0 |
| 6 | q8, shared-Q8_0 | 0.22 | | 20.9 / 26.0 | 804.7 |

In these single sessions six cores cost decode 9 to 18 % with his settings and 21 to 23 % with
the block, whose experts halve the VRAM tier so that the CPU serves more misses (the 14-core
session with the block started at load 6.5, which, if anything, favours the six cores); the
prompt does not wait for the CPU. On six cores the recommended settings gave +18 % decode and
+28 % prompt over his.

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
colleague's preset otherwise, sampled, the tester's prompts; single sessions in this order (load
at the start of each):

| Cards (`--devices`) | Load at start | Layers | VRAM slots | Decode 1st / 2nd | Prefill 13 560 |
| --- | --- | --- | --- | --- | --- |
| x4 first (`1,0`) | 1.47 | 3060 0..25, 4070 25..48 | 6225 + 5451 (47.5 %) | 30.4 / 44.7 | 467.8 |
| x4 first, Unsloth's shared-Q8_0 | 3.97 | the same | 6250 + 2967 (37.5 %) | 32.2 / 51.9 | 283.4 |
| x16 first (`0,1`) | 4.17 | 4070 0..25, 3060 25..48 | 6175 + 5497 (47.5 %) | 36.8 / 49.1 | 491.7 |
| the 3060 alone (`1`) | 3.98 | all | 4464 (18.2 %) | 17.7 / 27.4 | 337.9 |

Two cards against the x4 card alone: decode +63 %, the prompt +38 % (the colleague: +39 % and
+37 %). The faster card first decoded 10 to 21 % faster and read the prompt 5 % faster (single
sessions, the x16-first one at load 4.2 against 1.5): the split balances the share of each
card's experts in VRAM, not the cards' speed, and with the order the 4070 takes 25 layers
instead of 23. The MTP block raised decode by 6 and 16 % here and cost the prompt 39 % with
`kv = q5` (main's split left the 4070's 23 layers 25 % of their experts in VRAM beside the
block's).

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
- *With peer access* (the patched driver, `--spread tensor`; the roles' trial put all the dense
  work on the 4070, core share 1.0 with the shared expert on the mixer, and the experts on both:
  slot shares 0.396 | 0.604, 5376 slots on the 4070 and 8208 on the 3060) a step takes 17.12 ms
  (56.6 tokens/s), 22 to 26 % less than either order of the split by layers (one profile run
  each): what peer access is worth on these cards. The colleague's cards have none
  (`PHB`); whether the patched driver gives it to two RTX 3060 behind a host bridge is untested.
- *The CPU* serves the misses at 0.10 to 0.12 ms a layer; five workers do it as fast as fifteen
  while VRAM holds 95 % of the picks. With the colleague's file (1.88 MiB experts, about a third
  of them in VRAM) the misses are several times as many, and his six cores are what serves them.

### The drafters' bytes in the split

b1 (main's placement) against b2 (the drafters' bytes counted on the head's device, 6d4f7e64),
Unsloth's shared-Q8_0, `--kv q5 --ram 16G`, greedy; one session each in the order of the table
(not alternating):

| Order | Build | Load at start | Layers on the head's card | Its slots (of them the block's) | K and V in VRAM | Decode 1st / 2nd | Acceptance | Prefill | Ready after |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| x4 first | b1 | 1.44 | 4070 25..48 | 2967 in 6.55 GiB (512) | 69 760 tokens | 34.3 / 63.5 | 0.63 / 0.84 | 403.5 | 91.0 s |
| x4 first | b2 | 4.17 | 4070 28..48 | 3140 in 6.80 GiB (512) | 59 264 tokens | 33.6 / 57.8 | 0.58 / 0.70 | 405.8 | 40.0 s |
| x16 first | b1 | 4.03 | 3060 25..48 | 3013 in 6.61 GiB (512) | 70 272 tokens | 27.9 / 50.7 | 0.55 / 0.61 | 419.7 | 50.5 s |
| x16 first | b2 | 3.74 | 3060 28..48 | 3180 in 6.85 GiB (512) | 58 880 tokens | 33.6 / 51.8 | 0.58 / 0.77 | 406.0 | 77.5 s |

Both cards were full in every session (11.28 to 11.39 GiB taken of 11.5, 185 to 245 MiB free);
what moves is how the bytes divide. With b2 the head's card holds 3 layers fewer with 5 to 6 %
more slots, the other card 3 more with 4 % fewer, and K and V of 15 % fewer tokens stay in
VRAM (the pages in VRAM are a share of the slots' room): more of a deep context goes to RAM.
The load times differ by the warm-up and the fill from its heat (22 to 41 s of the 40 to 91 s),
not by the build. Decode moved with the drafts' acceptance, which differs between sessions of
the same greedy text by the windows the policy chooses (0.61 to 0.84), and the prompt stayed
within 4 %: no speed claim either way.

*b2 did not balance the split.* The estimate gave the head's card (the 4070, x4 first) room for
5.92 GiB of slots, 42.1 % of its 20 layers' experts, and the other card 43.2 %; at runtime the
head's card had 3140 slots in 6.80 GiB, of which 2.49 GiB are the block's 512 experts: 4.31 GiB,
30.7 % of its layers' experts, against 42.0 % (6020 slots) on the other card (x16 first: 31.1
against 41.6 %; a second b2 session x4 first, `l5-b2-1`, placed exactly the same). The head's
card had 1.61 GiB less for the model's slots than estimated, the other card 0.22 GiB, and
without a block (`l1-x4first-none`) the head's card 0.84 GiB less (8.30 GiB estimated, 7.46 at
runtime). What the estimate left out, found from the ledger that the load now lists (on the
test machine's one card, where the estimate is within 0.05 GiB of the runtime besides transit)
and from the code:

| Left out | Where | Bytes |
| --- | --- | --- |
| The inbox of the residual: two parcels of a step's rows (`Model::links`, 8192 rows × 10 240 floats each), which the runtime takes before the model opens | every card after the first, with or without a block | 0.62 GiB |
| The rows of the embedding table the MTP block keeps for every token it can draft | the head's card, with a block | 0.49 GiB (497 MiB) |
| Transit, sized by the largest slot of the card's layers, the block's resident 4.98 MiB experts among them | the head's card, with a block | about 0.65 GiB, against about 0.2 at the model's width |
| Transit at the model's width | every card | about 0.2 GiB (the other card's 0.22) |

All but the last are fixed in this round: transit is sized by the layers that can miss (a
resident layer never misses; 272e4537, with a test of the store,
`transit_is_sized_by_the_layers_that_can_miss`), the placement counts the inbox on every
device after the first (e7aeb3ae, with a test that the receiving device's bytes hold it), and
the drafters' bytes count the kept embedding rows (ce50ad86). The transit fix applies to one
card as well: on the test machine the block's sessions keep 2832 slots instead of 2496 (the
alternating sessions above). What the three do to the split on two cards:

Two alternating pairs on the local cards, the colleague's order (x4 first), shared-Q8_0,
`--kv q5 --ram 16G`, greedy, each session started below load 1.5: b3 (transit fixed, the split
as b2) against b4 (the inbox and the kept rows counted too, ce50ad86). Shares of the model's
experts in VRAM at runtime (the block's 512 slots aside):

| Session | Build | Layers 3060 / 4070 | Slots 3060 / 4070 | In VRAM 3060 / 4070 | K and V in VRAM | Decode 1st / 2nd | Acceptance | Prefill | Lent steps | Ready after |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| l6 | b4 | 0..30 / 30..48 | 5910 / 3582 | 38.5 / 38.9 % | 58 112 tokens | 33.4 / 53.1 | 0.55 / 0.69 | 341.1 | 7424 rows | 47.7 s |
| l6 | b3 | 0..28 / 28..48 | 6020 / 3460 | 42.0 / 33.8 % | 59 264 tokens | 31.7 / 67.1 | 0.53 / 0.75 | 408.2 | 7680 rows | 39.1 s |
| l7 | b4 | 0..30 / 30..48 | 5910 / 3582 | 38.5 / 38.9 % | 58 112 tokens | 36.7 / 51.9 | 0.54 / 0.70 | 414.7 | 7424 rows | 46.3 s |
| l7 | b3 | 0..28 / 28..48 | 6020 / 3460 | 42.0 / 33.8 % | 59 264 tokens | 33.5 / 65.6 | 0.54 / 0.81 | 424.6 | 7680 rows | 39.3 s |

(b2 in the same order and settings, `l5-b2-1` at load 1.48: 3140 slots on the 4070, 30.7 %;
decode 37.0 / 48.0, acceptance 0.63 / 0.59, prefill 381.5.) Without a block b4 places as main
(`l6-b4-none`: 3060 0..25 / 4070 25..48, 48.6 / 46.3 %; the estimate now says 47.6 % for the
4070 where it said 51.5).

- *The estimate holds now.* b4's estimate gave 39.8 / 40.9 %, the runtime 38.5 / 38.9 %: the
  gap is transit on each card (0.25 GiB). The shares are balanced, as the split means.
- *The transit fix* gives the head's card 320 slots more (3140 to 3460) with the split
  unchanged; on the test machine's one card 288 to 336 more (below).
- *Balanced shares are not faster on these unequal cards.* b4 moves two more layers to the
  slower RTX 3060 on x4: the first decode was 6 and 10 % faster than b3's, the second 21 % slower
  in both pairs (with the drafts accepted less: 0.69 / 0.70 against 0.75 / 0.81, the windows the
  policy chose from the step's price differing), and the prompt 16 and 2 % slower. On the
  colleague's two equal cards balanced shares are what the split is for; there it is untested
  (the retest list). The split weighs no card's speed (proposal 4).

The transit fix alone on the test machine's one card, alternating (b2, b3, b2, b3), Unsloth's
shared-Q8_0, `--kv q5 --ram 30G`, greedy, each session started below load 1.5:

| Session | Build | VRAM slots | Decode 1st / 2nd | Acceptance | Prefill 13 560 |
| --- | --- | --- | --- | --- | --- |
| b1 | b2 | 2352 (9.6 %) | 26.3 / 35.0 | 0.72 / 0.75 | 519.1 |
| b1 | b3 | 2640 (10.7 %) | 26.6 / 34.6 | 0.72 / 0.76 | 456.4 |
| b2 | b2 | 2352 | 25.2 / 34.1 | 0.66 / 0.78 | 375.2 |
| b2 | b3 | 2640 | 27.0 / 35.1 | 0.73 / 0.78 | 457.4 |

288 more slots (+12 %); decode within 3 % (the first +1 and +7 %), and the prompt with `q5` and
the block varies more between two sessions of the same build (375 to 519) than between the
builds: no speed claim. VRAM and the load's time are the same (35 to 36 s to ready).

## The pass that stood still on a split by layers (#122)

2026-11-30 evening, branch `fix/q8-layer-split`, the local RTX 3060 x4 + RTX 4070 x16, Swift
IQ2_XS, `--ram 16G --parallel 4 --context 131072 --kv q8 --split layer --drafters none`, every
start with an empty cache directory, so that it reads the warm-up text (564 rows) as one pass;
each start below load 5 but the first (load 20).

| Start | Build | Cards, peer access | Outcome |
| --- | --- | --- | --- |
| r2 | main 192928b8 | `1,0`, none | stood still at layer 1 of the first card (`[2, 0]` enqueued, `[1, 0]` handled), GPUs at 0 % |
| r3 | main 192928b8 | `1,0`, `ARES_LIBCUDA` | the same: not the host route |
| r1 | main + prints, no LTO | `1,0`, none | loaded, the warm-up's pass in 249 s (rounds of 22 experts every 5 to 23 s) |
| r4 | main + prints after 25 s | `1,0`, none | stood still at layer 0; 66 experts of 419 in 67 s |
| r5 | main + lock timers | `1,0`, none | stood still at layer 0; waits for the store's lock of 7.4, 20.5 and 26.0 s |
| r6 | the same binary, helpers yield | `1,0`, none | loaded in 37 s, the warm-up's pass in 22.2 s, no wait over 50 ms |

The first device's rounds of a layer's missed experts take the store's lock and wait for it; the
second device waits for the pass's rows serving the store, with `try_lock` in a tight loop. In r5
the helper took the store 30.3 million times (32 s of holds, none over 50 ms) while the first
device waited for it seconds at a time: std's mutex is not fair. A lent step on the split (`q5`)
waits for its rows in the link without serving the store, and one card has no second thread: so
only the passes stood still. The fix (`device/yielding.rs`): a thread that only serves the store
takes its lock only while no thread waits for it.

What guards it is a host test: in `yielding.rs`, two helpers spin on the lock while a thread
takes it 2000 times, and no wait may see a helper take it more than once (with a plain
`try_lock` it failed 20 runs in 20). The GPU test of the placement
(`flash_next_reads_prompts_layer_by_layer_on_a_split_without_peer_access`) passes on main too:
the review ran it there (the test profile, `--ram 8G`), and the warm-up's pass took 51.6 s
against 22 s with the fix, but it did not stand still. It checks that the split runs without
peer access and answers, not the stall.

With the fix (346443a7, release build), each start loaded:

| Start | Load at start | Cards, peer access, K and V | Ready | Warm-up pass | A prompt of 5465 tokens |
| --- | --- | --- | --- | --- | --- |
| r7 | 3.54 | `1,0`, none, q8 | 39.8 s | 24.2 s | |
| r8 | 3.17 | `0,1`, none, q8 | 36.2 s | 23.0 s | |
| r9 | 3.50 | `1,0`, `ARES_LIBCUDA`, q8 | 37.4 s | 24.0 s | |
| r10 | 3.45 | `1,0`, none, q8, Unsloth's shared-Q8_0 | 38.1 s | 21.8 s | |
| r11 | 4.16 | `1,0`, none, q5 (lent steps) | 50.7 s | 31.5 s | |
| r12 | 18.52 | `1,0`, none, q8 | 68.9 s | 44.6 s | 205.7 tokens/s |
| r13 | 19.17 | `1,0`, none, q8, Unsloth's shared-Q8_0 | 62.1 s | 28.4 s | 406.2 tokens/s |
| r14 | 10.84 | `1,0`, none, q5 (lent steps) | 42.5 s | 24.6 s | 316.6 tokens/s |

Single starts in a row, the tiers cold, r12 to r14 beside other work: no speed claim. The
alternating comparisons are owed.

Does the rule slow a pass where peer access works? On the split by layers main's pass did not run
at all, so the check is the tensor split (both devices on every layer, the patched driver), main
against the fix in turn, `--devices 0,1 --split tensor --kv q8 --ram 16G`, a prompt of 17 761
tokens read alone (one pass), each start from an empty cache directory, alone on the machine
(`quiet.sh exclusive`):

| Start | Build | Load at start | Ready | Warm-up pass | Prompt | Decode, 60 tokens |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | main 192928b8 | 5.83 | 140.9 s | 117.1 s | 394.6 tokens/s | 16.0 |
| 2 | fix 346443a7 | 2.69 | 110.6 s | 87.7 s | 471.2 tokens/s | 14.9 |
| 3 | main 192928b8 | 2.33 | 146.5 s | 123.6 s | 361.5 tokens/s | 15.5 |
| 4 | fix 346443a7 | 2.93 | 123.8 s | 100.9 s | 461.7 tokens/s | 15.4 |

The prompt +17 to +30 % and the warm-up 15 to 29 % shorter with the rule, probably because
the two devices of every layer took the store from each other too. Decode within 4 % over 60
tokens, too few to say; an A/B of decode is owed. The tensor split's warm-up pass (564 rows)
took 88 to 124 s against 22 to 24 s on the split by layers, both from cold tiers: not looked
into.

## The pass that stood still with both devices on every layer (#135)

2026-12-01 and 02, the local RTX 4070 + RTX 3060 (both on every layer, the patched driver), Swift
IQ2_XS, `--ram 8G --drafters mtp-q2_0.gguf`, every start with an empty cache directory, beside the
other agents' builds (load 3 to 35) unless said.

**On main** (87de7a55, test wave 1, lane api): fresh prompts of 190 to 900 tokens one after
another (`stall-main.py`: cycles in the thinking, eight passes of 364 tokens, six of 150 to 860)
stood still after 98 and 196 requests, with `per part [2, 1] layers are enqueued and [1, 0] have
their route record handled`, and the engine kept 11.29 + 11.14 GiB, its threads and a hung
reload. A build with prints of the picks' count stood still after about 220 requests and said
why, for 31 s: the worker waited for count 1 while the count was 2 (it had missed it), and the
mixer for count 2, whose copies wait on its device for the worker's output of layer 0.

**The fix** (`Enqueued` in `device/misses.rs`: a count beyond the layer says its picks have
arrived), on two cards:

- `a_pass_whose_worker_comes_late_to_every_layer_answers` holds the worker until the mixer has
  enqueued the next layer's copies. With main's rule its first pass (20 rows) stands still with
  the field's message; with the fix every pass of 2, 3 and 4 micro-batches answers.
- A checksum of the picks each part read, for every layer of 12 passes of 20, 40 and 64 rows, with
  the worker in time and late: the worker's were the mixer's in every layer. The tokens were the
  same in time and late (one in-time run of 40 rows flipped a near tie at token 6; the tiers fill
  during the first request).
- The stress of main on the fix (`ares` 99057d3c), holds of 12 minutes:

| Hold | Load | Requests | Answered | Slowest |
| --- | --- | --- | --- | --- |
| 1 | 8 to 35 | 240 | 240 | 29.0 s (a pass of 364 tokens at load 26.8, the next 3.4 s) |
| 2 | 5 to 29 | 272 | 272 | 11.5 s |
| 3 | 3 to 7 | 256 | 256 | 11.3 s |
| 4 | 4 to 8 | 272 | 272 | 11.5 s |
| 5 | 4 to 8 | 320 | 320 | 11.2 s |

An hour, 1360 requests, none stood still. Main stood still within 6 and 10 minutes.

**The take-down.** A forced stall in the server: ptrace held the mixer's thread 1.5 s into a
prompt of about 900 tokens, 45 s long. The step stood still (`44s ... [13, 13] enqueued,
[12, 13] handled`), and 1 s later the engine had no thread left and held nothing on either card
(4 MiB used); the next request loaded the model again and answered in 27.7 s, a pass after it
too. Main kept both cards' memory and could not load again. Holding the worker's thread the same
way did not fail the step: the request answered 45 s late. The mixer's thread slept meanwhile,
most likely on the store's lock, which the held thread then had; a wait on a lock does not count
toward the limit. In the tests (`an_engine_that_failed_gives_its_threads_and_its_memory_back`: a
pass that stands still at layer 0 and 2, an error and a panic on either device in a pass and
between tokens) every engine stopped in 0.12 to 0.18 s; with main's drains the first case
stopped after the 10 s patience, a thread and 394 MiB left.

**Not slower**, `ab.py`: four prompts each of 398, 896, 1752 and 4324 tokens and 96 tokens of
decode, a start per arm, alone on the machine (`quiet.sh exclusive`), load below 1.5 at each start
(2.5 to 6.8 during, the server's own); medians in tokens/s, main / fix:

| Pair, order | Load at start | 398 | 896 | 1752 | 4324 | Decode (398 to 4324) |
| --- | --- | --- | --- | --- | --- | --- |
| 1, main first | 1.48 / 1.47 | 32.9 / 46.2 | 74.0 / 99.2 | 144.2 / 168.1 | 302.7 / 342.5 | 36.6-40.7 / 39.3-42.6 |
| 2, fix first | 1.40 / 1.43 | 44.4 / 48.5 | 96.7 / 88.4 | 140.1 / 153.9 | 300.5 / 327.1 | 34.5-39.5 / 35.6-42.4 |

Not slower: the fix is ahead in 7 of 8 prompt medians, in both orders, and behind once (896
tokens in pair 2, 9 %); main's own medians differ by up to 35 % between the pairs, so no gain is
claimed (perhaps the MTP block that follows a pass, which now serves the store while it waits for
the micro-batch before, where it waited in the driver). Decode goes with the drafts accepted
(0.37 to 0.64 a draft) on both.

## Proposals (not built)

Ranked by what they would give the colleague's setup:

0. **The pass on a split by layers without peer access stands still** (a bug, on main too): with
   `kv = q8` the first card stops after two layers of the warm-up's pass and the second gives up
   after 30 s waiting for its rows. Until it is found, the passes below help one card only.
   Found and fixed the same evening (#122, "The pass that stood still on a split by layers"
   below): the store's lock, with peer access too.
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
docker compose build ares
```

Test C needs the smaller MTP file, from the same revision as the Q8_0 one (1 907 151 936 bytes):

```sh
cd /opt/ai/models/Qwen3.8-Flash-Next-GGUF/MTP
curl -L -o mtp-Qwen3.8-Flash-Next-shared-Q4_K_M.gguf \
  https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF/resolve/f5d175de2cf7f720d45d6064019a81fcf056e986/MTP/mtp-Qwen3.8-Flash-Next-shared-Q4_K_M.gguf
echo "f521868a9e143718bef513772f6e04d9642551e362cf2439636d2abdbd149dfc  mtp-Qwen3.8-Flash-Next-shared-Q4_K_M.gguf" | sha256sum -c
```

Run every test as before (the 27B unloaded, the prompt cache cleared, the two prompts twice),
but start each test with a fresh container, so that its log holds that test alone:

```sh
docker compose up -d --force-recreate ares    # instead of docker restart ares
# ... the test ...
docker logs ares > ares-<test>-<round>.log 2>&1
curl -s http://localhost:<port>/metrics > metrics-<test>-<round>.txt
```

Keep the **whole** log (the lines `plan:`, `estimate`, `device N (...)`, `the ledger holds`,
`experts:` and `steps of up to` say how the model was placed) and `nvidia-smi` samples during
the decode **and during the prefill**, as before.

All tests change only `[qwen3.8-flash-next]` (the 27B stays unloaded):

| Test | Change against test 1 of the debrief | What it shows |
| --- | --- | --- |
| 1 | none (his settings, again on this build) | the baseline of this build |
| F | `ram = 52G` here and in `[*]`, nothing else changed (`kv = q5`, no drafters) | the RAM tier on his QLC drive: whether the experts that `ram = 30G` leaves on the drive cost the prompt (on a drive held to 420 MB/s here: 1.9 times the prompt) |
| B | `drafters = /models/Qwen3.8-Flash-Next-GGUF/MTP/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf` | the model's own MTP file, with his `kv = q5` |
| C | as B with `mtp-Qwen3.8-Flash-Next-shared-Q4_K_M.gguf` | the smaller block: 1.71 GiB of VRAM on GPU1 instead of 2.49 |
| D | as C, and `ram = 52G` here and in `[*]` | the block with the RAM tier that holds every expert |
| A | `kv = q8` | whether a long prompt read in one pass layer by layer loads on his split: here it did not (below); run it once, and send the log either way |
| E | Strata without drafts (no `--spec 4` and `--mtp`, or drafting off in its config) | Strata like for like with Ares without drafts: how much of Strata's 31.3 its drafts are |

Run the list **twice, in two rounds** (1, F, B, C, D, A, E, then again 1, F, B, C, D, E; A once)
and report both rounds' numbers of every run, not only the second decode: the essay is sampled
at temperature 1, so the drafts' acceptance and the speed vary from run to run, and one run is
a hint, not a measurement. If the harness can, add the essay once at `temperature = 0` per test.

For B to D the log should name the MTP file in `plan: K in q5, V in q5; the model's MTP block
(...) drafts` and print `draft acceptance = ...` for every request. Test A on the local cards
(two 12 GB cards split by layers, no peer access) did not load: the warm-up failed with "a step
stood still for 30s while the device before handed a pass's rows over". If it fails the same way
on his machine, send the log's last 40 lines; if it loads, send the `steps of up to` line and the
numbers. If B, C or D is refused at load, send the log's last 40 lines and run it again with
`context = 65536`.
Also send `sha256sum /opt/ai/models/Qwen3.8-Flash-Next-GGUF/UD-IQ3_XXS/*.gguf` (which revision
of Unsloth's repository the file is) and the Strata version.
