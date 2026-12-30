# Ares compared

The details behind the table in the [README](../../README.md#against-other-local-engines). Each
number links to where it was measured and names the build, machine, model and budget the source
gives; where the source gives none of them, the line says so. The machines (A to E) are described
in [results-2026-11.md](../dev/experiments/results-2026-11.md#the-machines). Where nothing was measured, this page says so.

The other engines' features come from their own docs at these versions:

- Strata 0.2.33 (checkout 4f07a6b18, 2026-12-16), [github.com/Niko1221/Strata](https://github.com/Niko1221/Strata).
- Basalt 0.8.0 (checkout 159f7a5c0, 2026-12-17, `v0.8.0-246-g159f7a5c0`),
  [github.com/jesdga95/basalt](https://github.com/jesdga95/basalt). The measurement against
  Basalt below ran on v0.7.1.
- llama.cpp: the server's README on `master`
  ([tools/server/README.md](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md)),
  read on 2026-12-21.

Strata and Basalt change fast. Measurements against older builds say which build they were taken on.

## Speed for one request: where Ares is behind

Where the experts mostly fit in VRAM and RAM, and against Basalt, Ares is not the fastest engine for
one request at a time. Ares has no kernels made for the RTX 50 yet. In the runs of 0.1.0 it was
ahead of Strata where a part of the experts lies on the SSD. On the 27B over two cards it decoded
faster than llama.cpp and read prompts 8 % slower ([results.md](results.md#the-first-release)).

- **Strata 0.2.44 with all the RAM it wants**, on one RTX 5060 Ti 16 GB (2026-12-27, Ares e5c733a5 without `--ram`,
  prompts of 32K; [results.md](results.md#one-rtx-5060-ti-against-the-ram)): on Qwen4-35B-A3B Q8 Strata decodes at 75.7
  tok/s and Ares at 61.2, and Ares reads the prompt faster (1,696 against 1,233). On Flash-Next IQ2_XS Strata is ahead
  in both: 75.3 against 40.5 and 1,353 against 1,040. Strata held 44 and 42 GiB of RAM, Ares 28 and 32.
- **llama.cpp b13712 on the 27B IQ3_XXS**, the same card and day: llama.cpp reads prompts at 949 to 965 tok/s, Ares at 837.
  Ares decodes at 50.5 tok/s, llama.cpp at 41.0, both with DFlash2.

- **Basalt**, on the same RTX 5060 Ti 16 GB (machine E, 2026-12-07, Ares `main` f39331eb,
  Qwen4-35B-A3B UD-Q4_K_XL, `--ram 48G`, context 560,000, against Basalt v0.7.1 with its NVFP4
  pack and `--resident-budget-gib 48`, drafters off, the same prompts). The comment of
  2026-12-07 on [#10](https://github.com/prometheion/ares/issues/10) has the summary ratios; the
  per-prompt figures below, and the memory and next-turn figures further down, are from the
  run's report, which is not in the repository, so a reader cannot check them there. A Basalt pack download to the same drive
  ran during Ares's 1k, 32k and 128k requests. In this run Basalt held 69 % of its experts in
  VRAM and Ares 46 %:

  | Prompt | Prompt, Ares / Basalt (tok/s) | Decode, Ares / Basalt (tok/s) |
  | --- | ---: | ---: |
  | 1k | 466 / 1,392 | 51.6 / 99.4 |
  | 32k | 1,733 / 6,837 | 63.3 / 98.7 |
  | 128k | 1,492 / 7,877 | 44.9 / 93.0 |
  | 256k | 1,189 / 7,506 | 41.3 / 85.7 |
  | 512k | 592 / 6,358 | 37.2 / 69.6 |

  With drafters at 32k: Basalt's DFlash2 177-193 tok/s, Ares's MTP 89-91. The files differ:
  Basalt's own quality suite scores the UD-Q4_K_XL Ares ran at KLD 0.0675 and its NVFP4 pack at
  0.0721 ([basalt.md](../dev/studies/basalt.md#measured)).
- **Strata 0.2.31**, prompts on one RTX 4080 16 GB (`--vram 14.8G`), Qwen4-35B-A3B, empty cache
  ([#304](https://github.com/prometheion/ares/issues/304), comment "Prompt speed against Strata
  0.2.31"; the comment gives no Ares build, date or `--ram`). Strata reads prompts 1.5 to 2
  times as fast up to 124K, and 1.3 to 1.6 times at 384K:

  | Prompt | IQ3_XXS, Ares / Strata | Q4_K_XL, Ares / Strata | Q6_K_XL, Ares / Strata |
  | --- | ---: | ---: | ---: |
  | 16K | 3,319 / 6,714 | 3,203 / 5,381 | 2,929 / 4,587 |
  | 124K | 3,311 / 6,250 | 3,293 / 5,024 | 2,967 / 4,458 |
  | 384K | 2,782 / 4,529 | 2,768 / 3,951 | 2,681 / 3,566 |

- **Strata on two RTX 3060** (machine B, 2026-11-30, Ares ae4c72b7, Flash-Next IQ3_XXS split by
  layers; the Strata version is not recorded): Strata decodes 31.3 tok/s and reads a 13.5k prompt
  at 622; Ares 20.5 and 405. The two did not have equal settings: Ares ran with `ram = 30G` and
  no drafter (it could not draft with that file then), Strata with MTP drafts and no RAM limit.
  With Strata's own pack and MTP block (Ares `ram 62G`): Strata 37 and 622, Ares 32.7 and 433
  (1.5 times the decode and the prompts on the first file, 1.1 and 1.4 on the second; the model
  fits neither the cards nor the 62 GiB of RAM) ([results-2026-11.md](../dev/experiments/results-2026-11.md#flash-next-qwen38-flash-next-mixture-of-experts),
  [two-small-cards.md](../dev/experiments/two-small-cards.md)).
- **llama.cpp on the dense 27B** that fits the card (machine A, RTX 4080, 2026-11-30, Ares
  0a8ffef5, IQ3_XXS; the llama.cpp build is not recorded): without a drafter llama.cpp decodes 47.1 tok/s against Ares's 44.7, and
  reads a 16k prompt at 1,889 against 1,650 (1,829 with a micro-batch of 2,048)
  ([results-2026-11.md](../dev/experiments/results-2026-11.md#the-27b-qwen38-27b)).

- **Strata v0.2.42 on Muse Glimmer** (UD-IQ2_XXS, the RTX 4070 alone, 2026-12-25, Ares bb8cb149): the two
  read an 8K prompt level, Ares at 1,162-1,163 tok/s and Strata at 1,196. With steps of 2,048 rows
  (`--ubatch-size`) Strata reads it at 1,716 and Ares at 1,170
  ([muse-glimmer-strata.md](../dev/experiments/muse-glimmer-strata.md#reading)).

Work on Ares's prompt speed: after the first release, from a profile of the whole engine
([#451](https://github.com/prometheion/ares/issues/451)).

## A mixture larger than the VRAM, in little RAM

Ares keeps a mixture's experts in VRAM, RAM and on the SSD under one `--ram` limit
([how-it-works.md](how-it-works.md)).

**Ares alone, against the RAM it gets** (machine A, RTX 4080 at a 14.8 GB VRAM limit, 2026-11-30,
192928b8, Flash-Next UD-IQ4_XS of 87 GiB, a drive of 2.4 GB/s, the free RAM held down by a
program, median of 6 runs; [results-2026-11.md](../dev/experiments/results-2026-11.md#flash-next-against-the-ram-it-gets-machine-a-2026-11-30-192928b8)):

| Machine's RAM | `--ram` | Decode, MTP / none (tok/s) | Prompt, MTP / none (tok/s) | Next turn, MTP / none |
| --- | --- | ---: | ---: | ---: |
| 64 GB | 53G | 20.7 / 20.4 | 1,332 / 1,524 | 1.1 / 1.2 s |
| 32 GB | 23G | 14.2 / 13.7 | 1,198 / 1,316 | 2.2 / 1.8 s |
| 16 GB | 9G | 9.4 / 8.2 | 910 / 1,012 | 3.9 / 3.3 s |

Neither Strata nor Basalt was measured on this machine and file.

**Against Strata, four agents over the RAM** (machine E, one RTX 5060 Ti 16 GB, 2026-12-27, Ares e5c733a5, Strata 0.2.44,
512K of context; in the rows with a budget a program held the rest of the RAM: 24, 34 and 46 GiB were free. Turns a
minute and in brackets the GiB of RAM held;
[results.md](results.md#one-rtx-5060-ti-against-the-ram)):

| RAM budget | Qwen4-35B-A3B Q8, Ares / Strata | Flash-Next IQ2_XS, Ares / Strata |
| --- | ---: | ---: |
| 20 GiB | 12.5 (20) / 2.0 (22) | 8.8 (20) / 1.0 (20) |
| 28 GiB | 13.4 (28) / 8.9 (29) | 10.0 (28) / 4.2 (29) |
| 40 GiB | 13.4 (28) / 10.5 (33) | 9.2 (34) / 10.8 (36) |
| its own choice | 13.5 (28) / 11.3 (44) | 9.2 (32) / 11.8 (42) |

Strata is ahead on Flash-Next once it has RAM for every expert; on the 35B it is not at any budget. The same two
files with about 20 GiB on an RTX 4070 12 GB are in [results.md](results.md#the-first-release).

**Against Strata, the same file and the same budget** (machine D, RTX 4060 Ti 16 GB, 62 GiB,
2026-11-27, Ares `main` 83408e52 and 29c277e0 `--ram 40G` against Strata 0.2.22
`--resident-budget-gib 40`, Flash-Next UD-Q4_K_XL of 104 GiB, both with MTP drafts, the model's
pages dropped before each session;
[against-strata.md](../dev/experiments/against-strata.md#ud-q4_k_xl-and-ud-q5_k_xl-against-strata-0222-2026-11-27)):

- Decode, first and second ask: German 13.0-13.3 / 19.4-25.3 tok/s against 4.6-5.1 / 7.5-9.7;
  English 14.7-17.3 / 23.0-23.3 against 6.6-7.4 / 10.5-11.9; code 13.0-14.2 / 21.1-29.7 against
  6.8-8.5 / 10.9-13.3. On UD-Q5_K_XL (147 GiB) 7.9-15.2 against 1.9-2.7.
- Prompts of 2k / 8k / 32k: 175-182 / 486-490 / 836-837 tok/s against 86-87 / 255-265 / 516-527.
- RAM available while loaded: 20.1 GiB against 12.0-12.4 GiB. At the end of the sessions Strata
  had 10.8-13.1 GiB of the model's pages in the page cache beyond its budget, Ares 5.2-5.7 GiB
  (the source gives the page cache only at the end, not while loaded).
- Ready after 51-53 s against 102-107 s.

This was one machine, and Strata's builds were old: 0.2.33 exists, and Strata decoded the same
file faster on an earlier version (0.2.15, engine 0.1.60) than on the one measured (0.2.22,
engine 0.1.69). Strata's own docs say how
much RAM it wants: by default the model "fits when RAM is at least the experts plus about 10 GB",
and its low-RAM mode, which maps the experts from the files, is "much slower" with a small card
([Strata's model guide](https://github.com/Niko1221/Strata/blob/4f07a6b18/docs/MODELS.md), the part on Unsloth's files).

**Against Basalt, host memory** (the same run as the speed table above, the RSS of the process
tree, in GiB; the figures are from the run's report, not in the repository): Ares 13.6 at a 1k
prompt, 16.0 at 32k, 23.2 at 256k and 34.7 at 512k; Basalt 25.2 at load, 25.9 at 128k and 30.3
at 512k (it reached 36.1 on the 1k and 32k requests that followed the 512k one), with
`--resident-budget-gib` 24 or 48 alike. VRAM 14.1 against 14.7-14.9 GiB. So Ares's process took
about 12 GiB less at short prompts, 4 GiB less at 256k and 4 GiB more at 512k (34.7 against
30.3), while Basalt was faster. This is
process RSS on different files, not memory for the same work: Basalt's RAM held 5.7 GiB of
NVFP4 experts against Ares's 11.7 GiB tier, and its RSS includes a 4 GiB page-locked
checkpoint pool and 64 slots made at start.

**Against llama.cpp, the same memory on a 12 GB card** (RTX 4070 alone, 2026-12-06, Qwen4-35B-A3B
UD-Q4_K_XL, llama.cpp: the CUDA build of ggml-org/llama.cpp#33626, a pull request and not a
release, `llama-server -ngl 99 --n-cpu-moe N -c 32768` inside an 11 GiB cgroup; Ares: branch
`model/qwen4-35b-speed`, `--ram 8G`, a process of 9.6 GiB; the source names no machine letter;
[qwen4-35b.md](../dev/experiments/qwen4-35b.md#the-mixture-pipeline-on-one-card-2026-12-06-branch-modelqwen4-35b-speed)):

| Engine | Prompt tok/s | Decode tok/s, English / German | VRAM |
| --- | ---: | ---: | ---: |
| llama.cpp, `--n-cpu-moe 40` | 27.9 | 2.5 / 7.5 | 4,127 MiB |
| llama.cpp, `--n-cpu-moe 30` | 108.7 | 8.9 / 22.8 | 9,749 MiB |
| Ares, `--ram 8G` | 1,364 | 32.3-39.3 / 41.7-46.8 | 11,719 MiB |

`--n-cpu-moe 22` and `26` ran out of VRAM. llama.cpp mapped its experts from the file, and the
cgroup limited the page cache too, so with the default batch of 512 rows it read every expert
from the drive again for each batch (353 GiB for a 9,653-token prompt); the run did not try
other `-b` or `-ub` values. Ares used more VRAM (11.7 against 9.7 GiB). This is one machine and
two settings of llama.cpp; with RAM for all experts in the page cache llama.cpp would be much
closer.

## The prompt cache on the SSD

An SSD costs a fraction of RAM or VRAM per gigabyte, and a conversation's computed state is worth keeping: reading a long prompt again costs seconds to minutes.

- **Ares:** `--cache <DIR>` keeps K and V and the checkpoints of each turn on the SSD. Texts of 2048 tokens and more are written when they leave RAM, and what RAM and the devices hold is written at an unload or a stop. A conversation then resumes after an unload and after a restart, an earlier turn from its own checkpoint. One directory serves all models. `--cache-write-budget` caps what all models write in any 24 hours; once it is spent, the cache keeps only what RAM holds and still reads what the drive has. `/metrics` reports the day's writes, and `ares --self-check` reads an NVMe drive's wear ([options.md](options.md), [self-check.md](self-check.md)). Running conversations are not moved to the SSD: their K and V must fit in VRAM and `--ram`.
- **What the limit means for the drive:** a drive's rating in terabytes written divided by the daily limit is its life from the cache alone. A 1 TB drive rated for 600 TB written lasts 16 years at 100 GB a day and 8 years at 200 GB. A QLC drive rated for 220 TB written lasts 6 years at 100 GB a day.
- **Strata:** an SSD tier of its conversation cache for parked conversations, kept over restarts only with `--conversation-spill-persist` (opt-in; [its DETAILS.md](https://github.com/Niko1221/Strata/blob/4f07a6b18/docs/DETAILS.md) at 4f07a6b1). No daily write limit is described.
- **Basalt:** with `--conversation-cache-disk-mib` (off by default), conversations of 8,192 tokens and more are written to disk when they leave RAM or at exit and read back after a restart; the folder has a size cap and a write leaves 4 GiB of the volume free. No daily write limit is described ([its running.md](https://github.com/jesdga95/basalt/blob/36a6c34/docs/running.md#conversations-on-disk---conversation-cache-disk-mib) at 36a6c34).
- **llama.cpp:** `--slot-save-path` saves and restores a slot's K and V through the server's `/slots` API, by hand.
- **vLLM and SGLang:** a disk tier through LMCache (vLLM) and SGLang's hierarchical cache, built for servers.

## Decisions (Jev mode)

Jev mode needs no decision model of its own: the chat model that is loaded answers the decisions, and chat requests and decisions run at once on the same model, sharing its steps and its prompt cache. `POST /v1/systemone` answers typed questions about a state (an email, a ticket, a page) by choosing among fixed options: the answer is the softmax of the option labels' logits at the reply's first token, so nothing is generated. The questions of a request share the state as the start of their prompts: it is read once and forked into each question, its recurrent state copied exactly ([api.md](api.md#decisions)). On the 27B with two slots a decision answers 1.5 to 1.9 times the questions a second of a one-token chat completion per question (2026-11-26).

- **Strata, Basalt, llama.cpp:** no such route. A client can ask a one-token completion per question, which reads the state again for each.
- **Flide** (OmniJev, the API's reference server, Python and Triton): a server for the decisions API, with the OneJev decision models and some chat models, built for datacenter GPUs (its numbers are on one H200).

## Several users at once

Ares serves `--parallel` sequences at once (4 by default), each with its own context; prompts are
read in pieces between rounds, `--generation-floor` (15 tok/s by default) reserves the
generating requests a share of the devices' time (the prompt gets the rest, and at least half;
it is not a guarantee of 15 tok/s, which a model that decodes slower alone cannot reach: the
Flash-Next from the SSD below decodes 8 to 9), and `priority` lets short requests go first
([features.md](features.md#speed), [options.md](options.md#the-line-of-requests)).

The other engines serve several requests too:

- **Strata**: opt-in. "By default Strata serves one request at a time"; with `"parallel": N`
  (`--batch N`) it decodes up to N conversations together, 2 to 8 normally
  ([Strata's batching guide](https://github.com/Niko1221/Strata/blob/4f07a6b18/docs/BATCHING.md),
  first section). On a layer split it runs up to 8 slots per group (16 in a
  HIP build), setup may write `"parallel": 2` itself, and an option, `STRATA_ADMIT_SHORT_FIRST`,
  lets a short new prompt go before longer ones, which is close to Ares's priorities (same
  guide). Its own numbers: 4 chats at 239 tok/s together on an RTX 4090 at 1K
  prompts, Qwen4-35B, 2026-12-14 (Strata `docs/QWEN4_35B.md`).
- **Basalt**: opt-in. `--max-running N` up to the model's 64 slots, one request at a time by
  default, prompts read beside running windows (Basalt `docs/running.md`,
  `docs/architecture/continuous.md`).
- **llama.cpp**: on by default. `--parallel` is `-1` (auto slots), continuous batching is
  enabled, and with auto slots one KV buffer is shared by all sequences
  ([server README](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md)).

**Four agents against Strata** (Qwen4-35B IQ3_XXS, the RTX 4070 alone, a budget of 12 GiB for both,
2026-12-24/25, Strata 0.2.38 in its default mode, which does not draft for several requests at once): Ares
finishes 32.4 turns a minute and Strata 34.5, medians of runs that did not all alternate. The
server's RAM peaks at 12.2 GiB on Ares and 16.2 GiB on Strata. With one agent it is 19.1 against 22.7
([qwen4-35b.md](../dev/experiments/qwen4-35b.md#what-changed-and-what-it-gave)). Four
agents against Strata where a part of the experts lies on the SSD, and against llama.cpp, are in
[results.md](results.md#the-first-release); four agents over the RAM, and two and eight on the 35B, are
[there too](results.md#one-rtx-5060-ti-against-the-ram). Basalt was not measured with several requests at once.

**Ares alone, a mixture on two cards** (RTX 4070 + RTX 3060, `--devices 0,1 --parallel 4 --ram 8G
--context 32768`, 2026-12-16, the source gives no Ares build, tokens per second over all requests, mean of four runs, no drafts;
[speculation.md](../dev/experiments/speculation.md#dflash-for-several-sequences-at-once-measured-2026-12-16)):

| Requests at once | Qwen4-35B UD-Q4_K_XL, total (per request) | Flash-Next IQ2_XS, total (per request) |
| --- | ---: | ---: |
| 1 | 88.2 (88) | 48.1 (48) |
| 2 | 135.6 (68) | 59.8 (30) |
| 4 | 186.8 (47) | 46.4 (12) |

The 35B serves more users on the same machine. Flash-Next does not: the cards hold a fifth of its
experts, each step with more requests reads more distinct experts, and the total stays flat. On a
mixture mostly in RAM and on the SSD, parallel requests buy shorter waits, not more tokens.

**Against a patched fork of llama.cpp, the dense 27B** (machine C, RTX 4070 + RTX 3060,
UD-Q4_K_S, 2026-11-23; [against-the-fork.md](../dev/experiments/against-the-fork.md#parallel-requests-against-the-owners-production-2026-11-23-benchparallel)):

- 8 requests at once, total: the fork 95-97 tok/s with its production preset of 2 slots; Ares
  110 at `--parallel 2` (the equal setting, 1.15 times), 143-150 at 4, 204-206 at 8 (2 times, with
  four times the slots). The slowest first token: 19.3 s on the fork against 17.6 s at
  `--parallel 2` and 0.51 s at `--parallel 8`. The fork's slot count is the setting that
  limits its total; it was not run with more slots.
- A short request beside two generations: 24.5-25.8 s on the fork, 0.15-0.22 s on Ares with
  `priority 0` (18-21 s at equal priority).
- **Ares behind:** a long prompt beside a generating request, 1.3 to 3.6 times as long. First
  token of an 8k prompt 15.2-15.5 s on the fork against 20.4 s; 32k 59.8 against 124 s; 98k
  209-219 against 754-763 s. The
  generating request kept 34-35 tok/s on Ares against 21-23 on the fork. These runs are old and
  against a fork, not upstream.

**A long prompt beside running answers, partly.** Generating requests keep a floor and short ones
can go first, but the long prompt itself waits. On the 27B (RTX 4070 alone, `--parallel 2`,
2026-12-07): a request generating at a better priority beside an 8.8k-token prompt keeps 0.62-0.65
of its pace, and the prompt takes 22.0-22.1 s (12.05 s at equal priority with a floor of 20 tok/s)
([server.md](../dev/experiments/server.md#a-prompt-of-a-worse-priority-beside-generation-of-a-better-one-measured-2026-12-07)).
A long prompt lets later ones go ahead of it for at most about its own length, then it is read beside
them in half of each step. On a mixture, waiting long prompts are read one after the other: a longer
one waits for the wide step of the other that runs
([features.md](features.md#speed), "Long prompts on a mixture").

**The next turn from the prompt cache.** The 27B: 0.17 s against llama.cpp's 0.30 s (machine A,
0a8ffef5). The 35B on the RTX 5060 Ti (the Basalt run above): 0.14 s at 1k, 0.15 at 32k, 0.43 at
128k, 0.85 at 256k, 1.14 at 512k, against Basalt's 0.29, 0.29, 0.31, 0.34 and 0.46 s: Ares is
faster at short contexts and slower from 128k on. Flash-Next from the SSD, agent turns asked again
(machine D, `--ram 40G --cache`, b9005ed9): 1.5-5.6 s against Strata 0.2.22's 0.35-5.0 s
([results-2026-11.md](../dev/experiments/results-2026-11.md#flash-next-qwen38-flash-next-mixture-of-experts)). Strata resumes a few
tokens before the end of the prompt, Ares at the last page boundary and recomputes the rest; the
fix is [#161](https://github.com/prometheion/ares/issues/161) (open).

## Several models at once

**Ares.** Two mixtures of experts (Flash-Next, Qwen4-35B-A3B) load side by side on the same
devices and answer in turn, with no load between their requests. Requests for both
run at the same time too: Qwen4-35B-A3B Q8 and Flash-Next IQ2_XS served two agents each on one
RTX 4070 under one `--ram 20G` ([results.md](results.md#the-first-release)). Their tiers of experts are one
pool: each keeps its hot set (the fewest experts per layer that take half the layer's use), the
rest goes by how many steps each has run lately, so the model in use takes what the idle one does
not use and gives it back when the other is asked again. A new load is planned against what the
loaded ones hold, and all stay under one `--ram`
([options.md](options.md#several-models-at-once),
[experts.md](../dev/architecture/experts.md)).

What is tested and what is not:

- The test `crates/server/tests/gpu/real_two_mixtures.rs` loads two mixtures in one process, checks
  that the second joins the pool, that the first's tiers gave room, that both answer in turn
  with no load between, and that the process stays under the RAM limit plus 3 GiB. By default both
  models are made up; with `ARES_TEST_QWEN4_35B` the first is a real Qwen4-35B-A3B beside a
  made-up second.
- The automatic test asks the two one after the other; both at the same time was a measured run.
- Each model's decode for one request, with the other loaded but idle, is in results.md: 39.0 tok/s on the
  35B (40.1 without the other) and 31.4 on Flash-Next (28.7), with 256K of context and two slots a model
  instead of 512K and four. Not measured: one request's decode while the other model answers.
- K and V are not part of the pool and not shared between models
  ([#328](https://github.com/prometheion/ares/issues/328),
  [#210](https://github.com/prometheion/ares/issues/210)). A dense model beside a mixture keeps
  what it took at its load ([#360](https://github.com/prometheion/ares/issues/360)).
- Two models that cannot be loaded together alternate at the pace of their loads; there is no
  parking in RAM.

**The other engines:**

- **Strata**: "one server serves one model" ([Strata's details](https://github.com/Niko1221/Strata/blob/4f07a6b18/docs/DETAILS.md)). Several models only behind
  llama-swap, which "stops the others to free the GPU" (Strata `docs/LLAMA_SWAP.md`).
- **Basalt**: `max-loaded-models` (default 1) keeps several loaded, but "two loaded models never
  share a card", so each needs its own GPU; a model can be parked in RAM with `model-cache-mib`
  (off by default) (Basalt `docs/configuration/models.md`).
- **llama.cpp**: router mode keeps up to `--models-max` models loaded (default 4), each as its own
  `llama-server` instance, unloaded least recently used first; `--models-memory-margin` unloads
  models until a new one fits. Its docs describe no sharing of memory or experts between them
  ([server README](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md), router
  mode).

No engine's docs, at the versions above, describe one expert cache shared by several models on
the same card. No measured run of several models against another engine exists.

## Hardware and systems

- **Ares**: Linux only. CUDA 13 for NVIDIA RTX 30, 40 and 50, tested on an RTX 4070, 3060, 4060
  Ti, 5060 Ti and 4080 ([features.md](features.md), [results-2026-11.md](../dev/experiments/results-2026-11.md#the-machines)). RTX
  20 (Turing) is built in but not checked against the reference on such a card. A tester's RTX 2080 Ti
  served Flash-Next at about 25 tokens a second; the report does not say through which backend
  ([#26](https://github.com/prometheion/ares/issues/26)).
  AMD through Vulkan for the 27B, Muse Glimmer, Flash-Next and Qwen4-35B, with experts in VRAM, RAM
  and on the SSD and DFlash2. A dense model runs on one card or split by layers over several; a
  mixture runs on one AMD card ([hardware.md](hardware.md#vulkan)). This
  path is partly proven: a tester's RX 9070 XT decodes Qwen4-35B at 47 to 74 tokens a second, and
  reads prompts of 26 100 tokens at 1760 to 1845
  ([#486](https://github.com/prometheion/ares/issues/486)), where it read them at 97 before a mixture's
  prompts ran in wide steps ([#513](https://github.com/prometheion/ares/pull/513)). Several AMD
  cards, and an AMD card beside another, have not run. Of Intel and integrated GPUs one has run
  the models, an Arrow Lake processor's ([hardware.md](hardware.md#vulkan)).
- **Strata**: Windows, Linux and Mac; NVIDIA RTX 20 to 50, AMD RX 7700 to 7900, RX 9060 and 9070,
  AI PRO R9700 (RX 6800 and 6900 experimental), Intel Arc on Linux, Apple Silicon, Strix Halo, DGX
  Spark ([Strata's README](https://github.com/Niko1221/Strata/blob/4f07a6b18/README.md#supported-hardware), its supported hardware).
- **Basalt**: the main card must be NVIDIA Blackwell: sm_120 (RTX 50, RTX PRO Blackwell) on Linux
  and Windows x64, sm_121 (GB10, DGX Spark, RTX Spark laptops) on Linux and Windows Arm64; an
  Ada or Ampere card can be a peer that holds and computes experts, for some models (Basalt
  `docs/platforms.md`).
- **llama.cpp**: CPU, CUDA, HIP, SYCL, Vulkan, Metal and more
  ([docs/build.md](https://github.com/ggml-org/llama.cpp/blob/master/docs/build.md)).

On AMD today, llama.cpp and Strata are better proven than Ares, and on Intel only they are an option.

Ares supports only the newest model families and refuses older ones
([how-it-works.md](how-it-works.md)); llama.cpp runs far more models.

## The API

All four speak the OpenAI and the Anthropic APIs: Ares ([api.md](api.md)), Strata (`docs/AI_REFERENCE.md`:
`/v1/chat/completions`, `/v1/responses`, `/v1/messages`), Basalt (`docs/api.md`), llama.cpp (the server
README, `/v1/messages`). Strata and Basalt name Claude Code as working with it; the llama.cpp
server README names no client and says only that "while no strong claims of compatibility with
the Anthropic API spec are made, in our experience it suffices to support many apps".

## vLLM and SGLang

They are a different kind of engine, built for GPU servers.

- **vLLM** holds the whole model in VRAM by default and preallocates a share of the card
  (`--gpu-memory-utilization`). Its default offload, `--cpu-offload-gb`, puts weights in RAM but loads them on the fly
  in each forward pass and "requires fast CPU-GPU interconnect"; `--offload-backend prefetch`
  hides that transfer by prefetching layers ahead, and `--cpu-offload-params` and
  `--offload-params` choose which parameters are offloaded, so a user can aim them at expert
  weights; `--kv-offloading-size` puts K and V in RAM. No SSD tier and no expert cache by use is
  named in its engine arguments
  ([engine args](https://docs.vllm.ai/en/latest/configuration/engine_args.html)). Its GGUF support
  is "highly experimental and under-optimized"
  ([GGUF](https://docs.vllm.ai/en/latest/features/quantization/gguf.html)).
- **SGLang** is VRAM-first too, but with KTransformers it can keep experts on the CPU
  (`--kt-num-gpu-experts`), with kernels that are fastest on server CPUs with AMX; the blog also ran an RTX 4080 16 GB and
  says it can use consumer GPUs
  ([LMSYS blog, 2025-10-22](https://lmsys.org/blog/2025-10-22-KTransformers)).

Both run on consumer NVIDIA cards, and both are the reference for continuous batching and prefix
caching ([serving-engines-code-survey.md](../dev/studies/serving-engines-code-survey.md)). Ares
has not measured either, so this page makes no claim about their speed or overhead.

## Not measured yet

- Ares against Basalt with several requests at once.
- Basalt at 16 to 48 GB of RAM, and Strata at 16 GB.
- Ares on AMD against another engine on the same card.
- vLLM and SGLang on any of the machines.
