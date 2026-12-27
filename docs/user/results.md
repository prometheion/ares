# Results

Ares beside the other engines on the same machine, with the same model and context, and for the
mixtures about the same RAM. The tables are filled for the first release: two cards of 12 GB in a PC
with 32 GB, then [one card of 16 GB with little RAM and with much](#one-rtx-5060-ti-against-the-ram). Older measurements, of
builds since changed, are in [results-2026-11.md](../dev/experiments/results-2026-11.md) and the
other files of [`../dev/experiments/`](../dev/experiments/).

| Column | Meaning |
| --- | --- |
| Prompt | tokens a second reading a prompt of 32K that is not cached |
| Decode | tokens a second after the prompt, with the drafter named under "Settings" |
| 1 | one request alone |
| 4 agents | the turns four coding agents finish in a minute, all together, and the tokens a second they write. They start one after another and work at the same time: each reads a tool's output of about 2K tokens, writes a short answer, waits for its next tool and asks again, so prompts are read while other replies are written |
| VRAM, RAM | what the engine holds at most while the four agents run |
| – | not measured, or the engine does not run the setup |

## The machines

| Id | GPUs | RAM |
| --- | --- | --- |
| A | RTX 4080 16 GB (PCIe 4.0 x16) | 64 GB, about 40 GB for the engine |
| C | RTX 4070 12 GB + RTX 3060 12 GB (the 3060 on PCIe 3.0 x4) | 32 GB, about 22 GB for the engine |
| E | RTX 5060 Ti 16 GB (PCIe 4.0 x4) | 64 GB, of which each row says how much the engine may use |

## The first release

Measured on 26 December 2026, with no builds and no other GPU work beside the runs. Ares is the commit 219689f7;
after it only small fixes and documents came into 0.1.0. Strata is 0.2.44 and llama.cpp b13712.

Every number is the mean of two runs, in servers started afresh. The higher run is up to 6 % above the lower one
for Ares and llama.cpp in this table, and up to 35 % for Strata. Only the two engines on Flash-Next were measured
in one series. On the 35B Ares ran from 04:31 to 05:25 and Strata from 08:03 to 10:25; on the 27B llama.cpp ran
from 03:39 to 04:16 and Ares from 08:24 to 09:24. So these two comparisons are not alternating runs. In the first
series, where the engines did take turns, the picture was the same: Strata with its default setting 419, 5.6 and
1.06 on the 35B, Ares with direct copies between the cards 1020, 62.2 and 18.90 on the 27B.

| Machine | Setup | Engine | Prompt, 1 | Decode, 1 | 4 agents, turns a minute | 4 agents, tokens a second | VRAM, GiB | RAM, GiB |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| C | Qwen4-35B-A3B Q8, the RTX 4070 alone, 512K context | Ares | 1571 | 40.1 | 7.24 | 15.1 | 11.4 | 20.3 |
| | | Strata | 501 | 6.7 | 1.29 | 2.7 | 11.2 | 21.3 |
| C | Qwen3.8-Flash-Next IQ2_XS, the RTX 4070 alone, 512K context | Ares | 895 | 28.7 | 5.21 | 11.1 | 11.4 | 20.3 |
| | | Strata | 216 | 17.2 | 1.06 | 2.3 | 11.1 | 19.7 |
| C | Qwen3.8-27B Q4_K_S, both cards, 128K context | Ares | 1073 | 57.3 | 18.99 | 40.5 | 20.1 | 8.6 |
| | | llama.cpp | 1166 | 38.4 | 14.37 | 30.7 | 21.9 | 15.1 |

Machine A has not been measured yet. Each run by itself is in
[release-0-1-0.md](../dev/experiments/release-0-1-0.md).

**Ares alone**, on the RTX 4070 of machine C:

| Setup | Prompt, 1 | Decode, 1 | Turns a minute | Tokens a second | RAM, GiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen4-35B-A3B Q8, eight agents on four slots | – | – | 7.07 | 15.1 | 20.1 |
| Qwen4-35B-A3B Q8 beside Flash-Next in one server | 595 | 39.0 | 1.39 | 2.6 | 20.4 for both |
| Flash-Next IQ2_XS beside Qwen4-35B-A3B in one server | 426 | 31.4 | 1.35 | 2.5 | |

In the last two rows each model was asked alone for prompt and decode. For the turns both had two agents at the
same time: they share the RAM and the drive then, and each run differs from the mean by about a quarter. The two
models in one server had 256K of context and two slots each, the eight agents 512K.

### What the numbers rest on

- **The files.** The 35B and Flash-Next are ukisai's Swift files (Q8_0 and GSQ-RCO IQ2_XS), the 27B is Unsloth's
  UD-Q4_K_S.
- **The drive.** Both engines held about 20 GiB of RAM for the mixtures. Ares had about 19 GiB of it for experts,
  Strata 14 GiB, beside what it needs itself. At the start about 21 % of the 35B's experts and 27 % of Flash-Next's
  were on the SSD only with Ares, 39 % and 43 % with Strata. The models lie on two drives, which read 0.9 to
  1.1 GB/s (the 35B) and 1.4 to 1.5 GB/s (Flash-Next). A faster drive or more RAM changes these rows for both
  engines.
- **Where nearly everything fits** in VRAM and RAM, Strata is ahead: on the 35B at IQ3_XXS with 12 GiB of RAM, four
  agents finished 34.5 turns a minute on Strata 0.2.38 and 32.4 on Ares, with one agent 22.7 and 19.1
  ([the runs](../dev/experiments/qwen4-35b.md), "Four agents against Strata", 24 and 25 December 2026).
- **Settings.** Every engine had settings chosen from its documents, its log and our trials, and its best drafter
  here: Ares its own choice (DFlash2 for the 27B, none for the mixtures), Strata its MTP block, llama.cpp
  DFlash2. No run used Ares's `--cache`. Ares's first load of each model, which measures its drafters, was done
  before and is not counted.
- **Strata's settings.** On the 35B it ran with `--prefill auto`, which its log advises in this little RAM; in the
  first series, with its default, prompts and decode were 16 % and agents 18 % slower, which is within the
  spread of its runs. It ran with one slot, so its agents wait in line: its documents recommend that for a card of
  12 GB, and in one trial each, four slots were slower on the 35B (stopped after 4 of 20 turns) and level on
  Flash-Next. Its agents had a logit bias against the end tokens, so that their replies are as long; one trial
  without it on the 35B gave 1.20 turns a minute against 1.17. On Flash-Next its log advises YaRN for a context
  above 256K; it was not set, and no prompt came near that length.
- **Two cards.** On the 27B Ares split every layer over both cards, with NVIDIA's own driver, so what the cards
  exchange goes through RAM. With direct copies between the cards, which consumer cards allow only with a patched
  driver ([hardware.md](hardware.md#peer-access-between-cards)), it was level: 1020, 62.2 and 18.90. llama.cpp split
  by layers, in our trials the faster split for four requests (81 against 66 tok/s) and level for one (40.0
  against 41.3).
- **RAM** is the peak of the engine's own memory, with what was swapped out and without the pages of mapped files.
  With those pages Strata reached 24.5 GiB on the 35B and 25.8 on Flash-Next, Ares 20.6 and 21.2. On the 27B the
  weights are in VRAM and the RAM is mostly prompt cache: `--ram 8G` limits all of Ares's, `--cache-ram` of 8 GiB
  only a part of llama.cpp's. That row does not say what the model needs.
- **The work.** One request: prompts of 31K to 32K tokens with 256 tokens written after each; English, code and tool
  output on the 27B, English and code on the 35B, code alone on Flash-Next and for the two models in one server.
  Agents: replies of about 128 tokens; ten turns an agent on the 27B, three on the 35B (also with eight agents), two
  on Flash-Next and for the two models in one server. Both engines of a setup had the same turns. The longest
  agent prompt was 29K tokens on the 27B, 13K on the 35B (14K with eight agents) and 10K on Flash-Next: the context
  was set to 512K, but not filled.

## One RTX 5060 Ti against the RAM

Four agents on one card of 16 GB (machine E), and how much RAM each engine needs for them. Measured on 27 December
2026 between 15:01 and 18:29, the 35B at 28 GiB between 18:47 and 19:22, with no builds and no other GPU work beside
the runs. Ares is the commit e5c733a5, Strata 0.2.44 and llama.cpp b13712. **Ares has no kernels made for the RTX 50
yet**: it runs the same ones as on older cards.

Every number is the mean of two runs in servers started afresh, in the order Ares, Strata, and later Strata, Ares. The
higher run of turns a minute is up to 6 % above the lower one for both; for prompt and decode of one request it is up
to 22 % for Ares and up to 36 % for Strata. For llama.cpp it is at most 1 % in turns and 2 % in decode; the order on
the 27B was Ares, DFlash2, no drafter, no drafter, DFlash2, Ares.

| Model, 512K context | RAM budget | Engine | 4 agents, turns a minute | RAM held, GiB | 4 agents, tokens a second | Prompt, 1 | Decode, 1 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Qwen4-35B-A3B Q8 | 20 GiB | Ares | **12.46** | 20.4 | 26.0 | 1619 | 47.2 |
| | | Strata | 2.03 | 21.8 | 4.2 | 484 | 10.9 |
| | 28 GiB | Ares | **13.38** | 28.1 | 27.9 | 1680 | 61.1 |
| | | Strata | 8.95 | 29.3 | 18.7 | 1472 | 47.2 |
| | 40 GiB | Ares | **13.41** | 28.2 | 28.0 | 1681 | 59.7 |
| | | Strata | 10.51 | 33.2 | 22.0 | 1257 | 55.6 |
| | its own choice | Ares | **13.51** | 28.1 | 28.2 | 1696 | 61.2 |
| | | Strata | 11.25 | 43.9 | 23.5 | 1233 | 75.7 |
| Qwen3.8-Flash-Next IQ2_XS | 20 GiB | Ares | **8.81** | 20.3 | 18.8 | 1043 | 37.8 |
| | | Strata | 0.99 | 20.3 | 2.1 | 179 | 22.2 |
| | 28 GiB | Ares | **10.04** | 28.3 | 21.4 | 1014 | 46.6 |
| | | Strata | 4.16 | 28.5 | 8.9 | 577 | 34.6 |
| | 40 GiB | Ares | 9.21 | 34.3 | 19.7 | 1029 | 47.9 |
| | | Strata | **10.82** | 36.3 | 23.1 | 1379 | 60.5 |
| | its own choice | Ares | 9.15 | 32.0 | 19.5 | 1040 | 40.5 |
| | | Strata | **11.79** | 41.5 | 25.2 | 1353 | 75.3 |

- **On the 35B** Ares finishes more turns with 20 GiB of RAM than Strata with the 44 GiB it takes by its own rule.
  At 20 GiB for both it is six times as many.
- **On Flash-Next** Ares finishes nine times as many turns at 20 GiB and 2.4 times as many at 28 GiB. With
  36 GiB and more Strata is ahead: by 17 % at 40 GiB and by 29 % where each takes what it wants.
- **One request alone** decodes faster on Strata where each takes what it wants: by 24 % on the 35B and by 86 % on
  Flash-Next, whose prompt Strata also reads 30 % faster. At 40 GiB Strata is ahead there too, by 26 % in decode and
  34 % in the prompt. On the 35B Ares reads the prompt faster at every budget.
- **More RAM than 28 GiB** gives Ares next to nothing on the 35B, whose experts all have a place by then, and costs
  it 8 to 9 % of the turns on Flash-Next. It then gives more of the VRAM to K and V and less to the experts, which
  is the likely reason; we have not tested it.

**Two and eight agents** on the 35B with 28 GiB:

| Agents | Ares, turns a minute | Strata, turns a minute | Ares, RAM held, GiB | Strata, RAM held, GiB |
| ---: | ---: | ---: | ---: | ---: |
| 2 | **10.84** | 8.44 | 26.2 | 28.5 |
| 4 | **13.38** | 8.95 | 28.1 | 29.3 |
| 8 | **11.72** | 8.02 | 28.2 | 29.3 |

**A dense model that fits the card**, the Qwen3.8-27B IQ3_XXS with 72K of context against llama.cpp:

| Engine | 4 agents, turns a minute | RAM held, GiB | 4 agents, tokens a second | Prompt, 1 | Decode, 1 | VRAM, GiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ares, DFlash2 | **14.18** | 8.4 | 30.3 | 837 | **50.5** | 14.5 |
| llama.cpp, DFlash2 | 12.22 | 13.6 | 26.1 | 949 | 41.0 | 15.0 |
| llama.cpp, no drafter | 13.30 | 13.1 | 28.4 | **965** | 27.1 | 13.3 |

llama.cpp is faster with four agents without a drafter and with one request with it, so both are here. It reads
prompts 13 to 15 % faster than Ares, and without a drafter its agents wait 3.7 s for a first token (the median)
against 6.0 s on Ares.

### What these numbers rest on

The files, the work and the way the RAM is counted are those of
[the first tables](#what-the-numbers-rest-on). The 27B is Unsloth's UD-IQ3_XXS, because UD-Q4_K_S does not fit this card
with four agents. What else differs:

- **The RAM budget.** Ares had it as `--ram`. Strata had 14, 21 and 33 GiB of it for experts
  (`--resident-budget-gib`), which leaves room for what else it holds. "Its own choice" is Ares without `--ram`,
  and Strata as its setup configures it for this machine: every expert in RAM. On the 35B it pins the K and V of the
  whole context at the start (5.2 GiB), so with a shorter context it would hold less. On Flash-Next, in every row, we
  set its option `STRATA_KV_HOST_LAZY`, which pins them only as conversations grow. Its setup does not set it, and
  without it Strata would reserve up to 6.2 GiB.
- **A machine with less RAM.** In the rows with a budget a small program had locked 35, 26 or 14 GiB of the RAM, so that
  24, 34 or 46 GiB were available, as on a smaller PC. Strata reads the experts its budget leaves out through the
  file cache. With all of the machine's RAM free, a budget of 20 GiB gave it 6 turns a minute on the 35B in one trial,
  and its memory with the cached files came to 61.5 GiB. Ares reads the drive directly and keeps no file cache, so
  free RAM should not help it; we did not measure that.
- **RAM with the pages of mapped files.** Strata reached 26 GiB in the rows of 20 GiB, 35 at 28 GiB, 43 (the 35B) and 36
  at 40 GiB, 47 and 42 by its own choice; Ares at most 24, 28, 36 and 34. On the 27B Ares reached 19.5 GiB with
  them, llama.cpp 14.5.
- **Swap** on this machine is compressed RAM, and the column counts swapped pages at their full size. Strata had 2 to
  5 GiB there at 20 and 28 GiB, so the machine's free RAM fell by 1.4 to 1.7 GiB less than its column says; for Ares
  the difference is at most 0.5 GiB on the mixtures. The pages of mapped files can be dropped by the system, but Strata
  reads its experts through them.
- **The drive** is one Samsung 990. At the start of the runs at 20 GiB about 9 % of the 35B's experts and 18 % of
  Flash-Next's were on it only with Ares, 27 % and 32 % with Strata. At 28 GiB every expert had a place in VRAM or
  RAM with Ares, all but 5 % and 10 % with Strata, and above that with both.
- **VRAM.** Ares held 15.2 to 15.3 GiB on the mixtures, Strata 14.8 to 15.0.
- **Ares's drafters** were its own choice at the first load: none for the 35B at 20 GiB, MTP above; MTP for Flash-Next
  at 28 GiB, none without `--ram`. Two were named by us. On Flash-Next at 20 GiB a fault
  ([#570](https://github.com/prometheion/ares/issues/570)) ended that measurement (mended since, after these runs), so
  it ran with `--drafters none` (in one trial each 9.14 turns, 8.49 with MTP). At 40 GiB it chose MTP but would have
  measured again at every start, so it ran with `--drafters mtp`. As before, Ares's first load, which measures the
  drafters and learns which experts are used, was done before and is not counted.
- **Strata's settings.** MTP and one slot everywhere, as its documents say for a card of 16 GB. We tried four slots at
  every budget: slower at 28 GiB and above (7.30, 7.91 and 7.14 turns on the 35B, 2.75, 7.73 and 8.01 on Flash-Next).
  On the 35B at 20 GiB four slots gave 2.12 turns with `--prefill 4096`, one slot 1.89 with it and 2.08 with
  `--prefill auto`; four slots with `auto` were not tried. The table has one slot with `auto`, as on machine C. With
  four slots the agents waited 13 s for a first token (the median), with one 65 s. On Flash-Next at 20 GiB both were
  level (1.03 and 1.04). At 28 GiB on the 35B its log advises `auto` too, and in one trial it gave 9.22 turns against
  8.23 with its own rule's 4096. So the rows of two, four and eight agents there are runs with `auto`, with Ares
  beside them again; an earlier set with 4096 gave Strata 8.34, 8.53 and 7.94 turns. Four slots with `auto` were not
  tried there either. At 40 GiB and by its own choice the 35B ran with 4096, and its log gives no such advice. As on
  machine C, YaRN was not set on Flash-Next, and no prompt came near 256K. Flash-Next had the file of experts that its
  setup writes for a PC with little RAM, but for the last rows.
- **The context of the 27B** is what Ares's DFlash2 drafter leaves room for on this card; llama.cpp had the same.
  Ares had `--ram 8G`, which limits all of its RAM; llama.cpp had `--cache-ram` of 8 GiB, which limits only a part of
  its.
- **The work.** Two agents had four turns each, four and eight agents three, on Flash-Next two, on the 27B five. The
  longest agent prompt was 15K tokens on the 35B, 10K on Flash-Next and 18K on the 27B.

Each run by itself is in [release-0-1-0.md](../dev/experiments/release-0-1-0.md#the-rtx-5060-ti-27-december).
