# Results

Ares beside the other engines on the same machine, with the same model and context, and for the
mixtures about the same RAM. The tables are filled for the first release. Older measurements, of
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

## The first release

Measured on 26 December 2026, with no builds and no other GPU work beside the runs. Ares is the commit 219689f7;
after it only small fixes and documents came into 0.1.0. One of the fixes changes which experts a mixture's
first load counts as used; the mixtures were not measured again with it. Strata is 0.2.44 and llama.cpp b13712.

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
