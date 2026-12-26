# Results

Ares beside the other engines on the same machine, with the same model, context and budget. The
tables are filled for the first release. Older
measurements, of builds since changed, are in
[results-2026-11.md](../dev/experiments/results-2026-11.md) and the other files of
[`../dev/experiments/`](../dev/experiments/).

| Column | Meaning |
| --- | --- |
| Prompt | tokens a second reading a prompt of 32K that is not cached |
| Decode | tokens a second after the prompt, with each engine's default drafting |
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

Measured on 26 December 2026, on a quiet machine with nothing else running. Ares is the commit 219689f7, the
last change of its engine before 0.1.0; Strata is 0.2.44 and llama.cpp b13712. Every number is the mean of two
runs, taken in the order Ares, the other engine, the other engine, Ares. The two runs differ by up to 6 % for
Ares and llama.cpp, and by up to 20 % for Strata.

| Machine | Setup | Engine | Prompt, 1 | Decode, 1 | 4 agents, turns a minute | 4 agents, tokens a second | VRAM, GiB | RAM, GiB |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| C | Qwen4-35B-A3B Q8, the RTX 4070 alone, 512K context | Ares | 1571 | 40.1 | 7.24 | 15.1 | 11.4 | 20.3 |
| | | Strata | 419 | 5.6 | 1.06 | 2.2 | 11.2 | 20.6 |
| C | Qwen3.8-Flash-Next IQ2_XS, the RTX 4070 alone, 512K context | Ares | 895 | 28.7 | 5.21 | 11.1 | 11.4 | 20.3 |
| | | Strata | 216 | 17.2 | 1.06 | 2.3 | 11.1 | 19.7 |
| C | Qwen3.8-27B Q4_K_S, both cards, 128K context | Ares | 1020 | 62.2 | 18.90 | 40.3 | 20.8 | 8.7 |
| | | llama.cpp | 1166 | 38.4 | 14.37 | 30.7 | 21.9 | 15.1 |

Machine A follows.

**Ares alone**, on the RTX 4070 of machine C:

| Setup | Prompt, 1 | Decode, 1 | Turns a minute | Tokens a second | RAM, GiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen4-35B-A3B Q8, eight agents on four slots, without `--cache` | – | – | 7.07 | 15.1 | 20.1 |
| Qwen4-35B-A3B Q8 beside Flash-Next in one server | 595 | 39.0 | 1.39 | 2.6 | 20.4 for both |
| Flash-Next IQ2_XS beside Qwen4-35B-A3B in one server | 426 | 31.4 | 1.35 | 2.5 | |

In the last two rows each model was asked alone for prompt and decode. For the turns both had two agents at the
same time: they share the RAM and the drive then, and each run differs from the mean by about a quarter.

### What the numbers rest on

- **The drive.** At this budget about 18 % of the 35B's experts and a third of Flash-Next's lie on the SSD
  only (reads of 0.9 to 1.1 and 1.4 to 1.5 GB/s here). A faster drive or more RAM changes these rows for both engines.
- **Where everything fits** in VRAM and RAM, Strata is ahead: 34.5 against 32.6 turns a minute with four
  agents on the 35B at IQ3_XXS ([compared.md](compared.md)).
- **Settings.** Every engine had the settings its documents recommend and its best drafter here: Ares its own
  choice (DFlash2 for the 27B, none for the mixtures), Strata its MTP block, llama.cpp DFlash2. Strata ran
  with one slot, so its agents wait in line: its documents recommend that for a card of 12 GB, and with four
  slots it was slower on the 35B and level on Flash-Next.
- **The work.** Prompts of 32K tokens of English, code and tool output, 256 tokens written after each. On the
  mixtures Strata's agents ran fewer turns than Ares's, because the runs were limited in time.
