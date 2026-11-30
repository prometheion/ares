# Results on real machines

What Ares does on the machines it was run on, beside other engines where they ran on the same
machine with the same model. One row per run. New runs come from testers' hardware reports
(`ares --self-check`, [self-check.md](self-check.md); the "Hardware report" issue form) and
from the measurements in [`../dev/experiments/`](../dev/experiments/).

How to read it:
- **Decode** is tokens per second of one sequence after the prompt, **with** the model's MTP
  drafter where the row says so, otherwise without a drafter.
- **Prompt** is tokens per second reading a prompt that is not cached, of the size given.
- **Next turn** is the time to the first token of a conversation's next turn, from the prompt
  cache.
- The **commit** matters: Ares changes fast, and a number belongs to the build it was taken on.
- "–" means not measured.

## The machines

| Id | GPUs (link, peer access) | CPU | RAM | Drive |
| --- | --- | --- | --- | --- |
| A | RTX 4080 16 GB | – | – | – |
| B | 2x RTX 3060 12 GB (PCIe 3.0 x4 + x16, no peer access; the x16 card drives a display) | Ryzen 5 3500X, 6 cores | 62 GiB | Kingston NV3 (QLC NVMe) |
| C | RTX 4070 12 GB + RTX 3060 12 GB (the 3060 on PCIe 3.0 x4; peer access through the patched driver) | 16 cores | 31 GiB | NVMe |
| D | RTX 4060 Ti 16 GB (PCIe 4.0 x4) | Core Ultra 5 235HX | 62 GiB | Samsung 990 |

## The 27B (Qwen3.8 27B)

| Date | Machine | Commit | Model, setup | Decode with MTP | Decode, no drafter | Prompt | Longest context | Next turn | Other engine, same machine |
| --- | --- | --- | --- | ---: | ---: | --- | ---: | ---: | --- |
| 2026-11-30 | A | 0a8ffef5 | one card | 111 | 44.7 | 16k: 1,650 (default); 1,829 (micro-batch 2,048) | 90,112 | 0.17 s | llama.cpp: MTP 78 (82 at best), no drafter 47.1, prompt 1,889, context 76,800 (started at 83,968 and crashed on the first prompt), next turn 0.30 s; VRAM at 65,536 tokens 14.2 GiB (Ares) vs 15.1 GiB |
| 2026-11-30 | C | dcce59ff | UD-Q4_K_S, tensor split 0.625/0.375, context 262,144, parallel 2, K/V q5, MTP, `--ram 16G` (the owner's production settings) | 256 (every draft accepted); 113 after a 96k prompt | – | 2k-8k: 1,182-1,190; 32k: 1,011-1,013; 98k: 718-719 | 262,144 | – | – |

## Flash-Next (Qwen3.8 Flash-Next, mixture of experts)

| Date | Machine | Commit | Model, setup | Decode with MTP | Decode, no drafter | Prompt | Next turn | Other engine, same machine |
| --- | --- | --- | --- | ---: | ---: | --- | --- | --- |
| 2026-11-30 | B | ae4c72b7 | unsloth UD-IQ3_XXS, split by layers, `ram 30G`, K/V q5, parallel 4 | – (unsloth's MTP file was refused then; taken since #126) | 20.5 (one card, the x4 one: 14.8) | 13.5k: 405 (one card: 296) | – | Strata (MTP, `--spec 4`, no RAM limit): 31.3, prompt 622 |
| 2026-11-30 | B | – | Strata's GSQ-RCO IQ3_XXS and its `mtp-q2_0` block, split by layers, `ram 30G` | ~31 | – | – | – | Strata: 37 |
| 2026-11-30 | B | – | the same, `ram 62G` (the whole machine) | 32.7 | – | 13.5k: 433 | – | Strata: 37, prompt 622 |
| 2026-11-30 | D | #123 (fix/agent-turns) | unsloth UD-Q4_K_XL, one card, `--ram 40G --cache` | – | 19.0-35.9 (second ask) | – | agent turns asked again 1.5-5.6 s (main before #123: 8.3-24.1 s) | Strata (0.2.22, 2026-11-26): agent turns asked again 0.35-5.0 s |
| 2026-11-23 | D | before #90 | unsloth UD-Q3_K_XL, one card, `--ram 40G` | 34.4 | 25.3 | 2k / 8k / 32k: 178 / 260 / 291 | 6-31 s | Strata 0.1.65: 22.0 with drafts, 20.2 without; prompts 241 / 796 / 1,159; next turn 0.3-0.5 s |

## The 27B against the llama.cpp fork, machine C, 2026-11-23

The two tables come from runs of both engines in the same session on the same
machine, alternating, with the setup named. They are measurements of two cards
and one model, not general claims.

**The 27B against llama.cpp at production settings.** Qwen3.8 27B UD-Q4_K_S on
an RTX 4070 and an RTX 3060 (12 GiB each) with peer access, 2026-11-23. The
other engine is the llama.cpp fork Ares grew out of
([Piggidragon/llama.cpp](https://github.com/Piggidragon/llama.cpp)), with quantized flash
attention, tensor split with peer-to-peer sums and MTP drafts, run with its production preset. Both
engines at the same settings: tensor split 0.625 / 0.375, 262144 cells of K and
V for 2 sequences, K and V in 5 bits (`q5_1` in the fork, `q5` in Ares), MTP and
n-gram drafts, greedy sampling. The fork ran 2 rounds, Ares 3.

| | llama.cpp fork | Ares |
| --- | --- | --- |
| Decode, German / English / code, tokens/s | 61-63 / 67-68 / 76-77 | 71-74 / 78-86 / 103-104 |
| Prompt of 2k / 8k / 32k / 98k tokens, tokens/s | 840 / 994 / 944 / 752 | 1135 / 1030 / 654 / 325 |
| Agent turn, first token, first / second ask | 0.5-7.2 s / 0.1-0.5 s | 0.2-5.9 s / 0.1-0.2 s |
| VRAM at the end, RTX 4070 / RTX 3060 | 11.6 / 11.7 GiB | 11.5 / 10.1 GiB |

Later the same day, the attention of long prompts got a kernel of its own. That
build ran alternating with the build before it (two rounds each, the same
settings): prompts of 2k / 32k / 98k tokens at 1131 / 1000-1002 / 709-710
tokens/s, against 1082-1103 / 653-655 / 324 before. The fork did not run in
that session. Against its numbers above, 98k tokens are still about 6 % behind.

**Parallel requests.** The same cards, model and settings, 2026-11-23, before
the attention kernel above. Every request has its own topic, greedy sampling,
MTP on. The fork ran with its preset's 2 slots, Ares with `--parallel 2` unless
the row says otherwise. Two rounds each, alternating.

| | llama.cpp fork | Ares |
| --- | --- | --- |
| One request alone, German / English / code, tokens/s | 58-65 / 60-64 / 73-76 | 72-74 / 63-75 / 91-103 |
| Two at once, sum while both run, German / English / code, tokens/s | 98 / 104-108 / 116-129 | 105-111 / 93-116 / 106-134 |
| 3 / 4 / 8 at once, sum, tokens/s | 86-87 / 100-109 / 95-97 | 115 / 107 / 110 (the round on a quiet machine; 70 / 83 / 81 during other builds) |
| 8 at once with `--parallel 8`, sum, tokens/s | | 204-206 |
| 8 at once, slowest first token | 19.3 s | 17.6 s; 0.51 s with `--parallel 8` |
| A short request beside two generations, first token | 24.5-25.8 s | 0.15-0.22 s with priority 0; 18-21 s at the same priority |
| Two agents with the same 16.6k tokens of system prompt and tools, cold, first turns | 22.3 / 47.7 s | 19.9 / 19.9 s |
| Small cached turns of an agent | 0.23-1.1 s | 0.15-0.25 s |
| An agent turn with a 5.8k-token tool result at 17k tokens, alone / both agents at once | 6.6-7.6 s / 9-17 s | 10.0-10.2 s / 12.1 and 26-29 s |
| A prompt beside a generating request, first token: 8k / 32k / 98k tokens | 15.2-15.5 / 59.8-59.9 / 209-219 s | 20.4 / 124.1-124.4 / 754-763 s |

The last two rows are where Ares is behind. It gives a long prompt and a
generating request turns, where the fork runs both at the same time; it reads
two prompts one after the other; and before the attention kernel it read deep
in a long context more slowly. The work on this is listed in
the GitHub issues.

## Where the numbers come from

- A: a tester's report to the owner, issue #127.
- B: a tester's report to the owner and the runs behind `docs/dev/experiments/two-small-cards.md` (#24, #126).
- C: the A/B of #113 at the production settings (`kernel-profile.md`, lever 6), and the comparison with the llama.cpp fork of 2026-11-23 (`docs/dev/experiments/against-the-fork.md`).
- D: the test machine: #123's measurements (`against-strata.md`), and issue #10 for 2026-11-23.
