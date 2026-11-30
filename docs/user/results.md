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

## Where the numbers come from

- A: a tester's report to the owner, issue #127.
- B: a tester's report to the owner and the runs behind `docs/dev/experiments/two-small-cards.md` (#24, #126).
- C: the A/B of #113 at the production settings (`kernel-profile.md`, lever 6). Older comparisons with the llama.cpp fork (2026-11-23, builds long replaced) stay in `docs/dev/experiments/against-the-fork.md`.
- D: the test machine: #123's measurements (`against-strata.md`), and issue #10 for 2026-11-23.
