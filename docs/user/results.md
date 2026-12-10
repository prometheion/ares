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
- **Every row names the build's commit** (`ares --version` prints it; the self-check's report holds it). Ares changes fast, and a number belongs to the build it was taken on: a run whose commit is not known does not go in.
- "–" means not measured.

## The machines

| Id | GPUs (link, peer access) | CPU | RAM | Drive |
| --- | --- | --- | --- | --- |
| A | RTX 4080 16 GB (PCIe 4.0 x16; drives the display) | Core i9-11900, 8 cores, AVX-512 | 62.6 GiB | Samsung 980 1 TB, a used drive: 2.4 GB/s in order, 1.6 GB/s at random (the self-check's read test) |
| B | 2x RTX 3060 12 GB (PCIe 3.0 x4 + x16, no peer access; the x16 card drives a display) | Ryzen 5 3500X, 6 cores | 62 GiB | Kingston NV3 (QLC NVMe) |
| C | RTX 4070 12 GB + RTX 3060 12 GB (the 3060 on PCIe 3.0 x4; peer access through the patched driver) | 16 cores | 31 GiB | NVMe |
| D | RTX 4060 Ti 16 GB (PCIe 4.0 x4) | Core Ultra 5 235HX | 62 GiB | Samsung 990 |
| E | RTX 5060 Ti 16 GB, Blackwell (PCIe 4.0 x4 for now, the card is PCIe 5.0 x16; drives a display: 1.17 GiB kept for it); machine D with this card in place of the 4060 Ti | Core Ultra 5 235HX | 62 GiB | Samsung 990 |

## The 27B (Qwen3.8 27B)

| Date | Machine | Commit | Model, setup | Decode with MTP | Decode, no drafter | Prompt | Longest context | Next turn | Other engine, same machine |
| --- | --- | --- | --- | ---: | ---: | --- | ---: | ---: | --- |
| 2026-11-30 | A | 0a8ffef5 | IQ3_XXS, one card | 111 | 44.7 | 16k: 1,650 (default); 1,829 (micro-batch 2,048) | 90,112 | 0.17 s | llama.cpp: MTP 78 (82 at best), no drafter 47.1, prompt 1,889, context 76,800 (started at 83,968 and crashed on the first prompt), next turn 0.30 s; VRAM at 65,536 tokens 14.2 GiB (Ares) vs 15.1 GiB |
| 2026-11-30 | A | 192928b8 against 0a8ffef5, one after the other | IQ3_XXS, one card, 90,112 tokens, the image projector loaded | 22k prompt: 119 (97-124) against 116 (91-120); 16k prompt: 120 (112-129) against 128 (118-131) | – | 22k: 1,611 against 1,609; 16k: 1,598 against 1,610 | 90,112 | 0.14-0.19 s against 0.14-0.24 s | – (one image and 256 tokens out 2.48 s against 2.50 s; VRAM 15,414 against 15,372 MiB, +42 MiB of CUDA graphs) |
| 2026-11-30 | A | 192928b8 against 0a8ffef5, 3 runs each (new first, then old) | IQ3_XXS, one card, 90,112 tokens, the image projector loaded, no drafter | – | 22k prompt: 43.4-43.9 against 42.1-43.1; 16k prompt: 43.7-44.3 against 40.9-43.0 | 22k: 1,565-1,602 against 1,565-1,584; 16k: 1,579-1,619 against 1,484-1,594 | 90,112 | 0.10-0.19 s against 0.17-0.22 s | VRAM 14,699 against 14,676 MiB at 22k |
| 2026-11-30 | A | 192928b8 (`--self-check quick`) | UD-IQ2_XXS, one card, context 16,384, no drafter | – | 64.7 at 1k | 2k: 1,714; 8k: 1,748 | – | 0.13 s (27 tokens after 4,188 cached; 2.4 s cold) | the self-check picked this file, not the tester's IQ3_XXS (#129) |
| 2026-11-30 | C | dcce59ff | UD-Q4_K_S, tensor split 0.625/0.375, context 262,144, parallel 2, K/V q5, MTP, `--ram 16G` (the owner's production settings) | 256 (every draft accepted); 113 after a 96k prompt | – | 2k-8k: 1,182-1,190; 32k: 1,011-1,013; 98k: 718-719 | 262,144 | – | – |
| 2026-12-02 | E | 0cf6f166 (`--self-check quick`; the server's numbers with `bench.py`, [blackwell.md](../dev/experiments/blackwell.md)) | UD-IQ2_XXS, one card, no drafter (the UD-Q4_K_S does not fit beside the display) | – | 43.4 at 1k; 43.5 through the server | 2k: 977; 8k: 965; 32k: 837 (server) | 200,704 | 0.17 s (27 tokens after 4,188 cached; 4.3 s cold) | – |

## Flash-Next (Qwen3.8 Flash-Next, mixture of experts)

| Date | Machine | Commit | Model, setup | Decode with MTP | Decode, no drafter | Prompt | Next turn | Other engine, same machine |
| --- | --- | --- | --- | ---: | ---: | --- | --- | --- |
| 2026-11-30 | B | ae4c72b7 | unsloth UD-IQ3_XXS, split by layers, `ram 30G`, K/V q5, parallel 4 | – (unsloth's MTP file was refused then; taken since #126) | 20.5 (one card, the x4 one: 14.8) | 13.5k: 405 (one card: 296) | – | Strata (MTP, `--spec 4`, no RAM limit): 31.3, prompt 622 |
| 2026-11-30 | B | ae4c72b7 | Strata's GSQ-RCO IQ3_XXS and its `mtp-q2_0` block, split by layers, `ram 62G` (the whole machine), parallel 4 | 32.7 | – | 13.5k: 433 | – | Strata: 37, prompt 622 |
| 2026-11-30 | D | b9005ed9 (#123's branch) | unsloth UD-Q4_K_XL, one card, `--ram 40G --cache` | – | 19.0-35.9 (second ask) | – | agent turns asked again 1.5-5.6 s (main before #123: 8.3-24.1 s) | Strata (0.2.22, 2026-11-26): agent turns asked again 0.35-5.0 s |
| 2026-12-02 | E | 0cf6f166 (`--self-check quick`; the server's numbers with `bench.py`, [blackwell.md](../dev/experiments/blackwell.md)) | unsloth UD-Q4_K_XL, one card, `--ram 40G` (29-30 GiB of experts on the drive) | 11.0 at 1k (the Q8_0 MTP block); 9.4-25.0 through the server (the Q4_K_M block) | 12.5 at 1k | 2k: 228 (138 through the server); 8k: 423 (413); 32k: 845 | 1.6 s (27 tokens after 4,188 cached; 18.8 s cold) | – |

### Flash-Next against the RAM it gets, machine A, 2026-11-30, 192928b8

Unsloth UD-IQ4_XS (87 GiB), the RTX 4080 at a 14.8 GB VRAM limit, context 90,112, the tester's
drive (2.4 GB/s); the machine's free RAM held down by a program, `--ram` as the tester's tool
recommended it. Median of 6 runs (22k and 16k prompts) each; decode in tok/s with Strata's
`mtp-q2_0` block / without a drafter; prompt in tok/s; next turn from the cache.

| Machine's RAM | `--ram` | Decode, MTP / none | Prompt, MTP / none | Next turn, MTP / none |
| --- | --- | ---: | ---: | ---: |
| 64 GB | 53G | 20.7 / 20.4 | 1,332 / 1,524 | 1.1 / 1.2 s |
| 48 GB | 36G | 24.0 / 18.1 | 1,424 / 1,436 | 1.4 / 1.3 s |
| 32 GB | 23G | 14.2 / 13.7 | 1,198 / 1,316 | 2.2 / 1.8 s |
| 24 GB | 16G | 10.7 / 10.4 | 1,020 / 1,148 | 2.8 / 2.3 s |
| 16 GB | 9G | 9.4 / 8.2 | 910 / 1,012 | 3.9 / 3.3 s |

## Qwen4 35B-A3B (mixture of experts)

| Date | Machine | Commit | Model, setup | Decode with MTP | Decode, no drafter | Prompt | First token | Next turn | Other engine, same machine |
| --- | --- | --- | --- | ---: | ---: | --- | --- | --- | --- |
| 2026-12-06 | A | e67c0cd4 | unsloth UD-Q4_K_M, one card, K/V q8, `ram 24G`, context 90,112 | – | 40-46 after a 22k prompt; 47-52 after 16k | 22k: 2,468-2,884; 16k: about 2,920 | 22k: 7.6-8.9 s; 16k: 5.5 s | 0.85-0.97 s (22k); 0.35-0.39 s (16k) | – |

## Where the numbers come from

- A: a tester's report to the owner, issue #127.
- B: a tester's report to the owner and the runs behind `docs/dev/experiments/two-small-cards.md` (#24, #126).
- C: the A/B of #113 at the production settings (`kernel-profile.md`, lever 6). Older comparisons with the llama.cpp fork (2026-11-23, builds long replaced) stay in `docs/dev/experiments/against-the-fork.md`.
- D: the test machine: #123's measurements (`against-strata.md`).

