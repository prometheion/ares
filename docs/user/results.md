# Results

Ares beside the other engines on the same machine, with the same model, context and budget. The
table is filled for the first release, on the release build; every row names it. Older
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

| Id | GPUs | RAM | Drive |
| --- | --- | --- | --- |
| A | RTX 4080 16 GB (PCIe 4.0 x16) | about 40 GB for the engine | Samsung 980 1 TB |
| C | RTX 4070 12 GB + RTX 3060 12 GB (the 3060 on PCIe 3.0 x4) | 31 GiB, about 22 GB for the engine | NVMe |

## The first release

| Machine | Setup | Engine | Prompt, 1 | Decode, 1 | 4 agents, turns a minute | 4 agents, tokens a second | VRAM | RAM |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| C | Qwen4-35B-A3B Q8, the RTX 4070 alone, 512K context | Ares | | | | | | |
| | | llama.cpp | | | | | | |
| | | Strata | | | | | | |
| C | Qwen3.8-Flash-Next IQ2_XS, the RTX 4070 alone, 512K context | Ares | | | | | | |
| | | llama.cpp | | | | | | |
| | | Strata | | | | | | |
| C | Qwen3.8-27B Q4_K_S, both cards | Ares | | | | | | |
| | | llama.cpp | | | | | | |
| C | Qwen4-35B-A3B Q8 and Flash-Next IQ2_XS at once, the RTX 4070 alone | Ares | | | | | | |
| A | Qwen4-35B-A3B Q8 | Ares | | | | | | |
| | | llama.cpp | | | | | | |
| | | Strata | | | | | | |
| A | Qwen3.8-Flash-Next IQ2_XS | Ares | | | | | | |
| | | llama.cpp | | | | | | |
| | | Strata | | | | | | |
| A | Qwen3.8-27B Q4_K_S | Ares | | | | | | |
| | | llama.cpp | | | | | | |
| A | Qwen4-35B-A3B Q8 and Flash-Next IQ2_XS at once | Ares | | | | | | |
