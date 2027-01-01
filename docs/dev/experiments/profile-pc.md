# The profile of agent runs on the PC

Where the seconds of agent runs go, which of them are waste, and what would bring the most turns a minute. 31 December 2026 and 1 January 2027, 652bbe8ae, on an RTX 4070 (PCIe 4.0
x16) and an RTX 3060 (PCIe 3.0 x4), 12 GB each, 31 GiB of RAM, 16 cores, two NVMe drives. K and V in q8. Alone on the machine unless a line says "shared".

- **The work:** `tools/agent-load.py`, 8 turns an agent (Flash-Next 4, Nano 3, eight agents 5), replies of 128 tokens in the mean, 2.3K new tokens a turn. "16K" is a cold prompt of 12.5K
  to 13.6K tokens, "turn" 1.8K to 2.1K new tokens behind it.
- **The seconds** come from a line a step (a patch outside the repository: the step's rows and times, the store's counters). **The kernels' time** a prompt row and a round comes from `nsys`
  windows of the same work and is laid over the untraced runs.
- **A bound** is the least time for the bytes a kernel must read or the products it must make at the card's measured rate: RTX 4070 479 GB/s, 58.6 TFLOPS in f16 with f32 sums, 117 with f16
  sums, 234 TOPS in int8; RTX 3060 341, 25.6, 51.2, 102 ([kernel-measurements.md](kernel-measurements.md#the-tensor-core-rates-of-the-cards)). Nobody reaches it: 60 to 90 % is good.

## What each cell gives

One run a number where there is one, each run's own number where there are more. A decode number is one sample of 256 tokens and noisy: the 35B's second one lay between 102 and 194 tokens/s over the runs. Times to the first token in seconds, decode of 256 tokens behind a 16K prompt, agents in turns a minute.

| Cell | 16K cold | turn | decode, tok/s | 1 agent | 4 agents | first token of four, median |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 35B IQ3_XXS, 4070, `--ram 12G` | 4.87 | 0.86 | 127, 160 | 20.3, 20.0 | 37.5, 38.9 | 1.4 |
| the same, both cards | 7.57 | 1.17 | 138, 224 | | 30.0 | 2.2 |
| 35B Q6_K, 4070, `--ram 12G` | 11.07 | 5.72 | 47, 46 | | 6.9 | 22.9 |
| Mistral 5 Nano, both cards by 26 and 14 layers, `--ram 12G`, no drafter | 18.2 | 11.5 | 12, 15 | 2.65 | 3.07 | 61 |
| the same with its MTP block | 18.8 | 12.3 | 11, 13 | 2.40 | 2.59 | 66 |
| Flash-Next IQ2_XS, 4070, `--ram 14G` | 23.3 | 10.8 | 19, 16 | | 2.57 | 63 |
| 27B Q4_K_S, both cards | 11.56 | 1.88 | 78, 80 | 12.2 | 19.3 | 3.8 |
| Muse Glimmer UD-IQ2_XXS, 4070, no drafter (its DFlash2 does not fit beside it) | 10.58 | 1.89 | 35, 35 | 8.65 | 16.4 | 5.2 |
| Strata 0.2.42, 35B IQ3_XXS, 12 GiB of experts | 3.77 | 0.80 | 156, 273 | 21.5, 20.8 | 34.3, 30.9 | 1.6 |

35B IQ3 further: 2K cold 0.89, 64K cold 20.4, a turn behind 64K 1.81 (Strata 0.96, 14.3, 0.82); two agents 30.7 (27.5, 27.5), eight 40.5.

## Where a turn of four agents goes

| Seconds a turn | 35B IQ3 | 35B Q6 | Nano | Flash-Next | 27B | Glimmer |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| The whole turn | 1.60 | 8.70 | 19.5 | 23.4 | 3.11 | 3.66 |
| Steps that read prompts | 0.93 | 5.58 | 12.5 | 13.3 | 2.20 | 2.04 |
| of that, waiting for experts from the drive | 0 | 4.64 | 10.2 | 10.4 | | |
| of that, kernels (at their bounds) | 0.66 (0.31) | 0.54 (0.27) | | | 2.05 (1.39) | 2.00 (1.17) |
| of that, waiting for rows of the n-gram table, much of it beside other work | 0.11 | 0.03 | | 0.09 | | |
| Rounds that only write | 0.51 | 3.06 | 7.0 | 10.0 | 0.70 | 1.60 |
| of that, waiting for experts from the drive | 0 | 1.45 | 4.6 | 7.9 | | |
| rows a round | 4.5 | 2.0 | 1.0 | 1.7 | 10.9 | 2.3 |
| Drafts, and between steps | 0.16 | 0.06 | 0.04 | 0.07 | 0.21 | 0.03 |
| GB read from the drive a turn | 0.2 | 7.5 | 19.5 | 20.1 | | |

- **Three models are held by the drive.** Either drive gives experts at 1.1 to 1.5 GB/s, and the engine takes what it gives (Q6 1.19, Nano 1.39 GB/s): what
  is wasted is not the rate but that every prompt reads the same experts again, one prompt after the other, while three agents wait (first token 23 to 63 s).
- **The others are held by kernels**, 56 to 71 % of it in prompts. The host is a small lever: drafts and the time between steps are 0.03 to 0.21 s a turn together.
- On the 27B the numbers of the kernels are the RTX 3060's, which computes 93 % of a prompt step's time; the RTX 4070 computes 53 % of it.

## The kernels' stages

Seconds a turn of four agents, in brackets the bound.

| Stage | 35B IQ3: prompts | rounds | 27B, RTX 3060: prompts | rounds | Glimmer: prompts | rounds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Dense products | 0.224 (0.078) | 0.135 (0.095) | 1.594 (0.996) | 0.378 (0.271) | 1.728 (0.894) | 1.273 (1.110) |
| Routed experts | 0.191 (0.092) | 0.241 (0.105) | | | | |
| Attention with the block scores | 0.119 (0.025) | 0.036 (0.018) | 0.259 (0.199) | 0.123 (0.021) | 0.200 | 0.167 (0.047) |
| Stream mixers | 0.066 (0.057) | 0.056 (0.030) | | | | |
| Recurrent layers | 0.022 | 0.027 | 0.073 | 0.023 | | |
| Merges between the cards, waits in them included | | | 0.108 | 0.088 | | |
| Norms, conversions, router, the rest | 0.034 | 0.020 | 0.017 | 0.003 | 0.074 | 0.125 |

- **Dense prompts** of the 27B run at 60 to 70 % of the f16 bound on tiles (`mmr_r64h`), the 35B's dense products at 35 % in all, Glimmer's int8 products in gangs at 34 to 45 % of int8's. **The small products do not fill the card**: the 35B's
  router, indexer, K, V and shared expert reach 8 to 13 % of their bound, and alpha and beta of the 27B's recurrent layers (5120 x 48) take 70 ms a turn where 1 would do.
- **`ares_er_down` on IQ3_S** reaches 27 to 30 % of the bound, its `gate_up` twin 54 to 68 %.
- **Decode products** read at 82 to 92 % of the RTX 4070's bandwidth and 79 % of the 3060's. Decode experts are at 28 to 37 %: a round's experts have one or two rows each.
- Glimmer's rounds launch 208 norms of 11 us each, 7 % of the kernels' time.

## What Strata does differently (35B IQ3)

Ares is ahead with two agents and more (37.5 and 38.9 against 34.3 and 30.9 turns a minute with four, 12.4 against 15.9 GiB of RAM with mapped files), Strata with one request.

- **The kernels of prompts**: 2.44 s for 13.6K cold tokens against Ares's 3.53 (Strata traced beside other work). Its sparse attention takes 0.18 s against 0.58: eight rows at a time over K and V in int8 on the
  tensor cores (`prompt_attn_i8v3_tr_kernel` in `engine/src/kernels/cuda/qsa_prompt_attn.cu`). Its routed experts take 0.78 s against 1.06 (int8, a file's types fused into the kernel).
- **The n-gram rows of cold prompts**: Ares's pass holds the whole prompt and waits at layer 1 for the rows of all of it, 217 000 reads, with the card still for 1.16 s. Strata reads in chunks of 4096
  tokens and fetches a later chunk's rows while the one before computes (`engine/src/prefill/prefill.cpp`, `ple_gather` on a thread).
- **A turn behind 64K** (0.82 against 1.81 s): Ares's long pass pushed 800 experts out of both tiers, and the next turn waits 0.88 s for them. Strata's chunks of 4096 tokens borrow less of the cache at a time (by reading).
- **Experts ahead of the router**: from 1536 or 3072 tokens a chunk on, every expert outside VRAM crosses the link in a fixed order through a ring, so copies run beside the attention (same file,
  `stream_all_min`; by reading). Ares tried it (#304) without a gain; here the link costs it 0.06 s a turn.
- **How they were set.** Strata read its own pack of the same quant, with K and V in int8, its own MTP block and a context of 32K (98K for the single prompts); Ares had 131K. The 38.9 of Ares come from a second build
  with the same defaults. Strata's two runs with four agents are 10 % apart, so a lead of that size says little.

## Found on the way, and what fell

- **Reads for nothing.** 93 % of the reads "on a guess" (0.2 GB a turn) fetch an expert that VRAM holds: `GuessQueue::guess` looks only into the RAM tier. With every expert in VRAM (both cards) the
  rounds still read 6.3 GB in 64 s. Without them, and with the n-gram rows read 128 at once instead of 32 and a cache of 128 MiB, one agent does 20.9 against 20.0 turns a minute and four 40.0
  against 38.9. A branch with the first two measured the same in A B A B: 39.9 and 40.5 against 38.5 and 38.7.
- **The n-gram rows were the largest suspect and are not.** With builds running beside it the card stood still for half of the prompt steps, waiting for them. Alone they cost 0.155 s of a 1.60 s turn. But with
  the wait gone (0.003 s) the rest of a prompt took 0.06 to 0.1 s longer: most of it lay beside other work. They matter for cold prompts and where the drive is busy: once, right after Flash-Next had
  read the same drive for eight minutes, one agent fell from 20.3 to 14.2 turns a minute.
- **A larger cache for them is small**: 47 % of the rows are found in today's 16 MiB, 56 % in 128 MiB, no more in 4 GiB. btrfs keeps none of the table compressed.
- **The generation floor**: 0 instead of 15 tokens/s gives the 35B IQ3 37.6 turns a minute, nothing. **The 35B Q6, held by the drive, does 7.6 instead of 6.9** (one run each, hours apart), its first token comes after 6.4 s instead
  of 22.9 in the median, and a reply stands still for up to 13.7 s: a round between two pieces of a pass costs the drive, and the replies then run together (5.0 rows a round instead of 2.0).
- **27B by layers**: a 16K prompt 10.4 s (tensor split 11.0), decode 47 against 71 tokens/s, four agents 17.0 against 19.9: the tensor split stays.

## What would bring the most

The most a change could win for four agents, in turns a minute, worked out from the seconds above. None of it is a promise: the waits for n-gram rows are a tenth of the 35B's turn, and taking them away gave 4 %.

| What | Takes away | 35B IQ3 (37.5) | 35B Q6 (6.9) | Nano (3.07) | Flash-Next (2.57) | 27B (19.3) | Glimmer (16.4) | How sure |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| All waiting prompts in one pass | three of four prompts' waits for the drive | | 11.5 | 5.0 | 3.9 | | | that it helps: high, a prototype did 4.1 against 2.5 on Nano (`--ram 8G`, beside other work; branch `study/moe-ideas`). The numbers are bounds |
| The experts' file on both drives | half of every wait for the drive | | 10.6 | 5.0 | 4.2 | | | high for the rate, the numbers are bounds: both drives read at once give 2.74 GB/s, one 1.2 to 1.5 |
| Both | | | 15.3 | 7.2 | 5.8 | | | |
| No rounds between the pieces of a pass that waits for the drive | the slots fetched twice, rounds of one or two rows | | 7.6 | | | | | measured by `--generation-floor 0`; replies stand still meanwhile |
| The kernels of prompts at their bounds | | 47.9 | 7.1 | | | 24.5 | 21.2 | low: half of it is a good result |
| of that, dense products alone | | 41.3 | | | | 23.9 | 21.2 | |
| of that, the 35B's sparse attention, read once for the rows of a block | | 39.8 | | | | | | medium: Strata's takes a third, a branch that halves ours reads a cold 16K 1 to 4 % faster so far |
| The 27B's split by the work of both cards | the RTX 4070's idle half in prompts | | | | | 25.6 | | low: VRAM holds it back, see below |
| The kernels of rounds at their bounds | | 43.6 | | | | 20.7 | 17.8 | low |
| of that, decode experts | | 41.0 | | | | | | medium |
| Glimmer's norms in the kernels beside them | 208 launches a round | | | | | | 17.1 | medium |
| The reads for nothing, 128 reads at once | | 39 to 40 | | | | | | measured: +4 % in A B A B on a branch |

- **The 27B's shares.** The load gives 0.58 and 0.42, by what the cards read a second; prompts go by what they multiply (1 to 0.43), so the RTX 4070 stands still for half of a prompt's step. Shares of 0.64
  and 0.68 read prompts 9 % faster at the same 512 rows a step (0.78 against 0.85 ms a row; 0.71 with a context of 40960), but take the VRAM that steps of 1024 rows need, which alone give 11 %
  (0.755). Four agents: 20.2 and 19.6 against 19.9 turns a minute. Worth having only with both, so where VRAM for K and V is saved first.

## Mistral 5 Nano on this machine

- **The best settings today:** both cards, `--split layer --shares 0.65,0.35 --drafters none`, as much `--ram` as the machine spares, and for
  agents `--generation-floor 0` is worth a try (not run on Nano). With `--ram 12G` one request writes 12 to 15 tokens/s,
  begins to answer 2K new tokens after 11.5 s and a 16K prompt after 18 s; four agents finish 3.07 turns a minute and wait 61 s for a first token.
- **Two of these the server does not choose by itself.** Left to itself it puts 36 layers on the RTX 4070 and 4 on the RTX 3060 (3234 expert slots; 26 and 14 layers hold 5099): its trial times steps
  that miss nothing (`mixture/roles.rs`). That does 1.97 and 2.22 turns a minute with one and four agents, against 2.65 and 3.07 (both without a drafter). The MTP block costs more here than it brings (2.59 against 3.07 turns, one run each). Its experts take slots and a round has one row, but the two runs also began with different expert profiles, so the cause is not separated.
- **What holds it back is the drive:** 15 of 19.5 s a turn wait for it. 6017 of the 14336 experts lie nowhere else, and a cold prompt of 2K needs most of
  them already: it takes as long as one of 13K (18 s).
  After the changes above: 5 turns a minute with one pass for all waiting prompts, 7 with both drives as well.
- **What the machine would need:** RAM. The experts are 44 GiB, the cards hold 15 to 16. 21 GiB of them lie in no tier, so with 32 GiB more every expert has a place; then 4.5 s of a turn are left (13 turns a minute at most).
- Strata cannot run this file here: its engine for it keeps every expert outside VRAM in RAM (`engine/src/nemochonk/nc_engine.cu`).

## TensorFold's ledger (45b68802)

- **Here already:** pages and prompt states in one pool, disk cache, 8-bit K and V, grouped experts, graphs, MTP, DFlash2, drafts from the context, one drafting step for all sequences, K and V read
  once for a window's rows, wider steps while nobody writes.
- **Refuted there:** an L2 prefetch of weights (27B 3.5 % slower on a GB10; no gain here either), fusing launches only to save them (at most 2 to 4 % of a round, HIP), prompt grids by filled items,
  the head with its norm, smaller metadata uploads (each under 1 %).
- **Worked there, missing here:** projections of one input in one launch for the dense pipeline (27B decode +3.5 to +5 % there; at most 2 % of a turn here, where decode reads at 88 to 92 % of the
  bandwidth); add and norm in one launch for Glimmer (the row above); the last layer for the kept rows alone (1.2 to 1.6 % of a prompt there; not with a drafter that follows every row).

## Not run, and doubts

- **Not run**, for want of hours alone on the machine (five holds of 24 minutes): a second run of Q6, Nano, Flash-Next, the 27B, Glimmer, both cards and eight agents; Strata on Q6 and on Flash-Next (a trial
  beside other work: 2K in 40 s, 5 to 7 tokens/s, against 12 s and 16 to 18); Nano on the RTX 4070 alone (a trial: 2K in 21.4 s against 18.6 on both cards); `nsys` of Strata's rounds.
- Nano without its block began with an expert profile learned at the load, with it with a trial's. The step lines were on in every run; an analysis took a core beside some runs of the first hold.
- A cell with one number ran once. Two runs of the same 35B cell differ by 2 to 4 %, and by 30 % when the drive was slow.
- The kernels' times of the 27B, Glimmer and the 35B's agents come from traces beside other work (load 4 to 15); a kernel's time does not feel that, its waits do, and they are not taken from there.
- The bound of Glimmer's prompt attention is not worked out (its windows slide), and the kernels of Nano and Flash-Next were not laid over a turn: the drive hides them.
