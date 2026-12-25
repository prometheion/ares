# Experiments: Muse Glimmer against Strata

Why a tester saw Strata read Muse Glimmer 1.5 30B 2.8 times as fast as Ares and write it faster
after a long prompt. Measured on 2026-12-25 on the RTX 4070 and the RTX 3060, and read in both
sources. Ares bb8cb149, Strata v0.2.42 (64056e7d, engine 0.1.94, MIT). Dated; not kept current.
The first of the changes below, the raw logits for the drafter's selector, is built since
([measured](#built-the-raw-logits)); everything else here is Ares before it.
A number marked *estimate* is arithmetic; nothing here ran on a Blackwell card.

## The report

RTX 5060 Ti 16 GB (12.0), an IQ3_XXS file, single short runs; the options are not known.

| | Strata | Ares |
| --- | --- | --- |
| writing, one chat, tok/s | 72 to 105 (62 to 82 in a second round) | 70 to 84 |
| writing after a long prompt | 61 | 46 to 50 |
| reading a prompt | about 2600 | about 930 |
| writing, each of 2 / 3 / 4 chats | 25 / 24 / 22 | 77 / 53 / 39 |
| four short chats (1.5K, 400 tokens each) done in | 23 s | 19 s |
| four long chats (11K) done in | 61 s | 73 s |

## In short

- **Writing: a fault of ours, and it showed on our cards. It is fixed.** Ares put the model's logit
  scale and soft cap on the logits that the drafter's selector adds its own scores to. This drafter's
  file asks for neither, and it drafts better without them. With UD-Q4_K_XL on a tensor split over both
  cards and named shares: +6 to +53 % by text, writing the same texts; other setups are
  [below](#built-the-raw-logits). In the trial Ares was then ahead of Strata in five of the six.
- **Reading: the gap does not show on our cards.** On the 4070 alone the engines are level by
  default, and on both cards Ares is ahead. On Blackwell cards Strata rounds weights and activations
  to NVFP4, which only they multiply (406 TOPS against 203 for int8 and 103 for f16 on the 5060 Ti).
- **What Ares can take on every card** is Strata's order of work: unpack a weight matrix once a step
  into a dense panel, multiply it plainly, and do that in steps of 1024 to 2048 rows. Wide steps
  alone gain nothing (measured).
- **Four long chats:** `--generation-floor` 20 costs 27 % of the time on the 4070.

## Settings

- **Files:** `Muse-Glimmer-1.5-30B-UD-IQ2_XXS.gguf` on the 4070 alone (a mix of IQ3_S, IQ3_XXS, IQ2_S
  and others), `UD-Q4_K_XL` on both cards, `dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf`.
- **Ares:** `ares --model <file> --ram 6G --context 32768 --parallel 1 --kv q8 --devices 0 --drafters none`;
  both cards `--devices 0,1 --split tensor --drafters <dflash file>`, with the library for peer access.
- **Strata:** `strata-glimmer --model <file> --gpus 1|2 --ctx 32768 --kv q8_0 --suffix 0 --serve-stdio`,
  with `--draft <dflash file>` where it drafts. Without `--suffix 0` it was slower in three of four texts.
- **Requests:** the same token ids to both engines, greedy, end of text ignored, no prompt cache;
  prompts of Rust source and of English prose, 192 tokens written.
- **Kind of run:** "exclusive" had the machine alone, in the order A B B A or A B C C B A. "Shared"
  runs had builds beside them; one value is one run.
- Scripts, logs and notes: `/var/tmp/ares-glimspeed` (not in the repository).

## Reading

RTX 4070 alone, UD-IQ2_XXS, tok/s (exclusive, load 1.0 to 2.5; the columns for wide steps shared):

| Prompt | Ares | Ares, `-ub 2048` | Strata (its choice: 256 rows) | Strata, 2048 rows |
| --- | --- | --- | --- | --- |
| 2K | 1196, 1193 | 1204 | 1234, 1234 | 1740 |
| 8K | 1163, 1162 | 1170 | 1196, 1196 | 1716 |
| 27K | 1107, 1108 | 1115 | 1117, 1117 | 1593 |
| VRAM, MiB | 10390 | 11032 | 11108 | 11286 |

Both cards, UD-Q4_K_XL (exclusive, load 1.0 to 4.1; `-ub 2048` and the shares shared):

| Prompt | Ares, tensor split | `-ub 2048` | `--shares 0.68,0.32` | Strata, layer split |
| --- | --- | --- | --- | --- |
| 2K | 1267, 1252 | 1287 | 1503 | 764, 764 |
| 8K | 1223, 1213 | 1244 | 1468 | 954, 953 |
| 27K | 1153, 1145 | 1179 | 1383 | 972, 971 |

The shares by default follow the memory rate, so the 4070 idles about 40 % of a prompt step.
`0.68,0.32` costs 6 % of undrafted decode (37.4 against 39.6 tok/s).

**The arithmetic.** A prompt token multiplies 25.16 G weights, 50.3 G operations without the head. So
930 tok/s are 47 TOPS over the whole step and 2600 are 131.

- Strata's planner, compiled for a 16 GB card of class 12.0 and a file of this size, takes steps of
  256 rows in every case tried (contexts of 32K and 128K, 14 to 15.5 GiB free, with and without the
  drafter); 1024 only for a smaller file without a drafter.
- Such a step takes 98 ms at 2600 tok/s. Its products alone take 63 ms at the int8 peak and 32 at
  NVFP4's, and one unpacking of all weights took 61 ms on the 4070. So only NVFP4 fits (*estimate*).
- Strata's commit 81d0a6b5b gives NVFP4 +38 to +55 % over its MXFP8 on 16 GB Blackwell cards (their
  number). Without NVFP4 it would read about 1700 to 1900: about half of the gap is not the format.

**Where a prompt goes**, RTX 4070, ms per 512 rows, mean over 27K (nsys):

| | Ares | Strata, 256 rows | Strata, 2048 rows (one early step) |
| --- | ---: | ---: | ---: |
| weights: products | 376 with the unpacking | 258 | 217 |
| weights: unpacking | in the product | 122 | 15 |
| attention | 50 | 53 | 8 |
| norms, gates, conversions | 32 | 31 | 49 |

Ares unpacks again for each tile of activations, so a wider step saves it nothing.

**What a dense panel reaches.** Scratch kernels on matrices of this model: unpack to int8 with a scale
per 256 values, then a product with exact integer sums between (shared). TOPS:

| | RTX 4070 | RTX 3060 |
| --- | --- | --- |
| Ares's prompt kernels today, unpacking included | 69 to 72 | about 33 |
| int8 panel, product alone, 512 to 2048 rows, two kernels tried | 61 to 107 | 41 to 49 |
| the second kernel without the scales between | 83 to 116 | 51 to 53 |
| cuBLASLt, f16 with f16 sums | 95 to 122 | 30 to 50 |
| cuBLASLt, FP8 e4m3 | 105 to 129 | none |
| cuBLASLt, int8 with s32 sums | 122 to 243 | 63 to 102 |

- **An f16 panel is as fast as the int8 panel that could be shown here**, and it keeps today's most
  exact capped path (0.05 % rms). The card allows int8 twice that rate; both scratch kernels missed it
  even without scales, so 130 to 150 TOPS stay unproven.
- **The unpacking has to be fast too.** The scratch one, a value at a time, made 80 G weights/s on the
  4070 and eats the gain; Strata's made about 410. The estimates below take Strata's rate.
- **FP8 on class 8.9 is no gain over f16 sums**, and it rounds more: KL 4.2e-3 against Strata's own bf16
  over 960 tokens (22 other best tokens); another step size alone gives 0.7e-3 (10).
- **NVFP4 on both sides** gave 13 % rms error a product in a simulation (int8 today 0.5 to 0.9 %, a
  scale per 256 values 1.0 to 1.9 %, FP8 and MXFP8 3.7 %). Its KL is not known.

## Writing

**Cause.** `dflash_pass` (`crates/model/src/dense/part/dflash.rs`) called `transform_logits` on the draft
head's logits: times 0.196, then a soft cap at 20. The selector adds its learned scores to them, so the
head weighed about a fifth of what it does in Strata and llama.cpp. Strata (`glimmer_model.hpp`, `dflash.logit_scale` and
`dflash.final_logit_softcapping`, by default 1 and none) and llama.cpp (50283ac, `src/models/dflash.cpp`,
`build_logits`) apply a scale or cap only when the drafter's own file names one; this file names none,
and Ares refuses a drafter that does. Models without a logit scale (Qwen3.8-27B) are not touched, and
the mixtures' DFlash pass and the MTP blocks read plain logits already.

### The trial, against Strata

The two builds of this section are one binary with a switch.

Tok/s, tensor split, UD-Q4_K_XL, windows of 8 rows (Ares shared, A B B A, load 2.3 to 3.2; Strata
shared, one or two runs):

| Text | Ares, main | Ares, raw logits | Mean | Strata |
| --- | --- | --- | ---: | --- |
| code at 1K | 88.2, 76.6 | 131.8, 110.0 | +47 % | 105.8, 105.9 |
| prose at 1K | 130.0, 126.7 | 137.5, 130.3 | +4 % | 112.9, 113.0 |
| code at 8K | 69.7, 72.3 | 109.7, 107.3 | +53 % | 84.4 |
| prose at 8K | 105.7, 104.1 | 142.2, 146.1 | +37 % | 122.4 |
| code at 27K | 119.1, 123.1 | 139.4, 137.2 | +14 % | 186.3 |
| prose at 27K | 66.6, 38.5 | 98.4, 53.8 | +45 % | 40.4 |

- **The texts part at near ties**, between two runs of one build too (prose at 27K after 48 characters),
  so a single number moves with its text. The prose at 8K was the same text in all four runs.
- **On a layer split** with windows of 16 the same change gave 52 to 91, 87 to 95, 45 to 79 and 69 to
  100 tok/s (code and prose at 1K, code and prose at 8K; one run each).

**An i-quant file.** UD-IQ2_XXS on both cards, one shared run each, tok/s:

| Text | Ares, main | raw logits | raw, `--window 16` | Strata |
| --- | ---: | ---: | ---: | ---: |
| code at 1K | 76.0 | 91.6 | 99.5 | 83.3 |
| prose at 1K | 83.9 | 63.9 | 90.2 | 60.3 |
| code at 8K | 59.5 | 85.8 | 93.3 | 70.0 |
| prose at 8K | 89.4 | 108.6 | 120.7 | 145.1 |

**The prose at 1K is slower with raw logits because it is another text.** The two replies part after 343
characters. From there main's run repeats one list item to the end, which any drafter guesses (121 of 146
drafts right); the other run writes new prose (103 of 222). The prose at 8K is the only one of the four
with the same text in both runs: +21 %. On the 4070 alone the same file later gave +41 and +31 % with the
same texts ([below](#built-the-raw-logits)). An A B B A of this file on both cards was not run.

The price of a step by its rows, as the load measures it, ms (tensor split):

| Rows | 1 | 4 | 8 | 16 |
| --- | ---: | ---: | ---: | ---: |
| UD-Q4_K_XL (device layout) | 24.2 | 26.1 | 28.5 | 37 |
| UD-IQ2_XXS (file's layout) | 21.2 | 28.5 | 42.1 | 82 |

On the i-quants a window costs what several steps cost, so Ares drafts 3 to 5 tokens there. Strata's
kernels for them read the weights once for 16 rows (its round of 16 took 66 ms with both cards in turn).

### Built: the raw logits

The branch against its base (bb8cb149), 192 tokens a text, greedy, windows of 8, K and V in q8, shared
runs with builds beside them (load 6 to 21). A share is the drafts accepted of those offered.

**Both cards, tensor split, UD-Q4_K_XL**, A B B A with `--shares 0.58,0.42`, so that the loads share the
work alike. All four runs wrote the same tokens (the same hash) in five of the six texts. In the prose at
1K the second run of the new build parted from the other three. Its load had put 44 matrices of the 3060
in the file's layout, by its own timing, and the other three none; how close the call was there was not
measured. Tok/s:

| Text | Before | After | Mean | Drafts right, before | After |
| --- | --- | --- | ---: | ---: | ---: |
| code at 1K | 76.8, 77.9 | 108.7, 107.6 | +40 % | 31 % | 58 % |
| prose at 1K | 126.2, 129.3 | 138.5, 132.1 | +6 % | 58 % | 66 % |
| code at 8K | 73.6, 70.9 | 107.3, 99.3 | +43 % | 30 % | 60 % |
| prose at 8K | 105.0, 103.4 | 145.8, 136.3 | +35 % | 50 % | 73 % |
| code at 27K | 117.7, 122.9 | 138.6, 136.0 | +14 % | 62 % | 71 % |
| prose at 27K | 61.7, 66.4 | 98.8, 96.9 | +53 % | 32 % | 54 % |

With the shares a load measures (0.577 to 0.583) the same A B B A gave +26, +19, +46, +21, +9 and +17 %;
the texts part there from load to load.

**Elsewhere**, one run each, tok/s before and after:

| | code at 1K | prose at 1K | code at 8K | prose at 8K |
| --- | --- | --- | --- | --- |
| Vulkan, both cards by layers, Q4_K_XL | 39.8, 51.7 | 58.5, 70.1 | 36.0, 59.4 | 40.9, 59.7 |
| CUDA, both cards by layers, Q4_K_XL | 45.6, 85.1 | 77.6, 84.1 | 46.3, 73.1 | 67.6, 87.6 |
| CUDA, the 4070 alone, UD-IQ2_XXS, context 4K | 70.1, 99.0 | 47.4, 62.2 | | |

On Vulkan and on the one card both builds wrote the same tokens in every text. On the one card the drafter
was the Q2 copy that Ares writes itself: the Q4_K_M file does not fit beside the model there.

**Four requests at once** (tensor split, `--parallel 4 --context 65536`, A B B A, all sent together):

| Prompts | All done, before, s | After, s | Drafts right, before | After |
| --- | --- | --- | ---: | ---: |
| code and prose at 1K and 8K | 21.2, 21.7 | 20.6, 20.0 | 43 % | 66 % |
| code and prose at 2K and 1K | 10.3, 10.6 | 9.3, 9.1 | 47 % | 71 % |

That is 5 and 12 % sooner. Most of the time reads the prompts. The two prompts of 1K were in both rounds, so the n-gram drafter
knew their replies in the second.

**The text stays the model's.** With the change, the drafted reply was the undrafted reply of the same
load in all six texts. In one text asked with `logprobs`, drafted and undrafted, all 192 were the same to
the bit, in either build.

**Between loads the texts part**, before the change as after it, and not only at near ties. At token 61 of
the prose at 8K, undrafted, one load of the new build prefers "4" over "0" by 0.65 nats and another "0"
over "4" by 0.53: a swing of 1.2 nats. The shares measured were 0.577 and 0.581, and the second load had
one matrix of the 4070 in the file's layout, the first none. Main's load with 0.581 and the same layouts as
the second prefers "0" by 0.26. So it comes with the load, not with the drafts or this change; which of the
two differences does it, and why by so much, was not looked into.

The probability a draft is weighed by is its share of the selector's softmax, now without the scale too;
the server corrects it by what it accepts, as before.

VRAM is unchanged, and so are load times: both cards 19 to 27 s in both builds, but for two loads of the
new build beside builds, 35.5 s on CUDA and 36.5 s on Vulkan. Main's load on the one card took 153 s,
because it was the first there and wrote the smaller copies of the drafter.

## Four chats at once

RTX 4070 alone, UD-IQ2_XXS, no drafts, four prompts of about 8K and 400 tokens each, `--parallel 4
--context 65536`; one shared run each, load 4 to 18 (the default ran at 18):

| `--generation-floor` | all done, s | mean of the four, s | first one done, s |
| --- | ---: | ---: | ---: |
| 20 (the default then) | 57.9 | 47.4 | 32.4 |
| 10 | 47.2 | 43.7 | 40.0 |
| 5 | 43.7 | 42.3 | 40.7 |
| 0 | 42.4 | 41.8 | 41.1 |
| Strata, `--bench-batch 4` | 87.4 | | |

Only the chat that writes first ends later by a lower floor; with 0 the chats that write get one token a
prompt step (0.43 s here) while others read. Strata refuses several requests on two cards.

### The default becomes 15, 2026-12-25

Four chats of 8K (400 tokens each) sent together, and a chat of 27K beside one that writes. Main at
d936a8f0, one server a row, one shared run each (load 14 to 22). Glimmer UD-IQ2_XXS on the RTX 4070 alone
without drafts; Qwen3.8-27B UD-Q4_K_S on both cards with its MTP block:

| Model | Floor | Four chats, all done, s | Writing beside them, tok/s | 27K read, s | Writing beside it, tok/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Glimmer | 20 | 58.8 | 17.9 | 47.6 | 18.0 |
| | 15 | 53.5 | 14.8 | 39.4 | 14.8 |
| | 10 | 47.6 | 9.8 | 31.7 | 9.9 |
| 27B | 20 | 39.5 | 16.9 | 36.8 | 19.6 |
| | 15 | 39.5 | 13.2 | 31.1 | 15.8 |
| | 10 | 38.0 | 8.0 | (not run to the end) | |

The longest pause of a reply is a prompt step, 0.44 to 0.51 s, whatever the floor. Four agents on the
35B took about 5 % less time at 10 than at 20 in shared runs that spread as much; 15 was not run there.
The owner chose 15: it takes half of the gain, and replies stay readable while prompts are read.

## What would close it

Ordered by gain over size and risk. Expected numbers are estimates from the tables above.

| | Change | Files | Expected | Output |
| --- | --- | --- | --- | --- |
| 1 | raw logits for the selector: **built** | `model/src/dense/part/dflash.rs` | Glimmer +6 to +53 % drafted (measured: Q4_K_XL, both cards, named shares); the 27B none | the model's own, drafts are verified |
| 2 | a lower `--generation-floor` by default: **15 since 2026-12-25** | `runtime/src/config.rs`, `server/src/options.rs` | four long chats 19 % (10) to 25 % (5) sooner, any model | none |
| 3 | tensor-core kernels for windows on i-quants (Strata's `k_tc16_iq3_wide` and its kin) | `cuda/kernels/`, `cuda/src/kernels/layout.rs`, `types.rs` | about +25 to +35 % drafted on i-quant files, the 27B's too | same int8 activations; ties |
| 4 | an f16 panel, unpacked once, with steps of 1024 to 2048 rows | `cuda/kernels/mm*.cuh`, `cuda/src/kernels/paths.rs`, `model/src/dense/part.rs` | prompts: 4070 1107 to about 1400, both cards 1150 to about 1340, 5060 Ti 930 to about 1160; the 27B by the same share | f16 types as today, int8 types closer to exact |
| 5 | MXFP8 or NVFP4 panels on 12.0 | the same, and the FP4 kernels | 5060 Ti about 1700 or 2200 | rounds more: a KL check and a decision |

- **Item 4 costs VRAM:** `-ub 1024` took 218 MiB more on the 4070, `-ub 2048` 652 MiB.
- **An int8 panel** in item 4 pays only with a kernel near cuBLASLt's rate (then about 2100 on the 4070).
- **Smaller:** `--window 16` for i-quant files (+9 to +41 %, one run each; level on Q4_K); drafts from
  the whole vocabulary on a tensor split (today 117K of 202K tokens); fused norms (norms, gates and
  conversions are 7 % of a prompt step).

## Not measured

- Anything on class 12.0 and any IQ3_XXS file, so also what item 1 gives the tester.
- Item 1 on an i-quant file over both cards in alternating runs.
- Why one token's logits move by 1.2 nats between two loads of one file.
- The KL of an int8 panel and of NVFP4 prompts.
