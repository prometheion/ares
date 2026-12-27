# Experiments: Muse Glimmer against Strata

Why a tester saw Strata read Muse Glimmer 1.5 30B 2.8 times as fast as Ares and write it faster
after a long prompt. Measured on 2026-12-25 on the RTX 4070 and the RTX 3060, and read in both
sources. Ares bb8cb149, Strata v0.2.42 (64056e7d, engine 0.1.94, MIT). Dated; not kept current.
Two of the changes below are built since: the raw logits for the drafter's selector
([measured](#built-the-raw-logits)) and prompts whose weights are decoded once a step
([measured](#built-weights-decoded-once-a-step)); everything else here is Ares before them.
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
  alone gain nothing (measured). It is built, in another form, and pays for i-quant files.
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

**The cuBLASLt rows are too high for real weights.** They were measured on matrices of zeros, where the
card draws less power and clocks higher. On the values of this model f16 with f16 sums makes 81 to 88
TOPS on the 4070, at its power limit, and 30 to 41 on the 3060. What follows from them for an f16 panel is
[corrected below](#built-weights-decoded-once-a-step).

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
same texts, and an A B B A on both cards +21 to +45 % ([below](#built-the-raw-logits)).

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

**The i-quant file on both cards**, UD-IQ2_XXS, tensor split, `--shares 0.58,0.42`, A B B A (shared, load
19 to 22), tok/s:

| Text | Before | After | Mean |
| --- | --- | --- | ---: |
| code at 1K | 73.6, 72.0 | 85.7, 90.3 | +21 % |
| prose at 1K | 62.7, 48.4 | 79.6, 76.9 | +41 % |
| code at 8K | 62.2, 54.7 | 86.9, 82.4 | +45 % |
| prose at 8K | 98.8, 89.0 | 115.4, 116.7 | +24 % |

All four runs wrote the same tokens in three of the texts. The code at 1K parted in the first run of the new
build, whose load had put 63 more matrices of the 4070 in the file's layout than the other three.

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

**Between loads the texts part**, before the change as after it. At token 61 of the prose at 8K, undrafted,
one load prefers "4" over "0" by 0.65 nats and another "0" over "4" by 0.53. That is rounding, most of it
that of K and V in q8, at a place where the model itself magnifies any difference:
[below](#why-two-loads-part).

The probability a draft is weighed by is its share of the selector's softmax, now without the scale too;
the server corrects it by what it accepts, as before.

VRAM is unchanged, and so are load times: both cards 19 to 27 s in both builds, but for two loads of the
new build beside builds, 35.5 s on CUDA and 36.5 s on Vulkan. Main's load on the one card took 153 s,
because it was the first there and wrote the smaller copies of the drafter.

## Why two loads part

Measured on 2026-12-25 on d936a8f0: UD-Q4_K_XL, both cards, tensor split, greedy tokens forced, so that every
case reads the same rows. A load measures its shares (0.577 to 0.583 here) and the layout of each weight
matrix, so two loads round differently. The question was whether one of the paths computes something wrong.

**None does. It is rounding, and most of it is K and V in q8.** Over the prompts the default loses
a sixth of what llama.cpp's CPU build loses on the same file.

**How it was measured.** Each case is one load with its shares, layouts and formats named (a scratch copy named the
layout of the output head alone). The texts: code and prose at 8K, read in steps of 256 rows with every row's
logits, then the 192 tokens of the reply the page's first load wrote, one row a step. The reference is the
exact path: f16 products with f32 sums, f32 between the cards, K and V in f16. KL is over the reference's 20
best tokens and the rest. The *swing* is how far the distance between two tokens' logits moves, over the tokens
the reference gives more than 1 %.

**The reference is right.** Over all 1024 rows of the code at 1K its mean KL against the CPU reference (f64 sums)
is 4.6e-6, the largest swing 0.22. That run ends before the window of 2048 cells does, so the first 6 blocks were
also compared over 3584 rows of the prose, one row a step from row 1024 on. The residual of the exact path is 0.3e-3
to 0.8e-3 of its length from the CPU reference's (medians after each block) before row 2048, and the same after it.
With q8 the device is 1.5e-3 to 4.1e-3 away, and the CPU reference with K and V put through the q8 of `ares-quant`
1.5e-3 to 4.1e-3, again on both sides. So the window and its ring are read right, in both formats. llama.cpp's
distance does not grow with the position either.

**But it is not exact at every row.** All blocks were compared with the CPU reference over the first 1616 rows of
the prose at 8K:

| Against the CPU reference | mean KL, rows 0 to 1456 | rows 1457 to 1615 | swing at row 1457 | at row 1604 |
| --- | ---: | ---: | ---: | ---: |
| exact, shares 0.580 (the reference of the tables here) | 2.7e-6 | 9.9e-4 | 1.42 | 1.55 |
| exact, shares 0.577 | 2.8e-6 | 1.1e-3 | 1.55 | 1.54 |
| exact, split by layers | 2.7e-6 | 3.9e-4 | 1.03 | 0.14 |
| fast products, K and V in f16 | 3.5e-6 | 3.9e-4 | 1.04 | 0.18 |
| the default, shares 0.580 | 1.1e-4 | 1.0e-3 | 1.46 | 0.06 |
| the default, shares 0.577 | 1.1e-4 | 8.6e-4 | 1.20 | 0.14 |
| llama.cpp, K and V in f16 | 1.3e-3 | 2.0e-3 | 1.31 | 1.62 |

Row 1457 magnifies like token 61, and the rows after it read its K and V. Read one row a step from row 1424 on, two
loads with exact products and shares of 0.580 and 0.577 have residuals 0.3e-3 of their length apart after 12
blocks, 0.8e-3 after 16, 51e-3 after 20, 340e-3 after 24 and more than their length after 28. The case with shares
of 0.50 then gives the CPU reference's five best tokens at row 1457 to 0.06 nats, and all three give its row 1604
to 0.1 nats. So no path keeps to one side: which one is near the CPU at such a row changes with the shares and the
step's width. For the table below that means that differences under about 4e-5 say nothing, and that a row over
1 nat can be the reference's own: row 1604 counts against every default case, though each of them is 0.1 to
0.5 nats from the CPU there.

| Against the exact path, 8K | mean KL, prompt (16384 rows) | mean KL, reply (384 rows) | swing, 99 % of the prompt's rows below | rows of all 16768 that swing over 1 nat |
| --- | ---: | ---: | ---: | ---: |
| exact, other shares (0.577) | 1.1e-5 | 1.4e-5 | 0.07 | 0 |
| exact, shares 0.50 | 5.9e-6 | 1.5e-5 | 0.05 | 0 |
| exact, split by layers | 3.8e-5 | 2.0e-5 | 0.12 | 2 |
| fast products, K and V in f16 | 4.6e-5 | 4.7e-5 | 0.14 | 2 |
| the same, V in q8 | 7.8e-5 | 1.8e-4 | 0.18 | 4 |
| the same, K in q8 | 2.1e-4 | 2.8e-4 | 0.28 | 8 |
| exact products, K and V in q8 | 2.3e-4 | 2.4e-4 | 0.31 | 11 |
| **the default formats**, shares 0.580 | 1.9e-4 | 2.6e-4 | 0.28 | 3 |
| shares 0.577 | 1.8e-4 | 5.5e-4 | 0.29 | 4 |
| shares 0.581 | 1.9e-4 | 2.6e-4 | 0.28 | 4 |
| shares 0.50 | 2.3e-4 | 4.8e-4 | 0.30 | 12 |
| shares 0.64 | 2.3e-4 | 3.1e-4 | 0.29 | 6 |
| split by layers | 2.0e-4 | 3.5e-4 | 0.27 | 4 |
| shares 0.580, the head in the file's layout | 1.9e-4 | 2.6e-4 | 0.28 | 3 |
| shares 0.580, every matrix in the file's layout | 1.9e-4 | 6.0e-4 | 0.28 | 4 |
| llama.cpp 50283ac, CPU, K and V in f16 | 1.2e-3 | 2.1e-3 | 0.56 | 11 |

Every default case has its matrices in the device layout unless it says otherwise. The largest single swing on a
prompt's row is 1.6 to 2.1 nats by default, 1.7 with exact products split by layers, 5.7 with K alone in q8 and
4.3 in llama.cpp. The swing of the median row is 0.04 nats by default and 0.13 in llama.cpp. Of the 16384 picks of
the prompt, 80 to 88 differ from the exact path's with the shares of the three loads, at most 4 of them by more
than 0.25 nats; in llama.cpp 306 and 16.

- **The one matrix in the other layout was the 4070's part of the output head** (419 MiB). It does nothing: with
  the head in either layout the reply's logits are the same to a mean KL of 1.6e-6, and token 61 the same to
  0.01 nats.
- **The shares do it, but not by an error of theirs.** With exact products and f16 K and V, 0.577 and 0.580
  agree at token 61 to 0.04 nats. With q8 the two loads differ as much from each other (2.1e-4) as each does
  from the reference: their q8 errors have the same size and little in common.
- **Nor is it an error that grows with the share.** At 0.50 and 0.64, far from what a load measures, q8 loses about
  as much, and as much split by layers, where nothing is summed between the cards.
- **How that comes about.** The residuals of the two loads are the same bits after 2 blocks. They differ by 9e-8 of
  their length after 3 blocks, by 2e-3 after 8 and by 4e-3 to 5e-3 after 16, which is q8's own error at that
  depth. A value of K that falls to the next code changes by a whole step, and that moves values of the later
  blocks to other codes.
- **q8 is computed right.** Over the first 12 blocks the CPU reference with its K and V put through the q8 of
  `ares-quant` moves the residual by 1.4e-3 to 4.7e-3, the device with q8 by 1.5e-3 to 4.9e-3. After the first
  block the two are 0.7e-3 apart: they mostly round the same way.
- **Every matrix in the file's layout** doubles the error of a decode step's residual (2.3e-2 after the last block
  against 1.1e-2), because steps of up to 8 rows read 8-bit activations there. The prompts' logits are the
  same bits in both layouts for this file.

**With depth** the residual's error grows slowly and in no single block (medians of 54 rows, 48 of them at 1K,
one row a step, in thousandths of its length):

| After so many blocks | 1 | 4 | 12 | 24 | 36 | 52 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| fast products, K and V in f16 | 0.35 | 0.38 | 0.49 | 0.70 | 1.03 | 1.23 |
| the default | 1.66 | 3.22 | 5.24 | 6.78 | 9.57 | 11.32 |
| every matrix in the file's layout | 4.17 | 8.56 | 10.70 | 13.79 | 18.81 | 23.12 |

**Token 61 is one of the rare rows that magnify.** The model picks a digit out of six that it gives 0.29, 0.19,
0.17, 0.10, 0.08 and 0.05. The error of its row, in the same unit:

| After so many blocks | 8 | 16 | 24 | 36 | 48 | 52 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| exact, shares 0.577 | 0.20 | 0.40 | 1.5 | 12 | 8.8 | 7.2 |
| fast products, K and V in f16 | 0.47 | 0.57 | 6.4 | 39 | 37 | 17 |
| the default, shares 0.580 | 3.8 | 6.7 | 36 | 248 | 382 | 183 |
| the default, shares 0.577 | 3.3 | 8.8 | 21 | 87 | 90 | 89 |

In every path the row's error grows 10 to 65 times between 16 and 48 blocks; by default a common row's doubles
there. So the model does it, and it does it to the smallest rounding too. The exact path prefers "0" by 0.40 nats,
llama.cpp by 0.37, f16 K and V by 0.40, the default with 0.580 by 0.57, with 0.581 by 0.51, with 0.64 by 0.61 and split by
layers by 0.38; the default with 0.577 prefers "4" by 0.92 and with 0.50 by 0.80. The logit scale is not the cause: it divides an error by five, and the soft cap
shrinks it further. But the logits are large before it (a row's best is 170 in the median), so an error of 1 %
in the last residual is still some hundredths of a nat behind both.

**The 27B** (Qwen3.8-27B UD-Q4_K_S, the same texts in its own tokens, shares 0.625 and 0.375) rounds a sixth as much
with q8, because one block in four attends and the others keep no K and V:

| Against its exact path, 8K | mean KL, prompt | mean KL, reply | rows over 1 nat |
| --- | ---: | ---: | ---: |
| fast products, K and V in f16 | 1.3e-5 | 1.3e-5 | 0 |
| the default formats, every matrix that can in the device layout | 3.0e-5 | 3.5e-5 | 0 |
| shares 0.620 | 3.2e-5 | 3.9e-5 | 0 |
| the head in the file's layout | 6.4e-5 | 6.2e-5 | 0 |
| layouts as a load measures them | 4.2e-5 | 5.0e-5 | 1 |
| every matrix in the file's layout | 3.2e-4 | 3.7e-4 | 3 |

**For a comparison of texts** name the shares: two loads with the same shares and layouts gave the same bits. The
layouts can still differ by a load's timing ([`merge-bits.md`](merge-bits.md), "From one load to the next").

Kind of run: shared, load 2 to 20, which moves no number here. Tools and raw logits: `/var/tmp/ares-loadnats` (not
in the repository).

## Built: weights decoded once a step

Item 4, built on 2026-12-25 in another form than an f16 panel, with the wide steps it asks for. How it works:
[the gang kernels](../architecture/kernels.md#gang-kernels) and [the widest
step](../architecture/overview.md). Raw data: `/var/tmp/ares-panels` (not in the repository).

**The f16 panel does not pay.** On the weights of this model cuBLASLt with f16 sums makes 81 to 88 TOPS on the
4070, and today's kernels with their decoding make 70 to 87. A panel unpacked first (460 to 480 G weights a
second in slices of 16 MB that stay in L2, 120 on the 3060) and then multiplied by cuBLASLt, against today's
kernels on the 4070:

| | 512 rows | 1024 rows |
| --- | ---: | ---: |
| Q4_K (device layout) | -21 % | -13 % |
| i-quants | -7 to +8 % | 0 to +20 % |

**Decoding once with today's arithmetic does,** for the types with a codebook. Whole passes over the weight
matrices of a file in scratch code, products alone, against today's kernels at the same rows:

| File, card | 256 rows | 512 | 768 | 1024 | 2048 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Glimmer UD-IQ2_XXS, RTX 4070 | 0 | +7 % | +17 % | +24 % | +23 % |
| the same shapes with random bytes, RTX 5060 Ti | 0 | +7 % | +17 % | +22 % | +19 % |
| the same file, 0.42 of the rows, RTX 3060 | 0 | +7 % | +10 % | +11 % | +11 % |
| 27B UD-IQ2_XXS, RTX 4070 | 0 | +1 % | +5 % | +7 % | +11 % |
| the same, RTX 5060 Ti | 0 | +1 % | +5 % | +10 % | +13 % |
| 27B UD-Q4_K_S, RTX 4070 and 3060 | 0 | +1 % | +2 % | +2 % | +2 % |

IQ3_S and IQ3_XXS gain most (74 to 98 TOPS at 1024 rows on the 4070), IQ2_XXS and IQ1_S least, and types with
a device layout nothing: they decode in registers.

**On two cards a wide step pays for every file,** by the groups it is cut into and not by the kernels. Shared
runs, prompts of 8192 tokens, tok/s by the rows of a step and of a group:

| Muse Glimmer on both cards | 512, 256 (before) | 1024, 256 | 1024, 512 |
| --- | ---: | ---: | ---: |
| UD-Q4_K_XL, tensor | 1285 | 1308 | **1398** |
| UD-Q4_K_XL, layer | 1135 | **1323** | 1191 |
| UD-IQ2_XXS, tensor | 1083 | 1098 | **1240** |
| UD-IQ2_XXS, layer | 1017 | **1208** | 1168 |

**In the server.** Exclusive runs of 2026-12-25 (load 1.0 to 2.3), old and new build in the order A B B A, no
drafts, `--parallel 4`, K and V in q8, a named `--context` that leaves the room for steps of 1024 rows
(65536 on the one card, 40960 on both); prompts of Rust source, alone, in tok/s:

| RTX 4070 alone, against 749c735c | Before | After | |
| --- | --- | --- | ---: |
| Glimmer UD-IQ2_XXS, 2K | 1188, 1193 | 1415, 1415 | +19 % |
| 8K | 1158, 1162 | 1370, 1370 | +18 % |
| 27K | 1105, 1109 | 1293, 1293 | +17 % |
| four prompts of 8K at once, all done | 29.9, 29.8 s | 26.2, 26.2 s | -12 % |
| 8K beside three replies, read in | 14.0, 14.0 s | 11.9, 11.9 s | -15 % |
| 27B UD-IQ2_XXS, 2K | 1138, 1135 | 1229, 1228 | +8 % |
| 8K | 1161, 1160 | 1281, 1280 | +10 % |
| 27K | 1029, 1027 | 1168, 1168 | +14 % |
| four prompts of 8K at once, all done | 30.2, 30.2 s | 28.4, 28.4 s | -6 % |
| 8K beside three replies, read in | 14.3 s | 13.3, 13.3 s | -7 % |

| Both cards, tensor, shares 0.58 and 0.42, against 4c9d7abc | Before | After | |
| --- | --- | --- | ---: |
| Glimmer UD-Q4_K_XL, 2K | 1262, 1245 | 1376, 1374 | +10 % |
| 8K | 1221, 1206 | 1332, 1330 | +10 % |
| 27K | 1152, 1142 | 1257, 1256 | +10 % |
| four prompts of 8K at once, all done | 28.4, 28.6 s | 26.7, 26.8 s | -6 % |
| 8K beside three replies, read in | 10.5, 10.6 s | 9.7, 9.7 s | -8 % |
| 27B UD-Q4_K_S, 2K | 1245, 1247 | 1316, 1316 | +6 % |
| 8K | 1253, 1256 | 1315, 1315 | +5 % |
| 27K | 1157, 1159 | 1136, 1136 | -2 %, mended below |
| four prompts of 8K at once, all done | 28.3, 28.2 s | 27.6, 27.6 s | -2 % |

Both cards by layers, on 2026-12-26 (shared, load 2 to 9, A B B A, on Vulkan with Glimmer A B B; `--context`
32768 with the 27B and 40960 with Glimmer):

| By layers | Before | After | |
| --- | --- | --- | ---: |
| CUDA, Glimmer UD-Q4_K_XL, 2K | 1130, 1127 | 1315, 1305 | +16 % |
| 8K | 1094, 1090 | 1272, 1263 | +16 % |
| four prompts of 8K at once, all done | 32.4, 32.5 s | 29.7, 30.6 s | -7 % |
| 27K | 1031, 1027 | 1195, 1191 | +16 % |
| 8K beside three replies, read in | 15.0, 15.2 s | 13.9, 13.9 s | -8 % |
| CUDA, 27B UD-Q4_K_S, 8K | 1188, 1183 | 1394, 1389 | +17 % |
| four prompts of 8K at once, all done | 30.7, 30.3 s | 27.4, 27.7 s | -10 % |
| 27K | 1080, 1079 | 1275, 1265 | +18 % |
| 8K beside three replies, read in | 14.8, 14.8 s | 12.8, 13.0 s | -13 % |
| Vulkan, Glimmer UD-Q4_K_XL, 2K | 940 | 1075, 1076 | +14 % |
| 8K | 768 | 839, 839 | +9 % |
| four prompts of 8K at once, all done | 74.7 s | 71.4, 74.4 s | -2 % |
| Vulkan, 27B UD-Q4_K_S, 2K | 945, 944 | 1098, 1095 | +16 % |
| 8K | 713, 713 | 494, 426 | **-35 %** |

So splits take wide steps on CUDA alone. Why Vulkan's lose behind the first 2K cells was not looked into; four
prompts at once take it 75 s in either build where one after the other would take 43.

Decode is not touched: 300 tokens behind 2K and 8K gave 48.5 and 46.3 tok/s with the 27B and 35.3
with Glimmer in both builds (shared).

**The 27B's long prompt on two cards was slower at first,** and showed a fault that was there before. The rows
of a prompt go to the attention in tiles, which were full ones and a rest: 512 rows of the 27B's 6 query heads
were 24 tiles of 21 rows and one of 8, and the 8 rows went to a decode kernel, a launch of a few blocks over
the whole context. Groups of 256 rows had no such rest, groups of 512 and steps of 512 on one card did. The
tiles are now as equal as they can be. Prompts of 27 000 tokens, shared (load 6 to 10), tok/s:

| 27B | Before | Tiles equal, 512 rows | and 1024 rows |
| --- | ---: | ---: | ---: |
| UD-Q4_K_S, both cards, tensor | 1176 | 1170 | 1240 |
| UD-IQ2_XXS, RTX 4070 | 1041 | 1106 | 1185 |

As built, on 2026-12-26 (shared, load 8 to 14, A B B A), the 27B UD-Q4_K_S over both cards by tensor: 8K 1268, 1258
to 1347, 1352 tok/s, 27K 1167, 1159 to 1229, 1228, four prompts of 8K 28.1, 28.3 to 27.7, 27.4 s. Glimmer on the
4070 reads 2K, 8K and 27K at 1413, 1366 and 1291 tok/s as in the exclusive table, and four prompts of 8K in
25.8 s.

The attention of 512 rows took 91 ms before that and 56 after on the 3060, 89 and 60 on the 4070 alone. The
exclusive tables above are from before it.

**The output.** The products give the bits they gave: before the tiles of the attention were made equal, the
logits of both files were those of the old build at the same rows a step, byte for byte (two texts of 8K each,
every row's 20 best tokens and their logits; Glimmer at 512 rows, the 27B at 512 and 1024). What still changes
the last bits is how the rows of a step are cut into the attention's tiles, and that differs with the rows of
the step, as it always did:

| Against the old build in steps of 512 rows | KL, mean | other best token |
| --- | ---: | ---: |
| Glimmer UD-IQ2_XXS, 512 and 1024 rows, as built | the same bytes | 0 of 16384 |
| Glimmer, 896 rows | 3.6e-6 | 4 of 16384 |
| Glimmer, 256 rows, old build | 7.3e-4 | 231 of 16384 |
| 27B UD-IQ2_XXS, 512 rows, as built (equal tiles) | 5.1e-5 | 60 of 17766 |
| 27B, 1024 rows, as built | 4.9e-5 | 65 of 17766 |
| 27B, 256 rows, old build | 7.5e-5 | 66 of 17766 |

The 60 and the 65 are near ties, all of them, and the likelihood of the texts is the same to 1e-4.

### A start without `--context`

Nobody's context is then all that the VRAM holds, 165888 tokens with Glimmer on the 4070, and steps stay at 512
rows. What is left is the kernels' gain at 512 rows and the equal tiles. Four sequences, shared (load 1 to 9),
A B B A, the same context and VRAM in both builds:

| RTX 4070 alone, UD-IQ2_XXS, no `--context` | Before | After | |
| --- | --- | --- | ---: |
| Glimmer, 8K | 1161, 1163 | 1223, 1222 | +5 % |
| 27K | 1107, 1108 | 1162, 1161 | +5 % |
| four prompts of 8K at once, all done | 29.8, 29.9 s | 28.4, 28.4 s | -5 % |
| 27B, 8K | 1161, 1160 | 1191, 1190 | +3 % |
| 27K | 1028, 1028 | 1096, 1096 | +7 % |
| four prompts of 8K at once, all done | 30.1, 30.1 s | 29.4, 29.4 s | -2 % |

The log names the context that leaves the room for wide steps: 132096 tokens with Glimmer. At first a context
nobody named gave way by itself where it lost a smaller share than the products gained. That made its size hang
on a timing near its threshold (17 against 17 to 18 %), gave four sequences more context than two, and did not
even apply at four, the default. It is out again.

**An RTX 3060 alone** needs 1.7 s for 1024 rows of Glimmer and gains 7 % of its products by them, so it stays at
512 rows too (a wide step is planned only where 768 rows fit a second): 8K 521 to 534 tok/s (one shared run each).

**Mixtures** share the equal tiles of the attention. The 35B (IQ3_XXS, RTX 4070, `--ram 8G`), shared, A B B A:
2K 1886, 1791 to 2055, 1945 tok/s, 8K 2161, 2195 to 2230, 2203, 27K 2233, 2223 to 2241, 2244.
Flash-Next (IQ2_XS, both cards, the same RAM): 2K 368, 414 to 385, 400, 8K 560, 574 to 570, 572.

### What it costs

- **VRAM:** the kernels nothing; a step of 1024 rows 248 MiB on the one card with Glimmer and four sequences
  (`nvidia-smi`: 10600 to 10848 MiB; the rings of its sliding layers grow from 52 to 62 MiB a sequence, the rest
  is scratch), and on each card of a split 142 to 236 MiB with Glimmer and 122 to 206 with the 27B, most by
  layers. The plan counts 229 MiB on the one card,
  and the headroom covers the rest. A split reserves it on every card, also on cards so slow that a prompt
  read alone never takes the wide step: only one card checks the time in the plan, and by the weight products alone.
- **RAM:** a checkpoint of the sequence grows with the rings, 52 to 62 MiB with Glimmer, and the engine keeps
  six with four sequences; the staged rows take 1.4 MiB more. Where `--ram` does not leave that, the step stays
  at 512 rows: with `--context 40960 --ram 900M` a first build was refused, by 27 MiB, where the old one ran and this one runs.
- **No context.** A context keeps what it has, named or not, and the step stays at 512 rows where that leaves
  no room. So a start without `--context` gains only what steps of 512 rows give
  ([above](#a-start-without---context)).
- **The load:** the first of a file with such weights measures 0.9 s (Glimmer) to 1.6 s (the 27B) more, and
  any with wide steps the price of a step of 1024 rows, 0.7 s: 4.2 to 5.6 s with Glimmer, 5.7 to 7.5 s with
  the 27B, from the page cache.
- **Replies beside a prompt** stand still for up to 650 ms, the bound there was, where they stood for 440 to
  500: steps of 512 rows were the next below it. The longest gap between two tokens, a step and a round, was
  613 to 662 ms. They write 2 to 7 % fewer tokens a second while the prompt is read, and it is read in 7 to
  15 % less time.
- **A request that comes while one prompt is read alone** waits for the end of a step, now 0.7 s instead of
  0.4 on the 4070, and then shares a step with it. That one was a piece of up to 650 ms, which the long prompt
  filled; it now has only twice the rows the short one needs, in whole tiles. Requests at random times beside a
  prompt of 27K (Glimmer, RTX 4070, `--context 40960`, 2026-12-27, shared, load 7 to 20, two runs of two long
  prompts each, new builds in turn A B A B, the old one after them; milliseconds to the first token):

  | Build | about 34 tokens, mean | range | 27K read in | about 320 tokens, mean (one run) |
  | --- | ---: | ---: | ---: | ---: |
  | before, 512 rows | 757, 715 | 498 to 960 | 24.9 s | 637 |
  | 1024 rows, a full piece | 1051, 1103 | 629 to 1395 | 21.2 s | 1050 |
  | 1024 rows, a piece as small as it needs (as built) | 580, 646 | 174 to 985 | 21.8 s | 1029 |

  So a very short request waits less than before, and the long prompt keeps five sixths of its gain. One of a few
  hundred tokens needs most of a piece and waits about 0.4 s longer than before. An earlier test sent each
  request a fixed time after the last one and gave a doubling: it had locked itself to the rhythm of the steps.
  A step whose price passes a second is cut to as many tiles as fit.
- **An edited earlier turn** computes a little more: a checkpoint at a message boundary may lie up to a step
  before it, so 1024 cells instead of 512.
- **The prompt cache on the drive** has a store for each width with Glimmer, whose checkpoints hold the
  rings: a start that finds less VRAM free and takes 512 rows misses what one with 1024 rows kept.
  `--ubatch-size` fixes the width.

**Not measured:** the tester's IQ3_XXS file; class 12.0 inside the model; cards with f32 sums at full rate
(the kernels are tested there for their bits only on capped cards); more than two devices. **Open leads:**
half of the decoding's time in a gang is unexplained, and halving it would bring 512 rows to about +25 % on
IQ3_S; on the 5060 Ti cuBLASLt's f16 product with a separate unpacking beats the gang's by 20 to 35 % on
IQ2_XXS; IQ4_XS would gain 7 to 21 % in a gang with int8 arithmetic, which rounds about 1 % where its kernels
now round 0.05 %.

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
| | 10 | 38.0 | 8.0 | 29.5 | 9.7 |

The longest pause of a reply is a prompt step, 0.44 to 0.51 s, at each of these floors. Four agents on the
35B took about 5 % less time at 10 than at 20 in shared runs that spread as much; 15 was not run there.
The owner chose 15: on Glimmer it takes half of what 10 gains, on the 27B most of it for the long
prompt and nothing for four chats, and replies stay readable while prompts are read.

## What would close it

Ordered by gain over size and risk. Expected numbers are estimates from the tables above.

| | Change | Files | Expected | Output |
| --- | --- | --- | --- | --- |
| 1 | raw logits for the selector: **built** | `model/src/dense/part/dflash.rs` | Glimmer +6 to +53 % drafted (measured: Q4_K_XL, both cards, named shares); the 27B none | the model's own, drafts are verified |
| 2 | a lower `--generation-floor` by default: **15 since 2026-12-25** | `runtime/src/config.rs`, `server/src/options.rs` | four long chats on Glimmer 19 % (10) to 25 % (5) sooner; measured at 15: Glimmer 9 %, the 27B none | none |
| 3 | tensor-core kernels for windows on i-quants (Strata's `k_tc16_iq3_wide` and its kin) | `cuda/kernels/`, `cuda/src/kernels/layout.rs`, `types.rs` | about +25 to +35 % drafted on i-quant files, the 27B's too | same int8 activations; ties |
| 4 | an f16 panel, unpacked once, with steps of 1024 to 2048 rows: **built otherwise** ([here](#built-weights-decoded-once-a-step)) | `cuda/kernels/mm*.cuh`, `cuda/src/kernels/paths.rs`, `model/src/dense/part.rs` | prompts: 4070 1107 to about 1400, both cards 1150 to about 1340, 5060 Ti 930 to about 1160; the 27B by the same share | f16 types as today, int8 types closer to exact |
| 5 | MXFP8 or NVFP4 panels on 12.0 | the same, and the FP4 kernels | 5060 Ti about 1700 or 2200 | rounds more: a KL check and a decision |

- **Item 4 costs VRAM:** `-ub 1024` took 218 MiB more on the 4070, `-ub 2048` 652 MiB.
- **An int8 panel** in item 4 pays only with a kernel near cuBLASLt's rate (then about 2100 on the 4070).
- **Smaller:** `--window 16` for i-quant files (+9 to +41 %, one run each; level on Q4_K); drafts from
  the whole vocabulary on a tensor split (today 117K of 202K tokens); fused norms (norms, gates and
  conversions are 7 % of a prompt step).

## Not measured

- Anything on class 12.0 and any IQ3_XXS file, so also what item 1 gives the tester.
- The KL of an int8 panel and of NVFP4 prompts.
- All blocks of Glimmer's exact path against the CPU reference past 1616 tokens, the 27B's at all, and the
  rounding on Vulkan.
