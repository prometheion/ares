# Experiments: NVFP4 files

Dated measurements of the NVFP4 files of llama.cpp's converter, whose matrices have scales of their
own (#471), and what the made-up models of the suites are held to. How the scales are applied:
["The factor of an NVFP4 matrix"](../architecture/kernels.md#the-factor-of-an-nvfp4-matrix). Not
kept current.

## Real files against llama.cpp (2026-12-26)

**Machine.** The RTX 5060 Ti of [blackwell.md](blackwell.md) (driver and link as there), CUDA. Files:
Qwen3.8 9B in NVFP4 with a Q4_K head (`Noobito45/Qwen3.8-9B-heretic-uncensored-NVFP4-GGUF`, one scale
a matrix) and Qwen4-35B-A3B with NVFP4 experts and the n-gram table in FP8
(`noctem-alveare/Qwen4-35B-A3B-NVFP4-GGUF`, one scale an expert). Before #471 Ares refused both.

**Method.** The 20 most probable next tokens after 72 prefixes (24 each of an English document, a
Rust file and a German text, 200 to 12 000 characters), from both servers: the KL divergence over the
tokens both name, llama.cpp 2ce91a9 the reference. It shows a lost scale at once and says how far two
engines are apart. What "apart" is worth is read from ordinary quants of the same architectures.

| File | KL mean: English / code / German | KL max | Same first token |
| --- | --- | --- | --- |
| **9B NVFP4, llama.cpp on the CPU** (8-bit activations) | 0.0010 / 0.0014 / 0.0015 | 0.015 | 71 of 72 |
| The same, Ares on an RTX 4070 on CUDA | 0.0010 / 0.0019 / 0.0015 | 0.024 | 70 of 72 |
| The same, Ares on an RTX 4070 on Vulkan | 0.0009 / 0.0025 / 0.0016 | 0.044 | 71 of 72 |
| 9B NVFP4, llama.cpp on the card (FP4 activations) | 0.0081 / 0.0099 / 0.0086 | 0.045 | 65 of 72 |
| Control: 0.8B Q4_K_M, llama.cpp on the card | 0.0028 / 0.0015 / 0.0020 | 0.031 | 69 of 72 |
| Control: 0.8B Q8_0, llama.cpp on the card | 0.0034 / 0.0019 / 0.0024 | 0.051 | 69 of 72 |
| Control: 27B UD-IQ2_XXS, llama.cpp on the card | 0.0007 / 0.0008 / 0.0016 | 0.009 | 72 of 72 |
| **35B NVFP4 and FP8 table, llama.cpp on the CPU** | 0.024 / 0.053 / 0.089 | 0.70 | 64 of 72 |
| llama.cpp on the card against its CPU, the same files | 0.038 / 0.075 / 0.087 | 0.64 | 63 of 72 |
| 35B NVFP4 and FP8 table, llama.cpp on the card, 22 layers' experts on the CPU | 0.052 / 0.088 / 0.144 | 2.4 | 60 of 72 |
| Control: 35B UD-Q4_K_XL, llama.cpp on the card, 24 layers' experts on the CPU | 0.048 / 0.056 / 0.080 | 0.49 | 67 of 71 |

- **The 9B is as near to llama.cpp as an ordinary quant is**, when llama.cpp rounds its activations to
  8 bits. On class 12.0 its CUDA backend multiplies NVFP4 with activations of FP4 in one term (9.5 %
  rms from a row), and is 0.007 to 0.011 from its own CPU.
- Muse Glimmer 1.5 30B (Unsloth's NVFP4, 13.9 GiB on the card, a context of 4096) loads and is 0.007 /
  0.014 / 0.002 from llama.cpp on the card, the same first token after 70 of 72 prefixes.
- Ares's fast products against its exact ones on the 9B, over every row of 4672 (`qwen35_run
  --quality`): KL 5.2e-6 in the mean and 3.7e-4 at most, the same first token in 99.83 %, every other
  one a near tie.
- **The 35B is as near to llama.cpp as the two engines are on an ordinary quant.** Its routing makes
  every rounding count: over the same prefixes Ares's own 35B quant is as far from llama.cpp, and
  llama.cpp on the card is farther from its CPU than Ares is.

## Speed on files without scales (2026-12-26)

dev/0.2 at 4c9d7abc against the branch in turn, three times each, on the RTX 5060 Ti: the factor is an
argument that no other type reads, and costs nothing.

| Model | | dev/0.2 | With #471 |
| --- | --- | --- | --- |
| 27B UD-IQ2_XXS (`qwen35_run`, load 2 to 7) | load | 4.69, 4.71 s (the first, from the drive, 27.8) | 4.85, 4.73, 4.68 s |
| | prompt of 4096 | 994, 994, 994 tok/s | 994, 995, 994 tok/s |
| | decode at 4000 | 25.83, 25.83, 25.82 ms | 25.85, 25.82, 25.83 ms |
| 35B UD-Q4_K_XL, `--ram-gib 26` (`qwen4exp_run`, load 7 to 9) | load | 1.7 s each | 1.7 s each |
| | prompt of 4096 in steps of 512, just loaded | 285.6, 284.9, 286.0 tok/s | 285.7, 285.8, 286.0 tok/s |
| | decode at 4000, median | 12.10, 12.11, 12.41 ms | 12.12, 12.37, 12.09 ms |

## What the made-up models are held to (2026-12-26)

Two of the pipelines' suites failed on the new NVFP4 models at the limits of the others. Both were
measured with the same values in other types and with other seeds before the limits were touched.

**Picks of the dense models** (`every_placement_picks_the_references_tokens`): how far behind the
reference's best token a pick is, in parts of the logits' RMS, over eight seeds on one card. The same
decoded NVFP4 values, written again as Q8_0 and as F32:

| Prompt in steps of | NVFP4 | its values in Q8_0 | its values in F32 |
| --- | --- | --- | --- |
| 16 rows (NVFP4: f16 products) | 0.002 to 0.095 | 0.073 to 0.159 | 0.002 at most |
| 8 rows (NVFP4: the decode kernels, 8-bit activations) | 0.073 to 0.139 | 0.073 to 0.319 | 0.002 at most |

The rounding of the activations to 8 bits is the cause, and is no larger in NVFP4. The limit is 0.13
as before, and 0.26 for NVFP4 where a prompt comes in groups of eight rows (0.181 by layers over an
RTX 4070 and an RTX 3060).

**Logits of the mixture** (`the_whole_pass_matches_the_reference`), relative to the reference's, 64
rows, over six seeds, CUDA and Vulkan:

| Experts, dense matrices | The furthest row | Rows beyond 0.2 | Half of the rows within |
| --- | --- | --- | --- |
| IQ2_S and Q2_0, as shipped | 0.13 to 0.38 | 0 to 3 | 0.010 to 0.028 |
| Q8_0, as shipped | 0.08 to 0.22 | 0 or 1 | 0.010 to 0.018 |
| NVFP4 with a factor each, as shipped | 0.13 to 0.33 | 0 to 2 | 0.008 to 0.027 |
| Q4_0, Q4_0 | 0.12 to 0.34 | 0 to 5 | 0.030 to 0.074 |
| NVFP4, NVFP4 | 0.14 to 0.38 | 0 to 6 | 0.030 to 0.086 |

The furthest row is one that reads another block than the reference at a near tie of the indexer's
scores; which one is the seed's. So the test holds all but a sixteenth of the rows to 0.2, those to
0.4 and half of them to 0.04, where an error of the products shows. The same ties are behind the
draft windows of the made-up mixtures on CUDA, where a row of a window rounds a little otherwise than
alone: mostly 0.003 to 0.04 of the row alone, and where a tie falls the other way up to 0.24 with every
matrix in NVFP4, 0.19 in Q4_0 and 0.21 (one seed of six) with NVFP4 experts; 0 on Vulkan, whose
windows give the bits of the rows. The suite's own mixture has NVFP4 in its experts, as the converter
writes one, and a seed without such a tie (0.005, the limit is 0.05);
`the_factors_of_the_matrices_change_no_bit` runs a mixture with every matrix in NVFP4.
