# Recurrent blocks and streams of other kinds: what was measured

For [architecture/recurrent-kinds.md](../architecture/recurrent-kinds.md). 2026-12-28 and 29, the
branch against its base, the branch of #596. Class 12.0 is an RTX 5060 Ti (16 GB), 8.9 an RTX 4070, 8.6 an
RTX 3060. Class 7.5 is compiled and has run on no card.

## Accuracy

**The kernels** against the reference of `nemochonk`, relative RMS, windows, commits and direct rows
of five sequences (class 12.0; Vulkan is alike):

| | Output | State |
| --- | ---: | ---: |
| Delta product, state in f32 | 2.9e-7 | 2.6e-7 |
| Delta product, state in f16 | 5.9e-5 | 2.5e-4 |
| Its convolution | 1.8e-7 | |
| Gated delta rule, state in f32 | 5.7e-7 | 2.1e-7 |

**The made-up Mistral 5 Nano**, each of its eight layers by itself from the reference's residual, the
middle row's error in the residual behind it. The layers without experts are 0, 1, 4 and 7:

| File | Rows a step | Layers without experts | Layers with experts |
| --- | ---: | ---: | ---: |
| Float matrices, experts in MXFP4 | 8 | 1e-7 to 3e-7 | 5e-4 to 5e-3 |
| | 64 | 3e-4 to 6e-4 | 3e-4 to 5e-3 |
| Queries, keys and values in Q8_0, Q4_0 and Q5_0, the rest in Q8_0 | 8 | 7e-3 to 1.4e-2 | 7e-3 to 8e-3 |

The errors do not grow with the text: over 324 rows, past the indexer's dense limit, the middle row of
rows 300 to 324 is as near as that of rows 0 to 32, on CUDA and on Vulkan.

**The whole pass** of the float file: 61 of 64 rows have the reference's token, the middle row is 2.8e-2
off. What that number is made of (four texts, 324 rows, the middle row of the logits):

| | Rows 0 to 64 | Rows 200 to 324 |
| --- | ---: | ---: |
| The reference with llama.cpp's rounding of activations | 0.003 to 0.006 | 0.013 to 0.032 |
| CUDA, K and V in f16 | 0.003 to 0.012 | 0.047 to 0.064 |
| CUDA, K and V in q8 | 0.021 to 0.045 | 0.073 to 0.091 |

K and V in q8 are the whole difference in the first rows. What is left with f16 was looked at on the
4070 (CUDA, `kernels()` seed 8, FloatsAndExperts, all experts in VRAM, f32 state, K and V f16, 324
rows, texts 9, 41, 77 and 101). The copy's reference takes given experts and cells: the engine's
recorded experts, and cells recomputed from its own index queries and keys. Median error of the
logits, rows 200 to 324, a value per text:

| Run | Against the free reference | Given the engine's experts and cells | llama.cpp-rounded reference |
| --- | --- | --- | --- |
| as the notes measured | .047 .052 .064 .048 | .0031 .0033 .0033 .0033 | .031 .019 .032 .013 |
| index keys in f32 | .034 .018 .032 .019 | .0032 .0033 .0033 .0032 | same |
| indexer limit out of reach (512) | .009 .004 .005 .011 | .0034 .0032 .0032 .0032 | .008 .004 .006 .012 |

- **With the engine's picks the error is flat**: 3.1e-3 to 3.4e-3 from row 0 to 324, and steps of
  one row give the same numbers. Nothing in state, commits, taps or norms grows.
- **The factor of two is the index keys in f16** (`Options::keys`, `part.rs:265`; the server's
  `SERVED_KEYS` too). The rounded reference has them in f32; with f32 the engine is level with it on
  three of four texts.
- **It starts in layer 2.** Its input is within 5e-7, yet 2, 2, 4 and 4 of 324 rows read other
  cells; with f32 keys none. They stay in the recurrent state and cause more: 61 to 121 (layer, row)
  pairs with other cells, against 29 to 79 in the rounded reference.
- **A layer by itself does show it.** The median of a layer hides 2 to 4 rows whose cells the f16
  keys change: 2 to 4 rows of layer 2 are more than 2e-2 off.
- f32 keys would cost 256 MiB at 131 072 cells of the real file (calculated). The keys stay f16.
  Not run: Vulkan; the state in f16.

**The prompt cache.** Of a prompt of 300 tokens that comes again, 299 come from the cache. The logarithms
of the first token's probabilities, against those of the first answer, over twelve prompts:

| State | In the middle | Of all rows |
| --- | ---: | ---: |
| as it is, three cards, CUDA and Vulkan, one device and two | 0.005 to 0.007 | 0.004 to 0.57 |
| half of it left behind on purpose, the same devices | 0.5 to 0.9 | 0.32 to 1.44 |

The tokens say less: on the 5060 Ti 8 to 10 of 12 answers were the same 24 tokens twice, on the 4070 two
of six.

## Registers

`nvcc` 13, the registers `ptxas` reports, no spills:

| Kernel | 7.5 | 8.6 | 8.9 | 12.0 |
| --- | ---: | ---: | ---: | ---: |
| Delta product, window, state in f32 / f16 | 106 / 114 | 109 / 104 | 109 / 104 | 109 / 109 |
| Delta product, commit | 96 / 96 | 99 / 96 | 99 / 96 | 99 / 96 |
| Delta product, draft tree | 127 / 124 | 104 / 108 | 104 / 108 | 107 / 114 |
| Streams' step | 56 | 54 | 54 | 54 |

**Of Qwen's kernels** in the same module: the windows of the gated delta rule are the same machine code
on all four classes. The convolution's window needed a bound on its registers
(`ARES_CONV_BLOCKS`), or 8.6 and 8.9 had lost a block a multiprocessor. The gated norm over int8 takes
46 in place of 50 on 8.6 and 8.9, the one over f16 58 in place of 48, with one block a multiprocessor
either way.

## Time

Microseconds a launch, the shapes of the published file: 24 heads of 128 and 64 values, three updates,
three streams of 3072. RTX 4070 / 3060 / 5060 Ti, the faster of two rounds, load 5 at the start:

| Kernel | 1 row | 8 rows | 512 rows |
| --- | ---: | ---: | ---: |
| Convolution and norm | 2.7 / 4.3 / 2.8 | 6.2 / 9.7 / 9.0 | 182 / 235 / 233 |
| Commit of its window | 2.2 / 3.1 / 1.6 | 2.3 / 3.3 / 1.8 | 2.3 / 3.1 / 1.8 |
| Delta product, state in f32 | 4.1 / 6.8 / 4.8 | 8.3 / 13.4 / 8.6 | 381 / 576 / 389 |
| The same, a draft window | 3.7 / 6.1 / 4.2 | 8.0 / 12.5 / 8.1 | |
| Delta product, state in f16 | 3.7 / 5.7 / 3.6 | 7.9 / 12.5 / 7.7 | 385 / 590 / 394 |
| Commit of a draft window, f32 | 3.9 / 6.6 / 4.6 | 7.1 / 11.5 / 7.7 | |
| Gated norm | 2.3 / 3.0 / 1.9 | 2.4 / 3.1 / 2.0 | 15.6 / 37.5 / 19.0 |
| Streams' step, a write alone | 2.1 / 2.8 / 1.7 | 2.2 / 2.9 / 2.0 | 22 / 134 / 22 |
| with one read | 3.4 / 4.6 / 2.8 | 3.6 / 4.8 / 3.2 | 38 / 161 / 60 |
| with two reads | 4.4 / 6.1 / 4.0 | 4.6 / 6.2 / 4.4 | 124 / 188 / 156 |

The Vulkan twins on the 5060 Ti (NVIDIA's driver, load 3), microseconds:

| Kernel | 1 row | 8 rows | 1024 rows |
| --- | ---: | ---: | ---: |
| Convolution and norm | 2.6 | 6.6 | 414 |
| Delta product, state in f32 | 6.6 | 13.9 | 1340 |
| Delta product, state in f16 | 12.4 | 46.8 | 5080 |
| Gated norm, int8 / f16 | 3.0 / 4.3 | 3.1 / 4.3 | 70 / 36 |
| Streams' step with one read | 6.8 | 7.3 | 271 |
| with two reads | 10.3 | 10.9 | 318 |

A state in f16 is slow there for several rows with every kind: the shader rounds it on the bits after
each row. Qwen's rule takes 5490 us in f16 against 881 in f32 for 1024 rows, before this branch too.

**The shape of the walk.** Lanes a row of the state, rows a block, on the same cards:

| | 2 lanes, 64 rows | 4 lanes, 32 rows | 8 lanes, 32 rows |
| --- | ---: | ---: | ---: |
| One row, f32 | 4.9 / 7.1 / 5.0 | **4.1 / 6.8 / 4.8** | 4.9 / 7.2 / 4.9 |
| One row, f16 | 5.8 / 7.6 / 4.1 | 3.7 / 5.7 / 3.6 | 3.6 / 5.6 / 3.2 |
| Eight rows, f32 | 8.6 / 12.2 / 8.1 | 8.3 / 13.4 / 8.6 | 8.8 / 18.6 / 9.1 |
| 512 rows, f32 | 363 / 524 / 420 | 381 / 576 / 389 | 369 / 554 / 379 |
| Registers of the window, 8.9 | 191 | 109 | 78 |

Four lanes are taken: decode comes first, and they have no bad case. Prompts of 512 rows cost 5 and 10
percent more on two cards and 7 less on the third; the chunked form will replace that walk. Single
lanes, and four staged rows in place of eight, lost everywhere on the 5060 Ti.

## Qwen's models did not move

- **On Vulkan the gated norm had lost** 0.1 to 0.6 us of 3 to 6 in steps of a few rows, with the gate's
  place and the weights of each head as push constants alone. They are behind a specialization constant
  now (`GATED_PLAIN`), and six rounds in turn are level for the int8 form (3.4 us against 3.4 at one
  row, 3.8 against 3.8 at eight). The unchanged kernels beside it move by up to 24 % from round to round
  at these sizes, so less cannot be seen there.

- **Kernels** of the gated delta rule's block, base and branch in turn, three rounds on the 5060 Ti and
  two on each of the others: of 576 numbers five differ by 3 % or more, each by the 0.1 us the bench
  resolves (the gated norm of a few rows 2.1 us against 2.0, a commit 2.5 against 2.4), all on the
  5060 Ti.
- **Bits of the 35B** (UD-IQ3_XXS, CUDA, 5060 Ti): the hashes of 128 steps of two texts, the
  fingerprint of a prompt of 16 000 tokens, logits and picks behind 33 000 tokens and 64 greedy tokens
  are the base's.
- **Bits of the made-up Qwen4 mixtures** on CUDA and on Vulkan (5060 Ti), five files, three texts, steps
  of few and of many rows: 30 of 30 hashes are the base's.
- **Speed of the 35B**, CUDA, 5060 Ti, base and branch in turn, load 0.6 at the start:

| | Base | Branch |
| --- | ---: | ---: |
| A decode step behind 32 000 tokens, ms | 10.05, 10.04, 10.04 | 10.03, 10.03, 10.04 |
| behind 1000 tokens, ms | 10.89, 10.47, 10.87 | 10.86, 10.86, 10.88 |
| Reading 32 000 tokens, s | 14.9, 14.7, 14.8 | 14.8, 14.8, 14.8 |

- **Speed of the 35B on Vulkan**, the same card, a server, load 0.6 to 6: level, as far as it can tell.
  Runs of one binary differ by 10 percent and by their text, since the CPU computes another share of the
  misses in each.

| Tokens a second | Base | Branch |
| --- | ---: | ---: |
| Prompt of 32 341 tokens | 1534, 1498, 1382 | 1532, 1496, 1465 |
| English | 48.0, 50.1, 49.6 | 45.4, 55.2, 51.7 |
| Code | 48.0, 48.8, 51.0 | 45.5, 52.5, 51.0 |
| Tools | 43.2, 48.9, 45.9 | 42.8, 51.4, 46.6 |
