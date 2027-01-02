# Attention in the prompts of the mixtures

2027-01-01, Qwen4-35B-A3B IQ3_XXS on an RTX 4070, K and V in `q8`. How the kernel works:
[kernels.md](../architecture/kernels.md#rows-that-pick-their-cells-read-together).

## Where the time went

A row past the dense limit reads the 2048 cells its indexer picked. Each row was an item of its own on
the direct kernel (integer dot products for the scores, f32 sums for the output, no tensor cores). In
a 14K prompt that was the largest kernel: 590 ms of 3.7 s.

| What was asked | Answer |
| --- | --- |
| Memory? | No. A layer of 512 rows takes 2350 us at 4K cells, where K and V fit the L2 cache, and 2400 at 63K, where they do not |
| Arithmetic? | Yes: 8 query heads, 256 values and 2048 cells a row, each product on the CUDA cores |
| The same work twice? | Yes: 512 rows load 1.1 GB of a sequence that has 16 MB at 15K cells |

Neighbouring rows pick much the same cells. Blocks in the union of a tile's picks, over the blocks of
one row (a text of code, prose and tool output, the mean of 10 layers):

| Cells | 2 rows | 4 | 8 | 16 | 32 | 16 rows put together by likeness |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4K | 1.21 | 1.43 | 1.62 | 1.81 | 1.94 | 1.69 |
| 8K | 1.24 | 1.49 | 1.77 | 2.05 | 2.32 | 1.94 |
| 16K | 1.36 | 1.84 | 2.47 | 3.35 | 4.32 | 2.78 |
| 62K | 1.40 | 1.97 | 2.77 | 3.83 | 5.30 | 3.55 |

## What others do

- **Basalt**, after NInfer: eight rows walk the union of their blocks on the tensor cores, in f16; a tile
  whose union is too large goes row by row.
- **Strata**: two rows share a block, whose threads merge their two lists; each warp takes a quarter of
  the values.
- **Radiance**: a union of eight rows, off, since it gained nothing in the served engine.
- **TensorFold**: nothing of the kind found.

## What was built

Tiles of up to 16 rows (128 query vectors) over the union of their blocks, on the prompt kernel with
integer scores. Ares's own: a warp computes only the blocks its two rows picked, which it gathers out of
the shared tile with the address `ldmatrix` takes from every lane. The device decides for each tile: the
union is taken where it has at most half the cells its rows read alone.

A layer of 512 rows, `picked_attention_bench` with picks that overlap as the recorded ones do (RTX 4070,
shared, fastest of several rounds):

| Cells | Alone, us | Together, us | Gain |
| ---: | ---: | ---: | ---: |
| 4K | 2353 | 736 | 3.2x |
| 8K | 2359 | 833 | 2.8x |
| 16K | 2397 | 1126 | 2.1x |
| 63K | 2398 | 1194 | 2.0x |

Asking for all queries of a warp before the first is prepared took 100 us off at every length, and as
much off a layer of a dense model (1334 to about 1240 us at 4K). Largest difference to the kernel before:
9e-4 of a head's largest output.

## Whole runs

RTX 4070, before and after in turn; load 3 to 8.

| Run | Before | After | |
| --- | ---: | ---: | ---: |
| Attention, device ms a step of 512 rows, 14K prompt (`qwen4exp_run`) | 22.0 | 9.3 | -58 % |
| The whole step, device ms | 210.9 | 198.3 | -6 % |
| 14K prompt, second reading, s (`qwen4exp_run`, shared, 2 rounds) | 5.95 | 5.60 | -6 % |
| The final build, cold prompts of 14K to 17K through the server, s (exclusive, 4 rounds of 3) | 4.92 | 4.60 | -6.5 % |
| The same, four agents, turns a minute (4 rounds of 32 turns) | 40.1 | 40.2 | +0.2 % |
| An earlier build, the same prompts (exclusive, 2 rounds of 3) | 5.46 | 5.10 | -7 % |
| The same, four agents, turns a minute (5 rounds, every pair better) | 38.64 | 39.33 | +1.8 % |

The server's runs have both parts of this page. So long prompts gain, and **four agents gain 0 to 2 %**:
most of what they send lies in the prompt cache. The final build stands on #652, the earlier one on
#645. Prompts of 58K scattered more than they differed.

Nothing of this page has run on a card of class 12.0. There are times of the RTX 4070 and the RTX 3060.

Accuracy of the final build (2027-01-02, on dev/0.2 with the many-row experts of #654). Logits of 256 rows
behind prompts of 4K and 16K tokens, K and V in `q8`, every miss uploaded. *Exact* is the build before both
changes with f16 dense products. Mean KL from it:

| Build, rows a step of the prompt | Code 4K, 16K | German | Prose | Tool output | All | Same first choice | NLL of the text |
| --- | --- | --- | --- | --- | ---: | ---: | ---: |
| Before both, 512 | 0.006, 0.017 | 0.017, 0.014 | 0.017, 0.013 | 0.002, 0.005 | 0.0114 | 95.9 % | +0.002 |
| Before both, 480 | 0.006, 0.017 | 0.016, 0.014 | 0.015, 0.013 | 0.002, 0.003 | 0.0108 | 95.8 % | +0.005 |
| With #654, 512 | 0.007, 0.018 | 0.016, 0.017 | 0.016, 0.014 | 0.002, 0.004 | 0.0117 | 95.8 % | +0.001 |
| **With both, 512** | 0.006, 0.017 | 0.019, 0.020 | 0.015, 0.014 | 0.003, 0.004 | **0.0121** | 95.9 % | +0.002 |
| With both, 24 | 0.006, 0.015 | 0.017, 0.015 | 0.014, 0.013 | 0.002, 0.003 | 0.0105 | 95.6 % | +0.000 |

Error of the last column: 0.004. So both changes together are as far from the exact kernels as the build
before them was, and the bar of 0.02 holds. The same build at 480 rows a step in place of 512 is 0.0095 from
itself: a mixture answers any small rounding with other picks of experts. Tool output is the kind of text
that moves least.

## What fell

- *The products of a group of values in flight together*, unrolled by hand: 1855 us in place of 1226. The
  registers ran over into the stack.
- *Rows put together by likeness* in place of their order: 15 % fewer blocks at most, for a sort on the
  device. Some 1 % of a prompt's kernel time; not built.
- *`q8` cells loaded in words of 8 bytes*: 1.5 % slower (866 for 853 us).
- *The share measured at load*: 57 and 52 % on the two cards, a little other each time. Half is the rule.
- *Tiles for steps of up to 34 rows*: there a row alone is cut into 2 to 7 pieces that fill the card, and
  takes some 110 to 150 us a layer with its selection, for 140 to 180 of the tiles alone. Such steps keep their rows.

## Steps of 9 to 32 rows

A step of 9 rows took nearly as long as two of 8: the dense products went from the decode kernels to the
tile kernels, which take the same time for 9 rows as for 64. us a launch over the file's layout, tile
kernel to one launch (`few_rows_bench`, shared, matrices of 2048 columns):

| Matrix | RTX 4070, 9 rows | 16 | 32 | RTX 3060, 9 rows | 16 | 32 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Q4_K, 2048 rows | 27 to 10 | 24 to 11 | 20 to 15 | 49 to 18 | 44 to 19 | 32 to 26 |
| Q5_K, 8192 | 78 to 39 | 66 to 40 | 48 to 42 | 130 to 80 | 115 to 82 | 94 to 90 |
| IQ4_XS, 512 | 12 to 7 | 12 to 7 | 12 to 10 | 22 to 10 | 22 to 10 | 22 to 14 |
| IQ2_S, 2048 | 23 to 11 | 21 to 11 | 18 to 16 | 50 to 20 | 44 to 21 | 37 to 42 |
| Q8_0, 256 | 21 to 9 | 22 to 9 | 22 to 12 | 35 to 13 | 34 to 13 | 34 to 18 |
| IQ2_XXS, 2048 | 27 to 11 | 24 to 18 | | 52 to 25 | 45 to 41 | |
| F32, 256 | 29 to 11 | 29 to 16 | | 41 to 17 | 41 to 24 | |
| BF16, 768 | 21 to 13 | 21 to 20 | | 35 to 24 | 33 to 39 | |
| F32, 1024 | 34 to 26 | 34 to 34 | | 50 to 50 | 47 to 74 | |

Q6_K, Q3_K, IQ4_NL, IQ3_S, IQ3_XXS, IQ2_XS and Q4_0 lie between these. The other low-bit types were not
timed. So the rule: types with an int8 tile kernel up to 32 rows, other quantized types up to 16, floats
up to 16 where the matrix is small for the card.

In the server, both builds in turn (exclusive, 4 rounds), a step of 16 rows takes 25.3 ms for 28.9 (-12 %), one of
32 rows 34.5 for 35.1 (-2 %). Its parts, device ms, one run a build (`qwen4exp_run --prefill 2048 --rows R
--breakdown`, shared):

| Rows | Dense products before | now | Whole step before | now |
| ---: | ---: | ---: | ---: | ---: |
| 8 | 4.2 | 4.2 | 15.4 | 14.8 |
| 9 | 11.6 | 5.9 | 28.3 | 23.4 |
| 16 | 10.9 | 6.8 | 31.6 | 30.0 |
| 24 | 10.4 | 8.3 | 35.1 | 32.7 |
| 32 | 10.1 | 8.5 | 37.0 | 35.1 |

Past the dense limit (`--prefill 8000`, exclusive, dev/0.2 with #654 and the final build in turn, two rounds), device ms
of the attention a step, before to after: 1.39 to 1.33 at 9 rows, 1.64 to 1.59 at 16, 2.04 to 1.99 at 24, 2.20 to
2.15 at 32, where rows read alone, and 3.23 to 2.08 at 64, in tiles. No part of a step got slower.

What is left between 8 and 9 rows: the experts (7.1 to some 12 ms) and the stream mixers (2.0 to 3.4).

What fell here:

- *The decode kernels with 32 rows a launch* (`dp4a` on the CUDA cores, no tensor cores): 20.4 ms of
  dense products at 32 rows for 9.9 with the tile kernels.
- *The tensor-core form for 64 rows*: faster for some types and slower for others, 2 % of a step.
- *A choice measured at load*: tiny matrices came out either way, and a prompt of 12 rows had other bits
  after another load.

**Next:** the mixture's dense matrices in the device layout. At 9 to 32 rows it takes 27 to 29 us for the
Q5_K matrix above, where one launch takes 39 to 42.
