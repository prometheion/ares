# Routers and experts of other kinds: what was measured for the design

For [architecture/expert-kinds.md](../architecture/expert-kinds.md). Host only: a compiler and the
CPU reference. No timing on a card yet.

## What the arguments cost the kernels

2026-12-26, on dev/0.2 `39ecbeae`. `nvcc` 13 for classes 86, 89 and 120, the registers `ptxas`
reports. Decode: gate and up of Q4_K, Q6_K, Q8_0, IQ3_XXS, IQ2_S and MXFP4 at 1, 2, 4 and 8 rows,
IQ2_XXS in the whole-row form, IQ2_S and Q4_K with 4 warps (36 kernels). Many rows: the modules
`expertrows` and `expertrows_k`, 12 types in four tiles. 64 registers are a step that matters for
the decode kernels: with 256 threads a block, 64 leave four blocks on a multiprocessor and 72 three.

| Form, class 89 (86 is the same) | Decode kernels | Many-row kernels |
| --- | --- | --- |
| A branch on the gate inside the loop over the values | 25 of 36 change, 10 pass 64: IQ2_S at 2 rows 62 to 72, IQ3_XXS at 4 rows 64 to 71, Q8_0 at 2 rows 64 to 123 | 39 of 48 change, 32 grow: IQ4_NL at 16 pairs 128 to 158 |
| The activation behind the loop, the two weight rows chosen by the form | 12 change, 4 pass 64: Q6_K at 1 row 64 to 74, Q8_0 at 2 rows 64 to 75, IQ2_S at 8 rows 64 to 71, IQ2_XXS at 1 row 64 to 72 | 42 change, 25 grow |
| **The activation behind the loop, a pair of halves (the design)** | 7 change, 1 passes 64: Q6_K at 1 row, 77 | 24 change, 9 grow, the most IQ1_S at 32 pairs, 116 to 128; IQ2_S at 64 pairs falls from 220 to 180 |

With `__launch_bounds__(256, 4)` Q6_K at one row stays at 64, without a spill. On class 120 the
design changes 17 of the 36, and one passes 64 (IQ2_S at 2 rows, 70); of the many-row kernels 8 of
48 grow, the most IQ2_XXS at 64 pairs, 168 to 188. Registers are a hint and no time: the A B A B on
the cards decides.

The code behind the loops grows by 210 to 240 instructions a decode kernel (counted in four of
them). The two many-row modules grow from 0.83 to 1.15 MB and from 2.39 to 3.03 MB a class; the
epilogue is unrolled twice there, which can be undone where it does not pay.

## Mistral 5 Nano's router and hidden values

2026-12-26. UD-Q4_K_XL, the CPU reference, the three short texts of `nemochonk-real.txt` (60 rows:
English, German, code) in all 28 layers with experts; the experts' numbers from every fourth row in
ten layers (1400 experts).

| | |
| --- | --- |
| Logits | -16.0 to 7.7 |
| Sum of the ten picked scores | 0.14 to 7.2, so no floor of 2^-14 ever binds |
| Picks the bias changes | 24 % |
| Distance of the tenth choice from the eleventh | median 0.005; one row in a hundred below 5e-5 |
| Largest share of one pick | median 21 %, at most 74 % |
| Hidden values that are 0 | 90 %; as int8 codes 91 % |
| Groups of 32 that are all 0 | 8 % |
| Largest product in front of the activation | 6.9; the bound of 16 bends it by 6 % |

The error of a row's sum of experts against the exact one, median and largest: rows rounded to int8
0.54 and 1.2 %, hidden values rounded to int8 0.17 and 0.31 %, both 0.57 and 1.2 %. So the square
does not hurt the hidden values' eight bits: they lose a third of what the input loses. Both were
open questions of the [study](../studies/mistral-5-nano.md) (section 10, points 5 and 10). They hold
for these short texts.
