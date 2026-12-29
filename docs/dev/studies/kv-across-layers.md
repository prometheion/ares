# Do the layers of our models share enough of K and V for one code per token?

A paper of December 2026 (arXiv 2612.40502, read here in its abstract and the numbers on #542) keeps K and V
of all layers of a token as one trained code of 2 KB. Before anything is trained, this measures how much our
hybrids' layers share, with principal components.

**Not enough to go on with it.** At 2 KB a token the shared code leaves 32 % error in K on the 27B and 18 % on
Muse Glimmer, and more in V. At the bytes q4 takes today no way of coding measured here matches q4 in what
attention makes of it: the nearest, *chain* on Muse Glimmer, has 1.6 to 2 times its error there. This is a fixed
linear code. What a code trained for attention would reach is not decided here.

## What was compared

At equal bytes a token over all layers, scales counted:

- **q4, q8**: as Ares stores them, without the exact cells of the newest tokens;
- **own**: principal components of each layer by itself;
- **shared**: principal components of all layers together;
- **chain**: each layer predicted from the decoded one before it, the rest coded as in *own*.

*Shared* against *own* says what the layers have in common. K is taken before its rotation. Coefficients are
integers: the strongest components get 4 bits each until the budget is spent, above 4 bits a value the rest goes to
the strongest. Queries are real ones, one every 256 tokens, against all keys before it. Errors are relative; KL is of the attention weights, in
nats; *out* is the summed V.

Mean over three texts that were not fitted (prose, code, calls of tools with their output, 9000 to 11 000
tokens each). The fit is a mixed text of 15 184 tokens on the 27B and 12 821 on Muse Glimmer.

**Qwen3.8-27B**, 16 attention layers, 32 768 values a token. q4 takes 18.9 KB, q8 34.8 KB.

| | K | V | KL | out |
| --- | ---: | ---: | ---: | ---: |
| q4 | 0.063 | 0.068 | 0.0068 | 0.045 |
| q8 | 0.0053 | 0.0052 | 0.00005 | 0.0036 |
| own, 1 KB | 0.500 | 0.623 | 0.726 | 0.529 |
| shared, 1 KB | 0.373 | 0.469 | 0.358 | 0.398 |
| own, 2 KB | 0.396 | 0.498 | 0.445 | 0.431 |
| shared, 2 KB | 0.322 | 0.394 | 0.278 | 0.345 |
| chain, 2 KB | 0.378 | 0.461 | 0.426 | 0.402 |
| own, 8 KB | 0.205 | 0.220 | 0.166 | 0.223 |
| shared, 8 KB | 0.212 | 0.244 | 0.123 | 0.229 |
| own, q4's bytes | 0.069 | 0.084 | 0.045 | 0.089 |
| shared, q4's bytes | 0.200 | 0.219 | 0.096 | 0.206 |
| chain, q4's bytes | 0.094 | 0.116 | 0.028 | 0.095 |

**Muse Glimmer 1.5 30B**, 13 global layers, 6656 values a token. q4 takes 3.85 KB, q8 7.1 KB.

| | K | V | KL | out |
| --- | ---: | ---: | ---: | ---: |
| q4 | 0.052 | 0.066 | 0.016 | 0.051 |
| q8 | 0.0053 | 0.0051 | 0.0002 | 0.0050 |
| own, 1 KB | 0.335 | 0.435 | 0.716 | 0.448 |
| shared, 1 KB | 0.253 | 0.322 | 0.412 | 0.366 |
| own, 2 KB | 0.197 | 0.213 | 0.333 | 0.291 |
| shared, 2 KB | 0.179 | 0.195 | 0.217 | 0.257 |
| chain, 2 KB | 0.180 | 0.188 | 0.286 | 0.280 |
| own, 4 KB | 0.049 | 0.062 | 0.047 | 0.113 |
| shared, 4 KB | 0.076 | 0.082 | 0.033 | 0.098 |
| chain, 4 KB | 0.048 | 0.062 | 0.026 | 0.075 |
| own, q4's bytes | 0.057 | 0.074 | 0.053 | 0.124 |
| shared, q4's bytes | 0.080 | 0.089 | 0.037 | 0.105 |
| chain, q4's bytes | 0.054 | 0.072 | 0.031 | 0.082 |

## How to read it

- **Something is shared**, and it shows in small codes: at 1 and 2 KB *shared* has 9 to 26 % less error in K and V than
  *own*, and 35 to 51 % less KL. The first depends on the plain rule for the bits. In a check on less data (Muse Glimmer, 6
  layers, 4462 fitted tokens) a finer rule took 19 to 25 % off *own*'s error in K, and *shared* was then level at 1 KB and
  worse at 2 KB. The gain in KL stayed, 41 to 45 %.
- **At 2 KB more fitting text cannot save the shared code.** This is its error in K on the text it was fitted to, which more
  text does not lower:

  | | fitted text | other texts |
  | --- | ---: | ---: |
  | 27B | 0.173 | 0.322 |
  | Muse Glimmer | 0.112 | 0.179 |
- **Above that this data does not decide** how good *shared* can get. The fit has 0.46 tokens for each dimension on the 27B and 1.9 on
  Muse Glimmer, and in the small check the error at 4 KB still fell by a third with half as much text again. So the cells
  where *shared* is worse than *own* are mostly too little text: with enough it could not be, in the error the components
  are chosen for.
- **q4 keeps attention better than its error in K says**: at nearly the same error in K, *own* has three to seven times its KL.
  On Muse Glimmer at 4 KB, 6 % more than q4's bytes, *own* and *chain* have a little less error in K and V than q4,
  and 1.6 to 3 times its KL.
- **What it would cost besides**: with *shared* a step reads the whole code of a token once for every layer, 16 times on the
  27B, and the shared basis of a 2 KB code there is about 270 MB in f16. *Chain* needs the codes of all layers before a layer.

## Not measured

Logits or answers; a trained code; contexts past 15 000 tokens; Muse Glimmer's sliding layers; weights other than the
IQ2_XXS files the recordings were made with. The programs were not kept: 2000 lines for an answer of no. K, V and the queries came from
llama.cpp (50283ac0), whose graph names them.
