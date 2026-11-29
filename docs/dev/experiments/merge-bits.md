# Experiments: fewer bits for the tensor split's merges

Whether the 27B's tensor split should send its partial results over the link in fewer bits
(GitHub issue #108). The kernel profile ([`kernel-profile.md`](kernel-profile.md), lever 2)
found the merges at 9 to 16 rows taking 3.3 to 9.5 ms of a step on the RTX 3060, whose link is
PCIe 3.0 x4: bound by the bytes, not by a kernel. How the merges work: "Several devices" and
"Qwen3.8-27B on the two cards" in [`../architecture/devices.md`](../architecture/devices.md).
Measured 2026-11-29 on the development machine (RTX 4070, device 0, PCIe x16; RTX 3060,
device 1, PCIe 3.0 x4; the patched driver with peer access), branch `exp/merge-bits`.

## What was measured

**The state before.** The merges already carried f16, not f32: each row as `d` f16 values with
a power of two that keeps it in range (`kernels/layer_merge.cuh`), 2 bytes a value. f32 was the
form of the exact mode only. So the candidates were:

| Form | Bytes a value | What it keeps of a value |
| --- | ---: | --- |
| f32 | 4 | everything: the exact sum, the reference of this measurement |
| f16 (main) | 2 | 11 bits, the row in range by a power of two |
| bf16 | 2 | 8 bits |
| e4m3 | 1.125 | fp8 e4m3 (4 bits) with an f32 scale per block of 32 values |
| q8 | 1.125 | an integer of -127 to 127 with an f32 scale per block of 32 (Q8_0's form) |

bf16 has the bytes of f16 and fewer bits of the value, so it cannot be faster; it was measured
because the issue asked for it. The 8-bit forms take 44 % fewer bytes than f16. All five are
fused into the kernels that send and add, as f16 was (`ares_partial_to_wire`,
`ares_merge_wire`, `ares_merge_push`): every sum of the split takes them, the attention, the
recurrent blocks and the feed-forward part alike, on the push path (up to 16 rows) and through
the slots (prompts).

**Tools.** The forms are a test option of the device (`Options::wire`; the server cannot reach
it) and `qwen35_run --wire`. `qwen35_run --quality DIR` reads every text of a directory in steps
of `--quality-rows` rows with each row's 20 most probable tokens and the logit of the text's
next token (`Session::step_scored`), and continues chat prompts greedily; `--against` compares
the run with an earlier one. The divergence is KL(reference || run) over the reference's 20
tokens and the rest: the run names those tokens in each row, so their logits are exact, and the
sum is a lower bound of the KL over the whole vocabulary, tight when the 20 hold the mass.

**The runs.** Qwen3.8-27B UD-Q4_K_S on both cards at the production split (0.625 / 0.375, K and
V in `q5`, the draft vocabulary), `--layouts device` so that every load has the same layouts.
The corpus (built from Wikipedia articles and Ares's own sources, kept out of git):

| Text | Tokens | What |
| --- | ---: | --- |
| german | 5 141 | "Geschichte der Eisenbahn in Deutschland" |
| english | 5 353 | "Photosynthesis" |
| code | 5 371 | `crates/runtime/src/links.rs` and `tools/check-doc-links.py` |
| tools | 5 330 | an agent conversation rendered by the model's template: four tools, calls and the responses (source files, a test run) |
| long | 33 308 | six German and English articles one after the other |

and four greedy prompts (German, English, code, a tool call; 128 tokens). Runs:

- **R**: f32 merges, the fast products the server runs. The reference of every candidate.
- **A**: the exact products (`Precision::Exact`) with f32 merges. KL(A || R) and the flips
  between them are the loss that the removal of `--precision` (#59) accepted.
- **L**: R with every matrix in the file's layout: another layout choice that a load can make
  (the measured layouts differ from load to load). Beside, not a bound.
- **F16, BF16, Q8, E4M3**: the candidates.
- A second R against R gives the floor: KL 5e-8, no flip (not bit for bit: about 1e-5 at the
  most in a row).

## The thresholds

Written into the notes before any run. A *flip* is a row whose most probable token is not R's;
its margin is R's logit of R's pick less R's logit of the other pick, and a flip is a *near tie*
below 0.25. A form runs by default, with no option, only if all of these hold for every text
(German, English, code, tool calls) and for the long prompt:

1. mean KL(R || form) at most mean KL(A || R);
2. no more flips against R than A has;
3. no more flips that are not near ties than A has;
4. the mean NLL of the text no further from R's than max(A's distance, 0.001 nats);
5. where a greedy text parts from R's, R's margin there is a near tie;
6. in the last quarter of the long prompt, 1 to 3 hold too (no build-up of error);
7. and it is faster: the 16-row step or the 8k prompt by more than the spread of the A/B, the
   one-row step not slower.

An option only if it is faster and fails 1 to 4 by no more than four times the accepted level,
with 99 % of its flips near ties. Otherwise it is not built.

## Quality

Steps of 128 rows (the prompt path: the merges go through the mesh's slots). Every candidate
against R; the column R is R against A, the accepted level.

Mean KL(R || form), nats:

| Text | Rows | A (accepted) | F16 | BF16 | Q8 | E4M3 | L |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| german | 5 141 | 1.73e-5 | 1.65e-5 | 2.28e-5 | 1.33e-4 | 6.52e-4 | 2.34e-4 |
| english | 5 353 | 5.16e-5 | 4.56e-5 | 8.06e-5 | 6.80e-4 | 5.90e-3 | 1.64e-3 |
| code | 5 371 | 8.04e-5 | 6.86e-5 | 8.82e-5 | 2.12e-4 | 6.29e-4 | 3.78e-4 |
| tools | 5 330 | 2.53e-2 | 2.60e-2 | 3.25e-2 | 8.58e-2 | 1.16e-1 | 1.03e-1 |
| tools, the assistant's turns | 323 | 9.88e-5 | 1.15e-4 | 1.13e-4 | 4.10e-4 | 7.87e-4 | 4.36e-4 |
| long | 33 308 | 2.41e-5 | 2.63e-5 | 3.07e-5 | 1.64e-4 | 6.29e-4 | 2.38e-4 |
| long, last quarter | 8 327 | 1.65e-5 | 2.00e-5 | 2.18e-5 | 1.23e-4 | 5.37e-4 | 1.90e-4 |

The 99th percentile of the KL of a row:

| Text | A | F16 | BF16 | Q8 | E4M3 | L |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| german | 2.13e-4 | 1.83e-4 | 2.62e-4 | 1.72e-3 | 7.17e-3 | 2.13e-3 |
| english | 6.04e-4 | 6.41e-4 | 1.10e-3 | 1.01e-2 | 8.19e-2 | 2.24e-2 |
| code | 1.22e-3 | 9.39e-4 | 1.24e-3 | 2.76e-3 | 7.78e-3 | 4.68e-3 |
| long | 2.95e-4 | 3.27e-4 | 3.51e-4 | 1.96e-3 | 7.58e-3 | 2.32e-3 |

Flips against R, and in brackets those that are not near ties:

| Text | A | F16 | BF16 | Q8 | E4M3 | L |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| german | 11 (0) | 9 (0) | 12 (0) | 33 (0) | 64 (3) | 41 (1) |
| english | 5 (1) | 7 (1) | 11 (1) | 33 (3) | 114 (56) | 56 (8) |
| code | 15 (1) | 11 (0) | 19 (1) | 22 (1) | 50 (2) | 29 (1) |
| tools | 80 (36) | 80 (36) | 97 (53) | 149 (100) | 248 (157) | 204 (128) |
| tools, the assistant's turns | 0 (0) | 2 (0) | 1 (0) | 2 (0) | 3 (0) | 3 (0) |
| long | 63 (0) | 56 (0) | 83 (0) | 187 (3) | 375 (11) | 237 (0) |
| long, last quarter | 16 (0) | 17 (0) | 24 (0) | 49 (0) | 92 (2) | 61 (0) |

The change of the mean NLL against R (nats a token):

| Text | A | F16 | BF16 | Q8 | E4M3 | L |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| german | +0.00006 | -0.00014 | +0.00002 | +0.00019 | +0.00064 | -0.00043 |
| english | -0.00015 | +0.00023 | +0.00053 | +0.00141 | +0.00444 | +0.00136 |
| code | +0.00031 | -0.00041 | -0.00025 | -0.00010 | -0.00022 | -0.00039 |
| tools | +0.00905 | -0.00244 | -0.00169 | -0.01365 | +0.00345 | -0.00329 |
| long | -0.00000 | -0.00001 | +0.00007 | +0.00010 | +0.00026 | +0.00035 |

(A's column is R's NLL against A's, with the sign of the other columns: R less A.)

**Greedy texts.** F16, BF16 and Q8 write R's 128 tokens (55 for the tool call, which ends) in
all four prompts. E4M3 and L part from R after 22 (code), 23 or 24 (English) and 35 (German)
tokens, each at a near tie of R (margins 0.047, 0.084 / 0.064, 0.020); the tool call is the
same.

**Steps of 16 rows** (the push path of the draft windows, `--quality-rows 16`, the four short
texts) give the same picture: mean KL on German, English and code 1.4e-5 to 7.5e-5 for F16
against A's 1.7e-5 to 7.8e-5, 1.3e-4 to 6.7e-4 for Q8, 5.6e-4 to 5.6e-3 for E4M3 and 3.6e-4 to
1.8e-3 for L; Q8's flips that are not near ties 0, 2 and 0 against A's 0, 1 and 0.

**The tool text.** Its tool responses (source code the model reads back) are predicted far
worse than the same code alone: an NLL of 3 to 4.8 where `code` has 0.9 (the chat models are
not trained on what a tool returns). In them about 25 isolated rows move far under any change
of rounding (KL 1 to 28 for A, F16 and L alike), and those rows make the text's mean. The rows
of the assistant's own turns, which is what a tool call is, behave like the other texts.

## Speed

`qwen35_run` at the same settings (`--layouts device`, `--context 9300`, the profile on):
steps of draft windows of 1, 8 and 16 rows at 1 000 cells (median of 64 steps; the first row of
each accepted, as the conductor's warm-up measures them) and a prompt of 8 192 tokens in steps
of 512 rows (the second pass). Alternating runs, two rounds (f16, q8, f32 with peer access,
then the same through the host; the second round q8 first), each started at a 1-minute load
below 1.5 (1.20 to 1.47; another agent built on the machine between runs). The wire forms of
one size take the same time, so e4m3 is q8's and bf16 is f16's; they were not run.

Milliseconds per step, both rounds:

| Route | Wire | 1 row | 8 rows | 16 rows | 8k prompt, tokens/s |
| --- | --- | ---: | ---: | ---: | ---: |
| peer | f32 | 26.92, 26.91 | 35.90, 35.75 | 49.89, 49.80 | 1021, 1021 |
| | f16 (main) | 26.36, 26.36 | 32.48, 32.30 | 42.50, 42.23 | 1275, 1278 |
| | q8 | 26.15, 26.15 | 30.80, 30.82 | 39.57, 39.82 | 1332, 1328 |
| host | f32 | 28.81, 28.79 | 39.49, 39.48 | 53.23, 53.05 | 983, 984 |
| | f16 (main) | 28.49 (29.90) | 35.24 (36.28) | 45.10 (144.2) | 1257 (1245) |
| | q8 | 28.54, 28.54 | 33.38, 33.40 | 41.47, 41.48 | 1327, 1324 |

The first round's f16 run through the host (in brackets) met another agent's build halfway
(a load of 12.5 at its end); its 16-row windows are not a measurement. The repeat was refused by
the load and then by the owner's production, so the host's f16 stands on the second round.

The merges' share of a step on the RTX 3060 (the profile's `Exchange` and `Wait`: the link and
the wait for the other card), ms, the first peer round:

| Wire | 1 row | 8 rows | 16 rows | a 512-row prompt step |
| --- | ---: | ---: | ---: | ---: |
| f32 | 4.44 | 9.66 | 16.47 | 118.7 |
| f16 | 3.94 | 6.39 | 9.47 | 31.9 |
| q8 | 3.86 | 5.04 | 6.71 | 26.7 |

So against f16, q8 saves 0.2 ms of a one-row step (0.8 %), 1.6 ms of 8 rows (5 %), 2.7 ms of 16
rows (6 %) and makes the 8k prompt 4 % faster with peer access; through the host 1.9 ms of 8
rows, 3.6 ms of 16 rows (8 %) and 5 % of the prompt, the one-row step the same. The two runs of a
form lie within 0.3 ms of each other. Decode with the model's drafts verifies windows
of mostly 5 or 6 rows ([`kernel-profile.md`](kernel-profile.md)): about 1 ms of a 35 ms step, 3
%. f16 itself, against f32, saves 0.6 ms at one row, 3.5 ms at 8 rows, 7.5 ms at 16 and a
fifth of the prompt's time.

## Decision

By the thresholds, **nothing new is built; the merges stay f16, with no option.**

- **q8** is faster (7 holds) but fails 1 to 4: its mean KL is 2.6 (code) to 13 (English) times
  the accepted level, it has two to three times A's flips, three flips in English and three in
  the long prompt that are not near ties (A: one and none; the widest 0.46 and 1.19 logits), and
  English's NLL moves 0.0014 nats. 13 times is more than the four times an option would allow,
  so it is not an option either. Its greedy texts are R's.
- **e4m3** is q8's speed at three to nine times q8's loss (English: 56 flips that are not near
  ties, the widest 1.5 logits). Not built.
- **bf16** costs 1.1 to 1.6 times the accepted level with nothing to gain: the bytes of f16.
  Not built.
- **f16**, what main runs, is at the accepted level: 0.85 to 1.2 times A's mean KL, as many
  flips, every greedy text R's. It stays as it is.

**What q8 would cost, against what the server already does.** q8's loss is below L's on every
text (mean KL 0.4 to 0.9 times; as many or fewer flips that are not near ties, but for three in
the long prompt where L has none): a load that keeps every
matrix in the file's layout rounds the products differently enough to move the logits more
than q8 on the link does, and the measured layouts the server takes differ from load to load
between those two ends. The thresholds were set against the loss of #59, which is the smaller
one; whether the load-to-load difference should be the measure instead is the owner's call.
If it were, q8 would pass, and the 3 % of decode with drafts, 6 to 8 % of 16-row windows and 4
to 5 % of prompts would come at 1.4e-4 to 6.8e-4 nats a token of KL on prose and code.

The three forms stay in the kernels as tools of the tests (`Options::wire`, `qwen35_run
--wire`), so that the question can be measured again on other cards or links without new code.
The server's path is unchanged: the same f16 kernels' work, the same buffers in VRAM (a lane's
parcels are sized by the form in use) and the same load. An 8-bit form would shrink the
exchange buffers by 44 % (a few MiB on each card at 512 rows) and change no load time.
