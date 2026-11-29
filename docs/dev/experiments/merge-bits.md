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
because the issue asked for it. The 8-bit forms take 44 % fewer bytes than f16. For the
measurement all five were fused into the kernels that send and add, as f16 is
(`ares_partial_to_wire`, `ares_merge_wire`, `ares_merge_push`): every sum of the split took them,
the attention, the recurrent blocks and the feed-forward part alike, on the push path (up to 16
rows) and through the slots (prompts). Since none was taken, bf16, e4m3 and q8 are out of the
kernels again (see "The kernels" below); they live in commit 2026be92 of `exp/merge-bits`
(through f0e00c70, where every number here was measured), to measure them again from.

**Tools.** The wire is a test option of the device (`Options::wire`, now `f16` or `f32`; the
server cannot reach it) and `qwen35_run --wire`. `qwen35_run --quality DIR` reads every text of
a directory in steps of `--quality-rows` rows with each row's 20 most probable tokens and the
logit of the text's next token (`Session::step_scored`), and continues chat prompts greedily;
`--against` compares the run with an earlier one. The divergence is KL(reference || run) over
the reference's 20 tokens and the rest: the run names those tokens in each row, so their logits
are exact, and the sum is a lower bound of the KL over the whole vocabulary, tight when the 20
hold the mass. A run `--against` also writes each row's KL and margin (`<name>.against`), from
which the spread of a mean over the corpus follows ("How close is close" below).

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
- **L**: R with every matrix in the file's layout (`--layouts file`), where R has every matrix
  that can have it in the device layout (`--layouts device`): the gap between the two extremes
  of the layout choice. The server's default, `measured`, takes one or the other per matrix, so
  L is the widest layout gap, not the change from one load to the next. Beside, not a bound.
- **RM1, RM2, RM3** (after review 2): R with the server's `--layouts measured`, three loads one
  after the other; RM2 and RM3 against RM1 are the difference the server shows from one load to
  the next ("From one load to the next" below).
- **F16, BF16, Q8, E4M3**: the candidates.
- A second R against R gives the floor: KL 5e-8, no flip (not bit for bit: about 1e-5 at the
  most in a row).
- **AR** (after review, on the build with main's kernels): A against R, so that A's loss is the
  same quantity as the candidates', KL(R || A) with R's margins deciding near ties. The first
  tables have KL(A || R) with A's margins in A's column; the two agree within 2 % on every text
  but tools (2.05e-2 against 2.53e-2), and AR's flips are A's (on tools 33 rather than 36 of
  them not near ties).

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
against R; the column A is R against A (KL(A || R), A's margins), the accepted level as first
measured, and AR the same level in the candidates' direction.

Mean KL(R || form), nats:

| Text | Rows | A (accepted) | AR | F16 | BF16 | Q8 | E4M3 | L |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| german | 5 141 | 1.73e-5 | 1.73e-5 | 1.65e-5 | 2.28e-5 | 1.33e-4 | 6.52e-4 | 2.34e-4 |
| english | 5 353 | 5.16e-5 | 5.20e-5 | 4.56e-5 | 8.06e-5 | 6.80e-4 | 5.90e-3 | 1.64e-3 |
| code | 5 371 | 8.04e-5 | 8.11e-5 | 6.86e-5 | 8.82e-5 | 2.12e-4 | 6.29e-4 | 3.78e-4 |
| tools | 5 330 | 2.53e-2 | 2.05e-2 | 2.60e-2 | 3.25e-2 | 8.58e-2 | 1.16e-1 | 1.03e-1 |
| tools, the assistant's turns | 323 | 9.88e-5 | 9.92e-5 | 1.15e-4 | 1.13e-4 | 4.10e-4 | 7.87e-4 | 4.36e-4 |
| long | 33 308 | 2.41e-5 | 2.40e-5 | 2.63e-5 | 3.07e-5 | 1.64e-4 | 6.29e-4 | 2.38e-4 |
| long, last quarter | 8 327 | 1.65e-5 | 1.65e-5 | 2.00e-5 | 2.18e-5 | 1.23e-4 | 5.37e-4 | 1.90e-4 |

The 99th percentile of the KL of a row:

| Text | A | F16 | BF16 | Q8 | E4M3 | L |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| german | 2.13e-4 | 1.83e-4 | 2.62e-4 | 1.72e-3 | 7.17e-3 | 2.13e-3 |
| english | 6.04e-4 | 6.41e-4 | 1.10e-3 | 1.01e-2 | 8.19e-2 | 2.24e-2 |
| code | 1.22e-3 | 9.39e-4 | 1.24e-3 | 2.76e-3 | 7.78e-3 | 4.68e-3 |
| long | 2.95e-4 | 3.27e-4 | 3.51e-4 | 1.96e-3 | 7.58e-3 | 2.32e-3 |

Flips against R, and in brackets those that are not near ties:

| Text | A | AR | F16 | BF16 | Q8 | E4M3 | L |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| german | 11 (0) | 11 (0) | 9 (0) | 12 (0) | 33 (0) | 64 (3) | 41 (1) |
| english | 5 (1) | 5 (1) | 7 (1) | 11 (1) | 33 (3) | 114 (56) | 56 (8) |
| code | 15 (1) | 15 (1) | 11 (0) | 19 (1) | 22 (1) | 50 (2) | 29 (1) |
| tools | 80 (36) | 80 (33) | 80 (36) | 97 (53) | 149 (100) | 248 (157) | 204 (128) |
| tools, the assistant's turns | 0 (0) | 0 (0) | 2 (0) | 1 (0) | 2 (0) | 3 (0) | 3 (0) |
| long | 63 (0) | 63 (0) | 56 (0) | 83 (0) | 187 (3) | 375 (11) | 237 (0) |
| long, last quarter | 16 (0) | 16 (0) | 17 (0) | 24 (0) | 49 (0) | 92 (2) | 61 (0) |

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

### How close is close

The thresholds compare one measurement of a form with one of A, with no margin. Read to the
letter, **f16 itself fails them**: criterion 1 on tools (2.60e-2 against A's 2.53e-2), the
assistant's turns (1.15e-4 against 9.88e-5) and long (2.63e-5 against 2.41e-5); criterion 2 on
English (7 flips against 5) and the assistant's turns (2 against 0); criterion 6 in the last
quarter of long (2.00e-5 against 1.65e-5, 17 flips against 16). A run repeated gives the same
numbers (R against R: KL 2e-8 to 1.5e-7, no flip), so the spread that matters is that of the
corpus: which rows happen to sit near a tie. After the review F16 ran again and AR for the
first time, with each row's KL and margin kept, and the text's blocks of 128 rows (a step each)
were resampled 10 000 times, paired (`scripts/band.py` in the notes), F16 against AR:

| Text | mean KL, F16 / AR | 95 % | flips, F16 less AR | 95 % | not near ties | 95 % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| german | 0.95 | 0.87 to 1.03 | -2 | -8 to +4 | 0 | 0 to 0 |
| english | 0.88 | 0.70 to 1.08 | +2 | -3 to +7 | 0 | 0 to 0 |
| code | 0.85 | 0.69 to 1.08 | -4 | -11 to +3 | -1 | -3 to 0 |
| tools | 1.26 | 0.63 to 2.41 | 0 | -20 to +20 | +3 | -8 to +15 |
| long | 1.09 | 1.02 to 1.18 | -7 | -21 to +8 | 0 | 0 to 0 |
| long, last quarter | 1.21 | 1.04 to 1.44 | +1 | -6 to +8 | 0 | 0 to 0 |

(The F16 run after the review, on main's kernels, wrote the same bytes to its `.rows` and `.gen`
files as the first, on the kernels with the measured forms.) So f16's flips and its KL on the
short texts are A's within the corpus's noise; on long it rounds a little more than the fast
products do, 1.1 to 1.2 times, outside that noise but far from the 2.6 to 13 times of q8. The
thresholds as written cannot rule on a form this near 1 times A: before they rule on one again
they need a tolerance taken from such an interval, which one being the owner's call. q8 is
outside any tolerance this band supports: its 2.6 to 13 times lie above the upper end of every
interval here (code 2.6 against 1.08, tools 4.2 against 2.41).

### From one load to the next

The server's default layouts (`measured`) are chosen at every load by timing both layouts of
each shape, and near-equal times fall either way. Three loads of R with `--layouts measured`
(15:49 to 15:55, one after the other, at a 1-minute load of 6.4, 3.4 and 2.6 from other work on
the machine) put 36, 59 and 38 matrices of the 4070 in the file's layout and 28, 36 and 31 of
the 3060, of 497 each. RM2 and RM3 against RM1, beside the forms against R:

| Text | AR | F16 | Q8 | L | RM2 | RM3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| *mean KL* | | | | | | |
| german | 1.73e-5 | 1.65e-5 | 1.33e-4 | 2.34e-4 | 6.02e-5 | 2.12e-5 |
| english | 5.20e-5 | 4.56e-5 | 6.80e-4 | 1.64e-3 | 2.85e-4 | 5.65e-5 |
| code | 8.11e-5 | 6.86e-5 | 2.12e-4 | 3.78e-4 | 1.24e-4 | 8.18e-5 |
| tools | 2.05e-2 | 2.60e-2 | 8.58e-2 | 1.03e-1 | 4.13e-2 | 2.35e-2 |
| long | 2.40e-5 | 2.63e-5 | 1.64e-4 | 2.38e-4 | 6.50e-5 | 3.35e-5 |
| long, last quarter | 1.65e-5 | 2.00e-5 | 1.23e-4 | 1.90e-4 | 5.11e-5 | 3.07e-5 |
| *flips (not near ties)* | | | | | | |
| german | 11 (0) | 9 (0) | 33 (0) | 41 (1) | 16 (0) | 13 (0) |
| english | 5 (1) | 7 (1) | 33 (3) | 56 (8) | 17 (0) | 11 (0) |
| code | 15 (1) | 11 (0) | 22 (1) | 29 (1) | 17 (0) | 12 (0) |
| tools | 80 (33) | 80 (36) | 149 (100) | 204 (128) | 105 (57) | 74 (33) |
| long | 63 (0) | 56 (0) | 187 (3) | 237 (0) | 103 (0) | 76 (0) |
| long, last quarter | 16 (0) | 17 (0) | 49 (0) | 61 (0) | 25 (0) | 18 (0) |
| *NLL change* | | | | | | |
| german | -0.00006 | -0.00014 | +0.00019 | -0.00043 | +0.00023 | +0.00001 |
| english | +0.00015 | +0.00023 | +0.00141 | +0.00136 | -0.00052 | +0.00002 |
| code | -0.00031 | -0.00041 | -0.00010 | -0.00039 | -0.00025 | +0.00023 |
| tools | -0.00905 | -0.00244 | -0.01365 | -0.00329 | +0.00597 | +0.00715 |
| long | +0.00000 | -0.00001 | +0.00010 | +0.00035 | +0.00009 | +0.00014 |

So two loads of the server differ by 1.0 to 5.5 times A's loss in mean KL (RM3 1.0 to 1.9
times, RM2 1.5 to 5.5 times), with every flip of prose, code and the long prompt at a near tie,
and their greedy texts part only at near ties (German after 102 and 35 tokens, margins 0.054
and 0.009). f16's mean KL and flips lie inside that range, below RM2's on every text; its one
flip in English that is not a near tie (A has it too) has no counterpart in RM2 or RM3. q8 lies
outside: against the larger of RM2 and RM3 its mean KL is 1.7 (code) to 2.5 (long) times, its
flips 1.3 to 2.1 times, it has flips that are not near ties where neither load has any
(English 3, code 1, long 3), and its NLL moves 0.00141 nats on English against at most 0.001
and 0.01365 on tools against 0.00715. (RM2 and RM3 are measured against RM1, the forms
against R; both bases are R's merges and products, with other layouts.)

## Speed

`qwen35_run` at the same settings (`--layouts device`, `--context 9300`, the profile on): steps
of draft windows of 1, 8 and 16 rows at 1 000 cells (median of 64 steps; the first row of each
accepted, as the conductor's warm-up measures them) and a prompt of 8 192 tokens in steps of 512
rows (the second pass). Alternating runs, two rounds (f16, q8, f32 with peer access, then the
same through the host; the second round q8 first, f32 last in each route in both), each started
at a 1-minute load below 1.5 (1.17 to 1.47). The load was checked at the start only: another
agent built on the machine between runs, and all 13 kept runs (14 ran, one is replaced below)
ended at a 1-minute load of 1.55 to 2.32 (the 5-minute load 2.0 to 5.3 in rounds 1 and 2). The
two runs of a form agree within 0.3 ms, so the rise did not show. The wire forms of one size
take the same time, so e4m3 is q8's and bf16 is f16's; they were not run. These runs had the
measured forms in the kernels, f16 among them; "The kernels" below measures main's f16 against
it.

Milliseconds per step, both rounds, and below each route main's f16 from the A/B after the
review ("The kernels"):

| Route | Wire | 1 row | 8 rows | 16 rows | 8k prompt, tokens/s |
| --- | --- | ---: | ---: | ---: | ---: |
| peer | f32 | 26.92, 26.91 | 35.90, 35.75 | 49.89, 49.80 | 1021, 1021 |
| | f16 | 26.36, 26.36 | 32.48, 32.30 | 42.50, 42.23 | 1275, 1278 |
| | q8 | 26.15, 26.15 | 30.80, 30.82 | 39.57, 39.82 | 1332, 1328 |
| | f16, main's kernels | 25.88, 25.88, 25.91 | 31.88, 31.86, 31.88 | 42.03, 42.04, 42.09 | 1284, 1284, 1283 |
| host | f32 | 28.81, 28.79 | 39.49, 39.48 | 53.23, 53.05 | 983, 984 |
| | f16 | 28.49, 28.49 | 35.24, 35.29 | 45.10, 45.23 | 1257, 1257 |
| | q8 | 28.54, 28.54 | 33.38, 33.40 | 41.47, 41.48 | 1327, 1324 |
| | f16, main's kernels | 28.06, 28.04, 28.01, 28.05 | 34.80, 34.75, 34.69, 34.78 | 44.89, 44.87, 44.91, 44.85 | 1264, 1262, 1261, 1260 |

The first round's f16 run through the host met another agent's build halfway (a load of 12.5
at its end; 144 ms for 16 rows) and is replaced by a third round of f16 and q8 through the host
(14:03, load 1.17 and 1.32; q8 28.55, 33.31, 41.34 ms and 1325 tokens/s).

The merges' share of a step on each card (the profile's `Exchange` and `Wait`: the link and the
wait for the other card), ms, the first peer round, RTX 4070 / RTX 3060:

| Wire | 1 row | 8 rows | 16 rows | a 512-row prompt step |
| --- | ---: | ---: | ---: | ---: |
| f32 | 3.39 / 4.44 | 10.52 / 9.66 | 20.49 / 16.47 | 218.4 / 118.7 |
| f16 | 2.83 / 3.94 | 7.07 / 6.39 | 13.12 / 9.47 | 136.2 / 31.9 |
| q8 | 2.64 / 3.86 | 5.45 / 5.04 | 10.23 / 6.71 | 121.2 / 26.7 |

In a prompt step the 4070's `Wait` (about 118 ms of 136 at f16) is mostly its wait for the 3060,
not the link: the 3060 holds the smaller share of the weights (0.375) and is still slower on it,
303 ms of weight products in a 512-row step against the 4070's 222 (`speed2/r1-main-peer.log`).

So against f16 in the same kernels, q8 saves 0.2 ms of a one-row step (0.8 %), 1.6 ms of 8 rows
(5 %), 2.7 ms of 16 rows (6 %) and makes the 8k prompt 4 % faster with peer access; through the
host 1.9 ms of 8 rows, 3.6 ms of 16 rows (8 %) and 5 % of the prompt, but its one-row step is
0.05 ms slower (28.54, 28.54, 28.55 against 28.49, 28.49 ms: 0.2 %, outside the 0.01 ms in which
the runs of a form agree there). So even against f16 in the same kernels, criterion 7 holds for
q8 with peer access only. Decode with the model's drafts verifies windows of mostly 5 or 6 rows
([`kernel-profile.md`](kernel-profile.md)): about 1 ms of a 35 ms step, 3 %. f16 itself, against
f32 in the same kernels, saves 0.6 ms at one row, 3.5 ms at 8 rows, 7.5 ms at 16 and a fifth of
the prompt's time.

Against main's f16, which is 0.4 ms faster at one row (below), q8 as measured saves 1.1 ms of 8
rows (3 %), 2.4 ms of 16 (6 %) and 3.6 % of the prompt with peer access, and 1.4 ms, 3.5 ms (8 %)
and 5 % through the host; its one-row step is 0.3 ms (peer) and 0.5 ms (host) slower. A q8
compiled apart would win back some of that, as main's f16 did; that was not measured.

### The kernels

For the measurement bf16, e4m3 and q8 were branches on the form inside the three kernels the
server runs. Review 1 found that this cost the f16 path registers (`cuobjdump
--dump-resource-usage`, sm_86 and sm_89): `ares_partial_to_wire` 40 on main, 51 and 48 with the
forms; `ares_merge_wire` 58, 65 and 61; `ares_merge_push` 76, 80 and 78. So every "f16" above is
f16 in kernels that main does not have. The forms are out again, and the kernels built from
this branch are main's: `layers.fatbin` is byte for byte the one of main's sources, and the
three kernels' SASS is the same as that of a build of main 0a8ffef5. The f16 logits of the
quality runs are the same bytes in both builds.

What the forms had cost, as an A/B of the two builds at f16 (`qwen35_run`, the settings above,
alternating in three rounds with peer access and four through the host, each started at a
1-minute load of 1.17 to 1.46 and ended at 1.42 to 2.28; one run that found 6.34 at its start
was not run and is repeated as round 4), ms per step:

| Route | Kernels | 1 row | 8 rows | 16 rows | 8k prompt, tokens/s |
| --- | --- | ---: | ---: | ---: | ---: |
| peer | main | 25.88, 25.88, 25.91 | 31.88, 31.86, 31.88 | 42.03, 42.04, 42.09 | 1284, 1284, 1283 |
| | with the forms | 26.29, 26.33, 26.32 | 32.46, 32.41, 32.40 | 42.46, 42.36, 42.35 | 1280, 1277, 1275 |
| host | main | 28.06, 28.04, 28.01, 28.05 | 34.80, 34.75, 34.69, 34.78 | 44.89, 44.87, 44.91, 44.85 | 1264, 1262, 1261, 1260 |
| | with the forms | 28.49, 28.49, 28.47 | 35.19, 35.19, 35.26 | 45.06, 45.10, 45.15 | 1259, 1255, 1255 |

The forms made the server's f16 0.4 ms (1.6 %) slower at one row, 0.4 to 0.6 ms at 8, 0.2 to
0.4 ms at 16 and 0.5 % in a prompt, every gap outside the spread of a build's runs (at most
0.11 ms). The merges' share on the RTX 3060 (`Exchange` and `Wait`) went down by 0.25 to 0.55
ms of that. Logs: `speed2/` of the notes; the earlier rounds `speed/`.

## Decision

By the thresholds, **nothing new is built; the merges stay f16, with no option.**

- **q8** is faster at 8 and 16 rows and in a prompt, but its one-row step is slower (0.05 ms
  through the host against f16 in the same kernels, 0.3 to 0.5 ms against main's f16), so 7
  fails too, and it fails 1 to 4: its mean KL is 2.6 (code) to 13 (English) times the
  accepted level, it has 1.5 (code) to 6.6 (English) times A's flips, three flips in English
  and three in the long prompt that are not near ties (A: one and none; the widest 0.46 and
  1.19 logits), and English's NLL moves 0.0014 nats. 13 times is more than the four times an option would allow,
  so it is not an option either. Its greedy texts are R's.
- **e4m3** is q8's speed at three to nine times q8's loss (English: 56 flips that are not near
  ties, the widest 1.5 logits). Not built.
- **bf16** costs 1.1 to 1.6 times the accepted level with nothing to gain: the bytes of f16.
  Not built.
- **f16**, what main runs, does not pass the thresholds as written: it misses 1, 2 and 6 by
  amounts of the corpus's noise on every text but long, and on long rounds 1.1 to 1.2 times as
  much as the fast products ("How close is close"). Every greedy text is R's. It stays as the
  state of main, not because it passes: f32 merges cost 0.6 ms of a one-row step, 3.5 of 8 rows,
  7.5 of 16 and a fifth of a prompt, for a loss of A's size, and #59 accepted that size.

**What q8 would cost, against what the server already does.** The first write-up said q8's loss
was below L's on every text and smaller than what the server shows from one load to the next,
and that q8 would pass 1 to 6 with that as the bar. Both were wrong (review 2):

- Against L, q8 still fails 3 (three flips in the long prompt that are not near ties, where L
  has none) and 4 (English +0.00141 against L's 0.00136; tools -0.01365 against -0.00329), and
  its KL in the tools text's last quarter (1.62e-1) is above L's (1.47e-1).
- L is not the difference from load to load: it is the gap between the two extremes of the
  layout choice, and the server's `measured` layouts sit between them. Measured, two loads of
  the server differ by much less ("From one load to the next"), and against that q8 fails 1 to
  4 and 6.

So no measured bar lets q8 in. As a cost: a q8 in a kernel of its own would, if its one-row
step were not slower than main's f16 (as measured it is, by 0.3 to 0.5 ms), gain 6 to 8 % of
16-row windows, 4 to 5 % of prompts and, estimated from 1 and 8 rows, about 2 % of decode with
drafts, at 1.4e-4 to 6.8e-4 nats a token of KL on prose and code: 2.6 to 13 times the loss of
the fast products and about twice the difference between two loads of the server.

The three forms are not in the kernels (see "The kernels"): to measure them again, on other
cards or links, start from commit 2026be92 or f0e00c70 of `exp/merge-bits`, and compile each
form as a kernel of its own so that f16 keeps main's code. Two gaps review 1 found there: the
blocked forms turned NaN into finite values (the block's maximum drops NaN), so a device that
fails mid-step would no longer show, and `mesh_merge` tested them only at d = 1024, one chunk a
thread, where the 27B's 5120 has five. The server's path is main's: the same kernels, the same
buffers in VRAM and the same load. An 8-bit form would shrink the
exchange buffers by 44 % (a few MiB on each card at 512 rows) and change no load time.
