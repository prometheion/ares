# Experiments: speculation

Dated measurement logs, moved here verbatim on 2026-11-24 from the architecture document (now [`../architecture/`](../architecture/overview.md)) and from the former `OPEN.md`. They are not kept current: each names its date, build and machine.

## The chain in a step of its own, measured (2026-11-15 and 2026-11-16)

Measured 2026-11-15, the build before this work against the build with it,
back to back, on a machine that other work kept at the load averages given;
every number is an indication.

*Qwen3.8-27B* (tensor split 0.625 / 0.375, `qwen35_run --engine 8 --generate
300`, the fork's draft vocabulary, most probable token; tokens per second for
German prose, English prose, new code, the rewrite of a file, and a second
question of each of the first three):

| Run (load average) | before | with |
| --- | --- | --- |
| 1 (17 to 29) | 87.4, 93.8, 88.1, 139.6, 91.4, 89.7, 96.5 | 88.1, 94.6, 85.1, 139.2, 92.5, 94.5, 101.0 |
| 2 (13 to 45) | 71.4, 75.7, 74.9, 131.1, 77.2, 76.4, 84.9 | 67.6, 72.4, 72.6, 108.3, 73.6, 80.8, 91.3 |
| 3 (10 to 18) | 86.4, 92.3, 87.0, 143.9, 91.5, 91.7, 96.8 | 86.3, 94.4, 87.5, 150.0, 91.5, 91.2, 98.9 |

(Runs 1 and 2 priced a size at the second smallest of its last five steps,
run 3 is the rule above.) The two builds are not told apart. What changed is
inside: the windows verify 1 to 7 drafts where they verified 3 to 5 (German,
run 1: 4, 14, 16, 12, 26, 22 and 1 windows of 1 to 7 drafts, before 72 of 4
and 21 of 5), a step gives 3 % more tokens (3.06, 3.23 and 2.86 against 2.97,
3.16 and 2.75) and takes 1 to 7 % longer, because the device thread waits for
the picks of a link before it enqueues the next. Of the 290 to 490 links
asked for in a request 11 to 26 % were not made. The block's probability says what
the average cannot: of the drafts it gave 0.94 and more, 140 of 146 were
accepted (German) and 148 of 154 (the second code question), of those
between 0.25 and 0.56 25 of 67 and 20 of 49. The gain is not there until a link can end without a wait
of the host.

With the tool's process stopped for 250 ms once a second while it generates
(32 to 39 stops a run, one step in thirty late by ten times its length), the
build before this work verifies windows of 1 to 3 drafts where it verified 4
and 5 (German: 27, 43, 38, 8 and 6 windows of 1 to 5 drafts) and gives 59.6,
68.6, 64.0, 104.3, 71.0, 61.5 and 76.6 tokens per second (load 8); the build
with it keeps its windows (German: 8, 10, 23, 38, 5, 5 and 9 of 1 to 7) and
its table (28.4 to 35.9 ms for 1 to 8 rows after the run, 24.6 to 30.3
undisturbed) and gives 58.2, 49.2, 55.6, 83.0, 58.6, 58.9 and 63.0 at a load
that rose to 22 during the run: its steps were 10 ms longer, which the load
or the waits for the links under it account for, not the table. An earlier
pair at loads of 17 to 45 gave 64.6, 53.2, 62.7, 103.3, 64.5, 69.2, 73.1
before and 67.5, 65.7, 58.0, 96.3, 69.1, 67.0, 74.2 with.

Measured 2026-11-16 with the chain in a step of its own (and the round cut
by the drafter's probabilities), against `main` before it (`a2c3834`), the
same tool and settings, three pairs back to back at loads of 1 to 14; tokens
per second for the same seven requests:

| Run | `main` | with the step that only drafts |
| --- | --- | --- |
| 1 | 86.4, 94.4, 86.8, 143.8, 92.2, 90.5, 96.8 | 88.3, 92.9, 88.0, 138.6, 91.4, 96.9, 100.6 |
| 2 | 85.6, 81.8, 87.0, 133.9, 91.8, 89.8, 94.6 | 89.0, 94.7, 87.2, 149.8, 96.7, 97.2, 102.0 |
| 3 | 87.3, 91.8, 87.2, 139.4, 91.9, 90.9, 97.5 | 89.8, 93.1, 88.4, 139.4, 92.0, 95.3, 103.9 |

The means are 1 to 7 % higher (German 89.0 against 86.4, English 93.6 against
89.3, the rewrite 142.6 against 139.0, the second code question 102.2 against
96.3), within the spread of single runs for most requests and above it for
none on the side of `main`. The tokens per step are those of `main` (2.7 to
3.7, 4.8 to 5.7 for the rewrite) with shorter steps: the drafter made 3 to 6
links a round where `main` made 4 to 6, 4 to 26 % of the links asked were not
made, and the round verified all but 1 to 5 % of the drafts made. A chain is
priced at 2.0 ms for one link and 10.3 for seven, the step that only drafts
included.

*Qwen3.8-Flash-Next* through the server, on 2026-11-15, before the chain was a
step of its own and the block's experts resident (both cards on every layer,
`--ram 8G`, `--drafters` the block's file, three questions of 300 tokens asked
three times over, thinking off): the server chose windows in every request,
from the first on, of 1.7 to 3.7 tokens a step, and 47 to 98 % of their drafts
were accepted. It was slower for them:

| Tokens per second, German, English, code | round 1 | round 2 | round 3 |
| --- | --- | --- | --- |
| with the MTP block (load 15 to 19) | 17.9, 18.5, 15.9 | 24.0, 23.8, 21.9 | 55.1, 27.0, 23.1 |
| without (load 9) | 34.8, 29.0, 19.9 | 38.5, 35.1, 23.3 | 39.7, 39.3, 26.0 |

A step with a window reads 9 to 56 experts from the file where a step of one
row reads 3.5 to 16, and a window step of 1.7 tokens takes 96 ms where a row
takes 29. Two things the price of a window does not say here: the dearest of
its last eight steps is left out, and on this model that step is not late,
it is the one that fetched; and the experts a window brings into the tiers
push out what the next steps need, which no step is charged for. The build
before this work chose windows in seven of nine requests of the same run and
was no faster (28.9, 14.1, 8.6; 11.8, 12.6, 10.6; 12.9, 18.6, 14.6 at loads
of 20 to 42). What came of it on 2026-11-16 follows.

**What made the MTP block of Flash-Next pay** (2026-11-16, RTX 4070 and RTX
3060, both on every layer, `--ram 8G`, thinking off, greedy, 200 tokens of
German prose, English prose and code, each prompt twice; the machine was
shared with other agents' builds and servers all night, at load averages of
5 to 45 that changed within a run, so only what ran side by side is
compared; the runs are in `/var/tmp/ares-prices/out2` of the work's notes):

- *The block's experts resident.* A link of the chain takes 1.4 to 1.8 ms (the
  prices at load: 1.4, 2.7 and 4.1 ms for one to three links), where it took
  5.4 to 8.1 with the block's experts in the tiers. They take 675 MiB of the
  RTX 4070: 13 344 slots of the model's experts without the block, 12 816
  with it.
- *A draft row that never waits for the file*, as first built, left nearly
  every draft row: at `--ram 8G` a quarter of the experts are only in the
  file, a row reads one to three of them a token on known text and up to
  sixteen on new text, and a row that is left takes no draft. The block's
  first drafts were accepted 2 times of 106 (they are right about nine times
  in ten), and the server gave 3.3 to 11.7 tokens per second.
- *Never leaving a row* brought the acceptance back (284 of 329 first drafts,
  1.3 to 3.4 tokens a round), and was slower than no drafts (7.9, 8.0 and
  5.5 tokens per second on new text at a load of 27 against 15.1, 13.4 and
  8.9 at 36) until the step that only drafts stopped doing the store's work
  between steps (the heat's decay, the RAM tier that grows a piece, the
  promotions) a second time per round, and read the rows of the n-gram
  table the round needs while the conductor decides: then 27, 30 and 18
  tokens per second on new text and 35, 43 and 27
  the second time, at a load of 15, where the server without the block gave
  23, 21 and 16, and 29, 28 and 23 at a load of 17.
- *Leaving a row without reading ahead* what it was left without only moved
  the read to the next round, whose first row is most often the left row's
  token and then waits for the same experts alone in its layer: rounds of
  1.6 to 2.6 tokens took 100 to 150 ms. With the read started as a guess the
  rounds are as fast as without drafts while rows are left.
- *The rule as it stands* (a row waits while it is worth it, what it is left
  without is read ahead): one server with the block, every prompt asked with
  drafts and with `"draft": false` one after the other, the order turned every
  round (so that the load is the same and each comes first as often), load 5
  to 9: with drafts 32.1, 35.6, 26.0 / 46.1, 66.6, 52.3 / 43.3, 45.8, 33.5 /
  52.2, 52.0, 62.7 tokens per second, without 39.9, 41.7, 37.6 / 32.2, 30.6,
  24.5 / 43.8, 45.0, 41.3 / 38.3, 39.0, 25.9 (German, English, code; rounds
  1 and 3 asked with drafts first). The mean over the rounds is 43.4, 50.0 and
  43.6 with drafts and 38.6, 39.1 and 32.3 without: 12 to 35 % more. Whichever
  request comes second finds the tiers filled by the first, and from the
  second round on the n-gram drafter has the whole reply, which only
  the request with drafts uses; the first round is the plainest case, and
  there the request with drafts, coming first, was the slower.

Two servers of the final build started one after the other, with the block and
without it (200 tokens, the three prompts twice; the load is the run's; the
first pair's server without the block ran while another agent's build took
the machine to a load of 30 and is shown for what it is):

| Tokens per second, German, English, code | first time | second time |
| --- | --- | --- |
| without the block, pair 1 (load 30 to 33) | 8.9, 9.5, 7.7 | 19.7, 15.4, 13.9 |
| with the block, pair 1 (load 12) | 30.4, 35.2, 25.0 | 63.8, 29.6, 29.7 |
| without the block, pair 2 (load 12 to 15) | 21.9, 20.3, 13.1 | 29.3, 23.4, 16.9 |
| with the block, pair 2 (load 16 to 17) | 21.2, 30.9, 16.4 | 30.0, 27.4, 27.9 |
| without the block, earlier build, same rule (load 12) | 32.8, 27.3, 16.7 | 30.2, 33.6, 22.4 |

With the block a round gives 1.3 to 1.9 tokens on a text the first time and
1.8 to 3.6 the second, when the n-gram drafter has the earlier reply; 36 to 90 % of
the drafts verified are accepted, fewer than the block is right (about 85 %
of its first drafts), because a row the store leaves is not accepted. The
second pair, the only one at about the same load, gives with the block 3 %
less to 52 % more the first time (German, English, code: -3, +52, +25 %) and
2 to 65 % more the second, and the first pair's server with the block is the
fastest run of all.

*One card* (the RTX 4070 alone, the same build and settings, one pair at a
load of 7 to 10): without the block 9.6, 8.9 and 6.2 tokens per second the
first time and 11.4, 11.0 and 7.2 the second, with it 7.5, 7.8 and 5.2 and
10.6, 7.3 and 5.7: 7 to 34 % slower. A third of the experts have a VRAM slot
there, a step of one row reads 45 to 100 experts from the file, a round with
drafts 100 to 260, and the block's experts take 675 MiB of the 11 GiB. What
the conductor's prices do not see is what a window's reads cost the steps
after it (the experts it brings push out others, and its reads ahead queue
before theirs); see #247.

*How far from Strata.* Strata's log on this machine has 12 to 76 tokens per
second with drafts, median 55, for 128 tokens (`/var/tmp/ares-survey/strata-speculation.md`).
The runs above with the block lie between 16 and 64, the second request of a
text at 28 to 64. What separates the two is the file: Strata runs with no
RAM copy but 23.6 GiB of page cache for a file set of 28.5 GiB, so nearly
every expert that is in no VRAM slot is in RAM, while `--ram 8G` leaves a
quarter of the experts only on the SSD, where a read takes 2.5 to 10 ms on a
busy machine; a row of new text reads one to sixteen of them a token. Strata
also skips the weakest missed experts (tail skip, on by default, which
changes the text) and computes misses on the CPU from the page cache
without a copy. With a tier that holds every expert that has no VRAM slot
(about 16 GiB, see "What the gap between 17 and 22 ms is made of") the file
is read only for an expert's first use, and a draft row then never waits.

## The n-gram drafter, measured (2026-11-10)

Measured 2026-11-10 by replaying this repository's own text (153 000 tokens
of documentation, 629 000 of Rust, 598 of German; vocabulary of Qwen3.5), a
proposal counted as accepted as far as it equals the text. No model ran, and
the tokens per second are computed from the step cost of Qwen3.8-27B on the
development machine (33 ms and 1.1 ms per row, 29.3 tokens/s without
drafts), drafts of at most 16 tokens:

| Text and replay | last 3 tokens, per request | n-gram drafter, shared corpus, length by confidence |
| --- | --- | --- |
| English, written from nothing | 0.19 proposals per token, 0.98 accepted per proposal, 2.78 wasted rows per token, 32.3 tokens/s | 0.32, 0.72, 0.79, 36.7 tokens/s |
| English, the prompt written again with edits | 0.14, 5.91, 1.37, 121 tokens/s | 0.08, 11.7, 0.24, 223 tokens/s |
| English, a file an earlier request wrote | 32.0 tokens/s (it knows one request) | 223 tokens/s |
| Rust, written from nothing | 0.16, 1.65, 2.23, 36.1 tokens/s | 0.41, 1.07, 1.41, 46.9 tokens/s |
| Rust, the prompt written again with edits | 0.11, 7.72, 0.89, 147 tokens/s | 0.08, 12.1, 0.25, 223 tokens/s |
| German, the prompt written again with edits | 0.06, 15.1, 0.03, 240 tokens/s | 0.07, 13.2, 0.06, 238 tokens/s |

The gain in copied text comes from taking the right place: the last three
tokens often end several places, and a match of the last three continues the most
recent one. In text written from nothing the automaton proposes more often
and is wrong more often per proposal; it pays only because the confidence
cuts those drafts short (with every draft at full length it gives 30.5
tokens/s on English, less than the match of the last three). The German sample is two
short files and says nothing about German: there the confidence, which was
measured on English and code, cuts drafts that would have been accepted (238
against 256 tokens/s at full length). On the host a token costs about 0.2
microseconds to read and a draft 0.4, eight and thirty times what the match of
the last three costs; a long prompt is therefore read into the corpus as its rows
are committed, not at once.

## The MTP driver, measured (2026-11-17)

Measured 2026-11-17, `main` before the driver against the driver, in alternation,
loads 2 to 6. The 27B on two cards (tensor split, no draft vocabulary, the seven
requests of `qwen35_run --engine 8` with 200 tokens each): 75.1 and 74.6 tokens/s
on the mean of two runs each; a link takes 1.48 ms on the device (1.50 with exact
products) and 2.5 to 2.6 ms per link of a step that drafts in the engine on both
builds (the driver's step that drafts also follows the accepted rows of the round
before). Under a layer split without a draft vocabulary a link reads the whole
output head on the last card: 4.70 ms a link through the runtime on the RTX 3060.
Flash-Next (two cards, `--ram 8G`, the server, twelve requests of German, English
and code each): a link takes 1.38 to 1.40 ms where it took 1.65 to 2.02 with the
host's wait for every pick, and 0.85 to 0.88 ms with the draft vocabulary of
66 343 tokens; 39.0 tokens/s on the mean against 41.1 before (requests from 31 to
59), 39.3 with the vocabulary. With cheaper links the conductor verifies more of
the block's drafts, at a lower rate (the first link's: 54 to 58 % against 63 to
71 %). The DFlash drafter's step that only drafts takes 5.19 ms with the whole
head and 3.03 ms with the vocabulary (`qwen4exp_runtime`); the replies with
drafts are the replies without, with the vocabulary too.

## The draft policy on the 27B, measured (2026-11-11)

Measured 2026-11-11 with the policy on Qwen3.8-27B (tensor split 0.625 / 0.375,
`qwen35_run --engine`, 400 tokens per request through the chat template with
the fork's `reasoning_effort`, the fork's draft vocabulary, most probable
token and sampled with temperature 1, top-k 20, top-p 0.95; the machine at a
load of 12 to 20 from other work). "Today" is the build before this work with
at most three drafts, which is the policy with a window of 4 rows less the
price table and the per-position estimates:

| Tokens per second | no drafts | today | window 4 | window 8 | window 16 |
| --- | --- | --- | --- | --- | --- |
| German prose, greedy / sampled | 38.4 / 40.3 | 78.9 / 77.1 | 79.0 / 78.8 | 79.1 / 85.7 | 76.6 / 75.4 |
| English prose | 40.7 / 40.3 | 73.4 / 74.5 | 83.3 / 67.5 | 86.2 / 70.6 | 87.3 / 69.4 |
| New code | 40.6 / 40.1 | 83.8 / 79.1 | 80.2 / 76.8 | 78.8 / 78.3 | 80.1 / 80.3 |
| A rewrite of a given file | 40.5 / 39.9 | - | 111.0 / 108.7 | 142.3 / 147.8 | 137.7 / 144.5 |

(The numbers without drafts are through HTTP, the others from the tool, which
runs the same engine; the run to run spread of a cell is about 5 %.) The
windows of 4 and 8 rows differ where text is copied: the rewrite verifies
chains of 7 links in six steps of ten and of 6 in three (the MTP block is
right 0.85 to 1.00 at each of the seven positions there, the n-gram drafter as well)
and gains 28 to 36 % over 3 links, with 5.6 tokens a step against 3.6. Prose
and code gain nothing from a longer chain: their MTP block is right 0.6 to
0.8 at each position, so the chance of a whole chain falls with its length
(0.7 to the fifth is 0.17), and the policy chooses chains of 3 to 6 from the
price it measured (a link of the chain costs 1.5 ms, a row a fraction of a
millisecond, next to the 25 ms of the weights). English prose gains 13 to 17 %
greedy over three links; the sampled cells are within the spread. A window of
16 rows is no better than one of 8, so the second launch of the weight
kernels that a ninth row costs does not pay for the room it takes (VRAM for
another 8 rows of every sequence); this is the measurement behind the default
of 8. The study's prediction of +20 % on new code from chains of 7 links did
not appear: the code question's drafts are right 0.72, 0.74, 0.65, 0.67 and
0.70 at the first five positions, and the policy stops at 5.

Adaptive draft length did not pay off in the llama.cpp fork (a few percent up
for English and code, a few percent down for German). Two of its costs there
do not exist here: a new batch shape built a new graph (about 18 ms, and 26
MiB of VRAM per GPU for each cached shape), and a rejected draft past the
rollback rows forced a replay. Measured on this engine, the gain over three
links is where text is copied (the rewrite) and for English prose, and zero
or inside the spread for German and code; nothing is lost where it does not
pay, because the policy drafts what the price and the acceptance say pay.

## The DFlash drafter, measured (2026-11-16)

**Measured** (2026-11-16, tensor split 0.625 / 0.375, `Q4_K_S`, `q5` K and V, a context of 16384,
the draft vocabulary, windows of 8, `qwen35_run --engine` with the speculation's seven requests of
300 tokens, thinking on; load 4 to 22; `/var/tmp/ares-drafters/out`, means of the runs in brackets):

| request | ngram + MTP block (3 runs, load 4 to 6) | ngram + MTP block + DFlash (3, load 11 to 22) | ngram + DFlash (3, load 5 to 21) |
| --- | ---: | ---: | ---: |
| german | 89.4 (2.92) | 85.9 (3.07) | 90.6 (3.07) |
| english | 86.3 (2.81) | 106.7 (3.83) | 113.2 (3.83) |
| code | 88.5 (2.87) | 88.0 (3.11) | 94.0 (3.15) |
| rewrite | 148.6 (5.51) | 164.4 (6.30) | 177.6 (6.43) |
| german2 | 94.5 (3.18) | 94.2 (3.30) | 98.2 (3.30) |
| english2 | 94.5 (3.05) | 90.8 (3.14) | 95.3 (3.18) |
| code2 | 102.6 (3.61) | 120.1 (4.27) | 123.9 (4.27) |

Tokens per second (tokens per step). The second column holds a run whose load rose from 11 to 33
while it ran (74.7 to 144.2 tokens per second); without it the column is within 2 % of the third.
Over the MTP block alone the drafter gains +1, +31, +6, +20, +4, +1 and +21 % (tokens per step
+5 to +36 %), and loses nowhere: the policy takes it where it pays. The DFlash drafter's drafts are
accepted 0.78, 0.78, 0.74, 0.74, 0.81, 0.81 and 0.85 of the times each position is reached (1303 of
1666 first drafts).

- The drafter is right where the study counted it: tokens per step on these reasoning texts
  3.07 / 3.83 / 3.15 (German, English, code question) against the study's 3.25 / 4.27 / 3.32 for its chain of 7 on the fork's texts
  (`REPORT.md` 3.4, the three questions); the first draft is accepted 0.72 to 0.82 of the time,
  every later one 0.6 to 0.9 of the times it is reached. With both drafters the policy took the
  DFlash drafter for nearly every window (the G-text test: 38 of 38 drafting rounds).
- The step that only drafts costs 4.2 to 5.5 ms with the drafter (its warm-up curve), against the
  study's estimate of 3.9 ms and the fork's 12.5 ms; the inject adds its products to every step
  on the drafter's device (98 MiB of weights for the 27B's file, about 0.3 ms).
- VRAM on the RTX 4070 (the drafter's device): weights 1079.6 MiB, rings 80.6 MiB (two slots),
  scratch 107.9 MiB, records 0.3 MiB: 1.24 GiB. At a context of 32768 `qwen35_run` (which sizes
  its pool without the drafter) is refused by the device's ledger: "cannot reserve 1.05 GiB for
  'dflash drafter: weights': 976.4 MiB free of 11.23 GiB"; the server's plan counts the drafter
  and shrinks the pool instead.
- Exact: the 27B's text with DFlash drafts is the text without them, alone and next to the draft
  block, greedy and sampled (`qwen35_mtp_runtime.rs` exact products; the server's
  `with_the_dflash_drafter_the_reply_with_drafts_is_the_reply_without` with the fast kernels, three
  questions of 300 tokens). Flash-Next (two cards, both on every layer, every miss uploaded) writes
  with them what it writes without, 3.0 tokens a step, the first draft accepted 14 of 18.
- Flash-Next on two cards with `--ram 8G` (the server, German, English and code of 200 tokens, two
  rounds; tokens per second of generation, round 1 / round 2, load 4 to 15):

  | request, round | MTP block (2 runs) | MTP block + DFlash (2) | DFlash (2) |
  | --- | ---: | ---: | ---: |
  | German, 1 / 2 | 27.2 / 36.8 | 26.4 / 41.4 | 31.1 / 37.4 |
  | English, 1 / 2 | 32.5 / 38.2 | 31.9 / 45.9 | 33.3 / 51.4 |
  | code, 1 / 2 | 19.9 / 31.6 | 22.4 / 32.2 | 24.9 / 38.5 |

  The runs with the MTP block alone ran at a load of 11 to 13, those with the drafter alone at 4
  to 5. The runs
  spread as the speculation's did (the tiers warm in round 1, and other agents' builds moved
  the load by a factor of two within a run); the order of the means is the measurement, not the
  per-request numbers.

## The MTP block of Flash-Next on two cards, measured (2026-11-16 and after the rebase)

The MTP block is in `main` (`--drafters <file>`): exact. Measured 2026-11-16 on two cards
with `--ram 8G` (the runs are in "What made the MTP block of Flash-Next pay" in
`speculation.md`): with the block 21 to 35 tokens per second on new text and 27 to 64 the
second time, against 13 to 22 and 17 to 29 without it at about the same load; one server
asked with and without drafts in turn gave 12 to 35 % more with them on the mean. On one
card (the RTX 4070, a third of the experts in VRAM) the block makes it 7 to 34 % slower.
What is left is the file: at `--ram 8G` a quarter of the experts are only on the SSD, and a
row of new text reads up to sixteen of them a token (Strata's 56 tokens per second run with
the file in the page cache). Measured again after the rebase onto the shared model layer
(machine load 15 to 22 from other builds): one server asked with and without drafts in turn,
twelve requests each, gave 13 % more with them on the mean (German 8, English 5, code 30);
single requests ranged from 46 % slower to 157 % faster, and servers started one after the
other differed more by the load than by the drafts.

## The drafters in four and two bits, chosen at load, measured (2026-12-01)

What the first load of a drafter took and chose, one run of each kind (RTX 4070 and RTX 3060, `--context 8192`; the
load average is in brackets). The drafters were fetched whole by range requests beforehand except for their last 40 to
48 MiB, which the server fetched (so the resume, the checksum and the redirects were the server's, the whole download was
not). It is a check of the path, not a comparison of builds.

| Model and drafter | Written Q4, Q2 (time, off by) | Right drafts of three: first candidate, Q2, Q4 (chains) | Kept | First start | Second start |
| --- | --- | --- | --- | --- | --- |
| 27B UD-Q4_K_S by path, both cards, its own block (0.7) | 228 MiB (6.6 s, 7.6 %), 133 MiB (11.7 s, 31.3 %) | as it is 1.17 (528); 1.03 (564); 1.15 (533) | Q4, 228 of 335 MiB | 68 s of trials and 19 s of writing | 22 to 23 s (page cache cold) |
| 27B UD-IQ2_XXS by name, RTX 3060, `mtp` fetched (1.4) | 228 MiB, 133 MiB (27 s and 12 s, with the machine at work) | Q4 1.13 (537); Q2 1.02 (565) | Q4, download removed | 150 s | 18 s |
| the same with `dflash` fetched (0.3) | 1.01 GiB (57 s), 603 MiB (77 s) | Q4 1.70 (566); Q2 1.46 (621) | Q4 | 307 s | 26 s |
| Flash-Next Swift IQ2_XS by path, both cards, `--ram 8G`, `mtp` fetched (0.5) | 1.41 GiB (47.7 s, 8.8 %), 772 MiB (13.8 s, 43.2 %) | Q4 1.83 (603); Q2 1.80 (460) | Q2, 772 of 2647 MiB | 269 s, of which 42 s fill the tiers | 44 s |
| the same with `dflash` fetched (2.2) | 324 MiB (28.6 s, 7.8 %), 189 MiB (39.1 s, 31.9 %) | Q4 0.99 (229); Q2 0.47 (288) | Q4 | 185 s | 35 s |

What "off by" is: the root of the mean square of the difference over that of the values, the worst matrix, over
64 rows of each. The times to write are of a machine with other builds and runs on it.

The two DFlash rows were measured before the selector tables and convolution projections were kept at
Q8_0 at most (below): their sizes, "off by" and right drafts are of copies that wrote them in Q4_K and
Q2_K, and are out of date for the copies written now (larger by the Q8_0 matrices, closer to the source).

- **Every block of every kind that was compared is ggml's, byte for byte**: the Q4_K matrices of the 27B's block and
  Flash-Next's gate and up, its down in Q4_0, and (for the blocks of the Q2 files) Strata's `q2_0` and ggml's `Q2_K`
  (`crosscheck.py` of the branch's scratch directory; the golden fixtures in `crates/quant/tests/golden` are
  made from the same encoders).
- **The choice for the 27B**: Q4 of its own block is within 2 % of the block as it is, Q2 loses an eighth of the right
  drafts. Both DFlash drafters lose in Q2 (1.46 against 1.70, and 0.47 against 0.99); Flash-Next's block of experts does
  not: 1.80 against 1.83. With 229 to 603 chains the standard error is 3 to 5 % of the number, and on Flash-Next fewer
  chains test the second and the third draft, since a window loses its later rows when an expert is on the drive: for
  DFlash 110 and 31 of 229 (Q4), 79 and 10 of 288 (Q2). Where that decides is owed a measurement.
- **Right drafts of three** is of windows with three drafts whatever they cost; a server takes as many as pay, and those
  are the sure ones: Flash-Next's DFlash drafts, which are right for a third to a half of the chains as measured,
  gave in an answer 84 of 98 accepted.
- **The text**: the 27B writes with the kept block what it writes without drafts (German and code, both models, both
  starts). Flash-Next's differ, with drafts and without: two answers to the same German question without drafts differ
  from the first token or at 269 of 585 characters, since the CPU computes its misses (`architecture/flash-next.md`); the
  code answers were the same in every one of sixteen.
- **Loads and unloads**: a later load spends 8 to 16 ms on which file is kept (from "loading" to "opened the model
  file"), and exits after 0.3 to 1.1 s as before.
- **VRAM**: of the 27B's block 335 MiB become 228 (9796 MiB on the first device, as the baseline); of
  Flash-Next's 512 experts 2.49 GiB become 0.66 GiB, which are slots of the model's. Nothing else of the plan changes.

## The price of a step after the tiers are filled (2026-12-03, #70)

Flash-Next Swift IQ2_XS with its MTP block (`mtp-q2_0.gguf` by path), the RTX 4070 and the RTX 3060, `--ram 8G`, the
usage profile found (24470 experts with heat); then eight requests one after the other, 200 tokens each at
temperature 0 without thinking (German, English, code). Main (cd4056fb) and `runtime/prices-after-fill` in turn,
under the exclusive quiet lock; the load (`/proc/loadavg`) was 1.4 to 1.5 at every start and rose to 7 by the
end of each run from work outside the lock. A first round (21:26 to 21:53) was disturbed by other work on the
drive (a demand read of an expert took 5 to 18 ms against 3 in quiet runs) and is left out but for its prices.

| run | measured | prices at load, ms by rows (1, 2, 3, 4, 8, 16, 256) | "loaded in" | fill | health | 8 requests |
| --- | --- | --- | --- | --- | --- | --- |
| main 1 | 7.1 s, 32 steps, cold | 15.0, 121.9, 142.8, 117.8, 66.0, 153.8, 742.3 | 12.5 s | 17.2 s, 20.30 GiB | 33.3 s | 50.0 s |
| branch 1 | 3.3 s, 29 steps, after the fill | 29.5, 41.0, 50.9, 68.9, 75.9, 150.4, 528.3 | 3.8 s | 18.7 s, 22.94 GiB | 34.0 s | 50.9 s |
| main 2 | 7.5 s, 32 steps, cold | 15.0, 123.1, 148.3, 147.3, 66.0, 152.2, 759.2 | 11.0 s | 17.8 s, 20.42 GiB | 29.6 s | 54.1 s |
| branch 2 | 3.5 s, 29 steps, after the fill | 30.1, 40.5, 55.0, 57.7, 79.0, 160.0, 567.7 | 6.6 s | 19.0 s, 22.96 GiB | 30.0 s | 49.8 s |

- **The prices rise with the rows** after the fill, where the cold ones fell and rose (2 rows eight times the price of
  1, and 8 rows half that of 2). In branch 1 two sizes measured more than a larger one and were held to its price
  (4 rows 75.2 ms, 7 rows 80.3). One row costs 24.8 to 30.1 ms instead of 15.0: on cold tiers the steps that measure
  bring token 0's experts into empty VRAM slots and find them there; on the filled tiers they are not among the hot
  ones and stay with the CPU and the slots on loan, as a text's misses do.
- **Load**: the start of the engine is 5 to 9 s shorter (the cold measurement is gone); the fill reads 2.6 GiB more,
  since no expert of the measurement is left in the slots, and takes 1.2 to 1.5 s longer; the measurement after it
  takes 3.3 to 3.5 s. From the start to the first answer to `/health` both took 30 to 34 s.
- **The requests** took the same time (49.8 to 54.1 s for the eight), and the first two drafted as the later ones
  (accepted of proposed in the first request: 71 of 113 and 77 of 131 on the branch, 88 of 160 and 55 of 123 on main).
  Main's first requests drafted here too: since 2026-11-27 its prices are aged after the fill. The replies differ from
  run to run on both builds (the CPU computes misses, `architecture/flash-next.md`).

The 27B UD-Q4_K_S at the production settings (both cards, tensor split, `--parallel 2`, `--kv q5`, `--drafters mtp`,
`--ram 16G`), main and the branch in turn (00:00 to 00:20, load 1.4 at each start; the first load of main, which also
measured the drafter for its models directory, left out): "loaded in" 16.4 and 16.8 s against 16.6, `/health` after
18.7 and 19.5 s against 19.4, the prices the same to 0.4 ms (1 row 24.7 and 24.9 against 24.8, 16 rows 43.2 to 43.5), 2.1 s
of measuring against 2.2 (the branch counts the 52 steps of the measurement, main the warm-up's first three as well).

## DFlash for several sequences at once, measured (2026-12-16)

The drafter has a ring per slot and drafts for every window in one pass (`architecture/speculation.md`,
"Several sequences at once"). Both models were measured on both cards (`--devices 0,1 --parallel 4
--ram 8G --context 32768`) with the DFlash2 drafter beside the head:

- the 35B `UD-Q4_K_XL` with RadixArk's drafter in BF16;
- Flash-Next `IQ2_XS` with its drafter in Q8_0.

Each item sends 1, 2 or 4 requests at once (greedy, thinking off, 256 tokens each, four prompts: two
German, one English, one code), with drafts or with `"draft": false` on the same server.

- The items run interleaved (1 on, 1 off, 2 on, 2 off, 4 on, 4 off, then back), two rounds each.
- A warm-up of four requests with and without drafts runs first and is not counted.
- `quiet.sh exclusive`, 07:28-07:38, load 0.0 and 6.3 at the starts.

The figures below are tokens per second over all requests (first request to last token), mean of four
runs:

| Requests at once | 35B without | 35B with DFlash | Flash-Next without | Flash-Next with DFlash |
| --- | --- | --- | --- | --- |
| 1 | 88.2 | 103.8 (+18 %) | 48.1 | 82.4 (+71 %) |
| 2 | 135.6 | 153.4 (+13 %) | 59.8 | 75.3 (+26 %) |
| 4 | 186.8 | 183.9 (-2 %) | 46.4 | 49.2 (+6 %) |

- **The 35B gains with two sequences, and four come out even.** Its aggregate grows with the requests
  with and without drafts. At four, one run with drafts measured 163.8 (the other three 186.9 to
  192.9), and the drafts' pass and the wider verify use the step's room that four sequences already
  fill.
- **Flash-Next gains at every count, and most at one.** Its runs with drafts at one request rose from
  38.4 to 128.3 tok/s while the policy learned. Its aggregate hardly grows with the requests: each
  step reads more distinct experts (the cards hold a fifth of them), so the step is bound by the
  experts it reads, and the drafts' longer steps cost little beside them.
- **No texts were compared here.** On this setup two runs without drafts at the same count already
  differ (the CPU serves misses). The GPU test `several_sequences_in_one_pass_draft_what_each_drafts_alone`
  compares the drafts.
- **A first round without the warm-up** (06:50-06:56, one run an item) was dominated by the warm-up:
  the 35B at one request without drafts measured 69.6 first and 88.3 last. It is not counted.

Nothing here is a speed change. Main already drafted for several sequences in one pass, so nothing
was switched on or off.


## A DFlash drafter's selector and convolutions above four and two bits (2026-12-19)

The first-load probe (`architecture/models-by-name.md`, "Chosen by measurement") on the RTX 4070
and RTX 3060, tensor split, `--context 4096 --parallel 1 --kv q8`, on
`Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf` with the pinned
`dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf` (1.74 GiB). The values are the right drafts of three,
with the chains in brackets:

| Written form | Size | Right drafts of three |
| --- | ---: | ---: |
| as it is: transformer matrices Q4_K, selector and conv projections BF16 | 1.74 GiB | 1.82 (± 0.05), 542 |
| Q4, as written before: every matrix Q4_K | 1.46 GiB | 0.86 (± 0.03), 550-800 |
| Q2, as written before: every matrix Q2_K | 873 MiB | 0.17 (± 0.01), 1304 |
| Q4, selector and conv projections Q8_0 | 1.56 GiB | 1.81 (± 0.05), 544 |
| Q2, selector and conv projections Q8_0 | 1.00 GiB | 1.69 (± 0.05), 571 |
| Q2, selector and conv projections kept BF16 | 1.19 GiB | 1.78 (± 0.05), 551; 1.68 in a second run |

- The 13 BF16 matrices of the shipped file are the 3 selector matrices (`selector_hidden`,
  `selector_predecessor`, `selector_successor`) and the 10 dynamic convolution projections
  (`attn_conv_proj`, `ffn_conv_proj` per layer). Writing them in Q4_K or Q2_K destroyed the draft
  picks: the transformer matrices in Q2_K alone lose little.
- Q8_0 at Q4 (relative error 0.7 % over the whole file) is within the probe's spread of the source.
  At Q2, Q8_0 measured 1.69; keeping the source precision measured 1.78 and 1.68 in two runs, the
  same within the spread, for 0.19 GiB more.
- Measured speed of one greedy request of 256 tokens at `--context 131072 --parallel 4
  --shares 0.5,0.5`, under other load (not quiet, one run each): source 74.7 tok/s; Q4 with Q8_0
  specials 69.8; Q2 with Q8_0 70.6; Q2 with BF16 specials 72.4. These are not a quiet A/B.
- The choice (`drafters.rs`): Q4 and Q2 write the special matrices in at most Q8_0 (source type if
  it is narrower); the encoder number of a DFlash drafter (`Kind::encoder`) is 2, so its files and
  choices written before are made again; an MTP block's stays 1, as its copies did not change.

## The DFlash drafter on Vulkan, measured (2026-12-22)

The drafter's costs per phase on the RTX 4070, CUDA and Vulkan on the same card, from
`crates/model/examples/dflash_bench.rs` (dev build, which is optimized): the real `Drafter` with the
file's weights, the first rows of the model's own `output.weight` as the draft head (the whole
head, as on one card), the ring filled to 4,096 positions (the attention reads a full window of
2,048 cells), each phase timed with timed events, alone on the stream; the median of 40 runs. The
27B's `Qwen3.8-27B-DFlash2-Q4_K_M` (d 5120, block 8, 7 drafts) with the head of
`Qwen3.8-27B-UD-Q4_K_S` (Q6_K, 248,320 rows), and Glimmer's `dflash-Muse-Glimmer-1.5-30B-Q4_K_M`
(d 6656, block 16, 15 drafts) with the head of `Muse-Glimmer-1.5-30B-UD-Q4_K_XL` (Q4_K, 202,048
rows). Two rounds of CUDA, Vulkan, CUDA, Vulkan under `gpu.sh exclusive`, load 1.5 to 2.7; the
rounds are within 1.3 % of each other, the table holds the second.

| Phase | 27B CUDA | 27B Vulkan | Glimmer CUDA | Glimmer Vulkan |
| --- | ---: | ---: | ---: | ---: |
| inject, 1 row (a decode step) | 318 | 380 | 439 | 516 |
| inject, 8 rows | 418 | 511 | 560 | 693 |
| inject, 16 rows | 822 | 1,405 | 1,067 | 2,008 |
| pass: layers (8 or 16 rows) | 6,707 | 7,623 | 10,752 | 15,970 |
| pass: draft head (7 or 15 rows) | 2,488 | 2,416 | 2,596 | 4,381 |
| pass: select (top 16, gate, walk) | 2,503 | 2,729 | 2,242 | 2,587 |
| **pass, total** | **11,699** | **12,767** | **15,589** | **22,939** |

- **The 27B's pass costs 9 % more on Vulkan** (12.8 against 11.7 ms). Its products take the
  decode kernels on both (8 rows and fewer) and cost about what CUDA's cost (the head 2.4 against
  2.5 ms); the layers cost 0.9 ms more, of which the products about 0.2 (by the products-only
  numbers before the port, 2.7 against 2.5 ms) and the drafter's own kernels, mostly the
  attention's five launches over the window, about 0.7; the selection (the top 16 over the head,
  then the selector) 0.2 ms more.
- **Glimmer's pass costs 47 % more** (22.9 against 15.6 ms): its 16 rows take the tile kernels,
  which cost 1.5 to 1.7 times CUDA's on Vulkan (the layers 16.0 against 10.8 ms, the head of 15 rows
  4.4 against 2.6 ms). Before the port its products alone measured the same (`--products-only` on
  main, 2026-12-20: the layers' 11.0 against 6.9 ms, the head 4.4 against 2.5); the drafter's own
  kernels in the layers cost about 1.1 ms more. Two batches of the decode kernels would cost less
  there (about 3.5 ms for the head by the 8-row numbers); choosing the path of 9 to 16 rows per
  device is a speed change for both backends (#14), not part of the port.
- **An inject of 16 rows** (a prompt's or a wide step's) costs 1.7 to 1.9 times CUDA's, for the
  same reason; a decode step's inject of one row costs 62 to 77 µs more.

**Decode on Vulkan with and without the drafter.** The 27B `Qwen3.8-27B-UD-IQ2_XXS` (no MTP block)
on the RTX 4070 alone, `--backend vulkan --devices Vulkan0 --context 20480 --parallel 1`, release
builds; A is origin/main 3d6d7921 with `--drafters none` (main refuses the DFlash drafter on Vulkan,
and its default would fetch the MTP block), B the branch with `--drafters
Qwen3.8-27B-DFlash2-Q4_K_M.gguf` (the first load, not measured, kept the drafter as it is: 2.11
drafts of three right, against 1.97 in Q2), C the branch with `--drafters none`. One server per
run; each run asks a German, an English and a code task of 256 tokens at depth 0, then a German and
an English summary after a prompt of 15,765 tokens (the second from the cache, 7,552 tokens of it
read again), greedy. Two rounds of A B C in one `gpu.sh exclusive` hold, load 2.1 to 1.0. Tokens
per second (drafts accepted of proposed):

| Run | German | English | Code | German at 16K | English at 16K |
| --- | ---: | ---: | ---: | ---: | ---: |
| A1 main | 46.4 | 48.1 | 48.2 | 9.3 | 9.3 |
| B1 DFlash | 72.5 (149/343) | 76.5 (166/291) | 58.9 (160/330) | 51.2 (158/297) | 52.4 (155/295) |
| C1 branch, no drafts | 47.3 | 48.7 | 49.0 | 42.8 | 42.9 |
| A2 main | 47.3 | 48.8 | 49.0 | 42.8 | 42.8 |
| B2 DFlash | 68.4 (152/365) | 73.4 (173/310) | 59.9 (153/246) | 46.4 (66/140) | 55.6 (157/278) |
| C2 branch, no drafts | 47.2 | 48.8 | 48.6 | 42.7 | 42.7 |

- **The drafter decodes 22 to 54 % faster at depth 0 and 14 to 26 % faster at 16K** (B against C,
  the sums of both rounds: German +49 %, English +54 %, code +22 %; at 16K German +14 %, English
  +26 %), with 42 to 62 % of its drafts accepted.
- **Without drafts the branch decodes as main does**: A2, C1 and C2 within 1 % on every task, and
  their texts are the same token for token (the same hashes on all five tasks).
- **A1's 9.3 tok/s at 16K is a load of main's, not main**: its decode step of one row took 108
  ms against 23.4 ms. Its load reserved 218.3 KiB of attention plans and 221.9 MiB of step scratch
  where every fast load reserved 231.4 KiB and 225.8 MiB, and its texts differ from A2's on every
  task. A plan's bytes follow the planner's target (`PlanConfig::plan_bytes_bound`,
  `crates/vulkan/src/attention/plan.rs`), which a dense model's part measured again when it loaded
  its attention kernels, and which came out as that of a card of one multiprocessor after an idle
  gap ([vulkan-kernels.md](vulkan-kernels.md#the-count-of-multiprocessors-2026-12-22); the driver's
  count since #490). Five loads more under `gpu.sh shared`, with the file's pages dropped from the page
  cache before three of them: three took the small plan, among them one of the branch without
  drafts (C) and one of main (A), which both decoded the 16K German summary at 9.3 tok/s with
  the same text; a load of main and one of the branch (from a cold file) took the big plan and
  both decoded it at 40.9 tok/s, with the same text. So the slow decode at 16K is not the
  branch's: main and the branch alike decode slowly after a load that measured the small
  target. It is the step of [vulkan-host-after-long.md](vulkan-host-after-long.md) ("Found
  beside it: attention at 31k cells"), where the same binary gave both.
- With drafts the texts part from the texts without on most tasks (B1, B2 and C differ, B2 at 16K
  in German does not): rows verified together may round otherwise than one at a time, and over
  256 tokens a near tie flips (the determinism of #363 and #457). That the text with drafts is
  the text without is held at a short reply by the tests (`real_drafts`' Vulkan DFlash test,
  `qwen4exp_runtime`).
- A load takes 4.5 s without the drafter (A2, C1, C2) and 5.1 to 5.8 s with it (B1, B2: its 1.05
  GiB of weights), from the start of the process to its first answer to `/v1/models`; the first
  load with the drafter, which writes it in Q2 and measures both in loads of their own, took 117
  s. A server stops in 0.2 to 0.3 s (the engine in 180 to 233 ms).

**A mixture's first load with the drafter on Vulkan.** Flash-Next IQ2_XS
(`Swift-Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS`) on Vulkan0 (the RTX 4070), `--context 8192 --parallel
1`, release builds, `gpu.sh shared`, load 11 to 21. Without drafters main and the branch are up in
30.0 and 28.8 s (`--ram 10G`) and stop in 0.6 and 0.7 s. With its DFlash2
(`Qwen3.8-Flash-Next-DFlash2-Q4_K_M.gguf`) in an empty models directory and Vulkan1 (the RTX 3060)
free, the first load writes the drafter in Q2, measures it as it is against Q2, and then weighs it
beside the head, on the 3060 and beside again (piece 9):

| `--ram` | Q2 write | as it is against Q2 | first of the three loads | the load on the 3060 |
| --- | ---: | ---: | ---: | ---: |
| 10G | 37 s | 75 s | 551 s (the experts from the drive: 312 GiB of reads) | cut by the job's limit |
| 16G | 65 s | 249 s | 370 s | up in 13 s, cut by the job's limit |

Neither first load ended inside the job's 15 minutes; by its parts the one with `--ram 16G` takes
about 25 minutes. Each of the three loads is measured by `acceptance::speed` (four prompts of some
thousand tokens and the answers, at most 90 s of them), as on CUDA, where the 35B's three loads took
307 s in all ([two-cards.md](two-cards.md)); on Vulkan every miss is uploaded or computed on the
CPU, so a mixture whose experts come from the drive pays far more for it. The verdict is kept, and
`--draft-device` skips the measurement.

Since then the measurement ends within five minutes ([the
architecture](../architecture/speculation.md#on-a-device-of-its-own)). With the drafter's own choice
kept from a load before (2026-12-23, `gpu.sh shared`, load 9 to 11, `--context 8192 --parallel 1`):

| model, model's card and free card | the measurement | verdict | up after |
| --- | --- | --- | ---: |
| Qwen4 35B-A3B Q6_K, `--ram 16G`, CUDA, RTX 4070 and RTX 3060 | 160 s, six answers of 64 tokens a load | on the 3060: answers +10.4 % (+2.4 % at the least) and +24.3 % (+14.6 %) | 219 s |
| Flash-Next IQ2_XS, `--ram 10G`, Vulkan, the same cards | given up after 60 s, in the first of the three | beside the head | 90 s |

The next load of Flash-Next, which reads the verdict, was up in 32.5 s. Its first load with an empty
models directory, the Q2 write (77 s) and the drafter's own measurement (110 s) included, was up in
223 s, with 32 s for the device's (a version before, which estimated the time).

The same two again after the time of the loads was set aside (2026-12-23, `gpu.sh shared`, builds
beside it; the first of the three had 58 to 59 s, so the change did not decide these):

| model | load average | the measurement | verdict |
| --- | ---: | --- | --- |
| 35B | 22 | 101 s, four answers of 32 tokens a load | beside: answers +30.1 %, but -13.9 % at the least |
| 35B | 11 | 110 s, six answers of 64 tokens a load | beside: answers +10.1 %, but -17.3 % at the least |
| Flash-Next, empty models directory | 15 | given up after 59 s, up after 195 s | beside |

So the short measurement does not find the 35B's gain at every first load: with builds on the CPU
the answers' rates scatter more than the gain, and a gain that is not sure keeps the drafter beside
the head, for good. One of three runs found it. Open: to go on to a larger extent where the time is
left and the answer is not sure.
