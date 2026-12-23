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

## The DFlash drafter's pass: top in two stages, device layout, split attention (2026-12-21, #14)

The 27B (`Qwen3.8-27B-UD-Q4_K_S.gguf`, `--kv q5`, draft vocabulary of the English and German list)
and Muse Glimmer 1.5 (`Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf`) on the RTX 4070 and RTX 3060, tensor
split, `--context 16384 --parallel 1`, the release server built from main `e2268083` (base) and
from each commit of `dflash/drafter` in turn: D1 the top of 16 in two stages, D4 the drafter's
matrices in the device layout, D2 the attention split over the ring's cells. Each pair ran A B A B
in one exclusive hold of the cards (the load of the first of each four sessions is 2 to 11 on a host
that other builds share; the sessions of a pair ran within 3 minutes). Greedy requests of 250
tokens (German, English, code) with drafts, and an English request of 400 tokens after a prompt of
3 900 tokens (the drafter's ring window of 2 048 cells full). "Price of a pass" is the log line
"the price of a step was measured ... dflash by drafts" at load, per drafted row count.

| Drafter pass, ms (rows 1 to 7) | base | D1 | D4 | D2 (short ring) |
| --- | ---: | ---: | ---: | ---: |
| 27B | 4.2 | 3.6 to 3.7 | 3.4 | 3.4 |
| Muse Glimmer | 10.7 to 10.8 | 9.7 to 9.8 | 6.8 to 6.9 | 6.8 to 6.9 |

D1 took 0.55 ms off the 27B's pass and 1.05 ms off Glimmer's (plan: 0.55 to 0.6 and about 1.0). D4
took 0.25 ms off the 27B's (plan 0.4 to 0.5) and 2.95 ms off Glimmer's (plan 3.3: the BF16
convolution projections and selector, 0.8 ms, stay in the file's layout).

Tokens a second, per A B A B, the two runs of each side (the notes of each request: the fast and
slow modes of the 27B's code request, 105 to 108 and 86 to 89, belong to the drafts the policy
picked, not to the build):

| 27B | German | English | code (slow mode) |
| --- | ---: | ---: | ---: |
| base | 81.4, 80.1 | 114.1, 116.9 | 86.0 |
| D1 | 82.9, 82.1 | 121.3, 121.4 | 89.4 |
| D1 | 82.6, 84.5 | 116.2, 115.0 | 88.2 |
| D4 | 85.1, 84.4 | 121.3, 122.5 | 88.1, 88.5 |

| Muse Glimmer | German | English | code |
| --- | ---: | ---: | ---: |
| base | 61.9, 56.5 | 53.5, 51.2 | 63.4, 64.8 |
| D1 | 58.2, 57.6 | 52.9, 52.4 | 66.6, 68.1 |
| D1 | 58.2, 58.9 | 53.1, 51.7 | 68.0, 67.2 |
| D4 | 61.2, 64.5 | 57.7, 58.5 | 72.7, 69.5 |

D1 is a gain of 0 to 5 % on the 27B and within the spread on Glimmer; D4 is 1 to 5 % on the 27B and 5
to 11 % on Glimmer.

**D2 at the full window.** A prompt whose reply retells the text is no test of it: with `long`
(3 900 tokens, "explain the text above section by section") Muse Glimmer drafts from the earlier text
and the DFlash drafter ran 16 passes in 400 tokens (103 us a launch of the old attend kernel, 220 to
230 tokens a second, the same on D4 and D2). The prompt `long2` (the same text, then "set the text
above aside, write a long new story") makes the drafter draft, and its ring window of 2 048 cells is
full. Muse Glimmer, 400 tokens after 3 825 tokens of prompt, the builds D4 (A) and D2 (B) in turn,
six pairs in two exclusive holds (load 1 to 3):

| Muse Glimmer, tokens a second | 1 | 2 | 3 | 4 | 5 | 6 | mean |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| D4 | 50.0 | 53.8 | 51.7 | 49.7 | 51.6 | 50.3 | 51.2 |
| D2 | 59.7 | 52.5 | 55.7 | 55.1 | 55.0 | 54.6 | 55.4 |

D2 is 8 % faster here and above its D4 in 5 of the 6 pairs. A reply is not the same in two runs (the
hashes of a run on one build differ too), so the counts of drafted and accepted tokens differ between
sessions (556 to 797 drafted, 159 to 215 accepted) and a pair spreads by 3 to 6 tokens a second: the
kernel trace is the exact part. nsys, the same request: the old `ares_dflash_attend` takes 3.215 ms
of each pass (5 launches of 643 us, 147 passes), the split takes `ares_dflash_attend_part` 0.622 plus
`ares_dflash_attend_merge` 0.019 ms (190 passes): 2.57 ms off a pass. The build with the fixes of the
review (the same kernels) measured 57.7 tokens a second once.

The 27B has the same ring and 32 heads. Its old kernel took 3.149 ms of a pass over 81 passes (the
prompt `long`) and 3.335 ms over 114 (`mid2`: the first 10 000 characters of the text, 2 664 tokens,
then the request for a new story), the split 0.409 (0.397 + 0.012) and 0.429 (0.416 + 0.013): 2.74
and 2.91 ms off a pass. The 27B cannot run a long prompt with a new reply to its end (the failure
below, on main too): of the 22 sessions with `long2` or `mid2` on the builds D4, D2 and the fixed head
one finished (D4, `mid2`, 66.6 tokens a second), so there is no A B of tokens a second for the 27B at
the full window, only the traces, which cover the passes that ran before the failure. The requests
with the retelling prompt `long` ran: 75.1, 77.3, 74.9, 75.3 tokens a second on D4 and 83.7, 79.2 on
D2. With short context the split changes nothing (the table above).

**What it costs in VRAM** (the ledger lines of the load log, one sequence slot, `--parallel 1`):

| Drafter's ledger | base | D1 | D4 | D2 |
| --- | ---: | ---: | ---: | ---: |
| Muse Glimmer: weights | 1.74 GiB | 1.74 GiB | 1.74 GiB | 1.74 GiB |
| Muse Glimmer: scratch | 140.6 MiB | 140.7 MiB | 140.7 MiB | 143.1 MiB |
| 27B: weights | 1.05 GiB | 1.05 GiB | 1.05 GiB | 1.05 GiB |
| 27B: scratch | 103.7 MiB | 103.8 MiB | 103.8 MiB | 104.9 MiB |

D1 adds 0.1 MiB of scratch a slot (the chunks' candidates, 8 bytes each, 16 a chunk of 2 048
columns of a row). D4 adds nothing: the device layout takes the file's bytes with the rows rounded up
to 16, and every matrix of both drafters has a multiple of 16 rows. D2 adds the partial results of
the chunks, 528 bytes a query and chunk (`max_slots x heads x block x chunks x 528`: 2.4 MiB a slot on
Glimmer, 32 x 16 x 9, and 1.1 MiB on the 27B, 32 x 8 x 9), so 9.6 MiB for the four slots of
production's `--parallel 4` on Glimmer. Outside the ledger, at load only: the probe matrix of a table the
drafter measures for a type the model has none of (16 to 96 MiB, freed on return: for both drafters
the model's load had measured every type, the log says "no kernel table of its own"), and the file
form of a matrix that lies too near the end of the arena to use its tail while it is rearranged: none
on Glimmer (its two selector tables, 103 MB each, come last) and one on the 27B's drafter, by the sizes
of its tensors the last Q6_K matrix (`ffn_down`, 70 MiB), which is freed once it is placed. The load
line of the drafter ("DFlash drafter: 40 matrices in the device layout, 6 shapes ...; 258 ms" on
Glimmer's RTX 4070, 51 matrices, 10 shapes, 288 ms on the 27B's) says what its load measured; the
engine's start took the same with D1 and with D4 (the log's "started in": Glimmer 6.5 and 6.4 s, the
27B 8.1 and 8.1 s).

The first-load measurement of the form of the drafter (an empty `--models-dir`; the right drafts of
three of the drafter as it is, with the Q2 form beside it, ± 0.05): the 27B 2.08 (Q2 2.08) on main,
2.10 (2.05) with D1, 2.08 (2.04) with D4, 2.10 (2.05) with D2; Muse Glimmer 1.81 (Q2 1.70, Q4 1.84) on main, 1.81 (1.69, 1.86) with D1, 1.83
(1.68, 1.88) with D4, 1.82 (1.70, 1.83) with D2. The drafts of the CPU reference and
the drafter test's bounds are in [the architecture notes](../architecture/speculation.md).

**A failure on main, found on the way.** On main `e2268083` the 27B with the DFlash drafter ends a
request of a long prompt with drafts in an engine error: `row N: the sampler reported status 0x3 (a
logit that is not finite)` or `CUDA_ERROR_ILLEGAL_ADDRESS`, and the model is taken down. With the
retelling prompt `long` (3 900 tokens) about 4 runs of 10 fail, on every build of this branch alike; with
a new reply (`long2`, 3 825 tokens, and `mid2`, 2 664 tokens) 6 of 6 requests fail on main's build and
21 of 22 on the builds of this branch (D4, D2 and the fixed head; a few seconds after the prompt).
Without drafts the request runs; the short prompts (74 tokens) run with drafts. The replies of one
prompt with drafts also differ from run to run in their token hash (the same on the base build). It is
not in the drafter's pass: the base build fails as often as the builds of this branch.

Its cause is named by #472 (main `0aaaf293`, in this branch since the merge `4b6bdb91`): with K or V in
q7 to q4 a draft tree's row cut its items by the table's kinds where the plan had swapped the tile,
so the kernel read the exact pool at a page's number: NaN logits, an unmapped address, or another
tile's cells. Not rerun on the merged tree with the retelling and new-reply prompts.

## The selector's two kernels; one commit launch and the layouts for the window, dropped (2026-12-22, #14)

The second batch of the lane: V7 (one commit launch for every recurrent layer, CUDA and Vulkan; dropped, below), D3
(the selector's lattice in a block for each position, then the walk) and V5 (the weight layouts are
chosen for the rows of the window; dropped after the review's A B A B, below). The 27B
(`Qwen3.8-27B-UD-Q4_K_S.gguf`, `--kv q5`, the draft
vocabulary of the English and German list, the DFlash drafter of its own or the model's MTP block)
and Muse Glimmer 1.5 (`Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf`, its DFlash drafter) on the RTX 4070
and RTX 3060, tensor split, `--context 16384 --parallel 1`, greedy requests of 300 tokens (German,
English, code) with drafts, release servers built from each commit in turn (`73b587ef`, the end of
the first batch, then V7, D3, V5), A B A B in one exclusive hold of the cards for each piece.

**These pairs are from builds without #472.** With K and V in q5 and drafts, a draft tree's row on them
could read the cells of another tile, a wrong value that nothing reports (#469, fixed by #472), so
what a pair says of acceptance and of tokens a second is not to be quoted. What does not depend on it: the kernel times of the traces, the prices that
the server measures at load (a step of each row count and a pass of the drafter, 38 steps), and the
counts of launches. The tokens a second are in the tables for completeness and lie within the spread
of two sessions of one build (a reply is not the same text in every run, and the 27B's code request
has a fast and a slow mode, 84 to 92 and 105 to 112 tokens a second, on every build: for it the
medians below say nothing). The comparison of the merged tree with main, with #472 in both, is the last table.

**V7: the commit of the window before.** Every round of a model with recurrent layers begins with the
commit of the window before: 48 layers of `ares_conv_commit` and `ares_delta_commit`. nsys on the 27B
with the DFlash drafter (A B A B, three pairs for the prices and one trace of each build, the load average 3.4 to 8.1, 307 and 308 rounds in the traces), the run
of commit kernels at the start of a round, median:

| | launches | wall, RTX 4070 | busy, RTX 4070 | wall, RTX 3060 | busy, RTX 3060 |
| --- | ---: | ---: | ---: | ---: | ---: |
| each layer on its own | 96 | 0.592 ms | 0.535 ms | 0.622 ms | 0.535 ms |
| all layers (V7) | 2 | 0.403 ms | 0.402 ms | 0.370 ms | 0.367 ms |

The drafter's device saves 0.19 ms and the other 0.25 ms of every round (plan: 0.3 to 0.45). What is
left is the bytes of the states, which each layer reads and writes once: 0.40 ms is what the 4070
takes for them, so one launch over all layers was bound by the memory and not by the 96 launches and
their gaps. The price of a step at load, mean over the three pairs (DFlash) and two (MTP), in ms:

| rows | 3 | 4 | 5 | 6 | 8 |
| --- | ---: | ---: | ---: | ---: | ---: |
| DFlash, before | 25.83 | 26.50 | 27.20 | 28.10 | 30.07 |
| DFlash, V7 | 25.63 | 26.27 | 27.07 | 28.03 | 29.93 |
| MTP, before | 25.60 | 26.15 | 26.95 | 27.80 | 29.70 |
| MTP, V7 | 25.50 | 26.10 | 26.90 | 27.65 | 29.45 |

(at one row the price does not move: 24.2 and 24.2 ms with DFlash, 24.15 and 24.1 with MTP). Tokens a second, medians of three pairs
(DFlash) and two (MTP), German, English, code: 84.9 against 84.6, 122.7 against 123.3, 83.9 against
84.4 with DFlash; 82.9 against 82.1, 96.6 against 98.6, 75.1 against 75.3 with MTP. V7 is 0.2 ms of a
round of 32.8 ms (0.6 %; the round's own part of it, `commit+stage`, 0.62 ms down to 0.43 ms): too
little for a request's speed to show.

**V7 was dropped at the merge (2026-12-23).** It cost 856 added lines, a trait method and a device
table on both backends and a Vulkan twin to keep equal by hand, for 0.6 % of a round that no request
shows.

**D3: the selector.** `ares_dflash_select` was one block that walked the positions one after another
(116.8 us on the 27B, 221.5 us on Glimmer, 297 to 393 passes a trace). `ares_dflash_lattice` is a
block for each position and `ares_dflash_walk` a warp for each sequence: 21.0 and 6.9 us on the 27B,
19.0 and 4.2 us on Glimmer. nsys, the pass of the drafter (median): 27B 3.733 ms down to 3.638 ms
(0.095), Glimmer 7.254 ms down to 7.055 ms (0.199), as planned (0.1 and 0.2). The price of a pass at
load, mean of the rows 1 to 7 over three pairs: 3.40 to 3.31 ms and 6.82 to 6.64 ms. Tokens a second,
medians of three pairs, German, English, code: 85.6 against 85.5, 122.7 against 124.2 on the 27B
(code is the mode lottery: 90.2 against 84.8), and 62.7 against 62.2, 57.0 against 59.2, 68.7
against 71.1 on Glimmer. The lattice, the tokens and the drafts are the old kernel's to the bit
(`the_lattice_and_walk_are_the_select`, run with the old kernel as well: 16 passes of each of
8 shapes on both cards), the shares to 1e-5 (the device's `__expf`). VRAM: none. The lattice is the
buffer the old kernel wrote (no allocation changed: the drafter's scratch reads 104.9 MiB on the 27B
and 143.0 to 143.1 MiB on Glimmer before and after, the tenth of a MiB being the padding of the draft
head's layout, which varies from load to load).

**V5: layouts for the window (dropped).** The choice of a matrix's layout timed a decode step with
one row; V5 took the rows of the window (at most 8) where the model drafts. The price of a step at
load, mean of three pairs, in ms: 27B with DFlash 29.93 down to 29.23 at 8 rows (28.00 to 27.60 at 6,
27.07 to 26.90 at 5, 26.27 to 26.10 at 4; at one row 24.17 and 24.20); 27B with the MTP block (two
pairs) 29.50 to 29.15 at 8 rows, none at 3 and 4; Glimmer's steps do not change (28.27 and 28.23 at 8
rows), but the price of a pass of its drafter fell from 6.65 to 5.65 ms (the draft head's layout is
chosen for the rows of the window as well), the 27B's stayed 3.30. Those pairs were from builds
without #472 and their tokens a second said little (27B with MTP, two pairs: German 84.9 against
83.0, English 98.2 against 97.3, code 75.5 against 76.1; DFlash and Glimmer within 1 %, 73.3 against
71.3 on Glimmer's code), and the 27B with its MTP block is what production runs, so the review of
the batch asked for the A B A B that decides it, on the merged tree with #472 in both.

*The A B A B that decides it.* One exclusive hold (20:59 to 21:06, 6 min 53 s, the load average 2.4
at its start and 2.5 at its end), release servers built from `e7faf4c8`: B with V5, A with
`decode_rows_of` returning 1, which is what reverting V5 does to the code; the load log of each
server names the rows its layouts were timed at (the line added in the same round: "chosen by timing
both at 1 row of a decode step" against "8 rows of a decode step, the rows of the drafter's
window"). The 27B with its MTP block, four pairs; the 27B with the DFlash drafter and Glimmer, two
pairs each; 300 tokens, greedy; the numbers are the tokens a second of a request, per session (the
repeat of the German request in each session is not one: the n-gram drafter finds its own earlier
reply and accepts 261 of 261 drafts at 263 to 266 tokens a second).

| | request | A, V5 off | B, V5 on | change of the median |
| --- | --- | --- | --- | ---: |
| 27B, MTP block, 4 pairs | German | 83.4, 83.2, 81.8, 84.2 | 77.9, 82.7, 82.6, 77.9 | -3.7 % (mean -3.5 %) |
| | English | 98.1, 93.1, 98.7, 97.4 | 91.9, 98.5, 98.2, 91.8 | -2.8 % (mean -1.8 %) |
| | code | 91.9, 76.2, 75.1, 74.4 | 76.4, 75.6, 75.5, 75.7 | 0.0 % (the 91.9 is the mode lottery) |
| 27B, DFlash, 2 pairs | German | 86.4, 83.9 | 85.5, 85.3 | +0.3 % |
| | English | 120.0, 124.5 | 123.9, 124.1 | +1.4 % |
| | code | 92.4, 84.1 | 92.9, 92.8 | +5.2 % (A's second session in the slow mode) |
| Glimmer, 2 pairs | German | 63.0, 64.5 | 64.3, 64.8 | +1.2 % |
| | English | 59.4, 62.0 | 61.9, 60.9 | +1.2 % |
| | code | 74.5, 67.4 | 73.5, 68.3 | -0.1 % |

V5 gains nothing a request's speed shows beyond 1 % (DFlash and Glimmer are inside the spread of two
sessions of one build: Glimmer's English pairs are +4.3 % and -1.7 %), and where production runs,
the 27B's German with its MTP block, three of four pairs are lower: -6.6, -0.7, +1.0, -7.5 %. The
two slow sessions of B (the first and the fourth) are the same reply as the others (hash `6b9ed7`)
with 317 drafted and 166 accepted against 361 and 180 in the other two, where A drafted 338 to 354
and accepted 177 to 181; the price of a step at load, the price of an MTP draft (1.5 ms a link) and
the layouts of the four B sessions are the same in all of them, so the cause is the path of the
drafts, not a price or a layout that differs. Slow modes occur on A too (its second session's
English, 93.1) and four pairs do not separate one from the other. So the pairs do not show that V5
costs German, and none shows that it does not: the two pairs before (builds without #472, German
85.4 and 84.4 against 83.2 and 82.7, -2.3 %) lean the same way, and the rule is that a speed path
goes on the default path only if its A B gains and that nothing which slows German goes to
production. V5 is dropped (`741a2740` is reverted in `6baef115`), and what it was worth stays in the
table above for whoever wants to try it with more sessions: the step at 5 to 8 rows 0.1 to 0.7 ms
cheaper, and Glimmer's pass 6.6 to 5.6 ms (a load without V5 also read 5.6 to 5.7 in one of its two
sessions: the draft head's layout is among the choices that go either way within the probe's noise).
One more reason against it: with V5 the layouts follow the drafter, so the text with drafts differs
from the text without them (the model's text with drafts could be compared with the text without
them only under the device layout). VRAM it did not change: the same weights on each device in both
loads (27B with MTP block 8.88 GiB on the first card: 37 matrices of 959.9 MiB in the file's layout
and 471 of 7.93 GiB in the device layout without V5, 23 of 614.9 MiB and 485 of 8.27 GiB with it,
1.1 MiB of padding in both; Glimmer 8.05 and 8.07 GiB).

**The lane against main.** One exclusive hold (16:58 to 17:03, the load 2.4 to 6.3), A B A B in two
rounds, A is origin/main `3d6d7921` and B the merged tree `4b6bdb91`: the first batch (D1, D4, D2),
V7, D3 and V5, with #472 in both. (V5 was in that tree and has been dropped since; the tree without it was not measured against main.
In the fix round V5 moved the 27B's DFlash and Glimmer requests by 1 % at most and the 27B's German
with the MTP block by -3.5 %, so these changes hold without V5 within about 1 %, and the +0.6 % of
the MTP German may be higher without it.) The servers and requests as above (Glimmer with K and V in q8, the 27B
with q5). Tokens a second, the median of the two rounds (the two rounds in brackets where they differ
by more than 3 %):

| model | request | main | the tree | change |
| --- | --- | ---: | ---: | ---: |
| 27B, DFlash | German | 80.3 (81.2, 79.5) | 86.3 (86.7, 85.9) | +7.5 % |
| | English | 118.2 (115.9, 120.5) | 125.3 (123.8, 126.8) | +6.0 % |
| | code | 93.7 (107.4, 80.1) | 91.6 (92.8, 90.3) | -2.3 %, the modes |
| 27B, MTP block | German | 82.7 | 83.2 | +0.6 % |
| | English | 96.5 | 96.9 | +0.5 % |
| | code | 75.2 | 76.1 | +1.1 % |
| Glimmer, DFlash | German | 54.9 | 65.3 | +18.9 % |
| | English | 52.6 | 61.0 | +15.9 % |
| | code | 61.9 | 73.6 | +18.9 % |

The 27B's code request runs in a fast and a slow mode on one build (main 107.4 and 80.1, the tree
92.8 and 90.3), so its -2.3 % says nothing. Price of a pass of the drafter at load (rows 1 to 7): the 27B 4.2 to 3.3 ms, Glimmer 10.8 to 5.6 and 5.7 ms.
Price of a step (rows 1, 4, 8): the 27B with DFlash 24.3, 26.5, 30.2 on main and 24.2, 26.1, 29.2 on
the tree; with the MTP block 24.1, 26.3, 29.5 and 24.1, 26.1, 29.2; Glimmer 24.1, 26.0, 28.3 on both (V7 and V5
do not change its steps; its drafter's pass is where its gain is).

## The pass takes the positions a window takes; its small kernels fused, dropped (2026-12-23, #14)

The third batch of the lane: D7 (the final norm, the draft head, the best 16, the gate and the
selector run for the positions the pass's windows take, not for the whole block) and D5 (the pass's
small kernels fused: 20 kernels and 10 copies fewer a pass, 4 and 2 for each of the drafter's 5
layers). Same set-up as the second batch: the 27B (`Qwen3.8-27B-UD-Q4_K_S.gguf`, `--kv q5`, its
DFlash drafter, the English and German draft vocabulary) and Muse Glimmer 1.5
(`Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf`, its DFlash drafter) on the RTX 4070 and RTX 3060, tensor
split, `--context 16384 --parallel 1`, greedy requests of 300 tokens (English, code, and a tool
output to continue; no German), release servers built from `5fd60af7` (A, the end of the second
batch), D7 (B) and D5 (C). One exclusive hold (02:15 to 02:23, the load of the last minute 3.6 at the first
session and 2.5 at the end): A B C A B C for each model, then one nsys session of each build. The
pairs are B against A for D7 and C against B for D5. The sessions are two for each build, so a
difference of 3 % in the tokens a second is the spread (a reply is not the same text in every run:
the 27B's code request has its fast and slow mode, 84 to 94 tokens a second, on every build).

**The pass in the traces** (nsys, the drafter's device, the median of the pass of every round in the
trace, 237 to 302 rounds; the three requests agree to 0.02 ms on every difference below), ms:

| | A | D7 | D5 |
| --- | ---: | ---: | ---: |
| Glimmer, pass wall | 6.124 | 5.971 | 5.904 |
| Glimmer, layers (the products) | 4.041 | 4.033 | 3.997 |
| Glimmer, draft head | 0.990 | 0.924 | 0.931 |
| Glimmer, best 16 and gate | 0.176 | 0.104 | 0.104 |
| Glimmer, small kernels | 0.211 | 0.211 | 0.207 |
| Glimmer, gaps in the pass | 0.111 | 0.112 | 0.080 |
| Glimmer, kernels a pass | 165 | 165 | 145 |
| Glimmer, the round | 34.526 | 34.500 | 34.341 |
| 27B, pass wall | 3.695 | 3.697 | 3.623 |
| 27B, layers (the products) | 2.357 | 2.358 | 2.320 |
| 27B, small kernels | 0.139 | 0.139 | 0.131 |
| 27B, gaps in the pass | 0.101 | 0.103 | 0.076 |
| 27B, kernels a pass | 164 | 164 | 144 |

**D7.** Glimmer drafts 15 positions of a block; the passes of its D7 trace take 4 (115 of 319), 5
(110), 6 (24) or 7 (57) of them, and the load's probe 1 to 3. The final norm, the head, the best 16
and the gate now run for those. The head of 15 rows ran on the tile kernel (973 us in a pass of the A
trace) and of 8 rows or fewer it runs on the decode kernel (926 us); the best 16 and the gate fall by
40 %. The pass is 0.153 ms shorter (2.5 %), 0.44 % of a round (plan: 0.2). The 27B's block of 8 has
7 positions and 259 of the 280 passes in its D7 trace take all 7 (the rest are the load's probe): nothing
moves (3.695 and 3.697 ms). Price of a pass at load, mean of rows 1 to 7: Glimmer 5.7 to
6.6 ms over A's three loads and 5.5 with D7 (A's own loads are 0.9 ms apart, so the trace's 0.15 ms is
D7's figure), the 27B 3.3 and 3.3. Tokens a second, the two pairs on
Glimmer: English +5.5 and +2.7 %, code +2.8 and +2.5 %, tool output -0.7 and +1.7 %; the 27B:
English +6.3 and -2.2 %, code +10.3 and -10.5 % (the modes), tool +0.4 and -0.3 %. That is inside the
spread, as 0.44 % of a round must be. VRAM: none (the drafter's scratch reads 143.0 and 143.1 MiB on
Glimmer, 104.9 on the 27B, before and after).

**D5.** The pass is 0.067 ms shorter on Glimmer and 0.074 on the 27B (1.1 % and 2.0 % of the pass,
0.2 % of a round; plan: 0.15 to 0.2 on Glimmer, 0.1 to 0.15 on the 27B, so about half of it). 20
kernels fewer a pass on both (165 to 145 and 164 to 144), 10 copies fewer: the activations are
converted once for q, k and v and once for gate and up (3 converts a layer fewer), q and k turn in
one launch (1 kernel a layer fewer), and the copy and the add of the two sums became one kernel (2
copies a layer fewer, no kernel). The gaps in the pass fall from 0.111 to 0.080 ms and from 0.101 to 0.076 ms. The probe's price of a pass
moves 5.5 to 5.4 ms on Glimmer and 3.3 to 3.2 or 3.3 on the 27B. Tokens a second: Glimmer English -1.1 and -2.3 %, code
+5.5 and +2.9 %, tool +1.2 and -0.8 %; the 27B English -2.6 and +2.0 %, code -6.3 and +9.5 %
(the modes), tool +1.6 and +1.3 %: the spread again. VRAM: none (no new scratch; the scratch of the
activations is the old one, and the drafter's scratch reads as in D7).

**D5 was dropped at the merge (2026-12-23)**: two kernels, two methods of `DflashKernels` for each
backend and a copy of the final norm's body, for 0.2 % of a round that no request shows.

**The drafts.** The tests hold the drafts: the made-up drafter's tokens, hidden rows and first tree
nodes for a window of 1 to 3 positions are the pass of a whole block's, together and alone; the real
drafters' (Flash-Next, the 27B, the 35B, Glimmer) hidden rows, tokens, shares and tree nodes for 1, half
and all but one of the positions are the whole pass's, to the bit but for Glimmer's shares, which move by
4.6e-4 (relative) at 1 and 7 positions, where its BF16 gate multiplies the rows on the decode kernel
instead of the tile kernel, and which the test allows 1 % (and 0.0 at 14). The replies of the
sessions, by the hash of their tokens: the 27B's English reply is one text in all nine sessions of the
three builds; the others vary within one build as well (Glimmer's code request: 3 texts in the 3
sessions of A, 3 in the 6 of D7 and D5; the 27B's tool request: 3 in A), so a different text between builds
is not told from the build's own variation.

## The drafter's faster pass on both backends against main (2026-12-23, #14)

The pass as it was merged: the top in two stages, the split attention and the selector in two kernels
(CUDA), the matrices in the device layout and the positions a window takes (both backends). A is
origin/main d2955218, B the branch with it merged; release builds; A B A B; under `gpu.sh shared`,
other lanes' builds beside it.

**The drafter alone on Vulkan** (`dflash_bench`, RTX 4070, the median of 40 runs, both rounds, load
2 to 4), microseconds:

| Phase | 27B, A | 27B, B | Glimmer, A | Glimmer, B |
| --- | ---: | ---: | ---: | ---: |
| inject, 1 row | 379, 380 | 380, 383 | 514, 515 | 504, 505 |
| inject, 16 rows | 1,383, 1,397 | 424, 432 | 2,006, 1,989 | 648, 541 |
| pass: layers | 7,594, 7,647 | 7,061, 7,333 | 15,988, 15,868 | 9,270, 9,022 |
| **pass, total** | **12,696, 12,770** | **12,189, 12,449** | **22,957, 22,858** | **16,186, 16,009** |

The device layout is what gains there: the 27B's pass 3 % and Glimmer's 30 %, whose 16 rows took the
f16 tile kernels over the file's layout before. The bench drafts whole blocks, so the positions a
window takes are not in it. Vulkan's top, attention and selector stay the shaders of one stage. The
hidden states against the CPU reference are as near as CUDA's (0.44 % on the 27B, 0.55 % on
Glimmer), and the made-up drafter's hidden rows are the same bits alone and in a pass of two or four.

**Requests** (greedy, 300 tokens: English, code, a tool's output to continue, and a new story after a
text of 15 to 16 thousand tokens; `--context 20480 --parallel 1`, each model's own DFlash drafter, no
draft vocabulary; the Q4 models on the RTX 4070 and 3060 in a tensor split, load 8 to 16; the 27B
IQ2_XXS on Vulkan on the 4070 alone, load 2 to 4). Tokens a second, both rounds:

| Model | Request | A | B | Means |
| --- | --- | ---: | ---: | ---: |
| 27B Q4_K_S, CUDA | English | 108.2, 113.6 | 121.2, 120.9 | +9 % |
| | code | 78.2, 90.2 | 93.5, 96.6 | +13 % |
| | tool | 84.7, 92.2 | 102.4, 104.0 | +17 % |
| | 16K | 61.7, 63.0 | 70.4, 71.4 | +14 % |
| Muse Glimmer, CUDA | English | 51.3, 54.9 | 60.8, 59.0 | +13 % |
| | code | 63.7, 62.5 | 73.3, 73.8 | +17 % |
| | tool | 99.2, 97.5 | 110.7, 108.9 | +12 % |
| | 16K | 48.1, 47.5 | 58.9, 57.4 | +22 % |
| 27B IQ2_XXS, Vulkan | English | 82.5, 85.8 | 85.3, 87.3 | +3 % |
| | code | 103.5, 106.9 | 109.7, 109.1 | +4 % |
| | tool | 90.1, 83.1 | 92.9, 89.3 | +5 % |
| | 16K | 60.2, 50.3 | 53.2, 61.7 | +4 %, inside the spread |

Price of a pass at load: the 27B 6.1 to 4.2 ms (without a draft vocabulary, over the 155,200 of its
248,320 tokens whose head rows the tensor split puts on the drafter's card), Glimmer 9.9 and 10.9 to
5.5 ms, the 27B on Vulkan 7.1 to 6.5 ms. The prompt of 16K reads at the same speed on CUDA; on Vulkan
its two readings scatter (A 457 and 492, B 495 and 428 tokens a second) and settle nothing.

**The load**, as the servers' logs give it (`load_ms` of the finished load), seconds, both rounds:

| Model | A | B |
| --- | ---: | ---: |
| 27B Q4_K_S, CUDA | 22.7, 19.9 | 20.7, 20.9 |
| Muse Glimmer, CUDA | 20.1, 18.7 | 19.0, 18.5 |
| 27B IQ2_XXS, Vulkan | 4.7, 10.5 | 7.0, 9.9 |

CUDA loads no slower. Vulkan is not settled: the two pairs scatter by more than they differ, and in the
first B is 2.3 s slower. What the drafter's load measures for its matrices in the device layout is 0.26 to
0.30 s of B's on CUDA, and 1.48 and 0.30 s on Vulkan, where the drafter measures the kernels of Q6_K
itself, which the model's own load had not. That clock starts after the drafter's upload and
rearranging, which are in the whole load only. Vulkan reserves no scratch for the top and the attention.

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

## MTP chains that stayed short for a server's whole life (2026-12-23, #500)

Qwen3.8-27B UD-Q4_K_S with its MTP block on the RTX 4070 and the RTX 3060 (`--split tensor`, K and
V in q5), loaded again and again, one coding request of 256 tokens after each load. The block's
matrices had the same hash in every load, and the prices of a step and of a link were the same.

| build | loads | short chains (mean under 3.7 tokens a window) | code, tok/s |
| --- | ---: | ---: | --- |
| main | 55 | 40 | 99 in a poor load, 121 to 134 in a good one |
| siblings of a tree counted apart from the chain's links | 4 | 3 | 98 to 130 |
| every link asked for | 8 | 0 | 129 to 136 |
| the same, the build that was kept | 16 | 0 | 86 to 111, beside builds (load 20 to 40) |

A trace of the policy showed the cause. In a poor load the first two tries of the third link failed.
The position's rate stood at 0.15 for the request and 0.30 for the engine from then on, to the last
digit, while links one and two were right 97 to 100 times in 100: no chain was asked for a third
link again. In a good load the second try came a round later, was right, and the chains grew to five
and six links. Which round tries first hangs on differences of a few percent in the prices.

The 27B in a quiet machine (`gpu.sh exclusive`, load 2 to 3 after the first server), in the order main,
fix, fix, main; 384 tokens a task, `tools/agent-load.py` with four agents of ten turns:

| | main | fix | fix | main |
| --- | ---: | ---: | ---: | ---: |
| turns a minute | 17.81 | 18.50 | 18.68 | 17.47 |
| a reply alone, tok/s | 41.7 | 50.2 | 47.5 | 40.4 |
| 32K deep: English, two tasks | 49, 49 | 62, 67 | 62, 68 | 56, 61 |
| 32K deep: code, two tasks | 64, 57 | 95, 110 | 95, 103 | 73, 68 |
| 32K deep: tools, two tasks | 62, 91 | 75, 113 | 75, 110 | 69, 96 |
| short: English, code, tools | 62, 72, 79 | 88, 129, 106 | 88, 126, 104 | 82, 93, 93 |
| 2K: explain, tests, edit | 61, 69, 160 | 86, 111, 184 | 87, 112, 178 | 77, 85, 167 |

Both of main's servers had short chains, the first one for its whole life. Against a good load of
main from the same day (short English 86, code 127, tools 105) the fix is as fast. VRAM is the same.

The 35B (IQ3_XXS with its Q8_0 MTP block, K and V in q8, six loads of each build in turn, load 5 to
14) drafts and decodes the same with both: 122 to 132 tok/s on English and 179 to 183 on tools in
the undisturbed loads.

## What drafts by default, chosen at the first load, measured (2026-12-23, #492)

First loads without `--drafters` on the RTX 4070 and the RTX 3060, beside builds (load 6 to 37), with
the drafters' files there already: the MTP block, the DFlash2 drafter, both and none, by the speed of
whole answers (`load/drafters/survey.rs`). "First load" is the time until the server answers, with
the sha256 of a download and the writing of the smaller files where it is named.

| Model | Setup | Measured, tok/s | Drafts | First load | A later load |
| --- | --- | --- | --- | ---: | ---: |
| Muse Glimmer UD-Q4_K_XL | both cards | dflash 128.4; none 37.4 | dflash | 300 s, 99 s of it writing | 22 s |
| Muse Glimmer UD-IQ2_XXS | the 4070, `--parallel 1` | dflash 156.1 with a context of 4096 tokens; none 36.3 with 190 464 | none | 65 s | 6 s |
| Muse Glimmer UD-IQ2_XXS | the 4070, four sequences | dflash fits in no form | none | 5 s | |
| 27B UD-Q4_K_S | both cards, 131 072 tokens | both 126.2; mtp 105.4; dflash 146.2; none far slower | dflash | 257 s, 529 s with the forms | 25 s |
| 35B IQ3_XXS | both cards, `--ram 8G` | mtp 124.2, 151.2; none 100.7 | mtp | 211 s | 20 s |
| Flash-Next IQ2_XS | both cards, `--ram 8G` | both 11.0; mtp 30.6; dflash 30.2; none 27.1 | in doubt | 444 s, the forms chosen before | 34 s |
| 35B IQ3_XXS, a DFlash2 file named | the 4070, the 3060 free | on the 3060 121.5, 128.6; beside the head 127.4 | beside the head | 300 s, 40 s of it writing | 23 s |

The forms: the 27B's block is right 2.15 times of three as it is, 1.94 in Q2 and 2.15 in Q4 (kept as it
is, since 500 chains do not tell the first and the last apart), its DFlash2 drafter 2.37 in Q4 and
2.33 in Q2; Muse Glimmer's 1.95 in Q4 and 1.83 in Q2; the 35B's block 2.04 as it is and 1.98 in Q2.

**Named by hand**, in a quiet machine (`gpu.sh exclusive`, load 2 to 8), the first request of each kind
after the load, 320 to 400 tokens, and a prompt of 12 000 tokens; Flash-Next's rows with an asterisk
beside builds (load 19 to 21):

| Model | `--drafters` | English | code | tool calls | prompt, tokens/s |
| --- | --- | ---: | ---: | ---: | ---: |
| 27B, both cards | `mtp,dflash` | 88 | 115 | 128 | 1105 |
| | `mtp` | 90 | 121 | 134 | 1180 |
| | `dflash` (chosen) | 100 | 165 | 132 | 1133 |
| | `none` | 42 | 42 | 41 | 1225 |
| Muse Glimmer, both cards | `dflash` (chosen) | 73 | 72 | 97 | 1027 |
| | `none` | 40 | 40 | 40 | 1112 |
| Muse Glimmer, one card, one sequence | `dflash`, a context of 4096 | 53 | 59 | 72 | |
| | `none` (chosen) | 36 | 36 | 36 | 1133 |
| 35B, both cards | `mtp` (chosen) | 107 | 147 | 181 | 1450 |
| | `none` | 108 | 109 | 105 | 1471 |
| Flash-Next, `--ram 8G` | `mtp,dflash` | 24 | 29 | 18 | 229 |
| | `mtp` | 28 | 30 | 26 | 636 |
| | `mtp` * | 22 | 21 | 19 | 617 |
| | `dflash` * | 16 | 18 | 14 | 274 |
| | `none` * | 22 | 14 | 13 | 646 |

What these runs changed in the way it is measured:

- **A mixture warms up.** Flash-Next's lineups, one after the other in one first load, read prompts at
  84, 217, 279 and 454 tokens/s, and in another the block wrote 21.6 tok/s at first and 30.6 when it
  was measured again after the others. A lineup that lost to a later one is measured once more.
- **A slow model** (Flash-Next writes 10 to 50 tok/s here) spent 144 s to count two drafters and had
  15 s left for the first speed, which was given up. A count ends at its time now, and the least of a
  speed measurement may take longer than its share.
- **The cost rule compares means.** The 27B's `dflash` answered 12.4 % faster than its `mtp` (6.2 % at
  the least, since texts gain differently) and read prompts 2.9 % slower. Held
  against the least gain that stayed open at every start; four times the cost against the mean gain
  is an answer.
- **In doubt** between a drafter and none the drafter stands: Flash-Next's block gained 12.9 % in the
  mean and was not surely faster, and by hand it is, on code and tool calls. Its second start measured
  what was open again, beside a copy of 104 GB on the same drive (499 s in all): none 22.2 tok/s cold
  and 45.2 warm, the DFlash2 drafter 38.9 and 40.5, the block 34.0 before the time was over. None
  drafts from then on, with the block still open. A drive under load decides more there than the
  drafters do.

**On Vulkan and beside another model** (2026-12-24, 23bb742b, beside builds, load 4 to 21), first
loads without `--drafters` on the RTX 4070:

| Model | Setup | Measured, tok/s | Drafts | First load | A later load |
| --- | --- | --- | --- | ---: | ---: |
| Muse Glimmer UD-IQ2_XXS | Vulkan, one sequence, `--context 4096` | dflash (Q2, Q4 does not fit) 144.0; none 34.0 | dflash | 77 s | 17 s |
| 35B IQ3_XXS | Vulkan, `--ram 8G`, 65 536 tokens | mtp 45.3 cold, 80.7 again; none 52.8, 40.7 | mtp | 318 s | 20 s |
| 35B IQ3_XXS | CUDA, a server's `--ram 8G`, the 0.8B loaded on the RTX 3060 | mtp 87.8, 76.7; none 101.5 | none | 332 s | 17 s beside it, 15 s alone |

The last one was loaded three times more, beside the small model and alone, so with another rest
of the server's RAM: it measured once.

Not seen by the measurement: its prompt has 2000 tokens at the most. Flash-Next reads a prompt of 12 000
tokens at less than half the speed with a DFlash2 drafter (274 against 646), since such a prompt is not
read layer by layer then; Muse Glimmer reads one 8 % slower.
