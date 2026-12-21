# Experiments: two cards

Dated measurement logs, moved here verbatim on 2026-11-24 from the architecture document (now [`../architecture/`](../architecture/overview.md)) and from the former `OPEN.md`. They are not kept current: each names its date, build and machine.

## Qwen3.8-27B on the two cards, measured (2026-11-10)

Measured 2026-11-10 with `crates/model/examples/qwen35_run.rs`, one
sequence, 8-bit activations, K and V in `q8`, the peer route. The llama.cpp
fork on the same cards: about 1180 prompt tokens per second at 2048 tokens,
28 ms per token without drafts (35.7 tokens per second), and 62 to 67 tokens
per second with drafts from the MTP block and its production flags.

| | Tensor split 0.625 / 0.375 | Tensor split 0.7 / 0.3 | Layer split 0.62 / 0.38 | Fork |
| --- | --- | --- | --- | --- |
| Prompt of 2048 tokens | 1218 tokens/s | 1461 to 1474 | 1348 | about 1180 |
| Decode without drafts, 1000 tokens of context | 24.8 ms (40.4 tokens/s) | 26.2 ms | 41.4 ms | 28 ms |
| With the model's drafts, German / English / code | 79.3 / 75.6 / 79.0 tokens/s | | not built | 62 to 67 |
| The same, sampled | 76.4 / 72.4 / 83.4 tokens/s | | | 63 to 66 |
| VRAM taken at a context of 4096 | 9500 / 5410 MiB, with the MTP block 10064 / 5540 | 10590 / 4362 MiB | 9582 / 5940 MiB | |

The fork's numbers with drafts were measured on the same day on the same
questions by running it with a copy of its production preset; the other fork
numbers are older measurements of the same setup.

## The tensor split's step scratch and draft link, measured (2026-11-12)

The same day, same cards, the speed of three trees: the commit before
(b245771), the change as it was first merged (e19be3b) and the tree with the
step scratch put right (below), run in turn two to six times each while
other builds ran on the machine (load 3 to 25). Staging a prompt step of 512
rows was timed by itself: 0.12 ms to 0.31 ms for the host to copy the rows
and 0.10 ms to 0.19 ms for the upload, of a step of 380 ms.

| Run | Before | As first merged | Now |
| --- | --- | --- | --- |
| IQ2_XXS, one card: prompt of 2048 tokens, ms | 1749 to 1751 | 1749 to 1757 | 1748 to 1752 |
| IQ2_XXS, one card: decode step, ms | 20.88, 20.94 | 20.92, 20.93 | 20.89, 20.95 |
| IQ2_XXS, two cards: prompt of 2048 tokens, ms | 1693 to 1711 | 1717 to 1737 | 1693 to 1727 |
| UD-Q4_K_S, two cards: prompt of 2048 tokens, ms | 1502 to 1520 | 1520 to 1538 | 1501 to 1529 |
| UD-Q4_K_S, two cards: decode step, ms | 24.76 to 24.83 | 24.70 to 24.79 | 24.73 to 24.77 |
| UD-Q4_K_S, two cards, drafts with the vocabulary: tokens per second, mean of seven prompts of 300 tokens | 97.8 to 100.4 | 97.7 to 98.9 | 98.1 to 98.9 |
| the same: a link of the draft chain, ms | 1.43 to 1.46 | 1.48 to 1.51 | 1.48 to 1.51 |

On one card nothing changed, and a prompt on the tensor split takes what it
took. A link of the draft chain takes 0.05 ms longer than before, for a
reason of its own (the last paragraph of this section). Of the tokens per
second one run of each of the two later columns is left out, 89.7 and 92.9,
taken while the load rose from 5 to 17. On a layer split of the IQ2_XXS file
(shares 0.5 and 0.5), where the change moved two blocks to the first card,
the same prompt takes 2157 ms to 2171 ms before, 2085 ms to 2095 ms as first
merged and 2064 ms to 2075 ms now (load 3 to 6), a decode step 27.38 ms and
27.44 ms, 26.93 ms and 26.97 ms, 26.92 ms and 26.95 ms.

**What the tensor split lost at first.** As first merged, the change made a
prompt on two cards 0.7 % to 1.8 % slower, in steps of 128 rows 0.2 % to
0.4 %, and the profile of a prompt step showed the time in the weight
products of the second card, which holds the bytes it held. It was neither
the table in page-locked memory nor its upload, the exchange between the
cards or the layouts: it was where the second card's step scratch begins.
The stage of the staged rows is the first buffer of the scratch, and a part
that stages nothing still took 64 bytes for it, so on the second card every
buffer behind it began 64 bytes later than before. Among them are the f16
activations of the weight products. Their rows lie a whole number of lines of
128 bytes apart, counted from the start of their buffer, and a step of the
tile kernels reads 64 values of each row: that is one line when the buffer
starts on a line and two when it starts between two. On the first card the
stage is a multiple of 128 bytes in both files, which is why one card showed
nothing.

Found with a probe build that moves one buffer of the second card's scratch
at a time (2026-11-12, UD-Q4_K_S on the same split, prompt of 2048 tokens in
steps of 512 rows, both passes of three runs in turn with the others at load
8 to 15; the two rows marked * are from a batch of three runs whose first
ran while the load rose from 5 to 18 and is left out, 1524 ms and 1531 ms,
1514 ms and 1544 ms):

| The second card's step scratch | Prompt, ms |
| --- | --- |
| as before the change: nothing in front of the first buffer | 1501 to 1508 |
| as first merged: every buffer 64 bytes later | 1514 to 1523 |
| only the f16 activations 64 bytes later | 1516 to 1531 |
| only the 8-bit activations 64 bytes later (the f16 ones 128) * | 1497 to 1513 |
| every buffer but the prepared activations 64 bytes later | 1500 to 1510 |
| every buffer 128 bytes later * | 1501 to 1510 |

So the step scratch now starts every buffer on a line
(`Kernels::ACTIVATION_LINE`, which is also the 128 of the pitch of the rows),
and a part that stages nothing has no stage (`Carve` in `device/part.rs`).
Before, the activations lay on a line only because every size in front of
them happened to be a multiple of 128 bytes; now where a buffer starts does
not depend on the sizes of the others. The VRAM is what the table above
says: the first card holds 518 MiB less without drafts (10102 MiB to
9584 MiB taken at a context of 32 768 tokens in the default K/V format) and
the second what it held (5790 MiB, 5792 MiB).

**The link of the draft chain** takes 1.48 ms to 1.51 ms where it took
1.43 ms to 1.46 ms (UD-Q4_K_S on the split, drafts with the vocabulary),
which is 0.2 ms to 0.3 ms of a step with four drafts (its median 33.27 ms to
33.36 ms before, 33.55 ms to 33.59 ms now) and less in tokens per second
than two runs of one binary differ by. The chain runs on the first
card only, and neither the gather nor the staged row of the newest token
costs it: with the same layout forced for every matrix the link is the same
before and after the change (1.48 ms to 1.50 ms against 1.48 ms to 1.51 ms in
the device layout, 1.45 ms to 1.48 ms against 1.45 ms to 1.46 ms in the
file's). What changed is the choice of the layouts on the first card ("Device
layouts in the model"): before, the draft head (q6_K, 66 343 rows) and the
two wide matrices of the MTP block's feed-forward part (q6_K, 17 408 rows)
took the file's layout, now the device layout. The chooser times each layout
in three rounds on a buffer as large as the device's weights and takes the
fastest. For these matrices at one row every round of the file's layout
measures 0.1434 ms to 0.1441 ms and every round of the device layout
0.1423 ms to 0.1427 ms, except that with a buffer of the old size (9470 MiB)
one round of the file's layout comes out at 0.1381 ms and 0.1367 ms (the
result repeats to 0.0005 ms from load to load) and decided for it. With the
buffer the table no longer takes part of (9088 MiB) there is no such round.
Giving the probe of the present tree a buffer of the old size, and nothing
else, brings back the old choice and the old link (1.43 ms to 1.44 ms). The
old choice was the faster one for the chain, but it was not made on what the
probe usually measures: the probe has the two layouts within one percent of
each other for these matrices, and the chain runs 0.05 ms faster per link
with the file's. A round that is 2 % or more faster than the other two of
its product occurs in 7 to 9 of the 232 products timed on the first card, in
other products with another size of the buffer. This is left as it is:
getting the faster link back for a reason would take a probe that reads the
MTP block's matrices as a chain reads them (several times a step, a few
hundred megabytes apart) and a choice that does not rest on one round of
three, and either changes the layouts of other matrices on both cards, which
has to be measured as a change of its own.

## Qwen3.8-Flash-Next on the two cards, measured (2026-11-11)

Measured 2026-11-11 with `crates/model/examples/qwen4exp_run.rs`, one
sequence, no drafts, a missing expert uploaded. Strata on the same machine
(its log of 2026-11-07): 128 tokens generated at 12 to 76 tokens per second,
median 56, with drafts; prompts read at 42 to 201 tokens per second.

The model is 63.5 GiB on a machine with 24 GB of VRAM and 31 GB of RAM. The
dense parts (3.4 GiB) are in VRAM, 14 100 of the 24 576 experts have a VRAM
slot (19.4 GiB), a RAM tier holds some thousands more, and the rest is read
from the file when the router picks it. On recorded text 99 % of the picks
find their expert in a slot.

| Placement | Decode step at 1000 tokens, median | Fastest | At 8192 tokens |
| --- | --- | --- | --- |
| By layers (0..25 on one card, 25..48 on the other) | 25.2 ms | 21.8 ms | 31.1 ms *(agent)* |
| Both cards on every layer | 22.3 ms (19.6 on a quiet drive *(agent)*) | 16.5 ms | 21.8 ms *(agent)* |

In the first placement the cards work one after the other. In the second
one card mixes the residual streams and runs the router, attention and the
head, the other computes its share of the recurrent heads and of the experts
of every layer, and one sum per half block joins them; no weight is on both.
A step that misses no expert takes about 17 ms. The median is above that
because an expert that is in no slot now holds both cards while it is
fetched, and an upload to the RTX 3060 takes 0.4 ms over its link.

Against the CPU reference the largest logit of a prompt's last token is the
reference's in every run, 9 or 10 of the 10 largest agree, and the next
token is the reference's in 159 or 160 of 160 German and 79 of 80 English
rows; the rows that differ are near ties. The tool steps the model through a
session of its own, with eight rows per step unless `--rows` says more: prompts
are read at 54 to 73 tokens per second *(agent)* in steps of eight rows, bound by
experts that have to be fetched, and at 357 to 388 (1000 tokens) in slices of 512
rows on the many-row kernels (see "Wide steps" below). The server runs it through
the runtime (see below).

An expert that is in no slot can be computed on the CPU instead of being
uploaded, chosen per expert by measured cost. On the recorded routing with
few slots that took the expert path from 33 to 44 steps per second; with 99
% of the picks in a slot it makes no measurable difference to the model.

## The 27B's attention heads by context, measured (2026-11-22)

**The 27B, measured** (2026-11-22, `qwen35_run --attention-shares`, UD-Q4_K_S,
K and V in `q8`, no drafts, one sequence opened with 33 024 cells, runs in turn
T, A, L, B, T, A, L, B, then T, M, T, M; load average 4 to 10 for the rows
given). *All of it through page-locked host memory*: the machine had no driver
library with peer access that day, so a decode step of the plain tensor split
takes 26.3 ms where it took 24.8 ms over the peer route; the differences
between the rows are what this measures. Context is what the devices' free
memory holds in all with 256 MiB left on each (`RES room`); a prompt is tokens
per second (2048 tokens from nothing, and reading 32 000); a decode step is the
median in ms of 64 steps at 1000 and at 32 000 cells of context.

| Placement (weights; heads) | Context | Prompt 2048 | Decode 1k | Read 32k | Decode 32k |
| --- | --- | --- | --- | --- | --- |
| T: tensor split 0.625 / 0.375; heads with the weights | 126 825 (the 4070 is full) | 1349, 1358 | 26.39, 26.28 | 943, 949 | 29.22, 29.17 |
| A: 0.625 / 0.375; heads 1 : 3, as the fork's production | 234 513 (the 3060 is full) | 1264 | 27.57, 27.45 (+4 %) | 753, 756 (-20 %) | 32.69, 32.63 (+12 %) |
| M: 0.625 / 0.375; heads by room, 0.33 : 0.67 | 265 114 (both full) | 1278, 1270 | 27.21, 27.19 (+3 %) | 787, 782 (-17 %) | 31.81, 31.85 (+9 %) |
| B: 0.7 / 0.3; heads 1 : 3 | 242 228 (both nearly full) | 1474, 1480 | 28.57, 28.52 (+8 %) | 828 (-12 %) | 33.65 (+15 %) |
| L: layer split 0.62 / 0.38 | 113 742 (the 4070 is full) | 1228, 1232 | 41.17, 41.21 (+56 %) | 855 | 45.26, 45.32 (+55 %) |

The same with peer access, once it was back that afternoon (one run each in
turn, load average 13 to 24):

| Placement, over the peer route | Context | Prompt 2048 | Decode 1k | Read 32k | Decode 32k |
| --- | --- | --- | --- | --- | --- |
| T | 126 729 | 1353 | 24.54 | 948 | 27.39 |
| A | 234 433 | 1266 | 25.39 (+3.5 %) | 756 (-20 %) | 30.54 (+11.5 %) |
| M | 265 025 | 1275 | 25.22 (+2.8 %) | 787 (-17 %) | 29.72 (+8.5 %) |

K and V take 20.75 / 12.45 MiB per 1000 tokens on the 4070 / 3060 in T, 8.30 /
24.90 in A and B, 10.89 / 22.31 in M and 22.83 / 10.38 in L. With K and V in
`q4` T holds 228 562 tokens and M 482 707: the model's own context of 262 144
fits there with a few heads moved. The 4070 holds
62.5 % of the weights and, with the heads following them, 62.5 % of K and V:
it is full with 2.2 GiB to give while the 3060 has 6 GiB nobody uses. Moving
heads to the 3060 doubles the context (M: 2.1 times), at a price that grows
with the length of the sequence, because the 3060 then reads most of K and V
of every step: 3 to 4 % per decode step at 1000 cells and 9 to 12 % at
32 000, and 17 to 20 % for reading a long prompt. Shifting weights to the
4070 as well (B) makes short prompts 10 % faster and decode slower. The layer
split is no use for one sequence: its decode step is half as fast again and
its context is the smallest.

So the heads are a choice between context and the speed of long sequences,
and the room decides how far they must move: with the most context as the
goal, heads by room (`attention_by_room`: device `i` gets the share of
the heads that its room without heads is of all rooms, which makes every
device full at the same page: M's 0.33 is what the rule gives from the rooms
measured in A, and there both cards had room for 232 000 to 236 000 more
tokens),
and for a context that fits with fewer moved, only as many as it needs
(`heads_for_context`: the weights' shares lowered where a device's room is
short, `fit_shares`; all three in `ares_model::qwen35::device`, `plan.rs`, with
the model's estimate of what each device takes, `Estimate`). That is how the
plan places the heads
(`AttentionShares::ByContext`), with no option of its own (the owner,
2026-11-22): the context steers it, `--context` or, without it, the model's
own, and when that does not fit wherever the heads are, the heads go by room
and the context is what VRAM holds; a `--context` the devices cannot hold is
refused by estimate before anything is loaded, with the context they do hold.
The room of a device is what it has once it holds everything but the heads,
the K and V of the MTP block included (it has heads of its own, on the device
with the first rows of the head: 296 MiB for 262 144 tokens in `q5`), and the
heads' cost counts the scratch that grows with their weights. The heads of a
block are whole, so a device can hold up to a head more than its share (about
100 MiB of the 27B's at that context): the plan checks the shares against the
footprint of the placement they make and moves heads off a device that is
over until none is. (The owner's production settings, `--shares 0.625,0.375
--context 262144 --parallel 2 --kv q5` with the MTP block, planned the RTX
4070 20 MiB above its free memory with 0.363 of the heads before, and the load
died; the plan now gives it 0.320 and 11 491 of its 11 796 MiB free,
`qwen35/device/plan.rs` `the_27b_at_the_owners_settings_plans_within_free_memory`.) Shares
given (`AttentionShares::Given`) are for tests and measurements.

## Flash-Next's second card as an expert tier, measured (2026-11-22)

*Measured* (2026-11-22, `qwen4exp_run`, the IQ2_XS file, `--ram-gib 8`, 4096
cells, the peer route, two rounds in turn FT, FX, FL, FO at a load average of
4 to 7; a decode step at 1000 cells of a technical English text, 128 steps; a
prompt of 1000 tokens in steps of 512 rows, read the second time, when the RAM
tier holds its experts):

| Placement | VRAM slots, 4070 + 3060 | Prompt, tokens/s | Decode, median ms | Mean | Fastest | Picks in a slot | Per step from RAM / the file |
| --- | --- | --- | --- | --- | --- | --- | --- |
| FT: both cards on every layer as measured at load (`core_share` 0.75, the shared expert on the worker) | 5712 + 7872 | 494, 500 | 22.7, 22.9 | 24.2, 28.4 | 17.4, 17.3 | 97.7, 96.4 % | 7.9 / 3.1, 11.8 / 5.3 |
| FX: the second card holds experts only (`core_share` 1, the shared expert on the mixer) | 5424 + 8208 | 624, 633 | 20.6, 23.4 | 21.9, 28.5 | 18.0, 18.1 | 98.8, 96.7 % | 3.9 / 1.8, 10.7 / 5.1 |
| FL: a range of layers each (0..25, 25..48) | 6825 + 6578 | 604, 612 | 31.3, 28.2 | 36.9, 31.6 | 23.8, 23.7 | 96.2, 98.0 % | 12.5 / 5.6, 6.8 / 2.6 |
| FO: the 4070 alone | 5280 | 84, 88 | 43.8, 48.9 | 48.4, 51.7 | 21.3, 23.9 | 80.3, 82.7 % | 80.6 / 13.9, 67.5 / 15.5 |

The second card is worth most on every layer: its VRAM is a tier of 8000
experts (picks from RAM and the file fall to a seventh) and it computes what it
holds, where by layers a sequence waits for one card after the other. Whether
it computes a share of the dense part as well hardly matters for decode, which
the misses decide (the step that misses nothing is 4 % faster with the share);
without it the 3060 is a pure expert tier, holds 336 experts more, skips the
exchange of every mixer half, and a wide step is 27 % faster, because the
slower card no longer computes recurrent heads for 512 rows.

## The second card's role timed at load, measured (2026-11-23)

*Measured* on the two development cards (2026-11-23, `qwen4exp_run`, the IQ2_XS file,
`--ram-gib 8`, 4096 cells, the peer route, as in the table above; R lets the trial choose,
FT and FX give the roles; three rounds in turn, the load average in brackets):

| Run | Trial: decode, wide step of 512 rows (the share; experts only) | Opened | Prompt, warm | Decode median / mean / fastest | In a slot |
| --- | --- | --- | --- | --- | --- |
| R (3.5) | 16.43 ms, 604.5 ms; 17.24 ms, 494.9 ms: experts only kept | 8.8 s | 607 | 22.8 / 24.2 / 18.1 | 98.0 % |
| FT (3.5) | | 2.7 s | 488 | 22.5 / 26.4 / 17.3 | 97.5 % |
| FX (3.7) | | 3.8 s | 603 | 23.6 / 26.4 / 18.0 | 97.8 % |
| R (8 to 6) | 16.30 ms, 704.8 ms; 17.07 ms, 486.6 ms: experts only kept | 5.9 s | 595 | 22.9 / 24.4 / 18.1 | 98.3 % |
| FT (6 to 4) | | 4.8 s | 480 | 24.6 / 31.7 / 17.3 | 96.6 % |
| FX (4) | | 2.2 s | 621 | 22.6 / 26.1 / 18.0 | 97.7 % |
| R (5) | 20.53 ms, 745.3 ms; 17.11 ms, 487.0 ms: experts only kept | 5.9 s | 605 | 20.7 / 22.3 / 18.1 | 98.5 % |
| FT (4) | | 2.7 s | 502 | 21.0 / 22.0 / 17.4 | 98.4 % |
| FX (3) | | 2.2 s | 604 | 21.8 / 22.7 / 18.0 | 98.5 % |

The trial sees what the runs show: with the share a decode step that misses nothing is 5 %
faster (16.3 against 17.1 to 17.2 ms in two of the three; the runs' fastest steps 17.3
against 18.0), and a wide step 22 to 53 % slower; experts only reads a warm prompt 20 to 29 %
faster, and its decode is as fast (medians within a millisecond either way, which the misses
decide), so the choice is right on these cards. Every trial so far kept experts only, also two at a load
average of 20 to 28 whose times were 20 to 70 % longer. *What it costs:* 4.1 and 4.2 s in
the quiet rounds (the first role 2.6 to 2.7 s, of which 1.6 s opening its parts with the
paths of the prefill kernels measured on both cards, which the load's parts then take
without measuring again; the second role 1.4 s), 7.0 s in the first round (with the
full-width wide step that warmed up, since replaced by one of sixteen rows); the load opens
3.2 to 3.7 s later than with the role given (5.9 s against 2.2 to 2.7). That is more than the second or two expected: each role opens its
parts, uploads its dense weights (3.4 GiB on the mixer) and runs a wide step of 512 rows.

The model's own context (262 144 cells, what the plan serves without
`--context` since 2026-11-22) cost a fifth of the VRAM slots until its K and
V overflowed into RAM (see "K and V beyond VRAM"; now the keys and a
thirty-second of the room stay in VRAM): its K/V and
indexer keys take 13.92 MiB per 1000 cells, 3.56 GiB, all on the card that
mixes when both cards work on every layer (the 4070 keeps 2976 of its 5712
slots in FT, 2688 of 5424 in FX) and half on each by layers. The same runs
with 262 144 cells (one round, load average 8 to 16): FT 10 800 slots, a
decode step of 27.7 ms (median; mean 32.7), prompts 263 tokens/s; FX 10 896
slots, 24.9 ms (31.5), 333; FL 10 573 slots, 33.1 ms (35.4), 310. Decode is 11
to 22 % slower and a warm prompt half as fast as with 4096 cells.

## The model sweep against main, measured (2026-11-25 to 2026-11-27)

Branch `fix/model-sweep` against `main`, in alternating sessions (main, branch, main,
branch), each under the GPU lock on the local RTX 4070 and RTX 3060, the load average at a
session's start in brackets. Scripts: `/var/tmp/ares-fixmodel/ab/` (`flash-session.sh`,
`session27.sh`, `campaign*.sh`). The branch's builds were made before its last rebases: the
first with the fixes up to the benches' generator (337c55c0), the second with the wait's look
every 10 ms as well (af812c5a), the third with the room for the 27B's plans (d90ede03). The client (`bench.py`) puts the session's name into every
prompt, so the first replies of two sessions are different texts that accept different drafts.

Flash-Next IQ2_XS with its MTP block on both cards, `--ram 8G --context 40960`: the 8k prompt
(8065 tokens) in s, and the first replies' decode in tokens/s (German, English, code):

| Rounds | Main | Branch |
|---|---|---|
| 1, 2: main a8920d61, the branch before the 10 ms look | 12.32 [8.2], 12.34 [8.7]; 10.1 / 23.6 / 30.9, 24.4 / 36.6 / 30.8 | 12.75 [8.5], 12.91 [2.9]; 23.3 / 36.3 / 31.2, 22.2 / 36.5 / 30.8 |
| 3, 4: main a8920d61, the branch with it | 13.38 [10.9], 12.32 [9.2]; 21.6 / 38.7 / 31.0, 16.5 / 35.8 / 29.2 | 12.26 [5.1], 12.42 [3.6]; 24.4 / 36.1 / 31.4, 22.3 / 40.0 / 29.9 |
| 5, 6: main 0c4fbb60, the branch with the room for plans | 25.70* [8.8], 12.37 [1.7]; 22.2 / 32.1 / 29.4, 24.1 / 36.5 / 32.5 | 12.22 [2.4], 23.03* [2.4]; 15.9 / 37.9 / 28.9, 24.4 / 36.6 / 29.7 |

\* The prompt's experts waited 33.9 s and 28.5 s for their uploads, against 8.2 to 8.5 s in
every other session, with as many uploads (about 11 500) and picks: the copies were slow, once
in each build, which is the machine's and not the engine's.

The first branch build read the 8k prompt 3.5 to 4.6 % slower: `Flow::check` then looked at
what the steps had moved on every spin of a wait past a second, which takes the store's lock
that the waits' pumps need. With a look every 10 ms at most (af812c5a) the prompt is main's:
12.22 to 12.42 s against 12.32 to 12.37 s (the outliers left out). Decode per step of the trunk
(the reply's time over its tokens less the accepted drafts), means over the six sessions: main
61.0 / 57.1 / 86.5 ms (code / English / German), branch 57.1 / 51.9 / 77.9 ms. VRAM: the
partial states that the plans can take (430ba502) cost device 0 8.2 MiB of step buffers
(273.4 to 281.6 MiB, its expert slots unchanged at 4128, free after the load 266.6 and 270.6
MiB); device 1 the same 92.0 MiB. Load: 8.6 to 15.1 s against 8.2 to 13.9 s, the role of the
second card timed in 3.5 to 5.7 s against 3.5 to 6.9 s (every session started with an empty
`--cache`, so the branch remembered nothing yet), the warm-up 20.9 to 39.2 s against 20.8 to 25.9 s (the long ones right
after a session of the 27B, whose file had pushed Flash-Next's out of the page cache, and with
a fill from the profile of 4.5 to 6.9 s against 1.7 to 2.0 s).

The 27B Q4_K_S at the owner's settings (tensor split 0.625 / 0.375, context 262 144,
`--parallel 2`, `q5`, the MTP block with the draft vocabulary, `--ram 16G`): the second replies
(the same text again, 261 of 261 drafts accepted) main a8920d61 250.9 to 251.6 tokens/s, the
branch before the 10 ms look 251.4 to 252.2; main 0c4fbb60 250.0 to 251.5, the branch with the room for plans 250.3 to
251.5 (load 2.1 to 8.1). VRAM after the runs the same (11 457 and 10 095 MiB). The room for the
attention plans (d90ede03) takes 869 and 808 KiB where it took 352 KiB on each card.

## Qwen4 35B-A3B on the two cards: every layer against a range each (2026-12-16, branch `model/n-split`)

*Measured* through the server on the RTX 4070 and the RTX 3060 with the P2P driver (UD-Q4_K_XL,
`--devices 0,1 --context 131072 --ram 12G --parallel 1 --drafters none`, thinking off, every
prompt with a new first line and an empty `--cache`; greedy, `ignore_eos`). One run each in
three exclusive holds (00:35, 05:23, 06:30), A B A B, the load average at each start in
brackets. `tensor` is `--split tensor` (its trial kept experts only on the RTX 3060 every time),
`layers` is `--split layer`; `main` is fc3b54d5, the others the branch (a8c4132d); `auto` is a
build that timed the split by layers beside the two roles on two cards too, with no `--split`.
Prompt seconds, and decode tokens/s of 256 tokens written after it:

| run (load) | 4K prompt | decode at 4K | 32K prompt | 121K prompt | decode at 121K |
|---|---:|---:|---:|---:|---:|
| tensor 1 (1.38) | 6.23 | 59.05 | 24.28 | 81.61 | 54.78 |
| layers 1 (0.15) | 2.81 | 72.30 | 21.60 | 86.70 | 61.76 |
| tensor 2 (1.40) | 6.14 | 57.92 | 24.50 | 81.21 | 51.74 |
| main, tensor (1.42) | 6.37 | 57.32 | 24.31 | 81.80 | 53.85 |
| layers 3 (1.45) | 2.80 | 72.31 | 21.57 | 86.74 | 61.39 |
| auto 3 (0.65): kept tensor | 6.13 | 57.64 | 24.37 | 82.40 | 53.26 |

The agent replay (`tools/agent-replay.py`, 50 turns growing to 76K with side requests every 10)
got stuck in every run on the two cards, on main as on the branch, after turn 11 to 22: the RAM
tier was told to give its experts back while a step waited on them (the pool's line "holds RAM
1.88 GiB of 842.2 MiB (may hold 842.2 MiB)", then the watchdog; the stuck step the drafter lane
met on one card, an issue of its own). Turns 2 to 11 ran in all: a prompt of 1381 new tokens on
average on the cache (3K to 16K), then the reply:

| run | prompt, mean of turns 2-11 | decode, turns 2-11 | wall, turns 2-11 | stuck after turn |
|---|---:|---:|---:|---:|
| tensor 1 | 2454 ms | 57.00 | 31.9 s | 22 |
| layers 1 | 1158 ms | 68.54 | 16.9 s | 13 |
| tensor 2 | 2430 ms | 56.20 | 31.3 s | 12 |
| main, tensor | 2448 ms | 50.32 | 31.0 s | 12 |
| layers 3 | 1165 ms | 67.52 | 15.8 s | 13 |
| auto 3 | 2507 ms | 56.84 | 33.2 s | 11 |

The split by layers decodes 12 to 26 % faster (61.4-61.8 against 51.7-54.8 tok/s at 121K,
72.3 against 57.3-59.1 at 4K), reads a 4K prompt 2.2 times and an agent's next turn on the cache
2.1 times as fast (an agent turn's wall time halves), and the 32K prompt 11 % faster; only the
121K prompt is 6 % slower (86.7 against 81.2-82.4 s). The branch's tensor split is main's
(within the runs' spread; main's replay decode is the lowest, its 4K and 121K decode within).

*The trial does not see it.* `auto` timed the split by layers beside the two roles (6.0 s
against 4.3 s for the two): every layer with the share 13.14 ms a decode step and 457 ms a step
of 512 rows, experts only 10.31 and 264 ms, a range of layers each 12.08 and 229 ms; it kept
experts only (the product 2722 against 2766). The runs decode a token in 17.2 ms on every layer
(at 4K) and 13.8 ms by layers: the trial's step on every layer is 40 % below the real one, its
step by layers 12 % below. The trial runs its steps without the expert store (every expert in a
slot, no route records handled on the host between layers) and without the decode layers as
CUDA graphs (which a session records for the split by layers and not on every layer, #354), so
what costs every layer more in a session is not in it; which of the two it is was not measured.
With the trial's choice the same as before, timing the split by layers on two cards is no gain
here and stays out: two cards still share every layer by default. For the same bias three or
more devices stay by layers unless asked (the trial over them, `Spread::Trial`, is asked only;
the review of 2026-12-16). Asking `--split layer` is what makes agent runs on these two cards twice as fast.

For #196 (two cards read long prompts slower than one): the workers' shares by read speed change
nothing on two cards (one worker takes all the mixer leaves). The split by layers narrows the gap
on short prompts and leaves the long one where it was: the RTX 4070 alone read 4K in 2.14 to 2.29
s, 32K in 13.9 to 17.6 s and 121K in 50.2 to 51.3 s in the prompts round of 2026-12-15
([qwen4-35b.md](qwen4-35b.md), `--ram 16G`, not these holds), against 2.80-2.81, 21.6 and 86.7 s
by layers here and 6.1 to 6.4, 24.3 to 24.5 and 81.2 to 82.4 s on every layer. Not measured
here: one card in the same holds.

## A DFlash drafter on a card of its own, measured (2026-12-16)

*Measured* (2026-12-16, lane drafter, release build of `model/drafter-part` without the load's
measurement (`798a51aed523`), `quiet.sh exclusive`, A B A B, each a session of its own: load,
`tools/flash-ab/bench.py` warm-up and decode suites, stop; temperature 0, thinking off, 300
tokens a reply; the model on the RTX 4070 alone (`--devices 0 --ram 8G --context 32768
--parallel 1`); A the drafter beside the head, B `--draft-device 1` on the RTX 3060; the loads
at each start are in brackets):

**Qwen4 35B-A3B** (`UD-Q4_K_XL`, RadixArk's DFlash2 drafter in BF16 as it is, chosen at the
first load; the n-gram drafter joins):

| Session | Decode, tokens/s (mean of six replies) | Drafts accepted of verified | Expert slots on the 4070 | Taken on the 3060 |
| --- | --- | --- | --- | --- |
| A 1 [8.3] | 42.41 | 467 of 2127 | 3440 (6.69 GiB) | 4 MiB |
| B 1 [8.4] | 57.70 | 358 of 1013 | 4120 (8.02 GiB) | 1969 MiB |
| A 2 [7.8] | 46.13 | 322 of 962 | 3400 (6.61 GiB) | 4 MiB |
| B 2 [8.0] | 57.37 | 240 of 682 | 4120 (8.02 GiB) | 1969 MiB |

The drafter there decodes 25 to 36 % faster. It frees the 4070 of its weights (754 MiB), ring and
scratch: 1.3 GiB more expert slots (680 to 720 more), so fewer misses a step, and the drafter's own
pass on the 3060 costs the step that only drafts no more than the slots give back. The drafter's policy (`as long as
they pay`) drafts less there (fewer drafts verified, a higher share accepted). Replies differ from
session to session in A and in B alike (A 1 against A 2 too): on one card the CPU computes some
misses and the drafts come as the policy decides, so the 35B is not deterministic from run to run
here, and the sessions cannot compare tokens; the GPU tests do (below).

**Qwen3.8-Flash-Next** (the `IQ2_XS` file, its DFlash2 drafter in Q8_0 as it is, chosen at the first
load; the n-gram drafter joins; the same options):

| Session | Decode, tokens/s (mean of six replies) | Drafts accepted of verified | Expert slots on the 4070 | Taken on the 3060 |
| --- | --- | --- | --- | --- |
| A 1 [6.1] | 13.04 | 509 of 1092 | 3984 (5.35 GiB) | 4 MiB |
| B 1 [9.2] | 16.85 | 520 of 1583 | 5088 (6.84 GiB) | 1989 MiB |
| A 2 [9.2] | 13.16 | 521 of 1412 | 3984 (5.35 GiB) | 4 MiB |
| B 2 [9.6] | 16.88 | 569 of 1810 | 5088 (6.84 GiB) | 1989 MiB |

The drafter there decodes 28 % faster: the 4070 holds 1104 more expert slots (a fifth of Flash-Next's
experts in VRAM against a sixth), and Flash-Next on one card is bound by the experts it reads. The
policy drafts more there (its passes cost the 4070 nothing but the wait), at a lower share accepted
and about as many accepted.

**The load's measurement** (2026-12-16 02:44, the branch with it, `64fa4c255dbd`, shared lock, load
11.2): the first load of the 35B with `--devices 0` and its DFlash2 drafter, no `--draft-device`,
measured beside the head, on the RTX 3060 and beside again in 307 s (three loads): "faster there than
both: against the first measurement beside the head answers +60.4 % (+35.4 % at the least, 8
texts), prompts +54.7 %, short answers +103.5 %; against the second answers +22.3 % (+15.3 % at the
least), prompts +23.2 %, short answers +29.0 %". It kept the verdict (`CUDA1`) beside the drafter's
files; the next load read it and put the drafter on the 3060 at once (ready in 25 s). The first
measurement beside the head is the load's first, with the drive's cache cold, which is why both
are asked of the drafter there.

## A layer split's pass hands chunks over group by group (#412, measured 2026-12-19)

*Measured* on Qwen4-35B-A3B (Swift Q6_K, MTP Q8_0, q8 K/V, f16 keys, context 524288, parallel 4,
a fresh prompt cache a session), production preset settings, with the RTX 4070 (PCIe 4.0 x16)
and the RTX 3060 (PCIe 3.0 x4), release builds of `main` `3e13d762` (base) and
`model/pass-overlap` (this branch), two rounds alternating, load average 1 to 7. Each long
prompt session reads fresh 8K, 16K and 32K prompts and then six requests of 300 tokens; prompt
times are tokens a second of the 8K, 16K and 32K prompts, decode is the mean of the three first
and three second asks.

| Layer split | Bounds | Slots | Prompt 8K | 16K | 32K (tok/s) | Decode, first / second (tok/s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| main, measured at load | 0/36/40 | 4300 | 1605-1630 | 2197-2203 | 2182-2189 | 60-65 / 87-94 |
| branch, measured at load | 0/36/40 | 4300 | 1631-1657 | 2346-2351 | 2380-2384 | 61-64 / 83-88 |
| main, `--shares 0.5,0.5` | 0/20/40 | 7380-7400 | 1275-1283 | 1538-1539 | 1534-1541 | 62-64 / 82-84 |
| branch, `--shares 0.5,0.5` | 0/20/40 | 7400 | 1278-1299 | 1692-1696 | 1718-1726 | 62-65 / 80-88 |

- Decode varies with the drafts accepted from run to run (58.5-66.9 % across these sessions): over
  all six decode requests of a 0/36/40 session main averaged 75.8-77.7 tok/s (65.0 % accepted over
  four rounds) and the branch 71.6 and 76.0 tok/s (58.5 and 66.0 % accepted); on 0/20/40 main
  averaged 72.1-73.7 and the branch 71.2-76.3. First asks match (61.9 against 62.2 tok/s on
  0/36/40); the table's lower second-ask column is the branch run with 58.5 % accepted.
- The 8K prompt is 8075 tokens, one 8192-row chunk, so it has one group and does not overlap;
  its time is unchanged (the spread is the cold first prompt). Splitting its single chunk in two
  was slower in every split tried (1150-1217 against 1342-1630 tok/s), because every layer's
  experts are brought twice for its two groups; one chunk stays one group.
- On the 0/36/40 split the overlap reads 16K and 32K 7 and 9 % faster, with 8K and decode within
  the spread. On the fixed 0/20/40 split it reads 16K and 32K 10 and 12 % faster.
- The extra expert reads of the hand-over, per prompt on 0/36/40 (uploads, and the wait summed
  over both device threads, whose waits overlap): 16K 6.44-6.50k to 10.15-10.26k uploads (+56 %),
  wait 1.66 to 1.67-1.73 s; 32K 7.36-7.37k to 19.42-19.48k (+164 %), wait 3.05-3.07 to
  3.56-3.59 s; 8K one chunk unchanged. On 0/20/40: 16K 2.87k to 4.32k (+50 %), wait 2.64 to
  3.07 s; 32K 3.95k to 9.06k (+129 %), wait 4.86 to 6.66 s.
- Hand-off group size, measured on the 0/26/40 split before the bounds trial was put back to
  main's: with one 8192-row chunk a group, 16K read at 2216-2224 and 32K at 2521-2528 tok/s;
  grouping two chunks (16384 rows a group) read 16K at 1771 (one group, no overlap) and 32K at
  2202 tok/s, with 2.8k and 5.6k uploads against 4.0k and 7.8k. Halving the extra uploads does
  not pay for the lost overlap; 8192 rows, one chunk a group, is kept.
- *Agent turns, parallel calls.* `tools/parallel.py --scenarios agents` (two agent sessions at
  once, a 16.6K-token system prompt and 16 tools, five turns each: a cold pair, each alone, a
  warm pair, then prefix-cache probes) and `bench.py --suites agent` (three turns, four tools).
  The first cold turn is 16.7K tokens (two chunks and overlaps); the following turns add only
  5.8-6.2K tokens, one 8192-row chunk, and do not overlap.

| Agents session | Cold pair wall / mean ttft / turn2 ttft (s) | Alone wall / turn2 ttft (s) | Warm pair wall / turn2 ttft (s) |
| --- | --- | --- | --- |
| main 0/36/40, two rounds | 35.4-41.1 / 3.77-3.79 / 6.65-6.89 | 21.0-27.2 / 3.08-5.71 | 16.1-18.9 / 5.24-5.34 |
| branch 0/36/40, two runs | 32.5-34.2 / 3.60-3.65 / 6.41-6.42 | 20.1-22.6 / 3.07-3.10 | 17.7-21.0 / 5.05-5.22 |

  `bench.py agent`'s 6179-new-token second turn read at 1983 tok/s (3.12 s) on main in the quiet
  round and 1974-1815 tok/s (3.13-3.41 s) on the branch; the warm second ask 0.30-0.32 s. The
  prefix-cache probes kept 138.4-138.9k of 140.4-141.3k tokens on both.
- *Why the bounds trial was left as main's.* Plan item 6 of #412 changed the trial of the layer
  bounds to keep the split whose longest device stage is shortest, which on this rig kept
  0/26/40: 0/20/40 stages 383.9/164.5 ms, 0/26/40 108.1/118.6, 0/32/40 127.3/69.5, 0/36/40
  144.1/36.2. With 0/26/40 the 16.7K and long prompts were faster, but the 6.2K agent turns,
  which are one chunk and take the sum of the stages, fell to 1374-1403 tok/s (4.4-4.5 s), 29
  to 42 % slower than 0/36/40, and the concurrent pair's mean ttft rose from 3.8 to 4.4 s. The
  agent turns matter more, so the trial keeps main's whole wide step (0/36/40) and its timed
  stage events and log line were removed.

## The hand-over is chosen for each pass (#412, measured 2026-12-21)

The group-by-group hand-over above was on for every pass. The review of #427 measured it on
the same rig and model with `--ram 12G`, where the RAM tier cannot hold the experts that VRAM
does not and the drive delivers the rest: there it was **8.9 % (16K) and 12.5 % (32K)
slower** than `main` (1770 and 1756 tok/s against 1936 and 1932 at 16K; 1839 and 1825 against
2095 and 2097 at 32K), with 60 % and 156 % more uploads, 1.7k and 3.6k drive misses against
1.1k and 1.3k, and the expert wait summed over both devices 2.6 to 3.9 s at 16K and 3.8 to
7.6 s at 32K. With `--ram 26G` (every expert in VRAM or RAM) it stayed 6.7 % and 9.5 % faster.
A speed path on the default path that loses anywhere is against the rules, and the RAM tier
is elastic, so the choice cannot be a constant of this rig.

**What was built** (`runtime/hand_over.rs`, architecture: `flash-next-prompts.md`, "Overlap by
layers"). Each pass decides when it takes its loan, for all parts at once. Each part keeps a
decayed mean of what its layers take per row without their wait for experts, and, per layer, the
last value of what the layer waited for experts with nothing else to run: in the last pass read
whole, and in a group of the last pass in groups (not a mean: the tiers change from pass to
pass, and the first pass after a load is the coldest). A pass in groups brings the layer's
experts again for each group, so a group is taken to wait as the last pass in groups measured
it, or, where a pass read whole came after it, as long as that whole pass did. The pass is timed
both ways (each part's stage of all the rows in turn, against the parts' stages of the groups as
a pipeline) and goes in groups only where that is shorter, so a RAM tier that shrinks turns the
next pass to whole whichever way the last pass went. What is not measured (the first pass after
a load) is read whole. The log says the choice and its numbers for every pass of two or more groups, for example at
`--ram 12G`:

```
a pass of 32135 rows (4 groups) is read whole by each device in turn: 18.73 s in groups against
15.03 s whole; device 0: 4569 ms a group of 8192 rows (8.9 us a row and layer), of which its
layers wait 1944 ms for experts; device 1: 710 ms a group of 8192 rows (21.7 us a row and
layer), of which its layers wait 0 ms for experts
```

**A first model, not kept.** The wait of a layer was first predicted from what the tiers hold:
the experts a layer's rows missed, uploaded at the time the store timed and read at the
drive's measured rate where no RAM slot held them, against the rounds that hide them. At
`--ram 12G` it read whole as it should (13.3 against 9.7 s for the 32K pass), but at `--ram
26G` it read whole too, where the groups are 9.5 % faster: it put the bring of a layer at 62
to 68 ms against about 25 ms exposed. Experts in no RAM slot are not all stalling reads (many
are read ahead or already on their way), and the experts outside the tiers are the coldest, so
counts and rates overstate the wait. The measured wait of the last whole pass has none of
these gaps, and the first model's code (the drive's rate and the store's residency counts
that fed it) was dropped with it.

**A B A B** (`main` `3e13d762` and this branch, release builds, the same sessions as above:
fresh 8K, 16K and 32K prompts, then six requests of 300 tokens; one exclusive hold for each RAM
size, so nothing else used the GPUs; the load average a session started at is given; tok/s of
the prompt). The first round kept the waits as a decayed mean over about 33 passes and let a
pass in groups measure nothing; the review of it found that the cold first pass then dragged the
choice for many passes and that a machine that only got long prompts could never turn back to
whole. The second round is the code above.

| `--ram` | Round | Session | Load | 8K | 16K | 32K | Uploads 16K / 32K | Drive misses 16K / 32K | Wait 16K / 32K (s) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 26G | 1 | main | 1.5 | 1583 | 2206 | 2174 | 6480 / 7610 | 157 / 362 | 1.65 / 3.12 |
| 26G | 1 | branch | 4.4 | 1672 | 2209 | **2382** | 6468 / 19569 | 191 / 860 | 1.66 / 3.58 |
| 26G | 1 | main | 4.8 | 1661 | 2207 | 2177 | 6566 / 7675 | 178 / 364 | 1.66 / 3.12 |
| 26G | 1 | branch | 6.2 | 1664 | 2209 | **2396** | 6511 / 19532 | 184 / 794 | 1.69 / 3.55 |
| 26G | 2 | main | 6.6 | 1654 | 2210 | 2183 | 6477 / 7617 | 199 / 367 | 1.67 / 3.07 |
| 26G | 2 | branch | 4.7 | 1546 | 2206 | **2366** | 6590 / 19467 | 196 / 802 | 1.68 / 3.71 |
| 26G | 2 | main | 6.3 | 1550 | 2207 | 2180 | 6436 / 7613 | 190 / 377 | 1.64 / 3.15 |
| 26G | 2 | branch | 5.9 | 1540 | 2203 | **2348** | 6395 / 19539 | 178 / 812 | 1.65 / 3.75 |
| 12G | 1 | main | 1.5 | 1119 | 1915 | 2088 | 5970 / 7025 | 1093 / 1283 | 2.76 / 3.80 |
| 12G | 1 | branch | 6.6 | 1142 | 1908 | 2093 | 5885 / 7151 | 1029 / 1305 | 2.74 / 3.83 |
| 12G | 1 | main | 7.1 | 1084 | 1925 | 2068 | 6101 / 7059 | 1117 / 1310 | 2.77 / 3.92 |
| 12G | 1 | branch | 8.2 | 1200 | 1990 | 2110 | 5649 / 6843 | 1045 / 1273 | 2.48 / 3.69 |
| 12G | 2 | main | 2.0 | 1126 | 1784 | 2084 | 6014 / 7155 | 1049 / 1307 | 3.27 / 3.83 |
| 12G | 2 | branch | 8.1 | 1213 | 1238 | 1831 | 5996 / 7045 | 1087 / 1319 | 7.72 / 6.05 |
| 12G | 2 | main | 7.8 | 1199 | 1906 | 2089 | 5998 / 7070 | 1067 / 1311 | 2.76 / 3.80 |
| 12G | 2 | branch | 7.8 | 1154 | 1947 | 2096 | 6024 / 6986 | 1106 / 1308 | 2.60 / 3.73 |
| 12G | 3 | main | 3.9 | 1178 | 1898 | 1985 | 6014 / 7035 | 1071 / 1325 | 2.73 / 4.85 |
| 12G | 3 | branch | 8.4 | 1170 | 1820 | 2001 | 5862 / 7018 | 1029 / 1301 | 3.00 / 4.51 |
| 12G | 3 | main | 8.3 | 1087 | 1817 | 1969 | 5996 / 7097 | 1053 / 1349 | 3.02 / 4.75 |
| 12G | 3 | branch | 9.0 | 1080 | 1770 | 1981 | 5964 / 7104 | 1062 / 1308 | 3.36 / 4.68 |

- At `--ram 12G` the branch reads every pass whole (in all twelve choices of the three rounds:
  16K 10.6 to 12.0 s in groups against 8.9 to 9.6 s whole by the model, 32K 14.4 to 33.4 s
  against 14.0 to 18.7 s) and matches `main`: the means of the 16K prompt over the sessions
  are 1874 (`main`, six) and 1887 tok/s (branch, five), of the 32K prompt 2047 and 2056. The
  default-on hand-over read 1770 and 1756 tok/s at 16K and 1839 and 1825 at 32K. Uploads and
  drive misses are `main`'s. One session of round 2 (branch, 16K 1238 and 32K 1831 tok/s) is
  left out of those means: its expert wait was 7.7 and 6.1 s against 2.5 to 3.4 and 3.7 to 4.9
  s in the others, at the drive misses of the others, so the drive was slow at that moment (the
  host's other users); it read every pass whole as the others did. Round 3 repeated the hold
  because of it. In round 3 the branch reads 16K 1820 and 1770 (`main` 1898 and 1817, the
  spread of `main` is as wide) and 32K 2001 and 1981 (`main` 1985 and 1969).
- At `--ram 26G` the 32K prompt is **7.6 to 10.1 % faster** than `main` in both rounds (round 2:
  2366 and 2348 against 2183 and 2180 tok/s, +8.5 and +7.6 %) with the decode unchanged. The
  choice for it rests on the 16K pass alone (device 0's layers waited 203 ms a stage; the
  first round's mean made it 627 to 650 ms, half of it the cold 8K pass) and the model now
  times the 32K pass at 11.8 s in groups against 13.3 s whole, 11 % apart, as the groups
  measured. The 16K prompt reads whole and equals `main` (-0.1 and -0.2 %): the choice for it
  rests on the 8K prompt before it, the first pass after the load, whose layers waited 1261 to
  1315 ms for their experts while the tiers were still filling (8.5 to 8.6 s in groups against
  7.9 to 8.0 s whole), so it gives up the 6.7 % the default-on version gained there. The
  first pass after a load being the coldest is the cost of measuring instead of guessing; a
  later long prompt chooses by the pass before it.
- The waits of a pass in groups are kept, so a RAM tier that shrinks turns the next pass to
  whole even where no pass has been read whole for a long time (unit test
  `the_waits_of_a_pass_in_groups_turn_the_next_pass_to_whole`), and a rise of the wait after
  many low ones does it at the next pass (`a_high_wait_after_many_low_ones_flips_the_choice_to_whole`).
  Not measured on a machine whose RAM tier shrinks in the middle of a session.
- The choice adds a few means a layer and nothing at load or unload, and no VRAM: the servers
  were ready after 34.0 to 47.2 s at 26G and 33.0 to 43.1 s at 12G (62.1 s once), `main` and branch
  alike.
