# Experiments: Flash-Next prompts

Dated measurement logs, moved here verbatim on 2026-11-24 from the architecture document (now [`../architecture/`](../architecture/overview.md)) and from the former `OPEN.md`. They are not kept current: each names its date, build and machine.

## Wide steps, measured (2026-11-12)

**Wide steps, measured** (2026-11-12, RTX 4070 and RTX 3060, the engine of before (`a7cde70`,
steps of eight rows) and the one with wide steps started one after the other, both with the
n-gram drafts the server made before the draft policy, greedy, 128 tokens, prompts of about 1000 tokens (German, Rust) and 4700 (the long one: prose,
code and German), rounds one to three of the same prompts, the numbers of round three; load
average 2.4 to 9.4 for the layers and 2.6 to 10 for the two on every layer, other agents'
builds in the background; `--chat-var enable_thinking=false`, otherwise the defaults):

| | Layers split, before | Layers split, wide steps | Both on every layer, before | Both on every layer, wide steps |
| --- | --- | --- | --- | --- |
| Prompt, German 1000: tokens/s, time to the first token | 110, 9.1 s | 170, 5.9 s | 141, 7.1 s | 217, 4.6 s |
| Prompt, Rust 1000 | 83, 12.5 s | 103, 10.1 s | 100, 10.4 s | 123, 8.4 s |
| Prompt, 4700 tokens | 100, 50.4 s | 132, 38.1 s | 126, 39.8 s | 166, 30.4 s |
| Generation, German / Rust / long prompt: tokens/s | 42 / 68 / 41 | 53 / 46 / 36 | 70 / 80 / 43 | 58 / 53 / 34 |
| VRAM in use (RTX 4070, RTX 3060) | 11 703, 11 695 MiB | 11 707, 11 695 | 11 683, 11 665 | 11 697, 11 663 |
| RAM, anonymous | 11.80 GB | 11.81 GB | 11.71 GB | 11.65 GB |

The step has 256 rows (`step_rows` with a thirty-second of the memory: 221 and 179 MiB of
step buffers where eight rows took 53 and 45), which costs 0.16 GiB of expert slots on the
RTX 4070 (9.20 to 9.04 GiB). Wide steps alone make the prompts 1.2 to 1.6 times as fast, not the
five to ten times that the kernels alone would allow, and they cost the generating steps
that follow: in this series they miss 1.2 to 1.5 times as many experts (outside a slot, of the picks of
a decode step: 4.1, 12.7 and 7.3 % before and 6.2, 15.0 and 10.7 % after for the layers split;
4.3, 12.6 and 7.8 % and 5.7, 15.5 and 10.5 % for the other), and the generation speeds in the table
lie lower in five of six pairs, within a spread of the runs that is as wide as the difference
(30 to 90 tokens per second by text and run, as before). A step of 2048 rows (an eighth of the
memory, 1.4 GiB of step buffers, 1.1 to 1.2 GiB fewer slots; the layers split) read the prompts 1.3 to 1.8 times
as fast as eight rows, and generated at 47, 33, 34, 29 and 33 tokens per second where eight rows
gave 77, 41, 68, 37 and 69: the slots are worth more than the rows.

What a wide step misses (the same runs, per layer and step of 256 rows, the layers split
and the two on every layer alike): 184 to 243 distinct experts picked of 512, of which 34 to
57 (19 to 29 %) had no slot, against 39 to 45 picked and 2 to 5 of them missed in a step of eight
rows; the layers waited 31 to 62 ms per layer and step for them (the long prompt: 55 to
56), where 126 to 631 steps of eight rows waited 0.3 to 0.9 ms per layer each. In the tool, with the
same 1000 tokens read again (the experts of the text are in the tiers), 512 rows read at 388
tokens per second on the layers split and 357 on the two on every layer; 4000 tokens in slices
of 512 rows read at 112 and 145 tokens per second warm and 67 and 63 cold, in slices of 2048 at
147 and 129 warm (one layer of a slice then waits 160 to 350 ms for 110 to 300 missed experts).

## Float matrices of a wide step, measured (2026-11-12)

**Float matrices of a wide step, measured** (2026-11-12, RTX 4070 and RTX 3060; the engine
of before (`c4e0662`, the float matrices in launches of eight rows) and the one with the
float tile kernels started one after the other, two or three times; the tool, `qwen4exp_run --prefill 1000
--rows 512 --repeat 4 --breakdown` on the first 1000 tokens of this document, of which the
first reading fills the tiers and is left out; load average 3 to 22 from other work):

| | before | after |
| --- | --- | --- |
| Prompt, layers split: tokens per second (three pairs of runs) | 258, 276, 296; 256, 274, 273; 266, 274, 276 | 335, 428, 434; 415, 459, 462; 402, 450, 457 |
| Prompt, both cards on every layer | 288, 314, 314; 292, 312, 315 | 384, 422, 421; 374, 413, 416 |
| Device time of the mixers per step, layers split (25 layers on the RTX 4070, 23 on the RTX 3060) | 207.5 / 344 ms | 52.9 / 78.7 ms |
| The other dense products of the same step | 66.2 / 118 ms | 45.0 / 84.8 ms |
| The host's wait for a layer's picks, layers split | 17.1 to 17.8 ms | 6.5 to 7.0 ms |
| The same, both cards on every layer | 17.7 to 18.4 ms | 9.5 to 9.8 ms |

A layer's two mixers took 8.3 ms on the RTX 4070 and 15 ms on the RTX 3060 and take 2.1 and
3.4 ms; as kernels alone the four products of a layer's mixers are 8.6 / 13.1 ms in launches
of eight rows and 0.8 / 1.3 ms on the tile kernels (the numbers under "Float matrices"
above), so what a mixer costs now is mostly its other kernels. The router alone is worth 5
to 8 % of the prompt: with the router left on its launches of eight rows the same runs read
351 to 425 tokens per second on the layers split and the host waited 7.8 to 8.4 ms for a
layer's picks.

*What it costs in precision.* The float products of a wide step were exact f32 and now read
f16 operands (0.02 to 0.04 % rms a product, see "Float matrices"). The sums are f32 whatever
the step's precision asks for the quantized matrices: with f16 sums, which is what
`Precision::Fast` picks for a float type on these cards, the layers of the made-up model
were up to four times as far from the CPU reference (`every_layer_of_wide_steps_matches_the_reference`:
attention core 6.2e-2 against 1.8e-2 with quantized dense matrices, experts 5.3e-2 against
1.65e-2 with float ones; f16 sums lose a row of small weights among larger ones, and the
recurrent gates have such rows). With f32 sums and float dense matrices the recurrent core
is 7.4e-4 from the reference where it was 3.6e-7, and everything else is where it was
(experts 1.65e-2 after 1.62e-2, attention core 7.7e-3 after 7.9e-3; with quantized dense
matrices 1.59e-2, 0.216 and 1.84e-2 after 1.57e-2, 0.216 and 1.65e-2). What moves are the
discrete choices at near ties: the router of the made-up model with float dense matrices
picked the reference's experts in 2804 of 2816 rows of layers where it had in 2814 (2810
with the router left exact; with quantized dense matrices, whose 8-bit activations move the
router's input a hundred times as far, 2746 after 2734), and in 2 of 28 made-up models one
row of a wide step selected another block in an attention layer, which none did with exact
float products. The tests of the expert types compare the rows that made the reference's
choices and count the others (`ExpertRows` in `tests/qwen4exp_device.rs`). 

*The real file* against its recorded CPU reference (`qwen4exp_run --check` on the German and
the English trace, both cards on every layer, one run each before and after). With the given
tokens read in one wide step, the logits of the last one are 0.023 and 0.032 from the
reference's (relative RMS; 0.126 and 0.061 before) and, fed the reference's tokens, the next
token is the reference's in 160 of 160 German and 79 of 80 English rows (158 and 78 before).
In steps of eight rows, which the float tile kernels do not touch, it is 158 and 80 after 160
and 80. The rows that differ are near ties (the two logits 0.01 to 0.15 apart), and which
rows they are changes from run to run with the misses the CPU serves, as before.

## Transit, measured (2026-11-12)

**Transit, measured** (2026-11-12, RTX 4070 and RTX 3060, the engine of before (`c4e0662`:
every miss of a wide step takes a slot of its layer) and the one with transit started one
after the other, `--chat-var enable_thinking=false`, otherwise the defaults (steps of 512
rows, no drafts), greedy, 128 tokens; per round a short German question, German prose of
1000 tokens, Rust of 1034, the short question, the long prompt of 5033 tokens (prose, code
and German), the short question; the numbers of the second of two rounds; other agents'
builds ran on the machine, the load average is given):

| | Both on every layer, before (load 12 to 16) | The same, transit (load 6 to 7) | Layers split, before (load 6 to 7) | Layers split, transit (load 3.5 to 4) |
| --- | --- | --- | --- | --- |
| Prompt, German 1000: tokens/s, time to the first token | 185, 5.4 s | 255, 3.9 s | 165, 6.1 s | 231, 4.3 s |
| Prompt, Rust 1034 | 104, 10.0 s | 174, 6.0 s | 41 (77 in the first round), 25.2 s | 152, 6.8 s |
| Prompt, 5033 tokens | 141, 35.9 s | 224, 22.5 s | 112, 45.1 s | 198, 25.4 s |
| Generation after the prompt, German / Rust / long: tokens/s | 24 / 21 / 23 | 32 / 36 / 30 | 26 / 11 / 23 | 36 / 32 / 32 |
| The short question before and after the long prompt | 24, 32 | 36, 32 | 8, 28 | 34, 33 |
| Read from the file for the long prompt | 23.1 GiB | 7.7 GiB | 25.1 GiB | 9.0 GiB |

The engine of before ran at a higher load in the first pair and was disturbed in the Rust
request of the second (and the short question behind it), so its generation numbers there are
too low: at a load of 5 to 6 it generated at 35, 28 and 23 tokens per second after the three
prompts and answered the short question at 32 and 30 (prompts then: 188, 98 and 130 tokens per
second). The transit columns are of two builds of this work (`6213d28`, `e6f12f6`); the last
rules (`373b0b3`) were measured against the build before them, the tier fixed with `--ram
10G`, at a load of 3 to 4: the long prompt at 211 and 208 tokens per second the first time a
server sees it and 248 and 245 the second, German prose as the first request at 123 and 117,
generation at 34 to 40. What a server reads first after its warm-up is bound by the file and
gains least: German prose 120 before and 107 with transit in one pair, 62 and 117 in the
other; the long prompt 123 and 213, 112 and 180. Run again with the final rules and the tier
fixed, on a machine at a load of 14 to 19, German and Rust were 173 and 85 before and 222 and
152 with transit, and the long prompt 126 and 118: the load and the drive decide a run, so
the engines were always measured next to each other.

What moved (the tool, both cards on every layer, the tiers filled from the recorded routing
of other texts, then 4700 tokens of the long text read three times in steps of 256 rows, the
tier fixed at 9 GiB, load 17 to 31): before, every reading uploaded 53 000 to 57 000 experts
into slots, evicted as many, copied 29 000 to 35 000 of them down to RAM and read 19 000 to
24 000 from the file (26 to 33 GiB), the third reading of the same text like the first; the
layers waited 32 to 80 ms each (per part) for their misses, 74 to 89 % of a layer's time,
and it read at 37, 64 and 90 tokens per second. With transit the three readings read 25, 14
and 14 GiB from the file, 20 000, 600 and 80 experts took a VRAM slot, the layers waited 67,
15 and 15 ms (86, 60 and 60 %), and it read at 45, 168 and 169 tokens per second. A slice of
256 rows misses 29 to 35 of the 124 experts it picks per layer and part either way: the slots
hold what they hold. A miss whose bytes are in RAM costs the link and no more (0.25 to 0.3
ms an expert over both cards, 0.07 to 0.12 ms on the RTX 4070 and 0.5 to 0.7 on the RTX
3060, against 0.9 to 2 ms before), so the churn was the cost and not the link; the RTX
3060's link (8 GT/s, four lanes) is what the misses of its layers wait for now. The first
reading of a short prompt on tiers of other texts is the case transit does not help and
sometimes hurts (1000 tokens: 86 before and 35 with transit at that load, 55 and 49, 107 and
84 on a quieter machine): nearly every miss takes a slot then and most of what they evict is
copied down; why that costs more than the old path's own copies is not understood.
Generation right after a reading, in the tool: 41.5 and 15.3 tokens per second before (after
1000 and after 4700 tokens, the second at a load of 29), 33.9 and 24.1 with transit.

- *The transit slots.* 16, 32, 64 and 128 slots per device read a second reading of 2500
  tokens at 200, 207, 215 and 223 tokens per second (steps of 512 rows, load 11 to 15; the
  first reading is bound by the file and shows the load: 86 to 98) with 4.3, 2.5, 1.45 and
  1.02 rounds after the first per layer. The plan's rule (half of the experts of a layer
  that have no VRAM slot: 56 to 58 here, 82 MiB per device) is where the rate stops growing
  for the memory.
- *Reading ahead on a guess.* With the guess (what the wide step before missed in the layer
  and no tier holds) a reading of 2500 tokens read 14.0 to 15.0 GiB from the file against
  12.3 to 12.4 without and a second reading 4.0 to 5.7 against 2.9, and ran at 69 and 96
  tokens per second against 102 and 107, and 221 and 214 against 259 and 277 (on, off, on,
  off; load 25, 12, 9, 5). Of the guessed reads 48 % were used in a first reading and 8 to
  14 % in a second: what a step read and the heat keeps is in RAM afterwards, so what is
  left to guess is mostly what one row used.
- *The rows of a step.* 4700 tokens in steps of 256, 512 and 1024 rows (the tool, a second
  reading, load 4 to 6): 100, 112 and 126 tokens per second, while the layers of a step take
  0.41, 0.86 and 1.77 s before any expert (2.9 s at 2048 rows). More rows bring each expert
  for more rows at once, 12 % of rate for twice the rows, and keep every other request
  waiting twice as long.

What bounds the prompt now:

- *Bringing the missed experts.* A slice of a long prompt picks 40 to 80 % of the experts of
  every layer, the tiers hold 55 % in VRAM and 30 % in RAM, so every slice misses a quarter
  to a third of what it picks, and the next slice misses most of them again: they are
  uploaded again at the link's speed (3 GiB/s on the RTX 3060), which is 60 % of a layer's
  time when their bytes are in RAM. What no tier holds is read from the file when the
  record names it, all reads of a layer at once, and the layer waits for the last: the
  file gave 0.7 to 1.0 GiB/s on this machine while others used the drive, and a first
  reading takes 4 to 13 GiB from it.
- *The dense part of a layer.* The host waited 18 to 40 ms per layer and slice of 512 rows for the
  router's picks; that is the device's time through the mixers, the projections and the
  recurrent layer. The mixers' matrices are BF16; eight rows at a time over four streams
  they took 4 ms a read on the RTX 4070 and 7 on the RTX 3060 at 512 rows (the fused read
  took 7.5 and 24). On the float tile kernels a read takes 1.1 and 1.7 ms and the host waits
  7 to 10 ms for the picks (see "Float matrices of a wide step, measured" above).
- *The host in every layer.* The first round runs while the picks travel to the host, but the
  next layer cannot be enqueued before the host has the misses of this one: a layer without
  misses costs one round trip of the record (about 0.1 ms); the waves would take that out too.

## Large prompt steps on lent VRAM, measured (2026-11-22)

*Measured* (2026-11-22, the IQ2_XS file, the server, `--ram 8G`, `--context 40960`, both cards
on every layer through the driver with peer access; a prompt of 8016 tokens and one of 33 323
of this document read with `max_tokens` 1, each server started from the same usage profile;
the old path is the same build with `-b 512`, which takes the steps a prompt took before; each
pair of runs in one turn of the GPU, the load given; files read are the store's bytes from the
file, uploads its copies into VRAM and transit slots):

| Pair, load | Path | 8k: tokens/s, read, uploads | 32k: tokens/s, read, uploads |
| --- | --- | --- | --- |
| 1, 5.6 to 6 | steps of 512 rows | 191.4, 36.7 GiB, 52 625 | 239.3, 138.6 GiB, 205 885 |
| 1 | lent steps of 4096 rows | 309.6, 22.9 GiB, 22 901 | 298.2, 84.2 GiB, 92 840 |
| 2, 4.4 to 4.6 | lent steps of 4096 rows | 342.7, 22.9 GiB, 22 855 | 395.1, 84.4 GiB, 92 794 |
| 2 | steps of 512 rows | 203.9, 36.8 GiB, 52 712 | 210.8, 139.1 GiB, 205 959 |

On one card (the RTX 4070, the same file and `--ram 8G`, load 3.9 to 5.2) the prompt of 8016
tokens read at 49.1 tokens/s in steps of 512 rows, 148.5 GiB from the file and 151 328 uploads,
and at 206.2 tokens/s in lent steps of 4096 rows, 42.5 GiB and 39 199 uploads (a second pair,
lent steps first, at a load of 17 to 33: 199.3 against 40.1 tokens/s, the same bytes): where the
tiers hold little, every step of 512 rows reads most of the file again.

What a prompt reads from the file by the rows of its lone steps (both cards, a prompt of
31 992 tokens; the bytes do not depend on the load, the speeds do): 512 rows about 139 GiB,
2048 rows 98.3 GiB, 4096 rows 81.5 GiB.

The plan's estimate took 4096 rows on these cards (8192 would need 5.7 GiB of the mixer's 8.2
GiB of slots, more than its largest pool lends above the floors). Prompts read 1.6 to 1.7
times as fast at 8k and 1.25 to 1.9 times at 32k, with 38 % fewer bytes from the file and 55
to 57 % fewer uploads; what is still read is what the lent slots held (the loan takes about
half of the mixer's slots for the prompt) and what a 4096-row step picks that the tiers do not
hold, again for each step. Without the driver's peer access (the layers split, the run of the
same morning) the old path read the same prompts at 56 to 125 and 136 to 172 tokens/s,
reading 37.9 and 145.7 GiB.

*A request behind a prompt read alone* (the 32k prompt; 20 s after it, a request of 40 tokens
for 8 tokens, streamed; the same server pair, load 4.7 to 5.5): with steps of 512 rows its first
token came after 2.68 s and the long prompt took 134.6 s (241 tokens/s); with lent steps of 4096
rows after 13.47 s, the long prompt 85.4 s (380 tokens/s). The request waits for the lent step
in flight, about 11 s here, and then for a piece of its own (with lone steps of 1024 and
2048 rows, measured while other work loaded the machine to 13 to 23, it waited 9.5 and 12.3 s,
the long prompt read at 147 and 208 tokens/s); a step cannot be cut, so what the
owner asked for (no request waits seconds behind a long prompt) needs the interruptible pass
of "Long prompts layer by layer" in `../architecture/flash-next-prompts.md`, or a lone step bounded in time.

## Long prompts layer by layer, measured (2026-11-23)

*Measured* (2026-11-23, local, the IQ2_XS file through the server, `--ram 8G`, `--context
40960`, a fresh cache and no usage profile; a prompt of 17 000 tokens of this document with 64
tokens after it, then the same length of other text with a request of about 40 tokens for 8
tokens sent 10 s after it; the base is `flash/prompt` (a44474e, lent steps of 4096 rows on two
cards), both built alike; alternating, the load 2 to 6):

| Cards, round | Build | 17k prompt | Read from the file | Uploads | Tokens/s after it (2-16, 17-32, 33-64) | The short request's first token | The long prompt meanwhile |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Two, 1 | passes | 45.5 s | 53.8 GiB | 43 151 | 11.9, 17.6, 15.5 | 2.45 s | 60.9 s |
| Two, 1 | base | 55.7 s | 64.2 GiB | 50 628 | 7.5, 9.2, 13.9 | 20.7 s | 51.2 s |
| Two, 2 | passes | 44.6 s | 54.1 GiB | 43 335 | 11.8, 17.2, 15.0 | 0.91 s | 42.0 s |
| Two, 2 | base | 52.3 s | 60.2 GiB | 47 171 | 9.9, 15.8, 12.9 | 58.0 s | 104.1 s |
| One, 1 | passes | 53.5 s | 72.9 GiB | 57 517 | 8.8, 13.3, 9.8 | 1.68 s | 55.9 s |
| One, 1 | base | 83.8 s | 78.8 GiB | 63 992 | 4.8, 9.9, 8.9 | 27.7 s | 66.2 s |
| One, 2 | passes | 54.9 s | 73.5 GiB | 58 186 | 8.7, 12.7, 9.4 | 1.72 s | 55.4 s |
| One, 2 | base | 67.1 s | 79.0 GiB | 63 873 | 5.9, 10.5, 9.3 | 27.4 s | 65.9 s |

These passes were still cut where checkpoints were due (16 384 and the anchor), and the two
steps after the cuts read most experts again. With the checkpoints saved inside the pass (the
same day, one round each, the load 1.5 to 3.6):

| Cards | Build | 17k prompt | Read from the file | Uploads | Tokens/s after it (2-16, 17-32, 33-64) | The short request's first token | The long prompt meanwhile |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Two | passes | 26.0 s | 13.3 GiB | 13 420 | 15.2, 18.6, 16.4 | 0.77 s | 35.5 s |
| Two | base | 54.6 s | 63.5 GiB | 50 277 | 9.4, 14.1, 13.7 | 20.7 s | 68.5 s |
| One | passes | 20.9 s | 25.5 GiB | 22 797 | 9.7, 11.0, 9.8 | 1.76 s | 23.0 s |
| One | base | 62.2 s | 79.4 GiB | 64 861 | 5.3, 10.3, 9.3 | 48.8 s | 136.2 s |

The prompt reads 2.1 times as fast on two cards and 3.0 times on one, with a fifth to a third
of the reads on demand (the reads ahead of the next layer are not in that column) and of the
uploads; the tokens right after it are 1.2 to 1.3 times as fast (the loan of a pass of 17 000
rows is about 0.9 GiB where a lent step of 4096 rows took 2 GiB of slots), and a request that
comes during the prompt gets its first token after 0.8 to 1.8 s instead of 21 to 49 s.

## Two first tokens after lent steps with the CPU's share (2026-11-27)

*The question* (issue #69): on the made-up model of `tests/qwen4exp_runtime.rs` (the file with
BF16 gate and up and Q4_0 down), `prompt(300, 7)` read alone in lent steps of 32 rows (own
scratch 8 rows), placement One, a fresh engine per run, the first token's log-probabilities are
58 -1.80..-1.83 and 22 -2.21..-2.25 in most runs (the CPU reference: 58 -1.812, 22 -2.245) and
58 -2.11..-2.16, 22 -2.10..-2.14 in the others (58 or 22 on top). It was classified as a defect
on 2026-11-25 because the reference puts 58 0.433 logits ahead of 22. It is not one: the
prompt's rows meet near ties upstream, of the routers and of the attention selection, which the
CPU's share tips.

*How often* (the local cards, a debug test of N fresh engines): on main 5e494226 1 of 16 runs
(load 34), 0 of 192 (load 30 to 40; 64 each with the misses served as measured, by the CPU and
uploaded), 0 of 96 (load 0.1 to 0.6, measured and CPU); on main 29c277e0 0 of 192 (load 34 to
58), 3 of 250 with a read of every wide layer behind a wait for the device (load 34 to 48), 2 of
400 with no wait (load 23 to 28); on main 372763fb 2 of 400 (load 3 to 5). With every miss
uploaded never. In those runs the CPU computed
1 to 101 (row, expert) pairs of the lent steps (30 to 170 experts by the store's count with the
token after); when the item was found (main 2340ca0 8 of 12 runs, acb2587 6 of 8) it computed
230 to 450 experts of the prompt.

*The CPU's share computes right.* In the 250 runs with the read of every layer (3 of them in
the other state), for every job of a wide step: the RAM slots' bytes equal the file's before
and after the job; the sums are within 5 % of an f64 computation from the file's weights and
the job's int8 rows (the int8 hidden values of the CPU's down product make up the rest); the
int8 rows the CPU read equal the device's after the layer; the device's copy of the sums
equals the host's.

*Where the other state comes from* (the router's picks of every row and layer, and its logits
computed again on the host from the read MoE inputs, which the device's buffer does not keep:
`pick_rows` overwrites it):
- The first token follows the last row's layer 7: in the other state row 299 picks expert 37
  instead of 13 (13 ahead by 0.15 to 0.18 logits in the common state).
- All three runs in the other state part from the others at row 175 (step 5): its MoE input is
  28.6 % off at layer 3 (of its largest value; 0.2864 to 0.2868 in all three), 17.7 % at layer
  4 and 59.7 % at layer 5, where the layers before differ by the 0.5 % of expert 10 of layer 2,
  which the CPU computed for that row (int8 rows against the f16 of the many-row kernels).
- Layer 3 is attention with a budget of two blocks and three cells. The reference's selection
  of row 175 takes block 25 at a score of 21.0321 before block 30 at 21.0262. With these two
  turned, the reference's MoE input of row 175 changes by 28.5 % at layer 3, 17.7 % at layer 4
  and 59.3 % at layer 5, its router gaps after it are those of the runs in the other state
  (0.683 against 0.678 to 0.682 at layer 3, 0.218 against 0.203 to 0.215 at layer 4, where the
  picks change): the runs in the other state took the other side of that near tie.
- From there further near ties lead to row 299: the runs in the other state differ from run 0 in
  40 to 51 routed rows, runs in the common state among themselves in 13 to 25. The CPU computed
  expert 10 of row 175 at layer 2 in 147 of the 250 runs (144 in the common state): it tips
  the selection only together with the rest of the step's rounding. The reference with the
  selection turned, alone or with a run's CPU pairs in int8, ends in the common state; the
  device's f16 sums differ from it at the later near ties.
- The reference reaches the other state alone: with the inputs of a random half of its (row,
  expert) pairs rounded to int8 as the CPU's share does, 5 of 100 seeds end there (58 -2.11 to
  -2.15); of its 56 routed rows whose last pick leads the next expert by less than 0.01 logits
  (the smallest 0.00037), turning one, layer 1 row 294 (0.0036), gives 58 -2.144, 22 -2.109.
- Forcing the CPU's share of a run in the other state onto later runs (a list of step, layer
  and expert) gave the common state in 72 of 72 runs, but a part of each list was not in RAM in
  those runs, so the split was not the same: no conclusion either way.

So the first token's margin says nothing of how near the answer is to turning on this prompt.
The made-up model's routers and selections have near ties every few rows, and which of them
tips depends on which experts the CPU computes (by the cost model, from run to run); the CPU's
arithmetic is the decode steps' by design (int8 rows). The test
`lent_steps_with_the_cpus_share_give_the_reference_token_run_after_run` reads `prompt(300, 8)`
instead (16 first by 1.06 logits over 70; none of its 51 router decisions below 0.01 turns the token in
the reference, nor do int8 rows on half the pairs in 40 seeds) on lent steps, the CPU taking
every miss it can and as the costs say, six fresh engines each, in every placement: 3 rounds of
36 runs on main 29c277e0 and 3 on 372763fb gave the reference's token (load 1 to 2.7; 323 to
1943 experts on the CPU per placement and mode). The debug code of this search (the reads, the checks, the forced split, the reference's
injected int8 rows and turned decisions) is not in the tree; `fix/lent-cpu-share`'s notes say
where it was kept.

## Two prompts at once on one card (2026-12-04, #165)

Flash-Next IQ2_XS on the RTX 4070 alone (`--devices 0 --ram 8G --parallel 2 --context 32768
--drafters none`; 5088 expert slots in VRAM, 21.8 % of the experts, about 4800 in RAM), the base
`794cd762` against `1d31caaf` (a long prompt waits for a paused pass; the binary measured was built before a rebase that changed no code of it), A B A B, each session
started fresh from the usage profile, `/v1/completions` with `max_tokens` 8 and distinct slices of
Rust and Markdown of about 3800 tokens (nothing from the cache). Load at the start 2.4, 13.4, 15.3
and 8.1 (other agents' work beside, under the quiet lock held exclusively). The prompt eval time of
each request, in seconds:

| | before, 1 | after, 1 | before, 2 | after, 2 |
| --- | --- | --- | --- | --- |
| One alone (3614 tokens) | 19.0 | 18.6 | 34.3 | 17.8 |
| Two, the second 1.5 s after the first (3756 and 3880 tokens) | 583.4, 566.1 | 17.5, 34.3 | 278.2, 259.9 | 17.2, 34.8 |
| Two sent at the same instant (3976 and 3705 tokens) | 19.0, 74.0 | 17.8, 35.4 | 205.1, 222.1 | 17.5, 34.5 |

Before, the prompt that came while the first's pass ran was read in pieces of 64 rows (the price of
a step halves the piece from the own 256 rows until it fits 500 ms) beside the first's paused pass,
6 to 19 tokens a second, and the first waited for it whenever its pass held its last row (it was
then taken for a generating sequence). After, the first's pass goes on and the second is read in a
pass of its own after it: the first's time is that of a prompt alone, the second's that of two.
The two of the last row were sent at the same instant (no gap, `pair(3, 4, 0.0, ...)` in the
client), so either can be read first: the 3976-token prompt, listed first, was read first in each
session after the fix.

Chat requests take the same path (the review's check, `/v1/chat/completions`, one user message of
about 3800 tokens each, the second sent 1.5 s after the first, the same model and options, one
session each under the shared quiet lock, load 2.4 and 14.0 at the start): before, 287.0 s and
249.9 s of prompt eval; after, 24.8 s and 41.5 s.

## Equal passes and the inbox by the cores on Flash-Next (2026-12-15, `model/prompts-2`, #304)

*Measured* (the fix round of `model/prompts-2`: the UD-Q4_K_XL file on the RTX 4070 alone,
`--devices 0 --context 65536 --ram 16G`, a fresh server and prompt cache each run, a warm prompt
of 5018 tokens first, 16 tokens written; each table one exclusive hold, A B B A, the load 1.39 to
1.48 at every start; main is ee121af9; drive is what the process read, in GiB):

| run | 4K (4025 tokens), s | drive | 32K (33 678 tokens), s | drive |
|---|---:|---:|---:|---:|
| main, 1 | 45.50 | 57.3 | 89.91 | 101.3 |
| branch 719bfd55, 1 | 45.49 | 57.6 | 103.72 | 119.1 |
| branch 719bfd55, 2 | 45.40 | 57.4 | 103.47 | 118.6 |
| main, 2 | 45.39 | 57.3 | 89.88 | 101.2 |

The inbox by the cores and the guesses after a layer's first micro-batches change nothing at 4K
(one pass). The equal passes made the 32K prompt 15 % slower: cut in two of 16 839 rows, the second
pass reads from the drive nearly every expert the first did, where main's second pass of 910 rows
picked fewer (18 GiB more). On the 35B the tiers hold every expert and the equal passes gain; here
they cannot. So the conductor now cuts at the widest pass when the model's passes read the drive
(`Model::passes_read_the_drive`, 50bedc99; the load logs "the tiers lack a place for some
experts"):

| run | 32K, s | drive |
|---|---:|---:|
| main, 1 | 90.85 | 103.0 |
| branch 50bedc99, 1 | 90.87 | 102.8 |
| branch 50bedc99, 2 | 90.70 | 102.7 |
| main, 2 | 90.44 | 102.6 |

The same as main. A 4K prompt on Flash-Next reads 57 GiB from the drive (88 tokens/s): a pass reads
every expert its rows pick that the tiers do not hold (1584 VRAM slots, 6.4 % of the experts, and
a RAM tier of 15.7 GiB here).

## A large `--ubatch-size` lent for the pass, measured (2026-12-18, #409)

Qwen4-35B-A3B at the production preset (Swift Q6_K, RTX 4070 and RTX 3060 with a tensor split
and the patched libcuda, `ram=26G`, MTP Q8_0, q8 K/V, f16 keys, context 524288, parallel 4, a
fresh prompt cache), `main` (`31ab5843`) against the branch, alternating, two rounds. Each
session reads fresh prompts of 2048, 8192, 16384 and 32768 tokens and then six requests of 300
tokens, so the decode is that of a model that has just read long prompts (`bench.py`, the
engine's own `timings`); the expert counters are the `/metrics` of the six decode requests.
Load average 6.0 to 9.9.

| | Slots (4070 + 3060) | Prompt 2K | 8K | 16K | 32K (tok/s) | Decode, first / second (tok/s) | Picks without a slot | Disk misses | Wait for the file |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| default, `main` | 7520, 7480 | 395.6, 404.3 | 1326.7, 1327.2 | 1614.2, 1617.2 | 1654.3, 1657.2 | 51.8 / 84.0, 52.8 / 81.7 | 8.8 %, 7.7 % | 3324, 3078 | 6.4 s, 5.9 s |
| default, branch | 7440, 7480 | 407.8, 415.2 | 1336.1, 1355.2 | 1622.9, 1621.8 | 1659.6, 1668.9 | 51.2 / 80.7, 53.4 / 80.2 | 8.2 %, 8.3 % | 3223, 3321 | 6.3 s, 6.2 s |
| `--ubatch-size 8192`, `main` | 4960, 4960 | 431.6, 478.5 | 1164.5, 1145.9 | 1142.9, 1150.2 | 1462.4, 1476.4 | 39.8 / 58.8, 44.7 / 65.4 | 9.7 %, 9.9 % | 3787, 3725 | 8.8 s, 7.5 s |
| `--ubatch-size 8192`, branch | 7280, 7320 | 342.6, 414.9 | 1067.9, 1175.3 | 1246.4, 1354.2 | 1521.7, 1671.6 | 51.0 / 85.9, 53.2 / 86.4 | 8.8 %, 8.3 % | 3304, 3210 | 6.2 s, 5.7 s |

- Without the flag the branch is the default: the same slots, prompts and decode, within the
  spread of the runs.
- `--ubatch-size 8192` on `main` keeps the scratch of 8192 rows for good (4.8 GiB on the 4070,
  1.7 GiB on the 3060): 4960 slots, prompts 11 to 29 % slower, decode 14 to 25 % slower, more
  picks without a slot, more disk misses and a longer wait for the file. That is the issue's
  measurement.
- On the branch the flag keeps no such scratch: 7280 to 7320 slots, the default's 7440 to 7520
  less what the step inputs of an 8192-row step take for good (about 275 MiB on the 4070 and
  200 MiB on the 3060). After the prompts the decode is the default's (51 to 53 and 86 tokens
  a second, the same picks without a slot, disk misses and wait for the file). The pass runs
  micro-batches of 8192 rows on VRAM the slots lend for it and give back after it ("a prompt
  read layer by layer runs micro-batches of up to 8192 rows on VRAM the expert slots lend for
  the pass, beside steps of 512 rows in the parts' own memory").
- That does not make the prompts faster: 8K and 16K lie 12 to 23 % below the default, 32K
  between 9 % below and equal. A wider micro-batch reads a layer's experts no fewer times (the
  chunks of a pass are 8192 rows whatever the micro-batch width), and the scratch it borrows
  takes slots from the pass's own rounds for its time. The default stays at 512 rows.
- The first prompt of a session (2K) is the cold one, 342 to 478 tokens a second with the
  experts read from the drive; its spread says nothing.

## The same with a small RAM tier: decode slower than the default (2026-12-21, #409)

The review's A/B of the branch, Qwen4-35B-A3B Swift Q6_K with MTP, both cards with a tensor
split, q8 K/V, f16 keys, `--parallel 4`, context 524288, but `--ram 12G` (the tier holds less of
the file than at 26G), a fresh prompt cache per session, fresh prompts of 2K (cold, not
counted), 8K, 16K and 32K tokens, then six 300-token requests. Two rounds of four arms in
exclusive holds, load 1.9 to 6.8. Prompt tok/s; decode is the mean of the six requests (the
last five in brackets); slots are `ares_expert_vram_experts` at the end.

| Arm, round | Slots | 8K | 16K | 32K | Decode (last 5) | Picks without a slot | Disk misses |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| main default r1 | 7560 | 1620 | 1593 | 1595 | 81.2 (85.4) | 5.8 % | 87 |
| main default r2 | 6960 | 1493 | 1518 | 1558 | 79.4 (84.1) | 6.7 % | 124 |
| branch default r1 | 7560 | 1597 | 1574 | 1588 | 89.0 (92.1) | 3.7 % | 63 |
| branch default r2 | 7240 | 1527 | 1547 | 1571 | 84.5 (88.4) | 5.1 % | 95 |
| main `-ub 8192` r1 | 5200 | 1198 | 1429 | 1429 | 54.4 (56.1) | 8.0 % | 3719 |
| main `-ub 8192` r2 | 5200 | 1204 | 1438 | 1401 | 53.0 (55.1) | 8.5 % | 4075 |
| branch `-ub 8192` r1 | 6920 | 1233 | 1429 | 1686 | 61.0 (64.7) | 6.7 % | 3087 |
| branch `-ub 8192` r2 | 6920 | 1447 | 1493 | 1540 | 63.5 (65.6) | 6.0 % | 118 |

- Without the flag the branch equals main within the spread.
- With `-ub 8192` the branch keeps about 1700 slots more than main (6920 against 5200), and its
  decode is 61 to 64 tok/s against main's 53 to 54.
- **Against the default, the flag still costs decode here: 25 to 31 % after the long prompts,
  and 20 % with no long prompt at all** (2K then six requests: 97.8 and 94.5 against 76.0 and
  76.7 tok/s). The slot count is not the cause: main's default at 6960 slots decodes 79.4. The
  wide width sizes route records (17.5 MiB), step inputs (181 MiB) and the exchange (58 MiB)
  against 1.3, 13 and 4 MiB at the default, and the CPU computes more misses (4492 against
  1957 expert computations, 2.0 s against 1.2 s of wait). Which of these costs the decode is
  not found yet.
- Prompts are no faster than the default: 8K −23 % and −5 %, 16K −9 % and −3 %, 32K +6 % and −2 %.
- So a large `--ubatch-size` stays slower than the default on these cards; this change makes it
  less slow than on main, and the default is untouched. The width is kept as the base for a
  wider micro-batch once its decode cost is found (#409).

