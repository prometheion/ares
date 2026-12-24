# Experiments: several agents on one mixture

Dated measurement logs. They are not kept current: each names its date, build and machine.

## Conversations against the experts they displace, 2026-12-24 (#501, #483)

Main at 12d3ea43 against the branch of #501. The machine: RTX 4070 and RTX 3060, 31 GiB of RAM, 16
cores, model and `--cache` on one QLC drive (0.5 to 1.8 GiB/s while the engine reads experts). K and V
in q8, no drafter.

### What dropped what, on main

- The far K and V of one conversation ranked above the tier of experts, those of all others below it,
  so the trim after a request took them.
- The floor held two checkpoint places whatever `--parallel` said. The log of the prompts that read all
  of their text again says so: "there was no place for a nearer one", "a newer one took the place of the
  nearer".
- What a byte of the cache in RAM was worth counted only the pages read back from RAM: 0 in every run
  here.

### Four agents

`tools/agent-load.py --agents 4 --turns 5 --reply-tokens 60 --tool-chars 8000 --tool-seconds 8`, the
prompts up to 19 500 tokens, `--parallel 4`. One server after another in one hold of the machine, no
builds beside it. The first token is that of the turns after the first.

| Flash-Next IQ2_XS, both cards, `--ram 12G` | Main | Branch, two runs |
| --- | ---: | ---: |
| The whole run | 257 s | 162, 178 s |
| Later turns that read all of their text again | 6 of 16 | none |
| Rows replayed | 103 130 | 85, 196 |
| First token, median | 25.9 s | 11.9, 13.6 s |
| First token, the longest | 114.5 s | 55.9, 65.7 s |
| Decode, median over the replies | 55 ms a token | 53, 55 ms |
| Experts read from the drive | 88 799 | 57 083, 56 847 |
| The tier in RAM at the end | 11.04 GiB | 10.30 GiB |

The load of the machine fell from 23 to 4 while they ran, main first; there was no time for a second run
of main.

| Qwen4-35B-A3B Q6_K, the RTX 4070 alone, `--ram 10G`, `--turns 4` (load 6 to 10) | Main | Branch |
| --- | ---: | ---: |
| The whole run | 241 s | 173 s |
| Later turns that read all of their text again | 4 of 12 | none |
| Rows replayed | 63 223 | 14 |
| First token, median | 29.3 s | 21.6 s |
| First token, the longest | 122.0 s | 84.8 s |
| Decode, median over the replies | 105 ms a token | 79 ms |
| Experts read from the drive | 103 321 | 74 816 |
| The tier in RAM at the end | 9.08 GiB | 8.72 GiB |

Decode is measured between prompts that are read, so fewer replays make it look faster; it is not a
claim about a step.

Main's turns that read all of their text did so for want of a checkpoint place. Two agents with longer tool runs show
the other loss: `--agents 2 --turns 4 --reply-tokens 120 --tool-chars 16000 --tool-seconds 15 --stagger
20`, `--parallel 2`, other lanes' builds on the machine (load 9 to 13, main first).

| Flash-Next, two agents | Main | Branch |
| --- | ---: | ---: |
| The whole run | 171 s | 121 s |
| Prompt tokens of later turns found in the cache | 55 % | 72 % |
| Turns that found only the first 6 900 tokens of a text of 9 400 to 17 000, the K and V beyond gone | 3 of 6 | none |
| Rows replayed | 31 754 | 1 |
| First token of later turns, median, longest | 22.5, 50.8 s | 10.1, 11.9 s |
| Decode, median over the replies | 26 ms a token | 23 ms |
| Experts read from the drive | 48 017 | 31 832 |

**With `--cache`** the four agents resume on both builds, so the branch changes little (Flash-Next as in
the first table, beside other lanes' builds, main first):

| Flash-Next, `--cache` | Main | Branch (three places) | An earlier build with three | The same with six |
| --- | ---: | ---: | ---: | ---: |
| The whole run | 276 s | 262 s | 264 s | 238 s |
| Rows replayed | 1 | 129 | 129 | 1 |
| First token, median, longest | 23.8, 152 s | 23.2, 125 s | 25.8, 97 s | 22.0, 85 s |
| States read back from the drive | 1 | 1 | 1 | 0 |
| Written to the drive | 2.9 GB | 2.9 GB | 2.8 GB | 2.8 GB |
| The tier in RAM at the end | 10.62 GiB | 10.38 GiB | 10.31 GiB | 9.94 GiB |

These times hold no comparison: the drive and the cores were shared. Six places spare 128 replayed rows
of 191 000 cached and take 350 MiB more from the experts than three.

The 35B as in the second table, with `--cache`: main 197 s, 142 rows replayed, first token 20.9 s in the
median and 73 s at the longest; the branch 195 s, 14 rows, 21.1 and 88 s; the tier at the end 8.91 and
8.73 GiB.

### One long conversation, then other prompts (#483, scaled)

Qwen4-35B-A3B Q6_K on the RTX 4070 alone, `--ram 9G --parallel 1`, one server a column: a prompt of
103 423 tokens, one of 104 185 that shares its first half, and a cold one of 95 974 with
`cache_prompt: false`. The first column ran in a hold of the machine (load 7), the others beside
builds (load 9 to 19), so compare their counts and not their times.

| | Main, quiet | Branch | Main | Branch |
| --- | ---: | ---: | ---: | ---: |
| The long prompt, cold: first token | 61.6 s | 71.3 s | 57.3 s | 74.0 s |
| Resumed from half: first token | 64.8 s | 64.1 s | 96.0 s | 64.3 s |
| of 56 448 cached tokens replayed | 56 448 | 56 448 | 56 448 | 56 448 |
| Cold, `cache_prompt: false`: first token | 54.6 s | 52.9 s | 101.7 s | 51.3 s |
| Experts it read from the drive, of 30 892 picks | 18 997 | 19 178 | 18 581 | 19 089 |
| Conversations kept beside it, in RAM | 1, 1.0 GiB | 2, 1.5 GiB | 1, 1.0 GiB | 2, 1.5 GiB |

- **The resumed prompt** is as slow as a cold one because it replays all it found: the cache keeps no
  checkpoint in the middle of a prompt, on main or here, and a replayed row costs what a new one does.
  If the issue's prompt did the same, its 609 tokens a second over the 496 203 new ones are 1 284 over
  all 1 046 603.
- **The cold prompt** loses next to nothing to the kept conversation at this size, on main either
  (1 759 tokens a second beside it, 1 679 without). It is read in three steps of up to 32 768 rows, each
  reads what is not in RAM once, and with `--ram 9G` most experts come from the drive anyway. The branch
  keeps both conversations: 1.5 GiB times three steps is a few seconds against a minute for each. That
  is 1 to 3 % more experts read. So the weighing gave nothing up here, and the loss of the issue did not
  show on main: the case is too small on this machine.
- **At the size of the issue**, by its own numbers: a cold prompt of 1 046 603 tokens takes 32 such
  steps, the kept 3.83 GiB are 123 GiB more to read, and it took about 540 s longer. The conversation
  would have spared its next turn about 560 s, half as likely after another request: 280 s. So the rule
  gives it up there. The unit test
  `a_conversation_gives_way_to_a_long_prompt_that_reads_the_experts_from_the_drive` holds it to that; it
  was not run on a real model.

### Made-up histories

`ARES_TEST_AGENTS=0..400` (two to six agents beside a tier that wants all the RAM, each seed in both
ways of reading a prompt) on the testing executor. The prices are the test's: 1 ms a row, a byte from
the drive 180 times cheaper than a byte of K and V to compute. The counts do not depend on the load of
the machine, but for when a drive has written and read. No history failed on either build.

| | Rows replayed: main | branch | Rows computed: main | branch | Experts displaced, MiB x steps: main | branch | Seconds by the test's prices: main | branch |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No drive, wide steps | 392 156 | 172 419 (-56 %) | 3 430 527 | 1 863 091 (-46 %) | 54 762 | 104 264 (+90 %) | 3 985 | 2 235 (-44 %) |
| No drive, cut steps | 382 739 | 266 092 (-30 %) | 3 367 213 | 1 685 482 (-50 %) | 80 326 | 127 658 (+59 %) | 3 827 | 2 053 (-46 %) |
| With a drive, wide steps | 95 261 | 20 212 (-79 %) | 1 432 091 | 1 278 139 (-11 %) | 66 525 | 151 098 (+127 %) | 1 588 | 1 419 (-11 %) |
| With a drive, cut steps | 41 183 | 14 144 (-66 %) | 1 385 664 | 1 268 703 (-8 %) | 66 853 | 152 244 (+128 %) | 1 469 | 1 363 (-7 %) |

52 of the 800 plays cost over 5 % more than on main, one of them 41 %; 573 cost over 5 % less. Those
that lose are plays in which a conversation gave way that came back after all, or stayed and did not.
With a drive the branch read back 5 772 runs and checkpoints where main read 8 911.

The other made-up histories (`ARES_TEST_HISTORIES=0..600`, both ways, no agents, 4 KiB places), rows
replayed and computed:

| | Plays | Replayed: main | branch | Computed: main | branch |
| --- | ---: | ---: | ---: | ---: | ---: |
| No drive, the floor alone | 370 | 778 434 | 302 175 (-61 %) | 1 231 782 | 1 151 492 (-7 %) |
| No drive, more room | 360 | 479 258 | 306 505 (-36 %) | 1 213 200 | 1 136 587 (-6 %) |
| With a drive | 470 | 50 471 | 31 753 (-37 %) | 1 563 755 | 1 542 810 (-1 %) |

No kind of history reads more rows than on main, replayed and computed together. The larger floor does
most of this.

What was tried on the seeds 0 to 99 (sum of both ways, seconds, without a drive / with one; main 2324 /
678):

| | Without a drive | With one |
| --- | ---: | ---: |
| As built, but parallel + 2 places with a drive too | 1454 | 608 |
| Two places | 2125 | 625 |
| Three places | 1776 | 611 |
| Four places | 1542 | 609 |
| The turn certain, whatever has started since | 1426 | 610 |
| As likely as the share of requests that went on so far | 1458 | 610 |
| The turn away half as long, or twice as long, as it has been | 1454, 1454 | 607, 607 |

So without a drive the number of places decides, and three do with one. How likely the turn is and how
long it is away move the sum by 2 % at most in these histories; both matter where a conversation does
not come back, which #483 is.
