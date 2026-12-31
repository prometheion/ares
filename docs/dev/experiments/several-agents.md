# Experiments: several agents on one mixture

Dated measurement logs. They are not kept current: each names its date, build and machine.

## Idle conversations in VRAM, 2026-12-25 (#245)

The K and V of the pool's first pages lie in VRAM (the near pages), and a conversation that only the
prompt cache holds kept them. What that costs the requests after it, and what it gives when idle pages
and those of a sequence that decodes change places (`conductor/near.rs`). Qwen4-35B-A3B IQ3_XXS on
the RTX 4070 alone, `--ram 11G --parallel 4`, so that VRAM and RAM hold every expert; K and V in q8, no
drafter, no `--cache`. The machine also ran other lanes' builds and tests (load as given).

### What main loses

- **Vulkan** (no copies of far blocks). Main at 14fbb643: conversations of 17 000 to 25 000 tokens that
  take turns, beside an idle one of 245 000 tokens that holds every near page, decode at 19.8 ms a token
  in the median of their later replies. Where the same prompt left nothing in the cache they take
  16.7 ms (load 8 to 19). The price the load measures says 2.3 ms a row.
- **CUDA** (4 096 copies of far blocks a layer, #318): nothing that can be told from noise. 97 % of the
  far blocks come from the copies.
- **Experts partly on the drive**: such a load keeps few near pages, so idle conversations cannot hold
  much: 1 to 119, half of them 35 or fewer, in 87 loads of the 35B and Flash-Next on CUDA without copies
  that other measurements of these days logged. By the prices of those loads a conversation of 20 000
  tokens loses at most 0.53 ms of the 19 to 105 ms that a token takes there, but for two loads (0.9 and
  1.9 ms).
- When the idle ones fill the near pages depends on the load's plan: 811 to 2 000 near pages on
  Vulkan here (100 000 to 250 000 tokens), more once the usage profile has learned which experts are hot.

### With the change of places

One server and one binary with a switch for the test, so that both sides have the same plan, tiers and
machine: rounds without, with, with, without, and so on. Each round is a new conversation (a prompt
of 16 000 tokens and two turns more, 200 tokens each) beside idle ones that hold every near page. Then
four agents (`tools/agent-load.py --agents 4 --turns 4 --reply-tokens 200 --tool-chars 8000
--tool-seconds 3 --stagger 3`), again without, with, with, without.

| | Vulkan, without | with | | CUDA, without | with | |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Load of the machine | 2.7 to 5.0 | | | 2.6 to 6.4 | | |
| Near pages | 1 006 | | | 403 | | |
| Rounds | 6 | 6 | | 6 | 6 | |
| Later replies, ms a token, mean | 19.42 | 17.85 | -8.1 % | 9.56 | 9.51 | -0.5 % |
| Later replies, ms a token, median | 19.10 | 17.54 | -8.1 % | 9.28 | 9.26 | -0.2 % |
| The six pairs | | | -11.7 to -6.5 % | | | -6.0 to +1.6 % |
| Pages that came into VRAM in a round | | 134 to 155 | | | 133 to 155 | |
| The copies of a round | | 23 to 25 ms | | | 35 to 40 ms | |
| Four agents, the whole run | 66.9, 64.5 s | 62.2, 62.9 s | | 46.5, 45.2 s | 47.8, 62.4 s | |
| Four agents, median time between two parts | 27.4, 26.7 ms | 23.6, 23.9 ms | | 14.4, 12.9 ms | 13.5, 15.3 ms | |
| One reply while no prompt waits, tokens/s | 32.7, 33.7 | 39.5, 36.8 | | 69.7, 72.5 | 73.2, 58.2 | |

- **On Vulkan** every pair of rounds is faster with it.
- **On CUDA** it gives nothing where copies of far blocks serve the reads. So the load gives no price
  there and no page moves; the columns are why.
- An earlier Vulkan run of the same comparison at load 14 to 18 says nothing about the rounds: one round
  with the change took 25 to 51 ms a token, and the pairs lie between -14.5 and +56 %. Its agents: 85.3 and
  74.0 s without, 69.7 and 74.7 s with. A run before that ended after eight rounds (below); its later
  replies took 19.2 to 20.9 ms without and 17.4 to 18.2 ms with.
- Four agents on servers of their own, main against the branch, at a load that rose from 5 to 12, also say
  nothing: main 61 and 86 s, the branch 91 and 99 s, with three to five times the waits for experts
  computed on the CPU.
- Main, branch, branch, main on servers of their own (the finished branch against bb8cb149, a load that rose
  from 2 to 13), two rounds each beside idle conversations that hold every near page. The median time a
  token of the four later replies of each: main 19.3, 18.9, 18.5, 18.6; branch 18.5, 23.5, 16.5, 16.4;
  branch 19.6, 20.5, 18.8, 18.0; main 19.3, 19.0, 22.7, 22.1 ms. The load moved them more than the change:
  no proof either way. An earlier try was cut short: another program took the machine's RAM.
- The same with four agents whose pages all fit VRAM, so that none moves (load 3 to 7): main 80.1 and
  78.6 s, the branch 75.0 and 76.8 s, as many tokens from the cache. It costs nothing there.

**A page pool without a free page** (Vulkan, `--context 262144`: 1 288 near pages of 2 052, all in use;
load 2.9 to 8.7). A server gets there once its conversations have used every page. A change of places then
takes the page that the next growth would take. Before that was built, nothing moved there. The same
rounds and agents:

- Later replies 18.79 ms a token without and 17.86 with (-4.9 %), the six pairs between -10.7 and +3.1 %.
  With it every round lies between 17.4 and 18.2 ms. Without it two rounds of six do too, those in which
  the growth itself gave up near pages (the oldest conversation's); the other four take 18.9 to 20.4 ms.
- 1 to 144 pages came into VRAM in a round.
- Four agents: 68.2 and 62.9 s without, 63.1 and 62.7 s with; the median time between two parts 27.0 and
  23.6 ms against 23.0 and 23.2. As many tokens from the cache in all four (135 334 of 178 421).

**Experts partly on the drive** (Q6_K, CUDA, `--ram 12G`, 26 and 30 near pages, no copies; load 5 to 13).
25 to 30 pages changed places in a round of 35 s, in 6 to 14 ms. More than noise does not show:

- Later replies 22.5 ms a token without and 21.3 with, the six pairs between -17 and +12 %.
- Four agents: 178 s without, then 234 s with; in the other order 176 and 172 s with, 198 and 191 s
  without. The median time between two parts was about 1 ms longer with it in all three pairs (33.4
  against 32.5 ms, 28.6 and 27.7 against 27.5 and 27.0), at a higher load of the machine each time; what of it is
  the load was not settled.
- The agents found as many tokens in the cache (132 900 to 134 500 of 178 400 with, 133 900 to 134 700
  without), so none lost its conversation for having left VRAM.

- Three more legs of the agents after the rule had been corrected, at a load of about 25 that made everything
  three times slower: 304 s with, then 244 and 272 s without; 97 ms against 76 and 70 between two parts;
  127 400 tokens from the cache against 133 800 and 132 800.

So no run shows a gain there, and the median time between two parts was longer with it each time. **The load
gives no price where the tier of experts holds only a part of what it wants**, and no page moves.

**A gap in the far pool.** The first of these runs took the engine down: "6684672 bytes at 0x0 are not
inside one live buffer". A prompt step on lent VRAM copied every far slot below the highest one it
read, also those of pieces that were given back because no page in use lay in them. Main does it too,
when a long request beside a conversation has ended (`a_turn_behind_a_gap_in_the_far_pool...`). Such a
step now copies the slots its own sequences name.

Not measured: AMD and Intel cards (NVIDIA's driver keeps host memory in the L2 cache, so a far read may
cost more there), Flash-Next, two cards, an MTP drafter beside it, main against the branch in a quiet
hold of the machine.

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
| Rows replayed | 52 051 | 85, 196 |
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
| Rows replayed | 31 989 | 14 |
| First token, median | 29.3 s | 21.6 s |
| First token, the longest | 122.0 s | 84.8 s |
| Decode, median over the replies | 105 ms a token | 79 ms |
| Experts read from the drive | 103 321 | 74 816 |
| The tier in RAM at the end | 9.08 GiB | 8.72 GiB |

Decode is measured between prompts that are read, so fewer replays make it look faster; it is not a
claim about a step.

Main's turns that read all of their text did so for want of a checkpoint place. Two agents with longer
tool runs show the other loss: `--agents 2 --turns 4 --reply-tokens 120 --tool-chars 16000 --tool-seconds 15 --stagger
20`, `--parallel 2`, other lanes' builds on the machine (load 9 to 13, main first).

| Flash-Next, two agents | Main | Branch |
| --- | ---: | ---: |
| The whole run | 171 s | 121 s |
| Prompt tokens of later turns found in the cache | 55 % | 72 % |
| Turns that found only the first 6 900 tokens of a text of 9 400 to 17 000, the K and V beyond gone | 3 of 6 | none |
| Rows replayed | 16 138 | 1 |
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

These times hold no comparison: the drive and the cores were shared, and the run with six places was the
fastest. Six places spare 128 replayed rows of 191 000 cached and take 350 MiB more from the experts than
three. So three rest on the count of replayed rows here and on the made-up histories below, whose
places cost next to nothing; a quiet A B A B of three against six places was not run.

The 35B as in the second table, with `--cache`: main 197 s, 142 rows replayed, first token 20.9 s in the
median and 73 s at the longest; the branch 195 s, 14 rows, 21.1 and 88 s; the tier at the end 8.91 and
8.73 GiB.

### One agent

The other side: one agent alone on the same server, `--parallel 4` as by default, so six places are kept
where main keeps two. Flash-Next IQ2_XS, both cards, `--ram 12G`, no `--cache`, `--agents 1 --turns 6
--reply-tokens 160 --tool-chars 8000 --tool-seconds 1`, prompts of 7 300 to 19 800 tokens. One hold of the
machine (load 0 to 5), in this order:

| | Main | Branch | Branch | Main |
| --- | ---: | ---: | ---: | ---: |
| The whole run | 77 s | 69 s | 68 s | 69 s |
| First token of later turns, median, longest | 7.8, 8.6 s | 6.4, 7.8 s | 6.3, 7.7 s | 6.9, 7.9 s |
| Rows replayed | 958 | 1 | 1 | 958 |
| Decode, median over the replies | 20 ms a token | 23 ms | 21 ms | 19 ms |
| Experts read from the drive | 25 339 | 21 446 | 20 934 | 19 622 |
| The tier in RAM, at the start and the end | 12.27, 12.20 GB | 11.79, 11.52 GB | 11.79, 11.52 GB | 12.27, 12.07 GB |

- A turn is as fast as on main: its first token comes about 0.5 s sooner, since main replays some 190 rows
  a turn.
- Decode is slower by about 2 ms a token, a tenth. Of the 0.55 to 0.68 GB that the tier lacks at
  the end, 0.48 GB are the four more places, which one agent has no use for. `--parallel 1` gives most of
  it back.

With `--cache` (three places against two; the same runs in the same order, beside other lanes' builds, load
4 to 12) the two are alike: 96, 93 s on main and 100, 96 s on the branch, first token 9.8, 9.8 s against 9.9,
9.4 s, decode 31, 26 ms against 32, 30 ms, one row replayed in each, the tier 0.13 GB smaller.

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
  (1 759 tokens a second beside it, 1 679 without). It is read in three steps of up to 32 768 rows, and
  with `--ram 9G` most experts come from the drive anyway. The branch keeps both conversations, which is
  1 to 3 % more experts read.

**A pool that fills.** In the issue the context is as long as the prompt, so the pool of pages has no
room for the kept conversation beside it: the cache gives it up from its end as the prompt comes.
IQ3_XXS on the RTX 4070 alone, `--ram 6.6G --parallel 1 --context 262144`, where VRAM and RAM hold all
experts between prompts; beside other lanes' builds, load 9 falling to 3, main alone:

| In this order, one server | Tokens | From the cache, all replayed | First token | Experts from the drive |
| --- | ---: | ---: | ---: | ---: |
| Cold, `cache_prompt: false` | 234 423 | 0 | 117.9 s | 15 991 |
| The long prompt, cold | 242 495 | 0 | 127.4 s | 15 685 |
| Shares its first half | 245 080 | 124 800 | 158.4 s | 17 919 |
| The first again, beside 1.54 GiB of kept K and V | 234 423 | 0 | 129.1 s | 16 054 |

- **The resumed prompt slower than a cold one** shows on main: 158 s against 127 s. It replays all that
  it found. This branch does not change that.
- **The halved cold prompt** does not show. The last run is 9 % behind the first, in one run each beside
  other work, and reads as many experts from the drive.
- **On the branch** (load 19 falling to 2, the first two prompts beside another build): 153.0, 139.2, 156.6
  and 150.4 s, 124 800 rows replayed again, and 14 472 and 15 411 experts from the drive in the two cold
  runs. The conversation stays, and the running prompt takes its pages as it needs them.

**What a displaced byte costs a prompt read in wide steps.** The same cold prompt of 119 272 tokens
(four steps) with Q6_K on the RTX 4070 alone, a fresh server each, beside other lanes' builds (load 2 to
11), so the bytes are sound and the times are not:

| `--ram` | Read from the drive during the prompt | Waited for experts | First token |
| --- | ---: | ---: | ---: |
| 6G | 63.3, 60.7 GB | 25.6, 23.4 s | 64.7, 66.2 s |
| 9G | 47.0 GB | 34.3 s | 75.5 s |
| 12G | 33.4, 33.3 GB | 39.7, 15.7 s | 108.6, 56.9 s |

- 6 GiB less for the tier are 28 to 30 GB more to read in four steps: 1.1 to 1.2 reads for each displaced
  byte and step. The rule counts one.
- What that costs in time these runs do not settle: the quietest pair is 9 s apart, a third of what the
  drive needs for the bytes (about 1 GB/s here), since it reads beside the compute; the first run at 12G
  shared the drive and was the slowest of all.

**At the size of the issue** the rule therefore keeps the conversation on most drives. A cold prompt of
1 046 603 tokens takes 32 such steps, so 3.83 GiB are 132 GB to read: 44 s at 3 GB/s, against 243 s that
the next turn would be spared at even odds. It gives way on a drive below about 0.54 GB/s (the unit test
`the_conversation_of_483_gives_way_to_a_cold_prompt_on_a_slow_drive_alone`). The issue saw 540 s lost,
which this account does not explain unless its drive gave 0.24 GB/s or less. The counters
`ares_expert_read_bytes_total` and `ares_expert_wait_microseconds_total` of such a run would tell.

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

So without a drive the number of places decides; with one the third is what counts (places cost next to
nothing here). How likely the turn is and how long it is away move the sum by 2 % at most in these
histories; both matter where a conversation does not come back.

### Checkpoints inside a long prompt, 2026-12-30 (#483)

Qwen4-35B-A3B UD-Q6_K_XL on an RTX 4080 (16 GB), i5-13500, 62 GB RAM, `--parallel 1 --kv q8 --drafters
none`, no `--cache`; dev/0.2 at a7442fa2 against the branch. One server a run, three prompts in this order: a
cold one, one that shares the first half of its characters, an unrelated cold one with `cache_prompt: false`.
English documents and Rust code. Builds in turn, nothing else running, load 2 to 5. Time to the first token:

| Prompt | dev/0.2 | Branch | Rows replayed: dev/0.2 | Branch |
| --- | ---: | ---: | ---: | ---: |
| **`--ram 12G --context 131072`** (B A B A) | | | | |
| 100 708 tokens, cold | 24.1, 24.1 s | 24.2, 25.6 s | 0 | 0 |
| 98 886, 50 048 of them cached | 25.6, 25.7 s | 18.7, 18.8 s | 50 048 | 17 280 |
| 100 288, unrelated | 26.3, 26.3 s | 26.0, 27.1 s | 0 | 0 |
| **`--ram 12G --context 400000`** (B A B) | | | | |
| 283 878 tokens, cold | 75.4 s | 76.2, 75.8 s | 0 | 0 |
| 278 499, 141 568 cached | 86.2 s | 54.6, 53.0 s | 141 568 | 10 496 |
| 281 426, unrelated | 97.1 s | 93.9, 93.4 s | 0 | 0 |
| **`--ram 19G --context 1048576`** (B A) | | | | |
| 283 878 tokens, cold | 67.5 s | 67.5 s | 0 | 0 |
| 278 499, 141 568 cached | 67.8 s | 41.1 s | 141 568 | 15 360 |
| 281 426, unrelated | 75.7 s | 76.9 s | 0 | 0 |

- **Why the resumed prompt was slower than a cold one,** not only as slow: it replays all it found, beside
  the kept conversation, which leaves the experts less RAM. At `--ram 12G` it read 94.5 GB of experts from
  the drive where the cold one read 68.6 GB, and waited 34.5 s for experts and not 25.3 s.
- **With RAM to spare it never showed:** at `--ram 19G` a prompt of 100 000 tokens kept 14 checkpoints on
  dev/0.2 and the next one replayed 896 rows. The K and V of a longer prompt take that room.
- **What the places cost:** about three of 63 MiB. The cold prompts are within the spread of the runs, on
  average 1 to 3 % behind at 100 000 tokens.
- **What a conversation that stays costs the next prompt.** The table is of the first version of the
  branch. After the fixes of its review, `--ram 12G --context 131072`, load 2 to 3, A B A B on two sets of
  texts, dev/0.2 against the branch. The unrelated prompt is 9 % slower on the second set on average, 11 % at worst. In two more pairs
  on the second set, on the last code of the branch, it took 31.5 and 31.7 s against 30.1 and 30.3 s, 5 % longer
  (cold 30.9, 30.4 against 30.6, 30.1 s; half of it cached 18.3, 18.4 against 33.0, 33.1 s):

  | Prompt | First set | | Second set | |
  | --- | ---: | ---: | ---: | ---: |
  | cold, 116 780 and 130 087 tokens | 27.9, 29.0 s | 28.2, 29.3 s | 29.8, 30.0 s | 30.1, 31.7 s |
  | half of it cached, 115 724 and 127 426 | 29.7, 29.6 s | 22.5, 22.2 s | 33.5, 32.9 s | 18.2, 19.1 s |
  | unrelated, 116 093 and 115 836 | 32.1, 30.9 s | 31.5, 32.5 s | 30.2, 30.2 s | 32.1, 33.6 s |

  At 280 000 tokens (`--context 400000`, one run each) the three took 79.5, 88.2 and 98.7 s on dev/0.2 and
  82.1, 56.4 and 99.1 s on the branch.

  In a trace of the second set, the prompt takes the last pages of the text before it from a pool of
  131 072 cells, and with them the one checkpoint dev/0.2 had: nothing is left to resume, and all goes to
  the experts. On the branch checkpoints inside the two earlier texts are left, and with them 0.93 GiB
  of K and V, which the weighing of 2026-12-24 keeps. Without the
  places beyond three in those texts the prompt took as long (32.6 s against 32.7 s).
- **What was tried.** Weighed only for the steps a prompt still takes, 26 places (1.7 GB) stayed and the
  unrelated prompt took 80.8 s against 75.6 s. At odds of 1/16 for a turn that parts inside a prompt one or
  two places stayed by the drive's last reads; one lies near the middle, and a prompt that shares
  exactly half may just miss it.

Made-up histories by the test's prices, dev/0.2 against the branch. Agents of seeds 0..2000, seconds without a
drive by their slots, with four checkpoint places to a chunk of locked memory:

| | dev/0.2 | Branch | |
| --- | ---: | ---: | ---: |
| 1 slot | 2 847 | 1 842 | -35 % |
| 2 slots | 3 254 | 2 298 | -29 % |
| 3 slots | 5 354 | 3 730 | -30 % |
| 4 slots | 11 308 | 7 724 | -32 % |
| all | 22 762 | 15 593 | -31 % |

- **The first version of the branch** was 8 % slower in 4 slots and gained nothing over all. The weighing counted the
  checkpoints of kept conversations as if they lay side by side; they lay in more chunks of locked memory,
  and the trim, which gives chunks up whole, took the ends of some. A sum over slots of 60 seeds had hidden it.
- With places in chunks of their own, as on the 35B on one card, the branch takes 21 to 22 % less (seeds
  600..1000 and 5000..5800). With the old count it is not slower in 4 slots there either.
- Other histories without a drive, seeds 3000..3400: 404 270 rows replayed on dev/0.2, 293 343 on the branch,
  with four places to a chunk; with one, 2 % fewer (seeds 5000..7000).
