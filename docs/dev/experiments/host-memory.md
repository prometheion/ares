# Experiments: host memory

Dated measurement logs, moved here verbatim on 2026-11-24 from the architecture document (now [`../architecture/`](../architecture/overview.md)) and from the former `OPEN.md`. They are not kept current: each names its date, build and machine.

## Host memory, measured (2026-11-15)

**Measured** (2026-11-15; RTX 4070 and RTX 3060, 31.2 GiB of RAM, a machine
that other work shared: its available memory moved by several GiB between
runs and the load average was between 4 and 56, which is next to every
number).

*What the tier is worth* (Flash-Next, three texts of German, English and
code, 96 tokens each, each asked twice; tokens per second of generation and
experts read from the file per step, first ask / second ask). The server
before this change with its default, half of what was available, against the
server after it with `--ram` set to what was available less 6.5 GiB (the
measurements had to leave the machine 3 GiB; without a limit the tier takes
what is available less the headroom, about 6 GiB more than here):

| Both cards | Tier | Experts with a slot | German | English | Code | Reads per step |
| --- | --- | --- | --- | --- | --- | --- |
| before, 13.8 GiB available | 6.8 GiB, 4 704 slots | 73.4 % | 14.8 / 26.5 | 11.6 / 9.7 | 5.9 / 19.3 | 17.0 / 6.1, 8.2 / 7.7, 19.9 / 7.2 |
| after, `--ram 12.26G` | 12.2 GiB, 8 832 slots | 90.2 % | 20.6 / 31.0 | 27.8 / 32.1 | 18.5 / 32.3 | 9.8 / 1.9, 3.3 / 2.1, 7.6 / 1.3 |
| before, 20.0 GiB available | 9.9 GiB, 7 104 slots | 83.2 % | 19.2 / 33.4 | 35.9 / 35.8 | 22.6 / 27.0 | 10.8 / 3.7, 4.0 / 3.1, 9.7 / 1.2 |
| after, `--ram 14.80G` | 14.7 GiB, 10 752 slots | 98.1 % | 33.4 / 39.0 | 36.2 / 49.3 | 29.1 / 47.5 | 9.3 / 2.7, 4.4 / 0.7, 6.9 / 0.3 |

On one card the two servers were only measured with tiers of nearly the same
size (9.1 against 9.6 GiB on the RTX 4070, 25 to 27 % of the experts in RAM
next to 20.5 % in VRAM): 1.4 to 9.1 tokens per second and 39 to 93 reads per
step in both, at a load average of 22 to 28, with no difference that the
spread of the runs would show.

*Giving back and taking again* (`crates/server/tests/real_elastic.rs`: the
engine in the test's process follows this machine's memory less 4.5 GiB that
the test hides, so that it gives memory back while the machine itself keeps
its safe margin; no `--ram`; a helper takes 4 GiB in steps of 64 MiB every 50
ms, writing 2.2 to 2.5 GiB per second, holds them 20 s and frees them; a
generation of 1500 tokens runs meanwhile):

| | Both cards | RTX 4070 alone |
| --- | --- | --- |
| Available before the load; the tier after it | 21.1 GiB; 13.9 GiB | 20.3 GiB; 12.7 GiB |
| Headroom after the load | 1 995 MiB, its most: the load's long steps made a release take 24.5 s | 1 995 MiB (17.5 s) |
| Overall tokens per second, German / English / code, first and second ask | 23.1 and 46.2 / 33.5 and 48.3 / 24.3 and 40.8 | 3.0 and 11.2 / 5.3 and 7.8 / 2.2 and 3.7, while the tier gave 4 GiB to other work on the machine (load average 36 to 47) |
| Reads from the file per step | 10.4 and 0.10 / 4.1 and 0.18 / 8.3 and 1.07 | 45 and 25 / 29 and 18 / 76 and 52 |
| The tier while the helper grew | 13.8 to 10.0 GiB; the first piece gone 11 ms after the helper started, whole GiB after 1.3, 2.5 and 3.8 s | 9.0 to 6.3 GiB; first piece after 3.1 s (a step on one card took seconds under that load), whole GiB after 5.8 and 8.3 s |
| Least memory available to the engine's eyes (headroom 1 995 MiB) | 1.88 GiB | 1.60 GiB |
| Resident memory of the process | 15.4 to 11.1 GiB | 9.2 to 6.4 GiB |
| Generation, pieces per second before / while the helper ran | 42.3 / 43.8 | 4.0 / 2.1 |
| The tier back within 256 MiB after the helper freed its memory | 7.2 s (the wait was 6 s); generation 15 pieces per second meanwhile, a piece is locked at every step's end | 18.2 s (wait 12 s) |

*The dense 27B* on both cards, the server before and after with their
defaults (a limit of 9.7 GiB before, of all the machine has after, 31.2 GiB,
of which the checkpoints lock what they use), the three texts with 160
tokens each, two rounds each: 57 to 59 tokens per second of generation for
the first German ask in all four runs, 66 to 80 for the English one, 95 to
132 for code, and 203 to 257 when a text is asked again, with no difference
between the two servers that the rounds would show. Both took a checkpoint
for every new text and held 150 and then 299 MiB of locked memory for them.

The same two tests on small models check what the kernel counts
(`qwen4exp_runtime`: a made-up model's tier from 14.2 to 1.0 MiB and back,
the process's resident memory 13.0 MiB less; `qwen35_prefix`: the 0.8B's
checkpoints from 303 MiB to none while the engine is idle, resident memory
301 MiB less, the next answers equal to those without a cache, none taken
while memory is short, kept again afterwards).

## Page-locked memory between steps, measured (2026-11-24)

The rule that page-locked memory changes only while no device runs a job
(`fix/far-free`; "When page-locked memory changes" in
[`../architecture/host-memory.md`](../architecture/host-memory.md)), against main
be0023db on the RTX 4070 and RTX 3060, alternating main, the branch, main, the
branch; the load average was 4 to 18 from other work on the machine.

*The deadlock gone.* The requests of `real_cache`'s Flash-Next resume test alone
(IQ2_XS, `--ram 8G --context 20480 --parallel 2 --cache`, K and V of the first
18 432 tokens in VRAM and the rest in RAM; a first and a second turn of about
9.8k tokens, two other conversations, the second turn again), which stalled in
two of three runs before: 10 of 10 runs answered all five, the same answers
each time, and every server stopped on SIGTERM in under a second. The test
binary `real_cache` 5 of 5 (4 of 4 tests each, 256 to 292 s). The bench flow of
the K/V merge check (the model's own context, `--ram 8G`, a short request, a
prompt of about 80k tokens beyond VRAM, then an unrelated short request): no
hang in 5 runs of main and 5 of the branch; the long prompt's first token
after 112.8 to 157.0 s on main (median 125.6) and 115.1 to 128.0 s on the
branch (median 124.6), the short request's after 1.5 to 2.4 s and 1.5 to 3.7 s.

*Giving memory back under the rule* (`real_elastic` with a helper that
takes 4 GiB in steps of 64 MiB, the engine on both cards following this
machine less 4.5 GiB, load average 3 to 7): the tier fell from 17.31 to
16.63 GiB, its first piece gone 4.0 s after the helper started (when what the
engine sees fell under its headroom of 437 MiB), the machine's available
memory never under 5.52 GiB, a release seen to take 100 ms; generation ran at
45.7 pieces per second while the helper held its memory (39.7 before), and the
tier was back within 256 MiB 6.0 s after the helper freed it.

*What the frees between steps cost.* Nothing that the runs show:

| Build | Flash-Next decode, tokens/s (German, English, code; first ask and second) | 8k prompt | 27B decode at the owner's settings | 27B 8k |
| --- | --- | --- | --- | --- |
| main | 18.1 72.9 · 32.9 48.6 · 30.8 52.9 | 12.53 s | 62.4 252.4 · 77.8 247.5 · 107.2 247.3 | 6.99 s |
| branch | 22.1 47.1 · 36.5 51.8 · 29.2 66.6 | 12.38 s | 73.8 251.8 · 79.6 252.2 · 108.0 252.1 | 7.04 s |
| main | 22.3 59.5 · 35.2 53.9 · 31.3 71.6 | 12.47 s | 74.9 249.7 · 77.8 250.1 · 103.0 250.0 | 7.07 s |
| branch | 23.1 52.7 · 36.8 58.9 · 31.2 73.2 | 12.47 s | 73.9 250.3 · 78.6 250.6 · 107.8 250.4 | 7.07 s |

Flash-Next (IQ2_XS, both cards, `--ram 8G`, `--cache`, its MTP block): the
second asks swing with the drafts accepted, in both builds; VRAM 11 701 and
11 661 MiB in all four runs, ready in 38.5 to 41.1 s. The 27B (`--split tensor
--shares 0.625,0.375 --context 262144 --parallel 2 --kv q5 --drafters mtp
--draft-vocab`, `--ram 16G`, `--cache`): VRAM 11 457 and 10 095 MiB in all four.
A free that the rule moves to the end of a step costs that step what it cost
the thread that did it before (the end of a step unlocked the tier's pieces on a
device thread, the conductor does it now as it collects the step; the RAM
thread's frees of checkpoint chunks, which ran beside the steps, wait for the
end of the step they meet).

## Long prompts together and again beyond VRAM, measured (2026-11-25)

The defects a user of Flash-Next reported (one RTX 4080, `--ram 40G` and `52G`, coding-agent
requests of 40k to 50k tokens, often two at once), reproduced on the RTX 4070 and RTX 3060
(IQ2_XS with its MTP block, `--ram 8G --context 262144 --parallel 4`: K and V of the first
18 048 tokens in VRAM, the rest in RAM; `fix/flash-crashes`, the script
`/var/tmp/ares-crashfix/repro.py`), main 1a28fb5c against the branch; load average 18 to 33
from other agents' builds.

| | main | branch |
| --- | --- | --- |
| Two chat requests 8 ms apart (one of 17.6k tokens with 13 tools, one of 3.4k without; also 56k and 6k) | the engine failed at once ("a step of 6112 rows in 2 segments"), the model went down | both answer |
| A prompt of 32 034 tokens, then the same again | the second: 17 920 tokens from the cache, all of them replayed, first token after 107 s | 32 033 from the cache, 33 rows replayed, first token after 6.5 s |
| A prompt of 93 425 tokens, then the same again | the second was read again; its tier's growth before a step was refused by the books ("no room for 62.8 MiB more of the tier of experts") and the engine failed | (2026-11-27, a text of 89 814 tokens) 89 813 from the cache, first token after 16.7 s |

The repro on the branch (b251c819), five runs of both cases with new texts each (two
servers of two runs and one of one): 5 of 5 answered; the short request of the pair had its
first token after 14 to 37 s, the long one after 45 to 92 s; the repeat came from the cache
with all but one token every time (32 021 to 32 035), its first token after 1.4 to 5.0 s.
Main failed the pair again in the same run (05:16, "a step of 17586 rows in 2 segments").
Before the place of a checkpoint was kept free of the far pages (an intermediate build), the
repeat of a second text came from the cache all the same but replayed every row (110 s): the
one place held the first text's anchor and the second found no room for its own.

No loss beside it (the same, alternating main, branch, main, branch, each server from a copy
of the same usage profile of the experts; a prompt of 8266 tokens, one of 8271 with 640 from
the cache, a reply of 256 tokens after each; load average 2.5 to 10):

| Run | Prompt 1 | Prompt 2 | Decode 1 | Decode 2 |
| --- | --- | --- | --- | --- |
| main | 14.93 s | 46.44 s | 6.6 tok/s | 6.9 tok/s |
| branch | 14.34 s | 15.89 s | 11.3 tok/s | 14.1 tok/s |
| main | 13.96 s | 15.69 s | 10.7 tok/s | 14.0 tok/s |
| branch | 14.48 s | 16.51 s | 11.1 tok/s | 9.9 tok/s |

The first run of main was disturbed (all four numbers far from the other three runs); the
other three agree within the spread of one build's own runs.

After the place of the step's checkpoints kept its room (2026-11-26, e2fa3e70, rebased on main
0c4fbb60): the branch's own server test had failed twice on b251c819 ("the checkpoint places of
the step: the RAM limit of 8.00 GiB has no room for 112.6 MiB more of checkpoints", at warm-up
and on a request); it passes now from a cold start with the warm-up and from the profile (its
repeat 38 458 of 38 459 tokens from the cache, 58 rows replayed). The repro again, five
servers of one run each with new texts (load 6 to 30 from other agents' builds): 5 of 5; the
pair's long request had its first token after 40 to 48 s and the short one after 12 to 14 s;
the repeat came from the cache with all but one token (32 021 to 32 057), first token after
1.3 to 7.8 s. Main 0c4fbb60 failed the pair at once ("a step of 17586 rows in 2 segments") and
the model went down. A/B as above, main 0c4fbb60 against the branch:

| Run | Load | Prompt 1 | Prompt 2 | Decode 1 | Decode 2 |
| --- | --- | --- | --- | --- | --- |
| main | 6.7 | 14.07 s | 15.75 s | 11.6 tok/s | 13.9 tok/s |
| branch | 4.4 | 14.73 s | 16.55 s | 9.9 tok/s | 13.9 tok/s |
| main | 3.7 | 14.73 s | 16.88 s | 9.5 tok/s | 13.5 tok/s |
| branch | 6.2 | 14.85 s | 16.73 s | 10.8 tok/s | 13.8 tok/s |

Within main's own spread (14.07 to 14.73 s for the first prompt); with the first A/B, main's
first prompt took 13.96 to 14.93 s and the branch's 14.34 to 14.85 s. Load: weights in 9.1 to
9.6 s and ready after 30.1 to 34.3 s in both builds; the plans of VRAM the same (room for
expert slots 6.59 GiB on device 0, 11.22 GiB on device 1). The 8k prompts stay within the
pages in VRAM, so the far K/V's rules are not met there. A short request (55 tokens, 54 from
the cache) after the repeat of 89 814 tokens took 44 s: the experts it missed came from the
drive at a median of 259 ms a read (47 ms an hour before, load 28 from other builds); after the
repeats of 32k it took 2 to 8 s, as on main.

## Resident memory past `--ram`: the n-gram table's read buffers (2026-12-15, #343)

The 35B (UD-Q4_K_XL) on the RTX 4070 alone, `--devices 0 --context 131072 --ram 10G`, under
`quiet.sh shared` with other lanes' builds beside it (load 17 to 60; the machine's swap took what
the process did not touch). Two rounds of prompts of about 4K, 16K, 32K, 64K and 124K tokens of
repository text, each followed by a follow-up turn, 48 tokens written. `/proc/<pid>/status`
and `smaps_rollup` every second (`/var/tmp/ares-regress/tools/sample.py`), `smaps` at the end.
`--ram 16G` as the brief named it left the machine below 3 GiB available at load beside the other
lanes, so 10G.

| Build | Peak anonymous + swap | Peak file pages | Shared | Locked (`VmLck`) | Anonymous outside the tier's mappings at the end (resident + swap) |
| --- | --- | --- | --- | --- | --- |
| c8eaf754 | 12.1 GiB | 0.77 GiB (at load) | 0.24 GiB | 0 | 2.1 GiB |
| main fc3b54d5 | 13.9 GiB | 0.72 GiB (at load) | 0.31 GiB | 0 | 3.8 GiB |
| branch 1e4349ec | 10.4 GiB | 0.53 GiB (at load) | 0.24 GiB | 0 | (the model was down at the end) |

- **What grew.** The page-locked memory the books count lies in a few mappings of a GiB and
  more (9.8 to 9.9 GiB resident; the driver's `cuMemHostRegister` does not show in `VmLck`).
  Beside them, mappings of up to 64 MiB and a few of a few hundred MiB: the allocator's.
  At the end of the runs they held 2.1 GiB on c8eaf754 and 3.8 GiB on main, mostly in swap.
- **Whose.** A gather of the n-gram table's rows submitted every read at once, each with a
  buffer of 4 KiB (a row of 136 bytes, read directly), and the reader's pool kept every buffer it
  had made. A pass of 32 768 tokens asks for 524 288 rows: 2 GiB. c8eaf754 had one such gather a
  pass; main reads the next pass's rows while a pass computes (#335), with up to two reads ahead
  and those given up still coming back, so up to three or more at once. The anonymous memory rose
  by 2 GiB at the start of the 64K prompt on main at `--ram 10G` (the first pass of 32 768 rows).
- **The fix** (`RowReader`, `READ_WINDOW`): the reads at the reader hold at most 16 MiB of
  buffers over all gathers, a given-up gather submits nothing more, and the engine's required
  memory counts the cache, the window and the rows of the widest step's gathers, its own and
  two read ahead (about 330 MiB for a pass of 32 768 rows; the run above counted four, 0.43
  GiB).
- File-backed pages stayed below 0.8 GiB here (this machine has 20 to 25 GiB available beside
  other work); on a machine with RAM to spare the kernel can keep more of the model's mapped file
  pages, which `/metrics` now splits out (`ares_process_resident_bytes{kind="file"}`).
- c8eaf754 failed four requests of its second round with 507 (K and V beyond VRAM found no room
  with the tier as small as it went), which later commits fixed; its numbers cover fewer prompts.

- **Rates, both rounds** (prompt tokens a second / generation tokens a second; one run each,
  under shared load: 28 at c8eaf754's start, 33 at main's, 17 at the branch's, with swap in use
  on c8eaf754 and main). Round 2's prompts are new texts, so they read from the start too; a
  follow-up turn reads the prompt again with the conversation cached (124K's found a third of it).

  | Request | c8eaf754 | main fc3b54d5 | branch 1e4349ec |
  | --- | --- | --- | --- |
  | 1: 4K / 16K / 32K / 64K / 124K | 469 / 1228 / 1418 / 1152 / 947 | 369 / 903 / 1274 / 1316 / 1299 | 482 / 1228 / 1457 / 1344 / 1902 |
  | 1: generation | 8.9 / 8.6 / 6.1 / 11.0 / 10.6 | 6.4 / 6.8 / 6.0 / 6.3 / 10.9 | 8.0 / 8.6 / 6.8 / 10.7 / 21.9 |
  | 1: follow-ups | 1 (21 tokens) / 206 (3593) / 1869 / 1923 / 1495 | 577 / 1237 / 1639 / 1693 / 570 | 646 / 1648 / 2039 / 1557 / 331 |
  | 1: follow-ups' generation | 19.5 / 21.9 / 24.3 / 16.1 / 11.8 | 11.2 / 12.0 / 14.6 / 14.9 / 17.0 | 19.3 / 22.5 / 24.8 / 4.9 / 22.3 |
  | 2: 4K / 16K / 32K / 64K / 124K | 287 / then 507 for all four | 563 / 1599 / 1939 / 2045 / 1619 | 605 / 1733 / 2095 / 2131 / 2047 |
  | 2: generation | 20.8 / - / - / - / - | 21.4 / 21.6 / 20.9 / 22.3 / 8.9 | 20.8 / 23.8 / 24.4 / 25.4 / 23.2 |
  | 2: follow-ups | 696 / - / - / - / - | 458 / 1304 / 1536 / 1821 / 1931 | 636 / 1723 / 2141 / 500 / 503 (failed, below) |
  | 2: follow-ups' generation | 20.9 / - / - / - / - | 10.6 / 10.1 / 10.2 / 22.2 / 25.1 | 24.1 / 24.8 / 23.3 / - / - |

  c8eaf754's 507s are the old K/V failure above; the branch's 500 and 503 are the failure
  below. The branch was faster in most cells and slower in two: round 1's 124K follow-up (146.6 s
  against 85.7 s, the same 47 685 prompt tokens) and its 64K follow-up's generation (4.9 against
  14.9 tokens a second). The loads and the swap differ, so this measures no speed either way. **The
  speed effect of the read window is unmeasured:** it changes how the n-gram rows reach the drive
  on every step of the 35B (at most 16 MiB of reads at the reader, more submitted as the store's
  pump or the step's wait polls the feed), and no A/B of a pass-heavy prompt was run.
- **On the branch** the anonymous memory and what was in swap stayed within 0.4 GiB of the
  limit throughout (the driver's and the server's own allocations beside the books). Its second
  round's 64K follow-up ended with `500 internal engine error: device 0: the checkpoint places
  of the step: the RAM limit of 10.00 GiB has no room for 63.1 MiB more of checkpoints` (tier
  8.21 GiB, K/V beyond VRAM 1.29 GiB, of which the prompt cache's 951 MiB), and the engine failed:
  `Cache::fit_saves` can stop short (it never drops a save whose place a restore of the same
  step uses, and stops when no other is left), and `hold_places` then fails the engine where a
  request should end. That path is older than the branch; the 0.43 GiB the books now count for the
  n-gram feed left the tier that much smaller. Main's run had no such failure (all 20
  requests answered). Fixed afterwards in the conductor (`make_places_room`): the tier gives past
  its allowance what the places lack, else the request that restores ends with 507 and the model
  serves on. Not rerun on the GPU.

## The replay that stuck on the tier's weighing, 2026-12-16 (#361, #374)

The 35B (UD-Q4_K_XL), `tools/agent-replay.py` with 50 turns. The before logs are from earlier main
builds, not from 31ab5843: two cards tensor at `--ram 12G --context 131072 --parallel 1` on
fc3b54d5 (`/var/tmp/ares-nsplit/runs/main-tensor-2.log`) stuck in request 6, the watchdog ended it
after 90 s in one step and the request ended with 503; one card with DFlash2 at `--ram 8G
--context 98304 --parallel 1` on 798a51ae (`/var/tmp/ares-drafter/ab/results/r35-A-1`, and r35-B-1
with `--draft-device 1`) stuck in one step for 600 s and ended with 503. On the branch 17140cc7
the root cause was a re-entry of the feed lock on the device thread in the tier's weighing
(`Flow::finish` called `PinnedRam::set_experts_worth` under the lock, whose hook took the lock
again). The same replay passes, all 50 turns, exit 0:

| Run | Settings | Ready | Turns wall | Prompt | Cached tokens | Last prompt | Load start / end |
| --- | --- | --- | --- | --- | --- | --- | --- |
| fix-r2 | 2 cards tensor, `--ram 12G --context 131072 --parallel 1`, GDB=1 | 44.1 s | 251.97 s | 202.2 s | 1,796,732 | 75,976 | 12.42 / 15.64 |
| fix-r2p4 | 2 cards tensor, same, `--parallel 4` | 52.9 s | 199.15 s | 150.3 s | 1,796,021 | 76,101 | 5.19 / 5.06 |
| fix-r1b | 1 card, DFlash2, `--ram 8G --context 98304 --parallel 1 --draft-device head` | 49.3 s | 1189.2 s | 959.3 s | 1,791,756 | 75,838 | 13.85 / 7.57 |

`GDB=1` in `fix-r2` marks the server run under `gdb`; when the replay stood still its harness
interrupted the server and gdb printed every thread's stack. The other two runs ran the server
directly (`GDB=0`). `fix-r1b` ran beside the lane's host checks in its first half (load up to 16)
and read 154 MB of prompt-cache pages back from the SSD; the two-card runs read none.
`--draft-device head` is where
the first load's own measurement leaves the drafter on this setup and skips its 409 s trial. The
new GPU test `qwen4exp_runtime::the_device_thread_does_not_deadlock_when_the_tier_weighs_its_ram`
hangs on main after the weighing line and passed in 1.14 s on the branch; the existing RAM-tier
test passed in 0.67 s and `ares-runtime --test gpu` passed all 13 tests in 14.5 s. The host tests
for #357 and #260 fail before their fixes: the paused probe test reports the overrun notes, and
without `adopt` the page depth is 1 instead of 3 and the checkpoint saves 0 rows instead of 4.

## Which checkpoints the prompt cache keeps: made-up histories, 2026-12-23 (#491)

`crates/runtime/tests/cache/histories.rs` on the testing executor (no GPU; pages of 16 cells, a
checkpoint every 128, contexts of 4096), seeds 0 to 11 999, each played on both ways of reading a
prompt: main at 8135fbd9 against the branch of #491. Rows replayed, over the plays both builds ended;
the counts do not depend on the load of the machine, but for when a drive has written and read.

| Kind of history | No drive, floor of two places: main | branch | No drive, more room: main | branch | With a drive: main | branch |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| One conversation, replies sent back whole | 91 201 | 51 369 (-44 %) | 102 917 | 93 326 (-9 %) | 44 984 | 0 (-100 %) |
| One conversation, replies trimmed or changed | 1 135 507 | 555 226 (-51 %) | 625 803 | 406 930 (-35 %) | 78 343 | 59 655 (-24 %) |
| Another last message | 726 621 | 402 251 (-45 %) | 417 863 | 302 929 (-28 %) | 83 722 | 83 760 (+0 %) |
| Conversations that take turns | 2 450 883 | 2 020 094 (-18 %) | 1 270 006 | 950 591 (-25 %) | 85 653 | 74 065 (-14 %) |
| Conversations side by side | 11 524 569 | 8 058 586 (-30 %) | 5 935 463 | 4 445 521 (-25 %) | 268 642 | 232 153 (-14 %) |
| One system prompt | 2 738 917 | 2 786 261 (+2 %) | 1 673 962 | 1 473 704 (-12 %) | 119 774 | 131 763 (+10 %) |
| Cancelled requests | 1 779 552 | 1 563 849 (-12 %) | 1 145 635 | 977 127 (-15 %) | 118 142 | 121 332 (+3 %) |
| All of it | 3 213 983 | 2 458 120 (-24 %) | 1 664 659 | 1 343 340 (-19 %) | 138 698 | 144 324 (+4 %) |
| Sum | 23 661 233 | 17 895 756 (-24 %) | 12 836 308 | 9 993 468 (-22 %) | 937 958 | 844 112 (-10 %) |

- With a drive the branch read 43 867 runs and checkpoints back where main read 83 076 (-47 %), and
  wrote 345 673 checkpoints where main wrote 373 765 (-8 %). These sums move by a few percent from
  build to build, as the drive's time does not stand still.
- 340 of main's 24 000 plays did not end within 6 s or ended a reply too soon, all with a drive; none
  of the branch's.
- The weights were chosen on seeds 0 to 3999. On 4000 to 11 999 alone the sums are -24 %, -22 % and
  -11 %.

What a checkpoint is worth was tried in other ways on seeds 0 to 1999 (rows replayed against main: no
drive at the floor / no drive with more room / with a drive):

| | |
| --- | ---: |
| the first version: rows and shares only, the anchors of running requests last of all | -18 / -16 / +8 % |
| the same without the rank of running requests | -19 / -18 / +2 % |
| times the length of the text | -21 / -19 / +1 % |
| all remembered conversations alike, divided by (1 + n)², an anchor that has gone hands its part on, the anchor of an agent's turn gives way to its end | -21 / -21 / +1 % |
| the same, and a waiting request asks the drive eight times in all instead of three times after each start or end of another | -21 / -21 / -13 % |
| the same, and with nothing else left the last checkpoint of a reply stands for the anchor | -23 / -22 / -13 % |

**An agent's turns** (the same executor and floor, no drive; a system prompt of 300 tokens, up to 12
turns, 12 seeds a line, a temporary test). Rows replayed a turn, in wide steps that save inside their
rows / in steps cut at the checkpoints:

| Replies come back | New messages | Replies | main | branch |
| --- | --- | --- | ---: | ---: |
| whole | 40 to 200 | 6 to 25 | 16.8 / 10.9 | 13.4 / 11.5 |
| whole | 4 to 40 | 6 to 60 | 14.9 / 12.9 | 0.0 / 0.1 |
| whole | 20 to 100 | 30 to 120 | 14.5 / 14.5 | 0.0 / 0.0 |
| whole | 200 to 800 | 20 to 80 | 12.5 / 12.2 | 33.0 / 31.4 |
| one in five changed | 40 to 200 | 6 to 25 | 19.6 / 13.0 | 15.4 / 9.5 |
| one in five changed | 4 to 40 | 6 to 60 | 18.0 / 16.3 | 8.5 / 8.6 |
| one in five changed | 20 to 100 | 30 to 120 | 28.1 / 28.2 | 21.6 / 23.4 |
| one in five changed | 200 to 800 | 20 to 80 | 70.3 / 70.4 | 33.4 / 29.3 |

A reply that is sent back whole after a much longer message is replayed (the fourth line), as the
anchor then spares more than four times as many rows as the state at the end. A share of 2 in place of
4 for the anchor there replays less after whole replies and more after changed ones.

**Side requests** (the same executor; a conversation of 2000 tokens with replies of 20, and one to three
requests of 40 to 400 tokens at once between its turns, 1 to 4 slots, room for two to four checkpoints).
Rows replayed over the five turns after the first: main at most 1007, the first version of #491 10 895
(the whole text at every turn), now at most 262. Three requests of 400 tokens at once, a fifth of the
conversation each, still cost it one whole replay (2054 rows). A conversation of 300 to 700 tokens with
side requests, after one of 3000 that never comes back: main replays all of it at every turn, the branch
at the first two or three.

**Flash-Next** (IQ2_XS, RTX 4070 and RTX 3060, builds of other branches beside the runs, one run a column,
the left one before the last two faults below were fixed; seconds to the first token):

| | 20K tokens, `--ram 12G`, no `--cache`, load 33 | 96K tokens and 44K beside it, `--ram 8G`, `--cache`, load 24 | the same, load 18 |
| --- | ---: | ---: | ---: |
| cold | 26.7 | 131.9 (the other one 67.8) | 129.4 (64.1) |
| next turn | 2.4 | 8.6 (19.4) | 7.3 (7.9) |
| next turn after a title and a summary at once | 0.8 | 7.0 | 9.1 |
| the same again | 1.1 | 4.2 | 8.9 |
| the last message changed | 1.2 | 3.5 | 2.8 |
| the reply sent back in other words | 1.1 | 2.1 | 3.2 |
| the other conversation again, after all of that | | 75.2: its K and V had gone | 8.7 |
| the first prompt again | 25.5: replayed, two places | 6.5 | 4.1 |

On the way to these numbers the runs found three faults that the testing executor had not shown. With
`--ram 8G` and `--cache` they made the second to fourth line 91 to 143 s each:

- the trim kept the partly used page of a conversation's last turn only, and the checkpoint before it
  went with its page (27 s for the last message changed at 20K, without `--cache`);
- two checkpoints whose pages waited for the drive held both places;
- the tier of experts held the room of both places.

Main's cache at #512 did not answer the second turn of the 96K conversation within 548 s in the same
order of requests (`--ram 12G`, one run, load 13).
