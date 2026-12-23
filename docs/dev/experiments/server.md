# Experiments: server

Dated measurement logs, moved here verbatim on 2026-11-24 from the architecture document (now [`../architecture/`](../architecture/overview.md)) and from the former `OPEN.md`. They are not kept current: each names its date, build and machine.

## Priorities of requests, measured (2026-11-22)

Measured 2026-11-22 on the test machine (RTX 4060 Ti 16 GB) with Qwen3.5-0.8B
Q4_K_M, through `/v1/completions` (greedy, `ignore_eos`), runs of priority 0
and of priority 5 alternated (0, 5 then 5, 0) four times each, machine load
4 to 14 from other agents' builds (`/var/tmp/ares-prio/bench_prio.py`):

| The engine is busy with | A new request of priority 0 | of priority 5 (the same as the others) |
| --- | --- | --- |
| both places (`--parallel 2`) taken by generations of 3000 tokens; a short prompt | first token 17 to 24 ms (median 21): one of them gives way | 373 to 9899 ms (median 382): it waits for a place |
| a generation and a prompt of 12 000 words (`--parallel 2`); a prompt of 16 000 words | 1102 to 1168 ms (median 1164) | 1983 to 11 124 ms (median 7340) |
| the same with `--parallel 4` (a place is free) | 1068 to 1233 ms (median 1105) | 3439 to 3806 ms (median 3543) |

Qwen3.8-Flash-Next IQ2_XS (`--parallel 2 --ram 24G`, two runs of each, load 4
to 6): next to two generations of 150 tokens a short request of priority 0 has
its first token after 479 and 966 ms, one of priority 5 after 4102 and 5149 ms;
next to a generation and a prompt of 500 words, a prompt of 700 words after
1467 and 3096 ms against 4146 and 6063 ms.

With four places nothing has to give way: the gain is the order of the prompts
in a piece (the longer prompt of priority 0 goes before the shorter one) and
the debt it does not wait for. What it costs the request of priority 5 that was
there first: its first token came 3372 ms after the new prompt arrived against
1435 ms when the new one had its priority. The long first tokens of priority 5
with two places are the time until one of the generations ends (one ran
3000 tokens in under a second where the greedy text loops and the n-gram
drafts take it).

## A prompt of a worse priority beside generation of a better one, measured (2026-12-07)

Branch `sched/priority-share-and-gap` (#31), on the local RTX 4070 alone (`--devices 0 --context 40960
--parallel 2`, Qwen3.8-27B UD-IQ2_XXS, the build with the one number of `Share::rounds_for` read from an
environment variable for the runs, `/var/tmp/ares-sched31/probe.py` and `measure.sh`), under the exclusive
quiet lock, machine load 3.5 to 15.6 at the start of each series (others' work that takes no lock; the
runs repeat to a tenth of a second where the table says so). Request A (priority -1, a prompt of 73 tokens,
`ignore_eos`, greedy, drafts on) generates; after it has run for 4 s request B (priority 0, a prompt of
8.8k tokens, `cache_prompt: false`, one token) comes. A's pace is its characters a second while B's
prompt is read over its characters a second before (the text is the same in every run); B's time is the
whole request. Two repetitions of each (A's stream of the first is 199 characters a second alone, of the
second 221).

| What owes the rounds, per millisecond of B's prompt | A's pace beside B | B's time |
| --- | --- | --- |
| both of priority 0, the floor of 20 tokens a second (before this change) | 0.40, 0.39 | 12.07, 12.06 s |
| A of priority -1, 0 (the floor alone) | 0.38, 0.37 | 12.06, 12.19 s |
| A of priority -1, 0.5 (below what the floor asks) | 0.38, 0.37 | 12.06, 12.19 s |
| A of priority -1, 1 (half of the time) | 0.50, 0.47 | 14.9, 15.0 s |
| A of priority -1, **2** (two thirds of the time) | 0.62, 0.65 | 22.1, 22.2 s |
| A of priority -1, 4 | 0.67, 0.72 (A ended its 1500 tokens inside B's time: lower bounds) | 33.4, 33.5 s |

The floor of 20 tokens a second keeps 0.38 of A's pace alone (so about 52 tokens a second), half of the
time is only a little more (0.48), and the rounds owed per millisecond must be near 2 before A keeps
about two thirds of its pace (0.63). Beyond 2 A's pace gains about 0.07 for half as much again of B's time
(22 to 33 s). `BEHIND_OWED` is 2: a better generation gives up a third of its pace to a worse prompt, and
that prompt is read in nearly twice the time it needs at the floor. The number is a fraction of time, not a
property of the machine; the pace A keeps is that fraction of what its rounds give.

The committed code (a release build of the merged branch, constant 2, no environment variable; RTX 4070 alone, the
same 27B, exclusive lock, load 8.8 at the start), two runs each: A at priority -1 and B at 0 kept 0.634 and 0.622 of
A's pace, B's 8.8k tokens took 22.0 and 22.1 s; both at 0 kept 0.395 and 0.389, B 12.05 and 12.06 s.

Decided against (the owner, 2026-12-06, #31): a floor that rises for a request near its end, whose tokens wanted
are known. Two agents' turns with a 5.8k tool result sent at once (main acb2587, two rounds, cold and warm) had the
second agent's first token 17.0 / 17.4 / 17.0 / 19.2 s before the share and 16.6 / 14.7 / 18.5 / 14.9 s with it,
while the first agent's turn ended 3 to 5 s later (its 200 tokens at the floor): the two turns' ends together were
even or worse, so for replies that short the old half was as good. The floor stays as it is.

## A running request that gives way to a better priority, measured (2026-12-07)

The same branch and machine (RTX 4070 alone, the 27B IQ2_XXS, `--parallel 1 --context 40960`, a build that took
the gap from a server option, since dropped; the gap 1 and 10, compared as "reached" (`>=`) at that time), under the exclusive quiet lock; machine load at the start 1.4 to 9.8, and 129 for the last series
(others' work that takes no lock; the device was exclusive). Request A (priority 5, `cache_prompt` on, 300 or
600 tokens, a prompt of 72, 4.4k or 13.2k tokens) holds the one place; request B (priority 0, a prompt of 70
tokens, 8 tokens out) comes while A generates (5 s after A's 20th chunk) or while A reads its prompt.

| What | gap 1 as measured (any: A gives way; today's gap 0) | gap 10 (B is 5 better: A stays) |
| --- | --- | --- |
| A generates: B's time | 0.30 to 0.34 s, six runs, whatever A's prompt | 7.0, 7.4 and 7.9 s: A's remaining tokens |
| A generates: A's longest silence | 0.31 to 0.35 s: B's own time | 0.02 s |
| A reads a 13.2k prompt, B at 6 s and at 11 s: A's first token | 12.27, 12.40, 12.41 s and 12.32, 12.33, 12.44 s, against 11.94, 12.12, 12.12 s without B | |
| the same: B's time | 0.25 to 0.78 s | 12.8 s: until A's 300 tokens end |
| the same: A's whole time | 18.78 to 18.97 s, against 18.44 to 18.63 s without B | 18.5 s |

A request that gave way lost the time of the one that took its place, 0.3 s here, and nothing of its own work: its
state went to the prompt cache at the spill and came back from there, in the middle of a prompt as well. So a
larger gap saves no work. It only keeps requests of close priorities from stopping each other, at the price of the
better one waiting for a place (7 to 13 s here for a difference of 5). That was the cost of the larger gap, which
the owner then chose as the default (2026-12-07, "as SGLang does"): 10, exceeded and not reached, as SGLang's
`priority_scheduling_preemption_threshold` (`schedule_policy.py`, `priority_diff > threshold`, commit 703e763d); a
request 5 better waits as in the right column above, one 10 better too, one 11 better takes the place. Before that
the default was 1 (any better request took the place). The measured "gap 1" of the left column is today's gap 0, because it was compared as reached; a gap of 1 now means more than 1 better. The right column (gap 10, a difference of 5) is the same under both comparisons. The threshold is no server option (the owner: an option
only if it is a real trade-off). It stays in `AdmissionConfig::priority_gap` and `RuntimeConfig::priority_gap`. Not measured: a prompt cache too small to keep the state of the one that gave way
(it would recompute from its last checkpoint, up to 8192 rows of prompt or 2048 of generation): owed; a cost
there is what would make the threshold an option.

## The restart in place, measured (2026-11-26 and 27)

On the local cards (RTX 4070 + RTX 3060), `fix/server-sweep` (debug builds of bc6f3eac and
653e45e1), a step held by `ARES_TEST_HOLD_STEPS_WHILE` after a first request was served
(`/var/tmp/ares-fixserver/repro/restart-gpu.sh` and `restart-gpu-fn.sh`). The free memory is what
the new image's load found; "right after the exec" is taken a moment after the line that says it
restarts (the old image's memory is going then).

| | the 0.8B, `--watchdog 5` (load 6 to 10) | Flash-Next IQ2_XS, `--ram 8G --watchdog 60` (load 40) |
| --- | --- | --- |
| VRAM of the process before | 2470 MiB (device 0) | 11 662 and 11 696 MiB |
| `VmRSS` and threads before | 1.16 GB, 26 | 9.65 GB (the tier of 8 GiB in page-locked RAM), 65 |
| right after the exec | no VRAM of the process, device 0 at 18 MiB; 181 MB, 21 threads | the new image starting: 20 kB, 1 thread, the VRAM still being given back |
| free when the new image loaded | 11.52 of 11.68 GiB (device 0), as at the first load | 11.52 and 11.57 GiB, as at the first load |
| the 503 of the held request | 7 s after it came | 60 s of the watchdog and its look |
| ERROR line to exec | 0.5 ms | 6 ms |
| exec to the new image's first line | | 1.5 s (the old image's memory torn down) |
| exec to listening again | 1.8 s | 70 s (the load, the tier filled without a profile) |
| afterwards | 200, same PID and port; at its stop 2.26 of 2.26 GiB released | 200, same PID and port; at its stop 11.25 of 11.25 GiB released |

`VmLck` and `VmPin` stay 0 throughout: the driver's page-locked memory does not show in them, so
`VmRSS` is the measure. On the host (`tests/binary.rs`, the `ares-host` model, `--watchdog 2`): the
stuck step was found 3 s after it was held, the exec came 40 ms after the ERROR line, and the new
image listened 140 ms later. The first Flash-Next run had `--watchdog 10`: Flash-Next's own first
step after the load, the step prices with experts from the drive, outlasted it, and the server
(still waiting for its one model) exited with 75, as it does since 39274398.

## Prompt progress and the log on the step's path (2026-11-27)

`feat/progress-logs` against main (8acd73a4, the same code as 83408e52), on the local cards
(RTX 4070 + RTX 3060): Qwen3.8-27B-UD-Q4_K_S with `--ram 6G --context 16384 --parallel 1`,
the binaries started in turn (A, B, A, B), each with a decode of 256 tokens without drafts
(`draft: false`, greedy, `ignore_eos`) twice and a prompt of 8497 tokens read cold (a new first
line each time, one token out) twice, through `/v1/chat/completions`; the load average 14 to 23
from other agents' builds (`/var/tmp/ares-progress/scripts/runab.sh`, `ab.py`):

| Side (load) | Decode, tokens/s | 8.5k prompt, s by the client |
| --- | --- | --- |
| A main (23) | 40.45, 40.40 | 7.085, 7.125 |
| B branch (14) | 40.23, 40.01 | 7.173, 7.157 |
| A main (15) | 40.06, 40.12 | 7.086, 7.093 |
| B branch (16) | 40.44, 40.30 | 7.078, 7.103 |

Decode 40.26 against 40.24 tokens/s, the prompt 7.10 against 7.13 s (B faster in the second
pair): nothing beyond the noise. What changed on the path: a step whose one part is a prompt is
waited for in slices of a second (the same spin, a park with a time limit), the step's events
carry one progress event per prompt, and a window counts its drafts for its request. A first
round at load 30 to 47 (decode with drafts, whose choice follows the measured prices) was too
noisy to read: prompt A 7.02, 7.09, 7.19, 7.16 s against B 7.47, 7.77, 7.13, 7.11 s. Two sides
of the second round were lost to the drive (the 27B's pages had left the page cache, and its
load read 47 MB/s beside other agents' runs) and are not in the table.

The progress through a pass, on the same cards (2026-11-26, Flash-Next IQ2_XS with `--ram 8G`
and its MTP block of q2, from a cold profile, load 3 to 8): a streamed chat of 8883 tokens read
as one pass got `processed` 0, 555, 1203, 2056, 2796, 3490, 4256, 5017, 5804, 6385, 7053, 7773,
8513, 8882 and 8883, one every 1.1 s, and its log the lines at 3.3, 6.6, 9.9 and 13.2 s (623 to
645 tokens per second); the prompt took 14.4 s. Before the fix of the first look (the pass's
first micro-batch waited for the drive for more than a second, and the conductor stopped
looking) the same request got only 0 and 8883, after 20.4 s.

The same A/B again with the branch at f5db7b9e (2026-11-27, besides the above the event of the
reply's tokens after every step, `Event::Generated`), on a quiet machine (load 1.9 to 2.6), three
pairs:

| Side | Decode, tokens/s | 8.5k prompt, s |
| --- | --- | --- |
| A main | 40.513, 40.470 · 40.412, 40.397 · 40.514, 40.500 | 7.062, 7.082 · 7.101, 7.119 · 7.098, 7.117 |
| B branch | 40.527, 40.515 · 40.474, 40.459 · 40.405, 40.390 | 7.102, 7.125 · 7.087, 7.110 · 7.096, 7.125 |

Decode 40.468 against 40.462 tokens/s (-0.015 %), the prompt 7.096 against 7.108 s (+0.17 %):
no difference.

## Four agents on the 27B: prompt steps by a price of their own (2026-12-23)

Qwen3.8-27B `UD-Q4_K_S` on the RTX 4070 and the RTX 3060 (tensor split 0.625 / 0.375, `--kv q5`,
`--parallel 4`, `--ram 12G`, the MTP block with the draft vocabulary), `tools/agent-load.py` with
four agents of ten turns (689,000 prompt tokens, 87 % from the cache, the longest 29,300). Main
`898620c3` against the branch `1945d091`: a price table of its own for prompt steps, a size given up
tried again, trees priced by the cells they read, a bound of 650 ms instead of 500. Exclusive on
the machine, main, branch, branch, main, load 2.4 to 3.7:

| | main | branch | branch | main |
| --- | --- | --- | --- | --- |
| turns a minute | 15.27 | 17.71 | 18.03 | 15.31 |
| tokens written a second, all agents | 32.6 | 37.8 | 38.5 | 32.7 |
| first token, median / worst | 6.60 / 18.0 s | 5.17 / 11.3 s | 5.04 / 10.9 s | 6.04 / 21.0 s |
| a reply while another prompt waits | 18.8 tok/s | 18.5 | 18.9 | 19.0 |
| longest gap in a stream | 0.50 s | 0.55 s | 0.56 s | 0.54 s |

17 % more turns a minute for a longest gap of 0.55 s. Beside builds (load 4 to 18) four runs of the
branch gave 17.1 to 18.3 turns a minute (17.6 on average) and two of main 15.5 and 15.7. The one
run of the branch at a bound of 500 ms gave 17.36, longest gap 0.51 s: with prompts of up to 29,000
cells a price that is right gives most of the gain, and the bound decides between about 20K and 50K
cells.

- With a line per step: the branch read every whole prompt step at 512 rows (1,110 to 1,117 rows a
  second, the longest beside a reply 578 ms); main read 101 and 142 of its 270 to 290 at 256 rows
  (790 to 797 rows a second).
- Trees: 398 and 422 of about 2,000 rounds on main, 1 or 2 on the branch. For one request at 32K cells a round
  with a tree took 57 to 60 ms and one with a chain 35 to 38. The branch's term reads 0.28 to 0.30 ms for 1,000
  cells where a regression over the rounds says 0.17 to 0.20: rounds of several sequences take a
  little more than at load for other reasons too. It errs towards chains.

One request at 32K cells, six tasks (two each of English, code and tool calls) of 384 tokens, tokens a
second over all: branch 82.3 and 81.3, main 76.5 (second run). At the start of a context (30 to
1,850 tokens): branch 110.4 and 105.8, main 110.0, which is the spread of one task.

**Open: a load whose drafts are poor.** Main's first server wrote the same tasks at 56.6 (32K) and
75.3 tokens a second (start), and one of the branch's shared runs did the same: every request took
fewer drafts a window for the same text (2.1 tokens against 4.9 to 5.7 for one task), from the
load to the end of the server. Two of thirteen loads, on both builds, one of them with nothing beside.
The kernels chosen, the VRAM taken and the chain's prices do not tell these loads from the others.

## Four agents with the prompt cache on a slow drive (GitHub issue #482, 2026-12-22)

`tools/agent-load.py` (four agents, ten turns each) on Qwen3.8-27B Q4_K_S, tensor split 0.625 /
0.375 over the RTX 4070 and the RTX 3060, `--parallel 4 --context 131072 --ram 12G --kv q5` with
the production draft vocabulary; the cache on a QLC NVMe drive (btrfs, 65 to 74 % full) that also
holds the model and the log.

**Where the step loop waited** (the code before, with a timer around each wait; load 13 at the
start, builds beside):

| Place | Waits | Time |
| --- | --- | --- |
| A checkpoint that RAM writes ahead finds every buffer with the writer | 182 | 42.6 s of 205 s |
| A checkpoint that must leave its place, a page without room, a prompt's look | 0 | 0 |
| The store's lock (the writer held it 20 ms or more twice, 88 ms at most) | | under 0.1 s |
| The file of the day's bytes | | 6 ms |
| Copies out of the places and the pool | 124 | 2.0 s |
| Page-locking new buffers | 52 | 0.33 s |

158 of the 182 waits ran out: the checkpoint counted as unwritten again, and the next step waited
250 ms for the same one. Up to seven were due in one step (1.75 s). They were the ends of earlier
turns' texts, which the same conversations had left behind.

**The pauses.** With those waits gone, the first run of the new code still had two pauses of 40 and
48 s with both cards idle, beside a build that filled the drive (I/O pressure 80 %), and 10.2 turns
a minute. The log shows them: the thread that ended a request stamped one line at 17:59:23.06 and
its next at 18:00:07.74. It sat in `write()` to the log file on the same drive and held the lock of
standard error, and the conductor waited for that lock with a line of its own. The run of the
issue with pauses of 41 and 24 s has gaps of the same shape. The log has a thread of its own since.

**On a slow drive.** The drive writes anything between 60 and 480 MB/s by its state, so the server's
own writes were held at 70 MB/s with a cgroup limit (`systemd-run --user --scope -p
IOWriteBandwidthMax=...`, measured with `dd`: 71.6 MB/s). A B A B on the quiet machine (exclusive
locks, load 2 to 4 at the start of each run), both with `--cache`, 2026-12-23, English, code and
tools. "Before" is the code the change was first written on: `main` of 2026-12-22 with a change to
the prompt cache that was not merged. The runs against `main` itself follow below.

| | turns a minute | tokens/s | first token, median (worst) | written while serving | waited | both cards idle | stop |
| --- | --- | --- | --- | --- | --- | --- | --- |
| New, 1 | 15.44 | 32.9 | 5.9 s (25.1 s) | 4.69 GB | 0 | 3 of 151 s | 59 s |
| Before, 1 | 9.54 | 20.4 | 7.5 s (44.2 s) | 10.62 GB | 356 waits ran out | 57 of 241 s | 74 s |
| New, 2 | 15.61 | 33.3 | 5.4 s (17.5 s) | 2.92 GB | 0.5 s | 3 of 143 s | not measured |
| Before, 2 | 8.70 | 18.6 | 9.0 s (42.8 s) | 10.97 GB | 444 waits ran out | 68 of 263 s | not measured |

The share of the prompt from the cache was 87.2 % in all four. The second new run dropped five
checkpoints for the drive, the first none. An earlier state of the change kept the places of
checkpoints that waited for the drive: a running conversation's new one was not taken, and its next
turn replayed 7562 rows, 62 s to its first token.

**Against `main` as it is merged** (0a586516 with #499's prices for prompt steps, 2026-12-23, the same
limit of 70 MB/s, one run each, builds allowed beside, load 8 and 4 at the start):

| | turns a minute | tokens/s | first token, median (worst) | written while serving | waits that ran out | both cards idle | stop |
| --- | --- | --- | --- | --- | --- | --- | --- |
| New | 17.90 | 38.2 | 5.0 s (12.0 s) | 3.71 GB | 0 | 2 of 130 s | 64 s |
| `main` | 10.41 | 22.2 | 7.0 s (30.6 s) | 9.80 GB | 368 | 58 of 223 s | 80 s |

**On a drive that keeps up.** The new code on the same machine right after, without the limit (the
writer took 267 MB/s): 15.24 turns a minute, 32.5 tokens/s, 10.31 GB with 62 checkpoints written
while serving, nothing waited and nothing dropped, and the drive never counted as behind. The day
before, on the drive at 236 to 480 MB/s: 16.57 and 16.46 turns a minute with `--cache`, 15.92 and
16.58 without, 15.88 with the code before (22 waits ran out, 10.95 GB). In the first of those the
drive counted as behind though it kept up: when RAM fills, all it holds alone is due at once, and
two seconds of lacking buffers were taken for a slow drive. It counts as behind now only when as
much waits after half a minute as before.

**A second start.** Four conversations of nine turns (14.9K to 15.2K tokens) held at once with the
writes at 70 MB/s; the drive fell behind once. The server stopped (78 s, 25 checkpoints and 532
pages on the drive) and started again. Each conversation's next turn took its history from the drive
and was answered in 1.9 to 2.1 s: all but 23 tokens where the turn kept the last reply (15170 of
15193, 15145 of 15168), and all but 35 where the client had left that reply out (14876 of 14911,
15192 of 15227), which resumes from the anchor of the last turn and not from its end.

**A second start that found nothing.** The same after the change came onto `main`, twice
(2026-12-23, load 12 and 44 at the start): the drive never counted as behind, the first start wrote
9 and 7 checkpoints while serving, and the stop had about 50 to write. It wrote them before the
first page and gave up on pages after 120 s, but its checkpoints had no limit: after 150 s it was
still at them, and the script of the run killed it. The store held 55 and 59 pages of more than 500,
and all four next turns were computed anew (0 of 14.8K to 15.5K tokens from the cache, 13.3 to
14.1 s each). `main` without the change found everything in the same run (15188 of 15211, 14848 of
14876, 15483 of 15506, 14749 of 14784): its steps had waited for the drive, so that 50 checkpoints
were written before the stop, which took 65 s. In the run before this one the stop had left the
replaced checkpoints out, because the drive was called behind while serving; whether a restart
found anything hung on that.

**A second start with the new order of the stop** (conversations whole, the newest first, replaced
checkpoints last; 2026-12-23, the same four conversations and limit, builds allowed beside):

| | load | written while serving | stop | on the drive after it | found by the next turns |
| --- | --- | --- | --- | --- | --- |
| New, 1 | 18 | 9 checkpoints | 124 s | 529 pages, 27 checkpoints | 15186 of 15209, 14720 of 14752, 15257 of 15280, 14575 of 14610 |
| `main`, 1 | 39 | 54 checkpoints | 91 s | 529 pages, 67 checkpoints | 15156 of 15179, 14722 of 14757, 15288 of 15311, 14578 of 14613 |
| `main`, 2 | 8 | 37 checkpoints | 138 s | 59 pages, 66 checkpoints | nothing in all four |
| New, 2 | 15 | 10 checkpoints | 171 s | 527 pages, 46 checkpoints | 15186 of 15209, 14720 of 14755, 15263 of 15286, 14577 of 14612 |
| `main`, 3 | 11 | 46 checkpoints | 79 s | 529 pages, 58 checkpoints | 11631 of 15138, 14710 of 14745, 15263 of 15286, 13069 of 14613 |

The new stop used up its two minutes both times: all 14 and all 9 checkpoints that a conversation
goes on from were there with their pages, and only replaced ones were missing. It takes longer than
`main`'s mostly does, because `main` writes more while it serves and the new code writes the
replaced checkpoints too as long as there is time. In the second run the writer needed another 51 s
after the two minutes for the record it was at and the last sync. `main`'s second stop shows that
its order loses everything as well once about thirty checkpoints or more are left. A first version of the order
had 2 of 13 after two minutes: each page of the devices that needed a buffer of RAM took it from a
page the drive had, and the checkpoint on that page, 157 MB, went to the drive before its turn.
