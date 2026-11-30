# Experiments: Flash-Next against Strata

Dated measurement logs, moved here verbatim on 2026-11-24 from the architecture document (now [`../architecture/`](../architecture/overview.md)) and from [`OPEN.md`](../../OPEN.md). They are not kept current: each names its date, build and machine.

## UD-Q4_K_XL from the SSD on one 16 GB card (2026-11-22)

**UD-Q4_K_XL from the SSD on one 16 GB card** (2026-11-22, branch `flash/ssd-stream`; the test
machine: RTX 4060 Ti 16 GB on PCIe 4.0 x4, 62 GiB RAM, Samsung 990 1 TB under btrfs; the 104 GiB
file with `--ram 40G` and Strata 0.2.15 (engine 0.1.60) with `--resident-budget-gib 40`, both with
the MTP block of q2; Ares `--context 40960`, started from the profile its warm-up wrote; the bench
of the Strata comparison; every session with the model's pages dropped from the page cache first;
load average 4 to 11 from other agents' work). Tokens per second by the client:

| | Strata 0.1.60 | Ares (verify/stack) |
| --- | --- | --- |
| Decode German 1st / 2nd ask | 9.0 / 10.9 | 12.9 / 21.9 |
| Decode English | 9.7 / 13.0 | 16.5 / 26.8 |
| Decode code | 11.6 / 18.7 | 11.1 / 17.5 |
| First token, 1st / 2nd ask (prompts of 51-69 tokens) | 4.2-7.4 / 0.5-0.8 s | 3.2-4.0 / 3.2-3.3 s |
| Prompt 2k / 8k / 32k | 80 / 305 / 588 | 113-122 / 263-269 / 332-337 |
| Agent turns 1-3, first round (first token) | 24.1 / 23.1 / 5.8 s | 20.2 / 35.7 / 11.4 s |
| Agent turns, second round | 1.5 / 0.4 / 3.1 s | 18.6 / 29.8 / 9.0 s |
| Ready after | 84 s | 35 s |
| MemAvailable while loaded | 12.5 GiB (12.2 GiB of the model's pages cached) | 20.2 GiB |

- *Decode* waits for the misses: 2 to 7 % of the picks come from the file (17 to 25 reads a token
  at 3.3 to 4.6 ms, 27 to 90 MB a token; an expert alone takes 1.5 ms on this drive), 45 % from
  RAM (the CPU and the link), and the layers waited 64 of the 77 ms of a token on German prose.
- *Prompts are bound by the link.* Each wide step uploads every expert it picks that VRAM does
  not hold (the loan leaves 20 to 40 a layer), from RAM or staging: the 32k prompt uploaded 428
  GB in 96 s (4.46 GB/s; the link gives 6.4 for such copies, `upload_bench`) and read 170 GB
  from the drive beside it. Steps of 4096 rows make 8 passes; Strata reads it in 2 chunks.
  The guesses of a lone prompt's next layer as demand reads, their odds, and a loan that leaves a
  layer only a row's picks changed nothing here (13fab11: 95.3 s against 96.4 and 96.7): with the
  MTP block's resident experts the card lends 4096 rows either way, and the drive was not the
  bound. Uploading the guesses RAM holds into free transit slots (4dd63a2) aims at the link's
  idle third; not measured on this machine yet.
- *The second ask* replays the prompt: checkpoints stand on page boundaries (128 cells) and on
  message boundaries 1024 cells apart, and every replayed slice is a wide step that touches most
  experts (a 69-token prompt 3.2 s, 111 rows of an agent turn 18 s). Strata resumes from its
  newest path. See OPEN.md, "Experts from the SSD".
- Strata 0.2.19 (engine 0.1.65; its notes: decode +47 to 59 %, prefill +42 % on this quant on
  RTX 40) is owed a measurement.

## Strata's versions on the test machine (2026-11-22 and 2026-11-23)

Strata moves fast (0.2.19 / engine 0.1.65 on 2026-11-22, 0.2.20 / 0.1.66 on 2026-11-23): 0.1.66
names fused expert kernels for all 13 Unsloth type pairs (MoE decode 1.04 to 1.67 times), INT8
tensor-core dense formats (DFlash2 verify and chunked prefill 1.8 to 3.3 times), faster AVX2 CPU
kernels for cold experts (Q8_0 +55 %, IQ4_XS +33 %, Q4_K +27 %), host K/V offload from 32k on
mid-size cards, a GPU+SSD-only mode, and a fix for NaN outputs on prompts of 24k to 45k. The test
machine's Strata is updated to the newest engine before every comparison; numbers against older
engines below are history.
On 2026-11-23 engine 0.1.66 failed Strata's own test start on the test machine ("verify: layer 0
never rang (operation not supported on global/shared address space)", its CUDA graph capture);
Strata kept 0.1.65, which the comparisons use until a newer engine starts there.

## UD-Q4_K_XL from the SSD against Strata (2026-11-22)

**UD-Q4_K_XL from the SSD against Strata** (2026-11-22, branch `flash/ssd-stream`; the test
machine, 104 GiB file, `--ram 40G` against `--resident-budget-gib 40`; notes
`/var/tmp/ares-flash-ssd/notes.md`). Against Strata 0.2.15 (engine 0.1.60) with drafts: decode
ahead (de 12.9/21.9, en 16.5/26.8, code 11.1/17.5 tokens/s first/second ask against 9.0/10.9,
9.7/13.0, 11.6/18.7), a 2k prompt ahead (17.3 s against 25.4), 8k 12 % behind, 32k 43 %
behind (334 against 588 tokens/s), the second ask of a short prompt 3.2 s against 0.5-0.8.
Strata 0.2.19 (engine 0.1.65, decode +47-59 %, prefill +42 % on this quant by its notes) is
owed a measurement. Found:

## UD-Q4_K_XL and UD-Q5_K_XL against Strata 0.2.22 (2026-11-27)

**Setup.** The test machine (see [`ssd-decode-profile.md`](ssd-decode-profile.md)), nothing else
running on it. Ares: `main` at 83408e52 with the wait counters of `measure/ssd-moe` (fc9e2a26,
otherwise the same code; they cost nothing, see the profile), `--ram 40G`, a fresh `--cache`
directory and no usage profile (the warm-up fills the tiers), its defaults otherwise (the model's
own context of 262 144 cells, K and V beyond VRAM in RAM), the MTP block of q2
(`--drafters mtp-q2_0.gguf`) or `--drafters none`. Strata 0.2.22 (engine and control 0.1.69,
updated with its own updater the same morning) from a copy of the owner's run config with the
pack, the file and `--resident-budget-gib 40`, no picture reader, its MTP drafts (`--spec 4`) or
`"drafting": "off"`, its shipped expert profile and the owner's switches (`STRATA_HC_Q8_TC=0`,
`STRATA_HC_Q8_BF16TC=0`, `STRATA_NV_CHUNK=1`). Strata's packs: UD-Q4_K_XL's of 2026-11-22,
UD-Q5_K_XL's made the same way (`tools/iq_pack.py --compat-bf16`). UD-Q5_K_XL (147.4 GiB)
was downloaded from `unsloth/Qwen3.8-Flash-Next-GGUF` at f5d175de, every part's sha256 checked.
Every session starts with the model's pages dropped from the page cache. The bench of the
earlier comparisons: German, English and code questions of 54 to 72 tokens, 300 tokens greedy,
each asked twice; fresh prompts of about 2k, 8k and 32k tokens, 8 tokens out; a conversation of
three turns with four tools, then the same conversation again. The sessions alternate (Ares,
Strata, Ares, Strata with drafts, then one each without); load average 6.5 to 13 at their starts,
from the engines' own CPU workers.

Tokens per second by the client; prompts in prompt tokens over the time to the first token;
agent turns as the time to the first token:

| UD-Q4_K_XL, 40 GiB | Ares, MTP (2 sessions) | Strata, MTP (2) | Ares, no drafts | Strata, no drafts |
| --- | --- | --- | --- | --- |
| Decode German, 1st / 2nd ask | 13.0-13.3 / 19.4-25.3 | 4.6-5.1 / 7.5-9.7 | 12.1 / 17.1 | 4.9 / 7.1 |
| Decode English | 14.7-17.3 / 23.0-23.3 | 6.6-7.4 / 10.5-11.9 | 15.4 / 19.2 | 5.4 / 6.7 |
| Decode code | 13.0-14.2 / 21.1-29.7 | 6.8-8.5 / 10.9-13.3 | 11.7 / 17.1 | 6.2 / 6.3 |
| Drafts accepted | 1620 of 2290 | 1888 of 3291 | | |
| First token of a question, 1st / 2nd ask | 1.7-3.5 / 1.4-1.9 s | 6.4-8.6 / 0.8-1.4 s | 1.5-3.7 / 1.1-1.6 s | 6.7-8.4 / 0.5-1.3 s |
| Prompt 2k / 8k / 32k (tokens/s) | 175-182 / 486-490 / 836-837 | 86-87 / 255-265 / 516-527 | | |
| Agent turns 1-3, first round | 12.1 / 15.8 / 4.0 s (a session of its own) | 21.4-21.5 / 29.1-31.7 / 5.2-9.8 s; 26.8 / 33.8 / 5.6 s alone | | |
| Agent turns 1-3, second round (cached) | 16.7 / 30.9 / 7.8 s | 3.5-5.0 / 1.1-1.6 / 1.3-2.3 s; 1.5 / 0.35 / 1.7 s alone | | |
| Ready after | 51-53 s | 102-107 s | 48 s | 107 s |
| MemAvailable while loaded | 20.1 GiB | 12.0-12.4 GiB | 20.1 GiB | 12.0 GiB |
| The model's pages cached at the end | 5.7 GiB | 10.8-11.9 GiB | 5.4 GiB | 13.1 GiB |

| UD-Q5_K_XL, 40 GiB | Ares, MTP (2 sessions) | Strata, MTP (2) | Ares, no drafts | Strata, no drafts |
| --- | --- | --- | --- | --- |
| Decode German, 1st / 2nd ask | 9.7-9.8 / 14.4-14.8 | 1.9 / 2.2 | 8.5 / 12.3 | 2.0 / 2.2 |
| Decode English | 11.8-12.1 / 15.0-15.2 | 2.6 / 2.7 | 10.9 / 13.8 | 2.4 / 2.5 |
| Decode code | 7.9-8.5 / 13.5-14.8 | 2.3-2.4 / 2.4-2.6 | 7.8 / 12.1 | 2.1 / 2.1 |
| Drafts accepted | 1491 of 2340 | 1865 of 3230 | | |
| First token of a question, 1st / 2nd ask | 3.8-5.4 / 3.6-4.1 s | 12.0-33.9 / 4.4-7.5 s | 4.0-5.4 / 3.7-3.8 s | 13.4-31.5 / 4.4-6.5 s |
| Prompt 2k / 8k / 32k (tokens/s) | 121 / 355-359 / 763-766 | 53-55 / 157-161 / 341-349 | | |
| Agent turns 1-3, first round | 17.3 / 21.6 / 6.0 s (a session of its own) | 40.1-42.5 / 47.6-48.4 / 33.2-34.2 s | | |
| Agent turns 1-3, second round (cached) | 26.2 / 45.3 / 12.6 s | 9.6-9.9 / 2.9-3.3 / 8.4 s | | |
| Ready after | 51-57 s | 96-99 s | 55 s | 96 s |
| MemAvailable while loaded | 20.0 GiB | 11.6 GiB | | |
| The model's pages cached at the end | 5.2-5.7 GiB | 10.7 GiB | | |

*Again with `main` at 29c277e0* (#56, the crash fixes, and the sweeps merged; the same day 17:32
to 18:04, alternating Ares, Strata, Ares, then UD-Q5_K_XL; load 8.7 to 13.9):

| 40 GiB, MTP drafts | Ares 29c277e0, UD-Q4_K_XL (2 sessions) | Strata 0.1.69, UD-Q4_K_XL | Ares 29c277e0, UD-Q5_K_XL |
| --- | --- | --- | --- |
| Decode German, 1st / 2nd ask | 12.8-13.0 / 19.3-21.8 | 4.8 / 7.1 | 9.1 / 14.3 |
| Decode English | 16.5 / 21.9-22.4 | 6.8 / 9.6 | 11.8 / 15.0 |
| Decode code | 12.3-12.5 / 18.4-20.8 | 7.0 / 10.0 | 8.4 / 13.0 |
| Prompt 2k / 8k / 32k (tokens/s) | 169-173 / 479-481 / 830-834 | 85 / 251 / 511 | 124 / 369 / 764 |
| Agent turns 1-3, first round | 13.1-13.4 / 16.0-16.1 / 6.0-6.5 s | 21.4 / 28.2 / 9.0 s | 18.8 / 21.9 / 8.4 s |
| Agent turns 1-3, second round | 20.1-20.2 / 33.1-33.2 / 10.8-11.1 s | 3.9 / 1.0 / 2.0 s | 28.8 / 46.7 / 14.5 s |
| Ready after | 53-54 s | 108 s | 58 s |

No request failed: the full suite ran in every session, the agent's turns after the 32k prompt
included. Decode and prompts are those of 83408e52 within the spread.

Found:

- *Decode: Ares leads.* On UD-Q4_K_XL 1.5 to 3.4 times Strata's tokens/s with drafts (13.0 to
  17.3 first asks and 19.4 to 29.7 asked again, against 4.6 to 8.5 and 7.5 to 13.3), 1.9 to 2.9
  times without; on UD-Q5_K_XL 4 to 7 times (Strata decodes it at 1.9 to 2.7 tokens/s). Strata
  0.1.69 decodes UD-Q4_K_XL slower here than 0.1.60 did on 2026-11-22 (9.0 to 11.6 on first asks);
  without the owner's switches (`STRATA_HC_Q8_TC`, `STRATA_HC_Q8_BF16TC`, `STRATA_NV_CHUNK`) one
  session gave the same (5.1 to 7.1 and 7.0 to 11.9). With `--ram 16G` Ares decodes UD-Q4_K_XL at
  5.2 to 7.4 and 7.1 to 11.1 tokens/s with drafts, 5.1 to 7.2 and 7.5 to 8.5 without (one session
  each). Where its time goes: [`ssd-decode-profile.md`](ssd-decode-profile.md).
- *Prompts: Ares leads now.* 1.6 to 2.3 times Strata's rate at 2k, 8k and 32k on both files (the
  passes layer by layer of 2026-11-23); before them Ares read prompts 1.4 to 4 times slower
  (UD-Q3_K_XL, 2026-11-23).
- *A short question's first token.* Ares 1.5 to 3.7 s on UD-Q4_K_XL, Strata 6.4 to 8.6 s; asked
  again, Ares 1.1 to 1.9 s against Strata's 0.5 to 1.4 s: Ares computes again a prompt shorter
  than a page of 128 cells (`cached` 3 tokens), Strata reuses all but 7 tokens of it.
- *Cached agent turns stay Ares's weak point.* Asked again, Strata answers turns 2 and 3 in 0.35
  to 2.3 s on UD-Q4_K_XL; Ares takes 7.8 to 30.9 s (12.6 to 45.3 s on UD-Q5_K_XL), longer than
  its own first round (4.0 to 15.8 s). The cache holds the turns' pages but not their checkpoints:
  every turn saved its checkpoints and the cache dropped as many (`ares_checkpoints_saved_total`
  and `_dropped_total`, 1 to 3 a turn), so in the second round turns 1 and 2 restored none and
  replayed every cached row (`ares_replayed_rows_total`: 512 and 6784 rows; turn 3 restored the
  checkpoint the turn before had left and replayed 140 to 164). In the turn of 30.9 s the store
  read 67 GB of experts for that replay, 8200 of them as the guesses of whole layers that a pass
  reads ahead. With `--ram 40G` the tier of experts takes the limit and the prompt cache keeps its
  floor of one checkpoint place, which the newest turn takes; the `--cache` directory did not keep
  the others either. The same on `main` at 29c277e0 (turn 2 asked again: 6837 rows replayed, 33.2
  s).
- *83408e52 fails a request after the 32k prompt* (29c277e0 does not). Both UD-Q4_K_XL sessions, at the agent's first
  turn: "the RAM limit of 39.67 GiB has no room for 61.8 MiB more of the tier of experts: the step
  record and read-back hold 47.4 MiB, the K/V beyond VRAM 127.5 MiB, the tier of experts 39.23
  GiB, the prompt cache 225.3 MiB"; both UD-Q5_K_XL sessions at the agent's third turn: "the RAM
  limit has no room for 649.1 KiB more of K and V beyond VRAM: the tier of experts is at its floor
  and the prompt cache holds the rest". The engine is taken down and loads again on the next
  request (30 to 34 s). The agent rows above are therefore from sessions of their own (warm-up and
  the agent only).
- *Memory.* Strata uses the page cache beyond its budget: 11.6 to 12.4 GiB available while it was
  loaded, 10.7 to 13.1 GiB of the model's pages cached at the end; Ares leaves 20 GiB available
  (its reads are direct; the 5.2 to 5.7 GiB cached are the load's).
- *Cores.* Strata takes 9 workers on this CPU (the performance cores but one and half of the
  efficiency cores) on cores 1 to 9, its host thread on core 0, and its eight I/O threads beside
  the rest on cores 10 to 13; Ares pins 12 workers to every core but the conductor's and the
  device thread's, and its reads wait for a core (the profile's "The drive, and the cores the
  reads wait for").
- *Ready after* 48 to 57 s (Ares) against 96 to 108 s (Strata).

## Cached agent turns, #90 (2026-11-29)

The test machine, UD-Q4_K_XL at 40 GiB (Ares `--ram 40G --cache`, Strata
`--resident-budget-gib 40`), MTP drafts, the bench above (decode, then the agent's three turns
and the same three again), each session from the model's pages dropped. `fix/agent-turns`:
fix3 is 795aa82d (with 06806221 and a67aee8c), fix4 is 61389f62 (d07be42d changes nothing
with a drive). The sessions alternate
(fix3, main, Strata, then fix4, main, fix4, main, fix4), each under the test machine's quiet lock
with the 1-minute load below 1.5 at its start (1.06 to 1.48; the engines' own workers raise it to
5 to 11 while they run). Times to the first token; in brackets the rows replayed from a
checkpoint (`ares_replayed_rows_total`) and the experts read (`ares_expert_read_bytes_total`):

| | fix4 (3 sessions) | main ae4c72b7 (3) | fix3 (1) | Strata 0.2.22 (1) |
| --- | --- | --- | --- | --- |
| Turn 1, first round | 13.8-15.6 s | 14.1-14.2 s (38.3 once) | 13.6 s | 24.0 s |
| Turn 2, first round | 17.7-18.6 s | 17.7-17.9 s | 17.3 s | 32.5 s |
| Turn 3, first round | 3.8-4.1 s (0 rows) | 3.9-4.6 s (0-13 rows) | 10.3 s (245 rows) | 13.1 s |
| Turn 1, second round | 3.4-4.4 s (0 rows, 7 GB) | 19.9-20.0 s (512 rows, 37 GB) | 3.6 s (0 rows) | 3.8 s |
| Turn 2, second round | 5.0-5.3 s (0-49 rows, 11-13 GB) | 21.5-21.9 s (6134-6183 rows, 43-45 GB) | 4.7 s (0 rows) | 0.8 s |
| Turn 3, second round | 1.2-1.4 s (21-31 rows, 6-7 GB) | 7.8-9.4 s (141-158 rows, 19-21 GB) | 1.9 s (39 rows) | 2.6 s |
| Decode German, 1st / 2nd ask (tokens/s) | 13.0-14.2 / 20.1-26.0 | 13.7-14.1 / 20.8-21.4 | 14.3 / 23.8 | 4.9 / 6.8 |
| Decode English | 15.8-17.2 / 19.8-32.3 | 16.5-18.5 / 25.6-27.9 | 16.9 / 23.4 | 6.6 / 10.1 |
| Decode code | 12.3-13.2 / 17.8-25.1 | 13.0-14.4 / 21.0-26.7 | 14.2 / 25.8 | 6.2 / 11.0 |
| Ready after / stop | 52.8-58.8 s / 1-2 s | 51.9-57.9 s / 1 s | 58.0 s / 1 s | 121.1 s / 4 s |
| VRAM, MemAvailable while loaded | 14610 MiB, 20.0 GiB | 14610 MiB, 20.0 GiB | the same | 15368 MiB, 11.9 GiB |
| Written to the drive in a session | 1.5 GB | 0.24 GB | 1.3 GB | |

Found:

- *Every turn asked again now starts within a few seconds:* 3.4 to 5.3 s on UD-Q4_K_XL
  against main's 7.8 to 21.9 s, and Strata's 0.8 to 3.8 s in the same hour. The second round
  replays 0 to 49 rows instead of 141 to 6183, and reads 6 to 13 GB of experts instead of 19 to
  45. The checkpoints come from the drive: the index gives them up (the one place of the floor
  goes to the newest), each goes to the drive as it leaves (a67aee8c, however short its text),
  and a prompt whose pages the devices still hold brings its checkpoint back alone (06806221,
  118 MB read per turn). Turn 2's own anchor (at 6784) was never taken before 795aa82d: the one
  place was still to be read by the step's restore.
- *Turn 3 of the first round.* With 795aa82d alone (fix3) the second turn's anchor took the
  place and kept its end state out (`Cache::save_end`), so the third turn, which sends the reply
  back whole after the tool call, replayed the 245 rows of the reply: 10.3 s against main's 3.9.
  fix4 lets the end state take the place when the anchor goes to the drive: 3.8 to 4.1 s.
- *What is left against Strata* is turn 2 asked again (5.0 s against 0.8): Ares resumes at the
  last page boundary of the prompt (6784 of 6834) and computes the 50 rows after it, a step that
  reads 11 to 13 GB of experts from the drive; Strata resumes 7 tokens before the end. A
  checkpoint at the end of a prompt (not only of its reply) would close it.
- *No floor in RAM.* The issue proposed a floor of checkpoints in RAM against the tier of
  experts; the drive keeps them instead, and the tier keeps all of `--ram` (MemAvailable and the
  tier's size are main's). What it costs is the drive's writes: every checkpoint the index gives
  up is written, 112.6 MiB each, about 13 in a session of 19 requests (1.5 GB against main's 0.24
  GB), and a read of 118 MB when a turn comes back.
- *Without `--cache`* the second round stays main's: the one place keeps the newest
  checkpoint and nothing else is kept. fix4 without a drive also kept turn 2's anchor in the
  place and its end state out, and turn 3 replayed the reply (10.2 s, 234 rows, against main's
  5.4 s, 180 rows, in a session that was slow from its first turn); d07be42d takes the place a
  restore reads only with a drive, so without one the build does what main does: turns 1 to 3
  of the first round 12.6 / 17.6 / 3.8 s and asked again 19.1 / 20.6 / 8.6 s, against main's
  12.5-13.0 / 17.8-18.3 / 1.7-5.4 s and 19.8-19.9 / 21.0-21.3 / 6.4-8.6 s (two sessions; turn
  3 replays what is left of the reply, 6 to 180 rows, as its length falls).
- *Decode* beside the turns is main's within the spread of the sessions (asked again, 17.8 to
  32.3 tokens/s against 20.8 to 27.9; first asks 12.3 to 17.2 against 13.0 to 18.5).

The local RTX 3060 alone (`--devices 1`), swift IQ2_XS at `--ram 8G --cache`, two pairs (fix4,
main, then main, fix4) on 2026-11-29: half of these sessions started at a load of 7 to 9 (the
script waited for the load once per pair), so they are replaced by the runs of review 1 below.

### Review 1 (2026-11-30): a chat's next question, the 27B, every session quiet at its start

The same RTX 3060 alone, swift IQ2_XS at `--ram 8G --cache` (a fresh directory per session), the
bench with a new `chat` suite: three conversations of a 6300-token prompt (a source file and a
question), 200 tokens of reply, then a new question. Two of them think, and the template drops
the reasoning of the answered turn; in the third the client sends the reply back cut in half.
Either way the next turn parts inside the reply and wants the anchor, which a turn after a tool
call does not. Each session took the quiet lock for itself and started at a 1-minute load of
1.31 to 1.49; the builds: main ae4c72b7, fix6 364148e4 (e44cfde0 with the store's reach and a
spare buffer for the anchor), fix7 1896e461 (a prompt waits 250 ms for a checkpoint on its way
to the drive), fix8 b7de8ea0 (the anchor is written ahead, and the end state takes its place
only once the drive has it). fix8 has not run on the test machine yet (it is off from 21:00 to
about 08:00): the table of the test machine above is fix4's. Times to the first token, with the
rows replayed:

| | main (3 sessions) | fix6 (1) | fix7 (2) | fix8 (2) |
| --- | --- | --- | --- | --- |
| Turn 1 / 2 / 3, first round | 16.6-16.8 / 20.3-21.0 / 4.0-4.2 s | 16.5 / 20.2 / 3.9 s | 16.5-19.3 / 20.3-20.7 / 3.9-4.1 s | 16.5-40.1 / 20.3-44.4 / 3.9-4.0 s |
| Turn 1 asked again | 27.3-51.8 s (512 rows) | 11.4 s (0) | 5.9-6.0 s (0) | 5.9 s (0) |
| Turn 2 asked again | 25.8-26.9 s (6133 rows) | 10.4 s (0) | 6.4 s (0) | 6.4 s (0) |
| Turn 3 asked again | 11.1-11.4 s (133 rows) | 6.0 s (0) | 3.1-3.3 s (0) | 3.1 s (0) |
| Chat, the next question (3 conversations) | 7.3-12.0 / 8.1-8.7 / 9.2-11.3 s | 29.7 / 26.4 / 27.0 s (6144-6406 rows) | 7.3-8.5 / 8.6-12.6 / 18.2-22.5 s | 7.2-11.5 / 8.7-9.9 / 19.3-23.1 s |
| Chat, the third prompt (cold, 6300 tokens) | 22.4-22.8 s | 18.1 s | 22.4-42.1 s | 22.1-38.6 s |
| Decode, first / second ask (tokens/s) | 3.9-13.1 / 14.9-17.1 | 4.7-12.9 / 15.2-17.7 | 7.3-12.5 / 11.2-16.5 | 5.7-13.0 / 10.2-16.9 |
| Ready after / stop | 43.2-48.4 s / 1.0-1.5 s | 35.1 s / 1.0 s | 38.5-39.6 s / 1.0-9.0 s | 40.5-42.2 s / 1.6-9.0 s |
| VRAM | 11703 MiB | the same | the same | the same |

With the same prompts in every session (`--tag`, the chat suite alone; main 3 sessions, fix7 2,
fix8 2) the next question took 7.4-12.4 / 7.8-25.8 / 6.9-7.3 s on main, 9.2-34.8 / 6.8-7.6 /
7.0-7.3 s on fix7 (one session replayed 6272 rows: 34.8 s) and 7.7-9.5 / 7.8-8.8 / 7.7-11.8 s
on fix8; the cold third prompt 21.9-22.1 s on main, 17.6-22.5 on fix7 and 30.2-38.3 on fix8.

Found:

- *A chat's next question replayed from the root* with e44cfde0's rule (fix6): the end state
  took the place, the anchor went to the drive as it left, and the next question, which comes
  at once, looked before the write was done. 26.4 to 29.7 s against main's 7.3 to 12.0. fix7
  waited a quarter of a second for it, but a write of 112 MB takes about 1.5 s on this drive,
  and one session in four replayed again. fix8 writes the anchor while the reply is computed
  and leaves it in its place until the drive has it: no replay from the root in its sessions,
  the next question within 1 to 2 s of main's (the anchor read back, 118 MB) but for the
  late-session case below, the agent's turns asked again as with fix7.
- *Slower late in a session, not yet explained.* The third conversation's next question,
  after 18 requests, took 18.2 to 23.1 s in all four full sessions of fix7 and fix8 against 9.2
  to 11.3 s in all three of main, with about the same rows to compute (0 replayed, 130 to 220
  new); in the sessions of the chat suite alone, after 6 requests, it took 7.0 to 7.7 s on both.
  The cold prompt before it took 30 to 42 s in 4 of 8 sessions of the branch against 21.9 to
  22.8 s in all 6 of main, and one fix8 session took 40 and 44 s for the first round's turns 1
  and 2 (main 17 and 20). The model and `--cache` lie on one Crucial P3 Plus (QLC, 94 % full, btrfs), where a write
  of a checkpoint took about 1.5 s; the branch writes one or two checkpoints a request against
  main's none or one, and in the slow windows the expert reads waited 150 to 590 ms at the
  median against 2 to 3 ms otherwise. Main had such windows too (140 to 222 ms), and outliers of
  its own (a turn asked again 51.8 s against 27.3, a next question 25.8 s against 8), so the
  writes are a suspect, not a finding (found below, "Continuation 2").
- *The 27B* at the production settings (UD-Q4_K_S, two cards, `--ram 16G --cache --cache-size
  48G`), fix7, main, main, fix7, then one session of fix8, load 1.02 to 1.49 at the starts:
  every first token and decode is main's (agent turns 0.14 to 5.27 s, the chat's next question
  0.11 to 0.20 s, decode 70 to 255 tokens/s), VRAM 11455 + 10093 MiB and ready after 19.4 to
  21.4 s in all five. The drive was neither read nor written while the sessions ran: the 27B's
  checkpoints stay in its places and RAM, and `Cache::want_state` never came up. The stop took
  27.6, 32.6 and 58.1 s against main's 6.6 and 23.1: the drain wrote 3 to 5 more checkpoints
  (2.8 to 3.1 GB against 2.4), the ones later requests left behind, which the drive keeps since
  06806221, on a drive that writes them at about 75 MB/s.

### Continuation 2 (2026-11-30): the drive's writes, the end states, the stop

Local machine, the model and `--cache` on one Crucial P3 Plus (QLC, btrfs with `discard=async`,
97 % full until 07:25, then 93 % after the review's session caches were removed). Every timed
run took the quiet lock for itself and started at a 1-minute load of 1.38 to 1.45.

- *What the writes do to this drive.* `drivebench.py` reads the model file as the expert tier
  does (O_DIRECT, 448 KiB at random offsets, 16 threads) and writes checkpoint-sized records
  (118 MiB, O_DIRECT, then a sync) into a file beside the cache:

  | Run | Reads, MB/s in 5 s bins |
  | --- | --- |
  | no writes, 150 s | 1031 to 1084 throughout |
  | 236 MB at once at 20 s (0.24 s), 236 MB more at 40 MB/s from 80 s | 963 to 1013, then 174 to 234 from 26 to 93 s, then 1032 to 1063 |
  | 708 MB at once at 20 s (3.5 s) | 1065 to 1076, then 295 to 519 from 20 to 65 s, then 1014 to 1083 |
  | 708 MB in 8 MiB pieces at 40 MB/s from 90 s (after the dip above) | 1007 to 1083 |
  | second series: 236 MB at 40 MB/s, at 100 MB/s, in pieces unpaced, at once | the drive read at 96 to 213 for the first 45 s, before any write (others' writes before the run); after that no dip in any of the four |

  So a write on this drive can put it into a phase of 50 to 70 s in which it reads at a fifth
  to two fifths of its rate, not every time, and whoever wrote: main writes too. The slow
  requests of review 1 lay in such phases: their checkpoint writes took 1.5 to 7.6 s for 118 to
  236 MB, and the expert reads moved 0.5 to 0.7 GB/s against about 1.5.
- *What the branch wrote.* Per full session (19 requests): main 0.71 to 0.83 GB (6 or 7
  checkpoints), fix8 1.77 to 2.13 GB (15 to 18). Half of fix8's were requests' end states,
  given up for the next turn's anchor or for an anchor brought back from the drive, and never
  read again. fix9 (75246ee3) does not write an end state the index gives up: 0.94 to 1.06 GB
  (8 or 9). That is not main's volume (corrected in review 2): +1 to +3 checkpoints, +25 to +50
  %. Every fix9 session wrote one checkpoint of 112.6 MiB in its warm-up already (the load's
  warm-up text of 564 tokens, which main does not write), and two in the agent's second turn.
- *RTX 3060 alone, Flash-Next swift IQ2_XS, `--ram 8G --cache`, main and fix9 alternating*
  (main, fix9, fix9, main, main, fix9): the slow phases now hit both builds.

  | | main (3) | fix9 (3) |
  | --- | --- | --- |
  | Turn 1 / 2 / 3, first round | 16.4-48.3 / 20.1-20.4 / 4.0-14.1 s | 16.4-18.2 / 20.2-21.4 / 3.9-6.6 s |
  | Turn 1 / 2 / 3 asked again | 24.9-27.6 / 23.3-26.0 / 10.5-11.2 s (512 / 6133 / 133 rows) | 6.0-14.1 / 6.2-9.9 / 3.0-13.1 s (0 rows) |
  | Chat, cold prompts 1 / 2 / 3 | 17.7-17.9 / 17.4-17.7 / 22.1-51.3 s | 17.6-26.8 / 17.2-24.2 / 22.3-22.5 s |
  | Chat, next question 1 / 2 / 3 | 9.4-34.6 / 8.0-11.3 / 9.0-11.0 s | 11.3-46.1 / 8.1-9.0 / 8.1-12.3 s |
  | Decode, first / second ask (tokens/s) | 4.8-13.1 / 8.3-16.8 | 8.5-12.5 / 14.6-16.9 |
  | Written to the drive | 0.71-0.83 GB, 6 or 7 checkpoints | 0.94-1.06 GB, 8 or 9 |
  | Ready after / stop | 39.2-44.4 s / 4.0-9.6 s | 39.7-65.0 s / 1.0 s |
  | VRAM | 11703 MiB | the same |

  The third conversation's next question is main's again (8.1 to 12.3 s against 9.0 to 11.0;
  fix7 and fix8 took 18 to 23 s), and no cold prompt of fix9 took more than 26.8 s (fix7 and
  fix8: 30 to 42 s in 4 of 8 sessions). The slowest requests of either build (main 48.3 s for
  turn 1 and 51.3 s for a cold prompt; fix9 46.1 s for a next question, and 13 to 14 s for two
  turns asked again in its third session) lay in the drive's slow phases. Main's own writes
  took 1.3 to 13 s for 118 MB in them. fix9 writes what main writes, the warm-up's anchor and,
  per agent conversation, the two anchors a turn asked again resumes from (both inside the
  second turn's prompt, whose first token came 0.7 to 1.0 s after main's slowest in 3 of 5
  sessions, review 2; in fix9's third session the slow phase began after them).
- *The chat suite alone* on the RTX 3060, review 1's prompts, fix9, main, fix9, main (load 0.15
  to 1.44 at the starts): cold prompts 19.4-19.6 / 18.0-18.1 / 21.8-22.0 s against main's
  19.7-20.7 / 18.4-19.5 / 22.2-38.0 (fix8: the third 30.2 to 38.3); next questions 7.5-8.2 /
  6.7-7.3 / 7.4-7.5 s against 7.2-8.0 / 6.7-9.2 / 6.9-7.1. The next question waits for its
  anchor from the drive: about 0.4 s more than main's in the third conversation, as on the test
  machine below.
- *The 27B's stop* at the production settings (fix9 = 62403c4f with 75246ee3: the drain writes
  what main's wrote), alternating, warm-up, decode, agent and chat suites:

  | | main (5 sessions) | fix9 (5 sessions) |
  | --- | --- | --- |
  | Stop | 5.0, 16.6, 37.6, 19.6, 45.1 s (median 19.6) | 15.0, 33.6, 13.0, 25.1, 52.1 s (median 25.1) |
  | Store after the stop (3 sessions each) | 2.50 to 2.84 GB, 11 to 13 state segments | 2.52 to 2.86 GB, 11 to 13 |
  | Ready after | 13.4 to 21.3 s | 9.7 to 19.5 s |
  | First tokens, decode | agent turns 0.1 to 5.3 s, chat 0.1 to 5.4 s, decode 72 to 251 tokens/s | the same (german first ask 61.0 to 74.3) |
  | VRAM | 11455 + 10093 MiB | the same |

  The drain writes the same records as main's; how long that takes is the drive's, and it
  varied from 5 to 52 s for the same 2.5 to 2.9 GB in both builds.
- *Test machine* (RTX 4060 Ti, the card unchanged, sm_89; UD-Q4_K_XL, `--ram 40G --cache`, MTP
  drafts; its own NVMe, 71 % full), fix9 (676b4332) and main alternating (fix9, main, main,
  fix9), load 1.10 to 1.44 at the starts:

  | | main (2) | fix9 (2) |
  | --- | --- | --- |
  | Turn 1 / 2 / 3, first round | 13.7-13.8 / 17.4 / 4.0-5.6 s | 13.5-14.3 / 17.5-18.2 / 3.4-4.0 s |
  | Turn 1 / 2 / 3 asked again | 19.4-20.6 / 21.3 / 7.8-8.6 s (512 / 6134-6183 / 159-256 rows; 39 / 45 / 22 GB of experts) | 3.6-3.7 / 5.2-5.4 / 1.0-2.0 s (0 / 0-50 / 12-36 rows; 7 / 16 / 6 GB) |
  | Chat, cold prompts 1 / 2 / 3 | 17.2-17.6 / 17.2-17.6 / 20.4 s | 17.3-17.9 / 17.3-17.9 / 20.4-21.2 s |
  | Chat, next question 1 / 2 / 3 | 7.3-7.6 / 4.8 / 5.9-7.2 s | 7.8-8.1 / 4.8-5.0 / 7.9-8.4 s |
  | Decode, first / second ask (tokens/s) | 12.9-18.0 / 21.2-35.5 | 12.6-16.2 / 20.8-25.3 |
  | Written to the drive per session | 0.71-0.94 GB (6-8 checkpoints) | 1.18 GB (10, the warm-up's one included), 6 read back |
  | Ready after / stop | 51.8-56.0 s / 1.0-8.0 s | 54.3-54.5 s / 1.0 s |
  | VRAM / MemAvailable loaded | 14610 MiB / 20.4-20.5 GiB | the same |

  The chat's next question computes 92 to 192 rows, as many as the first reply (which differs
  from run to run at near ties) left after the anchor. At the same rows fix9 takes 0.2 to 0.75 s
  longer (main 187 rows 7.63 s, fix9 187 and 188 rows 7.81 and 8.03 s, and 187 rows 8.38 s in
  its second session's third conversation, which this line left out until review 2), 50 ms of which the
  request waits in line for the anchor from the drive (main: 0.5 ms). This drive shows no slow
  phases: every cold prompt is within 0.8 s of main's. Decode differs within the spread of the
  sessions (each run's texts differ, with MTP drafts), and its requests neither wrote nor read
  the drive in either build.

### Review 2 (2026-11-30): writes after the prompt, short checkpoints unwritten, the anchor from its buffer
fix12 = 9d285a12 (built from the tree before its commit; the commit adds formatting and doc
comments only). fix11 is the same without two guards (the writer holds at most as many
checkpoints as it has buffers; a request that comes in holds them at once).
`ares_cache_ssd_checkpoints_held_total` was 0 or 1 per session, never in an agent turn: the
one was a chat's next question that came in while the anchor written ahead was on its way.
- *What changed.* The writer holds checkpoint records back while a prompt waits or is computed. A
  checkpoint of a text shorter than the drive's least waits unwritten in a spare buffer until a
  prompt long enough shares it: the agent's first-turn anchor is now written by the pump after
  the second turn's prompt (one wide step on Flash-Next), not by the probe right before it, and
  the warm-up's checkpoint at load is not written at all. The buffer of the checkpoint written last
  keeps it: a chat's next question takes its anchor from there
  (`ares_cache_ssd_checkpoints_kept_total` 3 or 4 per session) instead of reading it.
- *Test machine* (RTX 4060 Ti, sm_89; UD-Q4_K_XL, `--ram 40G --cache`, MTP drafts), main
  ae4c72b7 and the branch alternating: main, fix11, fix11, main, fix12, main, fix12, main, fix12;
  load 0.81 to 1.44 at the starts. Another agent's sessions ran between them.

  | | main (4) | fix11 and fix12 (5) |
  | --- | --- | --- |
  | Turn 1 / 2 / 3, first round | 14.4-15.0 / 18.2-18.9 / 3.8-6.3 s | 14.3-14.8 (and 23.4 once) / 18.1-18.6 / 1.9-4.8 s |
  | Turn 1 / 2 / 3 asked again | 21.2-21.6 / 22.2-24.1 / 8.3-9.9 s | 3.5-3.8 / 5.3-5.6 / 1.5-2.9 s |
  | Chat, cold prompts 1 / 2 / 3 | 17.9-18.7 / 17.9-18.7 / 21.2-22.1 s | 18.0-18.6 / 17.9-18.7 / 21.0-21.7 s |
  | Chat, next question 1 / 2 / 3 | 6.4-8.3 / 4.8-5.2 / 6.0-8.4 s | 6.4-8.0 / 4.3-5.0 / 6.7-7.8 s |
  | Written per session | 6-7 checkpoints, 0.71-0.83 GB | 7-9, 0.83-1.06 GB (fix9: 10, 1.18 GB) |
  | Decode, first / second ask (tokens/s) | 12.5-18.7 / 20.7-28.2 | 12.6-18.3 / 19.0-35.9 (and 10.0 once) |
  | Ready after / stop | 55.6-58.1 s / 1.0-3.0 s | 53.2-58.5 s / 1.0-4.0 s |
  | VRAM loaded | 14610 MiB | the same |

  The second turn's first round is no longer behind main's (18.1 to 18.6 s against 18.2 to 18.9;
  fix9 17.5 to 18.2 against 17.4 to 17.5 in its own pairs). The 23.4 s of fix11's first session
  for turn 1 wrote and read nothing (a cold turn). The chat's next question waits 8 to 9 ms in
  line (fix9: 49 to 54, main: 0) and reads no checkpoint from the drive; its prompt takes 0.46 to
  0.51 s per GB of experts read in the first conversation (main 0.46 to 0.48), 0.46 to 0.50 in
  the second (0.50 to 0.53) and 0.50 to 0.56 in the third (0.49 to 0.58). The replies, and so
  the rows the next question computes, differ from run to run (92 to 192), so there is no pair
  at equal rows this time. The checkpoints the branch writes beyond main's are the agent's
  anchors that turns asked again resume from.
- *RTX 3060 alone* (Flash-Next swift IQ2_XS, `--ram 8G --cache`), fix12, main, main, fix12, load
  1.08 to 1.41 at the starts:

  | | main (2) | fix12 (2) |
  | --- | --- | --- |
  | Turn 1 / 2 / 3, first round | 16.4-16.7 / 20.2-20.3 / 4.0-4.1 s | 16.5-17.7 / 20.4-21.3 / 3.9-4.2 s |
  | Turn 1 / 2 / 3 asked again | 24.9-25.1 / 23.4-48.0 / 11.2 s | 5.9-6.3 / 6.3-6.7 / 3.0-3.2 s |
  | Chat, cold prompts 1 / 2 / 3 | 17.6 / 17.7-17.8 / 22.1 s | 17.7-18.6 / 17.6-18.3 / 22.1-22.7 s |
  | Chat, next question 1 / 2 / 3 | 7.8-11.8 / 8.7-15.4 / 8.1-11.1 s | 7.5-10.2 / 8.7-9.4 / 11.0-13.2 s |
  | Written per session | 6 checkpoints, 0.71 GB | 7-8, 0.83-0.94 GB |
  | Decode, first / second ask (tokens/s) | 5.5-10.6 / 10.5-17.0 | 8.4-12.1 / 14.9-16.3 |
  | Ready after / stop | 37.1-46.9 s / 1.0 s | 44.8-103.3 s / 1.0-3.0 s |
  | VRAM | 11703 MiB | the same |

  The second turn's prompt took 18.62 and 19.47 s (main 18.43 to 18.65 in five sessions today
  and in continuation 2) for the same 32 GB of experts and the same 83 steps; the branch wrote
  nothing before or inside it (the writes of that turn's window came from the pump after the
  prompt, `held` 0). fix12's first session was 0.45 to 1.0 s above main's on that turn and on
  the first two cold prompts as well, its second at main's; slow phases of the drive hit both
  builds (main 48.0 s for turn 2 asked again, 15.4 s for a next question). The load of 103.3 s
  read the model in a slow phase. Next questions here vary with the drive more than with the
  build; they wait 8 ms in line (main 1, fix9 55 to 61).
