# Experiments: Blackwell (RTX 5060 Ti)

The RTX 5060 Ti as the first Blackwell card (compute capability 12.0, sm_120), the measurements
that made 12.0 a tested class (GitHub issue #25; the classes: "GPU classes" in
[`../architecture/devices.md`](../architecture/devices.md)). Dated; not kept current.

## The machine (2026-12-02)

| | |
| --- | --- |
| Card | RTX 5060 Ti 16 GB (15.50 GiB for CUDA, 36 multiprocessors, 32 MiB of L2, 128-bit GDDR7 at 14 001 MHz), driver 620.73.04, CUDA 13.5; it drives a 3840x2560 display, so the engine keeps 1.17 GiB for it and a plan may take 14.16 GiB |
| Link | in the wrong slot for now: PCIe 4.0 x4 under load (the card is PCIe 5.0 x16; it idles at 1.0 x4), in every run below |
| CPU, RAM, drive | Core Ultra 5 235HX (14 cores, AVX2 and AVX-VNNI), 62.5 GiB, Samsung 990 1 TB (1.75 GB/s in order, 1.57 GB/s at random by the self-check) |
| Build | 0cf6f166 with `ARES_CUDA_ARCHS=120` (machine code for 12.0 alone) |

## The GPU suite on sm_120

Every test binary that opens a GPU or reads a real model (62 runs of `cargo test`, `--test-threads=1`,
`ARES_TEST_CUDA=1`, `ARES_TEST_DEVICES=0`), with the 0.8B, the 27B UD-IQ2_XXS (and UD-Q4_K_S,
whose tests want two cards and skipped), Flash-Next Swift IQ2_XS with its MTP block, the 0.8B's
captures and the 27B's: every kernel test of
`ares-cuda` (attention, the many-row and decode expert kernels, layouts, prefill, the Q4 paths,
the sampler, the image tower, the merges) and every device test of `ares-model`, `ares-runtime`
and `ares-server` passed, with three exceptions, none of them the class:

- `qwen35_prefix::the_checkpoints_give_their_memory_back_when_the_machine_runs_short`: #101,
  red on the other cards too.
- Four server tests that opened device 1 on a one-card machine instead of skipping (the prompt
  cache's split over two devices, three of `real_sampling` and one of `real_tools` with the 27B
  Q4_K_S): fixed in the tests, they skip now.
- `qwen35_mtp_device` before the 27B's captures were copied over: it passed once they were.

A second pass on the same day: the kernel tests of `ares-cuda` again with their output shown
(nothing skipped but the tests of two devices, and the expert kernels on real tensors, which want
a file with experts); `experts_on_real_tensors` of both expert-kernel binaries on Flash-Next
UD-Q4_K_XL (q4_K / q5_1 and q5_K / q8_0, 1, 5 and 12 rows, output within 1.2e-3 rms of the CPU)
and Swift IQ2_XS: passed; the image tower of both projectors (Unsloth's `mmproj-F16` of the 27B,
`mmproj-BF16` of Flash-Next) against the exact CPU reference, `qwen3vl_device`: passed, the
closest image at 78 % (27B) and 39 % (Flash-Next) of its tolerance; `qwen3vl_real`: the 27B's
projector against llama.cpp's rows fails as on the other cards (#139, the CPU reference, not
the device), Flash-Next's passes. The four server tests from the tree with their fix: they skip
on one card and the rest of their binaries pass.

The suites of the routes (`real_tools`, `real_structured`, `real_messages`, `real_responses`) on
a model loaded as the server loads it (`ARES_TEST_API_MODEL`, fast products, `--ram 8G`), the
only device coverage of tool calls and structured output on that path, from the tree with the
test fixes, x4: on the 27B UD-IQ2_XXS all four passed (9, 7, 3 and 3 tests; the one test that
wants the 27B Q4_K_S on two cards skipped). On Flash-Next Swift IQ2_XS, as far as the evening
allowed: `real_messages` passed (3), `real_tools` passed 6 tests (and the same skip) before its
300 s limit cut it in the middle of the 8th; the rest of it, `real_structured` and
`real_responses` on Flash-Next are owed.

What one card cannot run was skipped and is owed: the 27B's tests on two cards, the second
device's role and the placements across Ada and Blackwell (once the 4060 Ti joins through the
splitter), and the DFlash and DSpark drafters (no files there).

No kernel needed a change: every built shape fits sm_120's limits (99 KiB of shared memory a
block, 64k registers, 1536 threads a multiprocessor, as on Ada), the inline PTX (`mma.sync` of
the f16 and int8 shapes, `ldmatrix`, `cp.async`) is the same, and the attention test that
compares the prompt kernel's measured blocks a multiprocessor with the one the plans count
(`PROMPT_BLOCKS_PER_MULTIPROCESSOR`) passed.

## What the card measures at load

From the log of a load of each model (`ares --model <file>`), 2026-12-02.

- **Tensor cores.** f16 products into f32 at half the rate of f16 sums: the GeForce cap, which
  gpu-unlock does not lift on this card (it did on the 4060 Ti). The tile kernels then take f16
  sums where they win: the 27B UD-IQ2_XXS's types by a probe product in ms (int8 / f16 / f16
  with f16 sums): iq2_xxs, iq2_xs, iq2_s, iq1_s, q2_K, q3_K and q4_K f16 with f16 sums
  (for example iq2_xxs - / 1.827 / 1.250), iq3_s, iq3_xxs, iq4_xs and q8_0 int8 (q8_0 0.995 /
  1.472 / 1.110).
- **The device layout above a decode step.** r32h up to 32 rows and r64h above for q2_K, q3_K,
  q4_K and iq4_xs; q8_0 r32f (f32 sums) up to 32 rows, r64h above.
- **Flash-Next's experts** (UD-Q4_K_XL, us a layer at 1, 2, 4 and 8 rows): q4_K gate and up
  keep the first shape at every row count (51.1 against 56.4 at one row), q5_K gate and up take
  the second at one row (58.8 against 61.0), and down takes the rows kernel over the template at
  every count (q4_K / q8_0 at 8 rows: 581.7 against 657.0).
- **The price of a step**, in ms by rows: the 27B UD-IQ2_XXS 23.2 at 1, 25.7 at 2, 32.2 at 4,
  85.9 at 16, 163.1 at 128, 498.6 at 512; Flash-Next UD-Q4_K_XL (`--ram 40G`, most experts
  outside VRAM) 23.0 at 1 and about 200 at 2 (the misses of a second row; the 4060 Ti measured
  28.0 and 171), 1138-1197 at 512.

## The prefill path per weight type (2026-12-02)

`prefill_bench` (the FFN of the 27B, 17408 x 5120, 10 launches over copies larger than L2) on the
final tree, quiet machine (load 1.2-1.4), twice; the two runs agree within 1 %. f16 products into
f32 run at half rate here, so the f32-sum path (`f16`) is never the fastest: at 1024 rows it
gives 37-42 TOPS for every type. The path the load measures (`*`) against the other, TOPS at
256 / 1024 rows:

| Type | Chosen (probe ms: int8 / f16 / f16 sums) | int8 | f16 with f16 sums |
| --- | --- | --- | --- |
| q4_K | f16 sums (1.35 / 1.80 / 1.21) | 54.5 / 56.2 | 60.3 / 63.3 |
| q5_K | f16 sums (1.46 / 1.83 / 1.30) | 51.2 / 52.9 | 55.1 / 58.6 |
| q6_K | f16 sums (1.29 / 1.56 / 1.24) | 41.8 / 43.4 | 43.7 / 45.9 |
| q3_K | f16 sums (1.54 / 1.98 / 1.58: within 5 % of int8, the more exact path) | 46.1 / 48.2 | 44.4 / 46.2 |
| iq2_s | f16 sums (1.70 / 1.89 / 1.32) | 43.3 / 44.8 | 57.5 / 59.4 |
| iq2_xs | f16 sums (1.57 / 1.89 / 1.26) | 45.7 / 47.5 | 57.0 / 59.4 |
| q8_0 | int8 (1.00 / 1.47 / 1.11) | 54.8 / 60.7 | 49.3 / 53.9 |

The other types of the first run (which timed int8 and the f32-sum path): int8 for iq4_xs
(67-69 TOPS at 256 / 1024 rows), iq4_nl (61-67), iq3_s and iq3_xxs (59-63); f16 sums for the
types without an int8 kernel (q2_K, q4_0, q4_1, q5_0, q5_1, iq2_xxs, iq1_s, iq1_m, q2_0, tq1_0,
tq2_0, mxfp4, nvfp4, q1_0, bf16, f16), where the probe takes 22-36 % less time with it than with f32 sums; f32 sums
for f32 (0.628 against 0.614 ms, within 5 %). The choice is the faster path everywhere but q3_K,
where it is the more exact one 4 % behind, by the rule (`AS_FAST_WITHIN`).

## `ares --self-check quick` (2026-12-02)

`--ram 40G`; the models the check found: the 0.8B, the 27B UD-IQ2_XXS (the UD-Q4_K_S does not
fit beside the display), Flash-Next UD-Q4_K_XL with the MTP block in Q8_0. Passed in 193 s.

| | Result |
| --- | --- |
| Kernels against the CPU (decode, 21 types) | CUDA 21/21 (worst 8.3e-8 of the emulation); Vulkan 21/21 |
| Correctness, the 0.8B against the CPU reference | 24/24 the reference's best, no near ties, worst 0.04 nats |
| 0.8B | decode 455.8 tokens/s; prompt 22 456 (2k), 22 667 (8k) |
| 27B UD-IQ2_XXS, one card, no drafter | decode 43.4 tokens/s; prompt 977 (2k), 965 (8k); agent turn after 4k: 168 ms from the cache, 4 341 ms without |
| Flash-Next UD-Q4_K_XL | decode 12.5 tokens/s without drafts, 11.0 with (25 of 53 accepted); prompt 228 (2k), 423 (8k); agent turn after 4k: 1 645 ms from the cache, 18 837 ms without |

The check recommends UD-IQ3_XXS for both models on this card.

`ares --self-check full` (the same build and models): passed in 1 030 s, kernels
21/21, correctness 24/24 (worst 0.05 nats). At 32k: the 27B decodes 36.3 tokens/s and reads a
prompt of 32k at 836 tokens/s, its agent turn after 16k takes 173 ms from the cache (18.1 s
without); Flash-Next decodes 9.8 (9.3 with drafts) and reads 32k at 931; at 1k its decode was
19.7 (15.4 with drafts) this time, medians of three.

## Decode and prompt through the server (2026-12-02)

`bench.py` of the test passes (one server, streamed requests; decode: German, English and code
essays of 300 tokens, each asked twice; prompt: fresh prompts of about 2k, 8k and 32k tokens,
8 out), one run each, the load average 1.4-7 (the CPU computes Flash-Next's misses), link PCIe
4.0 x4 throughout. Not an A/B: the numbers of one setup.

| Model, setup | Decode, tokens/s | Prompt, tokens/s (2k / 8k / 32k) |
| --- | --- | --- |
| 27B UD-IQ2_XXS, one card, context 200 704, no drafter | 43.5 (43.5-43.5 over the six) | 943 / 943 / 837 |
| Flash-Next UD-Q4_K_XL (104 GiB), `--ram 40G`, MTP block from its Q4_K_M file | 9.4-25.0 (median 15.4), 38-72 % of drafts accepted | 138 / 413 / 845 |

Flash-Next's file is larger than RAM here: 1488-1824 expert slots in VRAM (6-7 %), 13 104 in the
RAM tier (53 %), 9 600-10 000 experts (29-30 GiB) read from the drive when a step picks them; its
decode moves with how many of a reply's experts are outside VRAM, and its prompt of 2k is bound
by reading them.

## The default build on the card (2026-12-02)

The tree with 12.0 in `TESTED` (449bdc20), built there without `ARES_CUDA_ARCHS` (machine code
for 8.6, 8.9 and 12.0; the release build took 304 s with four jobs), ran `ares --self-check
quick` again: passed in 233 s, the report names the build's classes "8.6, 8.9, 12.0", kernels
21/21, correctness 24/24. Its numbers match the first run's for the 0.8B and the 27B (43.4
tokens/s, 976 / 962 prompt); Flash-Next's decode came out at 7.0 (6.1 with drafts) against 12.5
before, from the same file and `--ram`: one run each, not an A/B, and its decode moves with how
many of a reply's experts are outside VRAM. On the local RTX 4070 and RTX 3060 the default build passed
`ares-cuda`'s `gpu`, `attention`, `layers` and `prefill` tests.

Load time and VRAM, the 27B UD-IQ2_XXS (warm page cache, `--drafters none`), the build for 12.0
alone (0cf6f166) against the default build, A B A B: loaded in 6.1 and 6.3 s against 6.2 and
6.2 s, 14 270 MiB on the card for both. A device loads its own class's machine code from the
module's fat binary; the other classes cost the file's size, not the load.

## Vulkan on the card (2026-12-02)

The Vulkan device tests of `ares-vulkan`, `ares-gpu`'s `backends` and the `qwen35` device tests of
`ares-model` on the 5060 Ti through the Vulkan backend (`ARES_TEST_VULKAN=1`): all passed but
`gpu::copies_and_fills_refuse_what_vulkan_cannot_do`, which expects the address past the end of a
buffer to be in no buffer: on this driver the test's second buffer starts right there, so the
fill is (rightly) accepted. A test assumption, not the card.

## Qwen4-35B-A3B against Basalt 0.11.0 (2026-12-25)

Where a decode step and a prompt of the 35B spend their time on this card, beside the fastest engine we
know for it. What can be taken from it is ranked in [`basalt.md`](../studies/basalt.md), "The levers
again, on 0.11.0".

| | |
| --- | --- |
| Machine | the card above on a new mainboard, driver 620.85.02, no display, PCIe 4.0 x4, 62 GiB of RAM |
| Ares | 749c735c (`dev/0.2`), `ARES_CUDA_ARCHS=120`, UD-Q4_K_XL (19.9 GiB of experts), `--ram 40G`, K and V in q8; 6 080 expert slots (59 %) |
| Basalt | v0.11.0 (14a54d72, 2026-12-22), the release archive, its NVFP4 pack of 2026-12-15, `--resident-budget-gib 40 --kv int8` |
| Runs | one exclusive hold each, the load 2 to 9 from the engines' own work; the same prompts from this repository, greedy, thinking off, 256 tokens a reply, context 140 000 |

The files differ: the routed experts are Q4_K to Q6_K here (about 5.3 bits a weight) and NVFP4 there
(4.5), and by Basalt's own measure the GGUF is the more exact one (KLD 0.0675 against 0.0721).

### One conversation

A B A B, both runs given; per depth a long prose prompt, then a code and a tool turn on top of it.

| Decode, tokens/s (prose / code / tools) | 2K | 32K | 128K |
| --- | --- | --- | --- |
| Ares, no drafts | 61, 77 / 66, 76 / 70, 76 | 69, 71 / 74, 74 / 77, 76 | 63, 66 / 64, 65 / 70, 70 |
| Basalt, no drafts | 108, 108 / 106, 106 / 108, 107 | 97, 98 / 108, 109 / 109, 108 | 75, 76 / 101, 102 / 103, 102 |
| Ares, MTP | 113, 103 / 136, 131 / 147, 140 | 98, 87 / 133, 130 / 133, 122 | 79, 75 / 108, 138 / 116, 113 |
| Basalt, DFlash2 | 198, 209 / 283, 272 / 360, 368 | 156, 179 / 355, 356 / 389, 324 | 97, 95 / 274, 317 / 252, 181 |
| Basalt, MTP (one run) | 207 / 276 / 360 | 181 / 265 / 264 | 96 / 246 / 155 |
| Ares, DFlash2 (one run) | 54 / 59 / 73 | 56 / 94 / 90 | 46 / 114 / 69 |

With the MTP block both engines draft and accept about the same (prose at 2K: 155 to 169 of about 230,
162 of 230), so the difference is the time of a window: about 25 ms here and 13 there.

| Prompt | 2K | 16K | 32K | 128K |
| --- | --- | --- | --- | --- |
| Ares, cold, tokens/s | 796 (first of the server), 1 447 | 1 834, 1 847 | 1 925, 1 939 | 1 773, 1 706 |
| Basalt, cold | 2 700, 2 693 | 7 088, 7 094 | 8 338, 8 323 | 8 579, 8 576 |
| Ares, first token of a turn with 50 to 74 new tokens, s | 0.19 to 0.22 | 0.14 to 0.25 | 0.16 to 0.86 | 0.26 to 0.42 |
| Basalt, the same | 0.19 to 0.48 | 0.19 to 0.46 | 0.18 to 0.46 | 0.23 to 0.50 |

### Four agents at once

`tools/agent-load.py`, 4 agents of 10 turns, the same work and tag, each engine with its drafter
(MTP, DFlash2), order A B B A. The branch with several agents' prompts (`sched/agents-35b`) is not in
this build. Basalt does not read `ignore_eos`: 1 and 9 of its 40 replies ended short.

| | Ares | Basalt |
| --- | --- | --- |
| Turns a minute | 19.3, 19.1 | 37.5, 38.4 |
| First token, median, s | 4.0, 4.3 | 2.2, 2.0 |
| A prompt waits beside a reply, s of the run | 98.7 of 124.2, 94.2 of 125.4 | 34.0 of 64.1, 34.3 of 62.5 |
| A reply alone, tokens/s | 63, 62 | 111, 121 |
| Peak RAM with mapped files, GiB | 20.3, 20.5 | 16.7, 16.8 |

So with several agents most of the run is prompts of 2K to 3K rows, not decode.

### A decode step by its rows

Ares: `qwen4exp_run --decode-at 2000,32000 --windows 1,4,8`, windows of the text's own next tokens; the
kinds from `--breakdown` at 32K. Basalt: an nsys trace of 1, 4, 8 and 16 conversations of one row, the
time by which each group moves the step on (its kernels overlap: at 4 rows 20.0 ms of kernels in 13.5).

| ms | Ares, 1 / 4 / 8 rows | Basalt, 1 / 4 / 8 / 16 rows |
| --- | --- | --- |
| Step, median, 2K | 13.0 to 14.2 / 21.6 / 32.5 | 9.3 / 14.3 / 19.6 / 28.7 |
| Step, median, 32K | 12.6 to 13.0 / 20.9 / 29.5 | |
| Stream mixers | 1.98 / 3.18 / 4.96 | 0.94 / 1.21 / 1.33 |
| Attention | 0.95 / 1.48 / 2.01 | 0.23 / 0.33 / 0.56 |
| Dense, head and recurrent | 6.2 / 6.6 / 7.8 | 5.9 / 6.4 / 8.1 |
| Routed experts, with router, exchange and the wait for the CPU | 4.8 / 8.1 / 13.0 | 1.9 / 5.4 / 8.2 |

A step of Ares takes 8 rows at most (`MAX_BATCH`). 16 rows run on the kernels of prompts in 54.6 ms
(experts 24.0, mixers 16.7, dense 11.7), no faster than two steps of 8.

What the kernels say (nsys, `mixer_read_bench`, `few_rows_bench`):

- **Mixers.** A step reads 81 of them, 4.5 MB each in Q8_0: 0.83 ms at the card's 430 GB/s. One row
  takes 20.2 us a read (221 GB/s), 4 rows 34.9 and 8 rows 56.1, because the sums are f32 on the CUDA
  cores and more than four rows read `down` twice. (The page of the 35B and #193 give the mixers as
  644 MiB a step. That is their size in BF16; in Q8_0 the file has 347 MiB, so #193 ended at half the
  bandwidth, not near it.)
- **Attention of a sparse row** (`ares_attn_d256_r8`, past 2 048 cells): 100 us a layer at 1 row, 106 at
  4 and 146 at 8 just past them, and about 63, 113 and 163 at 32K (the phase less its other kernels). A row
  has 32 blocks, and a warp walks 32 cells one after the other, so it waits on memory. The tensor-core
  kernel on as many dense cells takes 17 us; Basalt's sparse one 14, and 15 for its merge. Tried in a scratch
  build, A B A B at 32K: those rows on today's tensor-core kernel bring attention from 0.95 to 0.66 ms at
  1 row, 1.48 to 1.25 at 4, 2.01 to 1.92 at 8. For the rows of a prompt that kernel is slower (666 against
  475 ms at 8 192 rows).
  By itself (`attention_bench` with 512 blocks of 4 cells a row out of 32K, K and V in q8, 1 / 4 / 8 rows): 43 /
  58 / 100 us on the direct kernel and 26 / 52 / 100 on the tensor cores here. With q4 the tensor cores win
  only at 1 row (48 against 59 us; 97 against 76 at 4). On the tensor cores the RTX 4070 takes 28 / 55 / 83 us
  and the RTX 3060 41 / 118 / 196; the direct kernel was not timed there.
- **Dense matrices** are at the bandwidth at 1 row. The mixture keeps the file's layout, whose rate
  falls with the rows. In the device layout, which only the dense pipeline uses, Q8_0 and Q6_K stay at
  417 to 437 GB/s from 1 to 16 rows: the head 1.00 ms instead of 1.37 at 8 rows and 1.01 instead of 1.89
  at 16, a 4096 x 2048 product 21.4 instead of 26.3 and 23.9 instead of 39.1 us.
- **Programmatic launches** are worth little: in a chain of dependent products (scratch bench) at most
  0.5 us a launch, and nothing from 1 MB on.

### A prompt

The server reading the 16K prompt under nsys (`--drafters none`): 7.88 s, the device busy for 7.19, the
link for 1.33 (9.2 GB). It goes through a layer in micro-batches of 512 rows. Kernel time of the prompt:

| s of the 16K prompt | Ares | Basalt (1.58 s in all) |
| --- | --- | --- |
| Stream mixers | about 2.2 | 0.35 |
| Routed experts | 1.36 | 0.48 |
| Dense int8 products | 1.03 | in the rest |
| Attention of sparse rows, with the block scores | 1.01 | 0.38 |
| Record and attention plan copied over the link | 0.75 | |
| Recurrent layers | 0.36 | 0.12 |

One micro-batch of a layer takes 3.87 ms before its routed experts, and the two mixer reads are 1.76 of
them. One read, in us: the write and norm 126, its f16 copy 51, `down` 239, the squash and its copy 18,
`up` 80, a second f16 copy 84, `inject` 217, the gated mean 65. `down` has 256 outputs and `inject` 4, so
the tile kernel starts 8 blocks and 4 on 36 multiprocessors, each walking 8 192 values. By themselves
(`prefill_bench`, 512 rows, f16): 256 x 8192 in 238 us, 256 x 1024 in 32. With the sum over K cut into
eight pieces `down` is 64 blocks, two waves here: about 65 us (estimate). `inject` can be part of the norm's
kernel, which holds its input, and the second f16 copy makes the values of the first again. So a read
would take about 415 instead of 880 us. The other cards are the same (2026-12-25, shared lock, load 3 to 6):

| us, 512 rows, Q8_0 in f16 | RTX 5060 Ti | RTX 4070 | RTX 3060 |
| --- | --- | --- | --- |
| `down`, 256 x 8192 | 238 | 230 | 336 |
| `inject`, 4 x 8192 | 215 | 218 | 318 |
| an eighth of `down`, 256 x 1024 | 32 | 31 | 45 |
| `up`, 8192 x 256 | 77 | 61 | 158 |

The copy is 4 MB a micro-batch and layer (0.64 ms on this x4 link) once a row reads past 2 048 cells, for
the recurrent layers too, which have no attention plan.

A pass of 2 048 rows with the experts in the tiers takes 0.90 s: mixers 0.19, dense 0.13, recurrent
0.05, attention 0.02, experts 0.51, of which their kernels are 0.19 and the rest the wait for the CPU's
experts.

### The mixers after it (2026-12-25 and 26)

The first two levers of the ranking in `basalt.md`, built: the kernels of a prompt's mixers and the read
of 1 to 8 rows on the tensor cores. What they do is in
[`flash-next.md`](../architecture/flash-next.md), "Files in any type", and
[`flash-next-prompts.md`](../architecture/flash-next-prompts.md), "Wide steps". A read by itself
(`mixer_read_bench`, Q8_0, four streams of 2048, rank 256; the RTX 5060 Ti under an exclusive hold, the
others under the shared lock with builds beside them, load 26):

| A read, us, before / after | RTX 5060 Ti | RTX 4070 | RTX 3060 |
| --- | --- | --- | --- |
| 1 row | 20.9 / 17.1 | 20.1 / 17.7 | 31.6 / 27.5 |
| 2 rows | 28.5 / 20.1 | 32.3 / 20.3 | 53.6 / 29.9 |
| 4 rows | 36.3 / 20.3 | 41.7 / 21.1 | 69.6 / 33.0 |
| 8 rows | 58.5 / 23.4 | 66.4 / 25.9 | 120.8 / 41.1 |
| 512 rows of a prompt | 873 / 298 | 794 / 289 | 1 325 / 648 |

The 35B on the RTX 5060 Ti, A B A B, A the commit above (749c735c), B with both; the files, runs and holds
as above:

| | A | B |
| --- | --- | --- |
| Mixers in a step of 1 / 4 / 8 rows, device time, ms | 1.98 / 3.17 / 4.96 | 1.61 / 1.87 / 2.05 |
| Step at 2K, median, ms | 13.4, 15.2 / 24.9, 22.3 / 35.9, 34.3 | 13.6, 13.5 / 20.9, 20.7 / 28.7, 30.0 |
| Step at 32K | 13.0, 12.3 / 20.5, 19.6 / 39.7, 28.7 | 12.8, 12.8 / 19.4, 19.2 / 27.0, 28.2 |
| Cold prompt of 16K, tokens/s | 1 803, 1 818 | 2 197, 2 200 |
| Cold prompt of 32K | 1 891, 1 901 | 2 314, 2 331 |
| Turn of 50 to 74 new tokens on 16K, first token, s | 0.14 to 0.28 | 0.12 to 0.21 |
| Four agents, turns a minute | 18.7, 18.9 | 21.1, 21.3 |
| Their first token, median, s | 4.2, 4.4 | 3.8, 3.7 |
| Server ready, s | 18.4 to 20.5 | 18.4 to 20.9 |
| Server stopped, s | 0.39 to 0.57 | 0.39 to 0.56 |
| Peak VRAM, MiB | 15 666 to 15 736 | 15 672 to 15 738 |

One row gains 0.4 ms of 13, which the steps' own spread hides. The gain is in prompts and in windows.
With `dev/0.2` at 4c9d7abc merged, which reads several agents' prompts otherwise, against that commit
(A B A B, another tag): four agents 21.1, 21.6 to 23.5, 24.3 turns a minute, their first token 3.2 to 2.6 s;
16K cold 1 803, 1 817 to 2 192, 2 200 tokens/s.
Again with `dev/0.2` at 39ecbeae merged (the general mixture pipeline), against that commit: four agents 21.2,
21.6 to 24.5, 24.2, their first token 3.5, 3.3 to 2.5, 2.5 s; 16K cold 1 810, 1 820 to 2 187, 2 201 and 32K 1 883, 1 900
to 2 298, 2 330 tokens/s; peak VRAM 15 734, 15 736 to 15 716, 15 738 MiB.

**Merged with the FP4 products and the wide steps of dense models** (2026-12-27, A B A B, builds and tests
of others beside it; every answer right). On the RTX 5060 Ti A is `dev/0.2` at 39ecbeae, UD-Q4_K_XL, load
1 to 7; on the RTX 4070 with the RTX 3060 A is 49d1aa76, IQ3_XXS in a tensor split, load 1 to 5:

| Tokens/s | RTX 5060 Ti, A | B | RTX 4070 and 3060, A | B |
| --- | --- | --- | --- | --- |
| Cold prompt of 16K, median of three | 1 961, 1 963 | 2 418, 2 419 | 1 688, 1 690 | 1 952, 1 837 |
| Four replies together | 200, 198 | 215, 216 | 240, 241 | 272, 256 |
| One reply | 73.1, 73.1 | 75.1, 73.2 | 102.2, 102.1 | 104.7, 88.1 |

Other load began during the last run on the two cards; its other test of one reply was level (109.3 against
109.6 and 109.7).

**Quality.** The new reads round the normed streams, the low-rank values and the weights to f16, where the
decode steps had f32. 512 rows of a text, in steps of 8 after a prompt of 2K and of 32K
(`qwen4exp_run --divergence`, every miss uploaded; two runs of one build give the same bits). A is
749c735c and B da07f1e6, the branch before the read on the tensor cores was a rule (its probe chose
that read) and before `dev/0.2` was merged:

| B against A | KL, mean (median) | Same top-1 | NLL of the text, B less A |
| --- | --- | --- | --- |
| Code, 2K | 1.5e-2 (7.1e-3) | 94.7 % | -0.0008 +- 0.0091 |
| Code, 32K | 8.4e-3 (1.8e-3) | 96.7 % | -0.0004 +- 0.0066 |
| Prose, 2K | 2.1e-2 (1.2e-2) | 94.0 % | -0.0080 +- 0.0108 |
| Prose, 32K | 1.2e-2 (3.2e-3) | 97.1 % | -0.0060 +- 0.0082 |

There is one control, the prompt's kernels alone, which leave the decode steps as they were and read a
prompt in f16 as A does. It is as far from A (KL 1.4e-2, 9.4e-3, 2.2e-2 and 1.1e-2, top-1 93.0, 96.7, 91.8
and 96.7 %). So the distance looks like what this model makes of any change in the last bits, as far as one
control can show. The text is as likely as before. Of 64 greedy tokens B wrote the same as A after both
texts; the control wrote the same after the prose and parted from A at token 48 after the code.

On the made-up model (streams of 256 values, so the prompt's kernels only) on the RTX 4070, alone and with
the RTX 3060, over twelve prompts of 300 tokens with every miss uploaded: 0.848 of the MTP block's links are
the CPU reference's with the new kernels and 0.847 without them, and 3 of 906 first links against 12 of 905
are no near tie of it (`dev/0.2` with 24ffe22d, 2026-12-26).

**What the read of few rows taught** (time stamps in the blocks of one launch):

- *Shared memory is the scarce thing.* A multiprocessor gives its blocks about 97 KiB, 3.5 MB over
  the card for a mixer of 4.5. The first form kept whole tiles of weights there and took 30 us, since
  the last group's blocks found no room and loaded their weights only once the others had ended. A
  tile in four parts took 26.
- *Loads that wait for each other cost more than the products.* The low-rank values summed four
  streams value by value, 5.4 us of a read; four values at a time with every load on its way 1.
- *For one row* each block norms its stream itself instead of waiting for one that does (2 us).
- An L2 prefetch of the parts without room made it slower (17.9 to 20.5 us).
- *BF16 and Q6_K* decoded into the same kernel: 34.8 against 27.3 us and 29.3 against 21.0 at one row,
  42.7 against 75.0 and 40.8 against 58.9 at eight. A row must have the same bits in every step, so
  a mixer is read one way, and they keep the CUDA cores.
- *The device layout* was not tried: its few-row kernels run at the bandwidth, but a read is five launches
  in a chain, about 22 us at any rows (estimate), and the matrices would be laid out anew at load.

**What follows for the other backends** (nothing built, nothing measured):

- *AMD through HIP* has the prompt's kernels (`q4_wide.cu` is built for it) and K in pieces. The read of
  few rows is not built there: its blocks wait for each other ([`hip.md`](../architecture/hip.md)).
- *Vulkan* reads a prompt's mixers with the pointwise shaders and whole rows of `down`. Both ideas carry
  over: K of `down` in pieces of 1 024 values, and `inject` in the shader that norms the streams. Few
  rows would take two dispatches with a barrier, since no order between workgroups is promised.

### A prompt's mixers without the gate in memory (2026-12-28)

What lever 1 of `basalt.md` left: Basalt's `hc_read_kernel` and `gr_up_mix_q_kernel`, ported with the
matrices in the file's type and f16 products (`kernels/q4_prompt.cuh`; what each launch does is in
[`flash-next-prompts.md`](../architecture/flash-next-prompts.md), "Wide steps"). A is `dev/0.2` at
9d73b94d, B the branch; both sets of kernels in one program, two rounds in turn (the 35B's mixers:
Q8_0, four streams of 2 048, rank 256).

A read in a model starts with a residual that has left the L2 cache, because the layer's other kernels
ran since the last one. So this is a read behind a launch that sweeps the cache, us, A / B; back to back
both are 5 to 15 % shorter (more for few rows):

| Rows | RTX 5060 Ti | RTX 4070 | RTX 3060 |
| --- | --- | --- | --- |
| 9 | 71 / 55 | 71 / 56 | 108 / 87 |
| 32 | 69 / 59 | 64 / 59 | 90 / 86 |
| 64 | 83 / 72 | 81 / 70 | 126 / 108 |
| 128 | 126 / 107 | 117 / 103 | 207 / 177 |
| 512 | 322 / 276 | 286 / 246 | 663 / 510 |
| 1 024 | 660 / 540 | 577 / 448 | 1 221 / 925 |

(The 5060 Ti under an exclusive hold, load 1 to 2; the others beside builds, load 11 to 14, but for
1 024 rows, which are from an exclusive hold before the last commit.) By launch, 512 rows, from time
stamps, us:

| | A: read, down, squash, up, mean | B: read, down, squash, up with the mean |
| --- | --- | --- |
| RTX 5060 Ti | 126, 73, 14, 82, 27 | 116, 74, 8, 78 |
| RTX 4070 | 110, 75, 6, 73, 23 | 100, 78, 6, 61 |
| RTX 3060 | 231, 145, 20, 169, 96 | 182, 146, 19, 156 |

The 35B (UD-Q4_K_XL, one RTX 5060 Ti, 40 GiB of RAM, load 2 to 8), A B A B:

| | A | B |
| --- | --- | --- |
| Mixers in a step of 64 rows, device time, ms | 5.00, 5.02 | 4.46, 4.48 |
| In a step of 2 048 rows | 108.3, 108.5 | 85.0, 85.0 |
| In a step of 8 192 rows | 442.6, 443.1 | 338.3, 338.2 |
| Whole step of 8 192 rows, device time, ms | 3 956, 3 963 | 3 850, 3 847 |
| Cold prompt of 15K tokens by the server, mean of four, tokens/s | 2 193, 2 196 | 2 226, 2 227 |
| VRAM of the server, MiB | 15 632, 15 632 | 15 634, 15 634 |

A read of 512 rows takes 342 us of device time in the model before and 261 after. A cold 16K prompt
gains 1.5 %, 0.1 of 6.9 s, and not the 0.7 s that `basalt.md` estimated for this lever: that estimate counted
from a read that still wrote the normed streams in f32, and took Basalt's 135 us as the aim. Those
cannot be had with what a read of Ares keeps:

- *The residual is f32.* The first launch moves 46 MB for 512 rows, 33.5 of them the residual in and out,
  and runs at 400 GB/s. Basalt's residual is BF16. Holding the values in registers and fetching later
  rows ahead changed nothing behind a sweep.
- *The products are f16 with f32 sums*, which GeForce cards run at half rate: 41 us each for 512 rows at the
  card's 52 TOPS. Basalt's are FP8 products of twice the rate, from rows made for them.

**Step by step** (512 rows on the RTX 5060 Ti, behind a sweep): the port 322 to 299 us, the mean in it with
cheaper arithmetic to 280, the squash to 277. A thread for every four values of a stream instead of
Basalt's 256 threads a stream made the first launch by itself 68 to 58 us, and nothing behind a sweep.
Blocks of 64 rows for steps of up to 64 took 5 us off a read of 64 rows there and 26 on the RTX 3060,
whose 28 multiprocessors did not hold the 64 wide blocks at once and lost against A with them. Few
rows find a mixer's weights in no cache: loading the norm's weights with the streams and asking L2 for
`inject` before the first wait took 2 to 14 us off reads of 9 to 64 rows.

**Tried and left out:**

- *f16 sums over a block of Q8_0* (its codes are exact in f16, the block's scale follows in f32): twice the
  tensor rate, but `up` took 108 instead of 75 us and the error of a product rose from 2.1e-4 to 2.5e-4 of
  its rms.
- *Blocks that walk several tiles*, the next tile's weights on their way during the last products of the
  one before: the same bits, 85 instead of 75 us.
- *`down` in the tile of `up`*: 61 instead of 66 us; not worth a kernel for every type.
- *The weights asked into L2 at the start of a block*: 3 us slower.

**What could follow.** Q8_0's codes fit the int8 cores, which run at four times the rate of f16 with f32 sums. A row of
activations as two signed bytes a value (15 bits of the row's peak) would give exact sums in two products, half the
tensor time with less error than f16 has (estimate, nothing built). It is a second kind of activation
rows, and a decision of its own.

**What follows for the other backends** (nothing built, nothing measured):

- *AMD through HIP* keeps the five launches: `MixerKernels::mixes_in_up` is false there. The kernel's tiles need 48 KiB of
  shared memory a block, which RDNA's 64 would hold once; the sums stay in another order there
  (`kernels/hip/products.cuh`), so the epilogue would have to be written for it.
- *Vulkan* reads a prompt's mixers with the pointwise shaders. A shader of `up` that takes the mean along
  would save the same gate, 16 MiB written and read for 512 rows; it can be had with or without cooperative
  matrices.

**The sparse rows' attention, tried and dropped.** The third lever, for the rows of decode steps past 2 048
cells, K and V in q8. By themselves (512 blocks of 4 cells a row, the merge with them), us:

| Kernel | 1 row | 4 rows | 8 rows | Blocks a multiprocessor |
| --- | --- | --- | --- | --- |
| Direct, as it is | 33.2 | 82.9 | 132.5 | 3 |
| Tensor cores, chunks of 32 cells, one on its way ahead | 20.3 | 72.4 | 141.6 | 1 |
| The same with two on their way, as Basalt's `verify_attn` stages them | 21.0 | 75.6 | 147.5 | 1 |
| Chunks of 16 cells, 7 warps | 28.1 | 56.7 | 111.0 | 2 |
| Chunks of 16, K and V in one tile, 4 warps | 34.7 | 69.0 | 105.8 | 3 |

- The staging gains nothing: a block is bound by its own decoding and products, and at several rows by how
  many blocks a multiprocessor holds. With q4 the direct kernel wins from one row on (40 against 47 us).
- In the 35B (chunks of 16, 7 warps, A B A B at 32K) attention went from 0.95 / 1.47 / 2.02 to 0.74 / 1.16 /
  1.76 ms of device time a step at 1 / 4 / 8 rows. The steps did not get shorter: 12.1, 12.6 / 18.0, 18.6 /
  26.9, 33.3 before, 13.2, 13.2 / 18.7, 18.7 / 27.1, 33.2 after.
- It also gave a prompt's last row, read alone, another kernel than in a step of many rows, and two of the
  runtime's tests parted at near ties (`drafts_change_no_token_in_any_placement`,
  `two_sequences_at_once_say_what_each_says_alone`).
- *The union of eight prompt rows' blocks* is not built. A row's sums would depend on which rows share its
  union, so a prompt read in other passes would give other bits.

### FP4 beside today's products

17408 x 5120 with 512 rows, and the experts of one 35B layer (`prefill_bench`; Basalt's kernels in
our bench of d2a53006, run again on this driver):

| | ms | TOPS |
| --- | --- | --- |
| Ares, NVFP4 weights, f16 with f16 sums (the path the load takes) | 1.59 | 58 |
| Ares, Q8_0, int8 | 1.58 | 58 |
| Basalt, Q8_0 W8A8 (TMA) | 0.98 | 94 |
| Basalt, NVFP4 W4A4, one activation term, with its rounding | 0.31 | 291 |
| Basalt, 35B experts of a layer, W4A4, 512 / 1024 / 4096 rows | 1.23 / 1.27 / 2.03 | 21 / 41 / 102 |
| Ares, 35B experts of a layer (UD-Q4_K_XL, in the runs above), 2048 / 8192 rows | 4.7 / 16.7 | |
