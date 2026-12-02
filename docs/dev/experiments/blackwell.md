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
