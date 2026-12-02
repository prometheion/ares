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
`ARES_TEST_CUDA=1`, `ARES_TEST_DEVICES=0`), with the 0.8B, the 27B UD-IQ2_XXS and UD-Q4_K_S,
Flash-Next Swift IQ2_XS with its MTP block, the 0.8B's captures and the 27B's: every kernel test of
`ares-cuda` (attention, the many-row and decode expert kernels, layouts, prefill, the Q4 paths,
the sampler, the image tower, the merges) and every device test of `ares-model`, `ares-runtime`
and `ares-server` passed, with three exceptions, none of them the class:

- `qwen35_prefix::the_checkpoints_give_their_memory_back_when_the_machine_runs_short`: #101,
  red on the other cards too.
- Four server tests that opened device 1 on a one-card machine instead of skipping (the prompt
  cache's split over two devices, three of `real_sampling` and one of `real_tools` with the 27B
  Q4_K_S): fixed in the tests, they skip now.
- `qwen35_mtp_device` before the 27B's captures were copied over; run again below.

What one card cannot run was skipped and is owed: the 27B's tests on two cards, the second
device's role and the placements across Ada and Blackwell (once the 4060 Ti joins through the
splitter), the DFlash and DSpark drafters (no files there), and the image tower against
llama.cpp's rows.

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
