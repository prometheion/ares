# Where a Vulkan step goes (#134)

The RX 9070 XT of #134 decodes the 27B at about 20 tok/s with GFX 45-49 % and the memory
controller 12 % busy: the card waits. These are the measurements of the same question on the
RTX 4070, with the step profile (`--step-profile`, `docs/dev/architecture/vulkan.md`) built
for it, so that the tester can send the same numbers.

## The setup

- Qwen3.8-27B UD-IQ2_XXS with its MTP block (`Qwen3.8-27B-UD-IQ2_XXS-with-draft-block.gguf`),
  the server on Vulkan device 0 (RTX 4070, NVIDIA 615.78), `--context 8192 --parallel 1`,
  `--step-profile 64`.
- One chat request at a time, greedy, 256 tokens: two with `"draft": false` and one with drafts
  (another prompt). Decode tok/s is the reply's `predicted_per_second`.
- UD-Q4_K_S (15.6 GiB) does not fit one 12 GiB card, and the Vulkan backend runs one device
  (no split yet), so the 27B was measured in IQ2_XXS only.
- **Every run here had the profile on**, in its first version: a timestamp at the top of the
  pipe after each barrier and one at the bottom after each command. The branch's configuration
  without the profile was not timed, and neither was the profile's own cost; both are owed on a
  quiet machine. The bottom timestamps change RADV's barriers (see below), so these numbers say
  nothing about RADV. The batches of B were an earlier rule, which restarted at 16 commands
  whenever the device had caught up; the branch now restarts only after a submission the host
  asked for (the end of a step), so a step costs at most four submissions more than main's.
- A is the behaviour of main (cd4056fb): a barrier with every source before every command,
  batches of 256 commands. B is the branch. Both from one build of the branch, A through
  switches that were taken out before the commit. Alternating A B A B, 2026-12-03 21:20-21:45,
  load 1.4 to 10.6 at the starts (other agents' builds between the runs: to repeat on a
  quiet machine).

## A plain decode step (one row, no drafts)

Medians of the profile's lines (64 steps each) during the two plain requests:

| run | a step every ms | device ms | between commands ms | between batches ms | before the step ms | host recording ms | submits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A1 | 22.45 | 22.30 | 0.28 | 0.39 | 0.15 | 1.48 | 7 |
| B1 | 21.67 | 21.50 | 0.29 | 0.15 | 0.14 | 1.60 | 11 |
| A2 | 22.23 | 22.10 | 0.28 | 0.34 | 0.14 | 1.42 | 7 |
| B2 | 22.04 | 21.91 | 0.28 | 0.13 | 0.14 | 1.52 | 11 |

Decode tok/s of the two plain requests: A 44.19, 45.21, 44.52, 45.31 (mean 44.81); B 45.27,
46.33, 44.75, 45.74 (mean 45.52, +1.6 %).

What it shows:
- **On NVIDIA the device is busy for 97 % of a step.** A step is 1231 commands, 17 us each on
  the device; the barrier and the launch between two commands take 0.2 us. The kernels of the
  weights take most of it (`mmvq_iq2_xxs` 6.2 ms in 153 launches, `mmvq_iq1_s` 4.1 ms, ...).
- **The rest is the host.** The device waited 0.35 ms a step for the host to submit the first
  batch (256 commands recorded at about 1.2 us each) and 0.15 ms between steps. The branch's
  batches of 16 after an idle device take the first wait down to 0.15 ms, for 4 more
  submissions a step.
- So the gaps between kernels that the tester's numbers point at are not Vulkan's in general:
  on RADV every barrier waits for the compute work and writes back and invalidates its L2
  (Mesa's `radv_src_access_flush`). The narrower barrier source of the branch changes nothing
  there: on the compute queue the engine opens, RADV drops the colour and depth flushes that a
  source of copies would add (`ac_get_reduced_barrier_flags`), so main's barriers already were
  a wait and the L2 operations. What can gain on RADV are the sooner first batch and the
  independent products.
- The first version of the profile put a timestamp at the bottom of the pipe after every
  command. RADV writes such a timestamp through an end-of-pipe event and makes the next
  barrier wait for it (`radv_CmdWriteTimestamp2`), so on RADV it would have changed every
  barrier it measured. The profile now writes only top timestamps after the barriers and one
  bottom timestamp at the end of a batch, and reports the time from one barrier to the next
  (the command, the barrier and the next launch) instead of a split: the shortest kind of
  command bounds what a barrier costs.

## The independent products

The products of one input into separate outputs (a recurrent block's four, an attention
block's three, the gate and up products) run without barriers between them
(`Stream::next_independent`). C is the branch without that, D with it, alternating C D C D,
2026-12-03 22:06-22:38, load 2.4 to 12.8 at the starts:

| run | a step every ms | device ms | commands ms | between commands ms | plain tok/s |
| --- | ---: | ---: | ---: | ---: | --- |
| C1 | 22.22 | 22.08 | 21.67 | 0.280 | 45.19, 45.35 |
| D1 | 22.00 | 21.84 | 21.47 | 0.250 | 45.27, 45.82 |
| C2 | 22.15 | 21.98 | 21.59 | 0.280 | 45.24, 45.57 |
| D2 | 22.45 | 22.27 | 21.89 | 0.250 | 44.34, 44.90 |

On the RTX 4070 it is level within the noise (C 45.34, D 45.08 tok/s): 220 barriers fewer a
step save 0.03 ms there, where a barrier costs 0.2 us. On RADV a barrier drains the device and
writes back and invalidates the L2 cache, and the products of 32 or 48 output rows (`alpha`,
`beta`) leave most of the device idle on their own: that is where it is meant to help, and
the tester's profile line says whether it does.

## Greedy replies

The plain replies of one load agree with each other in most runs, and differ in some (A1 both
alike, B1 and D1 not): a second request of the same prompt starts from the prompt cache, and the
layouts of the weights are measured at every load, so a near tie can go either way. Neither
changes with the barriers: they change no arithmetic. The correctness of the branch is held by
the Vulkan suites against the CPU reference (`qwen35_device*`, `qwen35_mtp_device`,
`layers_vulkan`, the layer's `tests/gpu.rs`).
