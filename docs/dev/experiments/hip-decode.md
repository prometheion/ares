# Decode of the 35B through HIP on an RX 9070 XT

A tester's RX 9070 XT (#514) at `f2184fe`, 2026-12-25: Qwen4-35B-A3B UD-Q4_K_XL, `--drafters mtp
--context 32768 --ram 20G`, three requests of 800 tokens at most, each server twice. Nothing here was
run on an AMD card by us: what is not in the tester's logs is computed from them, and says so.

| | HIP | Vulkan |
| --- | ---: | ---: |
| Prompt of 7 499 tokens, tokens/s | 2 159, 2 171 | 1 654, 1 671 |
| Decode, tokens/s | 52 to 59 | 60 to 70 |
| Load, s | 14, 14 | 22, 21 |
| Experts in VRAM | 5 200 | 5 840 |
| VRAM taken, GiB | 14.0 | 15.1 |

## Where a round went (HIP)

A round is a step that drafts and a step that verifies. Of its 42.5 ms, 4.7 drafted. The load had
priced the verifying step at 20.8 ms without misses, and it took 37.8: **17 ms a round belong to its
40 misses**, 0.4 ms each. The layers waited 4 to 6 ms of them for the CPU's sums; the log names no
owner for the other 11 to 13. Launching the kernels is about 0.8 ms (computed: 1 300 launches at the
0.6 us a launch that graphs saved the 0.8B). Vulkan's round was 5 to 7 ms shorter (computed).

## Causes

1. **The load priced experts in RAM wrongly.** The log: "one read where it lies costs a layer of one
   row 50 us, served over the link 5 us (its upload 79 us), on the CPU 77 us". Nothing is served in
   less than its upload. The probe launched the experts' kernels before the upload and took for the
   price how long they waited. AMD's kernels do not wait (#546), so it timed kernels that had ended
   without the expert. Reading in place lost to that number, though it was the cheapest way.
2. **An upload was priced at 2.0 to 4.7 ms** while decoding, against 79 to 142 us at the load: the host
   timed it when it next looked. So every miss went to the CPU.
3. **640 experts fewer in VRAM.** HIP keeps CUDA's reserve for the desktop of a card with a display, a
   16th of the memory (1 019 MiB here); Vulkan keeps none. HIP's own scratch memory and queues are
   0.2 GiB more. By the plan's prices that is 1.7 ms a round, by what a miss really cost up to 7.5
   (computed).
4. **The split at the experts**: 40 times a step the host waits for a route record and hands over.
   What that costs on the card is not known: HIP's profile has no times of the device.

## What was built

- The probe launches the kernels behind the upload where a step is split at the experts, as the step
  does. With the tester's other numbers the load then decides for reading in place.
- `--step-profile` says what the host of a mixture did, how the misses were served, and how many steps
  only drafted.
- `ARES_TEST_HIP_AHEAD=1`: layers that need nothing of the host are not split, and with
  `ARES_TEST_HIP_GRAPHS=1` the pieces of a step that hold only such layers are recorded as graphs.
  Switches, since only a card can say whether they gain anything.

**On CUDA with the same split** (RTX 4070, IQ3_XXS, `ARES_TEST_SPLIT_EXPERTS=1`, the experts beyond
VRAM read in RAM; run in the order split, ahead, ahead, split, with two runs with graphs in the middle,
builds beside it, load 8 falling to 4), median ms:

| | a row | a window of 4 |
| --- | ---: | ---: |
| split at every layer | 10.5, 9.0 | 21.2, 17.1 |
| layers that need nothing of the host enqueued whole | 8.9, 8.9 | 15.5, 15.3 |

- In the second line about 34 of the 40 layers of a window ran ahead. A part of the gain is not the
  split's: the store then reads the experts of no tier into RAM, so no step waits for the drive. The
  server's replies were no faster beyond the noise.
- The logits of split and ahead are the same to the bit (49 rows). They are so too on kernels built to
  look once for an expert, as AMD's do, which give NaN for one that was not handed over before their
  launch.
- **Graphs are not measured.** A third run had them switched on, but a step was recorded only where all
  40 layers ran ahead, and few did: its log counts some 90 recorded steps of more than 500, most of
  them before the timed ones, and does not say whether a compared row came from one.

**Why so few steps were graphs, and what changed.** A layer runs ahead only while its tiers have a place
for each of its 256 experts and for the 8 that the reserve keeps free. The tester's layers have 130 in
VRAM and 139 in RAM, 5 more than that. The balance between the layers moves slots by their worth, and
his log shows 8 given up by one layer within seconds: such a layer is never complete again. So

- with `ARES_TEST_HIP_AHEAD=1` the balance leaves a layer that room;
- the pieces of a step (1 to 8 layers) are recorded one by one, and one layer that needs the host keeps
  only its own piece from being a graph;
- the step profile says how many layers a step enqueued ahead and how many as graphs.

What these give on an AMD card is not measured yet: [step 7](../hip-testing.md#7-the-decode-of-the-mixture)
of the tests asks for it.

## Two speeds of a step

The same card and model at `39ecbea`, 2026-12-26 and 27, in four more rounds of #514: fifteen servers with
`--step-profile 64`, ten with the clocks sampled, one under `rocprofv3 --kernel-trace`
(`ARES_TEST_HIP_AHEAD=1`), six with and without the driver's profile for compute. All of them are the
tester's; the sums over them are ours.

**The steps that run the model take twice as long, those that only draft a little longer.** Sections of
pure decode (3 to 4.5 rows a step), fast below 13 ms a step and slow from 18, the two kinds of steps taken
apart; the median, and between which times eight of ten sections lie:

| | sections | a step that runs the model, ms | a step that drafts, ms |
| --- | ---: | ---: | ---: |
| split at the experts, fast | 38 | 17.8 (16.0 to 19.2) | 6.1 (5.8 to 6.5) |
| split at the experts, slow | 72 | 34.3 (32.2 to 43.1) | 7.0 (6.2 to 7.5) |
| ahead of the host, fast | 65 | 17.2 (15.3 to 20.0) | 4.5 (4.0 to 6.8) |
| ahead of the host, slow | 129 | 33.1 (30.9 to 35.2) | 6.8 (4.5 to 7.4) |

Another 75 sections lie between the two.

**It is the queue in which another stream waits.** The tester cut two seconds out of the trace, one mostly
fast and one mostly slow, with the queue and the stream of every kernel. The step's stream is in queue 1
throughout. The stream that copies the route records and the one that predicts the next layers' experts
wait for the step's routers, and wander through queues 2, 3 and 4, nearly always between two steps. The
steps that run the model, by where the two were (from the first recurrent layer to the last, 794 launches):

| | steps | ms, median (least to most) | launches with a gap of 8 to 30 us behind them |
| --- | ---: | ---: | ---: |
| both in queue 2 or 4 | 45 | 16.8 (13.3 to 22.2) | 3 % (1 to 5) |
| one of them in queue 3 | 21 | 31.5 (19.5 to 37.5) | 79 % (18 to 79) |

- No step is on the wrong side. The slow second has fast steps, and in them the copies are in queue 2.
- With the copies in queue 4 and the predictions in queue 3 a step is slow too.
- In the fast second the stream of uploads is in queue 3. It waits for nothing there, and costs nothing.
- The price is 14.7 ms over 794 launches, some 18 us each on average.

**Five of six launches pay, and nine kernels are spared.** The same launch of the step (its position from
the first recurrent layer to the last, 793 of them) in the 19 steps with no copy or prediction in queue 2
against the 45 fast ones; medians over the steps, then over a kernel's launches:

| | launches a step | own time, us | gap behind it, us |
| --- | ---: | ---: | ---: |
| `ares_swiglu_quant` | 38 | 2.0 to 14.4 | 3.6 to 22.4 |
| `ares_gated_norm_quant` | 29 | 2.4 to 14.8 | 3.6 to 19.1 |
| `ares_mmvq_two_q8_0` | 143 | 8.2 to 16.0 | 3.6 to 22.4 |
| `ares_delta_window_f32_d128` | 29 | 9.3 to 15.8 | 3.6 to 19.0 |
| `ares_expert_logits` | 38 | 13.5 to 19.2 | 3.6 to 19.2 |
| `ares_mmvq_q8_0` | 47 | 23.0 to 23.0 | 3.6 to 18.8 |
| `ares_expert_pick` | 38 | 3.9 to 4.1 | 3.6 to 4.0 |
| `ares_conv_window` | 29 | 4.2 to 4.3 | 3.6 to 4.1 |
| `ares_conv_commit` | 29 | 1.2 to 1.5 | 3.6 to 4.0 |
| `ares_quantize_act` | 9 | 1.8 to 2.0 | 3.6 to 3.9 |

- A launch that pays has a gap of about 19 us or more behind it, and a short kernel takes 14 to 19 us as
  well. The 667 launches of these kernels pay some 22 us each.
- The other 126 pay about 0.6 us. They are the last four of the table and `ares_q4_indexer_commit`,
  `ares_q4_hand_over`, `ares_q4_read_write`, `ares_q4_ngram_decode` and `ares_q4_ngram_commit`. A pause in
  front of one of them belongs to the kernel before it.
- `ares_draft_put`, `ares_sample_top` and `ares_gather_rows` run behind the last router of a step, where
  nothing waits any more, and pay nothing.

Not explained: why those nine are spared (their grid, workgroup, LDS and registers do not set them apart),
when a launch pays in its own time too, and why `ares_delta_commit_f32_d128`, which runs at the start of a
step and outside this window, pays so seldom. Nobody pays while no stream waits in queue 3.

**Measured with the change** (2026-12-28, the same tester's RX 9070 XT, 850eca48, the same model). Four
servers, each started afresh, three requests each. The decode lines of the step profile, of steps with 3 to
4.5 rows:

| | lines | one step every, ms: least, middle, most | waits a step for an event still to come |
| --- | ---: | --- | ---: |
| one stream, `ARES_TEST_HIP_AHEAD=1` | 20 | 9.56, 10.54, 11.61 | 0.4 to 1.9 |
| the same with `ARES_TEST_HIP_SIDE_STREAMS=1`, the old way | 21 | 11.08, 11.58, 18.01 | 23.9 to 26.2 |
| the first again | 23 | 9.47, 10.72, 12.06 | 0.4 to 1.8 |
| one stream, no switch | 20 | 9.59, 10.82, 12.52 | 0.4 to 1.3 |

- With one stream no line is above 16 ms. The old way had three in a row at 17.7 to 18.0 ms, about 192 steps
  right after the first prompt.
- The old way also paid in the last, short step of that prompt: 25.2 ms for 20 rows against 17.2 to 18.3.
- `ARES_TEST_HIP_AHEAD` stays a test switch: 10.54 and 10.72 ms with it against 10.82 without is within what the
  two runs with it differ by, and their spread.
- The slow part of the old way was short here (3.4 s), so the whole answers took about as long on all four.
  In the runs before it lasted from seconds to minutes.

What was changed for it is in [hip.md](../architecture/hip.md#two-speeds-of-a-step).

## HIP against Vulkan with several agents

2026-12-28, the same tester's RX 9070 XT, `dev/0.2` at b276e408 built for gfx1201, nothing else on the card.
Four servers in turn (HIP, Vulkan, Vulkan, HIP), `--parallel 4`, each with the same three pieces of work of
`tools/agent-load.py`: one agent of four turns; one of two turns with 100 000 characters of tool output (prompts of
34 700 and 25 800 new tokens); four agents of four turns. The 35B in UD-Q4_K_XL with `--context 131072 --ram 20G
--drafters mtp`, a Qwen3.8-27B in IQ3_XXS with `--context 65536 --drafters none`. Two runs each:

| | 35B, HIP | 35B, Vulkan | 27B, HIP | 27B, Vulkan |
| --- | ---: | ---: | ---: | ---: |
| Four agents, turns a minute | 24.70, 26.61 | 16.38, 16.88 | 12.22, 12.23 | 7.56, 7.58 |
| Four agents, median first token, s | 2.21, 1.85 | 4.59, 4.51 | 9.12, 7.90 | 17.07, 17.21 |
| Long prompts, median first token, s | 12.85, 12.84 | 16.91, 16.91 | 41.42, 41.58 | 129.40, 129.94 |
| One agent, turns a minute | 15.04, 15.58 | 10.38, 11.17 | 7.22, 7.17 | 5.09, 5.09 |
| One reply alone, tokens/s | 86.7, 99.5 | 66.1, 91.8 | 34.2, 34.1 | 40.6, 40.6 |

- The two runs of a backend differ by up to 8 % in turns a minute and up to 19 % in the median first token; the
  backends by 1.3 to 3.1 times in all but the last line.
- **The 27B's long prompt is about kernels, not host memory**: its K and V lie in VRAM on both sides. A step of 512
  rows took 435 ms through HIP at the load and 691 through Vulkan, and later in the run single launches of Vulkan's
  attention (`attn_item_d256_v16`) took up to 156 ms.
- **One reply of the 27B is slower through HIP**, by 16 %: 29.6 ms a step against 25.0, with about 1 250 launches in
  each; and so is one that no other prompt delays among four agents, 21.3 and 25.2 tokens/s against 34.3 and 34.2
  (over 6 to 19 s of replies). The turns count more: HIP is the default all the same.
- **The generic code of RDNA 4**, which a build without `ARES_HIP_ARCHS` has, is no slower: with four agents the 35B
  did 27.46 turns a minute (one run), with one agent 15.47, and its long prompts took 12.76 s. `mmvq`, `prefill`,
  `attention` and `expert_rows` of ares-cuda passed on it, 46 tests.
- **Launches are not where it goes.** With `ARES_TEST_HIP_GRAPHS=1`, which had won 7 to 10 % on the 0.8B, the same reply
  ran at 34.7 tokens/s and a step took 29.1 ms; the other lines did not move. By the load's probe the weight products
  take 21.0 ms of a step, so about 8 ms are everything else: attention, norms, the recurrent layers.
