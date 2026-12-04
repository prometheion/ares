# Ares: the order of work (all open issues)

For both coordinating accounts. Written 2026-11-30 evening from all 76 open issues (triage with
sizes, blockers and files in `/var/tmp/ares-triage2/triage.json`) and the owner's decisions. The
issues stay the place for what is open; this file only says **in which order** and **what can run
side by side**. Update it when a wave ends or the owner reorders; strike what is merged.

## How waves work (the owner's rules)

- Implementation waves and test waves alternate; a test wave before every production deploy; a new
  implementation wave only when the test-pass issue is done or below about ten items.
- Implementation in the mode "implement now, test later": host tests plus one short GPU correctness
  check per path, the rest into `testing-owed.md`. New speed paths merge only if chosen by a
  measurement at load or kept off the default path.
- One review and one fix round per piece. Model and effort by difficulty.
- **Lanes per wave:** at most **2 agents that time on the local cards** (quiet lock exclusive),
  **1 on the test machine**, and up to **3 host-heavy builders** (build slots). Agents in one wave
  never share files: the "Files" column decides what runs side by side.
- Merges need the owner's word (he OKs in batches).

## Now (2026-12-03 night)

main is 0cf6f166. Merged since 2026-11-30: #128 results table, #130 (#122 `kv = q8` on a layer split), #131
Vulkan division and subgroup widths (AMD confirmed), #136 (#135 Flash-Next pass stall), #137 (#132 a request
without `model`), #117 prompt attention tiles (lever 5; lever 3 left out), #151 (#124, #125 models and drafters
by name, `ares setup`), #154 (the 27B's weights stay in VRAM on AMD: 2.7 -> 20 tok/s on the RX 9070 XT). Test
wave 1 (#119) is reported; its findings are #138-#149. Production still runs the old build.

**Test pass 2 (#152) reported 2026-12-03** (comment on the issue): all items done except those that need other machines; new findings #157-#164 are placed in the waves below. **Wave A merged 2026-12-04 (main 91fd66c8):** #175 (#70/#71), #176 (#165, stacked on #175), #177 (#73 #76 #147 #158), #178 (#140 #101 #78 #81), #179 (#157 #68 #72), #180 (#133 #138), #181 (#134 step profile). All seven merged together pass the host checks (2422 tests). Follow-ups #166-#174. Production runs cd4056fb since 2026-12-03.

**Top priority (the owner, 2026-12-04): Qwen4-35B-A3B support** (released 2026-12-03, `qwen4exp` at smaller sizes than Flash-Next, an engram table, MTP built in). Running: workflow wf_86739013-86a, agent `qwen4`, brief `/var/tmp/ares-qwen4/brief.md`, branch `model/qwen4-35b`. Test pass 3 waits behind it.

**Next, in this order:**
1. ~~**Blackwell (#25)**~~ merged as #156 (2026-12-02); the rest of #25 (two cards of two generations, x8, FP4/FP8, Basalt) later. Was: moved to the front (the owner, 2026-12-02):** the test machine now has an RTX 5060 Ti
   (sm_120, 16 GB) instead of the RTX 4060 Ti, and without sm_120 as a tested class it is of little use. Make
   sm_120 a tested class: every CUDA kernel family built and checked on it (the CUDA reference, all GPU suites),
   the measured choices (expert kernels, layouts, attention) on it, and the self-check passing there. The card
   still sits on the wrong PCIe slot (gen 4 x16 reported); the owner fixes that later: note the link in every
   measurement.
2. ~~The production deploy~~ done 2026-12-03 (cd4056fb).
3. ~~Wave A with A2's #133/#134 beside it~~ merged 2026-12-04 (#175-#181).
4. **Test pass 3** (next, by the cadence): the GPU testing owed of #175-#181 (issues labelled `needs: gpu test`), #163's longer Flash-Next prompt A/B, the testers' self-check on main (AMD with `--step-profile`, Intel), then a production deploy with the owner's OK.
5. Then wave B (drafting on Flash-Next).

## Wave A: bugs that make measurements unreliable (implementation, next)

Fix these before the speed work: several of them skew every Flash-Next number.

| Lane | Issues | Why first | Files |
| --- | --- | --- | --- |
| A1 | **#70** step prices measured before the tiers fill, **#71** the store brings a step's experts whatever a loan holds; then **#165** two prompts read at once (37 against 700-1300 tok/s, the 4080 tester) | #70 is why drafts are mispriced on Flash-Next (feeds wave B) | crates/runtime conductor/measure, expert_store |
| A2 | **#73** runs that should give the same bits do not, **#76** float experts beyond f16 not caught, **#147** the expert-kernel probe chooses differently between loads, **#158** a test bound at near ties | A/Bs need equal bits | crates/model qwen4exp session/load, crates/cuda many-row kernels |
| A3 | **#78** checkpoint places vs chunks, **#81** the end state never reaches the drive, **#101** the 27B prefix test, **#140** a sequence takes the cached page for its own prefix | prompt-cache correctness | crates/runtime cache, ssd pump |
| A4 (test machine) | **#68** Flash-Next stop takes 35 s and keeps memory, **#157** an unload returns with VRAM held (router refuses the next model), **#72** MTP chains after a pass | need repro on a real setup | qwen4exp device, server stop path |
| later, watch only | #2 deadlock | closed by the owner after a quiet production period | – |

## Wave B: drafting on Flash-Next (the owner's priority)

| Lane | Issues | What | Depends on |
| --- | --- | --- | --- |
| B1 | **#17** "a window's price by what its rows read" | price a draft window by the misses its rows are expected to cause, so drafts are left out where they lose (the 4080 tester: 0-38 %, a loss on IQ3_XXS at 24 GB) | #70 (wave A) |
| B2 | **#21** read ahead the experts of drafted rows, **#93 item 5** token table on the drafts | the main gain: the verify window's extra experts arrive while the step before runs | #124 (small drafters) helps; B1 for the policy |
| B4 | **#164** the drafter choice at first load decides within noise (with B1's pricing) | | – |
| B3 | **#22** DFlash2 on a layer split, **#74** DFlash rows on the device, **#75** draft row across a tile's leaving point | DFlash on Flash-Next | – |

## Wave C: SSD streaming (the owner's goal: a slow drive is not the user's problem; level with Strata at much less RAM)

Measure in **bytes read per token**, the drive's use and the tiers' hit rate; a drive held to
2.4 GB/s (cgroup) on the test machine reproduces the 4080 tester.

| Lane | Issues | What |
| --- | --- | --- |
| C1 | **#16** one read per expert (a repacked file: owner decision on the format), **#13** the miss path, including **AVX-512 VNNI CPU kernels** (none yet; AVX2 and AVX-VNNI only) | fewer, larger reads; CPU jobs and uploads |
| C2 | **#93** prefetch under the drive's budget (items 1 and 3 now; the learned predictor later) | reading ahead in the drive's spare time |
| C3 | **#94** stand-in experts (opt-in `--expert-prune`), **#28** pruning table and wide steps | for reads that would hold a step |
| C4 | **#161** a checkpoint at the end of a prompt (agent turn asked again: 5.4 s against Strata's 0.7 s), **#77**, **#80**, **#19** (mechanical levers), **#29**, **#30** | prompt cache with little RAM; unload not waiting for the drive; one limit per directory |

## Wave D: the 27B's gaps and the kernels

| Lane | Issues | What |
| --- | --- | --- |
| D1 | **#18** (lever 4: i-quants in the device layout; the 4080 gaps: plain decode ~7 % behind llama.cpp, the prompt step size chosen per device) | kernels and weight types |
| D2 | **#15**, **#14** (after #117: lever 3 was left out; lever 5 merged), **#150** the models plan with the measured occupancy | attention and few-row steps |
| D3 | **#27** experts with gate and up in two types, **#57** paths still fixed instead of measured | expert kernels |
| D4 | **#20** image input levers | tower kernels |

## Wave A2: AMD and Intel on Vulkan, from the testers (2026-12-01; runs beside wave A, other files)

The first runs on non-NVIDIA cards (an RX 9070 XT and an Intel iGPU, through `ares --self-check`)
found bugs that make Vulkan unusable there. Order:

| Step | Issues | What | Files |
| --- | --- | --- | --- |
| 1 | ~~**#131**~~ merged 2026-12-01 (033dec00); owed: RTX A/B of the division, Intel rerun | a division without `fma` and required subgroup widths: the "quantized activations differ" failure on both RADV and Intel. Merge after the testers' self-check on its branch and an RTX A/B of the new division | crates/vulkan shaders |
| 2 | **#133** | the self-check's own load plans only 9.9 of 15.8 GiB on the RX 9070 XT (the server loads the same file) | the Vulkan device budget and the planner |
| 3 | **#134** | the 27B decodes at 3-5 tok/s and reads at ~190 tok/s on the RX 9070 XT (bound near 60): first rerun after step 1 (correctness: draft acceptance was 0.17), then the tester's load log (subgroup, cooperative matrix, what each pipeline requires), then profiling on that card: wave64, WMMA shapes, shared memory | crates/vulkan kernels |
| beside | **#129** (rest: the iGPU in the verdict, the correctness row's backend), **#138** | the self-check's own findings; #151 did the search, the 0.8B and the MTP file | crates/server selfcheck |
| beside | **#143**, **#144**, **#145**, **#146**, **#148** | from test wave 1: the Vulkan warm-up's price table, slow phases on NVIDIA, MTP drafts on Vulkan, `--state f16` 6-9x slower since #116, `vk_layer_bench` panic; **#162** the int8 quantizers after #131 (low) | crates/vulkan |

## Wave E: Vulkan to parity (#42)

**Vulkan's targets (the owner, 2026-12-02):** AMD, Intel and older NVIDIA. Tested NVIDIA classes run CUDA, so a cost to Vulkan on them is acceptable when AMD or Intel need a change and there is no other way; the RTX cards stay the stand-in for old NVIDIA's correctness. Measure and tune on the testers' RX 9070 XT and Intel GPUs first.

Order: Flash-Next on Vulkan (expert kernels, tiers, router) -> several Vulkan cards (tensor and
layer split) -> image tower -> DFlash -> `--vram` on Vulkan -> tuning (#47's sweep). The testers'
RX 9070 XT and Intel GPUs confirm through `ares --self-check`. Blackwell (#25) moved to the front (see "Now").

## Wave F: server and features

| Lane | Issues |
| --- | --- |
| F1 | **#111** follow-up (budget sweep), **#139** a qwen3vl bound, **#149** api.md notes, **#159** setup's download lines, **#160** the self-check's hint for a missing model |
| F1b | **#141** grammar masks of counted repeats, **#142** a required tool call while thinking runs without MTP |
| F2 | **#34** Responses API (stored responses in the prompt cache, WebSocket), **#40** PDF (lopdf), **#38** keys and roles (no TLS) |
| F3 | **#120** two models at once, **#35** a load's plan without loading |
| F4 | **#24** (rest: drafters on a second card, the 32 GB goal), **#23** draft model as a drafter, **#58** draft vocabularies |
| F5 | **#86** prompt progress, **#31** priorities, **#53** preset templates (after the options settle) |
| F6 | Jev mode: **#82**, **#83**, **#85** (#84 needs the owner's files) |

## Wave G: cleanup and toolchain

**#87** Rust 1.100, **#48** ares-cuda, **#49** ares-runtime, **#50** ares-model, **#47** Vulkan
(the sweep needs timing). Best as one wave when few branches are open (they touch many files).

## Test waves

- **Test wave 1 = #119:** reported 2026-12-02 (comment on the issue); close it once its owed items are moved to test pass 2.
- **Test pass 2 = #152 (reported 2026-12-03; owed: #130 on 2x3060, #126 on two equal cards, #131 Intel; #163 a longer Flash-Next prompt A/B for the next pass):** the owed items of #117, #121, #123, #126, #130, #131 (RTX A/B of the division, Intel rerun), #136 (stress after its review round), #137 (`real_webui`) and #151 (a setup from nothing on the test machine, Flash-Next and Vulkan in setup, load and unload times), plus the testers' `--self-check quick` on main.
- After each implementation wave: a test-pass issue that collects the wave's `testing-owed.md`
  items, the testers' self-check reruns, and the measurement issues where they fit: **#10**
  (Flash-Next against Strata and Strata-HotRod, at the 4080 tester's RAM levels on a throttled drive), **#11** (several sequences, K and V, two cards), **#12** (the 27B
  against the fork).
- Production deploy after a test wave, with the owner's OK.

## Later or after the release

- #41 Inkling 2 Mini (after the 27B and Flash-Next are at least as fast as the fork and Strata).
- #43 K and V reuse after an edit, #44 adapters per task, #45 LoRA (upper layers only), #46 audio,
  video and Gemma 4.
- Set aside by the owner: #37 container image, #39 remote image URLs.
- The big swarm review when the engine is release-ready.
