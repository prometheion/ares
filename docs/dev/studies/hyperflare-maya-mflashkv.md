# What Ares can take from Hyperflare, Project Maya and MFlashKV

Three engines were read on 2026-12-15 for levers Ares does not have yet. Nothing from them was built
or run: this describes their source and their own measurements, not behaviour seen here. Every
lever below was checked against Ares at `ee121af9` (main of that day), by its code and its
documents, and against the licence rule in [`AGENTS.md`](../../../AGENTS.md). This study is not
kept current. Paths are relative to the engine's repository the lever comes from, unless they
start with `crates/`.

| Engine | Repository and commit | Licence |
| --- | --- | --- |
| Hyperflare | NVIDIA/hyperflare-inference, `c9c0c364` (2026-12-14) | Apache-2.0; one vendored, unmodified crate (`third_party/rust/option-ext-0.2.0`) is MPL-2.0, and nothing below touches it |
| Project Maya | mw00/project-maya, `58ad9406` (v1.2.16, 2026-12-13) | MIT, except its Qwen4 engine (below) |
| MFlashKV | MiniMax-AI/MFlashKV, `5d61ab9d` (2026-12-14), with its paper | MIT |

## Licences

- **Hyperflare.** Every file a lever names carries `SPDX-License-Identifier: Apache-2.0` in its
  header; this was checked file by file. Code may be taken, with a header naming repository, file
  and commit, and an entry in `THIRD-PARTY-NOTICES`.
- **Project Maya.** Its `LICENSES.md` puts the Qwen4 engine under the Project Maya Attribution
  License 1.0. From these paths Ares takes **ideas only, never code**: `src/qwen4moe/`,
  `tests/qwen4moe/`, `tools/qwen4/`, `docs/qwen4moe/`, `tools/qwen4moe_*.py`,
  `tools/test_qwen4moe_*.py` and `cmake/qwen4moe.cmake`. `docs/QWEN4.md` and
  `docs/QWEN4MOE_PLAN.md` lie outside those paths but describe the same engine, so they are
  treated as ideas only too. Everything else is MIT: the DeepSeek engine (`src/ds4/`),
  `src/core/`, `src/kernels/`, `serve/`, `data/` and the other tools.
- **MFlashKV.** MIT. Most of what is worth taking is in the paper, not the code.

Each lever below says which applies.

## What the three engines are

- **Hyperflare.** Helios, about 386k lines of Rust, is a server that replays CUDA graphs
  captured offline: it owns scheduling, the prefix cache, K/V pages, host tiers and transfers,
  and the model math is opaque to it. Ignition does the Python preparation (tuning and capture),
  and Selene stores prefix checkpoints in host memory and on disk with a lossless codec. The
  model recipes, the MoE expert kernels and the b12x attention kernels for SM120/SM121 are in
  other repositories (`local-inference-lab/hyperflare-recipes` and the b12x fork of FlashInfer),
  so kernels appear here only as runtime contracts. A QSA qualification script
  (`scripts/qualify_qsa_fixed_partitions.py`) shows they run Qwen4Exp's sparse attention with
  fixed split counts, checked bit for bit across batch sizes. That bears on #82, but the kernels
  are in b12x, whose licence was not checked, so it is not a lever here.
- **Project Maya.** One engine per model (GLM, DeepSeek-V4.1-Flash, MiniMax, Qwen4-35B-A3B and
  others), in C++ with CUDA, HIP and SYCL, behind a Python server. Experts live in VRAM, RAM and
  on the SSD and move by heat. The Qwen4 engine answers one request at a time; the DeepSeek and
  GLM engines take up to 8, so the ideas about several requests come from those.
- **MFlashKV.** About 4.8k lines: an exact LRU on the GPU (PureLRU), an NVMe I/O engine the GPU
  drives (Hopper or newer, with a kernel module that takes the controller away from Linux), and
  a weighted-round-robin setup for NVMe queues. Its paper describes how MiniMax-M4 keeps sparse
  attention's K and V on SSDs: FP8 blocks of 16 tokens that fill one 4 KiB page, a trained
  2-layer lookahead, one LRU pool per GPU across layers and requests, a warm-up from the
  prompt's last rows, and an issue/finish split of the reads inside the CUDA graph.

## What Ares already has

These were found in all three and are not levers:

- Exact anchors at message boundaries, tails and end-state checkpoints
  ([`sequence-state.md`](../architecture/sequence-state.md)).
- The RAM and SSD levels of the prompt cache, direct I/O with io_uring, demand and prefetch
  classes, mirrored model files, a page store named by content whose writes give way to prompts
  ([`prompt-cache.md`](../architecture/prompt-cache.md)).
- Acceptance per draft position, drafting chosen by tokens per ms, chains cut by the drafter's
  own probability ([`speculation.md`](../architecture/speculation.md)); thinking without the
  grammar mask while drafting is planned (#142).
- The n-gram table's rows asked as soon as the token is known, read sorted by offset with
  touching blocks merged, behind a row cache (`crates/io/src/rows.rs`), and since #335 a long
  prompt's next pass's rows read while a pass computes.
- llguidance for grammars.
- Far K/V pages in page-locked RAM read in place, VRAM copies of the far blocks with Strata's
  clock (#318), the indexer's keys in VRAM, experts read in place from RAM.
- Maya's expert-tier machinery: a heat profile with a promotion margin, loans of slots from miss
  to miss, slots moved between layers by value, the CPU-or-link split by measured cost, experts
  read ahead by the next layers' routers, long prompts read layer by layer on lent VRAM, pruning
  ([`experts.md`](../architecture/experts.md),
  [`flash-next-prompts.md`](../architecture/flash-next-prompts.md)).
- Layouts and prices measured at load.

## The levers, ranked

Ranked by expected gain for Ares's machines, measured gains first; effort breaks ties.

| # | Lever | From | Issue | Expected gain | Effort |
| ---: | --- | --- | --- | --- | --- |
| 1 | [Lent VRAM experts copied to RAM first](#1-lent-vram-experts-copied-to-page-locked-ram-before-a-prompt-overwrites-them) | Maya (MIT) | #248 | 13.1 of 16.8 s of a 32K prompt waited for misses | small-medium |
| 2 | [Idle conversations give up their VRAM pages](#2-idle-conversations-demote-their-vram-pages-and-a-hit-that-will-decode-promotes-its-chain) | Hyperflare | #245 | 10-30 % of decode after a long prompt | medium |
| 3 | [Cost-aware retention (GDSF)](#3-cost-aware-retention-of-prompt-cache-pages-and-checkpoints-gdsf) | Hyperflare | #332 | no 71-85 s replays after a side request | small-medium |
| 4 | [DeepSeek-V4.1 port base](#4-deepseek-v41-flash-port-base) | Maya (MIT) | #320 | unblocks #320 | large |
| 5 | [DSpark drafter](#5-the-dspark-drafter-for-deepseek-v41) | Maya (MIT) | #320 | +24 % decode (Maya) | medium-large |
| 6 | [n-gram rows in RAM as an elastic tier](#6-the-35bs-n-gram-rows-in-ram-as-an-elastic-tier) | Maya (idea; row cache MIT) | new | 640 ms of a 2.46 s 4K prompt; 2.2 ms a decode step at 32K | small-medium |
| 7 | [One pick, one 4 KiB read](#7-one-pick-one-4-kib-read-a-block-major-page-aligned-kv-layout-on-the-drive) | MFlashKV | #210 | 5 drive commands a pick become 1 | medium |
| 8 | [Reads the device posts, served by a host worker](#8-reads-the-device-posts-served-by-a-host-worker-so-drive-misses-keep-the-graph) | Hyperflare, MFlashKV | #219, #210 | drive misses no longer break the step's graph | large |
| 9 | [One pool of far-block copies for all layers](#9-one-pool-of-far-block-copies-shared-by-all-attention-layers) | MFlashKV | #333 | busiest layer reads 30 % fewer blocks (paper) | medium |
| 10 | [Two groups of sequences in flight on a layer split](#10-decode-of-two-sequence-groups-pipelined-on-a-layer-split) | Maya (MIT) | new | +35-44 % at 6-7 requests on 2 cards (Maya) | high |
| 11 | [Later layers skip early tokens of long prompts](#11-long-prompts-without-the-later-layers-work-on-early-tokens-when-kv-is-shared) | Maya (MIT) | #320 | about half the layer compute of long prompts | medium, after #320 |
| 12 | [Warm the far copies from the prompt's last rows](#12-warm-the-far-copies-and-later-the-ram-tier-from-the-picks-of-the-prompts-last-rows) | MFlashKV | #210 | a few ms a turn now; large with SSD K/V | small |
| 13 | [Several prompts in one mixture pass: the cohort](#13-several-prompts-in-one-prefill-pass-the-cohort-choice-and-a-moe-measurement) | Hyperflare | #172 | burst TTFT bounded by one pass | small + #172 |
| 14 | [CPU workers spread over L3 groups](#14-cpu-expert-workers-a-measured-count-spread-over-l3-groups) | Maya (MIT) | #209 | +9.8 % decode on an EPYC (Maya) | small |
| 15 | [Indexer-key pages not yet reached lent to experts](#15-indexer-key-pages-the-context-has-not-reached-lent-to-the-expert-tier) | Maya (ideas only) | #211 | 10-12 % more VRAM slots at short contexts | medium |
| 16 | [A shipped starting profile](#16-a-shipped-starting-expert-profile-mayas-evidence-and-weighting) | Maya (MIT) | #282 | first-response VRAM hits 42 to 75 % (Maya) | small |
| 17 | [Lossless codec for recurrent-state checkpoints](#17-a-lossless-codec-for-recurrent-state-checkpoints) | Hyperflare | #210 | unmeasured; 1.3-2x plausible | medium |
| 18 | [Drive writes bounded and below every read](#18-drive-writes-bounded-and-below-every-read) | MFlashKV | #210 | no write stalls in decode | medium |
| 19 | [AVX-512 CPU expert kernels, written Q5_K/Q6_K downs](#19-avx-512-cpu-expert-kernels-and-written-q5_k-and-q6_k-downs) | Maya (MIT; Q6_K ideas only) | new | the CPU share of misses | medium |
| 20 | [A full prompt hit runs only the head](#20-a-full-prompt-hit-runs-only-the-head) | Hyperflare | #161 | one row through all layers per repeated prompt | small-medium |
| 21 | [Two frames in flight](#21-two-frames-in-flight-step-n1-queued-while-step-n-runs) | Hyperflare | new | the host gap per step | large |
| 22 | [Draft, verify and commit in one device program](#22-draft-verify-and-commit-as-one-device-program) | Hyperflare | new | one host round trip per drafted round | medium-large |
| 23 | [Checkpoint spacing from a work budget](#23-checkpoint-spacing-from-a-measured-work-budget) | Hyperflare | new | fewer replayed rows, bounded cost | medium |
| 24 | [Checkpoints parked on free K/V pages in VRAM](#24-checkpoints-parked-on-free-kv-pages-in-vram) | Hyperflare | #211 | restore by a device copy, not 30-60 ms of PCIe | large |
| 25 | [Draft-head vocabulary adapted per sequence](#25-a-draft-head-vocabulary-adapted-per-sequence) | Maya (ideas only) | new | cheaper links, no English bias | small |
| 26 | [Bit-plane output head for greedy picks](#26-a-bit-plane-output-head-with-a-bounded-greedy-argmax) | Maya (ideas only) | new | half the head's bytes per greedy pick | medium-high |
| 27 | [n-gram rows read in zones across gaps](#27-n-gram-rows-read-in-zones-across-gaps) | Maya (MIT) | #304 | the first pass's row waits on long prompts | small |
| 28 | [Sleep and wake that keep graphs and prices](#28-sleep-and-wake-that-keep-graphs-measured-layouts-and-prices) | Hyperflare | new | reload in seconds without remeasuring | large |
| 29 | [The K/V store striped over drives](#29-the-kv-store-striped-over-drives) | MFlashKV | #210 | near-linear IOPS with 2+ drives | medium |
| 30 | [Whole-token check of the RAM/CPU split](#30-a-whole-token-check-of-the-ram-read-and-cpu-split) | Maya (MIT) | new | avoids a silent loss; size unknown | small |
| 31 | [Routing biased toward resident experts (opt-in)](#31-routing-biased-toward-resident-experts-as-an-opt-in-dial) | Maya (MIT) | #94 | VRAM picks 70 to 81 % for +0.0047 KLD | small |
| 32 | [Prompt preparation by increment](#32-prompt-preparation-by-increment) | Maya (MIT) | new | measure first | small-medium |
| 33 | [An early-pick prefetch hint for SSD K/V](#33-an-early-pick-prefetch-hint-for-ssd-kv-measure-first) | MFlashKV | #210 | doubtful; measure first | small to measure |
| 34 | [Acceptance learned from probabilities](#34-acceptance-learned-from-probabilities-not-01-outcomes) | Hyperflare | new | faster settling at temperature > 0 | small |

### 1. Lent VRAM experts copied to page-locked RAM before a prompt overwrites them

*Maya, MIT. #248 (also #194).*

- **What.** Before a prompt's scratch overwrites expert slots, Maya copies each lent expert from
  the GPU into a pinned RAM copy, and the hand-back copies it back from there. The prompt path
  never touches the drive.
- **Where.** `src/ds4/ds4_model.cu:990`, `:2313`, `:7001`; the option `DS4_LENT_RAM_GB` in
  Maya's `SETTINGS.md` (lines 1143-1170).
- **Ares today.** A loan takes the last slots of the pools (`ExpertStore::lend_pieces`); what they
  held is evicted as usual, and promotions refill them after the loan only if the RAM tier holds
  those experts. Copies of VRAM experts come last in the RAM tier's plan, so they are often read
  from the drive again. #248 measured it on the 5060 Ti: 13.1 of the 16.8 s a 32K prompt's
  layers took were waits for misses, and 1.8-5.4 GB were read from the drive per prompt, with
  RAM room for every expert.
- **Gain.** A device-to-host copy of a few GiB takes about 0.1-0.3 s; the drive re-reads go away.
- **Effort.** Small to medium: a copy-down step when lending, and RAM slots for it reserved under
  `--ram`.

### 2. Idle conversations demote their VRAM pages, and a hit that will decode promotes its chain

*Hyperflare, Apache-2.0. #245.*

- **What.** Page ids `[0, device_pages)` are VRAM, the rest are backed by host memory. Running
  requests take the lowest free ids. When no step runs and an admission is feasible, idle,
  unpinned checkpoints are ranked bottom-up: recency and reuse pass up to ancestors, children go
  before parents, and the incoming hit's ancestor chain is left out. Their VRAM pages are copied
  in one batch into free host pages and renumbered in the index. A prefix hit that will decode at
  least 8 tokens first moves its host pages back to VRAM; short replies read the host pages in
  place.
- **Where.** `helios/src/cache.rs:804` (`demotion_key`), `:827`
  (`demotable_device_checkpoints_excluding`), `:880` (`promotable_host_checkpoint`), `:913`
  (`remap_tail_pages`); `helios/src/scheduler.rs:1937` (`begin_device_demotion_batch_excluding`),
  `:2010` (`commit_device_demotion_batch`), `:74` (`MIN_PROMOTE_DECODE_TOKENS`);
  `helios/src/execution/ranks.rs:371` (`migrate_kv_pages`); `docs/scheduling-runtime-design.md`,
  lines 510-547.
- **Built 2026-12-25** (`conductor/near.rs`), by a pace that follows from the measured price in place
  of the 8 tokens, and as a change of places that needs no more RAM. What follows is as it was
  before.
- **Ares today.** Near pages are the first page numbers, and idle conversations in the prompt
  cache keep them. Nothing renumbers a page (`crates/state` has no demotion or remap). #246 keeps
  the far pages of the conversation used last above the expert tier, which is a different
  question. #245 measured on the 5060 Ti: 1k decode 54.8 to 49.5 tok/s and a next turn 71.2 to
  49.1 tok/s once idle history passed the near pool.
- **Gain.** #245's loss back. The running sequence's K/V is read every step; the idle
  conversation's is read by nobody. The copies run only between steps, so decode is never
  stalled.
- **Effort.** Medium: renumbering in `PrefixIndex` (the analogue of `remap_tail_pages`), a
  demotion pass at admission, promotion of the hit's chain, and the subtree ranking. Ares has
  both pools and page copies.

### 3. Cost-aware retention of prompt-cache pages and checkpoints (GDSF)

*Hyperflare, Apache-2.0. #332.*

- **What.** An entry's priority is a monotonic clock plus reuse multiplier times miss cost per
  VRAM page freed; the lowest goes first. The miss cost is the measured prefill time of the span
  beyond the parent, or the host restore time when a host tier already holds it. A reuse hit
  gives 4x. A child inherits reuse only if its parent covers at least a third of the prefix, so
  one-shot requests behind a shared system prompt stay at 1x. Single-child interior nodes compact
  at priority 0. Retiring an entry advances the clock, which ages entries smoothly instead of
  dropping them off an LRU cliff.
- **Where.** `helios/src/cache.rs:413` (`miss_cost_ns`), `:424` (`freed_pages`), `:434`
  (`gdsf_priority`), `:70` (`REUSE_PRIORITY_MULTIPLIER`), `:628` (inherited reuse), `:977` and
  `:1076` (the clock); `docs/gpu-prefix-cache.md`, "Branching and lifetime".
- **Ares today.** `PrefixIndex::evict` takes the lowest class, then the least recently used
  chain end. The conversation kept above the expert tier is the one with the newest far page
  (`PrefixIndex::newest_chain`, #246), so a short side request displaces a long history (#332).
- **Gain.** A long history (Ares measured replays of 71 to 85 s after 121k tokens on the 35B,
  [`prompt-cache.md`](../architecture/prompt-cache.md)) outranks a title or tool check by
  measured cost per byte, without a special rule. Pages already on the drive give up RAM and VRAM
  first under the same formula.
- **Effort.** Small to medium: a priority function and a clock in `ares-state` and the RAM
  level, fed by the prices Ares already measures, and tests of the ranking.

### 4. DeepSeek-V4.1-Flash port base

*Maya, MIT. #320.*

- **What.** Maya runs unsloth's DeepSeek-V4.1-Flash GGUF and has what a port needs: the mapping
  from GGUF tensor names to checkpoint names and every `deepseek41.*` metadata key (compress
  ratios, K/V and index source layers, indexer, candidate blocks, hyper-connections, engram,
  DSpark), the kernels, and a torch reference to check against.
- **Where.** `tools/ds4/pack_gguf.py:139-230`; `src/ds4/ds4_kernels.cu:618`, `:695`
  (hyper-connection mix with Sinkhorn), `:1151` (sqrt-softplus biased router), `:1250`
  (compressor), `:1327`, `:1606` (indexer scores), `:1882-2019` (top-k), `:2131`, `:2359`,
  `:2565`, `:2804` (sparse attention), `:3301-3347` (engram); `src/ds4/ds4_model.cu:1-12` (the
  layer recipe); `tools/ds4/ref.py`, `ref_gguf.py`.
- **Ares today.** No DeepSeek architecture; only DSpark drafter keys are refused by name
  (`crates/model/src/dflash/config.rs`). #320 waits for "a GGUF must exist and its tensor names
  decide the loader".
- **Gain.** Removes that blocker and gives kernels to port nearly as they are, with an oracle.
  Maya runs revision 1017; #320 names 1214, so compare the configs first.
- **Effort.** Large (a new attention block, compressed K/V, FP4 experts), but with much less
  discovery.

### 5. The DSpark drafter for DeepSeek-V4.1

*Maya, MIT. #320.*

- **What.** DeepSeek's second drafter: DSpark blocks with their own 128 experts (3 a token), a
  Markov head over the vocabulary and per-draft confidences. The head runs only for rows the
  confidence cut can still keep.
- **Where.** `src/ds4/ds4_kernels.cu:3111-3300`; `src/ds4/ds4_markov_q8.hpp`;
  `tools/ds4/dspark_ref.py` (oracle); Maya's `SETTINGS.md`, lines 466-467 and 1919-1964.
- **Ares today.** Refuses DSpark drafters by name.
- **Gain.** Maya, every expert in VRAM: decode 80.2/80.8 to 98.6/101.9 tok/s (+24 %), acceptance
  91-94 % (`docs/DS4_CPU_LANE_ORDER.md:106`).
- **Effort.** Medium to large: a drafter kind of its own in the mixture pipeline.

### 6. The 35B's n-gram rows in RAM as an elastic tier

*Maya: the idea from its Qwen4 engine (ideas only); the row cache from `src/ds4/` (MIT). New
issue.*

- **What.** Maya reads the whole n-gram table into the page cache at start when it is at most a
  quarter of RAM, and its DeepSeek engine keeps fetched rows in a clock-evicted row cache. For
  Ares: n-gram rows held in RAM under `--ram` as an elastic user, after the expert tier and beside
  the prompt cache. The whole 11.5 GB IQ4_NL table where there is room, otherwise the rows by
  heat.
- **Where.** Ideas: `docs/qwen4moe/SWITCHES.md:31` (`MAYA_Q4_PLE_PREFAULT`),
  `src/qwen4moe/q4_dev_ple.cpp:332`. Code: `src/ds4/ds4_engram_io.hpp:43-70` (`EgRowCache`).
- **Ares today.** A 16 MiB row cache (`row_cache: 16 << 20` in
  `crates/model/src/mixture/options.rs`). #335 reads a long prompt's next pass's rows while a pass
  computes, so later passes now wait 18-40 ms instead of 2.1-3.5 s. The first pass still waits:
  about 640 ms of a 2,463 ms 4K prompt, 2.2 s of a 32K pass, and decode at 32K paid 2.2 ms a step
  for rows from the drive ([`qwen4-35b.md`](../experiments/qwen4-35b.md)).
- **Gain.** Those waits. Maya measured a cold table at 71 tok/s against 138 warm on its 7900 XTX.
- **Effort.** Small to medium.

### 7. One pick, one 4 KiB read: a block-major, page-aligned K/V layout on the drive

*MFlashKV, MIT (an idea from the paper). #210.*

- **What.** Store each layer section as its 32 blocks of 4 cells, each in the VRAM copies' order
  `[head][4 K rows][4 V rows]`, padded to 4 KiB. Use the same unit for the drive, a future RAM
  block cache and the VRAM copies, so one miss is one read and one slot.
- **Where.** The paper, section 5.4, "One Selected Block, One SSD Read";
  `include/mflashkv/batch.hpp:60` (`kBlockBytes = 4096`).
- **Ares today.** The converted entry stores each head's K rows, then its V rows
  (`crates/cuda/kernels/attn_layout.cuh`), and the page-store record holds the same. For the 35B
  with q8 (D=256, 2 heads) one picked block is 4 runs of 1,088 B about 35 KB apart: about 5 page
  reads (20 KiB) for 4,352 useful bytes. #210 assumes one 4 KB page a block. Even block-major, a
  q8 block is 4,352 B, 256 B over a page: it fits if q8's 128 B of f16 scales a block live in a
  RAM sidecar (about 3 % of the K/V bytes), or if the drive holds q7 (3,840 B). q4 and q5 fit as
  they are.
- **Gain.** About 5 NVMe commands a pick become 1, and 4-5x the needed bytes become 1x. #210's
  estimate (about 5,000 picks a token, 200k IOPS at 40 tok/s before RAM hits) would otherwise
  need about 1M IOPS, more than a consumer drive gives through the host. The paper measured 2 KiB
  and 4 KiB reads as nearly the same time, so the page is the unit to fill.
- **Effort.** Medium: a new record format (the fingerprint changes; Ares keeps no compatibility),
  a gather and scatter on write and page-in, and the scale sidecar.

### 8. Reads the device posts, served by a host worker, so drive misses keep the graph

*Hyperflare, Apache-2.0 (the ring); MFlashKV, MIT (the issue/finish timing). #219 for experts,
#210 for K and V.*

- **What.** Kernels inside a captured graph write fixed-size transfer commands into a ring in
  mapped host memory and ring a doorbell. A host worker that is not the step loop serves them with
  `O_DIRECT` io_uring, a pinned bounce buffer and copy-engine streams. It writes a completion word
  per slot into device memory in stream order (`cuStreamWriteValue64`), and the consumer waits on
  it (Hyperflare spins in the kernel; MFlashKV's form, `cuStreamWaitValue32`, can be captured as
  a graph node). Hyperflare's commands carry a kind (disk to host, host to device, disk to
  device, device to host, cancel epoch) and a priority (demand, prefetch, warm). Epochs cancel
  stale prefetches without touching demand reads, and bit 63 of a completion word marks a fault,
  so device waiters never hang. MFlashKV adds the timing: issue a whole layer's misses early as
  one batch, finish just before the consuming layer.
- **Where.** Hyperflare: `helios/src/async_transfer/ring.rs:240-352` (`ControlHeader`,
  `TransferCommand`), `:469` (`validate_command`), `worker.rs`, `scheduler.rs`, `io_backend.rs`;
  `ignition/components/async_transfer/csrc/async_transfer_abi.h`; `helios/manifest.md:119-198`.
  MFlashKV: `src/cuda/batch_kernels.cu:80-159` (issue and finish); the paper, section 7.2, and
  its Table 1. MFlashKV's CUDA code itself drives the NVMe queues from the GPU and does not carry
  over.
- **Ares today.** No stream memory operations and no device-posted requests (grep finds neither).
  #219 reads RAM misses in place, but "misses from the SSD still need the host", and such a step
  would leave the graph. #219 measured 12-13 ms of host recording in a 15-16 ms step.
- **Gain.** The step stays one replayed graph even when experts, or later K and V, come from the
  drive. Batching amortises the drive's latency: in the paper 64 batched reads took 2.1x one read,
  while 16 serial reads took as long as a whole layer. The same ring can carry #93's prefetch and,
  with host-visible memory, #214's hand-off on Vulkan (a host-signalled timeline semaphore in
  place of the stream wait).
- **Effort.** Large: port the ring, its validation and the worker into `ares-io`, and write the
  device producer in the expert kernels. It depends on graphs for mixture decode (#219 part 2).

### 9. One pool of far-block copies shared by all attention layers

*MFlashKV, MIT. #333 (its term 2), #211.*

- **What.** One slot array per device part instead of one per layer. `slot_block` records the
  layer too, and one clock hand (or an LRU) serves every layer's resolve. Resolves run in layer
  order on one stream, so layer L's slots are free for L+1 once L's attention has run. Size it
  as one budget with room for one layer's worst case, the largest draft window's distinct picks.
- **Where.** The paper, sections 6.1-6.2 and Fig. 10; PureLRU in `lru/cuda/lru.cuh:245-571`
  (`access_batch`) and `:575-594` (`counted_access_kernel`, which takes its count from the
  device so graphs can replay it); the API in `include/mflashkv/lru/cuda.hpp:18-36`.
- **Ares today.** Each attention layer has its own copies' state
  (`crates/cuda/kernels/attn_far.cuh`, "the state of one layer's copies"), the same count on
  every layer (`worth::far_copies`). #333 measured windows of drafts short of slots in 75-98 % of
  resolves with 1,024 copies a layer.
- **Gain.** The paper, at equal capacity, against per-layer partitions: the busiest layer of a
  step reads 30 % fewer blocks (24 % from pooling across layers alone), the worst layer's hit
  goes from 85.2 to 89.3 %. Layers whose picks are stable lend to those whose picks move, at the
  same VRAM. Check the skew first with the per-layer `ares_far_block_*` counters.
- **Effort.** Medium if Ares extends its own clock resolve to a shared array. Porting PureLRU is
  more: it is a cooperative launch with grid sync and `__reduce_add_sync` (sm_80 and up, so
  Turing, #26, needs another way), and Vulkan needs a multi-dispatch form.

### 10. Decode of two sequence groups pipelined on a layer split

*Maya, MIT. New issue.*

- **What.** With 4 or more sequences decoding on a layer split, the rounds go as two groups in
  flight. One GPU computes one group's later layers while the other computes the other group's
  earlier layers, with host buffers per group.
- **Where.** Maya's `SETTINGS.md`, lines 762-781; `src/ds4/ds4_model.hpp:334`;
  `src/ds4/ds4_model.cu:26195-26335`; `src/ds4/ds4_main.cpp:2314`.
- **Ares today.** Prompt pieces of the dense 27B go in two groups
  ([`overview.md`](../architecture/overview.md)); decode rounds of a mixture split by layers do
  not.
- **Gain.** Maya, 2x RTX PRO 6000: 6 requests 226 to 304 tok/s, 7 requests 227 to 327 tok/s; the
  GPUs went from 46/53 % busy to 78/98 %.
- **Effort.** High: the conductor keeps two step records in flight.

### 11. Long prompts without the later layers' work on early tokens when K/V is shared

*Maya, MIT. #320.*

- **What.** In DeepSeek-V4.1, layers 20-39 see earlier tokens only through layer 20's compressed
  K/V and index keys, plus a 128-token window. So for a prompt of more than about 3.7K new tokens
  they need full work only on the last ~2.7K tokens: before that, layer 20 computes only what
  later layers read, and layers 21-39 do nothing. The answers are the same up to the order expert
  sums are added. In Ares it belongs in the pipeline, decided by the file's
  `kv_source_layer_ids`, not by the model's name.
- **Where.** Maya's `SETTINGS.md`, lines 1057-1070; `src/ds4/ds4_model.cu:1183` (`kYocoMin`),
  `:7119-7132`, `:20746`, `:22673-22840`.
- **Gain.** About half the layers' compute on long prompts; expert reads stay the same.
- **Effort.** Medium, once #320's layer exists.

### 12. Warm the far copies, and later the RAM tier, from the picks of the prompt's last rows

*MFlashKV, MIT (the paper; no code). #210 (also #211).*

- **What.** At the end of a prompt, run the existing resolve over the selection lists of the last
  min(new rows, 512) prompt rows, capped at the slots, so the first decode step finds its picks in
  VRAM. With K and V on the drive: when a prompt's K/V exceed RAM, keep in RAM the blocks those
  tail rows picked, not the newest pages. The paper keeps, for each block, the last tail token
  that picked it (`atomicMax`) and keeps the most recent.
- **Where.** The paper, section 6.3 and Fig. 11.
- **Ares today.** Prompt rows read far blocks in place, so the copies start cold each turn.
- **Gain.** Small today: copies save about 0.8 ms of attention a step at 124K-384K, and only the
  first steps of a turn are cold, so a few ms a turn. Large with K and V on the drive: the paper's
  step-1 hit is 74 % from a 64-row tail against 40-49 % from the newest K/V; the mean hit over a
  turn rises from 81.6 to 90.5 %, and decode's SSD reads fall 25 %. Agent turns are short, so the
  cold start is a large share of them.
- **Effort.** Small for the VRAM copies (the lists and the resolve exist); medium for the choice
  between RAM and the drive.

### 13. Several prompts in one prefill pass: the cohort choice, and a MoE measurement

*Hyperflare, Apache-2.0. #172.*

- **What.** Several short or warm-prefix prompts run in one prefill replay. The cohort comes from a
  pre-filter of prompts that can pair, then two greedy passes (by value, and by value per token)
  within the batch and token limits.
- **Where.** `helios/src/scheduler/policy.rs:2811` (`select_packed_prefill_cohort`);
  `docs/packed-prefill-design.md:9-35`.
- **Ares today.** A mixture pass holds one sequence; #172 measured 27 against 54 experts read from
  the file for two 512-row prompts in one pass against two.
- **Gain.** Their measurement on GB10 (SM121): a DeepSeek-V4.1-Flash MoE layer took 3.95 ms at 64
  rows and 7.63 ms at 1,024, so 16 prompts of 64 rows cost 8.3x less FFN time together than in
  turn. A burst of agent tool turns reads each expert once, and its time to first token is one
  pass instead of N.
- **Effort.** The cohort choice is small; the pass with several sequences is #172's own work
  (medium to large).

### 14. CPU expert workers: a measured count, spread over L3 groups

*Maya, MIT. #209.*

- **What.** On chiplet CPUs Maya orders its workers so every L3 group gets workers before any
  gets a third, and uses fewer workers than cores. Every core lowered the experts' own time but
  slowed whole decode through contention with the rest of the engine.
- **Where.** `docs/DS4_CPU_LANE_ORDER.md:1-110`; `src/ds4/ds4_model.cu:10507-10520`.
- **Ares today.** One worker on the first thread of every performance core and on every
  efficiency core, no L3 grouping (`Placement::for_machine`;
  [`experts.md`](../architecture/experts.md), "Where the CPU workers run").
- **Gain.** +9.8 % median decode on an EPYC 7452 with 8 L3 groups (5 of 6 A/B pairs; read
  bandwidth 95 to 113 GB/s). Desktop CPUs with one or two L3 groups gain less; the count measured
  at load applies to all.
- **Effort.** Small: the topology from sysfs, the count measured at load.

### 15. Indexer-key pages the context has not reached lent to the expert tier

*Maya, ideas only (its Qwen4 engine). #211.*

- **What.** VRAM that is idle most of the time is lent to experts and taken back before it is
  needed: in Maya, prompt scratch between prompts and K/V pages the context has not reached.
- **Where.** `docs/qwen4moe/SWITCHES.md:27` (`MAYA_Q4_GPU_EXPERT_LEND`);
  `src/qwen4moe/q4_dev_backend.cpp:4084-4120`.
- **Ares today.** The indexer's keys of every page of the planned context stay in VRAM from load,
  in one planned pool ([`flash-next.md`](../architecture/flash-next.md)). On the RTX 4070 at the
  default 385K context that is 1.25 GiB ([`qwen4-35b.md`](../experiments/qwen4-35b.md)).
- **Gain.** About 400 slots of 3 MiB against Ares's 3,440: roughly 10-12 % more VRAM slots while
  conversations are short. Decode gains where VRAM misses matter.
- **Effort.** Medium: the key pool in pieces like the slot pools (`DeviceRegion`), and an order
  of giving back (experts give way first, keys never wait).

### 16. A shipped starting expert profile: Maya's evidence and weighting

*Maya, MIT. #282.*

- **What.** Maya ships a profile made over chat, code, multilingual text, reasoning and tool
  calls. Each input weighs the same, and each layer is scaled to 2,048 tokens' worth of picks, so
  the user's own routing soon outweighs it. A refresh tool blends recent and older counts.
- **Where.** `data/expert-profile-ds4.bin`; `tools/ds4/profile.py:12-13`, `:27`, `:49-70`; Maya's
  `SETTINGS.md`, lines 2099-2112; `docs/DS4_PROFILE_REFRESH.md`.
- **Gain.** Maya, 3x RX 7900 XTX: 38.3 against 35.7 tok/s served, 60 against 52 tok/s over the
  first 512 tokens; a refreshed profile raised first-response VRAM hits from 42 to 75 %. Ares's
  corpus should keep German beside English.
- **Effort.** Small.

### 17. A lossless codec for recurrent-state checkpoints

*Hyperflare, Apache-2.0. #210 (part 2, fewer bytes written).*

- **What.** Each 128x128 f32 recurrent matrix (a Gated DeltaNet head's state) is predicted bit
  exactly from 64 pivot columns. The residuals are packed by bit width in 4 lanes and compressed
  with zstd. Other fields (K/V pages) get a byte-lane or value/scale shuffle and zstd.
  Incompressible frames are stored raw, and CRCs are checked both ways. The CPU path has AVX2 and
  NEON forms; a GPU rANS form exists too.
- **Where.** `selene/native/kv_codec/cpu.cpp:1-200` (scalar), `:555-760` (AVX2), `:974-1190`
  (NEON); `selene/src/shared/codec.rs:1-80` (the frame format);
  `ignition/preparation/kv_codec_gpu.cu`;
  `helios/src/offload/transfer/codec.rs`; `docs/prefix-cache-offload.md:21-106`.
- **Ares today.** Checkpoints are f32, 150-157 MB each on the 27B, written raw to RAM and the
  drive; no compression anywhere (grep). #210 lists int8 checkpoints (lossy, #19) as a way to
  fewer bytes.
- **Gain.** Unmeasured: the repository publishes no ratio. The delta-rule state is a decayed sum
  of rank-1 updates, so 1.3-2x is plausible. That cuts the drive's writes by as much and fits that
  many more checkpoints in the RAM level, without loss. Q8/Q5 K/V pages will gain little. Measure
  the ratio on dumped real states before building anything.
- **Effort.** Medium: the CPU path only, at the boundary from RAM to the drive (the writer thread
  encodes, the readers decode). Port the predictor to Rust, or build the C++ file with the `cc`
  crate.

### 18. Drive writes bounded and below every read

*MFlashKV, MIT. #210 (part 2, and the drive's budget shared with expert streaming).*

- **What.** MFlashKV gives reads high-priority NVMe queues and writes low-priority ones, with a
  bound on writes outstanding. Consumer drives through the Linux driver offer no such arbitration,
  so do it on the host: the store's writes go through the io_uring reader as a class below
  prefetch, in pieces of 128 KiB or less, with a cap on the write bytes in flight, and are held
  while any demand read (expert or K/V) waits.
- **Where.** `target/nvme_qos.h:8-45`; `target/mflashkv_target.c:116-117`, `:268-269`,
  `:298-346`; the paper, section 7.2, "Writes reuse the protocol".
- **Ares today.** The writer holds its writes during prompts (`Pump::hold_writes` in
  `crates/runtime/src/cache/ssd/pump.rs`), not during decode.
  [`prompt-cache.md`](../architecture/prompt-cache.md) measured that a write can slow expert reads
  to a fifth or two fifths of the drive's rate on a QLC drive.
- **Gain.** No write stalls in decode steps, whose time hangs on read latency once K and V come
  from the drive. Today's gain is on machines that stream experts from the drive while the
  prompt cache writes.
- **Effort.** Medium.

### 19. AVX-512 CPU expert kernels, and written Q5_K and Q6_K downs

*Maya: `src/kernels/cpu/` and `src/ds4/` MIT; its Q6_K, Q8_0 and IQ4_NL AVX-512 kernels are in
`src/qwen4moe/cpu/`, ideas only. New issue.*

- **What.** Maya's AVX-512 kernels decode 64 values once and apply them to every token of a step,
  bit-identical to ggml's AVX2 dot, for IQ2_XXS, IQ2_XS, IQ3_XXS, IQ3_S, IQ2_S, IQ4_XS, Q4_K,
  Q5_K, Q3_K and Q2_K.
- **Where.** `src/kernels/cpu/iq_avx512.cpp:1-15`, `src/kernels/cpu/kq_avx512.cpp:1-2`,
  `src/ds4/ds4_iq_cpu.cpp`; ideas only: `docs/qwen4moe/FITQ.md:116-124`.
- **Ares today.** The written CPU kernels need x86-64-v3 and stop there
  (`crates/runtime/src/expert_store/cpu/kernels.rs`). Their downs cover Q2_0 and the blocks of 32
  (Q4_0 to Q8_0, IQ4_NL); every other type, among them the 35B's Q5_K and Q6_K downs, takes the
  decoded `f32` path.
- **Gain.** A faster CPU share of misses on AVX-512 CPUs (Zen 4/5, server Intel), and on every
  CPU for the 35B's downs.
- **Effort.** Medium, per type, tested against `ares-quant`.

### 20. A full prompt hit runs only the head

*Hyperflare, Apache-2.0. #161.*

- **What.** Every checkpoint stores the final hidden vector at its endpoint. A fully cached prompt
  restores it and runs only the head and the sampler (a RESUME graph); its last token is not
  computed through every layer again.
- **Where.** `docs/gpu-prefix-cache.md`, "Full prompt hits" (lines 116-121);
  `helios/model-contract.md:92`; `helios/src/scheduler/tests.rs:1360`, `:3252`.
- **Ares today.** "The last token is always computed" (`PrefixIndex` lookups,
  `crates/state/src/prefix.rs`).
- **Gain.** One row through all layers per fully cached prompt: one decode step, 15-30 ms, more
  when that row misses experts on the drive. It is the last piece of #161's "asked again" case
  after the exact anchor. The cost is 10-20 KB a checkpoint.
- **Effort.** Small to medium: one more extent in the checkpoint and a head-only step in both
  pipelines.

### 21. Two frames in flight: step N+1 queued while step N runs

*Hyperflare, Apache-2.0. New issue.*

- **What.** The executor holds two pinned input and completion frames on a model stream and a
  copy stream. Decode and finished speculative rounds read their pending token and accepted count
  from device state, so the host submits the next round before it collects the current one.
  Barriers apply only for device grammar masks, checkpoint captures, prompt logprobs, tokens the
  host feeds, phase changes and stale costs. Host stop strings force no barrier: a frame that
  overshoots is retired without output.
- **Where.** `helios/src/execution/transport.rs:614` (`frames: [Frame; 2]`);
  `helios/manifest.md:377-395`; `helios/src/server/runtime.rs:455`, `:668`.
- **Ares today.** The conductor is strictly intake, plan, record, dispatch, collect, commit
  (`crates/runtime/src/conductor/mod.rs`); the device idles during collect, commit, plan and the
  record's upload.
- **Gain.** The host gap per step: a few per cent of a 23-31 ms step on the 27B with graphs, more
  on a mixture once #219 takes the host's recording out. Measure the gap with the step profile
  first.
- **Effort.** Large. Only rounds without drafts fed by the host can be pipelined (width one, or
  rounds made on the device as in lever 22); their commit has to move to the device.

### 22. Draft, verify and commit as one device program

*Hyperflare, Apache-2.0. New issue.*

- **What.** The host passes ceilings per lane from calibrated acceptance. The device makes the
  drafts, multiplies their confidences in FP64 and admits the frontier with the highest survival
  within a row budget, then verifies and commits in the same graph, with no host round trip
  between drafting and verification.
- **Where.** `helios/model-contract.md:231-268` (`SPECULATIVE_PREFIX_LIMIT`);
  `docs/scheduling-runtime-design.md:36-66`.
- **Ares today.** Two records per round (`Conductor::chains_first`): the step that only drafts,
  then the round, and a chain's price includes the round trip.
- **Gain.** One host round trip and one record per drafted round; likely low single-digit per
  cent of a round, to be sized from the step profile. It is also what lever 21 needs for drafting
  rounds. Requests with a grammar keep the host path.
- **Effort.** Medium to large: the bars (`ares_sched::Confidence::need`) already reach the device; the length
  choice from the `Confidence` tables would move into a kernel.

### 23. Checkpoint spacing from a measured work budget

*Hyperflare, Apache-2.0. New issue.*

- **What.** A request may spend at most a fraction (5 % by default) of its predicted prefill time
  on extra captures. Each candidate cut is priced as the extra prefill from splitting its step plus
  the measured snapshot copy. Message boundaries compete newest first, and finished decode earns
  the same fraction for a capture at its end. The anchor before an open reasoning block is free.
- **Where.** `helios/src/scheduler/checkpoints.rs:104` (`allowance`), `:108`
  (`anchor_split_affordable`), `:1005-1160`, `:1337` (`plan_checkpoints`);
  `docs/gpu-prefix-cache.md`, "Exact endpoint capture".
- **Ares today.** Fixed spacing on every machine and model: `CheckpointPolicy`'s
  `BOUNDARY_INTERVAL`, `PROMPT_INTERVAL` (8,192) and `GENERATION_INTERVAL` (2,048)
  (`crates/state/src/checkpoint.rs`).
- **Gain.** Checkpoints dense where cuts are cheap (a dense model, a fast link) and sparse where
  they are dear (a cut on Flash-Next costs a pass over the experts), at a bounded cost, in line
  with "nothing tuned to one machine". The rows saved after edits depend on the workload: measure
  with the agent suite.
- **Effort.** Medium: the prices are in `ares_sched::PriceTable`, and the transfers measure the
  copy cost.

### 24. Checkpoints parked on free K/V pages in VRAM

*Hyperflare, Apache-2.0. #211.*

- **What.** Immutable state snapshots live in virtual-memory aliases over K/V pages that are free.
  Pages are taken from the lowest ids and snapshots from the highest; a snapshot that blocks pages
  the pool needs is evicted or copied out.
- **Where.** `docs/runtime-core-design.md:574`, `:612-626` ("Snapshot plane aliasing");
  `helios/src/cache.rs:424-431`.
- **Ares today.** Every checkpoint goes to page-locked RAM: a 157 MB copy of 30-60 ms on the 27B
  ([`prompt-cache.md`](../architecture/prompt-cache.md)), even while the pool has free pages.
- **Gain.** The next turn's restore becomes a device copy, a save costs no PCIe while VRAM is idle,
  and checkpoints take no `--ram` while pages are free, which helps the 35B, whose RAM is the
  expert tier.
- **Effort.** Large: a page pool backed by virtual memory, aliasing, and one ownership rule shared
  by the page allocator and the checkpoint policy.

### 25. A draft-head vocabulary adapted per sequence

*Maya, ideas only (its Qwen4 engine). New issue (related to #205).*

- **What.** The drafter scores only a prefix of the token ids. The prefix is sized from the ids
  the sequence used recently (special tokens left out, in 16 coarse steps of the vocabulary) and
  widened when a token falls outside. No list file is needed.
- **Where.** `docs/qwen4moe/SWITCHES.md:47` (`MAYA_Q4_GPU_DRAFT_VOCAB`);
  `src/qwen4moe/q4_dev_backend.cpp:6135` (`choose_draft_vocab`), `:1942`;
  `src/qwen4moe/q4_dev_forward.cpp:1747`.
- **Ares today.** `--draft-vocab` takes a static list, and the shipped lists are English
  ([`draft-vocab.md`](../../user/draft-vocab.md)); German text uses higher ids. The head view
  is already "the first rows of the output head", so the mechanism exists.
- **Gain.** Cheaper chain links (the head has 248,320 rows) without an English bias; the same
  tokens.
- **Effort.** Small.

### 26. A bit-plane output head with a bounded greedy argmax

*Maya, ideas only (its Qwen4 engine). New issue.*

- **What.** An 8-bit head is split in place into high and low 4-bit planes, with no extra VRAM. A
  greedy pick reads the high plane for every row, bounds what the low plane can add
  (Cauchy-Schwarz), and reads the low plane only for rows that can still win.
- **Where.** `docs/qwen4moe/SWITCHES.md:51` (`MAYA_Q4_GPU_BP_HEAD`);
  `src/qwen4moe/gpu/q4k_fitq_cu_dec.h:1108`; `src/qwen4moe/gpu/q4k_head_p4.h:4`;
  `src/qwen4moe/q4_dev_backend.cpp:3109`.
- **Ares today.** Every greedy pick reads the whole head: MTP chain links (always greedy) and
  greedy verification. Q6_K heads already store a 4+2 bit split.
- **Gain.** About half the head's bytes per greedy pick, with an exact argmax.
- **Effort.** Medium to high: kernels on CUDA and Vulkan.

### 27. n-gram rows read in zones across gaps

*Maya, MIT. #304.*

- **What.** Maya radix-sorts a batch's rows by file offset, drops duplicates, and merges reads
  while the span stays under a zone of up to 64 MiB, reading the gaps too. Many random 4 KiB reads
  become a few large sequential ones.
- **Where.** `src/ds4/ds4_engram_io.hpp:244-400` (`submit_zones`); Maya's `SETTINGS.md`, lines
  2275-2304.
- **Ares today.** Most of this exists: `RowTable::plan` sorts by offset, reads a block once and
  merges touching blocks up to 256 KiB. What is missing is reading across gaps when the rows are
  dense: a 121K prompt's 2M rows lie about 6 KB apart over 11.5 GB, so the blocks rarely touch.
  A 32K pass made 275k reads of 4 KiB.
- **Gain.** The first pass of long prompts (later passes are read ahead since #335): zone reads
  approach the drive's sequential rate, about 4-5 s for the whole table at 2.4-3 GB/s. Nothing for
  short prompts. Lever 6 removes most of the need where RAM holds the table.
- **Effort.** Small: a gap limit in the plan, chosen from the rows' density and the drive's
  measured rates.

### 28. Sleep and wake that keep graphs, measured layouts and prices

*Hyperflare, Apache-2.0. New issue.*

- **What.** Sleep unmaps the physical backing of virtual-memory allocations but keeps the fixed
  virtual addresses and the instantiated CUDA graphs. Level 1 backs the weights up to host RAM,
  level 2 reloads them from the file on wake. Wake maps the same addresses again, zeroes scratch
  and K/V, reruns the tuning outputs and resumes.
- **Where.** `helios/src/runtime_core/sleep.rs:1321` (`sleep`), `:1488` (`wake`), `:683`
  (`wake_remap_and_restore_staged`); `docs/api.md:245-300`; `docs/cli-design.md:250-262`.
- **Ares today.** Unloading stops the process; a reload measures layouts and prices again
  (Flash-Next loaded in 56-62 s in #161's run).
- **Gain.** VRAM free at idle and back in seconds, without remeasuring or recapturing; the prompt
  cache's RAM level and the expert profile stay in the process.
- **Effort.** Large: the weight arena, slot arena and pools would need fixed virtual addresses;
  only the expert pools have them (`crates/cuda/src/region.rs`).

### 29. The K/V store striped over drives

*MFlashKV, MIT (the paper). #210.*

- **What.** The store's 4 KiB blocks (or segments) spread round-robin over every drive given, so
  a layer's misses spread over the drives and the write wear is shared.
- **Where.** The paper, section 7.1, "Exclusive queues, striped blocks"; Figs. 16 and 17.
- **Ares today.** Model files are mirrored across drives (`Reader::open_copies`), but the page
  store has one root.
- **Gain.** Close to linear IOPS with two or more NVMe drives (paper: 8 drives gave 6.1x one).
  Nothing on a single drive.
- **Effort.** Medium.

### 30. A whole-token check of the RAM-read and CPU split

*Maya, MIT. New issue.*

- **What.** Per-layer timings miss how reads from host memory slow the rest of a token (CPU jobs,
  I/O). Maya alternates runs of 8 whole tokens with and without the streamed path while serving,
  drops the path when it is 3 % or more slower, and keeps the verdict.
- **Where.** Maya's `SETTINGS.md`, lines 986-1003.
- **Ares today.** `decide_in_ram` (`crates/model/src/mixture/feed.rs`) and `CostModel`
  (`crates/runtime/src/expert_store/hybrid.rs`) time each part alone.
- **Gain.** Avoids a silent decode loss on machines with slow RAM; the size is unknown until
  measured.
- **Effort.** Small.

### 31. Routing biased toward resident experts, as an opt-in dial

*Maya, MIT. #94.*

- **What.** Experts VRAM holds get a small bonus on the selection score; the mixing weights stay
  the router's own. Near ties go to resident experts. It changes the output, so it can only be
  opt-in, beside Ares's `skip`, `router` and `similar` rules (`PruneRule` in
  `crates/cuda/src/experts.rs`).
- **Where.** `src/ds4/ds4_kernels.cu:3404-3420`; Maya's `SETTINGS.md`, line 1274.
- **Gain.** Maya (from Basalt's numbers), UD-IQ1_M at a bonus of 0.1: picks found in VRAM 70 to
  81 % for +0.0047 KLD.
- **Effort.** Small.

### 32. Prompt preparation by increment

*Maya, MIT. New issue.*

- **What.** Agent clients send the whole history every turn. Maya remembers the marked literals
  per message and builds the token ids by increment from the last prompt's, with a check mode that
  also builds them the whole way.
- **Where.** `serve/server.py:3079-3200` (`PromptMemo`), `:3040`, `:3629`; `serve/frontend.py:591`;
  Maya's `SETTINGS.md`, lines 1150-1170.
- **Ares today.** The server renders and tokenizes the whole conversation for each request.
- **Gain.** Maya (Python): 1.8 s a turn at 150-350K tokens. Ares's tokenizer is Rust and faster,
  so measure its cost per turn before building this.
- **Effort.** Small to medium.

### 33. An early-pick prefetch hint for SSD K/V (measure first)

*MFlashKV, MIT (the paper; no code). #210.*

- **What.** A fixed model cannot have the trained lookahead. Instead, run attention layer L's
  indexer on the residual before the previous layer's MoE, only as a prefetch hint for the drive.
  L's own selection stays final, so the output does not change; blocks the hint missed are demand
  reads at L.
- **Where.** The paper, Obs. 3 and Fig. 5, section 5.2, Fig. 15.
- **Gain.** Doubtful. It could hide 100-200 us of batch latency per attention layer (1-2 ms a
  token over 10 layers), but it costs a second indexer scan (about 1.5 ms a step at 512K, #333).
  Without training the paper finds 12-18 % of the picks missed in the median layer and up to about
  50 % in the worst, and its predict-and-correct schedule was the slowest when misses block.
- **Effort.** Small to measure (a trace of how far the early picks overlap L's own); medium to
  build.

### 34. Acceptance learned from probabilities, not 0/1 outcomes

*Hyperflare, Apache-2.0. New issue.*

- **What.** For sampled requests, the acceptance learner takes the expected acceptance
  min(1, p/q) per draft position, cumulated, instead of the outcome, and feeds a per-depth
  calibration of realised against predicted acceptance.
- **Where.** `helios/src/scheduler/rounds.rs:30` (`DepthCalibration`), `:129`;
  `docs/scheduling-runtime-design.md:78-95`.
- **Gain.** Estimates with less variance per sequence above temperature 0, so draft lengths
  settle in fewer rounds. Nothing at greedy decoding. Small.
- **Effort.** Small: the sampler has p and q for rejection sampling already.

## Facts worth knowing (no lever)

- **SM120 TMA reserve.** On SM120, loading kernels that use TMA tensor maps makes a CUDA context
  reserve about 3.6 GiB (Hyperflare reserves 3,688 MiB, `helios/src/runtime_core/memory.rs:40-55`).
  If Ares takes TMA bulk copies for weight tiles (a lever of [`basalt.md`](basalt.md)), measure
  the context's VRAM on a 5060 Ti first.
- **The UVM handle limit.** Linux's driver allows 524,288 handles per shared client
  (`RS_UNIQUE_HANDLE_RANGE`, drivers 580.105.08 and 615.71.10); running out fails an allocation
  with out-of-memory while VRAM is free (`docs/runtime-core-design.md:595-610`). `DeviceRegion`
  pieces and registered host memory count against it: keep pieces large.
- **The null state row.** Hyperflare maps the all-zero null state row as one shared zeroed granule
  (`docs/runtime-core-design.md:523-537`): a small VRAM saving if the slot arena ever moves to
  virtual memory.

## Looked at and not proposed

- MFlashKV's trained 2-layer lookahead, its Softmax Pool with FP4 index keys and the shared-K/V
  MQA: they need training, and Ares runs models as published.
- MFlashKV's GPU-driven NVMe engine and its target module: they need Hopper or newer and a drive
  taken from Linux (no file system, no sharing).
- Maya's FITQ and EXL3 packs: not GGUF. Its lower-bit dense weights to free VRAM, dense
  requantization at load, FLy approximate verification and fewer experts per token: they change
  the output beyond Ares's rules.
- Maya's NUMA split of experts (dual-socket only) and its coalesced uploads of neighbouring
  promotions (rarely neighbours in Ares).
- Hyperflare's value-rate scheduler with fairness prices: Ares serves one to a few users, and its
  floor share needs none of it.
- Hyperflare's batch-invariant QSA kernels (#82): in b12x, whose licence was not checked.
