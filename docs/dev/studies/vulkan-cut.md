# What the Vulkan backend can lose (#42)

Read on 2027-01-01 at `df15c5c57` (dev/0.2). Nothing was built or run: every "who reaches it" below is
read from the conditions in the code (vendor ids, `VkDriverId`, subgroup ranges, cooperative matrix
shapes and their check, extensions), not from names. Line counts are `wc -l` of the file or, where
marked "about", of the block named.

The owner's decision: Vulkan is for integrated GPUs, Intel's GPUs and the older cards CUDA and HIP do
not reach. What it has for AMD's cards goes (HIP does it), and what makes it fast on new NVIDIA cards
goes (CUDA does it). It follows CUDA feature by feature no longer. Limits: RDNA 3 and 2 stay on Vulkan
until one has run on HIP (`TESTED_GFX` holds `gfx12-generic` only); a machine without ROCm reaches its
AMD card through Vulkan alone; NVIDIA's cards stay able to run it.

## What the reading found

- **The backend is nearly vendor-neutral.** 68 437 lines in `crates/vulkan` and 4 291 in
  `crates/gpu/src/vulkan*`. The vendor id is read in three places (`gate.rs`, `timeline.rs` for a log
  note, `gpu/src/vulkan/vram.rs` for NVML); the rest goes by subgroup width, memory and extensions.
- **Only one block is NVIDIA's alone: the device layouts**, about 2 900 lines. The layout kernels build
  the operand of a cooperative matrix in registers in the order of an `mma m16n8k16` fragment, and load
  only where `coop_layout_check*.comp` finds that order in a subgroup of 32 (`prefill.rs`
  `check_register_operand`, `layout.rs` `check_near_operands`). NVIDIA's driver orders it so. An RDNA
  or an Arc device holds the elements of an operand in another count or order a lane, so it should fail
  the check and keep the file's layout. **No such card has run the check**: that is a reading, not a
  measurement.
- **Almost everything AMD-specific is correctness, not speed**, and stays: a card that runs only on
  Vulkan (no ROCm, GCN, RDNA 1, RDNA 2 and 3 untried) breaks without it. The host rule that takes no
  host pages (`instance.rs` `host_rule`) is also what a driver without `VK_EXT_external_memory_host`
  takes (`AllocateWhy::NoImport`), so it is not AMD's alone.
- **The cooperative-matrix kernels are not NVIDIA's.** `mm_f/mm_h`, `mm_q4_K`, the many-row experts'
  `ER_COOP` and `tower_attention_cm` run on every device whose matrices pass the gate and the check at
  load: RDNA 3 and 4 and Intel Arc (checked), Turing (checked), NVIDIA after Turing (trusted).
- **CUDA features the server already refuses on Vulkan** are built and unused: the tensor split's sums
  (`Mesh::sum_f32`, the push kernels, the peer route), see package 2.

## Table

"Who" names the devices that reach the path. Verdicts: **stays**; **now** (goes now); **later** (goes when
RDNA 3 and 2 run on HIP). Rows of one file are by block. Tests and documents follow the code they hold.

### Code in `crates/vulkan/src` (27 337) and `crates/gpu/src/vulkan*` (4 291)

| What | File, lines | For | Who still needs it | Verdict |
| --- | --- | --- | --- | --- |
| Device, instance, module, memory, stream, transfer, errors, fault report, profile, host memory | 8 321 in 13 files | every device | all | stays |
| Width choice, narrow warps' widths, `choose_width`, `narrow_widths` | `instance.rs` (1 346) | every device; narrow forms: Intel ANV (range 8 to 32) | GCN wave 64, RDNA 32/64, ANV | stays |
| Host rule `Allocate` (no host pages), `PinnedBuffer::for_device`, far pool pieces, expert tier pieces | `instance.rs` about 90, `host.rs` 399, `device.rs` 11 sites, `memory.rs` 7 | AMD (RADV, AMDVLK, proprietary) and any driver without external host memory | no-ROCm AMD, GCN, RDNA 1, RDNA 2 and 3, old iGPU drivers | stays |
| Placement: GTT spill check, fdinfo of amdgpu, xe, i915 | `placement.rs` 755 | RADV first, also Intel | every AMD card on Vulkan, Intel | stays |
| Unified memory, step bound, `Handoff::Gate` | `timeline.rs` 352, `device.rs` | integrated GPUs | Arrow Lake iGPU, APUs | stays |
| Multiprocessor count: NV and AMD extensions, else measured | `multiprocessors.rs` 266, `instance.rs` about 35 | every device | Intel by measurement, AMD by extension | stays |
| Gate: AMD architecture classes, proprietary and AMDVLK "off" | `gate.rs` about 60 | AMD | RDNA 2 and older on AMDVLK or proprietary | stays |
| Gate: RDNA 3 and 4 told apart (`float8`, mixed dot) | `gate.rs` about 15, `instance.rs` about 10 | AMD | none: both get the same "checked" verdict | later (tiny) |
| Gate: NVIDIA classes and the "trusted" verdict, `ARES_TEST_VULKAN_CHECK_MATRICES` | `gate.rs` about 85, `instance.rs` about 25 | NVIDIA after Turing | they would be checked at load instead (about 13 M multiply-adds) | now |
| Gate: Intel's Windows driver row, Qualcomm's own driver (fault reports, coopmat off) | `gate.rs` about 55 with tests, `instance.rs` 4 | Windows and Android drivers | none: Ares is Linux only | now |
| Gate: Turnip dot product, Adreno with matrix units | `gate.rs` about 35 | Adreno on Mesa | an Adreno iGPU on Linux (none seen) | stays |
| Check of the matrices against the host | `prefill/check.rs` 457 | every checked device | RDNA 3 and 4, Arc, Turing, NVK | stays |
| Prefill: probe coop against tiles, tiles' f32 against f16 sums, rate `coop_rate` | `prefill.rs` 975 | coop devices; tiles: no coop | RDNA 3 and 4, Arc, Turing; Arrow iGPU, RDNA 2, Pascal | stays |
| Device layouts, their table and probe | `kernels/layout.rs`: about 640 of 935 (the product dispatcher for the file's layout, `layout_bytes`, the activation forms stay) | NVIDIA with 32-lane `mma` order | NVIDIA on Vulkan only: it loses them | now |
| Layout hooks in the kernels | `kernels.rs` about 28, `prefill.rs` about 37 (`register_operand`), `lib.rs` about 6, `gpu/src/vulkan.rs` about 25 (become `false` and `File`) | as above | none | now |
| Int8 prefill through narrow decode kernels | `kernels/paths.rs` 200 | Intel iGPU | Arrow Lake | stays |
| Weights, layers, attention, experts, many-row experts, q4, DFlash, sampler, tower, soft double, division | 12 259 in 13 files | every device | all | stays |
| Mesh: routes `Host` and `Staged`, lanes and parcels, semaphore timeline | `mesh.rs` about 800, `timeline.rs` | pairs of old NVIDIA, of ANV; staged for the rest | split by layers on any two devices | stays |
| Mesh: tensor split sums, push kernels, peer route, and the verify that runs them | `mesh.rs` about 600 (kernels 130, `Shared::exported` 33, `sum*` 300, `verify` 83) | none: a tensor split and the exchange of mixtures are refused on Vulkan (`load/dense.rs:793`, `mixture/backend.rs:281`); the peer route never ran on a card | nobody | now |
| `crates/gpu/src/vulkan.rs` 2952, `vulkan/mixture.rs` 910, `dflash.rs` 287, `vram.rs` 142 | 4 291 | every device; NVML reading in `vram.rs` for NVIDIA | all | stays |

### Shaders in `crates/vulkan/shaders` (19 478 lines, 221 files)

| What | Files, lines | Who | Verdict |
| --- | --- | --- | --- |
| Decode weights `mmvq*`, `mmvf*`, `mmvx`, quantize, tables, `warp.glsl` | 3 267 (41) | every device; narrow forms Intel | stays |
| Prefill coop and tiles: `mm_f16*`, `mm_q4_K`, `mm_tile*`, `mmd_*` | 1 647 (35) | coop: RDNA 3 and 4, Arc, Turing; tiles: all without | stays |
| Rate of the matrices `coop_rate*` | 81 (3) | any f16 coop device | stays |
| **Layouts `mml_*` (1 119), `coop_layout_check*` (128)** | 1 247 (7) | NVIDIA | **now**; 84 of the build's modules (12 types times 7 shapes) |
| Mesh `mesh_sum`, `mesh_push`, `mesh_poll_test` | 150 (3) | nobody on Vulkan | now |
| Attention 1 190, experts 2 129, layers and tower 3 807 (`tower_attention_cm` 272 stays), sampler 2 836, DFlash, q4, misc 3 124 | 13 086 | every device | stays |

### Measurements at load

| Measurement | Where | Who | Verdict |
| --- | --- | --- | --- |
| Coop against tiles, Q4_K, best of three | `prefill.rs` | devices with both | stays |
| Tiles f32 against f16 sums | `prefill.rs` | no coop, denorm preserved | stays |
| Rate of matrices, f32 against f16 sums, about 40 ms | `measure_full_rate` | f16 coop devices; picks `mm_h` on half-rate cards (GeForce, Turing); Arc unknown | stays |
| Check of the matrices against the host | `prefill/check.rs` | checked devices | stays |
| Register operand and near operand order | `check_register_operand`, `check_near_operands` | NVIDIA | now |
| Layout table, about 100 ms a type | `measure_layout` | NVIDIA | now |
| Prefill path on narrow warps, many-row experts against tiles, narrow width by spill statistics | `kernels/paths.rs`, `expert_rows.rs`, `module.rs` | Intel | stays |
| Attention multiprocessors by timing | `multiprocessors.rs` | devices without the extensions | stays |
| Tower attention on coop, checked and timed | `tower.rs` | coop devices | stays |

### Tests, examples and documents

| What | Lines | Verdict |
| --- | --- | --- |
| `tests/layout.rs` | 557 | now (with the layouts) |
| `tests/mesh.rs` | 605, about 250 are sum tests | now for the sums, rest stays |
| `tests/matrices.rs` | 221 | stays (the check; its "trusted" wording changes) |
| the other 11 test files | 15 328 | stay (twins of CUDA's, run on whichever device) |
| `examples/vk_layout_bench.rs` | 251 | now |
| `examples/vk_steady_bench.rs` (NVIDIA driver's profiling of pipelines, #533) | 126 | now |
| `examples/vk_mm_bench.rs` (about 50 lines of layout arms), `vk_coop_probe.rs` (the `VK_NV_cooperative_matrix` half, about 70) | 261, 207 | trim now |
| `vk_mesh_probe.rs` 754, `vk_link_bench.rs` 176 | 930 | decide with package 2 |
| the other 7 examples; `crates/gpu/examples/vk_*` (outside the crate) | 1 954; 1 482 | stay |
| `architecture/vulkan.md` | 1 173 | stays; edits below |
| experiments `vulkan-*.md` and `qwen4-35b-vulkan.md` (8 files) | 1 541 | stay as dated records; a note on `vulkan-kernels.md` |
| `vulkan-amd-host-memory.md`, `vulkan-host-heap.md`, `vulkan-host-after-long.md` | 172, 176, 54 | stay (AMD without ROCm) |
| `studies/llama-cpp-vulkan.md` | 641 | stays |

**Lines that go now:** layouts about 2 880 (shaders 1 247, `layout.rs` 640, test 557, bench 251, hooks,
build and `vk_mm_bench` about 190); gate rows about 170; mesh sums, push and peer about 600 code, 150
shaders, 250 tests; `vk_steady_bench` and the NV half of `vk_coop_probe` about 200. About 4 250 in all,
5.8 % of 72 728. **Later:** about 25 (RDNA 3 and 4 told apart).
It is that small because of the limits, see "Unsure".

## Packages, in order

Each is one commit or pull request and stands alone. **What proves the rest unchanged**, for all of them:

1. The shaders compile to the same bytes. Build the crate before and after with one `glslc`, and
   compare `sha256` of every `$OUT_DIR/*.spv` that `shader_images.rs` still lists: every kernel a kept
   device runs is then the same code. Only the removed names may differ.
2. `vk_pipelines` with `ARES_VK_PIPELINE_STATS=1` on the RTX 4070 and on the Arrow Lake iGPU (the LLM
   host, `remote.sh ... --gpu`), before and after: the registers, spills and instructions of every kept
   pipeline equal.
3. Host tests of the crate (`cargo test -p ares-vulkan --tests`, no GPU) and on lavapipe
   (`ARES_TEST_VULKAN_DEVICE=llvmpipe`, subgroup 8 and 16), the gate tables, host rules and RADV tables
   among them.
4. GPU run, through `gpu.sh`: the Arrow iGPU, `ares-vulkan`'s `gpu`, `mmvq`, `layers`, `experts` and
   `expert_rows` tests and Qwen3.5-0.8B greedy text equal to the run before (`vulkan-integrated.md` has
   the text); the RTX 4070 with `ARES_TEST_VULKAN_PLAIN=1` (the path of every device without
   matrices). **No AMD card is here**: an AMD device is covered by 1 to 3 only, and the report says so.

| # | Package | Order and why | Extra proof | Lines |
| --- | --- | --- | --- | --- |
| 1 | Gate: drop the Windows and Qualcomm-driver rows, the "trusted" verdict and the switch | first, host only, nothing to measure | `tests/matrices.rs` on the RTX 4070 and 3060: the check passes (worst at most half the limit); load log now says "checked" | about 170 |
| 2 | Peer route, push kernels and tensor split sums; `verify` runs a parcel exchange instead | needs a small rewrite of the route check, so alone | two-card runs on the RTX 4070 and 3060: route `Host`, `tests/mesh.rs` lanes, `real_vulkan_cards`, a 27B on two cards, its text and the log's `link 0 -> 1` line equal; `ARES_TEST_VULKAN_HOST_PAGES=allocated` for the staged route | about 1 000 |
| 3 | Device layouts, their checks, measurement, tests, bench, build list | the big one, after 1 so the gate's text is settled | RTX 4070 and 3060: file-layout decode and prefill equal to the reference (`mmvq`, `gpu`, `real_vulkan_cards`); the model tests of `ares-model` on Vulkan; an A B A B of the price (below) | about 2 880 |
| 4 | Benches: `vk_steady_bench`, the NV half of `vk_coop_probe` (the layout arms of `vk_mm_bench` go in package 3) | last, no code reaches them | `cargo build --examples` | about 200 |
| 5 | AGENTS.md and documents (below), in the same pull request as the package they follow | with each | `python3 tools/check-doc-links.py` | |
| later | RDNA 3 and 4 told apart; and, only if the owner accepts tiles on an AMD card without ROCm, AMD's coop verdict off | when RDNA 3 and 2 run on HIP | host gate tests | about 25, or 200 |

**The price of package 3, stated before the merge:** on an NVIDIA card through Vulkan the file's layout
reads prompts and batched decode slower. `vulkan-kernels.md` (2026-11-11, 27B passes): 8 rows 24.0 ms
with the layout, 40.7 without; 16 rows 33.6 and 96.8; 64 rows 68.1 and 102.4; one row equal. Those are
old numbers: measure again (A B A B, `agent-replay.py` and `agent-load.py` on `--backend vulkan`) and put
them in the pull request. The AGENTS.md rule "Nothing gets slower" needs the owner's exception in its
text (below), since this slows the cards CUDA runs, on Vulkan.

## AGENTS.md and the documents

| Place | Now | New wording |
| --- | --- | --- |
| `AGENTS.md` 22-23 | "... (`TESTED` in `crates/cuda/build.rs`). Every other GPU is to run through the Vulkan backend." | "... (`TESTED` in `crates/cuda/build.rs`), and on AMD's RDNA 4 through HIP. Every other GPU runs through the Vulkan backend: integrated and Intel GPUs, older cards, AMD cards HIP does not reach (RDNA 3 and 2 until one has run on HIP, older ones, any machine without ROCm)." |
| `AGENTS.md` 30 | "What CUDA has, Vulkan gets." | "Vulkan does not follow CUDA feature by feature (owner, 2027-01-01): it runs every model right on the GPUs CUDA and HIP do not reach. What only makes a card faster that CUDA or HIP runs is not built for Vulkan." |
| `AGENTS.md` 53-54 | "feature-complete against the other engines on CUDA and on Vulkan. CUDA first; Vulkan is tuned on testers' AMD and Intel cards." | "feature-complete against the other engines on CUDA, and on HIP for RDNA 4. Vulkan is checked for right output on every device it runs, and tuned on Intel, integrated and old cards, not on new NVIDIA or AMD cards." |
| `AGENTS.md` 67 | "Nothing gets slower ..." | add: "An exception: the owner removed what made Vulkan fast on NVIDIA cards that CUDA runs (2027-01-01); there the Vulkan backend is slower by decision." |
| `AGENTS.md` 58-59 | "no fallback paths for old GPUs" | add: "(Vulkan is the backend for them, not a fallback inside another)." |
| `overview.md` 43 | "CUDA and Vulkan: Both device layers are held to the same tests ... Each kernel family exists on both as far as Vulkan allows" | "CUDA, HIP and Vulkan: the device layers are held to the same tests for each kernel family they have. Vulkan has what the GPUs CUDA and HIP do not reach need, and is not kept level with CUDA." |
| `overview.md` 48 and 597, `studies/feature-checklist.md` 43, H01, H02 | "on CUDA and on Vulkan", "Every other GPU goes through the Vulkan backend", "full parity" | as AGENTS.md 22 and 53; H02 "the same features on any GPU with Vulkan" becomes "what runs a model right on any GPU CUDA and HIP do not" |
| `vulkan.md` 1-8 | "the backend for every GPU that the CUDA build does not run" | "the backend for the GPUs CUDA and HIP do not run. It follows CUDA no further than those GPUs need." |
| `vulkan.md` 109-135 | NVIDIA's driver profiles pipelines, 27 lines | shorten to the first paragraph and "Whom it meets"; the `vk_steady_bench` pointer goes with package 4 |
| `vulkan.md` 160-164 | the RDNA width test for testers (#42) | delete: AMD's width is not tuned on Vulkan |
| `vulkan.md` 205-217 | NVIDIA "trusted" and "Turing" rows, Intel Windows row | one NVIDIA row "checked"; delete the Windows row |
| `vulkan.md` 271, 569, 574-577, 598, 858-861 | "device layouts", "same bytes as CUDA", "twelve of CUDA's layout" | delete; the weight table keeps the decode, tile and exact rows; line 861 "as on CUDA" becomes "in the file's layout" |
| `vulkan.md` 487-511 (two devices) | "Peer" route and push path | delete the `Peer` row and the push paragraph (package 2) |
| `docs/dev/README.md` 279 | `ARES_TEST_VULKAN_CHECK_MATRICES` | delete the row (package 1) |
| `devices.md` 301-340 | weight layouts measured at load, for both backends | add "on CUDA" to the heading's first sentence; the Vulkan mentions go |
| `experiments/vulkan-kernels.md` head | "moved verbatim" | add: "The device layouts of this record were removed (2027-01-01, #N); the numbers stay as history." |
| `docs/user/hardware.md` 97, `features.md` 24, `quickstart.md` 5, 42 | "every other GPU runs through Vulkan" | "Vulkan is for the GPUs CUDA and HIP do not run: integrated, Intel, older and (without ROCm) AMD cards. A card that CUDA or HIP runs also works through `--backend vulkan`, more slowly." |

## Unsure

- **The layout check on other vendors** is read, not run (no AMD or Intel card with matrices here). If
  an RDNA 4 or Arc device passes it, it loses the layouts too; that is the owner's decision anyway.
- **The owner's limits leave almost no AMD code to cut.** Every AMD block (host rule, placement, gate
  "off" rows, GTT checks) serves a card that only Vulkan reaches: without ROCm, GCN, RDNA 1, RDNA 2 and
  3 until they run on HIP. Entering `TESTED_GFX` changes no line of Vulkan. The one real choice: a
  no-ROCm AMD card could run tiles and not matrices (the gate returns "off" for AMD), but the check
  code stays for Arc and Turing, so it saves about 25 lines. Asked of the owner, not assumed.
- **Turing.** CUDA builds 7.5 but no Turing card has run it, and `hardware.md` tells Turing users to take
  Vulkan. Package 3 slows them too. Keep the layouts off them by the same rule, or say so.
- **Tensor split sums:** the server refuses them on Vulkan; I did not find a test that needs them beside
  `tests/mesh.rs` and `crates/runtime` links over a generic backend. `Mesh::verify` runs them to prove a
  route, so package 2 has a design step, not only a deletion.
- **`mm_h` (f16 sums on matrices)** is picked by the measured rate, in practice on GeForce-class
  cards; Intel Arc's rate is unmeasured. Kept, it costs a few lines.
- **Qualcomm and Windows rows:** Ares is Linux only, but an Adreno iGPU on Linux (Mesa Turnip) may
  exist; its rows stay, only the proprietary-driver ones go.
