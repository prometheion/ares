# The Vulkan kernels of the mixture models against CUDA's (2026-12-06)

The first timing of each kernel `ares-vulkan` got for `qwen4exp` (#42), next to CUDA's on the same
GPU with the same inputs: `crates/gpu/examples/vk_mixture_bench` at 4704c738, a launch (or the
launches of one entry point) 200 times after 20 to warm up, the mean from the wall clock to the end
of the stream. One run, under `quiet.sh exclusive` and the GPU lock; the load was 8.0 at the start
and 7.4 at the end (other agents' work outside the lock: not the quiet machine a speed claim
needs, so these are a first picture, not an A/B). Shapes of Qwen3.8-Flash-Next (IQ2_XS file:
gate and up IQ2_XXS, down Q2_0). CUDA ran its experts' first forms (a shape not measured at load);
the engine may choose faster ones there.

The Vulkan kernels are first versions, correct before fast (`docs/dev/architecture/vulkan.md`,
"The mixture models' kernels"). What stands out: the block scores (an invocation per block with
its dot products one after the other, where CUDA spreads a block over a warp: 7 to 11 times
CUDA's over 262 144 cells), the exact product of one row (a decoder that reads bytes one at a
time), and the experts of 8 rows (1.6 to 1.8 times CUDA's, whose 8-row kernels are tuned).

## NVIDIA GeForce RTX 4070

| kernel | Vulkan us | CUDA us | Vulkan / CUDA |
| --- | ---: | ---: | ---: |
| router and top-10 of 512, 1 rows | 21.8 | 11.9 | 1.84 |
| experts IQ2_XXS / Q2_0 2560 x 640, 1 rows | 36.1 | 27.5 | 1.31 |
| router and top-10 of 512, 8 rows | 37.0 | 25.3 | 1.46 |
| experts IQ2_XXS / Q2_0 2560 x 640, 8 rows | 387.0 | 238.3 | 1.62 |
| stream norm 4 x 2560, 1 rows | 3.4 | 2.8 | 1.21 |
| gated mean 4 x 2560, 1 rows | 4.2 | 3.4 | 1.23 |
| exact product Q8_0 10240 -> 320, 1 rows | 45.2 | 16.0 | 2.83 |
| stream norm 4 x 2560, 8 rows | 3.7 | 2.5 | 1.45 |
| gated mean 4 x 2560, 8 rows | 4.0 | 3.2 | 1.25 |
| exact product Q8_0 10240 -> 320, 8 rows | 45.2 | 39.1 | 1.16 |
| block scores, one row of 8192 cells | 23.3 | 6.1 | 3.81 |
| selection, one row of 8192 cells | 11.5 | 12.9 | 0.89 |
| block scores, one row of 262144 cells | 383.6 | 34.5 | 11.11 |
| selection, one row of 262144 cells | 280.3 | 158.4 | 1.77 |

## NVIDIA GeForce RTX 3060

| kernel | Vulkan us | CUDA us | Vulkan / CUDA |
| --- | ---: | ---: | ---: |
| router and top-10 of 512, 1 rows | 38.2 | 22.2 | 1.72 |
| experts IQ2_XXS / Q2_0 2560 x 640, 1 rows | 86.5 | 58.4 | 1.48 |
| router and top-10 of 512, 8 rows | 72.3 | 36.1 | 2.00 |
| experts IQ2_XXS / Q2_0 2560 x 640, 8 rows | 848.5 | 466.8 | 1.82 |
| stream norm 4 x 2560, 1 rows | 4.7 | 4.0 | 1.16 |
| gated mean 4 x 2560, 1 rows | 6.0 | 4.7 | 1.27 |
| exact product Q8_0 10240 -> 320, 1 rows | 75.2 | 28.3 | 2.66 |
| stream norm 4 x 2560, 8 rows | 5.0 | 4.1 | 1.22 |
| gated mean 4 x 2560, 8 rows | 5.8 | 4.4 | 1.30 |
| exact product Q8_0 10240 -> 320, 8 rows | 86.1 | 82.2 | 1.05 |
| block scores, one row of 8192 cells | 40.8 | 8.7 | 4.70 |
| selection, one row of 8192 cells | 16.1 | 16.9 | 0.95 |
| block scores, one row of 262144 cells | 804.8 | 113.3 | 7.10 |
| selection, one row of 262144 cells | 350.3 | 207.2 | 1.69 |

## The fused read of a stream mixer, first version (2026-12-08)

`crates/vulkan/examples/vk_mixer_read_bench.rs` (branch `gpu/mixture-traits`): a read of a mixer
fused (`Q4Kernels::read_down`, `read_up`) against the separate kernels a read runs otherwise
(`stream_write_norm`, `matvec_exact` of `down`, `squash`, `matvec_exact` of `up` and `inject`,
`mix_quant`), at the shapes of `ares-cuda`'s `mixer_read_bench`, the matrices walked from a pool
of 512 MiB, bursts of 16 reads timed by events, the fastest of 10. Local cards under
`quiet.sh exclusive` and the GPU lock, load 1.39 at the start and 1.33 at the end; the LLM host
under its exclusive lock, load 9.39 at the start (the one-minute mean after a build; 1.64 over
15 minutes) and 4.27 at the end. Microseconds a read, and the separate kernels' time over the
fused read's:

| device | Flash-Next 4x2560x320 Q8_0, 1 / 8 rows | BF16, 1 / 8 rows | 35B 4x2048x256 Q8_0, 1 / 8 rows | BF16, 1 / 8 rows |
| --- | --- | --- | --- | --- |
| RTX 4070 | 201 vs 89 (0.44x) / 283 vs 133 (0.47x) | 172 vs 74 (0.43x) / 271 vs 96 (0.36x) | 144 vs 70 (0.49x) / 232 vs 107 (0.46x) | 143 vs 59 (0.42x) / 231 vs 75 (0.33x) |
| RTX 3060 | 385 vs 121 (0.31x) / 714 vs 243 (0.34x) | 375 vs 96 (0.25x) / 715 vs 168 (0.24x) | 300 vs 96 (0.32x) / 570 vs 191 (0.33x) | 300 vs 77 (0.26x) / 569 vs 129 (0.23x) |
| RTX 5060 Ti | 239 vs 91 (0.38x) / 402 vs 164 (0.41x) | 228 vs 100 (0.44x) / 386 vs 149 (0.39x) | 146 vs 70 (0.48x) / 240 vs 130 (0.54x) | 139 vs 80 (0.57x) / 233 vs 115 (0.49x) |
| Arc iGPU (Arrow Lake) | 10448 vs 1935 (0.19x) / 21347 vs 6242 (0.29x) | 10162 vs 428 (0.04x) / 21059 vs 3536 (0.17x) | 7551 vs 1381 (0.18x) / 15398 vs 4439 (0.29x) | 7404 vs 326 (0.04x) / 15248 vs 2359 (0.15x) |

The first version is two to five times slower than the separate kernels on every device, so it is
not chosen (`ares_gpu::MixerKernels::reads_fused` is false on Vulkan; its kernels are held to
CUDA's by `crates/gpu/tests/mixture_traits.rs`). Why: it decodes every weight from device memory
by the type at run time (`weight_value.glsl`, a switch and a few dependent loads per value), where
CUDA's stages each block's share of the matrices in shared memory with wide asynchronous copies
and decodes there with a decoder inlined per type; and its second launch has one workgroup per 32
values of a stream (80 for Flash-Next), each decoding `hc * 32` rows of `up` one value after the
other, which leaves the device mostly waiting on loads. The rework: stage the matrices in shared
memory with 16-byte loads all issued at once, a decoder per type, and the second launch over more
workgroups.

On the iGPU the separate kernels of Q8_0 run at 1 to 4 GB/s: the exact products at the required
subgroup width of 32 (#256).

**With the matrices staged in shared memory** (`shaders/q4_stage.glsl`: the runs of a stage loaded
in 4-byte words, every load of an invocation issued before any store, then decoded from shared
memory for F32, F16, BF16 and Q8_0; the same bits), on the local cards under `quiet.sh exclusive`
(load 1.37 at the start, 1.04 at the end), microseconds a read and each launch alone
(`ARES_BENCH_PART`):

| device | shape, type | pair 1 / 8 rows | `read_down` alone 1 / 8 | `read_up` alone 1 / 8 | separate 1 / 8 |
| --- | --- | --- | --- | --- | --- |
| RTX 4070 | 4x2560x320 Q8_0 | 166 / 268 | 109 / 222 | 40 / 45 | 95 / 133 |
| RTX 4070 | 4x2560x320 BF16 | 167 / 284 | 106 / 216 | 59 / 68 | 74 / 97 |
| RTX 4070 | 4x2048x256 Q8_0 | 128 / 232 | 95 / 194 | 33 / 38 | 71 / 107 |
| RTX 3060 | 4x2560x320 Q8_0 | 394 / 795 | 299 / 672 | 97 / 121 | 121 / 243 |
| RTX 3060 | 4x2560x320 BF16 | 425 / 718 | 263 / 514 | 161 / 204 | 95 / 168 |

The second launch alone now beats the whole separate chain for Q8_0 on both cards (2.2 to 3.0
times on the RTX 4070); the first launch is the slow one, and not for its matrices: with no load of
a matrix and no decode it still took 125 us on the RTX 4070, against 24 us with no matrix rows at
all, so its cost is in how a workgroup's four rows of values, its sums and its reductions are
laid out (a workgroup of 512 invocations with half the values each was slower). The fused pair
stays slower than the separate kernels on every device measured and is not chosen.

## How a step hands the experts their misses (#214, 2026-12-08)

`crates/vulkan/examples/vk_handoff_bench.rs`: a step of 40 layers, each a router (a fill of 1 MiB
and its record copied to host memory) and experts (a copy of 8 MiB); per layer, the time it takes
more than the same work with no host in it (`inline`) when the step is split at each layer (the
host waits for the record, reads it, enqueues an upload of 1 KiB and the experts) and when the
whole step is enqueued ahead with each layer's experts behind a gate the host opens
(`HostGate`, a timeline semaphore it signals) once it has read the record. Fastest of 7 rounds,
microseconds a layer; the local cards in the run above (load 1.39), the LLM host's in two runs
(load 5.06 and 9.39):

| device | inline | split | gate |
| --- | ---: | ---: | ---: |
| RTX 4070 | 28.6 | 49.9 (+21.3) | 45.7 (+17.1) |
| RTX 3060 | 69.9 | 106.0 (+36.1) | 95.3 (+25.4) |
| RTX 5060 Ti | 34.0 / 34.3 | 64.3 / 61.5 (+30.3 / +27.2) | 60.6 / 60.4 (+26.6 / +26.1) |
| Arc iGPU | 437.4 / 440.6 | 683.2 / 774.5 (+245.8 / +333.8) | 663.2 / 653.3 (+225.8 / +212.7) |

The gate saves 1 to 11 us a layer on the NVIDIA cards and 20 to 120 on the iGPU (i915's
submissions and fences are slow), but whatever the device must do before the gate opens has to be
written by the host itself: on one queue a copy cannot run behind a closed gate. So the choice
(`ares_vulkan::Handoff::of`, `ares_gpu::Device::expert_handoff`): the gate on unified memory,
where the host writes a missing expert where the device reads it, the split on a discrete card.
Either costs only for layers whose record may miss. A kernel that polls host memory for the
host's write (CUDA's way, and the third option of #214) is not measured: on this machine's NVIDIA
driver it never sees the write (`src/mesh.rs`), and it holds the queue. Not measured on AMD (no
card here).

**Again with the gate doing the same write (review 1, 2026-12-08).** The gate above wrote nothing
where the device reads, where the split uploads its 1 KiB a layer, so its margin was partly the
omitted write. Now the host writes the layer's 1 KiB itself into host memory the device reads
(`HostPages` imported with `DeviceBuffer::import_host`, a table a layer) before it opens the gate,
and the experts copy it into device memory behind the gate: the split's write and read, done the
way the gate must. Two runs each; local load 1.47 at the start (quiet.sh exclusive), the LLM host
11.2 (its exclusive lock holds the GPUs and the quiet lock but other users' load stayed):

| device | inline | split | gate (with the write) |
| --- | ---: | ---: | ---: |
| RTX 4070 | 29.4 / 29.4 | 49.1 / 49.7 (+19.7 / +20.3) | 46.8 / 47.4 (+17.4 / +18.0) |
| RTX 3060 | 72.8 / 72.6 | 105.4 / 105.5 (+32.7 / +32.8) | 99.4 / 102.9 (+26.7 / +30.3) |
| RTX 5060 Ti | 35.2 / 35.3 | 58.5 / 62.1 (+23.3 / +26.8) | 59.3 / 62.3 (+24.1 / +27.0) |
| Arc iGPU | 450.6 / 450.2 | 777.8 / 756.4 (+327.2 / +306.2) | 657.4 / 661.0 (+206.8 / +210.8) |

The iGPU's gate keeps its margin with the write (about 100 us a layer), so the choice stands for
it; the NVIDIA cards stay on the split (the gate cannot carry an upload there, and saves 0 to 6
us). The rule is by the device's memory, measured on Intel's integrated and NVIDIA's discrete GPUs
only; the server logs the handoff of each Vulkan device at load and says when its class was not
measured (`Handoff::measured_on`, `Device::handoff_note`): AMD's discrete cards and APUs, every
other integrated GPU.

## The many-row expert kernels (#486, 2026-12-22)

`crates/gpu/examples/vk_expert_rows_bench.rs`: one layer of the 35B's shape (width 2048, 256 experts
of 512 with eight picks), every expert in VRAM, generated weights, the picks of a skewed
distribution; the mean of one launch from the wall clock to the end of the stream, in
microseconds: the plan, gate and up, down. RTX 4070, driver 620.85, both backends in one process,
2026-12-22 23:40, other lanes' builds beside it (load 6).

| gate and up / down | rows | Vulkan | CUDA | Vulkan / CUDA |
| --- | ---: | --- | --- | ---: |
| Q5_K / Q6_K | 64 | 10 + 1544 + 642 | 13 + 855 + 544 | 1.56 |
| | 512 | 23 + 2020 + 1088 | 17 + 1104 + 922 | 1.53 |
| | 2048 | 24 + 2755 + 2496 | 16 + 2303 + 1973 | 1.23 |
| | 8192 | 50 + 7861 + 10745 | 34 + 6619 + 7129 | 1.35 |
| IQ3_S / IQ3_S | 64 | 9 + 1154 + 494 | 10 + 563 + 402 | 1.70 |
| | 512 | 23 + 1669 + 915 | 17 + 1413 + 746 | 1.20 |
| | 2048 | 24 + 2920 + 2293 | 16 + 2380 + 1725 | 1.27 |
| | 8192 | 50 + 8673 + 10210 | 34 + 6743 + 6531 | 1.42 |

- **Few rows** are bound by the weights' loads and decoding: a step's words are decoded as they
  arrive, one step ahead, where CUDA's kernels have two or three stages on their way.
- **The tile** (`--tile`): items of 32 pairs are as fast as 16 from about 128 rows and faster from
  512; 64 are fastest for gate and up from 2048 rows, on the RTX 4070 and the RTX 3060 alike. For down
  32 stay as fast as 64 or up to 11 % faster up to 8192 rows. So the limits are CUDA's.
- **Without cooperative matrices** (`ARES_TEST_VULKAN_PLAIN=1`, the tiles in shared memory, f32 sums)
  the same launches take 1.8 to 2.9 times as long: 23 + 3726 + 2368 at 512 rows and 50 + 22216 + 19355
  at 8192 (Q5_K / Q6_K).

**Accuracy.** Every type in both roles is within the 2e-3 (relative rms) CUDA's tests allow: 4e-4 to
7e-4 for most. In the made-up model's layers (`every_layer_of_wide_steps_matches_the_reference`) the
experts are 1.65e-2 from the reference, as on CUDA.

**AMD's compiler.** No AMD card was at hand. Mesa's RADV 26.3.2 over Mesa's own shim of a kernel driver
(`src/amd/drm-shim`, `AMDGPU_GPU_ID=gfx1201`) compiles all 280 kernels for a pretended RX 9070 XT, with
no register spilled, and the kernels on tiles for an RX 6800 and a Renoir APU. It runs nothing, so it
says nothing about results or speed. What it shows: a workgroup of 64 pairs takes 37 to 39 KiB of
shared memory, so a compute unit (64 KiB) holds one of them, and two of the kernels of 32 or 16 pairs
(at most 30 KiB). `--tile 32` against `--tile 64` on such a card tells whether the limits should differ.

### The block scores of a prompt

With the experts done, the indexer's block scores were the largest kernel of a 16 864-token prompt of
the 35B on the RTX 4070 (`--step-profile 1`): 2.67 of 9.50 s of kernels, and they grow with the square
of the prompt, since every row read the keys of all blocks before it. `q4_scores_rows.comp` reads each
key once for eight rows. The prompt went from 1466 to 1704 tokens a second (one run each).
