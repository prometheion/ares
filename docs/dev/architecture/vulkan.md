# Vulkan

`ares-vulkan` gives the same surface as `ares-cuda` (devices, buffers, ordered work, events,
kernels) on Vulkan 1.2 or newer. Its kernels are GLSL compute shaders (`crates/vulkan/shaders/`)
held to the same references and tests as CUDA's. It is the backend for every GPU that the CUDA
build does not run ([overview.md, "Scope"](overview.md#scope)).

- The server takes Vulkan devices with `--backend vulkan`, or where the CUDA driver reports no
  device of a class the build runs, and where the driver is older than the build needs
  (`ares_cuda::DRIVER_NEEDED`: the toolkit's major version, 13 at least; a warning names both
  versions).
- A build without the CUDA toolkit builds `ares-cuda` without kernels (it refuses every CUDA
  device), so a machine without `nvcc` builds the server for Vulkan.
- The shader compiler (`glslc`) is needed to build, not to run; `build.rs` compiles every
  `shaders/*.comp` and the generated variants, and lists them in `shader_images.rs`.

Per-GPU numbers: [`experiments/vulkan-kernels.md`](../experiments/vulkan-kernels.md),
[`vulkan-mixture-kernels.md`](../experiments/vulkan-mixture-kernels.md),
[`vulkan-step.md`](../experiments/vulkan-step.md),
[`qwen4-35b-vulkan.md`](../experiments/qwen4-35b-vulkan.md).

## The device layer

### Launches

Kernels take buffer addresses and sizes in push constants, as CUDA kernels take pointers. There
are no descriptor sets, so a launch needs no descriptor write: shapes are data, as on CUDA.

### Streams and submissions

A stream records commands into a command buffer and submits them in batches. Recording a launch
costs under a microsecond; submitting each launch alone would cost about ten.

| Rule | Value |
| --- | --- |
| Batch size | 256 commands (`DEFAULT_BATCH`) |
| Start of a run of work | a batch opened after a host-requested submission (an event, a flush, a wait at the end of a step) while the device has finished the stream's work is submitted after 16 commands (`FIRST_BATCH`); each next one after twice as many, up to 256. The device waits for 16 commands at a step's start, not 256 (#134) |
| Device time per batch | bounded by `SUBMISSION_BUDGET` (0.5 s, a quarter of Windows' TDR) at the cost per command measured last (#255) |
| Until a batch of the current run is measured | at most 16 commands a batch |

**Why the time bound.** A driver ends a submission that runs too long and loses its work: on the
Arrow Lake iGPU (i915, 20 s) every prompt step of 16 rows or more of the 27B ran past it in
batches of 256 and answered garbage (a 64-row step takes 18.8 s there).

- Each batch measures its device time with two timestamps (its start, once earlier work has
  finished, and its end). The cost per command rises at once and falls a quarter of the way per
  batch.
- The timestamps are optional there: a device whose queue writes none has batches without this bound.
  Timed events need them (`Event::timed`), and with those a mixture (the price of an upload), the
  drafters and the choice of kernels at load: such a device is refused by name.
- The host records far ahead of the device, so the cost measured last is of earlier work. Hence
  the 16-command cap until the current run has a measured batch: a prompt step after light decode
  steps would otherwise go out in batches of 256 at the decode's cost.
- **A step of a prompt takes at most 5 s on unified memory** (`RuntimeConfig::longest_step`,
  `rows_in_reach` in `crates/runtime/src/conductor/measure.rs`, #255): it is measured at the start
  of a context and does not follow its depth, and it never goes below 16 rows (`FEWEST_BOUND`). The
  measurement climbs from 16 rows by doublings to the first size that passes the bound, so none of
  its steps takes more than twice as long, and prompts are read in steps of the size before. The
  log names them. A mixture is bound too: its step goes out layer by layer, so no driver ends it,
  but it holds the other requests as long, and a row of the 35B costs 21 ms in a step of 128 and 19
  in one of 1024. Cards have no bound: what takes a mixture's step seconds there is the drive.
- Not covered: one command that alone outlasts the timeout. The load warns when a measured step
  takes 5 s or more all the same (`long_step_warning` in `crates/server/src/load/start.rs`).

### Barriers

Kernels take addresses, so a stream cannot see which commands depend on which: **it puts a
barrier before every command.**

- The barrier's source is the stages and writes of the commands since the last barrier (kernels,
  copies or both), not every kind, so a driver that acts on the source does no more than the work
  needs. On RADV that matters only on a queue that can draw (a copy source adds a colour and depth
  cache flush, `radv_src_access_flush`). The engine opens a compute-only family where there is
  one, and RADV's compute queue drops those flushes anyway (`ac_get_reduced_barrier_flags`). Other
  drivers are not checked.
- Every barrier on RADV waits for the compute work and writes back and invalidates L2.
- A caller that knows a command does not depend on the ones since the last barrier says so
  (`Stream::next_independent`, a no-op on CUDA): the command gets no barrier and runs beside them.
  The products of one input into several outputs are marked so: 4 barriers fewer a recurrent
  block, 3 an attention block.

### The step profile

`src/profile.rs`, the server's `--step-profile <STEPS>` (#134). On a device whose streams take a
profile (`Device::profile_streams`), a top-of-pipe timestamp follows every barrier and a
bottom-of-pipe one ends every batch.

- `Stream::take_profile` gives: the time from each barrier to the next, by the kernel after it;
  the time between two batches (the device waiting for the host); the time before the first
  command (between steps); the submissions with the host's time in `vkQueueSubmit`, and the host
  waits.
- The barriers' own time is not split out: the shortest kind of command bounds it from above.
- No bottom timestamp sits inside a batch: RADV writes one through an end-of-pipe event and makes
  the next barrier wait for it (`radv_CmdWriteTimestamp2`), which an unprofiled step does not do.
  (The first version framed every command so; its numbers in `vulkan-step.md` are of that version.)
- The runtime's device threads add the host's recording time (record upload and page-table
  changes; model and sampler commands), its waits and the conductor's time between steps, and log
  a line every `STEPS` steps (#182: a line whose recording is mostly submitting points at the
  driver).
- A kernel is named by its shader (the image's name in `shader_images.rs`, its variant after `#`),
  its entry point where not `main`, and its specialization constants.

`ARES_TEST_VULKAN_STEP=<levers>` (the server's; `ares_vulkan::turn_off_step_levers`) turns off
step levers by name to time each with one build: `barriers` (every source in every barrier),
`batches` (every batch 256 commands), `independent` (no command runs beside another), or `all`.
Results are the same either way.

### NVIDIA's driver profiles running pipelines

NVIDIA's own driver (seen with 620.85.02) takes a profile of each busy compute pipeline once a
process: for 1.2 to 1.5 s it runs the pipeline 3.5 to 4.5 times slower, then puts a rebuilt one in
its place that is up to 2.5 % faster (#533;
[`experiments/vulkan-pauses.md`](../experiments/vulkan-pauses.md)). A prompt that meets it takes
0.1 to 4.7 s longer. The engine does nothing about it:

- **Whom it meets.** Only NVIDIA cards that run through Vulkan: AMD's and Intel's drivers are
  others, and the NVIDIA classes the CUDA build runs go through CUDA, whose kernels keep their speed.
- **When.** Once for each pipeline that runs much, from about 4 s of work on, so in the first
  minutes after a load. When the driver begins varies from start to start.
- **How to tell.** A line of `--step-profile 1` has a few kernels at about four times their usual
  time and the others as ever, at full clocks; the process has a thread `[vkrt] Analysis` that is
  busy while the card is. `vk_steady_bench` (`crates/vulkan/examples`) shows it without a model.
- **What does not stop it.** `VK_PIPELINE_CREATE_DISABLE_OPTIMIZATION_BIT`, capturing the
  compiler's statistics, a pipeline cache of one's own, pipelines from binaries
  (`VK_KHR_pipeline_binary`), `VK_NV_device_diagnostics_config`. The driver documents no switch.
- **What does.** Shader objects (`VK_EXT_shader_object`) are not profiled: with every kernel made
  as one, 18 of 18 prompts were within 1.1 %. That would be a second way to make and bind every
  kernel, for one driver, so it is not built.

Anything measured on a device can meet such a moment, on any vendor's (another program's work, a
clock on its way up). So what is measured at load is measured in passes, not in rounds one after
another (`ares_core::timing::Least` and `in_passes`): [the layouts](devices.md#weight-layouts-measured-at-load)
and [the price of a step](speculation.md#the-price-of-a-step-is-a-table).

### Queues and devices

A device has one queue, so its streams do not run concurrently. Separate devices have no events
between them: data between devices goes through the host.

### Subgroup width

The kernels are written for subgroups of 32 or a multiple (the tile kernels for exactly 32; the
sampler and the first kernels for any width of at least 8). **The width comes from what the
device reports** (`choose_width` in `instance.rs`), never from its name.

| Device | Pipelines |
| --- | --- |
| One width (NVIDIA's 32) | run it; require none |
| A range (`VK_EXT_subgroup_size_control`), e.g. Intel ANV (SIMD8/16/32 per shader), AMD (32/64) | every pipeline requires a width: its own where 32 or a multiple (AMD's 64), else 32, else its own for kernels that take any width. Full subgroups are asked where the device can promise them (`computeFullSubgroups`) and the workgroup (read from its SPIR-V) is a multiple |
| Own width not 32 or a multiple | require 32 where possible; the tile kernels require 32 on their own |

- Why require on ANV: with SPIR-V 1.5 `gl_SubgroupSize` still reads 32 while a narrower
  pipeline's subgroups miss lanes, which breaks the kernels' clusters of 32 and warp numbering
  (read from Mesa's source; not yet seen on a device, #42).
- A width is requested only where it is in range and every workgroup fits in
  `maxComputeWorkgroupSubgroups` subgroups of it.
- A device that picks widths and can require none is refused for the weight, layer and attention
  kernels by name; a device that cannot run what a kernel needs is refused for that kernel.
- Which width is faster on RDNA is not measured (#42); until it is, the rule stands and the
  width is no measurement at load. What a tester of an RX 6000 to 9000 would run for it:
  `vk_mmvq_bench` and `vk_attention_bench` with `ARES_TEST_VULKAN_SUBGROUP=32` and `=64`, and a
  decode of the server with each. llama.cpp takes 32 for its attention and its matrix products
  there (`docs/dev/studies/llama-cpp-vulkan.md`, 4).

**Narrow warps** (#256, `shaders/warp.glsl`, `module::warped`). A lane of Intel's GPUs has 32
registers' worth of 32-bit values in a subgroup of 32, 64 in one of 16 and 128 in one of 8, and the
decode kernels, written for the 32 lanes of a cluster, spilled hundreds of them.

- These kernels have a second form (`-DARES_NARROW=1`, the list `NARROW` in `build.rs`) whose warps
  are the pipeline's subgroups of 16 or 8, each with output rows, heads or hidden values of its own:
  a workgroup then does more units, and what 32 lanes must exchange goes through shared memory.
  They are the weight kernels (`mmvq`, `mmvf`, `mmvx`), the experts' decode kernels, the attention's
  items, the convolution, the head norms and the attention's preparation. The delta rule has
  clusters of at most 8 lanes, so its one form runs at every width (`Lazy::new_clusters`).
- **The compiler's statistics choose** (`VK_KHR_pipeline_executable_properties`): the wide form is
  made first; where the driver says that it spilled registers and the device can require narrower
  subgroups, 16 and then 8 are made until one spills none. The widest without spills was the fastest
  or as fast for every weight type but the 16-bit floats at four rows. The kernels of one weight
  type take the width of its one-row kernel, since the order in which lanes add up shows in the last
  bits, and a row must not depend on how many rows a step has.
- A device of one width, or of 32 and 64, has no narrow widths (`narrow_widths`): NVIDIA and AMD
  make the wide form and nothing else, whose SPIR-V is what it was before there was a second.
- The narrow form reads the 2-byte aligned blocks in whole words and shifts them, one message where
  the wide one takes two or eight, so a buffer of such a device has 16 bytes behind its end
  (`memory::TAIL_BYTES`), and a table lookup of the 4-bit codebooks answers for a whole byte.
- The load log names every Vulkan device's driver, the width its pipelines require, the range a
  pipeline may require, whether the tile kernels require 32 apart, and its cooperative matrices.

**Test switches** (`ares_vulkan::test_devices`; the server takes the subgroup, plain and check switches too, with a warning):

| Switch | Effect |
| --- | --- |
| `ARES_TEST_VULKAN_SUBGROUP=<n>` | require width `n` in every pipeline where the device can run it (devices that cannot are skipped; 16 and 64 on NVIDIA); also on a one-width device, so the required-width path runs there. 16 or 8 on a device with narrow warps is the width of the kernels that have the form, whatever the statistics say; the others keep 32 |
| `ARES_TEST_VULKAN_NO_DOUBLES=1` | hide `shaderFloat64`, so the sampler runs on its doubles made of 64-bit integers |
| `ARES_TEST_VULKAN_PLAIN=1` | hide the cooperative matrices, so the paths without them run |
| `ARES_TEST_VULKAN_CHECK_MATRICES=1` | check the cooperative matrices against the host at load on every device, also where the gate trusts the driver, so the check runs on the cards there are (`ares_vulkan::check_cooperative_matrices`) |
| `ARES_TEST_VULKAN_DEVICE=<name>` | pick a device by name; also lists CPU devices, which the engine never uses (lavapipe: width 8 by default, 4 or 16 with `LP_NATIVE_VECTOR_WIDTH`, never 32, and 32 KiB of shared memory, so it runs only the first kernels; tests that need more skip it with the reason) |

### Cooperative matrices: which drivers

A device's cooperative matrices (`VK_KHR_cooperative_matrix`) are used only where its driver and
architecture are not known to fail with them, and are checked against the host where they are
not known to be right. **The verdict comes from what the device reports** (`gate.rs`,
`MatrixGate`), never from its name: the vendor id, `VkDriverId`, the subgroup range, and the
properties each architecture shows in (`VK_AMD_shader_core_properties`,
`VK_NV_shader_sm_builtins`, `VK_EXT_shader_float8`, the integer dot product's accelerated bits).
The classes and the drivers' faults are llama.cpp's (`get_device_architecture`,
`ggml_vk_khr_cooperative_matrix_support`, `ggml_vk_integer_dot_broken`; `THIRD-PARTY-NOTICES`);
the split of the later NVIDIA cards from Turing and the check at load are Ares's.

| Driver | Architecture | Verdict |
| --- | --- | --- |
| NVIDIA's proprietary driver | after Turing (`shaderWarpsPerSM` not 32): the RTX 30 and 40 cards, where the kernels ran; later cards by the same property | trusted |
| NVIDIA's proprietary driver | Turing (32 warps per SM) | checked at load: NVIDIA's compiler has miscompiled coopmat1 attention there (llama.cpp avoids it) |
| NVK, and NVIDIA's without the SM builtins | any | checked |
| AMD's proprietary driver, AMDVLK | GCN, RDNA1, RDNA2, or not told | off: the driver reports them on every GPU; the units exist from RDNA3 |
| AMD's proprietary driver, AMDVLK | RDNA3, RDNA4 | checked |
| RADV and other AMD drivers | any | checked |
| Intel's Windows driver | Xe1, discrete (Arc A-series) | off: it fails llama.cpp's backend tests with them (Ares is Linux-only; the fact stays in one place) |
| Other Intel drivers (ANV) and Xe1 integrated | any | checked: Arc output corruption is reported against llama.cpp (#31828, #34341) |
| Qualcomm | not Adreno with matrix units (`VK_QCOM_cooperative_matrix_conversion`) | off: only Gen 6 and later run them right and fast |
| Qualcomm | Adreno with matrix units | checked |
| Every other (Apple, ARM, lavapipe, ...) | any | checked |

**Off** gives the device an empty list of shapes, as `ARES_TEST_VULKAN_PLAIN` does: the extension
is not enabled, and every prompt kernel takes the tiles in shared memory. **Checked** and
**trusted** use the shapes as reported; the log line of each device says which and why
(`cooperative matrices 16x16x16 F16*F16+F32=F32 (...)`, or `cooperative matrices off: ...`).

The architecture classes: AMD by the subgroup range (none: GCN; 64 only: GCN; 32 to 64 with 20
wavefronts per SIMD: RDNA1, with float8: RDNA4, with the mixed signedness dot product
accelerated: RDNA3, else RDNA2), Intel by the least subgroup width (16: Xe2, and Xe3; 8 with the
signed dot product accelerated: Xe1), NVIDIA by the extension and the warps (no extension: before
Turing; 32 warps per SM: Turing; more: after Turing), Qualcomm by the conversion extension.

**The check at load** (`prefill/check.rs`). On a checked device `Prefill::load` multiplies one
problem on each matrix path the device has, before the family is chosen, and compares it with the
host's product. A path that is wrong is not used; the load's probe then races the cooperative
tiles against the tiles in shared memory as before, and on a checked device a probe that cannot
run means the tiles (on a trusted one it keeps the matrices).
- *The problem* is fixed and the same on every device: a Q4_K matrix of 160 rows of 1024 values
  (rows scaled by 2^((row mod 7) - 3)) times 80 rows of activations (scaled by
  2^((row mod 5) - 2)), made by a xorshift generator. That is two whole tiles and a partial one
  of weight rows and a whole and a partial one of activation rows: partial tiles are where
  drivers have failed (llama.cpp #35067). The reference is the host's: the weights as
  `ares_quant::dequantize` decodes them, f64 sums; the int8 path's reference uses the activations
  as `ares_quant::act::dequantized` gives them. The reference is the host and not the tile
  kernels because a driver whose compiler is wrong may be wrong in both families.
- *The limits* are two per path: an element's error in units of its magnitude (the sum of its
  absolute products) and the rms error in units of the rms of the results.

  | Path | element | rms | what it allows |
  | --- | --- | --- | --- |
  | f16 with f32 sums (`mm_f`) | 2^-6 | 2^-9 | the weights and activations rounded to f16 |
  | f16 with f16 sums (`mm_h`) | 2^-4 | 2^-7 | plus the partial sums of 64 in f16 |
  | int8 (`mm_q4_K`) | 2^-10 | 2^-12 | only the f32 rounding of the scaled sums |

  `Outcome::worst` is the larger of the two errors over their limits (1.0 is the limit). A value
  that is not finite, a result of the wrong length, or a check that cannot run fails (`worst`
  infinite). Both f16 kernels pass or fail together: they share the loads and stores. The
  result buffer is filled with NaNs before each kernel, so that an element a kernel does not
  write fails as not finite instead of keeping the value an earlier kernel left there.
- *A check that cannot run* (a launch or a read failed) counts as failed, and the error's text
  is in the log line. A lost device is not that: the error ends the load, because the matrix
  kernel may be what lost the device.
- *The log* (`products_line`) says per path how far it was from its limit
  (`cooperative matrices checked at load against the host: f16 at 3 % of the limit, int8 at 1 %
  of the limit`), or that it failed and what serves instead (the f16 kernels are named only
  where the device has them, and as running on the tiles where the probe picked those).
- *The device layouts' kernels* need no check of their own: they load only where
  `check_register_operand` and `check_near_operands` pass, which already run real products
  against an expected result, and only where the f16 path passed.
- *Cost*: about 13 M multiply-adds on the host and three small launches at load; under 1 MiB
  of transient buffers, freed before `load` returns. Nothing on a trusted device.

**The integer dot product** is refused for the weight kernels on Turnip (Mesa) on Adreno 6xx
(the top byte of the device id is 6): it computes the packed 8-bit product wrong (Mesa work item
17155). Ares has no weight kernels without it, so such a device is refused by name.

**Not ported from llama.cpp**, for want of a counterpart:
- The AMD large-tile rules (`ggml_vk_amd_large_tile_supported`): Ares has one cooperative tile
  (64 weight rows by 64 activation rows). If a second is ever added, a timing probe at load
  chooses it, as it does the family.
- Intel's Windows specialization constants and warptiles: Windows-only and tied to llama.cpp's
  shaders.
- Turing's coopmat1 attention bug: Ares has no attention on cooperative matrices. A future one
  must read `Physical::architecture` and stay off on Turing.
- Coopmat1 attention's need of full subgroups: no such kernel.

### Exact division

Divisions whose result must equal the CPU's bit for bit (the scales of quantized activations, the
attention rows' codec, the sampler) use `div_rn` in `common.glsl`: the quotient corrected to the
nearest float by its remainder, computed exactly from `precise` products and sums (Dekker's
product) on operands brought to [0.5, 1). **No GLSL `fma`**: a shader cannot make it fused
(glslang never marks it `NoContraction`, Vulkan defines its precision as a multiply and an add,
Mesa splits it unless the driver keeps it), and split, about one quotient in eight came out an ulp
off. `src/division.rs` models both on the host. The sampler's `ddiv` is the same in double
precision.

### Host memory

Page-locked host memory takes CUDA's calls (`PinnedBuffer`, `HostRegistration`, `copy_from_host`,
`copy_to_host` with any pointer into it). A range is imported into every device open when it is
locked (`VK_EXT_external_memory_host`), and a process table turns a host address into its address
on a device, like CUDA's portable memory.

**Memory for one device is the driver's** (#182). A `PinnedBuffer` made where its device is the
only one open, or asked for one device (`PinnedBuffer::for_device`,
`ares_gpu::HostDevice::pinned_for_device`: the prompt cache's checkpoints and pages, the host's
embedding table and stages), is host memory the driver allocates and the host maps, entered in the
same table. Why:

- On RADV an import costs every submission: with buffer device addresses on, RADV names every
  allocation that is not the device's own in each submission, and amdgpu looks up every page of
  every imported buffer again (`amdgpu_cs_parser_bos`). After a long sequence locked a GiB of
  checkpoints, a one-row step spent 100 ms of host time in its submissions. Memory the driver
  allocates without export is the device's own (`AMDGPU_GEM_CREATE_VM_ALWAYS_VALID`) and in no
  list. NVIDIA's driver shows no such cost.
- A `HostRegistration` of the caller's memory and a `PinnedBuffer::shared` (the step record) stay
  imports and still cost every submission on RADV
  (`a_submission_costs_the_host_no_more_with_much_memory_locked_for_the_device`).
- **Direct I/O fails on the driver's mapping on amdgpu** (`EFAULT`: TTM maps it `VM_IO |
  VM_PFNMAP`). `ares-store` then carries the prompt cache's pages through a 1 MiB transit buffer
  per thread, still with direct I/O
  (`direct_io_on_memory_pinned_for_the_device_works_or_fails_with_efault`). NVIDIA's mapping takes
  direct I/O as it is.
- A read-only mapping (a model file mapped read-only) is refused by name where the driver does not
  import it (NVIDIA pins for writing). Nothing registers such memory today.

**AMD's drivers take no host pages at all** (#438, #345). On RADV, AMDVLK and AMD's proprietary
driver (told by `VkDriverId`, 3, 2 and 1; `Device::host_rule`, logged at load as `device N: host
memory: ...`) amdgpu looks up every page of every imported host allocation again at each
submission, so the more is imported, the longer each step waits: the 35B's step took 24.2 s on an
RX 9070 XT with its RAM tier imported. Such a device is told by `HostRule::Allocate`, and what
the rule changes:

- A `HostRegistration` of the caller's pages is refused by name (`Error::Unsupported`, which
  names the rule); `HostDevice::imports_host_pages` (`ares_gpu`) is false, and the callers that
  lock their own pages ask the device for memory instead, `HostDevice::allocated` /
  `PinnedBuffer::allocated`: memory the driver allocates (`HOST_VISIBLE | HOST_COHERENT`, cached
  for the CPU where the driver offers it), mapped by the host, used at the address the driver
  mapped it at. The buffers of the engine's allocations are in every submission's list of
  buffers (RADV keeps one list of all of them where buffer device addresses are on, as the
  engine has them), the driver's memory among them; what differs is that such a buffer is an
  ordinary one of the driver, which needs no lookup of its pages, where a userptr buffer (an
  import) is faulted in again at each submission.
- **The expert tier** is the memory of the pieces (`ExpertPiece`, one allocation each, the size
  the books take) instead of pages of one reserved range: the tier's region is address space
  only, and a piece found at its own address (`HostRegion::at`, `Locked::elsewhere`). A piece
  given back is freed (`gate::retire`) and not made again by the same pages; what the driver
  cannot allocate is `StoreError::NoRoom`, as a limit is. `--ram` books a piece before it is
  allocated, the host-heap cap (#369) bounds the same bytes as before, and the tier stays
  elastic.
- **The far pool** is one allocation of the driver's memory for each piece, holding the piece's
  slots of all attention layers one after the other (`ContextRegion::lock_piece`); the table of
  the pieces holds each layer's address inside it, the shaders read it as before. A piece the
  driver has no room for is `ContextShort`, the context shorter, not an error of the step.
- **Reads into such memory** with direct I/O fail with `EFAULT` as for the driver's other
  mappings (above), so the reader (`ares-io`) goes through a buffer of its own for these
  (`Stats::bounced`; the log says once that the reads into the tier go through a buffer).
- **Resident memory**: amdgpu maps the driver's host memory `VM_PFNMAP`, which the resident set
  does not count (expected, not yet measured on an AMD card: `the_rss_counts_the_drivers_host_memory_as_the_rule_says`
  is the test), so it is added to the process's own memory where the books follow the machine
  (`ares_vulkan::host_bytes_outside_rss`, `Meminfo::own`); otherwise the tier's growth would look
  like another program's. NVIDIA's driver counts it, twice (shmem and file pages,
  [the measurement](../experiments/vulkan-amd-host-memory.md)), and the rule says so for it.
- **Several devices** do not share such a tier: the other cards cannot read a piece the AMD
  device made, so a RAM tier of experts over several devices is refused by name where one of them
  takes no host pages (`one_tier_reachable`), and every mixture has one, however small. A load
  that was left to choose (no `--split`, no `--devices`) takes one device then and logs why
  (`hold_and_spread`, `one_device_for_ram_tier`); one that named its split or devices is refused
  with the options that would work (`--split single`, or `--devices` with one device).
- **Pinned buffers of the model** (`PinnedBuffer::new`, about 40 sites: the expert store's host
  shares, the boards, the inboxes, the read-backs) are the device's own memory
  (`PinnedBuffer::for_device`) on such a device, however many devices are open: only that
  device copies from them, and an import into it would cost every submission on it. The one
  buffer that every device thread reads, the step record (`HostDevice::shared_pinned`,
  `PinnedBuffer::shared`), is an import into each device that can import at all
  (`Device::can_import_host`): it is a few hundred bytes a step, and a device left out would
  copy from it by no address.

`ARES_TEST_VULKAN_HOST_PAGES=allocated` (a test switch, not an option) makes any Vulkan device
take this path; `imported` makes a device that can import take host pages even where its driver
is AMD's (the comparison with the rule and the benchmark of imports); any other value, and
`imported` on a driver without `VK_EXT_external_memory_host`, leaves the rule to the driver. The measurements on the RTX 4070 (where both paths
are possible) are in [vulkan-amd-host-memory.md](../experiments/vulkan-amd-host-memory.md); the
AMD side is checked by the testers of #345.

### Where device memory lives

`src/placement.rs` (#134). A device buffer takes the first device-local type the CPU cannot map,
never a protected type or AMD's uncached one. The choice is the same on RADV with and without
resizable BAR (held by host tests on RADV's tables). That is no promise of video memory: RADV asks amdgpu
for "video or system memory", amdgpu puts a new buffer that does not fit in the free video memory
of that instant into GTT (whole, evicting nothing) and never moves it back; memory freed a moment
earlier comes back from a worker after unmapping. (The layout chooser's probe freed just before
the weights' arena could leave all weights in system memory for the life of the process.)

So an allocation of fresh memory of 32 MiB or more:

1. waits, while the budget shows less free than it needs, for memory the driver is still giving
   back (until the heap has room, nothing came back for 0.5 s, or 5 s in all);
2. is checked against the kernel's count of the process before and after (DRM fdinfo,
   `drm-total-<region>` against `drm-resident-<region>`; on older amdgpu `amd-requested-<region>`
   against `drm-memory-<region>`);
3. if the kernel placed most of it elsewhere, is freed and made once more after nothing came back
   for 0.5 s; if the card truly lacks room (RADV's budget can show up to 256 MiB too much: it
   rounds video memory up to 256 MiB), the second one is kept with a warning.

The server logs each such allocation at debug level (a warning where it went to system memory),
the heaps and types at open, and after the load the driver's and the kernel's count per heap and
region, and warns by name where memory allocated for the device lives in system memory
(`crates/server/src/load/placement.rs`). `VK_EXT_memory_priority` would not help on RADV: it reaches the kernel only through a
submission's lists, which RADV's per-process buffers are not on.

### Unified memory

A device is taken to share the system's memory when it is an integrated GPU (`VkPhysicalDeviceType`;
Intel iGPUs, AMD APUs): `Device::unified_memory`, `ares_gpu::Device::unified_memory` (#207). Its
device-local heap is system memory, so a large allocation neither waits for memory given back nor
is made twice, and nothing counts as displaced (the kernel's resident count there is only what was
touched yet).

**One pool in the plan** (`crates/server/src/load/pool.rs`, #207). The driver says of the heap what
the machine has available (ANV: nine tenths of it), and the machine says the same of its RAM. A load
counts it once: the pool is the smaller of the two, less the machine's headroom. The device's part
of it is what remains after the host's share, a quarter, or `--ram` where it is named (at most
half); `--vram` names the device's part itself and the host has the rest, at least an eighth of
the pool for what the engine page-locks (a cap larger than the pool is the whole pool but for
that eighth). The cap on page-locked memory is worked out twice: before anything is
planned, from the model file's size (`HeapCap::of_held`); and from the plan itself, which the
budget then takes (its weights, step and state, the indexer's keys and the near pages of a dense
model; a mixture's part less its spare, which is counted from the room the placement leaves the
experts, a tenth of the experts counted for their rounding). So device and page-locked memory together never pass the pool's bytes, and
a plan that does not fit is refused at the plan. A mixture whose experts fit the device's part
has all of them in slots and none in the tier in RAM, which is planned with the experts no slot
holds. Another device of the same load with a host heap of its own (a discrete card, or a host heap
that is not the device's own) keeps its cap: the smaller of the pool and that heap holds at both
times. Past the cap of a pool a mixture's tier has no ordinary RAM, as it has past a heap of the
card's own ([host memory](host-memory.md)): that RAM is the device's in the plan. So
`Budget::cut_to` cuts the limit itself there, and the context's plan counts none
(`KvRam::ordinary`). What other engines of the process booked is not subtracted from the pool: its
bytes come from what the machine has available now, which their memory has already lowered.

### The largest buffer

`maxBufferSize` (VK_KHR_maintenance4), at most `maxMemoryAllocationSize`, is read at open
(`Device::max_buffer_size`; Mesa's ANV reports 4 GiB on an iGPU of 46 GiB, NVIDIA 1 TiB). A larger
buffer is refused by name before the driver is asked (#257).

- An arena larger than that is an `ares_gpu::Arena`: one range of offsets over buffers cut where a
  tensor begins, each under the limit, so no tensor spans two (two buffers' addresses are not
  contiguous). A single tensor above the limit is refused by name. On CUDA, and under the limit,
  it is one buffer.
- Both pipelines' weight arenas are `Arena`s (`dense/load.rs`, `mixture/load.rs`; the 27B's
  6.4 GiB are two buffers on ANV). A matrix rearranged into the device layout takes its file form's
  moment at the end of the arena only where that lies in one buffer, else in a scratch buffer.
- K and V pages are one buffer per device: the plan holds the pool under the largest buffer
  (`plan::pages_that_fit`), so the iGPU's default context is what 4 GiB of pages hold, and a named
  context past it is refused. The mixture's pool of K/V and the indexer's keys likewise
  (`plan::buffer_near`, `plan::buffer_key_pages` in `load/mixture.rs`, #322): the near pages
  yield to the keys of the context wanted (to half of the buffer where those alone pass it), the
  keys are bound beside them, and a named context past it is refused by name.
- The expert slot pools (#322): a pool of slots is one buffer, and the expert kernels address a
  layer's slot as one base plus slot times stride, so `Tier::plan` cuts the layers of one slot
  size into several pools of whole layers, each under the device's largest buffer
  (`StoreConfig::largest_buffer`, `expert_store::cut_pools`). Slot moves and loans stay within
  a pool (a loan takes a piece of each), and `batch_rows` counts the pieces the same way. A layer
  whose slots alone pass the limit gets the slots one buffer holds, and the log says so; where
  pools are cut the log names their buffers (`device N: the expert slots lie in K buffers`). The
  transit pool stays under the limit too. The default step's scratch is bound by it
  (`step_rows`). On RADV's 4 GiB a 35B with 10 GiB
  of slots on a 16 GB card has several pools: at least one for each size of slot, more where a
  size's layers pass 4 GiB together.
- A test switch, `ARES_TEST_VULKAN_MAX_BUFFER=<bytes>`, gives every device that largest buffer, so
  the paths above run on a card with a large one (NVIDIA's 1 TiB).
- A test switch, `ARES_TEST_VULKAN_HOST_PAGES=allocated`, makes every device take host memory the
  way AMD's drivers do (#438: `Device::host_rule`): no import of the host's own pages, only
  memory the driver allocates, so the paths of an AMD card run on the NVIDIA cards here.
  `imported` does the reverse on an AMD card, for the comparison. Anything else counts as unset.
- The DFlash drafter's weights (1 to 2 GiB) and the recurrent state of the slots (about 150 MiB a
  sequence for the 27B, times `--parallel`) are single buffers that stay under it unless
  `--parallel` is in the twenties.

### Two devices (the mesh)

No direct route between two cards works on this machine's driver: an exported allocation is
imported by the other card without an error and carries no data. Worse, the import is memory the
importer already holds for something else, so a probe that wrote through it corrupted that memory.
**The owner writes and the importer reads** (`Shared::exported`). Sums go through host pages both
cards import, at the speed of CUDA's host route. Direct routes are built and untested for lack of
hardware.

A split by layers hands its rows over on the best route each pair of neighbours has; a mesh finds it
by a real exchange when it is made, and the load log names it (`link 0 -> 1: rows go ...`):

| Route | Needs | Which cards |
| --- | --- | --- |
| Straight into the other's memory (`Peer`) | memory exported by one driver and imported by the other | RADV between two AMD cards may have it; none here |
| Host memory both reach (`Host`) | host pages both import, and semaphores one shares with the other (one driver) | two NVIDIA cards |
| The host copies (`Staged`) | nothing | everything else: an AMD card beside any other (AMD's drivers take no host pages, #438), and cards of two vendors, whose drivers share no semaphore |

On the staged route the sender copies a parcel into a host buffer of its own, the receiving
device's thread waits for it, copies it into a buffer of its device and enqueues the rest. The
sender's thread goes on meanwhile (`Links::receive` waits outside the lane's lock), so the devices
still work on different groups of a prompt at once. `ARES_TEST_VULKAN_HOST_PAGES=allocated` puts
the cards here on it: the 27B read prompts and replied within what two loads of the other route
differ by ([vulkan-cards.md](../experiments/vulkan-cards.md#two-cards)).

### Driver crashes at exit

The NVIDIA driver (615.78) has crashed at process exit with devices still alive, and while
destroying a device whose shader compiler thread was still working after hundreds of pipelines.
The tests never destroy their devices (`crates/model/tests/common/gpu.rs`); the engine needs the
same care at shutdown.

### Lost devices

A device is opened with `VK_EXT_device_fault` where it lists the extension and its `deviceFault`
feature (the vendor's binary dump, `deviceFaultVendorBinary`, is not asked for: nothing decodes
it). Qualcomm's own driver is left out: its `vkGetDeviceFaultInfoEXT` crashed on an Adreno 840
(llama.cpp #30649, `gate::fault_reports_safe`). The load log says per device whether it reports
faults. Enabling it changes no kernel and no submission: the GPU tests run unchanged with it on.

The device asks the driver (the counts, then the description, the address faults and the vendor
faults) only after it has been found lost, because the specification allows
`vkGetDeviceFaultInfoEXT` on a lost device only (VUID-vkGetDeviceFaultInfoEXT-device-07336; what
a driver does on a healthy one is undefined, and NVIDIA's answers `ERROR_UNKNOWN`). The question
is private to the device (`Device::lost_report` is its one caller) and the answer is a
`FaultReport`: `Unavailable` (no extension), `Empty`, `Unreadable` (the call failed) or the
report. The fields and their order are llama.cpp's
`ggml_vk_print_device_fault_info`. The text, for a write outside any buffer of the device layer:

```
the driver's fault report: "VM fault in a shader"; address faults: a write to an invalid address at 0x7f0012345678 (within 0x7f0012345000..=0x7f0012345fff), in no buffer of the device layer, the instruction pointer of the fault at 0x100200; vendor faults: "GCVM_L2_PROTECTION_FAULT" code 0x1f data 0x12
```

A read or a write is placed in the device layer's registry of buffers (`inside a buffer of 2.0
MiB at 0x7f0000000000 (offset 0x101000)`), which says whether the kernel ran past a buffer of
ours or elsewhere. A lost device is asked once (`Device::lost_report`), however many streams see
the loss.

**The error.** A submission or a wait that finds the device lost returns `Error::DeviceLost`,
which carries the report: `vkQueueSubmit failed: ERROR_DEVICE_LOST (-4); the driver's fault
report: ...`. The text starts as the plain code's did, so a search of the log finds it as before;
`code()` and `is_device_lost()` see it as before; the server's log has the full text (the engine's
failure is the error's `Display`). A submission put on a full host heap (#346) stays `HeapFull`,
with the report at the end of its detail. The calls that can see a loss take the report
(`CheckLost`): `vkQueueSubmit`, `vkWaitSemaphores`, `vkGetSemaphoreCounterValue`,
`vkWaitForFences` and the waiting `vkGetQueryPoolResults`. A device without the extension says
`no fault report (the device does not report faults)`.

The report is never provoked on the local cards (an out-of-bounds kernel or an endless loop
would take the owner's production down with it), and a healthy device is never asked for it: the
text is tested with synthetic driver structures, and the GPU tests show that a device opened with
the extension submits and finishes as before. Numbers of the gate, the check and the fault
extension on the RTX cards:
[vulkan-kernels.md, "The cooperative-matrix gate and device faults"](../experiments/vulkan-kernels.md#the-cooperative-matrix-gate-and-device-faults-440-441-2026-12-20).

## Kernels

### Weight kernels

| Family | Shaders | Types | Rows |
| --- | --- | --- | --- |
| Decode kernels, file layout | `mmvq_<type>.comp`, `mmvf_<type>.comp` (a shader per activation-row count 1 to 8, `-DARES_NB`) | all 28 | up to 8 |
| Device layout | `mml_repack.glsl` (rearranges into `ares_quant::layout`'s bytes), `mml_near.glsl`, `mml_wide.glsl` (per type and shape) | the twelve of CUDA's device layout | every count, from one row |
| Tiles on cooperative matrices, file layout | `mm_f_<type>`, `mm_h_<type>` (f16 paths with f32 / f16 sums: `mm_f16_core.glsl` and the decoders `mmd_<type>.glsl`); the int8 path for Q4_K only (`mm_q4_K.comp`) | every type | many |
| Tiles in shared memory, file layout | `mm_tf_<type>`, `mm_th_<type>` (generated from `mm_tile_head.glsl` and `mm_tile_core.glsl`) | all with a decoder | many, devices without cooperative matrices |
| Exact products | `mmvx.glsl` with `weight_value.glsl` | all 28 | few (see below) |

- The Q4_K decode kernel is restructured, not a port: a warp reads one block with consecutive
  weight and activation loads, a workgroup computes four output rows. (A straight port of CUDA's
  first layout was several times slower on both backends; the layout, not the backend, was the
  problem.)
- **One upload format serves both backends**: the device layout is rearranged by a shader into the
  same bytes as CUDA's, tested byte for byte against `ares_quant::layout`.
- The device layout's kernels use a table per device from a measurement at load, with CUDA's API
  (`coop_rate_*.comp` measures the matrices' own rate wherever the device has f16 cooperative
  matrices).

### Prompts without cooperative matrices

Intel's iGPUs, AMD before RDNA3 and older NVIDIA cards have no `VK_KHR_cooperative_matrix` (#216).
Their prompt products run the f16 paths on tiles in shared memory: the same push constants, grid,
tiles (64 weight rows by 64 activation rows), decoders and f16 activations as the cooperative
kernels, with the products of llama.cpp's `mul_mm.comp` (each invocation keeps 8 x 4 sums of
fused multiply-adds on f16 pairs).

| Kernel | Sums | Path | Note |
| --- | --- | --- | --- |
| `mm_tf` | each pair unpacked to f32, summed in f32 | `PrefillPath::F16` | |
| `mm_th` | f16 pairs, added to f32 every 64 values of K | `PrefillPath::F16Flush` | rounds after every product where matrix units round a sum of 16: about 1.6x as far from exact (0.09 % against 0.055 %), far below the decode kernels' 1 % |

- **Choice**: a probe at load (a Q4_K matrix of 1024 x 4096 by 256 rows, best of three): f32 sums
  within a third of the f16 sums' time serve, as `tensor_cores_full_rate` decides on cooperative
  matrices.
- **A device with both families** takes the faster for the f16 paths by the same probe with f32
  sums (`Kernels::prefill_family`, in the load log's line of products). The int8 kernel and the
  device layouts stay on cooperative matrices. A device whose cooperative matrices do int8 but not
  f16 keeps int8 for `Precision::Fast` (Q4_K; its other types take the f16 tiles).
- **Needs** f16 arithmetic (`shaderFloat16`, switched on wherever a device has it) and 38912 bytes
  of shared memory, no subgroup operation. So their pipelines require no width (`Lanes::Any` in
  `src/module.rs`) and the compiler picks the one that suits their registers: on ANV a required
  32 spilled the 8 x 4 sums and was ten times slower than the 8 it picks.
- **`mm_th` keeps f16 subnormals** (`DenormPreserve 16`): the activations are scaled below 1, so
  many products of small weights are that small, and ANV flushes them by default (the ternary
  types' sums were 1 to 5 % off). Used only where `shaderDenormPreserveFloat16` holds; elsewhere
  the tiles sum in f32 only.
- **Loop order**: the words of two pairs of K of a row are read together, and the next step's data
  is loaded after the products, not before (freeing their registers).
- **The int8 path on narrow warps** (`src/kernels/paths.rs`). The decode kernels multiply four codes
  with one integer dot product, and on the Arrow Lake iGPU eight rows of them ran at up to three
  times the rate of the tiles. Their narrow form takes its scales by an address of its own, so a
  launch reads eight rows of a longer run of activations, and `PrefillPath::Int8` of such a device is
  those launches side by side, for every quantized type. Which path a type takes is measured at load
  (`Kernels::measure_prefill_path`, 64 rows of a matrix of 24 MiB), as on CUDA. AMD cards without
  cooperative matrices (RDNA2) keep the tiles; whether their decode kernels are faster there is for
  a tester to say.
- Not built: an int8 tile kernel without cooperative matrices (llama.cpp's `mul_mmq.comp`), f32
  decoders for a device without `shaderFloat16` (refused by name).

Numbers: [vulkan-kernels.md, "Prompts without cooperative matrices"](../experiments/vulkan-kernels.md#prompts-without-cooperative-matrices-216-2026-12-07).

### Layer kernels

CUDA's semantics, held to the same references, and every kernel the 27B's step on one device
calls on CUDA. Not built: the tensor split's merge through push slots and its merges that write
f16 activations.

- `EmbedRows`: the embedding gather from the rows a device keeps and the rows the host staged.
- The gated norm and SwiGLU in both activation forms (int8 and f16), `place_rows`, `add_to_f32`.
  The f16 kernels compute a row twice with the same `precise` arithmetic as the int8 ones (CUDA's
  keep it in registers), so they take any width, and their bytes equal the conversion of the
  values the int8 form keeps. They need `shaderFloat16` and are refused by name without it.
- **The int8 activation form is CUDA's byte for byte**, including the f32 copy behind the codes and
  pairs (`ares_quant::act::Layout`) that the float types' decode kernels read: one form for every
  product of a few rows.
- **The delta rule rounds an f16 state after every row**, as CUDA's walk does, so window, prompt
  and commit rows go on from the values a one-row step stores. (The chunked delta rule is CUDA's
  only.)

### Attention

Every stored K/V format (`f16`, `q8`, and the formats with a tile mean down to `q4`, separately
for K and V), over dense ranges, lists of ranges and prefixes that several sequences share, with
the kernels that append new cells and convert exact tiles.

- **Bytes written** are the CPU reference's (`ares_quant::kv`, which CUDA's are held to), checked
  byte for byte.
- **Output** equals `KvHead::attend` within 1.1e-5 of the largest element on random rows, captured
  rows of Qwen3.8-27B, every pair of formats and both head sizes (the reference's tolerance for an
  f32 kernel is 2e-5; CUDA's tensor-core kernels are held to 8e-3).
- **No tensor-core instruction.** An item (rows of one KV head over a list of ranges, cut as CUDA's
  plan cuts them) is one workgroup: an invocation per cell for the scores, a slice of columns per
  invocation for V, in f32, rows decoded in registers. It holds up to 16 vectors (8 with less than
  28 KiB of shared memory) where CUDA's hold 64.
- **Generated rows**: a window planned as alone (`Planner::window`) gets for each row the pieces it
  has as the only row of a step, so its bits do not depend on the step; it may read one tile from
  an entry it names (the swapped tile of a window), as on CUDA.
- The plan's state-slot and byte bounds (`PlanConfig::state_slots_bound`, `plan_bytes_bound`) are
  CUDA's, worked out for items of 16 vectors. The planner aims for three workgroups per
  multiprocessor (`Device::multiprocessors`, `src/multiprocessors.rs`). NVIDIA's and AMD's drivers
  report the count (`VK_NV_shader_sm_builtins`, `VK_AMD_shader_core_properties2` or
  `VK_AMD_shader_core_properties`), so every load of a card cuts a step's attention
  alike. Elsewhere (Intel) it is measured once for the process, as how many workgroups of 1024
  invocations take the time of one; each launch is compared with the fastest of some sixty
  launches of one workgroup around it: near ones, since the clocks of a card that was idle rise
  while it is measured, and many, since other work on the card makes those longer too (#490,
  [vulkan-kernels.md](../experiments/vulkan-kernels.md#the-count-of-multiprocessors-2026-12-22)).
- Needs what the quantized weight kernels need, and subgroup shuffles.

**Where it is behind CUDA.** One row of f16 over long contexts is memory-bound and close to CUDA.
One row of `q8` or `q4` is bound by instructions: each invocation walks its cell's row in 2-byte
loads (the formats' groups are 2-byte aligned) and unpacks bit planes to f32 before the products.
Windows read every cell once per item of 16 vectors (a window of 8 rows of 6 heads is four items,
where CUDA's is one item of 48 vectors on the tensor cores). A wide-window kernel on cooperative
matrices is not built. Table:
[vulkan-kernels.md, "Attention against CUDA"](../experiments/vulkan-kernels.md#attention-against-cuda-2026-11-12).

### Tower kernels

The image tower ([images.md](images.md)) runs on Vulkan through the same code as on CUDA: the pass
in `ares-model` is generic over `ares-gpu`'s `Gpu`, and `ares-gpu`'s trait `TowerKernels` has
`ares_cuda::TowerKernels` and `ares_vulkan::TowerKernels` as its two implementations. The products
are the weight kernels' f16 path (`Kernels::matmul` on `PrefillPath::F16`), so what is new is
the rest of the pass (`shaders/tower_*`), held to the CUDA kernels' semantics and, for most of
them, their bits.

- **Row kernels**: layer norm with a bias and the tanh GELU after a bias, each writing the f16
  activations of the next product in this backend's dense form (rows, then the per-row factors);
  the residual add with the product's bias; the placing of the columns of a matrix computed in
  parts; the patches' bias and the resized position table. These keep CUDA's operation order, so
  the tests hold the residual, the placing and the positions to the host's `f32` bit for bit, and
  the f16 rows to the tile kernels' form byte for byte. A row of the norm is read from global
  memory by one workgroup (a 4608-value row does not fit the 16 KiB of shared memory every device
  has).
- **The rotation** needs the sine and cosine of angles up to a few hundred radians. GLSL defines
  them only on a small range, and drivers differ within it, so `shaders/trig.glsl` takes them from
  an integer phase: the angle's 24-bit significand times 1/2pi as an 88-bit product, kept in
  turns as a fraction of 2^64, then the Taylor series of the remainder in fixed point that the
  rope table uses (`layer_rope_table.comp` shares the file and is bit for bit what it was). The
  test compares 100 000 angles in [0, 2048) with the host's correctly rounded `f32` values: all
  within one step, almost all exact.
- **The attention** (every patch over every patch, 72-value heads padded to 80, up to 16384
  patches) has two kernels with CUDA's numeric form: sums and the online softmax in `f32`, the
  probabilities rounded to f16 for the second product and summed as rounded.
  `tower_attention_cm.glsl` runs on cooperative matrices (4 subgroups of 32 hold 64 queries,
  keys and values staged 32 at a time in 25 KiB of shared memory); `tower_attention_tile.glsl`
  runs on any device with f16 values (one query to an invocation, 16 keys staged as `f32` and the
  probabilities' read-back, 11 KiB in all, which a test holds to the 16 KiB every device has).
  The probabilities are rounded to f16 as CUDA's kernel does and summed as rounded, by
  storing them as f16 (shared memory; packed pairs on tiles) and summing and multiplying what is
  read back: `float(float16_t(x))` in registers is the identity on NVIDIA's compiler, which folds
  the pair away (the pack and unpack of `packHalf2x16` too, on the tiles' kernel), so a first
  version of both kernels did not round on the RTX cards, and the rounding on the bits (a copy
  of `f2h`) cost the attention 46 % of its time. The test
  `the_attention_rounds_the_probabilities_to_f16` (probabilities placed a fifth to two fifths
  from an f16 value, in the normal and in the subnormal range, 7e-5 to 4e-4 from unrounded or
  cut ones) holds both kernels to it.
  The matrices are the attention's kernel where three things are so: the device has cooperative
  matrices of f16 that the load trusts (`Kernels::f16_matrices`: the shapes are there and, on a
  driver and architecture not known to compute them right, the prefill's check against the
  host passed), the subgroup is 32 wide and the shared memory suffices (25 856 bytes, which a
  test holds to the compiled shader's workgroup variables); and the load ran both kernels on a
  made-up problem of 16 heads over 2001 patches and found the matrices within 5e-3 of the
  tiles (relative root of the summed squares) and faster on it (best of three launches each).
  The attention is a product of f16 values with no weights, not the dequantised Q4_K product
  that decides the prefill kernels' family, so the family does not decide it: a device whose
  prefill runs on tiles by a close probe still runs this attention on its matrices where they
  are faster. The log of each load names what was found, on the device that runs the tower:
  `device 0: the image tower: the attention runs on cooperative matrices (measured at load on
  2001 patches of 16 heads: 1.36 ms on matrices, 2.61 ms on tiles, 1.6e-5 apart)` (an RTX
  4070), or `on tiles in shared memory (<why>)` with the reason (no trusted matrices, a
  subgroup other than 32, too little shared memory, a result too far from the tiles', or
  matrices that are not faster, with both times). The check is eight launches of 1 to 4
  ms (a first of each kernel, which makes its pipeline, and three timed) and the pipelines the
  tower needs anyway.
- **Muse Glimmer's tower** ([images.md](images.md#muse-glimmers-projector)) adds a variant of
  both attention kernels for heads of 96 values (`TOWER_D=96`, a build variant: 14 336 bytes of
  shared memory on tiles, 27 904 on matrices; the load of `TowerKernels` takes the head size and
  makes and measures only its variant) that attends over a range of rows (`attention_window`,
  one window of a sparse block), and five row kernels: the layer norm in `f32` in place, the
  exact GELU writing f16 activations (GLSL has no `erf`: Abramowitz and Stegun 7.1.26, as
  llama.cpp's `unary_ops.glsl`), the positions at half cells at each patch's place, the rotation
  of three planes of query, key and value with their biases by the patch's column and row, and
  the gather of the patch rows into the merged rows. The tests hold them to CUDA's semantics as
  for Qwen's.
- **Pixtral's tower** ([images.md](images.md#pixtrals-projector)) adds the attention for heads of
  128 values (32 000 bytes of shared memory on matrices; on tiles a chunk has 14 keys instead of
  16, 16 128 bytes, and the query stays in f16 pairs, since its values and the sums in `f32` are more
  than the 256 registers of a thread: 3.7 ms instead of 5.8 on the RTX 4070 for the load's check) and three row kernels: the RMS norm without bias and the SiLU gate, each
  writing f16 activations, and the rotation of three planes without biases by the patch's row and
  column.
- **Padding.** The weight kernels of this backend take inputs in steps of 64 values, CUDA's in
  steps of 32 (`Kernels::matmul_input_multiple`): `ffn_down` has 4304 inputs, so its rows are
  padded to 4352 here and 4320 there, and the plan of the tower's VRAM works the sizes out
  per backend (`Layout`).
- **Streams.** One queue per device: the tower's copy stream and its compute stream are recording
  contexts, which the events order (a wait on an event not yet recorded returns at once, so the
  pass records the upload of a unit before the launches that read it, as on CUDA). The weights'
  upload from page-locked RAM therefore goes through the queue in order with the compute, and
  none of it is hidden behind the pass (0 to 5 % measured, where CUDA's copy engine hides 71 to
  95 % on the RTX 4070): the RAM home adds the whole upload to an image on Vulkan (36 ms on the
  RTX 4070, 270 ms on the RTX 3060), and `--mmproj-weights vram` does not.

Checked against the exact reference and the CUDA tower of the same card, and measured against
it: [experiments/vulkan-image-tower.md](../experiments/vulkan-image-tower.md).

### Sampler

`SamplerKernels`, `shaders/sample_*.comp`, `lp_*.comp`, `draft_*.comp`: every step, record and
entry point of CUDA's (corrections and masks, the token map and vocabulary slices over several
devices, the radix descents of top-k, top-p and typical, top-n-sigma, min-p, XTC, temperature and
its dynamic form, mirostat 1 and 2, the draw, probabilities before and after the chain, and the
draft kernels). Sampling as a whole: [sampling.md](sampling.md).

**Invariant: the records equal `sample_reference` bit for bit** (`tests/sampler.rs`, the twin of
CUDA's): 1312 rows of 41 settings in four shapes from one token to Qwen's vocabulary; rows with
corrections, masks, a token map, the vocabulary in two or three slices, batches sharing a scratch
area; crowded best tokens; a row with no finite logit (its probabilities stay minus infinity). A
second test holds each arithmetic function (weight, both logarithms, exponential, power, Gumbel
noise, a token's terms, double division and square root, 64-bit integer conversions) to
`ares_sampler::arith` over 20 000 inputs, bit for bit.

The code is CUDA's operation for operation, except:

| Difference | Why |
| --- | --- |
| No 64-bit atomics: each vocabulary chunk writes its best score or sums to scratch, the next kernel reduces; a row's state is 128 bytes | optional on Vulkan |
| Subgroup operations of any reported width (8 or more), shared memory for one value per subgroup; 64-bit maxima and sums through 32-bit halves or 16-bit limbs | no 64-bit subgroup types needed |
| Single and double division corrected to the correctly rounded quotient (`div_rn`, `ddiv`); every operation `precise` | a shader's division is only within a few ulp; nothing may fuse |
| `double` where the reference uses IEEE doubles (entropy and deviation of a set, dynamic temperature, mirostat's limit and exponent, the log of a probability's divisor) | `shaderFloat64`, or doubles made of 64-bit integers where the device has none |

- **A device without `shaderFloat64`** (Intel's Xe GPUs) runs the same kernels with doubles made of
  64-bit integers (`shaders/soft_double.glsl`; the shaders name the operations of
  `sample_double.glsl` and are built twice). Every operation rounds as IEEE does, so a seed gives the
  same text there: the 1312 rows
  above are bit for bit the host's on an Arrow Lake iGPU, and `src/soft_double.rs` holds the same
  algorithm to the processor's doubles on the host. Taking those values to the CPU was the alternative;
  the few operations a row needs cost less than the wait for the host. A greedy row took 1.0 ms on that
  GPU, one with top-k and top-p 2.2 ms.
- Denormal results and NaN ordering are left to the device; the shaders test special logits on their bits.
- Also refused: less than 32 KiB of shared memory (the descent's histograms) or workgroups under
  256 invocations, with the reported numbers. Nothing asks for a device's name.

## The model on Vulkan

`qwen35` (the 27B and smaller models of its architecture) and `qwen4exp` (Flash-Next, the 35B) run
on Vulkan through the same code as on CUDA. `ares-gpu`'s trait `Gpu` names a backend by its types,
with traits of `ares-cuda`'s methods for the device layer, kernels, attention planner, mesh and
lane, implemented by `Cuda` (forwarding) and `Vulkan` (converting the plain data, which is
`ares-cuda`'s, into its twins). Both pipelines, the runtime's executor and its links are generic
over it ([pipelines.md](pipelines.md)); `Model::open_vulkan` builds a part on Vulkan.

- Page-locked memory the engine books apart from a step (the RAM limit's checkpoints and pages,
  the embedding's host table) is one enum of the two backends (`ares_gpu::HostDevice`), off the hot
  path. It follows CUDA's gate (`ares_gpu::gate`), so an import is never freed under a step that
  reads it.
- **The plan's facts** of a Vulkan device are the loader's; the attention kernels' measured
  concurrent workgroups stand for CUDA's multiprocessors. Its room is the free memory of the
  driver's budget, without CUDA's reserve, and under `--vram` no more than the cap leaves
  ([Devices](devices.md#the-cap-on-vulkan)).
- **Several devices** split a dense model by layers through the code CUDA's split by layers runs
  (`dense/part.rs`, `dense/part/handover.rs`, the runtime's `Links`): the same placement by shares
  of the weights' bytes, the same groups of 256 rows of a prompt of which two devices work on
  different ones at once, the MTP block and the DFlash drafter on the last device
  ([Speculation](speculation.md#under-a-layer-split)), checkpoints and pages of each device's part in
  the prompt cache. It is taken where no single device holds the model, and with `--split layer`; a
  tensor split is refused by name.
- **Other programs count against the budget** (RADV's budget of a heap is the heap less the larger
  of the process's count and the kernel's count of the whole card). The device log and a refusal
  for room say what is held elsewhere (other programs, and this process's CUDA contexts) and what
  this process already holds of the heap (#133). `VK_EXT_memory_budget` counts the process's own
  usage, so that includes its other Vulkan devices on the card (the self-check's earlier loads). What
  a load took is the growth of the process's own count, not the fall of free memory: once a buffer
  lives in system memory the process's count is the larger one.

| CUDA's only | On Vulkan |
| --- | --- |
| CUDA graphs | a part launches kernel by kernel |
| Two products in one launch (`matvec_two`) | separate launches (they overlap without a barrier) |
| The tensor split (mesh slots and pushed sums) | a split by layers, of a dense model and of a mixture; `--split tensor` refused by name |
| The chunked delta rule of prompts | the row walk |
| Experts read in RAM | see below |

### The DFlash drafter

The DFlash drafter's kernels ([speculation.md](speculation.md#the-dflash-drafter)) are CUDA's:
`crates/vulkan/src/dflash.rs` holds `DflashKernels` with the entry points and arguments of
`ares_cuda::DflashKernels`, and the kernels are `shaders/dflash_*.comp`. The shapes that differ
from CUDA's are the attention's, in workgroups of 128 invocations (four clusters of 32, one block
row each), and the selector's rank, walked in shared chunks of 64 so that its rows stay inside
16 KiB. The heads' norm and rotary turn take their angles exactly in double (Cody and Waite's
reduction and Taylor series in `shaders/dflash_sincos.glsl`, with the frequency's base passed
from the host), so the load needs `shaderFloat64` and refuses a device without it by name. The
selector decodes every weight type `weight_value.glsl` takes.
The draft tree (`dflash_tree.comp`) is CUDA's walk of one thread, on invocation 0 of a workgroup
of 32 per sequence.
The drafter's matrices lie in the device layout where their type has one and the device the kernels
for it (`Kernels::layout_for`), as on CUDA. A product of more than 8 rows of a matrix in the file's
layout (Muse Glimmer's BF16 ones, the draft head; every one on a device without cooperative
matrices) takes the tile kernels where the device has them for the weight's type, else the decode
kernels 8 rows at a time (`Drafter::product_at`). The tile kernels of every type but Q4_K round the activations to f16
where the decode kernels and CUDA's tiles of most types round them to int8, so the drafts of a wide
pass may part from CUDA's, or from narrow passes', at a near tie (`model/tests/dflash.rs`).
A mixture's greedy text with drafts is the text without, token for token, and the drafter on a
device of its own drafts there what it drafts beside the head, once every expert has a slot in
VRAM: Vulkan reads no expert where it lies in RAM, so a cold store's misses go to the CPU or to an
upload as the costs of the moment say, and the CPU's arithmetic flips a near tie now and then (the
made-up mixture of `model/tests/qwen4exp_runtime.rs`: the first text parted in 2 of 10 cold loads,
in none of 10 with the tiers filled, whose log-probabilities equal the text's without drafts).

## The mixture models' kernels (#42)

Both pipelines call the devices only through `ares-gpu`'s traits (`ExpertKernels`,
`ExpertRowKernels`, `MixerKernels`, `ExchangeKernels`, `IndexerKernels`, `NgramKernels`). The
Vulkan side forwards to the kernels below and refuses by name what is missing
(`crates/gpu/src/vulkan/mixture.rs`, held to CUDA through the traits by
`crates/gpu/tests/mixture_traits.rs`). So the mixture's host logic (tiers, K and V in RAM,
drafting, the prompt cache) runs on Vulkan unchanged. "Has" below means the entry point exists with
CUDA's arguments and is held to the same references.

| Family (CUDA) | Entry points | What | Vulkan |
| --- | --- | --- | --- |
| Dense products (`Kernels`) | `quantize_activations`, `prepare_activations`, `prepare_prefill_activations`, `matvec`, `matmul`, `product` | attention, recurrent and shared-expert matrices | has |
| Exact products (`Kernels`) | `matvec_exact`; `prefill_choice` for the log | the stream mixers' down, up and inject, the n-gram block's key and value; f32 activations, a decoder per type | has, every type; the path is chosen at load, never measured |
| Pointwise (`Kernels`) | `add_f32`, `rms_norm_f32`, `layer_norm_f32` | the wide part's residual adds, the MTP block's norm, the norm in front of an image tower's blocks and of an indexer's queries | has |
| Layers (`LayerKernels`) | `embed_gather`, `gather_rows`, `rope_table`, `attn_prep`, `head_norm`, `conv_window`, `conv_commit`, `delta_window`, `delta_commit`, `commit`, `gated_norm_quant`, `hidden_quant`, `gated_norm_f16`, `hidden_f16`, `stream_step` | recurrent layers and what lies between products | has |
| Step record (`StepRecord`) | `new`, `set_accepted`, `accepted_offset`, `mark_replay`, `tokens_offset` | a step's rows by sequence; a replay segment writes no cells | has |
| Attention (`AttentionKernels`) | `attend`, `append`, `convert` over lists of ranges | sparse attention over the indexer's picks | has, with the far pool (below) |
| Router and top-k (`ExpertKernels`) | `logits`, `select`, `route`, `route_pruned`, `predict`, `logits_rows`, `pick_rows`, `pick_rows_into` | logits, softmax, top-k, the route record and its groups, pruning, the prediction of later layers' picks | has |
| A drafter's expert layers | `present`, `count_picks` | experts in VRAM, which a drafter's layer prunes by; picks counted for the host | has (`expert_drafter.comp`) |
| Experts in RAM | `experts` with `far`, `price_in_ram` | an expert read where it lies in page-locked RAM | missing: refused by name (#214) |
| Choice of expert kernels | `choice`, `keep_choice`, `measure` | which speed form runs a shape | one form, so `measure` probes nothing |
| Experts, decode | `ares_expert_gate_up_<type>`, `ares_expert_down_<type>` for 1, 2, 4, 8 rows | up to 8 rows through the slot table | has, the plain form of every type |
| Experts, many rows (`ExpertRowKernels`) | `plan_rows`, `rows_gate_up`, `rows_down`, `rows_experts` | prompts on tensor cores | has, every type, with and without cooperative matrices ([below](#the-many-row-expert-kernels)) |
| Stream mixer (`Q4Kernels`) | `stream_norm`, `stream_write`, `stream_write_norm`, `squash`, `mix_quant`, `read_down`, `read_up` | the hyper-connections of every half block, the head's mixer, the MTP block's input | has; the fused read is not chosen (`reads_fused` false, below) |
| Shared expert's gate | `gate_scale` | `out = y * sigmoid(s)` per row | has |
| Indexer | `indexer_window`, `indexer_commit`, `block_scores`, `select`, `hand_over` | QSA's pooled keys, block scores, picks handed to the attention plan | has |
| N-gram rows | `ngram_decode`, `ngram_gate`, `ngram_window`, `ngram_commit` | the hashed n-gram embedding's rows, gate, convolution and history | has, every type |
| Two devices on every layer | `swap`, `route_split`, `route_recv` | partials and route records pushed into the peer's memory | missing: needs a peer route ([the mesh](#two-devices-the-mesh)) |
| MTP block | the families above | the draft block's layer | nothing beyond them |
| Sampler and drafts | the chain, `draft_put`, `draft_rows` | the device-side draft chain | has |

### No wait on the device

CUDA's decode kernels wait on the device for an expert the host is still uploading or computing:
the host writes the table entry or claim from another stream while the kernel polls. On Vulkan a
device has one queue, so no second stream runs beside the waiting kernel, and on this machine's
NVIDIA driver a kernel polling host memory never sees the CPU's write. Nothing could end such a
wait, so:

- **The kernels poll once by default** (`EXPERT_DEFAULT_POLLS`): a group not there at launch is
  NaN in the rows that picked it, as on CUDA after its bound. CUDA's bound (`EXPERT_MAX_POLLS`,
  about 4e9 polls) would hold the device until the driver resets it. `with_max_polls` is for a
  route that can deliver during a launch, once one is measured to work.
- **The step hands over the misses before the launch** (#214, `ares_vulkan::Handoff`,
  `ares_gpu::Device::expert_handoff`):

| Handoff | Device | How |
| --- | --- | --- |
| Split | discrete | the step is split at a layer whose record may miss; the host waits for the record, enqueues the uploads, then the experts |
| `Gate` | unified memory | the whole step enqueued ahead; the layer's experts wait behind a `HostGate` (a timeline semaphore) the host signals once it has written the misses where the device reads them. On one queue an upload cannot run behind a closed gate, so a discrete card cannot use it; nothing that waits for the queue may run while a gate holds it. **Not built in the mixture yet**: unified memory splits too |

The rule is measured on Intel's integrated and NVIDIA's discrete GPUs only; the server logs each
device's handoff at load and names a class it was not measured on (`Handoff::measured_on`).
Numbers: [vulkan-mixture-kernels.md, "How a step hands the experts their misses"](../experiments/vulkan-mixture-kernels.md#how-a-step-hands-the-experts-their-misses-214-2026-12-08).

### The wiring

`mixture/` is generic over `B: MixtureGpu` (`mixture/backend.rs`), so its parts, flow, store and
session run on Vulkan devices with the kernels above.

- **Prompts** run as on CUDA: wide steps, steps on lent VRAM and passes layer by layer
  ([flash-next-prompts.md](flash-next-prompts.md)) on the
  [many-row expert kernels](#the-many-row-expert-kernels). A device that cannot run those
  (`MixtureGpu::no_expert_rows`: no `shaderFloat16` or `shaderBufferInt64Atomics`, under 39 424
  bytes of shared memory, or workgroups of fewer than 1024 invocations) reads a prompt through the
  decode kernels eight rows a step, and the load's log says why;
  `--ubatch-size` or `--batch-size` above eight is refused there by name.
- **One queue** serves a device's streams: the misses a round waits for go up between the
  kernels, not beside them as over CUDA's copy engine.
- **Experts beyond VRAM** by a split at each layer's experts: the part enqueues a decode layer up
  to the launch of its routed experts (router, copies of its record and rows to the host, shared
  expert: `Part::enqueue_layer_held`) and submits it. The host serves the store until every miss
  is handed over (`ExpertStore::misses_handed`: uploaded with its table entry enqueued, or computed
  on the CPU and its sums sent). The part's stream then waits for the store's upload and reply
  streams (`Slots::hand_over`) and the experts are enqueued (`Flow::enqueue_layer`), so the one
  poll finds every pick in a slot or claimed. The CPU's share works as on CUDA.
- Held to a run with every expert in a slot by
  `experts_uploaded_for_a_step_change_nothing_on_vulkan` (same bits) and
  `experts_computed_on_the_cpu_change_nothing_on_vulkan`.
- **Attention plans** are sized for Vulkan's planner, measured once per device and process
  (`MixtureGpu::frame_plan`), so placement, the runtime's declared sizes and the part agree.
- **Split by layers** over Vulkan devices holds to the reference in both orders of two cards and
  with the bounds at every layer
  (`every_layer_matches_the_reference_on_vulkan_devices_split_by_layers`).
- **The MTP block's** kept embedding rows lie in host-visible device memory the host maps and the
  kernels read over the bus (`MixtureGpu::mapped_pinned`, `PinnedBuffer::for_device`,
  `PinnedBuffer::device_ptr`). A link leaves out a pick without a slot, as on CUDA, so it needs no
  handoff (`the_mtp_block_drafts_what_the_reference_drafts_on_vulkan`).

**The server's load** (`load/mixture.rs`, `MixtureLoad::place` and `MixturePlaced`, generic
over the backend and run by `load/phases.rs`'s `run`):

- **Devices**: one Vulkan device, or several split by layers (the default; `--split tensor`
  refused).
- **K and V**: beyond the near pages in RAM through the far pool, the near pages by the price
  measured at load.
- **Drafting**: the MTP block and the DFlash drafter as on CUDA.
- **The plan by numbers** (`outlook`, `ares setup`) plans the same, split by layers, with page 0
  alone near (it measures no price).
- **Tests**: `qwen4exp_device`'s `every_layer_matches_the_reference_on_vulkan`, `real_qwen4`'s
  `qwen4_35b_answers_on_vulkan_devices` (one device, two split by layers) and
  `qwen4_35b_drafts_with_its_block_on_one_vulkan_device`.

The 35B on the RTX 4070: [qwen4-35b-vulkan.md](../experiments/qwen4-35b-vulkan.md).

### The far pool: K and V beyond VRAM

`src/attention/far.rs`, `ares_gpu::FarTable`. A mixture keeps the K and V of every page but the
near ones in page-locked RAM, which attention reads over the link (`crates/model/src/blocks/far.rs`,
[host-memory.md](host-memory.md)); the indexer's keys stay in VRAM. The pool is one range of
address space per device part, locked in pieces of about 64 MiB over all attention layers as
sequences reach far pages, and given back when no page in use lies in a piece.

CUDA reads registered memory at its host address, so a layer's far slots are one range there
(`far + s * entry`). On Vulkan each locked piece of each layer is an import
(`HostRegistration::mapped`) at its own address, or, on a device that takes no host pages (AMD's
drivers, #438), a layer's part of one allocation of the driver's memory per piece. **The far pool
uses a table of the pieces that the shaders index:**

- The kernels' `far_pool` is the address of the layer's table in VRAM with bit 0 set: the slots of
  a piece, then each piece's address (0 while unlocked). `conv_slot` in `attn_common.glsl` reads a
  far slot at `table[1 + s / piece] + (s % piece) * entry`: one cached load and a division per far
  cell. Without bit 0 the address is a copy of the far slots in one range (the stage a step on
  lent VRAM or a pass reads), read as on CUDA. `attn_item.glsl`, `attn_append.comp` and
  `attn_convert.comp` take it; `q4_select.comp` reads only bit 31 of an entry.
- **The table changes only between steps**: `FarTable::set` per piece and layer, then `publish`,
  which writes what changed and waits for it. A step names only pages of pieces locked before it
  was enqueued, and a piece is given back only when no page in use lies in it, so no step in flight
  reads a changing entry. Copies of far slots take the piece's address from the same table
  (`FarTable::slot`) and stay inside one piece.

Why not one import of the whole region at load:

- It would lock the K and V of the whole context at load, where [host-memory.md](host-memory.md)
  takes them as they are used (for the 35B in q8, about 1.2 GiB at 128k tokens taken from the
  experts' tier from the first second).
- An import costs every submission on RADV in proportion to its bytes (see
  [Host memory](#host-memory)); the table imports only the pieces in use.
- It is one buffer, which ANV's 4 GiB limit refuses at 512k tokens.

Held by `tests/attention.rs`'s `a_far_pool_in_pieces_holds_the_bytes_of_the_pool_in_vram_and_reads_the_same` (appending
and converting into far pieces leave the bytes VRAM gets; attention through the table and through a
copy gives the same bits) and `qwen4exp_runtime`'s `_on_vulkan` far tests (prompts reaching far
pages in up to six pieces answer token for token as with every page in VRAM; a sequence that starts
beyond VRAM; MTP drafts over far pages).

**The near-page price** (`near_price` in `crates/model/src/mixture/runtime/near.rs`) runs as on
CUDA, with one extra care: Vulkan's mapped host memory is cached in the GPU's L2 (CUDA's is read
over the link every time), so each timed launch or upload follows a 128 MiB VRAM write and an
untimed launch over the VRAM pool. Numbers:
[vulkan-kernels.md, "The far pool's near-page price"](../experiments/vulkan-kernels.md#the-far-pools-near-page-price-chunk-i).

### The fused read of a stream mixer

`Q4Kernels::read_down`, `read_up` (`q4_read_down.comp`, `q4_read_up.comp`): CUDA's two launches
less the exchange with a peer, for up to eight streams of up to 4096 values and a rank of up to
512, every type decoded by `weight_value.glsl`, within 1.3e-6 of CUDA's
(`crates/gpu/tests/mixture_traits.rs`). The mixers' types (F32,
F16, BF16, Q8_0) are staged in shared memory as on CUDA (`q4_stage.glsl`). Its second launch alone
beats the separate chain, but its first launch is slow for reasons not found, and the pair is
slower than the separate kernels on every device measured, so `ares_gpu` does not choose it
(`reads_fused` false; [vulkan-mixture-kernels.md](../experiments/vulkan-mixture-kernels.md)).

### The router and the experts' decode kernels

`src/experts.rs`, `expert_route.comp`, `expert_ffn.glsl`: CUDA's entry points, arguments, record,
slots and host share. The plain data (`ExpertShape`, `RouteRecord`, `HostShare`, ...) are twins of
`ares-cuda`'s, held to each other by `crates/gpu/tests/expert_twins.rs`.

- **Logits**: the F32 decode kernel on the activations' f32 copy.
- **Selection**: one workgroup of 1024 invocations with shared-memory trees for maximum and sum (no
  subgroup operation, so any width gives the same bits); a pick's rank is counted against every
  expert (CUDA counts only candidates above a bound, which changes no rank). A device with fewer
  than 1024 invocations a workgroup is refused by name.
- **Experts**: a template over the weight type (the decode kernels' decoders, `expert_float.glsl`
  for the floats) for 1, 2, 4 and 8 rows, all 28 types, as CUDA's plain form: gate and up in 8
  warps per expert and 32 hidden values, quantized to int8 per 32 with `div_rn`, then down in
  4 warps of 2 output rows adding the experts in ascending order. CUDA's speed forms are not built,
  so there is no choice and no probe; hidden values are in value order (`hidden_order` 0).
- **The wait** polls the table entry and claim with atomic loads of the queue family's scope (the
  device scope would need `vulkanMemoryModelDeviceScope`), at most `max_polls` times.
- **Tests** (`tests/experts.rs`, CUDA's twins with the same bounds): the router on equal values,
  512 experts with ten picks, the prediction, every pruning rule; every type as gate and up and as
  down at synthetic and both models' widths (hidden values within 0.500 of a step, down within
  1.0e-7, the layer within 4.1 % rms of exact); a row's bits alone and in steps of 2 to 8; a group
  claimed and summed by the host before the launch, and a lost one (NaN in exactly its rows).

### The many-row expert kernels

`src/expert_rows.rs`, `shaders/expert_rows_*`: `ares_cuda::ExpertRowKernels`'s entry points and
its plan byte for byte (`RowsPlan` reads both backends').

- **The plan** (`expert_rows_plan.comp`): CUDA's stable counting sort. The rank of a pair among the
  earlier ones of its block of 1024 with the same expert is counted in shared memory, so no subgroup
  operation is needed and the order of invocations does not matter.
- **The tile kernels** (`expert_rows_head.glsl`, `expert_rows_core.glsl`) decode with the dense tile
  kernels' decoders (`mmd_<type>.glsl`), so every weight type has them. A workgroup takes an item of
  the plan (an expert and up to 16, 32 or 64 of the pairs that picked it) and 64 weight rows: 32 of
  gate and the same 32 of up, 16 and 16 by turns, so that one subgroup's matrices hold both of a
  hidden value; or 64 rows of down.
- **Two families**, as for the dense products, and the device takes the one its dense f16 products
  take (the load's check of the matrices and its probe): cooperative matrices of 16 x 16 x 16 with
  f16 inputs and f32 sums, in subgroups of 32; or tiles in shared memory with f32 sums, at any
  width.
- **Hidden values** are f16, each block of 16 of a pair divided by a power of two whose exponent (a
  signed byte) lies behind the values: CUDA keeps an f32 per 64, in as many bytes. The down kernel
  brings a pair's blocks to its largest exponent as it loads them, since a cooperative matrix takes
  no factor per column. A block of zeros has the least exponent, so that it never sets the pair's.
- **The activation** and its clamp are push constants ([expert-kinds.md](expert-kinds.md)). Beside
  them a specialization constant says that it is SwiGLU without a clamp, and the pipelines of the
  models that have that one know no other (`ByActivation` in `src/module.rs`; the decode kernels and
  a shared expert's have it too).
- **The sum into a row** is fixed point in 64-bit integers, in CUDA's units (`expert_rows_sum.glsl`,
  `expert_rows_sum.comp`; [kernels.md](kernels.md)), added atomically: the same bits in any order.
  It needs `shaderBufferInt64Atomics`, which NVIDIA's driver, RADV and ANV have on every GPU.
- **The f16 activations** are this backend's dense rows; `Kernels::f16_activation_sections` tells
  the pass where the rows of a micro-batch go in its chunk.
- **On narrow warps** (`expert_runs.glsl`; Intel) the experts of two quantized types whose dense
  products measured fastest on the int8 path (`ExpertRowKernels::prepare`) run on the decode kernels'
  integer products: a workgroup takes up to 16 pairs of an item and 32 hidden values or rows of down,
  and an item of few pairs costs what its pairs do. The hidden buffer then holds int8 codes with a
  (scale, sum) pair per 32, and behind them the rows' activations, quantized from the f16 ones
  (`expert_runs_act.comp`); where both do not fit the f16 form's bytes, the tiles serve. The error is
  that of a decode step twice over, about 2 % of a row's sum.
- Not built: f16 sums on the tiles (`mm_th`'s form), an int8 path on cooperative matrices, a kernel
  for items of 8 pairs.
- **Tests** (`tests/expert_rows.rs`, CUDA's twins with the same bounds): the plan, every type in both
  roles and at real widths against the exact layer, missing experts, a row alone and in a batch, rows
  of any magnitude, small values beside a block of zeros, a row's sum in any order of its adds;
  `ARES_TEST_VULKAN_PLAIN=1` runs them on the tiles. Through the traits against CUDA:
  `crates/gpu/tests/mixture_traits.rs`; in the pipeline: the `_on_vulkan` twins of
  `qwen4exp_device` and `qwen4exp_runtime`.

Speed: [vulkan-mixture-kernels.md](../experiments/vulkan-mixture-kernels.md).

### The stream mixer's pointwise kernels and the n-gram rows

`src/q4.rs`, `Q4Kernels`, `shaders/q4_*.comp`: `stream_norm`, `stream_write`,
`stream_write_norm`, `squash`, `gate_scale`, `mix_quant` (the gated mean, quantized with
`quantize_act.comp`'s arithmetic), and `ngram_decode`, `ngram_gate`, `ngram_window`,
`ngram_commit`. Reductions are trees in shared memory.

- **The n-gram gate in float-float**: four sums in two f32 each (about 48 bits: Dekker products,
  compensated sums, every step `precise`, no fma) where CUDA uses f64, so it runs without
  `shaderFloat64` (Intel's Gen12). Rounded once to f32, sigmoid in f32: the gate may differ from
  CUDA's by an ulp or two.
- Tests (`tests/q4.rs`): within 4e-6 of f64 definitions (the gate within 1e-6, also when a dot
  product cancels to 1e-4 of its terms); the gated mean's codes and scales are the CPU's byte for
  byte; decoded table rows equal `ares_quant::dequantize` exactly, or within an ulp for types whose
  value is a sum (Q4_1, Q5_1, Q2_K, Q4_K, Q5_K).

### The indexer

**Queries, pooled keys and block scores** (`indexer_window`, `indexer_commit`, `block_scores`,
`q4_indexer.comp`): CUDA's arguments, key pool and carried state, both key formats, no key written
for a replay.

- A workgroup of 64 invocations takes an item (a query head or a completed block); sums of
  squares are shared-memory trees.
- The scores take an invocation per block with dot products in value order (CUDA spreads a block
  over a warp).
- A step of more than eight rows scores them eight at a time (`q4_scores_rows.comp`): the rows of
  one sequence read each key once, as CUDA's groups of four do. A row at a time, a prompt read its
  keys once a row, and the scores were the largest kernel of a 16k prompt. A decode step keeps the
  kernel of one row, so a row's scores do not depend on the rows beside it. Shapes of more than 4
  heads or 128 values a key keep it too.
- Rows with a weight for each head take the same two shaders with a specialization constant set, and
  read the weights from the buffer ([indexer.md](indexer.md#scores)).
- Any width a configuration gives, as on CUDA (#254: keys up to 256 values, up to 8192 query
  values a row): the scores stage a row's queries in shared memory up to 4 heads of 128 and read
  wider ones from the buffer, same values, same order.
- Tests: queries and keys within 2e-6 of the definition (1e-3 for f16 keys), scores within 1e-5,
  the carried state exactly.

**Selection and hand-over** (`select`, `hand_over`, `q4_select.comp`): CUDA's radix select of the
K-th score **with ties to the lowest block**, both rules, the two lists of ranges by kind of entry,
and the cut of each list into the pieces the attention plan reserved.

- Histograms with shared-memory atomics, prefix sums as trees, no subgroup operation; the picks
  are a list of block numbers in shared memory, so nothing grows with the row.
- A row past 32 768 blocks is picked in chunks of 8192 first and in rounds among their candidates,
  as on CUDA ([indexer.md](indexer.md#selection)): one workgroup reads its scores nine times.
- Needs about 18 KiB of shared memory (above Vulkan's minimum of 16; refused by name below).
- Tests: rows up to 1 048 576 cells (#236), runs of tied scores, both rules, tables of one and
  mixed kinds; cells equal to CUDA's reference selection. The plain data are twins of
  `ares-cuda`'s (`crates/gpu/tests/q4_twins.rs`).

### The exact products

`Kernels::matvec_exact`, `mmvx.glsl` with the one-value decoder `weight_value.glsl` (CUDA's
`weight_value.cuh`; the embedding gather and the n-gram rows share it): the float kernel
(`mmvf.glsl`, which takes the decoder through two macros) with each weight decoded as ggml does,
so its sums run in the float kernel's order. Tests for all 28 types: the bits of the F32 kernel on
the decoded matrix (within 1e-6 for types whose value is a sum) and within 1e-5 of f64.

### Their speed

First versions, timed once against CUDA's
([vulkan-mixture-kernels.md](../experiments/vulkan-mixture-kernels.md); one run under load, a
first picture). The block scores of a decode row (an invocation per block) are
still the first version.
