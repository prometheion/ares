# Vulkan

`ares-vulkan` gives the same surface (devices, buffers, ordered work,
events, kernels) on Vulkan 1.2 or newer, with the same first kernels as GLSL
compute shaders held to the same tests. It is the generic backend for every
GPU that CUDA 13 does not run on.

- Kernels take buffer addresses and sizes in push constants, exactly as the
  CUDA kernels take pointers. There are no descriptor sets, so a launch needs
  no pipeline and no descriptor write: shapes are data here too.
- A stream records commands into a command buffer and submits them in
  batches. Recording a launch costs under a microsecond; submitting every
  launch on its own would cost about ten. A batch is submitted after 256
  commands, and sooner at the start of a run of work: a batch opened after a
  submission the host asked for (the end of a step: an event, a flush, a wait)
  while the device has finished all of the stream's work is submitted after 16
  commands, and each one after it after twice as many up to 256, whether or not
  the device keeps up. At the start of a step the device then waits for 16
  commands to be recorded, not for 256, for at most four submissions more a
  step (#134; on the RTX 4070 the device's wait for the host inside a decode
  step of the 27B fell from 0.35 to 0.15 ms, measured with the profile on and
  an earlier rule that restarted at 16 whenever the device had caught up,
  `docs/dev/experiments/vulkan-step.md`).
- **A batch is bounded in device time** (#255). Each batch takes its device time with two
  timestamps (its start, written once all earlier work has finished, and its end); the next
  holds no more commands than run in `SUBMISSION_BUDGET` (0.5 s, a quarter of Windows' TDR) at
  the cost per command measured last, which rises at once and falls a quarter of the way per
  batch. A driver ends a submission that runs too long and loses its work: on the Arrow Lake
  iGPU (i915, 20 s) every prompt step of 16 rows or more of the 27B ran past it in batches of
  256 commands and answered garbage. The cost measured last is that of earlier work, and the
  host records a run of work far ahead of the device, so until a batch of the run under way
  (from the batch that starts small) has been measured, its batches hold at most 16 commands:
  a prompt step after light decode steps would otherwise go out in batches of 256 at the
  decode's cost (review 1 of #255; `tests/gpu.rs`, 128 copies of 64 MiB after light fills: 8
  batches on the RTX 4070 and 3060, 4 without the rule). That costs a few submissions a run
  (2000 small launches: 13 and 16 batches where the growth alone gives 11). A fast device's
  batches keep their sizes otherwise (`tests/gpu.rs`:
  48 copies of 256 MiB in 2 batches as usual, one a batch under a budget of 1 ms, on the RTX
  4070, the RTX 3060 and the Arrow Lake iGPU). What this cannot split is one command that alone
  outlasts the timeout; the rows of a prompt step bounded by the measured price of a step, and
  the step-price measurement at load stopping at the first step of seconds, are the pipelines'
  (#255's other two points).
- **Barriers.** Kernels take addresses, so a stream cannot see which commands
  depend on which: it puts a barrier before every command. Its source is the
  stages and writes of the commands since the last barrier (kernels, copies or
  both), not every kind: a driver that acts on the source then does no more
  than the work needs. RADV acts on it only on a queue that can draw, where a
  source of copies adds a flush of the colour and depth caches through an
  end-of-pipe event (Mesa, `radv_src_access_flush`); the engine opens a family
  that computes and does not draw where there is one, and on RADV's compute
  queue those flushes are dropped from every barrier anyway
  (`ac_get_reduced_barrier_flags`, `AC_BARRIER_ALL_COMPUTE`). So on an AMD card
  with a compute queue the narrower source emits the same packets as before;
  other drivers are not checked. Every barrier on RADV waits for the compute
  work to finish and writes back and invalidates its L2 cache (a global barrier
  names no buffer whose coherence it could rely on). A caller
  that knows a command does not depend on the ones since the last barrier says
  so (`Stream::next_independent`, a no-op on CUDA): the command gets no barrier
  and runs beside them. The products of one input into several outputs (a
  recurrent block's four, an attention block's three, the gate and up
  products) are marked so: 4 barriers fewer a recurrent block, 3 an
  attention block.
- **The step profile** (#134, `src/profile.rs`, the server's `--step-profile
  <STEPS>`). On a device whose streams take a profile
  (`Device::profile_streams`), a timestamp at the top of the pipe follows every
  barrier and one at the bottom of the pipe ends every batch. A stream's profile
  (`Stream::take_profile`) is the time from each barrier to the next by the
  kernel after it (the command, the barrier after it and the next launch, with
  the commands that ran beside it), the time between two batches of one take
  (the device waiting for the host to submit) and before the take's first
  command (between steps, where the runtime takes it once a step), and the
  device's submissions with the host's time in them (`vkQueueSubmit`) and its host waits.
  The barriers' own time is not split
  out: the shortest kind of command bounds it from above. No timestamp sits at
  the bottom of the pipe inside a batch, because RADV writes one through an
  end-of-pipe event and makes the next barrier wait for that event
  (`radv_CmdWriteTimestamp2`, `pending_timestamp_flush_bits`), which an
  unprofiled step does not do; a top timestamp RADV writes after it has
  flushed what the barrier asked for. The first version of the profile framed
  every command with a bottom timestamp too; its numbers in
  `docs/dev/experiments/vulkan-step.md` are of that version. The runtime's
  device threads add the host's time recording a step (split into the upload
  of the record and the page tables' changes, and the model's and the
  sampler's commands) and waiting for it, and the conductor's time between
  steps (its record of the next one), and log a line every `STEPS` steps
  (#182: a line whose recording is mostly submitting points at the driver). A kernel is named by its shader (the image's name
  in `shader_images.rs`, its variant after `#`), its entry point where that is
  not `main`, and its specialization constants.
- **Test switch of the step's levers.** `ARES_TEST_VULKAN_STEP=<levers>` (the
  server's, `ares_vulkan::turn_off_step_levers`) records steps as main did
  before #134 in the levers named: `barriers` (every source in every barrier),
  `batches` (every batch 256 commands), `independent` (no command runs beside
  another), or `all`. The results are the same either way; it lets a tester
  time each lever with one build.
- A device has one queue, so streams of one device do not run concurrently,
  and separate devices have no events between them: data between devices goes
  through the host.
- The kernels are written for subgroups of 32 invocations or a multiple of
  it (the tile kernels for exactly 32; the sampler and the first kernels for
  any width of at least 8). The width is decided from what the device
  reports (`choose_width` in `instance.rs`), never from its name:
  - A device of one width (NVIDIA's 32) runs it, and its pipelines require
    none: they are made as before.
  - A device whose range for compute shaders is wider
    (`VK_EXT_subgroup_size_control`, enabled as an extension since the
    instance is made for Vulkan 1.2) lets its compiler pick a width per
    pipeline where none is required. Intel's ANV reports 32 and compiles
    SIMD8, 16 or 32 per shader; with SPIR-V 1.5 `gl_SubgroupSize` still reads
    32 while a narrower pipeline's subgroups miss lanes, so the clusters of 32
    and the warp numbering of the kernels would break (read from Mesa's
    source; not yet seen on a device, #42). Every pipeline
    of such a device requires a width: its own where that is 32 or a
    multiple (AMD's 64; which of 32 and 64 is faster there is not measured
    yet), else 32, else its own for the kernels that take any width. Where
    the device can promise it (`computeFullSubgroups`) and the pipeline's
    workgroup (read from its SPIR-V) is a multiple of the width, every
    subgroup is asked to be full.
  - A device whose own width is not 32 or a multiple requires 32 where it
    can; the tile kernels require 32 on their own where the others run at
    another width.

  A width is requested only where it is in the device's range and every
  workgroup of the kernels fits in `maxComputeWorkgroupSubgroups` subgroups
  of it. A device that picks widths and can require none is refused for the
  weight, layer and attention kernels by name; a device that cannot run
  what a kernel needs is refused for that kernel, by name. The test binaries
  take switches (`ares_vulkan::test_devices`):
  `ARES_TEST_VULKAN_SUBGROUP=<n>` requires another width in every pipeline
  where the device can run it (a device that cannot is skipped; 16 and 64
  on NVIDIA, whose only width is 32), `ARES_TEST_VULKAN_PLAIN=1` hides the
  cooperative matrices so that the paths of a device without them run (the
  prompt kernels on tiles in shared memory among them), and
  `ARES_TEST_VULKAN_DEVICE=<name>` picks a device by name and lists the
  processor devices too, which the engine never uses (lavapipe: `llvmpipe`;
  its one width is a quarter of the bits of its vectors, 8 by default, 4 or
  16 with `LP_NATIVE_VECTOR_WIDTH=128` or `512`, never 32, so it runs only
  the first kernels; its workgroups have 32768 bytes of shared memory, less
  than the sampler's histograms need, and the tests of the sampler and of
  the kernels that need 32 skip it with the reason).
  `ARES_TEST_VULKAN_SUBGROUP` requires its width also on a device of that
  one width (32 on NVIDIA), so that the path of a required width and full
  subgroups runs there. The server takes the same switch (a warning in the
  log says it is on), so that a tester compares 32 and 64 on AMD in the
  engine itself; the log names every Vulkan device's driver, the width its
  pipelines require, the range a pipeline may require, whether the tile
  kernels require 32 apart, and its cooperative matrices. Which width is
  faster on RDNA is not measured yet (#134); until it is, the rule above
  stands and the width is no measurement at load.
- Divisions whose result must be the CPU's bit for bit (the scales of the
  quantized activations, the codec of the attention rows, the sampler) are
  `div_rn` in `common.glsl`: the quotient corrected to the nearest float by
  its remainder, computed exactly from `precise` multiplications and
  additions (Dekker's product), on operands brought to [0.5, 1) by their
  exponents. It used to be corrected with GLSL's `fma`, which a shader
  cannot make fused: glslang never marks it `NoContraction`, Vulkan defines
  its precision as a multiplication and an addition, and Mesa splits it into
  the two unless the driver keeps it (`ffma_weak`). Split, about one
  quotient in eight came out an ulp off, which would make the activations
  differ from the CPU's on such a driver (`src/division.rs` models both on
  the host). The sampler's `ddiv` is the same in double precision.
- Page-locked host memory takes CUDA's calls (`PinnedBuffer`,
  `HostRegistration`, `copy_from_host` and `copy_to_host` with any pointer
  into such memory): a range is imported into every device that is open when
  it is locked (`VK_EXT_external_memory_host`), and a table of the process
  turns a host address into its address on a device, as CUDA's portable
  memory. **Memory for one device is the driver's** (#182): a `PinnedBuffer`
  made where its device is the only one open, or asked for one device
  (`PinnedBuffer::for_device`, `ares_gpu::HostDevice::pinned_for_device`: the
  prompt cache's checkpoints and pages and the host's embedding table and
  stages), is host memory the driver allocates and the host maps, entered in
  the same table. An import costs every submission on RADV: with buffer
  device addresses on, RADV names every allocation that is not the device's
  own in each submission (`radv_amdgpu_winsys_bo_make_resident`), an import
  of host pages is memory of the user to amdgpu, and amdgpu looks up every
  page of every such buffer in each submission again (`amdgpu_cs_parser_bos`,
  `amdgpu_ttm_tt_get_user_pages`). After a long sequence had locked about a
  GiB of checkpoints, a step of one row on an RX 9070 XT spent 100 ms of the
  host in its ten submissions, until a restart (read from the sources of
  Mesa and Linux and the tester's profile; the RTX 4070's driver shows no
  such cost). Memory the driver allocates without export is the device's own
  (`AMDGPU_GEM_CREATE_VM_ALWAYS_VALID`) and in no submission's list. A
  `HostRegistration` of the caller's memory, and a pinned buffer for several
  devices, stay imports: on RADV their bytes still cost every submission
  (`a_submission_costs_the_host_no_more_with_much_memory_locked_for_the_device`
  in `tests/gpu.rs` measures both). The kernel cannot pin the driver's
  mapping for I/O on amdgpu (TTM maps it with `VM_IO | VM_PFNMAP`), so
  direct I/O on it fails with `EFAULT`; `ares-store` then carries the prompt
  cache's pages to and from the drive through a transit buffer of 1 MiB per
  thread, still with direct I/O, and not through the page cache
  (`direct_io_on_memory_pinned_for_the_device_works_or_fails_with_efault` in
  `tests/gpu.rs`; NVIDIA's driver on the RTX 4070 and 3060 takes direct I/O
  on its mapping as it is). A mapping without write access (CUDA's `read_only`, a model file
  mapped read-only) is refused by name where the driver does not import it,
  as NVIDIA's does not (it pins the pages for writing); nothing registers
  such memory today.
- **Where device memory lives** (`src/placement.rs`, #134). A device buffer takes the first
  device-local type the CPU cannot map (the same on RADV with and without resizable BAR, held by
  host tests on RADV's tables), never a protected type or AMD's uncached one. That type is no
  promise of video memory: RADV asks amdgpu for every allocation of it as "video or system
  memory", amdgpu places a new buffer that does not fit in the video memory free at that instant
  in GTT, whole and without evicting anything, and a buffer of the process's address space that
  lies in one of its preferred places is never moved back; memory freed a moment earlier comes
  back from a worker after the unmapping. On the RX 9070 XT of #134 the layout chooser's probe
  (as large as the weights) was freed just before the weights' arena was made, and the 9.8 GiB
  of weights were read over PCIe for the life of the process (the reading of the source; not
  yet seen on the card); RADV's budget counted them as video memory all along. So an allocation
  of fresh memory of 32 MiB or more waits, while the budget shows less free in its heap than it
  needs, for memory the driver is still giving back (until the heap has room, nothing came back
  for 0.5 s, or 5 s in all), and is described afterwards with the kernel's count of the process
  before and after it where Linux reports one (DRM fdinfo, `drm-total-<region>` against
  `drm-resident-<region>`, for any driver; on older amdgpu such as Linux 6.8's,
  `amd-requested-<region>` against `drm-memory-<region>`). Where the kernel placed most of it
  elsewhere, it is freed and made once more after nothing more came back for 0.5 s; where the
  card has too little room in truth (RADV's budget can show up to 256 MiB more than there is:
  it rounds the size of video memory up to 256 MiB), the second one lands elsewhere too and is
  kept, with the warning. The server logs every such allocation at debug level
  (a warning where the kernel put it in system memory), the heaps and types at open, and after
  the load the driver's and the kernel's count per heap and region, with a warning by name where
  memory allocated for the device lives elsewhere. `VK_EXT_memory_priority` would not help on
  RADV: it reaches the kernel only through the lists of a submission, which RADV's per-process
  buffers are not on.
- **Unified memory** (#207). A device is taken to share the system's memory when it is an
  integrated GPU (`VkPhysicalDeviceType`; Intel's iGPUs, AMD's APUs): `Device::unified_memory`,
  `ares_gpu::Device::unified_memory`. Its device-local heap is system memory, so a large
  allocation there neither waits for memory given back nor is made twice, and nothing of it is
  counted as displaced: the kernel's resident count on such a device is only what was touched
  yet (on the Arrow Lake iGPU every allocation of 32 MiB or more waited 0.5 s, was made twice
  and was warned about). The plan's one pool of memory for such a device is the pipelines'.
- **The largest buffer** (#257). `maxBufferSize` (VK_KHR_maintenance4), at most
  `maxMemoryAllocationSize`, is read at open (`Device::max_buffer_size`; Mesa's ANV reports
  4 GiB on an iGPU of 46 GiB, NVIDIA's driver 1 TiB). A larger buffer is refused by name before
  the driver is asked. An arena that is larger is held by `ares_gpu::Arena`: one range of
  offsets in buffers cut where a tensor begins, each under the limit, so that no tensor lies
  across two (the addresses of two buffers are not contiguous); a tensor alone larger than the
  limit is refused by name. On CUDA and under the limit it is one buffer. The pages of K and V
  are one buffer a device: the dense pipeline's plan holds the pool under the device's largest
  buffer (`plan::pages_that_fit`), so the iGPU's default context is what 4 GiB of pages hold,
  and a named context past it is refused by that limit. The weight arenas of both pipelines
  are an `Arena` (`dense/load.rs`, `mixture/load.rs`; the 27B's 6.4 GiB are two buffers on
  ANV): the loader writes each tensor into the buffer that holds it, and a matrix rearranged
  into the device layout takes its file form's moment at the end of the arena only where that
  lies in one buffer, else in a scratch buffer of its own; the DFlash drafter's weights
  (about 1 to 2 GiB) and the recurrent state of the slots (its size per sequence times
  `--parallel`, about 150 MiB a sequence for the 27B) are single buffers that stay under it
  unless `--parallel` is in the twenties.
- Its Q4_K kernel is not a port of the CUDA baseline but already restructured
  (a warp reads one block with consecutive weight and activation loads, a
  workgroup computes four output rows): 17408 x 5120 with one activation row
  takes 0.14 ms on the RTX 4070 (363 GB/s of weights) and 0.26 ms on the RTX
  3060 (194 GB/s). The straight port of the CUDA baseline's layout measures
  69 and 30 GB/s on Vulkan, which points at that layout, not at the backend,
  as what holds the CUDA baseline back.
- The twelve weight types that have a device layout on CUDA have it on
  Vulkan too, rearranged by a shader into the same bytes
  (`ares_quant::layout` is the specification both are tested against byte
  for byte), so one upload format serves both backends. One family of
  kernels on cooperative matrices serves every row count from that copy,
  from the first row, with a table per device from a measurement at load
  and the same API as CUDA's. The other types run their file-layout kernels
  (integer dot products for few rows, cooperative matrices through a decoder
  per type for many). Measured 2026-11-11, a pass over all weights of
  Qwen3.8-27B on the two cards (split 0.625 / 0.375), device layout against
  file layout: one row 21.9 against 21.6 ms, eight rows 24.0 against 40.7,
  sixteen 33.6 against 96.8, sixty-four 68.1 against 102.4. CUDA's device
  layout took 23.4, 25.4, 31.0 and 69.7 ms for the same passes (before its
  few-row kernels). At 1024
  rows a Q4_K matrix runs at 88.5 / 39.9 TOPS on the RTX 4070 / RTX 3060
  and Q6_K at 75.5 / 34.3 *(measured by the agent that built the kernels;
  CUDA: 88.8 / 39.3 and 74.5)*.
- **Prompts without cooperative matrices** (#216). Intel's integrated GPUs,
  AMD before RDNA3 and older NVIDIA cards have no `VK_KHR_cooperative_matrix`;
  their prompt products run the f16 paths on tiles in shared memory
  (`mm_tf_<type>` and `mm_th_<type>`, generated by `build.rs` from
  `shaders/mm_tile_head.glsl` and `mm_tile_core.glsl`): the same push
  constants, grid, tiles of 64 weight rows by 64 activation rows, decoders
  (`mmd_<type>.glsl`) and f16 activations as the kernels on cooperative
  matrices, with the products of llama.cpp's `mul_mm.comp` without them
  (each invocation keeps 8 x 4 sums and multiplies pairs of f16 from the
  tiles with fused multiply-adds). `mm_tf` unpacks each pair to f32 and sums
  in f32 (`PrefillPath::F16`); `mm_th` multiplies the pairs in f16 into f16
  pairs and adds them to f32 after every 64 values of K
  (`PrefillPath::F16Flush`, the same scaled activations as on cooperative
  matrices), for devices that run f16 at twice the rate of f32. Its sums
  round after every product where the matrix units round a wider sum of 16,
  so they lie about 1.6 times as far from the exact product (0.09 % against
  0.055 % of a sum's size), far below the decode kernels' 1 %. Which of the
  two `Precision::Fast` takes is a probe at load (a Q4_K matrix of 1024 x
  4096 by 256 rows, best of three each): f32 sums within a third of the time
  of f16 sums serve, as `Kernels::tensor_cores_full_rate` decides it on
  cooperative matrices. They need f16 arithmetic (`shaderFloat16`, now
  switched on wherever a device has it) and 38912 bytes of shared memory,
  and no subgroup operation, so their pipelines require no width
  (`Lanes::Any` in `src/module.rs`): the compiler picks the one that suits
  their registers. On the Arrow Lake iGPU of the test machine (Mesa's ANV)
  the probe took 210 ms at the engine's required 32, where the compiler
  spilled the 8 x 4 sums, and 19 ms at the 8 it picks, with none spilled.
  `mm_th` keeps f16 values below the normal range (the `DenormPreserve 16`
  execution mode): the activations are scaled below 1, so many products of
  a small weight are that small, and ANV flushes them to zero by default,
  which put the ternary types' sums 1 to 5 % off. It is used only where the
  device can keep them (`shaderDenormPreserveFloat16`); elsewhere the tiles
  sum in f32 only. A device with both
  families takes the faster for the f16 paths by the same probe with f32
  sums, named with the other probes in the load log's line of products
  (`Kernels::prefill_family`); the int8 kernel and the device layouts stay
  on cooperative matrices, and the device layouts take their shapes by the
  matrices' own rate (`coop_rate_*.comp`, measured wherever the device has
  f16 cooperative matrices, whichever family won). A device whose
  cooperative matrices multiply int8 but not f16 keeps the int8 kernel for
  `Precision::Fast` (Q4_K; its other types take the f16 tiles), not measured
  against the tiles. On the RTX 4070 / 3060 the probe took 0.068 /
  0.19 ms on the tensor cores and 0.33 / 0.72 ms on the port's tiles (6.6 /
  3.0 TFLOPS), so the tensor cores serve there; with
  `ARES_TEST_VULKAN_PLAIN=1` (the test binaries and the server take it) the
  tiles serve and the tests of the prefill and of the model run them. Two
  changes to the port's loop, each measured on the iGPU and on the test
  machine's RTX 5060 Ti with its matrices hidden, best of three, alternating
  (2026-12-07): the words of two pairs of K of a row read together, and the
  next step's data loaded after the products, not before them (which frees
  the registers it held during them). The probe with f32 / f16 sums went
  from 19.3 / 21.3 to 10.7 / 13.6 ms on the iGPU (200 GFLOPS) and from
  0.258 / 0.274 to 0.270 / 0.197 ms on the RTX 5060 Ti, where f16 sums then
  serve; the order of the loads alone was 11.9 against 10.7 ms on the iGPU
  and 0.268 against 0.270 on the RTX.
  There is no int8 kernel without cooperative matrices yet (integer dot
  products on tiles, llama.cpp's `mul_mmq.comp`), and no f32 decoders for a
  device without `shaderFloat16`, which is refused by name.
  On the iGPU the 27B UD-IQ2_XXS's steps of 16 rows and more outlast i915's
  20 s for one submission (a 64-row step takes 18.8 s), the driver ends
  them and their results are lost without an error: garbled replies. The
  rows of a step are not bounded by its price yet; the load warns when a
  measured step takes 5 s or more (`long_step_warning` in
  `crates/server/src/load/start.rs`), and `--ubatch-size 64` or `8` avoids
  it there.
- The layer kernels exist with CUDA's semantics and are held to the same
  references. Since 2026-11-29 they have every one the 27B's step on one
  device calls on CUDA (the tensor split's merge through push slots and its
  merges that write f16 activations are not built): the embedding gather from the rows a device keeps and the rows the
  host staged (`EmbedRows`), the gated norm and SwiGLU in both forms of
  activations (int8 and f16; the f16 kernels compute a row twice, with the
  same `precise` arithmetic as the int8 ones, where CUDA's keep it in
  registers, so they take any width, and their bytes equal the conversion of
  the values the int8 form keeps; like the conversion they need f16
  arithmetic in shaders (`shaderFloat16`, switched on wherever a device has
  it), and are refused by name elsewhere), `place_rows`, and
  `add_to_f32`. The int8
  form of activations is CUDA's byte for byte, the f32 copy of the values
  behind the codes and pairs included (`ares_quant::act::Layout`), which the
  decode kernels of the float types read: one form for every product of a
  few rows. The delta rule rounds a state held in f16 after every row, as
  CUDA's does, so that the rows of a window, a prompt or a commit go on from
  the values a step of one row stores.
- Attention exists for every stored K/V format (`f16`, `q8` and the formats
  with a tile mean down to `q4`, separately for K and V), over dense ranges,
  lists of ranges and prefixes that several sequences share, with the kernels
  that append new cells and convert exact tiles. The bytes it writes are the
  CPU reference's (`ares_quant::kv`, which CUDA's are held to as well),
  checked byte for byte; its
  output equals `KvHead::attend` within 1.1e-5 of the largest output element
  on random rows, on the captured rows of Qwen3.8-27B and for every pair of
  formats and both head sizes, on both cards (the reference's tolerance for
  an `f32` kernel is 2e-5; CUDA's tensor-core kernels are held to 8e-3).
  There is no tensor-core instruction in it. An item (some rows of one KV head
  over a list of ranges, as the CUDA plan cuts them) is one workgroup that
  takes a cell per invocation for the scores and a slice of the columns per
  invocation for V, in `f32`, with the rows decoded in registers; it holds up
  to 16 vectors (the query heads of its rows; 8 on a device with less than
  28 KiB of shared memory) where CUDA's hold 64. A window planned as alone
  (`Planner::window`: the rows of a draft window, a row generated without
  drafts) gets for each row the pieces it has as the only row of a step, so
  its bits do not depend on what else the step holds, and may read one tile
  from an entry it names instead of the table's (the swapped tile of a
  window, as on CUDA). The bounds of a plan's state slots and bytes
  (`PlanConfig::state_slots_bound`, `plan_bytes_bound`) are CUDA's, worked
  out for this backend's items of 16 vectors. The planner aims for three
  workgroups for each multiprocessor, as CUDA's does; Vulkan does not report
  their count, so it is measured at load, by how many workgroups of 1024
  invocations the device runs at once (46 and 27 on these cards, the same in
  every load). The device needs what the quantized weight kernels need and
  shuffles in a subgroup.
  Measured 2026-11-12 on the shape of Qwen3.8-27B (head size 256, 4 KV heads
  of 6 query heads), one attention layer, the best of two runs, Vulkan next
  to CUDA on the same card, `ARES_LIBCUDA` from the p2p bench:

  | case (per layer) | RTX 4070 Vulkan us | RTX 4070 CUDA us | ratio | RTX 3060 Vulkan us | RTX 3060 CUDA us | ratio |
  | --- | ---: | ---: | ---: | ---: | ---: | ---: |
  | f16/f16 1 rows over 1024 | 27 | 20 | 1.36 | 41 | 47 | 0.87 |
  | f16/f16 8 rows over 1024 | 62 | 34 | 1.84 | 121 | 109 | 1.11 |
  | f16/f16 64 rows over 1024 | 229 | 174 | 1.32 | 611 | 335 | 1.82 |
  | f16/f16 1 rows over 32768 | 358 | 307 | 1.16 | 494 | 526 | 0.94 |
  | f16/f16 8 rows over 32768 | 943 | 415 | 2.27 | 2,336 | 818 | 2.86 |
  | f16/f16 64 rows over 32768 | 7,023 | 3,229 | 2.17 | 16,779 | 6,101 | 2.75 |
  | f16/f16 1 rows over 262144 | 2,568 | 2,267 | 1.13 | 3,504 | 3,957 | 0.89 |
  | f16/f16 8 rows over 262144 | 7,928 | 2,728 | 2.91 | 18,885 | 5,822 | 3.24 |
  | f16/f16 64 rows over 262144 | 58,219 | 24,983 | 2.33 | 137,887 | 47,610 | 2.90 |
  | f16/f16 list of 2051 over 32768 | 38 | 32 | 1.19 | 76 | 92 | 0.83 |
  | q8/q8 1 rows over 1024 | 55 | 28 | 2.01 | 83 | 49 | 1.68 |
  | q8/q8 8 rows over 1024 | 108 | 40 | 2.74 | 226 | 115 | 1.97 |
  | q8/q8 64 rows over 1024 | 361 | 206 | 1.75 | 1,048 | 382 | 2.75 |
  | q8/q8 1 rows over 32768 | 493 | 217 | 2.27 | 888 | 480 | 1.85 |
  | q8/q8 8 rows over 32768 | 1,776 | 382 | 4.65 | 4,175 | 782 | 5.34 |
  | q8/q8 64 rows over 32768 | 45,696 | 3,378 | 13.53 | 32,521 | 6,335 | 5.13 |
  | q8/q8 1 rows over 262144 | 3,463 | 1,376 | 2.52 | 6,688 | 3,552 | 1.88 |
  | q8/q8 8 rows over 262144 | 15,954 | 2,447 | 6.52 | 32,716 | 5,396 | 6.06 |
  | q8/q8 64 rows over 262144 | 103,061 | 25,989 | 3.97 | 260,029 | 49,401 | 5.26 |
  | q8/q8 list of 2051 over 32768 | 71 | 39 | 1.81 | 147 | 72 | 2.06 |
  | q4/q4 1 rows over 1024 | 60 | 46 | 1.29 | 78 | 74 | 1.05 |
  | q4/q4 8 rows over 1024 | 106 | 41 | 2.55 | 200 | 105 | 1.90 |
  | q4/q4 64 rows over 1024 | 375 | 210 | 1.79 | 860 | 391 | 2.20 |
  | q4/q4 1 rows over 32768 | 426 | 196 | 2.17 | 818 | 445 | 1.84 |
  | q4/q4 8 rows over 32768 | 1,655 | 411 | 4.03 | 4,146 | 934 | 4.44 |
  | q4/q4 64 rows over 32768 | 12,787 | 4,208 | 3.04 | 31,231 | 7,988 | 3.91 |
  | q4/q4 1 rows over 262144 | 3,056 | 930 | 3.29 | 6,193 | 2,587 | 2.39 |
  | q4/q4 8 rows over 262144 | 12,978 | 2,701 | 4.80 | 33,379 | 6,082 | 5.49 |
  | q4/q4 64 rows over 262144 | 102,631 | 33,304 | 3.08 | 251,630 | 63,071 | 3.99 |
  | q4/q4 list of 2051 over 32768 | 80 | 61 | 1.30 | 137 | 117 | 1.17 |

  Where Vulkan is behind and what bounds it. With one row of `f16` over
  32768 or more cells it is within 16 % of CUDA on the RTX 4070 (418 GB/s of
  the card's 504 over 262144 cells) and 6 to 11 % faster on the RTX 3060:
  memory bound. With one row of `q8` or `q4` it takes 1.05 to 3.3 times as
  long on both cards: each invocation walks the row of its own cell through
  2-byte loads (the groups of the formats are 2-byte aligned) and unpacks the
  bit planes into `f32` before the products, so the kernel is bound by
  instructions and not by memory (165 and 99 GB/s on the RTX 4070 against
  CUDA's 413 and 321 for one row over 262144 cells). Windows of 8 and 64
  rows take 1.1 to 6.5 times as long, mostly 2 to 5: an item holds 16
  vectors, two rows of six heads, so a window of 8 rows is four items per KV
  head that each read every cell (CUDA: one item of 48 vectors on tensor
  cores), and 64 rows read them 32 times. A kernel for wide windows on the
  cooperative matrices that the weight kernels already use is not built.
  A list of 2051 cells takes 0.83 to 2.1 times as long as CUDA's.
  One entry stands out: `q8`, 64 rows over 32768 cells, on the RTX 4070 takes
  45.7 ms in both runs of the whole table, 13.5 times CUDA's. Alone in a
  process it takes 12.6 ms (3.7 times CUDA's) with a planner target of 78, 121
  or 138 workgroups, as it did in four earlier runs of the whole table, so it
  is not the plan; it depends on what ran before or where the pools lie, and
  the cause is not found.
- The sampler (`SamplerKernels`, `shaders/sample_*.comp`, `lp_*.comp`,
  `draft_*.comp`) has every step, record and entry point of CUDA's:
  corrections and masks, the token map and slices of the vocabulary as
  several devices hold them, the radix descents of top-k, top-p and typical
  sampling, top-n-sigma, min-p, XTC, temperature and its dynamic form,
  mirostat 1 and 2, the draw, the probabilities before and after the chain,
  and the draft kernels (picks into the next records, hidden-state gather;
  the carry of a draft chain's hidden state from step to step was dropped on
  both backends, it had no caller). `tests/sampler.rs` is the twin of
  CUDA's: 1312 rows of 41 settings, four shapes of rows and vocabularies
  from one token to Qwen's equal the records of `sample_reference` bit for
  bit on both cards, and so do rows with corrections and masks, with a token
  map, with the vocabulary cut into two or three slices whose exchange is
  added on the host, and in batches of different sizes that share one
  scratch area; so do CUDA's rows whose best tokens crowd together and a row
  with no finite logit at all, whose probabilities stay minus infinity (until
  2026-11-29 the probability of its pick came out `-0.0`). A second test
  holds each function of the arithmetic (the
  weight, both logarithms, the exponential, the power, the Gumbel noise, the
  terms of a token, the division and the square root in double precision, the
  conversions of 64-bit integers) to `ares_sampler::arith` over 20 000
  random inputs from every range the sampler reaches, bit for bit on both
  cards. The code is CUDA's operation for operation, with these differences:
  - No 64-bit atomic (an optional feature on Vulkan, which the first
    mirror already avoided): every chunk of the vocabulary writes its best
    score, or its sums, into the scratch area, and the kernel that follows
    takes the maximum or adds them. The row's state is 128 bytes.
  - Subgroup operations of whatever width the device reports (at least 8)
    and shared memory for one value per subgroup; a maximum or a sum of
    64-bit numbers goes through 32-bit halves or 16-bit limbs, so that the
    64-bit subgroup types are not needed.
  - Division in single and double precision is corrected to the correctly
    rounded quotient by its exact remainder (the division of a shader is
    only within a few ulp; `div_rn` and `ddiv`, no `fma`), and every
    operation is `precise`, so that nothing is fused into a multiply-add.
  - **Double precision.** The reference uses IEEE doubles where a row needs a
    handful of numbers: the entropy and the deviation of a set, the dynamic
    temperature, the limit of mirostat 2, the exponent that mirostat 1
    estimates, the logarithm of the sum that a probability is divided by.
    The kernels repeat them with `double`, which needs the device feature
    `shaderFloat64`; both cards have it, and their addition, subtraction,
    multiplication, division (the corrected form),
    square root, and conversions between 64-bit integers, `f32` and `f64`
    equal Rust's in every bit tested. A device without `shaderFloat64` is
    refused at `SamplerKernels::load` with that reason; no other precision is
    substituted, since a sampler that diverged from the reference in the
    last bit would no longer give a seed the same text on both backends.
    (A soft-float library in 64-bit integers would give the bits on every
    device; it is not built.) Denormal results, and the order of NaNs and
    infinities in arithmetic, are left to the device: the shaders test the
    special logits on their bits, and a logit in the denormal range is not
    in the tests.
  - A device is also refused for less than 32 KiB of shared memory (the
    histograms of the descent) or workgroups of fewer than 256 invocations,
    with the numbers it reports. Nothing asks for a device's name.
- **The model on Vulkan (2026-11-30).** `qwen35` (the 27B and the smaller
  models of its architecture) runs on one Vulkan device through the same code
  as on CUDA: `ares-gpu`'s trait `Gpu` names a backend by its types, with
  traits of `ares-cuda`'s methods for the device layer, the kernels, the
  attention planner, the mesh and the lane, implemented by `Cuda` (forwarding,
  so a generic caller on CUDA runs what it ran) and `Vulkan` (converting the
  plain data, which is `ares-cuda`'s, into its twins). The shared blocks,
  `qwen35`'s part, the runtime's executor and its links are generic over it,
  with CUDA as the default type where a type names a backend (Flash-Next's code
  stays on CUDA as it is); `Model::open_vulkan` builds a part on Vulkan, and
  the server takes Vulkan devices with `--backend vulkan`, or where the CUDA
  driver reports no device of a class the build runs. Page-locked memory that
  the engine books apart from a step (the RAM limit's checkpoints and pages,
  the host table of the embedding) is one enum of the two backends
  (`ares_gpu::HostDevice`), off the hot path; it follows CUDA's gate
  (`ares_gpu::gate`), so an import is never freed under a step that reads it.
  What is CUDA's only: the CUDA graphs (a part on Vulkan launches kernel by
  kernel), the image tower and the DFlash drafter's kernels (refused by name),
  the slots of a mesh and the pushed sums (so the
  tensor split's merges, and the server refuses a split on Vulkan), the expert
  and `qwen4exp` kernels. The facts the server's plan reads of a Vulkan device
  are the loader's, with the work-groups the attention kernels measured to run
  at once standing for CUDA's multiprocessors; its room is the free memory of
  the driver's budget, without CUDA's reserve or cap. Other programs count against that
  budget (RADV's budget of a heap is the heap less the larger of the process's own count and
  the kernel's count of the whole card), so the log of the device and a refusal for room say
  what is held elsewhere (other programs, and this process's CUDA contexts) and what this
  process already holds of the heap (`VK_EXT_memory_budget` counts a process's usage, so
  that is what its other Vulkan devices on the card still hold, such as the self-check's
  earlier loads) (#133: a self-check refused the 27B on an RX 9070 XT where it could take only
  9.89 of 15.8 GiB). What a load took is the growth of the process's own count of the heap,
  not the fall of the free memory: once a buffer lives in system memory the process's count is
  the larger one, and what other programs hold drops out of the difference. A build without the CUDA
  toolkit builds `ares-cuda` without kernels (it refuses every CUDA device), so
  a machine without `nvcc` builds the server for Vulkan.
- No direct route between the two cards works on this driver: an exported
  allocation is imported by the other card without an error and carries no
  data. The import is memory the importer already holds for something else:
  the probe that tells such an import apart (`Shared::exported`) wrote through
  it until chunk F2 and so wrote 256 bytes into whatever lay there (a
  mixture's dense weights under a split by layers, which then differed from
  the reference); the owner writes and the importer reads now. Sums go
  through host pages that both cards import, at the speed of
  CUDA's host route (55 against 47 µs for 10240 values; CUDA's peer route
  takes 18). Direct routes are built and untested for lack of hardware.
- The NVIDIA driver (615.78) has crashed at process exit in both
  directions: with devices still alive, and while destroying a device whose
  shader compiler thread was still working after hundreds of pipelines had
  been created. The tests leave without destroying their devices; the
  engine needs the same care at shutdown.

## The mixture models' kernels (#42)

The plan of 2026-12-06 ([pipelines.md](pipelines.md), steps 10 and 11): both pipelines call the
devices only through `ares-gpu` (the traits are there: `ExpertKernels`, `ExpertRowKernels`,
`MixerKernels`, `ExchangeKernels`, `IndexerKernels`, `NgramKernels`; the Vulkan side forwards
to the kernels below and refuses by name what is missing, `crates/gpu/src/vulkan/mixture.rs`,
held to CUDA through the traits by `crates/gpu/tests/mixture_traits.rs`), so the host logic of the mixture (the tiers, K and V in RAM,
drafting, the prompt cache) comes to Vulkan with them, and what Vulkan itself lacks is the
kernels `qwen4exp` launches (Qwen3.8-Flash-Next, Qwen4-35B-A3B). They are written in
`ares-vulkan` beside the pipeline work, each with the arguments of its CUDA entry point, so
that a trait can sit over both, and step 11 only wires them in. This is every device kernel
`qwen4exp` launches on CUDA (`crates/model/src/qwen4exp/device`, on main 4d754006) and where
Vulkan stands; "has" means the entry point exists with CUDA's arguments and is held to the
same references.

| Family (CUDA) | Entry points | What | Vulkan |
| --- | --- | --- | --- |
| Dense products (`Kernels`) | `quantize_activations`, `prepare_activations`, `prepare_prefill_activations`, `matvec`, `matmul`, `product` | the attention, recurrent and shared-expert matrices | has (the dense model's) |
| Float decode by decoder (`Kernels`) | `matvec_exact`, and `prefill_choice` for the log of a wide step's paths | the stream mixers' down, up and inject and the n-gram block's key and value, f32 activations, a decoder per weight type | has, for every weight type (the decoder of one value, `weight_value.glsl`, which the embedding gather and the n-gram rows share); both through `ares_gpu::Kernels` (Vulkan's path is chosen at load, never measured) |
| Pointwise (`Kernels`) | `add_f32`, `rms_norm_f32` | the wide part's residual adds (`part/wide.rs`) and the MTP block's norm (`part/mtp.rs`) | has (the dense model's) |
| Layers (`LayerKernels`) | `embed_gather`, `gather_rows`, `rope_table`, `attn_prep`, `head_norm`, `conv_window`, `conv_commit`, `delta_window`, `delta_commit`, `commit`, `gated_norm_quant`, `swiglu_quant`, `gated_norm_f16`, `swiglu_f16` | the recurrent layers (the delta rule in every variant) and what lies between products | has (the dense model's) |
| Step record (`StepRecord`) | `new`, `set_accepted`, `accepted_offset`, `mark_replay`, `tokens_offset` | the rows of a step by sequence; a replay segment writes no cells (the indexer reads the bit) | has |
| Attention (`AttentionKernels`) | `attend`, `append`, `convert` over lists of ranges | the sparse attention over the indexer's picks (the picks arrive as lists of ranges) | has, with the far pool (`FAR_ENTRY`, K and V in RAM) through a table of its pieces (below) |
| Router and top-k (`ExpertKernels`) | `logits`, `select` (`ares_expert_select`, `_pick`, `_group`), `route`, `route_pruned`, `predict`, `logits_rows`, `pick_rows`, `pick_rows_into` | the router's f32 logits, softmax, top-k with renormalised weights, the route record with its groups, pruning of picks only the file holds, the prediction of later layers' picks | has (`ExpertKernels`, below) |
| A drafter's expert layers (`ExpertKernels`) | `present`, `count_picks` | the bytes of the experts in VRAM, which a drafter's layer prunes by, and the router's picks counted for the host | has (`shaders/expert_drafter.comp`) |
| Experts in RAM (`ExpertKernels`) | `experts` with `far`, `price_in_ram` | an expert read where it lies in page-locked RAM, and what that costs a step | missing: refused by name (#214) |
| Choice of the expert kernels (`ExpertKernels`) | `choice`, `keep_choice`, `measure` with `ExpertChoice` and `ExpertSample` | which of CUDA's forms of the decode kernels (same bits) runs a shape, measured at load | has: one form, so `measure` probes nothing and chooses the default |
| Experts, decode (`ExpertKernels::experts`) | `ares_expert_gate_up_<type>`, `ares_expert_down_<type>` for 1, 2, 4 and 8 rows, every weight type; the speed forms `_w4_`, `_whole_`, `_rows_`, `down_fields_q2_0` (same bits) | the picked experts of up to 8 rows through the slot table, the wait for a missing expert, the host share | has, in one form per type (below) |
| Experts, many rows (`ExpertRowKernels`) | `plan_rows`, `rows_gate_up`, `rows_down`, `rows_experts` | prompts and windows: the picks sorted by expert on the device, tile kernels on the tensor cores | missing |
| Stream mixer (`Q4Kernels`) | `stream_norm`, `stream_write`, `stream_write_norm`, `squash`, `mix_quant`, `read_down`, `read_up` (the fused read of every type) | the hyper-connections (hc) of every half block, the head's mixer, the MTP block's input | has all; the fused read (`q4_read_down.comp`, `q4_read_up.comp`, without a peer) is 1.5 to 4.5 times slower than the separate kernels (its first launch is the slow half), so a read runs those (`stream_norm`, `matvec_exact`, `squash`, `matvec_exact`, `mix_quant`; `reads_fused` is false, below) |
| Shared expert's gate (`Q4Kernels`) | `gate_scale` | `out = y * sigmoid(s)` per row | has |
| Indexer (`Q4Kernels`) | `indexer_window`, `indexer_commit`, `block_scores`, `select`, `hand_over` | QSA: the pooled keys, the block scores, the picks as lists of cell ranges handed to the attention plan | has (below) |
| N-gram rows (`Q4Kernels`) | `ngram_decode`, `ngram_gate`, `ngram_window`, `ngram_commit` | the hashed n-gram embedding's rows the host fetched, its gate, its convolution and history | has, the rows in every weight type |
| Two devices on every layer (`Q4Kernels`) | `swap`, `route_split`, `route_recv` | partials and route records pushed into the peer's memory with flags | missing; they need a peer route, which this machine's Vulkan driver does not have (see the mesh above) |
| MTP block | `rms_norm_f32`, `stream_norm`, `stream_write`, the router and experts (layer 0 of the store, resident), the attention and indexer, `gated_norm_f16`, `swiglu_f16` | the draft block's layer | nothing beyond the families above (each named in its row) |
| Sampler and drafts (`SamplerKernels`) | the chain, `draft_put`, `draft_rows` | the device-side draft chain | has |

What is CUDA's only and stays so for now: the tensor split's push merges, the DFlash drafter
and the image tower (none is the mixture's own).

One difference of the platform shapes the expert kernels. CUDA's decode kernels wait on the
device for an expert the host is still uploading or computing: the host writes the table entry
or the claim from another stream while the kernel polls. On Vulkan a device has one queue, so
no second stream runs beside the waiting kernel, and on this machine's NVIDIA driver a kernel
that polls host memory never sees the CPU's write (above). Nothing can end such a wait, so the
Vulkan kernels keep CUDA's arguments and rules but poll once by default (`EXPERT_DEFAULT_POLLS`):
a group that is not there at the launch is NaN in the rows that picked it, as on CUDA after its
bound. CUDA's bound (`EXPERT_MAX_POLLS`, about 4e9 polls) would hold the device until the driver
resets it (a TDR after 2 s on Windows, a job timeout and a lost device on amdgpu); a longer wait
(`with_max_polls`) is for a route that can deliver during a launch, once one is measured to work.
What reaches the kernels in time is the wiring's question (step 11): a step on Vulkan hands the
experts' launch a record whose missing experts were uploaded or claimed before it ran. How, by
device (#214, `ares_vulkan::Handoff`, `ares_gpu::Device::expert_handoff`, measured with
`examples/vk_handoff_bench.rs`, [`../experiments/vulkan-mixture-kernels.md`](../experiments/vulkan-mixture-kernels.md)):
on a discrete card the step is split at a layer whose record may miss (the host waits for the
record, enqueues the uploads and then the experts: 21 to 36 us a layer more on the RTX 4070, 3060
and 5060 Ti); on unified memory the whole step is enqueued ahead and the layer's experts wait behind
a `HostGate`, a timeline semaphore the host signals once it has written the misses where the device
reads them (207 to 211 us a layer on the Arc iGPU with the host's write into imported host memory,
against 306 to 327 split; on one queue an upload cannot run behind a closed gate, so a discrete
card cannot take it). Nothing that waits for the queue may run while a gate holds it. The rule is
measured on Intel's integrated and NVIDIA's discrete GPUs only; the server logs each Vulkan
device's handoff at load and names a class it was not measured on (`Handoff::measured_on`: AMD's
cards and APUs, other integrated GPUs).

**The wiring (step 11, chunk F of the rebuild).** `mixture/` is generic over
`B: MixtureGpu` (`mixture/backend.rs`), so its parts, flow, store and session run on a Vulkan
device with the kernels above. What holds on Vulkan today: one device; steps of up to eight
rows (`Options::max_rows` is `MAX_BATCH` by default; a wider step loads `ExpertRowKernels`,
which Vulkan refuses by name), so a prompt goes through the decode kernels eight rows at a
time; experts beyond VRAM, handed over by a split of the step at each layer's experts (chunk
F2, #214): the part enqueues a decode layer up to the launch of its routed experts (the router,
the copies of its record and rows to the host, the shared expert: `Part::enqueue_layer_held`),
submits it, and the host serves the store until the record is followed and every expert it
misses is handed over (`ExpertStore::misses_handed`: uploaded with its table entry enqueued, or
computed on the CPU and its sums sent); the part's stream then waits for the store's upload
stream and its stream of replies (`Slots::hand_over`) and the experts are enqueued
(`Flow::enqueue_layer`), so the kernels' one poll finds every pick in a slot or claimed and
summed. The CPU's share of the misses takes part as on CUDA (the cost model's split). A device
whose handoff is `Gate` (unified memory) splits too for now; the gate (the host writing the
misses into memory the device reads) is not built. Held to a run with every expert in a slot
by `experts_uploaded_for_a_step_change_nothing_on_vulkan` (the same bits) and
`experts_computed_on_the_cpu_change_nothing_on_vulkan`; the partial states of the
attention plans sized for Vulkan's planner, measured once per device and process
(`MixtureGpu::frame_plan`), so the placement, the runtime's declared sizes and the part count
the same. The split by layers over Vulkan devices holds to the reference in both orders of the
RTX 4070 and RTX 3060 and with the bounds at every layer from 1 to 4
(`every_layer_matches_the_reference_on_vulkan_devices_split_by_layers`; the difference of
chunk F was the mesh's probe, see the mesh above). Refused by name: the exchange of devices on
every layer (a tensor split; two devices by default split by layers), the image tower. K and V
beyond VRAM: the far pool below (chunk I). The
MTP block's kept rows of the embedding table lie in host-visible memory of the device that the
host maps and the kernels read over the bus at its device address (`MixtureGpu::mapped_pinned`,
`PinnedBuffer::for_device` and `PinnedBuffer::device_ptr`, chunk F2); a link leaves out a pick
without a slot as on CUDA, so it needs no handoff of misses. Held to the reference's chain
link by link on one device (`qwen4exp_runtime`'s
`the_mtp_block_drafts_what_the_reference_drafts_on_vulkan`). Not built: the host gate on
unified memory (#214).

*The server's load* (`load/qwen4exp.rs`, chunk F2) is generic over the backend (`load_on`):
one Vulkan device, or several split by layers (the default where several are held; `--split
tensor` refused by name; the plan by numbers splits by layers too, with no peer route), steps of up to `MAX_BATCH` rows (`MixtureGpu::EXPERT_ROWS`
false: `--ubatch-size` or `--batch-size` above it refused by name), the K and V beyond the near
pages in RAM as on CUDA (the far pool below; the near pages by the price measured at load), the
MTP block as on CUDA, and no DFlash drafter
(`MixtureGpu::DFLASH` false: `--drafters dflash` refused by name). The plan by numbers (`outlook`, `ares setup`'s recommendation) plans the
same, with page 0 alone near as on CUDA (it measures no price). The 35B on the RTX 4070 through Vulkan: [qwen4-35b-vulkan.md](../experiments/qwen4-35b-vulkan.md).
Held to the reference by `qwen4exp_device`'s `every_layer_matches_the_reference_on_vulkan`; the
server by `real_qwen4`'s `qwen4_35b_answers_on_vulkan_devices` (one device and two split by
layers) and `qwen4_35b_drafts_with_its_block_on_one_vulkan_device`.

**The far pool: K and V beyond VRAM** (`src/attention/far.rs`, `ares_gpu::FarTable`, chunk I).
A mixture keeps the K and V of every page but the near ones (page 0, and those the near-page
price at load keeps) in page-locked RAM, which the attention reads over the link
(`crates/model/src/blocks/far.rs`, [host-memory.md](host-memory.md)); the indexer's keys stay in
VRAM, as on CUDA (#201). The pool is one range of address space per device part, locked in
pieces of about 64 MiB over all attention layers as the sequences reach far pages and given back
when no page in use lies in a piece. CUDA reads registered memory at its host address, so a
layer's far slots are one range there and its kernels read slot `s` at `far + s * entry`. On
Vulkan each locked piece of each layer is an import (`HostRegistration::mapped`) at an address of
its own. Of the two ways to make that one range for the device, the far pool takes **a table of
the pieces that the shaders index**, and not one import of the whole region at load:

- The kernels' `far_pool` on Vulkan is the address of the layer's table in VRAM with bit 0 set:
  the slots of a piece, then each piece's address (0 while it is not locked). `conv_slot` in
  `shaders/attn_common.glsl` reads a far slot at `table[1 + s / piece] + (s % piece) * entry`:
  one load of the table (in VRAM, cached) and a division per far cell, beside a read of the cell
  over the link. Without bit 0 the address is a copy of the far slots in one range (the stage a
  step on lent VRAM or a pass reads), which the shaders read as CUDA's do. `attn_item.glsl` (decode,
  windows and prompts alike), `attn_append.comp` (rows written straight into a format without a
  mean) and `attn_convert.comp` (tiles converted into the far pool) take it; `q4_select.comp`
  needs nothing, as it reads only bit 31 of an entry.
- The table changes between steps, where the far pool locks and unlocks its pieces:
  `FarTable::set` per piece and layer, then `publish`, which writes what changed and waits for it
  (a write of a few hundred bytes per piece of 64 MiB). A step names only pages of pieces that
  were locked before it was enqueued, and a piece is given back only when no page in use lies in
  it, so no step in flight reads an entry that changes. The copies of far slots (the stage, a page
  copied, a page to and from the prompt cache) take the piece's address from the same table
  (`FarTable::slot`), and stay inside one piece, as CUDA's copies already do.
- Why not one import of the whole region at load: it locks the K and V of the whole context at
  load, where [host-memory.md](host-memory.md) has them "required, as it is used" and nothing
  reserved. For Qwen4-35B-A3B (K and V in q8: about 9.7 KiB a token over its attention layers,
  2.43 GiB at its own 262144 tokens, [qwen4-35b.md](../experiments/qwen4-35b.md)) that is about
  0.3 GiB at 32k tokens and 1.2 GiB at 128k, taken from the tier of experts from the first
  second whatever the requests use. An import
  of host pages also costs every submission on RADV in proportion to its bytes (#182, above):
  the table imports only the pieces in use. And it is one buffer, which Mesa ANV's maxBufferSize
  of 4 GiB refuses at 512k tokens, where the pieces stay at about 64 MiB.

Held by `tests/attention.rs`'s
`a_far_pool_in_pieces_holds_the_bytes_of_the_pool_in_vram_and_reads_the_same` (appending and
converting into far pieces leave the bytes they leave in VRAM, and attention through the table
and through a copy in one range gives the same bits, on both cards), and by
`crates/model/tests/qwen4exp_runtime.rs`'s `_on_vulkan` far tests (a made-up mixture whose
prompts of 300 and 1500 tokens reach far pages in one and in up to six pieces answers token for
token as with every page in VRAM, K and V in `q8` and `q6`; a sequence that starts beyond VRAM;
MTP drafts over far pages).

The load's near-page price (`near_price` in `crates/model/src/mixture/runtime/near.rs`, which
decides how many pages stay in VRAM) runs on Vulkan as on CUDA, and no timed launch or upload
finds host memory in the device's caches: each follows a write of 128 MiB of VRAM, and a launch
then an untimed one over the VRAM pool, which caches all it reads but the far cells. The RTX 4070
on Vulkan keeps host memory it has read in its L2 of 36 MiB (four copies of the same 2 MiB from
page-locked RAM ran at 73 GB/s, of 64 MiB at 25 GB/s, the link's rate), where CUDA's mapped
memory is read over the link every time; a step reads its far cells once, and the weights it
reads after them leave none in the cache. For Qwen4-35B-A3B (K and V in `q8`) the 4070 measures
a far cell 107.6 ns more per layer and an expert's upload (2 MiB) 87 us on Vulkan, 63.6 ns and
87 us on CUDA (14.3 ns and 28 us on Vulkan with the caches holding the host memory); at 128k
tokens the plan on Vulkan keeps the first 913 of 1028 pages in VRAM. A prompt of 104953 tokens
at 128k with 711 pages near (a load before the untimed launch was added) read its far pages and
answered (131 tokens a second for the prompt, 36.7 for 64 tokens after it).

**The fused read of a stream mixer** (`Q4Kernels::read_down`, `read_up`, `shaders/q4_read_down.comp`,
`q4_read_up.comp`): CUDA's two launches with their arguments, less the exchange with a peer
(refused by name), for up to eight streams of up to 4096 values and a rank of up to 512, every
weight type decoded by `weight_value.glsl`, held to CUDA's within 1.3e-6 of the largest value
(`crates/gpu/tests/mixture_traits.rs`). It reads each matrix once for the rows of a step; the types
mixers come in (F32, F16, BF16, Q8_0) are staged in shared memory as CUDA stages them
(`shaders/q4_stage.glsl`), the others decoded from device memory. Its second launch alone beats
the whole separate chain for Q8_0 (2.2 to 3.0 times on the RTX 4070), but its first launch is slow
for reasons not found yet, and the pair is 1.5 to 4.5 times slower than the separate kernels on
every device measured, so `ares_gpu` does not choose it (`reads_fused` is false); the measurements
and what was ruled out are in the experiments file.

**The router and the experts' decode kernels** (`src/experts.rs`, `shaders/expert_route.comp`,
`shaders/expert_ffn.glsl`) have CUDA's entry points and arguments, record, slots and host
share; the plain data (`ExpertShape`, `RouteRecord`, `HostShare`, ...) are twins of
`ares-cuda`'s, held to each other by a host test of `ares-gpu` (`tests/expert_twins.rs`) until
they move into a crate without a backend.

- *The router's logits* are the F32 decode kernel on the f32 copy of the activations, as on
  CUDA. *The selection* is one workgroup of 1024 invocations with shared-memory trees for the
  maximum and the sum (no subgroup operation, so any width gives the same bits), and a pick's
  rank is counted against every expert of the row; CUDA counts only the candidates above a
  bound, which changes no rank. A device that runs fewer than 1024 invocations a workgroup is
  refused by name.
- *The experts* are a template over the weight type (the decoders of the decode kernels, and
  `expert_float.glsl` for F32, F16 and BF16, CUDA's `EngExpertFloat`) built for steps of up to
  1, 2, 4 and 8 rows, for all 28 weight types, as CUDA's plain form: gate and up in workgroups of
  8 warps per expert and 32 hidden values, quantized to int8 per 32 with `div_rn`, then down in
  4 warps of 2 output rows that add the experts in ascending order. CUDA's other forms (`_w4_`,
  `_whole_`, `_rows_`, Q2_0's down in its fields) give the same bits and are chosen by a
  measurement; they are not built, so there is no choice and no probe here, and the hidden
  values are stored in the order of their values (`hidden_order` 0).
- *The wait* for a missing expert polls the table entry and the claim with atomic loads of the
  queue family's scope (the device scope would need `vulkanMemoryModelDeviceScope`), at most
  `max_polls` times: once unless `with_max_polls` sets another bound (above).
- Tested on both cards (`tests/experts.rs`, the twins of CUDA's tests with the same references
  and bounds, 2026-12-06): the router on equal values, 512 experts with ten picks, the
  prediction, 9 to 70 rows, every pruning rule; the experts of every weight type as gate and up
  and as down, at the synthetic widths and at both models' (2560 x 640 and 2048 x 512), within
  0.500 of a step for the hidden values, 1.0e-7 of the down product over the device's own
  hidden values and 4.1 % rms of the exact layer; a row's bits alone and in steps of 2 to 8;
  a group the host claimed and summed before the launch, and a lost one, which leaves NaN in
  exactly the rows that picked it.

**The stream mixer's pointwise kernels and the n-gram rows** (`src/q4.rs`, `Q4Kernels` with
CUDA's entry points and arguments; `shaders/q4_*.comp`): `stream_norm`, `stream_write`,
`stream_write_norm`, `squash`, `gate_scale` and `mix_quant` (the gated mean, quantized with
`quantize_act.comp`'s arithmetic), and `ngram_decode`, `ngram_gate`, `ngram_window` and
`ngram_commit`. Their reductions are trees in shared memory. The n-gram gate takes its four
sums in float-float arithmetic (two f32 per sum, about 48 bits: exact products by Dekker's split,
compensated sums, every step `precise`, no fma) where CUDA takes them in f64, so it runs on a
device without `shaderFloat64` (Intel's Gen12); the sums are rounded once to f32 and the sigmoid
is taken in f32, so the gate may differ from CUDA's by an ulp or two. Tested on both cards
(`tests/q4.rs`, 2026-12-06) against the definitions in f64 (within 4e-6 of the largest value; the
gate within 1e-6, also for a dot product that cancels to 1e-4 of its terms) and against
`ares_quant`: the gated mean's codes and scales are the CPU's for the device's values, byte for
byte; the decoded table rows of every weight type are `ares_quant::dequantize`'s, exactly, or
within an ulp for the types whose value is a sum (Q4_1, Q5_1, Q2_K, Q4_K, Q5_K).

**The indexer's queries, pooled keys and block scores** (`Q4Kernels::indexer_window`,
`indexer_commit`, `block_scores`, `shaders/q4_indexer.comp`), with CUDA's arguments, the same
key pool and carried state, both key formats, and no key written for a replay. A workgroup of 64
invocations takes an item (a query head or a completed block) with the sums of squares as trees
in shared memory; the scores take an invocation per block with its dot products in the order of
the values (CUDA spreads a block over a warp; a first version). Any width a configuration may
give, as on CUDA (#254: keys of up to 256 values, up to 8192 query values a row; the 35B has 4
heads of 128, transformers' dense Qwen4 16 of 256): the scores stage a row's queries in shared
memory up to 4 heads of 128 and read wider ones from the buffer, the same values in the same
order. Tested on both cards (`tests/q4.rs`, at 4 heads of 128 and 16 of 256): the queries and
keys within 2e-6 of the definition (1e-3 for f16 keys), the scores within 1e-5 of the device's
own queries and keys, the carried state after the commit exactly.

**The indexer's selection and its hand-over** (`Q4Kernels::select`, `hand_over`,
`shaders/q4_select.comp`): CUDA's radix select of the K-th score with ties to the lowest block,
both rules, the two lists of ranges by kind of entry, and the cut of each list into the pieces
the attention plan reserved. The histogram of a round is counted with atomics in shared memory,
a word of the masks of the blocks above and equal to the K-th is built by one invocation, and the
prefix sums are trees in shared memory: no subgroup operation. The picks are a list of block
numbers in shared memory, as on CUDA, so nothing there grows with the row. It needs about 18 KiB
of shared memory, more than Vulkan's minimum of 16, and is refused by name on a device with less.
Tested on both cards (`tests/q4.rs`): rows from within the dense limit to 1 048 576 cells (past
2048 and 4096 pages, #236), scores that tie
in runs, both rules, tables of one kind and of mixed kinds, the cells equal to the CUDA tests'
reference selection and every list of its own kind of entry; the hand-over's pieces count their
cells from their start and add up to the lists. The plain data of `Q4Kernels` (the indexer's and
the n-gram block's shapes, the hand-over record) are twins of `ares-cuda`'s, held to each other
by `crates/gpu/tests/q4_twins.rs`.

**The exact products** (`Kernels::matvec_exact`, `shaders/mmvx.glsl` with the decoder of one
value `shaders/weight_value.glsl`, CUDA's `weight_value.cuh`, which the embedding gather and the
n-gram rows share): the float kernel (`mmvf.glsl`, which takes the decoder through two macros)
with each weight decoded as ggml decodes it, so its sums run in the float kernel's order; every
quantized weight type has its kernel, as on CUDA. Tested on both cards for all 28 weight types:
the bits of the F32 kernel on the decoded matrix, within 1e-6 for the types whose value is a sum,
and within 1e-5 of the product in f64.

**Their speed** (first versions, one timing each against CUDA's on the RTX 4070 and the RTX 3060,
[`../experiments/vulkan-mixture-kernels.md`](../experiments/vulkan-mixture-kernels.md); a first
picture, not a finding: one run at load 8.0, not below 1.5 and not A B A B, so other work on the
machine is in these numbers): the router 1.5 to 2.0 times CUDA's time, the experts 1.3 to 1.8, the mixer's norm and gated mean 1.2
to 1.5, the exact Q8_0 product 1.05 to 2.8, the selection 0.9 to 1.8, and the block scores 3.8 to
11 (an invocation per block, where CUDA spreads a block over a warp): the first to rework.

