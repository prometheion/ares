# What Ares can take from llama.cpp's Vulkan backend

llama.cpp (https://github.com/ggml-org/llama.cpp, MIT) was read at commit `075e6c75`
(2026-12-19, the newest pull of that day) for the first item of step 6: its Vulkan backend
`ggml/src/ggml-vulkan/`. Nothing was built or run; statements of behaviour are llama.cpp's
source and its issue tracker's, not measurements made here. Every finding was checked against
Ares at `d17d7940` (main of 2026-12-19). This study is not kept current. Paths are relative to
the llama.cpp repository unless they start with `crates/`, `docs/` or `tools/`.

The licence at that commit is MIT (`LICENSE`, "Copyright (c) 2023-2026 The ggml authors").
Code may be taken under [`AGENTS.md`](../../../AGENTS.md), with a header naming the
repository, file and commit, and an entry in `THIRD-PARTY-NOTICES`. Nothing was taken here.

The backend is about 20,000 lines in `ggml-vulkan.cpp`, beside `ggml-vulkan-buffers.cpp`,
`ggml-vulkan-comm.cpp`, `ggml-vulkan-codegen.cpp`, the debug and push-constant files, and the
GLSL shaders in `vulkan-shaders/`. It is larger than Ares's Vulkan layer because it also carries
the kernels' choices and workarounds for nine vendor families, several operating systems and
many driver generations. Ares is Linux-only (`README.md`) and uses push constants and buffer
device addresses where llama.cpp uses descriptor sets and, with those, per-node dependency
tracking. The parts that transfer are the device facts, the driver workarounds, the memory and
queue policies, and the places where Ares's one policy is narrower than llama.cpp's by driver.

Recent changes since 2026-12-11 (the newest commits in the pull read here), so a reading of an
older checkout misses them:

- Shaders are compiled on demand with `shaderc` (`d6d4bb97`, 2026-12-14) and generated epilogue
  fusions were added (`e3ddd015`, 2026-12-16); `ggml-vulkan-codegen.cpp` and
  `ggml-vulkan-shaderc.cpp` are new.
- Turnip on Adreno 6xx disables the packed integer dot product (`0c3b2052`, 2026-12-14); a
  shader-compiler consistency check was switched off in `shaderc`'s CMake (`0222d559`,
  2026-12-18).
- Scalar flash attention on RDNA uses wave32 with two row splits and Q in registers, about 2x
  faster than the previous wave64 path (`50e24fd0`, 2026-12-19); Honeykrisp stages K/V in
  shared memory for scalar attention (`d525f61e`, 2026-12-16).
- Multi-device buffer copies lock both devices while sharing a staging buffer (`ad73927e`,
  2026-12-16); native FP8 matrix products were added (`8a57e23d`, 2026-12-15); GCN got an
  n-first quantized matmul and the large tile for more types (`2dbf557c`, `ee08e615`,
  2026-12-14/09); PowerVR support was added (`99cb2135`, 2026-12-08).

## What Ares already has

These were found in llama.cpp in equivalent form and are not findings:

- **The compute queue avoids the graphics family** where one exists. llama.cpp does this by
  default and has `GGML_VK_ALLOW_GRAPHICS_QUEUE` to override it
  (`ggml-vulkan.cpp:5554-5561`); Ares chooses a compute-only family the same way
  (`crates/vulkan/src/instance.rs:516-525`).
- **Device naming, driver ranking and deduplication.** Ares's `llama_places`, driver ranks and
  the MoltenVK same-UUID exception were copied from llama.cpp
  (`crates/server/src/load/devices.rs:180-300`, `ggml-vulkan.cpp:6737-6820`), including the
  Mesa-Dozen last rank and MoltenVK's duplicate UUID bug (#2683).
- **`VK_KHR_maintenance4`'s `maxBufferSize` and `maxMemoryAllocationSize`.** Ares reads them and
  cuts arenas and pools under the limit (`crates/vulkan/src/instance.rs:782-791`, `:808-815`,
  `memory.rs:57-70`, `Arenas` in `docs/dev/architecture/vulkan.md`); llama.cpp reads the same
  values and refuses a larger buffer (`ggml-vulkan.cpp:5452-5466`).
- **Single-device host memory as the driver's own allocation.** Ares's
  `PinnedBuffer::for_device` and the prompt cache's checkpoints and pages are driver-allocated
  host-visible memory (`crates/vulkan/src/host.rs:189-195`,
  `crates/runtime/src/ram.rs:840-875`), which is llama.cpp's `ggml_vk_host_malloc` path on one
  device (`ggml-vulkan-buffers.cpp:303-327`). The remaining imports on AMD are #438 below.
- **Page-locked memory under the host heap (#346).** Ares caps the page-locked budget by the
  device's host heap, using `VK_EXT_memory_budget` less usage when there and the heap size less
  a quarter headroom otherwise (`crates/server/src/load/host_heap.rs:45-65`,
  `crates/vulkan/src/device.rs:710-725`). llama.cpp's runtime memory query clamps a driver's
  `heapBudget` to `heap.size` for the same reason, issue #29277
  (`ggml-vulkan.cpp:18559-18593`, `:18584-18586`). Ares's cap is the stronger one; llama.cpp
  has no equivalent of its load-time host-heap cut.
- **An f16 denormal-preserve execution mode.** Ares emits `DenormPreserve 16` and the
  `SPV_KHR_float_controls` capability in `crates/vulkan/shaders/mm_tile_head.glsl:24-34` where the device
  reports `shaderDenormPreserveFloat16`; llama.cpp patches the same execution mode, extension
  and capability into every SPIR-V module at pipeline creation
  (`ggml-vulkan.cpp:668-741`).
- **Unified memory as a separate fact.** Both call a device with `eIntegratedGpu` unified
  (`ggml-vulkan.cpp:5481`; Ares `crates/vulkan/src/instance.rs:787`). Ares treats large allocations there
  as system memory and does not wait for VRAM or retry them (#207,
  `crates/vulkan/src/placement.rs`); llama.cpp prefers host-visible device-local memory on UMA
  (`ggml-vulkan-buffers.cpp:225-230`).
- **Cooperative-matrix shapes are read from the driver and checked against the kernels.**
  Ares reads subgroup-scope shapes and requires `runs_32` for the tile kernels
  (`crates/vulkan/src/instance.rs:692-717`, `prefill.rs:174-190`, `:235-300`). What Ares lacks
  is llama.cpp's vendor/driver gate around the extension: #440 below.
- **A measured choice between f16 prefill families and accumulation.** Ares probes the tile
  family against cooperative matrices and probes f16 accumulation at load
  (`crates/vulkan/src/prefill.rs:300-380`). llama.cpp's rules are still a table of vendor and
  driver facts in places; that part does not need copying.
- **Pipeline creation records its time and slowest pipelines** (#345/#369,
  `crates/vulkan/src/module.rs:328-348`, `docs/dev/architecture/vulkan.md`); llama.cpp has
  `GGML_VK_PIPELINE_STATS` for per-pipeline register statistics, not load-time totals
  (`ggml-vulkan.cpp:5371-5372` is the fault extension; stats at `:865-905`).
- **Batches bounded against driver timeouts.** Ares measures each batch's device time and
  bounds it by a time budget (`crates/vulkan/src/stream.rs`, `docs/dev/architecture/vulkan.md`,
  #255/#269); llama.cpp estimates batches by flops and lowers the cap on weak AMD GPUs from
  their shader core count (`ggml-vulkan.cpp:17555-17570`). Both came from the same timeout
  problem; neither design is missing from the other.
- **`VK_EXT_memory_priority` is not a lever.** llama.cpp enables it only with
  `GGML_VK_ENABLE_MEMORY_PRIORITY` (`ggml-vulkan.cpp:5360-5362`); Ares already records why it
  does not help on RADV (`docs/dev/architecture/vulkan.md`, "Where device memory lives").
- **No-backup placement plus the kernel's own count.** Ares watches where a large allocation
  really lands through DRM fdinfo and retries it (`crates/vulkan/src/placement.rs`); llama.cpp
  has no such check and its issue tracker shows the cost (#32743, #33498 below). This is one of
  Ares's advantages; keep it.
- **Ares has its own cross-device staged copy route.** `crates/vulkan/src/mesh.rs` builds the
  peer, host and staged routes and picks the first that works; on the development machine the
  mesh takes the host route. What is missing is avoiding the imported host route on AMD: see
  #438.
- **No copies of llama.cpp's `GGML_VK_*` switches.** Ares takes no options for pure improvements:
  its rules are decided from device facts or measured at load. llama.cpp has dozens of
  environment switches for workarounds and tuning (`GGML_VK_DISABLE_COOPMAT`,
  `GGML_VK_PREFER_HOST_MEMORY`, `GGML_VK_DISABLE_ASYNC`, ...). Port the underlying decision,
  not the switch, and only where Ares's rule allows an option.

## Device and driver facts

llama.cpp identifies architecture from extensions and properties, never from a device-name
string, except one Intel DG1 async workaround (`ggml-vulkan.cpp:5441-5444`) and Alchemist's
PCI ID range (`:2189-2191`). `get_device_architecture` is at `ggml-vulkan.cpp:7-155`:

- **AMD:** no `VK_EXT_subgroup_size_control` or a 64/64 subgroup range is GCN; a 32 to 64 range
  is RDNA. Among RDNA, `wavefrontsPerSimd == 20` is RDNA1, `shaderFloat8` is RDNA4, integer dot
  4x8 mixed signedness accelerated is RDNA3, else RDNA2.
- **Intel:** `VK_EXT_subgroup_size_control` and integer dot required; minimum subgroup size 16
  is Xe2, 8 with signed 4x8 packed integer dot is Xe1.
- **NVIDIA:** no cooperative matrices is pre-Turing; with `VK_NV_shader_sm_builtins`,
  `shaderWarpsPerSM == 32` is Turing (later architectures report 48).
- **Qualcomm:** cooperative matrices plus `VK_QCOM_cooperative_matrix_conversion` is Adreno.
- **Apple / Honeykrisp:** Apple's vendor ID and `VK_KHR_portability_enumeration` on macOS;
  Mesa Honeykrisp on Asahi Linux does not report `VK_VENDOR_ID_APPLE`, so matmul configuration
  checks `driverID == eMesaHoneykrisp` (`ggml-vulkan.cpp:6252-6264`).

Ares's `DeviceInfo` already carries vendor ID, device ID, driver ID, driver version, device
type, PCI address and UUID (`crates/vulkan/src/device.rs:50-79`), but its Vulkan choices read
only capability bits. The findings below use those fields.

### AMD (GCN, RDNA1 to RDNA4; RADV, AMDVLK and the AMD proprietary driver)

- **Host imports are off on all AMD devices.** `ggml_vk_host_buffer_import_usable` is false
  for `VK_VENDOR_ID_AMD` because amdgpu re-faults every imported page on each submission
  (`ggml-vulkan.cpp:5215-5218`); `multi_device` host import is false for AMD
  (`:6845-6883`), single-device host memory is driver-allocated (`ggml-vulkan-buffers.cpp:281-327`
  and `:355-384`), and the AMD all-reduce uses driver-allocated private buffers and a relay
  thread (`ggml-vulkan-comm.cpp:83-91`, `:261-306`, `:398-400`). This is issue #438 against
  Ares.
- **Cooperative matrices are gated on the AMD proprietary and AMD Open Source drivers** to
  RDNA3/RDNA4, because the driver reports them on every GPU (`ggml-vulkan.cpp:19774-19782`,
  applied at `:5537-5541`). The large coopmat tile is gated on AMD proprietary driver 2.0.416
  (Adrenalin 26.10.1) and on RADV/GCN only for selected types (`:2194-2228`, `:2476-2486`).
- **The AMD proprietary compiler crashes on two flash-attention variants.** `q_in_regs` and
  the coopmat1 flip shader are disabled on the proprietary driver (`:1462-1477`); discrete
  RDNA3 also turns `q_in_regs` off above head size 64 (`:1464-1466`, commit `a96a04da`).
- **RDNA wave widths and occupancy.** RDNA1/2 default to wave32 with per-pipeline overrides
  (`:2122-2165`); coopmat1 uses wave32 where the range allows ("RDNA3.5 preferred wave32",
  `:2356-2363`), with a wave32 "magic bias" only on RDNA3 with the proprietary driver, not
  RADV or RDNA4; scalar attention on RDNA uses wave32, two row splits and Q in registers for
  head sizes 64/128 at large row counts (`:1381-1398`, commit `50e24fd0`); RDNA4 pads the
  occupancy limiter in the `q_in_regs` path (`:1499-1502`) and does not take the compute-buffer
  compact path (`:10414-10415`).
- **RADV-specific choices.** The compute queue is preferred over graphics
  (`:5554-5561`); the dedicated transfer queue is preferred on AMD discrete non-GCN GPUs
  (`:6298-6312`); the GCN large tile is RADV-only for selected types (`:2194-2228`); GCN gets
  an n-first quantized matmul (`:3495`).
- **Submissions.** Weak AMD GPUs lower the flop cap per submission from their measured shader
  core count (GCN below 32 cores: 0.5 GFLOP per core; RDNA below 24: 2 GFLOP per core,
  `ggml-vulkan.cpp:17561-17570`), and `ggml-vulkan.cpp:1595-1601` has an old-AMD-Windows flag
  in the FA pipeline state.
- **MMVQ.** AMD skips MMVQ for K < 2048, and uses it for Q8_0 only on GCN
  (`:8464-8473`, see the comment on #57).

### Intel (Xe1, Xe2, Xe3; ANV and the Windows driver)

- **Cooperative matrices on the Windows proprietary driver** are turned off on Xe1 discrete
  GPUs (Alchemist), where llama.cpp's tests fail, and its coopmat matmuls on Windows use
  `SHMEM_STRIDE_PAD = 0` and `APPLY_SLM_A_RESHAPE = true` specialization constants
  (`ggml-vulkan.cpp:19784-19788`, `:1951-1953`, `:2838-2854`). Warptiles differ for Alchemist
  (s and m tiles only at SIMD8, `:2502-2535`) and for other Xe1 and Xe2/Xe3.
- **Subgroup widths.** `mul_mat` uses the device's minimum subgroup size (`:2316`), decode
  `mul_mat_vec` forces 16 where the range contains it (`:3795`), scalar flash attention
  disables subgroup use (`disable_subgroups = true` ignoring any required width, `:1307-1312`),
  and one row per thread avoids register spills on Arc A770 (`:1347-1351`).
- **Xe flash-attention prefill kernel** (`xe_fa_support`) needs cooperative matrices, explicit
  workgroup layout with 16-bit access, and is enabled on Xe2 or Xe1 integrated GPUs
  (`ggml-vulkan.cpp:6288-6292`); Xe2 is also the default for its quantized K/V path
  (`9667eacb`, `83b768e2`; `:10349`, `:9551`).
- **Windows driver version and device workarounds:** FWHT pipelines are disabled on Intel
  Windows driver versions in `[101.8509, 101.8860)` because the driver crashes
  (`:4631-4633`, `:19841-19858`); async backend interfaces are disabled on Intel DG1
  (`:5441-5444`, issue #17302); Intel Windows proprietary skips MMVQ for everything but
  Q2/Q3/Q6 (`:8482-8489`, issues #17628/#23056).
- **Ares today** avoids the Xe FA path (Vulkan attention has no tensor-core instruction) and
  has no Intel architecture classification. Its Linux-only target means the Windows-only
  workarounds matter only if Windows support is added; the subgroup and warptile facts matter
  now (#256).

### NVIDIA (pre-Turing, Turing and newer; proprietary driver and NVK)

- **Concurrent submissions are serialized device-wide** because of a driver bug
  (`ggml-vulkan.cpp:1158-1161`); Ares uses one queue and one submit mutex per device
  (`crates/vulkan/src/device.rs:227`, `:678-686`), so it does not hit the concurrent-submission
  path today; this matters if #439 adds a transfer queue.
- **Pre-Turing** has no cooperative matrices; several paths avoid integer instructions there:
  collectives off on pre-Turing NVIDIA, GCN (`:4967-4971`); MMVQ for `MUL_MAT_ID` uses 4 rows
  on Turing and newer (`:3776-3786`); `should_use_mmvq` uses pre-Turing for Q8_0/MXFP4
  (`:8458-8460`).
- **Turing's coopmat1 flash-attention compiler bug** is documented at `:1549-1550`
  (llama.cpp PR #19075); the path is avoided for Turing.
- **Coopmat2 (`VK_NV_cooperative_matrix2`)** is negotiated from all its feature bits and the
  actual flexible-dimension properties for workgroup sizes 128 and 256 and for GDN/SSM shapes
  (`:5646-6055`), with `coopmat2_decode_vector` optionally stripped from SPIR-V when missing
  (`:743-751`); the coopmat2 shader measured slower overall for one path, so KHR cooperative
  matrices stay on (`:2230`). Ares does not use coopmat2; an optional future finding, not
  filed.
- **Small-head FA** stages K/V in shared memory on NVIDIA (`:1363`, `:1455`), and the backend
  has NVIDIA-specific `mul_mat_vec` row counts (`:3766-3786`).

### Apple via MoltenVK and Asahi's Honeykrisp

Ares is Linux-only, so these are recorded, not filed. The work a future macOS target needs is
in `ggml-vulkan.cpp`:

- **Portability enumeration:** `VK_KHR_portability_enumeration` plus
  `VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR` on Apple (`:6633-6668`,
  `:19730-19742`).
- **`VK_EXT_external_memory_host` is off** until MoltenVK PR #2622 lands (`:5209-5213`), and
  **`bufferDeviceAddress` is off on MoltenVK** because of MoltenVK issue #2876 (`:5824-5825`).
  Ares requires `bufferDeviceAddress` and `timelineSemaphore` to open any device at all
  (`crates/vulkan/src/instance.rs:652-658`), so every MoltenVK device is refused by name today.
- **Subgroup arithmetic and shuffle are disabled on AMD GPUs under macOS** (issue #15846,
  `:5499-5515`); subgroup arithmetic is also disabled on Qualcomm's proprietary driver because
  `subgroupAdd` misbehaves after divergent code (`:5505-5508`).
- **The sigmoid fusion is off on MoltenVK** because it produces infinities (`:17018-17020`).
- **Asahi/Honeykrisp:** Apple-like matmul tile configuration (`:6252-6264`), the `mul_mm` BK
  loop rolled in SPIR-V (`:753-766`, function at `:540-600`), and FA K/V staged in shared
  memory with 8 subgroups for 16-row blocks (1.4x to 2.5x on M3 Max, `:1366-1380`, commit
  `d525f61e`).
- MoltenVK's duplicate UUID on multi-GPU Macs (#2683) is already mirrored in Ares's naming
  (`crates/server/src/load/devices.rs:260-290`).

### Qualcomm/Adreno, Imagination, ARM Mali, PowerVR, Samsung

Ares does not target these GPUs today; their workarounds are short records for the future:

- **Qualcomm Adreno:** cooperative matrices only on Gen 6+ Adreno (`:19787-19789`); scalar
  attention caps `block_rows` at 8 for head sizes above 128 (16 rows spilled registers and ran
  ~40x slower, and a single dispatch could pass the Windows timeout, `:1405-1409`); RMS norm's
  unrolled path miscompiles on the proprietary driver (`:4249-4250`); Turnip on Adreno 6xx
  disables the packed integer dot product (`:5240-5245`, `:5545-5547`).
- **Imagination:** scalar FA forces 64-lane subgroups because 128 is unsupported in some f16
  kernels (`:1314-1316`); the proprietary compiler rejects subgroup-only dequant kernels, so
  there is a shared-memory reduction fallback (`:3788-3798`).
- **ARM Mali:** MMVQ is slower than the dequant shader (measured on G720), so MMVQ is off
  (`:8429-8432`).
- **Samsung:** matmul tile configuration has its own case (`:6235-6242`); PowerVR has an
  initial device path (`99cb2135`, 2026-12-08).

## Memory, heaps and host imports

llama.cpp's memory rules are in `ggml-vulkan-buffers.cpp` and the device setup in
`ggml-vulkan.cpp`:

- **Device buffers** (`ggml_vk_create_buffer_device`, `ggml-vulkan-buffers.cpp:219-256`): on
  UMA it prefers device-local host-visible coherent memory so tensor borrowing can work
  directly; on discrete ReBAR devices it prefers device-local host-visible coherent memory; on
  non-ReBAR devices it takes plain device-local memory. `GGML_VK_PREFER_HOST_MEMORY`,
  `GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM` and `GGML_VK_ALLOW_SYSMEM_FALLBACK` override this
  (`ggml-vulkan.cpp:5273-5280`); by default a failed device-local allocation does not silently
  fall back to system memory. ReBAR is detected from the memory types, not from PCI IDs:
  a device-local heap with a device-local + host-visible + coherent type
  (`ggml-vulkan.cpp:5220-5238`).
- **Every buffer takes the first allowed memory type** (`ggml_vk_find_memory_properties`,
  `ggml-vulkan-buffers.cpp:39-51` and `:147-177`), with `VK_EXT_memory_priority` opt-in
  (`:95-101`, `:5360-5362`). `maxBufferSize`/`maxMemoryAllocationSize` bound a buffer
  (`:56-58`), and staging allocations are capped in blocks of 1 GiB
  (`ggml-vulkan.cpp:5471-5477`). Ares's placement and arena rules cover these with more
  checking; no new finding.
- **Device memory available to the caller** sums all device-local heaps (or all heaps on an
  integrated GPU) and subtracts `VK_EXT_memory_budget` usage from the budget clamped to the
  heap size (`ggml-vulkan.cpp:18559-18593`). This fixes llama.cpp issue #29277 (a Windows
  Intel driver reported a 46.76 GiB budget for a 36.20 GiB heap). Ares's load-time host-heap
  cap clamps the same way (`crates/server/src/load/host_heap.rs:54`), though
  `crates/vulkan/src/device.rs:632-635`'s `heap_free` does not clamp the budget to the heap
  side itself; the callers that show or decide room clamp it or take the minimum with
  `total_memory` (`device.rs:592-599`), so this is a note, not an issue.
- **Host allocations:** one-device host memory is the driver's own host-visible buffer
  (`ggml_vulkan_host_malloc`, `ggml-vulkan-buffers.cpp:281-327`); with several devices, host
  memory is CPU-aligned pages imported into devices only where host imports are allowed
  (`:286-301`, `:355-384`), and copies to non-pinned memory go through a staging buffer
  (`:495-527`, `:560-595`). Imports need pointer and size alignment
  (`ggml-vk_buffer_from_host_ptr`, `:1065-1089`), and UMA direct host reads are taken only when
  the memory is cached or NVIDIA (`:710-718`). On AMD, imports are off entirely (`:5215-5218`);
  the multi-device copy path uses the source's `sync_staging` buffer and now locks both devices
  while it copies (`:769-792`, commit `ad73927e`); the all-reduce relay uses per-device
  private host buffers and CPU copies (`ggml-vulkan-comm.cpp:83-91`, `:261-306`, `:398-400`).
- **What Ares still imports** is the RAM tier's host pieces, the far pool's per-layer pieces,
  multi-device pinned buffers and the mesh's host route (`crates/runtime/src/ram.rs:1206-1230`,
  `:1355-1375`, `:1383-1395`; `crates/runtime/src/expert_store/region.rs:59-64`;
  `crates/model/src/blocks/far.rs:136`, `:259`; `crates/vulkan/src/host.rs:71-77`,
  `:163-185`, `:260-290`; `crates/vulkan/src/mesh.rs:276-285`). That is #438.
- **Ares's placement watcher stays.** llama.cpp's simple memory-type choice can still land a
  buffer in GTT on RADV or in system memory under ReBAR; its tracker has those reports (#32743,
  #33498). Ares's DRM fdinfo check and retry (`crates/vulkan/src/placement.rs`) is ahead and
  should not be replaced by llama.cpp's rule.

## Queues, submission and synchronisation

- **Queue families:** avoid graphics for compute (`ggml-vulkan.cpp:5554-5561`); prefer a
  separate transfer queue on AMD discrete non-GCN GPUs, or with
  `GGML_VK_ASYNC_USE_TRANSFER_QUEUE`; a second queue of the same family is used when present
  (`:6297-6313`). A device with one queue aliases the transfer queue onto the compute queue
  (`:6309-6312`). Transfer copies submit on the transfer queue and signal a timeline semaphore;
  compute submissions wait on it (`:6912-6913`, `:7245-7293`, `:16547-16595`).
- **Synchronisation plumbing:** `VK_KHR_internally_synchronized_queues` is enabled where
  listed and removes the host queue mutex (`:5295`, `:5370`, `:5592-5595`, `:5771-5785`,
  `:1149-1156`); otherwise submissions take a queue mutex (`:1174-1188`), plus a device-wide mutex
  on NVIDIA (`:1158-1161`). `ggml_vk_submit` builds `VkSubmitInfo` per recorded sequence with
  timeline wait/signal values (`:1013-1088`).
- **Batching:** a graph submits after a node count or an estimated flop budget, with smaller
  caps on weak AMD GPUs (`:17555-17625`). It submits an "almost ready" fence near the end and
  spins on the final fence while sleeping on that fence (`:375-417`, `:15887-15915`,
  `:17896-17903`). A `GGML_VK_SERIALIZE_SUBMISSIONS` debug switch waits for each submission and
  prints the previous node list on device loss (`:17574-17591`, `:6327`). These solve the same
  driver-timeout problem as Ares's measured time-bounded batches; Ares's design is its own.
- **Barriers:** llama.cpp puts a full compute/transfer barrier only where a tensor crosses an
  unsynced prealloc buffer boundary (`ggml_vk_sync_buffers`, `:1245-1263`), tracking written
  and read nodes itself (`crates/vulkan` has no such layer; llama.cpp has
  `unsynced_nodes_written`/`read` in `ggml-vulkan-types.h`). Ares's kernels pass raw buffer
  addresses with no descriptors, so its rule of a barrier before every command with source
  tracking and `next_independent` is a different trade; llama.cpp's per-node elision is not
  directly portable, and Ares's ordering is safe by construction.
- **Device faults and waits:** device-lost paths call `ggml_vk_print_device_lost_info` /
  `ggml_vk_print_device_fault_info` (`:182-230`, `:283-292`, `:391-395`, `:17582`), see #441.
  Multi-device all-reduce uses timeline semaphores with a CPU bridge or per-device relay
  threads and a short spin then condvar (`ggml-vulkan-comm.cpp:152-259`); ares's mesh has its
  own staged route.
- **Keepalive:** `GGML_VK_KEEPALIVE=<seconds>` runs a thread that touches a 4-byte device
  buffer periodically, for drivers that move idle VRAM out (`ggml-vulkan.cpp:18502-18520`,
  `ggml-vulkan-types.h:1408`). This is a Windows/Intel dGPU issue (#25646); Ares is Linux-only
  and unloads idle models or holds its buffers, so this is not filed. It is worth remembering
  if an Intel dGPU reports idle eviction.

## Subgroups and cooperative matrices

- **Width choices** (`ggml-vulkan.cpp:2122-2165`, `types.h:1617`): RDNA1/2 default to 32 with
  per-pipeline overrides (`soft_max`, `im2col`, `argmax`, `mul_mat_vec` 64 on RDNA1;
  `soft_max`/`im2col` 64 on RDNA2; `mul_mat_vec_f16`/`f32_f16` 32); Intel `mul_mat` uses the
  minimum reported subgroup width, decode `mul_mat_vec` forces 16, scalar FA disables subgroups;
  coopmat1 on AMD uses 32 when the range includes it; scalar FA on RDNA uses 32 with row splits
  for large batches (`:1381-1398`). Shaders that need full subgroups ask for
  `computeFullSubgroups` (`:798-813`) and coopmat1 FA requires that support (`:5842-5843`).
  Ares's `choose_width` (`crates/vulkan/src/instance.rs:161-195`) keeps a range device's own
  width (RDNA's 64 by default; documented as not measured at `docs/dev/architecture/vulkan.md:121`)
  and requires 32 for the tile kernels (`crates/vulkan/src/module.rs:19-30`). See the comment on
  #256.
- **Cooperative-matrix gates and tiles:** vendor/driver gates as above (`:19774-19792`,
  `:5240-5245`); shape negotiation accepts one shape family and requires both f16 or f32
  accumulation support (`:6080-6165`); coopmat2 is negotiated from flexible dimensions
  (`:5646-6055`); large tile and Intel Windows specialization constants are per driver/arch
  (`:2194-2228`, `:2502-2535`, `:2838-2854`). Ares's cooperation with the driver is #440.
- **Decode path choice:** `ggml_vk_should_use_mmvq` (`:8422-8515`) chooses per vendor, type and
  K between int8 MMVQ and the f16-activation dequant path; Ares's file-layout weights always use
  MMVQ. See the comment on #57.
- **Other per-vendor kernel choices** worth knowing when tuning each kernel family:
  `use_mul_mat_vec_id` row counts (`:3766-3786`), FA scalar tuning per vendor
  (`:1300-1428`), FA coopmat1 tuning (`:1430-1510`), coopmat2 tuning (`:1512-1600`), and
  `mul_mat_vec` dequant quantization alignment (`:3770-3800`).

## Shader compilation and SPIR-V

- llama.cpp moved from build-time `glslc` SPIR-V to compiling shaders on demand with embedded
  sources and `shaderc` (`ggml-vulkan-shaderc.cpp`, `d6d4bb97`, 2026-12-14). Ares still
  compiles at build time with `glslc` (`crates/vulkan/build.rs`) and embeds SPIR-V; that suits
  Ares's binary-only runtime and needs no change. Relevant lessons for Ares's own shader
  builds:
  - `shaderc` performance optimization is skipped for `_cm1`, `bf16`, `rope` and `_dot2`
    shaders (`ggml-vulkan-shaderc.cpp:79-83`) because `spirv-opt` miscompiles them (#10734,
    #15344, #16860 and the VALVE mixed float dot product); Ares's `glslc` invocation has no
    equivalent `spirv-opt` step, but do not add one for those kernels without testing.
  - `SPIRV_CHECK_CONTEXT` is switched off in the vendored shaderc CMake (`0222d559`,
    2026-12-18); Ares's build does not use SPIRV-Tools context checks, so no change.
- **SPIR-V patches in llama.cpp:** `RoundingModeRTE 16` and `DenormPreserve 16` float controls
  plus capabilities (`ggml-vulkan.cpp:668-741`), stripping
  `SPV_NV_cooperative_matrix_decode_vector` and its capability/operand when a coopmat2 device
  lacks the extension (`:420-515`, `:743-751`), and rolling the `mul_mm` BK loop on Honeykrisp
  (`:540-600`, `:753-766`). Ares already spells `DenormPreserve` in its tile shader
  (`crates/vulkan/shaders/mm_tile_head.glsl:24-34`); it has no coopmat2 path, so the decode-vector strip and
  the Asahi loop patch have no target. The BK-loop patch shows that a driver bug can be fixed
  in SPIR-V post-processing if a shader cannot be changed; keep that in mind, not a finding.
- **Pipeline creation:** `ggml_vk_create_pipeline` uses a null `VkPipelineCache`
  (`ggml-vulkan.cpp:854`) and a compile-claim mutex/condvar so concurrent lazy requests make a
  pipeline once (`:2364-2370`, `:2685-2720`, `:907-913`); compiled shader recipes are cached
  process-wide (`ggml_vk_cached_shader`, `:2285-2300`). Ares precompiles SPIR-V and uses
  `Lazy` pipelines (`crates/vulkan/src/module.rs:520-610`) and `parallel_map` in its `prepare`
  paths (`crates/vulkan/src/kernels.rs:84-115`); #367's parallel first start is still open and
  llama.cpp does not solve it either, so no new finding.

## Per-driver issues their users filed

Issues found on 2026-12-19 from GitHub search `vulkan amd/intel/nvidia/mac moltenvk/android
adreno` (representative, not a complete list; Apple/MoltenVK examples are closed recent
reports, the others listed are open):

| Driver | Issue (date) | What it shows for Ares |
| --- | --- | --- |
| AMD | #34753 (2026-12-15) dequant_cache regresses Qwen4 prefill and grows `prealloc_x` on RDNA1 | per-arch paths regress; measure on RDNA1 |
| AMD | #34519 (2026-12-12) scalar FA at head size 256 spills on Vega iGPU (~30x) | same register/occupancy class as #256; FA tuning needs per-arch facts |
| AMD | #33241 (2026-11-28) prefill at depth 20-40% slower on 7900 XTX (Windows) since `q_in_regs` | `q_in_regs` is not a universal win (llama.cpp now gates RDNA3 discrete >64) |
| AMD | #35067 (2026-12-18) coopmat1 FA flip path gives `-FLT_MAX` for partial KV tiles since #33800 | FA flip variants need exact tests; Ares has no tensor-core attention yet |
| AMD | #34760 (2026-12-15) coopmat1 FA output changes 1 fp16 ulp on RDNA3/3.5 with negative masked V | -0 vs +0 differences; Ares's exact arithmetic avoids this class |
| AMD | #34078 (2026-12-08), #34999 (2026-12-17), #34187 (2026-12-09) batch-size cliff, larger MMVQ workgroups, fused HC/delta-net on RDNA3 | decode/prompt levers per architecture; Ares's kernels should be tuned on the tester card |
| AMD | #33862 (2026-12-06) Qwen4-35B slash spam on 7x RX 580 split by layers; #34033 (2026-12-07) RX 580 submission failure from memory use; #34640 (2026-12-14) Windows decode 5-10x slower on RDNA1/Turing | multi-GPU, GTT budget and old-GPU paths; #346's GTT cap matters |
| AMD | #33338 (2026-11-30) ModernBERT rerank nondeterministic on RADV gfx1036 | nondeterminism on one driver; Ares tests bitwise/quality |
| Intel | #33341 (2026-11-30) tensor split prefill 67 t/s on dual Arc Pro B70; #34375 (2026-12-11) FA head 256 ~3x slower than SYCL on B70 | Xe2 FA and split paths; Ares #42/#256 |
| Intel | #31828 (2026-11-06) Arc B-series output corruption long context despite `GGML_VK_DISABLE_COOPMAT`; #34341 (2026-12-10) B580 model failures | misleading coopmat claims and per-driver paths; #440 |
| Intel | #34644 (2026-12-14) 12-14 MB/s upload bottleneck on Windows A770 ReBAR; #31777 (2026-11-06) Windows multi-GPU TDR | transfer/upload path and queue timeout; #439's transfer queue and Ares's time-bound batches |
| Intel | #34152 (2026-12-08) Xe-LPG iGPU FA 2.6x faster without coopmat, barriers dominate decode; #34069 (2026-12-08) Iris Xe decode slow vs Qwen3.6 | barrier/occupancy policy on iGPUs; Ares's per-command barriers are a known cost (#42) |
| Intel | #28721 (2026-09-10) deep-context decode collapses ~8x on Arc B70; #31629 (2026-11-03) coopmat_stage shared-memory budget undercounts | not all shared-memory limits are reported correctly; measure, do not trust one bound |
| Intel | #25646 (2026-07-14) model weights evicted from idle Intel dGPU memory | `GGML_VK_KEEPALIVE`; study-only for Linux Ares |
| NVIDIA | #35145 (2026-12-18) coopmat2 matmul f32 accum intermittent device lost on RTX 5090 | coopmat2 is not in Ares; if added, test the f32-accum large tile |
| NVIDIA | #33480 (2026-12-01) RTX 2060 Turing Vulkan hang after long prompt | Turing/pre-Turing paths; Ares runs old NVIDIA through Vulkan tiles anyway, so watch device-lost waits |
| General | #34002 (2026-12-07) async transfer queue races with compute reads/copies/allreduce | ordering rule for #439 (the transfer queue finding) |
| General | #29926 (2026-10-03) `wait_for_fence` spins forever when driver does not report device loss; #15996 (2025-09-14) NVIDIA FreeBSD hang; #12976 (2025-04-16) Vulkan performance depends on thread priority | waits need timeouts/loss classification; Ares has configurable waits and device-fault #441 |
| General | #33757 (2026-12-05) pinned host buffer always belongs to device 0, so a dGPU behind an unused iGPU gets no pinned uploads | llama.cpp bug; Ares's `PinnedBuffer::for_device(device)` allocates on the asking device |
| General | #32743 (2026-11-21) Tied Gemma 4 embeddings use ~650 MiB extra GTT; #33498 (2026-12-02) Windows ReBAR host-visible device buffers land in system memory with free VRAM | Ares's placement watcher handles this class; keep it |
| General | #32370 (2026-11-16) i915 prompt processing corrupts with >20 s queued GPU work | Ares's time-bounded batches (#255/#269) exist for this; Intel iGPU still needs rows bounded by price (#42) |
| Qualcomm | #34833 (2026-12-15) Adreno 740 pipeline creation fails for all quantized shader families; #30649 (2026-10-16) Adreno 840 crash in `vkGetDeviceFaultInfoEXT`; #28635 (2026-09-09) `vkCreateComputePipelines` `VK_ERROR_UNKNOWN` on Adreno 830 from shaderc/NDK SPIR-V difference | compile/pipeline path fragile on Adreno; not an Ares target today |
| Apple/MoltenVK | #31892 (2026-11-08) test-backend-ops sentinel mismatch; #30166 (2026-10-08) FA wrong results on MoltenVK 1.4.2 + RDNA1; #29352 (2026-09-24) MoltenVK + AMD dGPU device lost with 4 slots; #15846 (2025-09-07) RDNA1 gibberish since b6264 | why llama.cpp disables BDA/host imports and AMD subgroup ops on MoltenVK; Linux-only Ares does not open these devices |

Two lessons from the tracker that matter here: #33757 shows that a pinned allocation's device
must be the device that uses it (Ares already passes `device`), and #34002 shows that a
dedicated transfer queue needs an explicit wait chain from transfer to compute and back, not
an implicit one.

## Findings: what Ares can take

Ranked by expected gain for Ares's Linux AMD/Intel/NVIDIA machines, measured gains first where
llama.cpp has them; effort breaks ties. Issue numbers are the Ares issues holding the work.

| # | Finding | Issue | Expected gain | Effort |
| ---: | --- | --- | --- | --- |
| 1 | [No host-page imports on AMD: the RAM tier and far pool](#1-no-host-page-imports-on-amd-the-ram-tier-and-far-pool) | #438 | removes amdgpu's per-submission re-fault cost from every RADV step with a tier/far pool; #345's lead | medium |
| 2 | [Gate cooperative matrices by driver and architecture, measure the tile](#2-gate-cooperative-matrices-by-driver-and-architecture-measure-the-tile) | #440 | avoids wrong paths on false-support drivers; correct tiles per driver | small-medium |
| 3 | [A dedicated transfer queue, and internally synchronized queues](#3-a-dedicated-transfer-queue-and-internally-synchronized-queues) | #439 | overlap uploads/copies with compute on RDNA; less host submit time | medium |
| 4 | [Subgroup width per architecture and kernel](#4-subgroup-width-per-architecture-and-kernel) | #256 (comment) | potentially large on Intel iGPU (decode spills) and RDNA (wave32) | medium |
| 5 | [Choose the decode path: MMVQ or dequant, per device and type](#5-choose-the-decode-path-mmvq-or-dequant-per-device-and-type) | #57 (comment) | unknown until measured; llama.cpp has per-vendor wins | medium |
| 6 | [Report `VK_EXT_device_fault` details on a lost device](#6-report-vk_ext_device_fault-details-on-a-lost-device) | #441 | diagnostics only, shortens debugging of #345/#346-class failures | small |

### 1. No host-page imports on AMD: the RAM tier and far pool

*llama.cpp, `ggml-vulkan.cpp:5215-5218`, `:6845-6883`, `ggml-vulkan-comm.cpp:398-400`.
Issue #438.*

- **What llama.cpp does.** It never uses `VK_EXT_external_memory_host` on AMD: host imports
  are excluded for `VK_VENDOR_ID_AMD` because amdgpu re-faults all pages of every imported
  host allocation in each submission. One-device host memory is a driver allocation
  (`ggml-vulkan-buffers.cpp:281-327`); multi-device pinned memory is CPU-aligned host pages
  only when every device allows imports (`:286-301`, `:355-384`); all-reduce on AMD allocates
  a private host-visible buffer per device and a thread copies between them
  (`ggml-vulkan-comm.cpp:83-91`, `:261-306`, `:398-400`).
- **Ares today.** The RAM tier's `ExpertPieces`/`DeviceLock` pieces go through
  `lock_for_device` -> `HostDevice::register` -> `HostRegistration::new` -> `Imports::new`
  (`crates/runtime/src/ram.rs:1355-1375`, `:1383-1395`;
  `crates/runtime/src/expert_store/region.rs:59-64`; `crates/vulkan/src/host.rs:88-110`,
  `:260-290`). The far pool's `ContextRegion::lock` goes through `HostDevice::mapped` ->
  `HostRegistration::mapped` (`crates/runtime/src/ram.rs:1206-1230`;
  `crates/model/src/blocks/far.rs:136`, `:259`). `PinnedBuffer::new` with several open
  devices, caller `HostRegistration`s and the mesh's host route are imports too
  (`crates/vulkan/src/host.rs:163-185`, `:260-290`; `crates/vulkan/src/mesh.rs:29-36`,
  `:276-285`). #182 moved single-device `PinnedBuffer::for_device` to driver memory;
  #369's bench tested this cost only on NVIDIA's driver, and #345's own lead asks for the
  RADV measurement. #346 capped the total under the host heap but did not change the
  import mechanism.
- **What to do.** On AMD (or wherever the driver is amdgpu) do not import host pages. Pieces
  used by one device (RAM tier pieces, far-pool pieces; each far pool belongs to one device
  part) become the device's own host-visible memory that the host maps, or plain host pages
  copied through small driver-allocated staging buffers. Multi-device buffers use per-device
  buffers and host copies (the mesh's `Route::Staged` already exists). Keep #346's host-heap
  cap. Test that no host import is made on RADV and that submission/upload time stays flat
  with tier size; measure on the RX 9070 XT with #369's `vk_tier_submit_bench`.
- **Gain and effort.** This is the strongest finding because the cost is paid on every step
  of every model with a RAM tier or far pool on RADV, not just at load. Effort is medium:
  the three lock paths and the mesh's route choice change, not the kernels.

### 2. Gate cooperative matrices by driver and architecture, measure the tile

*llama.cpp, `ggml-vulkan.cpp:19774-19792`, `:5240-5245`, `:2194-2228`, `:1951-1953`,
`:2838-2854`. Issue #440.*

- **What llama.cpp does.** It turns off cooperative matrices on the AMD proprietary/AMD Open
  Source drivers below RDNA3 (they report support on all GPUs), on Intel's Windows proprietary
  driver for Xe1 discrete GPUs, and outside hardware-matrix Adreno; Turnip on Adreno 6xx
  disables integer dot product; only RDNA3/4 and selected GCN types take the large coopmat
  tile; AMD proprietary before 2.0.416 stays on the medium tile; Intel Windows uses its own
  coopmat specialization constants and warptiles.
- **Ares today.** `describe` reads `VK_KHR_cooperative_matrix` properties for every device
  that reports the extension and feature without a vendor/driver/architecture check
  (`crates/vulkan/src/instance.rs:462-466`, `:571-579`, `:692-717`), and `Prefill` uses the
  shapes whenever `runs_32` and the shape match (`crates/vulkan/src/prefill.rs:174-190`,
  `:235-300`). It accepts integer dot products when both signed and mixed are accelerated
  (`instance.rs:761-763`); this happens to be stricter than llama.cpp's either-or, but does
  not catch a broken Adreno 6xx. `DeviceInfo` already has `vendor_id`, `device_id`,
  `driver_id` and `driver_version` (`crates/vulkan/src/device.rs:50-79`).
- **What to do.** Add a small driver/vendor/architecture classifier from properties (llama.cpp's
  `get_device_architecture` is the template) and gate cooperative matrices as above, plus
  the Turnip Adreno integer-dot case. Pick the tile by a load-time probe where both tiles are
  available (Ares already probes prefill family and accumulation), or by the driver fact where
  one tile is known to be broken; do not copy llama.cpp's fixed device-name checks. Guard the
  Windows and Qualcomm branches even while Ares is Linux-only so the facts are in one place.
  Host tests over the device facts; log when a gate turns a feature off.
- **Gain and effort.** Correctness on affected drivers and correct performance on AMD/Intel;
  small to medium.

### 3. A dedicated transfer queue, and internally synchronized queues

*llama.cpp, `ggml-vulkan.cpp:5554-5561`, `:6298-6312`, `:6912-6913`, `:7245-7293`,
`:16547-16595`, `:1149-1161`, `:5592-5595`. Issue #439.*

- **What llama.cpp does.** It opens a transfer queue family when one exists (a second queue
  of the compute family otherwise), prefers it on AMD discrete non-GCN GPUs, records copies
  into a transfer context, signals a timeline semaphore, and makes compute submissions wait
  on it. It uses `VK_KHR_internally_synchronized_queues` where supported so a host mutex is
  not needed; NVIDIA gets an extra device-wide submit mutex because of a driver bug.
- **Ares today.** One compute-family queue per device (`crates/vulkan/src/device.rs:326-334`,
  `:227`, `:443`); all staging and copies are recorded on it
  (`crates/vulkan/src/transfer.rs:1-20`, `:83-121`). The drive's upload and copy paths
  therefore serialize with kernels.
- **What to do.** Open a transfer queue when the device has a transfer-only family or a
  second queue; use a timeline semaphore between transfer and compute. Order every
  dependency explicitly: llama.cpp's own async transfer path has an open race (#34002).
  Keep the compute-only family and the NVIDIA submit serialization. Choose enablement by the
  device's queue families plus a load-time overlap check, not by GPU name. A/B uploads
  overlapped with generate on the local cards and the AMD tester.
- **Gain and effort.** Medium gain on RDNA where llama.cpp defaults it; medium effort.
- **Built (#439).** The copy queue, the submit locks and the load's choice are in Ares; see
  [vulkan-transfer-queue.md](../experiments/vulkan-transfer-queue.md) for what was measured (this
  study is not kept current).

### 4. Subgroup width per architecture and kernel

*llama.cpp, `ggml-vulkan.cpp:1307-1312`, `:1381-1398`, `:2122-2165`, `:2316`, `:3795`,
`ggml-vulkan-types.h:1617`. Existing #256 (comment posted).*

- **What llama.cpp does.** Intel decode uses 16 where the range allows and `mul_mat` uses the
  minimum subgroup size; Intel scalar FA disables subgroup operations; RDNA1/2 default to 32
  with per-pipeline overrides, coopmat1 uses 32 on RDNA, and RDNA scalar FA uses 32 with row
  splits and Q in registers (about 2x on large batches); the RDNA3 wave32 "magic bias" is
  proprietary-driver-only.
- **Ares today.** `choose_width` keeps the device's own width (RDNA's 64) for all kernels
  except the exactly-32 tile kernels and the `Lanes::Any` tile-family kernels
  (`crates/vulkan/src/instance.rs:161-195`, `crates/vulkan/src/module.rs:19-30`); the
  RDNA/decode width question is recorded in #256 and `docs/dev/architecture/vulkan.md:121`.
  Ares's kernel shaders use clusters of 32 and would need width-specific variants or
  any-width forms for 16, as the comment on #256 says.
- **What to do.** Use llama.cpp's measured facts as the starting table for Intel (16 for
  decode, minimum for matmul, no subgroups in scalar attention) and RDNA (32 default/override,
  wave32 for coopmat1 and large-batch scalar attention), then measure the width on the AMD
  tester. Add a per-kernel width selector rather than a single device width. Effort depends on
  how many shaders need width-16 or any-width variants (#256).
- **Gain and effort.** Potentially large for Intel iGPUs (the 1.15 tok/s decode in #256) and
  RDNA decode/attention; medium effort.

### 5. Choose the decode path: MMVQ or dequant, per device and type

*llama.cpp, `ggml-vulkan.cpp:8422-8515`, `:6341-6345`. Existing #57 (comment posted).*

- **What llama.cpp does.** `ggml_vk_should_use_mmvq` selects between int8 MMVQ and the f16
  dequant matvec by vendor, type and K: Q6_K uses MMVQ only on Intel; Q8_0 only on pre-Turing
  NVIDIA and GCN AMD; NVIDIA skips small K; Intel Windows proprietary skips everything but
  Q2/Q3/Q6; Mali and Qualcomm never use it.
- **Ares today.** Every file-layout quantized weight goes through the MMVQ int8 kernels
  (`crates/vulkan/src/weights.rs:88-115`, `:289-342`). The device-layout path has a measured
  table at load, but the file-layout decode path is fixed.
- **What to do.** When the Vulkan item of #57 is measured, include an f16-activation decode
  path (or use the device-layout kernels where available) for the types and devices
  llama.cpp's table names. Measure per type on the local RTX cards and the AMD tester; no
  new issue, the existing measured-choice issue owns it.
- **Gain and effort.** Unknown until measured; Q6_K on NVIDIA/AMD and Intel Windows are the
  first candidates. Medium effort if a new decode kernel is needed.

### 6. Report `VK_EXT_device_fault` details on a lost device

*llama.cpp, `ggml-vulkan.cpp:182-230`, `:285`, `:5371-5372`, `:5761-5769`, `:17582`.
Issue #441.*

- **What llama.cpp does.** Enables `VK_EXT_device_fault` where listed and prints the fault
  description, address faults and vendor fault code/data on device loss.
- **Ares today.** `submission_error` reports the Vulkan result or `HeapFull` and the heaps
  (`crates/vulkan/src/error.rs:54-84`); no fault extension.
- **What to do.** Enable the extension and feature where listed; on `ERROR_DEVICE_LOST`
  query and include the fault info in the log/error; keep `HeapFull`. Host-test the formatting
  and test enabling on a GPU. Small effort, diagnostic gain for AMD/Intel failures.

### In the study only

- **Apple via MoltenVK:** recorded above; Ares is Linux-only and requires buffer device
  addresses and timeline semaphores, so MoltenVK is refused today. No issue filed.
- **Windows-specific workarounds** (Intel Windows coopmat off on Xe1 discrete, Windows
  coopmat constants, FWHT crash range, AMD proprietary driver version, DG1 async):
  recorded for if Windows becomes a target. The vendor/driver gates in #440 put the facts in
  the right place without copying the Windows behavior into Linux paths.
- **Keepalive for idle Intel dGPU memory** (#25646): recorded; not filed for Linux.
- **`VK_EXT_memory_priority`:** enabled only by an env var in llama.cpp and documented as no
  help on RADV in Ares; not a lever.
- **llama.cpp's `GGML_VK_*` environment switches:** tuning/workaround knobs; Ares's rules do
  not take options for pure improvements or compatibility. Port the device-fact decision or
  the load-time measurement instead.
- **Descriptor-set dependency tracking and barrier elision:** llama.cpp's graph tracks
  unsynced written/read buffers to skip barriers; Ares's address-based launches have no
  descriptors and put barriers before commands with source tracking + `next_independent`.
  The two are not interchangeable; do not port the elision without a full ordering proof.
- **shaderc on-demand shader compilation and generated epilogue fusion:** not a lever for
  Ares's build-time `glslc`; the skipped `spirv-opt` cases are a caution for any future
  optimization step, not a bug in Ares.
- **Coopmat2 and FP8 native matrix products:** genuinely new in llama.cpp on NVIDIA (and
  FP8 on RDNA4), but not required by Ares's current supported models; record for a future
  kernel study.

## Pitfalls

- **Do not copy a per-driver table as an oracle.** llama.cpp's tables come from its shaders,
  its warptiles and its kernels; Ares's kernels have different register pressure and layouts.
  Use the table to pick candidates and measure on the Ares shader, as the rules in
  [`AGENTS.md`](../../../AGENTS.md) require.
- **Do not copy device-name checks.** `get_device_architecture` uses properties (plus Intel's
  Alchemist PCI range for one tile choice). Ares carries the same raw facts in `DeviceInfo`;
  classify from them or measure at load.
- **Treat async queues as a dependency graph.** The transfer queue must carry explicit
  timeline waits in both directions; llama.cpp's open #34002 is a live example of the race.
- **Host memory on RADV is not portable in the same way as on NVIDIA.** The import cost is
  documented by Mesa and confirmed by llama.cpp; keep Ares's per-submission bench on RADV as
  the witness.
- **Ares's placement watcher is ahead of llama.cpp.** Do not simplify it toward llama.cpp's
  memory-type pick; keep the fdinfo check and retry.
- **Keep Ares's own strengths:** exact arithmetic, deterministic tests, time-bounded batches,
  the GPU-interface pipeline and its prompts on tiles. None of the findings asks to replace
  them.

## What was looked at and left out

Read in full or in part: `ggml-vulkan.cpp`, `ggml-vulkan-buffers.cpp`, `ggml-vulkan-comm.cpp`,
`ggml-vulkan-codegen.cpp`, `ggml-vulkan-shaderc.cpp`, the types and push-constant headers, the
CMake shader build notes and the commit summaries for the Vulkan path between 2026-12-11 and
2026-12-19. The per-op kernels (convolution, MTP, top-k MoE, rope, image paths) and generated
epilogue code were read only where they carry a driver/vendor workaround. The issue list is a
search snapshot of open issues on 2026-12-19, not an exhaustive triage of llama.cpp's
tracker; numbers and dates are from that search. llama.cpp's own measurements and benchmark
numbers were not re-run here.
