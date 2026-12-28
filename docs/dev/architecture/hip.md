# AMD's cards through HIP

`ares-cuda` also drives AMD's cards, through the HIP runtime of ROCm 7 and newer (#514). **One card
has run it, an RX 9070 XT** (RDNA 4), and it computed right; for RDNA 2 and 3 every kernel
compiles, and those of RDNA 3 have run in an emulator
([What has been checked](#what-has-been-checked)). In a build with
kernels for them the server takes HIP by itself for cards of RDNA 4, where it is faster than
[Vulkan](vulkan.md); the others run through Vulkan unless `--backend hip` or `--devices ROCm0` asks. Who has
a card finds the steps in [Testing an AMD card through HIP](../hip-testing.md).

## One crate, one driver table

HIP is CUDA's driver API under other names. The engine uses about 70 driver functions, and they
stand in one table (`crates/cuda/src/sys.rs`), filled from `libcuda` or from `libamdhip64`. All but
eleven of HIP's take the same arguments with the same flags, structs and error codes, and stand in
the table themselves. The eleven have adapters in `crates/cuda/src/hip.rs`, whose head says what
differs: contexts, attributes, two copies, host registration and the update of a graph.

A second crate behind the `ares-gpu` traits, as Vulkan's is, was the other way. Vulkan needs one: it
has another memory model, other kernels and other launches. A HIP crate would repeat the planning
of launches, the choice of kernels and the layout of their arguments, some 950 KB of Rust, only to
call the same functions by other names, and every later change would have to be made twice.

- **One vendor a process** (`choose_vendor`). Events, memory and peer access of the two do not mix.
  Nobody chose: NVIDIA, or AMD where the build has kernels for it and there is no CUDA library.
  Either driver can be asked for its devices without choosing (`devices_of`).
- **A device's class** is its compute capability on NVIDIA and its target on AMD
  (`DeviceInfo::gfx`, `gfx1201`). A card runs only what the build has machine code for.
- **Several AMD cards** exchange through host memory (`peer_access` is false for them, whatever
  HIP says). The kernels of the direct route wait for a word another card writes into their VRAM,
  and HIP keeps VRAM coherent only from one launch to the next.
- **The library** is loaded at run time, `libamdhip64.so.7` or the one `ARES_LIBHIP` names.

## The server

| Matter | On AMD's cards |
| --- | --- |
| Choice without `--backend` | `load/devices.rs`, `automatic_backend`: CUDA first, as before; else HIP where Linux knows a card whose target is in `TESTED_GFX`, and no other card (not an integrated GPU) that HIP lacks kernels for, has only untested ones for, or that is of another vendor: Vulkan runs such a mix as one; else Vulkan. **`TESTED_GFX` holds RDNA 4**: a generation enters it when a self-check passed and a real model finished no fewer turns on a card of it than through Vulkan, alone and with several agents ([the comparison](../experiments/hip-decode.md#hip-against-vulkan-with-several-agents)). RDNA 3 and 2 have run on no card. The reason in the log says what `--backend hip` would try. HIP's library is loaded only for a card of the list, for `--backend hip`, for `--list-devices`, for the self-check and for the message where no backend runs a GPU (`load/no_gpu.rs`, which names HIP only in a build that has it) on a machine with a card this build has kernels for, and never on a machine without an AMD GPU |
| Names | `ROCm0`, as llama.cpp's build for HIP names them; the log's backend is HIP |
| Integrated GPUs | left out beside a card, as on Vulkan (`Gfx::is_integrated`, by the target) |
| Missing experts in a step | the step is split at each layer's experts, as on Vulkan (`ExpertHandoff::Split`): a kernel must not wait for a word that a copy of another stream writes ([why](#the-experts)) |
| Missing experts that RAM holds | read there by the card where the load measures that no slower than an upload or the CPU's job ([experts.md](experts.md#members-loans-and-promotions)). `ARES_TEST_READ_IN_RAM=<always\|never>` decides it by hand. Then an expert that only the drive holds is never computed by the CPU either: what that does on a machine with most experts on the drive is not measured |
| Layers that need nothing of the host | split all the same; `ARES_TEST_HIP_AHEAD=1` enqueues them without a wait, until a card has shown what that gives |
| The copies of a layer's route record, and the prediction of the next layers' experts | in a decode step on the step's own stream, and not beside it as on CUDA ([why](#two-speeds-of-a-step)); `ARES_TEST_HIP_SIDE_STREAMS=1` puts them on streams of their own |
| A mixture on several cards | a range of layers each: `--split tensor` is refused, since a worker's kernels wait in a step for missing experts |
| Steps of few rows | launched kernel by kernel, without graphs; `ARES_TEST_HIP_GRAPHS=1` records them for a dense model, and with `ARES_TEST_HIP_AHEAD=1` for the pieces of a mixture's steps whose layers all need nothing of the host |
| Checking the split at the experts without an AMD card | `ARES_TEST_SPLIT_EXPERTS=1` runs it on NVIDIA's |
| Self-check | runs HIP's devices, tested or not, where there is no NVIDIA card this build runs, and counts `--vram` on them |

**What a card holds** (`crates/cuda/src/amdgpu.rs`). NVML's place is taken by files of Linux's
amdgpu driver: `mem_info_vram_used` of the card, and what each compute process allocated there by
`/sys/class/kfd/kfd/proc/<pid>/vram_<gpu id>` (in a container, whose pids are others, the counters
of the process's own open files). What no compute process holds is the desktop's and the kernel's,
and counts as other programs' for the reserve. Free is the less of that and of `hipMemGetInfo`:
HIP does not count what programs that draw hold, since the kernel would move it out for a compute
process, and the files do not count what KFD keeps back for page tables.

- **Memory given back** is wiped first: the kernel clears it (`amdgpu_bo_release_notify`) and lowers
  `mem_info_vram_used` only then, some milliseconds after HIP's free returned. Until then nobody
  holds it by the files. `Device::mem_info` waits for that (`free_once_wiped`), only where this
  process freed something since the last look and what nobody holds has grown, and at most until 2 s
  after the free: others' memory grows too. The first look is taken when the card is opened. A load
  counts what is free before it asks for the reserve, which reads the same files without a wait.
- **What HIP keeps.** With a process's first stream ROCr sets 140 MiB of the card aside as scratch
  memory for kernels (`GpuAgent::ReserveScratch`, `HSA_SCRATCH_SINGLE_LIMIT`), and gives it back only
  when the process ends. So do up to four hardware queues with what belongs to them, and the
  heaps it hands small buffers out of. On an RX 9070 XT it was 289 and 290 MiB, for a model of
  0.5 GB as for one with 14 GB in VRAM. A load opens a stream before it counts, and an unload
  names what HIP kept beside that; it warns of a loss above 512 MiB in all (`HIP_KEEPS`).

**The link** is read at the upper port of the card's own PCIe switch: the GPU's link to that switch
always reports full speed, whatever the slot gives.

**The planners' numbers.** HIP counts a pair of compute units as one multiprocessor (a work group
processor, in which our blocks run): 32 on an RX 9070 XT, whose 64 compute units `rocminfo` names,
with 4 SIMDs and 128 KB of shared memory each, which is about what the plans mean by one. Its count
of the blocks that fit on one (`Function::blocks_per_multiprocessor`) is by the same pair, so the
products of the two are right. Such a pair holds two blocks of the prompt attention, where NVIDIA's
multiprocessor holds one; the server's plans still count one. Its memory clock is not NVIDIA's: at one clock
GDDR6 moves 16 bits a pin there and 2 bits by NVIDIA's count. Only the ratio of a load's devices
is used, and only where their copy rate was not measured.

**The first lines of a load** say whether the machine reaches all of a card's memory (resizable
BAR) and at what rate the card copies inside it, by its own clock. That rate needs memory, a stream
and timed events, so a sensible one (some hundred GB/s) says that these work.

**RAM the card reads in place** must lie at the host's address for the card too: the kernels read K and
V in RAM and the tier of experts as ranges of host addresses. CUDA maps registered memory so. HIP's
runtime does where Linux's amdgpu driver has the SVM interface, which it uses by itself, and gives
another address where it has not (`libhsakmt`, `fmm.c`). A load then ends with an error that says so
(`ContextRegion::lock`, `lock_for_device`); it reads no wrong memory. On Linux 7.3 with
`CONFIG_HSA_AMD_SVM=y` a mixture ran with half of its experts in RAM.

## What a call puts into the card's queue

Read in the runtime's source for ROCm 10.2 (`ROCm/rocm-systems`, `release/therock-10.2` at `43fa692e`,
`projects/clr`; its switches are those of the packaged library). `rocm/` is `rocclr/device/rocm/`,
`src/` is `hipamd/src/`.

| Call | What it enqueues | Where |
| --- | --- | --- |
| a launch | one packet with the barrier bit (it waits for the packet before it), acquire at system scope on RDNA 4, release at the card's | `rocm/rocvirtual.cpp:2442`, `:4783` |
| a copy of up to 16 KB | the same, a kernel (`__amd_rocclr_copyBuffer`); from the host with both scopes system | `rocm/rocblit.cpp:2792`, `:3334` |
| a longer copy | a barrier with both scopes system, then the copy engine, which waits for its signal; the next packet of the stream waits for the engine's | `rocm/rocblit.cpp:490`, `:641` |
| `hipEventRecord` | a barrier with both scopes system and a signal; no interrupt | `src/hip_event.cpp:190`, `rocm/rocvirtual.cpp:5389` |
| `hipEventQuery` | nothing: it reads the signal | `src/hip_event.cpp:33`, `rocm/rocdevice.cpp:3302` |
| `hipStreamWaitEvent` | nothing where the event has happened or is of the same stream; else a barrier without scopes that **stands in the waiting stream's queue until the signal comes**, with an interrupt when it is through | `src/hip_event.cpp:167`, `rocm/rocvirtual.cpp:5381` |
| `hipStreamQuery` | a barrier with both scopes system, a signal and an interrupt, where work was enqueued since the last one | `src/hip_stream.cpp:656` |

**Streams share four hardware queues** (`GPU_MAX_HW_QUEUES`), and the engine opens more streams than
that. A stream that ran empty then gives its queue back, and at its next command takes one nobody holds,
or the one with the least in it (`ReleaseHwQueue`, `getQueueFromPool`). So which queue a stream is in,
and which other streams are beside it, changes while the server runs.

**The queues share pipes.** A pipe is the part of the card that reads queues, one at a time. RDNA 4
has two for compute, with four places each, and Linux's amdgpu keeps half of the places for itself
(`gfx_v12_0.c`, `amdgpu_mes.c`): two places a pipe for programs. HIP's four queues fill all of them, so
the queue of a step shares its pipe with another. RDNA 3 has four pipes.

A line of `--step-profile` counts these calls (`crates/cuda/src/calls.rs`): launches, copies by a kernel
and by the copy engine, events, waits for an event still to come and for one that had, and questions to
events and to streams. The barriers of a step are its events, its waits for an event still to come and its
questions to streams. Between two sections of one speed and another, a count that moves says what the step
does otherwise; counts that do not move leave the card and the runtime's choice of queues.

## Two speeds of a step

At `39ecbea` a decode step of the 35B on the RX 9070 XT took about 12 ms or about 20 and flipped between
them within an answer, both ways, with and without `ARES_TEST_HIP_AHEAD=1`. Clocks and power profiles had
no part in it. The numbers are in
[experiments/hip-decode.md](../experiments/hip-decode.md#two-speeds-of-a-step).

- **What waited.** Behind each router another stream (`Part::side`) waited for the router's event and
  copied the record to the host; in some steps the stream of the predictions did too. The host enqueues
  ahead of the card, so while a step's layers ran, a barrier stood in that stream's hardware queue and
  waited for a kernel the step had not reached.
- **What it cost.** In the trace the step's stream is always in queue 1. While a stream that waits for it
  is in queue 3, 667 of a step's 793 launches pay some 22 us each (18 over all launches): behind the
  kernel, in its own time, or in both. Nine kernels do not pay, `ares_expert_pick` and `ares_conv_window`
  among them, and why they are spared is not known. While the streams are in queues 2 and 4, no launch
  pays. All 66 steps of the excerpt fall on one side or the other. A stream that does not wait may be in
  queue 3 at no cost.
- **Why it flipped.** The runtime gives a stream that ran empty another queue at its next command, mostly
  between two steps, so the copies wandered through queues 2, 3 and 4.
- **Why queue 3** is an inference: RDNA 4 has two compute pipes, and queues 1 and 3 would be on one of
  them. The pipe goes back and forth between a queue whose barrier waits and the step's. The firmware that
  does it is not public. Nothing here says when the price is a pause and when it is the kernel's own time,
  or why some kernels are spared.

Questions to HIP were not the cause: the step asks events only, and that enqueues nothing.

**So a split step keeps to one stream on AMD's cards** (`Device::splits_on_one_stream`): it copies the
record and the rows and predicts the next layers' experts itself, records no event for the router, and
waits for the expert store's streams only where they got work since the last time (`Slots::hand_over`). A
layer then has one event and no wait. The price is two small copies a layer in the step's own time, some 9
us (computed from the trace). A step that predicts has two more kernels and a copy a layer in its own
time: we estimate 35 to 50 us a layer, 1.4 to 2 ms a step. In the trace 8 of 66 steps predicted; a run
that reads many experts from the drive predicts more often. The rows of a step of eight go in two copies,
since one of more than 16 KB would have the step wait for the copy engine. **No card has run it yet.**

What can still wait beside a step: the copies behind layers recorded as graphs (`ARES_TEST_HIP_GRAPHS=1`),
since they follow the launch of a piece (a prediction on the step's stream then waits for theirs, whose
buffer it shares); a stream of the expert store behind a copy of the copy engine (an upload of an expert,
for as long as it takes), a drafter on a stream of its own (DFlash2), and the copies and predictions of a
prompt's wide steps, whose kernels are long. `GPU_MAX_HW_QUEUES=1` in the environment puts all streams
into one queue, where nothing can take the pipe, but an upload then holds the step.

## One source for the kernels

`crates/cuda/kernels` is compiled for both. In a HIP build `<cuda_fp16.h>` is
`kernels/hip/cuda_fp16.h`, which brings `compat.cuh`: the names of CUDA that HIP lacks, and faster
or right forms of some it has. Where a kernel writes PTX, the AMD form stands beside it under
`ARES_HIP`; `ARES_GFX` is the generation (10: RDNA 2, 11: RDNA 3 and 3.5, 12: RDNA 4). A HIP build
takes the paths made for Turing (`turing.cuh`): AMD's cards have no `cp.async`, TF32 or `mbarrier`
either, and the same 64 KB of shared memory a block.

| Family | AMD's form | Matrix cores |
| --- | --- | --- |
| Prompt weights (`prefill`, `prefill_more`) | `hip/products.cuh`, `mm_wave.cuh`, `mmr_wave.cuh`, `mmr_codes_wave.cuh` | yes |
| Many-row experts (`expertrows*`) | `hip/expert_tiles.cuh`, `expert_rows.cuh` | yes |
| Attention: decode, prompt | `hip/tiles.cuh`, `attn_tiles.cuh`, `attn_prompt_tiles.cuh` | yes |
| Attention: up to 8 vectors | `hip/attn_direct_reads.cuh` | no need |
| Chunked delta rule | `hip/delta_chunk_tiles.cuh` | yes |
| Image tower's attention | `hip/tower_attention.cuh` | yes |
| Decode weights, decode experts, router, mixers, indexer, sampler, DFlash, LoRA, the rest | the shared source | no need |

- **Matrix cores** multiply 16 x 16 outputs by 16 values of K, whatever the type. A ported kernel
  keeps its tiles and sums in the cores' own order and puts them right once, at the end.
- **Without them.** Every such kernel also has a form in dot products: RDNA 2's only one. A build
  with `ARES_HIP_PLAIN=1` takes it on every card and in every kernel, to hold the matrix cores
  against. It is slow, some of its kernels spill registers, and it is no option of the server.
- **The stand-ins** of `matrix.cuh`, from Caldera, put NVIDIA's fragments into the cores' order and
  back around every product: right and slow, 40 to 56 moves between lanes a product. No kernel calls
  them today. They let a new kernel in NVIDIA's form run on AMD until it is ported.

### The weight products

The kernels of [`kernels.md`](kernels.md) that multiply weights are ported: the tile kernels for
prompts (`mm.cuh`) and those over the device layouts (`mmr.cuh`). What they share is in
`kernels/hip/products.cuh`: 16 activation rows by 16 weight rows by 16 values of K.

- **Three forms, one interface.** RDNA 4 and RDNA 3 have matrix cores with different orders; RDNA 2
  has none and takes dot products (`v_dot2c_f32_f16`, `v_dot4c_i32_i8`) that read another lane's
  operand through `dpp8`. The dot products compile for every card: a build with `ARES_HIP_PLAIN=1`
  takes them everywhere, to check the matrix cores against. It is slow and no option of the server.
- **Nothing is reordered.** A lane reads its row of a tile straight from shared memory, or its share
  of a device layout from VRAM, and keeps the sums in the cards' order until it writes them. The
  weights are the columns, so 16 lanes write 16 neighbouring outputs.
- **f32 sums cost nothing** on the matrix cores, so there are no kernels with f16 sums: where the
  engine names one, it gets the f32 kernel.
- **Copies.** There is no copy beside the products as `cp.async` is. A step's activations and
  weights are asked for a step ahead, held in registers and stored after the products.
- **Shapes.** NVIDIA's, but for the large f16 tile: 64 weight rows by 128 activation rows, since a
  block has 64 KB of shared memory. Beside the 16 KB table of IQ1_S and IQ1_M not even that fits:
  their medium tile takes every number of rows above 32.
- **The device layout** has the same sections and bytes, but another lane finds other codes: lane `l`
  weight row `l % 16`, half `l / 16` of each 16 values (`ares_quant::layout`, `Lanes::Rows`). A
  rearranged matrix is therefore not one another backend can read. On RDNA 3 the halves of a wave
  trade the weights they made.
- **FP8 is not used.** RDNA 4 multiplies FP8 as fast as int8 (Radiance's authors measured it), but
  no GGUF type is FP8, and the activations would have to be rounded to it. Its int8 cores take the
  codes as they are.

The decode kernels (`mmvq*.cuh`, `mmv_exact.cuh`) need no matrix cores: they are dot products of four
bytes on every generation. They read words at any address, which RDNA allows.

### Attention and the recurrent layers

Attention and the chunked delta rule keep their tiles in the order of AMD's matrix cores
(`kernels/hip/tiles.cuh`): a lane is one column of a result and holds 8 of its 16 rows, and those
registers are the next product's operand as they lie.

- **Decode and prompt attention** (`attn_kernel.cuh`, `hip/attn_prompt_tiles.cuh`): the vectors are the
  lanes. `S^T = K Q^T` leaves a vector's scores in its own two lanes, so the softmax needs one
  exchange, and its weights are the operand of `O^T = V^T P^T`. A tile of V is stored across when it
  is decoded: written once, read by every warp of the block.
- **The prompt kernels with integer scores** are the f16 kernel. AMD's cores take 16 values of K a
  product whatever their type, so scores of 15-bit queries would be twice the products.
- **The direct kernels** (`attn_direct.cuh`, up to 8 vectors, the usual decode step) use no matrix
  cores. A query is `256 hi + lo` with both bytes signed, so four codes meet it in two `dot4`
  instructions, with the same exact integer sums as NVIDIA's `dp2a`.
- **Loads.** There is no `cp.async` and no prefetch, and a load in flight holds registers. Rows are
  read several at a time: four rows of K and V into shared memory, four groups of a key, eight cells
  of values.
- **The chunked delta rule** (`hip/delta_chunk_tiles.cuh`, after Caldera): a lane is a value column of
  the state. The two triangular products run in f32 in the lanes, and one block barrier a chunk
  stands in place of the `mbarrier` ring. AMD's cards take the row walk by default, until one has
  timed both (`DELTA_CHUNK_CLASSES`).
- **Plain products.** A build with `ARES_HIP_PLAIN=1` computes every tile with dot products
  (`v_dot2_f32_f16`) that read the rows of the operand from shared memory: RDNA 2's only path, and
  the one to hold the matrix cores against. The direct kernels and the row walk are the same in both.

Registers decide how clang must be written for: it does not promote an array that a loop indexes
unless the loop is unrolled whole, it loads every operand of an unrolled loop first, and it takes
`threadIdx.x >> 5` for a value that differs between lanes. `ARES_HIP_ORDER`, `ares_tile_fence`,
`ARES_WARP_UNIFORM`, `ARES_HIP_INLINE` and `ARES_HIP_THREADS` (`hip/compat.cuh`, empty for nvcc) tell
it otherwise. No attention kernel spills on RDNA 2, 3 or 4.

### The experts

- **Many rows** (`expertrows*.cu`) have AMD kernels of their own: `kernels/hip/expert_tiles.cuh` (the
  products) and `kernels/hip/expert_rows.cuh` (gate and up, down). Plan, decoders, launches, buffers
  and results are those of the NVIDIA kernels. A lane holds one row of the weights and eight values
  of K, as RDNA 4's matrix cores take them, reads its column of the activations straight from shared
  memory, and the sums are put in order once at the end. RDNA 3 fetches the other eight values from
  the lane beside.
- **Without matrix cores** the same tile is multiplied in f32: RDNA 2's only form.
- **Shared memory** is less than on NVIDIA: two stages of 64 values instead of three or two of 128
  (`rows_gate_up_shared`, `rows_down_shared`). A kernel must stay in what its launch asked for,
  also where it throws the values away: RDNA 4 ends the process at a read behind it. So the lanes
  without a column in the tile of 8 pairs read another lane's.
- **An output that is no number** becomes the lowest one of a row's sum, as on NVIDIA
  (`ares_er_fixed`); clang's own conversion makes 0 of a NaN, which would hide it.
- **A missing expert** is not waited for inside a kernel: AMD's kernels have no wait
  (`ARES_EXPERT_MAX_POLLS`). They look once for a slot, a claim, the address of an expert in RAM and
  the host's sums, and where there is none the rows get NaN. The step is split at the layer
  instead, as on Vulkan (`ExpertHandoff::Split`): the host hands every miss over, and the stream
  waits for the events behind those copies before the kernels are launched (`Slots::hand_over`).
  Two things forbid the wait:
  - *A word is seen half written.* HIP copies up to 16 KB with a kernel (`__amd_rocclr_copyBuffer`),
    which stores what is left of 16 bytes one byte after the other, the lowest first. An address of
    8 bytes is all such a rest. The first card that ran the waiting kernels read the lower 3 and 4
    bytes of one, and faulted there.
  - *The copy may never run.* HIP runs all streams of a process on a few hardware queues, and a
    kernel that spins holds its queue, in which the copy it waits for may stand.
- **The mixers' read in one launch** is off on AMD: its second half spins until the first half's
  blocks are done, and HIP promises no order between the blocks of a launch. `ARES_TEST_HIP_READ_ONE=1`
  tries it. The read on the tensor cores (`kernels/q4_read_tiles.cuh`) waits the same way, across
  three groups of blocks, and is not built for AMD: two or three launches without a wait would do its
  work there, with products of 16 rows by 16 columns (`hip/products.cuh`).

## How it is built

`build.rs` compiles every module with ROCm's clang where it finds one; no other build needs ROCm, and
one without it says in a warning that AMD's cards run through Vulkan. So does a build that finds a
ROCm which cannot compile them (the compiler's package alone, or a version too old), with the
compiler's first error. It fails only where `ARES_HIP_ARCHS` or `HIPCXX` asked for the kernels.

| Variable | Meaning | Default |
| --- | --- | --- |
| `ROCM_PATH` | ROCm's directory | `/opt/rocm` |
| `HIPCXX` | the compiler; an upstream clang with the AMDGPU target does too | ROCm's `clang++` |
| `ARES_HIP_ARCHS` | the targets, or `none` | `gfx10-3-generic,gfx11-generic,gfx12-generic` |
| `ARES_HIP_PLAIN` | `1`: no kernel uses the matrix cores | off |

- **Size.** The bundles are compressed: 8 MB for the three generic targets, 43 MB without.
- **A target of its own** (`gfx1201`) has the same kernels. For RDNA 3 it gives more registers a
  wave: 20 kernels of the mixers spill a few in `gfx11-generic` and none in `gfx1100`.
- **Two compilers.** ROCm's own clang 24 and an upstream clang 23 both build every module, but they
  do not keep the same arrays in registers. After a change to a kernel look at the scratch memory of
  both: `.private_segment_fixed_size` in `llvm-readelf --notes`. A choice between two registers of a
  vector, and an array of HIP's `uint4`, are what went wrong so far.
- **The release binary** has AMD's kernels: its workflow fetches the compiler of ROCm 7.2.4
  (`tools/rocm-compiler.sh`) and names the targets, so a build that cannot make them fails. CI builds
  the same ones on every change (`AMD kernels` in `build.yml`).

## The host and the kernels agree

The host's launches are tested on NVIDIA's cards, and HIP reads as many bytes of each argument as the
kernel's machine code declares. So AMD's kernels must have NVIDIA's names and parameters.
`crates/cuda/tests/hip_kernels.rs` reads both out of a build that has both compilers and compares
every kernel of every module for every target. It opens no device. The kernels AMD does not have are
named there: those with f16 sums, which the host replaces by those with f32 sums.

What differs on the host for the same kernel is the size of the dynamic shared memory
(`rows_gate_up_shared`, `rows_down_shared`, `attention_shared`, `delta_chunk_ring_bytes`) and the
large f16 tile (`tile_shapes`).

## What has been checked

**On a card** (a tester's RX 9070 XT, gfx1201, ROCm 10.2, Linux 7.3.8, at `43599a4`, 2026-12-24):

- The self-check, and every test of the list in [hip-testing.md](../hip-testing.md) but five. Four
  failed, none for a wrong product, and the same without the matrix cores. The fifth,
  `the_kernels_a_device_chooses_wait_for_missing_and_claimed_experts`, never ran: the memory fault of
  the one before it ended the process.
- `experts_in_ram_...` read a half written address (above). `a_prompt_step_cut_...` held the blocks of
  the prompt attention to NVIDIA's count. `the_room_of_a_device_...` counted free VRAM before the
  kernel had wiped what the test gave back.
- `a_claimed_expert_...` failed without a fault, and its message was lost. `hipStreamQuery` explains it:
  it answers for a marker it enqueues when it is asked, so the first answer after a kernel is "not
  yet", and the test compared two answers.
- Qwen3.5-0.8B and Qwen4-35B-A3B UD-Q4_K_XL (half of its experts in RAM, drafts from its MTP block): the
  answers begin as through Vulkan, a second turn resumes from the prompt cache.

By 2026-12-24, without a card:

| What | How |
| --- | --- |
| All 20 modules compile | clang 23.1.7 with the headers of ROCm 10.2 for gfx1201, 1200, 1100, 1150, 1030 and the three generic targets; a whole cargo build with ROCm's own clang 24 for the generic ones |
| nvcc gets the source it had | every module, preprocessed for every default class and for the Turing test build, is the same text as on the branch this came from |
| Kernel names and parameters | equal to NVIDIA's (`tests/hip_kernels.rs`) |
| HIP's functions and numbers | every function of the table is in the real `libamdhip64.so.7`; every flag, attribute, error code and struct has in its header the value the crate uses |

**In an emulator** (tinygrad's, of RDNA 3 and RDNA 4 machine code; it does not know RDNA 2), some
against numpy, most through the crate's own GPU tests, whose host code ran on a stand-in for
`libamdhip64` that hands every launch to the emulator:

| Kernels | State |
| --- | --- |
| Attention, far blocks, the encoder | every pair of K and V formats, windows, range lists; matrix cores and dot products |
| Layers, the delta rule in chunks and row by row | the crate's tests |
| Many-row experts | every weight type in every tile; matrix cores and, on RDNA 4, without |
| Router and decode experts, mixers, selection | the crate's tests; the mixers on RDNA 4 only |
| Sampler, DFlash, LoRA, tower | the crate's tests; the sampler bit for bit |
| Weight products | every kernel the host launches, for every weight type, against a second decoder and in the crate's tests ([below](#the-weight-kernels-against-a-second-decoder)); matrix cores and dot products |

**Never run, not even there:** all of RDNA 2, and whole models on RDNA 3. What the emulator runs are the
instructions; it has no caches, no waves that race, no clock. Nothing here says anything of speed.

**Shared memory** is checked access by access against the bytes a launch asked for, in the tests of
the table: all of them on RDNA 4 but for the mixers' read (the emulator did not follow its long
branches then), and on RDNA 3 the weight products, the many-row experts, layers, far blocks, DFlash, LoRA
and the tower.

### The weight kernels against a second decoder

A wrong decoder gives fluent nonsense, so the weight kernels were held to more than the crate's own
reference: random blocks of each GGUF type went through the machine code, and the results were
compared in f64 with the products of the weights that gguf-py, llama.cpp's Python package, decodes
from the same bytes. Activations were random rows, and rows with a single 1, whose product is one
weight: so every weight of a matrix was compared alone, against its own size.

| Kernels | Types | Largest distance |
| --- | --- | --- |
| Decode (`ares_mmvq_*`, `ares_mmvq_two_*`), 1 to 8 rows | 28 | 2.4e-7 of the sum of the products' sizes |
| Decode without rounded activations (`ares_mmv_exact_*`) | 25 | 2.0e-7 |
| Tiles, int8 (`ares_mm_i8*`), 1 to 640 rows in all three shapes | 11 | 8.1e-7 |
| Tiles, f16 (`ares_mm_f16*`), the same | 28 | 7.4e-4 (f16 scales and weights) |
| Rearranging, then the kernels over the device layout (`ares_repack_*`, `ares_mmf_*`, `ares_mmr_*`), 1 to 600 rows | 12 | 8.2e-4 (the same) |

- **Edges.** One row and one column of blocks, tiles that are not full on either side, groups of
  tiles, matrices with more tiles than blocks, weights at the least alignment the host accepts,
  scales as small as those of real tensors, where f16 numbers are subnormal, and the largest sums a
  type can give: its largest codes against activations at 127 with the signs of the weights. No kernel
  touched the page behind a buffer, changed its input or left its shared memory.
- **What an emulator hides.** It runs the waves of a block in step and leaves old numbers in registers
  and shared memory. So both held NaNs when a block started, the last wave ran first, and every word
  of shared memory was checked for two waves that touch it with no barrier between them. With a
  barrier left out the numbers stay right here, and only this check sees it.
- **Builds.** gfx1201 and gfx1100 with clang 23, the generic targets with ROCm's own clang 24, and for
  the tiles and the device layout the dot products of `ARES_HIP_PLAIN=1` on both generations. The NaNs
  and the check for barriers ran for every type with clang 23, and for some types on the others.
- **The crate's tests** `mmvq`, `mmvq_two`, `layout` and `prefill` pass too, on random blocks and on the
  tensors of three models. The largest launches, which a load only times, ran once a kernel there.
- **It can fail.** With one scale of Q3_K off by one, one bit of Q5_1's rearranged codes wrong, or one
  weight row of the f16 tiles taken twice, the kernels with the fault failed and the ones beside them
  passed, here and in the crate's tests. A launch with 16 bytes of shared memory too few failed too, and
  so did Q6_K's sums converted by the trick for sums below 2^22, the activation scales of two rows
  exchanged, and a barrier left out of the kernels over the device layout.
- **No kernel was wrong.** Two tests were: they asked of an AMD card that the f16 sums overflow, which
  are f32 sums there, and that its registers are NVIDIA's.

What this cannot show is how a card's matrix cores round inside a product and whether they keep
subnormal operands.

**The host side** ran against a library with HIP's functions that copies in RAM and runs no kernel:
the choice of the backend, `--list-devices`, `--vram`, the self-check, and the pools of experts
under the rule by which `hipMemSetAccess` of ROCm 7.0 to 7.2 refuses pieces of different sizes. A
second such library knew the kernels of the AMD machine code and held every launch to them: that the
kernel is there, how many arguments it takes, that each pointer lies in memory the engine has, the
threads and the shared memory. On it the server ran whole requests, a load, a prompt of thousands of
tokens, a reply, a second turn from the prompt cache, probabilities and the unload:

| Model | Cards |
| --- | --- |
| a made-up dense `qwen35` | one; two, split by tensor and by layers |
| Qwen4-35B-A3B IQ3_XXS with its MTP block and most experts on the drive | one; two, split by layers |

217 kernels were launched, and every launch fitted. No launched kernel waits for another card. What
the answers said means nothing, since nothing was computed.
