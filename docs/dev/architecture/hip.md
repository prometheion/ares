# AMD's cards through HIP

`ares-cuda` also drives AMD's cards, through the HIP runtime of ROCm 7 and newer. **No AMD card has
run it yet** (#514): the kernels compile, and some of them have run in an emulator (below). The
server runs it when `--backend hip` or `--devices ROCm0` asks for it; by itself it runs AMD's cards
through [Vulkan](vulkan.md).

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
| Choice without `--backend` | `load/devices.rs`, `automatic_backend`: CUDA first, as before; else HIP where Linux knows a card whose target is in `TESTED_GFX`; else Vulkan. **`TESTED_GFX` is empty**: a generation enters it when a self-check passed and a real model ran on a card of it. The reason in the log says what `--backend hip` would try. HIP's library is loaded only for a card of the list, for `--backend hip`, for `--list-devices` and for the self-check, and never on a machine without an AMD GPU |
| Names | `ROCm0`, as llama.cpp's build for HIP names them; the log's backend is HIP |
| Integrated GPUs | left out beside a card, as on Vulkan (`Gfx::is_integrated`, by the target) |
| Missing experts in a step | the step is split at each layer's experts, as on Vulkan (`ExpertHandoff::Split`): a kernel must not wait for a word in its VRAM that a copy of another stream writes, and HIP may put both streams into one hardware queue, where the copy would wait for the kernel |
| A mixture on several cards | a range of layers each: `--split tensor` is refused, since a worker's kernels wait in a step for missing experts |
| Steps of few rows | launched kernel by kernel, without graphs; `ARES_TEST_HIP_GRAPHS=1` records them for a dense model |
| Checking the split at the experts without an AMD card | `ARES_TEST_SPLIT_EXPERTS=1` runs it on NVIDIA's |
| Self-check | runs HIP's devices, tested or not, where there is no NVIDIA card this build runs |

**What a card holds** (`crates/cuda/src/amdgpu.rs`). NVML's place is taken by files of Linux's
amdgpu driver: `mem_info_vram_used` of the card, and what each compute process allocated there by
`/sys/class/kfd/kfd/proc/<pid>/vram_<gpu id>` (in a container, whose pids are others, the counters
of the process's own open files). What no compute process holds is the desktop's and the kernel's,
and counts as other programs' for the reserve. Free is the less of that and of `hipMemGetInfo`:
HIP does not count what programs that draw hold, since the kernel would move it out for a compute
process, and the files do not count what KFD keeps back for page tables.

**The link** is read at the upper port of the card's own PCIe switch: the GPU's link to that switch
always reports full speed, whatever the slot gives.

**The planners' numbers.** HIP counts a pair of compute units as one multiprocessor (a work group
processor, in which our blocks run): 32 on an RX 9070 XT, with 4 SIMDs and 128 KB of shared memory
each, which is about what the plans mean by one. Its memory clock is not NVIDIA's: at one clock
GDDR6 moves 16 bits a pin there and 2 bits by NVIDIA's count. Only the ratio of a load's devices
is used, and only where their copy rate was not measured.

**The first lines of a load** say whether the machine reaches all of a card's memory (resizable
BAR) and at what rate the card copies inside it, by its own clock. That rate needs memory, a stream
and timed events, so a sensible one (some hundred GB/s) says that these work.

## One source for the kernels

`crates/cuda/kernels` is compiled for both. In a HIP build `<cuda_fp16.h>` is
`kernels/hip/cuda_fp16.h`, which brings `compat.cuh`: the names of CUDA that HIP lacks, and faster
or right forms of some it has. Where a kernel writes PTX, the AMD form stands beside it under
`ARES_HIP`; `ARES_GFX` is the generation (10: RDNA 2, 11: RDNA 3 and 3.5, 12: RDNA 4). A HIP build
takes the paths made for Turing (`turing.cuh`): AMD's cards have no `cp.async`, TF32 or `mbarrier`
either, and the same 64 KB of shared memory a block.

Kernels that are not ported yet put their products through `matrix.cuh`, from Caldera: NVIDIA's
fragments are put into the order of AMD's matrix cores and back around every product. That is right
and slow, 40 to 56 moves between lanes a product.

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
  block has 64 KB of shared memory.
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

Checked in the emulator (RDNA 4 and RDNA 3 machine code, matrix cores and plain products): every
pair of K and V formats, tile means, range lists, pieces, sliding windows and copies of far blocks
against numpy over the stored bytes; the encoder bit for bit against `ares-quant` (golden files and
random tiles); the crate's own tests of attention, of the far blocks and of the delta rule. RDNA 2 is
only compiled: the emulator does not know it.

`build.rs` compiles the modules with ROCm's clang where it finds one (`ROCM_PATH`, `HIPCXX`), for a
generic target per generation or for those `ARES_HIP_ARCHS` names. No other build needs ROCm.

## What has been checked

Checked on 2026-12-24 with clang 23.1.7 and the headers of ROCm 10.2, without a card:

- all 20 modules compile for gfx1201, gfx1100 and gfx1030;
- in tinygrad's emulator of RDNA 3 and RDNA 4 machine code the stand-ins for `ldmatrix`, `mma` and
  the integer functions give what numpy gives, and so do the products of `products.cuh` in all
  three forms and the Q8_0 kernels for decode (`ares_mmvq_q8_0`) and for prompts in the small shape
  (`ares_mm_i8s_q8_0`, `ares_mm_f16s_q8_0`);
- the weight kernels of the other types and shapes, and all kernels over the device layouts, are
  only compiled (gfx1201, gfx1200, gfx1100, gfx1150, gfx1030; none spills a register). The host's
  reference of the AMD layout is tested, the kernels that read it are not;
- the source nvcc sees is the same as before for every default class.
  the integer functions give what numpy gives, and so do the Q8_0 kernels for decode
  (`ares_mmvq_q8_0`) and for prompts (`ares_mm_i8s`, `f16s` and `hs`);
- the source nvcc sees is the same as before for every default class;
- the crate's own GPU tests of the sampler, the DFlash drafter, the image tower and LoRA pass on
  RDNA 4 and RDNA 3 machine code. They ran through the crate's host code on a stand-in for
  `libamdhip64` that hands every launch to the emulator. The sampler's picks and probabilities are
  the host's bit for bit, as on CUDA.

The image tower's attention keeps its tiles in the order of AMD's matrix cores
(`kernels/hip/tower_attention.cuh`), and in dot products on RDNA 2 or in a build with
`ARES_HIP_PLAIN`. The sampler, the drafter's own kernels, the tower's row kernels and LoRA need no
matrix cores; they are the same code on both vendors' cards.

The host side ran without a card: what is read of the amdgpu driver against files made by hand, the
choice of the backend against made-up devices, and the whole server (`--list-devices`, loads on one
card and in both splits of a dense model, `--vram`, the self-check) against a library that has HIP's
functions, copies in RAM and runs no kernel. No call of the real HIP has been made, and no mixture has
run on this path.

An emulator shows arithmetic and layouts. It says nothing of speed, of caches or of what one card
sees of another's writes.

## The experts on AMD

- **Many rows** (`expertrows*.cu`) have AMD kernels of their own: `kernels/hip/expert_tiles.cuh` (the
  products) and `kernels/hip/expert_rows.cuh` (gate and up, down). Plan, decoders, launches, buffers
  and results are those of the NVIDIA kernels. A lane holds one row of the weights and eight values
  of K, as RDNA 4's matrix cores take them, reads its column of the activations straight from shared
  memory, and the sums are put in order once at the end. RDNA 3 fetches the other eight values from
  the lane beside.
- **Without matrix cores** the same tile is multiplied in f32. That is the only form on RDNA 2; RDNA 3
  and 4 have it too, with `_plain` behind the kernels' names. `ARES_HIP_PLAIN=1` takes it, so that a
  tester can tell a fault of the matrix products from one of the rest.
- **Shared memory** is less than on NVIDIA: two stages of 64 values instead of three or two of 128
  (`rows_gate_up_shared`, `rows_down_shared`).
- **A missing expert** should not be waited for inside a kernel. HIP runs all streams of a process on
  a few hardware queues, and a kernel that spins holds its queue, in which the upload it waits for
  may stand. The step is to be split at the layer instead, as on Vulkan (`ExpertHandoff::Split`). The
  kernels can still wait. On RDNA 4 the copy engine writes past the L2 cache, so they empty the
  caches after a wait and read the host's sums past them.
- **The mixers' read in one launch** is off on AMD: its second half spins until the first half's
  blocks are done, and HIP promises no order between the blocks of a launch. `ARES_TEST_HIP_READ_ONE=1`
  tries it.

Checked in the emulator of RDNA 4 with the crate's own tests, through a stand-in for the driver
that runs one launch after the other: the plan, tiles, sums and missing experts of `expert_rows`,
the router and decode kernels of `experts`, and the mixers and the selection of `q4` (built without
calls and long branches, which the emulator does not follow). Every weight type went through every
tile, on the matrix cores and without them. `expert_rows` and `experts` ran on RDNA 3 as well. The
tests in which the host acts while a kernel waits cannot run there. That shows arithmetic and layout. What a kernel sees of a copy that runs beside
it, the queues and the speed only a card can show.
