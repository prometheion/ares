# AMD's cards through HIP

`ares-cuda` also drives AMD's cards, through the HIP runtime of ROCm 7 and newer. **No AMD card has
run it yet** (#514): the kernels compile, and some of them have run in an emulator (below). The
server does not offer it yet; AMD's cards run through [Vulkan](vulkan.md).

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
- **A device's class** is its compute capability on NVIDIA and its target on AMD
  (`DeviceInfo::gfx`, `gfx1201`). A card runs only what the build has machine code for.
- **Several AMD cards** exchange through host memory (`Route::pair`). The kernels of the direct
  route wait for a word another card writes into their VRAM, and HIP keeps VRAM coherent only from
  one launch to the next.
- **The library** is loaded at run time, `libamdhip64.so.7` or the one `ARES_LIBHIP` names.

## One source for the kernels

`crates/cuda/kernels` is compiled for both. In a HIP build `<cuda_fp16.h>` is
`kernels/hip/cuda_fp16.h`, which brings `compat.cuh`: the names of CUDA that HIP lacks, and faster
or right forms of some it has. Where a kernel writes PTX, the AMD form stands beside it under
`ARES_HIP`; `ARES_GFX` is the generation (10: RDNA 2, 11: RDNA 3 and 3.5, 12: RDNA 4). A HIP build
takes the paths made for Turing (`turing.cuh`): AMD's cards have no `cp.async`, TF32 or `mbarrier`
either, and the same 64 KB of shared memory a block.

The products of the tensor cores go through `matrix.cuh`, from Caldera: NVIDIA's fragments are put
into the order of AMD's matrix cores and back around every product. That is right and slow. The
kernels that matter are to keep their tiles in AMD's order.

`build.rs` compiles the modules with ROCm's clang where it finds one (`ROCM_PATH`, `HIPCXX`), for a
generic target per generation or for those `ARES_HIP_ARCHS` names. No other build needs ROCm.

## What has been checked

Checked on 2026-12-24 with clang 23.1.7 and the headers of ROCm 10.2, without a card:

- all 20 modules compile for gfx1201, gfx1100 and gfx1030;
- in tinygrad's emulator of RDNA 3 and RDNA 4 machine code the stand-ins for `ldmatrix`, `mma` and
  the integer functions give what numpy gives, and so do the Q8_0 kernels for decode
  (`ares_mmvq_q8_0`) and for prompts (`ares_mm_i8s`, `f16s` and `hs`);
- the source nvcc sees is the same as before for every default class.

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
  blocks are done, and HIP promises no order between the blocks of a launch. `ARES_HIP_READ_ONE=1`
  tries it.

Checked in the emulator of RDNA 4 with the crate's own tests, through a stand-in for the driver
that runs one launch after the other: the plan, tiles, sums and missing experts of `expert_rows`,
the router and decode kernels of `experts`, and the mixers and the selection of `q4` (built without
calls and long branches, which the emulator does not follow). Every weight type went through every
tile, on the matrix cores and without them. `expert_rows` and `experts` ran on RDNA 3 as well. The
tests in which the host acts while a kernel waits cannot run there. That shows arithmetic and layout. What a kernel sees of a copy that runs beside
it, the queues and the speed only a card can show.
