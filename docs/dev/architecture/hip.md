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
- the source nvcc sees is the same as before for every default class;
- the crate's own GPU tests of the sampler, the DFlash drafter, the image tower and LoRA pass on
  RDNA 4 and RDNA 3 machine code. They ran through the crate's host code on a stand-in for
  `libamdhip64` that hands every launch to the emulator. The sampler's picks and probabilities are
  the host's bit for bit, as on CUDA.

The image tower's attention keeps its tiles in the order of AMD's matrix cores
(`kernels/hip/tower_attention.cuh`), and in dot products on RDNA 2 or in a build with
`ARES_HIP_PLAIN`. The sampler, the drafter's own kernels, the tower's row kernels and LoRA need no
matrix cores; they are the same code on both vendors' cards.

An emulator shows arithmetic and layouts. It says nothing of speed, of caches or of what one card
sees of another's writes.
