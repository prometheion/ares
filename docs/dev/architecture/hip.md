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

The host side ran without a card: what is read of the amdgpu driver against files made by hand, the
choice of the backend against made-up devices, and the whole server (`--list-devices`, loads on one
card and in both splits of a dense model, `--vram`, the self-check) against a library that has HIP's
functions, copies in RAM and runs no kernel. No call of the real HIP has been made, and no mixture has
run on this path.

An emulator shows arithmetic and layouts. It says nothing of speed, of caches or of what one card
sees of another's writes.
