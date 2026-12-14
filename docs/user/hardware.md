# Hardware

Ares runs on Linux with NVIDIA cards through CUDA. It loads the driver's
`libcuda.so.1` at run time; the CUDA toolkit is needed to build, not to run.
[models.md](models.md#what-was-run) lists the setups that were run.

## GPUs

CUDA runs only on the GPU classes Ares was tested on, and on Turing in a build that names it.

| Class | Compute capability | Cards | CUDA |
| --- | --- | --- | --- |
| Ampere | 8.6 | RTX 30 | runs |
| Ada | 8.9 | RTX 40 | runs |
| Blackwell | 12.0 | RTX 50 | runs |
| Turing | 7.5 | RTX 20, GTX 16, T4, Quadro RTX | builds with `ARES_CUDA_ARCHS=75`, untested on a real card |
| any other (8.0, 8.7, 9.0, 10.x, 12.1, below 7.5) | | | refused |

Turing lacks some of what the kernels use (asynchronous copies, the larger tensor-core
products, 99 KiB of shared memory per block): it has paths of its own, which were run on
Ampere and Ada cards against the reference but not yet on a Turing card, and nothing of them
is tuned yet. Until someone runs the tests there, a Turing card is safest on the Vulkan
backend; [dev/turing-profiling.md](../dev/turing-profiling.md) says what to run on one. A
default build has no code for 7.5 and sends a Turing card to Vulkan as any other class.

A device of another class is refused when it is opened: the server skips it and
logs why, and the load fails only when no device is left. Code for 8.6 does not
run an 8.7 device. Every other GPU runs through the Vulkan backend (`--backend`,
[options.md](options.md)): the 27B and the smaller `qwen35` models on one device, without
the image tower so far; Flash-Next and Qwen4 35B-A3B on one device or a range of layers on each
of several, with their experts in VRAM, RAM and the SSD and their K and V beyond VRAM in RAM as on CUDA, but with steps of up to eight rows (a prompt
is read eight tokens a step, much slower than on CUDA), and no DFlash2 drafter so far. Without `--backend` the server
takes CUDA when its driver reports a device of a class this build runs, and Vulkan when
there is no CUDA driver, no CUDA device or none of such a class; the log says which and why.
A CUDA driver that is there but fails (cuInit, a library that does not match the kernel
module, a library `ARES_LIBCUDA` names that does not load) refuses the load with its error
instead: `--backend vulkan` takes Vulkan on purpose. A build without the CUDA toolkit (no
`nvcc`) runs on Vulkan only and refuses every CUDA device.

On Vulkan, a load without `--devices` takes the discrete GPUs when there is one, and leaves
an integrated GPU next to it (the one in most desktop processors) out, with a log line. A
Vulkan device that cannot run the model (below Vulkan 1.2, or without what the weight
kernels need: the integer dot product, 8- and 16-bit storage, subgroups of 32 or 64) is
skipped and logged as a CUDA device of another class is. Prompts run on the device's
cooperative matrices where it has them (`VK_KHR_cooperative_matrix`), and on tiles in shared
memory where it has none (Intel's integrated GPUs, AMD before RDNA3, older NVIDIA cards),
which needs f16 arithmetic (`shaderFloat16`); the load log's line of products says which.
On an integrated GPU a step of many rows of a large model can take longer than the driver
lets one piece of work run (Intel's i915: 20 s), and the driver then ends it and its results
are lost: the replies come out garbled. The load measures the price of a step and warns
when one takes 5 s or more; name a smaller `--ubatch-size` there (with the 27B on an Arrow
Lake iGPU, 64 rows took 18.8 s a step and 8 rows 3 s; the default is 512).

`ARES_CUDA_ARCHS` sets the classes a build makes machine code for, such as `89`
for one RTX 40 card, or `75,86,89,120` to add Turing. The default is the tested classes,
`86,89,120`. A class that is not tested can be named on purpose and the build warns; a class
below 7.5 is an error, and so is a class the installed `nvcc` does not list.

## One card or two

Ares was tested with one card and with two Ampere and Ada cards. A Blackwell card
was tested alone so far: two cards with a Blackwell card among them (two RTX 50, or
an RTX 50 beside an RTX 30 or 40) have not run yet, splits and placements over them
included ([#25](https://github.com/prometheion/ares/issues/25)).

| Option | What it does |
| --- | --- |
| `--devices CUDA0,CUDA1` | the devices to use and their order, by name (`ares --list-devices`) or by the driver's number (`0,1`); default all, the fastest first |
| `--split single\|tensor\|layer` | one device, a slice of every block on each device, or a range of blocks on each device |
| `--shares 0.625,0.375` | each device's share of the weights under a split (27B only); default by the copy rate measured at load on each device (by the memory bandwidth each device reports where one is not measured) |

The defaults are in [options.md](options.md#where-the-model-goes). On
Flash-Next, `--split tensor` takes exactly two devices, and how the two share a
layer is measured at load. The start log says what each device holds.

## The roles of the cards

The devices of a load are in an order, and the order gives their roles:

- **The main device** is the first. A model on one device of several (`--split single`) goes
  there (the 27B to the first that holds it). Under a tensor split of a mixture (Flash-Next,
  Qwen4 35B-A3B) one device is the mixer, which holds the streams, the attention, the head and
  the MTP block: the first device `--devices` names when `--split tensor` is asked, otherwise
  the device that reads a stream mixer fastest, measured when the model opens.
- **A split by layers** follows the order: the first device holds the first layers and the
  embedding, the last one the output head (and a mixture's MTP block with it).

`--devices` gives the order as it names the devices (`--devices CUDA1,CUDA0` makes the second
card the main device). Without it the devices are ordered by a measurement at load: each copies
64 MiB inside its own memory a few times, and the fastest goes first, since a step reads its
weights and its K and V at about that rate. Two cards within 5 % of each other keep the
driver's order. `--shares` without `--devices` keeps the driver's order too, since each share
belongs to the device at its place in that order (as llama.cpp's `-ts`): name the order with
`--devices` to have both. The same measured rates give a dense model's shares under a split
where `--shares` does not (`ares setup`'s estimate measures them the same way before a load).
The load log names the order, each device's measured rate and why:

```
device order: CUDA0 (430 GB/s), CUDA1 (330 GB/s) (the fastest by the copy rate measured at load first); CUDA0 is the main device (...
```

`ares --list-devices` prints the devices with the names `--devices` takes. The names are
llama.cpp's, so a `--devices` list copied from a llama.cpp command line picks the same cards:
`CUDAn` is CUDA's device `n`, and `VulkanN` counts the discrete and integrated GPUs that
llama.cpp's Vulkan backend lists, one device per GPU where two drivers expose it (RADV before
AMDVLK, NVIDIA's driver before NVK). A Vulkan device it leaves out has no name; the list says
why, and `--devices` takes it by the loader's number with `--backend vulkan`.

## VRAM

A load plans what it takes of each device against what the device has free
then, less what the engine leaves there, and the start log says for every
device what a plan may take and why:

| What is left | When | How much |
| --- | --- | --- |
| A cap | `--vram 10G`, or `--vram 0:10G,1:11G` for each device | The engine holds no more than this on the device, everything the driver counts for it there (what `nvidia-smi` shows for the process). |
| A reserve for a display | The device drives a display: NVML says a display is active on it, or Linux's DRM lists a connected display of the card | A sixteenth of the device's memory, or 32 frames of its displays (4 bytes a pixel of their preferred modes), whichever is more: about 750 MiB on a 12 GiB card with a 1080p display, about 1 GiB on an 8 GiB card with a 4K display. |
| A reserve for other programs | Other processes hold memory on the device when a model loads | As much as they hold, at most a sixteenth of the device. |

Without a cap and on a device that drives no display and that nothing else
uses, nothing is held back but 256 MiB for the driver beside the engine's own
buffers. A cap replaces the reserve on its device: what is left is the
operator's choice. Without NVML (`libnvidia-ml.so.1`, which comes with the
driver) a cap is refused and only DRM tells of a display.

On Vulkan the log says where the memory went: the device's memory heaps and
types when it opens, and after the load what its driver counts per heap and,
on Linux, what the kernel counts per region of the card (`vram`, `gtt` on AMD).
A driver may put memory the engine allocated for the card in system memory
(RADV does when the card has no room at that instant), where every step reads
it over the bus and decode is many times slower; the log warns of it by name
("lives elsewhere"). `RUST_LOG=info,ares_server::load::placement=debug` adds a
line for every large allocation: its size, memory type, heap and where the
kernel put it. Where it still happens on an AMD card,
`RADV_PERFTEST=nogttspill` makes RADV ask the kernel for video memory only, and
the kernel then moves other memory out of the card to make room; where even
that is not enough it still places the buffer in system memory, and the log
says so.

## Peer access between cards

At load the log names every link between two devices: `peer access` or `no
peer access`. With peer access on every pair, data goes directly from device to
device. Without it, the devices exchange through page-locked host memory, which
is slower for a tensor split, and Flash-Next takes a range of layers on each
device by default instead of both devices on every layer; `--split tensor` puts
both on every layer through host memory as well. Where only some pairs have
peer access (three cards, two of which reach each other), a split by layers
hands its rows over directly between those two and through host memory
elsewhere; a tensor split goes through host memory.

Peer access between consumer cards needs a driver build that allows it: its
library and its kernel modules. `ARES_LIBCUDA=<path>` loads such a library in
place of the system's `libcuda.so.1`. The log names the library it loaded.

## RAM

`--ram` is one upper limit for all page-locked host memory of the engine, for
all loaded models together. The default is all the machine has, or the memory limit of the
container or systemd scope the server runs in (cgroup `memory.max`) where that is lower.

| Part | What it holds |
| --- | --- |
| What the engine needs to run | step buffers, the token embedding table (27B), the image tower's weights in RAM, two checkpoint places as the cards lock them (the newest and the one its request resumed from; place 0 and a chunk of 32 MiB per card where a place is 16 MiB or less, as for the 0.8B split over two cards), and with `--cache` the pages on their way to the SSD. It is taken first; a limit below it is refused with every share named. |
| The tier of experts | Flash-Next and Qwen4 35B-A3B: the experts that have no slot in VRAM. It takes the rest, and gives memory up for the K and V of a long context beyond VRAM. |
| The prompt cache in RAM | K and V that left the devices, and checkpoints of recurrent state; it takes what the tier leaves, and where its pages come back often, the room of the tier's experts that are picked more seldom than they are worth (measured while the engine runs). |

Below the limit the engine holds what the machine has available less a small
headroom. When other programs need memory, it gives memory back between steps,
the prompt cache first, and takes it again when it is free.

### Several models

With a preset file (`--models-preset`) several models can be loaded at once. A model whose
section names its `ram` books that part of the server's limit whole. Models that name none
share what the parts leave: each takes of it for sure what it needs to run, and the tiers
of experts and the prompt caches of all of them divide the rest, never more together than
what the parts leave, whatever was loaded first (a load beside them can pass it for the
moment the others' tiers take to give back, between their steps). Two mixtures of experts divide their tiers, in RAM and in VRAM, as one pool:
each keeps its hot set (the fewest experts per layer that take half of the layer's use),
and the rest goes by how much each has run lately. A mixture loaded beside another is
planned against what the other holds: the loaded one's tiers first give up what they hold
on the new one's cards above their hot set. How to write the file:
[options.md](options.md#several-models-at-once).

## What fits: Qwen4 35B-A3B

Every quant's experts are 256 a layer over 40 layers; the plan puts as many as
VRAM holds into slots and the rest into the RAM tier, and what neither holds is
read from the file while the model runs. With the default context and `--ram`
at three quarters of the machine's RAM, as `ares setup` and the self-check count
(`ares --self-check` says it for the machine at hand):

| Machine | All in VRAM and RAM up to | Recommended |
| --- | --- | --- |
| one 12 GiB card, 16 GiB of RAM | `UD-Q3_K_XL` (`UD-Q4_K_XL`: 23 % on the drive) | `UD-IQ4_NL` |
| one 12 GiB card, 31 GiB of RAM | `UD-Q6_K_XL` | `UD-Q5_K_XL` |
| two 12 GiB cards, 31 GiB of RAM | `UD-Q8_K_XL` (`UD-IQ4_XS` and smaller all in VRAM) | `UD-Q5_K_XL` |
| one 16 GiB card, 62 GiB of RAM | `UD-Q8_K_XL` (`UD-IQ2_XS` and smaller all in VRAM) | `UD-Q5_K_XL` |

On two 12 GiB cards UD-Q4_K_XL ran with 88 % of its experts in VRAM slots and
the rest in 3.3 GiB of RAM; on one, with 32 % in VRAM and 7.9 GiB of RAM
(`--ram 8G`; [models.md](models.md#what-was-run)).

## SSD

| Use | How |
| --- | --- |
| Model weights | read with io_uring, with direct I/O where the file system allows it (else through the page cache) |
| Flash-Next experts | the experts that neither VRAM nor RAM holds are read from the model file while the model runs; a model larger than RAM runs this way |
| Models by name | kept in `--models-dir`, 6 to 51 GiB for the 27B, 62 to 330 GiB for Flash-Next and 20 to 105 GiB for Qwen4 35B-A3B; the free space is checked before a download, with 1 GiB to spare |
| The n-gram table of Flash-Next and Qwen4 35B-A3B | read row by row from the model file as tokens need them, through a cache of 16 MiB; it never takes VRAM, and RAM only as the page cache of the system keeps it. The 35B's is 10.7 GiB in IQ4_NL (`UD-IQ1_S` to `UD-Q4_K_XL`), 14.3 GiB in Q5_1 (`UD-Q5_K_*`), 20.3 GiB in Q8_0 (`UD-Q6_K` and up) and 38.1 GiB in BF16 |
| Prompt cache | `--cache <DIR>` keeps computed state on the SSD with direct I/O, at most `--cache-size` (default `32G`), so a conversation resumes after an unload and a restart |

Flash-Next computes experts that are missing on the card on the CPU, from their
bytes in RAM, with AVX2 and AVX-VNNI kernels picked at run time and portable
code on older CPUs.
