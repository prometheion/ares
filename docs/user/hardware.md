# Hardware

Ares runs on Linux, on NVIDIA cards through CUDA and on other GPUs through Vulkan. It loads the
driver's `libcuda.so.1` at run time: the CUDA toolkit is needed to build, not to run.
[models.md](models.md#what-was-run) lists the setups that were run.

## GPUs

CUDA runs only on the GPU classes Ares was tested on, on Turing, which a default build has too,
and on the classes a build names. The [release binary](quickstart.md#the-release-binary) names the
A100's class (8.0) too.

| Class | Compute capability | Cards | CUDA |
| --- | --- | --- | --- |
| Ampere | 8.6 | RTX 30 | runs |
| Ada | 8.9 | RTX 40 | runs |
| Blackwell | 12.0 | RTX 50 | runs |
| Turing | 7.5 | RTX 20, GTX 16, T4, Quadro RTX | built by default and in the release binary; not yet checked against the reference on such a card, not tuned |
| Ampere (data centre) | 8.0 | A100, A30 | runs in the release binary and in a build that names 80, untested |
| any other (8.7, 9.0, 10.x, 12.1, below 7.5) | | | refused |

A device of a refused class is skipped when it is opened, and the log says why. The load fails
only when no device is left. Code for 8.6 does not run an 8.7 device. Every other GPU runs through
the [Vulkan backend](#vulkan).

<details><summary>Turing</summary>

Turing lacks some of what the kernels use: asynchronous copies, the larger tensor-core products,
and 99 KiB of shared memory per block. It has paths of its own. These were run against the
reference on Ampere and Ada cards, but not on a Turing card, and none of them is tuned
([#26](https://github.com/prometheion/ares/issues/26)).

A Turing card belongs on CUDA: a default build and the release binary have code for 7.5 and run
it there. Vulkan is no safer: its kernels for NVIDIA's layouts were removed (#42), so on a Turing
card it reads prompts and batched decode more slowly (16 rows of the 27B took 96.8 ms a pass
against 33.6 with them, measured on an RTX 4070 and an RTX 3060, not on a Turing card).
[dev/turing-profiling.md](../dev/turing-profiling.md) says what to run on a Turing card.

</details>

### Building for a class

`ARES_CUDA_ARCHS` sets the classes a build makes machine code for:

| Value | Classes |
| --- | --- |
| (default) | the tested classes and Turing, `75,86,89,120` |
| `89` | one RTX 40 card |
| `75,80,86,89,120` | the release binary's classes |

A class that is not tested can be named on purpose, and the build warns. A class below 7.5 is an
error, and so is a class the installed `nvcc` does not list.

### CUDA, HIP or Vulkan

Without `--backend` ([options.md](options.md)) the server picks:

| The machine | Backend |
| --- | --- |
| The CUDA driver reports a device of a class this build runs | CUDA |
| None of that, a build with kernels for AMD's cards, and every card is of RDNA 4 (an integrated GPU does not count) | HIP |
| Else: no CUDA driver, no CUDA device, or none of such a class | Vulkan. So a card of RDNA 4 beside one that HIP cannot run, or runs only by name, shares the work through Vulkan as before; the log names that card |
| A CUDA driver older than the build needs (CUDA 13.0, the NVIDIA 580 series) | Vulkan, with a warning that names the driver's CUDA version, the one needed and the classes a newer driver runs through CUDA (the old driver is not asked for its GPUs) |
| A CUDA driver that is there but fails (cuInit, a library that does not match the kernel module, a library `ARES_LIBCUDA` names that does not load) | the load is refused with its error; `--backend vulkan` takes Vulkan on purpose |
| A build without the CUDA toolkit (no `nvcc`) | Vulkan only; every CUDA device is refused |

The log says which backend and why. Where neither runs a GPU, the load is refused with one message:
what CUDA lacks, what Vulkan lacks, and what to install (`ares setup` says the same before it asks
anything, where no device is found). A build with kernels for AMD's cards says there too why HIP
was not taken. With `--backend` the message names that backend alone.

### AMD cards through HIP

The release binary, and a build with ROCm's compiler, have Ares's CUDA kernels for AMD's cards too,
and run them through ROCm's HIP. **Cards of RDNA 4 (RX 9000) take it by themselves** where
ROCm's runtime is there and no other kind of card is: on an RX 9070 XT four agents finished 1.5 to 1.6 times as many turns a minute as through Vulkan, with
Qwen4 35B-A3B and with a 27B ([the comparison](../dev/experiments/hip-decode.md#hip-against-vulkan-with-several-agents)).
One reply alone of the 27B is written about 16 % slower; `--backend vulkan` takes Vulkan.

**RDNA 3 and RDNA 2 are for testers** ([#514](https://github.com/prometheion/ares/issues/514)): no
such card has run it, so they run through Vulkan unless `--backend hip` (or `--devices ROCm0`) asks
for HIP. The log says how to try it. A build without ROCm's compiler runs every AMD card through
Vulkan.

| What | For HIP |
| --- | --- |
| Cards | RDNA 4 (RX 9000), RDNA 3 (RX 7000), RDNA 2 (RX 6000). An integrated GPU beside a card is left out unless `--devices` names it |
| Needs | ROCm 7 or newer (`libamdhip64.so.7`; `ARES_LIBHIP` names another), Linux's amdgpu driver, and a user who may open `/dev/kfd` |
| Several cards | exchange through the RAM; a mixture is split by layers, not by `--split tensor` |
| `--vram`, the reserve | as on CUDA, by what the amdgpu driver counts |
| With NVIDIA cards beside | one server runs CUDA or HIP, not both |

**If you have such a card, a report helps most**: `ares --self-check quick --devices ROCm0`
([self-check.md](self-check.md)) checks the kernels and a small model against the CPU, through HIP
and through Vulkan. A result that says `running` stopped at the `step` it names, which tells as
much as one that finished. The whole list of what to run, and what to send back, is in
[Testing an AMD card through HIP](../dev/hip-testing.md).

### Vulkan

| Model | On Vulkan |
| --- | --- |
| The 27B, the smaller `qwen35` models and Muse Glimmer | one device, or a range of layers on each of several (below); images with `--mmproj` (the tower runs on one device, chosen as on CUDA) |
| Flash-Next, Qwen4 35B-A3B and Mistral 5 Nano (run on one NVIDIA card) | one device, or a range of layers on each of several NVIDIA devices (on AMD's drivers one card, [below](#vram)); experts in VRAM, RAM and the SSD, and K and V beyond VRAM in RAM, as on CUDA; images with `--mmproj` (the tower runs on one device, chosen as on CUDA) |

Vulkan is for the GPUs CUDA and HIP do not run: integrated, Intel, older and (without ROCm) AMD
cards. A card that CUDA or HIP runs also works through `--backend vulkan`, with its own cost: an
NVIDIA card reads prompts and batched decode more slowly (its layouts were removed, #42), and an
RDNA 4 card finishes fewer turns with several agents, though one reply alone is written faster
([above](#amd-cards-through-hip)).

**Intel and integrated GPUs are tried on one device only**, the integrated GPU of a Core Ultra 5
235HX (Arrow Lake) with Mesa's driver: Qwen3.5-0.8B, the 27B in 2 bits and Qwen4 35B-A3B at IQ3_XXS
load there without another GPU and answer right. On that device the 27B reads its weights at
21 GB/s, where a plain read of the memory runs at 55 to 61 GB/s
([the measurements](../dev/experiments/vulkan-integrated.md)). Intel's cards and AMD's integrated
GPUs have run nothing yet; reports are welcome ([self-check.md](self-check.md)). AMD's integrated
GPUs share the pool of memory and the bound of a step, and take the kernels that AMD's cards take.

**Devices.** A load without `--devices` takes the discrete GPUs when there is one, and leaves out
an integrated GPU next to it (the one in most desktop processors), with a log line. A device that
cannot run the model is skipped and logged as on CUDA: below Vulkan 1.2, or without what the
weight kernels need (the integer dot product, 8- and 16-bit storage, subgroups of 32 or 64).

**Several cards** split a model by layers: each card holds a range of them, and the rows of a step
go from card to card. The cards may be of two vendors. A dense model takes the first card that holds
it with its context, and all cards where none does; `--split layer` asks for the split,
`--shares` names each card's share. A tensor split is refused on Vulkan. The log's line
`link 0 -> 1` says how the rows cross: two NVIDIA cards read the same host memory; for an AMD card
beside any other, or cards of two vendors, the host copies the rows between them (as fast on the
two cards here, forced there, within what two loads differ by). Only two NVIDIA cards have run it.
A mixture's experts in RAM must be memory every card reads, so on AMD's drivers a mixture runs on
one card ([below](#vram)).

**Prompts** run on the device's cooperative matrices where it has them
(`VK_KHR_cooperative_matrix`). Elsewhere they run on tiles in shared memory, which needs f16
arithmetic (`shaderFloat16`): Intel's integrated GPUs, AMD before RDNA3, older NVIDIA cards. The
matrices are used only where the load's check against the host passes (every device with them is
checked), and the line of products says what it found. Some drivers are never used for them
(AMD's own drivers before RDNA3, Adreno without matrix units). The load log's line of products says
which.

**Images.** The projector's tower runs on the Vulkan device as on CUDA. On an RTX 4070 an image
of 1024 x 1024 pixels takes 162 ms to encode against CUDA's 141 ms, and one of 2048 x 2048
pixels 1.5 s against 1.0 s ([the measurements](../dev/experiments/vulkan-image-tower.md)); a
device without cooperative matrices takes longer. With the projector's weights in RAM (the
default of `--mmproj-weights`) every new image also waits for their upload, which Vulkan does not
overlap with the pass as CUDA does (36 ms on a card with a fast link, 270 ms on a slow one):
`--mmproj-weights vram` avoids it for 0.9 GiB of VRAM.

**Lost devices.** When a driver loses a device (a crash or a reset), the error names what the
driver reports of the fault where it can (`VK_EXT_device_fault`): the address, what kind of access
it was, and the vendor's code.

### Integrated GPUs

The memory of an integrated GPU is the machine's RAM. The plan counts it once: the GPU may take what
the machine has available but for a quarter, or but for `--ram` where that is named, and what the
model leaves is for K and V in RAM and the prompt cache. `--vram` caps the GPU's part; an eighth of
the memory always stays for the engine's page-locked part. A mixture
whose experts fit has all of them there and keeps no copy in RAM. Memory a BIOS sets aside for an
AMD integrated GPU may not be used, because the machine does not count it as available; that has
not been tried.

A driver ends work that runs too long (Intel's i915 after 20 s) and loses its results without an
error. So the load measures what a step takes and reads prompts in steps of at most 5 s; the log
names their rows. A smaller `--ubatch-size` makes them shorter still, for other requests' sake.

## One card or two

Ares was tested with one card, and with two Ampere and Ada cards. A Blackwell card was tested
alone only: two cards with a Blackwell card among them (two RTX 50, or an RTX 50 beside an RTX 30
or 40) have not run, splits and placements over them included.

| Option | What it does |
| --- | --- |
| `--devices CUDA0,CUDA1` | the devices to use and their order, by name (`ares --list-devices`) or by the driver's number (`0,1`); default all, the fastest first |
| `--split single\|tensor\|layer` | one device, a slice of every block on each device, or a range of blocks on each device |
| `--shares 0.625,0.375` | each device's share of the weights under a split; for Flash-Next and Qwen4 35B-A3B only with `--split layer`, each device's share of the layers. Default by the copy rate measured at load on each device (by the memory bandwidth each device reports where one is not measured); a mixture's split by layers times a few splits at load and keeps the fastest ([options.md](options.md#where-the-model-goes)). With `--cache` a dense model keeps the shares it measured and takes them again at the next load, so that its prompt cache on the drive is found ([options.md](options.md#prompt-cache-on-the-ssd)) |

On two or more cards, at the first start and before the drafters are compared, the first load of a
mixture whose split and devices no option names tries the ways it can be spread: over all the cards
as a load chooses, a range of layers on each card, and the main card alone. It measures each way's
price of a step, keeps the fastest, and writes it to a `.cards` file in the directory `--cache`
names, else `$XDG_CACHE_HOME/ares` or `~/.cache/ares`: that is up to three loads more, once for
these settings. The ways are compared again after an update of Ares or another context, `--ram`,
`--vram`, `--parallel`, `--batch-size`, `--ubatch-size`, `--expert-prune`, projector or adapters. They
are not compared beside another loaded model, nor where some experts have no place in VRAM or RAM:
all the cards are the better way there. `--split`, `--shares`
or `--devices` names the spread itself and skips the comparison.

The defaults are in [options.md](options.md#where-the-model-goes). On Flash-Next and Qwen4
35B-A3B, `--split tensor` takes two or more devices, and how they share a layer is measured at
load; three or more devices share every layer only when asked. Only two cards have run here: three devices on every layer were tested on
the host and in the kernels, and by layers as two parts on one card. On an RTX 4070 with an RTX
3060, `--split layer` ran the 35B-A3B faster than the default: 12 to 26 % in decode and twice as
fast on an agent's next turn, 6 % slower only on a 121K prompt
([two-cards.md](../dev/experiments/two-cards.md)). The start log says what each device holds.

## The roles of the cards

The devices of a load are in an order, and the order gives their roles:

- **The main device** is the first.
  - A model on one device of several (`--split single`) goes there; the 27B goes to the first
    device that holds it.
  - Under a tensor split of a mixture (Flash-Next, Qwen4 35B-A3B), one device is the mixer. It
    holds the streams, the attention, the head and the MTP block. It is the first device
    `--devices` names when `--split tensor` is asked; otherwise the device that reads a stream
    mixer fastest, measured when the model opens.
- **A split by layers** follows the order: the first device holds the first layers and the
  embedding, the last one the output head (and a mixture's MTP block with it).

### The order

| Given | Order |
| --- | --- |
| `--devices` | as it names the devices: `--devices CUDA1,CUDA0` makes the second card the main device |
| neither | by a measurement at load, the fastest first; two cards within 5 % of each other keep the driver's order |
| `--shares` without `--devices` | the driver's order, since each share belongs to the device at its place in that order (as llama.cpp's `-ts`); name the order with `--devices` to have both |

The measurement: each device copies 64 MiB inside its own memory a few times. A step reads its
weights and its K and V at about that rate. The same measured rates give a dense model's shares
under a split where `--shares` does not; `ares setup`'s estimate measures them the same way before
a load.

The load log names the order, each device's measured rate and why:

```
device order: CUDA0 (430 GB/s), CUDA1 (330 GB/s) (the fastest by the copy rate measured at load first); CUDA0 is the main device (...
```

### A drafter on a card of its own

`--draft-device CUDA1` (`Vulkan1` on Vulkan, which an RDNA 4 card then takes too) puts a mixture's DFlash drafter (`--drafters
dflash`) on a card the model does not use (`--devices 0`): the model on the cards `--devices`
names, the drafter with its context and buffers on the other one. The model's card keeps that
room for its expert slots. The drafter makes there the drafts it makes beside the model.

The drafter makes the drafts of a step that only drafts while the model's card waits, so a slower
card makes them more slowly; the drafts of other steps cost the model's card nothing but the copy
of the step's rows. The log names the card and what the drafter took there:

```
drafter: device CUDA1 holds the DFlash drafter, 1.77 GiB of the 11.57 GiB it had room for (...)
```

Where `--devices` leaves a card of the load's backend unused (on Vulkan a discrete one) and
`--draft-device` is not given, the first load measures the drafter there and beside the model, as
part of what it measures of the drafters ([models.md](models.md#what-drafts-by-default)): within the
same limit of 8 minutes, and kept for these devices and options. The drafter goes to that card only
where that is surely faster. Other work on the machine during this first load can hide a gain; a
place that is not told apart is measured again after the next start of the server. A model too slow
to be measured, such as one whose experts mostly come from the drive, keeps the drafter beside it.
`--draft-device CUDA1` or `--draft-device head` chooses by hand, without a measurement. Where the
drafter's card has lost the room since (another program took it), the load puts the drafter beside
the model, and the model is served. With the
model on an RTX 4070 and the drafter on an RTX 3060, the 35B decoded 25 to 36 % faster and
Flash-Next 28 %: the 4070 kept 1.3 and 1.5 GiB more for experts. On Vulkan, with the same two cards,
Flash-Next's drafter on the 3060 had the drafts accepted that it had beside the model (44 of 57 in
both places), and its step that only drafts took 127 ms there against 55 ms beside the model.

The card must be of the model's backend, and the drafter the DFlash drafter alone: the MTP block does
not go there, and a DFlash drafter that drafts together with it stays beside the model. A model that
drafts with its MTP block by default (Flash-Next, the 35B) drafts with its DFlash drafter alone where
`--draft-device` names a card. Not built yet: the MTP block there, the 27B, and a card the model uses
too. A mixture split by layers keeps its drafter on the card with the output head and refuses a card
of its own. On Vulkan a card that two drivers list (RADV and AMDVLK) is one card under two names: with
the model on one, the other is not a card of the drafter's own.

### Device names

`ares --list-devices` prints the devices with the names `--devices` takes. The names are
llama.cpp's, so a `--devices` list copied from a llama.cpp command line picks the same cards:
- `CUDAn` is CUDA's device `n`.
- `VulkanN` counts the discrete and integrated GPUs that llama.cpp's Vulkan backend lists. Where
  two drivers expose one GPU, it is one device: RADV before AMDVLK, NVIDIA's driver before NVK.
- A Vulkan device that llama.cpp leaves out has no name. The list says why, and `--devices` takes
  it by the loader's number with `--backend vulkan`.

## VRAM

A load plans what it takes of each device against what the device has free then, less what the
engine leaves there. The start log says for every device what a plan may take and why.

| What is left | When | How much |
| --- | --- | --- |
| A cap | `--vram 10G`, or `--vram 0:10G,1:11G` for each device | The engine holds no more than this on the device, everything the driver counts for it there (what `nvidia-smi` shows for the process; on Vulkan, [who counts](#a-cap-on-vulkan)). |
| A reserve for a display | The device drives a display: NVML says a display is active on it, or Linux's DRM lists a connected display of the card | A sixteenth of the device's memory, or 32 frames of its displays (4 bytes a pixel of their preferred modes), whichever is more: about 750 MiB on a 12 GiB card with a 1080p display, about 1 GiB on an 8 GiB card with a 4K display. |
| A reserve for other programs | Other processes hold memory on the device when a model loads | As much as they hold, at most a sixteenth of the device. |

- Without a cap, on a device that drives no display and that nothing else uses, only 256 MiB for
  the driver is held back, beside the engine's own buffers.
- A cap replaces the reserve on its device: what is left is the operator's choice.
- Without NVML (`libnvidia-ml.so.1`, which comes with the driver) a cap on a CUDA device is
  refused, and only DRM tells of a display. On AMD cards through HIP the amdgpu driver's files
  take its place.
- A Vulkan device keeps no reserve: use a cap to leave room for other programs.

### A cap on Vulkan

Vulkan has no count of a process that means the same on every driver. The engine takes the largest
of those there are, and the log's line of the device says whose it goes by:

| Card | Counted by | Covers |
| --- | --- | --- |
| NVIDIA, with `libnvidia-ml.so.1` | NVML | everything, as on CUDA: what `nvidia-smi` shows |
| AMD on Linux | the kernel (`amdgpu`), and the driver's own count | every buffer of the process, the driver's own included; not the kernel's small tables. `amdgpu_top` shows the process's VRAM |
| Intel on Linux | the kernel (`xe`, `i915`), and the driver's count | the buffers of the process |
| any other, or a container that hides the process from those | the driver's count (`VK_EXT_memory_budget`) | what the driver says it allocated for the process; its own memory may come on top (170 to 195 MiB on the NVIDIA cards here) |

The plan leaves 256 MiB of the cap for what the driver takes after the plan was made. On the RTX
4070 and the RTX 3060 no measured load went past its cap by `nvidia-smi`, from the load to the last
reply ([the measurements](../dev/experiments/vulkan-cards.md#the-cap---vram)). Among them were the
27B's first load, which compares its drafters, the 27B with its image tower, two models under one
cap, and Qwen4 35B-A3B. The closest came within 216 MiB of its cap. AMD and Intel cards have not run it.

<details><summary>Where the memory went on Vulkan</summary>

The log says:
- the device's memory heaps and types, when it opens;
- after the load, what its driver counts per heap, and on Linux what the kernel counts per region
  of the card (`vram`, `gtt` on AMD).

A driver may put memory the engine allocated for the card in system memory. RADV does when the
card has no room at that instant. Every step then reads it over the bus, and decode is many times
slower. The log warns of it by name ("lives elsewhere").

`RUST_LOG=info,ares_server::load::placement=debug` adds a line for every large allocation: its
size, memory type, heap, and where the kernel put it.

Where it still happens on an AMD card, `RADV_PERFTEST=nogttspill` makes RADV ask the kernel for
video memory only. The kernel then moves other memory out of the card to make room. Where even
that is not enough, it still places the buffer in system memory, and the log says so.

</details>

AMD's Vulkan drivers (RADV, AMDVLK and AMD's own) cannot read the engine's host memory in place:
every submission would make amdgpu look up each page of it again, and a step with the RAM tier
imported took 24 s on an RX 9070 XT. Ares tells these drivers apart by their id and gives the
RAM tier of experts and the K and V beyond the card's memory memory that the driver allocates
instead (the log has a line `device N: host memory: the driver's own memory, in pieces` for
each card that does). `--ram` is the same
limit, the tier still grows and shrinks with the machine, and loading is as fast. The memory is
expected not to be part of the process's resident memory then, so `top` may show less than `--ram`
for the process.
Reads into the tier go through a buffer for it, which costs a copy that the log names once. A
mixture (every model with experts, as the Qwen4 35B-A3B) keeps a RAM tier, and the cards cannot
read each other's driver memory, so on AMD's drivers it runs on one card: with no `--split` and no
`--devices` the load takes the main card by itself and says so in the log; `--split single` or
`--devices` with one card ask for it, and `--devices` with several cards, or a split over them,
are refused at the load by name.

A Vulkan driver names the largest buffer it makes (`maxBufferSize`: 4 GiB on AMD's RADV and
Intel's ANV). The engine keeps every buffer under it: the weights, the K and V, and a mixture's
expert slots, which then lie in several buffers (the log says how many). A context whose K and V
would pass it is refused by name.

## Peer access between cards

At load the log names every link between two devices: `peer access` or `no peer access`.

| Links | Data between devices |
| --- | --- |
| peer access on every pair | goes directly from device to device |
| no peer access | goes through page-locked host memory, which is slower for a tensor split; Flash-Next then takes a range of layers on each device by default instead of both devices on every layer, and `--split tensor` puts both on every layer through host memory |
| peer access on some pairs (three cards, two of which reach each other) | a split by layers hands its rows over directly between those two and through host memory elsewhere; a tensor split goes through host memory |

Peer access between consumer cards needs a driver build that allows it: its library and its
kernel modules. `ARES_LIBCUDA=<path>` loads such a library in place of the system's
`libcuda.so.1`. The log names the library it loaded.

## RAM

`--ram` is one upper limit for all page-locked host memory of the engine, for all loaded models
together. The default is all the machine has, or the memory limit of the container or systemd
scope the server runs in (cgroup `memory.max`) where that is lower.

| Part | What it holds |
| --- | --- |
| What the engine needs to run | step buffers, the token embedding table (27B), the image tower's weights, the checkpoint places that are always kept, and with `--cache` the pages on their way to the SSD. It is taken first; a limit below it is refused with every share named. |
| The tier of experts | Flash-Next, Qwen4 35B-A3B and Mistral 5 Nano: the experts that have no slot in VRAM. It takes the rest, and gives memory up for the K and V of a long context beyond VRAM. |
| The prompt cache in RAM | K and V that left the devices, and checkpoints of recurrent state. It takes what the tier leaves. A conversation also takes the room of experts where its next turn is spared more time than reading them from the SSD costs, by what the engine measures while it runs: most conversations of the last minutes without `--cache`, few with it, since they come back from the SSD. |

The checkpoint places that are always kept are one for each request that can run at once
(`--parallel`) and two more, so that every agent's next turn finds where its conversation goes on; with
`--cache` they are three, since the others come back from the SSD. It is taken from the experts in RAM; a
lower `--parallel` gives it back.

| Model | A place | At `--parallel 4` | With `--cache` |
| --- | ---: | ---: | ---: |
| Flash-Next | 113 MiB | 676 MiB | 338 MiB |
| Qwen4 35B-A3B | 63 MiB | 379 MiB | 189 MiB |
| Mistral 5 Nano | 30 MiB | 181 MiB | 91 MiB |
| Qwen3.8-27B | 150 MiB | 900 MiB | 450 MiB |

Below the limit, the engine holds what the machine has available less a small headroom. When
other programs need memory, it gives memory back between steps, the prompt cache first, and takes
it again when it is free.

### On Vulkan the driver sets a second limit

Memory that a Vulkan device reads lies in a heap of the driver's, which is smaller than the RAM.
The engine page-locks no more than that heap less a rest, whatever `--ram` says; the load's log
names the heap and what may be locked. CUDA has no such heap.

| Driver | The heap | What the engine page-locks of it |
| --- | --- | --- |
| NVIDIA's own | three quarters of the RAM | all but 512 MiB |
| AMD's on Linux (RADV, AMDVLK) | half of the RAM | three quarters of the heap |
| others | the driver's | three quarters of the heap |

K and V beyond VRAM, the prompt cache and the step buffers must fit there, and a dense model's RAM
ends there. **A mixture's experts go on past it, in ordinary RAM**, up to `--ram` and what the
machine has: the CPU computes them as it computes the others, and one that goes to the card is
copied once more on its way. The load's log says how many lie there (`... the devices do not
reach`).

The server locks that RAM, so that the system does not write it to swap, where it is allowed to.
Most systems allow a program 8 MiB; the log then warns, and warns again if experts do go to swap.
To allow it: `LimitMEMLOCK=infinity` in the systemd unit, `--ulimit memlock=-1` for a container, or
`ulimit -l unlimited` in the shell. In an unprivileged LXC container the host has to allow it.
Without swap there is nothing to do.

**On AMD under Linux the heap can be made larger**, which keeps more of the experts and of a long
context where the card reads them. The heap (the kernel calls it GTT) takes its size from the
kernel's limit of memory for GPUs, half of the RAM unless `ttm.pages_limit` says otherwise, in
pages of 4 KiB. For 48 GiB, 48 x 262144 pages, add this to the kernel's command line and restart:

```
ttm.pages_limit=12582912
```

Leave the system some GiB: memory the card uses cannot be taken back in a hurry. The older
`amdgpu.gttsize` (in MiB) still works but is
[deprecated](https://docs.kernel.org/gpu/amdgpu/module-parameters.html), and the driver's log
asks for `ttm.pages_limit` instead. Ares has not been run with either.

### Several models

With a preset file (`--models-preset`) several models can be loaded at once. How to write the
file: [options.md](options.md#several-models-at-once).

- A model whose section names its `ram` books that part of the server's limit whole.
- Models that name none share what those parts leave:
  - each takes for sure what it needs to run;
  - the tiers of experts and the prompt caches of all of them divide the rest, never more together
    than what the parts leave, whatever was loaded first. A load beside them can pass it for the
    moment the others' tiers take to give back, between their steps.
- Two mixtures of experts divide their tiers, in RAM and in VRAM, as one pool:
  - each keeps its hot set: the fewest experts per layer that take half of the layer's use;
  - the rest goes by how much each has run lately.
- A mixture loaded beside another is planned against what the other holds: the loaded one's tiers
  first give up what they hold on the new one's cards above their hot set.

## What fits: Qwen4 35B-A3B

Every quant has 256 experts a layer over 40 layers. The plan puts as many as VRAM holds into
slots and the rest into the RAM tier. What neither holds is read from the file while the model
runs.

These are the code's values for the server's default context (Qwen4 35B-A3B takes 262 144 tokens
unless `--context` names another; Muse Glimmer 1.5 30B takes 262 144 too) and `--ram` at three
quarters of the machine's RAM as `ares setup` and the self-check count (`ares --self-check` says it
for the machine at hand):

| Machine | All in VRAM and RAM up to | Recommended |
| --- | --- | --- |
| one 12 GiB card, 16 GiB of RAM | `UD-Q3_K_XL` | `UD-IQ4_XS` |
| one 12 GiB card, 31 GiB of RAM | `UD-Q6_K_XL` | `UD-Q6_K_XL` |
| two 12 GiB cards, 31 GiB of RAM | `UD-Q8_K_XL` | `UD-Q8_K_XL` |
| one 16 GiB card, 62 GiB of RAM | `UD-Q8_K_XL` | `UD-Q8_K_XL` |

These hold for the default context: with another `--context`, fewer experts may be held.

What UD-Q4_K_XL held on one and on two 12 GiB cards is in
[models.md](models.md#what-was-run).

## SSD

| Use | How |
| --- | --- |
| Model weights | read with io_uring, with direct I/O where the file system allows it (else through the page cache) |
| Experts of a mixture | the experts that neither VRAM nor RAM holds are read from the model file while the model runs; a model larger than RAM runs this way |
| Models by name | kept in `--models-dir`: 6 to 51 GiB for the 27B, 62 to 330 GiB for Flash-Next, 20 to 105 GiB for Qwen4 35B-A3B and 25 to 54 GiB for Mistral 5 Nano; the free space is checked before a download, with 1 GiB to spare |
| The n-gram table of Flash-Next and Qwen4 35B-A3B | read row by row from the model file as tokens need them, through a cache of 16 MiB; it never takes VRAM, and RAM only as the system's page cache keeps it |
| Copies of the model on other drives | `--model-copy <DIR>[,<DIR>]`, for a mixture, a directory on each further drive: Ares copies what it reads while it serves there itself, and the experts and the rows of the n-gram table come from all of them ([below](#a-model-on-several-drives)) |
| Prompt cache | `--cache <DIR>` keeps computed state on the SSD with direct I/O, at most `--cache-size` (default `32G`), so a conversation resumes after an unload and a restart; segments are preallocated, on btrfs without copy on write, and `--cache-write-budget` caps what it writes in a day |

The 35B's n-gram table is the second part of every quant:

| Quants | n-gram table |
| --- | --- |
| `UD-IQ1_S` to `UD-Q4_K_XL` | 10.7 GiB in IQ4_NL |
| `UD-Q5_K_*` | 14.3 GiB in Q5_1 |
| `UD-Q6_K` and up | 20.3 GiB in Q8_0 |
| `BF16` | 38.1 GiB in BF16 |

`--ngram-table` reads another of these in place of the quant's own, and the quant's own file need
not be there. The table takes no VRAM and no RAM beyond its row cache of 16 MiB in any type: a row
(128 values, 72 bytes in IQ4_NL, 136 in Q8_0, 256 in BF16) is read from the file as a token needs it.

### A model on several drives

It pays where a mixture reads many experts from the drive while it runs: the log line `reads of the
model file` counts many GiB, and `ares_expert_wait_file_microseconds_total` in `/metrics` grows.
Where VRAM and RAM hold every expert it changes nothing, and a dense model refuses it. RAM for the
experts helps more than another drive, where there is some to give.

Make a directory on each further drive and name them, with commas between:

```sh
ares --model /fast/Nano/model-00001-of-00002.gguf --model-copy /ssd2/ares,/ssd3/ares --ram 8G
```

Ares copies there what the model reads while it runs, in the background, and reads each part of it
from there as soon as it is there. The next load finds it.

- **What:** the experts and the n-gram table, whole. The other weights stay where they are. The log
  says how much that is, and how far it is; `ares_model_copy_ready_bytes` in `/metrics` too.
- **When:** once the model serves, so the load does not wait for it. The experts that neither VRAM nor
  RAM holds come first, those used most before the others, and the n-gram table last. While the model
  works, the copying takes a quarter of the time of the model's drive at most. It does not see what
  else uses the drives: another model, or the prompt cache of `--cache`.
- **How long:** mostly as long as the new drive writes. The 45 GiB of Mistral 5 Nano took 6 minutes to a
  TLC drive while four agents ran for half of them, and some 20 minutes to a QLC drive that was 80 %
  full.
- **Meanwhile** a model that waits for its drive gets faster as the copy grows, sooner where the new
  drive writes fast. A model that hardly reads its drive finishes up to 6 % fewer turns until the copy
  is done, and a cold prompt takes up to 10 % longer.
- **Files:** `<the model's file>.ares-copy` and `<the model's file>.ares-copy.record`. The copy has
  the size of the model's file but takes the room of what is in it (`du` says it). To have the room
  back, stop the server and delete both. Ares removes or overwrites nothing else there. A model that you
  rename or delete leaves its copy behind: delete it yourself.
- **Checked:** each piece is read back from the drive and compared before it is used, with a checksum
  that the record keeps. After a crash, or when something else wrote to the copy while no server used
  it, the next load compares all of it first, in the background. A model file that changed (its size,
  its time, its header, or one of 64 samples of its data) makes the copy void, and it is made anew;
  the log says why.
- **Filesystem:** one with sparse files (btrfs, ext4, xfs). exFAT and FAT have none, and a
  directory there gets no copy.
- **Room:** a twentieth of the drive, and 10 GiB at least, stays free. Where not everything fits, Ares
  copies what does, the most used first, and says so. A full drive ends the copying, not the server.
- **One directory for several models** is fine if their files have different names. One server at a
  time uses a copy.

You can also copy the model's files there yourself, under their names, before the start: then they
are used from the first read on, for the load too, and Ares writes nothing for them.

Measured with Mistral 5 Nano UD-Q4_K_XL and a complete copy at `--ram 8G` on an RTX 4070 and an RTX 3060, from one NVMe drive and from two of
1.2 GB/s each: four agents finish 4.0 turns a minute instead of 2.5, a cold prompt of 14K tokens is answered after 14.5 s
instead of 23.5, and the load takes 28 s instead of 42.

- The drives may be of any speed: each read goes to the drive that will have it first, so a slower
  one takes what it can and does not hold up the faster. After a pause a slower drive is tried with
  one read.
- A file you copied that is not the same as the model's is refused, by its size, its header and
  samples of its data. Compare the whole files once yourself (`cmp`) after copying.
- A drive that returns errors while the model serves is left out with a warning, and the model goes
  on from the others. A drive that stops answering without an error is not: a step that waits for it
  gives up after 30 s and ends the running replies.
- Name a directory inside the mount (`/ssd2/ares`), not the mount point (`/ssd2`). When the drive is not
  mounted, the directory is not there and the load refuses it. The mount point is still there, and
  Ares would copy to the drive under it, mostly the system's. Take a drive that is gone out of
  `--model-copy` before the next load.
- Do not write to a copy while the model is loaded: its new bytes would be read among the old.
  Unload first, or write a new file and rename it.
- The experts that a load puts into RAM and VRAM come from all of the drives too.
- `ares_drive_read_bytes_total{drive="nvme1n1",reads="experts"}` and its neighbours in `/metrics`
  say what each drive gave and how long its reads took; `--step-profile` says it for each step.

| | Copies (`--model-copy`) | A RAID 0 of the drives |
| --- | --- | --- |
| Drives of different speed | each gives what it can | every drive runs at the pace of the slowest |
| Drives of the same speed | as fast as the RAID | the better way: nothing is stored twice |
| Room | the experts and the n-gram table once on each further drive | the model once over all |
| Setting it up | name a directory, nothing else changes | the drives are made anew and lose what they hold |
| A drive fails with errors | the model goes on | everything on the RAID is lost |

Ares sees a RAID as one drive. Two partitions of a disk are one drive as well: a copy there is left
out. Two LVM or LUKS volumes on one disk are not recognised as one: a copy there brings nothing.

## CPU

The CPU computes experts of a mixture that are missing on the card, from their bytes in RAM.
It uses AVX2 and AVX-VNNI kernels, picked at run time, and portable code on older CPUs.
