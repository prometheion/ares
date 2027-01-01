# Devices

`ares-cuda` binds the driver API (`libcuda.so.1`) at run time: the CUDA toolkit is needed to
build the kernels, not to run them. `build.rs` compiles the kernels into fat binaries embedded
in the binary, one per module, with machine code for the tested GPU classes and nothing else.

- `devices()` and `peer_access()` describe the hardware without opening it.
- `Device` holds the primary context; `DeviceBuffer`, `PinnedBuffer` and `HostRegistration`
  (page-locking a mapped model file in place) own memory.
- `Stream` and `Event` order work on and between devices.
- `Kernels` gives one typed launch per kernel ([Kernels](kernels.md)).

The Vulkan side is in [Vulkan](vulkan.md).

## GPU classes

CUDA runs only on tested classes. Every other GPU runs through the Vulkan backend.

| Class | Compute capability | Cards | CUDA |
| --- | --- | --- | --- |
| Ampere | 8.6 | RTX 30 | built and opened |
| Ada | 8.9 | RTX 40 | built and opened |
| Blackwell | 12.0 | RTX 50 (tested on an RTX 5060 Ti, #25) | built and opened |
| Turing | 7.5 | RTX 20, GTX 16 | built and opened; the GPU suite has not run on such a card (#26) |
| Ampere (data centre) | 8.0 | A100, A30 | built only when `ARES_CUDA_ARCHS` names 80, as the release binary's does (`75,80,86,89,120`, [releases.md](../releases.md)); untested |
| anything else | | | Vulkan |

- **A build** has machine code for its classes only and no PTX, so no other GPU compiles the
  kernels on first load and runs code nobody ran. The default classes are `DEFAULT` in
  `crates/cuda/build.rs`, the tested ones `TESTED`; the classes a build has are `ares_cuda::BUILT_CLASSES`.
- **`ARES_CUDA_ARCHS`** (for example `89`, or `80`) builds other classes on purpose. The build
  warns about each untested class it names. A class below 7.5 (no `ldmatrix`, no tensor-core product of
  16 rows) or one the toolkit does not list is a build error.
- **`Device::open`** runs a device only if its capability is one of the build's exactly
  (`DeviceInfo::check_class`). That refuses an 8.7 Jetson Orin too, which could run the 8.6
  code but was never tested. The refusal names the device, its capability and the build's
  classes, and says other GPUs run through Vulkan.
- **The server's device choice** (`--devices`, or every device the driver reports) skips such a
  device with a log line while another remains, and refuses when none does.
- **The driver's version** is read first when the library is loaded, before the other symbols
  are bound: a driver older than `ares_cuda::DRIVER_NEEDED` (the major version of the toolkit
  that built the kernels, 13 at least; machine code of 13.x runs on every 13.x driver) is
  `Error::DriverTooOld`, which names both versions, and the server's default choice takes
  Vulkan with a warning that names the classes a newer driver runs through CUDA. The old driver
  is not asked for its devices, so the warning promises nothing for them; a build without
  kernels takes Vulkan without one.
- Every built class is Turing or newer, so every device that opens has the tensor-core kernels
  (prefill, attention, many-row experts, the image tower). There is no path without them.

### Turing

Where the kernels use what Turing lacks of Ampere, the sm_75 build takes a path behind
`ARES_TURING` (`kernels/turing.cuh`); the other classes keep their code byte for byte. What to
run on a Turing card and how to profile it: [turing-profiling.md](../turing-profiling.md).

| Ampere feature | Turing path |
| --- | --- |
| `cp.async` | a load into registers and a store to shared memory; the async groups' waits have nothing left |
| f16 `mma` m16n8k16 | two m16n8k8 |
| int8 `mma` m16n8k16, m16n8k32 | two and four m8n8k16, over the same fragment registers (from llama.cpp's `mma.cuh`) |
| TF32 products of the chunked delta rule | f32 on the cores, operands unrounded |
| `mbarrier` ring | a word of shared memory per barrier, fenced atomic arrivals, a spin on the phase's parity |
| `__reduce_add_sync` | a shuffle sum |

- **Arithmetic.** The int8 sums are exact either way. f32 accumulation rounds once more between
  the two halves of K; f16 accumulation rounds to f16 between them, which the weight kernels
  flush to f32 as before.
- **Shared memory.** Turing gives a block 64 KiB (99 KiB elsewhere), and the host decides by the
  device's limit. The large shape of the f16 weight kernels is left out (its rows go to the
  medium one).
- **Attention at a head size of 256** takes the layouts of `AttnShape::layout`: chunks of 16
  cells in the two smallest decode shapes, 64 vectors in the prompt kernel, no integer prompt
  kernel. Decode48 and Wide64 do not run: the planner cuts their items into items of Decode16
  (`PlanConfig::held_vecs`). Plans of device-made lists put one row in an item, which the held
  shapes take up to 16 query heads a KV head (Qwen4-35B-A3B has 8, Flash-Next 12). A model with
  more at a head size of 256 is refused when its attention opens (`AttentionKernels::check`,
  `PlanConfig::unheld`), naming the shape and the device.
- The chunked delta rule stays off by default, as on every class it was not timed on.
- **A test build**, `ARES_CUDA_TURING_PATHS=1`, compiles every class with the Turing paths and
  holds the device to 64 KiB (`ares_cuda::TURING_PATHS`), so the paths run against the
  reference on the cards a developer has. The load log names the Turing paths.

## Several devices

A model is spread over devices in two ways, per model and per part of a model.

| | Tensor split | Layer split |
| --- | --- | --- |
| What a device holds | a slice of every layer (FFN rows, attention heads, experts) | a contiguous range of layers |
| What crosses | partial results, summed twice per layer (96 to 130 sums per token) | activations, once per boundary |
| Good for | one generating sequence, which is bound by reading the weights | prompts and many sequences: with independent work in flight the devices form a pipeline; the only sensible split over a slow link or very unequal cards |

The split planner decides from measurements (each device's bandwidth, the link, the VRAM
ledgers), and the two can be mixed. Multi-GPU costs VRAM only for the exchange buffers: one
process, one driver context per device, no framework runtime or communication library, no graph
per batch shape, no K/V reserved per device beyond the page pool. A sum needs one receive buffer
per device; a lane a ring of a few parcels.

**The mesh.** `Mesh::sum_f32` enqueues the sum of the devices' partials. A `Lane` is a one-way
path with a ring of slots on the receiver: `send_f32` writes a parcel and lets the sender go on,
`receive` makes the receiver's stream wait for it, `release` frees the slot. The sender is held
back, on the device, only when it is a whole ring ahead. The host does not wait.

### Routes

| Route | How | When |
| --- | --- | --- |
| Peer | directly between devices | the driver reports peer access: an NVLink bridge, cards and drivers that allow peer-to-peer over PCIe, or consumer cards with patched NVIDIA kernel modules and the matching driver library (`ARES_LIBCUDA=<path>/libcuda.so.1`) |
| Host | through a page-locked buffer | otherwise |

Nothing in the engine is specific to the patched driver, but it is the only peer access the
development machine has: NVLink and unpatched peer-to-peer are untested.

- **One rule** (`ares_cuda::Route::between`): the peer route when every pair has peer access
  both ways, else the host route. The sums and slots of the dense pipeline's tensor split take
  it.
- **A route per pair** (`Route::pair`): the lanes a split by layers hands over on (on Vulkan too:
  the runtime makes a mesh for each pair of neighbours), and each worker of the mixture's exchange
  with its mixer take their own pair's route.
  Three cards of which two reach each other directly use that link.
- **Every route gives every device the bitwise same f32 sum:** each adds the partials in device
  order, `((p0 + p1) + p2) + ...`, its own in its place.
- **On the peer route** sums of up to 131 072 values use the push kernel of Piggidragon's
  llama.cpp fork. Each device's kernel writes its partial and a token straight into every other
  device's memory, waits for the others' tokens in its own, and adds; no copy, no event. With the
  patched driver a kernel can write to a peer's memory but reads from it return garbage, so data
  is pushed, never pulled. Larger sums go to the copy engine, which leaves the processors free.
- **The push takes any number of devices** with peer access between every two
  (`kernels/push_peer.cuh`): a receive region and a group of flags per other device, and a
  table on the device of where it writes on each. Two devices take unrolled kernels
  (`ares_sum_peer2_f32`, `ares_merge_push2`). More than two are tested with a mesh that holds
  one card twice (`tests/mesh_merge.rs`); their speed is not measured.

Not built on CUDA: the sums and slots of the dense pipeline's tensor split per pair, the kind
of link in the start-up report, and a probe of whether kernels can read peer
memory (real peer-to-peer would allow pulling).

<details>
<summary>The link, measured (RTX 4070 on PCIe x16, RTX 3060 on PCIe 3.0 x4, <code>examples/linkbench</code>, 2026-11-09)</summary>

| | Host route | Peer route |
| --- | ---: | ---: |
| Copy of 40 KiB, 4070 to 3060 / back | 26 / 37 us | 12 / 22 us |
| Copy of 64 MiB | 2.6 GB/s | 3.3 GB/s |
| Sum of 2 560 values across both, chained | 31 us | 8 us |
| Sum of 10 240 values | 47 us | 18 us |
| Sum of 40 960 values | 121 us | 60 us |
| Sum of 163 840 values | 420 us | 264 us |

</details>

### The mixture's exchange

With every device on every layer, a mixture has one mixer and any number of workers. Its
kernels write straight into the other device's memory and set flags there; the other device's
kernels wait for the flags.

- The mixer's fused read pushes the mixed input to every worker that takes part, from a list of
  departures per layer in the mixer's memory (`ares_cuda::Departures`).
- `swap` sends a worker's partial output into its own region of the mixer's exchange buffer;
  `route_split` gives each worker the record of the experts it owns (owner byte `k + 1` for
  worker `k`).
- The mixer's write before a read waits for every worker's region and adds their partials in
  worker order (`ares_cuda::Arrivals`), so every run gives the same bits. With one worker the
  launches and bits are those of two devices.
- **Without peer access** each receiving part has a *mailbox* (`mixture/part/mailbox.rs`):
  page-locked host memory mapped for every device, laid out like the part's ports. The sending
  kernels write there, unchanged but for the address. The receiving part enqueues a relay
  (`Q4Kernels::relay`) right before every kernel that waits: it waits for the mailbox's flags,
  copies the data to the port and sets the port's flags. The same values cross, so the bits are
  the peer route's. A worker sends before its relay waits, since the mixer needs what it sent
  first. A host that lets go of waiting kernels (`Flow`'s exit) writes the mailbox's flags too.
- **Each pair takes its own route** (`TensorPlan::routes`, from `Route::pair` of the worker and
  the mixer). A worker on the host route opens a mailbox and is sent to there; one on the peer
  route is written directly. The mixer opens a mailbox when any worker is on the host route,
  and its relays carry only the regions those workers write (`part/regions.rs` `relayed`): a
  peer worker writes its region of the exchange buffer itself. The bits are those of one route
  for all.
- **Two parts of one card do not share every layer** (`placement::card_named_twice`): the
  mixer's read holds the card's multiprocessors while it waits for the flags of the other part,
  whose kernels wait behind it, so both wait for ever. A load names every device once; the GPU
  tests that run three devices on two cards (`ARES_TEST_DEVICES=0,1,0`) place them by layers
  (the trial refuses the choices that share every layer, and asking for one is refused). Three
  devices on every layer are tested on the host (`part/regions.rs`, `placement.rs`) and in the
  kernels that take three peers on one card (`ares-cuda` `tests/q4.rs`, `tests/mesh_merge.rs`).

Flash-Next IQ2_XS on both cards on every layer, `--ram 8`: decode at 1000 cells 19.1 and 19.9 ms
a step with peer access, 20.6 and 21.0 ms through host memory; a prompt of 512 tokens in steps
of 8 rows the same within 0.5 % ([experiments/pipelines.md](../experiments/pipelines.md)).

## Qwen3.8-27B on the two cards

**The tensor split.** Each card holds a share of every matrix, and the cards add their partials
twice per block. The first version read prompts at half the fork's rate (554 tokens/s): 128 sums
per step, rows x 5120 `f32` values each way over the 3060's PCIe 3.0 x4, nothing overlapped.
Now:

- **One kernel per half block** does the sum, the add to the residual, the next norm and its
  8-bit quantization (four launches before).
- **Partials travel as `f16`**, each row with a power-of-two factor so no finite value
  overflows. Every card adds the same rounded values in the same order, so all hold the same
  residual bit for bit. With exact products they travel as `f32`.
- **A step of more than 256 rows is cut into two groups** of up to 512 rows; one group's partials travel while the
  next computes (at 0.7 / 0.3, from 964 to 1464 tokens/s).
- **Few rows** (a decode step) are pushed inside the merge kernel and need no order from the
  host.

Prompts are bound by the tensor cores (76 to 79 % of each card's time at 0.7 / 0.3); the link
carries 1.9 of about 3.3 GB/s. Without peer access prompts are as fast (1213 and 1461 tokens/s)
and a decode step takes 26.8 ms.

**The shares** (`--shares`). One share serves both kinds of step: 0.625 costs prompts 17 %, 0.7
costs decode 6 %. Without `--shares` the dense pipeline shares by the copy rate each device
measured at load (`load/devices.rs` `copy_rate`, the rate the roles are ordered by), or by the
reported bandwidth where a device has none; `ares setup` measures the same rates
(`load::native_rates`). That rate is of copies inside a card's memory, which bounds decode; the
tensor cores that bound prompts are not measured.

<details>
<summary>The merge's bits (#108, measured 2026-11-29)</summary>

f16 stays ([merge-bits.md](../experiments/merge-bits.md)). Against `f32` merges its loss is
about that of the fast products against the exact ones (within the corpus's noise on short
texts, 1.1 to 1.2 times on a prompt of 33k tokens), and it saves 3.5 ms of an 8-row step and a
fifth of a prompt's time. A byte a value with a scale per block of 32 (as Q8_0) would save
another 1.1 ms of 8 rows, 2.4 ms of 16 and 4 % of a prompt, and was 0.3 ms slower at one row, at
2.6 to 13 times that loss in KL and flips that are not near ties. fp8 e4m3 costs more still; bf16
has f16's bytes with fewer bits. Those three were measured on `exp/merge-bits` (2026be92) and are
not in the kernels. The test option `Options::wire` (`qwen35_run --wire`) runs f16 or f32.

</details>

<details>
<summary>A step, and the error against the reference</summary>

A decode step without drafts is 24.8 ms, of which the weight products are 21 (the floor the two
cards' bandwidth sets for a pass over all weights is 22.0 ms). With the model's drafts a step is
34.1 ms for 2.5 to 2.7 tokens: the MTP block's chain about 4 ms (1.46 ms a draft token), the
sampler 0.06 ms on the 4070 and 0.28 ms on the 3060, the host 0.02 ms. At 32000 tokens of
context a step without drafts was 28.2 ms.

On Qwen3.5-0.8B on one card the most likely token is the reference's in 725 of 725 prompt rows
with exact products and 715 of 725 with 8-bit activations (the widest margin missed 0.106
logits); 40 greedy tokens are equal but at one near tie in German. llama.cpp agrees with the
reference in 704 of 725 rows.

The weights load in about 4 s from a cached file. The recurrent state takes 150 MiB per sequence
over both cards, K and V 33 MiB per 1000 tokens.

</details>

### The token embedding of `qwen35`

The embedding table (`token_embd`, 248 320 rows of 5120 values in the file's type: 313 MiB in the
27B's IQ2_XXS file, 521 MiB in its UD-Q4_K_S file, whose table is Q3_K) does not lie on the
device. A step needs only its tokens' rows, a few kilobytes each, and the gather decodes them
wherever they lie (`kernels/layer_embed.cuh`, all 28 weight types; `blocks/rows.rs`).

| Rows of | Come from |
| --- | --- |
| a step's tokens | page-locked host memory of the device that embeds, booked as required memory of the RAM limit (`Model::pinned_ram`). A step copies its rows into a page-locked stage and uploads them in one copy right after the record; no event, no wait. A prompt step of 512 rows uploads 1.1 MiB of the UD-Q4_K_S table. |
| the draft chain | the device that holds the MTP block, which picks and embeds tokens before the host knows them. It keeps the rows of every token the chain can pick, the draft head's: with a draft vocabulary those tokens ascending (the list that orders the head, so the gather finds a row by binary search), without one the first rows of the head on the device (the whole table when it holds the whole head; the host then stages nothing). The newest token of a chain is staged with the MTP block's records. A mixture's MTP block keeps them in page-locked RAM mapped for the device, a row a link over the bus ([Flash-Next](flash-next.md)). |
| a tied head (no `output.weight`) | the head itself: its rows are laid out as the head's, in the layout that measures faster, and the embedding adds nothing. With a draft block on its device the head is one matrix in the file's layout, and the draft head's rows, its first rows, are the rows the gather keeps. |

A device without an MTP block keeps no row, and a layer split does not count the table in the
first device's share.

**The table and `--ram`.** The default limit always holds the table. A `--ram` below what the
engine needs is refused, naming every share and the sum in bytes (`plan::too_little_ram`; the 0.8B
test file: "--ram 4.0 MiB is less than the 199.5 MiB the engine needs to run (209235952 bytes):
212.0 KiB for its step buffers, 199.3 MiB for the token embedding table and the rows of a step,
which lie in page-locked RAM and not on a device"). The table does not go back to a device when
the limit is small: VRAM bounds the context, and `--ram` is set low for other reasons (to switch
checkpoints off, for one), so a limit that moved the table would take context without being
asked. An operator with little RAM and much VRAM must give the table its RAM (0.2 to 0.5 GiB for
the files above). A choice of the device is not built; the gather already reads a whole table on
the device, so it would be a decision of the placement.

<details>
<summary>VRAM and RAM with the table on the host (2026-11-12, <code>qwen35_run</code>, 32 768 tokens, K and V <code>q5</code>)</summary>

Against b245771 (the table on the first device). MiB of VRAM the process took per card, the
page-locked RAM the model books, and what the kernel counted more (`RssShmem`; `VmLck` and
`VmPin` stay zero):

| File and placement | VRAM before | VRAM after | RAM booked | Kernel |
| --- | --- | --- | --- | --- |
| IQ2_XXS, one card, no drafts | 8026 | 7716 | 313 | +315 |
| IQ2_XXS, one card, drafts with a vocabulary of 66 343 tokens | 9422 | 9194 | 313 | +313 |
| IQ2_XXS, one card, drafts without a vocabulary | 9424 | 9424 | 0 | 0 |
| UD-Q4_K_S, tensor split 0.625 / 0.375, drafts with the vocabulary | 10948, 6046 | 10568, 6048 | 522 | +523 |
| UD-Q4_K_S, tensor split 0.625 / 0.375, no drafts | 9918, 5680 | 9400, 5682 | 522 | +521 |
| IQ2_XXS, layer split 0.5 / 0.5 | 4168, 4098 | 4050, 3906 | 313 | +312 |

The first card's weights shrink by the table less the rows kept for the chain (84 and 139 MiB
with the vocabulary); its scratch grows by the staged rows (0.6 and 1.1 MiB); every card holds
2 MiB more outside its ledger, the larger module.

</details>

### Weight layouts measured at load

On CUDA (Vulkan has no device layouts, #42), at load the dense pipeline first times how the
few-row kernels launch for every matrix shape that can have the device layout (`Kernels::tune_layout`: four launches over the probe buffer,
about 1.5 s per card). It then probes its own products in both layouts, for every type and shape,
at one row and at a prompt group. Each group of matrices gets the layout that does not slow a
decode step by more than a probe's noise (2 % of the group) and is fastest for prompts after
that. The decode probe uses one row whether or not the model drafts: a choice that depended on
the window could change the text with drafts (it was tried with the rows of the drafter's window,
at most 8, and dropped: the step at 5 to 8 rows got 0.1 to 0.7 ms cheaper and Glimmer's pass
1.0 ms, but a request's speed moved by 1 % at most and the 27B's German with its MTP block by
-3 %, `docs/dev/experiments/speculation.md`). The load log of every device says what the choice was
made by and what it did: "weight layouts: 37 matrices in the file's layout (959.9 MiB), 471 in the
device layout (7.93 GiB, 1.1 MiB of it padding), chosen by timing both at 1 row of a decode step and
256 rows of a prompt group in 66 shapes; the weight products of a decode step take 20.36 ms as
chosen, 20.46 ms with every matrix in the file's layout" (`layouts_line`).

How much two loads differ depends on the backend (`choose.rs`, "When the probe times"). The shapes are
timed in passes until two times agree, and a run goes to the device in one piece with both its stamps
and a few launches ahead that do not count, so that no time holds a wait for the host. On Vulkan 53 to
184 matrices of a 27B on an RTX 4070 were in the file's layout from load to load before, and 116 in each of
six loads since (the layouts were removed from Vulkan on 2027-01-01). On CUDA the choice still varies from
load to load as before, 58 to 75 on that card (#533,
[`vulkan-pauses.md`](../experiments/vulkan-pauses.md#one-submission-a-probe)). A debug line
of the log (`probes_line`) has the times of every shape. The 2- and 3-bit
i-quants have no device layout and stay in the file's.

<details>
<summary>Measured 2026-11-12 (shares 0.625 / 0.375, a prompt of 2048 tokens, a decode step at 1000 cells)</summary>

Against the commit before the few-row kernels (in brackets), back to back:

| | every matrix in the file's layout | every matrix in the device layout | measured choice |
| --- | --- | --- | --- |
| Prompt, tokens/s | 1232 to 1234 (1232 to 1233) | 1356 to 1359 (1311 to 1322) | 1351 to 1366 (1267 to 1283) |
| Decode step | 24.76 ms (24.74) | 24.75 ms (26.5 to 28.7) | 24.75 to 24.78 ms (24.81 to 24.86) |

The choice put 458 to 461 of 498 matrices in the device layout on the RTX 4070 and 432 to 469
of 497 on the RTX 3060. Of those left in the file's layout, 22 per card are 2- and 3-bit
i-quants; the rest are shapes where one row is slower in the device layout: 512 and 768 rows of
Q4_K and Q5_K (+6 to +13 % on the 4070, +4 to +5 % on the 3060 for 256 and 512 rows), IQ4_XS and
IQ4_NL of 3072 and 4608 columns (+3 to +6 %), Q4_K of 3072 columns on the 3060 (+4 %), Q5_K of
10752 rows on the 4070 (+4 %), IQ4_XS of 6400 and 6656 rows on the 3060 (+1 to +3 %).

With the model's drafts (three, the fork's draft vocabulary, 300 tokens), German, English and
code, two loads each: 85.2 / 78.2 / 89.8 and 86.6 / 80.5 / 86.6 tokens/s greedy, 81.6 / 77.3 /
93.9 and 82.4 / 76.8 / 91.5 sampled; the start commit 82.0 / 81.1 / 82.2 and 81.4 / 80.4 / 79.5,
and 78.4 / 76.2 / 88.0 and 82.6 / 74.7 / 87.7 sampled. A step with drafts took 31.2 to 31.3 ms
against 32.4; tokens per step (2.40 to 2.78 against 2.50 to 2.65) depend on which matrices a
load leaves in the file's layout, so two loads differ by up to 4 %. Qwen3.5-0.8B on one card:
prompts at 26 700 to 29 700 tokens/s on the 4070 (21 300 to 26 700 before), 13 100 to 14 500 on
the 3060 (11 900 to 12 400); a decode step 2.41 to 2.42 ms on the 4070 (2.30 to 2.31) and 3.30 to
3.33 ms on the 3060 (3.28 to 3.35). Load average 3 to 5 of 16 threads (7 to 13 for the 0.8B).

Rebased onto the tile kernels for more weight types (two loads each): the 27B Q4_K_S on both
cards read prompts at 1347 to 1366 tokens/s against 1257 to 1282, a decode step 24.73 and 24.77
ms against 25.06 and 24.87. The IQ2_XXS file on the 4070 alone (context 32768): prompts 1168 to
1171 against 1157 to 1160, a decode step 20.90 and 20.91 ms against 21.03 and 21.00; the choice
put 99 of 498 matrices in the device layout.

</details>

## What the second card is for

The two cards of the development machine differ in speed (479 against 341 GB/s) and link (PCIe
4.0 x16 against 3.0 x4, 3.3 GB/s), not in memory (12 GiB each). The roles were measured for both
models (#24).

### The attention split (the 27B)

The owner's llama.cpp fork has `--attn-split` (`-as`, with `--split-mode tensor` only): the four
projections of the full-attention layers and their K/V cache follow it instead of
`--tensor-split`, while recurrent layers, feed-forward parts and the head keep `--tensor-split`.
Each card holds K and V of its heads for every cell, so the context is shared by heads. The
production preset is `-ts 0.625,0.375 -as 1,3`: the faster card holds more weights, the slower
one more context, and two sequences of 131 072 cells fit.

**In Ares** (`Placement::tensor_with_attention`, `Spread::TensorWithAttention`) the KV heads of
every attention block follow shares of their own, with their query heads, their slices of the
projections, their K and V and their attention work. The recurrent blocks, the feed-forward parts
and the head follow the shares. A block is cut at whole heads and the rounding is carried into
the next attention block, so over all blocks a device holds its share within one head. A device
may hold no heads (its blocks are then empty mixers).

**The partial states of the attention plans** (`PlanConfig::state_slots_bound`). A row whose
cells are cut into several pieces takes a state slot per piece, and a device reserves the slots
its plans can take. The bound follows the planner: a tile's rows per piece of the budget, two
tiles per sequence, two slots a row (five with a tile mean, whose rows read the exact first tile,
converted tiles and exact newest ones), and the rows alone with two more each. A test checks it
against random steps of prompts, shared prefixes and rows alone (`plan.rs`). It costs tens of MiB
of scratch (62 MiB on the 3060 at the owner's settings); the server's estimate counts it
(`attention_state_bytes`), and a device over it gives up at least a whole head. A mixture's frame
takes the same bound, and for short sequences the smaller one of a slot per entry a row
(`PlanConfig::row_slots_bound`): a piece is of whole entries of 128 cells, so a row has no more
pieces than its entries and one. At real contexts the planner's bound is the smaller; at the
512 cells of the tests' made-up model the per-entry bound keeps a lent step of 32 rows within
what the expert slots lend.

`tests/gpu/real_devices.rs` loads the 27B three ways (two sequences, K and V `q8`, no drafters) and
compares the planned pages and the text: 890 pages with the heads following the weights, 1770 with
a quarter of them on the 4070, 1946 by the context (248 832 tokens; the model's 262 144 do not fit
at `q8`); the same answer in all three.

### The second card as an expert tier (mixtures)

With both cards on every layer, the mixer (`TensorChoice::mixer`) holds the residual streams,
every stream mixer, the routers, the attention layers with all their K and V, and the head. The
worker holds a share of the recurrent heads (`core_share`), maybe the shared expert, and the
experts it owns, and computes them. With `core_share` 1 and the shared expert on the mixer, the
worker holds experts only: the second card is one more tier between the main card's slots and
RAM, and computes what it holds. The mixer is the device whose read of a stream mixer is
fastest (`placement::read_time`: the fastest of nine rounds of 64 reads, since other work on the
host or the card only slows a round; with one round the RTX 3060 mixed beside the RTX 4070 at
one load of four under load, #363). The load logs each device's read time and the margin of the
mixer (`plan: a read of a stream mixer at load, the fastest of 9 rounds: device 0 ... us, device
1 ... us; device 0 mixes, the fastest by ... us`), or how much slower a mixer is that was given
(the first of `--devices`, or the split kept for the prompt cache).

Lending the bytes instead (copying an expert from the second card to the first when picked) is
not built: here the second card's link is slower than an upload from page-locked RAM to the
first card (an IQ2_XS expert in 0.4 ms against 0.1 ms), so it would be the slowest tier.

**The second card's role is timed at load** (`mixture/roles.rs`; no option). When both cards work on every
layer and neither the share nor the shared expert is given (`Spread::Tensor` with both `None`,
or `Spread::Auto`), the placement times both roles on the cards at hand. More than two devices
are timed the same way when they share every layer, which they do only when asked
(`Spread::Tensor`; `Spread::Auto` places three or more by layers). Asked for (`Spread::Trial`),
the trial also times a third choice beside the two, the split by layers, on any number of devices.
It is not the default: on the two cards here the split by layers ran the 35B 12 to 26 % faster
in decode, but the trial's decode step on every layer was 40 % below a session's and it kept
every layer ([experiments/two-cards.md](../experiments/two-cards.md)), and three cards on every
layer have not run.
The workers then share the recurrent heads the mixer leaves by their reads'
speeds (`placement.rs` `worker_shares`, in 64ths), and the first worker computes the shared
expert in the first role:

1. Each choice is placed as the load would place it (one that does not fit is refused).
2. Its parts open with a sequence of a few thousand cells and every expert in a slot of zeros
   (slots of four times the card's L2 cache, so the kernels read from memory).
3. A decode step of one row (median of nine after three) and a wide step of the parts' own rows
   (up to 512, after a 16-row warm-up) run as in a model that misses nothing, exchanges
   included. The parts then close, before anything is placed for good.
4. The choice with the least product of decode step and wide step is kept: each kind of step
   counts by how much faster it is. Milliseconds alone would let the decode step decide what
   prompts pay for.

The trial does not see the experts a step misses, which both roles hold about equally. It runs
in a load's first placement (`place`, `Session::open`); later placements of the load pin it.

**The bounds of a split by layers are timed at load too** (#413; `roles.rs`
`remembered_layer_bounds`), on two or more devices when neither `--shares` nor a test names
them. Four splits are candidates (`layer_candidates`): an even one and three in which each
device takes a fixed part of the layers of the device before it (0.54, 0.25 and 0.11 times), so
two devices give the first 65, 80 or 90 % and more devices give each less the later it comes in
the order (the fastest first, or as `--devices` names them). Each is placed (one that does not fit
is refused), opened with every expert in a slot, and timed in a wide step of the model's rows;
the fastest is kept, else the split that follows the devices' memory (`Placement::plan`). What it
kept is remembered beside the roles (`<key>.layers`, written beside and renamed) and read again
when it is still a candidate and fits. The load pins the bounds after its first placement
(`ModelOptions::bounds`), so its context, steps and model take the same ones. Like the roles'
trial it does not see what a card's link costs in expert uploads: on the 4070 and the 3060 here
it keeps 36/4, the most uneven it times.

**What a trial kept is remembered**, in a file per model, cards, driver and binary
(`<fingerprint>.roles`: the model files' identity, each card's name and UUID, the driver's version
and its CUDA version, the binary's size and time, the route of every pair, the rows of the wide
step) in the directory of
the usage profiles (`ModelOptions::roles_dir`: `--cache`, else `$XDG_CACHE_HOME/ares`, else
`~/.cache/ares`). A load that finds a fitting one measures nothing. A change of any of them is
another file, so the trial runs again. The log says which ("remembered from ..." or "timed at
load ...; remembered in ..."). Without a directory the trial runs at every load.

A worker of experts only holds no state a draft window changes, so its window commits do nothing
(`qwen4exp_runtime`'s `a_worker_of_experts_only_runs_draft_windows`). The server's log and
`qwen4exp_run` say what each role took and which was kept.

### Drafters on the second card

`--draft-device <DEVICE>` puts a mixture's DFlash drafter on a device the model does not use
([speculation.md](speculation.md#on-a-device-of-its-own)): the model on one card, the drafter, its
ring, its buffers and a copy of the draft head on the other. The thread of the head's card drives
it; the rows of its taps go there after each step and its drafts come back in the step that only
drafts. What it frees on the model's card goes to the expert slots. The step that only drafts runs
the pass on the drafter's card while the model's card waits, so a pass on the slower card is slower;
whether the slots pay for that is measured at the first load where `--devices` leaves a card unused
([two-cards.md](../experiments/two-cards.md#a-dflash-drafter-on-a-card-of-its-own-measured-2026-12-16)).

Not built (#209): the MTP block there, the dense pipeline's drafter, a device of another backend
(an integrated GPU on Vulkan beside a CUDA card), and a device the model uses too. When the model
uses both cards, the memory a drafter would free on the first card is room for context or slots,
which the second card's attention heads (27B) and expert slots (mixtures) give already; a drafter
there would pay only with a pipeline that drafts the next window while the first card verifies this
one (Strata's `--pipeline-windows`).

## VRAM

A load plans against what a device has free when it is planned. The server sets what the engine
leaves on every device it opens (`ares_cuda::vram`, `load/vram.rs`) before anything is planned
there (#36). Every plan asks `Device::room`, not the driver's free memory: the server's choice of
devices, split, shares and context; a mixture's placement, which sizes the expert slots from what
is left; the runtime's ledger of each device (`gpu.rs`, through which every reservation of a part
goes); the probes of the weight layouts (`choose.rs`). The 256 MiB for the driver beside the
engine's buffers stay on top.

### The cap

`--vram 10G`, or `--vram 0:10G,1:11G` by the driver's ordinals. It is the server's, for all
loaded models together.

- It counts what the driver counts for the process: NVML's memory of the process
  (`nvmlDeviceGetComputeRunningProcesses_v3`), the number `nvidia-smi` shows, which includes the
  context and the kernels' code (154 MiB for a bare context on the RTX 4070). What a Vulkan device
  is counted by is [below](#the-cap-on-vulkan).
- The room under a cap is the free memory, and no more than the cap less what the process holds
  there now, so a second model sees what the first took.
- A cap replaces the reserve on its device. Without NVML a cap on a CUDA device is refused.
- On AMD's cards through HIP Linux's amdgpu driver counts in NVML's place, here and in the reserve
  and the watch below ([HIP](hip.md), "What a card holds").
- Refused at start: 0; a device no driver reports or no model uses; a device named twice; a size
  above what NVML says the card has (12 282 MiB for the RTX 4070, the driver's own 326 MiB
  included).
- It is held against the devices the models may use (`load/vram.rs`, `VramCap::check`), found as a
  load finds them: without `--devices` not the integrated GPU beside a card, nor the second driver
  of a card. With models on both backends a numbered device has to be used on one of them, and its
  size has to fit it on each that uses it.

### The cap on Vulkan

The planning is the same: `ares_gpu::Device::room` of a Vulkan device is
`ares_cuda::vram::room_under` too, with the limits of Vulkan devices kept apart by the loader's
numbers (`ares_gpu::set_vulkan_vram_limit`). What differs is who says what the process holds
(`ares_gpu::own_vram`, `crates/gpu/src/vulkan/vram.rs`): the largest of the counts there are.

| Count | Where | What it covers |
| --- | --- | --- |
| NVML's memory of the process | NVIDIA cards with `libnvidia-ml.so.1` | everything, the number `nvidia-smi` shows: Vulkan devices are in its list of graphics processes |
| The kernel's count of the process's buffers in video memory (DRM fdinfo, `drm-total-vram`) | amdgpu, xe, i915 on Linux | every buffer object, the driver's own among them; not the kernel's page tables |
| `VK_EXT_memory_budget`'s `heapUsage` | every desktop driver | "the current process estimated heap usage" by the specification, so what it covers is the driver's |
| The engine's own allocations | a driver with none of the others | the buffers of the engine |

What the drivers do with `heapUsage` (read in Mesa's source on 2026-12-24, measured on NVIDIA's):

- **RADV** counts every buffer object its winsys makes for the process, its own (shader code,
  command buffers) included (`radv_get_memory_budget_properties`, `alloc_tracker`).
- **ANV** counts memory as an application allocates it (`anv_get_memory_budget`,
  `vk_memory_budget_used`).
- **NVIDIA's** leaves out the context and the kernels' code: after a load of the 27B
  NVML counted 169 MiB more on the RTX 4070 and 195 MiB more on the RTX 3060 (4 to 9 MiB more
  right after a device opened), 2026-12-24, NVIDIA 620.85.02.

The largest count, since a count can miss the process (NVML in a container with process numbers of
its own reports none of it) and none counts what the process does not hold. The load log says for
each capped device whose count it goes by. Where only `heapUsage` is there, the cap covers what the
driver says there and may be passed by the driver's own memory; the 256 MiB every plan leaves
unreserved cover it on the cards here.

A Vulkan device keeps no reserve for other programs, and no tier of experts there gives memory back
to them (the watch and its elastic pieces are CUDA's).

### The reserve

`ares_cuda::vram::reserve`: what a device without a cap keeps free for other programs, decided
from its state when a model is placed. The two cases are not added: a desktop's programs are the
other processes.

| Device | Keeps |
| --- | --- |
| drives a display (NVML's `nvmlDeviceGetDisplayActive` or `nvmlDeviceGetDisplayMode`, or a connected DRM connector of the card, `/sys/class/drm/card<N>-<connector>/status`, found by PCI address) | a sixteenth of its memory, or 32 frames of its displays, whichever is more. A frame is four bytes a pixel of the display's preferred mode (the first line of `modes`). With 1080p on a 12 GiB card: 747 MiB; with 4K on an 8 GiB card: 1012 MiB |
| other processes hold memory on it (NVML's lists) | as much as they hold, at most a sixteenth |
| neither | nothing |

A compositor keeps three frames of every display (shown, drawn, queued) and every window draws
into two or three buffers, so 32 frames hold windows covering the screen ten times over. The
sixteenth is for a display whose size nothing says, and matches the RAM watch's largest headroom.
The load log says for every device what is left, why, and what a plan may take.

### The watch

`ares_runtime::vram::VramWatch`, one per process. A program on the card may grow after the load,
and the driver takes no memory back from anyone, so a program that finds the card full fails. The
watch reads every device a loaded model uses through NVML (no context, about 20 us a call): every
50 ms, every 5 ms while memory is being given back. It keeps the RAM watch's rule (`Rule`,
`Follow`; [Host memory](host-memory.md)) with the device's numbers:

- **The headroom** is the reserve the device's state asks for now (none under a cap), plus the
  fastest growth of the others seen over the last four looks times the engine's reaction time.
  Nothing is assumed until growth is seen, and the part above the reserve is at most a sixteenth
  of the device.
- **Giving back:** when less than the headroom is free, the device's elastic users may hold that
  much less, at once.
- **Taking:** when more than the headroom and a band (two pieces, or a quarter of the headroom)
  has been free for 3 s, they may hold the surplus. The 3 s double for every give soon after a
  take, up to 5 minutes. Under a cap, never more than the cap leaves.

When less than the headroom is free and nothing more can go (a dense model, or the tier at its
floor), the watch says so in the log once until memory is free again, and the engine runs on.

### What gives way

**The slots of a mixture's expert tier in VRAM, and nothing else.**

- **Memory in pieces.** A pool of slots lies in one range of device addresses whose memory is in
  pieces of 64 MiB (`ares_cuda::DeviceRegion`: `cuMemAddressReserve` once, `cuMemCreate` and
  `cuMemMap` per piece, `cuMemSetAccess` for the device and the peers that write into lent
  memory). A kernel finds a slot at the pool's address plus its number times its size, so the
  range stays and only a piece's memory goes. On AMD's cards all pieces of a pool have one size,
  of more than 32 and at most 64 MiB, and the pool is rounded up to them, by 2 MiB on average:
  `hipMemSetAccess` of ROCm 7.0 to 7.2 refuses pieces of different sizes.
- **Giving a piece** (`expert_store/vram.rs`), between steps. The pieces at a pool's low end go
  first. Every layer gives slots in proportion to what it has above its floor, each its coldest.
  The experts in the piece that stay move on the device into the given slots, and the memory goes
  back once the device has done the moves and the copies down of what was evicted
  (`gate::retire`). The slot numbers stay set aside until the memory comes back; then they come
  back empty. This is the bookkeeping of a loan to a wide step's scratch (`Tier::vacate`,
  `ExpertStore::vacate_on_device`).
- **Order.** A move writes its expert's table entry on the stream of copies out of slots, and
  every vacate ends with the upload stream waiting for that stream (`SlotDevice::order`).
  Otherwise an eviction of the same expert from the next piece could overtake the move's entry,
  which would then name a slot holding another expert or no memory (seen as an illegal address
  and as steps that stood still, [vram.md](../experiments/vram.md)).
- **Loans and the watch keep apart.** A loan takes a pool's last slots; the slots the steps on
  lent VRAM were sized for at load never go (`ExpertStore::keep_for_loans`); a pool lends no more
  than the slots at its end that have memory. A drafter's experts are a pool of their own that
  never gives way.
- **When.** The tier gives at the end of a step once nothing is moving into or out of the
  device's slots (reads from the file may run: they take a slot only when they land), also beside
  a loan, and while nothing runs on the watch's thread. It takes a piece before each step that is
  not drafts only, and while nothing runs for 40 ms. A growing program waits at most for the step
  that runs: tens of milliseconds in decode, but a whole long prompt step read layer by layer (up
  to 32 768 rows; 43 s of a prompt of 33 426 tokens on the local cards), since a slot is never
  taken from under a step that may read it.

**What never gives way:** the weights, the K and V of sequences, the recurrent state, the step
buffers, the drafters and the image tower. Neither do the prompt cache's pages in the device
pool: the pool is one planned reservation whose pages lie anywhere, so giving memory back would
need the pool in pieces and pages moved out, which is not built.

On the development machine neither card drives a display and nothing else holds memory between
runs, so the reserve is 0.
