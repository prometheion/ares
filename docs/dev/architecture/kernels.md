# Kernels

The CUDA kernels of `ares-cuda` (sources in `crates/cuda/kernels/`, hosts in `crates/cuda/src/`)
and the CPU kernels of the expert store. Vulkan's twins are in [vulkan.md](vulkan.md). The
per-GPU numbers behind the choices here are dated records in
[`experiments/kernel-measurements.md`](../experiments/kernel-measurements.md) and
[`experiments/kernel-profile.md`](../experiments/kernel-profile.md).

| Family | Section | Host type |
| --- | --- | --- |
| Dense weight products, few rows | [Decode weight kernels](#decode-weight-kernels), [Few rows on the device layout](#few-rows-on-the-device-layout) | `Kernels` |
| Dense weight products, many rows | [The device layout](#the-device-layout), [Prefill weight kernels](#prefill-weight-kernels), [Float matrices](#float-matrices) | `Kernels` |
| Experts of a MoE layer | [Many-row expert kernels](#many-row-expert-kernels), [Experts in every weight type](#experts-in-every-weight-type) | `ExpertKernels`, `ExpertRowKernels` |
| Everything between products | [Layer kernels](#layer-kernels) | `LayerKernels` |
| Attention over stored K and V | [Attention kernels](#attention-kernels) | `AttentionKernels`, `attention::Planner` |
| Path choice by card | [The tensor-core cap of GeForce cards](#the-tensor-core-cap-of-geforce-cards) | `Kernels::load` |

## One table of weight types

`TYPES` in `src/kernels/types.rs` holds one row per weight type (28). Every list of types in the
crate is read from it.

- A kernel is named after its type as ggml spells it (`ares_mmvq_q4_K`, `ares_er_down_q2_0_n1`).
- The types with a device layout are those `ares_quant::layout` lays out.
- Each row also holds the alignment its decode, exact and tile kernels need of a matrix and the
  bytes of the tile decoder's tables: what a new type must fill in.
- Two facts are read from the kernels when they load, so that host and kernel cannot disagree:
  - whether a decode kernel walks several tiles of rows per block (its codebook in static shared
    memory is 16 KiB or more: IQ1_S and IQ1_M; its launch then has fewer blocks than tiles);
  - which module of the many-row expert kernels holds a type's kernels.

<details><summary>What each type has (from <code>TYPES</code> and the expert and CPU kernels)</summary>

Columns: the tile kernels' int8 path; decode rows (`Kernels::decode_kernel_rows`: up to how many
rows the decode kernels were the faster family; `-` = not measured); F16Flush as fast as int8 on
the capped development cards (the fallback rule below); a device layout; a gate and up decoder
written for the many-row expert kernels; the speed form of the experts' decode kernels; a CPU
expert kernel written on the file's bytes; the stream mixer's fused read with its decoder inlined.

| type | int8 tiles | decode rows | flush rule | device layout | many-row decoder | expert decode form | CPU kernel | inlined read |
| --- | --- | ---: | --- | --- | --- | --- | --- | --- |
| Q4_K | yes | 16 | yes | yes | | gate/up second shape | gate/up | yes |
| Q5_K | yes | 16 | | yes | | gate/up second shape | gate/up | yes |
| Q6_K | yes | 8 | | yes | | | | yes |
| Q3_K | yes | 8 | | yes | | | | |
| Q2_K | | - | | yes | | | | |
| IQ4_XS | yes | 12 | | yes | | | gate/up | |
| IQ4_NL | yes | 12 | | yes | | | down | yes |
| IQ3_S | yes | 16 | | | | | | |
| IQ3_XXS | yes | 16 | | | | | gate/up | |
| IQ2_S | yes | 12 | yes | | gate/up | gate/up second shape | gate/up | |
| IQ2_XS | yes | 12 | yes | | | | | |
| IQ2_XXS | | 16 | | | gate/up | gate/up whole rows | gate/up | |
| IQ1_S | | 12 | | | gate/up | | | |
| IQ1_M | | 12 | | | gate/up | gate/up whole rows | gate/up | |
| Q8_0 | yes | 8 | | yes | | down in rows | gate/up, down | yes |
| Q4_0 | | 16 | | yes | | | gate/up, down | yes |
| Q4_1 | | - | | yes | | | gate/up, down | yes |
| Q5_0 | | - | | yes | | | gate/up, down | yes |
| Q5_1 | | - | | yes | | down in rows | gate/up, down | yes |
| TQ1_0, TQ2_0, NVFP4, Q1_0 | | - | | | | | | |
| MXFP4 | | - | | | | | gate/up, down | |
| Q2_0 | | 16 | | | down | down in fields | gate/up, down | |
| F32, F16, BF16 | | - | | | | | | |

</details>

## Which kernel a dense product takes

A model calls one entry point, `Kernels::product` (`src/kernels/layout.rs`), with the matrix's
`WeightLayout` and activations in the form `Kernels::activation_form` names
(`prepare_activations` makes it).

| Layout | Rows | Kernel | Chosen by |
| --- | --- | --- | --- |
| `File` | up to 8 (`MAX_BATCH`, and the type's decode rows) | decode kernels (`matvec`, int8 activations) | fixed |
| `File` | more | tile kernels (`matmul`) on the path of `prefill_path_for` | probe per type and device at load |
| `File` | from 384, 512, 768 or 1024 on | [gang kernels](#gang-kernels) (`matmul_lent`) on the same path, for the types without a device layout | probe per shape and device at load |
| `Device` | up to 16 (`FEW_ROWS`) | few-row kernels, launch from `FewPlans` | `tune_layout` per shape at load |
| `Device` | 17 to 32, and more | `ares_mmr_r32{f,h}` / `r64{f,h}` | `LayoutTable` measured at load |

`Precision::Exact` (tests and benches only; no server option reaches it) always takes the f16
path with f32 sums. Which matrices a model keeps in which layout is the dense chooser's
(the model's probes, as large as its weights).

## Decode weight kernels

A matrix times 1 to 8 rows of activations, for all 28 types (`kernels/mmvq.cuh`,
`mmvq_more.cuh`, `mmvq_float.cuh`). This is what decides decode speed.

- **Quantized types.** The activations are quantized once per input to int8 with a scale per
  32 values (`quantize_activations`; one quantization serves every matrix that reads the input).
  The kernels take integer dot products (`__dp4a`) on the weight codes; scales and offsets are
  applied once to the integer sum, never per value.
- **Float types** (F32, F16, BF16) multiply the exact activations; the prepared buffer holds an
  f32 copy for them.
- **Verified** tightly against a CPU emulation of the same arithmetic (`ares_testing::matvec`,
  `tests/mmvq.rs`) and loosely against the exact f32 product: about 1 % rms for the quantized
  types (the int8 activations), f32 rounding for the floats. Real tensors of the test models
  cover 17 types; Q4_0, Q4_1, Q5_0, Q5_1, Q2_K, IQ1_S, TQ1_0, TQ2_0, MXFP4, NVFP4 and Q1_0 are
  tested on generated blocks only.
- **Loads narrower than a 32-byte sector must not bypass L1** on these cards: each instruction
  would ask L2 for its sector again.
- **Low-bit types fall off from two rows on**: their work is integer arithmetic (a `dp4a` per
  four weights and row), not memory. Types of 4 bits and more hold near the memory limit up to
  about four rows. TQ1_0 is bound by its activation loads (five scattered words and scales per
  lane) and is far from the limit even at one row.
- Hardware counters (`ncu`) need root on the development machine; what bounds a kernel was found
  by ablation and `nsys`.

Numbers: [kernel-measurements.md, "Decode weight kernels against the memory limit"](../experiments/kernel-measurements.md#decode-weight-kernels-against-the-memory-limit-2026-11-10).

### Two products in one launch

Decode products of 64 rows or fewer are bound by launch latency, not bytes (#265).
`Kernels::matvec_two` (`kernels/mmvq_two.cu`) runs, in one launch:

- two matrices of one type on the same activations,
- optionally an F32 matrix beside them (the shared expert's scalar gate),
- optionally the first one's outputs scaled by `sigmoid` of a gate (the shared expert's down
  product written already scaled).

The blocks of each matrix are those of its own launch and run the same code (`ares_mmvq_tile`,
`ares_mmvf_tile`), so **the outputs have the bits of separate launches** (`tests/mmvq_two.rs`).

| Caller | What it pairs |
| --- | --- |
| Mixture decode (`model/src/mixture/part/two.rs`) | the shared expert in three launches instead of six |
| `pipeline/halves.rs`, `Ops::product_two` | recurrent qkv and z, beta and alpha; attention's K and V; the indexer's query and key |
| Dense pipeline | not used (the trait's default: two launches) |
| Vulkan | not built: `has_matvec_two` is false, the call is refused, the mixture makes separate launches |

### Steps of 9 to 32 rows over the file's layout

The tile kernels decode a matrix into the shared memory of large blocks, so they take as long for 9
rows as for 64, and more than twice as long as a decode kernel for 8. `Kernels::matvec_rows`
(`src/kernels/rows.rs`) stands between the two families: one launch that reads and decodes the
matrix once, as it streams.

| Types | Kernel | Rows |
| --- | --- | --- |
| With an int8 tile kernel | `ares_mm_st{16,32}_*` (`mm_stream.cuh`): a warp decodes 8 weight rows by 128 values into a tile of its own and multiplies it with every row on the tensor cores | 9 to 32 |
| The others, the floats too | `ares_mmvq_wide_*` (`mmvq_wide.cu`): the decode kernel with one output row a warp in place of two | 9 to 16 |

- **Who uses it:** wide steps of a mixture (`Part::in_one_launch`). Dense models keep the device layout,
  which is faster still and has no jump.
- **The choice** is a rule (`Kernels::rows_in_one_launch`) and no measurement, so it
  adds no variation of its own to the bits of a step from load to load. Of the floats only matrices whose tiles of 64 rows
  are fewer than a quarter of the device's multiprocessors take it: there the tile kernels leave it idle.
- **Same arithmetic** as the decode kernels: int8 activations, exact integer sums of 32 values.
- **Not on Turing nor on AMD's cards**, where nothing of it was timed, nor through Vulkan: they keep the tile kernels.
- The modules load when a mixture with wide steps opens (`Kernels::prepare_rows`, 1 ms): under 1 MB of code a
  class, which no ledger books. On an RTX 4070 the free VRAM was the same behind it. A dense model has none.

Numbers: [prompt-attention.md](../experiments/prompt-attention.md#steps-of-9-to-32-rows).

## The device layout

`Kernels::rearrange` (`kernels/mmr.cuh`) rearranges a matrix once at load into the order the
tensor cores read it.

- Codes in `mma` fragment order (16 bytes a lane, 64 values), the block headers of 16 rows
  together. Same bytes as the file, rows rounded up to 16; rows must be whole super-blocks of 256
  values.
- Twelve types have it: Q4_K, Q5_K, Q6_K, Q3_K, Q2_K, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, IQ4_XS,
  IQ4_NL (`ares_quant::layout` is the byte-for-byte spec, shared with Vulkan). The codebook
  i-quants (IQ3_S, IQ3_XXS, IQ2_S, IQ2_XS, ...) have none.
- One family of kernels serves every row count from this one copy, so a model keeps no
  file-layout copy of a rearranged matrix.

### Few rows on the device layout

`ares_mmr_few`, up to 16 rows (a decode step, a window of drafts). One tile of 16 weight rows at
a time on `mma` with f32 sums, codes decoded in registers, the next step's weights requested one
step ahead.

**Invariant: a row's bits depend only on the matrix and the row's own activations.**

- K is cut into 8 parts of whole super-blocks (`FEW_PARTS`; fewer non-empty parts for a small
  matrix). Each part is summed from zero by `mma`; the parts are added in the order of K.
- A tile is computed by 1, 2, 4 or 8 warps, each taking an equal share of the parts (the others'
  sums reach the first warp through shared memory). A block holds 4 or 8 warps.
- None of the four launches (`FewPlan::ALL`) changes a bit: a row is the same alone, in a window,
  beside other rows, tuned or not
  (`tests/layout.rs::a_row_is_the_same_bits_in_any_batch_and_launch`).
- Error: 0.04 % rms from the exact f32 product (the f16 operands).

**Launch choice.** `Kernels::tune_layout` times the four launches per shape at load: the kernel
of up to 8 rows with one row, the kernel of 9 to 16 rows with 16 (`FewPlans`). The model's
chooser times them over its probe buffer, as large as the weights: a small matrix timed over a
few dozen megabytes finds its address translations cached and looks faster than it is. Cutting
K the same way for every launch costs nothing measurable.

**The kernel of 9 to 16 rows** takes its activations through shared memory: each warp copies the
next step's 64 values of each row into a ring of two steps (`cp.async`, kept in L1, the 16-byte
pieces swizzled) and reads its fragments with `ldmatrix`. Reason: a warp load of 4 bytes from 8
rows asks L1 for 8 lines, and 16 such loads a step bounded the kernel, not the weights (#14).
The kernel of up to 8 rows keeps per-lane loads: the ring was 2 to 5 % slower there for small
matrices. A one-tile-a-block launch reads the activations once per tile, which is why the 9-to-16
kernel has its own launch measured with 16 rows.

Against the integer decode kernels of the file's layout at one row, the few-row kernels are
about as fast summed over a step (single shapes 89 to 111 %). `examples/few_rows_bench.rs`
walks one shape over rows 1 to 16 (`--plans` for each launch). Numbers:
[kernel-measurements.md, "Few rows on the device layout"](../experiments/kernel-measurements.md#few-rows-on-the-device-layout-2026-11-28-14);
whole-step profiles: [kernel-profile.md](../experiments/kernel-profile.md).

### Many rows on the device layout

Above 16 rows four shapes serve (`SHAPES` in `layout.rs`, `ARES_MMR_KERNELS` in `mmr.cuh`), each
128 weight rows by 32 or 64 activation rows, 128 threads, with f32 sums (`f`) or f16 sums added
to f32 every 64 values (`h`).

| Item | Rule |
| --- | --- |
| Buckets | up to 32 rows, and more (`BUCKETS`); probed with 32 and 128 rows (`PROBE_ROWS`) |
| Table | `LayoutTable` per type and device, `Kernels::measure_layout` at load |
| Ties | a kernel within 5 % of the fastest (`AS_GOOD_WITHIN`) is as good; `Precision::Fast` then takes f32 sums and the narrowest shape |
| Not measured | the kept table: f32 sums where the tensor cores run them at full rate, f16 sums where capped |
| Grouping | activation tiles that share a weight tile through L2 are as many as fill a quarter of L2 (`GROUP_L2_SHARE`), 2 to 16 |

The tile kernels of the file's layout group their activation tiles by the same rule.

## Prefill weight kernels

Tile kernels over the file's layout: a quantized matrix times many rows on the tensor cores
(`kernels/mm.cuh`, `mm_types.cuh`, `mmr.cuh`). Two modules, and a third with the
[gang kernels](#gang-kernels):

| Module | Types | Paths |
| --- | --- | --- |
| `prefill.cu` (`mm_types.cuh`) | the eleven with int8 tiles (table above) | int8, f16, F16Flush |
| `prefill_more.cu` (`mm_types_more.cuh`) | the other 14 quantized types and F32, F16, BF16 | f16, F16Flush |

`Kernels::prefill_path_for(ty, precision)` picks the path per type and device:

| Path | Arithmetic | Error vs exact f32 |
| --- | --- | --- |
| int8 | `mma` on int8 tiles of the codes and the decode kernels' int8 activations; each 32-value integer sum scaled in f32 | 1.05 % rms (1.5 % worst) |
| f16 | weights decoded to f16 tiles (packed f16x2 from codes and f16 scales), f16 `mma`, f32 sums; activations divided per row by a power of two so their largest value is below 1, the factor put back at the end | 0.03 % rms |
| F16Flush (`PrefillPath::F16Flush`) | the same tiles; `mma` sums in f16 and every 4 `mma` (64 values of K: at most 64 products of a weight and a value below 1, no overflow) the partial sum goes to f32. GeForce cards run this at twice the f32-sum rate | 0.05 % rms (0.12 % worst) |

A row has the same bits alone and inside a batch within a path.

### Choosing the path

On a card without the cap, f16 costs the tensor cores no more than int8; on a capped card the same
holds for F16Flush. Whether the tile kernels reach that depends on the type, so **the path is
measured per type on every card at load** (`Kernels::measure_prefill_path`, `src/kernels/paths.rs`):

- Probe: a matrix of the type with rows of 4096 values, enough rows to exceed L2; 512 activation
  rows (a prompt step: four activation tiles of the large shape in a group). The shape matters:
  with two activation tiles, or with rows of 14080 values (two f16 tiles per group against int8's
  four), the f16 path of Q5_K and Q6_K looked 4 to 17 % behind where it is not.
- Timing: one warm-up round, four that count, the fastest run of each (`kernels/timing.rs` on
  `ares_core::timing::fastest`, the one timing loop of every measurement at load on both backends
  and in the dense chooser).
- Pick: of the paths within 5 % of the fastest, the most exact (f16, then F16Flush, then int8).
- Cost: 50 to 150 ms per type, once per device and process. Kernels of a device loaded again
  (Flash-Next's parts opened for the second card's trial and then for good, a model reloaded)
  reuse the first measurement.
- Who measures: the dense chooser measures every type of its groups before its probes (so they
  time the path that will run) and the type of a head that keeps the file's layout; Flash-Next's
  wide steps measure its quantized dense types.
- **Fallback** for a type not measured (tests, benches, a Flash-Next type whose probe found no
  memory): f16 for Q4_K, IQ2_S, IQ2_XS and the types without int8 tiles, summed in f32 at full
  rate and in f16 (F16Flush) where capped; int8 for the rest.
- The load log names per device whether its tensor cores are capped, each type's path with the
  probe's time of each path, and the kernels the device layout's table took
  (`ares-server`, `load/products.rs`).

Measured choices per card:
[kernel-measurements.md, "The prefill path per type and card"](../experiments/kernel-measurements.md#the-prefill-path-per-type-and-card-2026-11-22).

### FP4 products of NVFP4 matrices on class 12.0

`fp4.cu` (`fp4.cuh`, `src/kernels/fp4.rs`): Blackwell's tensor cores multiply NVFP4 codes as they
are, four values of E2M1 a cycle where int8 has two and f16 one, with a UE4M3 scale for every 16
values on both sides. Machine code of `sm_120` cannot hold the instruction, so the module is built
for `sm_120a` alone and loaded only on class 12.0. The kernel is Basalt's port of Infernix's
(THIRD-PARTY-NOTICES); what is Ares's own:

- **The weights stay the file's blocks.** Basalt keeps codes and scales in planes. Here the warpgroup
  that waits for the tensor copies takes the blocks apart instead, a thread a weight row, so decode
  and every other path read the same copy, and a load moves nothing.
- **A row is two terms of FP4**: the nearest FP4 numbers, and those of what is left. One term is 8 to
  9.5 % rms from the row, two are 0.8 to 0.9 %, as the 8-bit activations of the other types are (0.5 to
  1.1 %). The path it replaces is f16 (0.02 %): that is what the speed is paid with, a KL of 1.7e-4 from
  the exact products on a 9B, the one model it was measured on; in 0.6 % of the rows another token
  comes first, all of them near ties. A second term halves the rate.
- **The matrix's factor** (below) multiplies the outputs, as in every other product.
- **A row with a NaN or an infinity gives NaN.** FP4 has neither and its rounding drops a NaN, so the
  row's factor says it, and the request ends with an error as on every other path.

It is a path of the product, not a format, and takes no VRAM: the prepared rows lie where the f16 rows
would. The dense chooser asks `Kernels::measure_fp4`, which times it at 64, 128, 256 and 512 rows, with
the rounding of the rows, beside the tile kernels' product without its preparation (their rows are
written by fused kernels that run anyway); a group of matrices that read one input takes it from the
fewest rows on from which it was at least 5 % faster, when all of them do (`Kernels::takes_fp4`). The
log's line of the tile kernels says from where and the times. Fewer rows, `Precision::Exact`, widths
that are no multiple of 256 and mixtures keep the f16 tiles, and a mixture's load does not measure it.
Measured: [nvfp4.md](../experiments/nvfp4.md#fp4-products-on-class-120-2026-12-26).

### What bounds the tile kernels

- **int8** issues 416 instructions per warp and step, 192 of them scaling the integer results; it
  cannot reach the tensor cores' rate whatever the overlap.
- **f16** is bound by the loads of the file's layout, not their bytes: the 36 to 70 bytes a row
  needs per step lie a row's length from the next row's, so a warp's load touches 16 lines, and
  `ldmatrix`, the tile stores and the activations' `cp.async` share the same load unit. The f16
  path moves twice the bytes of int8, so types with many load instructions per item (Q6_K 20,
  Q3_K 23, Q8_0 10, codebook i-quants 6 to 9; Q4_K 2, IQ4_XS 3) fall behind on it.
- **`ares_ld_words_a2`** reads 2-byte-aligned words as the 16-byte pieces that hold them (three
  loads for the 32 codes of a Q8_0 item instead of nine). It pays for the large shape of Q8_0,
  Q6_K, Q3_K and IQ4_NL. Medium and small shapes (bound by memory), the expert kernels' down
  products and the i-quants' one or two words keep the 4-byte loads. A choice per kernel is #57.
- Kept: decoding the next tile inside the `mma` loop, quants loaded into L1, packed f16x2
  decoding (Marlin's `prmt`/`hsub2`/`hfma2`).
- Tried and not kept: an L2 prefetch of the next steps' weights; blocks of 8 warps with 64 x 32
  or 32 x 64 warp tiles (too few warps to hide the loads).
- The cure for the rest is the device layout, which reads a tile of 16 rows with one load per
  lane.

Ablation numbers: [kernel-measurements.md](../experiments/kernel-measurements.md), "The prefill
path per type and card" and "Prefill weight kernels: the first round".

### A matrix with few rows

A tile kernel's block walks all of K, so a matrix with few rows has few blocks: 256 rows of 8192
values with 512 rows of activations are 8 blocks of the large shape on 28 to 46 multiprocessors, and
take as long as one of them (238 us on an RTX 5060 Ti for what all its tensor cores do in 45).

- `Kernels::matmul_parts` cuts K of an f16 product into pieces of 1 024 values, each a grid of tiles
  of its own (`piece` of `ares_mm_f16` in `kernels/mm.cuh`). The f32 sums of the pieces go to a
  scratch of the caller's, one after the other, and are added in their order: by
  `Kernels::sum_pieces`, or by the kernel that reads them next.
- `Kernels::product_pieces` cuts matrices of up to 512 rows, by the shape alone: neither the device
  nor the rows of activations change the bits of a row.
- Who takes it: a wide step's product of a stream mixer's `down`, and the router's
  (`mixture/part/wide.rs`).
- Open: a dense Qwen4 has none of it. It reads the mixers of a prompt through the fused read, eight
  rows at a time (`read_streams` in `dense/part/streams.rs`): 64 reads for 512 rows, about 1.5 ms by
  the times of one read on an RTX 5060 Ti, against 0.3 in a mixture (estimate, not measured).
- CUDA only. Vulkan's tile kernels are cut the same way over the rows, so they have the same to
  gain (not measured, not built).

### The second module

`prefill_more.cu`, `mm_types_more.cuh`: IQ2_XXS, IQ1_S, IQ1_M, Q2_0, Q2_K, Q4_0, Q4_1, Q5_0,
Q5_1, TQ1_0, TQ2_0, MXFP4, NVFP4, Q1_0, and the float types. The same tile kernels, f16 paths
only.

- **No int8 path**: for IQ2_S, F16Flush was as fast as int8 and 20 times more exact, so an 8-bit
  form of these types was not built.
- **Decoders.** IQ2_XXS, IQ1_S and IQ1_M give the tile kernel `decode_f16` (`AresMmDirect` in
  `mm.cuh`): an item's 32 values come out as f16 pairs straight from the codebook entry, the
  sign masks and the scale, with the decoders of the many-row expert kernels
  (`expertrows_types.cuh`; IQ1_S shares IQ1_M's group, `ares_er_iq1_values`). The others go
  through codes and scales as the first module does (`ares_mm_codes_to_f16`).
- **No device layout** for IQ2_XXS and IQ1_S: their tile kernels are within 8 % of Q4_K's rate,
  and the first device layout (Q4_K) was not faster than the tile kernel at prompt sizes either.
- Decode rows for these types come from `prefill_bench` at 8 to 32 rows. Q2_K and Q5_1 have none
  (their decode kernels win only up to about 10 rows), nor do unmeasured types.

### The factor of an NVFP4 matrix

A converted NVFP4 file stores a matrix without a factor of its values, one for the matrix or one for
each expert (`<matrix>.scale`, #471). It is near 1e-4, which no block scale (UE4M3, 2^-9 to 448)
holds exactly, so the blocks stay as they are and the kernels multiply their **outputs** by it.

- **On the host** it is `Matrix::factor`. The decoded values have it; the bytes do not. A product
  takes a matrix as a `WeightPtr`, the address and the factor. The traits of `ares-gpu` take that type
  and no address: who has bytes without a factor (a probe, an image tower) says `.into()`, and a
  forgotten factor does not compile. The experts' kernels take an
  `ExpertTable`: the slot or address table and, beside it, four `f32` an expert (gate, up, down, one
  unread), a constant of the layer in the weight arena. The CPU's experts read the same table.
- **In a kernel** a type whose decoder has `UNIT` (`fp4_scales.cuh`; `ARES_UNIT` in the shaders)
  applies it, once an output. For every other type the argument is not read and the code is what it
  was; the host refuses a factor for them.
- **The f16 tiles decode a quarter of the block's value** (`UNIT` 4). Without its factor a weight is
  as large as 2688, and 64 products of it with activations of 1 overflow an f16 sum. A quarter does
  not, and its smallest weight is still a normal f16.
- **Refused by name** at load: a scale of another shape or type, and one of a tensor that no such
  kernel reads (the token embedding, the stream mixers, a DFlash selector's tables, a projector).

`crates/gpu/tests/factors.rs` holds every product to the one without a factor, on both backends;
`tests/mixture_pipeline.rs` a whole model with factors of 2^-8 to the bits of one without. Real files
against llama.cpp: [nvfp4.md](../experiments/nvfp4.md).

### Gang kernels

`prefill_gang.cu`, `mmg.cuh`, `src/kernels/gang.rs`. The tile kernels decode a matrix once for every
128 activation rows, so a step of 1024 rows decodes it eight times and is no faster a row than one of
512. For the types with a codebook the decoding is a third to a half of the time. In a gang the
thread blocks that need the same 128 weight rows decode them together, once a launch, and each then
multiplies them with its own 128 activation rows.

- **Types:** those without a device layout: int8 and f16 paths for IQ3_S, IQ3_XXS, IQ2_S and IQ2_XS, f16
  paths for IQ2_XXS, IQ1_S, IQ1_M, Q2_0, TQ1_0, TQ2_0, MXFP4, NVFP4 and Q1_0. The kernels of the device layouts
  decode in registers and stay ahead at every width.
- **The bits are the tile kernels'** on the same path, the factor of an NVFP4 matrix included, so the choice between the two is one of time
  alone, and a disturbed measurement changes no reply.
- **A launch.** A block takes a ticket, which names its weight tile and its activation tile. The
  blocks of a weight tile claim pieces of it, decode them and store them in a slot of a ring, wait
  until all pieces are there, and multiply. The slot is free for a later tile when its last block is
  done with it.
- **No order of blocks can hold them up:** a block waits only for blocks of lower tickets, or for pieces
  others have claimed, and those run already. A wait of seconds ends all the same, with
  `GANG_STATUS_STUCK` in the step's status word, which the next step reports as an error.
- **The ring** has a slot for every weight tile in work and one more, 1.25 bytes a weight for int8 and
  2 for f16: 7 to 42 MB for the matrices of Muse Glimmer on an RTX 4070, inside its L2 or near it. The
  codes lie in the order in which the lanes of the product read them: L2 of that card takes such
  stores three times as fast as stores 64 bytes apart.
- **It costs no VRAM.** The caller lends the memory (`Lent`): the f32 copy at the end of the 8-bit
  activations, which only float matrices read. Where it holds fewer slots than wanted, blocks wait
  for each other; where it holds none, the tile kernel runs.
- **The choice** (`Kernels::measure_gangs`): per shape, both kernels in turn at 512 and 1024 rows as
  far as the steps go, then at 384 or at 768, whichever is next to where the gang begins to win; on
  random weights that no cache holds. A shape whose prompts take the FP4 products is not asked about,
  and no wide step is taken for it: they decode nothing and are as fast a row at 512 rows. The gang runs from the fewest rows from which on it was 3 %
  faster at every number. Once per device, shape and process. The load
  log names each shape's times.
- **Not** for Turing's paths and AMD's cards, and not on Vulkan, which promises no progress between
  workgroups that wait for each other.
- **Another format** of the tensor cores (FP8, FP4) would be another kind of slot: its bytes, how a
  piece is stored and how a step is multiplied. Ring, tickets and choice stay.

What it gives, and the ways that did not pay (an f16 panel of the whole matrix, wider tiles):
[muse-glimmer-strata.md](../experiments/muse-glimmer-strata.md#built-weights-decoded-once-a-step).

### Float matrices

F32, F16 and BF16 (`EngMmFloat` in `mm_types_more.cuh`): the two f16 paths, no int8. An item of
32 values is read as 16-byte words (matrix 16-byte aligned, `n_in` a multiple of 32) and
converted while the tile is made: f16 copied, bf16 shifted into an f32 and rounded by `cvt`, f32
rounded by `cvt`. No scale.

<details><summary>Why no scale: the range of the float matrices in the models at hand</summary>

f16 holds 6.1e-5 to 65504 at full precision, down to 6e-8 with fewer bits. In the models at hand
(every value measured) the largest float weight is 8.56, 7600 times below overflow; bf16 values
in the normal range are exact in f16. Converting straight to f16 changes the weights by 1e-9 to
1.9e-7 of their rms, all of it from values below 6.1e-5.

- A scale per matrix (a power of two putting the largest value at 0.5 to 1) was measured and
  lost: the error grew to 3.7e-7, because it pushes matrices whose largest value is 4 to 8 lower.
- A scale per row would reach 3e-8 (the rows of `ssm_alpha` differ by up to 3.5e5), at the price
  of a vector of exponents per matrix and a pass to make it. Not worth it this far below the
  activations' rounding.

Per-tensor data: [kernel-measurements.md, "Float matrices"](../experiments/kernel-measurements.md#float-matrices-2026-11-12).

</details>

**Weights beyond the range of f16.** A weight above 65504 is an infinity in the tile; F16Flush
overflows from weights of about 1000 (sums of 64 products of a weight and a value up to 1).
`WeightRange::of` reads a float matrix's largest magnitude; the loader asks it once per float
matrix a product reads (`Mat::range`, read by `blocks/arena.rs` for both pipelines).

| Largest weight | Path |
| --- | --- |
| up to 512 | any (64 products of at most 512 stay below 2^15) |
| up to 65504 | f16 (f32 sums) only |
| above, or an infinity or NaN in the file | no tile kernel: every matrix that reads the same input runs on the decode kernels in launches of eight rows, on the weights as stored (with int8 activations for a quantized one among them, also under `Precision::Exact`) |

Held by `float_weights_beyond_f16_are_multiplied_by_the_kernels_that_hold_them` (a made-up model
with weights of 61440 and 7e4: logits as close to the reference as without them; without the
rule they are not numbers). The layout probes time such a matrix on the tile kernels by its type.
`qwen4exp`'s wide steps ask the range before every float product; its quantized matrices go
through `Kernels::product`, which needs none.

**Small weights.** Below 6.1e-5 a weight loses at most 2^-25 absolute.

- The f16 path stays within a bound derived from each step's rounding
  (`tiny_float_weights_are_off_by_at_most_the_spacing_of_f16_subnormals`).
- F16Flush loses more, and not through the weights: the tensor cores round its f16 sum after every
  8 products (reproduced on the CPU bit for bit for 99.7 % of outputs), in units of the activation
  row's power-of-two factor. A partial sum below 1.2e-4 is rounded to a multiple of 2^-24 of that
  factor, so an output can be off by up to `n_in / 8` times that whatever its own size. An output
  whose weights are small next to the activations feels it (Flash-Next's `ssm_alpha`: 3.3 % of
  the sum of magnitudes at worst, 0.045 % rms over all outputs). The tests take this absolute
  term off before comparing the path with its emulation.

**Error** (`tests/prefill.rs`, `prefill_matmul_on_real_tensors`): f16 path 0.02 to 0.04 % rms,
F16Flush 0.04 to 0.06 %, on synthetic and real tensors. Against the product of the f16-rounded
operands summed exactly, f16 is within 3e-6 and F16Flush within 1e-3 of the sum's magnitude.

**Rows.** Up to 8 rows the decode kernels are as fast or faster and exact; from 9 on the tile
kernels win, so the float types have no decode rows. F16Flush is not faster for F32 (its large
shape uses all 128 registers, 64 for the raw bytes of the next two items).

## LoRA kernels

`crates/cuda/kernels/lora.cu` (loaded as its own module, `lora.fatbin`) and the Vulkan shaders
`lora_rank`, `lora_add`, `lora_embed_add` and `hidden_f32` add an adapter's low-rank delta to a
product's output, with plain `f32` adapter matrices and one scale per row and adapter from the
step record:

- `lora_rank` computes `tmp[row][r] = sum_i A[r][i] * x[row][i]`: a block per row on CUDA (warps
  take the ranks), a workgroup per row on Vulkan (`grid_1d`, folded over x and y), one rank at a
  time.
- `lora_add` adds `scales[row * stride] * sum_r B[r][j] * tmp[row][r]` to `y[row][j]`; `stride`
  is the number of adapters of the model, so one adapter uses a pointer into the row's scales.
  `B` is stored transposed (rank rows of `n_out` values) for coalesced reads along the output;
  rows are on grid.x (x/y on Vulkan with the output block on z) and output blocks on grid.y, so
  no row count caps at 65535.
- `lora_add_picked` is `lora_add` for the wanted rows of the output head: the scale of row `row`
  is that of record row `row_offset + ares_step_out_rows(step)[row]` / `step_out_row(step, row)`,
  so rows whose scales differ in one step read their own.
- `lora_embed_add` does the same from the embedding table's flipped pair, reading each row's
  token through `ares_step_tokens` / `step_token`.
- `hidden_f32` writes `silu(gate) * up` in plain `f32`, which an adapted down projection reads
  when the model's own SwiGLU output is quantized for the weight path.

## Many-row expert kernels

`kernels/expertrows*.cuh`, `ares_cuda::ExpertRowKernels`. The experts of a MoE layer for any
number of rows on the tensor cores, for prompts and windows of drafts. Every weight type (see
[Experts in every weight type](#experts-in-every-weight-type)); written for Flash-Next's gate
and up IQ2_S, IQ2_XXS, IQ1_M and down Q2_0. Three stages, all on the device; the host never
reads the picks.

| Stage | Entry | What |
| --- | --- | --- |
| Plan | `plan_rows` | From a route record (`n_rows * top_k` ids and weights), a stable counting sort by expert: an expert's pairs (row, pick) in order, cut into items of at most `tile` pairs (8, 16, 32 or 64). One launch up to 1024 pairs, three above (count and rank with `__match_any_sync`; counts to positions; scatter). Lists each expert's first position, the items `(expert, first, count)`, the row and router weight at each position and each pair's position. A pair whose id is out of range is dropped. The next kernels launch for the most items a plan can have and the surplus blocks return at once, so nothing waits for the count. |
| Gate and up | `rows_gate_up` | A block takes an item and 64 hidden values, a warp 16: 16 rows of gate and of up against all pairs of the item, so the weights are read once for all of them, at the address a table of one `u64` per expert gives (0: absent). |
| Down | `rows_down` | The same with down's type; the weighted output is added to the row's sum with `red.add`, in fixed point. |
| Sums | `rows_sum_add`, `rows_sum_fold` | Sums computed elsewhere (the CPU's) into the rows' fixed-point sums; at the end of a layer each row's sum, rounded once to f32, into its output. |

**The rows' sums are fixed point** (#363): a 64-bit integer a value, in units of `4^e / 2^32` for
a row whose activations were divided by `2^e` (their largest magnitude lies in `[2^(e-1), 2^e)`;
the experts' output grows as the square of their input). The router weight of a pair carries the
row's power of two, so the products come out in the units of the sum and are rounded to the nearest
unit before `red.add` (`ares_er_sum_shift`, `ares_er_fixed` in `expertrows_down.cuh`). Integers add
to the same bits in any order: a row's sum depends neither on the schedule of the blocks, nor on
which round of a layer computed which expert, nor on when the CPU's sums came. With f32 `red.add`
the 35B's prompt steps of more than eight rows changed in their last bits from run to run, and a
long prompt carried that into another first token. A unit is far finer than what an expert's f16
hidden values and its weights carry; `rows_of_any_magnitude_keep_their_precision` and
`a_rows_sum_is_the_same_bits_whatever_the_order_of_its_adds` (`tests/expert_rows.rs`) hold it to
the exact layer and to the bits.

**Gate and up, in detail.**

- The weights are the A operand of `mma.m16n8k16`, decoded in registers from the file's bytes
  into f16: codebook magnitudes come out as `1024 + m` (Marlin's trick) and one fused
  multiply-add with the scale; signs are XORed into the sign bits from a table of masks in shared
  memory.
- The activations are the B operand, gathered by `cp.async` from the f16 rows of
  `prepare_prefill_activations`.
- A thread of a quad takes one sub-block of 32 values of every 128 (the order of K inside an
  `mma` is free if both operands share it).
- The epilogue makes `silu(gate) * up` in f32, divides by a power of two per pair and 64 values
  (no f16 overflow), and stores f16.

**Down (Q2_0).** A word of 16 codes gives the operand pairs (value j, value j + 8) with one shift
and mask, so the hidden values are stored in that order. A block of 64's product is scaled as it
is added to the accumulators.

**Invariants and limits.**

- **A row's hidden values are the same bits** alone and in a batch within one family of kernels and form of
  rows (tested), and its sum does not depend on the order of the adds. Which family and form run ("Two families" below)
  depends on the plan's tile and on the measurement at load, so a row can have other bits alone than in a
  prompt, and in another load. That is within the owner's rule that greedy output may differ from run to run
  as long as it is not wrong ([overview.md, "Scope"](overview.md#scope)). Whether the sum is atomic or ordered stays an
  argument of the down kernel: without the branch nvcc gives the 16-pair Q2_0 kernel 64 registers
  instead of 70 and it is 5 % slower.
- **An expert without an address is not read**: its pairs add nothing, are counted
  (`missing_pairs`) and the expert is flagged, so the caller knows what to fetch. One plan serves
  several calls with different tables (the waves of a layer).
- **No device wait, no host share.** So the decode kernels stay for a generating sequence's steps
  and windows of up to eight rows. Flash-Next's prompt slices run here; the host gives each round
  its address table and brings what a table lacked
  ([flash-next.md](flash-next.md)).
- **Error**: 0.04 to 0.10 % rms against f64 on the dequantized weights, over all 28 types as gate
  and up and as down (test bound 0.2 %); rows scaled by 1e-4 to 1e5 in one call stay within 0.2 %.
  The decode kernels, with int8 activations and hidden values, are at about 1 % (bound 5 %).
- **Shape**: width in steps of 128, inner width in steps of 64 (`ExpertShape::check_rows`, asked
  when a model opens for wide steps).
- **Memory per row** for Flash-Next (ten picks): 5.2 KB f16 activations, 13.2 KB hidden values,
  0.12 KB plan, 10 KB output.

**Two families** (`src/experts/tiles.rs`, [expert-int8.md](../experiments/expert-int8.md)). What is
above describes the *first* kernels: a loop for each role, f16 rows, f32 sums. Beside them the products
are *written once* (`kernels/expertrows_tile.cuh`): gate with up, and two strips of down, go through one
loop over chunks of 128 values of K, on NVIDIA's cards, for the twelve types with a reader
(`kernels/expertrows_read.cuh`: Q4_K, Q5_K, Q6_K, Q8_0, IQ4_XS, the IQ3 and IQ2 types, Q2_0, IQ1_M).

- **What is loaded.** A kernel's code takes VRAM from when it is asked for, so only those of the types that are
  measured are. Classes 8.6 and 8.9 have run; 12.0 and 7.5 have not (expert-int8.md).
- **The reader.** The four lanes of a row load its bytes in 16-byte pieces in the order they lie in, 128
  or 256 values at a time, one unit ahead. The pieces wait in registers, go to shared memory, and the
  lanes read their fields there. The first kernels load each field from global memory: a load touches a
  line a row, and the load unit takes them one after the other.
- **Form `Halves`.** f16 values on `mma.m16n8k16` with f16 sums, added to f32 every 64 values. Twice the
  rate of f32 sums on a GeForce card, 7e-4 from the exact layer instead of 4e-4.
- **Form `Bytes`.** Signed bytes on `mma.m16n8k32`, i32 sums. A row has a scale for every 128 values, so
  have the hidden values. The weights get one as well: the codes of the chunk's blocks times their scales,
  less their minimums, become bytes of the largest value the chunk can hold, five instructions for four
  codes of any type. 2 to 3 % from the exact layer. A NaN in a damaged weight comes out as an
  ordinary value, where f16 shows it.
- **A plan for both stages.** A kernel for fewer pairs than the plan's tile takes the items in parts
  (`ares_ert_item`), so each stage runs the block it is fastest with.
- **The choice** is measured at load (`ExpertRowKernels::measure`, some 20 ms a type and role): the most
  exact of the three within 5 % of the fastest, at each tile of a plan. `Bytes` are considered only for
  plans with items of 32 pairs and more, where an expert has ten pairs on average: those are prompts. Steps of
  reply rows alone, and every call under `Precision::Exact`, keep f16; a reply's row in a step with a piece of a
  prompt takes that step's form. A pass keeps its chunk's form for its items of every tile. The caller asks for the form
  (`rows_form`), makes the rows (`prepare_rows`) and, in a pass, copies them by their parts
  (`rows_sections`).

**The rows' sums lie in two words.** A value's low 32 bits are added with an atomic that returns what was
there, its high 32 bits only where the value or a carry needs them: the same 64 bits in any order, and half the
memory traffic. At 8192 rows the sums of a layer of the 35B are 134 MB, beyond any L2 cache, and adding to them
took most of down's time.

**Speed.** From 16 rows on they match or beat the decode kernels (about 2x at 64 rows, 10x at
1024, 13x at 4096 for IQ2_S); below that it depends on type and card, so no constant picks the
family. Below 1024 rows the weights' loads bound them (each lane reads 2 to 4 bytes of a 41-byte
row per step, eight rows at a time); above, the products. Tried and documented in the kernels'
comments, none closing the gap: branching around unused columns, deeper pipelines, activations
resident in shared memory, L2 prefetch hints, f16 sums. The layout of the loads was what held them: the
second family reads the weights in order.
Tables: [kernel-measurements.md, "Many-row expert kernels"](../experiments/kernel-measurements.md#many-row-expert-kernels-2026-11-11).

## Experts in every weight type

`kernels/experts.cu`, `kernels/expertrows*.cu`, `ares_runtime::expert_store::cpu`. An expert's
three matrices may be in any of the 28 types.

- Gate and up of a layer share one type (one kernel computes both rows against the same
  activations; the loader refuses a layer where they differ). Down has its own. Types may differ
  by layer.
- A row must be whole blocks of its type and whole groups of 32 values (`ExpertShape::check`): a
  type with 256-value blocks cannot hold a down matrix whose rows are Flash-Next's 640 hidden
  values.
- The router (`ffn_gate_inp`) must be F32.

### Decode kernels of the experts

`ares_expert_gate_up_<type>` and `ares_expert_down_<type>`: templates of `expert_ffn.cuh` over the
decode traits of the weight kernels, for all 25 quantized types. The floats have a trait with the
same interface (`EngExpertFloat`): the weights as stored times the int8 activations, so every
expert computes `W x^` for the rounded activations `x^` and the host can compute the same.

- **Variants for 1, 2, 4 and 8 rows** (`_r1`, `_r2`, `_r4`, no suffix; `EXPERT_ROWS` in
  `src/experts.rs`). A kernel issues the loads and products of all its rows for every expert,
  picked or not (the row loop is unrolled into predicates; branching per row was 30 % slower), so
  smaller steps get smaller kernels.
- **Invariant: a row has the same bits in every kernel and every form**
  (`a_row_gets_the_same_bits_alone_and_in_a_batch`).

Speed forms (same bits as the plain template):

| Form | Types | What it changes | Chosen |
| --- | --- | --- | --- |
| Down in fields, `ares_expert_down_fields_q2_0` (`kernels/expert_down_q2.cuh`) | Q2_0 down, inner width whole blocks of 64 up to 2048 | every block of a row its own lane (10 lanes a row at 640 values; `FIELDS_ROWS` rows per lane: 2, or 3 in the 8-row kernel); scale and codes from the 5 aligned words around a block (an 18-byte block at any even address) with funnel shifts; codes multiplied in their fields (`(word >> 2m) & 0x03030303`, four values 4 apart) against hidden values stored in that order (`ares_hidden_position`, order 1; `ExpertKernels::hidden_order`). Lanes of a row added in a fixed order. | always for Q2_0 |
| Whole rows, `ares_expert_gate_up_whole_<type>` | IQ2_XXS, IQ1_M (`WHOLE_ROW_GATE_UP`) | each group of lanes takes a whole gate row and up row, and only rows that picked the expert | per type, fixed (faster on the three cards of the two tested classes) |
| Second shape of gate and up, `_w4_` | IQ2_S, Q4_K, Q5_K (`GATE_UP_SHAPED`) | 4 warps a block of 32 values, each 8 two at a time, against 8 warps of 4 in turn; at one row (and two for IQ2_S) held to 64 registers so 8 blocks share a multiprocessor | measured per device, up to 4 rows |
| Down in rows, `ares_expert_down_rows` | Q5_1, Q8_0 (`DOWN_IN_ROWS`, the UD files) | a warp takes 4 output rows whole, so no lane idles in a row of 20 blocks | measured per device, per row count |

Why Q2_0 down has its own kernel: the template took 2 output rows a warp and 4 lanes a block, so
at 640 hidden values half its lanes idled in a row's second step; it spread every 2-bit code into
a byte before `dp4a`. Tried and slower: sign-mask tables in shared memory instead of
`__vcmpne4`, the inner width split over two lane groups, deeper unrolling.

**Measured per device** (`ExpertKernels::measure`, `src/experts/measure.rs`). When a part opens, a
probe times both kernels of each expert shape that has two:

- on the first 8 experts of the first such layer (IQ2_S's speed depends on the codebook rows its
  weights name);
- for steps of 1, 2, 4 and 8 rows that pick as a model does (a row shares a fifth of its experts
  with the next);
- each run after writing twice the L2's bytes (a layer finds no other layer's experts there);
- gate and up up to 4 rows (at 8 the result depended on how much memory the slots span, which a
  probe cannot show); down timed in the whole layer after gate and up (alone, a burst's down
  matrices sit in L2);
- the other kernel only when 2 % faster. Once per device and shape in a process; the log says
  what was measured. `expert_layer_bench` times every form on a layer's own experts.

**Every choice is speed only.** The second shape writes the first's hidden values. Down in rows
sums in the template's order: a lane sums its units of a row for one expert, weights that sum and
adds it to the row; before the warp sum the lanes rotate by `r * units_per_row` so each holds the
units the template's lane holds. Without that, a probe's noise once picked different kernels on
two loads of the same file and the replies differed (#147).

### Many-row kernels for every type

IQ2_S, IQ2_XXS, IQ1_M and IQ1_S as gate and up and Q2_0 as down have decoders written for these
kernels (`expertrows_types.cuh`). Every other type and role goes through an adapter
(`expertrows_mm.cuh`) that builds a gate and up or down decoder from the dense tile kernels' item
decoder (32 values as f16 pairs), so the engine has one tensor-core decoder per type.

- An adapted type decodes an item whole when a step begins and holds 16 words per row stream
  across the step; a written decoder makes each group as it is used. The down kernel (16 values a
  thread) decodes an item for half of it.
- Nine modules compile side by side: `expertrows.cu`, `expertrows_{k,i,l,f}.cu`, and
  `expertrows_t{1,2,3,4}.cu` with the kernels written once.

**Types slower than their bytes** (both cards; numbers in
[kernel-measurements.md](../experiments/kernel-measurements.md#experts-in-every-weight-type-tests-and-speed-by-type-2026-11-12-2026-11-22)):

| Type | Where | Why |
| --- | --- | --- |
| F32, F16, BF16, Q8_0 | decode kernels | bound by their bytes (a one-row step reads eight experts once) |
| TQ1_0 | decode kernels, 1.6 to 2.4x its neighbours | five values per byte in planes 32 values apart: five words of activations and five scales per lane, as in its dense decode kernel |
| Q6_K | many-row kernels, 1.3 to 1.8x the median | an item is 18 raw words per row stream, held for four streams and the step ahead |
| NVFP4 | many-row gate and up at 8 and 64 rows on the RTX 4070 only, 1.35 to 1.45x | not found |

### Experts on the CPU

`expert_store/cpu/kernels.rs`. Written kernels multiply the file's bytes with exact integer sums
per 32 values, as the device does:

| Role | Types | How |
| --- | --- | --- |
| Gate and up | IQ2_S, IQ2_XXS, IQ1_M, IQ3_XXS | codebook by a gather or by eight loads (each worker measures which is faster on its core) |
| Gate and up | IQ4_XS | 16 levels by a shuffle |
| Gate and up | Q4_K, Q5_K | unsigned codes into `maddubs`; the minimum from the activations' sum, which they carry per 32 values |
| Gate and up | Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, IQ4_NL, MXFP4 (`Block32`) | the down kernel of the kind on the rows' activations in value order (`Activations`, `RowIn::act`), the row of gate and the row of up side by side |
| Gate and up | Q2_0 (the MTP block) | the Q2_0 down kernel on activations laid out in its bit planes once per job (`Activations`, `Order::Planes`) |
| Down | Q2_0 | hidden codes stored in the order of its planes (`Order`) |
| Down | Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, IQ4_NL, MXFP4 (`Block32`) | hidden codes in value order, `maddubs` or AVX-VNNI's `dpbusd`; signed codes (Q4_0, Q5_0 less their offset, IQ4_NL's and MXFP4's levels) or the minimum from the hidden codes' sums (Q4_1, Q5_1) |
| Any other type and role | all | each row decoded by `ares_quant::dequantize` and multiplied in f32 with the same rounded activations, once for all rows of the step that use the expert |

- The written kernels need x86-64-v3 (AVX2, FMA, F16C, BMI2). Without it every type takes the
  decoded path in portable code (`Features::vector`).
- On one core the kernels are bound by decoding, not bytes. A down task takes four rows of the
  matrix at a time for a pair alone in its call (the chain of 20 block sums bounded it). IQ3_XXS's
  signs from the parity of their index were slower on an efficiency core and are not used.
- **A job** (`LayerJob` in `cpu/mod.rs`) is a layer's experts for one step, cut into tasks the
  workers claim in order: gate and up in pieces of 32 hidden values, down in pieces of 64 outputs
  that wait for their expert's hidden values. An expert's down pieces follow the next expert's
  gate and up pieces, so memory-bound down runs beside core-bound gate and up. The parts of an
  output chunk are added in the order of the experts: **the sums do not depend on which worker
  ran what.**
- **Many rows of an expert** (`RowsJob` in `cpu/rows.rs`, `cpu/panels.rs`) are the job of a wide step or a
  pass, for the types of 32 values a block (`Block32`), Q4_K and Q5_K on both sides. A worker takes a whole expert with
  up to 128 of its rows. It decodes 64 rows of a matrix at a time into a *panel* and multiplies it
  with every row of activations.
  - In a panel the codes lie in the order of the products: 4 values of 64 rows side by side, so that one
    broadcast of 4 activation codes meets eight registers of weights and no sum is added up across a
    register. Sums over 32 values are exact integers, as everywhere.
  - The unsigned side of `dpbusd` is the activation's code plus 128; 128 times the panel's sums is taken
    off. Hidden values of a squared ReLU are not negative and nine of ten are zero in Mistral 5 Nano: they go in as
    they are, and four zeros side by side are passed over.
  - Eight rows of the matrix are decoded side by side, and the bytes of the next eight are fetched
    ahead: the memory is the limit up to some sixteen rows of an expert.
  - Without AVX-VNNI pairs of products add up in 16 bits, which Q8_0's and IQ4_NL's codes do not fit:
    those types stay with the decode steps' kernels in pieces of eight rows.
  - The outputs are added to the rows' sums in the order of the tasks, by whichever worker has nothing before it
    to wait for: the bits do not depend on who ran what here either. No worker begins a task more than two for
    each worker beyond the one that is added next, so a slow one does not pile the others' outputs up.
  - A job takes ordinary memory for the sums of every row of the step (3 KiB a row on Mistral 5 Nano, 96 MiB for
    the 32 768 rows of the longest pass the CPU takes part in) and three outputs of 128 rows a worker:
    `RowsJob::most_bytes`. A load books it in `--ram` with the page-locked buffers, one job a device.
- CPU and device agree to rounding, not to the bit (the float additions run in another order).
- Whether a miss goes to the CPU or over the link is the store's cost model (`CostModel`, per pair
  of types, measured): [experts.md](experts.md). Nothing names a type as slow.

### Tests

| What | Bound |
| --- | --- |
| Decode kernels, every type as gate and up and as down, generated blocks at 512 and 128 values and at the real widths | hidden values within 0.50 of their rounding step (test 0.51); output within 1.5e-7 of the exact sum over the device's hidden values; layer within 1.0 to 3.4 % of exact arithmetic |
| Many-row kernels, same types, every tile, both sums | 0.04 to 0.10 % rms |
| Real tensors as experts (`ARES_TEST_GGUF=<model file>`, the largest tensor of each type) | 19 types between the test files; TQ1_0, TQ2_0, MXFP4, NVFP4, Q1_0 on generated blocks only |
| CPU against device, made-up models of 28 type pairs, half the experts missing | 2.2e-7 to 4.6e-7; up to 2.3e-3 where a hidden code falls on a rounding boundary (test 1e-2) |
| Whole made-up models against the CPU reference, one and two cards | `models_of_other_expert_types_answer_as_the_reference_in_every_placement` |

## Layer kernels

`kernels/layers.cu`, `ares_cuda::LayerKernels`. Everything a `qwen35` block does between its
products; the same kernels serve `qwen4exp`, whose recurrent layers differ only in the output
norm's gate, and the delta product of Mistral 5 Nano ([recurrent-kinds.md](recurrent-kinds.md)).

| Kernel | What |
| --- | --- |
| `embed_gather` | the embedding rows, all 28 types |
| `head_norm` | norms per head |
| `conv_window`, `conv_commit` | causal convolution with its window of earlier rows |
| `delta_window`, `delta_commit` | gated delta rule: a window that reads the state, a commit that writes the accepted prefix. A step with a draft-tree segment runs `delta_tree` in place of the window (the same rows, plus the tree walk): the walk costs registers (213 and 198 against 167 and 168 on sm_89), which would cost every other step blocks per SM |
| `stream_step` | the write of a half into streams that constants mix, with up to two reads behind it ([recurrent-kinds.md](recurrent-kinds.md#streams-that-constants-mix)) |
| `gated_norm_quant`, `hidden_quant` (and `_f16`) | gated output norm and SwiGLU fused with the quantization of the next product's activations |
| `rope_table`, `attn_prep` | rotary table and the preparation of queries and keys |

- **The rotary table is built per step in f64**: an f32 angle is off by about 0.01 rad at position
  262k.
- **YaRN** scales the table's angles past the trained context (#344): the angles of low frequency
  are divided by the factor, those of high frequency kept, a ramp blends the pairs between, and
  cosine and sine take a magnitude. The CPU references and the devices take the same arithmetic
  from `crates/model/src/yarn.rs`, a port of ggml's. A file's `rope.scaling.*` keys set it; else
  a load turns it on only when `--max-request-context` lets one request hold more than the
  trained context, never by `--context` alone (the factor rounded up to a power of two,
  `yarn::served_context`), and the SSD cache's fingerprint names it. Muse
  Glimmer, whose rotated layers are all windowed, has none; the DFlash drafter keeps its own
  positions unscaled, which can only cost acceptance, never a token.
- **A step record**, uploaded once per step, tells the kernels each row's sequence and state slot,
  positions, how many rows were accepted, and which rows are certain: a prompt row or a row
  without a draft writes its state directly and needs no commit.
- Against the f64 CPU reference each kernel is within 7e-7. A chain of all 18 recurrent blocks
  of Qwen3.5-0.8B with the weight kernels between is within 1.0e-3 to 1.5e-3 with exact products
  and 1.6e-2 to 1.9e-2 with int8 activations (the weight kernels' rounding).
- **The row walk** of the delta rule: two lanes a matrix row, 64 rows a block, 16 rows of the
  segment staged at a time (the best of ten shapes measured). Sequential in the rows; bound by
  memory for decode rows (it moves the block's state).

**Invariant: a row of a draft window has the bits of the row alone.** The convolution takes its
window from the raw inputs of the rows before; the delta rule carries the matrix row to row in
registers exactly as a one-row step stores and reloads it; the commit replays the accepted rows
with the same operations (`crates/model/tests/qwen35_windows.rs`: outputs, state and logits, bit
for bit).

### The chunked delta rule

Direct segments of a prompt of at least 64 rows (`DELTA_CHUNK_MIN_ROWS`) run the delta rule in
chunks of 16 rows on the tensor cores (`kernels/layer_delta_chunk.cuh`, a port of Basalt's
`gdn_prompt.cu` after Infernix's chunked formulation and ninfer's recurrence; #251).

1. A preparation kernel per chunk and key head computes the chunk's solve
   (I + L)^-1 diag(beta), its decayed q.k products and the decay sums, and leaves them with q and
   k as f16 in place of the q and k it read. Safe because a window's commit replays only segments
   that were not direct; the chunks take no memory of their own.
2. The recurrence carries each stripe of value columns of a head in its warps' `mma` accumulators
   over the segment's chunks (K S, Q S and the update K^T Delta on f16 operands summed in f32; the
   solve and q.k on TF32).
3. The row walk takes the rows past the last whole chunk from the state the chunks left.

- Stripe width 16, 32 or 64: `delta_path` takes the width whose blocks the device's
  multiprocessors finish first (`chunk_stripe`).
- Decode rows, draft windows and commits always take the walk.
- **On by default only on tested classes**: compute capability 8.6 and 8.9
  (`DELTA_CHUNK_CLASSES`). A class joins the list once `ares-cuda`'s `layers` test and
  `layers_bench` have run on it. Blackwell (12.0) is owed (ptxas spills 16 bytes in the stripes of
  32 and 64 there and on 10.0); Turing's paths (f32 products for TF32, a shared word for
  `mbarrier`) were held to the walk on 8.6 and 8.9, not timed.
- Tolerance against the walk: 3e-3 of the largest value and 2e-3 rms for outputs and state
  (`crates/cuda/tests/layers.rs`), with short memories (decays near 0.5) and long ones (0.98 to
  0.9999, 4096 rows).
- **A prompt's rows depend on where its steps begin** with chunks, which the walk's rows do not.
  With an f16 state the chunks carry the matrix in f32 over the segment and round once at the
  end; over a long memory they are closer to the f32 walk than the f16 walk is.

Speed: [kernel-profile.md, "The chunked delta rule of prompts"](../experiments/kernel-profile.md#the-chunked-delta-rule-of-prompts-2026-12-09-251).

### The state in f16

`StateFormat::F16` halves the state (about 150 MiB per sequence for the 27B). **The row walk then
rounds the matrix to f16 after every row**, in a window, in a prompt's walked rows and in a
commit, because a one-row step stores the rounded matrix: a walked row must not depend on the
step that computed it. Chunks are the exception above; windows, decode rows and commits never take
chunks.

- On the CPU reference (0.8B, 1000 tokens), rounding after every step moves the logits by a KL of
  1e-6 to 3e-6 and never changes the top token, but the error grows with length. Rounded once (a
  checkpoint) it is 1e-8 for f16 and 1e-4 for int8 with a scale per row; int8 per head is
  unusable.
- The live state defaults to f32 until f16 is measured on the 27B and long sequences.
  Checkpoints can be f16.

## Attention kernels

`kernels/attention.cu`, `ares_cuda::AttentionKernels`, `attention::Planner`. They read K and V in
the stored formats, with no copy in another type.

- **Entries.** A sequence is a table of entries of 128 cells, the same for every layer. An entry
  is exact (K and V rows in f16) or converted (per KV head the mean and the rows of K, then V, in
  the bytes `ares_quant::kvhead` stores). `f16` and `q8` (no mean) are written straight into
  converted entries. For `q7` to `q4` the first tile and the newest tiles are exact, and a full
  tile is converted with its mean when the policy says so.
- **One kernel template** serves all 36 pairs of K and V formats (a switch per chunk), over dense
  windows and lists of ranges, for several sequences in a step, and prefixes that several
  sequences share.
- **Plans.** The planner cuts a step into items of one block each; their results merge as
  log-sum-exp states, so a head can be computed over any split of its cells.

| Shape (`AttnShape`) | Vectors | Use |
| --- | --- | --- |
| `Decode8` | up to 8 | one decode row (over quantized converted entries it runs on the direct kernel) |
| `Decode16` | up to 16 | two column tiles |
| `Decode48` | up to 48 | eight rows of 6 heads |
| `Wide64` | up to 64 | items of a list of ranges in wide steps |
| `Prompt128` | up to 128 | a prompt's rows over one range that starts at a multiple of 32 (`kernels/attn_prompt.cuh`) |

**Accuracy.** Writing is bit-exact against the formats' golden files and `KvHead` (appends,
drafts, conversions). Reading is within about 1e-3 of the largest output element of
`KvHead::attend` on the same bytes (the f16 operands of the tensor cores), independent of the
format. `a_prompt_step_cut_for_several_waves_equals_the_reference_for_every_pair` checks every
16th row of a prompt step for every pair (bound 1.2e-2); one missing cell is below that bound,
which the planner's host tests rule out.

### Generated rows

`Planner::window`. **Invariant: a decode row and the rows of a draft window give the same bits
alone and together**, or a reply would depend on what was drafted. Three things decide a row's
bits, and each is fixed by the row alone:

1. **Pieces** are those of a step holding only that row: the whole budget of blocks (three per
   multiprocessor over the device's KV heads, at most 64 pieces) cut over the entries the row
   reads. Rows of a window that read the same entries share pieces and items, so cells are read
   once for all; a window that begins a new entry is two tiles of rows. Other sequences change
   nothing, and these rows read no prefix together with other sequences. A sliding-window layer
   plans its generated rows as sparse ranges of their newest cells (`Planner::sparse_alone`),
   with the pieces of the row alone whatever else the step holds.
2. **The kernel** is the tensor-core kernel in a decode shape (8, 16, 48), for one row as for
   eight: a vector's arithmetic is the same whatever shares the item; cells past a row's own are
   masked to exact zeros. The direct kernel (faster for one row over quantized K and V) is not
   used for these rows: no kernel with its arithmetic reads the cells once for a window. It still
   serves rows over a list of ranges (`qwen4exp`) and the MTP chain's links, whose results are
   proposals.
3. **Entries** are the caller's: with `q7` to `q4`, rows past the position where a tile leaves the
   newest cells read it converted, through the item's swapped entry for sparse rows and the
   nodes of a draft tree as for dense windows. An item reads entries of one kind, exact or
   converted, and an entry's number is a slot of that kind's pool: the planner cuts a row's cells
   by the kinds of the entries it reads, the swapped one included, and stops on an item that names
   an entry of the other kind. Until 2026-12-22 the nodes of a tree were cut by the table's kind
   and read the exact pool at a page's number (#469).

**Wide windows.** A window of more than 48 vectors (9 rows of the 27B's 6 query heads per KV head,
5 of Flash-Next's 12) is two items over the same pieces and decodes every cell twice; a server's
windows are not that wide unless `--window` asks for it. A 96-vector shape that reads once was
built and was slower up to 16k to 64k cells; it is not taken
([kernel-profile.md, "Lever 3: attention for wide windows"](../experiments/kernel-profile.md#lever-3-attention-for-wide-windows-2026-11-30-14)).

### Rows of a prompt

`AttnShape::Prompt128`. A prompt's rows are cut into tiles of up to 128 vectors (21 rows of the
27B's 6 query heads), the tiles of a step as equal as they can be (`row_tiles`: a short last one
would go to a decode kernel, whose few blocks read the whole context in a launch of their own), each
tile into the same number of pieces.

**The cut** (`prompt_pieces`, `PlanConfig::prompt_budget`; #15):

- A cut costs the waves of prompt blocks it takes (`PlanConfig::prompt_blocks`) times the cells of
  a piece plus a per-piece overhead (queries loaded, a partial state written and merged): 448
  cells over quantized K and V, 224 where one is f16, measured with every piece count forced.
- The cut to beat fills the waves best within the decode budget (three blocks per multiprocessor
  over the KV heads). The prompt budget allows more: pieces for seven waves of prompt blocks
  over the heads, or the decode budget where that is more.
- Of the allowed cuts, the one with the fewest pieces within 5 % of the cheapest is taken only if
  clearly cheaper than the cut to beat: by 5 % with more pieces, by 10 % with fewer. (The waves
  are a model; cuts not clearly cheaper measured as often slower as faster.)
- Never fewer pieces than the budget's where the longest tile has more than 1.5 times the mean's
  cells.
- Several waves pay at the end of a long history and for wide steps; for a short history they can
  slow it by half. Examples per card:
  [kernel-profile.md, "Lever 5: the pieces of a prompt's tiles"](../experiments/kernel-profile.md#lever-5-the-pieces-of-a-prompts-tiles-2026-12-01-15).

**Configuration per pipeline.**

| Pipeline | Plan configuration |
| --- | --- |
| Dense | `AttentionKernels::plan_config`: prompt blocks per multiprocessor measured at load from the kernel's registers and shared memory |
| Mixture (Flash-Next, the 35B) | `PlanConfig::for_multiprocessors` with `prompt_waves` 0 (the decode budget) and the device's `held_vecs`: dense steps end at 2051 cells, later ones are lists, and partial states would cost expert slots |

The partial states the prompt budget allows are reserved in VRAM at load
(`PlanConfig::state_slots_bound`): about 0.49 MiB per multiprocessor for the 27B (13.8 MiB on a
28-SM RTX 3060, 63 MiB on a 128-SM RTX 4090).

**The kernel.** Items run piece by piece and KV head, so blocks that run at once read the same
cells from L2 (spreading cells evenly over one wave was 15 % slower). A block has 8 warps of 16
vectors and walks its range in chunks of 32 cells; queries in shared memory, the accumulator in
f32 registers, the next chunk's stored rows loaded into registers while the tensor cores work.

- **Scores in integers** (converted entries with K in `q8` to `q4`, `ares_attn_d*_p128i`). The
  query becomes a 15-bit integer per value (rotated, scaled, one scale per vector), split into a
  signed high byte and an unsigned low one; two int8 `m16n8k32` products per 32 values sum it
  exactly in int32; K's group scale is applied in f32. On GeForce cards int8 runs at four times
  the rate of f16 with f32 sums, so this costs what f16 sums would and is closer to the reference.
  The tile mean's dot products come from the same products (the K mean as 15-bit integers in two
  rows of a small tile, built by one warp per group before the tile).
- **P V** in f16 with f16 sums over a chunk's 32 cells, added to the f32 accumulator after each
  chunk: one rounding of a 32-product sum. (Summing in f16 over the whole range, as llama.cpp does,
  would grow with length.)
- **Phases.** A chunk has two phases between barriers: scores with V's decode, then weights and
  P V with the next chunk's K decode. Warps 4 to 7 compute first, 0 to 3 decode first, so a
  scheduler's two warps overlap.
- Exact entries and f16 K take the same kernel with f16 scores (`ares_attn_d*_p128`).
- **Turing** (64 KiB shared memory per block), head size 256: the prompt kernel has 4 warps and
  items of up to 64 vectors; the integer kernel does not fit, the f16 kernel takes converted
  entries too; the planner cuts larger items by rows (`PlanConfig::held_vecs`). Other Turing
  shapes: [devices.md](devices.md).
- **Sliding windows.** A sliding-window layer's prompt rows past the window are prompt-kernel
  tiles over an aligned range covering the union of their windows (`ITEM_SLIDING`, the window in
  the item's `window` field); the sliding mask is a template parameter of the prompt kernel, so
  the non-sliding kernels compile without it. On CUDA the tiles take a share of the prompt
  budget like dense prompt tiles, and with a tile mean a tile's pieces are of one kind, converted
  or exact, each on its kernel; Vulkan's prompt item holds one row of 16 query heads at most
  and keeps per-row sparse plans. The generated rows of a sliding layer use `Planner::sparse_alone`
  over their newest cells (above). The rings that hold those cells are described in
  [sequence-state.md](sequence-state.md#sliding-window-rings); the sliding tiles, spills and
  prompt A/B are in [experiments/muse-glimmer.md](../experiments/muse-glimmer.md).
- **Tensor-split merges.** The merge kernels (`ares_merge_wire`, `ares_merge_push` and
  `ares_merge_push2`) take the post-norm modes (`MergeNorm::PostNone`, `PostRows`, `PostQuantized`,
  `PostF16`, `PostBoth`): the summed partials are RMS-normed by `post_weight` with `post_eps` and
  added to the residual before the next half's norm, which is then written as the mode says.
  Muse Glimmer applies its post-attention and post-FFN norms this way under a tensor split.

### Rows that pick their cells, read together

`Plan::read_together`, `AttentionKernels::attend_together`, `kernels/attn_union.cuh`. The rows of a
prompt past an indexer's dense limit each read a list of some 2000 cells. Neighbouring rows pick much
the same ones, so a tile of up to 128 query vectors (16 rows of Qwen4-35B, 10 of Flash-Next) walks the
union of their lists once, on the prompt kernel. Numbers and what fell:
[experiments/prompt-attention.md](../experiments/prompt-attention.md).

- **Records.** `ares_attn_union` runs behind the hand-over of the lists, a block a tile: a bitmap of
  the blocks of 4 cells any row picked, then a record for every 8 of them (32 cells, one chunk of the
  prompt kernel): where each block lies (the pool, the far pool, or the copy of a far block in VRAM) and
  a word per row with a bit per cell. They lie in the block scores' scratch, which the selection was the
  last to read, so they cost no VRAM.
- **The kernel** (`ares_attn_d*_u128i` for K in `q8`, `_u128` for `f16`) is the prompt kernel with its
  cells from the records. The tile of K and V is decoded once for all rows. A warp then computes only the
  blocks its own rows picked: `ldmatrix` takes an address from every lane, so it gathers them out of the
  shared tile, and a cell one of its rows did not pick gets no weight.
- **Cells nobody wrote.** The last block of a sequence may have some, with any bytes in them. A weight of 0
  does not hide a NaN, so a record says for each block which cell is the last one picked, and the kernel
  takes zeros for those behind it.
- **The choice** is the device's, tile by tile. The rows keep their own items on the direct kernel; a
  tile that is taken marks them `ITEM_SKIP`, one that is not has empty items. It is taken where its
  union has at most half the cells its rows read on their own: both ways take as long at 57 % on an
  RTX 4070 and 52 % on an RTX 3060. A rule and no measurement at load, so it adds no variation of its own
  from load to load. The tiles start at the first row of a prompt's part in the step, so the last bits
  of a prompt's rows follow how it was cut, resumed or read beside others.
- **Who.** Rows of prompts in steps with so many that a row alone is one item (35 on 46 multiprocessors
  with two KV heads): fewer are cut to fill the device. Rows of replies and draft windows keep
  their items, so their bits do not depend on the step. Formats with a mean (`q7` to `q4`), rows with
  exact cells, Turing, AMD's cards and Vulkan read row by row.
- **Accuracy** is the prompt kernel's: about 1e-3 of a head's largest output.
- Where tiles and rows are in one piece, a row is finished by its item, without a partial state and the
  merge.

### Converting a tile

`AttentionKernels::convert`, `ares_attn_convert`. A block encodes its rows one group of 32 values
a warp (the scale search of `q7` to `q4`). Each tile is cut into as many row slices as fill the
device (`convert_slices`, by the kernel's occupancy: one block a tile in a prompt step, up to 128
for a decode step's one tile); every block computes the tile's mean, loading 8 rows ahead of the
sums. Same bytes as the golden files and `KvHead`. A window of R rows meets a tile edge in R - 1
of 128 steps, so this matters for windows
([kernel-profile.md, "The tile conversion at a window's edge"](../experiments/kernel-profile.md#the-tile-conversion-at-a-windows-edge)).

**Open.** Over long contexts the quantized formats are bound by decoding work, not memory, so
`q4` is not yet faster than `f16` although it reads a quarter of the bytes.

### Rows in host memory

A row of a far entry that has no copy in VRAM is read over the link where it lies. How a kernel asks
for it decides what that costs. With `cp.async.cg`, which passes L1, a cell of 544 bytes took 1250 ns on the RTX
5060 Ti, 16 times what the link needs for it; through L1 `cp.async.ca` takes 85 to 109 ns and ordinary
loads 88 to 111. The times fit 16 bytes asked for alone against a warp's pieces asked for together; no
counter was read. The RTX 3060 gains less (288 to 172 ns). A prefetch into L2 before `cp.async.cg` does not help.
From VRAM `.ca` is 3 to 5 % slower than `.cg`, so the tensor-core kernel takes it only for the rows that
`conv_rows` finds in host memory (`cp_async16_link`), and the prompt kernel for f16 cells of far
entries; a step whose far pool is a copy in VRAM says so (`AttendBuffers::far_in_host`). Turing copies
by ordinary loads past L1 (`ares_turing_copy16`) and was not measured. The direct kernel (up to 8
query heads a KV head) loads through L1 anyway. `far_blocks.rs`
(`cells_in_host_memory_cost_about_their_bytes_over_the_link`) holds both kernels to six times the
link's time.

### Copies of far blocks

`AttentionKernels::far_resolve`, `ares_attn_far_resolve` and `ares_attn_far_copy`
(`kernels/attn_far.cuh`, after Strata's `kv_stream_resolve`, MIT): what a layer keeps in VRAM of
the far pool's blocks of 4 cells that the rows of a step read
([flash-next.md](flash-next.md), "How the far pool works"). The resolve is one block of 1024
threads: each takes ranges of the rows' converted lists (null lists: every block of the cells a
row sees, for rows within the dense limit) and, per block of a far entry, keeps a
copy the map names (its stamp and reference bit) or claims the block for this call (-1 to -2 by
compare and swap); a clock sweep from the hand then gives each miss a slot, 1024 consecutive
slots at a time with a block-wide prefix sum, never one the call uses; evictions clear the map
only where it still names the slot, and the new places are written after them. The copy kernel
moves each miss's K and V rows of every head in 16-byte words, a block per miss
(2 x multiprocessors blocks of 128 threads). Why at least 1024 slots (`FAR_MIN_SLOTS`): the sweep
looks at 1024 slots at once, and with fewer one thread would see a slot twice. `ares_attn_append`
and `ares_attn_convert` take the map and forget what they write; `ares_attn_far_forget` the far
slots the host fills, and `ares_attn_far_reset` empties a layer's copies. The prompt kernels take
the map and ignore it (their rows read in place). Each resolve leaves the layer's counters
(lookups, copies, calls, calls short of slots) in four words of host memory mapped for the device
(`FarBlocks::totals`), which the host reads without a synchronization.

## The tensor-core cap of GeForce cards

GeForce cards run FP16, BF16 and TF32 tensor-core math with FP32 sums at half rate; professional
cards with the same silicon do not. gpu-unlock (https://github.com/Zagitta/gpu-unlock) removes the
cap on RTX 20, 30 and 40 at boot. The workarounds (int8 tiles; f16 sums flushed to f32) cost a
little exactness.

There is no build option and no runtime option. `Kernels::load` probes each device for about
10 ms (`tensor_cores_full_rate()`) and logs the result (`ares-server`, `load/products.rs`):

| Device | Tile kernels of the file layout | Device layout table |
| --- | --- | --- |
| Full rate | per type, the path the probe found fastest, the exact one on ties | measured, f32 sums on ties; kept table: f32 sums |
| Capped (the log names the remedy) | per type, the faster of int8 and F16Flush, the more exact on ties | measured, f32 sums on ties; kept table: f16 sums |

**Why there is no exact option** (`--precision` was removed, #54): exact products everywhere are
not a trade-off worth a choice. The faster path's text differs only slightly (int8 activations
1.05 % rms per product, f16 sums 0.05 %, against the f16 operands' 0.03 %). What exact products
bought, a text that does not depend on what else runs in a step, the fast path gives for generated
rows (see [Generated rows](#generated-rows)). A prompt row's rounding depends on its step's size, so
a text beside others or from the prompt cache may part at a near tie.

The development cards (RTX 4070, RTX 3060) are capped; the test machine's RTX 4060 Ti with
gpu-unlock reports full rate. Rates:
[kernel-measurements.md, "The tensor-core rates of the cards"](../experiments/kernel-measurements.md#the-tensor-core-rates-of-the-cards).

## A trap: synchronous uploads

A "synchronous" upload from ordinary memory returns when the data is in the driver's staging
buffer, not on the device, and a kernel on a stream does not wait for it. `DeviceBuffer::write`
therefore waits for the device, and the hot path uses only page-locked memory on streams.
