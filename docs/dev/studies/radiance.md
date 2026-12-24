# What Ares can take from Radiance's prompt path

[Radiance](https://codeberg.org/StillDeadcode/radiance) (Apache-2.0, C++ and HIP, AMD cards and x86
CPUs) reads prompts of Qwen4-35B-A3B at 11 000 to 12 000 tokens a second on an RX 9070 XT. Caldera
(MIT, Basalt on HIP) reads them at 4 000 to 6 300 on the same card. Issue #515 asks why, and what of it
Ares can use on every backend. Written 2026-12-24, not kept current.

**The answer in short.** Radiance has no trick in the model and leaves next to nothing out. It reads
2 048 rows a launch, every part of a layer fills the card, the large products are in 8 bits with one
scale for 128 values, the mixers and the attention in bf16, and the host never takes part in a layer.
The format is the small part of it: Caldera's 3-bit pack runs the same card's 8-bit units with a scale
for 128 values too and has a third to a half of the rate. The chip is a large part: on an RX 7800 XT
Radiance itself reads a third as fast. For Ares the comparison shows losses of its own that have nothing
to do with AMD or with the format:

- 28 to 35 % of the device time of a prompt goes to products that occupy 1 to 32 of the RTX 4070's 46
  multiprocessors, most of them 4 to 16;
- the first pass waits for the n-gram rows from the drive;
- a turn that replays rows spends about a second on them in a step of their own, nearly all of it
  waiting for the CPU's share of the experts.

## Sources, and what kind of claim is what

- **Radiance** is read at commit `fdf733d9` (2026-12-24). Paths that start with `core/`, `arch/`,
  `libr4d/`, `kernelcommon/`, `libavx/` or `data/` are relative to it. Its documents are linked.
- **Caldera** is read from its archive of 2026-12-23.
- **Ares** is read at `17bba22a`. Its paths start with `crates/` or are links.
- **"Measured by Caldera's authors"**:
  [their table](https://github.com/yassinsolim/caldera/blob/HEAD/docs/benchmarks/vs-radiance.md).
  Radiance 2.10.1 (an older commit than the one read here, with one line patched), Linux, ROCm 7.2. Its
  built-in measurement runs every prompt length once unmeasured first and empties the prefix cache.
  Nobody here repeated it.
- **"Measured by Radiance's authors"**: times in its comments and documents, nearly all on a Radeon AI
  PRO R9700. That is the RX 9070 XT's chip (`gfx1201`, 64 compute units) with 32 GB. Most are for
  Qwen3.8-Flash-Next split over two cards, not for the 35B.
- **"Our trace"**: four `nsys` traces of Ares on an RTX 4070 alone, 2026-12-16, main at `31ab5843`,
  UD-Q4_K_XL, `--ram 16G --context 131072 --parallel 1` with the MTP block. They were taken for other
  work. The files are not in the repository. The code that
  decides the shapes of the products has not changed since (`crates/cuda/src/kernels.rs:1448`,
  `:1489`), nor has the rule that replayed rows are a step of their own. **A traced run is slower than
  a plain one**: the same build read the same cold text in 1.95 s without `nsys` that day, against 2.41
  traced, and 4 036 tokens took 2.13 to 2.15 s in earlier runs
  ([qwen4-35b.md](../experiments/qwen4-35b.md)). So its rate of 1 600 tokens a second stands for 1 800
  to 2 000 in use.
- **"Estimate"**: our arithmetic. No AMD card was at hand. Nothing of Radiance was run.

## The numbers to explain

No drafts, tokens a second, measured by Caldera's authors:

| Card | Engine and file | 4K | 16K |
| --- | --- | ---: | ---: |
| RX 9070 XT, 16 GB | Radiance, IQ4R-V4 | 12 100 | 11 600 |
| R9700, 32 GB | Radiance, IQ4R-V4 | 11 800 | 11 400 |
| RX 9070 XT, 16 GB | Caldera, STQ 3 bit | 4 093 | 6 312 |
| R9700, 32 GB | Caldera, NVFP4 | 6 265 | 7 016 |
| RX 7800 XT, 16 GB | Radiance, IQ4R-V4 | 4 180 | 3 990 |
| RX 7800 XT, 16 GB | Caldera, STQ 3 bit | 2 507 | 3 426 |

- **The card with 16 GB is as fast as the one with 32.** On 16 GB, 4.28 GiB of the experts lie in host
  memory (the same page). So the copies over the link cost nothing that shows.
- **The chip is a large part.** The RX 7800 XT has nearly as many compute units (60 against 64) but is
  a generation older. Radiance reads the same file there at 0.34 of the rate, and at 16K only 1.16
  times as fast as Caldera.
- **The format is not the gap.** On the RX 9070 XT's generation both packs of Caldera run on the same
  8-bit matrix units, in FP8:
  - STQ is decoded to FP8 with one scale for 128 values, the width Radiance has
    (`src/models/qwen4exp/prefill/expert_fp16.cpp:82`, `prefill/gemm.cu:1956`, in Caldera). It still
    has 0.34 of Radiance's rate at 4K and 0.54 at 16K. Caldera's precision page says f16 for this path;
    its code takes that on other chips only.
  - NVFP4 is multiplied in FP8 too, with a scale for 16 values (`src/prefill/moe_fp4.cu:979`): 0.53 and
    0.62.
- **One difference seen in the code**, not timed: Caldera decodes its STQ experts into a ring and
  multiplies at most 16 of them in a launch (`gemm.cu:2259`), so a layer is a chain of 16 or more
  groups of launches. Radiance has one launch for all 256 experts and decodes inside it.

The arithmetic of the model, from its shapes (width 2048, 40 layers, 256 experts of 512 with 8 picks, 4
streams, mixer rank 256), in millions of multiply-adds for one token:

| Part | One layer | How often |
| --- | ---: | --- |
| Routed experts | 25.2 | every layer |
| Shared expert | 3.1 | every layer |
| Two stream mixers (down, up, inject) | 8.5 | every layer |
| Router | 0.5 | every layer |
| Delta-net projections | 33.7 | 30 layers |
| Attention and indexer projections | 28.6 | 10 layers |
| Sparse attention, 16 heads over 2 051 cells | 16.8 | 10 layers, past 2 051 tokens |

Without the attention that is 2.79 billion a token. At 12 100 tokens a second it is 67 TOPS (two
operations a multiply-add). The chip sustains 334 TOPS on int8, 330 on FP8 and 170 on bf16 (measured by
Radiance's authors,
[its instruction notes](https://codeberg.org/StillDeadcode/radiance/src/commit/fdf733d9307ee462d1ac270973b7b7c18fde8609/libr4d/isa/README.md?display=source#L84)).
**So Radiance uses a fifth of its card.** The RTX 4070 has 234 TOPS on int8
([kernel-measurements.md](../experiments/kernel-measurements.md#the-tensor-core-rates-of-the-cards)):
67 TOPS are within its reach too, for what fits into its memory.

## One prompt through Radiance

### How it is cut

- A step takes at most 2 048 tokens. The scheduler ends a chunk at every checkpoint of the recurrent
  state, and that interval is 2 048 (`core/rad_core.h:1279`, `core/sched/geometry.cpp:222`). Wider
  steps exist (`--prefill-span`) but are off by default (`core/rad_core.h:1287`).
- **A step runs all 40 layers for its rows, then the next step comes.** The order is chunk by chunk,
  not layer by layer as in Ares's passes. A layer's routed experts run in one pass over the whole chunk
  (`arch/qwen4exp_fp8/qwen4exp_fp8.cpp:705`, `arch/common/rad_block_moe_q.h:2825`). So do the dense
  parts: a launch has 2 048 rows, where Ares's have 512.
- A resumed prompt starts at the grid a cold prompt would have used. The rows between the checkpoint
  and the new ones are ordinary rows of the next chunk (`core/rad_core.h`, `prefix_exact`, line 1347).
  There is no replay step. The price: a turn reads up to a chunk again, which its authors name
  (`core/sched/geometry.cpp:228`). At this rate that is 0.17 s at most.
- The final mixer and the output head run for the rows that need logits only (`qwen4exp_fp8.cpp:2519`).
  Without a drafter, a chunk that is not the last stores the keys and values of the last layer and
  skips the rest of it (`qwen4exp_fp8.cpp:2232`).

### The order of a layer

`step_serial` (`qwen4exp_fp8.cpp:2362`): mixer read, then attention or delta net, mixer write, mixer
read, experts, mixer write. One queue. As long as the experts lie in VRAM or page-locked RAM, the host
only fills the queue and never waits for a layer's routing. Two things overlap:

- **Launches that share no bytes run side by side.** A pass is recorded with the byte ranges each
  launch reads and writes, and a launch gets no barrier when its ranges are free
  (`core/runtime/ctx.cpp:1260`). The shared expert's launches are placed between the routed experts'
  for that reason (`rad_block_moe_q.h:2834`). In a prompt its first product runs beside the router
  instead, so that the experts' gate and up have the card alone: beside it the pair ended later
  (`:2936`).
- **Copies of experts run ahead** (below).

### Stream mixers (hyper-connections)

Read in full because the largest difference to Ares lies here (`libr4d/r4d_hc_bf16.hip`).

- The stream is bf16 (`qwen4exp_fp8.cpp:1107`, `act_dtype` bf16). The down and up matrices are FP8 E4M3
  with f32 scales, decoded to bf16 for the product. The arithmetic is bf16 on the matrix units.
- **The down product and the inject are one product** of 260 rows (`:7937`).
- **It is cut along K until the card is full.** The rule aims for 128 workgroups and counts the tiles
  of rows and of columns (`:3996`, `:6892`, `:6897`). The comment gives the reason: without the cut a
  large decode step is left "with six workgroups on 64 CUs, a ~25% throughput cliff". For 2 048 rows of
  the 35B the rule gives two pieces of K: the rows of the chunk do most of the filling.
- For 512 rows and more, a workgroup norms 64 rows once for all 260 outputs, and the matrices are
  decoded once into the order of the matrix instruction (`:5451`, `:5472`). The normed stream is never
  written to memory.
- The up product, the gate, the mean over the streams and the block's input are one kernel that owns
  all four streams of a channel, so the gate values are never written either.
- Measured by Radiance's authors: 611 us for 2 048 rows at Flash-Next's shape, 10 240 x 320 (`:5448`).
  The 35B's matrices are 0.64 of that and its stream 0.8.

### Routed experts

`libr4d/r4d_moe_iqr.hip` (gate and up), `libr4d/r4d_moe.hip` (down, router, sort).

- **Grouping.** A stable counting sort on the card puts the rows of an expert side by side, as Ares's
  plan does (`r4d_moe.hip:36`).
- **Items.** A map lists pieces of one expert's rows. For gate and up a piece holds up to 160 rows in a
  full chunk of 2 048 tokens, 128 in a somewhat smaller one and 64 below that (`r4d_moe_iqr.hip:857`,
  `:1176`). One block takes 16 weight rows a wave, decodes 128 values of K once and multiplies them
  with every tile of 16 tokens of its piece (`:615`). For down a block takes 64 rows from a mean of 32
  rows an expert on (`r4d_moe.hip:3930`).
- **Arithmetic.** Gate and up: int8 weights times int8 activations with int32 sums. Down: the 16 levels
  of its codes, taken at their nearest int8 values, times int8 activations (`r4d_moe.hip:607`: each
  within 1.2 % of its level, so that one int8 product is enough). The hidden values are rotated and
  rounded to int8 again.
- **The fold.** The int32 sum of 128 values gets one fused multiply-add. The sum starts at
  `0x4B400000`, so its bits read as f32 are already the number plus a constant (`:81`). The weight's
  own scale is one f32 a row, applied once at the end.
- **The sum over the picks.** Every pick's output is written as a bf16 row, and a gather adds a token's
  eight rows in a fixed order (`qwen4exp_fp8.cpp:1328`, `rad_block_moe_q.h:3151`). No atomics, and the
  same bits every time.
- Measured by Radiance's authors in the engine, Flash-Next on one of two cards, microseconds a layer:
  gate and up 965 at 20 480 routed rows and 1 623 at 40 960 (`r4d_moe_iqr.hip:842`), down 633 and 1 097
  (`r4d_moe.hip:3917`). By our arithmetic that is 70 to 83 and 53 to 61 TOPS.

### Dense projections, delta net, attention, indexer

- **Dense.** The query, key, value and gate of the delta net are one 5-bit trellis matrix, the
  attention's query and gate another. The rest is int8. For a prompt the codes are decoded once into
  int8 tiles in scratch and multiplied by the int8 kernel (`libr4d/r4d_gemm_iqr.hip:10`): 128 weight
  rows by 128 rows a block, the weights straight from memory into registers
  (`libr4d/r4d_gemm_8a8_prefill.h:8`). Its authors give 160 TOPS for the
  tile it was measured against (`:43`, with gains of a few per cent for each later step) and 205 for
  their FP8 tile (the instruction notes above).
- **Delta net.** Chunks of 64 rows on bf16 matrix units
  (`libr4d/r4d_gdn_chunk_scan_k128_v128_c64_bf16.hip:30`).
- **Attention.** Dense up to 2 051 tokens. Past that every row reads its own 512 blocks through the
  kernel that decode uses: about 3 ms a layer for 2 048 rows at "a ninth" of the bf16 rate
  ([QSA](https://codeberg.org/StillDeadcode/radiance/src/commit/fdf733d9307ee462d1ac270973b7b7c18fde8609/docs/QSA.md?display=source#L218)).
  A form for eight rows over the union of their blocks takes 1.5 to 2.0 ms instead of 2.8 alone, but
  was no faster in the served engine and is off (the same document, line 338).
- **Indexer.** The scores read each key once for four rows. The selection is exact.

### What lies where, and what moves

Of the validated IQ4R-V4 file, 39.27 GiB, the n-gram table is 19.07 GiB and the experts with the MTP
block's are 16.25 GiB
([its 35B page](https://codeberg.org/StillDeadcode/radiance/src/commit/fdf733d9307ee462d1ac270973b7b7c18fde8609/docs/QWEN4-35B.md?display=source#L43)).

- **VRAM**: everything dense, K and V, and as many experts as fit.
- **RAM**: the n-gram table, page-locked and read by the card (`--ngram-placement auto` takes VRAM,
  then RAM, then the drive: `core/config.cpp:858`), and the experts that do not fit.
- **During a prompt**, a stager copies all off-card experts of the coming layers into a ring as large
  as two layers' shares, up to three layers ahead (`core/place/stager.h:20`, `:193`). It does not ask
  the router: "a prefill chunk routes to nearly every expert of every layer" (`:8`). A copy starts when
  the card reaches the layer three before, not as early as possible, since early copies slowed the
  layers they ran beside. The copy engine waits for the events, not a queue.
- The n-gram rows of the next two chunks are read ahead (`arch/qwen4exp_fp8/rad_block_ple.h:127`).

**What the 38.6 GiB of RAM buy.** They do not make the products faster: the card that holds every
expert is no faster. They hold the n-gram table (19.07 GiB), so that no prompt waits for a drive, and
room for experts. The 16 GiB of that room were set by Caldera's authors to make the file load on 16 GB
cards. It took 4.28 GiB.

The peak is 38.6 to 38.8 GiB on all three of their cards, with that room and without it. The file itself
has 39.27. So we read the peak as the table in RAM and the pages of the mapped file beside it, which the
system could take back. It was not checked.

### What it leaves out or approximates

- The indexer selects exactly and no expert is pruned or replaced.
- Activations are int8 with a scale for 128 values after a Hadamard rotation of each 128, for the
  experts and every dense product. The 16 levels of the down codes are rounded to int8. The stream and
  the pick outputs are bf16.
- Skipped work: the output head but for the wanted rows, and the last layer's experts of early chunks
  without a drafter.
- Its authors compared 217 positions with the BF16 model: mean KL 0.0397 against 0.0240 for their own
  BF16 path on the CPU
  ([same page, line 47](https://codeberg.org/StillDeadcode/radiance/src/commit/fdf733d9307ee462d1ac270973b7b7c18fde8609/docs/QWEN4-35B.md?display=source#L47)).
  That is too few positions to rank it against a GGUF.
- For **IQ8R** there is a better measurement, over 651 762 positions
  ([same page, line 86](https://codeberg.org/StillDeadcode/radiance/src/commit/fdf733d9307ee462d1ac270973b7b7c18fde8609/docs/QWEN4-35B.md?display=source#L86)):
  median KL 0.00448 and 90.8 % the same first choice, against 0.00309 and 92.0 % for BF16 weights with
  only K and V in int8. That is what 8 bits with a scale for 128 values cost this model when weights and
  activations are both rotated.

## The formats, bit by bit

From the recipes `data/recipes/qwen4-35b-a3b-iqr-v4.recipe` and `qwen4-35b-a3b-iq8r.recipe` and the
layout notes in `kernelcommon/rad_gpu_iqr.h`. "Rotated" means that each 128 values of a row went
through a Walsh-Hadamard transform, and the activation goes through the same one before it is rounded.

| | Codes | Scales | Bits a weight |
| --- | --- | --- | ---: |
| **IQ4R-V4**, experts' gate and up | 4 bits, a trellis down each column, rotated | one f32 a row of 2 048 | 4.02 |
| **IQ4R-V4**, experts' down | 4 bits, an index into 16 fixed levels, rotated | E4M3 for 64 values under one constant, 2^-13 | 4.13 |
| **IQ4R-V4**, delta-net input, attention query and gate | 5 bits, the same trellis | one f32 a row | 5.02 |
| **IQ4R-V4**, other dense matrices; **IQ8R**, experts and dense | int8, -127 to 127, rotated | bf16 for 128 values | 8.13 |
| Mixers' down / up | FP8 E4M3 | f32 for 128 / 64 values | 8.25 / 8.5 |
| n-gram table | FP8 E4M3 | one for the table | 8 |
| GGUF Q4_K | 4 bits, unsigned | a 6-bit scale and minimum for 32 values, two f16 for 256 | 4.5 |
| GGUF Q5_K / Q6_K | 5 / 6 bits | as Q4_K / 4-bit scales for 16 values | 5.5 / 6.56 |
| GGUF Q8_0 | int8 | f16 for 32 values | 8.5 |

The router, the gates, the indexer and the delta net's small projections are bf16 in both.

- **The trellis.** A weight's value is not in its own 4 bits. The last 16 bits of its column's codes
  are the state. The value is the sum of the four bytes of `(state * A + B) & 0x3F3F3F3F`, less 126. So
  a 4-bit code names one of many int8 values. It costs a multiply-add, a mask and a byte sum, no table
  ([IQR](https://codeberg.org/StillDeadcode/radiance/src/commit/fdf733d9307ee462d1ac270973b7b7c18fde8609/docs/IQR.md?display=source#L160)).
- **An expert** is 1.52 MiB in IQ4R-V4 (our arithmetic) against 1.86 MiB in UD-Q4_K_XL
  ([qwen4-35b.md](../experiments/qwen4-35b.md)): 18 % fewer bytes.
- **The bits themselves do not make prompts faster.** A layer's dense products at 2 048 tokens take
  1.00 to 1.06 of FP8's time (IQR, line 178), and decoding is "the cost" of the expert kernel
  (`r4d_moe_iqr.hip:7`). The trellis buys quality for its size.
- **What does make them faster is the width of a scale.** One for 128 values and a row lets the kernel
  add 128 products as integers and scale once. GGUF has a scale for 16 or 32 values. Radiance's authors
  saw the same between their own forms: the 27B's prompt runs at 2 407 tokens a second with a scale for
  128 values and at 2 649 with one for 256 (IQR, line 38).

**How much of the speed is the format?** Little. For Ares we estimate about 5 % of the device time of a
prompt (lever 6 below). Caldera's STQ path shows the same from the other side: 8 bits and a scale for
128 values alone do not bring the rate.

## The same steps in Ares

### Where Ares's time goes

Our trace, in milliseconds. "Turn" is new text on 29 550 cached tokens. The wall time is the traced
span.

| | Cold, 3 817 | Turn, 1 837 | Turn, 3 671 and 128 replayed | Turn, 16 779 and 128 replayed |
| --- | ---: | ---: | ---: | ---: |
| Wall | 2 408 | 1 517 | 3 136 | 9 137 |
| Kernels running | 1 343 | 780 | 1 547 | 6 377 |
| of them stream mixers | 550 | 264 | 554 | 2 231 |
| experts | 271 | 168 | 286 | 1 133 |
| dense products, int8 | 227 | 120 | 229 | 942 |
| float products (router, gates, indexer) | 82 | 40 | 83 | 325 |
| attention and indexer | 120 | 124 | 262 | 1 201 |
| recurrent, copies, rest | 94 | 64 | 134 | 545 |
| Largest gap, before layer 1: the n-gram rows | 645 | 168 | 367 | 1 220 |
| Replay step, kernels / whole | – | – | 112 / 1 048 | 114 / 1 160 |
| of it waiting for the CPU's sums | – | – | 896 | 839 |
| **Products on fewer than 46 blocks** | **475** | **227** | **480** | **1 792** |
| the same work spread over 46 | 66 | 34 | 67 | 275 |

- **Device time alone** allows 2 840 tokens a second for the cold prompt. So even with every expert in
  VRAM and no wait, Ares would read a quarter as fast as Radiance.
- **The mixers are the largest part, not the experts.** 41 % of the device time for 12 % of the
  arithmetic: 4.7 TFLOPS of the card's 58.6.
- **The two turns with a replay are not two ordinary turns.** All three turns were sent after the same
  cached prefix. The first went on from the end of the prefix and replayed nothing. The other two
  parted from it again and started at the checkpoint 128 rows before.

### Why the mixers cost so much

A tile kernel gives a block 128 matrix rows by 128 prompt rows and **the whole K**
(`crates/cuda/kernels/mm_shapes.cuh:13`, `crates/cuda/src/kernels.rs:1448`). A micro-batch has 512
rows.

| Product, 512 rows, Q8_0 | Blocks | Time | Its arithmetic at the card's rate |
| --- | ---: | ---: | ---: |
| down, 256 x 8 192 | 8 | 230 us | 37 us |
| inject, 4 x 8 192 | 4 | 217 us | 0.6 us |
| up, 8 192 x 256 | 256 | 70 us | 37 us |
| router, 256 x 2 048 | 8 | 75 us | 9 us |
| shared expert's gate, 1 x 2 048 | 4 | 56 us | 0.04 us |

- Each block runs at its multiprocessor's full rate (our arithmetic: 54 to 57 TFLOPS if all 46 did).
  The other 38 to 42 stand idle.
- **The loss grows with the card.** These launches take as long on a card with more multiprocessors.
  That fits the comment on #304: on an RTX 4080 (76) the 35B's prompt rate hardly depends on the quant
  (3 319 tokens a second with IQ3_XXS, 2 929 with Q6_K_XL), where Strata's does.
- **The normed stream is written as f32 and converted to f16 twice**, once for the down product and
  once for the inject, since the up product's input takes the same scratch between them
  (`crates/model/src/blocks/mixer.rs:174` to `:178`, `crates/model/src/mixture/part/wide.rs:381`).
- **A narrow micro-batch costs them as much as a wide one.** In the trace the last one of 105 rows
  takes the same 229 and 216 us as one of 512.
- **Bytes.** One mixer moves about 350 KiB a row in Ares: the f32 stream read and written, the f32
  normed stream written and read three times, two f16 copies, the f32 gate values written and read.
  Radiance's moves about 80: the bf16 stream read four times and written once. For the 4K prompt that
  is 110 GB, 0.22 s at the card's bandwidth. The launches that move them take 0.21 s.
- **The one measurement that speaks against the size of this loss.** With `--ubatch-size 8192` a
  micro-batch has 8 192 rows, so down and inject get 128 and 64 blocks and fill the card. Measured in
  December on both cards with Q6_K, prompts did not get faster by it: 8K and 16K were 3 to 23 % slower
  and 32K between 9 % slower and 6 % faster
  ([flash-next-prompts.md](../experiments/flash-next-prompts.md)). The flag also lends VRAM for a wide
  scratch, and on two cards every layer waits for the slower one, so it does not decide the matter. It
  was not tried on one card.
- Vulkan has the same shape: tiles of 64 by 64, the whole K (`crates/vulkan/src/prefill.rs:84`,
  `:704`). The inject has 8 workgroups there. An RX 9070 XT has 64 compute units.

### Part by part

A layer of the 35B for 2 048 rows, mean over the 40 layers. Ares: our trace of the cold prompt, scaled
by rows, with the MTP block's follow in it. Radiance: its authors' times scaled to the 35B's shapes.
The last column but one is our estimate and good to a third at best. It adds up to about 4.1 of the
4.2 ms that 12 100 tokens a second leave a layer, though the small parts are missing in it.

| Part | Ares: arithmetic, tile, passes over the rows | Ares, RTX 4070 | Radiance: arithmetic, tile, passes | Radiance, estimate | What differs |
| --- | --- | ---: | --- | ---: | --- |
| Experts | f16 with f32 sums; items of at most 64 rows (`crates/cuda/src/experts.rs`, `tile_for`); sums in 64-bit atomics | 3.6 ms | int8, items of 128 to 160 rows; bf16 rows and a gather | 1.5 ms | 28 against about 70 TOPS: how often a weight is loaded and decoded, the card |
| Two mixers | f32 planes, f16 products, six launches and three conversions a read | 7.4 ms | bf16, K cut, planes never written | 0.8 to 1.0 ms | idle blocks, bytes |
| Dense | int8 on the file's layout, a scale for 32 values; 48 TOPS | 3.0 ms | int8, a scale for 128 values, tiles in fragment order; 160 to 205 TOPS | 0.7 to 0.9 ms | the fold, the layout, the card |
| Router, gates, indexer products | f16, 4 to 16 blocks | 1.1 ms | bf16, K cut | not found | idle blocks |
| Attention and indexer | decode kernel past 2 051 cells | 1.6 ms | decode kernel past 2 051 cells | up to 0.9 ms | little |
| Delta net | chunks of 16 rows | 0.5 ms | chunks of 64 rows | not found | nothing to gain: 3 % |

The cards differ too: 234 against 334 TOPS on int8, and 58.6 TFLOPS on f16 with f32 sums, the path of
Ares's experts, which GeForce cards run at half rate. (That half rate is not what holds the experts:
they reach 28 of the 58.6, and sums at the full rate made them 14 % faster,
[kernels.md](../architecture/kernels.md#many-row-expert-kernels).) By the int8 rates alone Radiance's
work would take about 1.4 times as long on the RTX 4070. It takes Ares 4.3 times as long.

**Order.** Ares reads a prompt
[layer by layer](../architecture/flash-next-prompts.md#long-prompts-layer-by-layer) and asks the router
first: the record goes to the host, and what is missing comes in rounds. That reads the fewest bytes
from a drive, which Radiance does not try. The price is a host round trip in every layer. Without the
n-gram gap and the replay step, the traces still hold 0.3 to 0.6 s in which no kernel runs.

## What is worth taking, largest first

The gains are estimates from our trace: UD-Q4_K_XL on an RTX 4070 with a third of the experts in VRAM.
"Prompt" is the cold one of 3 817 tokens (2.4 s), "turn" the ones of 1 837 and 3 671 new tokens (1.5
and 3.1 s). They do not add up exactly, since shorter kernels leave more waiting for uploads: in the
cold prompt 0.31 of the 0.59 s of uploads ran beside kernels. Where every expert fits, the share of
device time counts instead, and levers 1, 4 and 6 bring more.

### 1. Fill the card with every small product

- **What.** Products with few outputs and a long K are cut so that they give every multiprocessor a
  block. Three steps, each useful alone:
  1. down and inject as one matrix of 260 rows, which they already are in the GGUF
     (`hc_*_down_inject`), from one conversion;
  2. the tile shape chosen by the blocks it gives, not by the rows alone (`shape_index`,
     `crates/cuda/src/kernels.rs:1489`): the shapes of 64 x 64 and 64 x 32 give 40 and 80 blocks for
     260 x 512 instead of 12;
  3. a cut along K with the partial sums added at the end, as Radiance's `hc_down_kchunk` does.
- **Gain.** The trace holds the medium shape too, in micro-batches of up to 64 rows: a down of four
  blocks of 64 x 64 takes 134 us. So steps 1 and 2 bring the pair from 447 to about 135 us, not lower:
  0.23 s of the prompt, a tenth. For the int8 products with a K of 2 048 the shape gains little: a
  block of 64 x 64 takes 27 us there, one of 128 x 128 does four times the work in 38. They need the
  cut. All three steps: 0.41 s at best, and we count on 70 % of it, 0.29 s: 12 % of the prompt, 9 % of
  a turn. Where the experts fit, 20 to 25 % of any prompt. More on larger cards. Short turns gain as
  well, since the launches do not get shorter with fewer rows.
- **Cost.** The first two steps are small and change no arithmetic. The cut changes the order of the
  f32 sums, so the last bits. A few KiB of scratch a row for the partial sums.
- **Backends.** CUDA and Vulkan. On Vulkan it matters most on large AMD cards.
- **Cheap test.** Two, both without new code.
  - The whole claim: one RTX 4070, prompts of 4K and 16K with `--ubatch-size 2048` against the default,
    A B A B, with the kernels' times beside it (the load log must say that the slots lend the scratch).
    Four times the rows a launch fill the card much as this lever would. If the mixers' time falls and
    the prompt's does not, the lever is worth less than said here.
  - The kernel: `prefill_bench --shape 260x8192 --types q8_0 --paths f16 --rows 512`, against
    `256x8192` and `4x8192`, then with the medium shape forced, a change of one line.

### 2. The narrow step after a cached prefix: its CPU share, then the step itself

- **What.** Radiance has no replay step. In Ares "replayed rows and rows that write are separate steps"
  ([sequence-state.md](../architecture/sequence-state.md)). In our trace 128 replayed rows ran alone
  through all layers: 1.05 s, 0.11 s of it kernels.
- **What it waits for.** The CPU's share of the experts. In each of the 40 layers the card stands idle
  for 15 to 27 ms, 22 on average, until one upload of exactly 1 MiB arrives: the CPU's sums for 128
  rows of 2 048 values. The next kernel adds them. In that whole step not one expert was uploaded: the
  split gave the CPU every miss.
- **That split looks wrong.** A layer misses some 100 experts there (our estimate from that run's
  counters). An upload takes 87 us (measured at that load), so all of them take about 9 ms, against 22.
  At load the engine had measured 0.29 s for a whole step of 128 rows. `split_by` should give the link
  an expert as soon as that ends the layer sooner (`crates/runtime/src/expert_store/hybrid.rs:221`), so
  its price of an upload or of a pair must have been far off after the turn before. We did not find
  why. The second pass of 921 rows of a 33 689-token prompt waited for the CPU's share too: 1.9 s in
  all ([qwen4-35b.md](../experiments/qwen4-35b.md)).
- **Gain.** Prompt: none, unless it ends in a narrow step. Turn: **only one that replays**. About 0.5 s
  with a right split and 1 s with no step of its own: a sixth and a third of the turn of 3 671 tokens.
  A turn that goes on from the end of the last one replays nothing. With a prompt cache on the drive
  that is the ordinary one: in the records we have, turns that send the reply back whole replayed 0 to
  13 rows with it and 6 to 234 without it ([against-strata.md](../experiments/against-strata.md)).
  Side requests, edited contexts and prompts asked again replay.
- **Cost.** The split: host logic, small. No step of its own: a segment that attends but does not
  append, beside one that appends, for one sequence in one step (`crates/runtime/src/record.rs`, the
  replay segment's rule). No kernel. Every backend. The dense pipeline has the same rule; what it costs
  there was not looked at.
- **Cheap test.** Count first: `tools/agent-replay.py` and `ares_replayed_rows_total` say how many
  turns replay on today's main. Then log the two prices `split_by` used in such a step, and run the
  same turn with `cpu_rows` at 0 (`crates/model/src/mixture/part.rs:201`), so that every miss goes over
  the link.

### 3. The n-gram rows in RAM where there is room

- **What.** This is what Radiance's RAM buys. Ares reads the rows from the drive behind a cache of
  16 MiB (`crates/model/src/mixture/options.rs:177`). Issue #338 asks for it already, as an elastic
  user of `--ram`.
- **Gain.** At most the gap: 0.65 s of the prompt (27 %), 0.17 and 0.37 s of the turns (11 to 12 %).
  Decode waits less too (#338). The gap depends on the drive.
- **Cost.** 10.7 GiB for the whole table in IQ4_NL (Caldera's figure), 20 in Q8_0 (our arithmetic). It
  competes with the experts, so it is for machines with RAM to spare. That is against the goal of
  little RAM, so never by default where the experts need the room.
- **Backends.** All, host only.
- **Cheap test.** Read the table's file into the page cache and let the reader use it without direct
  I/O. Compare the first pass.

### 4. The mixers' planes in half the bytes

- **What.** The normed stream goes straight to f16 from the kernel that norms it, and the mix reads
  those rows. The gate values are f16, or stay inside a kernel that owns all four streams of a channel,
  as Radiance's up product does.
- **Gain.** Our arithmetic: 144 KiB a row instead of 350. About 0.12 s of the prompt's device time
  (9 %), 0.04 s of it by the single conversion of lever 1. In a turn about 4 % of the wall time.
- **Cost.** Changes in `ares_q4_stream` and `ares_q4_mix_quant` (`crates/cuda/kernels/q4_mixer.cuh:26`,
  `:112`) and their Vulkan twins. Saves about 48 KiB of scratch a row. The stream itself should stay
  f32: it carries the sums of 80 blocks, and bf16 there is a loss we have not measured.
- **Cheap test.** The f16 rows are what the products read today, so only the mix changes. Compare it in
  `every_layer_of_wide_steps_matches_the_reference`, and time it with the layer benches.

### 5. Experts copied ahead without asking the router

- **What.** Radiance's stager, described above.
- **What Ares knows.** It was tried twice (#304) and brought nothing for cold prompts, since the
  compute hid the copies. One result spoke for it, and on turns: in a replay of 50 agent turns on
  IQ3_XXS new tokens were read at 1 037 to 1 471 a second with it, 716 to 1 011 without, and 996 and
  1 022 on main ([qwen4-35b.md](../experiments/qwen4-35b.md)). All those runs had the fault of the RAM
  tier that #508 fixed, and it was not measured again.
- **Gain.** Not known. The upper bound is the idle time that is neither n-gram nor replay: 0.4 s of the
  prompt, 0.57 s of the turn of 1 837 tokens. It grows as levers 1 and 4 shorten the compute. What
  Radiance adds to our attempts: three layers ahead instead of one or two, a ring of two shares packed
  by size, a start paced by the layer being computed, and no second look at the record.
- **Cost.** VRAM for two layers' missing experts, 660 MiB in our second attempt. That made the 16
  tokens after a cold prompt 13 to 23 % slower (the same page). Wrong where the drive delivers: on Q8_0
  with 17 GiB of RAM it never ran.
- **Backends.** All, host logic.
- **Cheap test.** After lever 1, take the trace again: if uploads without a kernel beside them exceed a
  tenth of the turn, repeat that agent replay with the stream and the fixed tier. The stream's commits
  are in the history of #508 (`dab8744f` and after).

### 6. 8-bit products that scale once for 128 values

- **What.** In Ares's int8 tile 192 of 416 instructions scale the sums
  (`crates/cuda/kernels/mm.cuh:65`). Without them it ran at 111 instead of 78 TOPS. GGUF's codes can be
  brought to one int8 scale for 128 values while a tile is decoded: the largest value follows from the
  block's header, so it takes one multiply and one rounding a value. Radiance does the same with the
  levels of its down codes: 0.24 % away from the stored weights (`libr4d/r4d_args.h:286`). The
  activations then need one scale for 128 values as well.
- **Gain.** Small on NVIDIA.
  - Dense products: at most 1.4 times as fast by that ablation, 0.05 s of the prompt.
  - Experts: they are bound by loading and decoding weights, not by the tensor cores
    ([kernels.md](../architecture/kernels.md#many-row-expert-kernels)). Sums in f16, twice the rate on
    a capped card, made gate and up 14 % faster at 4 096 rows. So 8 bits there bring no more than that,
    0.02 to 0.03 s, unless one decode serves more rows as well (lever 7).
  - Together 2 to 3 % of the prompt and of a turn, about 5 % of the device time.
  - On AMD the matrix units run 8 bits at twice the rate of bf16 (334 against 170 TOPS). Whether Ares's
    kernels there are bound by that rate has not been measured.
- **Cost.** The highest of all levers, and it touches quality: a second rounding of the weights, and
  activations with a wider scale. Radiance rotates both first. Rotated, 8 bits cost the 35B about a
  point of equal first choices (above). Not rotated we know no figure. Ares's expert kernels are within
  0.1 % of exact today. This would be 1 to 2 % (estimate), the level of the decode kernels or above.
- **Backends.** AMD first, if at all (Vulkan with int8 cooperative matrices, or HIP, #514).
- **Cheap test.** On the card first: the share of the experts' time the matrix products take. Then on
  the CPU, without a kernel: the reference on captured activations with both roundings, against the 1 %
  of today's int8 path. If the error of whole layers grows, stop there.

### 7. Smaller ones

| Lever | Gain, estimate | Cost and backend | Test |
| --- | --- | --- | --- |
| Experts' sums by a gather in a fixed order instead of 64-bit atomics | up to the 3.5 % that the fixed-point sums cost a cold prompt ([measured](../experiments/qwen4-35b.md)) | 16 KiB more lent VRAM a row; f16 rows with a power of two, since bf16 is too coarse; the CPU's sums and later rounds must join the gather. CUDA, Vulkan | `expert_rows_bench` |
| Items of 128 rows | 1 to 2 % of a prompt of 4K and more. Radiance's authors: 6 to 9 % of gate and up, 9 to 19 % of down | a tile more to build; only from about 64 rows an expert on. CUDA, Vulkan | `expert_rows_bench` |
| No barrier between launches whose byte ranges do not touch | about 3 us a launch on AMD (`libr4d/r4d_gemm_i8a8.hip:419`). A 4K prompt has 18 000 launches: 50 ms at most. A decode step may gain more | Vulkan only. Ares does it by hand for single launches ([Barriers](../architecture/vulkan.md#barriers)) | count the barriers a step could drop, before building |
| The last layer's experts skipped for rows that only fill K and V | 2 % | only without a drafter, and the 35B drafts by default. All backends | none needed |

## What does not carry over

- **The trellis and the rotated formats.** Ares reads GGUF. Such a file needs a calibrated conversion
  from the BF16 model. A format of its own is against Ares's rules, and it buys size and quality, not
  prompt speed.
- **The chip's rates.** 334 TOPS on int8 against the RTX 4070's 234, and 170 on bf16 with f32 sums
  where a GeForce card runs that form at half rate.
- **Fragments straight from memory into registers, and the order of blocks for the 64 MB cache.** They
  answer AMD's limits on local memory. Ares's
  [device layout](../architecture/kernels.md#the-device-layout) is the same idea for NVIDIA, and the
  mixture's dense matrices do not use it (`wide.rs`, `WeightLayout::File`). On an RTX 4060 Ti without
  the cap its kernels take 66 to 70 TFLOPS on Q8_0 where the file's layout takes 53 in f16 and 60 in
  int8 ([kernel-measurements.md](../experiments/kernel-measurements.md)). Whether it pays for the 35B
  is for the profile (#451).
- **Chunk by chunk instead of layer by layer.** It is simpler where every expert is in VRAM or RAM.
  From a drive it would read the experts again every 2 048 tokens.
- **The sparse attention over the union of eight rows.** Radiance's authors found no gain in the served
  engine.
- **38 GiB of RAM.** Ares's aim is the same speed with much less, so lever 3 is an option where RAM is
  free, not the way.

## What it adds up to

All of this is estimated, for the traced cold prompt of 3 817 tokens (2.4 s, 1 600 tokens a second):

| With | Time | Tokens a second |
| --- | ---: | ---: |
| levers 1, 4 and 6 | 1.9 to 2.1 s | 1 850 to 2 000 |
| and lever 3, which needs 11 to 20 GiB of RAM | 1.3 to 1.4 s | 2 700 to 2 900 |
| and lever 5 at its bound | 0.9 to 1.0 s | at most 4 000 |

So a token would take 0.35 ms instead of 0.63 with all but lever 5, where Radiance takes 0.08. That is
half of the distance. The other half is the card, how often an expert's weights are decoded, products
that scale every 32 values, and a link that has to bring two thirds of the experts.

For an agent's turn lever 1 comes first, since every turn has it. Then the n-gram rows where the RAM is
there, and the narrow step in the turns that replay.

## Taking code

Radiance is Apache-2.0 and asks to keep its `NOTICE` with any copy or derivative. Lever 1 needs no code
of it, only the rule in `hc_down_kchunk` (`libr4d/r4d_hc_bf16.hip:6897`). If the kernels are taken for
HIP (#514), its mixer read (`r4d_hc_bf16.hip`) and its int8 tile (`r4d_gemm_8a8_prefill.h`) are the two
worth porting first, the second for rows rescaled to one scale for 128 values.

## Not found out

- **How long each part takes Radiance on the 35B.** No such profile is published. The column above is
  scaled from Flash-Next. Its `diagnose` mode and `rad-kbench` would tell, on a tester's card.
- **Why Caldera stays at a third to 0.6 of Radiance's rate** with the same 8-bit units. Its batches of
  16 experts are one difference; no part of it was timed.
- **Ares on an RX 9070 XT.** One measurement so far, by a tester on Vulkan after #513: 1760 to 1845
  tokens a second on prompts of about 26 100 tokens, with UD-Q4_K_XL, of which about half the experts
  fit into the card (#486). No profile says where that time goes.
- **Why the split gave the CPU every miss of the replay step**, and how often agents' turns replay
  today.
- **Whether the idle blocks of the mixers cost a prompt as much as the kernels' times say**, given the
  measurement with `--ubatch-size 8192`.
- **The peak of 38.6 GiB on the card that holds every expert.** The n-gram table explains half of it.
  The rest may be the mapped file.
