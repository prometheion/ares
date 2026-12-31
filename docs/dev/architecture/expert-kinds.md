# Routers and experts as the description says

The mixture pipeline runs more kinds of feed-forward half than Qwen4's (a softmax router, SwiGLU
experts that read the model's width, a shared expert behind a scalar gate, experts in every layer).
This page says how it runs those that two models bring: [Mistral 5
Nano](../studies/mistral-5-nano.md), whose forms prove the parts, and
[DeepSeek-V4.1-Flash](../studies/deepseek-v41-flash.md), whose forms are there where they are the
same kernel with another argument. Neither model has a row in the table of architectures yet: what
they still lack is [below](#what-is-left-to-the-lanes-of-the-models). The pipeline itself is in [`pipelines.md`](pipelines.md), the
store in [`experts.md`](experts.md). What was measured for this design is in
[experiments/expert-kinds.md](../experiments/expert-kinds.md).

Three ideas carry it:

1. **The router's kind is a handful of arguments** of the kernels that pick. Qwen4's values give
   Qwen4's bits: a scale of 1, a floor of 2^-14, no bias.
2. **An expert without a gate is still a pair of matrices.** Its up matrix is stored as two halves
   of its rows, and the kernels multiply both halves side by side where they multiply gate and up.
   The store, the tiers and the inner loops do not change. Only the few lines behind the products
   do.
3. **The store counts layers with experts.** A part of the model knows which of its layers they are.

## What each model needs

Read from the models' references and the headers of their files, not from memory.

| | Qwen4 | Mistral 5 Nano | DeepSeek-V4.1-Flash |
| --- | --- | --- | --- |
| Score `p` | softmax over all | sigmoid | `sqrt(softplus(logit))` |
| Choice | the largest `p` | the largest `p + bias` | the largest `p + bias`; image cells have a bias of their own |
| Weight of a pick | `p / max(sum p, 2^-14)` | `3.16 * p / sum p` | `1.5 * p / (sum p + 1e-20)` |
| Experts, picks | 256, 8 (35B); 512, 10 (Flash-Next) | 512, 10 | 384, 6 |
| An expert reads and writes | the model's width | 768 values of 3072 | the model's width, 5120 |
| Inner width | 512; 640 | 4096 | 2304 |
| Hidden values | `silu(gate) * up` | `max(0, 16 tanh(up / 16))^2`, no gate | `silu(min(gate, 10)) * clamp(up, -10, 10)` |
| Behind the experts' sum | nothing | an RMS norm with a weight, a matrix back to 3072 | nothing |
| Shared expert | SwiGLU times a scalar gate | up and down with the experts' activation | clamped SwiGLU, no scalar gate |
| Layers without experts | none | 4 with a dense part of 12 288 (up and down, the same activation), 8 with a mixer alone | none |
| Router and experts read | the input of the half | the streams as they are in front of the mixer | the input of the half |

Sources:

- **Mistral:** Ares's CPU reference (`crates/model/src/nemochonk/reference/blocks.rs`, `route`,
  `clamped_relu2`, `experts_sum`; `reference/mod.rs`, `moe`), which is held to llama.cpp's logits on
  the tiny model and on the real file; llama.cpp `50283ac0`, `src/models/nemochonk.cpp:5-95`,
  `:319-342`, `src/llama-graph.cpp:2329-2336`, `:2492-2600`; the UD-Q4_K_XL file's header.
- **DeepSeek:** `inference/model.py:794-906` of the release (`Gate`, `Expert`, `MoE`); llama.cpp the
  same commit, `src/llama-graph.cpp:2582-2584` (the 1e-20) and
  `src/models/deepseek41.cpp:1190-1220`.
- The contributor's [#555](https://github.com/prometheion/ares/pull/555) runs DeepSeek's router and
  clamp. It is read as a worked example. Its second pair of router kernels is not taken.

Four details that are easy to get wrong:

- **The bias chooses and does not weigh**, in both spaces. The metadata names two
  (`router_bias_space`): with `score` it is added to `p`, with `logit` to the logit. The weights
  come from the plain `p` either way (`llama-graph.cpp:2521-2525`). The published file has `score`.
  On short texts the bias changes a quarter of the picks.
- **The floor.** DeepSeek adds 1e-20 to the sum, Ares takes the larger of sum and floor. The two
  differ only where all six scores together are below about 2e-13, which needs logits below -62. A
  floor of 2^-14 would be wrong as soon as all six logits are below -23.
- **Every pick must be in the sum before Mistral's norm.** A pick that comes late cannot be added
  behind it. So the norm and the way back wait for the host's share and for the last round.
- **`tanh` bends, it does not cut.** `min(x, 16)` is right only for small values.

## The description

`pipeline/shape.rs`. A field says only what no tensor says.

```rust
/// What an expert, a shared expert or a dense part makes of its products (`ares_core`).
pub enum Activation {
    /// `silu(gate) * up`; with a clamp the gate is cut from above and `up` on both sides.
    SwiGlu { clamp: Option<f32> },
    /// `max(0, bound * tanh(up / bound))^2`, of a part without a gate.
    SquaredRelu { bound: f32 },
}

pub enum FeedForward {
    /// Nothing: the layer is a mixer alone.
    None,
    Dense { ff: usize, activation: Activation },
    Experts(Experts),
}

pub struct Experts {
    pub count: usize,
    pub used: usize,
    /// What a routed expert reads and writes: the model's width, or a narrower one.
    pub width: usize,
    pub ff: usize,
    pub shared_ff: usize,
    pub router: RouterForm,
    pub activation: Activation,
    pub shared_activation: Activation,
}

/// How a row picks its experts and what it weighs them with (`ares_core`).
pub struct RouterForm {
    pub score: Score,          // Softmax, Sigmoid, SqrtSoftplus
    pub bias_on: BiasOn,       // Score, Logit; read only where the tensors have a bias
    pub scale: f32,            // 1 for Qwen4
    pub floor: f32,            // 2^-14 for Qwen4
}
```

`pipeline/tensors.rs`. A role a model lacks is `None`; Qwen4's arenas keep their bytes and order.

| Role | Type | `None` means |
| --- | --- | --- |
| `ExpertTensors::router_bias` | `Option<Vec<f32>>` | no bias |
| `ExpertTensors::gate` | `Option<ExpertStack>` | the experts have two matrices |
| `ExpertTensors::latent` | `Option<LatentTensors { down, norm, up }>` | the experts read the model's width |
| `SharedTensors::scale` | `Option<Vec<f32>>` | no scalar gate |
| `FfnTensors::gate` | `Option<Matrix>` | the shared expert or dense part has two matrices |
| `FeedForwardTensors::None` | | the layer has no second half |

A layer without a second half has no stream mixer in front of one (`LayerStreams::ffn`).

What must agree is checked once, when the store's layout is made (`Tensors::check_feed_forward`):
`SquaredRelu` has no gate and `SwiGlu` has one; `width` is the up matrices' and differs from the
model's exactly when `latent` is there. `Shape::experts()` stays: all layers with experts have the same ones. The dense pipeline
refuses by name a dense part that is not a plain SwiGLU, until a dense model has one.

**Where the router reads** (in front of the mixer or behind it) is `Experts::early`
([recurrent-kinds.md](recurrent-kinds.md#streams-that-constants-mix)). The router and the experts take
their rows from an address and the shared expert takes its own.

## The router

One function computes what a row ranks by and what it weighs with; the kernels for one row, for
several and with pruning, and the prediction of later layers, call it (`expert_router.cuh`,
`expert_predict.cuh`; Vulkan `expert_route.comp`).

```
logit' = logit + bias          only with a bias on the logit, for the choice
p      = softmax | sigmoid | sqrt(softplus) of logit
choice = p                     no bias
       = p + bias              a bias on the score
       = logit'                a bias on the logit
ids    = the k largest choices, equal ones by the lower number
wt     = p / max(sum p over the picks, floor) * scale
```

- **Arguments:** the address of the bias (0: none), `score`, `bias_on`, `scale`, `floor`. They stand
  in `ExpertShape` as a `RouterForm`, but for the address, which is the layer's. The width the
  router reads becomes a field beside the experts' width: both are `n_embd` today.
- **Qwen4's bits:** the softmax branch keeps its operations and their order. A division followed by
  a product with 1 is the division. The floor is the same number from an argument.
- **Pruning** compares a pick's share, `wt / scale`, with its threshold, so that `below_weight`
  means the same for every model. Its rule that renormalises multiplies with the scale behind the
  sum. The router's rule ranks its stand-ins by the choice.
- **Prediction** ranks by the logits today, which is the order of the choice as long as there is no
  bias. With one it calls the same function.
- **Vulkan:** the push constants take 116 bytes; 128 are guaranteed.

DeepSeek's second bias, for the cells of an image, is left to its lane: it needs a word per row that
says which bias the row takes, in the decode record and in the wide steps.

## The experts

### Two matrices as a pair

The kernels that make the hidden values read a row of gate and the same row of up together: one
warp, one input, two sums. An expert without a gate has rows of up alone. So **the store sees it as
three matrices like any other: the first half of up's rows, the second half of up's rows, and
down.** A kernel multiplies row `j` of both halves, and the two sums give two hidden values, `j` and
`n_ff / 2 + j`, where gate and up give one.

| | With a gate | Without |
| --- | --- | --- |
| The pair | gate, up: `n_ff` rows each | up's rows `0..n_ff/2` and `n_ff/2..n_ff` |
| Rows of a pair, `pair_rows()` | `n_ff` | `n_ff / 2` |
| Blocks of the launch | `pair_rows() / 32` a picked expert; many rows `/ 64` | the same |
| Hidden values of two sums `a`, `b` | `h[j] = silu(min(a, c)) * clamp(b, -c, c)` | `h[j] = act(a)`, `h[n_ff/2 + j] = act(b)` |

What stays as it is because of this:

- The offsets of a slot, the three spans in the map of the file, the RAM tier's places, transit, the
  sizes the plans count with. `ExpertShape::gate_bytes()` becomes `pair_bytes()`.
- The table of experts read where they lie in RAM, and the word that publishes one: the address of
  the pair's first matrix. (The studies had planned an empty gate and another word to publish.)
- The pointers of the CPU's jobs, and their tasks: 32 rows of a pair each.
- The table of factors an NVFP4 file can have beside its matrices
  ([`kernels.md`](kernels.md)): the entry of an expert without a gate has up's factor in the places
  of both halves (`ExpertTensors::factors`).
- **The product loops of all kernels**: the same code, the same bits. No work is lost either: an
  expert of two matrices takes half the blocks of one with a gate and the same inner width.

The file's bytes are read as two spans that lie one behind the other. Mistral's halves are 816 KiB,
whole blocks of any drive. The inner width must be a multiple of 64 for the decode kernels and of
128 for many rows, where a scale covers 64 hidden values; the shape's check says so by name.

### The activation behind the loop

A form is two arguments: `act` (SwiGLU, or squared ReLU of a pair of halves) and `clamp`. That
is the rule for every kernel; two exceptions keep the served models' speed. On CUDA 13 of the
many-row kernels have a second form ([below](#what-it-costs-qwen4-and-how-that-is-kept-at-nothing)).
On Vulkan a specialization constant (`PLAIN` in `expert_act.glsl`)
says beside them that the activation is SwiGLU without a clamp, so Qwen4's pipelines are what they
were, and a model with another activation gets pipelines of its own from the same shaders: as push
constants alone the forms took 1 to 3 % of gate and up there
([measured](../experiments/expert-kinds.md#on-vulkan)).

- **The clamp is a comparison and a choice**, `g > c ? c : g`. Without a clamp `c` is infinity, the
  comparison never holds, and a value passes as it is, a NaN too (`fminf` would swallow it). So
  Qwen4's bits stay.
- **Where it stands** decides what it costs. Written into the loop over the rows of a block, the
  branch made `nvcc` lay the loop out anew: some decode kernels grew from 62 to 72 registers and
  from 64 to 123, which leaves fewer blocks on a multiprocessor. So the decode kernel stores the two
  sums in shared memory, and the 32 lanes that quantize the values behind the barrier apply the
  activation, side by side. The many-row kernel does it in its epilogue, as today. Some kernels need
  a bound on their blocks to stay as fast as they were
  ([measured](../experiments/expert-kinds.md#what-the-arguments-cost-the-kernels)).

| Path | File | What changes |
| --- | --- | --- |
| CUDA and HIP, up to 8 rows | `expert_ffn.cuh` | the shared `hidden[8][32]` becomes two sums; activation in the quantizing step, run once more for the second half. The whole-row and 4-warp forms use the same step |
| CUDA, many rows | `expertrows_gate_up.cuh` | the epilogue's activation; without a gate it runs a second time for the second half |
| HIP, many rows | `hip/expert_rows.cuh` | the same in its own epilogue |
| Down, every path | | nothing: hidden values are hidden values |
| Vulkan, up to 8 rows | `expert_ffn.glsl` | as CUDA |
| Vulkan, many rows | `expert_rows_core.glsl` | the epilogue, whose sums lie in shared memory already |
| The same on the integer products (Intel's integrated GPUs) | `expert_runs.glsl` | the activation where a warp stores its value; the second half is quantized behind the first |
| CPU | `expert_store/cpu/kernels.rs` | three places that call `silu(g) * u` call one function, and a task stores one or two tiles; `store_hidden` twice |
| Shared expert and dense part | `ares_hidden_quant`, `ares_hidden_f16`, `ares_hidden_f32` and Vulkan's twins | `act` and `clamp`; without a gate the first address is 0 and only up is multiplied |

One header holds the formulas for CUDA and HIP (`expert_act.cuh`), one include for GLSL, one
function for the host. The fixed point of the many-row sums holds: it expects outputs that grow as
the square of the input, which squared ReLU and SwiGLU do, and a clamp only makes them smaller.

**HIP must not drop an argument.** Its many-row kernels define their own signatures in their own
file, and a launch passes arguments by place, so an argument more would be dropped without a word.
The signature of gate and up is one macro that both files use (`ARES_ER_GATE_UP_PARAMS`), so that a
kernel that does not take an argument does not compile.

### A narrower width

Mistral's experts read `z = latent_down @ c`, 768 values, and their sum goes through `latent_up @
(rms(sum) * norm)`. The store's `ExpertShape::n_embd` is the experts' width, so the kernels, the
host's share, the record's rows and the CPU's sums are 768 wide without a change. The parts
around them are `part/latent.rs`, which `Part::moe`, `route_wide`, `shared_wide` and `fold_experts` call:

| | Up to 8 rows | Many rows | A pass |
| --- | --- | --- | --- |
| In front | router on the half's input; `latent_down`; its output quantized into the rows the layer keeps for the host | the same with the tile kernels, in the forms the experts and the CPU read | a micro-batch; `z` in f16 goes into the chunk |
| Sum | a buffer of its own that starts at zero, the experts add | the fixed-point sums, folded into that buffer | as many rows a time as the scratch holds |
| Behind | behind the host's share: norm, `latent_up`, added to the shared expert's output | behind the last round, in `fold_experts` | the same, a micro-batch at a time |

They are products and norms that exist (`product`, `rms_norm_f32`, `add_f32`), seven launches more
in a decode layer. Fusing them is a matter of speed and waits for a profile of the real model.

**A launch of a pass is counted in bytes.** Ten picks of 4096 hidden values are 82.5 KiB a row,
against 8.25 on the 35B. A chunk has 8192 rows for every model, and the hidden values of one launch take at
most 104 MiB: a round computes a chunk of both Qwen4 files at once, and Mistral's in launches of up to
12 908 pairs, 1290 rows' worth
([flash-next-prompts.md](flash-next-prompts.md)). Until 2026-12-30 the chunk itself was cut, at 1290 rows for
Mistral and 3824 for DeepSeek. The scratch of a wide step of 512 rows takes 41 MiB for them on Mistral, 4 on
the 35B.

### The shared expert and the dense part

- **No scalar gate:** the product and the scaling fall away. A device that sends its shared expert
  to the mixer scales it by a buffer, which holds ones then.
- **No gate matrix:** one product in place of two launched as one; a launch less in the scalar's
  place.
- **A dense part** in a mixture is the shared expert's code without experts beside it, at its own
  width. The scratch is sized for the widest of both, 12 288 for Mistral.

## Layers with a dense part or with none

Behind the router everything is numbered by the layers **with experts**, in the order of the model:
the store's layers, `Feed`, `Board`, the misses, pruning, the usage profile, the owners of a split.
The part of a device keeps a layer's number among them in its `MoeW`; the mixer, the state, the
exchanges and the progress of a step stay numbered by the model's layers. For Qwen4 the two are the
same number.

| Place | Change |
| --- | --- |
| `Layout::new`, `expert_map` (`mixture/feed.rs`) | over the layers with experts; the first layer of a part becomes the count of those before it. The rest of `Feed` stays |
| `LayerW` (`mixture/load.rs`), `Part::layer` | `ffn` is nothing, dense or experts (`FfnW`). Without a second half the mixer's output is written into the streams at once, by a launch of its own: the next layer's read would write it with its norm, but its first half takes the buffers it lies in, and in a pass the next micro-batch does |
| `Part::records`, `acts`, `routed`, `expert_at`, `slot_address` | by the number among the layers with experts (`Part::moe_of`, `moe_layer`) |
| `Flow::mark_enqueued`, `enqueue_layer`, `wide_layer`, the graphs' pieces | count what was routed; a layer without experts raises nothing and waits for nothing |
| `Part::predict` | the next layers with experts |
| `enqueue_pass` (`runtime/pass.rs`) | such a layer has no record, no guess, no rounds. The guess for the next layer with experts starts in front of it, so the drive goes on |
| `Placement`, `plan.rs`, `roles.rs` | the bytes of the experts of a layer are 0 without any |
| Profile key | the number of layers with experts; Qwen4's profiles keep their names |

**Both devices on every layer** is refused by name for a narrower width (the sum must be whole
before the norm, and the exchange carries the shared expert and the experts in one) and for layers
without experts. Neither model can take that split anyway: it needs the fused low-rank stream mixer
(`placement::reads_fused`). A load left to itself splits by layers there. Every other form runs on
it.

## What it costs Qwen4, and how that is kept at nothing

| | Today | After |
| --- | --- | --- |
| Launches, order, record, slot layout, plans, arenas | | the same; `tests/golden/mixture-plans.txt` does not change |
| Bits | | the same: every new argument has a value that does nothing |
| Registers | | the same steps or fewer blocks where that was measured as fast: a bound on the blocks of some kernels (`ARES_GATE_UP_BLOCKS`, `ARES_ER_GATE_UP_BLOCKS`, by class) |
| Instructions behind the loop | | about 230 more in a kernel, most of them the second half's, which Qwen4 skips |
| Code on the card | | the many-row gate and up kernels grow by a quarter to two fifths; the build that lands them states the bytes |

What holds it:

1. **Bits.** `examples/qwen4exp_bits.rs` and the digests of the kernel tests on the build before and
   after, for every weight type, 1, 2, 4 and 8 rows and every tile, on the RTX 4070 and 3060; the
   golden plans; `where_an_expert_lies_changes_no_bit`.
2. **Speed of the kernels.** `expert_layer_bench` and `expert_rows_bench`, A B A B under the
   exclusive lock, for the types of the 35B's files and of Flash-Next at 1, 2, 4, 8, 64, 512 and
   4096 rows. A kernel that is more than 1 % slower in both rounds gets a bound on its blocks, or
   the step goes back. The bounds in the tree were chosen from a sweep of every kernel with every
   bound on the three classes of cards.
3. **Speed of the model.** The 35B's decode at 64K and a prompt of 32K, A B A B, one card and two.
4. If a kernel cannot be held, its form becomes a parameter of the template for that kernel alone.
   That is the only case for a second kernel, and it needs the numbers in the commit. 13 many-row
   kernels of 112 are such (`ARES_ER_GATE_UP_TWO`): the one of the usual name computes SwiGLU
   without a clamp alone, `<name>_any_n<k>` beside it the other activations, from the same source.
   `ExpertRowKernels` asks the module which it has. AMD's kernels have one form.

## Tests

| Level | What | Held to |
| --- | --- | --- |
| Kernel, router (`crates/cuda/tests/experts.rs`, Vulkan's twin) | the three scores, no bias and a bias on either, scale, both floors, ties, 16 to 1024 experts, one row, eight, many, pruned, predicted | a reference in `f64` (`RouterForm` in `ares_core`) |
| Kernel, experts (`experts.rs`, `expert_rows.rs`, twins) | every weight type, as the pair and as down: clamps of 10 and of 0.5, where most values are cut; squared ReLU with a bound of 16 and of 1, as a pair of halves | the same (`Activation::hidden`) |
| Kernel, shared expert and dense part (`layers.rs`, `lora.rs`, `qwen35_layout.rs`) | the forms a product reads, of every activation; a gate that is missing or not read is refused | the same |
| CPU (`expert_store/cpu/kernels.rs`) | every type and activation, with the written kernels and the portable path | the reference decoder |
| Mistral's own numbers (`crates/model/tests/nemochonk_parts.rs`) | the feed-forward half of each layer of the tiny model, fed the inputs of `nemochonk::Reference`: picks, weights, output; the real file where it is named | the reference of the description (`pipeline/reference.rs`) is held to `nemochonk`'s, which is held to llama.cpp |
| Pipeline (`tests/mixture_pipeline.rs`) | two made-up models more, below, through the whole suite: every layer by itself and the whole pass, few rows and many, on one device, by layers and on every layer, with the experts in VRAM, uploaded, read in RAM, from the file and on the CPU, in recorded graphs, in draft windows | the reference of the description |
| Runtime (`tests/described_runtime.rs`) | their prompts in steps, on lent VRAM and layer by layer in passes, on one device and by layers, misses uploaded and on the CPU | the same |

**The made-up models.** No file of an architecture in the table has these forms yet, so the
mixture's suite gets what the dense one has: a case that changes the description of its file
(`synthetic/cases.rs`). The trunk stays the made-up Qwen4's, and `qwen4exp`'s reference takes the
feed-forward halves from the one that reads the description.

- **"a sigmoid with a bias, narrow experts of two matrices, layers without experts"**: Mistral's
  forms. The file has experts of 128 inner values in Q8_0, whose matrices are read with other sides
  (256 x 128 as 128 x 256, the same bytes); one layer takes its shared expert as a dense part, one
  has no second half.
- **"a root of softplus with a bias, clamps, no scalar gate"**: DeepSeek's forms, on every placement.

Both have a bias that moves picks, and activations that cut or bend many values: a test on the host
says that the logits are others without each of them.

Mistakes, and what finds each:

| Mistake | Found by |
| --- | --- |
| The bias is in the weights | a bias of 1 to 2 on one expert, which nearly every row then picks |
| Hidden values of the second half in the place of the first | squared ReLU at every type: the two halves of up differ |
| The clamp is missing on one path | the case with clamps, with experts in VRAM, in RAM, from the drive and on the CPU |
| The norm in front of a late round | the first case with misses in several rounds |
| A layer counted twice or not at all | the first case, whose layers without experts lie in front of others |
| An argument dropped on AMD | the build; then a tester's run of `expert_rows` |

**What a tester with an AMD card must check.** `experts.cu`, `expertrows*.cu`, `layers.cu` and
`lora.cu` compile for gfx1030, gfx1100 and gfx1201; no card has run them. `expert_rows` and `experts`
of `ares-cuda` whole, then `mixture_pipeline` and `described_runtime` of `ares-model` with
`ARES_TEST_SPLIT_EXPERTS=1`, on RDNA 2 and 3 as well as 4, since the products differ there. Then the
35B's decode and a prompt against the build before: AMD's compiler lays the epilogues out by itself,
and nothing here measures that.

## What is left to the lanes of the models

**Mistral 5 Nano:** its row in the table and its draft block, which has these experts too, are there. (The
read in front of the mixer, the streams, the delta product and the block are in
[recurrent-kinds.md](recurrent-kinds.md).) Then speed: the record that leaves a mixer earlier; the routers of a
pass as a sweep of their own. **Nine of ten hidden codes are zero** (measured), so a down product
that skips columns of zeros, as Basalt's CPU kernel does, is worth a trial there first.

**DeepSeek-V4.1-Flash:** the bias of image cells; its description from the file (the clamps per
layer, which must agree); pruning after #94, which this router already serves.
