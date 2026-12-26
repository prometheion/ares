# The indexer's kinds

An attention layer with an indexer reads a bounded number of cells a row, and the indexer picks
them. Ares runs one kind of it today, Qwen4's. This page is the design of the others: what Mistral 5
Nano needs, which comes first and proves the parts, and what of DeepSeek-V4.1-Flash is the same
kernel with another argument. **Designed on 2026-12-26, not built.** A step that is built moves its
paragraph into the present and its row in [the commits](#the-commits) to "done".

The rules it follows are those of [pipelines.md](pipelines.md): a new kind in the description and a
part in the pipeline, never a hook or a model's name. One kernel with arguments, no second pair
beside it. Qwen4's bits, plans and speed do not change.

Sources, all read for this page and not taken from the studies:

| Short | What |
| --- | --- |
| **N** | Our reference of Mistral 5 Nano, `crates/model/src/nemochonk/reference/` (`blocks.rs` `layer_norm`, `cell_score`, `select_cells`; `mod.rs` `attention`), checked against llama.cpp |
| **L** | llama.cpp at `50283ac0` (MIT): `src/models/nemochonk.cpp:310-376`, `src/models/deepseek41.cpp:690-800`, `ggml/src/ggml-cpu/ops.cpp:12948` |
| **M** | DeepSeek's own `inference/model.py:488-611` of the published model |
| **C** | The contributor's pull request #555 (`crates/cuda/kernels/ds4.cu:1283-1630`), read for its shapes. No line of it is taken in this design |

## What each model computes

| | Qwen4 | Mistral 5 Nano | DeepSeek-V4.1-Flash |
| --- | --- | --- | --- |
| Cells a key stands for | 4, the mean of their raw keys | 1 | 1 latent of 2 tokens or 1, made by a compressor |
| Heads, width, picks | 4 x 128, 2048 cells (512 blocks) | 4 x 128, 2048 cells | 32 x 128, 512 latents |
| What the queries read | the attention's input `a` | `layernorm(a) * w + b`, 3072 values, **in front of** the product | the low-rank query `r`, no norm of their own |
| What happens behind the product | RMS norm of each head, rotation of the first 64 values | nothing | rotation of the last 64 values, rounding to 4 bits |
| Norm of a key | RMS, a weight | layer norm (takes the mean away), a weight and a bias | RMS, a weight |
| Epsilon | the model's | its own, 1e-6 beside the model's 1e-5 | the model's |
| Score | `sum_e max(0, u_e . g)` | `sum_e w_e * max(0, u_e . g)`, `w = proj @ a / sqrt(4 * 128)`, with signs | the same form, `/ sqrt(32 * 128)` |
| A row reads everything up to | 2051 cells | 2048 cells | 512 latents |
| Always read | the tail of the unfinished block | nothing: not even the row's own cell | the 128 cells of the window |
| Levels | one | one | two from layer 20 on: 2048 blocks of 8, then the 512 best inside them |
| Layers that select | every attention layer | every attention layer (8) and the draft block | 8; the others reuse the picks of the last one before |

**Ties.** No reference defines them: N says so, L calls `ggml_top_k`, M calls `torch.topk`, and
neither promises an order. Ares takes the lower cell first, on every backend, as for Qwen4 and as N
and C do. It matters here: a cell that no head likes scores exactly 0, and many do.

**Zero has one sign.** A negative weight times a product cut to 0 is `-0.0`, which N never gives and
which a key made of a float's bits ranks below `0.0`. So the key treats both as one value.

**The scale is left out.** `1 / sqrt(heads * width)` is one positive factor of all of a row's scores.
It changes no order, so no kernel gets it. Tests that compare scores with the reference multiply by it.

## The description

A field says only what a tensor cannot say.

`pipeline::shape::Indexer` gets three fields:

| Field | Values | Qwen4 | Mistral |
| --- | --- | --- | --- |
| `score` | `CellScore::Sum`, `CellScore::Weighted` | `Sum` | `Weighted` |
| `key_norm` | `IndexNorm { kind: Rms or Layer, eps }` | `Rms`, the model's epsilon | `Layer`, 1e-6 |
| `query_norm` | `QueryNorm::Heads`, `QueryNorm::Input`, `QueryNorm::None` | `Heads` | `Input` |

- `score` must be in the shape, though the tensor of the weights says it too: the estimate before a
  load reads the shape alone, and weights cost a row `4 * heads` bytes.
- One `IndexNorm` serves both norms: in both models they are of one kind with one epsilon.
- `QueryNorm::None` is DeepSeek's. It is refused by name until its lane brings it.
- `block` is 1 for single cells. It is the value the kernels' check already takes.
- An `f32` ends the derived `Eq` of `Indexer` and `LayerKind`. `PartialEq` is all their users need.

`pipeline::tensors::IndexerTensors` gets:

| Role | Type | From the file |
| --- | --- | --- |
| `q_norm`, `k_norm` | `NormTensors { weight, bias: Option }` in place of a plain weight | `indexer.q_norm`, `indexer.k_norm`, `.weight` and `.bias` |
| `weights` | `Option<Matrix>`, `n_embd` to `n_head` | `indexer.proj.weight` |

When a model is assembled its shape and tensors are held against each other: `Weighted` with the
matrix, `Layer` with both biases, `q_norm` as wide as `query_norm` says. Otherwise the load ends
with the name of what is missing.

On the device (`IndexerW`) a layer norm's bias lies **directly behind its weight**. So a norm stays
one address, and the window's kernel needs a flag and no further argument.

What follows from the shape and is not declared:

- With `block` 1 a sequence carries nothing: `carry_bytes` is 0, also with a rotation, because a
  block always begins inside the window that completes it. So the slot, a checkpoint of the prompt
  cache and what a draft chain saves and puts back hold nothing of the indexer.
- The longest draft tree and the dense limit are `top_k + block - 1`, as today.
- Rows scored at a time are `64 * block`. That is today's 256 for Qwen4, so its plans keep their
  numbers. For single cells it is 64, and the buffer costs the same 256 bytes a cell of context:
  32 MiB at 128K, 256 MiB at a million, in place of 128 MiB and 1 GiB.

`Shape::check_mixture` keeps its line about the rotation until the attention without one is in the
mixture: that is not the indexer's.

## The kernels

### Selection

**One order for all scores** (`q4_score_key`, `score_key` in `q4_select.comp`). A score that is not
negative gets its bits with the highest one set, a negative one its bits inverted, and both zeros the
key of `0.0`. Key 0 stays free for "no score". Qwen4's scores keep their order and their ties, and
fall into the same bins as before, shifted by 128 in the first digit. So its picks are the same, bit
for bit, and no kind is needed.

**2048 picks from long rows.** A row past 32 768 blocks is picked in chunks of at most 8192 blocks,
each leaving its best `k`, and then among those (`ares_q4_select_chunks`, `_merge`). The chunks take
at most 1025 picks today. Raised to 2048 alone, the merge would get more candidates than its registers
hold from 131 073 cells on. So the chunk kernel runs in **rounds**: its `round` argument says
whether it reads scores or what the round before left, and a later round takes the best `k` of
`8192 / k` neighbouring chunks. `q4_select_picks` reads either through its `Src` parameter, as the merge does
today. The host launches rounds until the merge can hold the rest.

| Cells of a row | Chunks | Rounds behind the first | Candidates of the merge |
| ---: | ---: | ---: | ---: |
| up to 32 768 | none | none | one kernel, the scores in registers |
| 131 072 | 16 | 0 | 32 768 |
| 262 144 | 32 | 1 | 16 384 |
| 1 048 576 | 128 | 2 | 16 384 |

A round reads a quarter of what the one before read, so the whole costs little more than one reading of
the scores. The best `k` of a row are among the best `k` of every union of chunks that holds them,
so the picks are those of one kernel. A chunk holds at least 6553 scores, so 2048 keys and
2048 numbers fit over its start. Qwen4 takes 513 blocks and stays at two launches up to 2 million
cells.

Many rows at once (a prompt) take one block of 256 threads a row today, which reads long scores
again on every pass. Whether chunks pay there too is in [the probe](#the-probe).

### Scores

`ares_q4_block_scores`, `_row` and `_wide` get one argument, `weights` (`[row][head]`, f32, null for
none), and `Q4Kernels::block_scores` an `Option`:

```
score += max(dot, 0) * weight[e]              weight is 1.0 for every head where there are none
```

A product with `1.0` is exact, also fused into the sum, so Qwen4's scores keep their bits without a
second form of the kernel. A lane holds the four weights of its row in registers. The wide kernel
(more than 4 heads or 128 values) stages them behind the queries in shared memory, `4 * heads`
bytes a row more. It is the one that runs DeepSeek's 32 x 128 and the made-up Mistral's 8 x 128.

*Not taken:* folding `|w|` into the queries, which the study of the model proposes. It saves four
registers, needs a pass over the queries, changes the rounding, and cannot be done to queries that
are stored in 4 bits.

### Queries and keys

`ares_q4_indexer_window` keeps its arguments:

- Bit 52 of the configuration word says that the key's norm is a layer norm: mean, variance about it,
  `* weight + bias`, with the bias behind the weight. The sums are of the values less the first one, as
  the image tower's norm has it.
- A null `iq` says that the queries are finished: no items for them. That is `QueryNorm::Input`. The
  commit of a draft tree passes null too, where it runs one row of queries today that nobody reads.
- `block` 1 and no rotation (`rope_dim` 0) work as they are: the mean of one key is that key.
- `ares_q4_indexer_commit` is not launched for blocks of one cell.

**The norm in front of the queries' product** is `(x - mean) / sqrt(var + eps) * w + b` over the
model's width. That kernel exists for the image tower on CUDA and Vulkan (`ares_tower_norm_f32`,
`tower_norm_f32.comp`). It moves to the shared `Kernels` as `layer_norm_f32` with a place to write to,
and the tower calls it there. In `pipeline/halves.rs`:

```
QueryNorm::Input:     Out = layer_norm(half's input);  prepare_for(Out);  iq = q @ Core
CellScore::Weighted:  IndexWeight = weights @ half's input
```

- `Buffer::Out` is free until the attention writes it and wide enough here (4096 values for 3072). Its
  size becomes the larger of the two, which adds nothing for a model we know.
- The half's input is there as f32 in both pipelines (`half_input`, `act_values`). **The lane that
  writes Mistral's stream read must keep it so for attention layers.**
- `Buffer::IndexWeight` is new: 16 bytes a row.
- A draft window keeps nothing more: queries, weights and picks belong to the step.

### Backends

| | What changes | What to check |
| --- | --- | --- |
| CUDA | `q4_select.cuh`, `q4_indexer.cuh`, `basic.cuh` with the moved norm, `src/q4.rs` | the suites below on classes 86, 89 and 120 |
| HIP | Nothing of its own: no kernel of the indexer has a form under `kernels/hip/`, so none can ignore an argument | A tester runs the suite `q4` of `ares-cuda` and `qsa_select_bench --block 1 --signed --check` on a card. A weight that was ignored fails both |
| Vulkan | `q4_select.comp` (the key), `q4_indexer.comp` (bit 52, no queries, weights), `q4_scores_rows.comp` (weights), the moved norm | see below |
| CPU | Nothing. The CPU computes experts; no indexer ever runs there. Its form is the reference | |

Two limits shape the Vulkan twins:

- `q4_indexer.comp` has 124 bytes of push constants of the 128 every device has. So the scores take
  the weights' address in the field of the raw keys, which that mode does not read.
- `q4_scores_rows.comp` uses all of the 16 KiB of shared memory every device has. So an invocation reads
  its 32 weights from the buffer. That is 32 cached reads beside 4096 multiply-adds.

Vulkan reads long scores again on each of nine passes, for Qwen4 too. A row of 131 072 single cells
costs it what a Qwen4 row of 524 288 cells costs. The chunks in rounds are a commit of their own there,
at the end, if a measurement says they pay. No shader here depends on the subgroup's width.

## The pipeline around it

**Prompts.** `Indexer::select` walks the rows in pieces of `64 * block`. Everything else is as today.

**Few rows and drafted windows.** A window writes the key of every row it has, also of drafts that
may be rejected. The next step writes those cells again before any row sees them. A row's scores do
not depend on the rows beside it: one, two or four rows of a group compile from one body.

**The ranges leave the copy to the device.** A step past the dense limit sends the whole plan with
`max_ranges` triples a row, as zeros that the selection then writes. That is 6.2 KB a row for Qwen4 and
**24.6 KB for Mistral**: 12 MiB for 512 rows, about 4 ms on PCIe 3.0 x4, in every round
of decode, because the hand-overs lie behind the plan's room. So:

- a listed plan puts its ranges last and says how many bytes the host writes;
- the hand-overs go in front of the plan;
- the copy ends where the host's bytes end.

Both pipelines and both backends share the code. For Qwen4 it is the same work with a smaller copy, 3 MiB less
a round (the first point of [the TensorRT study](../studies/tensorrt-llm.md#1-the-inbox)). It gets
an A B A B of its own.

**K and V beyond VRAM.** The picks decide which far cells a row reads, as today: the lists are the
same. Two units come apart:

- The copies of far cells in VRAM hold blocks of 4 cells (`FAR_BLOCK_CELLS`), whatever the indexer
  picks. The load prices a copy at the indexer's block (`load/mixture.rs`), so for
  single cells it would count a quarter of the bytes. `worth::FarCopies` gets both units: `pick_cells` for the
  number of slots, `copy_cells` for their bytes.
- A miss brings four cells for one that is read. The gain is less by
  `(1 - kept) * reads * (copy_cells / pick_cells - 1)` times what a cell takes over the link, which the
  load has measured. For Qwen4 the factor is 0, and the choice stays the same number.
- `near_price` measures a far cell with picks of the shape's block, so its price is right already.
  `FAR_KEPT` was measured on the 35B. How long the picks of single cells stay is for the lane with the
  real file; the counters are there.

**Prompt cache and checkpoints.** Keys lie in the pages, one a cell, and go where the page goes. A
page of 128 cells has 32 KiB of them in f16 a layer, against 8 for Qwen4. A checkpoint holds
nothing of the indexer. A sequence may be cut at any cell, not only where a block ends.

**The draft block** (MTP) is a layer of the same kind with its own keys. Nothing here is new for it.

**What it takes on Mistral 5 Nano**, 8 attention layers, on the card that holds them:

| | 128K | 1M |
| --- | ---: | ---: |
| Keys in f16 | 256 MiB | 2 GiB |
| Scores | 32 MiB | 256 MiB |
| Ranges of a step of 512 rows | 12 MiB | 12 MiB |

## What it costs Qwen4

| Change | Bits | Plans | Speed, and how it is kept |
| --- | --- | --- | --- |
| The key of a score | same picks | none | three instructions a score, once where scores are in registers |
| Weights | same scores (times 1.0) | none | one multiplication a head and key, four registers a thread |
| Rounds | same launches: 513 picks need none | none | the chunk kernel holds eight picks a thread in place of five |
| The window's flag | same | none | one branch an item |
| Rows of scores | 256 as before | the golden plans hold it | none |
| Ranges out of the copy | same | the inbox keeps its size on the device | faster |

What holds it:

- `tests/golden/mixture-plans.txt` and the pinned plans of the dense pipeline, unchanged;
- the tests that hold the scores' bits to `kernel_score` and the picks to `select_cells`
  (`crates/cuda/tests/q4.rs`), unchanged;
- `qsa_select_bench` old against new, and A B A B of the 35B under the exclusive lock: decode at 128K
  and 512K, and a cold prompt. **A commit that loses more than the noise there becomes a compiled form of its
  own** (a template argument, one source) before anything else is built on it.

## The probe

Queued when this was written: `qsa_select_bench` with a prototype of the key, the weights and the
rounds against the kernels of today, on the RTX 4070 and the RTX 3060.

## Tests

**Per kernel, CUDA and Vulkan, against f64 forms of the reference** (`cell_score`, `select_cells`):

| Test | What |
| --- | --- |
| The order of scores | 1K cells with 512 picks, 20K and 200K with 2048. Weights that are all negative, nine in ten negative, all positive. Every pick the sort's |
| Zero | Cells that no head likes under negative weights: `0.0` and `-0.0` mixed, the K-th score on that plateau. The lower cells win |
| Rounds | 2048 picks at 32 768, 32 769, 131 072, 131 073, 262 145 and 1 048 576 cells, scores of few levels, a short row beside a long one in one launch |
| Weights | 4 x 128, 8 x 128, 32 x 128; groups of 1, 3, 4 and 64 rows; the scores within 1e-5 of the reference, and a row alone and in company bit for bit |
| No weights | The bits of `kernel_score` |
| Keys | Layer norm with a bias and an epsilon of its own; a constant key, which is its bias; blocks of one through windows, rejections, a replay and a tree's commit |
| Backends | `q4_traits` runs the same step through both, `q4_twins` holds the shapes equal |

Each of these mistakes must fail a test when it is made on purpose: weights ignored, the sign
dropped, all negative scores alike, `-0.0` below `0.0`, the mean left in the key, the bias left out.

**In the pipelines, on small made-up models:**

- **A whole file with single cells.** The reader of `qwen4exp` takes a compress ratio of 1 already,
  and so does its reference. One case more in `synthetic/cases.rs`, dense and as a mixture, takes blocks of one
  through every suite there is: placements, K and V in RAM, the prompt cache, windows, graphs.
- **The weighted kind through a changed description** (`HeldTo::Description`), on a model of one
  residual stream, held to the reference that reads the description. That reference learns an indexer:
  both scores, both norms, both places of the query's norm.
- **The made-up Mistral 5 Nano** runs when its other parts do. Its suite then covers this lane without
  a line, with eight heads. The real file has four, so the case above has four.

A pick may differ from the reference's only near the edge: within 0.02 of the scores' RMS from the K-th, as
Qwen4's tests have it.

## The commits

Lines are estimates, code and tests apart. Each is measured or tested alone.

| # | Commit | Code | Tests | State |
| --- | --- | ---: | ---: | --- |
| 1 | `ares-cuda, ares-vulkan`: the selection orders negative scores | 30 | 150 | |
| 2 | `ares-cuda`: 2048 picks from long rows in rounds of chunks | 110 | 120 | |
| 3 | `ares-cuda, ares-gpu, ares-vulkan`: a weight for each head in the block scores | 130 | 200 | |
| 4 | The same crates: keys with a layer norm, a window without queries, no carry for blocks of one | 100 | 160 | |
| 5 | The same crates: the layer norm of f32 rows belongs to the shared kernels | 90, moved | 40 | |
| 6 | `ares-model`: blocks of one cell, their rows of scores, a made-up file with them | 60 | 80 | |
| 7 | `ares-model`: the indexer's score and norms are kinds of the description | 260 | 220 | |
| 8 | `ares-gpu, ares-model`: a step does not send the ranges the device writes | 90 | 60 | |
| 9 | `ares-runtime, ares-server`: copies of far cells and picks have units of their own | 50 | 60 | |
| 10 | `ares-vulkan`: long rows in chunks, if measured faster | 150 | 40 | |
| 11 | This page, `pipelines.md`, `kernels.md`, `vulkan.md`, `CHANGELOG.md` | | | |

After 1 to 3 comes the A B A B of the 35B. 8 and 10 have their own. 8 and 9 do not depend on the
others. About 1000 lines of code, and as many of tests.

**Beside the other lanes.** `experts/router-kinds` changes `mixture/part*` and `pipeline/shape.rs` for the
experts and has a `Score` of its own for the router there: the two meet in the description, not in a kernel. `cuda/fused-kernels` adds to
`crates/cuda/src/q4.rs` around the mixers and leaves the indexer's kernels alone.

## What is left to others

**The lane that brings Mistral 5 Nano:** its row in the table and the filling of the fields above from
`nemochonk::Config` and `Weights`; attention without gate, norms and rotation in the mixture; the f32
form of the half's input from its stream read; how its picks spread on real text, how many of its
scores are negative, whether copies of far cells pay; its speed.

**The lane that brings DeepSeek.** Done here for it: the weighted score at 32 x 128, 512 picks of
single cells, the order of negative scores. The rest goes here:

| Part | Where it goes |
| --- | --- |
| The best 2048 blocks of 8 (level one) | One more `Src` of `q4_select_picks`: the key of a block is the largest of its cells, the newest block has the highest key there is. The picks go out as numbers and not as ranges |
| Scores inside the candidates (level two) | An argument of the score kernels: the list of blocks a row walks in place of all of them. Then one more `Src` that turns a place in the list into a cell. Nothing scores cells that were not asked for |
| Picks that later layers reuse | No kernel. The lists lie in the step's plan until the next selection writes them. `Ops::select` returns where the layer's source is another one. A cut between two cards sends them, some 10 KB a row |
| Latents of two tokens | The row's record says how many keys it sees; the kernels take it from there |
| Rotation of the last 64 values, queries and keys in 4 bits | A start of the rotated values in the configuration word; a third `KeyFormat` |
| Queries from the low-rank query, keys from the compressor's latent | `QueryNorm::None`; its own part, not the window's |
| The window of 128 cells beside the list | The attention's plan: dense items beside listed ones |

**Later, for speed, each with its own A B A B:** scores on the tensor cores for prompts (llama.cpp's
`lightning_indexer_kernel_mma` and Strata's `k_dsa_indexer_scores_tc`, both MIT, have the shape);
a threshold from a sample that picks a row in one reading (Basalt's `sdsa_sampled.cuh`, MIT), in place of the
chunks and not beside them; index keys in the 8 bits the model was trained with.
