# The indexer's kinds

An attention layer with an indexer reads a bounded number of cells a row, and the indexer picks
them. Ares runs Qwen4's kind of it, and since 2026-12-27 what Mistral 5 Nano's needs, which proved
the parts, and what of DeepSeek-V4.1-Flash's is the same kernel with another argument. Both
pipelines and both backends run them. A model that has the kind and is served is still to come:
[what is left to others](#what-is-left-to-others).

The rules it follows are those of [pipelines.md](pipelines.md): a new kind in the description and a
part in the pipeline, never a hook or a model's name. One source with arguments, no second pair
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

**The scale is left out.** `1 / sqrt(heads * width)` is one positive factor of all of a row's
scores. It changes no order, so no kernel gets it. Tests that compare scores with the reference
multiply by it.

## The description

A field says only what a tensor cannot say.

`pipeline::shape::Indexer` says its sizes (heads, width, cells of a block, budget) and:

| Field | Values | Qwen4 | Mistral |
| --- | --- | --- | --- |
| `score` | `CellScore::Sum`, `CellScore::Weighted` | `Sum` | `Weighted` |
| `norm` | `IndexNorm::Rms(eps)`, `IndexNorm::Layer(eps)`, of keys and queries | `Rms`, the model's epsilon | `Layer`, 1e-6 |
| `query_norm` | `QueryNorm::Heads`, `QueryNorm::Input`, `QueryNorm::None` | `Heads` | `Input` |

- `score` must be in the shape, though the tensor of the weights says it too: the estimate before a
  load reads the shape alone, and weights cost a row `4 * heads` bytes.
- One `IndexNorm` serves both norms: in both models they are of one kind with one epsilon.
- `QueryNorm::None` is DeepSeek's. It is refused by name until its lane brings it, and so are
  queries normed in front of their product in a model that rotates them (`Shape::check_*`).
- `block` is 1 for single cells.

`pipeline::tensors::IndexerTensors` holds the matrices of the queries and the keys, and:

| Role | Type | From the file |
| --- | --- | --- |
| `q_norm`, `k_norm` | `NormTensors { weight, bias: Option }` in place of a plain weight | `indexer.q_norm`, `indexer.k_norm`, `.weight` and `.bias` |
| `weights` | `Option<Matrix>`, `n_embd` to `n_head` | `indexer.proj.weight` |

When a layer is laid out its shape and tensors are held against each other
(`IndexerTensors::checked`): `Weighted` with the matrix, `Layer` with both biases, `q_norm` as wide
as `query_norm` says. Otherwise the load ends with the name of what is wrong.

On the device (`IndexerW`) a layer norm's bias lies **directly behind its weight**. So a norm stays
one address, and the window's kernel needs a flag and no further argument.

What follows from the shape and is not declared:

- With `block` 1 a sequence carries nothing: `carry_bytes` is 0, also with a rotation, because a
  block always begins inside the window that completes it. So the slot, a checkpoint of the prompt
  cache and what a draft chain saves and puts back hold nothing of the indexer.
- The longest draft tree and the dense limit are `top_k + block - 1`, as today.
- Rows scored at a time are `64 * block`. That is today's 256 for Qwen4, so its plans keep their
  numbers. For single cells it is 64, and the buffer costs the same 256 bytes a cell of context: 32
  MiB at 128K, 256 MiB at a million, in place of 128 MiB and 1 GiB.

`Shape::check_mixture` keeps its line about the rotation until the attention without one is in the
mixture: that is not the indexer's.

## The kernels

### Selection

**One order for all scores** (`q4_score_key`, `score_key` in `q4_select.comp`). A score that is not
negative gets its bits with the highest one set, a negative one its bits inverted, and both zeros
the key of `0.0`. Key 0 stays free for "no score". Qwen4's scores keep their order and their ties,
and fall into the same bins as before, shifted by 128 in the first digit. So its picks are the same,
bit for bit, and no kind is needed.

**2048 picks from long rows.** A row past 32 768 blocks is picked in chunks of at most 8192 blocks,
each leaving its best `k`, and then among those (`ares_q4_select_chunks`, `_merge`). With 2048 picks
the merge would get more candidates than its registers hold from 131 073 cells on. So there are
**rounds** between the two: a round takes the best `k` of the candidates of `8192 / k` neighbouring
chunks and leaves them where the first of those chunks began. It is the body of the chunk kernel,
which reads candidates in place of scores through the `Src` parameter of `q4_select_picks`, as the
merge does, compiled as `ares_q4_select_round`. The host launches rounds until the merge can hold
the rest.

| Cells of a row | Chunks | Rounds behind the first | Candidates of the merge |
| ---: | ---: | ---: | ---: |
| up to 32 768 | none | none | one kernel, the scores in registers |
| 131 072 | 16 | 0 | 32 768 |
| 262 144 | 32 | 1 | 16 384 |
| 1 048 576 | 128 | 2 | 16 384 |

A round reads a quarter of what the one before read, so the whole costs little more than one reading
of the scores. The best `k` of a row are among the best `k` of every union of chunks that holds
them, so the picks are those of one kernel. A chunk holds at least 6553 scores, so 2048 keys and
2048 numbers fit over its start. Qwen4 takes 513 blocks and stays at two launches up to 2 million
cells.

**Many rows at once** (a prompt's) go through the chunks as well. Until 2026-12-27 each took one block
of 256 threads, which read long scores again on every pass.

### Scores

The body of `ares_q4_block_scores`, `_row` and `_wide` has an argument `weights` (`[row][head]`,
f32) and a template parameter that says whether there are any. `Q4Kernels::block_scores` takes an
`Option` and launches the form for it.

```
where the queries are loaded:   u[e] = u[e] * |w[e]|,   and a bit for each negative w[e]
for each key and head:          part = max(dot, 0);     score += the bit is set ? -part : part
```

`w * max(0, u . g)` is `sign(w) * max(0, (|w| u) . g)`, so the size of a weight goes into the
queries once, in registers, and the loop over the keys flips a sign. Only the launch's queries
change, not the buffer.

**Why a compiled form and not a plain argument.** The first prototype multiplied by a weight that
was 1.0 for Qwen4. The bits were the same, but four rows of Qwen4 took 1.7 times as long and one row
8 to 14 % longer: the queries of four rows fill a thread's registers, and four more leave room for
fewer threads. With the compiled form Qwen4's kernels keep their instructions, and the weighted ones
take the time of the plain ones for the same number of keys. It is one source and two names in the
module, which costs the load some kilobytes.

**A step of many rows takes the tensor cores** (`ares_q4_tile_scores`, `Q4Kernels::block_scores_of_many`,
CUDA from Ampere on), where the keys are f16 and there are up to 4 heads of up to 128 values. A block has the
queries of 32 rows in shared memory as f16, each row's divided by a power of two and with the sizes of its
weights in them, and walks the keys 32 at a time. A head's products are an operand of their own, since its sum is
rectified alone. On an RTX 4070 64 rows of two sequences over 200 000 cells took 5.0 ms instead of 30.9.

- The kernels above give a row the same bits whatever rows are beside it, and so does this one, but
  not the same as theirs: a query's values are rounded to f16. So the step decides, and not the
  launch: every step of more than eight rows takes it, however a prompt is cut.
- A launch has as many rows as the buffer of the scores holds of the longest sequence in the
  step (`Indexer::rows_at_once`). The buffer is made for the context's length.
- AMD's cards, Turing and Vulkan take the kernels above.

The wide kernel (more than 4 heads or 128 values) does the same where it stages the queries in
shared memory. It is the one that runs DeepSeek's 32 x 128 and the made-up Mistral's 8 x 128. It is
right but slow for DeepSeek: 0.41 ms a row for 65 536 keys, where the keys alone could be read in
0.04. That lane needs scores on the tensor cores ([below](#what-is-left-to-others)).

### Queries and keys

`ares_q4_indexer_window` has the arguments it had for Qwen4:

- Bit 52 of the configuration word says that the key's norm is a layer norm: mean, variance about
  it, `* weight + bias`, with the bias behind the weight. The sums are of the values less the first
  one, as the image tower's norm has it.
- A null `iq` says that the queries are finished: no items for them. That is `QueryNorm::Input`. The
  commit of a draft tree passes null too.
- `block` 1 and no rotation (`rope_dim` 0) work as they are: the mean of one key is that key.
- `ares_q4_indexer_commit` is not launched for blocks of one cell.

**The norm in front of the queries' product** is `(x - mean) / sqrt(var + eps) * w + b` over the
model's width: `Kernels::layer_norm_f32` on CUDA and Vulkan, which was the image tower's and has a
place to write to now. In `pipeline/halves.rs`:

```
QueryNorm::Input:     Out = layer_norm(half's input);  prepare_for(Out);  iq = q @ Core
CellScore::Weighted:  IndexWeight = weights @ half's input      (in front of the lines above)
```

- `Buffer::Out` is free until the attention writes it and wide enough here (4096 values for 3072).
  Its size becomes the larger of the two, which adds nothing for a model we know.
- The half's input is there as f32 in both pipelines (`half_input`, `act_values`); in the dense one the
  merge of a tensor split writes it so because `Readers::plain` asks for it, and `attention_readers`
  names every matrix that needs the input in a prepared form, the weights' among them. **The lane that
  writes Mistral's stream read must keep it so for attention layers.**
- `Buffer::IndexWeight` takes 16 bytes a row.
- A draft window keeps nothing more: queries, weights and picks belong to the step.

### Backends

| | What it has | What to check |
| --- | --- | --- |
| CUDA | `q4_select.cuh`, `q4_indexer.cuh`, `basic.cuh` with the layer norm, `src/q4.rs` | the suites below on classes 86, 89 and 120 |
| HIP | Nothing of its own: no kernel of the indexer has a form under `kernels/hip/`, so none can ignore an argument | A tester runs the suite `q4` of `ares-cuda` and `qsa_select_bench --block 1 --signed --check` on a card. A weight that was ignored fails both |
| Vulkan | `q4_select.comp`, `q4_indexer.comp` (bit 52, no queries, weights), `q4_scores_rows.comp` (weights), `layer_norm_f32.comp` | see below |
| CPU | Nothing. The CPU computes experts; no indexer ever runs there. Its form is the reference | |

Two limits shape the Vulkan twins:

- `q4_indexer.comp` has 124 bytes of push constants of the 128 every device has. So the scores take
  the weights' address in the field of the raw keys, which that mode does not read.
- `q4_scores_rows.comp` uses all of the 16 KiB of shared memory every device has. So an invocation
  reads its 32 weights from the buffer and multiplies the parts with them. That is 32 cached reads
  beside 4096 multiply-adds. Both score shaders get the weights as a specialization constant
  decides, so Qwen4's pipelines stay as they are.

Vulkan holds no scores in registers: a workgroup reads those of its row on each of nine passes. So
rows past 32 768 blocks are picked in chunks and rounds there too (modes 2 and 3 of
`q4_select.comp`). No shader here depends on the subgroup's width.

## The pipeline around it

**Prompts.** `Indexer::select` walks the rows in pieces of `64 * block`.

**Few rows and drafted windows.** A window writes the key of every row it has, also of drafts that
may be rejected. The next step writes those cells again before any row sees them. A row's scores do
not depend on the rows beside it: the kernels for one row and for groups of four compile from one
body.

**The ranges are not in the copy to the device.** The selection writes the ranges of a step past the
dense limit, `max_ranges` triples a row: 6.2 KB a row for Qwen4 and **24.6 KB for Mistral**, 12 MiB
for 512 rows. Until 2026-12-27 they were sent as zeros, in every round of decode (the first point of
[the TensorRT study](../studies/tensorrt-llm.md#1-the-inbox)). Now:

- a listed plan puts its ranges last and says how many bytes the host writes (`Plan::written`);
- the hand-overs lie in front of it (the mixture's in front of the record, against its start);
- the copy ends where the host's bytes end.

Both pipelines and both backends share the code. Groups of rows of a step of the dense pipeline
(`pipeline_rows`) have a plan each in one copy, which still covers the ranges between two of them.

**K and V beyond VRAM.** The picks decide which far cells a row reads, as today: the lists are the
same. Two units come apart:

- The copies of far cells in VRAM hold blocks of 4 cells (`FAR_BLOCK_CELLS`), whatever the indexer
  picks. `worth::FarCopies` has both units: `pick_cells` for the number of slots, `copy_cells` for
  their bytes.
- A miss brings four cells for one that is read. The gain is less by `(1 - kept) * reads *
  (copy_cells / pick_cells - 1)` times what a cell takes over the link, which the load has measured.
  For Qwen4 the factor is 0.
- `near_price` measures a far cell with picks of the shape's block, so its price is right already.
  `FAR_KEPT` was measured on the 35B. How long the picks of single cells stay is for the lane with
  the real file; the counters are there.

**Prompt cache and checkpoints.** Keys lie in the pages, one a cell, and go where the page goes. A
page of 128 cells has 32 KiB of them in f16 a layer, against 8 for Qwen4. A checkpoint holds nothing
of the indexer. A sequence may be cut at any cell, not only where a block ends.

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
| The key of a score | same picks | none | none to see |
| Weights | its kernels are not touched | none | a compiled form, since a plain argument cost up to 80 % |
| Rounds | same launches: 513 picks need none | none | none to see; the round is a kernel of its own |
| The window's flag | same | none | one branch an item, none to see |
| Rows of scores | 256 as before | the golden plans hold it | none |
| Chunks for a prompt's long rows | same picks | none | their selection 1.5 to 2 times faster past 131 072 cells |
| Chunks on Vulkan | same picks | none | the selection 3.4 times faster at 262 144 cells, 7 at a million |
| Ranges out of the copy | same | the inbox keeps its size on the device | a decode step 2 to 6 % shorter where a part has room for 2048 rows |

What holds it:

- `tests/golden/mixture-plans.txt` and the pinned plans of the dense pipeline, unchanged;
- the tests that hold the scores' bits to `kernel_score` and the picks to `select_cells`
  (`crates/cuda/tests/q4.rs`), unchanged;
- the 35B (IQ3_XXS on two cards) at 6000 and 33 000 cells: 64 rows of logits and 32 greedy tokens
  are those of `39ecbeae` bit for bit;
- A B A B under the exclusive lock ([experiments/indexer-kinds.md](../experiments/indexer-kinds.md)):
  the kernels of a few rows level, a decode step of the 35B 2 to 6 % shorter at 8000 and 140 000
  cells, prompts level.

## What single cells cost

Of a decode row of Mistral 5 Nano's 8 attention layers, scores and selection
([experiments/indexer-kinds.md](../experiments/indexer-kinds.md)): on the RTX 4070 1.0 ms at 128K
and 5.3 ms at a million, on the RTX 3060 1.7 and 9.4. The scores are nine tenths of it at a
million: they read every key, 256 bytes a cell.

## Tests

**Per kernel, CUDA and Vulkan, against f64 forms of the reference** (`cell_score`, `select_cells`):

| Test | What |
| --- | --- |
| The order of scores | 1K cells with 512 picks, 20K and 200K with 2048. Weights that are all negative, nine in ten negative, all positive. Every pick the sort's |
| Zero | Cells that no head likes under negative weights: `0.0` and `-0.0` mixed, the K-th score on that plateau. The lower cells win |
| Rounds | 2048 picks at 32 768, 32 769, 131 072, 131 073, 262 145 and 1 048 576 cells, scores of few levels, a short row beside a long one in one launch |
| Weights | 4 x 128, 8 x 128, 32 x 128; groups of 1, 3, 4 and 64 rows; the scores within 1e-5 of the reference, and a row alone and in company bit for bit |
| No weights | The bits of `kernel_score`; the launch is the plain form's |
| Keys | Layer norm with a bias and an epsilon of its own; a constant key, which is its bias; blocks of one through windows, rejections, a replay and a tree's commit |
| Backends | `q4_traits` runs the same step through both, `q4_twins` holds the shapes equal |

Each of these mistakes was made on purpose and failed a test: weights ignored, the weights of other
rows, the sign dropped, all negative scores alike, `-0.0` below `0.0`, a round that sees one chunk,
the mean left in the key, the bias left out.

**In the pipelines, on small made-up models:**

- **A whole file with single cells.** The reader of `qwen4exp` takes a compress ratio of 1, and its
  reference had nothing to learn. One case more in `synthetic/cases.rs`, dense and as a mixture,
  takes blocks of one through every suite there is: placements, K and V in RAM, the prompt cache,
  windows, graphs.
- **The weighted kind through a changed description** (`HeldTo::Description`), on a model of one
  residual stream in the dense pipeline, held to the reference that reads the description, which
  has an indexer with both scores, both norms and both places of the query's norm. Every layer is
  compared past the dense limit as well.
  A second case has its matrices in Q8_0 and the weights in F32, as the published files do, so the
  products of one input take it in different forms. **Not run:** the kind under a tensor split, since
  the placement tests open only files that are what they say. A host test holds the list of what reads
  an attention block's input (`attention_readers`), which that path depends on.
- **The made-up Mistral 5 Nano** runs in the mixture's suites since 2026-12-29
  ([recurrent-kinds.md](recurrent-kinds.md#tests)), with eight heads and past the dense limit. The
  real file has four, so the case above has four.

A step that crosses the dense limit reads device-made lists for all of its rows. A row within the
limit then takes another attention kernel than it takes alone (with K and V quantized, the direct
one in place of the tensor cores'), so its last bits depend on the window it is in. The made-up
Qwen4 with single cells shows it as well: it comes from the lists and not from the kind, and once in
a conversation. The windows of the bit test end at the limit.

## What is left to others

**The lane that brings Mistral 5 Nano:** its row in the table and the filling of the fields above
from `nemochonk::Config` and `Weights` (done, with attention without a rotation in the mixture and
the f32 form of the half's input); how its picks spread on real text, how many
of its scores are negative, whether copies of far cells pay; its speed.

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

**Scores on the tensor cores** belong to DeepSeek's lane, which cannot do without them, and then
serve the prompts of the others. llama.cpp's `lightning_indexer_kernel_mma` and Strata's
`k_dsa_indexer_scores_tc` (both MIT) have the shape, and #555 has one for exactly 32 x 128
(`ares_ds4_indexer_score`; ghasty3's, to be credited if it is taken).

**Later, for speed, each with its own A B A B:** a threshold from a sample that picks a row in one
reading (Basalt's `sdsa_sampled.cuh`, MIT), in place of the chunks and not beside them; index keys
in the 8 bits the model was trained with.