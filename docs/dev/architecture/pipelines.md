# Two pipelines

Ares has two pipelines, a **dense pipeline** and a **mixture pipeline**, each for every model of
its kind, on CUDA and on Vulkan: one machinery of steps that every model shares. An architecture
is a function from a file to a **description** (sizes, kinds of layers and constants, and the
tensors by role), and it has no code in a step. A model that does not fit gets a new kind in the
description and a part in the pipeline, never a hook. A model adds only its description, its
tokenizer and its chat template. The rest belongs to a pipeline and is decided by the file's
metadata and the devices, never by the model's name:

- placement and tiers;
- K and V placement;
- the RAM books;
- drafting;
- the prompt cache;
- step recording (CUDA graphs, and what Vulkan gets for them);
- the backends.

Every step of the rebuild below is one pull request that keeps every test green; a step that
moves code changes no arithmetic and no order of launches. Timings of the moves:
[experiments/pipelines.md](../experiments/pipelines.md).

## Where the code lives

```
ares-gpu             the backend interface: a trait per kernel family both pipelines call
ares-runtime         the Model and DeviceModel traits, the conductor, the expert store, the RAM books
ares-model
  architectures.rs   the one table of architectures: name, how a file is read, its MTP block
  files/             metadata and tensors from the file
  blocks/            the parts of a step that own state (overview.md, "The shared model layer")
  pipeline/          what both pipelines share around the blocks:
    shape.rs           Shape, the half of a model's description that is no tensor
    tensors.rs         Tensors, its other half: the tensors by role
    profile.rs         Profile<N> and Marks over a pipeline's N phases
    meeting.rs         Meeting<T>, the rendezvous of parts that open together, and Tally<T> on it
    weights.rs         the weight arena (Arena, Mat) and the weights of a layer's halves
    halves.rs          the recurrent and attention halves, written once over a part's Ops
    model.rs           the half of a Model impl both write (text_half!, pages, prefix cache, fingerprint)
    step.rs            the start of every step (settle: commit, pages freed, tables, MTP, copies)
    dflash.rs          DFlash's hooks
    away.rs            a drafter on a device of its own: its device, lanes and copy of the head
  dense/             the dense pipeline: Dense, placement, plan, choose (measured layouts), part/
                     (graph, ops, tensor split, streams, index, block, progress), session, harness,
                     reference (reads the description)
  mixture/           the mixture pipeline: describe, Mixture<B>, placement, the tiers (feed, misses,
                     board, usage, prune, roles, flow), part/ (core, pass, wide, mailbox, regions),
                     runtime/
  qwen35/            config, weights, reference
  muse_glimmer/      config, weights, reference, the made-up models, the image tower (vision/)
  qwen4exp/          config, weights, reference, the made-up models (synthetic.rs)
  nemochonk/         config, weights, reference and the made-up model of Mistral 5 Nano; no pipeline
                     runs it yet
  qwen3vl/, dflash/  the image tower; the DFlash drafter, generic over the backend
  synthetic/         the made-up models by architecture, and those the suites run (cases.rs)
ares-server
  load/phases.rs     the phases of every load, in their order
  load/dense.rs      one load for every dense architecture
  load/mixture.rs    one load for every mixture
```

### What is shared and what is not

| Concern | Dense | Mixture | Shared |
| --- | --- | --- | --- |
| The `Model` impl | `dense/runtime.rs` (`Dense`) | `mixture/runtime.rs` (`Mixture`) | Half: `pipeline/model.rs`. Still twice: `OpenError`, `PartReport`, `with_projector`, `with_chat_options`, `reports`. The fingerprint's tag and facts are the model's |
| The start of a step | `DenseDevice<B>` | `mixture/runtime/device.rs` | `pipeline/step.rs` (`settle`); `StepInputs` and drafter ids in `blocks/step.rs`. The mixture adds waits for experts and passes |
| Placement | single, tensor split by heads and FFN units, layer split by bytes | layers per device, or every device on every layer (one mixer, N-1 workers), room left for expert slots | The cuts by shares (`cuts`, `check_shares`, `fit_shares`) |
| The estimate before opening | `dense/plan.rs` (`Estimate`, `Footprint`) | `mixture/runtime/plan.rs` | No |
| Weights on a device | `dense/load.rs` with its chooser | `mixture/load.rs`, the file's layout | `pipeline/weights.rs` (`Arena`, `Mat`); on the device an `ares_gpu::Arena`, cut where tensors begin under the largest buffer (#257) |
| Layouts measured at load | `dense/choose.rs` (`Chooser`, `Balance`, a `Tally`) | none | No (step 12) |
| Parts that open together | `Balance` | `Meeting<T>` | `pipeline/meeting.rs` |
| The layer graph | `dense/part/graph.rs`, from the description | `mixture/part.rs`, from the description; `mixture/part/core.rs` (`core`, `follow`), the experts | The recurrent and attention halves (`pipeline/halves.rs`); the stream mixer (`blocks/mixer.rs`) |
| Splits across devices | `part/tensor.rs` (merges, push or post), the layer split's groups | the exchange over `Ports`, `roles.rs`, `part/regions.rs`, `part/mailbox.rs` | One route rule (`ares_cuda::Route::between`; [Devices](devices.md#several-devices)) |
| Step profile | 6 phases | 8 phases | `pipeline/profile.rs` |
| K and V | all in VRAM under full attention; with an indexer (a dense Qwen4) near pages in VRAM, far pages in RAM, indexer keys in VRAM (`Part::open_far`) | near pages in VRAM, far pages in RAM, indexer keys in VRAM | `blocks/kv.rs`, the far pools (`blocks/far.rs`) and their driver (`blocks/far/pools.rs`, `FarPools`); the near pages priced by `ares_runtime::worth` (#211) with each pipeline's input |
| The RAM books | the embedding table, far pages (a dense Qwen4), checkpoints | the expert tier, far pages, the n-gram table, checkpoints | `PinnedRam` |
| MTP | `dense/mtp.rs` (`PartLayer`), `dense/part/block.rs` for a dense Qwen4 | `mixture/mtp.rs` (`BlockLayer`), `part/mtp.rs` | The driver (`blocks/mtp.rs`); the adapter is the architecture's layer |
| DFlash | `part/dflash.rs` | `part/dflash.rs`; on a device of its own (`--draft-device`) | `pipeline/dflash.rs` (`Hooks`); `pipeline/away.rs` (`Away`, `DraftHead`), so far built for the mixture alone |
| The prompt cache | `part/resume.rs` | `resume.rs`, `part/resume.rs` | `blocks/slots.rs`, two adapters (`Copies`) |
| Step recording | `blocks/graphs.rs` | `part/graphs.rs`: decode layers in pieces (#219) | `blocks/graphs.rs` (`StepGraphs`) |
| A long step's progress (#86) | `part/progress.rs`: events behind each block of a prompt step over 16 rows, read by `DeviceModel::wait_sharing` | `runtime/pass.rs` and `runtime/device.rs`: raised as the host gets through layers | The runtime's share (`StepContext::share`) |
| The backend | `B: Gpu` | `B: MixtureGpu` (`mixture/backend.rs`) | `ares-gpu`, monomorphized |
| Sessions for tests and tools | `session.rs`, `harness.rs` | `session.rs` | One harness per pipeline is right |
| Description | `Shape`, `Tensors` | the same | `pipeline/shape.rs`, `pipeline/tensors.rs` |
| How a file is read, CPU reference | per architecture | per architecture | Shared pieces in `crate::reference` |
| The server's load | `load/dense.rs` | `load/mixture.rs` | The skeleton of phases (`load/phases.rs`, `run`; step 14) and the pieces its phases call (`hold_devices`, `chat_options`, `Budget::of`, `start::start`, `log_prices`) |

## What an architecture provides

**Its row in one table** (`crates/model/src/architectures.rs`, `ARCHITECTURES`): the name, two
functions from a file to its description (`Shape`, `Tensors`), and its MTP block as a file of its
own holds it (`Block`: which files are one, which tensors, how it is read). The server's load, its
check and outlook, `--help-json`, the drafters, the LoRA adapters and the self-check ask this table
and compare no names. The shape decides the pipeline (`Shape::has_experts`), and what the dense
pipeline does not run of a shape is refused by its name in one place (`Shape::check_dense`). An
architecture no pipeline runs yet (`nemochonk`) has no row. The functions are called at load, never
in a step.

A test (`no_shared_code_names_an_architecture`) fails when code under `blocks/`, `dense/`,
`mixture/` or `pipeline/` names an architecture.

### Dense

The dense pipeline reads the description and nothing else: `Dense`, `Estimate`, `Part<B>`,
`Harness<B>` and `Session` know no architecture, and the pipeline is compiled once per backend.

| Item | What it is |
| --- | --- |
| `pipeline::Shape` (`pipeline/shape.rs`) | Width, vocabulary, context, norm epsilon, rotary parameters; per layer its kind (recurrent with the delta rule's shape and its output gate, `Recurrent::gate`; attention with heads, K/V heads, head size and an optional indexer), its sliding window, whether it rotates, and its feed-forward part (`FeedForward`: dense with its width, or `Experts` with their number, picks and widths); the hashed n-gram table (`Lookup`); the residual's streams and their mixer's rank; a norm of the embeddings, the epsilon of post-norms, the scale and soft cap of the logits; the MTP layers. Placement, the estimate, page and checkpoint bytes and the scratch read only this. |
| `pipeline::Tensors` (`pipeline/tensors.rs`) | The tensors by role: embedding, head, per layer `LayerTensors` (norms, post-norms, mixer, feed-forward, `streams`, the n-gram block's `lookup`), `head_mixer`, the indexer's, the MTP layer. A feed-forward part is dense or a mixture of experts (`ExpertTensors`: router, routed experts, shared expert). A role a model may lack is an `Option`, so there is no flag beside it that could disagree: post-norms, the norms of the query and key heads. The output gate of an attention is in the queries' matrix, in one of its own, or not there (`GateTensors`). How a role is cut under a tensor split is the pipeline's. |

What follows from the description is asked of it, not declared:

| Question | Answer |
| --- | --- |
| The pipeline (`Shape::has_experts`) | A layer of experts makes a mixture. |
| What the dense pipeline does not run (`Shape::check_dense`) | Experts, the n-gram block; refused by name. |
| Draft trees (`Shape::draft_trees`) | None with a sliding window: the rows of a tree would read their window over the cells of other rows, and a ring has no commit for an accepted path. |
| The longest draft tree (`Shape::attention_tree_rows`) | The indexer's dense limit. |
| The split of a load that is not told how (`Shape::splits_by_tensor`) | By tensors for a residual of one stream, by layers for several (Q10 below). |

**The layer graph** (`dense/part/graph.rs`). A layer is two halves, mixer and feed-forward. For
each half the part reads its input from the residual (the RMS norm, which a tensor split's merge
has already made; or the half's stream mixer for several streams), computes it into the partial
rows (`pipeline/halves.rs`, `dense/halves.rs`), applies the half's post-norm where it has one (under
a tensor split the merge applies it to the sum) and writes the result into the residual. Before the
head it gathers the wanted rows with the output norm, or reads them through the head's stream mixer.
A half the device holds nothing of is a partial result of zero. A new kind of layer is a new kind in
the description and new operations in the pipeline, never code of a model.

**The MTP block** is one of two forms (`DraftBlock`): `Layer`, an attention layer of its own kind
(`dense/mtp.rs` `PartLayer`; `qwen35`'s), or `Streams`, a layer of the model's kind behind an input
of its own (`dense/part/block.rs`).

**Tests.** `tests/dense_pipeline.rs` and `tests/mixture_pipeline.rs` run every architecture of the
table over its made-up models (`synthetic::made_up`), each held to its CPU reference: a model is a
row there, never a test, and what is left out for one is left out by its shape. An architecture
without a made-up model fails. A case may change the description of its file, so that a part is
tested before a file has it (an attention without a gate and without norms of its heads): it is
held to the reference that reads the description (`dense/reference.rs`). How far a model's logits may
be off is a number of its case (`Case::logits_within`).

### Mixture

The mixture pipeline reads the same description: `Mixture<B>`, `Session`, the placement, the plan and
the parts know no architecture. `mixture::describe` gives a file's row in the table and its shape,
and refuses by name what the pipeline does not run (`Shape::check_mixture`). The tiers, the feed,
the misses on the CPU, the usage profile, pruning, roles on several devices, passes layer by layer
and lent VRAM are the pipeline's. Flash-Next and Qwen4-35B-A3B are two files of one architecture.

- **The experts.** Every matrix of the routed experts is an `ExpertStack`, which knows where it lies
  in the file (`ExpertStack::place`). The store's map of the file is made of these places, for the
  model's layers and the MTP block's alike, so no name of a tensor is searched for.
- **The MTP block** is `DraftBlock::Streams`, read from the table when the model is to draft
  (`Architecture::block_of`; `architectures::carries_block` says whether a model file has one). A
  part of one layer runs it, whose shape is `Shape::draft_block` with the experts of the block's own
  tensors (`mtp::block_shape`), as the store's layer has them. Their sizes may differ from the
  model's; their number may not: the store holds one number of experts for all its layers and
  refuses another (`StorePlan`).
- **The memory accounts**, the fingerprint of cached state and the key of the usage profile begin
  with the name of the row.

### How a mixture is added

1. A module for the architecture: its configuration, read strictly from the file's keys; its tensors
   with the checks of their shapes; a CPU reference; made-up models (`synthetic::made_up`). `Shape`
   and `Tensors` are filled from the first two (`qwen4exp::Config::shape`, `From<Weights>`).
2. A row in `ARCHITECTURES`, with the MTP block as a file of its own holds it, where there is one.
3. For every part no model has had: a new kind or a new optional role in the description, its
   operations in the pipeline or in `blocks/`, and its kernels. The line of `Shape::check_mixture`
   that refused it goes with that commit. A field says only what a tensor cannot say.
4. `tests/mixture_pipeline.rs` runs the made-up models without a line for them.

What the pipeline still takes for granted, beside the lines of `check_mixture`, and where the parts
of the two mixtures that come next go (their own parts are in
[studies/deepseek-v41-flash.md](../studies/deepseek-v41-flash.md) and
[studies/mistral-5-nano.md](../studies/mistral-5-nano.md)):

| Part | Needed by | In the description | What assumes Qwen4's today |
| --- | --- | --- | --- |
| Layers with a dense part or none | Mistral | `FeedForward`, `FeedForwardTensors`: `Dense` is there, a kind for none is new | A layer of the store is a layer of the model: `Layout` (`mixture/feed.rs`), `Routing`, the usage profile's key, the passes, `part/predict.rs` |
| Another router, clamps, experts without a gate, a latent input | both | `Experts` of each layer: score, scale, clamps of the routed and the shared experts, activation; `ExpertTensors`: the router's bias (DeepSeek has a second one for image cells), `gate` as an `Option`, the projections | The kernels on CUDA, Vulkan and the CPU; the store's three matrices a slot; one read of the residual for the router, the experts and the shared expert (`mixture/part.rs`) |
| A shared expert without a scalar gate | both | `SharedTensors::scale` as an `Option` | `Part::moe` and the exchange with a worker |
| A dense part and a shared expert of two matrices, without a gate | Mistral | `FfnTensors::gate` as an `Option`, the activation beside the width in `FeedForward::Dense` and `Experts` | The shared expert's products in `Part::moe`, and the dense pipeline's part, which reads the same `FfnTensors` |
| Another stream mixer | both | A kind beside `Shape::mixer_rank`; `StreamMixerTensors` becomes an enum | `LayerW::mixers`, `Part::read`, the write per stream (`take_write`), the read time that names the mixer of two devices |
| Sliding windows beside an indexer | DeepSeek | `Shape::windows`, `Indexer`: there | The mixture's K/V group keeps no rings, and a ring refuses an indexer |
| One stored vector for K and V, layers that read another layer's, a low-rank query, sinks, a grouped output | DeepSeek | The store of an attention layer, new in `LayerKind::Attention`: its source and ratio; a second form of `AttentionTensors` | Each attention layer owns its K, V and keys (`Layers::of` in `part/frame.rs`) |
| Several n-gram layers with a token map, without a convolution | DeepSeek | `Lookup::layer` becomes a list, the map an `Option`; a second form of `LookupTensors` | One gather a step (`mixture/ngram.rs`), one layer's history in the frame |
| Scores of single cells | Mistral | `Indexer` with a block of one and its score; in `IndexerTensors` new roles for the weight of each query head (`indexer.proj`) and for the biases of both norms | `blocks/indexer.rs` and its kernels, which take the heads alike and norms of a weight alone |
| Delta product | Mistral | New fields of `Recurrent`, roles for q, k and v apart | `RecurrentW`, `blocks/recurrent.rs` |
| DSpark | DeepSeek | A drafter of its own kind, its layers in the description's terms | The store's layers have one number of experts, the block's too; the picks a token takes are the model's (`mtp::block_shape`) |

The first four rows are designed in [`expert-kinds.md`](expert-kinds.md).

A split of the devices over every layer needs the fused read of the low-rank stream mixer
(`placement::reads_fused`). A mixture with another mixer splits by layers until its exchange is
written.

### Where things went

The mixture read `qwen4exp`'s own `Config` and `Weights` until 2026-12-25. For a branch made before
that:

| Before | Now |
| --- | --- |
| `dense/shape.rs`, `dense/tensors.rs`; `dense::Shape`, `dense::Tensors` and its parts | `pipeline/shape.rs`, `pipeline/tensors.rs`; `pipeline::Shape`, `pipeline::Tensors` |
| `qwen4exp::device::*` | `mixture::*` |
| `Qwen4Exp<B>`, `Model::config()`; `Qwen4ExpDevice<B>` | `Mixture<B>`, `shape()`; `MixtureDevice<B>` |
| `qwen4exp/arch.rs` | `mixture/part/core.rs` |
| `load/qwen4exp.rs`, `load/qwen4exp/` in the server | `load/mixture.rs`, `load/mixture/` |
| `Config`, `Config::from_gguf` in the mixture | `Shape`, `mixture::describe` |
| `c.n_layer`, `c.indexer`, `c.ngram`, `c.recurrent.head_dim` | `c.n_layer()`, `mixture::indexer_of(c)`, `c.lookup`, `c.recurrent.head_k_dim` and `head_v_dim` (equal in a mixture) |
| `Weights`, `Layer::moe()`, `Moe`, `Mixer`, `StreamMixer` in the mixture | `Tensors`, `LayerTensors::ffn.experts()`, `ExpertTensors`, `MixerTensors`, `StreamMixerTensors` |
| `config::Ngram`, `NGRAM_TABLE`, `pieces::ngram_rows` | `shape::Lookup`, `Lookup::TABLE`, `Lookup::rows_of` |
| `MtpWeights` in the mixture; `in_model_file`, `dense_file_bytes`, `expert_places` | `StreamsBlockTensors`; `architectures::carries_block`, `block_bytes_but_experts`, `ExpertStack::place` |
| `mtp_config` | `Shape::draft_block` |
| `Config::mixture_only`, `Error::Dense` | `Shape::check_mixture`, `NotMixture` |
| `Weights::dense_tensors`, `Error::NotDense` of `qwen4exp` | `Tensors::from(weights)`, `Shape::check_dense` |
| `ExpertMap::insert_first` | `ExpertMap::of_spans` |

The files that moved did so in commits of their own, so git follows them. `qwen4exp::Config`,
`Weights` and `MtpWeights` stay: they read the file for the description and for the CPU reference.

### Tokenizer and chat template

Neither belongs to an architecture: both are read off the file, in `ares-tokenizer`.

**A pre-tokenizer is a record of rules** (`Rules` in `crates/tokenizer/src/pretok.rs`), and the
table `PRE_TOKENIZERS` gives the record for a name (`tokenizer.ggml.pre`). One scanner runs them
all. A model whose words follow the rules there needs one row. A name the table does not have is
refused with the names it has.

| Rule | Values |
| --- | --- |
| `letters` | letters and marks together (Qwen); split where a capital follows a lowercase letter (Muse Glimmer, Mistral) |
| `digits` | one by one; three from the left; groups of three from the right (Mistral) |
| `contractions` | a word of their own; part of the word in front; nothing special |
| `slashes` | whether punctuation takes the `/` behind it |
| `whole_words` | whether a word that is a token is that token, whatever the merges would build |
| `ends_of_turn` | the texts of the tokens that end a turn, also where the file does not name them |

Rows are held to llama.cpp: the golden ids of the corpus, and millions of texts through
`examples/fuzz.rs`.

**A chat template** is a Jinja program that MiniJinja parses and runs. Between the two,
`crates/tokenizer/src/jinja/translate.rs` walks the syntax tree once. It refuses what is outside the
dialect, by name and line. It gives the operators and slices llama.cpp's meaning, by making them
filters of this crate.

**A template comes with a file nobody vouches for**, so a rendering has a budget
(`jinja/budget.rs`): 512 MiB of text, lists and mappings, and 500 million steps. A loop pays for its
items times the size of its body, a macro for its body at each call, and every operation for what it
makes and reads: also comparisons, keys, places in a text and lists written out, which MiniJinja does
by itself. What is paid for is not given back. A rendering past the budget ends with an error. In
the worst of some 80 hostile templates that took 12 seconds, and the process grew by 860 MiB. Values nest at most 200 deep, because a deeper one overflows the stack when it is
dropped: every list and mapping of a rendering knows its depth (`jinja/list.rs`), so none that is
deeper is made. The cases are in the test `a_hostile_template_ends_with_an_error`; a new filter needs
its own there.

How far the dialect reaches is a list, not a claim: `crates/tokenizer/tests/collection.rs` runs
llama.cpp's collection of templates and names those that do not load and the prompts that differ,
each with the reason. A template that asks `strftime_now is defined` goes without the date, as
Muse Glimmer's does: a date in the prompt ends the prompt cache's use of it every midnight. One that
calls `strftime_now` without asking gets it, in UTC.

## Qwen4 dense

Qwen4-27B (announced, not released) is a dense model of Qwen4-35B-A3B's architecture: Gated
DeltaNet, QSA, a residual of several streams with a stream mixer before each half and the head,
an MTP block, a dense SwiGLU in place of the experts, most likely no n-gram table. llama.cpp
converts it to the same GGUF architecture, `qwen4exp`, with `feed_forward_length` and
`blk.N.ffn_{gate,up,down}` in place of the expert tensors. What is known and what is a guess:
[studies/qwen4-dense.md](../studies/qwen4-dense.md).

**One architecture, two pipelines, shared blocks.** `qwen4exp` stays one architecture (its
configuration, tensors, reference and made-up models). A file whose layers have experts runs in
the mixture pipeline, one without in the dense pipeline. What it computes outside the
feed-forward is written once for both pipelines, made of blocks neither owns: the gated delta rule
with the sigmoid output gate, QSA's indexer (`blocks/indexer.rs`), the stream mixer
(`blocks/mixer.rs`), the n-gram table if a dense file ever has one, and MTP through the shared
driver. The feed-forward half is the pipeline's.

**K and V placement is a property of the attention kind.** QSA reads a bounded number of cells
a row, so its far pages can lie in RAM. The attention kind and the metadata decide it through one
placement rule, which both pipelines call with what competes for their VRAM. There is no second
policy keyed on the pipeline. Whether a dense model's near pages are the first or the newest is
measured, not assumed.

**Test models** (`ares_model::synthetic`; the suites run those of `made_up`): `qwen35` (the dense `qwen35` model, byte-level
vocabulary with Qwen3.5's template, `Shape::served` for the numerical tests and the self-check,
`Shape::served_printable` for the server suites, and `Synthetic::draft_bytes` for a standalone
`qwen35-mtp` file), `qwen3vl` (the `clip` projector), and `qwen4exp`: T1 (`small_dense`, also at the kernels' sizes); T2
(`dense_35b`, the 35B's widths with a dense feed-forward); T3 (`dense_h`, shape H). A file of a
real model's size is written a piece at a time (`Synthetic::write_streamed`;
`q4synth OUT dense-35b|dense-h TYPE`). `examples/synthetic` writes the `qwen35` and `qwen3vl`
files (`f32`, `q8_0`, `qwen35-bytes`, `qwen35-served`, `qwen35-mtp`, `qwen3vl`). llama.cpp's
build of #33626 reads the small dense Qwen4 (`tests/qwen4_dense.rs`).

## The steps

### The pipelines

| Step | What | State |
| --- | --- | --- |
| 1 | This design | Done |
| 2 | The dense pipeline's module: `qwen35/device` moved to `dense/` | Done |
| 3 | The dense part in pieces: profile, scratch, products, the layer graph in files of their own | Done |
| 4 | `Shape` (then in `dense/`), filled by `Config::shape`; placement, plan, pages, checkpoints, scratch, part, MTP, DFlash and harness read it | Done |
| 5 | `Tensors` (then in `dense/`) by role in place of `qwen35::Weights` (file names, shape checks and the reference stay there). A GPU test hashes every device's arena for each placement and layout; the digests are those before | Done |
| 6 | A builder per architecture (a trait of hooks; gone since the pipeline reads the description alone, steps 1 to 3 of [studies/general-pipelines.md](../studies/general-pipelines.md)); the norm and the matrices that read a half's input are one list (`Part::readers`). Same launches, same order; the 27B's decode 23.635 against 23.637 ms | Done |
| 7 | The backend interface's cleanup (#47, #48) | Done: one timing loop (`ares_core::timing::fastest`), the backends' shared test code (`ares-testing`). Left: the names of the decoders and of `q4`, the large files split, the Vulkan delta-rule shape sweep (24 shaders), which needs timings on AMD and Intel |
| 8 | What is twice outside the mixture (#50) | Done: `StepRecord::tokens_offset`, `Drafter::pass_layers` in stages |
| 9 | The shared frame, `pipeline/` | Done: `Profile`, `Meeting` and `Tally`, the weight arena, the `Model` half, the start of a step (the mixture's MTP block follows after the tables, as the dense one does), DFlash's hooks, one route rule between devices (`Route::between`, with the mixture's mailbox where there is no peer access) |
| 10 | The mixture pipeline's module (`mixture/`), its tensors by role and its builder | Done: the halves' weights are one table (`RecurrentW`, `AttentionW` with `IndexerW`, `MixerW`, `StreamMixerW`); `pipeline/halves.rs` writes the recurrent and attention halves once; `mixture/part/core.rs` runs them for the mixture's part. Since 2026-12-25 the mixture reads the shared description (step 4 of [studies/general-pipelines.md](../studies/general-pipelines.md)); a host test holds its plans, arenas and expert maps to numbers taken before (`tests/golden/mixture-plans.txt`). Left (#50): Flash-Next's embedding staging, written twice (the part's in `mixture/part.rs`, and `pass_embed` with `staging_host` in `mixture/part/pass.rs`); the large functions `enqueue_pass` (`mixture/runtime/pass.rs`, about 260 lines), `Part::assemble` (`mixture/part.rs`, about 245) and `qwen4exp::Config::from_gguf` (about 229); the names `Spread::Layer` (`dense/runtime.rs`) against `Spread::Layers` (`mixture/options.rs`), `MtpBytes` against `MtpReport`, and the two session `Rows` |
| 11 | The mixture on `ares-gpu` | Done: the kernel traits (`ExpertKernels`, `ExpertRowKernels`, `MixerKernels`, `ExchangeKernels`, `IndexerKernels`, `NgramKernels`; `tests/mixture_traits.rs`), and `mixture/` generic over `B: MixtureGpu`, running on CUDA and on Vulkan ([Vulkan](vulkan.md)). Left on Vulkan: the host gate on unified memory (#214), many-row expert kernels, the exchange on every layer (#42) |
| 12 | What one pipeline has, the other gets | Done: K and V beyond VRAM for the dense pipeline (Q9); step recording, a mixture's decode layers as CUDA graphs (#219). Left: measured layouts for the mixture (#57), the mixture's MTP block, passes and tensor split as graphs; the far copies (#318) and a far stage for prompts on the dense pipeline (Q9); the tensor split for the mixture's dense parts if a measurement says it pays |
| 13 | The runtime's cleanup (#49) | Done: transit sizing in the store (`StoreConfig::plan_transit`), one running `Mean` (`expert_store/mean.rs`: a plain average of its first ten samples, then each sample weighs a tenth) for every time the store follows, the store as one pool for several models (`expert_store/pool.rs`), the conductor's `step` in parts, and `write_record` in parts (`write_head`, `write_prompt`, `write_window`, `write_picks`, `write_pages`, `write_row_notes`, `conductor/step_record.rs`): the conductor writes a record into a buffer of its own (`Conductor::record`) and copies what it wrote into the executor's, so the parts borrow the conductor beside the writer. The runtime's tests write the same records, byte for byte, before and after, where a test writes the same ones from run to run (`ARES_TEST_RECORDS`, `tools/compare-records.py`) |
| 14 | The server's load | Done: a load planned against what the loaded models hold (#120: `VramWatch::make_room`, `DeviceRegion::within`, `Machine::set_cap`), two mixtures in one process sharing the pool (`real_two_mixtures.rs`), the rule across models by value per byte (#211), one skeleton of phases for both loads (`load/phases.rs`: plan, devices, budget, start, warm-up, prices, log, a line in the log as each begins and as it ends; each pipeline fills them in, `Pipeline` and `Placed`) |
| 15 | One placement by value per byte (#211) | Done: `ares_runtime::worth` prices what a byte of each place spares a step; the load picks the near pages against the coldest slots of each layer and logs why; the store moves VRAM slots between layers by it, plans the RAM tier, and says what its RAM slots spare, against which the prompt cache weighs its conversations (`cache/weigh.rs`, #501); the pool divides across models by it. Left (#211): near pages per layer, the indexer's locality measured while running, near pages that move at run time, the store planned from the usage profile at open, K and V on the SSD (#210) |

<details>
<summary>Step 15: what "value per byte" weighs</summary>

An expert's value is its picks times the cost of the tier below. A page of K and V in VRAM is
worth the cells a row reads of it; a conversation of the prompt cache what its next turn would read
again, times how likely it is.
The experts a layer picks a step are measured, so steps of several rows count. Without a usage
profile the earlier rules hold. The far pool's slots are `page - near`, fixed at load, and the
kernels take one far bit per page for all layers. The store opens with an even split
(`StorePlan::new(.., None)` in `parts.rs`) and the rebalance moves it to the profile's while the
model runs. In the dense pipeline nothing bids for VRAM beside a dense Qwen4's near pages
(`load/dense.rs`, `context_in_ram`, gives `worth::near_pages` an empty curve of slots): they take
what the weights, the step and the indexer's keys of the context leave, its far pages lie in RAM
as the mixture's, and the prompt cache comes behind them. The RAM its K and V may take is the
free RAM less the token embedding table where the host stages its rows and the image tower's
weights in RAM (`Estimate::pinned_table`), as the runtime books them. A named context whose keys
pass a device's largest buffer is refused by that buffer, also beside other models (#257).

</details>

### Qwen4 dense

| Step | What | State |
| --- | --- | --- |
| Q1 | This section and the study of the model | Done |
| Q2 | `ares-gpu` traits for the indexer, the stream mixer and the n-gram block, with `ares-cuda`'s names | Done (`IndexerKernels`, `NgramKernels`, `MixerKernels`; both backends; `q4_traits` holds them to each other) |
| Q3 | The made-up models T1, T2, T3 | Done |
| Q4 | `Shape` with the streams, the mixer's rank, attention with an indexer, a feed-forward width per layer, and the bytes that follow | Done (`Shape::n_stream`, `mixer_rank`, `ff`, `pipeline::shape::Indexer`). The 27B's pages, slots, checkpoints and partial states are pinned by a host test |
| Q5 | `qwen4exp`'s configuration with a feed-forward kind per layer; the reference's dense feed-forward | Done (`Config::feed_forward`, `FeedForward`, `weights::FeedForwardWeights`, `Layer::moe()`). The mixture refuses a dense file by name |
| Q6 | The indexer and the stream mixer's read as blocks | Done (`blocks::indexer::Indexer`, `blocks::mixer::Mixer`). The pending write (`Pending`, `take_write`) and the peer's push stay the mixture's |
| Q7 | A dense Qwen4 on the dense pipeline | Done: on one device, split by layers and (since Q10) by tensors; selection past the dense limit (`dense/part/index.rs`); the MTP block drafts (`dense/part/block.rs`). Refused by name: DFlash, `ple.*` tensors, a layer with experts or the n-gram block |
| Q8 | The server sends a `qwen4exp` file without experts to the dense load (`load::pipeline_of`) | Done: one dense load for every dense architecture, the self-check's roles, `ares setup`'s rule, its whole context, MTP drafts (`real_qwen4_dense.rs`). Images since #321 (`qwen4_dense.rs`, a made-up tower's rows at their rotary positions against the reference; a real dense Qwen4 with its projector is not run yet). K and V in `--ram` since Q9 |
| Q9 | K and V in RAM for the dense pipeline | Done: the far pools of `blocks/far.rs` on the dense parts and the MTP block (`Part::open_far`, `Options::near_pages`), driven for both pipelines by `FarPools` (`blocks/far/pools.rs`) through `Model::before_step` and `Model::make_room`; the prompt cache ranks the far pages (`Model::far_pages`); the near pages by `worth::near_pages` with the dense pipeline's input; the context from `--ram` (`load/dense.rs`, `context_in_ram`), as the mixture's. Tests: `qwen4_dense.rs` (the same picks bit for bit on every placement and on Vulkan), `qwen4_dense_mtp.rs` (the same answer through the runtime, the prompt cache and the block's drafts). A group with far pages keeps a table of its own, which names them by their far slots. Left: the far copies of #318 (a dense step reads far cells over the link), a far stage for prompts (the mixture's `far_stage`), a run on a real dense Qwen4 (none is out) |
| Q10 | The tensor split of a dense Qwen4 | Done: the stream mixers whole and the indexer on every device, one KV-head cut for all attention blocks; measured against the split by layers on T3 (decode 18 % faster, prompts 1.4 to 1.5 times slower), so `Shape::splits_by_tensor` is false for several streams and the load takes the tensor split only when asked. Left: the mixers cut by rank, the indexer once, a measurement at load that chooses |

<details>
<summary>How the dense pipeline runs a dense Qwen4 (Q7, Q10)</summary>

- **Streams.** `dense/part/streams.rs` keeps the residual in two buffers, the pending write and
  fused reads in pieces of eight rows. A device without the fused read (Vulkan) reads the
  streams through the chain of separate kernels with exact products
  (`ares_gpu::Kernels::matvec_exact`).
- **Past the dense limit.** The load lays out the indexer's weights (its two products read the
  attention's normed input). The pooled keys lie in the engine's pages behind each block's K and
  V, so they go wherever the page goes; the carry lies in the sequence's slot, so in its
  checkpoints; a window's raw keys wait in a kept buffer until the commit. A group with a row past
  the limit reads device-made lists (`ares_gpu::Plan::listed` over
  `blocks::indexer::listed_rows`, the same rows the mixture builds). The indexer's kernels take
  any width (#254).
- **The MTP block** is `pipeline::DraftBlock::Streams`: its input's projections, an attention
  layer of the model's kind with its indexer and a dense feed-forward, its final mixer. The part
  that holds the head opens it as a part of one layer beside it. Its cells and pooled keys lie
  in the model's pages; its indexer's carry in its slots, saved and put back around a chain's
  provisional links; its plans in a ring. The tap is the residual's streams after the last layer
  (`Part::mtp_after`).
- **The tensor split.** A merge sums the devices' partials of a half alone, and every device
  writes the sum into its streams with the inject of that half's read
  (`Part::streams_from_merged`). Every device holds every stream mixer whole and reads every
  half, even one it holds no heads or units of (`no_share`), so all streams take the same
  writes. Every device that holds heads of an attention layer holds its whole indexer. A KV
  group's output columns are whole blocks of 256 (`per_kv * head_dim`). Device-made lists take
  one number of KV heads a device, so with an indexer the heads are cut once and every attention
  block takes that cut (`placement.rs` `tensor_cut`). On T2's shape the whole mixers cost 0.67
  GiB on every device, the indexer on both 7 MiB of weights and 16 KiB a page and attention
  layer; on T3's 3.25 GiB and 0.71 GiB, and the tensor split decodes in 42.7 ms a token where
  its reads take about 27 (the rest is its 128 merges and their waits), against 50.8 ms by
  layers ([experiments/pipelines.md](../experiments/pipelines.md)).
- **Tests.** T1 at the kernels' sizes against the reference within 1.0e-3 (K/V `f16`) and 4.2e-3
  (`q8`), in steps of 1 to 12 rows and through a window, on CUDA and Vulkan; past the limit
  (`the_dense_pipeline_selects_past_its_dense_limit_as_the_reference`, 515 cells) every pick the
  reference's best or within 0.02 of its RMS. T2 on CUDA within 3.9e-5 (`ARES_TEST_QWEN4_T2`).
  Through the executor, every pick within 0.003 of the RMS on every placement, with and without
  peer access. The MTP block drafts the reference's chains (`tests/qwen4_dense_mtp.rs`,
  `Dense::take_mtp_chains`).

</details>

## The backends

`ares-gpu` is the one interface both pipelines call, on both backends.

- Every kernel family a pipeline calls has a trait there, with `ares-cuda`'s names. On Vulkan,
  what is not built is an error that names it (#42, #214).
- What a backend cannot do is a capability the pipeline asks for, not a type test.
  `Gpu::cuda_stream` serves that today for CUDA graphs; it is to become `StepRecording` (CUDA
  graphs; reused command buffers on Vulkan). The image tower is written once over the backend
  (`TowerKernels`, `Kernels::matmul_input_multiple`, #450); the one thing the backends differ in
  there, the padding of `ffn_down`, is the tower plan's `Layout`.
- The plain data both backends share (shapes, formats, the step record) is to move out of
  `ares-cuda` into a crate without a backend (#42), so the Vulkan side stops converting twins.

## What is not decided

- Whether the mixture's dense parts take the dense pipeline's tensor split or keep their roles
  (step 12 measures it).
- How the tensor split cuts Qwen4's stream mixers and indexer (Q10). Both are whole on every
  device today. On T3 the rank cut would save each device its other share of 3.25 GiB a token
  for two syncs more a mixer (256 a token, about even in decode, and VRAM freed), the indexer
  once 0.71 GiB a token on the other device for one sync an attention layer
  ([experiments/pipelines.md](../experiments/pipelines.md)). Neither touches the merges, which
  cost the tensor split more (16 of its 42.7 ms a token). Which split a load takes follows
  from the shape today (`Shape::splits_by_tensor`, by the T3 measurement), not from a measurement at
  load.
- The mixture's tensor split over N devices (the owner: every split on as many cards as a
  machine has). Built: one mixer and N-1 workers. The mixer takes its read speed's share of a
  recurrent layer's key heads and the workers the rest by theirs (`placement::worker_shares`).
  Experts are owned by a device index (`Placement::owners`, the mixer's `peer_owners`), dealt by
  room or by a recorded routing. Who gets which list and region comes from one place
  (`mixture/part/regions.rs`, host-tested for three and four devices). Each worker exchanges
  with the mixer on the route of their pair (`TensorPlan::routes`). The roles trial times every
  device's roles, and asked for (`Spread::Trial`) the split by layers beside them; the load keeps
  what it finds faster ([Devices](devices.md#several-devices)). Three or more devices take the
  split by layers unless asked: the trial favours every layer (below), and it has not run on
  three cards. Open:
  - N=3 on every layer on a machine with three cards. Two parts of one card cannot share every
    layer (each waits for the other's kernels), so three devices on two cards run by layers;
    every layer over three is tested on the host and in the kernels that take three peers on one
    card.
  - The default of two cards. On the two cards here the split by layers decodes 12 to 26 %
    faster than every layer and reads an agent's next turn twice as fast; only a 121K prompt is
    6 % slower ([experiments/two-cards.md](../experiments/two-cards.md)). The trial cannot see it:
    its decode step on every layer is 40 % below a session's (no expert store, no graphs), so
    timing the split by layers beside two devices kept every layer and stays out. Two cards
    share every layer by default until the trial measures what a session runs; then the trial
    with the split by layers can become the default of three or more too, after a run on three
    cards.

The dense pipeline's splits and the mixture's split by layers take N devices already.
