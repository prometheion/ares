# Two pipelines

The owner's design (2026-12-06): Ares has two pipelines, a **dense pipeline** and a
**mixture pipeline**, each for every model of its kind, on CUDA and on Vulkan. It is
llama.cpp's shape: one machinery of steps that every model shares, and a small builder per
architecture. A model adds only what its architecture needs: its layer graph, its tensors,
its tokenizer and its chat template. Everything else belongs to a pipeline and is decided by
the file's metadata and the devices, never by the model's name:

- placement and tiers;
- K and V placement;
- the RAM books;
- drafting;
- the prompt cache;
- step recording (CUDA graphs, and what Vulkan gets for them);
- the backends.

This file maps where that code lived on main 48d5eb29, marks what is written twice,
what is pipeline logic inside a model and what is truly per architecture, and sets out the
target and the steps to it. Each step is one pull request that keeps every test green. The
dense side and the GPU interface come first; the mixture side waits until the work on
Qwen4-35B-A3B (`speed35`: K and V in RAM, MTP on mixtures, the tiers) is merged, because it
changes the same files.

## Today

`ares-model` holds two architectures on the devices, each with all of its own machinery:

- `qwen35/device/` (about 9 500 lines; `dense/` since step 2 below): the dense models, Qwen3.5-0.8B and Qwen3.8-27B. Generic
  over the backend (`B: ares_gpu::Gpu`), so it runs on CUDA and on one Vulkan device (the
  server refuses a split over several Vulkan devices for it by name).
- `qwen4exp/device/` (about 19 500 lines; `mixture/` since step 10 below): the mixtures, Qwen3.8-Flash-Next and
  Qwen4-35B-A3B. Generic over the backend since step 11 (`B: mixture::MixtureGpu`, an
  `ares_gpu::Gpu` with the few things the traits do not cover, `mixture/backend.rs`); it runs
  on CUDA, and on one Vulkan device or several split by layers, with its experts beyond VRAM
  handed over by a split of the step at each layer's experts (steps of up to eight rows, K and V
  beyond the near pages in page-locked RAM as on CUDA, the MTP block but no DFlash drafter; the
  server loads it there, [vulkan.md](vulkan.md)).

Beside them, what both already share:

- `blocks/`: the parts of a step that own state (the K/V group, the recurrent block, the slot
  arena with its checkpoints, token rows, the head view, the MTP driver, the step's inputs,
  the arena of weights, CUDA graphs in pieces, K and V beyond VRAM). See "The shared model
  layer" in [overview.md](overview.md).
- `files/`: the strict reader of metadata and the weight table.
- `chat::ModelText`: a model's name, tokenizer, chat options and projector.
- `dflash/`: the DFlash drafter, generic over the backend.
- `ares-gpu`: the backend interface (traits with `ares-cuda`'s methods; `Cuda` forwards,
  `Vulkan` converts the plain data). It covers the device layer and the weight, layer,
  attention, sampler, mesh and DFlash kernels, and since step 11's kernel half the mixture's:
  the experts (`ExpertKernels`, `ExpertRowKernels`), the stream mixer (`MixerKernels`), the
  exchange of the devices on every layer (`ExchangeKernels`), the indexer and the n-gram block.
  `mixture/` calls them through the traits (step 11's other half); what is left of `ares-cuda`
  there is plain data and CUDA's sizes (the frame's plan configuration).
- `ares-runtime`: the `Model` and `DeviceModel` traits, the conductor, the expert store and
  the RAM books (`PinnedRam`).

### The map

What each concern is today. **Twice**: the same logic written in both models. **Pipeline in a
model**: logic of a pipeline that lives inside one model and is named after it.
**Architecture**: what is truly the model's own.

| Concern | Dense (`qwen35/device`, now `dense/`) | Mixture (`qwen4exp/device`, now `mixture/`) | Kind |
| --- | --- | --- | --- |
| The `Model` impl: what the runtime is told (rows, drafters, prefix cache, durable, page layout, links), the state fingerprint, the reports | `runtime.rs` (`Dense<A>`; `qwen35::device::Qwen35` names `Dense<qwen35::Architecture>`) | `runtime.rs` (`Qwen4Exp`) | Twice. Only the fingerprint's tag and the facts it lists are the model's |
| `OpenError`, `PartReport`, `with_projector`, `with_chat_options`, `reports` | `runtime.rs` | `runtime.rs`, `open.rs` | Twice |
| The `DeviceModel` impl: the record read, commits, copies, drafts, the call into the part | `runtime.rs` (`DenseDevice<B, A>`) | `runtime/device.rs` (`Qwen4ExpDevice`) | The start of a step is one since step 9 (`pipeline/step.rs`: `settle` over each part's `Settle`: the commit of the step before, the pages freed, the tables, the MTP block's following, the prefix cache's copies, in that order); `StepInputs` and the drafter ids are `blocks/step.rs`'s; the mixture adds waits for experts and passes |
| Placement: which device holds what | `placement.rs`: single, tensor split by heads and FFN units, layer split by bytes | `placement.rs`: layers per device or every device on every layer (one mixer, its workers), with room left for expert slots | Pipeline in a model. The cuts by shares (`cuts`, `check_shares`, `fit_shares`) are generic |
| The estimate before a device is opened | `plan.rs` (`Estimate`, `Footprint`) | `runtime/plan.rs` (`step_rows_for`, `place_for`, `page_parts_for`) | Pipeline in a model |
| Weights on a device: the arena layout, `Mat`, `DeviceWeights`, gathered rows and columns | `load.rs` (`Layout`, `DeviceWeights<B>`) | `load.rs` (`Layout`, `DeviceWeights`) | One arena and `Mat` since step 9 (`pipeline/weights.rs`: `Arena::{push, floats, matrix, whole, rows, columns}`); each pipeline's `Layout` wraps it (the dense one with its chooser). Which tensor goes where is the architecture's |
| The layouts of the weights, measured at load | `choose.rs` (`Chooser`, `Layouts`, `Balance`) | none: every dense matrix in the file's layout | Pipeline in a model. The mixture lacks it |
| Parts that open together and wait for each other | `choose.rs` (`Balance`) | `runtime.rs`, `runtime/parts.rs` (`Meeting<T>`) | One since step 9: `pipeline/meeting.rs` (`Meeting<T>`, and `Tally<T>` on it, which `Balance` is) |
| The part: scratch, step loop, head | `part.rs` (2 744 lines) | `part.rs` (3 080 lines), `part/frame.rs` | Pipeline in a model, with the layer graph inside |
| The layer graph | `qwen35/arch.rs` (`qwen35::Architecture`: `recurrent`, `attend`, `ffn`) over `dense/arch.rs` (`DenseArchitecture`) and `dense/part/ops.rs`; the halves, `readers` and `enqueue_block` in `part/graph.rs` | `part.rs`: `enqueue_layer`, `recurrent`, `attend_rows`, `moe`, `ngram`; the stream mixer | Architecture |
| Splits across devices | `part/tensor.rs` (merges, wire, push or post), the layer split's groups and hand-overs in `part.rs` | the exchange of partials over `Ports` in `part.rs`, `roles.rs` (who computes what), `runtime/parts.rs` | Pipeline in a model, different per pipeline. One route rule since step 9 (`ares_cuda::Route::between`): peer writes with peer access, page-locked host memory without, in both (the mixture's mailbox and relay, `mixture/part/mailbox.rs`) |
| Profile of a step's kernels | `part/profile.rs` (6 phases) | `part.rs` (8 phases) | One since step 9: `pipeline/profile.rs` (`Profile<N>`, `Marks<B, N>`); the phases are each pipeline's table |
| K and V placement | `blocks/kv.rs`, all in VRAM | `blocks/kv.rs`, near pages in VRAM, far pages in RAM (`blocks/far.rs`), the indexer's keys | Shared block; the policy (near and far, by value per byte against the expert slots, #211) is the mixture's alone today |
| The RAM books | `Model::pinned_ram`: the embedding table, the text; checkpoints | the expert tier, far pages, the n-gram table, checkpoints (`runtime/parts.rs`, `feed.rs`) | Pipeline in a model |
| Drafting: MTP | `mtp.rs` (`Mtp`, `PartLayer` for `blocks/mtp.rs`) | `mtp.rs` (`MtpBlock`, `BlockLayer` for `blocks/mtp.rs`), `part/mtp.rs` | Shared driver, two adapters. The adapter is the architecture's layer; where the block lives and what it costs is the pipeline's |
| Drafting: DFlash | `part/dflash.rs` | `part/dflash.rs` | The hooks are one since step 9 (`pipeline/dflash.rs`: `Hooks`, begin, tap, inject, no pass, the pass's two halves); each part says where its residual is, how a token's row is decoded and its draft head |
| The prompt cache: checkpoints, page copies, transfers | `part/resume.rs` | `resume.rs`, `part/resume.rs` | Shared block (`blocks/slots.rs`), two adapters (`Copies`) |
| Step recording | `blocks/graphs.rs` in `Part::enqueue_blocks` | none | Pipeline in a model. The mixture lacks it |
| How far a long step has got (#86): the share the conductor reads about once a second (`StepContext::share`) | `part/progress.rs`: the part that holds the output head records an event behind each block of a prompt step that launches block by block (more than 16 rows; under a layer split behind each block of each group, under a tensor split on every part, the most of them counting), and its wait (`DeviceModel::wait_sharing`) goes through them | `runtime/pass.rs`: a pass raises the share as it goes through the micro-batches of its layers; a step wider than the decode kernels that is not a pass (on lent VRAM or not) raises it as the host goes through its layers (`runtime/device.rs`: the host is through a layer once the device has routed it and its experts are brought, so no events are needed) | Twice, over the runtime's one share and `share_of` |
| The backend | generic over `B: Gpu` | generic over `B: MixtureGpu` (`ares-gpu`'s traits and `mixture/backend.rs`), monomorphized | Both on `ares-gpu`; the mixture on Vulkan runs on one device or several split by layers (no tensor split), its misses handed over by a split of the step |
| Sessions for tests and tools | `session.rs`, `harness.rs` | `session.rs` | Twice in part; a harness per pipeline is right |
| Configuration and tensors from the file | `config.rs`, `weights.rs` | `config.rs`, `weights.rs` | Architecture |
| The CPU reference | `reference/` | `reference/` | Architecture (shared pieces in `crate::reference`) |
| The server's load | `server/src/load/dense.rs` | `server/src/load/qwen4exp.rs` | Twice in its phases (refusals, devices, split, context, log, build, start); the decisions are the pipeline's |

What the table says:

1. **A model today is a pipeline.** `Qwen35` is the dense pipeline and `Qwen4Exp` the mixture
   pipeline; each has its architecture's graph inside. A second dense architecture would copy
   `qwen35/device` whole.
2. **The shared blocks work.** K and V, the recurrent state, checkpoints, rows, the MTP driver
   and the step's inputs are one code already. What is left twice is the frame around them:
   the `Model` and `DeviceModel` impls, the weight arena's layout, the profile, the
   rendezvous, DFlash's hooks, the reports.
3. **Each pipeline has something the other lacks.** The dense has measured layouts and CUDA
   graphs; the mixture has K and V beyond VRAM, the expert tiers, passes layer by layer and
   lent VRAM. Where a feature is not about experts, it belongs to both.

## The target

### Crates and modules

```
ares-gpu            the backend interface: every kernel family both pipelines call,
                    and capabilities (step recording, peer memory) a backend may lack
ares-model
  files/            metadata and tensors from the file (as today)
  blocks/           the parts of a step that own state (as today)
  pipeline/         what both pipelines share around the blocks:
    profile.rs        one Marks and Profile, with the phases as the pipeline's table
    meeting.rs        one rendezvous of parts that open together (Meeting, and Balance on it)
    layouts.rs        the layouts of weights measured at load (today's choose.rs)
    weights.rs        the arena layout of a device's weights (Layout, Mat, DeviceWeights)
    model.rs          the half of a Model impl both share: text, reports, fingerprint,
                      prefix cache, drafters, the record's first half (StepInputs, commits,
                      copies), the DFlash hooks
  dense/            the dense pipeline
    shape.rs          the table a dense architecture fills (below)
    placement.rs      single, tensor split, layer split
    plan.rs           the estimate before a device is opened
    part.rs           one device's part: scratch, groups, merges, head, graphs
    part/tensor.rs    the tensor split's merges
    model.rs          Dense<A>: Model, and its DeviceModel
    session.rs        Harness and Session
  mixture/          the mixture pipeline
    placement.rs      layers per device, both on every layer, expert slots
    plan.rs           step rows, page parts
    tiers/            feed, misses, board, usage, prune, roles, flow
    part.rs, pass.rs  one device's part, passes layer by layer, lent VRAM
    model.rs          Mixture<A>: Model, and its DeviceModel
    session.rs
  qwen35/           config, weights, reference, and the dense builder (arch.rs)
  qwen4exp/         config, weights, reference, and the mixture builder (arch.rs)
  qwen3vl/, dflash/ as today
```

The public names stay where callers find them while the steps run (`qwen35::device::*`
re-exports the dense pipeline's), so the server and the tests change only when a step needs
them to.

### What a dense architecture provides

A **table and a builder**, as llama.cpp's `llm_build_*` functions are builders over shared
operations.

- **The shape** (`dense::Shape`, filled from the file's configuration): the width, the
  vocabulary, the context, the norm's epsilon, the rotary parameters, and per layer its
  kind: a recurrent layer (the delta rule's shape), an attention layer (heads, K/V heads,
  head size, and the indexer of sparse attention where it has one), or neither; its
  feed-forward width; the streams of the residual and the rank of their mixer; the MTP layers.
  The placement, the estimate, the page bytes, the checkpoint bytes and the scratch read only
  this (since step 4). Every dense file Ares runs today has one stream, no indexer and one
  feed-forward width for all layers (Q4 below gave the table the rest).
- **The tensors of a layer by role** (`dense::Tensors` and its `LayerTensors`: the norms, the
  mixer's products, the FFN's products, the head, the MTP layer; since step 5). How a role is cut under a tensor
  split (rows by heads, columns, whole) is the pipeline's, from the role's kind.
- **The layer graph** (`DenseArchitecture`, `dense/arch.rs`, since step 6). A layer is two
  halves, its mixer and its feed-forward part; for each half the pipeline asks the
  architecture, in this order:
  - `read_half`: the half's input from the residual stream, prepared for its products. By
    default the RMS norm with the half's weight, which a tensor split's merge has made already;
  - `enqueue_half`: what the half computes from that input into the part's partial rows, from
    the operations the part offers (`dense/part/ops.rs` and `products.rs`): the product of a
    matrix, the preparation of rows for products, the gated norm, SwiGLU, the attention's
    preparation, the K/V group's append and attend, the recurrent block's inputs and window, and
    a mark for the profile;
  - `write_half`: the half's result into the residual stream. By default the sum; under a
    tensor split the pipeline's merges write it;

  and before the head `read_head`, by default the gather of the wanted rows with the output
  norm. The pipeline hands a half over as a `LayerHalf` (recurrent, attention, or
  feed-forward), from the device's weights, which follow the shape table: the kinds of layer
  come from the shape, never from the model's name. A half the device holds nothing of is a
  partial result of zero, the pipeline's. The merges, the groups, the splits, the graphs of
  steps and the head's products stay in the pipeline. A layer kind the pipeline does not know
  is a new kind of `LayerHalf` and new operations there, not code in the model.
- **How its file is read**: `DenseArchitecture::config`, `shape`, `tensors` and `mtp_file`, with
  the architecture's own `Config` and `Error`. `Dense<A>` (the `Model`), `Estimate<'_, A>`,
  `Part<B, A>`, `Harness<B, A>` and `Session<A>` are generic over the architecture and
  monomorphized; `qwen35::device` names them with `qwen35`'s filled in (`Qwen35`, `Part`,
  `Harness`, `Estimate`, `Session`), so the server and the tests did not change.
- **Its name for the state fingerprint** (`DenseArchitecture::NAME`: `qwen35 state 1` as
  before), its tokenizer and template (already `chat::ModelText`), and its CPU reference for
  the tests.

Qwen3.5 and Qwen3.8 dense fill all of this: `qwen35/arch.rs` (`qwen35::Architecture`) holds
what `dense/part/graph.rs` held in `recurrent`, `attend` and `ffn`, and takes the defaults
for the read and write of a half and the head. How `dense/load.rs` lays out a layer (`block`
and `mtp`) is the pipeline's since step 5: it reads the roles, and the architecture fills them.
What is still `qwen35`'s inside the pipeline: the MTP layer's adapter (`dense/mtp.rs`
`PartLayer`), whose attention is the gated attention; it moves behind the trait with the first
architecture whose MTP layer differs ("Qwen4 dense" below).

### What a mixture architecture provides

The same, with what a mixture adds: the routed experts by layer (their tensors, the router,
the shared expert), the n-gram table where there is one, the stream mixer where there is
one, the indexer of sparse attention. The tiers, the feed, the misses on the CPU, the usage
profile, pruning, roles on two devices, passes layer by layer and lent VRAM are the
pipeline's, decided by the file and the devices. Flash-Next and Qwen4-35B-A3B are two files
of one architecture today; a third mixture (another router, no n-gram table, no stream
mixer) must need only a builder.

### The backends

`ares-gpu` is the one interface both pipelines call, on both backends. The rules:

- Every kernel family a pipeline calls has a trait there, with `ares-cuda`'s names. The
  mixture's families (the expert kernels and their many-row kernels, the indexer's selection,
  the stream mixer, the exchange, the n-gram embedding) got theirs when the mixture pipeline
  moved onto `ares-gpu` (step 11); on Vulkan what is not built is an error that names it
  (many-row expert kernels, the exchange, experts read in RAM; #42, #214).
- What a backend cannot do is a capability the pipeline asks for, not a type test.
  `Gpu::cuda_stream` and its kin are that today for CUDA graphs and the image tower; they
  become `StepRecording` (CUDA graphs; reused command buffers on Vulkan) and `Tower`.
- The plain data both backends share (shapes, formats, the step record and its accessors)
  moves out of `ares-cuda` into a crate without a backend (#42), so that the Vulkan side
  stops converting twins.

## The steps

Each step is one pull request. Every host check and the GPU suites of the code it touches stay
green; a step that moves code changes no arithmetic and no order of launches.

### Now, beside `speed35`

1. **This design** (docs only; done).
2. **The dense pipeline's module** (`dense/`, done): `qwen35/device` moves there whole, file by
   file, with `qwen35::device` re-exporting it. Nothing changes but paths. Tests: the host suite;
   `qwen35_device` on CUDA and Vulkan.
3. **The part in its pieces** (done): `dense/part.rs` (2 744 lines) keeps the part's frame (its
   memory, the step's order, the head); the profile (`part/profile.rs`), the step's memory
   (`part/scratch.rs`), the products (`part/products.rs`) and the layer graph of `qwen35`
   (`part/graph.rs`: `enqueue_block`, `recurrent`, `attend`, `ffn` and the tensor split's
   halves) go to files of their own. The graph's file is what step 6 turns into the builder.
4. **The shape table** (done): `dense::Shape` (`dense/shape.rs`: the layers' kinds, the
   widths, the attention's and the recurrent block's shapes, the MTP layers) is filled by
   `qwen35::Config::shape`; placement, plan, page and checkpoint bytes, the scratch, the
   part, MTP, DFlash and the harness read it. `qwen35::Config` stays only where the
   architecture's own code is called and in `Estimate::config` and `Qwen35::config`, which the
   server reads; the server is not touched. Since step 6 the pipeline calls that code through
   the architecture (`A::config`, `A::shape`, `A::tensors`, `A::mtp_file`), and the
   configuration it hands back is `A::Config` (`Estimate::config`, `Dense::config`). `Attention`, `Recurrent` and `Rope` are the pipeline's types now, and
   `qwen35::config` names them. Tests: every formula is the same code reading the same
   values; a host test checks that the shape says what the configuration says for the 27B,
   and the placement and plan tests run on the shape.
5. **The layer tensors by role** (done): `dense::Tensors` (`dense/tensors.rs`: the embedding,
   the head, and per layer `LayerTensors`, its two norms, its mixer, recurrent or attention, and
   its feed-forward part; the MTP layer) replaces `qwen35::Weights` in `load.rs`, placement,
   the estimate, the part, the harness and DFlash. `qwen35` fills it (`Weights::tensors`, and
   `Tensors::from` without a copy); its file names, the checks of their shapes and its CPU
   reference stay on `qwen35::Weights`. Tests: a host test that every role is the file's tensor;
   a GPU test (`dense::load`'s) that hashes every device's arena (each tensor's offset, length,
   rearrangement and source, and the tables) for one device, the tensor split and the layer
   split, in both layouts, for the 0.8B and for a 27B with its MTP block (with and without a
   draft vocabulary). The digests recorded before the step are the digests after it.
6. **The builder** (done): `DenseArchitecture` (`dense/arch.rs`) with its name, how its file is
   read, and its layer graph as `read_half`, `enqueue_half`, `write_half` and `read_head` (the
   section above); `Part<B, A>`, `Dense<A>` (the `Model` that was `Qwen35`), `Estimate<'_, A>`,
   `Harness<B, A>` and `Session<A>` generic over it, monomorphized (no dynamic call in a step).
   `qwen35/arch.rs` holds what `dense/part/graph.rs` held; `dense/part/graph.rs` keeps the
   pipeline's side (the halves, the zero partials, the readers of a tensor split's merge) and
   `dense/part/ops.rs` the operations a graph is built from. The same launches in the same
   order. The norm weight and the matrices that read a half's input are one list
   (`Part::readers`), which both the tensor split's merge and the default `read_half` use. The
   merge stands in for the default `read_half` and `write_half`, so an architecture that
   overrides either set `DenseArchitecture::TENSOR_SPLIT` to false and the estimate and the
   part refused a tensor split for it by name. Since Q10 a residual of several streams is the
   pipeline's too (the merge sums the partial results alone, the sum is written into the
   streams, and the architecture's own read reads the next half's input from them on every
   device): `qwen4exp::Architecture` overrides both and keeps `TENSOR_SPLIT` true; only an
   architecture that reads or writes a half another way still sets it to false. The ledger's names start with the
   architecture's name (`A::NAME`, `A::MTP_LABEL`); for `qwen35` they are what they were. Tests: the host suite and the dense GPU suites on CUDA and Vulkan; the 27B decode
   A B A B, 23.635 against 23.637 ms a step: no difference
   ([experiments/pipelines.md](../experiments/pipelines.md)).
7. **The backend interface's cleanup** (#47, #48): one timing loop for the measurements at load
   (done: `ares_core::timing::fastest`, below both backends, for `ares-cuda`'s `kernels/timing.rs`
   and expert shapes, `ares-vulkan`'s layouts and the dense chooser's layouts and preparations,
   the same runs in the same order); what is copied
   between the backends' tests goes to one place; the names of the decoders and of `q4`; the
   large files split. The renames reach into `qwen4exp`, so they wait for step 10.
8. **What is twice and lies outside `qwen4exp`** (#50): the record's token offset by an
   accessor (done: `StepRecord::tokens_offset`), the large function of DFlash (done:
   `Drafter::pass_layers` in its stages). Timing of steps 2, 3 and 7:
   [experiments/pipelines.md](../experiments/pipelines.md).

### After `speed35`

9. **The shared frame** (`pipeline/`): one `Profile` and `Marks` (done: `pipeline/profile.rs`,
   `Profile<N>` over a pipeline's `N` phases, with the merges of a tensor split, the copies of
   the prefix cache and the pause of the mixture's for both; `dense::Profile` and
   `qwen4exp::device::Profile` name it with their phases); `Meeting` and `Balance` on
   one rendezvous (done: `pipeline/meeting.rs`, the mixture's `Meeting<T>` with a limit of its
   own and arrivals that do not wait, and `Tally<T>` on it, where each device tells a value once
   a round, gives up for the default or goes on alone when one does not tell in time; the dense
   `Balance` is a `Tally`); the weight arena's `Layout` and `Mat` (done: `pipeline/weights.rs`,
   `Arena` and `Mat` with its layout, the mixture's always the file's; the dense arenas' digests
   are those before; on the device both are an `ares_gpu::Arena`, cut where tensors begin under
   a device's largest buffer, #257); the halves of the `Model` and
   `DeviceModel` impls both write (the `Model` half done: `pipeline/model.rs`, the text half
   written once by `text_half!` over the impl's `ModelText`, the page entries, what the prefix
   cache and the SSD tier are told, the files' part of the state fingerprint; the
   `DeviceModel` half done in chunk G: `pipeline/step.rs`, the start of every step in one
   order for both, the commit of the step before, the pages freed, the tables, the MTP block's
   following in the tables of this step, the prefix cache's copies; the dense pipeline enqueues
   the same launches as before, the mixture's MTP block now follows after the tables as the
   dense one did); DFlash's hooks (done in chunk G: `pipeline/dflash.rs`, both parts hold their
   drafter in its `Hooks`); one exchange between devices
   (done: one route rule, `ares_cuda::Route::between`, for the dense mesh and the mixture's
   exchange of the devices on every layer; without peer access the mixture's kernels write
   into a mailbox in page-locked host memory and the receiving part relays it in front of the
   kernel that waits, so `--split tensor` runs without peer access, same bits as with it; the
   default without peer access stays the split by layers). Each its own pull request
   (#50).
10. **The mixture pipeline's module** (`mixture/`, done: `qwen4exp/device` moved there whole,
   with `qwen4exp::device` re-exporting it, nothing changed but paths), as steps 2 and 3 did for
   the dense; then
   its shape and tensors by role (steps 4 and 5), and its builder (step 6): the layer graph of
   `qwen4exp` (stream mixer, indexer, n-gram, routed experts) apart from the tiers.
   *The tensors by role and the builder: done.* The weights of a layer's halves are one table
   for both pipelines (`pipeline/weights.rs`: `RecurrentW`, `AttentionW` with its `IndexerW`,
   the half `MixerW`, the stream mixer's `StreamMixerW`), which the mixture's load fills with
   the arena laid out as before. The recurrent and attention halves are written once
   (`pipeline/halves.rs`, over a part's operations, `halves::Ops`: the dense part's in
   `dense/halves.rs`, the mixture's in `mixture/part/halves.rs`, each with the launches it
   made before), and `qwen4exp/arch.rs` (`core`, `follow`) is the one Qwen4 layer graph both
   pipelines call: the mixture's layers, a worker's share and its MTP block's following, and the
   dense pipeline's `qwen4exp::Architecture`. The feed-forward half is each pipeline's (the
   experts and their tiers, SwiGLU); the reads and writes through the stream mixer are
   `blocks/mixer.rs`'s, with the mixture's exchanges with a peer around them. Same bits: the
   `qwen4exp` and dense suites, Flash-Next's logits on one card and split by layers. *Left*: the
   mixture's own shape table (it reads its `Config`; `Config::shape` fills `dense::Shape` for
   both, with a feed-forward width of 0 where a layer has experts).
11. **The mixture on `ares-gpu`**: the expert, indexer and stream-mixer kernels behind traits,
    `Cuda` forwarding. *The kernel half: done* (`ExpertKernels`, `ExpertRowKernels`,
    `MixerKernels`, `ExchangeKernels` beside `IndexerKernels` and `NgramKernels`; `Vulkan`
    forwards to `ares-vulkan` where it has the kernel and refuses by name where it does not:
    [vulkan.md](vulkan.md), "The mixture models' kernels"; `tests/mixture_traits.rs` holds the
    backends to each other). *The wiring: done on CUDA* (same bits): the parts, the flow, the
    session, the runtime's model and the expert store's slots are generic over
    `B: MixtureGpu` and monomorphized (no dynamic call in a step); `mixture/backend.rs` holds
    what the traits do not cover (the store's slot memory, `ares_runtime::expert_store::SlotMemory`;
    one load of the stream mixer's, exchange's, indexer's and n-gram kernels; the route
    between devices and peer access; mapped page-locked memory; the escape of waiting
    kernels; the planner's configuration), with Vulkan refusing by name what it lacks. *On
    Vulkan*: a session on one device steps against the reference (`qwen4exp_device`'s
    `every_layer_matches_the_reference_on_vulkan`, RTX 4070 and 3060), its misses handed over
    by a split of the step at each layer's experts (#214, chunk F2; uploads and the CPU's share,
    `experts_*_change_nothing_on_vulkan`), split by layers over Vulkan devices
    (`every_layer_matches_the_reference_on_vulkan_devices_split_by_layers`), with the MTP block;
    *left*: the host gate on unified memory, many-row expert kernels. The server's load runs
    it on one Vulkan device or split by layers over several (chunk F2), with K and V beyond
    VRAM in the far pool (chunk I, [vulkan.md](vulkan.md)).
12. **What one pipeline has, the other gets**: measured layouts and step recording for the
    mixture; K and V beyond VRAM for the dense (by measurement at load); the tensor split for
    the mixture's dense parts, if a measurement says it pays.
13. **#49**: the transit sizing into the expert store (done: `StoreConfig::plan_transit`, which
    the mixture calls with its layout of the experts), the store's running means (done: one
    `Mean`, `expert_store/mean.rs`, a plain average of its first ten samples and a tenth for each
    later one; the reads ahead and the price of a demand read took a tenth from the start;
    measuring the first requests after a cold start is owed), the expert store as one pool for
    several models (done, #120's frame: `expert_store/pool.rs`; slot classes per model, the
    hot set from the usage profile as each model's floor, the rest by the models' heat on one
    clock, what a model holds above an even share on loan from the others; one model gets what
    it got before),
    the conductor's large functions (`step` in named parts: done; *left*: `write_record`, whose
    `RecordWriter` borrows the executor's record for the whole loop, so a split moves the
    record buffer out of `Exec` first; `docs/OPEN.md`).
14. **The server's load**: one load per pipeline, the phases written once
    (`server/src/load/`; *left*: the two loads, `load/dense.rs` and `load/qwen4exp.rs`, share
    their pieces, `hold_devices`, `chat_options`, `Budget::of`, `start::start`, `log_started`,
    but no common skeleton of phases is written; `docs/OPEN.md`). A load planned against what the loaded models hold (done, #120's
    first step: the loaded mixtures' tiers make room on the load's devices down to their hot
    sets before it plans, `VramWatch::make_room`; slots planned for more than is free map the
    rest as the other tiers give it up, `DeviceRegion::within`; models without a part of
    their own share the server's RAM limit, `Machine::set_cap`); two mixtures loaded at once
    in one process, sharing the pool and answering in turn with no load between
    (`server/tests/real_two_mixtures.rs`). The rule across models by value per byte: done in
    chunk I (#211, `expert_store/pool.rs`'s `by_worth`).
15. **#211, one placement by value per byte** (chunk I): `ares_runtime::worth` prices what a
    byte of each place spares a step (an expert's picks times the tier below, a page of K and V
    in VRAM by the cells a row reads of it, the prompt cache's pages by their hits and the
    recompute); the load chooses the near pages against the coldest slots of every layer from
    the usage profile (each layer's slots at its own expert size) and logs why per device, and
    the store's split per layer follows the load; the store moves VRAM slots between layers by
    that value, plans the tier in RAM past what VRAM holds and, every 64 steps, gives the
    prompt cache the RAM slots whose rank is worth less (the experts a layer picks a step
    measured, so steps of several rows count); the pool
    divides across models by it. With no profile the rules before hold. *Left*: near pages per
    layer (the kernels take one far bit per page for all layers), the locality of the
    indexer's picks measured while running (a page counts as read evenly), near pages moving at
    run time (they are fixed at load: the far pool's slots are `page - near`), the store planned
    with the usage profile at open (it opens with an even split, `StorePlan::new(.., None)` in
    `parts.rs`, and the rebalance moves it to the profile's while the model runs), K and V on the
    SSD (#210). The dense pipeline keeps K and V in VRAM (Q9 not built): it places only the
    prompt cache in RAM, behind its required memory, as before.

### Qwen4 dense

Qwen4-27B (announced, not released) is a dense model of the architecture of Qwen4-35B-A3B:
Gated DeltaNet, Qwen Sparse Attention (QSA: attention whose cells an indexer picks), a
residual of several streams with a stream mixer in front of each half and of the head (hc),
an MTP block, and a dense SwiGLU in place of the experts; most likely no n-gram table.
llama.cpp converts it to the same GGUF architecture, `qwen4exp`, with `feed_forward_length`
and `blk.N.ffn_{gate,up,down}` in place of the expert tensors. What is known of the model and
what is a guess: [studies/qwen4-dense.md](../studies/qwen4-dense.md).

**One architecture, two pipelines, shared blocks.** `qwen4exp` stays one architecture (its
configuration, tensors, reference and made-up models). A file whose layers have experts runs
in the mixture pipeline, one without in the dense pipeline: decided by the file, never by the
name. This answers the question below: `Shape` and the tensors by role are one table for both
pipelines, with the feed-forward of a layer either dense or experts. What the architecture
computes outside the feed-forward is **one builder used by both pipelines**, made of blocks
that neither pipeline owns:

- the gated delta rule (`blocks/recurrent.rs`, shared already; Qwen4 takes the sigmoid output
  gate, so the shape carries the gate: the dense products hard-code SiLU today);
- QSA's indexer: its pooled keys, key table, carry in the slot, window, commit, block scores,
  selection and hand-over, out of `qwen4exp/device` into `blocks/indexer.rs`, as `blocks/kv.rs`
  is for K and V;
- the stream mixer (hc): the read of a half (the fused read with the previous half's pending
  write), the write, and the read before the head, out of the mixture's `Part::read`,
  `take_write` and `end` into `blocks/mixer.rs`;
- the n-gram table (if a dense file ever has one): the host feed and its waits into
  `blocks/ngram.rs`, as an optional block in front of a layer's mixer;
- MTP: the shared driver (`blocks/mtp.rs`) with the builder's layer as its adapter, one for
  both pipelines in place of `dense/mtp.rs`'s `PartLayer` and the mixture's `BlockLayer`.

The feed-forward half is the pipeline's: SwiGLU in the dense pipeline, the experts and their
tiers in the mixture. **K and V placement is a property of the attention kind** (QSA reads a
bounded number of cells a row, so its far pages can lie in RAM), decided by the attention kind
and the metadata through memplan's rule, called by both pipelines with what competes for their
VRAM as its input; never a second policy keyed on the pipeline. Whether a dense model's near
pages are the first or the newest is measured, not assumed.

**What step 6 leaves room for.** A builder reads and writes its halves itself (`read_half`,
`write_half`) and reads the residual before the head (`read_head`): a residual of several
streams is a builder's read and write, with a wider residual in the shape. An attention with
an indexer is a new kind of `LayerHalf` (and `LayerKind::Attention` gets the indexer's shape);
a block in front of a layer's mixer is a kind of half the pipeline runs before the mixer. None
of that exists in the dense pipeline yet, and none of it bakes in `qwen35`'s attention or its
single stream.

**The steps**, each a pull request with its test (the design's D-items; owners in
parentheses where an agent runs now):

- **Q1** (docs, done): this section and the study of the model's facts
  ([studies/qwen4-dense.md](../studies/qwen4-dense.md)).
- **Q2** (`ares-gpu`, `ares-cuda`): traits for the indexer (`indexer_window`, `indexer_commit`,
  `block_scores`, `select`, `hand_over`), the stream mixer (`read_down`, `read_up`,
  `stream_norm`, `stream_write_norm`, `squash`, `mix_quant`) and the n-gram block, with
  `ares-cuda`'s names, `Cuda` forwarding; the Vulkan side comes with `vkmix`'s shaders. This
  brings part of step 11 forward. Test: the q4 kernel tests through the traits on CUDA.
  *The indexer and the n-gram block: done* (`IndexerKernels`, `NgramKernels`; both backends
  forward, since `ares-vulkan` has the kernels with CUDA's arguments, #215; the model's kernel
  tests call them through the traits, and `ares-gpu`'s `q4_traits` holds the two backends to
  each other). The stream mixer's traits wait for the rewrite of its kernels (#193).
- **Q3** (`qwen4exp/synthetic.rs`, done): a small made-up dense `qwen4exp` model and one of the 35B's
  widths with a dense feed-forward, for every test below; it becomes the small model of the
  tests when `qwen35` retires. Test: the file carries the dense keys and no expert keys.
  `Shape::small_dense` (T1), `Shape::dense_35b` (T2) and `Shape::dense_h` (T3, shape H); a
  file of a real model's size is written a piece at a time (`Synthetic::write_streamed`, the
  same bytes as in memory; `q4synth OUT dense-35b|dense-h TYPE`), and llama.cpp's build of
  #33626 reads the small one (`tests/qwen4_dense.rs`).
- **Q4** (`dense/`, done): `Shape` with the number of streams, the mixer's rank,
  `LayerKind::Attention` with an indexer, a feed-forward width per layer, and the bytes that
  follow (a wide residual's scratch, the indexer's key pages, carries in the slot). `qwen35`
  fills one stream and no indexer. Test: `qwen35`'s estimates, pages and checkpoints byte for
  byte as before; the 27B decode A B A B. (`Shape::n_stream`, `mixer_rank`, `ff`,
  `dense::shape::Indexer`; the estimate counts the streams' and the indexer's row of a step,
  the pooled keys of a page and the carries of a sequence, and a layer split hands all streams
  over. The pages, slots, checkpoints and partial states of Qwen3.8-27B are pinned by a host
  test; shape H's are the design's sums. The part's own scratch for the streams, the indexer's
  scores of the longest sequence and the recurrent output gate come with Q7.)
- **Q5** (`qwen4exp`, done): the configuration with a feed-forward kind
  per layer (`feed_forward_length`), the tensors and the MTP block with either, the reference's
  dense feed-forward. The mixture refuses a dense file by name; the server sends it to the dense load (Q8). Test:
  the reference against llama.cpp's on Q3's files; every mixture test unchanged.
  (`Config::feed_forward`, `FeedForward`, `Config::experts()` where only a mixture can be,
  `Config::mixture_only`; `weights::FeedForwardWeights`, `Layer::moe()`.)
- **Q6** (`blocks/indexer.rs`, `blocks/mixer.rs`, beside step 9): the indexer and the stream
  mixer out of `qwen4exp/device` into blocks over Q2's traits; the mixture calls them. Test: the
  `qwen4exp` GPU suites give the same bits; the 35B decode A B A B.
  *The indexer: done* (`blocks::indexer::Indexer` over `ares_gpu::IndexerKernels`: its window,
  commit and selection in `SCORE_ROWS` pieces with the hand-over, the sizes of its pooled keys,
  carries and scores, the refusal past `SELECT_MAX_BLOCKS`, the key table's entries; the mixture's
  part calls it with `Cuda`'s kernels, the same launches in the same order). *The stream mixer's
  read: done* (`blocks::mixer::Mixer` over `ares_gpu::MixerKernels`, the traits of `vkwire`'s
  52c60a9d: the fused read, and the chain of separate kernels around the pipeline's three exact
  products; the mixture's `Part::read` calls it with `Cuda`'s kernels; the pending write (its
  `Pending` and `take_write`, numbered by the exchanges with a peer) and the peer's push stay the
  mixture's).
- **Q7** (`qwen4exp`; *the first part done*: `qwen4exp::Architecture` (`qwen4exp/arch.rs`) is the
  dense pipeline's builder of a dense Qwen4, its halves read and written through
  `blocks/mixer.rs` (the part's `part/streams.rs`: the residual in two buffers, the pending write,
  fused reads in pieces of eight rows) and computed by the halves `qwen35` computes
  (`pipeline/halves.rs`), on one device or split by layers (whole steps and groups) within the
  indexer's dense limit; DFlash is refused by name (a row past the limit was until chunk C, a
  tensor split until Q10, the MTP block until chunk G2); a made-up T1 at the kernels' sizes gives the reference's logits within 1.0e-3
  (K/V f16) and 4.2e-3 (q8) in steps of 1 to 12 rows and through a draft window, and through the
  executor every pick within 0.003 of the RMS of the reference's best on one card and split by
  layers. Since chunk B the mixture computes its halves with the same builder (step 10), a
  device without the fused read (Vulkan) reads the streams through the chain of separate
  kernels with exact products (`ares_gpu::Kernels::matvec_exact`; T1 on the RTX 4070's Vulkan
  within 1.8e-3 and 5.0e-3 of the reference), and T2 (`Shape::dense_35b`, written in Q4_K by
  `q4synth`) runs against the reference on CUDA (`tests/qwen4_dense.rs`,
  `ARES_TEST_QWEN4_T2`: on the RTX 4070 within 3.9e-5, every pick the reference's; its made-up
  layers move its logits little, so T1 at the kernels' sizes stays the test that tells errors
  apart, and T2 the one of its sizes: four streams of rank 256, 2048 wide, 248 320 tokens).
  Since chunk C the dense pipeline selects past the dense limit (`dense/part/index.rs`): the
  dense load lays out the indexer's weights (its two products read the normed input with the
  attention's), the part keeps the pooled keys in the engine's pages behind each block's K and
  V (so they go wherever the page goes: the prefix cache copies them as arrays of the page),
  the carry in the sequence's slot (so in its checkpoints) and a draft window's raw keys in a
  kept buffer until the window's commit; a group of a step with a row past the limit reads
  device-made lists (`ares_gpu::Plan::listed` over `blocks::indexer::listed_rows`, the same
  rows the mixture builds, with the shadow rows of a window across a tile's leaving point),
  its tables from the indexer's copy, and each attention block's selection writes the lists
  into the plan and hands them over. The indexer's kernels take any width a configuration
  gives (#254: 16 heads of 256 is transformers' dense default). T1 past the limit
  (`the_dense_pipeline_selects_past_its_dense_limit_as_the_reference`, 515 cells, K/V `f16`,
  `q8`, `q4`, prompts in steps of 13, draft windows across a tile's leaving point) on CUDA and
  Vulkan: the rows before the first near tie of a selection within 3e-3 to 7e-3 of the
  reference, every pick its best or within 0.02 of the RMS of it; through the executor on one
  card and split by layers (whole and in groups) every pick within 0.003. The server's cap at
  the dense limit is gone. A dense prompt step says how far it has got while the host waits
  (#86, `dense/part/progress.rs`, the map's row). Since chunk G2 the MTP block drafts
  (`dense/part/block.rs`): `qwen4exp::Architecture::mtp_file` and a file that carries its block
  give it as `dense::DraftBlock::Streams` (its input's projections, an attention layer of the
  model's kind with its indexer and a dense feed-forward part, its final mixer), and the part
  that holds the head opens it as a part of one layer beside it, as the mixture's block is: its
  steps are the dense part's own (`DenseArchitecture::follow_half` for the rows that only write
  keys, `qwen4exp::arch::follow`), its cells and its indexer's pooled keys lie in the model's
  pages behind the model's layers (the prefix cache copies them with the page), its indexer's
  carry in its slots (which the model's checkpoints keep, saved and put back around a chain's
  provisional links), its plans in a ring since the driver launches it back to back; the draft
  head and the kept rows of the embedding table are the head's part's, and the tap is the
  residual's streams after the last layer (`Part::mtp_after` takes the last write in). T1 with
  its block drafts the reference's chains within and past the dense limit
  (`tests/qwen4_dense_mtp.rs`): from residuals put on the device, after the model's own steps
  and windows with outcomes the test picks (one device, CUDA and Vulkan), and every chain the
  runtime made on one card, in a layer split (whole and in groups) and in a tensor split
  (`Dense::take_mtp_chains`). Earlier pieces: the recurrent output gate is the shape's, `dense::Recurrent::gate`,
  SiLU for `qwen35`, the sigmoid for `qwen4exp`, which the dense part's gated norm reads in place
  of a SiLU it hard-coded; `qwen4exp::Config::shape` fills the dense shape of a dense Qwen4,
  and `qwen4exp::Weights::dense_tensors` its tensors by role, with the new roles of a residual
  of several streams (`LayerTensors::streams`, `Tensors::head_mixer`) and of the indexer
  (`AttentionTensors::indexer`); a layer with experts or the n-gram block is refused by name):
  the one Qwen4 builder of its non-feed-forward halves over Q6's blocks,
  as the dense pipeline's `DenseArchitecture` (one card, the layer split and since Q10 the
  tensor split; `ple.*` refused by name), and the MTP adapter for the
  shared driver; step 10 points the mixture at the same builder. Test: Q3's models against the reference on CUDA (steps, drafts,
  replays, checkpoints, the layer split); MTP drafts change no token.
- **Q8** (`ares-server`; *the self-check's roles: done*, a dense `qwen4exp` file is no mixture's
  role in `selfcheck/found.rs`): a `qwen4exp` file without experts goes to the dense load; the
  self-check's roles and `ares setup`'s rule count the indexer's keys in VRAM and K and V in
  `--ram`. Test: the dispatch and the refusals on the host. *Done but K and V in `--ram`*: the
  server's dense load is one for every dense architecture (`load/dense.rs`, generic over
  `DenseArchitecture`, planned with `dense::Shape`; what a builder does not run is its `Kind`'s
  and refused by name: a dense Qwen4's image tower; its MTP block drafts since chunk G2); the
  dispatch sends a
  `qwen4exp` file without experts there by the file (`load::dense_qwen4`), with its streams and
  its indexer in the log (its whole context since chunk C, Q7); `ares setup`'s rule
  plans it with the dense outlook (the indexer's keys are in the dense estimate since Q4). Where
  no single device holds a model whose architecture does not take a tensor split by default
  (`DenseArchitecture::TENSOR_SPLIT_BY_DEFAULT`, false for a dense Qwen4 since Q10), the load
  and the outlook split it by layers; `--split tensor` puts it under a tensor split (Q10). K and
  V stay in VRAM until Q9. Tests: the dispatch,
  the whole context, the split by layers and the refusals on the host; T1 served
  by the `ares` binary on CUDA, a prompt past the dense limit too
  (`server/tests/real_qwen4_dense.rs`).
- **Q9** (K and V in RAM for the dense pipeline, step 12's part): the far pool as an `ares-gpu`
  capability, the `before_step` and `make_room` hooks in the shared frame (step 9), the dense
  prompt cache's far copies, a far stage for prompts; memplan's placement rule with the dense
  pipeline's input; the context from RAM. Test: far pages forced give the bits of all near;
  the measurements of a 27B-shaped file at 1 k, 32 k and 128 k on the three links.
- **Q10** (*the first choice done*): the tensor split for Qwen4 dense. Built: **the mixers
  whole and the indexer on both cards**. A merge of the split sums the devices' partial results
  of a half alone (into `merged`, from zero), every device writes the sum into its streams in
  place with the inject of that half's read (`Part::streams_from_merged`), and the next half
  reads its input from them through its stream mixer, which every device holds whole; a device
  that holds none of a half's heads or units still reads it, for the inject (`no_share`), so
  the streams of every device take the same writes. Every device that holds heads of an
  attention layer holds its whole indexer and selects the same cells for its heads. The head of
  a KV group's output columns must be whole blocks of 256 (`per_kv * head_dim`, was
  `head_dim`). VRAM of each choice, per device, on the 35B's shape (T2): the mixers whole 0.67
  GiB on every device (cut by rank: about half of it each, and an exchange of the partial
  low-rank sums in every read), the indexer on both 7 MiB of weights and its pooled keys (16
  KiB a page and attention layer) on every device (once: none of it on the other, and an
  exchange of the selected lists in every attention layer). Not built: the mixers cut by rank
  and the indexer once, and the measurement that chooses among the four; and the measurement
  of the tensor split against the split by layers, so a load takes the tensor split only when
  asked (`TENSOR_SPLIT_BY_DEFAULT = false`; testing-owed). Tests: T1 at kernel sizes (past the
  dense limit, whole and in groups) and T2 through `dense::Session` on every placement against
  the reference on the two local cards, with and without peer access. The n-gram block in the
  dense pipeline only when a dense file has one.

The shortest path to a 27B that answers on CUDA (one card or the layer split, its whole
context): Q2 and Q3 now; Q4 after this round; Q5, Q6, Q7, Q8 and Q9 after `memplan` and `mtpmix`.

## What is not decided

- Whether the mixture's dense parts take the dense pipeline's tensor split, or the mixture
  keeps its roles. Step 12 measures it.
- Where `Shape` and the tensors by role live once they are one table for both pipelines
  ("Qwen4 dense": yes, with the feed-forward dense or experts): they stay in `dense/` until the
  mixture's step 10 moves them to `pipeline/`.
- How the tensor split cuts Qwen4's stream mixers and its indexer: Q10 built the mixers whole
  and the indexer on every device; cut by rank and once are not built, and nothing measured
  chooses among them yet.
- How the mixture's tensor split takes N devices (the owner, 2026-12-08: every split on as many
  cards as a machine has). Built (chunk E): one mixer and N-1 workers; the mixer takes its
  share of a recurrent layer's key heads and the workers the rest in even shares in their
  order; experts are owned by a device index (`Placement::owners`, the mixer's table
  `peer_owners`), dealt over all devices by room or by a recorded routing; the exchange's
  kernels take regions of arrivals (summed in the order of the workers) and lists of
  departures, and who gets which list and which region a worker writes back into come from one
  place for both sides (`mixture/part/regions.rs`, host-tested for three devices); the session
  drives the mixer and every worker; `--split tensor` takes any number of devices. Open: N=3 on a machine with three
  cards (two here: N=2 runs through the new shapes with the same bits, the kernels take three
  peers on one card); the roles trial over N (it times two; more are placed by their reads'
  speed, the workers' shares even, not by their speeds); a route per pair (today one route
  for all pairs, the peer route only when every pair has it); the default by measurement (the
  load does not put more than two devices on every layer unless asked). The dense pipeline's
  splits and the mixture's split by layers take N devices already.
