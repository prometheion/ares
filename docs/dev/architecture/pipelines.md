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
  over the backend (`B: ares_gpu::Gpu`), so it runs on CUDA and on one Vulkan device.
- `qwen4exp/device/` (about 19 500 lines): the mixtures, Qwen3.8-Flash-Next and
  Qwen4-35B-A3B. CUDA only: it calls `ares-cuda` directly (the expert kernels, the
  indexer's kernels, `Q4Kernels`).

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
  attention, sampler, mesh and DFlash kernels. It has no expert kernels and none of
  Flash-Next's.
- `ares-runtime`: the `Model` and `DeviceModel` traits, the conductor, the expert store and
  the RAM books (`PinnedRam`).

### The map

What each concern is today. **Twice**: the same logic written in both models. **Pipeline in a
model**: logic of a pipeline that lives inside one model and is named after it.
**Architecture**: what is truly the model's own.

| Concern | Dense (`qwen35/device`, now `dense/`) | Mixture (`qwen4exp/device`) | Kind |
| --- | --- | --- | --- |
| The `Model` impl: what the runtime is told (rows, drafters, prefix cache, durable, page layout, links), the state fingerprint, the reports | `runtime.rs` (`Qwen35`) | `runtime.rs` (`Qwen4Exp`) | Twice. Only the fingerprint's tag and the facts it lists are the model's |
| `OpenError`, `PartReport`, `with_projector`, `with_chat_options`, `reports` | `runtime.rs` | `runtime.rs`, `open.rs` | Twice |
| The `DeviceModel` impl: the record read, commits, copies, drafts, the call into the part | `runtime.rs` (`Qwen35Device`) | `runtime/device.rs` (`Qwen4ExpDevice`) | Twice in its first half (commits, table updates, copies, `StepInputs`, drafter ids); the mixture adds waits for experts and passes |
| Placement: which device holds what | `placement.rs`: single, tensor split by heads and FFN units, layer split by bytes | `placement.rs`: layers per device or both devices on every layer, with room left for expert slots | Pipeline in a model. The cuts by shares (`cuts`, `check_shares`, `fit_shares`) are generic |
| The estimate before a device is opened | `plan.rs` (`Estimate`, `Footprint`) | `runtime/plan.rs` (`step_rows_for`, `place_for`, `page_parts_for`) | Pipeline in a model |
| Weights on a device: the arena layout, `Mat`, `DeviceWeights`, gathered rows and columns | `load.rs` (`Layout`, `Mat`, `DeviceWeights<B>`) | `load.rs` (`Layout`, `Mat`, `DeviceWeights`) | Twice (`Layout::{push, floats, rows, columns}`, `value_ranges`, `Mat`). Which tensor goes where is the architecture's |
| The layouts of the weights, measured at load | `choose.rs` (`Chooser`, `Layouts`, `Balance`) | none: every dense matrix in the file's layout | Pipeline in a model. The mixture lacks it |
| Parts that open together and wait for each other | `choose.rs` (`Balance`) | `runtime/meeting.rs` (`Meeting<T>`) | Twice (issue #50) |
| The part: scratch, step loop, head | `part.rs` (2 744 lines) | `part.rs` (3 080 lines), `part/frame.rs` | Pipeline in a model, with the layer graph inside |
| The layer graph | `part.rs`: `enqueue_block`, `recurrent`, `attend`, `ffn`; `part/tensor.rs`: `readers`, `half` | `part.rs`: `enqueue_layer`, `recurrent`, `attend_rows`, `moe`, `ngram`; the stream mixer | Architecture |
| Splits across devices | `part/tensor.rs` (merges, wire, push or post), the layer split's groups and hand-overs in `part.rs` | the exchange of partials over `Ports` in `part.rs`, `roles.rs` (who computes what), `runtime/parts.rs` | Pipeline in a model, different per pipeline |
| Profile of a step's kernels | `part.rs` (`Marks`, `Profile`, 6 phases) | `part.rs` (`Marks`, `Profile`, 8 phases) | Twice (issue #50) |
| K and V placement | `blocks/kv.rs`, all in VRAM | `blocks/kv.rs`, near pages in VRAM, far pages in RAM (`blocks/far.rs`), the indexer's keys | Shared block; the policy (near and far) is the mixture's alone today |
| The RAM books | `Model::pinned_ram`: the embedding table, the text; checkpoints | the expert tier, far pages, the n-gram table, checkpoints (`runtime/parts.rs`, `feed.rs`) | Pipeline in a model |
| Drafting: MTP | `mtp.rs` (`Mtp`, `PartLayer` for `blocks/mtp.rs`) | `mtp.rs` (`MtpBlock`, `BlockLayer` for `blocks/mtp.rs`), `part/mtp.rs` | Shared driver, two adapters. The adapter is the architecture's layer; where the block lives and what it costs is the pipeline's |
| Drafting: DFlash | `part/dflash.rs` | `part/dflash.rs` | Twice (tap, inject, pass, no pass) |
| The prompt cache: checkpoints, page copies, transfers | `part/resume.rs` | `resume.rs`, `part/resume.rs` | Shared block (`blocks/slots.rs`), two adapters (`Copies`) |
| Step recording | `blocks/graphs.rs` in `Part::enqueue_blocks` | none | Pipeline in a model. The mixture lacks it |
| The backend | generic over `B: Gpu` | `ares-cuda` directly | The mixture has no Vulkan |
| Sessions for tests and tools | `session.rs`, `harness.rs` | `session.rs` | Twice in part; a harness per pipeline is right |
| Configuration and tensors from the file | `config.rs`, `weights.rs` | `config.rs`, `weights.rs` | Architecture |
| The CPU reference | `reference/` | `reference/` | Architecture (shared pieces in `crate::reference`) |
| The server's load | `server/src/load/qwen35.rs` | `server/src/load/qwen4exp.rs` | Twice in its phases (refusals, devices, split, context, log, build, start); the decisions are the pipeline's |

What the table says:

1. **A model today is a pipeline.** `Qwen35` is the dense pipeline and `Qwen4Exp` the mixture
   pipeline; each has its architecture's graph inside. A second dense architecture would copy
   `qwen35/device` whole.
2. **The shared blocks work.** K and V, the recurrent state, checkpoints, rows, the MTP driver
   and the step's inputs are one code already. What is left twice is the frame around them:
   the `Model` and `DeviceModel` impls, the weight arena's layout, the profile, the
   rendezvous, DFlash's hooks, the reports.
3. **Each pipeline has something the other lacks.** The dense has measured layouts, CUDA
   graphs, Vulkan and the tensor split; the mixture has K and V beyond VRAM, the expert tiers,
   passes layer by layer and lent VRAM. Where a feature is not about experts, it belongs to
   both.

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
  head size), or neither; its feed-forward width; the MTP layers. The placement, the
  estimate, the page bytes, the checkpoint bytes and the scratch read only this (since step
  4). The feed-forward width is one for all layers today, as in every dense file Ares reads.
- **The tensors of a layer by role** (`dense::Tensors` and its `LayerTensors`: the norms, the
  mixer's products, the FFN's products, the head, the MTP layer; since step 5). How a role is cut under a tensor
  split (rows by heads, columns, whole) is the pipeline's, from the role's kind.
- **The layer graph** (`DenseArchitecture::enqueue_half`): what a half of a layer computes
  between two merges, from the operations the part offers: the product of a matrix, the
  normed input, the gated norm, SwiGLU, the K/V group's append and attend, the recurrent
  block's window, and a mark for the profile. The two halves (mixer, feed-forward), the
  merges, the groups, the tensor split, the graphs and the head stay in the pipeline. A
  layer kind the pipeline does not know is a new operation there, not code in the model.
- **Its name for the state fingerprint**, its tokenizer and template (already
  `chat::ModelText`), and its CPU reference for the tests.

Qwen3.5 and Qwen3.8 dense fill all of this today, so the first dense builder is what
`dense/part/graph.rs` held in `recurrent`, `attend` and `ffn` (170 lines). How `dense/load.rs`
lays out a layer (`block` and `mtp`) is the pipeline's since step 5: it reads the roles, and
the architecture fills them.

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
  mixture's families (the expert kernels, the indexer's selection, the stream mixer, the
  n-gram embedding) get theirs when the mixture pipeline moves onto `ares-gpu`; on Vulkan
  they start as an error that names the missing kernel, and the shaders come in wave E
  (#42).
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
   architecture's own code is called (`Weights::load`, `with_mtp_file`) and in
   `Estimate::config` and `Qwen35::config`, which the server reads; the server is not
   touched. `Attention`, `Recurrent` and `Rope` are the pipeline's types now, and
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
6. **The builder.** `DenseArchitecture` with `enqueue_half` and the name; `Part<B, A>` and
   `Dense<A>` generic over it, monomorphized (no dynamic call in a step). `qwen35/arch.rs`
   holds what `dense/part/graph.rs` holds. Time a 27B decode A B A B.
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

9. **The shared frame** (`pipeline/`): one `Profile` and `Marks`; `Meeting` and `Balance` on
   one rendezvous; the weight arena's `Layout` and `Mat`; the halves of the `Model` and
   `DeviceModel` impls both write; DFlash's hooks. Each its own pull request (#50).
10. **The mixture pipeline's module** (`mixture/`), as steps 2 and 3 did for the dense; then
   its shape and tensors by role (steps 4 and 5), and its builder (step 6): the layer graph of
   `qwen4exp` (stream mixer, indexer, n-gram, routed experts) apart from the tiers.
11. **The mixture on `ares-gpu`**: the expert, indexer and stream-mixer kernels behind traits,
    `Cuda` forwarding. Vulkan refuses by name until wave E brings the shaders.
12. **What one pipeline has, the other gets**: measured layouts and step recording for the
    mixture; K and V beyond VRAM for the dense (by measurement at load); the tensor split for
    the mixture's dense parts, if a measurement says it pays.
13. **#49**: the transit sizing into the expert store, the store's running means (measured),
    the conductor's large functions.
14. **The server's load**: one load per pipeline, the phases written once
    (`server/src/load/`).

## What is not decided

- Whether the mixture's dense parts take the dense pipeline's tensor split, or the mixture
  keeps its roles. Step 12 measures it.
- Whether `Shape` and `LayerTensors` are one table for both pipelines, with the experts as an
  extra kind of feed-forward. The dense steps keep them in `dense/` until the mixture's step 10
  shows how much they share.
