# Architecture of Ares

The developer's entry: what Ares is built of, where each part lives, and the rules every part
keeps. Read it, then the topic file of what you change ([the map](../README.md#architecture)).
What runs today is in [`user/features.md`](../../user/features.md); what is open is in the
GitHub issues and the roadmap (`ROADMAP.md` on the branch `docs/roadmap`).

## What Ares is

One inference server, `ares`, for GGUF models of the newest architectures, on one to a few
consumer GPUs, on Linux, over CUDA and Vulkan. It takes the best technique of each engine it
learns from ([issue 1](https://github.com/prometheion/ares/issues/1)) and keeps nothing for
compatibility.

| Architecture (`general.architecture`) | Files | Pipeline |
| --- | --- | --- |
| `qwen35` | Qwen3.8-27B (the tests use synthetic `qwen35` files) | dense: every weight on the GPUs |
| `qwen4exp` with experts | Qwen3.8-Flash-Next, Qwen4-35B-A3B | mixture: experts in VRAM slots, a RAM tier and the file on the SSD |
| `qwen4exp` without experts | a dense Qwen4 (Qwen4-27B is announced, not released; the tests use made-up files) | dense |
| `muse-glimmer` | Muse Glimmer 1.5 30B's text transformer, and its image tower (`muse_glimmer::vision`, [images.md](images.md#muse-glimmers-projector)) | dense: sliding-window attention layers in a per-sequence ring, tensor split, DFlash drafter |
| `nemochonk` | Mistral 5 Nano ([study](../studies/mistral-5-nano.md), [what is its own](recurrent-kinds.md)), and its image tower (`nemochonk::vision`, [images.md](images.md#pixtrals-projector)) | mixture |

On the development machine (two 12 GB cards, 31 GB of RAM, a 63.5 GiB file) Flash-Next runs
only with streaming, so the mixture without streaming has no measurements there.

The file decides the pipeline, never the model's name ([Pipelines](pipelines.md)). Each
architecture mixes recurrent layers (the gated delta rule) with attention, dense in `qwen35`
and sparse in `qwen4exp` (QSA: an indexer picks the cells a row reads). State that has no
position is therefore the normal case. Checkpoints, verify-then-commit and resuming from a
cached prefix are built around it; nothing is built that helps only pure-attention models.

## Design rules

The rules of every change are in [AGENTS.md](../../../AGENTS.md) ("What Ares is", "Rules for
every change"). What they mean for the design:

| Rule | In the design |
| --- | --- |
| No compatibility | No old file format versions, no flags kept for habit, no paths for GPUs or models that are too old. An architecture is removed when it is superseded; there is no generic operator graph to keep old models running. |
| Nothing tuned to one machine | A kernel, block shape or row-count boundary may depend on the device's class (its compute capability on CUDA, what it reports on Vulkan) or on a measurement at load (the tensor cores' rate with `f32` against `f16` accumulation, memory bandwidth, the link). Never on a device name, a vendor string, an ordinal, or a constant measured on the development machine. A class nobody ran is not built ([Devices](devices.md)). |
| GGUF in, no VRAM wasted | Weights stay in VRAM at their quantized size: rearranged for the kernels at load where that helps, never expanded. K and V are quantized and paged from one pool. Nothing is preallocated per request. |
| Every GGUF weight type | Each of the 28 types that hold weights (float, legacy and K quants, i-quants, ternary and 1-bit, 4-bit float) has its kernels on both backends ([Kernels](kernels.md)). |
| CUDA, HIP and Vulkan | The device layers are held to the same tests for each kernel family they have. Everything above them is written once, over `ares-gpu`. Vulkan has what the GPUs CUDA and HIP do not reach need, and is not kept level with CUDA. Every family computes on the quantized data. |
| No CPU inference | The CPU computes in one place only: the experts of a mixture that are not on a GPU ([Weights](weights.md)). |
| No opt-in for improvements | An optimisation without a downside has no switch. Options exist for real trades: quality for memory (expert pruning, the K/V format), generation speed for prompt speed. |
| Server only, Linux only | One binary; its only other modes are `ares setup` and `--self-check`. Linux gives direct I/O, `io_uring` and huge pages without a portability layer. |
| No engine is the model | llama.cpp, vLLM, SGLang, Strata and the others are references, each for what it does best. |
| Complete before release | No release before Ares has what the llama.cpp fork it replaces and the other engines have, within these rules, on CUDA, and on HIP for RDNA 4 (Vulkan is checked for right output on every device it runs): block drafters with draft trees, image input, the decision endpoint, the prompt cache on SSD. [feature-checklist.md](../studies/feature-checklist.md) lists who has what. A date is no reason to leave a row out. |

Rust, with kernels in CUDA C++ and GLSL.

## Principles

Each answers a cost measured in llama.cpp on the target machine (RTX 4070 + RTX 3060,
Qwen3.8-27B) or read in the engines under [What is taken from where](#what-is-taken-from-where).

1. **Shapes are data.** No graph is built per batch shape. A forward pass is ordinary code that
   enqueues kernels, and every kernel takes its sizes as arguments. A step carries any mix of
   rows at no setup cost. (llama.cpp under a tensor split: about 18 ms per change of shape and
   26 MiB of VRAM per GPU per cached shape.)
2. **A step is enqueued whole.** Each device's stream is filled for the whole step. Where
   partial results cross devices, a stream waits for the other device's event, on the device.
   The host never synchronises between layers. (llama.cpp: 4.6 ms of a 41 ms step in waits for
   the sums across two GPUs.)
3. **State lives in pages, not in slots.** K/V rows and indexer keys are in pages from one pool.
   Nothing is reserved per slot, sequences share the pages of a common prefix, and attention
   reads through a page table, so sparse attention reads only what it selects and pages can
   live on another tier.
4. **Memory is planned, not requested.** Every byte of VRAM and page-locked RAM is booked in a
   ledger before the model runs. Device memory is of three kinds, none a general allocator:
   weights (placed once), pools of fixed-size units (pages, expert slots), and one scratch area
   per step. A configuration that does not fit is refused at load with the list of who holds
   what; nothing runs out during a request.
5. **Verify, then commit.** Drafts are verified in a window that appends to the state with a
   position and leaves recurrent state untouched; the accepted prefix is then committed and
   rejected rows are cut from the page table. No snapshot and restore of recurrent state per
   step.
6. **Sample on the device.** Logits stay on the GPU. A request's corrections (penalties, DRY,
   logit bias, a mask), its samplers, the pick and the probabilities it asks for run there. The
   random number of a position comes from a counter-based generator keyed by (seed, position,
   token), so a pick does not depend on what else is in the step, and a draft is checked
   against the pick the model makes for its position. The tokens before a row go to the device
   per row, so each row of a window is picked as if the drafts before it were the text.
7. **One thread decides.** All bookkeeping (pages, plans, expert tiers) is plain data owned by
   the step loop, with no locks. Other threads do work that waits: one per device to enqueue, a
   pool for file I/O, the HTTP runtime. No thread contends for the engine's state, because one
   owns it.
8. **Quality is held, agreement is not.** Kernels need not agree to the last bit: a step of
   three rows and one of three thousand use different kernels, a capped GeForce card
   accumulates differently, and a faster arithmetic is taken. Each kernel is held to its error
   against the exact arithmetic of the model, written down beside its speed. The CPU
   references in `ares-quant` and `ares-model` are that arithmetic.
   - Exact arithmetic is the default where it costs nothing: at few rows, where a kernel waits
     for memory anyway, activations stay `f16` (Marlin) or a second product removes the
     rounding of 8-bit activations (ExLlamaV3).
   - An error is accepted only where it buys speed, and at most what the engines Ares replaces
     have: about 1 % rms per product from 8-bit activations in llama.cpp. That is a ceiling,
     not a target.
   - Output need not be identical between runs that batch differently ([Scope](#scope)).

## Crates

| Crate | What it holds | Topic |
| --- | --- | --- |
| `ares-core` | Element types and block geometry, the plain data of a step shared by the device layers (step record, attention records and formats, DFlash records, image tower shapes, addresses), byte units, memory ledgers, the timing loop of measurements at load (`timing::fastest`) | |
| `ares-gguf` | Zero-copy GGUF reader (version 3, split files, checked at open); a small writer for tests | |
| `ares-quant` | CPU reference decoder of every GGUF type, bit-identical to ggml's C code; the specification and reference codec of the K/V formats (`f16`, `q8` to `q4`, tiles with a mean, exact cells), pinned by golden files | [Sequence state](sequence-state.md) |
| `ares-sampler` | The sampler's definitions: a row's settings, the plans of a batch (`SamplePlan`, `SampleBatch`), the arithmetic both backends repeat bit for bit, the reference pick (`sample_reference`), penalties, DRY, logit bias, token masks | [Sampling](sampling.md) |
| `ares-grammar` | GBNF, JSON schemas and Lark grammars turned into the tokens that may come next (llguidance), the reasoning gate, the cut of forbidden drafts | [Structured output](structured-output.md) |
| `ares-tokenizer` | Byte-level BPE as llama.cpp does it; chat templates (MiniJinja) and what a template declares about thinking and tool calls | |
| `ares-cuda` | The driver API bound at run time; devices, memory, streams, events; every CUDA kernel; the mesh between devices | [Devices](devices.md), [Kernels](kernels.md) |
| `ares-vulkan` | The same surface on Vulkan 1.2, kernels as GLSL compute shaders | [Vulkan](vulkan.md) |
| `ares-gpu` | One surface over both: the trait `Gpu`, which names a backend by its types, and a trait per kernel family with `ares-cuda`'s names; `Cuda` forwards, `Vulkan` converts the plain data that still has twins | [Pipelines](pipelines.md) |
| `ares-testing` | What both backends' tests share: a fixed generator, weight blocks of every type, the CPU emulation of a weight product | |
| `ares-state` | Page pool, page tables with copy on write, the prefix index, the checkpoint policy of recurrent state, page layouts | [Sequence state](sequence-state.md) |
| `ares-store` | Pages and checkpoints on disk by content hash, per fingerprint, under a size limit, with direct I/O | [Prompt cache](prompt-cache.md) |
| `ares-io` | Reads from the model file: `io_uring` with direct I/O, demand before prefetch, copies of a file on several drives, expert and row addressing | [Weights](weights.md) |
| `ares-sched` | The step planner, the share between generation and prompts, admission, the price of a step, the draft policy (`Drafting`), the n-gram drafter on a suffix automaton | [Speculation](speculation.md) |
| `ares-weights` | Expert heat, slot sets and the swap rule, slots per layer, the guess queue, the lookahead distance, a token table. The token table and elections run only in the simulations of `tests/premises` | [Experts](experts.md) |
| `ares-model` | The architectures (configuration, weights, CPU reference), the two pipelines, the shared blocks, the DFlash drafter, the image towers | [Pipelines](pipelines.md), [Images](images.md) |
| `ares-runtime` | The conductor and the device threads, the `Model` trait, a synthetic model, the prefix cache in RAM and on SSD, the expert store, the RAM books (`PinnedRam`), the VRAM watch | [Host memory](host-memory.md), [Prompt cache](prompt-cache.md) |
| `ares-api` | Request, event, decision and error types; the `Engine` trait between HTTP and the runtime | [API](api.md) |
| `ares-hub` | Models and drafters by name: the table, the client, the files on disk | [Models by name](models-by-name.md) |
| `ares-server` | The binary: the OpenAI, Anthropic and System One APIs, the router of several models, one load per pipeline, `ares setup` and the self-check | [Server](server.md), [API](api.md) |

The architectures are specified under [studies/](../studies/):
[qwen35](../studies/qwen35-architecture.md), [qwen4exp](../studies/qwen4exp-architecture.md), [muse-glimmer](../studies/muse-glimmer-architecture.md),
and the image projector in [Images](images.md).

### The shared model layer

Each model gets its maximum through a launch plan of its own; what can be shared is in
`ares-model`'s module `blocks`. A **block** owns one kind of state and every rule about it:
where it lives, which rows of a step touch it how, and what a draft window, a commit, a replay
or a copy does to it. It has no graph and no operator list. A model calls its methods in its own
order with device pointers its own products wrote; a block adds no launch.

**The rule.** A part of a model becomes a shared block when it owns state the runtime's
contracts touch (pages, slot state, checkpoints, windows, commits, replays, trees) or when it
drafts. What lies between two pieces of state stays in the model's launch plan: products, norms
and gates, activations, which kernel runs at which row count, fused launches, exchanges between
devices. A model may replace a block's launch with a fused kernel of its own if the block's
tests pass with it; it may not keep state outside a block. A stateless part is shared only when
a second model uses it as it is.

| Block | File | What it owns |
| --- | --- | --- |
| The K/V group | `blocks/kv.rs`, `blocks/forms.rs` | Attention layers whose K and V share one pair of formats: their entries in the pages, the exact pool of the formats with a tile mean, the group's table. Appends, plans, prepares a step, settles a window at its commit, copies a page and sends it to the host and back. |
| K and V beyond VRAM | `blocks/far.rs` | The far pages of a mixture in page-locked RAM ([Flash-Next](flash-next.md)). |
| The indexer | `blocks/indexer.rs` | QSA's pooled keys per page (in VRAM), the carry per slot, and per step the window, the commit and the selection of the cells a row past the dense limit reads. |
| The stream mixer | `blocks/mixer.rs` | The read of a residual of several streams into a half: the pending write, the norm, the low-rank gate, the mix with its inject. Fused for a few rows, else the chain of kernels around exact products. |
| The recurrent block | `blocks/recurrent.rs` | The gated delta rule's extents in a slot (convolution window, matrices) and a window's kept inputs; the window and the deferred commit. |
| The slot arena and checkpoints | `blocks/slots.rs` | A slot per sequence, the blocks' extents in it (`SlotLayout`), checkpoints in page-locked RAM (`Places`), what a page is, the copies of a record, what the prefix cache is told (`Declared`). |
| Token rows | `blocks/rows.rs` | Where a step's embedding rows come from, and rows another computation splices in (`splice_rows`, the image tower). |
| The head view | `blocks/head.rs` | The head's rows ordered by a draft vocabulary, the draft head every drafter reads, the column-to-token list for the sampler. |
| The MTP driver | `blocks/mtp.rs` | One driver for every model ([Speculation](speculation.md)); a model gives its MTP layer and its tap. |
| The step's inputs | `blocks/step.rs` | What a part reads from the step record, with one set of checks, and how a part's drafters hand out drafts. |
| CUDA graphs | `blocks/graphs.rs` | Recording a step's blocks in pieces ([Threads](#threads)). |
| The arena of weights | `blocks/arena.rs` | Every tensor at a multiple of 64 bytes: the stored bytes, gathered rows or columns, or host-made values. |

<details>
<summary>The blocks in detail</summary>

- **The K/V group.** It plans a prompt's rows together and a generated row as the only row of a
  step. Inside a draft window, the rows from the point where a tile leaves the newest cells read
  that tile converted, through a shadow row of the table (`kv::Shadow`), as the same rows alone
  would (#75). The 27B has two groups: its attention blocks and its MTP block. In Flash-Next the
  attention layers are one group and its MTP block another, whose K and V are `q4` whatever the
  model's. Its table is the attention half of the part's tables, which hold the conductor's
  entries; the group writes the entries of exact tiles over them at the start of a step.
  Within the indexer's dense limit a mixture plans as the 27B does. Past it the
  indexer's selection fills each row's lists on the device, split by the kind of entry
  (converted entries on the direct kernel, exact ones on the tensor cores; `Q4Kernels::select`).
  The selection keeps a row's picks as block numbers (`top_k / block + 2` words of shared
  memory, as SGLang's top-k), so a row of up to `SELECT_MAX_BLOCKS` (8 388 608 cells) selects
  (#236). A part refuses at load a context per sequence beyond that.
- **Flash-Next's K/V memory** (measured 2026-11-16, IQ2_XS on both cards). K, V and the
  indexer's keys take 13.92 MiB per 1000 cells with `q8`, 8.24 with `q4`. At 131 072 cells
  split by layers that is 912, 636 and 540 MiB per card with `q8`, `q5` and `q4`; the expert
  slots grow by 538 and 726 MiB (about 515 slots with `q4`).
- **The indexer.** On CUDA the block scores read each key once for up to four rows of one
  sequence, and for 32 on the tensor cores in a step of more than eight ([`indexer.md`](indexer.md#scores)). The selection takes 1024 threads a row while the rows fit on the multiprocessors
  (256 past that, and for rows of up to 8192 blocks), 8-bit digits, and a row's scores in
  registers up to 32 a thread (Strata's kernels). A row past that, 32 768 blocks, in a launch
  of no more rows than multiprocessors, is picked in two kernels (#300): a block of 256 threads
  takes the best of each chunk of at most 8192 blocks and writes them over the chunk's scores,
  and the row's block picks among those candidates. The picks are the same; the scores are used
  up. It runs over `IndexerKernels`.
- **The slot arena.** A sequence that starts in a slot starts from zeros. A **checkpoint** is
  the extents a model declares (the slot, and state outside it: an MTP block's carry, the slot
  of an MTP block that is a part of its own) plus bytes the host keeps (Flash-Next's n-gram
  feed: position and last tokens), in a place in page-locked RAM locked in chunks as used. A
  **page** is every K/V group of the device (tag bit `1 << i` in transit for the `i`-th, which
  says whether its entries are exact) and every array kept per page (an indexer's pooled keys);
  a page copy copies all of it. A record's copies run in order: saves, page copies, restores
  (`enqueue_copies`). What the prefix cache is told (`PrefixCache`, `Durable`) is computed in one
  place from what each device declares; the fingerprint stays the model's.
- **Token rows.** The table's home on the host is page-locked memory (the 27B, counted in the
  RAM limit) or the mapped model file (a mixture, whose RAM is its expert tier). A step copies
  its tokens' rows in the file's form into a stage, uploads them in one copy, and the gather
  decodes them on the device (`embed_gather`). A device keeps the rows of the tokens a drafter
  picks there, which the host cannot stage ([Devices](devices.md#the-token-embedding-of-qwen35)).
- **The arena of weights.** Bytes whose pages are in the page cache (one `mincore`) are uploaded
  from the mapping. The rest is read from the file with ordinary reads, a piece at a time: the
  kernel stops reading ahead around the faults of a mapping that keeps missing the page cache,
  and every fault then reads one page (a reload read 5 to 20 MB/s, #66). The dense pipeline
  keeps its layout chooser on top.

</details>

Beside the blocks:

- `files`: what every model reads the same way. The strict reader of metadata (architecture
  check, refusal of an unknown key, counts, floats, arrays), the weight table (each tensor by
  name with the dimensions the configuration gives; whole blocks whose first decodes; a tensor
  no one took is refused), the stored `Matrix`, and one `FileError` naming the key or tensor.
- `reference`: what the CPU references share. Dot and matrix products in fixed orders of
  summation, threads over rows, scalar functions and norms, the delta rule and convolution, a
  window's inputs. Each model's reference names in its `pieces` the functions its kernels are
  held to. The image tower's and DFlash's references sum in other orders on purpose.
- `chat::ModelText`: what a model is to a request's text (name, context, tokenizer, chat
  options and format, the image projector).

## A step

```
requests ──► plan ──► upload step record ──► window ──► sample ──► commit ──► events
              │        (rows, positions,      (all layers,  (on device)  (accepted prefix)
              │         page tables)           all devices)
              └── what each sequence wants: prompt rows, or newest token + drafts
```

1. **Plan** (`ares_sched`). Prompts and generation take turns (`ares_sched::Share`); see
   below.
2. **Step record.** Everything that varies per step (row to sequence and position, page-table
   changes, draft tokens) goes into one page-locked buffer, uploaded with one copy per device.
   Kernels read it there, so launches carry only pointers and sizes. A prompt that starts from
   the prefix cache adds replay segments, copies of recurrent state and page copies (copy on
   write); the record fixes their order.
3. **Window.** Each device's stream gets the model's kernels. State with a position is
   appended; recurrent layers read their base state and keep their inputs.
4. **Sample** on the device (`SamplerKernels` on either backend). The logits are corrected (the
   row's entries and mask), then the most probable token is taken, or the row's stages cut the
   tokens and scale the temperature as exact thresholds (radix descents over integer
   histograms) and Gumbel noise of (seed, position, token) picks. The host repeats it bit for
   bit (`ares_sampler::sample_reference`) for the tests ([Sampling](sampling.md)). Under a
   tensor split each device holds a slice of the vocabulary. Only the picks with the eight best
   candidates of a row (80 bytes) and the probabilities a row asks for (168 bytes) reach the
   host.
5. **Commit.** The accepted prefix is replayed into the recurrent state and the page table is
   cut after the last accepted row (`Sequence::truncate`). Drafters and their statistics are
   updated.

### What a step holds

A step is a **round** of generation (the newest token of every generating sequence, with the
drafts that pay) or a **piece** of a prompt.

- **A round** keeps its rows' inputs for the commit and has room for its windows only, so prompt
  rows never share a step with draft rows.
- **A piece** takes prompts by better priority. Half of its rows go to the prompt whose turn it is,
  the rest to those with the fewest rows left, and what one half does not need the other takes
  (`ares_sched::plan`). A prompt's turn is set when it takes its slot, as the prompt rows read until
  then and its own (`ares_sched::Request::turn`): of two that come together the shorter goes first,
  and a long one's turn comes after about its own length of later ones. From there it goes on in
  every step and takes at most about twice as long as alone, while a short one that comes is in the
  next step. A step that holds one prompt, a mixture's pass, follows the same rule from step to
  step (`ares_sched::next_alone`), and short prompts share the time of each pass as well: where
  agents' turns and short prompts both come without end, a long prompt of a mixture can take about
  four times as long as without them. The newest token of every generating sequence rides along
  without drafts, at a token a step.
- **The size of a piece.** A prompt read alone (nobody generates, no other prompt started)
  takes the widest step, `--batch-size` rows, which a mixture may run on VRAM its expert slots
  lend ([Flash-Next's prompts](flash-next-prompts.md)). Once another request waits, pieces stay
  in the model's own memory (`Model::own_rows`, `--ubatch-size`), cut until the measured
  price of a piece is at most `RuntimeConfig::piece_ms` (`PIECE_MS`, 650 ms), from a table of
  the prompts' own steps: to the next whole number of tiles for a model that names them
  (`Model::piece_multiple`: 128 rows for a dense model on one device, a group of a split), else to
  half; a size given up is tried again when its price is old
  ([The price of a step](speculation.md#the-price-of-a-step-is-a-table)). Beside rounds a piece is
  at most `Model::prompt_rows`, where the model's prompt kernels reach their rate: for a dense
  model its widest step. Under a split a step of one group (256 rows) runs without the overlap of a
  second and costs about half as much again a row.
  While nobody generates, a prompt that a piece holds whole makes it smaller where the model names
  its tiles: twice the rows such prompts have left, in whole tiles (`Share::shared_piece`), since
  half of a step goes to the prompt whose turn it is. So a short request's first token does not wait
  for the rows of a long prompt that would fill the piece. Only prompts of the best priority among
  those that can run now count: the planner serves them first, and one of a worse priority would get
  nothing of the smaller step.
- **The widest step of a dense model** (`dense/steps.rs`) has 512 rows, or 1024 where they pay and the
  context leaves the VRAM. `--ubatch-size` names the rows instead.
  - **They need RAM too:** more staged rows, and larger checkpoints where a model has sliding windows. The
    plan takes them only where the engine can lock what it then needs to run (`Planning::ram_to_run`), so
    they never make a load fail that has the RAM for 512 rows.
  - **They come last in the plan** (`Planning::wide_steps`): the context, named or not, the sequences
    and the drafter keep what they have. So a timing never changes how much context a server holds. A
    context nobody names is all that fits, so on a card it fills the step stays at 512 rows; the log
    then says how much context would leave the room. But a second model on the card finds less VRAM. An attention with an indexer gives the free VRAM
    to its near pages, so it has wide steps only where its whole context lies in VRAM.
  - **One device:** where the load measures that the weight products are at least 5 % faster a row
    (`wide_steps`: files whose weights have [gang kernels](kernels.md#gang-kernels)).
  - **A prompt read alone** takes these rows only while the step's price is at most
    `RuntimeConfig::lone_ms` (1 s), else as many tiles as fit and 512 at least (`lone_rows`): a
    request that comes meanwhile waits for the step. Rows the operator names have no such bound.
  - **A split:** for every file on CUDA, where all devices have room. Not on Vulkan, where the 27B
    read 8K tokens 35 % slower with them, nor on HIP, where nobody measured. The plan does not ask how
    long a step takes there, so slow cards hold the VRAM and may not use it for a prompt alone. By layers
    a step goes in groups of 256 rows, and four of them keep the devices busier than two; by tensor it
    goes in two groups that overlap, and two of 512 rows cost less a row than two of 256 (`group_rows`).
- **The floor** (`--generation-floor`, 15 tokens/s by default) is the one setting. While
  prompts wait, every generating sequence keeps that rate and prompts get the rest of the time.
  Generation gets at most half the time, and half whatever the floor while a request waits in
  line for a place (the generating requests give places back; a prompt's request does not).
- **Debts and credits.** A round that overshoots is a credit, so the share holds over time. A
  prompt that one piece completes does not wait for a long prompt's debt if the debt is at most
  one piece: a short prompt's first token comes after the step in flight and one step of its own.
  A burst of short prompts is read in one piece.
- **A model that pauses its wide steps** (`Model::pauses_wide_steps`: a mixture reading a prompt
  layer by layer) reads a long prompt beside generation in a paused wide step: the prompt's rows
  alone, paused once a piece's time has passed, rounds running between. Every expert is then read
  once for the step, not once per piece. Such a step is at most half of `Model::max_rows`, since
  the rounds between need slots it does not borrow. A prompt of more than a piece that waits while
  another's step is paused waits for a pass of its own rather than going in pieces (#165;
  [Flash-Next's prompts](flash-next-prompts.md)).

The scheme is TensorFold's lanes ("a long prompt's step owes the decoders").

<details>
<summary>The share's arithmetic, and its measurements</summary>

The share measures what rounds give a generating sequence: `r` tokens per millisecond of
rounds, the mean over sequences, each round weighing 0.95 of the next. A prompt step of `t` ms
leaves `(f t - riding) / (r - f)` ms of rounds owed (`riding`: the token each sequence got in the
step), never more than `t`. A prompt of worse priority than a generating sequence gets a third
of the time at most ("A prompt of a worse priority beside generation of a better one" in
[experiments/server.md](../experiments/server.md)).

At the floor, a request waiting beside a generation and a 32k prompt got its first token after
68 to 73 s; with half the time, after 39 to 41 s.

Measured 2026-11-12 at loads of 2 to 5, `--parallel 3`, first token seen by the client
(medians of 8 and of 3 requests). "Before" capped a prompt beside a drafting sequence at the
draft window's rows:

| First token of | alone | beside 1 generating | beside 2 generating |
| --- | --- | --- | --- |
| two cards (Q4_K_S, tensor split 0.625 / 0.375): | | | |
| a short prompt, before | 154 ms | 490 ms | 653 ms |
| a short prompt, with pieces | 162 ms | 189 ms | 186 ms |
| 2,000 tokens, before | 1.64 s | 9.6 s | 12.2 s |
| 2,000 tokens, with pieces | 1.68 s | 4.2 s | 4.0 s |
| one card (RTX 4070, IQ2_XXS): | | | |
| a short prompt, before | 327 ms | 674 ms | 850 ms |
| a short prompt, with pieces | 342 ms | 379 ms | 388 ms |
| 2,000 tokens, before | 7.2 s | 17.6 s | 17.2 s |
| 2,000 tokens, with pieces | 7.5 s | 13.7 s | 12.9 s |

A short prompt waits for the step in flight (35 ms at most on two cards), then runs whole. The
generating sequences pay in a pause: on two cards their longest gap went from 57 to 75 ms to
184 ms for a short prompt and 280 ms for a long one's pieces (a piece of 256 rows is 200 to
300 ms); on one card 0.4 s and 0.95 s. Their rate while a long prompt is read fell to 48 and 49 %
on two cards (41 and 47 % on one). A long prompt takes 2.4 to 2.5 times its time alone on two
cards and 1.7 to 1.8 times on one.

With the floor and pieces of two groups (2026-11-23, the 27B at the owner's production
settings, main b8bb506, load 2 to 33; the fork's numbers from "Parallel requests against the
owner's production" in [against-the-fork.md](../experiments/against-the-fork.md)):

| Beside a generating request | before | with the floor | fork |
| --- | --- | --- | --- |
| an 8k prompt, first token | 21.0-21.5 s | 10.6-12.9 s | 15.2-15.5 s |
| a 32k prompt, first token | 124.7-127.5 s | 82-100 s (71-73 s with pieces of up to 1 s) | 59.8-59.9 s |
| the generating request meanwhile | 26-35 tokens/s | 17-20 tokens/s | 21-26 tokens/s |
| its longest gap | 0.38-0.56 s | 0.49-0.94 s (0.56-1.04 s) | 0.51-0.66 s |
| main acb2587 (the new prompt attention), 8k / 32k | 18.6-18.8 / 84.1-87.2 s | 9.5-15.2 / 57.3-59.9 s | |

Prompt and generation used 0.99 of their two rates alone (the fork 0.96 to 0.97). Running a
piece and a round at once on two streams, as the fork's concurrent prefill does, has at most a
few per cent to give over taking turns, so it is not built. Steps of 512 rows cost 0.96, 1.36,
1.77 and 2.16 ms a row at 0, 8, 16 and 24k cells, one group of 256 1.55, 1.74 and 2.21: with
`piece_ms` at 500 ms, as it was then, the pieces fell to one group from about 8k cells.

</details>

### Threads

`ares-runtime` runs the loop on one **conductor** thread and one thread per device. The
conductor owns the bookkeeping (sequences, page tables, the plan, the time model, drafters,
request state) as plain data without locks. A device thread owns its stream and its part of the
model. Per step the conductor hands each device thread one job and gets one result back; the
only place a host thread waits for a device is the device thread's wait for its step's end.

A model plugs in through the `Model` trait (what it is, its split, its page layout, `open` on
each device's thread) and `DeviceModel::enqueue`, which queues a step's kernels and never
waits. A model whose layers wait for experts the host brings serves them in
`DeviceModel::wait`. A model whose device side runs the record's copies and replays says so
(`Model::prefix_cache`, with a checkpoint's bytes per device) and takes part in the prefix
cache.

A synthetic model drives the real kernels for the runtime's own tests and bench: 64 layers of
two q4_K matrices of 5120 x 17408, with sums for the tensor split and hand-overs for the layer
split. Its next token is a pure function of a sequence's own tokens, so the tests check that a
request gets the same text alone and beside 1, 7 and 31 others, with and without speculation,
on every placement.

<details>
<summary>What the threads cost (2026-11-10, the synthetic model, RTX 4070 + RTX 3060)</summary>

These numbers are of a model without attention: they say what threads and hand-overs cost, not
how fast a real model is.

- **The host is not in the way.** The conductor's work is a few microseconds per step against
  steps of 18 to 105 ms; devices idle 1 to 5 us between steps. Under `nsys`, 99 % of
  consecutive kernels start within a microsecond, and the host makes no system call per step.
- A conductor that parks while it waits costs 20 to 50 us per step to wake, so it spins. Pinning
  threads, polling the device and the driver's wait flags changed nothing and are not in the
  code.
- One device: 50.5 tokens/s for one request, 272 for eight, 292 for 32.
- Tensor split (peer access): 67.4 for one, 250 for eight; slower than one device from eight on.
  Without peer access 56.4 and 193.
- Layer split: 43.2 for one, 320 for 32.
- Speculation with a copying drafter doubles one request (205 to 425 tokens/s, 16 layers) and
  gives nothing at eight.
- Through HTTP with 32 streaming clients one device gives 300 tokens/s, as without the server.

</details>

### CUDA graphs

**The dense pipeline's steps of few rows run as CUDA graphs** (`blocks/graphs.rs`). A graph's
kernels run with less time between them: 0.95 to 1.27 us less a kernel on the RTX 3060, 0.52 to
0.65 on the RTX 4070, with about 1 300 kernels a step of the 27B on a device
([kernel-profile.md](../experiments/kernel-profile.md), "Lever 6").

- A step's kernels take new arguments each step, so the part records its blocks at every step
  (recording runs nothing and costs about what launching does) and updates an instance it keeps,
  as llama.cpp does.
- An instance takes any recording with as many nodes, so a piece keeps one instance a shape (up
  to four), not one a row count. An instance holds about 7 KiB of device memory a kernel;
  instances by row count kept 200 MiB on each card for the steps with drafts.
- Blocks are recorded in pieces of 1, 2, 4, then 8, so the device starts on one while the host
  records the next. Graphs run in steps of up to 16 rows (`GRAPH_ROWS`) on one device and under
  a tensor split whose merges push. Prompts, steps in groups and a part that keeps a profile
  launch kernel by kernel.
- Output is bit for bit the launches': `qwen35_device`, `qwen35_device_runtime` on every
  placement, and the 27B's fingerprint on two cards against `qwen35_run --launches`
  (`Options::graphs`). `/metrics` counts the pieces (`ares_graph_pieces_total` and the two after
  it).
- Instances take memory from the driver's own pool, which it keeps until the context closes:
  outside the plan's buffers, inside the headroom the server leaves for the driver
  (`VRAM_HEADROOM`, 256 MiB), 20 to 28 MiB a card at production settings.
- A failed instantiation drops the part's instances and tries once more; if that fails, the
  step ends with the error and the part launches kernel by kernel from then on. The failed
  piece cannot be launched kernel by kernel instead: the tensor split's merges took their
  tokens when it was recorded.
- Making an instance can wait for the device to drain. The 27B's queued kernels need nothing
  from the host, so that is harmless there. A mixture's layers wait for experts the host
  brings, and as graphs they stood still in such a wait, also with the instance made on a
  thread of its own while the host served the store.

**A mixture's decode steps run their layers as CUDA graphs too** (#219, `mixture/part/graphs.rs`),
on a part that routes alone (one device, or each device of a split by layers) for steps of up to
`MAX_BATCH` rows; passes, wide steps, the tensor split's mixer and workers, a part with a profile
and Vulkan launch kernel by kernel.

- The layers are recorded in pieces of 1, 2, 4, then 8, and a piece begins at the layer whose
  n-gram rows the host waits for. The lead (`LEAD_LAYERS`) holds back a piece as it held back a
  layer.
- A piece that no instance takes lets the device run empty first, the host serving the store
  meanwhile (`Flow::enqueue_piece`): an instance is made only where no kernel waits for the host.
  Updates never wait. The conductor's warm-up runs steps of one row and, where it measures the
  prices of steps, of every row count a window can have before the first request, so the
  instances of those shapes are made at load.
- The router's event is recorded in the graph (`Event::record_in_graph`). What follows it on the
  other streams, the copies of the route record and rows to the host and the predictions of the
  next layers' experts, is enqueued behind the piece's launch (`Part::after_router`), and the
  store sees a layer only once that is.
- Bits: `qwen4exp_device`, `decode_layers_as_graphs_change_no_bits` (misses uploaded while
  later pieces are recorded, steps of 8, 4 and 1 rows). `qwen4exp_run --graphs alternate`
  launches and records the steps of one context in turn: recorded steps were 0.4 to 0.6 ms
  faster than launched ones that missed alike (the 35B on the RTX 4070; "Decode layers as CUDA
  graphs" in [`../experiments/qwen4-35b.md`](../experiments/qwen4-35b.md)).

### When a device fails

The error names the device's index, name, driver number and cause (`device 1: NVIDIA GeForce
RTX 3060 (CUDA 1): ...`), whether the part could not be built, a step failed or a thread
panicked (where panics unwind; the release profile aborts). The device named is the one that
failed, not one left waiting for it.

- **Kernels waiting on another device.** In the push path each device's kernel waits on the
  device for the other's flag. A thread that fails writes every flag ahead, over a stream and
  copy engine the waiting kernel does not hold (`Mesh::release_waiters`, from `Links::abort`),
  and repeats until its own stream is idle, since pushes it queued before still run
  (`Mesh::release_waiters_until_idle`). Released kernels add meaningless values in a step
  nobody reads. A mixture's own exchanges are released the same way (`Flow::drain`,
  `ares_cuda::Escape`), serving the store meanwhile (#135). A hand-driven `Session` ends the
  same way: it drains until every stream is idle, closes the exits, and only then frees its parts.
- **Parts that wait for each other.** A part that fails to build tells the model
  (`Model::abandon`), so parts waiting for its measurements go on at once. A part whose step
  failed tells it too (`DeviceModel::step_failed`, also for a panic the model did not see).
- **Host waits.** A host thread of a step never waits in the driver for work that may wait for
  another device. It waits where a failed part or a stalled step ends the wait
  (`Flow::wait_for`, `Flow::wait_until_idle`; #67).
- A thread still running ten seconds after it was told to stop is left behind and the shutdown
  ends.

`ares_runtime::testing::Faulty` makes a model fail on purpose; `qwen35_failure` runs it on two
cards.

### When a sequence fails

A failure is the engine's or one sequence's; only the engine's takes the engine down (#291).

- **The engine's:** a lost device, a kernel fault, a device out of memory, and every error a
  step returns (`ExecError`). A failed step cannot be undone across devices: its links are
  aborted and its waits released. A check whose failure would leave other sequences wrong stays
  the engine's: the page tables (the dense pipeline's checks are of this kind) and anything
  shared.
- **One sequence's:** a check that finds one sequence's state wrong and nothing else (the
  mixture's n-gram feed not at the cell the rows start at; a pass loan met before the paused
  pass read its rows). The part records a `SequenceFault` naming the slot, puts the sequence
  where the step says (its rows are wrong and unused; the others are right) and reports it
  after the step (`DeviceModel::sequence_faults`, gathered into `StepOutput::faults`).
- **One sequence's, for lack of memory:** the place of a checkpoint (`Places::pointer`) whose
  chunk the RAM limit has no room to lock (`PinnedRam::book_checkpoints` says `NoRoom`, #305).
  The part skips the copies into and out of that place and reports a `SequenceFault::no_memory`
  for the slots that named it; the conductor ends their requests with `EngineError::NoMemory`
  (a 507 with `Retry-After`, counted in `requests_no_memory`), as for the K and V beyond VRAM.

The conductor then ends that request alone (`conductor/faults.rs`):

- it commits nothing of the slot's rows (a window of it commits one row, the outcome every
  device waits for), gives up its paused step, drops its drafts;
- it tells the cache to forget it (`Cache::forget_slot`: a restore it waited for, and every
  checkpoint of its state no step with its rows has checked yet);
- it frees its pages and state and sends the request an error ("a check found the state of
  request N's sequence wrong in a step, and the request ended (the engine goes on): ..."): a
  500, or an error object at the end of the stream.

Counters: `requests_faulted`, `checkpoints_forgotten`, `faults_passed_over` (faults naming a
slot whose request was not in the step). Tests: `conductor.rs` and `cache/prefix.rs`
(`HostExecutor::faulting_on`), `qwen4exp_runtime.rs` (a sequence a cell off in One, Layers and
Shared), `qwen35_failure.rs` (a fault one card of a tensor split reports), the server's
`request_fault.rs`.

## What is taken from where

| Source | What Ares takes | Where |
| --- | --- | --- |
| vLLM | Paged K/V, continuous batching, prefix caching by block hash | `ares-state`, `ares-sched` |
| llama.cpp | GGUF, weight and K/V quantization types, n-gram speculation, the shape of many kernels | `ares-gguf`, `ares-quant`, `ares-cuda`, `ares-sched` |
| Piggidragon's llama.cpp fork | Quantized-K/V attention, tensor split with peer-to-peer sums (the push kernel), the attention split, the draft vocabulary as a view, drafter choice by measured gain | `ares-cuda`, `ares-model`, `ares-sched` |
| Strata | Expert tiers in RAM and on the SSD, verify window and commit, sparse attention on index lists and its selection kernels, sampling with a counter-based generator, checkpoints at prefix boundaries, the `qwen4exp` reference | `ares-weights`, `ares-runtime`, `ares-state`, `ares-cuda` |
| TheCodacus' fork | Hot expert slots, router masking, page-locked mapped weights, read-ahead | `ares-weights`, `ares_cuda::HostRegistration` |
| SGLang | Leaf-first cache eviction, the top-k as a list of indices | `ares-state`, the indexer's selection |
| TokenSpeed | Checkpoints of recurrent state under the chained hash | `ares-state` |
| Marlin, ExLlamaV3, LMDeploy, TensorRT-LLM | Weights rearranged at load into the tensor cores' order and decoded in registers; `f16` accumulators folded into `f32` on capped cards; the shape of the attention kernels; bit planes for K/V codes | `ares-quant`, `ares-cuda` |
| FlashInfer | Attention as states that merge (`lse`, `v`), so a head is computed over any split of its cells | `ares-quant::kvhead`, the attention kernels |
| vLLM, SGLang, TGI, TokenSpeed, LMDeploy, ExLlamaV3 (schedulers) | Pages claimed per step with a reservation for the expected output; a queue instead of refusals; prefix pages published as they fill; a context term in the step's price | `ares-sched`, `ares-state` |
| TensorRT-LLM, SGLang, vLLM (suffix decoding) | One n-gram drafter on a suffix automaton shared by all requests | `ares-sched` |
| TensorFold | Lanes: a long prompt's step owes the decoders | `ares_sched::Share` |
| MiniJinja | The chat template interpreter | `ares-tokenizer` |
| Flide | The System One API (`/v1/systemone`), asking a chat model a question and reading it at its labels, exact state forking of a request's questions | `ares-api`, `ares-server`, the conductor's decisions |
| llguidance | The grammar engine on the host, a mask per row applied on the device | `ares-grammar` |
| Run My AI, ik_llama.cpp, Fiddler, ktransformers and others | Direct reads with demand before prefetch, prompts layer by layer in waves of experts, the RAM tier as a cache with admission and protection, slots per layer by need | `ares-io`, `ares-runtime`'s expert store ([Weights](weights.md)) |

AirLLM gave nothing beyond the tiers: reading whole layers per pass is bound by the disk. Notes
on each source are under [studies/](../studies/); the reading of the engines' code, with what
to take and where Ares still copies llama.cpp without a reason, is
[serving-engines-code-survey.md](../studies/serving-engines-code-survey.md).

## Open questions

- **The indexer's cut-off.** Strata's two engines keep different cells at the cut-off. The
  selection kernel has both rules (`SelectionRule::CellBudget`, which every part uses, and
  `WholeBlocks`; `kernels/q4_select.cuh`). Which one the model was trained with is not settled.

## Scope

Why Ares exists, and what it leaves out. Every piece is weighed against these reasons.

1. Control over the features: the engine does what the owner wants (Jev mode, for example).
2. Speed.
3. Parallel requests: llama.cpp is poor at them, and vLLM needs a lot of VRAM.
4. Efficient use of VRAM and RAM.
5. Large mixtures of experts streamed from the SSD: a Q4 or Q5 of a model larger than RAM,
   without a large loss of speed.
6. Room for experiments: prefetchers, drafting and prefill tricks, dynamic pruning.

What comes next, and in which order, is in the roadmap (`ROADMAP.md` on the branch
`docs/roadmap`) and the GitHub issues.

| Rule | What it means |
| --- | --- |
| Output | Greedy output need not repeat bit for bit from run to run. A different token at a near tie is fine; a wrong token is not ([AGENTS.md](../../../AGENTS.md)). |
| GPU classes | CUDA builds and opens only the tested classes: Ampere (8.6), Ada (8.9), Blackwell (12.0); see [Devices](devices.md). Turing has paths of its own in a build that names it (#26). Every other GPU goes through the Vulkan backend (integrated and Intel GPUs, older cards, AMD cards HIP does not reach). |
| K and V beyond VRAM | A property of QSA, which reads a bounded number of cells a row ([Pipelines](pipelines.md)). A model with dense attention keeps the context its devices hold. |
| Code from other engines | Taken and adapted, not rebuilt from their docs; MIT, BSD or Apache-2.0 only ([AGENTS.md](../../../AGENTS.md)). |

Not built, by the owner's decision:

| What | Why |
| --- | --- |
| Saving and loading a conversation's state by name (llama.cpp's `slot-save-path`) | The prompt cache covers it. |
| A separate draft model as a drafter | MTP and DFlash read the target's own states and draft better; no small model shares Qwen4's vocabulary (#23). |
| Stored responses, WebSocket and the chat route's sampler fields on `/v1/responses` | #34 |
| A load's plan asked without loading | #35 |
| A container image | #37 |
| API key roles, a reload of the key file, TLS | #38 |
| Fetching remote image URLs | #39 |
| Inkling 2 Mini | #41 |
| Native decision models with their own calibration | Jev mode lets ordinary chat models answer as decision models (#84). |
