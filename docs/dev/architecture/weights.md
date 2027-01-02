# Weights

A model's weights are held one of two ways, and no third:

| Kind | Where | What gives way when it does not fit |
| --- | --- | --- |
| Dense | everything in VRAM, on one device or split across several at load by the split planner, from the VRAM ledgers, each device's measured memory bandwidth and the measured link ([devices.md](devices.md)). No dense weights or layers go to the CPU. | the context; else the model is the wrong one for the machine, or a mixture is used |
| Mixture of experts | the dense parts in VRAM; the experts spread over VRAM, page-locked RAM and the SSD, following the routing | the expert tiers. An expert a token needs that is not on the GPU is computed on the CPU or streamed to the GPU, whichever a measured cost model says is faster, in a pipeline beside the GPU's work. No setting says how many layers keep experts on the CPU: tiers are sized from the memory budgets and filled from what the router picks. |

**K and V beyond VRAM** belong to the mixture's indexed attention, which reads a bounded number
of picked cells per row past the indexer's dense limit. Every page's pooled keys stay in VRAM;
the K and V of the first pages stay there as far as the load measures that they pay
(`ares_runtime::worth::near_pages`), and the rest lie in page-locked RAM (the far pool,
`crates/model/src/blocks/far.rs`), on CUDA and on Vulkan ([vulkan.md](vulkan.md), "The far
pool"). A far page costs a step only the cells picked from it. A model with dense attention
keeps the context its devices hold ([overview.md](overview.md#scope)).

## LoRA adapters

`crates/model/src/lora.rs` reads adapters in llama.cpp's GGUF format
(`convert_lora_to_gguf.py`): `general.type = "adapter"`, `general.architecture` equal to the
model's, `adapter.type = "lora"`, an optional `adapter.lora.alpha`, and pairs of tensors named
after the model's with `.lora_a` / `.lora_b` (also `.lora_a.weight` / `.lora_b.weight`); a tensor
ending in `_norm.weight` is ignored. aLoRA files (`adapter.alora.*`) are refused by name, since
their adapter applies only to its invocation tokens. Every pair is checked against the base model
file's tensor name and shape before a device opens. Its values are dequantized to plain `f32`
rows and `alpha / rank` (when `alpha` is named and not zero) is baked into `B`; a missing or zero
alpha leaves the pair as stored. The adapters, their starting scales and a fingerprint of each
file (which does not include the starting scale) are kept in `LoraSet` beside the model. Once
every device part has uploaded its slices, the dequantized host copies are dropped, so they do
not stay in host RAM for the model's life. Every pair must have been bound to at least one
device matrix; an unbound pair refuses the load by name instead of being dropped silently.

- **Runtime delta, not merged weights.** A product adds `scale * B (A x)` after its own result
  (`y += B (A x)`), so an adapter's scale can change per request without a reload or a new
  upload: a step's record holds one scale per adapter and row, the nodes of draft trees included
  (`RecordWriter::lora_scales`). `Mat::lora` indexes a `LoraGroup` in the device weights
  (`DeviceWeights::lora_groups`); the arena places the adapter's `A` and `B` slices beside the
  model's weights, cut the same way as the matrix under a tensor split (rows of `B`, columns of
  `A`). `B` is stored transposed in the arena (rank rows of `n_out` values) so threads along the
  output read it coalesced. The embedding table stays on the host, so `token_embd.weight` has its
  own `lora_embed` pairs (`A` one row of rank per token, `B` stored as rank rows of `n_embd`
  values), placed only on the part that gathers the embedding table. A tied output head uses the
  same pair, transposing its sides for the matrix product; an embedding adapter therefore also
  applies to the tied head, as merged weights would, rather than as an unmerged PEFT adapter would.
  The down projection of SwiGLU reads a plain `f32` activation (`hidden_f32`) when it is adapted,
  and a mixture's fused stream mixer gives way to the chain of products when one of its matrices is
  adapted: two devices that share every layer need the fused read, so with an adapter on a mixer
  matrix the auto spread keeps the layers apart and `--spread tensor` is refused by name at the
  plan.
- **Merged tensors.** The real files of the mixture store some pairs of matrices as one tensor
  (`attn_qkv_gate`, `ssm_beta_alpha`, `hc_*_down_inject`), which the loader cuts into two
  `Matrix` halves. A half remembers its name and the row of the tensor it starts at
  (`Matrix::name`), and the adapter's pair, which covers the whole tensor, is cut to the rows of
  the half before any split of the half's own (`Arena::lora_group`).
- **Scales per row.** The conductor resolves each request's `lora` field (or the model's global
  scales when the field is absent or empty) against the adapters, resets omitted adapters to
  zero, and writes one `f32` per adapter per row of a step into the step record (header words 46
  and 47; [`RecordView::lora_scale`]). Requests in the same step may therefore use different
  adapters and scales. The host skips adapters whose scale is zero on every row of a step
  (`RecordView::lora_active`), so a loaded but unused adapter launches no low-rank kernels. The
  output head's delta reads the scales of the wanted rows named by the record's list of picked
  rows (`lora_add_picked`, offset by a pass micro-batch's first row); a layer split's group
  offsets its rows by the group's first row (`lora_add_rows`).
- **The prompt cache.** A request's chain root extends with the LoRA configuration's words
  (`ares_runtime::lora::lora_key`: each adapter's file fingerprint and the scale the request
  applies, with `0.0` and `-0.0` the same), so K/V pages and recurrent checkpoints of one
  configuration never match another. The chain root is accepted as a valid parent when a first
  page comes back from RAM or the SSD. Changing a global scale or the `lora` field is a
  different chain and computes its prompt again.
- **Kernels and backends.** CUDA (`crates/cuda/kernels/lora.cu`, its own `lora.fatbin`) and
  Vulkan (`lora_rank`, `lora_add`, `lora_embed_add`, `hidden_f32`) implement the rank product,
  the output addition, the embedding addition (reading the row's token through the step-record
  accessors) and the SwiGLU multiplication. Rows are on grid.x (folded over x and y on Vulkan)
  and the output blocks on grid.y/z, so no row count caps at 65535, and the transposed `B` is
  read coalesced along the output. `lora_rank` writes a `rows * rank` scratch buffer sized for
  the largest rank the model loaded (in the frames of lent VRAM too: a part keeps the rank in its
  options, `LoraSet::rank_only`); `lora_rank` runs a block per row and eight ranks, a warp each
  (a workgroup per row and rank on Vulkan), so the few rows of a decode step spread `A` over the
  device; `lora_add` and `hidden_f32` read and write the product's
  output in place. A gated norm whose output projection is adapted writes the post-norm f32
  values as well (to the same buffer the delta reads), in both dense and mixture pipelines.
- **Memory.** Every device part places the sliced `A` and `B` matrices of its own weights as
  `f32` rows in its arena (the embedding table's pair is placed only on the part that gathers
  the embedding), and keeps a low-rank scratch of `max_rows * max_rank` `f32` values: 16 KiB at
  rank 4 and 1024 rows a part, and 512 KiB at 32768 rows. The step record grows by 4 bytes per
  adapter per row of the step, plus any alignment padding. Keeping the matrices as `f32` trades
  VRAM for kernels that need no type decoding and a scale that changes without re-uploading
  them. The planners count them: `Estimate::footprint` adds the pairs of the blocks a device
  holds (a pair counts whole on every device with a share of its block, an upper bound under a
  tensor split) and the temporary to the weights and the step, and the mixture's `layer_bytes`
  and `head_bytes` measure the same arena (a sizing arena, which counts the pairs without
  building them) so the experts' slots and the pages are planned after the adapters. The step
  prices the conductor measures (`measure_prices`) carry the adapters' starting scales on every
  row, so they include the deltas as the model serves with them. Measurements on the 27B are in
  [`experiments/lora.md`](../experiments/lora.md).
- **What is refused by name.** aLoRA files (`adapter.alora.*`), routed experts
  (`*_exps.weight`) and their router (`ffn_gate_inp.weight`), non-2D tensors, the convolution
  taps (`*.ssm_conv1d.weight`), the n-gram table (`per_layer_token_embd.weight`), and the MTP
  block for any `nextn_predict_layers` (both pipelines draft through records of their own,
  without the step's per-row scales) are refused at load rather than ignored. The load logs the
  adapters, pairs and largest rank.
- **Limits.** Norm weights are not adapted. Drafters from their own files are not in the base
  model file, so adapter pairs naming their tensors are refused as absent from the model. A
  mixture whose mixer matrices are adapted runs its stream mixers through the chain of separate
  products, so two devices cannot share those layers (a tensor split there is refused by name).

## Expert tiers

Experts live in VRAM, page-locked RAM or on the SSD (`ares-weights`, used by
`crates/runtime/src/expert_store/`). How Flash-Next fills and uses them is in
[experts.md](experts.md).

- **Heat.** `ExpertHeat` counts routed picks with decay, seeded from the usage profile an earlier
  run wrote (which also fills the tiers at the start and their empty slots while idle:
  [experts.md](experts.md), "The usage profile of the experts").
- **Election.** A `SlotSet` per layer and tier elects the hottest experts and re-elects every few
  tokens, with a margin against thrashing and a cap on swaps. A swap hides the evicted expert at
  once and shows the new one when its data has arrived. On a synthetic workload whose topic
  changes every 500 tokens, re-election serves 79 % of picks from a tier of a quarter of the
  experts, where a tier filled once serves 29 %.

### A drafter's experts are in the tiers and never waited for

A layer of the expert store can be a drafter's (`LayerSpec::drafter`); a model's MTP block is
one.

- Its slots are planned as any layer's, but its steps run on the device alone, a chain of links
  the host neither waits for nor reads before the step ends.
- A link leaves out a pick with no VRAM slot (the router's pruning, rule `skip`, from the layer's
  slot table), so the layer never misses: it takes no transit, reads nothing ahead and keeps no
  free slot.
- A VRAM loan for a prompt read alone takes the drafter's slots before the model's; promotions
  bring its experts back afterwards, and the model's drafts pause meanwhile
  ([flash-next-prompts.md](flash-next-prompts.md)).
- After a step that only drafted, the store learns its picks as counts
  (`ExpertStore::drafter_picked`): heat, by which promotions bring its experts into VRAM, and
  reads into RAM of what no tier holds. While such a step runs, nothing of the layer is evicted
  (`ExpertStore::drafting`).

### A row that verifies a draft waits for the file only while it is worth it

`crates/runtime/src/expert_store/windows.rs`, in the miss path of every model with experts in
tiers.

1. The model tells the store a step's verify windows and each row's worth
   (`ExpertStore::set_windows`, from the record's row worth: for row `k` of a window, the chance
   that the drafts up to its own are right times what a token costs at the rate the round was
   chosen for).
2. A window's first row is its sequence's newest token and gets every expert it picks, wherever
   it is. A later row verifies a draft the next step can verify again.
3. An expert that only the file holds (or whose read is on its way), picked only by such rows,
   costs its layer a read unless the layer waits for the file anyway. It is read while the rows
   a missing expert would leave behind (in each window the lowest row that picked it and the rows
   after it) are worth more than the read, which is then charged to them; so a row that would
   wait for many reads is left after a few.
4. An expert not read is claimed by the CPU, which adds nothing to the rows' sums. Those rows and
   every later row of their window are *left*: the model says so (`DeviceModel::rows_not_exact`)
   and the conductor accepts no draft from a window's first left row on. The rows before stay
   exact, since a row depends only on the rows before it, so the text is the text without drafts.
5. An expert whose rows are all left needs no work, wherever it is.

A store without a CPU half leaves nothing, and neither does a step whose record gives no row
worth. What a row was left without is read into RAM as a guess for the next steps
(`StoreConfig::read_left`): a left row's token is most often the next round's first, which
routes to the same experts and would otherwise wait for them alone in its layer. Measurements
are in [speculation.md](speculation.md).

### Pruning, a fourth level

A router pick whose expert only the file holds may be left out, or another expert a tier holds
may stand in, so the step does not wait for the drive. The router of a decode step does it on
the device right after its top-k (`ExpertKernels::route_pruned`, `ares_cuda::Prune`); off unless
asked (`--expert-prune`). See [experts.md](experts.md), "Pruning as a fourth level".

## Reading from the SSD

`ares-io`; the expert store and `qwen4exp`'s n-gram rows read through it.

- Experts are read in place from the GGUF at `offset + e * stride` with direct I/O through
  `io_uring`, into buffers the caller provides (a GPU backend's page-locked staging buffers).
- Demand reads go before read-ahead, which is cut into chunks and can be cancelled or promoted.
  A drive takes at most four prefetch chunks of 512 KiB at once, two while a demand chunk is
  there (`ares_io::Config::prefetch_depth`, Run My AI's rule).
- `qwen4exp`'s wide steps submit all of a layer's reads at once, into staging slots beside the
  RAM tier ([flash-next-prompts.md](flash-next-prompts.md), "Wide steps"). Its steps of eight
  rows read ahead what the next layers' routers, applied on the device, predict
  ([experts.md](experts.md), "Reading experts ahead of their router").
- Before reading a file directly, the reader writes back the file's pages that are only in the
  page cache and waits (`fdatasync`): btrfs with compression returned zeros, with success, for
  ranges written moments before while their writeback ran, and the CPU then computed experts of
  zeros.
- A read that comes back short before the end of the file is read on from its last whole block
  until its chunk is whole; one that brings nothing sixteen times in a row ends as a short read,
  an error.

**Several SSDs.** The files of a model can have copies on any number of drives (`--model-copy`,
`ares_io::ModelCopies`), and the parts of a split model can lie on different drives. The readers
of the experts and of the n-gram table spread their reads over them.

- Every drive has its own queue depth. A chunk goes to the drive expected to have it first: the
  bytes at the drive and the chunk's own, at the pace the drive has shown lately.
- A drive is described by what was measured of it: the time of a chunk that had it to itself
  (chunks below 256 KiB apart, which take the access time and not their share), and the time
  between the chunks that come back over their bytes while several are there. A lone read goes to
  the drive with the shorter access time; a burst is shared by throughput.
- The numbers of a drive count whole until a second after the last of them; then the drive counts
  as twice as fast with every second while nothing is at it, so a slower drive is tried again with
  one chunk after a while, a far slower one seldom. A drive that is silent for longer than its pace says is late by at least that and
  gets no more while another answers.
- Where the best drive is at its depth, another takes the chunk only if it has it before all
  drives together are done with what waits: a slow drive does not hold up the end of a burst.
- Demand goes before prefetches on every drive, as with one.
- A copy made by hand is checked at the load: its size, its GGUF header (every byte before the first tensor)
  and samples (64 KiB at 16 places, 4 KiB at 1024). A copy on a drive that is read already is left out with a warning; a
  file without a copy is read where the model is.
- A copy that fails a read, or is found cut, is dropped for the rest of the load and the read is
  made from another (`Reader::dropped_copies`; the server warns within 20 s). The model's own file
  is one of the copies here. Only the last copy's errors reach a step. A drive that never answers
  holds the reads it has until the kernel gives up on them (30 s for NVMe, and then a reset): the
  step's own limit of 30 s comes first and ends the running replies.
- In a directory without a copy Ares makes its own (`ares_io::OwnCopy`): a sparse file with the
  offsets of the model's, which holds the experts and the n-gram table, and a record beside it.
  - It is made in pieces of 256 KiB on a fixed grid of the file. The scheduler asks a copy only for
    a read whose pieces are all ready, so the gain grows with the copy.
  - A piece is ready once it was written, synced, read back from the drive and found to have the sum
    of what was read from the model. The record keeps the sums, what the copy is of (path, size, time
    and a sum of the header) and the copy's own times when it was last left. Only if the copy still
    has those times do its pieces count at once at the next load: nobody wrote to it since. Otherwise
    each is read and compared first. Damage of the medium that leaves the times as they are is not
    found, as in the model's own file.
  - On btrfs the file is made without copy on write: compressed, it would be read through the page
    cache.
  - `ares_io::Copier` fills it, a thread at the lowest priority with up to four reads at once, once the model is loaded: batches of
    16 MiB, in the order of `ExpertStore::drive_order` (experts no tier holds by heat, then the rest),
    asked again every 20 s, then the table. While the readers or the steps move (and 250 ms after) it
    rests after each batch for so long that reading it takes at most its share (`CopierConfig::share`)
    of the time of the model's drive, by the pace the readers measured of that drive under load. Its
    own read there waits behind those of the model, so the time it took says nothing of what it costs
    them. The copy's drive is not spared: without the copy it gives the model nothing. But no
    read goes to it while a batch is written, and the writer waits for those that are there: a QLC
    drive lets reads wait for its writes, and the steps with them.
  - It takes the place of a model's file that fails reads only when it is complete.
  - It starts once the load that is served is chosen (`Loaded::start_copying`), not in the loads that
    compare drafters or ways to spread the model. An unload asks it to stop first and waits 200 ms for
    it at most, after the model's memory is free: the drive may take seconds to answer. A thread left
    behind ends by itself, and a load of the same file in the process takes the open copy over
    (`OwnCopy::take_turn`): its copying begins when that thread is done.
  - 64 of the recorded pieces are compared with the model at every load, as size, time and header do
    not prove its bytes. Why a copy is thrown away is a warning. A piece that the model's file does not
    give is passed over.
  - A copy of which a read failed is left out, and its record says so: the watch over the reads writes
    it within 20 s, else the end of the copying at the unload, each without holding the model. The next
    load then compares the copy and writes again what cannot be read.
  - A copy that another model of this server has open is refused at once; only another server's lock is
    waited for, 5 s for all copies of a load.
- What each drive gave, and how long its reads took, is in `/metrics` (`ares_drive_*`) and in the
  step profile.

<details><summary>Two NVMe drives, measured (2026-11-10)</summary>

Reads of 1.44 MiB (one `qwen4exp` expert) from a 14 GiB file mirrored on the development
machine's two NVMe drives: 1.66 and 1.36 GiB/s for each drive alone with 8 to 64 reads in
flight, 2.9 to 3.0 GiB/s for both. With 8 in flight the median read takes 3.8 ms against 6.1 and
8.3 ms; a lone read takes 1.4 ms, the faster drive's time.

</details>

## A mixture's prompt, layer by layer

A long prompt uses most experts of every layer. Run in chunks of rows through the whole model,
it fetches them again for every chunk, from the SSD or over PCIe from RAM. Computing a layer for
all rows before the next layer starts fetches each expert about once per prompt. Every engine
that streams experts found this the largest effect on long prompts (Run My AI: 954 GiB read for
a 4k prompt in batches of 16 tokens without it, about one read per expert with it; TheCodacus:
16 to about 300 tokens/s on a 16.7k prompt; not reproduced here). Flash-Next reads long prompts
this way, as a pass that can pause between micro-batches, with a layer's misses through transit
([flash-next-prompts.md](flash-next-prompts.md), "Long prompts layer by layer").

## Bookkeeping from the engines that stream experts

`ares-weights`; the sources and their numbers are in
[moe-offload-survey.md](../studies/moe-offload-survey.md). The numbers below are from a
synthetic workload with the properties the sources report (locality in time, changing topics,
early layers that route by the token), not from a model.

| Piece | What it does | Used by | Measured (synthetic) |
| --- | --- | --- | --- |
| The RAM tier as a cache in front of the SSD (`SlotSet`, `GuessQueue`) | a demand read gets a slot at once, a guessed read only when started; experts routed or predicted for the current token are protected; slots can be given back to the memory books and taken again | the expert store | 34 % fewer reads per token and 20 % less waiting with 4 reads in flight (58 % and 44 % with 8) against re-election only. Nearly all of it is reading guesses at all; protection removes evictions of experts in use, late victim binding is worth about 1 %, admission alone gains nothing. |
| Slots per layer by need (`split_slots`) | a tier's bytes go to the layers by what the next slot gains, with a margin and a cap on moves | the expert store (`tier.rs`, `balance.rs`) | served share 0.70 to 0.72 at 32 slots per layer, nothing at 16. At small budgets it takes slots from the early layers, against the sources' advice; a weight for how badly a layer is predicted is not there. |
| The lookahead distance as a measured setting (`Lookahead`) | from read time, layer time and recall per distance, the distance with the least expected waiting, starting at two layers | Flash-Next's feed (`mixture/feed.rs`) | |
| A table from the last tokens to likely experts (`TokenTable`) | for the first MoE layers, which router prediction cannot reach; 104 bytes per entry for 4 layers of 8 experts, built from recorded routing | nothing yet: it needs a recording tool and a measurement on a real model | first layers served 0.69 instead of 0.39 with 527 entries |

## Hashed-row tables

For models with n-gram embedding tables (28.8 GB for `qwen4exp`) the row ids follow from the
last tokens on the host. The reads are issued when the token is known and collected before the
layer that needs them, behind a row cache (`ares-io`; `qwen4exp` does this).
