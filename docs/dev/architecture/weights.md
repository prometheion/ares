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
  bring its experts back afterwards, the drafter's layer before the model's, and the first step
  after the pass waits for that layer while the model's layers fill behind it. The model's drafts
  pause meanwhile ([flash-next-prompts.md](flash-next-prompts.md)).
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

**Several SSDs.** A model can have copies on more than one drive (a mirror directory per extra
drive), and the parts of a split model can lie on different drives.

- Every drive has its own queue depth; each chunk of a mirrored file goes to the drive expected
  to deliver it soonest.
- A drive is described by two measured numbers: the time of a chunk alone there and the time per
  chunk when several are. A lone read goes to the drive with the shorter access time; a burst is
  shared by throughput. A drive not measured for a second is tried again.
- The copies must be identical: sizes are compared and contents sampled at open. The price is
  the disk space.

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
