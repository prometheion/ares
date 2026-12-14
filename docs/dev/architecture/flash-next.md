# Qwen3.8-Flash-Next through the runtime

`ares --model <first part of the file>` serves Qwen3.8-Flash-Next like the
27B: the same endpoints, timings and metrics, cancellation, a request that
gives way and comes back, several sequences in a step. The model is
`ares_model::qwen4exp::device::Qwen4Exp`, its parts `Qwen4ExpDevice`.

There is one opening path and one way to drive the parts. Opening goes through
the stages of `device/open.rs` (a part with its token rows, the room each device
has for expert slots, the store's plan with transit, the feed with the pruning
mask and the owners of the experts, the peers and the owner mask): the runtime's
device threads each run them for their own part and meet twice in between
(`runtime/parts.rs`: the plan needs every device's room, the store every
device's slots), the roles' trial runs the first and the last of them on parts
without a store. A step is driven through `Flow` (`device/flow.rs`): the store
behind a lock that a thread waits for only where its work needs the store, and that the
threads that only serve it leave to such a thread (`device/yielding.rs`, #122), the n-gram
rows, the lead of at most six
layers over the route records, the rounds of a wide step's missed experts, the
waits. `Session` steps the model by hand for the tests and the tools through the
same stages and the same flow, from one host thread for every part; it stays a
face of its own, not one over the executor as the 27B's session is, because its
probe stops both devices at every layer and reads both parts (the runtime's
threads would need a barrier for that inside the production step) and the tests
read the logits, which the runtime samples on the device. What only it does: the
tier in RAM locked whole, the experts of two devices divided by a recorded
routing (`SessionOptions::routing`, for measurements), sequences that own their
pages. The model's options are `ModelOptions` (`device/options.rs`), what the
server builds.

**It drafts with its MTP block, from the model file or a file of the block.**
The model's draft head is a block of its own (section 4 of the
[specification](../studies/qwen4exp-architecture.md)): one layer of the attention
kind with its own mixture of 512 experts, two projections that make its input
from the trunk's residual after the last layer and the embedding of the token
behind it, and its own final mixer in front of the model's output head. The
IQ2_XS file carries none; `--drafters FILE` names the file Strata packs it in
(architecture `qwen4exp-mtp`, 889 MB for Flash-Next: 175 MiB of dense weights,
the experts in Q2_0), and `--drafters mtp` reads the block from a model file
that carries its `mtp.*` tensors, or fetches the model's own file of it. `--drafters FILE` takes the model's own MTP
files too (`MTP/mtp-Qwen3.8-Flash-Next-*.gguf` of Unsloth's repository, made by
llama.cpp's converter, since 2026-11-30): architecture `qwen4exp`,
`nextn_predict_layers` 1 and `block_count` one more than the model's, the block
as that last layer under the model's own tensor names (`weights.rs`,
`MtpForm::Named`). What differs from Strata's packing is read where it is: the
two input projections are the two halves of the columns of `nextn.eh_proj`
(the embedding's first; on the device the columns of every row, as the tensor
split cuts a matrix), the final mixer is `nextn.hc_head_*`, gate and up and the
indexer's two projections are tensors of their own, and every norm weight holds
`1 + w` as the model's do. A self-contained variant's own embedding and head
are left: the block uses the model's, as with every file. The server refuses a
file that is no block of this model before a device is touched. `--draft-vocab` is the head view of
every drafter of the model (`blocks/head.rs`): the output head's rows of its
tokens come first, the model's logits in that order. Without a block the model
does not speculate: the n-gram drafter takes part as soon as a model drafter
does and never alone (see [Speculation](speculation.md)).

- *Where it runs.* On the device that holds the output head, in every placement
  (one card; the last card of a split by layers; the card that mixes when both
  work on every layer), as the layer of the shared MTP driver (`blocks/mtp.rs`;
  the layer is `device/mtp.rs` and a part of one layer, `device/part/mtp.rs`)
  that reads the model's output head where it is. Its keys, values and indexer
  keys are pages of its own, addressed through the model's page tables.
- *What it does in a step* is the driver's (see "The MTP driver" under
  [Speculation](speculation.md)), with a lag of one: its cell `i` pairs the trunk's
  residual of cell `i` with the token of cell `i + 1`. In front of every step of
  the model it (1) follows the rows of the step before that count, eight to a
  launch; (2) writes the newest cell of every sequence; (3) for the windows that
  take its drafts goes on from its own residual and its own pick, link after
  link. The keys of the indexer a sequence carries are saved behind the first
  link and put back behind the last.
- *The chain stays on the device.* A link's pick is made by the sampler on the
  device and written into the next link's record, whose embedding the device
  gathers from the rows of the embedding table it keeps (the head view's
  tokens: the whole table without a draft vocabulary, 337 MiB; the vocabulary's
  rows with one); the newest tokens' rows come staged from the mapped file.
  Since 2026-12-06 the kept rows lie in page-locked RAM mapped for the device
  (`PinnedBuffer::mapped`), which a link reads one row of over the bus, and the
  model counts them in what it needs of `--ram`: on one card they took 272.8 MiB
  of the 35B's VRAM (Flash-Next 497 MiB without a draft vocabulary). The
  part of the block sends its steps' records and plans from a ring of buffers,
  so the host enqueues a chain whole and reads the drafts once, when the step
  that only drafts has ended (until 2026-11-17 the host waited for every link's
  pick, because it decoded the next link's embedding). The chains run in that
  step (steps 2 and 3 above, for the sequences that draft; the other
  device threads have nothing to do in it), and the round that verifies them
  is the model's ordinary step of up to eight rows with the drafts as tokens;
  the block does not write again the newest cells its chains wrote. The step
  that only drafts is no step of the expert store (its routing is the block's,
  which leaves out what VRAM does not hold, so the store reads none of its route
  records; it hears the picks as counts when the step has ended, see below),
  and when it has ended the host asks for the rows of the n-gram table that the
  round's rows will need (the newest token and the drafts made), so that they
  are read while the conductor decides. The rows
  that are rejected leave no trace in the recurrent layers, the n-gram
  history and the indexer's keys (`Part::enqueue_commit`, which existed), and
  their keys and values are overwritten.
- *Its experts are a drafter's layer of the tiers* (since 2026-12-06, #192), layer 0 of
  the expert store in front of the model's layers (`LayerSpec::drafter`). It gets its
  slots as any layer does (one in every round of a slot per layer; a pool of its own
  where its experts are of another size), and they hold what the chains use: a link
  routes with the router's pruning, rule skip, from the bytes of the layer's slot table
  at the start of every link (`ares_expert_present`, `PartPrune::drafter`), so a pick
  without a slot in VRAM is left out and the others' weights are renormalised, and the
  chain never waits; the device counts every pick of the router (`ares_expert_count_picks`),
  and when the step that only drafts has ended the host hands the counts to the store
  (`ExpertStore::drafter_picked`): heat of the layer, by which promotions bring its
  experts from RAM into VRAM between steps, and reads into RAM, as guesses, of the picks no
  tier holds. While a step that only drafts runs nothing of the layer is evicted and the
  VRAM tier gives up no piece of memory (`ExpertStore::drafting`, `shrink_vram`): the links
  read the slots their table names. Before, all of
  its experts were resident in a pool of their own outside the tiers (675 MiB of
  Flash-Next's Q2_0 block, 2.49 GiB with the Q8_0 experts of the model's own `shared-Q8_0`
  file, 432 MiB of the 35B's on one card), and on one RTX 4070 the 35B decoded 7 % and read
  prompts 17 % slower with its block than without (#192). Until 2026-11-16 the block had
  the slots of a layer once before, but a link that missed waited for the store (5.4 to
  8.1 ms a link); it leaves the expert out now. The placement counts the block's other
  tensors with the rest of the drafters' bytes on the device that takes the head
  (`Options::drafter_bytes`, since 2026-11-30), where it used to give the head's card a
  range as if the block took nothing. The block's layer never misses, so transit (the
  slots a wide step's misses pass through) is sized by the other layers' slots, not by the
  block's larger experts (since 2026-11-30; before, Unsloth's Q8_0 block made every
  transit slot on its card 5 MiB instead of 1.4, about 0.5 GiB more). A split by layers
  counts the inbox of the residual on every device after the first (two parcels of a step's
  rows, 640 MiB with steps of 8192 rows), both since 2026-11-30; before, the head's card ran
  its layers with 1.6 GiB fewer slots than the split balanced for (with the Q8_0 block: 31 %
  of its layers' experts in VRAM against 42 % on the other card;
  [`two-small-cards.md`](../experiments/two-small-cards.md); with both counted 38.5 against
  38.9 %, which on the RTX 3060 x4 + RTX 4070 put two more layers on the slower card and was
  not faster there). The estimate still leaves out transit (about 0.2 GiB a card); the load
  lists each device's ledger. Until 2026-11-16
  the block had the slots of a layer (111 in VRAM and 73 in RAM of its 512
  experts with both cards on every layer, 260 and 146 with a range of layers
  each), and a link took 5.4 to 8.1 ms while most of them were in no slot.
- *The policy is the conductor's.* The price of a step by its rows and of a
  chain by its links is
  measured when the engine starts, and those steps find no expert in a slot: with
  the block loaded they gave 35.5, 49.4, 93.0, 77.0, 97.5, 133.5, 111.3 and
  122.5 ms for one to eight rows and 15.6, 3.3, 4.7, 6.3, 7.7, 9.0 and 10.1 ms
  for one to seven links (2026-11-15, both cards on every layer, load average 20;
  a step of one row takes 22 ms once the tiers hold a text's experts). Until
  2026-11-15 a price was corrected only by a step of its size that ran, so the
  one-row price came down to what it is and the others stayed where they were
  measured, and a window of two rows at 49 ms and a link never paid against a
  row at 22 ms; since then a size that has not run for 256 steps is tried
  again at the price of the row that runs (see "Prices that stay true").
  Started
  without that measurement (so that the table fills from the steps that run) the
  server did draft: the block's links were accepted 115 times of 176, 51 of 73
  and 21 of 29 for the first three on German and English prose and Rust (the
  fourth: 7 of 18), a link took 7.5 to 8.1 ms while most of the block's experts
  were in no slot, and the rows that verify waited for experts of their own (135
  outside a slot and 167 ms waited a step with windows of eight rows, where a
  step of one row misses 6 to 37). It was not faster for it, the measured steps
  no longer filled the tiers with what a first text finds there, and a first
  chain that ran while experts were missing left a price that kept every later
  one from being chosen. So the server measures at the start as for any model,
  and the windows' prices are taken again when the tiers are filled.
- *The window* is four rows unless `--window` says otherwise (2 to 8): a row of
  this model routes to experts of its own, so a rejected draft costs what a token
  costs.

*Drafts change no token.* On made-up models, in every placement, a sequence
writes with the block what it writes without, token for token: greedy, with
drafts of the n-gram drafter that are accepted, with `"draft": false`, and sampled with
a seed (`tests/qwen4exp_runtime.rs`); the block's chains are the CPU reference's
from the same cells (first links 33 of 33, 18 of 18 and 32 of 34 in one run of
the three placements). The block starts from the device's residual after the last
layer, which is not the reference's to the bit, and a row past the dense limit
then reads another block where two blocks' scores lie within a few hundredths of
each other: with a chain at every step two first links in 38 did so (1.6e-2 and
2.9e-2 apart). Such a link is held to the reference's draft from the other block
(`Reference::swap_blocks`), which it is (#171). Two sequences that share their steps part from what each
writes alone at a near tie, with the block and without it (the reference has the
two tokens 0.003 apart at a spread of 1.5): what a row's sums are depends on the
shape of its step, drafts or not. On the real file the comparison is made with
every miss uploaded and none computed by the CPU, whose arithmetic is not the
device's: 64 greedy tokens and 48 sampled with a seed were the same with and
without the block on both cards (2026-11-15; 110 drafts verified, 73 accepted,
the links 29 of 32, 18 of 29 and 12 of 18). With the CPU serving misses, as the
server runs, two runs of the same request differ at near ties without any draft,
so nothing can be said there beyond the first sentence of an answer, which the
server's test pins.

**Which runs give the same bits** (#73, measured 2026-12-03 on the local cards with
`examples/qwen4exp_bits.rs`: IQ2_XS, the tiers filled from the usage profile, a prompt of 256
tokens in steps of eight rows and 150 tokens one a step, the logits of every step hashed).

- *The same bits*: steps of up to eight rows (the decode kernels) with every miss uploaded
  (`Serve::Stream`). A text gives the logits of its first run when it is read again after
  `Session::restart` in the same slot, after other texts there (whose experts the tiers then
  hold instead of its own), and in another process; split by layers and with both cards on
  every layer (in four processes each, the texts in several orders). What a run reads that depends on the run (which tier holds an
  expert, when an upload lands, what a slot held before) changes no sum: the decode
  kernels add a row's experts in the order of the expert numbers and wait for one that is
  not there; a sequence that starts in a slot starts from zeros (`Arena::clear_starting`);
  the expert-kernel probe's choices are a matter of speed only (since #147). A GPU test holds
  a text after another in the same slot to the bits of the text alone on a made-up model
  (`tests/qwen4exp_device.rs`, `a_text_after_another_in_the_same_slot_gives_the_same_bits`).
  The differences #73 reported (KL 0.0097 to 0.042 for the texts after the first in one
  process, 2026-11-16) came from the store: a layer that refilled its free slots between
  steps (`refill_reserve`) took the lowest numbers it had given up, and from 2026-11-10 to
  2026-11-22 a number whose slot `rebalance` had moved to another layer still named that
  slot, so two layers wrote their experts into one slot and a step read the other layer's
  expert. That happens when a second text moves heat, and with it slots, between layers.
  From a36d379d (2026-11-22) the number had no memory behind it and the same path crashed
  the process instead (an upload into slot `u32::MAX` of the pool, `experts.md`, "Slots
  between layers"). `Tier::retake` (2026-12-03) fixes both: the layer takes back exactly
  the slots it freed. (The mechanism is read from the code's history; a build of before
  2026-11-22 was not run again.)
- *Other bits, accepted* (the owner's rule of 2026-11-23): the CPU computing misses (its sums
  are not the device's: two runs differ by KL 0.006, top-1 96.8 %, on 1000 tokens), and a wide
  step, whose rounds of experts add into the rows with `red.add` in the order the experts
  arrive (KL 0.0065). The runtime tests judge only the first two tokens of an answer whose
  prompt ran in wide steps by the reference (`WIDE_JUDGED` in `tests/qwen4exp_runtime.rs`):
  later tokens of the made-up models' answers fell beyond a near tie, in wide steps in some
  runs and not in others, with and without the CPU's share, and with q4_K and q8_0 in steps
  of eight rows too (there in every run, at the same token). Whether that is a near tie of
  the routers that the bound of one layer does not cover or an error of a kernel is open
  (#158).
- *The same bits between loads* with both cards on every layer since 2026-12-08 (#167): a
  device owns the share of the experts its slots are of both (`Placement::owner`), and the
  slots follow the free VRAM at load, which moved the share in its seventh digit between
  processes; an expert that changed owner was summed into the other device's partial, and the
  merge added the partials in another grouping. The share is now taken in 64ths
  (`SHARE_STEPS`, about 190 MiB of a 12 GiB card), which the free VRAM of two loads does not
  move unless it lies at the edge of a step: on the two local cards two loads give every step
  the same bits (`qwen4exp_bits --spread pinned --hashes`), but a process that holds a CUDA
  context and 64 MiB on one of them moves the share by a step or two and the bits from the first
  step on. Owners that hold across such loads would be kept with the split the server keeps
  under `--cache` (#167 is open for that). Split by layers there is no such division.

**A step that has to wait for experts.** The experts a layer needs are known
when its router has run, so a step cannot be enqueued whole and left alone:
an expert that is in no slot is brought (uploaded, or computed by the CPU)
while the device waits for it, and the host that brings it must still be
running. What was chosen:

- A device thread enqueues its part layer by layer and stays at most six
  layers ahead of the route records the store has handled. A host that went
  on would fill the driver's queue, block inside a launch and then no longer be
  able to bring the expert its device waits for; the session found that, and
  the number is the session's.
- The store has one owner at a time and sits behind a lock that no thread waits
  for in a step. Whoever finds it free serves it for all parts (hands over the
  records that arrived, polls reads and copies), and whoever does not goes on.
  A thread serves it whenever it would wait: for the lead, for the rows of the
  n-gram table, and for the end of its step. For that last one the runtime has
  a hook, `DeviceModel::wait`, where it used to block in the driver; the
  default still blocks, and `picked` tells the device with the head what was
  picked, so that the rows of the n-gram table for the next token are read
  while the conductor still decides.
- The first part to reach a step begins it for the store, the last to end it
  ends it. A part that fails makes the others give up, and a step that stands
  still for 30 s ends with an error that says what it waited for (`Flow::check`:
  30 s since its wait began and since anything of the steps last moved, a layer
  enqueued or followed, an upload or a read the store finished, a pass's rows
  handed on, rows of the n-gram table read; the lend waits hold the store and
  count from their start).
- The conductor sees none of this. It dispatches a step and collects it when
  every device has ended; a step that misses experts is a longer step, and
  cancellation and new requests are handled between steps as for any model.
  The only protection of other sequences is the planner's: a prompt is read
  in pieces of up to `Model::prompt_rows` rows (for this model its whole step,
  `step_rows`: 512 rows on this machine), each with the newest token of every
  generating sequence riding along, and the share owes the generating
  sequences rounds for the time a piece took. A piece of 512 rows of a long
  prompt takes 2 to 2.5 s (3.5 to 4.5 s before the misses went through transit,
  see "Transit, measured") against 22 ms for a step of one row, because every
  row routes to experts of its own; 0.9 s of it is the layers before any
  expert. So the token that rides along with a piece comes after that time, a
  request that arrives while a lone prompt is read waits that long for its
  first step, and the rounds owed between pieces go at a token each.
  Where the model reads a prompt layer by layer (`Model::pauses_wide_steps`),
  a long prompt beside generating sequences is read as such a pass instead of
  in pieces: the prompt's rows alone, at most half as many as the slots can
  lend for, paused between two micro-batches once `RuntimeConfig::piece_ms`
  has passed, the rounds owed to the generating sequences running between its
  pieces (the pass keeps its loan of VRAM meanwhile, so the rounds find fewer
  expert slots: a loan leaves a layer a row's picks and the free slots,
  `ExpertStore::scratch_floor`). A pass of all the rows the slots could lend
  for (21k) stalled the rounds between its pieces in 3 runs of 4 ("a step
  stood still ... the store waits for 7 to 9 experts"), half as wide in none
  of 4, the prompt of 21k rows in 38.5 to 40 s beside the generating request. Measured on the test machine (one RTX 4060 Ti, IQ2_XS, `--ram 24G`,
  2026-11-23, load below 8, two rounds each): an 8k prompt beside a generating
  request 61.8 and 62.1 s before (alone 10.2 s; pieces that read the experts
  again each), 16.6 and 16.8 s with the pass (alone 10.4 and 9.8 s), the
  generation keeping 19.4 and 19.5 tokens/s (the floor of 20; 26 before, of
  40 to 53 alone), its longest gap 1.0 to 1.2 s; a 16k prompt 113 s before,
  29 to 31 s with it. The pass's pieces took 510 to 560 ms, the rounds between
  them 330 to 500 ms; the rounds' rate fell from 0.059 to 0.040 tokens a
  millisecond while the pass held its loan.
  Taking the missing experts of a step's rows apart, to let the rows that have
  theirs run first, is not built.

Both placements work through the same code. By layers, the second device
receives the residual through the runtime's links; with both cards on every
layer the two parts exchange partial results in memory they write to each
other, and the runtime builds no path (`Split::Shared`). Page tables follow the
conductor's updates (a part keeps a mirror of them in page-locked memory and
copies the ranges that changed), K and V and the keys of the indexer live in
the pages the runtime allocates (`Frame`'s layout, 13.9 MiB per 1000 cells on
the card with the attention layers), and the logits of the wanted rows stay on
the device for the sampler.

**What the plan decides.** Where the layers go (`--split tensor` or `layer`, by
default both cards on every layer when each can write the other's memory), the
context, and the RAM. The dense parts take 2.9 GiB on the first card and 0.4
on the second; what the cards have left is slots for experts. The context
costs slots; without `--context` it is the model's own (the owner's rule of
2026-11-22, for both models; 262 144 cells for Flash-Next) as far as its keys
fit, see below. Its K and V lie
in page-locked RAM as sequences grow into them, all but those of the first pages that pay to
stay in VRAM by a measurement at load (see "K and V beyond VRAM" below, `worth::near_pages`), and
the indexer's keys of
every page in VRAM. A context named with `--context` (for all sequences
together, so it may be larger than the model's own: four sequences of 131 072
cells are `--context 524288`; a request still holds at most the model's own)
is placed the same way (the owner, 2026-11-24), and refused when its keys do
not fit beside the fewest slots the layers need. Of the model's own context the
keys may take at most half of the room above those slots (`plan::key_pages`,
`plan::KEYS_SHARE`): a card of 4 GiB holds the keys of 104 448 of the 35B's
1 048 576 tokens, and the plan says so (`plan::ContextPlan::why`).

**The context follows the RAM** (the owner, 2026-12-06; `plan::KvRam`,
`plan::ContextPlan::new`). Where K and V lie is a property of the attention
kind, read from the file (`plan::AttentionKind::of`: an indexer's budget of
cells, `<architecture>.attention.indexer.top_k`, makes it indexed), and not of
the pipeline: a dense model with indexed attention (Qwen4-27B) takes the same
plan with no tier of experts. Without `--context` the K and V of the model's
own context take no more of the free RAM (`--ram`, or what the machine has
available less its headroom, less `plan::RUN_RAM` and the prompt cache's floor of two checkpoints; `plan::KvRam::new`)
than the tier of experts leaves (its want as the store books it, `tier_want` in `ares-model`:
the experts and the MTP block's with a sixteenth, less the slots the devices' room holds of
the experts each device owns, counted in slots in RAM, which round each matrix up to blocks of
the file and add one (for the small experts of the test models half as much again: until
2026-12-13 they were counted as slots in VRAM, and a tier of such a model missed experts that
the tests read from RAM), every expert counted once when the
devices share every layer, and never less than the store's floor below: until 2026-12-13 a
tensor split counted every device as able to hold every expert, two devices with room past their
shares wanted nothing, and the store refused the 64 MiB that was left), and at least half of
it (`plan::KV_RAM_SHARE`): of the 35B's own 1 048 576 tokens, the RTX 4070 at
`--ram 8G` holds 385 024 (3.90 GiB of K and V in half of the 7.81 GiB the engine
may lock), at `--ram 4G` 187 392 (2026-12-06). A dense model has
no tier and gives K and V all of it. The plan says which bound held
(`plan::Bound`, the `context:` line of the log). A named context whose K and V
take more than that share loads with a warning that says what is left for the
tier and the prompt cache (`plan::KvRam::verdict`); one whose K and V the free
RAM cannot hold beside the tier's floor (its staging slots and two slots of every layer, the MTP
block's too, which it never gives up) is refused (they are required memory, and a request that reached them would
end with a 507). The numbers above were measured before the plan took the store's want (it
took the experts without a VRAM slot, 2.5 GiB less on the 35B at `--ram 15G`); with it the
default context at `--ram 8G` and `4G` stays half of the free RAM, as the tier wants more. The
dense loader (`load/dense.rs`) reads the attention kind too: its pipeline has no far pools yet,
so it keeps K and V of an indexed attention (a dense Qwen4) in VRAM, its whole context, whose
rows past the indexer's dense limit read the cells the indexer selects (Q7). What a dense
pipeline needs to use it: the attention kind of its file, the K and V of a far
page over its devices (`per_page`), the pages whose keys fit in VRAM, and its
pools opened with `near_pages` (`ares_model::blocks::far`).

What fits of the model's own must be at least 8192 tokens (`plan::ContextPlan::too_short`);
a context named with `--context` may be smaller (a small machine may leave its
RAM to the experts) and fails only where its keys or its K and V do not fit. Options that mean nothing for the
model are errors that name them: `--shares`, `--draft-vocab`, more sequences than the eight rows of a
generating step (`--parallel`), and `--window` without a drafter or beyond
the eight rows of a step that verifies. `--drafters mtp` with a file that carries no block takes
the model's official one, where the file is of a model the table knows
([models-by-name.md](models-by-name.md#the-drafters)).

**K and V beyond VRAM** (`blocks/far.rs`, 2026-11-22). Flash-Next's attention
reads what its indexer picks: past 2051 cells a row reads 512 blocks of 4
cells and its tail, 2.2 MB of K and V a layer with `q8`, whatever the length of
the context. So the K and V of a long context can lie in RAM and cost a step
only the cells picked from there, where every page of K and V in VRAM is
expert slots fewer: the model's own context took 3.56 GiB, a fifth of the
slots, and decode was 11 to 22 % slower for it ("What the second card is
for"). One mechanism serves both the context beyond VRAM and the VRAM it gave
the tier. Until 2026-12-06 the K and V of the first pages stayed in VRAM, up to
a thirty-second of the room for slots; since then (the owner's design: the
VRAM is the experts') only page 0's did, which the page tables name before a
driver writes them (`Options::near_pages` is at least 1), and the K and V of
every other page lay in RAM whatever the context; a short turn after a history
of 30k tokens was 32 % slower for it (#195). What that costs a step and
gives the tier is measured in
[`../experiments/qwen4-35b.md`](../experiments/qwen4-35b.md).

**Near pages by a measurement at load** (the owner, 2026-12-06; #195 option (b), the first
input of #211). The load measures on every device with attention layers what a cell of K and
V costs a decode row's attention from page-locked RAM against VRAM (`near_price` in
`runtime/near.rs`: the decode attention of the model's geometry over a context four times
what a row reads, once with the table naming the pool and once the same bytes in host memory,
as `crates/cuda/examples/far_attention_bench.rs` does), and what an expert's upload takes
there; no timed launch or upload finds host memory in the device's caches (a write of 128 MiB
of VRAM before each), as a step's far cells do not (Vulkan on NVIDIA caches host memory in L2
and measured RAM several times too cheap without it, [vulkan.md](vulkan.md)). `ares_runtime::worth::near_pages` weighs them (since 2026-12-14 by value per byte, #211: see the next paragraph): a page in RAM costs a decode row
`128 x far_cell x layers` where the row reads all of it (a context within the indexer's dense
limit, 2051 cells), and `dense_limit / n` of that at a context of `n`; its VRAM as expert
slots spares a row `page bytes / expert bytes x used / count` misses (a layer's average pick
rate, more than the coldest slot's), each at the price of a miss where it is served from
(`worth::vram_gains`, review 1): an upload where the tier of experts in RAM holds all it wants,
and for the share of its want the RAM does not hold (`KvRam::tier_held`, beside the K and V of
the context) a read of the expert from the drive besides, at the rate the load measures on the
model's file where the tier is short (32 MiB at random places from four threads, as the
self-check reads; a read of 2 MiB at 3 GB/s is about 0.7 ms against an upload's 85 us, so on a
machine short of RAM, #194, a slot spares several times more and fewer pages stay near). The
heat of the experts counts as even, so the drive's share of the misses is not understated, nor
the gain. Where a device's slots beside page 0 and the keys hold every expert of its layers,
the VRAM of its first pages spares no miss (its slots' `worth::Curve` is flat there), and those stay near. A
page in VRAM pays at contexts up to `dense_limit x cost / gain` tokens, and that many of the
first pages stay near, at least page 0 and at most half of what is left above the slots' floors
once page 0 and the indexer's keys of the context wanted have their room, the keys counted at
the share they are fitted with (`plan::near_room`, `plan::NEAR_SHARE`): so the near pages never
shorten the context the outlook names (review 1: counted at a share of 1 while the keys were
fitted at `KEYS_SHARE`, they cut the 35B's own 1M context to 807k to 1006k tokens on a card
with 2.6 to 3.4 GiB above the floor). The costs and gains of all devices count, and the pool
takes one number: the runtime books far pages by page (`FarPages::first`). Zero pages beyond
page 0 is a result the log says as such. A model without experts gains nothing from the VRAM
and keeps as many as it has room for (the dense pipeline takes the same call once it has far
pools). The load says what it measured and decided (`plan: near pages of K and V: ...`, with
what the tier holds and the drive's rate); the outlook (`ares setup`, the self-check) measures
nothing and counts page 0 alone.

**By value per byte** (#211, chunk I, 2026-12-14; `crates/runtime/src/worth.rs`,
`server/src/load/qwen4exp/value.rs`). The load reads the usage profile before it plans
(`value::usage_heat`) and prices each device's expert slots layer by layer: a slot holds the
`n`th hottest expert the device owns of a layer and spares its expected picks a decode step
(the layer's share of the heat times the experts a row picks) times an upload, and on a machine
whose RAM holds only part of what the tier wants also the pick of the expert it would push out
of RAM to the drive (`worth::vram_gains`). The slots of all layers of a device make one curve
(`worth::Curve`: what the best bytes of slots spare), and a near page beyond page 0 takes its
VRAM from the coldest of them; it stays near while what it spares in attention over all devices
(`worth::KvPages::gain`: the cells a row reads of it, all within the indexer's dense limit and
`read / length` of it beyond) beats what its bytes spare as slots (`worth::near_pages`, one
number for the pool, since the page tables are shared by all layers and devices). With no profile
yet every expert of a layer counts as picked as often as any: the coldest slot is then the
average one and the pages near are those of the rule before. With a profile the coldest slots
of peaked layers spare little, and more pages stay near. A slot of a layer takes that layer's
expert size in the file (`value::layer_experts`; the 35B's are of three sizes), and a layer keeps
a row's picks, which the curve holds first. The load logs per device the pages near and what the
last page and, in this model of the slots, the last slot of a layer spare (`plan: near pages of K
and V by value per byte: ...; per device: ...`); the split the store planned per layer follows
the load (`device N: the expert store's VRAM slots per layer, layers F on: [...]`). Near pages per layer
would need the attention kernels to take a near per layer instead of the table's far bit: not
built. The locality of the indexer's picks (page 0 and the system prompt read more than the
rest, the picks a step repeats) is not measured yet: a page counts as read evenly with its
sequence, so the near pages are a measurement of the prices with an assumption of the reads.

- *Where a page is.* The K/V group of the attention layers keeps the converted
  entries of pages `0..near` in the pool on the device as before, those of the
  pages from `near` on in a **far pool** in host memory: one range of address
  space per device part, an array of slots per layer, page `p` in slot
  `p - near`. The device's table names such a page with bit 30
  (`ares_cuda::FAR_ENTRY`) and that slot; the conductor's entries stay page
  numbers, and the part translates them (`kv::Group::device_entry`). The
  attention, append and convert kernels take the far pool of a layer next to
  its converted pool and read the same bytes from either (`conv_entry` in
  `attn_layout.cuh`): the arithmetic is the same, so is the output. The
  indexer's pooled keys of every page stay in VRAM (the block scores read all
  of them), and so do the exact entries of the tile formats. The MTP block's
  K and V (one layer, `q4`) lie where the model's do since 2026-12-06: its
  part opens a far pool of its own (`MtpBlock::open_far`), which the flow locks
  with the parts' (`Flow::far`), and the load counts them in the K and V
  beyond VRAM that it says `--ram` must hold (`mtp_page_bytes`). Before, the block kept all pages in VRAM:
  720 MiB with its keys for the 35B's context of 1 048 576 tokens on one
  RTX 4070, 128 MiB since.
- *Which pages are far.* The pool hands out its lowest free page first
  (`PagePool`), so a sequence's cells lie in VRAM up to the `near`-th page of
  the pool and in RAM from there on: the first sequence of a fresh pool has its
  first `near` pages in VRAM (`worth::near_pages`). Where only page 0 is near,
  every sequence's K and V lie in RAM, and its newest cells are written over
  the link (12 x 1088 bytes a decode row: nothing).
- *Memory.* The far pool is address space (`MAP_NORESERVE`), of which pieces
  of about 64 MiB over all layers are locked and mapped for the device
  (`cuMemHostRegister` with the device map; a device must read registered
  memory at its host address, which `PinnedRam::context_region` checks) as the
  sequences reach them, and given back when no page in use lies in a piece any more,
  keeping one piece spare. They are booked in `--ram` as required memory ("K/V
  of the context beyond VRAM"), above the tier of experts: a running sequence
  cannot do without its cells. Far pages
  that only the prompt cache holds rank as prompt cache, the lowest (the
  owner's answer of 2026-11-22; see "Host memory"): they leave the devices first
  when it must give memory back, into RAM where it has room and otherwise
  nowhere, and a piece is unlocked once no page in use lies in it. Such a page
  never waits for the drive: a long request leaves hundreds of them at once
  (490 after a prompt of 80 507 tokens), and with a wait for the writer to free
  a buffer of RAM for each (up to a quarter of a second) the conductor ran no
  step and answered no command for half a minute while the next request
  waited (seen in the merge check of 2026-11-23; `cache/tests.rs`
  `far_pages_that_find_no_room_in_ram_are_dropped_without_waiting_for_the_drive`).
  None of them is the prompt cache's floor: they rank below the tier of
  experts as all of the prompt cache does (the owner's order, #200). From
  2026-11-25 to 2026-12-06 one request's worth of them was (`Books::far_keep`),
  so that the next turn of a conversation found its pages; with page 0 alone
  near that was all of a request's K and V (1.33 GiB after 128k tokens of the
  35B, up to 10.4 GiB at its own context). What a next turn costs now is in
  [`../experiments/qwen4-35b.md`](../experiments/qwen4-35b.md). The flow
  keeps the books of which pages the tables name (and which a transfer
  brings in), and the conductor locks the pieces the step reaches before it
  hands the step over (`Model::before_step`, `Flow::before_step`,
  `Flow::lock_far`): page-locked memory does not change inside a step ("When
  page-locked memory changes" in [`host-memory.md`](host-memory.md)); a step
  with far pools that was not prepared so fails. When the
  limit has no room the tier's allowance already leaves it
  (`PinnedRam::set_context_target`) and the tier gives pieces up then, with no
  step running. Since 2026-11-25 the conductor has the pieces locked before it
  writes a step, from the pool pages in use (`Model::make_room`), so that the
  prompt cache can give way after the tier and a request ends when nothing
  more can go, instead of the step failing ("Room before a step" in
  [`host-memory.md`](host-memory.md)); and the prompt cache's floor keeps the far
  pages one request can hold, so that a conversation's next turn finds them.
- *Prompts.* Every row of a prompt reads the cells of its own pick, so a wide
  step that read the far pool in place would cross the link once per row. A
  step on lent VRAM (a prompt read alone, "Large prompt steps on lent VRAM")
  copies a layer's far entries that its sequences reach into the loan behind
  the layer's append (`Scratch::far_stage`, up to the far pool's size, which
  the slots lend with the step's scratch) and reads them there; each byte
  crosses the link once per layer and step. A prompt read layer by layer
  (a pass, "Flash-Next's prompts layer by layer") keeps the copy in its loan,
  first in the largest piece, sized for the far slots the pages in use reach
  (`PassLayout::new`; the most rows of a pass are those that fit beside a copy
  of every far slot): each micro-batch brings it up to date behind its append,
  the first of a layer with every far slot its rows reach, each later one from
  the first page its own rows wrote on (`Part::pass_stage`), so each byte
  crosses the link about once per layer and pass. Measured on the two local
  cards (2026-11-23, IQ2_XS, `--ram 8G`, the model's own context, 146 pages
  near, a prompt of 80 507 tokens in passes of up to 32 768 rows, load 4 to
  8): 97.0 s with the copy, 202.4 s reading the far pool in place. Steps of the
  parts' own scratch (pieces of prompt while another request waits, decode)
  read in place.
- *Scratch.* With the model's own context a row's block scores take 4 bytes
  per block of 262 144 cells, 256 KiB; the scratch held them for every row of
  the widest step, so a step on lent VRAM cost a quarter of a GiB more per
  thousand rows and the slots lent for fewer rows (2048 against 4096 with a
  context of 66 560 on the two development cards). A step scores and selects
  its rows 256 at a time (`SCORE_ROWS`) into one buffer since.
- *The prefix cache.* Pages in the pool are pages, near or far: a copy on
  write, a page that leaves for RAM or the drive and one that comes back move
  their far entries with the driver's copy between any two addresses
  (`Stream::copy_any`). The RAM level copies a far page; adopting its memory
  without the copy is open.

**The RAM.** The tier of experts is a user of the one RAM limit (`--ram`,
`PinnedRam`): elastic, with a priority above the checkpoints, so the limit
minus what the engine needs to run (the step buffers and the parts'
page-locked buffers, 19 MiB) is the tier, as far as the experts that have no
VRAM slot can use it. The number of RAM slots is what that gives: with the
default limit (half of the RAM the machine has available when the server
starts) and 22 GiB available, 10.9 GiB, 7 970 experts. Before this change the
tier was a third of the available RAM, at most 8 GiB, whatever the RAM limit
said, and the page-locked buffers of the parts were outside the books.

**Files in any type.** Some matrices of the model are multiplied with values that are
not quantized: the stream mixers' (down, up and inject of every half block, and the
mixer in front of the head) and the n-gram block's key and value projections, which the
reference multiplies in f32. Files store them in any of the 28 weight types: Swift's
IQ2_XS in BF16, Unsloth's UD-Q4_K_XL in Q8_0 (the 194 mixer matrices of 10240 by 320 are
644 MiB there, 2425 MiB as F32). They stay on the card as the file stores them, and every
product with them decodes each weight as ggml does and sums in f32
(`kernels/weight_value.cuh` has a decoder per type):

- *Steps of up to eight rows.* The fused read of a mixer (`ares_q4_read_down`,
  `ares_q4_read_up`) copies the matrices' bytes into shared memory with 16-byte `cp.async`
  copies, whatever the type and the alignment of its blocks, and decodes them there: the
  float types, nine quantized types with a decoder of four values inlined (Q8_0, Q4_0, Q4_1,
  Q5_0, Q5_1, IQ4_NL, Q4_K, Q5_K, Q6_K: `kernels/q4_reads.cu`, which takes nvcc some 100
  seconds), and every other type through a decoder chosen by the type at run time (inlined
  for all 25 types the module took five minutes to compile). `inject` is read with `down`
  where their types agree (the 35B stores them as one Q8_0 tensor), else by its type. Each
  block multiplies the weights it copied with every row of the step, so a window of drafts
  reads them once; the first launch has as many blocks as the device keeps at once (the
  driver's occupancy), and each copies as many of its rows at once as its share of the shared
  memory holds. A read of the 35B's shape (four streams of 2048, rank 256, Q8_0) takes about
  19 us on the RTX 4070 and 31 on the RTX 3060 instead of some 46 and 80
  (`examples/mixer_read_bench.rs`; `dev/experiments/qwen4-35b.md`, "The stream mixers"). Where
  one reader takes all three matrices (`up` of the type of `down`, as the 35B's UD-Q4_K_XL
  has them), the one launch keeps as many blocks of the first on a multiprocessor as the first
  launch does (its registers; on Blackwell it does not, `Q4Kernels::reads_in_one_launch`)
  and the device holds every block of the second launch at once, the two can be one launch;
  they are where a probe at load found that faster for the mixers' types and the step's rows
  (`Q4Kernels::measure_read`, logged; on the RTX 4070 one row of Q4_K and Q5_K is a tie)
  (`Q4Kernels::read`, `kernels/q4_read_one.cuh`): the second launch's blocks follow the
  first's in one grid, start the copies of their rows of `up` as soon as the device
  starts them, and wait for a count the first's blocks raise in the stream's counters
  (`Stream::counters`), so the second launch's fixed cost and the gap between the two go;
  its bits are those of the two launches. The
  sums run in an order that does not depend on the type and with the multiplies they fuse
  named (`fmaf`), so a matrix gives the bits of its decoded copy in F32 (the inlined
  decoders round `d * q + m` twice, as ggml does on the CPU) and a row read alone the bits it
  gets beside others. The separate kernels and the n-gram block take `Kernels::matvec_exact`,
  the float decode kernel with a decoder per weight: its sums run in the order of the float
  kernel, so a matrix gives the bits its decoded copy in F32 gives, except for the last bit of
  a weight of a type with an offset (`d * q + m`, which the device may fuse; Q4_1, Q5_1, Q2_K,
  Q4_K, Q5_K).
- *Wide steps.* The tile kernel of the matrix's type with the rows converted to f16, as the
  float matrices of a wide step have it (`Part::wide_float`).
- *Experts in a float type* (F32, BF16): the decode kernels multiply their weights as stored,
  in f32, and so does the CPU; the many-row kernels of a wide step hold them as f16, where a
  weight beyond 65504 would be an infinity. A file's experts are not read at load (a
  streamed model's would all have to be), so the store looks at the bytes of such an expert
  when it reads one (`ExpertStore::check_values`, one pass over a read's bytes, set up in
  `feed.rs`). A wide step gives such an expert to the CPU's share, which computes it as
  stored, where the store has a CPU half and the expert lies in the RAM tier (the store's
  `wide_split` keeps it there, #166: a step of 20 rows with every expert of layer 0 beyond f16
  gave the reference's logits within 5.2e-4). So the tier wants a slot for every expert of
  a layer of such types, also for those VRAM holds, in each device's share of the layer
  under a tensor split (each share has its own CPU share), and the staging beside them
  (`Layout::ram_wanted`); the copy a fill's read leaves in RAM of such an expert that VRAM
  holds is kept there (`refresh_worth` gives it its heat, not the worth of a copy); the floor of 64 MiB hid this for small models until #292 made the
  floor the store's own. Where it cannot (every miss streamed, or the expert only on the
  drive), no round of the wide step computes the expert, and the sequences whose rows picked
  it end with an error that names the expert, its layer and its largest weight (`misses.rs`,
  `Misses::beyond`, a `SequenceFault` each through `Feed::fault`), where it computed
  infinities before (#76). Only their requests end: the step goes on for the others, and the
  engine serves on (`a_wide_step_that_picks_an_expert_beyond_f16_ends_only_its_request`). The
  warm-up's measuring steps are wide too: there a fault fails the start, naming the expert. Until
  2026-12-14 the refusal failed the step, and the runtime took every error of a step for a
  failure of the devices (`Conductor::fail`). A path for the rest (the decode kernels eight
  rows at a time) is not built; no file in use has float experts.
- *The router* stays F32 as the files store it; a router in another type is decoded to F32
  once at load (the draft block's file has BF16), four bytes a weight.
- *The n-gram table* may be of any type whose block divides its rows of 160 values (the
  floats and the 32-value types): the device decodes the fetched rows value by value.

**A layer with fewer slots in VRAM than a step picks.** A decode step of eight rows can
pick 80 experts of a layer, and the store used to give every layer that many slots in
VRAM and eight free, so that every miss of a step could be uploaded without evicting
another pick. With the experts of UD-Q4_K_XL (3.0 MiB a slot in VRAM) that is 12.3 GiB
per card on one card or with both cards on every layer (each card holds a share of all 48
layers), and the plan refused. Where the CPU computes misses (every `--serve` but `stream`), a card
whose bytes do not hold that many now gives each of its layers as many slots as they hold
(at least a row's picks, `StoreConfig::vram_floor`), and the RAM tier keeps a row's picks
beyond them for the CPU. Until 2026-12-06 the floor in VRAM was a row's picks and the eight
free slots, and each layer's floor in RAM the step's picks and the free slots less its VRAM
slots, so that the two tiers of a layer held a step: with the CPU the store keeps no slot
free between steps (`ExpertStore::kept_free`), and the CPU takes the RAM slots of the experts
it has done for those still to be read (#71), so neither is needed. The old floors refused
Qwen4-35B-A3B on a card of 4 GiB (1.32 GiB of slots against the 1.14 its bytes had), and
under a limit of 6 GiB its RAM tier could not give up 5.8 GiB for K and V. During a step an upload
takes only a slot whose expert the step did not pick (`SlotSet::room`), the misses beyond
those go to the CPU whatever the cost model said, and the VRAM tier never evicts a pick
(`SlotSet::keep_picks`; it used to, as a last resort that the old floor never reached).
The refusals name the limit: the card, the slots its bytes hold per layer and what a
layer needs, or the RAM the floors need (then `--ram`).

**The prefix cache** (`crates/model/src/mixture/resume.rs`, on the
shared slot block). Flash-Next takes part as the 27B does, with the levels in
RAM and on SSD; what differs is what a checkpoint and a page hold:

- **A checkpoint** of a device is the slot of its part (the convolution
  windows and delta-rule matrices of its recurrent layers, the carried keys of
  its indexers, the n-gram history); on the device of the MTP block, the
  block's slot (its indexer's carried keys) and its carry (the residual of the
  sequence's last row that counts, which the block's next cell is paired
  with); and on the device that holds the n-gram layer, what the n-gram feed
  knows of the sequence: its position and its last two tokens, from which the
  rows of the table that its next tokens need are found. That part is the
  host's: it is written into the place when the save is queued and read from
  it when the restore is, so it travels with the place to RAM and to the drive.
- **A page** is the K/V entries and the pooled keys of the part's attention
  layers and of the MTP block (whose pools are its own buffer, with the
  same page numbers): a page copy copies all of it, a page goes to the host
  and back with all of it, each group's entries in the form they have.
- **A replay** writes neither K and V nor pooled keys: the K/V append skips its
  rows, and the indexer kernel leaves out the blocks of a segment with the
  record's replay flag (bit 4, the runtime record's; `StepRecord::mark_replay`
  for the records the part builds itself). Its rows advance the recurrent
  state, the indexers' carried keys, the n-gram history and the feed as a
  prompt's do. The MTP block's cells of the replayed rows are cached too (the
  sequence that computed them had the same tokens up to the end of the
  replay), so the block follows a replay with its carry alone.
- **The MTP block one token behind.** The block's cell `i` pairs the
  residual of cell `i` with the token of cell `i + 1`, so the last cell of a
  page is written one step after the page is full, and only when the sequence
  goes on. A sequence that stops at the end of a page leaves the block's last
  cell of it unwritten, and the block settles that page all the same (else it
  would keep an exact slot of `q4` for as long as the page is cached); a
  sequence that resumes at a page boundary writes that cell into the cached
  page while its tile is exact, and reads it without writing once the tile is
  converted (a block row whose tile is converted reads and writes nothing).
  Only drafts can differ by it; the model's own cells are never written behind
  its sequence's end.
- **A DFlash drafter after a replay.** The drafter keeps nothing in a
  checkpoint or a page: its ring (the keys and values of the fused taps of a
  slot's last positions) is its own and is not saved. A replay runs the
  model's layers, so its rows have their taps (the mean of the four streams
  before each target layer), and the drafter injects every row of a step into
  the slot's ring, replay rows included; it reads no segment flag. A segment
  that does not continue the cells the ring holds (a new sequence, a sequence
  resumed from the cache) starts the ring again at its first row
  (`Drafter::begin_step`). So after a hit the drafter drafts from the replayed
  rows and those after them, which are right; the cached rows before the
  checkpoint, which nothing replays, are not in its context until the ring has
  filled again (keeping the ring in the checkpoints is open). Only drafts
  depend on it.
- **The order** in a record: the commit of the step before (with the n-gram
  feed's settling of the windows), the MTP block's following of that step,
  the freed pages and the tables, then the saves, the page copies and the
  restores, then the chains and the rows; a record that only drafts does its
  copies too.
- **The split of two devices on every layer** is measured at each load (the
  read times of a stream mixer decide the mixer and its share of the
  recurrent heads), and the state of a sequence is laid out by it, so the
  fingerprint of the state on SSD covers it. With `--cache` the server keeps
  the split it measured for a model on its devices next to the stores
  (`<model>.split`) and places the model with it again; without that a
  restart measured another split and found nothing on the drive. Within one
  load every placement takes the split the first one measured.
- **Memory.** A checkpoint of the IQ2_XS file is about 112 MiB over the two
  cards in `f32` (36 recurrent layers of 48 value heads of 128 x 128; the
  MTP block adds its carry of 40 KiB and its indexer's 1.8 KiB). The places
  are the prompt cache's, the lowest user of the engine's page-locked RAM:
  the tier of experts has the allowance first, and the cache in RAM holds what
  the tier leaves. With a full tier the cache has nothing beyond its floor:
  two checkpoint places, booked before the tier (the server's plan counts them
  among what the engine needs, and refuses a limit too small for them), which
  hold the last checkpoint of a conversation and the one its request resumed
  from, so the next turn resumes from the first and another turn of the same
  history from the second, each replaying only the rows after it; with
  `--cache` also 16 pages that state passes through on its way to the drive and
  back. (Before the owner's decision of 2026-11-16 the floor was there only
  with `--cache`, and without it a hit replayed every cached row; until
  2026-12-06 it was one place, #198.)
- **Measured** 2026-11-16 with the server (`real_cache.rs`): Swift IQ2_XS on the
  RTX 4070 and the RTX 3060, both on every layer, `--ram 8G --context 20480
  --parallel 2 --cache <dir>`, a conversation of 660 facts and two questions
  (9851 prompt tokens in its second turn), time to the first token of the
  second turn; two runs, loads 6 to 10 and 5 to 7:

  | Second turn | First token after | From the cache |
  | --- | --- | --- |
  | Computed from nothing (a server that never saw it) | 25.1 s; 31.8 s | 0 |
  | From the cards | 0.65 s; 0.68 s | 9827 tokens |
  | After two other conversations took the pool | 1.15 s; 1.18 s | 9728 tokens, 68 pages from SSD, none from RAM |
  | After a restart of the server | 2.28 s | 9728 tokens from the drive |

  Every reply was the one of the server that never saw the conversation. RAM
  held what the tier left the cache, its floor: one checkpoint place (118 MB)
  and 1.9 MB of pages, so the pages that left the cards went on to the drive
  and came back from there. With `--ram` large enough for the tier and the
  cache, they come back from RAM (`qwen4exp_prefix.rs` shows it on a made-up
  model).

## Qwen4-35B-A3B

Qwen4-35B-A3B is the same architecture (`qwen4exp`) at other sizes, and nothing of the
model's code or kernels is tied to Flash-Next's: every size is read from the file's
metadata (`Config::from_gguf`). The 35B's: 40 layers of width 2048 (Flash-Next 48 of
2560), 16 attention heads (24), 32 value heads of the recurrent layers (48), 256 experts of
which 8 are used (512 and 10), experts and the shared expert 512 wide (640), the streams'
low rank 256 (320), n-gram rows of 128 values (160) in a table of 160,003,584 rows, a context
of 1,048,576 (262,144). With experts 512 wide the downs of its quants are K-quants (Q5_K,
Q6_K), which Flash-Next's files never had: the CPU's kernels take them through the decoded
path, the device's as every type.

What its files differ in, read since 2026-12-04:
- **Merged products.** llama.cpp's converter of the time stores products that read one
  input as one tensor, the rows of the first then those of the second: `attn_qkv_gate`
  (query, key and value, then the output gate), `ssm_beta_alpha`, `hc_attn_down_inject` and
  `hc_ffn_down_inject`. The weights take either form; the halves of a merged tensor are views
  of its rows (`Table::matrix_pair`), so the device uploads the bytes the file has.
- **The MTP block in every quant**, as layer 40 (`nextn_predict_layers` 1, `block_count` 41,
  the per-layer arrays one entry longer). The configuration keeps the model's 40 layers
  (`Config::n_nextn`), and `MtpForm::Named { in_model }` reads the block from the model file;
  unsloth's `MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf` holds it alone. As a model by name the 35B
  drafts with it by default (`Named::mtp_by_default`), weighed at the first load with a
  setup as Flash-Next's block is; as a file only when asked (`--drafters mtp`). The table's
  quants are of unsloth's revision of 2026-12-07 (252c8a4e), with the new block; a file of
  the revision before (85a51187), which the table takes too, carries the older block, which
  was slower than none on one 12 GiB card: by name it drafts with none by default, and the
  load says so ([`models-by-name.md`](models-by-name.md),
  [`../experiments/qwen4-35b.md`](../experiments/qwen4-35b.md)).
- **The n-gram table in a part of its own**, the second of every quant, the same file for
  the quants of one table type (IQ4_NL, Q5_1, Q8_0, BF16): it is read row by row as on
  Flash-Next, never in VRAM and never whole in RAM: a token's rows come from the drive
  through a cache of 16 MiB of rows (`ModelOptions::row_cache`), which the engine counts in
  `--ram` as memory it needs to run (since 2026-12-06). llama.cpp can take the table from
  another file (`--ple`); Ares reads it from the model's own part.
- **Its vocabulary** names the pre-tokenizer `qwen4` (Qwen3.5's words, and a word that is a
  token is that token, `ignore_merges`), and makes `<think>`, `</think>`, `<tool_call>` and
  `</tool_call>` control tokens, which a reply writes as their text
  (`chat::preserved_tags`). Its template writes thinking without white space around the tags
  (`<think>...</think>answer`, `<think></think>` for none) and a tool's result as a turn of its
  own; the model writes `</think>` the same way.
- BF16's file stores the shared experts' gates as `[2048, 1]` where the quants have `[2048]`
  (`Table::vector_or_column`).

How close the device is to the reference, layer by layer and over all of them, is in
[`../experiments/qwen4-35b.md`](../experiments/qwen4-35b.md): each layer as close as
Flash-Next's, the difference over all layers four times as large.
