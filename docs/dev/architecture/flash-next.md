# Qwen3.8-Flash-Next through the runtime

`ares --model <first part of the file>` serves Qwen3.8-Flash-Next like the 27B: the same
endpoints, timings and metrics, cancellation, requests that give way and come back, several
sequences in a step. Qwen4-35B-A3B takes the same path ([below](#qwen4-35b-a3b)).

The model's pipeline. The expert store is in [`experts.md`](experts.md), prompts (wide steps,
lent VRAM, passes) in [`flash-next-prompts.md`](flash-next-prompts.md), the order of
`--ram` in [`host-memory.md`](host-memory.md), Vulkan's side in [`vulkan.md`](vulkan.md).

## Code map

| Piece | Where | What it does |
| --- | --- | --- |
| The model | `ares_model::mixture::Mixture` (`mixture/runtime.rs`), generic over the backend (`MixtureGpu`: CUDA, Vulkan) | What the runtime drives; its parts are `MixtureDevice` (`mixture/runtime/device.rs`). |
| Opening | `mixture/open.rs`, `mixture/runtime/parts.rs` | One opening path in stages: a part with its token rows, each device's room for expert slots, the store's plan with transit, the feed with the pruning mask and the experts' owners, the peers and the owner mask. Each device thread runs the stages for its part; the threads meet twice (the plan needs every device's room, the store every device's slots). The roles' trial runs take the first and last stages on parts without a store. |
| A step | `Flow` (`mixture/flow.rs`) | The store behind a lock, the n-gram rows, the lead of at most six layers over the route records, the rounds of a wide step's misses, the waits. A thread that only serves the store leaves the lock to a thread whose work needs it (`mixture/yielding.rs`, #122). |
| Tests and tools | `Session` (`mixture/session.rs`) | Steps the model by hand through the same stages and flow, from one host thread for every part. It stays separate from the executor: its probe stops both devices at every layer and reads both parts (the runtime's threads would need a barrier inside the production step), and tests read logits, which the runtime samples on the device. Only it locks the RAM tier whole, divides experts by a recorded routing (`SessionOptions::routing`) and gives sequences their own pages. |
| Options | `ModelOptions` (`mixture/options.rs`) | What the server builds. |

## The MTP block

The model's draft head is a block of its own (section 4 of the
[specification](../studies/qwen4exp-architecture.md)): one attention layer with its own mixture of
512 experts, two projections that build its input from the trunk's residual after the last layer
and the embedding of the next token, and its own final mixer before the model's output head.

**Files.** The server reads the block before a device is touched and refuses a file that is no
block of this model.

| Form | Named by | How it is read |
| --- | --- | --- |
| Strata's packing (`qwen4exp-mtp`, 889 MB for Flash-Next: 175 MiB dense, the experts in Q2_0) | `--drafters FILE` | As packed. |
| The model's own MTP file (Unsloth's `MTP/mtp-Qwen3.8-Flash-Next-*.gguf`, made by llama.cpp's converter): architecture `qwen4exp`, `nextn_predict_layers` 1, `block_count` one more than the model's | `--drafters FILE` | The block as the last layer under the model's tensor names (`weights.rs`, `MtpForm::Named`). The two input projections are the two column halves of `nextn.eh_proj` (the embedding's first; on the device the columns of every row, as the tensor split cuts a matrix); the final mixer is `nextn.hc_head_*`; gate, up and the indexer's two projections are separate tensors; every norm weight holds `1 + w`. A self-contained variant's own embedding and head are ignored: the block uses the model's. |
| `mtp.*` tensors in the model file | `--drafters mtp` | From the model file. A file without them takes its model's official block: by the model's name, or for a file by path by the family its norms match. Refused where Ares knows no official block ([models-by-name.md](models-by-name.md#the-drafters)). |

The IQ2_XS file carries no block. Without a model drafter the model does not speculate: the
n-gram drafter only takes part beside one ([Speculation](speculation.md)). `--draft-vocab` is
the head view of every drafter of the model (`blocks/head.rs`): the output head's rows of its
tokens first, the model's logits in that order.

**How it runs.**

- *Where.* On the device that holds the output head in every placement (one card; the last card
  of a layer split; the mixing card of a tensor split), as the layer of the shared MTP driver
  (`blocks/mtp.rs`; the layer `mixture/mtp.rs`, its part `mixture/part/mtp.rs`), reading the
  model's output head where it is. Its keys, values and indexer keys are pages of its own,
  addressed through the model's page tables.
- *A step* is the driver's ("The MTP driver" under [Speculation](speculation.md)), one cell
  behind: cell `i` pairs the trunk's residual of cell `i` with the token of cell `i + 1`. Before
  every model step it (1) follows the counted rows of the step before, eight to a launch; (2)
  writes every sequence's newest cell; (3) for windows that take its drafts, goes on from its own
  residual and pick, link after link. The indexer keys a sequence carries are saved behind the
  first link and restored behind the last.
- *Links over a window of the newest cells* (#327, after Strata's drafter, which attends densely
  over its newest 32 768 cells in a ring in VRAM, MIT). Past the indexer's dense limit a link of
  the indexed block scores every pooled key of its sequence, selects and reads the cells it picks,
  so its cost grows with the context (about 1.1 ms a link at 768K on an RTX 4080). With a window
  (`Options::mtp_window`, `MtpWindow`) a link reads the newest cells of its sequence and nothing
  else: the K/V group plans one range a row (`kv::Group::plan_windows`, the planner's `sparse`), the
  step has no lists, so the selection does not run; the rows that only write keys still write the
  indexer's keys, so the indexed links can take over at any point (`pause_mtp_window`, for an
  A B on one fill). The window's far cells are held in VRAM by the block's copies of far blocks
  (`blocks/far/copies.rs`, sized for `--parallel` windows): the resolve takes the blocks of each
  row's window (`ares_attn_far_resolve`'s `window`), so after a long prompt the first link copies
  the window once and later ones only the blocks the append wrote. The load measures on the head's
  device what a row's attention costs over the indexer's picks at depth (from RAM, a share from
  copies where the model keeps them) and over windows in VRAM (`window_price`), and takes the
  widest window that costs a link no more (`WindowPrice::widest`); the copies stay while what they
  spare the chain's links in reads from RAM beats what their VRAM spares as expert slots
  (`Planning::mtp_window` in `server/src/load/mixture.rs`), else the window is the dense limit's
  cells, read where they lie. The log's plan line says what was measured and chosen. Off unless
  `--mtp-window on` asks for it: on the 35B on one RTX 4070 the window drafted no faster than the
  indexer's picks from 128K to 508K tokens (a link 1.42 against 1.49 ms, and fewer drafts right
  at depth; `experiments/qwen4-35b.md`, "The MTP links over a window").
- *The chain stays on the device.* The device's sampler makes a link's pick and writes it into
  the next link's record, whose embedding the device gathers from the embedding rows it keeps
  (the head view's tokens: the whole table without a draft vocabulary, 337 MiB; the vocabulary's
  rows with one). The kept rows lie in page-locked RAM mapped for the device
  (`PinnedBuffer::mapped`), read one row per link over the bus, and count in what the model needs
  of `--ram` (in VRAM they took 272.8 MiB of the 35B's on one card, 497 MiB of Flash-Next's
  without a draft vocabulary). The newest tokens' rows come staged from the mapped file. The
  block's part sends records and plans from a ring of buffers, so the host enqueues a chain whole
  and reads the drafts once, when the drafting step ends.
- *The drafting step.* The chains run in a step of their own (steps 2 and 3 above for the
  sequences that draft; other device threads idle). The round that verifies is the model's
  ordinary step of up to eight rows with the drafts as tokens; the block does not rewrite the
  newest cells its chains wrote. After the drafting step the host asks for the n-gram rows the
  round will need (the newest token and the drafts), read while the conductor decides. Rejected
  rows leave no trace in the recurrent layers, the n-gram history and the indexer keys
  (`Part::enqueue_commit`); their K and V are overwritten.
- *Its experts are a drafter's layer of the tiers* (#192): layer 0 of the store, in front of the
  model's layers (`LayerSpec::drafter`). It gets slots like any layer (a pool of its own where
  its experts are of another size).
  - A link routes with the router's pruning, rule skip, from the bytes of the layer's slot table
    at the start of every link (`ares_expert_present`, `PartPrune::drafter`): a pick without a
    VRAM slot is left out and the others are renormalised, so a chain never waits.
  - The device counts every pick of the router (`ares_expert_count_picks`). After the drafting
    step the host hands the counts to the store (`ExpertStore::drafter_picked`): heat for the
    layer, by which promotions bring its experts into VRAM between steps, and guessed reads into
    RAM of picks no tier holds.
  - During a drafting step nothing of the layer is evicted and the VRAM tier gives up no memory
    (`ExpertStore::drafting`, `shrink_vram`): the links read the slots their table names.
  - The drafting step is no step of the store: its routing leaves out what VRAM lacks, so the
    store reads none of its route records.
  - The block never misses, so transit is sized by the other layers' slots, not by the block's
    larger experts (Unsloth's Q8_0 block would make every transit slot 5 MiB instead of 1.4).
  - The placement counts the block's other tensors with the drafters' bytes on the head's device
    (`Options::drafter_bytes`). A layer split counts the residual's inbox on every device after
    the first (two parcels of a step's rows, 640 MiB at 8192 rows). The estimate leaves out
    transit (about 0.2 GiB a card); the load lists each device's ledger
    ([`two-small-cards.md`](../experiments/two-small-cards.md)).
- *The policy is the conductor's.* The prices of a step by its rows and of a chain by its links
  are measured when the engine starts, as for any model. A size that has not run for 256 steps is
  tried again at the price of the row that runs ("Prices that stay true"). The windows' prices
  are taken again once the tiers are filled: prices from cold tiers were wrong, and a first chain
  that ran while experts were missing left a price that kept every later chain from being chosen.
- *The window* is four rows unless `--window` says otherwise (2 to 8): a row of this model routes
  to experts of its own, so a rejected draft costs what a token costs.

<details>
<summary>Measured: the prices at start and the block's acceptance</summary>

Both cards on every layer, load average 20, the block loaded, steps that find no expert in a slot:
35.5, 49.4, 93.0, 77.0, 97.5, 133.5, 111.3 and 122.5 ms for one to eight rows; 15.6, 3.3, 4.7,
6.3, 7.7, 9.0 and 10.1 ms for one to seven links. A one-row step takes 22 ms once the tiers hold a
text's experts.

Started without the measurement, the server drafted: links accepted 115 of 176, 51 of 73 and 21
of 29 for the first three on German and English prose and Rust (the fourth: 7 of 18). A link took
7.5 to 8.1 ms while most of the block's experts were in no slot, and the verifying rows waited for
their own experts (135 outside a slot and 167 ms waited a step with windows of eight rows, where a
one-row step misses 6 to 37). It was not faster.

With the block's experts resident outside the tiers (675 MiB of Flash-Next's Q2_0 block, 2.49 GiB
with Unsloth's `shared-Q8_0` file, 432 MiB of the 35B's), the 35B on one RTX 4070 decoded 7 %
slower and read prompts 17 % slower with its block than without (#192).

</details>

## Drafts change no token

On made-up models, in every placement, a sequence writes with the block what it writes without,
token for token: greedy, with accepted n-gram drafts, with `"draft": false`, and sampled with a
seed (`tests/qwen4exp_runtime.rs`). The block's chains match the CPU reference's from the same
cells.

- The block starts from the device's residual after the last layer, which is not the
  reference's to the bit. Past the dense limit a row then reads another block where two blocks'
  scores lie within a few hundredths. Such a link is held to the reference's draft from the other
  block (`Reference::swap_blocks`, #171).
- Two sequences that share their steps differ from each alone at a near tie, with or without the
  block: a row's sums depend on its step's shape.
- Beside another prompt that one pass reads whole, pausing and going on, with every miss uploaded,
  the probabilities of 120 rows written with drafts are those of the same answer alone and
  without drafts, to the bit, in every placement
  (`drafts_beside_a_pass_leave_the_bits_of_an_answer_written_alone`): a rejected draft leaves
  nothing behind. With the CPU computing misses the same scene parts at near ties with drafts and
  without: a wide step multiplies f16 rows on the device and int8 rows on the CPU, and which
  experts are where is a matter of time. Every token of both answers is then judged by the
  reference, exact or rounding as the kernels do. The near tie can be one of the indexer's
  scores: the made-up model reads two blocks of four cells, and one of them exchanged moves a
  row's logits by half their RMS (2026-12-26).
- On the real file the comparison holds with every miss uploaded and none computed by the CPU
  (64 greedy and 48 seeded tokens the same with and without the block on both cards). With the
  CPU serving misses, as the server runs, two runs of one request differ at near ties without any
  draft; the server's test pins only an answer's first sentence.

## Which runs give the same bits

#73; measured with `examples/qwen4exp_bits.rs` (IQ2_XS, tiers filled from the usage profile, a
256-token prompt in eight-row steps and 150 tokens one a step, every step's logits hashed).

| Case | Bits |
| --- | --- |
| Steps of up to eight rows with every miss uploaded (`Serve::Stream`) | The same. A text gives its first run's logits when read again after `Session::restart` in the same slot, after other texts there, and in another process; in a layer split and a tensor split, in any order of texts. |
| The CPU computing misses | Other bits, accepted (the owner's rule): its sums are not the device's (two runs differ by KL 0.006, top-1 96.8 %, over 1000 tokens). |
| Wide steps | Other bits than steps of up to eight rows, accepted: the many-row kernels read f16 rows and their sums of a row's experts are fixed point, the same bits in whatever order the rounds and the CPU's sums add (#363; until 2026-12-21 f32 `red.add` in arrival order, so two runs differed already, KL 0.0065). Where the CPU takes misses of a wide step, which it takes depends on when the experts arrive. Runtime tests judge every token. Where an answer parts from the reference's later on, a router picked at a near tie along the prompt (#168): on the made-up models every pick of the device is the top-k of the reference's router run on the device's own input to it (in the n-gram layer too, behind the n-gram block computed from the device's residual), and the first pick that parts from the reference lies 3e-4 to 5e-4 of the logits' RMS from the next (`qwen4exp_device`, `picks_that_are_not_the_references_are_near_ties`); later rows then read a residual further off than one step's error. So the judge takes a token that is a near tie of the reference (0.13 of the RMS, `assert_near_the_reference`); where the prompt ran in wide steps or a pass layer by layer (`assert_near_the_reference_after_drift`) also one within three near ties (0.39) of the reference, exact or rounding as the decode kernels do (`Reference::round_activations`): the furthest seen was 0.301 behind the exact reference and 0.328 behind the rounding one (a prompt passed layer by layer); the answer of another made-up model lies 0.6 and then 1.4 to 5 behind. |
| Two loads, tensor split | The same for the same files, options and cards (#167): a device owns the share of experts its room for slots covers (`Placement::owner`), figured from the room it would have if nothing else held its memory (`ares_gpu::Device::room_of_whole`: the whole memory less the reserve, or the cap; `DeviceMemory::share_basis`) and taken in 64ths (`SHARE_STEPS`), so the free VRAM at load moves no owner. The slots themselves still follow the free VRAM (a device owns about as many experts with less room, and misses more of them). The worker's role is the trial's, remembered per model and cards (`roles.rs`); without a directory to keep it in it is timed at every load and may differ. A layer split has no such division. |

Why decode steps repeat: what depends on the run (which tier holds an expert, when an upload
lands, what a slot held) changes no sum. The decode kernels add a row's experts in expert-number
order and wait for one that is not there; a sequence that starts in a slot starts from zeros
(`Arena::clear_starting`); the expert-kernel probe's choices only affect speed (#147). A GPU test
holds a text after another in the same slot to the text's bits alone
(`tests/qwen4exp_device.rs`, `a_text_after_another_in_the_same_slot_gives_the_same_bits`). The
differences #73 reported came from the store giving a layer slot numbers another layer used
("Slots between layers" in [`experts.md`](experts.md)).

## A step that has to wait for experts

The experts a layer needs are known only after its router runs, so a step cannot be enqueued
whole. An expert in no slot is brought (uploaded, or computed by the CPU) while the device waits,
and the host that brings it must still be running.

- *The lead.* A device thread enqueues its part layer by layer and stays at most six layers ahead
  of the route records the store has handled. A host that ran ahead would fill the driver's
  queue, block inside a launch and no longer bring the expert its device waits for.
- *One owner of the store.* The store sits behind a lock no thread waits for in a step. Whoever
  finds it free serves it for all parts (hands over arrived records, polls reads and copies);
  whoever does not goes on. A thread serves it whenever it would wait: for the lead, for n-gram
  rows, and for the end of its step (`DeviceModel::wait`; the default blocks). `picked` tells the
  head's device what was picked, so the n-gram rows of the next token are read while the
  conductor decides. A prompt read in passes has its next pass's rows read behind the rows of
  the pass it is in, while that one computes: the conductor says the next pass's tokens as it
  hands a pass over (`Model::prompt_ahead`, `NgramFeed::hint`), and the feed reads them once the
  pass has asked for its own (`read_hint`). The first pass of a prompt that waits behind others'
  has its rows read from the moment the request takes its slot (`Model::prompt_waits`), as
  guesses: behind every read a step waits for, with half of the feed's window of read buffers,
  until the pass asks for them. The feed keeps two reads ahead at once, a generating round's and
  a prompt's, and those of at most eight prompts that wait (16 384 tokens together; naming their rows takes the conductor's
  thread 5 ms for 2000 tokens, measured, so about 40 ms at the bound, in which no step starts); a step that comes out shorter than said takes the start of
  them, and one that comes out wider takes them and reads only the rows past them. A pass waits for its rows only at the layer that reads them (`fetch_rows`), or before it
  pauses, since a step between its pieces asks for rows of its own.
- *Begin and end.* The first part to reach a step begins it for the store, the last ends it. A
  part that fails makes the others give up.
- *Stalls.* A step that stands still for 30 s ends with an error that says what it waited for
  (`Flow::check`: 30 s since its wait began and since anything moved: a layer enqueued or
  followed, an upload or read finished, a pass's rows handed on, n-gram rows read; lend waits
  hold the store and count from their start).
- *The conductor sees none of this.* A step that misses experts is just longer; cancellation and
  new requests are handled between steps.

**Prompts beside generation.** A prompt is read in pieces of up to `Model::prompt_rows` rows
(this model's whole step, `step_rows`, 512 on two 12 GiB cards), each with every generating
sequence's newest token riding along; the share owes the generating sequences rounds for the time
a piece took. A 512-row piece of a long prompt takes 2 to 2.5 s (0.9 s before any expert) against
22 ms for a one-row step, because every row routes to experts of its own. So the token that
rides along with a piece comes after that time, a request that arrives while a lone prompt is
read waits that long for its first step, and the rounds owed between pieces go at a token each.
Where the model reads
layer by layer (`Model::pauses_wide_steps`), a long prompt beside generation is read as a pass
instead ([`flash-next-prompts.md`](flash-next-prompts.md), "Long prompts layer by layer"):

- the prompt's rows alone, at most half as many as the slots can lend for (a pass of all 21k rows
  the slots could lend for stalled the rounds between its pieces in 3 runs of 4);
- paused between micro-batches once `RuntimeConfig::piece_ms` has passed, the owed rounds running
  between pieces;
- the pass keeps its VRAM loan meanwhile, so the rounds find fewer slots: a loan leaves a layer a
  row's picks and the free slots (`ExpertStore::scratch_floor`).

Taking a step's missing experts apart, to let rows that have theirs run first, is not built.

<details>
<summary>Measured: an 8k prompt beside a generating request</summary>

One RTX 4060 Ti, IQ2_XS, `--ram 24G`, load below 8, two rounds each:

| Case | Pieces | Pass |
| --- | --- | --- |
| 8k prompt beside a generating request | 61.8 and 62.1 s (alone 10.2 s) | 16.6 and 16.8 s (alone 10.4 and 9.8 s) |
| 16k prompt beside a generating request | 113 s | 29 to 31 s |
| The generation's rate | 26 tokens/s (40 to 53 alone) | 19.4 and 19.5 tokens/s (the floor of 20); longest gap 1.0 to 1.2 s |

The pass's pieces took 510 to 560 ms, the rounds between them 330 to 500 ms; the rounds' rate fell
from 0.059 to 0.040 tokens a millisecond while the pass held its loan.

</details>

## Placements

Both placements run the same code.

- *By layers*, the second device receives the residual through the runtime's links.
- *Two devices on every layer* (`Split::Shared`): the parts exchange partial results in memory
  they write to each other (or through page-locked host memory without peer access); the
  runtime builds no path.

The default and the options are in [options.md](../../user/options.md). Page tables follow the
conductor's updates (a part mirrors them in page-locked memory and copies the changed ranges). K
and V and the indexer keys live in pages the runtime allocates (`Frame`'s layout, 13.9 MiB per
1000 cells on the card with the attention layers). The logits of the wanted rows stay on the
device for the sampler.

## The plan: context, K and V, RAM

**VRAM.** The dense parts take 2.9 GiB on the first card and 0.4 on the second (Flash-Next); what
the cards have left is expert slots. Every page of K and V or keys in VRAM is slots fewer.

**Where K and V lie** is a property of the attention kind, read from the file
(`plan::AttentionKind::of`: an indexer budget, `<architecture>.attention.indexer.top_k`, makes
it indexed), not of the pipeline. Under indexed attention:

- the indexer's keys of every page stay in VRAM;
- K and V lie in page-locked RAM as sequences grow into them, except the first pages that pay to
  stay in VRAM (the near pages, [below](#k-and-v-beyond-vram)).

The dense pipeline (`load/dense.rs`) reads the attention kind too but has no far pools yet: it
keeps K and V of a dense Qwen4 in VRAM, its whole context; rows past the indexer's dense limit
read the cells the indexer selects. A dense pipeline would need the file's attention kind, a far
page's K and V over its devices (`per_page`), the pages whose keys fit in VRAM, and pools opened
with `near_pages` (`ares_model::blocks::far`).

**The context.**

| Case | Rule |
| --- | --- |
| Without `--context` | The model's default (262 144 cells for the 35B, of its 1 048 576; Flash-Next keeps its own 262 144), grown to at least 65 536 tokens for each of `--parallel` sequences, as far as it fits by both bounds below. The plan says which bound held (`plan::Bound`, the log's `context:` line) and why (`plan::ContextPlan::why`). What fits must be at least 8192 tokens (`plan::ContextPlan::too_short`). |
| Keys bound | The keys of the context wanted take at most half of the VRAM above the fewest slots the layers need (`plan::key_pages`, `plan::KEYS_SHARE`): a 4 GiB card holds the keys of 104 448 of the 35B's tokens. |
| K and V bound (`plan::KvRam`, `plan::ContextPlan::new`) | K and V take no more of the free RAM (`--ram`, or what the machine has available less its headroom, less `plan::RUN_RAM` and the prompt cache's floor; `plan::KvRam::new`) than the tier leaves, and at least half of it (`plan::KV_RAM_SHARE`). A dense model has no tier and gives K and V all of it, less its page-locked token embedding table and image tower (`load/dense.rs`, `context_in_ram`). |
| `--context N` | For all sequences together, so it may exceed the model's own (four sequences of 131 072 cells are `--context 524288`; one request still holds at most the model's own, unless `--max-request-context` raises it past that under YaRN, [kernels.md](kernels.md)). Placed the same way; may be smaller than 8192. Refused when its keys do not fit beside the fewest slots, or its K and V do not fit in the free RAM beside the tier's floor (they are required memory; a request that reached them would end with a 507). A context whose K and V take more than the share above loads with a warning that says what is left for the tier and the prompt cache (`plan::KvRam::verdict`). |

The tier's want, as the store books it (`tier_want` in `ares-model`): the experts and the MTP
block's, plus a sixteenth, less the slots each device's room holds of the experts it owns. Counted
in RAM slots, which round each matrix up to the file's blocks and add one (for the test models'
small experts half as much again); every expert once when devices share every layer. Never less
than the store's floor: its staging slots and two slots of every layer, the MTP block's too.

<details>
<summary>Measured: the 35B's context in RAM</summary>

The RTX 4070 at `--ram 8G` held 385 024 of the 35B's 1 048 576 tokens (3.90 GiB of K and V in half
of the 7.81 GiB the engine may lock); at `--ram 4G`, 187 392. That measurement chose the default of
262 144 tokens: at `--ram 8G` the RAM holds all of it, at `--ram 4G` 187 392 of it. Measured before
the plan took the store's want (it took the experts without a VRAM slot, 2.5 GiB less on the 35B
at `--ram 15G`); with it the context at 8G and 4G stays half of the free RAM, as the tier wants
more.

</details>

**Options that mean nothing for the model are errors that name them**: `--shares` without
`--split layer` (with it, each device's share of the layers); shares of the
attention heads; `--parallel` above the eight rows of a generating step; `--window` and
`--draft-vocab` without a model drafter; `--window` outside 2 to 8.

**The RAM tier** is the top elastic user of `--ram`: what the required users leave, as far as the
experts without a VRAM slot can use it ([`host-memory.md`](host-memory.md)).

## K and V beyond VRAM

`blocks/far.rs`. The attention reads what its indexer picks: past 2051 cells a row reads 512 blocks
of 4 cells and its tail, 2.2 MB of K and V a layer with `q8`, whatever the context's length. So a
long context's K and V can lie in RAM and cost a step only the picked cells, where every page in
VRAM is expert slots fewer (the model's own context in VRAM took 3.56 GiB, a fifth of the slots,
and decode was 11 to 22 % slower for it). Measurements of the cost and the gain:
[`qwen4-35b.md`](../experiments/qwen4-35b.md). On Vulkan the far pool is reached through a table of
its pieces ([`vulkan.md`](vulkan.md)).

**Near pages by a measurement at load** (#195, #211). Page 0 is always near: the page tables name
it before a driver writes them (`Options::near_pages` is at least 1). How many more stay near is
decided at load:

1. *Prices.* On every device with attention layers, the load measures what a cell of K and V
   costs a decode row's attention from page-locked RAM against VRAM (`near_price` in
   `mixture/runtime/near.rs`: the decode attention of the model's geometry over a context four
   times what a row reads, with the table naming the pool and with the same bytes in host memory,
   as `crates/cuda/examples/far_attention_bench.rs` does), and what an expert upload takes there.
   Before each timed launch or upload it writes 128 MiB of VRAM, so no measurement finds host
   memory in the device's caches (Vulkan on NVIDIA caches host memory in L2 and measured RAM
   several times too cheap without it).
2. *What a page costs in RAM.* `128 x far_cell x layers` per decode row where the row reads all of
   it (a context within the dense limit, 2051 cells), and `dense_limit / n` of that at a context
   of `n` (`worth::KvPages::gain`).
3. *What its VRAM spares as slots* (`worth::vram_gains`): misses spared, each at the price of a
   miss where it is served from. An upload where the RAM tier holds all it wants; for the share of
   its want RAM does not hold (`KvRam::tier_held`) also a read from the drive, at the rate the load
   measures on the model's file (32 MiB at random places from four threads, as the self-check
   reads; the fastest of three rounds at other places, since other work on the drive makes a round
   slower and never faster: one round gave 0.79 to 1.17 GiB/s from start to start on one machine,
   and the price of 1024 far copies as slots followed it from 864 to 1300 us, #363). A 2 MiB read
   at 3 GB/s is about 0.7 ms against an upload's 85 us, so on a machine short of RAM (#194) a slot
   spares several times more and fewer pages stay near.
4. *By value per byte* (`crates/runtime/src/worth.rs`, `server/src/load/mixture/value.rs`). The
   load reads the usage profile before it plans (`value::usage_heat`) and prices each device's
   slots layer by layer: a slot holding the `n`th hottest expert the device owns of a layer spares
   its expected picks a decode step (the layer's heat share times the experts a row picks) times
   an upload, plus on a RAM-short machine the pick of the expert it would push to the drive. A
   slot takes its layer's expert size in the file (`value::layer_experts`; the 35B's are of three
   sizes), and a layer keeps a row's picks, which the curve holds first. All layers of a device
   make one curve (`worth::Curve`: what the best bytes of slots spare). With no profile yet, every
   expert of a layer counts as equally hot.
5. *The decision* (`worth::near_pages`). A near page beyond page 0 takes its VRAM from the coldest
   slots. It stays near while what it spares in attention over all devices beats what its bytes
   spare as slots. The costs and gains of all devices count, and the pool takes one number (the
   page tables are shared by all layers and devices; the runtime books far pages by page,
   `FarPages::first`). Where a device's slots beside page 0 and the keys hold every expert of its
   layers, its curve is flat and the pages stay near.
6. *Bounds.* At least page 0. At most half of what is left above the slots' floors once page 0
   and the indexer keys of the wanted context have their room, the keys counted at the share they
   are fitted with (`plan::near_room`, `plan::NEAR_SHARE`), so near pages never shorten the
   context the outlook names.

A model without experts gains nothing from VRAM as slots and keeps as many near pages as fit. The
load logs what it measured and decided (`plan: near pages of K and V by value per byte: ...; per
device: ...`, with the tier's holding, the drive's rate and its slowest round, and for the near
page after the last and for the copies of far blocks what they would spare and cost: the margin
the plan won by) and the store's split per layer
(`device N: the expert store's VRAM slots per layer, layers F on: [...]`). The outlook (`ares
setup`, the self-check) measures nothing and counts page 0 alone.

What may change the plan from one start to the next with the same binary, flags and machine: the
usage profile (it learns from every request, and a load reads it before it plans; in one server of
#363 the last slot of a layer spared 49 to 60 us at the first load and 22 to 28 us at the three
after it, and the copies won from the second on), the share of
its want the RAM tier holds (the RAM free at load), the VRAM free at load, and the measured prices,
of which the drive's rate varied most. The decisions are where gain and cost cross, so a near page
or the copies flip where they win by little; the log says by how much. On two cards on every
layer the mixer is measured too, as the device whose reads are fastest
([`devices.md`](devices.md), "The second card as an expert tier"); another mixer is another
plan, and the replies of the two differ in their last bits. So may the price of a step measured
at load, which decides how a prompt is cut into steps. Within one start a greedy reply repeats
bit for bit where the GPUs compute every expert of a step (the routed experts add in fixed
point); where the CPU computes misses, which it takes follows when experts arrive, and its own
arithmetic moved the 35B's log-probs by up to 0.14 nats from the first generated token on (Q6_K,
`--ram 8G`), enough to flip a near tie. From start to start, with every expert on the GPUs, its
tokens held over eight starts and its log-probs were the same bits in five
([`qwen4-35b.md`](../experiments/qwen4-35b.md), "The routed experts' sums in fixed point").

Not built (#211): near pages per layer (the attention kernels would take a near count per layer
instead of the table's far bit), and the locality of the indexer's picks (page 0 and the system
prompt read more than the rest; a page now counts as read evenly with its sequence).

**How the far pool works.**

- *Where a page is.* The attention layers' K/V group keeps the converted entries of pages
  `0..near` in the device pool and those from `near` on in a **far pool** in host memory: one range
  of address space per device part, an array of slots per layer, page `p` in slot `p - near`. The
  device's table names such a page with bit 30 (`ares_cuda::FAR_ENTRY`) and that slot; the
  conductor's entries stay page numbers, and the part translates them
  (`kv::Group::device_entry`). The attention, append and convert kernels take the far pool next to
  the converted pool and read the same bytes from either (`conv_entry` in `attn_layout.cuh`): same
  arithmetic, same output. The indexer's pooled keys of every page stay in VRAM (the block scores
  read all of them), as do the tile formats' exact entries. The server keeps them in f16
  (`plan::SERVED_KEYS`), half the VRAM and the scores' time; f16 swaps only blocks within about
  3e-4 of the edge of a selection, and its change of the next-token distribution on the 35B at
  128K equals that of q8 against f16 K and V within the measurement ("f16 pooled keys" in
  [`qwen4-35b.md`](../experiments/qwen4-35b.md), #333; not measured on Flash-Next).
- *The MTP block's K and V* (one layer, `q4`) lie where the model's do: its part opens a far pool
  of its own (`MtpBlock::open_far`), which the flow locks with the parts' (`Flow::far`), and the
  load counts them in what `--ram` must hold (`mtp_page_bytes`). In VRAM they took 720 MiB with
  their keys for the 35B's 1 048 576 tokens on one RTX 4070; 128 MiB now.
- *Which pages are far.* The pool hands out its lowest free page first (`PagePool`), so a fresh
  pool's first sequence has its first `near` pages in VRAM and the rest in RAM. Where only page 0
  is near, every sequence's K and V lie in RAM and its newest cells are written over the link
  (12 x 1088 bytes a decode row).
- *Sequences that decode come first in VRAM* (#245, `conductor/near.rs`; the idea is Hyperflare's,
  [`hyperflare-maya-mflashkv.md`](../studies/hyperflare-maya-mflashkv.md), lever 2). Conversations
  that only the prompt cache holds would keep the near pages for as long as they live. So between
  steps a far page of a sequence that decodes takes a free near page, or changes places with one
  that only the prompt cache holds, in the order the cache gives pages up (the ends of the oldest
  texts first). A conversation that goes on gets its pages back the same way.
  - *Pace.* Each step adds what its far reads cost it, by the near-page price of the load
    (`Model::far_price`), and pages move for as much time as has added up, two copies of a page for a
    change of places, each counted at what the last ones took. So the copies before a step take no
    longer than the far reads they follow, a short reply moves little or nothing, and nobody guesses
    how long a reply gets.
  - *Not where copies of far blocks are kept* (below, CUDA with every expert in VRAM or RAM): they
    serve 97 % of the reads, and pages in VRAM made no reply faster
    ([`several-agents.md`](../experiments/several-agents.md)). Nor where the drive holds a part of the
    experts: VRAM keeps a few tens of pages then, and no gain showed. The load gives no price there.
  - *How.* A transfer `TransferKind::PageMove` on every device, in order: the first idle page goes
    to a free far page, the sequence's page to where it was, the next idle one to where that was.
    An exact entry only changes its number. Then the pool, the prefix index and the page tables
    take the new numbers at once. The pages the last step's rows reached stay (its commit runs in
    the old tables), the partly used pages at which turns ended stay too, and nothing moves while a
    step is paused.
  - *A full pool* gives up one page for it, the next in the cache's order, which the next growth of
    a sequence would take anyway.
  - *RAM.* As many pages are far after a change of places as before it, and the free far page it
    needs lies beside pages in use (`Model::far_page_beside`), so no piece is locked for it and none
    of the experts' RAM goes. The step's own pages have found their room before. The idle ones now count as the prompt cache's and are weighed like any other
    ([`host-memory.md`](host-memory.md)); with `--cache` those the drive has go first.
  - Running sequences do not take near pages from each other, and a dense Qwen4 measures no price,
    so nothing moves there.
- *Memory.* The far pool is address space (`MAP_NORESERVE`). Pieces of about 64 MiB over all
  layers are locked and mapped for the device as sequences reach them (`cuMemHostRegister` with
  the device map; a device must read registered memory at its host address, which
  `PinnedRam::context_region` checks), and given back when no page in use lies in a piece, keeping
  one piece spare. The conductor has the pieces a step reaches locked before it writes the step
  (`Model::make_room`, `Model::before_step`, `blocks/far/pools.rs` `FarPools`, which both
  pipelines drive; the tier of experts gives way through `Flow`'s `Yield`): page-locked memory
  does not change inside a step, and a step with far pools that was not prepared so fails.
  Their rank in `--ram`, and what happens to far pages only the prompt cache holds, is in
  [`host-memory.md`](host-memory.md) ("Room before a step"). Such pages never wait for the drive:
  a long request leaves hundreds at once (490 after a prompt of 80 507 tokens), and a wait per page
  for a free buffer left the conductor stepping nothing for half a minute (`cache/tests.rs`
  `far_pages_that_find_no_room_in_ram_are_dropped_without_waiting_for_the_drive`).
- *Prompts.* Every prompt row reads cells of its own pick, so a wide step reading the far pool in
  place would cross the link once per row. A step on lent VRAM copies a layer's far entries its
  sequences reach, and no others (between them may lie pieces that are not locked,
  `Part::far_runs`), into the loan behind the layer's append (`Scratch::far_stage`, up to the far
  pool's size, which the slots lend with the scratch) and reads them there: each byte crosses once
  per layer and step. A pass keeps the copy in its loan, in the largest piece, sized for the far
  slots the pages in use reach (`PassLayout::new`; a pass's most rows are those that fit beside a
  copy of every far slot); each micro-batch brings it up to date behind its append, the first of a
  layer with every far slot its rows reach, each later one from the first page its own rows wrote
  (`Part::pass_stage`). A prompt of 80 507 tokens on the two local cards (`--ram 8G`, 146 pages
  near) took 97.0 s with the copy and 202.4 s reading in place. Steps on the parts' own scratch
  (pieces beside a waiting request, decode) read in place.
- *Copies of the far blocks in VRAM* (#318, after Strata's KV streaming, `kv_stream.cu` at
  117c554a, MIT). Past the dense limit a decode row reads the 512 blocks of 4 cells its indexer
  picks, and consecutive steps pick mostly the same blocks; in place, every row of every step
  reads them over the link again. Each attention layer of a part keeps copies of such blocks in
  VRAM (`blocks/far/copies.rs`, `ares_cuda::FarBlocks`, `kernels/attn_far.cuh`): a map of an
  int per block of every far slot (the copy's slot or -1), a slot's bookkeeping, and the copies,
  `[head][4 K rows][4 V rows]` each. A step on the part's own scratch whose sequences have a far
  page resolves them before its attention (`Part::attend` in `mixture/part/halves.rs`,
  `kv::Group::resolve_far`, `StepPlan::far`): one thread block walks the rows' converted lists
  (or, for rows within the dense limit, every block they see: a short request whose pages lie
  beyond the near ones, #245), marks the blocks the map names, claims a slot for each that it
  does not by a clock sweep with a second chance that never takes a slot the step uses, and a
  copy kernel brings those over the link; the direct and tensor-core attention
  kernels then read a far cell from its copy where the map names one and in place where it does
  not (`conv_rows` in `attn_layout.cuh`): the same bytes, the same output. The map is a cache,
  not a page table: a step with more misses than slots reads the rest in place. Writers forget:
  the append clears the map entry of the block it writes, the conversion those of the slot it
  fills, and the host the far slots it fills by a copy of its own (`copy_page`, `page_in`,
  `ares_attn_far_forget`). Steps on a loan read their staged copy (`far_stage`), prompt rows of
  the prompt kernel read in place, and the MTP block's far pool keeps no copies. The resolve
  leaves its counters in host memory mapped for the device, which `/metrics` reads without
  waiting for a step (`ares_far_block_{reads,hits,copies,short,in_place}_total`). Every read
  is a hit, a copy or a read in place: the other lookups of a block a step claims count
  themselves in its map entry (-2, -3, ...), so a block left without a slot counts every row's
  read of it in place. The number a layer
  keeps is decided at load with the near pages (`worth::far_copies`): twice the blocks a row
  reads for every sequence of `--parallel` (1 024 for the 35B and one), where what they spare a
  decode row at the longest sequence the context names beats what their VRAM spares as expert
  slots; with them a near page spares only
  the reads the copies miss (`worth::FarCopies::near_pages`), so fewer pages stay near. CUDA
  only so far: the Vulkan backend refuses a map.
- *Scratch.* With the model's own context a row's block scores take 256 KiB (4 bytes per block of
  262 144 cells). A step scores and selects its rows 256 at a time (`SCORE_ROWS`) into one buffer,
  so the scratch does not grow with the widest step.
- *The prefix cache.* Pool pages are pages, near or far: a copy on write, and a page that leaves
  for RAM or the drive or comes back, move their far entries with the driver's copy between any
  two addresses (`Stream::copy_any`). The RAM level copies a far page; adopting its memory without
  the copy is #210.

## Files in any type

Some matrices multiply values that are not quantized: the stream mixers' (down, up and inject of
every half block, and the mixer before the head) and the n-gram block's key and value
projections, which the reference multiplies in f32. Files store them in any of the 28 weight
types (Swift's IQ2_XS in BF16; Unsloth's UD-Q4_K_XL in Q8_0, where the 194 mixer matrices of 10240
by 320 are 644 MiB against 2425 MiB as F32). They stay on the card as stored; every product
decodes each weight as ggml does and sums in f32 (`kernels/weight_value.cuh`, a decoder per type).

- *Steps of up to eight rows.* The fused read of a mixer (`ares_q4_read_down`, `ares_q4_read_up`)
  copies the matrices' bytes into shared memory with 16-byte `cp.async` copies, whatever the type
  and block alignment, and decodes them there: the float types and nine quantized types with a
  decoder of four values inlined (Q8_0, Q4_0, Q4_1, Q5_0, Q5_1, IQ4_NL, Q4_K, Q5_K, Q6_K:
  `kernels/q4_reads.cu`, about 100 s of nvcc; all 25 inlined took five minutes), every other type
  through a decoder chosen at run time.
  - `inject` is read with `down` where their types agree (the 35B stores them as one Q8_0 tensor).
  - Each block multiplies the weights it copied with every row of the step, so a draft window
    reads them once. The first launch has as many blocks as the device keeps at once; each copies
    as many rows at once as its share of shared memory holds. A read of the 35B's shape (four
    streams of 2048, rank 256, Q8_0) takes about 19 us on the RTX 4070 and 31 on the RTX 3060
    instead of 46 and 80 (`examples/mixer_read_bench.rs`; [`qwen4-35b.md`](../experiments/qwen4-35b.md),
    "The stream mixers").
  - *One launch* (`Q4Kernels::read`, `kernels/q4_read_one.cuh`). Where one reader takes all three
    matrices (`up` of `down`'s type), the one launch keeps as many first-launch blocks on a
    multiprocessor as the first launch does (not on Blackwell: `Q4Kernels::reads_in_one_launch`),
    and the device holds all second-launch blocks at once, the two launches can be one. They are
    where a probe at load found that faster for the mixers' types and the step's rows
    (`Q4Kernels::measure_read`, logged). The second launch's blocks follow the first's in one
    grid, start copying their `up` rows at once, and wait for a count the first's blocks raise in
    the stream's counters (`Stream::counters`). The bits are those of two launches.
  - *On the tensor cores* (`kernels/q4_read_tiles.cuh`), for mixers in Q8_0 with streams of 2048 to
    4096 values. The two launches above sum on the CUDA cores, where every row costs instructions
    and more than four rows read `down` twice; this read takes f16 products of 16 rows of weights
    by eight columns, one a row of the step, so one row and eight cost nearly the same (17 and 24 us
    on an RTX 5060 Ti, against 21 and 58).
    - One grid has three groups of blocks, each waiting for the count of the one before: the write
      and norm of a stream of a row; a tile of 16 rows of `down` (or `inject`) against a stream of
      every row; 32 values of the mixed input of every row. The last two start copying their
      weights before they wait. With one row each block of the second group norms its stream
      itself, which is sooner than waiting for it.
    - The normed streams and the low-rank values are f16, divided by a power of two, as in a
      prompt's products, and Q8_0 weights are rounded once to f16. The mixed input is under 1e-3
      from the f64 formulas (6e-6 in f32), against 1/254 of a group's largest value that the int8
      activations made from it round to.
    - A row has the same bits alone and beside any others, so a step's rows must all be read one
      way, and every load the same way. So this is a rule and no measurement: every Q8_0 mixer
      whose weights f16 holds takes it, where the device's shared memory has room for one row and
      for eight (`Q4Kernels::can_read_in_tiles`). One row's blocks hold its normed stream too, so
      with `inject` in F32 beside wide streams only two and more rows fit; such mixers keep the
      launches above at every number of rows. It was the fastest at 1, 2, 4 and 8 rows on
      Ampere, Ada and Blackwell. Other types keep those launches as well: decoded into the same
      kernel, BF16 and Q6_K gained at eight rows and lost at one.
    - Not on AMD, for the reason of the one launch.
  - The sums of the two launches run in an order that does not depend on the type, with the fused
    multiplies named (`fmaf`), so a matrix gives the bits of its decoded F32 copy (the inlined
    decoders round `d * q + m` twice, as ggml does on the CPU), and a row alone gives the bits it
    gets beside others. The separate kernels and the n-gram block take `Kernels::matvec_exact`,
    the float decode kernel with a per-weight decoder: the bits of the decoded F32 copy, except
    the last bit of a weight of a type with an offset (Q4_1, Q5_1, Q2_K, Q4_K, Q5_K), which the
    device may fuse.
- *Wide steps.* The tile kernel of the matrix's type with the rows converted to f16, as the float
  matrices of a wide step have it (`Part::wide_float`); on CUDA with kernels of their own around the
  products ([`flash-next-prompts.md`](flash-next-prompts.md), "Wide steps").
- *Experts in a float type* (F32, BF16). The decode kernels and the CPU multiply them as stored, in
  f32; the many-row kernels of a wide step hold them as f16, where a weight beyond 65504 would be
  an infinity.
  - A file's experts are not read at load, so the store checks such an expert's bytes when it reads
    it (`ExpertStore::check_values`, one pass over a read, set up in `feed.rs`).
  - A wide step gives such an expert to the CPU's share, which computes it as stored, where the
    store has a CPU half and the expert lies in the RAM tier (`wide_split` keeps it there, #166: a
    20-row step with every expert of layer 0 beyond f16 gave the reference's logits within 5.2e-4).
    So the tier wants a slot for every expert of a layer of such types, also those VRAM holds, in
    each device's share under a tensor split, and the staging beside them (`Layout::ram_wanted`).
    A fill's RAM copy of such an expert that VRAM holds is kept (`refresh_worth` gives it its
    heat).
  - Where the tier cannot hold it (every miss streamed, or the expert only on the drive), no round
    computes it. The sequences whose rows picked it end with an error naming the expert, its layer
    and its largest weight (`misses.rs`, `Misses::beyond`, a `SequenceFault` each through
    `Feed::fault`, #76). Only their requests end; the engine serves on
    (`a_wide_step_that_picks_an_expert_beyond_f16_ends_only_its_request`). In the warm-up's wide
    measuring steps such a fault fails the start, naming the expert.
  - A path for the rest (the decode kernels eight rows at a time) is not built; no file in use has
    float experts.
- *The router* stays F32 as the files store it; a router of another type is decoded to F32 once
  at load (the draft block's file has BF16).
- *The n-gram table* may be of any type whose block divides its rows of 160 values (the floats and
  the 32-value types): the device decodes the fetched rows value by value.

## The prefix cache

`crates/model/src/mixture/resume.rs`, on the shared slot block. Flash-Next takes part as the 27B
does, with levels in RAM and on SSD ([`prompt-cache.md`](prompt-cache.md)). What differs:

| Item | Holds |
| --- | --- |
| A checkpoint, per device | The part's slot: convolution windows and delta-rule matrices of its recurrent layers, its indexers' carried keys, the n-gram history. On the MTP block's device, the block's slot (its indexer's carried keys) and its carry (the residual of the sequence's last counted row, which the block's next cell pairs with). On the n-gram layer's device, the n-gram feed's view: position and last two tokens. That last part is the host's: written into the place when the save is queued and read when the restore is, so it travels with the place to RAM and the drive. |
| A page | The K/V entries and pooled keys of the part's attention layers and of the MTP block (its pools are its own buffer with the same page numbers), each group in the form it has. A page copy copies all of it; a page goes to the host and back with all of it. |

- **A replay** writes neither K and V nor pooled keys: the K/V append skips its rows, and the
  indexer kernel leaves out segments with the record's replay flag (bit 4;
  `StepRecord::mark_replay` for records the part builds). Its rows advance the recurrent state,
  the indexers' carried keys, the n-gram history and the feed. The block's cells of replayed rows
  are cached too, so the block follows a replay with its carry alone.
- **The MTP block one token behind.** The last cell of a page is written one step after the page
  is full, and only if the sequence goes on. A sequence that stops at a page's end leaves that
  cell unwritten, and the block settles the page all the same (else it would keep an exact `q4`
  slot while the page is cached). A sequence that resumes at a page boundary writes that cell into
  the cached page while its tile is exact, and reads it without writing once the tile is converted.
  Only drafts can differ by it.
- **A DFlash drafter after a replay.** The drafter keeps nothing in a checkpoint or page: its ring
  (keys and values of the fused taps of a slot's last positions) is not saved. A replay runs the
  model's layers, so its rows have their taps, and the drafter injects every row of a step into the
  ring, replay rows included. A segment that does not continue the ring's cells starts the ring
  again at its first row (`Drafter::begin_step`). So after a hit the drafter drafts from the
  replayed rows on; the cached rows before the checkpoint are not in its context until the ring
  has filled again. Only drafts depend on it; keeping the ring in checkpoints is not built.
- **The order** in a record: the commit of the step before (with the n-gram feed settling the
  windows), the block's following of that step, the freed pages and the tables, then saves, page
  copies and restores, then chains and rows. A record that only drafts does its copies too.
- **The split of a tensor split** is measured at each load (a stream mixer's read times decide the
  mixer and its share of the recurrent heads), and a sequence's state is laid out by it, so the
  fingerprint of the state on SSD covers it. With `--cache` the server keeps the split it measured
  for a model on its devices next to the stores (`<model>.split`) and places the model with it
  again; otherwise a restart would measure another split and find nothing on the drive. Within a
  load every placement takes the first measured split.
- **Memory.** A checkpoint of the IQ2_XS file is about 112 MiB over the two cards in `f32` (36
  recurrent layers of 48 value heads of 128 x 128; the block adds its 40 KiB carry and its
  indexer's 1.8 KiB). The places are the prompt cache's, the lowest user of `--ram`; with a full
  tier the cache holds its floor (a place for each request that can run at once and two more, three
  places with `--cache`), which as a rule keeps the anchors of the last conversations and the
  checkpoint the newest request resumed from, so the next turn of each
  and another turn of the same history replay only the rows after them ([`host-memory.md`](host-memory.md)).

<details>
<summary>Measured: a second turn from the cache</summary>

Server (`real_cache.rs`), Swift IQ2_XS on the RTX 4070 and RTX 3060 on every layer,
`--ram 8G --context 20480 --parallel 2 --cache <dir>`, a conversation of 660 facts and two
questions (9851 prompt tokens in its second turn), time to the second turn's first token; two
runs, loads 6 to 10 and 5 to 7:

| Second turn | First token after | From the cache |
| --- | --- | --- |
| Computed from nothing | 25.1 s; 31.8 s | 0 |
| From the cards | 0.65 s; 0.68 s | 9827 tokens |
| After two other conversations took the pool | 1.15 s; 1.18 s | 9728 tokens, 68 pages from SSD, none from RAM |
| After a server restart | 2.28 s | 9728 tokens from the drive |

Every reply was the one of the server that never saw the conversation. RAM held only the cache's
floor, so the pages that left the cards went on to the drive and came back from there. With
`--ram` large enough for the tier and the cache they come back from RAM (`qwen4exp_prefix.rs`
shows it on a made-up model).

</details>

## Qwen4-35B-A3B

Qwen4-35B-A3B is the same architecture (`qwen4exp`) at other sizes. Nothing in the model's code or
kernels is tied to Flash-Next's sizes: every size is read from the file's metadata
(`Config::from_gguf`).

| | Qwen4-35B-A3B | Flash-Next |
| --- | --- | --- |
| Layers, width | 40 of 2048 | 48 of 2560 |
| Attention heads | 16 | 24 |
| Value heads of the recurrent layers | 32 | 48 |
| Experts, used | 256, 8 | 512, 10 |
| Expert and shared expert width | 512 | 640 |
| Streams' low rank | 256 | 320 |
| n-gram rows | 128 values, 160 003 584 rows | 160 values |
| Context | 1 048 576 | 262 144 |

With 512-wide experts the downs of its quants are K-quants (Q5_K, Q6_K): the CPU's kernels take
them through the decoded path, the device's as every type.

What its files differ in:

- **Merged products.** llama.cpp's converter stores products that read one input as one tensor,
  the rows of the first then the second: `attn_qkv_gate` (query, key, value, then the output
  gate), `ssm_beta_alpha`, `hc_attn_down_inject`, `hc_ffn_down_inject`. The weights take either
  form; a merged tensor's halves are views of its rows (`Table::matrix_pair`), so the device
  uploads the file's bytes.
- **The MTP block in every quant**, as layer 40 (`nextn_predict_layers` 1, `block_count` 41, the
  per-layer arrays one entry longer). The configuration keeps 40 layers (`Config::n_nextn`), and
  `MtpForm::Named { in_model }` reads the block from the model file; unsloth's
  `MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf` holds it alone. The 35B drafts with it by default
  (`Named::mtp_by_default`), by name or by file, weighed at the first load as Flash-Next's block
  is. The table's quants are unsloth's revision 252c8a4e. A file of the revision before
  (85a51187), which the table also takes, carries an older block that was slower than none on one
  12 GiB card: by name or by file it drafts with none by default, and the load says so
  ([`models-by-name.md`](models-by-name.md), [`qwen4-35b.md`](../experiments/qwen4-35b.md)).
- **The n-gram table in a part of its own**, the second part of every quant, the same file for the
  quants of one table type (IQ4_NL, Q5_1, Q8_0, BF16). It is read row by row as on Flash-Next,
  never in VRAM and never whole in RAM: a token's rows come from the drive through a 16 MiB row
  cache (`ModelOptions::row_cache`), which counts in `--ram` as memory the engine needs to run.
  Like llama.cpp's `--ple`, `--ngram-table <FILE or TYPE>` takes the table from another file
  (#185): `Gguf::open_replacing` opens the model with that file as the part right behind its
  first, its one tensor `per_layer_token_embd.weight` standing for the model's own, and a part
  of which every tensor is replaced is not opened (so it may be missing). The file is a part of
  the opened model for everything that goes by parts: the reader of the rows, and the identity
  of the files that keys the prompt cache on the SSD, the expert usage profile and the drafters
  (`files::identity` over `Gguf::path`), so another table is another model for them. The table's
  own type decides `NgramShape::ty`; its rows must be the model's width and cover what the hash
  heads address (`Config::ngram` refuses by name). A table by type is a file of
  `Named::tables`, which a load by name fetches in place of the quant's own last file
  (`Quant::table`, `Quant::files_with`).
- **Its vocabulary** names the pre-tokenizer `qwen4` (Qwen3.5's words; a word that is a token is
  that token, `ignore_merges`) and makes `<think>`, `</think>`, `<tool_call>` and `</tool_call>`
  control tokens, which a reply writes as their text (`chat::preserved_tags`). Its template writes
  thinking without white space around the tags (`<think>...</think>answer`, `<think></think>` for
  none) and a tool's result as a turn of its own; the model writes `</think>` the same way.
- BF16's file stores the shared experts' gates as `[2048, 1]` where the quants have `[2048]`
  (`Table::vector`, which compares shapes ignoring trailing 1s: `ares_gguf::trimmed_dims`).

How close the device is to the reference, per layer and over all layers, is in
[`qwen4-35b.md`](../experiments/qwen4-35b.md): each layer as close as Flash-Next's, the difference
over all layers four times as large.
