# Prompts of Flash-Next

A step of up to eight rows (generation: one row per sequence, with an MTP block the drafts they
verify) runs as described in [`flash-next.md`](flash-next.md). A prompt is read in wider steps:

| Way | When | Rows | Scratch |
| --- | --- | --- | --- |
| [Wide step](#wide-steps) | A piece of a prompt between rounds of generation | Up to the parts' own rows (`step_rows`, `--ubatch-size`) | The parts' own |
| [Lent step](#large-prompt-steps-on-lent-vram) | A prompt read alone, where the model does not read layer by layer | Up to `--batch-size` (8192 by default) | VRAM the expert slots lend |
| [Pass](#long-prompts-layer-by-layer) | A prompt wider than the own rows, where the model reads layer by layer | Up to `--batch-size` (32 768 by default) | The own scratch per micro-batch (or VRAM the expert slots lend for micro-batches wider than the own rows), plus a small loan per row |

The expert store's side (tiers, promotions, guesses) is in [`experts.md`](experts.md).

## Wide steps

A piece of a prompt, up to `Model::prompt_rows` rows (for this model `Model::max_rows`, with the
newest token of every generating sequence riding along), runs every layer at that width
(`mixture/part/wide.rs`, `mixture/misses.rs`).

- *Mixers, n-gram block, recurrent layers, attention* take the rows as they are (the kernels were
  written for the 27B's prompts).
  - Dense products go through the tile kernels (`Kernels::product`) in the activation form the
    device and type ask for: the int8 rows the fused kernels already leave (`mix_quant`,
    `gated_norm_quant`, `hidden_quant`), or f16 rows (`prepare_mixed`, `gated_norm_f16`,
    `hidden_f16`) for a type whose measured path is f16, and for every type with exact products
    (`Options::precision` `Exact`, a test tool).
  - Each quantized type takes its own form, by its path measured on the device (capped or not),
    as the 27B's chooser does per matrix. Where a part's dense matrices differ (a type with no int8
    tile kernel, such as the Q2_0 of three shared-expert downs in the IQ2_XS file; or the measured
    paths of a full-rate card, e.g. Q6_K, Q3_K, Q5_K f16 against IQ4_XS, IQ4_NL, IQ3_S, IQ3_XXS,
    Q8_0 int8 on the RTX 4060 Ti), the kernels that write a product's input write both forms
    (`Part::wide_f16`, `Part::wide_int8`).
  - Float matrices (the mixers', the router, the indexer projections, the recurrent gates, the
    n-gram projections) go through the float tile kernels (`Part::wide_float`): the f32 activations
    are converted to f16 rows in their own scratch, and the sums are f32 whatever the step's
    precision. The range of a float matrix's weights is read at load (`Mat::range`). A matrix with a
    weight beyond f16, or of a width the tile kernels do not take, is multiplied eight rows at a
    time by the decode kernel on four streams (a launch of eight rows takes about 90 us whatever it
    multiplies).
  - The fused read of a stream mixer is made for few rows, so a wide step reads mixers with
    separate kernels. On CUDA these are made for it (`Mixer::wide_read`), each leaving the next
    product its input as the f16 rows it reads. On NVIDIA's cards there are four launches
    (`kernels/q4_prompt.cuh`, two of them ported from Basalt):
    - `ares_q4_prompt_read`, a block a row: the write of the half before, the norm, the normed
      streams in f16, and `inject`, whose four rows of weights were four blocks as a product of
      their own. A thread holds its values of the streams in registers from the write to the end;
    - `down` on the tile kernels in pieces of K ([`kernels.md`](kernels.md), "A matrix with few
      rows"), its parts in the scratch of the gate, the only use a read has for it then;
    - `ares_q4_prompt_squash`: the sum of the parts and the low-rank values;
    - `ares_q4_up_mix`: `up` in tiles of 128 rows of the step (64 for a step of up to 64) by 32
      values of the mixed input in every stream. The sums stay in registers and go into the gated
      mean and its quantization, so the gate, four times the mixed input, never goes through
      memory. Both tiles give a row the same bits.
  - Which kernels read a mixer is decided once for all steps of more than 8 rows, never by
    their rows, so a row has the same bits however a prompt is cut into such steps (`Q4Kernels::mixes_in_up`: at most four streams, a type
    without a factor, a block's shared memory). `kernels/q4_wide.cuh` has the steps apart
    (`ares_q4_wide_read`, `ares_q4_wide_squash`, `up` on the tile kernels, `ares_q4_wide_mix`):
    for AMD's cards, and in part for a LoRA delta, which is added between a product and what reads
    it. One on `down` or `inject` needs the normed streams in f32 (`ares_q4_wide_read`), one on
    `up` the gate in memory; so does a weight of `up` beyond f16.
  - Elsewhere (Vulkan) it is the chain of pointwise kernels with a product and a conversion per
    matrix (`Mixer::chain_read`).
- *The router* is a float product (`ffn_gate_inp` is F32) plus `pick_rows`: every row's pick ids
  and weights in the form `ExpertRowKernels::plan_rows` reads, without the decode kernels' groups
  of eight rows.
- *The routed experts run in rounds.* The many-row kernels do not wait on the device for an
  expert without a slot, so in a wide step the host takes part in every layer (`Misses`).
  - When the layer is enqueued, the first round gets a table of every expert with a VRAM slot
    (`ExpertStore::vram_slot`), and the device computes them while the route record travels to the
    host.
  - The record gives each expert's pair count. Experts without a slot are the layer's
    **misses**, most picked first. A step that misses nothing has one round.
  - The layer's plan is made once; the host never waits inside a call: the caller serves the
    store between the steps of `Misses::advance`.
  - The store's heat counts an expert once per step of the part's own rows (`record_counts`), as a
    decode step does. A wider step counts as the own-row steps it stands for, at most once per row
    that picked the expert. (Counted once a step, a pass of a whole prompt weighed as one token, and
    the next turn, which replays the prompt's last rows, missed its experts.)
- *The CPU takes the misses few rows picked* (`expert_store/hybrid/wide.rs`). A layer of a wide step or a
  pass misses hundreds of experts, and an upload costs the same whatever
  rows use it (0.43 ms on the RTX 4060 Ti's x4 link; the CPU computes a row of one in
  microseconds).
  - The part copies the layer's mixed input (int8 codes and scales) to page-locked memory on the side
    stream (`Part::cpu_act`), in steps of as many rows as 32 MiB hold (`Options::wide_cpu_rows`: 32 768 of
    Mistral 5 Nano's 768 values, 13 107 of the 35B's 2048).
  - When the record arrives, the store splits the misses in the RAM tier between the CPU and the
    link by the cost model (`CostModel::split_by`: the fewest rows to the CPU, behind the uploads of
    misses only the file holds). What the CPU takes is so much for an expert, whose bytes come from
    memory once, and so much for each of its rows; both prices are fitted to the last layers' times
    (`WideFit`). An expert a guess has brought to transit is split like any other: kept from the CPU, such
    experts make every guess look right, and short prompts wait for the uploads of more and more of them.
  - The CPU computes its share in one job over the rows that picked them, the experts
    held in their RAM slots: a `RowsJob` where the types have kernels for many rows, else a
    `LayerJob::with_rows`, which reads an expert again for every eight rows
    ([`kernels.md`](kernels.md#experts-on-the-cpu)). The part adds the sums behind the rounds, 1024 rows at a
    time (`Part::add_cpu_sums`). The layer ends when both have.
  - Those experts' arithmetic is the decode steps' (8-bit activations), not the many-row kernels'
    f16.
- *The misses pass through transit* (`expert_store/transit.rs`). A prompt slice uses far more of a
  layer's experts than the layer has slots, each for all its rows at once and then no more. So a
  missed expert takes no slot: the store uploads it into a small pool of transit slots on its
  device, which belongs to no layer, from its RAM slot (which keeps it) or, if no tier holds it,
  from the file through staging slots in host memory (`ExpertStore::transit_want`). Nothing is
  evicted and no table entry is written, so the uploads start with the record, next to the first
  round, and every read of the layer is submitted at once. Whenever the device has finished a round
  and half of the transit slots hold arrived experts (or all that are left, or nothing more is on
  its way), those are the next round's table; its outputs `red.add` into the same rows' sums, in
  fixed point, and the CPU's sums too (`add_cpu_sums`); when the layer is done its rows' sums go
  into their outputs once (`Part::fold_experts`). A finished round frees its transit slots.
- *What a prompt used takes slots by its heat, on the device.* When a round that read an expert from
  transit has ended (`transit_release`), an expert that finds a free VRAM slot of its layer, or is
  hotter than the member that would leave (by the swap margin, `SwapRule`, when that member must be
  copied down to RAM to be kept), takes that slot: its bytes are copied on the device and the table
  entry follows (`SlotDevice::adopt`, in the order of the copies down, so no upload waits), at most
  half of the transit slots at a time. That is how the warm-up fills empty tiers and how VRAM
  follows a prompt without an upload. An expert from the file that is hotter than what the RAM tier
  would give up is copied there from staging; the others are forgotten. Evicted experts go down to
  RAM as always.
- *Sizes* come from the budgets at load (`StoreConfig::plan_transit`):
  - transit holds half of a layer's experts that the device computes and that have no VRAM slot (56
    to 58 slots of 1.44 MiB per device with two cards on every layer), taken from the bytes for
    slots;
  - staging holds twice a layer's experts that no tier holds (165 to 250 slots, by the tier's RAM),
    at most an eighth of each tier, and never the two rounds of RAM slots the store plans the tier
    with;
  - what VRAM holds counts each expert once, on its owner (`Layout::vram_held`);
  - a tier that has only the slots a decode step needs has no transit: its misses come into the
    layer's slots in batches, each giving way to the next (`ExpertStore::routed`);
  - a device with room for every expert it owns gets bytes for slots cut to its experts and a 64th,
    with transit on top as far as its room goes.
- *Guesses.* The next layer's router runs on the rows and the store reads what it names into
  staging ahead of the record ("Guesses in wide steps and passes" in [`experts.md`](experts.md)).
  `Feed`'s older guess (what the wide step before missed in the layers ahead, distance from
  `ares_weights::Lookahead`) is off (`ModelOptions::read_ahead`): it is mostly wrong and costs more
  than it gives ([`flash-next-prompts.md`](../experiments/flash-next-prompts.md)).
- *Two devices on every layer:* the mixer routes. The worker's host thread reads the record from the
  mixer's board (once `Flow::enqueued` says the mixer has enqueued the layer), uploads it, and builds
  its table from the experts it owns (`Placement::owner`). The mixer pushes the mixed input of both
  halves to the worker as f32 rows with a flag per row; the worker quantizes them. The worker's
  exchange is two launches in a wide step: its kernel has a block per row, and blocks that wait for
  the mixer's input must not keep blocks that push the partial output the mixer needs first from
  running (with more rows than resident blocks, a single launch stood still).
- *What stays at eight rows:* the host share and the decode kernels' buffers, the per-layer copies
  of the input rows the CPU reads, and the store's reserve (`StoreConfig::max_rows`). Only a step's
  scratch scales with its rows.

**`step_rows`** decides the rows a model keeps scratch for: the largest power of two up to 4096
whose scratch (`Frame::step_bytes`) is at most a thirty-second of the smaller device's memory. The
scratch is about 0.7 MiB a row for Flash-Next, and every byte of it is a byte less for expert
slots. `--ubatch-size` takes a smaller number; a larger one is not a scratch the model keeps (see
"Two sizes of a step").

## Large prompt steps on lent VRAM

`expert_store/scratch.rs`, `Part::lay_out`, `Flow::lend`. A step reads every expert its rows pick
once, so a long prompt in 512-row steps reads the file's experts again every 512 rows (each slice
picks 40 to 80 % of every layer). Strata reads prompts in chunks of 8192 and pays the chunk's
buffers with expert-cache slots it lends for the chunk and refills after (Strata `DETAILS.md:1330`,
`BATCHING.md:241`). Ares does the same.

- *Two sizes of a step.* `--ubatch-size` (`Options::own_rows`, `Model::own_rows`; by default
  `step_rows`, 512 on two 12 GiB cards) is what the parts keep scratch for. `--batch-size`
  (`Options::max_rows`, `Model::max_rows`; 8192 by default) is the widest step, which only a prompt
  read alone takes.
  - Above what the devices would give, `--ubatch-size` asks for the width of a prompt's
    micro-batches, not for a scratch the model keeps (#409): the parts are opened for steps of
    that many rows with `own_rows` at the default, and a pass runs its micro-batches on the
    scratch the expert slots lend for it, beside the rows it keeps there. The slots lend that
    only where it costs the pass no rows, and only to a pass longer than the width (`micro_width`);
    else the micro-batches stay at the own rows, and nothing is laid out or kept for the wider
    scratch (`Flow::lend`: `--batch-size` no wider than the width asked is not taken, and the
    log says so). A width is never wider than `--batch-size`. A pass whose lent scratch the
    slots cannot lend any more when it begins (they gave slots back to other programs since the
    load) is laid out in micro-batches of the own rows (`place_pass_at_a_width`), and every part
    opens it at the width its loan was laid out for. What the widest step needs besides its
    scratch (inputs and plans, the two-card exchange) is sized for it for good, as for a lent
    step. Where a prompt is not read layer by layer (K and V in exact tiles, or a DFlash
    drafter), `--ubatch-size` above the default is the width of the lent step, which takes the
    rows the slots lend, the log says how many.
  - The plan sizes it by what each device's slot pools would lend (`batch_rows`). Once the store is
    built, the parts take the most rows up to it, in multiples of 256 (`widest_rows`; of the own
    rows where those are fewer), whose scratch every device's slots lend in pieces
    (`ExpertStore::lendable_pieces`, `Frame::new_in`). The model's `max_rows` is that; the log says
    it.
  - The estimate counts what the drafters take of the bytes for slots on the head's device;
    without it, parts were opened for 8192 rows (buffers 160 MiB larger for good, 48 slots fewer)
    while the store lent 4096.
  - A wider step's scratch (486 KiB a row on the part with the streams of the IQ2_XS file, where
    the buffers of the mixer read, the recurrent or attention half and the n-gram block share one
    place, as a layer uses them in turn; 725 KiB with them apart, as the own scratch keeps them,
    where a draft window keeps the n-gram block's `nrm` until its commit) lies in lent VRAM.
    Everything else a step needs (inputs and plans, the two-card exchange, the predictions: about
    50 KiB a row, and 24 KiB a row of page-locked RAM) is sized for the widest step for good.
  - `Part::lay_out` points each step's scratch at its own buffer or at the loan (`Frame`'s two
    layouts, `own` and `s`) and writes the zeros and status word a step reads there.
- *The loan.* Always the last slots of the device's pools, largest pool first, a piece of each the
  scratch needs (a pool's slots lie in one allocation; the scratch is laid out so no buffer is cut
  by a piece's end; `Pieces` maps an offset to its piece). So it lies at the same addresses every
  time, and the mixer knows from load where the worker's lent scratch takes its input
  (`Ports::lent_raw`).
  - The store lends piece by piece (`ExpertStore::lend_pieces`) and keeps what it lent when a later
    pool's slot was busy, until the next try.
  - The slots belong to every layer of the pool, so the layers give their coldest slots in
    proportion to what they have above a loan's floor (a row's picks, 10 for Flash-Next,
    `ExpertStore::scratch_floor`). What those held is evicted as usual; experts in the lent slots
    that stay move on the device into the slots given (`SlotDevice::adopt`), behind the table entries the
    store has written so far (`SlotDevice::order_moves`): a promotion's may still be on its way, and the
    last one written is what the kernels read. The bookkeeping is the
    RAM tier's for the pieces it gives back (`Tier::vacate`).
  - A lent number is set aside in its `SlotSet` (`SlotSet::set_aside`): nothing takes it until the
    loan ends (`Tier::reopen`). This loan of scratch is not an upload "on loan" (`SlotSet::lend`);
    the names keep them apart: `ExpertStore::lend_pieces`, `StoreStats::scratch_loans`.
  - The first part to begin a wide step lends on every device and waits until nothing touches the
    device's slots (no read, upload or adoption on its way) and the moves and copies down have run.
    Only then does the step begin for the store.
- *The MTP block's slots first* (#192). A loan takes a drafter's layer's slots before any of the
  model's: its pools come first, and in a shared pool it gives all it has (floor 0) before the
  model's layers give any (`Tier::vacate`'s first members). A prompt read alone is when no sequence
  drafts. While the loan holds such slots the model says its drafters are paused
  (`ExpertStore::drafter_on_loan`, `Model::drafters_paused`) and the conductor asks them for
  nothing; when the loan returns, promotions refill the slots from RAM (`return_scratch`). A store
  without the CPU half has no such promotions and lends none of the drafter's slots.
  - A sequence that generates beside a pass drafts nothing until the pass is done. On two cards
    that cost nothing: the sequence wrote 17 to 18 tokens a second either way, and the pass ran 2
    to 5 % faster ([`qwen4-35b.md`](../experiments/qwen4-35b.md), "Drafting pauses beside a pass").
  - On one card, the block's slots come back empty, and until promotions refill them a sequence
    decodes 2 to 4 % slower with fewer drafts accepted (#192).
- *Steps beside a loan.* A step that runs while slots are lent (a generating sequence's rounds
  between a pass's pieces, or the first step after a wide one) finds a layer with a row's picks in
  VRAM, below the floor its RAM slots were planned beside (`Floors`).
  - Its misses go up where a slot the step did not pick is free; the CPU computes all others,
    whatever RAM holds. An expert the CPU computes keeps its RAM slot only until its job has run
    (`poll_cpu`), so the experts still to be read take the slots of those done, in turn if they must
    (#71; test `a_step_beside_a_loan_that_holds_every_slot_it_can_give_ends`).
  - A store without the CPU half (`Serve::Stream`) keeps a step's picks in VRAM beside a loan
    (`ExpertStore::scratch_floor`; test
    `a_streaming_step_of_many_rows_beside_a_loan_of_all_it_can_give_ends`), so it lends
    `(max_rows - 1) * top_k` slots per layer fewer. The width of a prompt step (`batch_rows`,
    `mixture/runtime/plan.rs`) still counts a row's picks as the floor in every mode, so under
    `Serve::Stream` (a measurement mode, not the server's) it plans with more lendable VRAM than the
    store gives.
- *The way back.* The slots go back, empty, at the end of the first step that does not run on them
  (that step's start still reads what the last wide step left: the MTP block follows the rows of
  the step before from the part's residual). When the engine idles first (`Model::idle`), they go
  back then, as does the loan of a pass that has read its rows. Where the block has not followed
  the step yet (its request ended with the prompt), the conductor first runs a record without rows,
  whose start follows it (`Model::follow_is_due`). Until 2026-12-27 it did not: the block followed
  the bytes of the experts that had taken the slots, and its next chain ended the engine with
  "writing K and V reported status 0x1", or drafted worse without a word (#570;
  `the_mtp_block_follows_a_lent_step_before_the_engine_idles`). Empty slots fill as always: the
  hottest experts of RAM (`promote_hot`, every free slot at once, started as the slots return and at
  every step's end), the idle fill, what steps upload.
- *Who gets the wide step.* A prompt read alone. A generating sequence never shares a step with a
  loan (it rides along only in pieces of the own scratch), so nothing it holds in VRAM is lent while
  it generates. A request that arrives during a wide step waits for that step, then for at most one
  piece. The planner keeps every step with rows of more than one sequence within the own rows
  (`ares_sched::Limits::shared_rows`): a model that reads layer by layer refuses a step of two
  sequences (`tests/cache/prefix.rs` `long_prompts_that_come_together_are_read_one_at_a_time`).
- *Exact?* A wide step's rows use the same kernels as own-scratch steps; what differs is the step's
  shape (the attention plans' pieces; the experts' sums are fixed point, the same bits in any order
  of their adds). `a_prompt_read_alone_runs_on_vram_the_expert_slots_lend`
  (`tests/qwen4exp_runtime.rs`) checks the answer against the CPU reference in every placement. A
  loan leaves few experts in VRAM, so the CPU computes more of a lent step's misses from int8 rows,
  and a near tie upstream can go either way: about 1 run in 200 turned the first token after one
  prompt of the made-up model ("Two first tokens after lent steps" in
  [`flash-next-prompts.md`](../experiments/flash-next-prompts.md)).
  `lent_steps_with_the_cpus_share_give_the_reference_token_run_after_run` checks a prompt without
  such a tie.

## Long prompts layer by layer

`mixture/runtime/pass.rs`, `mixture/part/pass.rs`, after TokenWing's layer-major prompts. A lent
step still reads the file's experts once per 4096 rows, its scratch costs 0.5 to 0.7 MiB a row of
slots, and an arriving request waits for the step in flight. Where the model can
(`reads_layer_by_layer`: micro-batches the many-row kernels take, K/V without an exact pool, no
DFlash drafter; every placement), a step of one prompt wider than the own scratch runs as a
**pass**.

Why it pauses instead of running as one step: a step is what an arriving request waits for, and a
512-row step already takes more than a second, so a pass inside one unstoppable step would keep
every other request waiting for seconds.

- *The order.* The step's rows are cut into **micro-batches** of the own rows (512 here; the last two
  share the rest when the last would be narrower than 16 rows), or of as many rows as
  `--ubatch-size` asks above them where the slots lend the scratch for that beside the pass's
  rows. The last micro-batch holds at most the own rows whatever the width: its residual is copied
  to the own scratch for the step after the pass. For each layer, every micro-batch
  runs the layer up to its router and shared expert, as a step of its own rows would (its record
  and attention plan, made when the pass starts, go to the inbox from a ring of four page-locked
  buffers, `PASS_RING`); then the layer's routed experts run once for every row (`Misses` over all rows, rounds
  over the chunks below); then the next layer. Each micro-batch's K/V and recurrent state of a layer
  are written before the next micro-batch's of that layer and after its own of the layer before, so
  every row sees what a step of all rows would. Only the attention plan's pieces differ, as between
  any two step widths; the experts' outputs add in fixed point (the chunk's `sum` buffer), so their
  order does not matter.
- *Routers first.* Where router and experts read the streams in front of the layer's mixer (Mistral 5 Nano,
  `Experts::early`), the routers of every micro-batch run before any of its mixers (`Part::pass_route`), a few
  milliseconds a layer. The host has the layer's picks then, and the link and the CPU bring and compute the
  misses while the device computes the mixers; the rounds go in between two micro-batches
  (`Flow::advance`). Nothing is guessed for such a layer. From its routers to its experts' end a layer
  is not paused, so an arriving request waits for one layer. A model whose router reads behind the mixer keeps the
  order above.
- *The rounds are planned on the host* (`mixture/part/rounds.rs`). The kernels compute items, an expert and up
  to 64 rows that picked it. In a pass the host sorts the picks by expert when they arrive, and writes the
  plan of each launch: the experts this round has, whole tiles of 64 rows and the rest in the smallest
  tile that holds it, as many pairs as the buffer of the hidden values holds (104 MiB). So a chunk has 8192 rows
  whatever its experts' width. A plan the device makes (`plan_rows`, which wide steps keep) covers all pairs of a chunk, so its hidden
  values must fit at once: until 2026-12-30 that cut Mistral 5 Nano's chunks at 1290 rows, and a pass
  read every expert's weights once for each, for some 25 rows. The plans go up by the device's cores,
  as the inboxes do. The first round waits for the picks.
- *Overlap by layers.* On a split by layers the pass's chunks can be **groups** of one chunk each
  (`PassGroup`): a device runs its layers for a group, writes the group's last layer into its
  residuals, sends them to the next device and goes on with the next group while the next device
  receives and computes the group before. Every group keeps its chunk's buffers in the loan, so a
  group handed over is not overwritten; a layer's experts are brought once for each group's rows. A
  last chunk under a quarter of the group before is merged into that group, so its few rows do not
  bring the layer's experts once more. A pass of one chunk (8K rows at most) is one group and does
  not overlap. **Whether a pass goes in groups is chosen for each pass** when it takes its loan
  (`runtime/hand_over.rs`, `Flow::choose_hand_over`), from what the machine measured, and stored in
  the loan so that every part reads the pass the same way: the groups overlap the next device's
  stage but bring the layer's experts again for each group, which costs little where the RAM tier
  holds them and an exposed read where the drive must deliver them (`--ram` too small for the
  experts VRAM does not hold: 9 to 13 % slower than read whole, measured 2026-12-21). Each part
  keeps a decayed mean, per row of a layer, of what its layers took without their wait for experts,
  and per layer, as the last value (not a mean: the tiers change from pass to pass, the first pass
  after a load is the coldest and the RAM tier is elastic), the time it waited for experts with
  nothing else to run in the last pass read whole and in a group of the last pass in groups
  (`StageCost`; the wait is what the tiers and the drive cost as they deliver now). A group waits as
  the last pass in groups measured it, or, where a pass read whole came after, as long as that
  whole pass (it brings the experts again). A group's stage is its compute plus the part's summed
  waits, and `choose` times the pass both ways: each part's stage of all the rows one after the
  other against the parts' stages of the groups as a pipeline. The pass goes in groups only when
  that is shorter, so a RAM tier that shrinks turns the next pass to whole whichever way the last
  pass went. What is not measured yet (the first pass) is read whole, as before the hand-over. The
  log says the choice and its numbers for every pass of two or more groups
  (`ModelOptions::hand_over` forces either way for tests and measurements). A pass in micro-batches
  wider than the parts' own scratch (the lent width, #409) has chunks of up to sixteen of those,
  so its groups, and the quarter of a chunk below which a group is not measured, follow its width
  (`PassRun::chunk`). The counters of parcels
  sent and released are kept per hop (`Flow::pass_sent`, `pass_released`, `pass_stopped`), so a
  split over three or more devices checks each link. A pause stops all devices: the waiting loops
  (`await_parcel`, `await_room`) and the layer loop stop when another part paused
  (`Flow::pass_paused`); a part with a device before takes every parcel already sent into its
  micro-batch's chunk buffer (until the sender says it has stopped) and a part with a device after
  waits until that device has taken everything it sent, so no parcel is left in a link for the
  steps between the pieces. Each device goes on where it
  stopped. Prompt progress counts what each part has seen done (`pass_share`): the layers of the
  parts before it for the micro-batches it has received, then its own groups, layers and
  micro-batches. The step's share keeps the largest count, so the device ahead, which may run a
  group before the next device has run it, never reports more than the work done.
- *What a row keeps* between layers lies in VRAM the slots lend for the pass, in **chunks** of up to
  sixteen micro-batches or 8192 rows (`chunk_rows`), each buffer of a chunk in one range and one
  piece of the loan: the residual streams (40 KiB a row on Flash-Next), the layer's MoE output (the
  gated shared expert's plus the routed experts') and inject values, the experts' f16 input, the
  router's picks (`ExpertKernels::pick_rows_into`). The hidden values and the plan of a launch are
  shared by the chunks. About 56 KiB a row (100 MB with a worker's 15 KiB
  a row; it keeps no streams), against 486 to 725 KiB a row of a lent step. While a micro-batch runs,
  `Part::at` maps the scratch's residual, MoE output and inject values to its rows of the chunk.
- *The loan* is sized for the step's rows (`Flow::lend_pass`): a 17 000-row prompt lends about
  0.9 GiB where a lent step of 4096 rows took 2 GiB. With micro-batches wider than the own rows
  the loan holds their scratch as well: it takes the last slots of each pool, where the parts
  found it when they were opened (so the mixer knows where its worker takes the mixed input),
  and the rows of the pass lie in the slots below.
  - A pass that follows one that has read its rows takes its loan over when its rows fit; any other
    step gives it back before it begins.
  - A pass that has not read its rows keeps its loan against everything: a pass of other rows is
    refused (`Flow::lend_pass`), and a step of the own rows that would run as a one-micro-batch
    pass (for the copy of the far slots) runs on the own scratch while one is paused
    (`MixtureDevice::pass_of`, `Flow::pass_waiting`). Taking the paused pass's loan restarted it
    from its first layer with its sequence's state past its rows ("the rows of slot 1 start at cell
    8851 and its sequence is at cell 10572", #285). A paused pass of one micro-batch goes on as a
    pass by its loan alone, not by its pages beyond VRAM, which can all be freed between pieces.
  - The last micro-batch's residual is copied to the own scratch, where the MTP block reads it at the
    next step's start, so no step after the pass reads the loan.
  - The widest pass is what every device's slots can lend for (`pass_span`, the model's
    `max_rows`), at most `--batch-size` (32 768 by default). A prompt longer than that is read in
    the fewest passes of equal rows (`Conductor::limits`): 33 689 rows in two of 16 845, not
    32 768 and 921. The pass of 921 rows brought every expert as a wide one does and held the
    device for its CPU share (1.9 s of the prompt's 17.6 s on an RTX 4070), and the loan of the
    wider pass evicted twice the experts (#304, #248;
    `a_prompt_longer_than_a_pass_is_read_in_passes_of_equal_rows`). Only where the tiers start
    with a place for every expert of each layer (`places_for_every_expert`, the store's slots in
    VRAM and RAM): else every pass reads the experts its rows pick from the drive, and the model
    says so (`Model::passes_read_the_drive`), so the prompt is cut at the widest pass, whose
    short last pass picks fewer. Flash-Next's 33 678-token prompt on an RTX 4070 at `--ram 16G`
    read 119 GiB from the drive in two passes of 16 839 rows and took 104 s, against 101 GiB and
    90 s cut at 32 768 (`a_prompt_whose_passes_read_the_drive_is_cut_at_the_widest_pass`). The
    load's log names the cut ("the tiers hold a place for every expert" or "lack").
- *Interruptible.* Before every micro-batch but a step's first, the pass may **pause**
  (`DeviceModel::paused`, `StepOutput::paused`): when the engine was asked something since the
  conductor last took its commands (`StepContext::asks`, raised on every request and cancellation),
  or when the record's time for the step has passed (`RecordView::pause_after`). Nothing of a paused
  step is committed. The conductor keeps its part, plans the other sequences without it, and writes
  its rows again in its turn: alone when nothing else runs (no time bound); else in the share's turns
  for prompts, for about `piece_ms` (650 ms) while something generates or a short prompt waits,
  without a bound otherwise.
  - *Who goes first in such a turn* (`Conductor::beside_the_paused`). Another prompt of the same
    priority that a piece of the own rows reads whole shares the time with the pass: such prompts go
    first until their steps have taken as long as the pass has run (`Conductor::pass_lead_ms`). So a
    short request is answered between the pass's pieces, whatever other long prompts wait, and short
    requests that never end double the pass's time at most (a prompt of several passes that also
    takes turns with others, as below, can so take about four times as long). A prompt of a better
    priority goes first at any length (a long one in pieces). Every other prompt waits for the
    paused pass and is then read in a pass of its own.
    Tests: `tests/cache/prefix.rs`
    `a_short_request_beside_a_paused_pass_is_read_whatever_else_waits`,
    `a_long_prompts_passes_and_short_ones_without_end_take_turns`,
    `short_requests_beside_a_pass_have_the_time_it_has_run`.
  - *Which prompt gets the next pass* (`ares_sched::next_alone`). The one whose turn it is, and
    after a pass of that one the shortest of the others that need a pass, if it is shorter than what
    is left of the first. So an agent's turn waits for one pass of a very long prompt and not for
    all of them. Every pass is as wide as without the others, and brings its experts once. A pass
    that only replays rows does not count as the prompt's
    (`a_prompt_of_one_pass_goes_between_the_passes_of_a_long_one`).
  - *Why the others wait.* No other wide step runs while one is paused (the model keeps one paused
    pass and its loan). A piece of a long prompt brings about as many experts as its pass brings
    for all its rows, on the few slots the loan leaves: two 8000-row prompts read at once in pieces
    ran at 37 tokens a second each on an RTX 4080 with most experts off the card, against 700 to
    1300 alone (#165; `tests/cache/prefix.rs`
    `a_long_prompt_beside_a_paused_pass_waits_for_it_and_is_read_in_a_pass_of_its_own`,
    `a_long_prompt_beside_generation_and_a_paused_pass_waits_for_that_pass`).
  - The same holds with no pass paused: when the prompt that goes next is one a piece reads whole,
    the prompt step leaves the longer ones out, and they wait for a pass. Several prompts that wait
    while nothing generates are read one at a time: the first alone, as wide as a prompt read alone,
    pausing for short ones and when a request arrives; the next in a pass beside the first's
    generation. A pass holds the rows of one sequence; on the
    expert rig (`tests/prompt_reads.rs`) two prompts in turn bring at most twice what one pass of
    both would, and their pieces many times that.
  - The paused sequence never gives way, neither to a page shortage nor to a better priority
    (`Claims::keep`: its state is neither before nor after its rows). Cancelled, nothing of it is
    kept and the next record gives the step up (`RecordView::gives_up_paused`). Each part gives up
    the loan of the pass it kept by the pass's number (`Flow::pass_done`, which marks no loan without
    one), since the first part to begin that step may already have lent to a new pass.
  - So an arriving request waits for at most one layer of the pass in flight: its experts and
    one micro-batch, or a whole layer where the routers run first; then it runs its own steps.
- *How far it has got.* After every micro-batch the part raises the step's share
  (`StepContext::share`: micro-batches of the model's layers done, of all of them, the layers before
  a part's own counted). The conductor reads it about once a second and at every pause, for the
  request's prompt progress ("Prompt progress" in [Server](server.md)); a count of finished rows
  would stand still until the last layer.
- *The CPU's share* of a pass: each micro-batch copies its rows'
  mixed input to the host where they lie among the pass's rows, the misses are split between the CPU
  and the link from the pass's picks as a wide step's are, and the CPU's sums go into their chunks'
  rows (`a_prompt_read_layer_by_layer_has_the_cpu_compute_its_misses`).
  A step between the pieces of a paused pass waits for the copy of the micro-batch before it, since it
  writes the scratch the copy reads, and a prompt read there leaves its own rows for the CPU behind the
  pass's (`the_cpu_reads_the_rows_of_a_paused_pass_whatever_runs_between_its_pieces`).
- *Guesses.* A pass guesses the experts of a layer whose routers do not run first, once its first micro-batches are on their way (as many
  as the ring sends ahead; a layer without experts guesses those of the next that has some; "Guesses in wide steps and passes" in [`experts.md`](experts.md)); it
  does not run the wide step's next-layer router.
- *The inbox by the cores.* A micro-batch's inbox (record, plan, hands), its n-gram rows and its
  embeddings go up by a copy kernel (`ares_copy_bytes`) that reads the ring's buffer, mapped for the
  device. A copy on the link's copy engine queued behind every upload enqueued before it on another
  stream: guessed before a layer, the uploads held the layer's first inbox back (3.3 ms a layer of
  a 4K prompt on an RTX 4070, after the last round of the layer before); guessed after its first
  micro-batches, they held the next one's (#304). On Vulkan
  `copy_bytes` is the plain copy: a device has one queue there, which runs its streams' copies
  and kernels in the order they are submitted.
- *Exact?* `a_prompt_read_layer_by_layer_gives_the_reference_answer` (`tests/qwen4exp_runtime.rs`)
  reads a 400-row prompt in micro-batches of 16 and 32 rows (one chunk and several) in every
  placement: the first tokens are the reference's and those of the same prompt in own-row steps.
  `a_request_cuts_in_between_the_pieces_of_a_long_prompt` sends a request 5 ms after a 480-row
  prompt: it gets its first token after 16 ms, the long prompt after 61 to 78 ms, and both answer
  as alone. The conductor's side has tests with a host executor that pauses (`tests/cache/prefix.rs`:
  a paused step runs again until its rows are done; a request runs between the pieces; a cancelled
  request gives its paused step up), and the oracle checks that no step in between reads, saves or
  restores the paused sequence's state.

<details>
<summary>Two devices in a pass</summary>

- *By layers,* each device runs its layers for every micro-batch, and the first hands the residual
  over per micro-batch in the lane's two parcels. The second waits on the host for them, or for the
  first to pause, serving the store meanwhile.
- *A thread that only serves the store* takes its lock only while no thread waits for it
  (`mixture/yielding.rs`, #122). std's mutex is not fair: the second device's wait took the store
  about 30 million times in half a minute while the first device's experts waited up to 26 s at a
  round, and the warm-up pass stood still on every layer split.
- *Two devices on every layer.* The exchanges of a piece are numbered by the pieces in the order they
  run, a block of eight each (a layer's expert output crosses in the next layer's piece of the same
  micro-batch, first, and is numbered again when a paused pass goes on), so every flag only grows.
  - At the pass's end the worker's shares of the last layer's output go one by one, each behind an
    event the mixer records once it has read the one before, since the mixer has one buffer for them
    (#72: they crossed there, and the MTP block followed a mix).
  - A worker has one buffer too, for the rows the mixer sends it. From the second layer on the mixer
    waits for the worker's output of the layer before, which comes behind the worker's read of the
    micro-batch before. The first layer has no such output, so there the worker records an event behind
    its read of each micro-batch, and the mixer sends the next one's rows behind the events of all
    workers. Without it a worker whose thread was late read a mix of two micro-batches, and the answer was
    wrong (`a_worker_late_to_read_its_input_in_the_first_layer_of_a_pass_changes_no_bit`). It was worst
    with a worker that holds experts only, which sends nothing in that layer: a made-up model on a warm
    engine, no thread held back, answered 15 of 1264 prompts wrong (2026-12-30).
  - The mixer decides for both whether a piece runs. A worker that sees the pause looks once more whether
    the mixer let the piece run before it paused: a piece left out has both devices wait for each other
    (`a_pause_that_overtakes_the_workers_look_leaves_no_piece_of_a_pass_out`). The worker folds its
    shared expert's gated output into its experts' output, keeps its experts' input per row, and takes
    the mixer's picks of every row (with their weights) from the host.
  - One page-locked buffer and one event serve every layer. A count of the layers whose copies the
    mixer's thread has enqueued says whose they are (`Enqueued` in `mixture/misses.rs`): a count
    behind a layer means its picks are still to come; its own, that the event says; beyond it, that
    they have arrived (the mixer's thread enqueues a layer's copies only after it has seen the layer
    before's arrive). The buffer holds a layer's picks until both parts are done with them.
  - The worker's thread may look late. The mixer's goes on without it, up to the next layer's copies
    in a pass of at most four micro-batches (its ring of inboxes holds four); in a longer one it
    waits for its device, which waits for the worker. A worker that asked for its own layer's count
    alone waited forever when it came after the next layer's count (#135).
  - Tests: `no_order_of_the_two_threads_steps_makes_a_pass_stand_still` (every order of the two
    threads' steps and the mixer's device), `a_pass_whose_worker_comes_late_to_every_layer_answers`.

</details>

<details>
<summary>Images in a pass</summary>

A prompt with an image is read layer by layer like any other ("Images in a prompt"):

- each micro-batch's record carries its rows' rotary positions (the span's record all of them);
- the embedding part copies the staged rows of the micro-batch's image cells over its gathered rows
  (`rows::splices_within` cuts the step's image runs to the micro-batch);
- the MTP block follows each micro-batch at its rotary positions;
- a micro-batch may embed after the pass paused, so every record that continues a paused step
  stages the same rows again; the conductor holds the images among a paused step's rows
  (`paused_images`) so the image store cannot let them go early, and the tower looks for a paused
  sequence's missing images only after the paused rows;
- in planning, a step is cut at an image whose rows are not there (and at the stage's room) before
  the checkpoints due inside it are named, so they lie inside the rows it keeps; a checkpoint cut
  that leaves one too close to the step's end, or the step no wider than the own rows, ends the step
  at the first of them instead.

Tests: `a_prompt_with_an_image_read_layer_by_layer_gives_the_reference_answer` (400 rows with an
8 x 5 made-up image against the CPU reference); `runtime/tests/images.rs`
`a_paused_step_stages_its_image_rows_again_after_the_store_let_them_go`.

</details>

### Checkpoints inside a pass

A checkpoint of the prefix cache is due every 16 384 fresh tokens and at the anchor (the last page
boundary before a prompt's end or its last `<|im_start|>`, at the roots). Cutting the step there made
the rows after the cut a step of their own that picked nearly every expert again. So a model that
saves inside its steps (`Model::saves_inside_steps`, at least 16 rows from either end) gets those
checkpoints named in the record (saves inside the step: slot, place, position), and the step goes on.

- The conductor takes the places before the step and names their pages at its commit
  (`Cache::reserve`, `attach`).
- The pass cuts its micro-batches at those rows. As each layer passes one, it copies that layer's part
  of the slot (`Frame::layer_slot`: recurrent state, the indexer's carried keys, the n-gram history at
  its layer) into the place (`Places::save_part`). The MTP block's state goes there once the block has
  followed the rows up to the position; the n-gram feed's part is written at once. When the pass is
  done, the place holds what a save at the end of a step at that position would.
- The tail behind the last checkpoint too close to the end is a step of its own.
- *Locks.* The places are locked where a step's saves lock theirs: after the step's copies and before
  any layer (`Resume::hold`). A lock waits for the device's work, and between two micro-batches of a
  pass on two devices that work spins on the other device's exchanges, which wait for the locking
  thread.
- *Room.* Until the commit names them, reserved places count among the next record's locks
  (`Cache::pending_locks`), so no other place gets the same room. They are taken before what leaves
  the devices is settled, since taking one may give other checkpoints up.
- *Order.* Taken latest first: when memory holds fewer than are due, those nearest the end (which the
  next turn goes on from) get them. The commit names each in order and makes room for it as a save at
  a step's end does, so a later one pushes an earlier one out as after cuts. (Taken all at once, a
  9821-row first turn kept the checkpoint at 8192 and lost its anchor, and the next turn replayed 1635
  rows instead of 99; `real_cache`'s Flash-Next test asserts fewer than 256.) The places a step
  has been given count while the next is taken, so a step saves no more than the cache has places
  for (#491).
- *Replayed rows* save inside a pass as computed ones do. Until #491 they were cut at every
  checkpoint they passed, 8192 rows a pass: 99 328 of them took 141 s where the prompt read anew,
  24 858 rows a pass, took 123 s.
- *Without another place*, with a level on SSD, a save inside takes the place whose checkpoint went
  and that the step's own restore reads (`Cache::reserve`; without a drive the anchor there would keep
  the request's end state out with nowhere to keep it). The record's copies run on the device's stream
  before the step's rows, so the restore has read the place before the save writes it (#90).

Tests: `a_prompt_read_layer_by_layer_leaves_checkpoints_inside_it`; `tests/cache/prefix.rs`
`checkpoints_inside_a_step_serve_a_later_prompt`,
`a_turn_after_saves_inside_a_step_replays_no_more_than_after_cut_steps`.
