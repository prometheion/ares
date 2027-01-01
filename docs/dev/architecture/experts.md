# Experts of Flash-Next: profile, tiers, reading ahead, pruning

The expert store: what VRAM and RAM hold of a mixture's experts, how misses are
served, how slots move, and the pool across models. The tiers' place in `--ram` is in
[`host-memory.md`](host-memory.md); the model's pipeline around the store is in
[`flash-next.md`](flash-next.md); what wide steps and passes do with it is in
[`flash-next-prompts.md`](flash-next-prompts.md).

## The usage profile of the experts

The store's heat outlives the model, as Strata's `expert_profile_save` and Run My AI's usage
table do (`expert_store/profile.rs`, `expert_store/fill.rs`, `mixture/usage.rs`). Without it the
tiers start empty and the first texts wait for the drive.

| Aspect | Rule |
| --- | --- |
| What | The heat of every expert of every layer as the store has it. One count for every expert a step picks, whatever rows pick it (wide steps as decode steps). Times 0.9 every 32 steps, nothing while idle: half of it is from the last 210 steps or so, but the ratios survive the decay, so it ranks by the whole history. Per model layer and expert, whatever the placement: with two devices on every layer an expert's heat is the larger of the two halves (a decode step counts on the owner's half, a wide step on both), seeded on the owner's half. The draft block's experts are not in it. Profiles of format 1 (a wide step counted every row, so prompts outweighed generation) are not used. |
| Where | `<fingerprint>.experts`, 96 KiB for Flash-Next, in the `--cache` directory when named, else the user's cache directory (`$XDG_CACHE_HOME/ares`, `~/.cache/ares`). No option of its own. The fingerprint covers the model's files (size, header, samples, as the prompt cache's store has it) and the shape of its experts. The file repeats what it was made for and ends in a checksum: a profile of another file, a damaged one or another format is ignored, and the log says which (`Ignored`). Written through a temporary file in the same directory, made durable and renamed: a reader finds the old or the new profile, whole. |
| When written | Right after the warm-up of a start that had none; once a minute while steps run (thread `ares-expert-usage`, which compares the store's step count with the last write's); when the model is dropped (unload, clean stop). |

- **The warm-up and the price measurement** (`Model::measuring`, from the runtime's first step to
  its last before a request) learn nothing: their steps neither feed nor age the heat
  (`ExpertStore::learn`), since they route token 0 a thousand times. The server measures after
  the fill below (#70).
- **The start** (`Mixture::serving`, after the runtime's first steps and before it measures a
  step's price): the heat becomes the profile's, and the tiers are filled from it
  (`ExpertStore::plan_fill`, `advance_fill`):
  - VRAM is made to hold every layer's hottest experts: every free slot is filled, and a member
    gives way to an expert hotter than itself (the measurement's steps leave their experts in
    the slots).
  - Behind them, the next hottest go into RAM as far as the tier has room: a free slot, or a
    member worth nothing there (no heat, or a copy of an expert VRAM holds). Nothing in RAM
    worth something is evicted for a fill, and nothing without heat is brought. A record of a
    step that read experts where they lie also holds RAM slots: before a fill gives an expert up
    for want of one, it lets go of such records, once a call (`far_settle`), since no step runs
    then.
  - Reads go layer by layer in file order, VRAM's experts before RAM's in each layer (VRAM's
    pass through RAM slots, which RAM's would otherwise take first), each group as it lies in
    the tensors, 32 at a time as demand reads (three reads of about 0.5 MiB each). Each goes
    into its RAM slot, VRAM's on into their VRAM slot, the table entry behind the bytes; the
    RAM copy is then the first to give way.
  - One that waits in RAM for its upload (the device has 64 on their way) keeps its slot; the
    reads behind it wait instead. Taking it as worth nothing dropped experts listed for VRAM on
    a tier of few slots per layer.
  - A filled expert is a member worth its heat, not an unused guess.
  - The store's lock is let go between turns, so the machine's watch can shrink the tier.
  - Without a profile, the start reads the warm-up text, writes the profile at once and fills
    from the heat the warm-up left (`Mixture::fill_from_heat`). The warm-up is cut after
    120 s (`WARM_UP_BOUND` in `crates/server/src/load/mixture/tiers.rs`): it is there to learn
    which experts a text uses, and its steps wait for the drive at nearly every layer, which on
    a slow drive (or where a prompt is read 8 rows a step) took minutes (#345). It logs a line when it
    starts, its progress every 10 s (tokens read, where the misses came from, bytes from the
    drive) and a line when it ends; the measurement of the price of a step after it does the
    same. `listening` is the server's ready line.
- **A listed fill** (`ExpertStore::plan_listed_fill`: the MTP block's experts before the first
  chains, a session's or test's recorded routing, every expert) follows the same rules, but no
  member gives way. A fill that finds an expert on its way into RAM for someone else (a read
  ahead) takes what that read brings, and reads the expert itself if the read was cancelled.
- **While nothing runs** (no step for a second), the same thread fills from the heat what is
  empty or colder: VRAM's free slots and members colder than an expert outside, and the RAM
  tier's room. VRAM's first, the hottest first over all layers, two experts at a time as
  prefetches (behind every demand read; a demand read waits at most for the four chunks of
  512 KiB a drive takes of prefetches, `ares_io::Config`) and one upload per device. A step that
  begins stops it at once: what is on its way takes its slot when it arrives, and the plan is
  made again at the next idle time. It reads only into the slots the tier holds now, and into
  nothing while the tier gives memory back or holds more than it may; the reads it has on their
  way then are all a release waits for. The pieces the tier takes again are filled.

## Members, loans and promotions

`expert_store/hybrid.rs`, `ares_weights::SlotSet`. While steps run, what VRAM holds changes
slowly and by heat. Misses are served by the CPU or over the link, whichever ends sooner.

- *A miss read where it lies in RAM* (#219, `expert_store/far.rs`). The RAM tier's memory is
  page-locked and mapped for the devices at its host addresses. Each layer has a table of
  experts in RAM beside its slot table (`ares_cuda::FarExpert`: the addresses of an expert's
  three matrices, 32 bytes an expert; 0.31 MiB of VRAM for the 35B's 40 layers, 0.75 MiB for
  Flash-Next's 48, the same in page-locked RAM).
  - The decode kernels read an expert from its VRAM slot, else where its record is published,
    else wait on the device for either (`kernels/expert_layout.cuh`). Both hold the same bytes,
    so the logits equal a run with every expert in a slot, bit for bit (`mixture_pipeline`,
    `where_an_expert_lies_changes_no_bit`).
  - Such a miss needs no upload and no CPU job; if its record was published before the step,
    the kernels wait for nothing the host does. The host is still in the step: every route
    record goes to it, and the flow's lead (`LEAD_LAYERS`) still bounds it, so this alone does
    not make a step a graph can hold.
  - Between steps the store publishes what RAM holds and VRAM does not, holds it in its RAM slot
    (`SlotSet::hold`) and withdraws what VRAM took. A layer keeps `top_k` RAM slots (at most a
    quarter) free of records for the reads a step waits for; the coldest records give way.
  - In a step the host publishes a pick in RAM without a record at once, and a pick from the
    file when its read lands. A step whose reads need more room than the reserve has the records
    of unpicked experts withdrawn at the layer's route record, which no kernel of the step
    reads. If the picks need more records
    than the layer has RAM slots, it holds records in all but one and uploads the rest through
    that one (`expert_far.rs`,
    `a_step_of_two_rows_that_misses_more_than_the_reserve_ends`). Other withdrawals wait for the
    step's end, behind the fence of the next step. Before the tier gives pieces back, every record is withdrawn.
  - The tier is registered with `DEVICEMAP`. With unified addressing (driver 615.78) that maps
    nothing a registration without it does not: the same device address and 8 MiB of VRAM for
    4 GiB either way. The load's probe takes up to 64 MiB of page-locked memory for a moment,
    booked under `--ram` before the tier.
  - Wide steps keep transit and the CPU; a drafter's layer leaves out what VRAM does not hold.
  - *Whether a device reads so* is measured at load (`decide_in_ram`,
    `ExpertKernels::price_in_ram`): what one expert read in place adds to a one-row layer,
    against the same expert uploaded after the host sees an event the step records, and against
    the CPU's job of it. The load logs the numbers (`experts in RAM on CUDA0: ...`). On the
    RTX 4070 (35B): 108 us in place against an upload of 81 us alone. The kernels are launched
    before that upload and wait for it; on a device whose steps are split at the experts they are
    launched behind it, as in its steps.
    Only a device that reads so gets the tables in its kernels. Strata serves misses the same way (q4_lite: a pointer per
    expert into VRAM or page-locked host memory).
  - *What the price leaves out*: it compares an expert that RAM holds. On a device that reads so,
    the decode steps leave the CPU's path altogether: an expert that only the file holds is read
    and then used in RAM, never computed by the CPU, and the draft rows of a window wait for such a
    read also where it costs more than they are worth (`windows.rs` leaves none out). Where most
    experts lie on the drive that may cost more than reading in place gains. It has not been
    measured on a small machine; `ARES_TEST_READ_IN_RAM=never` compares.
  - *Complete layers* (`ExpertStore::is_complete`, only with `ARES_TEST_HIP_AHEAD=1`). Where a
    step is split at the experts, a layer of which every expert is in a slot or published when the
    step begins needs no split: it is enqueued without a wait for the host, once the step's stream
    waits for what the store enqueued before the step (`Flow::look_ahead`,
    `ExpertStore::run_ahead`). Until the step has passed such a layer, its tables stay as they were:
    a promotion that lands meanwhile gets its entry afterwards. Experts without heat are in no tier
    after a fill, so the store reads them into layers whose tiers have the room for all of theirs
    and for the reserve, and the balance between the layers leaves them that room. With
    `ARES_TEST_HIP_GRAPHS=1` a piece of such layers is recorded as a graph; a piece with another
    layer in it is launched. A record that names a pick outside both
    tiers there ends the step with an error, since the kernels may have run without it.
- *A miss* otherwise goes to the CPU or over the link, per layer and step, by measured costs
  (`CostModel`: a CPU job by the layer's expert types and pairs, timed at load and by every job;
  an upload by its bytes and device), so that the later of the two ends first. On a slow link the
  CPU takes more.
- *What an upload takes* is the device's own time: timed events around one upload at a time on the
  upload stream (`SlotDevice::uploaded`), a step's, a promotion's or transit's. The host's clock
  cannot say it. Until 2026-12-25 the time ran until a thread saw the copy done, of the decode
  steps' uploads alone: beside passes 1.4 to 39 ms for a copy of 50 to 90 us, so the passes of an
  agent's turn left to the CPU what the link would have brought sooner, and with every miss on
  the CPU no later upload corrected the price
  ([`qwen4-35b.md`](../experiments/qwen4-35b.md), "Four agents against Strata").
- *An upload* becomes a member only if it takes a free slot or beats the coldest member the step
  did not pick by the promotion rule (`SwapRule`: more than 1.25 times its heat and one pick
  more). Otherwise it goes up *on loan* (`SlotSet::lend`): into the slot of a member on loan, or
  of the coldest member. A member on loan is worth nothing, also when a step uses it again: its
  slot is the first any upload takes, so loaned slots pass from miss to miss and the members
  stay. (If every miss took the coldest member's slot for good, VRAM would follow the last tokens
  instead of the text: 63 to 171 uploads a token, a third to a half of the picks in VRAM.)
- *Promotions*, between steps (`ExpertStore::promote_hot`). Per layer, the hottest experts
  outside and on loan against the coldest members, while the rule holds. A member on loan that
  wins becomes a member and the loser goes on loan, without a copy (`SlotSet::keep_loan`). An
  expert in RAM is uploaded into a free slot or the loser's slot, its entry written when the
  bytes are there and no step is at the layer.
  - As many swaps may be on the link as it does in a step's time beside the uploads steps wait
    for, by the measured times of a step and an upload (one while either is unmeasured). A free
    slot evicts nothing and fills at once: a returned VRAM loan gives back thousands of empty
    slots, and filling them a step's room at a time left the reply after a long prompt at 10 to
    13 tokens/s against 36. The split of the steps' misses counts every upload on the link, so it
    gives the CPU what would wait behind the fill.
  - The pairing runs while both devices wait for the next step, so it walks the slots of the two
    tiers (`SlotSet::holdings`) instead of every expert, skips a layer where no outsider can take
    a free slot and no candidate beats the coldest member, and takes pairs from heaps (`Pairs`):
    the same pairs in the same order as sorting both lists whole, which took 0.5 to 0.65 ms a
    step ([`kernel-profile.md`](../experiments/kernel-profile.md), "Lever 6").
- *At the start and while nothing runs*, the fill makes VRAM every layer's hottest without the
  margin (see the usage profile above): no step waits then.
- *Pools* (`Tier::plan`). The layers whose slots have one size on one device share a pool, as
  many whole layers as the device's largest buffer holds (Vulkan's `maxBufferSize`, 4 GiB on AMD
  and Intel; [`vulkan.md`](vulkan.md), "The largest buffer", #322), so a model may have several
  pools of one size there. Each layer still points at one pool.
- *Slots between layers* (`ExpertStore::rebalance`, `expert_store/balance.rs`, `Tier::move_slot`).
  A pool's slots pass between layers by value per byte (#211, `ares_weights::LayerNeed`): a slot
  spares the picks of the expert it holds times an upload, plus, where the layer's RAM slots hold
  fewer than its other experts, the pick of the one it would push out of RAM to the drive. Until
  the device's uploads are timed, by heat alone. Moves are logged at most every 10 s (`device N:
  ... expert slot(s) moved between layers by value per byte ...`).
  - The RAM tier is planned by the experts VRAM does not hold (`Tier::plan`'s `skip`); copies of
    experts VRAM holds come last, where room is left.
  - A slot number a layer gave up has no memory behind it until the layer takes one again. With
    every miss uploaded (`Serve::Stream`) a layer keeps free slots between steps
    (`refill_reserve`): it frees its coldest members and takes exactly those slots back
    (`Tier::retake`). Taking the lowest numbers given up instead picked a number without memory,
    and the next upload went to slot `u32::MAX` of the pool (#73).

## Floors: fewer VRAM slots than a step picks

A decode step of eight rows can pick 80 experts of a layer. With UD-Q4_K_XL (3.0 MiB a VRAM slot)
that many slots per layer is 12.3 GiB per card on one card or with two devices on every layer.

- Where the CPU computes misses (every `--serve` but `stream`), a card that cannot hold that many
  gives each layer as many slots as its bytes hold, at least a row's picks
  (`StoreConfig::vram_floor`). The RAM tier keeps a row's picks beyond them for the CPU.
- With the CPU, the store keeps no slot free between steps (`ExpertStore::kept_free`), and the
  CPU hands the RAM slots of experts it has done to those still to be read (#71), so the two
  tiers of a layer need not hold a whole step. (Larger floors refused Qwen4-35B-A3B on a 4 GiB
  card: 1.32 GiB of slots against the 1.14 its bytes had.)
- In a step, an upload takes only a slot whose expert the step did not pick (`SlotSet::room`);
  misses beyond those go to the CPU whatever the cost model said. VRAM never evicts a pick
  (`SlotSet::keep_picks`).
- Refusals name the limit: the card, the slots its bytes hold per layer and what a layer needs,
  or the RAM the floors need (then `--ram`).

## One pool for several models

`expert_store/pool.rs`, #120. The tiers of every mixture a process has loaded are one pool. Each
model keeps its own store and slots, so the pool has slot classes of different sizes (a slot
follows its model's quant and expert width; a RAM slot covers the file blocks its read covers).
The log names them when a model joins ("expert pool: <name> joins with slots of ..."). What
passes between models is memory, in the pieces each tier already gives and takes. The watches
over RAM and over the devices decide what all tiers of a place may hold together, and the pool
divides it (`divide`):

| Rule | What it means |
| --- | --- |
| Floor: the hot set | Per layer, the fewest experts that took half of the layer's picks by the store's heat (seeded from the usage profile, #282, then following the picks; the store reports it at every ageing). In VRAM as far as the layer's slots there hold it, the rest in RAM. Floors are served first, so two models used in turn keep their hot sets. |
| Heat of a model | Its steps, aged on one clock for all models: every 32 steps of any model, all times 0.9; nothing ages while no model runs. What is above the floors goes by it: the model in use gets nearly all, an idle one keeps its floor. If no model has run a step, the rest is divided evenly. |
| By value per byte (#211) | Above the floors a byte goes where it spares the process most a step (`divide`'s `by_worth`): what the model's next slot there spares times the model's share of the steps. Each store reports what its bytes spare (`ExpertStore::worth_curves`, a `Worth` of at most 64 steps): in VRAM, the picks a step of the expert a slot holds (heat share times the experts a layer picks a step, measured: `ExpertStore::picks_per_step`) times an upload, once uploads are timed; in RAM, the slots past what VRAM holds times a read from the drive. Only while models share the pool; what no model measured goes by heat. |
| Loans across models | What a model holds above an even share is on loan from the others. When another is asked again, its share grows with its steps (half of the pool above the floors after some 200 steps when the other stops). The holder gives back between its steps, coldest experts first, as a tier gives memory back to the machine. |
| One model | Gets what it can use of what the watches allow: the division of one claim is the claim. |

The log says what each model holds in each place, its hot set there and its share of the steps,
when its allowance moved by more than an eighth (at most every 10 s). Not in the pool yet: K and
V on the SSD (#210) and K and V shared between models of one shape (#43). Tests: `pool.rs`'s,
`ram.rs`'s `two_models_in_one_pool_divide_the_tiers_by_their_hot_sets_and_their_steps`,
`tests/expert_store.rs`'s `a_store_in_the_pool_tells_its_slot_classes_its_steps_and_its_hot_set`.

## Where the CPU workers run

`expert_store/cpu/pool.rs`, `Placement::for_machine`.

- One worker per core: on the first thread of every performance core except those of the threads
  that drive the step (the conductor and one per device, which spin through a step), and on
  every efficiency core.
- A worker spins between a step's jobs (20 ms before it sleeps), so every core with a worker is
  busy through a step.
- Second threads of performance cores get no worker; where they exist, the I/O threads run
  there.
- On a CPU with one thread per core, one more core is left free (an efficiency core where there
  are any), and the I/O threads of the store's reader and the n-gram table's rows are bound to
  the cores without a worker (`ares_io::Reader::run_on`). Without that, on a Core Ultra 5 235HX
  (6 performance and 8 efficiency cores), the I/O thread waited 0.2 ms for a core at each
  completion, and an expert's reads in decode took 3.6 to 5 ms against the drive's 2.0
  ([`ssd-decode-profile.md`](../experiments/ssd-decode-profile.md)).

## Reading experts ahead of their router

A pick no tier holds is read when its layer's record reaches the host, and the layer waits for
it. The next layers' routers applied to this layer's router input name most of what those layers
will pick (Pre-gated MoE, FATE, ProMoE; Run My AI applies the routers of layers L+1 and L+2 on
the GPU and prefetches in chunks of 512 KiB, at most two beside a demand read). So reads can start
a layer or two before their records (`mixture/part/predict.rs`, `expert_store/ahead.rs`,
`ares_cuda::ExpertKernels::predict`).

- *On the device.* In a decode-kernel step (up to eight rows), right after layer L's router, the
  part that runs the router applies the routers of layers L+1 and L+2 of its range
  (`Options::predict`, 2) to the rows L's router read. The float weight kernel runs a router per
  row of its grid; a block per router ranks every expert by its logit in each row and lists those
  some row ranks among the first ten, by best rank. Two launches and a copy of the lists (a few
  hundred bytes) to the board in page-locked memory. The predictions write only their own buffers,
  so the model computes the same bits. On CUDA and Vulkan they run on a stream of their own that
  waits for the router's event; the step does not wait for them, and the next step waits for the
  last one before it writes the rows they read. On AMD's cards a decode step runs them on its own
  stream ([why](hip.md#two-speeds-of-a-step)). The input is layer L's experts' input, without the
  shared expert's output (which is on the other card under `--shared worker`).
- *On the host.* The feed hands a layer's lists to the store behind its route record
  (`Feed::follow_predictions`; a list of another step is ignored), each expert to its owner's
  half with two devices on every layer. `ExpertStore::ahead` takes them for a layer the step has
  not routed: what a tier holds or what is on its way is left alone, the rest is read into the RAM
  tier as guesses, likeliest first, behind every demand read. A read ahead takes a slot only when
  its read starts, and only room nobody uses (`Want::Spare`: a free slot, an unused guess, a copy
  of an expert VRAM holds). It never displaces a member a later step may need (when it did, the
  generating steps after a prompt read 14 experts a step from the file instead of 6 to 8).
- *Only what is picked more often than not.* Once the tiers hold what a text uses, an expert no
  tier holds is one the text has not used, and a prediction naming it is mostly wrong (3 % picked
  on two cards with `--ram 8G`). So the store counts, per prediction distance and list place,
  how often an expert named there that no tier held was then picked, and reads ahead only where
  that was at least half the time (16 samples first; counts halved beyond 512, so they follow the
  text and the tiers). A read for nothing then costs the drive no more than the used reads save.
  Where the tiers hold little (one card, a small RAM tier, a larger file), more places qualify.
- *Predicted only where a read may come of it* (`ExpertStore::ahead_depth`,
  `Board::ahead_depth`). The prediction routers cost the device as much as a dense layer's
  products (1.7 ms a step of Flash-Next UD-Q4_K_XL on the RTX 4060 Ti). So each decode step
  predicts only as many layers ahead as a place of its kind (one row or several) and distance
  qualifies, and every eighth step of a kind that would predict less predicts as far as the parts
  can, so the counts go on.
- *Bounds from the drive and the step.* At most as many experts on their way ahead as the drives
  take of prefetches at once (`Reader::prefetch_room`: four chunks of 512 KiB per drive, two
  experts of Flash-Next), and per step at most what the drive reads in a step's time beside its
  demand reads. The reader keeps every prefetch behind every demand read and takes half its
  prefetch depth while a demand chunk is at the drive.
- *Dropped when the record arrives.* Unstarted guesses for the layer are forgotten, the read of an
  expert the record did not pick is cancelled, and a pick whose read is on its way is promoted to
  a demand read. Whoever else counted on a cancelled read (a fill between steps, a prediction)
  gets the expert read again for it.
- *From the drafts of a tree.* For the first two MoE layers, whose experts no router prediction
  reaches, the feed remembers per token the experts its row last picked in each layer (a bounded
  table of tokens, shared across the request). Before the step that verifies a draft tree begins,
  the conductor hands the tree's nodes with their path chances to the model
  (`Model::draft_ahead`); the feed looks them up and queues the experts of the likeliest paths as
  guesses of the store (`ExpertStore::guess_experts`), which start reading as the step begins and
  stay behind every demand read. A guess skips what VRAM holds or is loading, at the moment it is
  made and again when its turn comes (every path that guesses goes through one filter). The tokens on rejected branches are guesses too, so nothing is
  changed in what a step computes.

- *The text is unchanged.* `qwen4exp_run --fingerprint` (the logits of a 600-token prompt, 24
  generated tokens and draft windows, bit for bit; split pinned, every miss uploaded) gives the
  same fingerprint with and without the predictions and reads ahead, at `--ram-gib 8` and 4
  ([`flash-next.md`](../experiments/flash-next.md)). Wide steps add their experts in fixed point,
  the same bits in any order ([Kernels](kernels.md)), but the CPU computes the misses it takes
  with its own arithmetic (int8 rows), and which it takes depends on when the experts arrive.
- *Counted* (`StoreStats`, `/metrics`): experts predicted and of them picked
  (`ares_expert_predicted_total`, `ares_expert_predicted_picked_total`), reads ahead and their
  bytes, used and wasted (`ares_expert_ahead_*`, the wide steps' guesses included). A layer's wait
  for its misses in a step of up to eight rows is counted by what came last
  (`StoreStats::wait_last_ms`, `ares_expert_wait_{cpu,ram,file,on_its_way}_microseconds_total`),
  so a decode profile says which source the device waited for (`qwen4exp_run`'s `waits` line).

### Guesses in wide steps and passes

- *Wide steps* (a slice of a prompt): at layer L the next layer's router runs on the rows as a
  float product on the f16 tile kernels, on the predictions' stream (the step's stream waits only
  for the f16 copy of the rows). Every row's picks go to the board; the feed counts them per
  expert and hands them, most picked first, to the store as layer L+1's guesses
  (`ExpertStore::transit_guess`). What no tier holds is read into staging as prefetches, in at
  most half of it; L+1's record promotes what it names (`transit_want`) and drops the rest
  (`transit_forget`). One layer is lead enough, since a wide layer takes tens of milliseconds.
  Predicted only at layers where the wide step before read the next layer's experts from the file,
  so a prompt whose experts are in the tiers pays nothing.
- *While VRAM is lent* (a prompt read alone) the guesses go as demand reads, behind the misses
  asked before them. As prefetches the reader kept them to a few chunks beside a demand read, and
  the drive read 1.65 to 1.85 GB/s of its 2.4.
- *Read only where its class is named at least as often as not* (`GuessOdds` in `transit.rs`;
  classes: the step before's misses, and a prediction's by the rows that named the expert: 1, 2,
  3-4, ... 65 and more). Every guess is counted when its record comes, read or not, so a class
  that stopped being read comes back. The log says the counts every 20 s.
- *Guesses RAM holds go up into transit slots* the layer before leaves free, while nothing named
  waits for one, in at most half of them (`upload_guesses` in `transit.rs`). Otherwise the link
  idles from a layer's last upload until the next layer's record. A record that names an uploaded
  guess finds it there; a finished layer gives the others' slots back. A named miss that waits for
  a slot keeps the guesses out: when only RAM's misses did, the guesses took the slots the staged
  ones waited for, and a drive-bound 8k prompt took 71.0 s against 47.7 without the uploads; with
  the rule 45.0 s.
- *A pass* (a prompt read layer by layer) guesses a layer of the part once the layer's first
  micro-batches are enqueued, as many as the ring of inboxes sends ahead (`guess_layer`,
  `mixture/runtime/pass.rs`): what RAM holds goes up into free transit slots while the
  micro-batches run. What no tier holds is read only once the record names it: guessed, a turn of
  an agent on the 35B at Q8 read 15 to 18 % more and waited longer ("A pass reads nothing on a guess" in
  [`qwen4-35b.md`](../experiments/qwen4-35b.md)). Every expert counts as named by the rows
  that pick one of the layer's experts on average (the pass's rows times `top_k` over the
  experts). Guessed before the layer's first micro-batch, the uploads queued at the
  link's copy engine ahead of the micro-batch's inbox, and no kernel ran until they had arrived;
  the inbox now goes up by the device's cores ("The inbox by the cores" in
  [`flash-next-prompts.md`](flash-next-prompts.md)).

<details>
<summary>Measured: guesses in wide steps</summary>

- *Demand reads and `GuessOdds`* (a 32k prompt on UD-Q4_K_XL, bound by the drive). As
  prefetches the guesses were two thirds of what the drive read, at 1.65 to 1.85 GB/s of its
  2.4. 24 % of the guesses read through that prompt were not named by their layer's record,
  which is why `GuessOdds` exists. On that prompt every class was named 61 to 82 % of the time,
  so the rule left nothing unread and the drive's rate did not rise: such a step is bound by the
  link. That the rule pays is not shown on a measured prompt.
- *Uploading guesses from RAM* (IQ2_XS, `--ram 8G`, RTX 3060 on PCIe 3.0 x4, bound by the drive):

  | Prompt | Uploads, no rule | No uploads | Uploads with the rule |
  | --- | --- | --- | --- |
  | 8k | 71.0 s | 47.7 and 46.6 s | 45.0 s |
  | 2k | not measured | 29.3 and 30.3 s | 29.9 s |

  With the rule, 88 to 93 % of the uploaded guesses were named. On the link-bound 16 GB card
  the uploads are not measured.

</details>

## Pruning as a fourth level

`mixture/prune.rs`, `ExpertKernels::route_pruned`, `kernels/expert_router.cuh`. Beside VRAM, RAM
and the file, a pick may be *pruned*: when only the file holds its expert, the router leaves it
out or lets an expert a tier holds stand in, and the step does not wait for the drive. Off unless
asked for, because it changes the output.

| Rule | What a touched pick becomes |
| --- | --- |
| `skip` (Strata's tail skip) | Nothing: it contributes nothing. |
| `router` | The router's best expert a tier holds that the row did not pick (the j-th touched pick gets the j-th best). What a routing bias with the strongest picks exempt would give. |
| `similar` | The first of the pick's most similar experts that a tier holds and the row did not pick; a pick without one stays. Closeness comes from the table below. |

- *The dial* says which picks a rule may touch: from a rank on (`from_rank`, 0 the strongest of
  the row's ten), with a weight below a bound, and for `similar` a stand-in of at least a
  closeness.
- *Weights.* A stand-in takes the weight of the pick it replaces; a pick left out leaves the
  others as they are, as Strata does. Then renormalised over what is computed, or for `similar`
  the router's weight times the table's scale.
- *Where.* On the device, right after the top-k, before the route record's groups are made
  (`ares_expert_select_pruned`, `ares_expert_pick_pruned`, beside the plain entry points). The
  record keeps the router's picks and weights (`RouteRecord::ids`, `weights`); its groups, which
  the kernels, the two-card split and the store use, are what is computed. So the store never
  sees a pruned pick, and a row with no touched pick computes the unpruned bits.
- *What a tier holds* is a byte per expert of every layer, written by the host at the start of
  every step (`PruneMask`: VRAM on any card, the RAM tier, or on its way to either;
  `ExpertStore::mark_present`), two page-locked buffers taking turns. Every routing part copies
  its layers' bytes to its card before its first layer (`PartPrune::begin`). The slot table could
  not say it: with two devices on every layer the mixer's table holds only its own experts, and
  none says what RAM holds. An expert that arrives during a step counts from the next.
- Only steps of up to eight rows are pruned (generation, draft windows); a prompt slice is read
  whole. The decision is per row, so a row's result does not depend on the window's other rows
  (Strata decides per expert over the window).
- *Heat* still counts what the router wanted: pruned picks reach the store as heat
  (`Feed`, `ExpertStore::record_counts`), so the tiers learn a text's experts as without pruning,
  and an often-pruned expert comes in. Stand-ins count as picks too.
- *The table of similar experts* (`ExpertNeighbours`, `<fingerprint>.near` beside the usage
  profile; made by `qwen4exp_prune calibrate` and `near`, `crates/model/examples/qwen4exp_prune`).
  What matters is how near a stand-in's output is to the pick's on the rows the router sends to
  that pick.

  <details>
  <summary>How the table is measured</summary>

  A calibration (German, English and code, other than the texts the rules are measured on, in
  steps of eight rows) keeps every row's input of every layer's experts as the kernels read it
  (int8 codes and scales) and the router's picks. For every expert X, the rows that picked it
  (largest weight first, at most eight; the rows with X's highest router score when fewer than
  four did) run through X and each candidate Y on the CPU with the engine's own CPU kernels. The
  closeness of Y to X is the squared cosine of the two outputs, each row weighted by X's weight
  squared, and 0 where they point apart: the share of X's output that Y, scaled best, gives. The
  least-squares scale is kept with it. Candidates: the 48 nearest by outputs on 16 rows all
  experts share, and the 16 nearest by the router's rows. Every expert keeps its 16 nearest.

  </details>

*Recommendation.* Offer `skip`, off by default (it changes the output; the operator chooses).
Suggest `skip:8` (Strata's tail) where quality matters most (KL 0.008 on the 2-bit file, 0.026 on
Q4), `skip:4` where speed from the SSD matters more (KL 0.011 on the 2-bit file for 1.45 times the
speed with 8 GiB; 0.077 on Q4 for 2.5 times). `router` and `similar` stay as rules for
measurement: they cost more at every rank that leaves most picks alone. Measurements:
[`flash-next.md`](../experiments/flash-next.md).
