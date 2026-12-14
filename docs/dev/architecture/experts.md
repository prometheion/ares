# Experts of Flash-Next: profile, tiers, reading ahead, pruning

**The usage profile of the experts.** The tiers start empty, and what they learn
while the model serves, the store's heat, went with the model. A start filled
them by reading a text of German, English and code (41 to 44 s on 2026-11-11, 20
to 32 s on 2026-11-16), and the first texts unlike it waited for the drive. Now the heat outlives the
model, as Strata's `expert_profile_save` and Run My AI's table of usage do
(`expert_store/profile.rs`, `expert_store/fill.rs`, `mixture/usage.rs`):

- *What it is.* The heat of every expert of every layer of the model as the store
  has it: one for every expert a step picks, whatever rows pick it (a wide step's
  as a decode step's; until 2026-11-22 a wide step counted every row, so a prompt
  outweighed everything generated after it and VRAM filled from such a profile held
  what long prompts used: 16 to 23 % of a decode's picks on the test machine, see
  below; profiles of that kind are format 1 and are not used), times 0.9 every 32
  steps and nothing while idle, so a count in which recent picks weigh more (half of
  it is from the last 210 steps or so; the ratios survive the decay, so it ranks by
  the whole history). It is per layer of the model and expert, whatever the
  placement: with both cards on every layer an expert's heat is the larger of the
  two halves of the store's layer (a decode step counts an expert on its owner's
  half, a wide step on both), and it is seeded on its owner's half. The draft
  block's experts are not in it.
- *Where.* A file of 96 KiB for Flash-Next (`<fingerprint>.experts`) in the
  `--cache` directory when one is named (a file next to the prompt cache's stores,
  which are directories) and else in the user's cache directory
  (`$XDG_CACHE_HOME/ares`, `~/.cache/ares`); no option of its own. The name is a
  fingerprint of the model's files (size, header and samples, as the prompt cache's
  store has it) and of the shape of its experts; the file says again what it was
  made for and ends in a checksum, so a profile of another file, a damaged one or
  one of another format is ignored and the log says which (`Ignored`). It is
  written through a temporary file in the same directory, made durable and renamed
  over the old one: a reader finds the old profile or the new one, whole.
- *When it is written.* Right after the warm-up of a start that had none; once a
  minute while steps run (a thread of the model, `ares-expert-usage`, compares the
  store's count of steps with the one of the last write); and when the model is
  dropped, at an unload and at a clean stop.
- *The measurement* (`Model::measuring`, while the runtime measures the price of a
  step): the heat learns nothing from its steps and does not age with them
  (`ExpertStore::learn`), so that the steps of the measurement, which route token 0
  a thousand times, enter neither the profile nor what the tiers fill from. The
  server measures after the fill below (#70; until 2026-12-03 before it, on cold
  tiers, and the heat they left was forgotten).
- *The start* (`Qwen4Exp::serving`, which the server calls where it read the
  warm-up text, after the runtime's first steps and before it measures the price of
  a step): the heat becomes the profile's, and the tiers are filled from it
  (`ExpertStore::plan_fill`, `advance_fill`). For every layer VRAM is made to hold
  the hottest experts: every free slot is filled, and a member gives way to an expert
  hotter than itself (the measurement's steps leave their experts in the slots, and
  until 2026-11-22 only members without heat gave way, so on the test machine the
  fill brought 1 267 to 1 862 experts into 3 888 slots and left the rest to what the
  measurement had brought); behind them the next hottest as far as the RAM tier has
  room, a free slot or a member worth nothing there (one without heat, a copy of an
  expert VRAM holds): nothing in RAM that is worth something is evicted for a fill,
  and nothing without heat is brought. The experts are read layer by layer in the order
  of the file, in each layer those for VRAM before those for RAM (the ones for VRAM
  pass through RAM slots, which those for RAM would otherwise have taken first), each
  group as it lies in the layer's tensors, 32 at a time as demand reads (three reads
  of about 0.5 MiB each), each into its RAM slot and the ones for VRAM from there into
  their VRAM slot, the table entry behind the bytes, after which the copy in RAM is the
  first to give way. One that waits in RAM for its upload (the device has 64 on their way)
  keeps its slot: the reads behind it wait instead. Until the fix round of chunk G they took
  it as worth nothing, and with a tier of a few slots a layer (a small model since #292) the
  fill dropped experts it had listed for VRAM. A filled expert is a member worth its heat, not a guess that
  nobody used. The store's lock is let go between the turns, so the watch of the
  machine's memory can shrink the tier meanwhile. Without a profile the start reads
  the warm-up text as before, writes the profile at once and fills the tiers from
  the heat the warm-up left in the same way (`Qwen4Exp::fill_from_heat`).
  The same fill takes a list instead of the heat (`ExpertStore::plan_listed_fill`:
  the MTP block's experts before the first chains, a session's or a test's recorded
  routing or every expert), with the same rules but no member giving way. A fill that
  finds an expert on its way into RAM for someone else (a read ahead of a router)
  takes what that read brings, and reads the expert itself when it was cancelled.
  (Until 2026-11-24 a list went through an older way in, `ExpertStore::fill` and
  `predicted`, as guesses; it is gone.)
- *While nothing runs* (no step for a second): the same thread fills what is empty
  or colder, VRAM's free slots and members colder than an expert outside, and the
  RAM tier's room, from the heat, those for VRAM first and
  the hottest first over all layers, two experts at a time as prefetches (which the
  reader keeps behind every demand read: a demand read waits at most for the four
  chunks of 512 KiB a drive takes of prefetches, see `ares_io::Config`) and one upload
  per device. A step that begins stops it at once: the store does nothing of a fill
  while a step runs, what is on its way takes its slot when it arrives, and the plan
  is made again when the engine is idle the next time. It follows the elastic tier:
  it reads only into the slots the tier holds now, and into nothing while the tier
  gives memory back or holds more than it may (the reads it has on their way then
  are all a release waits for), and the pieces the tier takes again are filled.

**Members, loans and promotions** (`expert_store/hybrid.rs`, `ares_weights::SlotSet`). While
steps run, what VRAM holds changes slowly and by heat, and the link still serves misses
beside the CPU where that is sooner:

- *A miss read where it lies in RAM* (#219, `expert_store/far.rs`, since 2026-12-07). The RAM
  tier's memory is page-locked and mapped for the devices at its host addresses, and each layer
  has a table of experts in RAM beside its slot table (`ares_cuda::FarExpert`: the addresses of
  an expert's three matrices, 32 bytes an expert, 0.31 MiB of VRAM for the 35B's 40 layers and
  0.75 MiB for Flash-Next's 48, the same in page-locked RAM). The decode kernels read an expert
  from its VRAM slot, else where its record is published, else wait on the device for either
  (`kernels/expert_layout.cuh`); the two hold the same bytes, so the logits are those of a run
  with every expert in a slot, bit for bit (`qwen4exp_device`,
  `experts_read_where_they_lie_in_ram_change_nothing`). On a device that reads so, such a miss
  needs no upload and no CPU job, and where its record was published before the step the
  kernels wait for nothing the host does. The host is still in the step: every layer's route
  record goes to it as before, and the flow's lead over the records (`LEAD_LAYERS`) still
  bounds the host, so this alone does not make the step one a graph can hold. Between steps
  the store publishes what the RAM tier holds and VRAM does not, holds it in its RAM slot
  (`SlotSet::hold`) and withdraws what VRAM took; a layer keeps `top_k` RAM slots (at most a
  quarter of them) free of records for the reads a step waits for, the coldest records giving
  way. In a step a pick in RAM without a record is published at once by the host, and a pick
  from the file when its read lands; the kernels wait on the device for those records. A step
  whose reads need more room than the reserve (several rows, or few RAM slots) has the records
  of experts its layer did not pick withdrawn at the layer's route record, which no kernel of
  the step reads; where the picks need more records than the layer has RAM slots, it holds
  records in all but one, and the rest is uploaded into VRAM through that one
  (`expert_far.rs`, `a_step_of_two_rows_that_misses_more_than_the_reserve_ends`). Other
  withdrawals wait for the step's end, behind the fence of the next step; before the tier
  gives pieces back every record is withdrawn. Only a device that reads so gets the tables in
  its kernels: elsewhere their waits read nothing more than before. The tier's memory is
  registered with `DEVICEMAP`, which on the driver here (615.78, unified addressing) maps nothing that a
  registration without it does not: the same device address and the same 8 MiB of VRAM for 4
  GiB registered either way (2026-12-07). The load's probe takes up to 64 MiB of page-locked
  memory for a moment, booked under `--ram` before the tier is. Wide steps keep their way
  (transit and the CPU); a drafter's layer leaves out what VRAM does not hold. *Whether a
  device reads so* is measured at load (`decide_in_ram`, `ExpertKernels::price_in_ram`): what
  one expert read in place adds to a layer of one row, against the same expert served over the
  link (the kernels wait for its slot, and the host uploads it once it sees an event the step
  records in front of them, as the store serves a miss when its route record arrives) and
  against the CPU's job of it (the cost model's calibration) after the same reaction of the
  host. The load logs the numbers (`experts in RAM on CUDA0: ...`). On the RTX 4070 (35B,
  load 16): 108 us in place against an upload of 81 us alone; the waits the tool measures for a
  layer served so were 134 to 196 us (2026-12-06). Strata's engine serves its
  misses the same way (q4_lite: a pointer per expert into VRAM or page-locked host memory).
- *A miss* is served by the CPU or over the link, per layer and step by the measured costs
  (`CostModel`: a CPU job by the types of the layer's experts and its pairs, timed at load and
  by every job; an upload by device, timed by every upload), so that the later of the two ends
  first; on a slow link the CPU takes more. An upload becomes a member only when it takes a
  free slot or beats the coldest member the step did not pick by the rule of a promotion
  (`SwapRule`: more than 1.25 times its heat and one pick more). Otherwise it goes up *on
  loan* (`SlotSet::lend`): into the slot of a member on loan, or of the coldest member, which
  is how the slots on loan come to be. A member on loan is worth nothing, also when a step
  uses it again: its slot is the first any upload takes, so the slots on loan pass from miss
  to miss and the members stay. Until 2026-11-22 every upload of a miss took the coldest
  member's slot for good: VRAM followed the last tokens instead of the text (63 to 171 uploads
  a token on the test machine, a third to a half of the picks in VRAM).
- *Promotions*, between steps (`ExpertStore::promote_hot`): per layer the hottest experts
  outside and on loan against the coldest members, as long as the rule holds. A member on
  loan that beats one becomes a member and that one goes on loan, without a copy
  (`SlotSet::keep_loan`); an expert in RAM is uploaded into a free slot or the slot that
  leaves, its entry written when the bytes are there and no step is at the layer. As many
  swaps may be on the link as it does in the time of a step beside the uploads steps wait for,
  by the measured times of a step and of an upload (one while either was never measured),
  where there were eight at most before; a free slot evicts nothing and fills at once
  (2026-11-22: a loan of VRAM gives thousands back empty, and filled a step's room at a time
  they left the reply after a long prompt at 10 to 13 tokens/s against 36 on the local cards;
  the split of the steps' misses counts every upload on the link, so it gives the CPU what
  would wait behind the fill). The pairing runs while both devices wait for the next step, so
  it walks the slots of the two tiers (`SlotSet::holdings`) instead of every expert of a layer,
  passes over a layer where no outsider can take a free slot and no candidate beats the
  coldest member, and takes the others' pairs from heaps (`Pairs`): the same pairs in the same
  order as sorting both lists whole, which took 0.5 to 0.65 ms a step of Flash-Next on the two
  local cards (2026-11-29, [`kernel-profile.md`](../experiments/kernel-profile.md), "Lever 6").
- *At the start and while nothing runs* the fill makes VRAM the hottest of every layer
  without that margin (see the usage profile above): no step waits then.
- *Slots between layers* (`ExpertStore::rebalance`, `expert_store/balance.rs`, `Tier::move_slot`):
  the slots of a pool pass from layer to layer by value per byte (#211, `ares_weights::LayerNeed`):
  a slot spares the picks of the expert it holds times an upload, and where the layer's RAM slots
  hold fewer than its other experts, the pick of the one it would push out of RAM to the drive
  besides; until the device's uploads were timed by the heat alone, as before. What moved is
  logged at most every 10 s (`device N: ... expert slot(s) moved between layers by value per
  byte ...`). The tier in RAM is planned by the experts VRAM does not hold (`Tier::plan`'s
  `skip`): with a profile it gave a layer's hottest experts RAM slots too, though VRAM held them
  (copies of those now come last, where room is left). Beside the prompt cache the tier holds
  its RAM slots worth more per byte than the cache's pages (see host-memory.md). The slots of a pool
  pass from layer to layer, and the number a layer gave its slot up by has no
  memory behind it until it takes one again. With every miss uploaded (`Serve::Stream`) a
  layer keeps free slots between steps (`refill_reserve`): it frees its coldest members and
  takes exactly those slots again (`Tier::retake`). Until 2026-12-03 it took the lowest
  numbers given up, among them one with no memory, and the next upload into it went to slot
  `u32::MAX` of the pool: a fault in the driver's copy as soon as a second text moved slots
  between layers (seen with `Session` running texts one after the other, #73).

**One pool for several models** (`expert_store/pool.rs`, #120, since 2026-12-14). The tiers of
every mixture a process has loaded are one pool. Each model keeps its own store and its own
slots, so the pool has slot classes of different sizes (a slot follows its model's quant and
the width of its experts, a RAM slot with the blocks of the file its read covers: the log names
them when a model joins, "expert pool: <name> joins with slots of ..."). What passes between the
models is memory, in the pieces each tier already gives back and takes again: the watch over the
machine's RAM and the one over the devices' memory decide what all the tiers of a place may hold
together, and the pool divides it (`divide`):

- *The floor of a model* is its hot set: per layer, the fewest experts that took half of the
  layer's picks by the store's heat (seeded from the usage profile at the start, #282, and
  following the model's picks after; the store tells it at every ageing of its heat). It lies in
  VRAM as far as the layer's slots there hold it and the rest in RAM, each counted in that tier's
  slots. Floors are served first, so two models used in turn keep their hot sets.
- *The heat of a model* is its steps, aged on one clock for all models: every 32 steps of any
  model all of them times 0.9, as the store ages the heat of its experts; nothing ages while no
  model runs. What is above the floors goes by it: the model in use gets nearly all of it, an
  idle one keeps its floor. Where no model has run a step the rest is divided evenly.
- *Loans across models.* What a model holds above an even share is on loan from the others.
  When one of them is asked again its share grows with its steps (half of the pool above the
  floors after some 200 of them when the other stops), and the model that holds the loan gives
  it back between its steps, its coldest experts first, the way a tier gives memory back to the
  machine; the one asked takes it into its own slots.
- *One model* gets what it can use of what the watches allow, as before the pool: the division
  of one claim is the claim. The log says what each model holds in each place, its hot set there
  and its share of the steps, when its allowance moved by more than an eighth (at most every 10 s).

*By value per byte across models* (#211, chunk I): above the floors a byte goes to the model
where it spares the process most a step (`divide`'s `by_worth`): what the model's next slot there
spares its step times the model's share of the steps. Each store tells the pool with its floors
what its bytes spare (`ExpertStore::worth_curves`, a `Worth` of at most 64 steps: in VRAM the
picks a step of the expert a slot holds (its share of the heat times the experts a layer picks a
step, measured over the steps, `ExpertStore::picks_per_step`: a step of several rows picks more
than a row's `top_k`) times an upload, once the device's uploads were timed; in RAM the
slots past what VRAM holds, times a read from the drive), only while models share the pool. What
no model measured goes by heat as before. Not in the pool yet: K and V on the SSD (#210), and K
and V shared between models of one shape (#43). Tests: `pool.rs`'s (the division, the heat on one clock, the
hot set), `ram.rs`'s `two_models_in_one_pool_divide_the_tiers_by_their_hot_sets_and_their_steps`,
`tests/expert_store.rs`'s `a_store_in_the_pool_tells_its_slot_classes_its_steps_and_its_hot_set`.

**Where the CPU workers run** (`expert_store/cpu/pool.rs`, `Placement::for_machine`). The
store's CPU workers are bound one to a core: to the first thread of every performance core but
those of the threads that drive the step (the conductor and one per device, which spin through
a step), and to every efficiency core. A worker spins between the jobs of a step (20 ms before
it sleeps), so through a step every core with a worker is busy. The second threads of the
performance cores get none; on a CPU that has them, the I/O threads run there. On a CPU with
one thread per core one core more is left free, an efficiency core where there are any (the
cheapest a worker gives up), and the I/O threads of the expert store's reader and of the n-gram
table's rows are bound to the cores without a worker (`ares_io::Reader::run_on`). Without it,
on the test machine's Core Ultra 5 235HX (6 performance and 8 efficiency cores, one thread
each), the I/O thread waited 0.2 ms for a core each time a completion woke it, a tenth of the
time, and an expert's reads in decode took 3.6 to 5 ms against the drive's 2.0
([`ssd-decode-profile.md`](../experiments/ssd-decode-profile.md), 2026-11-27).

**Reading experts ahead of their router.** A pick that no tier holds is read from the file
when its layer's record reaches the host, and the layer waits for it. The routers of the
next layers applied to the rows the router of this layer reads name most of what those
layers will pick (Pre-gated MoE, FATE, ProMoE; Run My AI applies the routers of layers L+1
and L+2 on the GPU and prefetches in chunks of 512 KiB, at most two while a demand read
runs), so their reads can start a layer or two before their records
(`device/part/predict.rs`, `expert_store/ahead.rs`, `ares_cuda::ExpertKernels::predict`):

- *On the device.* In a step of the decode kernels (up to eight rows), right after the
  router of layer L, the part that runs the router (one card, a range of layers, or the
  mixer when both cards work on every layer) applies the routers of layers L+1 and L+2 of
  its range (`Options::predict`, 2) to the rows the router of L read: the float weight
  kernel with a router per row of its grid, and a block per router that ranks every
  expert by its logit in each row (the router's own order) and lists those that some row
  ranks among the first ten, by their best rank. Two launches and a copy of the lists
  (a few hundred bytes) to the board in page-locked memory, on a stream of the
  predictions that waits for the router's event; the step's stream never waits for it in
  the step, and the predictions write only their own buffers (the logits and the lists),
  so what the model computes is the same bit for bit. The next step waits for the last
  prediction of the step before it writes the rows they read. The router's input is
  the input of layer L's experts, without the shared expert's output, which is on the
  other card when the worker computes it (`--shared worker`).
- *On the host.* The feed hands the lists of a layer to the store behind the layer's
  route record (`Feed::follow_predictions`; a list carries the step's token, and one of
  another step is ignored), with both cards on every layer each expert to its owner's half
  of the store layer. `ExpertStore::ahead` takes them for a layer the step has not routed:
  what a tier holds or what is on its way is left alone; the others are read into the RAM
  tier as guesses, the likeliest first and behind every demand read. A read ahead takes a
  slot only when its read starts, and only room that nobody uses (`Want::Spare`): a free
  slot, a guess nobody used, a copy of an expert that VRAM holds. It never takes the place
  of a member a later step may need: when it did (as any guess does, the coldest member),
  the generating steps after a prompt read with reads ahead read 14 experts a step from the
  file where the build of before read 6 to 8 (one card, and two cards with `--ram 4G`).
- *Only what is picked more often than not.* When the tiers hold what a text uses, an
  expert that no tier holds is one the text has not used, and a prediction that names it is
  mostly wrong: on two cards with `--ram 8G` a read ahead of every such expert was picked 3 %
  of the time (0.11 used and 3.59 wasted of 3.7 reads a step, and 31 more that no bound let
  start), as the first attempt had found on the host. So the store counts, per distance of
  the prediction and place in its list (the best rank among the rows), how often an expert
  named there that no tier held was then picked, read or not, and reads ahead only at the
  places where that has been at least half the time (16 samples first; the counts are
  halved beyond 512, so they follow the text and the tiers): then a read for nothing costs
  the drive no more than the reads that are used save. Where the tiers hold little (one
  card, a small RAM tier, a larger file) more places qualify.
- *Predicted only where a read may come of it* (`ExpertStore::ahead_depth`,
  `Board::ahead_depth`). The routers of the predictions cost the device as much as a dense
  layer's products, 1.7 ms a step of Flash-Next UD-Q4_K_XL on the RTX 4060 Ti, also in steps
  whose kind has no place worth a read, where they only count. So each step of the decode
  kernels predicts only as many layers ahead as a place of its kind (one row or several) and
  distance qualifies, and every eighth step of a kind that would predict less predicts as far
  as the parts can, so that the counts go on and a place that comes to be worth a read is
  found. What the model computes does not change: a list of a step that made none carries
  another step's token and is ignored.
- *Bounds from the drive and the step.* At most as many experts on their way ahead as the
  drives take of prefetches at once (`Reader::prefetch_room`: four chunks of 512 KiB per
  drive, two experts of Flash-Next), and per step at most what the drive could read in the
  time of a step beside the step's own demand reads (the drive's measured pace and means of
  the steps that predicted). The reader keeps every prefetch behind every demand read and
  takes only half its prefetch depth while a demand chunk is at the drive, so a demand
  read shares the drive with at most two chunks of 512 KiB.
- *Dropped when the record arrives.* The guesses for the layer that have not started are
  forgotten, the read of an expert the record did not pick is cancelled (what is at the
  drive comes back and is dropped), and a pick whose read is on its way is promoted to a
  demand read, as for any guess. Whoever else asked for the expert while the cancelled read
  was on its way (a fill of the tiers between steps, a prediction of a step) took it as
  coming and started no read of its own: when the read fails, the store reads the expert
  again for it. (Without that, a fill right after a step left such an expert in no tier,
  and the next step that picked it read it from the file.)
- *Wide steps* (a slice of a prompt): at layer L the next layer's router is applied to
  the rows as a float product on the f16 tile kernels, on the predictions' stream (the
  step's stream waits only for the f16 copy of the rows, which the next layer's read
  overwrites), and every row's picks go to the board. The feed counts them per expert and
  hands them, the most picked first, to the store as the guesses of layer L+1
  (`ExpertStore::transit_guess`): what no tier holds is read into staging as prefetches, in
  at most half of it, and the record of L+1 promotes what it names (`transit_want`) and
  drops the rest (`transit_forget`). A layer of a wide step takes tens of milliseconds, so
  one layer is lead enough. The prediction is made only at the layers where the wide step
  before read the next layer's experts from the file (the board carries the feed's word to
  the part), so a prompt whose experts are in the tiers pays nothing for it.
  Since 2026-11-22 (`flash/ssd-stream`) two things differ where the experts stream from
  the SSD. *While VRAM is lent* (a prompt is read alone then, whose pass only other
  requests' steps interrupt) the guesses go as demand reads, behind the misses asked for
  before them: as prefetches the
  reader kept them to a few chunks of 512 KiB beside a demand read, and through a 32k prompt
  on UD-Q4_K_XL the drive read 1.65 to 1.85 GB/s where it gives 2.4, two thirds of it these
  guesses. And *a guess is read only where its class is named at least as often as not*
  (`GuessOdds` in `transit.rs`; classes: the step before's misses, and a prediction's by the
  rows it named the expert for, 1, 2, 3-4, ... 65 and more): such a step is bound by the
  drive, and 24 % of the guesses read through that prompt were not named by their layer's
  record. Every guess is counted when its record comes, read or not, so a class that
  stopped being read comes back; the server's log says the counts every 20 s. On that
  prompt every class was named 61 to 82 % of the time, so none was left unread, and the
  drive's rate did not rise: such a step is bound by the link (below). *The guesses that the
  RAM tier holds go up into transit slots* the layer before leaves free, while nothing named
  waits for one, in at most half of them (`Transit::upload_guesses`): a layer's misses went
  over the link only once its record had named them, so from a layer's last upload until the
  next layer's record (its first kernels for 4096 rows, ~37 ms) and through its last round
  the link had nothing to do. A record that names an uploaded guess finds it there; a layer
  done with gives the slots of the others back. A named miss that waits for a slot, from RAM
  or read into staging, keeps the guesses out: when only those RAM held did, the guesses took
  the slots the staged ones waited for, and where the drive is the bound (IQ2_XS, `--ram 8G`,
  the RTX 3060 on PCIe 3.0 x4, 2026-11-22) a prompt of 8k tokens took 71.0 s against 47.7 and
  46.6 without the uploads; with the rule, 45.0 s (2k: 29.9 against 29.3 and 30.3), 88 to 93 %
  of the uploaded guesses named. On the link-bound 16 GB card it is not measured yet.
  *A pass* (a prompt read layer by layer) guesses the whole next layer of the part while its
  micro-batches run (`Flow::guess_layer`): every expert counts as a prediction's for the rows
  that pick one of the layer's experts on average (the pass's rows times `top_k` over the
  experts, the top class at the widths of a pass), so its record counts those odds, what no
  tier holds is read into staging and what RAM holds goes up into the free transit slots.
- *The text is unchanged.* The fingerprint of the tool (`qwen4exp_run --fingerprint`: the
  logits of a prompt of 600 tokens, 24 generated tokens and windows of drafts, bit for bit;
  both cards with the split pinned, `--core-share 0.76 --shared worker`, every miss
  uploaded, `--serve stream`) is the same with the predictions and the reads ahead as
  without them, with `--ram-gib 8` and with `--ram-gib 4` (2026-11-16: `ffbe225f5e70e94b`
  for all four; the runs with the predictions read 4.2 and 4.6 experts ahead per step, of
  which 1.1 and 1.2 were picked, in the prompt's steps of eight rows and the windows). With the prompt in wide steps (`--rows 512`) no comparison holds bit for
  bit: two runs of the build of before differ themselves (the many-row kernels add a row's
  experts with `red.add`, `Accumulate::Atomic`, in the order of the schedule), and the
  picks of a run with the predictions were those of one of them.
- *Counted* (`StoreStats`, `/metrics`): experts predicted and of them those picked
  (`ares_expert_predicted_total`, `ares_expert_predicted_picked_total`), reads ahead and
  their bytes, those the record picked and those it did not (`ares_expert_ahead_*`, the
  wide steps' guesses included). A layer's wait for its misses in a step of up to eight
  rows (from its record to the last miss in a slot or delivered) is also counted by what
  came last (`StoreStats::wait_last_ms`, `ares_expert_wait_{cpu,ram,file,on_its_way}_microseconds_total`):
  the CPU's sums of experts in RAM, an upload from RAM, an expert read from the file
  (uploaded, or computed by the CPU once its bytes landed), one on its way already; so a
  profile of decode says which source the device waited for (`qwen4exp_run`'s `waits`
  line).

**Pruning as a fourth level** (`device/prune.rs`, `ExpertKernels::route_pruned`,
`kernels/expert_router.cuh`). Next to VRAM, RAM and the file, a pick may also be
*pruned*: when its expert only the file holds, the router can leave it out or let an
expert a tier holds stand in for it, and the step does not wait for the drive. It is
off unless asked for, because it changes the output. Three rules, behind one dial:

- *skip* (Strata's tail skip): the pick contributes nothing.
- *router*: the router's best expert that a tier holds and that the row did not pick
  stands in for it (the j-th touched pick of a row gets the j-th best such expert). This
  is what a routing bias with the strongest picks exempt gives, which the store described
  and never had (`SlotSet::write_route_bias`, removed).
- *similar* (the owner's idea): the first of the pick's most similar experts that a tier
  holds and that the row did not pick stands in for it; a pick without one stays. How
  alike two experts are is measured once per model file and kept beside the usage profile
  (`ExpertNeighbours`, `<fingerprint>.near`): see "The table of similar experts" below.

The dial says which picks a rule may touch: those from a rank on (`from_rank`, 0 the
strongest of the row's ten), with a weight below a bound, and for *similar* a stand-in
of at least a closeness. The weights of what is computed are the router's (a stand-in
takes the weight of the pick it stands in for; a pick left out leaves the others as they
are, as Strata does), renormalised over what is computed (every computed expert its own
probability over their sum), or, for *similar*, the router's times the table's scale.

*Where.* On the device, right after the top-k, before the groups of the route record are
made (`ares_expert_select_pruned`, `ares_expert_pick_pruned`, new entry points beside
the plain ones, which stay as they were). The record keeps the router's picks and weights
(`RouteRecord::ids`, `weights`); its groups, which the expert kernels, the split between
two cards and the store work from, are what is computed. So the store never sees a pruned
pick, and a row with no touched pick computes what it computes without pruning, bit for
bit. Which experts a tier holds is a byte per expert of every layer of the model that the
host writes at the start of every step from the store (`PruneMask`: VRAM on any card, the
RAM tier, or on its way to either; `ExpertStore::mark_present`), two page-locked buffers
taking turns; every part that routes copies its layers' bytes onto its card on its stream
before its first layer (`PartPrune::begin`). The router's slot table could not say it: with
both cards on every layer the mixer's table holds only its own experts, and none says what
RAM holds. An expert that arrives during the step counts from the next one. Only steps of
up to eight rows are pruned (generation, windows of drafts); a slice of a prompt is read
whole. The decision is per row, so a row's result does not depend on what the other rows
of a window routed (Strata decides per expert over the window: an expert that some row
needs strongly is read for all).

*The heat* still counts what the router wanted: the store gets the picks that were left
out or stood in for as heat of their own (`Feed`, `ExpertStore::record_counts`), so the
tiers learn a text's experts between steps as they would without pruning, and a pruned
expert that is used often enough comes in and is computed from then on. The stand-ins
count as picks as well.

*The table of similar experts* (`ExpertNeighbours`; made by `qwen4exp_prune calibrate`
and `near`, `crates/model/examples/qwen4exp_prune/`). What matters of a stand-in is how
near its output is to the output of the pick it stands in for, on the rows the router
sends to that pick. So the table is measured on such rows: a calibration (texts of German,
English and code other than the ones the rules are measured on, read in steps of eight
rows) keeps every row's input of every layer's experts as the kernels read it (int8 codes
and their scales) and the router's picks. For every expert X of a layer, the rows that
picked it (the largest weight first, at most eight; the rows whose router score for X is
highest when fewer than four did) are run through X and through each candidate Y on the
CPU, with the engine's own CPU kernels, which compute what the device does. The closeness
of Y to X is the squared cosine of the two outputs, each row weighing the square of X's
weight there, and 0 where they point apart: the share of X's output that Y, scaled best,
gives. Its least-squares scale is kept with it. The candidates are the 48 nearest by the
outputs on 16 rows that all experts share and the 16 nearest by the router's rows; every
expert keeps its 16 nearest.

*Recommendation.* Offer `skip` and leave it off by default (it changes the output, and
the operator chooses that). As the value to suggest: `skip:8` (Strata's tail) where the
model's quality matters most (KL 0.008 on the 2-bit file, 0.026 on Q4), `skip:4` where speed
from the SSD matters more (KL 0.011 on the 2-bit file for 1.45 times the speed with 8 GiB,
0.077 on Q4 for 2.5 times). `router` and `similar` stay as rules for measurement: they cost
more at every rank that leaves most picks alone.
