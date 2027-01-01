# Host memory

The engine has one RAM setting: `--ram`, the most the whole engine may use. Without it the
limit is all the machine has, or the memory limit of the control group the server runs in where
that is lower (a container, a systemd scope with `MemoryMax`; `crates/runtime/src/ram/cgroup.rs`).
Inside the limit the users of memory make room for each other by rank; nobody gets a fixed share.

The limit only caps what the engine holds. Page-locked memory is the one kind the kernel cannot
take back (neither swapped nor reclaimed), so the engine also watches the machine and gives
memory back in time when another program grows, with or without a named limit.

## The users and their rank

| User | Kind | When memory is short |
| --- | --- | --- |
| What the engine needs to run: step buffers, read-back buffers, the token embedding table where it lies on the host; the prompt cache's floor for a model with recurrent state (a checkpoint place for each request that can run at once and two more; with `--cache` three places and 16 pages); with `--cache` the buffers checkpoints pass through to and from the drive (ordinary memory) | Required | Never gives way. A limit below it is refused at load. |
| K and V of running sequences beyond VRAM (a mixture and a dense Qwen4: every page past the near pages, `blocks/far.rs`) | Required, as used | Never gives way. Grows in pieces of about 64 MiB over all attention layers as sequences reach far pages, shrinks when no page in use lies in a piece. Before a step that needs a piece: the tier gives what its allowance no longer holds, then the prompt cache all it holds above its floor; if that is not enough, one request ends with a 507 and the model serves on ("Room before a step"). |
| The conversations of the prompt cache that spare more than the experts they displace (#501): their K and V beyond VRAM, their pages in RAM and their checkpoints | Above the slots that spare less | Those slots give way for them. Then they go, the one worth least first: to running sequences ("Room before a step"), and to other models and programs, in an idle model too. |
| RAM tier of MoE experts | Elastic, highest | Gets all that is not required and that no conversation above it holds, as far as it can use it. Shrinks when the rest of the prompt cache has nothing left in RAM; the slots that spare more than the conversations above it last. |
| Staging of experts on their way from the file into transit | Part of the tier | The pieces that hold it are never given up. |
| The rest of the prompt cache in RAM: checkpoints of recurrent state, pages that left the devices, and the far K and V of pages only the prompt cache holds on the devices | Elastic, lowest | Goes first (below). |

**A conversation against the experts it displaces** (`crates/runtime/src/cache/weigh.rs`, #501,
#483). This is the one place where the prompt cache is weighed against the tier. A conversation is
the text of a request up to the last checkpoint the cache has of it, where its next turn resumes.
What it holds in RAM stays or goes together: its K and V beyond VRAM, its pages in RAM and its
checkpoints beyond the floor's places. It stays where the seconds it spares are more than the seconds
that the experts in the same bytes would:

- *It spares* the time its next turn takes without it, times how likely that turn is.
  - The time is that of reading the text again, at the pace of the last prompts
    (`conductor/worth.rs`). With `--cache`, where the drive has the text or gets it as it goes, it is
    the time to read it back, at the rate the drive gave the last ones (`Ssd::seconds_a_byte`).
  - The turn is as likely as one of the requests since: 1 over one more than those that have started
    since the text was used. A turn that waits already is certain.
- *The experts it displaces cost* what their slots spare a step, for as many steps as the turn is
  away. That is taken to be as many again as it has been away already. The prompts that are read now
  cost besides: a wide step picks nearly every expert, so each byte that is not in RAM is read from
  the drive once in every step they still take. (Measured: 1.1 reads a byte and step, some of them
  beside the compute, so the price is rather too high than too low;
  [`several-agents.md`](../experiments/several-agents.md).)

So an expert's slot stays the tier's where it is worth more a step than
`(time spared x likely / bytes - prompt steps left x seconds a byte of the drive) / steps away`. A
conversation is kept where what it holds fits beside those slots, the conversations worth most first.
Everything else of the prompt cache ranks below the tier. Steps are the clock: while nothing runs,
nobody misses an expert. The rule asks nobody whether a prompt may use the cache: what a running
prompt takes of the kept pages is its own while it runs, so the rest is of no use to it, and it pays
for that as far as the turn it is kept for is spared more.

- *What the slots spare* the tier says itself at its first step and every 64 steps
  (`ExpertStore::ram_worth`, `PinnedRam::set_experts_worth`): the layer's share of the heat times the
  experts the layer picks a step, as the steps measured them, times a read from the drive at the rate
  the reader measured. It goes by the rank of a slot in the plan of its layer, not by what the tier
  gave up before.
- *When.* The conductor weighs before a trim: when a request has started or ended, every 64 steps,
  and when the machine or the running sequences leave less than the kept conversations hold
  (`PinnedRam::kept_is_short`), which wakes an idle conductor too (`Conductor::weigh_the_cache`). It tells the books (`PinnedRam::set_kept`), which leave the tier the
  rest, and the tier gives pieces at the end of a step or before the next one.
- *What counts.* Pages a running sequence holds too are its own: they cost a conversation nothing. So do
  its pages in VRAM, until a sequence that decodes takes their place there and they lie in RAM in
  place of that one's ([`flash-next.md`](flash-next.md#k-and-v-beyond-vram), #245). A
  page that two conversations share counts for the one worth more: the other pays for what it adds. The places of the cache's floor
  are there anyway. With a conversation stay the partly used pages at which its earlier turns ended,
  while they carry a checkpoint.
- *What it comes to.* Reading a row of a prompt again takes 50 to 200 times as long as the drive takes
  for as many bytes as the row's K and V (Flash-Next and the 35B, drives of 0.6 to 3 GB/s). So
  without `--cache` a conversation of the last minutes outranks all but the hottest experts, and a
  long prompt displaces it only on a slow drive or where it still takes hundreds of wide steps, each of
  them up to 32 768 rows: the conversation of 908 544 tokens of #483 would stay beside a cold prompt of
  a million at more than about 0.5 GB/s, by this price. With `--cache` the two sides are a read from the drive
  each, and a conversation gives way to the experts as soon as a prompt is read.

**Checkpoints inside a prompt** (`Cache::places_inside`, #483). The floor's places go to the prompt's
end, the reply's end and the start of the last message. A later prompt that shares the first half of a
long one then finds K and V of that half and no checkpoint in it, and replays all of it, which takes as
long as reading it. So a prompt that runs gets places beyond the floor's, weighed against the experts:

- *What one spares.* `n` of them spread over `rows` rows leave `rows / (2 (n + 1))` to replay on
  average for a prompt that parts anywhere. So the n-th spares `rows / (2 n (n + 1))`, times the pace of
  prompts, times 1/8 for how likely a turn parts inside a prompt and not after it (chosen by hand).
- *What it costs.* What the experts in its bytes spare, a whole prompt of this length read beside it
  included, since it outlasts this one.
- None is closer to the next than `checkpoint_prompt_interval`.
- With `--cache` the price is the same, though a checkpoint that went may come back from the drive: one
  that finds no place is not taken and never gets there.
- The first weighing with a price is after the first wide step after a load, which measures the pace
  and the tier. The tier gives the room at once (`Conductor::keep_the_floor`), not at the end of its
  next step, as a prompt has few.
- Once the request has ended the checkpoints are part of its conversation and stay or go with it.

Until 2026-12-24 there were two rules. The far K and V of one conversation, the one that held most for
its age, ranked above the tier at any price (#246, #332): one of 908 544 tokens stood beside a prompt
of a million that could not use it (#483). All others ranked below, so agents that took turns read
their texts again (#501). And a byte of the cache was worth what the pages read back from RAM in the
last 64 steps had spared (#211), which counted neither far pages nor checkpoints: in practice nothing.

**How the prompt cache gives way.**

- Far pages only it holds leave the devices first: into RAM when its allowance has room,
  otherwise nowhere. They never wait for the drive: with `--cache` the pages of a text worth
  writing are written ahead, between steps, and leave once the drive has them (below, #331).
  The conversations above the tier keep theirs.
- What the devices or the drive also hold goes at once.
- What only RAM holds: with `--cache` it is written to the drive first and goes when written;
  without `--cache` it goes at once.
- Where places are small, several lie in one chunk of locked memory (`PlaceChunks`), which goes back
  only when none of them is in use. So a trim takes the chunk whose best checkpoint is worth least, and
  all of that one. The places of the conversations kept above the tier count with the chunks they lie
  in (`Cache::own_bytes`). Counted as if they lay side by side, the trim took the ends of some of them.
- It stops at its floor. The floor keeps no far pages (#200): a conversation whose far pages
  went reads its history again, or from the drive with `--cache`. What that costs is in
  [`qwen4-35b.md`](../experiments/qwen4-35b.md).
- The floor's places have their room in the limit. The K and V of running sequences may take it;
  when they gave it back and the tier of experts was left above its allowance, the tier gives the
  difference before anything asks for a place (`Conductor::keep_the_floor`,
  `Model::make_room_for_places`). The places a step saves into are locked right after the look for
  their room (`Cache::hold_saves`): the tier and the machine's watcher change the books meanwhile, and
  a lock that failed as the step was handed over took the engine down.
- Of its checkpoints, the one that is likely to spare the next requests the fewest rows goes first
  (`Cache::next_to_go`, [`sequence-state.md`](sequence-state.md#which-go-first)).

When the tier gives up pieces, its log line says how many conversations stay, their tokens and what
they hold (`shrink_line`). When running sequences take from them, the model's log says so
(`kept_given_line`).

**Far pages and the drive** (#331, with `--cache`). Before, far pages the cache gave up went
unwritten: `give_way` took all of them at once with no RAM to put them in, and the trim found RAM
only at its floor; an older conversation lost its history while the drive had room. Now:

- Between steps the pump writes ahead far pages of texts worth writing that the drive lacks
  (`Cache::write_far_ahead`), in the order the far eviction gives them up
  (`PrefixIndex::eviction_order`, the end of a text first), at most half the page floor in
  flight, through the floor's buffers. Where the pool has fewer than 16 free pages, the pages it
  gives up next are written ahead too, whichever conversation's: a prompt that takes them waits for no
  writer. A buffer of the floor that RAM holds a page in which the
  drive also has is taken for it. Late, and no more than must go: as many as the trim wants gone,
  of conversations that do not rank above the tier. After a running request had to take room
  (`give_way`), every due far page, until a request runs without
  taking room: the next request takes them then. What stays is written when the engine ends.
- The trim first evicts far pages that go for nothing (the drive has them, or their text is too
  short to write), then gives up what RAM holds for nothing, then counts the due far pages it
  still needs gone as going, as it counts dirty RAM pages: only those the far eviction reaches
  (`Cache::far_waiting` walks the same order as the write-ahead), so a far page behind a near or
  a kept one does not count. The conductor stays busy while any wait.
- `give_way` takes only what the running sequence lacks (`short`), least loss first: far pages of
  conversations below the tier that the drive has, then any that the drive has, then RAM, then the
  others unwritten, those of the conversations above the tier last, the one worth least first. Before, it took every far page and everything above the
  floor.

What is still lost: a far page that `give_way` must take before the writer got to it (a request
that grows faster than about eight pages a pump are written). Counted in
`ares_cache_ram_pages_dropped_total`.

<details>
<summary>Far pages of a finished request, dead far pages, and the checkpoint budget</summary>

- **Far pages of a finished request.** The pages a finished request leaves in the device pool
  rank as prompt cache together with their far K and V. The books count those bytes in the
  prompt cache's share, not against the tier (`PinnedRam::set_context_cached`). While the cache
  holds more than its allowance, the conductor takes such pages off the devices first
  (`Cache::trim`, `PrefixIndex::evict_where`): into RAM when the allowance has room, on to the
  drive with `--cache`, or nowhere. A run that has just come back from the drive is not among
  them until the prompt that waits for it has looked (`Cache::release_landed`, #104). The far
  pool unlocks a piece once no page in use lies in it, and the memory goes back to the tier.
- **Dead far pages.** A cut that takes the end of a history takes its checkpoint with it. For a
  model with recurrent state, pages beyond the deepest checkpoint the cache keeps lead nowhere:
  a prompt that finds them replays all of them. Without `--cache` every trim gives them up
  first, whatever the allowance (`Cache::dead_far`, #198; the 35B at `--ram 15G` once kept 380
  such pages, 505 MiB, that every follow-up found and replayed). With `--cache` the drive may
  hold the state of any of them, and they stay.
- **The checkpoint budget** (`Cache::policy_now`) leaves the far pages the cache holds out, so
  the floor keeps its places whatever else the cache holds on the devices. Counting them let
  four pages beyond the floor leave the budget no place while nothing made them go, and a
  request whose run came back from the drive waited for it again and again (#98).

</details>

**A checkpoint with no room in `--ram` ends its request, not the engine** (#305). The places of
the checkpoints are page-locked chunks booked as the K and V are (`PinnedRam::book_checkpoints`,
which says `NoRoom`, the same lack of memory as for K and V). `Places::pointer` that finds no
room refuses the place for that slot, skips the copies into and out of it, and reports a
`SequenceFault::no_memory` after the step; the conductor ends that request with `NoMemory` (507
with `Retry-After`) and goes on (`docs/dev/architecture/overview.md`, "When a sequence fails").
`fit_saves` still keeps the plan from asking for more places than the limit holds; this is the
way down where it was wrong or the machine's memory moved.

**Experts left on the drive are said at load** (`load/mixture.rs`, `log_on_the_drive`). After
the tiers are filled, the load says how many experts have a slot in neither VRAM nor the tier
(at least: the tier may hold copies of experts VRAM holds) and their bytes. A step reads the
drive whenever it picks one of them. When `--ram` keeps them there while the machine has more
available, the load warns and names the limit that would hold them all. The limit stays the
operator's. (A `ram = 30G` on a machine of 62 GiB once left about 15 % of every layer's
experts of an 82 GB file on a QLC drive, which every pass of a prompt read again at 419 MB/s:
[`two-small-cards.md`](../experiments/two-small-cards.md).)

## Room before a step

`conductor/room.rs`, `Model::make_room`, `FarPools::make_room` (`blocks/far/pools.rs`), which
both pipelines drive: the mixture's tier of experts gives way through `Flow`'s `Yield`; a dense
model has no tier (`NoTier`). `NoTier` waits 20 ms between the tries of `FarPools::before_step`
only; `make_room` answers at once, since the conductor asks again after the prompt cache gave
way.

1. Before the conductor writes a step, it hands the model the pool pages in use (held by a
   sequence or by the prompt cache).
2. The model locks the pieces of the far pools they lie in and gives the others back. It first
   sets the far K and V's target (`PinnedRam::set_context_target`): from then on the elastic
   users' allowances leave that room, so the tier gives the pieces up before the step, with no
   step running. The tier gives what its allowance no longer holds, down to its floor. What the
   limit still lacks comes back as a number.
3. The prompt cache gives up as much as is short, at once and without a write: far pages the
   drive has first, then RAM, then far pages unwritten, those of the conversations above the tier
   last; then its
   pages in RAM and its checkpoints down to the floor (`Cache::give_way`, #331). It unlocks every
   chunk of places that holds no checkpoint any more (`PinnedRam::release_unused_checkpoints`).
4. The model is asked again. When the prompt cache had nothing more to give, the model is
   asked past its allowances (`Model::make_room_past_allowances`, `Flow::make_room(live, past)`):
   the tier aims at what it holds less what the K and V lack (`tier_target` in `TierYield`, the
   mixture's `Yield` of `FarPools`), down to its floor. The allowances leave the cache its floor,
   and what the cache holds above it may not go at once (a place in a transfer or with the
   writer); until 2026-12-15 a request of 338K tokens on the 35B ended with 507 for 1.1 MiB
   while the tier held 14.4 GiB above a floor of 48.6 MiB (#258). The tier takes its allowance
   again when the cache has given its surplus back.
5. When nothing more can go, the request that holds the most pages beyond VRAM ends (the step's
   prompts first) with an error that says what was short (`EngineError::NoMemory`, HTTP 507
   `insufficient_memory`). The step runs without it. When the wait for room ends and the tier
   has not settled (it gave nothing although it holds more than its allowance, or it gave
   pieces but not enough), the log says how many pieces it gave and what held it
   (`ExpertStore::ram_held_by`: a step running, reads from the file, copies to the devices,
   CPU jobs, a busy transit, or no piece it can give).

`FarPools::before_step` still locks what a record names, for steps the conductor writes without
planning (the warm-up), and fails the step when it cannot.

Rules that keep this from standing still:

- The tier's growth before a step is no error when the books refuse a piece
  (`StoreError::NoRoom`).
- A floor the tier found because every piece it tried had a busy slot is tried again after
  every step and before a step that needs room (`at_floor`), and the books forget it when the
  tier gives or takes a piece.
- The cache's give-way unlocks the chunks of every place it gave up, also within its allowance
  (#197).

**The places of the step's checkpoints** take their memory as the step is handed over
(`PinnedRam::hold_places`, from `Gpu::dispatch`), in room the limit had free when the prompt
cache took them (`Cache::free_place`). The far K and V locked before the step outrank them and
may take that room; the tier then gives what its allowance no longer holds as well. The
conductor checks that what the places lock still fits (`Cache::fit_saves`). If not, what goes
for nothing goes, then the saves (those inside the step first), and their checkpoints are not
taken. A save that a restore of the same step reads stays: a follow-up turn resumes from the
state its conversation's last turn saves with that record. When its place has no room, the
tier gives past its allowance what the place lacks (`Model::make_room_for_places`), and when
that is not enough the request that restores ends with 507 while the others go on
(`Conductor::make_places_room`; until 2026-12-16 the lock failed the engine). No step fails for
the lock of a place.

## The books

The books (`PinnedRam`, `crates/runtime/src/ram.rs`) count what each user holds. A user asks to
grow; a booking beyond the limit is refused, and the refusal names who holds what.

Below the limit every elastic user keeps to an **allowance**, the bytes it may hold now. The
rank sets the allowances in one place (`Books::allowances`):

- the tier may hold all the room the required users leave, less the prompt cache's floor;
- what the conversations above the tier hold beyond that floor is not the tier's either, as far as
  the slots that spare more than they do leave room for it;
- the prompt cache holds what the tier does not want, at least its floor;
- an engine that follows the machine holds each to the share the machine gives it above its
  floor (see "Dividing" below).

VRAM is planned ahead instead (ledgers), because moving things there is costly: see "VRAM" in
[`devices.md`](devices.md).

**On Vulkan the limit is capped by the devices' host heap** (`crates/server/src/load/host_heap.rs`,
#346). Page-locked memory there is memory of the heap the device reads over the bus
(`ares_vulkan::Device::host_heap`): the driver's memory mapped for the host where one device uses
it, an import of host pages where several do. On amdgpu that heap is the GTT, half the RAM by
default, and every submission must be able to make all of it resident: a tier of 33.4 GiB in a
heap of 31.35 GiB lost the device at the first submission. So the load cuts what the engine
page-locks (`Budget::lockable`, and the plan's `ram::lockable`) to the driver's budget for that
heap (`VK_EXT_memory_budget`, else its size), less what the process holds there already, less a
headroom. The headroom is a quarter of the heap (`HEADROOM_SHARE`: the driver's own use, and
amdgpu's TTM limit of pages, which equals the GTT's size, so that a full heap swaps under every
submission), and on NVIDIA's own driver (by its `VkDriverId`; NVK is Mesa's and keeps the quarter)
at most 512 MiB (`NVIDIA_HEADROOM`, #568). There the heap is a limit of the driver's for each
process, three quarters of the RAM: filled to its size, every submission went through at full
speed, and only the next allocation was refused
([the measurement](../experiments/vulkan-host-heap.md)). Its budget is the heap's size however much
other programs hold and however little RAM is free, so the cap does not keep the machine's
memory there: the watch does ("Following the machine"), as on CUDA. Several models of
one process (the router) share the heap, and an engine's tier and prompt cache grow to its limit
after its load: so every loaded engine books its page-locked limit on the heaps of its Vulkan
devices (`host_heap::Booking`, held by `Loaded` until the unload), and a load counts what the
others booked where that is more than what the process holds now. A load the cap leaves too
little beside other models is no room, so the router can unload them. One plan line says whether
`--ram` was cut (a mixture's is not, below) and to what, and the context's line names the heap
where it cut the limit (`plan::RamFrom::Heap`). A submission that still fails for want of memory while the process holds
more of a host heap than its budget fails as `ares_vulkan::Error::HeapFull`, which names the heap,
not as a lost device; a device-local heap past its budget (VRAM another program took) keeps the
plain code. CUDA has no such heap and no cap.

**Past that cap the tier of experts goes on in ordinary RAM** (#568), and nothing else does. Where
an engine's limit is above the cap, the books hold two bounds: the limit for everything, and the
cap (`PinnedRam::cap_visible`) for what the devices reach. Not so on a device that shares the
machine's RAM: its cap bounds the whole engine ([one pool](vulkan.md#unified-memory)).

- *What goes where.* The tier's pieces, their size and their places in the region are the same. A
  piece is first locked for the devices (`Locker::lock`); when the cap, the prompt cache's part of
  it or the driver has no room, it takes ordinary memory (`Locker::lock_ordinary`,
  `ram/ordinary.rs`). With room under the cap there is none, and on CUDA, which has no cap, never.
- *The others.* K and V, the prompt cache and the step buffers are booked under the cap. Their
  allowances are computed from it as if the tier ended there, so the tier's ordinary memory takes
  nothing from them. When K and V need a piece under the cap, the tier gives one the devices reach
  (`PinnedRam::experts_visible_most`, `ExpertStore::set_visible_target`) with its coldest experts,
  as ever, and takes an ordinary one for it before the next steps.
- *Under pressure.* The machine's watch counts both kinds. Ordinary pieces are given back first
  and taken last. Where K and V already want more of the devices' memory than the tier can give,
  ordinary pieces still go to the machine: a tier stuck in the devices' memory alone tells the books
  no floor (`ExpertStore::ram_floor`). K and V that lack only the devices' memory take no ordinary
  piece from it (`PinnedRam::short_of_limit`). A piece stays what it is while it is held: when the
  cap has room again, ordinary pieces are not exchanged for others, which would read their experts
  from the drive again.
- *The CPU and the reader* use an ordinary piece as any other.
- *The devices never get an address in one.* Every address in the tier that a device gets comes
  from `HostRegion::for_device`, which refuses an ordinary piece (and `ares_vulkan` refuses memory
  that is not locked for it). A copy goes through the staging slots of transit
  (`expert_store/staged.rs`), up and down. A copy that finds no free one waits as one that finds
  no slot does. A device without wide steps has no transit: its store gets staging for these copies
  alone, 16 slots. Where even that is more than an eighth of what the devices reach, the tier ends
  at the cap, and the load says so.
- *What an upload costs.* The host's copy into staging is timed by the byte, and the split between
  the CPU and the link counts it for the misses that lie in ordinary memory
  (`CostModel::record_copy`).
- *Swap.* The kernel may write ordinary memory to swap, and would take a resting model's experts
  first. An expert in swap comes back a few pages at a time, inside a CPU job, slower than a read
  from the file. So a piece is locked with `mlock`, for the process alone. The kernel holds that
  against `RLIMIT_MEMLOCK` (8 MiB by default; the drivers' own locks are not held to it), which
  the server raises as far as it may. Where that is too little the pieces are brought into memory
  and not locked: to refuse them would leave the experts on the drive on most machines, which is
  worse than what swap may do. The load then warns when the machine has swap, and the log warns
  when the process has 256 MiB there and at each doubling (`Meminfo::swapped`).

**Where a device takes no host pages** (AMD's Vulkan drivers, #438) the tier's pieces and the far
pool's pieces are memory the driver allocates, one allocation each, not pages of the engine's
reserved range ([`vulkan.md`](vulkan.md), "Host memory"). The books and the limit are the same: a
piece is booked in `PinnedRam` before it is allocated (a refusal by the limit makes no
allocation), the host-heap cap counts the same bytes, and a piece the driver has no room for is
no room as a limit is (`StoreError::NoRoom`; for the far pool `ContextShort`). The memory is
freed when the piece is given up, through the gate. It is expected to lie outside the process's
resident set on these drivers (amdgpu maps it `VM_PFNMAP`; the AMD tester of #345 shows it), so
`PinnedRam` follows the machine with it added to the process's own (`Meminfo::own`), and `top`
shows the process's resident memory smaller than the books by the tier and the far pool. On
NVIDIA's driver, which counts it (twice) in the resident set, the books are the same and `top`
shows more than the books ([the measurement](../experiments/vulkan-amd-host-memory.md)).

An engine with a fixed limit (`PinnedRam::new`: tests and tools) holds what the limit allows.
An engine that follows a `Machine` (`PinnedRam::following`: every engine of the server) has its
allowances set look by look.

## Following the machine

`crates/runtime/src/ram/machine.rs`: `Rule`, `Follow`, `Machine`. One watch per process reads
`MemAvailable` every 50 ms, and every 5 ms while a release is under way. Inside a control group
with a memory limit it takes the lower of that and what the group still allows (`Meminfo`): for
the group and every group above it, the limit (`memory.max` or `memory.high` of cgroup v2,
`memory.limit_in_bytes` of v1) less what the group holds beyond its inactive page cache
(`memory.current` less `inactive_file`). The kernel counts page-locked memory against the group
and kills a process whose group holds more than its limit; `/proc/meminfo` only says what the
machine has.

| Part of the rule | What it does |
| --- | --- |
| Headroom | What the engine leaves available: the kernel's high watermarks (`/proc/zoneinfo`) plus the fastest growth of other programs seen (bytes per second over the last four looks, the process's own taken out) times the engine's reaction time (the look period plus the slowest release seen). Until something else is seen it assumes 2 GiB/s and 100 ms. What was seen above the assumptions is halved every ten minutes. At most a sixteenth of the machine's RAM, so one jump of the numbers does not cost the engine its memory for an hour. |
| Giving back | When less than the headroom is available, the elastic users together may hold that much less, at once: the order of "Dividing" from its end (the checkpoints first, the tier when they have nothing left; of a weighed tier the slots worth less go before what the cache holds), the engines of a process alike. Only what an engine holds less in the end is timed as a release: room that goes from the tier to its cache is none. Required memory is never asked for. |
| Taking | When more than the headroom plus a band (two pieces, or a quarter of the headroom when that is more) has been available for a while, the users may grow to the middle of the band. The wait starts at 3 s and doubles, up to 5 minutes, each time memory had to be given back within a minute of a take; a give long after the last take resets it. Memory free at a model's load is taken without the wait. |
| Dividing | By rank (`divide_engines`): the tiers of all loaded mixtures first, then the checkpoints with what is left. Where conversations rank above a tier, it comes first only with the slots that spare more than they do; then what they hold, then the tiers' other slots, then the caches with the rest. The tiers are one pool: each model's hot set first, then the rest by the models' heat ("One pool for several models" in [`experts.md`](experts.md)). The watch over the devices' memory divides a device among its tiers the same way. |

<details>
<summary>The headroom on the development machine</summary>

The kernel's high watermarks were 33 150 pages (129.5 MiB). The helper that grows memory wrote
1.4 to 1.9 GiB per second from one thread, which is where the assumed 2 GiB/s comes from. So
the headroom was 129.5 MiB + 2 GiB/s x 150 ms = 437 MiB until something else was seen, at most
1.95 GiB. The measurement is in [`host-memory.md`](../experiments/host-memory.md).

</details>

## The users as built

**Required buffers.** The step record and the devices' read-back buffers, with the page-locked
buffers a model's parts hold, booked at start (`required_ram`, `Model::pinned_ram`). For
`qwen35` that includes the token embedding table (313 MiB and 521 MiB in the two measured files
of the 27B) and the staging buffer of the rows a step uploads from it, unless the device keeps
the whole table (see "The token embedding of `qwen35`"; the server refuses a limit below it and
names the shares).

**The tier of experts.** One range of addresses planned for all the tier can ever hold (what the
limit leaves and the experts without a VRAM slot can use), page-locked in **pieces of 64 MiB**
(`expert_store/region.rs`).

- A piece takes memory when it is locked and gives it back when released (unlocked, then
  `MADV_DONTNEED`). A piece is whole slots of one pool and starts on a page: a device copies
  from one locked range, not across two.
- The tier starts with the pieces its allowance holds.
- **Giving pieces up.** When the allowance falls, pieces are given up between steps, once no
  read, copy or CPU job touches the tier's memory. The end of a step waits up to 20 ms for what
  is on its way and otherwise tries after the next step; an idle engine gives pieces up on the
  watch's thread.
- **Which slots go.** A piece holds slots of a few layers, so it is not given up as it lies. The
  layers of the pool give the slots worth least per byte, by the rank of each layer's last slot
  (#211, `ExpertStore::ram_slot_worth`; without heat, every layer in proportion to what it has
  above the two a layer keeps), each layer its coldest (copies of experts VRAM holds first).
  Experts that lie in the piece and stay are copied into the slots that were given
  (`expert_store/elastic.rs`; `Tier::vacate`, the bookkeeping the VRAM loans of a step's
  scratch use too).
- **Unlocking.** A piece is never unlocked while a step runs ("When page-locked memory
  changes"). What a step's end gave up is unlocked once every device has ended the step, by the
  conductor as it collects the step, or by the watch's thread for an idle engine (with the
  store held, so no step begins). A piece given up keeps its lock until then and is not locked
  again before (`HostRegion::is_releasing`): the driver refuses a lock of a range a lock still
  covers (`CUDA_ERROR_HOST_MEMORY_ALREADY_REGISTERED`).
- **Taking pieces.** When the allowance rises, a piece is locked before every step on the
  conductor's thread (`Flow::before_step`; that step begins 30 to 70 ms later), or by the watch
  for 40 ms at a time while nothing runs. Its slots come back empty and fill from what the
  routers pick, and from the heat while nothing runs ("The usage profile of the experts" in
  [`experts.md`](experts.md)). Nothing is read into the tier while it holds more than it may.
- The piece that holds staging is never given up, and the tier says so when it can give no
  more.

<details>
<summary>Why 64 MiB: lock and release times</summary>

RTX 4070, load average 22, two rounds each:

| Operation | Time |
| --- | --- |
| Lock a GiB for a device (`cuMemHostRegister`, which also brings the pages in) | 380 to 680 ms whatever the piece size; 32 to 43 ms per 64 MiB piece |
| Release a GiB in pieces of 16 MiB | 142 to 166 ms |
| Release a GiB in pieces of 64 MiB | 105 to 111 ms (7 ms a piece, the slowest 10 to 13 ms) |
| Release a GiB in pieces of 256 MiB | 76 to 102 ms (21 to 43 ms a piece) |

With 64 MiB a release takes effect within about 10 ms, and a GiB is back in a ninth of a
second. The process's resident memory went from 192 to 1216 MiB and back to 192 in every round.

</details>

**The prompt cache in RAM.** One user in the books (`PinnedRam::want_cache`, `cache_allowance`,
`on_cache`).

- *Pages.* A buffer per device share of a page, locked when a page leaves the devices
  (`PinnedRam::cache_buffer`: `cuMemHostAlloc` for that device; on Vulkan the device's own
  memory mapped for the host, which costs RADV's submissions nothing where an import of host
  pages costs each of them, #182). Kept for the next page and given back when the allowance
  falls.
- *Checkpoint places.* Locked per device part in chunks of at least 32 MiB, for that part's
  device only, when a place is first used (`PlaceChunks`), before the step or transfer that uses
  it is handed over (`PinnedRam::hold_places`). In a model whose checkpoint is larger than a
  chunk (the 27B) a chunk is a place. In a small model a chunk goes only when all its places are
  free; checkpoints are not moved to free one.
- *Within the allowance.* The conductor takes nothing new when the allowance has no room. When
  it falls, it gives up what goes for nothing first and writes what only RAM holds before that
  goes (between steps; an idle conductor is woken for it; see "In RAM" under "Sequence state").
  A chunk in which no place is in use is unlocked and freed (`PinnedRam::sweep_checkpoints`),
  and locked again when a place in it is used again. The conductor sweeps as it gives places
  up, not only at the machine's next look (#101).
- *The floor.* For a model with recurrent state a place for each request that can run at once and two
  more (`floor_places`); with `--cache` three places and 16 pages. There the conductor gives checkpoints up only after they left for the drive (see
  "RAM" under "On SSD").
- *Counting places as the books do* (`Cache::places_held`, #78): the chunks they lie in, a chunk
  once however many of its places are in use, and the floor as the books lock it: where places
  share chunks, the first chunk of every device part holds the floor's places alone, which
  new checkpoints take when the allowance has room for nothing larger (#237: with place 0 alone,
  the second place of the floor locked a whole chunk of up to `per_chunk` places). A place whose
  chunk is not locked yet counts as locked in the sweep: its save waits for the next record,
  which locks it. The floor keeps as many checkpoints wherever they lie (`give_up_toward_floor`): in
  other places than the first ones they may hold up to a place more (a card that keeps 64 bytes of
  a sequence's state has many places in a chunk). A running request whose K and V need memory
  leaves them that only while it is less than one page of its K and V. Until #491 one of them
  went for 9 984 bytes.
- The first use of a place waits for its lock before the step, on the conductor's thread (21 to
  22.5 ms for 93.5 MiB, 11.8 ms for 56.1 MiB, measured with the 27B). Locking ahead in the
  background is not built.

**Buffers for the drive** (`--cache`). Checkpoints pass through ordinary memory aligned for
direct I/O, allocated when first used and kept. They are not in the books: the server takes
their most (`SsdConfig::transit_ram`) off the limit before it hands the rest to the books. Nor
is the store's own transit buffer: 1 MiB for each thread that writes or reads memory the kernel
cannot pin for direct I/O (Vulkan's page-locked memory on amdgpu; see
[`prompt-cache.md`](prompt-cache.md)).

**The n-gram table's reads** (the 35B, `mixture/ngram.rs`, ares-io `RowReader`). Ordinary
memory, counted among the required buffers (`ngram::most_bytes`): the cache of rows (16 MiB),
the rows of the widest step's gathers (the step's own with the rest of one, and two read ahead,
each 16 rows of 136 bytes a token), those of the prompts that wait for their turn (at most 16 384
tokens together, 50 MiB), and the buffers of the reads. A gather keeps at most
`READ_WINDOW` (16 MiB) of reads at the reader and submits the rest as they come back; a gather
given up (a read ahead nobody asked for) submits nothing more. About 380 MiB for a pass of 32 768
rows. Before #343 every read of a gather went to the reader at once, each with a buffer of 4 KiB
for a row of 136 bytes, and the pool kept them: 2 GiB a pass of 32 768 rows, up to three gathers
at once with the reads ahead (#335), none of it in the books.

The reader of the table is a reader of its own, so that the store does not take its completions.
Where the file is read with direct I/O it asks the drive 128 blocks at once for the rows a step
waits for (`ngram::ROW_DEPTH`; the store's reader has 32 chunks at once, for experts of 1 to
2.5 MiB). The NVMe drive of the development machine gave 89K reads of 4 KiB a second at 32 deep
and 212K at 128; other kinds of drive were not measured. A file read through the page cache
keeps 32 (a reader that must bounce reads holds 1 MiB for each slot of its depth). The rows of
prompts that wait keep 32 too: nothing waits for them, and they must not delay an expert that a
running step needs. An expert read that arrives while rows are at the drive waits for half a
MiB of scattered blocks, more where rows touch and are read together (up to 256 KiB a read); the
buffers stay within `READ_WINDOW` (16 MiB) in any case.

**What `top` shows** (#343). The process's resident memory is more than the books: anonymous
memory beside them (the driver's, the server's: a few hundred MiB) and the pages of the files
it maps (the model's files, which the loader reads through, and the token table,
`HostTable::mapped`). The kernel drops file pages when it needs the memory; `--ram` does not
count them. `GET /metrics` splits the resident memory
(`ares_process_resident_bytes{kind="anonymous|file|shared"}`, `ares_process_swapped_bytes`),
and the log says when it passes `--ram` by more than a GiB (or a sixteenth of the limit), and of
which kind, once until it is back below the limit and half that: anonymous memory past it is a
warning, memory outside the books (`crates/server/src/resident.rs`). It compares against the
server's whole `--ram` (`Models::ram`), not the room the models without a part of their own
share of it: parts that presets name and the SSD transit memory are the same process's.

**How the users meet.** The limit is `GpuConfig::ram_limit`, which the server sets from `--ram`
less the drive's buffers. The log states it, what the machine has available and the headroom.

- For a model with a prefix cache, what the limit leaves after the required memory is the
  prompt cache's budget (`RuntimeConfig::cache_ram`), so its places and pages never lock more
  than the limit. A dense model's prompt cache so uses what the machine has, less the headroom,
  and gives the coldest up when the machine needs memory.
- In a mixture both elastic users meet: the tier, and the prompt cache of its recurrent state
  (`Model::prefix_cache`, with `--cache` its level on SSD), whose floor the server books before
  the tier (`load/ram.rs`, `Budget`). A dense model has no tier.
- A prompt's working memory, staging and checkpoints do not borrow from each other at run time.
  Staging is a fixed part of the tier, sized at load.
- The ranks also decide between the engines of a server ("Several models").
- A lock that does not fit the limit fails the step with the books in the message.
- `GET /metrics` reports the bytes locked (`ares_checkpoint_ram_bytes`,
  `ares_expert_ram_tier_bytes`) and the expert store's counters (`ares_expert_*`).

**Consequences seen in the measurements**
([`host-memory.md`](../experiments/host-memory.md)):

- A release takes as long as the step that runs, since the driver's unlock waits for the device:
  11 ms on two cards that decode, three seconds on one card under load, 17 to 25 s during the
  long steps of a load.
- That time enters the headroom, so after a load the headroom is at its most (a sixteenth of the
  RAM) and falls back as the slow release is forgotten. A release that does not wait for a step
  would keep it at a few hundred MiB; it would need memory the device does not read during a
  step, and is not built.
- With `--ram 28G` on a machine with 21 to 22 GiB available, the engine holds what is available
  less the headroom at load (20 to 21 GiB), not 28 GiB. Flash-Next on two cards can use about
  16 GiB of it (its experts without a VRAM slot), on one card all of it.
- Not tried: a mixture and a dense model on the same device with memory short.

## When page-locked memory changes

`crates/cuda/src/gate.rs`.

**The rule, for every thread of the process: page-locked memory changes only while no device
runs a job** (a step, a transfer between the devices and the host, a job of the image tower).

**Why.** Allocating, freeing, locking and unlocking page-locked memory (`cuMemHostAlloc`,
`cuMemFreeHost`, `cuMemHostRegister`, `cuMemHostUnregister`) take a driver lock every call of
the process needs, and a free or unlock waits under it for the work the devices have queued. A
step's kernels wait on the device for the host: for the slot of an expert the store brings
(`expert_ffn.cuh` polls the table entry `CudaSlots::set_entry` copies), for an expert the CPU
computes, for the peer's half of a layer. The thread that ends such a wait enqueues a copy,
which needs the driver's lock. So a free on another thread during a step waits for the kernel,
the kernel for the thread, the thread for the free, for good (a kernel gives up after
0xF0000000 polls, about an hour).

<details>
<summary>The hang that showed it, and the sources</summary>

Flash-Next on two cards at `--ram 8G` with a named context beyond VRAM (`real_cache`'s resume
test): the watch's thread was in `cuMemFreeHost` of a chunk of checkpoint places
(`PinnedRam::sweep_checkpoints`), device 1 in `cuMemcpyHtoDAsync` of a slot entry waiting for
the driver's lock, the conductor waiting for device 1, the engine deaf to SIGINT.

NVIDIA documents part of it: the CUDA C Programming Guide lists "a page-locked host memory
allocation" among the operations between which the commands of two streams cannot run at the
same time (3.2.6.5.4, "Implicit Synchronization"), and `cuMemFree` "may perform implicit
synchronization". PyTorch's host allocator notes that `cudaFreeHost` "waits for the work already
queued on the current device" (`aten/src/ATen/core/CachingHostAllocator.h` at 09daa3ff) and
frees outside its locks. llama.cpp frees page-locked memory only at unload and vLLM takes its
buffers once, so there was no code to take.

</details>

**How it is built.** The executor holds the gate from the hand-over of a job to its end
(`gate::Steps`, from `GpuExecutor::dispatch` to `collect`; the hand-driven `Session` of the
model's tests around its step). Each device thread marks itself inside the job
(`gate::InStep`).

| Operation | Behaviour |
| --- | --- |
| Lock or allocate (`gate::change`, in `PinnedBuffer::new` and `HostRegistration::new`) | Waits until no job runs and keeps the next one from beginning until done. Inside a job it fails with an error instead of waiting for its own step. A thread that holds what a step waits for (the watch's thread with the expert store held) only tries (`gate::try_change`). |
| Free or unlock (`gate::retire`, in the drops of `PinnedBuffer` and `HostRegistration`) | At once when no job runs, otherwise when the last running job ends, on the thread that ends it (the conductor in `collect`, before the next step). A user that books its bytes (a chunk of places, a cache page, a piece of the tier or of a far pool) retires the memory with its booking and with what follows the unlock (`MADV_DONTNEED`, the piece free to lock again): the books get the bytes back when the memory is free, and a piece is not locked again before its unlock is done. |
| Device memory (`cuMemFree`, which "may perform implicit synchronization" too) | A `DeviceBuffer` dropped inside a step or beside another engine's step is freed where no job runs (`gate::retire`). |

Consequences:

- What a step needs locked is locked before it is handed over, on the conductor's thread: the
  chunks of the places the record's copies and saves use (`PinnedRam::hold_places`, also before
  a transfer that brings checkpoints in), the pieces of the far pools the record's tables name
  (`Model::before_step`, `FarPools::before_step`), and in a mixture a piece more of the tier when
  it may hold more (`Flow::before_step`). A wrapper of a model must pass the hook on; a
  step with far pools that was not prepared so fails.
- The buffers a prompt read layer by layer reads its picks into and sends its inbox from are
  taken when a part is opened.
- A step allocates no device memory and makes no blocking copy (GitHub issue #2). The 27B's part
  keeps room for the largest attention plans its steps can make (`PlanConfig::plan_bytes_bound`,
  per group of rows and number of KV heads); a plan that does not fit fails the step instead of
  taking `Plan::upload`, whose allocation and synchronous copy can wait for a kernel that waits
  for the other device's thread.
- The gate is the process's, as the driver's lock is. An engine that loads beside one that
  serves waits for its steps, and what an engine frees while another runs a step waits for that
  step's end. An engine takes most of its memory when its model opens.
- What looks at a device's free memory (`Device::mem_info`, which a placement reads) or finds no
  room for an allocation (`DeviceBuffer::new`) first waits for the frees that are due
  (`gate::settle`), so a model loaded after an unload sees the memory the unload gave back.

What the frees between steps cost is in [`host-memory.md`](../experiments/host-memory.md)
("Page-locked memory between steps").

## Nothing that costs speed happens silently

| Event | What the engine says |
| --- | --- |
| Load | How many tokens of state fit in VRAM; if the context is larger, that K/V spills to RAM, from which point, and how much RAM that can take at most. A context that fits in VRAM never offloads. Also the RAM limit, what the machine has available and the headroom. |
| The expert tier in RAM shrinks | Generation gets slower (experts come from the SSD). The tier's bytes are a gauge, pieces given up and taken are counted (`StoreStats::pieces_released`, `pieces_locked`, `piece_evictions`), and every shrink writes a log line: what was given back, what the tier holds and may hold (`ExpertStore::on_shrink`, `Mixture::with_log`). |
| The prompt cache in RAM shrinks | Routine, only counted (`ares_checkpoints_dropped_total`, `ares_cache_ram_pages`, `ares_cache_ram_bytes`). With `--cache`, what only RAM holds goes to the drive first; what was due there and given up unwritten is counted apart (`ares_cache_ssd_checkpoints_skipped_total`, `ares_cache_ram_pages_dropped_total`). |

## Loading and unloading

Switching models should take seconds, bound by the hardware and not by the engine.

| Goal | Built |
| --- | --- |
| **Nothing to start.** The process, device contexts and kernels stay loaded while models come and go. CUDA kernels are precompiled; Vulkan pipelines want a pipeline cache on disk. | The server process stays. A device's driver context is opened with the first model on the device and closed with the last, so a server with nothing loaded holds no device memory and a model whose device failed loads on a fresh context. A model that replaces the only other one on its devices therefore opens them again; that cost is part of its load time and not measured apart. |
| **Weights at the speed of the slowest link.** Direct I/O (or the page cache when the file is there) into page-locked staging, copied to all devices at once, each on its own stream. Limits: the SSD and each card's PCIe link (about 3.3 GB/s for the RTX 3060 on its x4 slot). | Each device's thread uploads its own share: from the file's mapping what is in the page cache, the rest read with ordinary reads into the loader's memory first, since the kernel may stop reading around a mapping's faults and a reload then read one page per fault (GitHub issue #66; `blocks/arena.rs`). The driver stages those copies; our own page-locked staging is not built. |
| **State is reserved, not prepared.** The page pool is a few large device allocations. Pages are never cleared (a page table decides what is valid) and there are no warm-up passes (no graphs to build). Page-locked memory is taken in chunks in the background, only as far as offload needs it. | The checkpoints' places are locked in chunks when first used, on the conductor's thread, not in the background. |
| **Unloading frees and returns.** | With `--cache`, the prompt cache writes what is worth keeping at unload (what only RAM holds, and the devices' pages and checkpoints; see "On SSD" under "Sequence state"), and a model loaded again finds its conversations. Without it the model's prefix cache goes with it. A mixture writes its experts' usage profile (96 KiB for Flash-Next) if steps ran since it last did. The unload ends the engine's requests, joins its threads, drops the engine and compares each device's free memory before and after with what the model took at load; the log has both and the time. |

Models load and unload while the server runs through its router mode ("Several models" under
Server). Load and unload times of the real files through it are not measured yet.
