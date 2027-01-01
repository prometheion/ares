# The prompt cache in RAM and on SSD

The prefix cache has three levels: the devices, host RAM and the drive, as in the owner's
llama.cpp fork. There is no prompt-cache level in VRAM besides the working state on the cards.
A model takes part when its device side moves its state to the host and back
(`Model::durable`, `DeviceModel::transfer`); both pipelines do, on the shared slot block.

| Level | Holds | Code |
| --- | --- | --- |
| Devices | the index: its pages (VRAM; far pages in page-locked RAM) and its checkpoints (places in page-locked RAM, inside `--ram`) | `ares-state` ([sequence-state.md](sequence-state.md)) |
| RAM | what the devices gave up, page-locked, inside `--ram` | `crates/runtime/src/cache/ram.rs` (what it holds, what goes first), `cache/moves.rs` (when things move) |
| SSD (`--cache <DIR>`) | what left RAM, and what is worth keeping when an engine ends | `cache/ssd/` (`pump.rs` moves it) over `ares-store` |

**Sliding-window rings** ([sequence-state.md](sequence-state.md#sliding-window-rings)) are
per-sequence state, not shared pages: the prompt cache keeps only the shared pages of a model's
global layers, with every format of K and V, and a ring is saved and restored with the sequence's
checkpoint. A replay after a restore rebuilds the ring from the replayed rows like any step writes
it.

A run that comes back from either level enters the index through the same helpers
(`run_of`, `deepest`, `run_pages`, `take_page`, `keeps_form`, `Cache::hang`): RAM's at once
inside the look, the drive's across the pump's rounds. A page of a run enters the index only where
the page before it is in the index: while a run was on its way the page before the first could
leave it, and a page entered under a name the index does not know would count as the first of a
chain and leave its parent a leaf that goes while it lives (`Cache::page_in`, #260).

**Who takes part.** Every request unless it says `cache_prompt: false`
(`GenerateRequest::cache`). Such a sequence asks the cache nothing, publishes no pages, tails
or checkpoints, and its pages go back to the pool with it; the conductor skips the cache for it
(`Active::cache`). The parts of a decision use the cache; what a fork computes does not enter
it (`Active::enters_cache`; "Decisions" in [sequence-state.md](sequence-state.md)).

## In RAM

| Topic | Rule |
| --- | --- |
| What it holds | A page or tail the index gives up is copied into RAM before anything writes its pool page again (`Cache::settle_leaving`, before every record and at the front of every batch of transfers), under the name the index gave it. Its checkpoint goes with it and stays in its place. A copy is one buffer per device share of the page, page-locked for the device that copies it (`PinnedRam::cache_buffer`), so copies are DMA both ways. |
| A hit | An arriving prompt, or a waiting one looked at again, gets what RAM holds after the index's pages, copied back before the step is planned (`Cache::probe`). The pages take pool pages (cached pages nobody holds make room and go to RAM first, in the same batch), enter the index in order, and the checkpoint that hung on one of them is attached in its place. A tail the prompt goes on with comes with the state at its end, so the next turn replays nothing. |
| Where a run ends | With recurrent state, at its deepest checkpoint, unless a tail with its state follows or the drive goes deeper. |
| Copies stay | RAM keeps its copies: a page that comes back and leaves again costs no copy. |
| When pages come back | Only on arrival and on a look before the plan, since they take pool pages the plan must see. A request the accounting starts mid-plan takes what the index has. A waiting request brings pages back once, and once more after it gave way; otherwise two waiting requests take each other's pages at every step. |

**What goes first.** By class, then least recently used:

1. copies of pages the devices hold;
2. what the drive holds, and what is not worth writing (a text shorter than the SSD level's
   least, a tail without its end state); everything, when there is no SSD level;
3. the rest, which is written first.

A page arrives as the most recently used of what left the devices, and the devices give a text
up from its end, so a text goes from its end here too. A checkpoint goes alone or with its page.

When the cache gives memory back down to its floor, the checkpoint that spares the next requests the
fewest rows goes first there too (`give_up_toward_floor`, "Which go first" in
[sequence-state.md](sequence-state.md#which-go-first)), except that places go by whole chunks of locked memory
and that those inside a running prompt stay spread over it. The ranking keeps roots longest; by it alone a
long prompt's root stayed and its anchor went, so the same prompt sent again replayed every row.

**Memory.** Pages and checkpoints are the prompt cache's share of the engine's page-locked RAM,
its lowest user ([host-memory.md](host-memory.md)). The cache takes what the allowance leaves
and gives back what it no longer holds (`Cache::trim`), in this order: what goes for nothing,
then what only RAM holds (written first, freed when the writer is done), then the index's
coldest checkpoints.

- Checkpoints come before pages. A new checkpoint makes RAM give up what goes for nothing, then
  the checkpoints that hang on pages in RAM, then the index's by ranking. Pages above their
  floor make room for checkpoints, not the reverse.
- The devices lock a place's memory when a step first uses it, and a lock beyond `--ram` fails
  the step. So a checkpoint takes a free place whose memory is still locked, else a place whose
  lock the limit has room for (`PinnedRam::place_lock`), after giving up what goes for nothing;
  with neither, it is not taken. Until the step with its save has run, that room is the place's.
  Without this, a 29k conversation's pages left the next turn's checkpoint no room under
  `--ram 3G` and the step failed.

**Room for what comes.** When RAM is full, the coldest of what only RAM holds is written ahead,
so there is room for 16 pages and a checkpoint without waiting for the drive
(`Cache::clean_ahead`). A page worth keeping waits for the writer only when nothing else gives
room (`Cache::page_room`). Reads from the drive take at most half the floor, so pages leaving
the devices find the other half. The floor itself is under [RAM and the drive](#ram-and-the-drive).

**Counted** in `/metrics`:

| Metric | Counts |
| --- | --- |
| `ares_cache_ram_pages`, `ares_cache_ram_bytes` | what RAM holds |
| `ares_cache_ram_pages_in_total`, `ares_cache_ram_pages_read_total` | pages in and back out |
| `ares_cache_ram_pages_dropped_total` | pages worth keeping that went unwritten (no room, or no SSD level); a page the drive has or the writer has been given is not one |
| `ares_cache_transfer_nanoseconds_total` | the conductor's wait for batches of transfers, both levels, counted once per batch |

<details><summary>Measured with and without the RAM level (2026-11-16)</summary>

Qwen3.8-27B Q4_K_S on the RTX 4070 and RTX 3060, tensor split 0.625 / 0.375, two sequences, MTP
on, `--ram 3G`, `--context 32768` (so a second conversation of 29 322 tokens pushes the first
off the cards), `--cache` on a compressed btrfs volume shared with other work. Conversation A
(8k or 30k tokens: facts and a question): turn 1 cold, turn 2 from the cards, then conversation
B (29 322 tokens), turn 3 of A, a server restart, turn 4 of A. Time to first token on
`/v1/completions`, most probable token, load average beside each run. "Before" is the build
without the RAM level (pages written as computed), whose turn 3 comes from the drive.

| First token after | 8k, after | 8k, before | 30k, after | 30k, before |
| --- | --- | --- | --- | --- |
| Computed (turn 1) | 6.33 s (load 25) | 6.23 s (load 5) | 30.15 s (load 4); 30.14 s (load 8) | 30.31 s (load 3) |
| From the cards (turn 2) | 0.125 s | 0.131 s | 0.136 s; 0.133 s | 0.142 s |
| After B pushed A out (turn 3) | 0.262 s from RAM (33 pages) | 0.302 s from SSD (32 pages); 1.815 s with the drive busy (load 12) | 0.461 s from RAM (202 pages, load 3); 1.327 s (load 21) | 0.532 s from SSD (201 pages) |
| After a restart, from SSD (turn 4) | 0.943 s (60 pages, load 17) | 0.596 s (load 4); 1.152 s (load 12) | 0.839 s (229 pages, load 2); 2.62 s (load 15) | 0.673 s (load 2) |

- No resumed turn replayed anything.
- Turn 3 from RAM first moves B off the cards into RAM (203 pages, new buffers); before, B's
  pages were already on the drive. With the drive busy, the read from SSD before took seconds.
- Of the 1.327 s at load 21, copies took 0.236 s both ways; the rest is mostly locking new
  buffers for B (RAM grew by 0.9 GB), a first-growth cost that locking ahead would hide.
- B's pages moving into RAM while B was read cost 0.27 s of its 33 s.
- Writes before: every turn wrote what it computed (8k: 430 MB turn 1, 5 MB turn 2, 1214 MB
  with B; 30k: 1214 MB turn 1 and with B). After: nothing while serving; the stop wrote 1.65 GB
  in 17.9 s (8k, load 19) and 2.43 GB in 8.8 s and 28.4 s (30k, loads 3 and 21). A stop before
  wrote only what was queued (0.4 s).

</details>

## On SSD

`ares --cache <DIR>` adds a level below RAM. What leaves RAM is written to a store, and so is
what is worth keeping when an engine ends. A prompt whose start is in no level above but in the
store has it brought back before it starts. A conversation therefore resumes after its pages
left the devices and RAM, after an unload (router mode) and after a restart. Nothing is written
as it is computed.

### The store

`ares-store` keeps two kinds of record under a page's chain hash: the page, and the recurrent
state checkpoint at its end, in one directory per fingerprint.

- A record is a header block and one part per device, each padded to 4096 bytes, written and
  read with direct I/O from aligned buffers (through the page cache where the filesystem has no
  direct I/O).
- Memory the kernel refuses to pin for I/O (`EFAULT`: Vulkan's page-locked memory on amdgpu, a
  driver mapping) goes through a 1 MiB transit buffer per thread, still with direct I/O.
- Pages and checkpoints lie in separate segment files of 256 MiB. A conversation's pages sit
  together; its checkpoints, which later turns leave behind, age and go without taking pages.
- A new segment takes its 256 MiB at once (`fallocate`): its records lie together and a write
  does not grow the file. It is cut to its records when the store moves on to the next segment,
  closes, or opens again after a crash (the zeros past the last record end it as a torn record
  does). At most one segment of each kind is longer than its records. Not on tmpfs, where it
  would take RAM.
- On btrfs the store's directory is made without copy on write (`chattr +C`, `FS_NOCOW_FL`), and
  the segments take that from it: a record is written once, in place, without data checksums and
  the metadata copy on write adds to each write (the store has its own checksums). Segments made
  before keep what they have. `lsattr` on a segment shows `C`.
- The index is rebuilt from the record headers when the store opens.
- One process per store (a lock file). A second server on the same directory and fingerprint
  waits a second for the lock, then runs without the level and says so. The wait covers the
  previous engine and a process forked from this one that has not yet run its program.

### Bytes move outside of steps

| Who | Does |
| --- | --- |
| One writer thread | writes a page straight from its RAM buffer, syncs a second after its last record (every ten seconds while records keep coming), and gives the buffer back to RAM, whose page is then on the drive too |
| Device threads (`Executor::transfer`) | copy a checkpoint out of its place into one of three buffers of ordinary memory before the place is written again or loses its memory |
| Four reader threads | read what comes back into RAM buffers (at most half the page floor in flight) and check it |
| The conductor (`Cache::pump`, top of its loop) | moves what was read to the devices between steps |

What waits for the writer lies in a queue the conductor looks into (`cache/ssd/queue.rs`): a
record the writer has not begun can be taken back. The store's index is locked to reserve or
find a record, never while bytes move or a file is made, cut, stamped or removed: the index
decides, and the writer does the work with the lock released (`Begun::Segment`,
`PageStore::chores`). The file of the day's bytes is the writer's work too.

### A drive that does not keep up

It costs the cache entries, never the running requests. The step loop waits for the writer in
three cases: a checkpoint that must leave its place while the writer has every buffer, a page
worth keeping that leaves the devices when RAM has no room, and a prompt whose page or
checkpoint is being written at that moment. All of them share one budget over time
(`cache/ssd/pace.rs`): half a second in a row (`SsdConfig::patience`), which fills up again with
one part in a hundred of the time that passes. What stays where it is waits for nothing: RAM
writes checkpoints ahead only as many as buffers are spare, and looks again at the next pump.

The drive is **behind** when something finds every buffer of its kind with the writer and the
budget is spent, or when RAM's write-ahead lacks buffers for 30 s without a break and as many
bytes wait for the drive afterwards as before. The time alone says nothing: a full RAM level is
due at once, however large it is, and a drive that keeps up works it off. Buffers that reads hold
say nothing about the drive either. It keeps up again once nothing has lacked room for 30 s
(twice as long each time it falls behind anew, up to 8 minutes). While it is behind:

| What | Goes to the drive |
| --- | --- |
| A checkpoint the drive is spared (`Cache::spared`, below) | no: it is not even copied out of its place |
| The end of a conversation and its last anchor, a root, a start that several texts share | yes; without a free buffer it takes that of a waiting one that still has its place (written ahead only) or that the drive is spared |
| A page | the start of a text before its end: a page takes the buffer of a waiting page with a higher number, or of the coldest page in RAM, since a text is found from its first page on |
| What a prompt wants back | it takes a buffer the writer has not begun |

**What the drive is spared** (`cache/spared.rs`): a checkpoint whose conversation resumes from a
deeper one of a **later** request, or whose own page is lost. A request's own end does not count
against its anchor: the next turn often parts inside the reply, and then the anchor is all it has.
So the cache remembers which request took each checkpoint. It is judged when something is about to
be given up, not once as a checkpoint leaves the devices: when the deeper one or a page before it
is lost afterwards, the checkpoint is the deepest its conversation has and is written.

The places are the running conversations' first. A checkpoint the drive is spared that waits in RAM
gives its place to a new one when nothing goes for free (`Cache::give_up_for_a_place`),
also while its page is with the writer. When it kept the place, the
new one was not taken, and a next turn replayed 7562 rows (62 s on the 27B).

The memory is the running requests' first too. When one needs it and RAM's pages are all with the
writer, those it has not begun are taken back unwritten (`Cache::give_way`).

A drive that keeps up gets what it always got: the checkpoints it could be spared too, for a turn
asked again. What was not written and is still in RAM or on the devices when the engine ends is
written then, in the order of the next section.

The log says once when the drive falls behind. `/metrics` has the time the steps waited
(`ares_cache_ssd_behind_wait_nanoseconds_total`) and what was dropped for the drive
(`ares_cache_ssd_behind_pages_dropped_total`, `ares_cache_ssd_behind_checkpoints_dropped_total`).

Until #482 each checkpoint waited 250 ms of its own, also one that RAM only wrote ahead: it
found no buffer, was marked unwritten, and the next step waited for the same one again. With four
agents on the 27B (`tools/agent-load.py`) and a drive that wrote 60 to 100 MB/s, that was 42.6 of
205 s in 182 waits, up to seven in one step. A tail whose conversation had gone on was most of
what waited.

### What is written when

A text is worth writing once its sequence held 2048 settled cells (`SsdConfig::min_cells`).
Below that, the 27B computes the text again in about a second and a half, and the write would
be mostly its checkpoint, as large as the pages of several thousand cells. On a nearly full QLC
drive that also holds the model, a write can slow expert reads to a fifth or two fifths of the
drive's rate for up to a minute.

| What | When |
| --- | --- |
| A page | when it leaves RAM, or ahead of that when RAM is full, if its text is worth writing. Then all its pages are, from the first, and a written page makes the one before it worth writing, so a text on the drive is found from its start. |
| A far page (K and V beyond VRAM of a page only the cache holds) | late, between steps, if its text is worth writing: as many as the trim wants gone, in the order the index gives pages up, through the page floor's buffers, half the floor at a time (`Cache::write_far_ahead`, #331); it leaves the devices once the drive has it. After a running request had to take room (`Cache::give_way`), every one that is due, until a request runs without taking room. Where the pool has fewer than 16 free pages, those it gives up next, whichever conversation's. One that stays is written when the engine ends. |
| A checkpoint | when it leaves RAM, if its text is worth writing (deep enough, or a page of such a text: `Cache::text_worth`); and every checkpoint of such a text that the index gives up while the devices keep its pages (`Cache::index_state_out`) |
| A short text's checkpoint | waits unwritten in a spare buffer (`Ssd::parked`, one at a time, first to go when a buffer is wanted) and goes to the drive once a long enough prompt shares it (`Cache::probe`, `Cache::write_parked`). An agent's first turn is under 2048 cells and the index gives its anchor up between turns; the second turn makes the text long. |
| A tail with its end state (a prompt's anchor at the end of its last message, a request's end) | like a page: a page record under its tail hash, one deeper than the page it hangs under, and a state record beside it. Not a tail whose state has gone, nor one of a text shorter than the level's least. |
| A request's end state | not when the index gives it up: the next turn that keeps the reply resumes there while it is in its place |
| At an engine's end (clean stop, unload in router mode) | everything worth writing the drive lacks (of checkpoints those at page boundaries and tail ends deep enough, that no later request left behind: `Cache::stop_out`), what a next start needs first: below. |

- **The stop writes conversations whole** (`Cache::drain`, `cache/ssd/stop.rs`). The drive has two
  minutes for everything (`SsdConfig::stop_limit`); what the writer has not begun then is dropped,
  and the log says how many checkpoints that conversations go on from are there. The record the
  writer is at and the last sync come on top (2 s and 51 s in two runs on a busy QLC drive). The order is the same whether or not the drive
  kept up before:
  1. for each request, the newest first, its last anchor and then its end, unless a later turn
     replaced them, each after the pages before it;
  2. the other checkpoints that no later turn replaced (roots, those inside a prompt);
  3. the other pages;
  4. the checkpoints that later turns replaced (`Cache::spared`).

  A directory that is full gives up what was used longest ago, and that would be what the stop
  wrote first. So the stop plans only what the store can hold (`PageStore::capacity`) and tells it
  afterwards what matters most (`PageStore::used_in_order`), also for the next engine. A page in RAM
  that the drive has gives its buffer up for a page of the devices; a checkpoint it carries stays in
  its place until its turn.

  So a drive that is too slow for all of it costs a restart the replaced checkpoints first and the
  oldest conversations next. Until #482 every checkpoint went before the first page: at 70 MB/s
  about fifty of them took the two minutes, and the next start found nothing.
- **The devices go before the drive has everything, where RAM has room** (#29). `Cache::drain` puts
  the plan into the writer's queue, in its order. What lies in RAM costs nothing; a record of the
  devices needs a buffer of host memory and waits for one, as long as the stop has for the drive.
  Checkpoints get more plain buffers than the three the plan of the RAM counts while `--ram` (with a
  page to spare) and the machine's headroom leave room. When all of it is queued, the devices, the
  tier of experts and the pool go, and a thread of its own (`ssd/late.rs`) waits for the writer for
  the rest of the time and closes the store.
  - Where RAM has no room, the devices are held until the drive has made some, two minutes at most,
    as they always were until 0.1.1. Nothing is given up for an earlier end: what is stored is what
    0.1.1 stored. Checkpoints are the larger part: they lie in RAM already, but in places that go
    with the devices, and each is copied out through a buffer.
  - Measured: the 27B (IQ2_XXS) at `--ram 4G` with four prompts of 5,800 tokens, 2.1 GB to write at
    about 19 MB/s. The RTX 4070 was free 1.2 s after SIGTERM (109 s before), and the process ended
    after 105 s (110 s before). At `--ram 2G` it was held as before (112 s and 114 s). Qwen4-35B-A3B
    (IQ3_XXS) on both cards at `--ram 12G` with six such prompts, 1.3 GB to write on a shared drive:
    free after 0.9 to 2.2 s in three stops, and after 1.0, 1.5 and 19.5 s with the stop of 0.1.1. A
    restart found the same tokens in every pair of these stops.
  - `what_a_stop_stored_before_it_still_stores` (`cache/tests.rs`) compares it with the stop of 0.1.1
    on random caches, limits and drives, record by record.
- **Who waits for a late writer** (`LateWriters`). Its buffers stay page-locked, count under `--ram`
  and keep the devices' contexts open until they are written. Nothing cuts it.
  - Every load waits until all of them have ended, before anything is planned (`load_until`), and
    whoever opens its store. Once the server stops, the load ends instead.
  - The end of the process waits for all of them (`Models::shutdown`), and so does a restart in
    place, which gives all its unloads a minute.
  - Together they have the time of all their stops: one that begins while others write ends two
    minutes after their end, and they may use it too. So the drive has as long as when one engine had
    stopped after the other.
  - After that time a writer has a minute for its last record and sync. One that hangs for longer is
    not waited for. If its model is loaded again, the store is still locked and that engine runs
    without the level on SSD, as the log and `/metrics` say.
- **Writes give way to prompts.** The writer holds checkpoints back while a prompt waits or is
  computed (`Cache::hold_writes`, set by the conductor before every pump) and writes pages only;
  a checkpoint that must leave its place and finds every buffer with the writer releases them, and
  once checkpoints hold every buffer the writer writes the oldest (`WriteQueue`): a prompt that waits
  for a checkpoint from the drive needs a buffer to read it into. While the cache gives way to
  running requests (`Cache::give_way`) nothing waits: a checkpoint that finds no buffer is not
  written. Otherwise an agent's second turn
  wrote two checkpoints (236 MB) inside its prompt, which took up to a second longer on the RTX
  3060.
- **The last checkpoint stays at hand.** The buffer of the checkpoint written last keeps it until
  a buffer is wanted; a prompt that wants it takes it from there without a read (`Ssd::kept`), as
  it takes a parked one. The writer writes checkpoints in the order they left, so the one kept is
  the one that left last: a chat's next question resumes from the anchor written while the reply
  was computed.
- **Left-behind states stay reachable.** Later requests that left a checkpoint behind do not keep
  it from the drive: a turn a client asks again, edits or forks resumes there, not at the
  newest checkpoint. Checkpoints a turn asked again needs go to the drive only while the engine
  serves, so a stop does not wait for them.
- **A state without its page.** The store counts a state kept without its page as reached while
  the process that wrote it runs (the pages may be on its devices), and as reached by nothing
  once the store is opened again (`PageStore::victim`).
- **The last request's end.** Its state is saved with the record after its last step, which at
  the end never comes. So the engine runs one more record of the copies alone before the drain
  (`Conductor::copies_alone`; a device part computes nothing for a record without rows), and the
  next turn after a restart resumes after the reply. Without `--cache` that record does not run
  and a stop pays no round trip.
- A record the store has is not written again.

### A hit

`Cache::probe` asks the store for the pages after those the index and RAM have, and for a
checkpoint the index lost on a page or tail it still holds (`Cache::want_state`). The deepest
one at least a page deeper than where the prompt resumes from the index comes back alone, into
a place, and hangs on its page; the prompt waits for it as for a run. One that came back and
was lost again before a prompt found it is not read again by the next look. (The index gives
checkpoints up before their pages, so without this a conversation whose pages stayed on the
devices found nothing on the drive.)

1. **What is with the writer.** A prompt page that RAM has handed the writer is in neither level.
   The probe takes it back, and RAM brings it to the devices (`Cache::await_transit`); it is
   written when it leaves RAM again. A checkpoint on its way out comes back the same way, from
   the buffer it waits in (`Cache::await_states`), and its buffer goes to the writer again once it
   hangs in the index, or when that fails or the engine ends (`Cache::let_go`). Only for the
   record the writer has begun does the probe wait, within the step loop's budget. RAM often gives
   a conversation's checkpoint to the drive before its pages. So RAM brings its pages back up to a
   checkpoint that is on the drive or on its way there as well (`Cache::import_from_ram`), and the
   checkpoint then comes alone.
2. **Where the run ends.** With recurrent state, at its deepest checkpoint in the store; pages
   behind it would be replayed row by row, as slow as computing them. No checkpoint, nothing
   brought back.
3. **Tails.** The deepest state may be the end of a stored tail the prompt goes on from. The
   store lists the pages under each parent (`PageStore::children`); only a page with a child
   besides the text's next page is tried, every length of the prompt's cells after it in one
   pass (`ChainHash::extensions`). The run is then the pages before the tail and the tail, which
   enters the index as one with its state. A tail the index already holds is passed over; a
   prompt that finds a tail a run is bringing back waits for it.
4. **Announced.** The run is announced in the index under an owner of its own, so the prompt,
   and any other prompt that shares it, is held as for a page another sequence computes.
5. **Landing.** Readers bring pages and checkpoint into host memory; the conductor gives each
   page a pool page (cached pages nobody holds make room); the devices take the bytes; the pages
   enter the index in order, the last with the checkpoint in its place. The buffers stay in RAM
   as copies.
6. **Held until found.** The run holds its pages until the trim after the pump in which it
   ended (`Cache::release_landed`), so the prompt finds them at the next step. Otherwise the trim
   can take them first and the prompt waits for the same run again and again.
7. **No place.** When the checkpoint finds no place, what RAM holds goes for it, first-to-go
   first and without a write (`Cache::import_place`): the waiting prompt outranks texts that may
   come again. A checkpoint in RAM whose page is still with the writer goes too, after the others
   (`Cache::give_up_ram_checkpoint`): behind a slow drive two such held both places of the floor.
   And the tier of experts gives the room of the floor's places when it holds it
   (`Conductor::keep_the_floor`, [host-memory.md](host-memory.md)). Until 2026-12-24 a checkpoint
   that the drive had found no place in either case, and each turn replayed its whole text.
8. **Cut.** An unreadable record, a failed checksum, or no pool page or place ends the run. The
   next look does not ask the store for that run again (`Ssd::cut`); the prompt computes from
   what the cache has, and a later look tries again. Without this, a run that never found a
   place was read about 17 times a second while its prompt waited for ever.
9. **Asked eight times.** What came back can go again before the prompt starts: what comes for
   several prompts can be more than the cache holds, and a place may lie in a chunk that the allowance
   has no room for. The trim after a pump leaves what has just come back (`For::Trim`), and a prompt
   asks the drive again when it finds its own gone, also as it starts; but no more than eight times
   in all (`Cache::probe_for`), then it starts with what the devices have. Each look asked again
   before, for ever (#491).
10. **Pages for those that run.** A run gives its pages of the pool up when a running request finds
    no other (`Cache::runs_give_way`), and is cut. Without this the running request was ended with
    `length` in the middle of its reply, as one that fills the pool alone (#491).

### Forms

With `q7` to `q4`, and always for the MTP block, a page is an exact entry while it is the first
tile or among the newest cells, and converted later ([sequence-state.md](sequence-state.md)).

- A page goes to RAM, and then to the store, in the form it has when it leaves the devices,
  with a tag. The pages a request leaves behind its end are exact.
- A page that comes back exact takes an exact slot when it is the first tile or at the end of
  the run, and is converted on the way in otherwise, as the window of a sequence that went on
  would have converted it.
- A tail comes back as the partly used page it is: it keeps its exact slot until freed and is
  never converted for room (a prompt that continues it copies its leading cells, which only an
  exact entry holds).

### The fingerprint

It covers everything besides the tokens that changes the stored bytes:

- the model's files (size, first 64 KiB, and 16 samples of 4 KiB spread over each);
- the formats of K and of V; the draft block and its formats when the model drafts; the
  recurrent state's format;
- how products round (exact products, a test tool, are another store);
- the bytes of a page and of a checkpoint on each device. A model with sliding layers whose rings
  follow the rows of a step (Muse Glimmer: 52 MiB with 512 rows, 62 with 1024) has a store for each
  width, so a start that finds less free VRAM and takes narrower steps misses what the other kept;
  `--ubatch-size` fixes the width;
- the page size, and which heads of every block each device holds (bytes are stored per
  device, so another split or other shares are another store). So that a restart finds the store
  of the load before, a dense model split over several cards keeps the shares it measured in a
  `<model>-<hash>.split` file in the cache directory, named for the key (the model, the cards,
  the backend and the options the shares depend on), and takes them again while they fit the
  memory and hold the context wanted about as well as shares chosen now (#626);
- the LoRA configuration a request applies, when the model was loaded with adapters: each
  adapter's file fingerprint and the scale of every adapter (`ares_runtime::lora::lora_key`,
  where `0.0` and `-0.0` are the same scale), which extends the chain's root, so different
  adapters or scales never share cached pages or checkpoints. A first page whose parent is a
  LoRA configuration's chain root is a start like the model's root when it comes back from RAM
  or the drive.

Page names start from the fingerprint, not the model's id, so a renamed model keeps its store.
State of another fingerprint is never read; it counts against the size limit and goes first.

### The size limit

`--cache-size` (32 GiB by default) covers the stores of all fingerprints in the directory. A folder
that is no store (not named by a fingerprint, or without a lock file) is the user's: it is neither
counted nor removed. Past the limit, in this order:

1. stores of other fingerprints that no process has open, each with its lock file last, so that the
   next open still counts and removes one whose removal stopped half way;
2. segments none of whose records a prompt can still reach (a page is reachable while every
   page before it in its chain is stored, a checkpoint while its page is);
3. the segment used least recently. The order of use survives a restart in the files'
   modification times.

Several models loaded at once each keep within the limit.

### What it costs the drive

- Bytes written: `ares_cache_ssd_written_bytes_total`, `ares_cache_ssd_written_bytes_day` (the
  last 24 hours, by the hour, of the directory: see below), and a log line for the hours that
  ended with something written (this load's bytes in them, the directory's day, since the
  start). It comes at the next pump after the hour, so after a quiet spell one line covers every
  hour since the last (`ssd/day.rs`, `WrittenDay::ended`).
- The day is the drive's, not one load's: every level on a directory adds what it wrote to the
  file `written-hours` in it (a line `<hour since the epoch> <bytes>` for each hour of the last
  day) and reads the others' bytes, under a lock on the file, once a minute and as it opens and
  closes. An unload and load, a restart and two models on one directory share one day; a level
  sees the others' writes up to a minute late. A file that cannot be read or written leaves
  each load its own count.
- `--cache-write-budget <SIZE>` (`SsdConfig::write_budget`): the most a day may take. Once the
  directory's last 24 hours hold that much, a record handed to the writer comes back unwritten
  (`ares_cache_ssd_writes_over_budget_total`, not a write error): a RAM page stays in RAM as one
  not worth writing, a checkpoint's buffer goes back, a far page is not due on the drive and goes
  when it must. What is on its way to the writer when the budget runs out is written (at most
  half the page floor and the checkpoint buffers). Reads go on. The log says when the budget is
  spent and when it is free again.

### Failure

The level is a cache and never reaches a request:

- a record that cannot be written is dropped and counted;
- a full drive gives up old segments and the write is tried once more;
- a vanished directory is made again (what was written between its loss and the next sync is
  lost);
- a damaged or missing file costs the runs that needed it.

### RAM and the drive

The SSD level lies below the RAM level, which follows what the machine has
([host-memory.md](host-memory.md)).

- **A floor kept whatever the machine has.** With `--cache`: three checkpoint places
  (`floor_places`) and 16 pages (`PinnedRam::want_cache`), as the staging of the experts is the
  floor of their tier. The machine is not given it and an expert tier cannot take it. On a
  machine with no room for the cache, a prompt still resumes from SSD (its checkpoint lands in a
  floor place, its pages pass through the floor), and what leaves the devices still reaches the
  drive at the drive's pace. Without `--cache` the floor is places alone, for a model
  with recurrent state: one for each request that can run at once and two more, so that agents that
  take turns each find where their conversation goes on (#501). With `--cache` three are
  kept: a checkpoint that went comes back from the drive, and the third place is for the one that does,
  so that prompts that wait at the same time do not push out each other's. More spared next to no rows
  in [the measurement](../experiments/several-agents.md); their times were not compared on a quiet
  machine.
- **What the floor's places hold.** The checkpoints that are likely to spare the next requests the
  most rows ([sequence-state.md](sequence-state.md#which-go-first)): as a rule the anchor of the
  conversation used last, and the checkpoint its request resumed from (`Cache::restore` notes it with
  its request; a checkpoint of another request ends that) or the state at the end of a long reply, and
  the anchors of the other conversations of the last requests. At
  the floor the cache takes no more than its places, even where another chunk has room for more
  (`Cache::policy_now`). So a conversation resumes
  from its last prompt's end, and a second follow-up of the same history resumes from where the
  first began. With one place, every later follow-up replayed the whole history (71 to 85 s
  after 121 316 tokens on the 35B; host test
  `follow_ups_of_one_history_resume_near_its_end_at_the_floor_of_places`). With two, two agents that
  took turns took each other's.
- **Places count as the devices lock them.** Where places share a 32 MiB chunk (a place of
  16 MiB or less on a device part, such as the 0.8B over two cards), the floor's places lie in a
  chunk of their own, so the floor locks them and no more (#237: with place 0 alone, the
  second place locked a chunk of up to three). The far pages of a history leave at the floor
  through the page floor's buffers, written ahead ([host-memory.md](host-memory.md), #331),
  not through the other places of that chunk. The cache's floor (`Cache::with_ram`) and the
  server's plan and refusal of a limit (`PrefixCache::floor_bytes`) count the same.
- **A checkpoint leaves its place before the place is called unused.** The trim copies what it
  gives up out of the places first; a place whose copy has not run keeps its memory. A device
  part asked to read a checkpoint out of a place whose memory went back fails that transfer
  instead of locking new memory (`PlaceChunks::held`).
- **A save that has not run has nothing to write.** A checkpoint given up before the record with
  its save was written (memory ran short between steps, or a checkpoint from the drive needed
  the place) loses that save, and the SSD level forgets it too. The next checkpoint of the
  sequence or the next turn is the one a later prompt resumes from.
- **Nothing is silent.** Counted: checkpoints that went from RAM
  (`ares_checkpoints_dropped_total`), checkpoints due on the drive and not written
  (`ares_cache_ssd_checkpoints_skipped_total`; of them those the drive was too slow for:
  `ares_cache_ssd_behind_checkpoints_dropped_total`), and pages worth keeping that went unwritten
  (`ares_cache_ram_pages_dropped_total`).
- **Checkpoint buffers in transit** (three at most; 471 MB with the 27B, 3 x 157 MB) are ordinary
  memory outside the page-locked books. The server counts their maximum against `--ram` beside
  the books: a limit below what the engine needs with them and the floor is refused, and the
  log's plan line names them and the floor. The machine watch sees them as the process's own
  memory, not as another program that grows.

<details><summary>Measured before the RAM level existed (2026-11-15)</summary>

Pages were then written as computed, through buffers of ordinary memory. Qwen3.8-27B Q4_K_S on
the RTX 4070 and RTX 3060, tensor split 0.625 / 0.375, two sequences, MTP on. A first prompt of
29 322 tokens (1900 lines and a question), a second turn that adds the reply and a question
(29 354 tokens); `/v1/completions`, most probable token, time to first token. The store lay on
the zstd-compressed btrfs NVMe volume the model is read from, with other work running: `dd`
(direct I/O, 4 MiB blocks) wrote 1.0 to 1.2 GB/s and read 1.9 GB/s when the drive was free, and
read 160 to 730 MB/s when it was not.

| First token after | K and V in `q8` | K and V in `q5` |
| --- | --- | --- |
| Computed (nothing cached) | 30.39 s (load 11); without `--cache` 30.73 s (load 17) | 34.77 s (load 19) |
| Second turn, from the devices | 0.150 s (load 11); without `--cache` 0.144 s | 0.191 s (load 19) |
| Second turn after the pool gave up 92 of its 229 pages and their checkpoint | 0.59 s (load 23) | not measured: the `q5` pool held the conversation |
| Second turn in a new process, all 229 pages and the checkpoint from SSD | 1.15 s (load 17); 2.1 to 3.0 s in four more runs (load 12 to 40, drive busy) | 2.90 s (load 18, drive busy) |

- The replies were the same in every row.
- Sizes: a 128-cell page is 4.62 MB with `q8` (36.1 MB per 1000 tokens) and 3.17 MB on average
  with `q5` (24.8 MB per 1000 tokens; pages behind a request's end and the first page are
  exact). A checkpoint is 157 MB, one per turn whose prompt ends on a new page.
- The first `q8` turn wrote 229 pages and a checkpoint, 1.21 GB, in 1.28 s of writer time
  (0.95 GB/s). Over a whole run the writer needed 44 s for 3.9 GB, as a sync took seconds
  whenever other work wrote to the volume.
- The step loop did not wait for the writer: reading the prompt took as long with the store as
  without, 0.30 s (1.0 %) of it in transfers. A 2970-token prompt that then writes 600 tokens
  (27 pages and a checkpoint) took 5.27 s with the store and 5.01 s without (eight runs each,
  loads 14 to 21); transfers were 0.06 to 0.32 s, and tokens came at 218/s against 233. A page
  costs a 3 to 5 ms transfer and a checkpoint 30 to 60 ms, each once: about one percent of a
  long generation.
- In the 1.15 s run the four readers read 1.21 GB in 0.89 s each (1.36 GB/s together against
  `dd`'s 1.9), the devices took the bytes in 0.25 s, and the rest is the 42 rows after the
  checkpoint. With the drive busy a reader needed 1.0 to 2.5 s. At load 33 to 40 the copies to
  the devices from ordinary memory took 0.9 to 1.5 s instead of 0.25 s, which page-locked
  buffers avoid.

</details>

### Across loads

The state that comes back is bit for bit the state that was written, so a resume from SSD in
the same load equals a resume from the devices with the same checkpoint. A later load may
choose other kernel layouts (measured at load) that round differently: the reply after a
restart continues the stored state, which is not bit for bit what the new load would compute
for the prefix. The test texts, which copy from their prompts, are the same.

## Tests

A randomised test drives sequences through appends, rollbacks, forks, cache hits and evictions
against a simulated device. After every operation it checks that each sequence reads exactly
the state its own tokens produce, that nothing is written into a shared page, and that no page
leaks.

### Made-up histories

`crates/runtime/tests/cache/histories.rs` plays made-up histories of conversations against the cache
on the testing executor, each from a seed: 1 to 4 slots, the floor of checkpoint places, more room or
room that shrinks and grows, no level below the devices, RAM, a fast drive or a slow one, a pool for
all slots or for little more than one, with K and V in RAM or not. Conversations take turns or run
side by side, send replies back whole, trimmed or changed, ask with another last message, share a
system prompt, cancel, and the engine starts anew over its drive. Each history is played on both ways
of reading a prompt (wide steps that save inside their rows, steps cut at the checkpoints), and every
request must end, say what an engine without a cache says, and replay no more than it matched.

A fixed set of seeds is in the suite, among them those that found something. What 12 000 seeds
replayed against main is in
[`host-memory.md`](../experiments/host-memory.md#which-checkpoints-the-prompt-cache-keeps-made-up-histories-2026-12-23-491).
More, with a line for each history that says what it replayed,
computed and read from the drive, to compare two builds of the cache:

```sh
ARES_TEST_HISTORIES=0..4000 cargo test -p ares-runtime --test cache histories -- --nocapture
```

Two to six agents side by side beside a tier of experts that wants all the RAM are histories of their
own (`ARES_TEST_AGENTS=0..400`, test
`agents_beside_a_tier_of_experts_end_with_the_tokens_of_an_engine_without_a_cache`): most go on, some
begin anew, ask again or go away. The test keeps account of the rows they replay and compute and of the
experts they displace, by prices in the proportions of Flash-Next, so a build of the cache has one
number to compare: the seconds the prompts and the experts read took
([the measurement](../experiments/several-agents.md)).
