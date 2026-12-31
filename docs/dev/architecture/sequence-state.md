# Sequence state

A page holds the state of a fixed number of consecutive positions for every part of the model
that keeps state per position, on every device. Devices keep one array per part, indexed by
page number. The prompt cache's levels in RAM and on SSD are in
[prompt-cache.md](prompt-cache.md).

| Piece | Crate, type | What it does |
| --- | --- | --- |
| Pool | `ares-state`, `PagePool` | fixed capacity from the VRAM ledger, reference counts |
| Page table | `Sequence` | `append` returns at most one `CopyOnWrite`, when the sequence is about to write a page others read; `truncate` removes rejected drafts; `fork` and `fork_prefix` share pages, so several continuations of one prompt cost only their own tails |
| Prefix index | `PrefixIndex` | names every full page by a chain hash of the context and all tokens to its end; the key of the RAM and SSD levels too |
| Checkpoints | `CheckpointPolicy` | where copies of recurrent state are kept and which go |
| Admission | `ares_sched::Admission` | what a step may claim |
| Layout | `PageLayout` | bytes per page per device, from which the pool's capacity follows |

## The prefix index

A new prompt walks its pages from the start and takes the cached ones. This one mechanism
replaces per-slot prompt caches, slot similarity matching and a separate conversation cache.

- **Pages enter when they fill**, not when the sequence ends (`publish`, from the commit with
  the number of settled cells), so two requests with the same prompt at once share from the
  first full page.
- **A sequence keeps its own page.** If it finds its page cached already (an earlier request
  generated the same text), it goes on from what it computed: the cached page holds the same
  text, maybe in other bits (rounded in steps of other shapes, or converted where its own is
  still exact). Otherwise a request's greedy text would depend on what the cache had seen.
  When nobody else reads the cached copy, the index takes the sequence's page in its place;
  else the sequence holds both until it ends, so the chain it goes on from stays indexed.
- **That costs VRAM.** One pool page more per full page of generated text a running sequence
  shares with a page another sequence reads, while it runs; the cached copy stays pinned until
  the holder ends. n identical greedy requests at once hold n copies of their shared reply
  pages, and admission cannot grant those pages until the holders end. A page is 128 cells of
  K and V of every attention layer: on the 27B at `--kv q5` in the production split about
  1.0 MiB on the RTX 4070 and 1.9 MiB on the RTX 3060.
- **Announcements.** A sequence announces the pages its prompt will fill. A second prompt whose
  first missing page is announced is held back until the page is published or the announcement
  withdrawn, instead of computing the same rows beside the first. Only running sequences
  announce, so two prompts cannot wait for each other.
- **Tails.** The partly used last page of a sequence is published under the hash of the page
  before it, with its tokens; at most 8 per page (`MAX_TAILS`), least recently used first. A
  prompt that continues a tail starts at the real end of the cached text and copies the tail's
  page before its first write, as the page table does for any shared partly used page.
  - A prompt may take any leading part of a tail, so a tail holds only cells whose stored form
    depends on no later cell: any row of `f16` and `q8`, exact cells only with `q7` to `q4`.
  - There a page is one tile, converted only when full and out of the newest window, so a
    partly used last page is always exact and is published at the commit that ends in it.
  - A converted full page cannot serve a part of itself: its rows hang on the tile's mean.
- **The last token of a prompt is always computed**, since its logits are needed: the prompt
  is looked up without it.
- **Eviction** takes pages nobody holds from the ends of chains: a lower priority class before
  a higher one whatever their age, and within a class the least recently used. `evictable`
  counts what can go.

## Checkpoints

State not addressable by position (recurrent layers) resumes only where a copy was kept, and
a copy is large, so `CheckpointPolicy` decides where copies go and which are dropped
(`crates/state/src/checkpoint.rs`). The conductor keeps them as places within a byte budget
(`RuntimeConfig::cache_ram`, shared with the pages in RAM); the copies are the device part's.
The state is `f32`: 150 MiB for Qwen3.8-27B over both cards (94 and 56 MiB at shares of
0.625 / 0.375), plus 20 KiB for the MTP block's carry.

### Where

Only at page boundaries and at the end of a tail. A prompt of a conversation names where its
parts end (`Boundary`), read off the chat template
([below](#where-the-parts-of-a-conversation-end)). A later prompt that changes the conversation
after such a place (an edited message, an older tool result cut, a new conversation with the
same system prompt) shares everything before it.

| Kind | Where | Spacing (`CheckpointPolicy`) |
| --- | --- | --- |
| Roots | the page boundary at or before the end of the tool list and of the system prompt (the fork's `--checkpoint-root`) | always |
| Message boundaries | the page boundary at or before each | at least 1024 cells after the last checkpoint (`BOUNDARY_INTERVAL`), else short messages would copy the state at every page |
| Inside a prompt | | at least 8192 cells apart (`PROMPT_INTERVAL`; the fork's spacing, ExLlamaV3 uses 32 768) |
| While generating | | at least 2048 cells (`GENERATION_INTERVAL`), counted from the last checkpoint on the sequence's own path |
| The anchor | the last page boundary at least one row before the prompt's end, where the next turn resumes | always |
| A request's end | its live state becomes the checkpoint of its tail | always |

**The exact anchor.** Where the step that reaches the anchor's boundary is cut there anyway and
also reaches the end of the prompt's last message, the anchor is that end instead (one cell
before the prompt's end for a prompt without messages), on a tail of the cells after the
boundary that the commit publishes. The sequence writes on in a copy of the page, so the tail
is off its path and the spacing counts on from the boundary.

- It only replaces a cut at the boundary, so it costs no step: a prompt shorter than a page, a
  step that ends at the boundary anyway, and a turn that resumed past it are not cut for it. A
  model that saves inside its steps (Flash-Next reading a prompt layer by layer) keeps the
  boundary.
- The same prompt again computes only what the template writes after its last message.
- Such tails go to the drive with their states ([prompt-cache.md](prompt-cache.md)). A lookup
  that passes a page which goes on from a tail with a state (`PrefixMatch::inside`) resumes from
  that state when it is the deepest; a tail shared whole with a state beats a longer one shared
  in part.

**Steps end at checkpoints.** The commit takes a checkpoint when it crosses one of these
positions, and a step ends there. A step cut short costs a pass over the weights (on Flash-Next
over its experts). So a prompt step that ends on a page boundary at most a piece of prompt
(`Model::prompt_rows`) before a due message boundary takes that boundary's checkpoint where it
ends (`boundary_reach`). A prompt read from its start in whole-page pieces is never cut for a
message boundary; its checkpoints lie up to a piece before them and at least a piece apart
(for the 27B's 256-row pieces the 1024 cells decide; Flash-Next's pieces are larger).

Two kinds of model take a checkpoint at a page boundary inside a step and are not cut there
(`Model::saves_inside_steps`): one that reads a prompt layer by layer, in its wide steps, and one
whose sequences keep nothing but [sliding-window rings](#sliding-window-rings) (Muse Glimmer), in
every step (`Model::saves_inside_every_step`).

### What a prompt replays

K and V come from every cached page and from a tail, however far the last checkpoint is behind
them. The rows between that checkpoint and the end of the cached cells run again to rebuild the
recurrent state; they read K and V and write none. That keeps the pages shared and saves the
writes (and the low-bit formats' scale search), not the rows' time. `Resume` names the
checkpoint, the replayed rows and the computed rows.

### Which go first

When the byte budget is full, the checkpoint goes that is likely to spare the next requests the
fewest rows (below). Among equals, and in the RAM level, go first (`PrefixIndex::checkpoint_ranks`):

1. **Aged before fresh.** A checkpoint on one branch of the text is aged when a later request
   has checkpoints below it (TokenSpeed), or when three or more lie below it: a conversation
   keeps its newest three (as the fork does for a cached prompt), so a long prompt with many
   message boundaries does not push other conversations' newest checkpoints out. A checkpoint
   where texts branch is never aged. The checkpoints one request publishes count as one step,
   so its anchor is as fresh as its end.
2. **Roots last.** They never age and go after every other checkpoint: every new conversation
   of an agent starts there.
3. **Least distance** to the next checkpoint toward the start of the text, which is the rows a
   resume replays more without it (the fork's `--checkpoint-spread`: the kept ones thin out
   evenly).
4. **Least recently used.**

A checkpoint goes without its K/V page; a page evicted from the end of a chain takes its
checkpoint along.

**What a checkpoint is worth** (`crates/runtime/src/cache/anchors.rs`, `Cache::next_to_go`). The
ranking alone gives an anchor up first: it lies closest after another checkpoint. So the cache
remembers the conversations of the last eight requests (or as many as there are slots), and of each
its anchor, from the request's start on: until it is taken, and where the prompt goes on for less than
a page, that is the checkpoint the request resumed from; when it has gone, the checkpoint before it, or else
the last one of the reply.
What goes is the checkpoint with the least of

> rows a prompt replays more without it × length of the text up to it × share ÷ (1 + n)²

where n is the number of requests that have started since it was used. The length counts because a long
conversation comes back, and a short text is often one question and nothing after. The shares:

| Checkpoint | Share | Who resumes there |
| --- | ---: | --- |
| the last one after a conversation's anchor, of the reply or at its end | 16 | the next turn of an agent, which sends the reply back whole |
| a conversation's anchor | 8 | a turn whose reply comes back in other words, the same prompt again |
| the anchor against the state at its own request's end, while the checkpoint that request resumed from is there | 4 | the same: from the older one it replays the rows of one turn |
| a root | 32 | a new conversation of the agent; the text up to a root is short |
| the one the newest request resumed from | 4 more, never divided | another request that forks from the same history (#198) |
| of a request that resumed from nothing, the last one at or before the start of its last message | 1 | the same text with another last message |
| any other | 1 | |
| any other of the newest conversation, and one that later checkpoints have passed | 1/16 | an earlier turn |

- The newest conversation's first three rows are not divided by (1 + n)².
- Of the plain checkpoints of the newest prompt (its last row in the table) the one goes whose loss
  costs a prompt that parts anywhere from this one the fewest rows: those from the checkpoint before
  it, times those up to the next one or to the prompt's end (`Cache::spread`, #483). So they stay
  spread over the prompt, and one that comes in is taken only where it spreads them better. Until then
  the last ones stayed. A wide step takes all its places before it runs, so only its last checkpoint
  before the prompt's last message counts as that one; the others are plain.
- For a message longer than the spacing of checkpoints (a document with a question at its end) and for
  a plain text, "before the last message" is the last checkpoint at least
  `checkpoint_boundary_interval` before the prompt's end.
- An anchor that comes in is always taken, of several in one step the first. Any other that is worth less than each one there is not.
- Where a waiting request is to resume, and what has just come back from the drive for one, outlasts
  all others.
- With `--cache`, one that the drive has, or gets as it goes, counts for a page of rows at most. The
  state at a request's end and those of a short text are not written and count in full. Every
  checkpoint that comes in is taken: one that is not never reaches the drive.

What that comes to where the cache is at its floor and without `--cache`:

- A turn that sends the reply back whole replays nothing in most cases, and the reply at most. One
  that sends it back in other words replays the rows of the turn before at most. Another question at
  the end of the same text replays the rows since the checkpoint before its last message.
- Conversations asked at the same time keep an anchor each, as far as the places go.
- Short requests beside a long conversation (a title, a summary, several at once) do not cost it its
  place while they are much shorter than it. Until review 2 of #491 the anchors of running requests outlasted all others, and two such
  requests between the turns made every turn replay the whole conversation. A long conversation that
  never comes back makes way for a short one after a few turns.
- Of conversations that take turns, as many go on from their anchors as there are places left; the
  others replay all of their text. So the floor has a place for each request that can run at once and
  two more, or three with `--cache`. Their K and V beyond VRAM stay as long as they spare more than the
  experts they displace ([host-memory.md](host-memory.md)).

The shares are chosen by hand and checked with made-up histories
([prompt-cache.md](prompt-cache.md#made-up-histories)): half or twice of one moves rows between the
kinds of history and changes their sum by a few percent.

Until #491 the cache gave up by the ranking alone, and only one place besides the roots was guarded.
With two, a request's end state took the anchor's place and left an older checkpoint of the same
prompt: the same text with another question replayed 73 344 rows (170 s) of a prompt of 327 408 tokens
on Flash-Next. And where the cache had room for more places until the K and V of the prompt took it, its
two checkpoints lay in places that hold 9 984 bytes more than the floor's: every trim gave one up and
kept the end state, and a prompt of 100 778 tokens was replayed whole (151 s to the first token, 1.5 s
since).

**A long replay.** Replayed rows are read in the same passes as a prompt read anew, with the
checkpoints they pass saved inside. A request that replays 1024 rows or more says so in the log
(`request_replays`): the rows, where it resumed, and what became of the nearer checkpoint
(`ares_api::LostState`).

**The anchor and the end state.** With room for one checkpoint besides the roots, a request's end
state takes the place of its own anchor only where it spares more than half as many rows (a quarter
where the checkpoint the request resumed from is there). The next turn
often parts from the cache inside the reply: Claude Code sends an Edit call back with a
`"replace_all": false` the model never wrote, Qwen's templates drop an answer's thinking once a new
question follows, a client asks the same prompt again. From the end state such a turn would replay
every row after the roots; from the anchor, only the reply's.

With `--cache`, the anchor at a page boundary goes to the drive ahead once its copy has run,
staying in its place (`Cache::write_anchor_ahead`), and the end state takes the place: the anchor then
comes back alone for a turn that parts inside the reply (`Cache::want_state`), and a turn that sends
the reply back whole, as an agent's does after a tool call, resumes at the end. The end state is not
written when the index gives it up (`Cache::index_state_out`): the next turn has passed it or parted
before it by then.

A root keeps its mark when its page goes to RAM and comes back. It is written to the drive when
it leaves RAM (if its text is worth writing) or the index (whatever its text), and comes back
from the drive as a plain checkpoint.

### Where the parts of a conversation end

`ares-model`, `chat.rs` (`Model::encode_with_boundaries`). The engine renders the template, so
it renders a conversation a second time with a mark (a private-use character and the message's
number) before and after the text of every non-empty message, inside the white space at either
end, which templates trim.

- The places of the marks in the text without them are the boundaries. They count only when
  that text is the prompt to the byte: a template that reads a message's text other than by
  writing it (an emptiness test, a split) renders something else with the marks, and such a
  prompt has no boundaries.
- A mark the template writes twice is left out.
- A byte place becomes a token place through the token pieces' lengths; a place inside a token
  counts where the token starts.
- The roots are the start and end of the system prompt and the start of the first message after
  it. Qwen3.5's and Qwen3.8's templates write the tools before the system prompt, so its start is
  the end of the tool list; a template that writes them after it ends them at the first message.
- On the three model files' templates (a conversation with tools, a call with reasoning, its
  result, an answer): two boundaries per message, three roots. Plain text (`/completion`) has
  none.

<details><summary>Measured on the Messages route (2026-11-22)</summary>

Qwen3.8-27B Q4_K_S, two cards, `--ram 8G`, load 4 to 11; "before" is the build without
boundaries, runs A, B, A, B.

| Case | Before | After |
| --- | --- | --- |
| A second and third conversation with the same 12 000-token system prompt and 12 tools (about 3000 tokens), other tasks | 20.3 to 20.6 s to first token (18 304 rows replayed: the first conversation's checkpoints lie after its task) | 2.54 to 2.63 s (nothing replayed) |
| The cold first prompt, 19 903 tokens | 20.59, 20.61 s | 20.77, 20.88 s (five saves against two) |
| Five turns of about 300-token messages, first message edited | 8064 rows replayed (9.13 s) | none (2.33 s) |
| The same, second message (the first answer) edited | the first turn's anchor (2.3 s) | the same |
| Claude Code's next turn with another `cch` stamp | | 8950 of 8970 tokens cached (0.18 s) |

Flash-Next at `--ram 8G` with `--cache` then had one checkpoint place: the root went to the
drive, but a prompt asked the drive only for pages the index lacked, so the second conversation
replayed 18 304 rows (221 s against 166 s cold). Since then, checkpoints the index gives up
come back from the drive (`Cache::want_state`, [prompt-cache.md](prompt-cache.md#a-hit)) and
the floor kept two places (#77). With Claude Code's
rewritten Edit call sent back (Flash-Next without `--cache`, load 16 to 22), keeping the anchor
over the end state cut the next turns' replay from 8146 and 8255 rows (136 and 64 s) to 82 and
63 (12.2 and 10.6 s).

</details>

## Admission

`ares_sched::Admission` reserves nothing for a request's longest possible length; pages are
claimed per step.

- A reservation covers the rest of the running prompts and the output they are expected to
  produce: `min(tokens left, 4096)` times a ratio that every finished request moves toward the
  share of its allowance it used and that a shortage raises.
- A new request is charged for its prompt's pages after the prefix match plus its clipped
  allowance in full, and waits when that does not fit. Nothing is refused for load; a request
  alone always starts.
- Waiting requests are tried with the fewest uncached rows first. Each start of a later one of
  its own priority, and of any one of a worse priority, passes a waiting request over, whatever it
  waits for (a place, pages, a page another one computes); after 32 of them
  (`AdmissionConfig::starvation_starts`) it goes first and holds the others back until it is in.
  A request put back in line because a neighbour computes its page did not start: it keeps its
  place and its count, and what it added to the others' counts is taken back.
- A step's claims are settled against a copy of the counters: cached pages are evicted first,
  draft rows are cut before anyone gives way, then the sequence with the fewest generated
  tokens is spilled; victims that turn out not to be needed stay.
- All of this holds within one priority. The line is taken by priority first, a shortage spills
  the worst priority first, and a request that does not fit makes running ones of a worse
  priority give way ("Priorities of requests" in [server.md](server.md)).

The object decides and reports; the conductor carries it out.

## In the conductor

`crates/runtime/src/conductor/` and `cache/`, for a model that takes part
(`Model::prefix_cache`):

- **Lookup.** A request is looked up when it arrives and again when it starts. It shares the
  cached pages and a tail, restores the state from the last checkpoint on its path, replays the
  rows from there to the end of the cached cells (a segment with the replay flag) and computes
  the rest. A prompt whose first missing page a running sequence has announced is put back in
  line until the page is published or the announcement withdrawn; one that arrives in the same
  pass as the sequence computing the page is held after it started.
- **Commit.** A page enters the index at the commit that fills it. A prefill step ends at the
  next position where the policy wants a checkpoint, and so does a generating sequence's window
  (its drafts are cut), so the state is exactly there when the save is queued; the save runs
  with the next record. Replayed rows and rows that write are separate steps.
- **End.** When a request ends, is cancelled or gives way, its partly used last page is
  published as a tail and its live state becomes that tail's checkpoint (or the last full
  page's, on a page boundary). Tails are not published while a request runs: the index's
  reference would make it copy its last page at every step. A request that gave way comes back
  as a prefix hit.
- **Room.** When a step's claims need room, cached pages go from the ends of chains after the
  starting requests have taken what they share; checkpoints go when their budget is full and
  with their page.
- **A checkpoint in use stays.** One that goes while the next record's restore reads it keeps
  its place until that record has run, and a save into it waiting for the same record stays:
  the record saves before it restores, so the restore gets the state the checkpoint was taken
  of. This matters when an agent's next turn restores the previous turn's end state, saved with
  the same record, and that turn is read in one wide step whose inner saves take the places
  first. Tests: `tests/cache/prefix.rs`
  `a_turn_that_restores_an_end_state_still_saved_with_its_record_gets_that_state`; on the GPU
  `qwen4exp_runtime`'s
  `a_turn_read_layer_by_layer_from_an_end_state_saved_with_its_record_answers_as_the_reference`.
- **Reported** per request: prompt tokens from the cache (`Usage::cached_prompt_tokens`) and
  the rows replayed and computed (`Snapshot::requests`); the counters add them up.
- **The host executor** plays a device as an oracle: it keeps every page's cells and every
  slot's state as hashes of all tokens in order, and a row that reads a wrong one picks another
  token.

## On the devices

The shared slot block `crates/model/src/blocks/slots.rs`; `qwen35` in
`crates/model/src/dense/part/resume.rs`, `qwen4exp` in `crates/model/src/mixture/resume.rs`
([flash-next.md](flash-next.md)). They run in the order the record's documentation gives: the
commit of the step before, the saves, the page copies, the restores, the rows.

| Operation | What it is |
| --- | --- |
| A checkpoint | a device part's slot of the recurrent state (convolution windows and delta-rule matrices) and, on the device with the MTP block, one row of its carry. It lies in **page-locked host memory**, not VRAM: a save is a copy from the device, a restore a copy to it, queued on the step's stream so the stream orders them against the kernels. Places are locked in chunks of at least 32 MiB on first use, within the engine's RAM limit ([host-memory.md](host-memory.md)). |
| A page copy | the whole entry of the page, for every attention block and the MTP block's own array (an entry's cells lie in planes per head; cells past the sequence's end are written before they are read) |
| A replay | a prompt step whose rows append nothing: the K/V append of every attention block and of the MTP block's follow runs per run of writing rows, and replay rows are left out. All else runs as for a prompt, which advances the recurrent state and leaves the carry at the last row. |
| The MTP block's state | its carry (the last row's final hidden state: a segment's first row reads it for the block's keys and values, and the next draft chain starts from it) and its keys and values in the pool's pages (one more array of entries), written by the follow of every row. Both are in a checkpoint and a page copy, and a replay must not write the cells. |

**Cost.** A save or restore on the 27B takes about 4 ms on the RTX 4070 (93.5 MiB) and 18 ms on
the RTX 3060 (56.1 MiB, PCIe 3.0 x4); a page copy 0.03 to 0.05 ms. The cards work in step, so a
step with a save or restore is the 3060's 18 ms longer, once per checkpoint. Against the seconds
a cold start costs this does not matter, so no VRAM staging area (which would let the copies
overlap the step) is built. A place's first use waits for its lock on the conductor's thread
before the step: 21 to 22.5 ms for 93.5 MiB, 11.8 ms for 56.1 MiB, once per place.

<details><summary>Measured with <code>qwen35_run --conversation</code> (2026-11-11)</summary>

The second turn of a conversation whose history has the given number of tokens (thinking off);
a conversation of the same size the engine never saw is the cold control. Qwen3.8-27B, tensor
split 0.625 / 0.375, 150 MiB of checkpoint over both cards.

| History | Second-turn prompt | Cold, first token | From the cache, first token | Cached / replayed / computed rows |
| --- | --- | --- | --- | --- |
| 8k | 8278 tokens | 7070 and 7042 ms (1167 tokens/s) | 138 and 111 ms | 8255 / 0 / 23 |
| 24k | 24 662 tokens | 25 239 and 25 258 ms (975 tokens/s) | 150 and 122 ms | 24 639 / 0 / 23 |

- The first turn's end checkpoint is exactly where the second turn starts, so nothing is
  replayed.
- Save 3.7 ms on the RTX 4070 (25 GB/s), 17.6 to 17.9 ms on the RTX 3060 (3.2 GB/s); restore 3.9
  and 17.7 ms. The first two places of a run cost 52 and 49 ms of lock wait. RAM locked: 748 MiB
  after the first conversation (5 places), 1048 MiB after the second (7).
- The 0.8B on each card alone (8274 prompt tokens, 8220 cached, 28 replayed, 54 computed): RTX
  4070 cold 361 and 357 ms, cached 21 and 17 ms, save 0.77 ms, restore 0.82 ms (19.3 MiB); RTX
  3060 cold 810 and 806 ms, cached 41 and 37 ms, save 6.15 ms, restore 6.11 ms.
- Generation was unchanged: a 2048-token prompt read at 1228 to 1241 tokens/s before and 1227
  to 1241 after; a decode step without drafts at 1000 tokens 26.0 and 25.9 ms before, 26.0 and
  26.1 after; with the model's drafts (3 per window, the fork's draft vocabulary, 300 tokens)
  German, English and code gave 79.5 / 76.2, 73.3 / 76.5 and 75.9 / 74.4 tokens/s before and
  77.8 / 77.6, 76.5 / 80.3 and 78.3 / 81.5 after (78.4, 75.2 and 80.8 with 16 checkpoints kept),
  a step of 34.2 to 34.6 ms throughout.

</details>

### Rounding

A row's result depends on the size of the step that computes it, even with exact products. The
cache changes the steps that compute a prompt (rows replayed from a checkpoint, the last row
alone), so a run from the cache is not bit for bit the run without it.

| Measured on | Result |
| --- | --- |
| The 0.8B, a 480-token prompt in steps of several sizes against steps of 128 | 32 and 64 rows: the same logits bit for bit; 1, 7 and 100 rows: logits differ by at most 2.0e-3, 1.6e-3 and 1.2e-3, with 2, 1 and 0 of 480 top tokens different |
| 40 generated tokens from the cache against without (one card, each card alone, tensor split, layer split) | logits differ by at most 0.7e-3 to 0.9e-3; the tokens are the same |

Texts are the same in every test that copies a text, whose words follow with a wide margin. A
text with near ties (a list whose order the model is unsure of) can part at one, as can two
requests that decode together instead of alone.

## Decisions

"Jev mode": typed questions about a state, answered by choosing among fixed options with no
generation, on `POST /v1/systemone` for every model. The request, the answers and the way a
chat model is asked are Flide's (https://github.com/OmniJev/Flide; its `next_token` format in
style `vllm`, the rendering of vLLM's endpoint).

- Every question is a prompt of its own: one user turn with the request's pictures, ahead, then
  the state, a blank line, and the question with its options labeled (A to Z, then the two-letter
  labels that are one token; `yes` and `no`; 0 to 9), thinking off. Flide's limits on a
  request's tokens count the rows of its pictures.
- The answer is the softmax of the labels' logits at the first token of the reply
  (`ares_api::Question::render` and `answer`).
- The questions of a request share the pictures and the state as the start of their prompts.
  Flide's exact state forking is done with the prefix cache (`conductor/decisions.rs`):

| Part | What it does |
| --- | --- |
| The parent | the shared start (the pictures and the state) runs as a request of its own that reads its prompt and ends, carrying the pictures at their cells. Like every request it leaves its pages, its partly used last page and its end state in the cache (`Conductor::keep`); a state read before is found there like any prompt. |
| The forks | each question is a request whose prompt is the whole question, with its pictures at their cells. It shares the parent's pages, copies the partly used page before its first write, restores the checkpoint (an exact copy of the delta-rule matrices and convolution windows at the end of the shared start: the fork of Flide's Gated DeltaNet layers) and computes only its own rows; a fork whose shared start is in the cache computes none of the picture's rows. Forks are ordinary prompts: they share steps with each other and with generation, as many at once as there are slots, shortest first. |
| The read | a fork's last row is wanted; the step returns the logits of the label tokens there, before the sampler changes any (the record's *scores*, gathered on the device that holds each token's column: `record.rs`). The fork then ends and leaves nothing in the cache: no checkpoint (it would cut the fork's step, cost a copy and serve nobody) and no pages (without a checkpoint they would shadow the parent's for the same question asked again, since a lookup takes the longest path of pages and replays from its last checkpoint). |

- A picture's cells hold the model's pad token, the same for two pictures of one size. The names
  of the cells in the prefix cache are the picture's and the row's (`ares_runtime::cell_name`),
  as for chat requests (`Spans`, `Submission::images`, `image.rs`), so a cached start never
  serves another picture.
- A question alone gets the same logits up to the rounding of its rows' steps
  ([Rounding](#rounding)): parent and forks are computed from the same pages and state a request
  of the whole prompt would read.
- When the cache cannot hold what the parent left, a fork restores an earlier checkpoint and
  replays, or computes from its first token with the pictures at their cells: the answers are
  the same, only the work is not shared.
- A decision of one question has no parent and carries its pictures itself, nor has one whose
  shared start the cache holds with its end state (an agent's next question about a state read
  before): its forks start from it at once.
- The parts of a decision are requests the conductor makes (ids with the top bit set); request
  counts and the accounting of what requests produce leave them out.
- On the 27B at the owner's production settings (two slots) a decision answers 1.5 to 1.9 times
  the questions per second of a one-token chat completion per question
  ([`../experiments/decisions.md`](../experiments/decisions.md)).

## Page layout

`PageLayout` gives the bytes per page per device. For a `qwen4exp`-shaped model the full
262 144-token context is 3.47 GiB with K and V as Strata stores them (int8, a scale per 64
values) and 3.56 GiB with the engine's `q8` (a scale per 32), shared by all sequences.

## K/V formats

K and V are stored in one ladder of formats, chosen separately for K and for V (`--kv`):

| Format | Bits per value | Written | Kept exact (`KvPolicy`) |
| --- | --- | --- | --- |
| `f16` | 16 | as is | all |
| `q8` (default) | 8.5 | plain scale | none |
| `q7`, `q6`, `q5`, `q4` | B + 0.5, plus 0.125 for the tile mean | scale searched (3, 5, 9, 17 candidates, each with a least-squares fit), stored relative to the tile mean | the first tile and the newest cells (at `q4`: the first 128 and the newest 256 to 383) |

- `qB` is B bits per value plus an f16 scale per group of 32 values (`q4` is 18 bytes per 32).
- Each group is rotated with a 32-point Hadamard transform before quantizing, which spreads
  outliers over the group. Reading pays nothing for it: a dot product is unchanged, so attention
  rotates the query once and never un-rotates K, and V is accumulated rotated and un-rotated
  once at the end.
- `q8` loses hardly anything against `f16` and is the fast choice. It is still the largest rounding of
  a model whose blocks all attend (with its weights in the device's layout), and why the texts of two
  loads part (Muse Glimmer: a mean KL of 1.9e-4 against 4.6e-5 with `f16`;
  [muse-glimmer-strata.md](../experiments/muse-glimmer-strata.md#why-two-loads-part)).
- Below `q8`, rows are stored a **tile** of 128 cells at a time relative to the tile's mean (one
  f16 vector per tile). This is the one technique that costs something when reading: one extra
  term per tile and query (for K the query's dot product with the mean, for V the mean times the
  tile's summed weights).
- Keeping the first tile and the newest cells in `f16` is where kvarn (beellama.cpp) gets most of
  its gain. A tile is converted when full and out of the newest window, so its mean is known.
- Any K format combines with any V format. A page holds whole tiles: a tile's stored rows depend
  on all its cells, and a page is shared by the tokens up to its own end.
- The reference encoder and decoder live in `ares-quant`; both backends' attention kernels are
  held to them.

### Where the tile formats keep their exact cells

`ares-model`, `blocks/kv.rs` and `blocks/forms.rs`. The engine's pool holds converted entries
only: page `p` is slot `p` of the converted pool of every attention layer, 128 cells in the
format. The exact entries (a tile in `f16`) are a second pool on each device, for the attention
blocks and the MTP block separately. A page holds an exact slot from its first write until it is
full and has left the newest cells of every sequence that reads it. The conductor knows only the
pages the pool freed, which every step record names; each device decides the rest the same way
from the record's segments.

- **At the start of a step**, for every sequence in it: tiles that left its window are converted
  into their pages (`AttentionKernels::convert`), the pages its rows write get exact slots, and
  the group's page table is brought up to date (exact tiles name their slot, others the page).
  The step's rows then append to exact tiles and attend to both kinds.
- **Shared pages** are converted for both sequences when either's window has left them; each finds
  its table updated when it next runs. A sequence that starts from the cache reads cached tiles
  as they are: converted where the computing sequence went on, exact where it ended.
- **Pool size** (`exact_slots`): `slots * (2 + ceil(newest / 128)) + ceil(rows / 128) + slots +
  tails`, for the first tile and window of every running sequence, the tiles a step begins, and
  the prefix cache's tails. When short, the least recently used full page that no sequence of
  the step reads is converted for room (a cached page loses its exactness, never its text). A
  partly used page never is, so the cache keeps at most one tail per slot (`TAILS_PER_SLOT`). A
  tail back from RAM is such a page too: the transfer says so (`tail`), and the pool takes it
  without settling it (`Forms::adopt`).
- **Page copies** copy the exact entry; a copied page is always partly used, hence exact.
- **Draft windows.** A row reads a tile converted from the position where the tile left the
  newest cells (`newest + 128 * (tile + 1)`), whatever step computes the row. A window that
  reaches across that position has the tile both ways: converted at the step's start and keeping
  its exact entry. Rows from the position on read the converted entry (their attention plan
  names it for that tile; the table does not), rows before it the exact one, and a step that
  starts past the position gives the exact entry up. So a window row reads the bytes it would
  read in a step of its own. The tile must be full before the window and only one tile may leave
  inside it, so a draft window has at most `min(newest, 128)` rows (32 with `q7`, 64 with `q6`,
  128 with `q5` and `q4`); the device part refuses a longer one.

### Sliding-window rings

`ares-model`, `blocks/rings.rs`. A sliding-window layer (whose attention has no indexer) keeps
its newest `window` cells in a ring of its sequence, outside the engine's pages, with every
format of K and V. The format decides which entries the ring has, not whether there is one: the
layers stay in the shared pages only when the context has no more tiles than the window and a
step. The rule for the form of a tile is that of the pages (above): with `q7` to `q4` the first
tile and the newest cells are exact, and a row reads a tile converted from the position at which
it left the newest cells. So a layer reads from its ring the bytes it would read from the pages.

Entries of a sequence in a layer, for Muse Glimmer's window of 2048 cells and steps of 512 rows:

| Entries | Tile `t` lies in number | `f16`, `q8` | `q7`, `q6` | `q5` | `q4` |
| --- | --- | --- | --- | --- | --- |
| converted: the tiles of the window, and without exact entries those of a step | `t % n` | 20 | 16 | 16 | 15 |
| exact: the newest tiles, enough for a draft window | `t % n` | | 2 | 3 | 4 |
| exact: the first tile, while the window sees it | | | 1 | 1 | 1 |
| shared by all sequences, exact: what a prompt step appends beyond the newest tiles; for one sequence, and with four `q6` has 5 | by the step | | 4 | 3 | 3 |

- **Without exact entries** a step writes the cells of all its rows before any row reads, and its
  first row reads back to `window - 1` cells before itself: the live span is
  `window + max_rows - 1` cells, which `ceil(window / 128) + ceil(max_rows / 128)` entries hold.
  A step that starts one cell past a tile boundary touches one tile more than that, and its
  first and last tiles share an entry but not a cell.
- **With them** a step writes exact entries, so the converted ones hold only the converted tiles
  of the window.
- **Steps of 1024 rows** (one device where they pay, and splits on CUDA:
  [the widest step](overview.md)) take 4 more entries a layer: 24 in `f16` and `q8`. A checkpoint
  of the sequence holds its rings, so it grows as much, and its size is part of the drive's
  [fingerprint](prompt-cache.md#the-fingerprint).
- **No allocator.** Where a tile lies follows from the sequence's slot and position, unlike the
  exact slots of the pages. The group's table on the device names the entries of the tiles a
  step touches and is brought up to date at the start of every step.
- **Settling** (`Rings::settle`). What a step left is settled at the start of the next one,
  whichever sequences that has, and before a checkpoint is saved: tiles that left the newest
  cells are converted, and tiles still among them move from the shared entries to the
  sequence's own. The rows of a prompt are certain at once, those of a draft window when its
  commit says how many count; until then a checkpoint of the sequence is refused
  (`Rings::settle_for_save`). A sequence that waits therefore never holds shared entries that
  another one needs.
- **Checkpoints** hold the sequence's converted and exact entries of every layer
  (`Part::ring_bytes_per_slot`, `checkpoint_bytes`). They are settled, so the entries are those
  of the checkpoint's position, and a restore says only that the slot has new ones.
- **Checkpoints inside a step** (`Rings::settle_inside`, `Part::save_inside`). After a step a ring
  still holds the window of every position inside the step. So where the rings are all that a
  model keeps of a sequence, a checkpoint due inside a prompt's step is saved behind the step,
  from the entries settled to its position, and does not cut the step. Cells behind the position
  lie in the checkpoint too; a sequence that goes on from it writes them again before it reads
  them.
- **A replay** writes the ring (its append passes no replay exclusion), so a resumed prefix
  rebuilds it.
- **Draft windows.** Rejected rows need no rollback: the next window overwrites their cells. A
  tile that leaves the newest cells inside a window has both forms, as in the pages; its exact
  entry stays until a later tile takes it, so it is converted once.
- A sequence with exact entries that goes on at a position other than where its ring stands is
  an error of the step, not a wrong read.

The rings count as per-sequence state. Global layers always use the shared pages, and the prompt
cache stores only those pages ([prompt-cache.md](prompt-cache.md)); a prompt step's sliding rows
are planned in [kernels.md](kernels.md).

### Why these formats

Chosen on synthetic rows, then measured on the K and V of Qwen3.5-0.8B and Qwen3.8-27B (one
3.7k-token text; the measure is the attention error, not logits;
[`../studies/kv-real-data.md`](../studies/kv-real-data.md)):

| Technique | Effect on the attention output |
| --- | --- |
| Scale search | 12 %, 15 %, 18 % less error at `q6`, `q5`, `q4` than `q8`'s plain scale, in every layer |
| Exact cells | the largest effect: 76 % less error at `q4` with 128 first and 256 newest cells, most of it from the newest |
| Tile mean | a quarter to a third of real K and V's energy is the mean over neighbouring cells; 25 %, 27 %, 32 % less error at `q6`, `q5`, `q4` on the 0.8B (19 %, 21 %, 25 % on the 27B), 48 to 49 % less KL divergence of attention weights (42 to 44 %); no layer, context part or kind of text gets worse |
| kvarn's quantizer | better on K, worse on V, within 6 % of the engine's on the output; its two-axis normalisation adds nothing on top |
| All together, `q4` K and V on the 0.8B | 6.5 % output error with a plain scale and nothing exact, 0.74 % as built |

Not yet measured: logits at a long context. At 3.7k tokens the exact cells are an eighth to a
fifth of what a query reads.

## The reference for attention

`ares_quant::kvhead` is what both backends' attention kernels are held to. `KvHead` is one KV
head's stored sequence under a policy, byte for byte as a kernel must write it: new cells as
`f16`, tiles converted from the stored `f16` values when the policy says so (on real data that
costs nothing measurable against converting from the originals). Draft cells are appended as
pending, which converts nothing, so rejected ones can be cut and accepted ones settled.

Attention is defined as FlashInfer builds it: the attention of a query over a range of cells is
a state (the log of the summed exponentials of its scores, and the weighted sum of V), and the
states of disjoint ranges merge into the state of their union in any order. Dense attention is
one range, block-sparse attention the selected blocks. This lets a kernel compute pages
independently, lets a sequence's K and V lie on two devices with only states crossing, and lets
a prefix shared by many rows of a step be attended to once. A plain f32 implementation agrees
with the reference to 2e-6; kernels are allowed ten times that.

### What this prepares for Qwen4

The reference is Strata's implementation of Qwen3.8-Flash-Next (`qwen4exp`;
[strata-notes.md](../studies/strata-notes.md)). The Qwen4 handover's items map as follows.

| Handover item | In this engine |
| --- | --- |
| Sparse attention on index lists (attention reads the indexer's selection, not a mask over all cells) | Attention reads through an id list and the page table by design. The page size is a multiple of the indexer block, and a block's pooled key is a per-page part of the layout. The selection and attention kernels come with the model. |
| Sparse KV offload (K/V in pinned RAM, keys and a page cache on the GPU, fetch only missing selected pages) | Built for `qwen4exp`: every page's pooled keys stay on the GPU; the K and V of the first pages stay in VRAM as far as the load measures that they pay (`ares_runtime::worth::near_pages`), the rest lie in page-locked RAM (`blocks/far.rs`), where attention reads the picked cells over the link. A wide step and a pass read a copy of a layer's far entries in lent VRAM. No page cache: a page is near or far by its number ([weights.md](weights.md)). |
| Ragged one-pass verification (drafts of unequal length in one batch) | `plan` puts windows of any lengths in one step; recurrent kernels take per-sequence segments from the step record. |
| Graph cache for batch shapes | Not needed: there is no per-shape graph. |
| Adaptive draft length | `choose` maximises expected tokens per millisecond of the whole step from measured acceptance per position (or the n-gram drafter's confidence) and the measured price of a step by its rows. The same number chooses between drafters and counts the rows a draft costs other sequences. |
| Rollback rows independent of draft length | Verify and commit removes rollback: nothing recurrent is modified before acceptance. |
| Draft vocabulary without extra VRAM | A draft vocabulary is a view of the first rows of the output head on the device ([speculation.md](speculation.md)). |
| VRAM as the binding limit | Ledgers and the three kinds of device memory. |
| Prefill next to generation | Pieces of prompt between rounds of generation, paid back by time (`Share`). |
