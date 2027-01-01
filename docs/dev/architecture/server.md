# Server

`ares` is an HTTP server in front of the engine (`crates/server`). It serves one model
(`--model`) or several from a preset file (`--models-preset`, see [Several models](#several-models)).
What a request means, field by field, is in [API](api.md). The options a user sets are in
[`docs/user/options.md`](../../user/options.md).

## Routes

| Route | What it does | Where |
| --- | --- | --- |
| `POST /v1/chat/completions`, `/v1/completions` | OpenAI chat and completions, streamed or not | `openai.rs` |
| `POST /v1/messages`, `/v1/messages/count_tokens` | Anthropic Messages | `anthropic.rs` |
| `POST /v1/responses` | OpenAI Responses, without state | `responses.rs` |
| `POST /v1/responses/input_tokens`, `/v1/chat/completions/input_tokens` | count a request's prompt, generate nothing | `responses.rs`, `openai.rs` |
| `POST /v1/chat/completions/control` | end a running reply's thinking (llama.cpp's `reasoning_control`) | `openai.rs` |
| `POST /v1/systemone` | Flide's System One decisions (Jev mode, see [Overview](overview.md)) | `systemone.rs` |
| `GET /v1/models`, `/health`, `/metrics` | the model list, liveness, Prometheus text | `routes.rs`, `metrics.rs` |
| `GET /props`, `POST /tokenize`, `/detokenize` | llama.cpp's model properties and tokenizer routes | `props.rs` |
| `GET`, `POST /lora-adapters` | llama.cpp's LoRA adapter list and global scales | `lora.rs` |
| `POST /models/load`, `/models/unload`, `GET /models/sse` | router mode | `routes.rs` |
| `GET /slots`, `/tools`, `/v1/stream`, `POST /v1/streams/lookup` | llama.cpp's web UI | `webui.rs`, `replay.rs` |

A client that disconnects frees its sequence. The first signal lets running requests finish;
the second ends them, and the third ends the process at once. The devices are released before the
process exits, and after them the prompt caches are written to the end
([Prompt cache](prompt-cache.md)).

## Where the code is

Everything is under `crates/server/src`.

| Part | Files |
| --- | --- |
| One module per API | `openai.rs` with `openai/request.rs` (the chat and completion reader, which every other API writes its body into) and `openai/reply.rs`; `anthropic.rs`, `anthropic/`; `responses.rs`, `responses/`; `systemone.rs`; `props.rs`; `webui.rs`, `replay.rs` |
| Shared by the APIs | `chat_body.rs` (helpers for readers that write a chat body); `generate.rs` (prepare a request for its model, run it, count a prompt); `sorter.rs` with `reasoning.rs` and `tools.rs` (sort a reply into reasoning, content and calls); `structured.rs`; `documents.rs`, `images.rs`; `answer.rs` (the Messages and Responses answer, whole or streamed); `bridge.rs` (the hand-over between the engine's threads and the handlers); `error.rs` |
| The process | `main.rs`, `cli.rs`, `listen.rs`, `access.rs`, `restart.rs`, `routes.rs`, `metrics.rs` with `metrics/latency.rs` |
| Options | `options.rs` (the table), `defaults.rs`, `ini.rs`, `preset.rs` |
| Models | `models.rs` (router mode), `names.rs`, `recommend.rs`, `setup/` (`ares setup`; see [Models by name](models-by-name.md)) |
| Loading | `plan.rs` and `load/`: `phases.rs` (the phases of every load, in their order), `dense.rs` (every dense model, also a `qwen4exp` file without experts), `mixture.rs` (the mixtures), `drafters.rs` with `acceptance.rs`, `files.rs`, `fetch.rs`, `devices.rs`, `vram.rs`, `ram.rs`, `start.rs`, `host.rs` (the synthetic model for tests without a GPU), `placement.rs` and `products.rs` (log lines) |
| Self-check | `selfcheck/` |

Both loads run the same phases (`load/phases.rs`), each with a line in the log as it begins and
one as it ends with its time: **plan** (what can be refused before a device is touched),
**devices** (the devices held, the split, the shares or the second device's role, the context,
the rows of a step, the plan in the log, the model built), **budget** (the host RAM), **start**
(the weights to the devices, the engine started), **warm-up** (a mixture's tiers of experts),
**prices** (a mixture's price of a step; a dense model's is measured in its start) and **log**
(what it took). Each pipeline fills them in (`Pipeline`, `Placed`).

The model decides what a device takes, not the server:

- a dense model: `ares_model::dense::Estimate` (`plan.rs`, the placement `Dense::new` makes,
  each device's `Footprint`);
- the mixtures: `ares_model::mixture::runtime::plan` (placement, pages, slot floors,
  lent rows).

## The plan of a load

Without options the server plans for itself and the start-up report says what it chose and
why: the context wanted and how much of it is in VRAM, and where the VRAM went.

| | Dense (the 27B, Muse Glimmer) | Mixture (`qwen4exp` and `nemochonk`: Flash-Next, Qwen4-35B-A3B, Mistral 5 Nano) |
| --- | --- | --- |
| Split | one device if it holds the weights and the context (8192 tokens without `--context`), else a tensor split over all devices, on Vulkan a split by layers | tensor on two devices that can write each other's memory (one of them the mixer), else a layer split; on several devices the first load compares that, a range of layers on each and the main device alone, and keeps the fastest (`cards.rs`); a mixture whose experts are narrower than the model (Mistral 5 Nano) takes the layer split |
| Shares | from the copy rate each device measures at load, as far as memory allows; `--shares` to set them | by layers: the fastest of a few splits timed at load on two or more devices (`roles.rs`), remembered per model, cards and binary; `--split layer --shares` to set them; `--shares` without `--split layer` is an error |
| Context | the model's default context (262 144 for Muse Glimmer, of its 1 048 576; the model's own for the others), as far as the VRAM left holds it; a tensor split moves attention heads with their K and V to the devices with room ([Devices](devices.md)) | the model's default context (262 144 for Qwen4 35B-A3B, of its 1 048 576; the model's own for the others), as far as the indexer's keys fit in VRAM and the K and V in page-locked RAM beside the tier of experts; a named `--context` is refused when its keys do not fit ([Flash-Next](flash-next.md)) |
| RAM | step buffers, then checkpoints | step buffers, then the tier of experts, then the prompt cache ([Host memory](host-memory.md)) |
| Drafters | the MTP block if the file has one; window 8 | `--drafters` by name or file; window 4, at most 8 ([Speculation](speculation.md)) |

On several devices the first start of a mixture whose options name no split, shares or devices
compares the ways it could be spread (`cards.rs`), before the drafters are compared and without
them: over all the devices as a load chooses, a range of layers on each (only where the first puts
every device on every layer), and the main device alone. Each way's price of a step is measured at
load; the cost is the product of a step as wide as the sequences at once (at most 8 rows) and the
widest step every way measured, and the cheapest way is kept that serves no shorter context and
whose experts all have a place in VRAM or RAM — where a way reads experts from the drive, the
prices do not show what their reads cost, and all the devices stay the way with that reason kept.
The way is kept in a `.cards` file in the directory of the usage profiles (`--cache`, else the
user's cache directory), keyed by what changes the answer; later loads take it and `--split`,
`--shares` or `--devices` skips the comparison, and beside another loaded model the ways are not
compared. A way that no longer loads, or that now reads the drive, gives way to all the devices for
good. The prompt cache kept on the SSD belongs to a split, so what was kept under another one is
not read.

Before a mixture listens, its tiers of experts are filled from the usage profile kept for the
model file (in `--cache`, else the user's cache directory). Without a profile it reads a short
text of German, English and code, so the first request does not find every slot empty.

`--ram` defaults to all the machine has (or the control group's limit). Below any limit the
engine holds what the machine has available less a headroom. `--cache <dir>` adds the prompt
cache's level on SSD, at most `--cache-size` (32G); without a directory nothing is written to a
drive ([Prompt cache](prompt-cache.md)).

## Where options come from

`cli.rs` reads them; `options::OPTIONS` is the one table of every option of the server and of a
model. An entry has the name, llama-server's short spelling (`-rea`, `-b`), whether it takes a
value or is a switch (and its off spelling, `--no-reasoning-preserve`), whether it belongs to
the server or a model, whether it may repeat, and its help. A default of a request field also
has how the field is read, shown and filled (`defaults::Setting`). `ares --help` is printed from
the table.
`ares --help-json` prints the same table as data (`options::help_json`: flag, short, off
spelling, key, environment variable, kind, choices, default as the help states it, scope, repeats,
group, help; an option that `Opt::choices` lists tells its words) beside `architectures`, the
`general.architecture` names of the models the build loads as a main model, read from the
table of architectures (`ares_model::architectures`; drafter files are not among them), and
`ares --check-preset <FILE>` reads a preset file the way the server does (`preset::Presets::read_all` keeps going past
a bad section and says one problem for each, with file and line) and checks each model without
loading it (`load::check_model`: its file opens, the architecture and the tokenizer are known,
the chat options and the drafters are valid; not the devices' memory, and not a model by name
that is not downloaded yet). An option written in the table gets a kind from its placeholder
(`Opt::value_kind`); an unknown placeholder is `text`.

| Source | Form | Precedence |
| --- | --- | --- |
| Command line | `--top-p 0.9` | highest |
| Environment | `ARES_` and the name in capitals (`ARES_TOP_P`) | below the command line |
| `--config <file>` (or `ARES_CONFIG`) | `top-p = 0.9`, no sections; a switch takes `true` or `false`; `#` and `;` start comments | below the environment |
| Preset file | sections; see [Several models](#several-models) | the three above hold over its sections |

- One reader (`ini.rs`) reads the config and preset files.
- One function (`options::of_key`) resolves a key to its option. It also answers a llama-server
  name with the Ares option that does the job, on the command line too.
- Only variables of Ares options are read. `ARES_LIBCUDA` and the test variables are other
  things.
- An error names the variable, or the file and line.

The set of flags starts from nothing. A flag exists only for a real choice (K/V formats,
context, the prompt share next to generation, expert pruning) or a fact about the machine. No
flag is without effect or switches on what is always on. An unknown flag or preset key is an
error that names it.

## What the binary is

`ares --version` prints `ares_server::BUILD_INFO`: `ares v0.1.0 (<commit>, <date>)` for a
release, `ares <commit> (<date>)` for any other build. The first log line and `build_info` of
`/props` say the same. A release is a commit that carries the tag `v<version>` of the version in
`Cargo.toml` (the release workflow sets both); a tag of another name or version does not name
the build. `build.rs` takes the commit from
`git rev-parse --short HEAD` at the top of a checkout. In a tree `git archive` wrote (GitHub's
source archive of a release is one), it reads the commit and the tag from
`crates/server/build/archive.txt`, which git fills in (`export-subst` in the `.gitattributes`
beside it). Any other tree takes the commit from `ARES_BUILD_COMMIT`, else `unknown`. The date is
the UTC day of the build, or `SOURCE_DATE_EPOCH`. The script runs again when HEAD moves or a tag
is made, not on every edit; `crates/server/build/describe.rs` holds the calls of git and the
reading of `archive.txt`, with their tests.

## Who may use the server

`access.rs` is one layer over every route. It checks in this order:

1. **The name the request was sent to (`Host`).** A server on a local address without keys
   answers only to local names: `localhost`, names under it, and numeric addresses. A web page
   that rebinds its own name to 127.0.0.1 gets 403 `forbidden_host`. `--allowed-hosts` adds names
   (`*` lifts the check); such names hold for every address and with keys too. A request without
   `Host` (HTTP/1.0) passes: browsers always send one.
2. **A CORS preflight** (`OPTIONS` with `Access-Control-Request-Method`) from an origin in
   `--cors-origins` is answered at once without a key: `GET, POST` and the headers asked for.
3. **The page (`Origin`).** Without keys, or with keys and `--allowed-hosts`, a request a browser
   sends from another site gets 403 `forbidden_origin`. Pages of this machine, of the server's own
   name, of an allowed host and of `--cors-origins` pass. Programs send no `Origin`.
4. **The key.** With `--api-key` (comma-separated) or `--api-key-file` (one per line), every route
   but `/health` wants one, as `Authorization: Bearer <key>` or `x-api-key: <key>`. A key is
   compared with every key in full, so the timing reveals only its length. Without one: 401 with
   `WWW-Authenticate: Bearer`, in Anthropic's shape on `/v1/messages`.

With keys the key decides: a rebound name or a foreign page has no key, so name and page are
checked only when `--allowed-hosts` asks for it. An answer to a `--cors-origins` origin, errors
included, carries `Access-Control-Allow-Origin` and exposes `Retry-After` and
`x-ares-max-tokens-limit`. CORS methods and headers are not options. A server that listens
beyond this machine without keys says so in the log.

## The line and the timeouts

A request waits for a sequence as long as it takes (decision 16 of the
[feature checklist](../studies/feature-checklist.md)).

| Option | Bounds | Past it |
| --- | --- | --- |
| `--queue <N>` | requests waiting beyond `--parallel` (the engine counts every event sink it holds) | 503 `overloaded`, `Retry-After: 1` (`EngineError::Overloaded`), or a worse waiting request is refused in its place |
| `--timeout <s>` (600) | the head of a request (hyper's timer, also between requests on a connection), its body, and one write of an answer (`listen::Timed`) | 408 `request_timeout` for the body; a stalled write closes the connection and cancels the request |

A connection that waits for the engine writes nothing and is never cut. `listen.rs` accepts the
connections itself (hyper's HTTP/1.1, hyper-util's graceful shutdown) because `axum::serve` has no
timeouts.

## Priorities of requests

A priority is a signed 32-bit number; lower runs first; 0 when unset. It comes from the member
`priority` on chat, completions and Responses (vLLM's and SGLang's member), or the header
`x-ares-priority` on every generating route (for clients that cannot add a member: Claude Code's
`ANTHROPIC_CUSTOM_HEADERS`, Codex's `http_headers`). Messages has only the header. Body and header
that disagree are refused. Requests that all say nothing behave as without priorities.

Every place where the engine chooses between requests honours it:

| Place | Rule |
| --- | --- |
| The line (`ares_sched::Admission`) | by priority first; within one priority: a request that gave way comes back first, then a starved one, which 32 others started ahead of (later ones of its own priority, any of a worse one, also one that came back after it gave way), and which holds back its own and worse priorities (never better ones); then the fewest uncached rows. Starts of a better priority do not count: a worse one waits for them without a bound |
| Giving way | a request that does not fit (no place under `--parallel`, or no pages) makes running requests of a worse priority give way: worst priority first, then the one a shortage would pick (fewest generated tokens), as many as it takes, or none if all of them would not make it fit. Only when the newcomer is better by more than `priority_gap` (10; `RuntimeConfig::priority_gap`; 0: any better one) |
| A shortage of pages | spills the worst priority first, then by the usual rule |
| The rows of a step (`ares_sched::plan`) | newest tokens, decisions, drafts and prompts go to the better priority first; within one priority half of the prompt rows go to the prompt whose turn it is (its turn comes when about as many rows of later ones were read as it has), the rest to the shortest |
| Prompts beside generation (`ares_sched::Share`, `Standing`) | `Ahead`: a started prompt that outranks every generating sequence is read at once in pieces, the generating sequences riding along with a token each. `Level`: takes turns at the generation floor. `Behind`: every millisecond of prompt owes the sequences two (`BEHIND_OWED`), so they keep about two thirds of their pace; the floor holds when it asks for more, and a request in line for a place asks for at least half |
| A full line (`--queue`) | the conductor decides: the newcomer takes the place of the worst-priority waiting request that is worse than it and has not started (the latest of those), which is refused as overloaded; else the newcomer is refused. A request that ran and gave way has sent text and is never refused. The refusal is an event; the routes turn it into the 503 |

Victims are spilled as for a shortage: their pages go to the prefix cache and their state becomes
a checkpoint, so they come back as a prefix hit, never in the pass that made them give way. The
room they free counts for the newcomer except the pages of its cached prefix that running
sequences hold. A sequence the model paused inside a step (a prompt read layer by layer) gives
way to nothing (`Claims::keep`): its state is neither before nor after its rows.

The gap is SGLang's `priority_scheduling_preemption_threshold` (default 10, strictly greater) with
Ares' direction (lower first, SGLang's `--schedule-low-priority-values-first`). It saves no work
(a request that gave way loses only the time of the one that took its place); it keeps close
priorities from stopping each other, at the cost of the better request's wait. There is no
server option for it. The numbers are in
[experiments/server.md](../experiments/server.md).

`/metrics` counts requests that gave way (`ares_requests_outranked_total`, also in the count of
requests that gave way) and those displaced from a full line (`ares_requests_displaced_total`).
A request's log line names its priority.

<details><summary>What other servers do</summary>

- **llama.cpp's server**: no request priorities; only its own tasks (cancels and the like) jump
  the queue.
- **vLLM** (`vllm/v1/core/sched`): `priority`, lower first, only with
  `--scheduling-policy priority`. The line is a heap by priority and arrival. When a running
  request finds no blocks, the victim is the worst priority, latest arrival. A waiting request
  never preempts a running one.
- **SGLang** (`--enable-priority-scheduling`): `priority`, higher first unless
  `--schedule-low-priority-values-first`. The line is sorted by priority and arrival. A waiting
  request preempts running ones worse by more than the threshold (10) when they free enough
  tokens (`PrefillAdder.preempt_to_schedule` in `python/sglang/srt/managers/schedule_policy.py`).
  A full line (`--max-queued-requests`) refuses its worst waiting request (503) for a better one,
  or else the new one.

</details>

<details><summary>Tests</summary>

- `ares-sched`: the line, giving way for a place and for pages, nobody spilled when it would not
  help, the shortage's victim, the rows of a step, a prompt that does not wait for the debt, a
  worse prompt owing generation twice its time, the gap. `crates/sched/tests/admission.rs` is a
  randomized test with one, two or three priorities and gaps of 0, 1, 2 and the default 10: a
  shortage spills the worst priority first, a running request gives way only to a better one, a
  spilled request still in line holds back its own and every worse priority, and at most the
  bound of later requests of its own priority and of any of a worse one start ahead of one that
  waits (also with requests held back, put back in line and made to give way, on one place and on
  four).
- `crates/runtime/tests/priority.rs` (synthetic model through the conductor): priority 0 takes
  the one place of a long priority-5 request and ends first, the long one comes back and says
  what it says alone; with gap 10 a request 5 or 10 better waits and one 11 better takes the
  place; with gap 0 one 1 better does; a full line takes a better priority and refuses the worst
  waiting request.
- `crates/runtime/tests/conductor.rs`: a worse prompt beside a generating sequence owes twice its
  time; a same or better one does not.
- `crates/server/tests/routes/priority.rs`: the member and the header on all four routes.

</details>

## The watchdog

A device that never finishes its step would leave every request of its engine waiting forever.
The conductor notes when it hands a step to the devices and when it is back (`Heartbeat`). A
runtime thread looks every second. A step that runs longer than `--watchdog` (600 s,
`RuntimeConfig::watchdog`; 0 watches nothing) fails the engine as a device error does
(`Engine::failure` names the watchdog; `Engine::stuck`). SGLang's `--watchdog-timeout` is 300 s and
kills its server.

- A waiting request looks at the failure every second (`bridge::Run`) and ends with it, since the
  stuck conductor sends nothing more.
- The limit is above any step that works: the widest prompt step of Flash-Next with experts from
  the SSD takes tens of seconds.
- Warm-up steps are watched too; a warm-up that does not come back fails the load.

## The restart in place

`main.rs`, `restart.rs`. A stuck engine's threads stay in the step and hold device memory that no
unload gives back and the driver may no longer answer for. So the server replaces its image:

1. The router finds the stuck engine (`Models`, checked every second while a model is loaded),
   logs it at ERROR and leaves its unit alone (a drop would ask the driver to free it).
2. Every request from then on gets 503 `restarting` with the reason and `Retry-After: 10`;
   requests in flight end with the same error at once (`bridge::Stop`).
3. The other models are unloaded in order and their prompt caches written, for a minute at most.
4. Every descriptor is marked close-on-exec (`close_range`) except a duplicate of the listening
   socket.
5. `execve` of `/proc/self/exe` with the same arguments and environment, plus `ARES_LISTEN_FD`
   (the socket) and `ARES_RESTARTED` (the reason).
6. The kernel ends the old threads, frees the memory (page-locked RAM included) and closes the
   driver's files, which frees the devices. The new image takes the socket over
   (`restart::inherited`) and loads as at any start; requests wait for the load.

The PID and port stay; a supervisor sees a short outage. The process exits with 75 instead when
the exec fails, when a thread sits in the kernel (state D) for 5 s (it would hold an exec as it
holds an exit), or when a single-model server's engine sticks before it served anything (a new
image would only load what may stick again).

**Devices lost** (`Engine::devices_lost`, #236). A kernel that fails with an error the CUDA driver
keeps for good (an illegal address, a failed launch; `ares_cuda::devices_lost`) leaves the driver
refusing a context on every device to the process, even after every handle is gone (with driver
615, `cuDevicePrimaryCtxRetain`, `cuDevicePrimaryCtxReset` and `cuCtxCreate` on the other card all
fail). A device open then says `Error::DevicesLost`, and the router restarts in place. A load that
fails while `devices_lost` is set says `LoadFailure::DevicesLost`, and the router restarts
instead of recording a failure the next request would meet again. `crates/cuda/tests/fault.rs`
causes such an error on purpose.

Test hooks: `ARES_TEST_HOLD_STEPS_WHILE` names a file; while it exists the conductor holds every
step between dispatch and collect. A model file of architecture `ares-host` makes the binary serve
the host executor's synthetic model (`load/host.rs`). With both, `tests/binary.rs` runs the whole
restart without a GPU.

## What the server logs and measures

`say.rs`, `running.rs`, `progress.rs`; `bridge.rs`, `generate.rs`, `routes::tell_refusals`. There are
two logs, and one event goes to either or both:

- **The short form**, for people, on standard error: the lines written with `say!` (target
  `ares_server::people`), and every warning and error but a request's failure, which its refusal tells,
  and the failure that ends a server of one model, which its last line tells (the field `ends`). Local
  time, the level only where it is not INFO, no module path, no fields; a sentence of several lines is set
  off by a rule, and control characters, which a client may have sent, are written out (`say::Short`). A
  line of the full log never gets there by itself, so a new INFO line costs nobody's terminal anything: what a
  person should see gets a `say!` of its own.
- **The full log**, every event at `RUST_LOG`'s level (`info`), as text or JSON. Of the lines for
  people it has those with a field `event`, which it does not say otherwise (`say::in_full`).

`main.rs`'s `start_log` says where they go. `--log-file` has the full log and standard error the short
form beside it: a terminal that is silent for the minutes of a first start looks dead, and the file for
a report must not depend on what somebody chose to see. Without a file the full log takes the place
of the short form where it is asked for, with `--log-format json` or `RUST_LOG`. Easy-Ares sets both
and reads the lines below by their text, so they stay as they are.

**What takes long** has one mechanism. A load keeps an account (`progress.rs`): what it does now
(`doing`), its phase, its step. A request has a row (`running.rs`). One thread, `ares-progress`, runs
while either is there and looks every second: 12 s without a line of a load, and it says where that load
is, whatever else the log says; it also says which request waits, how far the longest prompt is (every
5 s) and what all requests write together (every 10 s). It works speeds out at the time of the line and
says `no progress for ...` where the engine reported nothing for 10 s, so a hang shows. A loader or a
fetch calls `progress::doing` and needs no timer. A fetch has an account of its own, which ends with it.

**A first start** that measures drafters calls `progress::first_start` before the first load, which
writes the opening block, and `step` at each of the survey's steps. That is after the download of a
drafter, which has lines of its own: without the network nothing is measured. Its loads only try
something, so their facts (`progress::fact`: the lines of the start) and the warnings of the thread that
loads wait, and `ready` writes those of the load that serves. It counts what is decided for good
(`settled`), and says that the next start takes the usual time only where all of it is; after a stop it
says nothing. The full log has both blocks as a sentence each.

**The routes while the one model of `--model` loads** (`routes::until_loaded`). The port was always bound
before the load, and a connection waited in the backlog until it had ended, so a check of `/health`
hung for minutes. The server accepts at once now. A check that only connects sees what it saw, and none
gets a 200 before the model is there, so a proxy in front takes the server for ready when it did
before: `/health` and the other routes answer 503 `Loading model` as llama-server does, with the account
(`load`), logged at debug. What runs the model (`POST /v1/...`) waits for the load, as it did in the
backlog, but not for a first start that measures: that takes minutes, and the client is told. With several
models the server listens from the start, and nothing of this applies.

In the full log a request's lines begin with `request <id>`:

| When | What |
| --- | --- |
| taken | its API, model and the parameters it gives; a call that only counts tokens (`/v1/chat/completions/input_tokens`, `/tokenize` with messages: `Purpose::Count` of `generate::prepare`) writes `request <id> counted` instead, so a client that asks the size of its conversation does not look like a request taken |
| started (first progress event) | the prompt, what the cache gave, the time since the hand-over |
| a long prompt | `prompt processing, n_tokens = , progress = , t = s / tokens per second` (llama.cpp's `print_timings_pp`): from 3 s in, at each tenth or every 10 s, never within 3 s of the last |
| a long reply | `n_gen = , tg = t/s, tg_3s = t/s` (llama.cpp's `print_timings_tg`): from the 100th token, at most every 3 s; the rate since the first token and since the last line, from `Event::Generated` |
| the end | the reason; prompt, cached and replayed tokens; generated and thinking tokens; the wait in line; `prompt eval time` (`Usage::prompt_time` over the computed and replayed rows), `eval time` (tokens after the first over the time after it), `total time`, `draft acceptance` (accepted of proposed, mean length `1 + accepted / windows`, mean chain `proposed / windows`, from `Usage::drafts`) |
| the end, trace level | a `spec statistics` line per draft source (`Drafts::by_source`): windows, mean length, drafts tested and accepted at each position and the share of windows that accepted it, as llama.cpp's `common_speculative_print_stats`. A draft counts as tested when the drafts before it in its window were accepted (the engine's `drafts_tested_at`/`drafts_accepted_at` for this request, filled in `conductor/commit.rs`) |

The same fields are the debug lines `request` and `request finished`.

With `--log-format json` the figures are fields beside the text, and a line that says something a
supervisor reads has an `event` field (under `fields`, where `tracing`'s JSON puts them):
`load_plan` (split, devices), `load_context` (tokens, pages, the most a request holds, sequences),
`load_formats` (K, V and a mixture's indexer keys), `load_ram` (the limit and what it is taken by:
step buffers, the embedding table, the image tower, the buffers in transit to SSD, and what is left
and for what; beside these, the bytes of one checkpoint and the prompt cache's floor, which lies
within what is left), `load_estimate` (a mixture's estimate per device: weights,
state, K and V per 1000 tokens, step buffers, expert slots, the experts it owns, what a plan may
take), `device_loaded` (bytes of weights and of the state of all sequences, a dense model's K and V,
a mixture's expert slots, taken and free, upload time), `load_phase` and `load_phase_done` (`phase`:
`plan`, `devices`, `budget`, `start`, `warm-up`, `prices` or `log`; `ms` when it is done),
`model_loaded` (`load_ms`, `since_start_ms`: the weights on the devices and the engine started, not
yet the end of the load), `request_started` (`waited_ms`, prompt, cached and compute tokens),
`request_finished` (`ended`: `stop`, `length`, `cancelled`, `error` or `refused`; the token counts
and the times), `request_drafts`, `request_counted`, `first_start`, `load_step`, `load_progress` and
`first_start_done` (above), and `exit` (the last line of a server that
stopped for a failure: `code`, `reason`). For a model that streams its experts, `request_finished`
has the experts of the steps the request ran in (`expert_picks`, `expert_hits`, `experts_from_ram`,
`experts_from_disk`, `experts_on_their_way`, `expert_wait_ms`): after every step the conductor gives
each of its requests what the model's counts grew by (`Conductor::count_experts`, read through
`Model::expert_counts`, which takes nothing from the model's books). A step's experts serve all of
its rows, so requests that ran together each count all of them.

- **Refusals and failures.** One layer over all routes (`tell_refusals`, from the response's
  `error::Refused`) writes the method, path, status, code, request id and message: a warning, an
  error for a 500, debug for a fallback 404 and for a look at a server that loads (`routes::Quiet`). A failure inside a stream is
  written by the stream (`ApiError::tell`). An unload after an engine failure is an error with
  the cause.
- **Options.** `--log-text` adds the prompt and the reply, which the log otherwise never holds.
  `--log-format json` writes a JSON object per line. `--log-file` appends the full log to a file. Its
  level is `RUST_LOG`.
- **The log never holds a request.** A line is queued where it is made, and a thread of its own
  writes the queue (`log_queue.rs`, 4 MiB at most; what finds no room and
  each line whose write fails is counted and named in the log). The process waits for the queue as
  it ends: up to 60 s after an orderly stop, up to 5 s when it ends at once (a second signal, a
  panic, a restart in place). What still waits then is lost, and so is everything queued when the
  process is killed (SIGKILL) or the driver aborts it: next to nothing as a rule, and up to the
  whole queue when the drive hangs. Until #482 the step loop wrote its lines
  itself: with `--cache` and the log on one busy btrfs drive a line took 40 to 48 s, twice in a run
  of four agents, and no request moved meanwhile.
- **`/metrics`** has the engine's counters (prefix cache starts, cells taken, rows replayed,
  checkpoints saved, restored and dropped, pages copied and cached, RAM locked for checkpoints,
  priorities) and, per model, histograms of requests that ended with a reply
  (`metrics/latency.rs`): the wait in line (`ares_request_queue_seconds`), the prompt after it,
  the time to the first token, the time per later token, and the whole request.
  `/metrics` is answered while a step runs: the conductor keeps a copy of its statistics
  (`Conductor::publish_due`, at the start of every step and every `progress::LOOK` of it, and
  every answer the conductor gives itself, so a monitor's counters never fall back) and `Runtime::snapshot_quick` asks it for fresh ones, waiting at most `MONITOR_WAIT`
  (250 ms) before it takes the kept copy (at most about a second old, or the last answer the conductor gave). A step of any kind
  that outlasts the wait, a mixture's decode step streaming experts among them, is answered so. The model's own gauges come from the server, not the engine:
  `progress.rs` keeps a load's account (the phase a client sees, which each of `phases.rs`'s
  phases sets as it begins: `Phase::shown`; bytes uploaded since it began: `ares_model::
  uploaded_bytes`, a counter of `blocks/arena.rs`'s `Reader::upload`) for `GET /v1/models` and
  `/models/sse`, and at its end the load's time (`Lease::loaded_in`), for
  `ares_last_load_seconds`. `ares_vram_bytes{device}` is read from the engine at every scrape
  (`Engine::vram_held`), and from its own books, since the device's free memory does not say which
  model holds what: the bytes in each part's ledger once it is open, with the buffers of the paths
  between the devices (`Executor::vram_booked`; `Links::device_bytes`: they are there before the
  ledgers), and what the model holds beside them now (`Model::vram_beside_booked`): the pieces the
  tier of experts has given back or taken since (as last seen, where a step holds the store), and
  a drafter on a device of its own. Slots lent to a wide step stay counted, since the memory stays
  the model's. What no ledger books is missing: the driver's context, the kernels' code, the
  rounding of allocations.
  `ares_thinking_tokens_total` is added by the request's stream when it ends (`bridge.rs`,
  `Flight::counters_text`); `ares_unread_tool_calls_total` by the reply when it ends
  (`generate.rs`, from `Sorter::unread_calls`): the calls the model opened that stayed text.

## Prompt progress

`conductor/progress.rs` in `ares-runtime`, `openai/reply.rs`, `responses/reply.rs`; llama.cpp's
`return_progress`.

The engine sends `Event::Progress {total, cached, processed, elapsed}` to every request whose
prompt it reads: at its start (the cached tokens done), and after every step that ran rows of its
prompt (in `Conductor::deliver`, before the step's text, so the step that ends the prompt reports
it whole first). Never after the first token. `processed` only rises. What is left counts the rows
still to run (replayed rows included), spread over the uncached tokens, so a replay moves it.

Every step is waited for in slices of a second (`Executor::wait_for_step`; it returns at once
when the step ends, so a short step costs no slice, but the wake counts of `conductor_wakes` then
see the step as ended while spinning). After each slice, when the step's one part is a prompt that
still reports, the conductor reports the share the model says is done (`Executor::step_share`, from `StepContext::share`):

- Flash-Next's pass raises it after every micro-batch of its layers, and at every pause;
- the dense pipeline's part with the output head reads the events it recorded behind each block
  (`DeviceModel::wait_sharing`, `dense/part/progress.rs`, #86).

A model that says nothing of its steps costs one slice per long step.

The bridge uses every event for the log and drops one that finds the queue half full.
`Generation::reporting` passes them to a stream that asked (`return_progress` on chat, completions
and Responses), as llama.cpp's `prompt_progress {total, cache, processed, time_ms}`:

| Route | Carrier |
| --- | --- |
| chat | a chunk with the role and no text |
| completions | a chunk with `text: ""` |
| Responses | a `response.in_progress` event |
| Messages | none, as in llama.cpp |

llama.cpp's web UI shows `(processed - cache) / (total - cache)`; the same holds here.

Tests: `crates/runtime/tests/cache/prefix.rs` (steps and the cache, pauses, a long step's share;
every `Handle::finish` checks order and rise), `crates/server/tests/progress.rs` (the chunks of
the three APIs as llama.cpp's `test_return_progress` checks them, and the log).

## llama.cpp's web UI

`webui.rs`, `replay.rs`, `props.rs`. [`llama-webui-routes.md`](../studies/llama-webui-routes.md)
lists every route the page calls (llama.cpp `f6d944f6d`) and what each answers.

**What the page sends with a chat request**, read from `ChatService.sendMessage` and
`getApiOptions` (d92ea9b) with its default settings:

| Member | Here |
| --- | --- |
| `return_progress` | served (above) |
| `sse_ping_interval` | seconds of silence before a ping (`-1` none). Pings are axum's keep-alive (`routes::pings`): a comment line on the OpenAI routes, Anthropic's `ping` event on Messages, every 15 s by default, none for `0` or `-1` |
| `timings_per_token` | the last chunk of each step with text gets `timings` (`Run::timings_now`: the prompt as the last progress event said, the reply's tokens from `Event::Generated`, no drafts or hash before the end) |
| `reasoning_format: "auto"` | served |
| `reasoning_control: true` | accepted; every reply can be ended by `/v1/chat/completions/control`, which `Engine::end_thinking` serves as a spent budget does |
| `backend_sampling: false` | accepted without effect: Ares samples on the device, and the draws are the same either way |
| sampling fields, `samplers` as an array, `chat_template_kwargs`, `reasoning_effort`, `thinking_budget_tokens`, `continue_final_message`, `add_generation_prompt` | served |
| `typ_p` | read as `typical_p` (llama.cpp's server ignores it) |
| `custom` | the user's JSON, read as any body |
| parts `input_audio`, `input_video` | refused: no audio or video input |

`server/tests/progress.rs` sends that body. The `timings` of every answer have llama.cpp's
fields, `cache_n`, `prompt_per_token_ms` and `predicted_per_token_ms` among them.

**The stream that goes on** is llama.cpp's `server-stream.cpp` in Rust:

- A streamed chat completion with `X-Conversation-Id` runs as a task of its own
  (`openai::try_completion`). `replay::Keeping::keep` writes the response's bytes into a session.
- A session keeps at most 4 MiB (oldest bytes out) and wakes readers. All sessions share 64 MiB
  (`replay::TOTAL_BYTES`); a growing session drops its own oldest bytes. A session gives its bytes
  back when its last hold goes.
- The sender reads its session from the first byte like any client that comes back
  (`GET /v1/stream?conv_id=&from=`), so a dropped connection changes nothing for the generation.
- `DELETE /v1/stream` cancels the task, which drops the request in the engine (llama.cpp lets it
  run on).
- A new session of an id replaces the old one in the map at once; the old stream ends only when
  the new request has a stream, and comes back if it fails.
- A session is dropped 300 s after its stream ended; at most 256 are kept (a request that finds
  them all running streams without the header's effect).
- `POST /v1/streams/lookup` answers only for the ids it is given and their `<id>::<model>` forms,
  so live streams cannot be listed.

**Other routes.** `/slots` lists `--parallel` slots, the running ones (`EngineStats::sequences`)
as `is_processing`. `/tools` is `[]`, so the page's agent mode uses the browser's tools, which
`/props` `ui_agent` offers for a template that declares tool calls. Model downloads answer 501.
`n_predict: 0` asks for one token the answer leaves out (`openai::respond`): prompt and token go
into the prompt cache, and the usage and timings are the prompt's.

Tests: `crates/server/tests/routes/webui.rs` (the page's calls over the synthetic model, a reload in the
middle of a stream, a stop), `replay/tests.rs`, and `crates/server/tests/gpu/real_webui.rs` on the synthetic small model.

## Documents

`documents.rs`. A text file is a `file` part of a chat message, as OpenAI writes it. The Messages
`document` block and the Responses `input_file` part are written into it, as images are into
`image_url`.

- The chat reader (`openai::request::content`) puts the file's text where the part stands, with a
  header naming the file, a closing line, and a blank line on either side.
- A PDF is recognised by its media type or first bytes, never by name, and read by `lopdf` (MIT)
  in a process of its own: the text of each page as its text operators give it, pages separated
  by a blank line. The server starts its own image (`/proc/self/exe`) with `ARES_READ_PDF` set to
  what the request's PDFs used of their budget, writes the PDF to its standard input and reads
  the text and the new budget from its standard output (`documents::serve_reader`). The release
  build ends a process on a panic (`panic = "abort"`), so a panic in the parser could not be
  caught in the server's own (#378): in the reader it ends that process alone. The reader may take
  8 GiB of address space (`RLIMIT_AS`) and 60 seconds; a reader that dies, overflows its stack,
  runs out of memory or is stopped refuses the PDF with the request's 400, and the server logs
  what the reader said on its standard error. A reader that dies leaves no core dump: it sets its
  core size to 0 and makes itself not dumpable (`PR_SET_DUMPABLE`), so the kernel hands its crash
  to no core handler and `coredumpctl list` shows no crash of `ares` for a bad PDF (with the core
  size alone, systemd-coredump still logs one each time). Starting the reader takes some tens of
  milliseconds beside the parse in a debug build (35 ms for `ares --version`) and 1.5 ms in a
  release build.
- An image is decoded the same way (`images::serve_reader`, `ARES_READ_IMAGE` with the bytes of
  pixels the request may still take; `reader.rs` holds what both share): the PNG and WebP decoders
  panic on some damaged files, which would end the server. The pixels come back over the pipe.
- The bodies of the completion, Messages and Responses routes, and the messages of `/tokenize`, are
  read on tokio's blocking threads (`routes::read_apart`), not on the runtime's workers: the thread
  that reads a PDF waits for its reader, and on a worker the other requests and streams of that
  worker would wait with it, up to the 60 seconds. Bodies wait for a turn without a thread, so the
  pool's threads stay for counts, statistics and loads. Those that may carry a PDF
  (`documents::may_have_pdf`, a search of the body for a PDF's media type or the base64 of its
  first bytes) have turns of their own, one a processor, and the others two a processor: PDFs that
  take long keep other PDFs waiting, and the text that quotes the media type. A PDF the search
  misses is read all the same, in a turn of the others. A chat that names its conversation is read
  by the task that keeps it, so it goes on when its client leaves while it is read; its session
  begins when it is read, and until then a `DELETE` of its stream does not find it.
- Requests and decisions are handed to the engine on tokio's blocking threads
  (`bridge::hand_over`), not on the runtime's workers: the engine renders and tokenizes the whole
  prompt and compiles its grammar before it answers, and on a worker the other requests and streams
  of that worker would wait with it (#402). The hand-over waits for a turn of its own, two a
  processor and at most 128, and holds it until the engine takes the request, so many long
  tokenizations at once leave threads of the pool for bodies, statistics and loads. The blocking
  task also holds the model's lease, so the model stays loaded while the engine still tokenizes for
  a client that left. The run of a request exists before the call with an unarmed guard: the log
  gets its `request_finished` line (cancelled) when the client leaves meanwhile. When the handler
  is gone by the time the blocking task returns, tokio drops its result, and the armed guard
  cancels in the engine what it has just accepted; decisions have no `request_finished` line. When
  the server stops, it ends the hand-over with its error, and the blocking task cancels what the
  engine accepts when it returns.
- A PDF has at most 4096 pages, its extracted text at most 4 MiB, and its page content and font
  streams decompress to at most 16 MiB together (measuring and extracting a page included). All
  PDFs of one request together give at most 16 MiB of text and decompress at most 64 MiB; each
  object or cross-reference stream may inflate to at most 16 MiB while loading.
- Refused by name: a PDF with a password, one that does not parse, one without a text layer (no
  character recognition), one past the page or text bound, one the reader failed on or took too
  long for, a document at a URL or by file id.

## Several models

`ares --models-preset <file.ini>` serves the models of a preset file (`preset.rs`). A model is
loaded when a request names it, stays loaded while the devices and RAM hold it beside the others,
and is unloaded when another model needs its room or after its idle time. `ares --model` is the
same server with one preset that loads before the server listens and is never unloaded; a load
that fails there ends the start.

### The preset file

`[*]` holds what all models share; every other section is one model, and its name is the id
requests use and `/v1/models` lists.

```ini
[*]
ram = 24G
idle-unload = 30m

[qwen-27b]
model = /models/Qwen3.8-27B-UD-Q4_K_S.gguf
aliases = default, gpt-4o
reasoning-effort = medium
load-on-startup = true

[small]
model = /models/Qwen3.8-27B-UD-Q4_K_S.gguf
devices = 0
context = 16384
ram = 2G
temperature = 0.7
top-p = 0.8
max-tokens = 4096
```

A key is a model option without the dashes, with the value the option takes (`context`, `kv`,
`devices`, `chat-var` which may repeat, a switch as `true`/`false`, the request defaults). The
command line and the file share `options.rs`: one vocabulary, one check. Three keys exist only in
the file:

| Key | Meaning | Default |
| --- | --- | --- |
| `aliases` | more ids the model answers to, comma-separated | none |
| `load-on-startup` | `true`: loaded in the background when the server starts | `false` |
| `idle-unload` | how long the model stays loaded without a request: seconds, or a number with `s`, `m`, `h`; `never` | `never` |

Precedence, strongest first: the command line (a model option there holds for every model), the
model's section, `[*]`, the built-in defaults. `host` and `port` are command-line only; `--model`
and `--models-preset` exclude each other.

**`ram` depends on where it stands.** On the command line and in `[*]` it is the most RAM of the
server, all loaded models together. In a model's section it is that model's part, booked whole
(`Unit::ram`).

- Models without a part share what the parts leave (`Site::shared`). Each books only what it
  locks to run and the ordinary memory of its SSD cache buffers (`Budget::takes`,
  `Unit::ordinary`). Its engine's limit is what the others leave at its load, at most the shared
  room.
- The engines that share it are held below it together by the cap of the one watch over the
  machine (`PinnedRam::share_the_cap`, `Machine::set_cap`, set by `Loader::share_room` before and
  after every load and unload). Below the cap the expert tiers and checkpoints divide as without
  a limit. Engines with their own part stay outside the cap.
- A model that loads beside others checks its fixed bookings against its own limit only; the
  others' tiers make room at their next look.
- Without a server limit there are no parts: every model may hold up to its own `ram` or all the
  machine has, and loaded models share through the one watch ([Host memory](host-memory.md)).

**Beside loaded mixtures** (`load/mod.rs`, `make_room_beside`). On every CUDA device the load may
use where their expert tiers hold more than their hot sets (`ExpertPool::above_floors`), the VRAM
watch holds those users to their hot sets (`VramWatch::make_room`, a `RoomHold`) and waits up to
10 s for them to give the rest back between their steps, coldest experts first. The load plans
against what is free then; the holds end with the load. The new model's slots plan for what is
free plus what other tiers hold above their hot sets, and map only what is free
(`DeviceRegion::within`, `Slots::new`'s `now`); the rest comes as the others give it up. Test:
`tests/gpu/real_two_mixtures.rs`.

**Errors.** Nothing in the file is ignored. The server does not start, and names the file, line
and reason, for:

- an unknown key, a value the option does not take, a key before the first section;
- a key or section that stands twice, a section without `model`, a model file that does not
  exist, an id or alias two sections answer to, `model` or `aliases` in `[*]`;
- a model's `ram` above the server's, a `max-tokens` above the `max-tokens-limit` that holds for
  the same model;
- a llama-server name: the error names the Ares option that does the job (`ctx-size`: `context`;
  `tensor-split`: `shares`; `ctk`/`ctv`: `kv`; `chat-template-kwargs`: `chat-var`;
  `sleep-idle-seconds`: `idle-unload`; `alias`: `aliases`; the rest in `options::other_name`).

What only the devices or the file can say (a split the devices cannot do, a context that fits
nowhere) fails the load.

### A request and its model

`models.rs`.

- `model` is an id or alias. With several models anything else is a 404 `model_not_found` that
  lists the ids. A request that names none (missing, null, empty) gets the server's one model;
  with several it is a 400 that lists the ids. One rule, `routes::wanted`, for every route: the chat
  reader leaves the name empty, and `routes::model_of` and the routes that read `?model=` apply it.
- A server with one model serves it under every name (#284): harnesses name models as they like.
  `Models::acquire` and `Models::loaded` take the one entry, and the answer gives the model's id.
  Loads and unloads (`ask_load`, `ask_unload`) and `Models::preset` stay by name.
- A request holds the model while it runs. If the model is not loaded the request waits, behind a
  load already running. The answer names the model by its id whatever alias was used.
- A client that leaves while waiting gives up its place: a load nobody waits for is not started;
  one that has begun is finished and leaves the model loaded and idle.
- One task does every load and unload, one at a time, so what the devices report free is what the
  next load plans against.
- Of a load and an unload asked for by name the later one counts, whatever the model is doing.
  Each looks again whether there is a reason for it when it begins, under the lock that begins it.
- A model by name may need a download first, a step of its own beside the manager
  ([Models by name](models-by-name.md)).

### Making room

Nothing counts models. The loader plans as on the command line, against what the devices report
free and what the RAM limit leaves, and says "no room" before reading weights when:

- the estimate with the preset's context is more than a device has free; or
- a preset without a context fits less than the least context a device is chosen for (8192, or
  the model's own); or
- with a server RAM limit, the RAM left is less than the engine needs to run.

Then the model idle longest is unloaded and the load planned again, until it fits or no model is
left; then the load fails with the plan's words. A preset without a context gets what is free at
its load, less beside other models: presets that share a device should name `context` and `ram`.

A model serving requests is never unloaded under them. When only such models are loaded, the one
used least recently gives way: it takes no new requests (they wait behind the load and load it
again after), and it is unloaded when its running requests end. A load asked for by name
meanwhile brings it back after the other load, too. No request gets 503 because another model is
busy (decision 16 of the feature checklist). `/v1/models` shows it as `loading`
with `waiting for room: ...`. The cost: with requests for two models that cannot be loaded
together, the server alternates at the pace of its loads.

One request that holds a model while it waits for another (a System One batch over several
models) waits with `Models::acquire_beside`: when the load it waits for needs the room of a model
it holds, which gives way only once it is let go, or when a model it holds is to give way to
another client's load, the wait ends instead of lasting forever. The batch then lets its models
go and takes them one at a time, in the order the body first names them, except that a model
that is to give way to a load someone still waits for (`Models::gives_way`) comes last: taken
first, it would be unloaded and loaded again for the batch. Models that fit together are still
held together and run side by side (#387). Every name in the batch is checked before the first
load, so a batch with a model that is not served loads nothing. The batch holds its models by
their ids: two names of one model (an alias and the id) hold it once.

**Idle unload.** A model with `idle-unload` is unloaded when no request has held it for that long,
counted from the end of its last request (decision 19 of the feature checklist).

### What an unload releases

The engine is shut down (requests ended, threads joined) and dropped, with its pages, weights and
page-locked RAM. A device no other model uses is closed with its driver context, so a server with
nothing loaded holds no device memory.

- What other threads can hold a moment longer (Flash-Next's expert tiers, reached by the memory
  watches through a weak handle; the model, reached by the logging threads) carries a
  `ares_runtime::DropLatch`. The unload waits for it up to 30 s and logs the thread it went on, so
  the memory is back before the next plan (#157; test
  `the_models_memory_is_back_when_its_watches_say_it_is_gone` in `qwen4exp_runtime`).
- It does not wait when the engine's last handle did not go: a request that still holds it after
  the 5 s the unload gives requests, or a conductor stuck in a step.
- It compares what every device reports free before and after with what the model took at load,
  logs both, and warns when less came back. While the prompt cache is still being written, the
  devices' contexts stay open: the line says so, and there is no warning.

Without `--cache` the prefix cache does not outlive its model: its cells are VRAM pages and its
checkpoints page-locked RAM, and keeping them would keep the memory the unload is for. With
`--cache` what is worth keeping is written to the SSD, after the devices are free where `--ram` has
room for what only they hold, and a load of the same file with the same formats and split resumes
from there ([Prompt cache](prompt-cache.md)). Every load waits until it is written, before anything
is planned.

### Endpoints

| Endpoint | What it does |
| --- | --- |
| `GET /v1/models` | every preset in file order: `id`, `aliases`, `status` (`{"value": "unloaded" \| "loading" \| "loaded" \| "unloading" \| "failed", "reason"}`), `defaults` and `max_tokens_limit` ([API](api.md#the-defaults-of-a-models-requests)), and `created` and `context_length` once loaded |
| `POST /models/load` `{"model": id}` | queues the load, answers `{"success": true}` at once; a model that is being unloaded is loaded after that |
| `POST /models/unload` `{"model": id}` | no new requests; unloaded when running ones end; answers `{"success": true}` at once |
| `GET /models/sse` | Server-Sent Events: every model's state, then every change, as `{"model", "event": "model_status", "data": {"status", "reason"}}` |
| `GET /metrics?model=id` | one loaded model's statistics; `model` may be left out with one model |

Bodies, answers and events are llama-server's, except:

- a failure is a state of its own with its reason (llama-server writes `unloaded` with
  `failed: true` and an exit code, since its models are processes);
- a body member other than `model` is refused;
- the event stream starts with every model's state, so a late client knows where it is;
- no `args`, `progress` or download events.

Whether a load succeeded is in the list and the events, not the answer. An unload does not end
running requests; a forced unload is not built.

### Failures and the end

- A failed load leaves the model `failed` with its reason; every request that waited gets 503
  `model_load_failed`. Other models are untouched; the next request tries again.
- An engine whose device fails (`Engine::failure`, set by the conductor) takes no new requests, is
  unloaded when the failed requests let go, and is listed `failed` until a request loads it again.
  Models on other devices serve on. A stuck engine or lost devices restart the server
  ([above](#the-restart-in-place)).
- On the first signal the server stops, then unloads every model before exiting. A running load
  finishes only its weights: the loader is told (`Loader::stop`, `Models::stop_loads`) and the
  fill of the expert tiers that follows ends at its next turn (`Mixture::with_stop`). Nothing more
  is loaded, and a request waiting for an unloaded model is told the server stops
  (`Models::drain`). Loaded models serve running requests until the shutdown.

### Limits

- The plan cannot be asked without the load (the mixture's placement reads the devices itself),
  so the router finds the models that must go by trying: a model that fits nowhere has unloaded
  the idle ones and waited for the busy ones before it fails.
- Models are planned against free memory only.
- With a server RAM limit, the models' limits are parts booked at load. What they really hold
  they share through the one machine watch: expert tiers of all loaded models get the same as far
  as each can use it, checkpoints get the rest, and all give memory back when the machine needs
  it. That watch is the only way RAM passes between loaded models; nothing moves it by which model
  is in use. Without a server limit no model is unloaded for another's RAM.
- A model option on the command line must be UTF-8, paths included.

## The self-check

`ares --self-check quick|full` (#111, `selfcheck/`; for users
[self-check.md](../../user/self-check.md)) is the one mode that serves nothing: a check anyone can
run brings reports from machines never tested here.

`cli.rs` parses it as `Command::SelfCheck`. Its three options are command-line only
(`Scope::Command`). Of the others it takes only `--models-dir`, the machine's facts (`--ram`,
`--vram`, `--devices`) and the log options, from any source; any other option would change what is
measured. `main.rs` sets the VRAM cap as for a server, writes the log beside the report and runs
`selfcheck::run`:

| Step | File | What |
| --- | --- | --- |
| Machine | `machine.rs`, `drive.rs` | without opening a device: CUDA devices and links as `load/devices.rs` describes them, NVML's displays and other processes, `/sys` for the PCIe link and the NVIDIA module, `ares_vulkan::devices` (matched to CUDA by UUID), two `O_DIRECT` reads of the largest model file |
| Kernels | `kernels.rs` | the twin tests of the decode kernels (`crates/vulkan/tests/mmvq.rs`) through `ares-gpu` on every CUDA and Vulkan device: quantized activations bit for bit, every weight type against the CPU. No model needed. A Vulkan device is never destroyed (the process ends with `_exit`). `ares_vulkan::device_reports` adds the driver, subgroup range, f16 and f64, and why the engine cannot use a device |
| Models | `found.rs` | by metadata: `qwen35` with 64 blocks, `qwen4exp`, Flash-Next's MTP block (`qwen4exp-mtp`, or a `qwen4exp` file `MtpWeights::is_block_file` takes). A dense `qwen4exp` file is no mixture's role. The files the user docs name are tried first |
| Correctness | `correct.rs` | the synthetic `qwen35` model on each device and in both splits: a greedy continuation with `n_probs` from `/v1/completions`, read again through `ares_model::qwen35::Reference` once the devices are free; a token passes within a near tie and a bound on its log-probability |
| Benchmarks | `bench.rs`, `client.rs`, `text.rs` | each model served as `ares --model` would, one sequence, a fixed context; scenarios over HTTP on `127.0.0.1`, reading the replies' `timings`. Texts are made up and cut to size with `/tokenize` and `/detokenize` |

`serve.rs` serves one model (`Models::start` with the `DeviceLoader`, `serve_models` on a port
the system picks) and stops and unloads it with the times taken. Nothing of the check is in a
server's request path.
