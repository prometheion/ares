# Models and drafters by name

`--model qwen3.8-27b` names a model instead of a file (#125), and `--drafters mtp` or `dflash` a drafter by
its kind (#124; the last section). Four things make it: a table of what can
be fetched, a client that can reach nothing else, a directory that never holds an unchecked file under its
real name, and a recommendation by the loader's own planner. The first three are `ares-hub`
(`crates/hub`), which knows nothing of devices and is tested on the host against an HTTP server of its
tests; the last is `crates/server/src/recommend.rs`.

## The source table

`crates/hub/src/table/sources.rs` and `crates/hub/data/` are written by `tools/hub-table.py` from what
Hugging Face answers for pinned revisions: every file's path, size and sha256 (the LFS object's, from the
API), and from the headers of the files every tensor's name, dimensions and type. No value is typed by
hand. The tool is run at a release, after the revisions at its top were moved; `--check` compares.

`data/<model>.shape` holds the architecture's metadata and every tensor's name and dimensions,
`data/<model>.types` a line per quant with the tensors' types. `Named::header` makes a GGUF header of
both, and `Gguf::hollow` (`ares-gguf`) opens it over an anonymous mapping of the files' size that reserves no
memory: names, shapes, types and sizes are the files', the data reads as zeros. `Config::from_gguf`,
`Weights::load` and the plans run on it unchanged. A hollow model is planned with and never loaded.

What the files are like, looked up 2026-11-30:

- Unsloth's 27B `UD-IQ1_S`, `UD-IQ1_M`, `UD-IQ2_XXS`, `UD-IQ2_XS` and `UD-IQ2_S` carry no MTP block (851
  tensors instead of 866), and their `block_count` says 64 instead of 65.
- Parts of Flash-Next's quants are the same file: the n-gram table is the last part of nine quants in two
  versions (28.8 GB each), and of the three largest in a third (54.4 GB).
- Every quant of Qwen4-35B-A3B (revision 85a51187, looked up 2026-12-04; the same at 252c8a4e, where only
  the part with the MTP block changed) is two parts, the second the
  n-gram table alone: the same file for the fifteen quants up to `UD-Q4_K_XL` (IQ4_NL, 11.5 GB), for the
  three `UD-Q5_K_*` (Q5_1, 15.4 GB) and for `UD-Q6_K`, `UD-Q6_K_XL`, `Q8_0` and `UD-Q8_K_XL` (Q8_0, 21.8
  GB); BF16 is three parts. Every quant carries the MTP block; there is no DFlash drafter of it.
- `/resolve/<revision>/<path>` answers with a 302 whose `x-linked-etag` is the sha256, `x-linked-size` the size
  and `x-repo-commit` the revision; the target is a signed URL on a host of `hf.co`, which takes ranges.
- The F32 norms of a model are bit for bit the same in every quant, whoever made it; they differ in a
  finetune that trained them. Their sha256 (`Named::family`) tell which model a file is of.

## The client

`Hub` (`client.rs`) is `ureq` with rustls: blocking, as a load is. Mozilla's roots are compiled in
(`webpki-roots`), so a container without `ca-certificates` works and what the binary trusts does not depend on
the machine. It asks `https://huggingface.co`, follows redirects by hand (at most five) and only to
`huggingface.co`, its subdomains and those of `hf.co` on port 443. A request has `host`, `user-agent: ares`,
`accept`, `accept-encoding: identity` and `range`. No option and no variable changes any of it: no
proxy, no token, no other host. `Hub::hugging_face` is called in `main` alone (a test reads the sources for
it), and a loader without a `Hub` (the self-check, tests, examples) cannot fetch.

The first 302's three headers are compared with the table before a byte is read: a source that no longer
has the file is an error by name, not a failed checksum 80 GB later.

## The models directory

```text
<models-dir>/unsloth/Qwen3.8-27B-GGUF/
  Qwen3.8-27B-UD-Q4_K_XL.gguf                     a file, under the path its repository has it
  Qwen3.8-27B-UD-Q4_K_XL.gguf.sha256              its marker: sha256, bytes, time of change
  Qwen3.8-27B-UD-Q4_K_XL.gguf.2a5f3565f39c.part   a download that goes on
  Qwen3.8-27B-UD-Q4_K_XL.gguf.2a5f3565f39c.part.synced   how much of it is known to be on the drive
  recommended                                     the quant Ares chose, and why
```

- A file is **ready** when its marker names the table's sha256 and the file's own size and time of change:
  then nothing of it is read. Without a marker (placed by hand, changed, a crash between the rename and
  the marker) it is hashed once, and is refused by name if it is another file. It is never overwritten
  or deleted, also where it got its name while the download of it ran.
- A **download** goes to the part, whose name carries the sha256, and gets the file's name by `rename` after the
  sha256 of all of it was compared and it was synced. A wrong sum empties the part and fetches the file
  from the start once more; a second one deletes the part and is the error. A part of another sha256 (the
  table changed) is not continued.
- The part is **synced** every 256 MiB or 30 s, and then its length is written to `<part>.synced` (a temporary
  name, synced, renamed). A start cuts the part back to that length: after a loss of power the tail of a
  file can be zeros, which the checksum would find only at the end of the download. The side file is written
  before the part is emptied or cut, so it never says more than the drive has. A download that ends in order
  (an error, a stop) syncs all of it, so a start after it fetches no byte twice. After a sync that failed
  nothing more is noted.
- The part is **locked** while it is written; a second process is told. After the lock the part must still
  be the file of its name: another process may have renamed it between the opening and the lock.
- **Ranges**: the first is 64 MiB, the next as much as the rate so far brings in 60 s (16 MiB to 4 GiB), each
  with a new `resolve`, since the signed URL expires. A cut range keeps what came.
- **Outages**: as long as nothing of a file is there, five failures in a row end it, so a machine without
  the network is told within seconds. Once a byte of it came, or its part was there at the start, or another
  file of the same download came, it tries for 30 minutes without a new byte, with waits of 1 s that double to
  60 s (the numbers are in `Pace`, the log says them). An optional file (`Hub::optional`: a drafter, the
  self-check's 0.8B) does not wait so for a part of an earlier start alone, only once a byte came in this
  fetch: without the network the model loads without its drafter, and the self-check goes on, within seconds. A byte is new when the part was never so long. A wrong
  certificate is an outage too then (a portal in place of the host); a status such as 404, a redirect elsewhere
  and another file under the name still end it at once.
- A request runs on a **thread of its own** that hands over what comes, so a stop ends a wait, a connect or a read
  that hangs within 50 ms. Whatever ends a download, `Progress::Kept` says how much stays and where.
- A file whose bytes are ready under another name is **hard-linked**; the **free space** for everything
  else is checked before the first byte, with 1 GiB to spare.

It is the data directory and not the cache directory: 80 GB a user asked for should not go with
`rm -rf ~/.cache`.

## Fetching beside the manager

A download takes minutes to hours, and the manager of the models does one load or unload at a time. So it
is no part of a load: when a model's turn comes and `Loader::fetches` says that files are missing, its entry
is `Fetching`, a task of its own runs `Loader::fetch`, and the manager goes on with the others. When it has
ended, the model takes its place in the line of loads. One fetch runs at a time. The status stays
`loading`, with what is fetched as the reason. A request that goes away does not end a download; a stop does
at once, and the server exits when the part is synced and the log said what is kept.

`load/fetch.rs` decides the quant, refuses what no load would do (the options, over the hollow header; a
machine that does not run the model) before the first byte, says what it fetches and calls `ares_hub::fetch`.
Over the hollow header a mixture's block in the model file counts as drafting and is read at the load (the
header has no file to open; Qwen4 35B-A3B's quants carry their block).
`names.rs` is everything that looks at the disk alone: what a name means, which quant, where the file
is, what is missing. `load` resolves a name with it and refuses what is not there.

## `ares setup`

`crates/server/src/setup/` (#125): a mode of the server, as the self-check is, with the server's own steps
behind a trait (`Steps`: the survey, the fetch, the load) and the dialogue over lines in and out (`Terminal`),
so that a test scripts the one and fakes the other. The survey is `Machine::survey` and `recommend`, the
same as a server's first start makes (the drive is not measured, so a drive is slow only where it turns).
The fetch is `Loader::fetch` of a `DeviceLoader` with the one client there is, made by `main`, and its
progress on the terminal is the size of the part on the disk, read once a second. The load is a `Models` of
that loader, `Decide`: it writes the drafter in four and two bits and chooses it, as the first start of a
server would, and is unloaded. What was chosen is read from the `.choice` files it wrote.

What was begun (`Dir::begun`) is offered first, so a setup killed in a download, in the writing of the drafter
or before the preset goes on where it was: the parts, the download of the drafter and its written levels are
where any fetch or load finds them. The preset is written to a name of its own and linked to its name, which
fails where a file is there; so a file is never changed, and none is half written. It always names the quant,
so that a later Ares that would recommend another fetches nothing new.

## The recommendation

`recommend.rs` asks the planner about every quant: for a dense model (by its architecture, or a `qwen4exp` header without experts) `Planning` of `load/dense.rs`, which
works on `DeviceFacts` and so decides a load and an outlook with the same code; for the mixture the
placement of `ares-model` (`place_for`, `page_parts_for`, `step_rows_for`), the rule of the indexer's keys (`plan::key_pages`)
and the context that follows the RAM (`plan::KvRam`, with the RAM the recommendation counts as the limit), whose K and V
come off the RAM the tier of experts is counted with.
What a load measures has a nominal stand-in: two devices that share every layer get the faster one as
the mixer and half the recurrent heads each. The facts are the driver's and NVML's, without a device being
opened: free memory less the reserve of a device that others use, or the cap of `--vram`, less 256 MiB for
a context that is not there yet; memory this process holds counts as free, since the models it holds can be
unloaded. The MTP block is counted as a fetched one is kept, in Q4, where the file has none.

The rules are in [`docs/user/models.md`](../../user/models.md#models-by-name). Their numbers (131072 and the
other rungs, 4 bits, nothing above the 8-bit quants, 90 % of the experts beside the K and V of the
planned context, three quarters of the RAM, 500 MB/s for a slow drive)
are judgement; whether they hold on other machines is owed a measurement. The choice is kept in
`recommended` before the download begins, so that a start after a cut one, on a machine with other
programs running, goes on with the same quant.

## The drafters

`load/drafters.rs` decides, before a device is opened, which file each drafter of a load is. A drafter is
the block of the model file, a file the operator named, or the model's **official** one
(`Named::mtp`, `Named::dflash`), which belongs to every file of the model's family: `table::family` compares
the sha256 of the norms (`Named::family`), so every quant, and a finetune that left the norms, gets it, and a
model that has other norms never does (`--drafters mtp` refuses it by name). For a model by name the default is
`mtp` where the table says so (`Named::mtp_by_default`, true for every model of the table), else none.
A mixture's block by default is weighed at its first load with a setup (`speculation.md`, "The
policy"). `tools/hub-table.py` refuses true where the family's quant at the table's revision carries
another block than `Named::mtp`. `ares setup` writes `drafters = none` where the field is false and no `drafters` key where it is
true, so that the preset loads as the model by name does (a mixture's first load with a setup weighs
its block, which a named `drafters = mtp` would skip).

**An older block, and the files of an older revision.** The 35B's table names unsloth's quants and
block of 252c8a4e (2026-12-07), and takes the quants of 85a51187 too: `File::older` holds, for a path,
the sha256s it had at the older revisions at the same size (`older_revisions` of
`tools/hub-table.py`; one file of each quant, the one with the block), and `File::is` accepts either. A
download made before is then ready by its marker, or hashed once and marked with the sha256 it has
(`dir.rs`, `fetch.rs`), and is never `NotTheFile`; what is missing is fetched at the table's revision.
`Named::older_mtp` holds a norm of each older block (`blk.40.nextn.enorm.weight`, read by the tool at
each older revision). By name, a file with an older block drafts with none by default
(`older_by_default` in `load/drafters.rs`: the older block was measured slower than none on one 12 GiB
card), and the plan says so with the remedies: move the file away so that a load by name fetches the
quant at the table's revision, or name the new block's file with `--drafters FILE`. As where a block by
default does not pay, `--window` and `--draft-vocab` are then dropped from the load with a warning, not
refused. Asked for
(`--drafters mtp`, or a named file with the older block), `older_block` says once in the plan that
the block which drafts is an older one, and it drafts as it is. A file named always wins.

**Written smaller.** `ares_model::drafters` writes any of them in Q4 and in Q2 as a file of its own that the
loaders take as they take every other. The weights it makes smaller:

| | Q4 | Q2 |
| --- | --- | --- |
| the 27B's MTP layer, a DFlash drafter: every matrix | Q4_K | Q2_K |
| Flash-Next's MTP block: the experts' gate and up | Q4_K | Q2_0 |
| the experts' down, whose rows of 640 are no whole blocks of 256 | Q4_0 | Q2_0 |

Norms, vectors, and Flash-Next's dense matrices (97 of 2647 MiB) stay, and so does a matrix that takes as few bits
already. The encoders are in `ares-quant` (`encode.rs`): `Q4_K` and `Q2_K` are ggml's byte for byte, `Q2_0` is
Strata's search of 17 scales for the least squared error; ggml's own `Q2_0` takes the largest magnitude as the
scale and never uses the level +2. The work is cut by rows among the machine's threads. A file is written by
`ares_gguf::Writer` under a temporary name, synced, opened again and compared with its source (the directory,
every copied tensor whole, 64 rows of every other through the CPU reference) and then renamed, so no file under
its name is half or wrong. Only after both are there is the download removed. What a killed writer left is
removed by the next one: the temporary file is locked while it is written.

```text
<models-dir>/drafters/
  <model>-mtp-<source>-q4.gguf, -q2.gguf    what is chosen from; afterwards the one that is kept
  <model>-mtp-<source>.choice               what is kept, with the numbers it was chosen by
  <model>-mtp-<source>.<setup>.held         what loaded without a decision with one setup, and why
  download/<repository>/<file>              a drafter while it comes; removed when both are written
```

`<model>` is the fingerprint of the model file (16 digits; how many drafts are right depends on the quant that is
drafted for), `<source>` the first 12 digits of the table's sha256, of the fingerprint of the file named, or for
the block in the model file of a digest of the block itself (`Full::digest`: its tensors' names and sizes, the
small ones whole, samples of the others). The file's fingerprint samples the whole file, and a quant whose block
alone was replaced (the 35B's of 85a51187 and 252c8a4e: the same size and header) keeps it; so the files, the
choice and the verdicts of one block are never taken for the other's. Each file says in its metadata (`ares.drafter.*`) what it is of and by which encoders
(`ENCODER`); one that says something else is made again, and so is a choice of other encoders. A kept file that
is gone is made again by itself (a download is fetched again): the choice holds, and nothing is measured.

**Chosen by measurement** (`decide`, `load/acceptance.rs`). The first load of a model with a drafter loads the
model with each candidate in turn, by the loader and with the operator's options, and counts the drafts that are
right. So nothing is planned for a drafter that is not there, the kept one's plan is its own, and no device
part knows of any of this. The baseline comes first: the drafter as it is, or of a download Q4 (Q8_0 is not
kept). Then Q2 and then Q4; the first that gets at least 97 % of the baseline's right drafts of three is kept
and is the one that is loaded. None: the baseline is loaded again. The numbers:

- The measure is `E = a1 + a1 a2 + a1 a2 a3`, the right drafts of a chain of three, with `a_k` the share of the
  drafts at place `k` that are right when those before them are.
- A model that serves cannot be asked for it: it takes a drafter's drafts as far as they pay, and from a drafter
  that is less sure fewer, the sure ones, whose acceptance is as high as before; and the n-gram drafter drafts
  beside it. So `Runtime::measure_drafts` makes every window carry three drafts of the one drafter, whatever
  they cost, and nothing else drafts. Prices are aged afterwards.
- Eight fixed questions (German and English, prose, code, JSON; half of them thought about first), two at once,
  192 tokens each, the most probable token, no prompt cache; until 500 chains are tested or 45 s are over.
  A question not thought about takes the level of `--reasoning-effort` out of its prompt, as a client's request
  that turns thinking off does (`reasoning::thinking_variables`): Qwen4's template refuses `enable_thinking`
  false beside a level, and until 2026-12-13 every measurement of a preset with `reasoning-effort = high` failed.
  The text does not depend on the drafter, so the candidates are compared on the same texts: those the baseline
  was measured on.
- A row of a window that the model left (an expert that is on the drive) tests no draft: with Flash-Next and little RAM
  the second and the third draft are tested by fewer chains, and the number is less sure; the log says how many.
- Fewer than 100 chains say nothing: the baseline is kept, so that it is not tried at every start. A baseline that
  does not load (too large for the cards), a candidate that does not load, and a measurement that fails leave it
  undecided: the model is served with what loaded. Where why is the drafter's own (`Blame`, below), that is kept
  with the reason in a `.held` file of the setup (the devices, the limits, the context and the options of
  drafting, as the weigh's `.pays` files are, `setup`), so the next load with that setup takes it without
  measuring (#231: measured again at every load, two minutes each). Another setup decides for itself (the drafter
  as it is that did not fit at 262,144 tokens may at 131,072), and nothing is removed. A stop is no result:
  nothing is written, and the next load measures.
- A load that fails with its drafters, whatever the reason, is loaded again without them, with the error in the
  log (`load`): a drafter is never the reason a model is not served. A load that fails without them fails (the
  trunk is at fault, and nothing of the drafter is written), and a lack of room beside another model is made
  room for, as before. Where no form of a drafter loaded and the model then loads without it, `none` is held for
  the setup where the failure is the drafter's own, and later loads with it leave the drafter out and say so. A
  baseline that loaded and was measured and then does not load again writes nothing.
- **Whose a failure is** (`Blame`, #302). Only the drafter's own failure keeps a verdict: the plan's estimate does
  not fit it, its files are refused, or it fails at set-up on devices that held what the plan assumed. The room a
  plan may take of each device (`vram::rooms`, by NVML, as the plan reads it) is read before every load with a
  drafter and again once a failed load has given its memory back; a device with less room by more than
  `ROOM_NOISE` (an eighth of the headroom) lost it to other programs, and the out-of-memory says nothing of the
  drafter (#302's case: the desktop's share of a 16 GB card under `--vram 14.8G`). Where the room cannot be read
  (no NVML, Vulkan), a failure is the drafter's: the retry at the next start covers a failure of the moment, and
  keeping nothing would load every form again at every load. A measurement that fails (the chat template's
  error of 2026-12-09) keeps nothing, and the next load measures again.
- **Held verdicts are tried again once per server start**: the server's loader (`Mode::Decide`) skips a `.held`
  file it has not tried in this process (`RETRIED`) and measures as at a first load; the drafter that loads then
  removes it. One kept in this process counts as tried. Deleting a `.held` file tries again at once.
- **What a load left out is said**: `Loaded::drafting` lists the drafters the model drafts with and those left
  out with why (a dense file's block under a layer split, which the load takes as it is, among the first); `/props` shows them (`drafters`), `/metrics` counts them (`ares_drafters_active`,
  `ares_drafters_left_out` for those `--drafters` names), and every load that leaves out a named drafter warns.

With `mtp` and `dflash` both open each is chosen by itself, and then both are loaded. The self-check and
`ares_server::load` (tests, examples) use what was kept (of a download that
nothing was chosen of yet, Q4) and write and measure nothing (`Mode::UseKept`, none).

**When it cannot be had.** No network, a wrong checksum, a source with another file: the model is loaded without
that drafter, with the reason and the place for the file in the log, and `--window` and `--draft-vocab` are left out
of that load when nothing drafts. Too little disk is refused with the numbers (the download, and as much again
for what is written of it). A block that is there and cannot be written smaller (no directory, no room) is used as
it is. A stop ends the fetch, the writing and the choice, and no load follows; the part of a download stays, and the
next start goes on from it. What the options ask that no load would do is refused before anything is fetched or
written (`drafters::check`: the loader's own check, with a drafter that is only promised); what depends on the
devices, such as one that is not there, is refused by the load behind it.

A trial is the operator's whole load, its store of the prompt cache on SSD included (the questions are asked with
`cache: false`, so nothing is written to it): the chosen drafter's trial is the load that stays.

Not built: the files are kept for one model file, so another quant of the same model fetches the drafter again.
What it took is in [experiments/speculation.md](../experiments/speculation.md#the-drafters-in-four-and-two-bits-chosen-at-load-measured-2026-12-01).
