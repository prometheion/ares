# Models and drafters by name

`--model qwen3.8-27b` names a model instead of a file, and `--drafters mtp` or `dflash` names a
drafter by its kind ([The drafters](#the-drafters)). Four things make it:

| Piece | Where |
| --- | --- |
| A table of what can be fetched | `ares-hub` (`crates/hub`) |
| A client that can reach nothing else | `ares-hub` |
| A directory that never holds an unchecked file under its real name | `ares-hub` |
| A recommendation by the loader's own planner | `crates/server/src/recommend.rs` |

`ares-hub` knows nothing of devices and is tested on the host against an HTTP server of its
tests.

## The source table

`crates/hub/src/table/sources.rs` and `crates/hub/data/` are written by `tools/hub-table.py`
from what Hugging Face answers for pinned revisions: every file's path, size and sha256 (the LFS
object's, from the API), and from the files' headers every tensor's name, dimensions and type.
No value is typed by hand. The tool is run at a release, after the revisions at its top were
moved; `--check` compares.

- `data/<model>.shape` holds the architecture's metadata and every tensor's name and dimensions;
  `data/<model>.types` a line per quant with the tensors' types.
- `Named::header` makes a GGUF header of both, and `Gguf::hollow` (`ares-gguf`) opens it over an
  anonymous mapping of the files' size that reserves no memory: names, shapes, types and sizes
  are the files', the data reads as zeros. `Config::from_gguf`, `Weights::load` and the plans run
  on it unchanged. A hollow model is planned with and never loaded.

**What the files are like** (at the table's revisions):

- Unsloth's 27B `UD-IQ1_S`, `UD-IQ1_M`, `UD-IQ2_XXS`, `UD-IQ2_XS` and `UD-IQ2_S` carry no MTP
  block (851 tensors instead of 866), and their `block_count` says 64 instead of 65.
- Muse Glimmer 1.5 30B has 15 quants (its NVFP4 file has extra `.scale` tensors that the loader
  does not take), no MTP block and a DFlash drafter of its own (`Named::dflash`).
- Some of Flash-Next's quants share a file: the n-gram table is the last part of nine quants in
  two versions (28.8 GB each), and of the three largest in a third (54.4 GB).
- Every quant of Qwen4-35B-A3B is two parts, the second the n-gram table alone: the same file for
  the fifteen quants up to `UD-Q4_K_XL` (IQ4_NL, 11.5 GB), for the three `UD-Q5_K_*` (Q5_1,
  15.4 GB) and for `UD-Q6_K`, `UD-Q6_K_XL`, `Q8_0` and `UD-Q8_K_XL` (Q8_0, 21.8 GB); BF16 is
  three parts. Every quant carries the MTP block; there is no DFlash drafter of it.
- The same repository's `engram/` folder holds the table alone in four types (`*.gguf_file`, so
  that no tool that scans for models takes them): `Named::tables`, each by its type. A quant
  whose last file holds only its table says so (`Quant::table`), and a load that names another
  table (`--ngram-table`) fetches `Quant::files_with`: the quant without that file, and the
  table of the type if it is named by type. `tools/hub-table.py` reads which quants and which
  files from their headers.
- `/resolve/<revision>/<path>` answers with a 302 whose `x-linked-etag` is the sha256,
  `x-linked-size` the size and `x-repo-commit` the revision; the target is a signed URL on a host
  of `hf.co`, which takes ranges.
- A model's F32 norms are bit for bit the same in every quant made of the same weights, whoever
  made it; a finetune that trained them differs. Their sha256 (`Named::family`) tell which model a
  file is of. A repository may have quants of two versions of the weights: Muse Glimmer's
  UD-Q4_K_XL is made of others than its other quants, so its family has two sets of norms.
  `tools/hub-table.py` reads the norms of every quant.

## The client

`Hub` (`client.rs`) is `ureq` with rustls, blocking as a load is.

- Mozilla's roots are compiled in (`webpki-roots`), so a container without `ca-certificates`
  works and what the binary trusts does not depend on the machine.
- It asks `https://huggingface.co` and follows redirects by hand (at most five), only to
  `huggingface.co`, its subdomains and those of `hf.co`, on port 443.
- A request has `host`, `user-agent: ares`, `accept`, `accept-encoding: identity` and `range`. No
  option or variable changes any of it: no proxy, no token, no other host.
- `Hub::hugging_face` is called in `main` alone (a test reads the sources for it); a loader
  without a `Hub` (the self-check, tests, examples) cannot fetch.
- The first 302's three headers are compared with the table before a byte is read: a source that
  no longer has the file is an error by name, not a failed checksum 80 GB later.

## The models directory

```text
<models-dir>/unsloth/Qwen3.8-27B-GGUF/
  Qwen3.8-27B-UD-Q4_K_XL.gguf                     a file, under the path its repository has it
  Qwen3.8-27B-UD-Q4_K_XL.gguf.sha256              its marker: sha256, bytes, time of change
  Qwen3.8-27B-UD-Q4_K_XL.gguf.2a5f3565f39c.part   a download that goes on
  Qwen3.8-27B-UD-Q4_K_XL.gguf.2a5f3565f39c.part.synced   how much of it is known to be on the drive
  recommended                                     the quant Ares chose, and why
```

It is the data directory, not the cache directory: 80 GB a user asked for should not go with
`rm -rf ~/.cache`.

| Rule | What |
| --- | --- |
| Ready | A file is ready when its marker names the table's sha256 and the file's own size and time of change; then nothing of it is read. Without a marker (placed by hand, changed, a crash between rename and marker) it is hashed once and refused by name if it is another file. It is never overwritten or deleted, also where it got its name while its download ran. |
| Download | goes to the part, whose name carries the sha256, and gets the file's name by `rename` after the whole sha256 was compared and the part synced. A wrong sum empties the part and fetches once more from the start; a second deletes the part and is the error. A part of another sha256 (the table changed) is not continued. |
| Synced | every 256 MiB or 30 s, then its length is written to `<part>.synced` (temporary name, synced, renamed). A start cuts the part back to that length: after a power loss a file's tail can be zeros, which the checksum would find only at the end. The side file is written before the part is emptied or cut, so it never says more than the drive has. A download that ends in order (an error, a stop) syncs all of it, so the next start fetches no byte twice. After a failed sync nothing more is noted. |
| Locked | while written; a second process is told. After the lock the part must still be the file of its name: another process may have renamed it between opening and lock. |
| Ranges | the first is 64 MiB, the next as much as the rate so far brings in 60 s (16 MiB to 4 GiB), each with a new `resolve`, since the signed URL expires. A cut range keeps what came. |
| Outages | While nothing of a file is there, five failures in a row end it, so a machine without the network is told within seconds. Once a byte of it came, or its part was there at the start, or another file of the same download came, it tries for 30 minutes without a new byte, waiting 1 s doubling to 60 s (`Pace`; the log says the numbers). A byte is new when the part was never that long. A wrong certificate then counts as an outage too (a portal in place of the host); a status such as 404, a redirect elsewhere and another file under the name still end it at once. |
| Optional files | `Hub::optional` (a drafter) waits so only once a byte came in this fetch, not for an earlier start's part alone: without the network the model loads without its drafter. |
| Files nobody asked for | `Hub::unasked` (a drafter by default, `FETCH_LIMIT` 5 minutes): one try, 5 s to connect, 10 s for an answer, 15 s for a connection that broke. After a twentieth of the limit the rate decides: a download that would end behind the limit is given up (`FetchError::TooSlow`) and its part stays. The failure is remembered (`UNFETCHED`), so the process does not try again. `ares setup`, whose user watches the download, waits as for a named one (`DeviceLoader::patient`). |
| Own thread | A request runs on a thread of its own that hands over what comes, so a stop ends a hanging wait, connect or read within 50 ms. Whatever ends a download, `Progress::Kept` says how much stays and where. |
| Links and space | A file whose bytes are ready under another name is hard-linked; free space for everything else is checked before the first byte, with 1 GiB to spare. |

## Fetching beside the manager

A download takes minutes to hours, and the model manager does one load or unload at a time, so a
fetch is no part of a load.

- When a model's turn comes and `Loader::fetches` says files are missing, its entry is `Fetching`,
  a task of its own runs `Loader::fetch`, and the manager goes on with the others. When it ends,
  the model takes its place in the line of loads.
- One fetch runs at a time. The status stays `loading`, with what is fetched as the reason.
- A request that goes away does not end a download; a stop does at once, and the server exits
  when the part is synced and the log said what is kept.

`load/fetch.rs` decides the quant, refuses before the first byte what no load would do (the
options, over the hollow header; a machine that does not run the model), says what it fetches and
calls `ares_hub::fetch`. Over the hollow header a mixture's block in the model file counts as
drafting and is read at load (the header has no file to open; Qwen4 35B-A3B's quants carry their
block). `names.rs` is everything that looks at the disk alone: what a name means, which quant,
where the file is, what is missing. `load` resolves a name with it and refuses what is not there.

## `ares setup`

`crates/server/src/setup/`: a mode of the server, as the self-check is. The server's own steps
sit behind a trait (`Steps`: survey, fetch, load) and the dialogue runs over lines in and out
(`Terminal`), so a test scripts the one and fakes the other.

| Step | How |
| --- | --- |
| Survey | `Machine::survey` and `recommend`, as a server's first start makes them (the drive is not measured, so a drive counts as slow only where it spins) |
| Fetch | `Loader::fetch` of a `DeviceLoader` with the one client there is, made by `main`; its progress on the terminal is the part's size on disk, read once a second |
| Load | a `Models` of that loader in `Decide` mode: it writes the drafters in four and two bits and measures which form of each is kept and which of them draft, as a server's first start would, and is unloaded. What it chose is read from the `.choice` and `.lineup` files it wrote. |

- What was begun (`Dir::begun`) is offered first, so a setup killed in a download, in writing the
  drafter or before the preset goes on where it was.
- The preset is written to a name of its own and linked to its name, which fails where a file is
  there: a file is never changed or half written. It always names the quant, so a later Ares that
  would recommend another fetches nothing new.

## The recommendation

`recommend.rs` asks the planner about every quant:

| Model | Planner |
| --- | --- |
| Dense (by architecture, or a `qwen4exp` header without experts) | `Planning` of `load/dense.rs`, which works on `DeviceFacts` and so decides a load and an outlook with the same code |
| Mixture | `ares-model`'s placement (`place_for`, `page_parts_for`, `step_rows_for`), the indexer keys' rule (`plan::key_pages`) and the context that follows the RAM (`plan::KvRam`, with the RAM the recommendation counts as the limit), whose K and V come off the RAM the expert tier is counted with |

- What a load measures has a nominal stand-in: two devices that share every layer get the faster
  one as the mixer and half the recurrent heads each.
- The facts are the driver's and NVML's, without opening a device: free memory less the reserve
  of a device others use, or the `--vram` cap, less 256 MiB for a context not there yet. Memory
  this process holds counts as free, since its models can be unloaded.
- The drafters are counted as a load decides without a measurement (`drafters_of`): the MTP block as
  a fetched one is kept, in Q4, where the file has none; a DFlash drafter where the model has no
  block, on one device, where it leaves a useful context (`USEFUL_CONTEXT`). A DFlash drafter that may
  join a block is not counted: a load takes it only where it leaves that context.
- The choice is kept in `recommended` before the download begins, so a start after a cut one, on
  a machine with other programs running, goes on with the same quant.

The rules are in [`docs/user/models.md`](../../user/models.md#models-by-name). Their numbers
(131072 and the other rungs, 4 bits, nothing above the 8-bit quants, 90 % of the experts beside
the K and V of the planned context, three quarters of the RAM, 500 MB/s for a slow drive) are
judgement, not measurement; whether they hold on other machines is not measured.

## The drafters

`load/drafters.rs` decides, before a device is opened, which file each drafter of a load is. A
drafter is the model file's block, a file the operator named, or the model's **official** one
(`Named::mtp`, `Named::dflash`).

- **Family.** The official drafter belongs to every file of the model's family: `table::family`
  compares the sha256 of the norms (`Named::family`), so every quant, and a finetune that left the
  norms, gets it, and a model with other norms never does (`--drafters mtp` refuses it by name).
- **Default.** Without `--drafters` a model may draft with every drafter it has (`wanted`): the MTP
  block where the table says so (`Named::mtp_by_default`, false for Muse Glimmer, which has none), or
  for a file of a model the table does not know where the file carries one; and the official DFlash
  drafter (`Named::dflash`), but under a layer split. Which of them draft is measured at the first
  load with a setup ([Chosen by measurement](#chosen-by-measurement)). `Named::dflash` is empty where
  the drafter's makers state no licence (the 35B's), so such a drafter is never fetched.
  `tools/hub-table.py` refuses `mtp_by_default` where the family's quant at the table's revision
  carries another block than `Named::mtp`.
- **Setup's preset.** `ares setup` writes no `drafters` key for a model with a drafter to draft with
  (`Named::drafts_by_default`, all of the table), so the preset loads as the model by name does; a
  named list would skip the comparison. It writes `drafters = none` for one without.

**An older block, and files of an older revision.** The 35B's table names unsloth's quants and
block of revision 252c8a4e and takes the quants of 85a51187 too (the same files but for the part
with the MTP block).

- `File::older` holds, for a path, the sha256s it had at older revisions at the same size
  (`older_revisions` of `tools/hub-table.py`; one file of each quant, the one with the block), and
  `File::is` accepts either. An earlier download is ready by its marker, or hashed once and marked
  with its sha256 (`dir.rs`, `fetch.rs`), and is never `NotTheFile`; what is missing is fetched at
  the table's revision.
- `Named::older_mtp` holds a norm of each older block (`blk.40.nextn.enorm.weight`, read by the
  tool at each older revision).
- By name or by a file of the model's family, a file with an older block drafts with none by
  default (`older_by_default`: the older block measured slower than none on one 12 GiB card). The
  plan says so with the remedies: by name, move the file away so a load fetches the quant at the
  table's revision; by file, update the file or fetch it again at that revision; or name the new
  block's file with `--drafters FILE`. As where a default block does not pay, `--window` and
  `--draft-vocab` are then dropped from the load with a warning, not refused.
- Asked for (`--drafters mtp`, or a named file with the older block), `older_block` says once in
  the plan that the drafting block is an older one, and it drafts as it is. A named file always
  wins.

### Written smaller

`ares_model::drafters` writes any drafter in Q4 and in Q2, as a file of its own the loaders take
like any other.

| Weights | Q4 | Q2 |
| --- | --- | --- |
| the 27B's MTP layer: every matrix | Q4_K | Q2_K |
| a DFlash drafter: transformer matrices | Q4_K | Q2_K |
| a DFlash drafter: selector tables and gate, and dynamic convolution projections | Q8_0 at most | Q8_0 at most |
| Flash-Next's MTP block: the experts' gate and up | Q4_K | Q2_0 |
| the experts' down, whose rows of 640 are no whole blocks of 256 | Q4_0 | Q2_0 |

- Norms, vectors and Flash-Next's dense matrices (97 of 2647 MiB) stay, as does a matrix already
  at as few bits. The selector's tables and gate and the convolution projections of a DFlash
  drafter steer discrete draft picks; cutting them to Q4_K and Q2_K gave 0.86 and 0.17 right drafts
  of three against 1.82 for the source, and Q8_0 gave 1.81 at Q4 and 1.69 at Q2 (a DFlash drafter's
  encoder number is 2; an MTP block's stays 1, so its files are not made again for this).
- The encoders are in `ares-quant` (`encode.rs`): `Q4_K` and `Q2_K` are ggml's byte for byte;
  `Q2_0` is Strata's search of 17 scales for the least squared error (ggml's own takes the largest
  magnitude as the scale and never uses the level +2). The work is cut by rows among the
  machine's threads.
- A file is written by `ares_gguf::Writer` under a temporary name, synced, opened again and
  compared with its source (the directory, every copied tensor whole, 64 rows of every other
  through the CPU reference), then renamed: no file under its name is half or wrong. The download
  is removed only after both are there. The temporary file is locked while written, so the next
  writer removes what a killed one left.

```text
<models-dir>/drafters/
  <model>-mtp-<source>-q4.gguf, -q2.gguf    what is chosen from; afterwards the one that is kept
  <model>-mtp-<source>.choice               what is kept, with the numbers it was chosen by
  <model>-mtp-<source>.<setup>.held         what loaded without a decision with one setup, and why
  <model>.<setup>.lineup                    which drafters draft with one setup, with the numbers
  download/<repository>/<file>              a drafter while it comes; removed when both are written
```

- `<model>` is the model file's fingerprint (16 digits; how many drafts are right depends on the
  quant drafted for). It samples the whole file, yet a quant whose block alone was replaced (the
  35B's of 85a51187 and 252c8a4e: same size and header) keeps it.
- `<source>` is the first 12 digits of the table's sha256, of the named file's fingerprint, or for
  the model file's block a digest of the block itself (`Full::digest`: its tensors' names and
  sizes, small ones whole, samples of the others). So the files, choice and verdicts of one block
  are never taken for another's.
- Each file says in its metadata (`ares.drafter.*`) what it is of and by which encoders
  (`Kind::encoder`: 1 for an MTP block, 2 for a DFlash drafter); one that says something else is
  made again, and so is a choice of other encoders.
  A kept file that is gone is made again by itself (a download is fetched again): the choice
  holds and nothing is measured.
- Files are kept per model file, so another quant of the same model fetches the drafter again.

### Chosen by measurement

`load/drafters/survey.rs` is what a first load measures, as one plan (`Asks`) with one limit
(`survey::LIMIT`, 8 minutes) and one line in the log that says what is measured, the limit and how to
skip it (`announced`). It loads and measures through a trait (`Bench`), so the tests decide over
made-up speeds, sizes and times.

- **The time.** The limit begins once the first load, which is a load's own, has ended. The load of
  what is chosen is set aside, and nothing is begun that would not end in time by what the one before
  it took. The forms have half of it where lineups are compared after them.
- **Nothing is planned** for a drafter that is not there, the chosen one's plan is its own, and no
  device part knows of this: each trial is the operator's whole load.

**First the form of each drafter** (`choose_forms`, `load/acceptance.rs`). The drafters nothing was
chosen of are loaded together, so one load tells of both; where they do not fit together, each alone.

1. The baseline: the drafter as it is, or Q4 of a download (Q8_0 is not kept).
2. Q2, then Q4. The first that gets at least 97 % of the baseline's right drafts of three is kept.
   None: the baseline.

| Rule | What |
| --- | --- |
| The measure | `E = a1 + a1 a2 + a1 a2 a3`, the right drafts of a chain of three, `a_k` the share of drafts at place `k` that are right when those before are |
| Forced drafts | A serving model cannot be asked: it takes drafts only as far as they pay, fewer and surer ones from a less sure drafter, and the n-gram drafter drafts beside it. So `Runtime::measure_drafts` makes every window carry three drafts of the one drafter, whatever they cost, and nothing else drafts. Prices are aged afterwards. |
| The questions | eight fixed ones (English prose, code and tool calls; half thought about first), two at once, 192 tokens each, most probable token, no prompt cache; until 500 chains are tested or 45 s are over. One not thought about takes the `--reasoning-effort` level out of its prompt, as a client request that turns thinking off does (`reasoning::thinking_variables`): Qwen4's template refuses `enable_thinking` false beside a level. The text does not depend on the drafter, so candidates are compared on the texts the baseline was measured on. |
| Left rows | a window row the model left (an expert on the drive) tests no draft: with Flash-Next and little RAM the second and third drafts are tested by fewer chains; the log says how many |
| Too few | fewer than 100 chains say nothing: the baseline is kept, so it is not tried at every start |
| Undecided | a baseline that does not load (too large for the cards), a candidate that does not load, and a failed measurement leave it undecided; the model is served with what loaded |
| Late | no time for another form, or none to count in after a long load: the baseline stays, held for the setup and tried again at the first load of a server's start, twice in all (`TRIES`) |
| Held | where the cause is the drafter's own (`Blame`), it is kept with the reason in a `.held` file of the setup (devices, limits, context and drafting options), so the next load with that setup takes it without measuring. Another setup decides for itself (a drafter that did not fit at 262,144 tokens may at 131,072), and nothing is removed. What is held for a setup goes before what was chosen. |
| Stop | no result: nothing is written, the next load measures |

**Then which of them draft** (`weigh`), where there is more than one lineup (`lineups`):

| Model | Lineups, in the order they are measured |
| --- | --- |
| dense, both drafters | both, `mtp`, none, `dflash` |
| mixture, both | both, `mtp`, `dflash`, none |
| DFlash alone | `dflash`, none |
| mixture, the block alone | `mtp`, none |
| dense, the block alone | not compared |
| a mixture with a device free | `dflash` there in its place, and beside the head last; also where `--drafters dflash` names it |

- **The measure** is the speed of whole answers as a server drafts (`acceptance::speed_within`,
  `Speed`): the first lineup goes from the smallest of three extents (four answers of 32 tokens) to
  the largest (eight of 128) as far as its share of the time allows, and the others go through the
  same. Another has 1.6 times what the first took; one that is slower counts by the texts it answered
  by then, three at the least. A dense model is measured without drafts on the load with a drafter (`draft: false`), whose
  weights cost it no speed; a mixture is loaded without, since its expert slots grow.
- **Who drafts** (`beats`): from the cheapest lineup up, one that costs more VRAM takes the place of
  the best so far where it surely pays against it (`Speed::against`,
  [speculation.md](speculation.md#what-drafts-by-default)) in every pair of their measurements. One
  that leaves a context under `recommend::USEFUL_CONTEXT` (65 536 tokens), where the other leaves
  more, does not. In doubt between a drafter and none, with a likely gain of 3 % or more and no sure
  cost beyond the rule, the drafter drafts until they are told apart (`likely`), the default first.
- **Told apart or not** (`not_told_apart`). A gain of 10 % at the least counts by one look, a smaller
  sure one by a second look; a gain that is at most 3 % is none, and so is one that every pair of two
  looks at each says costs prompts too much. While a pair is open and time is left, the one measured
  less often is loaded and measured again, three times at the most. A mixture finds more of its
  experts in the file cache from load to load (Flash-Next read prompts at 84, 217, 279 and 454
  tokens/s in four lineups one after the other), so one that lost to a lineup measured after it is
  measured once more, and only that counts. What stays open is kept with the
  verdict and measured again, alone, at the first load of a server's start, twice in all. What did
  not load is tried at every start: it says so at once, before anything is measured.
- **No room beside another model.** Where nobody named the drafters, a lineup that `NoRoom` refuses is
  out like one that does not load, and no other model is unloaded for it; only where the model alone
  has no room is that passed on. The first load without another model tries it again in the same
  process (`BESIDE`), and so it does what left too short a context beside another model.
- **Kept** (`KeptLineup`, `Choosing`) in `<model>.<hash of the setup>.lineup`: the lineup, the setup,
  what is open, the tries and the numbers. The setup names the build, the way of weighing (`WEIGH`),
  the devices with their backend, names and memory (`hardware`), limits and formats, the sources of
  the drafters that could be had, and the free device. Its `ram` is what the operator named
  (`Site::named_ram`), not what other models leave, and is in it only for a mixture or K and V in RAM.
  Where the file cannot be written the process remembers it (`UNWRITTEN`).
  A drafter the verdict leaves out is neither fetched nor written again with that setup, and `/props`
  lists it under `drafters.left_out` with the file.
- **Fits** (`fit`). A lineup whose load fails is loaded with the next smaller form of the drafter that
  saves the most by it, down to the smallest (`Bench::smaller`); a form that is not there is written,
  from the source or, for a download that is gone, from the largest file written of it. What fits so
  is held for the setup. A lineup no form of which loads is out, and stays open for the next start.
  Where none but the model alone loads, the verdict is kept only once that did.
- **What was chosen does not load** (`fit_any`, `Asks::fallbacks`), or its file is gone: the default
  lineup drafts, then none. Where that is the drafter's own fault, the verdict becomes what loaded,
  with what did not left open (`Plan::hold_fallback`). Of two drafters that were named and do not fit
  together the one that fits drafts.

- **A drafter never stops a model being served.** A load that fails with its drafters, for any
  reason, is loaded again without them, with the error in the log (`load`). A load that fails
  without them fails (the trunk is at fault; nothing of the drafter is written); a lack of room
  beside another model is made room for, for a drafter only where it was named. Where no form of a drafter loaded and the model then
  loads without it, `none` is held for the setup where the failure is the drafter's own, and later
  loads with it leave the drafter out and say so. A baseline that loaded and was measured and then
  does not load again writes nothing.
- **Whose a failure is** (`Blame`). Only the drafter's own failure keeps a verdict: the plan's
  estimate does not fit it, its files are refused, or it fails at set-up on devices that held what
  the plan assumed. The room a plan may take of each device (`vram::rooms`, by NVML, as the plan
  reads it) is read before every load with a drafter and again once a failed load gave its memory
  back. A device with less room by more than `ROOM_NOISE` (an eighth of the headroom) lost it to
  other programs, and the out-of-memory says nothing of the drafter (such as a desktop's share of
  a 16 GB card under `--vram 14.8G`). Where the room cannot be read (no NVML, Vulkan), a failure
  is the drafter's: the retry at the next start covers a failure of the moment, and keeping
  nothing would load every form again at every load. A failed measurement (such as a chat-template
  error) keeps nothing.
- **Held verdicts are tried again once per server start.** The server's loader (`Mode::Decide`)
  skips a `.held` file it has not tried in this process (`RETRIED`) and measures as at a first
  load; the drafter that loads then removes it. One kept in this process counts as tried.
  Deleting a `.held` file tries again at once.
- **What a load left out is said.** `Loaded::drafting` lists the drafters the model drafts with
  and those left out with why (a dense file's block under a layer split, which the load takes as
  it is, among the first). `/props` shows them (`drafters`), `/metrics` counts them
  (`ares_drafters_active`, `ares_drafters_left_out` for those `--drafters` names), and every load
  that leaves out a named drafter warns.

The self-check
and `ares_server::load` (tests, examples) use what was kept (Q4 of a download nothing was chosen
of yet; the lineup kept for the setup, else the MTP block, or DFlash where there is none) and write
and measure nothing (`Mode::UseKept`, none).

A trial is the operator's whole load, its SSD prompt-cache store included (the questions are
asked with `cache: false`, so nothing is written to it): the trial of what is chosen is the load
that stays, where it was the last. What it took is in
[experiments/speculation.md](../experiments/speculation.md#what-drafts-by-default-chosen-at-the-first-load-measured-2026-12-23-492).

### When it cannot be had

| Case | What happens |
| --- | --- |
| No models directory (neither `HOME` nor `XDG_DATA_HOME`) | a drafter that was named is refused; by default the model loads without an official one, and with the block of its file as it is |
| No network, a wrong checksum, a source with another file | the model loads without that drafter, with the reason and the place for the file in the log; `--window` and `--draft-vocab` are left out of that load when nothing drafts |
| Too little disk | for a drafter that was named refused with the numbers (the download, and as much again for what is written of it); by default the load goes on without it |
| A block that is there but cannot be written smaller (no directory, no room) | used as it is |
| A stop | ends the fetch, the writing and the choice, and no load follows; a download's part stays and the next start goes on from it |
| Options no load would do | refused before anything is fetched or written (`drafters::check`: the loader's own check, with a drafter that is only promised); what depends on the devices, such as one that is not there, is refused by the load behind it |
