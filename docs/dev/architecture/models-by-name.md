# Models by name

`--model qwen3.8-27b` names a model instead of a file (#125). Four things make it: a table of what can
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
  60 s (the numbers are in `Pace`, the log says them). A byte is new when the part was never so long. A wrong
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
`names.rs` is everything that looks at the disk alone: what a name means, which quant, where the file
is, what is missing. `load` resolves a name with it and refuses what is not there.

## The recommendation

`recommend.rs` asks the planner about every quant: for the dense model `Planning` of `load/qwen35.rs`, which
works on `DeviceFacts` and so decides a load and an outlook with the same code; for the mixture the
placement of `ares-model` (`place_for`, `page_parts_for`, `step_rows_for`) and the rule of the near pages.
What a load measures has a nominal stand-in: two devices that share every layer get the faster one as
the mixer and half the recurrent heads each. The facts are the driver's and NVML's, without a device being
opened: free memory less the reserve of a device that others use, or the cap of `--vram`, less 256 MiB for
a context that is not there yet; memory this process holds counts as free, since the models it holds can be
unloaded. The MTP block is counted as a fetched one is kept, in Q4, where the file has none.

The rules are in [`docs/user/models.md`](../../user/models.md#models-by-name). Their numbers (131072 and the
other rungs, 4 and 6.5 bits, 90 % of the experts, three quarters of the RAM, 500 MB/s for a slow drive)
are judgement; whether they hold on other machines is owed a measurement. The choice is kept in
`recommended` before the download begins, so that a start after a cut one, on a machine with other
programs running, goes on with the same quant.
