# Loading again, and stopping while a model loads

Measurements for GitHub issues #66 (a model loaded again in the same process uploads its weights
far slower than a first load) and #68 (a stop of Flash-Next while its tiers fill takes 35 s and
keeps its memory).

## The machine (2026-11-27)

The development machine: RTX 4070 + RTX 3060, 31 GiB of RAM, the models on btrfs (`compress=zstd:1`,
the weights themselves stored uncompressed) on one NVMe drive, `read_ahead_kb` 256. Other agents
built and ran on it throughout: load average 7 to 45, the drive's IO pressure ("full", avg10) 2 to
52 %. Transparent huge pages are `always` with `defrag` `always` (a fault of a huge page reclaims
and compacts on the spot), swappiness 150, multi-generational LRU: the page cache of a model file
that no process holds is taken back within seconds when other processes grow, with many GiB free.

## Copies from a mapping without read-around (host, 2026-11-27)

`/var/tmp/ares-reload/py/mapread.py` and `partial.py`: 100 to 521 MiB of the 27B's file, evicted
from the page cache first (`POSIX_FADV_DONTNEED`), copied in pieces of 16 MiB through a mapping or
read with `pread`; IO pressure 22 to 37 % "full".

| Range | Mapping | Mapping, `MADV_RANDOM` (no read-around) | `pread` |
| --- | --- | --- | --- |
| cold, 512 MiB | 566 MiB/s | | 662 MiB/s |
| cold, 102 MiB | 372 MiB/s | 2 MiB/s | 392 MiB/s |
| the token embedding table (521 MiB), 30 % of it evicted in pieces of 1 MiB | 432 MiB/s | | 1812 MiB/s |

The rule of the kernel (`mm/filemap.c` of Linux's master, read 2026-11-27): every fault of a file
mapping that finds no page counts a miss in the open file's `f_ra.mmap_miss`
(`do_sync_mmap_readahead`), every fault that finds one takes one off (`do_async_mmap_readahead`,
`filemap_map_pages`), and past `MMAP_LOTSAMISS` (100) a fault reads no more around it, only its own
page: the regime of the middle column. `filemap_map_pages` takes nothing off for a folio marked
`workingset`, a page read again soon after the kernel took it back: "If there are too many folios
that are recently evicted in a file, they will probably continue to be evicted. In such situation,
read-ahead is only a waste of IO." An ordinary read is read ahead by its own size and counts no
misses.

## The 27B loaded again in the same process (GitHub issue #66)

`/var/tmp/ares-reload/repro66.sh`: Qwen3.8-27B-UD-Q4_K_S on both cards (`--ram 8G --context 32768
--cache`), a first load, one request, `POST /models/unload`, `POST /models/load`, one request,
SIGTERM. The release build of main (5e494226); the model file was cold at the first load.

| Run | First load: weights of device 0 / 1, load | Page cache of the file at the reload | Reload: weights of device 0 / 1, load |
| --- | --- | --- | --- |
| r66-main-1 (16:29, load 18 to 31, IO full 38 to 47 %) | 17.6 / 16.8 s, 25.3 s | 4.2 of 14.3 GiB | 25.9 / 25.0 s, 61.3 s |
| r66-main-gdb (17:46, under gdb, load 44 to 52, IO full 0 to 12 %) | (stacks every 3 s) | 3.0 GiB, gone within 15 s | still loading after 6 min, killed |

In both the first load read the file at 500 to 950 MiB/s. In the reload, device 0 first copied the
token embedding table (521 MiB, `HostTable::pinned`, `read_matrix` from the mapping) at 5 to
50 MiB/s, 26 s in r66-main-1; in r66-main-gdb the weights went on at 16 to 20 MiB/s on both devices
(the stacks: `read_matrix` and the gather of `Source::Columns` copying from the mapping, and the
driver's `cuMemcpyHtoD` from it), the drive idle (IO pressure 0 %) and the file's pages in the page
cache staying at 150 to 330 MiB: every fault read one page, and the kernel took the pages back as
fast as they came. That pace is the 659 s of PR #64 for the 8.47 GiB of device 0. Between the two
loads the kernel had taken back most of the file's pages while the first engine still ran (the
process's RSS fell from 14.7 to 5.5 GiB in five seconds during the measurement of a step's price,
with GiBs free). The pages of the reload were then refaults of those, marked `workingset`: its hits
took no misses off, past a hundred misses its faults read one page each, and they stayed so for the
whole load. A first load, of pages the kernel had not just taken back, keeps its read-around.

### Before and after (2026-11-27, 18:14 to 22:33)

`repro66.sh` again, main (5e494226, A) and the fix (5bce7ae4, B) in turn, the release builds. From
22:15 on the file was evicted before each run (cold first load), and `py/pressure.py` allocated
memory after the first request, while the first engine held the file mapped, until the kernel had
taken the file's pages back down to 1 GiB (`-h`) or 6 GiB (`-k`), as the builds of other agents did
by themselves before. Times are the weights of device 0 / device 1 and the whole load, from the
log; "IO full" is the drive's pressure (avg10) at the reload.

| Run | First load | Reload | Page cache at the reload, IO full | Read during the reload |
| --- | --- | --- | --- | --- |
| A1 (18:16) | 30.3 / 29.7 s, 39.0 s | 632.5 / 626.6 s, 755.4 s | 63 MiB, 7 % | 50 to 57 MiB/s |
| B1 (18:29) | 6.5 / 7.0 s, 14.3 s | 1.6 / 2.9 s, 8.7 s | 14.6 GiB (nothing taken back) | |
| B2-p (18:50) | 10.2 / 9.9 s, 17.3 s | 9.1 / 8.9 s, 15.2 s | 362 MiB | |
| A2-p (18:51) | 8.2 / 8.0 s, 15.4 s | 8.3 / 8.1 s, 14.4 s | 0 MiB | |
| A4-h (22:15) | 16.2 / 15.6 s, 27.9 s | 12.0 / 11.7 s, 18.6 s | 0 MiB | |
| B4-h (22:16) | 20.2 / 19.7 s, 27.5 s | 28.1 / 27.3 s, 34.8 s | 361 MiB, 73 % | the drive's |
| A4-h2 (22:17) | 21.0 / 20.6 s, 30.6 s | not loaded after 205 s (stopped) | 5.7 GiB, falling to 2.7 GiB, 16 to 39 % | 7 to 55 MiB/s |
| B4-h2 (22:22) | 15.5 / 15.1 s, 22.7 s | 45.0 / 43.8 s, 52.7 s | 363 MiB, 19 to 52 % | 290 to 330 MiB/s |
| B5-k (22:28) | 13.0 / 12.7 s, 20.4 s | 10.6 / 10.3 s, 16.8 s | 3.9 GiB | |
| A5-k (22:29) | 9.4 / 9.2 s, 16.6 s | 16.2 / 15.7 s, 24.2 s | 3.2 GiB | |
| B5-k2 (22:30) | 26.7 / 25.7 s, 36.8 s | 11.3 / 11.1 s, 17.6 s | 137 MiB | |
| A5-k2 (22:31) | 9.5 / 9.3 s, 16.8 s | 13.8 / 13.1 s, 20.1 s | 2.5 GiB | |

With r66-main-1 (61.3 s) and r66-main-gdb (not loaded after 6 minutes), main read one page a fault
in four of its eight reloads, at 7 to 57 MiB/s with a drive that was mostly idle; the pressure
before the reload made it happen once in five tries, the other agents' builds three times in
three. The fix never did in six reloads: its slowest, B4-h2, read at 290 to 330 MiB/s, what the
drive gave while others read from it (IO pressure up to 52 %), and its reloads took 0.5 to 2.3
times its first load in the same process (the 2.3 is that drive), against 0.7 to 19 times and more
for main. The first loads of
both read the cold file at 500 to 950 MiB/s when the drive was free; the fix's first loads are
not slower (14.3 to 36.8 s against 15.4 to 39.0 s, both with the drive shared).

## A stop while Flash-Next's tiers fill (GitHub issue #68)

`/var/tmp/ares-reload/repro68.sh`: Flash-Next IQ2_XS on both cards at `--ram 8G --cache` with a
usage profile of its experts there (so a load fills the tiers from it after the weights, 17 to 39 s
of reads), SIGTERM some seconds after the process started, or 20 s into a reload that a request
asked for after `POST /models/unload`. Main (5e494226, A) and the fix (e9483dd3, B) in turn,
2026-11-27 23:08 to 23:15, load average 39 falling to 6, the drive's IO pressure 20 to 74 % "full".
"Stop" is from the signal to the end of the process; every run gave back all the devices' memory
(11.25 and 11.33 GiB) and the RAM (the process at 0.13 to 0.39 GiB after the unload).

| Case | Main | Fix |
| --- | --- | --- |
| first load, SIGTERM at 5 s (the weights) | 23.4 s: the weights, the whole fill (17 s), the unload | 5.0 s: the weights (4.3 s), no fill, the unload |
| first load, SIGTERM at 20 s (the fill) | 10.3 s (the fill ran 19 s) | 0.7 s (cut after 9 s) |
| first load, SIGTERM at 20 s, earlier (18:30) | 13.2 s | 6.0 s (the signal came during the weights) |
| reload asked for by a request, SIGTERM 20 s in | 35.5 s: the fill ran 37 s, then the request was ended | 15.8 s: the weights under IO pressure 74 %, the request answered 503 at the signal, no fill |
| the same, again | | 0.8 s (the fill cut after 10 s) |

The unload itself took 0.6 to 0.9 s in every run. The 35 s of the issue is the fill of a reload
running to its end under a busy drive, and a request that waited for the reload running into the
end of the drain; the fix ends the fill at the signal and answers the waiting request at once.
PR #64's case, 23:21 to 23:26: four long prompts at once failed the engine ("the rows of slot 1
start at cell 1070 and its sequence is at cell 6057"), the model was taken down and a request
loaded it again, and SIGTERM came 20 s into that reload, during its fill. Main stopped in 12.7 s
(the fill ran its 17 s, then served the request that waited, 200) and, under gdb, in 14.4 s; the fix
in 0.7 s (the fill cut after 7 s, the request answered 503 at the signal). All the memory came back
each time.

What PR #64 saw besides (an unload of 35.5 s after which neither VRAM nor RAM came back) did not
come back in any of nine stops of main (18:30 to 23:26; three of them with a request running, two
after an engine failure, two under gdb): every unload took 0.6 to 0.9 s and gave back all. What held the memory
then is not known; a device thread that does not end within `STOP_PATIENCE` (10 s) is left behind
by `GpuExecutor::shutdown` without a word, with all it holds, which would fit both the time and
the memory (`crates/runtime/src/gpu.rs`).

## The memory an unload left behind (GitHub issues #157 and #68, 2026-12-03)

A tester's log (#157, one RTX 4080, `ram = 50G`) caught a Flash-Next unload, 10 ms after a request
ended, that took 1.26 s instead of 1.9 to 2.7 s and counted 8.01 GiB of VRAM and about 43 GiB of RAM
as not given back; a sampler saw both come back about a second later. That is the tier of experts
freed on another thread: the watches of the machine's and the devices' memory hold the model's flow
for the length of each look (a weak handle they upgrade every 50 ms), and the RAM watch grows the
tier for up to 40 ms of it while no step runs. The unload now waits for the flow and the model to
be dropped, wherever that happens (`DropLatch`, `crates/runtime/src/gone.rs`), and logs the thread
it went on ("(the unload's own)" when no other thread held it). #68's unload of 35.5 s after which neither VRAM nor RAM came back (PR #64)
fits the same holder or a device thread left behind by `GpuExecutor::shutdown`; the unload now
says which ("... went on thread ...", or "... is still held ... s after the engine's last handle
went").

On the development machine (RTX 4070 + RTX 3060, Flash-Next IQ2_XS at `--ram 8G`, the branch
`server/clean-unload`, load 3 to 29): 12 rounds of a load, one request and an unload at once
(`/var/tmp/ares-stop/repro.sh`) gave back all the memory every time, in 0.8 to 1.2 s (3.7 s the
first); the race did not come up, so no line named another thread. The test that stops Flash-Next
during the fill of its tiers from the profile (`flash_next_starts_from_the_usage_profile_of_its_experts`)
stopped 0.9 s after the signal and left the process at 0.33 GiB of RAM, 9.85 GiB before the unload.
`real_router::flash_next_is_loaded_again_after_an_unload_and_after_the_27b`, the test #157 failed
once in, passed 20 times in a row on the branch (2026-12-03 22:35 to 23:59, load 3 to 8, 102 to 306
s a run): its 60 unloads of Flash-Next took 0.76 to 0.93 s (2.6 and 3.1 s two first ones after a
start), the 27B's 0.26 to 0.29 s, and every one gave back all; none waited for another thread.

## The stop writes the last request's end state (GitHub issue #81, 2026-12-04)

Qwen3.8-27B Q4_K_S at the production settings (RTX 4070 and RTX 3060, tensor split 0.625 /
0.375, `--context 262144 --parallel 2 --kv q5 --drafters mtp --ram 16G`, `--cache` on a scratch
directory of the btrfs volume, empty at the start). A conversation of two turns over 800 lines of
facts (11 921 and 11 951 prompt tokens, 7 tokens each reply, the second turn from the cache), then
SIGINT two seconds later; the time is the engine's own ("the engine has stopped in"), the store
what the directory held after it. Base cd4056fb against the branch (`runtime/cache-correctness`,
440ebd0d), A B A B, each in its own exclusive hold of the quiet lock; the load was above 1.5 at
every start (other work on the machine).

| run | load at the start | build | stop | written |
| --- | --- | --- | --- | --- |
| 1 | 3.53 | cd4056fb | 9.65 s | 789.3 MB |
| 2 | 4.91 | branch | 13.75 s | 955.2 MB |
| 3 | 5.96 | cd4056fb | 1.06 s | 789.3 MB |
| 4 | 8.59 | branch | 1.15 s | 955.2 MB |

The branch writes 165.8 MB more: the second request's end state (157 MB over both cards) and the
tail of its reply, which the stop before left out. With a quiet drive the stop is 0.1 s longer
(the record of copies alone and those bytes). What the stop takes beyond that is the drive's: the
first pair waited for the writer 9.6 and 13.7 s, the second about a second, with the same bytes;
the two pairs differ by the drive, not by the build, and one pair of each is too few to say more.

## A first start on Vulkan (GitHub issues #345 and #346, 2026-12-15)

The development machine as above, the RTX 4070 through Vulkan (NVIDIA 615.78), load average 20
to 48 throughout (other agents' builds). A tester's RX 9070 XT (RADV) logged `loaded in 81.5 s`
for the 35B and then nothing for 9+ minutes; Flash-Next took 251 s to `loaded` and its warm-up
was stopped after 333 s.

**Submissions against the page-locked memory held** (`vk_tier_submit_bench`, device 0, pieces
of 64 MiB as the tier's, medians):

| Held | Empty submission | Upload of 1.75 MiB | Step of 32 uploads |
| --- | --- | --- | --- |
| 0 GiB | 18.6 us | 94.8 us | 2.37 ms |
| 4 GiB | 18.3 us | 100.9 us | 2.39 ms |
| 8 GiB | 23.4 us | 100.6 us | 2.39 ms |
| 16 GiB | 23.4 us | 100.5 us | 2.39 ms |

The device's own host memory (one device). As imports into both devices the step of 32 uploads
was 2.38 to 2.40 ms at 0 to 16 GiB too. On NVIDIA neither grows with the memory held, so the
tier stays the device's own host memory (#223); RADV is owed (testing owed of #345).

**First and later starts** (`--ram 12G --context 32768` for the 35B UD-Q4_K_XL, `--ram 8G` for
Flash-Next UD-Q4_K_XL; `XDG_CACHE_HOME` a fresh directory, which holds the usage profile and the
NVIDIA driver's shader cache):

| Start | To `loaded` | Pipelines made | Warm-up or fill | Prices | To `listening` |
| --- | --- | --- | --- | --- | --- |
| 35B, both caches cold (first run) | 286.4 s | (not counted yet) | warm-up 37.1 s, whole text | 0.7 s | ~345 s |
| 35B, both caches cold (again) | 57.8 s | the device thread 57.8 s of CPU | warm-up ~75 s, whole text | 1 s | 134 s |
| 35B, driver cache warm, no profile | 18.8 s | | warm-up 51.4 s, whole text | 0.6 s | ~97 s |
| 35B, both warm | 8.2 s | | fill from the profile 14.6 s, 16.73 GiB | 1.0 s | ~25 s |
| Flash-Next, both cold | 179.0 s | 75 in 169.5 s | warm-up cut at 120 s: 328 of 564 tokens, 82.86 GiB from the drive at 678 MiB/s | 8.2 s | ~316 s |
| Flash-Next, both warm | 9.4 s | 75 in 0.3 s | fill from the profile 12.6 s, 12.98 GiB | 7.8 s | ~30 s |
| Flash-Next, both cold, the fused read made at first use (load 1.5) | 43.0 s | 73 in 11.2 s; slowest `mm_f_q4_K` 1.2 s | warm-up cut at 120 s (120.6 s): 320 of 564 tokens; fill 5.6 s | 7.0 s | 180.7 s |

- The silence before `loaded` on a first start was the driver compiling the kernels' pipelines,
  one after another on the device's thread: 169.5 s of Flash-Next's 179 s, and of them
  `q4_read_down` (the fused mixer read's first launch, which no step takes on Vulkan) 35.7 of
  38.3 s in a quieter run. Made at its first use since, the 73 others took 11.2 s. The driver
  keeps them on disk, and the next start takes them in 0.3 s.
- The 35B's first run took 286 s to `loaded` and was not reproduced (57.8 s the second time with
  both caches cold); the machine was at load 27 to 48 with /home's btrfs busy.
- The usage profile is written after the first warm-up on Vulkan, and the next start fills from
  it without one.
- Flash-Next's warm-up at `--ram 8G` reads the drive for nearly every miss (82.86 GiB for 328
  tokens); the bound of 120 s cut it, and the fill and the prices took 12 s more.
