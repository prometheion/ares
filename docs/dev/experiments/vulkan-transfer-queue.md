# Vulkan: a copy queue beside the compute queue (#439)

2026-12-21, the RTX 4070 (device 0) and the RTX 3060 (device 1) through `--backend vulkan`, NVIDIA
620.85.02; a build of branch `vulkan/transfer-queue` against main 57b90d29. The
design is in [`vulkan.md`](../architecture/vulkan.md) ("Queues and devices"); this is what was
measured. The AMD card is a tester's: [what to run](#what-a-tester-with-an-amd-card-runs) is at the
end, and nothing here claims an AMD result.

## What the cards have

Both cards list the same families: a copy-only family of two queues, a compute family of eight,
and three families of copies that also code video or run optical flow (never chosen), besides the
one that draws. The picks are the compute family for kernels and the copy-only family (family 1) for
copies, which is a hardware copy engine of its own. Both list `VK_KHR_internally_synchronized_queues`
and its feature, so no queue needs a host lock; NVIDIA's driver still gets one lock for the device
across the two queues, as llama.cpp does for a driver bug it found (`Device::locks_note` prints it).

Opening a device with the second queue costs 128 KiB of the driver's heap on both cards (three
opens of a second logical device on each, `opening_a_device_with_its_copy_queue_takes_little_video_memory`).
The engine allocates nothing for it: every buffer is `SHARING_MODE_CONCURRENT` over the two families
where they differ, which costs nothing and needs no hand-over of ownership.

## The order between the queues

A stream on the copy queue is ordered against streams of the compute queue by events and host
waits alone (`stream.rs`, "Queues, and the order between streams"). The tests in
`crates/vulkan/tests/gpu.rs` hold it on both cards, and the race llama.cpp's transfer queue has
(its #34002: a copy overwrites memory a kernel still reads) is shown by a control:

| Test | Result on both cards |
| --- | --- |
| a kernel reads what a copy stream uploaded (64 MiB, an event between), 4 rounds | every value, to the bit |
| a copy overwrites what 100 kernels read, after the "consumed" event, 200 rounds | the old values in 200 of 200 |
| the same without the wait, 40 rounds | the copy overtook the kernels in 40 of 40 |
| two streams write one range, in each pairing of the two queues, 10 rounds each | the second's data |
| the image tower's ping-pong: two slots, `uploaded` and `consumed`, 1000 units of 64 KiB | every unit, to the bit |
| kernel output to the host on a copy stream after an event | to the bit |
| `DeviceBuffer::read` and `write` of the last 8 MiB after a copy stream uploaded 256 MiB and was flushed (read after write, write after write), 3 rounds | the upload's bytes and then the write's, every byte; the same test on a build whose chunks wait for nothing fails at its first read (stale bytes) |

A device whose copy queue fails its first submission, or does not answer, is opened again without
it and serves (a test makes the check fail, hang and switches it off on both cards:
`a_copy_queue_that_fails_its_first_submission_is_given_up_and_the_device_serves`).

The expert store runs on the copy queue under `ARES_TEST_VULKAN_COPIES=transfer` with the same
bits as a run with every expert in a slot (`experts_uploaded_for_a_step_change_nothing_on_vulkan`:
431 uploads and 81 copies down on the copy queue, logits differ by 0.00e0), and under `=compute`
as before.

**Validation layer: not run.** The machine has no `vulkan-validation-layers` (Steam's copy is from
2025 and does not know the extension), and installing one is the owner's call. The commands are
under [what a tester runs](#what-a-tester-with-an-amd-card-runs). The order was reasoned from the
code instead: every expert-slot reuse follows an event the host reads (`Slots::hand_over`,
`Slots::fence`, a mark's `is_done`, the route record's copy), not a poll of pinned memory.

## What the load measures

`Device::choose_copy_queue` times a 64 MiB upload on each queue, an `add_f32` loop sized to take as
long, the two together (the upload on the copy queue), and an upload of one expert's size followed
by an event and a small kernel that waits for it (the split handoff), each the fastest of three
after one to warm up, as host wall time. The load of a mixture does it, once for each device it
uses and with the size of one expert in the file for the handoff's upload; a dense model never opens
a stream for copies and does not measure (the first version measured at every load and cost a dense
27B 0.15 s). Quiet machine, milliseconds, of the first version of the rule (the handoff within the
spread of its own repeats alone):

| | 64 MiB upload, copy / compute queue | kernels alone | together | hidden | handoff, copy / compute queue | decision |
| --- | --- | --- | --- | --- | --- | --- |
| RTX 4070 | 2.72 / 2.68 | 2.96 | 3.12 | 2.57 | 0.117 / 0.108 (spread 0.001) | compute |
| RTX 3060 (PCIe 3.0 x4) | 20.28 / 20.24 | 19.94 | 21.07 | 19.21 | 0.705 / 0.713 | copy queue |

- Both cards hide nearly all of the shorter of the kernels and the upload when they run together,
  so the copy engine runs beside the kernels. The two queues upload at the same rate.
- The 4070's handoff is 8 microseconds longer through an event, which was more than the spread of
  its repeats (0.001 ms), so the first rule kept it on the compute queue. That figure sat on the
  rule's line: at a load of 35 and in two of five runs at a quiet machine the 4070 took the copy
  queue instead (a handoff 0.124 against 0.118 ms with a spread of 0.01), so the choice flipped
  between loads of one machine. The rule now allows a handoff on the copy queue to be slower by
  a tenth of the compute queue's, or by the larger spread of either figure's repeats
  (`HANDOFF_MARGIN`): the two are separate measurements, each with noise of its own that three
  repeats do not bound. 0.117 against 0.108 ms is 8 % and is inside it.
- A copy inside the device is slower on a copy queue than on the compute queue (50 copies of
  16 MiB: 15.2 against 2.3 ms on the 4070, 18.3 against 5.3 ms on the 3060), which is why the
  rule times uploads, the store's use of the copy queue. The store's other stream, the one for
  copies down to RAM, also moves experts inside the device (adopting a transit slot, the
  scratch's moves), so it stays on the compute queue; only the uploads run on the copy queue.
- A copy queue whose family writes no timestamps (the specification allows it for a family that
  only copies) is not used: the mixture prices an upload by timing it on the stream it uploads on.
- The measurement took 101 ms on the 4070 and 513 ms on the 3060, 12 uploads of 64 MiB at the
  3060's 3 GB/s. The plan had guessed 30 to 60 ms. It holds 64 MiB of page-locked memory and
  192 MiB of video memory while it runs, and gives them back (the heap is unchanged after it,
  `the_load_measures_what_overlap_gains_and_chooses_the_copy_queue_by_the_rule`). Only a mixture's
  load pays it.

## The A/B on one card

Qwen4-35B-A3B at `Swift-GSQ-RCO-IQ3_XXS` (15.5 GB, plus the 21.7 GB table shard that every quant
shares), `--backend vulkan --devices 0 --ram 14G --context 40960 --drafters none`,
`enable_thinking=false`, greedy, 256 tokens, release builds, one server per run, `gpu.sh
exclusive`. **The plan's UD-Q4_K_XL is not on this machine** (the files of every earlier run are
dangling links), so the numbers are not those of `qwen4-35b-vulkan.md`. A request of about 1k and
one of about 8k tokens (not 32k: the exclusive hold is limited to a quarter of an hour), then a
German question. Round 1 ran main, then the branch with `ARES_TEST_VULKAN_COPIES=compute`,
`=transfer` and unset; round 2 the reverse. tok/s, the two rounds' values, load averages 2 to 8:

| | prompt 1k | prompt 8k | decode after 1k | decode after 8k |
| --- | --- | --- | --- | --- |
| main | 214, 277 | 272, 276 | 61.3, 62.1 | 59.6, 56.5 |
| branch, `compute` | 280, 264 | 277, 275 | 64.3, 64.6 | 56.7, 57.8 |
| branch, `transfer` | 249, 295 | 277, 276 | 60.8, 59.6 | 56.1, 58.7 |
| branch, unset (the 4070 took the copy queue both times) | 259, 237 | 279, 276 | 62.3, 60.3 | 58.9, 57.3 |

Load times 11.5 to 21.6 s for every condition (the first, cold run of each round the slowest),
unload 0.3 s (1.1 s once). Nothing is outside the noise of the runs: no condition is slower than
main, and none is faster. Of 1.87 million picks over the three requests 1.1 % missed the slots
(20 to 26 thousand); 16 to 18 thousand of those were uploaded and the rest ran on the CPU. The step
waited 2.6 to 4.1 s in all for uploads, on every row. Uploads are a small part of a step in this
setup; the copy queue has little to hide.

### The RTX 3060 alone (device 1)

The slow card: PCIe 3.0 x4, uploads at 3 GB/s, so a miss costs six times what it does on the 4070. The
same 35B, `--devices 1`, `--ram 14G`, prompts of 1043 and 3737 tokens, order main, compute, transfer,
measured, then measured, transfer, compute, main. The load average (1 minute, at the start of each
run): 1.1 to 10.4, which is other lanes' tests running outside the lock. tok/s, the two runs:

| | prompt 1k | prompt 4k | decode after 1k | decode after 4k | uploads (3 requests) |
| --- | --- | --- | --- | --- | --- |
| main | 143, 158 | 150, 151 | 44.9, 45.9 | 40.9, 40.7 | 1270, 1281 |
| branch, `compute` | 163, 155 | 154, 150 | 44.8, 43.6 | 41.5, 38.4 | 1482, 1352 |
| branch, `transfer` | 160, 162 | 153, 151 | 43.5, 45.6 | 41.0, 40.6 | 1714, 1388 |
| branch, unset (copy queue both times) | 162, 158 | 154, 152 | 45.2, 44.2 | 40.2, 41.5 | 1481, 1362 |

Load 13.3 to 23.8 s (the first run of each order is the cold one), unload 0.41 s for all. The 3060 is
the one card where the copy queue could matter, and it does not move: the uploads are 0.15 % of the
picks (1.1 % of the picks missed; the rest of the misses ran on the CPU) and the step waits 2.5 to
2.7 s for them in all, which is the same on every row. The short German prompt (37 tokens) is left out of the table, its tok/s is a
few milliseconds of fixed cost and went from 48 to 116 between runs with nothing else changing.

### Both cards (`--devices 0,1`)

The 35B at `--ram 14G` over both cards: about 99.96 % of the picks hit a slot, 290 to 375 uploads in
three requests. Load average 1.7 to 5.6. tok/s, the two runs (the second main run started while a
test of another lane was loading its model, and its first request shows it: 138):

| | prompt 1k | prompt 4k | decode after 1k | decode after 4k |
| --- | --- | --- | --- | --- |
| main | 214, 138 | 213, 181 | 48.7, 45.7 | 50.1, 44.6 |
| branch, `compute` | 248, 222 | 213, 221 | 49.0, 51.7 | 47.2, 48.0 |
| branch, `transfer` | 253, 249 | 214, 217 | 50.0, 50.7 | 44.8, 44.0 |
| branch, unset (copy queue on both cards) | 255, 245 | 207, 211 | 50.1, 49.8 | 41.4, 46.0 |

The decode after 4k reads 41 to 50 on every row and the run-to-run spread on one row (41.4 to 46.0)
is as large as the gap between rows. Nothing here says the copy queue costs or gains. Load 12.2 to
24.5 s, unload 0.36 to 0.41 s.

### Dense models, which use no store (the 4070)

The copy queue is not used by a dense model's decode (nothing uploads while it runs), so this checks
the rest of the change: the second logical device, the submit lock and the concurrent sharing of
every buffer. Main, branch (unset), branch, main, one server each, load average 7.0 down to 2.7
(1 minute, at the start of the runs):

| | prompt 1k | prompt 4k | decode after 1k | decode after 4k | load | unload |
| --- | --- | --- | --- | --- | --- | --- |
| Qwen3.5-0.8B-Q4_K_M, `--ram 4G`: main | 21123, 21515 | 13221, 13339 | 409.7, 414.2 | 404.9, 401.2 | 7.75 (cold), 1.36 | 0.16, 0.11 |
| branch | 21993, 21605 | 13550, 13391 | 399.4, 417.3 | 393.8, 404.7 | 1.62, 1.48 | 0.11, 0.11 |
| Qwen3.8-27B-UD-IQ2_XXS, `--ram 10G`: main | 594, 780 | 561, 524 | 49.1, 47.3 | 46.4, 45.9 | 17.9 (cold), 4.66 | 0.21, 0.26 |
| branch | 600, 776 | 567, 528 | 49.1, 45.3 | 46.3, 45.1 | 11.2 (cold), 4.81 | 0.26, 0.26 |

Prompt tok/s of the 27B drifts with the order (594 and 600 first, 776 and 780 last, the two models'
own pairs match each other), which is the machine and not the condition. The first version's load
took 0.15 s longer on the branch for the 27B once the files were in the page cache (4.81 against
4.66), and 0.1 to 0.25 s for the 0.8B (1.48, 1.62 against 1.36): the measurement of the load, 100 ms
on the 4070, paid by every model. The review (finding 2) moved it to the mixtures' load. The same
runs on the fixed branch, 2026-12-22 (main, branch, main, branch, load average 9 to 12 at the
start): 0.8B load 2.35 (cold), 1.28 on main and 1.33, 1.39 on the branch; 27B load 12.05 (cold),
4.64 on main and 4.66, 4.64 on the branch; prompt and decode tok/s alike within the spread of the
pairs (0.8B decode 404 to 431 on both, 27B decode 45.7 to 47.1 on both after the first run).
The 27B's Q4_K_S file does not fit one card, and the dense path has no split over cards on Vulkan,
so the plan's two-card 27B run does not exist; the IQ2_XXS file of `vulkan-host-after-long.md` took
its place.

### Misses of 24 %, with a ballast in video memory (2026-12-22, the fix round)

The review (finding 1) asked for an A B A B where uploads matter: misses of 10 % or more. `--vram`
does not exist for Vulkan, so a ballast takes the video memory instead: a small CUDA program
(`cudaMalloc` of 5 GiB, held until it gets SIGTERM, on the card the run uses) sits beside the
server, and the server sees 5 GiB less, as another process on the machine would take it. The
plan then finds room for 3.64 GiB of slots on the 4070 (32.3 % of the 11.28 GiB of experts) and
3.73 GiB on the 3060 (33.0 %), where the first runs had 8.8 GiB (78 %).
A calibration run first (main, a prompt of 1k and the German question; `ab.py --target-miss 0.12`
raises the ballast by 1 GiB until misses reach 12 %; none was needed) read 23.2 % and 24.1 %.

The same 35B at IQ3_XXS, `--ram 14G --context 40960 --drafters none`, greedy, 256 tokens, prompts
of 1043 and 3737 tokens, then the German question; `gpu.sh exclusive`, release builds of main
(57b90d29) and of this branch (the fix round), one server per run, order main, branch, main,
branch. "Branch" is the build with nothing set: the load measured the queue and took the copy queue
on both cards, both times (on the 4070 the first version's rule had made that a toss-up between
loads; with the margin it did not flip in these four loads). tok/s; the store's numbers are the sums
over the three requests.

RTX 4070 (PCIe 4.0 x16, uploads 22 GB/s):

| run | prompt 1k | prompt 4k | decode after 1k | decode after 4k | German decode | picks missed | uploaded | on the CPU | step waited | load | load average at start |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| main | 158 | 154 | 50.3 | 44.1 | 45.4 | 24.4 % | 162k | 76k | 16.0 s | 15.9 s | 4.90 |
| branch | 143 | 145 | 52.6 | 43.9 | 38.6 | 24.3 % | 171k | 66k | 14.4 s | 22.3 s | 8.02 |
| main | 152 | 164 | 51.6 | 48.5 | 48.1 | 24.4 % | 161k | 77k | 15.5 s | 19.5 s | 9.31 |
| branch | 160 | 173 | 53.6 | 48.3 | 50.0 | 24.4 % | 172k | 67k | 14.3 s | 15.9 s | 9.23 |
| mean, main / branch | 155 / 151 | 159 / 159 | 51.0 / 53.1 | 46.3 / 46.1 | 46.7 / 44.3 | | | | 15.8 / 14.4 | | |

RTX 3060 (PCIe 3.0 x4, uploads 3 GB/s):

| run | prompt 1k | prompt 4k | decode after 1k | decode after 4k | German decode | picks missed | uploaded | on the CPU | step waited | load | load average at start |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| main | 78 | 82 | 29.7 | 28.0 | 27.2 | 24.3 % | 55k | 183k | 32.5 s | 16.3 s | 4.68 |
| branch | 81 | 86 | 29.9 | 28.6 | 26.6 | 24.3 % | 62k | 171k | 30.5 s | 16.6 s | 8.74 |
| main | 84 | 84 | 29.8 | 26.1 | 27.0 | 24.1 % | 55k | 180k | 32.0 s | 17.4 s | 9.37 |
| branch | 78 | 87 | 30.1 | 28.6 | 27.1 | 24.2 % | 60k | 173k | 30.5 s | 16.1 s | 9.80 |
| mean, main / branch | 81 / 80 | 83 / 87 | 29.7 / 30.0 | 27.0 / 28.6 | 27.1 / 26.9 | | | | 32.3 / 30.5 | | |

What the runs say:

- With a quarter of the picks missing, about 17 % of the picks on the 4070 (and 6 % on the 3060)
  are uploaded and the rest of the misses run on the CPU. The store makes the step wait 14 to 16 s
  in the three requests on the 4070 and 30 to 33 s on the 3060, so uploads and misses are a real
  part of the step here, where the first runs had 2.6 to 4.1 s.
- On the copy queue the store's wait is shorter by 9 % on the 4070 and by 6 % on the 3060, uploads
  are 6 % and 10 % more, and the CPU computes 13 % and 5 % fewer misses (the store prices an upload
  by timing it on its own stream, which is the likely cause). That is the whole of the effect. It
  does not show in tok/s outside the spread of the runs: decode after 1k +4 % on the 4070 (both branch runs above both main runs) and +1 % on the
  3060; after 4k -0.4 % and +6 % (one main run on the 3060 read 26.1, the other 28.0); the German
  question -5 % and -1 %; prompts of 1k and 4k between -3 % and +5 %. Two runs of main differ by as
  much as main and branch (decode after 4k on the 4070: 44.1 and 48.5).
- The 4k prompt's token hash differs in every run, main against main as well: which misses run on
  the CPU and which are uploaded depends on timing, and the two paths add in a different order.
  The prompt of 1k gave the same hash in 7 of 8 runs (the first main run on the 3060 differs).
- The load takes the same time as main's (15.9 to 22.3 s on the 4070 and 16.1 to 17.4 s on the
  3060 in every row, the first run of a pair the longer one, load average 5 to 10), and so does
  the unload (0.46 to 0.67 s).
- VRAM: the copy queue costs 128 KiB of the driver's heap (above) and the measurement frees what it
  takes; the slots of both builds were 3.64 and 3.73 GiB.

### What the A/B says

The copy queue is neutral on this machine, with 1 % of the picks missing (one card, the slow card,
both cards) and with 24 % (the two cards with a ballast). It is not a speed claim and the unset
default is not tuned by it. Unset runs the load's rule of the mixture, which picks the queue by the
figures on the card in the log (it took the copy queue on both cards in the runs with misses), and
it never ran slower than main in any row. That is the check the lock policy, the second logical
device and the concurrent sharing of buffers needed (nothing gets slower).

**What was learned, for the issue.** A gain needs an upload that runs beside work that does not
wait for it. As the code reads (not profiled), the upload of a miss sits on the step's critical
path: the host reads the route record, then the missing experts go up, then the layer's expert
kernels run on them. A step of at most 8 rows has little else in that layer to hide the upload
behind, and the next layer needs this one's result. The copy engine does run beside kernels (the
load measures 2.8 ms of 3.1 ms hidden on the 4070 and 19.3 of 20.6 ms on the 3060), and the
store's wait falls by 6 to 9 %, but a step is not made of overlappable work, so decode moves by less
than the spread of the runs. Uploads that began before the router's answer (a prefetch) would have
the overlap to win; that is the pipeline's business and not built here. Until then the copy queue
is a part for a card whose copy engine uploads faster than its compute queue does (the plan names
AMD's SDMA), which no machine here has: both NVIDIA queues upload at the same rate.

The merge bar asks for "an A B A B that shows a gain worth its code" for about 2800 added lines.
The runs above do not show one on either card, so by the rule the change is closed unless the
owner takes it as the base for the AMD run (below), where a faster copy engine could change the
figure. The review's other findings are fixed on this branch.

## What is not done

- **The validation layer** (see above): no run, not for the copy queue and not for main.
- **`--vram` for a miss-heavy run.** Vulkan does not take `--vram` yet (`--vram caps what NVML
  counts for the process on a CUDA device`). The run above takes the video memory with a ballast
  instead (24 % misses on both cards), and still shows no gain.
- **The upload on the copy queue as a writer of its own** (step 7 of the plan, a copy queue that
  would write the staging memory by itself while the host does something else). On both cards the
  load measures the same upload rate on both queues (2.72 against 2.68 ms for 64 MiB on the 4070,
  20.28 against 20.24 ms on the 3060): the write is bound by the host's copy into staging and, on the
  3060, by the bus, so there is nothing a second engine would take over. A card where the load
  measures the copy queue's upload as faster (the plan names AMD's SDMA) would be the trigger.
- **The image tower's RAM home** (step 8, after #450): `qwen3vl/device` on this base is the CUDA tower
  only; its Vulkan twin is #450's and is not on main, so there is nothing yet to move. It already has the
  `uploaded` and `consumed` events both ways, and the ping-pong test above is its test.
- **Prompts of 32k tokens, `tools/agent-replay.py` and `--step-profile` lines.** An exclusive hold is
  limited to a quarter of an hour, a run takes a load and three requests, and the holds queued for
  hours behind other work. The prompts were 1k, 4k and 8k.
- **The plan's model.** `Qwen4-35B-A3B` at `UD-Q4_K_XL` is not on this machine (the paths in other
  lanes' scratch folders are dangling). `Swift-GSQ-RCO-IQ3_XXS` took its place, so the numbers are
  not those of `qwen4-35b-vulkan.md`.

## What a tester with an AMD card runs

Nothing about RADV, AMDVLK or the Windows driver is measured here. Whether RADV lists a family that
only copies (the SDMA engine) depends on its version, and the load log says what was found.

1. Send `vulkaninfo --summary`, the `queueFlags`, `queueCount` and `timestampValidBits` lines of
   every queue family, whether the device lists `VK_KHR_internally_synchronized_queues`, and the
   Mesa or driver version.
2. Build the branch. Load the 35B, the 27B or the model of #345 with `--backend vulkan`, sized to
   the card so that experts come from RAM. Paste the device lines of the load log: the handoff and
   the line that starts `copies on` or `copies stay on` (it holds the figures the rule read).
3. Run `ARES_TEST_VULKAN=1 cargo test -p ares-vulkan --test gpu -- --test-threads=1` plain, then
   with the validation layer from the distribution (`vulkan-validation-layers` or
   `vulkan-validationlayers`, a recent one: an older layer does not know the extension and its
   thread-safety check reports false errors):

   ```sh
   VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation \
   VK_KHRONOS_VALIDATION_VALIDATE_SYNC=true \
   VK_KHRONOS_VALIDATION_SYNCVAL_SUBMIT_TIME_VALIDATION=true \
   ARES_TEST_VULKAN=1 cargo test -p ares-vulkan --test gpu -- --nocapture --test-threads=1 2>&1 \
     | tee validation.log; grep -c 'VUID-' validation.log; grep -c 'SYNC-HAZARD' validation.log
   ```

   Send the two counts, with `ARES_TEST_VULKAN_COPIES=transfer` and with `=compute`, and the same
   on main for a baseline.
4. The A/B with one build: `ARES_TEST_VULKAN_COPIES=compute`, `=transfer`, and unset. The same
   prompts (one of them German), greedy, 256 tokens, with `--step-profile 64`. Send prompt and
   decode tok/s, the load and unload times and the profile lines; RADV's cost of a submission
   matters here (`a_submission_costs_the_host_no_more_with_much_memory_locked_for_the_device`).
5. Look at `dmesg` for amdgpu `sdma` or `comp` ring timeouts or resets during the runs.
6. A card whose copy queue does not work: the device takes one empty submission on it when it opens,
   and waits 5 seconds. If it fails or does not answer, the device is opened again without the queue
   (as main opens it) and the log says so as a warning, `the device opened without its copy queue:
   ...`. Send that line and the `dmesg` lines. `ARES_TEST_VULKAN_COPIES=none` opens every device
   without the queue at once, to run the rest of the steps on such a card (the A/B then has main's
   queues).
