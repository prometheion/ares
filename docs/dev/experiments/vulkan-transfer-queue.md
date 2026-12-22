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
long, the two together (the upload on the copy queue), and a 2 MiB upload followed by an event and
a small kernel that waits for it (the split handoff), each the fastest of three after one to warm
up, as host wall time. Quiet machine, milliseconds:

| | 64 MiB upload, copy / compute queue | kernels alone | together | hidden | handoff, copy / compute queue | decision |
| --- | --- | --- | --- | --- | --- | --- |
| RTX 4070 | 2.72 / 2.68 | 2.96 | 3.12 | 2.57 | 0.117 / 0.108 (spread 0.001) | compute |
| RTX 3060 (PCIe 3.0 x4) | 20.28 / 20.24 | 19.94 | 21.07 | 19.21 | 0.705 / 0.713 | copy queue |

- Both cards hide nearly all of the shorter of the kernels and the upload when they run together,
  so the copy engine runs beside the kernels. The two queues upload at the same rate.
- The 4070's handoff is 8 microseconds longer through an event, which is more than the spread of
  its repeats, so the rule keeps it on the compute queue. That figure is close to the rule's line:
  at a load of 35 and in two of five runs at a quiet machine the 4070 took the copy queue instead
  (a handoff 0.124 against 0.118 ms with a spread of 0.01). The A/B below says the choice does not
  matter there.
- A copy inside the device is slower on a copy queue than on the compute queue (50 copies of
  16 MiB: 15.2 against 2.3 ms on the 4070, 18.3 against 5.3 ms on the 3060), which is why the
  rule times uploads, the store's use, and nothing else.
- The measurement took 101 ms on the 4070 and 513 ms on the 3060, 12 uploads of 64 MiB at the
  3060's 3 GB/s. The plan had guessed 30 to 60 ms. It holds 64 MiB of page-locked memory and
  192 MiB of video memory while it runs, and gives them back (the heap is unchanged after it,
  `the_load_measures_what_overlap_gains_and_chooses_the_copy_queue_by_the_rule`).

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
own pairs match each other), which is the machine and not the condition. The load takes 0.15 s longer
on the branch for the 27B once the files are in the page cache (4.81 against 4.66), and 0.1 to 0.25
s for the 0.8B (1.48, 1.62 against 1.36): that is the measurement of the load, 100 ms on the 4070.
The 27B's Q4_K_S file does not fit one card, and the dense path has no split over cards on Vulkan,
so the plan's two-card 27B run does not exist; the IQ2_XXS file of `vulkan-host-after-long.md` took
its place.

### What the A/B says

The copy queue is neutral on this setup, in every placement the machine can make: one card, the slow
card, both cards. That is expected: misses are 0.03 to 1.2 % of the picks and the rest of the
time is the kernels. It is not a speed claim and the unset default is not tuned by it. Unset runs
the load's rule, which picks the queue by the figures on the card in the log, and it never ran
slower than `compute` or main in any row. No row is slower than main either, which is the check the
lock policy, the second logical device and the concurrent sharing of buffers needed (nothing gets
slower). A machine with more misses than these (the plan's `--vram` cap does not exist on Vulkan:
`--vram caps what NVML counts for the process on a CUDA device`) would show more; the tester's AMD run
below is the place to look.

## What is not done

- **The validation layer** (see above): no run, not for the copy queue and not for main.
- **A miss-heavy run.** The plan wanted about 42 % of the slots in VRAM through `--vram 7G`; Vulkan
  does not take `--vram` yet (`--vram caps what NVML counts for the process on a CUDA device`).
  On device 0 the plan finds room for 78 % of the experts in slots (8.8 GiB) and 1.1 % of the picks
  miss; on both cards 0.03 %. The copy queue had little to win, and a card with a higher share of
  misses is the place to look (a tester's).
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
