# Vulkan: the RAM tier and the far pool as the driver's memory, forced on the RTX 4070 (#438, #345)

2026-12-20, the RTX 4070 (device 0) through `--backend vulkan`, NVIDIA 620.85.02. The change is for
AMD's drivers (`vulkan.md`, "AMD's drivers take no host pages at all"); this card cannot show
what it fixes, so the switch `ARES_TEST_VULKAN_HOST_PAGES=allocated` makes the card take the same
path, and the runs ask the other question: does the new path give the same tokens at the same
speed as the host pages imported in place, which is what the NVIDIA driver does and what main
does. Whether it removes the 24 s step is for the AMD card of #345 (the steps of its tester are
in the issue).

The model is the one file of the 35B that this machine has (`Qwen4-35B-A3B-Uncensored-AD-IQ4_XS`,
35.4 GB, expert types Q4_K, Q5_K, IQ4_XS and Q8_0), not the Q4_K_XL of #345 (that folder is gone).
`--backend vulkan --devices 0 --ram 8G --context 131072 --step-profile 64 --drafters none`: 4960 of
the 10240 experts in VRAM, 4533 in the RAM tier of 7.7 GiB, 747 in no tier and read from the drive;
K and V beyond the first 47 pages (128 cells each) in the far pool. Each run is one server on a
fresh usage profile (`XDG_CACHE_HOME` of the run), with three requests at temperature 0:

- S1, a short chat (54 prompt tokens, 128 generated);
- L, a prompt of 48521 tokens (the architecture documents of this repository), 128 generated,
  of which about 42000 tokens of K and V lie in the far pool;
- S2, S1 again after L.

A is the branch with the host pages imported (the default on this card), B the branch with the
switch (`allocated`), M origin/main d17d7940 (the same default path). A1 B1 A2 B2 run under the
exclusive quiet lock, one hold for each two or three runs; M followed A2 and B2 in the hold of
those two. The load average at each start is in the table.

## Speed

| run | path | load at start | load of the model | drive read in the warm-up | price of a 1-row step | S1 decode | L prefill | L decode | S2 decode | unload |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A1 | imported | 4.0 | 33.2 s | 683 MiB/s | 24.3 ms | 43.9 tok/s | 166.0 tok/s | 35.5 tok/s | 46.2 tok/s | 0.4 s |
| B1 | allocated | 10.1 | 27.6 s | 724 MiB/s | 21.6 ms | 40.1 | 172.6 | 37.1 | 50.1 | 0.6 s |
| A2 | imported | 3.4 | 33.2 s | 670 MiB/s | 21.9 ms | 42.0 | 174.4 | 36.8 | 42.6 | 0.4 s |
| B2 | allocated | 10.2 | 54.7 s | 306 MiB/s | 24.2 ms | 41.2 | 170.3 | 35.7 | 47.6 | 0.6 s |
| M | main | 10.1 | 27.1 s | 713 MiB/s | 26.0 ms | 40.6 | 167.9 | 34.3 | 46.4 | 0.4 s |

- The two paths are the same speed on this card: L decodes at 35.5 and 36.8 tok/s with imports and
  at 37.1 and 35.7 with the driver's memory, prefills at 166-174 tok/s in both, and S2 after L is
  as fast as S1 in both (the 24 s of #345 is the AMD driver's, not this one's). The spread of two
  runs of one path (A1 A2: 1.3 tok/s decode, 8 tok/s prefill; B1 B2: 1.4 and 2.3) is as large as
  the difference between the paths. Main's default path is the same as the branch's (M against A).
- B2's load took 27 s longer than B1's. Its warm-up read the same 14 GiB from the drive at
  306 MiB/s instead of 700 (another run's reads were on the drive); the phases of the load that the
  new path changes took the same time (the weights and the engine 5.5 s in B2, 5.3 s in B1,
  6.1 s in A2). Memory the driver allocates is the same cost as pinning the process's own pages
  at load.
- An unload is 0.2 s longer with the driver's memory (0.6 s against 0.4 s), where the pieces of
  the tier are freed one by one (the cause is not measured further). Every run, main's included,
  says in the unload that 85 to 117 MiB of what the model took did not come back (the driver's
  own cache; A 85 MiB, B and M 111-117 MiB).

## Tokens

At temperature 0 every pair of runs part somewhere in the first 50 tokens, whatever the paths,
because the experts in VRAM at a step depend on the timing (a miss is computed on the CPU or
uploaded, and the CPU's sum is rounded another way): the probabilities of the tokens both runs
chose differ by up to 0.2-0.6 nats between two runs of one path. Where the runs part, in tokens:

| pair | S1 | L | S2 |
| --- | ---: | ---: | ---: |
| A1 A2 | 43 | 44 | 50 |
| B1 B2 | 43 | 49 | 50 |
| A1 B1 | 43 | 49 | 50 |
| A2 B2 | 43 | 44 | 50 |
| A1 B2 | 46 | 62 | 62 |
| A2 B1 | 50 | 44 | 53 |
| M A1 | 43 | 47 | 57 |
| M A2 | 50 | 44 | 50 |
| M B2 | 43 | 47 | 57 |

B parts from A where A parts from A: at the same tokens (43 in S1, 44-49 in L, 50 in S2), and at
a near tie each time (S1: ` have` and `:` at 0.03-0.15 nats; S2: ` top` and ` only` at 0.2-0.4
nats in the table of the run that took the other). A run of the same path takes either side, so
the paths differ by no more than a run differs from itself. That a path gives the same tokens
where the steps are the same is held exactly by the tests that fix the tier
(`qwen4exp_runtime`'s `_on_vulkan` tests, which run with the switch, below).

## With the model's MTP block

`--drafters mtp-Qwen4-35B-A3B-Q8_0.gguf` (the block of the base 35B, not of this edit: written in
4 and 2 bits at the first load, which W3 did, 192 s) on the same three requests. W3 and A3 are the
same configuration, so they show the spread.

| run | path | S1 decode | L prefill | L decode | S2 decode | drafts accepted (S1, L, S2) |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| W3 | imported | 44.0 | 136.1 | 39.7 | 56.7 | - |
| A3 | imported | 49.7 | 132.1 | 36.3 | 60.4 | 50 of 95, 62 of 125, 72 of 106 |
| B3 | allocated | 44.5 | 134.3 | 39.7 | 54.1 | 55 of 106, 63 of 108, 72 of 156 |

B3 is inside the spread of W3 and A3 in S1 and L; in S2 it is 4 % under the lower of the two (the
runs part at token 43, and the count of drafts differs with the text). Tokens: A3 B3 part at 11,
44 and 43, W3 A3 at 56, 44 and 65.

## The host's cost of a submission and an upload

`vk_tier_submit_bench 0 0,4,8 [mode]`, the 64 MiB pieces of the tier in the three ways to make
them (`allocated`: the driver's memory; `register`: the process's pages imported one at a time;
`import`: host pages imported into two devices). The submission and the uploads of an expert
are flat in the size in all three on this driver:

| held | allocated: submit, upload, 32 uploads | register | import |
| ---: | --- | --- | --- |
| 0 GiB | 19.5 us, 95.8 us, 2.43 ms | 18.8 us, 96.0 us, 2.44 ms | 18.6 us, 96.0 us, 2.44 ms |
| 4 GiB | 18.7 us, 96.3 us, 2.44 ms | 18.5 us, 96.0 us, 2.44 ms | 18.5 us, 95.7 us, 2.44 ms |
| 8 GiB | 18.5 us, 96.2 us, 2.42 ms | 18.4 us, 96.3 us, 2.45 ms | 19.0 us, 96.2 us, 2.45 ms |

Making the memory takes 0.7 s for 4 GiB as the driver's, 0.4 s as imports of pages the bench
mapped. On RADV the last two columns grow with the size (#438: the kernel's lookup of every page
at each submission); the first column is what the fix is for.

## The process's resident memory

At the end of L (VmRSS = anonymous + file + shmem, GiB):

| run | VmRSS | anonymous | file | shmem |
| --- | ---: | ---: | ---: | ---: |
| A1, A2 | 9.5 | 8.2 | 1.1 | 0.2 |
| M | 11.2 | 8.2 | 2.8 | 0.2 |
| B1, B2 | 18.0, 19.0 | 0.4 | 9.6, 10.6 | 8.0 |

NVIDIA's host-visible memory is counted in the resident set, twice: as shmem (8.0 GiB, the
tier's 7.7 GiB and the far pool) and as file pages (the same size again, on top of the model's
own mapping). The rule for the process's own memory (`ares_vulkan::host_bytes_outside_rss`,
`Device::host_memory_in_rss`) says so only for AMD's drivers (outside the set), and the GPU test
`the_rss_counts_the_drivers_host_memory_as_the_rule_says` measures it where it runs: here a 256 MiB
allocation raised the resident set by 512 MiB with the switch and without. What amdgpu does is
not measured here; the test of the AMD tester shows it (`vulkan.md`).

## What ran

All with `--test-threads=1`, release builds of the branch, the RTX 4070 (and the RTX 3060 where a
test names two), each with the switch unset and with `allocated`; load average at the starts
4-26:

| suite | unset | `allocated` |
| --- | --- | --- |
| `ares-vulkan` `gpu` (36 tests, the new RSS, EFAULT and refusal tests among them; run again on the last tree) | 36 passed | 36 passed |
| `ares-vulkan` `gpu`, two cards (the shared buffer, refusal, submission cost) | 3 passed | 3 passed |
| `ares-vulkan` `attention` (12; one measures workgroups and is load-sensitive) | 12 passed (before the last changes of this branch) | 12 passed |
| `ares-vulkan` `mesh` (9; the host route is refused by name under the switch) | 9 passed | 9 passed |
| `ares-runtime` `expert_vulkan` (the tier, the far pool and the limit on the device) | 3 passed | 3 passed |
| `ares-gpu` `backends`, with CUDA | 4 passed | 4 passed |
| `ares-gpu` `mixture_traits`, with CUDA | 1 passed | 1 passed |
| `ares-model` `qwen4exp_device` `vulkan` (6, one card) | 6 passed | 6 passed |
| the same on two cards (split by layers, refusal) | 6 passed (one skipped by the card's rule) | 6 passed (the refusal ran) |
| `ares-model` `qwen4exp_runtime` `vulkan` (5: far pool, drafts, MTP) | 5 passed | 5 passed |
| `ares-model` `qwen4_dense` `vulkan` (1) | 1 passed | 1 passed |
| `ares-model` `layers_vulkan` (4) | - | 4 passed |
| `ares-server` `real_qwen4` `qwen4_35b_answers_on_vulkan_devices` | 1 passed (one card), 1 passed (one card and two split by layers) | 1 passed (one card) |

The two-card placement of the 35B is not run with the switch: a RAM tier over several devices is
refused where one takes no host pages (the refusal is the test above).

## Found beside it

- The step record (the one pinned buffer that every device thread reads) was left out of the
  import on a device whose rule is "the driver's memory", so a model over several devices of which
  one is AMD's would have failed in its first step. (A mixture's RAM tier is refused over such
  devices; dense models are not built over several Vulkan devices; but a process with several
  devices open shares the record all the same.) It is now `PinnedBuffer::shared`, an import into
  each device that can import (`Device::can_import_host`). The first version of this fix made
  every `PinnedBuffer::new` such an import where several devices are open, which put the model's
  buffers of the expert store, the boards and the rest into every AMD card's list of imports, the
  cost this change removes; the review caught it, and `PinnedBuffer::new` is the device's own
  memory again on such a device. The refusal by rule stays for `HostRegistration`, the caller's
  own pages. The mesh's host route is refused by name for a device that takes no host pages,
  whoever asks for the route (the mesh tests caught that `Mesh::with_route` took it through the
  shared ring).
- The usage profile of the experts is kept in `$XDG_CACHE_HOME/ares` (else `~/.cache/ares`) and
  fills the tiers at the next start, so two runs one after the other with one cache directory
  would not start alike. The runs here use a directory of their own each.
