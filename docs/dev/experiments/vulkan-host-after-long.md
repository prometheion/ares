# Vulkan: the host's time of a step after a long sequence (#182)

2026-12-06, the RTX 4070 (device 0) through `--backend vulkan`, NVIDIA 615.78; the 27B
(`Qwen3.8-27B-UD-IQ2_XXS`), `--kv q6 --context 49152 --parallel 2 --ram 10G --step-profile 64`, no
drafter (the file has no MTP block). Each run: two short chats (65 tokens, 128 generated,
temperature 0), one prompt of 31132 tokens built from the architecture documents (128 generated),
two more short chats; one server per run. A is origin/main 91c20b9d, B the branch with the fix
(`PinnedBuffer::for_device`, `docs/dev/architecture/vulkan.md`), runs A B A B with the quiet
lock exclusive. Other agents' tests ran outside the lock: the load at each start is noted, and it
peaked above 300 during A2's first chats.

## What the AMD card showed (#182, #218)

An RX 9070 XT through RADV, main 08629c6: a short chat at 77 tok/s, then a 39204-token prompt,
then a fresh short chat at 13 tok/s; the decode steps after the long prompt took the host
100-113 ms to record against 3.5 ms fresh, the device's commands 28-39 ms, between batches
58-74 ms. The kernel's count of the process's GTT grew from 26 to 1074 MiB in steps of about
150 MiB (one checkpoint place) during the long prompt (`mem-repro.csv` of #218). The cause is
in `vulkan.md` ("Memory for one device is the driver's"): every import of host pages costs
every submission on RADV, about 10 ms each for a GiB.

## On the RTX 4070

Decode speed (tok/s) of the short chats before and after the long prompt, and the host's time
recording a decode step of one row (the mean over the profile lines of 64 steps):

| run | load at start | S1 | S1b | after: S2 | S3 | host recording before | after | ms submitting a step (B) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A1 | 13.5 | 48.74 | 48.73 | 48.76 | 49.33 | 1.18-1.26 | 1.03-1.14 | - |
| B1 | 5.3 | 40.52 | 42.18 | 48.92 | 48.88 | 5.54-9.21 | 1.09-1.15 | 0.05-0.62 |
| A2 | 313.7 | 16.62 | 44.53 | 49.03 | 49.01 | 1.83-3.45 | 1.00-1.21 | - |
| B2 | 13.3 | 47.25 | 48.74 | 48.89 | 48.82 | 1.10-1.63 | 0.96-1.19 | 0.04-0.07 |

- NVIDIA's driver shows none of #182, with or without the fix: the short chats after the long
  prompt decode as fast as before it, and a step's recording stays at about 1.1 ms. The first
  runs on main 08629c6 (load 140-215) and through CUDA said the same (Vulkan 17.9-20.0 tok/s before,
  18.4-18.7 after; CUDA 19.4-20.3 before, 18.9-20.0 after). A submission takes the host 1.5 us
  on both cards with 1 GiB pinned for the device or imported
  (`a_submission_costs_the_host_no_more_with_much_memory_locked_for_the_device`), so this card
  cannot show the fix; the AMD card has to.
- B1's first chats were slower and its steps took 5-9 ms to record while the load fell from a
  peak; its price of a step at load was disturbed too (2 rows: 87.1 ms against 21.5). A2's first
  chat ran at a load above 300. Neither repeats in the other pair.

## Found beside it: attention at 31k cells

In A1, A2 and B2 the decode steps of the long prompt took 199 ms, 179 ms of it in 16 launches
of `attn_item_d256_v8[3,3]` (11.2 ms each); in B1 the same launches took 0.46 ms each and the
step 27 ms (36.8 tok/s against 5.0). The same binary gave both (B1, B2), so it is not the fix;
B1's prompt was read in other pieces (its price table differed). The documentation's table of
the attention kernels has one row of `f16` over 32768 cells at 0.36 ms on this card. (Found on
2026-12-22, #490: those loads had measured the card as one multiprocessor, and a step was cut into
one item for each KV head;
[vulkan-kernels.md](vulkan-kernels.md#the-count-of-multiprocessors-2026-12-22).)
