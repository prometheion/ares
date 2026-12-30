# Dense models over several Vulkan cards, and `--vram` on Vulkan (#42)

Measured 2026-12-24 on the RTX 4070 (PCIe 4.0 x16) and the RTX 3060 (PCIe 3.0 x4), 12 GiB each,
NVIDIA 620.85.02, through the server (`ares`), greedy, thinking off. No card of AMD's or Intel's
has run it.

The client: a prompt of made-up Python functions (3906 or 15 348 tokens) with a question and 200
tokens of reply, a second question behind it (27 rows to compute, the rest from the prompt cache),
two short requests at once with 200 tokens each, one of them again alone with 300. English and code
only.

## Two cards

Qwen3.8-27B UD-Q4_K_S (14.3 GiB, no card here holds it alone), split by layers over both cards by
the copy rate measured at load (0.59 / 0.41), a context of 40 960 tokens, two slots, `--ram 4G`,
K and V in q8. On a quiet machine (an exclusive hold, load 13 falling to 2), one run each, 05:40 to
05:49. Vulkan against CUDA's split by layers of the same build.

| | Vulkan, no drafter | CUDA, no drafter | Vulkan, default | CUDA, default |
| --- | --- | --- | --- | --- |
| Prompt of 3906 tokens, tok/s | 844 (641) | 1154 | 804 | 1155 |
| Its reply, tok/s | 23.5 (21.6) | 23.9 | 34.7 | 47.3 |
| Second question from the cache: the prompt, ms | 151 (168) | 114 | 162 | 113 |
| Its reply, tok/s | 23.1 (23.4) | 23.9 | 37.7 | 60.8 |
| Prompt of 15 348 tokens, tok/s | 440 | 1123 | 540 | 1125 |
| Its reply, tok/s | 21.3 | 23.0 | 35.5 | 44.5 |
| Second question from the cache: the prompt, ms | 249 | 117 | 256 | 118 |
| Its reply, tok/s | 21.7 | 23.0 | 44.3 | 68.1 |
| Two requests at once, tok/s together | 46.1 (43.6) | 46.7 | 68.4 | 87.3 |
| One of them alone, tok/s | 24.0 (23.8) | 24.3 | 74.2 | 129.5 |
| `nvidia-smi` at the peak, MiB | 9859 and 6603 | 9534 and 6738 | 9757 and 7489 | 9614 and 7724 |
| Until the server takes requests, s | 31.3 (18.1) | 15.6 | 40.3 | 34.7 |

In brackets a second load of the same, the last of the hold. The default drafter was the MTP block on both (the
official DFlash2 file came too slowly to be fetched within the load's five minutes, and every load
asked for it anew, which is about 15 s of the default loads' time). Of Vulkan's first load 14 s
were the driver making the kernels' pipelines.

- **Decode is CUDA's.** The step waits for the weights to be read, on both cards in turn.
- **Two requests at once give nearly twice the tokens of one**: both rows go through each card in one step.
- **Long prompts are slower**, 2.1 to 2.6 times at 15 000 tokens: Vulkan's attention over many
  cells (an open point of #42), on one card as on two.
- **Two loads differ by a quarter in prompts** (844 and 641 tok/s). A tenth is the choice of weight
  layouts, which put 144 and 196 matrices of the RTX 4070 into the file's layout (a step of 512 rows took
  474 and 521 ms); the rest is a pause ([below](#one-card)).
  That choice times both layouts of every shape at load, and its times of one row moved by 25 % between
  loads there (22.5 to 26.5 ms a decode step's products). In the default run 184 matrices went
  there, and a step of 5 to 16 rows cost 71 ms where another load measured 45 to 67: the replies of
  that other load, beside other lanes' builds, were 42.1 to 123.7 tok/s and two at once 81.4; a
  third load, in the second hold, 36.7 to 93.3 and 59.6. The choice is the same code on one card. Since
  #533 six loads on Vulkan chose the same on the RTX 4070 ([`vulkan-pauses.md`](vulkan-pauses.md#one-submission-a-probe)).

**DFlash2** (`--drafters <file>`, Q2 chosen at the first load, a context of 24 576 tokens), with other lanes' builds beside
(load 22 to 30): Vulkan read 3906 tokens at 695 tok/s, replied at 33.0, 65.2 and, alone, 118.8,
two at once at 75.1; CUDA 1065, 49.0, 81.6, 137.5 and 99.5.
`drafters_under_a_layer_split_draft_what_they_draft_on_one_device` (the IQ2_XXS file) accepted 0.930
of the drafts on two Vulkan cards and 0.947 on one, with the greedy text of no drafter.

**The host carries the rows** (`ARES_TEST_VULKAN_HOST_PAGES=allocated`, the route of an AMD card
beside another and of two vendors), in the same hold: 775 tok/s of prompt, replies at 23.0, 23.5
and 24.0, two at once 45.8, ready after 19.8 s. Between the two loads of the route through shared host pages, so
its price is within the difference between loads.

**Muse Glimmer 1.5 30B** UD-Q4_K_XL, split by layers, a context of 24 576 tokens: 836
tok/s for 3580 tokens of prompt, replies at 22.2 and 22.7 tok/s, 219 rows of a second question in 459 ms,
two at once 42.2 tok/s together, ready after 19.8 s, 9154 and 6119 MiB at the peak (a second exclusive hold,
07:28 to 07:35, load 4). With main's rings of every format (#520) merged and builds beside, 827 on Vulkan and 1074 on
CUDA's split by layers, replies at 22.4 and 22.9, and the replies began with the same text on both.

**CUDA's split by layers against main's.** The hand-over is shared code and changed for CUDA too (parcels
of 256 rows at most, a sender that may wait on the host, a mesh for each pair). The same 27B on CUDA with
`--split layer`, no drafter, main (17bba22a) and the branch in turn, two loads each, in an exclusive hold,
09:42 to 09:47, load 5:

| | main | the branch |
| --- | --- | --- |
| Three prompts of 3661 to 3670 tokens, tok/s | 1157 to 1185, mean 1168 | 1165 to 1185, mean 1173 |
| A prompt of 14 015 tokens, tok/s | 1136, 1133 | 1140, 1137 |
| 426 rows behind the cache, a step in two parcels where main sends one, tok/s | 688 to 696, mean 692 | 691 to 702, mean 697 |
| Replies, tok/s | 24.0 | 23.9 |
| Replies behind 14 015 tokens, tok/s | 23.2 | 23.1 |
| Until the server takes requests, s | 17.8, 8.7 | 15.8, 7.8 |

Prompts are as fast. Replies are 0.1 tok/s (0.4 %) lower in both loads. The branch also has what main got
after 17bba22a (#519 to #521); which change it comes from was not looked for.

**An image** in a prompt of the split 27B (`--mmproj`, the tower on one of the cards): a red circle left of a blue
square, 640 x 400, named right, 1.9 s from the request to the end of the sentence.

## One card

**Main against the branch**, Qwen3.8-27B UD-IQ2_XXS (which one card holds) on the RTX 4070, no drafter:
main (17bba22a) and the branch in turn, four loads each, three cold prompts of 3900 tokens a
load, 07:43 to 07:49, other lanes' builds beside (load 21 to 28).

| | main | the branch |
| --- | --- | --- |
| Prompt, tok/s | 702 to 713, mean 706 | 694 to 714, mean 703 |
| Reply of 60 tokens, tok/s | 44.1 to 47.5, mean 46.8 | 45.5 to 47.4, mean 46.8 |

**Prompts pause at times on Vulkan, on main as on the branch.** In the quiet second hold (A B A B, one
prompt a load) main read at 722 and 714 and the branch at 641 and 591, with the same prices of a step
measured at load (512 rows in 622 to 632 ms) and the same first 2560 tokens (3.31 to 3.37 s): the rest took
0.7 and 1.2 s longer. So both were run again in turn, six loads each with three prompts of 3900 tokens, 08:09
to 08:15, load 12 falling to 8, half of them without the sampling by `nvidia-smi`:

| | main | the branch |
| --- | --- | --- |
| Prompts without a pause (5.4 to 5.8 s) | 9 of 18 | 8 of 18 |
| With one, the longest | 10.1 s | 10.0 s |
| Mean of all 18 | 6.37 s | 6.38 s |

The pause is 0.1 to 4.7 s long and lies behind the first two or three thousand tokens. The sampling did not
make it (3 of main's 9 unsampled prompts had one, 6 of the branch's), and in the 24 prompts under a load above 20
there was none. It is in some of the runs above on two cards too (641 of 844 tok/s). It is NVIDIA's
driver, which profiles running pipelines ([`vulkan-pauses.md`](vulkan-pauses.md), #533).

**One card against two**, the same file and the same build in the second hold, a context of 40 960 tokens:

| | RTX 4070 | both, by layers |
| --- | --- | --- |
| Prompt of 3906 tokens, tok/s | 641 and 591 (694 to 714 above) | 661 |
| Prompt of 15 348 tokens, tok/s | 419 | 416 |
| Replies behind them, tok/s | 46.2 to 46.8, 40.6 | 39.7, 33.9 |
| Two requests at once, tok/s together | 80.8 to 85.5 | 71.2 |
| `nvidia-smi` at the peak, MiB | 8560 to 8687 | 5605 and 3472 |

The split decodes slower than the faster card alone, as the RTX 3060's part is read at two thirds of
the rate, and gives room for a longer context.

## The cap (`--vram`)

What `nvidia-smi` showed for the process at its peak, looked at every 0.2 s from the start of the
load to the stop; the plan had the cap less 256 MiB. Other lanes' builds ran beside these (load 10
to 30), so their speeds are left out.

| Model | Cards and cap | Peak, MiB | Cap, MiB |
| --- | --- | --- | --- |
| Qwen3.8-27B UD-Q4_K_S, no drafter, the context by the plan (17 408 tokens) | both, `0:9500M,1:7G` | 9187 and 6119 | 9500 and 7168 |
| Qwen3.8-27B UD-IQ2_XXS, no drafter, the context by the plan | RTX 4070, `9G` | 8983 | 9216 |
| Qwen4-35B-A3B IQ3_XXS, `--ram 8G`, no drafter, 65 536 tokens | both, `0:7G,1:6G` | 6881 and 3540 | 7168 and 6144 |
| Qwen4-35B-A3B IQ3_XXS, `--ram 8G`, its MTP block, 65 536 tokens | RTX 4070, `8G` | 7927 | 8192 |
| Qwen3.8-27B UD-Q4_K_S, a first load without `--drafters`: the MTP block, DFlash2 in Q4 and Q2 and both together are loaded in turn and compared, then the chosen one serves; the context by the plan (100 352 tokens) | both, `0:11G,1:10G` | 10 965 and 9559 | 11 264 and 10 240 |
| Qwen3.8-27B UD-Q4_K_S, its MTP block, the image tower (`--mmproj`) and a prompt with an image, the context by the plan (81 920 tokens) | both, `0:11G,1:9G` | 11 048 and 8044 | 11 264 and 9216 |
| Qwen3.8-27B UD-IQ2_XXS with its MTP block and Qwen3.5-0.8B Q4_K_M, loaded together from a preset file, 8192 tokens each, both answering at once | RTX 4070, `10G` | 9355 | 10 240 |
| Qwen3.5-0.8B Q4_K_M, no drafter, the context by the plan (`tests/gpu/real_vulkan_cards.rs`) | RTX 4070, `1600M` | 1264 | 1600 |

The second card of the split 27B and 35B stays far under its cap, since the split by layers follows
the cards' speed and the context is the same on both.

The most a process went over its plan was 40 MiB of the 256 (the run with the image tower); without a
cap, where the plan is the room a card has, 141 and 146 MiB were seen beside a plan of the 27B.

**What NVIDIA's `heapUsage` leaves out** (NVML's count of the process less `VK_EXT_memory_budget`'s):
4 to 9 MiB when a device has just opened, 169 MiB on the RTX 4070 and 195 MiB on the RTX 3060 after
the 27B's load with its about 100 to 130 pipelines. A cap held by `heapUsage` alone, as on a driver without
an outside count, would so be passed by up to that much, were it not for the 256 MiB left.
