# Ares roadmap

What comes next, in order. The details of each item are in the GitHub issues named here. This file says only what comes when. Every open issue has its place below. What is done leaves it and is in `CHANGELOG.md`.

## Models

Ares runs GGUF models of the newest architectures. Today it supports:
- the dense hybrids Qwen3.5 and Qwen3.8 (27B);
- the mixtures Qwen3.8-Flash-Next and Qwen4-35B-A3B (`qwen4exp`);
- Muse Glimmer 1.5 30B (`muse-glimmer`, dense with sliding-window attention), text and images. Video waits for a decoder under a licence Ares can take.

Coming:
- Qwen4-4B, Qwen4-27B (dense) and Qwen4-Flash (a mixture), all `qwen4exp`. The dense ones load and run today.
- #411 Mistral 5 Nano (NemoChonk-Nano-95B-A7B), text and images, which runs on `dev/0.2`. After the new mixture pipeline #320 DeepSeek-V4.1-Flash, a very large mixture on small hardware (in work by a contributor). DeepSeek's new parts are built as pipeline parts for the models that will share them: compressed K and V shared across layers, a sliding window beside sparse selection, hyper-connections, n-gram tables, a second drafter, FP4 experts.

## 1. The first release: 0.1

0.1.0 is out: one server binary for Linux x86_64, which runs on CUDA where the NVIDIA driver is there and on Vulkan otherwise. Linux only: no Windows or WSL. Its fixes land on `main` and come as 0.1.1, 0.1.2 and so on ([releases](https://github.com/prometheion/ares/releases)).

- **0.1.1** is out. It holds fixes alone.
- **0.1.2** is complete on `main` and is being released. It mends a fault that could compute an expert of a mixture from the wrong place in VRAM, frees the GPUs at a stop before the drive has the whole prompt cache, and brings pictures in decisions (#82) and DFlash2 on a mixture split by layers over two cards (#22).

## 2. After the first release: 0.2.0

All that follows here lands on `dev/0.2` and becomes 0.2.0 (`docs/dev/releases.md` on `main`). Work on that branch has begun.

The profile of agent runs (#451) is done ([its page](https://github.com/prometheion/ares/blob/dev/0.2/docs/dev/experiments/profile-pc.md)). In short: a model that does not fit into RAM waits for the drive for most of a turn, because each waiting prompt reads the same experts again; the others are held by kernels, mostly those of prompts. What follows from it, in this order:

### 1. Kernels

- **The experts of prompts in int8** on NVIDIA's cards, chosen by a measurement at load (#444), and **attention in prompts**, where neighbouring rows read their cells together. Both are built and in their last checks.
- Then the dense products of prompts (the 27B, Muse Glimmer) in int8, if a bench with real weights bears it out, and steps of 9 to 64 rows, which many parallel replies need (#545).
- FP4 for NVFP4 and MXFP4 files on RTX 50 cards (#444).
- **K and V formats:** a default for each model, K and V apart, by measurement. FP8 and NVFP4 join for the models that were trained with them, the indexer's keys included, which halves what Mistral 5 Nano's take in VRAM.

Somewhat more rounding is accepted where it buys speed, as long as the model predicts real text as well as before.

### 2. SSD streaming (#542)

- Experts that VRAM holds already are no longer read from the drive (done).
- **Several drives at once:** `--model-copy` names directories on other drives, and experts are read from all of them by each drive's speed. With two drives Mistral 5 Nano finishes about 60 % more turns a minute here. Ares is to make the copies itself.
- The goal stays: half of a mixture's experts on the drive, and hardly any slowdown.

### 3. The new mixture pipeline

One design for how experts move through drive, RAM and VRAM, how prompts and replies share the cards, and where each part of a model lies. Three rules lead it: a wait of one request (for the drive, the link, another card) is used for the work of the others; an expert is read once for all who need it and is not thrown out while somebody will need it soon; no request starves. It is built piece by piece, and each piece must be at least as fast and right as what it replaces:

1. Waiting prompts share one pass (#540, #541), and a context takes VRAM as it grows, not at load. Both are in work.
2. Replies and prompts as small tasks that fill each other's waits, on one card, then on several unequal cards (#543), with one placement by each card's speed, memory and link in place of a split by layers or tensors.
3. One queue for the drive, drafts chosen by where their experts lie (#544), several models on one set of cards, and leaving out experts as an option (#94).

It is to be ready for models that run layers several times a token, and for integrated GPUs with unified memory (#207).

What decides is the throughput of many agents at once, then the speed for the RAM held; one request alone comes third. Prompts near a million tokens (#342) and the findings of testers' cards (#610) are measured again on it.

### 4. Mistral 5 Nano, the rest

#411: a comparison with Basalt on the same RTX 5060 Ti, and its DFlash2 drafter, which needs an attention layer without rotation.

### 5. More models

#320 DeepSeek-V4.1-Flash with its drafter DSpark: a contributor's implementation (#555) is the reference for it, and it goes into the general pipeline step by step. Most of its experts lie on the drive, so it gains from the sections above. Then #566 Hy4.1-flash, which shares nearly all of its parts with Mistral and DeepSeek.

### Beside them: bugs and features

- **Bugs:**
  - the prompt cache: #364, #638 (Flash-Next loses pages before the drive has them), #637 (memory the driver refuses to lock), and #552 (idle conversations of a dense Qwen4 keep their place in VRAM);
  - drafting and determinism: #356, #574, #82, and what is left of #363;
  - #640 (decisions with Muse Glimmer), #424 (slow decode right after a long prompt).
- **Features:** #650 (watts and energy a turn, in the metrics and the log), #360, #282, #328, #310, #161, and what is left of #312. Experiments where there is room: #43 and #445.
- **AMD through HIP/ROCm**: it is the default on RDNA 4, where with several agents an RX 9070 XT finishes 1.5 to 1.6 times as many turns as through Vulkan. RDNA 3 and RDNA 2 have run on no card yet ([how to test it](https://github.com/prometheion/ares/blob/dev/0.2/docs/dev/hip-testing.md)); they stay on Vulkan until then.
- **Vulkan** (#42) is for what CUDA and HIP do not reach: integrated GPUs, Intel's GPUs and older cards. What it had for new NVIDIA cards alone is gone from `dev/0.2`.

### Before 0.2.0 is released

- The new kernels run on an RTX 50, an RTX 20 and an AMD card, and the smaller Vulkan backend on an integrated GPU.
- A comparison with vLLM and SGLang, which are made for parallel requests, on the same cards: turns a minute and energy a turn by the number of agents.

## Tests

Hardware checks run between the steps above, not as a step of their own.

## When Qwen4 is complete

When Qwen4-Flash and Qwen4-27B are released and run, **Qwen3.8-Flash-Next and Qwen3.8-27B leave the supported models**. Ares keeps nothing for compatibility. Dropping the 27B may retire the `qwen35` architecture altogether.
