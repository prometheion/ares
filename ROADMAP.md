# Ares roadmap

What comes next, in order. The details of each item are in the GitHub issues named here. This file says only what comes when. Every open issue has its place below. What is done leaves it and is in `CHANGELOG.md`.

## Models

Ares runs GGUF models of the newest architectures. Today it supports:
- the dense hybrids Qwen3.5 and Qwen3.8 (27B);
- the mixtures Qwen3.8-Flash-Next and Qwen4-35B-A3B (`qwen4exp`);
- Muse Glimmer 1.5 30B (`muse-glimmer`, dense with sliding-window attention), text and images. Video waits for a decoder under a licence Ares can take.

Coming:
- Qwen4-4B, Qwen4-27B (dense) and Qwen4-Flash (a mixture), all `qwen4exp`. The dense ones load and run today.
- After the first release (section 2): #411 Mistral 5 Nano (NemoChonk-Nano-95B-A7B) now, and after the profile #320 DeepSeek-V4.1-Flash, a very large mixture on small hardware (in work by a contributor). DeepSeek's new parts are built as pipeline parts for the models that will share them: compressed K and V shared across layers, a sliding window beside sparse selection, hyper-connections, n-gram tables, a second drafter, FP4 experts.

## 1. The first release: 0.1.0

It is out: one server binary for Linux x86_64, which runs on CUDA where the NVIDIA driver is there and on Vulkan otherwise. Linux only: no Windows or WSL. Its fixes land on `main` and come as 0.1.1, 0.1.2 and so on.

## 2. After the first release: 0.2.0

All that follows here lands on `dev/0.2` and becomes 0.2.0 (`docs/dev/releases.md` on `main`). Work on that branch has begun.

In this order: Mistral 5 Nano is finished, then comes the profile of agent runs, beginning with prompts, then what it finds is built, and then DeepSeek-V4.1-Flash and Hy4.1-flash follow. Those two are support for more models and make nothing faster for the others, while every model gains from the profile, and a new one starts on what it leaves. Bugs and features run beside it the whole time.

### 1. Mistral 5 Nano

Both pipelines read a model's description, so a new model becomes a description and the few kinds of layers, experts and routers that it needs first. #411 Mistral 5 Nano is the first one on the general mixture pipeline, and in work: on `dev/0.2` it runs through the server, on CUDA and Vulkan, and drafts with its MTP block. Images, faster prompts and a better rule for its drafts are in review. Each model also gets defaults of its own: a context that fits what it costs in memory, and the sampling its maker recommends, which its file names.

### 2. The profile (#451)

**Kernels (#545), all along.** Each kernel is set beside its card's peak and beside the engine that does the same work fastest, on RTX 30, 40 and 50 cards first; Turing (#26) and AMD through HIP (#514) follow with testers who have such cards. Where another engine is clearly faster and its licence allows it (Strata, Basalt, Radiance, Caldera), its kernel is taken over first and improved after. It stays if the results are right and a whole step gets faster. In this order: prompts of dense models, the stream mixers of prompts, the experts' rows, attention in long prompts, steps of several rows.

**Prompts first (#541).** Other engines read prompts of the same or a like mixture two to five times as fast as Ares on several cards (#610 and our own runs), and with several agents prompts are most of the time. Each stage of a prompt is set beside the fastest engine on the same card, and what is better there is taken over where the licence allows it. Several waiting prompts in one pass belongs to it (#540).

**Then the rest of an agent run.** One profile, dense models and mixtures, for three goals in this order: many requests at once, several models side by side over the unified expert cache, and little RAM through SSD streaming: decode at long context, the prompt cache, and the short new part of each turn.

**It compares with other engines.** Each stage is set beside Strata, or llama.cpp where it is the faster one (on AMD Radiance and Caldera; Basalt on RTX 50 cards alone, once Ares has kernels made for them), and beside what the card's peak allows, so that it shows where time is lost and not only where it goes. What decides is the throughput of 2, 4 and 8 agents at once, where Ares is to be clearly ahead, even where the first of them waits longer for its first token; then the speed for the RAM held; the speed of one request alone comes third.

**It goes through six parts.** Each gathers the levers known so far with what was measured, gives every one a number for a whole agent run, and adds what the profile finds. A lever is then built, joined with others into one design, or struck out because it is not worth it:
1. #541, **prompts of mixtures**, the decode right after them (#424: half speed in the first 300 tokens after a 32K prompt), and K and V beyond VRAM;
2. #540, **several requests at once**, steps and the host;
3. #542, **SSD streaming and little RAM**. The goal: half of a mixture's experts on the drive, and hardly any slowdown. One rule for an expert that only the drive holds: read it, have the CPU compute it, stand in for it, or leave it out (**#94**, opt-in, as it changes the output). Leaving out is measured: on Qwen4-35B at Q6 with 8 GiB of RAM decode is twice as fast, with a smaller change of the answers than a 3-bit quant makes. Next are real tasks with it, and a better guess of the next experts;
4. #543, **two and more cards**;
5. #544, **drafting**;
6. #545, **kernels, card classes and the CPU**: what the early round left, and the CPU's part.

Beside them: #161 (a turn asked again resumes at its prompt's end), #342 (prompts near a million tokens), #367 (Vulkan's first start), and the experiments #43 and #445 where the profile speaks for them.

### 3. What it finds

- Cheap changes with a clear gain are built at once.
- **The mixture pipeline as one design:** how experts move through drive, RAM and VRAM and when they are fetched, how prompts and replies are batched, and how the pages of K and V are laid out. New approaches are welcome even where they rewrite much of it. Ideas are tested against recorded agent runs before they are built.

### 4. More models

#320 DeepSeek-V4.1-Flash with its drafter DSpark: a contributor's implementation (#555) is the reference for it, and it goes into the general pipeline step by step. Its description, its CPU reference and the host's part of its n-gram tables are on `dev/0.2`. Most of its experts lie on the drive, so it gains from what the profile brings there. Then #566 Hy4.1-flash, which shares nearly all of its parts with Mistral and DeepSeek.

### Beside them: bugs and features

These do not wait for the profile.
- **Bugs:**
  - the prompt cache: #29, #364, #483 (a very long prompt resumed from its middle), and #552 (idle conversations of a dense Qwen4 keep their place in VRAM);
  - Vulkan: #533 (long prompts pause on NVIDIA's own driver);
  - drafting and determinism: #356, #82, and what is left of #363;
  - server bounds: #402;
  - inputs: #471 (NVFP4 files with a scale for each matrix; done on `dev/0.2`).
- **Features:** #360, #27, #282, #328, #310, #312, images in decisions (#82), and #22 (DFlash2 on a mixture split by layers, planned for 0.1.2).
- **AMD through HIP/ROCm** (#514): Ares's CUDA kernels compiled for AMD cards, with what Caldera (Basalt on ROCm) has worked out for them. It is on `dev/0.2` and computes right on the first card, an RX 9070 XT, where with several agents it finishes 1.5 to 1.6 times as many turns as Vulkan, so HIP is the default there; RDNA 3 and RDNA 2 have run on no card yet ([how to test it](https://github.com/prometheion/ares/blob/dev/0.2/docs/dev/hip-testing.md)). Once testers have shown that it runs and is faster than Vulkan on the same card, it becomes the way for Radeon cards from RDNA 2 on.
- **Vulkan** is then for what CUDA and HIP do not reach: Intel's GPUs (#256) and integrated GPUs with unified memory (#207), which run on one tried so far and wait for reports from others, and older cards without fast 16-bit floats or matrix units. What was planned to tune it for new Radeon cards (#439, a transfer queue for uploads; attention for wide windows in #42) is not needed for RDNA 4, where HIP is the faster way; it waits for RDNA 3 and RDNA 2.
- **FP4 on Blackwell** (#444): Basalt's prompt kernels for NVFP4 and MXFP4 files, taken over once such files load right (#471).

## Tests

Hardware checks run between the steps above, not as a step of their own.

## When Qwen4 is complete

When Qwen4-Flash and Qwen4-27B are released and run, **Qwen3.8-Flash-Next and Qwen3.8-27B leave the supported models**. Ares keeps nothing for compatibility. Dropping the 27B may retire the `qwen35` architecture altogether.
