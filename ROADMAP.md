# Ares roadmap

What comes next, in order. The details of each item are in the GitHub issues named here. This file says only what comes when.

## Models

Ares runs GGUF models of the newest architectures. Today it supports:
- the dense hybrids Qwen3.5 and Qwen3.8 (0.8B, 27B);
- the mixtures Qwen3.8-Flash-Next and Qwen4-35B-A3B (`qwen4exp`).

## 1. Qwen4-35B-A3B through the mixture pipeline

Qwen4-35B-A3B shares its architecture with Flash-Next. It is meant to run on ordinary machines, not only on large ones.
- **One card first.** A single GPU, then two. A machine with **16 GB of RAM and about 4 GB of VRAM** must run it, with experts and the n-gram table streamed from the SSD.
- **K and V in RAM.** Qwen Sparse Attention reads a fixed amount a step whatever the context, so K and V live in RAM, and the VRAM goes to the expert tier. Flash-Next gets the same.
- **RAM in a fixed order.** K and V of running sequences first (required), then the expert tier, then the prompt cache, which gives way first.
- **MTP that never costs.** The MTP block's experts must not displace the trunk's. Draft windows are priced by the misses their rows cause (#17), and the drafted rows' experts are read ahead (#21). See also #184 and #186.
- **One code path** for every `qwen4exp` model.
- Follow-ups: #183 (closeness to the reference), #185 (an n-gram table from another file), #187 (quant recommendation for mixtures).

## 2. Two pipelines

The code is cleaned up into **a mixture pipeline and a dense pipeline**, each for every model of its kind, on CUDA and Vulkan. A model adds only what its architecture needs: its layer graph and its tensors. New features and new models then land in one place. See #47, #48, #49, #50.

## 3. Drafting on mixtures

What step 1 leaves of drafting on Flash-Next and Qwen4:
- the drafter chosen at load by a margin, not within the noise (#164);
- DFlash on mixtures (#22, #74, #75);
- several prompts read in one pass (#172), and a prompt of higher priority beside a paused one (#173).

Beside it, a Vulkan bug: decode slows down after a long sequence on RDNA4 (#182).

## 4. SSD streaming

A slow drive should not be the user's problem: Strata's speed with much less RAM. This is measured in bytes read a token.
- One read per expert, and a faster miss path with AVX-512 VNNI CPU kernels (#16, #13).
- Prefetch within the drive's budget (#93).
- Stand-in experts and pruning (#94, #28).
- The prompt cache with little RAM, and a checkpoint at the end of a prompt (#161, #77, #80, #19, #29, #30).

## 5. Kernels and the dense models

- The 27B's gaps to llama.cpp, and i-quants in the device layout (#18).
- Attention and few-row steps (#15, #14, #150).
- Expert kernels (#27, #57).
- Image input (#20).

## 6. Vulkan to parity

**Targets:** AMD, Intel and older NVIDIA. Everything CUDA has, Vulkan gets, in this order:
1. mixtures;
2. several cards;
3. the image tower;
4. DFlash;
5. `--vram`;
6. tuning.

Open: #42, #134, #174, #143, #144, #145, #146, #148, #162.

## 7. Server and features

- The Responses API (#34), PDF input (#40), keys and roles (#38).
- Two models at once (#120), a load's plan without loading (#35).
- Drafters on a second card and draft models (#24, #23, #58).
- Prompt progress (#86), priorities (#31), preset templates (#53).
- Self-check follow-ups (#111, #139, #160), setup (#159).

## Later

- Inkling 2 Mini (#41), once the current models are at least as fast as the alternatives.
- K and V reuse after an edit (#43), adapters and LoRA (#44, #45), audio, video and Gemma 4 (#46).
- The toolchain update (#87).
