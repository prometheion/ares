# Ares roadmap

What comes next, in order. The details of each item are in the GitHub issues named here. This file says only what comes when. Every open issue has its place below. What is done is in `CHANGELOG.md`.

## Models

Ares runs GGUF models of the newest architectures. Today it supports:
- the dense hybrids Qwen3.5 and Qwen3.8 (27B);
- the mixtures Qwen3.8-Flash-Next and Qwen4-35B-A3B (`qwen4exp`);
- Muse Glimmer 1.5 30B (`muse-glimmer`, dense with sliding-window attention), text since #431, images since #480. Video waits for a decoder under a licence Ares can take.

Coming:
- Qwen4-4B, Qwen4-27B (dense) and Qwen4-Flash (a mixture), all `qwen4exp`. The dense ones load and run today.
- After the first release (step 3), in this order: #320 DeepSeek-V4.1-Flash, a very large mixture on small hardware, then #411 Mistral 5 Nano (NemoChonk-Nano-95B-A7B). DeepSeek's new parts are built as pipeline parts for the models that will share them: compressed K and V shared across layers, a sliding window beside sparse selection, hyper-connections, n-gram tables, a second drafter, FP4 experts.

## 1. Now: DFlash everywhere

In work:
- **Draft trees** in every model: #458 Muse Glimmer's sliding-window layers (they work, but are not faster there yet). Trees are in both pipelines since #437.
- **Faster DFlash** (#14): the drafter's own kernels made cheaper, then few-row verification kernels, so a step of 8 to 16 rows costs little more than one.

## 2. Before the first release

The first release brings more testers. Before it come the bugs a user meets, the missing features testers ask for, and the speed work with the largest gains. Everything else waits until after it (step 3).

- **Bugs:**
  - #490: some loads of a dense model on Vulkan decode 4.5 times slower after a long prompt (in work);
  - #491: a turn that parts at the end of a long prompt sometimes reads all of it again (in work);
  - #482: with `--cache` on a slow drive the running requests wait for it, and several agents get about a third less done (in work);
  - #457 and #363: the same request gives the same tokens, from run to run and plain against streamed (in work);
  - #455: the next turn of a drafted reply replays rows from the prompt cache (in work);
  - #378: a panic in the PDF reader aborts a release build (in work);
  - A test runs Muse Glimmer from the prompt cache past its attention window.
- **SSD streaming:** the 35B at Q8 and Flash-Next at Q4 on 32 GB of RAM and 12 GB of VRAM, at Strata's speed with much less RAM:
  - #248 and #194: each expert read once per prompt, a whole layer ahead of the router, and a RAM tier that holds every expert the RAM allows;
  - #93: experts read ahead of their use, within the drive's budget.
- **Speed:**
  - several agents at once, the first part of #451: prompts are read faster while other replies are written. Replies keep their speed beside a prompt today, where llama.cpp and Strata nearly stop them, but over a whole run Ares gets only 15 to 20 % more done;
  - #161 and #245 for agent runs: a turn asked again resumes at its prompt's end (8 times slower than Strata today), and an idle conversation does not slow every later request;
  - #304: mixture prompts stream the next layer's experts while the current one computes (about half of Strata's rate today; in work);
  - #423 and #424: decode after a long prompt at full speed (half today in the first 300 tokens after a 32K prompt).
- **Vulkan** (#42, with the AMD and Intel testers):
  - #486: many-row expert kernels, so that mixtures read long prompts in wide steps (97 tokens a second on an RX 9070 XT today; in work);
  - #256: Intel's subgroup width;
  - several cards and `--vram`.
- **Hardware:**
  - #207: integrated GPUs with unified memory;
  - #439, a transfer queue for uploads: built on a branch, no gain on NVIDIA, waiting for a measurement on an AMD card.
- **Drafters by default:** #492: without `--drafters` Ares looks for a model's MTP block and DFlash drafter and uses the one that measures faster.
- **Measurements for the README** (#314): the same setups for every engine, the 27B against llama.cpp and the 35B against Strata, with `tools/agent-load.py` (the 35B at Q8 and Flash-Next on one RTX 4070 with 512K context, 4 at once and about 22 GB of RAM; the 27B on two cards; the 35B and Flash-Next at once; on an RTX 4080 with about 40 GB of RAM the same plus the 27B), prompt and decode of one request, the throughput of four agents at once, and memory.
- **The release** (#314): the workflow is built and a dry run passed (#478). It is started by hand from main once the points above are done, and brings tags, a version in `ares --version`, a minimal changelog by section (breaking changes, features, performance, bug fixes), and one server binary for Linux x86_64 that runs on CUDA (13 or newer; Turing to Blackwell) where the NVIDIA driver is there and on Vulkan otherwise. Linux only: no Windows or WSL.

## 3. After the first release

- **The mixture pipeline as a whole** (#451), the first large work after the release: large gains from the system around the kernels, new approaches included, even where they rewrite much of it.
  - First one profile of the whole engine, dense models and mixtures, for three goals in this order: many requests at once, several models side by side over the unified expert cache, and little RAM through SSD streaming. It is measured on agent runs: decode at long context, the prompt cache, and the short new part of each turn, not long cold prompts.
  - Then how experts move through drive, RAM and VRAM and when they are fetched, how prompts and replies are batched, and how the pages of K and V are laid out, as one design. Ideas are tested against recorded agent runs before they are built.
  - Cheap changes with a clear gain are built at once.
- **Bugs at the edges:**
  - drafting and determinism: #356, #82;
  - the prompt cache: #29, #364, and #483: a long conversation kept in RAM takes the experts' room, so a resumed prompt of 1M tokens is slower than a cold one;
  - server bounds: #398, #401, #402;
  - tests that fail for their own reasons: #487, #488;
  - inputs: #407, #249 and #471 (NVFP4 files with a scale for each matrix).
- **Features:** #360, #27, #209, #282, #328, #310, #312.
- **Speed:**
  - mixtures and two cards: #196, #338, #339, #342, #366, #414, #415, #425, #172, #211;
  - #210: K and V streamed from the SSD beyond RAM, and what is left of cutting the drive's writes;
  - steps: #354, #341;
  - DFlash: #247 with experts in RAM, #22 on a split by layers;
  - drafting: #456, #57, #205, #359, #358;
  - LoRA: #45;
  - dense Qwen4: #355, #365;
  - CPU and GPU classes: #26 (Turing runs; its speed), #340, #435, #444;
  - Vulkan: #367, and attention for wide windows (#42; 2 to 6.5 times CUDA's time).
- **New models made simple**, before the next one is added:
  - the server asks one table of architectures instead of comparing names;
  - the dense pipeline applies what a model's description says, and the norm of Q and K and the output gate become optional;
  - tokenizer rules from shared pieces, and chat templates tested against a collection of real ones;
  - one set of tests that every dense model runs.
- **New models:** first #320 DeepSeek-V4.1-Flash, then #411 Mistral 5 Nano. They come after the mixture pipeline is made general, so that they are descriptions and parts of it and not pipelines of their own. For #411 it learns layers with experts, dense or without a feed-forward, and other kinds of experts and routers.

## Tests

Hardware checks run between the steps above, not as a step of their own. Before the release, one broad review hunts for bugs across the engine.

## When Qwen4 is complete

When Qwen4-Flash and Qwen4-27B are released and run, **Qwen3.8-Flash-Next and Qwen3.8-27B leave the supported models**. Ares keeps nothing for compatibility. Dropping the 27B may retire the `qwen35` architecture altogether.

## Later

- #445 an experiment: an output-only vocabulary allow-list.
- #43 an experiment: reusing K and V after an earlier part of a conversation changed.
- #94 an experiment: stand-in experts as an opt-in rule.
