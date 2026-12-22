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
  - #496: Muse Glimmer keeps the whole context for its sliding-window layers with K and V in q7 to q4; the format must change nothing but the format;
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

## 3. After the first release: 0.2.0

The first release is 0.1.0. Fixes for it land on `main` and come as 0.1.1, 0.1.2 and so on. All that follows here lands on `dev/0.2` and becomes 0.2.0 (`docs/dev/releases.md` on `main`).

Four pieces. The first decides what all speed work after it is about; bugs and features run beside them the whole time.

### 1. The profile (#451)

One profile of the whole engine, dense models and mixtures, for three goals in this order: many requests at once, several models side by side over the unified expert cache, and little RAM through SSD streaming. It is measured on agent runs: decode at long context, the prompt cache, and the short new part of each turn, not long cold prompts.

**It sorts every open speed issue.** Each gets a number for what it would bring to a whole agent run, and is then built, joined with others into one design, or closed because it is not worth it. None of these is built before that:
- mixtures and two cards: #196, #211, #338, #339, #342, #366, #414, #415, #425, #172;
- the SSD: #210, K and V streamed beyond RAM, and what is left of cutting the drive's writes;
- steps: #354, #341;
- drafting: #247, #22, #456, #57, #205, #358, #359;
- dense Qwen4: #355, #365;
- CPU and GPU classes: #26, #209, #340, #435, and FP8 on Ada for NVFP4 files (#444, a prototype on an RTX 4070 decides);
- LoRA: #45; Vulkan: #367, and attention for wide windows (#42);
- the experiments #43, #94, #445 where the profile speaks for them.

### 2. What it finds

- Cheap changes with a clear gain are built at once.
- **The mixture pipeline as one design:** how experts move through drive, RAM and VRAM and when they are fetched, how prompts and replies are batched, and how the pages of K and V are laid out. New approaches are welcome even where they rewrite much of it. Ideas are tested against recorded agent runs before they are built.

### 3. The pipelines made general

In the same rewrite, so that a new model is a description and a few parts:
- the server asks one table of architectures instead of comparing names;
- the dense pipeline applies what a model's description says, and the norm of Q and K and the output gate become optional;
- the mixture pipeline takes other kinds of layers, experts and routers;
- tokenizer rules from shared pieces, and chat templates tested against a collection of real ones;
- one set of tests that every model of a pipeline runs.

### 4. New models

First #320 DeepSeek-V4.1-Flash, then #411 Mistral 5 Nano.

### Beside them: bugs and features

These do not wait for the profile.
- **Bugs:**
  - the prompt cache: #29, #364, and #483, a long conversation kept in RAM that takes the experts' room;
  - drafting and determinism: #356, #82, and what is left of #363;
  - server bounds: #398, #401, #402;
  - inputs: #407, #249 and #471 (NVFP4 files with a scale for each matrix);
  - tests that fail for their own reasons: #487, #488.
- **Features:** #360, #27, #282, #328, #310, #312.
- **FP4 on Blackwell** (#444): Basalt's prompt kernels for NVFP4 and MXFP4 files, taken over once such files load right (#249, #471).

## Tests

Hardware checks run between the steps above, not as a step of their own. Before the release, one broad review hunts for bugs across the engine.

## When Qwen4 is complete

When Qwen4-Flash and Qwen4-27B are released and run, **Qwen3.8-Flash-Next and Qwen3.8-27B leave the supported models**. Ares keeps nothing for compatibility. Dropping the 27B may retire the `qwen35` architecture altogether.
