# Ares roadmap

What comes next, in order. The details of each item are in the GitHub issues named here. This file says only what comes when. Every open issue has its place below. What is done is in `CHANGELOG.md`.

## Models

Ares runs GGUF models of the newest architectures. Today it supports:
- the dense hybrids Qwen3.5 and Qwen3.8 (27B);
- the mixtures Qwen3.8-Flash-Next and Qwen4-35B-A3B (`qwen4exp`);
- Muse Glimmer 1.5 30B (`muse-glimmer`, dense with sliding-window attention), text since #431, images since #480. Video waits for a decoder under a licence Ares can take.

Coming:
- Qwen4-4B, Qwen4-27B (dense) and Qwen4-Flash (a mixture), all `qwen4exp`. The dense ones load and run today.
- After the first release (step 2), in this order: #411 Mistral 5 Nano (NemoChonk-Nano-95B-A7B), then #320 DeepSeek-V4.1-Flash, a very large mixture on small hardware (in work by a contributor). DeepSeek's new parts are built as pipeline parts for the models that will share them: compressed K and V shared across layers, a sliding window beside sparse selection, hyper-connections, n-gram tables, a second drafter, FP4 experts.

## 1. Before the first release

The first release brings more testers. Before it come the bugs a user meets, the missing features testers ask for, and the speed work with the largest gains. Everything else waits until after it (step 2).

- **Bugs:**
  - #491: a turn that parts at the end of a long prompt sometimes reads all of it again (done, #529);
  - #501 with #483: the prompt cache keeps every agent's conversation where that spares more than the experts it displaces, not only the last one (#501 done, #537; what is left of #483, a very long prompt resumed from its middle, stays open);
  - #530: a longer prompt no longer waits without end behind a stream of shorter ones (done, #534);
- **SSD streaming:** the 35B at Q8 and Flash-Next at Q4 on 32 GB of RAM and 12 GB of VRAM, at Strata's speed with much less RAM:
  - #194 and #93: a turn of an agent reads about 15 % less from the drive on the 35B at Q8 (done, #539); a study shows that more takes more memory for experts or a second drive.
- **Speed:**
  - several agents at once, the first part of #451: the 27B finishes 17 % more turns since prompts are read in whole steps beside replies; on the 35B four agents finish about 20 % more and eight 15 % (done, #558);
  - #245 for agent runs: idle conversations give their place in VRAM to the requests that run (done, #551; the gain is on Vulkan, CUDA loses nothing measurable there); a dense Qwen4 follows after the first release (#552);
  - #424: decode after a long prompt at full speed (half today in the first 300 tokens after a 32K prompt).
- **Vulkan** (#42, with the AMD testers):
  - several cards for the dense models, the drafters under a layer split and `--vram` (done, #532);
  - #568: experts that do not fit into the memory the driver lets a graphics card read lie in ordinary RAM instead of on the drive;
  - what a load measures is steady (done, #538); the pauses of long prompts come from NVIDIA's own Vulkan driver, and a way around them comes after the first release (#533).
- **The first start:** it measures for some minutes what is fastest on the machine; the log, the web UI and the health route say so, how far it is and that it happens once (done, #531).
- **Measurements for the README** (#314): the same setups for every engine, the 27B against llama.cpp and the 35B against Strata, with `tools/agent-load.py` (the 35B at Q8 and Flash-Next on one RTX 4070 with 512K context, 4 at once and about 22 GB of RAM; the 27B on two cards; the 35B and Flash-Next at once; on an RTX 4080 with about 40 GB of RAM the same plus the 27B), prompt and decode of one request, the throughput of four agents at once, and memory.
- **The release** (#314): the workflow is built and a dry run passed (#478). It is started by hand from main once the points above are done, and brings tags, a version in `ares --version`, a minimal changelog by section (breaking changes, features, performance, bug fixes), and one server binary for Linux x86_64 that runs on CUDA (13 or newer; Turing to Blackwell) where the NVIDIA driver is there and on Vulkan otherwise. Linux only: no Windows or WSL.

## 2. After the first release: 0.2.0

The first release is 0.1.0. Fixes for it land on `main` and come as 0.1.1, 0.1.2 and so on. All that follows here lands on `dev/0.2` and becomes 0.2.0 (`docs/dev/releases.md` on `main`). That branch is open already, so that work which does not hold up the release can begin.

Four pieces, in this order, with one exception: the kernels' part of the profile (#545) starts right after the first release, beside the new models, since most kernels do not depend on them and every new model gains from it. The rest of the profile decides what all other speed work is about; bugs and features run beside them the whole time.

### 1. The pipelines made general

Before the profile, so that it measures the code that stays. A new model becomes a description and a few parts. This step changes the structure and nothing else: every model gives the same tokens at the same speed as in 0.1.0, whose measurements are the yardstick.

- the server asks one table of architectures instead of comparing names;
- the dense pipeline applies what a model's description says (done on `dev/0.2`, #548);
- the mixture pipeline reads the same description (done on `dev/0.2`, #564); other kinds of layers, experts and routers are built with the first model that needs each (Mistral 5 Nano, then DeepSeek);
- tokenizer rules from shared pieces, and chat templates tested against a collection of real ones (done, #547);
- one set of tests that every model of a pipeline runs (done, #548).

### 2. New models

#411 Mistral 5 Nano is the first model on the general mixture pipeline, and the one it is tested with. Its configuration, a CPU reference checked against llama.cpp and a tiny test model are on `dev/0.2` (#522). #320 DeepSeek-V4.1-Flash with its drafter DSpark follows on top of it: a contributor's implementation (#555) is the reference for it, and it goes into the general pipeline step by step. Expert pruning comes with it, since most of that model's experts lie on the drive: opt-in, because it changes the answers, and with its loss measured. #566 Hy4.1-flash can come after them: it shares nearly all of its parts with these two.

### 3. The profile (#451)

**Kernels first, beside the new models (#545).** Each kernel is set beside its card's peak and beside the engine that does the same work fastest, on RTX 30, 40 and 50 cards first; Turing and AMD through HIP follow with testers who have such cards. Where another engine is clearly faster and its licence allows it (Strata, Basalt, Radiance, Caldera), its kernel is taken over first and improved after. It stays if the results are right and a whole step gets faster. In this order: prompts of dense models, the stream mixers of prompts, the experts' rows, attention in long prompts, steps of several rows.

**Then the whole engine, once the large new models run.** One profile of the whole engine, dense models and mixtures, for three goals in this order: many requests at once, several models side by side over the unified expert cache, and little RAM through SSD streaming. It is measured on agent runs: decode at long context, the prompt cache, and the short new part of each turn, not long cold prompts.

**It compares with other engines.** Each stage is set beside Strata, or llama.cpp where it is the faster one (on AMD Radiance and Caldera; Basalt on RTX 50 cards alone, once Ares has kernels made for them), and beside what the card's peak allows, so that it shows where time is lost and not only where it goes. What decides is the throughput of 2, 4 and 8 agents at once, where Ares is to be clearly ahead, then the speed for the RAM held; the speed of one request alone comes third.

**It goes through six parts, in this order.** Each gathers the levers known so far with what was measured, gives every one a number for a whole agent run, and adds what the profile finds. A lever is then built, joined with others into one design, or struck out because it is not worth it. None is built before that, apart from the kernels and what the first release takes:
1. #540, **several requests at once**, steps and the host;
2. #541, **prompts of mixtures**, the decode right after them, and K and V beyond VRAM;
3. #542, **SSD streaming and little RAM**. Weighed first there: **#94, stand-in experts** (opt-in, as they change the output): a rare expert that only the drive holds is replaced by one in memory, on prompts and in replies;
4. #543, **two and more cards**;
5. #544, **drafting**;
6. #545, **kernels, card classes and the CPU**: what the early round left, and the CPU's part.

Beside them: #161 (a turn asked again resumes at its prompt's end), #342 (prompts near a million tokens), #367 (Vulkan's first start), and the experiments #43 and #445 where the profile speaks for them.

### 4. What it finds

- Cheap changes with a clear gain are built at once.
- **The mixture pipeline as one design:** how experts move through drive, RAM and VRAM and when they are fetched, how prompts and replies are batched, and how the pages of K and V are laid out. New approaches are welcome even where they rewrite much of it. Ideas are tested against recorded agent runs before they are built.

### Beside them: bugs and features

These do not wait for the profile.
- **Bugs:**
  - the prompt cache: #29, #364, #455;
  - drafting and determinism: #356, #82, and what is left of #363;
  - server bounds: #402;
  - inputs: #471 (NVFP4 files with a scale for each matrix).
- **Features:** #360, #27, #282, #328, #310, #312.
- **AMD through HIP/ROCm** (#514): Ares's CUDA kernels compiled for AMD cards, with what Caldera (Basalt on ROCm) has worked out for them. The code is on `dev/0.2` (#527), compiled, and its kernels compute the right numbers in an emulator (#535) and on the first card, an RX 9070 XT, where the 35B with its MTP drafter answers as on Vulkan. The speed beside Vulkan, RDNA 3 and RDNA 2 are still open ([how to test it](https://github.com/prometheion/ares/blob/dev/0.2/docs/dev/hip-testing.md)). Once testers have shown that it runs and is faster than Vulkan on the same card, it becomes the way for Radeon cards from RDNA 2 on.
- **Vulkan** is then for what CUDA and HIP do not reach: Intel's GPUs (#256, the subgroup width), integrated GPUs with unified memory (#207), and older cards without fast 16-bit floats or matrix units. What was planned to tune it for new Radeon cards (#439, a transfer queue for uploads; attention for wide windows in #42) waits for the comparison with HIP.
- **FP4 on Blackwell** (#444): Basalt's prompt kernels for NVFP4 and MXFP4 files, taken over once such files load right (#471).

## Tests

Hardware checks run between the steps above, not as a step of their own. Before the release, one broad review hunts for bugs across the engine.

## When Qwen4 is complete

When Qwen4-Flash and Qwen4-27B are released and run, **Qwen3.8-Flash-Next and Qwen3.8-27B leave the supported models**. Ares keeps nothing for compatibility. Dropping the 27B may retire the `qwen35` architecture altogether.
