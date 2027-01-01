# Documents for developing Ares

For the people and agents who work on the engine. Running Ares is in
[`../user/`](../user/quickstart.md). What is open is in the GitHub issues, and the order of work in
the [roadmap](https://github.com/prometheion/ares/blob/docs/roadmap/ROADMAP.md).

Some documents name paths on the development machine (notes, benches and captures under
`/var/tmp/`). They are not in the repository, and nothing needs them to build, run or test Ares.

| Document | What it is | Kept current |
| --- | --- | --- |
| [`architecture/`](architecture/overview.md) | How the engine works and why: an overview and one file per topic. Read the topic before you change its code. | yes, at every merge |
| [`experiments/`](experiments/) | Measurement logs and A/B results by topic, each dated | no |
| [`studies/`](studies/) | Studies of other engines and of the model architectures, each dated | no |
| [`history.md`](history.md) | What was done, by date | appended |
| [`releases.md`](releases.md) | How a release is made: the workflow, the binary, what to do when it fails | yes |
| [`turing-profiling.md`](turing-profiling.md) | For someone with a Turing card: the build, the tests to run first, profiling, what to send back | yes |
| [`hip-testing.md`](hip-testing.md) | For someone with an AMD card: the build with ROCm, the steps in order, what a failure tells, what to send back | yes |

## Architecture

| File | What it holds |
| --- | --- |
| [`overview.md`](architecture/overview.md) | Principles, crates, the shared model layer, a step, threads, what is taken from where, open questions, scope |
| [`pipelines.md`](architecture/pipelines.md) | The dense and the mixture pipeline: where their code lives, what is written twice, the steps to one target |
| [`indexer.md`](architecture/indexer.md) | The indexer's kinds: weighted scores, single cells, what Mistral 5 Nano asks of it, which the kernels and both pipelines run, and where the rest of DeepSeek-V4.1-Flash's goes |
| [`sequence-state.md`](architecture/sequence-state.md) | Pages, K/V formats, the reference for attention |
| [`prompt-cache.md`](architecture/prompt-cache.md) | The prompt cache's levels in RAM and on SSD |
| [`speculation.md`](architecture/speculation.md) | The draft policy, prices, the chain, the n-gram drafter, the MTP driver, drafter kinds, DFlash |
| [`sampling.md`](architecture/sampling.md) | The sampler on the device, request fields, probabilities, cost |
| [`structured-output.md`](architecture/structured-output.md) | Grammars, schemas, tool-call rules, drafts under a rule |
| [`weights.md`](architecture/weights.md) | Dense weights, expert tiers, K/V offload |
| [`devices.md`](architecture/devices.md) | GPU classes, several devices, the 27B on two cards, the second card's role, the VRAM cap, reserve and watch |
| [`kernels.md`](architecture/kernels.md) | Weight kernels for decode and prefill, float matrices, expert, layer and attention kernels, the tensor-core cap |
| [`flash-next.md`](architecture/flash-next.md) | The mixture through the runtime: its MTP block, steps that wait for experts, the plan, K and V beyond VRAM, the prefix cache |
| [`experts.md`](architecture/experts.md) | The experts' usage profile, members and loans, reading ahead, pruning |
| [`expert-kinds.md`](architecture/expert-kinds.md) | Routers and experts as the description says: the design for Mistral 5 Nano and DeepSeek-V4.1, its costs, tests and steps |
| [`recurrent-kinds.md`](architecture/recurrent-kinds.md) | Recurrent blocks and residual streams as the description says: the delta product and the streams of Mistral 5 Nano beside Qwen's |
| [`flash-next-prompts.md`](architecture/flash-next-prompts.md) | Wide steps, large steps on lent VRAM, long prompts layer by layer |
| [`vulkan.md`](architecture/vulkan.md) | The Vulkan backend |
| [`hip.md`](architecture/hip.md) | AMD's cards through HIP: one crate and one kernel source for both vendors, what has been checked |
| [`images.md`](architecture/images.md) | The image tower and images in a prompt |
| [`host-memory.md`](architecture/host-memory.md) | The one RAM limit and its users; loading and unloading |
| [`server.md`](architecture/server.md) | The server's code, access, options, properties, stop strings, the line, priorities, the watchdog, logs, router mode |
| [`models-by-name.md`](architecture/models-by-name.md) | Models and drafters by name: the source table, the client, the models directory, the recommendation, drafters written smaller |
| [`api.md`](architecture/api.md) | Request defaults, thinking, conversations from the cache, JSON values, tool calls, the Messages and Responses APIs |

## Experiments

| File | Measurements of |
| --- | --- |
| [`speculation.md`](experiments/speculation.md) | the draft chain, Flash-Next's MTP block, the n-gram drafter, the MTP driver, the draft policy, DFlash |
| [`draft-trees.md`](experiments/draft-trees.md) | draft trees against chains on the 27B |
| [`results-2026-11.md`](experiments/results-2026-11.md) | the user results page before the first release: the 27B and Flash-Next on machines A to E, beside llama.cpp and Strata |
| [`two-cards.md`](experiments/two-cards.md) | both models placed on two cards, the tensor split's scratch, attention heads by context, the second card's role |
| [`flash-next.md`](experiments/flash-next.md) | Flash-Next's decode through the server, K and V beyond VRAM, files in any type, the usage profile, loans, reading ahead, pruning |
| [`flash-next-prompts.md`](experiments/flash-next-prompts.md) | wide steps, their float matrices, transit, lent VRAM, passes layer by layer |
| [`against-strata.md`](experiments/against-strata.md) | Flash-Next against Strata on the test machine, from the SSD |
| [`two-small-cards.md`](experiments/two-small-cards.md) | Flash-Next on a colleague's two RTX 3060 against Strata, the split by layers without peer access (#135) |
| [`ssd-decode-profile.md`](experiments/ssd-decode-profile.md) | where a Flash-Next decode step goes with most experts off the card; the SSD's levers ranked |
| [`against-the-fork.md`](experiments/against-the-fork.md) | the 27B against the owner's llama.cpp fork at production settings, alone and in parallel |
| [`claude-code.md`](experiments/claude-code.md) | Claude Code against Ares |
| [`images.md`](experiments/images.md) | the image tower and images in a prompt |
| [`host-memory.md`](experiments/host-memory.md) | the expert tier's worth, giving memory back, which checkpoints the prompt cache keeps |
| [`kernel-profile.md`](experiments/kernel-profile.md) | both models' steps by kernel family on both cards, a step's price by its rows, the kernel levers ranked |
| [`kernel-measurements.md`](experiments/kernel-measurements.md) | the CUDA kernels per GPU, the numbers behind `architecture/kernels.md` |
| [`vulkan-integrated.md`](experiments/vulkan-integrated.md) | models on Intel's integrated GPU alone: the kernels in narrow warps, prompts, llama.cpp beside |
| [`vulkan-kernels.md`](experiments/vulkan-kernels.md) | the Vulkan kernels per GPU, the numbers behind `architecture/vulkan.md` |
| [`vulkan-step.md`](experiments/vulkan-step.md) | where a 27B decode step on Vulkan goes on the RTX 4070, and the step levers against main (#134) |
| [`vulkan-cards.md`](experiments/vulkan-cards.md) | the 27B and Muse Glimmer split by layers over two Vulkan cards against one card and CUDA, and what `--vram` held by `nvidia-smi` (#42) |
| [`vulkan-pauses.md`](experiments/vulkan-pauses.md) | why long prompts pause on NVIDIA's Vulkan driver, and why two loads chose other weight layouts and step prices (#533) |
| [`vulkan-host-heap.md`](experiments/vulkan-host-heap.md) | the heap of host memory filled to its size on NVIDIA's Vulkan driver, and the 35B on a 4 GB card and 16 GiB of RAM with a larger tier (#568) |
| [`vulkan-host-after-long.md`](experiments/vulkan-host-after-long.md) | the host's time of a Vulkan step after a long sequence, with and without the fix (#182) |
| [`vulkan-amd-host-memory.md`](experiments/vulkan-amd-host-memory.md) | the RAM tier and the far pool as the driver's memory on Vulkan, forced on the RTX 4070 (#438, #345) |
| [`vulkan-mixture-kernels.md`](experiments/vulkan-mixture-kernels.md) | the first Vulkan kernels of the mixture models against CUDA's on the RTX 4070 and RTX 3060 (#42) |
| [`qwen4-35b-vulkan.md`](experiments/qwen4-35b-vulkan.md) | Qwen4-35B-A3B through Vulkan on one card and two split by layers, against CUDA on the same cards |
| [`vulkan-image-tower.md`](experiments/vulkan-image-tower.md) | the image tower on Vulkan (#450): its rows against the exact reference and CUDA's, the answers through the server, VRAM and time to encode an image |
| [`merge-bits.md`](experiments/merge-bits.md) | the tensor split's merges in f32, f16, bf16, fp8 and int8: quality and speed |
| [`profile-pc.md`](experiments/profile-pc.md) | the profile of agent runs on an RTX 4070 and an RTX 3060: where a turn's seconds go for six models, each stage against its bound, what Strata does differently, what would bring the most |
| [`several-agents.md`](experiments/several-agents.md) | several agents on one mixture: which conversations stay in RAM beside the experts, how many checkpoint places are kept, idle conversations in VRAM |
| [`vram.md`](experiments/vram.md) | both models under a VRAM cap, expert slots giving VRAM back, plans and speed without a cap |
| [`server.md`](experiments/server.md) | priorities of requests |
| [`load-and-stop.md`](experiments/load-and-stop.md) | a model loaded again in the same process, a stop while Flash-Next's tiers fill, a first start on Vulkan |
| [`lora.md`](experiments/lora.md) | LoRA adapters on the 27B: load, unload, VRAM and the cost of unused and active rank-16 and rank-64 adapters |
| [`qwen4-35b.md`](experiments/qwen4-35b.md) | Qwen4-35B-A3B against the reference, its MTP block, speed and memory by placement, images |
| [`indexer-kinds.md`](experiments/indexer-kinds.md) | weighted scores, signed order and rounds of chunks in the indexer's kernels: the prototype, and the finished kernels against the ones before |
| [`grammar-counted-strings.md`](experiments/grammar-counted-strings.md) | counted strings in the grammar of calls (#141): the mask of a step along random walks, the slicer, and the trie nodes walked |
| [`draft-vocab.md`](experiments/draft-vocab.md) | the ready draft vocabularies against the fork's list and none |
| [`blackwell.md`](experiments/blackwell.md) | the RTX 5060 Ti (sm_120): the GPU suite, what it measures at load, the self-check |
| [`nvfp4.md`](experiments/nvfp4.md) | NVFP4 files with scales against llama.cpp beside ordinary quants, speed on files without scales, what the made-up models' limits rest on, FP4 products on Blackwell |
| [`decisions.md`](experiments/decisions.md) | decisions (Jev mode) against the CPU reference and greedy generation; decisions per second on the 27B |
| [`pipelines.md`](experiments/pipelines.md) | the steps of the two pipelines against main (the 27B's decode and prompt) |
| [`expert-kinds.md`](experiments/expert-kinds.md) | what other kinds of router and expert cost the kernels' registers, Mistral 5 Nano's router and hidden values |
| [`recurrent-kinds.md`](experiments/recurrent-kinds.md) | the delta product and the streams of Mistral 5 Nano: accuracy, registers, VRAM, time per kernel, and that Qwen's models did not move |
| [`mistral-5-nano.md`](experiments/mistral-5-nano.md) | Mistral 5 Nano in the server: its tokens against llama.cpp's, what a load books, the first speeds on an RTX 5060 Ti and on an RTX 4070 with an RTX 3060, where a decode step's time goes |
| [`hip-decode.md`](experiments/hip-decode.md) | why the 35B decoded slower through HIP than through Vulkan on the first AMD card, from its logs, and what was built for it |
| [`muse-glimmer.md`](experiments/muse-glimmer.md) | Muse Glimmer's sliding-window prompt tiles, the prompt kernel's spills, VRAM, load and unload |
| [`release-0-1-0.md`](experiments/release-0-1-0.md) | The runs behind the results of 0.1.0: Ares against Strata and llama.cpp, one request and four agents |
| [`muse-glimmer-strata.md`](experiments/muse-glimmer-strata.md) | Muse Glimmer against Strata: why a tester's Blackwell card reads faster there, what held Ares's drafts back, why the texts of two loads part and what each path rounds, four chats at once, the changes ranked |
| [`prompt-attention.md`](experiments/prompt-attention.md) | the mixtures' attention in prompts: rows that read the cells they picked together, whole runs, what fell; steps of 9 to 64 rows by their parts |

## Studies

| File | Made on | What it is |
| --- | --- | --- |
| [`qwen35-architecture.md`](studies/qwen35-architecture.md) | kept with the code | The specification of `qwen35` (Qwen3.5 and Qwen3.8 dense) that the CPU reference implements, with its proof against llama.cpp |
| [`qwen4exp-architecture.md`](studies/qwen4exp-architecture.md) | 2026-11-10 | The specification of `qwen4exp` (Qwen3.8 Flash-Next) |
| [`muse-glimmer-architecture.md`](studies/muse-glimmer-architecture.md) | with the code | The specification of `muse-glimmer` (Muse Glimmer 1.5 30B's text transformer) that the CPU reference implements |
| [`qwen4-dense.md`](studies/qwen4-dense.md) | 2026-12-07 | The dense Qwen4 before its release: what transformers and llama.cpp say, the shape Ares plans with, the file Ares reads |
| [`deepseek-v41-flash.md`](studies/deepseek-v41-flash.md) | 2026-12-24 | DeepSeek-V4.1-Flash before it is built (#320): its exact mathematics against the engines that run it, the files, memory and speed on 12 to 32 GB of VRAM, requirements with tests, a build order |
| [`general-pipelines.md`](studies/general-pipelines.md) | 2026-12-24 | The two pipelines made general: where a name or an assumption decides today, what six models that may come need, the description, the table of architectures, the tests and the steps |
| [`mistral-5-nano.md`](studies/mistral-5-nano.md) | 2026-12-24 | Mistral 5 Nano (NemoChonk-Nano-95B-A7B) before it is built (#411): its exact mathematics, the files, memory and speed on 12 GB of VRAM, what the mixture pipeline assumes that it breaks, a build order around a tiny made-up model |
| [`kv-real-data.md`](studies/kv-real-data.md) | 2026-11-09 | The K/V formats measured on attention data captured from real models |
| [`kv-across-layers.md`](studies/kv-across-layers.md) | 2026-12-29 | Do the attention layers share enough of K and V for one code per token: q4/q8, per-layer PCA, one shared PCA and a linear predictor on the 27B and Muse Glimmer |
| [`feature-checklist.md`](studies/feature-checklist.md) | 2026-11-11 | What the other engines have, one row per capability, and where Ares stood |
| [`engines-survey.md`](studies/engines-survey.md) | 2026-11-09 | Techniques of other engines worth taking, by feature |
| [`serving-engines-code-survey.md`](studies/serving-engines-code-survey.md) | 2026-11-10 | How vLLM, SGLang, FlashInfer and others build their fast parts, read in their code |
| [`moe-offload-survey.md`](studies/moe-offload-survey.md) | 2026-11-10 | How the engines Run My AI credits offload mixtures of experts |
| [`prefetch.md`](studies/prefetch.md) | 2026-11-27 | Prefetching experts from the SSD: other engines' code, a design under the drive's budget, predictors measured offline, a ranked plan |
| [`trained-guess.md`](studies/trained-guess.md) | 2026-12-29 | How well a trained guess names the experts a layer picks: ridge corrections on recordings of the 35B and Flash-Next, by distance, kind and prompt/generated rows |
| [`stand-ins.md`](studies/stand-ins.md) | 2026-12-30 | Stand-ins for an expert only on the drive: low-rank tables, another expert and leaving out on the 35B (#94) |
| [`basalt.md`](studies/basalt.md) | 2026-12-07 | What Ares can take from Basalt's Blackwell kernels, with ranked levers |
| [`hyperflare-maya-mflashkv.md`](studies/hyperflare-maya-mflashkv.md) | 2026-12-15 | What Ares can take from Hyperflare, Project Maya and MFlashKV: 34 levers ranked, each checked against Ares and the licences |
| [`radiance.md`](studies/radiance.md) | 2026-12-24 | Why Radiance reads prompts of Qwen4-35B-A3B at 12 000 tokens a second on an RX 9070 XT, where Ares's prompt time goes beside it, and what Ares can take, ranked |
| [`tensorrt-llm.md`](studies/tensorrt-llm.md) | 2026-12-25 | What Ares can take from TensorRT-LLM's open kernels for the 27B, Qwen4 and DeepSeek-V4.1 on cards with 12 to 16 GB, ranked, and the references it has for #320 |
| [`llama-cpp-vulkan.md`](studies/llama-cpp-vulkan.md) | 2026-12-19 | What Ares can take from llama.cpp's Vulkan backend: driver workarounds, vendor paths, memory and host imports, submissions, subgroups and cooperative matrices, the per-driver issues filed |
| [`llama-webui-routes.md`](studies/llama-webui-routes.md) | 2026-11-29 | The routes llama.cpp's web UI calls, and what Ares does with each |
| [`strata-notes.md`](studies/strata-notes.md) | 2026-11-09 | Notes from reading Strata, the reference engine for Flash-Next |
| [`codacus-notes.md`](studies/codacus-notes.md) | 2026-11-09 | Notes from reading TheCodacus' llama.cpp fork |
| [`kvarn-notes.md`](studies/kvarn-notes.md) | 2026-11-09 | Notes on KVarN (beellama.cpp) and TurboQuant K/V formats |
| [`runmyai-notes.md`](studies/runmyai-notes.md) | 2026-11-09 | Notes on Run My AI (TokenWing) from its web page, before its source was open |
| [`profile-inventory.md`](studies/profile-inventory.md) | 2026-12-30 | Where prompt and agent-run time goes on Ares and beside it: cross-engine gaps, stage by stage, rows a launch, tried and dropped, open levers, several agents, contradictions and missing measurements |

## Tests

```sh
cargo test --workspace --tests
cargo test --workspace --doc
```

Tests that open a GPU are off by default: opening a device takes VRAM that a running model may
need. Turn them on per backend:

```sh
ARES_TEST_CUDA=1 cargo test -p ares-cuda --test gpu -- --test-threads=1
ARES_TEST_VULKAN=1 cargo test -p ares-vulkan --test gpu -- --test-threads=1
```

- **Synthetic models.** `ares-model`'s `synthetic` module (`crates/model/src/synthetic.rs`,
  re-exporting the generators) writes deterministic made-up GGUF files for the architectures
  below, so the core suite and the server's behavior suites need no real model:
  - `qwen35` (`crates/testing/src/synthetic/qwen35`, `Shape::default`, `Shape::byte_vocab`,
    `Shape::served`, `Shape::served_printable`, `Synthetic::draft_bytes`): dense recurrent and
    attention models, in memory, with optional MTP block, tied or untied head, and a byte-level
    vocabulary with Qwen3.5's template; `Shape::served` is the unbiased small `Q4_K` model the
    self-check, the `qwen35` GPU numerical tests and every suite that compares two runs of a
    request (cache, restart, batching, checkpoints) run on: its attention blocks have a gain
    of 6, so that the output depends on the whole context and a model with broken attention
    answers differently from the good one by more than any device's rounding. (A sharper head
    does not help: the rounding noise in nats grows with its gain as the signal does.)
    `Shape::served_printable` is the same with a printable output head for the server's route,
    stop, stream and tool suites that need readable text; that head hardly depends on the
    context, so no comparison of two runs runs on it. Two runs are compared by their picks
    (`ares_testing::picks`: the token, its log-probability and the 8 most probable tokens at
    each place); a different token passes only where both runs give both tokens the same
    log-probability within the limit. Tests that check real-weight fidelity (the 27B captures
    and fork comparison, the 27B decisions, the 27B draft measurements) use the real 27B,
    Flash-Next and 35B files named by their variables.
  - `qwen4exp` (`crates/model/src/qwen4exp/synthetic`): mixtures of experts and dense Qwen4
    shapes, small and of realistic widths written streamed (`q4synth`).
  - `qwen3vl` (`crates/model/src/qwen3vl/synthetic`): the made-up `clip` projector.
  - `muse-glimmer-1.5` (`crates/model/src/muse_glimmer/vision/synthetic.rs`): Muse Glimmer's
    made-up projector, small (`Shape::small`, for the host tests) or with the real one's heads
    of 96, patches of 14 and block types (`Shape::device`, for the device tests).
  - `muse-glimmer` (`crates/model/src/muse_glimmer/synthetic.rs`): sliding and global attention
    layers, a gate of its own and post-norms. `ARES_TEST_MUSE` names the real file for the
    tokenizer and draft-vocabulary checks.
  `cargo run -p ares-model --example synthetic -- OUT_DIR [kind]` writes the `qwen35` and `qwen3vl`
  files (`f32|q8_0`, `qwen35-bytes`, `qwen35-served`, `qwen35-mtp`, `qwen3vl`); `q4synth` writes
  the `qwen4exp` ones. `ares --self-check` generates the synthetic `qwen35` model for its
  correctness run.
- **A suite per pipeline.** `crates/model/tests/dense_pipeline.rs` and `mixture_pipeline.rs` run
  every architecture of the table (`ares_model::architectures`) over its made-up models
  (`synthetic::made_up`), each held to its CPU reference, on CUDA and on Vulkan and on every
  placement. A new architecture adds its cases there and no test; one without any fails. Tests
  under an architecture's own name are for what only it has.
- **Test threads.** The CUDA tests of `ares-model` take the cards one test at a time
  (`crates/model/tests/common/gpu.rs`), so they run with the default threads. The other crates'
  GPU tests need `--test-threads=1`.
- **One run of a target at a time.** Do not run the host tests and the GPU tests of one target
  directory beside each other: both write the made-up models there, and a run that has one mapped
  while the other rewrites it dies of SIGBUS.
- **`ares-model` on Vulkan.** With `ARES_TEST_VULKAN=1` the `qwen35` device tests
  (`qwen35_device`, `qwen35_device_runtime`) run on one Vulkan device, and the image tower's
  tests (`qwen3vl_device`, with `ARES_TEST_QWEN3VL_27B`, `ARES_TEST_QWEN4_35B_MMPROJ` and
  `ARES_TEST_QWEN3VL_FLASH`, the projectors of the 27B, the 35B and Flash-Next) run the
  tower on every Vulkan device against the exact reference and, with `ARES_TEST_CUDA=1` too,
  against the CUDA tower of the same card. Muse Glimmer's tower (`muse_glimmer_vision_device`)
  runs its made-up projector, and with `ARES_TEST_MUSE_MMPROJ` the real one, on every CUDA card
  and every Vulkan device against the exact reference, and Vulkan against CUDA on the same card.
  Splits and CUDA graphs are CUDA's only.
- **One standard for both backends.** The crate `ares-testing` (`crates/testing`, never
  published) holds what the crates' tests share: a generator with a fixed sequence, weight
  blocks of every type, the CPU emulation of a weight product with its allowed deviations
  (`matvec`), the synthetic `qwen35` file and temporary files that remove themselves (`temp`).
  Each backend's tests open their own devices.
- **A Turing test build.** `ARES_CUDA_TURING_PATHS=1` at build time compiles every class with
  the Turing paths of the kernels, so a newer card runs them against the reference
  ([`architecture/devices.md`](architecture/devices.md), [`turing-profiling.md`](turing-profiling.md)).

Tests against real models skip with a message unless their files are named. Each file has one
variable, the same in every crate:

| Variable | Model file |
| --- | --- |
| `ARES_TEST_QWEN38_27B` | Qwen3.8-27B in Q4_K_S (`Qwen3.8-27B-UD-Q4_K_S.gguf`), on two cards |
| `ARES_TEST_QWEN38_27B_IQ2` | Qwen3.8-27B in IQ2_XXS (`Qwen3.8-27B-UD-IQ2_XXS.gguf`), on one card |
| `ARES_TEST_DRAFT_MODEL` | that IQ2_XXS file with its MTP block (`...-with-draft-block.gguf`) |
| `ARES_TEST_QWEN35_MTP_FILE` | the 27B's MTP block in a file of its own (architecture `qwen35-mtp`) |
| `ARES_TEST_DRAFT_VOCAB` | a draft vocabulary for the 27B's MTP block (`--draft-vocab`) |
| `ARES_TEST_DFLASH_27B` | the 27B's DFlash2 drafter |
| `ARES_TEST_DFLASH_GLIMMER` | Muse Glimmer 1.5 30B's DFlash2 drafter (`dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf`) |
| `ARES_TEST_DSPARK_27B` | the 27B's DSpark drafter, which the DFlash kind refuses |
| `ARES_TEST_DFLASH_FLASHNEXT` | Flash-Next's DFlash2 drafter |
| `ARES_TEST_DFLASH_QWEN4_35B` | RadixArk's DFlash2 drafter of Qwen4-35B-A3B, converted by `tools/dflash-gguf.py` (any of its types) |
| `ARES_TEST_DFLASH_GLIMMER` | Muse Glimmer's DFlash2 drafter (`dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf`: a block of 16, Q4_K and BF16 matrices) |
| `ARES_TEST_FLASH_NEXT` | Qwen3.8-Flash-Next, the first part of its split file |
| `ARES_TEST_FLASH_NEXT_MTP` | Flash-Next's MTP block (`mtp-q2_0.gguf`) |
| `ARES_TEST_FLASH_NEXT_MTP_SOURCE` | Flash-Next's MTP block in many bits (`mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf`), which a host test writes smaller |
| `ARES_TEST_QWEN4_35B` | Qwen4-35B-A3B, the first part of its split file (`Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf`; for the tokenizer's tests any file with its vocabulary) |
| `ARES_TEST_QWEN4_35B_MMPROJ` | Qwen4-35B-A3B's image projector (`mmproj-F16.gguf`), for `real_qwen4` (on CUDA and, with `ARES_TEST_VULKAN=1`, on Vulkan) and the tower's tests |
| `ARES_TEST_QWEN4_35B_MTP` | Qwen4-35B-A3B's MTP block alone (`MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf`), beside the one every quant carries |
| `ARES_TEST_QWEN4_35B_UNCENSORED` | AtomicChat's uncensored edit of the 35B in one file (`Qwen4-35B-A3B-Uncensored-AD-IQ4_XS.gguf`), for `real_qwen4` |
| `ARES_TEST_DEEPSEEK41` | DeepSeek-V4.1-Flash's first part (`DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS-00001-of-00006.gguf`, all metadata and no tensor), for the configuration (`deepseek41_real`) |
| `ARES_TEST_MISTRAL5_NANO` | Mistral 5 Nano, the first part of its split file (`NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf`), for the CPU reference (`nemochonk_real`), the server (`real_nemochonk`) and the tokenizer's tests |
| `ARES_TEST_MISTRAL5_NANO_MTP` | Mistral 5 Nano's MTP block alone (`mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf`), for the same test |
| `ARES_TEST_MISTRAL5_MMPROJ` | Mistral 5 Nano's image projector (`mmproj-BF16.gguf`), for `real_images`, the header (`nemochonk_vision_real`) and tower (`nemochonk_vision_device`) tests |
| `ARES_TEST_MUSE` | Muse Glimmer 1.5 30B (`Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf`) |
| `ARES_TEST_MUSE_IQ2` | Muse Glimmer 1.5 30B in IQ2_XXS (`Muse-Glimmer-1.5-30B-UD-IQ2_XXS.gguf`, one card), which `real_images` serves with its projector on CUDA and on Vulkan, and `real_cache` past its attention window |
| `ARES_TEST_MUSE_MMPROJ` | Muse Glimmer's image projector (`mmproj-Muse-Glimmer-1.5-30B-Q4_K_M.gguf`), for the tower's tests and `real_images` |
| `ARES_TEST_QWEN4_T2` | T2, the made-up dense Qwen4 of the 35B's widths (`q4synth OUT dense-35b q4_k`), for `qwen4_dense`, `qwen4_dense_mtp` and `dense_pipeline` |
| `ARES_TEST_QWEN4_T2_BYTES` | T2 with a byte-level vocabulary (`q4synth OUT dense-35b q4_k 1 bytes`), which `real_qwen4_dense` serves |
| `ARES_TEST_QWEN3VL_27B`, `ARES_TEST_QWEN3VL_FLASH` | the image projectors of the 27B and of Flash-Next (the 27B's also for `real_images`, which reads an image with `ARES_TEST_QWEN38_27B_IQ2` on CUDA and on Vulkan) |
| `ARES_TEST_GGUF` | any model file whose tensors the kernel tests of `ares-cuda` and `ares-vulkan` check |

<details>
<summary>Reference data: captures, answers and programs</summary>

| Variable | What it names |
| --- | --- |
| `ARES_TEST_QWEN35_CAPTURE27` | the directory `crates/model/tools/capture` wrote for the 27B (`german/base`, `english/base`), for the real-weight checks of `qwen35_mtp` and `qwen35_mtp_device` (their synthetic next-token model needs no capture) |
| `ARES_TEST_QWEN35_MTP_CAPTURE` | what the fork's MTP block computed on those hidden states (`german`, `english`), for `qwen35_mtp` |
| `ARES_TEST_Q4CAPTURE` | `crates/model/tools/q4capture` built against a llama.cpp with #33626, which `tests/qwen4_dense.rs` runs on the CPU on the made-up dense Qwen4 files |
| `ARES_TEST_QWEN4_35B_ANSWERS` | answers an engine wrote, which `qwen4exp_35b` judges with the reference (the form is in that test) |
| `ARES_TEST_QWEN4EXP_TOKENS` | a file of token ids, for `qwen4exp_gpu`'s test of neighbouring lists |
| `ARES_TEST_DFLASH_SGLANG` | the directory `tools/dflash-sglang-ref.py` wrote from the 35B drafter's safetensors (SGLang's computation, for the BF16 file) |
| `ARES_TEST_QWEN3VL_REF` | llama.cpp's reference dumps of the image tower (`pixels/<pattern>-<side>.f32`) |
| `ARES_TEST_QWEN3VL_PILLOW` | own images as bytes (`manifest.txt`, `<name>.src.rgb`), resized and normalised here |
| `ARES_TEST_QWEN3VL_ROWS` | where the reference's rows of every image case are kept, computed when missing; the Vulkan image tests keep the CUDA tower's rows of their own images there too (`<case>.cuda.f32`, written by a run with CUDA, read by a run without) |
| `ARES_TEST_MUSE_REF` | llama.cpp's dumps of Muse Glimmer's tower (`<pattern>-<side>-faoff.bin` and `.sums`, from `llama-mtmd-debug`; the test makes the patterns' pixels itself), for `muse_glimmer_vision_real` |
| `ARES_TEST_LLAMA_TOKENIZE` | a working `llama-tokenize`, which one tokenizer test asks |

</details>

<details>
<summary>Devices, placements and the size of a run</summary>

| Variable | What it sets | Default |
| --- | --- | --- |
| `ARES_TEST_DEVICE` | the device of a one-device test (CUDA ordinal, or the place among the Vulkan devices the switches leave) | `0` |
| `ARES_TEST_DEVICES` | the devices of a test of several, as a list | `0` in `ares-model`; `0,1` in the server's suites |
| `ARES_TEST_HIP_GRAPHS` | read by `ares` itself: the steps of a dense model on AMD's cards are recorded as HIP graphs, as CUDA's are, to compare with the launches; those of a mixture too, with `ARES_TEST_HIP_AHEAD`, in the pieces whose layers all run ahead | off |
| `ARES_TEST_HIP_AHEAD` | read by `ares` itself and by the tests of `ares-model`: where a mixture's steps are split at the experts, a layer whose every expert is in VRAM or read in RAM is enqueued without waiting for the host ([experts.md](architecture/experts.md#members-loans-and-promotions)) | off |
| `ARES_TEST_HIP_SIDE_STREAMS` | read by `ares` itself and by the tests of `ares-model`: where a mixture's steps are split at the experts on the CUDA backend, a decode step copies its route records to the host and predicts the next layers' experts on streams that wait for it, and not on its own ([hip.md](architecture/hip.md#two-speeds-of-a-step)) | off |
| `ARES_TEST_READ_IN_RAM` | read by `ares` itself, and `always` by the tests of `ares-model`: `always` or `never` has the cards read the experts of the RAM tier where they lie, or not, instead of measuring it at load | measured |
| `ARES_TEST_HIP_READ_ONE` | read by `ares-cuda` itself: `1` launches a mixer's read as one kernel on AMD's cards too, whose second half waits for the blocks of its first; the step may hang | off |
| `ARES_TEST_SPLIT_EXPERTS` | read by `ares` itself and by the tests of `ares-model`: the steps of a mixture on NVIDIA's cards are split at the experts, as on AMD's cards ([hip.md](architecture/hip.md)), so that this path is checked without one; `--split layer` or one card, since it has no exchange on every layer | off |
| `ARES_TEST_VULKAN_DEVICE` | only the Vulkan devices whose name holds this text (any case); lists processor devices too, such as `llvmpipe` | all |
| `ARES_TEST_VULKAN_SUBGROUP` | every Vulkan pipeline requires subgroups of this width; a device that cannot is skipped by name | the device's own |
| `ARES_TEST_VULKAN_PLAIN` | `1` hides cooperative matrices, so the tiled prompt kernels run on a card that has them | off |
| `ARES_TEST_VULKAN_CHECK_MATRICES` | `1` checks the cooperative matrices against the host at load on every device, also where the driver is trusted (the check of #440 runs on the RTX cards); read by `ares` itself too | off |
| `ARES_TEST_VULKAN_STEP` | read by `ares` itself: records the Vulkan steps without the levers named (`barriers`, `batches`, `independent`, `all`), to time each one | off |
| `ARES_TEST_VULKAN_MAX_BUFFER` | read by `ares` itself: every Vulkan device makes no buffer larger than these bytes, as a driver with a small `maxBufferSize` says (AMD's RADV and Intel's ANV: `4294967292`), so the paths that cut buffers under it run on any card (#322) | the driver's |
| `ARES_TEST_VULKAN_MULTIPROCESSORS` | read by `ares` itself: every Vulkan device cuts its attention for this many multiprocessors, as a smaller or a larger card does; `measured` measures them as on a device whose driver reports none (#490) | the driver's |
| `ARES_TEST_VULKAN_HOST_PAGES` | read by `ares` itself: `allocated` gives every Vulkan device the driver's memory for what it reads from RAM (the tier of experts, K and V beyond VRAM), as AMD's drivers take it (#438); `imported` imports host pages even on AMD's drivers, as before #438 (the comparison, and the bench's `register` mode) | by the driver |
| `ARES_TEST_SPREAD` | `tensor`: both devices on every layer in `qwen4exp_device` | split by layers |
| `ARES_TEST_MIXER` | which of the two devices holds the streams under `ARES_TEST_SPREAD=tensor` | `0` |
| `ARES_TEST_SHARED` | `mixer`: the shared expert on the mixer's device | off |
| `ARES_TEST_CORE_SHARE` | the mixer's share of the recurrent heads | `0.5` |
| `ARES_TEST_EXPERTS` | the experts per layer of the made-up model in `qwen4exp_device` | 48, or 96 on two devices |
| `ARES_TEST_KV` | the K/V formats of the `ares-model` GPU tests (`k,v`, or one for both) | `Options::default()` |
| `ARES_TEST_LAYER_STEPS` | the step shapes `qwen4exp_device`'s layer test runs (`eight`, `one`, `wide`) | all |
| `ARES_TEST_LAYER_CHAIN` | `1`: every layer reads the device's own residual, nothing asserted | off |
| `ARES_TEST_LAYER_REPORT` | the relative difference above which that test names a layer | `0.05` |
| `ARES_TEST_QWEN4EXP_LAYERS` | the layers `qwen4exp_gpu`'s neighbouring-list test runs | `8` |
| `ARES_TEST_QWEN4EXP_DRAFT_TOKENS` | fewer tokens for `qwen4exp_real`'s draft test | `99` |
| `ARES_TEST_QWEN3VL_DEVICES` | the devices of the image tower's tests | all |
| `ARES_TEST_QWEN3VL_MAX_ROWS` | the largest image to run, in rows (4096 adds the Vulkan tests' 2048 x 2048 image) | `1024` |
| `ARES_TEST_QWEN3VL_SIDE` | the largest side the CPU tower test runs | `512` |
| `ARES_TEST_QWEN3VL_THREADS` | threads of the image reference | all |
| `ARES_TEST_MUSE_SIDE` | the largest side `muse_glimmer_vision_real` runs | `476` |
| `ARES_TEST_MUSE_STAGES` | set: `muse_glimmer_vision_real` prints every stage's sum beside llama.cpp's | off |
| `ARES_TEST_QWEN3VL_PEAKS`, `ARES_TEST_QWEN3VL_STAGES` | set: print every block's largest values, every stage's sum beside llama.cpp's | off |
| `ARES_TEST_VERBOSE` | set: the attention tests print every case | off |

</details>

<details>
<summary>The server's suites and other machines</summary>

| Variable | What it sets | Default |
| --- | --- | --- |
| `ARES_TEST_API_MODEL` | the real model the route suites (`real_tools`, `real_structured`, `real_messages`, `real_responses`, `real_systemone`, `real_webui`) run on instead of the synthetic served `qwen35` model: the 27B, Qwen4 35B-A3B or Qwen3.8 Flash-Next | the synthetic served `qwen35` |
| `ARES_TEST_API_FLAGS` | the flags of that model, as `ares` reads them | `--ram 8G` |
| `ARES_TEST_PORT` | the first port on 127.0.0.1 a suite listens on | per suite |
| `ARES_TEST_CACHE_DIR` | where `real_cache` makes its stores | the build's test directory |
| `ARES_TEST_FLASH_RAM` | the RAM limit of `real_flash_next`'s servers | `8G` |
| `ARES_TEST_QWEN4_RAM` | the RAM limit of `real_qwen4`'s servers | `8G` |
| `ARES_TEST_SERVER_RAM` | the shared RAM limit of `real_two_mixtures` | `16G` |
| `ARES_TEST_RAM` | the engine's limit in `real_elastic`, in bytes | none |
| `ARES_TEST_HOG` | the helper that takes memory in `real_elastic` (`<helper> <total MiB> <step MiB> <interval ms> <hold s> <guard MiB>`) | not run |
| `ARES_TEST_HIDE` | the bytes `real_elastic` hides from the machine | 4 GiB |
| `ARES_TEST_WATCH_S` | how long `real_elastic` watches, in seconds | `120` |
| `ARES_TEST_SECOND_DRIVE` | a directory on another drive, for `ares-io`'s mirrored-file test | skipped |

Two variables are set by the tests themselves: `ARES_TEST_FULL_DRIVE` (the child run of the
full-drive test) and `ARES_TEST_HOLD_STEPS_WHILE` (holds every step while a file exists, for the
watchdog's test).

</details>

`git grep ARES_TEST_` lists them all in the code.

## Layout

| Path | Contents |
| --- | --- |
| `crates/core` | Tensor element types, byte units, memory ledgers, the host memory limit |
| `crates/gguf` | GGUF reader, and the writer of files too large for memory |
| `crates/quant` | CPU reference for every quantization type; the K/V formats |
| `crates/cuda` | CUDA device layer and kernels |
| `crates/vulkan` | Vulkan device layer and shaders |
| `crates/gpu` | One surface over both device layers (`Gpu`) for the code above them; the benchmarks that run both |
| `crates/state` | Sequence state: pages, prefix sharing, checkpoints |
| `crates/store` | Sequence state on disk (the prompt cache that survives restarts) |
| `crates/io` | Reads of weights straight from the model file (io_uring, direct I/O) |
| `crates/sched` | Step planning, admission, draft policy, the n-gram drafter |
| `crates/weights` | Expert tiers and pruning policy |
| `crates/runtime` | Conductor and device threads: the step loop |
| `crates/model` | Model architectures: CPU reference, device implementation, and synthetic model generators (`src/synthetic.rs`) |
| `crates/sampler` | Sampler settings, the arithmetic every backend repeats, the CPU reference of a pick |
| `crates/grammar` | GBNF grammars, JSON schemas and regular expressions turned into the tokens that may come next |
| `crates/tokenizer` | Tokenizer and chat templates |
| `crates/hub` | Models and drafters by name: the table of sources, the client, the models directory |
| `crates/api` | Types between the HTTP server and the runtime |
| `crates/server` | The `ares` binary |
| `crates/testing` | What both backends' GPU tests share (never published) |

## Tools beside the code

| Tool | What it does |
| --- | --- |
| `crates/model/tools/capture`, `crates/model/tools/q4capture` | what llama.cpp computes for each model, block by block |
| `crates/quant/tools/kv_real` | the data of [`studies/kv-real-data.md`](studies/kv-real-data.md) |
| `crates/tokenizer/tools/reference` | llama.cpp's tokenizer and chat templates on many inputs |
| the generators of `crates/quant/src/tables.rs`, `crates/tokenizer/src/unicode_table.rs`, `crates/quant/tests/golden/` | the reference tables those files hold |
| `tools/agent-load.py` | the throughput of several agents at once against Ares, llama-server or Strata; its tests are `tools/test_agent_load.py` |
| `tools/agent-replay.py` | one agent's session against Ares, with what the prompt cache wrote in each turn |
| `tools/kv-formats.py` | the divergence of a model's logits for every format of K and V, apart and together, for each kind of text and depth, by the two development tools above |
| `tools/compare-records.py` | compares the step records two builds of the runtime wrote over the same tests |
| `tools/dflash-gguf.py` | turns a DFlash2 drafter published for SGLang into a `dflash` file; its tests are `tools/test_dflash_gguf.py` |
| `tools/dflash-sglang-ref.py` | writes SGLang's computation of that drafter in numpy, for `crates/model/tests/dflash.rs` |
| `tools/deepseek41-reference/` | how to build and run the DeepSeek-V4.1-Flash reference programs (`README.md`, `load-ds41.cpp`, `llama-logits.cpp`, `engram_hash_golden.cpp`, `dspark-run.cpp`, `llama-hc-general.patch`) |
| `crates/tokenizer/examples/draft_vocab.rs`, `tools/draft-vocab.py` | make and check the draft vocabularies of `--draft-vocab` ([guide](../user/draft-vocab.md)) |
| `tools/hub-table.py` | writes `crates/hub/src/table/sources.rs` and `crates/hub/data` from Hugging Face's answers; no value of the table is typed by hand |
| `crates/io/examples/ngram_rows.rs` | plays recorded texts against the cache of the 35B's n-gram table rows at several sizes, without a device ([measured](experiments/qwen4-35b.md#what-a-larger-cache-of-n-gram-rows-would-save-2026-12-31-541)) |
| `crates/model/examples/dflash_bench.rs` | what the DFlash drafter costs per phase on CUDA or Vulkan, or its products alone (`--products-only`) ([measured](experiments/speculation.md#the-dflash-drafter-on-vulkan-measured-2026-12-22)) |
| `crates/cuda/examples/picked_attention_bench.rs` | the attention of a prompt's rows past the dense limit, a row a block against tiles of rows over the union of their picks ([measured](experiments/prompt-attention.md)) |
| `python3 tools/check-doc-links.py` | checks links between documents, every mention of one, and every citation of a paragraph in the code (`<file>.md, "<name>"` or `"<name>" in <file>.md`); run it after moving or renaming a paragraph |
| `tools/release.py` | checks and prepares `CHANGELOG.md` and the version in `Cargo.toml`, and prints a release's notes; its tests are `tools/test_release.py` |
| `tools/rocm-compiler.sh` | puts ROCm's compiler (AMD's clang, the device libraries and HIP's headers) into a directory without installing ROCm; the release workflow and the AMD kernels' check use it |
| `tools/turing-kit/` | `run.py`, `table.py` and `peak.cu`: the Turing card's profiling stages, table and peak benchmark; its tests are `tools/test_turing_kit.py` |

The capture and reference programs keep a README with the commands used. They need model files
and a llama.cpp tree (a fresh clone built on the CPU, see `crates/model/tools/capture/README.md`),
passed as an argument or as `LLAMA_CPP_DIR`, with no default. They are not part of the cargo
build.

## Words the documents use

| Word | Meaning |
| --- | --- |
| The owner | the owner of the project, who decides its scope |
| The fork | the owner's llama.cpp fork, the production server Ares is measured against |
| The development machine | an RTX 4070 and an RTX 3060 with 12 GiB each, 31 GiB of RAM |
| The test machine | an RTX 4060 Ti with 16 GiB, 62 GiB of RAM |
| The 27B | Qwen3.8 27B, the dense model |
| Flash-Next | Qwen3.8 Flash-Next, a mixture of experts |
| The 35B | Qwen4 35B-A3B, a mixture of experts on Flash-Next's path |
