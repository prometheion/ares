# Features

What Ares does, one line each; the link in a line leads to the detail. Everything here
runs on CUDA, tested on an RTX 4070 with an RTX 3060, an RTX 4060 Ti and an RTX 5060 Ti
([hardware.md](hardware.md)). What Vulkan has of it is in the table's Vulkan row. What is missing is in the
[GitHub issues](https://github.com/prometheion/ares/issues).

## Models

| | Qwen3.8 27B (`qwen35`) and Muse Glimmer 1.5 30B (`muse-glimmer`), dense | Flash-Next and Qwen4 35B-A3B (`qwen4exp`) and Mistral 5 Nano (`nemochonk`), mixtures of experts |
| --- | --- | --- |
| Placements | one card, tensor split, layer split | one card, split by layers, both cards on every layer (not Mistral 5 Nano); the second card's role (experts only, or also a share of the dense parts) measured at the first load and kept per model, cards, driver and binary ([hardware.md](hardware.md#the-roles-of-the-cards)) |
| Weight types | all 28 GGUF types; the scales of NVFP4 files are applied ([models.md](models.md#weight-types)) | all 28, in every tensor; the same for those scales |
| K and V | `f16`, `q8` to `q4`, K and V apart (`--kv`) | the same; the MTP block's in `q4` |
| The indexer's pooled keys | none (full attention) | `f16` |
| Larger than VRAM | no | experts in VRAM slots, a RAM tier and on the SSD |
| Context | `--context`, or the model's default (262 144 for Muse Glimmer, of its 1 048 576) or own (262 144 for the 27B) as far as VRAM holds it | `--context`, or the model's default (262 144 for Qwen4 35B-A3B, of its 1 048 576) or own (Flash-Next) as far as the indexer's keys fit in VRAM and K and V in RAM ([options.md](options.md#sequence-state)) |
| Past the trained context | YaRN, from the file's `rope.scaling` keys, or when `--max-request-context` lets one request hold more than the model's own context: the factor rounded up to 2, 4 and so on ([models.md](models.md#past-the-trained-context)) | the same; the indexer's keys and the MTP block too; not Mistral 5 Nano, which rotates no positions |
| MTP drafts | the block in the model file or in a file of its own; Muse Glimmer has none | the same, also Strata's packing ([models.md](models.md#drafters)) |
| DFlash2 drafts | chains or best-first draft trees, in every placement | chains or best-first draft trees, one card or both cards on every layer |
| Prompt cache | RAM and SSD levels | RAM and SSD levels; its RAM is what the expert tier leaves |
| Images | with `--mmproj`; Muse Glimmer through its own projector; video is refused by name | with `--mmproj`; a dense Qwen4 too; Mistral 5 Nano through its own projector |
| N-gram table from another file | `--ngram-table` reads the 35B's table in BF16, FP8, Q8_0, Q5_1 or IQ4_NL from a file or, by type, one that is fetched in place of the quant's own; a quant without its second file runs ([models.md](models.md#the-35bs-n-gram-table-from-another-file)) | the same (Qwen4 35B-A3B) |
| Vulkan (AMD and every other GPU CUDA does not run; Intel and integrated GPUs tried on one device; `--backend vulkan`) | one card or split by layers; the MTP block and DFlash2, images with `--mmproj`; no tensor split | one card, or split by layers over NVIDIA cards; K and V in RAM, the MTP block and DFlash2, images with `--mmproj`; no tensor split ([hardware.md](hardware.md#vulkan)) |
| AMD cards through HIP (`--backend hip`) | RDNA 4 by itself (one RX 9070 XT ran it), RDNA 3 and 2 for testers; one card or split ([hardware.md](hardware.md#amd-cards-through-hip)) | the same; one card or split by layers |
| LoRA adapters | llama.cpp GGUF adapters (`--lora`, `--lora-scaled`), scales per request (`lora`) or by `/lora-adapters`; dense projections, stream mixers, shared experts, the output head and the token embedding ([options.md](options.md#lora-adapters)); routed experts, the router, convolution taps, the n-gram table and the MTP block are refused by name | the same; on Mistral 5 Nano checked on a made-up model |

## Speed

| Feature | In one line |
| --- | --- |
| Speculative decoding | model drafters and the n-gram drafter; a step verifies as many drafts as pay, by their probability and the measured price of a step |
| Drafters by default | the MTP block, the DFlash2 drafter, both or none, whichever the first load measures to be fastest on the machine ([models.md](models.md#what-drafts-by-default)) |
| Drafters by kind | `--drafters mtp` or `dflash`: fetched where the file has none, written in 4 and 2 bits, the fewest bits that draft as well kept, a smaller one where that does not fit ([models.md](models.md#drafters)) |
| A failed drafter | a model that does not load with its drafters loads without them, and `/props` and `/metrics` say so ([models.md](models.md#the-first-load-with-a-drafter)) |
| An older MTP block is named | a 35B file whose block its makers replaced drafts with none by default and says so at load, with the remedies ([models.md](models.md#an-older-mtp-block-of-qwen4-35b-a3b)) |
| DFlash2 drafters made for SGLang | `tools/dflash-gguf.py` writes one as a `dflash` file in BF16, Q8_0 or Q4_K_M; causal drafters run beside Inco AI's ([models.md](models.md#a-dflash2-drafter-made-for-sglang)) |
| Draft trees | DFlash2, MTP and n-gram windows verify a best-first tree one row per node, or the greedy chain, whichever the step's rate chooses; DFlash2, MTP and n-gram run on CUDA and Vulkan; always on, with no option: on the 27B and the 35B they measure within noise or faster than chains on every prompt; on a mixture whose experts are in RAM and on the SSD (Flash-Next) they verify and answer as chains do, and their speed there is not measured; Muse Glimmer verifies chains only |
| Checked drafts | a draft stays only where the model itself picks that token, so the text changes only where two choices are nearly equal ([models.md](models.md#drafters)) |
| A drafter on a card of its own | a mixture's DFlash drafter on a card the model does not use, where the first load measures it faster, or as `--draft-device` says; the model's card keeps the room for experts ([hardware.md](hardware.md#a-drafter-on-a-card-of-its-own)) |
| The split of a mixture on several cards | the first load tries all the cards as a load chooses, a range of layers on each card and the main card alone, measures each, and keeps the fastest ([hardware.md](hardware.md#one-card-or-two)) |
| Draft vocabularies | `--draft-vocab` limits the tokens the model drafters propose; ready English lists for the Qwen and Muse tokenizers, and a tool for your own ([draft-vocab.md](draft-vocab.md)) |
| Prompts beside generation | prompts are read in pieces between rounds; each generating request keeps `--generation-floor` tokens/s (15) ([options.md](options.md#the-line-of-requests)) |
| Long prompts on a mixture | read layer by layer, each expert crosses the link once per prompt; waiting long prompts are read one after the other, the widest steps of a very long one in turn with shorter ones; a short one (one piece) is answered in between, a longer one waits for the step of the other that runs, which takes seconds; one of a better `priority` is read in pieces beside it, at a small part of its rate alone (`--parallel` in [options.md](options.md#sequence-state)) |
| Prompt kernels | the path of each weight type measured at load on every card; on CUDA weights in small i-quants are decoded once a step where that is faster; long prompts have an attention kernel of their own |
| Experts on the CPU | a mixture computes a missed expert from RAM on the CPU (AVX2, AVX-VNNI) or uploads it, whichever costs less |
| Experts read where they lie in RAM | on CUDA a card reads missed experts in page-locked RAM where the load measures that faster than an upload or the CPU (log: `experts in RAM on CUDA0: ...`; the RTX 4070 measures uploads faster) |
| Expert read-ahead | the routers of the next two layers predict picks; the store reads ahead from the SSD what pays |
| Model on several drives | `--model-copy <DIR>`, as often as there are drives: a mixture's experts and its n-gram table are read from every drive that holds a copy, each read from the one that has it first ([hardware.md](hardware.md#a-model-on-several-drives)) |
| Expert pruning | `--expert-prune` (off by default) lets a step skip or replace a weak pick only the SSD holds; it changes the output ([options.md](options.md#drafts-and-steps)) |
| Parallel requests | `--parallel` sequences at once (4 by default), each with its own place |
| Priorities | `priority` or `x-ares-priority`: a better priority goes first, and a running request gives way to one better by more than 10 ([api.md](api.md#priorities)) |

## Caches and memory

| Feature | In one line |
| --- | --- |
| Prefix cache | automatic, shared by all requests, with checkpoints of the recurrent state; `cache_prompt: false` keeps a request out |
| Checkpoints | after the system prompt and tools, at every message boundary, every 8192 tokens, and at the end of the last message where that costs no step (otherwise, and on a mixture reading a prompt layer by layer, at the page boundary before it): a repeated prompt computes only the tokens after it, also from the drive ([sequence-state.md](../dev/architecture/sequence-state.md#checkpoints)) |
| Claude Code's billing stamp | pinned on `/v1/messages` as upstream llama.cpp does, so its turns hit the cache |
| Prompt cache in RAM | inside `--ram`; a checkpoint place for each request that can run at once and two more always kept (three with `--cache`), so agents that take turns and conversations that fork resume near their end; beside a mixture's experts a conversation stays while its next turn is spared more time than the experts it displaces cost, and the rest gives way first ([prompt-cache.md](../dev/architecture/prompt-cache.md#ram-and-the-drive)) |
| Prompt cache on SSD | recommended for agents and long conversations: `--cache <DIR>`, `--cache-size`, `--cache-write-budget`: a conversation resumes after an unload and a restart, an earlier turn from its own checkpoint ([options.md](options.md#prompt-cache-on-the-ssd)) |
| One RAM limit | `--ram` covers all page-locked memory; memory goes back when the machine needs it; a container's or systemd scope's limit is kept (cgroup v2 and v1) ([options.md](options.md#host-memory)) |
| A VRAM cap | `--vram` caps what the engine holds on each device; a card that drives a display or that other programs use keeps a reserve ([hardware.md](hardware.md#vram)) |
| Usage profile | a mixture fills its expert tiers at the start from a profile of use |
| K and V in RAM | a mixture's K and V lie in page-locked RAM, on CUDA and Vulkan; the first pages stay in VRAM as far as the load measures that they pay, and there a mixture's conversations that decode come before idle ones, where VRAM and RAM hold every expert and VRAM no copies of the blocks they read. A dense Qwen4 does the same: its first pages take the VRAM its weights leave, and `--ram` sets how long its context may be |
| One expert pool | mixtures loaded together divide their expert tiers by recent use, each keeping its hot set ([options.md](options.md#several-models-at-once)) |

## API

| Feature | In one line |
| --- | --- |
| Routes | OpenAI chat, completions, Responses (stateless); Anthropic Messages; `/v1/models`, `/health`, `/metrics`, `/props`, `/tokenize`, `/detokenize`, `/lora-adapters` ([api.md](api.md#routes)) |
| LoRA scales | per request with `lora` (all three APIs) or globally with `POST /lora-adapters` ([api.md](api.md#other-routes)) |
| Sampling | temperature, dynamic temperature, top-k, top-p, min-p, typical, top-n-sigma, XTC, penalties, DRY, logit bias, mirostat, seed, `n`, logprobs; on the device |
| Defaults per model | every sampling field has an option, and the model file's `general.sampling.*` keys (`temp`, `top_k`, `top_p`, `min_p`) fill what options leave open; a request that names no temperature is greedy only when neither the options nor the file name a temperature; `"temperature": 0` is always greedy |
| Thinking | `reasoning_content` in and out, efforts, a token budget, ending it while it runs, a loop guard ([api.md](api.md#thinking)) |
| Structured output | GBNF `grammar`, `json_schema`, `response_format`; the thinking stays free ([api.md](api.md#structured-output)) |
| Tool calls | held to the tools' schemas by a grammar, streamed, also when opened inside the thinking; a call written without its marker is read back ([api.md](api.md#tool-calls)) |
| Claude Code | works against `/v1/messages`, with `context_management` and `thinking.display` ([api.md](api.md#messages)) |
| Reply length | `--max-tokens` and the cap `--max-tokens-limit` |
| Continuing a message | a last assistant message is continued (prefill) |
| llama.cpp's web UI | its chat page works against Ares ([api.md](api.md#llamacpps-web-ui)) |
| Documents | text files and the text of PDFs in a prompt, on all three APIs ([api.md](api.md#documents)) |
| Prompt progress | llama.cpp's `return_progress` on streams ([api.md](api.md#prompt-progress)) |
| Decisions (Jev mode) | `/v1/systemone` as Flide serves it: questions about a state answered from the labels' logits; with a vision tower (`--mmproj`) its `images` are read once for all the questions ([api.md](api.md#decisions)) |

## Server

| Feature | In one line |
| --- | --- |
| Access | API keys (`--api-key`, `--api-key-file`), CORS (`--cors-origins`), Host and Origin checks ([api.md](api.md#keys-and-access)) |
| Configuration | every option also as `ARES_<NAME>` and in `--config <FILE>` ([options.md](options.md)) |
| Models by name | `--model qwen3.8-27b`, `qwen3.8-flash-next`, `qwen4-35b-a3b`, `muse-glimmer` or `mistral-5-nano`: the quant recommended for the machine or any of unsloth's, fetched once and checked ([options.md](options.md#a-model-by-name)) |
| Setup | `ares setup`: the model and the quant asked for, the download, the drafter chosen by one load, and a preset file ([quickstart.md](quickstart.md#set-it-up)) |
| Several models | `--models-preset <file.ini>`: loaded on request, aliases, idle unload, load and unload routes ([options.md](options.md#the-preset-file)) |
| The line | the prompt with the least left to compute starts first, and a longer one after at most 32 later ones; `--queue <N>` bounds it (503 with `Retry-After`); `--timeout` for slow clients ([options.md](options.md#the-line-of-requests)) |
| Watchdog | a step longer than `--watchdog` (600 s) ends its requests with 503, and the server restarts in place |
| Step profile | `--step-profile <STEPS>`: a log line of where a device's steps go ([options.md](options.md#the-line-of-requests)) |
| Logs and metrics | a short log for people: a start in about 15 lines, a line for each request, the progress of whatever takes long, every refusal with its reason; the full log in a file or as JSON; Prometheus metrics ([quickstart.md](quickstart.md#logs-and-metrics)) |
| Checking a preset | `ares --check-preset <FILE>`: the file and each model's metadata checked without loading or touching a device; exit 0, or a line for every problem ([options.md](options.md)) |
| The options as data | `ares --help-json`: every option with its flag, key, kind, choices, default and scope, and the build's model architectures ([options.md](options.md)) |
| Version | `ares --version` names the release's tag and commit, or the commit of any other build, and the build day; so do the log's first line and `/props` |
| Release binary | one binary for Linux x86_64 (glibc 2.28 or newer; mixtures of experts need Linux 6.0 or newer) with CUDA code for 7.5, 8.0, 8.6, 8.9 and 12.0 and HIP code for RDNA 2, 3 and 4; CUDA where the NVIDIA driver implements 13.0 or newer, HIP where ROCm is there and every card is of RDNA 4, Vulkan otherwise, with a warning for a driver that is too old ([quickstart.md](quickstart.md#the-release-binary)) |
| Turing on CUDA | the default build and the release binary run RTX 20 and GTX 16 cards on CUDA; not yet checked against the reference on such a card, not tuned ([hardware.md](hardware.md#gpus)) |
| Self-check | `ares --self-check quick\|full`: the machine, the engine against its CPU reference, fixed benchmarks; a report sent nowhere ([self-check.md](self-check.md)) |
