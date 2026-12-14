# Features

What Ares does today on `main`, one line each. Everything here runs on CUDA and was
tested on an RTX 4070 with an RTX 3060, on an RTX 4060 Ti and on an RTX 5060 Ti (see
[hardware.md](hardware.md)). The long form of this list, as of 2026-11-23, is
[`../dev/features-in-detail.md`](../dev/features-in-detail.md); what is missing is in
[`../OPEN.md`](../OPEN.md).

## Models

| | Qwen3.8 27B (`qwen35`, dense) | Qwen3.8 Flash-Next (`qwen4exp`, mixture of experts) |
| --- | --- | --- |
| Placements | one card, tensor split, layer split | one card, by layers, both cards on every layer (the second card's role measured at the first load and remembered per model, cards, driver and binary) |
| Weight types | all 28 GGUF types | all 28, in every tensor |
| K and V | `f16`, `q8` to `q4`, K and V apart (`--kv`) | the same; the MTP block's in `q4` |
| Larger than VRAM | no | experts in VRAM slots, a RAM tier and the SSD; the CPU computes missed ones |
| Context | `--context`, or the model's own (262 144) as far as VRAM holds it | `--context` (all sequences together), or the model's own (262 144) as far as its indexer's keys fit in VRAM and its K and V in RAM beside the tier of experts (the context follows the RAM); a larger `--context` loads with a warning that says what it costs |
| MTP drafts | the block in the model file or in a file of its own; exact | the block from a file of its own (Strata's packing or the model's own MTP files) or from the model file; exact |
| DFlash2 drafts | chains, one card or tensor split | chains, one card or both cards on every layer |
| Prompt cache | RAM and SSD levels | RAM and SSD levels; its RAM is what the expert tier leaves |
| Images | with `--mmproj` | with `--mmproj` |
| Vulkan (`--backend vulkan`) | one card; no image tower and no DFlash2 drafter yet | one card, or a range of layers on each of several; its K and V in RAM beyond the first pages, as on CUDA, steps of up to eight rows (a prompt eight tokens a step), the MTP block; no tensor split, no DFlash2 drafter and no image tower yet |

## Speed

| Feature | In one line |
| --- | --- |
| Speculative decoding | model drafts and the n-gram drafter; a step verifies as many drafts as pay, by their probability and the measured price of a step |
| Drafters by kind | `--drafters mtp` or `dflash`: fetched from the official source where the model file carries none, written in 4 and 2 bits, the one that surely drafts as well in the fewest bits kept; what cannot be decided is kept with its reason for that setup where the drafter is at fault and tried again at the next start of the server, and a model that does not load with its drafters is loaded without them, with a drafter `--drafters` names but the load left out shown in `/props` and `/metrics` ([models.md](models.md#drafters)) |
| An MTP block on a mixture only where it pays | Flash-Next's and Qwen4 35B-A3B's blocks draft by default where the first load with the devices and options did not measure them slower, twice, than the model without them; prompts may be up to 5 % slower where answers gain four times as much; their experts share the tiers and a link leaves out what VRAM does not hold ([models.md](models.md#drafters)) |
| An older MTP block is named | a model file that carries a block its makers have since replaced (Qwen4 35B-A3B's quants before unsloth's block of 2026-12-07, which still load by name) drafts with none by default, and is said once at load with the remedies (by name a fresh download or `--drafters FILE` with the new block's file; by path also unsloth's `graft_mtp.py`); asked for, it drafts as it is ([models.md](models.md#drafters)) |
| DFlash2 drafters made for SGLang | `tools/dflash-gguf.py` writes one (safetensors and `config.json`, such as RadixArk's for Qwen4 35B-A3B) as a `dflash` file in BF16 and Q8_0, and Q4_K_M through llama.cpp's quantizer; causal drafters run beside Inco AI's ([models.md](models.md#drafters)) |
| Exact drafts | on the 27B the text with drafts is token for token the text without |
| Draft vocabularies | `--draft-vocab` limits the tokens the model drafters propose; ready English lists (prose, code, shell) for the models' tokenizer, and an example that makes and checks one on your own text, in any language ([draft-vocab.md](draft-vocab.md)) |
| Prompts beside generation | prompts are read in pieces between rounds (Flash-Next: a long prompt layer by layer, paused for the rounds, and a second long prompt after it); each generating request keeps `--generation-floor` tokens/s (20), and a request of a better priority than the prompt about two thirds of its pace |
| Long prompts, Flash-Next | read layer by layer, each expert crosses the link once per prompt; a new request cuts in between micro-batches; long prompts that wait together are read one after the other, each layer by layer; a short prompt, one piece of at most `--ubatch-size` rows (halved until a step of them takes at most half a second: 64 rows on an RTX 4070 with IQ2_XS), is answered in between, and a longer one waits for the whole reading of the other, without a time bound while nothing generates; a long prompt of a better `priority` than the one being read is read in pieces beside it, at a small part of its rate alone |
| Prompt kernels | the path of each weight type measured at load on every card; the attention of long prompts has a kernel of its own |
| Experts on the CPU | Flash-Next computes a missed expert from RAM on the CPU (AVX2, AVX-VNNI) or uploads it, whichever the cost model says |
| Experts read where they lie in RAM | on CUDA a device whose kernels read an expert in page-locked RAM over the link no slower than an upload or the CPU would serve it (measured at load, logged as `experts in RAM on CUDA0: ...`) reads its misses there instead of uploading them (on the RTX 4070 the load chooses uploads: reading in place is slower there) |
| Expert read-ahead | the routers of the next two layers predict picks; the store reads ahead from the SSD what pays |
| Expert pruning | `--expert-prune` (off by default) lets a step skip or replace a weak pick that only the SSD holds; it changes the output |
| Parallel requests | `--parallel` sequences at once (4 by default), each with its own place |
| Priorities | `priority` or `x-ares-priority`; a better priority goes first, and a running request gives way to one that is better by more than 10 (SGLang's threshold and rule, lower number first) |

## Caches and memory

| Feature | In one line |
| --- | --- |
| Prefix cache | automatic, shared by all requests, with checkpoints of the recurrent state; a request with `cache_prompt: false` keeps out of it |
| Checkpoints | at the end of the system prompt and the tools, at every message boundary, every 8192 tokens of a prompt, and at the end of its last message where that costs no step (the page boundary before it otherwise, and on Flash-Next): a repeated prompt computes only the few tokens after its last message, also from the drive |
| Claude Code's billing stamp | pinned on `/v1/messages` as upstream llama.cpp does, so its turns hit the cache |
| Prompt cache in RAM | inside `--ram`, the lowest user of it; two checkpoint places are always kept, as the cards lock them (the newest checkpoint and the one its request resumed from, so that both a conversation that goes on and one that forks from the same history resume near its end) |
| Prompt cache on SSD | `--cache <DIR>`, `--cache-size`; a conversation resumes after an unload and a restart, and an earlier turn asked again resumes from its own checkpoint |
| One RAM limit | `--ram` covers all page-locked memory; the engine gives memory back when the machine needs it; in a container or a systemd scope it keeps to the group's memory limit (cgroup v2 and v1) |
| A VRAM cap | `--vram` caps what the engine holds on each device; a device that drives a display or that other programs use keeps a reserve for them without asking |
| Usage profile | Flash-Next fills its expert tiers from a profile of use at the start |
| K and V in RAM, near pages measured | a mixture's K and V lie in page-locked RAM as sequences grow; the first pages stay in VRAM as far as the load measures that they pay (what a cell read over the link costs a decode step against the misses their VRAM as expert slots would spare), and the log says what it measured |

## API

| Feature | In one line |
| --- | --- |
| Routes | OpenAI chat, completions, Responses (stateless); Anthropic Messages; `/v1/models`, `/health`, `/metrics`, `/props`, `/tokenize`, `/detokenize` ([api.md](api.md)) |
| Sampling | temperature, dynamic temperature, top-k, top-p, min-p, typical, top-n-sigma, XTC, penalties, DRY, logit bias, mirostat, seed, `n`, logprobs; on the device |
| Defaults per model | every sampling field has an option; without one a reply is greedy |
| Thinking | `reasoning_content` in and out, efforts (an API's default level the template does not know is its default; `none` and `off` switch it off), a budget of tokens, a way to end it while it runs, a loop guard with its thresholds as options and request fields, and an opt-in look for passages that come again |
| Structured output | GBNF `grammar`, `json_schema`, `response_format`; the thinking stays free |
| Tool calls | held to the tools' schemas by a grammar (the rules of a string argument too), streamed, also when opened inside the thinking; a call the model writes without its marker is read back |
| Claude Code | works against `/v1/messages`, with `context_management` and `thinking.display` |
| Reply length | `--max-tokens` and the cap `--max-tokens-limit` |
| Continuing a message | a last assistant message is continued (prefill) |
| llama.cpp's web UI | its chat page works against Ares: `/props` as it reads it, `/slots`, `/tools`, a stream that goes on after a reload and is read again from a byte (`X-Conversation-Id`), `n_predict: 0` to fill the prompt cache, `typ_p` ([api.md](api.md#llamacpps-web-ui)) |
| Documents | text files and the text of PDFs in a prompt on the three routes, where the part stands (chat `file`, Messages `document`, Responses `input_file`); a PDF without a text layer is refused ([api.md](api.md#documents)) |
| Prompt progress | llama.cpp's `return_progress` on streams: `prompt_progress` as the prompt is read, also through a pass of Flash-Next ([api.md](api.md#prompt-progress)) |
| Decisions (Jev mode) | `/v1/systemone` as Flide serves it: questions about a state answered from the labels' logits, the state computed once and forked into the questions, several requests in one body |

## Server

| Feature | In one line |
| --- | --- |
| Access | API keys (`--api-key`, `--api-key-file`), CORS (`--cors-origins`), Host and Origin checks |
| Configuration | every option also as `ARES_<NAME>` and in `--config <FILE>` ([options.md](options.md)) |
| Models by name | `--model qwen3.8-27b`, `qwen3.8-flash-next` or `qwen4-35b-a3b`, `--quant`: the quant recommended for the machine or any of unsloth's, fetched once, checked by sha256, continued after an outage, a stop or a crash ([options.md](options.md#a-model-by-name)) |
| Setup | `ares setup`: two questions (the model, its quant with what each would be on the machine), the download, the drafter chosen by one load, and a preset file that serves it ([quickstart.md](quickstart.md#set-it-up)) |
| Several models | `--models-preset <file.ini>`: loaded on request, aliases, idle unload, load and unload routes |
| The line | `--queue <N>` bounds it (503 with `Retry-After`); `--timeout` for slow clients |
| Watchdog | a step that runs longer than 600 s fails its engine; its requests end with the reason |
| Step profile | `--step-profile <STEPS>`: a log line of where a device's steps go (host and, on Vulkan, the device's time from each barrier to the next and the gaps between batches) ([options.md](options.md#the-line-of-requests)) |
| Logs and metrics | a request's timings as llama.cpp prints them, the progress of long prompts, every refusal with its reason; Prometheus metrics ([quickstart.md](quickstart.md#logs-and-metrics)) |
| Version | `ares --version` names the version, the commit and the day of the build; so do the log's first line and `/props` |
| Turing on CUDA | a build with `ARES_CUDA_ARCHS=75` runs RTX 20 and GTX 16 cards on CUDA with paths of their own; untested on a real card so far ([hardware.md](hardware.md#gpus)) |
| Self-check | `ares --self-check quick\|full`: the machine, the 0.8B against the CPU reference on every device, fixed benchmarks of the models found; a JSON report and a summary for a hardware report, sent nowhere ([self-check.md](self-check.md)) |
