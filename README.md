<h1 align="center">Ares</h1>

<p align="center">
  <b>Fast local LLM serving for the newest models, on the GPUs people own.</b><br>
  Linux · NVIDIA (CUDA 13) · AMD and Intel (Vulkan) · Rust · Apache 2.0
</p>

<p align="center">
  <a href="LICENSE"><img alt="Licence" src="https://img.shields.io/badge/licence-Apache%202.0-blue"></a>
  <a href="https://github.com/prometheion/ares/issues"><img alt="Issues" src="https://img.shields.io/github/issues/prometheion/ares"></a>
</p>

Ares is an inference server for large language models on one to a few consumer
GPUs. It reads GGUF files and serves them over the OpenAI and Anthropic HTTP
APIs, so Claude Code and other agent tools work against it.

> **Ares is experimental.** There is no release yet. Options, the API's shape,
> the files it keeps on disk and the code change without notice.

## How it works

Ares has two pipelines, and every model runs through one of them.

- **The dense pipeline** keeps a model wholly on the GPUs. One card or several,
  split by tensors or by layers.
- **The mixture pipeline** runs mixtures of experts far larger than the VRAM.
  Its goal is **streaming from the SSD**: a model larger than the RAM, at little
  loss of speed. A step's experts come from four layers:
  1. **VRAM** holds the hot experts.
  2. **RAM** holds the warm ones. The CPU computes what is missing there while
     the GPU runs the step.
  3. **The SSD** holds the rest, streamed in as the steps pick them.
  4. **Expert pruning** (opt in, `--expert-prune`): a weak pick that only the
     SSD holds is skipped, or replaced by a similar expert that is already
     closer, so that no step waits for the drive.
- **K and V in RAM.** Qwen4's Qwen Sparse Attention picks the blocks each row
  reads through a small indexer, so a step reads about the same amount however
  long the context is. Ares therefore keeps K and V in RAM; only the indexer's
  keys stay on the card. The VRAM goes to what needs it more: the experts of a
  mixture, or the weights of a dense Qwen4 model, which then fit on a smaller card,
  with long contexts held in RAM.
- **Drafting, chosen for each step.** The n-gram drafter, the model's MTP block
  and a DFlash block drafter compete. Every step takes the drafts that pay, by
  their chance and by the measured price of a step, and drafts nothing where
  drafting would lose. Draft trees for DFlash are in work.
- **Many requests at once.** Several sequences run side by side on paged K and
  V, with priorities. A long prompt is read beside running requests, not ahead
  of them. This is where llama.cpp's server struggles. Each conversation's next
  turn starts from the prompt cache in VRAM, RAM or on the SSD.

Ares supports only the newest architectures, and it keeps nothing for
compatibility. An unknown model, option or GPU is refused by name.

| Feature | What it does |
|---|---|
| **Models by name** | `ares --model qwen3.8-27b` picks a quant for the machine, fetches it from Hugging Face and serves it. `ares setup` asks and writes a preset |
| **Parallel requests** | `--parallel` sequences at once, each with its own place; a better `priority` goes first and a worse running request gives way |
| **Drafters by name** | `--drafters mtp` or `dflash` fetches the drafter where the model carries none, writes it in 4 and 2 bits and keeps the one that drafts as well in fewer bits |
| **APIs** | OpenAI chat, completions and Responses; Anthropic Messages; streaming, tools, structured output and grammars, reasoning, images |
| **Memory** | One limit for host memory (`--ram`), in a fixed order: K and V of running requests first (in RAM for Qwen4's sparse attention), the expert tier next, the prompt cache last. Nothing spills silently |
| **Self-check** | `ares --self-check` checks every GPU against the CPU reference, times the machine and writes a hardware report |
| **Metrics** | Prometheus counters and a per-request log in llama.cpp's style |

## Models

| Name | Kind | Files |
|---|---|---|
| `qwen4-35b-a3b` | mixture | [`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) |
| `qwen3.8-27b` | dense | [`unsloth/Qwen3.8-27B-GGUF`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF) |
| `qwen3.8-flash-next` | mixture | [`unsloth/Qwen3.8-Flash-Next-GGUF`](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF) |

Other GGUF files of these architectures load too (`qwen35`, `qwen4exp`). Every
GGUF weight type is supported ([models](docs/user/models.md)).

## Get started

You need:
- Linux;
- Rust (`rust-toolchain.toml` picks it);
- for NVIDIA cards, the CUDA 13 toolkit;
- for the Vulkan shaders, a current `glslc`.

[The quickstart](docs/user/quickstart.md) has the details.

```sh
cargo build --release
target/release/ares setup
```

`ares setup` says what the machine has and asks for a model and a quant. Its
recommendation is the default. It fetches the files, writes `ares.ini`, and
then:

```sh
target/release/ares --models-preset ares.ini
```

Or name a model, or a file of your own:

```sh
target/release/ares --model qwen4-35b-a3b
target/release/ares --model ~/models/Qwen3.8-27B-UD-Q4_K_S.gguf
```

The server answers on `127.0.0.1:8000`:

```sh
curl http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "Qwen3.8-27B-UD-Q4_K_S",
  "messages": [{"role": "user", "content": "Hello"}]
}'
```

<details>
<summary><b>Claude Code against Ares</b></summary>

```sh
export ANTHROPIC_BASE_URL=http://127.0.0.1:8000 ANTHROPIC_API_KEY=unused
export ANTHROPIC_DEFAULT_OPUS_MODEL=Qwen3.8-27B-UD-Q4_K_S \
  ANTHROPIC_DEFAULT_SONNET_MODEL=Qwen3.8-27B-UD-Q4_K_S \
  ANTHROPIC_DEFAULT_HAIKU_MODEL=Qwen3.8-27B-UD-Q4_K_S
export API_TIMEOUT_MS=1800000
claude --model Qwen3.8-27B-UD-Q4_K_S
```

</details>

## GPUs

| GPU | Backend | State |
|---|---|---|
| NVIDIA RTX 30, 40, 50 (Ampere, Ada, Blackwell) | CUDA 13 | tested, one card or two |
| AMD, Intel, older NVIDIA | Vulkan | dense models on one card; mixtures and several cards to come |

Other NVIDIA classes are refused by the CUDA build and run through Vulkan
([hardware](docs/user/hardware.md)).

## Measured

Every number belongs to a build. [The results table](docs/user/results.md) has
one row for each run, with its commit, the machine, and llama.cpp or Strata on
the same machine. Two rows from it:

| Machine | Model | Ares | llama.cpp, same machine |
|---|---|---|---|
| RTX 4080 16 GB | Qwen3.8 27B IQ3_XXS, MTP | 111 tok/s | 78 tok/s |
| RTX 4070 + RTX 3060 | Qwen3.8 27B Q4_K_S, 262k context, MTP | 113 tok/s after a 96k prompt | – |

To add a row, run `ares --self-check` and send the report through the
"Hardware report" issue form ([self-check](docs/user/self-check.md)).

## Documentation

| For | Where |
|---|---|
| Running Ares: options, models, hardware, the API, features | [docs/user/](docs/user/quickstart.md) |
| How Ares works, and changing it: architecture, kernels, experiments | [docs/dev/](docs/dev/README.md) |
| What comes next | [ROADMAP.md](https://github.com/prometheion/ares/blob/docs/roadmap/ROADMAP.md) and the [issues](https://github.com/prometheion/ares/issues) |

## Contributing

[AGENTS.md](AGENTS.md) holds the rules for every change, by people and coding
agents alike:
- nothing gets slower;
- outputs are checked against the CPU reference;
- nothing is tuned to one machine;
- no options kept for compatibility.

## Thanks

Ares takes what works best from the engines before it. Most of it was learned by
reading their code and measuring against them, and the code it ports is named in
[THIRD-PARTY-NOTICES](THIRD-PARTY-NOTICES).

- [ggml and llama.cpp](https://github.com/ggml-org/llama.cpp) gave GGUF and its
  weight types (`ares-quant` ports ggml's quantization code). They also gave the
  shape of many kernels and the server's API, and every test is held to them.
- [Piggidragon/llama.cpp](https://github.com/Piggidragon/llama.cpp) is the fork
  Ares grew out of: quantized flash attention, tensor split with peer-to-peer
  sums, MTP drafts and the conversation cache.
- [Strata](https://github.com/Niko1221/Strata) showed experts in VRAM, RAM and on
  the SSD on consumer cards.
- [TokenWing](https://github.com/runmyai/tokenwing) showed prompts read layer by
  layer and experts streamed.
- [vLLM](https://github.com/vllm-project/vllm),
  [SGLang](https://github.com/sgl-project/sglang) and
  [FlashInfer](https://github.com/flashinfer-ai/flashinfer) showed paged K and V,
  the prefix cache and scheduling.
- [ktransformers](https://github.com/kvcache-ai/ktransformers) and
  [ik_llama.cpp](https://github.com/ikawrakow/ik_llama.cpp) split experts between
  GPU and CPU.
- [DFlash](https://huggingface.co/z-lab) showed block drafters.
- [Unsloth](https://huggingface.co/unsloth) made the GGUF files, and the Qwen team
  made the models.

## Licence

Ares is under the [Apache License 2.0](LICENSE). Code ported from other projects
keeps its own licence: see [THIRD-PARTY-NOTICES](THIRD-PARTY-NOTICES).
