# Ares

An inference server for large language models on one to a few consumer GPUs,
written in Rust. It reads GGUF models, runs them through CUDA on Linux and
serves them over the OpenAI and Anthropic HTTP APIs.

> **Ares is experimental.** There is no release. Options, the shape of the API,
> the files it keeps on disk and the code itself change without notice. Run it
> beside a server you trust, such as llama.cpp, not in place of one.

## Why Ares

Ares exists for five reasons, and every piece of work is weighed against them:

1. **Speed**, always.
2. **Parallel requests.** llama.cpp serves several requests at once poorly, and
   vLLM needs a lot of VRAM to do it well.
3. **Efficient use of VRAM and RAM.**
4. **Large mixtures of experts streamed from the SSD:** a model larger than RAM,
   in a 4- or 5-bit quantization, without a large loss of speed.
5. **Room for experiments:** new ways to read experts ahead, to draft, to read
   prompts and to prune experts.

It supports the newest model architectures only and keeps no options for
compatibility: llama-server's option names are not accepted.

The first statement of the goals is
[issue 1](https://github.com/prometheion/ares/issues/1) (2026-11-09). Some of
it has been decided differently since, for example the GPUs CUDA runs on;
[`docs/OPEN.md`](docs/OPEN.md) holds the current decisions.

## Status

There is no release. What runs on `main`:

| | |
| --- | --- |
| Models | Qwen3.8 27B (`qwen35`, dense) and Qwen3.8 Flash-Next (`qwen4exp`, a mixture of experts whose experts live in VRAM, RAM and on the SSD), as GGUF files in any of the 28 GGUF weight types; images through the model's projector ([models](docs/user/models.md)) |
| GPUs | CUDA on NVIDIA Ampere (8.6, RTX 30), Ada (8.9, RTX 40) and Blackwell (12.0, RTX 50), one card or two (a Blackwell card alone so far); other GPUs are refused and are meant to run through the Vulkan backend later ([hardware](docs/user/hardware.md)) |
| System | Linux only |
| APIs | OpenAI chat, completions and Responses; Anthropic Messages, so Claude Code works against Ares; Prometheus metrics ([API](docs/user/api.md)) |

[`docs/user/features.md`](docs/user/features.md) lists what Ares does, one line
each; [`docs/OPEN.md`](docs/OPEN.md) what is open and in work.

## Getting started

```sh
cargo build --release
target/release/ares --model ~/models/Qwen3.8-27B-UD-Q4_K_S.gguf
```

[`docs/user/quickstart.md`](docs/user/quickstart.md) has what the build needs,
both models, a first request and Claude Code; [`docs/README.md`](docs/README.md)
lists every document, for running Ares and for developing it. The rules for
changing Ares, for people and coding agents, are in [`AGENTS.md`](AGENTS.md).

## Measured

What Ares does on real machines, beside llama.cpp and Strata where they ran on the same machine,
is in one table: [`docs/user/results.md`](docs/user/results.md). Testers add to it with
`ares --self-check` and the "Hardware report" issue form.

## Thanks

Ares takes what works best from the engines that came before it. Most of it
was learned from reading their code and measuring against them; only ggml's
quantization code is ported (see [`THIRD-PARTY-NOTICES`](THIRD-PARTY-NOTICES)).
With thanks to:

- [ggml and llama.cpp](https://github.com/ggml-org/llama.cpp): GGUF and its
  weight types (`ares-quant` is a port of ggml's quantization code), the shape of
  many kernels, the server's API shapes, and the reference every test is held to.
- [Piggidragon/llama.cpp](https://github.com/Piggidragon/llama.cpp), the llama.cpp
  fork Ares grew out of: quantized flash attention, tensor split with peer-to-peer sums, MTP and
  DSpark drafts, the drafts' price rule and the conversation cache, which Ares
  set out to beat.
- [Strata](https://github.com/Niko1221/Strata): the reference for mixtures of
  experts on consumer cards: experts in VRAM, RAM and on the SSD, the CPU for
  the misses, large prompt chunks on borrowed slots, the usage profile.
- [TokenWing](https://github.com/runmyai/tokenwing) (Run My AI): prompts read
  layer by layer, experts streamed from the SSD, the routers of the next layers
  as a prediction.
- [vLLM](https://github.com/vllm-project/vllm), [SGLang](https://github.com/sgl-project/sglang)
  and [FlashInfer](https://github.com/flashinfer-ai/flashinfer): paged K and V,
  the prefix cache, scheduling and preemption by priority.
- [ktransformers](https://github.com/kvcache-ai/ktransformers),
  [ik_llama.cpp](https://github.com/ikawrakow/ik_llama.cpp) and the MoE offload
  papers: experts split between GPU and CPU.
- TensorFold, [DFlash](https://huggingface.co/z-lab) and DSpark: drafting with
  trees and block drafters; [Basalt](https://github.com/jesdga95/basalt),
  [Flide](https://github.com/OmniJev/Flide), [beellama.cpp](https://github.com/Anbeeld/beellama.cpp)
  (KVarN) and [TheCodacus' llama.cpp fork](https://github.com/thecodacus/llama.cpp)
  for their ideas.
- [Unsloth](https://huggingface.co/unsloth) for the GGUF files, and the Qwen team
  for the models.

## License

Apache-2.0; see [`LICENSE`](LICENSE).

Code ported from other projects keeps its own license; see
[`THIRD-PARTY-NOTICES`](THIRD-PARTY-NOTICES).
