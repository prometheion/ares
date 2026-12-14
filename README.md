<p align="center">
  <img src="docs/images/ares-banner.svg" alt="Ares: the red planet with its moons Phobos and Deimos" width="100%">
</p>

<p align="center">
  Linux · NVIDIA (CUDA 13) · AMD and Intel (Vulkan) · Apache 2.0
</p>

Ares is a local inference server for GGUF models on one to a few consumer GPUs. It speaks the
OpenAI and Anthropic APIs, so agent tools such as Claude Code work against it.

- **Little memory, little speed lost.** A mixture of experts far larger than the VRAM keeps its
  experts in VRAM, RAM and on the SSD, each byte where it gains most. The goal is the speed of
  engines that hold the whole model in RAM, in a fraction of that RAM, under one limit you set.
- **Many requests at once.** Agents and users run side by side, each with its own context. A
  long prompt is read beside running answers, not ahead of them, and every conversation's next
  turn starts from the prompt cache.
- **Several models at once.** Mixtures loaded side by side share one expert cache, which leans
  towards the model in use.

> **Ares is experimental.** There is no release yet, and options, the API and the files it keeps
> change without notice.

## Get started

```sh
cargo build --release
target/release/ares setup                       # asks for a model, fetches it, writes ares.ini
target/release/ares --models-preset ares.ini    # serves on 127.0.0.1:8000
```

What a build needs, a first request and Claude Code are in the
[quickstart](docs/user/quickstart.md).

## Documentation

- [How Ares works](docs/user/how-it-works.md), in plain words.
- [Models](docs/user/models.md), [hardware](docs/user/hardware.md),
  [options](docs/user/options.md), [the API](docs/user/api.md) and
  [every feature](docs/user/features.md).
- [Measurements](docs/user/results.md), each with its build and machine.
- [Changing Ares](docs/dev/README.md): the architecture, and the rules in [AGENTS.md](AGENTS.md).
- [What comes next](https://github.com/prometheion/ares/blob/docs/roadmap/ROADMAP.md).

## Licence

Apache License 2.0 ([LICENSE](LICENSE)). Ares builds on the engines before it; code it ports keeps
its own licence ([THIRD-PARTY-NOTICES](THIRD-PARTY-NOTICES)), and [the thanks](docs/thanks.md)
name what each gave.
