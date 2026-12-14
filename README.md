<p align="center">
  <img src="docs/images/ares-banner.svg" alt="Ares: the red planet with its moons Phobos and Deimos" width="100%">
</p>

<p align="center">
  Linux · NVIDIA (CUDA 13) · AMD and Intel (Vulkan) · Apache 2.0
</p>

Ares is a local inference server for GGUF models on one to a few consumer GPUs. It is compatible
with the OpenAI and Anthropic APIs, so agents such as Claude Code work with it.

- **Less memory, same speed.** A mixture of experts far larger than the VRAM keeps its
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

**You need**

| | |
|---|---|
| Linux | with your GPU's driver: NVIDIA's, or a Vulkan 1.2 driver such as Mesa's for AMD and Intel |
| [Rust](https://rustup.rs) | `rustup`; the repository picks the version |
| CUDA toolkit 13 | for NVIDIA RTX 30, 40 and 50 cards; RTX 20 and GTX 16 with `ARES_CUDA_ARCHS=75,86,89,120` (not yet tested on a real card); leave it out for any other GPU |
| `glslc` 2024 or newer | for the Vulkan shaders, from the Vulkan SDK or LunarG's `shaderc` |

**Build, set up and run**

```sh
git clone https://github.com/prometheion/ares.git && cd ares \
  && cargo build --release \
  && target/release/ares setup \
  && target/release/ares --models-preset ares.ini
```

`ares setup` looks at the machine, asks for a model and a quant, fetches them and writes
`ares.ini`. The server then answers on `127.0.0.1:8000`, over the OpenAI and Anthropic APIs.

<details>
<summary>No NVIDIA card, or an old <code>glslc</code></summary>

- **AMD, Intel or another GPU:** do not install a CUDA toolkit, not even a distribution's
  `nvidia-cuda-toolkit`. Without `nvcc` the build makes no CUDA kernels, and Ares runs every
  GPU through Vulkan.
- **Ubuntu 24.04** ships a `glslc` that is too old for the shaders. Take LunarG's:

  ```sh
  sudo curl -sS -o /etc/apt/trusted.gpg.d/lunarg.asc https://packages.lunarg.com/lunarg-signing-key-pub.asc
  sudo curl -sS -o /etc/apt/sources.list.d/lunarg-vulkan-noble.list https://packages.lunarg.com/vulkan/lunarg-vulkan-noble.list
  sudo apt update && sudo apt remove glslc && sudo apt install shaderc
  ```

</details>

The [quickstart](docs/user/quickstart.md) has the rest: the build's settings, a first request,
models by name and Claude Code.

**Or with a dashboard:** [Easy-Ares](https://github.com/EssEnn/Easy-Ares), a project of its own,
runs Ares for you. You pick a model and its settings in a web dashboard or a desktop app; it
starts Ares, checks that it came up and serves the models on one address.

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
