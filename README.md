<p align="center">
  <img src="docs/images/ares-banner.svg" alt="Ares: the red planet with its moons Phobos and Deimos" width="100%">
</p>

<p align="center">
  Linux · NVIDIA (CUDA 13) · AMD (HIP or Vulkan) · Apache 2.0
</p>

Ares is a local inference server for GGUF models on one to a few consumer GPUs. It is compatible
with the OpenAI and Anthropic APIs, so agents such as Claude Code work with it. It is made for a
small team that shares one machine: the cards and the RAM it already has, not a GPU server.

- **Several users at once:** each with its own context, answers that go on while a long prompt is
  read, and a next turn that starts from the prompt cache.
- **Several models on one machine:** mixtures of experts side by side on the same cards, sharing
  one expert cache and one RAM limit.
- **Models far larger than the VRAM:** experts in VRAM, RAM and on the SSD, under one limit you
  set.
- **Decisions (Jev mode) from the chat model you already run:** no separate decision model.
  The same loaded model answers chat requests and `/v1/systemone` decisions at once, by choosing
  among fixed options without generating ([api.md](docs/user/api.md#decisions)).
- **The prompt cache on the SSD** (`--cache`): conversations resume after an unload or a restart,
  and a daily write limit can bound the drive's wear.

Ares aims at the cost per user: more users and more models on the machine you have.

### Against other local engines

| | Ares | Strata | Basalt | llama.cpp |
| --- | --- | --- | --- | --- |
| Several requests at once | on by default (4), with a floor of speed beside long prompts | opt-in, one by default | opt-in, one by default | on by default (slots) |
| Several models in one server | mixtures share one expert cache and one RAM limit | one model per server | several only on separate cards | a router with a process per model, nothing shared |
| Prompt cache on the SSD | with `--cache`, all models in one directory, a daily write limit | an SSD tier for parked conversations, kept over restarts opt-in | conversations on disk, kept over restarts (`--conversation-cache-disk-mib`, opt-in) | slots saved and restored by hand (`--slot-save-path`) |
| Decisions (Jev mode, `/v1/systemone`) | from any loaded chat model, beside its chat requests | no | no | no |
| A mixture larger than VRAM and RAM | experts in VRAM, RAM and on the SSD, under one limit | full speed wants RAM for all experts plus about 10 GB; from the SSD "much slower" | experts in VRAM, on a peer card, in RAM and on the SSD | experts on the CPU, through the page cache |
| GPUs | NVIDIA RTX 30 to 50 (CUDA; RTX 20 runs too, not checked on such a card), AMD (HIP on RDNA 4 with ROCm, else Vulkan) | NVIDIA, AMD, Intel Arc, Apple | NVIDIA Blackwell | nearly all |
| Systems | Linux | Windows, Linux, Mac | Linux, Windows | nearly all |

### Measured

Ares beside the other engine on the same machine and model, and for the mixtures with about the same RAM:
prompt and decode in tokens a second for one request, and the turns a minute that four coding agents finish
while they work at the same time (short replies, prompts of up to 10K to 29K tokens).

| Setup | Engine | Prompt | Decode | Four agents |
| --- | --- | ---: | ---: | ---: |
| Qwen4-35B-A3B Q8, one RTX 4070 12 GB, about 22 GB of RAM | **Ares** | **1571** | **40.1** | **7.2** |
| | Strata | 501 | 6.7 | 1.3 |
| Qwen3.8-Flash-Next IQ2_XS, one RTX 4070 12 GB, about 22 GB of RAM | **Ares** | **895** | **28.7** | **5.2** |
| | Strata | 216 | 17.2 | 1.1 |
| Qwen3.8-27B Q4_K_S, RTX 4070 + RTX 3060 | **Ares** | 1073 | **57.3** | **19.0** |
| | llama.cpp | **1166** | 38.4 | 14.4 |

In the first two setups a part of the experts does not fit in VRAM and RAM together and is read from the
SSD, so its speed counts for both engines. On the 35B and the 27B the two engines ran some hours apart on the
same day. With a smaller quant that fits, Strata is ahead of Ares.
[Results](docs/user/results.md#what-the-numbers-rest-on) has those numbers, the settings of each engine and
more setups.

How much RAM that takes, on one RTX 5060 Ti 16 GB: the turns a minute of the same four agents, and in brackets
the RAM the engine holds for them. For the 20 GiB budgets a program held the rest of the
machine's 64 GB, so that 24 GiB were free, as on a PC with 32 GB.

| | Ares, 20 GiB budget | Strata, 20 GiB budget | Strata, its own choice |
| --- | ---: | ---: | ---: |
| Qwen4-35B-A3B Q8 | **12.5** (20 GiB) | 2.0 (22 GiB) | 11.3 (44 GiB) |
| Qwen3.8-Flash-Next IQ2_XS | 8.8 (20 GiB) | 1.0 (20 GiB) | **11.8** (42 GiB) |

With that much RAM Strata also decodes one request faster. Ares has no kernels made for the RTX 50 yet.
[The budgets between](docs/user/results.md#one-rtx-5060-ti-against-the-ram) and the settings are in the results.

vLLM and SGLang are a different kind of engine: they are built for GPU servers and hold the model
in VRAM by default, with offload to RAM as an option and no SSD tier for experts.

## Get started

### With Easy-Ares

Ares is the engine. [Easy-Ares](https://github.com/EssEnn/Easy-Ares), a project of its own, is the
easy way to run it: you pick a model and its settings in a web dashboard or a desktop app, and it
starts Ares, checks that it came up and serves the models on one address.

### The server alone

**The release binary** for Linux x86_64 holds CUDA, HIP and Vulkan and picks one when it loads a model:

```sh
curl -LO https://github.com/prometheion/ares/releases/latest/download/ares-linux-x86_64.tar.gz
tar -xzf ares-linux-x86_64.tar.gz
ares-linux-x86_64/ares setup
ares-linux-x86_64/ares --models-preset ares.ini
```

Mixtures of experts need Linux 6.0 or newer. What else it needs of the machine, and its checksum,
are in the [quickstart](docs/user/quickstart.md#the-release-binary).

`ares setup` looks at the machine, asks for a model and a quant, fetches them and writes
`ares.ini`. The server then answers on `127.0.0.1:8000`, over the OpenAI and Anthropic APIs. The
first start with a model takes some minutes longer, because Ares measures once what is fastest on
your machine; the log says how far it is.

**For agents and long conversations, add `--cache <DIR>`:**

```sh
ares-linux-x86_64/ares --models-preset ares.ini --cache ~/.cache/ares-prompts
```

A conversation then goes on where it was after a restart, after another model took its place, or
when RAM ran short. Without it, Ares has to read the whole conversation again. The cost is space on
the drive (up to 32 GiB, or what `--cache-size` says) and writes that wear it
(`--cache-write-budget` limits those of a day).
[More on it](docs/user/options.md#prompt-cache-on-the-ssd).

**To build it yourself you need**

| | |
|---|---|
| Linux | with your GPU's driver: NVIDIA's, or a Vulkan 1.2 driver such as Mesa's for AMD. Intel and integrated GPUs are [tried on one device](docs/user/hardware.md#vulkan) |
| [Rust](https://rustup.rs) | `rustup`; the repository picks the version |
| CUDA toolkit 13 | for NVIDIA RTX 20, 30, 40 and 50 and GTX 16 cards; leave it out for any other GPU |
| `glslc` 2024 or newer | for the Vulkan shaders, from the Vulkan SDK or LunarG's `shaderc` |

**Linux only, by design.** Ares keeps most of the RAM it is given pinned for the GPU (the experts'
RAM tier, K and V beyond VRAM, staging). Windows limits pinned memory to about half of the RAM,
and NVIDIA documents pinned memory as limited under WSL 2
([CUDA on WSL](https://docs.nvidia.com/cuda/wsl-user-guide/index.html#known-limitations-for-linux-cuda-applications)).
So Ares supports neither: run it on Linux itself.

**Build, then set up and run as above**

```sh
git clone https://github.com/prometheion/ares.git && cd ares \
  && cargo build --release \
  && target/release/ares setup \
  && target/release/ares --models-preset ares.ini
```

<details>
<summary>No NVIDIA card, or an old <code>glslc</code></summary>

- **AMD or another GPU:** do not install a CUDA toolkit, not even a distribution's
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

## Documentation

- [How Ares works](docs/user/how-it-works.md), in plain words.
- [Models](docs/user/models.md), [hardware](docs/user/hardware.md),
  [options](docs/user/options.md), [the API](docs/user/api.md) and
  [every feature](docs/user/features.md).
- [Results](docs/user/results.md): every measurement, with its build and machine.
- [Changing Ares](docs/dev/README.md): the architecture, and the rules in [AGENTS.md](AGENTS.md).
- [What comes next](https://github.com/prometheion/ares/blob/docs/roadmap/ROADMAP.md).

## Licence

Apache License 2.0 ([LICENSE](LICENSE)). Ares builds on the engines before it; code it ports keeps
its own licence ([THIRD-PARTY-NOTICES](THIRD-PARTY-NOTICES)), and [the thanks](docs/thanks.md)
name what each gave.
