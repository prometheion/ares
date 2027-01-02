# Quickstart

From the release binary or the source to a first answer. Ares serves GGUF models on one or a few
GPUs under Linux, over the OpenAI and Anthropic APIs. NVIDIA cards of the tested classes run
through CUDA, AMD's RDNA 4 through HIP, every other GPU through Vulkan ([hardware.md](hardware.md)).

## The release binary

One binary for Linux on x86_64, from the
[latest release](https://github.com/prometheion/ares/releases/latest):

```sh
curl -LO https://github.com/prometheion/ares/releases/latest/download/ares-linux-x86_64.tar.gz
curl -LO https://github.com/prometheion/ares/releases/latest/download/SHA256SUMS
sha256sum -c SHA256SUMS
tar -xzf ares-linux-x86_64.tar.gz
ares-linux-x86_64/ares --version
```

| Item | Needed for |
| --- | --- |
| Linux on x86_64 with glibc 2.28 or newer (RHEL 8, Debian 10, Ubuntu 20.04 and newer) | running |
| Linux 6.0 or newer with io_uring on (`uname -r`; `sysctl kernel.io_uring_disabled` says 0, or that there is no such key), such as Ubuntu 24.04 or Debian 12 | mixtures of experts: Flash-Next, Qwen4 35B-A3B, Mistral 5 Nano |
| For CUDA: the NVIDIA driver of the 580 series or newer (CUDA 13), and an RTX 30, 40 or 50 card; RTX 20 and GTX 16 (Turing) run too, but are [not checked on such a card](hardware.md#gpus) | NVIDIA cards |
| For HIP: ROCm 7 or newer (`libamdhip64.so.7`) and an RX 9000 card (RDNA 4), which is much faster this way with several requests at once ([hardware.md](hardware.md#amd-cards-through-hip)) | AMD cards, optional |
| Otherwise a Vulkan 1.2 driver and the Vulkan loader (Ubuntu: `sudo apt install libvulkan1 mesa-vulkan-drivers`) | AMD cards; Intel and integrated GPUs are [tried on one device](hardware.md#vulkan) |

The binary picks the backend when it loads a model: CUDA where the NVIDIA driver is there and new
enough, HIP where ROCm is there and every card is of RDNA 4, Vulkan otherwise, and the log says which and why. An NVIDIA driver older than CUDA 13
runs the card through Vulkan, with a warning ([hardware.md](hardware.md#cuda-hip-or-vulkan)).

The rest of this page writes `ares` for the binary: `ares-linux-x86_64/ares` here, or
`target/release/ares` for a build from the source.

## Build from the source

### What you need

| Item | Needed for |
| --- | --- |
| Linux, with the GPU's driver: NVIDIA's for CUDA, else a Vulkan 1.2 driver such as Mesa's RADV; for mixtures of experts, Linux 6.0 or newer with io_uring on ([above](#the-release-binary)) | running |
| For CUDA, an RTX 30, 40 or 50 card (Turing, RTX 20 and GTX 16, is [not checked](hardware.md#gpus)); any other GPU runs through Vulkan, which is slower for several agents or long prompts on a card CUDA or HIP runs ([hardware.md](hardware.md#vulkan)) | running |
| Rust through `rustup`; `rust-toolchain.toml` picks the compiler | building |
| CUDA toolkit 13.0 or newer, for `nvcc` | building for NVIDIA cards only |
| `glslc` 2024 or newer, from the Vulkan SDK or LunarG's `shaderc` | building the Vulkan shaders |

<details>
<summary>No NVIDIA card of the tested classes, or an old <code>glslc</code></summary>

**Without such a card** (an AMD GPU; Intel and integrated GPUs are
[tried on one device](hardware.md#vulkan)) build with no CUDA toolkit: no `nvcc` on `PATH`,
and none of `NVCC`, `CUDA_PATH`, `CUDA_HOME` or `ARES_CUDA_ARCHS` set. The build then warns that
`ares-cuda` has no kernels, and the server runs every GPU through Vulkan. Do not install a
distribution's `nvidia-cuda-toolkit`: the build would find its `nvcc` (often CUDA 12) and try to
build the CUDA kernels.

**Ubuntu 24.04** ships `shaderc` 2023.8, which does not know `GL_EXT_integer_dot_product` and
fails on the `mmvq` shaders. LunarG's package (2025.2 was used) replaces the distribution's
`glslc`, which owns the same path:

```sh
sudo curl -sS -o /etc/apt/trusted.gpg.d/lunarg.asc https://packages.lunarg.com/lunarg-signing-key-pub.asc
sudo curl -sS -o /etc/apt/sources.list.d/lunarg-vulkan-noble.list https://packages.lunarg.com/vulkan/lunarg-vulkan-noble.list
sudo apt update && sudo apt remove glslc && sudo apt install shaderc
```

</details>

### Build

```sh
cargo build --release
```

The binary is `target/release/ares`. The release build uses fat link-time optimization and takes
a while.

| Build variable | Meaning | Default |
| --- | --- | --- |
| `ARES_CUDA_ARCHS` | Compute capabilities to build machine code for, such as `89` for one RTX 40 card. A class that is not tested builds with a warning; a class below Turing (7.5), or one the installed `nvcc` does not list, is an error. | the tested classes and Turing, `75,86,89,120` |
| `ROCM_PATH`, `HIPCXX` | Where ROCm is, or its `clang++`: a build that finds it also has kernels for AMD cards through HIP, which RDNA 4 then takes by itself ([hardware.md](hardware.md#amd-cards-through-hip)). | `/opt/rocm` |
| `NVCC` | The CUDA compiler. | `$CUDA_PATH/bin/nvcc`, `$CUDA_HOME/bin/nvcc`, `nvcc` on `PATH`, `/opt/cuda/bin/nvcc`, `/usr/local/cuda/bin/nvcc` |
| `GLSLC` | The shader compiler. | `glslc` on `PATH`, `$VULKAN_SDK/bin/glslc`, `/usr/bin/glslc`, `/usr/local/bin/glslc` |
| `ARES_BUILD_COMMIT` | The commit `ares --version` names when the source is neither a git checkout nor an archive git wrote (a copy without `.git`). An archive git wrote, such as a release's source archive on GitHub, names its commit and release itself. | git's commit in a checkout or an archive, else `unknown` |
| `SOURCE_DATE_EPOCH` | The build date `ares --version` names, in seconds since 1970, for a build that comes out the same twice. | the day of the build |

## Set it up

```sh
ares setup
ares --models-preset ares.ini
```

`ares setup` asks for the model and the quant, whether to go on, and where to write the preset; Enter
takes the default each time. What it does:

1. It says what the machine has and asks for the model ([models.md](models.md#models-by-name)).
2. It asks for the quant. Each choice shows its download and what it would be here: the devices
   and the context, or the share of the experts in VRAM and RAM. The recommended quant is the
   default.
3. It fetches the files from Hugging Face, checked by sha256, into `~/.local/share/ares/models`
   or `--models-dir`. A line shows the quant and the part being fetched
   (`UD-IQ3_XXS, file 3 of 4`), and the drafter has a line of its own.
4. It loads the model once to see that it runs. This first load writes the model's drafters in four
   and in two bits and measures which of them draft ([models.md](models.md#what-drafts-by-default)),
   for at most 8 minutes.
5. It writes `ares.ini`, or `ares-2.ini` where that exists. It never changes an existing file.

| Detail | |
| --- | --- |
| Options it takes | only `--models-dir`, `--devices`, `--ram`, `--vram`, `--log-format` and `--log-file` |
| The engine's log | `ares-setup.log` |
| A second SSD | add `model-copy = <a directory on it>` to the model's section of the preset, for a mixture that reads experts from the drive ([hardware.md](hardware.md#a-model-on-several-drives)) |
| A terminal | needed (`ssh -t`, `docker run -it`; in Docker add `--gpus all` for NVIDIA cards, and `--security-opt seccomp=unconfined` for mixtures of experts, since Docker's default blocks io_uring); a script writes the preset itself ([options.md](options.md#the-preset-file)) |
| Ctrl-C during the download | keeps what came; the next `ares setup` offers to go on with it |

## Agents and long conversations: `--cache`

Add `--cache <DIR>` when agents or long conversations use the server:

```sh
ares --models-preset ares.ini --cache ~/.cache/ares-prompts
```

Or put it into the preset, as a full path: `cache = /home/me/.cache/ares-prompts` under `[*]`.

| | With `--cache` | Without |
| --- | --- | --- |
| After a clean stop and a new start, or when another model took the model's place | a conversation goes on where it was | it is read again from its start |
| When RAM runs short | what gives way to other work is kept on the drive | what gives way is lost and read again |
| Space on the drive | at most `--cache-size`, 32 GiB if you name none | none |
| Wear of the drive | it writes what leaves RAM; `--cache-write-budget` limits a day's writes | none |
| Stopping the server or unloading a model | takes longer, two minutes at most for each model: the cache is written. Where `--ram` has room for what only the GPUs hold, they are free first | |

While a conversation stays in VRAM or RAM, its next turn starts from there either way.
[options.md](options.md#prompt-cache-on-the-ssd) has the details.

## Run a model

By name: Ares recommends a quant for the machine, fetches it from unsloth's repository on
Hugging Face (6 to 51 GiB for the 27B, checked by sha256) and serves it. The next start finds it
in the models directory.

```sh
ares --model qwen3.8-27b
```

[options.md](options.md#a-model-by-name) says what is fetched and how,
[models.md](models.md#models-by-name) how the quant is chosen.

A file of your own, with everything else left to the server:

```sh
ares --model ~/models/Qwen3.8-27B-UD-Q4_K_S.gguf
```

The server picks the devices, the split and the context from what the GPUs report, and the log
says what it chose. It answers on `127.0.0.1:8000` once the model is loaded. A model that fails to
load ends the start.

The first start with a model and its settings takes some minutes, up to about ten, because Ares
measures once which drafter is fastest on your machine; the log says so at its beginning, says how
far it is, and ends with `READY`, and later starts take the usual time
([models.md](models.md#what-drafts-by-default)).

Flash-Next from a split file (name any part), with its MTP block (fetched), 40 GiB of RAM for the
experts and the prompt cache, and the prompt cache on the SSD:

```sh
ares --model ~/models/Qwen3.8-Flash-Next-UD-Q3_K_XL-00001-of-00004.gguf \
  --drafters mtp --ram 40G --cache ~/.cache/ares-prompts
```

[models.md](models.md) has the measured setups.

## A first request

A model's id is its file name without `.gguf`: `Qwen3.8-27B-UD-Q4_K_S` above, and
`Qwen3.8-Flash-Next-UD-Q3_K_XL-00001-of-00004` for the split file. With the preset of `ares setup`
the id is the section's name, such as `qwen3.8-27b`. Every request names its model; `GET /v1/models`
lists the ids.

```sh
curl http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "Qwen3.8-27B-UD-Q4_K_S",
  "messages": [{"role": "user", "content": "Hello"}]
}'
```

The reasoning comes back in `message.reasoning_content`, the answer in `message.content`. Add
`"stream": true` for Server-Sent Events. Without sampling fields the reply takes the server's
options, then the model file's `general.sampling.*` defaults, else the engine's own; `"temperature":
0` is greedy.

## Claude Code

Point Claude Code at the Messages API, and give every model name it uses the id of a model:

```sh
export ANTHROPIC_BASE_URL=http://127.0.0.1:8000 ANTHROPIC_API_KEY=unused
export ANTHROPIC_DEFAULT_OPUS_MODEL=Qwen3.8-27B-UD-Q4_K_S \
  ANTHROPIC_DEFAULT_SONNET_MODEL=Qwen3.8-27B-UD-Q4_K_S \
  ANTHROPIC_DEFAULT_HAIKU_MODEL=Qwen3.8-27B-UD-Q4_K_S
export API_TIMEOUT_MS=1800000  # a first prompt of 16k tokens can take minutes on Flash-Next
claude --model Qwen3.8-27B-UD-Q4_K_S
```

Claude Code's conversations are long: start the server with
[`--cache`](#agents-and-long-conversations---cache). A preset file gives a model a short id and
aliases. With `--api-key`, set `ANTHROPIC_API_KEY` to one of the keys.

## Logs and metrics

| What | Where |
| --- | --- |
| The log | standard error, in a short form for people: what the start came to in about 15 lines, one line for each request when it is done, warnings and errors |
| The full log | `--log-file <FILE>` appends every detail to a file beside the short form: attach that file when you report a problem. `RUST_LOG=info` (or `debug`) writes it to standard error instead, `--log-format json` as one JSON object a line |
| At start | the model, the devices, the context, what each device holds, where the experts are, the speed and the address; in the full log also why, and per device whether its tensor cores are capped and which kernel path each weight type measured fastest |
| Per request | one line (below); in the full log lines laid out as llama.cpp's server writes its timings |
| Errors | every refusal and failure a client gets, with its route, status, code and message: a warning, a 500 an error |

<details>
<summary>The line of a request</summary>

```text
14:02:11  #7    done      read    1964 +   1669 cached    177 tok/s | wrote    412   47.3 tok/s | first token 11 s | drafts 71 % right | stop
```

`#7` is the seventh request since the server started. The engine read 1964 tokens of its prompt and
took 1669 from the prompt cache, then wrote 412. `drafts` is the share of the drafter's guesses that
were right, and the end says why the reply ended.

- A request that waits for its turn for more than 2 s has a line that says so.
- A prompt that is read for more than 5 s has a line every 5 s with the time that is left; of several
  such prompts the one that began first.
- Where the engine reports nothing for 10 s these lines say `no progress for ...`.
- While replies are written, one line every 10 s says how many requests write, read and wait, and
  the tokens a second of all together.

</details>

<details>
<summary>The lines of a request in the full log</summary>

- **Taken:** the API, the model and the parameters it gives; `number` is the `#7` of the short form.
- **Started in the engine:** the prompt, what the cache gave, the wait.
- **A long prompt's progress:** from 3 s on, every tenth or every 10 s.
- **A long reply's speed:** `n_gen`, `tg` since its first token and `tg_3s` over the last 3 s,
  every 3 s from its 100th token.
- **The end:** the reason, `prompt eval time` (over the rows the engine ran for the prompt, the
  cached tokens named apart), `eval time`, `total time` and `draft acceptance` (accepted of
  proposed, mean length and mean chain).
- **Drafter statistics:** at `RUST_LOG=ares_server=trace` one `spec statistics` line for each
  source of drafts the request used (`ngram`, `mtp`, `dflash`): its windows, the mean length, and
  the drafts tested and accepted at each position, as llama.cpp prints them. The same as fields
  at `RUST_LOG=ares_server=debug`.
- **The text:** the prompt and the reply only with `--log-text`.

</details>

`GET /metrics` returns the counters of the loaded model in the Prometheus text format
(`?model=<id>` when the server has several models). Useful ones:

| Metric | Meaning |
| --- | --- |
| `ares_time_to_first_token_seconds`, `ares_time_per_output_token_seconds`, `ares_request_queue_seconds` | histograms: time to the first token, per token after it, and in the line |
| `ares_prompt_tokens_total`, `ares_generated_tokens_total` | prompt tokens computed, tokens generated |
| `ares_thinking_tokens_total` | the generated tokens that were thinking, counted over the replies that ended |
| `ares_unread_tool_calls_total` | the tool calls the model wrote that could not be read as calls and stayed text |
| `ares_requests_waiting`, `ares_sequences` | requests in line for a sequence, and sequences running; `/metrics` answers while a long prompt's step runs |
| `ares_cached_cells_total`, `ares_prefix_hits_total` | prompt tokens taken from the prompt cache, and how often |
| `ares_drafts_proposed_total`, `ares_drafts_accepted_total` | draft tokens tried and accepted |
| `ares_expert_hits_total`, `ares_expert_misses_ram_total`, `ares_expert_misses_disk_total` | mixtures: picked experts found in VRAM, in RAM, only on the SSD |

## Check the machine

`ares --self-check quick --self-check-models ~/models` says what the machine is, checks the
engine on every GPU against its CPU reference, and times a few fixed scenarios on the models it
finds. Its report is made to post as a [hardware report](self-check.md).

Next: [options.md](options.md), [models.md](models.md), [hardware.md](hardware.md),
[api.md](api.md) and [features.md](features.md).
