# The self-check

`ares --self-check` checks a machine instead of serving: what the machine is, whether the engine
computes right on it, and how fast it runs a few fixed scenarios. It writes a JSON file and a
short Markdown summary for a
[hardware report](https://github.com/prometheion/ares/issues/new?template=hardware-report.yml).

Ares sends nothing anywhere and fetches no model: what you post is up to you. The correctness
run uses a generated synthetic `qwen35` model ([The models](#the-models)).

Most hardware Ares will meet was never tested by its developers: other NVIDIA classes, AMD through
Vulkan, Intel's and integrated GPUs, which one device alone has tried
([hardware.md](hardware.md#vulkan)), little RAM, slow drives. A report says what runs on your
machine and how fast, in numbers that compare with other machines.

## Running it

```sh
ares --self-check quick --self-check-models ~/models
```

| Option | Meaning | Default |
| --- | --- | --- |
| `--self-check <quick\|full>` | Run the check. `quick` takes a few minutes. `full` adds contexts and prompts of 32k tokens and an agent turn after 16k tokens, and runs each scenario of up to 16k tokens three times. | |
| `--self-check-models <LIST>` | Directories and model files to find the models in, separated by commas. Directories are searched four levels deep, passing over hidden ones; the models directory is searched too. A `~` at the start of any item is your home directory (a shell expands only the first). | the current directory |
| `--self-check-out <FILE>` | The JSON file, a name ending in `.json`. The summary goes beside it with `.md`, and the log with `.log` unless `--log-file` names another (not the report or its summary). | `ares-self-check-<date>-<time>.json` |

| Rule | |
| --- | --- |
| Other options | only the facts of the machine: `--models-dir` ([options.md](options.md#a-model-by-name)), `--model-copy`, `--ram`, `--vram`, `--devices`, `--log-format`, `--log-file`. Every other option is refused, from the command line, the environment or a config file: the scenarios are fixed, so that two reports compare. |
| The check's own options | command line only |
| Output | its steps on standard error, the summary on standard output |
| Exit code | 0 when nothing failed, 1 when something did, 2 for a wrong option |

**A check that ends early** still leaves a report. The report and its summary are written first
when the OS, CPU and RAM are known (so a place that cannot be written fails at once), then before
each step. After a crash of a GPU driver or of the check, or when the system runs out of memory,
the report has `result` `"running"`, holds what was found, and names in `step` where it stopped.
Post that one too, with the `.log`: it says where the machine stops.

## The models

The check looks for these models in the places named and in the models directory. It tells them
apart by what their GGUF files say, not by their names. Where several files of one model are
there, it tries the files of this table first, in its order, then any other, the largest first;
the first that loads with the check's context is measured.

| Model | File to download | From |
| --- | --- | --- |
| Qwen3.8 27B | `Qwen3.8-27B-UD-Q4_K_S.gguf` (14.3 GiB); with less than about 20 GiB of VRAM `Qwen3.8-27B-UD-IQ2_XXS.gguf` (6.7 GiB) | [unsloth/Qwen3.8-27B-GGUF](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF) |
| Qwen3.8 Flash-Next | `Qwen3.8-Flash-Next-UD-IQ2_XS-00001-of-00003.gguf` and its two other parts (70 GiB), or `Qwen3.8-Flash-Next-UD-Q3_K_XL-00001-of-00004.gguf` and its other parts; its MTP block `MTP/mtp-Qwen3.8-Flash-Next-Q4_K_M.gguf` | [unsloth/Qwen3.8-Flash-Next-GGUF](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF) |
| Qwen4 35B-A3B | `Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf` and its other part (33.8 GiB), or `Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf` and its other part (21.8 GiB); every quant carries its MTP block | [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) |

- **A missing model** is skipped, and the check says how to get it: a model by name with the
  quant recommended here (`ares setup`, or `--model <name> --quant <quant>`; where no quant runs
  here it says why), the MTP block with the file and where it is.
- **The synthetic correctness model** is written when a device would run it: a small `qwen35`
  file from `ares_model::qwen35::synthetic` with the widths the device kernels take and unbiased
  weights, so its output depends on every block and on the prompt. It needs no download; the
  check removes it when the correctness run ends.
- **A file that does not fit** is named in the report with the reason the server gave.
- **Flash-Next's MTP block** is any file of architecture `qwen4exp-mtp` in the same places, and
  any file of `qwen4exp` that holds the block alone (`mtp-Qwen3.8-Flash-Next-Q4_K_M.gguf`, and the
  drafters Ares writes of it into `drafters/` of the models directory).
- **Little RAM** is no bar for Flash-Next: its experts are read from the drive while it runs, so
  it runs, slowly.

## What it does

| Step | What it checks |
| --- | --- |
| 1. The machine | the OS, CPU, RAM, every GPU through CUDA (AMD's through HIP) and through Vulkan, peer access |
| 2. The drive | how fast the largest model file in the first place named reads, and the recommended quants |
| 3. The kernels | every device of both backends against the CPU, without a model |
| 4. Correctness | the synthetic `qwen35` model on every device and placement against the CPU reference |
| 5. The scenarios | decode, prompt and agent turns on each model found |

<details>
<summary>Each step in detail</summary>

1. **The machine.** The OS and kernel; the CPU (model, cores, AVX2, AVX-VNNI, AVX-512, AVX-512
   VNNI); the RAM. For each GPU through CUDA: its name, class, compute capability, VRAM, PCIe link
   (now, which an idle card may have slowed, and at most), whether it drives a display and whether
   this build runs it; the NVIDIA driver; peer access between every pair of cards. Every Vulkan
   device with its vendor, driver (name and version), subgroup widths, f16 and f64 arithmetic,
   cooperative matrix shapes, integer dot products, and what of the engine cannot run on it and
   why.
   On a machine with an AMD GPU also HIP's version and its devices, with the fields of CUDA's.
   The check runs CUDA's devices or HIP's, since one process runs only one of them: CUDA's where
   there is one this build runs, else HIP's in a build with kernels for the card. `--devices ROCm0`
   asks for HIP, and then the scenarios run through it too; without it they run on the backend a
   server would choose, which is HIP for RDNA 4 and Vulkan for the other AMD cards
   ([hardware.md](hardware.md#amd-cards-through-hip)).
2. **The drive** of the first place named: its model and file system, and how fast the largest
   model file there reads past the page cache, in order by one reader in blocks of 8 MiB (1 GiB
   quick, 4 GiB full) and in reads of 1 MiB at random places from four threads (256 MiB, 1 GiB).
   For an NVMe drive, how worn it is from its SMART / health log (the share of its rated
   endurance used, what was written over its life, its spare blocks), when the check runs as
   root: Linux gives that log to root alone, and the summary says so otherwise.
   With `--model-copy <DIR>[,<DIR>]` the same of the drive of each place, and what all of them give at
   random places when they are read at once: whether their rates add up. A model file (`.gguf`) must
   lie there: the copies Ares makes itself have holes and are not read for this.
   The models of the check are loaded without the copies.
   From the machine and the drive it also says, for each model by name, which quant Ares
   recommends here and what every quant would mean ([models.md](models.md#models-by-name));
   nothing is fetched for it.
3. **The kernels.** On every device of CUDA and Vulkan, without a model: the activations
   quantized on the device must equal the CPU's bit for bit, and the decode kernel of every
   weight type the device has one for, on random weights, must give the CPU's product of the same
   numbers up to the rounding of f32 sums. This is the check a Vulkan device gets where no model
   runs. A device whose driver lacks what the kernels need is named with what it lacks. A device
   the server would not serve on (an integrated GPU beside a discrete one) is checked too, but
   kept apart in the summary ("Not used by the server") and left out of the verdict.
4. **Correctness.** The synthetic `qwen35` model is loaded on each CUDA device the build runs; on
   two or more devices
   also in a tensor split and a layer split; and on each Vulkan device the server would choose,
   as `--backend vulkan` loads it (a GPU that CUDA also runs gets both rows), and on all of them
   together in a layer split where there are two or more cards. The log beside the report says how
   the rows go between them (`link 0 -> 1`). Each writes 24
   tokens of a fixed prompt, greedy, with each token's probability. The CPU reference then reads
   the same tokens. Each token must be the reference's most probable one or at most 0.5 nats
   below it (a near tie), and its log-probability within 0.5 nats of the reference's. A broken
   driver or kernel shows here as a failure, not as a slow number.
   - A Vulkan device is skipped, with the reason, where the engine cannot use it or its kernels
     or sampler cannot run there.
   - An integrated GPU beside a discrete one is skipped as the server passes it over, also with
     `--devices`, which names CUDA devices.
   - A row names its devices: `vulkan [0] (AMD Radeon RX 9070 XT) single`.
   - Without a placement that passed, the result is `incomplete`, whatever the kernels gave: no
     model ran on the machine.
5. **The scenarios**, on each model found, loaded as `ares --model` loads it (the devices, split
   and drafters the server chooses), with one sequence and a fixed context: 16384 tokens in quick
   mode, 40960 in full mode.

</details>

| Scenario | Quick | Full | What is measured |
| --- | --- | --- | --- |
| Decode, with and without drafts | at 1k cells | at 1k and 32k cells | tokens per second after the first, of an essay of 128 (quick) or 256 tokens (full), greedy, each run on a subject of its own (so the drafter cannot replay an earlier reply); drafts proposed and accepted |
| Prefill | 2k, 8k tokens | 2k, 8k, 32k tokens | prompt tokens per second, outside the prompt cache |
| Agent turn | after 4k tokens | after 4k and 16k tokens | the second round of a conversation: the time to its first token from the prompt cache, and the same for a conversation the server has not seen |

- The texts are made up by the check, the same on every machine.
- The requests go to the server's own routes on a port of `127.0.0.1` that the system picks.
  Every number is what the replies' `timings` say, as a client sees them.
- A scenario with drafts is skipped for a model without a drafter (Flash-Next without its MTP
  block file).
- Flash-Next uses and keeps its usage profile of the experts as the server does
  ([options.md](options.md#prompt-cache-on-the-ssd)).
- The check keeps inside `--ram` and `--vram` as the server does; a card that drives a display
  keeps its reserve ([hardware.md](hardware.md#vram)).

## The summary

The `.md` file, also printed at the end, is what goes into the issue: the result, any problems,
where the models were looked for, a table of the machine, the recommended quants, one of the
GPUs, the kernels (a device the server would not serve on in a table of its own), the
correctness run, and per model its load and unload times, its VRAM and the median of each
scenario. A model that did not load says why, file by file.

## The JSON file

One object. `schema` is the version of its layout (now `1`); it changes when a field changes its
meaning or goes. Sizes are bytes, times seconds or milliseconds as named. A field the machine
does not tell is `null`.

<details>
<summary>Every field</summary>

| Field | Holds |
| --- | --- |
| `schema`, `kind` | `1`, `"ares-self-check"` |
| `mode` | `"quick"` or `"full"` |
| `started`, `seconds` | when the check began (UTC) and how long it took (until the file was written) |
| `result` | `"passed"` when nothing failed and at least one placement of the correctness run passed; `"failed"` when a kernel or correctness check failed or did not run to an answer, or a scenario failed (a model that does not load, as one too large for the machine, is not a failure: its `attempts` say why); `"incomplete"` when nothing failed but no model ran against the reference (no device the loader serves it on), so that only the machine and the kernels were checked; `"running"` in a file the check did not finish |
| `step` | the step the check was in when it wrote the file, as it printed it: in a finished report `null`, in a `"running"` one where it stopped |
| `problems` | what failed, a line each |
| `ares` | `info` (as `ares --version`), `version` (the version of a release, as its tag names it; `null` for any other build), `commit` |
| `settings` | `ram_bytes`, `vram`, `devices` as given; `places`; `models_dir` (searched too); the `context`, the tokens a decode writes (`generate`) and the `runs` of a scenario |
| `machine.os` | `name`, `kernel`, `arch` |
| `machine.cpu` | `model`, `cores` (physical), `threads`, `features` (`avx2`, `fma`, `f16c`, `avx_vnni`, `avx512f`, `avx512_vnni`) |
| `machine.ram` | `total_bytes`, `available_bytes` at the start, `limit_bytes` (`--ram`) |
| `machine.cuda` | `driver_api` (the CUDA version of the driver), `kernel_module` (the NVIDIA driver's version), `library` (`ARES_LIBCUDA`), `error`, `built_classes`; `devices[]`: `ordinal`, `name`, `compute_capability`, `class`, `runs`, `refused`, `vram_bytes`, `multiprocessors`, `memory_bus_bits`, `memory_clock_mhz`, `l2_cache_bytes`, `pci`, `pcie` (`speed`, `width`, `max_speed`, `max_width`), `display`, `others_bytes` (what other programs held); `links[]`: `from`, `to`, `peer_access`, `rank` |
| `machine.hip` | only on a machine with an AMD GPU: the fields of `machine.cuda` for HIP (`driver_api` is HIP's version, `compute_capability` the card's target, such as `gfx1201`, `multiprocessors` pairs of compute units), `integrated` where it is a GPU of the processor, and `visible_vram_bytes`, how much of the card's memory the processor reaches (all of it with a resizable BAR) |
| `machine.vulkan` | `error`; `devices[]`: `ordinal`, `name`, `vendor`, `device_id`, `kind`, `api_version`, `driver_version`, `driver_name`, `driver_info`, `vram_bytes`, `pci`, `cuda_ordinal` (the same GPU in CUDA), `hip_ordinal` (in HIP, where there is one), `subgroup_size`, `subgroup_range` (min and max a pipeline may require), `required_subgroup`, `shader_float16`, `shader_float64`, `cooperative_matrix` (the shapes), `integer_dot_product`, and why the engine cannot use the device (`unusable`) or its weight kernels, attention or sampler (`quantized_unsupported`, `attention_unsupported`, `sampler_unsupported`) |
| `copies`, `together` | the drives of the places `--model-copy` names, each as `drive`, and what all drives give at once at random places (`bytes_per_second` and the rest of a rate); `[]` and `null` without |
| `drive` | `path` (the directory, absolute), `device`, `model`, `rotational`, `filesystem`, `file` (the file read), `direct_io`, `sequential` and `random` (`bytes`, `block_bytes`, `threads`, `seconds`, `bytes_per_second`), `error`; `wear` of an NVMe drive (`used_percent` of its rated endurance, `spare_percent`, `spare_threshold_percent`, `written_bytes`, `read_bytes`, `power_on_hours`, `critical_warning`) or why it was not read (`wear_error`) |
| `models[]` | per model (`role`: `small`, `dense`, `flash-next`, `flash-next-drafter`, `qwen4`): `name`, `files[]` found in the order they are tried (`path`, `bytes`, `role`, `file_type` as llama.cpp numbers the weight types, `known`), `source` and `download` (of a model by name the first file of the quant recommended here, `null` where none is) |
| `passed_over` | files that were no model of the check, or could not be read |
| `recommendations[]` | per model by name: `model`, `title`, `quant` (the recommended one, `null` where none runs here), `why`, `quants[]` (`quant`, `download_bytes`, `fits`, `refused` (why this build does not load it at all), `context` and `bits` a weight for the 27B, `vram_share` and `ram_share` of the experts for Flash-Next and the 35B, `text`) |
| `kernels[]` | per device: `backend`, `device`, `name`, `status` (`passed`, `failed`, `error`, `skipped`), `reason`, `not_used` (why the server would not serve on the device; then no part of `result`), `activations_exact`, `types[]` (`type`, `tight`: the worst difference from the CPU's product of the same numbers, relative to the sum of magnitudes, bound 5e-5; `loose`: from the product with unquantized activations, relative to a sum's size, bound 0.03; both over the outputs that are numbers; `non_finite`: outputs that were NaN or infinite, any of which fails the type; `passed`) |
| `correctness[]` | `backend`, `devices`, `names` (the devices by name), `placement` (`single`, `tensor`, `layer`), `status` (`passed`, `failed`, `error`, `skipped`, and `running` for an answer the reference had not read yet when the check stopped), `reason`, `load_seconds`, `judged` (`tokens`, `agree`, `near_ties`, `worst_gap` and `worst_difference` in nats, `failure`) |
| `benchmarks[]` | per model: `role`, `name`, `file`, `drafter_file`, `attempts` (files that did not load, with why), `skipped`, `load_seconds`, `unload_seconds`, `vram[]` (`ordinal`, `bytes` the process held once loaded), `drafts_exact[]` (`size`, `same_tokens`: the reply with drafts was the reply without), `scenarios[]` |
| `scenarios[]` | `kind` (`decode`, `prefill`, `agent-turn`), `size` (tokens), `drafts`, `skipped`, `error`, `runs[]` and, for an agent turn, `cold[]`: each `prompt_tokens` (computed), `cached_tokens`, `prompt_ms` (to the first token), `prompt_per_second`, `generated_tokens`, `generated_ms`, `tokens_per_second`, `drafts_proposed`, `drafts_accepted`, `token_hash`, `wall_ms` (as the client timed it) |

</details>
