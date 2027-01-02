# Options

`ares --help` prints the same list. There are three ways to start the server, and
one to check the machine instead:

```sh
ares --model <PATH or NAME> [OPTIONS]  # one model
ares --models-preset <FILE> [OPTIONS]  # several models from a preset file
ares --config <FILE> [OPTIONS]         # options from a file (which names the model)
ares --self-check <quick|full> [...]   # check the machine instead (see self-check.md)
```

How an option is written:

| Form | Example | Note |
| --- | --- | --- |
| `--name value` | `--context 32768` | the value may begin with a dash |
| `--name=value` | `--context=32768` | only for names with two dashes |
| short spelling | `-b 2048`, `-ub 512`, `-rea off` | the short names of llama-server, where Ares has them |
| switch | `--log-text`, `--no-reasoning-preserve` | takes no value |
| size | `16G`, `512M`, `1.5G` | binary units `K`, `M`, `G`, `T`, upper or lower case, `B` or `iB` after them allowed; a number alone is bytes |

An option given twice is an error, except `--chat-var`, `--lora`, `--lora-scaled` and `--model-copy`. An
unknown name is refused; for the names of llama-server that Ares has under another name, or
has no need of, the error names the option of Ares that does the job (`-c` is `--context`,
`-ts` is `--shares`) or says why there is none (`-ngl`: all of a model is on the devices).

Every option is also an environment variable and a key of the config file (see
[below](#the-environment)). *Server* options hold for the whole server and never
stand in a section of a preset file; all other options are options of a model.

## General

| Option | Meaning | Default |
| --- | --- | --- |
| `--config <FILE>` | A file of options, one on each line (see [The config file](#the-config-file)). Command line only. | `ARES_CONFIG`, else none |
| `-h`, `--help` | Print the help and exit. | |
| `-V`, `--version` | Print what the binary is and exit: `ares v0.1.0 (<commit>, <date of the build>)` for a release, `ares <commit> (<date of the build>)` for any other build. The log's first line and `build_info` of `/props` say the same. | |
| `--help-json` | Print every option as JSON and exit, for a program that supervises Ares: `ares` (what the build is, as `--version` says it), `architectures` (the `general.architecture` names of the models this build loads as a main model, as strings in a stable order; drafter files are not among them) and `options`, in the order of the help, each with `flag`, `short`, `off` (the spelling that switches a switch off), `key` (the name in a file) and `env` (the variable), `kind` (`switch`, `number`, `size`, `list`, `choice`, `path` or `text`), `value` (how the help names it), `choices`, `default` (as the help states it, often a sentence), `scope`, `repeats`, `group` and `help`. `scope` is `command` (the command line alone), `server` (the command line, the environment and the configuration file) or `model` (also a section of a preset file). `preset_keys` lists the three keys only a preset file has (`aliases`, `load-on-startup`, `idle-unload`: `key`, `kind`, `default`, `help`). A renamed option is a removal and an addition: the format has no former names. | |
| `--check-preset <FILE>` | Check a preset file and exit, loading nothing and touching no device, so it can run while another Ares serves. It reads the file as a start does (an unknown key, a bad value, options that do not go together, a missing model file, a taken id) and then opens each model file's metadata: its architecture and keys are known, and its drafters, projector, draft vocabulary, n-gram table, LoRA adapters and chat template are there and fit it. It exits 0 and prints `<file>: ok, N models`, or exits 1 and prints a line for every problem on standard error: the file and line of one in the file, `<file>: [<section>]: ...` of one in a model's file. It takes the options a start on the file would get (`--ram`, `--context`, ...); `--models-preset` and `--model` are refused beside it. A model by name that is not downloaded yet is fetched by the load and is not checked here, the numbers of `--devices` are not checked (they need the driver), and the memory the models need is the load's to find. | |
| `--list-devices` | Print the devices of the machine and exit, one line each: the name `--devices` takes (`CUDA0`, `ROCm0` for an AMD card through HIP, `Vulkan1`, as llama.cpp names devices), the backend, the GPU, its memory (and what is free, on NVIDIA and AMD cards), whether the memory is its own or the system's (unified, an integrated GPU) and the displays it drives. A Vulkan device llama.cpp leaves out (no discrete or integrated GPU, no 16-bit storage, or a GPU another driver lists too) has no name: the line says why and the loader's number `--devices` takes for it. A backend whose driver fails or reports no device says so. | |
| `--model <PATH or NAME>` | The GGUF model file to serve (any part of a split model), or a model by name: `qwen4-35b-a3b`, `qwen3.8-27b`, `qwen3.8-flash-next`, `muse-glimmer` or `mistral-5-nano`, in any case of letters (see [A model by name](#a-model-by-name)). A file of such a name is `./qwen3.8-27b`. Not with `--models-preset`. | none: `--model` or `--models-preset` is needed |
| `--quant <NAME>` | The quant of a model by name, any that unsloth has of it, in any case of letters (`UD-Q4_K_XL`). With a file it is an error: the file is the quant. | the one Ares recommends for the machine, chosen once and kept |
| `--models-dir <DIR>` | Where models by name and drafters are kept. | `$XDG_DATA_HOME/ares/models` (an absolute path only), else `~/.local/share/ares/models`; when both are unset the option is needed |
| `--models-preset <FILE>` | Server option. Serve several models from a preset file (see [The preset file](#the-preset-file)). | none |
| `--host <ADDR>` | Server option. Address to listen on. | `127.0.0.1` |
| `--port <PORT>` | Server option. Port to listen on; `0` picks a free one. | `8000` |
| `--timeout <SECONDS>` | Server option. How long a client may take to send a request, and to take what one write of an answer sent; then the connection is closed and its request ended. A reply the engine takes long for is never cut. At least 1. | `600` |

### A model by name

`--model qwen3.8-27b` (or `model = qwen3.8-27b` in a section of a preset file) serves unsloth's
GGUF files of the model. Files that are not in the models directory are fetched first:

- **From where.** The unsloth repositories of the five models by name on Hugging Face
  (`unsloth/Qwen3.8-27B-GGUF`, `unsloth/Qwen3.8-Flash-Next-GGUF`, `unsloth/Qwen4-35B-A3B-GGUF`,
  `unsloth/Muse-Glimmer-1.5-30B-GGUF` and `unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF`), at the
  revision this version of Ares names, over TLS with the certificate verified. Each file must
  have the size and the sha256 of Ares's table before it gets its name; a download with another one
  is deleted after a second try. The requests carry a generic user agent and nothing else: no token,
  no name, no version. These files and the model's official drafters
  ([models.md](models.md#what-is-fetched)) are all that is ever fetched by itself, and nothing is sent.
- **Which quant.** `--quant`, or else the one Ares recommends: the planner of the loader is asked
  about every quant, and the log says why this one. [models.md](models.md#models-by-name) has the rule.
  The choice is kept (`recommended` beside the files), so a later start fetches nothing new; delete that
  file to have it chosen again.
- **How it goes.** The log says what is fetched, from where, how large, where it goes and the model's
  licence, then a line every 10 seconds. With `ares --model` the server answers when the model is
  there; in a preset file the other models are served meanwhile, and a request for this one waits. The
  free space is checked first: too little is refused with the numbers.
- **Interrupted.** Once a byte is there, an outage is waited out (table below). A stop, giving up,
  a kill or a loss of power keeps what came in a `.part` file, and the same command goes on from
  there: `continuing at 7.20 GiB of 13.4 GiB`. A file of a split model that is done is never fetched
  again. A file that arrives with a wrong sha256 is fetched once more from the start by itself.

  | Interruption | Rule |
  | --- | --- |
  | retry | after 1 s, slowing to every 60 s |
  | give up | after 30 minutes without a new byte |
  | kept after a kill or a loss of power | the `.part` file minus its last 256 MiB or 30 s, which may not have reached the drive |

  <details><summary>Drafters</summary>

  A drafter waits out an outage only once a byte of it came since the start. A part of it from an
  earlier start alone does not hold the model back when the network is gone. A drafter that
  `--drafters` does not name is tried once per start of the server, and for 5 minutes at the most
  ([models.md](models.md#the-first-load-with-a-drafter)).

  </details>

- **Without the network** (and nothing there yet) the load fails within seconds and names the file and
  where to place it by hand. A file placed there is checked once (its bytes are read) and then used
  like a fetched one; one that is not the table's file is refused and left alone.
- **Afterwards** it is a normal file: the next load reads none of it to check it, and makes no request.

```sh
ares --model qwen3.8-27b                        # the recommended quant
ares --model qwen3.8-flash-next --quant UD-IQ2_XS --ram 24G
```

A system that inspects TLS with a certificate of its own cannot be fetched through, and neither can
an HTTP proxy (its variables are not read): place the files by hand there.

## Who may use the server

All four are server options.

| Option | Meaning | Default |
| --- | --- | --- |
| `--api-key <KEYS>` | Keys a request must carry one of, separated by commas, as `Authorization: Bearer <key>` or `x-api-key: <key>`; a key holds no white space. `/health` stays open. | none: no key is asked for |
| `--api-key-file <FILE>` | More keys, one on each line; lines that begin with `#` are comments, and a line with a space is an error. A file without a key is an error when `--api-key` names none either. | none |
| `--allowed-hosts <LIST>` | Names in a request's `Host` header that the server answers to besides its local ones (`localhost`, addresses), separated by commas, or `*` for any. Names given here are checked on every address and with keys too, and with keys they turn the check of pages (`--cors-origins`) on as well. | the local names only, when the server listens on a loopback address without keys; else any name |
| `--cors-origins <LIST>` | Origins whose web pages may call the server from a browser and read its answers, such as `https://chat.example.org`, separated by commas, or `*` for any. Without keys, a request from a page of another site is refused unless the page is of this machine (`localhost`, a loopback address), of the server's own name or of an `--allowed-hosts` name; with keys pages are checked only when `--allowed-hosts` names hosts. | none |

## Where the model goes

What is left out is decided from the devices and the model, and the log says how.

| Option | Meaning | Default |
| --- | --- | --- |
| `--devices <LIST>` | Devices to use and their order: by name across backends as llama.cpp names them (`CUDA0,CUDA1`, `ROCm0`, `Vulkan0`; `--list-devices` lists them), which also chooses the backend, or by the driver's number on the load's backend (`0,1`). `CUDAn` is CUDA's device `n`, `ROCmN` HIP's device `N`. `VulkanN` is the device at place `N` of llama.cpp's Vulkan list: the discrete and integrated GPUs with 16-bit storage, one device per GPU (where two drivers expose one GPU, the one llama.cpp prefers, such as RADV over AMDVLK), in the loader's order; a number is the loader's own index, which counts every Vulkan device. One list names devices of one backend, and either names or numbers. The first is the main device: a model on one device of several goes there, and with `--split tensor` a mixture's mixer (the streams, the attention, the head) is the first device named; a split by layers follows the order ([hardware.md](hardware.md#the-roles-of-the-cards)). A CUDA or HIP device of a class this build does not run is skipped. | all devices the driver reports (on Vulkan without the second driver of a GPU, as llama.cpp), the fastest first by a copy rate measured at load (a tie within 5 % keeps the driver's order; `--shares` keeps the driver's order); the log says the order and why |
| `--backend <NAME>` | `cuda`: the devices run through CUDA (the GPU classes it was tested on, [hardware.md](hardware.md)). `hip`: AMD's cards run through ROCm's HIP, in a build with kernels for them; RDNA 3 and RDNA 2 are for testers ([hardware.md](hardware.md#amd-cards-through-hip)). `vulkan`: the devices run through the Vulkan backend: one device, or a split by layers over several (a mixture on AMD's drivers stays on one card) ([hardware.md](hardware.md#vulkan)). The log says which backend runs each device. Devices named by name in `--devices` choose the backend, and a `--backend` that names another one is refused. One server runs `cuda` or `hip`, not both, each beside `vulkan`. | `cuda` where the CUDA driver reports a device of a class this build runs; else `hip` where every card is an RDNA 4 card and the build has kernels for it; else `vulkan`; a CUDA driver that fails refuses the load ([hardware.md](hardware.md#gpus)) |
| `--split <KIND>` | `single`: one device holds the model (of several devices, the 27B takes the first that holds it, Flash-Next, Qwen4 35B-A3B and Mistral 5 Nano the main device, the first of the order; `--devices` may not name several). `tensor`: every device holds a slice of every block (Flash-Next and Qwen4 35B-A3B: the first device holds the streams and the attention, the others shares of the recurrent heads and of the experts); refused by name for Mistral 5 Nano, whose experts are narrower than the model. `layer`: every device holds a range of blocks; Flash-Next, Qwen4 35B-A3B and Mistral 5 Nano on two or more devices time a few ranges at load and keep the fastest, unless `--shares` names them (below). | `single` on one device. 27B: `single` when one device holds the model with the context `--context` names, or without it 8192 tokens (the model's own, if less); else `tensor` (on Vulkan devices `layer`; `tensor` is refused there). Flash-Next and Qwen4 35B-A3B: `tensor` on two CUDA devices that can write each other's memory (peer access), else `layer` (`--split tensor` without peer access exchanges through page-locked host memory); on three or more devices `layer` (`--split tensor` puts them on every layer, each pair exchanging by its own route). Mistral 5 Nano: `layer` on two or more devices (`tensor` is refused there). On HIP Flash-Next, Qwen4 35B-A3B and Mistral 5 Nano take `layer` on several devices (`tensor` is refused there). On Vulkan Flash-Next, Qwen4 35B-A3B and Mistral 5 Nano take `layer` over several NVIDIA devices, and one card on AMD's drivers (`tensor` is refused there). On two or more devices the first start compares those ways with the main card alone and keeps the fastest for these settings ([hardware.md](hardware.md#one-card-or-two)) |
| `--shares <LIST>` | Each device's share of the weights under a split, such as `0.625,0.375`, in the order of the devices: the order `--devices` names, or without it the driver's order (the order `--list-devices` prints), which `--shares` then keeps instead of the measured one. Refused for Flash-Next, Qwen4 35B-A3B and Mistral 5 Nano unless `--split layer` is named, where it gives each device that share of the layers. | in proportion to each device's copy rate measured at load (the memory bandwidth each device reports where one is not measured; `ares setup`'s estimate measures it the same way), lowered where a device's memory is too small for its share. A split by layers of Flash-Next, Qwen4 35B-A3B or Mistral 5 Nano over two or more devices: the load times a step of the model's rows on an even split and on three that give the devices first in the order more of the layers, each device less than the one before it (with two devices the first takes 65, 80 or 90 %), and keeps the fastest that fits; the first load pays 10 to 15 s for it, later loads of the same model on the same cards with the same binary read it from the directory of the usage profiles (`--cache`, else `~/.cache/ares`), and the log says which split was kept. Where none fits, the split that gives every device the largest share of its layers' expert slots; `ares setup`'s estimate takes that one too |

## Sequence state

| Option | Meaning | Default |
| --- | --- | --- |
| `--context <TOKENS>` | Tokens of sequence state for all sequences together. One request holds at most this or the model's own context; only `--max-request-context` lets it hold more than the model's own, with YaRN ([models.md](models.md#past-the-trained-context)). With more than the model's own named and no `--max-request-context`, the load's log says so. Where K and V lie follows the model's attention, read from its file: full attention (Qwen3.8-27B) holds a named context in VRAM, and the load fails if the devices cannot hold it; attention with an indexer (Flash-Next, Qwen4-35B-A3B, a dense Qwen4) keeps the indexer's keys in VRAM and the K and V in page-locked RAM inside `--ram`, but for the first pages, which take the VRAM the weights leave (a mixture weighs them against its expert slots): the load fails if the keys do not fit beside the fewest expert slots (a dense Qwen4: beside the weights), or if `--ram` cannot hold the K and V at all, and warns, saying what is left for the tier of experts and the prompt cache, when they take more than the default would give them. | the smaller of the model's default context (262144 for Qwen4 35B-A3B and Muse Glimmer 1.5 30B; the model's own for the others), its own context and what memory holds; with `--parallel N` named, the default grows to N times 65536 tokens where that is more (Muse Glimmer is 524288 with `--parallel 8`). Full attention: as much of it as the free VRAM holds, rounded down to a multiple of 1024. With an indexer: as much of it as its keys hold in half of the VRAM above the fewest expert slots and its K and V in what the tier of experts leaves of `--ram` (without `--ram`, of what the machine has available), at least half of it; the load fails if that is fewer than 8192 tokens (a named `--context` may be smaller), and its log says which bound it was |
| `--parallel <N>` | Sequences that run at once. Each takes VRAM for its recurrent state and, without `--cache`, a checkpoint place in RAM ([hardware.md](hardware.md#ram)); further requests wait. At least 1; a mixture (Flash-Next, Qwen4 35B-A3B) at most 8. A mixture reads long prompts that wait at the same time one after the other, each layer by layer, not side by side; the widest steps of a very long one take turns with shorter prompts. A prompt of one piece (at most `--ubatch-size` rows, halved until a step of them takes at most 0.65 seconds) is answered between the first's micro-batches, and one of a better `priority` is read in pieces beside it (see [features.md](features.md)). | `4` |
| `--kv <FORMAT>` | Storage format of K and V: `f16`, `q8`, `q7`, `q6`, `q5` or `q4`, or two names `K,V` such as `q8,f16`. See [models.md](models.md). | `q8` |

## Device memory

| Option | Meaning | Default |
| --- | --- | --- |
| `--vram <SIZE>` | Server option. The most VRAM the engine may hold on a device, all loaded models together and everything the driver counts for the process there (its context and the kernels' code too, what `nvidia-smi` shows; on Vulkan devices of other vendors what the kernel and the driver count, [hardware.md](hardware.md#a-cap-on-vulkan)): one size for every device it uses (`10G`), or a size for each device by the driver's number (`0:10G,1:11G`, on Vulkan the loader's, as `--devices` takes it; a device not named has no cap). Every plan keeps under it: weights, K and V, the expert slots of a mixture, step buffers, drafters and the image tower; the shares of a split and the context follow from what is left. A device with a cap keeps no reserve. One size has to fit every device a model may use; one a load leaves out by itself (an integrated GPU beside a card) does not count. With models on both backends a number is that device of each. A size of 0, a device no driver reports or no model uses, a device named twice and a size above what a used device has are errors. On CUDA it needs NVML (`libnvidia-ml.so.1`, part of the NVIDIA driver). On AMD cards through HIP Linux's amdgpu driver counts. | no cap. A device that drives a display, or on which other programs hold memory, keeps a reserve for them (see [hardware.md](hardware.md#vram)) |

## Host memory

| Option | Meaning | Default |
| --- | --- | --- |
| `--ram <SIZE>` | The most RAM the whole engine may use, for all loaded models together. What the engine needs to run comes first; the rest is for a mixture's experts that have no slot in VRAM, then for the prompt cache in RAM. Below the limit the engine gives memory back when other programs need it, the prompt cache first. A limit too small to run is refused with every share named. When a mixture's experts do not all fit VRAM and the tier, the load says how many stay on the drive, and warns when the limit is what keeps them there while the machine has the memory. In a model's section of a preset file: that model's part. | all the machine has, or the memory limit of the server's container or systemd scope (cgroup) where that is lower |

## Prompt cache on the SSD

**Recommended for agents and long conversations:** `--cache <DIR>` on a drive with room. Such a
conversation is long, and every turn sends all of it again.

- **With it,** a conversation goes on where it was after a clean stop and a new start, after a model was unloaded for
  another one, and when RAM ran short. Fewer checkpoint places are kept in RAM as well
  ([hardware.md](hardware.md#ram)).
- **Without it,** it goes on only while VRAM or RAM holds it. After that, its next turn reads all of
  it again.
- **What it costs:** space on the drive (`--cache-size`), writes that wear it
  (`--cache-write-budget` limits them), and a longer stop, which writes what RAM and the GPUs hold.
  Texts under 2048 tokens are not kept.
- **Stopping the server:** what is not on the drive yet is written, for up to two minutes for each
  loaded model, and the last flush of a busy drive can add to that. Where `--ram` and the machine have
  room for what only the GPUs hold, the GPUs are free before that; with too little room they wait for
  the drive. Stop the server with Ctrl-C or SIGTERM and let it finish (`docker stop -t 180`, or
  `TimeoutStopSec=180` in a systemd unit, for one model: their defaults are 10 s and 90 s). A second
  signal ends the running requests and does not cut the writing. A third ends the process at once.
  What is not written is read again: the conversations used longest ago come last, so they are the
  first to miss. Start the next server when the old process has ended: one that starts
  earlier finds the cache in use and runs without it.
- **Unloading a model:** the same, while the server goes on. The next load, of this model or another,
  waits until everything is written. So a switch to another model takes as long in all as if the
  GPUs had waited.
- **Privacy:** what is kept is computed from your conversations: use a directory that only you can read.

| Option | Meaning | Default |
| --- | --- | --- |
| `--cache <DIR>` | A directory where the engine keeps the state it computed (K and V, checkpoints of recurrent state), so that a prompt that starts with it resumes from there after the state left RAM, after an unload and after a restart. Texts of 2048 tokens and more are written when they leave RAM, and every checkpoint of recurrent state the cache gives up, so that a turn asked again or edited resumes from its own checkpoint; what RAM and the devices hold is written at an unload or a stop. A drive too slow for what is given up never holds requests back: checkpoints that later turns replaced are not written then, and the log says when that begins. One directory may serve all models. A mixture keeps the usage profile of its experts there. A dense model split over several cards keeps the shares of its split there too, in a `<model>-<hash>.split` file named for the key (the model, the cards, the backend and the options), and takes them again at the next load while that key is the same. | none: nothing is written; the usage profiles go to `$XDG_CACHE_HOME/ares`, else `~/.cache/ares` |
| `--cache-size <SIZE>` | The most the kept state may take in the directory, at least `1G`; what was used least recently goes first. Other folders in the directory are neither counted nor removed. | `32G` |
| `--cache-write-budget <SIZE>` | The most the prompt cache writes to the drive in a day (any 24 hours), at least `1G`, for a drive that wears. The day counts what every model wrote to the `--cache` directory, over unloads and restarts (the file `written-hours` there); a model sees the others' writes up to a minute late. Once that much is written, it keeps only what RAM holds until the oldest of it is a day old, and still reads what the drive has. The log says when the budget is spent and when it is free again, and every hour what was written; `/metrics` has `ares_cache_ssd_written_bytes_day` and `ares_cache_ssd_writes_over_budget_total`. | no limit |

## Drafts and steps

| Option | Meaning | Default |
| --- | --- | --- |
| `--drafters <LIST>` | The model drafters, separated by commas: by their kind, `mtp` (the model's MTP block, from the model file or fetched) and `dflash` (the model's DFlash2 drafter, fetched), or a file (an MTP block or a DFlash2 drafter, told apart by the architecture the file names; a file called `dflash` is `./dflash`), or `none` (no speculation at all). What is named drafts. The first load writes each in 4 and in 2 bits and chooses what is kept. The n-gram drafter takes part with them, never alone. See [models.md](models.md#drafters). | what the model has: the first load with the devices and options at hand measures the MTP block, the DFlash2 drafter, both together and none, for at most 8 minutes, and keeps the fastest ([what drafts by default](models.md#what-drafts-by-default)). A dense file Ares does not know drafts with the MTP block it carries; a file whose block is older does not draft with it |
| `--draft-device <DEVICE>` | A mixture's DFlash drafter (`--drafters dflash`, Flash-Next and Qwen4 35B-A3B) on a device of its own, one the model does not use (`--devices` names the model's): its weights, the K and V of its context and its buffers go there, so the model's card keeps that room for the expert slots. Written as for `--devices` (`1`, `CUDA1`, `Vulkan1`); `head` keeps it beside the model's output head. The drafter's card makes the drafts of a step that only drafts while the model's card waits, so a slower card there drafts slower; the log says what the drafter took there. Not built yet: the MTP block there, the 27B, a mixture split by layers, and a card of another backend than the model's. Without `--drafters` a device named here is for the DFlash drafter alone, without the MTP block. See [hardware.md](hardware.md#a-drafter-on-a-card-of-its-own). | where `--devices` leaves a card of the load's backend unused (on Vulkan a discrete one): measured at the first load, beside the head and there, and kept; else beside the head |
| `-b`, `--batch-size <ROWS>` | Most rows of prompt in one step while a prompt is read alone. Above `--ubatch-size` only for a mixture, whose expert slots in VRAM lend the room for the step. At least 8. A device that cannot run the many-row expert kernels (on Vulkan: without `shaderFloat16` or `shaderBufferInt64Atomics`, with less than 38.5 KiB of shared memory, or with workgroups of fewer than 1024 invocations; the load log names what is missing) takes 8 rows at most and refuses more by name. | Dense models: `--ubatch-size`. Mixtures: 32768 when a prompt is read layer by layer (K and V in `f16` or `q8`, no DFlash drafter), else 8192; as far as the slots can lend the room |
| `-ub`, `--ubatch-size <ROWS>` | Most rows of a step in the memory the model keeps for good, and of a piece of prompt while another request waits. At least 8. More than the default does not raise either, for a mixture of experts (the model keeps the default's rows): it asks for the width of the micro-batches a prompt read alone runs in, no wider than `--batch-size`, whose scratch is VRAM the expert slots lend for the prompt and give back after it. The load log says what the slots lent. Where they lend less than the width asked, the micro-batches take what they lend, or the default's rows when that costs the prompt rows of its pass. The same holds for a prompt read in one step (K and V in exact tiles, or a DFlash drafter). On the 35B (two 12 GiB cards) prompts are no faster than at the default, and decode is up to a third slower where the RAM tier is small ([the numbers](../dev/experiments/flash-next-prompts.md)): keep the default unless you measure a gain. | A dense model: `512`, or 1024 where that reads prompts faster and the context leaves the VRAM for it (about 120 to 250 MiB a card) and `--ram` the memory it locks: on several NVIDIA cards for every file (on CUDA, not on Vulkan), on one NVIDIA card where the load measures a gain (files in small i-quants, such as `IQ2_XXS` or `IQ3_XXS`). Without `--context` the context takes all the VRAM a card has, unless the model's whole context fits, and the step stays at 512; the log then says which `--context` leaves the room. A prompt read alone takes the wider step only while one takes at most a second. For Muse Glimmer the prompt cache on the drive is kept for each width: name the rows to keep one store when the free VRAM or RAM changes between starts. Mixtures: the most rows, a power of two from 8 to 4096, whose step scratch fits in a thirty-second of the smaller device's memory |
| `--window <ROWS>` | Most rows of one sequence's window: its newest token and the drafts verified with it. The rows take VRAM (about 5 MiB a row for the 27B, for every sequence). At least 2, and for a mixture at most 8. For every model the format of K and V sets a limit too: `--kv q7` 32, `q6` 64, `q5` and `q4` 128. Only with a model drafter. | Dense models: `8`. Mixtures: `4` |
| `--draft-vocab <FILE>` | Token ids the model drafters may propose, one per line (lines that begin with `#` are comments; an empty list is an error); a shorter list makes a draft cheaper. Only with a model drafter. Ready lists, and how to make one: [draft-vocab.md](draft-vocab.md). | every token whose row of the output head is on the drafters' device |
| `--expert-prune <RULE:RANK>` | Mixtures only. What a step does with a pick whose expert only the SSD holds, from the RANK-th pick of a row on (1 is the strongest), instead of waiting for the drive: `skip` leaves it out, `router` takes the router's next best expert that VRAM or RAM holds, `similar` the one most like it there, from a table of similar experts for the model file in the directory of the usage profile (the `qwen4exp_prune` example of `ares-model` writes it; without it the load is refused). `similar:8` touches the 8th to 10th of ten picks; a RANK above the picks of a row is refused. Changes the output. `off` turns it off. | `off` |
| `--model-copy <DIR or FILE>[,...]` | A mixture of experts only. Directories on other drives, with commas between, for any number of drives; it may also be given several times. In each, Ares makes its own copy of what the model reads while it runs, in the background, and uses it as it grows ([how](hardware.md#a-model-on-several-drives)). A directory that holds copies of the model's files made by hand, or the path of such a copy, is used as it is (for a model of one file the copy may have any name). The experts and the rows of the n-gram table that the model reads while it runs then come from all of the drives, each read from the one that will have it first ([when it pays](hardware.md#a-model-on-several-drives)). Copies made by hand are found by their names; one of another size, with another GGUF header or with other bytes in samples spread over it is refused by name; a copy or a directory on a drive that is read already is left out with a warning, and so is a copy that stops giving reads while the model serves. A directory that is not there is refused: name one inside the drive's mount, not the mount point, which is there without the drive too. A name cannot hold a comma. An MTP block's own file is read from its one place. | none |
| `--ngram-table <FILE or TYPE>` | Qwen4 35B-A3B (a model with an n-gram table). The table to read in place of the one in the model's files: a GGUF that holds one tensor, `per_layer_token_embd.weight`, in its own type (BF16, Q8_0, Q5_1, IQ4_NL, or FP8 with its scale). A quant whose second file holds only its table need not have that file. For a model by name a type (`bf16`, `q8_0`, `q5_1`, `iq4_nl`) is the table unsloth ships in that type, fetched with the quant in place of the quant's own. The table is refused by name where its rows are not the model's. RAM and VRAM stay as they are: rows are read from the file as tokens need them. The usage profile, the prompt cache on the SSD and the drafters made for the model are kept for the table too. | the model's own |

## Images

| Option | Meaning | Default |
| --- | --- | --- |
| `--mmproj <FILE or NAME>` | The projector the model reads images through: the `mmproj` GGUF of its image tower, or the name of a model by name whose image projector is in Ares's table (Mistral 5 Nano's `mmproj-BF16.gguf`, fetched into `--models-dir`). Images come in requests as data URLs; remote URLs are not fetched. | none: images are refused |
| `--mmproj-weights <ram\|vram>` | Where the projector's weights stay between images: `ram` (page-locked inside `--ram`, uploaded block by block for every new image) or `vram` (the weights stay on the device, and the context gives them up: about 0.9 GiB for Qwen3.8's projector, 1.75 GiB for Muse Glimmer's Q4_K_M and 3.8 GiB for its BF16, the scratch at 1024 rows included, 3.6 GiB for Mistral 5 Nano's). Only with `--mmproj`. | `ram` |
| `--image-max-tokens <ROWS>` | The most rows (tokens) one image becomes, 8 to 4096; a larger image is shrunk to fit. Mistral 5 Nano's have a token more at the end of each line but the last, which comes on top (3079 at most by default). The VRAM of the tower's scratch follows it (about 340 MiB at 4096 for Qwen's projector; Muse Glimmer's tower with its weights in RAM holds 267 MiB at 1024 and 525 MiB at 4096; Mistral 5 Nano's 684 MiB at its 3025). Only with `--mmproj`. | the projector's: `4096` for Qwen's and `1024` for Muse Glimmer's, as llama.cpp, and `3025` for Mistral 5 Nano's, where llama.cpp stops at 2116 |

## LoRA adapters

| Option | Meaning | Default |
| --- | --- | --- |
| `--lora <FILE>` | LoRA adapters in llama.cpp's GGUF format (`convert_lora_to_gguf.py`), separated by commas or given by repeating the option; each starts with scale 1. `general.architecture` must be the model's. Adapters apply to dense matrices (attention, recurrent and stream-mixer projections, shared experts, the output head and the token embedding) as a runtime low-rank delta, so their scales change without a reload; a request selects adapters and scales with its `lora` field ([api.md](api.md#chat-and-completions)), and `/lora-adapters` lists them and changes their global scales ([api.md](api.md#other-routes)); those global scales reset on a reload. The embedding adapter also applies to a tied output head, as merged weights would. A request never shares prompt-cache state with another adapter configuration. Refused by name: aLoRA files (`adapter.alora.*`), routed experts (`*_exps.weight`) and their router (`ffn_gate_inp.weight`), the MTP block, the convolution taps, the n-gram table, and non-matrix tensors. | none |
| `--lora-scaled <FILE:SCALE>` | The same, each as `FILE:SCALE`, with several separated by commas or by repeating the option; a negative scale is allowed. | none |
| `--lora-init-without-apply` | Loads the adapters with scale 0, without applying them until a request or `/lora-adapters` sets a scale. | off |

## Prompts

| Option | Meaning | Default |
| --- | --- | --- |
| `--chat-var <NAME=VALUE>` | A variable of the model's chat template, such as `add_vision_id=true`. May be given several times; a later value of the same name wins. The value is JSON where it reads as JSON, else text. | none |
| `--chat-template-file <FILE>` | A chat template (Jinja) that takes the place of the model file's, for every conversation. | the model file's |

## The line of requests

| Option | Meaning | Default |
| --- | --- | --- |
| `--queue <N>` | The most requests that may wait for a sequence while `--parallel` run; one more is refused with 503 and `Retry-After`, unless it has a better priority than one waiting that has not started: then that one is refused in its place (see [api.md](api.md#priorities)). | no limit: a request waits until it runs |
| `--generation-floor <TOKENS/S>` | The rate every generating request keeps while a prompt is read beside it; the prompt gets the rest of the devices' time, and at least half. `0` reads prompts at once, except behind a better priority: a prompt of a worse priority than a generating request gets a third of the time at most, whatever this says. | `15` |
| `--watchdog <SECONDS>` | The longest one step may take, the warm-up's too, before the engine is taken for stuck: every request then gets 503 `restarting` with the reason, and the server restarts in place (the same process and port, a new image that loads the model again, which frees the devices); when it cannot, it exits with code 75 for its supervisor to start it again. A warm-up that does not come back fails the load. `0` watches nothing. | `600` |
| `--step-profile <STEPS>` | Log one line every `STEPS` steps of each device: the steps' rows, how often one starts, the host's time recording and waiting a step (the recording split into the upload of the step's record and page tables and the model's and the sampler's commands) and the conductor's time between steps (the record of the next step); for a mixture of experts also how many of its layers were enqueued ahead of the host, where the steps are split at the experts (AMD through HIP, Vulkan), and what the host did in that time (launching, waiting for the device and for missing experts, which the CPU computes or which are uploaded or read, working for the store of experts, waiting for rows of the n-gram table), how the experts that had no slot in VRAM were served (read in RAM, uploaded, computed by the CPU), how many of the steps only drafted, and what each drive gave a step, how long it was asked for it and how long the reads a step waited for took there; on AMD's cards through HIP also what the process asked of HIP a step (launches, copies, events, waits and questions); on Vulkan also the device's time a step in commands (from each barrier to the next: the command, the barrier and the next launch), between batches (waiting for the host) and before the step, the submissions a step with the host's time in them and the host waits, the kind of command with the shortest time (an upper bound on a barrier and a launch) and the eight kernels that took longest, with their counts. On Vulkan every barrier and every batch's end get a timestamp, which costs the device their writes and the host their reading: a diagnosis, not for serving. A device whose queue writes no timestamps serves without the device's numbers. | none |

## Thinking

These have llama-server's names. A request can change each of them for itself
(see [api.md](api.md#thinking)).

| Option | Meaning | Default |
| --- | --- | --- |
| `-rea`, `--reasoning <on\|off\|auto>` | Whether the model thinks before it answers (the template variable `enable_thinking`); `auto` leaves it to the chat template. | `auto` |
| `--reasoning-format <FORMAT>` | `auto`: the thinking goes to `reasoning_content`, in streamed deltas too. `none`: the thinking stays in `content`, tags and all. | `auto` |
| `--reasoning-effort <LEVEL>` | A level the chat template knows (the variable `reasoning_effort`), such as `low` or `medium`; `default` leaves it to the template; `none` or `off` switch thinking off. `medium` or `high` for a template that does not know them is the template's default (Qwen4-35B-A3B knows `xhigh`, `high`, `low` and `off`: `medium` is its `high`); another level the template does not know refuses the load. A model whose template reads no effort, or that does not think, loads with the level unused, and the log says so. | `default` |
| `--reasoning-preserve`, `--no-reasoning-preserve` | Whether the thinking of earlier turns, as a client sends it back in `reasoning_content`, stays in the prompt. It must, for a conversation to continue from the prompt cache. | on |

## Defaults of request fields

These options give a field of a request its default for this model. The option
is the field's name with dashes (`--top-p` for `top_p`), and takes the values a
request may send, in the forms below (a request's `top_k: -1` and llama.cpp's
string of letters for `samplers` are a request's alone). A request's own value
always holds; where it leaves a field out, the option or preset key holds, then
the main model file's `general.sampling.*` key, then the engine's own value. Ares
takes the four keys the files of its models carry: `temp`, `top_k`, `top_p` and
`min_p`. A request that names no temperature is therefore not greedy when the
model file names `temp` or an option sets `--temperature`; `--temperature 0` or
`"temperature": 0` is greedy, and with only these four keys it is greedy for
every file. A `general.sampling.*` key Ares does not take, and a value outside
its option's range, is named in the log and not taken; the load goes on.

| Option | Meaning | Values | Default |
| --- | --- | --- | --- |
| `--temperature <T>` | Temperature; `0` picks the most probable token | from 0 | the model file's `temp`, else `0` |
| `--top-k <N>` | Keep the N most probable tokens | a number of tokens, `0` for all | the model file's `top_k`, else `0` |
| `--top-p <P>` | Keep the most probable tokens that hold P of the probability | above 0, at most 1 | the model file's `top_p`, else `1` |
| `--min-p <P>` | Drop tokens less than P times as probable as the best | 0 to 1 | the model file's `min_p`, else `0` |
| `--typical-p <P>` | Locally typical sampling | above 0, at most 1; `1` is off | `1` |
| `--top-n-sigma <N>` | Keep the tokens within N standard deviations of the best logit | a number; `0` or less is off | `0` |
| `--xtc-probability <P>` | XTC: the chance that the most probable tokens are removed | 0 to 1 | `0` (off) |
| `--xtc-threshold <P>` | XTC: the probability from which a token is one of them | 0 to 1 | `0.1` |
| `--dynatemp-range <R>` | A temperature that moves by R around `--temperature` with the entropy | from 0 | `0` (off) |
| `--dynatemp-exponent <E>` | The exponent of that move | from 0 | `1` |
| `--repeat-penalty <N>` | Lowers the logits of the tokens in the last `--repeat-last-n` tokens by this factor | above 0; `1` is off | `1` |
| `--presence-penalty <N>` | Subtracted once from the logits of those tokens | -2 to 2 | `0` |
| `--frequency-penalty <N>` | Subtracted from their logits for every time they stand there | -2 to 2 | `0` |
| `--repeat-last-n <N>` | The tokens the three penalties look at | 0 to 1024; `0` turns them off | `64` |
| `--dry-multiplier <N>` | DRY, the penalty for a token that would repeat a sequence: its strength | from 0 | `0` (off) |
| `--dry-base <N>` | DRY's base, which the penalty grows by with the length of the repeat | from 0 | `1.75` |
| `--dry-allowed-length <N>` | The longest repeat DRY lets pass | up to 1024 | `2` |
| `--dry-penalty-last-n <N>` | The tokens DRY looks back on | up to 1024 | `64` |
| `--dry-sequence-breakers <JSON>` | Strings a repeated sequence does not reach across | a JSON array of strings | `["\n", ":", "\"", "*"]` |
| `--mirostat <0\|1\|2>` | Mirostat in place of the other samplers | `0` (off), `1`, `2` | `0` |
| `--mirostat-tau <N>` | Mirostat's target surprise | above 0 | `5` |
| `--mirostat-eta <N>` | Mirostat's rate | from 0 | `0.1` |
| `--samplers <LIST>` | The samplers that apply and their order | names separated by commas; `penalties` and `dry` first and once each, at most 16 others | `penalties,dry,top_n_sigma,top_k,typ_p,top_p,min_p,xtc,temperature` |
| `--seed <N>` | The seed of a request that names none, which then draws the same for the same prompt; a request asks for a draw of its own with `seed: -1` | a whole number from 0 | a new seed for every request |
| `--reasoning-budget-tokens <N>` | The most tokens the thinking of a reply may take; then the budget's message and the end of the thinking are written, and the answer follows | a number of tokens | none: no budget |
| `--reasoning-budget-message <TEXT>` | What is written before the end of the thinking when its budget is spent | text | none |
| `--reasoning-loop-tokens <N>` | The guard against a loop in the thinking: the thinking is ended (as a spent budget ends it) when its last N tokens go round one cycle | a number of tokens, at least twice `--reasoning-loop-period`; `0` looks for no loop | `512` |
| `--reasoning-loop-period <N>` | The longest cycle, in tokens, that counts as such a loop | 1 to 1024 | `64` |
| `--reasoning-loop-passages <SHARE>` | Also look for whole passages that come again in the thinking, whatever the length of their cycle: it is ended when this share of its last 1024 tokens lies inside passages of 16 tokens that it has three times or more, checked every 256 tokens once the thinking is 1024 tokens long. It can take repeated code or a table for a loop, so it is not on unless asked for | 0 to 1; `0` does not look | `0` (off) |
| `--repeat-run-tokens <N>` | One token this many times in a row ends a reply as a limit of tokens does (in the answer of a model that thinks) | a number of tokens; `0` looks for none | `256` |

## The length of a reply

| Option | Meaning | Default |
| --- | --- | --- |
| `--max-tokens <N>` | The limit of tokens for a request that names none (`max_tokens`, `max_completion_tokens`, `max_output_tokens`, `n_predict`). At least 1. | none: a reply ends when the model ends it or the context is full |
| `--max-tokens-limit <N>` | The most tokens of any reply. A request that asks for more gets this many, and its response says so in the header `x-ares-max-tokens-limit`; a request that names no limit gets `--max-tokens` or, without it, this. A `--max-tokens` above it is an error. | none |
| `--max-request-context <TOKENS>` | The most context one request may hold, its prompt and reply together, whatever its `max_tokens` says. It is a bound of the server, not a field of a request, and it never raises what the pool allows. Past the model's own context it is what turns YaRN on: one request may then hold up to it, within `--context`, and the model's positions are scaled by the factor that reaches it, which the load warns of ([models.md](models.md#past-the-trained-context)). At the model's own context or less they stay unscaled: a prompt of this many tokens or more is refused (400, `context_length_exceeded`, naming the bound), a reply ends with `length` when prompt and reply reach it (the smaller of it and `max_tokens` ends the reply), and `truncation: auto` cuts to it. It reserves nothing: pages are still drawn per step, and a prefix that requests share is counted once; what changes is that no one request can take the whole `--context`. `--context` divided by the number of agents that must run side by side keeps that many requests inside the pool (`--context 524288 --max-request-context 262144` leaves half of it for a second agent). `/v1/models` and `/props` tell it as the context length. In a preset file it is a key of a model. | none |

## The log

All three are server options.

| Option | Meaning | Default |
| --- | --- | --- |
| `--log-format <text\|json>` | `text`: lines for people, in the short form of standard error ([quickstart.md](quickstart.md#logs-and-metrics)). `json`: the full log, one JSON object a line, for collectors; the figures of a line are fields beside its text (in `fields`), and the field `event` names the kind of line: `request_taken` (`number`: the request's in the short form), `request_counted` (a call that only counts tokens: nothing runs, nothing follows), `request_started` (`waited_ms`, `prompt_tokens`, `cached_tokens`, `compute_tokens`), `request_finished` (`ended`: `stop`, `length`, `cancelled`, `refused` or `error`; the tokens of the prompt, from the cache, replayed, generated and thinking; `queued_ms`, `prompt_ms`, `generated_ms`; for a mixture of experts the experts of the steps it ran in: `expert_picks`, `expert_hits`, `experts_from_ram`, `experts_from_disk`, `experts_on_their_way`, `expert_wait_ms`, where requests that ran in one step each count all of its experts) and `request_drafts` (`accepted`, `proposed`); a request whose client went away, or that the server cut off, ends with `request_finished` and `ended`: `cancelled` too (`prompt_tokens`, `cached_tokens` and `generated_tokens` so far, `elapsed_ms`). A load has `load_plan` (`split`: `single`, `tensor` or `layer`; `devices`), `load_context` (`context_tokens`, `pages`, `request_max_tokens`, `parallel`), `load_formats` (`k_format`, `v_format`; a mixture also `indexer_key_format`), `load_ram` (`ram_bytes`, `step_buffer_bytes`, `table_bytes`, `tower_bytes`, `rest_bytes` and `rest_for`: `prompt_cache` or `experts`; `checkpoint_bytes`, of one checkpoint; `floor_bytes`, what of the rest the prompt cache always keeps; `transit_bytes`), for a mixture `load_estimate` for each device (`device`, `weight_bytes`, `state_bytes`, `kv_bytes_per_1000_tokens`, `step_bytes`, `expert_slot_bytes`, `expert_bytes`, `room_bytes`), `device_loaded` for each device (`device`, `weight_bytes`, `upload_ms`, `taken_bytes`, `free_bytes`; `state_bytes`, the state of all sequences (a mixture's recurrent state; a dense model's recurrent state and sliding-window rings); a dense model also `kv_bytes`, a mixture `expert_slots` and `expert_slot_bytes`) and `model_loaded` (`load_ms`, `since_start_ms`). A first start that measures has `first_start` (`model`, `minutes`: the most it takes), `load_step` for each of its steps (`step`, `steps`, `elapsed_seconds`) and `first_start_done` (`seconds`, `chosen`, `address`, `measures_again`: it ended in doubt, and the next start measures once more); any load that says nothing for 12 s `load_progress` (`phase`, `step`, `steps`, `elapsed_seconds`, `bytes_done`). A server that stops for a failure writes `exit` last (`code`, `reason`). | `text` |
| `--log-file <FILE>` | Append the full log to this file, with every decision and number, as text or as JSON; standard error keeps the short form. This is the file for a report of a problem. | none |
| `--log-text` | The prompt and the reply of every request go into the log as well; without it the log holds neither. | off |

The level of the full log is the `RUST_LOG` environment variable (default `info`). Where it is set and
no `--log-file` is, standard error has the full log at that level in place of the short form.

## The self-check

`ares --self-check <quick|full>` checks the machine instead of serving and
writes a report ([self-check.md](self-check.md)). These three options are for
the command line only.

| Option | Meaning | Default |
| --- | --- | --- |
| `--self-check <quick\|full>` | Run the self-check: `quick` in a few minutes, `full` with 32k contexts and repeats. Besides the two below it takes only `--models-dir`, `--model-copy` (the drives there are tested too), `--ram`, `--vram`, `--devices`, `--log-format` and `--log-file`; any other option, also from the environment or a config file, is refused. | |
| `--self-check-models <LIST>` | Directories (and what is below them) and model files to find the models in, separated by commas; the models directory is searched besides them. Only with `--self-check`. | the current directory |
| `--self-check-out <FILE>` | The JSON report; the summary goes beside it with `.md`, the log with `.log` unless `--log-file` names another. Only with `--self-check`. | `ares-self-check-<date>-<time>.json` |

## Setup

`ares setup` asks for a model and a quant, fetches them, loads the model once and writes a preset file
([quickstart.md](quickstart.md#set-it-up)). `setup` is the first word; besides it, it takes only
`--models-dir`, `--devices`, `--ram`, `--vram`, `--log-format` and `--log-file`, and any other option, also
from the environment or a config file, is refused. `--models-dir`, `--ram` and `--devices` go into the
preset (`ram` into `[*]`, the most RAM of the server); `--vram` is in the command it prints. The log goes to
`ares-setup.log` unless `--log-file` names another. Without a terminal on standard input and output it is
refused with exit code 2; it ends with 0 when it wrote a preset and with 1 when it did not.

## The environment

Every option except `--config`, `--help`, `--version` and the three of the
self-check is also an environment variable:
`ARES_`, then the option's name without its leading dashes, with every dash
turned into an underscore, in capitals.

| Command line | Environment |
| --- | --- |
| `--top-p 0.9` | `ARES_TOP_P=0.9` |
| `--models-preset models.ini` | `ARES_MODELS_PRESET=models.ini` |
| `-b 2048` | `ARES_BATCH_SIZE=2048` (short spellings have no variable of their own) |
| `--log-text` | `ARES_LOG_TEXT=true` (a switch takes `true` or `false`) |
| `--no-reasoning-preserve` | `ARES_REASONING_PRESERVE=false` |

- `ARES_CONFIG=<FILE>` names the config file when the command line names none.
- An option that may repeat (`--chat-var`, `--lora`, `--lora-scaled`, `--model-copy`) takes one value from the
  environment.
- Variables without the `ARES_` prefix are never read: a shell's `CTX` or
  `CONTEXT` changes nothing.
- A value is checked as on the command line, and an error names the variable.

## The config file

`--config <FILE>` (or `ARES_CONFIG`) reads options from a file. It uses the same
reader as the preset file, without sections.

| Line | Meaning |
| --- | --- |
| `name = value` | an option under its name without the dashes (`context = 32768`); white space around both is trimmed |
| `name = true` / `name = false` | a switch (`log-text = true`, `reasoning-preserve = false`) |
| a line that begins with `#` or `;` | a comment; only whole lines are comments |
| an empty line | nothing |

- A key stands once, except `chat-var`, `lora`, `lora-scaled` and `model-copy`.
- Server options and `models-preset` may stand here; `config`, `help`, `version` and the
  options of the self-check may not.
- `[section]` lines are an error: several models go in a preset file.
- An unknown key or a wrong value is an error that names the file and the line.
- Paths are taken as written: `~` is not expanded, and a relative path starts at
  the directory the server runs in.

```ini
# ares.conf
model = Qwen3.8-27B-UD-Q4_K_S.gguf
port = 8000
context = 131072
parallel = 2
kv = q5
reasoning-effort = medium
temperature = 0.6
chat-var = add_vision_id=true
```

## Precedence

From the strongest:

| Place | Note |
| --- | --- |
| 1. the command line | |
| 2. the environment (`ARES_...`) | |
| 3. the config file | |
| 4. a model's section of the preset file | only with `--models-preset` |
| 5. the section `[*]` of the preset file | only with `--models-preset` |
| 6. the built-in default | |

With a preset file, a model option from the first three places holds for every
model. `--ram` on the command line (or in the environment or the config file) is
the server's limit and holds over `ram` in `[*]`.

## The preset file

`--models-preset <FILE>` serves the models of an INI file. A model is loaded when
a request names it, unloaded when another model needs its room or when it was
idle for its `idle-unload`, and loaded again by the next request for it. A
request that waits for a load waits; it is not refused because another model is
busy. How long that is, on an RTX 4070 and an RTX 3060, the files in the page
cache or not:

| Step | Time |
| --- | --- |
| load of the 27B (Q4_K_S), until it serves | 22 to 44 s |
| load of Flash-Next (IQ2_XS, `--ram` 8 to 16 GiB), until it serves | 40 to 66 s; its first load on a machine longer by the warm-up that writes its usage profile |
| unload | 1 to 10 s; more with `--cache` when `--ram` has no room for what only the GPUs hold, until the drive has made some |

```ini
[*]
ram = 24G
idle-unload = 30m
# For agents and long conversations: they go on after an unload or a restart.
cache = /home/me/.cache/ares-prompts
cache-size = 64G

[qwen-27b]
model = Qwen3.8-27B-UD-Q4_K_S.gguf
aliases = default
load-on-startup = true

[flash-next]
model = Qwen3.8-Flash-Next-UD-Q3_K_XL-00001-of-00004.gguf
drafters = mtp
```

| Section | Holds |
| --- | --- |
| `[*]` | keys for every model; at most once; no `model` and no `aliases` |
| `[<id>]` | one model; the name is the id requests use and `/v1/models` lists; it needs a `model` key |

| Key | Meaning | Default |
| --- | --- | --- |
| a model option without the dashes (`model`, `context`, `kv`, `drafters`, `temperature`, ...) | as on the command line; `chat-var`, `lora`, `lora-scaled` and `model-copy` may stand several times | as on the command line |
| `ram` | in `[*]`: the most RAM of the server, for all models together; in a model's section: that model's part of it, booked whole. Models without a part of their own share what the parts leave: each takes of it for sure what it locks to run, and their tiers of experts and prompt caches divide the rest as they go (see [Several models at once](#several-models-at-once)) | all the machine has |
| `aliases` | more ids the model answers to, separated by commas; only in a model's section | none |
| `load-on-startup` | `true`: loaded when the server starts, not at its first request | `false` |
| `idle-unload` | how long the model stays loaded without a request: seconds (`600`), a number with `s`, `m` or `h` (`90s`, `30m`, `2h`), or `never`. It counts from the last request that ran the model (a completion, a count of tokens); reading `/metrics`, `/props` or `/slots` is no use of it, so a monitor does not keep a model loaded | `never` |

Nothing in the file is ignored. These are errors that name the file and the line:
an unknown key, a server option (`host`, `port`, `api-key`, `log-file`, ...), a
value the option does not take, a key before the first section, a key or a
section that stands twice, a section without `model`, a model file that does not
exist, an id or alias that two sections answer to, a model's `ram` above the
server's, a `quant` for a file or one the model does not have, and a `max-tokens`
above the `max-tokens-limit` of the same model. A
file without a model section is an error too. Paths are taken as in the config
file.

Presets that share a device should name their `context`: a preset without it gets what
is free when it is loaded, which next to other models is less than alone.
[api.md](api.md#other-routes) has the routes that load and unload models.

### Several models at once

Models whose room fits stay loaded side by side and answer in turn, with no load between
their requests. Two mixtures of experts (Flash-Next, Qwen4-35B-A3B) share more than the
devices:

- **The tiers of experts are one pool.** The VRAM and RAM each mixture holds for experts,
  beyond what it needs to run, is divided among them. First each gets its hot set: the
  fewest experts per layer that take half of the layer's use, by its usage profile. The
  rest goes by how many steps each has run lately.
  - A mixture that serves alone takes what an idle one does not use, and gives it back
    when the other is asked again.
  - Neither falls below its hot set.
  - The log says who holds what (`expert pool:`).
- **A load is planned against what the loaded ones hold.** Before a mixture is planned
  beside loaded ones, their tiers give up what they hold on its devices above their hot
  sets, coldest experts first, between their steps.
  - The load waits up to 10 s for that and plans with what is free then.
  - Until the load ends, the loaded ones take nothing back and keep their hot sets. The
    new mixture fills its own slots and measures its steps on them.
  - The log says what they gave (`plan: the tiers of experts of the loaded models gave
    ...`).
- **A dense model may take up to about 250 MiB a card for wider steps** where its `context`
  leaves that. A model loaded after it on the same card has so much less, for its context
  too. Such steps also raise what the model books of a shared `ram`: about 60 MiB with Muse
  Glimmer and four sequences. `ubatch-size = 512` in the first one's section keeps both free.
- **One RAM limit.** With `ram` in `[*]`, the models that name no `ram` of their own share
  what the parts of the others leave. None of them books it whole, each locks at most
  that, and their tiers of experts and prompt caches together stay below it, whatever was
  loaded first. A part a model names is its own whole from the start of its load to its
  unload.

  <details><summary>The moment a model loads beside others</summary>

  The memory a model locks as it loads (its step buffers, its tables) comes out of the
  others' tiers between their steps, at once where a model is idle. For that moment the
  process can hold more than the limit by what the others still give back.

  </details>


A model of the dense pipeline beside a mixture holds what it took at its load; the
mixture's tiers give way to it as they give way to other programs.

## Other environment variables

| Variable | Meaning |
| --- | --- |
| `RUST_LOG` | the level and filter of the full log, default `info`; set, it puts the full log on standard error ([The log](#the-log)) |
| `ARES_CONFIG` | the config file, when `--config` is not given |
| `ARES_LIBCUDA` | the driver library to load instead of the system's `libcuda.so.1`, for example a driver build with peer access on consumer cards (see [hardware.md](hardware.md)) |
| `XDG_CACHE_HOME`, `HOME` | without `--cache`, a mixture's expert usage profiles go to `$XDG_CACHE_HOME/ares` (an absolute path only), else `~/.cache/ares`; without either, none is kept |
| `XDG_DATA_HOME`, `HOME` | without `--models-dir`, models by name are kept in `$XDG_DATA_HOME/ares/models` (an absolute path only), else `~/.local/share/ares/models` |
| `ARES_ATTENTION_FATBIN` | kernel development only: the attention kernels are loaded from this file instead of the built-in ones |

The build reads `ARES_CUDA_ARCHS`, `NVCC` (with `CUDA_PATH`, `CUDA_HOME`) and
`GLSLC` (with `VULKAN_SDK`); see [hardware.md](hardware.md) and
[../dev/README.md](../dev/README.md).
