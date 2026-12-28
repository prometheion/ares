# Testing an AMD card through HIP

Ares's kernels compile for AMD's cards and the server drives them through ROCm's HIP
([architecture/hip.md](architecture/hip.md), #514). This page is for someone with an RX 9000, 7000 or
6000 card: what to run, in which order, and what to send back.

| | RDNA 4 (RX 9000) | RDNA 3 (RX 7000) | RDNA 2 (RX 6000) |
| --- | --- | --- | --- |
| Compiles | yes | yes | yes |
| Computes right in an emulator ([what was checked](architecture/hip.md#what-has-been-checked)) | yes | yes | no emulator |
| Ran on a card | yes, below | **wanted** | **wanted** |
| Speed beside Vulkan | below | **wanted** | **wanted** |

| What ran on a card | Result |
| --- | --- |
| RX 9070 XT (gfx1201), ROCm 10.2, Linux 7.3.8, at `43599a4` (2026-12-24, by a tester) | The self-check passed. Of the tests of step 2, four failed, none for a wrong product: three expected of the card what is not so, and one read an address while the host was writing it, which AMD's kernels no longer do. One never ran, since that fault ended the process: `the_kernels_a_device_chooses_wait_for_missing_and_claimed_experts` (in `t experts`). All others passed. Qwen3.5-0.8B and Qwen4-35B-A3B with its MTP drafter answered as through Vulkan |
| The same card at `f2184fe` (2026-12-25) | `t gpu`, `t attention` and `t experts` passed, all of each. The 35B through HIP against Vulkan: prompts 2 160 against 1 660 tokens/s, loads 14 against 22 s, decode 52 to 59 against 60 to 70 tokens/s ([why](experiments/hip-decode.md)) |
| The same card at `b276e40` (2026-12-28) | With four agents 24.7 and 26.6 turns a minute against 16.4 and 16.9 through Vulkan on the 35B, 12.2 against 7.6 on a 27B ([the comparison](experiments/hip-decode.md#hip-against-vulkan-with-several-agents)). HIP is the default for RDNA 4 since. The generic code (`gfx12-generic`) passed four kernel tests and was as fast |

**What helps most now:**

1. With an RX 7000 or 6000: the steps from the first on.
2. With an RX 9060 (`gfx1200`), or two cards of RDNA 4: any of the steps. One RX 9070 XT is all that has run.

**Before you start.**

- A kernel that hangs can take the desktop with it: the driver resets the card. Save your work, and
  best run the steps over `ssh` with nothing else on the card.
- **After a memory fault of the card** (`HSA_STATUS_ERROR_MEMORY_FAULT`, `Memory access fault by GPU
  node`) look at `MemAvailable` in `/proc/meminfo`. On the first card each fault left about 10 GiB of
  RAM taken that nothing owned, and only a reboot gave it back. The tests that faulted lock no more
  than 16 MiB, so that memory is the driver's or ROCm's. Do not repeat a step that faults, and do
  not run the steps on a machine whose other work must not end.
- ROCm writes a dump of the card's memory at a fault ("GPU coredump" in the output), which nobody
  needs here: `export HSA_DISABLE_COREDUMP_ON_EXCEPTION=1` in the shell of the steps turns it off.
  If a fault wrote one all the same, tell us its size (the output names the file, or look for a new
  large one where the command ran, for a test in `crates/cuda`), delete it, and do not send it: it
  holds what the card held.
- Stop at the first step that fails, and send what it printed: it is worth more than the steps
  behind it.

## Build

The [release binary](../user/quickstart.md#the-release-binary) from 0.2.0 on has these kernels and needs
only ROCm's runtime (`libamdhip64.so.7`). To test a branch, build it:

You need what every build needs ([quickstart.md](../user/quickstart.md#build-from-the-source)) and
ROCm 7 or newer: the HIP runtime with its headers, the device libraries and ROCm's `clang++`. On Arch
Linux these are the packages `hip-runtime-amd` and `rocm-device-libs`, with which the build was
tried. The code was written against ROCm 10.2 (HIP 7.17): take that where you can choose. Your user must be allowed to open `/dev/kfd` and `/dev/dri/renderD*` (the groups `render` and
`video` on most systems).

```sh
export ARES_HIP_ARCHS=gfx1201      # the RX 9070; gfx1200: RX 9060; without it, all generations
cargo build --release -p ares-server
target/release/ares --list-devices
```

- The build must not say `no ROCm in /opt/rocm`. If ROCm is elsewhere, set `ROCM_PATH`.
- `--list-devices` must show the card as `ROCm0`, and as a Vulkan device too.
- Other cards: `gfx1100` (RX 7900), `gfx1101` (RX 7800, 7700), `gfx1102` (RX 7600), `gfx1030`
  (RX 6800, 6900). `rocminfo | grep gfx` says which yours is.

## The steps

Keep the output of each in a file. `2>&1 | tee step1.txt` behind a command does that.

### 1. The self-check, without a model

```sh
target/release/ares --self-check quick --devices ROCm0
```

It describes the machine, holds the decode kernels to the processor and runs a small made-up model
through HIP. It takes some minutes and writes `ares-self-check-<date>.json`, `.md` and `.log`. A
`result` of `running` names in `step` where it stopped.

### 2. The kernel tests

They compare the kernels with the processor, family by family. Run them one after the other, in this
order, since each leans on the ones before. With no NVIDIA driver on the machine the tests take the
AMD card.

```sh
export ARES_TEST_CUDA=1
t() { timeout 1800 cargo test -p ares-cuda --no-fail-fast --test $1 -- --test-threads=1 ${@:2} 2>&1 | tee test-$1.txt; }
t gpu           # memory, streams, events
t mmvq          # weights, few rows
t mmvq_two
t layout        # the order of the weights in VRAM, then their products
t prefill       # weights, many rows
t layers        # the recurrent layers
t attention
t far_blocks
t sampler
t experts       # a mixture's experts, few rows
t expert_rows   # and many
t q4            # Qwen4's mixers and its choice of blocks
t dflash
t lora
t tower         # images
```

`mmvq`, `mmvq_two`, `layout` and `prefill` pass in the emulator, for every weight type. A failure
there on a card is about what the emulator does not have: loads at odd addresses, the rounding of the
matrix cores, very small numbers, or the order in which waves see each other's writes.

Four tests of `gpu` (`a_region_...`, `the_room_of_a_device_...` and `what_was_taken_...`) count VRAM by
the amdgpu driver's files. A failure there is about `--vram`, not about the kernels. Close what
draws much meanwhile: a desktop that takes or gives back more than 8 MiB in that half second fails
`the_room_of_a_device_...`, which prints both counts.

### 3. The same without the matrix cores

Only where a test of step 2 failed: this build computes every product without the card's matrix cores.
A test that fails in step 2 and passes here has a fault in the matrix products.

```sh
ARES_HIP_PLAIN=1 CARGO_TARGET_DIR=target/plain cargo test -p ares-cuda \
    --test <the test that failed> -- --test-threads=1
```

### 4. A small dense model

Any small Qwen3.5, such as `Qwen3.5-0.8B-Q4_K_M.gguf`, once through HIP and once through Vulkan:

```sh
target/release/ares --model Qwen3.5-0.8B-Q4_K_M.gguf --devices ROCm0 --drafters none \
    --port 8000 --step-profile 64 --log-file small-hip.log
```

```sh
curl -s localhost:8000/v1/chat/completions -H 'content-type: application/json' -d '{"temperature": 0,
  "max_tokens": 200, "messages": [{"role": "user", "content": "Explain how a heat pump works."}]}'
```

Stop the server, start it again with `--devices Vulkan0` and `--log-file small-vulkan.log`, and ask
the same. The two answers should begin alike; they may part at a near tie. Then ask with a text of
some thousand words, and ask a second question in the same conversation: its reply must say
`cache_n` above 0 in `timings`.

### 5. The mixture

Qwen4-35B-A3B, on a machine with 32 GB of RAM or more:

```sh
target/release/ares --model qwen4-35b-a3b --devices ROCm0 --drafters mtp --context 32768 \
    --ram 20G --port 8000 --step-profile 64 --log-file 35b-hip.log
```

Ask as in step 4: a short question, a text of 8000 tokens or more, a second turn. Then the same with
`--devices Vulkan0`. `--drafters none` leaves the drafter out where the first answer is wrong.

### 6. Speed, once the answers are right

Whether HIP is as fast as Vulkan decides whether the server takes it by itself for a generation. With nothing else on the card, on the 35B (step 5) and on a dense model that fits
(step 4; a 27B says more than the 0.8B):

- the same three requests through `--devices ROCm0` and `--devices Vulkan0`, a text of 8000 tokens or
  more among them, each server started afresh and the pair run twice;
- from each log the lines `prompt eval time` and `eval time` of every request, and the tables of
  `--step-profile 64`.

`ares --self-check quick --devices ROCm0 --self-check-models <directory>` times the 27B and the 35B it
finds there, and without `--devices` the same through Vulkan. These switches compare two ways of doing
one thing; each is set in front of the command of step 4 or 5, and a server with one is not for use:

| Switch | What it changes |
| --- | --- |
| `ARES_TEST_HIP_GRAPHS=1` | step 4, a dense model: a step is one recorded HIP graph and not a launch a kernel. Are the answers the same, and is decode (`eval time`) faster? On the RX 9070 XT the 0.8B decoded 7 to 10 % faster with the same answers |
| `ARES_TEST_READ_IN_RAM=never` | step 5: experts in RAM are uploaded or computed by the CPU, and not read by the card where they lie. `always` reads them there whatever the load measured |
| `ARES_TEST_HIP_AHEAD=1` | step 5: a layer whose every expert is in VRAM or in RAM is enqueued without waiting for the host |
| `ARES_TEST_HIP_AHEAD=1 ARES_TEST_HIP_GRAPHS=1` | step 5: the same, and the pieces of a step (1 to 8 layers) all of whose layers are so are recorded as HIP graphs |
| `ARES_TEST_HIP_SIDE_STREAMS=1` | step 5: a stream beside a decode step waits for its routers and copies their records, as before; step 8 compares the two |
| `ARES_TEST_HIP_READ_ONE=1` | step 5: the mixers read in one launch. The step may hang: last, if at all |

### 7. The decode of the mixture

On the first card HIP read prompts 30 % faster than Vulkan and decoded the 35B 15 to 20 % slower. Its
load had priced the experts in RAM wrongly, so that the CPU computed them where the card could have
read them itself. Each line below is a server started afresh, with the three requests of step 5, run
twice, with nothing else on the card. In this order; stop at the first that fails or whose answers are
wrong:

```sh
s() { target/release/ares --model qwen4-35b-a3b --devices ROCm0 --drafters mtp --context 32768 \
    --port 8000 --step-profile 64 --log-file "$@"; }
s 35b-hip.log --ram 20G                                      # what the server does by itself
ARES_TEST_READ_IN_RAM=never s 35b-hip-never.log --ram 20G    # uploaded or computed by the CPU
ARES_TEST_HIP_AHEAD=1 s 35b-hip-ahead.log --ram 20G
ARES_TEST_HIP_AHEAD=1 ARES_TEST_HIP_GRAPHS=1 s 35b-hip-graphs.log --ram 20G
s 35b-hip-15g.log --ram 20G --vram 15G                       # as much VRAM as Vulkan takes
s 35b-hip-small.log --ram 4G                                 # most experts beyond VRAM on the drive
ARES_TEST_READ_IN_RAM=never s 35b-hip-small-never.log --ram 4G
```

The last two stand for a machine with little RAM. There a card that reads experts in RAM also waits
for every expert that only the drive holds, where the CPU would have computed it; nobody has measured
which is faster.

We look at:

- the line `experts in RAM on ROCm0: ...`: it must end in `read where they lie` and price "served
  over the link" no lower than its upload; with `ARES_TEST_READ_IN_RAM` it says that the switch
  decided;
- the `eval time` lines, and whether the answers begin alike;
- what the step profile says behind `the mixture:`. It begins with how many of the 40 layers a step were
  ahead of the host, with the fourth line also how many as recorded graphs. If the third and fourth line
  are not near 40, that run has measured something else.

Send the whole logs. After a memory fault do not go on
([before you start](#testing-an-amd-card-through-hip)).

### 8. The two speeds of a step

A decode step of the 35B took about 12 ms or about 20 on an RX 9070 XT and flipped between the two within an
answer. Another stream waited for the step in a queue beside its own, and now none does
([why](architecture/hip.md#two-speeds-of-a-step)). Four servers show whether that was it, each started afresh
with the three requests of step 5 and nothing else on the card, in this order:

```sh
s() { target/release/ares --model qwen4-35b-a3b --devices ROCm0 --drafters mtp --context 32768 \
    --ram 20G --port 8000 --step-profile 64 --log-file "$@"; }
ARES_TEST_HIP_AHEAD=1 s 8a-ahead.log
ARES_TEST_HIP_AHEAD=1 ARES_TEST_HIP_SIDE_STREAMS=1 s 8b-side-streams.log    # as it was: the two speeds
ARES_TEST_HIP_AHEAD=1 s 8c-ahead.log
s 8d-split.log                                                              # what the server does by itself
```

Look at the `step profile` lines with 3 to 4.5 rows a step, at `one every ... ms`:

| What you see | What it says |
| --- | --- |
| 8a stays near 12 ms or below, 8b has sections above 16 | the cause is found and gone. Go on with 8c and 8d: they decide whether `ARES_TEST_HIP_AHEAD` becomes the rule |
| 8a has sections above 16 ms | something else waits too. Stop, start 8a once more with `GPU_MAX_HW_QUEUES=1` in front (HIP's own setting: one queue for all streams), and send both logs |
| neither has any | the slow speed did not come. Send the three requests to 8b again, up to three times |
| all sections of 8a are slower than the best of 8b by more than 1 ms | the copies cost the step more than we computed. That is worth knowing; go on |
| 8a is slower than the fast sections of 8b only in lines with more launches a step (up to 76 more) | those steps predict the next layers' experts, now in their own time: we expect 1.4 to 2 ms in each. Send both lines |

At the end of each line stands what the step asked of HIP. In 8b there should be 20 to 25 waits a step for an
event still to come (one a layer, and half of the steps only draft), in the others next to none. The answers
must begin alike in all four. Stop at a hang, a fault or a wrong answer, and send that log.

## What a failure would tell

| What you see | What we would look at first |
| --- | --- |
| `hipModuleLoadData failed` | the compressed bundles, or a target the runtime does not take |
| `the HIP driver library could not be loaded` | ROCm's runtime, or the rights on `/dev/kfd` |
| "at another address than the host's" in an error of step 5 | the kernel's SVM interface: send `zgrep HSA_AMD_SVM /proc/config.gz`, or the same of `/boot/config-$(uname -r)` |
| A memory fault (`HSA_STATUS_ERROR_MEMORY_FAULT`, `VM_L2_PROTECTION_FAULT` in `dmesg`), or wrong values in some weight types while Q4_K is right | loads at odd addresses, which rely on ROCm's unaligned mode |
| `layout` fails | the order of the weights in VRAM; every long prompt would be garbage |
| Failures that are gone with `ARES_HIP_PLAIN=1` | the matrix cores: operand order, rounding, very small numbers |
| `sampler` differs in single rows | the card's f64 division and square root |
| A test that fails now and then | what one wave sees of another's writes; send the output of three runs |
| "copies inside its memory at N GB/s" in the log far from some hundred | timed events, by which the server chooses its kernels |
| A hang in step 5 | a kernel that waits for something the queue behind it holds |

## What to send back

In a comment on [#514](https://github.com/prometheion/ares/issues/514), or as a
[hardware report](https://github.com/prometheion/ares/issues/new?template=hardware-report.yml):

- the card, `uname -r`, the version of ROCm (`cat /opt/rocm/.info/version` or the package's), and the
  commit you built;
- the `.json`, `.md` and `.log` of the self-check;
- of each kernel test the lines `test result:` and, of a failed one, the whole file;
- the logs of steps 4 and 5 and both answers, HIP's and Vulkan's;
- after a crash or a hang `sudo dmesg | tail -100`.

Look through the logs before you post them: they hold paths of your machine. Ares sends nothing by
itself.
