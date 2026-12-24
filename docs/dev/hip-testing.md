# Testing an AMD card through HIP

Ares's kernels compile for AMD's cards and the server drives them through ROCm's HIP
([architecture/hip.md](architecture/hip.md), #514). **No card has run any of it.** This page is for
someone with an RX 9070 XT (or another RX 9000, 7000 or 6000 card): what to run, in which order, and
what to send back.

| | State |
| --- | --- |
| Compiles | every kernel, for RDNA 2, 3, 3.5 and 4 |
| Computes right | shown in an emulator of RDNA 3 and 4, every weight type among it ([what was checked](architecture/hip.md#what-has-been-checked)); never on a card |
| Runs through the real HIP library | never |
| Fast | unknown |

**Before you start.** A kernel that hangs can take the desktop with it: the driver resets the card.
Save your work, and best run the steps over `ssh` with nothing else on the card. Stop at the first
step that fails, and send what it printed: it is worth more than the steps behind it.

## Build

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
t experts --skip waited --skip claimed --skip in_ram   # a mixture's experts, few rows
t expert_rows   # and many
t q4            # Qwen4's mixers and its choice of blocks
t dflash
t lora
t tower         # images
```

`mmvq`, `mmvq_two`, `layout` and `prefill` pass in the emulator, for every weight type. A failure
there on a card is about what the emulator does not have: loads at odd addresses, the rounding of the
matrix cores, very small numbers, or the order in which waves see each other's writes.

Three tests of `gpu` (`a_region_...` and `the_room_of_a_device_...`) count the VRAM this process holds,
by the amdgpu driver's files. A failure there is about `--vram`, not about the kernels.

The four tests left out of `experts` have a kernel wait for what the host sends while it runs. The
server does not do that on AMD's cards, and nobody knows whether it works there. Run them last, and
alone: `t experts waited claimed in_ram`. They may hang for minutes.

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

`ares --self-check quick --devices ROCm0 --self-check-models <directory>` times the 27B and the 35B it
finds there, and without `--devices` the same through Vulkan. These switches compare two ways of doing
one thing; each is set in front of the command of step 4 or 5, and a server with one is not for use:

| Switch | What it changes |
| --- | --- |
| `ARES_TEST_HIP_GRAPHS=1` | step 4: a step is one recorded HIP graph and not a launch a kernel |
| `ARES_TEST_HIP_WAIT=1` | step 5: the expert kernels wait inside the step for an expert that is still on its way. The step may hang for minutes |
| `ARES_TEST_HIP_READ_ONE=1` | step 5: the mixers read in one launch. The step may hang |

## What a failure would tell

| What you see | What we would look at first |
| --- | --- |
| `hipModuleLoadData failed` | the compressed bundles, or a target the runtime does not take |
| `the HIP driver library could not be loaded` | ROCm's runtime, or the rights on `/dev/kfd` |
| "at another address than the host's" in an error of step 5 | the kernel's SVM interface: send `zgrep HSA_AMD_SVM /proc/config.gz`, or the same of `/boot/config-$(uname -r)` |
| A memory fault (`VM_L2_PROTECTION_FAULT` in `dmesg`), or wrong values in some weight types while Q4_K is right | loads at odd addresses, which rely on ROCm's unaligned mode |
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
