# Turing: what to run on a Turing card

Ares builds for Turing (compute capability 7.5: RTX 20, GTX 16, T4, Quadro RTX) with paths of
its own where the kernels use what Turing lacks of Ampere (#26; how they work:
[architecture/devices.md](architecture/devices.md), "Turing").

| | State |
| --- | --- |
| Correct | held to the reference on an RTX 4070 and an RTX 3060, in a test build that compiles the Turing paths for those cards |
| Built | all 20 modules, the server, the tests and the benches build for sm_75 |
| Run on a Turing card | no suite or bench ever (a tester's RTX 2080 Ti served Flash-Next, [#26](https://github.com/prometheion/ares/issues/26); the report names no backend) |
| Tuned | not at all |

This page is for someone with a Turing card. One script does the work: whether the kernels compute
right, how fast each one is against what the card can do, and where the time of a model goes. 75
joins `TESTED` in `crates/cuda/build.rs` when the suites pass on such a card.

## Run it

You need Linux, Python 3.11 or newer and what Ares needs to build
([quickstart.md](../user/quickstart.md)). Close what uses the card.

```sh
python3 tools/turing-kit/run.py --plan               # what it does, how long, where it writes
python3 tools/turing-kit/run.py --short              # first: about 10 minutes after the build
python3 tools/turing-kit/run.py --model <file.gguf>  # then everything
```

The last line names one zip to send. Without `--model` the script names files that fit the card; it
downloads none.

| Stage | What it does |
| --- | --- |
| `facts` | card, driver, toolkit, PCIe link, CPU, RAM, commit |
| `build` | server, benches and tests for class 7.5 only (`ARES_CUDA_ARCHS=75`), and whether every module has its machine code |
| `correct` | every suite of `ares-cuda` for Turing, then those of `ares-model` that run kernels on made-up models (what is left out: below), then `ares --self-check quick`. A test that fails runs once more alone, since a kernel that faults takes the tests after it with it |
| `benches` | what the card can do at most (`tools/turing-kit/peak.cu`: int8 and f16 products, reading VRAM), then every bench of `crates/cuda/examples` that times a kernel Turing runs |
| `model` | a long prompt and a long reply, one at a time and without drafts: the step profile, the kernels' shares (`nsys`), the counters of the heaviest ones (`ncu`) |
| `strata` | the same file and prompts on Ares and Strata in turn (A B B A), without drafts on both sides, with `--strata <its folder>`. The table says so if Strata drafted all the same |
| `pack` | `table.md` (kernel, time, GB/s or TOPS, share of the peak), `kernels.md` with every case, and the zip. It also runs after a stage that had to stop |

- **Stages alone:** `run.py benches pack`. Everything goes into `turing-kit` in cargo's target folder.
- **Stopped?** The same command goes on: what is done for the same sources is not run again, `--again
  <name>` runs one anew.
- **Left out of `correct`:** suites that need a real drafter or projector file (`dflash`,
  `qwen3vl_device`; `ares-cuda`'s `dflash` and `tower` test those kernels) or two cards
  (`qwen35_mtp_runtime`), and those that test how requests are served or how the kernels are called
  (`qwen35_decisions`, `qwen35_wire`, all of `ares-gpu` and `ares-runtime`).
- **A failure** is kept with its output and the run goes on. It is worth more than a fast kernel.
- **Two failures are known** with the Turing paths, on newer cards too. Others would be news.
  - `qwen35_device`'s `a_draft_window_and_its_commit_equal_the_direct_steps` in 8 of 20 runs, with
    `Fast:` and numbers up to 0.105 against a limit of 0.1. The likely cause, not proven: one row and
    a window take different kernels, by what was measured at load, and those round differently.
    Without the Turing paths the numbers reach 0.093. Larger numbers, or `Exact:`, would be a fault.
  - `qwen4_dense_mtp`'s
    `the_dense_pipelines_block_drafts_what_the_reference_drafts_after_the_models_steps` in every run
    (10 of 10, and 0 of 10 without the Turing paths): at `prompt 191, cell 200, link 3` one draft of
    32 is another than the reference's, 0.261 of the logits' RMS behind it against a limit of 0.1.
    The cause is not known. A draft is verified by the model, so a wrong one costs time, not text.
- **Other branches:** the script takes each bench's options from the checkout, so it runs on
  `dev/0.2` too.
- **The zip** has no user name, host name, serial number, key or token, and of a folder only its last
  part. Look into it before you send it.
- **`ncu` needs a right** most systems give to root only. Without it that part is skipped. The driver
  option `NVreg_RestrictProfilingToAdminUsers=0` opens it; the script does not change it.
- **No Turing card?** `--test-build 89` builds the Turing paths for another class and runs the same
  there (`ARES_CUDA_TURING_PATHS=1`): a check of the script and of the results, not of the speed.

## By hand

One suite or one test, with its whole output (the variables: [README.md](README.md#tests)):

```sh
ARES_CUDA_ARCHS=75 ARES_TEST_CUDA=1 cargo test -p ares-cuda --test layers -- --test-threads=1 --nocapture <test>
```

With `ARES_TEST_QWEN4_35B` or `ARES_TEST_FLASH_NEXT` set to a file, the script's `correct` also runs
`qwen4exp_real` on it.

A kernel's source lines, for a bench that shows it slow (one bench loads faster than a server):

```sh
ncu -k regex:'ares_mmr_' --filter-mode per-launch-config -c 1 --set full -o layout-kernels \
    target/release/examples/prefill_bench --types q4_K --rows 1024
```

## The likely levers

What was replaced on Turing was chosen to be right, not fast.

| Lever | Now | What could beat it |
| --- | --- | --- |
| Copies in place of `cp.async` (`ares_turing_copy16`, `kernels/turing.cuh`) | a copy waits for its load before the thread goes on, so the double buffering of the weight kernels (`mm.cuh`, `mmr.cuh`), the many-row experts (`expertrows_*.cuh`), attention (`attn_kernel.cuh`, `attn_prompt.cuh`), `q4_fused.cuh` and the image tower overlaps less | loading the next tile into registers before the current one's products and storing it after them, the usual Turing form (llama.cpp's `mmq.cuh`) |
| Products of two and four smaller `mma` | f16 products with f32 sums run at half the rate of f16 sums on GeForce Turing, as on Ampere; the rate probe of `Kernels::load` measures it on the card and the log says it | |
| Shared memory: 64 KiB a block and a multiprocessor (Ampere and Ada: 99 and 100) | the large shape of the f16 weight kernels does not fit, so its rows go to the medium shape, one block a multiprocessor in f16; attention at head size 256 takes chunks of 16 cells (`AttnShape::layout`) and cuts wide windows' items into items of 16 vectors, each reading K and V again | tiles chosen for 64 KiB |
| Registers | at head size 256 the prompt kernel and Decode16 spill 16 and 32 bytes of stack a thread on sm_75 (8 and 0 on sm_86); `cuobjdump -res-usage` on a module's fat binary lists them | |
| Threads: 1024 a multiprocessor (Ampere GeForce: 1536) | fewer blocks per launch at once; what is measured at load (the prompt kernel's blocks, the chunked delta rule's widths) adapts, the fixed shapes do not | |
| The chunked delta rule | off by default on Turing, as on every class it was not timed on (`DELTA_CHUNK_CLASSES` in `crates/cuda/src/layers.rs`) | `layers_bench` times it against the row walk |
