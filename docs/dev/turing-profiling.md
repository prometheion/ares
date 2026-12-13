# Turing: what to run on a Turing card

Ares builds for Turing (compute capability 7.5: RTX 20, GTX 16, T4, Quadro RTX) with paths of
its own where the kernels use what Turing lacks of Ampere (#26; how they work:
[architecture/devices.md](architecture/devices.md), "Turing"). Those paths were held to the
reference on an RTX 4070 and an RTX 3060 in a test build that compiles them for those cards, and
their sm_75 machine code was compiled, but nobody has run it on a Turing card, and nothing of
them is tuned. This page is for someone with a Turing card: first whether it computes right,
then where its time goes. 75 joins `TESTED` in `crates/cuda/build.rs` when the suite passes on
such a card.

## Build

```sh
export ARES_CUDA_ARCHS=75          # or 75,86,89,120 beside the other classes
cargo build --release -p ares-server
# sm_75 code in every module (the build script writes them to target/release/build/ares-cuda/<hash>/out/)
find target/release/build -path '*ares-cuda*' -name '*.fatbin' -exec cuobjdump -lelf {} +
```

The build warns that 7.5 is untested. The load log names the device as
`Turing (7.5, RTX 20, GTX 16), the kernels' Turing paths (untested on a Turing card)`.

## Correctness first

Run the tests one card at a time, each with `--test-threads=1` (the variables are in
[README.md](README.md#tests)). In this order, since each one leans on the one before:

1. `ARES_TEST_CUDA=1 cargo test -p ares-cuda --test gpu --test prefill --test layout --test mmvq
   --test mmvq_two --test layers -- --test-threads=1`: the weight kernels against the CPU
   emulation (the `cp.async` stand-ins and the products of two and four smaller `mma`), the
   layer kernels with the chunked delta rule (its products in f32 and its ring without
   `mbarrier`).
2. `... --test attention --test experts --test expert_rows --test q4 --test sampler --test tower
   --test mesh_merge`: the attention in every shape Turing holds (at a head size of 256 the
   planner cuts the items of Decode48 and Wide64 into Decode16's and the prompt kernel takes 64
   vectors), the experts, the qwen4exp kernels, the sampler and the image tower.
3. With `ARES_TEST_QWEN35_0_8B` and `ARES_TEST_QWEN35_CAPTURE` named: `cargo test -p
   ares-model --test qwen35_device --test qwen35_device_runtime` (a dense model end to end
   against the reference). The capture is what llama.cpp computes for the 0.8B, block by block,
   made on the CPU by `crates/model/tools/capture` ([its README](../../crates/model/tools/capture/README.md), about 0.8 GB). Without it every
   test of `qwen35_device` and four of `qwen35_device_runtime` return at once and report `ok`
   with nothing run: with `-- --nocapture`, no line may say `skipped: set ... to run this
   test`. Then, with `ARES_TEST_QWEN4_35B` (and `ARES_TEST_FLASH_NEXT` where it fits): `--test qwen4exp_device
   --test qwen4exp_gpu --test qwen4exp_real`.
4. `ares --self-check quick` with a models directory: the 0.8B against the CPU reference on the
   card, and a summary to send.

A test that fails is worth more than a fast kernel: send its output first.

## Where the time goes

Serve one model at a time on the card, with nothing else on it:

```sh
target/release/ares --model Qwen3.5-0.8B-Q4_K_M.gguf --devices 0 --port 8000 --step-profile 64
target/release/ares --model Qwen3.8-27B-UD-IQ2_XXS.gguf --devices 0 --port 8000 --step-profile 64
target/release/ares --model Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf --devices 0 --ram 24G \
    --port 8000 --step-profile 64
```

Then send one long prompt (8000 tokens or more) and one answer of 500 tokens with
`temperature: 0`, and keep the log: the request's timings and the step profile's lines say how
long a prompt step and a decode step take and how much of it is the host's.

For the kernels, record the same two requests with Nsight Systems and then look at the
heaviest kernels with Nsight Compute:

```sh
nsys profile -t cuda,nvtx --cuda-graph-trace=node -o turing-decode \
    target/release/ares --model <model> --devices 0 --port 8000
# send the requests, stop the server with Ctrl-C
nsys stats --report cuda_gpu_kern_sum turing-decode.nsys-rep > kernels.txt

ncu --target-processes all -k regex:'ares_(mm_|mmr_|attn_|er_|delta_chunk)' -c 40 \
    --set full -o turing-kernels target/release/ares --model <model> --devices 0 --port 8000
```

The decode step runs as a CUDA graph: `--cuda-graph-trace=node` shows its kernels one by one.

## The likely levers

What was replaced on Turing was chosen to be right, not fast:

- **The copies in place of `cp.async`** (`ares_turing_copy16` in `kernels/turing.cuh`). A copy
  now waits for its load before the thread goes on, so the double buffering of the weight
  kernels (`mm.cuh`, `mmr.cuh`), the many-row experts (`expertrows_*.cuh`), the attention
  (`attn_kernel.cuh`, `attn_prompt.cuh`), `q4_fused.cuh` and the image tower overlaps less.
  Loading the next tile into registers before the current one's products and storing it after
  them is the usual Turing form (llama.cpp's `mmq.cuh` does that).
- **The products of two and four smaller `mma`**: the f16 products with f32 accumulation run at
  half the rate of those with f16 accumulation on GeForce Turing as on Ampere; the rate probe of
  `Kernels::load` measures that on the card and the log says it.
- **Shared memory**: 64 KiB a block and 64 KiB a multiprocessor (Ampere and Ada: 99 and 100).
  The large shape of the f16 weight kernels does not fit and its rows go to the medium shape,
  which holds one block a multiprocessor in f16 on Turing; the attention at a head size of 256
  takes chunks of 16 cells (`AttnShape::layout`) and cuts the items of wide windows into items of
  16 vectors, each reading K and V again. Tiles chosen for 64 KiB could beat both.
- **Registers**: at a head size of 256 the prompt kernel and Decode16 spill more on sm_75 (16
  and 32 bytes of stack a thread) than on sm_86 (8 and 0); `cuobjdump -res-usage` on a module's
  fat binary lists them.
- **Threads**: a Turing multiprocessor holds 1024 threads (Ampere's GeForce cards 1536), so the
  blocks a launch keeps at once are fewer; what is measured at load (the prompt kernel's blocks,
  the chunked delta rule's widths) adapts, the fixed shapes do not.
- **The chunked delta rule** is off by default on Turing, as on every class it was not timed on
  (`DELTA_CHUNK_CLASSES` in `crates/cuda/src/layers.rs`): `layers_bench` times it against the
  row walk.

## What to send back

- the card, its driver, the CUDA toolkit and the commit;
- the output of every test that failed, or the summary that all passed;
- the self-check's summary;
- the load log and the request timings with the step profile, per model;
- `kernels.txt` and the Nsight Compute report of the heaviest kernels.
