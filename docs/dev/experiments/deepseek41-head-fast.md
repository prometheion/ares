# DeepSeek-V4.1 fast output head kernel (Phase 4, 2026-12-25)

Status: implemented, opt-in, **not yet measured on the GPU** (the GPU is owned by another
agent). Base `c5ccb79`, branch `ds4/plan-head`.

## Target

From the decode trace in `deepseek41-decode.md`: `output.weight` is Q6_K `[5120, 129280]`
(542,976,000 bytes), and `ares_ds4_mv_precise_q6_K` takes 8.723 ms of the 9.2 ms head
(62 GB/s effective, 1.324 GFLOP in double). Its SASS loop executes the generic per-value
`AresWeight<14>` decoder once per value: five scalar loads (ql, qh, scale, d, x), two `I2F`,
two `FMUL`, `F2F`, and one `DFMA` per weight, about 53 instructions per weight step, with
the ql/qh/scale/d bytes reloaded for each of the eight values a lane takes from every
256-value block.

## Change

`ares_ds4_mv_precise_q6_K_fast` (CUDA, `ds4.cu`), behind `ARES_DS4_HEAD_FAST=1` in the
model runtime. Only the single-row output head of a Q6_K matrix uses it; other head types,
other precise products and batched verification stay on `matvec_precise`, and the flag is
off unless the value is exactly `1`.

- A warp still owns one output row and lane `l` owns the same columns
  `e = l, l + 32, l + 64, ...` in the same order.
- Each 210-byte Q6_K block is staged once per warp in 224 bytes of shared memory: aligned
  16-byte chunks wholly inside the block are read with `LDG.128` (`ares_ld_stream_v4`,
  `L1::no_allocate`), and the at most 14 head/tail bytes before and after them with 2-byte
  loads. No load reads outside the block, so the first and last block of a matrix need no
  special case and any 2-byte-aligned weight pointer works.
- Each lane decodes its eight values of the block from the staged `ql`, `qh`, eight scale
  bytes and `d` once, then runs the same double accumulation `acc += double(w) * double(x)`
  in the same order; the same `ares_ds4_warp_sum_d` XOR tree (16, 8, 4, 2, 1) reduces it.
- The weight arithmetic is the present decoder's:
  `(d * float(scale)) * float(code)` in f32, then widened. The double product contracts to
  the same `DFMA`, so every output row is **bit for bit** the generic precise kernel's.

No per-device or per-model constant is compiled in: the block geometry and staging layout
are fixed by Q6_K, the occupancy and launch shape (8 warps, one row per warp) are the
existing precise kernel's, and flag/weight-type checks are made by the caller.

## Tests

- `crates/quant/tests/q6_k_fast.rs` (host, no GPU): mirrors the staging and decode and
  checks all 2-byte block alignments (offsets 0, 2, ..., 14) against
  `ares_quant::dequantize` bit for bit, and checks the lane-ordered double dot at 1, 2, 5
  and 20 blocks.
- `crates/cuda/tests/ds4.rs::precise_q6_fast_matches_precise_bit_for_bit` (GPU):
  compares the new kernel against `matvec_precise` bit for bit at widths 256..5120, rows
  1..17, weight pointer offsets 0 and 2, and checks shape/alignment refusals.
- `crates/model/src/deepseek41/runtime/part.rs::precision_classes_tests::parses_head_fast_only_as_one`.

## GPU measurement plan

No GPU test or benchmark has been run in this change. Run on the quiet machine with the
seeded expert profile (`/tmp/ares-plan-gpu/data/expert-profile-ds4.bin` as
`9f1b8f1e5e3e60c3445e4edd3546b39d.experts`), fresh cache per server, one server process at
a time, stopped by its PID, no router, no drafter.

Gate 0 A/B/B/A (parent `c5ccb79` = A, branch with `ARES_DS4_HEAD_FAST=1` = B), 4K EN/DE/code
prompts, 256 greedy tokens, `ARES_DS4_BREAKDOWN=1`:

```sh
# A, parent binary (no ARES_DS4_HEAD_FAST)
ARES_DS4_BREAKDOWN=1 RUST_LOG=info,ares_ds4_breakdown=debug \
  /path/to/parent/ares --model <GGUF> --cache <fresh-seeded-cache> --ram 50G \
  --row-cache 256M --context 131072 --parallel 1 --batch-size 1024 --ubatch-size 1024 \
  --devices 0 --backend cuda --drafters none --host 127.0.0.1 --port 18083

# B, branch binary
ARES_DS4_HEAD_FAST=1 ARES_DS4_BREAKDOWN=1 RUST_LOG=info,ares_ds4_breakdown=debug \
  /path/to/branch/ares --model <GGUF> --cache <fresh-seeded-cache> --ram 50G \
  --row-cache 256M --context 131072 --parallel 1 --batch-size 1024 --ubatch-size 1024 \
  --devices 0 --backend cuda --drafters none --host 127.0.0.1 --port 18083
```

(Same with the existing `/tmp/ares-plan-p0/run_phase0.py` runner, adding
`ARES_DS4_HEAD_FAST=1` to the B pass; `/tmp/ares-plan-p0/run_trace.py` for the head span
with `ARES_DS4_TRACE=1`.) Expected: the three 256-token token hashes equal the parent's
bit for bit; `head`/`head_out` span falls from ~8.72 ms (FP64 floor 3.15 ms for this
matrix); pass 5% median tok/s in two of three prompts and no prompt more than 3% slower,
otherwise keep off.

Gate 1 (10 fixed prompts, 128 greedy tokens, `gate_prompts.json`, default q8 and
`ARES_DS4_F32_CLASSES=q_a,shared` with `ARES_DS4_CPU=0` as needed):

```sh
# parent: same command without ARES_DS4_HEAD_FAST
ARES_DS4_HEAD_FAST=1 /path/to/branch/ares --model <GGUF> --cache <fresh-seeded-cache> \
  --ram 50G --row-cache 256M --context 131072 --parallel 1 --batch-size 1024 \
  --ubatch-size 1024 --devices 0 --backend cuda --drafters none --host 127.0.0.1 --port 18083
# or the existing Gate 1 driver (sixth argument is extra K=V;K=V env):
python3 /tmp/ares-plan-p0/run_gate1.py <tag> /path/to/branch/ares none 128 ARES_DS4_HEAD_FAST=1
```

Expected: all 10 128-token hashes are identical to the parent run, 10/10 coherent, and
the GPU bit-identity test passes:

```sh
ARES_TEST_CUDA=1 cargo test -p ares-cuda --test ds4 precise_q6_fast_matches_precise_bit_for_bit -- --test-threads=1
```

If any hash differs, the claim of bit identity is false: stop and record the first
divergence instead of promoting the flag.

## Update 2026-12-25

The branch was merged into `ds4/dspark` at `7b3f82c` together with the f64-silu CPU audit,
Phase 3 observe and the CostModel/workers changes. The `release-local` build at `7b3f82c`
took 145 s and includes the opt-in kernel. Host tests `cargo test -p ares-quant --test
q6_k_fast` pass (2 tests); the GPU bit-identity test and the Gate 0/Gate 1 A/B above are
still pending after a host reboot. The durable benchmark harness is
`/home/iris/Documentos/ares-bench/` (the `/tmp/ares-plan-p0` paths referenced above no
longer exist). The flag remains off and unmeasured on the GPU.
