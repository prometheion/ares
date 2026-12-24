# DeepSeek-V4.1 decode: Phase 3 implementation slice (2026-12-24)

Status: code and host checks only; no GPU or SSD measurements were run in this worktree.
Branch `ds4/decode-phase3`, base `cbd3ef6`. This file is a handoff note and does not
replace the running Phase 0/1/4 measurements in `deepseek41-decode.md`.

## Predicted read-ahead (`ARES_DS4_PREFETCH=1`, opt-in, default off)

The decode row predicts the routers of the next one or two layers after each layer's
router has run:

- The prepared activation row of the current layer's router (the FFN input after the
  layer's attention) is multiplied by the next layers' F32 router matrices on the
  device with the existing `ExpertKernels::logits_rows` kernel.
- The logits go to a small device buffer, are copied to page-locked staging with one
  stream event, and the host ranks them with the same DeepSeek-V4.1 rule as the host
  router (`sqrt(softplus(logit)) + bias`, largest first, lower index on ties).
  The prediction uses the F32 router logits kernel rather than the exact f64
  `matvec_precise` product, so a near tie can name a different pick.
- The picks, plus the previous decode token's router picks for each layer, go to
  `ExpertStore::ahead`. `ahead` is the store's decode read-ahead: it names experts no
  tier holds, reads only into unused RAM-tier room (`Want::Spare`, never evicting a
  member the step needs), is bounded by the reader's prefetch room and bytes per step,
  and starts reads only at classes where at least half of past predictions were picked
  (`expert_store/ahead.rs`). Prediction is fed only to the RAM tier; decode's
  `route_row` consumes the RAM tier, not transit staging.
- Optional stays optional: with the variable unset nothing is allocated, no extra
  kernels run, no host work runs and the decode path is unchanged. The buffers cost
  3072 VRAM bytes and 3072 pinned bytes on this model (`2 * 4 * 384` bytes of router
  logits), counted in `runtime_buffers_bytes_with_logits` and the model's planned
  pinned bytes only when the flag is on. Predictions are skipped on batch steps,
  multi-row steps, replay/skipped rows, pruning (`--expert-prune`) and route priors;
  a failed prediction is logged at debug and the normal decode path continues.
- Warm-up: `ExpertStore::ahead_depth(1, 2)` samples prediction once per eight decode
  steps until a class qualifies, then every step up to the qualified depth. The
  prediction never changes collected tokens or logits.

Breakdown logging (`ARES_DS4_BREAKDOWN=1`, target `ares_ds4_breakdown=debug`) now adds
`predicted_picked`, `predicted_in_file`, `predicted_in_file_picked`, `ahead_wasted`,
`ahead_left`, `ahead_miss_n` and `ahead_miss_sum_ms` per step. Use:

- `predicted_in_file_picked / predicted_in_file`: hit rate of named picks that no tier
  held (the relevant prediction hit rate);
- `predicted_picked / predicted`: hit rate over all named picks, held ones included;
- `ahead_used / ahead_reads`: share of started read-ahead reads then picked.

## Gate 3 commands for the parent (GPU host)

Build with the branch's usual target and `ARES_CUDA_ARCHS=75`. Run the alternating A
B A B pairs on the same machine, fresh `--cache` directory per process, no drafter,
`--ram 50G --context 131072 --parallel 1 --batch-size 1024 --ubatch-size 1024
--devices 0 --backend cuda --drafters none --host 127.0.0.1 --port 18083`, raw
`/v1/completions` greedy prompts in English, German and code at 4K and 32K context,
256 tokens (same text set as the Gate 0/1 prompts). Record
`cut -d' ' -f1-3 /proc/loadavg` for every run.

A (baseline, flag off):

```sh
ARES_DS4_BREAKDOWN=1 RUST_LOG=info,ares_ds4_breakdown=debug <binary> \
  --model <DeepSeek-V4.1-UD-IQ1_S.gguf> --cache <fresh-dir> --ram 50G --context 131072 \
  --parallel 1 --batch-size 1024 --ubatch-size 1024 --devices 0 --backend cuda \
  --drafters none --host 127.0.0.1 --port 18083
```

B (prediction on; add the variable):

```sh
ARES_DS4_BREAKDOWN=1 ARES_DS4_PREFETCH=1 RUST_LOG=info,ares_ds4_breakdown=debug <binary> \
  --model <DeepSeek-V4.1-UD-IQ1_S.gguf> --cache <fresh-dir> --ram 50G --context 131072 \
  --parallel 1 --batch-size 1024 --ubatch-size 1024 --devices 0 --backend cuda \
  --drafters none --host 127.0.0.1 --port 18083
```

Gate 3 checks: SSD wait per token (`wait_file_ms` / `disk_miss_sum_ms`) down at least
40 %, prediction hit rate at least 60 % (`predicted_in_file_picked / predicted_in_file`,
and report `predicted_picked / predicted`), token hashes unchanged against A, and record
`total_ms`, `demand_read_bytes`, `ahead_reads`, `ahead_used`, `ahead_wasted`, `ahead_left`
and load. Measure prediction cost against A as well; the F32 logits kernels run on the
decode stream before the shared expert and its time is outside `gpu_ms` spans.

## Pruning (`--expert-prune`, existing opt-in, default off)

No default or hardcoded pruning was added. The existing dial works on the per-row
decode path: `--expert-prune skip:5` leaves picks from rank 5 (the 5th and 6th of 6)
on when their expert is in no tier and not resident; `router:5` stands in the router's
next best resident/unpicked expert and renormalises weights (`Prune::new`); `similar`
needs a table from `ds4_prune`. `prepare_prune` writes the host mask at the start of a
row from VRAM/RAM slots and loads already on their way; experts that arrive during the
row count from the next step. Batch prefill and verification are disabled when pruning
is on; the public `moe_routed_rows` documentation says the batch path refuses prune,
but its internal guard is the caller's `prune.is_none()` condition (no default change
was made). Pruning changes output by design and needs the Gate 1 prompt set plus
near-tie review before any claim; test `skip:5` and `router:5` separately against A,
with `--expert-prune off` as baseline and an A/B of quality and speed. Do not turn it
on by default from the prompt numbers alone.

## I/O and Engram findings

- Expert reads already issue one read per matrix (gate, up, down) per expert through
  the single `ares-io` reader; each read is widened to whole file blocks and goes into
  a block-aligned slot part, with O_DIRECT wherever the filesystem allows it and
  demand reads ahead of chunked, cancelable, promotable prefetches. No read-path gap
  was found in this slice.
- Verify drive throughput on the target NVMe with the existing bench (no benchmark was
  run here):

```sh
cargo run --release -p ares-io --example expert_bench -- <DeepSeek-V4.1-UD-IQ1_S.gguf> \
  --mib 1024 --depths 1,4,16,64 --queue-depth 32
```

  Check that the output reports direct I/O and the expected alignment, and that one of
  `--depths` reaches at least 2.8 GB/s on the NVMe Gen3 x4 link. `--mixed 4` (or the
  store's real queue depth) checks demand latency beside background prefetches. Record
  the load and whether the drive is shared; earlier machine notes measured about
  2.0 GB/s at depths 2-4 on a btrfs 990.
- Engram: the server default row cache is already 1 GiB
  (`DEFAULT_ROW_CACHE` in `crates/server/src/load/deepseek41.rs`), clamped inside the
  `--ram` hole by `placement::plan_ram`; `log_row_cache_plan` logs the chosen size and
  whether it was cut. Gate 0 measured Engram wait at 0.02 ms/token for EN/DE and
  0.16 ms/token for code with a 1 GiB cache, so no change is needed. If a later run
  shows Engram wait material, raise `--row-cache 2G` only while the log confirms it
  stays inside `--ram` and after checking the expert RAM tier's size; the row cache is
  taken before extra expert RAM slots in the plan.

## Remaining Phase 3 work

- Run the Gate 3 A B A B and SSD bench above; if prediction hit rate is below 60 %,
  inspect `ahead_odds` by distance and place and consider predicting only the next
  layer or adding a device-side bias-aware pick kernel (CUDA already has
  `pick_rows_into_sqrt_softplus`; Vulkan does not yet build it).
- The prediction kernels currently run on the decode stream; if measured cost is
  material, move them to a side stream with an event like the mixture prediction path.
- Extend predictions to multi-row decode/verify rows and a first-layer token table if
  layer 0/1 misses justify it; currently only one-row decode predicts, with previous
  token picks for all layers.
- Run the optional pruning quality/perf A/B (`skip:5`, `router:5`), and verify the
  public batch-path prune refusal if direct callers of `moe_routed_rows` are to be
  supported.
- Verify the NVMe throughput and, only if Engram wait appears, the 2 GiB row cache
  command above.
