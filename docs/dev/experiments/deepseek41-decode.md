# DeepSeek-V4.1 decode kernels: Phase 4 flags (2026-12-24)

Status: code compiling and host checks run; no GPU measurements yet. The worktree is
`ds4/decode-kernels` (base `08fb693`). The parent runs the GPU tests and the alternating
A/B runs before any claim or default change.

## Flags

All four changes are opt-in; the default decode path keeps its previous arithmetic.

- `ARES_DS4_ATTN_F32=1` runs the decode row attention with `ares_ds4_attn_f32` instead of
  `ares_ds4_attn_exact` (`Part::attention`). The new kernel reads the same converted f16
  window ring and selected compressed cells with the same indexing and adds the learned
  sink, with f32 scores, softmax and value accumulation. The runtime keeps the same f64
  `finish_exact` afterwards (inverse RoPE of the last 64 values and `fp8_round(32)`).
  Expected saving from `deepseek41-attention.md`: `attn_exact` is ~559 us/layer at 640
  cells (f64 at 1/32 rate on Turing); the f32 kernel targets ~10-18 ms/token over 38-40
  layers. Output is close to the f64 reference (test tolerance 2e-3) but not bit-identical;
  check the Gate 1 prompts and logits against `ARES_DS4_EXACT=2`.
- `ARES_DS4_OUTPUT_A_GROUPED=1` runs the decode row's grouped attention output projection
  as one `quantize_activations` with `n_batch = output_groups` and one
  `ares_ds4_output_a_grouped_<type>` launch instead of 8 quantize + 8 matvec launches
  (`Part::attention`). Each output tile uses the type's `ares_mmvq_tile`/`ares_mmvf_tile`
  with `n_batch = 1`, so outputs are bit-identical to the separate per-group launches
  (test `output_a_grouped_matches_separate_group_launches_bit_for_bit`). Exact modes and
  backends without the fast matvec keep the old loop. Expected saving: 14 launches per
  layer, ~1.5-2.8 ms/token on Turing at ~5 us/launch (to measure).
- Router on the device is `ARES_DS4_ROUTER_GPU=1`: after the same exact router logits,
  `ares_ds4_router_pick` computes `sqrt(softplus(logit))`, `score + bias`, the top-k by
  descending biased score with lower-index ties, and the f64-summed weights in one block;
  the host copies only `2 * top_k` words (48 bytes at top_k 6) instead of 384 logits and
  skips the host scoring/sort. One synchronize per layer remains (the host decides the
  store misses). The device's f64 `exp`/`log1p`/`sqrt` can differ from the host libm by an
  ulp, so this path is opt-in until its picks/weights and the Gate 1 prompts are checked
  (test `router_pick_matches_host_reference` checks ids and weights within 1e-5). Pruning
  and route priors keep the host path. Expected saving: ~0.5-1.5 ms/token of host work
  and copy; the per-layer sync remains.
- Activated by default (no flag): the decode row path quantizes the layer input `x` once
  into `Frame::act_x` and reuses the prepared row for `q_a`, `kv`, the compressor,
  the indexer projection, the shared expert gate/up and every routed expert gate/up
  (`Part::attention`, `Part::moe`, `Part::select_cells_for_row`). `q_a`/`kv`, the
  compressor's pending and current products, and gate/up pairs use `Kernels::matvec_two`
  where the backend has it (CUDA; Vulkan falls back to two calls reading the same
  `act`), whose outputs are bit-identical to the separate launches
  (`mmvq_two.rs` test). This removes per-layer quantize and matvec launches with no
  arithmetic change; exact modes go through `product_of_prepared` as before.

## Gate 4 checks needed

1. GPU tests: `ares-cuda --test ds4` (new `attn_f32_matches_reference...`,
   `output_a_grouped_matches_separate_group_launches_bit_for_bit`,
   `router_pick_matches_host_reference`), and the existing `ares-model` DeepSeek-V4.1 GPU
   tests.
2. Correctness: the Gate 1 prompts in English, German and code at 4K and 32K context, with
   `ARES_DS4_ATTN_F32=1`, `ARES_DS4_OUTPUT_A_GROUPED=1` and `ARES_DS4_ROUTER_GPU=1`
   individually and together, against the default build. Compare greedy hashes and logits;
   record every token that differs and whether it is a near tie. `attn_f32` is expected to
   move bits (f32 softmax/dot); `output_a_grouped` and activation reuse must be bit-identical;
   `router_pick` must keep the same ids unless a device libm ulp flips a near-tie.
3. A/B: alternating A B A B (one flag at a time) at 4K and 32K, 256 tokens EN/DE/code, no
   drafter, `--ram 50G`, load recorded (`cut -d' ' -f1-3 /proc/loadavg`). Measure ms/token
   and break down attention, dense/shared/expert compute and router wait. Flip each flag to
   default only if its gain is measured and quality holds.
4. Gate 4 target: at least 25 ms/token faster than after Phase 3 with Gate 1 quality.
   Expectations from code/serial numbers: attention f32 ~10-18 ms, activation reuse +
   matvec_two ~1.5-2.5 ms, grouped output_a ~1.5-2.8 ms, router helper ~0.5-1.5 ms. These
   are estimates, not measurements.
