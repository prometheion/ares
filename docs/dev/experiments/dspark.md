# Experiments: DSpark drafter for DeepSeek-V4.1

Measurements of the DSpark block drafter (`dflash` GGUF variant with hyper-connections, Markov
head and confidence head) on DeepSeek-V4.1-Flash-1214 UD-IQ1_S. The architecture and the code are
in [`../architecture/speculation.md`](../architecture/speculation.md) ("The DSpark drafter").
These are dated logs, not kept current: each names its build and machine.

**Machine.** NVIDIA RTX 2080 Ti, 22 GB modified card (Turing sm_75, CUDA 13.5), one device, 62.7 GiB
host RAM, `--ram 53G` (52.59 GiB RAM expert tier), host load about 1 to 5 in the quiet runs, router
service active but backend unloaded during the standalone runs. Model:
`DeepSeek-V4.1-Flash-1214-UD-IQ1_S-00001-of-00005.gguf` (216.98 GiB, 40 layers, 384 routed experts,
6 used, IQ1_S experts). Drafter: `DeepSeek-V4.1-Flash-1214-DSpark-MRE-IQ2_XXS.gguf`
(4,139,505,728 B, 3 blocks, 128 experts, 3 routed per block, IQ2_XXS experts, Q6_K/Q8_0 dense,
BF16 Markov tables). Server: `debug` build with `ARES_CUDA_ARCHS=75`, `--context 131072
--parallel 1 --batch-size 1024 --ubatch-size 1024 --backend cuda`, no explicit `--vram` (automatic
reserve), fresh caches unless noted. All prompts raw `/v1/completions`, greedy (`temperature=0`).

## What the model is (from the real file and the references)

- 3 DeepSeek-V4 blocks with single-pass hyper-connections (4 streams, 20 Sinkhorn iterations), a
  sliding-window attention over one shared 512-value K/V row and a 128-expert MoE (`sqrt(softplus)`
  router, top-3, scale 1.5, clamp 10) plus one shared expert.
- Target taps are the mean of the 4 hyper-connection streams entering layers 37, 38, 39, fused by
  `fc.weight` (15360 -> 5120) and `enc.output_norm`; each block's ring is seeded by `attn_kv`,
  `attn_kv_a_norm`, RoPE (last 64 of 512) and FP8 rounding.
- Block input for `sample_from_anchor=true` is `block_size=5` rows `[anchor, noise x4]`, noise
  token 128799 (`mask_token_id`); the block pass always computes all 5 rows and returns up to 5
  drafts. After the blocks: final collapse (last FFN pre, no norm) feeds the confidence head; the
  normalized hidden feeds the target output head, plus a per-position Markov bias
  `markov_w2 @ markov_w1[prev]`; `prev` starts at the anchor and then follows each drafted token.
- Reference for validation: Project Maya `tools/ds4/dspark_ref.py` and llama.cpp
  `src/models/dspark.cpp`. The Ares CPU reference is `ares_model::dspark::Reference`; the GPU test
  `deepseek41::runtime::dspark::tests::the_device_draft_matches_the_reference_on_the_real_file`
  passes on the real file (seeded rings and 5-row draft; Markov tokens exact, hidden/confidence
  within 3.9e-5 with f32-exact experts).

## Draft pass cost (warmup `dflash by drafts`, ms per pass for 1..5 drafts)

| Build | 1 | 2 | 3 | 4 | 5 | Notes |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| First functional run, 5-draft server | 100.3 | 148.2 | 208.3 | 254.5 | 300.6 | Markov BF16 dot loop on host, unbatched per-row products |
| Markov on device + batched dense/expert products, fast q8 experts | 21.4 | 21.1 | 25.2 | 25.6 | 26.6 | host `markov_w2` copy removed, products grouped by `n_batch` |
| Same with f32-exact expert products (chosen) | 35.1 | 35.3 | 37.1 | 40.3 | 41.3 | exact draft oracle; IQ2_XXS experts via `matvec_exact` |
| 5-draft build after merge `origin/main` and policy/memory changes | 31.1 | 33.3 | 35.9 | 38.3 | 40.8 | `markov_w1` left host-side |

The dominant initial cost was the host Markov loop (`129280 x 256` BF16 dot per drafted token),
not the block forward. The pass is dominated by the 5 trained rows of the block/attention and the
expert products once Markov is on device; trimming the number of returned drafts does not reduce
the block pass below `block=5` rows. For requested counts below 5, output norm/head/markov loop and
logits staging skip rows past the requested prefix (output-identical for returned tokens).

## Acceptance and speed

Raw completions, 24 to 678 generated tokens, same binary pair within each row; acceptance is from
`request_drafts_source`/`request_drafts` (model drafts; n-gram drafts are separate).

| Run (2026-12-24) | Build / prompt | Generated | tok/s | Acceptance | Token hash / text |
| --- | --- | ---: | ---: | --- | --- |
| First functional, EN | 5-draft DSpark, "Explain why the sky is blue..." | 24 | 3.63 | dflash 4/16 (all sources aggregate 4/16) | coherent Rayleigh text; fresh cache |
| First functional, DE | 5-draft DSpark, "Erkläre kurz, warum der Himmel blau ist..." | 24 | 7.55 | 8/8 (100 %) | `## 4.1.2.2...` (default q8 trunk loop, not DSpark) |
| Draft acceleration A/B, EN | no drafter | 24 | 5.60 | - | `b13b8523b3c26d25` |
| Draft acceleration A/B, EN | 5-draft DSpark, serial verify | 24 | 3.33 | dflash 9/15, ngram 2/3, total 11/27 | `b13b8523b3c26d25` (exact same text) |
| Draft acceleration A/B, France | no drafter / DSpark | 24 | 5.57 / 3.03 | dflash 3/11 (pos0 3/9, pos1 0/2) | `6f63b6e4f5a5e39a` both (exact same text) |
| Router test, 5 drafts | DSpark, chat prompt | 644 | ~5.81 | 7/32 (21.9 %), 17 drafted windows of ~636 decode steps | prompt 3010 tokens |
| Router test, cap 3 | DSpark capped at 3 drafts | 678 | 5.95 | 64/70 (91.4 %), 41 drafted windows of ~613 decode steps | prompt 8595 tokens at 93.02 tok/s; cap 3/test log context differs from the 5-draft row |
| Router test, cap 3 warmup | draft pass | - | - | - | draft 1/2/3 = 34.0/36.9/36.9 ms |
| Policy/memory/batch test, EN | no drafter | 24 | 7.15 | - | `0d96f7a83d074eb2` ("AI assistant..." loop from q8) |
| Policy/memory/batch test, EN | DSpark, serial verify (`ARES_DS4_NO_VERIFY_BATCH=1`) | 24 | 5.92 | dflash 0/1, ngram 2/3 | `0d96f7a83d074eb2` (exact same text) |
| Policy/memory/batch test, EN | DSpark, batched verify opt-in | 24 | 5.39 | 0/3 | `ea84d5a34bcb8aaf` ("Avav" vs "AI assistant"; **output differs, opt-in only**) |

Fitted no-draft cost from the 5-draft and cap-3 router runs under serial verification:
`T_single ~ 161 ms/token` (6.20 tok/s), serial verify `T_v ~ 179 ms/row`, draft pass
`D ~ 41 ms`. For `n` drafts with conditional acceptance `p_i` and prefix reach `R_i`, expected
tokens per window is `1 + sum R_i` and cost per token is
`((1+n) T_v + D) / (1 + sum R_i)`; even at 100 % acceptance that is `T_v + D/(1+n) > T_v`.
The runs agree within 0.1 s: cap-3 had six rejected rows, 41 draft passes and 111 verify rows
overhead ~4.6 s on 113.8 s total; 5-draft had 25 rejected rows, 17 passes and 49 verify rows
overhead ~5.6 s on 109.5 s. This is why 5 versus 3 drafts looked similar and why serial verify
cannot beat no drafting.

## Bottlenecks found and ranked

1. **Serial verification (~179 ms per row, vs ~161 ms normal decode).** Every non-direct verify
   window runs row-by-row through `enqueue_row` with per-row full slot snapshots. Draft rows cost
   about the same as normal decode rows, so accepted drafts save nothing; rejected rows and the
   draft pass are pure overhead. Estimates from code and the kernel measurements: expert-store
   waits / RAM-SSD-VRAM bytes ~50-70 %, dense+shared+resident expert compute ~11-20 %, exact
   attention+indexer ~14-18 %, router/selection host syncs and launch gaps ~5-11 %, snapshots
   <1 % (full slot extent ~10.25 MiB/row). Attention `attn_exact` alone was measured ~559 us per
   layer at 640 visible cells (`deepseek41-attention.md`); 38 layers ~22 ms/row.
2. **Draft pass 41 ms, fixed for 5 block rows.** Was 300 ms because of host Markov; fixed. For
   counts below 5, outputs for unused rows can be skipped, but the non-causal 5-row block forward
   remains. This is not worth optimizing further until verify marginal cost drops below ~140 ms.
3. **Policy/pricing was mispricing multi-row verify windows.** Block drafters had bar/`passes`
   bookkeeping even though `ends_chains_by_bars()==false`; chain length was chosen before the
   confidence head existed; `Estimate::Mean` took the minimum sample and reused hot-token-0 load
   probes, making 4..16-row windows look ~225-232 ms almost flat. Fixed: `passes=(1,1)`, full
   allowed block offered then trimmed by calibrated confidence (raw probability prior for sparse
   bins), shape-separated load probes, plain mean prices, and INFO logs per source/position.
   Expected recovery on these runs ~4-5 %; GPU A/B after this merge not yet run.
4. **Acceptance of IQ2_XXS DSpark is modest at position >0.** Position 0 accepted 60-75 % in
   EN tests, later positions 0-33 %; the real DE run accepted 8/8. This is model quality, checked
   against the CPU reference (not a tap/ring/geometry bug). Greedy draft chain is used; no trees,
   no draft vocab/sampling.
5. **DSpark in VRAM costs trunk expert slots.** 3.86 GiB of DSpark weights+scratch reserve in VRAM
   reduces trunk expert slots from ~10.4 GiB to 6.22 GiB (without drafter) or 6.43 GiB (pre-merge
   profile accounting). `markov_w1` (63.1 MiB) is dead in VRAM and now stays host-side; DSpark
   pinned staging (3.55 MiB) is counted in fixed pinned RAM. Moving IQ2_XXS experts to host RAM
   was analysed but not implemented: a 15-slot workspace 130.5 MiB holds one block's unique
   experts; uploading 24-45 unique experts (209-392 MiB) costs ~17-37 ms per draft pass at
   10-15.75 GB/s, while freeing 3.13 GiB VRAM (~+11 slots/layer) and losing ~11.7 RAM-tier slots
   when the host copy is charged to `--ram`. Net cached expert count changes little; A/B at depth
   is required before adopting.
6. **DSpark rings are not in prefix-cache checkpoints.** A restored sequence may propose stale
   drafts (rejected by exact verification), so output stays exact but acceptance after cache
   restore may be zero. Not fixed yet.
7. **Batched decode-exact verification changed the real output.** The implemented path
   (`runtime/part/verify.rs`, opt-in with `ARES_DS4_VERIFY_BATCH=1`) batches dense/router/shared/HC
   projections with `n_batch=rows` and leaves attention/compressor/indexer/routed experts
   row-ordered, rebuilding rollback snapshots from window/pending deltas. Host tests pass and it
   compiles, but the real 24-token EN run changed the token hash (`ea84d5a3...` vs `0d96f7a8...`)
   and accepted 0/3 drafts. Default is the serial path until the parity bug is found (suspects:
   per-row rollback snapshot reconstruction from deltas, or a batched-product layout/index
   difference that is not bit-identical in practice). Do not use it for claims of gain yet.

## Changes by commit (ds4/dspark)

- `25ff39c`, `f0d873b`: DSpark GGUF parser/78-tensor table, CPU reference, `hc_mean` and
  `dspark_attn` CUDA kernels; GPU draft-vs-reference test.
- `af58518`, `85be564`, `ffb813c`: DSpark file classification, `--drafters FILE` loading, VRAM
  planning, drafts-only runtime, serial verify windows, rollback/commit.
- `26c43ce`: GPU Markov bias, batched dense/expert products, f32-exact expert choice; draft pass
  300.6 -> 41.3 ms.
- `b9d6859`, `0b321d1`: temporary cap at 3 drafts (tested), then restored to 5.
- `b999684`: merge `origin/main` (`#506`-`#512`), including prompt-cache slow-drive reliability
  and store safety; cache tests 84 OK.
- `bccbc61`, `845745f`, `cc0288f`: per-source/per-position draft telemetry, block-drafter policy
  and confidence prior, total `draft_rows`, shape-separated prices and plain-mean estimate.
- `367410b`: `markov_w1` host-side (saves 63.1 MiB VRAM), DSpark pinned staging accounted,
  output/head trimming for requested draft prefix, debug expert telemetry.
- `5b5cdce`, `fc7917f`, `6668648`: opt-in batched decode-exact verification and its temporary
  gate after the output difference was measured; serial verify remains default and exact.
- `cf8d94b`: cache test format after merge.

## Checks run

- Host: `cargo check` for ares-model/ares-runtime/ares-sched/ares-server with
  `ARES_CUDA_ARCHS=75`; `cargo fmt --all --check`; `cargo test -p ares-model --lib
  deepseek41::runtime::` 65 OK; `dspark::` 3 OK; `ares-runtime cache::` 84 OK;
  `python3 tools/check-doc-links.py`.
- GPU: `ARES_TEST_CUDA=1 ARES_TEST_DSPARK_FILE=... cargo test -p ares-model --lib
  deepseek41::runtime::dspark::tests::the_device_draft_matches_the_reference_on_the_real_file`
  1 OK (4.8 s).
- Real server A/Bs as in the table above; no `--vram` forced (18.03 GiB VRAM taken, 1.87 GiB
  free at load; 6.22 GiB trunk expert slots; RSS ~52 GiB).

## Next

1. Fix or replace the batched verify path while proving per-row bit equality to the serial row
   path on the real model (first compare window hidden states/state snapshots on one card), then
   A/B A/B the server.
2. If batching cannot make verify rows cheaper, reduce verified rows via calibration and price
   accurate multi-row windows; only then consider moving DSpark experts to RAM/SSD or caching
   their unique experts across passes.
3. Include the DSpark ring in prefix-cache checkpoints for acceptance after cache restore.
