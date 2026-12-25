# DeepSeek-V4.1 decode: Phase 0 breakdown and Phase 4 flags (2026-12-24)

## Phase 0: per-step decode breakdown and Gate 0 (2026-12-24)

Status: measured on the merged `ds4/dspark` (CPU RAM-miss path + decode kernel opt-ins) plus
the breakdown instrumentation. Branch `ds4/decode-p0`, tree state measured: merge `c7201a7`
with the `ares-cuda` Q2_K grouped-projection fix (`881462a`, one kernel instantiation; the
binary built before that commit prints `ares c7201a7`). No drafter, greedy raw completions.

### Instrumentation

Set `ARES_DS4_BREAKDOWN=1` and `RUST_LOG=info,ares_ds4_breakdown=debug` to log one `debug`
line per `Part::enqueue` step to target `ares_ds4_breakdown`. The line carries: device spans
by phase (`dense_ms`, `attn_ms`, `experts_ms`, `head_ms`, `other_ms`, `gpu_ms`,
`unmarked_ms`), host timers (`router_sync_ms`, `select_sync_ms`, `final_sync_ms`),
store `take_stats` deltas (picks, hits, misses by RAM/disk/on-way, reads, uploads, evictions,
demotions, CPU jobs, wait by last source in `wait_cpu/ram/file/way`, transit, ahead,
prediction), `store_spin_ms` (host spin waiting for link misses) and `cpu_wait_ms` (host wait
for CPU jobs), and Engram reader/cache deltas (`engram_ask_ms`, `engram_wait_ms`, requests,
bytes, hits/misses). With the variable off the part records no GPU events, takes no stats
and logs nothing. Device spans are stream event elapsed times around each phase; host sync
timers and `store_spin_ms` overlap GPU work and are not additive to `gpu_ms` or `total_ms`.
Only decode rows are spanned; batched prefill steps show only `final_sync_ms` and stats.

### Machine, build and method

- Machine: AMD Ryzen 7 3700X (8 cores/16 threads), Linux 7.3.9-1-cachyos, 62 GiB RAM; NVIDIA
  GeForce RTX 2080 Ti 22 GB (Turing sm_75, CUDA driver 13.5 / 620.85.02, PCIe 3.0 x16),
  one device, display attached; ~1.1 GiB VRAM held by other processes during the runs.
- Model: `DeepSeek-V4.1-Flash-1214-UD-IQ1_S-00001-of-00005.gguf` (216.98 GiB, 40 layers, 384
  experts, 6 used, IQ1_S experts). Server debug build with `ARES_CUDA_ARCHS=75`.
- Command: `--model <file> --cache <fresh dir> --ram 50G --context 131072 --parallel 1
  --batch-size 1024 --ubatch-size 1024 --devices 0 --backend cuda --drafters none --host
  127.0.0.1 --port 18083`, standalone, one process at a time, stopped by its PID. Two fresh
  processes: default q8 (no `ARES_DS4_EXACT`) and `ARES_DS4_EXACT=2`.
- Prompts: raw `/v1/completions`, `temperature=0`, `max_tokens=256`, one English, one German
  and one code prompt of 4095/4095/4096 prompt tokens (the same prompt texts as the earlier
  `08fb693` partial run). Fresh prompt and experts cache directory per server run.
- Host load (`/proc/loadavg` load1, sampled): q8 2.31-3.97, exact2 1.93-3.11 over the
  requests; other host processes (including an idle Ollama) ran throughout.
- Load: q8 weights on device and engine started in 43.9 s (44.4 s since launch); exact2 in
  45.4 s (45.9 s). Device_loaded both: 18.40 GiB taken, 1.85 GiB free (6.15 GiB dense, 10.44
  GiB expert slots, 837.8 MiB buffers, 1.13 GiB sequence state); RAM tier 48.84 GiB, Engram
  row cache 1.00 GiB. RSS after load q8 52,150 MB (max sampled 52,208 MB), exact2 53,528 MB
  (max 53,577 MB). `nvidia-smi` before requests: ~20,093 MiB used / 1,900 MiB free of 22,528
  MiB (includes other processes and display).

### Gate 0 table

Means per generated token over 256 decode steps (ms/token unless noted). Device spans summed
from stream events; `wait_*` are layer `wait_last_ms` by last source; `engram_wait` is host
wall time in `finish_engram_batch`.

| Mode | Prompt | Prompt tok | Prompt tok/s | Gen tok/s | ms/tok (total) | dense | attn | experts | head | GPU | store spin | wait RAM | wait SSD/file | wait CPU | wait Engram |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| q8 | EN | 4095 | 108.64 | 7.73 | 129.36 | 31.8 | 32.9 | 13.8 | 9.2 | 87.7 | 45.7 | 37.8 | 10.4 | 0.0 | 0.02 |
| q8 | DE | 4095 | 153.39 | 8.06 | 124.02 | 31.9 | 33.0 | 13.8 | 9.2 | 87.9 | 39.8 | 31.1 | 11.1 | 0.0 | 0.02 |
| q8 | code | 4096 | 105.61 | 5.96 | 167.86 | 31.7 | 33.1 | 13.9 | 9.2 | 87.8 | 83.1 | 41.1 | 45.3 | 0.0 | 0.16 |
| EXACT=2 | EN | 4095 | 108.66 | 4.46 | 224.40 | 39.3 | 64.6 | 90.4 | 9.3 | 203.6 | 45.4 | 37.7 | 10.8 | 0.0 | 0.02 |
| EXACT=2 | DE | 4095 | 152.41 | stopped | 1 token | 37.3 | 63.0 | 88.5 | 8.8 | 197.6 | 70.1 | 37.7 | 36.2 | 0.0 | 0.85 |
| EXACT=2 | code | 4096 | 100.88 | 3.91 | 255.84 | 39.3 | 65.1 | 89.7 | 9.3 | 203.3 | 84.0 | 42.5 | 45.5 | 0.0 | 0.12 |

EXACT=2 DE generated 1 token (`finish_reason=stop`, empty text) and has one decode step
only, the same stop the earlier `08fb693` run showed; EN and code generated 256 tokens.
Token hashes for the 256-token rows: q8 EN `0da2d92c5b218f83` (same as `08fb693`), q8 DE
`edd8f9bc7b19ba8e`, q8 code `bdb2387003336994`, EXACT=2 EN `0da2d92c5b218f83`, EXACT=2 code
`f21a85670b65efae`. `head` includes final norm + output head.

Store and host-sync counters (means per token unless noted):

| Mode | Prompt | picks | hits | miss RAM | miss SSD | upload MB | read MB | evict | demote | CPU experts | router sync ms (40) | select sync ms | final sync ms | unmarked ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| q8 | EN | 240 | 170.7 | 66.2 | 3.1 | 518.4 | 23.9 | 69.3 | 2.0 | 0.04 | 57.3 | 5.9 | 9.4 | 41.9 |
| q8 | DE | 240 | 182.7 | 54.1 | 3.3 | 426.3 | 25.1 | 57.3 | 3.3 | 0.0 | 57.6 | 6.0 | 9.4 | 36.0 |
| q8 | code | 240 | 138.1 | 87.9 | 14.0 | 760.4 | 104.2 | 101.9 | 26.0 | 0.02 | 57.1 | 6.0 | 9.4 | 79.8 |
| EXACT=2 | EN | 240 | 171.1 | 65.9 | 3.0 | 515.4 | 22.8 | 68.9 | 1.8 | 0.03 | 135.2 | 20.5 | 10.8 | 20.9 |
| EXACT=2 | code | 240 | 134.8 | 90.9 | 14.3 | 783.3 | 105.5 | 105.2 | 24.9 | 0.01 | 128.0 | 19.6 | 10.8 | 52.4 |

Over the 768 q8 decode steps (3 prompts): 184,320 picks, 125,806 VRAM hits (68.3 %), 53,290
RAM misses (28.9 %), 5,224 SSD misses (2.8 %); 436.5 GB uploaded from RAM (568 MB/token) and
39.2 GB read from SSD (51 MB/token). Store `miss_sum_ms` (all misses) means 85.2 ms EN, 66.5
ms DE, 167.9 ms code; `wait_ms` (layer wait to last miss) 48.3/42.2/86.3 ms. Engram is
negligible in decode: 1.00 GiB row cache, 0.94 misses/token EN, 0 DE, 7.69 code, wait
<= 1.22 ms in any step.

### Findings and Gate 0

- **RAM upload wait dominates EN and DE; SSD read wait is material only on code.** Wait by
  source is RAM 37.8 vs SSD 10.4 ms/token (EN), 31.1 vs 11.1 (DE), but 41.1 vs 45.3 (code).
  Across the three prompts mean wait is 36.7 ms RAM vs 22.3 ms SSD (disk 37.8 % of sourced
  wait). Gate 0 does not put Phase 3 before Phase 2; Phase 2 (CPU for RAM misses) comes
  first, with the cost-model caveat below, and Phase 3 is still second for code-like turns.
- **GPU spans are ~87.8 ms/token of the q8 step (68 % of 140.4 ms mean total).** Attention is
  33.0 ms and dense phases 31.8 ms; experts on the GPU are 13.8 ms and head 9.2 ms. This
  makes Phase 4's attention f32 and launch reduction worth doing early alongside Phase 2.
- **The merged CPU path is barely engaged under the default `ARES_DS4_CPU=measured`.** Of
  184,320 q8 picks only 15 were computed on the CPU (0 in DE), and 10 of 122,880 picks in
  the 256-token EXACT=2 runs; `cpu_wait_ms` <= 9.72 ms in the one step that used 4 CPU
  experts. The calibrated `CostModel::split` chooses the upload stream almost always on this
  machine. The Gate 2 work must inspect that calibration/split (or measure
  `ARES_DS4_CPU=cpu`) before expecting its saving; the 568 MB/token upload is near PCIe 3.0
  x16 bandwidth during `store_spin_ms` (~11 GB/s while spinning).
- **Host syncs are large but overlap GPU execution.** `router_sync_ms` 57.3 ms (40 layer
  syncs, ~1.43 ms each), `select_sync_ms` 6.0 ms (5), `final_sync_ms` 9.4 ms; these wait for
  already-enqueued GPU work and are not additive to `gpu_ms` or `total_ms` (unmarked host
  time is 52.6 ms mean). Reducing the number/bytes of router syncs (Phase 4 router on device)
  still helps the serialization between host and GPU, especially when a RAM upload or SSD
  read overlaps it.
- **EXACT=2 costs ~+95 ms/token (EN) and ~+88 ms/token (code)** over q8: experts +76.6 ms,
  attention +31.7 ms, dense +7.5 ms, while store waits are nearly identical (q8 store wait
  is independent of arithmetic). EXACT=2 EN hash equals q8 EN; code hash differs
  (`881462a` bug fix did not change this). DE stops after one token as noted.
- **Bug fixed to load the model at all:** `DeepSeek41Kernels::load` asks every weight type
  for `output_a_grouped_<type>`; `ds4.cu` lacked `ares_ds4_output_a_grouped_q2_K`, failing
  the first load with "the kernel module has no function". Added the `EngQ2K` instantiation
  in `881462a`; the existing `output_a_grouped_matches_separate_group_launches_bit_for_bit`
  test covers every `TYPES` entry.

### Raw artifacts

Under `/tmp/ares-p0-20261224/` (dev machine only, not in the repository):
`q8.log`, `exact2.log` (full server logs including all breakdown lines and INFO timings),
`breakdown_{q8,exact2}_{en,de,code}.log`, `request_{tag}_{name}.log`,
`response_{tag}_{name}.json`, `summary_q8.json`, `summary_exact2.json`,
`prompt_{en,de,code}.txt`, `run_requests.py` and `analyze.py`.

Caveats: one machine/one card; OS page cache was not dropped between the two loads (direct
reads still hit the NVMe; both loads 43.9-45.4 s); disjoint prompt sets make per-prompt
expert heat differ (code is much closer to SSD misses); other GPU users held ~1.1 GiB and
display; host load 1.9-4.0 was not zero; the EXACT=2 DE prompt stopped after 1 token so its
row is a single step; the binary's version string is `c7201a7` because it was built before
the one-line `881462a` fix was committed, though the measured kernel image includes it.

## Phase 1: precision classes and Gate 1 (2026-12-24)

Status: `ARES_DS4_F32_CLASSES` added as a per-class decode product selector; default q8 is
unchanged. Bisect on ten fixed prompts is complete: q8 fails one prompt (German `de_himmel`
loops), full f32 is 10/10, and the cheapest coherent class set found is `q_a,shared` (10/10
at 128 tokens with `ARES_DS4_CPU=0` and with the default measured CPU path). On the quiet A/B
pair the decode rate is at parity with q8; the full A B A B A B set was disturbed by host
load spikes to 18-29 from unrelated CPU builds, so a quiet-host repeat is still owed before
flipping the default.

### Per-class f32 selector

`ARES_DS4_F32_CLASSES` is a comma- or space-separated list of product classes whose decode
products use the existing f32 `matvec_exact` kernel instead of the fast q8 decode kernel;
unset or empty means no class is promoted. The classes are:

- single matrices: `q_a`, `q_b`, `kv`, `output_a`, `output_b`, `compressor`, `indexer`,
  `engram`, `shared`, `experts`;
- groups: `attn_qkv` (`q_a,q_b,kv`), `attn_out` (`output_a,output_b`), `attn`
  (`attn_qkv,attn_out,compressor,indexer`), `moe` (`shared,experts`), `dense` (`all` except
  `shared` and `experts`), `all`, `none`;
- always-exact names accepted with no effect: `router` (f64 `matvec_precise`), `head` (f32
  `matvec_exact`), `hc` (the hyper-connection kernels read f32 weights and accumulate in
  f64). `compressor` and `indexer` are BF16 in this file and their default float-type decode
  path already reads f32 activations, so selecting them is bit-identical to q8.

`ARES_DS4_EXACT=1` still overrides every product to `matvec_precise`; `ARES_DS4_EXACT=2` with
`ARES_DS4_F32_CLASSES=all` produced identical hashes on all 10 prompts at 64 tokens with
`ARES_DS4_CPU=0` (the selector covers every q8 decode product). The router keeps `matvec_precise` and the
head keeps `matvec_exact`. Selector parsing has the unit test
`precision_classes_tests::parses_named_classes_and_groups` in
`crates/model/src/deepseek41/runtime/part.rs`.

### Machine, build, prompts and logs

- Machine and model: as PHASE 0 (RTX 2080 Ti 22 GiB, Turing sm_75, Ryzen 7 3700X, 62 GiB
  RAM, UD-IQ1_S 216.98 GiB). Debug server built at base `6a7852b` plus this working tree,
  `ARES_CUDA_ARCHS=75`. No drafter; standalone port 18083; `--ram 50G --context 131072
  --parallel 1 --batch-size 1024 --ubatch-size 1024 --devices 0 --backend cuda`; fresh cache
  per server run.
- Command (per configuration): `ARES_DS4_F32_CLASSES=<classes> ARES_DS4_CPU=0 <binary>
  --model <GGUF> --cache <fresh> --ram 50G --context 131072 --parallel 1 --batch-size 1024
  --ubatch-size 1024 --devices 0 --backend cuda --drafters none --host 127.0.0.1 --port
  18083`. Speed/ABAB runs omit `ARES_DS4_CPU=0` (default measured path) and logprobs.
- Fixed Gate 1 prompt set `/tmp/ares-decode-precision-run/gate_prompts.json`: 10 raw
  `/v1/completions` prompts at `temperature=0`, max 128 tokens: `en_sky` (en), `en_debug`
  (en), `de_himmel` (de), `de_tests` (de list), `fr_ciel` (fr), `code_python` (code),
  `code_rust` (code), `list_coffee` (en list), `table_lang` (en table), `mix_http`
  (en+de). A 64-token pass with `logprobs=5` was used for near-tie inspection; the bisect
  screening used 64/128 tokens and the final coherence table uses 128.
- `ARES_DS4_CPU=0` was used for the precision bisect because the default `measured` CPU
  path rarely changed tokens (`list_coffee` under q8, `code_python` under EXACT=2, and
  `en_sky`/`code_rust` under `q_a,shared`); Gate 0 measured only ~0.01 CPU experts/token.
  The final `q_a,shared` 128-token gate was also run with the default measured path and was
  10/10 coherent.
- Logs and raw artifacts: `/tmp/ares-decode-precision-run/` (dev machine only, not in the
  repository): `run_gate.py`, `gate_prompts.json`, per-run `server.log`, `summary.json`,
  `response_*.json`, `text_*.txt`, and the captured stdout `*.out`.
- llama.cpp/Maya with the same IQ1_S was not run: a 216.98 GiB model on a 62 GiB CPU host
  has no practical fast reference path here; this remains a blocker for attributing the
  loop to the quant itself versus the engine.

### Gate 1 coherence table (128 tokens, `ARES_DS4_CPU=0`)

Deterministic greedy hashes; `LOOP` marks a degenerate repetition. Full f32 is
`ARES_DS4_EXACT=2` (identical to `ARES_DS4_F32_CLASSES=all`). `q_a,shared` is the best
coherent minimal set.

| Prompt | Lang | q8 | full f32 | `q_a,shared` |
| --- | --- | --- | --- | --- |
| en_sky | en | `dc9b40c15880d02a` OK | `8e213e1175f2d4e1` OK | `01bcc46a2cd8ec5d` OK |
| en_debug | en | `bd8158c70c679df7` OK | `6efa9d67051dc79d` OK | `6806e6b635e6973b` OK |
| de_himmel | de | `e9b345ad8487e438` **LOOP** | `af39b53f05300d36` OK | `1bc1ba3d493366cf` OK |
| de_tests | de | `0d72dcfb75e7004e` OK | `520d03101aedab2d` OK | `1b4cd02820c088b1` OK |
| fr_ciel | fr | `482f52f0758278af` OK | `0fe6715d260fa2a5` OK | `9c9099fa2646883b` OK |
| code_python | code | `61b3d805f2044c78` OK | `61b3d805f2044c78` OK | `d57d3f4b9fc49b83` OK |
| code_rust | code | `e3fd4b50fdfe4372` OK | `e3fd4b50fdfe4372` OK | `0a9818b913e9dc1d` OK |
| list_coffee | en/list | `5d4b0a95d871deae` OK | `a71949db6de59d42` OK | `58b0a94748ede19b` OK |
| table_lang | en/format | `70076cac4ff8e251` OK | `05346ff047286228` OK | `70076cac4ff8e251` OK |
| mix_http | mix | `5f615423b9fa35b3` OK | `a08dfa546d9a98d9` OK | `d7c358dea6e9472d` OK |

q8 `de_himmel` is `## 4.1.2.2.2.2...` (same loop as Gate 0; also at 64 tokens). Full f32 and
`q_a,shared` had no loop or repetition on any prompt. With the default measured CPU path,
`q_a,shared` was also 10/10 coherent; `en_sky` (`f0e87d742c49e423`) and `code_rust`
(`8f114c61645cb39a`) changed hashes from the CPU=0 run via the rare CPU path.

Near-tie check (first 64 generated tokens, `q_a,shared` default measured against
`EXACT=2` at 64 tokens with `logprobs=5`): first differences are top-2 or within ~0.8 nats
on `en_debug` (`working` -0.749 vs `failing` -0.779), `de_tests` (`reduz` -1.221 vs
`erkennen` -1.496), `fr_ciel` (` ?\n\n` -2.010 vs ` :` -2.364), `code_python` (`Return`
-0.560 vs `Reverse` -0.873), `list_coffee` (`usually` -1.201 vs `using` -1.269),
`table_lang` (`el` -0.592 vs `mundo` -0.819), `mix_http` (`HTTP` -1.422 vs `-` -1.630),
and `de_himmel` (` ` -1.552 vs ` Antwort` -2.321); `code_rust` agrees for all 64 tokens.
`en_sky` has `Earth` -2.856 vs `air` -0.614 in the reference logprobs (both correct
synonyms for the atmosphere, not a wrong fact). The differing outputs were reviewed and
none was wrong.

### Bisect results

Selected single classes and combinations, screened at 64 tokens and confirmed at 128 for
survivors (`ARES_DS4_CPU=0`; `loop` means coherent=no):

| Class set | 64 tokens | 128 tokens | Note |
| --- | --- | --- | --- |
| `none` (q8) | 9/10 | 9/10 | `de_himmel` loop |
| `all` / EXACT=2 | 10/10 | 10/10 | full f32 reference; hashes match |
| `compressor` | same as q8 | - | BF16 path already f32; no effect |
| `indexer` | same as q8 | - | BF16 path already f32; no effect |
| `experts` | 9/10 | - | same `de_himmel` loop as q8; not the cause |
| `shared` | 9/10 | - | `de_himmel` loop |
| `output_a` | 9/10 | - | `de_himmel` loop |
| `output_b` | 8/10 | - | `de_himmel` and `fr_ciel` loops |
| `engram` | 9/10 | - | fixes DE, `fr_ciel` loops |
| `q_a` | 10/10 | 9/10 | `fr_ciel` repeats at 128 |
| `kv` | 10/10 | 9/10 | `fr_ciel` repeats at 128 |
| `q_b` | 10/10 | 10/10 | coherent; slower |
| `attn_out` | 10/10 | 10/10 | coherent; slower |
| `attn` | 9/10 | - | `de_himmel` loop |
| `q_a,shared` | - | 10/10 | cheapest coherent pair; default measured also 10/10 |
| `q_a,kv`, `q_a,engram`, `kv,engram`, `q_a,kv,engram` | - | loops | DE/FR loops |
| `kv,output_a`, `q_a,output_a` | - | loops | DE/FR headings loop |
| `engram,shared`, `kv,shared` | - | loops | DE loop |
| `engram,attn_out` | 8/10 | - | DE and FR loops |
| `attn,shared` | 9/10 | - | FR loop |
| `attn,engram,shared` (all dense, experts q8) | 9/10 | - | DE loop |

The sensitivity is non-monotonic: adding more f32 classes can turn a coherent output into
a loop (`attn_out` coherent, `engram,attn_out` loops; `q_a` 10/10 at 64, 9/10 at 128; all
dense with q8 experts loops DE while full f32 including experts is coherent). The plan's
"dense exact, experts q8" hypothesis is therefore not sufficient on this gate set; the
smallest-coverage coherent set is the pair `q_a,shared` (q_a 6.55M weights/layer plus
shared gate/up/down 35.4M/layer, about the same promoted weight count as `q_b` alone and
less than `attn_out`). The single-class coherent sets are `q_b` and `attn_out`, useful as
controls but costlier.

### Throughput (4K, 128 tokens, EN/DE/code, default CPU measured)

All rows are raw completions, greedy, no drafter, fresh cache, `--ram 50G`; load is load1
before->after from `/proc/loadavg` (the host was shared with unrelated CPU builds, causing
spikes; quiet adjacent A2/B2 is the cleanest pair). `tok/s` is the server's decode rate.

| Run | Configuration | EN | DE | code | load1 (range) |
| --- | --- | ---: | ---: | ---: | --- |
| A1 | q8 default | 7.445 | 7.775 | 5.808 | 6.2-18.8 |
| B1 | `ARES_DS4_F32_CLASSES=q_a,shared` | 7.091 | 7.197 | 5.712 | 8.0-23.9 |
| A2 | q8 default | 7.448 | 7.742 | 5.728 | 4.5-19.3 |
| B2 | `ARES_DS4_F32_CLASSES=q_a,shared` | 7.442 | 7.724 | 5.837 | 3.5-8.1 |
| A3 | q8 default | 7.626 | 8.015 | 5.987 | 3.5-16.4 |
| B3 | `ARES_DS4_F32_CLASSES=q_a,shared` | 3.573 | 7.882 | 5.820 | 5.4-18.3 |
| once | q_b | 4.426 (stop at 13) | 7.161 | 5.504 | 3.9-4.2 |
| once | attn_out | 6.491 | 6.750 | 5.158 | 3.5-5.7 |
| once | full f32 (`all`) | 4.621 | stop at 1 token | 3.986 | 4.4-6.3 |
| once | q_a,shared (earlier) | 7.284 | 7.546 | 5.679 | 8.4-28.2 |

The quiet adjacent A2/B2 pair is parity within noise (EN -0.1 %, DE -0.2 %, code +1.9 %).
The full set's medians are also close (q8 7.445/7.775/5.808; `q_a,shared`
7.091/7.724/5.820 for EN/DE/code), with B3's EN outlier and B1/A1/B2 DE spikes driven by
host load. `q_b` and `attn_out` are measurably slower; full f32 matches Gate 0's ~4.5 EN /
~3.9 code tok/s. All four 4K-128 runs of q8 and `q_a,shared` produced identical token hashes
(`4abbb1040580db1e` EN, `00d9c17512c18909` DE, `9628589954d9845c` code). The full f32 DE
stop at one token reproduces Gate 0's EXACT=2 DE behavior.

### Findings, recommendation and open items

- **Quality:** q8 fails 1/10 (`de_himmel`); full f32 and `q_a,shared` pass 10/10 at 128
  tokens. `q_a,shared` has the best speed/cost among coherent sets; `q_b` and `attn_out`
  are single-class coherent controls but slower (q_b ~4-8 % on DE/code, attn_out ~10-13 %).
- **Default:** the selector defaults to q8 unchanged; no class is promoted without
  `ARES_DS4_F32_CLASSES`. Proposed candidate for a new default is `q_a,shared` (f32 exact
  for q_a and the shared expert), pending a quiet-host A B A B at 4K and a 32K run; do not
  enable `attn,engram,shared` (dense-only) or combinations with `experts` blindly, since
  the loops are non-monotonic on this quant.
- **Head/router/HC:** already exact by construction (head `matvec_exact` f32, router
  `matvec_precise` f64, HC/Engram gate f32/f64); they need no selector promotion.
- **Open:** repeat A B A B at 4K/32K on a quiet host, check 256-512 token gate prompts with
  `q_a,shared`, and compare the same IQ1_S on llama.cpp/Maya when a fast reference is
  available. Host checks and unit tests for the selector were run; no full GPU suite was
  run (only the real-model server gate and bisect above).

## Phase 4 flags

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

## Prueba de 5 expertos enrutados por token (2026-12-24)

Pregunta del usuario: probar `top_k=5` (como Strata) en lugar de los 6 del
GGUF. Se probó con un override temporal `ARES_DS4_USED=5` (revertido después;
el GGUF declara 6 y el fingerprint del perfil incluye `top_k`, por lo que el
perfil de 6 no se puede reutilizar: el primer arranque con 5 parte sin perfil
y tarda ~153 s en el prompt de 4K). La comparación válida es con el perfil de 5
ya aprendido en caliente.

- 6 expertos, perfil sembrado, 4K, 128 tokens: EN 7.92 tok/s (`4abbb104…`),
  DE 8.10 (`00d9c175…`), código 6.30 (`5a458387…`); prefill 29.0/27.1/116.2 s.
- 5 expertos, perfil calentado con un prompt, mismas prompts 4K:
  - EN: la continuación del documento termina en 1 token (EOS; hash vacío
    `cbf29ce4…`) en dos ejecuciones; no sirve para benchmark de decode.
  - DE: 8.26 / 8.22 tok/s, hash `00d9c175…` idéntico al de 6.
  - código: 7.06 / 6.67 tok/s (+6–12 %), pero hash distinto (`2bf3722b…`,
    `ebcfc413…`, 126 tokens en la segunda) y prefill 38.2 s vs 116.2 s con el
    perfil de 6 (perfiles no equivalentes).
- 10 prompts naturales de Gate 1 (64 tokens, perfil de 5): 10/10 coherentes;
  velocidades 6.3–9.4 tok/s. No equivalen a la comparación A/B de 4K.
- Conclusión: `top_k=5` cambia la salida esperada del modelo entrenado con 6
  expertos (DE casualmente coincide; EN/código no) y el ahorro medido es
  ~+2 % DE y ~+6–12 % código, no un 16.7 % limpio. No se activa por defecto;
  queda como experimento revertido. Para una comparación definitiva habría que
  usar los mismos perfiles (reentrenar el de 5) y prompts de chat/gate con
  medición A B A B; con el perfil de 5 solo se ve una ganancia modesta y una
  regresión clara en la continuación EN.

## Phase 0 release builds, Gate 0 A/B/B/A, decode trace and Gate 1 baseline (2026-12-24)

Status: measured on `ds4/plan-gpu` at base `05a05a1`, with code commit `05a0c00`
(`release-local` profile and opt-in `ARES_DS4_TRACE`). The machine, model and prompts are
the same as the earlier Gate 0 section. The host was shared with other CPU-only agents
throughout (load 1m mostly 7-25, peaks 46-54; also the other agents' builds contended for
the root NVMe). No run was on a quiet host, so absolute times are not comparable to the
earlier quiet-host numbers. The display and other GPU processes held ~1.4 GiB: after load
`nvidia-smi` showed 20,149-20,204 MiB used / 1,844-1,788 MiB free of 22,528 MiB (the log's
device account was 17.97-18.12 GiB taken, 1.75-1.80 GiB free). No router was started and every server
was stopped by its own PID.

### Builds

- Root disk had 7.2 GiB free before building. 24.7 GiB of stale target test binaries older
  than 18:00 were removed from `/home/iris/Documentos/ares-ds4-target`, leaving 41 GiB.
  The fat-LTO `--release` profile was not built: with the remaining disk and shared load it
  risked exhausting the root fs, so its time and binary size are not measured.
- `Cargo.toml` adds `[profile.release-local]` (inherits `release`; opt-level 3, thin LTO,
  16 codegen units, debug line-tables-only), committed in `05a0c00`.
- Debug build (`ARES_CUDA_ARCHS=75 CARGO_TARGET_DIR=/home/iris/Documentos/ares-ds4-target
  cargo build -p ares-server`): 191 s (3 min 10 s), binary `target/debug/ares` 628,095,080
  bytes, `ares 05a05a1 (2026-12-24)`, sha256 `99eafcf457d96f235422371de3b0918cbea08ece67d3b7c531981c46b6874ba4`.
- Release-local build (`cargo build --profile release-local -p ares-server`): 295 s
  (4 min 55 s), binary `target/release-local/ares` 217,258,624 bytes, same version string,
  sha256 `347efd1abc71f688855cabfac94376841baf6bf02f872aca5b0e24bbb89f1738`;
  `target/release-local` took 1.8 GiB.
- Trace build (`05a0c00`, incremental release-local): 54 s, binary 217,269,776 bytes,
  sha256 `3852b520314b9a5c7fb3afbe98ef1452923a53c9be2b72df95c6e5a1c9ae730a`; it prints
  `05a05a1` because it was built before the commit.
- Frozen copies of the three binaries are in `/tmp/ares-plan-p0/bin/`.
- Every server used a fresh `--cache` directory seeded with a copy of
  `data/expert-profile-ds4.bin` (61,492 bytes, sha256
  `c6e9260f946a54617f56df91ff6547b945151c31a74488c9fb1a91833edefb25`, format 2, 40 layers
  x 384 experts) under the key filename `9f1b8f1e5e3e60c3445e4edd3546b39d.experts`.
  Every load log confirmed `found (15276 experts with heat)`. `--ram 50G --row-cache 256M`
  were used; no `--vram`, no `--drafters`. RSS after load was 50,734-50,862 MiB.

### Gate 0 A/B/B/A

Gate 0 used the 4K prompts `/tmp/ares-p0-20261224/prompt_{en,de,code}.txt` (4095/4095/4096
tokens), greedy raw completions of 256 tokens, port 18083, isolated server process per pass,
`ARES_DS4_BREAKDOWN=1 RUST_LOG=info,ares_ds4_breakdown=debug`. Each pass ran the three
prompts in one server process with a fresh seeded cache. Order: A1 debug, B1 release,
B2 release, A2 debug. Load time is `started` from `model_loaded` (ready wall was 104.7 s
A1, 98.9 s B1, 78.4 s B2, 57.0 s A2). All 12 runs produced the same token hashes:
EN `0da2d92c5b218f83`, DE `edd8f9bc7b19ba8e`, code `bdb2387003336994`.

#### Gate 0 runs (A1 debug, B1 release, B2 release, A2 debug)

| Pass | Binary | Prompt | Load 1m before -> after (max sampled) | Load s | RSS max MB | GPU after load MiB used/free | Prompt tok/s | Gen tok/s | ms/tok | Token hash |
| --- | --- | --- | --- | ---: | ---: | --- | ---: | ---: | ---: | --- |
| A1 | debug | en | 10.63 16.04 13.12 -> 38.33 25.47 17.40 (38.6) | 89.2 | 50898.2 | 20204 / 1788 | 102.52 | 1.177 | 849.32 | `0da2d92c5b218f83` |
| A1 | debug | de | 38.33 25.47 17.40 -> 32.27 40.97 29.88 (53.9) | 89.2 | 50812.7 | 20204 / 1788 | 35.09 | 0.568 | 1759.70 | `edd8f9bc7b19ba8e` |
| A1 | debug | code | 32.27 40.97 29.88 -> 18.26 32.69 28.15 (32.3) | 89.2 | 50883.1 | 20204 / 1788 | 70.70 | 4.919 | 203.29 | `bdb2387003336994` |
| B1 | release | en | 9.73 18.28 23.12 -> 18.89 18.80 22.72 (20.3) | 92.2 | 50814.1 | 20149 / 1844 | 105.17 | 3.387 | 295.21 | `0da2d92c5b218f83` |
| B1 | release | de | 18.89 18.80 22.72 -> 16.32 17.73 22.05 (18.9) | 92.2 | 50856.7 | 20149 / 1844 | 158.72 | 6.135 | 162.99 | `edd8f9bc7b19ba8e` |
| B1 | release | code | 16.32 17.73 22.05 -> 26.43 25.26 24.17 (46.9) | 92.2 | 50871.0 | 20149 / 1844 | 24.16 | 3.794 | 263.59 | `bdb2387003336994` |
| B2 | release | en | 17.64 17.43 20.63 -> 12.61 15.87 19.87 (17.6) | 77.1 | 50836.2 | 20149 / 1844 | 146.87 | 7.587 | 131.81 | `0da2d92c5b218f83` |
| B2 | release | de | 12.61 15.87 19.87 -> 12.18 15.10 19.31 (13.5) | 77.1 | 50844.3 | 20149 / 1844 | 130.13 | 7.717 | 129.58 | `edd8f9bc7b19ba8e` |
| B2 | release | code | 12.18 15.10 19.31 -> 17.29 15.53 18.79 (17.7) | 77.1 | 50900.9 | 20149 / 1844 | 99.14 | 2.333 | 428.58 | `bdb2387003336994` |
| A2 | debug | en | 8.89 13.19 17.69 -> 10.35 12.60 17.16 (10.4) | 55.8 | 50840.3 | 20149 / 1844 | 143.64 | 7.512 | 133.12 | `0da2d92c5b218f83` |
| A2 | debug | de | 10.35 12.60 17.16 -> 11.28 12.10 16.64 (11.3) | 55.8 | 50855.5 | 20149 / 1844 | 147.26 | 6.510 | 153.60 | `edd8f9bc7b19ba8e` |
| A2 | debug | code | 11.28 12.10 16.64 -> 27.76 21.24 19.44 (45.7) | 55.8 | 50903.3 | 20149 / 1844 | 32.84 | 5.581 | 179.19 | `bdb2387003336994` |

#### Gate 0 device spans and waits (means over 256 steps, ms/token)

| Pass | Prompt | GPU | Dense | Attn | Experts | Head | Unmarked | Store spin | Layer wait | Wait RAM | Wait SSD | Router sync | Select sync | Final sync |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A1 | en | 129.48 | 46.59 | 53.32 | 18.14 | 11.33 | 681.16 | 65.31 | 313.83 | 280.35 | 33.48 | 110.05 | 12.89 | 11.30 |
| A1 | de | 271.56 | 129.79 | 86.17 | 41.15 | 14.28 | 1364.54 | 184.88 | 546.30 | 401.51 | 144.79 | 131.66 | 23.75 | 14.14 |
| A1 | code | 85.44 | 30.17 | 32.70 | 13.76 | 8.79 | 111.12 | 87.57 | 111.65 | 61.95 | 49.70 | 56.76 | 5.78 | 9.01 |
| B1 | en | 89.99 | 31.96 | 35.26 | 12.83 | 9.91 | 190.04 | 48.45 | 115.79 | 85.09 | 30.69 | 61.08 | 6.11 | 9.28 |
| B1 | de | 84.95 | 30.78 | 32.81 | 12.39 | 8.96 | 70.97 | 31.15 | 44.97 | 32.55 | 12.43 | 56.80 | 5.43 | 9.03 |
| B1 | code | 83.92 | 30.64 | 32.86 | 11.59 | 8.80 | 167.37 | 91.66 | 128.19 | 61.71 | 66.48 | 56.49 | 5.61 | 9.01 |
| B2 | en | 84.29 | 30.05 | 32.55 | 12.91 | 8.77 | 40.80 | 39.56 | 42.31 | 32.94 | 9.37 | 56.33 | 5.59 | 8.96 |
| B2 | de | 84.20 | 30.02 | 32.53 | 12.85 | 8.79 | 40.30 | 34.40 | 39.15 | 28.65 | 10.50 | 56.21 | 5.45 | 8.93 |
| B2 | code | 82.65 | 30.04 | 32.46 | 11.38 | 8.75 | 342.84 | 325.89 | 335.79 | 37.22 | 298.56 | 54.30 | 5.16 | 8.95 |
| A2 | en | 83.91 | 30.06 | 32.54 | 12.52 | 8.77 | 42.12 | 35.60 | 39.20 | 29.75 | 9.45 | 55.29 | 5.19 | 8.91 |
| A2 | de | 85.47 | 30.23 | 33.06 | 13.29 | 8.87 | 60.11 | 44.98 | 50.37 | 32.40 | 17.97 | 56.61 | 5.52 | 8.99 |
| A2 | code | 82.51 | 29.93 | 32.31 | 11.55 | 8.70 | 91.11 | 70.69 | 82.95 | 39.98 | 42.98 | 53.88 | 5.13 | 8.86 |

#### Gate 0 store, CPU split and counters (means/token; MB means 10^6 bytes)

| Pass | Prompt | Picks | Hits | Miss RAM | Miss SSD | Uploads | Upload MB | Read MB | Evictions | CPU experts | CPU wait ms | Split layers | Split CPU | Split link | Pred CPU ms | Pred link ms | Split job ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A1 | en | 240 | 167.1 | 70.1 | 2.8 | 45.4 | 339.2 | 21.5 | 45.4 | 27.53 | 56.04 | 32.9 | 27.5 | 42.5 | 71.71 | 53.91 | 69.16 |
| A1 | de | 240 | 180.4 | 56.5 | 3.1 | 57.2 | 425.2 | 23.5 | 57.2 | 2.35 | 22.03 | 30.8 | 2.3 | 54.2 | 27.23 | 128.73 | 41.39 |
| A1 | code | 240 | 136.6 | 89.9 | 13.6 | 103.4 | 772.2 | 101.3 | 103.4 | 0.01 | 0.07 | 37.1 | 0.0 | 89.8 | 0.92 | 74.49 | 0.08 |
| B1 | en | 240 | 167.1 | 70.1 | 2.8 | 43.9 | 328.5 | 21.3 | 43.9 | 29.04 | 23.80 | 33.2 | 29.0 | 41.1 | 37.47 | 35.70 | 37.26 |
| B1 | de | 240 | 178.0 | 59.2 | 2.8 | 38.1 | 284.2 | 21.9 | 38.1 | 23.88 | 10.43 | 31.5 | 23.9 | 35.3 | 22.80 | 25.37 | 22.36 |
| B1 | code | 240 | 129.6 | 98.4 | 12.0 | 63.6 | 475.3 | 89.5 | 63.6 | 46.88 | 14.52 | 38.0 | 46.9 | 51.6 | 48.32 | 52.60 | 47.55 |
| B2 | en | 240 | 167.5 | 69.7 | 2.8 | 59.6 | 452.7 | 21.5 | 59.6 | 12.84 | 2.17 | 33.1 | 12.8 | 56.8 | 10.93 | 35.55 | 10.88 |
| B2 | de | 240 | 179.8 | 57.2 | 2.9 | 46.7 | 352.0 | 22.7 | 46.7 | 13.41 | 3.18 | 31.0 | 13.4 | 43.8 | 12.22 | 28.59 | 12.14 |
| B2 | code | 240 | 130.3 | 97.6 | 12.2 | 68.0 | 517.9 | 91.2 | 68.0 | 41.76 | 6.41 | 37.9 | 41.8 | 55.8 | 33.84 | 49.77 | 33.73 |
| A2 | en | 240 | 167.5 | 69.6 | 2.9 | 52.6 | 394.0 | 22.1 | 52.6 | 19.93 | 4.00 | 33.1 | 19.9 | 49.7 | 21.20 | 30.84 | 21.16 |
| A2 | de | 240 | 180.3 | 56.7 | 3.0 | 53.0 | 394.3 | 22.7 | 53.0 | 6.73 | 2.86 | 30.8 | 6.7 | 50.0 | 8.31 | 32.63 | 8.46 |
| A2 | code | 240 | 131.0 | 96.9 | 12.1 | 70.1 | 524.3 | 90.0 | 70.1 | 38.94 | 6.91 | 38.0 | 38.9 | 58.0 | 41.93 | 49.86 | 41.78 |

#### Gate 0 findings

- **The run is load-dominated, not a clean release speed comparison.** A1 EN/DE (load
  spikes to 38-53) and B2/B1 code (SSD wait 298.6/66.5 ms, host stalls) are visibly
  disturbed; the cleanest pair is A2/B2 EN (debug 7.512 vs release 7.587 tok/s, +1.0 %)
  and DE (6.510 vs 7.717, +18.5 %) with the same hashes. Release code at B2 had
  `wait_file_ms` 298.56 vs debug A2 42.98, so code is not comparable. GPU spans in the
  undisturbed rows are stable at ~82.5-85.5 ms: dense 29.9-30.6, attention 32.3-33.1,
  experts 11.4-13.3, head 8.7-8.9 ms; the earlier debug figures were ~87.7 ms GPU.
- **The rebuilt CPU path is active by default on HEAD.** Unlike the earlier Gate 0
  (0.01-0.04 CPU experts/token), the measured path here sends 6.7-46.9 experts/token to
  CPU (split pred CPU/link and job time vary with host load). This is the main difference
  from the earlier quiet-host Gate 0 and explains why release/debug comparisons are
  sensitive to CPU contention. Store bytes also differ: 284-772 MB uploaded and 21-101 MB
  read from SSD per token (picks 240, hits 129.6-180.4, misses 56.5-98.4 RAM and 2.8-13.6
  SSD); evictions equal uploads in these rows.
- Build artifacts and raw logs: `/tmp/ares-plan-p0/build-debug.log`,
  `build-release-local.log`, `build-trace.log`, `A1/`, `B1/`, `B2/`, `A2/` each with
  `server.log`, `request_*.log`, `breakdown_*.log`, `response_*.json`, `summary.json`.

### Decode trace: GPU idle and busy by phase

`ARES_DS4_TRACE=1` (with `ARES_DS4_BREAKDOWN=1`) records one `ares_ds4_trace` debug line
per decode step: per-layer dense/attention/expert spans, dense subphases (HC, router,
shared expert, weighted adds), attention QKV/core, head norm/output and the device gaps
between consecutive spans (idle between spans, attributed to the previous span's label).
The code is commit `05a0c00`; trace is off unless the variable is set. The trace binary ran
the 4K EN prompt with `ARES_DS4_F32_CLASSES` unset, `--row-cache 256M`, seeded profile, in
`/tmp/ares-plan-p0/T1` (6 tokens, first decode steps) and `T2` (32 tokens, first 32 steps;
load 6.4-8.5). Traced steps are early after the prompt and include cold store waits; total
times are higher than the 256-step Gate 0 averages (for example T2 last 16 `wait_ram_ms`
56.6 vs B2 32.9), and trace events add overhead. Subphase spans and gaps are measured
device-event times.

T2 last 16 decode steps (means, with medians where one host stall inflates the mean):

| Measure | Mean ms | Median ms | Note |
| --- | ---: | ---: | --- |
| Step total | 173.27 | 146.31 | one step 408.9 ms |
| GPU spans | 84.15 | 83.99 | busy fraction 57 % median |
| All gaps between spans | 84.20 | 57.30 | 39 % of median step; max 308.6 |
| Dense total | 30.17 | - | 0.754 ms/layer |
| — dense HC/norms | 23.97 | - | 79 % of dense; layers 1 and 14 +0.26 ms (Engram) |
| — dense router product | 1.79 | - | 0.045 ms/layer |
| — shared expert | 3.76 | - | 0.094 ms/layer |
| — routed weighted adds | 0.65 | - | 0.016 ms/layer (plus embed 0.019 ms/step) |
| Attention total | 32.65 | - | QKV 5.97, core (sparse attention + output) 26.69 |
| Expert GPU total | 12.52 | - | 0.313 ms/layer |
| Head norm | 0.045 | - | final hc_pre_norm |
| Head output | 8.723 | 8.724 | 8.722-8.724 across all 16 steps |
| Gap after experts | 47.23 | 44.71 | store wait / CPU job wait before adds |
| Gap after router | 34.33 | 11.40 | mean inflated by one 259.9 ms host stall |
| Gap after attention QKV | 1.91 | 1.58 | selection synchronize |
| Gap after dense HC | 0.18 | 0.18 | launch gaps inside dense |
| Gap after shared expert | 0.42 | 0.16 | store spin / host scheduling |
| Gap after attention core | 0.06 | 0.06 | |
| Gap after weighted adds | 0.06 | 0.06 | |

- **GPU is idle about 40 % of a typical traced decode step** (median 57 ms gaps out of
  146 ms total; GPU spans 84 ms). The largest idle is after expert spans (median 44.7 ms;
  store waits and CPU job wait). The next is the gap after the router product, typically
  11.4 ms/token (~0.29 ms/layer; one host stall reached 260 ms), which contains the host
  router synchronize, logit copy, scoring/sort and store route planning. Selection
  synchronizes cost ~1.6 ms median; gaps inside dense and attention kernels are small
  (~0.2 ms dense HC, 0.06 ms core). T1 (first 6 steps) showed the same location with
  80.6 ms gaps, 65.5 ms after experts and 7.0 ms after router.
- **Per-layer spans** (T2 last 16 averages): dense HC 0.585 ms on 38 layers (0.848 on
  layers 1 and 14), router 0.045, shared 0.09-0.10, add 0.014-0.018; attention QKV
  0.12-0.33, core 0.66-0.77 on layers 2-39 and 0.29 on layers 0-1; experts 0.28-0.34;
  head output 8.72 ms. Per-layer gap arrays are in `/tmp/ares-plan-p0/T2/analysis.txt`
  (top gap layers 12: 9.08 ms, 10: 8.28, 14: 4.92, 9: 3.43, 19: 3.25, 37: 3.22 ms).
- **Head profile (confirms inefficiency, corrects the report's precision claim).**
  `output.weight` is Q6_K `[5120, 129280]`, 542,976,000 bytes (129,280 rows). In the
  measured binary `Part::matvec_exact` calls `DeepSeek41Kernels::matvec_precise`, whose
  `ares_ds4_mv_precise_q6_K` kernel accumulates in `double` (`ds4.cu`: `double acc`, cast
  of weight and activation to double; SASS shows DFMA/DADD), not f32. Trace puts 8.723 ms
  of 9.2 ms in output (norm 0.045 ms); `cuobjdump --dump-resource-usage` gives 24
  registers, no shared memory, grid 16,160 blocks of 256 threads (full occupancy on sm_75:
  4 blocks of 256 threads per SM, 32 warps). Effective weight bandwidth is
  543 MB / 8.72 ms = 62 GB/s (~10 % of the card's 616 GB/s theoretical), and the double
  product is 1.324 GFLOP / 8.72 ms = 152 GFLOPS; the SASS loop has 1 DFMA and 5 scalar
  LDG per weight step. Head is not occupancy- or DRAM-bound; f64 arithmetic and scalar
  decode/loads dominate it. Phase 4 has not changed it.
- **Dense profile (refutes the dense-weight-bandwidth explanation).** Dense spans total
  30.17 ms, but 23.97 ms (79 %) are the hyper-connection/norm kernels on tiny F32 weights
  plus two Engram-layer additions; shared expert 3.76 ms, router 1.79 ms, routed weighted
  adds 0.65 ms. Reading the 6.15 GiB dense weights once at theoretical bandwidth is
  ~11 ms, but the trace shows the dense phase is not limited by streaming that arena: HC
  kernels with f64 accumulation and 20-iteration Sinkhorn, plus kernel launches, take most
  of it; the shared expert (~1.2 GiB of Q6_K/Q8_0) achieves ~320 GB/s effective and is
  only 12 % of dense. Attention QKV (5.97 ms) and core (26.69 ms) are separate spans;
  attention core is f64 `attn_exact` as before. No Phase 4 optimization was implemented.

### Gate 1 baseline (release, 10 fixed prompts)

Setup: release-local binary `05a05a1` (sha256 `347efd...`), the 10 fixed prompts in
`/tmp/ares-decode-precision-run/gate_prompts.json`, greedy, raw completions, 64 and 128
tokens, fresh cache seeded with the same profile and `--row-cache 256M`; release q8
(no `ARES_DS4_F32_CLASSES`) and release `ARES_DS4_F32_CLASSES=q_a,shared`, plus a control
`ARES_DS4_CPU=0` with `q_a,shared` at 128 tokens. Host load was not quiet: q_a,shared
default 6.1-28.4 (median ~14), q8 default 7.0-23.3, q_a,shared CPU=0 7.7-13.6. Load times
were 58.8 s, 57.1 s and 66.7 s; GPU after load 20,149/1,844 MiB; RSS 50,724-50,770 MiB.

#### 128-token hashes and speeds

| Prompt | Lang | q8 hash | q_a,shared default hash | q_a,shared CPU=0 hash | q8 tok/s | q_a,shared default tok/s | q_a,shared CPU=0 tok/s |
| --- | --- | --- | --- | --- | ---: | ---: | ---: |
| en_sky | en | `0794b3b031740a45` | `63ed16205f505b05` | `01bcc46a2cd8ec5d` | 6.77 | 4.53 | 5.81 |
| en_debug | en | `8c9d256cd940d7b6` | `1da2b603dcf86725` | `6806e6b635e6973b` | 7.33 | 6.04 | 6.85 |
| de_himmel | de | `a93d55c8b2e07026` | `ceb38b62637c647f` | `1bc1ba3d493366cf` | 8.41 | 8.07 | 8.01 |
| de_tests | de | `cdc21662534f834f` | `0a5abd994a379bb8` | `1b4cd02820c088b1` | 9.16 | 7.55 | 7.74 |
| fr_ciel | fr | `e941f3dfaac287fd` | `39244046e035e69c` | `9c9099fa2646883b` | 8.67 | 8.94 | 8.80 |
| code_python | code | `61b3d805f2044c78` | `867acfc31d472b4b` | `d57d3f4b9fc49b83` | 6.10 | 5.76 | 5.55 |
| code_rust | code | `e3fd4b50fdfe4372` | `8f114c61645cb39a` | `0a9818b913e9dc1d` | 6.67 | 6.01 | 5.97 |
| list_coffee | en | `471bc985e2bd8519` | `63ea5ba109e853a6` | `58b0a94748ede19b` | 7.55 | 6.13 | 4.85 |
| table_lang | en | `70076cac4ff8e251` | `70076cac4ff8e251` | `70076cac4ff8e251` | 7.28 | 8.39 | 7.00 |
| mix_http | mix | `236a9e684c7debae` | `627d03ef1966493f` | `d7c358dea6e9472d` | 6.95 | 5.96 | 6.33 |

Medians at 128 tokens: q8 default 7.304 tok/s (mean 7.490, 136.9 ms/token);
q_a,shared default 6.088 tok/s (mean 6.740, 164.3 ms/token); q_a,shared CPU=0
6.591 tok/s (mean 6.692, 152.0 ms/token). At 64 tokens medians were q8 7.289 tok/s
(137.2 ms/token) and q_a,shared default 5.880 tok/s (170.4 ms/token). 64-token hashes,
q8 default / q_a,shared default: en_sky `77086268e7f0aafb`/`68038afbea8070bc`,
en_debug `106236af1b27b6a9`/`64e73cfb66651754`,
de_himmel `4d539061ece745a1`/`e8117c15b209c82e`,
de_tests `aa80a6faf51c3a70`/`a8981140e2c61c3d`,
fr_ciel `196fe9013388d38d`/`f7be47c34117da8f`,
code_python `61b3d805f2044c78`/`61b3d805f2044c78`,
code_rust `324ddd834fe6afc1`/`324ddd834fe6afc1`,
list_coffee `8b1cff2e8045b8dc`/`d8d441f646518a25`,
table_lang `70076cac4ff8e251`/`70076cac4ff8e251`,
mix_http `22a6be6a0ab841a2`/`bfd53c3820628d6d`.

#### Gate 1 coherence and regression check

- **q8 default (128 tokens): 9/10 coherent.** `de_himmel` fails: it answers `## 4.
  Schlussfolgerung` and repeats `Die Schlussfolgerung ist ein Satz...` off-topic; the other
  nine are coherent. At 64 tokens `de_himmel` is already off-topic.
- **q_a,shared default (128 tokens): 8/10 coherent, a regression from the documented
  10/10.** `de_himmel` loops markdown headings (`## 2. Die Antworten`, `### 2.1...`, 128
  tokens); `fr_ciel` repeats the prompt sentence for 128 tokens. At 64 tokens all ten
  q_a,shared outputs are on-topic; both failures appear between 64 and 128 tokens. The
  remaining eight 128-token outputs are coherent (code_python stops after its code block,
  table_lang after the table).
- **q_a,shared with `ARES_DS4_CPU=0` (128 tokens): 10/10 coherent**, with all ten hashes
  identical to the earlier Gate 1 table (`01bcc46a...`, `6806e6b6...`, `1bc1ba3d...`,
  `1b4cd028...`, `9c9099fa...`, `d57d3f4b...`, `0a9818b9...`, `58b0a947...`,
  `70076cac...`, `d7c358de...`). This isolates the default `ARES_DS4_CPU=measured`
  expert split as the cause of the new loops under the seeded profile and host load; the
  q_a,shared precision selector itself still passes Gate 1 when the CPU path is off.
- **Speed/acceptance:** q_a,shared default is 16.6 % lower in median tok/s than q8 at 128
  tokens (6.088 vs 7.304; 164.3 vs 136.9 ms/token) and 19.3 % lower at 64 (5.880 vs
  7.289); it does not meet the plan's "10/10 and speed" baseline rule, and the default
  CPU path fails quality. Speed was noisy because of host load, but no run shows a gain
  for q_a,shared. q8 itself still fails `de_himmel`. This is a blocker for
  Phase 1/2: fix or price the measured CPU split (and its arithmetic difference from the
  GPU/F32 path) before using q_a,shared as the default Gate 1 baseline.

### Long prompts

- **4K EN (`prompt_en.txt`, 4095 tokens, 128 generated):** q_a,shared with
  `ARES_DS4_CPU=0`, release-local, seeded cache: prompt 130.29 tok/s (31.2 s), decode
  5.854 tok/s (170.83 ms/token), hash `4abbb1040580db1e` (matches the earlier 4K hash),
  coherent. Load was 121.6 s because of disk contention, load 1m 7.0-8.7 (sample max 9.3),
  wall 53.6 s. Raw: `/tmp/ares-plan-p0/long4k_qas_cpu0/`. Not run: q8 4K in this release.
- **32K EN (`prompt_en_32k.txt`, `prompt_en` repeated 8 times = 32,760 tokens, 128
  generated):** `q_a,shared with `ARES_DS4_CPU=0`, release-local, seeded cache: prompt 32,760
  tokens at 71.92 tok/s (455.5 s; host load 17.6-46.8), decode 3.740 tok/s
  (267.40 ms/token), hash `87af151052742fa9`, finish=length, coherent (it continues the
  document text). Server load took 131.6 s (130.3 s weights; disk contention), wall
  489.6 s; RSS peak 50,828 MB; GPU after load 20,149/1,844 MiB. Raw:
  `/tmp/ares-plan-p0/long32k_qas_cpu0/`. The q8 long prompts (4K and 32K) were not run:
  the 32K prefill alone took 7.6 minutes under load, and the default CPU path already
  failed Gate 1 quality. Long-result caveat: both long runs used `ARES_DS4_CPU=0` to
  isolate the model/selector from the failing default CPU path, so their decode speeds
  are not directly comparable to the default-path Gate 0 numbers.

### Raw artifacts

Under `/tmp/ares-plan-p0/` (dev machine only): build logs and `.meta`; `bin/` frozen
binaries; Gate 0 `A1/ B1/ B2/ A2/` (server log, request/breakdown logs, responses,
texts, summary.json); trace `T1/ T2/` (`server.log`, `request.log`, `trace.log`,
`breakdown.log`, `summary.json`, `analysis.txt`); Gate 1 `gate1_q8/ gate1_qas/
gate1_qas_cpu0/` (server.log, response/summary/text per prompt, summary.json);
`gate0_tables.md`, `gate1_tables.md`; long `long4k_qas_cpu0/`, `long32k_qas_cpu0/`;
`prompt_en_32k.txt`; helper scripts `run_phase0.py`, `run_trace.py`, `run_gate1.py`,
`run_long.py`, `analyze_trace.py`. `cuobjdump` resource usage and head SASS are in
`/tmp/ares-plan-p0/ds4-resource-usage.txt` and `head_q6k.sass`.

## CPU expert kernel audit (2026-12-25)

Host-only follow-up to the Gate 1 `q_a,shared` regression: the release run with the default
`ARES_DS4_CPU=measured` gave 8/10 coherent (`de_himmel` loops markdown headings, `fr_ciel`
repeats the prompt), while `ARES_DS4_CPU=0` gave 10/10 with the earlier hashes. No GPU code,
server or GPU test was run for this audit.

### What was checked

The DeepSeek-V4.1 file's routed experts are mixed by layer (20 layers IQ1_S/IQ1_S/IQ1_S, 14
IQ1_S/IQ1_S/IQ2_XXS, 6 IQ2_XXS/IQ2_XXS/IQ2_XXS; `NOTES-ds4-memory.md` §4). The written CPU
kernels in `crates/runtime/src/expert_store/cpu/{kernels.rs,tables.rs,mod.rs}` were compared
with `ares-quant`'s ggml decoders, the CUDA decode kernels (`EngIQ1S`, `EngIQ2XXS` and
`ares_ds4_swiglu_clamp_quant`), and the layouts the job builder uses:

- IQ1_S grid, 11-bit index nibbles, 3-bit scale and bit-15 delta sign; IQ2_XXS 8-bit grid
  indices, four 7-bit sign indices with parity, and 4-bit scale. All codebook entries are
  covered by the new tests.
- Sums of 8 and 16 blocks, the delta term with the biased `grid_plus1` table, the per-block
  scale multiply (`d/8` for IQ1_S, `d/8` for IQ2_XXS), and the f32 accumulation order.
- `maddubs`/`madd` saturation bounds: IQ1_S products are at most 2 * 2 * 127 = 508 per pair
  (i16 limit 32767) and at most 2 * 508 * 120 = 121920 in the i32 pair sum; IQ2_XXS has at
  most 2 * 43 * 127 = 10922 per pair and at most 677164 per i32 pair sum. No saturation or
  signedness hazard in either format; the sign steps and IQ1_S delta tables are correct.
- F16 scale conversion (`F16C`), including zero, subnormal, negative and maximum finite f16;
  hidden value quantization (`amax / 127`, halves away from zero), hidden sums/scales per
  16 values, and `Order::Values` for the IQ1_S/IQ2_XXS down kernels.
- The SwiGLU clamp (gate capped above, up clamped both sides), CPU row masks and pick order,
  that only RAM misses (not residents, shared expert, or link picks) go to the CPU, and that
  the CPU result is copied back to the matching pick index before the weighted adds.

There was no sign, index, scale, nibble, layout, pick-order or saturation bug in the IQ1_S /
IQ2_XXS kernels. The written gather and loads forms and the AVX2/VNNI wrappers agree.

### Fix

The CPU SwiGLU computed `silu` with f32 `exp` and division (`x / (1 + exp_f32(-x))`), while
the DeepSeek device path (`ares_ds4_swiglu_exact` in `kernels/ds4.cu`) and
`deepseek41::reference::silu_f32` compute it in f64 and cast to f32. The CPU `silu` now uses
the f64 formula, and the test reference uses the same. A host test
(`cpu_audit_swiglu_uses_the_exact_silu_of_the_device_and_reference`) fails at `gate = 2` and
`gate = 3` for the old f32 formula and passes with the fix.

### Coverage and residual error

New host tests in `crates/runtime/src/expert_store/cpu/kernels.rs`:

- `cpu_audit_iq1_s_written_kernels_cover_codebook_entries_and_extreme_scales` and
  `cpu_audit_iq2_xxs_written_kernels_cover_codebook_entries_and_extreme_scales`: every
  codebook entry, every scale/delta/sign pattern, activation codes including +-127, zero and
  extreme hidden tiles; gate/up and down, gather and loads, against scalar dequantized dots.
- `cpu_audit_iq1_s_and_iq2_xxs_error_statistics`: a written job against the same-rounded
  activation reference on one random expert of each real layer type (512 x 256, block scales
  from 1/1024 to 1/128), after the silu fix:

| Expert types | max abs | mean abs | max rel | mean rel | rel RMS |
| --- | ---: | ---: | ---: | ---: | ---: |
| IQ1_S / IQ1_S | 1.025e-7 | 1.054e-8 | 9.497e-6 | 5.079e-7 | 1.606e-7 |
| IQ1_S / IQ2_XXS | 1.126e-6 | 1.739e-7 | 3.073e-5 | 7.860e-7 | 2.143e-7 |
| IQ2_XXS / IQ2_XXS | 2.027e-5 | 2.921e-6 | 2.147e-5 | 3.172e-7 | 8.982e-8 |

`max rel` and `mean rel` floor the denominator at `1e-3 * max |reference|`; the pure
relative RMS is below `2.2e-7`. The residual comes from the order of f32 additions (CPU
vector lanes and `hsum` versus the CUDA warp reduction), not from the block arithmetic. It is
tiny continuously, but the hidden values are int8-quantized: a `1e-7` relative gate/up
difference times a code up to 127 is about `1e-5` code units, so roughly 0.05 of the 2304
hidden codes of an expert can cross a rounding boundary per pick; across 6 experts and 40
layers that is of order ten code flips per token. That is enough to change hashes and to flip
near-tie tokens on this knife-edge quant (the class bisect is already non-monotonic and q8
loops `de_himmel`), which explains the `de_himmel` / `fr_ciel` trajectories without a wrong
quant decode. Under `ARES_DS4_CPU=measured` the split also varies with host timing, so which
experts see the CPU rounding changes between runs.

### Follow-up GPU test needed

On a release build with `ARES_DS4_F32_CLASSES=q_a,shared` and a seeded/fresh cache, rerun the
10 Gate 1 prompts at 128 tokens for `ARES_DS4_CPU=0`, `ARES_DS4_CPU=cpu` and
`ARES_DS4_CPU=measured` (the first two with a quiet host), checking coherence, hashes and
`logprobs=5` margins. If `cpu` still loops after the f64-silu fix, it is the remaining f32
accumulation-order difference; then either keep `ARES_DS4_CPU=0` as the quality baseline or
implement a CPU accumulation order that matches the CUDA warp reduction bit for bit before
using the CPU split by default. No GPU test was run here.

Host run: `cargo test -p ares-runtime --lib cpu_audit -- --nocapture` (test profile,
`ARES_CUDA_ARCHS=75`, target `/home/iris/Documentos/ares-ds4-target`): 4 passed, 0 failed.

## Plan execution after reboot: merged state, clean Gate 0 and Gate 1 CPU modes (2026-12-25)

Status: measured on merged `ds4/dspark` at `7b3f82c` with the `release-local` binary
`39f83ef345ee5ba996e5b7913ad4613064c6cac275fd907d68f581dde0bcde31`. This run recovered
from a host reboot during a parallel build/load session; `/tmp` was cleared, so the old
Gate 0/1 raw directories and scripts no longer exist. No model files or source commits were
lost. The branches merged here are `ds4/plan-gpu` (`05a0c00`, `43f0b0e` release
profile/trace/docs), `ds4/plan-cost` (`4f4b692`, `73c9da4` split/queue/workers),
`ds4/plan-phase3` (`165cf42`, `99bffa7`, `60e033b` prefetch observe), `ds4/plan-cpu-audit`
(`2d65b4d` exact f64 silu in CPU jobs) and `ds4/plan-head` (`162fc30`, `7f33b4e` opt-in fast
Q6_K precise head kernel).

### Durable benchmark harness and recovered prompts

- New persistent harness outside the repository: `/home/iris/Documentos/ares-bench/` with
  `bench.py`, `gate_prompts.json`, `prep_prompts.py`, `prep_code_orig.py` and `prompts/`.
  Runs are under `/home/iris/Documentos/ares-bench/runs/<tag>/` (server log, responses,
  per-prompt breakdown, summary.json). This survives a reboot; `/tmp` must not hold the
  only copy again.
- Exact 4K prompts were regenerated against the model tokenizer: `prompt_en.txt` and
  `prompt_de.txt` are 4095 tokens; `prompt_code.txt` is the original 14958-byte, 4096-token
  code prompt built from the four files at commit `08fb693` plus the rolling-checksum tail.
  The three Gate 0 hashes reproduce the historical values (`0da2d92c5b218f83`,
  `edd8f9bc7b19ba8e`, `bdb2387003336994`), confirming the texts match.
- The exact 10 Gate 1 prompts were recovered from the session history into
  `gate_prompts.json`; with `q_a,shared` and `ARES_DS4_CPU=0` all ten hashes reproduce the
  earlier Gate 1 table, so comparisons remain valid.

### Build and clean Gate 0 baseline (`ARES_DS4_CPU=0`, 4K, 256 greedy tokens)

- `cargo build --profile release-local -p ares-server` at `7b3f82c`: 145 s, 208 MiB binary
  (`sha256 39f83ef3...`); root disk 37 GiB free. The fat-LTO `--release` profile was not
  built. A 59 s load (58.1 s engine start) used 55214.5 MiB RSS; GPU after load
  20365 MiB used / 1642 MiB free of 22528 MiB. Host load was 2.8-5.5 (1m), no other heavy
  process. `--ram 50G --row-cache 256M --context 131072 --parallel 1 --batch-size 1024
  --ubatch-size 1024 --devices 0 --backend cuda --drafters none`, fresh cache seeded with
  `expert-profile-ds4.bin` under `9f1b8f1e5e3e60c3445e4edd3546b39d.experts`.

| Prompt | Prompt tok/s | Gen tok/s | ms/tok | Hash | GPU ms | Dense | Attn | Experts | Head | Store spin | Wait RAM | Wait file |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| en | 149.10 | 8.072 | 123.89 | `0da2d92c5b218f83` | 84.80 | 29.97 | 32.51 | 13.53 | 8.77 | 43.17 | 36.40 | 9.11 |
| de | 160.36 | 8.407 | 118.95 | `edd8f9bc7b19ba8e` | 85.29 | 30.16 | 32.71 | 13.57 | 8.84 | 37.41 | 29.78 | 9.78 |
| code | 107.02 | 5.962 | 167.73 | `bdb2387003336994` | 90.02 | 33.39 | 33.21 | 13.84 | 9.57 | 82.52 | 44.15 | 41.56 |

This is one clean pass; EN/DE are higher than the earlier noisy 7.59/7.72 release pair but
still below the plan's 9-9.5 target. Code remains SSD-bound (spin 82.5 ms, wait file
41.6 ms). Quiet alternating repeats are still owed before claiming a speed delta.
Raw: `/home/iris/Documentos/ares-bench/runs/baseline_gate0_cpu0_v2/`.

### Gate 1 CPU-mode check (`ARES_DS4_F32_CLASSES=q_a,shared`, 128 greedy tokens)

| Mode | Coherent | Median tok/s | Range | Load 1m | Hash evidence |
| --- | ---: | ---: | ---: | --- | --- |
| `ARES_DS4_CPU=0` | 10/10 | 7.010 | 5.409-8.192 | 3.4-4.5 | all 10 match the historical CPU=0 table |
| `ARES_DS4_CPU=measured` | 9/10 | 7.068 | 5.705-8.300 | 4.1-10.2 | 9 of 10 hashes differ from CPU=0; `de_himmel` repeats |

- `CPU=0`: hashes `01bcc46a...`, `6806e6b6...`, `1bc1ba3d...`, `1b4cd028...`, `9c9099fa...`,
  `d57d3f4b...`, `0a9818b9...`, `58b0a947...`, `70076cac...`, `d7c358de...` (all coherent).
  Raw: `runs/gate1_qas_cpu0_7b3f82c/`.
- `measured` after the f64-silu and CostModel fixes: `de_himmel` (`79f3e5db76abed9d`) first
  gives a correct paragraph and then repeats `## Antworten:`/`Der Himmel ist blau, weil die
  Rayleigh`; it is the only failure. `fr_ciel` (`44614383e3ff96da`) is now coherent (it
  looped before the fixes), so the fixes improved 8/10 to 9/10 but do not meet the 10/10
  rule. Other hashes: `en_sky cbcdd76d...`, `en_debug 973d8115...`, `de_tests db384a4b...`,
  `code_python 61b3d805...`, `code_rust 8f114c61...`, `list_coffee bcc01919...`,
  `table_lang 70076cac...`, `mix_http c7659b5b...`. Speed is not an A/B win: host load was
  higher than the CPU=0 run, and decode tok/s medians are within 1 %.
- Breakdown shows the CPU split does take work off the device (`experts_ms` ~10-12 vs
  ~13.8; `wait_ram_ms` ~18-26 vs ~30-40), but the residual f32 accumulation-order
  difference changes tokens at this knife-edge IQ1_S precision. Raw:
  `runs/gate1_qas_measured_7b3f82c/`.

Verdict: do not promote `ARES_DS4_CPU=measured` or `cpu` to the quality baseline with
`q_a,shared`; keep `ARES_DS4_CPU=0` as the Gate 1 baseline until CPU accumulation matches the
device reduction bit for bit (or an explicit quality gate accepts the difference). The next
GPU work is the alternating 4K CPU-mode/workers comparison, the Q6_K head-fast GPU test and
A/B, and Phase 3 observe/prefetch measurement.

### Host checks on merged state

`cargo fmt --all -- --check`, `cargo check -p ares-model -p ares-runtime -p ares-server`
(`ARES_CUDA_ARCHS=75`), `cargo test -p ares-runtime --lib cpu_audit` (4 passed),
`cargo test -p ares-quant --test q6_k_fast` (2 passed) and `python3 tools/check-doc-links.py`
pass. Full workspace tests/clippy and GPU tests have not been rerun on `7b3f82c`.
