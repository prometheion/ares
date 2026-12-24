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
