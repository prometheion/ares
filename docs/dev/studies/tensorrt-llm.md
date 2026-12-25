# What Ares can take from TensorRT-LLM

[TensorRT-LLM](https://github.com/NVIDIA/TensorRT-LLM) now has open kernels per model and card
(`tensorrt_llm/_torch/modeling_v2/models/`), among them Qwen3.8-27B in NVFP4, Qwen4-35B-A3B and Flash-Next
(`qwen4_exp`), DeepSeek-V4.1-Flash with its DSpark drafter, and Mistral Large 4. Read at commit `aa6af504`
(2026-12-25) against Ares at `0a281120`. Written 2026-12-25, not kept current. Nothing was built, and no GPU
was used.

**In short.** Little of it can be ported to cards with 12 to 16 GB. The best results came from the
comparison: Ares sends 4 MB with every decode round past the dense limit, where one row needs some
10 KB, takes no model drafts inside tool calls, and keeps routers at twice the bytes they need. NVIDIA's code confirms the largest known lever for prompts, the
stream mixers. For DeepSeek it has a plain reference beside almost every part.

**Whose number it is.** *Theirs*: written in their source, on their cards. *Trace*: our reading of an existing
`nsys` trace: Qwen4-35B-A3B IQ3_XXS, four agents, an RTX 4070 alone, 7 prompt passes and 58 rounds, taken
beside a busy drive. *Host*: a small script on the CPU, on local files or made-up data. *Estimate*: our arithmetic.

## What is there

- **Licence.** Apache-2.0, except the directories `LICENSE` names: `internal_cutlass_kernels` and the
  `trtllmGenKernels` and `contextFusedMultiHeadAttention` binaries. Closed are their usual expert steps for the
  35B, the wide expert steps of DeepSeek and most dense attention. Never copy from there.
- **Cards.** The `qwen4_exp` targets run on classes 10.3 and 10.7 only (`qwen4_exp/archs.py`), and many of their
  kernels use an instruction (`tcgen05`) that GeForce cards do not have: ideas, not code. Only two 27B targets and
  one DeepSeek target are for class 12.0, tuned on an RTX PRO 6000 with 188 multiprocessors.
- **Form.** Most kernels are written in Python (CuTe DSL, Triton). Taking one is a rewrite.
- **Memory.** In the mixture targets read here every expert lies in VRAM.

## What to take, in order

The order is: several requests at once, then speed with little RAM, then one request. All of it holds for
classes 8.6, 8.9 and 12.0 unless the line says otherwise.

| # | What | Gain | Effort | Output | Belongs to |
| --- | --- | --- | --- | --- | --- |
| 1 | [Send only the used part of the inbox](#1-the-inbox) | 5 % of the kernel time of passes, 0.19 ms a round (trace); about six times that on PCIe 3.0 x4 (estimate) | hours | same bits | #541, #540 |
| 2 | [The model's drafts inside tool calls](#2-drafts-inside-tool-calls) | not known: no A/B so far sends `tools` | small | unchanged | #544 |
| 3 | [Prompt mixers that fill the card](#3-the-prompts-stream-mixers) | 13 to 22 % of the kernel time of passes (estimate) | medium to high | last bits | #541, #545 |
| 4 | [Routers in BF16](#4-routers-in-bf16) | VRAM: 41 MiB on the 35B, 84 on Mistral 5 Nano, 120 on Flash-Next (host) | small | same bits | #542 |
| 5 | [A recurrent state of half the size](#5-the-recurrent-state) | 63 to 32 MiB a checkpoint on the 35B, 150 to about 77 on the 27B | small to medium | near ties | #542 |
| 6 | [FP4 prompts for MXFP4 files on the NVFP4 instruction](#6-fp4-prompts), class 12.0 | about half the activations' rounding error at the same rate (host) | part of #444 | about int8's error | #444 |
| 7 | A state saved where two prompts part | the rows from the last checkpoint to the fork, for the next request that parts there | small to medium | near ties | #540 |

### 1. The inbox

A step sends its record, its attention plan and its hand-over list in one copy, from the first byte to the last.
The plan's room is reserved for the widest step, and the list lies behind it
(`crates/model/src/mixture/part/frame.rs:374`). So past the dense limit every copy is 4.0 MB
(`mixture/part.rs:2384`, `mixture/part/pass.rs:856`). One row needs some 10 KB.

- **Trace.** One such copy in each of the 58 rounds, 0.19 ms on average. In passes one for every layer and
  micro-batch, 120 of 2387 ms of kernels. These passes ran kernels for only half of their time, so 5 % of the
  kernels was 2.6 % of the pass. On a card kept busy it comes close to 5.
- **Estimate** for PCIe 3.0 x4 at 3.3 GB/s: 1.2 ms a round and 0.2 s for a turn of 2000 tokens.
- **Fix.** For rounds, put the list before the plan. A round of one row then sends about 45 KB, since the
  record and the list keep their widest room; that is small enough. Prompts need more: a plan of 512 rows holds 3.2 MB of ranges
  that the host writes as zeros and the device fills in. Leave them out of the copy, after checking
  that nothing reads a range the device did not write. And only attention layers need a plan at all.
  Vulkan shares this code.

### 2. Drafts inside tool calls

Ares asks its MTP block or DFlash for drafts only where the next token is free
(`crates/runtime/src/sampling.rs:374`), since a chain that knows no grammar "would mostly be cut". The body
of a tool call is bound by its schema, so it gets n-gram drafts alone.

- **Theirs** (tokens a step, three drafts, Llama 3.1 8B and 3.3 70B on H200,
  `docs/source/blogs/tech_blog/blog12*.md`, table 1): a drafter without the grammar reaches 2.33 and 2.30 on JSON
  Schema Bench, with it 2.55 and 2.50, n-grams 1.89 and 1.87. Each number counts the model's own token
  too, so without the grammar 1.3 of three drafts are accepted, with it 1.5, by n-grams 0.9. Where the prompt
  already holds the answer's text (JSON Mode Eval) n-grams come close: 2.59 and 2.44 against 2.65 and 2.60.
- **Ares is ready for it.** The chain runs before the round, its forbidden drafts are cut, and every row is
  verified with its own mask. "Not built" in
  [structured-output.md](../architecture/structured-output.md#drafts) describes an older design.
- **To change:** that gate; the chain's rows, which would all get the first row's mask
  (`crates/runtime/src/conductor/step_record.rs:726`: only the first link may keep it); an acceptance of
  its own for bound rows.
- **Measure first.** `tools/agent-load.py` and `tools/agent-replay.py` never send `tools`, so no A/B so far could
  show this. Add tool calls, and three or four sub-agents that start together.

### 3. The prompt's stream mixers

Known from [radiance.md](radiance.md#what-is-worth-taking-largest-first), levers 1 and 4. NVIDIA is a second
engine that does it: down and inject cut along K, and one kernel for up, gate and mean, so that the gate
values never reach memory (`qwen4_exp/ops/hc/qwen4_exp_hc_up_gate_mean.py`, class 10 only: the idea). In the trace
a mixer takes 0.7 ms for 512 rows, 30 % of the passes' kernels, while its two costliest products run on 8 and
4 blocks of a card with 46 multiprocessors. We expect 0.2 to 0.4 ms. The cheap tests are in radiance.md. **This is the
largest lever here for several agents**; it stands third only because the first two are small.

### 4. Routers in BF16

NVIDIA keeps DeepSeek's router in BF16. Every router we have is BF16 that a converter widened to F32: all 41 of
the 35B, 48 of Flash-Next and 28 of Mistral 5 Nano are exact in it (host). Ares even widens a BF16 router
at load (`crates/model/src/mixture/load.rs:343`). DeepSeek's routers would take 300 MiB as F32.

- **How.** Test the values at load, never the model's name, and take the type that is exact. `AresBF16` and
  the wide path's BF16 product exist. The router kernels, the prediction's and Vulkan's need the type.
- **Gain.** Room for some 30 more experts of the 35B at IQ3_XXS. Half the bytes of kernels that take 0.32 ms a
  round in the trace: 0.1 ms or so.

### 5. The recurrent state

- **Checkpoints: use f16, not a new format.** Rounding once in f16 moves the logits by a KL of 1e-8
  ([kernels.md](../architecture/kernels.md#the-state-in-f16)), but checkpoints are still f32. Halving them
  gives RAM back to the experts and halves what the prompt cache writes for them.
- **The live state: int16 rows with an f32 scale each**
  (`qwen3_5/qwen3_8_27b_nvfp4__sm_120__tp1/ops/ssm/_gdn_state_q8.py`), perhaps better than f16. It is rounded at every token.
  *Theirs*, GPQA: int16 88.1, f32 87.9, int8 rows 84.9, FP8 rows 60.7. The kernel's comment says f16 and bf16
  fail the same check, but their deployment guide gives 87.88 for a bf16 state, so the case against f16 is open.
  Ares has a live f16 state already: a KL of 1e-6 to 3e-6 over 1000 tokens, growing with length
  ([kernels.md](../architecture/kernels.md#the-state-in-f16)). *Host*, made-up updates, 8192 tokens: f16 is off by 0.35 %, int16 by 0.04. Costs a new
  format in the delta kernels of both backends. Decide between f16 and int16 by a KL over a long text.

### 6. FP4 prompts

NVIDIA rounds activations to FP4 with one term, and has no trick against its loss.

- **Host**, error of a product: activations 9.5 %, weights 9.5, both 13.4. With two activation terms, as
  [basalt.md](basalt.md) proposes, 0.9 %. int8 has 0.5 to 0.7.
- **New for #444:** MXFP4 weights fit the NVFP4 instruction too, a power of two for 32 values becoming two equal
  scales. Two terms then leave 0.8 to 0.9 % instead of 1.4 to 1.7 on the MXFP4 instruction.
- **K- and i-quants stay out.** Turning them into FP4 is a second rounding of 8 to 9.5 %. Two activation terms do not
  help, since the weights' error stays.
- **K and V.** NVIDIA computes them again in FP8 in wide steps (`modeling.py:512` of the 27B's target). Any path
  of Ares with one term must keep them out of FP4 too.

### Smaller, or to be tried on paper first

| What | Why it waits |
| --- | --- |
| Prompt attention over the union of some rows' picks (`qsa_sparse_gqa_rowtile.py`) | *Theirs*: 1.3 to 1.6 ms against 2.95 at 8192 rows, on class 10.3. At most 5 to 7 % of a pass's kernels here (estimate), and Radiance saw nothing in its engine. Count the unions on the host first. #541 |
| Mixers on tensor cores from 2 rows (`qwen4_exp_hc_decode_rows_tc.py`) | 0.7 of 17 ms at 2 rows, 2.5 of 30 at 7 (estimate). One kernel must serve 1 to 8 rows, or a row's bits change with the window. #545 |
| The delta rule with a history of 16 tokens | 0.6 of 22 ms at three requests (estimate). It must fold at fixed positions, not when full as theirs does, or the text depends on the drafts. #545 |
| SwiGLU inside the dense product, by the row order of the unpacked weights (`nvfp4GateUpSwigluSm120.cu`) | 2 to 4 % of a dense prompt (estimate). For the work that unpacks dense weights once a step. #545 |
| Small prompts held a few rounds so that others join (`py_executor.py:13136`) | A rule for several prompts in one pass, which must exist first. #540 |
| Later MTP links that reuse the first link's picks | 0.05 to 0.17 ms a link (estimate), drafts only. #544 |

**Two frames in flight (#341, now in #540) can be struck for one card:** under 2 s of an 89 s run with four
agents pass between steps, 0.02 of 24.4 ms on the 27B (measured by Ares).

## For DeepSeek-V4.1 (#320)

Paths are under `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/`; `sm_120` is its
`flash_mxfp4__sm_120__tp4_moe_tp2_ep2/`. All Apache-2.0.

**A reference beside each part**, in plain torch, for steps 3 and 4 of
[our build order](deepseek-v41-flash.md#10-the-order-to-build-it). Copy the function: the package imports CUDA.

| Part | File |
| --- | --- |
| Packed rows; pooling, latent, index key; rotation; the order of storing | `ops/attention/csa2_pack_rows.py`, `csa2_compressor.py`, `csa2_rope.py`, `csa2_store_rows.py` |
| Picks and candidates; attention with the sink | `sm_120/ops/attention/csa2_indexer_sm120.py`, `csa2_fa2_attention.py` |
| Hyper-connections; router; clamped SwiGLU | `ops/residual/hc_*.py`; `sm_120/ops/moe/dsv4_gate_route.py`; `ops/activation/clamped_swiglu.py` |
| Engram's hash, rows, gate | `engram_hash.py`, `ops/engram/engram_lookup.py`, `ops/residual/engram_gate.py` |
| Rows a cut prompt keeps; the drafter | `ops/attention/csa2_decoder_replay.py`; `tensorrt_llm/_torch/models/modeling_dspark.py` |

**Two things our study had wrong or leaves out:**

1. The indexer's `wq_b` is FP8 in the checkpoint (it has a `.scale`), so its input is rounded with `round8`. Only
   `wk` and `weights_proj` are not. Corrected there with this page.
2. A cut between cards must also carry `pre`, 4 values a row. NVIDIA refuses to cut by layers for this
   reason (`tensorrt_llm/_torch/models/modeling_deepseekv41.py:4955`).

**Traps they met:**

- `log2` is not exact at powers of two and can double a scale: read the exponent's bits.
- `packE2M1x2` (`cpp/tensorrt_llm/kernels/compressorKernels/compressorKernels.cu:159`) returns 0 below class
  10.0, without an error.
- Their fused hyper-connection kernel (`cpp/tensorrt_llm/kernels/mhcKernels/mhc_fused_fma.cuh`, plain f32,
  all classes) adds partial sums with atomics when it is cut. More than two in any order do not give the
  same bits twice, so take it uncut or sum in a fixed order.
- A broken drafter leaves the answers right and shows only in acceptance. *Theirs*, GSM8K, greedy, GB300: 3.37 to
  3.42 tokens a round with five drafts, 2.88 to 2.91 with three. Where the drive decides, start with three.
- Blog 26 describes V4. Its ratios, hash routing and drafter head are not V4.1's.

DSpark's confidence, `sigmoid(logit)` multiplied along the chain, is the chance Ares's draft policy asks for.
Their scheduler over all requests is the rule Ares already has.

## What not to take

- **One-term FP4 by default, or FP4 on both sides in decode**: the output gets worse.
- **Their Marlin, FP8 attention and delta rule for the 27B.** GeForce cards halve bf16 and plain FP8 with f32
  sums, and Ares's delta rule needs less time for each multiprocessor (estimate).
- **Several copies of a matrix, one for each step width, or the whole n-gram table in RAM by default**: VRAM and
  RAM are what is short.
- **FP8 index keys**: 2.4 % other picks by their own count, 0.04 % with Ares's f16.
- **Launch chaining (PDL)**: at most 0.5 us a launch on the 5060 Ti (measured by Ares), class 9.0 and later.
- **Fixed shares for agents, draft lengths by batch size, offline price tables**: Ares prices each step live.
- **All that serves many cards**: rank balancing, routing between servers, split serving, NVLink.

## Not checked

- No gain above was measured on a card. Each needs an A B A B.
- Not read: the vision parts, most of the class 10.3 variants, their Marlin template and the main kernel of
  their decode attention. Of the Python executor only the paths for batching, prefixes and grammars were read.
- Whether int16 or f16 states hold on our models over long texts. And how often agents' prompts part inside a
  message; elsewhere a checkpoint already lies there.
- How much DeepSeek's cut to the last rows costs in answers. NVIDIA publishes one floor for both ways.
