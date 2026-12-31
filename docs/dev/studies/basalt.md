# What Ares can take from Basalt's kernels

Basalt (https://github.com/jesdga95/basalt, MIT) is an engine for NVIDIA Blackwell alone (12.0 and
the GB10's 12.1) that runs Qwen4-35B-A3B, Flash-Next, the 27B and others with experts in RAM. It
forks Strata (MIT) and adapts kernels from Infernix (https://github.com/Wallawalla47/Infernix),
NInfer (https://github.com/Neroued/ninfer), ingine-batch (https://github.com/satellitedown/ingine-batch),
all three Apache-2.0, and from ggml (MIT). This study reads its kernels at commit `d2a53006`
(2026-12-07, release 0.7.1), cloned to `/var/tmp/ares-survey/src/basalt`, and asks what Ares can take
from them, above all for Blackwell (issue #25: FP4 and FP8 there, and Basalt). It was written
2026-12-07 and is not kept current. Paths are relative to the Basalt repository unless they start
with `crates/`.

Every source named here may be taken under Ares's rules (MIT or Apache-2.0); a port credits Basalt
and, where Basalt credits one, the project it adapted the code from (its `THIRD_PARTY_LICENSES`
names the file of each).

## What the Qwen4-35B pack holds

The published pack (`Qwen4-35B-A3B-NVFP4.basalt`, 34.4 GB; `docs/precision/qwen4-35b-a3b.md`):

| Part | Format |
| --- | --- |
| Routed experts | NVFP4: E2M1 codes, a UE4M3 scale per 16 values, an FP32 scale per matrix; rounded against statistics of each expert's inputs (weighted scales, then GPTQ error feedback) |
| Dense projections (attention, delta-net, QSA, shared expert) | int8 rows, one FP32 scale per row (amax / 127) |
| Output head | int8 rows with an FP32 row scale |
| Hyper-connection down and up matrices | FP8 E4M3 rows with a BF16 scale per row |
| n-gram table | IQ4_NL, read from the SSD (or locked in RAM) |
| Router, delta-net alpha and beta, indexer, PLE key and value | BF16 |
| MTP drafter | Q8_0 and BF16 dense, Q2_0 experts |
| DFlash 2 drafter (RadixArk's) | Q8_0 projections, BF16 convolution and selector |

The experts' NVFP4 blocks are ggml's (type 40: 64 values in 36 bytes, four UE4M3 scales and 32 bytes
of codes), read in place by every expert kernel (`kBRowBytes = kKTile / 64 * 36` in
`src/prefill/moe_fp4.cu`). The dense NVFP4 matrices of other packs are "planes" (codes, then the
scales in 512-byte tiles), which `include/basalt/kernels/nvfp4_planes.hpp` makes from ggml's blocks
by moving bytes: the same length, nothing rounded.

## The arithmetic per part, against Ares

**Expert decode** (`src/models/qwen4exp/kernels/dec_moe*.cuh`, `src/kernels/cuda/iq_kernels.cu`,
`src/kernels/cuda/nvfp4_grouped_mma.cuh`). Activations are q8_1 (int8, a scale per 32), as in Ares.
The model page's "decode windows run the routed experts with 16-bit activations" is not what the
qwen4exp kernels do: every row dot reads `block_q8_1`, and `docs/precision/qwen38-flash-next.md`
says "Decode activations are int8 (q8_1) into every quantized matmul". For NVFP4 a code is turned
into an int8 by a byte permute (`nvfp4_frag_s8`: the E2M1 levels doubled are the integers 0, 1, 2, 3,
4, 6, 8, 12) and a 16-value sub-block is one exact int32 product on `mma.m16n8k16.s8`, scaled once in
f32. GGUF types go through ggml-derived row dots (`row_dot_multi`, `row_dot_sub8`: eight lanes a row
where K is short). A row's bits do not depend on how many rows share the window. One persistent
"glue" kernel per layer plans the VRAM share inside the block (groups of entries per expert from a
shared mask), publishes the q8_1 rows of the misses to mapped host memory for the CPU pool and a
peer card, rings their doorbells, and waits on a landed word; the VRAM share has a variant that
streams weight tiles into shared memory with `cp.async.bulk` and an mbarrier, several items ahead,
plus `cp.async.bulk.prefetch.L2` for the next ones.
*Ares:* the same activations and integer sums (`mmvq*.cuh`, `expert_ffn.cuh`, `expertrows*.cu`),
its own device plan and its own handoff to the CPU (kernels poll a table entry the host writes:
`docs/dev/architecture/host-memory.md`). Its NVFP4 kernels turn the codes into the same doubled
integers by a byte table (`ares_table16_with` in `mmvq_more.cuh` and `mm_types_more.cuh`); the
many-row kernels are still 1.35 to 1.45 times as slow for NVFP4 as for the other 4-bit types at 8
and 64 rows on the RTX 4070, cause not found ("Speed of the kernels by type" in
[`kernels.md`](../architecture/kernels.md)), and Basalt's grouped kernel (one exact int32 `mma` per
16-value sub-block, the scale once after it) is a reference for that, not a new idea. No bulk copies
(Ares builds for 8.6, 8.9 and 12.0 from one source; `cp.async.bulk` needs 9.0).

**Expert prompts** (`src/prefill/moe_fp4.cu`, adapted from Infernix's grouped NVFP4 GEMM;
`moe_mmq.cu`, ggml's MMQ; `moe_mxfp8.cu`). For NVFP4 experts and chunks of 1 024 tokens or more
(`docs/models/qwen4-35b-a3b.md`): each token row is rounded once to FP4 (a token scale amax / (6 x
448), a UE4M3 scale per 16 values, codes by `cvt.rn.satfinite.e2m1x2.f32`), and the experts run on
`mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64` (W4A4), 64-token tiles against
128 weight rows, eight warps, a four-stage `cp.async` pipeline, the SwiGLU with the expert's tail
scales fused into the gate/up epilogue, H stored as BF16 and rounded to FP4 again for down. A TMA
variant (a producer warp beside eight consumers, one tensor map per expert) takes the widths that
fit, the 35B's among them. An option rounds each row to **two FP4 terms** (the row, then the error the
first rounding leaves, under one token scale): about 8 bits at the FP4 rate times two, used for
Inkling, Gemma 4 and Qwen3.6 but not for qwen4exp. GGUF experts take MMQ (q8_1, int8 `mma`).
*Ares:* the many-row kernels with int8 or f16 tiles per type, chosen by a probe at load
(`Kernels::measure_prefill_path`); NVFP4 there decodes to f16 tiles ("f16 sums" on Blackwell).

**Dense decode** (`src/models/qwen4exp/kernels/dense_tc.cu`, `src/kernels/cuda/window_gemm*.cu`).
Persistent tile kernels: 16 rows a tile, 512-value chunks through a ring of `cp.async` slots issued
across tile boundaries and before the programmatic-launch wait (weights are constant), one int8 `mma`
per 32-value block of Q8_0, the K-quants and the int8 rows, the block sums added in a fixed order.
NVFP4, BF16 and FP8 matrices take `window_gemm`: f16 `mma` on codes widened exactly, K cut into
slices whose count depends on the shape and the card, never on the rows.
*Ares:* the few-row kernels of the device layout (`mmr.cuh`, f16 `mma` on decoded codes, `cp.async`
ring for 9 to 16 rows) and the file's layout (`dp4a`); the same ideas, measured per card at load.

**Dense prompts** (`src/prefill/fp4_dense.cu` from Infernix's `nvfp4_a4_tma_kernel`,
`q8_gemm.cu`, `i8_gemm.cu` and `fp8_gemm.cu` from NInfer's row-scaled schedules). All four are TMA
kernels: tensor maps, an mbarrier full/empty ring, a producer warp or warpgroup beside eight
consumer warps (`setmaxnreg` moves registers to the consumers in the FP4 one), 128-byte swizzle,
the scales applied once per block (Q8_0) or once at the end (int8 rows: one int32 sum over all of K,
then row scale times token scale). BF16 outputs leave through shared memory by TMA stores.
*Ares:* `mm.cuh`, `mm_types*.cuh` with `cp.async` and `ldmatrix`, int8 or f16 tiles; 55 to 69 TOPS on
the RTX 5060 Ti at 1 024 rows (the table in [`blackwell.md`](../experiments/blackwell.md)).

**Hyper-connections** (`hc_fused.cu`, `hc8_gr.cu`, `fused_gr*.cu`, `hc_fp8_mix.cu`, the last a
verbatim port of NInfer's FP8 gated-residual mix chain). The read of a layer is one chain: R' = R +
the pending write times its gate, the row norm, the down product, SiLU, the injection dots, the up
product with the gated mean of the streams in its epilogue. Flash-Next's matrices are 8-bit copies
with an f16 scale per 32 values (`hc8`: the content of a Q8_0 block); the 35B's are E4M3 rows with a
BF16 row scale, and the prompt path rounds the activations to E4M3 per token.
*Ares:* the stream mixers as Q8_0 products and separate small kernels; on the 35B they are 4.0 ms of
a 16.6 ms decode step on the RTX 4070, 168 GB/s, a third of the card's bandwidth ("Where a decode
step goes" in [`qwen4-35b.md`](../experiments/qwen4-35b.md)), the largest single cost a kernel could cut.

**Gated delta rule** (`src/kernels/cuda/gdn_prompt.cu`, from Infernix's chunked formulation). Prompts
run the delta rule in chunks of 16 tokens: per chunk the solve (I + L)^-1 diag(beta), the decayed q.k
products and cumulative decays, then K S and Q S on TF32 / BF16 `mma` and the state carried in FP32
across chunks. Decode runs a fused kernel.
*Ares:* `layer_delta.cuh` walks the rows of a segment one after another on CUDA cores, also in
prompts: with the convolution, norms and SwiGLU 20.6 ms of a 512-row prompt step of the 27B on the
RTX 4070 (the prompt table in [`kernel-profile.md`](../experiments/kernel-profile.md)).

**Attention and QSA** (`qsa_select*.cu`, `qsa_dec_*`, `qsa_prompt_*`, `kv_*.cu`). The indexer, the
top-k of cells, decode attention fused with the K/V write (int8 with an fp16 scale per 64, q4_0 with a
Hadamard rotation, k8v4, k8v5), int8 prompt attention after Infernix. *Ares* has its own selection,
indexer and attention (`q4_select.cuh`, `q4_indexer.cuh`, `attn_*.cuh`) and richer rotated K/V
formats (q8 to q4); nothing here was found that Ares lacks.

**Router** (`native_router.cu`, a port of llama.cpp's `topk-moe.cu`; `route_tail_skip.cu`, a lossy
rule that drops a miss of low weight). *Ares* has the same top-k and its pruning rules.

**Drafters.** The MTP block with a draft vocabulary and Q2_0 experts, as Ares has. The DFlash 2
drafter (`src/models/qwen4exp/decode/dflash2.cpp`) takes as its taps "the next layer's block input
(the hyper-connection read's mixed rows, before attention)", "what the drafter was trained on"
(`include/basalt/models/qwen4exp/decode/dflash2.hpp`, `decode/verify/record_layer.cpp`), and finds
each row's 16 candidates on an int8 head by tensor cores without writing the logits
(`head_topk`, from NInfer's fused linear top-k). *Ares* tapped the plain mean of the four streams R
after the first mixer's read when this was written, not the read's mixed rows, which are normed and
gated per stream (`hc8_gr.cu`: mixed[d] = mean_c xn[c,d] * sigmoid(q_up[c,d] . lo)); since #544 it
taps the mixed rows for the 35B (`crates/model/src/mixture/part/dflash.rs`, "Its taps").
Its record of that time did not know which one the drafter was
trained on ("RadixArk's DFlash2 drafter" in [`qwen4-35b.md`](../experiments/qwen4-35b.md)).

**Launches.** Nearly every kernel starts as a programmatic dependent launch (`include/basalt/kernels/pdl.hpp`:
`launch_pdl`, `pdl_wait`): it may begin while the kernel before it ends, reads its constant weights
and stages them, and waits (`griddepcontrol.wait`) before it reads anything an earlier kernel wrote.
Verify windows are captured as graphs per row count; a qwen4exp window with CPU experts is not
(the host serves each layer's CPU experts). *Ares* has graphs for the 27B's steps (3 % faster) and
none for Flash-Next's layers, and no programmatic launches.

## Measured

### Basalt's own numbers

- **Quality, Qwen4-35B** (quality suite against vLLM's BF16): the published pack KLD 0.0721, top-1
  93.71 %. On the subset of `docs/precision/calibrated-nvfp4.md`: NVFP4 with error feedback KLD 0.0966
  and top-1 91.86 %, with the plain amax / 6 rule 0.1191; **unsloth's UD-Q4_K_XL, the GGUF Ares runs,
  0.0675 and 93.30 %**, at about 5.3 bits per expert weight against NVFP4's 4.5. The GGUF is the better
  file.
- **Activations.** W4A4 in decode would raise KLD from 0.0718 to 0.1074, so decode keeps 8-bit (q8_1)
  activations. W4A4 in prompts of 1 024 tokens or more: KLD 0.0611 against 0.0537 on the long
  conversations, "at about twice the prompt-read speed". Two FP4 terms per row on Inkling's experts:
  KLD 0.00264 against 0.00252 through MMQ and 0.00407 with one term, "about 1.5 times as fast as
  through MMQ" (`docs/precision/inkling2.md`). On Flash-Next's whole prompt MMQ is 17 to 19 % slower
  than W4A4 (16k: 6 456 against 7 807 tokens/s; `docs/precision/qwen38-flash-next.md`): the experts are
  only a part of a prompt.
- **Speed, Qwen4-35B, RTX 5090** at 400 W, int8 K/V, all experts in VRAM: decode 313 tokens/s
  without drafts, 392 to 529 with MTP, 369 to 1 080 with DFlash 2 (prose to structured output); prompts
  of 16k and 32k 32 715 and 31 173 tokens/s.
- **Speed, Qwen4-35B, RTX 5060 Ti 16 GB** (the community runs in `docs/community/runs/qwen4-35b-a3b/`,
  2026-12-06 and 07, one card, `--kv int8`, DFlash 2 on, experts partly in RAM, eight runs on
  machines with 48 to 126 GiB of RAM): prompt 16k 5 157 to 8 135 tokens/s, 64k 5 076 to 9 010;
  decode 135 to 169 tokens/s on prose and 158 to 197 on conversation (draft lengths 1.8 and 2.3),
  structured output with draft lengths near 6.8.

### Ours

- **Ares on the same 5060 Ti.** The 27B UD-IQ2_XXS decodes at 43.5 tokens/s and reads prompts at 943
  (2k and 8k); the prompt kernels give 55 to 69 TOPS at 1 024 rows (`blackwell.md`). On the
  development cards the 35B reads prompts at 1 359 to 1 578 tokens/s and decodes at 39 to 78 ("Speed by
  placement" in `qwen4-35b.md`).
- **The 35B on that card, both engines** (2026-12-25, Basalt 0.11.0 with its NVFP4 pack, Ares with
  UD-Q4_K_XL, "Qwen4-35B-A3B against Basalt 0.11.0" in [`blackwell.md`](../experiments/blackwell.md)):
  decode without drafts 61 to 77 tokens/s against 95 to 109 up to 32K, 63 to 70 against 75 to 103 at 128K;
  with the best drafter 87 to 147 against 156 to 389; cold prompts 1 840 against 7 090 tokens/s at 16K; four
  agents 19.2 against 38 turns a minute.
- **The tensor cores' rates, per instruction** (2026-12-07, `/var/tmp/ares-basalt/bench/mma_peak.cu`:
  operands in registers, four independent chains per warp, eight blocks of four warps per
  multiprocessor, the best of five; the 5060 Ti under the test machine's lock, the RTX 4070 and
  3060 under the local one). TOPS, two operations per multiply-add:

| Instruction | RTX 5060 Ti (12.0) | RTX 4070 (8.9) | RTX 3060 (8.6) |
| --- | ---: | ---: | ---: |
| int8 `m16n8k32`, s32 sums | 203 | 260 | 109 |
| f16 `m16n8k16`, f32 sums | 52 | 66 | 27.5 |
| f16 `m16n8k16`, f16 sums | 103 | 130 | 54 |
| bf16 `m16n8k16`, f32 sums | 52 | not run | not run |
| e4m3 `m16n8k32`, f32 sums | 104 | 132 | - |
| e4m3 `kind::f8f6f4`, f16 sums | 205 | - | - |
| e2m1 `kind::f8f6f4` without scales, f32 sums | 104 | - | - |
| MXFP8 `kind::mxf8f6f4.block_scale`, f32 sums | 203 | - | - |
| NVFP4 `kind::mxf4nvf4.block_scale.scale_vec::4X m16n8k64`, f32 sums | 406 | - | - |
| MXFP4 `kind::mxf4.block_scale.scale_vec::2X m16n8k64`, f32 sums | 406 | - | - |

  Three things follow. On the 5060 Ti the block-scaled FP4 products run at twice the int8 rate and
  eight times the f16 rate with f32 sums. The GeForce cap halves f32 sums of f16, bf16 and plain FP8,
  but **not the block-scaled kinds**: MXFP8 with f32 sums runs at the full int8 rate. And FP8 never
  beats int8 on these cards (the 4070 runs it at half the int8 rate), so it pays only where the weights
  are FP8 already and are not integers in disguise.
- **Basalt's FP4 and Q8_0 prompt kernels on the 5060 Ti** (`fp4_dense` at 17 408 x 5 120, `q8_gemm` at the
  same shape, and one 35B expert layer through `fp4::run_batch` on random NVFP4 blocks): 0.30 ms at 512
  rows (302 TOPS; 291 with the rounding of the activations), 0.98 ms (94 TOPS), and 1.23, 1.27 and
  2.03 ms at 512, 1 024 and 4 096 rows. Ares takes 1.59 ms for the same NVFP4 product and 1.58 for the
  Q8_0 one.

## What GGUF can carry

ggml's types today (the llama.cpp tree of 2026-11-17): MXFP4 (39), NVFP4 (40), Q1_0 (41), Q2_0 (42)
and **F8_E4M3 (43)**, one E4M3 byte per value with no block scale; llama.cpp's converter keeps an FP8
checkpoint's tensors in it and writes the per-tensor scale as a separate `<name>.scale` tensor. Its
converter writes an NVIDIA NVFP4 checkpoint as type 40 and adds `<name>.scale` (the checkpoint's
`weight_scale_2`, one FP32 per matrix) and `<name>.input_scale`. Ares knows 39 to 42 and not 43, and no
Ares model reads a `.scale` tensor beside an NVFP4 matrix.

| Basalt's form | In a GGUF | How Ares would get it |
| --- | --- | --- |
| NVFP4 experts (ggml blocks) | type 40, byte for byte, with `.scale` per matrix | as they are; the FP4 kernels read the blocks in place |
| NVFP4 dense matrices (planes) | type 40 | a repack at load that moves bytes (`nvfp4p::from_blocks`), as Ares lays out its i-quants |
| int8 rows with an FP32 row scale | no type | from Q8_0 only by rounding again; from BF16 or F16 once. Not worth it for GGUF files |
| Q8_0 planes | type 8 | a repack at load, lossless |
| FP8 rows with a row scale | type 43 plus `.scale`, only with a scale per tensor | a new type in Ares; no Qwen GGUF uses it today |
| FP4 or FP8 activations | not a file matter | the kernels round them, against any of the above |
| K-quants, i-quants | their own types | no exact FP4 form: E2M1's eight levels are not uniform, so a Q4_K or IQ4 code cannot become an FP4 code without rounding the weights again |

So Blackwell's FP4 tensor cores reach Ares only for NVFP4 (and MXFP4) GGUFs. For Unsloth's quants the
fast paths stay int8 and f16, where Basalt's gain is the kernels' structure (TMA, warp
specialisation), not the instruction.

## The levers, ranked

Ranked by what each is worth to Ares's files and cards over what it costs. "All" means Ampere, Ada
and Blackwell; "9.0+" Blackwell here (Hopper too); "12.0a" an arch-specific build of Blackwell
(`sm_120a`, and `sm_121a` for the GB10), which neither runs on 8.x nor is portable PTX: such kernels
need a module of their own, loaded only on such a device.

1. **DFlash 2's taps on qwen4exp: the read's mixed rows.** (Done, #544.
   All. GGUF: nothing to carry. An idea
   from Basalt, a change of a few lines.) Hand the drafter the block input of the layer after each
   target layer, as the first mixer's read writes it (normed and gated per stream), instead of the
   plain mean of the four streams. Basalt says that is what the drafter was trained on and runs
   it with drafts of 1.8 to 6.8 tokens on the 5060 Ti; Ares measured 0.93 drafts right of three at the
   first load, and every decode with the drafter was slower than without (under load, not A/B-grade). The first check is the acceptance on the
   eight server questions, the second whether SGLang's capture agrees (the branch that has it is not
   in our survey).
2. **The hyper-connection read and write as fused chains.** (All. GGUF: Q8_0 carries the content of
   Basalt's `hc8` copies; layout at load. A port of `hc8_gr.cu` and the relevant parts of
   `hc_fused.cu` / `fused_gr*.cu`, credit Basalt.) The stream mixers are 4.0 ms of the 35B's 16.6 ms
   decode step on the RTX 4070 at a third of the bandwidth; at the bandwidth they would be about
   1.4 ms, 15 % of a step, and Flash-Next has the same mixers. The FP8 version (`hc_fp8_mix.cu`, NInfer)
   is not needed for that: the bytes are the same within 6 %.
3. **NVFP4 experts in prompts on the FP4 block-scaled tensor cores.** (12.0a. GGUF: type 40 as it is.
   Kernels nearly as they are: `src/prefill/moe_fp4.cu` with its quantizers, credit Basalt and
   Infernix.) 406 TOPS on the 5060 Ti against the 103 at most of the f16-sum path Ares takes for NVFP4
   today. Take the two-term rounding by default (about q8_1's error) and one term as the faster choice,
   as a path the load measures beside the others (`measure_prefill_path`), never forced. Before it:
   NVFP4 GGUFs made by llama.cpp's converter carry `.scale`, which Ares must apply (or refuse the file)
   first; and the gain reaches only files with NVFP4 experts, which for Qwen4-35B are worse than
   UD-Q4_K_XL (above). Worth it when such files are what Blackwell users bring.
4. **Programmatic dependent launches.** (9.0+. GGUF: nothing. A port of `pdl.hpp`, 157 lines with its comments,
   then one `pdl_wait` in each kernel before its first read of earlier results.) A kernel stages its
   constant weights while the one before it ends; it works inside graphs. The 27B's gaps between
   launches were 1.3 ms of a step on the RTX 4070; on Blackwell, where Basalt's 35B steps take about
   3 ms, the share is larger. On 8.x the wait compiles to nothing, so one source serves every class.
5. **Weight tiles by bulk copy in the decode expert kernels and the prompt GEMMs.** (9.0+ for
   `cp.async.bulk` and TMA; the same ring with `cp.async` on 8.x. An idea with Basalt's
   `dec_moe.cuh` TMA path and `nvfp4_grouped_mma.cuh` as the reference.) Ares's expert decode kernels
   are its first lever already (half the bandwidth on the RTX 4070, [`kernel-profile.md`](../experiments/kernel-profile.md));
   Basalt's answer is one bulk copy per tile, several in flight, and an L2 prefetch of the next. The
   prompt side (`q8_gemm.cu`, `i8_gemm.cu`, TMA with a producer warp) is the reference for getting
   Ares's 55 to 69 TOPS at 1 024 rows nearer the 203 of int8 on the 5060 Ti; how near Basalt's own
   Q8_0 kernel comes on the card is the owed measurement above.
6. **The chunked delta rule for prompts.** (All: bf16 and tf32 `mma` are 8.0. A port of
   `gdn_prompt.cu`, credit Basalt and Infernix.) Replaces the row-by-row walk of `layer_delta.cuh`
   in prompt passes; the walk is a few percent of the 27B's prompt step, more on the hybrids'
   recurrent layers at long prompts. Measure the share on Flash-Next and the 35B first.
7. **F8_E4M3 as a weight type.** (8.9+ for FP8 `mma`; 12.0 runs MXFP8 block-scaled at the int8 rate.
   GGUF: type 43 with `.scale`. An idea.) Lets Ares open GGUFs of FP8 checkpoints as they are. No
   speed over int8 on any of our cards (the table above); only if such files appear for our models.
8. **The draft head's top 16 without logits** (`head_topk`, NInfer's fused linear top-k). (All. A
   port.) Saves writing and scanning the logits of seven rows a draft; small beside a step.

Not to take: W4A4 in decode (Basalt measured the loss and did not take it); the converter's
calibrated rounding (Ares opens GGUFs and makes none but its drafters' Q4 and Q2); int8 rows with a
row scale for GGUF dense matrices (only by rounding Q8_0 again, for 6 % fewer bytes).

## The levers again, on 0.11.0 (2026-12-25)

Release 0.11.0 (`14a54d72`, 2 456 commits after the one above; `/var/tmp/ares-survey/src/basalt-0.11`)
read for what is new in its kernels, and the ranking by what a real step of the 35B showed on the
5060 Ti (the section of `blackwell.md` named above).

**New in its kernels since `d2a53006`** (most of the change is files split by role):

- **Experts in decode on tensor cores** (0.7.3): the NVFP4 tiles by bulk copy (`src/kernels/cuda/expert_tma.cuh`,
  `moe_tile.cu`) with 16-bit activations also when experts lie in RAM, and a tile shape by the number of
  pairs. The quality is the same as with 8 bits (KLD 0.0708 against 0.0713).
- **The head as bit planes** (`i8p_head.cu`, `q6k_vhead.cu`): a pass over the upper 6 bits of 8 finds the rows
  that can be among the best, and only those are computed whole. 0.91 instead of 1.2 ms a step (estimate).
- **Weights loaded before the wait** in the hyper-connection chain (#1723, #3046), and wide windows of it in
  tiles of 16 tokens.
- A split of prompt attention over long unions (`qsa_prompt_union_split_d.cuh`) beside the union walk, batches
  of up to 128 rows, windows of 32 rows for repeating text (`--spec 32`), an MXFP8 pack of the 35B, and a mode
  in which two cards share every layer.

**There already, and passed over above.** The text on attention says that nothing was found that Ares lacks.
The measurements say otherwise:

- **Sparse attention on tensor cores** (`qsa_dec_attn_body_verify.inc`, after NInfer's `sparse_gqa` compact
  kernel): spans of 128 cells whatever the window, tiles of 32 staged ahead by `cp.async`. For prompts eight
  rows walk the union of their blocks once (`qsa_prompt_union*`, after NInfer).
- **The hyper-connection read of a prompt** (`hc_read_kernel`, `gr_up_mix_q_kernel` in
  `prefill/kernels_body_hc.inc`): one kernel writes, norms, injects and encodes, and the up product takes the
  gated mean in its epilogue, so no gate goes through memory.

**Ranked by the milliseconds of a real step.** Decode at 1 / 4 / 8 rows (steps of 13 / 21 / 31 ms); prompt
as seconds of a 16K prompt of 7.9 s. All are estimates from the measured kernels unless marked.

| What | Decode saves, ms | Prompt saves, s | Cards | Size, risk |
| --- | --- | --- | --- | --- |
| 1. The mixers of a prompt: K of `down` cut into pieces, `inject` in the norm's kernel, one f16 copy; then one fused read as Basalt's | | 1.2; 1.9 with the fused read | all | small, low; then medium |
| 2. The mixers from 1 to 8 rows by one kernel on tensor cores (f16, eight columns, Q8_0 as stored) | 0.4 / 1.6 / 3.3 | | all | medium; a row's bits must not change with the window |
| 3. Sparse attention staged and on tensor cores (a port of `verify_attn`); for prompts the union of eight rows | 0.4 to 0.7 / 0.8 / 1.1 | 0.6 | all | medium; formats q7 to q4 need the rotated path |
| 4. The record and the plan of a micro-batch sent once, the plan only to attention layers | | 0.7 at PCIe 4.0 x4 | all | small |
| 5. The device layout for a mixture's dense matrices and head | 0.3 / 0.5 / 1.6 | not measured | all | small: the dense pipeline has it |
| 6. NVFP4 experts in prompts on FP4 tensor cores | | 0.9 | 12.0 | large; only NVFP4 files, one term loses quality |
| 7. Dense int8 products by TMA (94 against 58 TOPS) | | 0.4 | 9.0 and later | medium |
| 8. Programmatic launches | at most 0.4 | | 9.0 and later | not worth it |

Levers 1 and 2 are built and 3 was tried and dropped (2026-12-26, `blackwell.md`, "The mixers after
it"): a cold 16K prompt 1 810 to 2 200 tokens/s, four agents 18.8 to 21.2 turns a minute, the mixers of a
step 1.98 / 3.17 / 4.96 to 1.61 / 1.87 / 2.05 ms. What was left of lever 1, the fused read (one kernel from the
write to `down`'s input and one from `up` to the gated mean), is built since 2026-12-28 (`blackwell.md`, "A
prompt's mixers without the gate in memory"): a read of 512 rows takes 261 instead of 342 us in the 35B, a
cold 16K prompt gains 1.5 %. The 135 us estimated for Basalt's need its BF16 residual and its FP8 rows.

What moved against the list above:

- **The hyper-connections (2) stay first, but not where this study put them.** One row gains little by
  now. Several rows and above all prompts do.
- **FP4 for experts (3) falls behind for the 35B on a 16 GB card.** In a pass of 2 048 rows the experts'
  kernels are 0.19 of 0.90 s, and the pass waits longer than that for the experts the CPU computes. FP4 is
  worth most to a dense model whose file is NVFP4: there the products are nearly all of a prompt, and 57 TOPS
  become 291 with one activation term, about half that with two (estimate).
- **Programmatic launches (4) are out** (measured), and TensorRT-LLM's page says the same.
- **NVFP4 GGUFs exist now, and people use them.** On 2026-12-25 Hugging Face lists dozens, one 27B with 1.3
  million downloads. The four files of the 35B whose headers we read have a `.scale` per expert that is not
  1, so Ares refuses all of them (#471).
