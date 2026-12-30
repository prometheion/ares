# Mistral 5 Nano (NemoChonk-Nano-95B-A7B): what it asks of Ares

A study of 2026-12-24 for [#411](https://github.com/prometheion/ares/issues/411). Mistral 5 Nano is
to be the first model on the mixture pipeline after that is made general
([#320](https://github.com/prometheion/ares/issues/320) follows it), and the one that work is tested
with. So this study asks four things. What does the model compute, exactly? What of it does Ares
have? What does it take on 12 GB of VRAM? What does the mixture pipeline assume that this model
breaks, and in which order is it built?

Nothing was built or run. No weights were downloaded. This study is not kept current. A second reader
checked it against its sources the same day, recomputed its numbers and corrected it.

**How claims are marked.**

- **[code]**: read in code or in a file's header, with file and line.
- **[values]**: read from the small F32 tensors of the UD-Q4_K_XL file.
- **[measured by ...]**: a number somebody published. Not repeated here.
- **[calculated]**: arithmetic of this study from shapes and sizes.
- **[estimate]**: a judgement or a model with assumptions, which stand beside it.

## 0. The result in short

- 40 blocks: 32 with a recurrent mixer (a delta product), 8 with sparse attention. 28 of them have
  experts, 4 a dense part, 8 nothing behind the mixer.
- **The experts are the model**: 14 336 of 3.19 MiB each, 44.6 GiB of 49.7. A token uses 280.
  They were trained in MXFP4, so the "Q4" file holds them without loss.
- **K and V are small**: 4352 bytes a token in q8, 544 MiB at 128K, 4.25 GiB at a million. The
  recurrent state is 30 MiB.
- **The streams are simpler than #411 says.** The 3 x 3 matrix is diagonal in the reference and in
  the file. A write scales each stream and adds.
- **The router reads the streams before the mixer runs.** The host can know a block's experts one
  mixer earlier than today. No other model of the plan has this.
- **On the 12 GB card with 22 GiB of RAM**, UD-Q4_K_XL has 56 % of its experts in memory. The drive
  decides its speed. UD-IQ2_XXS (26.8 GB) fits whole into VRAM and RAM.
- Four things break first in Ares. Every layer must have three-matrix SwiGLU experts. The indexer
  must pool more than one cell. Its selection ranks all negative scores as equal, and this model has
  negative scores. Its buffer of scores would take 1 GiB of VRAM at a million tokens.

## 1. Sources

| Short | What | State |
| --- | --- | --- |
| **P** | `params.json`, model card and licence of [NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) | revision `001e8a39` |
| **R** | The reference: Mistral's [vLLM fork](https://github.com/mistral/Mistral5-NemoChonk-Preview) (Apache-2.0). Files below are in `vllm/models/mistral/mistral_large5/nvidia/` | commit `16916ca8` |
| **G** | GGUF headers: [Unsloth](https://huggingface.co/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF) and [ggml-org](https://huggingface.co/ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF) | revisions `230bd636`, `f3fb9c7e` |
| **L** | [llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT) | commit `50283ac0` |
| **B** | [Basalt](https://github.com/jesdga95/basalt) (MIT) | commit `13d11c0b` |
| **C** | [Caldera](https://github.com/yassinsolim/caldera) (MIT), Basalt on HIP | release 0.7.3, an archive without a commit |
| **D** | [Radiance](https://codeberg.org/StillDeadcode/radiance) (Apache-2.0) | an archive without a commit |
| **S** | [Strata](https://github.com/Niko1221/Strata) (MIT): its [guide to the model](https://github.com/Niko1221/Strata/blob/b931c30634583e5db46bb8ef95433b13d588c249/docs/NEMOCHONK.md) and its [packs' card](https://huggingface.co/strata-engine/NemoChonk-Nano-95B-A7B-Preview-Strata) | commit `b931c306` |

Paths behind a short name are in that project. Paths without one are in Ares, at `17bba22a`. The
two studies of the same day are not on `main` yet: **the pipelines study** (branch
`docs/study-pipelines`) has the design this one builds on, and **the DeepSeek study** (branch
`docs/study-deepseek`) the other model.

**There is no paper of the model** that this study could find. The card and the code are the
sources. The recurrent part follows [DeltaProduct](https://arxiv.org/abs/2502.10297), and the router
in front of the mixer the idea of the
[shortcut-connected mixture](https://arxiv.org/abs/2404.05019).

**A trap in R.** It has a second folder, `nemotron_shortcut`, with a relative of this model whose
indexer has one query head. The checkpoint with `params.json` runs `mistral_large5`.

## 2. The model at a glance

From P, checked against the metadata in G [code]. Keys have `nemochonk.` in front.

| What | Value | Key |
| --- | ---: | --- |
| `N`, width | 3072 | `embedding_length` |
| Blocks | 40, and 1 for the draft block | `block_count`; `nextn_predict_layers` only in a file that holds the block |
| Vocabulary; context | 262 144; 1 048 576 | `vocab_size`; `context_length` |
| Residual streams | 3 | `hyper_connection.count` |
| Recurrent heads; key width; value width | 24; 128; 64 | `ssm.group_count`, `.time_step_rank`; `.state_size`; `.inner_size` is 24 x 64 |
| Updates a token; convolution | 3; 4 taps | **no key**: 3 follows from the shape of `attn_k`; `ssm.conv_kernel` |
| Attention blocks | 3, 7, 12, 17, 22, 27, 32, 36 | `attention.head_count_kv` is 1 there, 0 elsewhere |
| Q heads; K and V heads; width | 16; 1; 256 | `attention.head_count`, `.key_length`, `.value_length` |
| Indexer heads; width; picks | 4; 128; 2048 cells | `attention.indexer.head_count`, `.key_length`, `.top_k` |
| Dense blocks; their inner width | 0, 1, 38, 39; 12 288 | `feed_forward_length`, one value a block |
| Blocks with a mixer alone | 2, 6, 11, 16, 21, 26, 31, 35 | both width lists are 0 |
| Experts; picks; inner width; input | 512; 10; 4096; 768 | `expert_count`, `expert_used_count`, `expert_feed_forward_length` (one a block), `moe_latent_size` |
| Router | sigmoid, normalized, times 3.16, bias on the score | `expert_gating_func` 2, `expert_weights_norm`, `expert_weights_scale`, `router_bias_space` |
| Clamp of the activation | 16 | **no key**: L sets it (`src/models/nemochonk.cpp:26`) |
| Epsilon of RMS norms; of the indexer's | 1e-5; 1e-6 | `attention.layer_norm_rms_epsilon`; `attention.layer_norm_epsilon` |

`rope.freq_base` is in the file and means nothing: **there is no rotary embedding anywhere**. Order
comes from the recurrent blocks and from causality.

`params.json` counts 72 layers: mixers and feed-forward parts apart. The GGUF joins them to 40.

One token [code: R `model.py:447-685`, `:783-831`; L `src/models/nemochonk.cpp:237-281`]:

```
h[s] = token_embd[token]                                 for the streams s = 0, 1, 2
for each block:
    a = rms(sum_s attn_read[s] * h[s]) * attn_norm
    if the block has experts:
        c = rms(sum_s moe_read[s] * h[s]) * ffn_pre_exp_norm       h as it is BEFORE the mixer
    h[s] = attn_keep[s] * h[s] + attn_write[s] * mixer(a)
    if the block has a feed-forward part:
        f = rms(sum_s ffn_read[s] * h[s]) * ffn_norm
        u = dense(f)    or    shared(f) + routed(c)
        h[s] = ffn_keep[s] * h[s] + ffn_write[s] * u
y      = rms(sum_s head_read[s] * h[s]) * output_norm
logits = output @ y
```

`rms(x) = x / sqrt(mean(x^2) + 1e-5)`. The head is a matrix of its own, not the embedding.

## 3. The parts, exactly

### 3.1 The streams

Each half has 3 read weights, 3 write weights and 3 keep weights. They are constants of the block,
not functions of the text. The checkpoint stores logits [code: R `wide_residual.py:176-202`]:

```
read = sigmoid(r);   write = 2 * sigmoid(w);   keep = 1 - 0.1 * sigmoid(-k)
```

The converter applies this once and stores `keep` as a diagonal matrix [code: L
`conversion/nemochonk.py:151-159`].

| Tensor, `blk.N.` in front, all F32 | Shape |
| --- | --- |
| `hc_attn_read.weight`, `hc_attn_write.weight`, `hc_ffn_read.weight`, `hc_ffn_write.weight` | `[3]` |
| `hc_moe_read.weight` (blocks with experts) | `[3]` |
| `hc_attn_mix.weight`, `hc_ffn_mix.weight` | `[3, 3]` |
| `hc_head_read.weight` (no block) | `[3]` |

**The matrix is diagonal.** In all 72 of them every value off the diagonal is exactly 0, and the
diagonal lies between 0.900 and 0.967 [values]. #411 speaks of a full matrix.
So a stream can be written in place, alone. A loader should read the three diagonal values and refuse a
file whose others are not 0.

- **Ares today.** Streams, a pending write and a read fused with it, for Qwen4's mixer, whose weights
  come from the text through a low-rank product (`crates/model/src/blocks/mixer.rs`).
- **New.** One small kernel: write, one or two reads, norm, and the rounding of the result for the
  next product. R and B fuse the same steps (R `wide_residual.py:116-237`; C
  `src/models/mistral5/kernels/streams.cu`).
- **Shared with.** Nobody. DeepSeek and GLM mix streams by weights computed from the text.

### 3.2 The recurrent mixer: a delta product

The gated delta rule Ares has, with three updates a token instead of one, value heads half as wide as
key heads, and the gate in front of the norm [code: R `gdp.py:122-203`, `:930-959`, `:1526-1573`; L
`src/models/nemochonk.cpp:377-428`].

```
(q, k1, k2, k3, v1, v2, v3) = silu(conv(attn_q @ a, attn_k @ a, attn_v @ a))
      conv: each of the 16 896 channels over its last 4 inputs
q, k1, k2, k3:  x / sqrt(sum(x^2) + 1e-6)                    a head of 128 values each
decay = exp(ssm_a * softplus(ssm_alpha @ a + ssm_dt))        one a head; ssm_a is negative
b1, b2, b3 = sigmoid(ssm_beta @ a)                           three a head

S = decay * S                                                S is [64 values, 128 keys] a head, f32
for i = 1, 2, 3:   S = S + bi * (vi - S ki) ki^T
o = S q / sqrt(128)
out = attn_output @ (rms(o * silu(attn_gate @ a)) * ssm_norm)          rms over each head's 64 values
```

- The decay acts once, before the first update. The read comes once, after the third.
- `S` starts at 0. The reference keeps it in f32, as it was trained (R `gdp.py:890-902`).
- `1 / sqrt(128)` cancels in the norm but for its epsilon. All the engines read here have it.

| Tensor, `blk.N.` in front | Shape | Type in UD-Q4_K_XL |
| --- | --- | --- |
| `attn_q.weight`, `attn_k.weight`, `attn_v.weight` | `[3072, 3072]`, `[3072, 9216]`, `[3072, 4608]` | Q8_0 |
| `attn_gate.weight`, `attn_output.weight` | `[3072, 1536]`, `[1536, 3072]` | Q8_0 |
| `ssm_alpha.weight`, `ssm_beta.weight` | `[3072, 24]`, `[3072, 72]` | Q8_0 |
| `ssm_conv1d.weight` | `[4, 16896]` | F32 |
| `ssm_a.weight`, `ssm_dt.bias`, `ssm_norm.weight` | `[24]`, `[24]`, `[1536]` | F32 |

**The order of the updates in the GGUF is not the checkpoint's.** K, V, beta and the taps are stored
update by update: all 24 heads of the first, then of the second, then of the third (L
`conversion/nemochonk.py:94-97`, `:124-128`, `:162-163`).

**`ssm_a` reaches -2550** [values]. With `ssm_alpha @ a` at 0 that head's exponent is -9039. The decay
is then 0, which is right, and no code may take its logarithm back. The other 767 heads lie between
-55 and 0 there. Ares's chunk kernel adds the exponents up over 16 rows and takes differences
(`crates/cuda/kernels/layer_delta_chunk.cuh:230-248`). Behind an exponent of -9000 an f32 sum is only
good to about 5e-4, so that head needs a test of its own.

- **Ares today.** The delta rule row by row and in chunks of 16 rows on the tensor cores
  (`crates/cuda/kernels/layer_delta.cuh`, `layer_delta_chunk.cuh`), with the same convolution, the
  same epsilon inside the root and the same `1 / sqrt(d)`. Draft windows keep their inputs and replay
  the accepted rows, which carries over.
- **New.** Three updates, values of 64, the other order of gate and norm. In chunks, 16 tokens are 48
  updates and need another control matrix.
- **To port.** Row by row: C `src/models/mistral5/kernels/ops.cu:433-481`. In chunks there are two:
  - S `engine/src/nemochonk/nc_kernels.cu:1806-2240` takes 32 tokens (96 updates) at a time in plain
    f32, without tensor cores, and is built for every class from Turing to Blackwell. Its authors
    report the same results as the row walk but for rounding.
  - B `src/models/mistral5/kernels/gdp_scan_tc.cu` takes 16 tokens on the tensor cores, but copies with
    instructions only Hopper and newer have (`:47-68`). B measured a relative error of the state of
    about 3e-3 for it, against 1e-6 for the f32 walk (`docs/precision/mistral5.md`, "Tensor mode").

  Ares's own chunk kernel hands the state to the tensor cores in f16, so it is of the second kind. S's
  is the safer first step, and which of the two is faster here is a measurement.
- **Shared with.** GLM-5.3-Flash has a delta rule too, with one update and a decay per value.

### 3.3 Sparse attention and its indexer

[code: R `sparse_mqa.py:718-813`, `indexer.py:570-704`; L `src/models/nemochonk.cpp:310-317`,
`:344-375`]

```
Q[e] = (attn_q @ a)[e]       e = 0..15, 256 values each
K, V = attn_k @ a, attn_v @ a                                       one head of 256 values
u[j] = (indexer.attn_q_b @ (layernorm(a) * q_norm + q_norm_bias))[j]        j = 0..3, 128 values each
g    = layernorm(indexer.attn_k @ a) * k_norm + k_norm_bias                  the cell's index key, 128
w    = indexer.proj @ a / sqrt(4 * 128)                                      4 weights, with a sign
score[i] = sum_j w[j] * max(0, u[j] . g_i)                  every cell i up to the row's own
cells    = all of them up to 2048, else the 2048 of the largest score
o[e] = sum over the cells of softmax(Q[e] . K_i / 16) * V_i
out  = attn_output @ (o[0], .., o[15])
```

- `layernorm(x) = (x - mean(x)) / sqrt(var(x) + 1e-6)`. It takes the mean away. `rms` does not.
- The query is normed **before** its product, the key **after** it. The key and the weights read `a`,
  not the normed `a`.
- A cell is scored alone. The row's own cell has no fixed place among the picks, and a cell with a
  negative score can be picked.
- No gate, no norms of Q and K, no rotation, no sinks.
- The model was trained with K, V and the index keys in 8 bits (`fp8_kv_cache` and `fp8_indexer` in P):
  a power-of-two scale per 128 values, 528 bytes a cell for K and V and 132 for its index key. The
  draft block's K and V are the exception (`mtp.dsa.fp8_kv_cache` is false).

| Tensor, `blk.N.` in front | Shape | Type in UD-Q4_K_XL |
| --- | --- | --- |
| `attn_q.weight`, `attn_output.weight` | `[3072, 4096]`, `[4096, 3072]` | Q8_0 |
| `attn_k.weight`, `attn_v.weight` | `[3072, 256]` | Q8_0 |
| `indexer.attn_q_b.weight`, `indexer.attn_k.weight` | `[3072, 512]`, `[3072, 128]` | Q8_0 |
| `indexer.proj.weight` | `[3072, 4]` | F32 |
| `indexer.q_norm.weight`, `.bias`; `indexer.k_norm.weight`, `.bias` | `[3072]`; `[128]` | F32 |

- **Ares today.** The indexer block (`crates/model/src/blocks/indexer.rs`): a sum of rectified
  products over pooled keys, the selection, lists handed to the attention. The kernels' check already
  takes blocks of one cell and 2048 picks (`crates/cuda/src/q4.rs:269`, `:124`). The attention takes 16
  query heads over one of K and V, heads of 256, and no gate (`crates/cuda/src/attention.rs:513`).
- **New.** The weights with their sign, the two layer norms, keys without pooling and rotation, halves
  that do not insist on a gate and on norms, and a selection that orders negative scores.
- **A short way to the weights.** `w * max(0, u . g)` is `sign(w) * max(0, (|w| u) . g)`. So the
  preparation can fold the size into `u`, and the scoring needs one sign per head [calculated].
- **The order of negative scores.** Both selections rank every score with the sign bit as the lowest,
  all alike (`crates/cuda/kernels/q4_select.cuh:89-95`, `crates/vulkan/shaders/q4_select.comp:80-83`).
  For Qwen4 no score is negative. Here a row with fewer than 2048 cells above 0 would fill its list with
  the oldest cells instead of the best. The usual flip of the bits of a negative float ends it.
- **Shared with.** DeepSeek-V4.1-Flash and GLM-5.3-Flash score with the same weighted rectified
  products. The parts without gate and norms serve both and GPT-OSS; the missing gate Gemma 4 too.

### 3.4 Router and experts

[code: R `moe.py:154-199`, `:383-453`, `mlp.py:38-56`; L `src/models/nemochonk.cpp:319-342`]

```
p    = sigmoid(ffn_gate_inp @ c)                                 512 values, in f32
ids  = the 10 largest of p + exp_probs_b                         the bias only chooses
wt   = 3.16 * p[ids] / sum(p[ids])
z    = ffn_latent_down @ c                                       768 values
act(x) = max(0, 16 * tanh(x / 16))^2                             at most 256
e(i) = ffn_down_exps[i] @ act(ffn_up_exps[i] @ z)                768 -> 4096 -> 768, no gate
routed(c) = ffn_latent_up @ (rms(sum_i wt[i] * e(ids[i])) * ffn_routed_norm)
shared(f) = ffn_down_shexp @ act(ffn_up_shexp @ f)               3072 -> 4096 -> 3072
dense(f)  = ffn_down @ act(ffn_up @ f)                           3072 -> 12288 -> 3072
```

- **Router and experts read `c`, the shared expert reads `f`.** `c` is made from the streams before the
  mixer, `f` from those behind it.
- **The sum of the experts goes through a norm.** Every pick must be in it before the norm. A pick
  that comes late cannot be added behind it. A common factor of the weights cancels, but for the
  epsilon.
- Most of `act`'s values are zero once they are rounded to int8, says B's kernel
  (`src/kernels/cuda/mxfp4_down_sparse.cuh:7`: "Most of a ReLU2 row's q8_1 codes are exact zeros"). It
  stores `down` by columns and skips the columns of zeros. The share was not published.

| Tensor, `blk.N.` in front | Shape | Type in UD-Q4_K_XL |
| --- | --- | --- |
| `ffn_up_exps.weight`, `ffn_down_exps.weight` | `[768, 4096, 512]`, `[4096, 768, 512]` | MXFP4, the trained bits |
| `ffn_gate_inp.weight`, `exp_probs_b.bias` | `[3072, 512]`, `[512]` | F32 |
| `ffn_latent_down.weight`, `ffn_latent_up.weight` | `[3072, 768]`, `[768, 3072]` | Q8_0 |
| `ffn_up_shexp.weight`, `ffn_down_shexp.weight` | `[3072, 4096]`, `[4096, 3072]` | Q8_0 |
| `ffn_norm`, `ffn_pre_exp_norm`, `ffn_routed_norm` | `[3072]`, `[3072]`, `[768]` | F32 |
| `ffn_up.weight`, `ffn_down.weight` (4 blocks) | `[3072, 12288]`, `[12288, 3072]` | Q8_0 |

- **Ares today.** 512 experts and 10 picks fit the kernels' limits (`crates/cuda/src/experts.rs:148`,
  `:151`), a width of 768 the many-row kernels' step of 128 (`:1500`), MXFP4 has CUDA and Vulkan
  kernels.
- **New.** The score, the bias, the scale, an expert of two matrices, the activation, the latent
  input with its norm, a second read of the streams.
- **What helps.** What crosses the link for an expert on the CPU is 768 values a row each way, not
  3072. An expert is the size of one of Qwen4-35B-A3B's at Q8_0, 3.19 MiB, so what was measured of
  that model's drive reads carries over.
- **The gap that costs speed** (closed on 2026-12-29). The CPU has no written kernel for MXFP4
  ([kernels.md](../architecture/kernels.md), "Experts on the CPU"): it decodes each row to f32. B has
  AVX2 and AVX-512 kernels for it, and for the columns of zeros (`src/kernels/cpu/mxfp4_avx2.cpp`). S
  has AVX2 kernels (`engine/src/nemochonk/nc_cpu_mxfp4_avx2.cpp`). Both are MIT.
- **Shared with.** The sigmoid with bias and scale: GLM. Bias and scale: DeepSeek. A shared expert without
  a scalar gate: DeepSeek, GLM, and Gemma's dense part. MXFP4: the published files of DeepSeek and of
  GPT-OSS 120B. The activation, the latent input and the router in front of the mixer: none of the four.

### 3.5 What a sequence carries

| State | Shape | Bytes [calculated] |
| --- | --- | ---: |
| K and V | 8 blocks, 512 values a cell | 4352 a token in Ares's q8 |
| Index keys | 8 blocks, 128 values a cell | 2048 a token in f16, 1056 in the trained 8 bits |
| Delta matrices | 32 blocks, 24 x 64 x 128 | 24 MiB in f32, 12 MiB in f16 |
| Convolution | 32 blocks, 3 x 16 896 | 6.2 MiB in f32 |
| The indexer's carry | none: a cell is a whole block | 0 |

A checkpoint of the prompt cache is the recurrent state: 30 MiB. A window of 8 rows keeps 30 MiB of
inputs for its replay.

## 4. The drafter

The release has one MTP block, trained to draft three tokens in a chain [code: R `mtp.py:167-192`,
`:273-297`; L `src/models/nemochonk.cpp:283-308`].

```
x = nextn.eh_proj @ (rms(e) * nextn.enorm, rms(y) * nextn.hnorm)
r = x + attention(rms(x) * attn_norm)
x' = r + shared(rms(r) * ffn_norm) + routed(rms(x) * ffn_pre_exp_norm)
y' = rms(x') * nextn.shared_head_norm;       logits = output @ y'
```

- `e` is the embedding of the token just chosen, `y` the model's last state **behind** `output_norm`. In
  the next link `y'` takes the place of `y`.
- The block is an attention block with experts of its own (512) and its own K, V and index keys. It has
  **one plain residual** and no stream tensors.
- For an image the block takes the picture's rows, not the embedding of the placeholder.

It is a file of its own today: `mtp-...-Q8_0.gguf`, 3.53 GB, 27 tensors under `blk.40.` and the
embedding and the head a second time [code: G]. Without those two it is 1.68 GiB, 1.59 of them experts.
llama.cpp can also write it into the model's file
([ggml-org/llama.cpp#35052](https://github.com/ggml-org/llama.cpp/pull/35052)); then `block_count` is 41.
A loader must take both.

| Who measured it | Without | With |
| --- | ---: | ---: |
| Basalt, RTX 5090, three drafts, conversation / prose / structured (B `docs/models/mistral5.md`) | 269 / 271 / 269 tok/s | 401 / 372 / 1770 |
| Basalt, RTX 5060 Ti 16 GB, the same | 87 / 87 / 86 | 115 / 109 / 503 |
| Strata, RTX 3090, two drafts (S) | 72.5 | 96 |
| llama.cpp, M3 Max, one draft ([#35025](https://github.com/ggml-org/llama.cpp/pull/35025)) | 28.6 | 35.4 |
| llama.cpp, the same, three drafts | 28.6 | 29.0 to 31.5 |

On that machine one draft paid more than three.

- **Ares drafts with it since 2026-12-29**, from its own file or the model's, on the driver of the other
  mixtures (`crates/model/src/mixture/part/mtp.rs`): its experts lie in the tiers and are never waited
  for. Built and measured: [recurrent-kinds.md](../architecture/recurrent-kinds.md#the-draft-block) and
  [the experiments](../experiments/mistral-5-nano.md#drafts).
- **A DFlash2 drafter exists too**:
  [TensorFold/NemoChonk-Nano-95B-A7B-DFlash2](https://huggingface.co/TensorFold/NemoChonk-Nano-95B-A7B-DFlash2),
  1.84 GB, five layers, same licence. Its card gives 2.57 tokens a round over 18 prompts, and 2.42 when
  it samples. Ares runs DFlash2 drafters for Qwen4 but would refuse this one as it is: its fifth layer has
  no window and no rotation, and `crates/model/src/dflash/config.rs:172-181` asks for a window on every
  layer. It is also published as safetensors only, and reads the model **behind** its target blocks,
  where Ares taps in front of them (`mixture/part/dflash.rs:4-8`).

On a small card the block's 1.6 GiB of experts cost the model 510 slots, a third of what the card holds
(section 7). The 35B lost 7 % of its decode that way on this card, with its block in Q4
([qwen4-35b.md](../experiments/qwen4-35b.md), "The MTP block on one card"). So it must be measured.

## 5. Text, calls, images, licence

### 5.1 Tokenizer

`tokenizer.ggml.model` is `gpt2`, `tokenizer.ggml.pre` is `tekken-num3`: 262 144 tokens, the first 1000
of them control tokens, 532 391 merges, `<s>` in front [code: G]. The words [code: L
`src/llama-vocab.cpp:643-657`]:

- letters are cut on their case, as in Ares's `inkling2`, but without contractions;
- **digits go in groups of three from the right**: `1234567` is `1`, `234`, `567`;
- punctuation takes line ends and `/` behind it; the space rules are the usual ones;
- a word that is a token is that token, whatever the merges say.

Ares reads the name: `tekken-num3` is a row of the pre-tokenizers (`crates/tokenizer/src/pretok.rs`), and
the test of the model file compares its token ids with llama.cpp's (`tekken-num3_ids.txt`). Of the
other models only GPT-OSS cuts letters on their case. `</s>` ends a reply and the file names it.

### 5.2 Template

The file's template mirrors Mistral's own tokenizer, version 15 [code: G]:

```
<s>[SYSTEM_PROMPT]...[/SYSTEM_PROMPT]
[AVAILABLE_TOOLS][{"type": "function", "function": {...}}][/AVAILABLE_TOOLS]
[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS]
[INST]...[/INST][THINK]...[/THINK]answer[TOOL_CALLS]name[ARGS]{...}</s>
[TOOL_RESULTS]...[/TOOL_RESULTS]
```

(Without the line breaks.) Tools and settings stand once, in front of the first user turn.

- **It loads in Ares.** The dialect has the filters `map` and `list` and slices whose bounds are
  computed, and the template renders llama.cpp's prompts in the collection test.
- **The model always thinks.** The prompt opens no block, the model writes `[THINK]` itself. There is no
  way to switch it off.
- **Effort is `low`, `high` or `max`.** The template refuses any other word. Ares reads the levels
  off the template (it refuses `minimal`, `medium` and `xhigh`) and takes `max` like the others
  (`crates/tokenizer/tests/reasoning.rs`, `the_levels_of_the_template_of_mistral_5_nano`). The
  default is `high` in the card and the template, `low` in the README of R.
- A JSON schema of the request belongs into `[MODEL_SETTINGS]`.
- Reasoning of earlier turns stays in the prompt where the client sends it back. Then an agent's prefix does
  not change between turns, which suits the prompt cache. A client that leaves it out, or changes the
  effort or the schema, changes the text far in front.
- Sampling by the card: temperature 1, top-p 1, min-p 0.005. The GGUF carries them as `general.sampling.*`.

### 5.3 Tool calls

`[TOOL_CALLS]name[ARGS]{json}`, one after the other, with **nothing behind the object**. The form is
read off the template now: the format has an empty `call_close`, the grammar ends a call at the
bracket that closes its JSON object, the splitter reads the calls back however the reply is cut, and
the tags are written into the reply as text (`crates/tokenizer/tests/tools.rs`,
`crates/grammar/tests/calls.rs`, `crates/server/src/tools/tests.rs`, `crates/model/src/chat.rs`).
The end is where the JSON object ends. `[TOOL_CALLS]`, `[ARGS]` and
`[THINK]` are control tokens, so the same letters inside a string are ordinary text and must stay so.

### 5.4 Images

A Pixtral tower [code: G, the projector's header; L `tools/mtmd/models/pixtral.cpp`]: 30 layers of 2048,
16 heads, a SiLU-gated part of 6144, RMS norms, a rotation over both axes with base 10 000, patches of 14.
Then a norm, 2 x 2 patches side by side through `mm.patch_merger` (8192 to 2048), and two matrices with GELU
to 3072. At most 1540 pixels a side, so at most 55 x 55 rows, with an `[IMG_BREAK]` behind each line but the
last and `[IMG_END]` at the end. The file is 3.38 GB in BF16, or 1.83 GB in ggml-org's Q8_0.

Ares has two kinds of projector behind one enum (`crates/model/src/vision/mod.rs:49-61`) and refuses
others by name. This is a third. No other model of the plan was looked at for sharing it.

### 5.5 Licence

The [Mistral 5 Ecosystem Open-Weight License](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/main/LICENSE.md)
is MIT with one more clause. Whoever runs a "Model as a Service" business, or has with its affiliates more
than one billion dollars of revenue in twelve months, needs an agreement with Mistral. Copies must carry the
notice. Ares ships no weights, so it is not bound. Its users are, and the page of the model should say so.
The code of the engines in section 1 is under licences Ares can take from.

## 6. The files

[code: the tensor tables of G; calculated]. GB is 10^9, GiB 2^30.

| File | Size | Experts | One expert, MiB | Types of up / down | Other weights on the card | Embedding |
| --- | ---: | ---: | ---: | --- | ---: | ---: |
| UD-IQ2_XXS | 26.8 GB | 21.7 GiB | 1.36 to 1.83 | IQ2_XXS, IQ2_XS / IQ1_S, IQ2_XXS, IQ2_XS, IQ2_S | 2.78 GiB | 0.42 GiB |
| UD-Q2_K_XL | 38.3 GB | 31.9 GiB | 2.01 to 2.57 | IQ3_XXS, IQ3_S / Q2_K, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S | 3.21 GiB | 0.52 GiB |
| UD-IQ3_XXS | 41.4 GB | 34.7 GiB | 2.13 to 2.88 | IQ3_XXS, Q3_K, MXFP4 / five types | 3.34 GiB | 0.52 GiB |
| ggml-org Q2_K | 44.2 GB | 36.1 GiB | 2.58 | MXFP4 / Q2_K | 4.28 GiB | 0.80 GiB |
| UD-Q3_K_XL | 49.9 GB | 42.4 GiB | 2.74 to 3.19 | MXFP4 / MXFP4, IQ3_S, IQ3_XXS | 3.48 GiB | 0.62 GiB |
| UD-Q4_K_XL, ggml-org MXFP4 | 53.4 GB | 44.6 GiB | 3.19 | MXFP4 | 4.28 GiB | 0.80 GiB |
| UD-Q8_K_XL | 58.0 GB | 44.6 GiB | 3.19 | MXFP4; every other matrix in BF16 | 7.9 GiB | 1.50 GiB |

- #411 names other files (IQ2_M of 37 GB, MXFP4 of 59.9 GB with the draft block inside). They are not there
  any more.
- Nothing above UD-Q4_K_XL has better experts: they are the trained bits. A higher file only rounds the
  other 5 GiB less, and UD-Q8_K_XL takes 3.6 GiB more of the card for it.
- All types have CUDA kernels in Ares. Of the CPU's roles, `up` in IQ2_XXS and IQ3_XXS is written; `up` in
  MXFP4, IQ2_XS and IQ3_S, and every `down` above, is decoded row by row (MXFP4 has kernels for both since
  2026-12-29).
- **Quality** [measured by]: B's MXFP4 pack against R: KLD 0.0060, the same most likely token at 97.3 % of the places
  (`docs/precision/mistral5.md`). S's own packs: 0.0097 at 4.02 bits an expert weight, 0.0418 at 2.92. For
  the GGUF files below Q4 no number was found.

## 7. Memory and speed

### 7.1 What does not move

| | 128K | 1M |
| --- | ---: | ---: |
| K and V in q8, in RAM as for every model with an indexer | 544 MiB | 4.25 GiB |
| Index keys in f16, in VRAM | 256 MiB | 2.0 GiB |
| Index keys in the trained 8 bits | 132 MiB | 1.03 GiB |
| The buffer of scores as Ares sizes it (section 8, point 9) | 128 MiB | **1.0 GiB** |
| State of a sequence | 30 MiB | 30 MiB |

[calculated] The draft block adds an eighth to the first three rows.

**What a pass borrows** [calculated]. A pass keeps, for every row, the streams, the output, the experts'
input, the picks and the sums: 56 KiB here. The hidden values of a chunk come on top: 10 picks of 4096
values are 82.5 KiB a row, against 8.25 for the 35B at 8 picks of 512. A chunk has up to 8192 rows
(`crates/model/src/mixture/part/pass.rs:49`), so its hidden values take 660 MiB and its rows 446 MiB.
Together that is 350 of the 1615 slots of the 12 GB card (section 8, point 23).

### 7.2 Which experts a text uses

Unsloth publishes the counts behind its quants (`imatrix_unsloth.gguf_file`: 119 chunks of 4096 tokens).
Read as "the N % most used experts take this share of the picks" [calculated]:

| Held | 2 % | 4 % | 10 % | 20 % | 30 % | 40 % | 50 % | 60 % | 80 % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Share | 13 % | 20 % | 34 % | 50 % | 62 % | 71 % | 80 % | 86 % | 96 % |

This is one fixed set for a mixed text. A set that follows the text can do better, a set learned on other text
does worse. 12 of the 14 336 experts were never used.

### 7.3 Decode by bytes moved

[estimate] One token at a time, no drafts. Assumptions:

- 11.68 GiB of a 12 GB card for CUDA ([vram.md](../experiments/vram.md)), 2.0 GiB of each card for contexts,
  step buffers and near pages. That is what the 35B's plan leaves over on the same card.
- `--ram 22G`; from it the embedding, 0.7 GiB of buffers, and K and V. The rest is the tier.
- The shares of section 7.2. Weights in VRAM read at 85 % of 479 GB/s on the RTX 4070, of 420 as a mean of
  both cards; experts there at 300 GB/s; experts in RAM over PCIe 4.0 x16 at 24 GB/s.
- Drives of 1.2, 3 and 7 GB/s. The first is what this machine's drive gives for experts
  ([qwen4-35b.md](../experiments/qwen4-35b.md)). No overlap, no compute, no launches. So these are bounds, not forecasts.

| Cards | File | Context | Slots in VRAM | Held | Picks from VRAM, RAM, drive | Drive a token | Dense, RAM | tokens/s at 1.2, 3, 7 GB/s |
| --- | --- | --- | ---: | ---: | --- | ---: | --- | --- |
| 12 | UD-Q4_K_XL | 128K | 1615 | 56 % | 36, 48, 16 % | 151 MB | 11.3, 18.6 ms | 6, 12, 19 |
| 12 | UD-Q2_K_XL | 128K | 2732 | 82 % | 48, 48, 3 % | 21 MB | 8.5, 13.5 ms | 25, 33, 38 |
| 12 | UD-IQ2_XXS | 128K | 4311 | 100 % | 62, 38, 0 % | 0 | 7.3, 7.2 ms | 65 |
| 12 + 12 | UD-Q4_K_XL | 128K | 4659 | 77 % | 64, 31, 5 % | 47 MB | 12.9, 12.0 ms | 15, 24, 30 |
| 12 + 12 | UD-Q2_K_XL | 128K | 6984 | 100 % | 79, 21, 0 % | 0 | 9.7, 6.0 ms | 57 |
| 12 + 12 | UD-IQ2_XXS | 128K | 10 570 | 100 % | 94, 6, 0 % | 0 | 8.4, 1.2 ms | 91 |
| 12 | UD-Q4_K_XL | 1M | 772 | 42 % | 23, 50, 27 % | 252 MB | 11.3, 19.3 ms | 4, 9, 15 |
| 12 | the same, points 9 and 10 of section 8 done | 1M | 1384 | 46 % | 33, 43, 23 % | 219 MB | 11.3, 16.9 ms | 5, 10, 16 |
| 12 + 12 | UD-Q4_K_XL | 1M | 3535 | 61 % | 56, 31, 13 % | 122 MB | 12.9, 12.2 ms | 8, 15, 23 |

Read it so:

- **With the trained experts the drive decides.** 151 MB a token is far more than the 35B asked for with
  `--ram 8G`, 8 to 26 MiB ([qwen4-35b.md](../experiments/qwen4-35b.md)).
- **The dense weights cost 11 ms.** The 35B's at Q8_0 take 6.2 by the same rate. A window of drafts reads them once, so drafts can pay
  even beside a busy drive.
- **The two-card rows are generous.** The second card here has a link of 3.3 GB/s; its misses would go to
  the CPU, which has no written kernel for these types yet.
- The indexer reads every key once a token: 0.27 GB at 128K, 2.1 GB at 1M in f16. That is 0.6 and 4.5 ms
  [calculated], not in the table. That is 3.2 times the 35B's keys for the same tokens; the 2.7 of #411
  is against a model with 12 attention layers, and the 35B has 10.
- The picked K and V are 8.9 MB a token over the link, and up to 35.7 MB, or 1.5 ms, if every pick brings
  its block of four cells (section 8, point 22). Not in the table either.

**What others reach** [measured by]. The machines have far more RAM than ours, but for the B70's:

| Machine | File | Decode | Prompt |
| --- | --- | --- | --- |
| RTX 5070 12 GB, 63 GB RAM at 43 GB/s | MXFP4 pack, drafts | 69 conversation, 74 prose | 5550 at 16K [a Basalt user, B `docs/community/runs/mistral-5-nano/7f06d957b654.json`] |
| RTX 5060 Ti 8 GB, 247 GB RAM | the same | 51, 54 | 139 at 16K [a Basalt user, `f71efe8afc80.json`] |
| RTX 5060 Ti 16 GB, all experts in RAM | the same, no drafts | 87 | 5627 at 16K [Basalt] |
| RTX 3090 24 GB, 125 GB RAM | UD-Q4_K_XL, no drafts | 72.5 | 759 at 4K [Strata] |
| the same | with two drafts | 96, 85.6 % of picks in VRAM | 679 at 4K [Strata] |
| 2 x RTX 3090, the engine holds 21.9 GiB of RAM | UD-Q4_K_XL, no drafts | 105, 99.9 % of picks in VRAM | 1949 at 4K [Strata] |
| Arc Pro B70, 31.5 GiB RAM | Strata's 4-bit pack, no drafts | 36 with a first pass from the drive, about 40 after | 779 at 4K [Strata, its packs' card] |

**Nobody was found who measured 12 GB of VRAM with 32 GB of RAM or less.** Strata asks for 48 GB of RAM for its
4-bit pack and 32 GB for its 3-bit pack.

### 7.4 Prompts

- **Work.** A row of a prompt is 5.15 billion multiplications without the head, the scores and the recurrence:
  2.0 in the recurrent mixers, 0.2 in the attention, 0.3 in the four dense parts, and 2.6 in the parts with
  experts, of them 1.8 in the experts. The 35B has 2.89
  [calculated from both headers]. Ares read a 32K prompt of the 35B at 2229 to 2255 tokens/s on the RTX 4070 in three of four
  runs, with a third of its experts on the drive ([qwen4-35b.md](../experiments/qwen4-35b.md)). At the same rate of
  work this model would reach about 1250 where the drive does not hold it back [estimate].
- **The indexer** adds 0.54 billion a row at 128K, a tenth of the row, and 4.3 at a million, nearly as much as the
  model. For a cold prompt the mean is half of that.
- **An agent's turn is bound by the drive.** The 35B's turns of 750 to 2000 tokens pick 85 to 93 % of all its experts
  (a recording of 2026-12-23, not on `main` yet). If this model does the same, a turn needs 12 200 to 13 300 experts, and
  8000 are in memory. So it reads 13 to 16 GiB, or 12 to 15 s at 1.2 GB/s [estimate]. With UD-IQ2_XXS it
  reads nothing.
- **A long prompt** reads what no tier holds once a pass: 20 GiB, some 18 s, whatever its length up to the rows of a
  pass [estimate]. The slots a pass borrows (7.1) come on top: 660 MiB once, and 446 MiB for each full chunk.

### 7.5 Which file for our tests

1. **UD-Q4_K_XL is the one to test with.** The development machine has it, its block file and the projector already.
   Its experts are exact, so a difference from the reference is ours. It exercises VRAM, RAM and drive at once, which is what
   Ares is for. Its replies will be slow.
2. **UD-IQ2_XXS** (26.8 GB to fetch) is the file a user of such a machine would run, and the only one that shows decode
   without the drive. It can wait until step 8 of section 9.
3. Everything up to there needs no real file (section 9).

## 8. What the mixture pipeline assumes and this model breaks

All **[code]**. "Smallest change" ends the assumption for every model. The names of the fields are those of
the pipelines study, section 5.

| | Assumption | Where | Smallest change |
| --- | --- | --- | --- |
| 1 | The configuration and the weights are `qwen4exp`'s. It asks for a compress ratio, the rank of the mixers and rotary sections, which this file does not have | `crates/model/src/mixture/runtime.rs:238`; `crates/model/src/qwen4exp/config.rs:403`, `:447`, `:469` | The mixture reads `Shape` and `Tensors`, filled by a function per architecture |
| 2 | Every layer has experts. A layer without them panics | `crates/model/src/qwen4exp/weights.rs:301-305`; asked at `mixture/feed.rs:213`, `load.rs:325`, `part.rs:803`, `placement.rs:273` | `layers[i].ffn` is `None`, `Dense` or `Experts`, and `moe()` gives an `Option` |
| 3 | The store's layers are the model's, one for one, and all have one number of experts | `mixture/feed.rs:172-186`; `crates/runtime/src/expert_store/mod.rs:963`, `:972` | A list from the store's layers to the model's blocks with experts. The store itself needs no change |
| 4 | An expert is gate, up and down | `expert_store/mod.rs:972`; `mixture/feed.rs:50`; `crates/cuda/src/experts.rs:260-291` | The number of matrices is the shape's. An empty gate range keeps the offsets |
| 5 | The gate's address publishes an expert that lies in RAM | `crates/cuda/src/experts.rs:205-208` | `up`'s address publishes it, for all |
| 6 | The hidden values are `silu(gate) * up` | CUDA `expert_ffn.cuh:270`, `:410`, `:442`, `expertrows_gate_up.cuh:220-221`; Vulkan `expert_ffn.glsl:216`, `expert_rows_core.glsl:257`; CPU `expert_store/cpu/kernels.rs:1107`, `:1283`, `:1348` | An activation as an argument, and a form that reads one matrix |
| 7 | The experts read rows of the model's width, the router's width is the same field, and the experts' sum is added onto the shared expert's output | `mixture/feed.rs:180`; `crates/cuda/src/experts.rs:245-246`, `:293-296`; `mixture/part/wide.rs:520-528`; `mixture/part.rs:3405-3410`, `:3420-3450`; buffers by the width in `mixture/part/frame.rs:815`, `:863-864`, `mixture/part/pass.rs:270-284` | `Experts` has an input width beside the router's. With a latent input the sum goes to a buffer of its own, then norm and `latent_up`, then the output. In a pass that is one more product a micro-batch behind the last round |
| 8 | Router, experts and shared expert read one row, made behind the mixer | `mixture/part.rs:3079-3155`, `:3308-3420`; `mixture/part/wide.rs:470-560` | `Experts::reads` is `Half` or `BeforeMixer`. For the second the router runs in front of the mixer, on a read of its own |
| 9 | The scores of 256 rows are in memory at once, 4 bytes a block of the longest sequence | `crates/model/src/blocks/indexer.rs:41`, `:178-180`, `:300`; `mixture/part/frame.rs:707` | A budget in bytes instead of rows: `rows = budget / (4 * blocks)`. At 64 MiB a million cells go 16 rows at a time. For Qwen4 it changes the launches past 262 144 cells, so it needs an A B A B |
| 10 | Index keys are f32 or f16 | `crates/cuda/src/q4.rs:162-176` | A third format of 8 bits with a scale a key. Every model with an indexer can use it; whether Qwen4 should is a measurement |
| 11 | A block of the indexer has more than one cell, and its key is a mean, normed by its root mean square and rotated. The query is normed head by head behind its product, and rotated | `qwen4exp/config.rs:439`; `crates/cuda/kernels/q4_indexer.cuh:87-199` | `Indexer` says block, score and norm, and whether the query's norm stands in front of its product. A block of one cell needs no carry and no rotation |
| 12 | A score is a plain sum of rectified products, and so never negative. The selection ranks all negative scores alike | `q4_indexer.cuh:247-248`; `q4_select.cuh:89-95`; Vulkan's twins, `q4_select.comp:80-83` | A sign per head, and the size folded into the query (section 3.3). The key of a score orders the negative ones too. Qwen4's picks stay the same |
| 13 | Long rows are selected in chunks only up to 1024 picks. 2049 fall back to a pass that reads the scores again for each digit | `crates/cuda/src/q4.rs:144`, `:1061` | A larger limit alone does not do it: the second kernel holds 32 768 candidates in registers (`q4_select.cuh:32-55`), and 2048 from each chunk of 8192 pass that beyond 16 chunks, or 131 072 cells. It takes another round between the two. Measure first: the comment there gives 133 us a row at 786 432 cells for the fallback, and that was at a quarter of the scores |
| 14 | Attention has a gate and norms of Q and K | `crates/model/src/pipeline/halves.rs:271`, `:322`, `:338` | The gate is an enum of three (own matrix, in Q, none), the norms are optional |
| 15 | A recurrent layer has one update a token, and keys and values of one width, 128 | `crates/cuda/src/layers.rs:484-508`; `kernels/layer_conv.cuh:47`; `layer_delta.cuh`; `layer_delta_chunk.cuh` | `Delta` has a key width, a value width and updates a token. The state is `heads x values x keys` |
| 16 | The recurrent output is normed, then gated | `crates/cuda/kernels/layer_norm.cuh:280` | The place of the gate is a field |
| 17 | The router is a softmax over all experts | `crates/cuda/kernels/expert_router.cuh:5-7`, `:157` | Score, bias and scale as arguments. The weight that is kept is the score without the bias |
| 18 | Every layer has two mixers of the low-rank kind | `mixture/part.rs:3079` | `residual` is a kind. `Fixed` has its own small kernel |
| 19 | The routers of the next two layers, applied to this layer's input, foretell their picks | `mixture/part/predict.rs:1-21` | The next blocks **with experts**, not the next layers, and their own read of the streams. Whether it foretells anything here is open |
| 20 | A draft block has the model's streams (it need not since 2026-12-29: `BlockResidual`) | `mixture/part/mtp.rs:16-28`; `drafters.rs:181-195` | The block is described as a layer of its own with a plain residual |
| 21 | The fingerprint of the cached state and of the usage profile begins with `qwen4exp` | `mixture/runtime.rs:909`; `mixture/usage.rs:396` | The file's architecture |
| 22 | The unit of the indexer's picks is the unit of the copies of K and V that lie in RAM, four cells | `crates/runtime/src/worth.rs:391-408`; `crates/cuda/src/attention/far.rs:22`; `crates/server/src/load/qwen4exp.rs:1418-1424`, which would also price a copy at one cell and not at four | Two fields. With single picks 2048 cells can lie in 2048 blocks: a layer would keep 4096 copies, 68 MiB for the 8 blocks and one sequence, and bring up to four times the bytes it reads. Whether copies pay at all here, or cells are read in place, is a measurement |
| 23 | The hidden values of a chunk of a pass are small, so a chunk is counted in rows | `mixture/part/pass.rs:46-57`, `:287-289` | A budget in bytes: a chunk has fewer rows where the experts are wide. At Flash-Next's 103 MiB that is 1280 rows here. A round then reads its experts' weights in VRAM more often, so the budget is a measurement |

**What holds already.**

- K and V go to RAM by the key `attention.indexer.top_k` of whatever architecture the file has
  (`crates/server/src/plan.rs:500-506`).
- The fixed-point sums of the many-row kernels expect an output that grows as the square of the input
  (`crates/cuda/kernels/expertrows_down.cuh:44-51`). Squared ReLU does, and the clamp only makes it smaller.
- Tiers, promotions, the pool, passes, lent VRAM and the profile ask for sizes, not for a model.

**Two chances that come with the shape.**

- **An earlier record.** With point 8 the record of a block's picks leaves before its mixer. The host gets the time of
  that mixer to serve misses, without a guess. In a pass this needs another order: today each micro-batch goes through the
  whole block up to its router (`mixture/part/pass.rs:3-12`), so the last picks are known when the last mixer has run. The
  routers of all micro-batches would run first, as a sweep of their own over the streams. What it saves is a measurement.
- **Blocks without experts** cost a pass no reads. The drive can go on with the next block's experts through them.

**Every device on every layer.** That split is written for the low-rank mixers. This model should start with a split by
layers. The pipelines study says the same for every new model.

## 9. The order to build it

Each step can be merged alone and has its own test. Steps 1 to 3 need no GPU. Steps 1 to 9 need no download and no real
file, but where the table says so.

**This model takes the first place.** The pipelines study was written with DeepSeek first. With
Mistral first, these parts come here, and DeepSeek finds them done: the router's score, bias and scale; a shared expert
without a scalar gate; lightning scores. Its steps 1 to 5 are what this order stands on: one table, one suite, the gate and
the norms of Q and K as fields, the mixture reads the description, tokenizer rules and the template collection. They are the
roadmap's first piece after 0.1.0, and change no token and no speed. So point 14 is done before this work begins, and step 3
below is rows and small additions. Its rule stays: a part is merged with the first model that needs it.

| Step | What | Held to |
| --- | --- | --- |
| 0 | The pipelines made general (steps 1 to 5 of the pipelines study, with point 14). No new model | Every token and byte of the plan of Qwen4 as before, and its speed |
| 1 | `nemochonk`: the description from a file, tensors by role, refusals, **the writer of the tiny model** | The headers of section 6; llama.cpp loads the tiny file |
| 2 | **The CPU reference** of sections 3 and 4, from parts that read the shape | llama.cpp's CPU backend on the tiny file, logits and the state after a window |
| 3 | The row of `tekken-num3`, what the template still lacks, the call form, the level `max` | Token ids of Mistral's own tokenizer; the template against llama.cpp; calls streamed in pieces |
| 4 | Blocks with a dense part or none; the store counts blocks with experts (points 2, 3, 21) | A made-up Qwen4 with such layers; the 35B's bits and speed |
| 5 | Router and experts by the description (points 4 to 8, 17, 23), on CUDA and the CPU, for few rows and many | The reference per part; CPU against device; A B A B that SwiGLU did not get slower |
| 6 | Streams with fixed weights; the delta product row by row, with windows and commits (points 15, 16, 18) | The reference; a window against its rows one by one |
| 7 | Attention without rotation in the mixture; the indexer of single cells; signed scores and their order; the budget of the scores; copies of far cells (points 9, 11, 12, 22) | The reference below and above the limit, with rows whose scores are mostly negative; Qwen4's selection unchanged, A B A B |
| 8 | **The tiny model runs, then the real file.** Load, tiers, prompts in passes, prompt cache, the hub's row, docs | The suite of the pipeline; then a slice against llama.cpp's CPU logits, a reply, an agent run |
| 9 | The Vulkan twins of steps 5 to 7 | The same suite |
| 10 | The draft block (point 20), then what it pays on 12 GB | The tiny block; drafts right against the reference; A B A B |
| 11 | Speed, each alone with its A B A B: MXFP4 on the CPU, the columns of zeros, the delta product in chunks, index keys in 8 bits, point 13 | Section 10 says which measurement decides |
| 12 | Images: the Pixtral tower | Its reference on a made-up projector; a picture against llama.cpp |

Steps 5, 6 and 7 do not depend on each other. Step 3 depends on nothing.

**Step 12's CPU part is built.** `crates/model/src/nemochonk/vision` holds the pixtral projector's
description, its weight table, the image's sizes, patches, positions, merge and row breaks, a
made-up projector and the CPU reference; `crates/model/tests/nemochonk_vision.rs` and
`nemochonk_vision_real.rs` test them. It is wired into `vision::Projector`, the server and the
mixture pipeline's rows; its device pass is written against `TowerKernels`, whose missing kernels
a load names, so it is not served until they are written. Its CPU reference was
compared with llama.cpp 50283ac0 on the CPU (only the projector file, no language model):

| Picture | Size (both) | Pixels | Rows, order, breaks | Row rel. RMS mean / median / worst |
| --- | --- | --- | --- | --- |
| 56x56 | 56x56 | identical | 5, break exact | 3.4e-3 / - / 5.6e-3 |
| 300x170 | 308x196 | identical | 83 = 11x7+6, exact | 2.7e-2 / 7.5e-3 / 0.83 (row 41) |
| 616x420 | 616x420 | identical | 344, exact | 2.8e-2 / 1.0e-2 / 1.40 (row 267) |
| made-up, base 10000 (12x12, 40x20, 13x7) | same | identical | 5/20/7, exact | 1.6-2e-3 / - / 3.7e-3 |
| 8 more (2000x700, 3000x2000, 1x1000, 4000x10 ...) | same | identical | not run | pixels only |

Sizes, 33 pictures: 23 equal, 10 differ at llama.cpp's default (its 2116-token cap; Ares keeps
3025). Kernels are still to come (`docs/dev/architecture/images.md`, "Pixtral's projector").

### The tiny model

It is the heart of the plan: a file of random weights with every kind of block, that llama.cpp reads too.

| | Value | Why |
| --- | --- | --- |
| Blocks | `M-`, `M`, `*E`, `ME`, `M`, `*E`, `M-`, and a draft block `*E` | Each kind. The first and last have no experts, and blocks without them stand between those that do |
| Width; vocabulary | 256; 512 | |
| Recurrent heads | 2, keys 128, values 64, 3 updates | The kernels' widths, and 1408 channels, a multiple of 128 |
| Q heads; indexer | 2 of 256; 2 heads of 128, **32 picks** | Forty tokens are enough to test the selection |
| Experts | 16, 4 picked, latent 128, inner 128 | The least the many-row kernels take |
| Dense part | 256 | |

`M` is a recurrent mixer, `*` attention, `-` a dense part, `E` experts. It has about 7 million values [calculated]: 28 MB
in F32, less in other types, and a test makes it in memory. `crates/model/src/qwen4exp/synthetic.rs` shows how, with
seeds that keep the scores of router and indexer apart. The file must be written as the converter does: update by update
(section 3.2), sigmoids applied, `keep` as a matrix, `ssm_a` negative.

llama.cpp accepts these sizes by its own checks (L `src/models/nemochonk.cpp:28-83`) and has a made-up model of the
architecture in its tests (`tests/test-llama-archs.cpp:1016`).

Mistakes that are easy to make here, each with the test that finds it on the tiny file:

1. The router reads the streams behind the mixer. *Swap the two reads: block 2 changes.*
2. The decay acts on every update, or the read comes after the first. *One token against the reference.*
3. Updates taken head by head. *The same.*
4. Gate and norm in the wrong order. *The same.*
5. The bias of the router is in the weights. *A bias of 1 on one expert.*
6. The index key without its mean taken away, or the query normed behind its product. *Forty tokens, the picked cells.*
7. A negative weight of the indexer cut to 0, or negative scores ranked alike. *At the part, with weights that are all
   negative: every score is 0 or less, and the picks must still be the 32 largest.*
8. An expert's output added behind the norm. *One expert in RAM, on the drive, on the CPU: the same sum.*
9. The clamp left out on one path. *`ffn_up` matrices scaled by 8, so that `tanh` bends. A larger input does nothing: it is
   normed.*
10. The draft block fed with the state in front of `output_norm`. *Two links against the reference.*
11. One epsilon for another (1e-5 for the RMS norms, 1e-6 for the indexer's norms and the queries and keys of the
   recurrent layers). *Embeddings of the published scale (an RMS of 0.014) with small read weights in block 0, and one
   block each with small taps, small routed outputs and a small input of the indexer: elsewhere no epsilon shows.*

What the tiny file cannot show: the speed, the memory plan, how the picks spread, the tokenizer on real text, and
rounding over 40 blocks.

### The larger sister

NemoChonk-Flash (422B) has the same architecture name with other values: 8 indexer heads, a floor under the decay
(`ssm.decay_min`), the router's bias on the logits, a draft block without the early router. L reads all of them from the
file. If they are fields, the step costs little, and nobody here can run that model. Refusing them by name is enough
until somebody asks.

## 10. What only a measurement answers

1. **How do the picks spread over an agent's turns?** Section 7.2 is one static count. A recording of the picks, as was
   made for the 35B, gives the reads a turn for every `--ram`.
2. **What does the earlier record save?** Time from a block's record to its experts' start, with and without point 8's
   order, on decode and in a pass.
3. **Do the next blocks' routers foretell anything here?** Each block reads the streams with weights of its own.
4. **What does an expert in MXFP4 cost on the CPU** by the decoded path, and with B's kernels? Answered in
   [kernel-measurements.md](../experiments/kernel-measurements.md): 2.1 ms on one core by the decoded path, 0.30 with the
   kernel Ares has now.
5. **How many hidden values are 0** on real text? It decides whether `down` by columns is worth a second layout.
6. **Does K and V below q8 hold?** The model was trained with 8 bits. B's int8 rows score no worse than its FP8 rows, 0.0048
   against 0.0053 on 21 conversations (`docs/precision/mistral5.md`, "Tensor mode"). Nobody published fewer bits with a score.
7. **Do index keys in 8 bits change the picks?** They are the model's own format, so f16 may even be the one that differs.
8. **Does the draft block earn its room on 12 GB?** With experts in MXFP4 and requantized.
9. **How long does the selection take** for 2048 single cells at 128K to 1M (point 13), and the attention over 2048 cells
   that lie apart in RAM, where Qwen4 reads 512 blocks of four? Do copies in VRAM pay for them (point 22)?
10. **Does an int8 row of squared values lose more** than one of SwiGLU? The square stretches the range inside a group of 32.
11. **Is a state in f16 good enough?** The reference keeps f32. It would halve the matrices of a checkpoint. The same question
    stands for the chunk kernel, which hands the state to the tensor cores in f16 (section 3.2).
12. **How wide should a chunk of a pass be** (point 23)?

## 11. Risks

- **The general pipeline fits one model again.** Mistral lacks windows, sinks and shared caches, so it does not test them.
  The made-up cases of the pipelines study must cover what DeepSeek needs, or that work meets a design made for Mistral.
- **Two builders on the same parts.** Router, shared expert and indexer are needed by the DeepSeek work too, which runs
  elsewhere at the same time. Steps 5 and 7 should be merged early and announced on #320.
- **The hottest paths change.** Steps 5 and 7 touch the kernels Qwen4 decodes with. Each needs its A B A B.
- **llama.cpp is not a neutral judge.** One user reports wrong results of its sparse CUDA kernel for heads of 256 on an RTX A5000,
  an Ampere card, with CUDA 12.1 ([ggml-org/llama.cpp#35232](https://github.com/ggml-org/llama.cpp/issues/35232), open). By the
  report this model does not use that kernel yet; an open pull request
  ([#35176](https://github.com/ggml-org/llama.cpp/pull/35176)) would, for prompts from 32 768 cells on. Compare with its CPU
  backend. It also rounds K, V and index keys in its own formats. R needs a card with 80 GB for the real model.
- **It is a preview.** Mistral calls it so. A final release may change the weights, the template or the shape.
- **The drive.** On the machine of section 7 the trained experts give single digits of tokens a second. As a test that is
  fine. As a first impression of a new model it is not: the hub should offer the smaller file there.
- **The smaller files are not measured.** The recommendation of UD-IQ2_XXS rests on memory alone. Experts trained in 4 bits are
  rounded again there, to 1.6 to 2.6 bits a weight. S's pack of 2.92 bits already has 4.3 times the KLD of its pack of 4.02
  (section 6). If UD-IQ2_XXS answers badly, UD-Q2_K_XL (82 % in memory) is the next to try on that machine.
- **Vulkan doubles steps 5 to 7.** L has shaders for the scores and the delta rule. In B, C and D no
  Vulkan was found for this model.

## 12. What was not found out

- A paper or a report of the architecture. Why the layers lie as they do is not known.
- The share of zeros in the experts' hidden values, and a score of any GGUF below Q4.
- How the picks move with the text. Basalt ships an order of the experts by heat
  (`data/profiles/mistral5-72x512.prof`), but without counts.
- Whether llama.cpp loads the tiny model as planned. Its checks were read, not run.
- Whether `crates/model/src/mixture/runtime/pass.rs` and `part/pass.rs` hold more than the assumptions above. They were
  read in part. Point 23 was found only in the check, so more may be there.
- The image part beyond its header and llama.cpp's graph: the resizing rule and the tower's cost on these cards.
