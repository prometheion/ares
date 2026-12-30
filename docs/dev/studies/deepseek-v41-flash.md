# DeepSeek-V4.1-Flash: what it asks of Ares

A study of 2026-12-24 for #320. It is a specification, a comparison of the engines that run the
model, a memory plan and a build order. Nothing was built or run on a GPU, and no weights were
downloaded: only configurations, code, the paper and the headers of the GGUF files. A second reader
checked it against its sources on the same day and corrected it.

It is written so that somebody outside Ares can build from it too:
[section 9](#9-requirements-for-an-implementation) has the requirements as a list with a test for
each.

**How claims are marked.**

- **[code]**: read in code or in a file header, with file and line.
- **[measured by ...]**: a number somebody published. Not repeated here.
- **[calculated]**: arithmetic of this study from sizes in the headers.
- **[estimate]**: a judgement or a model with assumptions. The assumptions stand beside it.

## 0. The result in short

- The text model is a mixture in every layer, 40 layers, 384 experts, 6 a token. An expert is
  5 to 19 MB, a token uses 240 of them. The smallest files found have 91 GiB (ISTA-DASLab's IQ1_S)
  and 107 GiB (Unsloth's UD-IQ1_S) of experts and 5.3 to 6.2 GiB of other weights.
- **It has been run on the small machines Ares is for.** Strata did until 0.2.13, and a fork of it
  still does: an RTX 3060 with 12 GB, 31 GB of RAM and a drive of 2.8 GB/s answers at 5 tokens/s, and
  at 7.5 to 7.9 with stand-ins for some experts. A prompt of 494 tokens takes it 15 s (section 7.3).
- **K and V are nearly free.** One latent serves as K and V, four layers make it for all, and it was
  trained in 4 bits: 890 bytes a token, 0.87 GiB for a million tokens. The question of this model is
  never where K and V lie. It is where the experts lie.
- **The second half of the layers does not read a long prompt.** Exactly computed it needs the last
  2668 tokens at most. DeepSeek runs it on the last 128 only, an approximation the model was trained
  for. This nearly halves the work of a long prompt and spares an agent's turn about a quarter of its
  reads from the drive.
- On 12 GB of VRAM the weights that are not experts take half the card and 11 to 13 ms a token to read.
  The room left holds 4 to 6 % of the experts. The drive decides the speed.
- Four things are new in kind: the attention block with its compressed cache, the two-level indexer,
  the hyper-connections with Sinkhorn, and the DSpark drafter. The rest are changes to parts Ares
  has.

## 1. Sources

| Short | What | State |
| --- | --- | --- |
| **R** | DeepSeek's reference: `inference/`, `encoding/`, `config.json` of [DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) (MIT) | revision `1589ebaa` |
| **P** | The paper, [arXiv:2609.19969](https://arxiv.org/abs/2609.19969) | first version found, read as text |
| **G** | [Unsloth's GGUF files](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF) of revision 1214: headers of 7 quants, the drafter and the projector | revision `d84dcdef` |
| **L** | [llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT) | commit `2ce91a90` |
| **B** | [Basalt](https://github.com/jesdga95/basalt) (MIT), for its community runs | commit `159f7a5c` |
| **C** | [Caldera](https://github.com/yassinsolim/caldera) (MIT), Basalt on HIP; same CUDA sources, reports version 0.7.3 | archive of 2026-12-23, no commit in it |
| **M** | [Project Maya](https://github.com/mw00/project-maya), `src/ds4` and `tools/ds4` (MIT) | commit `58ad9406` |
| **D** | [Radiance](https://codeberg.org/StillDeadcode/radiance) (Apache-2.0) | commit `fdf733d9` |
| **S** | [Strata](https://github.com/Niko1221/Strata) (MIT), its `src/dsv41` and `docs/DEEPSEEK41.md` | tag `v0.2.13`, commit `d2f09647` |
| **H** | [Strata-HotRod](https://github.com/sangharshadhyeta/Strata-HotRod/tree/ds-v41) (MIT), a fork of S for one small machine | branch `ds-v41`, commit `d9dafcca` |
| **I** | [ISTA-DASLab's GGUF files](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF) (MIT) of revision 1214: headers of 3 quants, the model card | revision `02631ea9` |
| **K** | [deepseek-recipe](https://github.com/deepseek-ai/deepseek-recipe) (MIT), DeepSeek's prompt encoder in Rust | commit `935817c6` of 2026-10-19 |

Paths behind a short name are relative to that repository. Paths without one are Ares's, at
`17bba22a`.

**Strata runs it no more, but it did.** Version 0.2.13 was the last to read its engine for this model
(`tools/packaging/UPDATES.md` of Strata's main branch). That engine is a port of Maya's (S
`docs/DEEPSEEK41.md:3-5`). It lives on in H, and its row format in Caldera [code: C
`src/models/deepseek41/kernels/cache_rows.cuh:1-5`]. S and H published speeds on cards of 12 GB, and the
tag can still be built. So Ares has a Strata to compare with: 0.2.13.

**Revisions 1017 and 1214 are the same model in shape.** `config.json`, `inference/config.json`,
`model.py`, `kernel.py`, `engram.py`, `vision.py` and `tokenizer.json` are byte for byte equal. What differs
is how text becomes tokens: `encoding/encoding.py`, its callers in `generate.py` and `image_processor.py`,
and the Jinja template [code: compared for this study]. So kernels, sizes and speeds of others that name
1017 hold for 1214. Quality numbers, Engram tables and expert profiles do not have to.

**Most speed numbers of others are for larger machines**: cards of 16 GB and more with 120 GB of RAM and
more. Section 7.3 has those found on the machines of this study.

## 2. The model at a glance

Values from R `config.json`, checked against the metadata of G.

| Symbol | Value | Key in the GGUF (`deepseek41.` in front) |
| --- | ---: | --- |
| `N`, width of a stream | 5120 | `embedding_length` |
| `hc`, streams | 4 | `hyper_connection.count` |
| `L`, layers | 40 | `block_count` |
| `V`, vocabulary | 129 280 | the token list |
| `H`, query heads; `HD`, their width | 64; 512 | `attention.head_count`, `attention.key_length` |
| K and V heads | 1 | `attention.head_count_kv` |
| `ROT`, rotated values of a head | 64, **the last ones** | `rope.dimension_count` |
| `QR`, rank of Q | 1280 | `attention.q_lora_rank` |
| `OG`, `OR`, groups and rank of the output | 8; 1024 | `attention.output_group_count`, `attention.output_lora_rank` |
| `W`, window | 128 | `attention.sliding_window` |
| ratio per layer | `0,0`, then `2` x 18, then `1` x 20 | `attention.compress_ratios` (43 values: three more for the drafter) |
| layers that make K and V | 2, 8, 14, 20 | `attention.kv_source_layers` |
| layers that select | 2, 8, 14, 20, 24, 28, 32, 36 | `attention.indexer.source_layers` |
| indexer heads, width, picks | 32; 128; 512 | `attention.indexer.head_count`, `.key_length`, `.top_k` |
| candidates | from layer 20, 2048 blocks of 8 | `attention.indexer.candidate_source_layer`, `.candidate_top_k_blocks`, `.candidate_block_size` |
| experts, picks, inner width | 384; 6; 2304 | `expert_count`, `expert_used_count`, `expert_feed_forward_length` |
| scoring | `sqrt(softplus)` | `expert_gating_func` = 4 |
| scale of the weights | 1.5 | `expert_weights_scale`, `expert_weights_norm` |
| clamp of the SwiGLU | 10 | `swiglu_clamp_exp`, `swiglu_clamp_shexp` (one value a layer) |
| Sinkhorn rounds; its epsilon | 20; 1e-6 | `hyper_connection.sinkhorn_iterations`, `.epsilon` |
| epsilon of every norm | **1e-20** | `attention.layer_norm_rms_epsilon` |
| rotary base, window layers | 10 000, no YaRN | `rope.freq_base` |
| rotary base, layers with a ratio | 160 000, YaRN 16 over 65 536, beta 32 and 1 | `attention.compress_rope_freq_base`, `rope.scaling.*` |
| Engram layers | 1, 14 | `ple.layers` |
| context | 1 048 576 | `context_length` |

One token, whole model [code: R `inference/model.py:1245-1275`, `:970-996`]:

```
x        = token_embd[token]                                     (N)
h[s]     = x for each stream s                                   (hc x N)
pre      = (1, 0, 0, 0)
for l in 0 .. L-1:
    if l in {1, 14}:  h = engram_l(h, rows of the last 4 tokens)            3.6
    if l in {37, 38, 39}:  tap[l] = mean over s of h[s]                     5
    a_pre, a_post, a_comb = mix(h, hc_attn_l)                               3.1
    m   = rms(sum_s pre[s] * h[s]) * attn_norm_l
    h   = write(h, attention_l(m), a_post, a_comb)                          3.2 to 3.4
    f_pre, f_post, f_comb = mix(h, hc_ffn_l)
    m   = rms(sum_s a_pre[s] * h[s]) * ffn_norm_l
    h   = write(h, moe_l(m), f_post, f_comb)                                3.5
    pre = f_pre
logits = output @ (rms(sum_s pre[s] * h[s]) * output_norm)
```

The weights that collapse the streams come from the half **before**: attention reads with what the last
feed-forward half computed, the feed-forward half with what attention computed. The first attention
reads stream 0. `rms(x) = x / sqrt(mean(x^2) + 1e-20)`.

## 3. The parts, exactly

### 3.1 Hyper-connections (single-pass mHC)

[code: R `model.py:950-996`, `kernel.py:406-474`; P section 2.4.1]

`fn` is `[20480, 24]`, `base` 24 values, `scale` 3 values, all F32, two sets a layer.

```
z      = fn @ (h as one vector of 20480) / sqrt(mean(h^2) + 1e-20)        one mean over all 20480
pre[s]  = sigmoid(z[s]     * scale[0] + base[s]) + eps
post[s] = 2 * sigmoid(z[4+s] * scale[1] + base[4+s])
C[j][k] = z[8 + 4j + k] * scale[2] + base[8 + 4j + k]
C = softmax of each row j over k, plus eps
C = C / (column sums + eps)
19 times:  C = C / (row sums + eps);  C = C / (column sums + eps)
write(h, y, post, C)[t] = post[t] * y + sum_s C[s][t] * h[s]
```

`write` reads the matrix by columns: the sum is over the first index. That is the easiest mistake in
this part.

- **Others.** All four compute this. llama.cpp has fused operators for CUDA (`dsv4-hc.cu:37`, `:105`,
  `:151`, `:207`) and Vulkan (`dsv4_hc_comb.comp`, `dsv4_hc_pre.comp`, `dsv4_hc_post.comp`). Caldera
  fuses collapse and norm (C `include/basalt/kernels/mhc.hpp`). Radiance fuses write, collapse and
  norm of the next half (D `arch/deepseek41/deepseek41.cpp:1008-1018`). Caldera against llama.cpp: 1e-7
  relative in decode, 5e-5 in prompts [measured by Basalt: C `docs/precision/deepseek41.md:113`].
- **Ares today.** Streams, a pending write and fused reads exist for Qwen4 (`crates/gpu/src/mixer.rs`,
  `crates/cuda/kernels/q4_mixer.cuh`), with another formula: a low-rank gate and no mixing between
  streams.
- **New.** The formula, and a write that needs all four old streams at once (it cannot be done stream
  by stream in place).
- **Shared with.** The buffers, the pending write and the order of the halves: Qwen4. Mistral 5 Nano
  mixes 3 streams with a matrix that is diagonal in its files ([`mistral-5-nano.md`](mistral-5-nano.md)): the same write, another way to its matrix.

### 3.2 The attention block

[code: R `model.py:614-791`, `kernel.py:310-403`]

```
r    = rms(wq_a @ m) * q_norm                      (1280)
q[a] = rope(wq_b @ r)[a]                           a = 0..63, 512 values each
c_w  = round8(rope(rms(wkv @ m) * kv_norm))        the window's latent of this token   (512)
keys = the c_w of the last 128 tokens (its own included), and, where the layer has a ratio,
       the up to 512 compressed latents its selection names (3.3, 3.4)
s[a][i] = (q[a] . keys[i]) / sqrt(512)
o[a] = sum_i exp(s[a][i]) * keys[i] / (sum_i exp(s[a][i]) + exp(sink[a]))
o    = round8(unrope(o))                           the query's rotation taken back
g[j] = wo_a[j] @ o[heads 8j .. 8j+7 as 4096 values]        j = 0..7, 1024 values each
out  = wo_b @ (g[0], .., g[7])                     (N)
```

- **K is V.** One latent of 512 values is both. So the output carries the rotation of the keys, and
  `unrope` takes the query's rotation back.
- **Rotation.** The last 64 values of 512, in adjacent pairs `(448 + 2i, 449 + 2i)`. In a layer with a
  ratio everything uses base 160 000 with YaRN, the window's latents too. **YaRN has no magnitude
  factor here**: the reference takes `polar(1, angle)` (R `model.py:369-389`); llama.cpp cancels its
  own factor for it (L `src/models/deepseek41.cpp:602`).
- **The sink** joins the denominator and has no value.
- **`round8`** is E4M3 with one power-of-two scale per 32 values. The scale is
  `2^ceil(log2(max|x| / 448))`, with `max|x|` at least 1e-4 (R `kernel.py:41-124`).
- **Every product with a trained FP8 or FP4 matrix rounds its input with `round8` too** (R
  `model.py:181-212`): `wq_a`, `wq_b`, `wkv`, `wo_b`, Engram's matrix and all three of an expert and of the
  shared expert. A routed expert's hidden values are multiplied by its weight first and rounded then
  (R `model.py:850-853`). The formulas of this study leave it out. The indexer's query matrix is FP8 as well (it has a scale in the
  checkpoint), so its input is rounded too. Not rounded are the inputs of the matrices kept in BF16 or F32:
  compressor, the indexer's key matrix and `weights_proj`, `wo_a` (its input is rounded in the formula), router, head,
  hyper-connections. In Ares the products with quantized matrices round to 8 bits in their own way.

| Tensor in the GGUF, `blk.N.` in front | Shape | Type in UD-IQ1_S |
| --- | --- | --- |
| `attn_norm.weight`, `attn_q_a_norm.weight`, `attn_kv_a_norm.weight` | `[5120]`, `[1280]`, `[512]` | F32 |
| `attn_q_a.weight` | `[5120, 1280]` | Q6_K, Q5_K |
| `attn_q_b.weight` | `[1280, 32768]` | Q6_K, Q5_K |
| `attn_kv.weight` | `[5120, 512]` | Q6_K, Q5_K |
| `attn_output_a.weight` | `[4096, 8192]`: group `j` is rows `1024j` on | Q6_K, Q5_K |
| `attn_output_b.weight` | `[8192, 5120]` | Q6_K, Q5_K |
| `attn_sinks.weight` | `[64]` | F32 |

- **Others.** llama.cpp leaves out every rounding the reference makes, and has two forms: gather for up to
  32 rows, a mask over all compressed rows above (L `deepseek41.cpp:832-925`). Caldera rounds what it
  stores and computes on tensor cores in f16 (C `kernels/attn_mqa.cu:453`, `kernels/prefill_attn.cu:75`).
  Radiance rounds the caches where the reference does (D `deepseek41.cpp:8-10`). The rounding of the caches
  costs nothing one can measure: KLD 0.2779 against 0.2777 without it [measured by Basalt: C
  `docs/precision/deepseek41.md:133`].
- **Ares today.** Attention with many query heads per K/V head, up to 255 (`crates/cuda/src/attention.rs:270`),
  adjacent-pair rotation and YaRN (`crates/cuda/src/layers.rs:606`, `:992`), sliding windows
  as rings for Muse Glimmer (`docs/dev/architecture/sequence-state.md`, "Sliding-window rings"), lists
  of cells made on the device.
- **New.** K and V as one latent; low-rank Q; the grouped output; the sink; the rotation of the tail and
  its inverse; a window and a list in one softmax.
- **Shared with.** A window beside a selection is the general form of "exact near cells and picked far
  cells". One K/V head without rotation or gate is Mistral 5 Nano's (#411).

### 3.3 The compressed cache

[code: R `model.py:429-485`, `:740-764`; `kernel.py:127-204`]

Only layers 2, 8, 14 and 20 make it. With ratio 2, tokens `2j` and `2j+1` make latent `j`:

```
v_t, g_t = wkv_c @ m_t, wgate_c @ m_t                                   (512 each)
c_j   = rms(sum_t softmax over the pair of g_t, per value, * v_t) * norm_c
ik_j  = round4p(rope(rms(wk_i @ c_j) * k_norm))                         the index key   (128)
C_j   = round4(rope(c_j))                                               the latent      (512)
```

With ratio 1 there is no gate: `c_j = rms(wkv_c @ m_j) * norm_c`.

- Both rotate at the position of the **first** token of the group, `2j`. The index key is made from the
  latent before its rotation.
- A row at position `p` sees latents `j < floor((p + 1) / ratio)`: a pair is visible to its second
  token, not to its first.
- **`round4`** (the latent): E2M1 codes, one **E4M3** scale per **16** values, `max / 6`, at least `2^-9`.
- **`round4p`** (index keys and the indexer's queries): E2M1 codes, one **power-of-two** scale per
  **32** values.
- Input is the attention's normed input `m`, the same that `wq_a` reads.

| Tensor, `blk.N.` in front | Shape | Layers | Type |
| --- | --- | --- | --- |
| `attn_compressor_kv.weight` | `[5120, 512]` | 2, 8, 14, 20 | BF16; Q8_0 in UD-Q4_K_XL |
| `attn_compressor_gate.weight` | `[5120, 512]` | 2, 8, 14 | the same |
| `attn_compressor_norm.weight` | `[512]` | 2, 8, 14, 20 | F32 |
| `indexer.attn_k.weight`, `indexer.k_norm.weight` | `[512, 128]`, `[128]` | 2, 8, 14, 20 | BF16, F32 |

Layers 3 to 7 read layer 2's cache, 9 to 13 layer 8's, 15 to 19 layer 14's, 21 to 39 layer 20's: always
the last source at or before the layer (L `deepseek41.cpp:47-66`).

- **Others.** Caldera and Maya store the codes: 288 bytes a latent and 80 a key (68 of them used). llama.cpp
  stores both in its K type, one row of 640 values.
- **Ares today.** Pages of 128 cells with a table a layer, formats f16 and q8 to q4, pooled keys that
  carry an unfinished block (`crates/cuda/src/q4.rs:197-238`).
- **New.** A cache of one layer that other layers read; a page that holds 64 latents for 128 tokens; the
  two packed formats; the learned pooling. **The formats are the model's own.** They are smaller than
  Ares's q4 and exact by training, so `q8` as a default makes no sense here.
- **Shared with.** Layers that read another layer's K and V: any model after YOCO. The packed formats:
  no other model on Ares's roadmap.

### 3.4 The indexer in two levels

[code: R `model.py:488-611`]

```
u[e]     = round4p(rope(wq_i @ r)[e])           e = 0..31, 128 values each;  r is the attention's (3.2)
w[e]     = (wp @ m)[e] / sqrt(128 * 32)
score[j] = sum_e max(0, u[e] . ik_j) * w[e]
```

| Layer | Scores | Keeps |
| --- | --- | --- |
| 2, 8, 14 | every visible latent | the best 512 |
| 20 | every visible latent | the best 512, and the best 2048 **blocks** of 8 latents by their best score |
| 24, 28, 32, 36 | the latents of those blocks (16 384) with its own `u` and `w`, on layer 20's keys | the best 512 |
| the rest | nothing | the picks of the last layer above |

- The block that holds the row's newest latent is always among the 2048.
- `w` has a sign: a score can be negative, and a negative one can still be picked while fewer than 512
  are visible.
- Queries rotate their last 64 values at the row's own position.
- Up to 512 visible latents nothing is selected: all are read. That is 1024 tokens in the first half
  and 512 in the second. Up to 16 384 tokens the candidate step changes nothing.

Tensors: `indexer.attn_q_b.weight` `[1280, 4096]` and `indexer.proj.weight` `[5120, 32]`, on the eight
layers, BF16.

- **Others.** Caldera has scores on tensor cores and a select of its own (C `kernels/attn_index.cu:565`,
  `:690`, `:1353-1465`), with ties to the lower row. llama.cpp has a fused score (`lightning-indexer.cu`)
  and pins the newest block with 1e30 in place of infinity, against NaN (L `deepseek41.cpp:331`).
  Selection overlap of Basalt and llama.cpp: 0.998 over 6250 tokens [measured by Basalt: C
  `docs/precision/deepseek41.md:114`].
- **Ares today.** `IndexerKernels` (`crates/gpu/src/indexer.rs`): the sum of rectified products, selection,
  lists handed to the attention plan. Its limits hold this shape: 4096 query values of at most 8192, 512
  picks of at most 4096, blocks of one cell, `2^21` blocks (`crates/cuda/src/q4.rs:121-151`, `:248-283`).
- **New.** Weights per head, keys that are not pooled raw keys, the tail rotation, blocks of candidates,
  a selection other layers reuse, the packed key format.
- **Shared with.** Mistral 5 Nano scores the same way: a key a token, weighted rectified products (#411).
  This is the part to build once for both.

### 3.5 Router and experts

[code: R `model.py:794-906`]

```
p    = sqrt(softplus(ffn_gate_inp @ m))                         384 values, in f32
ids  = the 6 largest of p + exp_probs_b                         p + exp_probs_b_vl inside an image
wt   = 1.5 * p[ids] / (sum p[ids] + 1e-20)                      without the bias
f(e) = down @ (silu(min(gate @ m, 10)) * clamp(up @ m, -10, 10))
out  = sum_i wt[i] * f(ids[i]) + f(shared)
```

The gate is clamped from above only. The shared expert has no gate and the same clamps.

| Tensor, `blk.N.` in front | Shape | Type |
| --- | --- | --- |
| `ffn_gate_inp.weight`; `exp_probs_b.bias`, `exp_probs_b_vl.bias` | `[5120, 384]`; `[384]` | F32 |
| `ffn_gate_exps.weight`, `ffn_up_exps.weight` | `[5120, 2304, 384]` | below |
| `ffn_down_exps.weight` | `[2304, 5120, 384]` | below |
| `ffn_gate_shexp`, `ffn_up_shexp`, `ffn_down_shexp` | `[5120, 2304]` twice, `[2304, 5120]` | Q6_K, Q8_0 |

Gate and up have one type in a layer in every file checked, as Ares needs it
(`crates/model/src/mixture/load.rs:326`). The types change by layer:

| File | Gate and up | Down |
| --- | --- | --- |
| UD-IQ1_S | IQ1_S (34 layers), IQ2_XXS (6) | IQ1_S (20), IQ2_XXS (20) |
| UD-IQ1_M | IQ1_S (20), IQ2_XXS (18), IQ2_XS (2) | IQ1_S (5), IQ2_XXS (15), IQ2_S (10), IQ2_XS (10) |
| UD-IQ2_XXS | IQ1_S (10), IQ2_XXS (15), IQ2_S (15) | IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, one Q2_K |
| UD-Q2_K_XL | IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS | IQ2_XXS, IQ3_XXS, IQ3_S, MXFP4 (7) |
| UD-Q4_K_XL, UD-Q8_K_XL | MXFP4, the trained weights | MXFP4 |
| ISTA IQ1_S | Q1_0 (24), IQ1_S (14), IQ2_XS (2) | Q1_0 (4), IQ1_S (26), IQ1_M (4), IQ2_XXS (2), IQ2_XS (4) |
| ISTA IQ1_M | IQ1_S (37), IQ1_M (1), IQ2_XXS (2) | IQ1_S (16), IQ1_M (4), IQ2_XXS (15), IQ2_XS (1), IQ2_S (4) |
| ISTA IQ2_XXS | IQ1_M (26), IQ2_XXS (8), IQ2_XS (6) | IQ1_M (11), IQ2_XXS (17), IQ2_XS (12) |

ISTA-DASLab's files hold the same metadata for the layout and the same tensor names. Two details differ:
the router is BF16, which Ares decodes at load, and `attn_output_a` is written as `[4096, 1024, 8]`, with the
same bytes.

- **Ares today.** The router is a softmax without a bias (`crates/cuda/kernels/expert_router.cuh:5`), the
  hidden values are `silu(gate) * up` without a clamp in every path: `expert_ffn.cuh:270`,
  `expertrows_gate_up.cuh:220`, `crates/runtime/src/expert_store/cpu/kernels.rs:1107`, `:1283`, `:1348`.
  384 experts, 6 picks and the widths fit the limits (`crates/cuda/src/experts.rs:148-151`, `:345`). All
  types of the table have CUDA kernels.
- **New.** The scoring and the bias in the pick; the clamps, in every path, or a miss on the CPU gives
  another result than the card; no gate on the shared expert.
- **The gap that costs speed.** The CPU has no written kernel for IQ1_S, IQ2_XS or Q1_0 as gate and
  up (MXFP4 has one since 2026-12-29), and none for any type of the table as down (`docs/dev/architecture/kernels.md`, "Experts on the
  CPU"): they decode each row to f32. As down that is every layer of every file. Caldera has kernels for
  the IQ types and MXFP4 (C `src/kernels/cpu/iq1_avx2.cpp`, `iq_avx2.cpp`, `iq_avx512.cpp`, `mxfp4_*.cpp`),
  MIT. For Q1_0 none was found there.
- **llama.cpp's CUDA path is not safe with these files.** Two open reports: IQ1_S and IQ1_M give logits that
  are not finite on an RTX 5090, right on the CPU
  ([ggml-org/llama.cpp#35712](https://github.com/ggml-org/llama.cpp/issues/35712)); IQ1_M gives garbage
  unless `--no-op-offload` is set ([#32367](https://github.com/ggml-org/llama.cpp/issues/32367)). As a
  reference use its CPU path.
- **Shared with.** The scoring functions become a field of the description. MXFP4 experts: Mistral 5
  Nano's file.

### 3.6 Engram

[code: R `model.py:296-365`, `engram.py`]

**Row ids, on the host.** `map` is the token map (129 280 entries to 99 092 ids), `pad = map[2]`.

```
t[0] = map[the token];  t[s] = map[the token s places before]
a token inside an image, or before the start, cuts: it and all older become pad
x = t[0]*m[0];  for s = 1, 2, 3:  x = x xor t[s]*m[s];  row[8(s-1) + h] = x mod prime[8(s-1) + h] + offset[..]
```

64-bit, wrapping. 24 rows of 256 values a layer, with multipliers, primes and offsets of its own. They
are in `ple.layer_multipliers` (2 x 4), `ple.head_vocab_sizes` and `ple.head_offsets` (2 x 24). The offsets
already count both layers in one table of 768 022 850 rows, `per_layer_token_embd.weight`.

**The block**, before the layer's first read, on all streams:

```
(key[0..3], value) = engram_kv @ (the 24 rows side by side, 6144)            engram_kv [6144, 25600]
d[s]  = sum(rms(h[s]) * rms(key[s]) * engram_gate[s]) / sqrt(5120)           engram_gate [5120, 4]
h[s] += sigmoid(sign(d) * sqrt(max(|d|, 1e-6))) * value                      the gate is 0 in an image
```

`sign(0)` is +1. No convolution and no state beyond the last three tokens.

**Test vectors**, calculated for this study from the GGUF's metadata. A Python transcription of R's rule
also rebuilt the stored multipliers, primes and offsets exactly:

- token 11 alone, layer 1, first four rows: 5935489, 27383162, 35151319, 49297276; the last: 376233586.
- token 44 after 33 after 22 after 11, layer 1: 3057966, 30651080, 44796572, 61963654; the last:
  377270028. Layer 14: 392922644, 412122504, 419165521, 434530089; the last: 757301463.

The table is a file of its own, the same for every quant, so a user can mix (G `engram/README.md`):

| Type | Size | Error of a row [measured by Unsloth] | Bytes a row |
| --- | ---: | ---: | ---: |
| IQ4_NL | 110.6 GB | 7.6 % | 144 |
| Q5_K | 135.2 GB | 3.6 % | 176 |
| Q6_K | 161.3 GB | 1.7 % | 210 |
| MXFP8, as trained | 202.8 GB | 0 | 264 |
| Q8_0 | 208.9 GB | 0.55 % | 272 |
| BF16 | 393.2 GB | 0 | 512 |

**A trap:** the MXFP8 file says type 43, which llama.cpp uses for plain E4M3 without a scale. Newer
llama.cpp refuses it, older read it wrong without an error (G `engram/README.md`). Ares knows type 43
as plain E4M3 (`GgmlType::F8_E4M3`) and decodes it row by row, without the MXFP8 block scales; the
deepseek41 weight table refuses that type for the Engram table by name, until a row decoder for MXFP8
is written.

- **Ares today.** Rows by the last tokens, read ahead, a row cache, a gate with the same formula
  (`crates/model/src/mixture/ngram.rs`, `crates/gpu/src/ngram.rs`).
- **New.** The block on the device: four tokens back, no convolution (`crates/cuda/src/q4.rs:400` asks
  for 2 taps or more), rows that do not add up to the width (`:393`), one weight in place of two norms,
  and its kernels; several layers and a token map in the mixture pipeline (still refused by
  `Shape::check_mixture`); a table in a file of its own; a table type for MXFP8 (a scale and 32 codes)
  beside plain type 43.
- **Shared with.** Qwen4-35B-A3B. A list of n-gram layers with an optional map and convolution covers
  both.

### 3.7 What a sequence carries

| State | Shape | Bytes, trained formats [calculated] |
| --- | --- | ---: |
| Compressed latents | a half a token in layers 2, 8, 14; one in 20 | 720 a token |
| Index keys | the same counts | 170 a token |
| Window rings | 128 x 528 bytes, 40 layers | 2.70 MB |
| The open pair of the compressor | `v` and `g`, 512 f32 each, 3 layers | 12 KB |
| Tokens for the hash | the last 3 | 12 |
| DSpark's rings | 128 x 528 bytes, 3 stages | 0.20 MB |

A checkpoint is the rings and the open pair: 2.7 MB. A window of drafts writes latents by position, so a
rejected one is overwritten. Two things need care:

- **The open pair.** Caldera keeps it apart until the count of accepted rows is known (C
  `include/basalt/models/deepseek41/attn_index.hpp:110-116`).
- **The rings need more than 128 cells while the model drafts.** A window of 8 rows in a ring of 128
  overwrites cells that the next step still reads when a draft is rejected. Caldera's ring has 136 cells
  (the same file, line 24). Ares's rings already hold the window and the rows of a step
  (`docs/dev/architecture/sequence-state.md`, "Sliding-window rings"), but only for layers whose attention
  has no indexer.

**The window can be rebuilt.** DeepSeek does not keep it in its long-lived cache. It replays the last 128
tokens and accepts an approximate result (P section 3.2.2).

## 4. A prompt needs half the layers

Layers 21 to 39 see older tokens only through layer 20's cache, and that cache is made from layer 20's
input. So for all but the end of a prompt the work stops there: layer 20 makes its latents and keys and
computes nothing else.

| How many rows run layers 20 to 39 in full | Exact? | Who |
| --- | --- | --- |
| all | yes | R |
| the last 2668: 20 windows of 127 and one more | yes, up to rounding | Caldera's default (C `src/models/deepseek41/prefill_plan.hpp:36-40`), Maya's from about 3700 new tokens on |
| a cone: the last layer one row, each layer before it 127 more | yes, up to rounding | an option in Maya, at any length (Maya's `SETTINGS.md`, line 1070) |
| the last 128 | no, but **trained for** | DeepSeek's service (P 3.2.2: "we additionally simulate the same replay during post-training"), an option in Maya. llama.cpp does it from layer 21 on; its layer 20 still runs in full |

[measured by Basalt] The exact cut moves the last row of a real prompt by KL 2.4e-6 to 1.7e-4, less than a
change of the chunk size does (C `docs/precision/deepseek41.md:95-96`).

For Ares this is a rule of the pipeline: *a layer whose later layers read earlier tokens only through a
shared cache and a window need not run them*. It follows from `kv_source_layers` and the window, never from
the model's name. On a small machine it saves more than compute: 128 rows touch far fewer experts of 19
layers than a whole prompt does (section 7.3).

**An agent's turn** of 500 new tokens gains nothing from the flat exact cut (2668 rows are more than it has)
and little from the cone: only layers 36 to 39 see fewer rows, about an eighth of the second half's work
[calculated]. The trained cut spares three quarters of it. A turn of 128 tokens or fewer gains nothing from
any. Which one is the default is a question for a measurement (section 11).

**What the trained cut needs to be right:**

- **Rows do not see cells of before.** DeepSeek cuts the window at the first replayed row (P 3.2.2). The
  ring of layers 21 to 39 still holds the end of the last reply, and between it and the replayed rows cells
  are missing. A list of cells must be made by position, never by what lies in the ring. llama.cpp masks
  the cells of the prompt it left out, and lets those of earlier batches through (L
  `deepseek41.cpp:459-489`).
- **A turn shorter than 128 tokens has no rows to replay but its own.** DeepSeek replays old ones, which
  needs what layer 20 read for them. An engine that kept the rings of the second half can run the new
  rows through all layers instead, which is exact.
- **What it buys beyond speed:** the rings of the second half are made anew at each prompt, so a state
  saved in the middle of a prompt stays good. With the exact cut it does not (requirement 19).

## 5. The drafter (DSpark)

A file of its own, `general.architecture = dflash`, 7.97 GB, 78 tensors [code: G header]. Embedding, output
head and vocabulary are the model's.

[code: R `model.py:1022-1159`, `:1278-1285`]

**After every step**, for each new token at position `p`:

```
c      = rms(fc @ (tap[37], tap[38], tap[39])) * enc.output_norm          fc [15360, 5120]
ring_i[p] = round8(rope(rms(wkv_i @ c) * kv_norm_i))                      stages i = 0, 1, 2
```

A tap is the mean of the four streams that **enter** a layer, not its output.

**A pass** makes 5 drafts. The rows are the newest token and four times token 128 799, at the next
positions. That id is also `<｜System｜>`, a real token of the prompt format. They run three layers as in
section 3, with these differences:

- window only, base 10 000, no YaRN;
- each row reads the 128 ring cells and **all five** rows of the block, later ones too;
- 128 experts of their own, 3 a token, always the text bias;
- the streams start equal, `pre` starts at `(1, 0, 0, 0)`.

```
y[i] = sum_s pre[s] * h[i][s];   base[i] = output @ (rms(y[i]) * output_norm)       i = 0..4
for i = 0 .. 4, prev = the newest token at first:
    e        = markov_w1[prev]                                  (256)
    logits   = base[i] + markov_w2 @ e
    chance   = sigmoid(conf_proj . (y[i], e))                   y before its norm
    draft[i] = prev = the best or a drawn token
```

| Tensor | Shape | Type |
| --- | --- | --- |
| `fc.weight`, `enc.output_norm.weight`, `output_norm.weight` | `[15360, 5120]`, `[5120]` | Q8_0, F32 |
| `markov_w1.weight`, `markov_w2.weight` | `[256, 129280]` | BF16, 66 MB each |
| `conf_proj.weight` | `[5376, 1]` | F32 |
| `blk.0..2.*` | the names of section 3 without cache, indexer, Engram and image bias; 128 experts | MXFP4 experts |

- **What it takes.** 0.75 GB beside the experts, 7.2 GB of experts at 18.8 MB each. Caldera keeps 32 of
  128 a stage: 2.41 GiB. The whole drafter: 7.47 GiB, and then drafting **lost** speed because the model's
  experts lost the room [measured by Basalt: C `docs/models/deepseek41.md:146-154`].
- **What it brings.** Code 62 to 83 tokens/s, conversation 65 to 78, prose 65 to 70, on 32 GB and 16 GB of
  VRAM with 121 GiB of RAM (same table). About even on long prose at temperature 1. Maya, with every
  expert in VRAM: 80 to 99 tokens/s.
- **Others.** Radiance does not use the confidence and takes the Markov step over the head's best
  candidates only, unless asked (D `deepseek41.cpp:381-384`). Strata left the drafter off by itself on a
  12 GB card: on, it gave 2 to 13 % [measured by Strata: S `docs/DEEPSEEK41.md:64`].
- **Ares today.** Drafters are kinds with prices and acceptance, and the DFlash kind has the shape of the
  protocol: taps, rings, one pass a window, a head view, drafter layers in the expert store that leave out
  a pick without a slot (`docs/dev/architecture/weights.md`, "A drafter's experts are in the tiers and
  never waited for"). It refuses these files by name (`crates/model/src/dflash/config.rs:59-77`).
- **New.** The block is built from the *model's* layer parts, so it comes after them. The Markov chain. The
  confidence as the chance the conductor reads. The ring attention takes 64 queries a K/V head today
  (`docs/dev/architecture/speculation.md`, "Attention over the ring"); here it is 5 x 64.
- **On a small card.** The experts should be requantized as Ares does for its drafters: at about 2 bits all
  384 are near 3.5 GB [estimate]. Whether the drafter earns its room on 12 GB is open: it takes about half
  of what is left for experts.
- **Shared with.** llama.cpp reads DSpark drafters of other models with the same heads (L
  `src/models/dspark.cpp:54`, `:79`). The two heads are the reusable part.

## 6. Tokenizer, template and images

### 6.1 Tokenizer

`tokenizer.ggml.pre = "joyai-llm"`, byte-level BPE, 128 000 tokens and 1280 more ids for control tokens,
127 741 merges, no BOS added. Three patterns split the text **one after the other**, each on what the last one
left [code: R `tokenizer.json`; L `src/llama-vocab.cpp:333-339`]:

```
\p{N}{1,3}
[一-龥぀-ゟ゠-ヿ]+
[!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+|[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+| ?[\p{P}\p{S}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
```

Ares reads the name: `joyai-llm` is a row of the pre-tokenizers (`crates/tokenizer/src/pretok.rs`),
three patterns one after the other, each on what the last left, and the test of the real header compares
its token ids with llama.cpp's (`crates/tokenizer/tests/joyai.rs`, `joyai_ids.txt`). Caldera's
hand-written splitter (C `src/models/deepseek41/tokenizer/pretok_joyai.cpp`) is the same three passes.

**Control tokens in user text are text.** The reference marks which parts of the prompt are its own and
encodes the same spelling inside a message as ordinary characters (R `encoding.py:156-187`). This is new in
1214 and matters for safety: a tool result must not open a turn. Eight markers for places in a picture
(`<｜box｜>` and the like) are the exception: they stay control tokens in what the assistant wrote.

### 6.2 Prompt format

DeepSeek says its encoder decides, not the Jinja file (R `encoding/README.md`). The GGUF carries a third
form, Unsloth's own port of the template. Rules that a template engine meets:

- A turn: `<｜User｜>...<｜Assistant｜><think>...</think>...<｜end▁of▁sentence｜>`. Without thinking the
  prompt ends in `</think>`.
- **Effort is a number**, 1 to 100: `low` 50, `high` 75 (default), `max` 100. It stands once, at the start,
  and only with thinking: `<｜System｜>Reasoning Effort: 75 (range 1-100, ...)`. The system message follows
  behind it without a second `<｜System｜>`. Without thinking a leading system message still begins with one
  (R `encoding.py:750-755`; the example "Basic chat" in its README leaves it out).
- Reasoning of earlier turns is dropped, unless the conversation has tools: then all of it stays.
- Tool results go into a user turn as `<tool_result>...</tool_result>`, sorted by the order of the calls.
- System messages in the middle: `<｜System｜>`.
- Recommended sampling: temperature 1, top-p 1 (R `README.md`, and `general.sampling.*` in the GGUF).
- **Calls (DSML)**, with a space after the marker:

```
<｜DSML｜ calls>
<｜DSML｜ invoke name="get_weather">
<｜DSML｜ parameter name="city" string="true">Berlin</｜DSML｜ parameter>
<｜DSML｜ parameter name="days" string="false">3</｜DSML｜ parameter>
</｜DSML｜ invoke>
</｜DSML｜ calls>
```

`string="true"` is raw text, `"false"` is JSON.

- **Ares now.** It reads the DSML form off the template (`DsmlFormat` in `ares_api`, detection in
  `crates/tokenizer/src/tools.rs`): the block of calls, each argument's tag and its `string` attribute,
  with nothing known by a model's name. The grammar writes raw text and JSON as the attribute says
  (`crates/grammar/src/calls.rs`), the stream splitter reads calls at every cut
  (`crates/server/src/tools/dsml.rs`), and the template's cases are golden conversations with
  `reasoning_effort` low, high and max (`crates/tokenizer/tests/deepseek41_chat.rs`). The template also
  accepts the aliases `minimal`, `medium`, `xhigh` and `none`, and an integer from 1 to 100; the maker's
  encoder names only low, high and max.
- **The best source is K**, DeepSeek's encoder in Rust under MIT (`deepseek-recipe-encoding/src/v4/dsv41.rs`,
  419 lines), with a parser for streamed replies. It keeps the places of control tokens apart from text
  (`deepseek-recipe-encoding/src/tokenizer.rs`), as 1214 does. Its last commit is two months older than 1214,
  so hold it to 1214's five cases first. It fits Ares's rule to take code. It does not fit the
  rule that a format is read off the template, so somebody has to decide which wins (end of section 11).

### 6.3 Images

A separate projector of 0.97 GB, `clip.projector_type = deepseek41v` [code: R `inference/vision.py`,
`image_processor.py`; G header]: 32 layers of 1024, 16 heads, SwiGLU of 2816, RMS norms with 1e-6, full
attention, 2D rotation, patches of 14. Then 3 x 3 patches side by side (9216 values) through two matrices
with GELU to 5120.

- An image of `h x w` cells is `[start] ([cell] * w [newline]) * h [end]`: at most 1024 tokens, all with id
  129 264. The three marks are learned vectors in the projector file.
- Small images are enlarged to 295 936 pixels; others keep their size up to the token limit; the rest is
  padded with grey 127.
- **In the text model** an image token uses the other router bias, gets no Engram, and cuts the n-gram. Its
  position is the plain index: no 3D rotation.
- **Ares today.** A tower generic over the backend for two projectors. New: this projector and the mask of
  image tokens in router and Engram.

## 7. Memory and speed

### 7.1 Weights

[calculated] from the headers. GB is 10^9, GiB 2^30.

| File | Experts | One expert | 240 experts | Other weights on the card | Engram table | Top-1 equal to the full model, 1017 [measured by Basalt; ISTA's by Strata] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| UD-IQ1_S | 107 GiB | 6.9 to 9.1 MB | 1.80 GB | 6.15 GiB | 103 GiB | |
| UD-IQ1_M | 123 GiB | 6.9 to 10.2 MB | 2.07 GB | 6.41 GiB | 103 GiB | 83.9 % |
| UD-IQ2_XXS | 148 GiB | 7.7 to 12.4 MB | 2.48 GB | 7.18 GiB | 126 GiB | 85.2 % |
| UD-Q2_K_XL | 183 GiB | 9.1 to 14.7 MB | 3.07 GB | 7.24 GiB | 126 GiB | 88.4 % |
| UD-Q4_K_XL (experts as trained) | 269 GiB | 18.8 MB | 4.51 GB | 7.88 GiB | 195 GiB | |
| ISTA IQ1_S | 91 GiB | 5.0 to 10.2 MB | 1.53 GB | 5.31 GiB | 103 GiB | |
| ISTA IQ1_M | 107 GiB | 6.9 to 9.9 MB | 1.79 GB | 5.31 GiB | 103 GiB | 82.5 % |
| ISTA IQ2_XXS | 123 GiB | 7.7 to 10.2 MB | 2.07 GB | 5.31 GiB | 103 GiB | 83.7 % |

**ISTA-DASLab's files are the better first target.** At the size of UD-IQ1_S there is one with 1.75 bits an
expert, and one 16 GiB smaller. They have benchmark results for revision 1214 itself: over AIME25,
GPQA-Diamond and LiveCodeBench, IQ1_S keeps 98.9 % of the full model's average, IQ1_M 100.2 % and IQ2_XXS
99.7 % [measured by ISTA-DASLab: I, the model card, at effort 50, with the Engram table in BF16]. The
agreement of single tokens is lower, as the last column shows, and token agreement of different sources
does not compare: Basalt found 80.0 % for its GSQ-RCO IQ2_XXS of 1017 where Strata found 83.7 %.

The last column is from C `docs/precision/deepseek41.md:121-128`, and for ISTA's files of 1017 from S
`docs/DEEPSEEK41.md:32`, `:91`, on another text. The token embedding (0.5 to 0.7 GB) is
not on the card. The other weights are mostly attention (3.9 GB), the shared experts (1.3 GB), the
head (0.5 GB) and Engram's projection (0.26 GB), for UD-IQ1_S.

### 7.2 K, V and state

| Context | Trained formats, 890 bytes | As Caldera pads them, 920 | f16, 3200 |
| --- | ---: | ---: | ---: |
| 128K | 111 MiB | 115 MiB | 400 MiB |
| 512K | 445 MiB | 460 MiB | 1.6 GiB |
| 1M | 890 MiB | 920 MiB | 3.1 GiB |

[calculated; the paper names 890 bytes too] For comparison, Flash-Next takes 13.9 MiB per 1000 cells
(`docs/dev/architecture/flash-next.md`, "Placements"): sixteen times as much.

**Placement.** Ares keeps K and V of a sparse model in RAM so that VRAM goes to the experts. Here a
million tokens cost the room of 125 experts out of 15 360, and 128K tokens that of 16. A row reads 8
selections of 512 latents, 1.2 MB, which over PCIe 4.0 costs about 0.05 ms, and it waits for them eight
times. In a prompt every row does so: 500 rows read 0.6 GB, 25 ms. Against that, on a 12 GB card 16 slots
spare 0.04 to 0.1 ms a token of reading from RAM, 125 slots 0.4 to 1 ms [estimate]. In decode the two are
about even at 128K, and at a million tokens the latents are better in RAM. So:

- start with everything in VRAM, growing with the text;
- leave the choice to the rule by value per byte (`crates/runtime/src/worth.rs`, `near_pages`), and expect
  it to move latents out at some hundred thousand tokens. This is the owner's general rule, only later;
- keep the index keys in VRAM always (170 bytes a token). Every scan reads all of them.

**The prompt cache gets cheap.** A conversation of 128K tokens is 117 MB and a checkpoint 2.7 MB. RAM still
belongs to the experts, so it stays last in rank, but the drive can keep many.

### 7.3 What was measured, and what the bytes allow

**Small machines, decode.** What others published for this model. "5 picks" means that the engine computes 5
of a token's 6 experts, which Strata 0.2.13 does by itself on cards up to 16 GB (S `docs/DEEPSEEK41.md:184`).
Stand-ins are experts in fast memory that replace a light pick; they change the answer. "Drafts" is written
where the source names them. H's numbers are its author's runs of a few questions on one machine.

| Machine | File, experts | tokens/s [measured by] |
| --- | --- | ---: |
| 12 GB RTX 3060, 31 GB RAM, drive 2.8 GB/s | 1.94 bits | 5.05, as Strata 0.2.7.1 ships, 5 or 6 picks [H `docs/HOTROD-DSV41-PORT.md:15`] |
| the same | the same | 7.5 to 7.9, 5 picks and stand-ins [H `README.md:61`] |
| the same | Maya-XS, IQ1_S | 6.7 to 7.1, stand-ins [H `docs/HOTROD-DSV41-PORT.md:312-314`] |
| 12 GB RTX 3060, 46 GB RAM | 2.0 bits | 8 to 10, 5 picks [Strata, S `docs/DEEPSEEK41.md:64`] |
| 12 GB RTX 5070, 64 GB RAM, drive 3.6 GB/s | 2.0 bits | 4.7 [Strata, S `docs/DEEPSEEK41.md:63`] |
| 24 GB RTX 3090, 64 GB RAM | EXL3 2.9 bits | 4 to 5 [Maya, its `SETUP.md`, lines 26-28] |
| 24 GB AMD card, 63 GB RAM | Maya-XS, 1.6 bits | 18.4, drafts [a Maya user, M `README.md:259`] |
| 96 GB RAM, no card used | ISTA IQ1_M | 5 to 9 [a llama.cpp user, [#35712](https://github.com/ggml-org/llama.cpp/issues/35712)] |
| 32 GB and 16 GB, 121 GB RAM | NVFP4, 173 GiB of it on the drive | 2.8 [Basalt, C `docs/models/deepseek41.md:23`] |
| 16 GB RTX 5060 Ti, 504 GB RAM | UD-IQ1_M | 21.9 and 18.5, drafts [a Basalt user, B `docs/community/runs/deepseek-v4.1-flash/`] |
| 16 GB RTX 5070 Ti, 187 GB RAM at 164 GB/s | UD-IQ1_M | 35.6 and 34.9, drafts [the same] |
| 32 GB RTX 5090, 188 GB RAM at 54 GB/s | UD-IQ2_XXS | 63.3 and 65.0, drafts [the same] |

On the 3060 with 31 GB a token takes about 140 ms: 43 ms are the card's own work, and about 65 ms the drive,
for 8 to 33 experts of 10 MB [measured by H, `README.md:82-88`, with stand-ins]. So 4 to 17 % of 200 picks
come from the drive, although VRAM and RAM hold only a sixth to a fifth of the experts [estimate].

**Small machines, prompts.** The same 3060 with 31 GB, the 117 GB of Maya-XS, every row through every layer
[measured by H, `docs/HOTROD-DSV41-PORT.md:337-341`]:

| New tokens | 17 to 19 (a follow-up) | 77 | 160 | 494 | 1965 | 7986 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Seconds | 2.0 | 8.5 | 10.3 | 15.2 | 20.0 | 43.3 |
| GB from the drive at most, at 2.8 GB/s [calculated] | 6 | 24 | 29 | 43 | 56 | 121 |

**This is the cost that matters for agents**, more than decode: seconds before every reply, for a few hundred
tokens. It comes from the experts, not from K and V, so the prompt cache cannot spare it.

**The picks.** Two profiles with counts are public. Radiance's comes from one run of 120 seconds with the
*uncensored* 1017 (4860 generated tokens, D `data/deepseek41-expert-profile.json`), Maya's from a mix of
texts with 1017 (M `data/expert-profile-ds4.bin`). What share of the picks falls on the most used experts
[calculated from both]:

| Experts held | Same run's own profile | The other profile |
| ---: | ---: | ---: |
| 4 % | 25 % | 10 % |
| 10 % | 43 % | 20 % |
| 20 % | 62 % | 32 % |
| 40 % | 84 % | 55 % |
| 60 % | 95 % | 75 % |
| 80 % | 99 % | 91 % |

Routing depends on the topic. A fixed profile is worth half of one made from the same run. Both columns are
fixed sets. **Tiers that follow the text can beat the first column**: 70 % of the picks in VRAM on a 32 GB card
with UD-IQ1_M [measured by Basalt: C `docs/precision/deepseek41.md:173`], where about a fifth of the experts
fit [calculated], and the 83 % or more from VRAM and RAM of the 3060 above, with stand-ins.

**Decode by bytes moved** [estimate]. UD-IQ1_S, 128K context, no drafts, one token at a time, all 6 picks.
Assumptions: 1.3 GiB of each card for the system and step buffers; memory of 504, 448, 936 and 1792 GB/s for
12, 16, 24 and 32 GB (an RTX 4070, 5060 Ti, 3090 and 5090); RAM read at 60 GB/s by the CPU and the link
together, because both share it (54 to 62 GB/s on the two-channel machines of Basalt's runs); an expert from
the drive is read from RAM once more; no overlap of the stages, no compute time. The first number takes the
first column above, the number in brackets the second. **Neither is a bound**: the first is what a fixed set
made for this text does.

| VRAM | RAM tier | Slots | Held | Picks from VRAM, RAM, drive | From the drive a token | Dense, VRAM, RAM | tokens/s with a drive of 7, 3, 1.2 GB/s |
| ---: | ---: | ---: | ---: | --- | ---: | --- | --- |
| 12 | 22 GiB | 635 | 25 % | 26, 43, 31 % | 558 MB (1121) | 13.1, 0.9, 22.3 ms | 8.6, 4.5, 2.0 (5.0, 2.4, 1.0) |
| 12 | 40 GiB | 635 | 41 % | 26, 60, 15 % | 265 MB (782) | 13.1, 0.9, 22.3 ms | 13, 8.0, 3.9 (6.6, 3.3, 1.4) |
| 12 | 56 GiB | 635 | 56 % | 26, 68, 7 % | 121 MB (513) | 13.1, 0.9, 22.3 ms | 19, 13, 7.3 (8.8, 4.7, 2.1) |
| 16 | 22 GiB | 1208 | 28 % | 38, 36, 26 % | 476 MB (1045) | 14.7, 1.5, 18.7 ms | 10, 5.2, 2.3 (5.3, 2.6, 1.1) |
| 16 | 40 GiB | 1208 | 45 % | 38, 50, 12 % | 221 MB (712) | 14.7, 1.5, 18.7 ms | 15, 9.2, 4.6 (7.0, 3.6, 1.6) |
| 16 | 56 GiB | 1208 | 60 % | 38, 57, 5 % | 96 MB (451) | 14.7, 1.5, 18.7 ms | 21, 15, 8.7 (10, 5.2, 2.4) |
| 24 | 22 GiB | 2353 | 36 % | 54, 27, 19 % | 342 MB (893) | 7.1, 1.0, 13.7 ms | 14, 7.4, 3.3 (6.4, 3.1, 1.3) |
| 24 | 40 GiB | 2353 | 53 % | 54, 37, 8 % | 150 MB (579) | 7.1, 1.0, 13.7 ms | 23, 14, 6.8 (8.9, 4.5, 2.0) |
| 24 | 56 GiB | 2353 | 68 % | 54, 42, 3 % | 56 MB (338) | 7.1, 1.0, 13.7 ms | 33, 25, 15 (13, 7.0, 3.2) |
| 32 | 22 GiB | 3499 | 43 % | 66, 20, 13 % | 242 MB (748) | 3.7, 0.7, 10.1 ms | 20, 11, 4.6 (7.7, 3.7, 1.5) |
| 32 | 40 GiB | 3499 | 60 % | 66, 28, 5 % | 96 MB (451) | 3.7, 0.7, 10.1 ms | 36, 22, 11 (11, 5.8, 2.5) |
| 32 | 56 GiB | 3499 | 75 % | 66, 32, 2 % | 29 MB (225) | 3.7, 0.7, 10.1 ms | 54, 42, 26 (18, 10, 4.7) |

Held against the runs above, with their file, 5 picks for Strata and H, and a RAM tier of 18, 34 and 52 GiB
for 31, 46 and 64 GB [estimate]: the 3060 with 31 GB should do 3.4 (2.1) and did 5.05; with 46 GB 5.7 (2.8) and
did 8 to 10; the 5070 with 64 GB 11 (4.5) and did 4.7. With a drive of 7 GB/s assumed, the 3090 should do 8
(4) and did 4 to 5. **So the sums are good to a factor of two in either direction**, and they are for comparing
machines and files, not for promising a speed.

Read it so:

- **With 22 GiB the drive decides.** Reading from it takes about two thirds of a token even at 7 GB/s, and
  five sixths at 3 GB/s. A drive at 1.2 GB/s, about what Ares measured for experts on its development machine
  (`docs/dev/experiments/qwen4-35b.md`), leaves 1 to 5 tokens/s there.
- **RAM is worth as much as VRAM here.** On a 12 GB card, 56 GiB in place of 22 doubles the speed; so does a 32 GB
  card in place of 12 with 22 GiB. What counts first is how many experts are held at all.
- **On 12 and 16 GB the dense weights and the reads from RAM are the next costs**, 13 to 15 and 19 to 22 ms. A
  window of several rows reads the dense weights once. So drafts, or several requests at once, help there even
  though the drive is busy.
- **UD-IQ1_M** has experts 15 % larger and loses about a quarter of the speed on a 12 GB card, by the same
  sums. UD-IQ2_XXS loses a bit less than half. **ISTA's IQ1_S** gains 40 %: 12, 6.4 and 2.9 tokens/s in the
  first line.

**An agent's turn by bytes** [estimate]. Radiance's profile also counts 524 prompt tokens. They touched 61 % of
all experts, 71 GB in UD-IQ1_S. They came in 36 steps, so they are several short prompts, not one text, and
one text may touch fewer: of the experts that were not in VRAM, a prompt of 1043 tokens picked at most 43 %
[calculated from the times of a Maya user, M `docs/ds4-skip-unpicked.md`]. What of the 61 % lies on the drive:

| VRAM | RAM tier | Every layer for every row | Half the layers for 128 rows | Time of the second at 7 and at 3 GB/s |
| ---: | ---: | ---: | ---: | --- |
| 12 | 22 GiB | 46 to 52 GB | 34 to 41 GB | 5 to 6 s; 11 to 14 s |
| 12 | 56 GiB | 19 to 27 GB | 13 to 20 GB | 2 to 3 s; 5 to 7 s |
| 16 | 40 GiB | 28 to 36 GB | 20 to 28 GB | 3 to 4 s; 7 to 9 s |
| 24 | 56 GiB | 12 to 18 GB | 8 to 14 GB | 1 to 2 s; 3 to 5 s |
| 32 | 56 GiB | 8 to 13 GB | 6 to 10 GB | 1 s; 2 to 3 s |

The first column of the first line agrees with the 15 s, at most 43 GB, that the 3060 took for 494 tokens. Fifty
turns at 12 GB and 22 GiB read up to 2 TB, if each touches as much as this one. That does not wear the drive,
but it keeps it busy.

**A long prompt by bytes** [estimate]. It touches nearly every expert of layers 0 to 19, which are 53 GB, and
those that 128 rows pick in the other 20. Of these, 56 to 60 GB come from the drive on the smallest machine of
the table and 16 to 17 GB on the largest. Read layer by layer in one pass that is about 8 s and 2.4 s at 7 GB/s
for each pass of up to 32 768 tokens, which is as wide as Ares's pass is today
(`docs/dev/architecture/flash-next-prompts.md`). After that the card decides: about 8 billion multiplications a
token for 20 layers (P names 8B active parameters for a prompt, 16B for decode). Published: 957 tokens/s at 16K
and 1187 at 64K on 16 GB of VRAM with all experts in RAM [a Basalt user, B], 395 on 24 GB with 63 GB of RAM [a
Maya user, M]. H reads 35 000 tokens in 134 s in chunks of 2816, because each chunk reads the experts again
[measured by H, `README.md:308-315`]: the pass layer by layer is worth much here.

**The indexer at depth** [calculated]. Four full scans a token: 2.5 keys a token of context, 68 bytes each. At
128K that is 22 MB and 1.3 GMAC a token, at 1M 178 MB and 10.7 GMAC. In decode this is below a millisecond.
A turn of 500 tokens at 512K costs 2.7 TMAC, a few tenths of a second on a card of the 12 GB class
[estimate].

**Engram.** 48 rows a token, each in another place. With reads of 4 KiB that is 48 reads, 0.2 MB. In decode
they run together in the time of one or two reads; layer 1 needs its rows after one layer, layer 14 has
time. A prompt of 16K asks for 786 000 rows: 1 to 3 s on a drive with 300 000 to 800 000 reads a second, less
what repeats [estimate]. They compete with the experts for the same drive.

## 8. What Ares has, what is new

| Part | In Ares | Work | Shared later with |
| --- | --- | --- | --- |
| Expert store, tiers, profile, pool, promotions | yes | sizes; a full use of the drive; whether a token's picks stay close in time as H measured | all mixtures |
| Verify rows that wait for the drive only while worth it | yes (`expert_store/windows.rs`) | none | all |
| Prompt pass layer by layer | yes (`flash-next-prompts.md`) | a stop at the last source layer, a replay | models with a shared cache |
| Pages, prefix index, prompt cache | yes | a page part owned by one layer and read by others, 64 or 128 latents a page | the same |
| K/V formats | f16, q8 to q4 | the two trained formats; one format for the one latent | |
| Ring of a window | yes, without an indexer | a window of 128 beside a list | |
| Indexer kernels | yes | weights, tail rotation, two levels, reuse | Mistral 5 Nano |
| Attention kernels | yes | a new block for one latent, sink, low rank | partly Mistral 5 Nano |
| Streams and pending write | yes | Sinkhorn mix, full matrix write | the write alone: Mistral 5 Nano, with a diagonal matrix |
| Router | softmax | scoring as a field, bias, image bias | Mistral 5 Nano (sigmoid, bias, scale) |
| Expert product | SwiGLU | the clamp, in all paths | |
| CPU experts | some types | IQ1_S, IQ2_XS and Q1_0, and small types as down | all small quants |
| n-gram table | one layer | several, map, no convolution, own file | Qwen4 |
| Drafter kinds | `mtp`, `dflash` | `dspark` on the model's own layers | |
| Tokenizer rules | three | one more | |
| Tool format | two and channels | DSML | |
| Image tower | two projectors | one more, an image mask | |
| Two cards | by layers, every layer | the cut: below | |

**The mixture pipeline must be made general first.** It reads `qwen4exp`'s configuration directly
(`docs/dev/architecture/pipelines.md`, step 10). This model needs from the description: per layer its
attention kind with its cache source and selection source; the scoring function; the clamp; the stream mixer's
kind; a list of n-gram layers; a last layer for prompts.

**Two cards.** A cut by layers is free of copies only at a source layer. Caldera allows cuts at 2, 8, 14 and 20
only, and 20 halves the model (C `src/models/deepseek41/context_policy.hpp:32-60`). llama.cpp cuts anywhere and
mirrors the source's rows on the other card (L `deepseek41.cpp:682-686`): 288 bytes a new latent and 68 of its
key. A cut between a layer that selects and those that reuse its picks also sends each row's 512 picks, and
past layer 20 its 2048 candidate blocks: some 10 KB a row. That is cheap. Ares should mirror.

**Vulkan.** Every new kernel needs its twin. llama.cpp has shaders for the hyper-connections and for the
indexer's scores. Caldera, Maya and Radiance have CUDA or HIP only for this model, Strata 0.2.13 had Metal
beside them.

## 9. Requirements for an implementation

For Ares and for anybody else. Each has a test that fails when it is missed.

**The file**

1. Read the layout from the metadata: ratios, both source lists, candidates, Engram, clamps. No layer number in
   code. *Test: a made-up file with other sources and ratios runs against the reference.*
2. Refuse by name: ratios above 2, a source with ratio 0, a layer without a source, candidate consumers with
   another ratio, a hash row outside the table, table type 43 unless its blocks are read as scale and 32 codes.
3. Take the Engram table from the model's shards or from a file of its own, and check its row count.
   *Test: 768 022 850 rows.*
4. Do not confuse the padding ids: `tokenizer.ggml.padding_token_id` is 1, `engram.pad_token_id` is 2.

Files exist in more than one layout. Unsloth's and ISTA-DASLab's of revision 1214 agree. Maya's have an Engram
table for each layer under `deepseek41.engram.*` keys (M `docs/INTEL_ARC.md:23-28`), and ISTA's first files of
1017 have an unfolded gate and no router bias for images (S `docs/DEEPSEEK41.md:42-49`). Take the first layout
and refuse the others by name. The keys `deepseek41.dspark.*` are only in Unsloth's files: read the drafter's
layout from the drafter's file.

**The layer**

5. The epsilon of norms is 1e-20, Sinkhorn's 1e-6. An epsilon of 1e-6 in the norms is wrong and hard to see.
6. The collapse uses the weights of the half before, the first one stream 0.
   *Test: one layer against the reference; swapping them changes the output.*
7. The stream matrix is read by columns in the write.
8. Rotate the last 64 values in adjacent pairs. Rotate the output back. No magnitude factor with YaRN.
   Window-only layers have another base and no YaRN.
9. Rotate a latent and its key at the first position of the group. Make the key from the latent before its
   rotation.
10. A pair becomes visible to the token that completes it. *Test: positions 0 to 5 one at a time and all at
    once give the same logits.*
11. The sink is in the denominator only. A row with no visible latent reads the window alone and must not
    divide zero by zero.
12. Weight the rectified products; scale them by `1 / sqrt(128 * 32)`; allow negative scores.
13. Pin the block of the newest latent. Restrict layers 24, 28, 32 and 36 to the blocks of layer 20. *Test: a
    text of more than 16 384 tokens; below that the rule does nothing.*
14. Pick by score plus bias, weigh by score alone, normalize, then 1.5. The router runs in f32.
15. Clamp the gate from above and up on both sides, in the experts and the shared expert, on the card and on the
    CPU.
16. The n-gram hash: the vectors of section 3.6. The gate of an image token is zero, and the token cuts.

**State**

17. A window of drafts must leave no trace when rejected. The open pair needs a copy, and each ring needs at
    least 127 cells more than the widest window has rows. *Test: windows of 1 to 8 rows with every number
    accepted, past position 128, against one token at a time.*
18. The result of a row does not depend on the rows beside it.
19. A saved state is valid where a prompt ended. Inside a prompt that skipped layers it is not: the rings of
    layers 21 to 39 were never filled there. The exception is an engine that cuts to the last 128 rows at
    every prompt and makes those rings anew.
    Cells of a ring that a skipped row should have written must not be read as if they were its own. *Test: a
    long reply, then a prompt of 300 tokens with the cut, against a reference that cuts the window as P 3.2.2
    says.*

**Prompts and replies**

20. The five cases in R `encoding/tests/`, byte for byte, then as token ids.
21. A control token spelled in a message or a tool result is ordinary text.
22. DSML calls: several in one block, raw and JSON values, order of the results.
23. Effort as a number and by name; reasoning kept when the conversation has tools.

**How to hold it to a reference**

- A small made-up model: R `model.py` builds one from its defaults, but its kernels need CUDA. Replace the
  functions of `kernel.py` with plain PyTorch, following section 3. Maya has torch references with the roundings
  written out (M `tools/ds4/ref.py`, `ref_gguf.py`, `dspark_ref.py`), MIT. They load one layer at a time, so the
  real files run on one card of 24 GB, by their own description.
- Radiance has every part as a plain CPU operation with tests, Apache-2.0: rounding, pooling, sparse attention
  with the sink, scores, candidates and picks (D `libref/ref_sparse_kv.cpp:62-435`), the stream mixer (D
  `libref/ref_mhc.cpp:227-300`), the router (D `libref/ref_glm.cpp:192`), the hash (D `libref/ref_ngram.cpp:97`).
  It is the nearest thing to the CPU reference Ares needs.
- llama.cpp for whole answers, **on the CPU** (section 3.5 says why). **It does not round as the reference does
  and cuts layers 21 to 39 to the last 128 rows of a prompt.** Compare on prompts of up to 128 tokens, or ask
  for the logits of every row (it then cuts nothing), and expect differences at the size of the rounding.
- What agreement others reached: `attn_out` within 4e-3 to 1.1e-2 of llama.cpp, which is as large as llama.cpp's
  own difference between a prompt and single tokens; the first 16 greedy tokens equal on two of three texts
  [measured by Basalt: C `docs/precision/deepseek41.md:111-114`].

## 10. The order to build it

Each step is one pull request or a few, can be merged alone, and has its own test. A step needs those before it
unless it says otherwise.

**Step 1 stands built.** `crates/model/src/deepseek41` has the configuration, the weight table by
role and the writer of the made-up file; no pipeline runs the architecture. Its tests are
`crates/model/tests/deepseek41.rs` (made-up headers and the made-up file), `deepseek41_real.rs`
(`ARES_TEST_DEEPSEEK41`, the real part 1 header) and the golden list
`crates/model/tests/golden/deepseek41-tensors.txt` made from the six parts' headers: 1043
tensors. The header corrected or completed these points of the study:

- `attention.compress_ratios` has 43 entries: the 40 model layers' ratios followed by three zeros
  for the DSpark block (`headers.txt` line 41); the table above says only "three more".
- The model header records the DSpark geometry itself in `deepseek41.dspark.*`: block size 5,
  noise token 128 799, target layers 37, 38 and 39, Markov rank 256, 128 experts and 3 used
  (`headers.txt` lines 64-69). The drafter file's keys are `dflash.*` (lines 1174-1206).
- The Engram keys are `engram.vocab_size` 16 000 000, `engram.compressed_vocab_size` 99 092,
  `engram.pad_token_id` 2 and `engram.token_map` of 129 280 entries (`headers.txt` lines 60-63).
  `ple.layer_multipliers`, `ple.head_offsets` and `ple.head_vocab_sizes` are flat arrays of 8,
  48 and 48 entries (lines 56-58), and the offsets are the running sums of the vocabularies.
- The header has `embedding_length_out` 20 480 (four times 5120) and `hash_layer_count` 0
  (`headers.txt` lines 46 and 59), which the table above did not name.
- `per_layer_token_embd.weight` [256, 768 022 850] is the single tensor of part 6
  (`headers.txt` line 1164). The weight table takes it when the model file holds it; it is left
  out when the file has none.

| Step | What | Held to |
| --- | --- | --- |
| 0 | The mixture pipeline takes a description: layer kinds, scoring, n-gram layers, stream mixer. No new model. | Qwen4's bits unchanged |
| 1 | `deepseek41`: configuration, tensors by role, refusals; a writer for made-up files | headers of every quant in section 3.5; made-up files read by llama.cpp |
| 2 | Tokenizer rule, prompt format, DSML. Needs no step before it | `encoding/tests/`, token ids of the Hugging Face tokenizer |
| 3 | The CPU reference of all of section 3 | Maya's torch reference, Radiance's CPU operations, and llama.cpp's CPU path on the made-up file; the hash vectors |
| 4a | Router scoring, bias, clamps: CUDA, CPU, then Vulkan | step 3, and Qwen4 unchanged |
| 4b | Hyper-connections: port llama.cpp's or Caldera's kernels | step 3 |
| 4c | Engram: several layers, map, no convolution, a table of its own | step 3; Qwen4-35B-A3B unchanged |
| 4d | The indexer: weights, candidates, reuse. Built for Mistral 5 Nano too | step 3, at 1K, 20K and 200K latents |
| 4e | The attention block with ring, compressed cache and packed rows | step 3, bit-exact packing against R's rounding |
| 5 | The layer graph on one card: decode of 1 to 8 rows, experts in tiers, everything in VRAM but experts | step 3 on made-up files; a real small file on a short text against llama.cpp on the CPU |
| 6 | State: several sequences, rejected drafts, checkpoints, the prompt cache | requirement 10, 17, 19 |
| 7 | CPU kernels for IQ1_S, IQ2_XS and Q1_0, and for the small types as down. After 4a, beside the rest | `ares-quant`; time a layer against the decoded path |
| 8 | Prompts: the pass layer by layer, the stop at the last source layer, the replay, a page's worth of indexer rows at once | KL of the last row against every layer for every row |
| 9 | The drive: expert reads and Engram rows share one budget; row cache; the turn of an agent | bytes and seconds a turn |
| 10 | DSpark: heads, block, confidence into the draft policy, requantized experts | Maya's `dspark_ref.py`; tokens equal with and without; A B A B |
| 11 | Images | R `vision.py` on the CPU |
| 12 | Two cards; Vulkan complete; `ares setup`, recommended sampling, features and models pages | the tests above on each placement |

**The host half of step 4c stands built.** `Lookup` describes a list of n-gram layers with a hash each,
plain or mapped tokens and no convolution where `conv_kernel` is 1; `NgramFeed` finds, reads, reads ahead,
saves and settles the rows of all of them in `[token][layer][head]` order; `deepseek41::Config::lookup`
gives the model's `Lookup`, held to the CPU reference and to `golden/deepseek41-engram.txt`, and the
weight table refuses type 43 (F8_E4M3) for the MXFP8 table by name. What is left of 4c: the kernels, the
block on the device, and a table type for MXFP8 (scale and 32 codes); `Shape::check_mixture` still
refuses several layers, a token map or a table without a convolution until the block runs on the device.
The feed must give image cells as `Lookup::NO_TOKEN`: the chat's image pad id is a real token of the map
and would not cut.

**Step 3 stands built** in `crates/model/src/deepseek41/reference/`: the CPU reference of sections 3.1 to
3.4 and 3.6, the norms, the final mix and the output head, the attention block with its window ring, shared
compressed cache and two-level indexer, the Engram hash and block, the hyper-connections with every Sinkhorn
round from the description, the `sqrt(softplus)` router and clamped routed and shared experts, entries for
an Engram layer, a feed-forward half and an attention block, the sequence state with windows and a commit of
a prefix, the half-layer shortcut of section 4, and three rounding options: plain `f32` storage (the option
the kernels are held to), the packed trained cache (round8 window latents, round4 compressed cells, round4p
index keys), and `as trained`, which adds the maker's roundings on the way (`round8` of the attention's
output and of the matrix inputs, `round4p` of the indexer's queries) and shows what the rounding is worth.
Each part takes the description and the weights by role and returns the values after every stage, with sums
in `f64`. The choices of the indexer, the candidate blocks and the router report a tie at their border; a
window may name its rows as image rows, which cut the hash, get a zero Engram gate and use the vision router
bias, and the window keeps one state and replays the accepted rows at commit.
`crates/model/tests/deepseek41_reference.rs` and `deepseek41_attention.rs` hold each part to a plainly
written calculation and the hash to llama.cpp's own `engram_hash` loop
(`golden/deepseek41-engram.txt`); the hash head names its llama.cpp source and commit, and
`tools/deepseek41-reference/` holds that generator, the logits runner, the loader and the llama.cpp patch
with their README. `deepseek41_windows.rs` holds the
whole model to the same bits under cuts of 1, 3, 7 and uneven rows, a rejected window part, two sequences
beside each other, texts ending inside a compression group, the packed and as-trained options, image rows
and the shortcut. The comparison's angles use the maker's `f32` table and the packed rounding refuses
non-finite values with the place named. `deepseek41_llama.rs` holds the whole made-up model to llama.cpp's
CPU path on texts of 5, 14, 50 and 108 tokens and one of 948 tokens, with and without Engram
(`golden/deepseek41-tiny-logits.txt`, 1302 rows) and asserts that no golden text has a tie at a choice
border: the worst relative RMS difference is 7.3e-6, within 2e-5 for texts up to 108 tokens and 1.5e-5 for
the 948-token text. llama.cpp's copied tree needed its hard-coded four streams in `deepseek4.cpp`, `ggml.c`
and the CPU `dsv4_hc_comb` op made general to run the nine-stream made-up model; that is a limitation of
that tree, not a numerical difference.

The DSpark drafter (section 5) has its own CPU reference in `crates/model/src/deepseek41/dspark/`: its
description reads its own `dflash` file and checks it against the main model's `deepseek41.dspark`
geometry, the tensors load by role, a made-up drafter file matches the made-up main model, the ring seed,
three-layer block (single-pass hyper-connections, window attention over the ring and all block rows, and
its mixture) and the confidence and Markov heads have a plainly written second calculation in
`deepseek41_dspark.rs`; the heads follow llama.cpp's `build_dspark_markov_head`. It rounds
nothing unless `Rounding` asks for it, reports ties, and refuses a seed that does not follow the last
accepted row. `golden/deepseek41-dspark.txt` holds it to llama.cpp over 193 rows of eight made-up
drafters: the worst relative RMS of the logits is 1.0e-6 on llama.cpp's taps and 2.5e-6 on those of our
main reference. The as-trained option was never compared with the maker's code running, and leaves its
bf16 casts out. Whether the maker rounds the input of `fc` depends on that weight being FP8, which the
GGUF does not tell. No pipeline, expert tier
or server path runs the drafter yet.

The sources disagreed in five places. R and llama.cpp cut the Engram n-gram at an image token, an id outside
the token map and the start of the text, replacing that token and all older ones with the pad token; the
contributor's hash had no cut for an image or an out-of-range id, and this reference follows R and llama.cpp.
R's `Gate.forward` and llama.cpp's main graph normalise the picked weights only when more than one expert is
picked, while llama.cpp's DSpark graph normalises even a single pick with a 6.1e-5 clamp on the sum; this
reference follows R and the main graph in the main model and in the drafter: a single pick is not divided; the contributor
divided even for one pick, which the real model (six picks) never reaches. The contributor's oracle
imitates R's bfloat16 and FP8/FP4 activation rounding, which
llama.cpp and the other Ares references do not; the plain reference keeps `f32` storage with `f64` sums and
matches llama.cpp, the packed-cache option follows the study's stored-cache formats, and the as-trained
option adds the roundings on the way. R and the contributor multiply an unnormalised vector by the
hyper-connection `hc_fn` and scale the result by its RMS,
while llama.cpp normalises the vector before the matrix; the two are equal in exact arithmetic and differ
only in `f32` rounding, and this reference follows R. Finally llama.cpp and R leave the order of equal ties
in the indexer's cell and candidate-block choices open; this reference takes the lower index for both, as
Caldera does for cells.

Before step 0 comes question 1 of section 11: it needs no code in Ares, and it decides how much of step 9 is
worth building. Steps 1 to 3 and 7 need no card. A first useful state is step 6; a fast one on small machines
is step 9.

**What to port, and from where** (all MIT or Apache-2.0; the licences to be checked again at the commit taken):

| Piece | From |
| --- | --- |
| Hyper-connections | L `ggml/src/ggml-cuda/dsv4-hc.cu`, `ggml-vulkan/vulkan-shaders/dsv4_hc_*.comp` |
| Packed rows | M through C `kernels/cache_rows.cuh` (three notices in its header) |
| Ring, compressor, indexer, selection | C `kernels/attn_index.cu` with `include/basalt/models/deepseek41/attn_index.hpp` |
| Sparse attention, grouped output | C `kernels/attn_mqa.cu`, `prefill_attn.cu`, `attn_out_grouped.cu` |
| CPU experts | C `src/kernels/cpu/iq1_avx2.cpp`, `iq_avx2.cpp`, `iq_avx512.cpp`, `mxfp4_avx2.cpp` |
| CPU reference | D `libref/`, and M `tools/ds4/ref.py` |
| Hash | L `src/models/deepseek41.cpp:242-280` |
| Drafter heads | C `src/models/deepseek41/dspark_kernels.cu:246-350` |
| Prompt format | K `deepseek-recipe-encoding/src/v4/dsv41.rs` |

## 11. What only a measurement answers

1. **How well tiers that follow the text work with little RAM.** The table of section 7.3 spans a factor of two
   to three between its two columns, and of the runs known two beat both and the others lie between or below
   the first. A routing trace of real agent runs,
   replayed through the store's rules, decides before any kernel is written. Radiance and Maya record counts,
   not traces. Strata 0.2.13 or H runs on a machine of 12 GB and 32 GB, so the trace can come from there, with a
   small change to its engine, and the same runs give the speed that Ares has to beat.
2. **What an agent's turn reads.** The 3060 gives seconds for 18 to 8000 new tokens, of one prompt each. Open is
   how many experts a turn touches by layer, and how many of them the next turn touches again.
3. **The last 128 rows or the last 2668?** Quality over many turns, where each turn's rings come from a replay.
   DeepSeek says the loss is small and names possible loss of ability as a limit of the method.
4. **Does the drafter earn its 2.4 GiB on 12 and 16 GB?** Against the same room for experts. Strata's answer on
   12 GB was no by default, and 2 to 13 % when forced.
5. **The CPU or the link** for experts of 7 to 9 MB in 1-bit types, whose decoding is slow. The store measures
   it; the question is how good the CPU kernels must be.
6. **Drafts when the drive decides.** Does a verified row bring more than its extra reads cost?
7. **Several requests at once.** They share the dense weights but touch more experts. Where is the turning point
   on a small machine?
8. **Engram's type.** Does IQ4_NL, with 7.6 % error, cost answers against Q6_K? The table is separate, so this is
   one download.
9. **The trained cache formats against Ares's q8** as a check that the port is right, not as an option.
10. **Engram and experts on one drive.** Whose reads go first, layer by layer?
11. **Which smallest file is worth using.** ISTA's IQ1_S has good benchmark results (section 7.1), UD-IQ1_S no
    published quality number that was found. For ISTA's files of 1017 Strata measured the perplexity: at 1.75
    bits it is 21 % higher over all, 10 % on agent work, 14 % on text in several languages and 53 % on English
    prose (S `docs/DEEPSEEK41.md:31-32`). None was found for German or for tool calls that must parse.
12. **Pruning and stand-ins.** Leaving out or replacing light experts that only the drive holds helps where decode
    waits for it. Basalt and Maya measured gains with small losses (C `docs/precision/deepseek41.md:146-190`,
    Maya's `SETTINGS.md`, lines 1258-1283). H went from about 5 to 7.5 tokens/s with stand-ins, a read-ahead that
    learns and other changes, and judged the answers by reading them. In Ares it stays opt-in.

And one decision that is not a measurement: does DeepSeek's encoder become code in Ares, or does the template
engine learn what the file's template needs? DeepSeek says the encoder is right where the two differ. The rule of
Ares so far is that the file's template decides.

## 12. Risks

| Risk | Why | What limits it |
| --- | --- | --- |
| It runs on small machines and nobody wants to use it | 5 tokens/s and 15 s for a turn of 500 tokens on 12 GB, 31 GB and a drive of 2.8 GB/s, measured by others; a drive of 7 GB/s should halve the wait | Question 1 and 2 first; say plainly which machines it is for (64 GB of RAM, a fast drive) |
| The first public target is 1-bit experts | 16 to 18 % of tokens differ from the full model at 1.75 bits, though benchmarks hold | Name the quality in the documentation; test tool calls on the small files |
| A large port at once | five new kernel families, two backends | steps 4a to 4e each with a reference test |
| The pipeline bends to one model | shared caches, reuse, candidates | build 4a, 4b and 4d with Mistral 5 Nano's needs beside them |
| Small errors that do not show | epsilon, lagged weights, column order, YaRN's factor | the list of section 9 as tests |
| Development machine too small | 214 GB on the drive for the smallest file, 12 GB cards | made-up files; one layer at a time from the real file on the CPU |
| CPU and card disagree | clamps and rounding in two places; about 1 % of a layer's output in Basalt | one rounding for both, as Ares does today |
| The template | three versions of the format exist | the encoder's tests decide |
| A next revision changes it | 1017 to 1214 changed only how text becomes tokens | the shape is in the metadata |

## 13. What was not found

- An exact run (6 picks, no stand-ins) on 12 GB of VRAM that says so. H's 5.05 may be one.
- Any run on 12 GB of VRAM with a drive of 7 GB/s.
- Quality numbers of Unsloth's files of revision 1214, or of UD-IQ1_S at all; for any small file, numbers for
  German or for tool calls that must parse.
- A trace of routing in order; only counts.
- How much the last-128 replay costs in answers, in numbers. The paper says "negligible".
- Radiance's own speed for it. Its documents name how to serve the model, but no measurement.
- How ISTA-DASLab's file of revision 1214 compares with Unsloth's under one method.
