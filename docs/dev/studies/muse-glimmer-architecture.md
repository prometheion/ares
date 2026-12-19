# The `muse-glimmer` architecture

The specification of the text transformer that `general.architecture = "muse-glimmer"` names
(Meta's Muse Glimmer 1.5 30B), as the GGUF files of the model store it and as the reference in
`ares-model` (`muse_glimmer`) implements it.

## Metadata

The configuration reads these keys strictly; any other key under `muse-glimmer.` is refused.

| Key | Unsloth UD-Q4_K_XL | What it controls |
| --- | ---: | --- |
| `block_count` | 52 | layers; every layer is attention |
| `context_length` | 1048576 | trained context |
| `embedding_length` | 6656 | residual width |
| `feed_forward_length` | 19968 | SwiGLU inner width |
| `attention.head_count` | 32 | query heads |
| `attention.head_count_kv` | 2 | key/value heads, shared by 16 query heads each |
| `attention.key_length`, `attention.value_length` | 128, 128 | head width (equal) |
| `attention.layer_norm_rms_epsilon` | 1e-5 | pre-attention, pre-FFN, final and Q/K RMS norms |
| `attention.sliding_window` | 2048 | cells a sliding-window layer sees |
| `attention.sliding_window_pattern` | `[T, T, T, F] * 13` | which layers are sliding |
| `rope.freq_base` | 500000 | rotary base (only sliding layers rotate) |
| `final_logit_softcapping` | 20 | tanh cap of logits |
| `logit_scale` | 0.19611613 | scale of logits before the cap |

The post-attention and post-FFN norms use epsilon 1e-8, which the GGUF does not store. The
conversion has already added one to the four centered RMSNorm weights, so the weights are used
as stored. The Q norm weight carries `qk_scale_factor` (3.87) and the K norm weight is one;
attention scores are scaled by `1 / sqrt(head_dim)`.

## Tensors and layer graph

- `token_embd.weight` (`[6656, 202048]`), `output.weight` (`[6656, 202048]`, untied) and
  `output_norm.weight`.
- Per layer: `attn_norm.weight`, `post_attention_norm.weight`, `ffn_norm.weight`,
  `post_ffw_norm.weight`, `attn_q.weight` (`[6656, 4096]`), `attn_gate.weight`
  (`[6656, 4096]`, the separate output gate), `attn_k.weight`, `attn_v.weight` (`[6656, 256]`),
  `attn_output.weight` (`[4096, 6656]`), `attn_q_norm.weight`, `attn_k_norm.weight`
  (`[128]`), `ffn_gate.weight`, `ffn_up.weight` (`[6656, 19968]`) and `ffn_down.weight`
  (`[19968, 6656]`).

A row starts from the embedding, through a weightless RMS norm (epsilon 1e-5). Each layer:

```text
h  = rms(x, attn_norm, 1e-5)
q  = rope(rms(attn_q h, q_norm, 1e-5))
k  = rope(rms(attn_k h, k_norm, 1e-5))
g  = sigmoid(attn_gate h)
a  = causal_attention(q, k, v, window if sliding else full, scale 1/sqrt(128))
a  = a * g
m  = attn_output a
m  = rms(m, post_attention_norm, 1e-8)
r  = x + m
f  = silu(ffn_gate rms(r, ffn_norm, 1e-5)) * ffn_up rms(r, ffn_norm, 1e-5)
f  = rms(ffn_down f, post_ffw_norm, 1e-8)
x  = r + f
```

The rotation is llama.cpp's normal RoPE in adjacent pairs `(2p, 2p + 1)` over the 128 values of
a head (the GGUF has Q and K un-permuted for that layout); global layers (every fourth, indices
3, 7, ..., 51) have no RoPE. After the last layer the output norm (1e-5), the untied head,
`logit_scale` and the tanh soft cap produce the logits.

## Tokenizer and template

`tokenizer.ggml.pre = "inkling2"` uses the GPT-4o pre-tokenization with only ASCII letters
split on case (`tekken_words_c` in llama.cpp), numbers in runs of up to three, punctuation with
one leading space and trailing `\r\n/`, and llama.cpp's `ignore_merges`: a pre-tokenized word
that is a token is that token. The chat template writes ATEM turns (`<|start|>role to=...<|message|>`).

## State

Sliding layers need only their newest 2048 cells. The current dense pipeline stores all K/V in
the shared pages and masks sliding layers in the plan (sparse ranges of the newest cells), so
the prefix cache is unchanged; a per-sequence ring for the sliding layers and the vision tower
whose projector type is `muse-glimmer-1.5` are not built yet. DFlash drafter files use the
existing `dflash` architecture with target taps `[2, 14, 26, 38, 50]`; the dense pipeline
applies the model's logit scale and soft cap to the drafter's logits for its selector.
