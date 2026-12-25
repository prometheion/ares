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

`tokenizer.ggml.pre = "inkling2"` uses the GPT-4o pre-tokenization with letters split on
Unicode case (upper is anything but a lowercase letter, lower anything but an uppercase or title
case one, as `o200k_words` of llama.cpp since ggml-org/llama.cpp#35163; the earlier ASCII-only
rule of `tekken_words_c` is gone), numbers in runs of up to three, punctuation with
one leading space and trailing `\r\n/`, and llama.cpp's `ignore_merges`: a pre-tokenized word
that is a token is that token. Files from converters older than the name say `llama4`, with
the same vocabulary and merges, and are read the same way. The chat template writes ATEM turns: assistant replies are named
channels (`<|start|>assistant to=self<|message|>...<|eom|>`, then commentary/user content or one
channel per tool call) and tool calls are `<atem:function_calls>` bodies. The channel framing is
read off the template: `self` goes to reasoning, other recipients to content (where the tool
format reads each call), and the channel control tokens are preserved in generated text so
streaming and non-streaming replies split alike. A tool marker the model writes at the end of a
commentary or answer channel (`...<atem:function_calls><|eom|>`, with no call after it) is not
text of the answer and is dropped there (`ChannelSplitter::dropping`); in the reasoning channel
it stays, and a marker in the middle of an answer is the answer's text. A grammar cannot match
the control tokens, so a channeled template has no rule: `tool_choice: auto` reads the calls
unconstrained, and forced calls and structured output are refused (`docs/dev/architecture/api.md`).

## Reference comparison

On `Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf`, the raw completion prompt
`The capital of France is` is 6 tokens in both Ares and llama.cpp (`075e6c7`, CPU, with
`--no-bos` off): BOS 200000 and the five text tokens. Both chose ` Paris` first, and
llama.cpp's `n_probs: 10` and Ares's `logprobs: 10` gave these first-token top-10 logprobs
(Ares on the two-card CUDA tensor split; llama.cpp on the CPU build):

| Rank | Token | llama.cpp | Ares |
| ---: | --- | ---: | ---: |
| 1 | ` Paris` | -0.466 | -0.497 |
| 2 | ` what` | -3.866 | -3.855 |
| 3 | ` not` | -4.093 | -4.041 |
| 4 | ` ________` | -4.109 | -4.019 |
| 5 | `:` | -4.166 | -4.169 |
| 6 | ` ____` | -4.257 | -4.225 |
| 7 | `...` | -4.272 | -4.206 |
| 8 | ` a` | -4.332 | -4.292 |
| 9 | `:\n` | -4.499 | -4.427 |
| 10 | `?` | -4.603 | |
| 10 | `\n` | | -4.517 |

The shared tokens' logprobs agree within 0.09; the two orders differ only by the close
`not`/` ________` pair, and the tenth tokens are close (`?` -4.603, `\n` -4.517).

## State and placement

The three sliding layers of each group use only their newest 2048 cells and keep K and V in a
per-sequence ring; global layers stay in the shared pages, and the post-attention and post-FFN
norms are applied after a tensor split's merge. The ring, its checkpoints and replay, the prompt
cache's treatment and the sliding-window prompt tiles are described in
[sequence-state.md](../architecture/sequence-state.md#sliding-window-rings),
[prompt-cache.md](../architecture/prompt-cache.md) and
[kernels.md](../architecture/kernels.md). Tensor split works for Muse Glimmer too (DFlash drafts
on one device). The vision tower whose projector type is `muse-glimmer-1.5` is built
(`muse_glimmer::vision`, [images.md](../architecture/images.md#muse-glimmers-projector)).
DFlash drafter files use the existing `dflash` architecture with target taps
`[2, 14, 26, 38, 50]`. The drafter's file names no logit scale and no soft cap, so its selector gets
the head's logits as they are, without the model's
([speculation.md](../architecture/speculation.md#the-dflash-drafter)).
