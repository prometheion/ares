# Qwen4 dense (Qwen4-27B): what is known before the release

A study of 2026-12-07 (first written 2026-12-06 as the design of the agent `qwen4dense`, checked
again today against Hugging Face, transformers and llama.cpp). Qwen4-27B is announced and not
released; everything here that is not marked as a guess comes from the sources named in its row.
How Ares runs the model is in [pipelines.md](../architecture/pipelines.md), "Qwen4 dense".

## The facts

| Fact | Source |
| --- | --- |
| Not released. Hugging Face has `Qwen/Qwen4-35B-A3B` and `Qwen/Qwen4-35B-A3B-FP8`, and Unsloth's GGUF, MLX and BF16 copies of the 35B, all created 2026-12-03; nothing named Qwen4-27B under `Qwen/` or `unsloth/`. Repositories of other users named "Qwen4-27B" from November predate Qwen4 and are not the model | HF API `models?author=Qwen&search=Qwen4`, the same for `unsloth`, 2026-12-07 |
| Alibaba named a "27B" open-weights tier of Qwen4 at the Apsara conference, 2026-09-22, without a shape, a date or a licence | second-hand: posts of yottalabs.ai (2026-11-24) and kie.ai (2026-11-09) |
| transformers has a **dense** `qwen4` model since 2026-12-03 (PR #51678, "Add Qwen4 dense and MoE model support"). Its doc page uses `checkpoint = "Qwen/Qwen4-27B"` and says: "Qwen4 uses Gated DeltaNet and Qwen Sparse Attention with GatedResidual connections and a dense SwiGLU feed-forward network" | `docs/source/en/model_doc/qwen4.md`; `src/transformers/models/qwen4/`, unchanged between the fetches of 2026-12-06 and 2026-12-07 |
| The dense layer is the Qwen4-Exp layer with the feed-forward part replaced: `Qwen4TextDecoderLayer` has `linear_attention` (Gated DeltaNet) or `indexed_attention` (QSA with its indexer) layers, the two stream mixers `attn_hyper_connection` and `mlp_hyper_connection` around the halves, and `mlp = Qwen4TextMLP` (`gate_proj`, `up_proj`, `down_proj`, `down(silu(gate x) * up x)`); the model has the final mixer `hyper_connection_mixer` before the head | `modular_qwen4.py`, `modeling_qwen4.py` (`Qwen4TextDecoderLayer`, `Qwen4TextMLP`, `Qwen4TextGatedResidual`) |
| **No n-gram embedding.** `Qwen4TextConfig` sets `ple_layer_ids`, `ple_embed_dim`, `ple_conv_kernel_size`, `ngram_size`, `heads_per_ngram`, `ngram_vocab_size_base` and `split_ngram_parts` to `AttributeError()`, and the layer deletes its `ple` | `modular_qwen4.py` |
| No expert fields (`num_experts`, `moe_intermediate_size`, `shared_expert_intermediate_size`, ...); `intermediate_size` (default 12 288), which must be positive | `modular_qwen4.py`, `configuration_qwen4.py` `validate_architecture` |
| The checkpoint is expected to carry an MTP block: `_keys_to_ignore_on_load_unexpected = [r"^mtp.*"]` on the pretrained model and the causal LM | `modeling_qwen4.py` |
| The QSA rules of the dense configuration: `indexer_kv_heads` must be 1, `indexer_budget` a multiple of `indexer_compress_ratio`, the rotary width (`head_dim * partial_rotary_factor`) at most `indexer_head_dim`; `hc_count > 1` | `configuration_qwen4.py` `validate_architecture` |
| The output gate of the recurrent layers is `output_gate_type`, `sigmoid` or `silu`, and **defaults to `hidden_act` (`silu`)** when the configuration does not set it. Qwen4-35B-A3B's `config.json` sets `"output_gate_type": "sigmoid"` | `configuration_qwen4.py`, `modeling_qwen4.py` (`Qwen4TextGatedDeltaNet`), the 35B's `config.json` |
| The defaults of the dense configuration (not the 27B's: the configuration test says "skip(gated) Checkpoint not public"): hidden 2048, 40 layers, 16 query heads, 2 KV heads, heads of 256, `intermediate_size` 12 288, `hc_count` 4, `hc_lowrank` 320, indexer 16 heads of 256, budget 2048, ratio 4, vocabulary 248 320 | `configuration_qwen4.py` |
| llama.cpp converts the dense model into the **same GGUF architecture `qwen4exp`**: its converter maps `Qwen4ForCausalLM` and `Qwen4ForConditionalGeneration` (and the `Qwen4Moe*` and `Qwen4Exp*` classes) to `qwen4exp`. It writes `feed_forward_length` from `intermediate_size` (the base converter's rule) and no expert keys | ggml-org/llama.cpp #33626 "model: qwen4" (merged 2026-12-03 as `74e7f44650e2`), `conversion/qwen4exp.py`, `conversion/base.py` |
| Its loader takes the dense feed-forward part when `n_expert == 0`: `blk.N.ffn_gate.weight`, `ffn_up`, `ffn_down` of `n_ff(il)` (`feed_forward_length`, a scalar or one value per block), no router and no shared expert; the graph runs `build_ffn(..., LLM_FFN_SILU, LLM_FFN_PAR)` when the layer has no router | `src/models/qwen4exp.cpp`, `load_block` and `build_layer_ffn` |
| The converter writes no `qwen4exp.ple.*` key when `ple_layer_ids` is missing or empty | `conversion/qwen4exp.py`, `set_gguf_parameters` |
| The MTP block is loaded by the same `load_block` as a layer, so a dense file's block has a dense feed-forward part (`blk.<n_layer>.ffn_{gate,up,down}`) beside `nextn.eh_proj`, `nextn.enorm`, `nextn.hnorm` and its own final mixer `nextn.hc_head_*` | `src/models/qwen4exp.cpp` |
| llama.cpp's recurrent layers of `qwen4exp` always gate with a sigmoid ("the one numerical difference from Qwen3.5's GDN"); the file has no key for the gate | `src/models/qwen4exp.cpp` |
| The tokenizer's pre-tokenizer is `qwen4` (Qwen3.5's with `ignore_merges`), as for the 35B | #33626, `llama-vocab.cpp` |
| llama.cpp knows no 27B size: 40 layers are `35B_A3B`, 48 `A3B`, every other count unknown | `src/models/qwen4exp.cpp` |
| vLLM (snapshot of 2026-11-17) and SGLang have Qwen4-Exp only, always with experts | their model registries in `/var/tmp/ares-survey/src` |

## Guesses, marked as such

- **The shape (guess).** Nothing official. A leak relayed by kie.ai (2026-11-09) gives hidden 5120,
  FFN 14 336, 24 query heads, 4 KV heads, 4 residual streams and MTP; with Qwen3.8-27B's 64 layers
  that is about 25.9 B parameters, not 27 B, so the leak and the name do not fit together. Ares
  plans with **shape H**: Qwen3.8-27B's trunk (64 layers, 5120 wide, FFN 17 408, 24 query and 4 KV
  heads of 256, recurrent 16 key and 48 value heads of 128, every fourth layer attention) with
  Qwen4's parts added (4 streams, rank 320, indexer 16 heads of 256, ratio 4, budget 2048). H has
  28.9 B parameters, 27.7 B of them on the device (the embedding table stays in host memory). A
  true 27 B is about 7 % smaller. Every sum Ares makes from H is a formula of the shape, so the real
  configuration changes only its inputs.
- **The output gate (guess).** Sigmoid, as the 35B's configuration sets it. If the 27B's
  `config.json` leaves `output_gate_type` out, transformers gates with SiLU while llama.cpp's
  converter and graph give sigmoid: the file would then not say which, and Ares would have to take
  the configuration's word over llama.cpp's.
- **The indexer (guess).** The configuration's default is 16 heads of 256; the 35B has 4 heads of
  128. Ares's indexer kernels (CUDA and Vulkan, `IndexerShape::check`) took at most 4 heads of at
  most 128 values until 2026-12-08; since #254 they take keys of up to 256 values and up to 8192
  query values a row (the block scores of a shape past 4 x 128 stage the row's queries in shared
  memory on CUDA and read them from the buffer on Vulkan), so the default runs.
- **No n-gram table (likely).** transformers deletes it; Ares keeps the n-gram block possible for a
  dense file and refuses it by name in the dense pipeline until a dense file has one.
- **The MTP block (likely).** One indexed attention layer with a dense feed-forward part, as the
  35B's block is with experts.
- **The context (guess).** 262 144 (Qwen3.8-27B) or 1 048 576 (Qwen4-35B-A3B); Ares plans for both.
- **The files (guess).** Unsloth will likely publish `unsloth/Qwen4-27B-GGUF` with the MTP block
  inside, as for the 35B. Whether the stream mixers stay Q8_0 in the small quants is unknown
  (Flash-Next's UD-Q4_K_XL keeps them Q8_0, Swift's IQ2_XS BF16).

## What follows for Ares

- A Qwen4-27B file is GGUF architecture `qwen4exp` without `expert_count` and with
  `feed_forward_length` and `blk.N.ffn_{gate,up,down}.weight`; `qwen4exp` stays one architecture
  and the file goes to the dense pipeline because it has no experts, never by its name.
- Ares tests it before the release on made-up files of that form
  (`ares_model::qwen4exp::synthetic`, `Shape::small_dense` and `Shape::dense_35b`): the CPU
  reference against llama.cpp's build of #33626 on the small one, and the device against the
  reference.
- At the release: the configuration against the guesses above (shape, output gate, indexer,
  n-gram table, MTP block), the real file against llama.cpp (KL over 1000 tokens, as
  [qwen4-35b.md](../experiments/qwen4-35b.md) does for the 35B), and the VRAM sums of shape H redone
  with the real shape.
