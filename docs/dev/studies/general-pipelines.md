# The pipelines made general: a new model as a description and a few parts

A study of 2026-12-24 for the roadmap's point "The pipelines made general". It asks three things.
Where does a name of a model, or an assumption about one, decide something in Ares today? What do
six models that may come need that the two pipelines cannot say? What is the smallest design that
says it? How the pipelines work today is in [pipelines.md](../architecture/pipelines.md). This
study is not kept current.

**How it was made.** Nothing was built or run. Ares was read at `17bba22a`.

- **read**: a statement about code, with its file and line. Paths without a project are in Ares.
- **file**: read from the header of a published GGUF or from a model's own configuration.
- **counted**: counted here with a script over source text.
- **estimate**: my own arithmetic or judgement. Nobody has measured it.

There are no new speed numbers in this study. Where it cites a measurement of Ares, it links it.

A second reader checked it against the sources the same day, recounted its numbers and corrected
it.

**Sources.**

| Short name | What | Licence |
| --- | --- | --- |
| llama.cpp | [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) at `2ce91a9`; for NemoChonk the tree at `50283ac`, which has `src/models/nemochonk.cpp` | MIT |
| Caldera | [yassinsolim/caldera](https://github.com/yassinsolim/caldera), release 0.7.3, read from an archive that names no commit | MIT |
| Radiance | [StillDeadcode/radiance](https://codeberg.org/StillDeadcode/radiance), an archive that names no commit; four of its files were compared with `fdf733d` and are the same | Apache-2.0 |

## The answer in short

1. The names are the small part. About a dozen places compare one, and one table replaces them.
2. The dense pipeline is nearly there. It reads a shape table already. Its three builders say in
   code what the table says too, or could say, so they can go.
3. The mixture pipeline is one model's pipeline. It reads `qwen4exp`'s own configuration and
   weights. Every layer has two stream mixers, routed SwiGLU experts of one shape and a shared
   expert behind a scalar gate.
4. None of the six models is dense. The work is in the mixture and in the halves both share.
5. The six models share most of what is missing. Nineteen things serve two models or more. The
   rest is one model's own, and DeepSeek has the largest of those.
6. The design is one description (`Shape` and `Tensors`), read by both pipelines, and one table of
   architectures whose rows are plain functions from a file to a description.
7. The first five steps are worth merging without a new model. The later ones add parts, and a part
   is built when the first model that needs it is, not before.

## 1. Where a name decides today

All **read**. Tests, examples and comments are left out.

### In the server

| Place | What the name decides |
| --- | --- |
| `crates/server/src/load/mod.rs:102-118` | The table `MODEL_ARCHITECTURES`: name, whether dense, the load. This is the seed of the one table |
| `crates/server/src/load/mod.rs:607-634` | `outlook::dense` compares names again and picks the builder. What is not `muse-glimmer` or a dense `qwen4exp` is taken for `qwen35` |
| `crates/server/src/load/mod.rs:655-692` | `outlook::check`: a third match over the same names |
| `crates/server/src/load/mod.rs:801-848` | Three load functions that differ in a type parameter and a constant |
| `crates/server/src/load/mod.rs:907`, `:932` | The n-gram table's check and `dense_qwen4` ask for `qwen4exp` by name |
| `crates/server/src/load/dense.rs:60-110` | `Kind`, one constant per architecture: its title, its MTP files, whether DFlash runs, whether it reads images |
| `crates/server/src/load/drafters.rs:340` | `dense` means `qwen35` here: only its MTP block has no place under a layer split |
| `crates/server/src/load/drafters.rs:392`, `:395` | The refusals of an MTP block and of DFlash for a mixture are texts of `load/qwen4exp.rs` |
| `crates/server/src/load/qwen4exp.rs` | The mixture's load is named for one architecture and refuses any other (`mixture_config`, `:118`) |
| `crates/server/src/selfcheck/found.rs:96-110` | A model's role from its architecture, its **number of layers and its width** |
| `crates/server/src/selfcheck/mod.rs:353`, `:920`, `:933`, `:958` | What the self-check runs with each role |
| `crates/server/src/options.rs:422`, `:504`, `:517`, `:536`, `:662`, `:711`, `:733`, `:760`, `:1260` | Help texts that name models where they mean a property |

### In the model crate

| Place | What the name decides |
| --- | --- |
| `crates/model/src/drafters.rs:170-196` | Which tensors are the MTP block, and the metadata of the file written from it |
| `crates/model/src/lora.rs:380` | Whether a tensor belongs to an MTP block. For another architecture the answer is always no, so an adapter on its block would be taken for the model's |
| `crates/model/src/dense/arch.rs:36-157` | `DenseArchitecture`: `NAME`, `MTP_LABEL`, `TENSOR_SPLIT`, `TENSOR_SPLIT_BY_DEFAULT`, `DRAFT_TREES`, eight hooks |
| `crates/model/src/mixture/runtime.rs:909`, `crates/model/src/mixture/usage.rs:396` | The fingerprint of the cached state and of the usage profile start with `qwen4exp` |
| `crates/model/src/mixture/part.rs:815` and twelve more names of memory | The memory's names say `qwen4exp`. Harmless, but wrong for a second mixture |
| `crates/model/src/vision/mod.rs:47-61`, `:67`, `:102` | The projector by `clip.projector_type`. This is a dispatch by the file's own key, and right |
| `crates/model/src/dflash/config.rs:58-83` | Variants of DFlash drafters refused by name, DSpark among them |

### In the tokenizer and the chat

| Place | What decides |
| --- | --- |
| `crates/tokenizer/src/vocab.rs:251` | Only `tokenizer.ggml.model` = `gpt2` |
| `crates/tokenizer/src/vocab.rs:256-260` | Three pre-tokenizers by name: `qwen35`, `qwen4`, `inkling2` |
| `crates/tokenizer/src/tokenizer.rs:250-309`, `crates/tokenizer/src/vocab.rs:371-376` | Four matches over them |
| `crates/tokenizer/src/vocab.rs:406-417` | The ends of a turn by text: `<\|im_end\|>`, `<\|endoftext\|>` |
| `crates/tokenizer/src/chat.rs:242` | A template with `<\|channel\|>` is taken for gpt-oss's |
| `crates/tokenizer/src/jinja.rs:31-65` | The filters, tests, methods and functions a template may use |
| `crates/tokenizer/src/reasoning.rs`, `channels.rs`, `tools.rs` | Nothing by name. They render probe messages and read the form off the text. This is the right way and stays |

### Where a name is data, and right

- The hub's table (`crates/hub/src/table/sources.rs`) names models, because a user does.
- `Named::is_of` (`crates/hub/src/table.rs:249`) knows a model by the digests of its norms.
- `AttentionKind::of` (`crates/server/src/plan.rs:500`) asks a key of whatever architecture the
  file has. It asks the key where it should ask the description, but it names nobody.

## 2. What the pipelines assume without a name

All **read**.

### Both pipelines

| Assumption | Where |
| --- | --- |
| All attention layers have one number of heads, one head size and one rotary embedding | `dense::Shape::attention`, `crates/model/src/dense/shape.rs:177`; `qwen4exp::Config::attention` |
| All recurrent layers have one shape. Key and value heads are 128 wide | `shape.rs:179`; `crates/cuda/src/layers.rs:504`, `crates/vulkan/src/layers.rs:521` |
| Attention always has an output gate and norms of Q and K | `crates/model/src/pipeline/halves.rs:271`, `:338`; `crates/cuda/kernels/layer_norm.cuh:217-245` |
| Heads are 128 or 256 wide | `crates/cuda/src/attention.rs:542`, `:598`; `crates/vulkan/src/attention.rs:219`; preparation up to 256: `crates/cuda/src/layers.rs:1060` |
| An attention without a gate matrix of its own has the gate in Q's matrix. "No gate" cannot be said: `None` already means "in Q" | `crates/model/src/dense/tensors.rs:125-130`; `crates/model/src/pipeline/halves.rs:271` |
| K and V of a head have one width | `CacheGeometry::head_dim`, `crates/cuda/src/attention.rs:225-268` |
| The scale is `1 / sqrt(head size)` | `crates/model/src/dense/part/ops.rs:294` |
| The rotated values are the first of a head, and the frequencies follow from their number | `crates/cuda/kernels/layer_norm.cuh:251-270`; `crates/model/src/dense/shape.rs:20-37` |
| An indexer scores blocks of more than one cell, by the mean of their keys, one compress ratio for all layers | `crates/model/src/qwen4exp/config.rs:399-440`; `crates/cuda/kernels/q4_indexer.cuh:92`. The kernels' own check already takes blocks of one cell (`crates/cuda/src/q4.rs:269`) |
| A feed-forward part and a shared expert are SwiGLU | `crates/model/src/dense/halves.rs:202-230`; CUDA: `crates/cuda/kernels/layer_norm.cuh:341`, `layer_act_f16.cuh:218-219`, `lora.cu:74`; Vulkan: `crates/vulkan/shaders/layer_common.glsl:98-100`, `silu_mul_f32.comp:23` |

The attention kernels themselves already take no gate (`crates/cuda/src/attention.rs:513`,
`crates/vulkan/src/attention.rs:427`). Only the halves insist on one.

### The mixture alone

| Assumption | Where |
| --- | --- |
| The configuration and the weights are `qwen4exp`'s. `Config` stands 113 times and `Weights` 56 times in `crates/model/src/mixture/` (**counted**) | `crates/model/src/mixture/part.rs:110-112` and 18 more files |
| Every layer has experts. A dense layer panics | `crates/model/src/qwen4exp/weights.rs:301-305`; `crates/model/src/mixture/feed.rs:213` |
| Every layer has two stream mixers of the low-rank kind | `crates/model/src/mixture/part.rs:3079`; at least two streams: `crates/model/src/qwen4exp/config.rs:350-357` |
| All layers have the same number of experts, of one inner width, read at the model's width | `crates/model/src/mixture/feed.rs:179-186`; `crates/runtime/src/expert_store/mod.rs:972` |
| The store's layers are the model's layers, one for one | `crates/model/src/mixture/feed.rs:172-173`; layer 0 must have experts: `crates/runtime/src/expert_store/mod.rs:963` |
| An expert is three matrices | `crates/model/src/mixture/feed.rs:50`; `crates/runtime/src/expert_store/mod.rs:972`; the gate's address publishes an expert: `crates/cuda/src/experts.rs:205-208` |
| An expert computes `down(silu(gate x) * up x)` | CUDA: `crates/cuda/kernels/expert_ffn.cuh:270`, `:410`, `:442`, `expertrows_gate_up.cuh:220-221`. Vulkan: `expert_ffn.glsl:216`, `expert_rows_core.glsl:257`. CPU: `crates/runtime/src/expert_store/cpu/kernels.rs:1107`, `:1283`, `:1348` |
| The width the experts read is a multiple of 128 in steps of more than 8 rows on CUDA (64 on Vulkan) | `crates/cuda/src/experts.rs:1500`, `:1686`; `crates/vulkan/src/expert_rows.rs:64`; asked of every layer: `crates/model/src/mixture/part/wide.rs:190` |
| The router is a softmax, renormalised over the picks, without a bias or a scale | `crates/cuda/kernels/expert_router.cuh:5-7`, `:157`, `:421`, `:515` |
| The router and the experts read one input, the one the shared expert reads | `crates/model/src/mixture/part.rs:3308-3420` |
| There is a shared expert, SwiGLU, behind a scalar gate, and the experts add onto its output | `crates/model/src/mixture/load.rs:93-99`; `part.rs:3405-3410` |
| No sliding windows. The dense pipeline has them, in the pages and in rings | `crates/model/src/dense/shape.rs:183`, `:278`; nothing of it in `mixture/` |
| One n-gram table, read by one layer | `crates/model/src/qwen4exp/config.rs:624-632` |

So the sentence in [pipelines.md](../architecture/pipelines.md) that a third mixture "must need
only a builder" is the goal, not the state. There is no builder to write for the mixture today.

## 3. The six models

From the models' own configurations: [DeepSeek-V4.1-Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/main/config.json),
[NemoChonk (`params.json`)](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/main/params.json),
[Gemma 4 26B-A4B](https://huggingface.co/google/gemma-4-26B-A4B-it/blob/main/config.json),
[GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash/blob/main/config.json),
[GPT-OSS 120B](https://huggingface.co/openai/gpt-oss-120b/blob/main/config.json),
[Hy4-Flash](https://huggingface.co/tencent/Hy4-Flash/blob/main/config.json). NemoChonk was also
read from the header of a UD-Q4_K_XL GGUF. All are mixtures.

| | DeepSeek-V4.1-Flash | Mistral 5 Nano | Gemma 4 26B-A4B | GLM-5.3-Flash | GPT-OSS 120B | Hy4-Flash |
| --- | --- | --- | --- | --- | --- | --- |
| GGUF architecture | `deepseek41` | `nemochonk` | `gemma4` | `glm5-next` | `gpt-oss` | `hy_v4_flash` |
| Width, layers | 5120, 40 | 3072, 40 | 2816, 30 | 4096, 45 | 2880, 36 | 3072, 42 |
| Token mixers | attention | 32 delta product, 8 attention | attention, 25 windowed, 5 full | 34 delta (KDA), 11 attention | attention, 18 windowed, 18 full | attention, 30 windowed, 12 sparse |
| Q heads x size, K/V heads | 64 x 512, 1 | 16 x 256, 1 | 16 x 256, 8; full layers 16 x 512, 2 | 64 x 256, 1 latent of 512 | 64 x 64, 8 | 32 (windowed 64) x 256, 1 latent of 512 |
| Rotation | last 64 values | none | whole head; full layers a quarter of the pairs, at the whole head's frequencies | none | whole head, YaRN | last 64 values |
| Window | 128 | none | 1024 | none | 128 | 512 |
| Sparse selection | 512 of the compressed rows | 2048 cells, scored one by one | none | 2048 cells in pools of 4 | none | 2048 cells in pools of 4 |
| Residual | 4 streams, linear, Sinkhorn | 3 streams, fixed weights | one | 4 streams, linear, Sinkhorn | one | 4 streams, linear, no mix |
| Layers without experts | none | 4 dense, 8 with no feed-forward part | none | first 3 dense | none | first 1 dense |
| Experts, picked, inner width | 384, 6, 2304 | 512, 10, 4096 | 128, 8, 704 | 288, 8, 2048 | 128, 4, 2880 | 512, 16, 1536 |
| Expert's input | 5120 | latent 768 | 2816 | 4096 | 2880 | latent 1536 |
| Expert's arithmetic | SwiGLU, clamped at 10, the shared expert too | squared ReLU, tanh clamp 16, no gate, the shared expert too | GELU gate, the dense part too | SwiGLU, clamped at 10, the shared expert too | SwiGLU of its own, clamped at 7, biases | SwiGLU, clamped at 10; the shared expert is not clamped |
| Router | sqrt of softplus, bias for the choice, scale 1.5 | sigmoid, bias for the choice, scale 3.16 | softmax, a scale per expert | sigmoid, bias, scale 2.5 | softmax, a bias on the logits | sigmoid, bias, scale 3.998 |
| Beside the experts | shared, no scalar gate | shared, no scalar gate | a dense part of 2112 | shared, no scalar gate | nothing | shared, no scalar gate |
| N-gram tables | layers 1 and 14 | none | none | none | none | layers 2, 12, 22, 32 |
| Drafter | DSpark | MTP block | separate | MTP block | none | a drafter of its own |

The code the table was checked against:

- DeepSeek: llama.cpp `src/models/deepseek41.cpp:23-81`, `:131-230`, `:1163-1226`.
- NemoChonk: llama.cpp (`50283ac`) `src/models/nemochonk.cpp:5-95`, `:236-290`, `:313-345`,
  `:379-428`.
- Gemma: llama.cpp `src/models/gemma4.cpp:12`, `:120-140`, `:320-345`, `:362-420`; Radiance
  `arch/gemma4/gemma4.cpp:8-60`.
- The clamps: `src/llama-graph.cpp:2236-2256` (shared), `:2655-2676` (experts);
  `hy-v4-flash.cpp:58`.
- GLM: llama.cpp `src/models/glm5-next.cpp:30-50`, `:790-870`, `:873-1008`, `:1015-1075`.
- GPT-OSS: llama.cpp `src/models/openai-moe.cpp:38-56`, `:84-135`; Radiance
  `arch/gptoss/gptoss.cpp:1-15`.
- Hy4: llama.cpp `src/models/hy-v4-flash.cpp:43-140`, `:250-330`, `:813-985`.

### What each needs that the pipelines cannot say

What is new for a model beyond the parts it shares with another is in **bold**.

- **DeepSeek-V4.1-Flash.** One stored vector that is both K and V. A low-rank Q. No gate, no norms
  of the heads. Attention sinks. A window in every layer. Lightning scores. Linear
  hyper-connections. A clamped SwiGLU. A router with a bias for the choice. Two n-gram tables with a
  token map. **The router's score. K and V compressed (two to one up to layer 19) and shared by
  later layers. Candidate blocks chosen by layer 20 for the layers after it. An output projection in
  8 groups, with the rotation undone in front of it. A read of the streams that uses the weights of
  the half before** (`deepseek41.cpp:1163-1185`). **A sum of the picks' scores that may be smaller
  than the floor of Ares's router** (`llama-graph.cpp:2556-2558`; `expert_router.cuh:157`). Behind
  layer 20 no layer writes compressed rows, so a prompt's rows older than the window need not go
  through the last 19 layers. llama.cpp skips them (`deepseek41.cpp:966-985`, `:1050`).
- **Mistral 5 Nano.** Attention with one K/V head, without gate, norms or rotation. Layers with
  a dense part, with experts or with neither. A latent input of the experts, with a norm and a
  projection behind their sum. A router with a sigmoid and a bias. Lightning scores. **Streams
  with fixed weights. The delta product: three updates a token, value heads of 64, the gate in
  front of the norm. Experts without a gate matrix. Scores of single cells. Router and experts
  read the streams as they were before the token mixer** (`nemochonk.cpp:254-255`).
- **Gemma 4 26B-A4B.** One residual stream. Windows in the mixture. No gate. A shape per layer: head
  size, K/V heads and rotation. Post-norms. A tied head, a soft cap of the logits (both are there).
  **In the full layers V comes from K's matrix (`gemma4.cpp:322-325`), and the rotation turns pairs
  `(j, j + 256)` for `j` below 64 at `base^(-2j / 512)`, which is not a rotation of the first 128
  values (Radiance, `arch/gemma4/gemma4.cpp:34-44`). GELU. A scale of the embedding and of each
  layer. A scale of 1 in the attention, and a norm of V without weight. Norms of their own for the
  experts, the router, and behind each arm. A second kind of vocabulary.**
- **GLM-5.3-Flash.** The latent as K and V, a matrix per head that takes Q to the latent's width
  (`glm5-next.cpp`, `wk_b`; Hy4 has it too), and a low-rank Q. Lightning scores over pools. Linear
  hyper-connections with Sinkhorn. Dense layers in front. Clamped SwiGLU, sigmoid router. **The
  KDA delta rule: a decay per value of a key head instead of per head, bounded by a sigmoid, and
  low-rank projections for decay and gate. A softmax-gated pooling of keys.**
- **GPT-OSS 120B.** One residual stream, windows in the mixture, sinks, no gate, no Q/K norm,
  no shared expert. **Heads of 64. Biases on Q, K, V, O, the router and the experts. Its own form
  of SwiGLU. A width of 2880, which is no multiple of 128: CUDA's many-row expert kernels refuse
  it, so it could read no prompt in wide steps.**
- **Hy4-Flash.** The latent as K and V, a low-rank Q, sinks, windows, lightning scores over gated
  pools, linear hyper-connections, a latent input of the experts, post-norms, clamped SwiGLU,
  sigmoid router, n-gram tables, a dense layer in front. **A number of heads per layer. K wider
  than V, 576 against 512.** Nearly all of it is shared with DeepSeek, GLM or NemoChonk.

### The missing parts, by how many need them

| Part | Needed by | Models |
| --- | --- | --- |
| Attention without the output gate | DeepSeek, Mistral, Gemma, GLM, GPT-OSS | 5 |
| Attention without norms of Q and K | all but Gemma | 5 |
| A router with a bias for the choice, another score and a scale | DeepSeek, Mistral, GLM, Hy4 | 4 |
| A shared expert without scalar gate | DeepSeek, Mistral, GLM, Hy4; Gemma's dense part is the same thing | 5 |
| Sliding windows in the mixture | DeepSeek, Gemma, GPT-OSS, Hy4 | 4 |
| Lightning scores of the indexer | DeepSeek, Mistral, GLM, Hy4 | 4 |
| Attention heads wider than 256 (512, and 576 for Hy4's K) | DeepSeek, Gemma's full layers, GLM, Hy4 | 4 |
| A clamped or other activation of the experts | all six, in four forms | 6 |
| The same activation in the shared expert or the dense part | DeepSeek, Mistral, Gemma, GLM | 4 |
| Linear hyper-connections | DeepSeek, GLM, Hy4 | 3 |
| One stored vector as K and V, with a low-rank Q | DeepSeek, GLM, Hy4 | 3 |
| Attention sinks | DeepSeek, GPT-OSS, Hy4 | 3 |
| Layers without experts in the mixture | Mistral, GLM, Hy4 | 3 |
| A latent input of the experts | Mistral, Hy4 | 2 |
| One residual stream in the mixture | Gemma, GPT-OSS | 2 |
| Several n-gram layers with a token map | DeepSeek, Hy4 | 2 |
| Post-norms in the mixture | Gemma, Hy4 | 2 |
| A shape of the attention per layer (heads, head size, rotation) | Gemma, Hy4 | 2 |
| Pools of keys with a softmax gate. The two differ: GLM gates from the hidden state, Hy4 projects the normed key, then norms and rotates the pool | GLM, Hy4 | 2 |

Four things look harder than they are (**estimate**, from the formulas; each needs a check
against the reference):

- **GPT-OSS's router.** It takes the softmax over the picked logits alone. That is the same as
  Ares's softmax renormalised over the picks. Caldera says so of its own router
  (`include/basalt/kernels/router.hpp:14-15`). Only the bias on the logits is missing.
- **Gemma's router.** It reads the residual through a norm of its own. The norm's divisor is the
  one of the experts' norm; only the weight and a constant `1 / sqrt(2816)` differ
  (`gemma4.cpp:393-395`). The ratio of the two weights times that constant can be multiplied into
  the router's F32 matrix at load, where no weight of the experts' norm is zero. Then the router
  reads what the experts read.
- **A rotation of the last values.** Q and K can be stored in another order. The product does not
  change. Hy4's own code in llama.cpp uses this (`hy-v4-flash.cpp:18-19`). Where one vector is
  both K and V, the output's order changes with it, and the output matrix must follow.
- **Gemma's quarter rotation.** With the values `0..64` and `256..320` of a head stored first, it
  is a rotation of the first 128 values with the base `10^6 ^ (128 / 512)`. Then the kernels of
  today compute it.

### Where their K and V go

What the cells of a whole context take, at 8 bits a value and without the formats' small extras
(**estimate**, from the shapes above; windows and unfinished pools left out):

| Model | Values a token | Context | K, V and index keys | Index keys as Ares keeps them |
| --- | --- | --- | --- | --- |
| DeepSeek | 1 600 (four source layers) | 1 048 576 | 1.6 GiB | 0.6 GiB |
| Mistral 5 Nano | 5 120 | 1 048 576 | 5.0 GiB | 2.0 GiB |
| Gemma 4 26B-A4B | 10 240 (five full layers) | 262 144 | 2.5 GiB | none |
| GLM-5.3-Flash | 5 984 | 1 048 576 | 5.8 GiB | 0.7 GiB |
| GPT-OSS 120B | 18 432 (18 full layers) | 131 072 | 2.3 GiB | none |
| Hy4-Flash | 7 296 | 1 048 576 | 7.1 GiB | 0.8 GiB |

The mixture keeps the index keys of every page in VRAM, in f16
(`crates/model/src/mixture/part.rs:260`, `crates/server/src/plan.rs:491`). The last column counts
them so.

Three things follow. The rule "sparse attention keeps K and V in RAM" serves Mistral, GLM and Hy4
as it is. Gemma and GPT-OSS have layers that read every cell, so those layers' pages stay in VRAM
and compete with the experts. The rule must therefore be asked per layer, not per model. And
Mistral, whose cells are scored one by one, pays 2 GiB of VRAM for the keys of its whole context.
Its own configuration keeps them in 8 bits (`fp8_indexer`), so a third key format is worth trying
with that model.

## 4. What the other engines show

**Counted** over their sources, tests and benches left out as far as their file names say so.

| Engine | How a model is written | What it costs |
| --- | --- | --- |
| llama.cpp | A function per architecture over shared operations | GPT-OSS 161 lines, Gemma 4 692, DeepSeek-V4.1 1 247 on top of V4's 1 476 |
| Radiance | A plugin per architecture over shared blocks, each with a table of settings | GPT-OSS 387 lines, GLM 2 130, Gemma 4 2 611, DeepSeek 4 093, NemoChonk 5 668, Hy4 6 886, over 23 944 shared lines in `arch/common/` |
| Caldera | A folder per model with its own session, prompt path and kernels. Only the tiers, the cache and some kernels are shared | Gemma 4 6 385 lines, GLM 6 888, Mistral 5 9 640, Hy4 11 743, DeepSeek 18 042. The one model on its shared dense stack takes 1 130 |

Radiance's `MoeQ::Config` (`rad_block_moe_q.h:135-380`) is close to the experts' part of the design
below: the score of the router, its bias, its scale, the clamp, experts without a gate, a router
that reads another width. Five of the six models use it (`arch/gptoss`, `arch/deepseek41`,
`arch/glm5next`, `arch/hyv4flash/hyv4flash_moe.h`, `arch/mistrallarge5/rad_block_latent_moe.h`);
Gemma's plugin does not. That is evidence that a table of settings carries the experts of these
models. It is no evidence for the rest of a layer: attention, streams and recurrent parts are
where the plugins' own thousands of lines are. It also shows the danger: the table has grown to
about 250 lines, because settings of kernels and of models stand in it together.

Caldera's rule is worth taking: shared code never names a model, and a script checks it
(its `docs/architecture/adding-a-model.md`, first lines).

## 5. The design

### Two rules

1. **An architecture is a function from a file to a description.** It has no code in a step. The
   pipelines read the description and nothing else.
2. **A field says only what a tensor cannot say.** Whether attention has norms, a gate, biases or
   sinks is seen from `Tensors`, where the role is an `Option`. There is no second flag that can
   disagree. The shape holds sizes, kinds and constants. The gate needs more than an `Option`: it
   is in Q's matrix, a matrix of its own, or not there, and `None` means the first of these today.
   So it becomes an enum of three.

A model that does not fit gets a new kind in the description and a part in the pipeline. It never
gets a hook. That is already the rule in `crates/model/src/dense/arch.rs:23-26`; the hooks beside
it are what broke it.

### The description

`dense::Shape` and `dense::Tensors` move to `crates/model/src/pipeline/` and serve both pipelines.
The fields that change or are new:

| Field | Values | Needed by |
| --- | --- | --- |
| `embedding` | norm (there), a scale | Gemma |
| `residual` | `Plain`; `LowRank { streams, rank }` (Qwen4's); `Linear { streams, comb, magnitude, head, read }`, where `read` says whether a half reads by its own weights or by those of the half before (DeepSeek); `Fixed { streams }` | all six: `Plain` two, `Linear` three, `Fixed` one |
| `layers[i].mixer` | `Delta(Delta)` or `Attention(Attention)`, **each layer with its own shape** | Gemma, Hy4 |
| `layers[i].ffn` | `None`, `Dense(Dense)`, `Experts(Experts)` | Mistral, GLM, Hy4 |
| `Attention` | heads, K/V heads, sizes of K and of V, `scale`, `rope: Option`, `window: Option`, `indexer: Option`, `store` | all |
| `Attention::store` | `Own` (K and V), `Latent` (one vector is both), `Shared { source, ratio }` | GLM and Hy4; DeepSeek |
| `Indexer` | block of 1 or more cells, pooling `Mean` or `Gated`, score `Qsa` or `Lightning`, `candidates: Option` | Mistral, GLM, Hy4; DeepSeek the last |
| `Delta` | key and value size, updates a token, decay per head or per value and its bound, the gate's function and its place | Mistral, GLM |
| `Dense`, `Experts` | inner width, `activation`, `clamp` | all |
| `Experts` | count, picks, the width they read, `router`, `reads: Half` or `BeforeMixer` | all |
| `Router` | score `Softmax`, `Sigmoid` or `SqrtSoftplus`, scale, floor of the sum | all; the floor DeepSeek |
| `lookup` | the n-gram table, its layers, its hash constants, its token map | DeepSeek, Hy4 |
| `logits` | scale, soft cap (there) | Gemma |

New roles in `Tensors`, all optional: biases of Q, K, V, O; sinks; a low-rank Q (down, norm, up);
the per-head matrices in front of a latent K (applied to Q) and behind a latent V; V's matrix,
which Gemma's full layers do not have; the router's two biases and a scale per expert; the latent
projections of the experts and the norm of their sum; the biases of the experts; a missing gate
matrix.

What follows from the shape and is asked of it, not declared:

- **The pipeline.** Any layer with `Experts` makes a mixture. `is_dense` and `dense_qwen4` go.
- **Draft trees.** None with a window. This replaces `DRAFT_TREES`.
- **The longest draft tree.** The indexer's dense limit. This replaces `attention_tree_rows`.
- **The tensor split.** By default for a plain residual only. This replaces two constants.
- **Where K and V lie.** Per layer. With an indexer a row reads a bounded number of cells, so the
  pages may lie in RAM. With a window the layer keeps a ring in VRAM, where its formats have no tile
  means (`shape.rs:278`; q7 to q4 keep the whole context today, #496). Any other layer reads all its
  cells and keeps its pages in VRAM. This replaces the look at a key in `plan.rs:500`.
- **Every device on every layer.** Only with `LowRank` mixers that run fused, as
  `mixture/part.rs:971-985` already asks. Every other model splits by layers until its merges are
  written. That is a limit and not a gain. Our own measurements disagree by model: on two cards the
  split by layers decodes Qwen4-35B-A3B 12 to 26 % faster, but Flash-Next in 28.2 to 31.3 ms a step
  against 22.7 to 22.9 ms with both cards on every layer
  ([two-cards.md](../experiments/two-cards.md)), and a made-up dense Qwen4 decodes 18 % faster under
  the tensor split and reads prompts 1.4 to 1.5 times slower
  ([pipelines.md](../experiments/pipelines.md)). A mixture that is short of VRAM, as DeepSeek will
  be, is nearer to Flash-Next. So the choice stays open per model.

What a pipeline cannot run yet is refused in one function that goes through the fields and names
the field. It replaces the refusals in `Kind`, `check_split` and `mixture_only`.

### The table of architectures

In `crates/model/src/architectures.rs`, in place of the server's:

```rust
pub struct Architecture {
    /// `general.architecture`.
    pub name: &'static str,
    /// Its draft block in a file of the block alone, where it has one.
    pub block: Option<Block>,
    /// Reads the keys strictly and gives the shape.
    pub shape: fn(&Gguf) -> Result<Shape, Error>,
    /// The tensors by role, checked against the shape.
    pub tensors: for<'g> fn(&'g Gguf, &Shape) -> Result<Tensors<'g>, Error>,
}

pub struct Block {
    /// The architecture its files name, beside the model's own.
    pub name: &'static str,
    /// Which tensors of a file are the block, and the metadata of a file written of it.
    pub form: fn(&Gguf) -> Option<BlockForm>,
    /// The block of such a file, for a model of this shape.
    pub tensors: for<'g> fn(&'g Gguf, &Shape) -> Result<DraftBlock<'g>, Error>,
}
```

The block needs functions of its own. A file of the block alone has no model to describe, so
`Architecture::tensors` cannot read it: that is `DenseArchitecture::mtp_file` today, and
`qwen4exp` has two forms of such files (`crates/model/src/drafters.rs:181-195`).

The functions are called at load. A step makes no call through them. That keeps the rule of
`dense/arch.rs:4-6` without a type parameter: `Dense<A>`, `Part<B, A>`, `Estimate<A>`,
`Harness<B, A>` and `Session<A>` lose their `A`, and the dense pipeline is compiled once per backend
instead of once per backend and architecture.

Who asks it: the server's load, its check, its outlook and `--help-json`; `drafters.rs`; `lora.rs`;
the self-check. The hub's table keeps its own names; a test checks that each is in this table. The
self-check knows its models by the hub's digests (`Named::is_of`), not by counting layers. This
changes what it finds: a finetune that trained its norms is no longer taken for the model
(`crates/hub/src/table.rs:246-248`), and a drafter's file still has to be known by its `Block`.

**Names of tensors.** llama.cpp gives most roles one name in every architecture (`attn_q`,
`ffn_gate_exps`, `attn_sinks`). So one reader can fill `Tensors` from the shape, and an architecture
lists its exceptions. There are some. The experts' latent projection is `ffn_latent_down` in
NemoChonk and `ffn_routed_down` in Hy4. The vector that is both K and V comes from `attn_kv` in
DeepSeek and from `attn_kv_a_mqa` in GLM and Hy4. And GPT-OSS's `post_attention_norm` is the norm in
front of its experts and not one behind its attention (`openai-moe.cpp:113-117`): read by its name
it would be applied in the wrong place. Ares has three readers today: `qwen35/weights.rs` (394 lines),
`qwen4exp/weights.rs` (1 085, with its MTP forms) and `muse_glimmer/weights.rs` (149). Whether the
older two fold into one reader without special cases was not tried.

### Which parts exist, and where the missing ones can come from

| Part | In Ares | To port from |
| --- | --- | --- |
| Attention over pages, windows, rings, far pages | `blocks/kv.rs`, `blocks/far.rs`; one plan per number of heads and window (`kv.rs:192`), to become per geometry | |
| Heads of 64 and 512, and K of 576 | missing; the kernels are templates of the size, but the preparation has a fixed buffer of 256 values a head (`layer_norm.cuh:215`) | |
| Sinks | missing | llama.cpp `ggml/src/ggml-cuda/fattn-vec.cuh`, `fattn-tile.cuh` |
| Lightning scores | missing; QSA's are there (`blocks/indexer.rs`) | llama.cpp `ggml/src/ggml-cuda/lightning-indexer.cu` |
| Gated pools, two kinds | missing | Caldera `src/models/glm5next/kernels/kpool.cu` |
| Compressed shared K and V, candidates, grouped output | missing | Caldera `src/models/deepseek41/kernels/attn_index.cu`, `attn_mqa.cu`, `attn_out_grouped.cu` |
| Low-rank stream mixer | `blocks/mixer.rs` | |
| Linear hyper-connections | missing | llama.cpp `ggml/src/ggml-cuda/dsv4-hc.cu`; Caldera `include/basalt/kernels/mhc.hpp` |
| Fixed streams | missing; one small kernel | Caldera `src/models/mistral5/kernels/ops.cu` |
| Delta rule, one update | `pipeline/halves.rs`, `blocks/recurrent.rs` | |
| Delta product; KDA | missing | Caldera `src/models/mistral5/kernels/ops.cu`; `src/models/glm5next/kernels/kda.cu` |
| Router scores, bias, scale | softmax only | Caldera `include/basalt/kernels/router.hpp` |
| Activations of the experts and of the parts beside them | SwiGLU only: ten lines of five kernel families for the experts, and five more places for the dense product (section 2) | Caldera `include/basalt/kernels/cpu/swiglu.hpp` for the forms |
| Expert tiers, feed, misses on the CPU, profile, passes, lent VRAM | there, and free of the model but for the shape | |
| N-gram table and its row cache | there for one layer | Caldera `src/models/deepseek41/kernels/engram.cu` |
| MTP driver | `blocks/mtp.rs`; two forms of block (`dense/tensors.rs:199`) | |
| DSpark, Hy4's drafter | missing, refused by name | later, each as a kind of drafter |
| Image towers | two kinds (`crates/model/src/vision/mod.rs:67`) | one per model, behind the same enum; not looked at here |

The port rules of [`AGENTS.md`](../../../AGENTS.md) hold: the port is a commit of its own, with its
credit.

**The experts' part.** The activation is an argument of the kernels, not a template. So the number
of kernels does not grow with the forms times the weight types. The activation stands behind the
weight products, where a branch that is the same for all lanes should cost nothing. That is an
**estimate**; an A B A B on the SwiGLU path decides. Experts without a gate keep three ranges with
an empty first one, so the store's geometry stays. The address that publishes an expert must then be
`up`'s, not the gate's.

### Tokenizers and templates

**Pre-tokenizers.** Five of the six use the byte-level vocabulary Ares has. Their rules in
llama.cpp (`src/llama-vocab.cpp`, the regular expressions by pre-tokenizer) are made of a few
pieces:

| Name | Letters | Digits | Other | Whole words first |
| --- | --- | --- | --- | --- |
| `qwen35`, `qwen4` (there) | with marks | one by one | contractions first | `qwen4` |
| `inkling2` (there), `gpt-4o` (GPT-OSS) | split on case | 1 to 3 | contractions behind the word; punctuation takes `/` behind it | `inkling2` only |
| `tekken-num3` (Mistral; in llama.cpp only at `50283ac`) | split on case | groups of three from the right | no contractions; punctuation takes `/` behind it | yes |
| `glm5` (GLM) | plain | 1 to 3 | contractions first | yes |
| `joyai-llm` (DeepSeek), `hy_v4` (Hy4): the same rules | with marks | 1 to 3, cut first | runs of Han and kana cut first; no contractions; a mark of ASCII with the letters behind it is one word | no |

So `Pre` becomes a small record of rules (letters, digits, contractions, cuts, whole words), and a
table gives the record for a name. The four matches become one call. GPT-OSS needs one row and no
code. The rules of DeepSeek and Hy4 tell punctuation and symbols from everything else, and Ares's
character table has no such classes (`crates/tokenizer/src/unicode_table.rs:11-20`): it grows by
two. Gemma is the exception: `tokenizer.ggml.model` is `gemma4`, its tokens are UTF-8 text with
`▁` for the space (`llama-vocab.cpp:561`, `:2437`). It is still merged by pairs, but a word is a
whole line, so the merging must not slow down with the square of a word's length. That is a second
kind of vocabulary and is only worth building for Gemma.

**The ends of a turn** belong in the same table. Ares ends at the tokens the file names and at two
texts (`vocab.rs:416`). GPT-OSS ends a tool call with `<|call|>` and an answer with `<|return|>`.
Unless its file names both, Ares would write on behind a call. llama.cpp knows them by their text
(`llama-vocab.cpp:3293-3295`), Gemma's `<turn|>` too (`:3310`).

**Templates.** I read the six models' templates against the lists in `jinja.rs` and its refusals
with a script. It only looks at the constructs; Ares was not run. **None of the six would load**:

| Template | What Ares's dialect lacks |
| --- | --- |
| GPT-OSS | a slice whose bound is a variable, `.default` read as a key, `strftime_now` without a guard |
| Hy4-Flash | the method `format` |
| Mistral 5 Nano | filters `list` and `map`, slices with computed bounds |
| DeepSeek (the GGUF's) | the function `dict`, the test `integer` |
| GLM-5.3-Flash | `break`, filters `capitalize` and `list`, the function `range` |
| Gemma 4 | filters `dictsort`, `list`, `map`, `upper`, the function `range`, a set block, a conditional without `else`, macros called with named arguments |

The same script over llama.cpp's collection (`models/templates` at `2ce91a9`, 86 files) finds at
most 34 that load. Slices (13 files), `list` (10), `%` (8), `range` (8), `strftime_now` (7), set
blocks (7), `selectattr` (7), `map` (5) and `.default` (5) are what the others lack most. This
collection is the test set the roadmap asks for: MIT, real, and it grows by itself. The test holds a
list of the files that load and of why the others do not, so that a change shows in the list.

**Tool calls.** The detector finds two forms and channels (`tools.rs:109`, `:168`, `:223`). By
reading:

- GLM and Hy4 write `<tool_call>NAME<arg_key>K</arg_key><arg_value>V</arg_value></tool_call>`
  (Hy4 with a suffix in every tag, and a block around all calls).
  `tagged` refuses it, because nothing stands between the name and the first key (`tools.rs:152`).
  Allowing an empty piece there is a small change.
- Mistral writes `[TOOL_CALLS]NAME[ARGS]{...}` with nothing behind the object. `json_object`
  refuses the empty end (`tools.rs:206`).
- DeepSeek puts the kind of a value into the tag (`string="true"`), and a block around all calls.
  This is a new form.
- GPT-OSS calls over channels, with the arguments as JSON. `channel_format` knows channels with
  tagged arguments only.
- Gemma writes `<|tool_call>call:NAME{...}<tool_call|>` in a notation of its own. This is a new
  form.

## 6. Tests for every model of a pipeline

**Today** (**counted**, lines in `crates/model/tests/`, without the image towers):

| Model | Files | Lines |
| --- | --- | --- |
| `qwen35` | 20 | 9 597 |
| `qwen4exp` as a mixture | 8 | 15 210 |
| `qwen4exp` dense | 2 | 2 078 |
| `muse-glimmer` | 1 | 480 |

Muse Glimmer's file holds two tests of the pipeline, one device and a tensor split
(`muse_glimmer.rs:389`, `:403`). Its windows and rings are tested with a made-up `qwen35` whose
shape was changed (`qwen35_windows.rs:399`, `:109`). That second way is the one to follow: **the
suites belong to the pipeline, and the model is a row**.

1. **A made-up file per architecture.** `synthetic` gets one entry point,
   `made_up(architecture) -> Vec<Case>`: small files that cover each kind of layer the architecture
   has. `qwen35` and `qwen4exp` have generators. Muse Glimmer's moves out of its test. A test goes
   through the table and fails when an architecture has none. A `Case` holds a shape and its
   tensors, as `Harness::open` takes them (`qwen35_windows.rs:112`). So a part can be tested in a
   case that no file of an architecture could describe yet.
2. **One suite per pipeline**, over all cases and over CUDA and Vulkan. Each of these exists for one
   model already:
   - each layer and the whole pass against the CPU reference;
   - every placement picks the same tokens;
   - a draft window equals its rows one by one;
   - a step in a graph gives the bits of its launches;
   - a checkpoint and a resume from the prompt cache give the picks of a cold run;
   - K and V in every format, and in RAM where the shape allows it;
   - for a mixture: experts in VRAM, in RAM and on the drive give the same sums; a pass layer by
     layer equals its steps.
3. **A case may leave out a check only through its shape.** No recurrent state means no test of it.
   There is no list of exceptions by name.
4. **The reference is made of parts too.** The three references are 3 861 lines (`qwen35` 1 010,
   `qwen4exp` 2 438, `muse-glimmer` 413; **counted**). New parts go into one reference that reads
   the shape. The old ones stay as they are: they are checked against llama.cpp's captures, and
   `qwen35` may leave with Qwen3.8.
5. **Real models** stay behind their variables. For each new model the first check is a slice
   against llama.cpp's logits, as the 27B and the dense Qwen4 have.
6. **A script** fails when a file under `dense/`, `mixture/`, `pipeline/` or `blocks/` names an
   architecture outside its tests, as Caldera's does.

## 7. The steps

Each leaves Ares working. Steps 1 to 5 are worth merging alone: they remove code or serve the models
of today. Steps 6 to 8 add parts that no model of today uses. Merged ahead of a model they would be
code that only tests run. So they are the order of the parts, and **each part is merged with the
first model that needs it**. Steps 1 to 4 change no arithmetic, so the tests that pin bits and
memory must pass unchanged. The line counts are **estimates**.

One thing in step 3 is ahead of its model: attention without a gate and without Q/K norms. It is
small, the roadmap has it there, and a made-up case covers it until DeepSeek uses it.

| Step | What | What goes | How it is checked |
| --- | --- | --- | --- |
| 1 | **One table of architectures** in the model crate. The server, the drafters, LoRA and the self-check ask it | The matches in `load/mod.rs`, the three load functions, `Kind`, the names in `drafters.rs`, `lora.rs`, `found.rs`. About 250 lines out, 100 in | The same loads and refusals; `--help-json` byte for byte |
| 2 | **One suite per pipeline** over the table, with Muse Glimmer's made-up file | Copies of set-ups in the per-model tests, as suites take them over | It finds what Muse Glimmer lacks. This comes before the refactors it guards |
| 3 | **The dense pipeline reads only the description.** The hooks become fields, the type parameter goes. The gate becomes the enum of three and the Q/K norm optional in `pipeline/halves.rs`, for both pipelines | `DenseArchitecture`'s eight hooks and five constants, `muse_glimmer/arch.rs`, `qwen35/arch.rs`, the dense half of `qwen4exp/arch.rs`. About 450 lines out, 100 in | The arenas' digests and the launches stay; A B A B of the 27B's decode |
| 4 | **The mixture reads the same description.** `Config` and `Weights` leave `mixture/`; `Qwen4Exp<B>` becomes `Mixture<B>`, `load/qwen4exp.rs` becomes `load/mixture.rs` | `mixture_only`, `Layer::moe`, the second way to ask for a layer's kind | Every picked token and every byte of the plan as before, on one card, a small card and two |
| 5 | **Pre-tokenizers and ends of a turn from rules, and the template collection.** Independent of 2 to 4 | The four matches, the second word cutter | The golden files; the list of templates that load only grows |
| 6 | **Layers of other kinds in the mixture**: no feed-forward part, a dense one, one residual stream, no shared expert or one without a gate. The store counts layers with experts, not layers | The assumption of section 2 that store and model layers agree | Made-up files with such layers; the 35B's speed unchanged |
| 7 | **Router and experts as the description says**: score, biases, scale, activation, clamp, the width they read, no gate. On CUDA, Vulkan and the CPU, for few rows and for many | Nothing | The reference per form; A B A B that SwiGLU did not get slower |
| 8 | **Windows, sinks, biases of the attention and other head sizes in the mixture**, one plan per geometry, the place of K and V per layer | The look at a key in `plan.rs` | The window tests of the dense pipeline, now as a suite |

Which part the two planned models bring, from section 3:

| Of steps 6 to 8 | DeepSeek-V4.1-Flash (first) | Mistral 5 Nano (second) | Neither |
| --- | --- | --- | --- |
| 6 | a shared expert without a scalar gate | layers with a dense part or with none | one residual stream, no shared expert |
| 7 | score, bias for the choice, scale, floor; the clamp, also in the shared expert | sigmoid, latent width, no gate matrix, squared ReLU | GELU, GPT-OSS's SwiGLU, biases of router and experts, a scale per expert |
| 8 | windows, sinks, heads of 512 | nothing | heads of 64, biases of the attention, layers of different shapes |

**GPT-OSS as a proof of the design.** After step 8 it would run with a description, a row of the
tokenizer's table and its call form, and its
[20B](https://huggingface.co/openai/gpt-oss-20b/blob/main/config.json) has the same layers and fits a
small machine. That makes it look like the cheapest proof. It is not:

- It needs five things neither planned model needs: one residual stream, heads of 64, biases
  everywhere, its own SwiGLU, and expert kernels for a width of 2880.
- It is not among the roadmap's models, so a user would get nothing for it.
- The made-up cases of section 6 prove the same parts at no such cost.

It is worth building only if Ares is to offer it. That is the owner's decision.

What each planned model needs on top of steps 6 to 8:

- **DeepSeek-V4.1-Flash**, in this order: linear hyper-connections; the low-rank Q and the one
  stored vector; the compressed store with lightning scores and candidates; the n-gram tables;
  DSpark. The compressed store is the largest single part of all six models, and DeepSeek alone
  needs it.
- **Mistral 5 Nano**: fixed streams; the delta product; lightning scores of single cells; the
  latent experts from step 7; its MTP block on the existing driver.

Lightning scores and the vector that is both K and V are written for DeepSeek. The scores serve
three others, the vector two. GLM then needs KDA and gated pools. Hy4 then needs gated pools of its
own kind, K wider than V, the n-gram tables' own arithmetic and its drafter. Which model comes first
is the roadmap's to say. Another order moves parts between models and changes no part.

### What can be deleted, and when

- **Now, with steps 1 and 3**: about 500 lines net (**estimate**, the sum of the table above). Step
  4 removes `qwen4exp`'s second shape table; its lines were not estimated.
- **With Qwen3.8's end**: the roadmap drops Qwen3.8-27B when Qwen4 is complete, and that may retire
  `qwen35`. Then `crates/model/src/qwen35/` goes (about 1 900 lines with its reference), and
  `dense/mtp.rs` (1 138 lines), which writes an attention layer a second time for that one block.
  The other form of block (`dense/part/block.rs`, 405 lines) runs a layer of the model's own kind
  and is the one that stays. The made-up `qwen35` must be replaced first: the self-check and the
  server's suites run on it ([README](../README.md), "Tests"). So steps 2 and 3 should not polish
  what is only `qwen35`'s.

### What not to build

None of the six needs these, so the description does not have them:

- groups of experts (`n_group` is 1 wherever it stands);
- a selection shared between GLM's or Hy4's layers (every entry of `indexer_types` is `full`);
- Gemma's per-layer inputs and layers that share K and V (both 0 in the 26B's configuration);
- NemoChonk's router bias in the space of the logits (its file says `score`);
- one step function for both pipelines. The two pipelines are a decision of `AGENTS.md`, and
  nothing here speaks against it.

A file that asks for one of them is refused by the name of its key, as today.

## 8. What was not found out

- **Whether the mixture gets slower.** Steps 4, 6 and 7 touch its hottest path. No number here says
  what a field asked per layer, or a branch in the experts' kernels, costs.
- **How the wide steps and the passes take the new parts.** `part/wide.rs`, `part/pass.rs` and
  `runtime/pass.rs` (4 129 lines together) were read for their assumptions, not worked through.
  Sinks, windows and latent experts have to be done there a second time.
- **Real files of four models.** NemoChonk's GGUF header was read, and of DeepSeek's the metadata,
  which has the keys and values of section 3. For the others the keys and tensor names come from
  llama.cpp's loaders. Gemma's scale per expert and merged `gate_up`
  matrices in some files are among what a real header must settle.
- **Whether one reader of tensors fits the old architectures**, `qwen4exp`'s two forms of MTP files
  above all.
- **Quality.** Whether K and V below 8 bits suit one stored vector of 512 that is both K and V.
  llama.cpp rotates DeepSeek's window before it quantizes it (`deepseek41.cpp`, `k_rot`), which
  hints that plain blocks may not be enough.
- **The templates' behaviour.** A template that loads may still render otherwise than llama.cpp. The
  script read constructs only.
- **Radiance as a whole.** Its archive was used for the counts and for who uses which block. Of its
  models only Gemma's and GPT-OSS's files were read.
