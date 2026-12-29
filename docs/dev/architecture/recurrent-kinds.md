# Recurrent blocks and streams as the description says

The pipelines run more kinds of recurrent block and of residual than Qwen4's (the gated delta rule,
streams mixed by weights of low rank). This page says how the mixture runs those of [Mistral 5
Nano](../studies/mistral-5-nano.md): the **delta product**, and **streams that constants mix**, with
a router that reads them in front of the layer's mixer. It is the sister of
[`expert-kinds.md`](expert-kinds.md) and [`indexer.md`](indexer.md) and follows their rule: a kind in
the description and one source with parameters, never a second path beside the first.

What was measured is in [experiments/recurrent-kinds.md](../experiments/recurrent-kinds.md).

## What each model needs

| | Qwen3.8, Qwen4 | Mistral 5 Nano |
| --- | --- | --- |
| Updates of the state a row | 1 | 3, one behind the other, each with its key, value and beta |
| Width of a key and of a value head | 128, 128 | 128, 64 |
| Decay | once a row | once a row, in front of the first update |
| Read with the query | behind the update | behind the last update |
| Epsilon in the norm of queries and keys | the model's | its own, 1e-6 beside 1e-5 |
| Queries, keys and values | one matrix | three, which may have three types |
| Output | `rms(o) * weight * gate(z)`, one weight for all heads | `rms(o * silu(z)) * weight`, a weight for each head |
| Streams | 2 to 4, weights from the text through a product of low rank | 3, constants of each half |
| Router and experts read | the input of their half | the streams in front of the layer's mixer |

**The order in the file.** Keys, values, betas and taps lie update by update: all heads of the first,
then of the second, then of the third.

**The matrix of the streams is diagonal.** The file stores what the streams keep as a 3 x 3 matrix. Of
the published file every value off the diagonal is 0, so a stream is written by itself, in place. A
file that mixes them is refused by name (`nemochonk/weights.rs`).

**The published files store queries, keys and values in different types**: UD-IQ2_XXS in Q5_K, Q4_K
and Q5_K, UD-Q3_K_XL in Q8_0, Q6_K and Q6_K (headers read on 2026-12-28). So they stay three
matrices and three products.

## The description

`pipeline/shape.rs`:

| Field | Values | Qwen4 | Mistral |
| --- | --- | --- | --- |
| `Recurrent::updates` | updates a row | 1 | 3 |
| `Recurrent::head_k_dim`, `head_v_dim` | widths | 128, 128 | 128, 64 |
| `Recurrent::key_eps` | the epsilon of the queries' and keys' norm | the model's | 1e-6 |
| `Recurrent::norm` | `GatedNorm { gate, in_front }` | the sigmoid behind | SiLU in front |
| `Shape::stream_mix` | `StreamMix::LowRank { rank }`, `Fixed` | the rank | `Fixed` |
| `Experts::early` | the router reads in front of the mixer | no | yes |

`pipeline/tensors.rs`: `RecurrentTensors::qkv` is a `Projection`, one matrix or three. A
`StreamMixerTensors` is a mixer of low rank or a `FixedMixer`: what a half reads of each stream, the
norm behind the sum, what each stream keeps and what it takes. `LayerStreams::routed` is the read of
router and experts. How many heads the output's norm has weights for is the length of the weights.
What shape and tensors both say is checked once, when the store's layout is made
(`Tensors::check_mixers`).

`RecurrentShape` (`ares-core`) is the block as the kernels take it. Every size of the state, of the
kept inputs of a draft window and of a checkpoint comes from it, so what holds them did not change:
`blocks/recurrent.rs`, the slots, commits, the prompt cache.

The dense pipeline refuses both kinds by name until a dense model has one, and both devices on every
layer are refused for streams mixed by constants.

## The delta product

**One source.** `layer_delta.cuh` and `layer_delta.glsl` walk the rows with the number of updates and
the width of a value head as template parameters (defines on Vulkan). With one update of 128 values
the window kernels of the gated delta rule are the machine code they were, byte for byte, on compute
7.5, 8.6, 8.9 and 12.0. The number of updates cannot be an argument: a loop over it that is not
unrolled costs every model registers.

What follows from the shared walk without a line for it:

- a window of several rows, and the commit of the accepted ones, which replays them from the kept
  inputs. The kept keys, values and betas hold all updates;
- a rejected window leaves nothing: it never wrote the state;
- draft trees, with their branch states;
- the state in f16, rounded after each row and not after each update;
- a row has the same bits alone, in a window, and at any cut of a prompt.

**A head can forget everything.** The largest factor of the published file is -2550. The exponent of
its head's decay is then in the thousands, and the decay is 0, which is right. The tests have such a
head.

**Prompts are walked row by row.** `delta_path` never gives the product chunks: a chunk of 16 rows is
48 updates and needs a control matrix of another size. That is a later step. It replaces the walk for
direct segments of a prompt alone, as the delta rule's chunks do (`chunk_min` is the argument for
it), and nothing here has to move for it. The study names two sources to port.

**The convolution** norms as many channels as it is told, and finds a channel's raw input where one
product wrote it or in the rows of three, one behind the other (`ares_projected`; `Inputs::apart` in
the block says for how many rows each has room). A draft window keeps them in the same layout.

**The gated norm** computes one function for both orders (`ares_gated_norm_item`, `gated_item`). On
Vulkan Qwen's form is a pipeline of its own (`GATED_PLAIN`).

**The shape of the walk** is per kind (`ARES_DELTA_KERNELS`): two lanes a row of the state for the rule,
four for the product, with half the registers.

## Streams that constants mix

One launch lies between two halves of a layer (`layer_streams.cuh`, `layer_stream_step.comp`, after
Basalt's; `LayerKernels::stream_step`):

```
write:  h[s] = keep[s] * h[s] + write[s] * u
reads:  y    = rms(sum_s read[s] * h[s]) * norm          up to two, as activations
```

- A block takes a row, and a thread the same values of every stream. So the write is in place, and
  there is **no second residual buffer**, which the fused read of low rank needs.
- The output of a half waits for the next read, as with Qwen4. What it is written with are constants
  of its own half, so the pending write carries their address (`Pending`).
- The activations are written with their f32 values, which the attention's indexer reads.

**Two reads in front of the mixer.** The mixer's input and that of router and experts are made of the
same streams, in one launch. The second goes where the host reads a layer's rows in a decode step, or
into a buffer of its own in a wide one (`Scratch::early`). The shared expert reads the input of its
half, behind the mixer. The router still runs behind the mixer: letting the record leave a mixer
earlier is a matter of speed (the study, "Two chances").

## What it takes in VRAM

Of the published file: 32 recurrent layers, 131 072 cells, one sequence (counted by the frame, not
measured).

| | Mistral 5 Nano | |
| --- | ---: | --- |
| State of a sequence | 30.2 MiB | matrices in f32 24.0, convolution 6.2; the matrices take half in f16 |
| A checkpoint of the prompt cache | 30.2 MiB | the same bytes |
| Kept inputs of a draft window of 8 rows | 30.1 MiB | once a part, whatever the sequences |
| Branch states of draft trees | 2.3 MiB | once a part |
| Scratch of a step of 8 rows | 41.9 MiB | 42.8 if the streams were read by weights of rank 256 |
| Scratch of a step of 512 rows | 384 MiB | 447 if they were; of it 8 for the rows router and experts read |

Qwen's plans did not move: `tests/golden/mixture-plans.txt` is unchanged.

## Tests

| Level | What | Held to |
| --- | --- | --- |
| Kernels, both backends (`crates/model/tests/layers/mod.rs`) | the protocol of windows, commits and direct rows of five sequences, for the rule and the product, the state in f32 and f16, a head that forgets | `nemochonk`'s `delta_product` |
| | any cut of a prompt, windows with none to all of their rows accepted: outputs and state behind every step | the rows one by one, bit for bit |
| | the streams' step: no write, one and two reads, 2 to 4 streams, one row alone and in company | `stream_write`, `stream_read`, `rms_norm`; the codes to the quantizing kernel's |
| Kernels (`ares-cuda`, `ares-vulkan`, `tests/layers.rs`) | the gated norm in both orders with one weight and with each head's, in both forms | f64 formulas |
| Pipeline (`mixture_pipeline.rs`) | the made-up Mistral 5 Nano, all sizes different: every layer by itself, the whole pass, windows, graphs, experts wherever they lie | the architecture's reference, which is held to llama.cpp |
| Runtime (`described_runtime.rs`) | its prompts in steps, on lent VRAM and in passes | the same |
| | a prompt that comes twice, whose second answer starts from the prompt cache; with half of the state left behind it fails | its first answer |

The made-up model comes twice. With float matrices the layers without experts are within 4e-7 of the
reference, so an error of the kernels shows. In the published files' types, with queries, keys and
values of three, each layer is within the rounding of its activations. Its logits say nothing there:
the reference itself, with llama.cpp's rounding, has another token in every third row.

## The draft block

One attention layer with experts of its own that drafts one token further than the model
([the study](../studies/mistral-5-nano.md), "4. The drafter"). It is a layer of the model's kind behind
an input of its own, as Qwen4's (`StreamsBlockTensors`), and the MTP driver runs it
([`speculation.md`](speculation.md#the-mtp-driver)). Two things are its own, and `BlockResidual::Plain`
says both:

- **Its residual is plain**: one row of the model's width that each half reads whole and adds to. That is
  one stream that constants of 1 mix (`FixedMixer::plain`), and `1 * h + 1 * u` is exact. So the step of
  the streams, the early read of router and experts and the experts' latent width are the model's own, and
  no kernel is new.
- **It starts from what the head reads**, the model's last state behind `output_norm`, and a link from the
  same of the block. The part with the head leaves these states where the residual of its rows was
  (`Part::leave_states`), at the end of every step and of every micro-batch of a pass: nothing reads the
  residual behind the head. A state is `n_embd` values where Qwen4's block takes all streams.

**Its input** is one product over the normed embedding and the normed state side by side. The matrix is
read as two of `n_embd` columns each, whose products are added, as the 27B's and Qwen4's are
(`Columns`): the same sum, and the input kernels stay as they are.

**The file.** The block lies behind the layers of a model file, or in a file of its own
(`nemochonk::MtpWeights`). The published one holds the embedding and the head a second time; the model's
are used. A copy of another shape is refused by its name. Their types may differ: the copies are in Q8_0,
and of the published quants UD-Q4_K_XL alone has both in it.

**A smaller copy** ([`drafters.rs`](models-by-name.md#the-drafters)): the experts take 4.25 bits a weight in
the published file (MXFP4), so only the copy in two bits is one.

**Held to the reference** (`crates/model/tests/nemochonk_mtp.rs`): chains of three links behind prompts
of 5 to 400 tokens, alone and beside another sequence, read in steps and in a pass, with K and V in RAM,
over the indexer's picks and over a window, from the prompt cache, and behind windows accepted in part. On
CUDA and Vulkan, on one device and two, 87 to 100 % of the links draft the reference's token or a near tie; the reference with
llama.cpp's rounding has 86 to 100 % of its own. With 32 picks a row instead of 128 it was 75 %, and the
rounding alone did as much: one cell in another's place at a near tie moves a row of random weights that far.

## In the server

The architecture has its row in the table ([`pipelines.md`](pipelines.md#what-an-architecture-provides)),
and the load of a mixture takes the file like any other: nothing in it asks for a model. The real file
(UD-Q4_K_XL) answers on one card and on two split by layers; what it said and how fast is in
[experiments/mistral-5-nano.md](../experiments/mistral-5-nano.md).

- **Against llama.cpp's CPU** the best token behind 57 rows of three texts is the same in 56 on an
  RTX 5060 Ti and in 55 on an RTX 4070 with an RTX 3060. The others are near ties there too.
- **Past 2048 picks**: a fact near the start of 8700 tokens is found, also when the prompt comes from the
  prompt cache.
- **The plan books what the parts take**, kind by kind: a test holds the two against each other on both
  backends (`a_plan_books_what_the_parts_take`).
- **Copies of far cells** are weighed with the units of both: a pick is one cell, a copy four
  (`FarCopies` in `ares_runtime::worth`), and what a far cell costs a row is measured with single cells.
  They pay on an RTX 5060 Ti and not on an RTX 4070 with an RTX 3060; of the blocks a row reads they hold 91 %
  there, although the picks are single cells.
- **On Vulkan** a load makes the pipelines of the layers its model has
  (`LayerKernels::prepare` with `ares_core::LayerForms`): of this model the product, the gated norm with
  the gate in front, its activation and the step of the streams, and none of the rule's.

## What is left

- **The image tower.** Then the draft block takes a picture's rows where its cells lie, not the
  placeholder's embedding: `Driver` gathers the embeddings of its pairs (`blocks/mtp.rs`), and that is
  the place for them.
- **What the first runs showed** ([experiments](../experiments/mistral-5-nano.md)), none of it a matter of this
  model alone: the trial of a split by layers does not see that one device may be left with empty VRAM;
  the default context of a million tokens takes 2 GiB of VRAM for the indexer's keys; single far cells cost
  an RTX 5060 Ti six times what the 35B's cost it.
- **Speed**, each with its own measurement: a kernel of the CPU for MXFP4 experts, which compute most
  misses today; the product in chunks for prompts; a step of the streams that is cut over several blocks
  for few rows; the router's record in front of the mixer.
