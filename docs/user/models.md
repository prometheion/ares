# Models

Ares runs four model architectures from GGUF files. A model's id is one of:
- its file name without `.gguf`;
- the name of a [model by name](#models-by-name);
- the section name in a preset file.

## Architectures

| `general.architecture` | Models | Kind |
| --- | --- | --- |
| `qwen35` | Qwen3.8 27B (the tests use synthetic `qwen35` files) | dense, with its MTP block; all of it on the devices |
| `qwen4exp` | Qwen3.8 Flash-Next, Qwen4 35B-A3B; a dense Qwen4 (a file without experts) | mixture of experts; the experts live in VRAM slots, in a RAM tier and in the model file on the SSD. A dense Qwen4 runs as a dense model, but for the K and V beyond its first pages, which lie in RAM as a mixture's |
| `muse-glimmer` | Muse Glimmer 1.5 30B (text, and images with `--mmproj`) | dense: three sliding-window attention layers with RoPE, then a global layer without RoPE; sliding layers keep the newest 2048 cells in a per-sequence ring, whatever `--kv` is, and global layers in the shared pages; on one card, or split by tensor (CUDA) or by layers |
| `nemochonk` | Mistral 5 Nano (NemoChonk-Nano-95B-A7B) | mixture of experts, in the same tiers as `qwen4exp`'s; on one card or split by layers |

Any other architecture is refused at load ("this build runs qwen35, qwen4exp, muse-glimmer,
nemochonk"), and so is a
file that names none. A split model loads from any of its parts.

Muse Glimmer's chat template is rendered without its `Current date` line: for a template that asks
`if strftime_now is defined`, it is not, so that branch is skipped (llama.cpp and Hugging Face include
that line). A template that calls `strftime_now` without asking gets the date, in UTC. Its GGUF asks for a beginning-of-text token
(200000) and the tokenizer adds exactly one, dropping the duplicate when the template writes
`bos_token` itself. llama.cpp's `inkling2` pre-tokenizer sets `special_bos_id` to null, though
a llama.cpp that reads the file's `tokenizer.ggml.bos_token_id` back adds the same BOS; against
a build that leaves it null, a prompt's first token differs by that BOS. A raw `/completion`
prompt that starts with the BOS text still gets the added BOS and the text's BOS, two in all.

Mistral 5 Nano always thinks; `reasoning_effort` takes `low`, `high` and `max`, the levels of its
template. Its MTP block is a file of its own, fetched beside the quant ([below](#the-mtp-block-of-a-quant)).
It reads images through a projector of its own ([below](#images)).

## Models by name

Five models can be named instead of a file. Ares fetches them; [options.md](options.md#a-model-by-name)
says from where and how. `--quant` picks any quant unsloth publishes.

| Name | Files of | Quants | Licence of the model | Default context |
| --- | --- | --- | --- | --- |
| `qwen3.8-27b` | `unsloth/Qwen3.8-27B-GGUF` | 26, `UD-IQ1_S` (5.8 GiB) to `BF16` (50.9 GiB) | Apache-2.0 | the model's own (262 144) |
| `qwen3.8-flash-next` | `unsloth/Qwen3.8-Flash-Next-GGUF` | 12, `UD-IQ1_M` (63.3 GiB) to `BF16` (329.7 GiB) | [Qwen Community 1.0](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) | the model's own (262 144) |
| `qwen4-35b-a3b` | `unsloth/Qwen4-35B-A3B-GGUF` | 23, `UD-IQ1_S` (19.8 GiB) to `BF16` (105.1 GiB) | Apache-2.0 | 262 144 |
| `muse-glimmer` | `unsloth/Muse-Glimmer-1.5-30B-GGUF` | 16, `UD-IQ2_XXS` (10.0 GiB) to `BF16` (51.9 GiB) | Apache-2.0 | 262 144 |
| `mistral-5-nano` | `unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF` | 6, `UD-IQ2_XXS` (24.9 GiB) to `UD-Q8_K_XL` (54.0 GiB) | [Mistral 5 Ecosystem Open-Weight License](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/main/LICENSE.md): MIT with a clause for large companies and for selling the model as a service | the model's own (1 048 576) |

`UD-IQ1_S` of Flash-Next does not load: the gates and ups of its experts are of two types. It is
refused by name before anything is fetched.

Without `--context`, a load takes the model's default context: the smaller of it, the model's own
context and what memory holds. With `--parallel N` named, the default grows to N times 65 536
tokens where that is more: Muse Glimmer is 262 144 without `--parallel` and 524 288 with
`--parallel 8`. `--context N` and a preset's `context = N` keep their meaning.

### The recommended quant

Without `--quant`, Ares recommends one of the `UD-` quants. It asks the loader's own planner what
each quant would come to on the devices, with the options given (`--devices`, `--split`,
`--context`, `--parallel`, `--kv`, `--ram`). The devices count with their free VRAM less what
other programs keep, or with `--vram`.

| Model | Rule |
| --- | --- |
| Dense models (27B, Muse Glimmer 1.5 30B) | The largest quant at the first of these rungs that any quant meets: (1) at least 4 bits a weight and room for 131072 tokens of context; (2) at least 4 bits and 65536; (3) any bits and 65536. With `--context`, the quant has to hold that context, at 4 bits if any does. |
| Flash-Next, Qwen4 35B-A3B, Mistral 5 Nano | The largest quant of whose experts VRAM and RAM hold at least 90 %, beside the K and V of the context the load would plan. The hot experts are in that 90 %; the rest are seldom picked. On a spinning drive, all of them. |
| Every model | Up to the 8-bit quants (`UD-Q8_K_XL` included), never above them (`BF16`, `F16`). No cap by bits below 8. |

<details><summary>The details of the rules</summary>

- **Dense models.** A quant that holds less context than the last rung asks is not named: it
  would run with a context on paper only. The first rung stays at 131 072 tokens for every dense
  model, Muse Glimmer included; the recommendation follows the smaller of what fits and the
  model's default.
- **Mixtures.** The planned context follows the RAM, and the tier of experts keeps its floor. RAM
  counts as three quarters of the machine's (or of its control group's limit), or `--ram` if
  that is less. A quant is not named when its planned context is too short or the RAM cannot
  hold its K and V. If no quant is held, Ares names the smallest and says how much stays on the
  drive.
- **Larger is better and slower.** Decoding slows with the bytes a token reads. So a larger quant
  that VRAM and RAM hold is better and slower.
- **Judgement.** The numbers in the rules are judgement, not measurements.

</details>

`ares --self-check` lists what is recommended and what each quant would mean on the machine
([self-check.md](self-check.md)).

### The MTP block of a quant

| Model | Block |
| --- | --- |
| 27B | in the file, but not in its five smallest quants (IQ1 and IQ2); for those it is fetched beside them |
| Flash-Next | in no quant; it is fetched beside them |
| Qwen4 35B-A3B | in every quant |
| Muse Glimmer 1.5 30B | no MTP block; it drafts with its official DFlash2 drafter by default |
| Mistral 5 Nano | in no quant; it is fetched beside them |

[What is fetched](#what-is-fetched) names the files, and [what drafts by default](#what-drafts-by-default)
says whether the block drafts.

### Files on disk

- A file is kept in the models directory under its repository's name.
- `<file>.sha256` beside it marks that it was checked.
- Parts that two quants share are fetched once and hard-linked:
  - Flash-Next's n-gram table, 26.8 GiB;
  - the 35B's n-gram table, the second part of every quant (its sizes are in
    [hardware.md](hardware.md#ssd)).
- Delete a quant by deleting its files.

### The 35B's n-gram table from another file

The 35B's n-gram table is the largest tensor of the model and the one whose precision can change
without touching the rest. Unsloth ships it in four types as files of their own (`engram/` of
its repository: BF16 38.1 GiB, Q8_0 20.3 GiB, Q5_1 14.3 GiB, IQ4_NL 10.7 GiB). With
`--ngram-table` (`ngram-table =` in a preset) a quant reads one of them in place of its own, and
its second file, which holds only the table, is not needed:

- `--model qwen4-35b-a3b --quant UD-Q4_K_XL --ngram-table q8_0` fetches the quant's first file
  and the Q8_0 table, and not the quant's own IQ4_NL table.
- `--model <FIRST-PART.gguf> --ngram-table <TABLE.gguf>` takes the table from a file; the
  second part may be missing. A file of unsloth's `engram/` folder (`.gguf_file`) works as it is.
- The table's own type is used. A table whose rows are not the model's (another width, or fewer
  rows than the model's hash heads address) is refused by name.
- A different table is a different model for what Ares keeps of it: the usage profile of the
  experts, the prompt cache on the SSD and the drafters made for the model are keyed to it.

## Weight types

All 28 GGUF weight types load, in every tensor:

| Family | Types |
| --- | --- |
| K-quants | `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K` |
| I-quants | `IQ1_S`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_NL`, `IQ4_XS` |
| Legacy quants | `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0` |
| Ternary and low-bit | `TQ1_0`, `TQ2_0`, `Q1_0`, `Q2_0` |
| 4-bit floats | `MXFP4`, `NVFP4` |
| Floats | `F32`, `F16`, `BF16` |

An NVFP4 file from llama.cpp's converter keeps a scale beside each matrix (`<matrix>.scale`), or
one for each expert, and Ares applies them. A scale it does not apply is refused by its name: beside
a matrix of another type, one for each output row (FP8 files), of the token embedding, of a stream
mixer, or in an image projector. The scales of the inputs (`<matrix>.input_scale`) change nothing
in Ares's products and are accepted.

On an RTX 50 card the prompts of a dense NVFP4 model are multiplied in FP4 on both sides, where the
load measures that faster (the detailed log says from how many rows on). Each value of a prompt's rows
is then rounded to the sum of two FP4 numbers. On the one model it was measured on, a 9B, that moves
the prediction of the next token by a KL divergence of 1.7e-4 from the exact products, against 5.2e-6
without FP4; the most likely token is the same in 99.42 % of the rows, against 99.83 %, and all the
others were near ties
([the measurements](../dev/experiments/nvfp4.md#fp4-products-on-class-120-2026-12-26)). Replies are
not computed this way. There is no option for it: a file in another weight type avoids it.

The one tensor Ares reads in FP8 (`F8_E4M3`) is the 35B's n-gram table, with its scale.

On a mixture the CPU computes experts that are missing on the card. Its fast kernels cover
the types of the Flash-Next files Ares was tested with. Experts in other types take a slower path
on the CPU.

## Past the trained context

A model is trained to a context of its own: 262 144 tokens for Qwen3.8 27B and Flash-Next. Qwen4
35B-A3B's files say 1 048 576, so Ares serves it unscaled up to that. Past it the model has never
seen the positions, so Ares scales them with YaRN, as llama.cpp and vLLM do (Mistral 5 Nano rotates
no positions, so YaRN does not apply to it and a request holds at most its own context):

- A file that carries llama.cpp's `rope.scaling` keys is run with the scaling they name; one of
  another kind than `yarn` is refused.
- Otherwise YaRN turns on only when `--max-request-context` lets one request hold more than the
  model's own context, up to `--context`. The factor is the ratio rounded up to a power of two
  (`--context 1048576 --max-request-context 1048576` over 262 144: 4), and a request may then hold
  up to the factor times the model's own context. The load warns of it in a line that starts with
  `rope:`.
- `--context` alone never turns it on: it is the context of all sequences together, so
  `--context 524288 --parallel 4` answers as it would without YaRN, with at most the model's own
  context a request. The load's log says that `--max-request-context` would raise it.
- YaRN changes every position a little, also the short ones.

The scaling is part of what the prompt cache on SSD keeps its pages under: pages written under
another one are not read.

## K and V formats

`--kv` sets how K and V are stored, for every architecture.

| Format | Storage |
| --- | --- |
| `f16` | 16-bit floats |
| `q8` | 8-bit (default) |
| `q7`, `q6`, `q5`, `q4` | 7 to 4 bits; a tile of 128 cells is stored relative to its mean, and the first tile and the newest cells stay exact |

Two names set K and V apart: `--kv q8,f16` stores K in `q8` and V in `f16`. Fewer bits leave
room for more context.

On a mixture, `q7` to `q4` change how a long prompt is read alone: in steps of up to 8192 rows
instead of passes layer by layer (see `--batch-size` in [options.md](options.md)). Each such step
reads again the experts that VRAM lacks, so a long prompt is slower. The load says which way a
prompt is read and why.

<details><summary>An example: q8 against q5</summary>

On one RTX 4060 Ti with `--ram 30G`, UD-IQ3_XXS read a prompt of 13 560 tokens at 916 tokens/s
with `q8` and at 631 with `q5`. `q5`'s exact tiles also left fewer expert slots (4224 against
4560).

</details>

## Drafters

A drafter proposes the next tokens, and the model verifies them in one step. How many drafts a
step verifies is chosen for every step, from the measured price of a step and the acceptance.

A draft is kept only where it is the token the model itself picks in that step. So drafts change
the text only at a near tie: a step with drafts has another shape than one without, the sums of
a row depend on that shape, and where the model has two nearly equal choices the two texts may
part. Two runs of the same request without drafts may part there too.

| `--drafters` | Drafter | Note |
| --- | --- | --- |
| (not given) | what the model has: its MTP block, its DFlash2 drafter, both or none | measured at the first load ([what drafts by default](#what-drafts-by-default)) |
| `mtp` | the model's MTP block: the one in the model file, else the official one, which is fetched | in every placement |
| `dflash` | the model's DFlash2 drafter (Inco AI's), which is fetched | for Flash-Next not under a layer split |
| a file of architecture `qwen35-mtp` or `qwen4exp-mtp` | the model's MTP block, from a file of its own | Flash-Next's block, for example `mtp-q2_0.gguf` |
| Flash-Next's own MTP files (`MTP/mtp-Qwen3.8-Flash-Next-*.gguf` of the GGUF repositories, architecture `qwen4exp`) | the model's MTP block, from a file of its own | `shared-` and self-contained variants alike (details below) |
| the 27B's own MTP file (`MTP/mtp-Qwen3.8-27B-*.gguf`, architecture `qwen35`) | the model's MTP block, from a file of its own | its embedding and head are left; the model's are used |
| Mistral 5 Nano's own MTP file (`mtp-NemoChonk-Nano-95B-A7B-Preview-*.gguf`, architecture `nemochonk`), or a model file with the block behind its layers | the model's MTP block | its embedding and head are left; the model's are used, whatever type its quant has them in. Its experts, 1.59 GiB, share the tiers |
| a file of architecture `dflash` | a DFlash2 block drafter | for a mixture not under a layer split |
| `none` | no drafter | the server does not speculate at all |
| (always) | the n-gram drafter | takes part next to a model drafter, never alone |

One MTP block and one DFlash drafter may take part together, separated by a comma. A file you
name is always the one that drafts, and so is a kind you name. A request can turn drafting off for itself with
`"draft": false`.

`--draft-vocab` limits the tokens a model drafter proposes ([draft-vocab.md](draft-vocab.md) has
the ready lists and how to make one). No load takes a list by itself. The ready lists exist for the
Qwen tokenizer (`qwen35-*`), Muse Glimmer's (`inkling2-*`) and Mistral 5 Nano's (`tekken-*`); on a
tensor split a list is also what lets a drafter see tokens whose head rows are on the other card.
`--window` sets the rows of a sequence's window. Both need a model drafter.

For Mistral 5 Nano `tekken-general.txt` is recommended where the model writes English, code and
calls of tools: a link of its block reads the whole head, 262 144 rows, which takes three times as
long as the list's 52 164. On an RTX 5060 Ti whole replies are 15 % faster with the block than
without drafts, and 21 % with the list. For German it is not made: it holds 65 % of the tokens
of German text, and German was as fast with it as with the block alone (57 and 56 tokens/s, 47
without drafts). A language that shares fewer tokens with English loses drafts with it
([adding a language](draft-vocab.md#adding-a-language)).

A drafter written in Q4 or Q2 has its transformer matrices in Q4_K or Q2_K. A DFlash drafter's
selector tables and gate and its convolution projections stay higher — at most Q8_0 at both levels
— because there they decide which drafts are picked; the first load measures the forms and keeps
the one that pays.

<details><summary>Flash-Next's own MTP files</summary>

- A self-contained file's embedding and head are left; the model's are used.
- The block's experts live in the tiers like the model's: 2.49 GiB for `shared-Q8_0`, 1.71 GiB
  for `shared-Q4_K_M`, 0.66 GiB for `mtp-q2_0.gguf`.
- In VRAM the block keeps its other tensors. The rows of the embedding table it reads lie in
  page-locked RAM.

</details>

**Refused drafter files:**
- DSpark drafters, all their variants;
- DFlash 1 drafters (without the selector);
- Spark drafters (gated attention);
- drafters with an embedding table, an output head or a vocabulary of their own.

### What drafts by default

Without `--drafters`, Ares looks which drafters the model has: the MTP block in the model file or
the official one, and the official DFlash2 drafter. The first load measures which of them is
faster on this machine and keeps the answer. What you name with `--drafters` always wins, and
skips the comparison.

| Model | What is compared |
| --- | --- |
| Qwen3.8 27B, Qwen3.8 Flash-Next, by name or by a file of theirs | the MTP block; DFlash2; both together; none |
| Muse Glimmer 1.5 30B, by name or by file | DFlash2; none (it has no MTP block) |
| Mistral 5 Nano, by name or by a file of it | the MTP block; none |
| Qwen4 35B-A3B, by name or by file | the MTP block; none (its DFlash2 drafter has no stated licence and is not fetched). A file with the [older block](#an-older-mtp-block-of-qwen4-35b-a3b) drafts with none |
| A mixture file Ares does not know that carries a block | the block; none |
| A dense file Ares does not know that carries a block | nothing: the block drafts |
| A mixture under a layer split | the MTP block; none (its DFlash2 drafter is not built there) |

The first load answers the same eight questions (English prose, code and tool calls) with each of
them, as a server would, and compares the speed of whole answers, prompts and short answers:
- One that takes more VRAM drafts only where its answers are surely faster. A gain within the
  noise goes to the one with less.
- Its prompts and short answers may be slower by at most 5 %, and only where its answers gain at
  least four times that.
- A drafter that leaves a context under 65 536 tokens, where the model has more without it, does
  not draft by default. `--context` or `--drafters` says otherwise.
- Where `--devices` leaves a card unused, a mixture's DFlash2 drafter alone is measured there too
  ([hardware.md](hardware.md#a-drafter-on-a-card-of-its-own)).

**How long it takes.** All that a first load measures, the forms of the drafters
([below](#the-first-load-with-a-drafter)) included, has one limit: 8 minutes beside the load
itself. The log says so in a block of its own before it begins, with how to skip it, then each step
with the time gone, and at the end what was chosen. Until then `/health` and the other routes answer
503 with how far it is ([api.md](api.md#while-the-model-loads)). Later loads
take the answer; only what it left open is measured again (below).

**What is kept.** The answer holds for a setup: the cards (backend, name and memory), `--vram`,
the split, the context, the sequences, K and V, and for a model that keeps experts or K and V in
RAM the `--ram` you name, for the model or the server. What other loaded models leave of it does
not count. Another setup, another card, or another version of Ares, measures for itself. It lies in `drafters` of the models directory, in a file `<model>.<hash>.lineup` that
names the setup and the numbers. Delete it to measure again.

<details><summary>When the answer is not sure</summary>

- While two are too close to tell apart and time is left, both are loaded and measured again.
- What is still open then, or was not measured for want of time, is named in the log and the file.
  The first load after the next start of the server measures those again, twice in all.
  Until then the best so far drafts, and in doubt between a drafter and none the drafter.
- A model too slow to be measured in the time keeps its MTP block, or the only drafter it has.
- A drafter that cannot be had (no network) takes no part, and joins once it is there.
- What did not load is out, and the first load after every start of the server tries it again. If
  the drafter that was chosen does not load later on, or its file is gone, the model drafts with
  its MTP block where it has one, and else with none.
- In a models directory that cannot be written to, the answer holds until the server stops.

</details>

**Beside other models.** For a drafter you did not name, Ares unloads no other model. One that has
no room beside them is left out of that load, down to none; the first load of the model alone
tries it. A drafter you name has its room made.

### What is fetched

A drafter that takes part, by default or named, is fetched from Hugging Face into the models
directory, at the revision and with the sha256 of Ares's table, as a model by name is
([options.md](options.md#a-model-by-name)). One that was measured not to draft with a setup is not
fetched again for it.

| Model | Kind | File | Download | Kept (Q4, Q2) |
| --- | --- | --- | --- | --- |
| Qwen3.8 27B without a block (its IQ1 and IQ2 quants) | `mtp` | `unsloth/Qwen3.8-27B-GGUF`: `MTP/mtp-Qwen3.8-27B-Q4_0.gguf` | 1.28 GiB | about 230, 135 MiB |
| Qwen3.8 27B with a block | `mtp` | the model file | none | 227, 133 MiB of 335 |
| Qwen3.8 Flash-Next | `mtp` | `unsloth/Qwen3.8-Flash-Next-GGUF`: `MTP/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf` | 2.60 GiB | 1447, 772 MiB |
| Qwen4 35B-A3B (every quant carries its block) | `mtp` | the model file; for a file without one, `unsloth/Qwen4-35B-A3B-GGUF` at revision 252c8a4e: `MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf` | none (1.87 GiB) | written at the first load |
| Mistral 5 Nano | `mtp` | `unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF`: `mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf` | 3.29 GiB | 1718 MiB (its experts are in 4 bits already), 949 MiB |
| Muse Glimmer 1.5 30B | `dflash` | `unsloth/Muse-Glimmer-1.5-30B-GGUF`: `dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf` | 1.75 GiB | written at the first load |
| Qwen3.8 27B | `dflash` | `incoai/Qwen3.8-27B-DFlash2-GGUF`: `Qwen3.8-27B-DFlash2-Q8_0.gguf` | 1.92 GiB | 1033, 602 MiB |
| Qwen3.8 Flash-Next | `dflash` | `incoai/Qwen3.8-Flash-Next-DFlash2-GGUF`: `Qwen3.8-Flash-Next-DFlash2-Q8_0.gguf` | 0.61 GiB | about 320, 187 MiB |

A drafter belongs to every quant of its model, whoever made the file, and to a finetune that left
the norms as they are. The file of another model never gets it.

An image projector named by a model's name (`--mmproj mistral-5-nano`) is fetched the same way:
`unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF`'s `mmproj-BF16.gguf` at the model's revision
(3.14 GiB). It is not fetched unless it is named.

### An older MTP block of Qwen4 35B-A3B

Ares's table names the 35B's quants at unsloth's revision 252c8a4e. By name it also takes a quant
of the earlier revision 85a51187 as it is, with no new download. That file carries an older block,
which drafts worse:

| Block | Drafts right of three, on one 12 GiB card |
| --- | --- |
| revision 252c8a4e | 1.37 to 1.53 |
| older (85a51187) | 1.09 to 1.14; slower than no block |

So a file with the older block, by name or by file, drafts with no block by default:
- The load says so once.
- `--drafters mtp` drafts with the older block, and says that too.
- `--window` and `--draft-vocab` are then left out of the load with a warning.

What was written and measured of one block is never taken for the other: the files in `drafters`
are named by the block itself.

<details><summary>To draft with the new block</summary>

- **By name** (`--model qwen4-35b-a3b`), either:
  - move the model file away, and the next load by name fetches the quant at revision 252c8a4e; or
  - fetch `MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf` from unsloth at that revision and name it with
    `--drafters FILE`.
- **By path** (`--model FILE`), one of:
  - update the model file with unsloth's `MTP/graft_mtp.py`, which fetches only the block's bytes;
  - fetch the file again from unsloth at that revision or later;
  - name the new block's file with `--drafters FILE`.

</details>

### The first load with a drafter

At the first load of a model file with a drafter (fetched, in the model file, or named), Ares
picks the drafter's form:
1. It writes the drafter in 4 and in 2 bits.
2. It loads the model with the drafter as it is (a download: in 4 bits), then in 2 bits, then in
   4 if need be.
   Two drafters are loaded together, so one load tells of both.
3. It counts the right drafts on eight fixed questions.
4. It keeps what drafts at least 97 % as well in the fewest bits, where the measurement is sure of
   it (one-sided 95 %, by the spread of its chains). Where the counts cannot tell, it keeps the
   drafter as it is.

The log says the numbers. This takes up to four loads and a minute of measuring, within the limit
[above](#what-drafts-by-default); `--drafters none` measures nothing. Every later load takes the
kept file at once. It lies in `drafters` of the models directory, with a `.choice` file
beside it that says what was measured; delete that file and the next load measures again.

The download is deleted once both files are written and compared with it. A file you named is
never changed or deleted.

<details><summary>When the measurement cannot decide, or the drafter does not load</summary>

- **No decision.** Where the measurement cannot decide (the drafter as it is does not fit, or the
  measurement fails), what loaded is kept, with the reason, for the same devices, limits and
  context only. Another context or other limits measure for themselves.
- **A form does not fit.** Where the form that was chosen (on other cards, say) does not fit with
  this setup, the next smaller one is written and loaded, and kept for this setup.
- **No time.** Where the limit is over before the form is chosen, the first form stays, and the
  first load after the next start tries again, twice in all.
- **No form loads.** Where no form of the drafter loads but the model does without it, later
  loads with that setup leave the drafter out, and a `.held` file beside it says so.
  - This is kept only where the failure is the drafter's own: it does not fit by the plan, or it
    fails on cards that still had the memory the plan counted on.
  - An out-of-memory because another program took memory during the load keeps nothing, and
    neither does a measurement that fails.
  - Where Ares cannot read a card's memory (no NVML, Vulkan), a failure counts as the drafter's.
  - The first load after every start of the server tries a `.held` drafter again, and removes the
    file when it loads. Deleting the file tries again at once.
- **Loaded without.** A model that does not load with its drafters is loaded without them, and the
  log says why. Where `--drafters` names the drafter, every such load warns, `/props` lists it
  under `drafters.left_out` with why, and `/metrics` counts it (`ares_drafters_left_out`;
  `ares_drafters_active` counts the drafters the model drafts with).

</details>

**Without the network**, or with a wrong checksum, the model loads without that drafter and the
log says so. It names the place to put the file by hand:
`<models-dir>/drafters/download/<repository>/<file>`. Ares deletes it there like a download.
- A drafter you did not name hardly holds up the model: Ares tries once, for some seconds, and
  gives the download up as soon as its rate says that it would take more than 5 minutes. It tries
  again at the next start of the server. `--drafters dflash` (or `mtp`) fetches it however long
  that takes, and `ares setup` does too; `--drafters mtp` or `none` skips it.
- A download that was cut goes on at the next start.
- Too little disk space for a drafter you named is refused with the numbers; `--drafters none`
  loads without. For one that nobody named the load goes on without it.

### A DFlash2 drafter made for SGLang

Such a drafter is a directory with `config.json` (architecture `DFlash2DraftModel`) and
`model.safetensors`, such as RadixArk's `Qwen4-35B-A3B-Dflash2`. `tools/dflash-gguf.py` makes it a
file of architecture `dflash`. It reads no network, and needs:
- Python 3 with numpy and gguf-py (installed, or a llama.cpp checkout's `gguf-py` named by
  `--gguf-py`);
- the model's own GGUF, whose tokens the drafter takes.

```sh
python3 -I tools/dflash-gguf.py Qwen4-35B-A3B-Dflash2/ \
    Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf out/ --gguf-py llama.cpp/gguf-py
```

It writes `Qwen4-35B-A3B-DFlash2-BF16.gguf` and `-Q8_0.gguf`. With `--types bf16,q8_0,q4_k_m
--llama-quantize <llama.cpp's llama-quantize>` it also writes `-Q4_K_M.gguf`. It refuses by name
a variant Ares does not run.

Name the file with `--drafters`; at its first load Ares writes it in 4 and 2 bits, as above.
RadixArk states no licence for its drafter, so Ares fetches none for Qwen4 35B-A3B, by default or
with `--drafters dflash`; a file you name is used.

## Images

`--mmproj <FILE>` names the model's projector: the `mmproj` GGUF (architecture `clip`) beside the
model file. The Qwen models above read images, a dense Qwen4 too, and two models read them through
projectors of their own:

- Muse Glimmer: `mmproj-Muse-Glimmer-1.5-30B-*.gguf`, projector type `muse-glimmer-1.5`, at most
  1024 rows an image unless `--image-max-tokens` says more;
- Mistral 5 Nano: `mmproj-BF16.gguf`, projector type `pixtral`, which `--mmproj mistral-5-nano`
  fetches into `--models-dir`. An image is stretched to whole cells of 28 x 28 pixels, its longest
  side at most 1540, and each cell is a token, with one more at the end of each line but the last: 1331 tokens
  for 1000 x 1000 pixels, at most 3079.

The projector of another model is refused. Without it, a request with an image is refused. Images come as data
URLs in all three API styles ([api.md](api.md#images), [options.md](options.md#images)). Video,
which Muse Glimmer's template has a place for, is refused by name
([api.md](api.md#images)).

## What was run

Setups that were run, and what they needed. The numbers are measurements of one setup on the
date given, not general claims.

| Model file | Cards and RAM | Settings | Date | What it needed or gave |
| --- | --- | --- | --- | --- |
| Qwen3.8-27B UD-Q4_K_S | RTX 4070 + RTX 3060, 12 GiB each, with peer access | tensor split 0.625 / 0.375, 262144 cells for 2 sequences, `--kv q5`, MTP and n-gram drafts, greedy sampling | 2026-11-23 | VRAM at the end 11.5 / 10.1 GiB; decode 71-74 / 78-86 / 103-104 tokens/s on German / English / code |
| Qwen3.8 Flash-Next IQ2_XS | the same two 12 GiB cards | `--ram 8G`, MTP block from its file | 2026-11-16 | at `--ram 8G` a quarter of the experts were only on the SSD |
| Qwen3.8 Flash-Next UD-Q3_K_XL | one RTX 4060 Ti 16 GB, 62 GiB of RAM | `--ram 40G`, MTP block from its file | 2026-11-22 | the model's context of 262144 tokens, the K and V beyond 28,544 tokens in RAM |
| Qwen3.8 Flash-Next UD-Q4_K_XL, 104 GiB | the same RTX 4060 Ti 16 GB, 62 GiB of RAM | `--ram 40G` | 2026-11-22 | the file is larger than RAM: the experts that VRAM and RAM do not hold are read from the SSD while it runs |
| Qwen4 35B-A3B UD-Q4_K_XL, 33.8 GiB | RTX 4070 + RTX 3060, 12 GiB each, with peer access, 31 GiB of RAM | `--ram 8G`, the model's context of 1048576 tokens, no drafter | 2026-12-06 | ready in 19 to 21 s (weights 3.1 s); 88 % of the experts in VRAM, 3.3 GiB of RAM tier; a prompt of 9637 tokens at 1471 to 1578 tokens/s, decode 75 to 78 tokens/s (tensor split; by layers 1515 and 62) |
| Qwen4 35B-A3B UD-Q4_K_XL | the RTX 4070 alone, 31 GiB of RAM | `--ram 8G`, no drafter | 2026-12-06 | ready in 16 s; 32 % of the experts in VRAM, 7.9 GiB of RAM tier; prompt 1359 tokens/s, decode 39 tokens/s (with its MTP block 28.5: the block's experts take slots) |
| Mistral 5 Nano UD-Q4_K_XL, 49.7 GiB | one RTX 5060 Ti 16 GB, 62 GiB of RAM | `--ram 44G`, `--context 262144` | 2026-12-29 | ready in 52 to 54 s, of which 38 s fill the tiers; 18 % of the experts in VRAM, the rest in RAM; prompt 829 to 892 tokens/s, decode 34 to 39 tokens/s, without drafts |
| Mistral 5 Nano UD-Q4_K_XL with `--mmproj` | the same | `--ram 44G`, `--context 65536`, no drafter | 2026-12-30 | the image tower takes 684 MiB of VRAM and 3.14 GiB of the `--ram`; the first token about a picture of 1000 x 1000 pixels (1331 tokens) after 2.6 to 2.9 s, of which the tower 0.7 to 0.9 s |

## Recommended settings

Without options the server plans for itself, and the log says what it chose.

The 27B on two 12 GiB cards, as in the first row above. It uses the general draft vocabulary of
this repository, for English prose, code and shell ([draft-vocab.md](draft-vocab.md) says how to
make one for another language):

```sh
ares --model ~/models/Qwen3.8-27B-UD-Q4_K_S.gguf --devices 0,1 \
  --split tensor --shares 0.625,0.375 \
  --context 262144 --parallel 2 --kv q5 \
  --drafters mtp --draft-vocab docs/user/draft-vocab/qwen35-general.txt \
  --ram 16G --cache ~/.cache/ares-prompts --cache-size 48G \
  --reasoning-effort medium
```

Flash-Next with its MTP block, and 40 GiB of RAM for the experts and the prompt cache, as in the
third row above:

```sh
ares --model ~/models/Qwen3.8-Flash-Next-UD-Q3_K_XL-00001-of-00004.gguf \
  --drafters mtp --ram 40G --cache ~/.cache/ares-prompts
```

[features.md](features.md) lists everything the models can do.
