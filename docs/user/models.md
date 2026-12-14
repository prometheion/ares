# Models

Ares runs two model architectures, from GGUF files. The model's id is its file
name without `.gguf`, the name of a model by name, or the section name in a
preset file.

## Architectures

| `general.architecture` | Models | Kind |
| --- | --- | --- |
| `qwen35` | Qwen3.8 27B; Qwen3.5 (the small Qwen3.5 0.8B is used by the tests) | dense, with its MTP block; all of it on the devices |
| `qwen4exp` | Qwen3.8 Flash-Next, Qwen4 35B-A3B | mixture of experts; the experts live in VRAM slots, in a RAM tier and in the model file on the SSD |

Any other architecture is refused at load ("this build runs qwen35, qwen4exp"),
and so is a file that names none. A split model is loaded from any of its parts.

## Models by name

Three models can be named instead of a file, and Ares fetches them ([options.md](options.md#a-model-by-name)
says from where and how). Every quant unsloth publishes can be chosen with `--quant`.

| Name | Files of | Quants | Licence of the model |
| --- | --- | --- | --- |
| `qwen3.8-27b` | `unsloth/Qwen3.8-27B-GGUF` | 26, `UD-IQ1_S` (5.8 GiB) to `BF16` (50.9 GiB) | Apache-2.0 |
| `qwen3.8-flash-next` | `unsloth/Qwen3.8-Flash-Next-GGUF` | 12, `UD-IQ1_M` (63.3 GiB) to `BF16` (329.7 GiB) | [Qwen Community 1.0](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) |
| `qwen4-35b-a3b` | `unsloth/Qwen4-35B-A3B-GGUF` | 23, `UD-IQ1_S` (19.8 GiB) to `BF16` (105.1 GiB) | Apache-2.0 |

Without `--quant` Ares recommends one of the `UD-` quants. It asks the loader's own planner what each
would come to on the devices (their free VRAM less what other programs keep, or `--vram`) with the
options given (`--devices`, `--split`, `--context`, `--parallel`, `--kv`, `--ram`):

- **27B:** the largest quant at the first of these that any quant meets: at least 4 bits a weight and
  room for 131072 tokens of context (half of the model's own), at least 4 bits and 65536, then any
  bits and 65536. A quant that holds less context than that is not named: it would run with a context
  on paper only. With `--context` it has to hold that context, at 4 bits if any does.
- **Flash-Next and Qwen4 35B-A3B:** the largest quant of whose experts VRAM and RAM hold at least
  90 % beside the K and V of the context the load would plan (the context follows the RAM, and the
  tier of experts keeps its floor), since the hot experts are there and the rest is seldom picked; all
  of them on a drive that turns. RAM counts with three quarters of the machine's (or of its control
  group's limit), or `--ram` if that is less. A quant whose planned context is too short or whose K
  and V the RAM cannot hold is not named. If none is held, the smallest, and it says how much stays on
  the drive.
- **Every model:** up to the 8-bit quants, `UD-Q8_K_XL` included, and none above them (`BF16`,
  `F16`); no cap by bits below 8 (the owner's decision on #187, 2026-12-06). Decoding slows with the
  bytes a token reads, so a larger quant that VRAM and RAM hold is slower and better.

`UD-IQ1_S` of Flash-Next is not one Ares loads (the gates and ups of its experts are of two types); it is
refused by name before anything is fetched.

The numbers of the two rules are judgement and not measurements. `ares --self-check` lists what is
recommended and what each quant would mean on the machine ([self-check.md](self-check.md)). The five
smallest quants of the 27B and all of Flash-Next carry no MTP block: theirs is fetched beside them
([Drafters](#drafters)). Every quant of the 35B carries its block.

In the models directory a file is kept under its repository's name; `<file>.sha256` beside it marks that
it was checked. Parts that two quants of Flash-Next share (the n-gram table, 26.8 GiB) are fetched
once and hard-linked, and so are the 35B's (its n-gram table is the second part of every quant: 10.7
GiB in IQ4_NL for `UD-IQ1_S` to `UD-Q4_K_XL`, 14.3 GiB in Q5_1 for the `UD-Q5_K_*`, 20.3 GiB in Q8_0
for `UD-Q6_K` and up, BF16 in BF16). Delete a quant by deleting its files.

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

On Flash-Next the CPU computes experts that are missing on the card. Its fast
kernels cover the types of the Flash-Next files that were at hand; experts in
other types take a slower path on the CPU.

## K and V formats

`--kv` sets how K and V are stored, for both models.

| Format | Storage |
| --- | --- |
| `f16` | 16-bit floats |
| `q8` | 8-bit (default) |
| `q7`, `q6`, `q5`, `q4` | 7 to 4 bits; a tile of 128 cells is stored relative to its mean, and the first tile and the newest cells stay exact |

Two names set K and V apart: `--kv q8,f16` is K in `q8` and V in `f16`. Fewer bits
leave room for more context. On Flash-Next, `q7` to `q4` change how a long prompt
is read alone (steps of up to 8192 rows instead of passes layer by layer, see
`--batch-size` in [options.md](options.md)): every such step reads the experts that
VRAM lacks again, so a long prompt is slower. On one RTX 4060 Ti with `--ram 30G`,
UD-IQ3_XXS read a prompt of 13 560 tokens at 916 tokens/s with `q8` and at 631 with
`q5`, and `q5`'s exact tiles left fewer expert slots (4224 against 4560). The load
says which way a prompt is read and why.

## Drafters

A drafter proposes the next tokens; the model verifies them in one step. How
many drafts a step verifies is chosen for every step from the measured price of
a step and the acceptance. A draft is kept only where it is the token the model
itself picks in that step, so drafts change the text only at a near tie: the
sums of a row depend on the shape of its step, a step with drafts has another
shape than one without, and where the model has two nearly equal choices the
text with drafts and the text without may part. (Two runs of the same request
without any draft may part there too.)

| `--drafters` | Drafter | Note |
| --- | --- | --- |
| `mtp` | the model's MTP block: the one in the model file, else the official one, which is fetched | the default for a dense model file that carries one, and for a model by name (but a file of Qwen4 35B-A3B with the older block, see below; `--drafters mtp` drafts with it); for a mixture (Flash-Next, Qwen4 35B-A3B) by default the first load with a setup (devices, `--vram`, `--ram`, split, context, sequences, K and V) measures the model's answers, prompts and short answers with the block, without it and with it again, and leaves the block out only where both measurements say it does not pay: it pays where its answers are surely faster and its prompts and short answers not surely slower, or slower by at most 5 % where the answers are faster by at least four times that (three or four loads, a few minutes; a file `<model>-mtp-<source>.<hash>.pays` per setup and Ares version in `drafters`, which says the setup and the numbers; delete it to measure again; a verdict of an earlier rule is measured again); refused for a file without one whose model Ares does not know. An older block of Qwen4 35B-A3B is said at load (see below). Under a layer split a dense model drafts with the block its file carries (on the split's last card) and with no other: none is fetched |
| `dflash` | the model's DFlash2 drafter (Inco AI's), which is fetched | not under a layer split, not on Vulkan (dense model and mixture alike) |
| a file of architecture `qwen35-mtp` or `qwen4exp-mtp` | the MTP block of the model, from a file of its own | Flash-Next's block, for example `mtp-q2_0.gguf` |
| Flash-Next's own MTP files (`MTP/mtp-Qwen3.8-Flash-Next-*.gguf` of the GGUF repositories, architecture `qwen4exp`) | the MTP block of the model, from a file of its own | `shared-` and self-contained variants alike; a self-contained file's embedding and head are left, the model's are used. The block's experts are in the tiers like the model's (2.49 GiB of them for `shared-Q8_0`, 1.71 GiB for `shared-Q4_K_M`, 0.66 GiB for `mtp-q2_0.gguf`); in VRAM it keeps its other tensors, and the rows of the embedding table it reads lie in page-locked RAM |
| the 27B's own MTP file (`MTP/mtp-Qwen3.8-27B-*.gguf`, architecture `qwen35`) | the MTP block of the model, from a file of its own | its embedding and head are left, the model's are used |
| a file of architecture `dflash` | a DFlash2 block drafter | not under a layer split |
| `none` | no drafter | the server does not speculate at all |
| (always) | the n-gram drafter | takes part next to a model drafter, never alone |

**By their kind.** What is fetched for `mtp` and `dflash`, from Hugging Face at the revision and with the
sha256 of Ares's table, as a model by name is ([options.md](options.md#a-model-by-name)):

| Model | Kind | File | Download | Kept (Q4, Q2) |
| --- | --- | --- | --- | --- |
| Qwen3.8 27B without a block (its IQ1 and IQ2 quants) | `mtp` | `unsloth/Qwen3.8-27B-GGUF`: `MTP/mtp-Qwen3.8-27B-Q4_0.gguf` | 1.28 GiB | about 230, 135 MiB |
| Qwen3.8 27B with a block | `mtp` | the model file | none | 227, 133 MiB of 335 |
| Qwen3.8 Flash-Next | `mtp` | `unsloth/Qwen3.8-Flash-Next-GGUF`: `MTP/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf` | 2.60 GiB | 1447, 772 MiB |
| Qwen4 35B-A3B (every quant carries its block) | `mtp` | the model file; for a file without one `unsloth/Qwen4-35B-A3B-GGUF` (revision 252c8a4e, 2026-12-07): `MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf` | none (1.87 GiB) | written at the first load |
| Qwen3.8 27B | `dflash` | `incoai/Qwen3.8-27B-DFlash2-GGUF`: `Qwen3.8-27B-DFlash2-Q8_0.gguf` | 1.92 GiB | 1033, 602 MiB |
| Qwen3.8 Flash-Next | `dflash` | `incoai/Qwen3.8-Flash-Next-DFlash2-GGUF`: `Qwen3.8-Flash-Next-DFlash2-Q8_0.gguf` | 0.61 GiB | about 320, 187 MiB |

A drafter belongs to every quant of its model, whoever made the file, and to a finetune that left the norms as
they are; the file of another model never gets it.

**An older MTP block.** Unsloth published Qwen4 35B-A3B's quants and MTP block again on 2026-12-07 (revision
252c8a4e), with a block that gets more drafts right (on one 12 GiB card 1.37 to 1.53 drafts of three, against 1.09 to
1.14 for the older block). Ares's table names the quants of that revision, and takes a quant fetched before (revision
85a51187) as well: it loads by name as it is, with no new download. Such a file carries the older block, which was
slower than none on one 12 GiB card, so by name it drafts with no block by default, and the load says so once
(`--drafters mtp` drafts with the older block, and says that too); `--window` and `--draft-vocab` are then left out
of the load with a warning. What was written and measured of one block is never taken for the other: the files in
`drafters` are named by the block itself. To draft with the new block:
- by name (`--model qwen4-35b-a3b`): move the model file away, and the next load by name fetches the quant at
  revision 252c8a4e; or fetch `MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf` from unsloth at that revision and name it with
  `--drafters FILE`;
- by path (`--model FILE`): update the model file with unsloth's `MTP/graft_mtp.py` (it fetches only the block's
  bytes), fetch the file again from unsloth at that revision or later, or name the new block's file with
  `--drafters FILE`. A mixture by path drafts only when asked: add `--drafters mtp` for the block in the file.

A file you name is always the one that drafts.

**At the first load** of a model file with a drafter, fetched, in the model file or named, Ares writes the drafter in 4 and in 2
bits, loads the model with the drafter as it is (a download: in 4 bits), then in 2, then if need be in 4, and
counts the right drafts on eight fixed questions. What drafts at least 97 % as well in the fewest bits is kept, where
the measurement is sure of it (one-sided 95 %, by the spread of its chains): where the counts cannot tell, the drafter
as it is is kept. The log says the numbers. A drafter never changes what the model says, only how many drafts are accepted. This first load
takes up to four loads and a minute of measuring; every load after it takes the kept file at once. It is in
`drafters` of the models directory, with a `.choice` file beside it that says what was measured; delete that and the
next load measures again. Where the measurement cannot decide (the drafter as it is does not fit, or the measurement
fails), what loaded is kept with the reason for the same devices, limits and context alone, and where no form of the
drafter loads but the model does without it, later loads with them leave the drafter out: a `.held` file beside it
says so; another context or other limits measure for themselves. That is kept only where the failure is the
drafter's own (it does not fit by the plan, or it fails on cards that still had the memory the plan counted on): an
out-of-memory because another program took memory during the load, or a measurement that fails keep nothing. Where
Ares cannot read a card's memory (no NVML, Vulkan), a failure is kept as the drafter's. The first load after every start of the server tries a `.held`
drafter again and removes the file when it loads; deleting the file tries again at once. A model that does not
load with its drafters is loaded without them, and the log says why; where `--drafters` names the drafter, every
such load warns, `/props` lists it under `drafters.left_out` with why, and `/metrics` counts it
(`ares_drafters_left_out`; `ares_drafters_active` counts the drafters the model drafts with). The download is deleted once both files are written and compared with it; a file
you named is never changed or deleted.

**Without the network**, or with a wrong checksum, the model is loaded without that drafter and the log says so, with
the place to put the file by hand (`<models-dir>/drafters/download/<repository>/<file>`; it is deleted there like
a download). A download that was cut goes on at the next start. Too little disk space is refused with the numbers;
`--drafters none` loads without.

One MTP block and one DFlash drafter may take part together, separated by a
comma. `--draft-vocab` limits the tokens a model drafter proposes (the ready
lists and how to make one are in [draft-vocab.md](draft-vocab.md)), and
`--window` the rows of a sequence's window; both need a model drafter.

Refused drafter files, by what they are: DSpark drafters (all their variants),
DFlash 1 drafters (without the selector), Spark drafters (gated attention), and
drafters with an embedding table, an output head or a vocabulary of their own.
A request can turn drafting off for itself with `"draft": false`.

**A DFlash2 drafter made for SGLang** (a directory with `config.json`, architecture
`DFlash2DraftModel`, and `model.safetensors`), such as RadixArk's `Qwen4-35B-A3B-Dflash2`, is
made into a file of architecture `dflash` by `tools/dflash-gguf.py`. It needs Python 3 with
numpy and gguf-py (installed, or a llama.cpp checkout's `gguf-py` named by `--gguf-py`), and the
model's own GGUF, whose tokens the drafter takes; it reads no network:

```sh
python3 -I tools/dflash-gguf.py Qwen4-35B-A3B-Dflash2/ \
    Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf out/ --gguf-py llama.cpp/gguf-py
```

It writes `Qwen4-35B-A3B-DFlash2-BF16.gguf` and `-Q8_0.gguf` (with `--types bf16,q8_0,q4_k_m
--llama-quantize <llama.cpp's llama-quantize>` also `-Q4_K_M.gguf`), and refuses by name a variant
Ares does not run. Name one with `--drafters`; at its first load Ares writes it in 4 and 2 bits
itself, as above. RadixArk states no licence for its drafter, so `--drafters dflash` does not
fetch one for Qwen4 35B-A3B; a file you name is used.

## Images

`--mmproj <FILE>` names the model's projector, the `mmproj` GGUF (architecture
`clip`) beside the model file; the projector of another model is refused.
Without it, a request with an image is refused. Images come as data URLs in all
three API styles (see [api.md](api.md#images) and [options.md](options.md#images)).

## What was run

Setups that were run, with what they needed. The numbers are measurements of
one setup on the date given, not general claims.

| Model file | Cards and RAM | Settings | Date | What it needed or gave |
| --- | --- | --- | --- | --- |
| Qwen3.8-27B UD-Q4_K_S | RTX 4070 + RTX 3060, 12 GiB each, with peer access | tensor split 0.625 / 0.375, 262144 cells for 2 sequences, `--kv q5`, MTP and n-gram drafts, greedy sampling | 2026-11-23 | VRAM at the end 11.5 / 10.1 GiB; decode 71-74 / 78-86 / 103-104 tokens/s on German / English / code |
| Qwen3.8 Flash-Next IQ2_XS | the same two 12 GiB cards | `--ram 8G`, MTP block from its file | 2026-11-16 | at `--ram 8G` a quarter of the experts were only on the SSD |
| Qwen3.8 Flash-Next UD-Q3_K_XL | one RTX 4060 Ti 16 GB, 62 GiB of RAM | `--ram 40G`, MTP block from its file | 2026-11-22 | the model's context of 262144 tokens, the K and V beyond 28,544 tokens in RAM |
| Qwen3.8 Flash-Next UD-Q4_K_XL, 104 GiB | the same RTX 4060 Ti 16 GB, 62 GiB of RAM | `--ram 40G` | 2026-11-22 | the file is larger than RAM: the experts that VRAM and RAM do not hold are read from the SSD while it runs |
| Qwen4 35B-A3B UD-Q4_K_XL, 33.8 GiB | RTX 4070 + RTX 3060, 12 GiB each, with peer access, 31 GiB of RAM | `--ram 8G`, the model's context of 1048576 tokens, no drafter | 2026-12-06 | ready in 19 to 21 s (weights 3.1 s); 88 % of the experts in VRAM, 3.3 GiB of RAM tier; a prompt of 9637 tokens at 1471 to 1578 tokens/s, decode 75 to 78 tokens/s (tensor split; by layers 1515 and 62) |
| Qwen4 35B-A3B UD-Q4_K_XL | the RTX 4070 alone, 31 GiB of RAM | `--ram 8G`, no drafter | 2026-12-06 | ready in 16 s; 32 % of the experts in VRAM, 7.9 GiB of RAM tier; prompt 1359 tokens/s, decode 39 tokens/s (with its MTP block 28.5: the block's experts take slots) |

## Recommended settings

The 27B on two 12 GiB cards, the first row above, with the general draft
vocabulary of this repository, for English prose, code and shell
([draft-vocab.md](draft-vocab.md) says how to make one for another language):

```sh
ares --model ~/models/Qwen3.8-27B-UD-Q4_K_S.gguf --devices 0,1 \
  --split tensor --shares 0.625,0.375 \
  --context 262144 --parallel 2 --kv q5 \
  --drafters mtp --draft-vocab docs/user/draft-vocab/qwen35-general.txt \
  --ram 16G --cache ~/.cache/ares-prompts --cache-size 48G \
  --reasoning-effort medium
```

Flash-Next with its MTP block, and 40 GiB of RAM for the experts and the prompt
cache, as in the third row above:

```sh
ares --model ~/models/Qwen3.8-Flash-Next-UD-Q3_K_XL-00001-of-00004.gguf \
  --drafters mtp --ram 40G --cache ~/.cache/ares-prompts
```

Without options the server plans for itself, and the log says what it chose.
[features.md](features.md) lists everything the models can do.
