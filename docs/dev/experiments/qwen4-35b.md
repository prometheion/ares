# Experiments: Qwen4-35B-A3B

Dated measurements of Qwen4-35B-A3B (`qwen4exp`, the architecture of Flash-Next at other
sizes; how Ares runs it: "Qwen4-35B-A3B" in
[`../architecture/flash-next.md`](../architecture/flash-next.md)). They are not kept
current: each names its date, build and machine.

**Machine.** RTX 4070 (device 0) and RTX 3060 (device 1), 12 GiB each, with peer access
(the patched driver 615), 31 GiB of RAM, 16 threads; neither card drives a display. The
file is unsloth's UD-Q4_K_XL at revision 85a51187 (33.75 GiB in two parts: the model with
its MTP block as layer 40, 23.02 GiB, and the n-gram table in IQ4_NL, 10.73 GiB). Branch
`model/qwen4-35b`, release build.

## Against the reference (2026-12-06)

**The reference's answers** (`qwen4exp_35b`, `the_reference_answers_in_german_and_in_english`,
48 tokens each, thinking off, 20 to 45 s each on the CPU): "Wenn Sonnenlicht in die
Erdatmosphäre einfällt, werden die kurzen Wellenlängen des blauen Lichts viel stärker von den
Molekülen in der Luft gestreut (Rayleigh-Streuung) als die längeren," / "The sky appears blue
because molecules in Earth's atmosphere scatter shorter wavelengths of sunlight—particularly
blue and violet—more effectively than longer wavelengths like red and yellow, a phenomenon
known as Rayleigh scattering." / "A hash table uses a hash function to convert a key into a
specific index (or "bucket") within an underlying array, allowing for direct access to where
the value is stored."

**Every layer fed the reference's input** (`qwen4exp_device`,
`every_layer_of_a_real_model_against_the_reference`, the prompt of the English question, every
miss uploaded, the RTX 4070; load 0.9 to 1.8). Relative RMS differences, the worst of a layer of
each kind; Flash-Next's Swift IQ2_XS file in the same test beside it:

| | 35B, 8 rows | 35B, 1 row | 35B, wide | Flash-Next, 8 rows | Flash-Next, wide |
| --- | --- | --- | --- | --- | --- |
| recurrent core | 1.54e-2 | 1.92e-2 | 1.31e-2 | 1.28e-2 | 1.24e-2 |
| attention core | 2.71e-2 | 3.01e-2 | 2.30e-2 | 3.39e-2 | 3.00e-2 |
| experts, rows with the reference's picks | 1.96e-2 / 1.77e-2 | 1.96e-2 / 1.92e-2 | 1.28e-2 / 1.59e-2 | 1.41e-2 / 2.16e-2 | 1.03e-2 / 1.80e-2 |
| rows of a layer with the reference's experts | 1285 of 1360 | 1286 of 1360 | 1285 of 1360 | 1029 of 1104 | 1026 of 1104 |
| the last row's logits | 9.2e-3 | 9.2e-3 | 8.4e-3 | 1.4e-2 | 1.4e-2 |

The same on both cards (a range of layers each). Each layer of the 35B is as close to the
reference as Flash-Next's.

**The layers reading the device's own residual** (`ARES_TEST_LAYER_CHAIN=1`, load 1.6): the
difference of the residual after layer 0, 3, 7, ... 39 of the last step:

| | after layer 0 | 7 | 11 | 15 | 19 | 23 | 31 | 39 (47) | the last row's token |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 35B, steps of 8 rows | 0.006 | 0.011 | 0.065 | 0.095 | 0.173 | 0.250 | 0.198 | 0.209 | 29108, the reference 760 |
| 35B, one wide step | 0.012 | 0.012 | 0.012 | 0.022 | 0.043 | 0.079 | 0.094 | 0.121 | 29108, the reference 760 |
| Flash-Next, steps of 8 rows | 0.007 | 0.008 | 0.012 | 0.024 | 0.037 | 0.048 | 0.066 | 0.065 (0.057) | the reference's |
| Flash-Next, one wide step | 0.007 | 0.007 | 0.007 | 0.008 | 0.009 | 0.010 | 0.015 | 0.023 (0.025) | the reference's |

Over the 35B's 40 layers the difference grows four times as far as over Flash-Next's 48,
most of it in layers 8 to 23, and 47 % of its rows of a layer pick other experts somewhere
(Flash-Next 40 %). Whether that is the model (its routers' margins) or a part of the
arithmetic that matters more for it (8-bit activations in the decode kernels) is not known.

**Greedy answers through the runtime** (`qwen4exp_runtime`,
`qwen4_35b_answers_within_the_measured_drift_from_the_reference_in_every_placement`, whose bounds are others since
["The drift test measured anew"](#the-drift-test-measured-anew-2026-12-27): three answers of 32 tokens, each
placement, every miss uploaded and the CPU computing its share, judged along the answer by
the reference): 36 of 576 tokens not the reference's most likely, the furthest 2.39 below it
in its logits (the first token of the German answer, two devices by layers with the CPU's
share), most 0.2 to 1.1 below; a second run (11:00, load 6.2) 37 of 576, the furthest 2.46.
These are not near ties: the test's bounds (3.0 below, 8 % of the tokens) are the measured
drift with a little room, so that it fails when the drift grows, and do not say the answers are
the reference's. Every placement wrote "Sun" (log-probability -1.39 in the
reference) where the reference starts the English sky answer with "The" (-0.32). Through the
server, whose prompt is one wide step, the first token was "The" in two runs and "Sun" in two.

**llama.cpp beside it.** The CPU build of ggml-org/llama.cpp#33626 in
`/var/tmp/ares-survey/src/llama.cpp-qwen4` (greedy, the same prompts) writes the English answer
token for token as the runtime does with every miss uploaded on one card: judged by Ares's
reference, its tokens 0, 6, 14 and 20 are 0.445, 0.191, 0.221 and 0.091 of the RMS behind, the
very numbers of the runtime's answer; its hash table answer starts "A hash table is" (0.142
behind, as the runtime's), its German one "Die Sonnenstrahlen" (0.709 behind). Both engines
read their activations in 8 bits where the reference reads them as they are: the device stands
with llama.cpp, and the reference apart from both. Which of them the model's BF16 weights in
transformers side with is not known.

**German.** The device's German answers say " much" for " viel" in several placements
(log-probabilities -1.21 and -1.29 in the server's), and one answer by layers had "称为" in the
middle of a German sentence; llama.cpp's German answer had neither.

**Answers judged by the reference up to near ties** (`qwen4exp_35b`,
`answers_of_an_engine_are_the_references_up_to_near_ties`, CPU only, 2026-12-06 11:06, logs
`/var/tmp/ares-qwen4/runs/judge-{llamacpp,device}.log`). Each token is judged after the
engine's own earlier tokens; a near tie is 3 x 4e-2 + 1e-2 = 0.13 of the RMS of the logits,
Flash-Next's rule. **Both fail**:

| Answers | Tokens | Not the reference's most likely | Beyond a near tie | Furthest behind (of the RMS) |
| --- | --- | --- | --- | --- |
| llama.cpp (CPU build of #33626), three answers, token ids | 144 | 10 | 6 | 0.709 ("Die" for "Wenn", German token 0) |
| Ares, two cards, tensor split, through the server (German, hash table twice), text encoded again | 339 | 20 | 11 | 0.976 (" die" for " das", German token 98) |

The German answer of the two cards has " much" where the reference has " viel" (0.167 of the
RMS behind), and the answers go on sane. So neither engine is the reference up to near ties;
llama.cpp parts from it at fewer tokens of fewer answers here, but its English answer parts at
the same four tokens as the device's runtime answer.

## The drift is the kernels' rounding (2026-12-15, branch `model/miss-path`, #183)

**What changed since 2026-12-06.** The file's second part is now the n-gram table in Q8_0
(hardlinked in place 2026-12-12; it was IQ4_NL). With it the reference itself starts the English
sky answer with "Sun" (29108, as the device did) and the hash table answer with "A hash table
is": its answers (`the_reference_answers_in_german_and_in_english`, 19 s each) are "Das
Sonnenlicht, das die Erdatmosphäre erreicht, besteht aus allen Farben des sichtbaren Spektrums,
...", "Sunlight reaching Earth's atmosphere contains all colors of the visible spectrum, ..." and
"A hash table is a data structure that stores key-value pairs by using a hash function ...".

**A reference that rounds as the kernels do.** `Reference::round_activations(&[RoundedPart])`
multiplies the quantized matrices of the named parts with their input rounded as
`ares_quant::act` rounds it for the decode kernels (int8 codes, a scale per 32 values; the routed
experts in every type, as `EngExpertFloat` does), and `RoundedPart::Cache` keeps K and V as a
`q8` cache gives them back. The stream mixers, the n-gram block's projections, the routers and
the indexer's projections (BF16 in this file) multiply exact values on the device too and are
not rounded. Against the exact reference, the English question's prompt (34 tokens) in one
window on the CPU (`qwen4exp_35b`, `rounded_activations_against_the_exact_reference`, load 25 to
45): the residual's relative RMS difference after layers 0 to 39, each layer reading the rounded
reference's own residual, and one layer alone fed the exact input:

| Rounded | after 0 | 7 | 15 | 19 | 23 | 31 | 39 | one layer alone, worst | last row's logits |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| every part with the cache | 0.012 | 0.019 | 0.024 | 0.042 | 0.076 | 0.081 | 0.198 | 1.2e-2 | 0.168 |
| every part but the cache | 0.012 | 0.018 | 0.024 | 0.042 | 0.071 | 0.083 | 0.229 | 1.2e-2 | 0.112 |
| attention projections | 0.000 | 0.003 | 0.010 | 0.015 | 0.028 | 0.033 | 0.025 | 4.9e-3 | 0.096 |
| recurrent projections | 0.011 | 0.017 | 0.020 | 0.032 | 0.056 | 0.068 | 0.097 | 1.1e-2 | 0.195 |
| routed experts | 0.004 | 0.008 | 0.016 | 0.031 | 0.052 | 0.062 | 0.086 | 7.6e-3 | 0.162 |
| shared expert | 0.002 | 0.009 | 0.012 | 0.016 | 0.035 | 0.043 | 0.066 | 1.8e-3 | 0.061 |
| K and V in q8 | 0.000 | 0.006 | 0.011 | 0.015 | 0.032 | 0.039 | 0.059 | 3.2e-3 | 0.052 |
| head | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0.006 |
| indexer projections (BF16) | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

The rounding alone carries the residual as far over the 40 layers as the device went on
2026-12-06 (0.21 after layer 39 in steps of eight rows), from a difference of one layer alone
(1.2e-2) of the size of the device's (1.5e-2). Every part's rounding alone grows several times
over the layers; the last row's token stays the reference's here.

**The rounded reference's answers judged by the exact one** (48 tokens each, `ARES_TEST_ROUNDED_ANSWERS`,
then `answers_of_an_engine_are_the_references_up_to_near_ties`): German "Wenn Sonnenlicht in die
Erdatmosphäre einfällt, werden die kurzen Wellenlängen des blauen Lichts viel stärker von den
Gasmolekülen in der Luft gestreut (Rayleigh-Streuung) als die längeren" (token 0 a near tie,
0.086 of the RMS behind), English "Sunlight reaching Earth's atmosphere is scattered by gas
molecules ..." (token 6 " is" 0.401 behind " contains", token 35 0.282), hash table "A hash table
is a data structure that stores key-value pairs and uses ..." (tokens 12 and 47, 0.185 and 0.198).
**The arithmetic of the kernels, done exactly on the CPU, fails the near-tie judge as the engines
did**: 4 of 144 tokens beyond a near tie, the furthest 0.401 (llama.cpp 6 of 144 at 0.709, Ares
through the server 11 of 339 at 0.976, both with the IQ4_NL table). The near-tie bound is one
step's error; a token read after a prompt and an answer of rounded layers moves further.

**The device against the rounded reference, layer by layer** (`qwen4exp_device`,
`every_layer_of_a_real_model_against_the_reference` with `ARES_TEST_LAYER_STEPS=eight` and
`ARES_TEST_REFERENCE_ROUNDED=1`, every layer fed the reference's input, every miss uploaded, the
RTX 4070; 08:12 to 09:29, loads 1.4 to 20): the worst relative RMS difference of a layer of each
kind:

| Steps of eight rows against | recurrent core | attention core | experts, rows with the reference's picks (recurrent / attention layers) | rows with the reference's experts | last row's logits |
| --- | --- | --- | --- | --- | --- |
| the exact reference | 1.52e-2 | 2.73e-2 | 2.02e-2 / 1.82e-2 | 1301 of 1360 | 8.9e-3 |
| the reference rounding the products, K and V exact | 1.35e-3 | 2.50e-2 | 1.05e-2 / 2.12e-2 | 1345 of 1360 | 9.3e-3 |
| the reference rounding the products and K and V | 1.61e-3 | 7.78e-3 | 7.08e-3 / 1.29e-2 | 1354 of 1360 | 6.8e-3 |
| K and V in f16 on the device (`ARES_TEST_KV=f16`), the reference rounding the products | 1.35e-3 | 7.71e-3 | 1.05e-2 / 1.32e-2 | 1359 of 1360 | 8.5e-3 |

Held to the arithmetic it does, every part of the device is within 1.3e-2 of it, the recurrent
layers ten times closer than to the exact reference and the attention layers' core (once the
cache's `q8` is counted) three and a half times; what is left is the order of the f16 steps
inside attention and the experts' hidden values. **No part drifts beyond its rounding**: the
drift over the layers and the answers that leave the near ties are the 35B's sensitivity to the
8-bit activations and the `q8` cache, which llama.cpp's CPU build shares. More precision (f16
activations in the decode kernels, K and V in f16) is the only lever, at a cost in speed and
VRAM; that the weak multilingual output is the model's stands (the owner's note).

## The drift test measured anew (2026-12-27)

With the stream mixers' read of few rows on the tensor cores ([blackwell.md](blackwell.md)) the test above
failed in 4 of 12 runs on an RTX 5060 Ti, and in 0 of 10 with `dev/0.2`. Its bounds (3.0 below, 8 % other
tokens) were those of the RTX 4070 and 3060, over 32 tokens an answer in both ways to serve a miss together.
Now an answer has 96 tokens, so a run judges 288 in each way, and each way has bounds of its own.

The 35B in UD-Q4_K_XL on the RTX 5060 Ti alone, load 7 to 11 where it was noted, tokens read along the answers by the reference;
`dev/0.2` is 49d1aa76, the branch 767d6442 and the same kernels after it:

| Of 288 tokens a run | Runs | Other than the most likely | More than 1.5 below it, a run | Furthest |
| --- | --- | --- | --- | --- |
| Every miss uploaded, `dev/0.2` | 2, the same | 17 | 0 | 1.31 |
| Every miss uploaded, the branch | 11, the same | 20 | 2 | 2.23 |
| The CPU computes a share, `dev/0.2` | 24 | 8 to 23, 14.1 in the mean | 0 to 4, 1.1 in the mean | 4.49 |
| The CPU computes a share, the branch | 33 | 7 to 20, 13.5 in the mean | 0 to 4, 0.8 in the mean | 4.22 |

- **The branch is not shown to be worse.** Where the CPU computes a share, which misses it takes goes by the
  time, so the runs are samples, and the two builds are alike. With every miss uploaded a build writes one
  text: one sample for each, and too little to tell them apart.
- **The old bounds failed by chance.** In the first 32 tokens of its one text the branch has 9 other tokens
  with every miss uploaded and `dev/0.2` 5, of the 15 of 192 that both ways could have; and a token more than
  3 below comes in every eighth run of 288 where the CPU computes a share, with either build.
- On the RTX 4070 and the RTX 3060 with IQ3_XXS (one run each: one card, by layers, both on every layer):
  8, 8 and 9 other tokens with every miss uploaded, 8, 8 and 11 with the CPU's share, the furthest 2.54.

**The bounds**, of 288 tokens: at most 10 % other than the most likely, at most 4 (every miss uploaded) or 5
(the CPU's share) more than 1.5 below it, none more than 3.0 or 6.0. **What they catch**, one run each with a
fault put in:

| Fault | Every miss uploaded: other, beyond 1.5, furthest | The CPU's share | |
| --- | --- | --- | --- |
| No n-gram rows | 228, 174, 21.3 | 186, 146, 21.0 | fails |
| Every second n-gram row lost | 35, 11, 6.36 | 25, 12, 5.07 | fails |
| The CPU's share lost | 20, 2, 2.23 | 23, 9, 6.41 | fails |
| The CPU's share halved | 20, 2, 2.23 | 21, 4, 5.07 | passes |
| The CPU's share a fifth too small | 20, 2, 2.23 | 16, 4, 2.46 | passes |

So the test holds the whole, not a small error of the CPU's share: that is for the tests of each layer and of the
CPU's kernels against the device's.

## The MTP block (2026-12-06)

The reference on the hash table answer (`the_mtp_block_guesses_what_the_trunk_writes`, 48
cells): the block every quant carries (experts Q5_K) right in 35 of 48 single links, chains of
three from every cell [34, 11, 3] of [46, 34, 11]; the block's own Q8_0 file 37 of 48 and
[36, 10, 3] of [46, 36, 10]. The server's measurement at the first load (eight questions):
per link 354 of 552, 161 of 352, 40 of 160; 1.25 drafts of three right as it is, 1.04 in Q2.

**With drafts and without** (`real_qwen4`, `qwen4_35b_drafts_with_the_block_its_file_carries`,
two cards, tensor split, greedy, 80 tokens, the CPU serving misses as the server runs): the
replies are compared token for token up to where they part, and there the reply without drafts
must have the drafted token within 0.25 of its own in its log-probabilities. Two runs
(2026-12-06 10:58 and 10:59, load 1.3 and 2.7): they parted at token 26 (0.017 behind) and at
token 3 (" is" against " stores", 0.164 behind); 94 and 153 drafts verified, 67 and 77 accepted.
Two runs of the same request differ at near ties without any draft here, as on Flash-Next.

## Speed by placement (2026-12-06 10:2x, `quiet.sh exclusive`)

One run each, `--ram 8G`, thinking off, the model's own context. Load at the start of each
run: 2.0, 4.1, 5.1, 6.0, 6.0, 7.1, 7.6 (another project's work beside it; below 1.5 was not
reached). The prompt: 9637 tokens of log lines and a question; the decode: a story of 256
tokens, greedy. VRAM as `nvidia-smi` shows it with the model loaded; RAM the process's RSS.

| Placement | Drafters | Ready | Weights | Experts in VRAM / RAM tier | Prompt tokens/s | Decode tokens/s | VRAM 0 / 1 | RSS |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| two cards, tensor split (default) | none | 21.2 s | 3.1 s | 88.3 % / 3.34 GiB | 1471 | 75.2 | 11 679 / 11 655 MiB | 5.7 GiB |
| two cards, by layers | none | 18.9 s | 3.3 s | 84.8 % / 4.12 GiB | 1515 | 61.5 | 11 717 / 11 695 MiB | 6.5 GiB |
| the RTX 4070 alone | none | 16.2 s | 3.6 s | 32.0 % / 7.89 GiB | 1359 | 39.4 | 11 673 MiB | 9.6 GiB |
| two cards, tensor split | MTP | 19.8 s | 3.6 s | 80.9 % / 4.76 GiB | 1420 | 79.2 (238 drafts, 111 right) | 11 701 / 11 657 MiB | 7.1 GiB |
| two cards, tensor split | none | 18.9 s | 3.2 s | 88.3 % / 3.34 GiB | 1578 | 78.1 | 11 679 / 11 655 MiB | 5.5 GiB |
| two cards, tensor split | MTP | 20.3 s | 4.0 s | 80.9 % / 4.76 GiB | 1445 | 74.6 (11 drafts, none right) | 11 701 / 11 657 MiB | 7.3 GiB |
| the RTX 4070 alone | MTP | 15.9 s | 3.8 s | 24.6 % / 7.85 GiB | 1118 | 28.5 (162 drafts, 57 right) | 11 715 MiB | 9.7 GiB |

Ready is from the start of the process: the weights, the tiers filled from the usage profile,
the price of a step. On a story the block's drafts pay little on two cards, and on one card the
block's 256 experts take slots the model's experts had (2520 instead of 3280), and the decode
is 28 % slower: a drafter by default for such a file is not a pure improvement, so the 35B
drafts by default neither as a file nor as a model by name (`Named::mtp_by_default` false;
`ares setup` writes `drafters = none`), until a measurement at load decides. On short answers and
thinking the block drafted well: 107 to 129 tokens/s on two cards (`think-mtp`, load 1.5 to
3.2; 41 to 63 of 55 to 77 drafts right per answer), against a decode without drafts of 45 to
54 tokens/s at the first start of the model, whose tiers had only the warm-up text's experts.

## Images (2026-12-06)

`mmproj-F16.gguf` of the repository (27 blocks, `out_hidden_size` 2048) loads with
`--mmproj` and needs nothing new: the tower on device 0, 386.9 MiB of VRAM and 858.6 MiB of
page-locked RAM. An image of a red circle and a blue square, 448 x 336: "The image contains a
red circle on the left and a blue square on the right, both set against a white background."
and "Ich sehe einen roten Kreis und ein blaues Quadrat." (178 tokens of prompt at 334
tokens/s with the image).

## What production asks, on one card and on two (2026-12-06, branch `server/qwen4-35b-production`)

The suites of the server with the 35B (UD-Q4_K_XL) in place of the models they were written
for, release build, `--ram 8G`; loads 2-8 (other agents' work beside it), single runs.

- **The RTX 4070 alone** (`--devices 0`, the API suites with `--context 65536`): real_messages,
  real_responses, real_systemone, real_webui, real_tools and real_structured pass;
  `real_qwen4` passes all its tests; the prompt cache's test of a mixture passes.
- **Both cards** (tensor split): the same, but for `real_qwen4`'s test of drafts, whose replies
  with and without drafts parted at token 26 with the drafted token 0.304 nats below (the test
  allows 0.25; it passed on one card at 0.161). The router's test of a mixture passes (the 35B
  loaded, unloaded, loaded again, giving way to the 27B and back).
- **Four prompts at once** (`--parallel 4 --context 262144`, `real_qwen4`): 152522, 46928,
  22928 and 8925 tokens, each answered with its own fact (the longest from its first lines).
  On the 4070 alone they were answered after 110, 35, 16 and 6 s, at 1397, 1386, 1535 and 1847
  prompt tokens/s as the engine timed them; on both cards after 146, 47, 19 and 6 s, at 1050,
  1032, 1276 and 1676: slower on two cards. The stop took 0.63 and 0.93 s.
- **The prompt cache** (`real_cache`, a second turn of 9851 tokens, `--context 20480
  --parallel 2`), time to the first token on one card / two: cold 4477 / 6317 ms, from the
  cards 422 / 907, the same turn asked again (#161) 514 / 408 (99 / 0 rows replayed), after
  other conversations took the pool 285 / 264 (68 pages from the drive / 69 from RAM), after a
  restart 401 / 316.
- **Efforts**: started with `--reasoning-effort medium`, `/props` names low, high and xhigh;
  thinking on a train's duration took 105 bytes at `low` and 207-229 at `high`, `medium`
  (its default) and `xhigh`; `off` and `none` none.
- **The thinking is short.** On "Anna has 3 apples and buys 4 more" the 35B thinks one line
  ("Simple arithmetic: 3 + 4 = 7."), where the suites had asked for more than 40 bytes.
- **German.** Twice an English word stood in a German answer ("much stärker" on the 4070 alone,
  "Margareth Already auf" on both cards), as the experiments above found.

## The proposed production preset (2026-12-06)

`devices = 0,1`, `split = tensor`, `context = 262144`, `parallel = 4`, `kv = q8`, `ram = 16G`,
the model card's sampling, `reasoning-effort = high`, against `drafters = none` and `mtp`, A B
A B, served from a preset file as llama-swap starts it (the model loaded by the first request),
on both cards; loads 5.9-8.4. The first request includes the load, the tiers filled and the
price of a step measured. The decodes are 256 tokens of a story with thinking off; "thinking"
is an answer about a train's duration with the preset's sampling.

| Binary | Drafters | First request | Prompt 9637 tokens | Decode EN / DE | Thinking | VRAM 0 / 1 | RSS |
| --- | --- | --- | --- | --- | --- | --- | --- |
| this branch | none | 26.7 s | 895 tok/s | 58.8 / 72.7 | 75.4 | 11 709 / 11 651 MiB | 7.9-8.7 GiB |
| this branch | mtp | 55.4 s (the drafters written) | 1291 | 73.5 / 81.7 | 106.0 | 11 747 / 11 655 | 9.5-10.3 |
| this branch | none | 34.1 s | 1076 | 47.6 / 67.2 | 60.1 | 11 709 / 11 651 | 8.1-8.8 |
| this branch | mtp | 43.3 s | 1122 | 56.1 / 67.9 | 85.9 | 11 681 / 11 657 | 9.6-10.4 |
| speed35's, K and V in RAM | none | 40.5 s | 1085 | 48.1 / 63.5 | 60.2 | 11 681 / 11 651 | 7.8-8.6 |
| speed35's | mtp | 82.9 s (the drafters written) | 1029 | 70.8 / 75.8 | 107.5 | 11 755 / 11 655 | 9.2-10.1 |
| speed35's | none | 40.5 s | 1004 | 45.4 / 47.9 | 39.3 | 11 681 / 11 651 | 7.8-8.6 |
| speed35's | mtp | 60.0 s | 1303 | 85.2 / 88.1 | 107.4 | 11 755 / 11 655 | 9.2-10.1 |
| speed35's, `context = 524288` | none | 43.7 s | 1099 | 49.6 / 67.2 | 62.5 | 11 667 / 11 653 | 8.3-9.1 |

On both cards the MTP block drafted faster in every pair (prose +1 to +88 %, thinking +41 to
+173 %); on the RTX 4070 alone it did not pay (above). The proposed preset still says `drafters =
none`: these are single pairs at load 5.9-8.4, and on two cards the drafts test parted from the
plain reply 0.304 nats below (above) while how far plain parts from plain is not measured. Decode on
two cards here (45-73 tokens/s without drafts) is below the 75-78 of the table above (`--ram 8G`,
the model's own context, load 2-7): not settled at these loads. The stop took 1.1-1.2 s, once 15.3
s. The engine stays within `ram = 16G` at any context: K and V beyond VRAM (2.43 GiB at most for
262144 tokens) are booked inside it, above the tier of experts, which gives memory up; the
process's own memory comes on top. A full context with `parallel = 4` under the preset is not
measured; the processes here held 7.9-10.4 GiB with prompts of 9.6k tokens.

## The mixture pipeline on one card (2026-12-06, branch `model/qwen4-35b-speed`)

The owner's direction of 2026-12-06: the 35B runs through the mixture pipeline as Flash-Next
does, its K and V in RAM and its VRAM for the experts, and it must run on one card and on a
machine of 16 GiB of RAM and about 4 GiB of VRAM. Builds: `base` is main at 48d5eb29; `kvram`
has K and V in RAM and the lower slot floors (5cbc335c, e3c6dc08); `mtpfar` adds the MTP
block's K and V in RAM (764a01a3). Loads at the start of each run are given; another
project's builds and other agents' runs shared the machine and its drive, and a load below
1.5 was not reached.

**K and V in RAM: what a decode step pays** (`qwen4exp_run --devices 0 --cells 140000
--ram-gib 15 --rows 512 --decode-at 1000,32000,128000 --decode-steps 64 --breakdown`, the
RTX 4070 alone; `--ram-gib 15` holds every expert in VRAM or RAM, so no step waits for the
drive; 12:33 at load 8.0, and 12:40 at load 6.9 with `--near-pages 1`). Device time of the
attention per decode step, and the median step (two runs of 64 steps each):

| Context | Attention, K and V in VRAM | Attention, K and V in RAM | Step, in VRAM | Step, in RAM |
| --- | --- | --- | --- | --- |
| 1 000 | 0.35 ms | 0.76 ms | 16.6 / 16.6 ms | 16.6 / 15.1 ms |
| 32 000 | 1.07 ms | 2.23 ms | 15.6 / 15.4 ms | 17.6 / 18.6 ms (2.2 ms of n-gram rows from the drive) |
| 128 000 | 1.96 ms | 3.16 ms | 16.4 / 17.5 ms | 16.7 / 18.2 ms |

The attention reads the picked cells over the link: 0.4 ms more a step at 1 000 tokens and
1.2 ms at 32 000 and beyond, 2 to 7 % of a step. The tool reads its prompt in steps of 512
rows that read the far cells in place (32 000 tokens in 77.5 s against 43.1 s, 128 000 in
237 s against 110 s); the server reads a long prompt in passes that copy them into lent VRAM
once per layer, and its prompts were as fast as before (below).

**What the VRAM gives the experts** (the server, the RTX 4070 alone, `--ram 8G`): 3 440 slots
instead of 3 280 (+160, +4.9 %); the context's share of the bytes for slots fell from 1.51 GiB
(the indexer's keys of every page and K and V of 25 344 tokens) to 1.25 GiB (the keys alone).
Decode through the server at depth (`depth.sh`: a request that reads a log of 1k, 32k or 128k
tokens and writes 200 tokens, A B A B, 12:17 to 12:45, loads 9.2, 4.3, 2.0, 3.5):

| Build | 1k: prompt / decode tok/s | 32k | 128k |
| --- | --- | --- | --- |
| base (A1) | 294 / 40.0 | 2229 / 27.6 | 2089 / 15.6 |
| kvram (B1) | 94 / 7.7 | 2253 / 23.7 | 2091 / 16.3 |
| base (A2) | 305 / 15.0 | 1263 / 9.3 | 1965 / 16.2 |
| kvram (B2) | 315 / 21.0 | 2255 / 22.8 | 2085 / 16.6 |

At `--ram 8G` a third of the experts are on the drive, and the drive was shared: a request of
1k tokens read 4.7 to 11 GiB from it, and the same build decoded at 40.0 and 15.0 tokens/s.
These runs do not resolve the difference of the placement; at 128k, where both builds read
most of the cells from RAM (base kept the first 25 344 tokens in VRAM), they agree (15.6 to
16.6).

**A short turn after a long history** (review of 2026-12-06; `followup.sh`: a request reads the
log and writes 32 tokens, then three turns of the history and a new message of 320 to 429
tokens write 64 each; the RTX 4070 alone, `--context 262144 --parallel 1 --drafters none`;
base 48d5eb29 against the branch with the fixes of the review, A B A B). Such a turn's prompt
is not wide, so its steps run on the parts' own scratch and read the far cells in place:

| History | `--ram` | base: new prompt of a turn, ms | branch | Loads |
| --- | --- | --- | --- | --- |
| 30 437 tokens | 15G | 988, 818, 634; 760, 767, 714 | 1 032, 1 128, 936; 1 045, 1 121, 933 | 11.1, 7.2, 5.5, 4.1 (15:40-15:48) |
| 121 316 tokens | 8G | 6 581; 5 067 | 6 008; 5 250 | 3.0, 5.6, 9.6, 4.1 (15:49-16:20) |

After 30k tokens, where base had nearly all of the history in VRAM, a turn of 300 to 400 tokens
takes about 0.25 s more with K and V in RAM (1.03 s against 0.78 s on average, +32 %); its
decode is the same (47 to 55 tokens/s both). After 121k tokens base read most cells from RAM
too, and at `--ram 8G` the drive decides: the first turn is equal. The second and third turn
after 121k replayed all 121 344 rows of the history on both builds (no checkpoint near their
start was left), as a prompt read in passes: base 85.0, 80.9, 74.8, 76.9 s, the branch 71.7,
71.1, 71.8, 70.7 s. At `--ram 15G` the request of 121k tokens after the 30k conversation was
refused on both builds (507: the tier of experts held 12.96 GiB and gave none of it to the
K and V of the running request). Unload took 0.46 to 0.80 s in every run of both builds.

**The MTP block on one card** (`measure.sh`: the prompt of 9 637 tokens, then a story in
English and one in German of 256 tokens, greedy; the RTX 4070 alone, `--ram 8G`; build
`mtpfar`, `--drafters none` against `--drafters mtp` with the block in Q4, as the first load
chose it: 1.28 drafts of three right as it is, 1.28 in Q4, 1.17 in Q2; A B A B, 12:58 to 13:12,
loads 5.0, 8.1, 7.3, 4.9):

| Drafters | Slots in VRAM | Prompt tok/s | Decode tok/s, English / German | Drafts right |
| --- | --- | --- | --- | --- |
| none | 3 440 | 1364 | 32.3 / 41.7 | |
| MTP | 2 960 | 1101 | 35.2 / 40.7 | 78 of 182, 11 of 39 |
| none | 3 440 | 1365 | 39.3 / 46.8 | |
| MTP | 2 960 | 1160 | 31.5 / 41.3 | 4 of 12, 36 of 98 |

The block's K, V and keys took 720.4 MiB of VRAM for the model's own context (all pages) and
take 128.1 MiB in RAM's place now; the block costs the trunk 480 slots instead of 760. What
it still holds on the card: its 256 experts (432 MiB, resident: a link never waits for the
store), the embedding rows of every token a link can pick (272.8 MiB), K and V of page 0 and
the keys of every page (128.1 MiB), dense weights and buffers (84.7 MiB). On a story the
drafts pay less than those slots cost: decode is 7 % slower with the block (means 33.4 / 41.0
against 35.8 / 44.3) and the prompt 17 % slower. The block therefore stays off by default for
the 35B (`Named::mtp_by_default`). With `--ram 15G` (every expert in RAM) the block drafted
72 of 112 at 1k tokens of context (66.8 tokens/s) and 43 of 70 at 32k (41.0 tokens/s).

**Flash-Next and the 27B, before and after** (`measure.sh`, as above, both cards, the server's
defaults; Flash-Next is Swift's IQ2_XS with `--ram 8G`, the 27B UD-Q4_K_S with its MTP block;
`base` against `mtpfar`, A B A B, 13:1x to 13:45, loads 4.4 to 7.7):

| Model, build | Ready | Prompt tok/s | Decode tok/s, English / German | Slots in VRAM |
| --- | --- | --- | --- | --- |
| Flash-Next, base | 53.0 s, 33.6 s | 553, 639 | 19.6 / 28.4, 27.8 / 35.3 | 13 056 |
| Flash-Next, mtpfar | 36.4 s, 33.4 s | 667, 643 | 30.0 / 37.2, 27.9 / 35.1 | 13 248 |
| 27B, base | 97.1 s, 20.5 s | 1131, 1148 | 67.0 / 56.9, 68.7 / 55.0 | |
| 27B, mtpfar | 20.6 s, 20.5 s | 1144, 1151 | 70.9 / 54.3, 70.3 / 55.0 | |

The first run of each (A1) found the drive and the page cache cold. Flash-Next gains 192 slots
and decodes as before; its answers are the same up to near ties. The 27B is unchanged.

**The small machine** (a card of 4 GiB: `--vram 4G`; 16 GiB of RAM: `--ram 6G`, half of what
such a machine has available, and for the RTX 3060 the whole process inside
`systemd-run --scope -p MemoryMax=14G`). Before this branch the load was refused: the layers'
floor of slots (16 a layer: a row's picks and eight free) took 1.32 GiB of the 1.14 left, and
the indexer's keys of the model's own context (1.24 GiB) did not fit either. Now the floor is a
row's picks, the context is what the keys hold in half of the room above the floor, and the
RAM tier keeps a row's picks beyond VRAM:

| Card | Context | Slots in VRAM / RAM tier | Prompt | Decode tok/s | Read from the drive a token | VRAM | RSS |
| --- | --- | --- | --- | --- | --- | --- | --- |
| RTX 4070 (11:00, load 22.9, shared) | 104 448 | 320 / 5.89 GiB | 9 637 tokens at 22.6 tok/s, 343 GiB read | 6.6, 11.6 | 171, 91 MiB | 3 805 MiB | 6.1 GiB |
| RTX 3060 (13:27, load 4.4, shared) | 128 000 | 360 / 5.89 GiB | 847 tokens at 27.1 tok/s, 46 GiB read | 13.7, 14.7 | 59, 56 MiB | 3 867 MiB | 6.7 GiB |

It loads in 15 s, answers in German and English, and decodes at the drive's pace (about
0.7 to 1.0 GiB/s here): 70 % of the experts are on the drive. A prompt is the weak point: with
no VRAM to lend, a prompt is read in steps of 128 rows, and each step reads nearly every
expert of every layer (40 x 256 x 1.86 MiB) again: 36 to 55 MiB of the drive a prompt token. The
n-gram table is read row by row through a cache of 16 MiB, which `--ram` now counts.

**Where a decode step goes** (the measuring tool as above, the RTX 4070 alone, K and V in
VRAM, no expert on the drive; device time per step by kind, then the host):

| Model, context | Step (median) | Dense | Mixers | Experts | Attention | Recurrent | Host: launches / held back by the lead |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 35B, 1k | 16.6 ms | 5.68 | 3.99 | 5.32 | 0.35 | 0.50 | 1.3-1.9 / 4.3-4.8 ms |
| 35B, 32k | 15.5 ms | 5.68 | 4.01 | 3.82 | 1.07 | 0.50 | 1.8-2.0 / 3.7-3.9 ms |
| Flash-Next IQ2_XS, 1k (14:04, load 2.5) | 24.0-27.2 ms | 6.36 | 4.25 | 11.99 | 0.50 | 0.75 | 2.3-2.7 / 6.4-7.3 ms |
| Flash-Next IQ2_XS, 32k | 25.5-26.0 ms | 6.40 | 4.23 | 15.29 | 1.06 | 0.76 | 2.0-2.7 / 8.2-9.3 ms |

The dense weights (2.27 GiB) are read near the card's bandwidth (5.7 ms against 4.8 at
504 GB/s). The stream mixers are not: their 347 MiB of Q8_0 take 4.0 ms, 91 GB/s, a fifth of
the bandwidth; that is the largest cost a kernel could cut (about 3.2 ms, 19 % of a step). (Corrected on
2026-12-25: this said 644 MiB and 168 GB/s, which is their size in BF16.)
The experts are the 35B's eight picks of 1.86 MiB in each of 40 layers, and the CPU's share
where VRAM has no slot.

**llama.cpp at the same memory** (the CUDA build of ggml-org/llama.cpp#33626 in
`/var/tmp/ares-survey/src/llama.cpp-qwen4`, `llama-server -ngl 99 --n-cpu-moe N -dev CUDA0
-c 32768 --jinja -t 8`, thinking off, inside `systemd-run --scope -p MemoryMax=11G`: Ares's
`--ram 8G` holds a process of 9.6 GiB; the same `measure.sh` requests; 14:14 to 14:55, loads
5.1 and 6.8; `--n-cpu-moe 22` and `26` ran out of VRAM, at load and at the first request):

| Engine | Experts on the card | Prompt tok/s | Decode tok/s, English / German | Read from the drive a token | VRAM |
| --- | --- | --- | --- | --- | --- |
| llama.cpp, `--n-cpu-moe 40` (`-ot exps=CPU`) | none | 27.9 | 2.5 / 7.5 | 440, 20 MiB | 4 127 MiB |
| llama.cpp, `--n-cpu-moe 30` | 10 layers | 108.7 | 8.9 / 22.8 | 108, 36 MiB | 9 749 MiB |
| Ares, `--ram 8G` (mtpfar, above) | 3 440 slots | 1 364 | 32.3-39.3 / 41.7-46.8 | 13-18, 9-12 MiB | 11 719 MiB |

llama.cpp reads its experts through the page cache, which the cgroup holds to what is left of
11 GiB, so a prompt reads every expert from the drive again for each batch of 512 rows (353 GiB
for 9 653 tokens); Ares reads a prompt layer by layer in passes, and decodes from its tiers.

## The memory plan (2026-12-06, branch `model/memory-plan`)

Builds: `base` is main at 48d5eb29 (K and V of the first 26 368 tokens in VRAM, the prompt
cache's floor keeping one request's far pages from the tier); `r2` is 8397ef5d (every page but
page 0 in RAM, the floor without far pages (#200), the give-way that unlocks its places (#197),
a short prompt step after a history in RAM as a pass that copies the far cells to a loan (#195),
the context that follows the RAM). The RTX 4070 alone, UD-Q4_K_XL, `--parallel 1 --drafters
none`, `followup.sh` of the speed35 branch (a long prompt, then three turns of 320-410 new
tokens on the same history, each with a message of its own).

**The context follows the RAM** (`--devices 0 --parallel 1`, no `--context`, 17:39, loads 25-31,
`quiet.sh shared`; the model's own context is 1 048 576 tokens):

| `--ram` | Context | Why (the log) |
| --- | --- | --- |
| 8G | 385 024 | the RAM holds the K and V of 385 024 tokens: 3.90 GiB, half of the 7.81 GiB the engine may lock beside what it needs to run (the tier of experts can use 12.57 GiB) |
| 4G | 187 392 | the same at half of 3.81 GiB |
| 3G, `--context 262144` | 262 144, with a warning | its K and V take up to 2.66 GiB of 2.81, which leaves 160.9 MiB for the tier and the prompt cache |
| 2G, `--context 262144` | refused | K and V of 2.66 GiB, the engine may lock 1.81 GiB |

All loads answered.

**A short turn after a long history** (#195; A B A B, `quiet.sh exclusive`, `--ram 15G
--context 262144`, 18:09-18:31, loads 7.7, 4.1, 7.1 and 2.6 at the starts; the time of the
new prompt tokens, ms):

| Build | After 30 437 tokens: turns 1, 2, 3 | Decode tok/s |
| --- | --- | --- |
| base | 777, 746, 591 | 47-52 |
| r2 | 802, 738, 558 | 49-51 |
| base | 754, 749, 590 | 48-54 |
| r2 | 775, 730, 545 | 46-51 |

Equal: the speed35 branch (K and V in RAM, the turn's step reading the far cells over the link)
took 1 032, 1 128, 936 and 1 045, 1 121, 933 ms. The step of the turn now runs as a pass of one
micro-batch whose loan holds a copy of each layer's far cells.

**A request of 121 332 tokens after a 30k conversation** (#197): `base` ended it with a 507 in
both of its runs (the place chunks of its own prompt's checkpoints stayed locked after the
cache gave them up); `r2` answered it in both.

**What a next turn costs when the far pages rank below the tier** (#200). The 121 316-token
prompt alone, then three follow-ups, `--ram 15G` (18:37-18:52, `quiet.sh exclusive`, loads 4.6
and 7.0):

| Build | Follow-ups: found in the cache, time of the prompt |
| --- | --- |
| base | 121 363 tokens each, 944 / 986 / 783 ms |
| r2 | 42 368 / 42 496 / 42 496 tokens, all of them replayed (no checkpoint among them), 55.3 / 55.3 / 55.3 s |

At `--ram 15G` the tier of experts wants 14.1 GiB (every expert without a VRAM slot) and holds
12.96; the books at the trim after the prompt (`probe128.sh` with a build that logged them,
19:40): the limit 15.00 GiB, required 53.1
MiB, the far K and V 1.31 GiB of which the prompt cache's 1.23, the tier 12.96 GiB, the prompt
cache's places 189.3 MiB, and the cache's allowance 694 MiB: what the tier does not want. So the
cache keeps 380 of the 948 far pages and the history's last checkpoints go with the rest; the
follow-up computes 72-79k tokens again. At `--ram 20G` (the tier has all it wants) the same
follow-up found 121 363 tokens and took 1.2 s. Before #200 the floor kept the far pages of one
request from the tier, which therefore never grew to its want. With `--cache` the pages and
checkpoints that go are written to the drive and come back from there (host test
`follow_ups_of_one_history_beside_a_hungry_tier_come_back_from_ssd`).

## The MTP block in the tiers (2026-12-06, branch `model/mtp-mixtures`)

The block's 256 experts became a drafter's layer of the tiers (a link leaves out what VRAM does not
hold), its embedding rows went to page-locked RAM, and a mixture's first load with a setup weighs
the block against the model without it (`ares-server`'s drafters, `.pays` per setup). UD-Q4_K_XL,
the block kept in Q4 by the drafter choice of speed35, `quiet.sh exclusive` unless said, single
runs of `measure.sh` (a prompt of 9637 tokens, stories of 256 tokens in English and German, three
short answers of up to 32 tokens) in A B A B.

**What the block takes.** On the RTX 4070 alone (`--ram 8G`): dense weights 38.4 MiB, K, V and
keys 128.1 MiB, buffers 46.3 MiB, and 81 slots in VRAM and 74 in RAM of the tiers (a layer's share);
the tier of experts has 3240 slots in VRAM against 2960 with the block resident (speed35's build),
and the embedding rows (272.8 MiB) are in RAM. On both cards (tensor split) the block has 162 slots
in VRAM (`drafter_rounds` 2), the tier 8920 against 9160 without the block.

**Acceptance with links that leave out what VRAM does not hold.** On one card the first link was
right 12 of 42 in the first seconds of a server (tiers by the order of the start fill), and 294 of
530 (55 %) once the heat of the links had brought their experts into VRAM, against 240 of 470 (51 %)
with every expert resident (speed35, `mtpfar-smoke.log`).

**One card** (`--devices 0 --ram 8G`, decode drive-bound: 8 to 20 MiB a token from the drive):

| Run | Load | Prompt tok/s | Decode EN / DE | Short answers (ms) |
| --- | --- | --- | --- | --- |
| A1 default (the block kept) | 1.6 | 1162 | 34.9 / 39.5 | 806, 1508, 2140 |
| B1 `--drafters none` | 3.0 | 741 | 36.1 / 49.0 | 538, 1091, 1630 |
| A2 default (weighed again: none) | 5.3 | 1371 | 24.7 / 33.2 | 1135, 1618, 2916 |
| B2 `--drafters none` | 8.7 | 1340 | 40.1 / 44.5 | 563, 1029, 1633 |

The weigh on one card disagreed with itself: without a pass that warms each load, -61 % (the
second load found what the first had read); with it, +20.2 % for the answers (+9.7 % at the least,
8 texts) and prompts +15.7 %; a third time, at load 5-8, -10.7 % (-17.1 % at the least) and prompts
-24.4 %. A2 and B2 above are the same configuration (no block) and decoded 24.7 against 40.1 tokens/s:
on one card at `--ram 8G` a load's speed depends on what the drive's cache holds from the loads
before. Short answers were slower with the block in the one pair where it drafted (806 against
538 ms for "Paris"): the verdict now asks for short answers too.

**Two cards** (`--ram 8G`, tensor split, `--drafters mtp` against none, so that the trade shows; by
default the weigh left the block out):

| Run | Load | Prompt tok/s | Decode EN / DE | Short answers (ms) |
| --- | --- | --- | --- | --- |
| A1 `--drafters mtp` | 5.6 | 1289 | 86.2 / 80.8 | 129, 232, 428 |
| B1 none | 2.7 | 1540 | 74.9 / 74.1 | 125, 275, 518 |
| A2 `--drafters mtp` | 2.0 | 1424 | 91.3 / 84.2 | 131, 243, 434 |
| B2 none | 4.2 | 1554 | 77.5 / 76.3 | 128, 269, 508 |

The block makes answers 9 to 22 % faster and short answers as fast or faster, and prompts 8 to
17 % slower (the block writes its keys for every prompt row, and the tier has 240 slots fewer). The
weigh said the same: answers +31.0 % (+20.5 % at the least), short answers +19.5 %, prompts -8.4 %
(-6.8 % at the most): surely slower prompts, so the block was left out.

**The small machine** (`--devices 0 --vram 4G --ram 6G` on the RTX 4070, decode and prompts
drive-bound at 0.5 to 1.1 GB/s): the weigh kept the block (answers +10.5 %, +7.0 % at the least, 5
texts; prompts +10.0 % and short answers +1.0 %, both within a wide spread), and took 883 s at the
first load (two loads, each measured after a warming pass, at 7 to 11 tokens/s). The block has 8
slots in VRAM and 62 in RAM. One pair, loads 6-8: with the block a prompt at 41.5 tokens/s, stories
6.9 / 11.1, short answers 3265, 4871, 8915 ms; without it 44.4, 3.3 / 11.0, 2943, 4901, 7986 ms.
The second pair was not run (each run takes eight minutes here).

**llama.cpp's own MTP on the same texts** (#186; the CUDA build of the #33626 tree,
`--spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-n-min 3 --spec-draft-p-min 0`, three
drafts verified at every step, greedy, the block the file carries, `--n-cpu-moe 40` on the RTX 4070
in a 14 GiB memory cgroup, load 6-8): on the eight texts of the drafter choice, 830 of 2073 drafts
accepted, 1.20 drafts of three right a step; on the two stories 164 of 651 (0.75 of three). Ares on
the same eight texts, its drafts counted the same way at the first load (`.choice` of speed35's
models directory): 1.28 of three for the block as it is, 1.28 for Q4. llama.cpp drafts no better
with the block than Ares does, so the low rate of the second link is the model's block, not Ares's
chain. Its rate per position is printed at the trace level only, which this run did not have.

**What became of it (review, the same day).** None of the three setups showed the block on by
default and never slower: on one card the weigh did not agree with itself, on two cards it left the
block out for slower prompts, and the small machine has one pair. A step of the mixture is bound by
the host (12 to 14 ms of a 15 to 17 ms step are enqueueing), so what MTP is worth there shows only
after that is cut. So `Named::mtp_by_default` stays false for the 35B, and a mixture's file that
carries its block drafts with it only when asked; the weigh stays for Flash-Next, whose block drafts
by default. It now measures the block before and after the model without it (A B A, three loads)
and leaves the block out only where both pairs say so, and its verdict is kept per Ares version and
way of measuring. Its time per weigh was, with two measured loads: 159 to 194 s on one card, 60 s on
two cards and 883 s on the small machine; the third measured load adds one load and one
measurement.

## RadixArk's DFlash2 drafter (2026-12-07, branch `model/dflash2-qwen4`)

RadixArk/Qwen4-35B-A3B-Dflash2 (BF16 safetensors for SGLang, no licence stated; sha256 of
`model.safetensors` 50dd263e...3dc9d) converted by `tools/dflash-gguf.py`: BF16 764 MiB, Q8_0 411
MiB, Q4_K_M 229 MiB on disk (754, 401 and 219 MiB of weights), 30 s for the first two. It is the
DFlash2 of Inco AI's drafters but for one thing: its attention inside the block is causal.

**Against SGLang's computation.** SGLang's `models/dflash.py` and the worker's context keys and
values written out in numpy, on the safetensors (`tools/dflash-sglang-ref.py`), against Ares's CPU
reference on the converted BF16 file (`the_reference_computes_what_sglang_computes` in
`crates/model/tests/dflash.rs`; 40 rows of context, random taps and a random head of 4096 rows): the block's hidden
states 6.7e-6 apart, the 16 candidates of each of the 7 positions the same in the same order, the
selector's scores 2.8e-6 apart, the same drafts.

**On the device against the reference** (`tests/dflash.rs`, the RTX 4070): BF16 0.13 % after five
layers and every draft the same; Q8_0 1.6 %, every draft the same; Q4_K_M 1.7 %, the walks parted
at position 4 at a near tie (the device's pick had 0.848 of the share of the reference's).

**Drafts right at the first load** (the server's eight questions, one card, `--ram 8G`): 0.93 of
three as it is (± 0.07, 678 chains), 0.96 in Q4, 0.81 in Q2; the drafter as it is was kept. On the
same build the MTP block measured 0.90 (± 0.05) as it is, 0.88 in Q2 and 1.16 (± 0.09) in Q4, which
was kept: the kept MTP block drafts about a quarter more right than the kept DFlash drafter (1.16
against 0.93). With the build of "The MTP block" above, the block measured 1.25.
RadixArk measured an AL of 4.35 in SGLang (T=1, NVFP4 target): whether the mean of the four
streams is what the drafter was trained on is not known (its capture is in a branch of SGLang
this survey does not have), and these numbers do not decide it.

**The tap (2026-12-30, #544).** Since the drafter landed (2026-12-07, branch
`model/dflash2-qwen4`), Ares gave it the mean of the four hyper-connection streams before each
target layer. The 35B drafters (RadixArk's and incoai's) were trained on the mixed attention input
instead (llama.cpp#33695, commit 6d44fea7e); since this date the 35B's drafter reads that by
default, while Flash-Next's keeps the mean. Measured with the mean, and so stale: the drafts right
at the first load (0.93 of three as it is, 0.96 in Q4, 0.81 in Q2) and the Q4 and Q2 forms and the
"as it is" choice kept from it; the DFlash counts of "Drafts change no token" (118 drafts verified
and 45 accepted on one card, 31 and 14 on two) and the DFlash and MTP-and-DFlash rows of the speed
table below.

**The drafter on the card** (the ledger at the load, one card; the scratch and the ring are the
same for every type): weights 753.9 MiB as it is (BF16), 212.3 MiB in Ares's Q4 and 124.0 MiB in
its Q2, beside 658.2 MiB of scratch, 40.2 MiB of keys and values of the last window and 0.3 MiB of
step records; in all 1452.6, 911.0 and 822.7 MiB. Q4_K_M (219 MiB of weights as the loader counts
them) was checked on the device but not loaded by the server: about 918 MiB with the same scratch.
Q3: Ares writes none of a drafter (only Q4 and Q2), and the converter makes none.

**Drafts change no token** (`real_qwen4`, `qwen4_35b_drafts_with_radixarks_dflash_drafter`): one
card, 118 drafts verified and 45 accepted, the replies parted at token 3 (" is" / " uses", 0.408
nats behind without drafts, two replies without drafts differing by up to 2.166 before); two
cards, 31 and 14, parted at token 3 (0.269 behind, noise 1.855). As with the MTP block, a near tie.

**Speed on one card, under load: not A/B-grade** (`measure.sh`: the prompt of 9 637 tokens, then 256
tokens of an English story, a German story and a Python function, greedy, thinking off; the RTX
4070, `--ram 8G`; the drafter as it is, BF16; A B A B with every run in its own exclusive hold). The
machine was never quiet: the loads at the start of the runs were 1.8 to 9.0 (the rule is below 1.5),
the 15-minute averages up to 92, with other agents' builds between the runs. The spread inside a
cell is as large as some differences between cells (MTP's English 18.0 and 29.5, DFlash's prompt 400
and 685). The first MTP run (its values marked *) was the first load of the MTP block: it wrote Q4
and Q2 and measured four loads before it was ready (427 s), so its prompt rate (435 against 1208) is
that state and not MTP's. The table says what ran; it does not say what pays. A rerun at a load
below 1.5 with the drafters' first loads done beforehand is owed.

| Drafters | Prompt tok/s | Decode tok/s, EN / DE / code (drafts accepted of verified) |
| --- | --- | --- |
| none | 1255, 1366 | 39.2, 38.1 / 49.8, 44.4 / 32.5, 27.2 |
| MTP | 435*, 1208 | 18.0* (32/252), 29.5 (1/13) / 25.0* (21/152), 45.7 (63/142) / 13.2* (50/362), 24.3 (83/340) |
| DFlash | 400, 685 | 24.5 (6/29), 29.9 (18/28) / 35.3 (1/13), 39.3 (1/17) / 19.8 (64/249), 20.8 (87/198) |
| MTP and DFlash | 497, 509 | 26.7 (37/127), 24.3 (61/196) / 31.4 (55/343), 37.3 (53/205) / 18.2 (85/235), 18.7 (87/226) |

The drafter costs the card 754 MiB of weights, 658 MiB of scratch and 40 MiB of ring (3 040 slots
for experts against 3 920 without a drafter, 3 760 with the MTP block, 2 920 with both), and a
prompt is no longer read layer by layer (the drafter reads taps of every step), which would cost
the prompt, as the table hints. Whether its drafts pay that back on one card these runs do not
decide: every decode with it was slower than without, but under the load above; with acceptance as
low as at the first load, it is not likely.

## The rest of the memory plan (2026-12-07, branch `model/memory-plan-rest`)

The 35B `UD-Q4_K_XL` on the RTX 4070 alone (`--devices 0 --ram 14G --parallel 1`), the server,
prompts of 30 453 and 121 332 tokens (`/var/tmp/ares-memrest/unload.sh`); other agents' builds
loaded the machine (loads 4 to 120 at the starts).

**Near pages measured at load** (#195 option (b)). What the load measured and decided, one line
per load (`plan: near pages of K and V`):

| Load | A cell from RAM, per layer | An expert's upload (2.0 MiB) | A page in RAM, a row | Its VRAM as slots, a row | Pays up to | Near pages |
| --- | --- | --- | --- | --- | --- | --- |
| 1 (two rounds) | 77.0 ns | 104 us | 98.5 us | 2.2 us | 93 042 tokens | 726 |
| 2 (two rounds) | 144.7 ns | 149 us | 185.2 us | 3.1 us | 122 294 tokens | 955 |
| 3 (two rounds) | 87.8 ns | 104 us | 112.4 us | 2.2 us | 106 535 tokens | 832 |
| 4 (two rounds, 1M context) | 82.6 ns | 103 us | 105.8 us | 2.1 us | 101 298 tokens | 791 |
| 5 (two rounds, 1M context) | 60.5 ns | 86 us | 77.4 us | 1.8 us | 88 979 tokens | 695 |
| 6 (two rounds, 1M context) | 68.1 ns | 91 us | 87.1 us | 1.9 us | 94 635 tokens | 739 |
| 7 (three rounds) | 64.8 ns | 85 us | 83.0 us | 1.8 us | 96 032 tokens | 750 |
| 8 (three rounds) | 71.2 ns | 84 us | 91.2 us | 1.8 us | 106 383 tokens | 831 |

Other agents' builds ran beside every load (the machine's load 4 to 120): where the link and the
host's memory were busy both prices rose (load 2), the cell's more than the upload's.

The 77 ns a cell and layer agree with the attention measured in the tool on 2026-12-06 (1.2 ms
more a decode step past 32k tokens: 2 048 cells x 10 layers x 59 ns). A page read whole costs a
decode row 43 to 60 times what its VRAM spares as expert slots (0.8 slots, each picked 8 times in
256), so a page in VRAM pays up to 89k to 122k tokens of a sequence, and some 700 to 950 of the
first pages stay near: 0.9 to 1.2 GiB of the 8.6 GiB for slots on this card. The count varies by
about a third between loads on a busy machine; the measurement takes 21 to 576 ms. Whether the
count is faster than page 0 alone in decode and in a short turn after a history is owed an A B A B
(`/var/tmp/ares-memrest/testing-owed.md`).

**What an unload leaves in RAM** (the 2.25 GiB on the RTX 4080 tester). Three loads and unloads of
one server, `--context 262144`, then two at `--context 1048576`, then one with
`MALLOC_ARENA_MAX=2`:

| Run | After each unload (14.0 to 14.3 GiB loaded) | Where |
| --- | --- | --- |
| 262 144, three cycles | 614, 665, 617 MiB | anonymous mappings of 61 to 128 MiB, each 20 to 60 MiB resident: glibc's per-thread arenas |
| 1 048 576, two cycles | 569, 589 MiB | the same |
| 1 048 576, two arenas | 591 MiB | 496 MiB in `[heap]`: the same memory, in the main arena |
| 262 144, `malloc_trim(0)` after the unload (the fix), two cycles | 71, 58 MiB | |

It is memory the engine's threads freed and the allocator kept (a heap of 64 MiB per thread that
allocated, of which only the free top is given back), reused by the next load. It does not follow
the size of the pool (`--context`), but it does follow the longest prompt (review 1 of the branch,
06:46, `--ram 16G --context 1048576 --parallel 1`, the build with the trim, whose unload line now
says what the trim gave back): after one prompt of 220 940 tokens the trim gave back 2.41 GiB and
2.62 GiB in two loads of one server, 79.7 and 69.0 MiB stayed (17.67 and 19.02 GiB before the
unload). That is the size of the 2.25 GiB the RTX 4080 machine kept after two prompts of 256k at
`--ram 36G` (attributed, not measured there: `testing-owed.md`); it is no leak, as the next load
reuses it and the trim gives it back. A prompt of about 279k tokens at the same settings ended in
`CUDA_ERROR_ILLEGAL_ADDRESS` between 255k and 279k tokens in both builds tried (744 and 46 near
pages), after which the process could not open the device again; not looked into on this branch
(testing-owed: a bisect against main). The unload now gives it back
(`malloc_trim(0)`, `Loaded::unload`). The engine stopped in 1.1 to 5.2 s in the runs before the fix
and in 4.5 and 5.1 s with it (the stop joins the threads of a model that has just answered; the
trim is not seen in it); the loads took 6.2 to 18.4 s.

**Near pages with a miss priced where it is served from** (review 1 of the branch, 06:33, RTX 4070
alone, load 4 to 6; one load each, `--parallel 1 --drafters none`). The rule now prices a miss of
the slots as an upload plus, for the share of the tier's want the RAM does not hold beside the
K and V of the context, a read from the drive (measured on the model's file, 32 MiB at random
places), and leaves the keys of the context wanted their room at the share they are fitted with:

| `--ram`, context | Tier holds | Drive (measured) | A miss | Its VRAM as slots, a row | Pays up to | Near pages |
| --- | --- | --- | --- | --- | --- | --- |
| 8G, 262 144 | 40 % | 995 MiB/s, 32 ms | 1296 us | 27.0 us | 6 153 tokens | 48 |
| 15G, 262 144 | 94 % | 1.12 GiB/s, 28 ms | 191 us | 4.0 us | 41 361 tokens | 323 |
| 15G, its own (735k) | 53 % | 1.01 GiB/s, 31 ms | 983 us | 20.5 us | 8 156 tokens | 63 |
| 16G, 1 048 576 | 37 % | 1.02 GiB/s, 31 ms | 1281 us | 26.7 us | 5 906 tokens | 46 |

A cell from RAM cost 62.8 to 63.6 ns a layer and an upload 86 us, as before; the count now follows
the RAM: at `--ram 8G`, with 2 268 experts (4.56 GiB) on the drive, 48 pages instead of about 740.
The tier's share is taken with the K and V of the whole pool in use (the worst case for the tier),
so at 262 144 and `--ram 15G` 6 % of the want counts as on the drive although a short context
leaves the tier all of it. Each load answered a short question (51 tokens/s at `--ram 15G`, 15.7
at `--ram 8G`).

**The floor of two places and the near pages together** (the final build of the branch, RTX 4070
alone, `followup.sh`, `--ram 15G --context 262144 --parallel 1 --drafters none`, 05:10 at load 35
with the branch's host checks building beside it, so the times are not a comparison): after the
30 453-token history three follow-ups of 320 to 410 new tokens each found 30 484 tokens in the
cache and replayed nothing, in 1.27, 2.51 and 1.56 s; decode 29.7 to 30.9 tokens/s. 747 of the
first pages were near (65.8 ns a cell, 87 us an upload).

**A control group's limit** (`systemd-run --user --scope -p MemoryMax=14G`, no `--ram`,
`--context 65536`): the RAM line says "at most 14.00 GiB for the engine (the memory limit of the
control group the server runs in ...)", with 13.81 GiB available in the group; a request answered,
and the stop left 79.0 MiB of the process in RAM (13.14 GiB before).

## The indexer's selection as a list (2026-12-07, branch `model/past-262k`, #236)

`ares_q4_select` keeps a row's picks as a list of `top_k / block + 2` block numbers instead of a
bitmap of every block (the bitmap ended at 262 144 cells and caused #236). A first comparison of
the kernel alone, under the shared GPU lock at a load of 8 to 20, **not** a timing run by the
rules (`quiet.sh exclusive`, load below 1.5): the scratch test
`/var/tmp/ares-ctx262/work/timing_test.rs` (256 rows of one launch, RTX 4070, A B A B, main's
kernel at c2b5447b against the branch's):

| Cells of a row | Main | Branch |
| --- | --- | --- |
| 8192 | 0.037 to 0.042 ms | 0.040 to 0.043 ms |
| 65 536 | 0.136 to 0.15 ms | 0.133 ms |
| 262 140 | 1.21 ms | 1.30 ms |

Main's kernel cannot run a row past 262 144 cells at all. At 262 140 cells the branch was 8 %
slower; the kernel uses 40 registers and 2 KiB of shared memory, so 6 blocks fit on an SM
instead of main's 5, and the scores of more rows compete for the 36 MB of L2. With the shared
memory padded to 20 000 bytes (about 4 blocks per SM) the same launch took 0.586 ms. The select
is about 5 % of a prompt row at 262k. Whether the slowdown at 8192 and at 262 140 cells is real
is open until the exclusive A/B on both cards (`testing-owed.md` of the branch); the bound of
the rows in flight by the L2 is a follow-up issue.

## Misses read where they lie in RAM, and where a decode step's time goes (2026-12-07, branch `model/mixture-decode-overhead`)

The 35B `UD-Q4_K_XL` on the RTX 4070 alone (PCIe 4.0 x16), `--ram 15G` (`--ram-gib 15` in the
tool): VRAM holds 4 120 to 4 520 of the 10 240 experts and the RAM tier nearly all the rest, so few
misses come from the drive. Builds: `base` is main at c2b5447b, `far` the branch (#219, the misses
read in place).

**What the load measured** (`experts in RAM on CUDA0: ...`, the probe of `price_in_ram`): one
expert of 1.81 MiB read where it lies costs a layer of one row 96 to 108 us; served over the link,
the kernels waiting while the host uploads it once it sees the step there, 78 to 79 us (its upload
alone 79 to 81 us); the CPU's job of it 94 to 174 us (110 at load 1.5). The kernels read host memory
at about 19 GB/s where the copy engine does 23 to 24 GB/s, so the load keeps uploads and the CPU on
this card. Under the load of other agents' builds (16 to 29) the numbers rose to 182 to 186 us in
place, 126 to 132 us over the link and 2 101 to 3 159 us on the CPU: the CPU's share of the misses
is what suffers most from a busy machine.

**The tool, A B A B of the same build** (`qwen4exp_run --in-ram off|on`, decode at 1 000 tokens, 64
steps, 11:52-11:54, loads 1.4 to 6.8): 15.14 and 14.04 ms a step with uploads and the CPU, 14.39 and
14.44 read in place. Read in place the waits for misses from RAM are gone (3.84 / 2.19 ms a step
summed over layers, of which 0.18 / 0.17 the CPU's and 0.83 / 0.77 the uploads', against 1.01 /
0.97 ms, all of it the drive's), but steps whose misses all came from RAM took 13.84 to 13.91 ms
against 13.44: the 10 to 11 misses of a step cost the device more in place than the host's uploads
and the CPU cost the step. In the tool the host is ahead of the device: of 11.3 to 12.8 ms "enqueue"
a step, the launches are 1.1 to 1.5 ms, "held back by the lead" (waiting for the device) 3.7 to
4.8 ms, and the store's work served inside those waits the rest.

**The server, A B A B** (`--devices 0 --ram 15G --context 140000 --parallel 1 --drafters none`,
a warm-up, then for each of a 1k, 32k and 128k prompt the prompt alone and the same prompt with a
story of 256 tokens; 12:17-12:29, loads 1.4 to 3.5 at the starts; tok/s):

| Build | Decode at 1k | 32k | 128k |
| --- | --- | --- | --- |
| base (pair 1) | | | 51.40 |
| far (pair 1) | 63.55 | 58.66 | 52.43 |
| far (pair 2) | 64.05 | 59.78 | 52.02 |
| base (pair 2) | 63.52 | 60.01 | 52.58 |

The base of pair 1 lost its 1k and 32k lines (the script kept the last 40 lines of its output only),
so at those depths this table is B A only; the runs after the review's fixes below are A B A B.
The two builds decode alike: the branch reads nothing in place on this card. The step profile says a
step of one row took 15.1 to 16.8 ms at 1k, 16.5 to 18.0 at 32k and 18.8 to 19.7 at 128k, of which
the device thread spent 12.1 to 15.8 ms "recording" and 3.0 to 4.0 "waiting". The "recording" is the
enqueue call, which includes the wait for the lead and the store served inside it, as in the tool:
it is no measure of the host's own work, and the issue's reading of the RTX 4080 tester's profile
(12 to 13 ms of host recording in a step of 15 to 16 ms, "the host is busy the whole step") does
not hold here: the device is busy. The decode beats 40 tokens/s at every depth on this card with the
RAM tier holding the experts; the tester's 47 to 59 tok/s had 6.8 ms of waits for misses a step,
which the reads in place are for (testing owed there).

**Again after the review's fixes, against main at 3f7d051d** (`far2` the branch at d3afa542,
`main` origin/main, the same flags and requests; 14:01-14:12, loads 1.38 to 1.49 at the starts of
the holds; tok/s):

| Build | Decode at 1k | 32k | 128k |
| --- | --- | --- | --- |
| main (pair 1) | 71.72 | 59.39 | 51.04 |
| far2 (pair 1) | 63.54 | 59.05 | 52.52 |
| far2 (pair 2) | 64.07 | 58.69 | 52.08 |
| main (pair 2) | 64.11 | 58.91 | 52.08 |
| main, far2, far2, main (1k only) | 64.13, 68.75, 71.76, 75.01 | | |

At 1k both builds come out at 64 or at 69 to 75 tok/s, in no order of build: the spread of a 1k
decode of 256 tokens on this card, which a single pair cannot attribute. At 32k and 128k they are
within 0.7 tok/s of each other. The load chose uploads and the CPU in every run of the branch (98 /
97 us in place, 78 to 79 us over the link). So the branch is no slower than main on the 35B here,
and no faster: nothing of it is on this card's path.

**Flash-Next, A B A B against main** (IQ2_XS on both cards, `--ram 8G --context 16384 --parallel 1
--drafters none`, decode of 128 tokens at 1k; 14:13-14:21, loads 1.44 to 1.47 at the starts of the
holds): main 29.33 (the first run, its file not yet in the page cache: 3 293 MiB from the drive),
54.45 and 52.33 tok/s; the branch 47.74, 52.53 and 58.37. Each run's speed follows what it read from
the drive (182 to 551 MiB), not the build. The load chose uploads and the CPU on both cards: 59 us
in place against 53 over the link on the RTX 4070, 542 against 429 on the RTX 3060 (1.44 MiB an
expert). Since the review the kernels of a device that does not read in place get no table of
experts in RAM, so their waits are main's.

**With the MTP block** (the branch, the same requests, 12:40-12:49, loads 1.2 to 2.0 at the starts;
the first load chose the drafter as it is, 1.11 drafts of three right, in 149 s):

| Drafter | Decode at 1k | 32k | 128k | The 128k prompt |
| --- | --- | --- | --- | --- |
| none (pairs 1 and 2) | 63.5 to 64.1 | 58.7 to 60.0 | 52.0 to 52.6 | 1 218 to 1 220 tok/s (10 111 tokens), 1.4 GiB from the drive |
| the block of the model file (`mtp`) | 79.06 (93 of 169 drafts) | 64.24 (83 of 174) | 57.90 (87 of 138) | 178.7 tok/s, 8.3 GiB from the drive |
| unsloth's `mtp-Qwen4-35B-A3B-Q8_0.gguf` | 73.07 (80 of 173) | 68.28 (83 of 174) | refused: 507, `--ram 15G` had no room for the request's K and V | |

So the block decodes 7 to 24 % faster at every depth, and a long prompt beside it is read 6.8 times
slower, the drive reading the tier's experts again (#192: the block follows every prompt row eight
to a launch, and its slots are taken from the tier). One pair each, not A B A B: an indication, not
a verdict; `Named::mtp_by_default` stays false for the 35B.

**The down matrix into the L2 cache ahead of the down kernel** (tried and left out): the gate and up
kernel issued `prefetch.global.L2` for the down matrix of an expert it read in RAM. Steps whose
misses all came from RAM took 13.84 ms read in place with it, as without (13.34 ms with uploads and
the CPU; tool, 13:06, load 1.4).

## The stream mixers' read, two to four times faster (2026-12-07, branch `cuda/mixer-bandwidth`, #193)

The two launches of a mixer read (`ares_q4_read_down`, `ares_q4_read_up`) took 4.0 ms of a
13.7 ms decode step of the 35B on the RTX 4070 (`qwen4exp_run --breakdown`): 83 reads a step,
each of 4.5 MB in Q8_0 (four streams of 2048, rank 256; `down` and `inject` are one tensor of
260 rows, so `inject` is Q8_0 and the first launch ran the read that decodes by the type at run
time). Three things held it to a sixth to a third of the bus (Nsight Compute, `nsys`):

- the first launch had 40 blocks of 640 threads, a row of `down` read per thread at 2-byte
  alignment, a byte at a time;
- the second launch had a thread per row of `up`: each load instruction touched 32 rows, 32
  times the L1 traffic of its bytes;
- every row of a step was a block row of its own (grid y), so a window of drafts read the
  weights once per row: 8 rows took 4 to 8 times one.

The read now copies its weights into shared memory with 16-byte `cp.async` copies, as many of a
block's rows at once as its share of the multiprocessor holds, decodes them there (four values
of a sub-block at a time for the inlined types) and multiplies every row of the step with them;
the first launch has as many blocks as the device keeps at once (the driver's occupancy). What
was tried and dropped, by `mixer_read_bench` on the 4070 (35B shape, one row): more tiles than
fit at once (x2 to x8: 0.5 to 2 us slower), all of a tile's rows in flight (no gain over two
stages), an L2 prefetch of `up` by the first launch (19.7 against 19.4 us for the pair), 512
threads in the second launch (worse for one row). Two things cost speed until found: holding
eight rows in registers (172 registers, which left 256 threads a block and sent the launch to
the run-time decoder), and a branch for the write alone in the read (80 to 88 registers). A
kernel for one row and one for several are separate instantiations, and the compiler fused
their multiplies and adds differently, so a draft window gave other bits than single rows
(caught by `qwen4exp_runtime`'s draft tests); the dot product names its fused multiply now.

**The read alone** (`examples/mixer_read_bench.rs`, main 3f7d051d against the branch, us for the
two launches, the bench walking a pool larger than L2 so every launch reads memory; 20:2x,
shared lock):

| Shape, type | Rows | RTX 4070 main | branch | RTX 3060 main | branch |
| --- | --- | --- | --- | --- | --- |
| 35B (4 x 2048, rank 256), Q8_0 | 1 | 51.7 | 20.0 | 89.5 | 31.1 |
| | 4 | 115.1 | 34.9 | 242.3 | 59.8 |
| | 8 | 179.1 | 55.8 | 431.4 | 95.4 |
| 35B, Q4_K (UD-IQ2_XXS's `up`) | 1 | 62.7 | 17.0 | 120.1 | 34.5 |
| 35B, Q5_K (UD-Q4_K_XL's MTP block) | 1 | 73.4 | 21.1 | 132.7 | 38.3 |
| Flash-Next (4 x 2560, rank 320), BF16 | 1 | 39.9 | 36.7 | 72.6 | 55.4 |
| | 4 | 92.4 | 60.7 | 220.5 | 101.8 |
| Flash-Next, F32 | 1 | 76.6 | 62.5 | 111.9 | 93.1 |

A Q8_0 read of the 35B is now 223 GB/s of the 4070's 479 (47 %) and 143 of the 3060's 360 (40 %);
Q4_K alone 139 and 68. A launch of 2.2 MB has a fixed cost of about 4 us (the launch, the norm's
reads before the weights, the tail), so the two launches of a read spend about 8 of their 20 us
outside the weights' traffic. BF16 and F32 reach 358 and 419 (75 and 87 %).

**What is left of #193.** The issue's goal, a read that costs near what its bytes cost (0.6 ms a
token on the RTX 5060 Ti, A B A B with UD-IQ2_XXS and UD-Q4_K_XL), is not reached for Q8_0: on
the 5060 Ti the 35B's read takes 19.5 us, 80 reads a token are 1.56 ms. The rest is the fixed
cost of two launches, the second of only `n / 32` = 64 blocks. Its levers, neither built here:
one launch per read (`up` needs every block's sums of `down`, so a wait over the whole grid), or
`read_up` as a programmatic dependent launch that stages its weights while `read_down` ends
(9.0 and later only; on the RTX 4070 and 3060 the wait compiles to nothing; Basalt's
`pdl.hpp`, `dev/studies/basalt.md` item 4). UD-IQ2_XXS was not run (the file is not on this
machine; its `up` is the Q4_K row of the table above).

**In a decode step** (`qwen4exp_run --devices 0 --ram-gib 15 --cells 8192 --decode-at 1000
--decode-steps 64 --breakdown`, the 35B UD-Q4_K_XL on the RTX 4070, `quiet.sh exclusive`, A B A
B, loads 2.2 / 5.7 / 6.8 / 7.7 at the starts): Mixers 3.99 and 4.00 ms a step on main, 1.80 and
1.79 on the branch; the median step 13.72 and 14.02 ms against 11.41 and 11.66 (68.6 / 66.7
against 82.0 / 79.6 tokens/s at 1 000). Dense, Recurrent and Attention are unchanged (5.68,
0.50, 0.35 ms).

**The server** (`srv.sh`: a warm-up, then per depth a prompt-only request and the same prompt
again with 256 tokens to decode; `--ram 15G --context 140000 --parallel 1 --drafters none`,
`quiet.sh exclusive`, the load below 1.5 at the start of each pair, tokens/s of the decode at
about 1 000 / 32 000 / 128 000 tokens of context):

| Cards | Pair | main | branch |
| --- | --- | --- | --- |
| RTX 4070 | 1 (18:03) | 67.17 / 57.74 / 49.89 | 73.69 / 68.55 / 59.70 |
| | 2 (18:16) | 63.48 / 59.84 / 51.78 | 72.86 / 67.32 / 59.65 |
| both, tensor split | 1 (18:26) | 76.29 / 71.20 / 62.78 | 92.41 / 23.90 / 31.52 |
| | 2 (19:05) | 78.44 / 69.89 / 63.39 | 91.26 / 82.09 / 71.75 |
| | 3 (19:27, branch first) | 78.36 / 70.65 / 62.12 | 92.45 / 82.67 / error |

One card decodes 10 to 15 % faster at 1 000 tokens (the step is bound by the host's enqueue
there, 10.8 of 13.5 ms) and 12 to 20 % at depth; two cards 16 to 21 % at 1 000 and 13 to 17 %
at depth. Prompts and loads are unchanged (128k prompt 1168 to 1224 tokens/s on one card,
loads 3.0 to 4.9 s). Two runs of the branch on two cards are not understood:

- pair 1 decoded at 32k and 128k at a third of its speed (41.8 ms a token, the host's
  recording 35 to 40 ms of it);
- in pair 3 the step after the 121 343-token prompt, with the prompt in the cache, gave a logit
  that is not finite ("the sampler reported status 0x3") and the engine went down.

Four more runs at 128k on two cards (two of each build, loads 22 to 58 from other agents) gave
no error (branch 18.0 / 31.7, main 15.5 / 33.5 tokens/s), and the tool on both cards at 120 000
tokens of context read in steps of 512 rows decoded sane text (17.8 ms a step). So: one error in
five deep runs of the branch on two cards, none in five of main.

The repeat (23:33 to 23:58, five pairs at 32k and 128k on two cards, the order alternating, each
pair started at a load of 0.61 to 1.24; `runs/fix1.out`) gave no error and no slow run:

| Pair | main 32k / 128k | branch 32k / 128k |
| --- | --- | --- |
| 1 | 70.32 / 62.34 | 81.83 / 72.25 |
| 2 (branch first) | 69.88 / 61.92 | 81.98 / 71.25 |
| 3 | 70.13 / 62.68 | 81.72 / 71.33 |
| 4 (branch first) | 71.03 / 62.65 | 82.47 / 72.42 |
| 5 | 70.88 / 63.80 | 82.50 / 71.91 |

So one error in ten deep runs of the branch, none in ten of main, and the branch 16 to 17 % faster
at 32k and 14 to 15 % at 128k in every pair. The error is not explained; it did not come again.

**Flash-Next** (IQ2_XS, its mixers BF16; `qwen4exp_run --ram-gib 8 --cells 8192 --decode-at 1000
--decode-steps 48 --breakdown`, `quiet.sh exclusive`, A B A B): on the RTX 4070 alone (20:42, loads
1.4 to 8.9) Mixers 4.26 and 4.26 ms a step on main, 3.94 and 3.94 on the branch, the median step
34.96 / 33.76 against 34.17 / 33.10 ms (the drive bounds it at 8 GiB); on both cards (20:17, loads
1.5 to 7.9) the median step 18.69 / 17.88 against 16.91 / 17.78 ms (the mixer's phase there
includes the wait for the worker, 7.8 to 9.6 ms on both builds). The loads at those starts were
above the gate of 1.5, and the steps differ by less than their noise there, so these runs show
the tool's device time no slower, not the server's speed. The server (`srv.sh` with Flash-Next,
`--ram 8G --context 40000 --parallel 1 --drafters none`, decode tokens/s at 1 000 / 25 000 tokens
of context, two pairs each, main first, pairs started at loads 0.62 to 1.21; the drive's reads
raise the load during a run):

| Cards | main | branch |
| --- | --- | --- |
| both | 33.84 / 17.10, 31.18 / 22.80 | 32.18 / 21.33, 31.56 / 21.78 |
| RTX 4070 | 5.16 / 4.51, 5.02 / 4.55 | 5.21 / 4.53, 5.22 / 4.60 |

The drive bounds both: on one card a decode of 256 tokens reads 45 to 80 GB from it, on two 3.3
to 25 GB (the first run's 32k read the most, 24.9 GB). Within that noise the branch is not slower.
The 27B runs no
mixer; the branch changes no kernel of it (a launch's arguments are up to 24 slots instead of 16).

On the RTX 5060 Ti of the test machine (sm_120, 36 multiprocessors) the read of the 35B's shape
takes 19.5 us for Q8_0 (27.1 + 16.4 us before, measured by the tm35 work) and BF16 of Flash-Next's
38.8; `tests/q4.rs` and `qwen4exp_device` pass there.

**The dense part** (main's trace, 30 decode steps): the products of 4.5 to 17.8 MB run at 422 to
424 GB/s (89 % of the 4070's 479) and the head (417 MB of Q6_K) at 473; what is slow are the
launches of 1.1 MB and less, bound by their latency: the shared expert's gate and up (512 rows,
4.25 us each, 262 GB/s) and attention's K and V, 102 a step; 61 products of 64 rows or fewer
(3.5 us); the shared expert's scalar gate (one F32 row, 4.74 us, 41 a step). Together about 0.9
ms a step for some 140 MB. A fusion of the shared expert's launches (its gate, up and scalar
gate in one) is the next lever there; not built here.

## The stream mixers' read in one launch (2026-12-09, branch `cuda/hc-read-write-fused`, #193)

The read was two launches, each with a fixed cost of some 4 us on a read of 20 (the section
above). `Q4Kernels::read` puts the blocks of both in one grid (`kernels/q4_read_one.cuh`): the
second half's blocks start the copies of their rows of `up` when the device starts them and
wait for a count the first half's blocks raise. The bits are those of the two launches.
Tried first and dropped (`mixer_read_bench`, RTX 4070, 35B shape, Q8_0): a cooperative launch
whose blocks do both halves with a grid.sync between them (1 row as fast as two launches, 4
and 8 rows twice as slow: 106 and 139 registers, fewer blocks); a grid whose second half sits on
the device beside the first from the start (24.7 against 20.5 us: the first half on too few
blocks). Uncapped, the kernel for one row took 86 registers and two blocks a multiprocessor;
capped at the first launch's 80 it has three.

**The read alone** (`mixer_read_bench --shape 4x2048x256`, us, two launches / one;
`quiet.sh exclusive`, two runs at 05:15 and 05:16 on 2026-12-09, loads 5.4 and 5.7, given as
"run 1; run 2"; the RTX 3060 takes the two launches for several rows, see below):

| Type | RTX 4070, 1 row | RTX 4070, 4 rows | RTX 3060, 1 row |
| --- | --- | --- | --- |
| Q8_0 | 20.7 / 19.1; 20.5 / 19.1 | 35.2 / 32.5; 35.1 / 32.4 | 31.1 / 30.0; 31.1 / 30.1 |
| BF16 | 25.7 / 23.9; 26.8 / 24.8 | 43.9 / 39.4; 47.6 / 42.9 | 38.8 / 35.4; 39.9 / 36.6 |
| Q4_K | 19.0 / 18.9; 18.9 / 18.9 | 33.5 / 31.4; 37.2 / 34.8 | 36.4 / 33.2; 34.9 / 32.6 |
| Q5_K | 20.9 / 20.9; 20.9 / 20.9 | 35.5 / 32.9; 39.3 / 36.5 | 38.8 / 36.6; 38.9 / 36.6 |
| Q6_K | 21.0 / 20.3; 22.7 / 22.1 | 34.7 / 31.9; 38.2 / 35.2 | 37.5 / 35.0; 37.5 / 34.9 |

At 2 and 8 rows the RTX 4070 gains as at 4 (Q8_0 28.1 / 26.1 and 55.4 / 52.1 us). Each run times
the two ways side by side, so the runs differ more from each other than the ways within one.

Until 2026-12-09 the bench read the pair and the one launch from the copies that the launches
alone had read just before, so that much of them came from L2: in that state one row of Q5_K was
1.3 us slower in one launch on the RTX 4070 (21.1 against 22.4 us, four runs alike) and Q4_K
0.9 us, which the first version of this section reported. Read from memory, as a model reads
each mixer once a step, the two are a tie; the bench now gives each burst copies that no burst
read lately.

The RTX 3060 holds 56 blocks of the kernel for several rows (126 registers, two a
multiprocessor), fewer than the 64 of the second half: a second wave of them cost more than the
launch they save (58.4 against 70.3 us at 4 rows in an earlier run), so such a device takes the
two launches.

**Which reads take it.** One launch can be the slower one (a tie for one row of Q4_K and Q5_K on
the RTX 4070, and slower where the cache is warm), and nothing among the device's properties
says where. A likely reason for the K-quants: the second half of their read is bound by its
decode (113 GB/s for Q5_K against 202 for Q8_0 in its own launch), and its 64 blocks run on the
multiprocessors that the first half leaves first, three on each, where their own launch spreads
them over all 46 of the RTX 4070 (at most two each; the RTX 3060's 28 take three each either
way). So a read takes the one launch only where a probe at load found it faster for the shape
and the number of rows (`Q4Kernels::measure_read`: copies of the mixer of random bytes, twice
the L2 cache together, each way in bursts of 16, the fastest of five; logged at load as "stream
mixers' fused reads measured"; since 2026-12-26 "stream mixers' fused reads", and mixers in Q8_0 take
neither, `blackwell.md`, "The mixers after it"); unmeasured, the two launches. On the RTX 4070 the probe takes
the two launches for one row of Q5_K (20.9 / 20.9 to 22.7 / 23.0 us in five probes) and either
for Q4_K (a tie), the one launch everywhere else; on the RTX 3060 the one launch for one row of
every type. Beside the probe, a rule from the registers: the one launch only where its registers
keep as many of the first half's blocks on a multiprocessor as the first launch's own (on
Blackwell, sm_120, the first launches take 48 to 69 registers and the one launch 80, so it would
run the first half on fewer blocks; there it takes the two launches without a probe).

**In a decode step** (`qwen4exp_run --ram-gib 15 --cells 8192 --decode-at 1000 --decode-steps
64 --breakdown --text-file` this file, the 35B UD-Q4_K_XL, `quiet.sh exclusive`, main cc90b3a1
against the branch, A B A B; device time a step):

| Cards (loads at the starts) | | main | branch |
| --- | --- | --- | --- |
| RTX 4070 (4.9, 4.7, 6.6, 4.1) | Mixers | 1.79, 1.79 | 1.65, 1.66 |
| | median step | 12.36, 12.35 | 12.14, 11.96 |
| both, by layers (4.1, 4.0, 5.5, 3.5) | Mixers, RTX 4070 | 0.98, 0.98 | 0.90, 0.90 |
| | Mixers, RTX 3060 | 1.31, 1.30 | 1.20, 1.20 |
| | median step | 13.14, 13.17 | 13.08, 12.93 |

The mixers' phase is 0.14 ms (8 %) shorter on one card and 0.08 and 0.11 ms on each of two; Dense,
Recurrent and Attention are unchanged. The loads were above the gate of 1.5 (other agents'
builds); the step at 1 000 tokens is bound by the host's enqueue (9.9 of 12.4 ms), so the median
step moves less than the device time.

## The MTP block's fixed costs (2026-12-07, branch `model/mtp-fixed-costs`)

#192: a loaded MTP block is to cost nothing where it does not draft. UD-Q4_K_XL, the block of the
model file as it is (the drafter choice of the overhead branch), `quiet.sh exclusive`, the
9 642-token prompt of `measure.sh` read twice (the first read warms the page cache; the second is
the one compared), both cards, `--ram 8G --drafters mtp` unless said, the block's following timed
on the device (`MtpTimes::follow_ms`, which the draft watch now logs).

**Following a prompt in wider launches.** Two prompts, 20 269 rows that only wrote keys (15:08 to
15:23, loads 1.0 to 5.0 at the starts):

| Rows a launch | Launches | Following, ms | ms a launch | The block's buffers | Second prompt |
| --- | --- | --- | --- | --- | --- |
| 8 (main) | 2 538 | 1 042 | 0.41 | 41.4 MiB | 6 007 ms |
| 16 | 1 271 | 514 | 0.40 | 59.4 MiB | 5 742 ms |
| 32 | 639 | 250 | 0.39 | 75.2 MiB | 5 593 ms |
| 64 | 323 | 172 | 0.53 | 106.8 MiB | 5 561 ms |
| 128 | 165 | 172 | 1.04 | 170.0 MiB | 5 565 ms |
| 256 | 89 | 102 | 1.14 | 296.4 MiB | 5 512 ms |
| no block (`--drafters none`) | | | | | 5 448 ms |

A launch costs about 0.4 ms whatever its rows up to 32, and 3 us a row more above that: in
launches of eight rows the block took 0.5 s of every 9.6k prompt (9 % of it), in launches of 64
86 ms (1.6 %). The scratch of a step of the block's part grew by about 1 MiB a row: buffers of the
queries, the attention's partial states and the experts, which rows that only write keys never
touch. Sized for a link's eight rows (`Options::whole_rows`), the buffers took 59.7 MiB in launches
of 64 rows (the following 164 ms for both prompts) and 205.1 MiB in launches of 512 (72 ms), so the
block now takes launches of an eighth of the parts' own step rows: 64 beside steps of 512, 18 MiB
more than launches of eight rows. Only the last window of a long prompt (with the block's
attention bounded to the cells it wrote) would save the other 1.6 %, and it would need a lower
bound of a sequence's cells in the attention and indexer kernels and pages whose block cells the
prompt cache cannot trust; it was not built.

**The block against none, A B A B** (the branch at 1a8833d5, `measure.sh`: the prompt of 9 637
tokens, stories of 256 tokens in English and German, three short answers; `--drafters none` A,
`--drafters mtp` B, each run in its own exclusive hold, loads 1.39 to 1.47 at the starts, 16:11 to
16:45):

| Setup | Run | Prompt tok/s | Decode EN / DE | Short answers (ms) |
| --- | --- | --- | --- | --- |
| RTX 4070, `--ram 15G` | A1 none | 2110 | 54.8 / 59.1 | 182, 370, 731 |
| | B1 mtp | 2076 | 64.2 / 64.7 | 272, 414, 846 |
| | A2 none | 2142 | 66.1 / 69.1 | 197, 399, 707 |
| | B2 mtp | 2061 | 73.1 / 69.9 | 285, 508, 897 |
| both cards, `--ram 8G` | A1 none | 1579 | 78.4 / 77.6 | 125, 279, 505 |
| | B1 mtp | 1554 | 91.9 / 85.1 | 126, 224, 409 |
| | A2 none | 1580 | 78.6 / 78.2 | 124, 272, 504 |
| | B2 mtp | 1489 | 88.6 / 85.1 | 126, 232, 438 |
| both cards, `--ram 16G` | A1 none | 1561 | 76.9 / 77.4 | 125, 285, 516 |
| | B1 mtp | 1534 | 87.1 / 84.8 | 129, 230, 417 |
| | A2 none | 1563 | 77.6 / 77.2 | 125, 292, 525 |
| | B2 mtp | 1539 | 86.0 / 83.1 | 133, 252, 453 |

With the block, prompts are 1.5 to 2 % slower on both cards (5.8 % once, a run that read more from
the drive) and 1.6 to 3.8 % on one card, where before they were 8 to 17 % slower. What is left is the
following itself: a pass's block loop took 82 ms of the 9.6k prompt (11 ms of it waiting for the
device between micro-batches), the launches of 64 rows that only write keys. Stories decode 6 to
17 % faster with the block everywhere. Short answers are as fast or faster on both cards and 15 to
45 % slower on one card, where its prompt read 594 to 647 MiB from the drive against 437 to 451
(what of the block's share costs that: "Where the short answers lose on one card" below). So the
block is slower in every setup in some way, and `Named::mtp_by_default` stays false for the 35B.

**What the block holds outside a loan.** Only a loan (a prompt wider than the own rows) takes the
block's expert slots; the rest of the time it holds, on the device with the output head, its dense
weights (38.4 MiB), its K, V and indexer keys (90 to 179 MiB, with the context), its buffers (60 to
65 MiB) and its expert slots, which the model's layers do not get (the load lines of the runs above;
the model's slots count its 40 layers only):

| Setup | The block's slots, VRAM / RAM | The model's slots in VRAM, none / block | The model's RAM tier, none / block |
| --- | --- | --- | --- |
| RTX 4070, `--ram 15G` | 86 / 181 | 3 640 / 3 440 (-5.5 %) | 7 080 / 7 228 slots |
| both cards, `--ram 8G` | 160 / 48 | 9 120 / 8 880 (-2.6 %) | 1 600 / 1 920 |
| both cards, `--ram 16G` | 136 / 60 | 8 720 / 8 400 (-3.7 %) | 2 000 / 2 400 |

So with the block the model has fewer of its experts in VRAM and more in RAM (the RAM tier is
larger with it, 14.56 against 13.90 GiB on one card). Short answers take no loan, so they could
pay for the VRAM share as well as for the RAM share; the VRAM share alone does not slow them (below).

**A long prompt on one card** (`--devices 0 --ram 15G --context 140000 --parallel 1`, a request of
121 324 tokens): without the block 2 194 tok/s (55 s, 4.3 GiB from the drive). With it, main and the
branch alike end the request with 507 once the prompt grows into the pages whose K and V lie in RAM:
the tier of experts does not give way (it held 14.04 to 14.15 GiB of an allowance of 13.99), a
fault of its own (issue text in the hand-back of #192).

**Unsloth's Q8_0 block against the carried one** (both cards, `--ram 8G`, `--drafters mtp` A against
`--drafters MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf` B, 16:50 to 16:58, loads 1.42 to 1.48): prompts 1548
and 1563 against 1562 and 1564 tok/s; stories 77.2 / 78.8 and 77.7 / 81.4 against 76.6 / 78.2 and
90.5 / 84.6; short answers 127, 231, 428 and 128, 219, 416 ms against 128, 230, 461 and 128, 222,
405. The two blocks are alike. A story decodes either at the speed without a block (76 to 81) or 10
to 17 % above it (85 to 92), in no order of block or run: in this hour the carried block's four
stories all came out at the first, in the pairs before (16:23 to 16:45) all four at the second.

**Flash-Next with its block, main against the branch** (Swift IQ2_XS, both cards, `--ram 8G
--context 16384 --parallel 1 --drafters mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf`, A B A B after one
load of each, 17:03 to 17:30, loads below 1.5 at the starts; every run reads 8 to 9 GiB from the
drive, 18 to 26 MiB a token): prompts 594 and 611 tok/s on main against 654 and 666 on the branch
(+9 to +10 %); stories 33.0 / 32.3 and 32.1 / 36.2 against 30.9 / 34.2 and 30.4 / 32.5, within what
the drive gives from run to run.

**Where the short answers lose on one card** (`measure2.sh`, the same flags, one pair at 17:50 and
17:53, loads 1.44 and 1.42): the prompts of the short answers (12 to 19 new tokens) took 163 to 180
ms without the block and 211 to 265 ms with it; their decodes took the same (17 against 20 ms, 219
against 245, 526 against 480). The prompts read more from the drive with the block (the 9.6k prompt
964 against 842 MiB). Not the VRAM the block takes from the model: without the block, a cap of
`--vram 11.0G` that leaves the model 3 280 slots in VRAM instead of 3 640 (360 fewer, where the
block takes 200) left the short prompts at 185, 191 and 171 ms and 173, 184 and 161 ms, against 194,
235 and 180 and 180, 189 and 173 without the cap (`ab-vram.sh`, A B A B, 20:57 to 21:30, loads 1.38
to 1.49 at the starts). So the RAM side is what is left to look at: the block's embedding rows
(272.8 MiB page-locked, which the page cache loses), its 181 RAM slots and what its heat moves in
the RAM tier. A draft vocabulary would cut the rows; the share of the tier follows the block's heat.

**Drafting pauses beside a pass, main against the branch** (review of #192; `conc.sh`, both cards,
`--ram 8G --drafters mtp`, main at 1eeb6b76 A against the branch at 1a8833d5 B, each run in its own
exclusive hold, loads 1.43 to 1.46 at the starts, 18:10 to 18:27). Each run reads the 9.6k prompt
alone, then a story of 256 tokens right after it; then one request streams a story of 1 500 tokens
(`ignore_eos`) and, 2 s into it, a second request's 9.6k prompt is read beside it as a pass, whose
loan on the branch holds the block's slots, so that the story drafts nothing until the pass is done.

| Run | Load, unload | Prompt alone | Story after it (drive) | The pass beside the story | The story before / during / after the pass | Its drafts |
| --- | --- | --- | --- | --- | --- | --- |
| A1 main | 4.3 s, 755 ms | 1 456 tok/s | 87.9 tok/s (264 MiB) | 7 549 ms | 87.2 / 17.1 / 90.9 tok/s | 976, 540 accepted |
| B1 branch | 4.2 s, 754 ms | 1 527 | 85.4 (311 MiB) | 7 140 ms | 87.8 / 17.5 / 92.4 | 887, 516 |
| A2 main | 4.2 s, 770 ms | 1 454 | 87.6 (307 MiB) | 7 365 ms | 83.8 / 18.0 / 93.0 | 929, 558 |
| B2 branch | 4.2 s, 766 ms | 1 560 | 87.9 (326 MiB) | 7 215 ms | 84.1 / 18.1 / 90.0 | 906, 488 |

Beside a pass the story decodes at 17 to 18 tokens a second on main and on the branch alike: the
pass's pieces take most of the time (the story writes 125 to 133 tokens in its 7 s), and whether the
story's steps between them draft makes no difference measured. The pass itself is 2 to 5 % faster on
the branch, the prompt read alone 5 to 7 % (the block's slots are lent before the model's). The
story right after a long prompt, when the block's slots come back empty and fill from what RAM holds
of it, decodes as fast as on main (85.4 and 87.9 against 87.9 and 87.6 tok/s) and reads 47 and 19
MiB more from the drive than the run of main before it. Load and unload take the same time. So the
drafting pause costs nothing measurable here, and the loan keeps taking the block's slots while
sequences generate.

The same on the RTX 4070 alone (`--devices 0 --ram 15G --drafters mtp`, 20:06 to 20:57, loads 1.43
to 1.49 at the starts, other work's builds running beside some of them; a run at 18:42 at load 7.4
is not counted):

| Run | Load, unload | Prompt alone | Story after it (its drafts) | The pass beside the story | The story before / during / after the pass | Its drafts |
| --- | --- | --- | --- | --- | --- | --- |
| A1 main | 5.8 s, 806 ms | 1 888 tok/s | 66.9 tok/s (12) | 5 738 ms | 72.9 / 17.8 / 84.9 tok/s | 926, 522 accepted |
| B1 branch | 5.7 s, 798 ms | 1 807 | 72.8 (171) | 5 618 ms | 70.7 / 18.7 / 81.8 | 933, 471 |
| A2 main | 5.6 s, 785 ms | 1 910 | 75.3 (170) | 5 715 ms | 71.0 / 18.7 / 83.9 | 956, 525 |
| B2 branch | 6.0 s, 804 ms | 2 066 | 66.9 (13) | 5 590 ms | 69.2 / 19.1 / 81.5 | 857, 436 |

Beside the pass the story is as fast on the branch (17.8 and 18.7 against 18.7 and 19.1 tok/s) and
the pass 2 % faster. The story right after the first prompt drafted in one run of each and hardly at
all in the other (the per-step choice; 66.9 tok/s without drafts, 72.8 to 75.3 with them), so it
says nothing of the branch. Outside the pass, though, the long story decoded 2 to 4 % slower on the
branch in both pairs (70.7 and 69.2 against 72.9 and 71.0 before it, 81.8 and 81.5 against 84.9 and
83.9 after it), and fewer of its drafts were accepted (50 and 51 % against 56 and 55 %): on one card
the block's slots come back from each loan empty and fill again from the 181 slots RAM holds of it
and from the drive, and until they do its links leave out the experts they miss. On both cards, with
160 slots in VRAM and 48 in RAM, no such difference showed (55 and 60 % accepted on main, 58 and 54
% on the branch). That cost follows every loan, not the pause, so lending the block's slots only
while no sequence generates would not remove it; filling the block's slots first when a loan comes
back might (issue text in the hand-back of #192).

## The first load with a drafter, and unsloth's MTP file of 2026-12-07 (2026-12-08, branch `model/mtp-file-oom`, #231)

The report: on the RTX 4080 16 GB, the 35B with unsloth's new MTP file (`MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf`,
sha256 09ee7bbe..., the same 32 tensors, types and shapes as the file of 2026-12-06, other weights) failed to
load at 262,144 tokens every time and at 131,072 now and then, and a load that worked took about 126 s against
17 s without a drafter. UD-Q4_K_XL here, `--parallel 1 --kv q8 --ram 10G`, a fresh `--models-dir` and a fresh
expert profile (`XDG_CACHE_HOME`) for each first load, loads 1.4 to 19 (a correctness run; other agents built).

**What fails here.** On these cards not memory: the load ends in the measurement of a step's price after the
fill of the tiers (`measuring the price of a step: ... no outcome for the window of slot 0`, #231's error). The
fill is a request (the warm-up text, 32 tokens written after it) when there is no expert profile yet; when its
last step verified drafts, the windows wait for the next record to commit them, and the first probe of the
measurement carried only its own commit. Every device refuses such a record, the engine fails, and so did the
load of the drafter as it is. The warm-up writes the profile before the measurement (`fill_tiers`), so only the
first form of a first load can hit this: the Q4 that the choice went on with, and every later load, filled from
the profile, ran no warm-up and never failed (`runs/b-4070-256k-new.log`: the second load "found ... filled from
it"). Every old-binary first load here ended loaded with Q4, undecided, and its next load would decide.

**What this does not explain.** The tester's symptoms: a failed load at 262,144 tokens every time (here every
form but the first loads), at 131,072 now and then, and about 126 s at every load (here only the first load
after a fresh profile measures, and the second decides). The bug would explain them only if his loads ran the
warm-up every time: no profile directory (no `--cache`, no absolute `XDG_CACHE_HOME`, no `HOME`), a profile
that is "ignored", or one that "brought nothing into the tiers" (`tiers.rs`; the log's `expert profile` line
says which). Memory was not tested in his setup either (16 GB, `--vram 14.8G`, `--ram 24G`, 262,144 tokens):
the runs here are 12 GB cards with `--ram 10G --kv q8`, and page-locked RAM was not looked at. Both stay open
until his log is in (testing-owed). Before the fix (e36045ef), first loads with the warm-up on the RTX 4070
alone:

| Drafter | Context | The drafter as it is |
| --- | --- | --- |
| the new file | 262,144 | failed 3 of 3: loaded with Q4, nothing decided |
| the new file | 131,072 | failed 1 of 1 |
| the model file's block | 262,144 | failed 1 of 1 |

After it (b1fb095d, 54c5dc1b) every first load measured all three forms and kept one:

| Drafter | Cards | Context | Drafts of three right: as it is, Q2, Q4 | Kept | First load |
| --- | --- | --- | --- | --- | --- |
| the new file | RTX 4070 | 262,144 | 1.44, 1.41, 1.40 / 1.53, 1.39, 1.53 / 1.48, 1.38, 1.47 | as it is (3 of 3) | 143-179 s |
| the new file | RTX 4070 | 131,072 | 1.37, 1.37, 1.38 | as it is | 185 s |
| the new file | RTX 4070 | 131,072, from a profile | 1.29, 1.45, not measured | Q2 | 328 s |
| the file of 2026-12-06 | RTX 4070 | 262,144 | 1.09, 0.97, 1.12 / 1.14, 0.98, 1.05 | as it is | 175 and 369 s |
| the model file's block | RTX 4070 | 262,144 | 1.13, 1.06, 1.07 / 1.14, 0.98, 1.06 | as it is | 147 and 361 s |
| the new file | both cards | 262,144 | 1.71, 1.51, 1.59 / 1.62, 1.51, 1.59 | as it is | 154-196 s |
| the new file | both cards | 131,072 | 1.59, 1.57, 1.65 | as it is | 139 s |

The second load with the kept file took 44 s, 25 s of it the fill from the profile (the first load's four
loads and three measurements are by design). The new file gets about a third more drafts of three right than
the old one and the model file's block, on one card and on two.

**Memory.** Nothing ran short on these cards (not his setup, see above): the peak VRAM (nvidia-smi every 0.5 s through the whole first
load) was 11,703 to 11,767 MiB on the 12,282 MiB cards with any drafter and 11,659 without, under the plan's
11.52 GiB (11,796 MiB). The plan counts the block: with the new file as it is the room for expert slots is
7.95 GiB against 8.12 without a drafter, and the step buffers 398.2 MiB against 371.2. The tester's RAM is a
machine's (62.6 GiB, no container), so a container's limit, which `MemAvailable` would not show, is not his case.

**Does the new block pay? A B A B on one card.** RTX 4070 alone, UD-Q4_K_XL, `--context 65536 --parallel 1
--kv q8 --ram 14G`, A `--drafters none`, B `--drafters <the new file>` (kept as it is, from the first load
above), the same expert profile for all, `quiet.sh exclusive`, loads 1.40 to 1.47 at the starts, 20:45 to
20:55. A summary of a 1,129-token and of a 31,983-token text, 384 tokens, greedy, `cache_prompt: false`; each
run its own load (the first B ran before the first A):

| Run | 1k prompt tok/s | 1k decode tok/s | 1k drafts accepted | 32k prompt tok/s | 32k decode tok/s | 32k drafts accepted |
| --- | --- | --- | --- | --- | --- | --- |
| B0 | 923 | 84.4 | 183 of 280 (65 %) | 2068 | 91.7 | 207 of 331 (63 %) |
| A1 | 1118 | 84.7 | | 2102 | 77.8 | |
| B1 | 414 | 85.8 | 160 of 233 (69 %) | 1151 | 98.9 | 180 of 278 (65 %) |
| A2 | 1021 | 86.3 | | 2114 | 77.0 | |
| B2 | 981 | 104.8 | 202 of 306 (66 %) | 2063 | 90.7 | 205 of 332 (62 %) |

B1's fill read from the drive (32.1 s against 14.0 to 14.4 for the others), so its prompts are the drive's.
Greedy decoding wrote another text at every load, the runs without a drafter included: the replies of any two
runs part after 130 to 250 characters (the `token_hash` of each differs, `runs/ab-*.reply`), so each run read
its own text, and decode speed and acceptance depend on it. The decode comparison rests on the 32k runs, where
the three runs with the block agree and the two without it do: after a 32k text the block decodes 17 to 28 %
faster (90.7 to 98.9 against 77.0 and 77.8). After 1k it is as fast in two runs, and B2's 104.8 came with a text
no other run wrote, so whether that is the block or the text is open (testing-owed: repeat the 1k runs); prompts are 2 % slower at 32k and 4 to 17 % at 1k. 62 to 69 % of the
drafts are accepted. The block of 2026-12-06 decoded stories 6 to 17 % faster on this card ("The MTP block's
fixed costs" above), and its cost to short answers on one card (15 to 45 %) is what kept `mtp_by_default` off;
short answers were not measured again here.

Short answers in the same setup (three questions of 33 to 35 tokens, at most 64 tokens, A B A B from 20:55,
loads 1.17 to 1.47; wall time of each request in ms, first and second run):

| Question | Tokens written (A; B) | A none | B new block |
| --- | --- | --- | --- |
| the capital of France | 8; 8 | 416, 360 | 291, 439 |
| three primes above 10 | 23 and 64; 64 and 56 | 558, 1013 | 1061, 930 |
| days of a leap year (German) | 11; 11 | 349, 267 | 358, 265 |

The short answers are as fast with the block as without, within the spread of two runs; the old block's 15 to
45 % on this card does not show. What the server drafts with by default for the 35B is the block of the model
file, though, and the UD-Q4_K_XL here (fetched 2026-12-05) carries the old one (1.13 of three above, against
1.37 to 1.53 for the new file); whether unsloth's quants of 2026-12-07 carry the new one was not checked. Ares's
table pins the separate file of 2026-12-06 (sha256 397b01d2...).

## Unsloth's new MTP block by default (2026-12-08/09, branch `model/35b-new-mtp-default`, #192)

The owner's decision: the 35B drafts with unsloth's block of 2026-12-07 by default. The table's `mtp` entry
names `MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf` at revision 252c8a4e (sha256 09ee7bbe...), and a file with the older
block says so at load. `mtp_by_default` stays false: the table's quants carry the older block (below), and a
load by name drafts with the block of its file, so true would turn on the older block, not the new one. It
turns true with the quants' revision; the "default" below is a stand-in for that table. UD-Q4_K_XL by name, `--context 65536 --parallel 1 --kv q8
--ram 14G`, a fresh models directory and expert profile for each first load. Scripts and logs:
`/var/tmp/ares-mtpdefault/` (`load.sh`, `ask.sh`, `ab.sh`, `runs/`).

**Which block a file carries.** Between revisions 85a51187 and 252c8a4e unsloth changed the first part of every
quant (and the second of BF16): the bytes of `blk.40.*`, the block, with the header the same. The norms of the
block tell the two apart in every quant and in the separate file alike (`blk.40.nextn.enorm.weight`: older
20a4b766..., new 77ba33cd...); the revisions between (2026-12-07, 13:35 to 14:07) hold one or the other, no
third block. Ares's table keeps the quants at 85a51187, so a load by name of a file it fetched drafts with
the older block and says so. To measure the new block by name here, the first part was copied (a reflink)
and its block bytes fetched by range from 252c8a4e; the whole file then had 252c8a4e's sha256 (df7f699d...).
The marker of the models directory was written by hand with the table's sha256, a stand-in for a table that
names 252c8a4e.

**The older block, by name, with `mtp_by_default` true** (what the table's quants would give; correctness runs,
loads 15 to 42: other agents built). The load says the line once, and the first load measures as before:
- RTX 4070: as it is 1.02 drafts of three, Q2 0.94, Q4 1.12, so Q4 is kept; the weigh's two measurements
  disagreed (answers +32.1 % and +7.3 %), so the default stood and the block drafts. Ready after 415 s.
- RTX 3060: as it is 1.02, Q2 0.83, Q4 1.00, so the block as it is is kept; the weigh left it out (answers
  +10.0 %, then -76.9 %, on a machine at load 15 to 25). Ready after 708 s.

**The new block, the RTX 4070 alone.** First load (load 2.7): as it is 1.44, Q2 1.44, Q4 1.52 drafts of three,
the block as it is kept (no smaller form surely as good); the weigh: it pays in both (answers +29.0 % and
+22.9 %, prompts -3.5 % and -2.3 %, short answers -0.2 % and -1.9 %, none of the costs sure). Ready after
291 s; every later load in 22 to 23 s (21.6 to 21.9 s without the block).

A B A B (`quiet.sh exclusive`, loads 1.39 to 1.43 at the starts), A `--drafters none`, B the default; the 1k
prompt three times and the 32k prompt once per load, 384 tokens greedy:

| | none | default (the new block) |
| --- | --- | --- |
| 1k decode, tok/s | 86.6, 86.4, 87.8; 86.2, 86.6, 86.9 | 88.4, 137.0, 161.4; 106.0, 126.9, 152.4 |
| 32k decode, tok/s | 77.3; 78.3 | 95.9; 104.8 (+23 to +35 %) |
| 1k prompt (runs 2 and 3), tok/s | 1684 to 1725 | 1590 to 1653 (-2 to -8 %; run by run -2 to -6 %) |
| 32k prompt, tok/s | 2109; 2100 | 2061; 2047 (-2 to -3 %) |
| drafts accepted | | 55 to 80 % |

Every reply was another text, within a load too, with drafts and without: greedy decoding parts at near ties
here. So a 1k run with drafts reads another text than the one beside it, and its decode follows how well the
block guesses that text (the first run of a load: 88 and 106 tok/s at 55 and 67 % accepted; the third: 152
and 161 at 80 %). Over the six 1k runs with the block, decode is 88 to 161 tok/s against 86 to 88 without:
none was slower.

**The new block, both cards** (tensor split with peer access). First load (load 4.7): as it is 1.65, Q2 1.55,
Q4 1.64, the block as it is kept; the weigh: answers +44.8 % and +45.9 %, but prompts -3.3 % and -1.9 %, both
surely slower (by 0.9 % at least), so the block was left out (`.pays` says none). Ready after 252 s. So the
default on two cards is the model without the block, and the A B A B of the default against none compared the
same model: 1k decode 92.5 to 93.9 and 93.1 to 93.6 tok/s (one run at 60.1 and 82.2 when the machine was busy),
32k decode 76.8 and 78.8 against 57.7 and 78.0. The 32k decode of one setup thus moves by up to a quarter here
from load to load.

What the weigh left out, measured the same way with the block named (`--drafters mtp`, the kept file), A B A B
under `quiet.sh exclusive`, loads 1.39 to 1.49 at the starts:

| | none | the new block, named |
| --- | --- | --- |
| 1k decode, tok/s | 93.0, 92.8, 94.1; 92.8, 93.6, 93.1 | 130.7, 141.5, 150.7; 121.6, 158.6, 147.3 (+31 to +70 %) |
| 32k decode, tok/s | 78.3; 78.2 | 104.8; 101.4 (+30 to +34 %) |
| 1k prompt (runs 2 and 3), tok/s | 1607 to 1640 | 1574 to 1612 (-1 to -4 %) |
| 32k prompt, tok/s | 1506; 1511 | 1483; 1493 (-1 to -2 %) |
| drafts accepted | | 54 to 73 % |

So on two cards the block pays in answers by a third and more, and costs prompts 1 to 4 %; the weigh's rule
(no cost that is sure, whatever the gain) leaves it out for that. Whether a sure cost of a few per cent in
prompts may buy a sure gain of a third in answers is the owner's to decide (#192); the rule is unchanged here.

## The new block by default, and a small prompt cost allowed (2026-12-09, branch `model/35b-mtp-on`, #192)

The owner's decisions: the table's quants move to revision 252c8a4e (the new block in them), the files of
85a51187 load by name as well (with the older block, drafting with none by default), and the first load's
weigh keeps a drafter whose prompts or short answers are surely slower by at most 5 % where its answers are
faster, at the least, by four times that (`COST`, `GAIN_PER_COST` in `load/acceptance.rs`). Release build
at 8b92a25d, UD-Q4_K_XL by name on both cards, `--context 65536 --parallel 1 --kv q8 --ram 14G`, a fresh
models directory each, the files there without markers (hashed once at the load). Logs:
`/var/tmp/ares-mtpdefault2/runs/first-{new,old}.*`.

- **The new block** (the grafted file of the section above, sha256 df7f699d..., the table's): hashed and
  accepted; forms 1.68 / Q2 1.55 / Q4 1.56 drafts of three, the block as it is kept. The weigh (load 1.40 at
  the start, `quiet.sh exclusive`): answers +43.1 % (+21.8 % at the least) and +40.6 % (+25.0 %), prompts
  -5.1 % and -4.3 %, short answers not slower. The first measurement's cost is beyond the rule (5.1 %), the
  second's within it, so the two disagree and the default stands: the block drafts. Ready after 280 s. Then
  1k decode 105, 127, 133 tok/s at 57 to 77 % of drafts accepted, 32k decode 72.5 tok/s.
- This run had no peer access between the cards (the log: "the devices exchange through page-locked host
  memory"); the run of the section above had it, with prompts 1.9 to 3.3 % slower. Without peer access the
  prompt cost is larger and sits at the rule's edge.
- **A file of 85a51187** (the older block, sha256 c70ce391...): hashed and accepted by its older sha256, no
  `NotTheFile`; the load says once that it carries the older block and drafts with none by default; no form
  measurement, no weigh. Ready after 47 s; 1k decode 81 to 84 tok/s, no drafts.
- The first try of both failed before the fetch with "--drafters mtp: (a model that is not there)": the
  check over the hollow header opened the model file to read its block (fixed in 8b92a25d).

## The dense part's small launches in pairs (2026-12-09, branch `cuda/small-launches-fused`, #265)

`Kernels::matvec_two` runs two decode products of one input in one launch, with the bits of the
separate launches; the mixture's decode step uses it for the shared expert (gate, up and scalar gate
in one launch, the down product written already scaled: three launches where there were six), for
qkv and z, beta and alpha, K and V, and the indexer's query and key. UD-Q4_K_XL, `qwen4exp_run
--ram-gib 15 --cells 8192 --text-file corpus.md --decode-at 1000 --decode-steps 128 --breakdown`,
release builds of main (cc90b3a1) and the branch, A B A B under the exclusive lock, each run started
at a load below 1.5 (1.35, 1.27, 1.42, 1.40; two cards 1.29, 1.19, 1.23, 1.32). Milliseconds per
step: median of 128, fastest, and the device time of the dense products ("Dense") on the RTX 4070.

| Run | 4070 alone: median | fastest | Dense | both cards: median | fastest | Dense (4070) |
| --- | --- | --- | --- | --- | --- | --- |
| main | 11.50 | 10.57 | 5.70 | 11.01 | 10.58 | 5.70 |
| branch | 11.35 | 10.12 | 5.14 | 10.70 | 10.26 | 5.15 |
| main | 14.57 | 10.70 | 5.69 | 11.06 | 10.60 | 5.71 |
| branch | 11.16 | 10.25 | 5.14 | 10.76 | 10.28 | 5.15 |

The dense products' device time falls by 0.56 ms a step on every run; the fastest step by 0.45 ms
on one card and 0.32 on two (both cards: tensor split pinned to `--spread tensor --mixer 0
--core-share 1.0 --shared mixer`, the 4070 holds the dense part and the 3060 waits on the
exchange). The medians move with the store's misses (main's third run read n-gram rows from the
drive for 2.1 ms a step): an earlier A B A B at loads of 4.7 to 8.5 gave 11.50, 10.99, 11.60, 12.17
(the last with the CPU computing misses at load 8.5) and the same Dense column. Same bits: the
35B one card and two by layers and Flash-Next IQ2_XS one card, `qwen4exp_bits --serve stream`,
every step the same bits as main.

## The indexer's kernels (2026-12-13, branch `cuda/qsa-select-faster`)

The selection of the cells a row past the dense limit reads (`Q4Kernels::select`) took a block of
256 threads per row and eight radix passes of 4-bit digits, each over the row's scores in memory,
plus a pass for the picks; the block scores (`Q4Kernels::block_scores`) read the pooled keys once
per row. In a decode step both are latency-bound and run once per attention layer (10 in the 35B)
and per MTP link. Now, on CUDA (Vulkan keeps its kernels):

- the selection after Strata's `block_topk_reg_kernel` and `block_topk_wide_kernel`
  (`engine/src/kernels/cuda/qsa_select.cu` at 117c554a, MIT): a block of 1024 threads per row,
  four passes of 8-bit digits over per-warp histograms, a row's scores in registers up to 32 a
  thread (past 32 768 blocks read again on each pass), the scores keyed as their bits plus one so
  that 0 marks a place past the row's end; blocks of 256 threads where the rows outnumber the
  multiprocessors (a prompt's) or where the stride of the scores is at most 8192 blocks, which 256
  threads hold in registers (a block of 1024 threads has a floor of about 15 us however short the
  row; nsys: 15.1 against 6.0 us of kernel time at 1024 blocks);
- the block scores after Strata's `block_scores_multi_kernel`: a thread block scores a group of up
  to four consecutive rows (their queries in registers), and the rows of a group that share a table
  (a draft window's, a prompt's) read each key once; one row alone takes a kernel with one row's
  queries, which holds more threads on a multiprocessor;
- the 16 dot products of a key with four rows' heads summed over the warp together, by halving:
  the same pairs and order as one warp sum at a time, 16 shuffles where there were 80;
- the wider shapes (the dense default's 16 x 256) stage the queries of a group in shared memory,
  which halves the thread blocks a multiprocessor holds, so they group rows only past 2^17 block
  scores a launch; below that one row a thread block is faster on both cards.

The rule, its ties (the lower block first) and the lists of ranges are the kernels' before; every
score has the bits of one row at a time (`windows_score_and_select_as_one_row_at_a_time` holds
them to an emulation of the kernels' order of sums, which passes on main's kernels too, at 4 x 128
and 16 x 256, 4096 to 1 048 576 cells, windows of 1 to 8 rows).

`qsa_select_bench` (in `crates/cuda/examples`), the time per layer of the block scores, the
selection and both as a step runs them (10 layers, top_k 2048), release builds of main (311d1f15)
and the branch, A B A B under the exclusive lock, each run started at a load below 1.5 (1.40,
1.48, 1.41, 1.39). Microseconds, the mean of the two runs of each (they agree within a few per
cent). The 35B's shape, 4 heads of 128, RTX 4070:

| Cells | Rows | main: scores | select | both | branch: scores | select | both |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 4 096 | 1 | 5.8 | 14.4 | 20.2 | 5.0 | 6.2 | 11.1 |
| 4 096 | 4 | 6.3 | 14.7 | 20.9 | 6.5 | 6.2 | 12.7 |
| 32 768 | 1 | 11.8 | 29.2 | 40.7 | 11.7 | 15.8 | 27.1 |
| 32 768 | 4 | 23.0 | 30.8 | 53.3 | 17.0 | 15.9 | 32.5 |
| 131 072 | 1 | 40.3 | 87.9 | 124 | 38.9 | 23.9 | 62.0 |
| 131 072 | 4 | 78.6 | 87.2 | 161 | 49.5 | 24.1 | 72.5 |
| 393 216 | 1 | 114 | 224 | 328 | 112 | 77.9 | 188 |
| 393 216 | 4 | 287 | 244 | 528 | 127 | 76.2 | 201 |
| 786 432 | 1 | 225 | 438 | 655 | 222 | 133 | 353 |
| 786 432 | 2 | 447 | 448 | 885 | 234 | 135 | 367 |
| 786 432 | 4 | 591 | 459 | 1050 | 240 | 135 | 373 |
| 786 432 | 8 | 865 | 460 | 1328 | 471 | 136 | 606 |

The dense default's shape, 16 heads of 256, RTX 4070 (loads 1.46, 1.45, 1.45, 1.48):

| Cells | Rows | main: scores | select | both | branch: scores | select | both |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 4 096 | 1 | 21.9 | 15.6 | 37.3 | 20.4 | 6.5 | 26.9 |
| 4 096 | 4 | 28.1 | 15.7 | 43.8 | 25.3 | 6.6 | 31.9 |
| 131 072 | 1 | 130 | 84.5 | 211 | 106 | 22.4 | 129 |
| 131 072 | 4 | 465 | 88.0 | 548 | 382 | 23.1 | 406 |
| 393 216 | 1 | 358 | 231 | 585 | 298 | 74.7 | 372 |
| 393 216 | 4 | 1387 | 243 | 1631 | 1126 | 77.2 | 1209 |
| 786 432 | 1 | 697 | 432 | 1128 | 584 | 134 | 718 |
| 786 432 | 4 | 2794 | 457 | 3270 | 2249 | 141 | 2396 |

RTX 3060, one run each (loads 1.30; 1.48 and 1.43), both kernels in microseconds:

| Shape | Cells | Rows | main | branch |
| --- | --- | --- | --- | --- |
| 4 x 128 | 4 096 | 1 | 30.8 | 15.6 |
| 4 x 128 | 131 072 | 4 | 292 | 126 |
| 4 x 128 | 393 216 | 1 | 455 | 260 |
| 4 x 128 | 393 216 | 4 | 792 | 333 |
| 16 x 256 | 4 096 | 4 | 74.6 | 54.1 |
| 16 x 256 | 393 216 | 1 | 1117 | 776 |
| 16 x 256 | 393 216 | 4 | 3525 | 2685 |

The selection is about three times faster from 131 072 cells on (2.9 to 3.7), the scores of a
window of four rows 2.3 to 2.5 times at 393 216 cells and more (35B shape). One row's scores barely move: one row
reads every key once anyway. The one shape not faster is the 35B's scores of two to four rows at
up to 32 768 cells, 0.2 to 0.5 us slower (the four-row kernel holds fewer threads); the selection
beside them saves 8 to 15 us. The steps of the commits, each against the one before, are in their
messages (the scores of four rows at 786 432 cells: 591 us on main, 451 with each key read once,
240 with the halving sums).

The 35B UD-Q4_K_XL on the RTX 4070 alone, `qwen4exp_run --devices 0 --cells 401408 --ram-gib 16
--rows 512 --text-file t620.txt --decode-at 126976,393216 --decode-steps 64 --windows 1,4
--breakdown`, release builds of main (311d1f15) and the branch (36efaeb6; the commit after it
changes only the wider shapes), A B A B under the exclusive lock, each run started at a load
below 1.5 (1.02, 1.43, 1.41, 1.42; during the runs about 10, the run's own CPU computing 100 to
150 experts a step outside VRAM). Milliseconds per step: the median of 64 decode steps, the
median of 64 verify windows of 4 rows, and the device time of the attention per step (the
indexer's scores and selection are part of it) in the steps timed by kind:

| Run | 124K: step | attention | window of 4 | attention | 384K: step | attention | window of 4 | attention |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| main | 19.62 | 1.94 | 29.04 | 2.51 | 20.85 | 4.21 | 37.79 | 6.25 |
| branch | 18.86 | 1.37 | 28.77 | 1.63 | 19.62 | 2.73 | 31.17 | 3.00 |
| main | 19.79 | 1.94 | 29.74 | 2.53 | 21.25 | 4.23 | 33.91 | 6.33 |
| branch | 19.11 | 1.37 | 28.87 | 1.64 | 19.74 | 2.73 | 29.69 | 2.95 |

The attention's device time falls by what the bench says the indexer saves in 10 layers: 0.57 ms
a step at 124K, 1.49 at 384K, 3.3 ms for a window of four rows at 384K. Decode at 384K goes from
47 and 48 tokens/s to 51 (about 7%), at 124K by about 3.5%; the medians move with the experts the
store computes on the CPU (the window medians of main differ by 3.9 ms between its two runs),
the device times do not. The reads of the contexts (342 to 427 s for 124K) move the same way and
say nothing about the kernels.

## Copies of the far blocks in VRAM (2026-12-14, branch `model/decode-speed`, #318)

A decode row past the dense limit reads the 512 blocks of 4 cells its indexer picks; where they lie
in the far pool it read them over the link at every step. Each attention layer now keeps copies of
such blocks in VRAM (`ares_cuda::FarBlocks`, after Strata's `kv_stream_resolve`; how it works:
"Copies of the far blocks in VRAM" in [`../architecture/flash-next.md`](../architecture/flash-next.md)).

**Same bits.** The CUDA tests read the same output with copies as in place (`far_blocks`: picked
lists, rows within the dense limit, the map's forgetting, both cards, the Turing paths);
`qwen4exp_runtime`'s `copies_of_far_blocks_change_no_token` gives the same tokens with 1 024 copies
as with none in every placement of the made-up model, most blocks read from copies.

**The tool, A B A B** (`qwen4exp_run --devices 0 --cells 393216 --ram-gib 10 --rows 512
--near-pages 1 --far-copies 0|1024 --decode-at 124000,384000 --decode-steps 64 --breakdown --windows
1,4 --text-file corpus.md`, 2.2 MB of the repository's sources; the 35B UD-Q4_K_XL on the RTX 4070
alone, every page far but page 0; release build of the branch at cd883de7; `quiet.sh exclusive`,
18:25 to 19:41, loads 0.9, 8.0, 8.3 and 6.3 at the starts from other agents' builds).
Milliseconds a step: the median and the fastest of 64 decode steps, the device time of the
attention (indexer included) in the steps timed by kind, and the median of 64 windows of 4 rows
with its attention; the share of the far blocks read from copies after the reading of the context:

| Run | 124K: step | fastest | attention | window of 4 | attention | from copies (1 / 4 rows) | 384K: step | fastest | attention | window of 4 | attention | from copies (1 / 4 rows) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| none | 16.33 | 13.27 | 2.50 | 50.25 | 6.47 | | 18.68 | 15.70 | 3.91 | 37.15 | 7.85 | |
| 1 024 | 14.41 | 12.25 | 1.70 | 26.81 | 2.78 | 77 % / 83 % | 18.22 | 14.86 | 3.10 | 33.57 | 4.80 | 64 % / 77 % |
| none | 14.40 | 12.96 | 2.49 | 33.00 | 6.45 | | 18.38 | 15.69 | 3.92 | 38.42 | 7.96 | |
| 1 024 | 14.91 | 12.68 | 1.69 | 27.59 | 2.76 | 74 % / 82 % | 18.45 | 14.98 | 3.13 | 38.09 | 4.92 | 61 % / 77 % |

The attention of a decode step takes 0.8 ms less at both depths in every run (2.50 to 1.70 ms at
124K, 3.91 to 3.11 at 384K), that of a window of four rows 3.7 and 3.0 ms less; the fastest steps
fall by 0.3 to 1.0 ms. The medians move with the experts instead: at `--ram-gib 10` the CPU
computes a share of the misses, and the experts' device time of the same configuration differs by
up to 2 ms a step between runs (5.0 to 6.9 ms at 124K, 7.1 to 10.1 at 384K), more than the copies
save. The copies hold 74 to 80 % of a row's far picks at 124K and 60 to 65 % at 384K (the picks move
more from step to step in a longer context), which is `worth::FAR_KEPT` (0.62, the lower). A window of
four rows reads 2 000 picks and more a layer: with 1 024 copies 75 to 98 % of its resolves had
more misses than slots (the rest read in place). The windows' shares from copies in the table
(77 to 83 %) are upper bounds: the counters of these runs took every read that was not a copy
for a hit, the reads in place of blocks left without a slot too (fixed later: the resolve counts
those as `in_place`). Where no resolve was short, as for the rows alone here, the shares are
exact.

**The load's choice.** With no usage profile of the experts the load of the 35B on the RTX 4070
(`--ram 14G --context 262144 --parallel 1`) took no copies: 1 024 a layer would spare a decode row
at 262 144 tokens 745 us of reads from RAM and cost the expert slots 1 611 us (every expert counted
as hot as any, so the last slot of a layer was worth 65 to 78 us a step). With the profile of one
warm-up run it took them: 762 against 695 us, "with them 23 near pages pay instead of 61"
(45.2 MiB of copies; main kept 55 and 56 pages in two runs, 19 in a third).

**The server, A B A B, #245** (`srv-245.sh`: `ares --devices 0 --ram 14G --context 262144
--parallel 1 --drafters none`, every start from the same usage profile; a 1k and a 32k request, a
128k one that then stays in the prompt cache, a 1k and a 32k again, each its own text, greedy, 256
tokens; main at a64bdeff against the branch at a2c20c9e; `quiet.sh exclusive`, 20:35 to 21:00,
loads 3.3 to 5.3 at the starts; decode tokens/s):

| Run | near pages | 1k | 32k | 128k | 1k after | 32k after |
| --- | --- | --- | --- | --- | --- | --- |
| main | 55 | 93.6 | (58.0, 146 tokens) | 64.6 | 80.2 | 71.7 |
| branch | 23 + copies | 93.7 | 72.2 | 69.4 | 86.4 | 76.3 |
| main | 19 | 92.8 | (60.5, 194 tokens) | refused (507) | | |
| branch | 24 + copies | 93.0 | (67.4, 204 tokens) | 70.5 | 85.9 | 76.2 |
| main | 56 | 76.1 | (63.0, 219 tokens) | 66.5 | 82.4 | 70.6 |
| branch | 24 + copies | 92.8 | (64.2, 147 tokens) | 69.8 | 80.7 | 77.0 |

(Replies that ended before 256 tokens are in brackets: the misses the CPU computes make greedy
replies differ from run to run.) The 128k decodes 6 % faster (69.4 to 70.5 against 64.6 and 66.5),
the 32k after it 8 % (76.2 to 77.0 against 70.6 and 71.7). #245, the requests after the 128k one,
whose pages now lie in the far pool: the 1k decodes 80.7 to 86.4 against 80.2 and 82.4 on main, 7
to 13 % below the 1k before the 128k (main 14 %; its third run's first 1k was slow, 76.1). So
the copies take part of #245's loss, not all of it; what is left was not looked into (at `--ram
14G` the 128k's K and V in RAM take memory from the tier of experts). `/metrics` after a branch
run: 4.1 to 4.7 million far blocks read, 82 to 84 % from copies, 0.72 to 0.77 million copied, no
resolve short of slots. Main's second run refused the 128k request: "the tier of experts 12.99 GiB
(it cannot give up 48.6 MiB)", with 19 near pages; not looked into either (main's code, not the
branch's).

**124K, 384K and 768K on one context, A B A B** (2026-12-15, `qwen4exp_run --devices 0 --cells
786432 --ram-gib 8 --rows 2048 --serve stream --near-pages 1 --far-copies 1024 --far-ab
--decode-at 124000,384000,768000 --decode-steps 64 --breakdown --windows 1,4 --text-file
corpus.md,filler.txt`; branch at 48cbdecc with the selection's warp-aggregated counts, since
dropped; `quiet.sh exclusive` 01:47 to 02:41, load 8.3 at the start, 1.1 to 2.8 during the
measures). Separate runs per arm took 50 minutes for each reading of a 768K context, so
`--far-ab` measures each depth four times on the one context: the copies paused (every far block
read in place, as without them), used, paused, used. Each arm decodes on from where the one before
stopped (about 270 positions later), so the tokens differ, the context barely. Passes of 2048 rows
with every miss uploaded (the default, the CPU computing misses, left the card idle and read the
context at under 270 tokens a second). Milliseconds: the median of 64 decode steps (untimed, then
timed by kind), the attention's device time per step, the median of 64 windows of 4 rows and their
attention; the share of far blocks read from copies (rows, windows of 4):

| Depth | Arm | step | attention | window of 4 | attention | from copies |
| --- | --- | --- | --- | --- | --- | --- |
| 124K | paused | 29.26 / 23.17 | 2.72 | 60.06 | 6.72 | |
| 124K | used | 20.35 / 20.51 | 1.97 | 54.58 | 3.25 | 75 % / 81 % |
| 124K | paused | 22.52 / 20.69 | 2.93 | 58.32 | 6.95 | |
| 124K | used | 20.42 / 22.51 | 2.13 | 53.97 | 3.38 | 68-75 % / 81 % |
| 384K | paused | 36.01 / 35.43 | 3.54 | 194.60 | 7.60 | |
| 384K | used | 48.75 / 67.28 | 2.87 | 144.78 | 4.35 | 54-60 % / 77 % |
| 384K | paused | 55.15 / 65.32 | 3.50 | 74.28 | 7.57 | |
| 384K | used | 35.60 / 43.41 | 2.77 | 68.81 | 4.74 | 64-71 % / 77 % |
| 768K | paused | 47.46 / 45.00 | 4.68 | 89.68 | 9.07 | |
| 768K | used | 35.25 / 36.39 | 3.86 | 69.28 | 5.32 | 66-69 % / 79 % |
| 768K | paused | 34.36 / 33.74 | 4.72 | 68.63 | 8.93 | |
| 768K | used | 33.06 / 29.88 | 3.84 | 59.37 | 5.65 | 68-71 % / 77 % |

The attention of a decode step takes 0.67 to 0.88 ms less with the copies at every depth and in
every pair (124K 2.72 and 2.93 to 1.97 and 2.13, 384K 3.5 to 2.8, 768K 4.7 to 3.85), that of a
window of four rows 2.8 to 3.8 ms less. The steps' medians follow the experts instead: with
`--ram-gib 8` every miss is uploaded and some are read from the drive, and the experts' device
time of the timed steps moved from 12 to 14 ms at 124K, 23 to 60 ms at 384K (a stretch of text
whose experts were read from the drive: 20 to 26 MB a step) and fell from 31 to 18 ms over the
768K measures as the tiers took in the text's experts. The used arm's median is lower in five of
six pairs untimed and four of six timed; it comes second in each pair, with the warmer tiers,
and the clearest pair against it (384K, the first) is the drive's. Windows of four rows ran short of slots in 600 to 680 of 690 resolves;
their 77 to 81 % from copies are upper bounds, counted before the resolve counted the reads in
place (see the sweep above).

## The selection of long rows in chunks (2026-12-15, branch `model/decode-speed`, #300)

Past 32 768 blocks (131 072 cells at the 35B's block of 4) a row's scores no longer fit in the
registers of a block of 1024 threads, and the selection read them again from memory on each of
its four radix passes, on one multiprocessor a row. Now a launch of no more rows than
multiprocessors whose longest row is past that picks in two kernels: `ares_q4_select_chunks`, a
block of 256 threads per chunk of at most 8 192 blocks, takes each chunk's best blocks (what the
row takes, equal scores by the lower block first, as before) and writes their keys and numbers
over the start of the chunk's scores; `ares_q4_select_merge` then picks the row's blocks among
those candidates (24 chunks of 513 at 786 432 cells: 12 312, in registers). The picks are the
same by construction; the q4 tests check them against the host's selection at 32 768 to 196 608
blocks, rows of other lengths beside them (at the edge of the chunks, within the dense limit),
scores of few levels (many ties) and both rules, on the
default kernels and on the Turing paths. A step's scores are used up by it (the selection is
the last to read them). Tried and dropped: counting the histogram's digits once per warp
(`__match_any_sync`), 4 to 15 us slower at every length (one run each under the shared lock).

`qsa_select_bench --rows 1,4` (10 layers, top_k 2048, the 35B's 4 heads of 128), release builds
of main (a64bdeff) and the branch, A B A B under the exclusive lock at 01:05 (loads 14.6, 13.9,
13.2 and 12.6 at the starts, falling from other agents' builds just ended; the card idle).
Microseconds of the selection per layer, the two runs of each (they agree within 1 %, but for
main's first row of 786 432 cells, 133 and 150):

| Card | Cells | main, 1 row | branch, 1 row | main, 4 rows | branch, 4 rows |
| --- | --- | --- | --- | --- | --- |
| RTX 4070 | 131 072 | 25.2 | 26.7 | 25.5 | 27.0 |
| RTX 4070 | 163 840 | 43.4 | 28.5 | 43.9 | 29.2 |
| RTX 4070 | 262 144 | 60.6 | 29.3 | 61.5 | 30.5 |
| RTX 4070 | 393 216 | 82.4 | 30.4 | 83.6 | 34.4 |
| RTX 4070 | 786 432 | 133 / 150 | 32.4 | 135 | 41.8 |
| RTX 3060 | 131 072 | 35.2 | 39.0 | 35.4 | 39.6 |
| RTX 3060 | 163 840 | 55.2 | 36.2 | 55.6 | 36.9 |
| RTX 3060 | 393 216 | 104 | 38.7 | 105 | 45.6 |
| RTX 3060 | 786 432 | 189 | 45.3 | 214 | 67.2 |

From 163 840 cells on the selection takes 30 to 45 us whatever the length; a decode step of the
35B (10 layers) saves 0.5 ms at 393 216 cells and 1.0 ms at 786 432 on the RTX 4070, 0.65 and 1.45
ms on the RTX 3060. The rows of 131 072 cells pay 1.5 to 4 us for a chunk kernel with nothing to
do: the bench's stride is a block past the row, which starts the two kernels for a row that
needs only one. A step's stride is its longest row's blocks, so in the engine the chunks start
only for rows past 32 768 blocks.

## Decode from 5K to 508K, main against the branch (2026-12-15, `model/decode-speed`, #318 and #300)

How flat decode stays with depth, through the server as it runs: `ares --devices 0 --ram 20G
--context 532480 --parallel 1 --drafters none` on the RTX 4070 alone, every start from the same
usage profile of the experts. Five requests of one text, each a prefix of the next (the prompt
cache keeps the shorter): 5 283, 40 938, 167 706, 337 498 and 508 257 tokens, then a question,
greedy, 256 tokens each. Release builds of main (a64bdeff) and the branch (c8e2576f's code: #318,
#300, main 9ff45848 merged), A B three times under the exclusive lock, 03:47 to 04:40, loads at
the starts 8.0 (main's first), 2.5, 2.5, 1.5, 2.4, 1.9. At `--ram 16G` both refused the 337K
request (507: the tier of experts kept 13.4 GiB and could not give K and V room), hence 20G.

The load: main keeps 872 to 917 pages of K and V in VRAM (pages of 128 cells: the first 112K to
117K cells); the branch takes 1 024 copies of far blocks a layer (47.8 MiB: "they spare a decode
row 640.3 us of reads from RAM ..., their VRAM as slots 47.5 us; with them 376 near pages pay
instead of 949") and keeps 361 to 376 pages (46K to 48K cells), the rest of the VRAM going to
expert slots. Decode tokens per second (in brackets: replies that ended
before 256 tokens):

| Run | 5K | 41K | 168K | 337K | 508K |
| --- | --- | --- | --- | --- | --- |
| main | 79.5 | 58.6 | 52.8 | 62.3 | 57.1 |
| branch | 83.0 | 77.3 | 69.7 | 66.9 | 46.1 |
| main | 67.6 | 60.9 | 70.7 | 63.5 | 60.7 |
| branch | 86.7 | 80.3 | 73.4 | 68.0 | 65.9 |
| main | (69.9) | 75.7 | 69.2 | 62.8 | 59.6 |
| branch | (77.3) | 79.0 | 73.6 | 67.0 | 65.3 |
| median, main | 69.9 | 60.9 | 69.2 | 62.8 | 59.6 |
| median, branch | 83.0 | 79.0 | 73.4 | 67.0 | 65.3 |
| best, main | 79.5 | 75.7 | 70.7 | 63.5 | 60.7 |
| best, branch | 86.7 | 80.3 | 73.6 | 68.0 | 65.9 |

The branch decodes faster at every depth, by the median 6 % at 168K, 7 % at 337K and 10 % at
508K, and by 19 to 30 % at 5K and 41K, where no far block is read: there the VRAM the near pages
no longer take holds expert slots (the experts' hits over a run 66.8 to 68.8 % against 63.8 to
66.7 %). It does not make decode flatter: the best of three falls 24 % from 5K to 508K on both
(main 12.6 to 16.5 ms a token, +3.9 ms; the branch 11.5 to 15.2 ms, +3.6 ms). The medians of main
spread too much to read a slope from (5K: 79.5, 67.6, 69.9). One branch run fell to 46.1 at
508K (the other two 65.9 and 65.3). The tokens are the same only at the start of a reply: past a
few lines each run's reply at depth goes its own way (the CPU's sums of missed experts differ
from run to run), and with it the experts it picks. The far blocks a branch run read: 2.75 to
2.78 million, 74 % from copies, none short of slots. Prompts read at 1 290 to 2 160 tokens a
second on both, 1 420 to 1 470 at 508K.

What a step still pays with depth, from the tool's breakdown at 768K (above): the attention's
device time 3.85 ms with the copies against 1.97 at 124K, most of the rest the indexer's block
scores, which read every pooled key of the context in every step (222 us a layer at 786 432
cells, 10 layers; `qsa_select_bench`), and the far blocks the copies miss.

## Decode layers as CUDA graphs (2026-12-15, branch `model/decode-2`, #219)

A decode step of the mixture now runs its layers as CUDA graphs on a part that routes alone (one
device, or each device of a split by layers): pieces of 1, 2, 4 and 8 layers, recorded each step
and laid over an instance of the same shape (`mixture/part/graphs.rs`; how it works: "CUDA graphs"
in [`../architecture/overview.md`](../architecture/overview.md)). About 23 instances serve the
35B on one card (made in the conductor's warm-up and the first steps); none failed in any run.

**Same bits.** `qwen4exp_device`'s `decode_layers_as_graphs_change_no_bits`: steps of 8, 4 and 1
rows of the made-up model with half the experts of every layer outside VRAM, so that misses are
uploaded while later pieces are recorded; the logits' bits with graphs and without. One card: 124
pieces, 10 instances; two cards by layers: 186 pieces, 14 instances; the tensor split runs no
piece. The whole of `qwen4exp_device` (39) and `qwen4exp_runtime` (55) pass on the RTX 4070 and
on both cards with graphs on.

**What it spares.** `qwen4exp_run` (release, UD-Q4_K_XL, RTX 4070 alone, `--ram-gib 14`, 1 000
tokens of context, under the exclusive lock).

- A B A B of 64 decode steps and 64 windows of 4 rows each (`--graphs-ab`, one fill, loads 7.3 to
  9.6): medians launched 12.65 and 14.04 ms, recorded 13.84 and 12.59; the host's launches fell
  from 1.34 and 0.99 ms a step to 0.72 and 0.70, and the host then waited the longer at the end.
  The arms differ by what the steps miss more than by the graphs: 20 to 35 experts outside VRAM a
  step, half the steps reading the file.
- So the same run step by step (`--graphs alternate`: odd steps recorded, even ones launched, 256
  steps, load 2.3 at the start), each half sorted by what its steps missed:

  | Steps | Launched | Recorded |
  | --- | --- | --- |
  | misses served from RAM or the CPU only | 11.70 ms (45 steps) | 11.31 ms (35) |
  | at least one read from the file | 16.36 ms (83) | 15.78 ms (93) |
  | fastest | 10.68 ms | 10.16 ms |

  0.4 to 0.6 ms a step, the time the launches took the host and the gaps between kernels. The
  graphs stay on.

**The server, main against the branch.** `ares --devices 0 --ram 20G --context 532480 --parallel
1` on the RTX 4070 alone, every start from the same usage profile of the experts. Three requests
of one text, each a prefix of the next: 5 240, 126 868 and 512 207 tokens, then a question,
greedy, 256 tokens each. Release builds of main (ee121af9) and the branch (00483202: the graphs,
and the block scores of a window reading two keys a turn, below), under the exclusive lock,
09:39 to 11:04. Decode tokens per second:

| Run (load at the start) | Drafters | 5K | 127K | 512K |
| --- | --- | --- | --- | --- |
| main (3.9) | none | 66.3 | 71.4 | 63.5 |
| branch (1.9) | none | 86.8 | 72.9 | 64.7 |
| main (8.4) | MTP | 79.0 | 71.7 | refused |
| branch (1.4) | MTP | 96.6 | 80.8 | 63.9 |
| branch (4.6) | MTP | 79.8 | 63.7 | 47.0 |
| main (4.9) | MTP | 81.4 | 62.7 | 42.6 |

- The branch was faster in 6 of the 8 pairs. Runs of one build spread more than the builds
  differ, though: the branch with MTP gave 96.6 and 79.8 at 5K, and 63.9 and 47.0 at 512K. The
  server runs show no loss, and they cannot resolve a gain of 0.5 ms a step.
- Main's first run without drafters read its first prompt at 531 tokens/s, against 1 658 to
  1 679 in the other first runs: that run was disturbed.
- The last two runs read their prompts 6 to 10 % slower than the others: other work was on the
  machine.
- **Main with MTP refused the 512K request with 507:** the tier of experts kept 14.80 GiB and
  could not give up 48.6 MiB for K and V. The branch's next run served the same request (nothing
  of the RAM plan differs between the builds).
- With MTP, 84 to 279 resolves of a run were short of copies of far blocks. Without drafters
  there were none.

Both cards with MTP (`--devices 0,1`, the rest as above, 11:32 to 11:50, loads 2.2 and 2.1). The
load splits every layer between the cards, and the tensor split launches its kernels one by one,
so only the block scores' change reaches it:

| Run | 5K | 127K | 512K |
| --- | --- | --- | --- |
| main | 99.5 | 80.9 | 72.4 |
| branch | 99.4 | 79.4 | 71.9 |

The same within the runs' spread.

## Decode at depth: the block scores and the copies for windows (2026-12-15, branch `model/decode-2`, #333)

Decode still falls about 24 % from 5K to 508K (above). Two parts of what a step pays with depth:

**The block scores read every pooled key, at the card's bandwidth.** `qsa_select_bench` (10
layers, the 35B's 4 heads of 128, RTX 4070, under the exclusive lock, loads 1.4 to 3.2), the
microseconds of the block scores per layer:

| Cells | Keys | 1 row | 4 rows, one key a turn | 4 rows, two keys a turn |
| --- | --- | --- | --- | --- |
| 131 072 | f32 | 38.7 to 39.0 | 48.1 to 51.0 | 43.4 / 44.3 |
| 131 072 | f16 | 21.8 to 22.5 | 43.1 to 47.5 | 42.0 / 42.5 |
| 524 288 | f32 | 148.0 to 148.7 | 163.9 to 170.2 | 158.1 / 158.7 |
| 524 288 | f16 | 76.9 to 77.8 | 137.6 to 150.9 | 135.0 / 141.6 |

- One row at 524 288 cells reads 64 MiB of f32 keys a layer in 148 us: 453 GB/s, about 90 % of
  the card. A decode step of the 35B pays 1.5 ms for them at 512K, and no kernel of the same
  bytes can spare much of it.
- f16 keys halve the bytes and the time of one row (0.7 ms a step at 512K) and the VRAM the keys
  take (1.22 MiB per 1000 cells as f32, 640 MiB at 512K). The reference defines f32 (the fork keeps the
  pooled keys in the cache's type, and either format can flip near-equal scores), so f16 had to
  be measured first: the picks, the logits and the greedy tokens at 128K to 512K (the owner's
  plan on #333). Measured in "f16 pooled keys" below; decided 2026-12-19 (#436): the server
  serves f16 and has no option for it, and the model crate's `mixture::Options` default to f16.
- The scores of a group of rows (a window of drafts) now read two keys a turn of the warp
  (`q4_block_scores` in `q4_indexer.cuh`): 6 to 12 % faster at four rows with f32 keys, the bits
  of every score the same (`windows_score_and_select_as_one_row_at_a_time`). One row keeps one
  key a turn: two read its f32 keys no faster and its f16 keys 8 % slower.

**The copies of far blocks, sized for one row, are short for windows; more cost more.**
`qwen4exp_run` (release, RTX 4070 alone, 131 072 tokens of context in 262 144 cells, every page
far but page 0, `--ram-gib 14`, 64 decode steps and 64 windows of 4 rows; A B A B over the
copies a layer, 08:16 to 08:41, loads 6.0 to 7.8):

| Copies a layer | Decode step | Window of 4 | Window resolves short of slots | Far blocks from copies (windows) |
| --- | --- | --- | --- | --- |
| 1 024 | 15.71 ms | 22.93 ms | 387 of 690 | 80.1 % |
| 4 096 | 16.04 ms | 23.49 ms | 0 | 93.7 % |
| 1 024 | 14.93 ms | 23.03 ms | 486 of 690 | 78.7 % |
| 4 096 | 16.10 ms | 23.70 ms | 0 | 93.6 % |

4 096 copies serve every window from its slots, but their VRAM (about 130 MiB more) is expert
slots, and both a decode step and a window are slower by 0.5 to 0.8 ms. The load's size (twice a
row's picks for every sequence) stays.

## Prompt speed: the n-gram rows and streamed experts (2026-12-14, branch `model/prompt-speed`, #304)

UD-Q4_K_XL on the RTX 4070 alone (`--devices 0 --context 131072 --ram 16G`), greedy, prompts of
4036, 33689 and 121352 tokens after a warm prompt of 5029; each run under the quiet lock
exclusive, a fresh server and prompt cache each. Crucial P3 (QLC, no DRAM) holds the model.

**Where a 4K prompt's time goes** (nsys, main + the rows' wait at layer 1, exclusive): 2463 ms
from the first copy to the last kernel; kernels 1295 ms, uploads 643 ms (13.7 GiB at
21.3 GiB/s), of them 440 ms with no kernel running, 728 ms with neither. About 640 ms of that
idle time is the wait for the n-gram rows before layer 1: 16 rows a token, each a 4 KiB read
(43652 reads for 64576 rows). A 32768-row pass waits 2.2-3.5 s for its 524288 rows (275 k
reads), and every pass of a long prompt waits again: 11.5 s of the 121K prompt's 59.6 s.

**Streaming alone** (layer L+1's RAM-held experts into transit while L computes, consumed by the
transit rounds after the record), transit of one or two layers' misses (seconds):

| run (load) | 4K | 32K | 121K |
|---|---:|---:|---:|
| off, 1 (9.1) | 2.45 | 17.95 | 59.56 |
| two layers, 1 (1.1) | 2.55 | 18.34 | 58.97 |
| one layer, 1 (5.0) | 2.45 | 18.24 | 59.99 |
| off, 2 (7.2) | 2.50 | 17.91 | 59.32 |

It streamed (the 4K prompt's misses from RAM fell from 5421 to 1397) and gained nothing: the
trace with two layers has the same 474 ms of uploads alone. The streamed experts still waited
for the transit rounds, each after the host saw the record and the round before had run. Two
layers of transit took 280 VRAM slots (3640 to 3360) and brought more drive misses (32K: 327
to 522).

**The row reader's depth** (32 now; Strata reads 256 at once), streaming off, the rows' wait:

| depth | 4K, ms | 32K, ms |
|---|---:|---:|
| 32 | 638, 616 | 2209, 2212 |
| 128 | 491, 3634 | 404, 7950 |
| 256 | 3244, 1503 | 323, 401 |

Deeper queues are sometimes five times faster and sometimes far slower on this drive; 32 is
steady. The depth stays.

**Streamed experts in the first round** (the next layer's first round computes what arrived in
transit, before its record reaches the host) and **the next pass's rows read ahead**, against
main, in turn (seconds; `read ahead` has streaming off, `both` has it on with two layers of
transit):

| run (load) | 4K | 32K | 121K |
|---|---:|---:|---:|
| main, 1 (5.1) | 2.44 | 17.83 | 75.73 |
| read ahead, 1 (3.4) | 7.74 | 22.79 | 51.38 |
| both, 1 (3.3) | 2.50 | 18.29 | 53.07 |
| main, 2 (1.8) | 2.44 | 17.83 | 59.16 |
| read ahead, 2 (9.4) | 2.79 | 19.98 | 53.32 |

The 121K prompt's later passes waited 18-40 ms for their rows instead of 2.1-3.5 s, and the
prompt took 51-53 s against 59 s (main's first run, 76 s, waited on the drive throughout). At 4K
and 32K the read ahead was slower than main in both turns: 2.79-7.74 s against 2.44 s, and
19.98-22.79 s against 17.83 s. These prompts are one pass (the 32K one and a pass of 921 rows,
whose rows are read ahead while the first computes), and their first pass now waits for its rows
at layer 1 instead of before layer 0. In the first turn the first pass waited 4.9 s and 7.8 s for
its rows (the drive busy), and the second turn ran at a load of 9-24; neither cause was checked by
a repeat. The binary of these runs was `sp-v3` with streaming switched off by a knob
(`ARES_SP_NOSTREAM=1`), not the branch's last commit. Streaming with the first round gained
nothing over the read ahead alone, and is left out.

**The branch's last commit against main** (2026-12-15, 02:44-03:24, release builds of 2e421934
and a64bdeff, one RTX 4070, `--devices 0 --context 131072 --ram 16G`, under `quiet.sh exclusive`;
each run waited for the 1-minute load to fall below 1.5, or 4 minutes, and the load at its start is
noted). The runs came in the order below. A main run at 01:21 is left out: it ran while /home's
btrfs was stalled on metadata space, and took 7.20, 48.51 and 163.59 s.

| run (load) | 4K | 32K | 121K |
|---|---:|---:|---:|
| read ahead, 1 (1.41) | 2.41 | 19.07 | 65.02 |
| main, 1 (1.39) | 3.14 | 21.34 | 71.99 |
| main, 2 (1.44) | 2.45 | 17.94 | 59.61 |
| read ahead, 2 (1.46) | 2.41 | 17.15 | 51.24 |

At 4K and 32K the read ahead is not slower: 2.41 s in both runs against 2.45-3.14 s, and
17.15-19.07 s against 17.94-21.34 s. At 121K the best runs are 51.24 s against 59.61 s (14 % less),
and the spread between runs of the same binary is 12-14 s. The store's counters agree between the
sides (RAM misses 4939-4978 at warm-up, 21523-21646 at 121K; drive misses 927-1001 at 121K).

## The MTP links over a window (2026-12-15, branch `model/drafting`, #327)

Strata's drafter attends densely over its newest 32 768 cells in a ring in VRAM. The branch lets
the 35B's MTP links do the same past the indexer's dense limit (`--mtp-window on`): the load
measures what a link's attention costs over the indexer's picks at depth and over windows in
VRAM, and takes the widest window that costs no more. On the RTX 4070 it took 19 068 to 22 364
cells, held by copies of 4 769 to 5 593 far blocks (11.4 to 13.0 MiB).

`ares --devices 0 --ram 20G --context 532480 --parallel 1 --drafters <unsloth's MTP file, Q8_0>`,
UD-Q4_K_XL on the RTX 4070 alone, release builds of main (ee121af9) and the branch (998f6201),
the usage profile copied fresh for every start. One text, each prompt a prefix of the next (the
prompt cache keeps the shorter), then a question; each depth at temperature 0.6, 0.95 and 1.0
(top-k 20), 256 tokens. Under `quiet.sh exclusive`, main then the branch in each round, the load
at each start noted. Decode tokens per second, and tokens per verified window
(1 + accepted / windows, `drafts.windows`), at 0.6 / 0.95 / 1.0:

| Round (load) | Depth | main tok/s | branch tok/s | main tok/window | branch tok/window |
| --- | --- | --- | --- | --- | --- |
| 1 (2.8, 2.0) | 168K | 61.8 / 67.8 / 68.5 | 62.4 / 67.9 / 70.3 | 1.59 / 1.57 / 1.60 | 1.57 / 1.55 / 1.56 |
| 1 | 508K | 56.7 / 63.5 / 72.9 | 53.8 / 59.4 / 69.2 | 1.83 / 1.62 / 1.66 | 1.33 / 1.40 / 1.57 |
| 2 (3.8, 2.8) | 128K | 63.6 / 68.1 / 74.2 | 61.7 / 65.1 / 68.3 | 1.61 / 1.56 / 1.62 | 1.58 / 1.49 / 1.64 |
| 2 | 384K | 63.1 / 61.8 / 68.6 | 66.6 / 59.6 / 71.4 | 1.96 / 1.79 / 1.82 | 1.70 / 1.74 / 1.70 |
| 2 | 508K | 62.6 / 70.7 / 80.8 | 60.5 / 48.6 / 65.8 | 2.05 / 2.01 / 2.18 | 1.95 / 2.01 / 2.03 |
| 3 (8.9, 2.9) | 128K | 60.3 / 68.8 / 75.2 | 56.8 / 65.4 / 73.7 | 1.51 / 1.57 / 1.67 | 1.43 / 1.49 / 1.61 |
| 3 | 384K | 70.5 / 74.5 / 72.6 | 66.2 / 62.6 / 63.8 | 1.71 / 1.70 / 1.58 | 1.59 / 1.69 / 1.67 |
| 3 | 508K | 57.4 / 72.1 / 73.3 | 60.4 / 69.8 / 64.3 | 1.63 / 1.62 / 1.62 | 1.79 / 1.91 / 1.73 |

(Round 1 asked 168K and 508K; two 384K replies of the branch ended at 128 and 145 tokens.
Round 3's main side began at a load of 8.9.) A link cost
1.40 to 1.42 ms with the window against 1.43 to 1.50 ms over the indexer's picks: the indexer's
part of a link is small beside the block's experts and the draft head. What the links drafted
right fell: the first link 442 of 745 verified drafts against 475 of 756 over round 2 (0.59
against 0.63), and about 0.53 against 0.60 over the 128K requests alone, where the window of 19K
cells leaves out 109K cells the indexer could pick. In two of five 508K starts of the branch the
block's first chains after the prompt drafted badly (4 of 26 and 10 of 53 drafts right in the
first request) and the policy then asked it little (26 and 49 links in its three 508K requests,
against 266 of main's in round 1 and 333 in another start of the branch); main did the same once
(17 of 77 in round 3), so that is not the window's. Read where it lies, without the
copies, a window of 29 156 cells cost 2.57 ms a link at 508K.

No depth was faster in every round (384K gained at two temperatures in round 2 and lost at all
three in round 3; the branch's faster 508K run at 0.6 came where main's chains had failed), so
the window is off by default; the indexer's picks stay the
links' attention at every context length. The option stays for longer contexts and other cards,
where the indexer's scores over every pooled key cost a link more (about 1.1 ms at 768K on an RTX
4080); the option has since been removed.

## Prompt speed: the inbox by the cores, equal passes, a loan's experts in RAM (2026-12-15, branch `model/prompts-2`, #304, #248)

UD-Q4_K_XL on the RTX 4070 alone (`--devices 0 --context 131072 --ram 16G`), greedy, prompts of
929, 4036, 33689 and 121352 tokens after a warm prompt of 5029, 16 tokens written; a fresh server
and prompt cache each run, under `quiet.sh exclusive`, each run after the 1-minute load fell below
1.5 or 4 minutes (the load at its start is noted). A `btrfs balance` of /home (not ours) ran from
about 11:00; the runs after it name it.

**The gap between a layer's last round and the next layer's first kernel** (nsys, 4K prompt, main):
3.4-4.1 ms a layer, no kernel running. The host had enqueued the next layer's guesses (about 85
experts, uploads on the upload stream) and then the layer's first micro-batch, whose inbox
(record, plan, hands; about 30 KB) went up by a copy on the compute stream. Copies reach the
link's copy engine in the order their streams get to them, so the inbox waited behind every
guessed upload (802-806 ms in the trace). Guessing a layer after its first four micro-batches
instead (the ring sends four ahead) moved the wait into the layer: the second micro-batch's inbox
waited behind them (M phase 27.6 ms against 23.6; span 2554 ms against 2444).

**The inbox by the cores.** A copy kernel (`ares_copy_bytes`, 16-byte words) reads the inbox,
the n-gram rows and the embeddings from the ring's page-locked buffer, mapped for the device; no
copy engine, no queue. Trace of the 4K prompt: the gap 0.5 ms a layer (4.1), span 2364 ms (2444);
the layer's GEMMs ran about 10 % slower while the guessed uploads crossed the link beside them
(`mm_f16_q8_0` 10.3 ms a layer against 9.2), and the kernel adds 40 ms over the prompt.

**Equal passes.** A prompt longer than a pass (32768 rows) was read as 32768 rows and the rest:
the 33689-token prompt's second pass of 921 rows took 1.9 s of 17.6 (every expert brought for a
few rows, the CPU's share waited for). Read in the fewest passes of equal rows (two of 16845), the
loan is half as large (the VRAM tier kept 3237 slots during the prompt instead of 2920) and the
drive misses of that prompt fell from 359-382 to 4-6.

**First A/B** (`ab1`, 2026-12-15 09:30-10:30, one run a hold). `c3` is main with the inbox by
the cores, a layer guessed after its first micro-batches, equal passes, and guesses holding the
share of transit slots their class is named; `t1` is `c3` with a transit pool of a whole layer's
misses. Seconds; the plan's slots in VRAM after the name (see below):

| run (load) | 1K | 4K | 32K | 121K |
|---|---:|---:|---:|---:|
| main, 1 (1.44), 3600 | 0.84 | 2.29 | 17.46 | 59.09 |
| c3, 1 (1.38), 3600 | 0.81 | 2.13 | 13.84 | 50.19 |
| t1, 1 (1.41), 3760 | 0.88 | 1.93 | 13.70 | 51.48 |
| main, 2 (1.48), 3840 | 0.81 | 2.27 | 17.60 | 79.73 |
| c3, 2 (1.48), 3600 | 0.82 | 2.13 | 13.84 | 50.13 |
| t1, 2 (1.39), 3520 | 0.89 | 1.94 | 13.62 | 50.19 |

The 32K prompt's drive misses: main 359 and 382, `c3` 4 and 6. Main's second 121K run waited on
the drive throughout (79.73 s).

**Pieces that gained nothing** (`ab2`, one binary with a knob per piece, two rounds, the 4K prompt
in 2.13-2.15 s in every run of 3600 slots): guesses holding the share of transit slots their class is
named (not half), guesses of a pass named by the rows the expert's heat expects (not alike), and
the CPU's share not counting experts a guess has brought into transit. All three are left out:

| side (3600 slots) | 1K | 4K | 32K |
|---|---:|---:|---:|
| guess share half, 1 / 2 (1.38 / 1.40) | 0.83 / 0.85 | 2.13 / 2.14 | 13.96 / 13.95 |
| guesses alike, 1 / 2 (1.41 / 1.39) | 0.81 / 0.84 | 2.15 / 2.14 | 13.92 / 13.84 |
| CPU's share as on main, 1 / 2 (1.42 / 1.42) | 0.85 / 0.84 | 2.14 / 2.14 | 13.88 / 13.86 |
| `c3` above (none of the three but the share) | 0.81 / 0.82 | 2.13 / 2.13 | 13.84 / 13.84 |

Each piece switched off alone left the times where they were with all of them, and `c3`, which
lacks two of them, is as fast.

A transit pool of a whole layer's misses (not half) read the 4K prompt in 1.92-1.96 s against
2.13-2.15, the 1K prompt in 0.85-0.90 s against 0.81-0.85, and took 80 expert slots from VRAM
(3520 against 3600): left out, as for decode the slots count.

**The plan of the load flips.** At `--context 131072` the near pages of K and V are planned by
a price measured at load (a cell read from RAM, 62.5-66.0 ns a decode row and layer here): below
about 64 ns the plan keeps the first 275 pages near and 3840 expert slots, above it 755 pages and
3600 slots. Runs of the two plans are not comparable (this branch's 4K prompt: 2.33-2.69 s with
3840 slots, 2.13 s with 3600); the bench loads again until the plan keeps 755 pages (`NEAR=755`).

**The inbox by the cores, and #248's loan, each switched off** (`ab3`, one binary `c5` with
knobs, every run of 3600 slots; `c5` is the branch's last commit plus the #248 change below;
`no #248` is its behaviour without that change, the branch as committed; `inbox by copy engine`
also guesses the next layer after the layer's last round, as main):

| run (load) | 1K | 4K | 32K | 121K |
|---|---:|---:|---:|---:|
| main, 1 (1.43) | 0.86 | 2.29 | 15.65 | 67.51 |
| c5, 1 (1.48) | 0.83 | 2.15 | 13.92 | 50.17 |
| inbox by copy engine, 1 (1.49) | 0.81 | 2.28 | 14.18 | 50.64 |
| no #248, 1 (1.45) | 0.82 | 2.14 | 13.89 | 50.24 |
| no #248, 2 (1.46) | 0.81 | 2.14 | 13.92 | 50.26 |
| inbox by copy engine, 2 (1.49) | 0.83 | 2.31 | 14.18 | 50.64 |
| c5, 2 (1.42) | 0.85 | 2.15 | 14.01 | 50.58 |
| main, 2 (1.48) | 0.83 | 2.28 | 17.57 | 51.30 |

The second round ran in the reverse order. The inbox by the cores reads the 4K prompt 6 % faster
(2.14-2.15 s against 2.28-2.31), the 32K one 1-2 % (13.89-14.01 against 14.18), and the 1K and
121K ones as fast (0.81-0.85 and 50.2-50.6 s both). The branch as committed (`no #248`) against
main: 0.81-0.82 s against 0.83-0.86 at 1K, 2.14 against 2.28-2.29 at 4K (-6 %), 13.89-13.92
against 15.65-17.57 at 32K (-11 to -21 %), 50.24-50.26 against 51.30-67.51 at 121K; main's 121K
prompt varies with the drive (51.3 to 79.7 s in four runs today), the branch's by 0.4 s. The
32K prompt's drive misses: 2-6 on the branch, 354-380 on main.

**#248, a loan's experts in RAM.** At `--ram 16G` the tiers have 10 720 places for 10 240 experts
(3600 in VRAM, 7120 in RAM: 178 a layer for its 166 experts beyond VRAM), yet 230-250 experts
were outside both after each prompt and 460-550 during the 121K one (the new gauge
`ares_expert_outside_experts`), while RAM held 700-730 copies of VRAM experts. A pass lends VRAM
for its rows: a 30K-row pass of the 121K prompt takes about 650 slots, 16 a layer, which evicts
each layer's coldest VRAM experts while it holds, and the pass picks nearly all of them. Their
RAM copies are worth keeping then, so the 12 spare RAM slots of a layer do not cover the 16, and
an outside expert, colder than every RAM member, never gets in: the coldest 4-6 of a layer stay
on the drive, about 800 drive misses over the prompt's four passes, waited for 65-276 ms of 50 s.
A change that counted the loan's evictions in the RAM tier's worth and plan (the fewest VRAM slots
a layer kept while lent, and a tier planned for the widest loan) left the drive misses where they
were (801 against 797 at 121K): the tier has no room for them at 16G, and is left out. The 32K
prompt's 359-382 drive misses were the loan of its 32768-row pass, gone with equal passes.

**Two cards** (`f2`, 14:07-14:22, RTX 4070 + RTX 3060 with the P2P driver, `--devices 0,1
--context 131072 --ram 16G`, one hold, A B B A; `branch` is `c5` without #248, the branch as
committed). The cards share every layer, each owning the experts its VRAM room says (98 and 142
slots a layer):

| run (load) | 4K | 32K | 121K |
|---|---:|---:|---:|
| main, 1 (1.48) | 6.16 | 26.33 | 83.97 |
| branch, 1 (1.40) | 6.26 | 24.86 | 83.55 |
| branch, 2 (1.49) | 6.02 | 24.93 | 86.27 |
| main, 2 (1.40) | 5.83 | 26.00 | 82.68 |

The branch reads the 32K prompt 5 % faster (equal passes) and the others as main does. On two cards
the branch reads prompts 1.7 (121K) to 2.9 (4K) times slower than on the RTX 4070 alone (#196). The
store waited 0.15-0.57 s a prompt for the drive, though it counted 1500-8000 drive misses (its RAM
tier is 1120 slots, as VRAM holds 9600 of the 10 240 experts). The RTX 3060 owns about 60 % of each
layer's experts with less than half the RTX 4070's compute, so a pass, which is compute-bound, waits
for it at every layer.

**Two cards again** (fix round, the review's finding that `f2`'s means leaned slower). A second
hold (`g2`, 17:11-17:33, A B A B, `branch` = 719bfd55) drew different load plans by side: both
branch runs kept 734-745 near pages and 3680 expert slots on the RTX 4070, both main runs 275 and
3920, so it compares plans as much as builds (4K 5.92 and 5.76 s against main's 6.19 and 5.71,
121K 85.70 and 81.61 against 84.25 and 82.24). A third (`g3`, 18:35-18:53, A B A B, `branch` =
the fix round's 50bedc99, every run loaded until it kept at most 500 near pages, as `f2`'s all
did; load 1.41-1.49 at each start, the first main run's five-minute load 17.9):

| run | 4K | 121K |
|---|---:|---:|
| main, 1 | 6.09 | 89.33 |
| branch, 1 | 5.82 | 83.30 |
| main, 2 | 5.81 | 82.76 |
| branch, 2 | 5.92 | 83.00 |

Over `f2` and `g3`, four runs a side of one plan: 4K main 5.97 s, the branch 6.01 (+0.6 %); 121K
main 84.69 (83.14 without the disturbed 89.33, which also wrote at 14.7 tokens/s against 29-35),
the branch 84.03. The branch is as fast as main on two cards.

**One card, the fix round's tree** (`g1`, 19:24-19:33, `--devices 0`, every run with at least 500
near pages and 3600 slots, A B A B, load 1.39-1.46 at each start; `branch` = 50bedc99, which cuts
at the widest pass only where passes read the drive and logs that the tiers here hold a place for
every expert): 4K main 2.42 and 2.42 s, the branch 2.28 and 2.29 (-6 %); 32K main 17.42 and 17.18,
the branch 14.01 and 13.94 (-19 %). Both sides read a little slower than at noon (ab3: 2.28 and
2.14), the gains are the same.

**384K on one card** (`f384a`, 14:49-15:06, `--devices 0 --context 401408 --ram 20G`, one hold,
A B B A, a prompt of 363 217 tokens after the warm one; 3640 VRAM slots in every run):

| run (load) | 363K, s | tokens/s | drive misses |
|---|---:|---:|---:|
| main, 1 (1.45) | 182.08 | 1994.9 | 3978 |
| branch, 1 (1.46) | 180.11 | 2016.7 | 3307 |
| branch, 2 (1.37) | 180.38 | 2013.7 | 3458 |
| main, 2 (1.24) | 182.15 | 1994.0 | 3778 |

One per cent: twelve passes of about 30 270 rows against eleven of 32 768 and one of 2769, and the
inbox by the cores. On both cards (`f384b`, 15:27-15:52, `--devices 0,1`, same prompt, A B B A):
main 277.21 and 283.53 s, the branch 291.64 and 273.80 s, the same within the spread (1245-1327
tokens/s, against 1994-2017 on the RTX 4070 alone). The store counted 23 000 drive misses on two
cards and waited 0.54-0.56 s for the drive in each run. The prompt indexer's scores on tensor
cores (item 7 of the Strata report) were not taken up.

## The far stage's room against the context (2026-12-15, #342)

A pass keeps a copy of one layer's far K and V (the stage) first in its loan of VRAM, and the
copy has to lie in one piece of the loan: the spare slots of the largest expert pool
(`PassLayout::new`, `ExpertStore::lendable_pieces`). The load reserves it for every far slot of
the context, `(context / 128 - near pages) x 136 KiB` (K and V in q8, two heads of 256), and the
pass is as wide as fits beside it (`runtime/parts.rs`, `lend`; the same at c8eaf754 and
37d7152a). At run time the copy holds the slots the prompt reaches, never more, so within one
load it does not run out part-way through a prompt. Where it does not fit beside a pass of the
parts' own rows and one, the load reads prompts without passes for the whole context, and the
log says so after a plan line that still names passes:
`WARN the expert slots cannot lend for a prompt read layer by layer: a prompt read alone takes
steps of 256 rows`. Every prompt step then reads its far picks over the link.

UD-Q4_K_XL on the RTX 4070, `--devices 0 --ram 12G`, load only:

| `--vram` | `--context` | Near pages | Room for expert slots | Stage | Passes |
| --- | --- | --- | --- | --- | --- |
| (all) | 1 048 576 | 46 | 6.85 GiB | 1.06 GiB | 32 768 rows |
| 9G | 1 048 576 | 34 | 4.34 GiB | 1.06 GiB | 32 768 rows |
| 7G | 524 288 | 26 | 3.10 GiB | 0.53 GiB | 32 768 rows |
| 7G | 786 432 | 36 | 2.71 GiB | 0.79 GiB | none |
| 7G | 1 048 576 | 41 | 2.33 GiB | 1.06 GiB | none |
| 6G | 1 048 576 | 34 | 1.34 GiB | 1.06 GiB | none |

The IQ3_XXS (GSQ-RCO) at `--ram 14G` (every expert in RAM): 286 near pages at 262 144 and 486 at
1 048 576, copies of 4096 far blocks a layer, passes of 32 768 rows at both.

One point on each side of the limit, the branch's build (1e4349ec), `--vram 7G --ram 12G`, a
prompt of 28 511 tokens (repository text), `quiet.sh shared`, load 8.6 and 2.3 at the starts:

| `--context` | Passes | Prompt | Experts read |
| --- | --- | --- | --- |
| 524 288 | 32 768 rows (32 near pages, room for expert slots 3.09 GiB) | 25.2 s, 1132 tokens a second | 7.0 GB |
| 786 432 | none, the WARN line (28 near pages, 2.72 GiB) | 257.8 s, 111 tokens a second (128 falling to 95 by 4096 tokens) | 318 GB |

Without passes the prompt runs in steps of 256 rows, and each step brings what it misses of
every layer's experts again: 45 times the experts' bytes, which is most of the tenfold time here
(the far picks read over the link come on top; `--vram 7G` leaves the slots little). On a card
with every expert in RAM and slots to spare the far reads would be the larger part.

A prompt of 221 850 tokens on main at `--context 262144 --ram 12G` (33 near pages, passes of
32 768 rows) read at 1871 tokens a second; by 16K: 2293 to 2430 up to 49K, 1766 to 1828 at 116K
to 164K, 1619 to 1660 at 182K to 214K, 1423 in the last 7.6K. A steady fall with depth, no
cliff, and no far block read in place.

For #342 this rules the stage out. The report's 768K and 1M prompts ran on one load at
`--context 1M`; a load whose stage does not fit has no passes for any prompt, so it would have
read the 768K prompt slowly too, and the 1M prompt from its start. The 768K prompt read at about
2186 tokens a second and the 1M prompt slowed only in its last ~250K: that load had passes. The
stage is a limit at load time of its own (fix not built: passes without a stage where it does
not fit). A rate that falls at a depth inside one load was not reproduced here. Left to look
at: the MTP block's far reads over the link, far blocks read in place
(`ares_far_block_in_place_total`), and whether the far copies of #318 run short of slots near
790K cells (`ares_far_block_short_total`).

## f16 pooled keys: what they change at 128K to 512K (2026-12-16, branch `model/keys-f16`, #333)

The owner's rule on #333: f16 keys become the default if what they change is no larger than the
q8-against-f16 noise of K and V, the drafter accepts no less, and only near ties flip.

**How it was measured.** `qwen4exp_run --divergence DIR` (new, `examples/qwen4exp_divergence/`):
the text read in steps of 2048 rows to each depth, then 16 probed steps of 8 rows (the next tokens
of the text), whose logits it writes in f32 and, for every second row past the dense limit, each
attention layer's queries and pooled keys (`Probe::indexer_slot`, `Part::read_indexer`): on the
host it scores every block from the f32 keys and from the same keys rounded to f16 and selects by
the model's rule both ways; then 256 greedy tokens. `--compare A,B` sets two such directories
against each other (KL of every row's next-token distribution, top-1, the likelihood of the
text's next tokens, the first greedy token that differs). UD-Q4_K_XL on the RTX 4070 alone, 532 480
cells, every page far but page 0 with 1 024 copies of far blocks a layer, `--ram-gib 4 --serve
stream --in-ram off` (every miss uploaded), the shared lock; loads 1.2 to 1.5 unless named.
Runs: A f32 keys, K and V q8; B f16 keys, q8; C f32 keys, K and V f16.

**Two runs of the same settings already differ** (16K, f32): a wide step's experts add with
`red.add` in schedule order (experts.md), so the context's state differs from run to run. Two
runs read in steps of 2048 rows: KL mean 0.19 (median 0.027), top-1 the same in 13 of 16 rows,
greedy parts at token 7; at `--ram-gib` 10 against 6: KL mean 0.07, greedy parts at 11. Read in
steps of 8 rows, the same settings give the same bits (KL 0, the same 32 greedy tokens), at
170-200 tokens/s. So the logits of A against B carry the run's own noise; the picks are exact: they
come from one run's own queries and keys, f32 against f16.

**Picks** (A, f32 keys: each row's selection from its own keys against the same keys rounded to
f16; rows of layers = 64 probed rows x 10 attention layers; run C, f32 keys beside f16 K and V,
gives the same on its own prose context: cells differ in 152, 160 and 182 of 640, swapped ranks
509 to 515):

| Text, depth | Rows of layers with a block swapped | Rows whose cells differ | Tokens with a swap in some layer | Blocks in common | Ranks of the swapped blocks | Largest relative gap |
| --- | --- | --- | --- | --- | --- | --- |
| prose, 131 072 | 127 of 640 (19.8 %) | 177 (27.7 %) | 57 of 64 | 99.960 % | 509-515 | 2.2e-4 |
| prose, 393 216 | 140 (21.9 %) | 187 (29.2 %) | 59 of 64 | 99.957 % | 509-515 | 2.2e-4 |
| prose, 524 288 | 135 (21.1 %) | 186 (29.1 %) | 57 of 64 | 99.958 % | 508-516 | 2.4e-4 |
| code, 131 072 | 65 (10.2 %) | 99 (15.5 %) | 43 of 64 | 99.980 % | 510-515 | 1.8e-4 |
| code, 393 216 | 136 (21.2 %) | 176 (27.5 %) | 57 of 64 | 99.958 % | 508-515 | 1.8e-4 |
| code, 524 288 | 119 (18.6 %) | 168 (26.3 %) | 60 of 64 | 99.963 % | 509-516 | 1.8e-4 |
| German, 131 072 | 118 (18.4 %) | 153 (23.9 %) | 56 of 64 | 99.964 % | 509-515 | 2.3e-4 |

The German text (Buddenbrooks, Der Zauberberg, Die Elixiere des Teufels, Dr. Mabuse) went to
131 072 tokens only, in holds of the GPU of about 12 minutes.

A row's cell budget takes 512 whole blocks and the first cells of a 513th (ranks 0 to 512 of the
f32 order); every swapped block held a rank from 508 to 516, one block a row (two in 14 of 4 480
rows), with scores within 2.4e-4 of the block it changed places with (relative). "Cells differ"
adds the rows where only which block gives its partial cells changed. Every layer flips alike
(4 to 26 of 64 rows each). Only near ties flip, but most tokens see one in some layer.

**Logits** (128 rows a depth, prose; NLL is the mean negative log-likelihood of the text's next
token, the difference with its standard error over the rows):

| Depth | A against B (keys): KL mean / median / p90 | top-1 | NLL A, B | A against C (K and V): KL mean / median / p90 | top-1 | NLL A, C |
| --- | --- | --- | --- | --- | --- | --- |
| 131 072 | 0.034 / 0.017 / 0.067 | 91.4 % | 1.993, 2.001 (+0.008 +- 0.025) | 0.035 / 0.018 / 0.075 | 93.0 % | 1.993, 1.992 (-0.001 +- 0.024) |
| 393 216 | 0.024 / 0.012 / 0.052 | 91.4 % | 2.408, 2.403 (-0.005 +- 0.019) | 0.020 / 0.009 / 0.050 | 92.2 % | 2.408, 2.406 (-0.002 +- 0.020) |
| 524 288 | 0.021 / 0.010 / 0.046 | 89.8 % | 2.287, 2.275 (-0.012 +- 0.020) | 0.017 / 0.011 / 0.037 | 91.4 % | 2.287, 2.272 (-0.015 +- 0.014) |
Code (128 rows a depth; no C run): A against B KL mean 0.0042, 0.0090 and 0.0055 (medians 2e-4,
1e-3, 5e-5), top-1 96.9, 98.4 and 98.4 %, the NLL differences -0.006 +- 0.011, +0.003 +- 0.011 and
+0.007 +- 0.008 (A: 0.603, 0.721, 0.293 nats); greedy from 524 416 the same for 151 tokens.
German, 131 072 (B read under loads up to 36): KL mean 0.011 (median 0.0065, p90 0.028), top-1
93.8 %, NLL 2.408 and 2.370 (-0.039 +- 0.028); greedy parts at token 4.

B against C: KL 0.036 / 0.022 / 0.021 (means), top-1 89 % at every depth. The three pairs differ
alike, at the level two runs of one setting differ by: what f16 keys change in the logits is
lost in what a wide step's order of sums changes, as is what f16 K and V change, and neither
moves the text's likelihood measurably. Greedy from 524 416 tokens: A and B part at token 6, A
and C at token 0.

**The logits without run noise** (after the branch's review: the comparison above cannot tell
an effect below the run's own noise). The same three settings read in steps of 8 rows, which
give the same bits from run to run (A twice on prose at 128K: KL 0, the same 64 greedy tokens),
`--ram-gib 4` for prose and 12 for code and German, 16 probed steps of 8 rows at the depth, 64
greedy tokens; the shared lock, loads 1.0 to 1.3 (A prose 10, A2 4.5, B German 4.7). Each pass to
128K held the GPU 7 to 16 minutes; code to 128K at `--ram-gib 4` did not finish in a hold of 30
minutes (its misses), so code ran to 64K too and then to 128K at 12 GiB. "B against C" is the
paired difference KL(A,B) - KL(A,C) over the rows, with its standard error, and the ratio of the
means with a bootstrap 95 % interval (20 000 resamples of the rows):

| Text, depth | A against B (keys): KL mean / median / p90 | top-1 | NLL B - A | A against C (K and V): KL mean / median / p90 | top-1 | NLL C - A | B against C | Ratio (95 %) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| prose, 131 072 | 0.0274 / 0.0154 / 0.075 | 91.4 % | +0.007 +- 0.022 | 0.0267 / 0.0130 / 0.068 | 95.3 % | -0.011 +- 0.027 | +0.0007 +- 0.0023 | 1.03 (0.87-1.22) |
| code, 65 536 | 0.0059 / 0.0001 / 0.008 | 98.4 % | +0.034 +- 0.026 | 0.0039 / 0.00003 / 0.014 | 97.7 % | -0.004 +- 0.013 | +0.0020 +- 0.0027 | 1.51 (0.63-3.29) |
| code, 131 072 | 0.0045 / 0.0002 / 0.017 | 96.9 % | -0.014 +- 0.009 | 0.0057 / 0.0001 / 0.016 | 96.9 % | -0.017 +- 0.009 | -0.0013 +- 0.0007 | 0.78 (0.60-1.00) |
| German, 131 072 | 0.0113 / 0.0049 / 0.027 | 93.0 % | +0.035 +- 0.019 | 0.0152 / 0.0063 / 0.032 | 92.2 % | -0.013 +- 0.045 | -0.0039 +- 0.0023 | 0.74 (0.55-1.01) |

Top-1 against A, the rows where only B or only C differs: prose 7 and 2, code 1 and 2 (64K), 2
and 2 (128K), German 3 and 4; over the four 486 of 512 rows (B) against 489 (C). Greedy parts
from A: prose B at token 23, C at 1; code at 64K neither in 64 tokens, at 128K both at 13; German
B at 22, C at 6. The picks of these runs (A): a whole block swapped in 118, 73, 85 and 135 rows of
640 (18.4, 11.4, 13.3, 21.1 %), every one within 3 ranks of the edge, gaps up to 3.2e-4
(relative); coarse index 100 % as below. So at 128K what f16 keys change in the logits equals what
f16 K and V change, within the measurement: the means are 1.03, 0.78 and 0.74 times it (0.91
times over the three texts), but no interval excludes either side, and prose's top-1 leans
against f16 keys (7 rows to 2). At 384K and 512K only the wide runs above exist, whose noise
hides the difference (there the point estimates lean the other way: 1.2 times).

**Decode at depth and the drafts, through the server** (`ares --devices 0 --ram 14G --context
532480 --parallel 1 --keys f32|f16`, release build of the branch, every start from the same usage
profile of the experts; two requests of the prose, 131 072 tokens and then 524 288 (the prompt
cache keeps the first), a question, greedy, 256 tokens; under the exclusive lock). The load's plan
weighs copies of far blocks and near pages by prices it measures at load, which vary from start to
start; with f16 keys the VRAM of 320 MiB more goes to expert slots (160 more in the tool's runs).

| Round (time, load at the start) | Keys | Drafts | Slots in VRAM, copies | 131 072: tokens/s | 524 288: tokens/s | Drafts accepted |
| --- | --- | --- | --- | --- | --- | --- |
| 1 (01:02, 0.2) | f32 | MTP | 3 600, 1 024 copies | 75.1 | 46.3 | 132 of 225, 99 of 176 (57.6 %) |
| 1 (01:10, 3.2) | f16 | MTP | 3 800, none | 75.3 | 45.5 | 111 of 165, 124 of 233 (59.0 %) |
| 2 (03:39, 8.4) | f16 | none | 4 040, none | 69.5 | 51.3 | |
| 2 (03:45, 1.5) | f32 | none | 3 880, none | 67.3 | 46.5 | |
| 3 (08:19, 2.1) | f32 | none | 3 880, none | 66.3 | 45.7 | |
| 3 (08:25, 2.3) | f16 | none | 4 040, none | 69.4 | 51.6 | |

Without drafts, the same plan on both sides in rounds 2 and 3 (no copies; the f32 side keeps 53
near pages, f16 40): f16 decodes 3 to 5 % faster at 131 072 tokens and 10 to 13 % faster at
524 288 (19.4 against 21.9 ms a token), more than the block scores' 0.7 ms a step measured alone;
the experts' hits over a run 61.4 % against 61.0 %. Prompts read alike (2 334 to 2 351 tokens/s
at 128K; 1 478 to 1 561 at the rest). With the MTP block (round 1) the drafts were accepted alike,
57.6 % with f32 and 59.0 % with f16 (401 and 398 drafts), and decode was the same within its
spread; that round's f32 load took copies of far blocks and the f16 load did not.

The tool's decode at 524 416 tokens in the passes above (pinned: page 0 near, 1 024 copies,
`--ram-gib 4`, every miss uploaded; shared lock, loads 1.2 to 2.0), the median of 256 greedy
steps: prose A 19.2 ms, B 17.0 ms, C 20.7 ms; code A 42.1 ms, B 39.0 ms.

The agent replay (`tools/agent-replay.py`, its prompt growing to about 76K) was not run: at 76K
the keys take 93 MiB as f32 and 46 as f16, which spares their scores about 0.1 ms of a step of
about 13 ms and gives 23 expert slots, below the replay's spread from run to run.

**The decision**, by the owner's rule: only near ties flip (every swapped block within 3 ranks
of the edge, gaps up to 3.2e-4) and the drafts were accepted alike; but "no larger than q8
against f16 K and V" is not shown: at 128K the two are equal within the measurement (ratios 1.03,
0.78, 0.74; 0.91 over the texts), at 64K on code 1.5 with an interval of 0.6 to 3.3, and deeper
only the noisy wide runs exist. A first version of this section read the wide runs as meeting the
rule; the review asked for the comparison without run noise, above. The server first kept f32
behind a `--keys` option, and the owner decided on these numbers (2026-12-19, #436) to serve the
faster format (3 to 5 % at 128K, 10 to 13 % at 512K, 325 MiB of VRAM at 532 480 cells, 160
expert slots on the RTX 4070) with no option: `plan::SERVED_KEYS`, one constant. The dense
pipeline keeps f32. Flash-Next was not measured.

**The coarse index** (#333's plan: a run of 16 blocks keeps the per-dimension minimum and maximum
of its keys; a run whose bound, the sum over heads of relu(sum over d of max(q_d min_d, q_d
max_d)), stays below T, the score of the last block selected, is skipped): in every probed row
of every layer, at every depth and in every text, **100 % of the runs reach T** (2 048 to 8 194
runs a row), and 100 % reach T taken from the blocks of the 64 runs with the highest bounds.
Each of 128 dimensions takes the larger of its two products, so a run's bound lies far above the
scores of its blocks, and above T: no run can be skipped, and a pre-pass would only add its reads
(an eighth of the keys' bytes). Not built.

## Experts streamed ahead of the router, and the RAM tier's collapse in agent turns (2026-12-22 and 23, branch `experts/stream-prompts`, #304, #248, #211)

The branch began as two changes: a pass that reads a prompt layer by layer copied the experts VRAM
lacks to the card one layer ahead, before their router had run (#304), and the RAM tier kept a copy
of every expert, those VRAM holds too (#248). Its agent runs showed slower replies than main's, and
their cause is on main as well: the RAM tier gave nearly all it held for a few MiB of the prompt
cache's pages (#211). The fix of that stays. The stream is out again.

All runs: release builds, `--context 131072`, `--drafters mtp`, greedy, thinking off, on the RTX
4070 alone unless a table says otherwise. The host has 31 GiB. IQ3_XXS is Swift's GSQ-RCO file
(11.28 GiB of experts, all of them in VRAM and RAM); Q8_0 is Swift's file, whose experts do not fit
into both.

**The cause.** Every 64 steps the tier is held to the RAM slots that spare a step more per byte than
the prompt cache's pages do. The pages' worth is their hits times the time to compute a page again,
over the bytes of pages the cache has in RAM. In a replay those are one or two pages of 1.7 MB. When
a side request found its page there, a byte of the cache looked worth more than any slot of an
expert, and the tier gave all above its floor at once, for a cache that held 0.1 to 0.3 GiB and
wanted no more. After 64 steps without a hit it wanted all of it again and locked a piece before
every step (about 35 ms each).

`tools/agent-replay.py`, 50 turns, IQ3_XXS at `--ram 17G`, one run each under `gpu.sh shared` (load
12 to 31, so times across the rows say little):

| build (load) | pieces given at once | replies tok/s, by ten turns | experts from the drive | cache written |
|---|---|---|---:|---:|
| main | 22, 23, 1, 26 | 138, 130, 134, 103, 172 | 2183 | 0 |
| main + #248 | 182 (11.0 GiB), 143, 151 | 75, 26, 36, 173, 243 | 9442 | 2.33 GiB |
| main + the fix | none | 107, 125, 162, 146, 228 | 1173 | 0 |

With #248 the tier was 11.8 GiB instead of 4.3 to 5.2, so there was more to give, and that is the
branch's regression: 49 to 108 tok/s from the 11th turn on against main's 134 to 136 at
`--ram 21G` (exclusive holds), with the stream and without it. The cache's writes were the tier
taking its room back.

**The fix, on a file that fits into VRAM and RAM.** The same replay, IQ3_XXS at `--ram 17G`, main
against main with the fix in the order A B B A, one job under `gpu.sh shared` (load 17 to 19 at the
start of every run):

| build | wall s | prompts tok/s | first token s | replies tok/s | experts from the drive | pieces given |
|---|---:|---:|---:|---:|---:|---:|
| main | 156.4 | 569 | 2.6 | 74 | 23479 | 4 times |
| fix | 102.0 | 874 | 1.7 | 146 | 1315 | never |
| fix | 85.2 | 1018 | 1.5 | 170 | 1165 | never |
| main | 163.2 | 527 | 2.8 | 88 | 13329 | 3 times |

How far main falls varies from run to run: it gave 62, 62, 49 and 40 pieces in the first run here,
and 22, 23, 1 and 26 in the run of the table before, which took 90.4 s (load 19, 131 tok/s, 2183
experts from the drive), inside the fix's range. Other runs of the fix took 116 to 147 s at loads of
24 to 34. So main loses between nothing and about half, by how far the tier falls; the fix gave no
piece in 5 of 5 runs.

Later the machine's division got the same order (the slots worth more, what the cache takes, the
other slots), for a machine or a shared cap that leaves less than the limit. One more replay of that
build at the same settings (`gpu.sh shared`, load 12): 78.6 s, prompts 1134 tok/s, replies 143
tok/s, 41 experts from the drive, no piece given. The case it is for, a machine with less free
memory than the limit, is covered by host tests only and was not measured on a model.

**The owner's case: Q8_0 on the RTX 4070 alone.** `--ram 22G` left 3.16 GiB of the host's RAM
available at the load, too near the 3 GiB it must keep, so the runs took 19G alone on the machine
and 17G beside builds. `agent-replay.py` with 18 turns and a side request every 4 (so that the
second one falls into the run), `agent-load.py` with 2 agents of 4 turns.

Alone on the machine (`gpu.sh exclusive`, two holds, in the order of the rows):

| run | build | turns/min | prompts tok/s | first token s | replies tok/s | read from the drive GiB | tier GiB |
|---|---|---:|---:|---:|---:|---:|---:|
| replay | main | 6.4 | 185 | 7.8 | 40.0 | 149 | 17.4-17.7 |
| replay | fix | 7.2 | 202 | 7.2 | 39.0 | 144 | 17.4-17.7 |
| replay | fix | 5.5 | 149 | 9.7 | 34.8 | 143 | 17.4-17.7 |
| replay | main | 7.3 | 206 | 7.1 | 39.4 | 144 | 17.4-17.7 |
| 2 agents | fix | 3.9 | 207 | 14.4 | 16.3 | 101 | 17.5-17.7 |
| 2 agents | main | 4.5 | 237 | 12.6 | 17.6 | 102 | 17.5-17.7 |

The two are the same here: no side request found its page in RAM (the drive had taken it before), so
the tier kept its size on main too. The second run of each pair was the faster one, whichever build
it was; in the fix's slow replay the drive gave a fifth of its rate for a minute.

Beside other lanes' builds (`gpu.sh shared`, load 4 to 46, so the times across the rows say little),
`--ram 17G`:

| run | build | a page found in RAM after s | the tier after it GiB | experts from the drive | read from the drive GiB | wall s |
|---|---|---|---|---:|---:|---:|
| 30 turns, side request every 10 | main | 140, 294 | 15.5, then 1.8 from 424 s | 49896 | 350 | 501 |
| 22 turns, every 4 | main | 52, 136, 239, 345, 480 | 1.8 from 89 s, 1.8 to 10.0 after | 93524 | 498 | 539 |
| 18 turns, every 4 | main | 79, 167, 279, 338 | 1.8 from 144 s, 15.4 again at 338 s | 43458 | 304 | 367 |
| 18 turns, every 4 | fix | 92, 176, 236 | 15.0 to 15.7 throughout | 22717 | 208 | 381 |

Main gave 13.4 to 13.8 GiB at one step in every one of these runs. In two more main runs beside
builds no page was found in RAM, and the tier kept its size. In the second of them a turn's
prompt took 8 to 12 s before that and 19 to 33 s after it, and its replies fell from 11 to 43 tok/s
to 3 to 12. An 18-turn run of the fix before the last row was stopped at turn 9, as the builds left
less than 3 GiB of RAM; its tier held. With 2 agents the two builds did 3.15 (main, load 23 to 17)
and 3.43 (fix, load 16 to 10) turns a minute; no page was found in RAM there.

**The stream (#304), taken out.** Its case was agent turns on a file larger than VRAM and RAM. There
it never ran: over 12 turns of Q8_0 at `--ram 17G` 0 of 21 passes streamed. A turn's new part is a
few hundred to two thousand rows, too few to measure a layer's compute, and the 200 experts of
3.2 MiB a layer lacks take the link 28 ms where such a pass computes a layer in 12 to 20. Those
turns wait for the drive, about 11 GiB each. Cold prompts on IQ3_XXS took the same time with the
stream and without it (`--ram 21G`, seconds, exclusive holds, loads 1.2 to 4.0):

| card | build | 4K | 16K | 32K | 121K |
|---|---|---:|---:|---:|---:|
| RTX 4070 | stream | 2.11 | 7.78-7.87 | 14.38-14.59 | 53.23 |
| | no stream | 2.16-2.20 | 7.89-8.05 | 14.49-14.68 | 53.25 |
| | main | 2.02-2.16 | 7.69-7.75 | 14.36-14.42 | 52.43 |
| RTX 3060 | stream | 4.00 | 14.60-15.31 | 31.03-31.18 | |
| | no stream | 4.10-4.11 | 14.98-15.40 | 30.99-31.30 | |

A layer of these passes computes for 45 to 443 ms, and what it lacks takes the link 1 to 70 ms. The
16 tokens after such a prompt were 13 to 23 % slower on the RTX 4070 and ran at half to two thirds of
their rate on the RTX 3060, because the stream's two halves (660 MiB) sent more experts out of VRAM.

One result spoke for it: in the 50-turn replay on IQ3_XXS at `--ram 21G` the branch read an agent's
new tokens at 1037 to 1471 a second with the stream (five runs) and at 716 to 1011 without it
(three), main at 996 and 1022. All of these had the tier's collapse, the branch's larger than
main's. The stream was not measured on that file with the tier fixed.

**A RAM copy of every expert (#248), taken out.** The replay above at IQ3_XXS, `--ram 17G`, one job
under `gpu.sh shared` in the order of the rows:

| build (load) | wall s | replies tok/s | experts from the drive | tier GiB | cache written | least MemAvailable |
|---|---:|---:|---:|---:|---:|---:|
| fix + #248 (8) | 143.8 | 106 | 1085 | 11.8 | 2.2 GiB | 4.6 GiB |
| fix (24) | 146.5 | 120 | 1216 | 4.2 | 0 | 9.5 GiB |
| fix (34) | 138.3 | 106 | 1460 | 5.2 | 0 | 7.9 GiB |
| fix + #248 (17), stopped at turn 45 | over 180 | 50 | 1139 | 11.8 | | |

Turns gain nothing from the copies, and they take the prompt cache's room. On a file larger than
RAM they have no room at all. Only cold prompts of 121K tokens read less: none of their experts came
from the drive, where main read 1634 to 2377, in 52.8 to 53.2 s against 53.1 to 60.1.

## The routed experts' sums in fixed point, and the plan from start to start (2026-12-22, branch `fix/determinism`, #363)

The 35B's greedy reply to the same prompt changed from request to request within one start
(#362): the many-row expert kernels added each pick's output to its row with f32 `red.add`, in
the order the blocks ran. The branch adds them in fixed point (`expertrows_down.cuh`, the
architecture in [`kernels.md`](../architecture/kernels.md)); main is `d3b2d745`, the branch's base.

**Within one start.** Swift's IQ3_XXS on both cards in a tensor split, `--ram 10G --drafters
none --context 16384 --parallel 1`, every expert in a slot (17 960 slots for 10 240 experts), so
the CPU computes no misses; a cold prompt of about 3 000 tokens of code (`cache_prompt` false),
16 greedy tokens with their log-probs, three times after each of two loads in one server
(unload and load between), 2026-12-22 01:29 to 01:32, load 1.8 when main's run began and 24.6
when the branch's began:

| | replies | token sequences | log-prob vectors (load 1, load 2) | first token's log-prob |
| --- | --- | --- | --- | --- |
| main | 6 | 2 | 3, 3 | -0.43 to -0.74 |
| branch | 6 | 1 | 1, 1 | -0.797 (load 1), -0.671 (load 2) |

On the branch the three replies of a load are the same bits. The two loads differ because the
first made the RTX 3060 the mixer: the device whose read of a stream mixer measured fastest, in
one round of 64 reads at a load average of 24 (the trial of the roles then took 12.1 ms a decode
step against 9.4 ms with the RTX 4070 mixing). The mixer is now the fastest of nine rounds
(`placement::READ_ROUNDS`).

**With misses on the CPU.** Swift's Q6_K on both cards, `--ram 8G --drafters none --context
16384`, so the CPU computes the misses beside the GPU; the same cold code prompt (`cache_prompt`
false), two loads of three requests in one server from an empty cache directory, main `56c7f073`
and the branch merged with it (`d5447290`) in turn, 14:08 to 14:12, load 6.4 to 15.9:

| | token sequences | log-prob vectors (load 1, load 2) | first token's log-prob | log-probs move from |
| --- | --- | --- | --- | --- |
| main | 2 | 3, 3 | -0.66 to -1.26 | token 0, by up to 0.66 nats |
| branch | 1 | 3, 2 | -0.754 in all six | token 1, by up to 0.14 nats |

The prompt's pass gives the same bits; what still moves after it is likely the CPU's share of a
decode step, which follows the timing (not isolated). The suite's
`qwen4_35b_reads_its_table_from_another_file` (the whole quant against its first part with the
table named, two loads, chat requests that may read a prompt from the prompt cache) still fails
on the branch as on main: in two runs (13:18 and 13:40, load 6.7 to 26) its loads parted at
tokens 8, 0, 3, 22 and 8, 0, 8, 0 of the four replies, the German first token 0.02 to 0.59 nats
behind the other's.

**What the sums cost.** A B A B under the exclusive lock, main `56c7f073` (A) against the
branch merged with it (`d5447290`, B), IQ3_XXS on both cards, `--ram 10G --drafters none
--context 65536 --parallel 1`, every expert in a slot, a fresh cache directory each run; per run
a cold prompt of 3070 tokens twice (`cache_prompt` false), 128 greedy tokens twice in German,
English and code, then `tools/agent-replay.py` with 16 turns (no side requests). 14:43 to 14:49,
load 2.0 to 4.1:

| run | cold prompt, tokens/s (1st, 2nd) | decode de / en / code, tokens/s (2nd request) | replay prompt time, 16 turns |
| --- | --- | --- | --- |
| 1 A | 884, 1728 | 103.2 / 106.8 / 107.2 | 19.07 s |
| 2 B | 400, 1499 | 82.3 / 82.0 / 106.0 | 19.34 s |
| 3 A | 884, 1757 | 102.9 / 103.3 / 107.1 | 19.23 s |
| 4 B | 914, 1686 | 101.2 / 108.4 / 106.9 | 20.11 s |

Run 2 was slow from its first request on, and its decode too, which the sums do not touch; run 4
matches run 3 in decode. The prompt steps are where the sums work: the replay's prompt time is
3 % longer on the branch (19.73 s against 19.15 s, each the mean of two runs), the second cold
prompt 4 % slower in the undisturbed pair (1686 against 1757 tokens/s). Two rounds with one
disturbed run do not settle a cost of that size; it is the number to weigh against the
repeatable reply.

**The cost again, at depth.** Two more A B A B under the exclusive lock, main `7ab10598` (A)
against the branch at `aeaaeeae` (B), the same model and flags at `--context 131072`, every
expert in a slot, a fresh cache directory each run; per run the cold prompt of 3070 tokens
twice and 128 greedy tokens in German, English and code, and in the second hold
`tools/agent-replay.py` with its 50 turns (a side request every 10; the last prompt 75 300 to
75 800 tokens). 18:20 to 18:24, load 9.3 falling to 4.1 as the builds stopped, and 19:58 to
20:12, load 5.6 to 2.0:

| hold, run | cold prompt, 2nd, tokens/s | decode de / en / code, tokens/s | replay: new prompt tokens, prompt time, tokens/s |
| --- | --- | --- | --- |
| 1, 1 A | 1720 | 87.0 / 98.0 / 100.5 | |
| 1, 2 B | 1613 | 77.5 / 91.9 / 95.7 | |
| 1, 3 A | 1659 | 78.5 / 91.6 / 95.4 | |
| 1, 4 B | 1601 | 54.3 / 72.0 / 76.5 | |
| 2, 1 A | 1701 | 85.2 / 97.3 / 100.3 | 76 377, 73.2 s, 1044 |
| 2, 2 B | 1663 | 85.2 / 97.0 / 101.3 | 76 258, 68.3 s, 1117 |
| 2, 3 A | 996 (disturbed from its first request) | 50.7 / 67.5 / 72.0 | 75 811, 71.4 s, 1061 |
| 2, 4 B | 1702 | 85.4 / 97.9 / 101.5 | 76 190, 60.9 s, 1251 |

Over the undisturbed runs of the three holds (five a side) the cold prompt, read in one pass,
ran at 1713 tokens/s on main and 1653 on the branch: **3.5 % slower**. The replay's turns at a
depth of up to 75 000 tokens showed no cost: the branch's two runs were faster than main's, by
less than the spread of one side between its rounds (1117 and 1251 tokens/s), since at that
depth attention takes more of a step and the greedy replies, which differ in their last bits
between the two, make the prompts differ too. Decode is unchanged. A model that loads took 7.2
to 8.2 s on the branch and 7.7 to 9.9 s on main (the first load of a hold, with cold caches,
11.6 s); its device phase took 3.75 to 3.81 s against main's 3.56 and 3.61 s. The
branch's start log named the reads: `device 0 15.3 us, device 1 31.4 us; device 0 mixes, the
fastest by 16.1 us`.

**With misses on the CPU and passes on lent VRAM** (where `rows_sum_add` adds the CPU's sums):
Swift's Q6_K on both cards, `--ram 8G --drafters none --context 131072 --parallel 1`, so the
tiers do not hold every expert in VRAM, the CPU computes misses and a prompt read alone runs on
VRAM the slots lend; per run the cold prompt of 3070 tokens twice, a cold prompt of 17 870
tokens of this repository's source (one pass), 128 greedy tokens in German, English and code,
and `tools/agent-replay.py` with 20 turns. A B A B under the exclusive lock, main `7ab10598`
against the branch at `aeaaeeae`, 22:37 to 22:49, load 4.1 to 6.5:

| run | cold prompt, tokens/s (1st, 2nd) | 17 870 tokens, tokens/s | decode de / en / code | replay: new prompt tokens, prompt time, tokens/s |
| --- | --- | --- | --- | --- |
| 1 A | 312, 724 | 1273 | 30.8 / 41.5 / 52.1 | 29 718, 64.8 s, 459 |
| 2 B | 596, 865 | 1255 | 30.4 / 41.3 / 51.1 | 29 541, 64.7 s, 456 |
| 3 A | 482, 769 | 1119 | 28.5 / 37.3 / 48.8 | 29 607, 65.5 s, 452 |
| 4 B | 583, 864 | 1249 | 32.0 / 42.6 / 53.6 | 29 908, 71.8 s, 416 |

Here the timings move between rounds by more than the 3.5 % of the setup above, and not one way:
the cold prompt was faster on the branch (865 and 864 against 724 and 769 tokens/s), the pass of
17 870 tokens within its spread (1252 against 1196 on average), the replay 4 % slower on average
(436 against 456 tokens/s, with one round of each side alike). Which experts the CPU takes and
where the slots lie differ from load to load (the RTX 4070 held 3360 or 3400 slots), and the
CPU's share of a step costs more than the sums. So no cost of the sums shows here above the
spread; none is shown to be absent either. Loads took 10.0 to 17.1 s on both.

**What the sums take of VRAM.** 8 bytes a value, 16 KiB a row of the 35B. Each part keeps the
sums of its widest step for good: 2, 4 and 8 MiB at steps of 128, 256 and 512 rows, which is
all they take beside generation (steps of up to eight rows use none). A pass lends 16 KiB more a row from the
expert slots while it runs and gives it back after: by the sizes of `PassSizes::chunk`, a row
of a chunk takes about 60 KiB on the part that holds the streams (44 KiB before) and 28 KiB on
a worker (12 KiB before). Loads of IQ3_XXS with `--drafters none --parallel 1`, main `7ab10598`
against the branch at `aeaaeeae`, 2026-12-22 16:52 to 16:54, load 5.7 to 9.6 (the two cards from
the A/B above):

| setup | step buffers, main / branch | expert slots, main / branch | rows of a pass, main / branch |
| --- | --- | --- | --- |
| RTX 4070 alone, `--vram 6G --ram 10G --context 131072` | 211.4 / 215.4 MiB | 3000 / 2960 | 32768 / 32768 |
| RTX 4070 alone, `--vram 4G --ram 10G --context 65536` | 117.3 / 119.3 MiB | 1240 / 1240 | 16181 / 13771 |
| both cards, `--ram 10G --context 65536`, device 0 | 339.8 / 347.8 MiB | 7440 / 7440 | 32768 / 32768 |
| the same, device 1 | 125.0 / 133.0 MiB | 10040 / 10000 | |

A device's slots are counted for its 40 layers together, so a few MiB more of step buffers can
cost one slot a layer where the room tips (40 slots, 44 MiB of experts). Where the slots lend
little (4 GiB), a pass holds 15 % fewer rows, so a long prompt read alone takes more passes.

**From start to start**, the same model and flags, each start with an empty cache directory (the
warm-up learns its usage profile from its own text), four starts of the branch before the mixer's
rounds and four after, in turn, 05:35 to 05:41, load 2.8 to 10.5: every start chose the RTX 4070
to mix, the 16 tokens were the same in all eight, the log-probs the same bits in five (three of
the first four differ, one in its first token: -0.386 against -0.671). The price of a step
measured at each start, which decides how a prompt is cut, differed (64 rows 211 to 263 ms, 512
rows 511 to 657 ms); it was not isolated further.

**The plan of a model whose experts do not fit.** Q6_K on the RTX 4070 alone, `--ram 8G
--context 131072 --drafters none`, the tier of experts holding 38 % of what it wants, six starts
with empty cache directories, main and the branch in turn, 05:41 to 05:44, load 3.8 to 7.0:

| | drive's rate | pages near | copies of far blocks (spare / cost a decode row) |
| --- | --- | --- | --- |
| main | 945 MiB/s, 1.21 GiB/s, 1.20 GiB/s (one round) | 25, 36, 36 | 715 to 772 us / 1168 to 1512 us |
| branch | 1.29, 1.26, 1.33 GiB/s (fastest of three; slowest 1.15, 1.06, 1.11) | 38, 38, 40 | 768 to 773 us / 1071 to 1124 us |

The rate the near pages are priced with spread by 31 % over main's three starts and by 6 % over
the branch's; the near pages still move by two where the next page's gain and cost lie within
1 us of each other (33.0 against 33.1 us), as the log says. The copies lost at every start.

## Where an agent turn's reads of the drive go (2026-12-23/24, a study, #194, #93, #423, #424)

A recording of what the expert store does (every pick of every step and layer with its tier, every
read with its start, end and use) from `tools/agent-replay.py`, replayed offline against other
policies. Swift's Q8_0 (10 240 experts of 3.2 MiB) and Flash-Next UD-Q4_K_XL (24 576 of 3.05 MiB)
on the RTX 4070 alone, greedy, thinking off, `--parallel 1`. The picks do not depend on the tiers,
so one recording serves every `--ram`. The recording code is not in the product.

**A prompt needs nearly every expert.** The new part of a turn, 750 to 2000 tokens, picks 8700 to
9560 of the 35B's 10 240 experts and 19 200 to 21 000 of Flash-Next's 24 576. The steps' own
work is 0.4 to 0.6 s a turn; the rest of a prompt waits for the drive. So the least a turn reads is
what it picks less what the slots hold, whatever the policy:

| reads a turn (prompt and reply) | 35B, 7840 slots (`--ram 19G`) | 35B, 8760 (`22G`) | Flash-Next, 8040 (`22G`) |
|---|---:|---:|---:|
| the picks of the turn less the slots | 1330 (4.1 GiB) | 540 (1.7) | 12 010 (36) |
| the best possible with the future known (Belady) | 1560 (4.9) | 820 (2.6) | 13 340 (40) |
| the store's heat (0.9 every 32 steps), nothing read in vain | 1970 (6.1) | 1050 (3.3) | 15 650 (47) |
| the same, replayed rows read with the prompt | 1780 (5.6) | 990 (3.1) | 14 630 (44) |
| LRU | 2540 (7.9) | | |

- *No other rule of heat helps.* Faster and slower decay, prompts that add no heat, count once or
  count ten times, and 54 scores that keep prompts' and replies' heat apart were all within 2 % of
  the store's rule or worse. One pool of slots for all layers was worse (2610 reads against 1870).
- *A slot is worth a read a turn*: a GiB more or less of `--ram` is about a GiB a turn. After a
  prompt no expert lies in both tiers, after a reply 150 to 240 do.
- *Flash-Next at UD-Q4_K_XL* cannot have short turns on this machine: 36 GiB a turn at the least.
  Measured at `--ram 13G`: 45 to 52 s a prompt.

**What the engine reads in vain.** A prompt of its own is read in one pass, so it reads no expert
twice. But before a layer's record the pass hands the reader every expert no tier holds, as reads
of the class a step waits for (`Flow::guess_layer`), and those the record does not name are taken
back only when the layer has ended (`transit_forget`): they are read in front of the named ones. At
7840 slots a layer lacks 60 experts and names 39 of them, at 8760 it lacks 37 and names 18. All
these guesses are one class of `GuessOdds`, so the guessing goes on and off as a whole. Main at
`--ram 19G`, runs of the section above (alone on the machine), the same prompts:

| new tokens | guess on | guess off |
|---:|---:|---:|
| 1686 to 1754 | 7.66, 7.68 s; 7.9, 7.8 GiB | 6.37, 6.59 s; 5.7, 5.9 GiB |
| 1582 | 7.46, 7.59 s (part of the pass); 7.3, 7.5 GiB | 6.51 s; 5.8 GiB |

It was on in about two of three prompts. With it off the drive has nothing to do up to each
layer's record (0.90 GiB/s over the prompt, 1.03 with it on).

**Replayed rows.** Where a turn continues from a checkpoint 60 to 170 rows before its cached end,
those rows are a step of their own in front of the prompt's, and their experts are read for it and
for the prompt: 4 to 5 GiB and 2.5 to 3.5 s more at `--ram 14G`, in a quarter to a half of the turns.

**The drive** (a QLC drive without DRAM, btrfs). Slices of 1 MiB in the order of the file with gaps,
direct, four rounds in turn at places not read before, alone on the machine, GiB/s:

| round | 1 MiB, 16 at once | 1 MiB, 32 (the engine) | 1 MiB, 64 | 512 KiB, 64 | sequential |
|---|---:|---:|---:|---:|---:|
| 1 | 1.24 | 0.94 | 0.93 | 1.14 | 1.31 |
| 2 | 1.67 | 1.24 | 1.06 | 1.16 | 1.49 |
| 3 | 1.66 | 1.33 | 1.56 | 1.20 | 1.78 |
| 4 | 1.75 | 1.32 | 1.40 | 1.66 | 1.88 |

It gets faster over the first 15 s of reading, whatever is asked, and 16 at once beat 32 in every
round, at half the latency (9.5 against 22 ms). An hour before, with the drive cold and each depth
once in rising order, 16 gave 0.87 and 32 gave 0.94. The machine's second drive gave 1.13 for the
same pattern at 32.

**A prototype, not in the product.** (1) The guesses a record does not name leave at the record;
(2) guesses go in the order of heat, each eighth of that order with odds of its own; (3) at a
layer's record the next layer's guesses queue behind its reads. `--ram 14G` (6300 slots; the machine
had 20 GiB available), ten turns, one build, `gpu.sh exclusive`, in the order of the rows, load 5 to 11:

| run | first token, mean (median) s | read GiB |
|---|---:|---:|
| prototype | 10.9 (10.9) | 135 |
| main | 13.2 (12.8) | 144 |
| main, 16 reads at once | 13.2 (11.6; one turn of 24 s) | 158 |
| prototype, 16 reads at once | 10.4 (10.1) | 140 |

In a hold before (12 turns: main, prototype, prototype with 512 KiB at 64, main) the means were
12.3, 12.7, 11.2 and 11.9 s. There the drive fell to about 0.5 GiB/s for two turns of the first
prototype run (19.5 and 26.1 s) and one of the second (19.8 s), as it did in runs of main on other
days. The prompts without such a stall and without replayed rows took 15 to 20 % less with the
prototype. 512 KiB at 64 gained nothing. A prompt of 75 tokens reads 0.6 GiB more: its guesses must
be bounded by what the drive reads before the record.

**What is to be had**, by a model of the drive's queue over the recorded picks (the engine's curve of
rate over depth; it gives main 6.8 to 8.7 s a prompt at 7840 slots, measured 7.1):

| seconds and GiB a turn's prompt | 6280 slots (14G) | 7840 (19G) | 8760 (22G) |
|---|---:|---:|---:|
| main, guess on | 14.7, 13.2 | 8.7, 7.7 | 5.6, 4.8 |
| main, guess off | 12.6, 10.9 | 6.8, 5.5 | 4.0, 2.9 |
| the prototype | 12.0, 11.0 | 6.4, 5.6 | 4.0, 3.4 |
| the prototype, replayed rows in the prompt's pass | 9.9, 9.2 | 5.4, 5.0 | 3.4, 3.2 |
| the same with a copy of the file on the second drive | 4.5, 9.2 | 2.5, 5.0 | 1.7, 3.2 |

What is left is the experts a prompt picks and no tier holds. Only more memory for experts, a second
drive or other output takes that away. Of those reads 38 % at 7840 slots and 52 % at 8760 are for at
most three rows of the prompt (0.23 and 0.14 % of its picks). Two prompts read as one pass would pick
9590 experts where one picks 9230 (measured on two turns of one agent).

## A pass reads nothing on a guess (2026-12-24, #194, #93)

Two changes came out of the study above. The larger one built the prototype in full (guesses in the order
of the heat with odds of their own, dropped at the record, the next layer's behind a layer's own reads,
and replayed rows as the first rows of the prompt's pass; about 1300 lines). The smaller one leaves
the guessed reads of a pass out: `guess_layer` names only what RAM holds, and the drive reads what a
record names. Each was measured alone on the machine (`gpu.sh exclusive`, load 4 to 8), RTX 4070 alone,
`tools/agent-load.py`, MTP drafter, `--parallel 1`, `--context 131072`, replies of fixed length, in the
order of the rows. Main is 4b6e7272.

**Swift's Q8_0, `--ram 19G`**, one agent, eight turns, 13 515 new prompt tokens, 155 rows replayed in every run;
the drive's sequential rate was read for 10 s before each server:

| run | drive GiB/s | all prompts, s | first token, median s | replies, tokens/s | read GiB |
|---|---:|---:|---:|---:|---:|
| main | 1.33 | 58.1 | 7.13 | 32.0 | 68.3 |
| larger change | 1.55 | 64.3 | 6.78 | 29.7 | 58.6 |
| larger change | 1.55 | 56.9 | 6.66 | 34.6 | 64.7 |
| main | 1.57 | 66.4 | 7.54 | 30.1 | 68.2 |
| main | 1.26 | 90.4 (one prompt of 40 s) | 7.29 | 21.4 | 65.6 |
| no guessed reads | 1.55 | 56.1 | 6.52 | 32.1 | 57.6 |
| no guessed reads | 1.59 | 59.0 | 6.53 | 33.6 | 57.4 |
| main | 1.47 | 58.4 | 7.39 | 32.8 | 70.0 |

The smaller change reads 15 % less than main's two runs beside it, and its median first token is about 11 %
earlier than main's in all four runs. The larger one gains no more than that, so it stays out (its code is
not kept in the repository). The sum of the prompts carries stalls of the drive and moves by more than either gains.

**Flash-Next UD-Q4_K_XL, `--ram 19G`**, no drafter, three turns, 7767 new tokens:

| run | all prompts, s | first token, median s | replies, tokens/s | whole run, s | read GiB |
|---|---:|---:|---:|---:|---:|
| main | 119.2 | 44.1 | 3.7 | 171 | 182.5 |
| no guessed reads | 112.4 | 40.9 | 3.3 | 169 | 183.6 |
| no guessed reads | 111.6 | 39.5 | 3.3 | 169 | 182.6 |
| main | 115.0 | 42.1 | 3.8 | 165 | 180.7 |

Nothing is saved here. The prompts were 4 % faster and these replies of 60 tokens slower; the run took as
long. It does not last: one prompt of 5981 tokens and a reply of 500, main, change, change, main, took
47.6, 42.1, 42.3, 42.9 s for the prompt and gave 4.1, 4.2, 4.2, 4.2 tokens/s.

**Swift's IQ3_XXS, `--ram 12G`** (most of it in VRAM), twelve turns: main 13.8, 23.1, 16.5, 22.1, 15.2 s for
all prompts, the change 15.2, 16.6, 22.0, 13.7; first token, median, 0.77 to 0.97 s on main, 0.73, 0.74,
0.87 and 1.52 with the change; replies 132 to 194 tokens/s on main, 135 to 154. The runs differ by more than
the builds.


## Four agents against Strata, and a pass that waits for nothing it could have known (2026-12-24/25, #558)

The question: do several agents finish as many turns a minute on Ares as on Strata, on the same machine.
Swift's IQ3_XXS, the RTX 4070 alone, a budget of 12 GiB for both engines, `tools/agent-load.py` with
replies of fixed lengths, K and V in q8. Ares drafts with the MTP block. Strata 0.2.38 runs in its default
mode, with a logit bias against the end tokens so that its replies are as long: with its MTP block it drafts for one
request alone, not with several at once. Its option for that, `--batch-mtp`, was not in these runs; in noisy shared ones
of 2026-12-22 it was slower than the default once and faster once. Every run is alone on the machine
(`gpu.sh exclusive`, load 4 to 8) unless it says shared.

### Where the time went on main

A run of 89 s on 440b3bf1: 58 s in prompt passes, 30 s in rounds with their drafts, under 2 s between
steps. Strata's 70 s: 40 s in prompts, 6 s in copies between slots, 20 s in replies. Decode of two to
four sequences is level (172 to 234 tokens/s on Ares), so the gap is in the prompts. Two waits stood out:

1. **A wrong price of an upload.** The cost model took an upload's time from the enqueue to the moment a
   thread saw it done, of the decode steps' uploads alone. Beside passes that said 1.4 to 4.9 ms, once
   39, for copies of 50 to 90 us, so passes of up to 2048 rows (an agent's turn) left misses to the CPU
   and waited for it: 1905 rows took 1.43 to 1.58 s where 2214 rows, which have no CPU part, took 1.2.
   With one agent 1962 rows took 3.7 s, 2.7 of them waiting for the CPU.
2. **The n-gram table's rows** (16 a token, from the drive) were asked for when the pass began: 90 to
   270 ms a pass with the card idle at the second layer, 8.7 s a run.

What did not carry: experts a pass pushes out of VRAM (rounds find 95.3 to 95.9 % of their picks there
right after a pass and as many before it; the first round after one costs 5 to 7 ms more, 0.25 s a run,
#424), the replayed rows (about 400 a run), and passes read whole while the replies stand (29.3 turns a
minute against 29.1 and 30.0).

### What changed, and what it gave

An upload is timed by the device's clock and priced by the byte, transit's uploads included. The rows of
a prompt's first pass are read from the moment its request takes a slot. And a prompt lets at most about
its own length of later prompts go ahead of it (before: the shortest first, and one that had waited
eight prompt steps before it).

The first build of that order, the one in this table, counted what went ahead anew after each step of a
prompt, so one of many passes could wait for many times its length; and a short request beside a paused pass
waited when another long prompt did. Both are mended ("The order mended" below).

| Turns a minute | Main bb8cb149 | The branch | Strata |
| --- | --- | --- | --- |
| Four agents, ten turns: main, branch, branch, main, Strata | 28.43, 28.59 | 26.39, 31.73 | 34.56 |
| Again: branch, main, main, branch, branch | 23.49, 26.91 | 33.00, 32.57, 32.40 | |
| Four agents, median | 27.7 | 32.4 (+17 %) | 34.5 (four runs, three of the night before) |
| One agent, ten turns | 14.92 | 19.09 (+28 %) | 22.69 (the night before) |
| Eight agents, five turns | 28.14 | 32.29 (+15 %) | out of VRAM for slots 5 to 7 |
| Peak RAM of the server, four agents | 12.2 GiB | 12.2 GiB | 16.2 GiB |
| Turns a minute for each GiB of it | 2.3 | 2.7 | 2.1 |

- **Ares is still about 6 % behind Strata** at four agents, and at 84 % of it with one.
- **One run on each side was slow** (26.39 and 23.49; main's read its first prompt in 20 s). Six more runs of
  the branch with step lines, shared, beside builds (load 13 to 17), spread from 19.4 to 29.5. Without the
  waits for the drive their passes took the same time in all six; those waits were 6 to 25 s for table
  rows and 2 to 7 s for experts. The table lies on the drive the machine builds on. The slow exclusive runs had
  no step lines, so that it was the drive there too is a guess.
- **First tokens.** Four agents, median: 2.3 to 3.1 s on main, 1.7 to 2.0 on the branch (3.0 in the slow
  run). Eight agents: the longest fell from 50.6 to 11.7 s, and the median rose from 2.9 to 4.1 s, since
  short prompts now wait for longer ones that came before them. The price and the rows without the new
  order gave 31.3 turns with 47.2 s for the longest, all three 32.7 with 8.4 s (shared, one run each).
- **Replies.** One agent 125 tokens/s on main, 150 on the branch. Beside a waiting prompt a reply keeps 15
  to 18 tokens/s on both.
- **A slow link** (RTX 3060 alone, PCIe 3.0 x4, four agents, five turns, shared, one run each): 10.0 turns a
  minute on main, 12.9 on the branch.
- **Vulkan** (RTX 4070, shared). Four agents, five turns, main / branch: 20.3 / 19.7 at a load of 5 to 9;
  12.2 / 11.0 and 11.6, and 13.5 / 18.4, at a load of 15 to 26 with other work on the CPU: no gain shown and
  no loss. One agent, eight turns, main, branch, branch, main at a load of 16 to 25: 8.3, 9.8, 9.9, 10.5
  turns, replies of 46, 55, 69, 54 tokens/s at the median turn.
- **A dense model:** level with main, measured with the order as it is now ("Half of a step for the turn" below).
- **Another mixture** (Flash-Next IQ2_XS, RTX 4070, `--ram 10G`, most experts on the drive, no drafter, one agent,
  four turns, shared, one run each): 1.8 turns a minute on both.
- **Answers.** Ten greedy answers of 40 to 160 tokens part from main's as early as main's part from its own
  in a second run: which experts the CPU computes depends on when they arrive, and a near tie turns.

### The order mended

A prompt's turn is now one number from the moment it takes a slot, the prompt rows read until then and its
own, and beside a paused pass a prompt that one piece reads whole goes first until as many rows were read
there as the pass has (in time since the change below). With the synthetic engine, one prompt of 2000 rows in steps of up to 256 beside three
clients that always have one of 40 ready: 13 767 rows of theirs were read between its first step and its last with
the first build, 4368 on main, at most 2120 now (`tests/cache/prefix.rs`,
`what_goes_ahead_of_a_prompt_of_many_steps_is_bounded_by_its_length`).

The same setup, exclusive, load 4 to 9, main 57611324 and the branch with it merged (`--generation-floor` 15 on
both, 20 in the table above), in the order main, branch, branch, main:

| | Main | The branch |
| --- | --- | --- |
| Four agents, ten turns: turns a minute | 26.45, 27.84 | 32.67, 32.57 (+20 %) |
| first token, median s | 2.55, 2.38 | 1.89, 1.88 |
| first token, longest s | 9.0, 6.9 | 4.3, 4.3 |
| a reply while a prompt waits, tokens/s | 13.9, 13.2 | 11.8, 11.7 |
| Eight agents, five turns: turns a minute | 27.19, 30.38 | 33.03, 32.90 (+15 %) |
| first token, median s | 3.34, 3.17 | 2.82, 3.30 |
| first token, longest s | 32.5, 13.0 | 7.7, 8.6 |
| a reply while a prompt waits, tokens/s | 14.6, 14.0 | 13.7, 13.3 |

The median first token of eight agents is level with main's again. Strata did not run beside these.
A reply beside a waiting prompt is about 13 % slower at four agents, one of eight 6 %.

### Half of a step for the turn

With that order a prompt had one turn from the moment it took its slot, and once a long one's turn had come it was
read to its end before any that came later. A mixture's pass pauses for short prompts. A dense model never pauses:
in the synthetic engine a short prompt waited for 32 steps behind a long one, not 1. Now half of a step's prompt
rows go to the prompt whose turn it is and the rest to the fewest rows left (`ares_sched::plan`), and passes, which
hold one prompt, take turns by the same rule (`next_alone`).

Qwen3.8-27B Q4_K_S on the RTX 4070 and the RTX 3060, `--split tensor`, `q5`, its MTP block, exclusive, load 2 to 5,
in the order main (57611324), branch, branch, main. Four agents are `tools/agent-load.py` with five turns. The two
others run beside one long reply, each short question (30 tokens) 3 s after the last one's answer. In the first a cold
prompt of 29 589 tokens is read. In the second one of 11 448 tokens waits behind five of 4500 to 4700 that came just
after it, so that its turn has come when it is read. "Before" is the lane before this change (one run, shared, load 2):

| Qwen3.8-27B | Main | Before | The branch |
| --- | --- | --- | --- |
| Four agents, turns a minute | 16.12, 16.04 | | 16.16, 16.04 |
| first token, median s | 4.11, 3.68 | | 4.02, 4.15 |
| first token, longest s | 12.5, 14.0 | | 12.8, 13.5 |
| a reply while a prompt waits, tokens/s | 14.2, 14.8 | | 13.3, 14.4 |
| Beside 30K: a short question's first token, s | 0.5 to 1.7 | 1.0 to 1.8 | 0.4 to 1.6 |
| the long prompt's first token, s | 35.9, 35.2 | 36.2 | 34.9, 35.9 |
| Beside 11K whose turn has come: a short question's, s | 0.9 to 1.3 | 22.8 | 0.8 to 1.3 |
| the long prompt's first token, s | 36.8, 36.5 | 36.8 | 36.1, 36.8 |

The first case does not show the fault: a short prompt that comes while a long one is read before its turn has the
earlier turn. The second does. Main has no fault there; its order, the shortest first, let a long prompt wait instead.

Passes, on the 35B in the setup above but shared, load 3 to 12: a prompt of 40 600 tokens (three passes) waits behind
four of 11 450 beside a long reply, with short questions as above and one agent's turn of 4000 tokens after another.
The turns are those that came while the long prompt was read or right before. Three runs before this change, two of the branch:

| Qwen4-35B, IQ3_XXS | Before | The branch |
| --- | --- | --- |
| A turn's first token, s | 14.6 to 23.9 (three turns) | 6.6 to 8.5 (five turns) |
| a short question's first token, median s | 0.22 to 0.27 | 0.26, 0.27 |
| the long prompt's first token, s | 53.9 to 55.3 | 62.4, 59.1 |

A fourth run before this change, at a load of up to 13, is not in the table, as the final build has none at such a load:
a turn waited 36.0 s and the long prompt 83.7 s.

The long prompt ends later as three or two turns were read before it, not one. Two steps on the way there were wrong,
and only this run showed them. A piece of a pass for each step of short prompts put 650 ms into a question that is read
in two steps (replayed rows are a step of their own): 1.0 s. Short prompts now have the time the pass has run.
And a pass that only replays rows counted as the prompt's pass, so a turn waited for the long prompt all the same.

Agents, whose turns are one pass each, are level in alternating runs. Shared, load 5 to 8, before and the branch: eight agents 33.7, 33.5
against 32.8, 33.5 turns a minute (first token, median 2.8, 2.8 against 3.0, 2.6 s, longest 6.6, 5.9 against 6.3, 6.8), four
agents 27.8, 32.3 against 32.1, 32.0 (median 2.6, 1.9 against 2.1, 2.0 s). An earlier shared job (branch, before, branch)
gave eight agents 27.2 and 31.6 with the branch against 32.8 before; the 27.2 was the first run after a release build.

One agent on the RTX 3060 alone (x4 link, eight turns, shared, load 6 to 15; main, branch, branch, main): 7.73, 9.39,
9.55, 8.54 turns a minute, replies of 59.3, 63.4, 75.4, 69.0 tokens/s. The lower price of an upload does not slow
the replies on a slow link.

### What is left

A pass of 2000 rows now keeps the card about 89 % busy and still takes about 0.45 ms a row, 45 % of it in dense
products in f16 where Strata multiplies int8. Played through the recorded step prices
(a simulation that gave 27.0 for main's 26.8 and 34.8 for Strata's 34.4), several waiting prompts in one pass would give
about 34 turns a minute at four and at eight agents, and prompt kernels a quarter faster about 40 (#540, #541, #545).

## Odd German words: Ares and llama.cpp against the exact answer (2026-12-30)

German answers of this model now and then hold an odd word. Measured against exact arithmetic
on the same file, Ares is on average nearer to the exact answer than llama.cpp's CPU path
(mean KL 0.024 to 0.025 nats against 0.037), so the odd words are no sign of a fault in Ares'
arithmetic. The 8-bit roundings may have a part in them: on three of the texts the reference
with these roundings is as far off as Ares.

The texts are Ares' own greedy answers to 20 German questions (3345 tokens), from the file of
the variant Swift at Q6_K. Every engine got the same token ids and was scored at each position
of the answers. The exact answer comes from the CPU reference (`qwen4exp::reference`): f32
weights as the file decodes, no 8-bit rounding, K and V not quantised. KL is taken from the
exact answer to the engine, over the exact answer's 64 likeliest tokens and one lump for the
rest. The loss is how much less likely the engine's first choice is than the best token, in
nats by the exact answer.

"Prompt-wide" reads each prefix as a fresh prompt; "decode-like" reads the prompt once and then
one token a step, as a reply is written. Ares kept K and V in q8. `precision=exact` is a setting
for tests that no server option reaches (weight products in f16, sums in f32).

| Engine | mean KL | median | 99th pct | max | equal best | largest loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ares prompt-wide, CUDA, fast | 0.0238 | 0.00048 | 0.378 | 2.62 | 3227 (96.47 %) | 3.30 |
| Ares decode-like, CUDA, fast | 0.0249 | 0.00050 | 0.393 | 3.16 | 3208 (95.90 %) | 4.51 |
| Ares prompt-wide, `precision=exact` | 0.0149 | 0.00023 | 0.209 | 3.87 | 3253 (97.25 %) | 4.51 |
| Ares decode-like, `precision=exact` | 0.0226 | 0.00051 | 0.357 | 2.56 | 3223 (96.35 %) | 3.30 |
| Ares Vulkan decode-like | 0.0232 | 0.00049 | 0.389 | 1.72 | 3227 (96.47 %) | 6.09 |
| llama.cpp 50283ac0 CPU | 0.0370 | 0.00096 | 0.570 | 2.56 | 3186 (95.25 %) | 7.56 |
| reference, 8-bit roundings (all parts, 3 texts) | 0.0255 | 0.00039 | 0.281 | 2.16 | 515/528 (97.54 %) | 1.75 |

- Over the texts, Ares prompt-wide minus llama.cpp is -0.013 nats of mean KL (95 % interval
  -0.017 to -0.009, resampled by text). Single tokens can be worse in Ares: its largest KL is
  2.62 to 3.16 in the default setting on CUDA, llama.cpp's 2.56.
- `precision=exact` brings prompt-wide clearly nearer (0.0238 to 0.0149), decode-like hardly
  (0.0249 to 0.0226, within the noise). Why the two differ was not looked into.
- The three texts of the rounded reference were picked because they hold the most odd places.
  There the mean KL is 0.0250 for Ares prompt-wide, 0.0255 for the rounded reference and 0.0436
  for llama.cpp. The seven roundings were switched on together, not one at a time.
- An earlier run of llama.cpp on the GPUs put the token of Ares' answer more than 1.5 nats
  behind its own first choice at 25 places. At these, the exact answer's best token is the
  first choice of Ares prompt-wide at 15, with `precision=exact` at 18, on Vulkan at 16 and of
  llama.cpp's CPU path at 13. So few places are no ranking.
- llama.cpp ran on its CPU path in chunks of 64 tokens. On one text, chunks of 512 (its default)
  changed 9 of 158 first choices; the KL of that shape and of its CUDA path was not measured.

## Longer windows (2026-12-31)

RTX 5060 Ti 16 GB, `UD-Q4_K_XL` unless named, `--context 262144 --kv q8 --ram 24G --parallel 1` for
one request, greedy, max 512 tokens. MTP and none rows are from build 12631e86e (#624), DFlash rows from
abea15b6d. Texts: code LRU cache,
code edit, JSON list, English prose, German prose, tool call, and code behind 19 029 tokens.
`--draft-vocab` is `qwen35-general.txt` without its `# tokenizer:` line; every DFlash plan line
names `tap attn_input` and its Q8_0 file. Mistral 5 Nano used `--ram 44G` and its own Q8_0 MTP
block. Long prompts use `--ram 48G --context 65536`, two fresh 32k prompts and max 256 tokens. Under
the old rule MTP 4 and 8 took 5.2 and 8.0 ms a step and 2.41 and 3.67 tokens a step, and German
prose wrote 78 to 84 tokens/s with a drafter against 89 without; those rows are gone.

| UD-Q4_K_XL setup | code LRU | code edit | JSON list | EN prose | DE prose | tool call | 19k code | tok/s | prompt tok/s | tok/step | acc% | draft ms | verify ms | slots | buf MiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| none | 78.8 | 80.9 | 79.9 | 79.5 | 88.8 | 59.0 | 59.6 | 75.2 | 506 | 1.00 | - | 0.0 | 12.6 | 5920 | 432 |
| MTP 4 | 122.4 | 127.5 | 140.8 | 85.8 | 91.3 | 71.6 | 94.2 | 104.8 | 472 | 2.84 | 72 | 5.0 | 19.9 | 5600 | 464 |
| MTP 8 | 123.1 | 124.7 | 146.6 | 85.5 | 92.1 | 74.2 | 101.6 | 106.8 | 475 | 3.36 | 65 | 6.6 | 22.2 | 5640 | 464 |
| MTP 4 + list | 137.3 | 134.6 | 149.8 | 90.8 | 92.8 | 79.6 | 96.1 | 111.6 | 467 | 2.64 | 72 | 2.9 | 20.1 | 5640 | 464 |
| MTP 8 + list | 139.9 | 135.0 | 157.7 | 87.6 | 92.5 | 83.2 | 106.0 | 114.6 | 466 | 3.24 | 63 | 4.0 | 22.8 | 5640 | 464 |
| DFlash incoai 4 | 118.8 | 117.4 | 127.3 | 80.7 | 78.7 | 69.8 | 75.6 | 95.5 | 431 | 2.52 | 71 | 3.7 | 20.9 | 5280 | 697 |
| DFlash incoai 8 | 141.4 | 127.3 | 152.6 | 83.2 | 82.4 | 75.4 | 89.8 | 107.5 | 424 | 3.33 | 67 | 3.9 | 22.3 | 5220 | 696 |
| DFlash incoai 8 + list | 146.2 | 140.9 | 161.2 | 84.7 | 83.0 | 72.6 | 86.3 | 110.7 | 456 | 3.34 | 65 | 2.9 | 23.3 | 5280 | 697 |
| DFlash RadixArk 8 | 127.9 | 130.1 | 140.1 | 78.3 | 79.6 | 68.9 | 89.6 | 102.1 | 404 | 3.54 | 69 | 4.0 | 23.6 | 5160 | 696 |

| other card setup | code LRU | code edit | JSON list | EN prose | DE prose | tool call | 19k code | tok/s | prompt tok/s | tok/step | acc% | draft ms | verify ms | slots | buf MiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 5060Ti IQ3 MTP 4 | 162.4 | 163.5 | 200.1 | 118.3 | 117.1 | 114.0 | 111.0 | 140.9 | 703 | 2.55 | 74 | 3.8 | 14.4 | 8280 | 464 |
| 5060Ti IQ3 MTP 8 | 153.5 | 157.9 | 203.3 | 117.4 | 114.8 | 114.9 | 115.9 | 139.7 | 714 | 3.43 | 68 | 5.8 | 17.1 | 8280 | 464 |
| Mistral 5 Nano MTP 4 | 56.0 | 65.2 | 55.5 | 48.3 | 58.5 | 51.9 | 51.1 | 55.2 | 234 | 1.55 | 61 | 4.7 | 26.4 | 2674 | 484 |
| Mistral 5 Nano MTP 8 | 57.2 | 65.5 | 56.6 | 48.2 | 56.2 | 51.0 | 51.4 | 55.2 | 231 | 1.69 | 57 | 5.2 | 27.3 | 2660 | 484 |

| long prompts | tok/s | prompt tok/s | tok/step | acc% | draft ms | verify ms | slots | buf MiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| long prompts: none | 57.2 | 2905 | 1.00 | - | 0.0 | 17.5 | 5960 | 339 |
| long prompts: MTP 8 | 76.0 | 2880 | 2.83 | 56 | 6.2 | 31.5 | 5640 | 372 |
| long prompts: DFlash incoai 8 | 80.4 | 1852 | 2.75 | 55 | 4.4 | 31.2 | 5280 | 604 |

MTP is a little faster with 8 rows than with 4 (106.8 against 104.8 tokens/s on UD-Q4_K_XL; level on Nano, 0.9% down on
IQ3). DFlash2 is clearly so (107.5 against 95.5; drafting 3.7 to 3.9 ms). Best for one request is MTP 8 + list, for long
prompts MTP 8 (76.0 decode at 2880 prompt tokens/s). Four requests at once, and why the default stays at 4, are in the
next section.

## Drafts with several requests at once (2026-12-31)

RTX 5060 Ti 16 GB, `UD-Q4_K_XL`, `--context 262144 --kv q8 --ram 24G --parallel 4`, greedy, builds 12631e86e (#624) and
this branch. The runs above had four requests of 512 tokens at 188.2 tokens/s without a drafter and at 172.4 with the MTP
block. That is not the price of a round that drafts.

**What the four requests measured.** Without drafts replies of one length end together. With drafts the replies that
draft well end first, and the others go on with one to three rows a step. From the step logs of those runs, tokens/s:

| | while all four run | from the first end on | whole |
| --- | --- | --- | ---: |
| none, two runs | 181.8, 195.2 | - | 188.5 |
| MTP, six runs (window 4 and 8, with the list) | 183.7 (173.6 to 191.0) | 141.8 (134.3 to 160.0) | 170.4 |

The time while four run is 2.5 % slower, less than the two runs without drafts differ by, the whole 9.6 %. An average over all steps hides it: 40 to 224 of about 490 steps had a
drafting step before them, so its 4.4 ms do not belong to each. Replies of 300 to 760 tokens, one behind the other on
each of four connections (three loads each, before the change below):

| | none | MTP, window 4 |
| --- | --- | --- |
| four at once, while all run | 175.4 (173.9 to 177.6) | 173.5 (171.2 to 176.9) |
| two at once | 123.7 (122.4 to 124.6) | 141.3 (138.6 to 143.3) |
| one request, mean of five texts | 74.7 (74.0 to 75.6) | 99.4 (99.2 to 99.6) |
| four agents (`tools/agent-load.py`), turns a minute | 16.61 (16.32 to 16.86) | 16.33 (16.06 to 16.58) |

**Where the drafter's gain goes.** Its memory. The same work on four connections, two loads each:

| | expert slots | tokens/s |
| --- | ---: | --- |
| no drafter | 5680 | 174.4, 175.0 |
| the block loaded, `"draft": false` in every request | 5320 | 160.3, 165.1 |
| no drafter, `--vram 14.45G` | 5160 | 153.2, 157.7 |

The 360 slots the block takes cost about 7 %, and its drafts bring about that back (171 to 174 tokens/s in the loads
below), so with four requests the two set-ups are level. Agents also lose a little in their prompts: 40 000 rows took 7.2 to
8.5 s in four loads with the block and 6.2 in one without.

**What the policy believed wrongly** was the price of a round behind a prompt. The prompt's step takes the slots of experts
the round needs. In eight traces the first round was 27 ms dearer than its size behind a prompt of 1000 to 4000 rows and 80 ms
behind a longer one, the second 0 and 14 ms. It counted as a step of its size: one row took 215 ms behind 19 000 tokens and was
believed 38 to 44 for the whole reply, not 13, and with what the refill made of a cell's cost a third row was believed too dear
for a second link. The chains stayed at one draft that was right nine times in ten. That round teaches no price now. The form
was chosen among six in two sets of three loads a form; the table is a set of its own, four loads each in turn, none left
out, tokens/s. The six long texts were added when the fault had been seen, so they show it at its largest:

| | before, window 4 | now, window 4 | now, window 8 |
| --- | --- | --- | --- |
| one request, mean of five texts (one behind 19 000 tokens) | 100.4 (99.4 to 101.9) | 103.1 (101.2 to 105.6) | 105.9 (103.0 to 108.9) |
| one behind 9500 to 19 000 tokens, mean of six | 108.1 (105.8 to 109.8) | 119.0 (117.6 to 120.9) | 128.6 (125.1 to 131.8) |
| two at once | 139.8 (138.5 to 141.2) | 138.2 (136.9 to 139.9) | 135.9 (133.9 to 137.9) |
| four at once | 171.1 (167.8 to 174.0) | 174.4 (173.4 to 175.8) | 174.0 (172.7 to 175.0) |
| four agents (three loads), turns a minute | 16.73 (16.65 to 16.85) | 16.58 (16.35 to 16.95) | 16.96 (16.80 to 17.09) |
| Mistral 5 Nano (`--ram 44G`, two loads): one request, the five texts | 55.5 (55.4 to 55.5) | 55.7 (55.6 to 55.8) | 55.1 (54.9 to 55.4) |
| Nano: one behind 9500 to 19 000 tokens, mean of three | 59.9 (59.1 to 60.6) | 60.2 (59.0 to 61.4) | 58.6 (58.3 to 59.0) |
| Nano: four at once | 93.2 (92.5 to 93.8) | 94.2 (94.1 to 94.2) | 93.6 (93.1 to 94.1) |

With window 4 replies behind long prompts gain 10 % on the 35B. No other line is shown to differ, and Nano gains nothing. With window 8 they
gain 19 %, and two requests at once are 2.8 % slower, more than loads differ by.

**Tried and left out**, on the same machine, three loads each against the old rule: prices over 32 steps instead of eight
(a plain step was believed 6.6 % too dear in the rounds that drafted and then 0.5 % too cheap, and nothing got faster); no
term for the cells in a mixture's rounds, which has part in the same fault (alone 101.0 tokens/s behind long prompts against
110.4, with this change 115.2 against 119.0 without it); and the three together. A simulation had the three
together as the best.

**The window stays at 4.** With this change 8 rows write replies behind long prompts 8 % faster than 4 on this file and are
level with four requests (174.0 against 174.4) and for the agents, but two at once are 1.7 % slower. IQ3_XXS, where 8 was
0.9 % slower before, has not been measured with this change, and Nano has two loads, which show no gain. Whoever serves one
request at a time takes `--window 8`.

**Where no round teaches.** With agents that send prompts of 20 to 40 tokens and take replies of two to four, every round comes
behind a prompt, and the table keeps what the load measured (a simulation). There those prices had the right shape and the ones
learned from the late rounds did not, so nothing was built for it. Replies of 16 tokens and more teach with 88 to 97 % of their rounds.

Not measured: a second machine or card, Vulkan, AMD, prompts past 19 000 tokens, Flash-Next, quants whose experts come from the
drive, IQ3_XXS, and a third load of Nano. A dense model's prices do not change.

## What a larger cache of n-gram rows would save (2026-12-31, #541)

The table's rows are kept in a cache of 16 MiB. The question was what 64 MiB to 8 GiB would find
on agent runs. Two runs of `tools/agent-load.py` were recorded on an RTX 4080 (16 GB), i5-13500 and
Samsung 980, with UD-Q4_K_XL, no drafter and replies of 256 tokens. Their texts were then played
against the engine's own `RowCache` and `RowTable::plan`, without a device
(`cargo run --release -p ares-io --example ngram_rows`):

- short: 4 agents, 12 turns each, 118 359 tokens to compute, `--ram 24G`;
- long: 6 agents, 30 turns each, 441 103 tokens, `--ram 32G`.

"Rows" is today's cache, larger. "Blocks" keeps the whole 4 KiB blocks that were read. "Heat" holds
the rows that 69 million tokens of other source code (the crates of a Cargo registry) ask for most,
beside 64 MiB of rows read last. All start empty but heat. The long run:

| Memory | Kept | Prompt rows found | Reads a prompt token | Reply rows found | Reads a reply token | Reply tokens without a read |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 16 MiB | rows (today) | 39.2 % | 6.77 | 43.9 % | 8.98 | 33.0 % |
| 64 MiB | rows | 58.3 % | 5.26 | 55.1 % | 7.18 | 43.1 % |
| 128 MiB | rows | 64.0 % | 4.64 | 58.1 % | 6.70 | 45.8 % |
| 256 MiB to 8 GiB | rows | 64.7 % | 4.54 | 58.9 % | 6.57 | 46.5 % |
| 256 MiB | blocks | 21.0 % | 7.73 | 33.4 % | 10.66 | 21.6 % |
| 1 GiB | blocks | 54.2 % | 5.56 | 53.4 % | 7.46 | 37.2 % |
| 8 GiB | blocks | 75.1 % | 3.14 | 72.3 % | 4.43 | 46.7 % |
| 256 MiB | heat | 66.4 % | 4.41 | 60.0 % | 6.39 | 45.6 % |
| 1 GiB | heat | 73.5 % | 3.53 | 67.0 % | 5.29 | 49.1 % |
| 4 GiB | heat | 84.6 % | 2.07 | 80.0 % | 3.21 | 54.4 % |
| 8 GiB | heat | 85.8 % | 1.90 | 81.5 % | 2.96 | 56.3 % |

- **A cache of rows that starts empty is full of all it can use at 128 to 256 MiB.** The rest are
  rows no text of the run asked for before. The short run reaches that point at 64 MiB: 44.1 % of
  the prompt rows, 29.6 % at 16 MiB. A longer run needs more, so 256 MiB is no bound for a day.
- **Blocks need far more room.** The rows of a text are spread over the table by the hash, so a
  block brings 56 other rows along that are seldom wanted.
- **Past 256 MiB only rows help that nobody asked for yet:** the neighbours in a block, or better,
  rows chosen by heat. How far "heat" goes depends on the texts it
  was made from: these were mostly Rust, as the agents' files are. Prose alone was not tried.

**Against the engine.** A build that takes the size from the environment counted its own lookups and
reads. The play is within about 3 % of them:

| Run | Cache | Reads of the engine | Reads of the play |
| --- | ---: | ---: | ---: |
| short, five runs | 16 MiB | 936 000 to 963 000 | 963 000 |
| short, five runs | 256 MiB | 800 000 to 815 000 | 825 000 |
| long, one run | 16 MiB | 3 106 000 | 3 087 000 |

**Speed.** The short run, A B A B B A B A B A, a server of its own each; the 1-minute load was 4 to
11 before a run, mostly from the runs themselves. Sums over the 48 requests:

| Cache | Turns a minute | Mean | Prompts, s | Replies, s | Experts computed on the CPU |
| ---: | --- | ---: | ---: | ---: | ---: |
| 16 MiB | 27.85, 27.75, 27.28, 27.77, 27.97 | 27.7 | 57.6 | 283.0 | 221 000 |
| 256 MiB | 25.82, 26.63, 27.76, 25.96, 26.96 | 26.6 | 53.2 | 301.3 | 267 000 |

The larger cache made 15 % fewer reads and the prompts 8 % shorter, but the run was no faster. The
ranges overlap, and the 4 % fewer turns a minute are within the spread of the runs. Longer replies
went with more experts computed on the CPU.

The runs do not all have the same work id: files the agents read changed between them. The first two
of each row share one id and the last three another. Within each id the order is the same: 27.8
against 26.2, and 27.7 against 26.9.

**Why the CPU computed more.** Three more runs of each size (A B B A A B) kept the full log:

| Cache | Turns a minute | CPU job, one row, us | CPU job, each of eight rows, us | Misses in VRAM | Experts computed on the CPU |
| ---: | ---: | --- | --- | ---: | ---: |
| 16 MiB | 28.23 | 93, 104, 111 | 89, 89, 103 | 458 000 | 203 000 |
| 256 MiB | 26.79 | 115, 126, 143 | 89, 83, 95 | 566 000 | 276 000 |
| 256 MiB | 28.30 | 96, 123, 113 | 87, 81, 92 | 469 000 | 195 000 |
| 16 MiB | 28.61 | 101, 128, 128 | 87, 84, 95 | 458 000 | 200 000 |
| 16 MiB | 27.73 | 92, 102, 114 | 84, 79, 103 | 490 000 | 224 000 |
| 256 MiB | 27.97 | 125, 139, 148 | 88, 86, 103 | 474 000 | 208 000 |

(The prices are those of the log, by the types Q4_K/Q5_K, Q4_K/Q6_K and Q5_K/Q6_K. The first run has
a work id of its own, the other five share one.)

- **Not the price measured at load.** It differs between loads, for one row by about a third, but the
  CPU's work does not follow it: 208 000 experts at the dearest load, 224 000 at the cheapest.
- **Not the room of the 256 MiB.** The tier in RAM held 6160 to 6280 experts at 16 MiB and 6200 to
  6280 at 256 MiB in the first ten runs, and 6040 to 6080 in the last six.
- **The runs differ in how often VRAM misses.** Over all 16 runs the experts on the CPU go with the
  misses (correlation 0.99), and the turns a minute fall with them (-0.98). The slots in VRAM differ
  by up to 80 within the first ten loads, and loads with few of them tend to miss more, but at 4520 slots the
  misses still ran from 491 000 to 612 000. What else makes them differ is open.

Two of the last three runs at 256 MiB computed as few experts on the CPU as those at 16 MiB, so the
difference of the first ten is no proven effect of the cache. This is no case yet for a larger cache
on this machine. All of it is one kind of agent run, that of `tools/agent-load.py`.

Not measured: a drafter, a slower drive, one request alone, "heat" in the engine, and rows computed
again after a resume (the engine asked for 1 to 3 % more rows than the play).
