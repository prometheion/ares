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
`qwen4_35b_answers_within_the_measured_drift_from_the_reference_in_every_placement`: three answers of 32 tokens, each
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
