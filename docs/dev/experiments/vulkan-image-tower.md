# The image tower on Vulkan (#450)

`--mmproj` loads on Vulkan for the 27B and the 35B: the pass of `qwen3vl::DeviceTower` runs on
`ares-vulkan`'s kernels through the same code as on CUDA ([images.md](../architecture/images.md),
[vulkan.md, "Tower kernels"](../architecture/vulkan.md#tower-kernels)). These are the measurements
of what it gives: the rows against the exact reference and against CUDA's tower, the answers
through the server, what it costs in VRAM, and the time to encode an image against CUDA on the
RTX 4070 and the RTX 3060.

Machine: the RTX 4070 and the RTX 3060 of this machine, NVIDIA driver 620.85.02 for CUDA and
Vulkan 1.4, Linux 7.3. Everything ran inside the GPU lock with production at 0 loaded
models. The tower is Qwen3.8-27B's projector (`mmproj-F16.gguf`, 27 blocks, 885 MiB of weights)
unless a line says the 35B's (the same blocks with another output width).

## The rows

`tests/qwen3vl_device.rs`, on images of the test's own making (llama.cpp's dumps and the Pillow
images of the CUDA tower's checks are not on this machine): 128 x 96 and 256 x 192 pixels against
the exact reference (the CPU pass in `f64`), and all sizes up to 2048 x 2048 (4096 rows, 16384
patches, eight launches of the attention; `ARES_TEST_QWEN3VL_MAX_ROWS=4096`) against the CUDA
tower of the same card. The CUDA tower's rows of each image are kept in
`ARES_TEST_QWEN3VL_ROWS` (`<case>.cuda.f32`), so that a machine without CUDA, an AMD or an Intel
card, holds its Vulkan rows to them as well if the directory is copied there; without them or a
CUDA twin the large images are checked for finite rows and for the two homes' agreement only. The tolerance for the exact rows is the CUDA tower's: the
distance the device's own roundings (the f16 operands of the products, weights, queries, keys,
values and probabilities) carry the reference by, three times that, and 0.1 %; for CUDA's rows twice
that (two implementations of the same roundings in another order).

| Image | Rows | Vulkan from the exact rows | The f16 operands carry | Vulkan from CUDA's rows |
| --- | --- | --- | --- | --- |
| 27B, 128 x 96 | 12 | 1.47e-3 | 1.75e-3 | 5.2e-4 |
| 27B, 256 x 192 | 48 | 1.94e-3 | 1.39e-3 | 8.6e-4 |
| 27B, 640 x 480 | 300 | 2.50e-3 (once, see below) | 2.26e-3 | 1.07e-3 |
| 27B, 1024 x 1024 | 1024 | | | 1.24e-3 |
| 27B, 2048 x 2048 | 4096 | | | 1.42e-3 |
| 35B, 128 x 96 | 12 | 1.76e-3 | 0.85e-3 | 9.8e-4 |
| 35B, 256 x 192 | 48 | 2.23e-3 | 2.12e-3 | 8.8e-4 |
| 35B, 640 x 480 | 300 | 8.16e-3 (once, see below) | 6.65e-3 | 3.94e-3 |
| 35B, 1024 x 1024 | 1024 | | | 1.66e-3 |
| 35B, 2048 x 2048 | 4096 | | | 1.42e-3 |
| Flash-Next (BF16 projector), 128 x 96 | 12 | 0.97e-3 | 0.98e-3 | 6.1e-4 |
| Flash-Next, 256 x 192 | 48 | 1.89e-3 | 1.89e-3 | 6.6e-4 |
| Flash-Next, 640 x 480 | 300 | | | 1.25e-3 |
| Flash-Next, 1024 x 1024 | 1024 | | | 1.27e-3 |
| Flash-Next, 2048 x 2048 | 4096 | | | 1.34e-3 |

(Relative root of the summed squares; the tolerance is on it. Flash-Next's projector is BF16
where the 27B's and the 35B's are F16; its rows are the same on both cards and in both homes, and
from CUDA's rows it is allowed 6.9e-3 to 1.23e-2. The numbers are those of the tree
after the review's fixes, below; the first version of the kernels gave 1.2e-3 to 1.6e-3 from the
exact rows and 0.9e-3 to 2.5e-3 from CUDA's.) The two homes of the weights gave the same rows
bit for bit, and so did the two cards. After the stem and the first two blocks the
residual is within 9.3e-5 / 2.7e-4 / 5.9e-4 of the exact reference (27B) and 1.0e-4 / 2.1e-4 /
4.9e-4 (35B), the same on both cards and in both homes.

With `ARES_TEST_VULKAN_PLAIN=1` (the devices report no cooperative matrices, so the products run on
tiles in shared memory and the attention on tiles) the same tests pass on both cards, with the
rows 1.0e-3 to 3.2e-3 from the exact reference (27B, 128 x 96: 3.19e-3 where the cooperative
matrices gave 1.5e-3; the allowed 6.3e-3) and 0.9e-3 to 3.6e-3 from CUDA's (2.3e-3 and 2.4e-3 at
2048 x 2048).

**The probabilities of the attention are rounded to f16** (a fix of the review of this change). The
first version of both kernels rounded them with `float(float16_t(x))`, which the NVIDIA driver's
compiler folds away: the kernel on tiles summed and multiplied unrounded probabilities, and the one
on matrices multiplied the rounded ones (the stored f16) but divided by a sum of unrounded ones.
CUDA rounds, so the rows moved with the fix, and by what the rounding carries: where the first
version had CUDA's roundings of the probabilities as the only ones between its rows and CUDA's,
both have them now, in another order (chunks of 32 keys here, of 64 there, so the maxima they are
taken against differ). The 35B's 640 x 480 image went from 2.49e-3 to 3.94e-3 from CUDA's rows and
from 5.44e-3 to 8.16e-3 from the exact reference (the f16 operands carry it 6.65e-3; allowed
2.1e-2); the 27B's from 1.48e-3 to 1.07e-3 and from 2.62e-3 to 2.50e-3 (2.26e-3; 7.8e-3). The two
exact distances of 640 x 480 are from one run with the CPU reference computed for this image
(145 s on 8 threads, run apart from the test); the test holds this image to CUDA's rows only.

The ways to round cost very different times, which the fix of the first fix was about (the
attention of one block at 4096 rows, weights in VRAM, `qwen3vl_tower`, the means of 2 to 4
alternating runs under the exclusive lock, each run within 1 % of the others of its kind; load
average of the first minute at the starts 8.3 down to 0.2, other agents' builds ending or not
running; ms, and in brackets the whole pass):

| | RTX 4070, matrices | RTX 3060, matrices | RTX 4070, tiles | RTX 3060, tiles |
| --- | --- | --- | --- | --- |
| the first version (unrounded on NVIDIA) | 42.8 (1529) | 100.5 (3549) | 111.6 | 262.0 |
| rounded on the bits, a copy of `f2h` | 62.4 (2161) | 151.2 (5074) | 137.8 | |
| rounded on the bits, the cheapest integer form for [0, 1] | 49.9 (1722) | 118.7 (4043) | 118.6 | 279.6 |
| stored as f16 and read back (kept) | 43.4 (1545) | 102.1 (3599) | 112.9 | 267.2 |

The rounding on the bits cost the matrices' kernel 46 % and 50 % of its time and the whole pass 41 %
(RTX 4070), and the cheapest integer form still 17 % (a short form, checked against `f2h` on all
1.07e9 floats of [0, 1]); storing the probabilities as f16, which the
matrices' kernel does for the second product anyway, and summing what is read back costs it 1.4 %
(the pass 1.0 % and 1.4 %), and the tiles' kernel, which has to store the probabilities for it (2 KiB
of shared memory, 64 queries by 8 words), 1.2 % and 2.0 %. `unpackHalf2x16(packHalf2x16(x))` in
registers, the form with no memory, rounds on the matrices' kernel but is folded away on the tiles'
(2.05e-4 from the rounded rows, the unrounded ones' distance): it is not used.

The kernels have their own tests (`crates/vulkan/tests/tower.rs`): the f16 rows of the norm and
the GELU are the tile kernels' byte for byte; the residual, the placing of parts and the positions
are the host's `f32` bit for bit; the rotation is the kernel's own arithmetic on the host bit for
bit and the exact rotation within an f16 step plus the two products' roundings; the angles are
the correctly rounded `f32` values of the exact sine and cosine for all 122 352 tested (the range
[0, 2048), small ones and the ends); the attention is 5.3e-5 (on cooperative matrices) and 4.9e-5
(on tiles) from the host's `f64` at 63 patches and 5.7e-5 and 5.5e-5 at 16384, on both cards,
which is what rounding the probabilities to f16 carries it by (a host's attention that rounds
them is 4.3e-5 to 5.1e-5 from the `f64` one), and one test places the probabilities a fifth to
two fifths from an f16 value, where rounding to nearest, cutting and not rounding give rows
2e-4 to 4e-4 apart: both kernels are 7e-7 and 4e-7 from the rounded ones there (the kernel on
matrices was 5e-6 from them before the fix, and the one on tiles 2e-4).

## The answers through the server

A 448 x 336 pixel PNG, a red circle on the left and a blue square on the right on white; greedy,
the chat template's thinking off; the image counts 181 tokens of the prompt.

- **27B (UD-IQ2_XXS, one card, device 0).** On CUDA and on Vulkan (the tower's weights in RAM, and
  on Vulkan also in VRAM) the answers to the English and the German question are the same text,
  token for token over 60 tokens: "In the image, you see: 1. A **red circle** on the left. 2. A **blue
  square** on the right. [...]" and "Auf dem Bild sind zwei geometrische Formen zu sehen: 1. **Ein Kreis**
  - links im Bild, in **Rot**. 2. **Ein Quadrat** - rechts im Bild, in **Blau**. [...]".
- **35B (IQ3_XXS, `--ram 8G`).** On Vulkan on device 0 alone, and on both devices split by layers,
  the model names both shapes and their colours in English and in German: "It is a red circle and a
  blue square." The same question on CUDA with both cards (the load's default split) gives "It looks
  like there are two shapes in this image: [...]", which parts from the Vulkan runs at the second
  token: the text model of another placement rounding in another order, as the one card's
  answers below show, not the tower. On one card (the RTX 4070, device 0) the same
  question gives the same answer on CUDA and on Vulkan, token for token ("It is a red circle and a
  blue square."). Free-running, the 35B's descriptions of the picture ("Describe this image in detail.", 64
  tokens, with the five likeliest tokens' log-probabilities) part between Vulkan and CUDA at a
  token from the 2nd to the 22nd, and CUDA's own descriptions part from one run to the next the
  same way ([below](#why-the-35bs-answers-differ-from-run-to-run-on-cuda)). Two texts that part
  at a near tie have nothing left to compare, so the test (`real_qwen4`,
  `the_35b_scores_the_answer_to_a_picture_on_vulkan_as_on_cuda`) scores one text on both
  backends. Vulkan answers "Which shapes are in this image, where are they and which colours do
  they have? Answer in two sentences." with "There is a red circle on the left side of the image
  and a blue square on the right side." (21 tokens, the same text in all five runs); both backends
  then score those words one token at a time, each after the picture and the words before it (the
  words as the start of the assistant's message that the reply continues, the prompt cache off),
  and the same words after the picture with the colours of its shapes swapped. One card (the
  RTX 4070), no drafters, `--ram 8G`, five runs, nats:

  | Run | Vulkan, picture | CUDA, picture | Apart | A word moves (mean, largest) | CUDA ranks first | Vulkan, swapped | CUDA, swapped |
  | --- | --- | --- | --- | --- | --- | --- | --- |
  | 1 | -2.974 | -3.326 | -0.352 | 0.030, 0.328 | 20 of 21 | -16.150 | -14.424 |
  | 2 | -3.252 | -2.872 | +0.380 | 0.029, 0.201 | 21 | -16.146 | -13.963 |
  | 3 | -3.143 | -3.022 | +0.121 | 0.019, 0.128 | 21 | -16.152 | -14.633 |
  | 4 | -3.232 | -3.257 | -0.025 | 0.049, 0.311 | 21 | -16.143 | -14.930 |
  | 5 | -3.443 | -3.243 | +0.201 | 0.032, 0.218 | 21 | -16.148 | -13.272 |

  Five more runs, on a machine under load 12 to 56: the sums apart -0.699 to +0.372, a word moves
  0.029 to 0.056 on average and 0.181 to 0.574 at most, CUDA ranks 20 or 21 of the 21 words
  first, and the swapped picture scores -13.2 to -15.6 (CUDA) and -16.1 (Vulkan); three runs of
  the final bounds after them: apart -0.106, -0.217 and -0.287. Thirteen of thirteen pass.

  The test holds the mean change of a word to 0.15 nats, the largest to 1.5, the sums to 1.5, CUDA
  to ranking four in five of the words first, and the real picture to scoring 6 nats above the
  swapped one on each backend (the measured 10.0 to 13.2; the word " red" goes from about -0.3 to
  -12 under the swapped picture). The bounds are three times the noise or more: CUDA's own two
  runs of the same words differ by 0.04 on average and 0.24 at most a word (the
  calibration run: CUDA -3.337, -3.183, -3.215 against Vulkan -3.159). A fault of the tower changes
  the rows both text models read and moves the words that name what the picture shows by many
  nats; the swapped colours are what such a fault looks like to the test. The servers run with
  `--drafters none`, so which drafts a step verifies (#437) is not what is scored. The test
  before it compared two free-running texts and passed 2 of 11 runs (the first version's shaders
  1 of 4, the rounding on the bits 0 of 2, the kept shaders 1 of 5).

## Why the 35B's answers differ from run to run on CUDA

Measured on 2026-12-21 on the RTX 4070 and the RTX 3060, the tree after the merge of main
(`e2268083`), the 35B (IQ3_XXS, `--ram 8G`), the picture above or a text. "Fresh servers" is a
new `ares` for each request; "repeats" is the same request three times to one running server with
`cache_prompt` false. The change is the largest change of a chosen token's log-probability before
the answers part.

| Setup | What was asked | Result |
| --- | --- | --- |
| CUDA, one card, default drafters | picture, 64 tokens, 3 fresh servers | the three pairs part at tokens 6, 6 and 22; a chosen token moves up to 0.22, 0.26 and 0.33 before |
| CUDA, one card, `--drafters none` | the same | the pairs part at 2, 22 and 2; up to 0.46: the drafters (#437, #457) are not the cause |
| CUDA, both cards by the default split, `--drafters none` (8908 of 10240 experts have a slot in VRAM) | the same | the pairs part at 22, 22 and 34; up to 0.42 |
| Vulkan, both cards, `--drafters none` (10240 of 10240 slots) | the same | the same 64 tokens, change 0.0000 |
| CUDA, both cards by layers half and half (`--split layer --shares 0.5,0.5`), `--drafters none`: every expert has a slot (10240 of 10240), nothing is computed by the CPU | 3 repeats of the picture (171 prompt tokens) | other tokens, up to 0.12 |
| the same server | 3 repeats of a text of 528 prompt tokens | the same tokens, up to 0.47 |
| the same server | 3 repeats of a text of 27 prompt tokens | the same tokens, up to 0.11 and 0.32 (two servers) |
| the same server | 3 repeats of a prompt of 5 tokens, 24 tokens written | the same tokens, **0.0000** |
| Vulkan, both cards, 10240 slots | 3 repeats of the picture, of the 528-token text, of the 27-token text | 0.0000, 0.036 and 0.0000 |

What the load logs say: the load's choices are not the same twice, but they do not decide it. Each
load rewrites the usage profile of the experts (10112 to 10131 experts with heat in successive loads of one cache
directory; the first load in a directory warms up with a text and writes it), so the tiers a fresh server fills differ by a few experts; the price of a step that the load
measures moves by 1 to 3 % (16 rows: 42.5 to 45.8 ms in five loads); and on one card 30 % of the
experts have no slot in VRAM, which the CPU computes or the device uploads by the measured cost
(`Serve::Measured`). But with every expert in a slot, and so with nothing computed by the CPU, one
running server still gives other log-probabilities for the same request, and only for a prompt of
more than eight rows: a prompt of five tokens and the decode steps after it repeat to the bit.

**The cause.** The many-row expert kernels (`ExpertRowKernels::rows_down`) add each row's experts
into the row with `red.add`, "the order in which a row's picks are added depends on the
schedule, so the sum can differ in its last bit from run to run"
([kernels.md](../architecture/kernels.md), "Invariants and limits"). A prompt step of more than eight
rows runs them; the 35B's rounding to f16 and to 8-bit activations in the layers after it
carries a last bit to 0.1 to 0.5 nats in a log-probability. Vulkan took steps of eight rows at
most for a mixture then (its many-row expert kernels came with #486), so with every expert in a slot
it repeated to the bit, and its other runs differ only where experts without a slot are computed by
the CPU. This is the documented behaviour ([overview.md](../architecture/overview.md), "Greedy
output need not repeat bit for bit from run to run"), and not #457's choice of draft trees. Its
size on this model is the reason no test of the tower may rest on where two CUDA texts part, or
on a bound under 0.5 nats for one word of CUDA's answer.

## VRAM

Both backends take the same: the weights' two slots or all of them, plus the scratch of the
largest image. For the 27B's projector, as `qwen3vl_tower` measures (the driver's free memory in
brackets):

| | CUDA | Vulkan |
| --- | --- | --- |
| weights in VRAM, held between images | 885.6 MiB (886.0) | 887.5 MiB (889.3) |
| weights in RAM, held between images (two slots) | 58.3 MiB (60.0) | 58.4 MiB (59.7) |
| page-locked RAM, RAM home | 885.6 MiB | 887.5 MiB |
| scratch for the largest image (4096 rows) | 336.6 MiB (338.0) | 336.1 MiB (336.2) |
| the load log's figure for the RAM home (slots and scratch) | 394.9 MiB | 394.5 MiB |
| the load log's figure for the VRAM home | | 1.20 GiB |

Vulkan's `ffn_down` takes 4352 inputs (a step of 64) against CUDA's 4320 (a step of 32), which is
the 1.9 MiB more in the weights (27 blocks of 1152 rows of 32 more f16 values); the layout of its
f16 activations makes the scratch 0.5 MiB smaller. The cost is the same on the RTX 4070 and the
RTX 3060.

## Time to encode an image against CUDA

`qwen3vl_tower` (27B's projector, an image of the rows named, the pass timed on the device with
events, three rounds each, the figure is the example's median round), alternating CUDA, Vulkan,
CUDA, Vulkan on each card under the exclusive lock (`gpu.sh exclusive`, no builds beside it),
2026-12-21, 16:20 to 16:40 CET, on the tree after the review's fixes (the first measurement, of
10:45 to 11:00 on the tree before them, differed by the attention's roundings only: Vulkan at 4096
rows 1531 and 3556 ms, the attention 42.7 and 100 ms a block). Load average (1, 5, 15 minutes) at
the starts of the four runs on the RTX 4070: 6.1 5.0 6.4, 5.0 4.8 6.3, 4.2 4.6 6.3, 3.5 4.4 6.2
(builds of other agents ending as the lock was taken); on the RTX 3060: 1.6 3.8 5.8, 1.4 3.5 5.7,
0.9 3.1 5.5, 1.1 3.0 5.3. The two runs of a backend differ by 0.3 % at most on the RTX 4070 and by
0.7 % at most on the RTX 3060 (the CUDA runs at 4096 rows on it, 2296.7 and 2313.9 ms), so the
figures, which are the means of the two, do not depend on the load. Times in ms.

**RTX 4070** (the uploads of the RAM home alone run at 24.6 GB/s):

| Rows (pixels) | CUDA, weights in VRAM | Vulkan, VRAM | Vulkan / CUDA | CUDA, RAM | Vulkan, RAM | Vulkan / CUDA |
| --- | --- | --- | --- | --- | --- | --- |
| 256 (512 x 512) | 26.9 | 27.9 | 1.04 | 38.0 | 65.3 | 1.72 |
| 1024 (1024 x 1024) | 141.1 | 163.2 | 1.16 | 143.9 | 200.9 | 1.40 |
| 4096 (2048 x 2048) | 1014.2 | 1547.7 | 1.53 | 1015.8 | 1583.5 | 1.56 |

**RTX 3060** (the uploads alone run at 3.3 GB/s: the card's link is slow):

| Rows (pixels) | CUDA, VRAM | Vulkan, VRAM | Vulkan / CUDA | CUDA, RAM | Vulkan, RAM | Vulkan / CUDA |
| --- | --- | --- | --- | --- | --- | --- |
| 256 | 62.1 | 66.1 | 1.06 | 279.8 | 347.0 | 1.24 |
| 1024 | 309.9 | 380.2 | 1.23 | 342.2 | 662.1 | 1.93 |
| 4096 | 2305.3 | 3602.7 | 1.56 | 2329.8 | 3873.2 | 1.66 |

Where the time goes (RTX 4070, weights in VRAM; the attention of one block alone times 27):

| Rows | CUDA attention | Vulkan attention | Vulkan on tiles | CUDA the rest | Vulkan the rest |
| --- | --- | --- | --- | --- | --- |
| 256 | 0.11 ms a block (45 TFLOPS), 3 ms | 0.16 ms (30 TFLOPS), 4 ms | 0.52 ms (9 TFLOPS), 14 ms | 24 ms | 24 ms |
| 1024 | 1.52 ms (51 TFLOPS), 41 ms | 2.33 ms (33 TFLOPS), 63 ms | 6.89 ms (11 TFLOPS), 186 ms | 100 ms | 100 ms |
| 4096 | 22.5 ms (55 TFLOPS), 607 ms | 43.4 ms (28.5 TFLOPS), 1172 ms | 113 ms (11 TFLOPS), 3048 ms | 408 ms | 376 ms |

- **Everything but the attention is as fast as CUDA's or faster**: the products on Vulkan's
  cooperative matrices, the layer norms and the rest take 24, 100 and 376 ms against CUDA's 24, 100
  and 408 ms. The whole gap at 4096 rows is the attention, 28.5 TFLOPS against 55.
- **The attention on cooperative matrices** (`tower_attention_cm.glsl`, written for this) is 1.5 to
  1.9 times CUDA's time (1.9 at 4096 rows on both cards: 43.4 against 22.5 ms, 102.5 against 53.1).
  Four subgroups share the keys and values of a chunk of 32 and pass the scores and probabilities
  through shared memory, which CUDA's kernel keeps in registers; a chunk of 64 keys would not fit
  the 48 KiB of shared memory that a workgroup may use on these cards. Not tuned further here.
- **The attention on tiles** (`vulkan-plain`, the device told it has no cooperative matrices; the
  kernel every device without them runs, one run on the RTX 4070) is 2.6 times the matrices' time at
  4096 rows (113 ms a block), and the whole pass takes 4246 ms there, where the products run on
  tiles too.
- **The weights in RAM** cost Vulkan the whole upload: 37 ms on the RTX 4070 and 280 ms on the
  RTX 3060 at every size, where CUDA's copy engine hides 71 to 96 % of it behind the pass on the
  RTX 4070 (it adds 1.6 to 11 ms) and 22 to 91 % on the RTX 3060 (it adds 26 to 218 ms). The
  device has one queue, and the copies of the tower's copy stream go through it in order with the
  pass's launches, so Vulkan hides 0 to 4 % of the upload. The VRAM home (`--mmproj-weights vram`,
  1.2 GiB) has no such cost, and is the home to take on Vulkan where the VRAM allows it. A queue of
  its own for the copies would give the RAM home CUDA's overlap; it is not built.

## Not done

- The attention on cooperative matrices at CUDA's rate; the gap above is all of what is left of
  the tower's time against CUDA at 1024 rows and more. The plan was to port the prefill's
  `flash_attn_cm1.comp` (the kernel the text model's attention runs on) to the tower's heads of
  72 values and take its time; `tower_attention_cm.glsl` is code of its own instead (all
  patches see all patches: no causal mask and no key-value cache; heads of 72 values, one size
  per compile), and the port was not built or timed, so whether it would close the 1.5 to 1.9
  times is not known.
- A queue for the uploads of the RAM home beside the pass.
- The llama.cpp reference dumps (`ARES_TEST_QWEN3VL_REF`, the Pillow images) are not on this
  machine, so the exact-reference cases are the test's own images up to 256 x 192 pixels; the
  CPU reference takes half an hour for the 4060-row image of the CUDA tower's checks.
- Glimmer's tower (#428) and the extraction of the tower into a crate both backends and
  Glimmer's tower use (`crates/model/src/vision/`).
