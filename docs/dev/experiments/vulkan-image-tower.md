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
the exact reference (the CPU pass in `f64`), and all four sizes up to 1024 x 1024 (1024 rows)
against the CUDA tower of the same card. The tolerance for the exact rows is the CUDA tower's: the
distance the device's own roundings (the f16 operands of the products, weights, queries, keys,
values and probabilities) carry the reference by, three times that, and 0.1 %; for CUDA's rows twice
that (two implementations of the same roundings in another order).

| Image | Rows | Vulkan from the exact rows | The f16 operands carry | Vulkan from CUDA's rows |
| --- | --- | --- | --- | --- |
| 27B, 128 x 96 | 12 | 1.23e-3 | 1.75e-3 | 9.2e-4 |
| 27B, 256 x 192 | 48 | 1.57e-3 | 1.39e-3 | 2.18e-3 |
| 27B, 640 x 480 | 300 | | | 1.48e-3 |
| 27B, 1024 x 1024 | 1024 | | | 1.72e-3 |
| 35B, 128 x 96 | 12 | 1.33e-3 | 0.85e-3 | 9.8e-4 |
| 35B, 256 x 192 | 48 | 2.14e-3 | 2.12e-3 | 9.1e-4 |
| 35B, 640 x 480 | 300 | | | 2.49e-3 |
| 35B, 1024 x 1024 | 1024 | | | 1.69e-3 |

(Relative root of the summed squares; the tolerance is on it.) The two homes of the weights gave
the same rows bit for bit, and so did the two cards. After the stem and the first two blocks the
residual is within 9.3e-5 / 2.7e-4 / 5.9e-4 of the exact reference (27B) and 1.0e-4 / 2.1e-4 /
4.9e-4 (35B), the same on both cards and in both homes.

With `ARES_TEST_VULKAN_PLAIN=1` (the devices report no cooperative matrices, so the products run on
tiles in shared memory and the attention on tiles) the same tests pass on both cards, with the
rows 1.0e-3 to 3.0e-3 from the exact reference (27B, 128 x 96: 2.95e-3 where the cooperative
matrices gave 1.2e-3; the allowed 6.3e-3) and 1.0e-3 to 2.5e-3 from CUDA's.

The kernels have their own tests (`crates/vulkan/tests/tower.rs`): the f16 rows of the norm and
the GELU are the tile kernels' byte for byte; the residual, the placing of parts and the positions
are the host's `f32` bit for bit; the rotation is the kernel's own arithmetic on the host bit for
bit and the exact rotation within an f16 step plus the two products' roundings; the angles are
the correctly rounded `f32` values of the exact sine and cosine for all 122 352 tested (the range
[0, 2048), small ones and the ends); the attention is 5.6e-5 (on cooperative matrices) and
3.6e-7 (on tiles) from the host's `f64` at 63 patches and 6.0e-5 and 1.5e-6 at 16384, on both cards.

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
  blue square."). A description ("Describe this image in detail.", 64 tokens, with the five
  likeliest tokens' log-probabilities) is the same on both for six tokens and parts at the
  seventh: "a simple, clean graphic" on CUDA, "a simple, minimalist graphic" on Vulkan. CUDA
  ranks its token 0.258 nats above Vulkan's, Vulkan ranks its own 0.218 nats above CUDA's: a near
  tie of two backends that round in another order, which the test (`real_qwen4`,
  `the_35b_answers_a_picture_on_vulkan_as_on_cuda_up_to_a_near_tie`) accepts up to 0.5 nats for
  the two gaps together (`NEAR_TIE_NATS`, twice).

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
2026-12-21, 10:45 to 11:00 CET, on the tree of the commit "ares-model: the image tower generic
over the backend". Load average (1, 5, 15 minutes) at the starts of the four runs on the RTX 4070:
7.2 6.3 4.7, 5.8 6.0 4.7, 4.7 5.7 4.6, 4.1 5.6 4.6 (other agents' builds ending as the lock was
taken); on the RTX 3060: 1.7 4.6 4.3, 1.4 4.3 4.2, 1.6 4.0 4.1, 1.4 3.7 4.0. The two runs of a
backend differ by 0.5 % at most (0.2 % at 4096 rows on the RTX 4070), so the figures, which are the
means of the two, do not depend on the load. Times in ms.

**RTX 4070** (the uploads of the RAM home alone run at 24.6 GB/s):

| Rows (pixels) | CUDA, weights in VRAM | Vulkan, VRAM | Vulkan / CUDA | CUDA, RAM | Vulkan, RAM | Vulkan / CUDA |
| --- | --- | --- | --- | --- | --- | --- |
| 256 (512 x 512) | 26.9 | 27.8 | 1.03 | 38.0 | 65.3 | 1.72 |
| 1024 (1024 x 1024) | 140.9 | 161.9 | 1.15 | 143.8 | 199.7 | 1.39 |
| 4096 (2048 x 2048) | 1012.1 | 1531.2 | 1.51 | 1014.1 | 1567.0 | 1.55 |

**RTX 3060** (the uploads alone run at 3.3 GB/s: the card's link is slow):

| Rows (pixels) | CUDA, VRAM | Vulkan, VRAM | Vulkan / CUDA | CUDA, RAM | Vulkan, RAM | Vulkan / CUDA |
| --- | --- | --- | --- | --- | --- | --- |
| 256 | 62.0 | 65.8 | 1.06 | 279.9 | 346.6 | 1.24 |
| 1024 | 310.8 | 378.0 | 1.22 | 342.3 | 659.2 | 1.93 |
| 4096 | 2306.8 | 3555.9 | 1.54 | 2326.9 | 3823.0 | 1.64 |

Where the time goes (RTX 4070, weights in VRAM; the attention of one block alone times 27):

| Rows | CUDA attention | Vulkan attention | Vulkan on tiles | CUDA the rest | Vulkan the rest |
| --- | --- | --- | --- | --- | --- |
| 256 | 0.11 ms a block (45 TFLOPS), 3 ms | 0.16 ms (30 TFLOPS), 4 ms | 0.51 ms (9 TFLOPS), 14 ms | 24 ms | 24 ms |
| 1024 | 1.52 ms (51 TFLOPS), 41 ms | 2.33 ms (33 TFLOPS), 63 ms | 6.80 ms (11 TFLOPS), 184 ms | 100 ms | 99 ms |
| 4096 | 22.5 ms (55 TFLOPS), 607 ms | 42.7 ms (29 TFLOPS), 1153 ms | 112 ms (11 TFLOPS), 3024 ms | 405 ms | 378 ms |

- **Everything but the attention is as fast as CUDA's or faster**: the products on Vulkan's
  cooperative matrices, the layer norms and the rest take 24, 99 and 378 ms against CUDA's 24, 100
  and 405 ms. The whole gap at 4096 rows is the attention, 29 TFLOPS against 55.
- **The attention on cooperative matrices** (`tower_attention_cm.glsl`, written for this) is 1.5 to
  1.9 times CUDA's time. Four subgroups share the keys and values of a chunk of 32 and pass the
  scores and probabilities through shared memory, which CUDA's kernel keeps in registers; a
  chunk of 64 keys would not fit the 48 KiB of shared memory that a workgroup may use on these
  cards. Not tuned further here.
- **The attention on tiles** (`vulkan-plain`, the device told it has no cooperative matrices; the
  kernel every device without them runs, one run on the RTX 4070) is 2.6 times the matrices' time at
  4096 rows (112 ms a block), and the whole pass takes 4213 ms there, where the products run on
  tiles too.
- **The weights in RAM** cost Vulkan the whole upload: 36 to 38 ms on the RTX 4070 and 269 to
  281 ms on the RTX 3060 at every size, where CUDA's copy engine hides 71 to 95 % of it behind
  the pass on the RTX 4070 (it adds 2 to 11 ms) and 22 to 93 % on the RTX 3060 (it adds 19 to
  218 ms). The device has one queue, and the copies of the tower's copy stream go through it in
  order with the pass's launches, so Vulkan hides 0 to 5 % of the upload. The VRAM home (`--mmproj-weights vram`, 1.2 GiB) has no
  such cost, and is the home to take on Vulkan where the VRAM allows it. A queue of its own for
  the copies would give the RAM home CUDA's overlap; it is not built.

## Not done

- The attention on cooperative matrices at CUDA's rate; the gap above is all of what is left of
  the tower's time against CUDA at 1024 rows and more.
- A queue for the uploads of the RAM home beside the pass.
- The llama.cpp reference dumps (`ARES_TEST_QWEN3VL_REF`, the Pillow images) are not on this
  machine, so the exact-reference cases are the test's own images up to 256 x 192 pixels; the
  CPU reference takes half an hour for the 4060-row image of the CUDA tower's checks.
- Glimmer's tower (#428) and the extraction of the tower into a crate both backends and
  Glimmer's tower use (`crates/model/src/vision/`).
