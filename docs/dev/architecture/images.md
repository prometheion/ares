# The image tower

Three projectors are served. `ares-model::qwen3vl` holds the one the Qwen models read
images through (`clip.projector_type = qwen3vl_merger`; one file per model, the same shape with
other weights and another output width); `ares-model::muse_glimmer::vision` holds Muse Glimmer's
(`clip.vision.projector_type = muse-glimmer-1.5`, [below](#muse-glimmers-projector)), which
reuses its kernels, its homes and its device code where the two passes agree. The third,
Mistral 5 Nano's `pixtral` projector ([below](#pixtrals-projector)), is in
`ares-model::nemochonk::vision`.
`ares-model::vision` is what a model sees of either: it reads the projector type of a file and
opens the projector it names (`vision::Projector`, `vision::TowerAt`), with the markers its
images are written between in a prompt (`vision::Markers`). Qwen's sits beside `qwen35` and
`qwen4exp` with the same parts:

| Part | What it is |
| --- | --- |
| `config`, `weights` | read strictly: an unknown `clip.*` key, another projector type, deepstack layers, an activation other than GELU, a merge other than 2 x 2, and a missing, misshapen or foreign tensor are refused by name |
| `synthetic` | `ares_model::qwen3vl::synthetic` writes a made-up `clip` projector (patches, position table, tower and merger) for the host and device tests and the server's synthetic image path |
| `image` | the pixel work in front of the pass (reading image files is the server's) |
| `reference` | a CPU pass, the test oracle, as the language models' references are |
| `device` | the pass on a device ([below](#on-the-device)) |

The tower runs on CUDA and on Vulkan, through the same code (`DeviceTower<B: Gpu>`); the Vulkan
kernels of its non-matrix parts are in [vulkan.md, "Tower kernels"](vulkan.md#tower-kernels).

## Pixels and the pass

**Pixels** (`image`), each operation as llama.cpp's `mtmd` does it:

1. The size rule: both sides to the nearest multiple of 32 pixels (ties to the even multiple),
   then scaled into the limits of 8 and 4096 rows by default. An image that is still over the
   limit has its longer side cut to it (llama.cpp keeps the size; the scratch holds the limit).
2. A bicubic resize in the 22-bit fixed point of Pillow's resampling (`image::resize`, which
   takes Pillow's Lanczos filter of three lobes as well, for Muse Glimmer's projector).
3. `(value / 255 - mean) / std`.
4. Patch rows in the merger's order (`patch_rows`), which the reference and the device both
   read.

**The pass** (`reference`): patch rows of 768 values through the sum of the two patch kernels;
the 48 x 48 position table resized bilinearly with aligned corners; 27 blocks (layer norm, one
matrix for query, key and value, query and key rotated in two halves of a head by the patch's row
and column, full softmax attention, the MLP with the tanh GELU); the last norm; the merger over
four patches side by side. Sums are accumulated in `f64` and rounded to `f32` once, in an order
fixed by the data's length, so the rows have the same bits on any number of threads. Every stage
can be tapped. On the development machine's 16 threads, under other load, it takes 32 to 37 s
for 256 rows and 115 to 127 s for 1024.

**Large values.** The tower's residual holds values in the thousands beside values near one: in
the 27B's projector it stays below 21 for nine blocks, is about 430 to 520 from block 9 on and
about 6000 after the last block, where one MLP writes a value that large; 8384 is the largest
seen (Flash-Next's projector). Sums of such values need `f32`.

### Checked against llama.cpp

The reference has three arithmetics: exact; with llama.cpp's roundings; and `HalfOperands`, with
the device's roundings ([below](#checked-on-the-device)). The exact one is what a device is
compared with.

- Rows of both projectors were taken from the fork's `llama-mtmd-debug` on the CPU for eleven
  square patterns of 4 to 1024 rows, with the sum of every graph node. That program computes a
  noisy pass: it rounds pixels and patch kernels to f16, every BF16 matrix's input to bf16, the
  GELU to f16 on both sides, and with flash attention queries, keys and values to f16. The second
  arithmetic has the first three of these.
- Up to the end of the first block the stage sums agree to 5e-6 of the summed magnitudes. After
  that they drift, since a value that differs in its last bit can round to the other bf16
  neighbour: changing only the sums' precision (`f32` for `f64`) moved the reference with
  roundings by 0.2 to 0.9 % on four images.
- How much the roundings matter depends on the image, so the test measures it per image as the
  distance between the reference with and without them (0.2 to 7 %, largest for a one-colour
  image) and allows three times that plus 0.1 %.
- On the eleven images of both projectors: with roundings the reference is 0.2 to 2.2 % from
  llama.cpp's rows (relative root of the squared differences), exact 0.2 to 6.3 %; llama.cpp with
  flash attention is 0.6 to 1.2 % from llama.cpp without.
- The resize could not go through llama.cpp (its debug program reads no image file). It equals
  Pillow 13 byte for byte on ten images when Pillow filters the columns first, as llama.cpp does.
  One call of Pillow filters the rows first when that leaves the smaller picture between passes,
  and then differs from llama.cpp (two of ten images, up to 16 of 255 on a checkerboard).

## On the device

`qwen3vl::DeviceTower<B>` runs the pass on one device of a backend `B` (`ares_gpu::Gpu`: CUDA
or Vulkan; its `Layout` carries what differs, below): an image's patch rows in
(`image::patch_rows`), the merged rows of the language model's width out, in a device buffer the
language model reads ([Images in a prompt](#images-in-a-prompt)).

| Piece | How |
| --- | --- |
| Products | the language models' tile kernels (`Kernels::matmul`) on their f16 path: f16 operands, f32 sums. Activations are prepared in that path's form (each row divided by the power of two above its largest value, so a row of thousands keeps its precision). `ffn_down` has 4304 inputs, not a multiple of the backend's step (`Kernels::matmul_input_multiple`: 32 on CUDA, 64 on Vulkan): its rows get 16 zero columns at load on CUDA (4320) and 48 on Vulkan (4352), and the GELU before it writes as many zeros. The patch matrix is the sum of the file's two kernels, formed once in `f32` (768 inputs, no convolution). |
| Everything else | `crates/cuda/kernels/tower.cu`, `ares_cuda::TowerKernels` (on Vulkan `crates/vulkan/shaders/tower_*`, `ares_vulkan::TowerKernels`, with the same arguments and semantics): layer norm with bias, and bias with tanh GELU, each writing the next product's f16 input in the same launch; the residual add in `f32` with the product's bias; the patches' bias and the resized position table, every operation the reference's in its order without contraction, so these are its bits; query, key and value with bias, query and key rotated by row and column (angles built by multiplying on in `f32` as the reference does), as f16 rows per head |
| Attention | every patch over every patch (up to 16384 patches for 4096 rows), no mask, no pages, so a kernel of its own (on Vulkan one on cooperative matrices and one on tiles in shared memory, chosen at load by timing both on a made-up problem, and named in the load log) in FlashAttention 2's shape; CUDA's: a block holds 128 queries of one head (8 warps of 16) in registers and walks the keys in chunks of 64, copying the next chunk into shared memory while this one computes. The 72-value head is padded to 80 for the products; sums and the online softmax are f32; probabilities are rounded to f16 (to nearest) for the second product and summed as rounded, on Vulkan through shared memory as f16 (a compiler may fold a conversion and its inverse in registers away, NVIDIA's does). |
| Groups | a block's work before and after attention is row by row, so it runs 2048 patches at a time. What grows with the image is the residual, query, key, value and the attention output (16.5 KiB a patch): scratch is 336.6 MiB for 4096 rows, 133 MiB for 1024 (its attention-output region also takes the merged rows at the end, which are wider). Groups of 4096 patches were 1.6 to 3.8 % faster on both cards but cost 68 MiB more scratch from 1024 rows on; the VRAM is worth more to the language model. |

**Two homes for the weights** (`qwen3vl::Home`, `--mmproj-weights`; llama.cpp's `mmproj` with and
without `no-mmproj-offload`; the code is `crate::vision::placed`, which Muse Glimmer's tower
shares). The weights are one image of bytes in the device's layout, cut into
units: the stem (patch matrix, bias, position table), each of the 27 blocks (29.1 MiB), and the
merger's two matrices in parts of whole tiles of output rows no larger than a block (2 and 2 parts
for the 27B's projector, 2 and 1 for Flash-Next's).

| Home | How |
| --- | --- |
| `vram` | uploaded at load; every unit is read where it lies |
| `ram` (default) | page-locked RAM, booked by the model that carries the tower as required memory inside `--ram` (`DeviceTower::pinned_bytes`, added to `Model::pinned_ram`). Every image uploads it unit by unit into two VRAM slots on the tower's own copy stream: unit `u + 2` goes into unit `u`'s slot once the pass has recorded that it is done with it, and the pass waits for a unit's upload before its first launch, so the next upload runs while the current unit computes. Between images it holds the two slots and nothing else. |

Both homes launch the same kernels on the same units, so their rows are the same bit for bit (the
tests compare them). On Vulkan, which has one queue per device, the copy stream and the compute
stream are recording contexts the events order, so an upload shares the queue with the pass
before it ([vulkan.md](vulkan.md#tower-kernels)).

### Checked on the device

`tests/qwen3vl_device.rs` compares against the exact reference with a tolerance measured per
image: `HalfOperands` applies the device's roundings (every product's inputs in the f16 form
above, weights, queries, keys, values and probabilities to f16); its distance from the exact rows
says how far such roundings carry the image, and the device may be three times that plus 0.1 %.
The cases are the eleven square patterns and the ten own images of the Pillow check (wide, tall,
below the minimum, one shrunk to 4060 rows). The reference's rows are kept in a directory, since
an image of 4060 rows takes it half an hour on 12 CPU threads.

The residual after the stem and the first two blocks is checked value by value too. The kernels
have their own tests (`crates/cuda/tests/tower.rs`): the f16 rows the norm and GELU write are the
tile kernels' form byte for byte; the residual, the placing of parts and the positions are the
host's `f32` bit for bit; the rotation is within an f16 step and attention within 2e-3 of the
host's `f64`.

On Vulkan (`ARES_TEST_VULKAN=1`) the same file runs the tower on every Vulkan device against the
exact reference where the image is small enough for it (the dumps and images above are not needed:
the images are the test's own), against the CUDA tower of the same card (`ARES_TEST_CUDA=1`, twice
the distance), and in both homes bit for bit; `crates/vulkan/tests/tower.rs` holds its kernels
as `crates/cuda/tests/tower.rs` holds CUDA's. Numbers and the time against CUDA:
[experiments/vulkan-image-tower.md](../experiments/vulkan-image-tower.md).

<details><summary>Measured on both cards (2026-11-16)</summary>

Both projectors, all 21 cases up to 4060 rows:

- The device is 3.0e-4 to 6.7e-3 from the exact rows, 0.62 to 1.8 times as far as the reference
  with the device's roundings, so no case used more than 37 % of its tolerance. The 4060-row
  image: 1.05e-3 for the 27B's projector and 1.39e-3 for Flash-Next's, against 1.08e-3 and
  1.33e-3.
- The two homes gave the same rows bit for bit, and so did the two cards.
- Residual against the exact reference: 0.9e-4 to 1.7e-4 after the stem (the patch product's f16
  operands), 2.1e-4 to 3.2e-4 after block 0, 3.6e-4 to 7.5e-4 after block 1, the same on both
  cards and in both homes.

</details>

## Muse Glimmer's projector

`ares-model::muse_glimmer::vision` has the same parts as `qwen3vl` (`config`, `weights`,
`synthetic`, `image`, `reference`, `device`, `plan`, `projector`), each read strictly: an unknown
`clip.*` key, another projector type, a merge other than 2 x 2, a bias the pass has no place
for (the patch kernels and the adapter have none) and a missing or misshapen tensor are refused
by name. The graph is llama.cpp's `mtmd` for this projector (`models/muse-glimmer.cpp` and
`build_vit` in `mtmd-graph.cpp` at 50283ac0), stage by stage.

**Pixels** (`image`). The size rule is transformers' `get_aspect_ratio_preserving_size` as
`muse_glimmer_grid_size` writes it, in `f64`: in cells of 28 pixels (two patches of 14 a side),
the sides are scaled down by the square root of the excess when they cover more than the most
rows, rounded down and up, and of the four sizes that fit the one whose ratio of height to width
is closest to the image's is taken, the larger on a tie. When none fits (a side is under one
cell), both are rounded, at least one cell, and the longer is cut to the most rows: llama.cpp
keeps the rounded size, which for a thin strip at a small limit is more rows than the limit
(16384 x 56 pixels at 256 is 274 rows there, 256 here), and the tower's scratch holds the most
rows. The most is `--image-max-tokens`, 1024 by default as llama.cpp's for this projector
(`set_default_max_tokens`; it takes 4096); there is no least. The image is stretched to that
size with Pillow's Lanczos filter (`qwen3vl::resize` with `Resample::Lanczos`, the same 22-bit
fixed point as the bicubic one) and normalised with mean and std 0.5.

**The pass** (`reference`):

1. Patch rows of 588 values through the sum of the two patch kernels (no bias), plus the 32 x 32
   learned position table resized bilinearly to the grid at half cells (ggml's `UPSCALE`
   without aligned corners, its arithmetic: `a (1 - dx)(1 - dy) + b dx (1 - dy) + c (1 - dx) dy
   + d dx dy`).
2. The rows in window order (`muse_glimmer_sp_perm`): windows of 32 x 32 patches row by row over
   the grid, those at the right and bottom edges cut, and inside a window its patches row by row
   (`image::Order`). Every window is then a range of rows.
3. `v.pre_ln`, then 50 blocks: layer norm; query, key and value, three matrices with bias; query
   and key rotated by ggml's 2D rotation (`build_rope_2d`, normal mode: neighbouring pairs; the
   first 48 values of a head by the patch's column plus one, the last 48 by its row plus one,
   base 10000 over 48 values); attention over the patch's window in the sparse blocks and over
   the image in every fourth block and the last (13 of 50); the output matrix with bias; the
   residual; layer norm; up with bias, the exact GELU (`erf`), down with bias; the residual.
4. `v.post_ln`, the rows back in the grid's order, and every 2 x 2 cell of patches into one row
   of 6144 values, channel by channel (`c * 4 + s`, patch `s` of the cell row by row).
5. The adapter: `mm.0` (6144 to 4096), the exact GELU, `mm.1` (4096 to 4096), the exact GELU,
   `mm.2` (4096 to the language model's 6656). No biases.

In a prompt an image is `<|image_start|>`, one `<|patch|>` per row, `<|image_end|>` (the
markers `mtmd` writes for this projector). As for Qwen's, an image part reaches the template as
text with the private-use character at its place, as llama-server hands it its media marker, so
the `<|patch|>` the template writes for an image part of its own is not used. Its rows take one
position each, one after the other (`ares_runtime::ImagePositions::Sequential`: llama.cpp gives
Glimmer's image chunks no 2D positions), and the text after it goes on behind them. The language
model puts every input row, the image's too, through its weightless RMS norm, as llama.cpp's
does.
Video is refused by name: the template has a place for it, but its frames would have to be
decoded by a decoder under a licence Ares may take (llama.cpp uses ffmpeg).

**On the device** (`device`, `DeviceTower<B: Gpu>`) the pass runs on Qwen's kernels where they
are the same operation and on kernels of its own where Glimmer's differ, on CUDA and on Vulkan:

| Piece | How |
| --- | --- |
| Products | the tile kernels' f16 path, as Qwen's tower. The Q4_K_M file's blocks are Q4_1 (query, key, output, up) and Q8_0 (value, down); the adapter is BF16. The patch matrix (588 inputs) gets zero columns to the backend's step: 608 on CUDA, 640 on Vulkan. `mm.0`'s columns are permuted at load so that a merged row is the four patch rows side by side (device column `s * 1536 + c` is the file's `c * 4 + s`), which the gather and the norm write in one pass; a quantized `mm.0` would be stored as F16 for that. |
| Row kernels | the f32 norm (`v.pre_ln`, in place on the residual: the shared `layer_norm_f32`), the exact GELU writing the next product's f16 input (`tower_gelu_erf_f16`; on Vulkan the erf of llama.cpp's `unary_ops.glsl`), the positions at half cells (`positions_at`, the host's arithmetic), the rotation of the three planes with their biases (`rotate_planes`, angles built by multiplying on in `f32` as the reference does), and the gather of the patch rows into the merged rows (`gather`). The norms with an f16 output, the residual and the placing of parts are Qwen's. |
| Attention | Qwen's kernel in a variant for heads of 96 values (`attention_window`: a range of rows attends over itself), launched once per window in the sparse blocks and once over the image in the global ones. CUDA: 53248 bytes of shared memory a block; Vulkan: 14336 (tiles) and 27904 (cooperative matrices), chosen at load by timing as for Qwen's. |
| Weights | the units are the stem, the 50 blocks and the adapter's matrices in parts no larger than a block; both homes as Qwen's (`crate::vision::placed`, shared), the same rows bit for bit. |

### Checked

- `muse_glimmer_vision` (host): the configuration and its refusals by name, the size rule
  against llama.cpp's formula and thin strips cut to the limit, the window order, the positions at half cells, the layout of the
  real file's units (none larger than a block; the scratch about 209 MiB at 1024 rows) and
  `mm.0`'s column order.
- `muse_glimmer_vision_real` against llama.cpp's CPU (`llama-mtmd-debug` at 50283ac0, `-fa off`,
  the Q4_K_M file; checkerboard, gray and rainbow at 224 and 476 pixels). llama.cpp's CPU path
  rounds the input of every Q4_1 and Q8_0 matrix to 8 bits in blocks of 32, the pixels and the
  patch kernels to f16 and the adapter's input to bf16; the reference with those roundings
  (`Arithmetic::ForkCpu`) gives every stage's sum of the first block within 2.6e-5 of llama.cpp's
  (a part of the sum of the magnitudes) and of every block within 1.3e-3. Its rows are 0.03 to
  0.11 from llama.cpp's (relative root of the squared differences), the exact reference's 0.10
  to 0.23: the 8-bit roundings alone move the rows 0.11 to 0.26 through 50 blocks, and two
  images are 0.72 to 1.12 apart.
- `muse_glimmer_vision_device` on the RTX 4070 and the RTX 3060, with CUDA and with Vulkan, in
  both homes (the same rows bit for bit) and in ranges of units (the rows of a whole pass): the
  real projector on an image of 476 x 476 pixels (289 rows) is 2.65e-2 from the exact reference
  with CUDA and 3.15e-2 with Vulkan, where the reference with the device's f16 operands is 2.95e-2
  from it (allowed: three times that and 1e-3), and Vulkan's rows are 9.97e-3 from CUDA's; after
  the first two blocks the residual is within 5.2e-4. Made-up projectors (112 x 112, 280 x 168,
  476 x 84 pixels): 6.3e-4 to 7.0e-4, allowed 2.9e-3 to 3.1e-3. A second pass of the 289 rows
  (the first on a tower also prepares what its kernels need on first use, up to 1.0 s on
  Vulkan) took 142 ms on the 4070 and 312 ms on the 3060 with CUDA, 153 and 338 ms with Vulkan
  (1.08 times CUDA's on both), with the weights in VRAM; with them in RAM, uploaded for every
  image, 145 and 511 ms with CUDA, 218 and 840 ms with Vulkan (2026-12-22, one run each, load 2
  to 13). The BF16 projector on the same image: 2.43e-2 from the exact reference with CUDA and
  2.89e-2 with Vulkan, where the f16 operands carry it 2.44e-2 (allowed 7.41e-2), and Vulkan's
  rows 1.10e-2 from CUDA's; a second pass 139 and 309 ms with CUDA, 153 and 312 ms with Vulkan
  in VRAM, and in RAM (3.59 GiB uploaded for every image) 168 and 1174 ms with CUDA, 295 and
  1472 ms with Vulkan (load 5 to 8).
- `real_images` (ares-server): the UD-IQ2_XXS model with the Q4_K_M projector, its weights in
  RAM (267 MiB of VRAM, 1.55 GiB page-locked), on the 4070 with CUDA and with Vulkan, names the
  red circle and the blue square of the picture in English and in German. Vulkan's answers part
  from CUDA's after 22 to 36 characters, or not at all (near ties; in two runs of one binary its
  English answer was once CUDA's). Vulkan chose the cooperative matrices for the attention at
  load, 2.3 and 2.5 times as fast as the tiles on 2001 patches of 16 heads. The weights in VRAM
  (1.75 GiB) do not fit one card of 12 GiB beside the 30B: the load says that the devices hold
  no context then.
- The load and its memory (the server, the UD-IQ2_XXS model on the 4070, `--context 8192`,
  2026-12-22, load 2 to 3, A B A B): the load took 6.2 and 4.6 s without the projector, 8.0 and
  7.3 s with the Q4_K_M one in RAM (about 2.3 s more: its weights are read twice and 1.55 GiB is
  written to page-locked RAM); on Vulkan 8.4 s without and 7.8 s with (one run each). The unload
  took 0.2 to 0.4 s with and without. In the RAM home the tower holds 267 MiB of VRAM at 1024 rows
  (its two slots and the scratch) and 525 MiB at 4096. In the VRAM home the Q4_K_M tower takes
  1.75 GiB. The BF16 projector in RAM: a load of 9.5 s with CUDA and 8.1 s with Vulkan (one run
  each), 353 MiB of VRAM and 3.59 GiB of page-locked RAM; in VRAM about 3.8 GiB. `real_images`
  with the BF16 projector names the circle and the square in both languages on CUDA and on
  Vulkan.
- A thin strip at a small limit (`--image-max-tokens 256`, the server on the 4070 with CUDA): a
  16384 x 56 and a 56 x 16384 image become 256 rows each (the prompt 405 tokens, against 158 with
  a 64 x 64 image of 9 rows) and are answered; before the fix the first became 274 rows, its pass
  failed and the model was taken down.

## Pixtral's projector

`ares-model::nemochonk::vision` holds Mistral 5 Nano's image tower and adapter
(`clip.projector_type = pixtral`), each read strictly as Muse Glimmer's: an unknown `clip.*` key,
another projector type, a missing key, a merge other than 2 x 2, a tensor the pass does not read (a
bias, a second patch kernel) and a missing or misshapen tensor are refused by name. The graph is
llama.cpp's `mtmd` for this projector (`models/pixtral.cpp` and `build_vit` in `mtmd-graph.cpp` at
50283ac). `nemochonk::vision::projector` opens it through `vision::Projector` (`Kind::Pixtral`)
and the server opens it from `--mmproj`; the mixture pipeline runs its tower jobs through
`TowerAt`, as it runs the Qwen and Muse Glimmer towers.

**The description** (`config`, `weights`). The real file has 30 layers of 2048, 16 heads, a
SiLU-gated part of 6144, patches of 14, a 2 x 2 merge, a projection width of 3072, a longest image
side of 1540 pixels, rotation base 10000, epsilon 1e-5, and `clip.use_silu` true; the adapter's
hidden width 3072 is read from `mm.1.weight`. Its tensors are one patch kernel (F32), the
`[IMG_BREAK]` row, `v.pre_ln`, 30 blocks of RMS norm weights and BF16 q, k, v, out, gate, up and
down matrices without biases, `mm.input_norm`, the F32 `mm.patch_merger`, and the BF16 adapter
`mm.1` and `mm.2`. `v.pre_ln` and `v.post_ln` are optional and recorded in the description;
`mm.input_norm` is required. The made-up projector (`synthetic`) has two layers, rope base 10000
as llama.cpp's pixtral uses, and small sizes all different
from each other (`patch` 3, width 32, heads 4 of 8, 44 feed-forward, adapter 26, output 20,
longest side 36 and `vision.image_size` 48).

**The image** (`image`). The size rule is llama.cpp's longest-edge preprocessor at
`--image-max-tokens 3025` (55 x 55 merged cells; `mtmd-image.cpp:1083-1114`, `:192-233`,
`mtmd-model.cpp:496-529`): when a side is longer than the longest side, both are scaled by its
ratio and rounded to the nearest whole pixel, ties to even, at least one; both are then raised to
the next multiple of patch times merge (28). By itself llama.cpp caps an image at 2116 tokens
(`mtmd-model.h:297-300`), where 1540 x 1540 becomes 1288 x 1288; Ares keeps the maker's 3025 and
gives 1540 x 1540. The resize is
llama.cpp's OpenCV bicubic (`mtmd-image.cpp:37-93`): `a = -0.75`, four clamped taps in `f32`, no
clipping, then `/ 255`, followed by `(value - mean) / std`. The projector takes these pixels as
`f32` into the tower, as llama.cpp does, where the other two kinds resize to bytes: rounded
to bytes and cut to their range, a photo's rows were 0.146 from the exact ones and a text's 0.036
(relative root of the squared differences, the real file at 308 x 308), where llama.cpp's CPU
roundings carry them 0.050 and 0.058. Patches come in raster order, each
channel by channel and pixel row by column (`build_inp`); their 2D positions are `pos_w` = column
and `pos_h` = row, no offset (`mtmd-subcontext.cpp:2067-2079`). Every 2 x 2 cell is gathered into
one row of `4 * n_embd` channel-interleaved values (`c * 4 + s`, patches row by row) in cells'
order. The output has one `[IMG_BREAK]` row (`v.token_embd.img_break`) after every line but the
last (`pixtral.cpp:65-84`, `mtmd-model.cpp:5254-5265`); `[IMG_END]` is the text marker `mtmd`
writes once after the image (`mtmd.cpp:1239-1248`, `:2278-2279`), with no opening marker.

**On the device** (`device`, `DeviceTower<B: Gpu>`) the pass runs on CUDA and on Vulkan, in units
(the stem, the 30 blocks, the merger and adapter in parts no larger than a block) and in both homes
of `crate::vision::placed`, as the other towers:

| Piece | How |
| --- | --- |
| Products | the tile kernels' f16 path. The patch matrix (588 inputs) gets zero columns to the backend's step: 608 on CUDA, 640 on Vulkan. `mm.patch_merger`'s columns are permuted at load so that a merged row is the four patch rows side by side (device column `s * 2048 + c` is the file's `c * 4 + s`), as Muse Glimmer's `mm.0`. |
| Row kernels | the RMS norm without bias that writes the next product's f16 input (`rms_norm_f16`); `silu(gate) * up` written the same way (`gate_f16`); the rotation of query and key from three products without biases (`rotate_2d`: neighbouring pairs, the first half by the row, the second by the column times the odd factor, angles built by multiplying on in `f32`); `v.pre_ln`, `v.post_ln` and `mm.input_norm` in place on the residual (`Kernels::rms_norm_f32`); the residual (`Kernels::add_to_f32`); Muse Glimmer's `gather` for the merged rows and for the output rows, among which `place` has put the break row; Qwen's tanh GELU with a bias of zeros. |
| Attention | Qwen's kernel in a variant for heads of 128 values, once over the image. CUDA: 69632 bytes of shared memory a block, and 65536, all a Turing card has, without the gap between the rows there (a load that needs more than the card has is refused); Vulkan: 16128 on tiles, whose chunks have 14 keys there instead of 16 to stay within the 16 KiB every device has, and 32000 on cooperative matrices, chosen at load by timing as for Qwen's. |

The exact inputs, outputs, padding and rounding of the kernels are in `crates/gpu/src/tower.rs`. The
kernel tests of both backends hold the three row kernels to the host's twins in
`ares_testing::tower`, which `nemochonk_vision` holds to the reference's stages. The load refuses by
name a weight with no tile kernel or beyond f16's range, a matrix whose padded inputs meet unpadded
rows, and an output width that is not a multiple of 4.

**The projector by name.** The hub table's `Named::mmproj` holds Mistral 5 Nano's projector:
`mmproj-BF16.gguf` of `unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF` at revision
`230bd63684ec5070de38c6feecec8ce2767de429` (3,375,479,264 bytes, checked by its
sha256). `--mmproj mistral-5-nano` resolves through `names::named_mmproj`; `load::fetch` fetches
the file into the models directory with its sha256 checked, and `names::resolve` replaces
`--mmproj` with its path on the disk. A file or name whose model the table has no projector for
is refused by name.

**The reference** (`reference`). Values are `f32`, sums accumulate in `f64` and round once, in an
order fixed by the data, so rows are the same on any number of threads; the rotation's angles are
built in `f32` as ggml builds them. The pass is the patch kernel; optional `v.pre_ln` RMS norm;
each block's RMS norm, query, key, value, 2D rotation of adjacent pairs (the first half of the
pairs turns by row, the second by column, interleaved frequencies), full attention over all
patches, output matrix, residual, RMS norm, `silu(gate) * up`, down matrix and residual; optional
`v.post_ln` RMS norm and the required `mm.input_norm` RMS norm; the merge; `mm.patch_merger`; `mm.1`, the tanh GELU and
`mm.2`; then the `[IMG_BREAK]` rows. Every stage can be tapped (`Stage`). The rows include the
break rows: `nx * ny + ny - 1` rows of `n_out` values. `Arithmetic::ForkCpu` adds llama.cpp's
CPU roundings (`ares-side/reference-emulation.patch` of the review): the patch rows and kernel to
f16, the inputs of BF16 matrices to bf16, queries, keys and values to f16 before attention, and the
adapter GELU through f16.

**How kernels are judged.** A kernel is held to the exact reference by the picture's mean row RMS
over its rows, not row by row: from layer 19 a few tokens reach norms of 1e5 and amplify any
rounding, so single rows can be far while the picture's mean stays small (llama.cpp's CPU path
differs from the exact reference by 2.7e-2 mean on 300 x 170 with a worst row of 0.83, and by
2.8e-2 mean with 1.40 on 616 x 420). In `Arithmetic::ForkCpu` the made-up projector's rows agree
with llama.cpp's to 4.0e-4-7.5e-4 mean row RMS (Exact: 1.6e-3-2e-3).

**Checked.**

- `nemochonk_vision` (host): every refusal by name, the size table worked from llama.cpp's rule
  by hand, the OpenCV bicubic values and normalisation, the raster patches and their positions,
  the gather order, the row breaks and `[IMG_END]`, every stage's size and order, the one-line
  property before attention, the attention stage against a plain loop computation, golden
  values of the made-up projector held to 1e-6 (taken from the reference after that stage check),
  and the made-up projector's rows in `Arithmetic::ForkCpu` against llama.cpp's rows for three
  small pictures (`tests/golden/nemochonk-vision-llama.txt`, mean row relative RMS at most 1e-3).
- `nemochonk_vision_real`: the real `mmproj-BF16.gguf` header's every size and tensor shape,
  skipped unless `ARES_TEST_MISTRAL5_MMPROJ` names the file.
- `nemochonk_vision` (host) also holds the plan's units and scratch, both homes' placed parts,
  the projector's rows and `--image-max-tokens` bounds, and the CPU twins held to the reference's
  stages; `chat.rs` and `ares-runtime` test the Pixtral prompt markers, break rows, sequential
  positions and cache cell names; `ares-hub` tests the table's projector file, and `ares-server`
  tests opening a synthetic Pixtral projector and fetching it by name.
- `nemochonk_images` (GPU, `ARES_TEST_CUDA=1`): the made-up mixture model on one device reads an
  image's rows from the projector's CPU reference through the splice; the answer with the image
  rows differs from the placeholder tokens' answer, a second request with the same image gives
  the same answer from the image store, and the tower is called once.
- `nemochonk_vision_device` on the RTX 4070 and the RTX 3060, with CUDA and with Vulkan, in both
  homes (the same rows bit for bit) and in ranges of units (the rows of a whole pass). The real
  projector on an image of 280 x 224 pixels (87 rows) is 7.7e-3 from the exact reference with CUDA
  and 6.1e-3 with Vulkan, where the reference with the device's f16 operands
  (`Arithmetic::HalfOperands`) is 6.9e-3 from it (allowed: three times that and 1e-3), and Vulkan's
  rows are 3.4e-3 from CUDA's; after the first two blocks the residual is within 5.7e-4. Made-up
  projectors (28 x 28 to 672 x 700 pixels, the largest in two groups of patches): 5.8e-4 to 8.7e-4,
  allowed 2.6e-3 to 3.6e-3.
- `real_images` (ares-server) and the times: [the experiments](../experiments/mistral-5-nano.md#images).

Compared with llama.cpp 50283ac0 on the CPU (only the projector file, no language model) by the
independent review:

| Picture | Size (both) | Pixels | Rows, order, breaks | Row rel. RMS mean / median / worst |
| --- | --- | --- | --- | --- |
| 56x56 | 56x56 | identical | 5, break exact | 3.4e-3 / - / 5.6e-3 |
| 300x170 | 308x196 | identical | 83 = 11x7+6, exact | 2.7e-2 / 7.5e-3 / 0.83 (row 41) |
| 616x420 | 616x420 | identical | 344, exact | 2.8e-2 / 1.0e-2 / 1.40 (row 267) |
| made-up, base 10000 (12x12, 40x20, 13x7) | same | identical | 5/20/7, exact | 1.6-2e-3 / - / 3.7e-3 |
| 8 more (2000x700, 3000x2000, 1x1000, 4000x10 ...) | same | identical | not run | pixels only |

Sizes, 33 pictures: 23 equal, 10 differ at llama.cpp's default (its 2116-token cap; Ares uses
3025). `Arithmetic::ForkCpu` emulates llama.cpp's CPU roundings; on 300 x 170 it gives mean row
RMS 1.28e-2 (worst row 19 at 0.176).

## Images in a prompt

An image goes from a request to the rows of a step through five places, each with one job.

**1. The routes** (`ares-server`, `images.rs`) decode the image file, in a process of its own
(`reader.rs`).

| Route | Part |
| --- | --- |
| Chat | an `image_url` part: a `data:image/...;base64,` URL, or base64 alone, as llama-server takes it |
| Messages | an Anthropic `image` block (base64), in a user turn or a tool result |
| Responses | `input_image` (a data URL) |

- JPEG, PNG, GIF (first frame), WebP and BMP become 8-bit RGB, alpha dropped and no EXIF
  orientation applied, as llama.cpp's `stb_image` does. At most 16384 pixels a side and 64
  megapixels, read from the header before anything is decoded. A request takes at most 64
  images and 256 MiB of decoded RGB pixels together, including the decoder's own pixels and the
  RGB copy while it is converted; an image past the budget is refused by name.
- A remote URL is refused with a 400 that says to send the image itself; fetching is not to be
  built.
- The Messages and Responses routes turn their images into chat parts, so one parser reads all.
  A message with images is joined as llama-server joins it (a line break between two text parts,
  none next to an image), and each image is kept at its byte in the text (`ares_api::Image`).

**2. The model** (`ares-model::chat`, `qwen3vl::Projector`) writes the prompt as `mtmd` does.

- A mark stands for each image while the chat template renders: `<__media_`, a private-use character
  and the image's number, `__>`, the form of llama-server's media marker, by which a template may
  look for images in a text (`chat::image_mark`). The one in Mistral 5 Nano's GGUF does: the one
  picture of a user's turn that comes last goes to the turn's front, and no blank line comes before
  a picture. The number says which image a mark is, since that template also writes the results of
  tools in the order of their calls. The text is cut at the marks and each piece is tokenized with
  its special tokens. An image becomes its projector's
  markers: Qwen's `<|vision_start|>`, one `<|image_pad|>` per row, `<|vision_end|>`; Pixtral's
  `[IMG]` for each merged cell of a line, `[IMG_BREAK]` between two lines (`nx * ny + ny - 1` rows
  in all, break rows included) and `[IMG_END]` as a token after it, with no opening marker
  (`vision::PIXTRAL_MARKERS`).
- The rows of all images are counted by the size rule before one is prepared, against the most tokens
  the engine holds of a request (the context, `--max-request-context` and the page pool).
- The projector resizes it by the size rule (`--image-max-tokens`, 8 to 4096 rows, 4096 by
  default; 3025 merged cells for Pixtral's, up to 3079 rows with its break rows) and names it: the
  SHA-256 of the projector file's identity, the resized size and the resized pixels; for Pixtral's, of
  the picture as it came with its size, and the resized size. Pixtral's `f32` pixels
  would be four times the bytes of a picture it hardly enlarges (27 MiB instead of 6.7 for 1540 x
  1540), in memory `--ram` does not count, so the picture stays as it came, shared with the request, and
  the first unit of its tower job resizes it, over at most eight threads; one that shrinks to less
  than its own bytes is kept resized (`ares_runtime::Pixels`).
- Counting a prompt (`count_tokens`, `/tokenize`) takes the rows from the size rule without
  resizing, break rows included.
- Conversation boundaries ([sequence-state.md](sequence-state.md#where-the-parts-of-a-conversation-end))
  are found on a rendering with one pad per image and moved behind the rows. The marks of a message's
  start and end lie inside those of its images too, so that a template that asks how a text starts or
  ends still finds the picture; the message starts at the first and ends at the last of them.

**3. The conductor** (`ares-runtime`, "Images" in its module documentation) keeps each request's
images (`ImageSpan`, `Spans`) and its cells' names.

- A request with an image of more rows than the tower takes (`Vision::max_rows`) is refused when
  it comes in: the scratch holds no more, and a pass that fails ends every request of the engine.

- The tower is a job of the device that holds it (`Executor::tower`, `DeviceModel::tower`), run
  between steps as prompt work. A piece of prompt starts with as many units of the pass (stem, 27
  blocks, merger parts) as fit a piece's time while sequences generate, by what the units took
  before, and with the rest of the pass when none does. Its time is charged to the share as a
  piece's.
- A prompt is read up to the first image whose rows are not in the store (`ImageStore`: by name,
  least recently used first, `RuntimeConfig::image_rows`, 256 MiB of ordinary memory).
- A step takes at most as many image rows as the image stage holds (page-locked,
  `min(max_rows, 1024)` rows of the model's width, inside `--ram`).
- The record says which rows take staged rows (its image runs), and every row carries its rotary
  position: `(p, p, p)` for text, `(p, p + j / nx, p + j % nx)` for row `j` of an image at `p`;
  the text after an image continues `max(nx, ny)` on (the row's cell stays in the record's row
  extras). An image whose projector gives its rows one position each
  (`ImagePositions::Sequential`, Muse Glimmer's and Pixtral's) has `(p + j, p + j, p + j)`, and
  the text after it continues at `p` plus its rows (`p + nx ny`, or `p + nx ny + ny - 1` with
  Pixtral's break rows). A Pixtral image's maximum rows are `max_cells + min(n_side, max_cells) -
  1` (3079 at 3025 cells), the bound of the scratch and of `Vision::max_rows`.

**4. The part that embeds** (`blocks::rows::splice`) copies the staged rows over the rows it
gathered, before the first layer reads them: on one device, the first device of a layer split,
the embedding device of a tensor split (`qwen35`, a dense Qwen4), and Flash-Next's embedding
part, also for each
micro-batch of a prompt read layer by layer ([flash-next-prompts.md](flash-next-prompts.md),
"Long prompts layer by layer"). Records a part builds itself (a split's groups, Flash-Next's step
record, a pass's micro-batches) carry the rows' rotary positions. Flash-Next's n-gram embedding
hashes an image cell's pad token, which is `ple.image_token_id` (the model refuses a projector
when the two differ). A dense Qwen4 (#321, the dense pipeline) splices into the row it then puts
into every stream (`Part::enqueue_input`), as its tokens' rows are. For `nemochonk` the mixture's
splice runs before `stream_write`, which writes every row into its three streams before block 0,
as llama.cpp's `build_trunk` repeats the embedding there; the block's early router reads those
streams, so it reads the picture's rows, not the pad tokens' embedding.

**5. The prefix cache** names an image's cells by image and row (`cell_name`: top bit set, 63
bits mixed from the image's name and the row), in the 64-bit names the chain hashes, tails, the
RAM level and the SSD store take; a text cell's name is its token. Pixtral's break rows are rows
of the image and have cell names of their own. A conversation that sends its
image again every turn resumes from the cache. A replay of cached image cells takes their rows
from the image store, or runs the tower again when the store let them go. The image store is not
kept on SSD, so a conversation resumed after a restart runs the tower once for each image whose
cells are replayed.

## Where the tower runs

On one device, chosen by the server from what the devices report:

| Weights | Device |
| --- | --- |
| in RAM (`--mmproj-weights ram`, default) | the fastest link to the host (`current_link_speed` times `current_link_width` from sysfs), then the most multiprocessors |
| in VRAM | the most multiprocessors first |

Which device computes a block faster is not measured at load. The tower's VRAM
(`Projector::vram_bytes`: the two slots or all the weights, plus the largest image's scratch,
337 MiB at 4096 rows) is taken off that device before anything is planned there, so the context
or the expert slots give it up, and the part reserves it in its ledger at load. A dense model that
goes on one device alone takes the tower there: with the weights in VRAM a device holds the model
alone only with the tower beside it, else the model is split (#481). The scratch's
last region also takes the image's rows at the end of the pass, which are read back to the host
from there.

## The drafters

The MTP block writes its keys and runs its chain links at the rotary positions of the step's rows,
as the model's attention does (`blocks::mtp::Driver::set_rotary`), but reads an image cell as the
pad token's embedding, where llama.cpp hands the draft context the image's rows. The DFlash
drafter takes the cells as positions. Only the acceptance of drafts after an image can suffer: what
is accepted is the main model's pick. On Mistral 5 Nano it did not in
[two loads](../experiments/mistral-5-nano.md#images). The block follows a step's rows at the start of
the next step, when the runtime's image stage holds other rows, so the pictures' rows would need a
buffer that lives a step longer; the test of it in `nemochonk_mtp` is ignored until then.
