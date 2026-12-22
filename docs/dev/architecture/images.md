# The image tower

`ares-model::qwen3vl` holds the projector both language models read images through
(`clip.projector_type = qwen3vl_merger`; one file per model, the same shape with other weights
and another output width). It sits beside `qwen35` and `qwen4exp` with the same parts:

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
   then scaled into the limits of 8 and 4096 rows by default.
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

## Images in a prompt

An image goes from a request to the rows of a step through five places, each with one job.

**1. The routes** (`ares-server`, `images.rs`) decode the image file.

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

- A private-use character stands for each image while the chat template renders; the text is cut
  there and each piece is tokenized with its special tokens. An image becomes `<|vision_start|>`,
  one `<|image_pad|>` per row, `<|vision_end|>`.
- The projector resizes it by the size rule (`--image-max-tokens`, 8 to 4096 rows, 4096 by
  default) and names it: the SHA-256 of the projector file's identity, the resized size and the
  pixels.
- Counting a prompt (`count_tokens`, `/tokenize`) takes the rows from the size rule without
  resizing.
- Conversation boundaries ([sequence-state.md](sequence-state.md#where-the-parts-of-a-conversation-end))
  are found on a rendering with one pad per image and moved behind the rows.

**3. The conductor** (`ares-runtime`, "Images" in its module documentation) keeps each request's
images (`ImageSpan`, `Spans`) and its cells' names.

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
  (`ImagePositions::Sequential`, Muse Glimmer's) has `(p + j, p + j, p + j)`, and the text after
  it continues at `p + nx ny`.

**4. The part that embeds** (`blocks::rows::splice`) copies the staged rows over the rows it
gathered, before the first layer reads them: on one device, the first device of a layer split,
the embedding device of a tensor split (`qwen35`, a dense Qwen4), and Flash-Next's embedding
part, also for each
micro-batch of a prompt read layer by layer ([flash-next-prompts.md](flash-next-prompts.md),
"Long prompts layer by layer"). Records a part builds itself (a split's groups, Flash-Next's step
record, a pass's micro-batches) carry the rows' rotary positions. Flash-Next's n-gram embedding
hashes an image cell's pad token, which is `ple.image_token_id` (the model refuses a projector
when the two differ). A dense Qwen4 (#321, the dense pipeline) splices into the row it then puts
into every stream (`Part::enqueue_input`), as its tokens' rows are.

**5. The prefix cache** names an image's cells by image and row (`cell_name`: top bit set, 63
bits mixed from the image's name and the row), in the 64-bit names the chain hashes, tails, the
RAM level and the SSD store take; a text cell's name is its token. A conversation that sends its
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
or the expert slots give it up, and the part reserves it in its ledger at load. The scratch's
last region also takes the image's rows at the end of the pass, which are read back to the host
from there.

## The drafters

The MTP block writes its keys and runs its chain links at the rotary positions of the step's rows,
as the model's attention does (`blocks::mtp::Driver::set_rotary`), but reads an image cell as the
pad token's embedding, where llama.cpp hands the draft context the image's rows. The DFlash
drafter takes the cells as positions. Only the acceptance of drafts after an image can suffer:
what is accepted is the main model's pick.
