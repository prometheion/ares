# q4capture: what llama.cpp computes for `qwen4exp` and `nemochonk`, layer by layer

`q4capture.cpp` links the shared libraries of a llama.cpp build (read only, nothing
is written there), runs a token sequence on the CPU and writes named nodes of the
graph: the two reads of every layer, the output of the recurrent or attention part,
the output of the experts, the residual after the layer, the routed experts with
their weights, the block scores and the blocks the indexer keeps, the final read and
the logits. `q4compare` (an example of `ares-model`) runs the Rust reference on the
same file and tokens and prints the distance per layer. This directory is not a
workspace member. Everything below is CPU only: `CUDA_VISIBLE_DEVICES=""`,
`-ngl 0 -dev none`.

The model is the made-up one of `ares_model::qwen4exp::synthetic` (section 8.3 of
`docs/dev/studies/qwen4exp-architecture.md`): 8 layers (two attention), 3 streams of
32, 12 experts of which a token uses 3, 6 value heads on 2 key heads, 4 query heads
on 2 key/value heads, an indexer budget of 8 cells in blocks of 4, an n-gram layer
with a table of 424 rows. The fork loads it as it is.

`L` is a llama.cpp tree that is only read: a fresh clone, built on the CPU as
below (skip the clone and the build when `LLAMA_CPP_DIR` names one already built).
The numbers below were taken with the owner's fork
(https://github.com/Piggidragon/llama.cpp) at `f8f346786`; check that out to
repeat them, or take upstream (https://github.com/ggml-org/llama.cpp).

```sh
L=${LLAMA_CPP_DIR:-/var/tmp/llama.cpp}
git clone https://github.com/ggml-org/llama.cpp $L
cmake -S $L -B $L/build -DGGML_CUDA=OFF
cmake --build $L/build -j 6 --target llama llama-common
```

```sh
W=/var/tmp/ares-q4capture
T=$(git rev-parse --show-toplevel)/crates/model/tools/q4capture
mkdir -p $W/build $W/synth
```

## 1. The model and its tokens

```sh
cargo run --release -p ares-model --example q4synth -- $W/synth f32 1 48
cargo run --release -p ares-model --example q4synth -- $W/synth shipped 1 48
```

`f32` writes every tensor as `f32`; `shipped` uses the unquantized types of the real
file where it has them (BF16 for the mixers, the indexer projections, `ssm_alpha`,
`ssm_beta`, `ple_key`, `ple_value`; F16 for `ple_conv1d`). The arguments after it
are the seed and the number of tokens (`prompt.tokens`).

## 2. The capture program

```sh
g++ -std=c++17 -O1 -o $W/build/q4capture $T/q4capture.cpp \
  -I$L/include -I$L/common -I$L/ggml/include -I$L/vendor \
  -L$L/build/bin -lllama-common -lllama -lggml -lggml-base -lpthread -Wl,-rpath,$L/build/bin
```

The header comment of `q4capture.cpp` lists the environment (`CAP_TOKENS`,
`CAP_OUT`, `CAP_CHUNK`, `CAP_NODES`, `CAP_LIST`), the nodes and the files.

## 3. Runs

```sh
run() {  # run NAME FILE [VAR=value...]
  name=$1 file=$2; shift 2; mkdir -p $W/$name
  env CAP_OUT=$W/$name CAP_TOKENS=$W/synth/prompt.tokens CUDA_VISIBLE_DEVICES="" "$@" \
    nice -n 10 $W/build/q4capture -m $W/synth/$file -ngl 0 -dev none -t 4 -c 1024 \
    -b 512 -ub 512 -fa off -ctk f32 -ctv f32 > $W/$name.log 2>&1
}
run f32-all     synthetic-f32.gguf                  # the sequence in one decode call
run f32-one     synthetic-f32.gguf CAP_CHUNK=1      # token by token
run f32-five    synthetic-f32.gguf CAP_CHUNK=5      # calls of five tokens
run shipped-all synthetic-shipped.gguf
```

`-fa off -ctk f32 -ctv f32` keeps K, V and the indexer keys in `f32`; with `f32`
weights llama.cpp then rounds nothing on the way.

## 4. Comparison

```sh
cargo run --release -p ares-model --example q4compare -- $W/synth/synthetic-f32.gguf $W/f32-all
```

The reference runs with the fork's selection rule (the best `top_k / B` whole
blocks and the tail). A third argument `budget` switches it to Strata's cell budget,
which shows what difference 1 of the specification does.

## 5. What was measured (2026-11-10, fork `prod/native` at `f8f346786`)

All-`f32` model, seed 1, 48 tokens; a row is compared by the RMS of the difference
over the RMS of the reference's row. 37 of the 48 rows are past the dense limit of
11 cells and select.

| Run | Residual after layer 0 / 3 / 7, worst row | Logits, worst row | Routed experts | Blocks kept | Greedy pick |
| --- | --- | --- | --- | --- | --- |
| one call | 5.1e-7 / 2.3e-6 / 1.3e-5 | 1.4e-5 | the same set in every layer and row | the same in both attention layers, all 37 rows | 48 of 48 |
| token by token | 8.0e-6 at worst | 9.3e-6 | the same | the same | 48 of 48 |
| calls of five | 1.3e-5 at worst | 1.4e-5 | the same | the same | 48 of 48 |
| seed 2, 200 tokens, one call | 1.4e-5 at worst | 1.4e-5 | the same | the same, 189 rows | 200 of 200 |
| seed 3, 120 tokens, calls of seven | 1.5e-5 at worst | 1.6e-5 | the same | the same, 109 rows | 120 of 120 |

Per layer the two reads, the output of the recurrent or attention part and the
output of the experts agree in the same range (1e-7 in layer 0 to a few 1e-5 in
layer 7; the median row stays below 6e-6). Block scores agree to 4e-4 of their
value (3e-3 for the smallest scores of the longer runs) after the fork's factor
`1 / sqrt(ID)` is removed. This is rounding: the reference sums in `f64`,
llama.cpp in `f32`.

With the reference on Strata's rule (`budget`) the two differ from the first
attention layer on, in exactly the rows whose tail has fewer than three cells (the
rows where the cell budget takes part of one more block), by up to 0.87 of the
attention output in a row: with a budget of 8 cells the three extra cells are a
quarter of what a row reads. In the real model they are 3 of 2051.

With the `shipped` types the fork is 1e-3 away in layer 0 already and ends with
other experts in some rows and 45 of 48 equal picks. The cause is llama.cpp's CPU
backend, not the architecture: its matrix product converts the activations to the
dot-product type of the weights, which for BF16 weights is BF16 (8 bits of
mantissa) and for F16 weights F16. A temporary patch of the reference that rounded
the activations the same way brought layers 0 and 1 back to 1e-7 .. 3e-6 (later
layers still drift, at 1e-4, which was not chased). The patch is not kept: the
reference does not imitate another implementation's rounding.

## 6. The dense Qwen4 (2026-12-07)

The dense Qwen4 (Qwen4-27B, `docs/dev/studies/qwen4-dense.md`) is the same GGUF architecture
with `feed_forward_length` and `blk.N.ffn_{gate,up,down}` in place of the experts. llama.cpp
reads it since #33626 (upstream, merged 2026-12-03); build `q4capture` against such a build as
in section 2 and name it in `ARES_TEST_Q4CAPTURE`: `tests/qwen4_dense.rs` then writes the made-up
dense model (`Shape::small_dense`, with and without its n-gram layer, with its MTP block after
the layers as the converter lays it out), runs `q4capture` on it as in section 3 and compares
every row's logits with the reference. `q4synth OUT dense-f32` writes the same file for a run
by hand as in sections 3 and 4; `q4compare` then compares every layer, the selection and the
logits, and leaves out the routing, which a dense layer does not have. The numbers of that
test's fixed rows were taken with upstream llama.cpp at the merge of #33626, commit
`74e7f44650e2` (https://github.com/ggml-org/llama.cpp, 2026-12-03), CPU build; check that out to
repeat them.

## 7. NemoChonk (Mistral 5 Nano, 2026-12-24)

llama.cpp has the architecture upstream. The numbers here were taken with commit `50283ac0`
(https://github.com/ggml-org/llama.cpp), CPU build as above. The made-up model is
`ares_model::nemochonk::synthetic` ("The tiny model" in `docs/dev/studies/mistral-5-nano.md`):
seven layers of every kind and the MTP block, about 8 million values. The example `nemochonk`
writes it, compares and prints the fixture of `tests/nemochonk.rs`.

```sh
cargo run -p ares-model --example nemochonk -- write $W/nemo f32 1 48
run() {  # run NAME FILE [VAR=value...]
  name=$1 file=$2; shift 2; mkdir -p $W/$name
  env CAP_OUT=$W/$name CUDA_VISIBLE_DEVICES="" "$@" nice -n 19 $W/build/q4capture -m $file \
    -ngl 0 -dev none -t 4 -c 512 -b 256 -ub 256 -fa off -ctk f32 -ctv f32 $EXTRA \
    > $W/$name.log 2>&1
}
run nemo-all $W/nemo/nemochonk-f32.gguf CAP_TOKENS=$W/nemo/prompt.tokens \
    CAP_DRAFT=3 CAP_NODES=l_out-,new_state-
cargo run -p ares-model --example nemochonk -- compare $W/nemo/nemochonk-f32.gguf $W/nemo-all
cargo run -p ares-model --example nemochonk -- fixture $W/nemo-all
```

The fixture of the published types (`tests/golden/nemochonk-tiny-shipped.txt`) is made the same way
from `write $W/nemo shipped 1 48`, with `fixture $W/nemo-shipped 2` at the end.

`CAP_CHUNK=1` feeds the tokens one by one, `CAP_DRAFT=3` runs the MTP block over the sequence
and then a chain of three links. A row is compared by the RMS of the difference over the RMS of
the reference's row:

| Run | Residual, worst row of any layer | Matrices of the state | Logits, worst row | MTP block, worst row | Experts, cells | Picks |
| --- | --- | --- | --- | --- | --- | --- |
| f32, one call | 2.6e-6 | 2.5e-6 | 2.8e-6 | 2.7e-6 | the same | 48 of 48, links 3 of 3 |
| f32, token by token | 2.4e-6 | 2.1e-6 | 2.5e-6 | 2.9e-6 | the same | 48 of 48, 3 of 3 |
| f32, calls of five | 2.6e-6 | 2.5e-6 | 2.8e-6 | 2.7e-6 | the same | 48 of 48, 3 of 3 |
| f32, seed 2, 200 tokens | 2.8e-6 | 2.4e-6 | 2.9e-6 | 4.2e-6 | the same | 200 of 200, 3 of 3 |

The largest difference of a logit is 4e-5, of a score of the indexer 1.4e-5.

**Epsilons.** The tiny model has one faint place for each (`Shape::faint`, and the embeddings, which
have the published file's scale). A wrong epsilon in the reads of the streams, the queries or the keys
of the delta product, either norm of the indexer, the norm of the routed experts or the norms of the MTP
block moves a logit by 0.005 to 5, where llama.cpp and the reference are 4e-5 apart.

**The order of equal scores is open.** A cell that no head of the indexer likes scores exactly 0.
Where the limit of the budget lies among such cells, llama.cpp keeps others than the reference (the
lower cells). That was one row of 48 while the tiny model had four indexer heads, and everything
behind it differed. It has eight now, and a test checks that no row of the fixture has such a limit.

**Quantized types.** llama.cpp rounds the input of every quantized matrix to int8 codes with an
`f16` scale per 32 values. The reference does not. `compare ... rounded` makes it round the same way,
and gives every layer llama.cpp's own input ("on their input"), so that nothing adds up over the
layers. For the tiny model in the published types (`write $W/nemo shipped 1 48`: Q8_0, the experts in
MXFP4) the median row of every layer is then 1e-7 apart. In the other rows a value lies on the edge
between two codes and falls on the other side; that costs 1e-4 to 8e-3 in its layer. Rows 0 and 1 have
no such value in any layer: they are 1.2e-7 apart at the end, and are the fixture of these types.

**The published file** (50 GB) is read with `CAP_TEXT`, a text the model's vocabulary cuts, and
`CAP_BLOCK`, the file of the MTP block alone, with `EXTRA=--no-repack`. llama.cpp reads a whole file
ahead when it maps it. On a machine with less memory than that, preload a library whose `mmap` drops
`MAP_POPULATE` and whose `posix_madvise`, `posix_fadvise` and `madvise` ignore the advice to read
ahead: then only what the tokens use is read. The dumps of three texts are the fixture of
`tests/nemochonk_real.rs`; its distances, the reference exact, UD-Q4_K_XL, by the three largest logits
of each row:

| Text | Tokens | The model: picks, mean, largest | The MTP block: picks, mean, largest |
| --- | ---: | --- | --- |
| English | 14 | 14 of 14, 0.070, 0.30 | 16 of 16, 0.134, 0.51 |
| German | 13 | 12 of 13, 0.062, 0.37 | 14 of 15, 0.131, 0.46 |
| code | 33 | 33 of 33, 0.060, 0.26 | 35 of 35, 0.209, 1.83 |

Free running, the reference does not come nearer when it rounds as well: one other code in an early
layer is enough to make later layers pick other experts at near ties. So the layers were compared one
by one, on llama.cpp's own input, for the 33 tokens of the code text (`CAP_NODES=l_out-`):

- 33 of the 40 layers are 6e-9 to 2e-7 apart in the median row. Every kind of layer is among them.
- Layer 0 is 2.3e-3 apart. Its input is Q8_0 embeddings times a few factors, so 0.3 % of its values
  lie on an edge, 150 times what chance gives, and the last bit of a float decides them. Given
  llama.cpp's own bits as the mixer's input, a separate transcription in numpy is 2e-7 apart.
- Layers 7, 17, 19, 22, 32 and 36 are 4e-4 to 1.5e-3 apart in the median row. In 7, 22 and 32 a
  single code of the 101 376 in the mixer's input fell on the other side, in row 0 or 3, and attention
  hands that row's key and value to every row behind it. Each stage of these layers, given
  llama.cpp's result of the stage before, is 1e-7 apart: queries, keys and values, softmax, shared
  expert, router, routed experts and their sum. 17, 19 and 36 were not taken apart.

## 8. What this does not check of `qwen4exp`

- Strata's selection rule (the cell budget), which the fork does not have, and the
  order of equal scores, which the fork leaves open: both are pinned by the unit
  tests of `pieces::select_cells` and `pieces::route` only.
- Quantized weights: on the CPU the fork rounds activations to 8 bits for them, so
  only the unquantized model is compared. The decoders are checked against ggml in
  `ares-quant`.
- Images, and the MTP block (the fork cannot read Strata's MTP file).
- The fork's own generator, `test-llama-archs -a qwen4exp -o DIR`: the prebuilt
  binary in `build/bin` is older than the libraries (2026-10-20 against 2026-11-03)
  and fails with "key not found in model: qwen4exp.ssm.group_count". It was not
  rebuilt; the made-up model above replaces it and has a small `top_k`, more experts
  than a token uses and several value heads per key head, which the fork's own
  model has not.
