# deepseek41-reference: the llama.cpp side of DeepSeek-V4.1-Flash's reference

`crates/model/src/deepseek41/reference` is held to llama.cpp's CPU path on the
made-up model (`ares_model::deepseek41::synthetic`, `Shape::tiny`). This
directory holds the llama.cpp patch and the four programs that made the golden
files or checked the made-up files in llama.cpp. It is not a Cargo workspace
member.

`L` is a llama.cpp tree at commit
`2ce91a907516f72be176f3bd9eb39a578b033060`
(https://github.com/ggml-org/llama.cpp, MIT). Apply
`llama-hc-general.patch` to it: the patch generalizes the hyper-connection
count in `src/models/deepseek4.cpp`, `ggml/src/ggml.c` and
`ggml/src/ggml-cpu/ops.cpp` from four to any positive count, so the nine-stream
made-up model runs. A CPU build is enough.

```sh
L=${LLAMA_CPP_DIR:-/var/tmp/llama.cpp}
git clone https://github.com/ggml-org/llama.cpp $L
git -C $L checkout 2ce91a907516f72be176f3bd9eb39a578b033060
git -C $L apply "$(git rev-parse --show-toplevel)/tools/deepseek41-reference/llama-hc-general.patch"
cmake -S $L -B $L/build-deepseek41 -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=OFF \
  -DGGML_NATIVE=ON -DGGML_OPENMP=ON -DLLAMA_BUILD_TESTS=OFF \
  -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF \
  -DLLAMA_BUILD_TOOLS=OFF -DBUILD_SHARED_LIBS=OFF
cmake --build $L/build-deepseek41 --target llama -j 16

T=$(git rev-parse --show-toplevel)/tools/deepseek41-reference
W=/var/tmp/ares-ds41-reference
mkdir -p $W

g++ -O2 -std=c++17 -o $W/engram_hash_golden $T/engram_hash_golden.cpp
g++ -O2 -std=c++17 -fopenmp -I $L/include -I $L/ggml/include -o $W/llama-logits \
  $T/llama-logits.cpp $L/build-deepseek41/src/libllama.a \
  $L/build-deepseek41/ggml/src/libggml.a \
  $L/build-deepseek41/ggml/src/libggml-cpu.a \
  $L/build-deepseek41/ggml/src/libggml-base.a -lpthread -ldl -lm
g++ -O2 -std=c++17 -fopenmp -I $L/include -I $L/ggml/include -o $W/load-ds41 \
  $T/load-ds41.cpp $L/build-deepseek41/src/libllama.a \
  $L/build-deepseek41/ggml/src/libggml.a \
  $L/build-deepseek41/ggml/src/libggml-cpu.a \
  $L/build-deepseek41/ggml/src/libggml-base.a -lpthread -ldl -lm
g++ -O2 -std=c++17 -fopenmp -I $L/include -I $L/ggml/include -o $W/dspark-run \
  $T/dspark-run.cpp $L/build-deepseek41/src/libllama.a \
  $L/build-deepseek41/ggml/src/libggml.a \
  $L/build-deepseek41/ggml/src/libggml-cpu.a \
  $L/build-deepseek41/ggml/src/libggml-base.a -lpthread -ldl -lm
```

| Program | What it does | Golden file it makes |
| --- | --- | --- |
| `engram_hash_golden.cpp` | llama.cpp's `engram_hash` loop on the made-up shape's constants and a fixed list of cases | `crates/model/tests/golden/deepseek41-engram.txt` |
| `llama-logits.cpp` | runs the made-up model through llama.cpp on given token ids and prints `tokens` and the logits of every row | `crates/model/tests/golden/deepseek41-tiny-logits.txt` |
| `load-ds41.cpp` | loads a made-up model file and prints its layer, width and vocabulary counts | none |
| `dspark-run.cpp` | runs a made-up main model and DSpark drafter through llama.cpp's CPU path on a list of windows and prints the taps, tokens, confidences and logits | `crates/model/tests/golden/deepseek41-dspark.txt` |

The Engram golden file (the program prints its comment header first, so the
command writes the whole file):

```sh
$W/engram_hash_golden > crates/model/tests/golden/deepseek41-engram.txt
```

The logits golden file is made per case from the token lists written in its
head. The model files are written by
`crates/model/tests/deepseek41_llama.rs` into `CARGO_TARGET_TMPDIR` on every
run (`deepseek41-llama-with-engram.gguf` and
`deepseek41-llama-without-engram.gguf`); run the test once, then:

```sh
$W/llama-logits "$CARGO_TARGET_TMPDIR/deepseek41-llama-with-engram.gguf" <tokens...>
```

`long948` is 948 copies of token 0; the other cases' token ids are lines
`tokens ...` in `crates/model/tests/golden/deepseek41-tiny-logits.txt`. The
golden file records the exact command and llama.cpp build in its head.

The DSpark golden file is made per case from the files
`crates/model/tests/deepseek41_dspark.rs` writes into `CARGO_TARGET_TMPDIR`
(`deepseek41-dspark-<variant>-main.gguf`, `...-drafter.gguf` and
`...-scenario.txt`). Prepend `case <variant>` to each run:

```sh
$W/dspark-run "$CARGO_TARGET_TMPDIR/deepseek41-dspark-<variant>-main.gguf" \
  "$CARGO_TARGET_TMPDIR/deepseek41-dspark-<variant>-drafter.gguf" \
  "$CARGO_TARGET_TMPDIR/deepseek41-dspark-<variant>-scenario.txt" -
```

The golden file records the cases, the single-pick exception and the format in
its head. `mutate-dspark.py` applies each mutation of the DSpark reference in
turn and runs `deepseek41_dspark`, to check that the tests catch them.
