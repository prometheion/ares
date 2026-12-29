// Loads a made-up deepseek41 model file with llama.cpp's CPU loader and
// prints its layer, width and vocabulary counts. It makes no golden file.
//
// Build against the patched llama.cpp tree (commit
// 2ce91a907516f72be176f3bd9eb39a578b033060; see README.md):
//   g++ -O2 -std=c++17 -fopenmp -I $L/include -I $L/ggml/include \
//       -o $W/load-ds41 tools/deepseek41-reference/load-ds41.cpp \
//       $L/build-deepseek41/src/libllama.a \
//       $L/build-deepseek41/ggml/src/libggml.a \
//       $L/build-deepseek41/ggml/src/libggml-cpu.a \
//       $L/build-deepseek41/ggml/src/libggml-base.a \
//       -lpthread -ldl -lm
//
// Run:
//   $W/load-ds41 model.gguf

#include "llama.h"
#include <cstdio>

int main(int argc, char ** argv) {
    if (argc != 2) {
        fprintf(stderr, "usage: %s model.gguf\n", argv[0]);
        return 2;
    }
    llama_backend_init();
    llama_model_params params = llama_model_default_params();
    params.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(argv[1], params);
    if (!model) {
        fprintf(stderr, "load failed: %s\n", argv[1]);
        llama_backend_free();
        return 1;
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    printf("loaded %s: n_layer=%d n_embd=%d n_vocab=%d\n", argv[1],
           llama_model_n_layer(model), llama_model_n_embd(model),
           llama_vocab_n_tokens(vocab));
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
