// Runs the made-up deepseek41 model through llama.cpp's CPU path on a list
// of token ids and writes the logits of every row. It made
// crates/model/tests/golden/deepseek41-tiny-logits.txt.
//
// Build against the patched llama.cpp tree (commit
// 2ce91a907516f72be176f3bd9eb39a578b033060; see README.md):
//   g++ -O2 -std=c++17 -fopenmp -I $L/include -I $L/ggml/include \
//       -o $W/llama-logits tools/deepseek41-reference/llama-logits.cpp \
//       $L/build-deepseek41/src/libllama.a \
//       $L/build-deepseek41/ggml/src/libggml.a \
//       $L/build-deepseek41/ggml/src/libggml-cpu.a \
//       $L/build-deepseek41/ggml/src/libggml-base.a \
//       -lpthread -ldl -lm
//
// Run:
//   $W/llama-logits model.gguf 1 2 3 ...

#include "llama.h"
#include <cstdio>
#include <cstdlib>
#include <vector>

static void quiet_log(enum ggml_log_level, const char *, void *) {}

int main(int argc, char ** argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s model.gguf token...\n", argv[0]);
        return 2;
    }
    // The dense mask path walks compressed cells in row order, like the reference.
    setenv("LLAMA_DSV41_SPARSE", "0", 1);
    llama_log_set(quiet_log, nullptr);
    llama_backend_init();

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(argv[1], mparams);
    if (!model) {
        fprintf(stderr, "model load failed: %s\n", argv[1]);
        return 1;
    }
    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = 2048;
    cparams.n_batch = 1024;
    cparams.n_ubatch = 512;
    cparams.n_seq_max = 1;
    cparams.n_threads = 1;
    cparams.n_threads_batch = 1;
    cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cparams.type_k = GGML_TYPE_F32;
    cparams.type_v = GGML_TYPE_F32;
    llama_context * ctx = llama_init_from_model(model, cparams);
    if (!ctx) {
        fprintf(stderr, "context init failed\n");
        llama_model_free(model);
        return 1;
    }

    const int n = argc - 2;
    std::vector<llama_token> tokens(n);
    for (int i = 0; i < n; ++i) {
        tokens[i] = (llama_token) strtol(argv[2 + i], nullptr, 10);
    }
    struct llama_batch_ext * batch = llama_batch_ext_init(ctx);
    for (int i = 0; i < n; ++i) {
        int32_t idx = llama_batch_ext_add_token(batch, 0, tokens[i]);
        if (idx < 0) {
            fprintf(stderr, "batch add failed at %d\n", i);
            return 1;
        }
        llama_pos pos = i;
        llama_batch_ext_set_pos(batch, idx, &pos);
        llama_batch_ext_set_output_logits(batch, idx, true);
    }
    int rc = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch);
    if (rc != 0) {
        fprintf(stderr, "decode failed: %d\n", rc);
        return 1;
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);
    printf("tokens");
    for (int i = 0; i < n; ++i) printf(" %d", tokens[i]);
    printf("\n");
    for (int i = 0; i < n; ++i) {
        const float * logits = llama_get_logits_ith(ctx, i);
        if (!logits) {
            fprintf(stderr, "no logits for row %d\n", i);
            return 1;
        }
        printf("row %d", i);
        for (int v = 0; v < n_vocab; ++v) printf(" %.9g", logits[v]);
        printf("\n");
    }
    llama_batch_ext_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
