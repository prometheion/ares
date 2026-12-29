// Runs a made-up deepseek41 main model and a made-up DSpark drafter file
// (`dflash` architecture) through llama.cpp's CPU path the way
// common/speculative.cpp drives them, and prints the drafter's taps, logits
// and confidences. It made crates/model/tests/golden/deepseek41-dspark.txt.
//
// Build against the patched llama.cpp tree (commit
// 2ce91a907516f72be176f3bd9eb39a578b033060; see README.md):
//   g++ -O2 -std=c++17 -fopenmp -I $L/include -I $L/ggml/include \
//       -o $W/dspark-run tools/deepseek41-reference/dspark-run.cpp \
//       $L/build-deepseek41/src/libllama.a \
//       $L/build-deepseek41/ggml/src/libggml.a \
//       $L/build-deepseek41/ggml/src/libggml-cpu.a \
//       $L/build-deepseek41/ggml/src/libggml-base.a \
//       -lpthread -ldl -lm
//
// Run:
//   $W/dspark-run main.gguf dft.gguf scenario.txt out.txt [ubatch_dft]
//
// scenario.txt:  "L l0 l1 .."  target layers (tap = layer input, as llama.cpp)
//                "S n t0 .. tn-1"  the main text
//                "W k p0 .. pk-1" windows: anchor = S[p0], ring = positions < p0
// Windows are run in order; the main taps of the positions between the last
// window's p0 and this p0 are injected before each (accepted tokens), the
// anchor's own tap is not (it has not been through the main model yet).
#include "llama.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <vector>
#include <string>

static void quiet_log(enum ggml_log_level, const char *, void *) {}

int main(int argc, char ** argv) {
    if (argc < 5) { fprintf(stderr, "usage\n"); return 2; }
    setenv("LLAMA_DSV41_SPARSE", "0", 1);
    if (!getenv("DSPARK_LOG")) llama_log_set(quiet_log, nullptr);
    llama_backend_init();
    int ubatch_dft = argc > 5 ? atoi(argv[5]) : 512;

    std::vector<int> layers; std::vector<llama_token> S; std::vector<int> W;
    {
        std::ifstream f(argv[3]); std::string line;
        while (std::getline(f, line)) {
            std::istringstream is(line); std::string k; is >> k;
            if (k == "L") { int v; while (is >> v) layers.push_back(v); }
            else if (k == "S") { int n; is >> n; int v; while (is >> v) S.push_back(v); }
            else if (k == "W") { int n; is >> n; int v; while (is >> v) W.push_back(v); }
        }
    }
    llama_model_params mp = llama_model_default_params(); mp.n_gpu_layers = 0;
    llama_model * mt = llama_model_load_from_file(argv[1], mp);
    llama_model * md = llama_model_load_from_file(argv[2], mp);
    if (!mt || !md) { fprintf(stderr, "load failed %p %p\n", (void*)mt, (void*)md); return 1; }

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 1024; cp.n_batch = 512; cp.n_ubatch = 512; cp.n_seq_max = 1;
    cp.n_threads = 1; cp.n_threads_batch = 1;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cp.type_k = GGML_TYPE_F32; cp.type_v = GGML_TYPE_F32;
    llama_context * ct = llama_init_from_model(mt, cp);
    if (!ct) { fprintf(stderr, "ctx tgt failed\n"); return 1; }
    for (int l : layers) llama_set_embeddings_layer_inp(ct, (uint32_t) l, true);

    const int n = (int) S.size();
    {
        llama_batch_ext * b = llama_batch_ext_init(ct);
        for (int i = 0; i < n; ++i) {
            int idx = llama_batch_ext_add_token(b, 0, S[i]);
            llama_pos p = i; llama_batch_ext_set_pos(b, idx, &p);
            llama_batch_ext_set_output_logits(b, idx, true);
        }
        int rc = llama_process(ct, LLAMA_PROCESS_TYPE_DECODE, b);
        if (rc) { fprintf(stderr, "target decode %d\n", rc); return 1; }
        llama_batch_ext_free(b);
    }
    const int n_embd = llama_model_n_embd(mt);
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(mt));
    const int n_tap = (int) layers.size() * n_embd;
    std::vector<float> taps((size_t) n * n_tap);
    for (size_t k = 0; k < layers.size(); ++k) {
        const float * src = llama_get_embeddings_layer_inp(ct, layers[k]);
        if (!src) { fprintf(stderr, "no layer inp %d\n", layers[k]); return 1; }
        for (int i = 0; i < n; ++i)
            memcpy(&taps[(size_t) i * n_tap + k * n_embd], src + (size_t) i * n_embd, n_embd * sizeof(float));
    }

    cp.n_ubatch = ubatch_dft; cp.n_batch = ubatch_dft; cp.ctx_other = ct;
    llama_context * cd = llama_init_from_model(md, cp);
    if (!cd) { fprintf(stderr, "ctx dft failed\n"); return 1; }
    llama_set_embeddings_nextn(cd, true, true);
    llama_set_causal_attn(cd, false);
#ifdef HAVE_NEXTN_WIDTH
    const int n_dec = llama_model_n_embd_nextn(md);
#else
    const int n_dec = llama_model_n_embd(md);
#endif

    char key[64]; int block = 0;
    if (llama_model_meta_val_str(md, "dflash.block_size", key, sizeof key) >= 0) block = atoi(key);
    llama_token mask = 0;
    if (llama_model_meta_val_str(md, "tokenizer.ggml.mask_token_id", key, sizeof key) >= 0) mask = atoi(key);

    FILE * out = strcmp(argv[4], "-") == 0 ? stdout : fopen(argv[4], "w");
    if (!out) { fprintf(stderr, "cannot open %s\n", argv[4]); return 1; }
    fprintf(out, "layers");
    for (int l : layers) fprintf(out, " %d", l);
    fprintf(out, "\n");
    fprintf(out, "text %d", n);
    for (int i = 0; i < n; ++i) fprintf(out, " %d", S[i]);
    fprintf(out, "\n");
    for (int i = 0; i < n; ++i) {
        fprintf(out, "tap %d", i);
        for (int j = 0; j < n_tap; ++j) fprintf(out, " %.9g", taps[(size_t) i * n_tap + j]);
        fprintf(out, "\n");
    }
    int injected = 0;
    for (int w : W) {
        // inject positions [injected, w)
        for (int off = injected; off < w; off += ubatch_dft) {
            int cnt = std::min(ubatch_dft, w - off);
            llama_batch_ext * b = llama_batch_ext_init(cd);
            for (int i = 0; i < cnt; ++i) {
                llama_embd e = { &taps[(size_t) (off + i) * n_tap], 1, (size_t) n_tap };
                int idx = llama_batch_ext_add_embd(b, 0, e);
                llama_pos pos[4] = { off + i, off + i, off + i, 0 };
                llama_batch_ext_set_pos(b, idx, pos);
            }
            int rc = llama_process(cd, LLAMA_PROCESS_TYPE_DECODE, b);
            if (rc) { fprintf(stderr, "inject %d\n", rc); return 1; }
            llama_batch_ext_free(b);
        }
        injected = std::max(injected, w);
        llama_batch_ext * b = llama_batch_ext_init(cd);
        for (int i = 0; i < block; ++i) {
            int idx = llama_batch_ext_add_token(b, 0, i == 0 ? S[w] : mask);
            llama_pos p = w + i; llama_batch_ext_set_pos(b, idx, &p);
            llama_batch_ext_set_output_logits(b, idx, true);
        }
        int rc = llama_process(cd, LLAMA_PROCESS_TYPE_DECODE, b);
        if (rc) { fprintf(stderr, "block %d\n", rc); return 1; }
        const float * conf = llama_get_embeddings_nextn(cd);
        std::vector<float> confs(block);
        std::vector<std::vector<float>> logits(block, std::vector<float>(n_vocab));
        for (int i = 0; i < block; ++i) {
            confs[i] = conf ? conf[(size_t) i * n_dec] : -1.0f;
            const float * lg = llama_get_logits_ith(cd, i);
            for (int v = 0; v < n_vocab; ++v) logits[i][v] = lg[v];
        }
        fprintf(out, "window %d %d\n", w, (int) S[w]);
        fprintf(out, "tokens");
        for (int i = 0; i < block; ++i) {
            int best = 0;
            for (int v = 1; v < n_vocab; ++v) {
                if (logits[i][v] > logits[i][best]) best = v;
            }
            fprintf(out, " %d", best);
        }
        fprintf(out, "\n");
        fprintf(out, "conf");
        for (int i = 0; i < block; ++i) fprintf(out, " %.9g", confs[i]);
        fprintf(out, "\n");
        for (int i = 0; i < block; ++i) {
            fprintf(out, "logits %d", i);
            for (int v = 0; v < n_vocab; ++v) fprintf(out, " %.9g", logits[i][v]);
            fprintf(out, "\n");
        }
        llama_batch_ext_free(b);
        // the block's own cells are not ring cells: the driver drops them before the next injection
        llama_memory_seq_rm(llama_get_memory(cd), 0, w, -1);
    }
    if (out != stdout) fclose(out);
    llama_free(cd); llama_free(ct); llama_model_free(md); llama_model_free(mt);
    llama_backend_free();
    return 0;
}
