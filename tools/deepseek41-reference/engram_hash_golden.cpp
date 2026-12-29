// Golden vectors for the DeepSeek-V4.1-Flash Engram hash.
//
// The hash loop below is llama.cpp's `llama_model_deepseek41::engram_hash`
// (llama.cpp commit 2ce91a907516f72be176f3bd9eb39a578b033060,
// src/models/deepseek41.cpp:242-279), copied here with the few fields of
// `llama_hparams` and `llama_ubatch` it reads. The constants are those of
// Ares's made-up `deepseek41` model
// (`crates/model/src/deepseek41/synthetic.rs`, `Shape::tiny`).
//
// It makes crates/model/tests/golden/deepseek41-engram.txt. Build and run
// (see README.md):
//   g++ -O2 -std=c++17 -o engram_hash_golden \
//       tools/deepseek41-reference/engram_hash_golden.cpp
//   ./engram_hash_golden > crates/model/tests/golden/deepseek41-engram.txt

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

static constexpr int64_t DSV41_ENGRAM_DEAD = -1;

struct HParams {
    int64_t ple_ngram_size;
    int64_t ple_heads_per_ngram;
    int64_t ple_n_heads;
    int64_t engram_pad_id;
    std::vector<uint64_t> ple_layer_multipliers;
    std::vector<uint32_t> ple_head_vocab_sizes;
    std::vector<uint32_t> ple_head_offsets;
    std::vector<int64_t> engram_token_map;
};

struct UBatch {
    int64_t n_tokens;
    std::vector<int64_t> token;
    std::vector<int64_t> pos;
    std::vector<uint8_t> type;
    bool has_token = true;
    bool mixed = false;
    bool is_mixed() const { return mixed; }
};

static void engram_hash(const HParams & hparams, int e, const UBatch & ubatch,
                        const std::vector<int64_t> & prev, std::vector<int32_t> & out) {
    const int64_t n_gram = hparams.ple_ngram_size;
    const int64_t n_prev = n_gram - 1;
    const int64_t n_head = hparams.ple_heads_per_ngram;
    const int64_t n_cols = hparams.ple_n_heads;

    const uint64_t * mult   = hparams.ple_layer_multipliers.data() + (size_t) e*n_gram;
    const uint32_t * primes = hparams.ple_head_vocab_sizes.data()  + (size_t) e*n_cols;
    const int64_t    pad    = hparams.engram_token_map[hparams.engram_pad_id];
    const uint32_t * offs   = hparams.ple_head_offsets.data()      + (size_t) e*n_cols;

    const auto cid = [&](int64_t t) -> int64_t {
        return t < 0 || t >= (int64_t) hparams.engram_token_map.size()
                ? DSV41_ENGRAM_DEAD : hparams.engram_token_map[t];
    };

    out.resize(ubatch.n_tokens*n_cols);
    std::vector<uint64_t> toks(n_gram);
    for (int64_t i = 0; i < ubatch.n_tokens; ++i) {
        // shift 0 is the token itself; once a shift is blocked (sequence start or dead token) every longer one is too
        const bool is_embd = !ubatch.has_token || (ubatch.is_mixed() && ubatch.type[i]);
        int64_t c = is_embd ? DSV41_ENGRAM_DEAD : cid(ubatch.token[i]);
        bool blocked = c == DSV41_ENGRAM_DEAD;
        toks[0] = blocked ? pad : c;
        for (int64_t s = 1; s < n_gram; ++s) {
            c = ubatch.pos[i] - s < 0 ? DSV41_ENGRAM_DEAD : cid(prev[i*n_prev + (n_prev - s)]);
            blocked = blocked || c == DSV41_ENGRAM_DEAD;
            toks[s] = blocked ? pad : c;
        }

        uint64_t rolling = toks[0]*mult[0];
        for (int64_t o = 1; o < n_gram; ++o) {
            rolling ^= toks[o]*mult[o];
            for (int64_t h = 0; h < n_head; ++h) {
                const int64_t col = (o - 1)*n_head + h;
                out[i*n_cols + col] = (int32_t) (rolling % primes[col] + offs[col]);
            }
        }
    }
}

static std::string row_string(const std::vector<int32_t> & ids) {
    std::string s;
    for (size_t i = 0; i < ids.size(); ++i) {
        if (i) s += ' ';
        s += std::to_string(ids[i]);
    }
    return s;
}

int main() {
    printf("# Golden Engram hash rows of the made-up deepseek41 model (Shape::tiny).\n");
    printf("# Made with llama.cpp's engram_hash (commit 2ce91a907516f72be176f3bd9eb39a578b033060,\n");
    printf("# src/models/deepseek41.cpp:242-279), copied into tools/deepseek41-reference/engram_hash_golden.cpp.\n");
    printf("# command: g++ -O2 -std=c++17 -o engram_hash_golden tools/deepseek41-reference/engram_hash_golden.cpp && ./engram_hash_golden > crates/model/tests/golden/deepseek41-engram.txt\n");
    printf("# format: case <layer> <position>; tokens <id> <image> ... (oldest first); rows <table row> ...\n");
    // Shape::tiny() of crates/model/src/deepseek41/synthetic.rs.
    const int64_t n_layer = 8;
    const int64_t n_vocab = 97;
    const std::vector<int64_t> engram_layers = {1, 4};
    const int64_t ngram_size = 3;
    const int64_t heads_per_ngram = 7;
    const int64_t n_cols = (ngram_size - 1) * heads_per_ngram;
    const int64_t compressed_vocab = 50;
    const int64_t pad_token_id = 41;

    HParams hp;
    hp.ple_ngram_size = ngram_size;
    hp.ple_heads_per_ngram = heads_per_ngram;
    hp.ple_n_heads = n_cols;
    hp.engram_pad_id = pad_token_id;
    for (size_t i = 0; i < engram_layers.size() * (size_t) ngram_size; ++i) {
        hp.ple_layer_multipliers.push_back(1234567 + i * 89101);
    }
    const size_t total_cols = engram_layers.size() * (size_t) n_cols;
    uint32_t running = 0;
    for (size_t i = 0; i < total_cols; ++i) {
        uint32_t size = (uint32_t) (100 + i);
        hp.ple_head_vocab_sizes.push_back(size);
        hp.ple_head_offsets.push_back(running);
        running += size;
    }
    for (int64_t i = 0; i < n_vocab; ++i) {
        hp.engram_token_map.push_back(i % compressed_vocab);
    }

    struct Token { int64_t id; bool image; };
    struct Case {
        int layer;
        int64_t pos;
        std::vector<Token> tokens; // oldest first, ending at the position
    };
    const std::vector<Case> cases = {
        {1, 0, {{11, false}}},
        {4, 0, {{11, false}}},
        {1, 1, {{11, false}, {22, false}}},
        {1, 2, {{11, false}, {22, false}, {33, false}}},
        {1, 3, {{41, false}, {2, false}, {41, false}, {2, false}}},
        {4, 4, {{11, false}, {2, false}, {33, false}, {41, false}, {44, false}}},
        {1, 5, {{5, false}, {5, false}, {5, false}, {5, false}, {5, false}, {5, false}}},
        {4, 8, {{1, false}, {2, false}, {3, false}, {4, false}, {5, false},
                 {6, false}, {7, false}, {8, false}, {9, false}}},
        {1, 10, {{0, false}, {50, false}, {0, false}, {50, false}, {91, false},
                  {41, false}, {11, false}, {22, false}, {33, false}}},
        {4, 20, {{11, false}, {22, false}, {200, false}, {33, false}, {44, false},
                  {55, false}, {66, false}, {77, false}, {88, false}}},
        {1, 30, {{11, false}, {22, false}, {33, false}, {44, false}, {55, false},
                  {66, false}, {77, false}, {88, false}, {97, false}}},
        {4, 7, {{41, false}, {41, false}, {2, false}, {41, false}, {2, false},
                 {41, false}, {2, false}, {41, false}}},
    };

    for (const Case & tc : cases) {
        const int e = (int) (tc.layer == engram_layers[0] ? 0 : 1);
        const int64_t n_tokens = 1;
        const int64_t n_prev = ngram_size - 1;
        UBatch ub;
        ub.n_tokens = n_tokens;
        ub.token = {tc.tokens.back().id};
        ub.pos = {tc.pos};
        ub.type = {static_cast<uint8_t>(tc.tokens.back().image ? 1 : 0)};
        if (tc.tokens.back().image) ub.mixed = true;
        std::vector<int64_t> prev((size_t) (n_tokens * n_prev), 0);
        // prev[i*n_prev + (n_prev - s)] is the token s places before the current one.
        for (int64_t s = 1; s < ngram_size; ++s) {
            const int64_t at = (int64_t) tc.tokens.size() - 1 - s;
            prev[n_prev - s] = at >= 0 ? tc.tokens.at(at).id : 0;
        }
        std::vector<int32_t> ids;
        engram_hash(hp, e, ub, prev, ids);
        printf("case %d %lld\n", tc.layer, (long long) tc.pos);
        printf("tokens");
        for (const Token & t : tc.tokens) printf(" %lld %d", (long long) t.id, t.image ? 1 : 0);
        printf("\nrows %s\n", row_string(ids).c_str());
    }
    (void) n_layer;
    return 0;
}
