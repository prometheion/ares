// The layout of a plan of the many-row expert kernels, byte for byte that of CUDA's
// (`AresErLayout` in crates/cuda/kernels/expertrows_layout.cuh, `RowsPlanLayout` in
// src/expert_rows.rs): the pairs of a layer (pair p = row * k + j being the j-th pick of the
// row) sorted by expert, stably, and each expert's run cut into items of at most `tile` pairs.
//
//   header          64 bytes: n_items, n_valid, missing_pairs, token
//   expert_base     (n_experts + 1) words: the first sorted position of each expert
//   items           max_items * 16 bytes: expert, first position, count, 0
//   pair_row        n_pairs words: the row of the pair at each sorted position
//   pair_weight     n_pairs f32: its router weight
//   pair_pos        n_pairs words: the sorted position of each pair, or NO_POS
//   missing         n_experts words: 1 for an expert a kernel found without an address
//   block counts    ceil(n_pairs / 1024) * n_experts words, where n_pairs > 1024

const uint PLAN_BLOCK = 1024;
const uint NO_POS = 0xFFFFFFFFu;

layout(buffer_reference, std430, buffer_reference_align = 4) buffer PlanWords { uint v[]; };

uint plan_max_items(uint n_experts, uint n_pairs, uint tile) {
    return min(n_pairs, n_experts) + n_pairs / tile;
}

struct PlanAt {
    uint64_t base, items, row, weight, pos, missing, blocks;
};

uint64_t align16(uint64_t x) { return (x + 15) & ~uint64_t(15); }

PlanAt plan_at(uint64_t plan, uint n_experts, uint n_pairs, uint tile) {
    PlanAt l;
    l.base = plan + 64;
    l.items = plan + align16(64 + 4 * (uint64_t(n_experts) + 1));
    l.row = l.items + 16 * uint64_t(plan_max_items(n_experts, n_pairs, tile));
    l.weight = l.row + 4 * uint64_t(n_pairs);
    l.pos = l.weight + 4 * uint64_t(n_pairs);
    l.missing = l.pos + 4 * uint64_t(n_pairs);
    l.blocks = plan + align16(l.missing - plan + 4 * uint64_t(n_experts));
    return l;
}

uint plan_word(uint64_t at, uint i) { return PlanWords(at + 4 * uint64_t(i)).v[0]; }
