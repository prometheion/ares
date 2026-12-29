// The LoRA kernels: a low-rank delta added to a product's output, an embedding's gathered
// rows, and the f32 SwiGLU activation a delta on a down projection reads. Adapter matrices are
// plain f32 rows; the output side B is stored transposed, one row of n_out values per rank, so
// threads along the output read it coalesced.

#include "common.cuh"
#include "expert_act.cuh"
#include "layer_step.cuh"

// tmp[row][r] = sum_i a[r][i] * x[row][i]. One block per (row, 8 ranks): row on grid.x, the rank
// block on grid.y, a warp for each rank, so that a few rows of a decode step still read the whole
// of `a` on many multiprocessors.
ARES_KERNEL ares_lora_rank(const float* x, const float* a, float* tmp, uint32_t rows, uint32_t n_in,
                           uint32_t rank) {
    const uint32_t row = blockIdx.x;
    const uint32_t r = blockIdx.y * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (row >= rows || r >= rank) {
        return;
    }
    const uint32_t lane = threadIdx.x & 31;
    const float* xr = x + static_cast<size_t>(row) * n_in;
    const float* ar = a + static_cast<size_t>(r) * n_in;
    float sum = 0.0f;
    for (uint32_t i = lane; i < n_in; i += 32) {
        sum += xr[i] * ar[i];
    }
    sum = ares_warp_sum(sum);
    if (lane == 0) {
        tmp[static_cast<size_t>(row) * rank + r] = sum;
    }
}

// y[row][j] += scales[row * scale_stride] * sum_r b[r][j] * tmp[row][r]. One block per (row,
// 256 outputs): row on grid.x, the output block on grid.y, so rows are not capped at 65535.
ARES_KERNEL ares_lora_add(const float* tmp, const float* b, float* y, const float* scales, uint32_t rows,
                          uint32_t rank, uint32_t n_out, uint32_t scale_stride) {
    const uint32_t row = blockIdx.x;
    const uint32_t j = blockIdx.y * blockDim.x + threadIdx.x;
    if (row >= rows || j >= n_out) {
        return;
    }
    const float scale = scales[row * scale_stride];
    const float* tr = tmp + static_cast<size_t>(row) * rank;
    float sum = 0.0f;
    for (uint32_t r = 0; r < rank; r++) {
        sum += b[static_cast<size_t>(r) * n_out + j] * tr[r];
    }
    y[static_cast<size_t>(row) * n_out + j] += scale * sum;
}

// x[row][j] += scales[row * scale_stride] * sum_r b[r][j] * a[token][r] for the row's token.
ARES_KERNEL ares_lora_embed_add(const void* record, const float* a, const float* b, float* x,
                                const float* scales, uint32_t rows, uint32_t rank, uint32_t n_embd,
                                uint32_t n_vocab, uint32_t scale_stride) {
    const uint32_t row = blockIdx.x;
    const uint32_t j = blockIdx.y * blockDim.x + threadIdx.x;
    if (row >= rows || j >= n_embd) {
        return;
    }
    const AresStep* step = reinterpret_cast<const AresStep*>(record);
    const uint32_t token = ares_step_tokens(step)[row];
    if (token >= n_vocab) {
        return;
    }
    const float scale = scales[row * scale_stride];
    const float* ar = a + static_cast<size_t>(token) * rank;
    float sum = 0.0f;
    for (uint32_t r = 0; r < rank; r++) {
        sum += b[static_cast<size_t>(r) * n_embd + j] * ar[r];
    }
    x[static_cast<size_t>(row) * n_embd + j] += scale * sum;
}

// out[i] = silu(gate[i]) * up[i], or the activation `act` and `clamp` name (expert_act.cuh;
// without a gate `gate` is not read).
ARES_KERNEL ares_hidden_f32(const float* gate, const float* up, float* out, uint32_t n, uint32_t act, float clamp) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = ares_act_at(gate, up, i, act, clamp);
    }
}

// y[row][j] += scales[source * scale_stride] * sum_r b[r][j] * tmp[row][r], where `source` is
// the record row of wanted row `row` (its offset in the record's list of picked rows plus
// `row_offset`). For the output head, whose logits are the wanted rows only.
ARES_KERNEL ares_lora_add_picked(const void* record, const float* tmp, const float* b, float* y,
                                 const float* scales, uint32_t rows, uint32_t rank, uint32_t n_out,
                                 uint32_t scale_stride, uint32_t row_offset) {
    const uint32_t row = blockIdx.x;
    const uint32_t j = blockIdx.y * blockDim.x + threadIdx.x;
    if (row >= rows || j >= n_out) {
        return;
    }
    const AresStep* step = reinterpret_cast<const AresStep*>(record);
    const uint32_t source = row_offset + ares_step_out_rows(step)[row];
    const float scale = scales[source * scale_stride];
    const float* tr = tmp + static_cast<size_t>(row) * rank;
    float sum = 0.0f;
    for (uint32_t r = 0; r < rank; r++) {
        sum += b[static_cast<size_t>(r) * n_out + j] * tr[r];
    }
    y[static_cast<size_t>(row) * n_out + j] += scale * sum;
}
