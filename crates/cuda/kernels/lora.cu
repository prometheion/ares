// The LoRA kernels: a low-rank delta added to a product's output, an embedding's gathered
// rows, and the f32 SwiGLU activation a delta on a down projection reads. Adapter matrices are
// plain f32 rows.

#include "common.cuh"

// tmp[row][r] = sum_i a[r][i] * x[row][i]. One block per row; its warps take the ranks.
ARES_KERNEL ares_lora_rank(const float* x, const float* a, float* tmp, uint32_t rows, uint32_t n_in,
                           uint32_t rank) {
    const uint32_t row = blockIdx.x;
    if (row >= rows) {
        return;
    }
    const uint32_t lane = threadIdx.x & 31;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t warps = blockDim.x >> 5;
    const float* xr = x + static_cast<size_t>(row) * n_in;
    float* tr = tmp + static_cast<size_t>(row) * rank;
    for (uint32_t r = warp; r < rank; r += warps) {
        const float* ar = a + static_cast<size_t>(r) * n_in;
        float sum = 0.0f;
        for (uint32_t i = lane; i < n_in; i += 32) {
            sum += xr[i] * ar[i];
        }
        sum = ares_warp_sum(sum);
        if (lane == 0) {
            tr[r] = sum;
        }
    }
}

// y[row][j] += scales[row * scale_stride] * sum_r b[j][r] * tmp[row][r].
ARES_KERNEL ares_lora_add(const float* tmp, const float* b, float* y, const float* scales, uint32_t rows,
                          uint32_t rank, uint32_t n_out, uint32_t scale_stride) {
    const uint32_t row = blockIdx.y;
    const uint32_t j = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows || j >= n_out) {
        return;
    }
    const float scale = scales[row * scale_stride];
    const float* tr = tmp + static_cast<size_t>(row) * rank;
    const float* br = b + static_cast<size_t>(j) * rank;
    float sum = 0.0f;
    for (uint32_t r = 0; r < rank; r++) {
        sum += br[r] * tr[r];
    }
    y[static_cast<size_t>(row) * n_out + j] += scale * sum;
}

// x[row][j] += scales[row * scale_stride] * sum_r b[j][r] * a[token][r] for the row's token.
ARES_KERNEL ares_lora_embed_add(const void* record, const float* a, const float* b, float* x,
                                const float* scales, uint32_t rows, uint32_t rank, uint32_t n_embd,
                                uint32_t n_vocab, uint32_t scale_stride) {
    const uint32_t row = blockIdx.y;
    const uint32_t j = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows || j >= n_embd) {
        return;
    }
    const uint32_t* header = reinterpret_cast<const uint32_t*>(record);
    const uint8_t* tokens = reinterpret_cast<const uint8_t*>(record) + header[5];
    const uint32_t token = reinterpret_cast<const uint32_t*>(tokens)[row];
    if (token >= n_vocab) {
        return;
    }
    const float scale = scales[row * scale_stride];
    const float* ar = a + static_cast<size_t>(token) * rank;
    const float* br = b + static_cast<size_t>(j) * rank;
    float sum = 0.0f;
    for (uint32_t r = 0; r < rank; r++) {
        sum += br[r] * ar[r];
    }
    x[static_cast<size_t>(row) * n_embd + j] += scale * sum;
}

// out[i] = silu(gate[i]) * up[i], as `ares_silu`.
ARES_KERNEL ares_silu_mul_f32(const float* gate, const float* up, float* out, uint32_t n) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float g = gate[i];
        out[i] = (g / (1.0f + expf(-g))) * up[i];
    }
}

// y[row][j] += scales[source * scale_stride] * sum_r b[j][r] * tmp[row][r], where `source` is
// the record row of wanted row `row` (its offset in the record's list of picked rows plus
// `row_offset`). For the output head, whose logits are the wanted rows only.
ARES_KERNEL ares_lora_add_picked(const void* record, const float* tmp, const float* b, float* y,
                                 const float* scales, uint32_t rows, uint32_t rank, uint32_t n_out,
                                 uint32_t scale_stride, uint32_t row_offset) {
    const uint32_t row = blockIdx.y;
    const uint32_t j = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows || j >= n_out) {
        return;
    }
    const uint32_t* header = reinterpret_cast<const uint32_t*>(record);
    const uint32_t* picked = reinterpret_cast<const uint32_t*>(
        reinterpret_cast<const uint8_t*>(record) + header[7]);
    const uint32_t source = row_offset + picked[row];
    const float scale = scales[source * scale_stride];
    const float* tr = tmp + static_cast<size_t>(row) * rank;
    const float* br = b + static_cast<size_t>(j) * rank;
    float sum = 0.0f;
    for (uint32_t r = 0; r < rank; r++) {
        sum += br[r] * tr[r];
    }
    y[static_cast<size_t>(row) * n_out + j] += scale * sum;
}
