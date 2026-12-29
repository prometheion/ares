// The residual of several streams that a layer's halves read and write with
// constants, a number a stream (Mistral 5 Nano; `StreamMix::Fixed` in the
// description): what lies between the output of one half and the input of the next,
// in one launch.
//
//   write:  h[s] = keep[s] * h[s] + write[s] * u         for every stream s
//   read:   y    = rms(sum_s read[s] * h[s]) * norm      of the streams behind the write
//
// with rms(x) = x / sqrt(mean(x^2) + eps). Up to two reads follow a write: the
// router and the experts of such a model read the streams in front of the layer's
// mixer, as the mixer does, with weights and a norm of their own.
//
// A port of `step_rows_kernel` (one block a row, whose threads hold their values of
// every stream, so that the write and the reads need no other thread until the
// norms' sums) of Basalt, https://github.com/jesdga95/basalt (MIT), commit 14a54d72,
// src/models/mistral5/kernels/streams.cu. What differs: a thread takes four
// neighbouring values; the weights are as the file has them, the sigmoids applied;
// the results are written in the layout of ares_quantize_act (codes, scales and
// f32 values); any number of streams up to ARES_STREAMS_MAX.
#pragma once

#include "common.cuh"
#include "layer_math.cuh"
#include "layer_norm.cuh"

// The most streams, and the float4 a thread holds: rows of up to
// ARES_STREAMS_HELD * 4 * 1024 values.
#define ARES_STREAMS_MAX 4
#define ARES_STREAMS_HELD 2

// One of the reads: the weight of each stream, the norm's weights (`n` values), and
// where the rows go. No read where `read` is null.
struct AresStreamRead {
    const float* read;
    const float* norm;
    int8_t* act;
};

// `streams` is [rows][hc][n], updated in place; `update` [rows][n], or null for no
// write; `by` has keep[hc], then write[hc]. n is a multiple of 32.
extern "C" __global__ void __launch_bounds__(1024) ares_stream_step(float* streams, const float* update,
                                                                    const float* by, const float* read0,
                                                                    const float* norm0, int8_t* act0,
                                                                    const float* read1, const float* norm1,
                                                                    int8_t* act1, uint32_t rows, uint32_t hc,
                                                                    uint32_t n, float eps) {
    __shared__ float partial[2][32];
    const AresStreamRead reads[2] = {{read0, norm0, act0}, {read1, norm1, act1}};
    const uint32_t row = blockIdx.x;
    const uint32_t chunks = n >> 2;
    const bool writes = update != nullptr;
    float keep[ARES_STREAMS_MAX], write[ARES_STREAMS_MAX], weight[2][ARES_STREAMS_MAX];
#pragma unroll
    for (int s = 0; s < ARES_STREAMS_MAX; s++) {
        const bool there = s < static_cast<int>(hc);
        keep[s] = writes && there ? by[s] : 0.0f;
        write[s] = writes && there ? by[hc + s] : 0.0f;
        weight[0][s] = read0 != nullptr && there ? read0[s] : 0.0f;
        weight[1][s] = read1 != nullptr && there ? read1[s] : 0.0f;
    }
    float4* h = reinterpret_cast<float4*>(streams) + static_cast<size_t>(row) * hc * chunks;
    const float4* u = reinterpret_cast<const float4*>(update) + static_cast<size_t>(row) * chunks;

    float4 y[2][ARES_STREAMS_HELD];
    float ssq[2] = {0.0f, 0.0f};
#pragma unroll
    for (int k = 0; k < ARES_STREAMS_HELD; k++) {
        const uint32_t c = threadIdx.x + k * blockDim.x;
        y[0][k] = y[1][k] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (c >= chunks) {
            continue;
        }
        const float4 add = writes ? u[c] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
        for (int s = 0; s < ARES_STREAMS_MAX; s++) {
            if (s >= static_cast<int>(hc)) {
                break;
            }
            float4 v = h[static_cast<size_t>(s) * chunks + c];
            if (writes) {
                v.x = fmaf(add.x, write[s], v.x * keep[s]);
                v.y = fmaf(add.y, write[s], v.y * keep[s]);
                v.z = fmaf(add.z, write[s], v.z * keep[s]);
                v.w = fmaf(add.w, write[s], v.w * keep[s]);
                h[static_cast<size_t>(s) * chunks + c] = v;
            }
#pragma unroll
            for (int j = 0; j < 2; j++) {
                y[j][k].x = fmaf(weight[j][s], v.x, y[j][k].x);
                y[j][k].y = fmaf(weight[j][s], v.y, y[j][k].y);
                y[j][k].z = fmaf(weight[j][s], v.z, y[j][k].z);
                y[j][k].w = fmaf(weight[j][s], v.w, y[j][k].w);
            }
        }
#pragma unroll
        for (int j = 0; j < 2; j++) {
            const float4 v = y[j][k];
            ssq[j] += (v.x * v.x + v.y * v.y) + (v.z * v.z + v.w * v.w);
        }
    }
    const size_t n_values = static_cast<size_t>(rows) * n;
#pragma unroll
    for (int j = 0; j < 2; j++) {
        if (reads[j].read == nullptr) {
            return;
        }
        const float scale = rsqrtf(ares_block_sum(ssq[j], partial[j]) / static_cast<float>(n) + eps);
        const float4* norm = reinterpret_cast<const float4*>(reads[j].norm);
#pragma unroll
        for (int k = 0; k < ARES_STREAMS_HELD; k++) {
            const uint32_t c = threadIdx.x + k * blockDim.x;
            float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (c < chunks) {
                const float4 w = norm[c];
                v = make_float4(y[j][k].x * scale * w.x, y[j][k].y * scale * w.y, y[j][k].z * scale * w.z,
                                y[j][k].w * scale * w.w);
            }
            ares_quant_chunk(v, c < chunks, static_cast<size_t>(row) * chunks + c, reads[j].act, n_values);
        }
    }
}
