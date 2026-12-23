# DeepSeek-V4.1 attention kernels: measurement and optimization (2026-12-23)

Hardware: NVIDIA GeForce RTX 2080 Ti (sm_75, 68 SMs, 22 GiB), CUDA 13.5,
release build, shared desktop host. No `ncu` is installed on this machine:
timings use CUDA events, and phase cycles use a benchmark-only `clock64`
copy of each kernel with thread 0 recording existing barrier boundaries.
Two full passes were run; bulk medians are reported. The production kernels
are in `crates/cuda/kernels/ds4.cu`.

## Kernels measured

There are two attention paths:

- `ares_ds4_sparse_attn`, `ares_ds4_attn_merge`, `ares_ds4_attn_finish`: the
  tiled/convertible path over q8 or f16 entries (used by the kernel tests and
  planned for multi-row runs).
- `ares_ds4_attn_exact`, `ares_ds4_finish_exact`, `ares_ds4_rope_table_f64`:
  the f64 exact path used by the current DeepSeek-V4.1 runtime (`part.rs`).

## Programmed path (`sparse_attn`)

Form: 64 heads, D=512, G=8 heads per block, 256 threads; window 128 and
compressed cells 512/2048/8192; rows T=1/8/64.

Production timings before optimization (bulk, q8):

| piece | cells | T | time |
| --- | ---: | ---: | ---: |
| window | 128 | 1 | 63.9 us |
| compressed | 512 | 1 | 279.2 us |
| compressed | 2048 | 64 | 7.31 ms |
| compressed | 8192 | 64 | 30.94 ms |

Phase shares from `clock64` (compressed q8, 512..8192 cells):
`scores` 50%, `stage_k`+`stage_v` 24-33%, `vaccum` 9-12%, `metadata` 4-9%,
`softmax` 1.8-1.9%, `epilogue` <1%. `attn_merge` is 2.7-55 us; `attn_finish`
is 28.7 us at T=1 and 1.79 ms at T=64.

Line-level hot spots: the score loop (16 f16-to-f32 conversions + 16 FMAs per
cell per warp, then warp sum) accounts for about half the cycles; the K/V
tile is decoded twice (`stage_k` for scores and `stage_v` for V).

Optimization: process each 16-cell subchunk with an online softmax while its
K/V tile is still in shared memory (`ares_ds4_sparse_attn` now stages each
subchunk once). This removes the second stage pass, one barrier per subchunk,
and shrinks `sc` from `[8][64]` to `[8][16]` (smem 19040 -> 17504 B, no
spills). Results after optimization:

| piece | cells | T | before bulk | after bulk | change |
| --- | ---: | ---: | ---: | ---: | ---: |
| window q8 | 128 | 1 | 63.9 us | 51.9 us | -19% |
| compressed q8 | 512 | 1 | 279.2 us | 196.1 us | -30% |
| compressed q8 | 2048 | 64 | 7.31 ms | 5.91 ms | -19% |
| compressed q8 | 8192 | 64 | 30.94 ms | 23.57 ms | -24% |

The online order can move output bits by about one f32 ulp; the reference
tests use tolerances of 3e-3 (q8/f16), 1e-4 (exact f16) and 1e-3 (pieces), and
the new tests cover subchunk tails, masked rows, split pieces and LSE bases.
`ares-cuda --test ds4`: 38/38.

## Exact runtime path

`ares_ds4_attn_exact`: grid 64 blocks (one per head), 128 threads, f64 dot,
softmax and accumulation; `sin` table and rounding stay in f64.

Before optimization:

| total cells (window + compressed) | bulk |
| ---: | ---: |
| 128 | 153.8 us |
| 192 | 239.4 us |
| 256 | 322.4 us |
| 640 | 773.0 us |

Phase map (640 cells): scores 69.6%, value loop 29.6%, softmax 0.6%, output
0.2%. The score loop did one `__syncthreads` per cell, serialized the sum and
maximum in thread 0, and reduced four warps per cell.

`ares_ds4_finish_exact` (per call, bulk): output head finish 8.81 us (87%
rounding), q finish 2.31 us, kv finish 18.19 us (40% norm, 55% rounding),
q_a_norm 8.42 us (92% norm), compressed cell 10.88 us (92% rounding);
`ares_ds4_rope_table_f64` 1.97 us.

Optimization: `ares_ds4_attn_exact` now scores one warp per cell (16 values per
lane, coalesced loads, direct `cvt.f64.f16`, one warp reduction per cell) and
computes softmax with two block barriers; the value loop keeps the original
per-column order. The benchmark output comparison is `bitwise=true` against
the previous kernel on all four fixtures, and `deepseek41_gpu` keeps
`rel_l2=0.0000` with the same greedy picks. After optimization:

| total cells | before bulk | after bulk | change |
| ---: | ---: | ---: | ---: |
| 128 | 153.8 us | 102.9 us | -33% |
| 192 | 239.4 us | 195.0 us | -19% |
| 256 | 322.4 us | 303.5 us | -6% (noisy shared host; min 218 us) |
| 640 | 773.0 us | 559.5 us | -28% |

## Where the remaining time is

At 640 cells one layer's exact attention bundle is ~32.6 ms/token over 40
layers (about 6.5% of a 500 ms token at the current ~2 tok/s full-model
decode, and 9.8% of a 333 ms token at 3 tok/s). `finish_exact` is a much
smaller share (1-3 ms/token). Further gains in `finish_exact` are possible by
replacing the double `log2/exp2` rounding paths with exact bit operations and
by doing the RMS norm in one warp, but that is a smaller target than the
routing/matvec paths of the runtime.
