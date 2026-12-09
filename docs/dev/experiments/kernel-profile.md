# Experiments: the profile of the kernels (#14)

Where the time of real steps goes by kernel family, on both cards, to lead the pass over all
kernels (#14, #15, #18). Measured 2026-11-28 on the development machine (RTX 4070, device 0,
479 GB/s and 58.6 TFLOPS f16 with f32 sums; RTX 3060, device 1, 341 GB/s and 25.6 TFLOPS; both
capped GeForce cards; peer access through the patched driver), every timed run at a 1-minute
load below 1.5 unless said, nothing else on the cards.

**Models and settings.** Qwen3.8-27B UD-Q4_K_S at the production settings
(`/var/tmp/ares-tools/prod-ab/session.sh`: tensor split 0.625 / 0.375, K and V in `q5`, the MTP
block with the draft vocabulary of 66 343 tokens). Qwen3.8-Flash-Next IQ2_XS on both cards with
a RAM tier of 8 GiB (the trial at load chose the RTX 3060 as a worker that holds experts only,
0.612 of the slots, and the RTX 4070 as the mixer with everything else).

**Tools.** `qwen35_run` and `qwen4exp_run` with `--windows` (steps of draft windows of each row
count, whose first row is accepted; the price of a step by its rows, as the conductor's warm-up
measures it), `--engine` (decode with the model's drafts through the conductor),
`--prefill`, `--breakdown` (Flash-Next's own device time by kind). Kernel times are from
Nsight Systems traces of the same runs (CUDA activity only; a per-kernel table by family and
row count), `few_rows_bench`, `expert_layer_bench`, and Nsight Compute, which works for
non-root users on this machine now (`RmProfilingAdminOnly` is 0). Traces of Flash-Next are
not usable for its kernel times: its kernels that wait for experts, the host and the other card
spin, and they spin longer under tracing; its numbers below are the engine's own breakdown and
the benches.

## Qwen3.8-27B

### The price of a step by its rows

Draft windows at the position given, ms per step (median of 32 or 24 steps), and the time
against one row. Before is `0f1df3b8` (main with the tools), after is the branch with the
few-row kernels and the conversion of tiles changed (below); alternating runs, measured layouts
(what the server runs) unless said.

| Cells | | 1 row | 2 | 4 | 8 | 9 | 12 | 16 | 16 against 1 |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 000 | before | 24.74, 24.75 | 25.56 | 26.81, 26.90 | 30.56, 30.53 | 37.13, 35.54 | 40.60, 39.21 | 57.50, 56.49 | 2.30 |
| | after | 24.74, 24.77 | 25.58 | 26.98, 26.85 | 30.44, 30.54 | 35.11, 36.72 | 37.13, 38.85 | 42.57, 44.61 | 1.76 |
| 1 000, every matrix in the device layout | before | 24.80, 24.78 | 25.62 | 26.95, 26.92 | 30.15, 30.15 | 33.96, 33.99 | 37.61, 37.72 | 54.83, 54.84 | 2.21 |
| | after | 24.77, 24.78 | 25.57 | 26.91, 26.88 | 30.16, 30.09 | 33.96, 33.89 | 35.89, 35.87 | 41.26, 41.25 | 1.67 |
| 32 768 | before | 28.72 | | 33.82 | 38.54 | 49.93 | | 63.79 | 2.22 |
| | after | 28.69 | | 33.78 | 38.36 | 49.54 | | 58.84 | 2.05 |

The 9 to 12 rows of the measured layouts move with the load's layout choice (the RTX 3060 kept
28 to 58 matrices in the file's layout in these loads). At 8 192 cells before: 1 row 27.44,
4 rows 30.80, 8 rows 35.28, 16 rows 56.19 ms (2.05 times).

### Where a step goes, by kernel family (ms per step)

Window steps at 1 000 cells, a trace of each (the windows' closing step of one row taken out).
Before:

| Family | RTX 4070: 1 row | 8 | 9 | 16 | RTX 3060: 1 row | 8 | 9 | 16 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| few-row kernels (device layout) | 19.12 | 19.30 | 20.38 | 23.60 | 15.93 | 16.70 | 18.79 | 25.09 |
| decode kernels (file layout; two launches of 8 above 8 rows) | 2.04 | 2.78 | 4.76 | 5.53 | 2.49 | 4.11 | 6.62 | 8.22 |
| merges of the tensor split (the link and the wait for the other card) | 2.34 | 6.73 | 9.24 | 17.41 | 3.24 | 5.54 | 6.09 | 8.76 |
| attention (with the conversion of tiles) | 0.80 | 0.79 | 1.10 | 3.57 | 1.02 | 1.05 | 1.47 | 4.86 |
| delta rule and convolution (window and commit) | 0.55 | 1.28 | 1.33 | 1.63 | 0.63 | 1.45 | 1.53 | 1.95 |
| norms, SwiGLU, activations, embedding, sampler | 0.40 | 0.42 | 0.52 | 0.55 | 0.45 | 0.47 | 0.61 | 0.66 |
| idle between kernels | 1.35 | 1.33 | 1.41 | 1.40 | 2.84 | 3.33 | 3.64 | 4.18 |

After (the same run with the branch):

| Family | RTX 4070: 1 row | 8 | 9 | 16 | RTX 3060: 1 row | 8 | 9 | 16 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| few-row kernels (device layout) | 19.17 | 19.34 | 20.07 | 20.70 | 17.10 | 17.81 | 20.03 | 20.95 |
| decode kernels (file layout) | 2.00 | 2.72 | 4.68 | 5.43 | 1.38 | 2.66 | 4.04 | 5.33 |
| merges | 2.29 | 6.36 | 8.24 | 13.16 | 3.33 | 5.61 | 6.24 | 9.48 |
| attention | 0.48 | 0.81 | 1.13 | 1.40 | 0.63 | 1.08 | 1.51 | 1.94 |
| delta rule and convolution | 0.56 | 1.28 | 1.34 | 1.64 | 0.63 | 1.48 | 1.54 | 1.97 |
| idle between kernels | 1.36 | 1.33 | 1.39 | 1.40 | 2.74 | 3.17 | 3.45 | 4.02 |

(The two loads put different matrices in the file's layout on the RTX 3060, 47 and 72: hence the
few-row and the file-layout rows of one row.)

**Against what the cards allow.** At one row the weights of a step run at 92 % (RTX 4070: 8.4 GB
in the device layout in 19.1 ms, 441 GB/s) and 86 % (RTX 3060: 4.7 GB in 15.9 ms, 295 GB/s) of
the memory bandwidth; the RTX 3060's shapes of 2304 to 6656 rows reach 290 to 315 GB/s alone, the
small matrices of tens and hundreds of rows (96 of them a card) far less. The decode kernels of
the file's layout (the codebook i-quants IQ3_S, IQ3_XXS, IQ2_S, IQ2_XS, which have no device
layout, and the IQ4_XS, Q4_K and Q5_K shapes the chooser leaves there) run at 77 % on the RTX 3060
(IQ3_S, 262 GB/s). At 16 rows the f16 tensor work of the few-row kernels is 11.2 ms on the RTX
3060 at its rate with f32 sums, below the 15.9 ms of its weights; they were bound by neither,
but by the loads of their activations (below), and are at 20.95 ms now, 1.23 times one row
(RTX 4070 1.08 times). The merges carry 16 rows x 5 120 values as f16 129 times a step, 21 MB
over the RTX 3060's link of 3.3 GB/s: 6.4 ms, which is what they take; the RTX 4070's merges
are that wait. The idle time between kernels is 1.3 ms a step on the RTX 4070 and 2.7 to 4.2 ms on
the RTX 3060 (about 1 100 launches a step).

**Decode with drafts** (`--engine 8`, three requests of 300 tokens, German, English, code, the
most probable token; alternating, two rounds): 84.8 / 89.6 / 84.1 and 84.6 / 88.7 / 84.4
tokens/s before, 82.6 / 87.2 / 84.5 and 85.2 / 88.1 / 83.5 after (the same: windows of up to 8
rows do not run the changed kernel); 2.9 to 3.1 tokens a step, a step 35 ms at the median. A step
is the verify window (mostly 5 or 6 rows: 28.6 to 30.1 ms by the prices the runs measured) and the MTP block's chain on the RTX 4070 (3.6 to
3.8 links of 1.7 ms: 6.3 ms), during which the RTX 3060 idles (about 10 ms a step in the trace).
A link reads the MTP block (335 MiB) and the draft head (278 MiB): 1.28 ms at the bandwidth, 1.7
measured.

**Prompts** (`--prefill`, steps of 512 rows, the second pass): 8 192 tokens 1 265 to 1 269
tokens/s, 32 768 tokens 1 138 to 1 144 tokens/s. A step of 512 rows at 32 k cells, ms:

| Family | RTX 4070 | RTX 3060 |
| --- | ---: | ---: |
| tile kernels of the device layout (f16 sums, `r64h`) | 190.8 | 258.7 |
| tile kernels of the file's layout (the i-quants on int8, Q5_K) | 27.0 | 33.4 |
| prompt attention (`p128i`, `p128`) | 47.8 | 62.9 |
| delta rule, convolution, norms, SwiGLU | 20.6 | 31.0 |
| merges and the partials on the wire | 9.6 | 22.1 |
| conversion of tiles | 7.4 | 9.7 |
| idle | 142.0 | 26.1 |

The RTX 3060 bounds the prompt: at 0.375 of the work with 0.44 of the tensor rate it takes 1.4
times the RTX 4070's time, which waits 116 to 128 ms of every step. At 8 192 tokens the prompt
attention is 16.2 and 20.2 ms of the step. Its weights run at 31 to 35 TFLOPS of the RTX 3060's
51.2 with f16 sums (`r64h`); the RTX 4070's at 52 to 60 of 117.

### What bounded the few-row kernels at 9 to 16 rows

The few-row kernels compute a tile of 16 weight rows on `mma` with the activations as the
other operand, which each lane loaded itself: 4 bytes of 8 rows a load, 16 such loads a step of
16 rows. Each asks L1 for 8 lines, and that, not the weights or the tensor cores, bounded the
kernel: on the RTX 3060 Q4_K 17 408 x 5 120 took 152 us for one row and 231 to 247 us for 16
(the four launches); the same kernel with every lane of a load reading one row took 160 to 169 us
(RTX 4070: 107.6 against 113, one row 106.6). Summing in f16 instead of f32 (the tensor cores'
double rate on these cards) changed nothing (231 us). The fix: `kernels.md`, "Few rows on the
device layout".

### The tile conversion at a window's edge

A window that crosses the edge of a tile converts the tile at the start of its step in every
attention layer (`q7` to `q4`): R - 1 of every 128 steps of windows of R rows. The kernel ran one
block a tile's K or V (4 to 6 blocks for a tile of the 27B on a device) and took 423 us on the
RTX 4070 and 588 us on the RTX 3060 a layer; it was 2.4 and 3.3 ms of the step averages above at
16 rows, where 6 of 21 steps crossed an edge. Now 31 and 51 us (`kernels.md`, the attention
kernels).

## Qwen3.8-Flash-Next IQ2_XS

### Device time by kind (`--breakdown`, ms per step, 1 000 cells, tiers warm, load 2.5 to 2.7 from the engine's own CPU workers)

| Step | step, ms | RTX 4070: dense | mixers | recurrent | attention | experts | RTX 3060: experts | exchange |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 row | 21.8 | 6.39 | 9.80 | 0.75 | 0.48 | 4.49 | 9.32 | 11.53 |
| window of 2 rows | 31.3 | 6.62 | 17.28 | 0.69 | 0.58 | 7.70 | 16.47 | 14.98 |
| window of 4 rows | 45.1 | 7.41 | 24.52 | 0.78 | 0.73 | 10.33 | 22.25 | 20.37 |
| window of 8 rows | 66.2 | 9.39 | 36.53 | 0.95 | 0.78 | 15.67 | 30.42 | 30.28 |
| wide step of 16 rows (a prompt read in steps of 16) | 92 | 17.07 | 49.38 | 1.47 | 1.02 | 20.64 | 43.89 | 46.48 |

A window of 8 rows costs 3.04 times one row; windows of more than 8 rows are refused (the decode
kernels take 1 to 8 rows), so 16 rows are a wide step on the many-row kernels. The RTX 4070's
"mixers" include its wait for the RTX 3060's experts (the read of a block's input merges them),
and the RTX 3060's "exchange" its wait for the RTX 4070: the RTX 3060's experts are the critical
path, 9.3 ms of a 22 ms step at one row and 30.4 of 66 at eight. The host takes 18 to 19 ms of a
step to enqueue it (`host per step: enqueue`), next to the 22 ms the devices take.

### The decode kernels of the experts against the bandwidth

`expert_layer_bench` on the real experts of one layer (every pick in a slot; microseconds a layer
for the experts, GB/s of the bytes the layer reads):

| Layer | rows | experts | RTX 4070: us | GB/s | RTX 3060: us | GB/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| blk.0, IQ2_S / Q2_0 | 1 | 10 | 71.4 | 206 | 141.0 | 111 |
| | 2 | 20 | 117.1 | 238 | 246.7 | 120 |
| | 4 | 34 | 193.9 | 248 | 417.9 | 120 |
| | 8 | 64 | 359.9 | 255 | 785.1 | 121 |
| | 8, the same 10 experts | 10 | 127.5 | 125 | 247.9 | 67 |
| blk.1, IQ2_XXS / Q2_0 | 1 / 8 | 10 / 74 | 66.8 / 430.2 | 200 / 218 | 138.9 / 940.1 | 102 / 102 |
| blk.8, IQ1_M / Q2_0 | 1 / 8 | 10 / 68 | 71.4 / 416.5 | 177 / 188 | 137.3 / 874.9 | 96 / 92 |

An expert costs 5.6 to 7.1 us on the RTX 4070 and 12.2 to 14.1 us on the RTX 3060, where its 1.5
MB would take 3.1 and 4.4 us at the bandwidth. On the RTX 3060 (a trace of the bench) the gate and
up kernel of IQ2_S takes 63 us for ten experts (10.5 MB, 167 GB/s) and the down kernel of Q2_0
77.5 us (4.6 MB, 59 GB/s); at 8 rows 324 and 467 us. Nsight Compute on the down kernel (one row,
RTX 3060): 128 registers a thread, so a third of the warps a multiprocessor can hold, 8.2 million
warp instructions for 16.4 million weights, of which 62 % are integer work (LOP3 26 %, IMAD 14 %,
SHF 13 %, IADD3 9 %) and the dot products 3.7 %; DRAM at 17 % of its peak. The gate and up
kernel: 64 registers, 55 % of the warps, DRAM 48 %, the multiprocessors' issue at 65 %. The
kernels' loop over the eight rows a step can have is unrolled into predicated code, so every expert
issued the work of eight rows; kernels built for 1, 2 and 4 rows (`kernels.md`, the experts' decode
kernels) take a layer's experts at one row from 71.4 to 53.6 us (RTX 4070) and from 141 to 102 us
(RTX 3060), 250 and 141 GB/s; iterating over the rows of an expert's mask with a branch instead was
30 % slower (a switch per row, and the loads of the rows no longer together). In the model at
`--ram 8G` the misses of the tiers spread the step by more than that gain (decode medians 22.36 /
22.21 ms before, 21.27 / 21.62 after, alternating).

## The levers, ranked

The gain is per step at the settings above, on the card that bounds the step; "16 rows" is the
cost of a step of 16 rows against one row, which #14 wants near 1.05 to 1.2.

1. **Flash-Next: the decode kernels of the experts** (#14). The RTX 3060's experts are the
   critical path of every decode step and window: at the bandwidth an expert costs 4.4 us there,
   today 12 to 14. Bringing the RTX 3060 to the RTX 4070's 255 GB/s would take its experts from
   9.3 to about 4.5 ms at one row (the step from 22 to about 17 ms, 25 % more tokens per second)
   and from 30 to about 15 ms in a window of 8 rows. The down kernels are integer-bound (the
   2-bit codes of Q2_0 unpacked for `dp4a`, 128 registers); the gate and up kernels at half the
   bandwidth. The kernels for one, two and four rows (done) take a quarter off one row; the RTX
   3060 is still at 141 GB/s for one row and 121 for eight (now 192 and 194: "Lever 1" below). The way: a rearranged form of an expert in its slot (the device layout's idea: a
   warp's lanes load a tile of rows in one load) and the decode in registers for the tensor
   cores, as the dense few-row kernels do, or fewer instructions per code in the `dp4a` kernels.
2. **27B: the merges of the tensor split at 9 to 16 rows**: 3.3 to 9.5 ms on the RTX 3060,
   the RTX 3060's link (PCIe 3.0 x4) carrying the f16 partials. Not a kernel: fewer bytes on the
   wire (an 8-bit partial with a scale per row would halve it, at a loss the owner decides on)
   or overlapping a half block's merge with the next one's work. 6 ms of the 16-row step.
   *Measured 2026-11-29 ([`merge-bits.md`](merge-bits.md)): an int8 partial with a scale per
   block of 32 saves 2.4 ms of the 16-row step, at 2.6 to 13 times the loss of the fast products;
   not taken.*
3. **27B: attention for wide windows** (#14). Windows of 9 to 16 rows run as two items of the
   decode shape of 48 vectors and read every cell twice: at 32 768 cells a step of 9 rows costs
   11.4 ms more than one of 8 (38.4 to 49.5 ms), of which the second pass over K and V is about
   3.3 ms (RTX 4070) and 4.8 ms (RTX 3060). A decode shape of 96 vectors (six warps sharing the
   vectors, as the 48 has three) would read them once, but as the kernel lays out its shared
   memory (the queries, two chunks of K and V and their raw stages) it needs about 132 KB at a
   head size of 256, where a block may have 99 KB: it needs the queries out of shared memory.
   *Built and measured 2026-11-30 ("Lever 3" below): the registers bound it before the shared
   memory does, so the shape is two blocks per item that merge across the blocks. It is slower
   than two items of the 48 shape up to 16 384 to 65 536 cells with quantized K and V: not taken.*
4. **27B: the codebook i-quants in a device layout** (#18, the first lever). IQ3_S, IQ3_XXS,
   IQ2_S and IQ2_XS run on the decode kernels of the file's layout: 77 % of the RTX 3060's
   bandwidth at one row, and two launches of 8 rows above 8 (1.4 to 2.5 ms at one row, 5.3 to 8.2
   at 16, on the RTX 3060). In the device layout they would take the few-row kernels: about 0.4
   ms of a decode step and 3 to 4 ms of a 16-row step on the RTX 3060, and the prompt's tile
   kernels of the file's layout (27 / 33 ms of a 512-row step).
5. **Prompts: the RTX 3060's tile kernels and prompt attention** (#15). The RTX 3060 bounds the
   prompt (the RTX 4070 waits a third of every step); its prompt attention is 63 ms of a 512-row
   step at 32 k cells against the RTX 4070's 48, the weights 31 to 35 of 51.2 TFLOPS.
   *Built and measured 2026-11-30 ("Lever 5" below): the prompt kernel's tiles may take pieces
   for seven waves of its blocks where that is worth it.*
6. **Gaps between launches**: 1.3 ms (RTX 4070) and 2.7 to 4.2 ms (RTX 3060) of every step of
   the 27B; Flash-Next's host takes 18 ms to enqueue a step of 22 ms. CUDA graphs or a step that
   overlaps the host's work with the device's (#18).
   *Measured 2026-11-29 ("Lever 6" below): the host is behind neither model; the 27B's steps of
   up to 16 rows run as CUDA graphs, 0.7 to 1.0 ms a step faster (3 %); Flash-Next's layers as graphs
   stood still in the driver and are not taken.*
7. **27B: the recurrent layers in windows**: the delta rule and the convolution grow from 0.6 to
   2.0 ms between one row and 16 (window and commit), the convolution's window kernel 4 times.
8. **The MTP chain**: 1.7 ms a link where its bytes take 1.28 ms at the RTX 4070's bandwidth (75
   %), 6.3 ms of a 35 ms step with drafts, while the RTX 3060 idles.

Done on the branch (`kernel/few-rows-pass`): the few-row kernels at 9 to 16 rows and the tile
conversion (the tables above): the 27B's step of 16 rows from 2.21 to 1.67 times one row with
every matrix in the device layout and from 2.30 to 1.76 with the measured layouts at 1 000
cells, 2.22 to 2.05 at 32 768; one row and windows of up to 9 rows unchanged. The experts' decode
kernels for 1, 2 and 4 rows: a quarter of the experts' time of a decode step of Flash-Next on
both cards (the bench above).

## Lever 1: the experts' decode kernels (2026-11-29, #18)

What changed (`kernels.md`, "Experts in every weight type"): the down kernel of Q2_0 multiplies
its codes in their 2-bit fields with a lane per block of a row (`ares_expert_down_fields_q2_0`);
gate and up of IQ2_XXS and IQ1_M take a whole row per group of lanes; the router writes its
groups with prefix sums over the block. The bits of a row are the same alone and in a batch, the
route record is the same bit for bit; the down products are summed in another order than before.

The numbers below were taken again after review (2026-11-29 afternoon) as alternating runs at a
1-minute load below 1.5: the first ones had started at loads up to 2.3, and their before and
after columns came from two different pairs of runs. The test machine's RTX 4060 Ti (Ada, 288
GB/s, the file there UD-Q4_K_XL) is measured beside the two local cards.

**The layer** (`expert_layer_bench`, Flash-Next IQ2_XS, every pick in a slot; microseconds a
layer for the experts, the median of 4 runs of main 0a8ffef5 and 4 of the branch in turn; loads
0.78 to 0.97 at the start of the local runs, 1.37 to 1.48 on the test machine; the runs of one
build within 1 % of each other but for some cells of IQ2_S at 2 and 4 rows and with the same
experts, which take one of two values up to 6 % apart):

| Layer | rows | experts | RTX 4070 before | after | RTX 3060 before | after | RTX 4060 Ti before | after |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| blk.0, IQ2_S / Q2_0 | 1 | 10 | 53.5 | 42.7 | 102.4 | 71.0 | 74.9 | 62.2 |
| | 2 | 20 | 111.1 | 76.4 | 182.4 | 123.9 | 137.6 | 116.4 |
| | 4 | 34 | 178.4 | 122.0 | 345.4 | 211.4 | 250.7 | 196.0 |
| | 8 | 64 | 359.9 | 226.2 | 789.5 | 472.9 | 538.5 | 361.4 |
| | 8, the same 10 experts | 10 | 127.7 | 97.7 | 249.3 | 176.6 | 156.6 | 112.1 |
| blk.1, IQ2_XXS / Q2_0 | 1 | 10 | 47.6 | 39.0 | 95.2 | 58.3 | 69.5 | 56.2 |
| | 2 | 18 | 90.5 | 60.5 | 169.4 | 97.4 | 115.8 | 94.8 |
| | 4 | 37 | 199.2 | 114.5 | 403.8 | 193.5 | 256.6 | 187.8 |
| | 8 | 74 | 431.1 | 238.2 | 945.0 | 437.4 | 601.5 | 374.5 |
| | 8, the same 10 | 10 | 130.1 | 84.7 | 257.7 | 150.7 | 159.7 | 98.5 |
| blk.8, IQ1_M / Q2_0 | 1 | 10 | 53.0 | 41.0 | 98.2 | 62.2 | 69.8 | 54.8 |
| | 2 | 20 | 113.5 | 77.0 | 208.3 | 128.0 | 134.8 | 107.1 |
| | 4 | 40 | 224.1 | 143.3 | 440.9 | 245.3 | 286.1 | 209.0 |
| | 8 | 68 | 416.8 | 252.1 | 878.8 | 440.6 | 577.0 | 360.6 |
| | 8, the same 10 | 10 | 144.0 | 98.0 | 277.2 | 165.4 | 171.4 | 107.1 |

The router of a layer (median, one row / eight): RTX 4070 26.9 / 37.4 -> 22.5 / 31.5 us, RTX 3060
41.8 / 54.1 -> 35.3 / 45.2, RTX 4060 Ti 25.4 / 39.2 -> 21.6 / 33.5. 48 layers of blk.0 with the
router, enqueued whole: RTX 4070 3.86 to 3.88 -> 3.13 to 3.14 ms at one row, 19.12 to 19.23 ->
12.28 to 12.82 at eight; RTX 3060 6.92 to 6.93 -> 5.08 to 5.09 and 40.58 to 40.98 -> 25.09 to
25.30; RTX 4060 Ti 4.97 to 5.16 -> 4.19 and 27.94 to 28.01 -> 19.18 to 19.19. A layer's experts
and router now read at 252 -> 312 GB/s (one row) and 255 -> 381 to 398 (eight) on the RTX 4070
(of 479), 141 -> 192 and 120 -> 194 on the RTX 3060 (of 341), 196 -> 233 and 175 -> 255 on the
RTX 4060 Ti (of 288).

**Each choice by itself** (the same bench, 3 runs of each in turn, loads 0.98 to 1.08 here and
1.18 to 1.39 on the test machine; median us):

- *The whole-row form of gate and up* (commit ac07aeea against its parent, and the final tree
  against the same tree without the form; both pairs agree within 1 %): IQ2_XXS 38.6 -> 38.9 on
  the RTX 4070 at one row, 66.2 -> 58.0 on the RTX 3060, 57.1 -> 56.2 on the RTX 4060 Ti; at 2 to
  8 rows 4 to 16 %, 15 to 25 % and 1.4 to 14 % faster; IQ1_M 44.0 -> 41.0, 69.2 -> 61.8 and 56.9
  -> 54.8 at one row, 8 to 13 %, 13 to 19 % and 6 to 15 % at 2 to 8 rows. IQ2_S is unchanged (it
  keeps the plain form). The one row where the form is not faster, IQ2_XXS with all ten experts
  on the RTX 4070, is 0.8 % slower; with the 4 or 6 experts of a layer the RTX 4070 computes in
  the model (the micro bench, random weights) its gate and up are 17 to 20 % faster (12.7 ->
  10.1 and 16.2 -> 13.4 us).
- *3 rows a lane in the down kernel of Q2_0 for 8 rows* (against 2): with the rows' experts all
  different 0.4, 0.6 and 0.6 % slower on the RTX 4070, 0.6, 0.3 and 0.1 % on the RTX 3060, the
  same on the RTX 4060 Ti; with the same 10 experts 0.7 to 1.2 %, 3.7 to 4.3 % and 2.7 to 3.0 %
  faster.
- *The router* (the only change for the types of the UD files; RTX 4060 Ti, UD-Q4_K_XL, 3 runs of
  each in turn): 25.5 / 39.2 -> 21.6 / 33.5 us; the experts of a Q4_K / Q5_1 layer 126.3 ->
  122.6 us at one row and the same at 2 to 8 rows (243.4, 402.3, 734.0), of a Q5_K / Q8_0 layer
  the same at every row count (152.3, 312.3, 596.8, 1051.0); 48 layers 7.80 -> 7.43 ms at one
  row, 37.34 -> 37.13 at eight.

**Decode end to end** (`qwen4exp_run --decode-at 1000 --breakdown --windows 1,2,4,8`, both
cards, `--ram-gib 8`, the split pinned with `--spread tensor --mixer 0 --core-share 0.749
--shared worker`, so no role trial ran; four rounds of main and the branch in turn, loads 0.93 to
1.47 at the start; ms per step, median of 64, the four rounds in order):

| | before | after |
| --- | --- | --- |
| decode at 1000 | 20.52, 20.94, 20.74, 20.11 | 23.49, 21.30, 17.82, 18.87 |
| its steps that missed only into RAM or the CPU | 16.44, 16.66, 16.25, 16.55 | 15.99, 15.43, 15.32, 15.32 |
| decode at 1064 | 21.64, 21.11, 20.72, 19.55 | 26.08, 20.78, 23.15, 20.18 |
| its steps that missed only into RAM or the CPU | 17.16, 17.30, 17.14, 17.24 | 16.94, 16.05, 16.52, 16.14 |
| window of 1 row | 19.73, 20.01, 20.74, 20.84 | 21.89, 19.38, 20.59, 24.49 |
| 2 rows | 34.60, 33.99, 40.06, 32.22 | 35.02, 29.70, 29.15, 32.72 |
| 4 rows | 41.70, 42.55, 40.50, 44.00 | 53.75, 38.40, 39.63, 40.22 |
| 8 rows | 63.96, 63.79, 67.31, 64.14 | 76.90, 59.34, 58.56, 66.40 |
| RTX 3060's experts at 8 rows | 26.56, 27.15, 28.71, 27.58 | 34.20, 22.14, 21.32, 27.69 |

A step's median moves with the tiers: the experts a step finds outside its slots (5 to 14 here)
and whether one of them comes from the file (most steps) differ from run to run, and the
branch's down kernel sums in another order, so the model writes another text and meets other
misses. What moved the same way in every round is the median of the steps whose misses came
only from RAM or the CPU: 16.50 -> 15.38 ms at 1000 (-7 %) and 17.20 -> 16.33 at 1064 (-5 %),
the two sets of four not overlapping. The other rows change by less than their spread; the
branch's first round is slower everywhere, its RTX 4070's mixers included (46.4 ms against
37.5 to 39.5 in the other rounds, kernels the branch does not touch), so a disturbance of the
machine and not the change. A step of the device time per kind counts what the kernels wait for
too (misses, the other card), which is why the experts' device time at 8 rows spreads as much.
The RTX 3060 alone (`--devices 1`, two rounds): decode at 1000 47.76 and 45.85 before, 44.64 and
47.63 after; windows of 8 rows 193.2 and 205.4 before, 187.5 and 170.6 after (80 to 140 experts
a step on the CPU bound it).

Those four pairs started at loads that do not overlap (main 1.34 to 1.47, the branch 0.93 to
1.32), and the steps whose misses came from RAM or the CPU are the part of a step the host's
load moves most. Three more pairs, both builds started below 1.2 (main 0.89 to 1.09, the
branch 1.04 to 1.14; `qwen4exp_run` with the unload time below), give the same: those steps
16.38, 16.45, 16.40 -> 15.23, 15.39, 15.30 ms at 1000 (-6.7 %) and 17.29, 17.17, 17.41 ->
16.22, 15.96, 16.09 at 1064 (-6.9 %), medians of 4 to 21 of the 64 steps; windows of 8 rows
65.7, 70.8, 67.2 -> 59.4, 61.3, 62.6 (the RTX 3060's experts 28.7, 32.0, 29.1 -> 21.7, 23.1,
25.7); the median step at 1000 (19.7 to 20.9 -> 19.8 to 20.3) and the windows of 1, 2 and 4
rows within their spread.

So a layer's experts are 17 to 54 % faster on every card, and a step of Flash-Next at one
row about 1 ms (6 to 7 %) where it does not wait for the drive; the profile's 25 % is not
reached, since the rest of a step is the tiers' misses and the RTX 4070's mixers.

**The test machine** (RTX 4060 Ti 16 GB, Flash-Next UD-Q4_K_XL, one card, three rounds each in
turn, loads 0.94 to 1.49): only the router changes for its types. Decode at 1000 with
`--ram-gib 40` 47.10, 44.85, 44.70 before, 44.78, 44.65, 43.87 after; windows of 8 rows 130.6,
126.5, 128.2 and 131.2, 124.9, 127.0. With `--ram-gib 16` 75.69, 76.48, 73.61 and 78.92,
78.00, 72.86; windows of 8 rows 258.7, 261.0, 242.2 and 243.8, 262.9, 238.1. The router's
0.2 ms a step does not show above the spread of 155 to 220 experts a step outside VRAM.

**Costs.** No VRAM for data. The fat binary of the experts' kernels is 9.8 MiB against 9.0
(both classes; a device loads its own). Opening the model: two cards with the split pinned 3.4
to 4.1 s before and 3.3 to 4.2 after (the four rounds above); the RTX 3060 alone 3.7 and 3.8 s
before and 4.6 and 4.6 after in these runs, 4.5 and 3.5 before and 3.4 and 4.3 after in the
morning's (uploads 2.0 to 2.5 s in all); the RTX 4060 Ti 4.1 s (`--ram-gib 40`; 7.7 s for the first
run of the day) and 2.2 s (16) before and after. No change that shows above the spread.
Closing it (the session dropped, as an unload does; `qwen4exp_run` prints it now): two cards
with the split pinned, `--ram-gib 8`, 0.75 to 0.76 s before and 0.75 to 0.77 after.

**The output.** Every expert test of `ares-cuda` and every qwen4exp suite pass on both local
cards and on the RTX 4060 Ti. Against the CPU reference on the made-up model of
`qwen4exp_device`, main and the branch have the same error: every layer's experts 1.48e-2 and
1.26e-2 relative RMS, the logits 1.29e-1 and 1.30e-1. One test judged where two replies part
more strictly than that error allows: `drafts_change_no_token_in_any_placement`, whose replies
alone and next to another sequence part at token 6 with the branch (the reference has the two
tokens 0.098 of the RMS apart) and at token 93 on main (0.002); it now judges the fork by the
near-tie bound the rest of its file uses (0.13 of the RMS). The test now also asks the device
for its own probabilities, alone and next to the other sequence (main with the same test, three
rounds each): both builds write the same first six tokens; at token 6 the branch has 33 at
-2.010 and 11 at -2.210 alone (0.20 nats apart, so no tie of a few ULP), and in a step of two
rows the row moves by 0.15 nats (11 at -2.084, 33 at -2.161), where the six rows before it move
by up to 0.005, on main as on the branch, and main's row 6 by 0.0005. Main's largest such move
is 0.049 (token 19), and its fork at token 93 is 0.001 to 0.004 apart on the device. Whether
the two rows share their steps depends on when the second request comes: for some requests
they do not, and then the replies do not part. The expert kernels give a row the same bits alone and in steps of 2, 3, 4 and 8
rows, at the widths of that model too (`a_row_gets_the_same_bits_alone_and_in_a_batch`), so the
move comes from the rest of the step and is amplified there; that it is a router's pick that
flips is likely but not shown. Alone, the branch writes the reference's most likely token at
token 6 (33), main does not.

**What is left.** The types of the UD files (Q4_K, Q5_K, Q5_1 and Q8_0) got no kernel of their
own in this pass: only the router changed for them. Gate and up of IQ2_S (34 of the 48 layers) are three quarters of a layer's
experts' time; on the RTX 3060 at one row they are bound by their grid (200 blocks of 8 warps, 168
resident) and per-warp latency, and none of the forms tried won on every card. The router's logits
(f32, 64 blocks for 512 x 2560): 14 us on the RTX 4070 and 23 on the RTX 3060 for 5.2 MB, where a
split of the inner width would change the logits' bits. As down, Q8_0 (UD-Q4_K_XL's and
UD-Q5_K_XL's) gains in a kernel of Q2_0's layout at 8 rows (the micro bench: 458 -> 393 us on the
RTX 3060, 304 -> 284 on the RTX 4070; from 1 % slower to 5 % faster at 1 to 4 rows), and Q5_1 on the
RTX 3060 (43.4 -> 40.9 at one row, 426 -> 324 at eight) but not on the RTX 4070 (28.6 -> 30.1 at one
row): a choice per device that is not built.

## Lever 1, the rest (2026-11-29, #18)

What changed (`kernels.md`, "Experts in every weight type", *Measured per device*): the router
ranks only the experts that can be picked and takes a warp per expert for its logits (the same
picks and logits, bit for bit); gate and up of IQ2_S, Q4_K and Q5_K have a second shape (4 warps
of 8 values, at one row held to 64 registers), down of Q5_1 and Q8_0 a kernel in rows; which of
them runs is measured when a part opens, on 8 of the model's experts, per number of rows for gate
and up (up to 4 rows), once for all numbers of rows for down.

**The probe, and what it measured wrong first.** Three earlier probes chose against the layer:
rows that shared half their experts and too few slots (a step of 8 rows read 21 to 45 experts,
many twice: down in rows looked 25 % faster at 8 rows and was slower), random weights (IQ2_S
decodes at another speed on them), and the L2 cache (the two kernels took turns over the same
40 MB of slots on a 32 MB cache; the bench's 4 copies of one row's experts are 60 MB). The probe
now reads its steps from memory as a model does (each timed run after twice the L2 cache's bytes
are written, a group's experts scattered over the slots, bursts of 12 layers), and
`expert_layer_bench` prints every form on copies of the layer's experts that span four times the
L2 cache. At 8 rows the second shape's kernel (115 registers) ran 4 % faster than the first over
192 MB of slots and 8 % slower over 384 MB, the first shape the same over both; a model's slots
span gigabytes, so the second shape is not offered at 8 rows.

**The layer on the RTX 4060 Ti** (`expert_layer_bench`, main ae4c72b7 and 01b7814f in turn, 2 runs
each for IQ2_XS and 1 for UD-Q4_K_XL, loads 1.39 to 1.47 at the start; UD-Q5_K_XL's Q6_K layer
from the run of a4e56fcf, whose kernels and choice for it are the same, loads 1.23 to 1.44;
microseconds of a layer's experts, median; the forms are the bench's cold copies):

| Layer | rows | main | branch | change | the choice |
| --- | ---: | ---: | ---: | ---: | --- |
| IQ2_S / Q2_0 | 1 | 62.5 | 62.2 | -0.6 % | first (second 58.5 against 62.3 in the forms; the probe saw them equal) |
| | 2 | 116.8 | 116.7 | -0.1 % | first (second 110.2 against 116.5; the probe saw it 1.8 % faster, under its margin) |
| | 4 | 196.1 | 185.6 | -5.4 % | second |
| | 8 | 361.3 | 361.9 | +0.2 % | first (runs 360.0 to 362.6 and 360.8 to 362.9) |
| | 8, the same 10 experts | 112.1 | 112.5 | +0.4 % | first |
| IQ2_XXS / Q2_0 | 1 / 2 / 4 / 8 | 56.2 / 94.8 / 187.9 / 374.8 | 56.3 / 95.0 / 188.4 / 376.1 | +0.2 to +0.3 % | no choice: main's SASS |
| IQ1_M / Q2_0 | 1 / 2 / 4 / 8 | 54.8 / 107.1 / 209.4 / 362.0 | 54.8 / 107.2 / 209.9 / 363.5 | 0 to +0.4 % | no choice: main's SASS |
| Q4_K / Q5_1 | 1 | 122.8 | 117.6 | -4.2 % | down in rows |
| | 2 | 243.7 | 231.7 | -4.9 % | |
| | 4 | 401.3 | 392.2 | -2.3 % | |
| | 8 | 733.6 | 737.1 | +0.5 % | (the forms: 737.8 against 737.0) |
| | 8, the same 10 | 164.6 | 147.3 | -10.5 % | |
| Q5_K / Q8_0 | 1 / 2 / 4 / 8 | 152.3 / 312.3 / 596.7 / 1051.0 | 151.5 / 299.0 / 595.6 / 1055.3 | -0.5 / -4.3 / -0.2 / +0.4 % | down in rows |
| | 8, the same 10 | 172.1 | 167.0 | -3.0 % | |
| Q6_K / Q8_0 | 1 / 2 / 4 / 8 | 168.8 / 344.4 / 662.5 / 1165.4 | 168.0 / 331.6 / 666.8 / 1170.9 | -0.5 / -3.7 / +0.6 / +0.5 % | down in rows |

The gate and up and down kernels of IQ2_XXS and IQ1_M compile to main's SASS (all 236 of main's
gate and up and down kernels compared with cuobjdump, sm_86); their 0.2 to 0.4 % are what the
branch's bench process does before those layers (the probe's and the forms' allocations), not a
kernel. Down in rows is one kernel for every number of rows (a row keeps its bits alone and in a
batch), so at 8 rows of Q5_1 and Q8_0 it costs 0.4 to 0.5 % for 2 to 10 % at 1 to 4 rows and
with shared experts: the probe of this run took it within 1 % of the template's at one number of
rows. Since review 1 it takes it only where the layer is slower with it at no number of rows, and
times down in the layer (below); this card has not been measured with that probe.

**The layer on the local cards** (the same bench, main and 01b7814f in turn, 5 runs each, loads
1.19 to 1.37 at the start; microseconds of a layer's experts, median): the probe keeps the first
shape of IQ2_S at every number of rows on both cards, so their kernels are main's.

| Layer | rows | RTX 4070 main | branch | RTX 3060 main | branch | the second shape in the forms (4070 / 3060) |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| IQ2_S / Q2_0 | 1 | 42.7 | 42.7 | 71.0 | 70.9 | 42.4 / 74.7 |
| | 2 | 76.1 | 75.2 | 122.8 | 122.7 | 72.6 / 135.4 |
| | 4 | 119.9 | 119.9 | 210.2 | 210.2 | 120.2 / 251.5 |
| | 8 | 226.5 | 226.6 | 468.1 | 468.1 | (not offered) |
| | 8, the same 10 | 96.5 | 96.4 | 175.4 | 175.4 | |
| IQ2_XXS / Q2_0 | 1 / 2 / 4 / 8 | 38.9 / 60.5 / 114.4 / 237.7 | 38.9 / 60.5 / 114.7 / 238.6 | 58.0 / 97.0 / 192.8 / 435.4 | 57.9 / 97.0 / 192.8 / 435.3 | |
| IQ1_M / Q2_0 | 1 / 2 / 4 / 8 | 41.0 / 77.0 / 143.1 / 252.0 | 40.9 / 77.0 / 143.4 / 252.8 | 62.0 / 127.5 / 244.4 / 438.8 | 61.9 / 127.5 / 244.3 / 438.8 | |

On the RTX 3060 the second shape is slower at every number of rows, also held to 64 registers so
that one row's 200 blocks are one wave (the micro bench: 52.0 against 49.6 us at one row): the
grid was not what bounds gate and up of IQ2_S there. On the RTX 4070 the forms have it 3 % faster
at 2 rows (72.6 against 75.1 us), but the probe measures it 3 % slower (50.6 to 50.9 against 49.1
to 49.3 us, and at one row 33.2 to 33.3 against 32.0 to 32.2, in all five runs): there the probe
ranks the two shapes the other way round from the bench's cold forms, which is evidence that the
probe's slots do not stand for a model's. The router of a layer: RTX 4070 22.5 -> 13.6
us at one row, 31.5 -> 25.0 at eight; RTX 3060 35.3 -> 22.7 and 44.8 -> 34.5; 48 layers of blk.0
with the router, enqueued whole: RTX 4070 3.12 to 3.14 -> 2.70 ms and 12.31 to 12.94 -> 12.04 to
12.45; RTX 3060 5.09 -> 4.27 to 4.49 and 24.92 to 25.17 -> 24.54 to 24.64.

The router of a layer: 22.6 -> 12.6 us at one row and 33.6 -> 26.0 at eight on the RTX 4060 Ti
(the bench's router weights stay in its L2 cache, so this is the selection and the launch shape);
48 layers of blk.0 with the router, enqueued whole: 4.20 to 4.26 -> 3.59 ms at one row, 19.18 to
19.20 -> 18.74 to 18.86 at eight; UD-Q4_K_XL 7.45 -> 6.71 and 37.02 -> 36.82.

**Decode, Flash-Next IQ2_XS on both local cards** (`qwen4exp_run --ram-gib 8 --devices 0,1 --spread
tensor --mixer 0 --core-share 0.749 --shared worker --decode-at 1000 --breakdown --windows
1,2,4,8`, main and 01b7814f in turn, 2 pairs, each run started below a 1-minute load of 1.5, 1.17
to 1.49; ms per step): decode at 1000 20.39, 20.38 -> 19.95, 20.10; the steps whose misses came
from RAM or the CPU only (median) 15.74, 15.55 -> 15.12, 15.33; at 1064 20.70, 23.49 -> 20.52,
20.41; a window of one row 19.10, 18.64 -> 18.51, 17.76. Windows of 2, 4 and 8 rows move with the
tiers' misses and the RTX 4070's mixers (28.8, 29.1 -> 28.5, 36.3; 54.5, 40.3 -> 41.8, 39.0;
58.6, 61.5 -> 73.6, 56.0, where the 73.6 is the RTX 4070's mixers at 46.2 ms, a kernel the branch
does not touch). Open 4.5, 3.1 -> 3.2, 3.2 s; close 0.73, 0.73 -> 0.77, 0.73 s.

The RTX 3060 alone (`--devices 1 --ram-gib 8 --windows 1,8`, 2 pairs, loads 1.39 to 1.48; 83 to
143 experts a step outside the slots): decode at 1000 46.65, 48.03 -> 48.45, 45.57 ms; a window of
one row 49.08, 40.99 -> 40.44, 47.59; of 8 rows 185.2, 174.7 -> 183.5, 169.8: within the spread of
the misses. Open 4.6, 4.0 -> 5.1, 5.1 s (uploads 2.5 to 2.7 s in all four; the probe of IQ2_S on
this card takes 45 to 68 ms in the bench, so most of the difference is not the probe; two runs
each do not settle it); close 0.51 s in all four.

**Decode, RTX 4060 Ti, UD-Q4_K_XL** (`qwen4exp_run --devices 0 --decode-at 1000 --breakdown
--windows 1,8`, main and 10a088d3 in turn, 2 pairs each; every run started below a 1-minute
load of 1.5, 1.30 to 1.47; 10a088d3 makes the same choices for these types as the final tree but
for a second shape of Q4_K at 2 rows that its forms have equal; ms per step):

| `--ram-gib` | | decode at 1000 | RAM or CPU misses only (median) | window of 1 | window of 8 | the device's experts at 8 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 40 | main | 45.10, 45.96 | 40.36, 40.24 | 47.55, 48.73 | 128.09, 132.46 | 73.58, 75.93 |
| | branch | 44.35, 46.23 | 38.40, 39.88 | 45.88, 44.75 | 124.19, 124.47 | 69.49, 69.97 |
| 16 | main | 83.87, 76.73 | | 88.80, 82.22 | 284.33, 266.61 | 247.00, 217.24 |
| | branch | 75.37, 82.55 | | 85.16, 78.25 | 270.21, 265.15 | 216.96, 207.23 |

Most steps wait for the CPU's share of 150 to 190 misses a step; where they do not, a step is
about 1 ms (2 to 5 %) faster, and windows of 8 rows 3 to 6 %. Open: 4.1 -> 4.4 to 4.9 s at 40 GiB,
2.2 -> 2.5 to 2.6 s at 16 GiB (main's first run of each was from a cold page cache: 8.4 and 7.0 s):
10a088d3's probe of the file's three shapes, 70 to 100 ms each, and the 24 experts it reads.
Close: 0.50 and 0.39 s, unchanged. In the final tree the probe takes longer (bursts of 12 layers,
the L2 cache written before each timed run): 67 ms for IQ2_XS's one probed shape, 150 and 195 ms
for UD-Q4_K_XL's Q4_K / Q5_1 and Q5_K / Q8_0 (`expert_layer_bench`, RTX 4060 Ti), so about half a
second more at the open of a UD file with three probed shapes; not measured in a decode run.

**Review 1: the UD files' layers on the local cards, and down timed in the layer** (2026-11-30).
No UD file fits here (UD-Q4_K_XL is 111 GB, the line 2 MB/s), so `expert_layer_bench` ran on
files of one layer each, fetched by HTTP ranges from `unsloth/Qwen3.8-Flash-Next-GGUF` at f5d175de:
the layer's router and its first 32 experts of each matrix, which stand for all 512 (expert e is
expert e mod 32; these types decode at a speed that does not depend on which weights a block
holds, and the probe reads experts 0 to 7 of the file as a load does). UD-Q4_K_XL has three
shapes, Q4_K / Q5_1 (43 layers, blk.0), Q4_K / Q8_0 (4, blk.4) and Q5_K / Q8_0 (1, blk.2);
UD-Q5_K_XL Q5_K / Q8_0 (47) and Q6_K / Q8_0 (1, blk.2).

- The probe of down alone was wrong at 8 rows: its 12 layers took turns over the same 66
  experts, whose down matrices (40 to 60 MB) the L2 cache largely held from one layer to the
  next, where a model's gate and up read over them in between. It had the kernel in rows 11 to
  13 % faster at 8 rows on the RTX 4070 (the bench's cold forms: 2.5 to 5.5 %) and 2 to 4 % on
  the RTX 4060 Ti (the forms: 0.1 to 0.2 % slower, the main table 0.4 to 0.5 %). Timed after
  gate and up, as a layer runs, it measures 4.2 % (Q8_0) and 4.3 % (Q5_1) faster on the RTX 4070
  and 10 to 13 % slower on the RTX 3060 (the forms: 11 %).
- Down in rows is now taken only when the layer is slower with it at no number of rows, with no
  tolerance for the probe's noise; from 8 rows down, and the probe stops at the first number of
  rows where it is slower. On the local cards no UD shape takes it: on the RTX 3060 it is 10 to
  12 % slower at 8 rows (the forms: Q5_1 819.7 against 737.0 us, Q8_0 1019.3 against 921.3),
  on the RTX 4070 slower at 1 to 4 rows for Q5_1 (+1 to +3 %) and equal at 1 to 4 rows for
  Q8_0 (0.1 % slower at one), faster only at 8 (-2.5 %).
- The second shape of Q4_K and Q5_K is taken at one row on both cards: on the RTX 4070 -5.9 %
  (Q4_K / Q5_1), -5.0 % (Q4_K / Q8_0), -6.8 % (Q5_K / Q8_0) for the layer against main, on the
  RTX 3060 for Q4_K -0.4 and -1.5 %.

The layer (`expert_layer_bench`, main ae4c72b7 and fe17572d in turn, 3 runs each, loads 1.02 to
1.46 at the start; microseconds of a layer's experts, median):

| Layer | rows | RTX 4070 main | branch | RTX 3060 main | branch |
| --- | ---: | ---: | ---: | ---: | ---: |
| Q4_K / Q5_1 | 1 | 75.1 | 70.7 (-5.9 %, second shape) | 102.4 | 102.0 (second shape) |
| | 2 / 4 / 8 | 134.8 / 229.2 / 468.4 | 135.5 / 230.3 / 471.1 | 196.5 / 345.1 / 732.1 | 196.7 / 345.1 / 732.1 |
| | 8, the same 10 | 143.1 | 143.1 | 243.3 | 243.5 |
| Q4_K / Q8_0 | 1 | 85.9 | 81.6 (-5.0 %, second shape) | 116.9 | 115.2 (-1.5 %, second shape) |
| | 2 / 4 / 8 | 157.1 / 266.4 / 484.5 | 157.9 / 267.7 / 486.7 | 223.5 / 381.5 / 727.0 | 223.6 / 381.5 / 726.6 |
| Q5_K / Q8_0 | 1 | 97.1 | 90.5 (-6.8 %, second shape) | 129.6 | 128.1 |
| | 2 / 4 / 8 | 174.6 / 344.4 / 625.3 | 175.2 / 345.7 / 627.1 | 247.4 / 492.4 / 920.2 | 247.6 / 492.3 / 920.1 |
| Q6_K / Q8_0 | 1 | 110.8 | 109.0 | 144.3 | 141.9 |
| | 2 / 4 / 8 | 194.5 / 383.9 / 693.5 | 194.9 / 391.5 / 694.8 | 276.9 / 559.7 / 1016.1 | 277.0 / 559.6 / 1017.3 |

At 2 to 8 rows both run main's kernels (the first shape and the template's down; main's SASS),
and on the RTX 4070 the branch's bench has them 0.3 to 0.6 % slower, once 2.0 % (Q6_K / Q8_0 at 4
rows); at one row Q6_K / Q8_0 on both cards and Q5_K / Q8_0 on the RTX 3060 run main's kernels
too and measure 1.2 to 1.7 % faster. That is the bench process: `expert_layer_bench --plain` (no probe, no forms, what main's
bench allocates) on the same layers, main and the branch in turn 3 times (loads 1.13 to 1.29),
gives main's numbers within 0.1 % on both cards, the 4 rows of Q6_K / Q8_0 384.0 against 384.0,
and two cells 0.6 and 0.7 % faster. The router of a UD layer: 22.4 -> 13.4 us at one row on the
RTX 4070, 33.7 -> 22.7 on the RTX 3060; 48 layers with the router, enqueued whole, at one row
4.83 -> 4.04 ms (RTX 4070) and 6.52 to 6.66 -> 5.90 (RTX 3060) for Q4_K / Q5_1.

The probe takes 119 to 182 ms per UD shape on these cards (145 and 167 to 176 ms on the RTX 3060
for Q4_K / Q5_1 and Q5_K / Q8_0), about 0.45 s for UD-Q4_K_XL's three shapes, and 33 (RTX 4070)
and 55 ms (RTX 3060) for IQ2_XS's IQ2_S, which no longer times down (45 and 68 ms before). Open of
Flash-Next IQ2_XS on the RTX 3060 alone (`--devices 1 --ram-gib 8`, main and fe17572d in turn 4
times, loads 1.32 to 1.49): 4.6, 4.0, 4.6, 4.2 -> 4.6, 4.2, 10.4, 4.2 s (the 10.4 s had its dense
upload at 8.8 s, a part the branch does not touch; the others 2.3 to 2.8 s); both cards, split
pinned, 2 pairs: 5.0, 3.2 -> 3.4, 3.3 s. Close 0.53 to 0.58 -> 0.53 to 0.59 s and 0.76, 0.81 ->
0.76, 0.78 s. So the 4.0, 4.6 -> 5.1, 5.1 s of the decode runs above were their spread.
Not measured yet: the RTX 4060 Ti with this probe, and the open and decode of a UD file with it
(the test machine was off).

## Lever 6: the host and the gaps between launches (2026-11-29, #18)

The profile read the host as a bound in two places: Flash-Next's host "takes 18 ms to enqueue a
step of 22 ms", and the 27B's devices idle 1.3 ms (RTX 4070) and 2.7 to 4.2 ms (RTX 3060) a step,
with 1.3 to 1.7 ms between two steps in a trace. Measured without a tracer the host is behind
neither. What is left is the device's own time between two kernels, which CUDA graphs take
(`overview.md`, "Steps of few rows run as CUDA graphs").

**Flash-Next: where the host's time of a step goes.** `qwen4exp_run` splits it now (the flow
counts the layers' launches, the store's work and the wait for the lead; the session the step's
beginning, the wait for the head and the end). Both cards, `--ram-gib 8`, decode at 1 000 cells,
ms per step (start loads 1.4 to 1.5): the beginning 0.02, the launches 2.2 (one thread for both
parts; the runtime has a thread per device), held back by the lead of six layers 3.7, the wait
for the head 2.8 to 2.9, the end 0.40 to 0.47; the store's work, 12 to 16 ms, is served inside
those waits (route records handed over, reads and copies polled). The "enqueue" of 18 ms was the
host waiting behind the lead: it is ahead of the devices. A hit never waits for the host (the
expert kernels read the slot table themselves), so the host is in a step's path only between two
steps and for a miss. What bounds the step (main, the same runs): steps that missed nothing 15.1
to 15.8 ms, steps whose misses came from RAM or the CPU only 15.3 to 15.4 ms (16 to 28 % of the
steps), steps that read the file 19.4 to 20.4 ms (69 to 83 %); a step waits 5.9 ms for the file
in 2.5 layers and 0.34 ms for the CPU in 4.1. The RTX 3060 alone reads the file in every step
(84 to 95 misses a step) and is bound by it.

**Between two steps.** The store's end of a step ran `promote_hot` over every expert of every
layer and sorted each layer's candidates and members whole: 0.49 to 0.65 ms of the 0.76 to 0.82
ms the end of a step took, while both devices wait (load 7, a probe of the store). It walks the
slots now and passes over the layers where nothing can change (`experts.md`, "Promotions").
The store's end of a step, the old pairing (with the split of the host's time) and the new in
turn, both cards, decode and windows of 4 and 8 rows (start loads 1.43 to 1.47): 0.515, 0.626,
0.706 and 0.550, 0.590, 0.695 ms -> 0.147, 0.244, 0.243 and 0.156, 0.228, 0.241 ms. The steps'
medians do not show it above their spread, which the misses make: two cards, main / the change,
alternating (start loads 1.1 to 1.5), decode at 1 000 18.86, 18.30 / 18.47, 19.46 ms, its steps
with misses from RAM or the CPU only 15.44, 15.29 / 15.30, 15.23; windows of 8 rows 52.86, 55.09
/ 66.51, 67.98 in one pair of rounds, and old pairing / change / main 59.72 / 56.32 / 57.73 and
58.34 / 55.45 / 57.16 in the two rounds after.

**The 27B between two steps** (`qwen35_run --engine 1 --no-profile`, the production split, three
requests of 300 tokens, start load 1.48): 41.0 tokens/s, a step 24.40 to 24.43 ms at the median,
24.39 to 24.42 of it on each device; each device idles 0.011 to 0.019 ms between two steps (90 %
below 0.024), the conductor turns around in 0.003 ms, and the host enqueues a step in 0.94 ms.
The 1.3 to 1.7 ms of the trace were the tracer's (a launch costs 8 us under it).

**What graphs save on a step.** One step of the 27B IQ2_XXS on one card at 1 000 cells,
launched kernel by kernel / its blocks recorded in pieces of graphs / recorded whole into one
graph (`examples/graph_probe.rs`, medians of 8, start load 1.49), ms:

| | 1 row | 8 rows | 16 rows |
| --- | ---: | ---: | ---: |
| RTX 3060 | 36.83 / 35.45 / 35.47 | 73.81 / 72.33 / 72.19 | 150.50 / 149.47 / 149.07 |
| RTX 4070 | 20.81 / 20.13 / 20.14 | 36.15 / 35.44 / 35.32 | 73.09 / 72.14 / 72.24 |

0.95 to 1.27 us less a kernel on the RTX 3060 (on PCIe 3.0 x4) and 0.52 to 0.65 on the RTX 4070, of
1 280 to 1 510 kernels a step. The host records a whole step in 0.39 to 0.51 ms, brings an
instance up to date from it in 0.11 to 0.20 ms and makes a new one in 1.5 to 3.5 ms. An instance
holds about 7 KiB of the device's memory a kernel (`graphmem`, 100 graphs of 25 to 1 300 kernel
nodes on either card: 6.6 to 9.1 KiB a node), so instances are kept by piece and shape, not by
row count.

**The 27B at the production settings** (UD-Q4_K_S, tensor split 0.625 / 0.375, `q5`, main
and the branch in turn, start loads 0.02 to 1.49; `--no-profile`, whose marks would keep the
steps launching). With an instance kept per piece and row count:

| | main | graphs |
| --- | --- | --- |
| decode at 1 000, ms a step | 24.79, 24.77 | 23.91, 23.89 |
| window of 1 row | 24.79, 24.76 | 23.90, 23.89 |
| window of 8 rows | 30.59, 30.38 | 29.40, 29.58 |
| window of 16 rows | 43.15, 41.28 | 39.76, 41.92 |
| `--engine 8` (MTP drafts), a step at the median | 31.19, 31.26, 31.36; 31.15, 31.20, 31.16 | 30.18, 30.23, 30.21; 30.16, 29.60, 30.27 |
| its tokens/s (German, English, code) | 73.6, 80.2, 75.7; 73.8, 79.7, 77.5 | 76.8, 82.4, 80.0; 75.3, 90.6, 78.4 |
| VRAM most held, RTX 4070 / RTX 3060, MiB (windows; drafts) | 9 757 / 5 623; 9 945 / 5 731 | 9 795 / 5 661; 10 147-10 167 / 5 935-5 949 |

The 200 MiB on each card for the instances by row count are why a piece keeps one instance a
shape (up to four) since (two more rounds each, start loads 1.39 to 1.46): decode at 1 000 24.78,
24.77 -> 23.87, 23.90 ms (40.4 -> 41.8 to 41.9 tokens/s), a window of 8 rows 30.49, 30.50 ->
29.44, 29.62, of 16 rows 41.37, 43.29 -> 40.09, 40.95, VRAM 24 to 28 MiB more on each card; with
drafts a step at the median 31.09 to 31.22 -> 30.42 to 30.49 ms
(29.62 once), the devices' time of a verify step 26.05 to 26.09 -> 25.27 to 25.40 ms, tokens/s
72.7, 79.4, 77.8 and 72.7, 79.5, 75.5 -> 75.6, 79.7, 79.8 and 72.2, 82.8, 74.4, VRAM 26 to 28
MiB more on each card. (16 rows and the larger moves of tokens/s go with the layouts measured at
each load: a load that chose others writes another text.) Loading 6.6 to 6.7 s (8.8 to 8.9 s with
the MTP block's runs) either way, 19.3 to 36.9 s for the first load of the files. The output: the fingerprint of fixed steps (285 picks with
their logits' bits, decode, windows, steps of 16 rows) on both cards is main's.

**After the review (2026-11-30).** The bits: the 27B's fingerprint on two cards is the same for
main, the graphs and the same build launching kernel by kernel (`qwen35_run --launches`), with
the layouts fixed both ways (`device`: f63f638aa5da6942, `file`: f4dbe6e12c64a3c1); and
`qwen35_device_runtime` holds the graphs to the launches' bits on one device, the tensor split
(f16 and f32 merges, attention by 1:3) and the layer split, with two sequences at once and
windows of 2 to 17 rows (78 pieces on each device, 9 to 26 of them instantiated). The layouts
fixed (`--layouts device`), main and the graphs in turn (start loads 1.41 to 1.47), ms a step:
decode at 1 000 24.79, 24.78 -> 23.90, 23.89; windows of 1 row 24.75, 24.78 -> 23.90, 23.89, of
8 rows 30.13, 30.11 -> 29.32, 29.26, of 16 rows 39.73, 39.73 -> 38.81, 38.83 (the 41 to 43 ms
before were the measured layouts of each load); VRAM 9 757 / 5 623 -> 9 777 / 5 643 MiB; loading
5.6 s and unloading 0.13 to 0.20 s either way.

The server at the production settings (`prod-ab/session.sh`'s command line: `--context 262144
--parallel 2 --kv q5 --drafters mtp --ram 16G`; bench.py's decode, prompts of 2k to 98k cells
and agent turns, then two requests at once), main and the graphs in turn (start loads 1.38 to
1.85): the copies that accept every draft 248.8 to 251.0 -> 256.2 to 256.7 tokens/s, the decode
after a prompt of 96 000 tokens 111.2, 111.8 -> 113.0, 113.2, the prompts' rates the same (1 181
to 1 191, 1 010 to 1 013 and 717 to 719 tokens/s at 2k to 8k, 32k and 98k), two requests at once
together German 108.0, 106.5 -> 109.7, 107.9, English 110.3, 108.3 -> 111.6, 112.0, code 136.3,
135.2 -> 134.3, 138.2 tokens/s (the texts with drafts move with what was drafted). VRAM most
held with the 98k prompt beside generation 11 489 / 10 127 -> 11 519 / 10 155 MiB (+30, +28).
`/metrics`: 35 332 and 34 694 pieces as graphs, 289 and 308 of them instantiated (0.8 to 0.9 %),
no instantiation failed. Up to the first answer of `/health` 19.6, 16.3 -> 21.2, 19.2 s; the
stop, which writes the prompt cache to the SSD, 133.5, 122.1 -> 172.7, 99.2 s. Every unload of
the graphs warned that 30 and 28 MiB did not come back: the driver keeps destroyed instances'
memory in a pool of the context (`graphtrim.cu`: 310 MiB of 30 instances of 1 300 nodes stayed
out after the destroy and after `cudaDeviceGraphMemTrim`), which goes when the context closes;
the unload now reads NVML after the devices' handles have gone (a check: 1 276 pieces, 58
instantiated, no warning, stopped in 300 ms). The pool also serves the next instance: with the
card full (`graphoom.cu`, each card) the 62nd instance of 1 300 nodes failed out of memory, a new
one was made after the others were destroyed, and the same kernels launched one by one ran.

**Flash-Next's layers as graphs: not taken.** Each layer of a decode step recorded as a graph,
the copies of the route record and the predictions enqueued behind its launch (the router's
event recorded inside the graph, `Event::record_in_graph`): the logits were the launches' bit for
bit on the made-up model on every placement, with misses uploaded and on the CPU. On the real
IQ2_XS on both cards the reading of a context stood still: the host waited inside
`cuGraphInstantiateWithFlags` while both cards spun. A bench (`instblock.cu`: a kernel spinning on a flag
the host sets after 5 s, graphs of 400 kernels kept alive; 2026-11-30, each card): the 21st
instantiation waited 5 021 ms (RTX 4070) and 4 980 ms (RTX 3060), until the kernel ended, the
others 1.3 to 5.6 ms; 200 updates of one instance (0.3 to 2.4 ms) and instantiations of graphs
whose instances were freed before (0.8 to 2.9 ms) never waited. Flash-Next's queued kernels wait for experts the host
brings, so an instantiation inside a step can wait for ever; making it on a thread of its own
while the host served the store did not end the wait. What would: instances made only where no
kernel can wait for the host (between steps, or at load for every shape), or the driver's memory
for graphs grown at load. The 27B's queued kernels need nothing from the host, so its waits
end.

**What is left.** Flash-Next: the graphs above (the gain on its 1 900 kernels a step on two
cards, on the step's path through both, is not measured); the misses from the file, which 70 to
83 % of its steps on two cards wait 5.9 ms for, and every step of the RTX 3060 alone. The 27B:
the MTP chain's links and the sampler outside the pieces. The test machine (RTX 4060 Ti) was not
measured: another agent's A/Bs held it until it switched off, and it was off (21:00 to 08:00)
during the review's round.

## Lever 3: attention for wide windows (2026-11-30, #14)

A decode shape of 96 vectors for windows of 9 to 16 rows (6 query heads per KV head) and of 5 to
8 or 16 (12, Flash-Next), so that the cells are read and decoded once and not twice. **Built,
measured, and left out: it is slower at short histories on every card, and at long ones only
partly faster.** The code is not in the tree; the commits that built it are
`acddf419` to `293b023a` of pull request #117, whose branch is removed after the merge.

*The shape.* Two blocks per item, block `blockIdx.x & 1` one cell group: six warps that share
the 96 vectors (16 each, as in the 48 shape) and two that load and decode, over the 16 cells of
its group of every chunk of 32, so the item reads K and V once. The first block to finish
publishes its state into the item's output rows and a record of 772 bytes; the second waits for
it and merges the two with the arithmetic of the in-block merge, so a vector has the bits of the
other shapes (checked against them, 11 448 rows a card, all 36 pairs of formats). One block is not
possible at the same arithmetic: the accumulators of a decode shape's two cell groups for 96
vectors are 192 KiB, three quarters of a multiprocessor's registers, and the queries in shared
memory make it 132 KB. Resources: 92 KB of shared memory at head size 256, 254 registers a thread.

*Measured* (one attention layer, the same plan configurations narrow and wide in turn in one
process, medians of 4 rounds; histories inside an entry, where a window takes the paired shape;
RTX 4070: 27B 1 KV head, RTX 3060: 3, Flash-Next 2 of 12; RTX 4060 Ti: 4 and 2 of 12, one card;
start loads 0.2 to 1.5). Wide against narrow, percent, for windows of 9, 12 and 16 rows (Flash-Next:
5, 8 and 16 rows):

| Formats, cells | RTX 4070, 27B | RTX 3060, 27B | RTX 4060 Ti, 27B | RTX 4070, Flash-Next | RTX 3060, Flash-Next | RTX 4060 Ti, Flash-Next |
|---|---|---|---|---|---|---|
| q5/q5, 1 088 | -23 +37 +60 | +32 +42 +49 | +18 +15 +29 | -23 +60 +40 | -2 +36 +37 | -21 +44 +29 |
| q5/q5, 8 256 | +8 +39 +49 | +5 +11 +16 | +8 +4 +10 | +29 +41 +41 | +9 +25 +23 | +29 +30 +29 |
| q5/q5, 32 832 | -18 +9 +18 | -13 -5 -1 | -14 -20 -16 | -4 +11 +10 | -15 +3 +1 | -5 -4 -6 |
| q5/q5, 131 136 | -36 -9 -6 | -18 -12 -10 | -21 -30 -27 | -19 -8 -9 | -22 -9 -9 | -20 -23 -23 |
| q8/q8, 8 256 | +15 +41 +56 | +19 +18 +24 | +9 +7 +14 | +38 +45 +41 | +19 +28 +25 | +35 +37 +33 |
| q8/q8, 32 832 | -17 +6 +14 | -7 -9 -7 | -17 -23 -19 | -2 +6 +2 | -2 +1 0 | -9 -6 -6 |
| q4/q4, 32 832 | -12 +15 +23 | -5 +4 +8 | -6 -14 -10 | +6 +19 +17 | 0 +12 +10 | +6 +3 +2 |
| f16/f16, 8 256 | -20 +9 +11 | -27 -20 -18 | -41 -30 -26 | | | |
| f16/f16, 32 832 | -36 -6 -4 | -36 -28 -29 | -44 -43 -41 | | | |

With quantized K and V the paired shape turns between 16 384 and 65 536 cells, at a place that
depends on the card, the KV heads, the format and the number of rows: below it a step loses more
(up to 60 %, some 20 us) than a step above it gains in these sizes (0 to 23 % at 32 768 cells).
A threshold measured at load would be a table of heads, formats and rows; the windows it could
help (more than 8 rows, or more than 4 of Flash-Next) are only a server's with `--window` set
wider than the default, so nothing that is served by default would change. With `f16` K and V
the paired shape wins at every size on the RTX 3060 (-12 to -39 %) and, for 9 rows, on the RTX
4070 and 4060 Ti; with 12 and 16 rows it wins on the RTX 4060 Ti from 8 256 cells (16 rows at 1 088
are +4 %) and on the RTX 4070 only from 32 832 (+49 and +66 % at 1 088, +1 to +11 % at 8 256 and
16 448). No server setting decodes wide windows over `f16` by default either.
Not done: the Nsight Compute of the kernel, and end-to-end sessions, since the shape is out. A
window of 9 to 16 rows of the 27B that has the 48 shape twice has the cost the profile names, 3.3
and 4.8 ms a step at 32 768 cells.

## Lever 5: the pieces of a prompt's tiles (2026-12-01, #15)

The prompt kernel's tiles had pieces for the decode kernels' budget (three blocks per
multiprocessor over the KV heads); #15 asked for more, to fill the last wave of blocks on the RTX
3060. **As first built (seven waves wherever the model of the waves has them cheaper) it was wrong:
it is slower at short histories and narrow steps. The rule was measured anew and leaves main's cut
only where it wins.**

*The measurement.* One attention layer with every number of pieces a tile forced (RTX 4070 and
RTX 3060, 6 and 12 query heads per KV head, 1 to 4 heads, steps of 64 to 1 024 rows, 1 024 to
98 304 cells, `q8`, `q5`, `q4`, `f16`; 453 cases, start loads 0.1 to 1.5). The first rule is slower than
the budget's cut by more than 0.5 % in 129 of them (mean of all +2.2 %, up to +49 %), because it
took a piece to cost 64 cells besides its own: 384 to 512 (192 to 256 over `f16`) fit both cards.
The rule now: 448 (224) cells a piece, the fewest pieces within 5 % of the cheapest cut, taken only
if the model has them 5 % (more pieces) or 10 % (fewer) cheaper than the budget's cut, and never
fewer where the step's tiles are unlike (the longest more than 1.5 times the mean). In the 453
cases: -3.0 % on average, 1 slower by more than 0.5 % (+1.6 %, a step that no model plans).
An overhead of 384 cells and the 5 % were chosen on the RTX 4070's numbers alone and held on the
RTX 3060's; the final constants, the two margins and the guard for unlike tiles come from both
local cards (the guard from the RTX 4070 with one head: one piece a tile was 6 to 10 % slower at 64
to 192 cells and 512 rows). The RTX 4060 Ti took no part in choosing them.

*The layer, main (192928b8) against the branch* (`attention_bench --long`, the same recipe for both
builds, 2 or 3 alternating rounds, start loads 0.1 to 1.5 on the local cards and 0.1 to 0.4 on the
RTX 4060 Ti; percent of the time, negative is faster; "cases" are pairs of formats, a step's rows
and a history length):

| Card, KV heads of the card | Cases | Fewer pieces: cases, mean (range) | More pieces: cases, mean (range) | Same cut: mean |
|---|---|---|---|---|
| RTX 3060, 27B, 3 heads | 154 | 22, -34.7 (-52.4 to -14.3) | 1, -4.8 | 0.0 |
| RTX 3060, 27B, 4 heads | 2 | | | -0.1 |
| RTX 3060, Flash-Next, 2 heads | 32 | | | +0.2 |
| RTX 4070, 27B, 1 head | 101 | 20, -12.7 (-22.3 to -5.7) | | 0.0 |
| RTX 4070, 27B, 4 heads | 152 | 31, -20.9 (-43.0 to +0.9) | 9, -7.2 (-14.6 to -2.6) | -0.1 |
| RTX 4070, Flash-Next, 2 heads | 32 | 10, -22.6 (-37.3 to -13.9) | | 0.0 |
| RTX 4060 Ti, 27B, 1 head | 81 | 20, -18.4 (-30.9 to -7.2) | | 0.0 |
| RTX 4060 Ti, 27B, 4 heads | 108 | | 7, -9.7 (-14.1 to -2.6) | +0.1 |
| RTX 4060 Ti, Flash-Next, 2 heads | 12 | | | 0.0 |

One case of the changed cuts is slower: the RTX 4070 with 4 heads at `q4`, 64 rows and 1 024 cells,
+0.9 % (174 to 175 us). The fewest pieces win most at short histories; at 32 768 and 98 304 cells
the RTX 4070 with all four heads and 512 rows gains 12.3 and 14.6 %, the RTX 3060 with three
heads and 256 rows 4.8 % at 98 304. At the RTX 4070's 1 head nothing changes there.

The bench at 32 768 and 98 304 cells with Flash-Next's heads is of plans the model never makes: a
dense step of it ends at 2 051 cells, and lists of cells are not cut by this rule. Its planner
keeps the decode kernels' budget (`prompt_waves` 0); the larger one's partial states would have
cost 22 MiB and 48 expert slots on the RTX 4070.

*End to end, the 27B* at the owner's settings (RTX 4070 + RTX 3060, `q5`, two rounds each in turn,
start loads 1.4 to 1.5; tokens per second of the prompt; the branch's rule without the guard for unlike tiles, which
changes only the first step of each prompt, a history under about half its rows, back to main's
cut):

| Prompt | Main | Branch |
|---|---|---|
| 8 063 tokens | 1 189, 1 188 | 1 190, 1 187 |
| 32 137 | 1 015, 1 015 | 1 016, 1 014 |
| 96 319 | 718.8, 719.2 | 723.9, 722.6 |

Step scratch and small buffers: 439.2 to 461.9 MiB (RTX 4070) and 388.8 to 402.6 MiB (RTX 3060).
The prompt budget's partial states are +22.7 and +13.8 MiB of it: 21 rows a tile times
(`prompt_budget` - budget) times the state of a slot (heads x 6 x 257 x 4 bytes), about 0.49 MiB a
multiprocessor, so +16.8 MiB on the RTX 4060 Ti, +37.6 on an RTX 4080 and +63.2 on an RTX 4090
(computed, not measured).
Loading takes 8.8 s and stopping 0.30 to 0.31 s on both sides (file cached, 4 runs each).
*End to end, Flash-Next* on both cards (`qwen4exp_run --ram-gib 8`, steps of 512 rows, main and
the branch in turn, start loads below 1.5; seconds, median and range):

| Prompt, pass | Runs a side | Main | Branch |
|---|---|---|---|
| 8 192 tokens, first | 8 | 49.9 (44.4 to 95.8) | 49.9 (44.4 to 97.4) |
| 8 192 tokens, second | 8 | 14.6 (14.1 to 14.9) | 14.7 (14.2 to 16.8) |
| 2 048 tokens, first | 24 | 26.5 (25.5 to 80.9) | 26.5 (25.3 to 31.5) |
| 2 048 tokens, second | 24 | 3.58 (3.54 to 3.78) | 3.59 (3.53 to 3.84) |

Loading takes 9.8 to 18.3 s on main and 9.0 to 11.1 s on the branch, stopping 0.16 to 0.88 s (3
runs each). What scatters these runs is the expert store, on both sides: a first pass at about
twice the time (main 3 of 32 runs, the branch 1), and the split of a step's outside experts
between the CPU and the upload settles on one of two (about 780 or 880 on the CPU in the first
pass of 2 048 tokens: main 8 of 24 runs at 880, the branch 5, the same time either way) or, in a
second pass, on one of the two alone (main 1 of 32 runs, the branch 2). Why the store settles as
it does is not this branch's and is open.

## The chunked delta rule of prompts (2026-12-09, #251)

What changed (`kernels.md`, "Layer kernels"): the direct segments of a prompt of 64 rows or more
run the delta rule in chunks of 16 rows on the tensor cores (a port of Basalt's `gdn_prompt.cu`),
the row walk the rest.

*Its share before* (main cc90b3a1, RTX 4070, steps of 512 rows): the walk takes 0.59 us a row
with the 27B's 48 value heads and 0.44 with the 35B-A3B's 32 (`layers_bench`). In a step of the
35B-A3B (UD-Q4_K_XL, one card, `--ram-gib 14`, the second pass of 8 192 tokens) the recurrent
phase (convolution, delta rule, gated norm) was 9.7 of 378 to 435 ms, 2.2 %; the experts 250 to
298. In a step of the 27B on two cards (UD-Q4_K_S, tensor split 0.625 : 0.375, `q5`, f16 state)
the layer kernels were 23.1 ms on the RTX 4070 and 38.6 on the RTX 3060, of 397.

*The kernel* (`layers_bench`, load 1.45, us a launch, rows against chunks in stripes of 16 / 32 /
64 value columns, f32 state; f16 the same within 4 %):

| Card, value heads | 256 rows | 512 rows | 1 024 rows | 2 048 rows |
|---|---|---|---|---|
| RTX 4070, 48 | 152.8 : 60.7 / 54.9 / 58.2 | 300.8 : 115.5 / 101.7 / 106.9 | 608.5 : 267.8 / 254.0 / 247.4 | 1 206 : 599 / 563 / 534 |
| RTX 4070, 32 | 115.0 : 52.1 / 37.1 / 43.7 | 225.6 : 94.4 / 66.2 / 75.8 | 468.5 : 212.1 / 149.9 / 156.8 | 927 : 497 / 325 / 347 |
| RTX 3060, 48 | 341.9 : 135.0 / 128.6 / 134.7 | 661.2 : 246.4 / 230.1 / 239.2 | 1 302 : 485 / 434 / 450 | 2 590 : 1 103 / 848 / 885 |
| RTX 3060, 32 | 227.6 : 103.3 / 102.6 / 105.1 | 432.8 : 187.1 / 189.3 / 186.8 | 861 : 380 / 364 / 356 | 1 702 : 867 / 717 / 699 |

Of a launch at 2 048 rows of the 27B's heads on the RTX 4070, the preparation takes 104 us: it
reads q and k (16 KiB a row) and writes their f16 packets and the controls in their place, bound by
memory; the recurrence is bound by the tensor cores, whose f32 sums run at half rate on GeForce
cards. The stripes of 32 are taken (`chunk_stripe`).

*The steps by kind* (`--breakdown`, the branch's first build with stripes of 64, one run each,
loads 1.3 to 1.5): the 35B-A3B on the RTX 4070, recurrent phase 9.66 to 5.46 ms a step (the step
378.3 to 369.6); on two cards, where the RTX 4070 holds every recurrent head, 9.65 to 5.44 (the
step 312.0 to 306.4); the 27B on two cards, layer kernels 23.1 to 15.2 ms (RTX 4070) and 38.6 to
27.8 (RTX 3060), the step 397 to 389 ms.

*Prompts, main against the branch* (A B A B, the branch's first build with stripes of 64,
exclusive, start loads 1.28 to 1.49, tokens a second of the second pass; the 35B-A3B as above,
two cards with peer access and the split the load chose; the 27B on one card is UD-IQ2_XXS on the
RTX 4070, on two as above):

| Model, cards, prompt | main | branch | change |
|---|---|---|---|
| 35B-A3B, one, 8 192 | 1 256, 1 313 | 1 294, 1 338 | +2.4 % |
| 35B-A3B, one, 32 768 | 879, 912 | 935, 869 | +0.7 % (pairs +6.4, -4.7) |
| 35B-A3B, two, 8 192 | 1 653, 1 635, 1 652, 1 652 | 1 522, 1 656, 1 671, 1 674 | -1.1 % (pairs -7.9, +1.3, +1.1, +1.3) |
| 35B-A3B, two, 32 768 | 1 373, 1 381 | 1 391, 1 389 | +1.0 % |
| 27B, one, 8 192 | 1 144, 1 145 | 1 167, 1 169 | +2.1 % |
| 27B, one, 32 768 | 999, 998 | 1 017, 1 016 | +1.8 % |
| 27B, two, 8 192 | 1 328, 1 331 | 1 363, 1 362 | +2.5 % |
| 27B, two, 32 768 | 1 193, 1 189 | 1 214, 1 217 | +2.1 % |

The 27B is the same to a few tokens a second from run to run, and every pair gains 1.8 to 2.6 %.
The 35B-A3B's prompt rate moves by a few percent from run to run with the experts the store has
outside a step (the pair at -7.9 % had 5.4 experts outside a step against 3.5), more than the
1 % the delta rule can give it; its recurrent phase, timed by kind, falls by 4.2 ms a step.

*The shipped build* (stripes of 32, the class rule; ef886438, same machine and hold rules, start
loads 1.24 to 1.49, main first in each hold): the 27B on one card at 8 192, main 1 149 and 1 146
against 1 171 and 1 169 (+1.9, +2.0 %); at 32 768, 999 against 1 016 (+1.7 %); on two cards at
8 192, 1 326 against 1 366 (+3.0 %). The 35B-A3B on one card at 32 768, four more pairs: main
894.8, 891.6, 907.9, 960.1 against 913.4, 926.6, 959.4, 892.0 (+2.1, +3.9, +5.7, -7.1 %; +1.0 % on
the means). With the first build's two pairs, four of six gain and the median pair is +3 %, but
main alone moves from 879 to 960 between runs, so the rate cannot resolve a gain of about 1 %
here; the recurrent phase timed by kind (-4.2 ms of a 370 ms step) is the evidence for the
35B-A3B. Flash-Next and prompts of 128k tokens are not measured.
