# How well can a trained guess name the experts a layer picks?

Worth building: yes on both models, at all four distances for the guess's accuracy, as a rank-64 correction of 65 MB on Qwen4-35B-A3B Q6_K and 111 MB on Qwen3.8-Flash-Next IQ2_XS; rank 16 is 16 MB and 28 MB with a smaller gain, and the dense f32 matrix of the router shape is 231 MB and 739 MB. With the gate applied (kept pairs: 35B d=1..4 24/38, 24/37, 29/36, 33/35; Flash-Next 34/46, 37/45, 35/44, 35/43) the candidate d lifts the share of cold picks named at K from 63/52/44/37 % (d=1..4, plain guess c) to 68/58/53/49 % on 35B and from 69/58/50/44 % to 73/64/58/53 % on Flash-Next, and the share of named cold experts picked from 48/27/20/16 % to 59/43/43/43 % on 35B and from 55/33/23/17 % to 68/57/47/40 % on Flash-Next. The correction is worth more at longer distances; the shared expert in (c) adds 1 to 2 points of recall and 1 to 3 points of precision over (b), and rank 64 keeps most of (d)'s gain while rank 16 gives up 2 to 8 points of recall and 5 to 16 of precision. What an engine gains is not claimed.

## Qwen4-35B-A3B Q6_K

Candidates at K = 8 named, pooled over the six judging groups (share of cold picks named / share of cold named experts picked, %):

| d | a | b | c | d | e | f16 | f64 |
|---|---|---|---|---|---|---|---|
| 1 | 45.3/24.9 | 61.2/45.3 | 63.1/48.2 | 67.5/59.1 | 66.8/59.2 | 64.8/54.0 | 66.4/56.7 |
| 2 | 37.4/14.9 | 50.6/25.2 | 51.8/27.4 | 58.3/43.0 | 57.7/42.8 | 54.3/37.0 | 56.8/39.8 |
| 3 | 34.2/12.7 | 42.3/18.7 | 43.6/20.1 | 53.2/43.1 | 52.1/37.5 | 47.4/32.2 | 51.0/37.2 |
| 4 | 32.7/11.1 | 36.0/14.7 | 37.2/15.8 | 49.2/43.4 | 48.2/40.0 | 41.4/27.8 | 46.2/33.9 |

Retained correction d, widths K, 2K and 3K named: share of cold picks named and share of cold named experts picked (%), P / G:

| d | kind | named K | named 2K | named 3K | used K | used 2K | used 3K |
|---|---|---|---|---|---|---|---|
| 1 | prose | 68.5 / 57.1 | 89.1 / 83.2 | 94.1 / 91.1 | 61.4 / 44.0 | 25.5 / 11.1 | 13.3 / 4.6 |
| 1 | code | 68.4 / 58.5 | 89.2 / 82.4 | 94.2 / 89.4 | 58.9 / 43.4 | 23.2 / 12.8 | 12.1 / 6.2 |
| 1 | tool | 67.2 / 63.2 | 88.1 / 85.7 | 93.5 / 92.4 | 59.9 / 51.6 | 24.2 / 16.6 | 13.0 / 8.3 |
| 2 | prose | 59.1 / 49.2 | 79.7 / 74.8 | 86.8 / 82.3 | 45.2 / 22.1 | 20.4 / 7.4 | 11.3 / 3.5 |
| 2 | code | 59.4 / 50.6 | 80.2 / 73.7 | 87.3 / 81.3 | 43.3 / 25.7 | 18.4 / 9.2 | 10.3 / 4.8 |
| 2 | tool | 57.9 / 54.9 | 78.0 / 75.8 | 85.7 / 83.5 | 44.5 / 35.2 | 19.4 / 12.7 | 11.0 / 6.8 |
| 3 | prose | 53.8 / 41.0 | 73.1 / 62.3 | 81.0 / 73.1 | 46.2 / 21.0 | 20.4 / 7.1 | 11.5 / 3.4 |
| 3 | code | 55.0 / 41.4 | 73.8 / 63.6 | 81.5 / 71.8 | 43.6 / 22.1 | 18.0 / 8.4 | 10.0 / 4.4 |
| 3 | tool | 52.6 / 48.8 | 71.3 / 68.2 | 79.4 / 76.4 | 44.4 / 35.0 | 18.8 / 12.5 | 10.8 / 6.6 |
| 4 | prose | 49.9 / 36.1 | 68.4 / 57.6 | 76.3 / 66.1 | 48.8 / 26.4 | 20.7 / 7.1 | 11.5 / 3.3 |
| 4 | code | 51.3 / 40.4 | 69.2 / 60.0 | 77.3 / 68.2 | 44.6 / 23.6 | 18.0 / 8.2 | 10.0 / 4.3 |
| 4 | tool | 48.4 / 43.7 | 66.4 / 62.1 | 74.1 / 70.9 | 42.6 / 29.7 | 18.4 / 11.1 | 10.5 / 6.1 |

Retained correction d, margin curve: share of cold picks named / MB read for nothing a token, all layers with that d (bar set on fitting texts for 50, 35 and 20 % precision), P / G:

| d | kind | 50%P | 50%G | 35%P | 35%G | 20%P | 20%G |
|---|---|---|---|---|---|---|---|
| 1 | prose | 78.0% / 31.75 | 69.9% / 11.20 | 84.3% / 60.74 | 79.9% / 24.55 | 90.3% / 135.83 | 86.9% / 64.87 |
| 1 | code | 79.0% / 40.00 | 70.4% / 26.44 | 85.3% / 76.91 | 78.7% / 55.66 | 91.4% / 172.72 | 86.9% / 133.36 |
| 1 | tool | 77.5% / 42.98 | 75.0% / 29.29 | 84.2% / 81.55 | 81.3% / 57.25 | 90.5% / 179.95 | 88.2% / 133.46 |
| 2 | prose | 63.4% / 29.09 | 57.1% / 13.05 | 71.2% / 56.76 | 66.2% / 28.66 | 79.7% / 129.33 | 76.2% / 73.83 |
| 2 | code | 64.7% / 37.05 | 57.8% / 29.56 | 72.9% / 73.39 | 66.1% / 60.05 | 81.2% / 165.63 | 76.9% / 141.48 |
| 2 | tool | 62.7% / 40.53 | 62.4% / 31.02 | 70.9% / 77.65 | 70.6% / 61.01 | 79.8% / 171.23 | 78.4% / 141.18 |
| 3 | prose | 56.7% / 29.19 | 38.0% / 13.45 | 66.2% / 58.30 | 54.9% / 31.49 | 75.5% / 130.58 | 66.4% / 79.71 |
| 3 | code | 58.1% / 39.88 | 42.8% / 31.52 | 67.7% / 81.48 | 56.9% / 68.50 | 76.9% / 183.19 | 67.4% / 163.89 |
| 3 | tool | 56.3% / 42.80 | 49.1% / 33.78 | 65.7% / 84.74 | 61.3% / 71.66 | 74.5% / 186.25 | 71.1% / 160.55 |
| 4 | prose | 55.2% / 31.15 | 36.3% / 12.66 | 63.6% / 60.74 | 51.3% / 29.74 | 72.1% / 134.48 | 60.0% / 75.43 |
| 4 | code | 56.9% / 42.43 | 42.3% / 32.74 | 65.7% / 84.34 | 54.4% / 70.93 | 74.1% / 187.42 | 64.5% / 168.63 |
| 4 | tool | 54.2% / 46.59 | 46.1% / 39.80 | 62.9% / 89.95 | 57.6% / 79.86 | 71.5% / 194.42 | 66.3% / 178.60 |

Pairs kept (d, e): d=1: 24/38, d=2: 24/37, d=3: 29/36, d=4: 33/35.
Correction files if every kept pair is stored: dense f32 matrix of the router shape 231 MB; rank 16 factored 16.2 MB; rank 64 factored 64.9 MB.

## Qwen3.8-Flash-Next IQ2_XS

Candidates at K = 10 named, pooled over the six judging groups (share of cold picks named / share of cold named experts picked, %):

| d | a | b | c | d | e | f16 | f64 |
|---|---|---|---|---|---|---|---|
| 1 | 55.2/32.8 | 66.8/52.8 | 69.0/55.4 | 73.2/67.6 | 72.4/67.7 | 71.3/62.2 | 72.4/65.8 |
| 2 | 46.0/21.6 | 56.8/31.0 | 58.4/33.4 | 63.9/56.7 | 63.3/56.1 | 61.2/46.9 | 62.9/52.7 |
| 3 | 41.8/18.0 | 49.2/21.8 | 50.4/23.3 | 57.5/47.3 | 57.0/46.2 | 53.8/37.2 | 56.1/42.8 |
| 4 | 40.2/15.5 | 43.4/16.0 | 44.3/16.7 | 53.4/39.9 | 52.8/38.1 | 48.7/30.3 | 51.7/35.7 |

Retained correction d, widths K, 2K and 3K named: share of cold picks named and share of cold named experts picked (%), P / G:

| d | kind | named K | named 2K | named 3K | used K | used 2K | used 3K |
|---|---|---|---|---|---|---|---|
| 1 | prose | 74.9 / 60.4 | 95.2 / 89.9 | 98.1 / 95.1 | 70.5 / 44.8 | 26.4 / 13.8 | 13.0 / 6.1 |
| 1 | code | 73.5 / 60.1 | 94.1 / 88.3 | 97.4 / 94.1 | 68.1 / 47.8 | 24.5 / 14.4 | 12.0 / 6.5 |
| 1 | tool | 74.1 / 69.1 | 94.6 / 92.5 | 97.6 / 96.4 | 69.6 / 61.4 | 25.8 / 18.1 | 12.9 / 8.4 |
| 2 | prose | 65.8 / 47.3 | 88.5 / 77.5 | 94.3 / 86.4 | 60.0 / 32.8 | 24.0 / 11.0 | 12.2 / 5.2 |
| 2 | code | 64.3 / 48.0 | 86.8 / 75.7 | 92.8 / 84.4 | 56.6 / 34.3 | 21.7 / 11.7 | 11.1 / 5.6 |
| 2 | tool | 64.8 / 59.4 | 87.3 / 84.8 | 93.2 / 91.2 | 59.5 / 47.2 | 23.4 / 15.2 | 12.2 / 7.4 |
| 3 | prose | 59.5 / 40.4 | 81.9 / 67.7 | 89.2 / 78.4 | 50.8 / 21.7 | 21.2 / 8.5 | 11.2 / 4.4 |
| 3 | code | 58.3 / 37.8 | 80.3 / 65.5 | 87.8 / 75.6 | 48.2 / 24.1 | 19.5 / 9.4 | 10.3 / 4.9 |
| 3 | tool | 58.2 / 53.6 | 80.4 / 77.6 | 87.4 / 86.0 | 49.9 / 37.5 | 20.6 / 13.0 | 11.1 / 6.7 |
| 4 | prose | 55.4 / 34.9 | 77.0 / 61.6 | 84.9 / 73.3 | 43.4 / 17.0 | 18.9 / 7.3 | 10.3 / 3.9 |
| 4 | code | 54.1 / 34.3 | 75.2 / 58.3 | 82.7 / 69.2 | 41.1 / 19.1 | 17.4 / 7.9 | 9.5 / 4.3 |
| 4 | tool | 54.1 / 50.3 | 75.1 / 72.9 | 82.9 / 81.2 | 42.1 / 30.0 | 18.2 / 11.2 | 10.2 / 6.0 |

Retained correction d, margin curve: share of cold picks named / MB read for nothing a token, all layers with that d (bar set on fitting texts for 50, 35 and 20 % precision), P / G:

| d | kind | 50%P | 50%G | 35%P | 35%G | 20%P | 20%G |
|---|---|---|---|---|---|---|---|
| 1 | prose | 87.4% / 41.22 | 80.7% / 44.05 | 92.4% / 77.59 | 88.2% / 91.55 | 96.4% / 170.79 | 94.2% / 224.41 |
| 1 | code | 87.2% / 57.67 | 79.3% / 52.36 | 92.4% / 112.90 | 86.5% / 107.54 | 96.3% / 256.90 | 92.6% / 260.33 |
| 1 | tool | 87.3% / 60.65 | 85.1% / 50.27 | 92.5% / 115.23 | 90.8% / 100.43 | 96.3% / 255.63 | 94.9% / 231.81 |
| 2 | prose | 77.0% / 41.88 | 63.8% / 47.31 | 84.0% / 78.18 | 75.7% / 100.37 | 90.6% / 171.86 | 86.8% / 245.63 |
| 2 | code | 76.5% / 58.25 | 64.3% / 50.53 | 84.0% / 112.61 | 74.1% / 105.13 | 90.7% / 256.17 | 84.2% / 253.69 |
| 2 | tool | 76.9% / 62.64 | 74.1% / 55.50 | 84.0% / 119.18 | 82.7% / 110.11 | 90.7% / 263.54 | 90.4% / 255.86 |
| 3 | prose | 67.1% / 39.89 | 54.0% / 46.59 | 75.0% / 75.50 | 65.2% / 99.26 | 83.4% / 167.83 | 76.7% / 244.50 |
| 3 | code | 66.9% / 55.64 | 50.3% / 46.73 | 75.1% / 109.04 | 61.8% / 97.72 | 83.8% / 250.06 | 73.3% / 243.09 |
| 3 | tool | 67.0% / 62.89 | 64.7% / 54.28 | 75.0% / 121.41 | 73.5% / 108.71 | 83.6% / 270.16 | 83.3% / 255.17 |
| 4 | prose | 61.1% / 39.25 | 45.8% / 46.19 | 69.1% / 74.84 | 57.1% / 101.61 | 77.4% / 166.20 | 69.1% / 249.59 |
| 4 | code | 60.6% / 52.92 | 43.3% / 45.63 | 68.8% / 105.50 | 53.8% / 96.63 | 77.3% / 242.54 | 66.4% / 240.29 |
| 4 | tool | 60.7% / 63.38 | 58.5% / 56.23 | 68.9% / 123.61 | 68.0% / 113.85 | 77.5% / 274.70 | 78.7% / 260.50 |

Pairs kept (d, e): d=1: 34/46, d=2: 37/45, d=3: 35/44, d=4: 35/43.
Correction files if every kept pair is stored: dense f32 matrix of the router shape 739 MB; rank 16 factored 27.7 MB; rank 64 factored 110.9 MB.

## Method

Models: Qwen4-35B-A3B Q6_K (40 layers plus the file's MTP block, 256 experts, 8 picked, experts 2.30-2.58 MB) and Qwen3.8-Flash-Next IQ2_XS (48 layers, 512 experts, 10 picked, experts 1.18-1.51 MB), one RTX 4070 12 GB, `--ram-gib 8`. At the recorded steps the tiers held 36.0 % of 35B layer-expert slots in VRAM, 27.8 % in RAM and 36.3 % only on the drive (35.6 % of picks cold); for Flash-Next 22.8 % VRAM, 19.8 % RAM and 57.4 % drive (56.4 % of picks cold). Nine texts of 1000 prompt tokens and 200 generated each: three English prose, three code, three tool-call transcripts with output, from this repository's public docs, code and tool commands (no owner files or logs); two of each kind fit, one of each kind judges, no file or page in both groups. Candidate a is the router of T on the input the router of L = T-d read; b is the residual in the middle of L through T's ffn stream mixer; c is b with L's shared expert first written into the residual through L's second mixer; d is c with a ridge correction from its input m to real-minus-guess logits of T's router (matrix added to a copy of the router); e is d on b's input; f16 and f64 are d's matrix cut to rank 16 and 64 by singular values. Ridge strength is chosen per pair by leave-one-text-out over the six fitting texts from 1e-3 to 1e3 times the mean diagonal of XtX in steps of 10; a pair uses its correction only if on every fitting text held out its out-of-fold logits name strictly more cold picks at K than plain and do not lower the share of named cold experts picked (when not kept, d/f16/f64 show c and e shows b). Only judging texts are judged, prompt and generated rows apart and each kind apart. Real logits' first K differ from the recorded picks in at most 27 of 11168 rows on any 35B layer (0.24 %) and never on Flash-Next (0 of 11069). The layer files were made by a numpy transcription of the reference mixer and shared-expert math from dumped weights and checked against `qwen4exp_predict export` on layer 20 of both models (relative error <= 2.5e-7, same pick mismatches); the Rust export's scalar reference took 15 s (35B) and 48 s (Flash-Next) for one text on one layer here. The idea is TokenWing (https://github.com/runmyai/tokenwing) and Strata-HotRod (https://github.com/sangharshadhyeta/Strata-HotRod); no code was ported.

## What a read costs

On 35B an expert averages 2.47 MB: at 2 GB/s a read takes 1.24 ms, 4.9 layers of 0.25 ms (d=4 hides 81 % of it, d=2 hides 40 %), and at 7 GB/s 0.35 ms, 1.4 layers (d=2 hides all, d=1 hides 71 %). On Flash-Next an expert averages 1.44 MB: at 2 GB/s 0.72 ms, 1.0 layer of 0.7 ms (d=1 nearly hides it, d=2 hides all), and at 7 GB/s 0.21 ms, 0.29 layers (d=1 already hides it). So at 2 GB/s all four distances can hide reads for 35B and d=1 and 2 for Flash-Next; at 7 GB/s only d=2 for 35B and d=1 for Flash-Next buy hiding time, and d=3 and 4 buy none.

## What was not measured

No engine speed or gain: no A/B, no prefetch reader, tiers are recorded snapshots at step start (Ares's live promotions, other quants, several sequences and other models are not measured), only 1000 prompt and 200 generated tokens per text, the n-gram block of layer 1 is absent from the recorded residual so the middle of layer 1 omits it as `analyze` does, the margin bar is set per (T, d) pair rather than globally per d, candidate comparison is pooled over the six judging groups, and the numpy export transcription is not the committed Rust export. The recorded texts are public repository and tool text; no owner prompts or logs were used.
