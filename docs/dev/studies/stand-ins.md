# Stand-ins for an expert only on the drive

For #94: when a picked expert lies only on the drive, drop the pick rather than stand in for it, and build no stand-in table. **Dropping pays:** on the 35B at Q6_K with 8 GiB of RAM on one RTX 4070, `--expert-prune skip:3` decodes 61 tokens/s where reading every expert gives 29, at a KL of 0.025 from the exact answers; the same model at IQ3_XXS is 0.090 away. `skip:5` is milder (52 tokens/s, 0.019). It stays opt-in, as it changes the answers, and no tasks were run with it. Flash-Next was measured earlier with the same rule ([flash-next.md](../experiments/flash-next.md)): `skip:4` made it three to five times as fast with 8 to 10 GiB of RAM. There the cost depends on the file and on how much lies on the drive: top-1 95.5 % at best, 86 % where 17 picks a token would have been read.

**Why no stand-in.** Measured offline on the 35B at Q6_K (8 of its 40 layers, 3 texts that did not take part in the fitting): **standing in barely beats dropping.** The best stand-in is a small linear table of the same expert (rank 16, int8, 661.3 MiB for the model's 40 layers); it misses 0.91 of the expert's output energy (dropping misses all of it). That moves a layer's expert sum by 0.265 against 0.291 for dropping in prompts, and by 0.209 against 0.218 in replies (rows with a missing pick; 0.062 against 0.068 and 0.030 against 0.031 over all rows). Another expert is worse than dropping (HotRod's faithful rule: 0.361 and 0.275 against 0.291 and 0.218); the cheapest of all ways adds nothing (it never picks HotRod or the closeness table, and falls back to dropping for 915 of 9298 missing picks). Fitting the table on all rows instead of the picked ones, or giving it every weight of the expert, lowers the miss only to 0.83 to 0.88 (the best linear map: 0.6 to 0.8), so SwiGLU experts are not linear enough. For scale, quantising every expert from Q6_K to IQ3_XXS moves each row's sum by 0.220; replacing all missing picks (4.3 % of picks in prompts, 2.2 % in replies) with the table costs about half that error energy in prompts and a fifth in replies, but its worst rows (5.8 % of all prompt rows) are worse than IQ3's worst. What this does to answers was then measured only for dropping (table below); no stand-in was run in the engine.

**Dropping in the engine** (`qwen4exp_prune measure`, 2026-12-29/30, Q6_K, one RTX 4070, `--ram-gib 8`, 256 tokens of each of 5 texts, prompt of 256 unpruned, KL against `off`). Two rounds in opposite order, each run alone on the machine; both rounds are given where they differ. `skip:n` leaves out picks from rank `n` on that lie only on the drive.

| rule | KL mean | KL max | top-1 | picks left out/token | drive reads/token | wait for the drive, ms/token | tokens/s |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `off` (reference) | 0 | 0 | 100 % | 0 | 8.1 | 25.3, 24.7 | 28.7, 29.2 |
| `skip:7` | 0.015 | 0.53 | 95.9 % | 4.9 | 4.2 | 15.3, 15.3 | 40.0, 40.2 |
| `skip:5` | 0.019 | 1.03 | 95.2 % | 8.9 | 1.9 | 9.8, 9.8 | 51.8, 51.6 |
| `skip:3` | 0.025, 0.024 | 1.09 | 95.3, 95.6 % | 12.8 | 0.7 | 6.8, 6.8 | 61.1, 60.8 |
| `skip:2` | 0.033 | 1.65, 1.55 | 93.8, 94.1 % | 15.0 | 0.4 | 6.2, 6.4 | 59.5, 61.8 |
| `skip:1` | 0.060, 0.062 | 7.45, 6.80 | 93.4, 92.5 % | 19.4 | 0.0 | 4.6, 4.5 | 70.3, 71.2 |
| IQ3_XXS exact | 0.0904 | not kept | 89.2 % | — | — | — | — |

- By mean KL and top-1 even `skip:1` is nearer the exact Q6 output than the IQ3_XXS file. At its worst place it is not harmless: a KL of 7 is another text. `skip:2` costs more than `skip:3` and is no faster.
- At `skip:1` no pick is read from the drive, and yet 4.5 ms a token are waited for. On what was not looked at.
- `skip` leaves the weights of the remaining picks as the router gave them (`Prune::new(Skip)` uses `PruneWeights::Keep`).
- An earlier run of the same rules beside other work gave nearly the same KL and speeds of 14 to 69 tokens/s in no order; only the runs above count for speed.

**Scenario d, cheapest missing picks replaced first by `w^2 * left`, mean / 90th / 99th of `|s - s'| / |s|`**

| way | prompt 25 % | 50 % | 75 % | 100 % | generated 25 % | 50 % | 75 % | 100 % |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| lowrank rank 16 | 0.041/0.155/0.284 | 0.100/0.243/0.392 | 0.170/0.326/0.517 | 0.265/0.507/0.832 | 0.035/0.131/0.241 | 0.079/0.194/0.311 | 0.135/0.266/0.403 | 0.209/0.383/0.666 |
| left out, dropped | 0.044/0.163/0.301 | 0.108/0.256/0.416 | 0.182/0.344/0.558 | 0.291/0.567/0.933 | 0.035/0.134/0.234 | 0.079/0.198/0.306 | 0.139/0.273/0.400 | 0.218/0.421/0.703 |
| combined cheapest | 0.041/0.155/0.286 | 0.100/0.243/0.393 | 0.170/0.325/0.519 | 0.266/0.513/0.837 | 0.034/0.129/0.230 | 0.079/0.192/0.311 | 0.135/0.265/0.405 | 0.209/0.384/0.666 |

**All ways at 100 % (rows with a missing pick: mean / 90th / 99th) and over all rows (mean / mean square)**

| way | prompt missing | prompt all | generated missing | generated all |
| --- | --- | --- | --- | --- |
| lowrank rank 16 | 0.265/0.507/0.832 | 0.062/0.0233 | 0.209/0.383/0.666 | 0.030/0.0087 |
| left out, dropped | 0.291/0.567/0.933 | 0.068/0.0287 | 0.218/0.421/0.703 | 0.031/0.0097 |
| left out, renormalised | 0.349/0.652/1.372 | 0.082/0.0447 | 0.257/0.448/0.825 | 0.037/0.0131 |
| HotRod other expert | 0.361/0.648/1.028 | 0.085/0.0405 | 0.275/0.476/0.769 | 0.039/0.0139 |
| closeness table | 0.300/0.598/1.012 | 0.070/0.0324 | 0.243/0.453/0.756 | 0.035/0.0122 |
| combined cheapest | 0.266/0.513/0.837 | 0.063/0.0236 | 0.209/0.384/0.666 | 0.030/0.0087 |

**Error of the routed sum, all rows (rows without a missing pick count 0); share over 0.219 / 0.343**

| error, all rows | mean | mean square | x IQ3 mean square | share over 0.219 / 0.343 | p95 / p99 |
| --- | --- | --- | --- | --- | --- |
| IQ3_XXS, prompt | 0.220 | 0.0519 | 1 | 46.2 % / 1.0 % | 0.319 / 0.343 |
| rank 16, prompt | 0.062 | 0.0233 | **0.45** | 11.8 % / 5.8 % | 0.368 / 0.652 |
| dropped, prompt | 0.068 | 0.0287 | 0.55 | 12.8 % / 6.7 % | 0.406 / 0.743 |
| renormalised, prompt | 0.082 | 0.0447 | 0.86 | 15.2 % / 8.1 % | 0.463 / 0.876 |
| IQ3_XXS, generated | 0.215 | 0.0493 | 1 | 44.2 % / 0.8 % | 0.312 / 0.340 |
| rank 16, generated | 0.030 | 0.0087 | **0.18** | 5.0 % / 2.0 % | 0.218 / 0.426 |
| dropped, generated | 0.031 | 0.0097 | 0.20 | 5.0 % / 2.4 % | 0.219 / 0.463 |
| renormalised, generated | 0.037 | 0.0131 | 0.27 | 6.6 % / 2.9 % | 0.256 / 0.516 |

**Low-rank `left` across 2012 experts with a held-out row, and file size**

| rank | left f32 | left int8 | bytes/expert | 40 layers x 256 experts |
| --- | --- | --- | --- | --- |
| 2 | 0.9410 | 0.9410 | 10,260 | 100.2 MiB |
| 4 | 0.9296 | 0.9297 | 18,468 | 180.4 MiB |
| 8 | 0.9179 | 0.9179 | 34,884 | 340.7 MiB |
| 16 | 0.9069 | 0.9069 | 67,716 | 661.3 MiB |

## Method

- **Data.** Qwen4-35B-A3B Q6_K, layers 2, 7, 12, 17, 22, 27, 32, 38 (0-based), all 256 experts and 8 picks, one card (`--devices 0 --ram-gib 8`); nine texts as in the study before, six fit / three judge, 1000 prompt + 200 generated tokens. The first 16 rows of every text are left out (the tier at step start is cold there): 96 fit and 48 judge rows per layer, leaving 7350 fit and 3674 judge rows (3074 prompt, 600 generated). Tiers at step start held 36.1 % drive / 27.6 % RAM / 36.3 % VRAM of layer-expert slots; 4.0 % of picks were missing (4.3 % prompt, 2.2 % generated). `m`, picks, tiers and router weights kept per layer; expert outputs in numpy from decoded weights, checked on 100 picks of layer 2 against `Reference::expert` (max relative error 4.6e-7); router weights are the reference softmax of the decoded router on `m` (top 8 differs from recorded GPU picks on 3 to 11 of 7350 fitting rows and 1 to 7 of 3674 judging rows per layer).
- **Tables.** Ridge to `c + W x`, best rank by singular values of the centred fitted outputs, ridge `1 *` mean diagonal of XtX (GCV under-smoothed for n <= 2048), ranks 2/4/8/16, refit by leave-one-text-out for `left`; fewer than 64 picked fitting rows are filled to 64 with highest-logit non-picked rows at weight 0.3. Int8 has one symmetric scale per vector; bytes are `(1 + 2r)(N + 4)` (plus 4 for `left` if kept). The review fitted on all fitting rows with 8 to 16 experts a layer and got 0.83 to 0.88 for rank 16 (best linear map 0.6 to 0.8); the table was not given all rows here.
- **Ways.** HotRod takes the highest-logit resident expert the row does not pick and that no earlier swap took (distinct candidates in rank order); weights are the softmax over the computed experts' own logits, and no candidate leaves the pick exact (the earlier build used one candidate and the missing pick's weight: review layer-2 prompt 0.361 as built against 0.299 faithful). The closeness table is made on fitting rows (four best stand-ins per expert, leave-one-text-out) and uses its first tier-held, unpicked one (none: exact). `left` is the mean over fitting rows of `|y - y'|^2 / |y|^2`, leave-one-text-out for fitted ways; left-out has left 1; HotRod 1.93 mean (1.05 to 5.8), closeness table 1.43 (1.02 to 2.6), rank 16 0.91. The combined rule takes the lowest `w^2 * left` among the four ranks, HotRod, table and left-out dropped (rank 16 7013, rank 8 647, rank 4 372, rank 2 351, dropped 915 of 9298 missing picks; HotRod and table none). Scenario d sorts missing picks per group and replaces the nearest integer fraction; unreplaceable table/HotRod picks stay exact; judging pools the eight layers and three judging texts with one mean. Per layer the combined mean at 100 % ranges 0.22 to 0.31 (prompt) and 0.16 to 0.27 (generated); scenario a at rank 1 is 0.485 against 0.566 for rank 16 against dropped in prompts, and at rank 8 0.159 against 0.168 (generated 0.413 against 0.474, and 0.137 against 0.140).
- **Yardsticks.** Q6_K output against int8 activations of the decode kernels (per 32 values, as `ares_quant::act`), and Q6_K against IQ3_XXS weights on the same `m` and picks, both with the same numpy f32 expert output without activation rounding in the second; the int8 activation yardstick alone moves all rows by 0.011 / 0.010 (mean; 99th 0.014 / 0.013). Code: `crates/model/tools/prefetch/standin_fit.py` (self-test passes).

## What was not measured

No effect of a stand-in on answers: no tokens, KL, top-1, tasks or agent runs for any table, HotRod, closeness or left-out way; the offline error is per row and layer of the routed sum only. Dropping was measured in the engine only as KL, top-1 and speed on 256 generated tokens of five texts with `--serve stream` (no tasks, no stand-in rule, no server run, one request). Only eight of the 40 layers, 35B Q6_K only, no Flash-Next IQ2_XS, no MTP block, no kind split of the three judging texts, no live tier promotions or several sequences: tiers are snapshots at step start, and the first 16 rows of each text are left out. The review's all-row fit was not rerun on all layers, and no table was fitted on all rows here.
