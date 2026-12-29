# Stand-ins for an expert only on the drive

For #94: when a picked expert lies only on the drive, what replaces it with the least harm? On the 35B at Q6_K, over eight layers and three judging texts, none is good enough to replace a drive read unscathed. The best single way is a rank-16 int8 low-rank table of the same expert, 67,716 bytes an expert (661.3 MiB for the model's 40 layers, 693,411,840 bytes). Its held-out `left` (mean squared relative output error) is 0.891; with every missing pick replaced by it the relative routed-sum error is 0.257 / 0.496 / 0.825 (mean / 90th / 99th percentile) on prompt rows and 0.210 / 0.387 / 0.666 on generated rows. For scale, Q6_K experts replaced by IQ3_XXS give 0.219 / 0.304 / 0.343 and 0.215 / 0.295 / 0.340, and int8 kernel activations 0.011 / 0.012 / 0.014 and 0.010 / 0.012 / 0.013. Another expert (HotRod's logit rule) is worse than dropping the pick; the closeness table is near dropping. The cheapest-of-all-ways rule does not beat rank 16 alone; its mean error stays below IQ3_XXS's mean for 90 % of prompt missing picks and all generated ones (90th percentile: 70 % and 84 %; 50th: 95 % and all). Int8 loses nothing measurable against f32 (left 0.8912 both).

**Scenario d, prompt rows: cheapest missing picks replaced first by `w^2 * left`, in % of missing picks; each cell mean / 90th / 99th of `|s - s'| / |s|`**

| way | 25 % | 50 % | 75 % | 100 % |
| --- | --- | --- | --- | --- |
| lowrank rank 2 | 0.037/0.147/0.283 | 0.100/0.246/0.393 | 0.178/0.337/0.541 | 0.280/0.551/0.884 |
| lowrank rank 4 | 0.035/0.142/0.268 | 0.097/0.240/0.392 | 0.173/0.331/0.527 | 0.273/0.531/0.865 |
| lowrank rank 8 | 0.032/0.133/0.252 | 0.093/0.235/0.381 | 0.168/0.323/0.512 | 0.264/0.516/0.841 |
| lowrank rank 16 | 0.030/0.126/0.247 | 0.089/0.225/0.378 | 0.163/0.320/0.509 | 0.257/0.496/0.825 |
| HotRod other expert | 0.087/0.294/0.571 | 0.201/0.457/0.810 | 0.334/0.649/1.251 | 0.410/0.800/1.701 |
| closeness table other expert | 0.073/0.246/0.438 | 0.168/0.373/0.656 | 0.263/0.526/0.961 | 0.287/0.592/1.001 |
| left out, renormalised | 0.057/0.198/0.464 | 0.142/0.320/0.708 | 0.246/0.455/1.062 | 0.369/0.744/1.365 |
| left out, dropped | 0.041/0.159/0.298 | 0.108/0.260/0.437 | 0.190/0.357/0.594 | 0.312/0.642/1.000 |
| combined cheapest of all ways | 0.030/0.128/0.252 | 0.090/0.230/0.378 | 0.166/0.323/0.516 | 0.262/0.508/0.853 |

**Scenario d, generated rows (same order)**

| way | 25 % | 50 % | 75 % | 100 % |
| --- | --- | --- | --- | --- |
| lowrank rank 2 | 0.035/0.133/0.222 | 0.081/0.198/0.313 | 0.138/0.269/0.412 | 0.213/0.392/0.673 |
| lowrank rank 4 | 0.035/0.132/0.229 | 0.081/0.195/0.326 | 0.137/0.268/0.411 | 0.212/0.390/0.674 |
| lowrank rank 8 | 0.035/0.131/0.244 | 0.080/0.195/0.326 | 0.136/0.267/0.411 | 0.211/0.387/0.673 |
| lowrank rank 16 | 0.035/0.131/0.279 | 0.080/0.194/0.338 | 0.136/0.266/0.407 | 0.210/0.387/0.666 |
| HotRod other expert | 0.057/0.219/0.364 | 0.127/0.310/0.509 | 0.206/0.397/0.750 | 0.309/0.553/1.033 |
| closeness table other expert | 0.046/0.173/0.286 | 0.103/0.258/0.420 | 0.171/0.340/0.506 | 0.243/0.451/0.759 |
| left out, renormalised | 0.044/0.156/0.265 | 0.098/0.225/0.356 | 0.167/0.302/0.449 | 0.257/0.448/0.825 |
| left out, dropped | 0.035/0.134/0.234 | 0.079/0.198/0.306 | 0.139/0.273/0.400 | 0.218/0.421/0.703 |
| combined cheapest of all ways | 0.035/0.131/0.249 | 0.081/0.194/0.318 | 0.137/0.263/0.411 | 0.212/0.388/0.666 |

**Scenarios b (all missing picks) and c (missing picks of ranks 3 to 8 only), mean / 90th / 99th**

| way | b prompt | b generated | c prompt | c generated |
| --- | --- | --- | --- | --- |
| lowrank rank 2 | 0.280/0.551/0.884 | 0.213/0.392/0.673 | 0.231/0.409/0.639 | 0.192/0.344/0.531 |
| lowrank rank 4 | 0.273/0.531/0.865 | 0.212/0.390/0.674 | 0.226/0.400/0.629 | 0.191/0.340/0.530 |
| lowrank rank 8 | 0.264/0.516/0.841 | 0.211/0.387/0.673 | 0.221/0.391/0.619 | 0.190/0.338/0.529 |
| lowrank rank 16 | 0.257/0.496/0.825 | 0.210/0.387/0.666 | 0.215/0.381/0.608 | 0.189/0.337/0.527 |
| HotRod other expert | 0.410/0.800/1.701 | 0.309/0.553/1.033 | 0.347/0.629/1.216 | 0.277/0.462/0.927 |
| closeness table other expert | 0.287/0.592/1.001 | 0.243/0.451/0.759 | 0.245/0.456/0.773 | 0.219/0.398/0.614 |
| left out, renormalised | 0.369/0.744/1.365 | 0.257/0.448/0.825 | 0.320/0.564/1.436 | 0.231/0.389/0.678 |
| left out, dropped | 0.312/0.642/1.000 | 0.218/0.421/0.703 | 0.246/0.442/0.708 | 0.194/0.347/0.582 |
| combined cheapest of all ways | 0.262/0.508/0.853 | 0.212/0.388/0.666 | 0.219/0.389/0.619 | 0.191/0.339/0.533 |

**Scenario a, one missing pick replaced, by its rank among the picks (single ways; a single pick has no mix)**

| row | rank | lowrank 2 | lowrank 4 | lowrank 8 | lowrank 16 | HotRod | table | leftout-renorm | leftout-drop |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| prompt | 1 | 0.471/0.705/0.866 | 0.437/0.680/0.873 | 0.407/0.668/0.863 | 0.379/0.656/0.857 | 0.672/0.895/1.086 | 0.601/0.832/1.000 | 0.608/0.870/0.982 | 0.594/0.869/0.984 |
| prompt | 2 | 0.311/0.505/0.697 | 0.298/0.502/0.691 | 0.284/0.488/0.694 | 0.269/0.477/0.691 | 0.475/0.659/0.820 | 0.424/0.601/0.772 | 0.395/0.583/0.787 | 0.371/0.579/0.788 |
| prompt | 3 | 0.256/0.398/0.598 | 0.247/0.392/0.592 | 0.236/0.385/0.588 | 0.226/0.378/0.583 | 0.390/0.537/0.697 | 0.347/0.491/0.662 | 0.311/0.441/0.647 | 0.286/0.429/0.636 |
| prompt | 4 | 0.217/0.346/0.521 | 0.208/0.344/0.481 | 0.200/0.337/0.479 | 0.192/0.334/0.475 | 0.331/0.474/0.667 | 0.286/0.417/0.610 | 0.265/0.383/0.586 | 0.239/0.369/0.586 |
| prompt | 5 | 0.197/0.323/0.478 | 0.191/0.323/0.478 | 0.184/0.317/0.475 | 0.178/0.314/0.474 | 0.298/0.440/0.595 | 0.257/0.391/0.531 | 0.239/0.357/0.514 | 0.213/0.346/0.513 |
| prompt | 6 | 0.178/0.300/0.451 | 0.174/0.298/0.443 | 0.170/0.297/0.440 | 0.165/0.295/0.434 | 0.275/0.418/0.611 | 0.238/0.379/0.504 | 0.215/0.326/0.469 | 0.188/0.309/0.466 |
| prompt | 7 | 0.160/0.269/0.396 | 0.157/0.267/0.397 | 0.153/0.265/0.400 | 0.149/0.263/0.392 | 0.248/0.390/0.520 | 0.213/0.342/0.474 | 0.197/0.297/0.420 | 0.170/0.281/0.409 |
| prompt | 8 | 0.150/0.252/0.377 | 0.147/0.250/0.375 | 0.144/0.247/0.373 | 0.141/0.247/0.372 | 0.235/0.369/0.505 | 0.200/0.315/0.452 | 0.186/0.279/0.404 | 0.159/0.260/0.395 |
| generated | 1 | 0.433/0.669/0.809 | 0.429/0.668/0.803 | 0.421/0.668/0.785 | 0.416/0.668/0.779 | 0.572/0.756/0.845 | 0.512/0.710/0.830 | 0.487/0.705/0.815 | 0.474/0.701/0.816 |
| generated | 2 | 0.358/0.490/0.635 | 0.355/0.491/0.632 | 0.352/0.490/0.624 | 0.350/0.488/0.615 | 0.460/0.598/0.768 | 0.399/0.525/0.598 | 0.394/0.506/0.667 | 0.377/0.503/0.658 |
| generated | 3 | 0.301/0.419/0.567 | 0.299/0.419/0.567 | 0.297/0.418/0.565 | 0.296/0.417/0.569 | 0.388/0.518/0.712 | 0.341/0.465/0.584 | 0.330/0.443/0.571 | 0.310/0.439/0.570 |
| generated | 4 | 0.243/0.351/0.495 | 0.241/0.353/0.496 | 0.240/0.340/0.494 | 0.238/0.339/0.488 | 0.324/0.454/0.548 | 0.277/0.389/0.505 | 0.270/0.391/0.494 | 0.247/0.377/0.500 |
| generated | 5 | 0.208/0.321/0.434 | 0.207/0.322/0.433 | 0.206/0.320/0.433 | 0.205/0.318/0.428 | 0.286/0.409/0.533 | 0.241/0.352/0.459 | 0.237/0.331/0.445 | 0.211/0.322/0.436 |
| generated | 6 | 0.176/0.272/0.437 | 0.175/0.267/0.417 | 0.173/0.265/0.402 | 0.173/0.264/0.394 | 0.245/0.370/0.532 | 0.206/0.303/0.409 | 0.203/0.287/0.375 | 0.176/0.273/0.363 |
| generated | 7 | 0.156/0.240/0.325 | 0.155/0.240/0.327 | 0.155/0.240/0.327 | 0.155/0.243/0.328 | 0.218/0.332/0.462 | 0.188/0.284/0.370 | 0.185/0.262/0.336 | 0.157/0.250/0.320 |
| generated | 8 | 0.139/0.216/0.319 | 0.138/0.215/0.317 | 0.137/0.214/0.316 | 0.137/0.216/0.310 | 0.199/0.303/0.423 | 0.169/0.252/0.349 | 0.168/0.236/0.331 | 0.140/0.218/0.318 |

**Yardsticks, mean / 90th / 99th**

| yardstick | prompt rows | generated rows |
| --- | --- | --- |
| int8 activations against exact | 0.011/0.012/0.014 | 0.010/0.012/0.013 |
| IQ3_XXS expert weights against Q6_K | 0.219/0.304/0.343 | 0.215/0.295/0.340 |

**Low-rank `left` across 2012 experts with a held-out row, and file size**

| rank | left f32 | left int8 | bytes/expert | 40 layers x 256 experts |
| --- | --- | --- | --- | --- |
| 2 | 0.9354 | 0.9354 | 10,260 | 100.2 MiB |
| 4 | 0.9202 | 0.9202 | 18,468 | 180.4 MiB |
| 8 | 0.9044 | 0.9044 | 34,884 | 340.7 MiB |
| 16 | 0.8912 | 0.8912 | 67,716 | 661.3 MiB |

**Combined rule per layer, mean of `|s - s'| / |s|` at 25 / 50 / 75 / 100 % of missing picks**

| layer | prompt 25 | 50 | 75 | 100 | generated 25 | 50 | 75 | 100 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2 | 0.032 | 0.079 | 0.137 | 0.218 | 0.029 | 0.062 | 0.102 | 0.169 |
| 7 | 0.034 | 0.092 | 0.165 | 0.264 | 0.029 | 0.063 | 0.114 | 0.165 |
| 12 | 0.032 | 0.096 | 0.173 | 0.274 | 0.036 | 0.089 | 0.152 | 0.229 |
| 17 | 0.028 | 0.092 | 0.175 | 0.269 | 0.052 | 0.101 | 0.160 | 0.233 |
| 22 | 0.031 | 0.092 | 0.167 | 0.256 | 0.040 | 0.102 | 0.172 | 0.271 |
| 27 | 0.037 | 0.110 | 0.200 | 0.305 | 0.038 | 0.084 | 0.152 | 0.227 |
| 32 | 0.034 | 0.102 | 0.186 | 0.286 | 0.035 | 0.076 | 0.125 | 0.180 |
| 38 | 0.012 | 0.060 | 0.130 | 0.235 | 0.031 | 0.075 | 0.135 | 0.212 |

## Method

Qwen4-35B-A3B Q6_K, layers 2, 7, 12, 17, 22, 27, 32 and 38 (0-based), all 256 experts and 8 picks of each, one card (`--devices 0 --ram-gib 8`). Nine texts as in the study before, six fit / three judge, 1000 prompt + 200 generated tokens: 7446 fit rows and 3722 judge rows (3122 prompt, 600 generated) per layer. Recorded tiers at step start held 36.9 % drive / 27.2 % RAM / 35.9 % VRAM of layer-expert slots; 4.9 % of picks were missing (5.2 % prompt, 2.2 % generated). `m`, picks, tiers and router weights kept per chosen layer; expert outputs in numpy from decoded weights, checked on 100 picks of layer 2 against `Reference::expert` (max relative error 4.6e-7). Router weights are the reference softmax of the decoded router on `m`; its top 8 differs from the recorded GPU picks on 3 to 11 of 7446 fitting rows and 1 to 7 of 3722 judging rows per layer (at most 0.19 %). Low-rank tables: ridge to `c + W x`, best rank by singular values of the centred fitted outputs, ridge `1 *` mean diagonal of XtX (GCV under-smoothed for n <= 2048; it chose the floor at 4.06 left on one expert against 0.89), ranks 2/4/8/16, refit by leave-one-text-out for `left`; extras to 64 rows are the highest-logit non-picked fitting rows at weight 0.3. Int8 has one symmetric scale per vector (c, each a_r and u_r); bytes are `(1 + 2r)(N + 4)`, plus 4 for `left` if kept. Another expert: HotRod takes the highest-logit expert a tier holds that the row did not pick (the same per-row candidate for every missing pick in the row); the closeness table is made on the fitting rows (four best stand-ins per expert, refit by leave-one-text-out for `left`) and a row uses its first tier-held, unpicked one (none: not replaced). `left` is the mean over fitting rows of `|y - y'|^2 / |y|^2`, leave-one-text-out for fitted ways (HotRod on all fitting rows that picked the expert); left-out has left 1. The combined rule takes the lowest `w^2 * left` among the four ranks, HotRod, table and left-out renormalised (rank 16 chosen 8868 of 11203 missing picks, rank 8 761, rank 4 377, rank 2 290, left-out 907, HotRod and table none). Judging pools the eight layers and three judging texts with one mean; scenario a leaves out rows where the way has no stand-in, scenarios b and c keep rows with a missing pick (or a missing pick in ranks 3-8), scenario d sorts missing picks per group and replaces the nearest integer fraction, with unreplaceable table/HotRod picks left exact. Yardsticks: Q6_K output against int8 activations of the decode kernels (per 32 values, as `ares_quant::act`), and Q6_K against IQ3_XXS weights on the same `m` and picks; both use the same numpy f32 expert output, without activation rounding in the second. Code: `crates/model/tools/prefetch/standin_fit.py` (self-test passes).

## What was not measured

No effect on answers: no tokens, KL, top-1, tasks or agent runs; the error is per row and layer of the routed sum only, and what a 20 % routed-sum error does to prose, code or tool calls is unknown (what the page answers is only whether a stand-in is nearer than quantising Q6_K to IQ3_XXS and int8 activations). No engine speed, read count, VRAM or RAM, no server option and no GPU kernel. Only eight of the 40 layers, 35B Q6_K only, no Flash-Next IQ2_XS, no MTP block, no kind split of the three judging texts, no live tier promotions or several sequences: tiers are snapshots at step start. Generated rows had few missing picks (827 across the eight layers). The HotRod rule uses one candidate per row rather than advancing to the next resident expert for a second missing pick.
